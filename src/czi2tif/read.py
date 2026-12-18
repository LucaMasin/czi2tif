"""Readers for CZI and LIF microscopy files.

Both formats produce the same contract: a ``(T, Z, C, Y, X)`` array with
explicit axis labels, plus a :class:`~czi2tif.export.Calibration` in physical
units. Serialization lives in :mod:`czi2tif.export`; this module only reads,
assembles, and names images.

Dimension intervals from ``get_dims_shape`` are start-inclusive /
end-exclusive ``(start, end)`` pairs: a scene range ``S=(1, 2)`` contains the
single scene ``1`` (``S=(1, 1)`` is empty).
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from aicspylibczi import CziFile
from readlif.reader import LifFile

from czi2tif.export import (
    Calibration,
    ExportParams,
    prepare_destination,
    resolve_within_root,
    sanitize_filename_component,
    write_tiff,
)

logger = logging.getLogger(__name__)

Pathlike = str | Path
# Dimension intervals as returned by CziFile.get_dims_shape().
CziShape = List[Dict[str, Tuple[int, int]]]
SUPPORTED_SUFFIXES = (".czi", ".lif", ".nd2")

# Image dimensions carried through the TZCYX contract.
_IMAGE_DIMS = ("S", "T", "C", "Z", "Y", "X")
# Non-image dimensions that are rejected when non-singleton (views,
# rotations, illumination, phases, samples-per-pixel/RGB, ...). Mosaic tiles
# are handled by dispatch, not squeezed away.
_UNSUPPORTED_DIMS = ("V", "H", "I", "R", "A", "B")
# Maximum length of one exported filename component, matching
# ``export.sanitize_filename_component``.
_MAX_FILENAME_COMPONENT_LENGTH = 120


# ---------------------------------------------------------------------------
# Plane assembly
# ---------------------------------------------------------------------------


def _cast_is_lossless(source: np.dtype, target: np.dtype) -> bool:
    """Return whether every value of ``source`` is exactly representable in ``target``."""
    if source == target:
        return True
    if source.kind == "c":
        if target.kind != "c":
            return False
        return _cast_is_lossless(
            np.empty(0, dtype=source).real.dtype, np.empty(0, dtype=target).real.dtype
        )
    if target.kind == "c":
        return _cast_is_lossless(source, np.empty(0, dtype=target).real.dtype)
    if source.kind in ("i", "u") and target.kind == "f":
        # All values of an n-bit integer fit exactly in a float with at least
        # n significant bits (one fewer for signed, since sign is separate).
        significant_bits = source.itemsize * 8 - (1 if source.kind == "i" else 0)
        return significant_bits <= np.finfo(target).nmant + 1
    if source.kind == "f" and target.kind == "f":
        source_info = np.finfo(source)
        target_info = np.finfo(target)
        return (
            target_info.nmant >= source_info.nmant
            and target_info.max >= source_info.max
            and target_info.tiny <= source_info.tiny
        )
    return bool(np.can_cast(source, target, casting="safe"))


def _common_plane_dtype(dtypes: Sequence[np.dtype]) -> np.dtype:
    """Return a lossless common dtype for plane dtypes, or raise ValueError."""
    unique = list(dict.fromkeys(np.dtype(dtype) for dtype in dtypes))
    names = ", ".join(str(dtype) for dtype in unique)
    try:
        common: np.dtype = np.result_type(*unique)
    except TypeError as exc:
        raise ValueError(f"Plane dtypes [{names}] have no lossless common dtype: {exc}") from exc
    if not all(_cast_is_lossless(dtype, common) for dtype in unique):
        raise ValueError(
            f"Plane dtypes [{names}] have no lossless common dtype "
            f"(np.result_type gives {common}); refusing to cast silently."
        )
    return common


class _PlaneAssembler:
    """Accumulate planes into a (T, Z, C, Y, X) array without lossy casts.

    The array starts with the first plane's dtype and is widened to the
    lossless common dtype when a later plane has a different dtype. If no
    lossless common dtype exists, ``ValueError`` is raised.
    """

    def __init__(self, shape_prefix: Tuple[int, ...], plane_shape: Tuple[int, ...]):
        self.shape = tuple(shape_prefix) + tuple(plane_shape)
        self.dtype: np.dtype | None = None
        self.array: np.ndarray | None = None
        self._dtypes: List[np.dtype] = []
        self._keys: List[Tuple[int, ...]] = []

    def add(self, key: Tuple[int, ...], plane: np.ndarray) -> None:
        plane = np.asarray(plane)
        if self.dtype is None:
            self.dtype = _common_plane_dtype([plane.dtype])
            self.array = np.empty(self.shape, dtype=self.dtype)
        elif plane.dtype != self.dtype:
            new_dtype = _common_plane_dtype([*self._dtypes, plane.dtype])
            if new_dtype != self.dtype:
                assert self.array is not None
                widened = np.empty(self.shape, dtype=new_dtype)
                for stored_key in self._keys:
                    widened[stored_key] = self.array[stored_key]
                self.array = widened
                self.dtype = new_dtype
        if plane.dtype not in self._dtypes:
            self._dtypes.append(plane.dtype)
        assert self.array is not None
        self.array[key] = plane
        self._keys.append(key)

    def result(self) -> np.ndarray:
        if self.array is None:
            raise ValueError("No planes were read; cannot assemble an image array.")
        return self.array


# ---------------------------------------------------------------------------
# CZI calibration
# ---------------------------------------------------------------------------


def _local_name(tag: str) -> str:
    return tag.rpartition("}")[2]


def _find_scaling_items(meta: ET.Element) -> ET.Element | None:
    """Return the ``Metadata/Scaling/Items`` element, ignoring namespaces."""
    for metadata in meta.iter():
        if _local_name(metadata.tag) != "Metadata":
            continue
        scaling = next((child for child in metadata if _local_name(child.tag) == "Scaling"), None)
        if scaling is None:
            continue
        items = next((child for child in scaling if _local_name(child.tag) == "Items"), None)
        if items is not None:
            return items
    return None


def _collect_distance_values(elements: Iterable[ET.Element]) -> Dict[str, str | None]:
    """Collect Distance Value texts keyed by Id from ``elements``."""
    values: Dict[str, str | None] = {}
    for element in elements:
        if _local_name(element.tag) != "Distance":
            continue
        axis_id = element.get("Id")
        if axis_id not in ("X", "Y", "Z"):
            continue
        text: str | None = None
        for child in element:
            if _local_name(child.tag) == "Value":
                text = child.text
                break
        # Later elements win; duplicates are not expected in CZI metadata.
        values[axis_id] = text
    return values


def _find_distance_values(meta: ET.Element) -> Dict[str, str | None]:
    """Collect calibration Distance values from ``Metadata/Scaling/Items``.

    Only Distance elements directly inside ``Metadata/Scaling/Items`` are
    authoritative; decoy Distance elements elsewhere in the metadata are
    ignored. Legacy or minimal metadata without that container falls back to
    scanning the whole tree.
    """
    items = _find_scaling_items(meta)
    if items is not None:
        return _collect_distance_values(items)
    logger.debug("No Metadata/Scaling/Items container in CZI metadata; scanning metadata tree.")
    return _collect_distance_values(meta.iter())


def _pixel_size_um(text: str | None, axis: str) -> float | None:
    """Convert a CZI Distance Value (meters) to a pixel size in micrometers."""
    if text is None or not text.strip():
        logger.debug("No %s calibration in CZI metadata.", axis)
        return None
    try:
        meters = float(text)
    except (TypeError, ValueError):
        logger.warning("Ignoring malformed %s calibration value %r.", axis, text)
        return None
    size_um = meters * 1e6
    if not np.isfinite(size_um) or size_um <= 0:
        logger.warning("Ignoring non-positive or non-finite %s calibration %r.", axis, text)
        return None
    return size_um


def get_calibration(meta: ET.Element) -> Calibration:
    """Extract physical pixel sizes from CZI metadata.

    Missing axes stay ``None`` (unknown calibration is reported, never
    fabricated); a missing X axis no longer discards available Y/Z data.
    """
    values = _find_distance_values(meta)
    if "X" not in values:
        logger.warning("No X calibration in CZI metadata; unknown axes stay uncalibrated.")
    return Calibration(
        pixel_size_x_um=_pixel_size_um(values.get("X"), "X"),
        pixel_size_y_um=_pixel_size_um(values.get("Y"), "Y"),
        z_step_um=_pixel_size_um(values.get("Z"), "Z"),
    )


# ---------------------------------------------------------------------------
# CZI dimension handling
# ---------------------------------------------------------------------------


def _interval(entry: Mapping[str, Tuple[int, int]], dim: str) -> Tuple[int, int]:
    """Return ``(start, size)`` for a dimension interval (absent -> (0, 1))."""
    if dim not in entry:
        return (0, 1)
    start, end = int(entry[dim][0]), int(entry[dim][1])
    if end < start:
        raise ValueError(f"Invalid {dim} interval {(start, end)}: end precedes start.")
    return (start, end - start)


def _required_interval(entry: Mapping[str, Tuple[int, int]], dim: str) -> Tuple[int, int]:
    """Return a non-empty interval required for an image dimension."""
    start, size = _interval(entry, dim)
    if size < 1:
        raise ValueError(f"Invalid empty {dim} interval in shape entry: {entry[dim]!r}.")
    return start, size


def _scene_ids(shape: CziShape, dims: str) -> List[int]:
    """Return every actual scene ID (never shape-list indexes)."""
    if "S" not in dims:
        if len(shape) != 1:
            raise ValueError(
                f"File has no S dimension but {len(shape)} shape entries; cannot assign scenes."
            )
        return [0]
    ids: List[int] = []
    for entry in shape:
        if "S" not in entry:
            continue
        start, size = _interval(entry, "S")
        ids.extend(range(start, start + size))
    ids = list(dict.fromkeys(ids))
    if not ids:
        raise ValueError("File declares an S dimension but no scene intervals.")
    return ids


def _shape_for_scene(shape: CziShape, scene_id: int, dims: str) -> Dict[str, Tuple[int, int]]:
    """Return the shape dictionary applicable to ``scene_id``.

    A single homogeneous shape dictionary is reused for every scene; it is
    never indexed by scene ID.
    """
    if "S" not in dims:
        return shape[0]
    if len(shape) == 1:
        entry = shape[0]
        if "S" in entry:
            start, size = _interval(entry, "S")
            if not (start <= scene_id < start + size):
                raise ValueError(
                    f"Scene {scene_id} outside homogeneous scene range ({start}, {start + size})."
                )
        return entry
    for entry in shape:
        if "S" not in entry:
            continue
        start, size = _interval(entry, "S")
        if start <= scene_id < start + size:
            return entry
    raise ValueError(f"No shape entry covers scene {scene_id}.")


def _is_mosaic_entry(entry: Mapping[str, Tuple[int, int]]) -> bool:
    if "M" not in entry:
        return False
    _, size = _interval(entry, "M")
    return size > 0


def _czi_mosaic_flag(czi: CziFile) -> bool | None:
    """Return the reader's mosaic flag, or ``None`` when the reader lacks it."""
    is_mosaic = getattr(czi, "is_mosaic", None)
    if callable(is_mosaic):
        return bool(is_mosaic())
    if is_mosaic is not None:
        return bool(is_mosaic)
    return None


def _is_mosaic_scene(czi: CziFile, entry: Mapping[str, Tuple[int, int]]) -> bool:
    """Decide mosaic dispatch from the reader flag, falling back to the M shape."""
    flag = _czi_mosaic_flag(czi)
    if flag is not None:
        return flag
    return _is_mosaic_entry(entry)


def _check_supported_dims(entry: Mapping[str, Tuple[int, int]], *, mosaic: bool) -> None:
    for dim, interval in entry.items():
        name = str(dim).upper()
        if name in _IMAGE_DIMS:
            continue
        if name == "M":
            if mosaic:
                continue
            _, m_size = _interval(entry, dim)
            if m_size <= 1:
                # Empty tile range or a single tile: nothing to stitch.
                logger.debug("Ignoring empty or single-tile M dimension.")
                continue
            raise ValueError(
                "Shape entry carries an M (mosaic tile) dimension but was "
                "dispatched as non-mosaic; refusing to guess."
            )
        _, size = _interval(entry, dim)
        if name in _UNSUPPORTED_DIMS or name not in ("Y", "X"):
            if size > 1:
                raise ValueError(
                    f"Unsupported dimension {name!r} with size {size}: only grayscale "
                    "S/T/C/Z/Y/X data is supported (RGB/samples, views, rotations, "
                    "illumination, and phases are rejected, not squeezed away)."
                )
            logger.debug("Ignoring singleton unsupported dimension %r.", name)


def _axis_labels(returned_dims: Sequence) -> List[str]:
    """Normalize read_image's returned dimension labels to plain letters."""
    labels = []
    for item in returned_dims:
        if isinstance(item, (tuple, list)):
            labels.append(str(item[0]).upper())
        else:
            labels.append(str(item).upper())
    return labels


def _extract_yx_plane(array: np.ndarray, returned_dims: Sequence) -> np.ndarray:
    """Extract the (Y, X) plane using documented dimension labels.

    Singleton dimensions are indexed explicitly; any remaining non-singleton
    non-spatial dimension means the read was under-constrained and raises.
    """
    array = np.asarray(array)
    labels = _axis_labels(returned_dims)
    if len(labels) != array.ndim:
        raise ValueError(
            f"Returned dimension labels {labels} do not match array shape {array.shape}."
        )
    if "Y" not in labels or "X" not in labels:
        raise ValueError(f"Returned dimensions {labels} contain no Y/X image plane.")
    index = []
    for label, size in zip(labels, array.shape):
        if label in ("Y", "X"):
            index.append(slice(None))
        elif size == 1:
            index.append(0)
        else:
            raise ValueError(
                f"Under-constrained CZI read: dimension {label!r} has size {size}. "
                "Select explicit T/Z/C coordinates instead of guessing."
            )
    plane = array[tuple(index)]
    if plane.ndim != 2:
        raise ValueError(f"Expected a 2D image plane, got shape {plane.shape}.")
    if labels.index("X") < labels.index("Y"):
        plane = plane.T
    return np.ascontiguousarray(plane)


def _read_czi_plane(czi: CziFile, dims: str, scene_id: int, t: int, z: int, c: int) -> np.ndarray:
    """Read one (Y, X) plane at explicit T/Z/C coordinates."""
    kwargs: Dict[str, int] = {}
    if "S" in dims:
        kwargs["S"] = scene_id
    if "T" in dims:
        kwargs["T"] = t
    if "Z" in dims:
        kwargs["Z"] = z
    if "C" in dims:
        kwargs["C"] = c
    array, returned_dims = czi.read_image(**kwargs)
    return _extract_yx_plane(array, returned_dims)


def _returned_dim_pairs(array: np.ndarray, returned_dims: Sequence) -> List[Tuple[str, int]] | None:
    """Return validated ``(label, size)`` pairs, or ``None`` if malformed."""
    if len(returned_dims) != array.ndim:
        return None
    pairs: List[Tuple[str, int]] = []
    for axis, item in enumerate(returned_dims):
        if isinstance(item, (tuple, list)):
            if len(item) < 2:
                return None
            label = str(item[0]).upper()
            try:
                declared = int(item[1])
            except (TypeError, ValueError):
                return None
            if declared != array.shape[axis]:
                return None
        else:
            label = str(item).upper()
        pairs.append((label, array.shape[axis]))
    return pairs


def _read_czi_scene_batch(
    czi: CziFile,
    dims: str,
    scene_id: int,
    counts: Tuple[int, int, int],
) -> np.ndarray | None:
    """Read the whole T/Z/C range in one call, or return None to fall back.

    The returned array is reordered to (T, Z, C, Y, X) using the dimension
    labels from aicspylibczi. Any unexpected dimensions, sizes, or read error
    return ``None`` so the caller can use the per-plane path.
    """
    kwargs: Dict[str, int] = {}
    if "S" in dims:
        kwargs["S"] = scene_id
    try:
        array, returned_dims = czi.read_image(**kwargs)
    except Exception as exc:  # noqa: BLE001 - fall back to the per-plane path
        logger.debug("Batched CZI read failed (%s); using per-plane reads.", exc)
        return None
    array = np.asarray(array)
    pairs = _returned_dim_pairs(array, returned_dims)
    if pairs is None:
        logger.debug(
            "Unexpected batched CZI read dimensions %r for shape %s; using per-plane reads.",
            returned_dims,
            array.shape,
        )
        return None

    labels = [label for label, _size in pairs]
    if len(set(labels)) != len(labels):
        logger.debug("Duplicate labels in batched CZI read: %r; using per-plane reads.", labels)
        return None
    if "Y" not in labels or "X" not in labels:
        logger.debug("Batched CZI read lacks Y/X labels: %r; using per-plane reads.", labels)
        return None

    expected = {"T": counts[0], "Z": counts[1], "C": counts[2]}
    sizes = dict(pairs)
    for label, size in pairs:
        if label in expected:
            if size != expected[label]:
                logger.debug(
                    "Batched CZI read dimension %s size %d != expected %d; using per-plane reads.",
                    label,
                    size,
                    expected[label],
                )
                return None
        elif label in ("Y", "X"):
            continue
        elif size != 1:
            logger.debug(
                "Unexpected non-singleton batched CZI dimension %s=%d; using per-plane reads.",
                label,
                size,
            )
            return None
    for label, count in expected.items():
        if label not in sizes and count != 1:
            logger.debug(
                "Batched CZI read omitted %s but expected %d planes; using per-plane reads.",
                label,
                count,
            )
            return None

    canonical = ("T", "Z", "C", "Y", "X")
    present_axes = {label: axis for axis, (label, _size) in enumerate(pairs)}
    kept_labels = [label for label in labels if label in canonical]
    index: List[int | slice] = [slice(None) if label in canonical else 0 for label in labels]
    planes = array[tuple(index)]
    order = [kept_labels.index(label) for label in canonical if label in present_axes]
    if order != list(range(len(kept_labels))):
        planes = np.transpose(planes, order)
    for target_axis, label in enumerate(canonical):
        if label not in present_axes:
            planes = np.expand_dims(planes, axis=target_axis)
    if planes.ndim != 5 or planes.shape[:3] != counts:
        logger.debug(
            "Reordered batched CZI read has shape %s, expected prefix %s; using per-plane reads.",
            planes.shape,
            counts,
        )
        return None
    dtype = _common_plane_dtype([planes.dtype])
    return np.ascontiguousarray(planes, dtype=dtype)


def _read_czi_scene_planes(
    czi: CziFile,
    dims: str,
    scene_id: int,
    counts: Tuple[int, int, int],
    starts: Tuple[int, int, int],
) -> np.ndarray:
    """Assemble one scene with one read_image call per plane."""
    n_t, n_z, n_c = counts
    t_start, z_start, c_start = starts
    first_shape: Tuple[int, ...] | None = None
    planes: _PlaneAssembler | None = None
    for ti, t in enumerate(range(t_start, t_start + n_t)):
        for zi, z in enumerate(range(z_start, z_start + n_z)):
            for ci, c in enumerate(range(c_start, c_start + n_c)):
                plane = _read_czi_plane(czi, dims, scene_id, t, z, c)
                if first_shape is None:
                    first_shape = plane.shape
                    planes = _PlaneAssembler(counts, first_shape)
                elif plane.shape != first_shape:
                    raise ValueError(
                        f"Inconsistent plane shape {plane.shape} at "
                        f"T={t}/Z={z}/C={c}; expected {first_shape}."
                    )
                assert planes is not None
                planes.add((ti, zi, ci), plane)
    assert planes is not None
    return planes.result()


def read_czi_scene(czi: CziFile, scene_id: int) -> np.ndarray:
    """Assemble one non-mosaic scene as a (T, Z, C, Y, X) array.

    Every scene uses its own C/Z/T ranges with actual (possibly nonzero)
    coordinate starts; values land at their true T/Z/C positions.
    """
    dims: str = czi.dims
    entry = _shape_for_scene(czi.get_dims_shape(), scene_id, dims)
    if _is_mosaic_scene(czi, entry):
        raise ValueError(f"Scene {scene_id} is a mosaic; use read_czi_mosaic_scene.")
    _check_supported_dims(entry, mosaic=False)
    t_start, n_t = _required_interval(entry, "T") if "T" in dims else (0, 1)
    z_start, n_z = _required_interval(entry, "Z") if "Z" in dims else (0, 1)
    c_start, n_c = _required_interval(entry, "C") if "C" in dims else (0, 1)
    counts = (n_t, n_z, n_c)
    starts = (t_start, z_start, c_start)

    out = _read_czi_scene_batch(czi, dims, scene_id, counts)
    if out is None:
        out = _read_czi_scene_planes(czi, dims, scene_id, counts, starts)
    logger.debug("Assembled scene %d with shape %s.", scene_id, out.shape)
    return out


def _mosaic_plane(image: np.ndarray) -> np.ndarray:
    """Reduce read_mosaic output ``(1, H, W)`` to a 2D plane."""
    plane = np.asarray(image)
    if plane.ndim == 3 and plane.shape[0] == 1:
        plane = plane[0]
    if plane.ndim != 2:
        raise ValueError(f"Expected a 2D mosaic plane, got shape {plane.shape}.")
    return np.ascontiguousarray(plane)


def read_czi_mosaic_scene(
    czi: CziFile,
    scene_id: int | None,
    dims: str | None = None,
    entry: Mapping[str, Tuple[int, int]] | None = None,
) -> np.ndarray:
    """Assemble one mosaic scene as a (T, Z, C, Y, X) array.

    The bounding box of the actual scene is used (never scene zero's), and
    all required plane coordinates including T are selected. Mosaics without
    an S dimension use the whole-mosaic bounding box.
    """
    dims = czi.dims if dims is None else dims
    if entry is None:
        if scene_id is None:
            raise ValueError("Mosaic scene requires a scene ID or shape entry.")
        entry = _shape_for_scene(czi.get_dims_shape(), scene_id, dims)
    _check_supported_dims(entry, mosaic=True)

    constraints: Dict[str, int] = {}
    if "S" in dims:
        if scene_id is None:
            raise ValueError("Mosaic file has scenes but no scene was selected.")
        bboxes = czi.get_all_mosaic_scene_bounding_boxes()
        if not isinstance(bboxes, Mapping):
            raise ValueError(
                f"Expected scene-keyed mosaic bounding boxes (dict), got {type(bboxes).__name__}."
            )
        if scene_id not in bboxes:
            raise ValueError(
                f"No mosaic bounding box for scene {scene_id}; available scenes: {sorted(bboxes)}."
            )
        bbox = bboxes[scene_id]
        constraints["S"] = scene_id
    else:
        bbox = czi.get_mosaic_bounding_box()
    region = (bbox.x, bbox.y, bbox.w, bbox.h)

    t_start, n_t = _required_interval(entry, "T") if "T" in dims else (0, 1)
    z_start, n_z = _required_interval(entry, "Z") if "Z" in dims else (0, 1)
    c_start, n_c = _required_interval(entry, "C") if "C" in dims else (0, 1)

    first_shape: Tuple[int, ...] | None = None
    planes: _PlaneAssembler | None = None
    for ti, t in enumerate(range(t_start, t_start + n_t)):
        for zi, z in enumerate(range(z_start, z_start + n_z)):
            for ci, c in enumerate(range(c_start, c_start + n_c)):
                kwargs = dict(constraints)
                if "T" in dims:
                    kwargs["T"] = t
                if "Z" in dims:
                    kwargs["Z"] = z
                if "C" in dims:
                    kwargs["C"] = c
                plane = _mosaic_plane(czi.read_mosaic(region=region, scale_factor=1, **kwargs))
                if first_shape is None:
                    first_shape = plane.shape
                    planes = _PlaneAssembler((n_t, n_z, n_c), first_shape)
                elif plane.shape != first_shape:
                    raise ValueError(
                        f"Inconsistent mosaic plane shape {plane.shape}; expected {first_shape}."
                    )
                assert planes is not None
                planes.add((ti, zi, ci), plane)
    assert planes is not None
    out = planes.result()
    logger.debug("Assembled mosaic scene %s with shape %s.", scene_id, out.shape)
    return out


def process_czi(czi_file: Pathlike, export_params: ExportParams) -> None:
    """Convert one CZI file; every scene becomes its own TIFF."""
    czi_path = Path(czi_file)
    czi = CziFile(czi_path)
    calibration = get_calibration(czi.meta)
    dims: str = czi.dims
    shape = czi.get_dims_shape()
    logger.info("File dimensions: %s; shapes: %s", dims, shape)

    planned = [
        (
            scene_id,
            resolve_within_root(export_params.output_dir, f"{czi_path.stem}_{scene_id}.tif"),
        )
        for scene_id in _scene_ids(shape, dims)
    ]
    skipped: set[int] = set()
    for scene_id, destination in planned:
        if prepare_destination(destination, export_params):
            skipped.add(scene_id)
    for scene_id, destination in planned:
        if scene_id in skipped:
            continue
        entry = _shape_for_scene(shape, scene_id, dims)
        if _is_mosaic_scene(czi, entry):
            logger.info("Processing mosaic scene %d.", scene_id)
            img = read_czi_mosaic_scene(czi, scene_id, dims, entry)
        else:
            logger.info("Processing scene %d.", scene_id)
            img = read_czi_scene(czi, scene_id)
        logger.info("Assembled scene %d with shape %s.", scene_id, img.shape)
        write_tiff(destination, img, "TZCYX", calibration, export_params)


# ---------------------------------------------------------------------------
# LIF handling
# ---------------------------------------------------------------------------


def _lif_scale_to_size(value: object) -> float | None:
    """Convert a readlif per-axis scale (pixels per micrometer) to µm/px."""
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        logger.warning("Ignoring malformed LIF scale value %r.", value)
        return None
    if not np.isfinite(number) or number <= 0:
        logger.warning("Ignoring non-positive or non-finite LIF scale %r.", value)
        return None
    return 1.0 / number


def lif_calibration(scale: Sequence | None) -> Calibration:
    """Convert a readlif 4-element scale tuple to physical calibration.

    The tuple holds ``(scale_x, scale_y, scale_z, scale_t)`` where X/Y/Z are
    pixels per micrometer and the time entry is frames per second. The time
    scale is never placed into spatial spacing. Individual ``None`` entries
    stay uncalibrated.
    """
    if scale is None:
        logger.warning("No LIF calibration; leaving image uncalibrated.")
        return Calibration()
    try:
        scale_x, scale_y, scale_z, _ = scale
    except (TypeError, ValueError):
        logger.warning("Ignoring malformed LIF scale %r.", scale)
        return Calibration()
    return Calibration(
        pixel_size_x_um=_lif_scale_to_size(scale_x),
        pixel_size_y_um=_lif_scale_to_size(scale_y),
        z_step_um=_lif_scale_to_size(scale_z),
    )


def _truncate_filename_part(value: str, limit: int) -> str:
    """Truncate one filename part to ``limit`` chars, avoiding trailing space/dot."""
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    return value[:limit].rstrip(" .") or value[:1]


def _lif_filename_component(lif_stem: str, index: int, image_name: str) -> str:
    """Build ``{stem}_{index}_{name}`` within the filename length limit.

    Only the image-name part is sanitized. The index is always preserved, and
    truncation shortens the image name first (then the stem only if the prefix
    would otherwise leave no room) so distinct indices cannot collide.
    """
    safe_name = sanitize_filename_component(str(image_name))
    index_part = f"_{index}_"
    # Reserve at least one character for the sanitized image name.
    max_stem = max(_MAX_FILENAME_COMPONENT_LENGTH - len(index_part) - 1, 0)
    stem = _truncate_filename_part(lif_stem, max_stem)
    name_budget = _MAX_FILENAME_COMPONENT_LENGTH - len(stem) - len(index_part)
    name = _truncate_filename_part(safe_name, name_budget)
    return f"{stem}{index_part}{name}"


def process_lif(lif_path: Pathlike, export_params: ExportParams) -> None:
    """Convert one LIF file; every T/Z/C frame is exported exactly once."""
    lif_path = Path(lif_path)
    logger.info("Processing LIF file: %s", lif_path.name)
    lif_file = LifFile(lif_path)

    images = list(lif_file.get_iter_image())
    if not images:
        logger.warning("LIF file %s contains no images.", lif_path)
        return
    planned = []
    for index, image in enumerate(images):
        safe_name = _lif_filename_component(lif_path.stem, index, image.name)
        destination = resolve_within_root(export_params.output_dir, safe_name + ".tif")
        planned.append((index, image, destination))
    skipped: set[int] = set()
    for index, _image, destination in planned:
        if prepare_destination(destination, export_params):
            skipped.add(index)

    for index, image, destination in planned:
        if index in skipped:
            continue
        logger.info("Processing LIF image %d: %s", index, image.name)
        if tuple(image.display_dims) != (1, 2):
            raise ValueError(
                f"LIF image {image.name!r} has atypical display dimensions "
                f"{tuple(image.display_dims)}; only XY acquisitions are supported."
            )
        n_mosaic = int(image.dims.m)
        if n_mosaic != 1:
            raise ValueError(
                f"LIF image {image.name!r} is tiled ({n_mosaic} mosaic positions); "
                "tile stitching is not supported. Aborting instead of silently "
                "exporting an incomplete image."
            )
        n_x, n_y, n_z, n_t = (
            int(image.dims.x),
            int(image.dims.y),
            int(image.dims.z),
            int(image.dims.t),
        )
        n_c = int(image.channels)
        for name, size in (("x", n_x), ("y", n_y), ("z", n_z), ("t", n_t), ("channels", n_c)):
            if size < 1:
                raise ValueError(f"LIF image {image.name!r} has invalid {name} size {size}.")
        calibration = lif_calibration(image.scale)

        first = np.asarray(image.get_frame(z=0, t=0, c=0))
        if first.ndim != 2:
            raise ValueError(
                f"LIF image {image.name!r} returned a non-2D frame with shape "
                f"{first.shape}; RGB or volumetric frames are not supported."
            )
        planes = _PlaneAssembler((n_t, n_z, n_c), first.shape)
        planes.add((0, 0, 0), first)
        for ti in range(n_t):
            for zi in range(n_z):
                for ci in range(n_c):
                    if ti == 0 and zi == 0 and ci == 0:
                        continue
                    frame = np.asarray(image.get_frame(z=zi, t=ti, c=ci))
                    if frame.shape != first.shape:
                        raise ValueError(
                            f"LIF image {image.name!r} has inconsistent frame shape "
                            f"{frame.shape}; expected {first.shape}."
                        )
                    planes.add((ti, zi, ci), frame)
        out = planes.result()
        logger.info("Assembled LIF image %r with shape %s.", image.name, out.shape)
        write_tiff(destination, out, "TZCYX", calibration, export_params)


def process_file(path: Pathlike, export_params: ExportParams) -> None:
    """Dispatch a single CZI/LIF/ND2 file to its reader (suffix decides)."""
    path = Path(path)
    logger.info("Processing file: %s", path.name)
    suffix = path.suffix.lower()
    if suffix == ".czi":
        process_czi(path, export_params)
    elif suffix == ".lif":
        process_lif(path, export_params)
    elif suffix == ".nd2":
        from czi2tif.nd2_reader import process_nd2

        process_nd2(path, export_params)
    else:
        logger.error("Unsupported file format: %s", path.suffix)
        raise ValueError(f"Unsupported file format: {path.suffix}")
