"""Single TIFF export boundary for czi2tif.

All microscopy pixel data leaves the application through :func:`write_tiff`,
which normalizes axes, converts dtype, writes verified ImageJ-compatible
metadata, and publishes output files atomically.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from tifffile import RESUNIT, imwrite

logger = logging.getLogger(__name__)

SUPPORTED_BIT_DEPTHS: Tuple[int, ...] = (8, 16, 32)
_BIT_DEPTH_TO_DTYPE = {
    8: np.dtype("uint8"),
    16: np.dtype("uint16"),
    32: np.dtype("float32"),
}
# ImageJ hyperstack axis order used for all multi-dimensional output.
CANONICAL_AXES = "TZCYX"
# Non-image dimensions that may be dropped when (and only when) singleton.
# S: scene already selected by the reader or singleton RGB samples; M: mosaic
# tile already assembled; A: samples-per-pixel of a single-sample image.
_DROPPABLE_SINGLETON_DIMS = frozenset({"S", "M", "A"})
# Explicit samples dimensions accepted for the RGB export path.
_RGB_SAMPLE_LABELS = frozenset({"S", "A"})
_RGB_SAMPLE_SIZES = (3, 4)
_NATIVE_SOURCE_DTYPES = frozenset({np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")})
_IMAGEJ_UNIT = "micron"
# ImageJ/Fiji reads X/Y physical calibration from the standard TIFF
# resolution tags; with RESUNIT.MICROMETER the resolution values are pixels
# per micrometer. Verified against the pinned tifffile release via round trip.
_TIFF_RESOLUTION_UNIT = RESUNIT.MICROMETER

_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_UNSAFE_FILENAME_CHARS = frozenset('<>:"/\\|?*')
_MAX_NAME_LENGTH = 120


@dataclass
class ExportParams:
    """Validated settings for TIFF export.

    ``bit_depth`` ``None`` keeps the native source dtype for grayscale and RGB
    data when it is uint8, uint16, or float32; bool sources become uint8.
    Other source dtypes require an explicit bit depth.
    """

    output_dir: Path
    bit_depth: Optional[int] = None
    overwrite: bool = False
    skip_existing: bool = False

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.bit_depth is not None and self.bit_depth not in SUPPORTED_BIT_DEPTHS:
            raise ValueError(
                f"Unsupported bit depth {self.bit_depth!r}: "
                f"expected one of {SUPPORTED_BIT_DEPTHS} or None."
            )
        if self.overwrite and self.skip_existing:
            raise ValueError("overwrite and skip_existing cannot both be enabled.")


def prepare_destination(destination: Path, params: ExportParams) -> bool:
    """Check a destination before any pixel data is read.

    Returns True when the destination already exists and should be skipped.
    Raises FileExistsError when it exists and may not be replaced.
    """
    if not destination.exists():
        return False
    if params.skip_existing:
        logger.info("Skipping existing output %s.", destination)
        return True
    if params.overwrite:
        return False
    raise FileExistsError(
        f"Refusing to overwrite existing output {destination}: pass overwrite=True "
        "to allow replacement."
    )


@dataclass
class Calibration:
    """Physical pixel calibration with unambiguous units.

    Attributes:
        pixel_size_x_um: Physical size of one pixel along X in micrometers.
        pixel_size_y_um: Physical size of one pixel along Y in micrometers.
        z_step_um: Physical distance between consecutive Z planes in
            micrometers. ``None`` for single-plane images or unknown spacing.
        frame_interval_s: Time between consecutive T frames in seconds.
            ``None`` for single-frame images or unknown intervals.
    """

    pixel_size_x_um: Optional[float] = None
    pixel_size_y_um: Optional[float] = None
    z_step_um: Optional[float] = None
    frame_interval_s: Optional[float] = None

    def validated(self) -> "Calibration":
        """Return a copy with invalid entries replaced by ``None``."""
        return Calibration(
            pixel_size_x_um=_valid_size(self.pixel_size_x_um, "pixel_size_x_um"),
            pixel_size_y_um=_valid_size(self.pixel_size_y_um, "pixel_size_y_um"),
            z_step_um=_valid_size(self.z_step_um, "z_step_um"),
            frame_interval_s=_valid_size(self.frame_interval_s, "frame_interval_s"),
        )


def _valid_size(value: Optional[float], name: str) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        logger.warning("Ignoring non-numeric calibration %s=%r.", name, value)
        return None
    if not np.isfinite(number) or number <= 0:
        logger.warning("Ignoring non-positive or non-finite calibration %s=%r.", name, value)
        return None
    return number


def normalize_axes(array: np.ndarray, axes: Sequence[str] | str) -> Tuple[np.ndarray, str]:
    """Normalize an image array to ImageJ-compatible axis order.

    Args:
        array: Image data whose dimensions correspond to ``axes``.
        axes: One label per array dimension, e.g. ``"TZCYX"``.

    Returns:
        ``(normalized_array, normalized_axes)`` where ``normalized_axes`` is
        ``"YX"`` or ``"TZCYX"`` for grayscale data, or ``"YXS"`` or
        ``"TZCYXS"`` for RGB data with an explicit samples axis of size 3 or 4.

    Raises:
        ValueError: If axes are missing, inconsistent, ambiguous, or describe
            unsupported non-singleton dimensions.
    """
    labels = [a.upper() for a in axes]
    if len(labels) != array.ndim:
        raise ValueError(
            f"Axes {''.join(labels)!r} do not match array with "
            f"{array.ndim} dimensions (shape {array.shape})."
        )
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate axis labels in {''.join(labels)!r}.")
    if "Y" not in labels or "X" not in labels:
        raise ValueError(f"Axes {''.join(labels)!r} do not contain both Y and X dimensions.")

    sizes = dict(zip(labels, array.shape))
    keep: List[str] = []
    sample_label: str | None = None
    for label, size in sizes.items():
        if label in ("T", "Z", "C", "Y", "X"):
            keep.append(label)
            continue
        if label in _RGB_SAMPLE_LABELS:
            if size == 1:
                continue
            if size not in _RGB_SAMPLE_SIZES:
                raise ValueError(
                    f"Unsupported dimension {label!r} with size {size}: "
                    "RGB samples must have 3 or 4 elements."
                )
            if sample_label is not None:
                raise ValueError(
                    f"Multiple RGB samples dimensions ({sample_label!r}, {label!r}); "
                    "only one explicit samples axis is supported."
                )
            sample_label = label
            continue
        if label in _DROPPABLE_SINGLETON_DIMS and size == 1:
            continue
        raise ValueError(
            f"Unsupported dimension {label!r} with size {size}: only T, Z, C, Y, X "
            "grayscale data or explicit RGB samples (S or A of size 3 or 4) are "
            "supported. Views, rotations, illumination, phases, and mosaic tiles "
            "(M) with more than one element are rejected rather than squeezed away."
        )

    # Never guess channels from a trailing dimension of length 3 or 4: axes
    # are explicit, so no such heuristic exists here by construction.
    # Drop the explicitly understood singleton non-image dimensions.
    if sample_label is not None:
        order_labels = keep + [sample_label]
        array = array.transpose([labels.index(label) for label in order_labels])
        labels = [label for label in order_labels]
        if sample_label != "S":
            labels[-1] = "S"
        if not any(label in labels for label in ("T", "Z", "C")):
            order = ["Y", "X", "S"]
            array = np.moveaxis(array, [labels.index(a) for a in order], [0, 1, 2])
            return np.ascontiguousarray(array), "YXS"
        for missing in ("T", "Z", "C"):
            if missing not in labels:
                array = np.expand_dims(array, axis=0)
                labels = [missing] + labels
        order = ["T", "Z", "C", "Y", "X", "S"]
        array = np.moveaxis(array, [labels.index(a) for a in order], range(6))
        return np.ascontiguousarray(array), "TZCYXS"

    transpose = [labels.index(label) for label in keep]
    transpose += [i for i in range(array.ndim) if i not in transpose]
    array = np.ascontiguousarray(
        array.transpose(transpose).reshape([sizes[label] for label in keep])
    )
    labels = keep

    if not any(label in labels for label in ("T", "Z", "C")):
        order = ["Y", "X"]
        array = np.moveaxis(array, [labels.index(a) for a in order], [0, 1])
        return np.ascontiguousarray(array), "YX"

    for missing in ("T", "Z", "C"):
        if missing not in labels:
            array = np.expand_dims(array, axis=0)
            labels = [missing] + labels
    order = ["T", "Z", "C", "Y", "X"]
    array = np.moveaxis(array, [labels.index(a) for a in order], range(5))
    return np.ascontiguousarray(array), "TZCYX"


def _is_rgb_axes(axes: str) -> bool:
    return axes.endswith("S")


def _warn_bit_depth_change(source: np.dtype, target: np.dtype, bit_depth: int) -> None:
    """Warn once when an explicit bit depth changes the stored dtype."""
    if source == target:
        return
    if target.kind == "f" and source.kind in ("b", "i", "u"):
        if target.itemsize > source.itemsize:
            factor = target.itemsize // source.itemsize
            logger.warning(
                "Explicit bit depth %d converts %s to %s: the file grows by a factor of %d "
                "and adds no information; the conversion from integers is exact.",
                bit_depth,
                source,
                target,
                factor,
            )
        else:
            logger.warning(
                "Explicit bit depth %d converts %s to %s: the conversion from integers is exact.",
                bit_depth,
                source,
                target,
            )
        return
    if target.itemsize > source.itemsize:
        factor = target.itemsize // source.itemsize
        logger.warning(
            "Explicit bit depth %d widens %s to %s: the file grows by a factor of %d "
            "and adds no information.",
            bit_depth,
            source,
            target,
            factor,
        )
    elif target.itemsize < source.itemsize:
        logger.warning(
            "Explicit bit depth %d narrows %s to %s: allowed because all values fit.",
            bit_depth,
            source,
            target,
        )


def _prepare_export_dtype(array: np.ndarray, bit_depth: Optional[int]) -> np.ndarray:
    if bit_depth is not None:
        converted = convert_dtype(array, bit_depth)
        _warn_bit_depth_change(array.dtype, converted.dtype, bit_depth)
        return converted
    if array.dtype == np.dtype("bool"):
        return convert_dtype(array, 8)
    if array.dtype in _NATIVE_SOURCE_DTYPES:
        return array
    if array.dtype.kind in ("i", "u", "f"):
        raise ValueError(
            f"Unsupported source dtype {array.dtype}: without an explicit bit depth, "
            "output keeps the source dtype only for uint8, uint16, and float32. "
            "Pass --bit-depth 32 to convert explicitly."
        )
    raise ValueError(
        f"Cannot export dtype {array.dtype}: only real numeric pixel data is supported."
    )


def convert_dtype(array: np.ndarray, bit_depth: int) -> np.ndarray:
    """Convert an array to the requested output bit depth.

    Policy: numeric values are preserved exactly. Integer narrowing that
    would clip or wrap raises :class:`ValueError`; floating-point sources are
    rejected for integer targets (use ``--bit-depth 32`` instead). There is
    no implicit contrast normalization or rescaling.

    Mapping: 8 -> uint8, 16 -> uint16, 32 -> float32 (ImageJ grayscale).

    Raises:
        ValueError: For unsupported bit depths, non-numeric dtypes, or
            lossy/range-exceeding conversions.
    """
    if bit_depth not in _BIT_DEPTH_TO_DTYPE:
        raise ValueError(
            f"Unsupported bit depth {bit_depth!r}: expected one of {SUPPORTED_BIT_DEPTHS}."
        )
    target = _BIT_DEPTH_TO_DTYPE[bit_depth]
    array = np.asarray(array)
    if array.dtype == target:
        return array
    if array.dtype.kind in ("U", "S", "O", "V") or array.dtype.kind == "c":
        raise ValueError(
            f"Cannot export dtype {array.dtype}: only real numeric pixel data is supported."
        )
    if target == np.dtype("float32"):
        if array.dtype.kind not in ("b", "i", "u", "f"):
            raise ValueError(f"Cannot export dtype {array.dtype} as 32-bit float.")
        converted = array.astype(np.float32)
        # Do not silently round values that cannot be represented by the
        # requested output type.  This matters for uint64/float64 sources,
        # where a successful cast can otherwise change microscopy intensities.
        if array.size and not np.array_equal(converted.astype(array.dtype), array, equal_nan=True):
            raise ValueError(
                f"Refusing lossy conversion from {array.dtype} to float32; "
                "values would lose precision."
            )
        return converted
    # Integer target: only integer/bool sources, and only when every value fits.
    if array.dtype.kind == "f":
        raise ValueError(
            f"Refusing lossy float-to-uint{target.itemsize * 8} conversion "
            f"(dtype {array.dtype}): use --bit-depth 32 for floating-point output."
        )
    if array.dtype.kind not in ("b", "i", "u"):
        raise ValueError(f"Cannot export dtype {array.dtype} as uint.")
    info = np.iinfo(target)
    vmin = array.min(initial=0)
    vmax = array.max(initial=0)
    if vmin < 0 or vmax > info.max:
        raise ValueError(
            f"Refusing out-of-range conversion from {array.dtype} "
            f"(range {vmin}..{vmax}) to {target}: values would clip or wrap. "
            "Use --bit-depth 32 for a wider output."
        )
    return array.astype(target)


def sanitize_filename_component(name: str) -> str:
    """Treat a metadata label as a filename component, never as a path."""
    cleaned = "".join("_" if ch in _UNSAFE_FILENAME_CHARS or ord(ch) < 0x20 else ch for ch in name)
    cleaned = cleaned.strip().strip(".").rstrip(" .")
    if not cleaned or cleaned in (".", ".."):
        return "image"
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    cleaned = cleaned.rstrip(" .")
    if not cleaned:
        return "image"
    if len(cleaned) > _MAX_NAME_LENGTH:
        cleaned = cleaned[:_MAX_NAME_LENGTH].rstrip(" .") or "image"
    return cleaned


def resolve_within_root(root: Path, *parts: str) -> Path:
    """Join sanitized parts onto ``root`` and reject escapes from ``root``."""
    root_resolved = root.resolve()
    candidate = (root_resolved / Path(*parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        raise ValueError(f"Resolved path {candidate} escapes output directory {root_resolved}.")
    return candidate


def _channel_labels(
    axes: str, array: np.ndarray, channel_names: Optional[Sequence[str]]
) -> Optional[List[str]]:
    """Return validated ImageJ ``Labels`` for grayscale multi-channel data."""
    if channel_names is None:
        return None
    if isinstance(channel_names, (str, bytes)):
        logger.warning("Omitting ImageJ channel labels: expected a sequence of names.")
        return None
    if _is_rgb_axes(axes):
        logger.debug("Omitting ImageJ channel labels for RGB output.")
        return None
    c_index = axes.find("C")
    if c_index == -1 or array.shape[c_index] <= 1:
        return None
    names = list(channel_names)
    channel_count = array.shape[c_index]
    if len(names) != channel_count:
        logger.warning(
            "Omitting ImageJ channel labels: got %d names for %d channels.",
            len(names),
            channel_count,
        )
        return None
    labels: List[str] = []
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name.strip():
            logger.warning(
                "Omitting ImageJ channel labels: invalid name for channel %d: %r.",
                index,
                name,
            )
            return None
        labels.append(name.strip())
    return labels


def _tiff_metadata(
    axes: str, calibration: Calibration, array: np.ndarray
) -> Tuple[dict, Optional[Tuple[float, float]], Optional[RESUNIT]]:
    """Build tifffile kwargs for calibration.

    TIFF X/Y resolution is the reciprocal of pixel size (pixels per
    micrometer); ImageJ ``spacing`` is the physical Z step in micrometers.
    Unknown calibration is omitted (never fabricated).
    """
    calibration = calibration.validated()
    metadata: dict = {"axes": axes}
    resolution: Optional[Tuple[float, float]] = None
    resolution_unit: Optional[RESUNIT] = None
    has_xy = calibration.pixel_size_x_um is not None and calibration.pixel_size_y_um is not None
    if has_xy:
        assert calibration.pixel_size_x_um is not None
        assert calibration.pixel_size_y_um is not None
        resolution = (1.0 / calibration.pixel_size_x_um, 1.0 / calibration.pixel_size_y_um)
        resolution_unit = _TIFF_RESOLUTION_UNIT
        metadata["unit"] = _IMAGEJ_UNIT
    elif calibration.pixel_size_x_um is not None or calibration.pixel_size_y_um is not None:
        logger.warning(
            "Partial X/Y calibration (x=%r, y=%r): omitting TIFF resolution rather than "
            "fabricating the missing axis.",
            calibration.pixel_size_x_um,
            calibration.pixel_size_y_um,
        )
    z_index = axes.find("Z")
    if z_index != -1 and array.shape[z_index] > 1:
        if calibration.z_step_um is not None:
            metadata["spacing"] = calibration.z_step_um
        else:
            logger.warning(
                "Unknown Z spacing for a %d-plane stack: omitting ImageJ spacing.",
                array.shape[z_index],
            )
    t_index = axes.find("T")
    if t_index != -1 and array.shape[t_index] > 1:
        if calibration.frame_interval_s is not None:
            metadata["finterval"] = calibration.frame_interval_s
        else:
            logger.debug(
                "Unknown frame interval for a %d-frame series: omitting ImageJ finterval.",
                array.shape[t_index],
            )
    return metadata, resolution, resolution_unit


def _temp_file_prefix(destination: Path) -> str:
    """Build a safe ``mkstemp`` prefix from the destination filename."""
    return sanitize_filename_component(destination.name) + "."


def _current_umask() -> int:
    """Return the process umask (POSIX and Windows)."""
    current = os.umask(0)
    os.umask(current)
    return current


def _publish_exclusive_copy(source: Path, destination: Path) -> None:
    """Copy ``source`` to a new ``destination`` without ever replacing an existing file."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(destination, flags, 0o666)
    try:
        with os.fdopen(fd, "wb") as dst, source.open("rb") as src:
            shutil.copyfileobj(src, dst)
    except BaseException:
        try:
            os.unlink(destination)
        except OSError:
            pass
        raise


def write_tiff(
    output_path: Path,
    array: np.ndarray,
    axes: Sequence[str] | str,
    calibration: Calibration,
    params: ExportParams,
    channel_names: Optional[Sequence[str]] = None,
) -> Path:
    """Write one TIFF file through the single export boundary.

    Args:
        output_path: Destination ``.tif`` file. Must resolve inside
            ``params.output_dir``.
        array: Pixel data with dimensions described by ``axes``.
        axes: Explicit axis labels, e.g. ``"TZCYX"``, ``"YX"``, ``"YXS"``, or
            ``"TZCYXS"``.
        calibration: Physical pixel sizes in micrometers (unknown = None).
        params: Export settings (bit depth, overwrite policy).
        channel_names: Optional source channel names. Written as ImageJ
            ``Labels`` only for grayscale multi-channel output.

    Returns:
        The final output path.

    Raises:
        ValueError: For invalid configuration, axes, dtype conversions, or
            paths escaping the output directory.
        FileExistsError: If the destination exists and overwriting is disabled.
    """
    output_path = Path(output_path)
    root_resolved = params.output_dir.resolve()
    candidate = output_path if output_path.is_absolute() else root_resolved / output_path
    try:
        destination = candidate.resolve()
        destination.relative_to(root_resolved)
    except (ValueError, OSError):
        raise ValueError(f"Output path {output_path} escapes output directory {root_resolved}.")
    if destination.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError(f"Output path must have a .tif extension: {destination}.")

    if prepare_destination(destination, params):
        return destination

    normalized, normalized_axes = normalize_axes(np.asarray(array), axes)
    converted = _prepare_export_dtype(normalized, params.bit_depth)
    metadata, resolution, resolution_unit = _tiff_metadata(normalized_axes, calibration, converted)
    labels = _channel_labels(normalized_axes, converted, channel_names)
    if labels is not None:
        # tifffile >=2024.4.24 writes a list as separate ImageJ Labels entries.
        metadata["Labels"] = labels

    root_resolved.mkdir(parents=True, exist_ok=True)

    is_rgb = _is_rgb_axes(normalized_axes)
    write_kwargs: dict = {
        # The ImageJ writer only supports RGB for uint8; wider RGB uses a
        # standard photometric RGB TIFF with the same resolution tags.
        "imagej": not (is_rgb and converted.dtype != np.dtype("uint8")),
        "photometric": "rgb" if is_rgb else "minisblack",
        "metadata": metadata,
    }
    if is_rgb:
        write_kwargs["planarconfig"] = "contig"
    if resolution is not None:
        write_kwargs["resolution"] = resolution
        write_kwargs["resolutionunit"] = resolution_unit

    # Atomic publish: write to a temporary sibling file, then publish. The
    # no-overwrite path uses a hard link so publication itself cannot replace
    # an existing file; the overwrite path uses os.replace. Filesystems
    # without hard links fall back to an exclusive-create copy.
    fd, tmp_name = tempfile.mkstemp(
        dir=str(root_resolved), prefix=_temp_file_prefix(destination), suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        imwrite(tmp_path, converted, **write_kwargs)
        # mkstemp creates mode 0600; published output should honour the umask.
        os.chmod(tmp_path, 0o666 & ~_current_umask())
        if params.overwrite:
            os.replace(tmp_path, destination)
        else:
            try:
                os.link(tmp_path, destination)
            except FileExistsError:
                raise FileExistsError(
                    f"Refusing to overwrite existing output {destination}: pass "
                    "overwrite=True to allow replacement."
                ) from None
            except OSError as exc:
                logger.debug(
                    "Hard-link publish failed for %s (%s); falling back to exclusive copy.",
                    destination,
                    exc,
                )
                try:
                    _publish_exclusive_copy(tmp_path, destination)
                except FileExistsError:
                    raise FileExistsError(
                        f"Refusing to overwrite existing output {destination}: pass "
                        "overwrite=True to allow replacement."
                    ) from None
            os.unlink(tmp_path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    logger.info(
        "Wrote %s (shape %s, axes %s, dtype %s).",
        destination,
        converted.shape,
        normalized_axes,
        converted.dtype,
    )
    return destination
