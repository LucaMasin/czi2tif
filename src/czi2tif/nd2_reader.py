"""Reader for Nikon ND2 microscopy files.

ND2 files are opened with the ``nd2`` package. Explicit axis sizes from
``ND2File.sizes`` drive plane assembly. Grayscale data is exported as
``(T, Z, C, Y, X)``; RGB samples are exported with a trailing ``S`` axis as
``(Y, X, S)`` or ``(T, Z, C, Y, X, S)``. Nikon colour camera data is stored in
BGR component order, so the first three samples are reversed to RGB when
``ND2File.is_rgb`` is true.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import List, Mapping, Sequence, Tuple

import numpy as np
from nd2 import ND2File

from czi2tif.export import (
    Calibration,
    ExportParams,
    prepare_destination,
    resolve_within_root,
    write_tiff,
)
from czi2tif.read import Pathlike, _common_plane_dtype

logger = logging.getLogger(__name__)

_SUPPORTED_DIMS = ("P", "T", "C", "Z", "Y", "X", "S")
_IMAGE_DIMS = ("T", "Z", "C", "Y", "X")
_RGB_SAMPLE_SIZES = (3, 4)


def _nd2_layout(
    nd2_file: object,
) -> Tuple[List[Tuple[str, int]], bool, bool, int | None]:
    """Validate ND2 sizes and return layout and RGB flags.

    Returns ``(entries, rgb, swap_bgr, samples_size)``. Older nd2 versions
    may expose RGB components through a ``C`` size equal to the component
    count when ``is_rgb`` is true; that axis is mapped to ``S`` here.
    """
    raw_sizes = nd2_file.sizes  # type: ignore[attr-defined]
    if not isinstance(raw_sizes, Mapping):
        raise ValueError(f"Expected ND2 sizes mapping, got {type(raw_sizes).__name__}.")
    entries: List[Tuple[str, int]] = []
    seen: set[str] = set()
    for raw_name, raw_size in raw_sizes.items():
        name = str(raw_name).upper()
        try:
            size = int(raw_size)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid size {raw_size!r} for ND2 dimension {name!r}.") from None
        if size < 1:
            raise ValueError(f"Invalid size {size} for ND2 dimension {name!r}.")
        if name in seen:
            raise ValueError(f"Duplicate ND2 dimension {name!r} in sizes.")
        if name not in _SUPPORTED_DIMS:
            if size > 1:
                raise ValueError(
                    f"Unsupported dimension {name!r} with size {size}: only grayscale "
                    "P/T/C/Z/Y/X data and RGB samples are supported (views, rotations, "
                    "illumination, and phase dimensions are rejected, not squeezed away)."
                )
            logger.debug("Ignoring singleton unsupported ND2 dimension %r.", name)
        seen.add(name)
        entries.append((name, size))

    sizes = dict(entries)
    if "Y" not in sizes or "X" not in sizes:
        raise ValueError("ND2 file has no Y/X image plane; pixel dimensions are required.")

    swap_bgr = bool(getattr(nd2_file, "is_rgb", False))
    samples_index: int | None = None
    samples_size: int | None = None
    if "S" in sizes:
        s_size = sizes["S"]
        if s_size in _RGB_SAMPLE_SIZES:
            samples_index = next(i for i, (name, _) in enumerate(entries) if name == "S")
            samples_size = s_size
        elif s_size != 1:
            raise ValueError(
                f"Unsupported dimension 'S' with size {s_size}: "
                "RGB samples must have 3 or 4 elements."
            )
    elif swap_bgr:
        if "C" not in sizes:
            raise ValueError("ND2 file reports RGB data but has no samples or channel dimension.")
        c_index = next(i for i, (name, _) in enumerate(entries) if name == "C")
        c_size = sizes["C"]
        if c_size not in _RGB_SAMPLE_SIZES:
            raise ValueError(
                f"Unsupported RGB channel dimension 'C' with size {c_size}: "
                "RGB samples must have 3 or 4 elements."
            )
        entries[c_index] = ("S", c_size)
        sizes = dict(entries)
        samples_index = c_index
        samples_size = c_size

    if swap_bgr and samples_index is None:
        raise ValueError("ND2 file reports RGB data but has no RGB samples dimension.")
    return entries, samples_size is not None, swap_bgr, samples_size


def _nd2_size_um(value: object, axis: str) -> float | None:
    if value is None:
        logger.debug("No ND2 %s calibration in voxel size.", axis)
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        logger.warning("Ignoring malformed ND2 %s calibration value %r.", axis, value)
        return None
    if not np.isfinite(number) or number <= 0:
        logger.warning("Ignoring non-positive or non-finite ND2 %s calibration %r.", axis, value)
        return None
    return number


def nd2_calibration(voxel_size: object, *, include_z: bool = True) -> Calibration:
    """Convert an nd2 ``VoxelSize`` tuple in micrometers to calibration.

    X and Y pixel sizes are read from the voxel size. Z spacing is used only
    when ``include_z`` is true, because single-plane ND2 files can carry a
    placeholder Z value even when there is no Z axis.
    """
    if voxel_size is None:
        logger.warning("No ND2 calibration; leaving image uncalibrated.")
        return Calibration()
    if isinstance(voxel_size, Mapping):
        x = voxel_size.get("x")
        y = voxel_size.get("y")
        z = voxel_size.get("z") if include_z else None
    else:
        try:
            x = getattr(voxel_size, "x")
            y = getattr(voxel_size, "y")
            z = getattr(voxel_size, "z") if include_z else None
        except AttributeError:
            logger.warning("Ignoring malformed ND2 voxel size %r.", voxel_size)
            return Calibration()
    return Calibration(
        pixel_size_x_um=_nd2_size_um(x, "X"),
        pixel_size_y_um=_nd2_size_um(y, "Y"),
        z_step_um=_nd2_size_um(z, "Z") if include_z else None,
    )


def _field(value: object, name: str) -> object:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _time_loop_period_ms(params: object) -> object | None:
    period_diff = _field(params, "periodDiff")
    average = _field(period_diff, "avg") if period_diff is not None else None
    if average:
        return average
    return _field(params, "periodMs")


def nd2_frame_interval_s(nd2_file: object) -> float | None:
    """Return the ND2 time loop interval in seconds, or None when absent."""
    experiment = getattr(nd2_file, "experiment", None)
    if experiment is None:
        return None
    try:
        loops = list(experiment)
    except TypeError:
        logger.warning("Ignoring malformed ND2 experiment metadata %r.", experiment)
        return None
    for loop in loops:
        loop_type = getattr(loop, "type", None)
        params = getattr(loop, "parameters", None)
        raw: object | None = None
        if loop_type == "TimeLoop":
            raw = _time_loop_period_ms(params)
        elif loop_type == "NETimeLoop":
            periods = _field(params, "periods")
            if periods:
                raw = _time_loop_period_ms(periods[0])
        else:
            continue
        if raw is None:
            continue
        try:
            milliseconds = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            logger.warning("Ignoring malformed ND2 time interval %r.", raw)
            return None
        seconds = milliseconds / 1000.0
        if not np.isfinite(seconds) or seconds <= 0:
            logger.warning("Ignoring non-positive or non-finite ND2 time interval %r.", raw)
            return None
        return seconds
    return None


def nd2_channel_names(nd2_file: object) -> List[str] | None:
    """Return ordered ND2 channel names from ``ND2File.metadata``.

    Missing, empty, or incomplete channel metadata returns ``None`` instead
    of inventing placeholder names.
    """
    metadata = getattr(nd2_file, "metadata", None)
    if metadata is None:
        return None
    channels = _field(metadata, "channels")
    if not channels:
        return None
    try:
        entries = list(channels)
    except TypeError:
        logger.warning("Ignoring malformed ND2 channel metadata %r.", channels)
        return None
    names: List[str] = []
    for index, entry in enumerate(entries):
        channel = _field(entry, "channel")
        name = _field(channel, "name") if channel is not None else _field(entry, "name")
        if not isinstance(name, str) or not name.strip():
            logger.warning("Ignoring ND2 channel names: channel %d has no name.", index)
            return None
        names.append(name)
    return names or None


def _nd2_position_array(
    nd2_file: object,
    entries: Sequence[Tuple[str, int]],
    position: int,
    *,
    rgb: bool,
    swap_bgr: bool,
    samples_size: int | None,
) -> Tuple[np.ndarray, str]:
    expected_labels = [name for name, _ in entries]
    expected_shape = [1 if name == "P" else size for name, size in entries]
    array = np.asarray(nd2_file.asarray(position=position))  # type: ignore[attr-defined]
    if array.shape != tuple(expected_shape):
        raise ValueError(
            f"ND2 read returned shape {array.shape}; expected {tuple(expected_shape)} "
            f"for axes {''.join(expected_labels)}."
        )

    slicer: List[slice | int] = []
    kept_labels: List[str] = []
    for name, _size in entries:
        if name in (*_IMAGE_DIMS, "S") and (name != "S" or rgb):
            slicer.append(slice(None))
            kept_labels.append(name)
        else:
            slicer.append(0)
    selected = np.asarray(array[tuple(slicer)])
    labels = list(kept_labels)

    if rgb:
        if not any(label in labels for label in ("T", "Z", "C")):
            target = ["Y", "X", "S"]
            out = np.moveaxis(selected, [labels.index(a) for a in target], range(3))
            axes = "YXS"
        else:
            for missing in ("T", "Z", "C"):
                if missing not in labels:
                    selected = np.expand_dims(selected, axis=0)
                    labels.insert(0, missing)
            target = ["T", "Z", "C", "Y", "X", "S"]
            out = np.moveaxis(selected, [labels.index(a) for a in target], range(6))
            axes = "TZCYXS"
        out = np.ascontiguousarray(out)
        if swap_bgr:
            if samples_size == 4:
                out = np.ascontiguousarray(out[..., [2, 1, 0, 3]])
            else:
                out = np.ascontiguousarray(out[..., ::-1])
    else:
        for missing in ("T", "Z", "C"):
            if missing not in labels:
                selected = np.expand_dims(selected, axis=0)
                labels.insert(0, missing)
        target = ["T", "Z", "C", "Y", "X"]
        out = np.moveaxis(selected, [labels.index(a) for a in target], range(5))
        out = np.ascontiguousarray(out)
        axes = "TZCYX"

    common_dtype = _common_plane_dtype([out.dtype])
    if common_dtype != out.dtype:
        out = out.astype(common_dtype)
    return out, axes


def process_nd2(nd2_path: Pathlike, export_params: ExportParams) -> None:
    """Convert one ND2 file; every position becomes its own TIFF."""
    path = Path(nd2_path)
    logger.info("Processing ND2 file: %s", path.name)
    nd2_file = ND2File(path)
    try:
        entries, rgb, swap_bgr, samples_size = _nd2_layout(nd2_file)
        n_positions = dict(entries).get("P", 1)
        include_z = any(name == "Z" and size > 1 for name, size in entries)
        include_t = any(name == "T" and size > 1 for name, size in entries)
        calibration = nd2_calibration(nd2_file.voxel_size(), include_z=include_z)
        if include_t:
            frame_interval_s = nd2_frame_interval_s(nd2_file)
            if frame_interval_s is not None:
                calibration = replace(calibration, frame_interval_s=frame_interval_s)
        channel_names = None
        if not rgb and dict(entries).get("C", 1) > 1:
            channel_names = nd2_channel_names(nd2_file)
        planned = [
            (
                position,
                resolve_within_root(export_params.output_dir, f"{path.stem}_{position}.tif"),
            )
            for position in range(n_positions)
        ]
        skipped: set[int] = set()
        for position, destination in planned:
            if prepare_destination(destination, export_params):
                skipped.add(position)
        for position, destination in planned:
            if position in skipped:
                continue
            logger.info("Processing ND2 position %d.", position)
            img, axes = _nd2_position_array(
                nd2_file,
                entries,
                position,
                rgb=rgb,
                swap_bgr=swap_bgr,
                samples_size=samples_size,
            )
            logger.info("Assembled ND2 position %d with shape %s.", position, img.shape)
            write_tiff(
                destination,
                img,
                axes,
                calibration,
                export_params,
                channel_names=channel_names,
            )
    finally:
        close = getattr(nd2_file, "close", None)
        if callable(close):
            close()
