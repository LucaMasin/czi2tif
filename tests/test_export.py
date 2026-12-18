"""Tests for the single TIFF export boundary (czi2tif.export)."""

import logging
import os
import stat
from pathlib import Path

import numpy as np
import pytest
from tifffile import TiffFile

from czi2tif.export import (
    Calibration,
    ExportParams,
    _temp_file_prefix,
    convert_dtype,
    normalize_axes,
    resolve_within_root,
    sanitize_filename_component,
    write_tiff,
)


def _read_back(path):
    with TiffFile(path) as tf:
        return tf.asarray(), tf.series[0].axes, tf.imagej_metadata, tf.pages[0]


def _czi2tif_warnings(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name.startswith("czi2tif")
    ]


class TestExportParams:
    def test_valid_params(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        assert params.output_dir == tmp_path
        assert params.bit_depth == 16
        assert params.overwrite is False

    def test_output_dir_coerced_to_path(self, tmp_path):
        params = ExportParams(output_dir=str(tmp_path), bit_depth=8)
        assert params.output_dir == tmp_path

    @pytest.mark.parametrize("bit_depth", [8, 16, 32])
    def test_supported_bit_depths(self, tmp_path, bit_depth):
        assert ExportParams(output_dir=tmp_path, bit_depth=bit_depth).bit_depth == bit_depth

    @pytest.mark.parametrize("bit_depth", [0, 7, 24, 64, -16, "16"])
    def test_invalid_bit_depth_rejected(self, tmp_path, bit_depth):
        with pytest.raises(ValueError, match="bit depth"):
            ExportParams(output_dir=tmp_path, bit_depth=bit_depth)

    def test_default_bit_depth_is_none(self, tmp_path):
        assert ExportParams(output_dir=tmp_path).bit_depth is None


class TestNormalizeAxes:
    def test_yx_passthrough(self):
        arr = np.zeros((4, 5), dtype=np.uint16)
        out, axes = normalize_axes(arr, "YX")
        assert axes == "YX"
        assert out.shape == (4, 5)

    def test_tzcyx_reordered(self):
        # Unequal lengths so transposes cannot pass accidentally.
        arr = np.zeros((2, 5, 3, 7, 4), dtype=np.uint16)  # C, X, Z, Y, T
        out, axes = normalize_axes(arr, "CXZYT")
        assert axes == "TZCYX"
        assert out.shape == (4, 3, 2, 7, 5)

    def test_missing_tzc_expanded_to_hyperstack(self):
        arr = np.zeros((3, 7, 5), dtype=np.uint16)  # Z, Y, X
        out, axes = normalize_axes(arr, "ZYX")
        assert axes == "TZCYX"
        assert out.shape == (1, 3, 1, 7, 5)

    def test_singleton_scene_dropped(self):
        arr = np.zeros((1, 2, 3), dtype=np.uint16)
        out, axes = normalize_axes(arr, "SYX")
        assert axes == "YX"
        assert out.shape == (2, 3)

    def test_no_channel_guessing_from_trailing_dims(self):
        # A trailing dimension of length 3 or 4 without an explicit C label
        # must never be interpreted as channels.
        arr = np.zeros((6, 3), dtype=np.uint8)
        out, axes = normalize_axes(arr, "YX")
        assert axes == "YX"
        assert out.shape == (6, 3)
        arr = np.zeros((6, 4), dtype=np.uint8)
        out, axes = normalize_axes(arr, "YX")
        assert axes == "YX"
        assert out.shape == (6, 4)
        # A leading T with trailing lengths 6/3 keeps its meaning exactly.
        arr = np.arange(2 * 6 * 3, dtype=np.uint8).reshape(2, 6, 3)
        out, axes = normalize_axes(arr, "TYX")
        assert axes == "TZCYX"
        assert out.shape == (2, 1, 1, 6, 3)
        assert np.array_equal(out[:, 0, 0], arr)

    def test_singleton_spatial_axes_survive(self):
        arr = np.zeros((1, 9), dtype=np.uint8)
        out, axes = normalize_axes(arr, "YX")
        assert axes == "YX"
        assert out.shape == (1, 9)
        arr = np.zeros((9, 1), dtype=np.uint8)
        out, axes = normalize_axes(arr, "YX")
        assert out.shape == (9, 1)

    def test_rgb_samples_accepted_when_explicit(self):
        arr = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
        out, axes = normalize_axes(arr, "AYX")
        assert axes == "YXS"
        assert out.shape == (4, 5, 3)
        assert np.array_equal(out, np.moveaxis(arr, 0, -1))
        out_s, axes_s = normalize_axes(out, "YXS")
        assert axes_s == "YXS"
        assert np.array_equal(out_s, out)
        arr4 = np.zeros((4, 5, 4), dtype=np.uint8)
        out4, axes4 = normalize_axes(arr4, "YXS")
        assert axes4 == "YXS"
        assert out4.shape == (4, 5, 4)

    def test_rgb_stack_axes_ending_in_yxs(self):
        arr = np.arange(2 * 3 * 4 * 5 * 3, dtype=np.uint16).reshape(2, 3, 4, 5, 3)
        out, axes = normalize_axes(arr, "TZYXS")
        assert axes == "TZCYXS"
        assert out.shape == (2, 3, 1, 4, 5, 3)
        reordered = arr.transpose(4, 3, 0, 2, 1)  # S, X, T, Y, Z
        out2, axes2 = normalize_axes(reordered, "SXTYZ")
        assert axes2 == "TZCYXS"
        assert out2.shape == (2, 3, 1, 4, 5, 3)
        assert np.array_equal(out2, out)

    @pytest.mark.parametrize("label", ["S", "A"])
    @pytest.mark.parametrize("size", [2, 5])
    def test_rgb_samples_invalid_size_rejected(self, label, size):
        with pytest.raises(ValueError, match=f"Unsupported dimension '{label}'"):
            normalize_axes(np.zeros((size, 4, 5), dtype=np.uint8), f"{label}YX")

    def test_multiple_samples_axes_rejected(self):
        with pytest.raises(ValueError, match="Multiple RGB samples"):
            normalize_axes(np.zeros((3, 4, 5, 3), dtype=np.uint8), "AYXS")

    def test_view_rotation_rejected(self):
        with pytest.raises(ValueError, match="Unsupported dimension 'V'"):
            normalize_axes(np.zeros((2, 4, 5), dtype=np.uint8), "VYX")

    def test_mosaic_tile_rejected_when_not_singleton(self):
        with pytest.raises(ValueError, match="Unsupported dimension 'M'"):
            normalize_axes(np.zeros((2, 4, 5), dtype=np.uint8), "MYX")

    def test_missing_spatial_axes_rejected(self):
        with pytest.raises(ValueError, match="both Y and X"):
            normalize_axes(np.zeros((2, 3), dtype=np.uint8), "TC")

    def test_axes_shape_mismatch_rejected(self):
        with pytest.raises(ValueError, match="do not match"):
            normalize_axes(np.zeros((2, 3), dtype=np.uint8), "ZYX")

    def test_duplicate_labels_rejected(self):
        with pytest.raises(ValueError, match="Duplicate"):
            normalize_axes(np.zeros((2, 2), dtype=np.uint8), "YY")


class TestConvertDtype:
    def test_identity(self):
        arr = np.arange(10, dtype=np.uint16)
        out = convert_dtype(arr, 16)
        assert out.dtype == np.uint16
        assert np.array_equal(out, arr)

    def test_bit_depth_selects_dtype(self):
        arr = np.arange(10, dtype=np.uint16)
        assert convert_dtype(arr, 8).dtype == np.uint8
        assert convert_dtype(np.arange(10, dtype=np.uint8), 16).dtype == np.uint16
        assert convert_dtype(arr, 32).dtype == np.float32

    def test_values_preserved_on_widening(self):
        arr = (np.arange(100, dtype=np.uint8) * 2).astype(np.uint8)
        out = convert_dtype(arr, 16)
        assert out.dtype == np.uint16
        assert np.array_equal(out, arr)

    def test_narrowing_out_of_range_rejected(self):
        arr = np.array([0, 255, 256], dtype=np.uint16)
        with pytest.raises(ValueError, match="out-of-range"):
            convert_dtype(arr, 8)

    def test_negative_to_uint_rejected(self):
        with pytest.raises(ValueError, match="out-of-range"):
            convert_dtype(np.array([-1, 5], dtype=np.int16), 16)

    def test_float_to_uint_rejected(self):
        with pytest.raises(ValueError, match="lossy"):
            convert_dtype(np.array([1.0, 2.0], dtype=np.float32), 16)

    def test_float_to_float32_allowed(self):
        out = convert_dtype(np.array([1.5, 2.5], dtype=np.float64), 32)
        assert out.dtype == np.float32
        assert np.allclose(out, [1.5, 2.5])

    def test_lossy_conversion_to_float32_rejected(self):
        with pytest.raises(ValueError, match="lossy"):
            convert_dtype(np.array([2**53 + 1], dtype=np.uint64), 32)

    def test_nan_conversion_to_float32_is_allowed(self):
        out = convert_dtype(np.array([np.nan], dtype=np.float64), 32)
        assert np.isnan(out[0])

    def test_complex_rejected(self):
        with pytest.raises(ValueError, match="only real numeric"):
            convert_dtype(np.zeros(4, dtype=np.complex64), 32)

    def test_invalid_bit_depth_rejected(self):
        with pytest.raises(ValueError, match="bit depth"):
            convert_dtype(np.zeros(4, dtype=np.uint8), 24)


class TestBitDepthWarnings:
    @pytest.mark.parametrize(
        ("source_dtype", "bit_depth", "target_name", "factor"),
        [
            (np.uint8, 16, "uint16", 2),
            (np.uint8, 32, "float32", 4),
            (np.uint16, 32, "float32", 2),
        ],
    )
    def test_explicit_widening_warns_once_per_file(
        self, tmp_path, caplog, source_dtype, bit_depth, target_name, factor
    ):
        caplog.set_level(logging.WARNING, logger="czi2tif")
        # Several time points: the warning belongs to the file, not each plane.
        arr = np.zeros((8, 3, 4), dtype=source_dtype)
        out = write_tiff(
            tmp_path / "wide.tif",
            arr,
            "TYX",
            Calibration(),
            ExportParams(output_dir=tmp_path, bit_depth=bit_depth),
        )
        data, _, _, _ = _read_back(out)
        assert data.dtype == np.dtype(target_name)
        messages = _czi2tif_warnings(caplog)
        assert len(messages) == 1
        assert f"factor of {factor}" in messages[0]
        assert "adds no information" in messages[0]
        if target_name == "float32":
            assert "exact" in messages[0]

    def test_explicit_lossless_narrowing_warns_values_fit(self, tmp_path, caplog):
        caplog.set_level(logging.WARNING, logger="czi2tif")
        arr = np.arange(12, dtype=np.uint16).reshape(3, 4)
        out = write_tiff(
            tmp_path / "narrow.tif",
            arr,
            "YX",
            Calibration(),
            ExportParams(output_dir=tmp_path, bit_depth=8),
        )
        data, _, _, _ = _read_back(out)
        assert data.dtype == np.uint8
        messages = _czi2tif_warnings(caplog)
        assert len(messages) == 1
        assert "allowed because all values fit" in messages[0]

    def test_explicit_matching_bit_depth_does_not_warn(self, tmp_path, caplog):
        caplog.set_level(logging.WARNING, logger="czi2tif")
        write_tiff(
            tmp_path / "same.tif",
            np.zeros((3, 4), dtype=np.uint16),
            "YX",
            Calibration(),
            ExportParams(output_dir=tmp_path, bit_depth=16),
        )
        assert _czi2tif_warnings(caplog) == []

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
    def test_default_native_depth_does_not_warn(self, tmp_path, caplog, dtype):
        caplog.set_level(logging.WARNING, logger="czi2tif")
        write_tiff(
            tmp_path / "native.tif",
            np.zeros((3, 4), dtype=dtype),
            "YX",
            Calibration(),
            ExportParams(output_dir=tmp_path),
        )
        assert _czi2tif_warnings(caplog) == []


class TestWriteTiff:
    def test_round_trip_values_dtype_axes(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        arr = np.arange(2 * 3 * 2 * 4 * 5, dtype=np.uint16).reshape(2, 3, 2, 4, 5)
        out = write_tiff(
            tmp_path / "stack.tif",
            arr,
            "TZCYX",
            Calibration(pixel_size_x_um=0.25, pixel_size_y_um=0.5, z_step_um=2.0),
            params,
        )
        data, axes, ij, page = _read_back(out)
        assert axes == "TZCYX"
        assert data.dtype == np.uint16
        assert np.array_equal(data, arr)
        assert ij["channels"] == 2
        assert ij["slices"] == 3
        assert ij["frames"] == 2

    def test_rgb_default_preserves_uint8_source(self, tmp_path):
        params = ExportParams(output_dir=tmp_path)
        arr = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        out = write_tiff(
            tmp_path / "rgb.tif",
            arr,
            "YXS",
            Calibration(pixel_size_x_um=0.5, pixel_size_y_um=0.25),
            params,
        )
        with TiffFile(out) as tf:
            assert tf.series[0].axes == "YXS"
            assert tf.series[0].shape == (4, 5, 3)
            assert np.array_equal(tf.asarray(), arr)
            page = tf.pages[0]
            assert tf.asarray().dtype == np.uint8
            assert page.photometric == 2
            assert page.samplesperpixel == 3
            assert page.planarconfig == 1
            assert page.tags["XResolution"].value == (2, 1)
            assert page.tags["YResolution"].value == (4, 1)
            assert int(page.tags["ResolutionUnit"].value) == 5
            assert tf.imagej_metadata["unit"] == "micron"

    @pytest.mark.parametrize("dtype", [np.uint16, np.float32])
    def test_rgb_default_preserves_wider_source_dtype(self, tmp_path, dtype):
        params = ExportParams(output_dir=tmp_path)
        arr = np.arange(4 * 5 * 3, dtype=np.float32).reshape(4, 5, 3).astype(dtype)
        out = write_tiff(
            tmp_path / f"rgb_{dtype.__name__}.tif",
            arr,
            "YXS",
            Calibration(pixel_size_x_um=0.5, pixel_size_y_um=0.5),
            params,
        )
        data, axes, _, page = _read_back(out)
        assert axes == "YXS"
        assert data.dtype == dtype
        assert np.array_equal(data, arr)
        assert page.photometric == 2
        assert page.samplesperpixel == 3
        assert page.planarconfig == 1
        assert page.tags["XResolution"].value == (2, 1)
        assert int(page.tags["ResolutionUnit"].value) == 5

    @pytest.mark.parametrize("dtype", [np.int16, np.int32, np.float64])
    def test_rgb_default_unsupported_source_dtype_rejected(self, tmp_path, dtype):
        params = ExportParams(output_dir=tmp_path)
        arr = np.zeros((4, 5, 3), dtype=dtype)
        with pytest.raises(ValueError, match="Unsupported source dtype") as excinfo:
            write_tiff(tmp_path / "rgb.tif", arr, "YXS", Calibration(), params)
        assert np.dtype(dtype).name in str(excinfo.value)
        assert "--bit-depth 32" in str(excinfo.value)
        assert list(tmp_path.iterdir()) == []

    def test_rgb_explicit_bit_depth_applies_lossless_conversion(self, tmp_path):
        arr = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        out = write_tiff(
            tmp_path / "rgb16.tif",
            arr,
            "YXS",
            Calibration(pixel_size_x_um=0.5, pixel_size_y_um=0.5),
            ExportParams(output_dir=tmp_path, bit_depth=16),
        )
        data, axes, _, page = _read_back(out)
        assert axes == "YXS"
        assert data.dtype == np.uint16
        assert np.array_equal(data, arr)
        assert page.photometric == 2
        assert page.samplesperpixel == 3
        assert page.planarconfig == 1
        assert page.tags["XResolution"].value == (2, 1)
        assert int(page.tags["ResolutionUnit"].value) == 5

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
    def test_default_bit_depth_preserves_grayscale_source_dtype(self, tmp_path, dtype):
        arr = np.arange(12, dtype=dtype).reshape(3, 4)
        out = write_tiff(
            tmp_path / f"gray_{np.dtype(dtype).name}.tif",
            arr,
            "YX",
            Calibration(),
            ExportParams(output_dir=tmp_path),
        )
        data, axes, _, _ = _read_back(out)
        assert axes == "YX"
        assert data.dtype == dtype
        assert np.array_equal(data, arr)

    @pytest.mark.parametrize(("axes", "shape"), [("YX", (2, 3)), ("YXS", (2, 3, 3))])
    def test_default_bit_depth_bool_becomes_uint8(self, tmp_path, axes, shape):
        arr = (np.arange(np.prod(shape)) % 2 == 0).reshape(shape)
        out = write_tiff(
            tmp_path / f"bool_{axes}.tif",
            arr,
            axes,
            Calibration(),
            ExportParams(output_dir=tmp_path),
        )
        data, out_axes, _, _ = _read_back(out)
        assert out_axes == axes
        assert data.dtype == np.uint8
        assert np.array_equal(data, arr.astype(np.uint8))

    @pytest.mark.parametrize(
        "dtype",
        [np.int8, np.int16, np.uint32, np.int64, np.uint64, np.float16, np.float64],
    )
    def test_default_bit_depth_unsupported_source_dtype_rejected(self, tmp_path, dtype):
        arr = np.zeros((3, 4), dtype=dtype)
        with pytest.raises(ValueError, match="Unsupported source dtype") as excinfo:
            write_tiff(
                tmp_path / "unsupported.tif",
                arr,
                "YX",
                Calibration(),
                ExportParams(output_dir=tmp_path),
            )
        message = str(excinfo.value)
        assert np.dtype(dtype).name in message
        assert "--bit-depth 32" in message
        assert list(tmp_path.iterdir()) == []

    def test_default_bit_depth_non_numeric_source_dtype_rejected(self, tmp_path):
        arr = np.zeros((3, 4), dtype=np.complex64)
        with pytest.raises(ValueError, match="only real numeric"):
            write_tiff(
                tmp_path / "complex.tif",
                arr,
                "YX",
                Calibration(),
                ExportParams(output_dir=tmp_path),
            )
        assert list(tmp_path.iterdir()) == []

    def test_distinct_anisotropic_calibration(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        arr = np.zeros((2, 3, 4), dtype=np.uint16)
        out = write_tiff(
            tmp_path / "cal.tif",
            arr,
            "ZYX",
            Calibration(pixel_size_x_um=0.25, pixel_size_y_um=0.5, z_step_um=2.0),
            params,
        )
        _, _, ij, page = _read_back(out)
        # TIFF resolution is pixels per micrometer (reciprocal of pixel size).
        assert page.tags["XResolution"].value == (4, 1)
        assert page.tags["YResolution"].value == (2, 1)
        assert ij["unit"] == "micron"
        # ImageJ spacing is the physical Z step in micrometers (scalar).
        assert ij["spacing"] == 2.0

    def test_2d_image_has_no_z_spacing(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=8)
        out = write_tiff(
            tmp_path / "flat.tif",
            np.arange(12, dtype=np.uint8).reshape(3, 4),
            "YX",
            Calibration(pixel_size_x_um=0.5, pixel_size_y_um=0.5, z_step_um=9.0),
            params,
        )
        _, axes, ij, _ = _read_back(out)
        assert axes == "YX"
        assert "spacing" not in ij

    def test_time_series_frame_interval_written(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "timed.tif",
            np.zeros((3, 1, 1, 2, 4), dtype=np.uint16),
            "TZCYX",
            Calibration(frame_interval_s=0.25),
            params,
        )
        _, _, ij, _ = _read_back(out)
        assert ij["finterval"] == pytest.approx(0.25)

    def test_time_series_without_interval_omits_finterval(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "untimed.tif",
            np.zeros((3, 1, 1, 2, 4), dtype=np.uint16),
            "TZCYX",
            Calibration(),
            params,
        )
        _, _, ij, _ = _read_back(out)
        assert "finterval" not in ij

    def test_single_frame_has_no_frame_interval(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "oneframe.tif",
            np.zeros((1, 1, 1, 2, 4), dtype=np.uint16),
            "TZCYX",
            Calibration(frame_interval_s=0.25),
            params,
        )
        _, _, ij, _ = _read_back(out)
        assert "finterval" not in ij

    @pytest.mark.parametrize("names", [["DAPI", "GFP"], ("DAPI", "GFP")])
    def test_channel_names_written_as_imagej_labels(self, tmp_path, names):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "channels.tif",
            np.zeros((2, 2, 2, 4, 5), dtype=np.uint16),
            "TZCYX",
            Calibration(),
            params,
            channel_names=names,
        )
        _, _, ij, _ = _read_back(out)
        assert ij["Labels"] == ["DAPI", "GFP"]

    def test_channel_names_omitted_for_rgb_output(self, tmp_path):
        params = ExportParams(output_dir=tmp_path)
        out = write_tiff(
            tmp_path / "rgb.tif",
            np.zeros((4, 5, 3), dtype=np.uint8),
            "YXS",
            Calibration(),
            params,
            channel_names=["Red", "Green", "Blue"],
        )
        _, _, ij, _ = _read_back(out)
        assert "Labels" not in ij

    def test_channel_names_omitted_for_single_channel_output(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "single.tif",
            np.zeros((1, 1, 1, 4, 5), dtype=np.uint16),
            "TZCYX",
            Calibration(),
            params,
            channel_names=["DAPI"],
        )
        _, _, ij, _ = _read_back(out)
        assert "Labels" not in ij

    @pytest.mark.parametrize("names", [["DAPI"], ["DAPI", ""], ["DAPI", None]])
    def test_invalid_channel_names_omitted(self, tmp_path, names):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "badlabels.tif",
            np.zeros((1, 1, 2, 4, 5), dtype=np.uint16),
            "TZCYX",
            Calibration(),
            params,
            channel_names=names,
        )
        _, _, ij, _ = _read_back(out)
        assert "Labels" not in ij

    def test_unknown_calibration_omitted_not_fabricated(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "nocal.tif",
            np.zeros((2, 3, 4), dtype=np.uint16),
            "ZYX",
            Calibration(),
            params,
        )
        _, _, ij, page = _read_back(out)
        assert "spacing" not in ij
        assert "unit" not in ij
        # No measured calibration: tifffile defaults (1 px/unit, unit NONE).
        assert page.tags["XResolution"].value == (1, 1)
        assert page.tags["YResolution"].value == (1, 1)
        assert int(page.tags["ResolutionUnit"].value) == 1

    def test_partial_xy_calibration_omitted(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "partial.tif",
            np.zeros((3, 4), dtype=np.uint16),
            "YX",
            Calibration(pixel_size_x_um=0.5),
            params,
        )
        _, _, _, page = _read_back(out)
        assert page.tags["XResolution"].value == (1, 1)
        assert int(page.tags["ResolutionUnit"].value) == 1

    @pytest.mark.parametrize("bit_depth, dtype", [(8, np.uint8), (16, np.uint16), (32, np.float32)])
    def test_bit_depth_observable_in_output(self, tmp_path, bit_depth, dtype):
        params = ExportParams(output_dir=tmp_path, bit_depth=bit_depth)
        out = write_tiff(
            tmp_path / f"b{bit_depth}.tif",
            np.zeros((3, 4), dtype=np.uint16),
            "YX",
            Calibration(),
            params,
        )
        data, _, _, _ = _read_back(out)
        assert data.dtype == dtype

    def test_all_singleton_nonspatial_axes(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        out = write_tiff(
            tmp_path / "single.tif",
            np.full((1, 1, 1, 1, 1), 7, dtype=np.uint16),
            "TZCYX",
            Calibration(),
            params,
        )
        data, _, _, _ = _read_back(out)
        assert data.max() == 7

    def test_y_equals_1_and_x_equals_1(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        for shape in [(1, 9), (9, 1), (1, 1)]:
            out = write_tiff(
                tmp_path / f"s{shape[0]}x{shape[1]}.tif",
                np.ones(shape, dtype=np.uint16),
                "YX",
                Calibration(),
                params,
            )
            data, _, _, _ = _read_back(out)
            assert data.shape == shape

    def test_existing_output_refused_by_default(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        dest = tmp_path / "out.tif"
        write_tiff(dest, np.zeros((3, 4), dtype=np.uint16), "YX", Calibration(), params)
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            write_tiff(dest, np.ones((3, 4), dtype=np.uint16), "YX", Calibration(), params)
        # Original content untouched.
        data, _, _, _ = _read_back(dest)
        assert data.max() == 0

    def test_overwrite_allowed_when_requested(self, tmp_path):
        write_tiff(
            tmp_path / "out.tif",
            np.zeros((3, 4), dtype=np.uint16),
            "YX",
            Calibration(),
            ExportParams(output_dir=tmp_path, bit_depth=16),
        )
        out = write_tiff(
            tmp_path / "out.tif",
            np.ones((3, 4), dtype=np.uint16),
            "YX",
            Calibration(),
            ExportParams(output_dir=tmp_path, bit_depth=16, overwrite=True),
        )
        data, _, _, _ = _read_back(out)
        assert data.min() == 1

    def test_publish_race_still_refuses_and_cleans_up(self, tmp_path, monkeypatch):
        import os as _os

        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        dest = tmp_path / "race.tif"

        def _raise(*args, **kwargs):
            raise FileExistsError(17, "simulated race")

        monkeypatch.setattr(_os, "link", _raise)
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            write_tiff(dest, np.zeros((3, 4), dtype=np.uint16), "YX", Calibration(), params)
        assert not dest.exists()
        assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []

    def test_hard_link_failure_falls_back_to_exclusive_copy(self, tmp_path, monkeypatch):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        dest = tmp_path / "fallback.tif"
        arr = np.arange(12, dtype=np.uint16).reshape(3, 4)

        def _no_hard_links(*args, **kwargs):
            raise OSError(1, "simulated filesystem without hard links")

        monkeypatch.setattr(os, "link", _no_hard_links)
        out = write_tiff(dest, arr, "YX", Calibration(), params)
        assert out == dest.resolve()
        data, _, _, _ = _read_back(out)
        assert np.array_equal(data, arr)
        assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []

    def test_hard_link_fallback_never_overwrites_existing_file(self, tmp_path, monkeypatch):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        dest = tmp_path / "fallback-race.tif"

        def _link_creates_race(*args, **kwargs):
            Path(args[1]).write_bytes(b"existing")
            raise OSError(1, "simulated filesystem without hard links")

        monkeypatch.setattr(os, "link", _link_creates_race)
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            write_tiff(dest, np.zeros((3, 4), dtype=np.uint16), "YX", Calibration(), params)
        assert dest.read_bytes() == b"existing"
        assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []

    @pytest.mark.skipif(os.name == "nt", reason="POSIX umask and permission bits")
    def test_published_file_honours_umask(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        previous = os.umask(0o022)
        try:
            out = write_tiff(
                tmp_path / "umask.tif",
                np.zeros((3, 4), dtype=np.uint16),
                "YX",
                Calibration(),
                params,
            )
        finally:
            os.umask(previous)
        assert stat.S_IMODE(out.stat().st_mode) == 0o644

    @pytest.mark.skipif(os.name == "nt", reason="POSIX umask and permission bits")
    def test_overwritten_file_honours_umask(self, tmp_path):
        write_tiff(
            tmp_path / "umask.tif",
            np.zeros((3, 4), dtype=np.uint16),
            "YX",
            Calibration(),
            ExportParams(output_dir=tmp_path, bit_depth=16),
        )
        previous = os.umask(0o077)
        try:
            out = write_tiff(
                tmp_path / "umask.tif",
                np.ones((3, 4), dtype=np.uint16),
                "YX",
                Calibration(),
                ExportParams(output_dir=tmp_path, bit_depth=16, overwrite=True),
            )
        finally:
            os.umask(previous)
        assert stat.S_IMODE(out.stat().st_mode) == 0o600

    def test_no_temporary_files_left_behind(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        write_tiff(
            tmp_path / "a.tif", np.zeros((3, 4), dtype=np.uint16), "YX", Calibration(), params
        )
        with pytest.raises(FileExistsError):
            write_tiff(
                tmp_path / "a.tif", np.zeros((3, 4), dtype=np.uint16), "YX", Calibration(), params
            )
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.tif"]

    def test_failed_write_leaves_no_output(self, tmp_path):
        with pytest.raises(ValueError, match="out-of-range"):
            write_tiff(
                tmp_path / "bad.tif",
                np.array([0, 999], dtype=np.uint16).reshape(1, 2),
                "YX",
                Calibration(),
                ExportParams(output_dir=tmp_path, bit_depth=8),
            )
        assert not (tmp_path / "bad.tif").exists()
        assert list(tmp_path.iterdir()) == []

    def test_path_escape_rejected(self, tmp_path):
        params = ExportParams(output_dir=tmp_path / "out", bit_depth=16)
        with pytest.raises(ValueError, match="escapes output directory"):
            write_tiff(
                tmp_path / "elsewhere.tif",
                np.zeros((3, 4), dtype=np.uint16),
                "YX",
                Calibration(),
                params,
            )

    def test_non_tif_extension_rejected(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with pytest.raises(ValueError, match=r"\.tif"):
            write_tiff(
                tmp_path / "out.png",
                np.zeros((3, 4), dtype=np.uint16),
                "YX",
                Calibration(),
                params,
            )


class TestCalibrationValidation:
    def test_non_numeric_calibration_validated_to_unknown(self):
        cal = Calibration(pixel_size_x_um="not-a-number", pixel_size_y_um=0.5, z_step_um=2.0)
        assert cal.validated().pixel_size_x_um is None
        assert cal.validated().pixel_size_y_um == 0.5

    def test_unstringifiable_calibration_validated_to_unknown(self):
        assert Calibration(pixel_size_x_um=object()).validated().pixel_size_x_um is None

    def test_nonpositive_calibration_validated_to_unknown(self):
        cal = Calibration(pixel_size_x_um=-1.0, pixel_size_y_um=float("inf"), z_step_um=0.0)
        assert cal.validated() == Calibration()

    @pytest.mark.parametrize("bad", [0.0, -0.5, float("inf"), float("nan"), "oops"])
    def test_invalid_frame_interval_validated_to_unknown(self, bad):
        assert Calibration(frame_interval_s=bad).validated().frame_interval_s is None


class TestConvertDtypeEdgeCases:
    def test_datetime_dtype_rejected(self):
        arr = np.array(["2020-01-01"], dtype="datetime64[D]")
        with pytest.raises(ValueError, match="only real numeric|as 32-bit float"):
            convert_dtype(arr, 32)
        with pytest.raises(ValueError, match="only real numeric|as uint"):
            convert_dtype(arr, 16)


class TestNaming:
    def test_separators_neutralized(self):
        assert "/" not in sanitize_filename_component("a/b\\c")
        assert sanitize_filename_component("../x") not in (".", "..", "../x")

    def test_empty_and_dot_segments(self):
        assert sanitize_filename_component("") == "image"
        assert sanitize_filename_component(".") == "image"
        assert sanitize_filename_component("..") == "image"

    def test_reserved_names_prefixed(self):
        assert sanitize_filename_component("CON") == "_CON"
        assert sanitize_filename_component("nul") == "_nul"

    def test_long_names_truncated(self):
        assert len(sanitize_filename_component("a" * 500)) <= 120

    def test_dot_heavy_and_reserved_edge_cases(self):
        assert sanitize_filename_component("...") == "image"
        assert sanitize_filename_component("CON...") == "_CON"
        assert sanitize_filename_component("  spaced  ") == "spaced"

    @pytest.mark.parametrize("char", list('<>:"/\\|?*'))
    def test_windows_reserved_characters_replaced(self, char):
        cleaned = sanitize_filename_component(f"a{char}b")
        assert cleaned == "a_b"

    @pytest.mark.parametrize("code", range(0x20))
    def test_control_characters_replaced(self, code):
        char = chr(code)
        cleaned = sanitize_filename_component(f"a{char}b")
        assert char not in cleaned
        assert cleaned == "a_b"

    @pytest.mark.parametrize("char", list('<>:"/\\|?*') + [chr(c) for c in range(0x20)])
    def test_temp_file_prefix_is_safe(self, char):
        prefix = _temp_file_prefix(Path(f"a{char}b.tif"))
        assert prefix.endswith(".")
        assert char not in prefix
        assert all(ord(c) >= 0x20 and c not in '<>:"/\\|?*' for c in prefix)

    def test_resolve_within_root(self, tmp_path):
        out = resolve_within_root(tmp_path, "sub", "a.tif")
        assert str(out).startswith(str(tmp_path.resolve()))
        with pytest.raises(ValueError, match="escapes"):
            resolve_within_root(tmp_path, "..", "evil.tif")
