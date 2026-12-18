"""Tests for czi2tif.nd2_reader using deterministic ND2 fakes."""

import logging
import os
import xml.etree.ElementTree as ET
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner
from tifffile import TiffFile, imread

from czi2tif.czi2tif import main
from czi2tif.export import Calibration, ExportParams
from czi2tif.nd2_reader import (
    nd2_calibration,
    nd2_channel_names,
    nd2_frame_interval_s,
    process_nd2,
)
from czi2tif.read import SUPPORTED_SUFFIXES, process_file

VoxelSize = namedtuple("VoxelSize", "x y z")


class FakeND2File:
    """Deterministic stand-in for nd2.ND2File.

    The data array follows the order of ``sizes``. Selecting a position keeps
    a singleton P axis, matching ND2File.asarray(position=...).
    """

    def __init__(self, sizes, data, voxel=None, is_rgb=False, experiment=None, metadata=None):
        self._sizes = dict(sizes)
        self._data = np.asarray(data)
        expected_shape = tuple(self._sizes.values())
        if self._data.shape != expected_shape:
            raise ValueError(f"Fake data shape {self._data.shape} != sizes {expected_shape}.")
        self._voxel = voxel if voxel is not None else VoxelSize(0.5, 0.5, 2.0)
        self._is_rgb = is_rgb
        self._experiment = list(experiment) if experiment is not None else []
        self._metadata = metadata
        self.position_calls = []
        self.closed = False

    @property
    def sizes(self):
        return dict(self._sizes)

    @property
    def is_rgb(self):
        return self._is_rgb

    @property
    def experiment(self):
        return self._experiment

    @property
    def metadata(self):
        return self._metadata

    def voxel_size(self):
        return self._voxel

    def asarray(self, position=None):
        self.position_calls.append(position)
        labels = list(self._sizes)
        if position is not None and "P" in labels:
            index = labels.index("P")
            slicer = [slice(None)] * self._data.ndim
            slicer[index] = position
            return np.expand_dims(self._data[tuple(slicer)], axis=index)
        return self._data.copy()

    def close(self):
        self.closed = True


def _run_nd2(fake, tmp_path, name="sample.nd2", **params_kwargs):
    params = ExportParams(output_dir=tmp_path, **params_kwargs)
    with patch("czi2tif.nd2_reader.ND2File", return_value=fake):
        process_nd2(tmp_path / name, params)
    return params


def _channel_metadata(*names):
    return SimpleNamespace(
        channels=[SimpleNamespace(channel=SimpleNamespace(name=name)) for name in names]
    )


def _czi2tif_warnings(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name.startswith("czi2tif")
    ]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


class TestNd2Calibration:
    def test_xyz_micrometers(self):
        cal = nd2_calibration(VoxelSize(0.7040868, 0.5, 2.0))
        assert cal.pixel_size_x_um == pytest.approx(0.7040868)
        assert cal.pixel_size_y_um == pytest.approx(0.5)
        assert cal.z_step_um == pytest.approx(2.0)

    def test_include_z_false_drops_placeholder(self):
        cal = nd2_calibration(VoxelSize(0.7, 0.7, 1.0), include_z=False)
        assert cal.pixel_size_x_um == pytest.approx(0.7)
        assert cal.pixel_size_y_um == pytest.approx(0.7)
        assert cal.z_step_um is None

    def test_none_voxel_size_unknown(self):
        assert nd2_calibration(None) == Calibration()

    def test_malformed_voxel_size_unknown(self):
        assert nd2_calibration(object()) == Calibration()

    def test_mapping_voxel_size(self):
        cal = nd2_calibration({"x": 0.5, "y": 0.25, "z": 2.0})
        assert cal.pixel_size_x_um == pytest.approx(0.5)
        assert cal.pixel_size_y_um == pytest.approx(0.25)
        assert cal.z_step_um == pytest.approx(2.0)

    @pytest.mark.parametrize("bad", [None, 0, -1.0, float("nan"), float("inf"), "oops"])
    def test_invalid_entries_unknown(self, bad):
        cal = nd2_calibration(VoxelSize(bad, 0.25, 2.0))
        assert cal.pixel_size_x_um is None
        assert cal.pixel_size_y_um == pytest.approx(0.25)
        assert cal.z_step_um == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Grayscale ND2
# ---------------------------------------------------------------------------


class TestNd2FrameInterval:
    def _time_loop(self, period_ms=0.0, average_ms=0.0):
        return SimpleNamespace(
            type="TimeLoop",
            parameters=SimpleNamespace(
                periodMs=period_ms,
                periodDiff=SimpleNamespace(avg=average_ms),
            ),
        )

    def test_period_diff_average_preferred(self):
        fake = SimpleNamespace(experiment=[self._time_loop(2000.0, 250.0)])
        assert nd2_frame_interval_s(fake) == pytest.approx(0.25)

    def test_period_ms_fallback(self):
        fake = SimpleNamespace(experiment=[self._time_loop(period_ms=2000.0)])
        assert nd2_frame_interval_s(fake) == pytest.approx(2.0)

    def test_netime_loop_first_period(self):
        period = SimpleNamespace(
            periodMs=500.0,
            periodDiff=SimpleNamespace(avg=0.0),
        )
        loop = SimpleNamespace(
            type="NETimeLoop",
            parameters=SimpleNamespace(periods=[period]),
        )
        fake = SimpleNamespace(experiment=[loop])
        assert nd2_frame_interval_s(fake) == pytest.approx(0.5)

    def test_missing_experiment_is_unknown(self):
        assert nd2_frame_interval_s(SimpleNamespace()) is None
        assert nd2_frame_interval_s(SimpleNamespace(experiment=[])) is None

    @pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf"), "oops"])
    def test_invalid_interval_is_unknown(self, bad):
        loop = self._time_loop()
        loop.parameters.periodMs = bad
        assert nd2_frame_interval_s(SimpleNamespace(experiment=[loop])) is None

    def test_process_nd2_writes_finterval_from_time_loop(self, tmp_path):
        sizes = {"T": 2, "Y": 4, "X": 6}
        data = np.arange(2 * 4 * 6, dtype=np.uint16).reshape(2, 4, 6)
        fake = FakeND2File(sizes, data, experiment=[self._time_loop(500.0)])
        _run_nd2(fake, tmp_path)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.imagej_metadata["finterval"] == pytest.approx(0.5)

    def test_process_nd2_omits_finterval_without_time_loop(self, tmp_path):
        sizes = {"T": 2, "Y": 4, "X": 6}
        data = np.zeros((2, 4, 6), dtype=np.uint16)
        fake = FakeND2File(sizes, data)
        _run_nd2(fake, tmp_path)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert "finterval" not in tf.imagej_metadata

    def test_single_frame_ignores_time_loop(self, tmp_path):
        sizes = {"Y": 4, "X": 6}
        data = np.zeros((4, 6), dtype=np.uint16)
        fake = FakeND2File(sizes, data, experiment=[self._time_loop(500.0)])
        _run_nd2(fake, tmp_path, bit_depth=16)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert "finterval" not in tf.imagej_metadata

    def test_channel_labels_written_from_metadata(self, tmp_path):
        sizes = {"T": 2, "C": 2, "Y": 4, "X": 6}
        data = np.zeros((2, 2, 4, 6), dtype=np.uint16)
        fake = FakeND2File(sizes, data, metadata=_channel_metadata("DAPI", "GFP"))
        _run_nd2(fake, tmp_path, bit_depth=16)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.imagej_metadata["Labels"] == ["DAPI", "GFP"]

    def test_channel_labels_omitted_without_metadata(self, tmp_path):
        sizes = {"C": 2, "Y": 4, "X": 6}
        data = np.zeros((2, 4, 6), dtype=np.uint16)
        fake = FakeND2File(sizes, data)
        _run_nd2(fake, tmp_path, bit_depth=16)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert "Labels" not in tf.imagej_metadata

    def test_channel_labels_count_mismatch_omitted(self, tmp_path):
        sizes = {"C": 3, "Y": 4, "X": 6}
        data = np.zeros((3, 4, 6), dtype=np.uint16)
        fake = FakeND2File(sizes, data, metadata=_channel_metadata("DAPI", "GFP"))
        _run_nd2(fake, tmp_path, bit_depth=16)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert "Labels" not in tf.imagej_metadata


class TestNd2ChannelNames:
    def test_names_from_metadata_channels(self):
        fake = SimpleNamespace(metadata=_channel_metadata("DAPI", "GFP"))
        assert nd2_channel_names(fake) == ["DAPI", "GFP"]

    def test_mapping_metadata(self):
        fake = SimpleNamespace(metadata={"channels": [{"channel": {"name": "Cy5"}}]})
        assert nd2_channel_names(fake) == ["Cy5"]

    def test_missing_or_empty_metadata_unknown(self):
        assert nd2_channel_names(SimpleNamespace()) is None
        assert nd2_channel_names(SimpleNamespace(metadata=None)) is None
        assert nd2_channel_names(SimpleNamespace(metadata=SimpleNamespace(channels=None))) is None
        assert nd2_channel_names(SimpleNamespace(metadata=SimpleNamespace(channels=[]))) is None

    def test_blank_or_missing_channel_name_unknown(self):
        assert nd2_channel_names(SimpleNamespace(metadata=_channel_metadata("DAPI", ""))) is None
        missing = SimpleNamespace(
            channels=[SimpleNamespace(channel=SimpleNamespace())],
        )
        assert nd2_channel_names(SimpleNamespace(metadata=missing)) is None

    def test_malformed_channels_unknown(self):
        fake = SimpleNamespace(metadata=SimpleNamespace(channels=5))
        assert nd2_channel_names(fake) is None


class TestNd2Grayscale:
    def test_positions_tzc_assembly_and_calibration(self, tmp_path):
        sizes = {"P": 2, "T": 2, "C": 2, "Z": 2, "Y": 4, "X": 6}
        shape = tuple(sizes.values())
        data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
        fake = FakeND2File(sizes, data, voxel=VoxelSize(0.25, 0.5, 2.0))
        _run_nd2(fake, tmp_path)
        assert fake.closed is True
        for position in (0, 1):
            path = tmp_path / f"sample_{position}.tif"
            assert path.exists()
            with TiffFile(path) as tf:
                # sizes order is P, T, C, Z, Y, X; output order is T, Z, C, Y, X.
                expected = data[position].transpose(0, 2, 1, 3, 4)
                out = np.asarray(tf.asarray()).reshape(2, 2, 2, 4, 6)
                assert np.array_equal(out, expected)
                page = tf.pages[0]
                assert page.tags["XResolution"].value == (4, 1)
                assert page.tags["YResolution"].value == (2, 1)
                assert int(page.tags["ResolutionUnit"].value) == 5
                assert tf.imagej_metadata["spacing"] == 2.0
                assert tf.imagej_metadata["channels"] == 2
                assert tf.imagej_metadata["slices"] == 2
                assert tf.imagej_metadata["frames"] == 2
                assert tf.imagej_metadata["unit"] == "micron"

    def test_missing_tzc_dimensions_become_singletons(self, tmp_path):
        sizes = {"Y": 4, "X": 6}
        data = np.arange(24, dtype=np.uint16).reshape(4, 6)
        fake = FakeND2File(sizes, data, voxel=VoxelSize(0.5, 0.5, 9.0))
        _run_nd2(fake, tmp_path, bit_depth=16)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.series[0].axes == "YX"
            assert np.array_equal(tf.asarray(), data)
            assert "spacing" not in tf.imagej_metadata

    def test_axis_order_is_label_driven(self, tmp_path):
        sizes = {"C": 2, "P": 2, "Z": 2, "T": 2, "Y": 4, "X": 6}
        shape = tuple(sizes.values())
        data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
        fake = FakeND2File(sizes, data, voxel=VoxelSize(0.5, 0.5, 1.0))
        _run_nd2(fake, tmp_path, bit_depth=16)
        for position in (0, 1):
            with TiffFile(tmp_path / f"sample_{position}.tif") as tf:
                # Sizes order C, P, Z, T, Y, X -> T, Z, C, Y, X.
                selected = data[:, position, :, :, :, :]  # C, Z, T, Y, X
                expected = selected.transpose(2, 1, 0, 3, 4)
                out = np.asarray(tf.asarray()).reshape(2, 2, 2, 4, 6)
                assert np.array_equal(out, expected)

    def test_singleton_s_ignored(self, tmp_path):
        sizes = {"S": 1, "Y": 4, "X": 6}
        data = np.arange(24, dtype=np.uint16).reshape(1, 4, 6)
        fake = FakeND2File(sizes, data)
        _run_nd2(fake, tmp_path, bit_depth=16)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.series[0].axes == "YX"
            assert np.array_equal(tf.asarray(), data[0])


# ---------------------------------------------------------------------------
# RGB ND2
# ---------------------------------------------------------------------------


class TestNd2Rgb:
    def _bgr_data(self, shape=(4, 6), dtype=np.uint8):
        height, width = shape
        data = np.empty((height, width, 3), dtype=dtype)
        data[..., 0] = np.arange(height * width, dtype=dtype).reshape(height, width)
        data[..., 1] = 1
        data[..., 2] = 2
        return data

    def test_bgr_is_converted_to_rgb_and_dtype_preserved(self, tmp_path):
        data = self._bgr_data()
        fake = FakeND2File(
            {"Y": 4, "X": 6, "S": 3},
            data,
            voxel=VoxelSize(0.5, 0.25, 1.0),
            is_rgb=True,
        )
        _run_nd2(fake, tmp_path)
        assert fake.closed is True
        path = tmp_path / "sample_0.tif"
        with TiffFile(path) as tf:
            assert tf.series[0].axes == "YXS"
            assert tf.series[0].shape == (4, 6, 3)
            out = tf.asarray()
            assert out.dtype == np.uint8
            assert np.array_equal(out, data[..., ::-1])
            page = tf.pages[0]
            assert page.photometric == 2
            assert page.samplesperpixel == 3
            assert page.planarconfig == 1
            assert page.tags["XResolution"].value == (2, 1)
            assert page.tags["YResolution"].value == (4, 1)
            assert int(page.tags["ResolutionUnit"].value) == 5
            assert tf.imagej_metadata["unit"] == "micron"

    def test_reference_like_7040868_calibration(self, tmp_path):
        data = self._bgr_data((8, 10))
        fake = FakeND2File(
            {"Y": 8, "X": 10, "S": 3},
            data,
            voxel=VoxelSize(0.7040868, 0.7040868, 1.0),
            is_rgb=True,
        )
        _run_nd2(fake, tmp_path)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.series[0].axes == "YXS"
            assert tf.series[0].shape == (8, 10, 3)
            assert tf.asarray().dtype == np.uint8
            page = tf.pages[0]
            assert page.photometric == 2
            assert page.samplesperpixel == 3
            assert page.planarconfig == 1
            num_x, den_x = page.tags["XResolution"].value
            num_y, den_y = page.tags["YResolution"].value
            res_x = num_x / den_x
            res_y = num_y / den_y
            expected = 1.0 / 0.7040868
            assert res_x == pytest.approx(expected, rel=1e-6)
            assert res_y == pytest.approx(expected, rel=1e-6)
            assert abs(1.0 / res_x - 0.704087) <= 1e-6
            assert abs(1.0 / res_y - 0.704087) <= 1e-6
            assert int(page.tags["ResolutionUnit"].value) == 5
            assert tf.imagej_metadata["unit"] == "micron"
            assert "spacing" not in tf.imagej_metadata

    def test_time_axis_kept_with_rgb_samples_last(self, tmp_path):
        sizes = {"T": 2, "Y": 4, "X": 6, "S": 3}
        data = np.arange(2 * 4 * 6 * 3, dtype=np.uint8).reshape(2, 4, 6, 3)
        fake = FakeND2File(sizes, data, voxel=VoxelSize(0.5, 0.5, 1.0), is_rgb=True)
        _run_nd2(fake, tmp_path)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.series[0].axes == "TYXS"
            assert tf.series[0].shape == (2, 4, 6, 3)
            assert np.array_equal(tf.asarray(), data[..., ::-1])
            assert tf.imagej_metadata["frames"] == 2

    def test_rgb_channel_axis_in_older_nd2_sizes(self, tmp_path):
        sizes = {"C": 3, "Y": 4, "X": 6}
        data = np.empty((3, 4, 6), dtype=np.uint8)
        data[0] = 10  # B
        data[1] = 20  # G
        data[2] = 30  # R
        fake = FakeND2File(
            sizes,
            data,
            voxel=VoxelSize(0.5, 0.5, 1.0),
            is_rgb=True,
            metadata=_channel_metadata("Red", "Green", "Blue"),
        )
        _run_nd2(fake, tmp_path)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.series[0].axes == "YXS"
            expected = np.moveaxis(data[::-1], 0, -1)
            assert np.array_equal(tf.asarray(), expected)
            assert "Labels" not in tf.imagej_metadata

    def test_four_sample_bgra_swaps_only_colour_channels(self, tmp_path):
        sizes = {"Y": 4, "X": 5, "S": 4}
        data = np.zeros((4, 5, 4), dtype=np.uint8)
        data[..., 0] = 1
        data[..., 1] = 2
        data[..., 2] = 3
        data[..., 3] = 4
        fake = FakeND2File(sizes, data, is_rgb=True)
        _run_nd2(fake, tmp_path)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert tf.series[0].axes == "YXS"
            assert tf.series[0].shape == (4, 5, 4)
            assert np.array_equal(tf.asarray(), data[..., [2, 1, 0, 3]])

    def test_rgb_explicit_bit_depth_converts_and_writes_rgb_tags(self, tmp_path, caplog):
        caplog.set_level(logging.WARNING, logger="czi2tif")
        data = self._bgr_data()
        fake = FakeND2File(
            {"Y": 4, "X": 6, "S": 3},
            data,
            voxel=VoxelSize(0.5, 0.5, 1.0),
            is_rgb=True,
        )
        _run_nd2(fake, tmp_path, bit_depth=16)
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            out = tf.asarray()
            assert out.dtype == np.uint16
            assert np.array_equal(out, data[..., ::-1].astype(np.uint16))
            page = tf.pages[0]
            assert page.photometric == 2
            assert page.samplesperpixel == 3
            assert page.planarconfig == 1
            assert page.tags["XResolution"].value == (2, 1)
            assert int(page.tags["ResolutionUnit"].value) == 5
        messages = _czi2tif_warnings(caplog)
        assert len(messages) == 1
        assert "factor of 2" in messages[0]
        assert "adds no information" in messages[0]

    def test_rgb_unsupported_source_dtype_rejected_without_explicit_depth(self, tmp_path):
        sizes = {"Y": 4, "X": 6, "S": 3}
        data = np.zeros((4, 6, 3), dtype=np.int16)
        fake = FakeND2File(sizes, data, is_rgb=True)
        with pytest.raises(ValueError, match="Unsupported source dtype") as excinfo:
            _run_nd2(fake, tmp_path)
        assert "int16" in str(excinfo.value)
        assert "--bit-depth 32" in str(excinfo.value)
        assert fake.closed is True
        assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# Validation and output policy
# ---------------------------------------------------------------------------


class TestNd2Validation:
    @pytest.mark.parametrize(
        "sizes,data_shape,is_rgb,match",
        [
            ({"V": 2, "Y": 4, "X": 6}, (2, 4, 6), False, "Unsupported dimension 'V'"),
            ({"S": 2, "Y": 4, "X": 6}, (2, 4, 6), False, "Unsupported dimension 'S'"),
            ({"C": 2, "Y": 4, "X": 6}, (2, 4, 6), True, "Unsupported RGB channel"),
            ({"X": 6}, (6,), False, "no Y/X image plane"),
            ({"Y": 0, "X": 6}, (0, 6), False, "Invalid size"),
        ],
    )
    def test_invalid_layout_rejected_before_reads(self, tmp_path, sizes, data_shape, is_rgb, match):
        data = np.zeros(data_shape, dtype=np.uint8)
        fake = FakeND2File(sizes, data, is_rgb=is_rgb)
        with pytest.raises(ValueError, match=match):
            _run_nd2(fake, tmp_path)
        assert fake.position_calls == []
        assert fake.closed is True
        assert list(tmp_path.iterdir()) == []

    def test_shape_mismatch_rejected(self, tmp_path):
        class WrongShapeND2(FakeND2File):
            def asarray(self, position=None):
                self.position_calls.append(position)
                return np.zeros((3, 4), dtype=np.uint16)

        fake = WrongShapeND2({"Y": 4, "X": 6}, np.zeros((4, 6), dtype=np.uint16))
        with pytest.raises(ValueError, match="returned shape"):
            _run_nd2(fake, tmp_path, bit_depth=16)
        assert list(tmp_path.iterdir()) == []

    def test_existing_output_fails_before_position_read(self, tmp_path):
        sizes = {"P": 2, "Y": 4, "X": 6}
        data = np.arange(48, dtype=np.uint16).reshape(2, 4, 6)
        fake = FakeND2File(sizes, data)
        sentinel = b"existing"
        (tmp_path / "sample_0.tif").write_bytes(sentinel)
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            _run_nd2(fake, tmp_path, bit_depth=16)
        assert fake.position_calls == []
        assert fake.closed is True
        assert (tmp_path / "sample_0.tif").read_bytes() == sentinel

    def test_skip_existing_skips_only_existing_positions(self, tmp_path):
        sizes = {"P": 2, "Y": 4, "X": 6}
        data = np.arange(48, dtype=np.uint16).reshape(2, 4, 6)
        fake = FakeND2File(sizes, data)
        sentinel = b"existing"
        (tmp_path / "sample_0.tif").write_bytes(sentinel)
        _run_nd2(fake, tmp_path, bit_depth=16, skip_existing=True)
        assert fake.position_calls == [1]
        assert (tmp_path / "sample_0.tif").read_bytes() == sentinel
        with TiffFile(tmp_path / "sample_1.tif") as tf:
            assert np.array_equal(tf.asarray(), data[1])

    def test_overwrite_replaces_existing_position(self, tmp_path):
        sizes = {"P": 2, "Y": 4, "X": 6}
        data = np.arange(48, dtype=np.uint16).reshape(2, 4, 6)
        fake = FakeND2File(sizes, data)
        (tmp_path / "sample_0.tif").write_bytes(b"existing")
        _run_nd2(fake, tmp_path, bit_depth=16, overwrite=True)
        assert fake.position_calls == [0, 1]
        with TiffFile(tmp_path / "sample_0.tif") as tf:
            assert np.array_equal(tf.asarray(), data[0])


class TestNd2Dispatch:
    def test_supported_suffix_includes_nd2(self):
        assert ".nd2" in SUPPORTED_SUFFIXES

    @pytest.mark.parametrize("name", ["sample.nd2", "SAMPLE.ND2"])
    def test_process_file_dispatches_nd2(self, tmp_path, name):
        sizes = {"Y": 4, "X": 6}
        data = np.arange(24, dtype=np.uint16).reshape(4, 6)
        fake = FakeND2File(sizes, data)
        out = tmp_path / "out"
        with patch("czi2tif.nd2_reader.ND2File", return_value=fake):
            process_file(tmp_path / name, ExportParams(output_dir=out, bit_depth=16))
        assert (out / f"{Path(name).stem}_0.tif").exists()


# ---------------------------------------------------------------------------
# Optional ground-truth fixtures
# ---------------------------------------------------------------------------


class TestNd2Fixtures:
    def test_real_nd2_matches_nis_ground_truth(self, tmp_path):
        fixtures_value = os.environ.get("CZI2TIF_ND2_FIXTURES")
        if not fixtures_value:
            pytest.skip("CZI2TIF_ND2_FIXTURES is not set")
        fixtures = Path(fixtures_value)
        if not fixtures.is_dir():
            pytest.skip(f"CZI2TIF_ND2_FIXTURES directory does not exist: {fixtures}")
        pairs = [
            (nd2_path, fixtures / f"{nd2_path.stem}.ome.tif")
            for nd2_path in sorted(fixtures.glob("*.nd2"))
        ]
        pairs = [(nd2_path, gt_path) for nd2_path, gt_path in pairs if gt_path.is_file()]
        if not pairs:
            pytest.skip(f"No ND2 and OME-TIFF pairs in {fixtures}")

        expected_resolution = 1.0 / 0.7040868
        runner = CliRunner()
        for nd2_path, gt_path in pairs:
            out_dir = tmp_path / nd2_path.stem
            result = runner.invoke(main, [str(nd2_path), "-o", str(out_dir)])
            assert result.exit_code == 0, f"{nd2_path.name}: {result.output}"
            output_path = out_dir / f"{nd2_path.stem}_0.tif"
            assert output_path.exists(), nd2_path.name

            expected = imread(gt_path)
            actual = imread(output_path)
            assert expected.dtype == np.uint8, nd2_path.name
            assert actual.dtype == np.uint8, nd2_path.name
            assert actual.shape == expected.shape, nd2_path.name
            assert np.array_equal(actual, expected), f"{nd2_path.name}: RGB pixels differ"

            with TiffFile(output_path) as tf, TiffFile(gt_path) as reference:
                page = tf.pages[0]
                assert tf.series[0].axes == "YXS", nd2_path.name
                assert page.photometric == 2, nd2_path.name
                assert page.samplesperpixel == 3, nd2_path.name
                assert page.planarconfig == 1, nd2_path.name
                assert int(page.tags["ResolutionUnit"].value) == 5, nd2_path.name
                assert tf.imagej_metadata.get("unit") == "micron", nd2_path.name
                num_x, den_x = page.tags["XResolution"].value
                num_y, den_y = page.tags["YResolution"].value
                resolution_x = num_x / den_x
                resolution_y = num_y / den_y
                assert resolution_x == pytest.approx(expected_resolution, rel=1e-6)
                assert resolution_y == pytest.approx(expected_resolution, rel=1e-6)
                ome_root = ET.fromstring(reference.ome_metadata)
            pixels = next(elem for elem in ome_root.iter() if elem.tag.endswith("Pixels"))
            physical_x = float(pixels.attrib["PhysicalSizeX"])
            physical_y = float(pixels.attrib["PhysicalSizeY"])
            assert abs(1.0 / resolution_x - physical_x) <= 1e-6, nd2_path.name
            assert abs(1.0 / resolution_y - physical_y) <= 1e-6, nd2_path.name
