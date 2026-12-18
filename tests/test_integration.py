"""Pipeline tests: reader fakes -> real TIFF writer -> real TIFF reader."""

import logging
import xml.etree.ElementTree as ET
from collections import namedtuple
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner
from tifffile import TiffFile

from czi2tif.czi2tif import main
from czi2tif.export import ExportParams
from czi2tif.read import process_file


def _plane(base, h=4, w=6):
    return (base + np.arange(h * w, dtype=np.uint16).reshape(h, w)).astype(np.uint16)


class FakeCzi:
    def __init__(self):
        self._dims = "STCZYX"
        self.meta = ET.fromstring(
            "<root>"
            '<Distance Id="X"><Value>2.5e-7</Value></Distance>'
            '<Distance Id="Y"><Value>5.0e-7</Value></Distance>'
            '<Distance Id="Z"><Value>2.0e-6</Value></Distance>'
            "</root>"
        )

    @property
    def dims(self):
        return self._dims

    def get_dims_shape(self):
        return [{"S": (0, 2), "T": (0, 1), "C": (0, 2), "Z": (0, 2)}]

    def read_image(self, **kwargs):
        s, t, z, c = kwargs["S"], kwargs.get("T", 0), kwargs.get("Z", 0), kwargs.get("C", 0)
        plane = _plane(s * 10000 + t * 1000 + z * 100 + c * 10)
        return plane.reshape(1, 1, 1, 1, 4, 6), [
            ("S", 1),
            ("T", 1),
            ("C", 1),
            ("Z", 1),
            ("Y", 4),
            ("X", 6),
        ]


LifDims = namedtuple("Dims", "x y z t m")


class FakeLifImage:
    def __init__(self, name, base):
        self.name = name
        self.dims = LifDims(6, 4, 2, 1, 1)
        self.display_dims = (1, 2)
        self.channels = 2
        self.scale = (4.0, 2.0, 0.5, 30.0)
        self._base = base

    def get_frame(self, z=0, t=0, c=0, m=0):
        return _plane(self._base + z * 100 + c * 10)


class TrackingLifImage(FakeLifImage):
    def __init__(self, name, base):
        super().__init__(name, base)
        self.frame_calls = 0

    def get_frame(self, z=0, t=0, c=0, m=0):
        self.frame_calls += 1
        return super().get_frame(z=z, t=t, c=c, m=m)


class FakeLifFile:
    def __init__(self, images):
        self._images = images

    def get_iter_image(self):
        return iter(self._images)


class TestPipelines:
    def test_czi_pipeline_preserves_pixels_and_calibration(self, tmp_path):
        src = tmp_path / "exp.czi"
        src.touch()
        out = tmp_path / "out"
        with patch("czi2tif.read.CziFile", return_value=FakeCzi()):
            process_file(src, ExportParams(output_dir=out, bit_depth=16))
        for scene in (0, 1):
            tif = out / f"exp_{scene}.tif"
            assert tif.exists()
            with TiffFile(tif) as tf:
                data = np.asarray(tf.asarray()).reshape(1, 2, 2, 4, 6)
                assert np.array_equal(data[0, 1, 1], _plane(scene * 10000 + 110))
                assert tf.pages[0].tags["XResolution"].value == (4, 1)
                assert tf.pages[0].tags["YResolution"].value == (2, 1)
                assert tf.imagej_metadata["spacing"] == 2.0

    def test_lif_pipeline_all_images_and_channels(self, tmp_path):
        src = tmp_path / "sample.lif"
        src.touch()
        out = tmp_path / "out"
        images = [FakeLifImage("pos0", 0), FakeLifImage("pos1", 5000)]
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile(images)):
            process_file(src, ExportParams(output_dir=out, bit_depth=16))
        for index, base in ((0, 0), (1, 5000)):
            tif = out / f"sample_{index}_pos{index}.tif"
            assert tif.exists()
            with TiffFile(tif) as tf:
                data = np.asarray(tf.asarray()).reshape(1, 2, 2, 4, 6)
                assert np.array_equal(data[0, 1, 1], _plane(base + 110))

    def test_cli_end_to_end_with_real_writer(self, tmp_path):
        src = tmp_path / "exp.czi"
        src.touch()
        out = tmp_path / "tifs"
        with patch("czi2tif.read.CziFile", return_value=FakeCzi()):
            result = CliRunner().invoke(main, [str(src), "-o", str(out), "--bit-depth", "32"])
        assert result.exit_code == 0, result.output
        assert "grows by a factor of 2" in result.output
        assert "exact" in result.output
        produced = sorted(out.glob("*.tif"))
        assert [p.name for p in produced] == ["exp_0.tif", "exp_1.tif"]
        with TiffFile(produced[0]) as tf:
            assert tf.asarray().dtype == np.float32

    def test_explicit_bit_depth_warning_logged_once_per_written_file(self, tmp_path, caplog):
        caplog.set_level(logging.WARNING, logger="czi2tif")
        src = tmp_path / "exp.czi"
        src.touch()
        out = tmp_path / "out"
        with patch("czi2tif.read.CziFile", return_value=FakeCzi()):
            process_file(src, ExportParams(output_dir=out, bit_depth=32))
        messages = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.WARNING and record.name.startswith("czi2tif")
        ]
        assert len(messages) == 2
        assert all("factor of 2" in message for message in messages)
        assert all("exact" in message for message in messages)

    def test_cli_end_to_end_8bit_with_fitting_values(self, tmp_path):
        src = tmp_path / "tiny.czi"
        src.touch()
        out = tmp_path / "tifs"

        class TinyCzi(FakeCzi):
            def read_image(self, **kwargs):
                plane = (np.arange(24, dtype=np.uint8).reshape(4, 6) % 200).astype(np.uint8)
                return plane.reshape(1, 1, 1, 1, 4, 6), [
                    ("S", 1),
                    ("T", 1),
                    ("C", 1),
                    ("Z", 1),
                    ("Y", 4),
                    ("X", 6),
                ]

            def get_dims_shape(self):
                return [{"S": (0, 1), "T": (0, 1), "C": (0, 1), "Z": (0, 1)}]

        with patch("czi2tif.read.CziFile", return_value=TinyCzi()):
            result = CliRunner().invoke(main, [str(src), "-o", str(out), "--bit-depth", "8"])
        assert result.exit_code == 0, result.output
        with TiffFile(out / "tiny_0.tif") as tf:
            assert tf.asarray().dtype == np.uint8

    def test_nested_output_created(self, tmp_path):
        src = tmp_path / "exp.czi"
        src.touch()
        nested = tmp_path / "a" / "b"
        with patch("czi2tif.read.CziFile", return_value=FakeCzi()):
            process_file(src, ExportParams(output_dir=nested, bit_depth=16))
        assert (nested / "exp_0.tif").exists()

    def test_unsupported_format_raises_value_error(self, tmp_path):
        src = tmp_path / "notes.txt"
        src.touch()
        with pytest.raises(ValueError, match="Unsupported file format"):
            process_file(src, ExportParams(output_dir=tmp_path / "o", bit_depth=16))

    def test_unreadable_czi_propagates(self, tmp_path):
        src = tmp_path / "bad.czi"
        src.touch()
        with patch("czi2tif.read.CziFile", side_effect=OSError("cannot open")):
            with pytest.raises(OSError, match="cannot open"):
                process_file(src, ExportParams(output_dir=tmp_path / "o", bit_depth=16))

    def test_unreadable_lif_propagates(self, tmp_path):
        src = tmp_path / "bad.lif"
        src.touch()
        with patch("czi2tif.read.LifFile", side_effect=OSError("cannot open")):
            with pytest.raises(OSError, match="cannot open"):
                process_file(src, ExportParams(output_dir=tmp_path / "o", bit_depth=16))

    def test_cli_existing_output_fails_before_reading_czi(self, tmp_path):
        src = tmp_path / "exp.czi"
        src.touch()
        out = tmp_path / "out"
        out.mkdir()
        sentinel = b"existing output"
        (out / "exp_0.tif").write_bytes(sentinel)
        reads = []

        class TrackingCzi(FakeCzi):
            def read_image(self, **kwargs):
                reads.append(kwargs.get("S", 0))
                return super().read_image(**kwargs)

        with patch("czi2tif.read.CziFile", return_value=TrackingCzi()):
            result = CliRunner().invoke(main, [str(src), "-o", str(out)])
        assert result.exit_code != 0
        assert "overwrite" in result.output.lower()
        assert reads == []
        assert (out / "exp_0.tif").read_bytes() == sentinel

    def test_cli_skip_existing_resumes_partial_czi(self, tmp_path):
        src = tmp_path / "exp.czi"
        src.touch()
        out = tmp_path / "out"
        out.mkdir()
        sentinel = b"existing scene zero"
        (out / "exp_0.tif").write_bytes(sentinel)
        reads = []

        class TrackingCzi(FakeCzi):
            def read_image(self, **kwargs):
                reads.append(kwargs.get("S", 0))
                return super().read_image(**kwargs)

        with patch("czi2tif.read.CziFile", return_value=TrackingCzi()):
            result = CliRunner().invoke(main, [str(src), "-o", str(out), "--skip-existing"])
        assert result.exit_code == 0, result.output
        assert reads and set(reads) == {1}
        assert (out / "exp_0.tif").read_bytes() == sentinel
        assert (out / "exp_1.tif").exists()

    def test_cli_existing_output_fails_before_reading_lif(self, tmp_path):
        src = tmp_path / "sample.lif"
        src.touch()
        out = tmp_path / "out"
        out.mkdir()
        sentinel = b"existing output"
        (out / "sample_0_pos0.tif").write_bytes(sentinel)
        first = TrackingLifImage("pos0", 0)
        second = TrackingLifImage("pos1", 5000)

        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([first, second])):
            result = CliRunner().invoke(main, [str(src), "-o", str(out)])
        assert result.exit_code != 0
        assert "overwrite" in result.output.lower()
        assert first.frame_calls == 0
        assert second.frame_calls == 0
        assert (out / "sample_0_pos0.tif").read_bytes() == sentinel

    def test_cli_skip_existing_resumes_partial_lif(self, tmp_path):
        src = tmp_path / "sample.lif"
        src.touch()
        out = tmp_path / "out"
        out.mkdir()
        sentinel = b"existing lif image"
        (out / "sample_0_pos0.tif").write_bytes(sentinel)
        first = TrackingLifImage("pos0", 0)
        second = TrackingLifImage("pos1", 5000)

        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([first, second])):
            result = CliRunner().invoke(main, [str(src), "-o", str(out), "--skip-existing"])
        assert result.exit_code == 0, result.output
        assert first.frame_calls == 0
        assert second.frame_calls > 0
        assert (out / "sample_0_pos0.tif").read_bytes() == sentinel
        assert (out / "sample_1_pos1.tif").exists()
