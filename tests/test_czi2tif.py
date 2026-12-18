"""Tests for the czi2tif CLI (czi2tif.czi2tif)."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from czi2tif.czi2tif import discover_files, main, output_dir_for


def _touch(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).touch()
    return Path(path)


class TestDiscovery:
    def test_finds_supported_files_sorted(self, tmp_path):
        _touch(tmp_path / "b.czi")
        _touch(tmp_path / "a.lif")
        _touch(tmp_path / "ignore.txt")
        found = discover_files(tmp_path, recursive=False)
        assert [p.name for p in found] == ["a.lif", "b.czi"]

    def test_case_insensitive_extensions(self, tmp_path):
        _touch(tmp_path / "upper.CZI")
        _touch(tmp_path / "mixed.Lif")
        found = discover_files(tmp_path, recursive=False)
        assert sorted(p.name for p in found) == ["mixed.Lif", "upper.CZI"]

    def test_finds_nd2_files(self, tmp_path):
        _touch(tmp_path / "a.nd2")
        _touch(tmp_path / "b.ND2")
        found = discover_files(tmp_path, recursive=False)
        assert sorted(p.name for p in found) == ["a.nd2", "b.ND2"]

    def test_directories_named_like_files_ignored(self, tmp_path):
        (tmp_path / "fake.czi").mkdir()
        _touch(tmp_path / "real.czi")
        found = discover_files(tmp_path, recursive=False)
        assert [p.name for p in found] == ["real.czi"]

    def test_non_recursive_ignores_subdirectories(self, tmp_path):
        _touch(tmp_path / "top.czi")
        _touch(tmp_path / "sub" / "nested.czi")
        assert [p.name for p in discover_files(tmp_path, recursive=False)] == ["top.czi"]
        assert sorted(p.name for p in discover_files(tmp_path, recursive=True)) == [
            "nested.czi",
            "top.czi",
        ]

    def test_output_dir_for_preserves_tree_when_recursive(self, tmp_path):
        src = tmp_path / "sub" / "a.czi"
        assert output_dir_for(src, tmp_path, tmp_path / "out", True) == tmp_path / "out" / "sub"
        assert output_dir_for(src, tmp_path, tmp_path / "out", False) == tmp_path / "out"


class TestCli:
    def test_single_czi_file(self, tmp_path):
        target = _touch(tmp_path / "test.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target)])
        assert result.exit_code == 0, result.output
        mock_process.assert_called_once()
        assert mock_process.call_args[0][0] == target

    def test_single_lif_file(self, tmp_path):
        target = _touch(tmp_path / "test.lif")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target)])
        assert result.exit_code == 0, result.output
        mock_process.assert_called_once()

    def test_unsupported_file_format_fails(self, tmp_path):
        target = _touch(tmp_path / "test.txt")
        result = CliRunner().invoke(main, [str(target)])
        assert result.exit_code != 0

    def test_corrupt_input_fails_nonzero(self, tmp_path):
        target = _touch(tmp_path / "broken.czi")
        target.write_bytes(b"this is not a czi file")
        result = CliRunner().invoke(main, [str(target), "-o", str(tmp_path / "out")])
        assert result.exit_code != 0

    def test_single_file_failure_exits_nonzero(self, tmp_path):
        target = _touch(tmp_path / "test.czi")
        with patch("czi2tif.czi2tif.process_file", side_effect=RuntimeError("boom")):
            result = CliRunner().invoke(main, [str(target)])
        assert result.exit_code != 0
        assert "boom" in result.output or "failed" in result.output.lower()

    def test_directory_processing(self, tmp_path):
        _touch(tmp_path / "a.czi")
        _touch(tmp_path / "b.lif")
        _touch(tmp_path / "c.txt")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert mock_process.call_count == 2

    def test_processing_order_deterministic(self, tmp_path):
        for name in ("c.czi", "a.czi", "b.lif"):
            _touch(tmp_path / name)
        seen = []
        with patch("czi2tif.czi2tif.process_file", side_effect=lambda f, p: seen.append(f.name)):
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert result.exit_code == 0
        assert seen == ["a.czi", "b.lif", "c.czi"]

    def test_uppercase_extensions_processed(self, tmp_path):
        _touch(tmp_path / "a.CZI")
        _touch(tmp_path / "b.LIF")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert result.exit_code == 0
        assert mock_process.call_count == 2

    def test_recursive_discovers_nested(self, tmp_path):
        _touch(tmp_path / "top.czi")
        _touch(tmp_path / "sub" / "nested.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path), "--recursive"])
        assert result.exit_code == 0
        assert mock_process.call_count == 2

    def test_recursive_preserves_relative_directories(self, tmp_path):
        _touch(tmp_path / "top.czi")
        _touch(tmp_path / "sub" / "a.czi")
        _touch(tmp_path / "sub" / "b.lif")
        out = tmp_path / "out"
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path), "--recursive", "-o", str(out)])
        assert result.exit_code == 0
        dirs = sorted(call.args[1].output_dir for call in mock_process.call_args_list)
        assert dirs == [out, out / "sub", out / "sub"]

    def test_recursive_same_stem_in_different_directories_allowed(self, tmp_path):
        _touch(tmp_path / "a.czi")
        _touch(tmp_path / "sub" / "a.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path), "--recursive"])
        assert result.exit_code == 0, result.output
        assert mock_process.call_count == 2

    def test_flat_output_collision_same_stem_different_extension_rejected(self, tmp_path):
        _touch(tmp_path / "a.czi")
        _touch(tmp_path / "a.lif")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert result.exit_code != 0
        assert "collision" in result.output.lower()
        assert "a.czi" in result.output
        assert "a.lif" in result.output
        mock_process.assert_not_called()

    def test_flat_output_collision_case_variant_rejected(self, tmp_path):
        _touch(tmp_path / "a.czi")
        _touch(tmp_path / "A.CZI")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert result.exit_code != 0
        assert "collision" in result.output.lower()
        mock_process.assert_not_called()

    def test_flat_output_collision_aborts_before_converting_any(self, tmp_path):
        _touch(tmp_path / "a.czi")
        _touch(tmp_path / "a.lif")
        _touch(tmp_path / "z.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert result.exit_code != 0
        assert mock_process.call_count == 0

    def test_skip_existing_and_overwrite_conflict(self, tmp_path):
        target = _touch(tmp_path / "a.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target), "--overwrite", "--skip-existing"])
        assert result.exit_code != 0
        assert "cannot be used together" in result.output.lower()
        mock_process.assert_not_called()

    def test_skip_existing_forwarded(self, tmp_path):
        target = _touch(tmp_path / "a.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target), "--skip-existing"])
        assert result.exit_code == 0, result.output
        assert mock_process.call_args[0][1].skip_existing is True

    def test_partial_batch_failure_still_processes_rest_and_fails(self, tmp_path):
        _touch(tmp_path / "a.czi")
        _touch(tmp_path / "b.czi")
        _touch(tmp_path / "c.czi")

        def fail_on_b(path, params):
            if path.name == "b.czi":
                raise RuntimeError("bad file")

        with patch("czi2tif.czi2tif.process_file", side_effect=fail_on_b) as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert mock_process.call_count == 3
        assert result.exit_code != 0
        assert "1 of 3" in result.output

    def test_all_failed_batch_exits_nonzero(self, tmp_path):
        _touch(tmp_path / "a.czi")
        with patch("czi2tif.czi2tif.process_file", side_effect=RuntimeError("x")):
            result = CliRunner().invoke(main, [str(tmp_path)])
        assert result.exit_code != 0

    def test_quiet_failure_exits_nonzero(self, tmp_path):
        _touch(tmp_path / "a.czi")
        with patch("czi2tif.czi2tif.process_file", side_effect=RuntimeError("x")):
            result = CliRunner().invoke(main, [str(tmp_path), "--quiet"])
        assert result.exit_code != 0

    def test_match_filters_case_sensitively(self, tmp_path):
        _touch(tmp_path / "keep_me.czi")
        _touch(tmp_path / "drop.czi")
        _touch(tmp_path / "KEEP_ME.lif")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path), "--match", "keep"])
        assert result.exit_code == 0
        assert [c.args[0].name for c in mock_process.call_args_list] == ["keep_me.czi"]

    def test_match_no_results_is_successful_noop(self, tmp_path):
        _touch(tmp_path / "abc.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(tmp_path), "--match", "zzz"])
        assert result.exit_code == 0
        mock_process.assert_not_called()
        assert "No matching files" in result.output

    def test_output_pointing_to_file_rejected(self, tmp_path):
        target = _touch(tmp_path / "a.czi")
        blocker = _touch(tmp_path / "blocker")
        with patch("czi2tif.czi2tif.process_file"):
            result = CliRunner().invoke(main, [str(target), "-o", str(blocker)])
        assert result.exit_code != 0

    def test_custom_output_and_bit_depth_forwarded(self, tmp_path):
        target = _touch(tmp_path / "test.czi")
        out = tmp_path / "custom"
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(
                main, [str(target), "--output", str(out), "--bit-depth", "32", "--overwrite"]
            )
        assert result.exit_code == 0, result.output
        params = mock_process.call_args[0][1]
        assert params.output_dir == out
        assert params.bit_depth == 32
        assert params.overwrite is True

    @pytest.mark.parametrize("flag", ["-b", "-bd"])
    def test_short_bit_depth_flags(self, tmp_path, flag):
        target = _touch(tmp_path / "test.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target), flag, "8"])
        assert result.exit_code == 0, result.output
        assert mock_process.call_args[0][1].bit_depth == 8

    def test_default_bit_depth_forwarded_as_none(self, tmp_path):
        target = _touch(tmp_path / "test.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target)])
        assert result.exit_code == 0, result.output
        params = mock_process.call_args[0][1]
        assert params.bit_depth is None

    def test_single_nd2_file(self, tmp_path):
        target = _touch(tmp_path / "test.nd2")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target)])
        assert result.exit_code == 0, result.output
        mock_process.assert_called_once()

    def test_existing_output_refused_without_overwrite(self, tmp_path):
        import numpy as np

        _touch(tmp_path / "a.czi")
        out = tmp_path / "out"

        class TinyCzi:
            dims = "YX"
            meta = __import__("xml.etree.ElementTree", fromlist=["x"]).fromstring("<r/>")

            def get_dims_shape(self):
                return [{}]

            def read_image(self, **kwargs):
                return np.zeros((2, 2), dtype=np.uint16), [("Y", 2), ("X", 2)]

        with patch("czi2tif.read.CziFile", return_value=TinyCzi()):
            first = CliRunner().invoke(main, [str(tmp_path / "a.czi"), "-o", str(out)])
            assert first.exit_code == 0, first.output
            second = CliRunner().invoke(main, [str(tmp_path / "a.czi"), "-o", str(out)])
        assert second.exit_code != 0
        assert "overwrite" in second.output.lower()

    def test_verbose_and_quiet_conflict_prefers_verbose(self, tmp_path):
        _touch(tmp_path / "test.czi")
        with (
            patch("czi2tif.czi2tif.process_file"),
            patch("czi2tif.czi2tif.setup_logging") as mock_logging,
        ):
            result = CliRunner().invoke(main, [str(tmp_path / "test.czi"), "-v", "-q"])
        assert result.exit_code == 0
        assert mock_logging.call_args[1]["log_level"] == "DEBUG"
        assert mock_logging.call_args[1]["quiet"] is False

    def test_logging_options_forwarded(self, tmp_path):
        _touch(tmp_path / "test.czi")
        with (
            patch("czi2tif.czi2tif.process_file"),
            patch("czi2tif.czi2tif.setup_logging") as mock_logging,
        ):
            result = CliRunner().invoke(
                main, [str(tmp_path / "test.czi"), "-v", "--log-file", "test.log"]
            )
        assert result.exit_code == 0
        assert mock_logging.call_args[1]["log_level"] == "DEBUG"
        assert mock_logging.call_args[1]["log_file"] == Path("test.log")

    def test_quiet_keeps_log_file(self, tmp_path):
        _touch(tmp_path / "test.czi")
        with (
            patch("czi2tif.czi2tif.process_file"),
            patch("czi2tif.czi2tif.setup_logging") as mock_logging,
        ):
            result = CliRunner().invoke(
                main, [str(tmp_path / "test.czi"), "-q", "--log-file", "test.log"]
            )
        assert result.exit_code == 0
        assert mock_logging.call_args[1]["quiet"] is True
        assert mock_logging.call_args[1]["log_file"] == Path("test.log")

    def test_single_file_ignores_recursive_and_match(self, tmp_path):
        target = _touch(tmp_path / "test.czi")
        with patch("czi2tif.czi2tif.process_file") as mock_process:
            result = CliRunner().invoke(main, [str(target), "--recursive", "--match", "zzz"])
        assert result.exit_code == 0, result.output
        mock_process.assert_called_once()

    def test_verbose_logs_traceback_on_failure(self, tmp_path):
        _touch(tmp_path / "a.czi")
        with patch("czi2tif.czi2tif.process_file", side_effect=RuntimeError("deep")):
            result = CliRunner().invoke(main, [str(tmp_path / "a.czi"), "-v"])
        assert result.exit_code != 0

    def test_help_describes_source_depth_default(self):
        result = CliRunner().invoke(main, ["--help"])
        assert result.exit_code == 0
        text = " ".join(result.output.split())
        assert "Defaults to the source depth when it is uint8, uint16, or float32" in text


class TestEntryPoints:
    def test_module_entrypoint_help(self):
        proc = subprocess.run(
            [sys.executable, "-m", "czi2tif", "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0
        assert "Convert CZI" in proc.stdout

    def test_module_runpy_covers_main_guard(self, tmp_path, monkeypatch):
        import runpy

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["czi2tif", "--help"])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_module("czi2tif", run_name="__main__")
        assert exc_info.value.code == 0

    def test_console_script_help(self):
        proc = subprocess.run(
            ["czi2tif", "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0
        assert "Convert CZI" in proc.stdout
