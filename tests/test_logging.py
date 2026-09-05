"""Tests for czi2tif.logging: real console/file/quiet behavior (no mocks)."""

import logging

import pytest

from czi2tif.logging import setup_logging


@pytest.fixture(autouse=True)
def _restore_logging():
    yield
    # Leave a sane configuration for other tests; only owned handlers tracked.
    setup_logging(log_level="INFO", quiet=True)


def _app_logger():
    return logging.getLogger("czi2tif")


def test_console_goes_to_stderr(capsys):
    setup_logging(log_level="INFO")
    _app_logger().info("hello-stderr")
    captured = capsys.readouterr()
    assert "hello-stderr" in captured.err
    assert "hello-stderr" not in captured.out


def test_verbose_enables_debug(capsys):
    setup_logging(log_level="DEBUG")
    assert _app_logger().isEnabledFor(logging.DEBUG)
    _app_logger().debug("debug-visible")
    assert "debug-visible" in capsys.readouterr().err


def test_quiet_suppresses_console_but_keeps_file(tmp_path, capsys):
    log_file = tmp_path / "logs" / "run.log"
    setup_logging(log_level="INFO", log_file=log_file, quiet=True)
    _app_logger().info("file-only-message")
    captured = capsys.readouterr()
    assert "file-only-message" not in captured.err
    assert "file-only-message" not in captured.out
    assert "file-only-message" in log_file.read_text()


def test_quiet_without_file_logs_nothing(capsys):
    setup_logging(quiet=True)
    _app_logger().warning("silenced")
    captured = capsys.readouterr()
    assert "silenced" not in captured.err
    assert "silenced" not in captured.out


def test_file_logging_creates_parent_dirs(tmp_path):
    log_file = tmp_path / "deep" / "nested" / "run.log"
    setup_logging(log_level="INFO", log_file=log_file)
    _app_logger().info("persisted")
    assert "persisted" in log_file.read_text()


def test_repeated_setup_does_not_accumulate_handlers(capsys):
    setup_logging(log_level="INFO")
    before = len(_app_logger().handlers)
    setup_logging(log_level="INFO")
    setup_logging(log_level="DEBUG")
    after = len(_app_logger().handlers)
    assert after == before
    _app_logger().warning("exactly-once")
    assert capsys.readouterr().err.count("exactly-once") == 1


def test_child_module_logger_propagates(capsys):
    setup_logging(log_level="INFO")
    logging.getLogger("czi2tif.read").info("child-message")
    assert "child-message" in capsys.readouterr().err
