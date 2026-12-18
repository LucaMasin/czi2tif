"""Shared pytest fixtures."""

import logging

import pytest


@pytest.fixture(autouse=True)
def _propagate_czi2tif_logs(monkeypatch):
    """Let caplog capture czi2tif loggers after CLI tests call setup_logging."""
    monkeypatch.setattr(logging.getLogger("czi2tif"), "propagate", True)
