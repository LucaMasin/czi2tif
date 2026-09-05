"""Centralized logging setup for the czi2tif CLI.

Library modules use :func:`logging.getLogger` directly (``logging.getLogger(
__name__)``); child loggers propagate to the ``"czi2tif"`` logger configured
here. Only :func:`setup_logging` is public API.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

# Handlers created by setup_logging. Reconfiguration closes and removes only
# these application-owned handlers, never foreign ones (e.g. pytest's).
_owned_handlers: list[logging.Handler] = []


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[Path] = None,
    quiet: bool = False,
) -> logging.Logger:
    """Configure the ``czi2tif`` logger.

    Args:
        log_level: Console/file threshold (``DEBUG``, ``INFO``, ...).
        log_file: When given, logs are also written to this file. File
            logging is inferred from the path; there is no separate switch.
        quiet: Suppress console output. An explicitly requested ``log_file``
            still receives logs.

    Returns:
        The configured ``czi2tif`` logger.
    """
    logger = logging.getLogger("czi2tif")
    for handler in _owned_handlers:
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass
    _owned_handlers.clear()

    if quiet and log_file is None:
        logger.setLevel(logging.CRITICAL + 1)
        logger.propagate = False
        null_handler = logging.NullHandler()
        logger.addHandler(null_handler)
        _owned_handlers.append(null_handler)
        return logger

    numeric_level = getattr(logging, str(log_level).upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not quiet:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        _owned_handlers.append(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        _owned_handlers.append(file_handler)

    logger.debug("Logging initialized (level=%s, file=%s, quiet=%s).", log_level, log_file, quiet)
    return logger
