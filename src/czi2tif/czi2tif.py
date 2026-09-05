"""Command-line interface for czi2tif: convert CZI/LIF to calibrated TIFF."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import click

from czi2tif.export import ExportParams
from czi2tif.logging import setup_logging
from czi2tif.read import SUPPORTED_SUFFIXES, process_file

logger = logging.getLogger(__name__)


def discover_files(directory: Path, recursive: bool) -> List[Path]:
    """Find supported files in ``directory``.

    Matching is case-insensitive (``.CZI`` works on case-sensitive
    filesystems), only regular files are returned, and results are sorted by
    path for deterministic processing order.
    """
    candidates = directory.rglob("*") if recursive else directory.iterdir()
    files = [p for p in candidates if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES]
    return sorted(files)


def output_dir_for(source: Path, input_dir: Path, output_root: Path, recursive: bool) -> Path:
    """Mirror the input tree for recursive runs, else write flat into root."""
    if recursive:
        return output_root / source.relative_to(input_dir).parent
    return output_root


@click.command()
@click.argument("input", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: ./tif next to the input).",
)
@click.option(
    "--recursive",
    "-r",
    is_flag=True,
    default=False,
    help="Convert files in subdirectories too (input must be a directory).",
)
@click.option(
    "--match",
    "-m",
    type=str,
    default=None,
    help="Only convert files whose name contains this substring (case-sensitive).",
)
@click.option("--verbose", "-v", is_flag=True, default=False, help="Enable debug logging.")
@click.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress console logging (an explicit --log-file still receives logs).",
)
@click.option(
    "--log-file",
    type=click.Path(path_type=Path),
    default=None,
    help="Write logs to this file in addition to/instead of the console.",
)
@click.option(
    "--bit-depth",
    "-bd",
    type=click.Choice(["8", "16", "32"]),
    default="16",
    show_default=True,
    help="Bit depth for output TIF files.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Allow replacing existing TIFF outputs (default: refuse).",
)
def main(input, output, recursive, match, verbose, quiet, log_file, bit_depth, overwrite):
    """Convert CZI/LIF files to TIF format with scaling information."""
    if verbose and quiet:
        click.echo("--verbose and --quiet cannot be used together. Overriding --quiet.")
        quiet = False

    setup_logging(
        log_level="DEBUG" if verbose else "INFO",
        log_file=Path(log_file) if log_file else None,
        quiet=quiet,
    )

    logger.info("Starting czi2tif conversion")
    logger.debug("Input: %s, Output: %s, Recursive: %s, Match: %s", input, output, recursive, match)

    source = Path(input)
    if source.is_file():
        if source.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise click.BadParameter(
                f"Input file must be one of {SUPPORTED_SUFFIXES}: {source}",
                param_hint="INPUT",
            )
        if output is None:
            output = source.parent / "tif"
        jobs: List[Tuple[Path, Path]] = [(source, Path(output))]
        if recursive or match:
            logger.debug("Ignoring --recursive/--match for single-file input.")
    elif source.is_dir():
        if output is None:
            output = source / "tif"
        files = discover_files(source, recursive)
        logger.info("Found %d supported files.", len(files))
        if match:
            files = [f for f in files if match in f.name]
            logger.info("%d files match %r.", len(files), match)
        if not files:
            click.echo("No matching files found; nothing to convert.")
            logger.info("czi2tif conversion completed (no files).")
            return
        output_root = Path(output)
        jobs = [(f, output_dir_for(f, source, output_root, recursive)) for f in files]
    else:  # pragma: no cover - click.Path(exists=True) guards this
        raise click.ClickException(f"Input path does not exist: {source}")

    output_root = Path(output)
    if output_root.exists() and not output_root.is_dir():
        raise click.ClickException(f"Output {output_root} exists and is not a directory.")

    logger.info("Output directory: %s", output_root)
    failures: List[Tuple[Path, Exception]] = []
    for position, (file, out_dir) in enumerate(jobs, 1):
        logger.info("Converting %d/%d: %s", position, len(jobs), file.name)
        params = ExportParams(output_dir=out_dir, bit_depth=int(bit_depth), overwrite=overwrite)
        try:
            process_file(file, params)
            logger.debug("Successfully processed: %s", file.name)
        except Exception as exc:
            failures.append((file, exc))
            logger.error("Failed to process %s: %s", file.name, exc)
            if verbose:
                logger.exception("Full traceback:")

    if failures:
        names = ", ".join(str(f) for f, _ in failures)
        raise click.ClickException(f"{len(failures)} of {len(jobs)} conversion(s) failed: {names}.")
    logger.info("czi2tif conversion completed: %d file(s) converted.", len(jobs))
