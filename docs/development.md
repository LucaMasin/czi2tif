# Development

## Setup

Clone the repository and install the project with its development dependencies:

```bash
git clone https://github.com/LucaMasin/czi2tif.git
cd czi2tif
uv sync
```

`uv sync` installs the project and the `dev` dependency group with pytest, pytest-cov, and Ruff. Without uv, install the project with `pip install -e .` and the test tools with `pip install pytest pytest-cov`.

## Tests and lint

```bash
uv run pytest
uv run pytest --cov=src/czi2tif --cov-report=term-missing
uv run pytest tests/test_export.py
uv run ruff check src tests
uv run ruff format --check src tests
```

Continuous integration runs on Ubuntu and Windows with Python 3.11 and 3.13. It installs locked dependencies with `uv sync --locked`, runs Ruff check and format checks, runs pytest with coverage, and smoke tests `czi2tif --help` and `python -m czi2tif --help`.

## Test layout

- `tests/test_czi2tif.py` covers command line discovery, filtering, batching, exit status, naming, and entry points.
- `tests/test_read.py` covers CZI calibration and dimension handling and LIF frame handling with deterministic reader fakes.
- `tests/test_export.py` covers TIFF export validation, axis normalization, dtype policy, calibration round trips, and atomic publishing.
- `tests/test_integration.py` runs reader fakes through the real TIFF writer and checks calibration round trips.
- `tests/test_logging.py` covers console, file, and quiet logging.

Tests use the pytest `tmp_path` fixture for filesystem output and explicit fakes for readers. Error tests assert the error message.

## Project structure

```
czi2tif/
├── src/czi2tif/
│   ├── czi2tif.py      # Command-line interface
│   ├── read.py         # CZI and LIF reading and scene assembly
│   ├── export.py       # TIFF export, axes, dtype, calibration, publishing
│   └── logging.py      # Command-line logging setup
├── tests/
├── docs/
├── .github/workflows/  # Continuous integration
├── pyproject.toml
└── environment.yml     # conda environment for restricted systems
```

## End-to-end validation

The suite exercises proprietary decoding through fakes because no redistributable CZI or LIF samples are tracked. Convert a representative file from a new instrument and open the output in Fiji to confirm dimensions and calibration.

## Contributing

1. Fork the repository.
2. Create a branch for your change.
3. Install development dependencies with `uv sync`.
4. Add tests for new behavior and fixes.
5. Run `uv run pytest`, `uv run ruff check src tests`, and `uv run ruff format --check src tests`.
6. Open a pull request.

## License

MIT. See [LICENSE](../LICENSE).
