# Tests

This directory contains the test suite for the czi2tif project.

## Structure

- `test_czi2tif.py` - CLI behavior: discovery, filtering, batching, exit
  statuses, naming/collision policy, and entry-point smoke tests
- `test_read.py` - CZI calibration/dimension handling and LIF frame handling,
  using small deterministic fakes of the `CziFile`/`LifFile` APIs
- `test_export.py` - TIFF export boundary: settings validation, axis
  normalization, dtype policy, calibration round trips, atomic publishing
- `test_integration.py` - Reader-fake-to-real-TIFF pipelines through the real
  writer and reader
- `test_logging.py` - Real console/file/quiet logging behavior (no mocks)

## Running Tests

To run all tests:

```bash
uv run pytest
```

To run tests with coverage (pytest-cov is declared in the `dev` group):

```bash
uv run pytest --cov=src/czi2tif --cov-report=term-missing
```

To run a specific test file:

```bash
uv run pytest tests/test_czi2tif.py
```

Lint and format checks (Ruff is declared in the `dev` group):

```bash
uv run ruff check src tests
uv run ruff format --check src tests
```

## Test Guidelines

- Follow the `test_*.py` naming convention
- Use descriptive test function names that start with `test_`
- Group related tests in classes
- Prefer small explicit fakes with deterministic arrays over unrestricted
  `Mock` trees; use unequal axis lengths so transposes cannot pass
  accidentally
- Use the pytest `tmp_path` fixture for filesystem output, never hardcoded
  `/tmp` paths or manual mkdtemp/rmtree lifecycles
- Test both success and failure cases; error paths must assert the message,
  not just the exception type

## End-to-end validation

The suite exercises proprietary decoding through fakes, not real CZI/LIF
binaries: no redistributable sample files are currently tracked. For a new
instrument or file layout, convert a representative file and open the output
in Fiji to confirm dimensions and physical calibration.
