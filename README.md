# czi2tif

Convert CZI, LIF, and ND2 microscopy files to ImageJ-compatible TIFF with physical calibration.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

- Converts CZI, LIF, and ND2 files to TIFF with spatial calibration.
- Exports 8-bit, 16-bit, and 32-bit float output while preserving pixel values.
- Supports RGB images from stereo microscope colour cameras, with BGR to RGB conversion for ND2 files.
- Keeps native uint8, uint16, or float32 source depth by default for grayscale and RGB output.
- Handles multiple scenes, positions, Z-stacks, channels, time series, and CZI mosaics.
- Processes directories with recursive traversal, name filtering, collision checks, and resumable runs.
- Writes logs to standard error or a file and refuses overwrites by default.

## Installation

The package is not published on PyPI. Install it from the git repository:

```bash
uv tool install git+https://github.com/LucaMasin/czi2tif
# or
pip install git+https://github.com/LucaMasin/czi2tif
```

Run without installing:

```bash
uvx --from git+https://github.com/LucaMasin/czi2tif czi2tif --help
```

Requires Python 3.11 or newer. See [installation](docs/installation.md) for uv setup, pip, and restricted environments.

## Quick usage

```bash
czi2tif image.czi
czi2tif image.lif -o converted
czi2tif image.nd2 -o converted
czi2tif /path/to/data -r
czi2tif /path/to/data --match sample -b 32
czi2tif /path/to/data -r -q --log-file conversion.log
```

## Options

| Option | Description |
| --- | --- |
| `INPUT` | CZI, LIF, or ND2 file or directory |
| `-o, --output PATH` | Output directory (default: ./tif next to the input). |
| `-r, --recursive` | Convert files in subdirectories too (input must be a directory). |
| `-m, --match TEXT` | Only convert files whose name contains this substring (case-sensitive). |
| `-v, --verbose` | Enable debug logging. |
| `-q, --quiet` | Suppress console logging (an explicit --log-file still receives logs). |
| `--log-file PATH` | Write logs to this file in addition to/instead of the console. |
| `-b, --bit-depth [8\|16\|32]` | Bit depth for output TIF files. Defaults to the source depth when it is uint8, uint16, or float32; other source dtypes need an explicit value. |
| `--overwrite` | Allow replacing existing TIFF outputs (default: refuse). |
| `--skip-existing` | Skip outputs that already exist instead of failing (not with --overwrite). |
| `--help` | Show this message and exit |

## Documentation

- [Installation](docs/installation.md)
- [Usage](docs/usage.md)
- [Conversion policy](docs/conversion-policy.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Development](docs/development.md)

## License

MIT. See [LICENSE](LICENSE).

## Author

[LucaMasin](https://github.com/LucaMasin)
