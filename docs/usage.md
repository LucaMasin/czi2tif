# Usage

`czi2tif` accepts one CZI or LIF file or a directory of files. It writes ImageJ-compatible TIFF files to the output directory.

## Options

| Option | Description |
| --- | --- |
| `INPUT` | CZI or LIF file or directory |
| `-o, --output PATH` | Output directory. Defaults to a `tif` directory beside a file input or inside a directory input |
| `-r, --recursive` | Convert files in subdirectories. The input must be a directory |
| `-m, --match TEXT` | Convert only files whose name contains this case-sensitive substring |
| `-v, --verbose` | Enable debug logging and tracebacks for failed files |
| `-q, --quiet` | Suppress console logging |
| `--log-file PATH` | Write logs to this file in addition to or instead of the console |
| `-bd, --bit-depth [8\|16\|32]` | Output bit depth. Defaults to 16 |
| `--overwrite` | Replace existing TIFF outputs. The default refuses to overwrite |
| `--help` | Show this message and exit |

## Examples

Convert one file:

```bash
czi2tif image.czi
```

Write to a chosen directory:

```bash
czi2tif image.lif -o converted
```

Convert a directory tree:

```bash
czi2tif /path/to/data -r
```

Filter by a name substring:

```bash
czi2tif /path/to/data -m experiment_01
```

Write 32-bit float output:

```bash
czi2tif image.czi -bd 32
```

Replace existing output:

```bash
czi2tif image.czi --overwrite
```

Save logs:

```bash
czi2tif image.czi --log-file conversion.log
```

## Batch processing

Directory input converts every supported file in the directory. File discovery and processing order are sorted by path. Extension matching is case-insensitive, so `.CZI` and `.LIF` work. Without `--recursive`, files in subdirectories are skipped.

`--recursive` includes subdirectories and recreates the relative input directory structure inside the output directory. Without it, all outputs go directly into the output directory.

`--match` keeps files whose name contains the given substring. The match is case-sensitive and checks the file name. With no matches, the command prints a message and exits successfully without converting anything.

`--recursive` and `--match` apply only to directory input. A single file input ignores both.

Batch runs continue after a failed file and report every failure at the end. The command exits nonzero if any file fails.

## Logging

Logs go to standard error by default. `-v` enables debug logging and prints full tracebacks for failed conversions. `-q` suppresses console output.

`--log-file PATH` writes logs to the given file and creates missing parent directories. The file receives logs in addition to the console unless `-q` is set. With `-q`, the file is the only log destination.

If `-v` and `-q` are combined, the command reports that verbose overrides quiet and keeps console logging on.
