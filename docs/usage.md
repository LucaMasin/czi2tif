# Usage

`czi2tif` accepts one CZI, LIF, or ND2 file or a directory of files. It writes ImageJ-compatible TIFF files to the output directory.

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

When `--bit-depth` is omitted, output keeps the source depth when it is uint8, uint16, or float32 for grayscale and RGB data alike. Boolean sources become uint8. Other source dtypes fail without an explicit bit depth. An explicit bit depth applies to both grayscale and RGB data, uses the same lossless conversion rule, and logs one warning per written file when it changes the depth.

## Examples

Convert one file:

```bash
czi2tif image.czi
```

Write to a chosen directory:

```bash
czi2tif image.lif -o converted
```

Convert an ND2 file:

```bash
czi2tif image.nd2 -o converted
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
czi2tif image.czi -b 32
```

Replace existing output:

```bash
czi2tif image.czi --overwrite
```

Resume a batch and keep existing output:

```bash
czi2tif /path/to/data -r --skip-existing
```

Save logs:

```bash
czi2tif image.czi --log-file conversion.log
```

## Batch processing

Directory input converts every supported file in the directory. File discovery and processing order are sorted by path. Extension matching is case-insensitive, so `.CZI`, `.LIF`, and `.ND2` work. Without `--recursive`, files in subdirectories are skipped.

`--recursive` includes subdirectories and recreates the relative input directory structure inside the output directory. Without it, all outputs go directly into the output directory.

`--match` keeps files whose name contains the given substring. The match is case-sensitive and checks the file name. With no matches, the command prints a message and exits successfully without converting anything.

`--recursive` and `--match` apply only to directory input. A single file input ignores both.

Before reading pixel data, the command checks each planned destination. Without `--overwrite`, a file whose output already exists fails right away. With `--skip-existing`, existing outputs are skipped and missing outputs are still converted, so a failed run can resume where it stopped. A CZI scene, LIF image, or ND2 position that fails does not block the rest of the batch.

Before converting, the command checks planned output names in each output directory. Inputs with the same stem when letter case is ignored, for example `a.czi` with `a.lif` or `a.czi` with `A.CZI`, would collide in the same output directory. An ND2 file with the same stem as another input also collides. The command prints the conflicting inputs and exits nonzero without converting anything. Files in different output directories under `--recursive` do not collide.

Batch runs continue after a failed file and report every failure at the end. The command exits nonzero if any file fails.

## Logging

Logs go to standard error by default. `-v` enables debug logging and prints full tracebacks for failed conversions. `-q` suppresses console output.

`--log-file PATH` writes logs to the given file and creates missing parent directories. The file receives logs in addition to the console unless `-q` is set. With `-q`, the file is the only log destination.

If `-v` and `-q` are combined, the command reports that verbose overrides quiet and keeps console logging on.
