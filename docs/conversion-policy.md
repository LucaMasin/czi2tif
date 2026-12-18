# Conversion policy

## Supported formats

- CZI from Carl Zeiss, read with aicspylibczi. Multi-scene files, Z-stacks, channels, time series, and mosaics are supported.
- LIF from Leica, read with readlif. Multi-image files, Z-stacks, channels, and time series are supported.

Extension matching is case-insensitive for `.czi` and `.lif`. Other file formats fail with an error.

## Output format

Each CZI scene and each LIF image becomes one ImageJ-compatible TIFF. Exports use ImageJ axis order T, Z, C, Y, X and keep singleton dimensions. CZI mosaics are assembled from the bounding box of each scene.

X and Y calibration is stored in TIFF resolution tags as pixels per micrometer with the micrometer resolution unit. Multi-plane Z-stacks store the Z step as ImageJ spacing in micrometers when the step is known.

## Bit depth

| `--bit-depth` | Output type |
| --- | --- |
| 8 | uint8 |
| 16 | uint16 |
| 32 | float32 |

The default bit depth is 16. Pixel values are preserved exactly, with no implicit contrast normalization or rescaling. A conversion fails instead of changing pixel values. Integer narrowing that would clip or wrap fails. Floating-point input only targets 32-bit float output. Any conversion that cannot represent every source value fails with an error.

## Calibration

Calibration comes from file metadata. CZI distance values are stored in meters and converted to micrometers. LIF scale values are pixels per micrometer per axis and converted to pixel size in micrometers. The LIF time scale is never used as Z spacing.

Unknown or invalid calibration is omitted rather than invented. Invalid values produce a warning. Such values include missing, blank, malformed, zero, negative, and non-finite entries. If only one of X or Y has valid calibration, TIFF resolution is omitted rather than guessing the missing axis. Z spacing is written only for multi-plane stacks with a known Z step.

## Naming and collisions

CZI scenes are named with the file stem and the scene ID, which comes from the actual scene coordinate. LIF images are named with the file stem, the image index, and the image name. The index disambiguates duplicate image names. Metadata names are sanitized as filename components and must stay inside the output directory.

Existing TIFF files fail conversion unless `--overwrite` is passed. Each output is written to a temporary sibling file and published atomically. Without `--overwrite`, an existing destination is never replaced.

## Exit status

- A completed conversion exits 0.
- A directory scan with no matching files exits 0 and prints a message.
- A failed conversion exits nonzero.
- A batch exits nonzero if any file fails and still attempts the remaining files.
- An existing output without `--overwrite` counts as a failed conversion.
- Usage errors such as an unsupported suffix or a missing input path exit nonzero.

## Limitations

- Each scene or image is processed in memory. Files larger than available memory are not supported.
- Only grayscale T, Z, C, Y, X data is converted. Non-singleton red, green, blue or samples-per-pixel data, views, rotations, illumination, and phase dimensions are rejected with an error.
- Tiled LIF images and non-XY LIF acquisitions are rejected.
- The tracked test suite validates reader behavior through deterministic fakes and the real TIFF writer. No redistributable CZI or LIF samples are tracked. Open representative outputs from a new instrument in Fiji to confirm dimensions and calibration.
