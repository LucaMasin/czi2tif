# Conversion policy

## Supported formats

- CZI from Carl Zeiss, read with aicspylibczi. Multi-scene files, Z-stacks, channels, time series, and mosaics are supported.
- LIF from Leica, read with readlif. Multi-image files, Z-stacks, channels, and time series are supported.
- ND2 from Nikon, read with nd2. Multi-position files, Z-stacks, channels, time series, and RGB colour images from stereo microscopes are supported.

Extension matching is case-insensitive for `.czi`, `.lif`, and `.nd2`. Other file formats fail with an error.

## Output format

Each CZI scene, each LIF image, and each ND2 position becomes one ImageJ-compatible TIFF. Grayscale exports use ImageJ axis order T, Z, C, Y, X and keep singleton dimensions. RGB exports use a trailing S samples axis ending in Y, X, S with photometric RGB and interleaved samples. CZI mosaics are assembled from the bounding box of each scene.

8-bit RGB output uses ImageJ hyperstack metadata. Wider RGB output uses standard RGB TIFF tags because the ImageJ writer supports RGB only at 8 bits.

X and Y calibration is stored in TIFF resolution tags as pixels per micrometer with the micrometer resolution unit. Multi-plane Z-stacks store the Z step as ImageJ spacing in micrometers when the step is known. Time series store a known frame interval as ImageJ `finterval` in seconds: ND2 from the experiment time loop, CZI from the image time positions, and LIF from the time scale when more than one frame is present.

Grayscale multi-channel output writes source channel names as ImageJ `Labels` when every channel has a name. CZI names come from the image dimension channels and ND2 names come from the file channel metadata. LIF channel names are not exposed by readlif and are omitted. RGB output omits channel labels.

## Bit depth

| `--bit-depth` | Output type |
| --- | --- |
| 8 | uint8 |
| 16 | uint16 |
| 32 | float32 |

When `--bit-depth` is omitted, output keeps the native source depth when it is uint8, uint16, or float32 for grayscale and RGB data alike. Boolean sources become uint8. Other numeric source dtypes fail with an error that names the dtype and suggests `--bit-depth 32`. An explicit `--bit-depth` applies to both grayscale and RGB data.

An explicit `--bit-depth` logs one warning per written file when it changes the depth. Widening reports the file growth factor and notes that it adds no information. Integer conversion to float32 is reported as exact. Lossless narrowing is reported as allowed because the values fit.

Pixel values are preserved exactly, with no implicit contrast normalization or rescaling. A conversion fails instead of changing pixel values. Integer narrowing that would clip or wrap fails. Floating-point input only targets 32-bit float output. Any conversion that cannot represent every source value fails with an error.

## Calibration

Calibration comes from file metadata. CZI distance values are stored in meters and converted to micrometers. LIF scale values are pixels per micrometer per axis and converted to pixel size in micrometers. The LIF time scale is never used as Z spacing; for multi-frame images it is converted from frames per second to a frame interval in seconds. CZI time positions use an interval increment or a regular offsets list in seconds. ND2 voxel sizes are already in micrometers. X and Y are used directly. Z is used only when the file has a multi-plane Z stack, so placeholder Z values on single-plane images are ignored.

ND2 RGB samples are stored in BGR component order and are converted to RGB on export.

Unknown or invalid calibration is omitted rather than invented. Invalid values produce a warning. Such values include missing, blank, malformed, zero, negative, and non-finite entries. If only one of X or Y has valid calibration, TIFF resolution is omitted rather than guessing the missing axis. Z spacing is written only for multi-plane stacks with a known Z step.

## Naming and collisions

CZI scenes are named with the file stem and the scene ID, which comes from the actual scene coordinate. LIF images are named with the file stem, the image index, and the image name. The index disambiguates duplicate image names. ND2 positions are named with the file stem and the position index starting at 0. Metadata names are sanitized as filename components and must stay inside the output directory.

Planned output names are checked before pixel data is read. Existing TIFF files fail conversion unless `--overwrite` or `--skip-existing` is passed. With `--skip-existing`, existing outputs are skipped while missing outputs are still converted. Each output is written to a temporary sibling file and published atomically. Without `--overwrite`, an existing destination is never replaced.

Before a directory batch starts, inputs in the same output directory with the same case-insensitive stem are reported as a collision and the batch exits nonzero without converting any file.

## Exit status

- A completed conversion exits 0.
- A directory scan with no matching files exits 0 and prints a message.
- A failed conversion exits nonzero.
- A batch exits nonzero if any file fails and still attempts the remaining files.
- An existing output without `--overwrite` or `--skip-existing` counts as a failed conversion.
- Planned output name collisions abort the batch before any conversion and exit nonzero.
- Usage errors such as an unsupported suffix or a missing input path exit nonzero.

## Limitations

- Each scene, image, or position is processed in memory. Files larger than available memory are not supported.
- Grayscale T, Z, C, Y, X data and RGB images with 3 or 4 samples are converted. RGB is read from ND2 files. Other non-singleton samples dimensions, views, rotations, illumination, and phase dimensions are rejected with an error.
- Tiled LIF images and non-XY LIF acquisitions are rejected.
- The tracked test suite validates reader behavior through deterministic fakes and the real TIFF writer. No redistributable CZI, LIF, or ND2 samples are tracked. ND2 fixture tests run when `CZI2TIF_ND2_FIXTURES` points to paired ND2 and OME-TIFF files. Open representative outputs from a new instrument in Fiji to confirm dimensions and calibration.
