# Troubleshooting

## uv is not found on Windows

Restart the terminal after installing uv. If the command is still missing, add `%USERPROFILE%\.local\bin` to `PATH` or check the install with `%USERPROFILE%\.local\bin\uv --version`.

## PowerShell blocks the uv installer

Run PowerShell as Administrator and allow local scripts:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Or start the installer with the bypass flag:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Permission denied

Choose an output directory where you have write permission:

```bash
czi2tif image.czi -o converted
```

Windows users can pick a folder under their user profile, for example `-o "C:\Users\%USERNAME%\Desktop\output"`.

## Long paths on Windows

Enable Win32 long paths in Windows settings or the Group Policy setting `Computer Configuration > Administrative Templates > System > Filesystem`. Shorter input and output paths also avoid the limit.

## No module named czi2tif

Check that the tool is installed and reinstall if needed:

```bash
uv tool list
uv tool install --force git+https://github.com/LucaMasin/czi2tif
```

## Out of memory errors

Each scene or image is processed in memory. Convert large files one at a time and make sure available memory covers the largest scene plus output buffering. Run with `-v` to see progress.

## Existing output is refused

`czi2tif` refuses to replace existing TIFF files. Pass `--overwrite` to allow replacement or choose another output directory with `-o`.

## No files found

Directory input converts only `.czi`, `.lif`, and `.nd2` files. Check that the input contains supported files, remove `--match` if it is too narrow, and pass `-r` to include subdirectories.

## Failed conversions

A failed file is reported in the log and the command exits nonzero. Run with `-v` to print the full traceback and use `--log-file` to keep the log. Errors for unsupported dimensions, tiling, and calibration state the cause. After a successful conversion, open a representative output in Fiji to confirm dimensions and calibration.
