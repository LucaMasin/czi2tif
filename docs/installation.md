# Installation

Requires Python 3.11 or newer. The package is not published on PyPI. Install it from the git repository with uv or pip.

## With uv

Install uv first.

macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Windows package managers also distribute uv. Scoop uses `scoop install main/uv`, WinGet uses `winget install --id=astral-sh.uv -e`, and pip uses `pip install uv`.

Install the tool globally:

```bash
uv tool install git+https://github.com/LucaMasin/czi2tif
```

Run without installing:

```bash
uvx --from git+https://github.com/LucaMasin/czi2tif czi2tif --help
```

Run from a cloned repository:

```bash
git clone https://github.com/LucaMasin/czi2tif.git
cd czi2tif
uv run czi2tif --help
```

## With pip

```bash
pip install git+https://github.com/LucaMasin/czi2tif
```

## Conda with uv

Use this method on managed systems where a global uv install is restricted, such as Windows without administrator access.

Create the conda environment from the repository file and install the project:

```bash
git clone https://github.com/LucaMasin/czi2tif.git
cd czi2tif
conda env create -f environment.yml
conda activate czi2tif
uv sync
uv run czi2tif --help
```

`environment.yml` installs Python 3.11 and uv from conda-forge. Download the repository ZIP instead if git is unavailable.

Install [Miniconda](https://www.anaconda.com/download/success) if conda is unavailable. The per-user installer does not require administrator rights. Open a new terminal after installation.

## Windows notes

- Use PowerShell, Command Prompt, or Windows Terminal.
- Quote paths that contain spaces, for example `czi2tif "C:\My Documents\image.czi"`.
- Forward slashes and backslashes both work in paths.
- Restart the terminal after installing uv. If the `uv` command is missing, add `%USERPROFILE%\.local\bin` to `PATH`.
- If PowerShell blocks the installer script, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` or start PowerShell as Administrator.
