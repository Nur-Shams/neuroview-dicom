# Releases (`release/`)

This folder contains the cross-platform Python release packages for **NeuroView DICOM** and receives locally built standalone executables.

## Included Packages (`v0.1.0`)
- **`neuroview_dicom-0.1.0-py3-none-any.whl`** — Cross-platform wheel (Windows / Linux / macOS):
  ```bash
  pip install release/neuroview_dicom-0.1.0-py3-none-any.whl
  neuroview --demo
  ```
- **`neuroview_dicom-0.1.0.tar.gz`** — Full source distribution archive.
- **`SHA256SUMS.txt`** — SHA-256 verification checksums.

## Standalone Windows `.exe` & Linux Bundles
Large standalone PyInstaller executables (`NeuroViewDICOM-v0.1.0-windows-x64.zip` and `NeuroViewDICOM-v0.1.0-linux-x64.tar.gz`) are published on the repository's **GitHub Releases** page (or built locally into `release/NeuroViewDICOM/` via `.\build\build_windows.ps1` on Windows or `./build/build_linux.sh` on Linux).
