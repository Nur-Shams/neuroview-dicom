# Releases (`release/`)

This folder contains the cross-platform Python release packages for **NeuroView DICOM** and receives locally built standalone executables.

## Included Packages (`v0.2.0`)
- **`neuroview_dicom-0.2.0-py3-none-any.whl`** — Cross-platform wheel (Windows / Linux / macOS):
  ```bash
  pip install release/neuroview_dicom-0.2.0-py3-none-any.whl
  neuroview --demo
  ```
- **`neuroview_dicom-0.2.0.tar.gz`** — Full source distribution archive.
- **`SHA256SUMS.txt`** — SHA-256 verification checksums.

## Standalone Windows `.exe` & Linux Executables
Self-contained single-file executables (`NeuroViewDICOM-v0.2.0-windows-x64.exe` and `NeuroViewDICOM-v0.2.0-linux-x64`) are published on the repository's **GitHub Releases** page (or built locally via `.\build\build_windows.ps1` on Windows or `./build/build_linux.sh` on Linux).
