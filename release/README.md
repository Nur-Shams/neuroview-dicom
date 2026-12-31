# Releases (`release/`)

This folder contains the cross-platform Python release packages for **nuroView** and receives locally built standalone executables.

## Included Packages (`v0.2.1`)
- **`nuroview-0.2.1-py3-none-any.whl`** — Cross-platform wheel (Windows / Linux / macOS):
  ```bash
  pip install release/nuroview-0.2.1-py3-none-any.whl
  nuroview --demo
  ```
- **`nuroview-0.2.1.tar.gz`** — Full source distribution archive.
- **`SHA256SUMS.txt`** — SHA-256 verification checksums.

## Standalone Windows `.exe` & Linux Executables
Self-contained single-file executables (`nuroView-v0.2.1-windows-x64.exe` and `nuroView-v0.2.1-linux-x64`) are published on the repository's **GitHub Releases** page (or built locally via `.\build\build_windows.ps1` on Windows or `./build/build_linux.sh` on Linux).
