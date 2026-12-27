# Releases (`release/`)

This folder holds packaged **NeuroView DICOM** release artifacts produced by the scripts in `build/`:

- **Python Wheel (`neuroview_dicom-<version>-py3-none-any.whl`)** — installable anywhere via `pip install release/neuroview_dicom-*.whl`.
- **Source Distribution (`neuroview_dicom-<version>.tar.gz`)** — standard Python sdist package.
- **Standalone Desktop Bundle (`NeuroViewDICOM/`)** — self-contained executable (`NeuroViewDICOM.exe` on Windows, `NeuroViewDICOM` on Linux/macOS) built with `build/neuroview.spec`.

> Generated binary artifacts (`*.exe`, `*.whl`, `*.tar.gz`, `*.zip`, `NeuroViewDICOM/`) are excluded from Git via `.gitignore` to keep the repository lightweight. Run `.\build\build_windows.ps1` (Windows) or `./build/build_linux.sh` (Linux/macOS) to generate fresh release binaries locally.
