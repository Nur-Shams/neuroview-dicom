# Build Configuration (`build/`)

This folder contains the packaging scripts and PyInstaller specification used to build **NeuroView DICOM** from `source/` and output distributable artifacts into `release/`.

## Windows (PowerShell)
```powershell
# Build Python wheel + standalone Windows app into release/
.\build\build_windows.ps1

# Build Python wheel only (fast)
.\build\build_windows.ps1 -WheelOnly
```

## Linux / macOS (Bash)
```bash
# Build Python wheel + standalone app into release/
./build/build_linux.sh

# Build Python wheel only (fast)
./build/build_linux.sh --wheel-only
```

Temporary intermediate files generated during compilation are stored under `build/work/` (gitignored). Final distributable packages are placed in `release/`.
