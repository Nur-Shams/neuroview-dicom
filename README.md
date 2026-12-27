# NeuroView DICOM

Modern **VS Code–inspired Qt6 (`PySide6 6.10.x`)** 2D, 3D, and Multi-Planar Reconstruction (MPR) Medical DICOM Viewer with **Philips MRI support** and a modular **ML image processing & detection** architecture.

Built with a strict headless/UI separation (`core/` and `ml/` have **zero Qt dependencies**) so the exact same DICOM, geometry, measurement, and ML pipelines can seamlessly power a future **web-based backend (FastAPI / WebSockets)**.

---

## Key Features

### Modern VS Code–Inspired Clinical UI
- **Activity Bar + Collapsible Sidebar:** Study & Series Explorer (with live thumbnails), Measurements Manager, 2D/MPR/3D Controls, ML Detection Studio, and Searchable DICOM & Philips Tag Inspector.
- **Command Palette (`Ctrl+Shift+P`):** Keyboard-first fuzzy command launcher for every tool, layout, preset, and ML pipeline.
- **Clinical Overlays & Orientation:** 4-corner MRI/CT overlays (`TR`, `TE`, `ET`, Coil, Slice Thickness, Zoom, `W/L`, Field Strength, Scanner Model, `DFOV`), dynamic oblique 4-edge anatomical orientation markers (e.g., `AL` / `PR` / `RA` / `LP`), and calibrated physical `cm` scale ruler.
- **Dark+ & Light+ Themes** with crisp HiDPI SVG icons and pure `#000000` diagnostic viewports.
- **Crash-Safe Design:** Threaded non-blocking DICOM loading, corrupt-file resilience, CPU-vectorized 3D rendering (zero GPU driver crashes), and a global exception recovery guard.

### Philips MRI & DICOM Support
- Classic single-frame DICOM & **Philips Enhanced MR multi-frame** (`PerFrameFunctionalGroupsSequence` / `SharedFunctionalGroupsSequence`).
- Standard `RescaleSlope`/`RescaleIntercept` plus Philips private tags (`2001`/`2005`, including `ScaleSlope (2005,100E)` & `ScaleIntercept (2005,100D)`).
- Compressed transfer syntax decoding (`pylibjpeg` JPEG / JPEG2000 / RLE).
- **Localizer / Scout Reference Lines** (`Off` / `Current` / `All`) across linked viewports in `1×2` and `2×2` hanging protocols.

### 2D Navigation, Measurement & 3D/MPR Tools
- **Navigation:** Smooth stack scrolling (wheel / arrow keys / right-edge scrub bar), Cine Movie player (`1–30 fps`), Window/Level (`Right-Drag` anytime + clinical presets + Auto W/L), Pan (`Middle-Drag` anytime), Zoom (`Ctrl+Wheel` anytime), Rotate, Flip, Invert, LUT Colormaps, and **2.5× Magnifier Loupe**.
- **Calibrated Measurements (`mm`, `mm²`, `cm²`, `°`):** Length, 3-Point Angle, 4-Point Cobb Angle, Ellipse ROI, Rectangle ROI, Polygon/Freehand ROI (Area, Mean, SD, Min, Max), Pixel Probe, Arrow/Text Annotations, draggable control handles, Undo/Redo, and CSV/JSON export.
- **3D & Orthogonal MPR (`Alt+4`):** Synchronized Axial / Sagittal / Coronal reslicing with draggable crosshairs, thick-slab `MIP` / `AvgIP` / `MinIP`, and an interactive 360° **3D Volume Raycaster** (`MIP`, `Shaded Surface`, `AvgIP`, `MinIP`) with `A/P/L/R/S/ISO` presets.

### Modular ML Processing & Detection Studio
- **Real-Time Preprocessing Pipeline:** MRI Bias-Field Normalization, Adaptive Local Contrast (CLAHE preserving bright focal peaks), Edge-Preserving Denoise, and Detail Sharpening.
- **Built-in Detectors & Segmenters:**
  - **Focal Hyperintensity Detector** (Z-score + morphological candidate detection with bounding boxes, confidence scores, and `mm²` area — runs on single slice or full 3D series).
  - **Multi-Class Tissue Segmenter** (3-class anatomical segmentation overlay).
  - **Plug-and-Play ONNX Adapter (`ONNXDetectorAdapter`)**: Drop in trained `.onnx` models (U-Net / MONAI / YOLOv8-seg) using the clean `BaseMLDetector` interface.

---

## Project Structure

```text
neuroview-dicom/
├── pyproject.toml
├── README.md
├── LICENSE
├── source/                      # Application source code & test suite
│   ├── neuroview/
│   │   ├── app.py               # Crash-guarded Qt6 application entry point
│   │   ├── core/                # Headless imaging engine (zero Qt imports — Web-ready)
│   │   │   ├── models.py        # Patient, Study, Series, Slice, DicomTagEntry
│   │   │   ├── dicom_loader.py  # Classic + Philips Enhanced MR loader & private tags
│   │   │   ├── geometry.py      # 3D LPS math, oblique orientation labels, scout lines
│   │   │   ├── windowing.py     # W/L LUT, auto-windowing, clinical presets, colormaps
│   │   │   ├── volume.py        # 3D Volume, orthogonal MPR + slabs, 3D raycaster
│   │   │   ├── measurements.py  # Calibrated measurement & ROI engine, Undo/Redo, CSV/JSON
│   │   │   └── sample_generator.py # Built-in Philips Ingenia 3T MRI demo generator
│   │   ├── ml/                  # Headless ML processing & detection engine (Web-ready)
│   │   │   ├── base.py          # BaseMLProcessor, BaseMLDetector, MLPipelineRegistry
│   │   │   ├── processors.py    # Bias-field, CLAHE, Denoise, Sharpen
│   │   │   └── detectors.py     # Focal Hyperintensity Detector, Tissue Segmenter, ONNX Adapter
│   │   └── ui/                  # PySide6 (Qt 6.10.x) VS Code-style desktop UI
│   │       ├── main_window.py
│   │       ├── viewport_2d.py
│   │       ├── viewport_mpr.py
│   │       ├── command_palette.py
│   │       ├── theme.py
│   │       ├── icons.py
│   │       └── panels/          # ActivityBar, Explorer, Measurements, MPR3D, MLStudio, Tags
│   └── tests/                   # Pytest unit + headless Qt6 GUI smoke tests
├── build/                       # Packaging scripts & PyInstaller spec
│   ├── build_windows.ps1        # Build wheel & standalone Windows .exe -> release/
│   ├── build_linux.sh           # Build wheel & standalone Linux/macOS bundle -> release/
│   ├── neuroview.spec           # PyInstaller specification
│   └── README.md
└── release/                     # Packaged release outputs (.whl, .tar.gz, NeuroViewDICOM/)
    └── README.md
```

---

## Quick Start (Windows / Linux / macOS)

Requires **Python 3.11+** (tested with **Python 3.12** and **PySide6 6.10.3** matching Qt 6.10.3).

```bash
# 1. Clone the repository
git clone https://github.com/Nur-Shams/neuroview-dicom.git
cd neuroview-dicom

# 2. Create & activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -e ".[dev]"

# 4. Launch with the built-in Philips 3T MRI Demo Study
neuroview --demo

# Or launch and open your own DICOM folder directly
neuroview "C:\path\to\your\dicom_folder"
```

### Build & Package Release (`build/` → `release/`)
```powershell
# Windows (wheel + standalone NeuroViewDICOM.exe into release/)
.\build\build_windows.ps1

# Linux / macOS (wheel into release/)
./build/build_linux.sh --wheel-only
```

### Optional ONNX Deep-Learning Support
```bash
pip install -e ".[ml]"
```

### Running Tests
```bash
pytest -v
```

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+Shift+P` | Open VS Code Command Palette |
| `Ctrl+O` / `Ctrl+Shift+O` | Open DICOM Folder / Files |
| `Alt+1` / `Alt+2` / `Alt+3` / `Alt+4` | Switch Layout (`1×1`, `1×2`, `2×2`, `MPR + 3D`) |
| `W` / `S` / `P` / `Z` / `G` | Window/Level, Scroll, Pan, Zoom, Magnifier Loupe |
| `L` / `E` | Linear Distance Ruler / Ellipse ROI |
| `Right-Drag` / `Middle-Drag` / `Ctrl+Wheel` | Universal W/L, Pan, Zoom (from any tool) |
| `Space` | Play / Pause Cine Loop |
| `A` / `I` / `R` / `O` | Auto W/L, Invert, Reset View, Toggle Overlays |
| `Ctrl+B` / `Ctrl+` `` ` `` | Toggle Sidebar / Toggle Bottom Log & Tags Panel |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo Measurement |
