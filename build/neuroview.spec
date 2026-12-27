# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller single-file (--onefile) specification for NeuroView DICOM.

Produces a single self-contained executable (NeuroViewDICOM.exe on Windows,
NeuroViewDICOM on Linux/macOS) with zero external Python or Qt dependencies.
"""

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
ENTRY = ROOT / "source" / "neuroview" / "app.py"

hiddenimports = [
    "PySide6.QtSvg",
    "pydicom.encoders.gdcm",
    "pydicom.encoders.pylibjpeg",
    "pydicom.pixels.decoders.pylibjpeg",
    "pylibjpeg",
    "libjpeg",
    "openjpeg",
    "scipy.ndimage",
]

a = Analysis(
    [str(ENTRY)],
    pathex=[str(ROOT / "source")],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="NeuroViewDICOM",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
)
