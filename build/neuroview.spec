# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for packaging NeuroView DICOM into release/."""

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
    [],
    exclude_binaries=True,
    name="NeuroViewDICOM",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="NeuroViewDICOM",
)
