# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller single-file (--onefile) specification for nuroView.

Produces a single self-contained executable (nuroView.exe on Windows,
nuroView on Linux/macOS) with embedded product icon, PDF/DOCX report support,
and zero external Python or Qt dependencies.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
ENTRY = ROOT / "source" / "nuroview" / "app.py"
ASSETS_DIR = ROOT / "source" / "nuroview" / "assets"
ICON_FILE = ASSETS_DIR / "nuroview.ico"

hiddenimports = [
    "PySide6.QtSvg",
    "pydicom.encoders.gdcm",
    "pydicom.encoders.pylibjpeg",
    "pydicom.pixels.decoders.pylibjpeg",
    "pylibjpeg",
    "libjpeg",
    "openjpeg",
    "scipy.ndimage",
    "docx",
    "lxml.etree",
    "lxml._elementpath",
    *collect_submodules("reportlab"),
]

datas = [
    (str(ASSETS_DIR), "nuroview/assets"),
    *collect_data_files("docx"),
    *collect_data_files("reportlab"),
]

a = Analysis(
    [str(ENTRY)],
    pathex=[str(ROOT / "source")],
    binaries=[],
    datas=datas,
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
    name="nuroView",
    icon=str(ICON_FILE) if ICON_FILE.exists() else None,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
)
