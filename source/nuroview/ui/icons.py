"""Programmatic HiDPI SVG icon factory and multi-resolution nuroView product logo loader."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SVG_PATHS: dict[str, str] = {
    "folder": '<path d="M3 6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6z"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    "layout_1x1": '<rect x="3" y="3" width="18" height="18" rx="2"/>',
    "layout_1x2": '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="12" y1="3" x2="12" y2="21"/>',
    "layout_2x2": '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="12" y1="3" x2="12" y2="21"/><line x1="3" y1="12" x2="21" y2="12"/>',
    "mpr_3d": '<polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2"/><polyline points="3 7 12 12 21 7"/><line x1="12" y1="12" x2="12" y2="22"/>',
    "wl": '<circle cx="12" cy="12" r="9"/><path d="M12 3a9 9 0 0 0 0 18z" fill="{color}"/>',
    "pan": '<path d="M18 11V6a1.5 1.5 0 0 0-3 0v4M15 10V4.5a1.5 1.5 0 0 0-3 0V10M12 10V5.5a1.5 1.5 0 0 0-3 0V12l-2-1.5a1.5 1.5 0 0 0-2 2.2L9 19a4 4 0 0 0 3 1.5h2.5A4.5 4.5 0 0 0 19 16v-5a1.5 1.5 0 0 0-1-1.4z"/>',
    "zoom": '<circle cx="10.5" cy="10.5" r="6.5"/><line x1="21" y1="21" x2="15.2" y2="15.2"/><line x1="10.5" y1="7.5" x2="10.5" y2="13.5"/><line x1="7.5" y1="10.5" x2="13.5" y2="10.5"/>',
    "loupe": '<circle cx="10.5" cy="10.5" r="7"/><circle cx="10.5" cy="10.5" r="3" stroke-dasharray="2 2"/><line x1="21" y1="21" x2="15.6" y2="15.6"/>',
    "length": '<line x1="4" y1="20" x2="20" y2="4"/><line x1="4" y1="15" x2="9" y2="20"/><line x1="15" y1="4" x2="20" y2="9"/>',
    "angle": '<polyline points="19 19 5 19 16 6"/><path d="M10.5 19a5.5 5.5 0 0 0-1.6-3.9"/>',
    "cobb": '<line x1="4" y1="8" x2="18" y2="4"/><line x1="4" y1="16" x2="18" y2="20"/><line x1="12" y1="6" x2="12" y2="18" stroke-dasharray="2 2"/>',
    "ellipse": '<ellipse cx="12" cy="12" rx="8.5" ry="6"/>',
    "rect": '<rect x="4" y="6" width="16" height="12" rx="1"/>',
    "polygon": '<polygon points="12 3 20 9 17 20 6 19 4 9"/>',
    "probe": '<circle cx="12" cy="12" r="2.5"/><line x1="12" y1="3" x2="12" y2="8"/><line x1="12" y1="16" x2="12" y2="21"/><line x1="3" y1="12" x2="8" y2="12"/><line x1="16" y1="12" x2="21" y2="12"/>',
    "arrow": '<line x1="19" y1="19" x2="5" y2="5"/><polyline points="12 5 5 5 5 12"/>',
    "rotate_l": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><polyline points="3 3 3 8 8 8"/>',
    "rotate_r": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><polyline points="21 3 21 8 16 8"/>',
    "flip_h": '<polyline points="8 6 3 12 8 18"/><polyline points="16 6 21 12 16 18"/><line x1="12" y1="3" x2="12" y2="21" stroke-dasharray="2 2"/>',
    "flip_v": '<polyline points="6 8 12 3 18 8"/><polyline points="6 16 12 21 18 16"/><line x1="3" y1="12" x2="21" y2="12" stroke-dasharray="2 2"/>',
    "invert": '<rect x="3" y="3" width="18" height="18" rx="3"/><polygon points="3 21 21 3 21 21" fill="{color}"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
    "overlay": '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="6" y1="7" x2="11" y2="7"/><line x1="6" y1="10" x2="9" y2="10"/><line x1="13" y1="17" x2="18" y2="17"/>',
    "localizer": '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="3" y1="9" x2="21" y2="9" stroke-dasharray="3 2"/><line x1="3" y1="13" x2="21" y2="13"/><line x1="3" y1="17" x2="21" y2="17" stroke-dasharray="3 2"/>',
    "undo": '<polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/>',
    "redo": '<polyline points="15 14 20 9 15 4"/><path d="M4 20v-7a4 4 0 0 1 4-4h12"/>',
    "trash": '<polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/>',
    "camera": '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
    "play": '<polygon points="6 4 20 12 6 20 6 4" fill="{color}"/>',
    "pause": '<rect x="6" y="4" width="4" height="16" fill="{color}"/><rect x="14" y="4" width="4" height="16" fill="{color}"/>',
    "ml": '<path d="M12 2l2.4 5.2L20 9.5l-5.6 2.3L12 17l-2.4-5.2L4 9.5l5.6-2.3L12 2z"/><circle cx="19" cy="18" r="2"/><circle cx="5" cy="18" r="1.5"/>',
    "tags": '<polyline points="7 8 3 12 7 16"/><polyline points="17 8 21 12 17 16"/><line x1="14" y1="4" x2="10" y2="20"/>',
    "command": '<rect x="3" y="4" width="18" height="16" rx="2"/><polyline points="7 9 10 12 7 15"/><line x1="12" y1="15" x2="17" y2="15"/>',
    "theme": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    "scroll": '<line x1="12" y1="4" x2="12" y2="20"/><polyline points="8 8 12 4 16 8"/><polyline points="8 16 12 20 16 16"/>',
    "measure_list": '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><circle cx="4" cy="6" r="1.2" fill="{color}"/><circle cx="4" cy="12" r="1.2" fill="{color}"/><circle cx="4" cy="18" r="1.2" fill="{color}"/>',
    "sparkle_demo": '<polygon points="12 2 15 9 22 9 16.5 13.5 18.5 21 12 16.5 5.5 21 7.5 13.5 2 9 9 9 12 2"/>',
    "select": '<path d="M5 3l14 9-6.5 1.5L9.5 20 5 3z"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
    "bidirectional": '<line x1="4" y1="20" x2="20" y2="4"/><line x1="7" y1="7" x2="17" y2="17"/><circle cx="4" cy="20" r="1.5" fill="{color}"/><circle cx="20" cy="4" r="1.5" fill="{color}"/><circle cx="7" cy="7" r="1.5" fill="{color}"/><circle cx="17" cy="17" r="1.5" fill="{color}"/>',
    "wl_roi": '<rect x="3" y="4" width="18" height="16" rx="2" stroke-dasharray="3 2"/><circle cx="12" cy="12" r="4.5"/><path d="M12 7.5a4.5 4.5 0 0 0 0 9z" fill="{color}"/>',
    "sync": '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
    "chart": '<line x1="4" y1="20" x2="20" y2="20"/><line x1="4" y1="4" x2="4" y2="20"/><polyline points="6 16 10 10 14 13 19 6"/>',
    "report": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/>',
    # Frameless window control glyphs
    "win_min": '<line x1="5" y1="12" x2="19" y2="12"/>',
    "win_max": '<rect x="5" y="5" width="14" height="14" rx="1"/>',
    "win_restore": '<rect x="5" y="8" width="11" height="11" rx="1"/><path d="M8 8V6a1 1 0 0 1 1-1h9a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1h-2"/>',
    "win_close": '<line x1="6" y1="6" x2="18" y2="18"/><line x1="18" y1="6" x2="6" y2="18"/>',
}


def _find_asset(filename: str) -> Path | None:
    """Locate bundled nuroview/assets/<filename> in source tree, wheel, or PyInstaller bundle."""
    candidates: list[Path] = []
    if hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "nuroview" / "assets" / filename)  # type: ignore[attr-defined]
    candidates.append(Path(__file__).resolve().parent.parent / "assets" / filename)
    for p in candidates:
        if p.is_file():
            return p
    return None


@lru_cache(maxsize=32)
def get_app_logo_pixmap(size: int = 32) -> QPixmap:
    """Render the crisp nuroView product logo at the requested pixel size."""
    svg_path = _find_asset("nuroview.svg")
    if svg_path is not None:
        renderer = QSvgRenderer(str(svg_path))
        if renderer.isValid():
            pm = QPixmap(size, size)
            pm.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pm)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            renderer.render(painter, QRectF(0, 0, size, size))
            painter.end()
            return pm

    png_path = _find_asset("nuroview_256.png")
    if png_path is not None:
        pm = QPixmap(str(png_path))
        if not pm.isNull():
            return pm.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)

    return get_icon("mpr_3d", "#38BDF8", size).pixmap(size, size)


@lru_cache(maxsize=4)
def get_app_logo_icon() -> QIcon:
    """Build a multi-resolution QIcon (16..256 px) so Windows Taskbar, Alt-Tab, and Titlebar stay razor sharp."""
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        pm = get_app_logo_pixmap(sz)
        if not pm.isNull():
            icon.addPixmap(pm)
    return icon


@lru_cache(maxsize=256)
def get_icon(name: str, color: str = "#D4D4D4", size: int = 20) -> QIcon:
    """Render a crisp vector SVG icon into a QIcon."""
    body = _SVG_PATHS.get(name, _SVG_PATHS["file"]).format(color=color)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    return QIcon(pm)
