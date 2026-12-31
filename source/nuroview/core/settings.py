"""Headless application preferences model (zero Qt dependencies)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AppSettings:
    """User-configurable clinical workstation preferences."""

    dark_theme: bool = True
    show_dynamic_guides: bool = True
    history_depth: int = 50
    show_overlays: bool = True
    show_slice_markers: bool = True
