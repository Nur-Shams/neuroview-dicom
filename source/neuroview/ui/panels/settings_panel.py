"""Settings & Preferences sidebar panel (Theme, Drawing Guides, History Depth, Display)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neuroview.core.settings import AppSettings


class SettingsPanel(QWidget):
    """Clinical workstation settings & preferences panel opened from the Activity Bar gear icon."""

    theme_changed = Signal(bool)  # True = Dark+, False = Light+
    dynamic_guides_changed = Signal(bool)
    history_depth_changed = Signal(int)
    overlays_changed = Signal(bool)
    slice_markers_changed = Signal(bool)

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 8)
        layout.setSpacing(8)

        title = QLabel("SETTINGS & PREFERENCES")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        # 1. Appearance / Theme
        theme_box = QGroupBox("Appearance")
        tl = QVBoxLayout(theme_box)
        tl.setSpacing(6)
        t_row = QHBoxLayout()
        t_row.addWidget(QLabel("Theme:"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("Dark+ (Clinical Dark)", True)
        self.theme_combo.addItem("Light+ (Clinical Light)", False)
        self.theme_combo.setCurrentIndex(0 if settings.dark_theme else 1)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        t_row.addWidget(self.theme_combo, 1)
        tl.addLayout(t_row)
        layout.addWidget(theme_box)

        # 2. Drawing & Annotation Preferences
        draw_box = QGroupBox("Drawing && Annotations")
        dl = QVBoxLayout(draw_box)
        dl.setSpacing(6)

        self.dynamic_guides_cb = QCheckBox("Dynamic angle && distance guides")
        self.dynamic_guides_cb.setToolTip(
            "Display live angle arcs, reference axes, ΔX/ΔY, and distance readouts while drawing or editing tools."
        )
        self.dynamic_guides_cb.setChecked(settings.show_dynamic_guides)
        self.dynamic_guides_cb.toggled.connect(self._on_dynamic_guides_toggled)
        dl.addWidget(self.dynamic_guides_cb)

        self.slice_markers_cb = QCheckBox("Annotated slice markers")
        self.slice_markers_cb.setToolTip(
            "Highlight annotated slices with color-coded ticks along the right-side viewport scrollbar."
        )
        self.slice_markers_cb.setChecked(settings.show_slice_markers)
        self.slice_markers_cb.toggled.connect(self._on_slice_markers_toggled)
        dl.addWidget(self.slice_markers_cb)

        hist_row = QHBoxLayout()
        hist_lbl = QLabel("History depth:")
        hist_lbl.setToolTip("Maximum number of Undo / Redo steps retained independently for each slice.")
        self.history_depth_spin = QSpinBox()
        self.history_depth_spin.setRange(5, 200)
        self.history_depth_spin.setValue(settings.history_depth)
        self.history_depth_spin.setSuffix(" steps")
        self.history_depth_spin.valueChanged.connect(self._on_history_depth_changed)
        hist_row.addWidget(hist_lbl)
        hist_row.addWidget(self.history_depth_spin, 1)
        dl.addLayout(hist_row)
        layout.addWidget(draw_box)

        # 3. Viewport Display Preferences
        disp_box = QGroupBox("Viewport Display")
        vl = QVBoxLayout(disp_box)
        vl.setSpacing(6)

        self.overlays_cb = QCheckBox("Show 4-corner clinical overlays")
        self.overlays_cb.setChecked(settings.show_overlays)
        self.overlays_cb.toggled.connect(self._on_overlays_toggled)
        vl.addWidget(self.overlays_cb)
        layout.addWidget(disp_box)

        hint = QLabel(
            "Tip: Default cursor selects, moves, edits (double-click or right-click), and deletes (Del) "
            "any annotation at any time. Clicking an active toolbar tool again returns to Selection Cursor."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888888; font-size: 11px; padding: 4px;")
        layout.addWidget(hint)
        layout.addStretch()

    def _on_theme_changed(self, idx: int) -> None:
        dark = bool(self.theme_combo.itemData(idx))
        self._settings.dark_theme = dark
        self.theme_changed.emit(dark)

    def _on_dynamic_guides_toggled(self, checked: bool) -> None:
        self._settings.show_dynamic_guides = checked
        self.dynamic_guides_changed.emit(checked)

    def _on_slice_markers_toggled(self, checked: bool) -> None:
        self._settings.show_slice_markers = checked
        self.slice_markers_changed.emit(checked)

    def _on_history_depth_changed(self, value: int) -> None:
        self._settings.history_depth = value
        self.history_depth_changed.emit(value)

    def _on_overlays_toggled(self, checked: bool) -> None:
        self._settings.show_overlays = checked
        self.overlays_changed.emit(checked)

    def sync_from_settings(self, settings: AppSettings) -> None:
        self._settings = settings
        self.theme_combo.blockSignals(True)
        self.theme_combo.setCurrentIndex(0 if settings.dark_theme else 1)
        self.theme_combo.blockSignals(False)

        self.dynamic_guides_cb.blockSignals(True)
        self.dynamic_guides_cb.setChecked(settings.show_dynamic_guides)
        self.dynamic_guides_cb.blockSignals(False)

        self.slice_markers_cb.blockSignals(True)
        self.slice_markers_cb.setChecked(settings.show_slice_markers)
        self.slice_markers_cb.blockSignals(False)

        self.history_depth_spin.blockSignals(True)
        self.history_depth_spin.setValue(settings.history_depth)
        self.history_depth_spin.blockSignals(False)

        self.overlays_cb.blockSignals(True)
        self.overlays_cb.setChecked(settings.show_overlays)
        self.overlays_cb.blockSignals(False)
