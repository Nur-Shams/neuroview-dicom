"""VS Code-style far-left slim Activity Bar switching sidebar views."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QToolButton, QVBoxLayout, QWidget

from neuroview.ui.icons import get_icon


class ActivityBar(QWidget):
    """Vertical VS Code-style icon rail on the far left edge."""

    panel_selected = Signal(int)
    toggle_sidebar_requested = Signal()
    command_palette_requested = Signal()
    theme_toggle_requested = Signal()

    ITEMS = (
        (0, "folder", "Study & Series Explorer (Ctrl+Shift+E)"),
        (1, "measure_list", "Measurements & Annotations (Ctrl+Shift+M)"),
        (2, "mpr_3d", "2D Layouts, Localizer & 3D MPR (Ctrl+Shift+3)"),
        (3, "ml", "ML Processing & Detection Studio (Ctrl+Shift+A)"),
        (4, "tags", "DICOM & Philips Tag Inspector (Ctrl+Shift+T)"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ActivityBar")
        self.setFixedWidth(48)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 6)
        layout.setSpacing(2)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[int, QToolButton] = {}
        self._active_idx = 0

        for idx, icon_name, tooltip in self.ITEMS:
            btn = QToolButton(self)
            btn.setObjectName("ActivityButton")
            btn.setIcon(get_icon(icon_name, "#D4D4D4", 22))
            btn.setIconSize(QSize(22, 22))
            btn.setToolTip(tooltip)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, i=idx: self._on_button_clicked(i))
            self._group.addButton(btn, idx)
            self._buttons[idx] = btn
            layout.addWidget(btn)

        self._buttons[0].setChecked(True)
        layout.addStretch()

        # Bottom utility icons: Command Palette & Theme toggle
        cmd_btn = QToolButton(self)
        cmd_btn.setObjectName("ActivityButton")
        cmd_btn.setIcon(get_icon("command", "#B0B0B0", 20))
        cmd_btn.setIconSize(QSize(20, 20))
        cmd_btn.setToolTip("Command Palette (Ctrl+Shift+P)")
        cmd_btn.clicked.connect(self.command_palette_requested.emit)
        layout.addWidget(cmd_btn)

        theme_btn = QToolButton(self)
        theme_btn.setObjectName("ActivityButton")
        theme_btn.setIcon(get_icon("theme", "#B0B0B0", 20))
        theme_btn.setIconSize(QSize(20, 20))
        theme_btn.setToolTip("Toggle Dark / Light Theme")
        theme_btn.clicked.connect(self.theme_toggle_requested.emit)
        layout.addWidget(theme_btn)

    def _on_button_clicked(self, idx: int) -> None:
        if idx == self._active_idx:
            self.toggle_sidebar_requested.emit()
        else:
            self._active_idx = idx
            self.panel_selected.emit(idx)

    def set_active_panel(self, idx: int) -> None:
        if idx in self._buttons:
            self._active_idx = idx
            self._buttons[idx].setChecked(True)
