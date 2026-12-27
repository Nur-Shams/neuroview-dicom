"""VS Code-style far-left slim Activity Bar switching sidebar views."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QToolButton, QVBoxLayout, QWidget

from neuroview.ui.icons import get_icon


class ActivityBar(QWidget):
    """Vertical VS Code-style icon rail on the far left edge."""

    panel_selected = Signal(int)
    toggle_sidebar_requested = Signal()

    ITEMS = (
        (0, "folder", "Study & Series Explorer"),
        (1, "measure_list", "Measurements & Annotations"),
        (2, "mpr_3d", "2D Layouts, Localizer & 3D MPR"),
        (3, "ml", "ML & Image Processing Studio"),
        (4, "tags", "DICOM & Philips Tag Inspector"),
        (5, "report", "Documentation & Report Generator (PDF / DOCX)"),
    )
    REPORT_INDEX = 5
    SETTINGS_INDEX = 6

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ActivityBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(48)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 6)
        layout.setSpacing(2)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[int, QToolButton] = {}
        self._active_idx = 0

        for idx, icon_name, tooltip in self.ITEMS:
            btn = self._make_button(idx, icon_name, tooltip, 22)
            layout.addWidget(btn)

        self._buttons[0].setChecked(True)
        layout.addStretch()

        # Bottom Settings & Preferences gear icon
        settings_btn = self._make_button(
            self.SETTINGS_INDEX, "settings", "Settings & Preferences (Ctrl+,)", 22
        )
        layout.addWidget(settings_btn)

    def _make_button(self, idx: int, icon_name: str, tooltip: str, size: int) -> QToolButton:
        btn = QToolButton(self)
        btn.setObjectName("ActivityButton")
        btn.setIcon(get_icon(icon_name, "#D4D4D4", size))
        btn.setIconSize(QSize(size, size))
        btn.setToolTip(tooltip)
        btn.setCheckable(True)
        btn.clicked.connect(lambda _=False, i=idx: self._on_button_clicked(i))
        self._group.addButton(btn, idx)
        self._buttons[idx] = btn
        return btn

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
