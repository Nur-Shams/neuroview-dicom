"""Measurements & Annotations Manager panel with slice jumping and CSV/JSON export."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuroview.core.measurements import MeasurementItem, MeasurementStore
from neuroview.ui.icons import get_icon


class MeasurementsPanel(QWidget):
    """Interactive list of all measurements/annotations with click-to-jump and export."""

    jump_to_measurement = Signal(str, int)  # (series_uid, slice_index)
    delete_requested = Signal(str)  # item_id
    clear_all_requested = Signal()
    export_csv_requested = Signal()
    export_json_requested = Signal()

    def __init__(self, store: MeasurementStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.store = store

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 8)
        layout.setSpacing(6)

        title = QLabel("MEASUREMENTS & ANNOTATIONS")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        self.summary_lbl = QLabel("0 measurements")
        self.summary_lbl.setStyleSheet("color: #9CDCFE; font-size: 11px; padding: 2px 4px;")
        layout.addWidget(self.summary_lbl)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Type", "Slice", "Value / Stats", "ID"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellClicked.connect(self._on_row_clicked)
        layout.addWidget(self.table, 1)

        btn_row1 = QHBoxLayout()
        del_btn = QPushButton("Delete Selected")
        del_btn.setIcon(get_icon("trash", "#D4D4D4", 14))
        del_btn.clicked.connect(self._delete_selected)
        clr_btn = QPushButton("Clear All")
        clr_btn.setObjectName("DangerButton")
        clr_btn.clicked.connect(self.clear_all_requested.emit)
        btn_row1.addWidget(del_btn)
        btn_row1.addWidget(clr_btn)
        layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        csv_btn = QPushButton("Export CSV")
        csv_btn.clicked.connect(self.export_csv_requested.emit)
        json_btn = QPushButton("Export JSON")
        json_btn.clicked.connect(self.export_json_requested.emit)
        btn_row2.addWidget(csv_btn)
        btn_row2.addWidget(json_btn)
        layout.addLayout(btn_row2)

    def refresh(self) -> None:
        items = self.store.items
        self.summary_lbl.setText(f"{len(items)} measurement(s) — click a row to jump to slice")
        self.table.setRowCount(len(items))
        for row, m in enumerate(items):
            t_item = QTableWidgetItem(m.kind.value.replace("_", " ").title())
            s_item = QTableWidgetItem(f"Im {m.slice_index + 1}")
            v_item = QTableWidgetItem(m.summary_text.replace("\n", " · "))
            id_item = QTableWidgetItem(m.id)
            t_item.setData(Qt.ItemDataRole.UserRole, m)
            self.table.setItem(row, 0, t_item)
            self.table.setItem(row, 1, s_item)
            self.table.setItem(row, 2, v_item)
            self.table.setItem(row, 3, id_item)

    def _on_row_clicked(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item is None:
            return
        m: MeasurementItem = item.data(Qt.ItemDataRole.UserRole)
        if m is not None:
            self.jump_to_measurement.emit(m.series_uid, m.slice_index)

    def _delete_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        item = self.table.item(row, 0)
        if item is not None:
            m: MeasurementItem = item.data(Qt.ItemDataRole.UserRole)
            if m is not None:
                self.delete_requested.emit(m.id)
