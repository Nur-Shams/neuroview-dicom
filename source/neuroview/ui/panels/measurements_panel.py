"""Measurements & Annotations Manager panel with selection sync, label editing, and CSV/JSON export."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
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
    """Interactive list of all measurements/annotations with click-to-jump, edit, delete, and export."""

    jump_to_measurement = Signal(str, int)  # (series_uid, slice_index)
    measurement_selected = Signal(str)  # item_id
    edit_label_requested = Signal(str, str)  # (item_id, new_label)
    analyze_requested = Signal(str)  # item_id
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
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        layout.addWidget(self.table, 1)

        analyze_btn = QPushButton("Intensity Profile / ROI Histogram")
        analyze_btn.setIcon(get_icon("chart", "#4FC1FF", 14))
        analyze_btn.clicked.connect(self._analyze_selected)
        layout.addWidget(analyze_btn)

        btn_row1 = QHBoxLayout()
        edit_btn = QPushButton("Edit Label")
        edit_btn.clicked.connect(self._edit_selected_label)
        del_btn = QPushButton("Delete")
        del_btn.setIcon(get_icon("trash", "#D4D4D4", 14))
        del_btn.clicked.connect(self._delete_selected)
        clr_btn = QPushButton("Clear All")
        clr_btn.setObjectName("DangerButton")
        clr_btn.clicked.connect(self.clear_all_requested.emit)
        btn_row1.addWidget(edit_btn)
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

    def refresh(self, selected_id: str | None = None) -> None:
        items = self.store.items
        self.summary_lbl.setText(f"{len(items)} annotation(s) — click to jump/select, double-click to edit")
        self.table.setRowCount(len(items))
        sel_row = -1
        for row, m in enumerate(items):
            t_item = QTableWidgetItem(f"● {m.kind.value.replace('_', ' ').title()}")
            t_item.setForeground(QColor(m.color))
            s_item = QTableWidgetItem(f"Im {m.slice_index + 1}")
            v_item = QTableWidgetItem(m.summary_text.replace("\n", " · "))
            id_item = QTableWidgetItem(m.id)
            t_item.setData(Qt.ItemDataRole.UserRole, m)
            self.table.setItem(row, 0, t_item)
            self.table.setItem(row, 1, s_item)
            self.table.setItem(row, 2, v_item)
            self.table.setItem(row, 3, id_item)
            if selected_id is not None and m.id == selected_id:
                sel_row = row
        if sel_row >= 0:
            self.table.selectRow(sel_row)

    def select_item(self, item_id: str | None) -> None:
        if item_id is None:
            self.table.clearSelection()
            return
        for row in range(self.table.rowCount()):
            cell = self.table.item(row, 0)
            if cell is not None:
                m: MeasurementItem = cell.data(Qt.ItemDataRole.UserRole)
                if m is not None and m.id == item_id:
                    self.table.selectRow(row)
                    return

    def _current_item(self) -> MeasurementItem | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        cell = self.table.item(row, 0)
        if cell is None:
            return None
        return cell.data(Qt.ItemDataRole.UserRole)

    def _on_row_clicked(self, row: int, _col: int) -> None:
        cell = self.table.item(row, 0)
        if cell is None:
            return
        m: MeasurementItem = cell.data(Qt.ItemDataRole.UserRole)
        if m is not None:
            self.jump_to_measurement.emit(m.series_uid, m.slice_index)
            self.measurement_selected.emit(m.id)

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        self.table.selectRow(row)
        self._edit_selected_label()

    def _edit_selected_label(self) -> None:
        m = self._current_item()
        if m is None:
            return
        text, ok = QInputDialog.getText(self, "Edit Annotation Label", "Label / Note:", text=m.label)
        if ok:
            self.edit_label_requested.emit(m.id, text.strip())

    def _analyze_selected(self) -> None:
        m = self._current_item()
        if m is not None:
            self.analyze_requested.emit(m.id)

    def _delete_selected(self) -> None:
        m = self._current_item()
        if m is not None:
            self.delete_requested.emit(m.id)
