"""Searchable DICOM & Philips Private Tag Inspector panel."""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuroview.core.models import DicomTagEntry, SliceData


class TagsPanel(QWidget):
    """Live searchable DICOM metadata table with Philips private tag filter."""

    def __init__(self, compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tags: list[DicomTagEntry] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0 if not compact else 4, 6, 6)
        layout.setSpacing(6)

        if not compact:
            title = QLabel("DICOM & PHILIPS TAG INSPECTOR")
            title.setObjectName("PanelTitle")
            layout.addWidget(title)

        filter_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search tags (e.g. 2005, TR, Scale, Philips, Patient)...")
        self.search_input.textChanged.connect(self._render_filtered)
        self.private_only_cb = QCheckBox("Private only")
        self.private_only_cb.toggled.connect(self._render_filtered)
        filter_row.addWidget(self.search_input, 1)
        filter_row.addWidget(self.private_only_cb)
        layout.addLayout(filter_row)

        self.count_lbl = QLabel("0 tags")
        self.count_lbl.setStyleSheet("color: #9CDCFE; font-size: 11px;")
        layout.addWidget(self.count_lbl)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Tag", "VR", "Name / Keyword", "Value"])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.resizeSection(2, 160)
        layout.addWidget(self.table, 1)

    def set_slice(self, sl: SliceData | None) -> None:
        self._tags = list(sl.tags) if sl is not None else []
        self._render_filtered()

    def _render_filtered(self) -> None:
        q = self.search_input.text().strip().lower()
        priv_only = self.private_only_cb.isChecked()
        filtered = [
            t
            for t in self._tags
            if (not priv_only or t.is_private)
            and (not q or q in f"{t.tag} {t.vr} {t.keyword} {t.name} {t.value}".lower())
        ]
        self.count_lbl.setText(f"Showing {len(filtered)} of {len(self._tags)} tags")
        self.table.setRowCount(len(filtered))
        for r, entry in enumerate(filtered):
            t_item = QTableWidgetItem(entry.tag)
            v_item = QTableWidgetItem(entry.vr)
            n_item = QTableWidgetItem(entry.name or entry.keyword)
            val_item = QTableWidgetItem(entry.value)
            if entry.is_private:
                t_item.setForeground(QColor("#CE93D8"))
                n_item.setForeground(QColor("#CE93D8"))
            self.table.setItem(r, 0, t_item)
            self.table.setItem(r, 1, v_item)
            self.table.setItem(r, 2, n_item)
            self.table.setItem(r, 3, val_item)
