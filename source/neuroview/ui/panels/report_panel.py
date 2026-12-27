"""Clinical Documentation & Report Generation sidebar tab (PDF & DOCX)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuroview.core.report_generator import (
    ReportConfig,
    ReportSliceCandidate,
    SliceNoteStore,
)
from neuroview.ui.icons import get_icon


class ReportPanel(QWidget):
    """Documentation & Report Generator tab with A4/Letter/Legal templates, 1/2/4-up grids, and per-slice comments."""

    add_current_slice_requested = Signal()
    jump_to_slice_requested = Signal(str, int)  # (series_uid, slice_index)
    slice_note_changed = Signal(str, int, str)  # (series_uid, slice_index, comment)
    slice_inclusion_changed = Signal(str, int, bool)  # (series_uid, slice_index, included)
    auto_rules_changed = Signal()
    export_pdf_requested = Signal()
    export_docx_requested = Signal()

    _GRID_OPTIONS = (
        ("2-up (1×2 Grid)", "2-up"),
        ("1-up (Single + Detailed Notes)", "1-up"),
        ("4-up (2×2 Contact Grid)", "4-up"),
        ("Smart Auto (1-up & 2-up Mix)", "Auto"),
    )

    def __init__(self, note_store: SliceNoteStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.note_store = note_store
        self._candidates: list[ReportSliceCandidate] = []
        self._active_slice_key: tuple[str, int] | None = None
        self._updating_ui = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        title = QLabel("DOCUMENTATION & REPORT")
        title.setObjectName("PanelTitle")
        outer.addWidget(title)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        outer.addWidget(scroll, 1)

        content = QWidget()
        content.setObjectName("SideBarContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 4, 6, 8)
        layout.setSpacing(6)
        scroll.setWidget(content)

        # 1. Document Template & Page Layout
        tpl_box = QGroupBox("Template && Page Setup")
        tl = QVBoxLayout(tpl_box)
        tl.setSpacing(5)

        ps_row = QHBoxLayout()
        ps_row.addWidget(QLabel("Page Size:"))
        self.page_size_combo = QComboBox()
        self.page_size_combo.addItems(["A4", "Letter", "Legal"])
        ps_row.addWidget(self.page_size_combo, 1)
        tl.addLayout(ps_row)

        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Image Grid:"))
        self.grid_layout_combo = QComboBox()
        for label, key in self._GRID_OPTIONS:
            self.grid_layout_combo.addItem(label, key)
        grid_row.addWidget(self.grid_layout_combo, 1)
        tl.addLayout(grid_row)

        self.auto_ann_cb = QCheckBox("Auto-include annotated slices")
        self.auto_ann_cb.setChecked(True)
        self.auto_ann_cb.toggled.connect(lambda _: self.auto_rules_changed.emit())
        tl.addWidget(self.auto_ann_cb)

        self.auto_ml_cb = QCheckBox("Auto-include ML-detected slices")
        self.auto_ml_cb.setChecked(True)
        self.auto_ml_cb.toggled.connect(lambda _: self.auto_rules_changed.emit())
        tl.addWidget(self.auto_ml_cb)
        layout.addWidget(tpl_box)

        # 2. Key Slices & Per-Slice Notes / Comments
        slice_box = QGroupBox("Key Slices && Slice Comments")
        sl = QVBoxLayout(slice_box)
        sl.setSpacing(5)

        top_row = QHBoxLayout()
        self.selected_count_lbl = QLabel("0 slice(s)")
        self.selected_count_lbl.setStyleSheet("color: #9CDCFE; font-size: 11px;")
        add_btn = QPushButton("+ Add Slice")
        add_btn.setToolTip("Bookmark the active viewport slice to include it in the report")
        add_btn.clicked.connect(self.add_current_slice_requested.emit)
        top_row.addWidget(self.selected_count_lbl, 1)
        top_row.addWidget(add_btn)
        sl.addLayout(top_row)

        self.slices_table = QTableWidget(0, 3)
        self.slices_table.setMinimumHeight(115)
        self.slices_table.setMaximumHeight(165)
        self.slices_table.setHorizontalHeaderLabels(["Inc", "Slice", "Info"])
        self.slices_table.setAlternatingRowColors(True)
        self.slices_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.slices_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.slices_table.verticalHeader().setVisible(False)
        hdr = self.slices_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.slices_table.cellClicked.connect(self._on_table_clicked)
        self.slices_table.itemChanged.connect(self._on_item_changed)
        sl.addWidget(self.slices_table)

        self.note_target_lbl = QLabel("Comment for active slice:")
        self.note_target_lbl.setStyleSheet("font-size: 11px; font-weight: 600;")
        sl.addWidget(self.note_target_lbl)

        self.slice_note_edit = QPlainTextEdit()
        self.slice_note_edit.setPlaceholderText(
            "Enter findings or comments for the active slice (auto-included in PDF & DOCX)..."
        )
        self.slice_note_edit.setFixedHeight(64)
        self.slice_note_edit.textChanged.connect(self._on_note_text_changed)
        sl.addWidget(self.slice_note_edit)
        layout.addWidget(slice_box)

        # 3. Clinical Report Metadata & Sections
        meta_box = QGroupBox("Report Details && Sections")
        ml = QVBoxLayout(meta_box)
        ml.setSpacing(4)

        self.inst_input = QLineEdit("NeuroView Clinical Imaging Center")
        self.inst_input.setPlaceholderText("Institution / Hospital Name")
        ml.addWidget(self.inst_input)

        self.title_input = QLineEdit("DIAGNOSTIC IMAGING REPORT")
        self.title_input.setPlaceholderText("Report Title")
        ml.addWidget(self.title_input)

        self.rad_input = QLineEdit("Dr. Attending Radiologist, MD")
        self.rad_input.setPlaceholderText("Reporting Radiologist")
        ml.addWidget(self.rad_input)

        self.ref_input = QLineEdit("Referring Clinician")
        self.ref_input.setPlaceholderText("Referring Physician")
        ml.addWidget(self.ref_input)

        self.indication_edit = QPlainTextEdit("Routine neurological MRI evaluation.")
        self.indication_edit.setPlaceholderText("Clinical Indication / History...")
        self.indication_edit.setFixedHeight(44)
        ml.addWidget(self.indication_edit)

        self.impression_edit = QPlainTextEdit(
            "See annotated key findings and calibrated quantitative measurements above."
        )
        self.impression_edit.setPlaceholderText("Impression / Conclusion...")
        self.impression_edit.setFixedHeight(54)
        ml.addWidget(self.impression_edit)

        sec_row1 = QHBoxLayout()
        self.inc_tech_cb = QCheckBox("Technique")
        self.inc_tech_cb.setChecked(True)
        self.inc_meas_cb = QCheckBox("Measurements")
        self.inc_meas_cb.setChecked(True)
        sec_row1.addWidget(self.inc_tech_cb)
        sec_row1.addWidget(self.inc_meas_cb)
        ml.addLayout(sec_row1)

        sec_row2 = QHBoxLayout()
        self.inc_ml_cb = QCheckBox("ML Summary")
        self.inc_ml_cb.setChecked(True)
        self.inc_sig_cb = QCheckBox("Signature")
        self.inc_sig_cb.setChecked(True)
        sec_row2.addWidget(self.inc_ml_cb)
        sec_row2.addWidget(self.inc_sig_cb)
        ml.addLayout(sec_row2)
        layout.addWidget(meta_box)

        # 4. Pinned Export Footer (always visible without scrolling)
        footer = QWidget(self)
        footer.setObjectName("SideBarContent")
        fl = QVBoxLayout(footer)
        fl.setContentsMargins(6, 4, 6, 8)
        fl.setSpacing(4)

        exp_row = QHBoxLayout()
        exp_row.setSpacing(6)
        self.pdf_btn = QPushButton("Export PDF")
        self.pdf_btn.setObjectName("PrimaryButton")
        self.pdf_btn.setIcon(get_icon("report", "#FFFFFF", 14))
        self.pdf_btn.clicked.connect(self.export_pdf_requested.emit)

        self.docx_btn = QPushButton("Export DOCX")
        self.docx_btn.setIcon(get_icon("file", "#4FC1FF", 14))
        self.docx_btn.clicked.connect(self.export_docx_requested.emit)
        exp_row.addWidget(self.pdf_btn)
        exp_row.addWidget(self.docx_btn)
        fl.addLayout(exp_row)

        self.status_lbl = QLabel("Ready — annotated & noted slices auto-queued.")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("color: #888888; font-size: 10px; padding: 1px 2px;")
        fl.addWidget(self.status_lbl)
        outer.addWidget(footer)

    def build_config(self) -> ReportConfig:
        return ReportConfig(
            page_size=self.page_size_combo.currentText(),  # type: ignore[arg-type]
            grid_layout=self.grid_layout_combo.currentData() or "2-up",
            institution_name=self.inst_input.text().strip() or "NeuroView Clinical Imaging Center",
            report_title=self.title_input.text().strip() or "DIAGNOSTIC IMAGING REPORT",
            radiologist_name=self.rad_input.text().strip() or "Attending Radiologist",
            referring_physician=self.ref_input.text().strip() or "Referring Clinician",
            clinical_indication=self.indication_edit.toPlainText().strip(),
            impression=self.impression_edit.toPlainText().strip(),
            include_technique=self.inc_tech_cb.isChecked(),
            include_measurements_table=self.inc_meas_cb.isChecked(),
            include_ml_summary=self.inc_ml_cb.isChecked(),
            include_signature=self.inc_sig_cb.isChecked(),
        )

    def set_active_slice(self, series_uid: str | None, series_label: str, slice_index: int) -> None:
        self._updating_ui = True
        try:
            if series_uid is None:
                self._active_slice_key = None
                self.note_target_lbl.setText("Comment for active slice: (no series loaded)")
                self.slice_note_edit.setPlainText("")
                self.slice_note_edit.setEnabled(False)
            else:
                self._active_slice_key = (series_uid, slice_index)
                self.note_target_lbl.setText(f"Comment — {series_label} · Im {slice_index + 1}:")
                self.slice_note_edit.setEnabled(True)
                self.slice_note_edit.setPlainText(self.note_store.get_comment(series_uid, slice_index))
        finally:
            self._updating_ui = False

    def refresh_candidates(self, candidates: list[ReportSliceCandidate]) -> None:
        self._candidates = candidates
        self._updating_ui = True
        try:
            self.slices_table.setRowCount(len(candidates))
            inc_count = 0
            for row, c in enumerate(candidates):
                if c.included:
                    inc_count += 1
                chk = QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked if c.included else Qt.CheckState.Unchecked)
                chk.setData(Qt.ItemDataRole.UserRole, (c.series_uid, c.slice_index))

                sl_item = QTableWidgetItem(f"Se {c.series_number} · Im {c.slice_index + 1}")
                badges: list[str] = []
                if c.annotation_count:
                    badges.append(f"{c.annotation_count} Ann")
                if c.ml_finding_count:
                    badges.append(f"{c.ml_finding_count} ML")
                if c.comment.strip():
                    badges.append("Note")
                info_txt = " · ".join(badges) if badges else "Bookmarked"
                info_item = QTableWidgetItem(info_txt)

                self.slices_table.setItem(row, 0, chk)
                self.slices_table.setItem(row, 1, sl_item)
                self.slices_table.setItem(row, 2, info_item)
            self.selected_count_lbl.setText(f"{inc_count} of {len(candidates)} slice(s) included")
        finally:
            self._updating_ui = False

    def _on_table_clicked(self, row: int, _col: int) -> None:
        cell = self.slices_table.item(row, 0)
        if cell is None:
            return
        key = cell.data(Qt.ItemDataRole.UserRole)
        if isinstance(key, tuple) and len(key) == 2:
            self.jump_to_slice_requested.emit(key[0], key[1])

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_ui or item.column() != 0:
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(key, tuple) and len(key) == 2:
            self.slice_inclusion_changed.emit(key[0], key[1], item.checkState() == Qt.CheckState.Checked)

    def _on_note_text_changed(self) -> None:
        if self._updating_ui or self._active_slice_key is None:
            return
        s_uid, s_idx = self._active_slice_key
        self.slice_note_changed.emit(s_uid, s_idx, self.slice_note_edit.toPlainText())
