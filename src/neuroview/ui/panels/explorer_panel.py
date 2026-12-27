"""Study & Series Explorer panel with live thumbnails, Movie Tool, W/L Presets, and Localizer."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSlider,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuroview.core.models import PatientRecord, SeriesData, StudyRecord
from neuroview.core.windowing import WL_PRESETS, apply_window_level, compute_auto_window
from neuroview.ui.icons import get_icon


def _make_series_thumbnail(series: SeriesData, size: int = 38) -> QIcon:
    sl = series.middle_slice
    if sl is None:
        return get_icon("file", "#888888", size)
    ww, wl = compute_auto_window(sl.pixel_array, sl.window_width, sl.window_center, prefer_dicom=True)
    gray = apply_window_level(sl.pixel_array, ww, wl)
    h, w = gray.shape
    qimg = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    pm = QPixmap.fromImage(qimg).scaled(
        size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )
    return QIcon(pm)


class ExplorerPanel(QWidget):
    """VS Code Explorer combining Patient/Study/Series browser with clinical Movie/Presets/Localizer controls."""

    series_selected = Signal(object)  # emits SeriesData
    series_open_in_next = Signal(object)  # double-click / secondary open
    preset_selected = Signal(str)
    localizer_mode_changed = Signal(str)  # "off", "current", "all"
    cine_toggled = Signal(bool)
    cine_fps_changed = Signal(int)
    open_folder_requested = Signal()
    load_demo_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 8)
        layout.setSpacing(6)

        title = QLabel("EXPLORER — STUDIES & SERIES")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        # Quick Open / Demo buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        open_btn = QPushButton("Open DICOM")
        open_btn.setObjectName("PrimaryButton")
        open_btn.setIcon(get_icon("folder", "#FFFFFF", 14))
        open_btn.clicked.connect(self.open_folder_requested.emit)
        demo_btn = QPushButton("Philips Demo")
        demo_btn.setIcon(get_icon("sparkle_demo", "#FFD600", 14))
        demo_btn.setToolTip("Generate & load a synthetic Philips Ingenia 3T multi-series MRI study")
        demo_btn.clicked.connect(self.load_demo_requested.emit)
        btn_row.addWidget(open_btn)
        btn_row.addWidget(demo_btn)
        layout.addLayout(btn_row)

        # Movie / Cine Tool card (inspired by reference viewer)
        movie_box = QGroupBox("Movie / Cine Tool")
        mv_layout = QVBoxLayout(movie_box)
        mv_layout.setContentsMargins(6, 4, 6, 4)
        mv_layout.setSpacing(4)
        mv_row = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.setCheckable(True)
        self.play_btn.setFixedWidth(64)
        self.play_btn.setIcon(get_icon("play", "#D4D4D4", 12))
        self.play_btn.toggled.connect(self._on_play_toggled)
        self.fps_slider = QSlider(Qt.Orientation.Horizontal)
        self.fps_slider.setRange(1, 30)
        self.fps_slider.setValue(10)
        self.fps_lbl = QLabel("10 fps")
        self.fps_lbl.setFixedWidth(40)
        self.fps_slider.valueChanged.connect(self._on_fps_changed)
        mv_row.addWidget(self.play_btn)
        mv_row.addWidget(self.fps_slider)
        mv_row.addWidget(self.fps_lbl)
        mv_layout.addLayout(mv_row)
        layout.addWidget(movie_box)

        # W/L Presets & Localizer (matching reference viewer controls)
        ctrl_box = QGroupBox("Presets && Localizer")
        ctrl_layout = QVBoxLayout(ctrl_box)
        ctrl_layout.setContentsMargins(6, 4, 6, 4)
        ctrl_layout.setSpacing(6)

        self.preset_combo = QComboBox()
        for preset in WL_PRESETS:
            self.preset_combo.addItem(preset.name)
        self.preset_combo.currentTextChanged.connect(self.preset_selected.emit)
        ctrl_layout.addWidget(self.preset_combo)

        loc_row = QHBoxLayout()
        loc_lbl = QLabel("Localizer:")
        loc_lbl.setStyleSheet("color: #9CDCFE; font-size: 11px;")
        loc_row.addWidget(loc_lbl)
        self._loc_group = QButtonGroup(self)
        for text, mode in (("Off", "off"), ("Current", "current"), ("All", "all")):
            rb = QRadioButton(text)
            rb.setProperty("mode", mode)
            if mode == "current":
                rb.setChecked(True)
            rb.toggled.connect(lambda checked, m=mode: checked and self.localizer_mode_changed.emit(m))
            self._loc_group.addButton(rb)
            loc_row.addWidget(rb)
        ctrl_layout.addLayout(loc_row)
        layout.addWidget(ctrl_box)

        # Study Summary Card
        self.study_info = QLabel("No study loaded")
        self.study_info.setWordWrap(True)
        self.study_info.setStyleSheet(
            "background-color: #1E1E1E; border: 1px solid #333333; border-radius: 4px; "
            "padding: 6px 8px; color: #9CDCFE; font-size: 11px;"
        )
        layout.addWidget(self.study_info)

        # Search filter for series
        self.filter_input = QLineEdit()
        self.filter_input.setPlaceholderText("Filter series (e.g. STIR, T1, FLAIR)...")
        self.filter_input.textChanged.connect(self._filter_tree)
        layout.addWidget(self.filter_input)

        # Patient -> Study -> Series Tree with Thumbnails
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QSize(36, 36))
        self.tree.setIndentation(14)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.tree, 1)

    def _on_play_toggled(self, checked: bool) -> None:
        self.play_btn.setText("Pause" if checked else "Play")
        self.play_btn.setIcon(get_icon("pause" if checked else "play", "#FFFFFF" if checked else "#D4D4D4", 12))
        self.cine_toggled.emit(checked)

    def _on_fps_changed(self, value: int) -> None:
        self.fps_lbl.setText(f"{value} fps")
        self.cine_fps_changed.emit(value)

    def set_cine_playing(self, playing: bool) -> None:
        self.play_btn.blockSignals(True)
        self.play_btn.setChecked(playing)
        self.play_btn.setText("Pause" if playing else "Play")
        self.play_btn.setIcon(get_icon("pause" if playing else "play", "#FFFFFF" if playing else "#D4D4D4", 12))
        self.play_btn.blockSignals(False)

    def populate(self, patients: list[PatientRecord]) -> None:
        self.tree.clear()
        first_study: StudyRecord | None = None

        for pat in patients:
            pat_item = QTreeWidgetItem(self.tree)
            pat_item.setText(0, f"{pat.patient_name} ({pat.patient_id})")
            pat_item.setExpanded(True)
            for study in pat.studies:
                if first_study is None:
                    first_study = study
                st_item = QTreeWidgetItem(pat_item)
                st_item.setText(0, f"{study.study_description}  [{study.study_date}]")
                st_item.setExpanded(True)
                for ser in study.series_list:
                    ser_item = QTreeWidgetItem(st_item)
                    mf_tag = " [MF]" if ser.is_enhanced_multiframe else ""
                    ser_item.setText(
                        0, f"Se {ser.series_number}: {ser.display_title} ({ser.num_slices}){mf_tag}"
                    )
                    ser_item.setIcon(0, _make_series_thumbnail(ser))
                    ser_item.setData(0, Qt.ItemDataRole.UserRole, ser)
                    ser_item.setToolTip(
                        0,
                        f"{ser.display_title}\nModality: {ser.modality}\nSlices: {ser.num_slices}",
                    )

        if first_study is not None:
            self.study_info.setText(
                f"<b>Patient:</b> {first_study.patient_name}<br>"
                f"<b>Date:</b> {first_study.study_date or 'N/A'}  |  <b>Images:</b> {first_study.total_images}<br>"
                f"<b>Study:</b> {first_study.study_description}<br>"
                f"<b>Scanner:</b> {first_study.manufacturer_model or 'DICOM'}"
            )
        else:
            self.study_info.setText("No study loaded")

    def _filter_tree(self, query: str) -> None:
        q = query.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            pat_item = self.tree.topLevelItem(i)
            for j in range(pat_item.childCount()):
                st_item = pat_item.child(j)
                for k in range(st_item.childCount()):
                    ser_item = st_item.child(k)
                    match = (not q) or (q in ser_item.text(0).lower())
                    ser_item.setHidden(not match)

    def _on_item_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        ser = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(ser, SeriesData):
            self.series_selected.emit(ser)

    def _on_item_double_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        ser = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(ser, SeriesData):
            self.series_open_in_next.emit(ser)
