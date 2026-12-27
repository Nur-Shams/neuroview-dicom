"""ML Image Processing & Detection Studio sidebar panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuroview.ml.base import DetectionFinding, DetectionOutput, MLPipelineRegistry, ProcessorParamSpec
from neuroview.ml.detectors import ONNXDetectorAdapter
from neuroview.ui.icons import get_icon


class MLStudioPanel(QWidget):
    """Modular ML preprocessing (with per-tool parameters), segmentation, and detection panel."""

    processors_changed = Signal(list, dict)  # (list[str] enabled IDs, dict[str, dict[str, float]] params)
    run_detector_slice = Signal(str, float)  # (detector_id, sensitivity)
    run_detector_volume = Signal(str, float)  # (detector_id, sensitivity)
    clear_detections_requested = Signal()
    overlay_opacity_changed = Signal(float)
    overlay_visibility_changed = Signal(bool)
    jump_to_finding = Signal(int)  # slice_index
    export_report_requested = Signal()

    def __init__(self, registry: MLPipelineRegistry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.registry = registry
        self._proc_checks: dict[str, QCheckBox] = {}
        self._proc_param_boxes: dict[str, QWidget] = {}
        self._proc_param_values: dict[str, dict[str, float]] = {}
        self._proc_param_sliders: dict[tuple[str, str], tuple[QSlider, QLabel, ProcessorParamSpec]] = {}
        self._last_output: DetectionOutput | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        title = QLabel("ML PROCESSING & DETECTION")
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

        # 1. Real-Time Preprocessing Pipeline with Per-Tool Expandable Parameters
        proc_box = QGroupBox("Image Preprocessing Pipeline")
        pl = QVBoxLayout(proc_box)
        pl.setContentsMargins(6, 8, 6, 6)
        pl.setSpacing(5)
        for proc in self.registry.processors:
            cb = QCheckBox(proc.name.replace("&", "&&"))
            cb.setToolTip(proc.description)
            self._proc_checks[proc.id] = cb
            self._proc_param_values[proc.id] = {}
            pl.addWidget(cb)

            # Indented parameter container shown directly beneath the tool when enabled
            param_box = QFrame()
            param_box.setObjectName("ParamSubPanel")
            param_box.setVisible(False)
            param_l = QVBoxLayout(param_box)
            param_l.setContentsMargins(12, 4, 4, 6)
            param_l.setSpacing(4)

            for spec in proc.param_specs:
                self._proc_param_values[proc.id][spec.key] = spec.default
                row = QHBoxLayout()
                row.setSpacing(5)
                lbl = QLabel(f"{spec.label}:")
                lbl.setStyleSheet("font-size: 11px;")
                lbl.setMinimumWidth(84)

                steps = max(1, int(round((spec.max_val - spec.min_val) / max(spec.step, 1e-6))))
                init_pos = int(round((spec.default - spec.min_val) / max(spec.step, 1e-6)))
                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setRange(0, steps)
                slider.setValue(max(0, min(steps, init_pos)))

                val_lbl = QLabel(self._format_param(spec.default, spec))
                val_lbl.setFixedWidth(44)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                val_lbl.setStyleSheet("font-size: 10px;")

                slider.valueChanged.connect(
                    lambda pos, pid=proc.id, sp=spec, vl=val_lbl: self._on_param_slider_changed(pid, sp, pos, vl)
                )
                row.addWidget(lbl)
                row.addWidget(slider, 1)
                row.addWidget(val_lbl)
                param_l.addLayout(row)
                self._proc_param_sliders[(proc.id, spec.key)] = (slider, val_lbl, spec)

            self._proc_param_boxes[proc.id] = param_box
            pl.addWidget(param_box)

            cb.toggled.connect(lambda checked, pid=proc.id: self._on_processor_toggled(pid, checked))

        layout.addWidget(proc_box)

        # 2. ML Detection / Segmentation Runner
        det_box = QGroupBox("Detection && Segmentation")
        dl = QVBoxLayout(det_box)
        dl.setSpacing(6)

        self.detector_combo = QComboBox()
        for det in self.registry.detectors:
            self.detector_combo.addItem(det.name, det.id)
        self.detector_combo.currentIndexChanged.connect(self._on_detector_changed)
        dl.addWidget(self.detector_combo)

        self.desc_lbl = QLabel("")
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet("color: #9A9A9A; font-size: 10px;")
        dl.addWidget(self.desc_lbl)

        # Optional .onnx model picker (shown when ONNX adapter is selected)
        self.onnx_btn = QPushButton("Load Custom .onnx Model...")
        self.onnx_btn.clicked.connect(self._pick_onnx_model)
        self.onnx_btn.setVisible(False)
        dl.addWidget(self.onnx_btn)

        # Sensitivity slider
        sens_row = QHBoxLayout()
        sens_row.addWidget(QLabel("Sensitivity:"))
        self.sens_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(10, 95)
        self.sens_slider.setValue(55)
        self.sens_lbl = QLabel("0.55")
        self.sens_lbl.setFixedWidth(32)
        self.sens_slider.valueChanged.connect(lambda v: self.sens_lbl.setText(f"{v / 100.0:.2f}"))
        sens_row.addWidget(self.sens_slider, 1)
        sens_row.addWidget(self.sens_lbl)
        dl.addLayout(sens_row)

        # Run buttons
        run_row = QHBoxLayout()
        run_sl_btn = QPushButton("Run Slice")
        run_sl_btn.setObjectName("PrimaryButton")
        run_sl_btn.setIcon(get_icon("ml", "#FFFFFF", 14))
        run_sl_btn.clicked.connect(self._on_run_slice)
        run_vol_btn = QPushButton("Run Full 3D")
        run_vol_btn.clicked.connect(self._on_run_volume)
        run_row.addWidget(run_sl_btn)
        run_row.addWidget(run_vol_btn)
        dl.addLayout(run_row)

        # Overlay controls
        ov_row = QHBoxLayout()
        self.show_ov_cb = QCheckBox("Overlay")
        self.show_ov_cb.setChecked(True)
        self.show_ov_cb.toggled.connect(self.overlay_visibility_changed.emit)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(10, 95)
        self.opacity_slider.setValue(45)
        self.opacity_slider.valueChanged.connect(lambda v: self.overlay_opacity_changed.emit(v / 100.0))
        clr_btn = QPushButton("Clear")
        clr_btn.setFixedWidth(50)
        clr_btn.clicked.connect(self.clear_detections_requested.emit)
        ov_row.addWidget(self.show_ov_cb)
        ov_row.addWidget(self.opacity_slider, 1)
        ov_row.addWidget(clr_btn)
        dl.addLayout(ov_row)
        layout.addWidget(det_box)

        # 3. Findings Table
        self.status_lbl = QLabel("Ready — select a detector and click Run")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("color: #9CDCFE; font-size: 11px; padding: 2px 4px;")
        layout.addWidget(self.status_lbl)

        self.table = QTableWidget(0, 4)
        self.table.setMinimumHeight(140)
        self.table.setHorizontalHeaderLabels(["Finding", "Sl", "Conf", "Area"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellClicked.connect(self._on_finding_clicked)
        layout.addWidget(self.table, 1)

        exp_btn = QPushButton("Export ML Report (JSON)")
        exp_btn.clicked.connect(self.export_report_requested.emit)
        layout.addWidget(exp_btn)

        self._on_detector_changed(0)

    @staticmethod
    def _format_param(value: float, spec: ProcessorParamSpec) -> str:
        if spec.decimals == 0:
            return f"{int(round(value))}{spec.suffix}"
        return f"{value:.{spec.decimals}f}{spec.suffix}"

    def _on_processor_toggled(self, proc_id: str, checked: bool) -> None:
        box = self._proc_param_boxes.get(proc_id)
        if box is not None and self.registry.get_processor(proc_id) is not None:
            proc = self.registry.get_processor(proc_id)
            box.setVisible(checked and bool(proc and proc.param_specs))
        self._emit_processors()

    def _on_param_slider_changed(
        self, proc_id: str, spec: ProcessorParamSpec, pos: int, val_lbl: QLabel
    ) -> None:
        val = min(spec.max_val, max(spec.min_val, spec.min_val + pos * spec.step))
        self._proc_param_values.setdefault(proc_id, {})[spec.key] = val
        val_lbl.setText(self._format_param(val, spec))
        if self._proc_checks[proc_id].isChecked():
            self._emit_processors()

    def get_processor_params(self) -> dict[str, dict[str, float]]:
        return {pid: dict(vals) for pid, vals in self._proc_param_values.items()}

    def set_processor_param(self, proc_id: str, key: str, value: float) -> None:
        entry = self._proc_param_sliders.get((proc_id, key))
        if entry is None:
            return
        slider, _, spec = entry
        pos = int(round((value - spec.min_val) / max(spec.step, 1e-6)))
        slider.setValue(max(slider.minimum(), min(slider.maximum(), pos)))

    def _emit_processors(self) -> None:
        enabled = [pid for pid, cb in self._proc_checks.items() if cb.isChecked()]
        self.processors_changed.emit(enabled, self.get_processor_params())

    def _on_detector_changed(self, idx: int) -> None:
        det_id = self.detector_combo.itemData(idx)
        det = self.registry.get_detector(det_id) if det_id else None
        self.desc_lbl.setText(det.description if det else "")
        self.onnx_btn.setVisible(isinstance(det, ONNXDetectorAdapter))

    def _pick_onnx_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select ONNX Model", "", "ONNX Models (*.onnx);;All Files (*)")
        if not path:
            return
        det = self.registry.get_detector("onnx_custom")
        if isinstance(det, ONNXDetectorAdapter):
            det.set_model_path(path)
            self.status_lbl.setText(f"Loaded ONNX path: {path}")

    def _on_run_slice(self) -> None:
        det_id = self.detector_combo.currentData()
        if det_id:
            self.run_detector_slice.emit(det_id, self.sens_slider.value() / 100.0)

    def _on_run_volume(self) -> None:
        det_id = self.detector_combo.currentData()
        if det_id:
            self.run_detector_volume.emit(det_id, self.sens_slider.value() / 100.0)

    def set_detection_output(self, output: DetectionOutput | None) -> None:
        self._last_output = output
        self.table.setRowCount(0)
        if output is None:
            self.status_lbl.setText("Detections cleared.")
            return

        n = len(output.findings)
        note = f" — {output.notes}" if output.notes and n == 0 else ""
        self.status_lbl.setText(f"{output.detector_name}: {n} finding(s) in {output.runtime_ms:.1f} ms{note}")
        self.table.setRowCount(n)
        for r, f in enumerate(output.findings):
            lbl_item = QTableWidgetItem(f.label)
            lbl_item.setData(Qt.ItemDataRole.UserRole, f)
            sl_item = QTableWidgetItem(str(f.slice_index + 1))
            cf_item = QTableWidgetItem(f"{f.confidence * 100:.0f}%")
            ar_item = QTableWidgetItem(f"{f.area_mm2:.0f} mm²")
            self.table.setItem(r, 0, lbl_item)
            self.table.setItem(r, 1, sl_item)
            self.table.setItem(r, 2, cf_item)
            self.table.setItem(r, 3, ar_item)

    def _on_finding_clicked(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item is not None:
            f: DetectionFinding = item.data(Qt.ItemDataRole.UserRole)
            if f is not None:
                self.jump_to_finding.emit(f.slice_index)
