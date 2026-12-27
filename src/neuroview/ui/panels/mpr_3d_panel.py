"""2D Layouts, MPR Slab, Colormap, and 3D Volume Renderer Controls panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neuroview.core.volume import VolumeRaycaster3D
from neuroview.core.windowing import COLORMAPS
from neuroview.ui.icons import get_icon


class MPR3DPanel(QWidget):
    """Controls for hanging protocols (1x1, 1x2, 2x2, MPR+3D), slab projections, colormaps, and 3D render params."""

    layout_changed = Signal(str)  # "1x1", "1x2", "2x2", "mpr3d"
    colormap_2d_changed = Signal(str)
    slab_changed = Signal(int, str)  # (thickness_slices, mode)
    render_3d_changed = Signal(str, float, str)  # (mode, threshold, colormap)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 8)
        layout.setSpacing(8)

        title = QLabel("LAYOUTS, MPR & 3D VOLUME")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        # Hanging Protocol / Layout Grid
        lay_box = QGroupBox("Viewport Layout")
        g = QGridLayout(lay_box)
        g.setSpacing(6)
        self._layout_btns: dict[str, QPushButton] = {}
        specs = [
            ("1x1", "1×1 Single", "layout_1x1", 0, 0),
            ("1x2", "1×2 Dual", "layout_1x2", 0, 1),
            ("2x2", "2×2 Quad", "layout_2x2", 1, 0),
            ("mpr3d", "MPR + 3D", "mpr_3d", 1, 1),
        ]
        for key, label, icon_name, r, c in specs:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setIcon(get_icon(icon_name, "#D4D4D4", 16))
            btn.clicked.connect(lambda _=False, k=key: self._select_layout(k))
            self._layout_btns[key] = btn
            g.addWidget(btn, r, c)
        self._layout_btns["1x1"].setChecked(True)
        layout.addWidget(lay_box)

        # 2D / MPR Colormap & Thick Slab
        mpr_box = QGroupBox("2D / MPR Display && Slab")
        mpr_l = QVBoxLayout(mpr_box)
        mpr_l.setSpacing(6)

        cm_row = QHBoxLayout()
        cm_row.addWidget(QLabel("2D LUT:"))
        self.cm_2d = QComboBox()
        self.cm_2d.addItems(list(COLORMAPS))
        self.cm_2d.currentTextChanged.connect(self.colormap_2d_changed.emit)
        cm_row.addWidget(self.cm_2d, 1)
        mpr_l.addLayout(cm_row)

        slab_row = QHBoxLayout()
        slab_row.addWidget(QLabel("Slab:"))
        self.slab_spin = QSpinBox()
        self.slab_spin.setRange(1, 25)
        self.slab_spin.setValue(1)
        self.slab_spin.setSuffix(" sl")
        self.slab_mode = QComboBox()
        self.slab_mode.addItems(["MIP", "AvgIP", "MinIP"])
        self.slab_spin.valueChanged.connect(self._emit_slab)
        self.slab_mode.currentTextChanged.connect(self._emit_slab)
        slab_row.addWidget(self.slab_spin)
        slab_row.addWidget(self.slab_mode, 1)
        mpr_l.addLayout(slab_row)
        layout.addWidget(mpr_box)

        # 3D Volume Renderer Settings
        vol_box = QGroupBox("3D Volume Raycaster")
        vl = QVBoxLayout(vol_box)
        vl.setSpacing(6)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.mode_3d = QComboBox()
        self.mode_3d.addItems(list(VolumeRaycaster3D.RENDER_MODES))
        self.mode_3d.currentTextChanged.connect(self._emit_3d)
        mode_row.addWidget(self.mode_3d, 1)
        vl.addLayout(mode_row)

        cm3_row = QHBoxLayout()
        cm3_row.addWidget(QLabel("3D LUT:"))
        self.cm_3d = QComboBox()
        self.cm_3d.addItems(list(COLORMAPS))
        self.cm_3d.setCurrentText("Bone")
        self.cm_3d.currentTextChanged.connect(self._emit_3d)
        cm3_row.addWidget(self.cm_3d, 1)
        vl.addLayout(cm3_row)

        th_row = QHBoxLayout()
        th_row.addWidget(QLabel("Surface Thresh:"))
        self.thresh_slider = QSlider(Qt.Orientation.Horizontal)
        self.thresh_slider.setRange(5, 90)
        self.thresh_slider.setValue(28)
        self.thresh_lbl = QLabel("0.28")
        self.thresh_lbl.setFixedWidth(32)
        self.thresh_slider.valueChanged.connect(self._on_thresh_changed)
        th_row.addWidget(self.thresh_slider, 1)
        th_row.addWidget(self.thresh_lbl)
        vl.addLayout(th_row)
        layout.addWidget(vol_box)

        hint = QLabel(
            "Tip: In MPR + 3D mode, drag crosshairs in any plane to reslice in real time, "
            "right-drag to adjust W/L, and drag the 3D pane to rotate 360°."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888888; font-size: 11px; padding: 4px;")
        layout.addWidget(hint)
        layout.addStretch()

    def _select_layout(self, key: str) -> None:
        self.set_active_layout(key)
        self.layout_changed.emit(key)

    def set_active_layout(self, key: str) -> None:
        for k, btn in self._layout_btns.items():
            btn.setChecked(k == key)

    def _emit_slab(self) -> None:
        self.slab_changed.emit(self.slab_spin.value(), self.slab_mode.currentText())

    def _on_thresh_changed(self, value: int) -> None:
        self.thresh_lbl.setText(f"{value / 100.0:.2f}")
        self._emit_3d()

    def _emit_3d(self) -> None:
        self.render_3d_changed.emit(
            self.mode_3d.currentText(),
            self.thresh_slider.value() / 100.0,
            self.cm_3d.currentText(),
        )
