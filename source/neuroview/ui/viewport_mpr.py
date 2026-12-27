"""Synchronized 2x2 Orthogonal MPR (Axial / Sagittal / Coronal) + Interactive 3D Volume View."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from neuroview.core.measurements import MeasurementStore
from neuroview.core.models import SeriesData
from neuroview.core.volume import Volume3D, VolumeRaycaster3D, build_volume_from_series
from neuroview.core.windowing import apply_colormap, apply_window_level


class _MPRPlaneWidget(QWidget):
    """Single orthogonal MPR plane (Axial, Coronal, or Sagittal) with synced crosshairs and slice scrollbar."""

    crosshair_moved = Signal(int, int, int)  # (z, y, x)
    window_level_dragged = Signal(float, float)

    _PLANE_META = {
        "axial": ("AXIAL", "#00E5FF", ("A", "P", "R", "L")),
        "sagittal": ("SAGITTAL", "#FFAB40", ("H", "F", "A", "P")),
        "coronal": ("CORONAL", "#69F0AE", ("H", "F", "R", "L")),
    }
    _SCROLLBAR_W = 4.0
    _SCROLLBAR_RIGHT_PAD = 4.0
    _SCROLLBAR_HIT_W = 14.0

    def __init__(self, plane: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plane = plane
        self.setMinimumSize(180, 180)
        self.setMouseTracking(True)

        self.volume: Volume3D | None = None
        self.pos_zyx: list[int] = [0, 0, 0]
        self.window: float = 2000.0
        self.level: float = 1000.0
        self.colormap: str = "Grayscale"
        self.invert: bool = False
        self.slab_thickness: int = 1
        self.slab_mode: str = "MIP"
        self.show_crosshairs: bool = True
        self.show_slice_markers: bool = True
        self._annotated_slices: dict[int, list[str]] = {}

        self._qimg: QImage | None = None
        self._img_rect: QRectF = QRectF()
        self._drag_mode: str | None = None
        self._last_pt: QPointF = QPointF()

    def set_annotated_slices(self, annotated: dict[int, list[str]], show_markers: bool = True) -> None:
        self._annotated_slices = annotated
        self.show_slice_markers = show_markers
        self.update()

    def set_state(
        self,
        volume: Volume3D | None,
        pos_zyx: tuple[int, int, int],
        window: float,
        level: float,
        colormap: str,
        invert: bool,
        slab_thickness: int,
        slab_mode: str,
    ) -> None:
        self.volume = volume
        self.pos_zyx = list(pos_zyx)
        self.window = max(window, 1.0)
        self.level = level
        self.colormap = colormap
        self.invert = invert
        self.slab_thickness = slab_thickness
        self.slab_mode = slab_mode
        self._rebuild_image()
        self.update()

    def _plane_slice_index_and_total(self) -> tuple[int, int]:
        if self.volume is None:
            return (0, 0)
        nz, ny, nx = self.volume.shape
        if self.plane == "axial":
            return (self.pos_zyx[0], nz)
        if self.plane == "coronal":
            return (self.pos_zyx[1], ny)
        return (self.pos_zyx[2], nx)

    def _rebuild_image(self) -> None:
        if self.volume is None:
            self._qimg = None
            return
        idx_map = {"axial": self.pos_zyx[0], "coronal": self.pos_zyx[1], "sagittal": self.pos_zyx[2]}
        arr, _ = self.volume.extract_mpr_slice(
            self.plane,
            idx_map[self.plane],
            slab_thickness=self.slab_thickness,
            slab_mode=self.slab_mode,
        )
        gray = apply_window_level(arr, self.window, self.level, invert=self.invert)
        if self.colormap == "Grayscale":
            h, w = gray.shape
            self._qimg = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            rgb = apply_colormap(gray, self.colormap)
            h, w, _ = rgb.shape
            self._qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    def _compute_image_rect(self) -> QRectF:
        if self.volume is None or self._qimg is None:
            return QRectF()
        nz, ny, nx = self.volume.shape
        dz, dy, dx = self.volume.spacing_mm
        if self.plane == "axial":
            phys_w, phys_h = nx * dx, ny * dy
        elif self.plane == "coronal":
            phys_w, phys_h = nx * dx, nz * dz
        else:
            phys_w, phys_h = ny * dy, nz * dz

        avail_w = max(self.width() - 34.0, 20.0)
        avail_h = max(self.height() - 18.0, 20.0)
        scale = min(avail_w / max(phys_w, 1e-3), avail_h / max(phys_h, 1e-3))
        rw, rh = phys_w * scale, phys_h * scale
        return QRectF((self.width() - 14.0 - rw) * 0.5, (self.height() - rh) * 0.5, rw, rh)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor("#000000"))

        title, accent, edges = self._PLANE_META[self.plane]
        if self.volume is None or self._qimg is None:
            painter.setPen(QColor("#666666"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, f"{title}\n(Load a multi-slice series)")
            painter.setPen(QPen(QColor("#333333"), 1))
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
            return

        self._img_rect = self._compute_image_rect()
        painter.drawImage(self._img_rect, self._qimg)

        nz, ny, nx = self.volume.shape
        z, y, x = self.pos_zyx

        if self.show_crosshairs:
            if self.plane == "axial":
                cx = self._img_rect.left() + (x / max(nx - 1, 1)) * self._img_rect.width()
                cy = self._img_rect.top() + (y / max(ny - 1, 1)) * self._img_rect.height()
                v_col, h_col = QColor("#FFAB40"), QColor("#69F0AE")
            elif self.plane == "coronal":
                cx = self._img_rect.left() + (x / max(nx - 1, 1)) * self._img_rect.width()
                cy = self._img_rect.top() + ((nz - 1 - z) / max(nz - 1, 1)) * self._img_rect.height()
                v_col, h_col = QColor("#FFAB40"), QColor("#00E5FF")
            else:
                cx = self._img_rect.left() + (y / max(ny - 1, 1)) * self._img_rect.width()
                cy = self._img_rect.top() + ((nz - 1 - z) / max(nz - 1, 1)) * self._img_rect.height()
                v_col, h_col = QColor("#69F0AE"), QColor("#00E5FF")

            painter.setPen(QPen(v_col, 1.1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(cx, self._img_rect.top()), QPointF(cx, self._img_rect.bottom()))
            painter.setPen(QPen(h_col, 1.1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(self._img_rect.left(), cy), QPointF(self._img_rect.right(), cy))

        cur_idx, tot_i = self._plane_slice_index_and_total()
        slab_txt = f"  [{self.slab_mode} {self.slab_thickness}sl]" if self.slab_thickness > 1 else ""
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        painter.setPen(QColor(accent))
        painter.drawText(10, 18, f"{title}  {cur_idx + 1}/{tot_i}{slab_txt}")

        # Edge orientation markers
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.setPen(QColor("#8BE9FD"))
        painter.drawText(self.width() // 2 - 4, 16, edges[0])
        painter.drawText(self.width() // 2 - 4, self.height() - 6, edges[1])
        painter.drawText(6, self.height() // 2 + 4, edges[2])
        painter.drawText(self.width() - 18, self.height() // 2 + 4, edges[3])

        self._paint_scrollbar(painter, cur_idx, tot_i, QColor(accent))

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(accent), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _paint_scrollbar(self, painter: QPainter, cur_idx: int, total: int, accent: QColor) -> None:
        if total <= 1:
            return
        bar_w = self._SCROLLBAR_W
        bar_x = self.width() - bar_w - self._SCROLLBAR_RIGHT_PAD
        bar_top = 28.0
        bar_h = max(self.height() - 56.0, 20.0)

        painter.fillRect(QRectF(bar_x, bar_top, bar_w, bar_h), QColor(255, 255, 255, 28))

        frac = cur_idx / max(total - 1, 1)
        thumb_h = max(16.0, bar_h / total)
        thumb_y = bar_top + frac * (bar_h - thumb_h)
        painter.fillRect(QRectF(bar_x, thumb_y, bar_w, thumb_h), accent)

        # Annotated slice markers on Axial MPR plane
        if self.plane == "axial" and self.show_slice_markers and self._annotated_slices:
            for sl_idx, colors in self._annotated_slices.items():
                if not (0 <= sl_idx < total):
                    continue
                s_frac = sl_idx / max(total - 1, 1)
                my = bar_top + s_frac * (bar_h - thumb_h) + thumb_h * 0.5
                mh = max(4.0, min(7.0, bar_h / max(total, 1) * 0.5))
                mx = bar_x - 4.0
                mw = bar_w + 4.0
                seg_w = mw / max(len(colors), 1)
                for c_i, hex_col in enumerate(colors):
                    painter.setBrush(QColor(hex_col))
                    painter.setPen(QPen(QColor(0, 0, 0, 180), 0.6))
                    painter.drawRoundedRect(
                        QRectF(mx + c_i * seg_w, my - mh * 0.5, max(seg_w, 2.5), mh), 1.0, 1.0
                    )

    def _scrub_scrollbar(self, y: float) -> None:
        if self.volume is None:
            return
        bar_top = 26.0
        bar_h = max(self.height() - 52.0, 20.0)
        frac = max(0.0, min(1.0, (y - bar_top) / bar_h))
        nz, ny, nx = self.volume.shape
        z, cy, cx = self.pos_zyx
        if self.plane == "axial":
            z = int(round(frac * (nz - 1)))
        elif self.plane == "coronal":
            cy = int(round(frac * (ny - 1)))
        else:
            cx = int(round(frac * (nx - 1)))
        self.crosshair_moved.emit(z, cy, cx)

    def _update_crosshair_from_pos(self, pt: QPointF) -> None:
        if self.volume is None or self._img_rect.width() <= 0 or self._img_rect.height() <= 0:
            return
        nz, ny, nx = self.volume.shape
        fx = max(0.0, min(1.0, (pt.x() - self._img_rect.left()) / self._img_rect.width()))
        fy = max(0.0, min(1.0, (pt.y() - self._img_rect.top()) / self._img_rect.height()))
        z, y, x = self.pos_zyx
        if self.plane == "axial":
            x = int(round(fx * (nx - 1)))
            y = int(round(fy * (ny - 1)))
        elif self.plane == "coronal":
            x = int(round(fx * (nx - 1)))
            z = int(round((1.0 - fy) * (nz - 1)))
        else:
            y = int(round(fx * (ny - 1)))
            z = int(round((1.0 - fy) * (nz - 1)))
        self.crosshair_moved.emit(z, y, x)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pt = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            if self.volume is not None and event.position().x() >= self.width() - self._SCROLLBAR_HIT_W:
                self._drag_mode = "scrollbar"
                self._scrub_scrollbar(event.position().y())
                return
            self._drag_mode = "crosshair"
            self._update_crosshair_from_pos(event.position())
        elif event.button() == Qt.MouseButton.RightButton:
            self._drag_mode = "wl"

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._drag_mode == "scrollbar":
            self._scrub_scrollbar(pos.y())
        elif self._drag_mode == "crosshair":
            self._update_crosshair_from_pos(pos)
        elif self._drag_mode == "wl":
            dx = pos.x() - self._last_pt.x()
            dy = pos.y() - self._last_pt.y()
            self._last_pt = pos
            sens = max(self.window * 0.004, 1.0)
            self.window_level_dragged.emit(max(self.window + dx * sens, 1.0), self.level + dy * sens)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.volume is None:
            return
        step = -1 if event.angleDelta().y() > 0 else 1
        nz, ny, nx = self.volume.shape
        z, y, x = self.pos_zyx
        if self.plane == "axial":
            z = max(0, min(nz - 1, z + step))
        elif self.plane == "coronal":
            y = max(0, min(ny - 1, y + step))
        else:
            x = max(0, min(nx - 1, x + step))
        self.crosshair_moved.emit(z, y, x)


class Volume3DViewport(QWidget):
    """Interactive 360-degree rotatable 3D Volume Viewer (MIP, Shaded Surface, AvgIP, MinIP)."""

    _ZOOMBAR_W = 4.0
    _ZOOMBAR_RIGHT_PAD = 4.0
    _ZOOMBAR_HIT_W = 14.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.raycaster: VolumeRaycaster3D | None = None
        self.azimuth: float = -30.0
        self.elevation: float = 18.0
        self.zoom: float = 1.0
        self.render_mode: str = "MIP"
        self.threshold: float = 0.28
        self.colormap: str = "Bone"

        self._qimg: QImage | None = None
        self._drag_mode: str | None = None
        self._last_pt: QPointF = QPointF()

        self._hq_timer = QTimer(self)
        self._hq_timer.setSingleShot(True)
        self._hq_timer.setInterval(120)
        self._hq_timer.timeout.connect(lambda: self._render_frame(fast=False))

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(6, 4, 18, 4)
        top_bar.setSpacing(3)
        self._title_lbl = QLabel("3D VOLUME")
        self._title_lbl.setStyleSheet("color: #CE93D8; font-weight: 700; font-size: 10px; background: transparent;")
        top_bar.addWidget(self._title_lbl)
        top_bar.addStretch()
        for label, az, el in (("A", 0, 0), ("P", 180, 0), ("L", -90, 0), ("R", 90, 0), ("S", 0, 88), ("ISO", -35, 22)):
            btn = QPushButton(label)
            btn.setFixedSize(26, 20)
            btn.setStyleSheet(
                "QPushButton { background: rgba(40,40,48,190); color: #DDD; border: 1px solid #555; "
                "border-radius: 3px; font-size: 9px; padding: 0px; } "
                "QPushButton:hover { background: #007ACC; color: #FFF; }"
            )
            btn.clicked.connect(lambda _=False, a=az, e=el: self.set_angles(a, e))
            top_bar.addWidget(btn)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addLayout(top_bar)
        root.addStretch()

    def set_volume(self, volume: Volume3D | None) -> None:
        self.raycaster = VolumeRaycaster3D(volume, max_dim=112) if volume is not None else None
        self._render_frame(fast=False)

    def set_render_params(
        self,
        mode: str | None = None,
        threshold: float | None = None,
        colormap: str | None = None,
    ) -> None:
        if mode is not None:
            self.render_mode = mode
        if threshold is not None:
            self.threshold = float(np.clip(threshold, 0.05, 0.95))
        if colormap is not None:
            self.colormap = colormap
        self._render_frame(fast=False)

    def set_angles(self, azimuth: float, elevation: float) -> None:
        self.azimuth = float(azimuth)
        self.elevation = float(np.clip(elevation, -89.0, 89.0))
        self._render_frame(fast=False)

    def _render_frame(self, fast: bool = False) -> None:
        if self.raycaster is None:
            self._qimg = None
            self.update()
            return
        out_sz = 160 if fast else 260
        img_f = self.raycaster.render(
            azimuth_deg=self.azimuth,
            elevation_deg=self.elevation,
            mode=self.render_mode,
            threshold=self.threshold,
            output_size=out_sz,
            fast_preview=fast,
        )
        u8 = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
        rgb = apply_colormap(u8, self.colormap)
        h, w, _ = rgb.shape
        self._qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._title_lbl.setText(f"3D {self.render_mode.upper()}  ({self.azimuth:.0f}°, {self.elevation:.0f}°)")
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor("#04060A"))

        if self._qimg is None:
            painter.setPen(QColor("#666666"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "3D Volume Renderer\n(Load a multi-slice series)")
        else:
            avail_w = max(self.width() - 36.0, 20.0)
            avail_h = max(self.height() - 48.0, 20.0)
            iw = max(float(self._qimg.width()), 1.0)
            ih = max(float(self._qimg.height()), 1.0)
            scale = min(avail_w / iw, avail_h / ih) * self.zoom
            w, h = iw * scale, ih * scale
            rect = QRectF((self.width() - 14.0 - w) * 0.5, (self.height() - h) * 0.5 + 8.0, w, h)
            painter.drawImage(rect, self._qimg)

        # Sleek 4px interactive zoom scrollbar on right edge
        if self.raycaster is not None:
            bar_w = self._ZOOMBAR_W
            bar_x = self.width() - bar_w - self._ZOOMBAR_RIGHT_PAD
            bar_top = 30.0
            bar_h = max(self.height() - 56.0, 20.0)
            painter.fillRect(QRectF(bar_x, bar_top, bar_w, bar_h), QColor(255, 255, 255, 28))
            frac = 1.0 - (self.zoom - 0.4) / 2.6
            thumb_h = 18.0
            thumb_y = bar_top + max(0.0, min(1.0, frac)) * (bar_h - thumb_h)
            painter.fillRect(QRectF(bar_x, thumb_y, bar_w, thumb_h), QColor("#CE93D8"))

        painter.setPen(QColor("#888888"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(8, self.height() - 6, f"Drag to rotate 3D  ·  Zoom {self.zoom:.2f}x")
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#CE93D8"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _scrub_zoom(self, y: float) -> None:
        bar_top = 30.0
        bar_h = max(self.height() - 56.0, 20.0)
        frac = max(0.0, min(1.0, (y - bar_top) / bar_h))
        self.zoom = float(np.clip(3.0 - frac * 2.6, 0.4, 3.0))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self.raycaster is not None and event.position().x() >= self.width() - self._ZOOMBAR_HIT_W:
                self._drag_mode = "zoombar"
                self._scrub_zoom(event.position().y())
                return
            self._drag_mode = "rotate"
            self._last_pt = event.position()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.raycaster is None or self._drag_mode is None:
            return
        pos = event.position()
        if self._drag_mode == "zoombar":
            self._scrub_zoom(pos.y())
            return
        dx = pos.x() - self._last_pt.x()
        dy = pos.y() - self._last_pt.y()
        self._last_pt = pos
        self.azimuth = (self.azimuth + dx * 0.8) % 360.0
        self.elevation = float(np.clip(self.elevation + dy * 0.6, -89.0, 89.0))
        self._render_frame(fast=True)
        self._hq_timer.start()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "rotate":
            self._drag_mode = None
            self._hq_timer.stop()
            self._render_frame(fast=False)
        else:
            self._drag_mode = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self.zoom = float(np.clip(self.zoom * (1.1 if delta > 0 else 0.9), 0.4, 3.0))
            self.update()


class MPR3DWorkspace(QWidget):
    """2x2 Synchronized MPR (Axial / Sagittal / Coronal) + Interactive 3D Volume View."""

    status_message = Signal(str)

    def __init__(self, measurement_store: MeasurementStore | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.measurement_store = measurement_store
        self._series_uid: str | None = None
        self.show_slice_markers: bool = True

        self.volume: Volume3D | None = None
        self.pos_zyx: tuple[int, int, int] = (0, 0, 0)
        self.window: float = 2000.0
        self.level: float = 1000.0
        self.colormap: str = "Grayscale"
        self.invert: bool = False
        self.slab_thickness: int = 1
        self.slab_mode: str = "MIP"

        self.axial = _MPRPlaneWidget("axial", self)
        self.sagittal = _MPRPlaneWidget("sagittal", self)
        self.coronal = _MPRPlaneWidget("coronal", self)
        self.view_3d = Volume3DViewport(self)

        for pane in (self.axial, self.sagittal, self.coronal, self.view_3d):
            pane.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        for plane_w in (self.axial, self.sagittal, self.coronal):
            plane_w.crosshair_moved.connect(self._on_crosshair_moved)
            plane_w.window_level_dragged.connect(self._on_wl_dragged)

        grid = QGridLayout(self)
        grid.setContentsMargins(2, 2, 2, 2)
        grid.setSpacing(3)
        grid.addWidget(self.axial, 0, 0)
        grid.addWidget(self.sagittal, 0, 1)
        grid.addWidget(self.coronal, 1, 0)
        grid.addWidget(self.view_3d, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

    def set_series(self, series: SeriesData | None) -> None:
        if series is None or series.num_slices == 0:
            self._series_uid = None
            self.volume = None
            self.view_3d.set_volume(None)
            self._sync_planes()
            return
        self._series_uid = series.series_instance_uid
        self.volume = build_volume_from_series(series)
        if self.volume is not None:
            nz, ny, nx = self.volume.shape
            self.pos_zyx = (nz // 2, ny // 2, nx // 2)
            self.window = self.volume.default_window
            self.level = self.volume.default_level
            self.view_3d.set_volume(self.volume)
            self.status_message.emit(
                f"3D Volume built: {nx}×{ny}×{nz}  |  Voxel: "
                f"{self.volume.spacing_mm[2]:.2f}×{self.volume.spacing_mm[1]:.2f}×{self.volume.spacing_mm[0]:.2f} mm"
            )
        self.refresh_slice_markers()
        self._sync_planes()

    def set_slice_markers_visible(self, visible: bool) -> None:
        self.show_slice_markers = visible
        self.refresh_slice_markers()

    def refresh_slice_markers(self) -> None:
        if self.measurement_store is not None and self._series_uid is not None:
            annotated = self.measurement_store.get_annotated_slices(self._series_uid)
        else:
            annotated = {}
        self.axial.set_annotated_slices(annotated, show_markers=self.show_slice_markers)

    def set_mpr_options(
        self,
        slab_thickness: int | None = None,
        slab_mode: str | None = None,
        colormap: str | None = None,
        invert: bool | None = None,
    ) -> None:
        if slab_thickness is not None:
            self.slab_thickness = max(1, int(slab_thickness))
        if slab_mode is not None:
            self.slab_mode = slab_mode
        if colormap is not None:
            self.colormap = colormap
        if invert is not None:
            self.invert = invert
        self._sync_planes()

    def set_3d_options(
        self,
        mode: str | None = None,
        threshold: float | None = None,
        colormap: str | None = None,
    ) -> None:
        self.view_3d.set_render_params(mode=mode, threshold=threshold, colormap=colormap)

    def _on_crosshair_moved(self, z: int, y: int, x: int) -> None:
        self.pos_zyx = (z, y, x)
        self._sync_planes()

    def _on_wl_dragged(self, ww: float, wl: float) -> None:
        self.window = ww
        self.level = wl
        self._sync_planes()

    def _sync_planes(self) -> None:
        for plane_w in (self.axial, self.sagittal, self.coronal):
            plane_w.set_state(
                self.volume,
                self.pos_zyx,
                self.window,
                self.level,
                self.colormap,
                self.invert,
                self.slab_thickness,
                self.slab_mode,
            )
