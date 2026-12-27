"""High-performance 2D Medical DICOM Viewport with clinical overlays, all tools, localizer & ML masks."""

from __future__ import annotations

import math
from enum import Enum
from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QInputDialog, QWidget

from neuroview.core.geometry import (
    compute_dfov_cm,
    compute_orientation_labels,
    compute_scout_line,
    format_slice_location,
    pixel_to_patient,
)
from neuroview.core.measurements import (
    MeasurementItem,
    MeasurementKind,
    MeasurementStore,
    evaluate_measurement,
)
from neuroview.core.models import SeriesData, SliceData
from neuroview.core.windowing import apply_colormap, apply_window_level, compute_auto_window
from neuroview.ml.base import DetectionOutput


class ViewerTool(str, Enum):
    SCROLL = "scroll"
    WINDOW_LEVEL = "wl"
    PAN = "pan"
    ZOOM = "zoom"
    LOUPE = "loupe"
    LENGTH = "length"
    ANGLE = "angle"
    COBB_ANGLE = "cobb_angle"
    ELLIPSE = "ellipse"
    RECTANGLE = "rectangle"
    POLYGON = "polygon"
    PROBE = "probe"
    ARROW = "arrow"


_TOOL_TO_MEASUREMENT: dict[ViewerTool, MeasurementKind] = {
    ViewerTool.LENGTH: MeasurementKind.LENGTH,
    ViewerTool.ANGLE: MeasurementKind.ANGLE,
    ViewerTool.COBB_ANGLE: MeasurementKind.COBB_ANGLE,
    ViewerTool.ELLIPSE: MeasurementKind.ELLIPSE,
    ViewerTool.RECTANGLE: MeasurementKind.RECTANGLE,
    ViewerTool.POLYGON: MeasurementKind.POLYGON,
    ViewerTool.PROBE: MeasurementKind.PROBE,
    ViewerTool.ARROW: MeasurementKind.ARROW,
}


class DicomViewport2D(QWidget):
    """Clinical 2D DICOM viewport supporting Philips MRI overlays, measurements, localizer & ML overlays."""

    activated = Signal(object)  # emits self when clicked
    slice_changed = Signal(int)  # emits current slice index
    window_level_changed = Signal(float, float)
    cursor_info_changed = Signal(str)
    measurements_changed = Signal()

    def __init__(
        self,
        measurement_store: MeasurementStore,
        viewport_index: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.viewport_index = viewport_index
        self.measurement_store = measurement_store

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(220, 220)

        # Active series & slice state
        self.series: SeriesData | None = None
        self.slice_index: int = 0
        self.is_active_viewport: bool = False

        # Display transform & windowing
        self.window: float = 2000.0
        self.level: float = 1000.0
        self.wl_is_auto: bool = True
        self.invert: bool = False
        self.colormap: str = "Grayscale"
        self.zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.rotation_deg: int = 0
        self.flip_h: bool = False
        self.flip_v: bool = False
        self.show_overlays: bool = True

        # Active tool & interaction state
        self.active_tool: ViewerTool = ViewerTool.WINDOW_LEVEL
        self._drag_mode: str | None = None
        self._last_mouse: QPointF = QPointF()
        self._cursor_pos: QPointF | None = None
        self._draft_item: MeasurementItem | None = None
        self._dragging_handle: tuple[str, int] | None = None  # (item_id, point_index)

        # Localizer / Scout lines from sibling viewports
        self.localizer_mode: str = "current"  # "off", "current", "all"
        self._scout_sources: list[tuple[SeriesData, int]] = []

        # ML Processing & Detection overlay hooks
        self._processor_fn: Callable[[np.ndarray], np.ndarray] | None = None
        self._detection_output: DetectionOutput | None = None
        self.ml_overlay_opacity: float = 0.45
        self.show_ml_overlay: bool = True

        # Cached display QImage to avoid recomputing LUT every paintEvent
        self._cached_qimage: QImage | None = None
        self._cached_processed_arr: np.ndarray | None = None
        self._cache_dirty: bool = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def current_slice(self) -> SliceData | None:
        if self.series is None:
            return None
        return self.series.get_slice(self.slice_index)

    def set_series(self, series: SeriesData | None, slice_index: int | None = None) -> None:
        self.series = series
        self._draft_item = None
        self._dragging_handle = None
        if series is None or series.num_slices == 0:
            self.slice_index = 0
            self._cached_qimage = None
            self._cached_processed_arr = None
            self.update()
            return

        if slice_index is None:
            self.slice_index = series.num_slices // 2
        else:
            self.slice_index = max(0, min(slice_index, series.num_slices - 1))

        sl = self.current_slice
        if sl is not None:
            self.window, self.level = compute_auto_window(
                sl.pixel_array, sl.window_width, sl.window_center, prefer_dicom=True
            )
            self.wl_is_auto = True
        self.reset_view(keep_wl=True)
        self.slice_changed.emit(self.slice_index)
        self.window_level_changed.emit(self.window, self.level)

    def set_slice_index(self, index: int) -> None:
        if self.series is None or self.series.num_slices == 0:
            return
        clamped = max(0, min(index, self.series.num_slices - 1))
        if clamped != self.slice_index:
            self.slice_index = clamped
            self._draft_item = None
            self._invalidate_cache()
            self.slice_changed.emit(self.slice_index)
            self.update()

    def step_slice(self, delta: int, wrap: bool = False) -> None:
        if self.series is None or self.series.num_slices <= 1:
            return
        n = self.series.num_slices
        nxt = (self.slice_index + delta) % n if wrap else max(0, min(self.slice_index + delta, n - 1))
        self.set_slice_index(nxt)

    def set_tool(self, tool: ViewerTool) -> None:
        self.active_tool = tool
        self._draft_item = None
        if tool == ViewerTool.PAN:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif tool in (ViewerTool.ZOOM, ViewerTool.LOUPE):
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif tool in _TOOL_TO_MEASUREMENT:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def set_window_level(self, window: float, level: float, is_auto: bool = False) -> None:
        self.window = max(float(window), 1.0)
        self.level = float(level)
        self.wl_is_auto = is_auto
        self._invalidate_cache(keep_processed=True)
        self.window_level_changed.emit(self.window, self.level)
        self.update()

    def apply_auto_window(self) -> None:
        sl = self.current_slice
        if sl is None:
            return
        arr = self._get_processed_array()
        ww, wl = compute_auto_window(arr, None, None, prefer_dicom=False)
        self.set_window_level(ww, wl, is_auto=True)

    def set_colormap(self, name: str) -> None:
        self.colormap = name
        self._invalidate_cache(keep_processed=True)
        self.update()

    def toggle_invert(self) -> None:
        self.invert = not self.invert
        self._invalidate_cache(keep_processed=True)
        self.update()

    def rotate_90(self, clockwise: bool = True) -> None:
        self.rotation_deg = (self.rotation_deg + (90 if clockwise else -90)) % 360
        self.update()

    def toggle_flip_h(self) -> None:
        self.flip_h = not self.flip_h
        self.update()

    def toggle_flip_v(self) -> None:
        self.flip_v = not self.flip_v
        self.update()

    def set_overlays_visible(self, visible: bool) -> None:
        self.show_overlays = visible
        self.update()

    def set_localizer_sources(self, mode: str, sources: list[tuple[SeriesData, int]]) -> None:
        self.localizer_mode = mode
        self._scout_sources = sources
        self.update()

    def set_ml_processor(self, fn: Callable[[np.ndarray], np.ndarray] | None) -> None:
        self._processor_fn = fn
        self._invalidate_cache(keep_processed=False)
        self.update()

    def set_detection_output(self, det: DetectionOutput | None, opacity: float | None = None) -> None:
        self._detection_output = det
        if opacity is not None:
            self.ml_overlay_opacity = float(np.clip(opacity, 0.0, 1.0))
        self.update()

    def set_ml_overlay_opacity(self, opacity: float) -> None:
        self.ml_overlay_opacity = float(np.clip(opacity, 0.0, 1.0))
        self.update()

    def set_active_highlight(self, active: bool) -> None:
        if self.is_active_viewport != active:
            self.is_active_viewport = active
            self.update()

    def reset_view(self, keep_wl: bool = False) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.rotation_deg = 0
        self.flip_h = False
        self.flip_v = False
        self.invert = False
        if not keep_wl and self.current_slice is not None:
            sl = self.current_slice
            self.window, self.level = compute_auto_window(
                sl.pixel_array, sl.window_width, sl.window_center, prefer_dicom=True
            )
            self.wl_is_auto = True
            self.window_level_changed.emit(self.window, self.level)
        self._invalidate_cache(keep_processed=False)
        self.update()

    # ------------------------------------------------------------------
    # Coordinate Transforms (Widget <-> Image Pixel Coords)
    # ------------------------------------------------------------------
    def _base_display_scale(self, sl: SliceData) -> tuple[float, float]:
        """Compute fit-to-window scale honoring physical PixelSpacing aspect ratio."""
        row_sp, col_sp = sl.pixel_spacing
        aspect_x = col_sp / max(row_sp, 1e-4)
        phys_w = sl.cols * aspect_x
        phys_h = float(sl.rows)
        if self.rotation_deg % 180 != 0:
            phys_w, phys_h = phys_h, phys_w
        avail_w = max(self.width() - 28.0, 32.0)
        avail_h = max(self.height() - 28.0, 32.0)
        fit = min(avail_w / max(phys_w, 1.0), avail_h / max(phys_h, 1.0))
        return (fit * self.zoom * aspect_x, fit * self.zoom)

    def image_to_widget(self, col: float, row: float) -> QPointF:
        sl = self.current_slice
        if sl is None:
            return QPointF(0.0, 0.0)
        sx, sy = self._base_display_scale(sl)
        dx = (col - sl.cols * 0.5) * sx
        dy = (row - sl.rows * 0.5) * sy
        if self.flip_h:
            dx = -dx
        if self.flip_v:
            dy = -dy
        rad = math.radians(self.rotation_deg)
        c, s = math.cos(rad), math.sin(rad)
        rx = dx * c - dy * s
        ry = dx * s + dy * c
        cx = self.width() * 0.5 + self.pan_x
        cy = self.height() * 0.5 + self.pan_y
        return QPointF(cx + rx, cy + ry)

    def widget_to_image(self, pt: QPointF) -> tuple[float, float]:
        sl = self.current_slice
        if sl is None:
            return (0.0, 0.0)
        sx, sy = self._base_display_scale(sl)
        rx = pt.x() - (self.width() * 0.5 + self.pan_x)
        ry = pt.y() - (self.height() * 0.5 + self.pan_y)
        rad = math.radians(-self.rotation_deg)
        c, s = math.cos(rad), math.sin(rad)
        dx = rx * c - ry * s
        dy = rx * s + ry * c
        if self.flip_h:
            dx = -dx
        if self.flip_v:
            dy = -dy
        col = dx / max(sx, 1e-6) + sl.cols * 0.5
        row = dy / max(sy, 1e-6) + sl.rows * 0.5
        return (col, row)

    # ------------------------------------------------------------------
    # Image Cache
    # ------------------------------------------------------------------
    def _invalidate_cache(self, keep_processed: bool = False) -> None:
        self._cache_dirty = True
        if not keep_processed:
            self._cached_processed_arr = None

    def _get_processed_array(self) -> np.ndarray:
        sl = self.current_slice
        assert sl is not None
        if self._cached_processed_arr is None:
            if self._processor_fn is not None:
                try:
                    self._cached_processed_arr = self._processor_fn(sl.pixel_array)
                except Exception:
                    self._cached_processed_arr = sl.pixel_array
            else:
                self._cached_processed_arr = sl.pixel_array
        return self._cached_processed_arr

    def _ensure_qimage(self) -> QImage | None:
        sl = self.current_slice
        if sl is None:
            return None
        if not self._cache_dirty and self._cached_qimage is not None:
            return self._cached_qimage

        arr = self._get_processed_array()
        gray = apply_window_level(arr, self.window, self.level, invert=self.invert)
        if self.colormap == "Grayscale":
            h, w = gray.shape
            qimg = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            rgb = apply_colormap(gray, self.colormap)
            h, w, _ = rgb.shape
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

        self._cached_qimage = qimg
        self._cache_dirty = False
        return qimg

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Pure black diagnostic background (maximizes MRI contrast)
        painter.fillRect(self.rect(), QColor("#000000"))

        sl = self.current_slice
        if sl is None:
            self._paint_welcome(painter)
            self._paint_border(painter)
            return

        qimg = self._ensure_qimage()
        if qimg is not None:
            self._paint_image_and_mask(painter, sl, qimg)

        # Localizer / Scout lines
        if self.localizer_mode != "off" and self._scout_sources:
            self._paint_localizer_lines(painter, sl)

        # ML Detection Bounding Boxes & Labels
        if self.show_ml_overlay and self._detection_output is not None:
            self._paint_ml_boxes(painter)

        # Measurements & Annotations
        self._paint_measurements(painter, sl)

        # Interactive Magnifier Loupe
        if self.active_tool == ViewerTool.LOUPE and self._cursor_pos is not None and qimg is not None:
            self._paint_loupe(painter, sl, qimg, self._cursor_pos)

        # Clinical Overlays, Orientation Markers, Physical Scale Ruler & Slice Bar
        if self.show_overlays:
            self._paint_clinical_overlays(painter, sl)
            self._paint_orientation_labels(painter, sl)
            self._paint_scale_ruler(painter, sl)

        self._paint_slice_scrollbar(painter)
        self._paint_border(painter)

    def _paint_welcome(self, painter: QPainter) -> None:
        painter.setPen(QColor("#555555"))
        font_title = QFont("Segoe UI", 16, QFont.Weight.DemiBold)
        painter.setFont(font_title)
        rect = self.rect()
        painter.drawText(
            rect.adjusted(0, -34, 0, 0),
            Qt.AlignmentFlag.AlignCenter,
            "NeuroView DICOM",
        )
        painter.setPen(QColor("#777777"))
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(
            rect.adjusted(0, 14, 0, 0),
            Qt.AlignmentFlag.AlignCenter,
            "Drag & drop a DICOM folder here, press Ctrl+O,\nor click 'Load Philips 3T Demo' in the toolbar",
        )

    def _paint_border(self, painter: QPainter) -> None:
        color = QColor("#007ACC") if self.is_active_viewport else QColor("#2D2D30")
        width = 2 if self.is_active_viewport else 1
        painter.setPen(QPen(color, width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _paint_image_and_mask(self, painter: QPainter, sl: SliceData, qimg: QImage) -> None:
        sx, sy = self._base_display_scale(sl)
        cx = self.width() * 0.5 + self.pan_x
        cy = self.height() * 0.5 + self.pan_y

        painter.save()
        painter.translate(cx, cy)
        painter.rotate(self.rotation_deg)
        painter.scale(-1.0 if self.flip_h else 1.0, -1.0 if self.flip_v else 1.0)

        w_disp = sl.cols * sx
        h_disp = sl.rows * sy
        target_rect = QRectF(-w_disp * 0.5, -h_disp * 0.5, w_disp, h_disp)
        painter.drawImage(target_rect, qimg)

        # ML Segmentation Mask Overlay (aligned identically in image space)
        if (
            self.show_ml_overlay
            and self._detection_output is not None
            and self.series is not None
            and self._detection_output.series_uid == self.series.series_instance_uid
            and self.slice_index in self._detection_output.masks
        ):
            mask = self._detection_output.masks[self.slice_index]
            if mask.shape == (sl.rows, sl.cols):
                rgba = np.zeros((sl.rows, sl.cols, 4), dtype=np.uint8)
                alpha_val = int(round(self.ml_overlay_opacity * 255))
                for cls_id, rgb in self._detection_output.class_colors.items():
                    sel = mask == cls_id
                    if np.any(sel):
                        rgba[sel, 0] = rgb[0]
                        rgba[sel, 1] = rgb[1]
                        rgba[sel, 2] = rgb[2]
                        rgba[sel, 3] = alpha_val
                rgba_c = np.ascontiguousarray(rgba)
                mask_img = QImage(
                    rgba_c.data, sl.cols, sl.rows, sl.cols * 4, QImage.Format.Format_RGBA8888
                ).copy()
                painter.drawImage(target_rect, mask_img)

        painter.restore()

    def _paint_ml_boxes(self, painter: QPainter) -> None:
        det = self._detection_output
        if det is None or self.series is None or det.series_uid != self.series.series_instance_uid:
            return
        slice_findings = [f for f in det.findings if f.slice_index == self.slice_index]
        if not slice_findings:
            return

        font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(font)
        for f in slice_findings:
            x0, y0, x1, y1 = f.bbox
            p_tl = self.image_to_widget(x0, y0)
            p_br = self.image_to_widget(x1, y1)
            rect = QRectF(p_tl, p_br).normalized()
            col = QColor(*f.color)
            painter.setPen(QPen(col, 1.8, Qt.PenStyle.SolidLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)

            tag = f"{f.label} ({f.confidence * 100:.0f}% · {f.area_mm2:.0f} mm²)"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(tag) + 8
            th = fm.height() + 4
            badge = QRectF(rect.left(), max(4.0, rect.top() - th - 2), tw, th)
            painter.fillRect(badge, QColor(col.red(), col.green(), col.blue(), 205))
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, tag)

    def _paint_localizer_lines(self, painter: QPainter, target_sl: SliceData) -> None:
        if self.series is None:
            return
        for src_series, src_idx in self._scout_sources:
            if src_series.series_instance_uid == self.series.series_instance_uid:
                continue
            if self.localizer_mode == "all":
                # Draw all slices as subtle dashed cyan, active slice as bright yellow
                step = max(1, src_series.num_slices // 24)
                for idx in range(0, src_series.num_slices, step):
                    if idx == src_idx:
                        continue
                    src_sl = src_series.get_slice(idx)
                    if src_sl is None:
                        continue
                    seg = compute_scout_line(target_sl, src_sl)
                    if seg is not None:
                        p1 = self.image_to_widget(*seg[0])
                        p2 = self.image_to_widget(*seg[1])
                        painter.setPen(QPen(QColor(0, 210, 255, 110), 1.0, Qt.PenStyle.DashLine))
                        painter.drawLine(p1, p2)

            active_src = src_series.get_slice(src_idx)
            if active_src is not None:
                seg = compute_scout_line(target_sl, active_src)
                if seg is not None:
                    p1 = self.image_to_widget(*seg[0])
                    p2 = self.image_to_widget(*seg[1])
                    painter.setPen(QPen(QColor("#FFD600"), 1.8, Qt.PenStyle.SolidLine))
                    painter.drawLine(p1, p2)

    def _paint_measurements(self, painter: QPainter, sl: SliceData) -> None:
        if self.series is None:
            return
        items = self.measurement_store.get_for_slice(self.series.series_instance_uid, self.slice_index)
        if self._draft_item is not None:
            items = list(items) + [self._draft_item]

        font = QFont("Consolas", 9, QFont.Weight.DemiBold)
        painter.setFont(font)

        for item in items:
            w_pts = [self.image_to_widget(x, y) for x, y in item.points]
            if not w_pts:
                continue
            col = QColor(item.color)
            pen = QPen(col, 1.8)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            if item.kind == MeasurementKind.LENGTH and len(w_pts) >= 2:
                painter.drawLine(w_pts[0], w_pts[1])
                self._draw_label_box(painter, w_pts[1] + QPointF(8, -8), item.summary_text, col)

            elif item.kind == MeasurementKind.ANGLE and len(w_pts) >= 2:
                painter.drawLine(w_pts[0], w_pts[1])
                if len(w_pts) >= 3:
                    painter.drawLine(w_pts[1], w_pts[2])
                    self._draw_label_box(painter, w_pts[1] + QPointF(10, -10), item.summary_text, col)

            elif item.kind == MeasurementKind.COBB_ANGLE and len(w_pts) >= 2:
                painter.drawLine(w_pts[0], w_pts[1])
                if len(w_pts) >= 4:
                    painter.drawLine(w_pts[2], w_pts[3])
                    mid = QPointF((w_pts[1].x() + w_pts[3].x()) * 0.5, (w_pts[1].y() + w_pts[3].y()) * 0.5)
                    self._draw_label_box(painter, mid + QPointF(8, -8), item.summary_text, col)

            elif item.kind == MeasurementKind.RECTANGLE and len(w_pts) >= 2:
                rect = QRectF(w_pts[0], w_pts[1]).normalized()
                painter.setBrush(QColor(col.red(), col.green(), col.blue(), 32))
                painter.drawRect(rect)
                self._draw_label_box(painter, QPointF(rect.right() + 6, rect.top()), item.summary_text, col)

            elif item.kind == MeasurementKind.ELLIPSE and len(w_pts) >= 2:
                rect = QRectF(w_pts[0], w_pts[1]).normalized()
                painter.setBrush(QColor(col.red(), col.green(), col.blue(), 32))
                painter.drawEllipse(rect)
                self._draw_label_box(painter, QPointF(rect.right() + 6, rect.top()), item.summary_text, col)

            elif item.kind == MeasurementKind.POLYGON and len(w_pts) >= 2:
                path = QPainterPath(w_pts[0])
                for p in w_pts[1:]:
                    path.lineTo(p)
                if item is not self._draft_item and len(w_pts) >= 3:
                    path.closeSubpath()
                    painter.setBrush(QColor(col.red(), col.green(), col.blue(), 35))
                painter.drawPath(path)
                if item.summary_text:
                    self._draw_label_box(painter, w_pts[-1] + QPointF(8, -8), item.summary_text, col)

            elif item.kind == MeasurementKind.PROBE and len(w_pts) >= 1:
                p = w_pts[0]
                painter.drawLine(p + QPointF(-6, 0), p + QPointF(6, 0))
                painter.drawLine(p + QPointF(0, -6), p + QPointF(0, 6))
                self._draw_label_box(painter, p + QPointF(8, -8), item.summary_text, col)

            elif item.kind == MeasurementKind.ARROW and len(w_pts) >= 2:
                # Arrow points to w_pts[0] from w_pts[1]
                p_tip, p_tail = w_pts[0], w_pts[1]
                painter.drawLine(p_tail, p_tip)
                ang = math.atan2(p_tip.y() - p_tail.y(), p_tip.x() - p_tail.x())
                head = 10.0
                for delta_a in (2.6, -2.6):
                    hp = QPointF(
                        p_tip.x() + head * math.cos(ang + delta_a),
                        p_tip.y() + head * math.sin(ang + delta_a),
                    )
                    painter.drawLine(p_tip, hp)
                self._draw_label_box(painter, p_tail + QPointF(6, -6), item.summary_text, col)

            # Control handles
            painter.setBrush(QBrush(QColor("#1E1E1E")))
            painter.setPen(QPen(col, 1.5))
            for p in w_pts:
                painter.drawEllipse(p, 3.8, 3.8)

    @staticmethod
    def _draw_label_box(painter: QPainter, pos: QPointF, text: str, border_col: QColor) -> None:
        if not text:
            return
        lines = text.split("\n")
        fm = painter.fontMetrics()
        w = max(fm.horizontalAdvance(ln) for ln in lines) + 10
        h = fm.height() * len(lines) + 6
        box = QRectF(pos.x(), pos.y(), w, h)
        painter.fillRect(box, QColor(15, 18, 24, 205))
        painter.setPen(QPen(border_col, 1.0))
        painter.drawRect(box)
        painter.setPen(QColor("#F0F6FC"))
        y = box.top() + fm.ascent() + 3
        for ln in lines:
            painter.drawText(QPointF(box.left() + 5, y), ln)
            y += fm.height()

    def _paint_loupe(self, painter: QPainter, sl: SliceData, qimg: QImage, cursor: QPointF) -> None:
        """2.5x high-precision circular magnifier lens."""
        radius = 74.0
        col, row = self.widget_to_image(cursor)
        if not (0 <= col < sl.cols and 0 <= row < sl.rows):
            return
        src_half = 26.0 / max(self.zoom, 0.5)
        src_rect = QRectF(col - src_half, row - src_half, src_half * 2, src_half * 2)
        dst_rect = QRectF(cursor.x() - radius, cursor.y() - radius, radius * 2, radius * 2)

        painter.save()
        clip = QPainterPath()
        clip.addEllipse(dst_rect)
        painter.setClipPath(clip)
        painter.fillRect(dst_rect, QColor("#000000"))
        painter.drawImage(dst_rect, qimg, src_rect)
        # Center crosshair inside loupe
        painter.setPen(QPen(QColor(0, 229, 255, 140), 1.0))
        painter.drawLine(QPointF(cursor.x() - 10, cursor.y()), QPointF(cursor.x() + 10, cursor.y()))
        painter.drawLine(QPointF(cursor.x(), cursor.y() - 10), QPointF(cursor.x(), cursor.y() + 10))
        painter.restore()

        painter.setPen(QPen(QColor("#007ACC"), 2.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(dst_rect)

    def _paint_clinical_overlays(self, painter: QPainter, sl: SliceData) -> None:
        """4-corner clinical MRI/CT overlays inspired by Philips Ingenia clinical workstation."""
        font = QFont("Segoe UI", 10)
        painter.setFont(font)
        fm = painter.fontMetrics()
        lh = fm.height() + 1
        pad = 10
        w = self.width()
        h = self.height()

        def draw_block(lines: list[str], x: int, y: int, align_right: bool = False) -> None:
            for i, line in enumerate(lines):
                if not line:
                    continue
                ly = y + i * lh
                lx = (x - fm.horizontalAdvance(line)) if align_right else x
                # Crisp 1px shadow for legibility over bright anatomy
                painter.setPen(QColor(0, 0, 0, 210))
                painter.drawText(lx + 1, ly + 1, line)
                painter.setPen(QColor("#E6EDF3"))
                painter.drawText(lx, ly, line)

        # Top-Left: Patient Demographics
        tl_lines = [
            sl.patient_id,
            sl.patient_name,
            sl.patient_sex,
            sl.patient_age,
        ]
        draw_block([s for s in tl_lines if s], pad, pad + fm.ascent())

        # Top-Right: Series, Study Date, Acq Time, Se, Im, Loc
        loc_str = format_slice_location(sl)
        n_slices = self.series.num_slices if self.series else 1
        tr_lines = [
            sl.series_description,
            sl.accession_number,
            sl.study_date,
            f"Acq: {sl.acquisition_time}" if sl.acquisition_time else "",
            f"Se: {sl.series_number}/1" if sl.series_number else "",
            f"Im: {self.slice_index + 1}/{n_slices}",
            f"Loc: {loc_str}" if loc_str else "",
        ]
        draw_block([s for s in tr_lines if s], w - pad - 14, pad + fm.ascent(), align_right=True)

        # Bottom-Left: MR/CT Acquisition Physics + Zoom + W/L
        bl_lines: list[str] = []
        if sl.echo_train_length is not None:
            bl_lines.append(f"ET: {sl.echo_train_length}")
        if sl.repetition_time is not None:
            bl_lines.append(f"TR: {sl.repetition_time:.2f} ms")
        if sl.echo_time is not None:
            bl_lines.append(f"TE: {sl.echo_time:.1f} ms")
        if sl.kvp is not None:
            bl_lines.append(f"kVp: {sl.kvp:g}")
        if sl.receive_coil_name:
            bl_lines.append(sl.receive_coil_name)
        if sl.slice_thickness is not None:
            bl_lines.append(f"Thk: {sl.slice_thickness:.1f} mm")
        bl_lines.append(f"Zoom: {self.zoom:.2f}x")
        auto_tag = " (Auto)" if self.wl_is_auto else ""
        bl_lines.append(f"W:{self.window:.1f} L:{self.level:.1f}{auto_tag}")
        draw_block(bl_lines, pad, h - pad - (len(bl_lines) - 1) * lh)

        # Bottom-Right: Scanner Info + DFOV
        fov_w, fov_h = compute_dfov_cm(sl, self.zoom)
        br_lines = [
            sl.magnetic_field_strength,
            sl.station_name,
            sl.manufacturer_model,
            sl.institution_name,
            f"DFOV: {fov_w:.1f} x {fov_h:.1f} cm",
        ]
        br_clean = [s for s in br_lines if s]
        draw_block(br_clean, w - pad - 14, h - pad - (len(br_clean) - 1) * lh, align_right=True)

    def _paint_orientation_labels(self, painter: QPainter, sl: SliceData) -> None:
        labels = compute_orientation_labels(
            sl.image_orientation,
            rotation_deg=self.rotation_deg,
            flip_h=self.flip_h,
            flip_v=self.flip_v,
        )
        font = QFont("Segoe UI", 11, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        w, h = self.width(), self.height()

        def draw_edge(txt: str, x: int, y: int) -> None:
            if not txt:
                return
            painter.setPen(QColor(0, 0, 0, 220))
            painter.drawText(x + 1, y + 1, txt)
            painter.setPen(QColor("#8BE9FD"))
            painter.drawText(x, y, txt)

        if labels["top"]:
            tw = fm.horizontalAdvance(labels["top"])
            draw_edge(labels["top"], (w - tw) // 2, 18)
        if labels["bottom"]:
            tw = fm.horizontalAdvance(labels["bottom"])
            draw_edge(labels["bottom"], (w - tw) // 2, h - 10)
        if labels["left"]:
            draw_edge(labels["left"], 10, (h + fm.ascent()) // 2)
        if labels["right"]:
            tw = fm.horizontalAdvance(labels["right"])
            draw_edge(labels["right"], w - tw - 18, (h + fm.ascent()) // 2)

    def _paint_scale_ruler(self, painter: QPainter, sl: SliceData) -> None:
        """Draw a calibrated 1 cm tick scale ruler along the bottom edge (matching clinical viewers)."""
        sx, _ = self._base_display_scale(sl)
        _, col_sp = sl.pixel_spacing
        px_per_cm = (10.0 / max(col_sp, 1e-4)) * sx
        if px_per_cm < 8.0 or px_per_cm > self.width() * 0.6:
            return

        # Choose a clean number of centimeters (e.g. 5 or 10 cm)
        max_bar_px = min(self.width() * 0.38, 280.0)
        num_cm = max(1, min(10, int(max_bar_px // px_per_cm)))
        total_px = num_cm * px_per_cm

        x_start = (self.width() - total_px) * 0.5
        y_base = self.height() - 26.0

        painter.setPen(QPen(QColor(210, 220, 230, 175), 1.2))
        painter.drawLine(QPointF(x_start, y_base), QPointF(x_start + total_px, y_base))
        for i in range(num_cm + 1):
            tx = x_start + i * px_per_cm
            tick_h = 8.0 if (i == 0 or i == num_cm or i == num_cm // 2) else 5.0
            painter.drawLine(QPointF(tx, y_base), QPointF(tx, y_base - tick_h))

    def _paint_slice_scrollbar(self, painter: QPainter) -> None:
        if self.series is None or self.series.num_slices <= 1:
            return
        bar_x = self.width() - 8
        bar_top = 40
        bar_h = max(self.height() - 80, 20)
        painter.fillRect(QRectF(bar_x, bar_top, 4, bar_h), QColor(255, 255, 255, 28))
        frac = self.slice_index / max(self.series.num_slices - 1, 1)
        thumb_h = max(16.0, bar_h / self.series.num_slices)
        thumb_y = bar_top + frac * (bar_h - thumb_h)
        painter.fillRect(QRectF(bar_x, thumb_y, 4, thumb_h), QColor("#007ACC"))

    # ------------------------------------------------------------------
    # Mouse, Wheel, and Keyboard Events
    # ------------------------------------------------------------------
    def _hit_test_handle(self, pos: QPointF) -> tuple[str, int] | None:
        if self.series is None:
            return None
        for item in self.measurement_store.get_for_slice(self.series.series_instance_uid, self.slice_index):
            for idx, (col, row) in enumerate(item.points):
                wp = self.image_to_widget(col, row)
                if math.hypot(pos.x() - wp.x(), pos.y() - wp.y()) <= 8.0:
                    return (item.id, idx)
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        self.activated.emit(self)
        if self.current_slice is None or self.series is None:
            return

        pos = event.position()
        self._last_mouse = pos
        btn = event.button()

        # Universal quick ergonomics: Right-click = W/L, Middle-click = Pan
        if btn == Qt.MouseButton.RightButton:
            self._drag_mode = "wl"
            return
        if btn == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if btn != Qt.MouseButton.LeftButton:
            return

        # Check right-edge slice scrub bar click
        if self.series.num_slices > 1 and pos.x() >= self.width() - 14:
            self._drag_mode = "scrollbar"
            self._scrub_to_y(pos.y())
            return

        # Check if dragging an existing measurement handle
        hit = self._hit_test_handle(pos)
        if hit is not None and self._draft_item is None:
            self._dragging_handle = hit
            self._drag_mode = "handle"
            return

        tool = self.active_tool
        if tool == ViewerTool.WINDOW_LEVEL:
            self._drag_mode = "wl"
        elif tool == ViewerTool.PAN:
            self._drag_mode = "pan"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif tool == ViewerTool.ZOOM:
            self._drag_mode = "zoom"
        elif tool == ViewerTool.SCROLL:
            self._drag_mode = "scroll"
        elif tool == ViewerTool.LOUPE:
            self._cursor_pos = pos
            self.update()
        elif tool in _TOOL_TO_MEASUREMENT:
            self._handle_measurement_press(tool, pos)

    def _handle_measurement_press(self, tool: ViewerTool, pos: QPointF) -> None:
        sl = self.current_slice
        assert sl is not None and self.series is not None
        img_pt = self.widget_to_image(pos)
        kind = _TOOL_TO_MEASUREMENT[tool]

        if kind == MeasurementKind.PROBE:
            self.measurement_store.create(
                kind, self.series.series_instance_uid, self.slice_index, [img_pt], sl, color="#00E676"
            )
            self.measurements_changed.emit()
            self.update()
            return

        if kind in (MeasurementKind.LENGTH, MeasurementKind.RECTANGLE, MeasurementKind.ELLIPSE, MeasurementKind.ARROW):
            self._draft_item = MeasurementItem(
                id="draft",
                kind=kind,
                series_uid=self.series.series_instance_uid,
                slice_index=self.slice_index,
                points=[img_pt, img_pt],
                color="#00E5FF" if kind != MeasurementKind.ARROW else "#FFD600",
            )
            self._drag_mode = "draw_2pt"
            self.update()
            return

        if kind == MeasurementKind.ANGLE:
            if self._draft_item is None or self._draft_item.kind != MeasurementKind.ANGLE:
                self._draft_item = MeasurementItem(
                    id="draft",
                    kind=MeasurementKind.ANGLE,
                    series_uid=self.series.series_instance_uid,
                    slice_index=self.slice_index,
                    points=[img_pt, img_pt],
                    color="#FFAB40",
                )
            elif len(self._draft_item.points) == 2:
                self._draft_item.points[-1] = img_pt
                self._draft_item.points.append(img_pt)
            else:
                self._draft_item.points[-1] = img_pt
                self.measurement_store.create(
                    kind, self.series.series_instance_uid, self.slice_index, self._draft_item.points, sl, color="#FFAB40"
                )
                self._draft_item = None
                self.measurements_changed.emit()
            self.update()
            return

        if kind == MeasurementKind.COBB_ANGLE:
            if self._draft_item is None or self._draft_item.kind != MeasurementKind.COBB_ANGLE:
                self._draft_item = MeasurementItem(
                    id="draft",
                    kind=MeasurementKind.COBB_ANGLE,
                    series_uid=self.series.series_instance_uid,
                    slice_index=self.slice_index,
                    points=[img_pt, img_pt],
                    color="#EA80FC",
                )
            elif len(self._draft_item.points) == 2:
                self._draft_item.points[-1] = img_pt
                self._draft_item.points.append(img_pt)
            elif len(self._draft_item.points) == 3:
                self._draft_item.points[-1] = img_pt
                self._draft_item.points.append(img_pt)
            else:
                self._draft_item.points[-1] = img_pt
                self.measurement_store.create(
                    kind, self.series.series_instance_uid, self.slice_index, self._draft_item.points, sl, color="#EA80FC"
                )
                self._draft_item = None
                self.measurements_changed.emit()
            self.update()
            return

        if kind == MeasurementKind.POLYGON:
            if self._draft_item is None or self._draft_item.kind != MeasurementKind.POLYGON:
                self._draft_item = MeasurementItem(
                    id="draft",
                    kind=MeasurementKind.POLYGON,
                    series_uid=self.series.series_instance_uid,
                    slice_index=self.slice_index,
                    points=[img_pt, img_pt],
                    color="#40C4FF",
                )
            else:
                # Close polygon if clicking near starting point
                first_w = self.image_to_widget(*self._draft_item.points[0])
                if len(self._draft_item.points) >= 4 and math.hypot(pos.x() - first_w.x(), pos.y() - first_w.y()) <= 10.0:
                    pts = self._draft_item.points[:-1]
                    self.measurement_store.create(
                        kind, self.series.series_instance_uid, self.slice_index, pts, sl, color="#40C4FF"
                    )
                    self._draft_item = None
                    self.measurements_changed.emit()
                else:
                    self._draft_item.points[-1] = img_pt
                    self._draft_item.points.append(img_pt)
            self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        sl = self.current_slice
        if (
            self._draft_item is not None
            and self._draft_item.kind == MeasurementKind.POLYGON
            and sl is not None
            and self.series is not None
            and len(self._draft_item.points) >= 4
        ):
            pts = self._draft_item.points[:-1]
            self.measurement_store.create(
                MeasurementKind.POLYGON,
                self.series.series_instance_uid,
                self.slice_index,
                pts,
                sl,
                color="#40C4FF",
            )
            self._draft_item = None
            self.measurements_changed.emit()
            self.update()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._cursor_pos = pos
        sl = self.current_slice
        if sl is None:
            return

        # Live status bar telemetry
        col, row = self.widget_to_image(pos)
        if 0 <= col < sl.cols and 0 <= row < sl.rows:
            ic, ir = int(col), int(row)
            val = float(sl.pixel_array[ir, ic])
            pt3d = pixel_to_patient(sl, col, row)
            if pt3d is not None:
                self.cursor_info_changed.emit(
                    f"Px: ({ic}, {ir})  |  LPS: ({pt3d[0]:.1f}, {pt3d[1]:.1f}, {pt3d[2]:.1f}) mm  |  Val: {val:.1f}"
                )
            else:
                self.cursor_info_changed.emit(f"Px: ({ic}, {ir})  |  Val: {val:.1f}")

        dx = pos.x() - self._last_mouse.x()
        dy = pos.y() - self._last_mouse.y()
        self._last_mouse = pos

        if self._drag_mode == "wl":
            sens = max(self.window * 0.004, 1.0)
            self.set_window_level(self.window + dx * sens, self.level + dy * sens, is_auto=False)
            return
        if self._drag_mode == "pan":
            self.pan_x += dx
            self.pan_y += dy
            self.update()
            return
        if self._drag_mode == "zoom":
            factor = math.exp(-dy * 0.008)
            self.zoom = float(np.clip(self.zoom * factor, 0.2, 20.0))
            self.update()
            return
        if self._drag_mode == "scroll":
            if abs(dy) >= 4.0:
                self.step_slice(1 if dy > 0 else -1)
            return
        if self._drag_mode == "scrollbar":
            self._scrub_to_y(pos.y())
            return
        if self._drag_mode == "handle" and self._dragging_handle is not None:
            item_id, pt_idx = self._dragging_handle
            for m in self.measurement_store.items:
                if m.id == item_id:
                    pts = list(m.points)
                    pts[pt_idx] = (col, row)
                    self.measurement_store.update_points(item_id, pts, sl)
                    self.measurements_changed.emit()
                    self.update()
                    break
            return
        if self._draft_item is not None:
            self._draft_item.points[-1] = (col, row)
            evaluate_measurement(self._draft_item, sl)
            self.update()
            return
        if self.active_tool == ViewerTool.LOUPE:
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        sl = self.current_slice
        if self._drag_mode == "draw_2pt" and self._draft_item is not None and sl is not None and self.series is not None:
            p0, p1 = self._draft_item.points[0], self._draft_item.points[1]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 2.0:
                label = ""
                if self._draft_item.kind == MeasurementKind.ARROW:
                    text, ok = QInputDialog.getText(self, "Annotation Text", "Enter note label:", text="Finding")
                    label = text.strip() if ok and text.strip() else "Note"
                self.measurement_store.create(
                    self._draft_item.kind,
                    self.series.series_instance_uid,
                    self.slice_index,
                    self._draft_item.points,
                    sl,
                    label=label,
                    color=self._draft_item.color,
                )
                self.measurements_changed.emit()
            self._draft_item = None
            self.update()

        self._drag_mode = None
        self._dragging_handle = None
        if self.active_tool == ViewerTool.PAN:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def _scrub_to_y(self, y: float) -> None:
        if self.series is None or self.series.num_slices <= 1:
            return
        bar_top = 40.0
        bar_h = max(self.height() - 80.0, 20.0)
        frac = max(0.0, min(1.0, (y - bar_top) / bar_h))
        idx = int(round(frac * (self.series.num_slices - 1)))
        self.set_slice_index(idx)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.current_slice is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.15 if delta > 0 else (1.0 / 1.15)
            self.zoom = float(np.clip(self.zoom * factor, 0.2, 20.0))
            self.update()
        else:
            self.step_slice(-1 if delta > 0 else 1)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape and self._draft_item is not None:
            self._draft_item = None
            self.update()
            return
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Left):
            self.step_slice(-1)
            return
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Right):
            self.step_slice(1)
            return
        if key == Qt.Key.Key_Home:
            self.set_slice_index(0)
            return
        if key == Qt.Key.Key_End and self.series is not None:
            self.set_slice_index(self.series.num_slices - 1)
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._cursor_pos = None
        if self.active_tool == ViewerTool.LOUPE:
            self.update()
        super().leaveEvent(event)
