"""High-performance 2D Medical DICOM Viewport with clinical overlays, interactive annotations, localizer & ML masks."""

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
    QWheelEvent,
)
from PySide6.QtWidgets import QColorDialog, QInputDialog, QMenu, QWidget

from nuroview.core.geometry import (
    compute_dfov_cm,
    compute_orientation_labels,
    compute_scout_line,
    format_slice_location,
    pixel_to_patient,
)
from nuroview.core.measurements import (
    MeasurementItem,
    MeasurementKind,
    MeasurementStore,
    evaluate_measurement,
)
from nuroview.core.models import SeriesData, SliceData
from nuroview.core.windowing import apply_colormap, apply_window_level, compute_auto_window
from nuroview.ml.base import DetectionOutput


class ViewerTool(str, Enum):
    SELECT = "select"
    SCROLL = "scroll"
    WINDOW_LEVEL = "wl"
    WL_ROI = "wl_roi"
    PAN = "pan"
    ZOOM = "zoom"
    LOUPE = "loupe"
    LENGTH = "length"
    BIDIRECTIONAL = "bidirectional"
    ANGLE = "angle"
    COBB_ANGLE = "cobb_angle"
    ELLIPSE = "ellipse"
    RECTANGLE = "rectangle"
    POLYGON = "polygon"
    PROBE = "probe"
    ARROW = "arrow"


_TOOL_TO_MEASUREMENT: dict[ViewerTool, MeasurementKind] = {
    ViewerTool.LENGTH: MeasurementKind.LENGTH,
    ViewerTool.BIDIRECTIONAL: MeasurementKind.BIDIRECTIONAL,
    ViewerTool.ANGLE: MeasurementKind.ANGLE,
    ViewerTool.COBB_ANGLE: MeasurementKind.COBB_ANGLE,
    ViewerTool.ELLIPSE: MeasurementKind.ELLIPSE,
    ViewerTool.RECTANGLE: MeasurementKind.RECTANGLE,
    ViewerTool.POLYGON: MeasurementKind.POLYGON,
    ViewerTool.PROBE: MeasurementKind.PROBE,
    ViewerTool.ARROW: MeasurementKind.ARROW,
}

_KIND_DEFAULT_COLOR: dict[MeasurementKind, str] = {
    MeasurementKind.LENGTH: "#00E5FF",
    MeasurementKind.BIDIRECTIONAL: "#FF6E40",
    MeasurementKind.ANGLE: "#FFAB40",
    MeasurementKind.COBB_ANGLE: "#EA80FC",
    MeasurementKind.ELLIPSE: "#26C6DA",
    MeasurementKind.RECTANGLE: "#42A5F5",
    MeasurementKind.POLYGON: "#66BB6A",
    MeasurementKind.PROBE: "#00E676",
    MeasurementKind.ARROW: "#FFD600",
}


def _point_to_segment_dist(p: QPointF, a: QPointF, b: QPointF) -> float:
    vx, vy = b.x() - a.x(), b.y() - a.y()
    wx, wy = p.x() - a.x(), p.y() - a.y()
    len_sq = vx * vx + vy * vy
    if len_sq <= 1e-6:
        return math.hypot(wx, wy)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / len_sq))
    proj_x = a.x() + t * vx
    proj_y = a.y() + t * vy
    return math.hypot(p.x() - proj_x, p.y() - proj_y)


def _point_in_polygon(pt: QPointF, poly: list[QPointF]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    px, py = pt.x(), pt.y()
    for i in range(n):
        xi, yi = poly[i].x(), poly[i].y()
        xj, yj = poly[(i + 1) % n].x(), poly[(i + 1) % n].y()
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
    return inside


class DicomViewport2D(QWidget):
    """Clinical 2D DICOM viewport supporting Philips MRI overlays, editable annotations, localizer & ML overlays."""

    activated = Signal(object)  # emits self when clicked
    slice_changed = Signal(int)  # emits current slice index
    window_level_changed = Signal(float, float)
    cursor_info_changed = Signal(str)
    measurements_changed = Signal()
    measurement_selected = Signal(object)  # str | None
    analyze_measurement_requested = Signal(str)  # item_id

    _SCROLLBAR_W = 4.0
    _SCROLLBAR_RIGHT_PAD = 4.0
    _SCROLLBAR_HIT_W = 14.0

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
        self.show_dynamic_guides: bool = True
        self.show_slice_markers: bool = True

        # Active tool & interaction state (Default = Selection Cursor)
        self.active_tool: ViewerTool = ViewerTool.SELECT
        self._drag_mode: str | None = None
        self._last_mouse: QPointF = QPointF()
        self._press_pos: QPointF = QPointF()
        self._right_dragged: bool = False
        self._cursor_pos: QPointF | None = None
        self._draft_item: MeasurementItem | None = None
        self._wl_roi_pts: tuple[QPointF, QPointF] | None = None
        self._dragging_handle: tuple[str, int] | None = None  # (item_id, point_index)
        self._moving_item_id: str | None = None
        self._move_last_img: tuple[float, float] = (0.0, 0.0)
        self._undo_pushed_for_drag: bool = False
        self.selected_measurement_id: str | None = None
        self._label_rects: dict[str, QRectF] = {}
        self._noted_slices_fn: Callable[[str], set[int]] | None = None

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
        self._moving_item_id = None
        self.selected_measurement_id = None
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
            self._dragging_handle = None
            self._moving_item_id = None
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
        self._update_cursor_for_tool()
        self.update()

    def _update_cursor_for_tool(self) -> None:
        tool = self.active_tool
        if tool == ViewerTool.PAN:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif tool in (ViewerTool.ZOOM, ViewerTool.LOUPE, ViewerTool.WL_ROI) or tool in _TOOL_TO_MEASUREMENT:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_noted_slices_provider(self, fn: Callable[[str], set[int]] | None) -> None:
        self._noted_slices_fn = fn
        self.update()

    def set_selected_measurement(self, item_id: str | None) -> None:
        if self.selected_measurement_id != item_id:
            self.selected_measurement_id = item_id
            self.measurement_selected.emit(item_id)
            self.update()

    def set_dynamic_guides_visible(self, visible: bool) -> None:
        self.show_dynamic_guides = visible
        self.update()

    def set_slice_markers_visible(self, visible: bool) -> None:
        self.show_slice_markers = visible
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
        avail_w = max(self.width() - 36.0, 32.0)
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

        painter.fillRect(self.rect(), QColor("#000000"))

        sl = self.current_slice
        if sl is None:
            self._paint_welcome(painter)
            self._paint_border(painter)
            return

        qimg = self._ensure_qimage()
        if qimg is not None:
            self._paint_image_and_mask(painter, sl, qimg)

        if self.localizer_mode != "off" and self._scout_sources:
            self._paint_localizer_lines(painter, sl)

        if self.show_ml_overlay and self._detection_output is not None:
            self._paint_ml_boxes(painter)

        self._paint_measurements(painter, sl)

        # W/L ROI drag box preview
        if self._wl_roi_pts is not None:
            r = QRectF(self._wl_roi_pts[0], self._wl_roi_pts[1]).normalized()
            painter.setPen(QPen(QColor("#FFD600"), 1.6, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(255, 214, 0, 28))
            painter.drawRect(r)

        # Dynamic angle & distance visualization guides while drawing or editing
        if self.show_dynamic_guides:
            self._paint_dynamic_guides(painter, sl)

        if self.active_tool == ViewerTool.LOUPE and self._cursor_pos is not None and qimg is not None:
            self._paint_loupe(painter, sl, qimg, self._cursor_pos)

        if self.show_overlays:
            self._paint_clinical_overlays(painter, sl)
            self._paint_orientation_labels(painter, sl)
            self._paint_scale_ruler(painter, sl)

        self._paint_slice_scrollbar(painter)
        self._paint_border(painter)

    def _paint_welcome(self, painter: QPainter) -> None:
        from nuroview.ui.icons import get_app_logo_pixmap

        rect = self.rect()
        logo = get_app_logo_pixmap(76)
        if not logo.isNull():
            lx = (rect.width() - logo.width()) // 2
            ly = rect.center().y() - 104
            painter.drawPixmap(lx, ly, logo)

        painter.setPen(QColor("#E6EDF3"))
        font_title = QFont("Segoe UI", 18, QFont.Weight.DemiBold)
        painter.setFont(font_title)
        painter.drawText(rect.adjusted(0, 12, 0, 0), Qt.AlignmentFlag.AlignCenter, "nuroView")
        painter.setPen(QColor("#8B949E"))
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(
            rect.adjusted(0, 72, 0, 0),
            Qt.AlignmentFlag.AlignCenter,
            "Drag & drop a DICOM folder here, press Ctrl+O,\nor open File → Demo Project",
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
        self._label_rects.clear()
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
            is_sel = item.id == self.selected_measurement_id and item is not self._draft_item
            col = QColor(item.color)
            stroke_w = 2.6 if is_sel else 1.8

            # Subtle white outer glow when selected
            if is_sel:
                glow_pen = QPen(QColor(255, 255, 255, 120), 4.6)
                painter.setPen(glow_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                self._draw_item_geometry(painter, item, w_pts, fill=False)

            pen = QPen(col, stroke_w)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            label_pos = self._draw_item_geometry(painter, item, w_pts, fill=True)

            if label_pos is not None and item.summary_text:
                border = QColor("#FFFFFF") if is_sel else col
                box = self._draw_label_box(painter, label_pos, item.summary_text, border)
                if item is not self._draft_item and box is not None:
                    self._label_rects[item.id] = box

            # Control handles
            handle_r = 5.0 if is_sel else 3.8
            painter.setBrush(QBrush(QColor("#FFFFFF") if is_sel else QColor("#1E1E1E")))
            painter.setPen(QPen(col, 1.8 if is_sel else 1.5))
            for p in w_pts:
                painter.drawEllipse(p, handle_r, handle_r)

    def _draw_item_geometry(
        self,
        painter: QPainter,
        item: MeasurementItem,
        w_pts: list[QPointF],
        fill: bool = True,
    ) -> QPointF | None:
        col = QColor(item.color)
        if item.kind == MeasurementKind.LENGTH and len(w_pts) >= 2:
            painter.drawLine(w_pts[0], w_pts[1])
            return w_pts[1] + QPointF(8, -8)

        if item.kind == MeasurementKind.BIDIRECTIONAL and len(w_pts) >= 2:
            painter.drawLine(w_pts[0], w_pts[1])
            if len(w_pts) >= 4:
                painter.drawLine(w_pts[2], w_pts[3])
            return w_pts[1] + QPointF(8, -8)

        if item.kind == MeasurementKind.ANGLE and len(w_pts) >= 2:
            painter.drawLine(w_pts[0], w_pts[1])
            if len(w_pts) >= 3:
                painter.drawLine(w_pts[1], w_pts[2])
                return w_pts[1] + QPointF(10, -10)
            return None

        if item.kind == MeasurementKind.COBB_ANGLE and len(w_pts) >= 2:
            painter.drawLine(w_pts[0], w_pts[1])
            if len(w_pts) >= 4:
                painter.drawLine(w_pts[2], w_pts[3])
                mid = QPointF((w_pts[1].x() + w_pts[3].x()) * 0.5, (w_pts[1].y() + w_pts[3].y()) * 0.5)
                return mid + QPointF(8, -8)
            return None

        if item.kind == MeasurementKind.RECTANGLE and len(w_pts) >= 2:
            rect = QRectF(w_pts[0], w_pts[1]).normalized()
            if fill:
                painter.setBrush(QColor(col.red(), col.green(), col.blue(), 34))
            painter.drawRect(rect)
            return QPointF(rect.right() + 6, rect.top())

        if item.kind == MeasurementKind.ELLIPSE and len(w_pts) >= 2:
            rect = QRectF(w_pts[0], w_pts[1]).normalized()
            if fill:
                painter.setBrush(QColor(col.red(), col.green(), col.blue(), 34))
            painter.drawEllipse(rect)
            return QPointF(rect.right() + 6, rect.top())

        if item.kind == MeasurementKind.POLYGON and len(w_pts) >= 2:
            path = QPainterPath(w_pts[0])
            for p in w_pts[1:]:
                path.lineTo(p)
            if item is not self._draft_item and len(w_pts) >= 3:
                path.closeSubpath()
                if fill:
                    painter.setBrush(QColor(col.red(), col.green(), col.blue(), 36))
            painter.drawPath(path)
            return w_pts[-1] + QPointF(8, -8)

        if item.kind == MeasurementKind.PROBE and len(w_pts) >= 1:
            p = w_pts[0]
            painter.drawLine(p + QPointF(-6, 0), p + QPointF(6, 0))
            painter.drawLine(p + QPointF(0, -6), p + QPointF(0, 6))
            return p + QPointF(8, -8)

        if item.kind == MeasurementKind.ARROW and len(w_pts) >= 2:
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
            return p_tail + QPointF(6, -6)

        return None

    def _paint_dynamic_guides(self, painter: QPainter, sl: SliceData) -> None:
        """Render dynamic angle arcs, reference axes, and calibrated distance HUD while drawing/editing."""
        target: MeasurementItem | None = self._draft_item
        if target is None and self._drag_mode == "handle" and self._dragging_handle is not None:
            target = self.measurement_store.get_by_id(self._dragging_handle[0])
        if target is None or len(target.points) < 2:
            return

        row_sp, col_sp = sl.pixel_spacing
        guide_col = QColor("#FFD54F")
        guide_pen = QPen(QColor(255, 213, 79, 175), 1.1, Qt.PenStyle.DashLine)
        arc_pen = QPen(guide_col, 1.5, Qt.PenStyle.SolidLine)

        painter.save()
        painter.setFont(QFont("Consolas", 8, QFont.Weight.DemiBold))

        # Segment-based dynamic angle & distance guide
        if target.kind in (
            MeasurementKind.LENGTH,
            MeasurementKind.ARROW,
            MeasurementKind.POLYGON,
            MeasurementKind.COBB_ANGLE,
        ) or (target.kind == MeasurementKind.ANGLE and len(target.points) == 2):
            p0_img, p1_img = target.points[-2], target.points[-1]
            w0 = self.image_to_widget(*p0_img)
            w1 = self.image_to_widget(*p1_img)
            dx_mm = (p1_img[0] - p0_img[0]) * col_sp
            dy_mm = (p1_img[1] - p0_img[1]) * row_sp
            dist_mm = math.hypot(dx_mm, dy_mm)

            # Screen-space angle relative to horizontal right (+X)
            dx_w = w1.x() - w0.x()
            dy_w = w1.y() - w0.y()
            seg_len_w = math.hypot(dx_w, dy_w)
            ang_deg = math.degrees(math.atan2(-dy_w, dx_w))  # CCW positive from horizontal

            if seg_len_w >= 8.0:
                ref_len = min(max(seg_len_w * 0.55, 28.0), 85.0)
                painter.setPen(guide_pen)
                painter.drawLine(w0, QPointF(w0.x() + ref_len, w0.y()))
                painter.drawLine(QPointF(w1.x(), w0.y()), w1)

                arc_r = min(26.0, seg_len_w * 0.45)
                arc_rect = QRectF(w0.x() - arc_r, w0.y() - arc_r, arc_r * 2.0, arc_r * 2.0)
                painter.setPen(arc_pen)
                painter.drawArc(arc_rect, 0, int(round(ang_deg * 16.0)))

            hud = f"d: {dist_mm:.1f} mm  ∠ {ang_deg:+.1f}°\nΔX: {abs(dx_mm):.1f}  ΔY: {abs(dy_mm):.1f} mm"
            mid = QPointF((w0.x() + w1.x()) * 0.5 + 10.0, (w0.y() + w1.y()) * 0.5 + 14.0)
            self._draw_label_box(painter, mid, hud, guide_col)

        elif target.kind == MeasurementKind.ANGLE and len(target.points) >= 3:
            p0_img, pv_img, p2_img = target.points[0], target.points[1], target.points[2]
            w0 = self.image_to_widget(*p0_img)
            wv = self.image_to_widget(*pv_img)
            w2 = self.image_to_widget(*p2_img)
            a1 = math.degrees(math.atan2(-(w0.y() - wv.y()), w0.x() - wv.x()))
            a2 = math.degrees(math.atan2(-(w2.y() - wv.y()), w2.x() - wv.x()))
            span = (a2 - a1 + 180.0) % 360.0 - 180.0
            arc_r = min(30.0, math.hypot(w0.x() - wv.x(), w0.y() - wv.y()) * 0.45, math.hypot(w2.x() - wv.x(), w2.y() - wv.y()) * 0.45)
            if arc_r >= 6.0:
                arc_rect = QRectF(wv.x() - arc_r, wv.y() - arc_r, arc_r * 2.0, arc_r * 2.0)
                painter.setPen(arc_pen)
                painter.drawArc(arc_rect, int(round(a1 * 16.0)), int(round(span * 16.0)))
            d1 = math.hypot((p0_img[0] - pv_img[0]) * col_sp, (p0_img[1] - pv_img[1]) * row_sp)
            d2 = math.hypot((p2_img[0] - pv_img[0]) * col_sp, (p2_img[1] - pv_img[1]) * row_sp)
            deg = target.metrics.get("angle_deg", abs(span))
            hud = f"∠ {deg:.1f}°  |  L1: {d1:.1f}  L2: {d2:.1f} mm"
            self._draw_label_box(painter, wv + QPointF(12.0, 14.0), hud, guide_col)

        elif target.kind in (MeasurementKind.RECTANGLE, MeasurementKind.ELLIPSE) and len(target.points) >= 2:
            p0_img, p1_img = target.points[0], target.points[1]
            w0 = self.image_to_widget(*p0_img)
            w1 = self.image_to_widget(*p1_img)
            w_mm = abs(p1_img[0] - p0_img[0]) * col_sp
            h_mm = abs(p1_img[1] - p0_img[1]) * row_sp
            diag_mm = math.hypot(w_mm, h_mm)
            diag_ang = math.degrees(math.atan2(-(w1.y() - w0.y()), w1.x() - w0.x()))
            painter.setPen(guide_pen)
            painter.drawLine(w0, w1)
            rect = QRectF(w0, w1).normalized()
            hud = f"{w_mm:.1f} × {h_mm:.1f} mm\nDiag: {diag_mm:.1f} mm  ∠ {diag_ang:+.1f}°"
            self._draw_label_box(painter, QPointF(rect.left(), rect.bottom() + 6.0), hud, guide_col)

        painter.restore()

    @staticmethod
    def _draw_label_box(painter: QPainter, pos: QPointF, text: str, border_col: QColor) -> QRectF | None:
        if not text:
            return None
        lines = text.split("\n")
        fm = painter.fontMetrics()
        w = max(fm.horizontalAdvance(ln) for ln in lines) + 10
        h = fm.height() * len(lines) + 6
        box = QRectF(pos.x(), pos.y(), w, h)
        painter.fillRect(box, QColor(15, 18, 24, 210))
        painter.setPen(QPen(border_col, 1.0))
        painter.drawRect(box)
        painter.setPen(QColor("#F0F6FC"))
        y = box.top() + fm.ascent() + 3
        for ln in lines:
            painter.drawText(QPointF(box.left() + 5, y), ln)
            y += fm.height()
        return box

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
        right_edge = self.width() - pad - 14
        h = self.height()

        def draw_block(lines: list[str], x: int, y: int, align_right: bool = False) -> None:
            for i, line in enumerate(lines):
                if not line:
                    continue
                ly = y + i * lh
                lx = (x - fm.horizontalAdvance(line)) if align_right else x
                painter.setPen(QColor(0, 0, 0, 210))
                painter.drawText(lx + 1, ly + 1, line)
                painter.setPen(QColor("#E6EDF3"))
                painter.drawText(lx, ly, line)

        tl_lines = [sl.patient_id, sl.patient_name, sl.patient_sex, sl.patient_age]
        draw_block([s for s in tl_lines if s], pad, pad + fm.ascent())

        loc_str = format_slice_location(sl)
        n_slices = self.series.num_slices if self.series else 1
        ann_count = (
            len(self.measurement_store.get_for_slice(self.series.series_instance_uid, self.slice_index))
            if self.series is not None
            else 0
        )
        tr_lines = [
            sl.series_description,
            sl.accession_number,
            sl.study_date,
            f"Acq: {sl.acquisition_time}" if sl.acquisition_time else "",
            f"Se: {sl.series_number}/1" if sl.series_number else "",
            f"Im: {self.slice_index + 1}/{n_slices}",
            f"Loc: {loc_str}" if loc_str else "",
        ]
        tr_clean = [s for s in tr_lines if s]
        draw_block(tr_clean, right_edge, pad + fm.ascent(), align_right=True)

        # Highlight badge if current slice has annotations
        if ann_count > 0:
            badge_y = pad + fm.ascent() + len(tr_clean) * lh
            badge_txt = f"● {ann_count} Annotation{'s' if ann_count > 1 else ''}"
            bx = right_edge - fm.horizontalAdvance(badge_txt)
            painter.setPen(QColor(0, 0, 0, 210))
            painter.drawText(bx + 1, badge_y + 1, badge_txt)
            painter.setPen(QColor("#FFD54F"))
            painter.drawText(bx, badge_y, badge_txt)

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

        fov_w, fov_h = compute_dfov_cm(sl, self.zoom)
        br_lines = [
            sl.magnetic_field_strength,
            sl.station_name,
            sl.manufacturer_model,
            sl.institution_name,
            f"DFOV: {fov_w:.1f} x {fov_h:.1f} cm",
        ]
        br_clean = [s for s in br_lines if s]
        draw_block(br_clean, right_edge, h - pad - (len(br_clean) - 1) * lh, align_right=True)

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
        """Draw a calibrated 1 cm tick scale ruler along the bottom edge."""
        sx, _ = self._base_display_scale(sl)
        _, col_sp = sl.pixel_spacing
        px_per_cm = (10.0 / max(col_sp, 1e-4)) * sx
        if px_per_cm < 8.0 or px_per_cm > self.width() * 0.6:
            return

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
        bar_w = self._SCROLLBAR_W
        bar_x = self.width() - bar_w - self._SCROLLBAR_RIGHT_PAD
        bar_top = 40.0
        bar_h = max(self.height() - 80.0, 20.0)
        n = self.series.num_slices

        # Sleek 4px track
        painter.fillRect(QRectF(bar_x, bar_top, bar_w, bar_h), QColor(255, 255, 255, 28))

        # Thumb
        frac = self.slice_index / max(n - 1, 1)
        thumb_h = max(16.0, bar_h / n)
        thumb_y = bar_top + frac * (bar_h - thumb_h)
        painter.fillRect(QRectF(bar_x, thumb_y, bar_w, thumb_h), QColor("#007ACC"))

        # Color-coded annotated & noted slice markers along right side
        if self.show_slice_markers:
            annotated = self.measurement_store.get_annotated_slices(self.series.series_instance_uid)
            noted = self._noted_slices_fn(self.series.series_instance_uid) if self._noted_slices_fn else set()
            merged: dict[int, list[str]] = {k: list(v) for k, v in annotated.items()}
            for sl_idx in noted:
                cols = merged.setdefault(sl_idx, [])
                if "#76FF03" not in cols:
                    cols.append("#76FF03")
            for sl_idx, colors in merged.items():
                if not (0 <= sl_idx < n):
                    continue
                s_frac = sl_idx / max(n - 1, 1)
                my = bar_top + s_frac * (bar_h - thumb_h) + thumb_h * 0.5
                mh = max(4.0, min(7.0, bar_h / max(n, 1) * 0.5))
                mx = bar_x - 4.0
                mw = bar_w + 4.0
                seg_w = mw / max(len(colors), 1)
                for c_i, hex_col in enumerate(colors):
                    painter.setBrush(QColor(hex_col))
                    painter.setPen(QPen(QColor(0, 0, 0, 180), 0.6))
                    painter.drawRoundedRect(
                        QRectF(mx + c_i * seg_w, my - mh * 0.5, max(seg_w, 2.5), mh), 1.0, 1.0
                    )

    # ------------------------------------------------------------------
    # Hit Testing & Annotation Editing Helpers
    # ------------------------------------------------------------------
    def _hit_test_handle(self, pos: QPointF) -> tuple[str, int] | None:
        if self.series is None:
            return None
        for item in reversed(self.measurement_store.get_for_slice(self.series.series_instance_uid, self.slice_index)):
            for idx, (col, row) in enumerate(item.points):
                wp = self.image_to_widget(col, row)
                if math.hypot(pos.x() - wp.x(), pos.y() - wp.y()) <= 9.0:
                    return (item.id, idx)
        return None

    def _hit_test_item(self, pos: QPointF) -> str | None:
        if self.series is None:
            return None
        items = self.measurement_store.get_for_slice(self.series.series_instance_uid, self.slice_index)
        for item in reversed(items):
            box = self._label_rects.get(item.id)
            if box is not None and box.adjusted(-2, -2, 2, 2).contains(pos):
                return item.id

        for item in reversed(items):
            w_pts = [self.image_to_widget(x, y) for x, y in item.points]
            if not w_pts:
                continue
            if item.kind in (MeasurementKind.LENGTH, MeasurementKind.ARROW) and len(w_pts) >= 2:
                if _point_to_segment_dist(pos, w_pts[0], w_pts[1]) <= 8.0:
                    return item.id
            elif item.kind == MeasurementKind.BIDIRECTIONAL and len(w_pts) >= 2:
                if _point_to_segment_dist(pos, w_pts[0], w_pts[1]) <= 8.0:
                    return item.id
                if len(w_pts) >= 4 and _point_to_segment_dist(pos, w_pts[2], w_pts[3]) <= 8.0:
                    return item.id
            elif item.kind == MeasurementKind.ANGLE and len(w_pts) >= 3:
                if (
                    _point_to_segment_dist(pos, w_pts[0], w_pts[1]) <= 8.0
                    or _point_to_segment_dist(pos, w_pts[1], w_pts[2]) <= 8.0
                ):
                    return item.id
            elif item.kind == MeasurementKind.COBB_ANGLE and len(w_pts) >= 4:
                if (
                    _point_to_segment_dist(pos, w_pts[0], w_pts[1]) <= 8.0
                    or _point_to_segment_dist(pos, w_pts[2], w_pts[3]) <= 8.0
                ):
                    return item.id
            elif item.kind == MeasurementKind.RECTANGLE and len(w_pts) >= 2:
                rect = QRectF(w_pts[0], w_pts[1]).normalized()
                if rect.adjusted(-5, -5, 5, 5).contains(pos):
                    return item.id
            elif item.kind == MeasurementKind.ELLIPSE and len(w_pts) >= 2:
                rect = QRectF(w_pts[0], w_pts[1]).normalized()
                cx, cy = rect.center().x(), rect.center().y()
                rx, ry = max(rect.width() * 0.5, 4.0), max(rect.height() * 0.5, 4.0)
                norm_d = ((pos.x() - cx) / (rx + 5.0)) ** 2 + ((pos.y() - cy) / (ry + 5.0)) ** 2
                if norm_d <= 1.0:
                    return item.id
            elif item.kind == MeasurementKind.POLYGON and len(w_pts) >= 3:
                if _point_in_polygon(pos, w_pts):
                    return item.id
                for i in range(len(w_pts)):
                    if _point_to_segment_dist(pos, w_pts[i], w_pts[(i + 1) % len(w_pts)]) <= 8.0:
                        return item.id
            elif item.kind == MeasurementKind.PROBE and len(w_pts) >= 1:
                if math.hypot(pos.x() - w_pts[0].x(), pos.y() - w_pts[0].y()) <= 10.0:
                    return item.id
        return None

    def _edit_annotation_label(self, item_id: str) -> None:
        item = self.measurement_store.get_by_id(item_id)
        sl = self.current_slice
        if item is None or sl is None:
            return
        text, ok = QInputDialog.getText(self, "Edit Annotation Label", "Label / Note:", text=item.label)
        if ok:
            self.measurement_store.update_label(item_id, text.strip(), sl)
            self.measurements_changed.emit()
            self.update()

    def _edit_annotation_color(self, item_id: str) -> None:
        item = self.measurement_store.get_by_id(item_id)
        if item is None:
            return
        col = QColorDialog.getColor(QColor(item.color), self, "Select Annotation Color")
        if col.isValid():
            self.measurement_store.update_color(item_id, col.name())
            self.measurements_changed.emit()
            self.update()

    def delete_selected_measurement(self) -> bool:
        if self.selected_measurement_id is None:
            return False
        if self.measurement_store.delete(self.selected_measurement_id):
            self.set_selected_measurement(None)
            self.measurements_changed.emit()
            self.update()
            return True
        return False

    def _show_annotation_context_menu(self, item_id: str, global_pos) -> None:
        self.set_selected_measurement(item_id)
        menu = QMenu(self)
        act_analyze = menu.addAction("Inspect Profile / Histogram...")
        menu.addSeparator()
        act_edit = menu.addAction("Edit Label / Note...")
        act_color = menu.addAction("Change Color...")
        menu.addSeparator()
        act_del = menu.addAction("Delete Annotation")
        chosen = menu.exec(global_pos)
        if chosen is act_analyze:
            self.analyze_measurement_requested.emit(item_id)
        elif chosen is act_edit:
            self._edit_annotation_label(item_id)
        elif chosen is act_color:
            self._edit_annotation_color(item_id)
        elif chosen is act_del:
            self.delete_selected_measurement()

    # ------------------------------------------------------------------
    # Mouse, Wheel, and Keyboard Events
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        self.activated.emit(self)
        if self.current_slice is None or self.series is None:
            return

        pos = event.position()
        self._last_mouse = pos
        self._press_pos = pos
        btn = event.button()

        # Universal quick ergonomics: Right-drag = W/L, short Right-click on annotation = Context Menu
        if btn == Qt.MouseButton.RightButton:
            self._drag_mode = "wl"
            self._right_dragged = False
            return
        if btn == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if btn != Qt.MouseButton.LeftButton:
            return

        # Right-edge slice scrub bar click
        if self.series.num_slices > 1 and pos.x() >= self.width() - self._SCROLLBAR_HIT_W:
            self._drag_mode = "scrollbar"
            self._scrub_to_y(pos.y())
            return

        # Check dragging an existing measurement handle (works at any moment when not mid-draft)
        hit_handle = self._hit_test_handle(pos)
        if hit_handle is not None and self._draft_item is None:
            self.set_selected_measurement(hit_handle[0])
            self._dragging_handle = hit_handle
            self._drag_mode = "handle"
            self._undo_pushed_for_drag = False
            return

        tool = self.active_tool
        if tool == ViewerTool.SELECT:
            hit_item = self._hit_test_item(pos)
            self.set_selected_measurement(hit_item)
            if hit_item is not None:
                self._moving_item_id = hit_item
                self._move_last_img = self.widget_to_image(pos)
                self._drag_mode = "move_item"
                self._undo_pushed_for_drag = False
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            return

        if tool == ViewerTool.WINDOW_LEVEL:
            self._drag_mode = "wl"
        elif tool == ViewerTool.WL_ROI:
            self._drag_mode = "wl_roi"
            self._wl_roi_pts = (pos, pos)
            self.update()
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
        default_col = _KIND_DEFAULT_COLOR.get(kind, "#00E5FF")

        if kind == MeasurementKind.PROBE:
            created = self.measurement_store.create(
                kind, self.series.series_instance_uid, self.slice_index, [img_pt], sl, color=default_col
            )
            self.set_selected_measurement(created.id)
            self.measurements_changed.emit()
            self.update()
            return

        if kind in (
            MeasurementKind.LENGTH,
            MeasurementKind.BIDIRECTIONAL,
            MeasurementKind.RECTANGLE,
            MeasurementKind.ELLIPSE,
            MeasurementKind.ARROW,
        ):
            pts = [img_pt, img_pt, img_pt, img_pt] if kind == MeasurementKind.BIDIRECTIONAL else [img_pt, img_pt]
            self._draft_item = MeasurementItem(
                id="draft",
                kind=kind,
                series_uid=self.series.series_instance_uid,
                slice_index=self.slice_index,
                points=pts,
                color=default_col,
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
                    color=default_col,
                )
            elif len(self._draft_item.points) == 2:
                self._draft_item.points[-1] = img_pt
                self._draft_item.points.append(img_pt)
            else:
                self._draft_item.points[-1] = img_pt
                created = self.measurement_store.create(
                    kind, self.series.series_instance_uid, self.slice_index, self._draft_item.points, sl, color=default_col
                )
                self._draft_item = None
                self.set_selected_measurement(created.id)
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
                    color=default_col,
                )
            elif len(self._draft_item.points) == 2:
                self._draft_item.points[-1] = img_pt
                self._draft_item.points.append(img_pt)
            elif len(self._draft_item.points) == 3:
                self._draft_item.points[-1] = img_pt
                self._draft_item.points.append(img_pt)
            else:
                self._draft_item.points[-1] = img_pt
                created = self.measurement_store.create(
                    kind, self.series.series_instance_uid, self.slice_index, self._draft_item.points, sl, color=default_col
                )
                self._draft_item = None
                self.set_selected_measurement(created.id)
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
                    color=default_col,
                )
            else:
                first_w = self.image_to_widget(*self._draft_item.points[0])
                if len(self._draft_item.points) >= 4 and math.hypot(pos.x() - first_w.x(), pos.y() - first_w.y()) <= 10.0:
                    pts = self._draft_item.points[:-1]
                    created = self.measurement_store.create(
                        kind, self.series.series_instance_uid, self.slice_index, pts, sl, color=default_col
                    )
                    self._draft_item = None
                    self.set_selected_measurement(created.id)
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
            created = self.measurement_store.create(
                MeasurementKind.POLYGON,
                self.series.series_instance_uid,
                self.slice_index,
                pts,
                sl,
                color=_KIND_DEFAULT_COLOR[MeasurementKind.POLYGON],
            )
            self._draft_item = None
            self.set_selected_measurement(created.id)
            self.measurements_changed.emit()
            self.update()
            return

        if self._draft_item is None and event.button() == Qt.MouseButton.LeftButton:
            hit_item = self._hit_test_item(event.position())
            if hit_item is not None:
                self.set_selected_measurement(hit_item)
                self._edit_annotation_label(hit_item)
                return

        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._cursor_pos = pos
        sl = self.current_slice
        if sl is None:
            return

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
            if math.hypot(pos.x() - self._press_pos.x(), pos.y() - self._press_pos.y()) >= 4.0:
                self._right_dragged = True
            if self._right_dragged or event.buttons() & Qt.MouseButton.LeftButton:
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
            item = self.measurement_store.get_by_id(item_id)
            if item is not None:
                if not self._undo_pushed_for_drag:
                    self.measurement_store.push_slice_snapshot(item.series_uid, item.slice_index)
                    self._undo_pushed_for_drag = True
                pts = list(item.points)
                pts[pt_idx] = (col, row)
                self.measurement_store.update_points(item_id, pts, sl)
                self.measurements_changed.emit()
                self.update()
            return
        if self._drag_mode == "move_item" and self._moving_item_id is not None:
            item = self.measurement_store.get_by_id(self._moving_item_id)
            if item is not None:
                dcol = col - self._move_last_img[0]
                drow = row - self._move_last_img[1]
                self._move_last_img = (col, row)
                if abs(dcol) > 1e-6 or abs(drow) > 1e-6:
                    if not self._undo_pushed_for_drag:
                        self.measurement_store.push_slice_snapshot(item.series_uid, item.slice_index)
                        self._undo_pushed_for_drag = True
                    pts = [(px + dcol, py + drow) for px, py in item.points]
                    self.measurement_store.update_points(item.id, pts, sl)
                    self.measurements_changed.emit()
                    self.update()
            return
        if self._drag_mode == "wl_roi" and self._wl_roi_pts is not None:
            self._wl_roi_pts = (self._wl_roi_pts[0], pos)
            self.update()
            return
        if self._draft_item is not None:
            if self._draft_item.kind == MeasurementKind.BIDIRECTIONAL and len(self._draft_item.points) == 4:
                p0 = self._draft_item.points[0]
                p1 = (col, row)
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                vx, vy = p1[0] - p0[0], p1[1] - p0[1]
                # Perpendicular short axis initialized at 60% of long axis (editable via handles)
                px, py = -vy * 0.30, vx * 0.30
                self._draft_item.points = [p0, p1, (mx - px, my - py), (mx + px, my + py)]
            else:
                self._draft_item.points[-1] = (col, row)
            evaluate_measurement(self._draft_item, sl)
            self.update()
            return
        if self.active_tool == ViewerTool.LOUPE:
            self.update()
            return

        # Hover cursor feedback in Selection Cursor mode
        if self._drag_mode is None and self.active_tool == ViewerTool.SELECT:
            if self._hit_test_handle(pos) is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif self._hit_test_item(pos) is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        sl = self.current_slice
        if event.button() == Qt.MouseButton.RightButton and not self._right_dragged and self._draft_item is None:
            self._drag_mode = None
            hit_item = self._hit_test_item(event.position())
            if hit_item is not None:
                self._show_annotation_context_menu(hit_item, event.globalPosition().toPoint())
                return

        if self._drag_mode == "wl_roi" and self._wl_roi_pts is not None and sl is not None:
            c0, r0 = self.widget_to_image(self._wl_roi_pts[0])
            c1, r1 = self.widget_to_image(self._wl_roi_pts[1])
            x0, x1 = max(0, int(round(min(c0, c1)))), min(sl.cols, int(round(max(c0, c1))) + 1)
            y0, y1 = max(0, int(round(min(r0, r1)))), min(sl.rows, int(round(max(r0, r1))) + 1)
            if (x1 - x0) >= 4 and (y1 - y0) >= 4:
                arr = self._get_processed_array()[y0:y1, x0:x1]
                if arr.size >= 16:
                    ww, wl = compute_auto_window(arr, None, None, prefer_dicom=False)
                    self.set_window_level(ww, wl, is_auto=False)
            self._wl_roi_pts = None

        if self._drag_mode == "draw_2pt" and self._draft_item is not None and sl is not None and self.series is not None:
            p0, p1 = self._draft_item.points[0], self._draft_item.points[1]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 2.0:
                label = ""
                if self._draft_item.kind == MeasurementKind.ARROW:
                    text, ok = QInputDialog.getText(self, "Annotation Text", "Enter note label:", text="Finding")
                    label = text.strip() if ok and text.strip() else "Note"
                created = self.measurement_store.create(
                    self._draft_item.kind,
                    self.series.series_instance_uid,
                    self.slice_index,
                    self._draft_item.points,
                    sl,
                    label=label,
                    color=self._draft_item.color,
                )
                self.set_selected_measurement(created.id)
                self.measurements_changed.emit()
            self._draft_item = None
            self.update()

        self._drag_mode = None
        self._dragging_handle = None
        self._moving_item_id = None
        self._undo_pushed_for_drag = False
        self._update_cursor_for_tool()
        self.update()

    def render_slice_png_bytes(
        self,
        series: SeriesData,
        slice_index: int,
        size: int = 720,
        show_overlays: bool = True,
    ) -> bytes:
        """Render any slice off-screen at crisp resolution (with annotations & ML overlays) to PNG bytes."""
        from PySide6.QtCore import QBuffer, QIODevice

        vp = DicomViewport2D(self.measurement_store, viewport_index=99)
        vp.resize(size, size)
        vp.set_series(series, slice_index=slice_index)
        vp.set_overlays_visible(show_overlays)
        vp.set_slice_markers_visible(False)
        vp.set_dynamic_guides_visible(False)
        vp.set_colormap(self.colormap)
        vp.set_ml_processor(self._processor_fn)
        vp.set_detection_output(self._detection_output, opacity=self.ml_overlay_opacity)
        vp.show_ml_overlay = self.show_ml_overlay
        if self.series is not None and self.series.series_instance_uid == series.series_instance_uid:
            vp.set_window_level(self.window, self.level, is_auto=self.wl_is_auto)
            vp.invert = self.invert
            vp._invalidate_cache(keep_processed=True)
        pm = vp.grab()
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        pm.save(buf, "PNG")
        return bytes(buf.data())

    def _scrub_to_y(self, y: float) -> None:
        if self.series is None or self.series.num_slices <= 1:
            return
        bar_top = 36.0
        bar_h = max(self.height() - 72.0, 24.0)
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
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.selected_measurement_id is not None:
            if self.delete_selected_measurement():
                return
        if key == Qt.Key.Key_Escape:
            if self._draft_item is not None:
                self._draft_item = None
                self.update()
                return
            if self.selected_measurement_id is not None:
                self.set_selected_measurement(None)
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
