"""Calibrated 2D medical measurement & annotation models, ROI statistics, undo/redo, and export."""

from __future__ import annotations

import csv
import io
import json
import math
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from neuroview.core.models import SliceData


class MeasurementKind(str, Enum):
    LENGTH = "length"
    BIDIRECTIONAL = "bidirectional"
    ANGLE = "angle"
    COBB_ANGLE = "cobb_angle"
    ELLIPSE = "ellipse"
    RECTANGLE = "rectangle"
    POLYGON = "polygon"
    PROBE = "probe"
    ARROW = "arrow"


@dataclass
class MeasurementItem:
    """Single measurement or annotation anchored to a specific slice in image pixel coords (col, row)."""

    id: str
    kind: MeasurementKind
    series_uid: str
    slice_index: int
    points: list[tuple[float, float]]  # (x=col, y=row) in image pixel coordinates
    label: str = ""
    color: str = "#00E5FF"
    visible: bool = True
    metrics: dict[str, float] = field(default_factory=dict)
    summary_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "series_uid": self.series_uid,
            "slice_index": self.slice_index,
            "points": [[round(x, 2), round(y, 2)] for x, y in self.points],
            "label": self.label,
            "color": self.color,
            "visible": self.visible,
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
            "summary_text": self.summary_text,
        }


def _rasterize_polygon_mask(
    shape: tuple[int, int],
    points: list[tuple[float, float]],
) -> np.ndarray:
    """Vectorized point-in-polygon mask over image bounds `(rows, cols)`."""
    rows, cols = shape
    if len(points) < 3:
        return np.zeros((rows, cols), dtype=bool)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0 = max(0, int(math.floor(min(xs))))
    x1 = min(cols - 1, int(math.ceil(max(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    y1 = min(rows - 1, int(math.ceil(max(ys))))
    if x1 < x0 or y1 < y0:
        return np.zeros((rows, cols), dtype=bool)

    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    inside = np.zeros(xx.shape, dtype=bool)
    n = len(points)
    for i in range(n):
        xi, yi = points[i]
        xj, yj = points[(i + 1) % n]
        cond = ((yi > yy) != (yj > yy)) & (
            xx < (xj - xi) * (yy - yi) / ((yj - yi) + 1e-12) + xi
        )
        inside ^= cond

    full = np.zeros((rows, cols), dtype=bool)
    full[y0 : y1 + 1, x0 : x1 + 1] = inside
    return full


def _compute_roi_stats(
    pixel_array: np.ndarray,
    mask: np.ndarray,
    pixel_spacing: tuple[float, float],
) -> dict[str, float]:
    row_sp, col_sp = pixel_spacing
    vals = pixel_array[mask]
    count = int(vals.size)
    area_mm2 = count * row_sp * col_sp
    if count == 0:
        return {
            "area_mm2": 0.0,
            "area_cm2": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "pixels": 0.0,
        }
    return {
        "area_mm2": float(area_mm2),
        "area_cm2": float(area_mm2 / 100.0),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "pixels": float(count),
    }


def evaluate_measurement(item: MeasurementItem, slice_data: SliceData) -> MeasurementItem:
    """Compute real-world calibrated geometry & intensity metrics on `item` in-place."""
    row_sp, col_sp = slice_data.pixel_spacing
    arr = slice_data.pixel_array
    pts = item.points
    item.metrics = {}

    if item.kind == MeasurementKind.LENGTH and len(pts) >= 2:
        dx_mm = (pts[1][0] - pts[0][0]) * col_sp
        dy_mm = (pts[1][1] - pts[0][1]) * row_sp
        dist_mm = math.hypot(dx_mm, dy_mm)
        item.metrics = {"length_mm": dist_mm}
        item.summary_text = f"{dist_mm:.1f} mm"

    elif item.kind == MeasurementKind.BIDIRECTIONAL and len(pts) >= 2:
        long_mm = math.hypot((pts[1][0] - pts[0][0]) * col_sp, (pts[1][1] - pts[0][1]) * row_sp)
        if len(pts) >= 4:
            short_mm = math.hypot((pts[3][0] - pts[2][0]) * col_sp, (pts[3][1] - pts[2][1]) * row_sp)
            if short_mm > long_mm:
                long_mm, short_mm = short_mm, long_mm
            item.metrics = {"long_axis_mm": long_mm, "short_axis_mm": short_mm, "product_mm2": long_mm * short_mm}
            item.summary_text = f"L: {long_mm:.1f} mm\nS: {short_mm:.1f} mm"
        else:
            item.metrics = {"long_axis_mm": long_mm}
            item.summary_text = f"L: {long_mm:.1f} mm"

    elif item.kind == MeasurementKind.ANGLE and len(pts) >= 3:
        # Vertex is pts[1]
        v1 = ((pts[0][0] - pts[1][0]) * col_sp, (pts[0][1] - pts[1][1]) * row_sp)
        v2 = ((pts[2][0] - pts[1][0]) * col_sp, (pts[2][1] - pts[1][1]) * row_sp)
        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            deg = math.degrees(math.acos(cos_a))
        else:
            deg = 0.0
        item.metrics = {"angle_deg": deg}
        item.summary_text = f"{deg:.1f}°"

    elif item.kind == MeasurementKind.COBB_ANGLE and len(pts) >= 4:
        # Angle between two line segments (pts[0]->pts[1]) and (pts[2]->pts[3])
        v1 = ((pts[1][0] - pts[0][0]) * col_sp, (pts[1][1] - pts[0][1]) * row_sp)
        v2 = ((pts[3][0] - pts[2][0]) * col_sp, (pts[3][1] - pts[2][1]) * row_sp)
        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = max(-1.0, min(1.0, abs(v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            deg = math.degrees(math.acos(cos_a))
        else:
            deg = 0.0
        item.metrics = {"cobb_angle_deg": deg}
        item.summary_text = f"Cobb {deg:.1f}°"

    elif item.kind == MeasurementKind.RECTANGLE and len(pts) >= 2:
        x0 = max(0, int(round(min(pts[0][0], pts[1][0]))))
        x1 = min(arr.shape[1], int(round(max(pts[0][0], pts[1][0]))) + 1)
        y0 = max(0, int(round(min(pts[0][1], pts[1][1]))))
        y1 = min(arr.shape[0], int(round(max(pts[0][1], pts[1][1]))) + 1)
        mask = np.zeros(arr.shape, dtype=bool)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
        stats = _compute_roi_stats(arr, mask, slice_data.pixel_spacing)
        item.metrics = stats
        item.summary_text = (
            f"Area: {stats['area_cm2']:.2f} cm²\n"
            f"Mean: {stats['mean']:.1f}  SD: {stats['std']:.1f}"
        )

    elif item.kind == MeasurementKind.ELLIPSE and len(pts) >= 2:
        cx = 0.5 * (pts[0][0] + pts[1][0])
        cy = 0.5 * (pts[0][1] + pts[1][1])
        rx = max(abs(pts[1][0] - pts[0][0]) * 0.5, 0.5)
        ry = max(abs(pts[1][1] - pts[0][1]) * 0.5, 0.5)
        x0 = max(0, int(math.floor(cx - rx)))
        x1 = min(arr.shape[1] - 1, int(math.ceil(cx + rx)))
        y0 = max(0, int(math.floor(cy - ry)))
        y1 = min(arr.shape[0] - 1, int(math.ceil(cy + ry)))
        mask = np.zeros(arr.shape, dtype=bool)
        if x1 >= x0 and y1 >= y0:
            yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
            inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            mask[y0 : y1 + 1, x0 : x1 + 1] = inside
        stats = _compute_roi_stats(arr, mask, slice_data.pixel_spacing)
        item.metrics = stats
        item.summary_text = (
            f"Area: {stats['area_cm2']:.2f} cm²\n"
            f"Mean: {stats['mean']:.1f}  SD: {stats['std']:.1f}"
        )

    elif item.kind == MeasurementKind.POLYGON and len(pts) >= 3:
        mask = _rasterize_polygon_mask(arr.shape, pts)
        stats = _compute_roi_stats(arr, mask, slice_data.pixel_spacing)
        item.metrics = stats
        item.summary_text = (
            f"Area: {stats['area_cm2']:.2f} cm²\n"
            f"Mean: {stats['mean']:.1f}  SD: {stats['std']:.1f}"
        )

    elif item.kind == MeasurementKind.PROBE and len(pts) >= 1:
        c = max(0, min(arr.shape[1] - 1, int(round(pts[0][0]))))
        r = max(0, min(arr.shape[0] - 1, int(round(pts[0][1]))))
        val = float(arr[r, c])
        item.metrics = {"value": val, "col": float(c), "row": float(r)}
        item.summary_text = f"({c}, {r}) = {val:.1f}"

    elif item.kind == MeasurementKind.ARROW and len(pts) >= 2:
        item.summary_text = item.label or "Note"

    if item.kind != MeasurementKind.ARROW and item.label:
        item.summary_text = f"{item.label}\n{item.summary_text}" if item.summary_text else item.label

    return item


def sample_line_profile(
    slice_data: SliceData,
    p0: tuple[float, float],
    p1: tuple[float, float],
    num_samples: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample calibrated 1D intensity profile `(distances_mm, values)` along a segment."""
    arr = slice_data.pixel_array
    row_sp, col_sp = slice_data.pixel_spacing
    dist_mm = math.hypot((p1[0] - p0[0]) * col_sp, (p1[1] - p0[1]) * row_sp)
    n = max(2, int(num_samples))
    xs = np.clip(np.linspace(p0[0], p1[0], n), 0.0, arr.shape[1] - 1.0)
    ys = np.clip(np.linspace(p0[1], p1[1], n), 0.0, arr.shape[0] - 1.0)
    # Bilinear interpolation
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.minimum(x0 + 1, arr.shape[1] - 1)
    y1 = np.minimum(y0 + 1, arr.shape[0] - 1)
    fx = xs - x0
    fy = ys - y0
    vals = (
        arr[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + arr[y0, x1] * fx * (1.0 - fy)
        + arr[y1, x0] * (1.0 - fx) * fy
        + arr[y1, x1] * fx * fy
    ).astype(np.float32)
    dists = np.linspace(0.0, dist_mm, n, dtype=np.float32)
    return (dists, vals)


def extract_roi_values(item: MeasurementItem, slice_data: SliceData) -> np.ndarray:
    """Return 1D float32 array of pixel intensities inside an ROI measurement."""
    arr = slice_data.pixel_array
    pts = item.points
    if item.kind == MeasurementKind.RECTANGLE and len(pts) >= 2:
        x0 = max(0, int(round(min(pts[0][0], pts[1][0]))))
        x1 = min(arr.shape[1], int(round(max(pts[0][0], pts[1][0]))) + 1)
        y0 = max(0, int(round(min(pts[0][1], pts[1][1]))))
        y1 = min(arr.shape[0], int(round(max(pts[0][1], pts[1][1]))) + 1)
        return arr[y0:y1, x0:x1].ravel().astype(np.float32)
    if item.kind == MeasurementKind.ELLIPSE and len(pts) >= 2:
        cx = 0.5 * (pts[0][0] + pts[1][0])
        cy = 0.5 * (pts[0][1] + pts[1][1])
        rx = max(abs(pts[1][0] - pts[0][0]) * 0.5, 0.5)
        ry = max(abs(pts[1][1] - pts[0][1]) * 0.5, 0.5)
        x0 = max(0, int(math.floor(cx - rx)))
        x1 = min(arr.shape[1] - 1, int(math.ceil(cx + rx)))
        y0 = max(0, int(math.floor(cy - ry)))
        y1 = min(arr.shape[0] - 1, int(math.ceil(cy + ry)))
        if x1 < x0 or y1 < y0:
            return np.array([], dtype=np.float32)
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        return arr[y0 : y1 + 1, x0 : x1 + 1][inside].astype(np.float32)
    if item.kind == MeasurementKind.POLYGON and len(pts) >= 3:
        mask = _rasterize_polygon_mask(arr.shape, pts)
        return arr[mask].astype(np.float32)
    return np.array([], dtype=np.float32)


class MeasurementStore:
    """Centralized measurement store with per-slice Undo/Redo, configurable depth, and CSV/JSON export."""

    def __init__(self, history_depth: int = 50) -> None:
        self._items: list[MeasurementItem] = []
        self._history_depth: int = max(1, int(history_depth))
        self._slice_undo: dict[tuple[str, int], list[list[MeasurementItem]]] = {}
        self._slice_redo: dict[tuple[str, int], list[list[MeasurementItem]]] = {}
        self._last_slice_key: tuple[str, int] | None = None

    @staticmethod
    def _clone_item(m: MeasurementItem) -> MeasurementItem:
        return MeasurementItem(
            id=m.id,
            kind=m.kind,
            series_uid=m.series_uid,
            slice_index=m.slice_index,
            points=list(m.points),
            label=m.label,
            color=m.color,
            visible=m.visible,
            metrics=dict(m.metrics),
            summary_text=m.summary_text,
        )

    def _slice_snapshot(self, series_uid: str, slice_index: int) -> list[MeasurementItem]:
        return [
            self._clone_item(m)
            for m in self._items
            if m.series_uid == series_uid and m.slice_index == slice_index
        ]

    def _restore_slice_snapshot(
        self, series_uid: str, slice_index: int, snapshot: list[MeasurementItem]
    ) -> None:
        self._items = [
            m for m in self._items if not (m.series_uid == series_uid and m.slice_index == slice_index)
        ]
        self._items.extend(self._clone_item(m) for m in snapshot)

    @property
    def history_depth(self) -> int:
        return self._history_depth

    def set_history_depth(self, depth: int) -> None:
        """Set max undo/redo entries kept per slice and trim existing stacks."""
        self._history_depth = max(1, int(depth))
        for key, stack in self._slice_undo.items():
            if len(stack) > self._history_depth:
                self._slice_undo[key] = stack[-self._history_depth :]
        for key, stack in self._slice_redo.items():
            if len(stack) > self._history_depth:
                self._slice_redo[key] = stack[-self._history_depth :]

    def push_slice_snapshot(self, series_uid: str, slice_index: int) -> None:
        """Record current slice annotations onto that slice's undo stack before an edit."""
        key = (series_uid, slice_index)
        stack = self._slice_undo.setdefault(key, [])
        stack.append(self._slice_snapshot(series_uid, slice_index))
        if len(stack) > self._history_depth:
            del stack[: len(stack) - self._history_depth]
        self._slice_redo[key] = []
        self._last_slice_key = key

    @property
    def items(self) -> list[MeasurementItem]:
        return list(self._items)

    def get_by_id(self, item_id: str) -> MeasurementItem | None:
        for item in self._items:
            if item.id == item_id:
                return item
        return None

    def create(
        self,
        kind: MeasurementKind,
        series_uid: str,
        slice_index: int,
        points: list[tuple[float, float]],
        slice_data: SliceData,
        label: str = "",
        color: str = "#00E5FF",
    ) -> MeasurementItem:
        self.push_slice_snapshot(series_uid, slice_index)
        item = MeasurementItem(
            id=uuid.uuid4().hex[:8],
            kind=kind,
            series_uid=series_uid,
            slice_index=slice_index,
            points=list(points),
            label=label,
            color=color,
        )
        evaluate_measurement(item, slice_data)
        self._items.append(item)
        return item

    def update_points(
        self,
        item_id: str,
        points: list[tuple[float, float]],
        slice_data: SliceData,
        record_undo: bool = False,
    ) -> bool:
        for item in self._items:
            if item.id == item_id:
                if record_undo:
                    self.push_slice_snapshot(item.series_uid, item.slice_index)
                item.points = list(points)
                evaluate_measurement(item, slice_data)
                return True
        return False

    def update_label(self, item_id: str, label: str, slice_data: SliceData | None = None) -> bool:
        for item in self._items:
            if item.id == item_id:
                self.push_slice_snapshot(item.series_uid, item.slice_index)
                item.label = label
                if slice_data is not None:
                    evaluate_measurement(item, slice_data)
                elif item.kind == MeasurementKind.ARROW:
                    item.summary_text = label or "Note"
                return True
        return False

    def update_color(self, item_id: str, color: str) -> bool:
        for item in self._items:
            if item.id == item_id:
                self.push_slice_snapshot(item.series_uid, item.slice_index)
                item.color = color
                return True
        return False

    def delete(self, item_id: str) -> bool:
        for i, item in enumerate(self._items):
            if item.id == item_id:
                self.push_slice_snapshot(item.series_uid, item.slice_index)
                self._items.pop(i)
                return True
        return False

    def clear_series(self, series_uid: str | None = None) -> None:
        if not self._items:
            return
        affected_keys = {
            (m.series_uid, m.slice_index)
            for m in self._items
            if series_uid is None or m.series_uid == series_uid
        }
        for s_uid, s_idx in affected_keys:
            self.push_slice_snapshot(s_uid, s_idx)
        if series_uid is None:
            self._items.clear()
        else:
            self._items = [m for m in self._items if m.series_uid != series_uid]

    def get_for_slice(self, series_uid: str, slice_index: int) -> list[MeasurementItem]:
        return [
            m
            for m in self._items
            if m.series_uid == series_uid and m.slice_index == slice_index and m.visible
        ]

    def get_annotated_slices(self, series_uid: str) -> dict[int, list[str]]:
        """Return mapping of slice_index -> ordered unique annotation colors for a series."""
        result: dict[int, list[str]] = {}
        for m in self._items:
            if m.series_uid == series_uid and m.visible:
                cols = result.setdefault(m.slice_index, [])
                if m.color not in cols:
                    cols.append(m.color)
        return result

    def _resolve_key(
        self, series_uid: str | None = None, slice_index: int | None = None
    ) -> tuple[str, int] | None:
        if series_uid is not None and slice_index is not None:
            return (series_uid, slice_index)
        return self._last_slice_key

    def can_undo(self, series_uid: str | None = None, slice_index: int | None = None) -> bool:
        key = self._resolve_key(series_uid, slice_index)
        return bool(key is not None and self._slice_undo.get(key))

    def can_redo(self, series_uid: str | None = None, slice_index: int | None = None) -> bool:
        key = self._resolve_key(series_uid, slice_index)
        return bool(key is not None and self._slice_redo.get(key))

    def undo(self, series_uid: str | None = None, slice_index: int | None = None) -> bool:
        key = self._resolve_key(series_uid, slice_index)
        if key is None:
            return False
        stack = self._slice_undo.get(key)
        if not stack:
            return False
        redo_stack = self._slice_redo.setdefault(key, [])
        redo_stack.append(self._slice_snapshot(*key))
        if len(redo_stack) > self._history_depth:
            del redo_stack[: len(redo_stack) - self._history_depth]
        prev_snapshot = stack.pop()
        self._restore_slice_snapshot(key[0], key[1], prev_snapshot)
        self._last_slice_key = key
        return True

    def redo(self, series_uid: str | None = None, slice_index: int | None = None) -> bool:
        key = self._resolve_key(series_uid, slice_index)
        if key is None:
            return False
        stack = self._slice_redo.get(key)
        if not stack:
            return False
        undo_stack = self._slice_undo.setdefault(key, [])
        undo_stack.append(self._slice_snapshot(*key))
        if len(undo_stack) > self._history_depth:
            del undo_stack[: len(undo_stack) - self._history_depth]
        next_snapshot = stack.pop()
        self._restore_slice_snapshot(key[0], key[1], next_snapshot)
        self._last_slice_key = key
        return True

    def export_json(self, path: str | Path | None = None) -> str:
        payload = [m.to_dict() for m in self._items]
        text = json.dumps(payload, indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def export_csv(self, path: str | Path | None = None) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["ID", "Type", "SeriesUID", "Slice", "Label", "Summary", "MetricsJSON"])
        for m in self._items:
            writer.writerow([
                m.id,
                m.kind.value,
                m.series_uid,
                m.slice_index + 1,
                m.label,
                m.summary_text.replace("\n", " | "),
                json.dumps({k: round(float(v), 4) for k, v in m.metrics.items()}),
            ])
        text = buf.getvalue()
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text
