"""Interactive Quantitative Analysis Dialog — 1D Intensity Line Profile & ROI Histogram / SNR."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from neuroview.core.measurements import (
    MeasurementItem,
    MeasurementKind,
    extract_roi_values,
    sample_line_profile,
)
from neuroview.core.models import SliceData


class _ChartCanvas(QWidget):
    """Crisp anti-aliased QPainter chart for either a 1D Line Profile or a 64-bin ROI Histogram."""

    def __init__(
        self,
        mode: str,  # "profile" or "histogram"
        xs: np.ndarray,
        ys: np.ndarray,
        x_label: str,
        y_label: str,
        accent: str = "#00E5FF",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self._xs = xs
        self._ys = ys
        self._x_label = x_label
        self._y_label = y_label
        self._accent = QColor(accent)
        self.setMinimumSize(520, 260)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#14161A"))

        pad_l, pad_r, pad_t, pad_b = 58.0, 20.0, 20.0, 38.0
        plot = QRectF(
            pad_l,
            pad_t,
            max(self.width() - pad_l - pad_r, 40.0),
            max(self.height() - pad_t - pad_b, 40.0),
        )

        # Subtle gridlines
        painter.setPen(QPen(QColor("#2A2E35"), 1.0))
        for i in range(5):
            gy = plot.top() + plot.height() * (i / 4.0)
            painter.drawLine(QPointF(plot.left(), gy), QPointF(plot.right(), gy))
            gx = plot.left() + plot.width() * (i / 4.0)
            painter.drawLine(QPointF(gx, plot.top()), QPointF(gx, plot.bottom()))

        if self._xs.size == 0 or self._ys.size == 0:
            painter.setPen(QColor("#888888"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "No data available for this selection")
            return

        x_min, x_max = float(np.min(self._xs)), float(np.max(self._xs))
        y_min, y_max = float(np.min(self._ys)), float(np.max(self._ys))
        if self._mode == "histogram":
            y_min = 0.0
        if x_max <= x_min + 1e-6:
            x_max = x_min + 1.0
        if y_max <= y_min + 1e-6:
            y_max = y_min + 1.0

        def to_px(xv: float, yv: float) -> QPointF:
            px = plot.left() + ((xv - x_min) / (x_max - x_min)) * plot.width()
            py = plot.bottom() - ((yv - y_min) / (y_max - y_min)) * plot.height()
            return QPointF(px, py)

        if self._mode == "histogram":
            n = len(self._ys)
            bar_w = max(plot.width() / max(n, 1) - 1.0, 1.5)
            fill_col = QColor(self._accent.red(), self._accent.green(), self._accent.blue(), 175)
            painter.setBrush(fill_col)
            painter.setPen(QPen(self._accent, 0.8))
            for i in range(n):
                p_top = to_px(float(self._xs[i]), float(self._ys[i]))
                rect = QRectF(p_top.x() - bar_w * 0.5, p_top.y(), bar_w, plot.bottom() - p_top.y())
                painter.drawRect(rect)
        else:
            path = QPainterPath()
            fill_path = QPainterPath()
            first_pt = to_px(float(self._xs[0]), float(self._ys[0]))
            path.moveTo(first_pt)
            fill_path.moveTo(QPointF(first_pt.x(), plot.bottom()))
            fill_path.lineTo(first_pt)
            for i in range(1, len(self._xs)):
                pt = to_px(float(self._xs[i]), float(self._ys[i]))
                path.lineTo(pt)
                fill_path.lineTo(pt)
            fill_path.lineTo(QPointF(to_px(float(self._xs[-1]), float(self._ys[-1])).x(), plot.bottom()))
            fill_path.closeSubpath()
            painter.fillPath(fill_path, QColor(self._accent.red(), self._accent.green(), self._accent.blue(), 42))
            painter.setPen(QPen(self._accent, 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        # Axes & tick labels
        painter.setPen(QPen(QColor("#5C6370"), 1.2))
        painter.drawRect(plot)
        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor("#ABB2BF"))
        for i in range(5):
            yv = y_max - (y_max - y_min) * (i / 4.0)
            gy = plot.top() + plot.height() * (i / 4.0)
            painter.drawText(QRectF(4, gy - 8, pad_l - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{yv:.0f}")
            xv = x_min + (x_max - x_min) * (i / 4.0)
            gx = plot.left() + plot.width() * (i / 4.0)
            painter.drawText(QRectF(gx - 28, plot.bottom() + 4, 56, 14), Qt.AlignmentFlag.AlignCenter, f"{xv:.1f}")

        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.setPen(QColor("#D4D4D4"))
        painter.drawText(QRectF(plot.left(), plot.bottom() + 18, plot.width(), 18), Qt.AlignmentFlag.AlignCenter, self._x_label)


class IntensityAnalysisDialog(QDialog):
    """Modal chart dialog showing calibrated 1D Line Profile or ROI Histogram + SNR statistics."""

    def __init__(self, item: MeasurementItem, slice_data: SliceData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Quantitative Intensity Analysis — {item.kind.value.replace('_', ' ').title()}")
        self.resize(620, 390)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        if item.kind in (MeasurementKind.LENGTH, MeasurementKind.BIDIRECTIONAL, MeasurementKind.ARROW) and len(item.points) >= 2:
            dists, vals = sample_line_profile(slice_data, item.points[0], item.points[1], num_samples=160)
            mean_v, std_v = float(np.mean(vals)), float(np.std(vals))
            min_v, max_v = float(np.min(vals)), float(np.max(vals))
            snr = mean_v / max(std_v, 1e-4)
            title = QLabel(f"1D Intensity Line Profile  ({item.label or item.summary_text.replace(chr(10), ' · ')})")
            title.setStyleSheet("font-size: 13px; font-weight: 700; color: #4FC1FF;")
            stats = QLabel(
                f"Length: {float(dists[-1]):.1f} mm   |   Mean: {mean_v:.1f}   |   SD: {std_v:.1f}   |   "
                f"Min: {min_v:.1f}   |   Max: {max_v:.1f}   |   SNR: {snr:.2f}"
            )
            chart = _ChartCanvas("profile", dists, vals, "Distance along line (mm)", "Signal / HU", item.color, self)
        else:
            vals = extract_roi_values(item, slice_data)
            if vals.size > 0:
                counts, edges = np.histogram(vals, bins=48)
                centers = 0.5 * (edges[:-1] + edges[1:])
                mean_v, med_v, std_v = float(np.mean(vals)), float(np.median(vals)), float(np.std(vals))
                min_v, max_v = float(np.min(vals)), float(np.max(vals))
                snr = mean_v / max(std_v, 1e-4)
                area_cm2 = item.metrics.get("area_cm2", 0.0)
                stats_txt = (
                    f"Area: {area_cm2:.2f} cm² ({vals.size} px)   |   Mean: {mean_v:.1f}   |   Median: {med_v:.1f}   |   "
                    f"SD: {std_v:.1f}   |   Min/Max: {min_v:.0f}/{max_v:.0f}   |   SNR: {snr:.2f}"
                )
            else:
                centers = np.array([], dtype=np.float32)
                counts = np.array([], dtype=np.float32)
                stats_txt = "Select a Length, Bidirectional, Ellipse, Rectangle, or Polygon annotation to analyze."
            title = QLabel(f"ROI Intensity Histogram & SNR  ({item.label or item.kind.value.title()})")
            title.setStyleSheet("font-size: 13px; font-weight: 700; color: #4FC1FF;")
            stats = QLabel(stats_txt)
            chart = _ChartCanvas("histogram", centers, counts.astype(np.float32), "Pixel Intensity / HU", "Pixel Count", item.color, self)

        stats.setWordWrap(True)
        stats.setStyleSheet("font-size: 11px; padding: 4px 6px; border: 1px solid #3E3E42; border-radius: 4px;")

        layout.addWidget(title)
        layout.addWidget(stats)
        layout.addWidget(chart, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
