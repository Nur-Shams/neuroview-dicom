"""Tests for calibrated measurements, ROI statistics, undo/redo, and CSV/JSON export."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from neuroview.core.measurements import MeasurementKind, MeasurementStore
from neuroview.core.models import SliceData


def _make_dummy_slice() -> SliceData:
    arr = np.full((100, 100), 500.0, dtype=np.float32)
    arr[20:40, 20:40] = 1000.0
    return SliceData(
        sop_instance_uid="SOP-1",
        file_path="dummy.dcm",
        frame_index=0,
        instance_number=1,
        pixel_array=arr,
        pixel_spacing=(0.5, 0.5),  # 0.5 mm per pixel
    )


def test_measurements_math_undo_redo_and_export(tmp_path: Path) -> None:
    sl = _make_dummy_slice()
    store = MeasurementStore()

    # Length: 20 px at 0.5 mm/px = 10.0 mm
    m_len = store.create(MeasurementKind.LENGTH, "SER-1", 0, [(10.0, 10.0), (30.0, 10.0)], sl)
    assert math.isclose(m_len.metrics["length_mm"], 10.0, abs_tol=1e-3)

    # 90-degree Angle
    m_ang = store.create(MeasurementKind.ANGLE, "SER-1", 0, [(10.0, 0.0), (0.0, 0.0), (0.0, 10.0)], sl)
    assert math.isclose(m_ang.metrics["angle_deg"], 90.0, abs_tol=1e-2)

    # 45-degree Cobb Angle
    m_cobb = store.create(
        MeasurementKind.COBB_ANGLE,
        "SER-1",
        0,
        [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 20.0)],
        sl,
    )
    assert math.isclose(m_cobb.metrics["cobb_angle_deg"], 45.0, abs_tol=1e-2)

    # Rectangle ROI inside uniform 1000.0 block
    m_rect = store.create(MeasurementKind.RECTANGLE, "SER-1", 0, [(22.0, 22.0), (32.0, 32.0)], sl)
    assert math.isclose(m_rect.metrics["mean"], 1000.0, abs_tol=1e-3)
    assert m_rect.metrics["area_mm2"] > 20.0

    # Ellipse & Polygon ROIs + Probe
    m_ell = store.create(MeasurementKind.ELLIPSE, "SER-1", 0, [(21.0, 21.0), (39.0, 39.0)], sl)
    assert math.isclose(m_ell.metrics["mean"], 1000.0, abs_tol=1e-3)

    m_poly = store.create(
        MeasurementKind.POLYGON, "SER-1", 0, [(22.0, 22.0), (38.0, 22.0), (38.0, 38.0), (22.0, 38.0)], sl
    )
    assert math.isclose(m_poly.metrics["mean"], 1000.0, abs_tol=1e-3)

    m_probe = store.create(MeasurementKind.PROBE, "SER-1", 0, [(25.0, 25.0)], sl)
    assert math.isclose(m_probe.metrics["value"], 1000.0, abs_tol=1e-3)

    # Undo & Redo
    assert len(store.items) == 7
    assert store.undo() is True
    assert len(store.items) == 6
    assert store.redo() is True
    assert len(store.items) == 7

    # Export CSV & JSON
    csv_path = tmp_path / "m.csv"
    json_path = tmp_path / "m.json"
    store.export_csv(csv_path)
    store.export_json(json_path)
    assert csv_path.exists() and "length" in csv_path.read_text(encoding="utf-8")
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed) == 7
