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


def test_per_slice_history_depth_and_slice_markers() -> None:
    sl = _make_dummy_slice()
    store = MeasurementStore(history_depth=2)

    # Create annotations on slice 0 and slice 3
    m0_a = store.create(MeasurementKind.LENGTH, "SER-1", 0, [(5.0, 5.0), (25.0, 5.0)], sl, color="#00E5FF")
    m0_b = store.create(MeasurementKind.ELLIPSE, "SER-1", 0, [(20.0, 20.0), (40.0, 40.0)], sl, color="#26C6DA")
    m0_c = store.create(MeasurementKind.PROBE, "SER-1", 0, [(25.0, 25.0)], sl, color="#00E676")
    m3_a = store.create(MeasurementKind.ARROW, "SER-1", 3, [(10.0, 10.0), (30.0, 30.0)], sl, label="Focus", color="#FFD600")

    # Annotated slice marker query returns color lists per slice
    markers = store.get_annotated_slices("SER-1")
    assert markers[0] == ["#00E5FF", "#26C6DA", "#00E676"]
    assert markers[3] == ["#FFD600"]

    # History depth = 2: slice 0 can undo at most 2 times without affecting slice 3
    assert store.undo("SER-1", 0) is True
    assert len(store.get_for_slice("SER-1", 0)) == 2
    assert len(store.get_for_slice("SER-1", 3)) == 1
    assert store.undo("SER-1", 0) is True
    assert len(store.get_for_slice("SER-1", 0)) == 1
    assert store.undo("SER-1", 0) is False  # capped at history_depth=2
    assert store.redo("SER-1", 0) is True
    assert len(store.get_for_slice("SER-1", 0)) == 2

    # Slice 3 undo/redo is completely independent
    assert store.undo("SER-1", 3) is True
    assert len(store.get_for_slice("SER-1", 3)) == 0
    assert len(store.get_for_slice("SER-1", 0)) == 2
    assert store.redo("SER-1", 3) is True
    assert len(store.get_for_slice("SER-1", 3)) == 1

    # Editing label & color works and is undoable per slice
    assert store.update_label(m0_a.id, "Lesion Diameter", sl) is True
    assert "Lesion Diameter" in store.get_by_id(m0_a.id).summary_text  # type: ignore[union-attr]
    assert store.update_color(m3_a.id, "#FF5252") is True
    assert store.get_annotated_slices("SER-1")[3] == ["#FF5252"]
    assert store.undo("SER-1", 3) is True
    assert store.get_annotated_slices("SER-1")[3] == ["#FFD600"]

    # Shrinking history_depth trims stacks cleanly
    store.set_history_depth(1)
    assert store.history_depth == 1

