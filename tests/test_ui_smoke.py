"""Headless Qt6 GUI smoke tests verifying zero crashes across all layouts, tools, and ML workflows."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from neuroview.core.measurements import MeasurementKind
from neuroview.core.sample_generator import generate_sample_philips_study
from neuroview.ui.main_window import MainWindow
from neuroview.ui.viewport_2d import ViewerTool


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_mainwindow_end_to_end_zero_crash(tmp_path: Path) -> None:
    app = _get_app()
    study_dir = generate_sample_philips_study(tmp_path / "philips_study")

    win = MainWindow()
    win.show()
    app.processEvents()

    # Load study synchronously for deterministic CI testing
    win.load_paths([study_dir], synchronous=True)
    app.processEvents()
    assert len(win.series_by_uid) == 3
    assert win.active_viewport.series is not None

    # Exercise all 2D layouts + localizer lines
    for mode in ("1x1", "1x2", "2x2"):
        win.set_layout_mode(mode)
        app.processEvents()

    # Add sample measurements on active slice and verify panel updates
    vp = win.active_viewport
    assert vp.series is not None and vp.current_slice is not None
    win.measurement_store.create(
        MeasurementKind.LENGTH, vp.series.series_instance_uid, vp.slice_index, [(80.0, 90.0), (165.0, 120.0)], vp.current_slice
    )
    win.measurement_store.create(
        MeasurementKind.ELLIPSE, vp.series.series_instance_uid, vp.slice_index, [(100.0, 100.0), (150.0, 145.0)], vp.current_slice
    )
    win._on_measurements_updated()
    assert win.measurements_panel.table.rowCount() == 2

    # Exercise tools, transforms, themes, and sidebar panels
    for tool in ViewerTool:
        win.set_active_tool(tool)
    win.invert_active_view()
    win.invert_active_view()
    win.active_viewport.rotate_90(True)
    win.reset_active_view()
    for panel_idx in range(5):
        win._open_sidebar_panel(panel_idx)
        app.processEvents()

    # Run ML preprocessing & focal lesion detection on FLAIR series
    flair = next(s for s in win.series_by_uid.values() if "FLAIR" in s.series_description)
    win._load_series_into_active_viewport(flair)
    win._set_ml_processors(["bias_field", "clahe"])
    win.run_ml_detector("hyperintense_lesion", 0.55, full_volume=False)
    app.processEvents()
    assert win._last_detection is not None
    assert len(win._last_detection.findings) >= 1

    # Switch to synchronized 2x2 MPR + 3D Volume mode
    win.set_layout_mode("mpr3d")
    app.processEvents()
    assert win.mpr_workspace.volume is not None
    win.mpr_workspace.set_3d_options(mode="Shaded Surface", threshold=0.30, colormap="Bone")
    app.processEvents()

    # Toggle light & dark theme
    win.toggle_theme()
    win.toggle_theme()

    # Grab rendered widget frame to verify painting succeeds cleanly
    pm = win.grab()
    assert pm.width() > 0 and pm.height() > 0

    win.close()
    app.processEvents()
