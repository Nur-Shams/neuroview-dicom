"""Headless Qt6 GUI smoke tests verifying all layouts, tools, settings, per-slice undo, and ML workflows."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from nuroview.core.measurements import MeasurementKind
from nuroview.core.sample_generator import generate_sample_philips_study
from nuroview.ui.main_window import MainWindow
from nuroview.ui.panels.activity_bar import ActivityBar
from nuroview.ui.viewport_2d import ViewerTool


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

    # Verify nuroView branding, multi-size taskbar icon, and frameless unified title/menu bar
    from PySide6.QtCore import Qt

    assert "nuroView" in win.windowTitle()
    assert not win.windowIcon().isNull()
    assert bool(win.windowFlags() & Qt.WindowType.FramelessWindowHint)
    assert win.menuWidget() is win.title_bar
    assert win.title_bar.min_btn.isVisible()
    assert win.title_bar.max_btn.isVisible()
    assert win.title_bar.close_btn.isVisible()
    assert win.title_bar.close_btn.x() > win.title_bar.menu_bar.x()

    # Default tool is Selection Cursor, toolbar has no Open/Demo/Command icons, icon size is +10% (20x20)
    assert win.active_viewport.active_tool == ViewerTool.SELECT
    assert win.main_toolbar.iconSize().width() == 20
    tb_actions = win.main_toolbar.actions()
    assert win.act_open_folder not in tb_actions
    assert win.act_demo not in tb_actions
    assert not hasattr(win, "bottom_panel")
    assert not hasattr(win, "open_command_palette")

    # Toggle tool ON and click again to deactivate back to Selection Cursor
    win._toggle_tool(ViewerTool.LENGTH)
    assert win.active_viewport.active_tool == ViewerTool.LENGTH
    win._toggle_tool(ViewerTool.LENGTH)
    assert win.active_viewport.active_tool == ViewerTool.SELECT

    # Load study synchronously for deterministic CI testing
    win.load_paths([study_dir], synchronous=True)
    app.processEvents()
    assert len(win.series_by_uid) == 3
    assert win.active_viewport.series is not None

    # Exercise all 2D layouts + localizer lines
    for mode in ("1x1", "1x2", "2x2"):
        win.set_layout_mode(mode)
        app.processEvents()

    # Add sample measurements on two different slices and verify per-slice undo/redo & selection/edit/delete
    vp = win.active_viewport
    assert vp.series is not None and vp.current_slice is not None
    s_uid = vp.series.series_instance_uid
    idx_a = vp.slice_index
    m1 = win.measurement_store.create(
        MeasurementKind.LENGTH, s_uid, idx_a, [(80.0, 90.0), (165.0, 120.0)], vp.current_slice
    )
    m2 = win.measurement_store.create(
        MeasurementKind.ELLIPSE, s_uid, idx_a, [(100.0, 100.0), (150.0, 145.0)], vp.current_slice
    )
    win._on_measurements_updated()
    assert win.measurements_panel.table.rowCount() == 2

    # Annotate another slice and confirm slice-specific undo does not touch it
    idx_b = (idx_a + 2) % vp.series.num_slices
    vp.set_slice_index(idx_b)
    assert vp.current_slice is not None
    win.measurement_store.create(
        MeasurementKind.RECTANGLE, s_uid, idx_b, [(70.0, 70.0), (120.0, 120.0)], vp.current_slice
    )
    win._on_measurements_updated()
    vp.set_slice_index(idx_a)
    win.undo_measurement()
    assert len(win.measurement_store.get_for_slice(s_uid, idx_a)) == 1
    assert len(win.measurement_store.get_for_slice(s_uid, idx_b)) == 1
    win.redo_measurement()
    assert len(win.measurement_store.get_for_slice(s_uid, idx_a)) == 2

    # Select, edit label, and delete an annotation directly
    vp.set_selected_measurement(m1.id)
    win._edit_measurement_label(m1.id, "Midline")
    assert "Midline" in win.measurement_store.get_by_id(m1.id).summary_text  # type: ignore[union-attr]
    assert vp.delete_selected_measurement() is True
    assert win.measurement_store.get_by_id(m1.id) is None
    assert win.measurement_store.get_by_id(m2.id) is not None

    # Exercise tools, transforms, and all 6 sidebar panels including Settings
    for tool in ViewerTool:
        win.set_active_tool(tool)
    win.set_active_tool(ViewerTool.SELECT)
    win.invert_active_view()
    win.invert_active_view()
    win.active_viewport.rotate_90(True)
    win.reset_active_view()
    for panel_idx in range(7):
        win._open_sidebar_panel(panel_idx)
        app.processEvents()

    # Exercise Documentation & Report tab: bookmark slice, add comment, export PDF & DOCX
    win._open_sidebar_panel(ActivityBar.REPORT_INDEX)
    win._bookmark_current_slice_for_report()
    win.report_panel.slice_note_edit.setPlainText("Focal hyperintense lesion noted for clinical follow-up.")
    app.processEvents()
    assert win.report_panel.slices_table.rowCount() >= 1
    pdf_out = win.export_report_pdf(tmp_path / "smoke_report.pdf")
    docx_out = win.export_report_docx(tmp_path / "smoke_report.docx")
    assert pdf_out is not None and pdf_out.exists() and pdf_out.read_bytes().startswith(b"%PDF-")
    assert docx_out is not None and docx_out.exists() and docx_out.stat().st_size > 2000

    # Exercise Synchronized Multi-Series Scrolling toggle
    win.set_sync_scroll(True)
    assert win._sync_scroll is True
    win.set_sync_scroll(False)

    # Exercise Settings panel controls (dynamic guides, history depth, theme)
    win._open_sidebar_panel(ActivityBar.SETTINGS_INDEX)
    win.settings_panel.dynamic_guides_cb.setChecked(False)
    assert win.active_viewport.show_dynamic_guides is False
    win.settings_panel.dynamic_guides_cb.setChecked(True)
    assert win.active_viewport.show_dynamic_guides is True
    win.settings_panel.history_depth_spin.setValue(25)
    assert win.measurement_store.history_depth == 25

    # Verify ML preprocessing parameter sub-panels expand when checked & Cine stops when Run Slice is applied
    flair = next(s for s in win.series_by_uid.values() if "FLAIR" in s.series_description)
    win._load_series_into_active_viewport(flair)
    win._open_sidebar_panel(3)
    win.ml_panel._proc_checks["bias_field"].setChecked(True)
    win.ml_panel._proc_checks["clahe"].setChecked(True)
    app.processEvents()
    assert win.ml_panel._proc_param_boxes["bias_field"].isVisible()
    assert win.ml_panel._proc_param_boxes["clahe"].isVisible()
    assert not win.ml_panel._proc_param_boxes["denoise"].isVisible()
    win.ml_panel.set_processor_param("clahe", "strength", 0.70)
    assert abs(win._processor_params["clahe"]["strength"] - 0.70) < 1e-3

    # Start Cine Play, then run ML Slice detector -> Cine MUST stop so ML tab doesn't animate
    win._set_cine_playing(True)
    assert win._cine_timer.isActive()
    win.run_ml_detector("hyperintense_lesion", 0.55, full_volume=False)
    app.processEvents()
    assert not win._cine_timer.isActive()
    assert not win.explorer_panel.play_btn.isChecked()
    assert win._last_detection is not None
    assert len(win._last_detection.findings) >= 1

    # Switch to synchronized 2x2 MPR + 3D Volume mode
    win.set_layout_mode("mpr3d")
    app.processEvents()
    assert win.mpr_workspace.volume is not None
    win.mpr_workspace.set_3d_options(mode="Shaded Surface", threshold=0.30, colormap="Bone")
    app.processEvents()

    # Toggle light & dark theme via Settings panel
    win.settings_panel.theme_combo.setCurrentIndex(1)
    assert not win._dark_theme
    win.settings_panel.theme_combo.setCurrentIndex(0)
    assert win._dark_theme

    # Grab rendered widget frame to verify painting succeeds cleanly
    pm = win.grab()
    assert pm.width() > 0 and pm.height() > 0

    win.close()
    app.processEvents()
