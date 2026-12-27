"""NeuroView DICOM MainWindow — VS Code-inspired Qt6 Medical Imaging & ML Workstation."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from neuroview import __app_name__, __version__
from neuroview.core.dicom_loader import load_dicom_paths
from neuroview.core.measurements import MeasurementStore
from neuroview.core.models import PatientRecord, SeriesData
from neuroview.core.sample_generator import generate_sample_philips_study
from neuroview.core.windowing import WL_PRESETS
from neuroview.ml import create_default_registry
from neuroview.ml.base import DetectionOutput
from neuroview.ui.command_palette import CommandPaletteDialog, PaletteCommand
from neuroview.ui.icons import get_icon
from neuroview.ui.panels.activity_bar import ActivityBar
from neuroview.ui.panels.explorer_panel import ExplorerPanel
from neuroview.ui.panels.measurements_panel import MeasurementsPanel
from neuroview.ui.panels.ml_panel import MLStudioPanel
from neuroview.ui.panels.mpr_3d_panel import MPR3DPanel
from neuroview.ui.panels.tags_panel import TagsPanel
from neuroview.ui.theme import DARK_THEME_QSS, LIGHT_THEME_QSS
from neuroview.ui.viewport_2d import DicomViewport2D, ViewerTool
from neuroview.ui.viewport_mpr import MPR3DWorkspace

logger = logging.getLogger(__name__)


class _DicomLoadWorker(QObject):
    """Background worker loading DICOM files/folders without freezing the Qt UI thread."""

    progress = Signal(int, int, str)
    finished = Signal(list, list)  # (patients, warnings)
    failed = Signal(str)

    def __init__(self, paths: list[str | Path]) -> None:
        super().__init__()
        self._paths = paths

    def run(self) -> None:
        try:
            patients, warnings = load_dicom_paths(
                self._paths,
                progress_cb=lambda cur, tot, name: self.progress.emit(cur, tot, name),
            )
            self.finished.emit(patients, warnings)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Main VS Code-style DICOM Viewer & ML Detection Workstation."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} v{__version__}")
        self.resize(1460, 880)
        self.setAcceptDrops(True)

        # Core state
        self.patients: list[PatientRecord] = []
        self.series_by_uid: dict[str, SeriesData] = {}
        self.measurement_store = MeasurementStore()
        self.ml_registry = create_default_registry()
        self._enabled_processor_ids: list[str] = []
        self._last_detection: DetectionOutput | None = None
        self._dark_theme: bool = True
        self._current_layout: str = "1x1"
        self._localizer_mode: str = "current"
        self._load_thread: QThread | None = None
        self._load_worker: _DicomLoadWorker | None = None
        self._demo_dir: Path | None = None

        # Cine playback timer
        self._cine_timer = QTimer(self)
        self._cine_timer.setInterval(100)  # 10 fps default
        self._cine_timer.timeout.connect(self._on_cine_tick)

        # Build UI shell
        self._build_central_workspace()
        self._build_menus_and_toolbar()
        self._build_status_bar()
        self._connect_signals()
        self._apply_theme(dark=True)

        self.log("NeuroView DICOM initialized. Drop a DICOM folder, press Ctrl+O, or click 'Philips Demo'.")

    # ------------------------------------------------------------------
    # UI Construction (VS Code Layout)
    # ------------------------------------------------------------------
    def _build_central_workspace(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        root_h = QHBoxLayout(root)
        root_h.setContentsMargins(0, 0, 0, 0)
        root_h.setSpacing(0)

        # 1. Far-left VS Code Activity Bar
        self.activity_bar = ActivityBar(self)
        root_h.addWidget(self.activity_bar)

        # 2. Horizontal splitter: Left Sidebar | Right (Viewports + Collapsible Bottom Panel)
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setHandleWidth(2)
        root_h.addWidget(self.main_splitter, 1)

        # Left Collapsible Sidebar Stack
        self.sidebar_container = QWidget(self)
        self.sidebar_container.setObjectName("SideBar")
        self.sidebar_container.setMinimumWidth(245)
        self.sidebar_container.setMaximumWidth(440)
        sb_layout = QVBoxLayout(self.sidebar_container)
        sb_layout.setContentsMargins(0, 0, 0, 0)
        sb_layout.setSpacing(0)

        self.sidebar_stack = QStackedWidget(self.sidebar_container)
        self.explorer_panel = ExplorerPanel(self.sidebar_stack)
        self.measurements_panel = MeasurementsPanel(self.measurement_store, self.sidebar_stack)
        self.mpr_panel = MPR3DPanel(self.sidebar_stack)
        self.ml_panel = MLStudioPanel(self.ml_registry, self.sidebar_stack)
        self.tags_panel = TagsPanel(compact=False, parent=self.sidebar_stack)

        self.sidebar_stack.addWidget(self.explorer_panel)      # 0
        self.sidebar_stack.addWidget(self.measurements_panel)  # 1
        self.sidebar_stack.addWidget(self.mpr_panel)           # 2
        self.sidebar_stack.addWidget(self.ml_panel)            # 3
        self.sidebar_stack.addWidget(self.tags_panel)          # 4
        sb_layout.addWidget(self.sidebar_stack)
        self.main_splitter.addWidget(self.sidebar_container)

        # Right vertical splitter: Editor/Viewport Area | Collapsible Bottom Panel
        self.right_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.right_splitter.setHandleWidth(2)
        self.main_splitter.addWidget(self.right_splitter)

        # Central Viewport Stack: Page 0 = 2D Grid (1x1 / 1x2 / 2x2), Page 1 = MPR + 3D
        self.viewport_stack = QStackedWidget(self)
        self.grid_container = QWidget(self)
        self.grid_layout = QGridLayout(self.grid_container)
        self.grid_layout.setContentsMargins(2, 2, 2, 2)
        self.grid_layout.setSpacing(3)

        self.viewports: list[DicomViewport2D] = [
            DicomViewport2D(self.measurement_store, viewport_index=i, parent=self.grid_container)
            for i in range(4)
        ]
        self.active_viewport: DicomViewport2D = self.viewports[0]
        self.active_viewport.set_active_highlight(True)

        self.mpr_workspace = MPR3DWorkspace(self)

        self.viewport_stack.addWidget(self.grid_container)  # 0
        self.viewport_stack.addWidget(self.mpr_workspace)   # 1
        self.right_splitter.addWidget(self.viewport_stack)

        # Collapsible VS Code Bottom Panel (Activity Log & Quick DICOM Tags)
        self.bottom_panel = QTabWidget(self)
        self.bottom_panel.setObjectName("BottomPanel")
        self.bottom_panel.setMinimumHeight(130)
        self.log_console = QPlainTextEdit(self)
        self.log_console.setReadOnly(True)
        self.log_console.setStyleSheet(
            "QPlainTextEdit { background: #1A1A1C; color: #A9B7C6; font-family: Consolas, monospace; "
            "font-size: 11px; border: none; padding: 4px; }"
        )
        self.bottom_tags = TagsPanel(compact=True, parent=self)
        self.bottom_panel.addTab(self.log_console, "Output / Activity Log")
        self.bottom_panel.addTab(self.bottom_tags, "DICOM Tags (Quick)")
        self.bottom_panel.setVisible(False)  # Clean spacious default; toggle with Ctrl+`
        self.right_splitter.addWidget(self.bottom_panel)

        self.main_splitter.setSizes([285, 1120])
        self.right_splitter.setSizes([720, 180])
        self._apply_grid_layout("1x1")

    def _build_menus_and_toolbar(self) -> None:
        # --- Menu Bar ---
        mb = self.menuBar()

        file_menu = mb.addMenu("&File")
        self.act_open_folder = file_menu.addAction(get_icon("folder"), "Open DICOM Folder...", self.open_dicom_folder)
        self.act_open_folder.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open_files = file_menu.addAction(get_icon("file"), "Open DICOM Files...", self.open_dicom_files)
        self.act_open_files.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_demo = file_menu.addAction(
            get_icon("sparkle_demo", "#FFD600"), "Load Philips 3T Demo Study", self.load_philips_demo
        )
        file_menu.addSeparator()
        self.act_snapshot = file_menu.addAction(get_icon("camera"), "Export Viewport Snapshot (PNG)...", self.export_snapshot)
        self.act_export_csv = file_menu.addAction("Export Measurements (CSV)...", self.export_measurements_csv)
        self.act_export_json = file_menu.addAction("Export Measurements (JSON)...", self.export_measurements_json)
        file_menu.addSeparator()
        file_menu.addAction("Exit", self.close, QKeySequence("Ctrl+Q"))

        view_menu = mb.addMenu("&View")
        self.act_cmd_palette = view_menu.addAction(
            get_icon("command"), "Command Palette...", self.open_command_palette, QKeySequence("Ctrl+Shift+P")
        )
        view_menu.addSeparator()
        view_menu.addAction("Layout: 1×1 Single", lambda: self.set_layout_mode("1x1"), QKeySequence("Alt+1"))
        view_menu.addAction("Layout: 1×2 Dual", lambda: self.set_layout_mode("1x2"), QKeySequence("Alt+2"))
        view_menu.addAction("Layout: 2×2 Quad", lambda: self.set_layout_mode("2x2"), QKeySequence("Alt+3"))
        view_menu.addAction("Layout: 3D + MPR", lambda: self.set_layout_mode("mpr3d"), QKeySequence("Alt+4"))
        view_menu.addSeparator()
        self.act_toggle_sidebar = view_menu.addAction("Toggle Sidebar", self.toggle_sidebar, QKeySequence("Ctrl+B"))
        self.act_toggle_bottom = view_menu.addAction(
            "Toggle Bottom Panel (Log / Tags)", self.toggle_bottom_panel, QKeySequence("Ctrl+`")
        )
        self.act_toggle_overlays = view_menu.addAction("Toggle Clinical Overlays", self.toggle_overlays, QKeySequence("O"))
        self.act_toggle_overlays.setCheckable(True)
        self.act_toggle_overlays.setChecked(True)
        view_menu.addAction("Toggle Dark / Light Theme", self.toggle_theme)

        tools_menu = mb.addMenu("&Tools")
        self.act_undo = tools_menu.addAction(get_icon("undo"), "Undo Measurement", self.undo_measurement, QKeySequence("Ctrl+Z"))
        self.act_redo = tools_menu.addAction(get_icon("redo"), "Redo Measurement", self.redo_measurement, QKeySequence("Ctrl+Y"))
        tools_menu.addSeparator()
        tools_menu.addAction("Auto Window/Level", self.auto_window_active, QKeySequence("A"))
        tools_menu.addAction("Reset View", self.reset_active_view, QKeySequence("R"))
        tools_menu.addAction("Invert Grayscale", self.invert_active_view, QKeySequence("I"))
        tools_menu.addAction("Play / Pause Cine", self.toggle_cine, QKeySequence("Space"))

        ml_menu = mb.addMenu("&ML / AI")
        ml_menu.addAction(get_icon("ml", "#CE93D8"), "Open ML Detection Studio", lambda: self._open_sidebar_panel(3))
        ml_menu.addAction(
            "Run Hyperintense Lesion Detector (Slice)",
            lambda: self.run_ml_detector("hyperintense_lesion", 0.55, full_volume=False),
        )
        ml_menu.addAction(
            "Run Hyperintense Lesion Detector (Full 3D Series)",
            lambda: self.run_ml_detector("hyperintense_lesion", 0.55, full_volume=True),
        )
        ml_menu.addAction(
            "Run Multi-Class Tissue Segmenter",
            lambda: self.run_ml_detector("tissue_segmenter", 0.50, full_volume=False),
        )
        ml_menu.addAction("Clear ML Overlays", self.clear_ml_detections)

        # --- Top Clinical Toolbar ---
        tb = QToolBar("Main Toolbar", self)
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        tb.addAction(self.act_open_folder)
        tb.addAction(self.act_demo)
        tb.addSeparator()

        # Layout buttons
        self._layout_actions: dict[str, QAction] = {}
        lay_group = QActionGroup(self)
        lay_group.setExclusive(True)
        for key, icon, tip in (
            ("1x1", "layout_1x1", "1×1 Single Viewport (Alt+1)"),
            ("1x2", "layout_1x2", "1×2 Dual Viewports with Localizer (Alt+2)"),
            ("2x2", "layout_2x2", "2×2 Quad Viewports (Alt+3)"),
            ("mpr3d", "mpr_3d", "Synchronized 3-Plane MPR + 3D Volume (Alt+4)"),
        ):
            act = QAction(get_icon(icon), tip, self)
            act.setCheckable(True)
            act.setToolTip(tip)
            act.triggered.connect(lambda _=False, k=key: self.set_layout_mode(k))
            lay_group.addAction(act)
            tb.addAction(act)
            self._layout_actions[key] = act
        self._layout_actions["1x1"].setChecked(True)
        tb.addSeparator()

        # Interactive Navigation & Measurement Tools
        self._tool_actions: dict[ViewerTool, QAction] = {}
        tool_group = QActionGroup(self)
        tool_group.setExclusive(True)
        tool_specs = [
            (ViewerTool.WINDOW_LEVEL, "wl", "Window / Level (W)  [also Right-Drag anytime]", "W"),
            (ViewerTool.SCROLL, "scroll", "Stack Scroll (S)  [also Mouse Wheel anytime]", "S"),
            (ViewerTool.PAN, "pan", "Pan (P)  [also Middle-Drag anytime]", "P"),
            (ViewerTool.ZOOM, "zoom", "Zoom (Z)  [also Ctrl+Wheel anytime]", "Z"),
            (ViewerTool.LOUPE, "loupe", "Magnifier Loupe (G)", "G"),
            (None, None, None, None),
            (ViewerTool.LENGTH, "length", "Linear Distance / Ruler (L)", "L"),
            (ViewerTool.ANGLE, "angle", "3-Point Angle", ""),
            (ViewerTool.COBB_ANGLE, "cobb", "4-Point Cobb Angle", ""),
            (ViewerTool.ELLIPSE, "ellipse", "Ellipse ROI (Area / Mean / SD)", "E"),
            (ViewerTool.RECTANGLE, "rect", "Rectangle ROI (Area / Mean / SD)", ""),
            (ViewerTool.POLYGON, "polygon", "Polygon / Freehand ROI (Double-click to close)", ""),
            (ViewerTool.PROBE, "probe", "Pixel Intensity Probe", ""),
            (ViewerTool.ARROW, "arrow", "Arrow & Text Annotation", ""),
        ]
        for tool, icon, tip, shortcut in tool_specs:
            if tool is None:
                tb.addSeparator()
                continue
            act = QAction(get_icon(icon), tip, self)
            act.setCheckable(True)
            act.setToolTip(tip)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            act.triggered.connect(lambda _=False, t=tool: self.set_active_tool(t))
            tool_group.addAction(act)
            tb.addAction(act)
            self._tool_actions[tool] = act
        self._tool_actions[ViewerTool.WINDOW_LEVEL].setChecked(True)
        tb.addSeparator()

        # Quick Image Transform & Utility Actions
        for icon, tip, slot in (
            ("rotate_l", "Rotate 90° Counter-Clockwise", lambda: self.active_viewport.rotate_90(False)),
            ("rotate_r", "Rotate 90° Clockwise", lambda: self.active_viewport.rotate_90(True)),
            ("flip_h", "Flip Horizontal", lambda: self.active_viewport.toggle_flip_h()),
            ("flip_v", "Flip Vertical", lambda: self.active_viewport.toggle_flip_v()),
            ("invert", "Invert Grayscale (I)", self.invert_active_view),
            ("reset", "Reset View (R)", self.reset_active_view),
            ("overlay", "Toggle Clinical Overlays (O)", self.toggle_overlays),
        ):
            act = QAction(get_icon(icon), tip, self)
            act.setToolTip(tip)
            act.triggered.connect(slot)
            tb.addAction(act)

        tb.addSeparator()
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addAction(self.act_snapshot)
        tb.addSeparator()

        act_ml_quick = QAction(get_icon("ml", "#CE93D8"), "ML Detection Studio", self)
        act_ml_quick.setToolTip("Open ML Processing & Detection Studio")
        act_ml_quick.triggered.connect(lambda: self._open_sidebar_panel(3))
        tb.addAction(act_ml_quick)

        act_pal = QAction(get_icon("command", "#4FC1FF"), "Command Palette (Ctrl+Shift+P)", self)
        act_pal.setToolTip("Command Palette (Ctrl+Shift+P)")
        act_pal.triggered.connect(self.open_command_palette)
        tb.addAction(act_pal)

    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.setStatusBar(sb)

        self.status_tool_lbl = QLabel("Tool: Window/Level")
        self.status_layout_lbl = QLabel("Layout: 1×1")
        self.status_cursor_lbl = QLabel("Ready")
        self.status_ml_lbl = QLabel("ML: Idle")

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setMaximumWidth(160)
        self.progress_bar.setMaximumHeight(14)
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet(
            "QProgressBar { background: #005A9E; border: 1px solid #4FC1FF; border-radius: 3px; color: #FFF; font-size: 9px; text-align: center; }"
            "QProgressBar::chunk { background: #4FC1FF; }"
        )

        sb.addWidget(self.status_tool_lbl)
        sb.addWidget(self.status_layout_lbl)
        sb.addWidget(self.progress_bar)
        sb.addPermanentWidget(self.status_cursor_lbl)
        sb.addPermanentWidget(self.status_ml_lbl)

    def _connect_signals(self) -> None:
        # Activity Bar
        self.activity_bar.panel_selected.connect(self._open_sidebar_panel)
        self.activity_bar.toggle_sidebar_requested.connect(self.toggle_sidebar)
        self.activity_bar.command_palette_requested.connect(self.open_command_palette)
        self.activity_bar.theme_toggle_requested.connect(self.toggle_theme)

        # Explorer Panel
        self.explorer_panel.open_folder_requested.connect(self.open_dicom_folder)
        self.explorer_panel.load_demo_requested.connect(self.load_philips_demo)
        self.explorer_panel.series_selected.connect(self._load_series_into_active_viewport)
        self.explorer_panel.series_open_in_next.connect(self._load_series_into_next_viewport)
        self.explorer_panel.preset_selected.connect(self._apply_wl_preset)
        self.explorer_panel.localizer_mode_changed.connect(self._set_localizer_mode)
        self.explorer_panel.cine_toggled.connect(self._set_cine_playing)
        self.explorer_panel.cine_fps_changed.connect(lambda fps: self._cine_timer.setInterval(max(15, int(1000 / max(fps, 1)))))

        # Measurements Panel
        self.measurements_panel.jump_to_measurement.connect(self._jump_to_series_slice)
        self.measurements_panel.delete_requested.connect(self._delete_measurement)
        self.measurements_panel.clear_all_requested.connect(self._clear_all_measurements)
        self.measurements_panel.export_csv_requested.connect(self.export_measurements_csv)
        self.measurements_panel.export_json_requested.connect(self.export_measurements_json)

        # MPR / 3D Panel
        self.mpr_panel.layout_changed.connect(self.set_layout_mode)
        self.mpr_panel.colormap_2d_changed.connect(self._set_2d_colormap)
        self.mpr_panel.slab_changed.connect(lambda t, m: self.mpr_workspace.set_mpr_options(slab_thickness=t, slab_mode=m))
        self.mpr_panel.render_3d_changed.connect(lambda m, th, cm: self.mpr_workspace.set_3d_options(mode=m, threshold=th, colormap=cm))
        self.mpr_workspace.status_message.connect(self.log)

        # ML Studio Panel
        self.ml_panel.processors_changed.connect(self._set_ml_processors)
        self.ml_panel.run_detector_slice.connect(lambda did, s: self.run_ml_detector(did, s, full_volume=False))
        self.ml_panel.run_detector_volume.connect(lambda did, s: self.run_ml_detector(did, s, full_volume=True))
        self.ml_panel.clear_detections_requested.connect(self.clear_ml_detections)
        self.ml_panel.overlay_opacity_changed.connect(self._set_ml_opacity)
        self.ml_panel.overlay_visibility_changed.connect(self._set_ml_visibility)
        self.ml_panel.jump_to_finding.connect(lambda idx: self.active_viewport.set_slice_index(idx))
        self.ml_panel.export_report_requested.connect(self.export_ml_report)

        # 2D Viewports
        for vp in self.viewports:
            vp.activated.connect(self._on_viewport_activated)
            vp.slice_changed.connect(self._on_active_slice_changed)
            vp.cursor_info_changed.connect(self.status_cursor_lbl.setText)
            vp.measurements_changed.connect(self._on_measurements_updated)

    # ------------------------------------------------------------------
    # Logging & Theme
    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        self.log_console.appendPlainText(message)
        logger.info(message)

    def _apply_theme(self, dark: bool) -> None:
        self._dark_theme = dark
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(DARK_THEME_QSS if dark else LIGHT_THEME_QSS)

    def toggle_theme(self) -> None:
        self._apply_theme(not self._dark_theme)
        self.log(f"Switched theme to {'VS Code Dark+' if self._dark_theme else 'VS Code Light+'}.")

    # ------------------------------------------------------------------
    # Sidebar & Bottom Panel Controls
    # ------------------------------------------------------------------
    def _open_sidebar_panel(self, index: int) -> None:
        self.sidebar_container.setVisible(True)
        self.sidebar_stack.setCurrentIndex(index)
        self.activity_bar.set_active_panel(index)

    def toggle_sidebar(self) -> None:
        self.sidebar_container.setVisible(not self.sidebar_container.isVisible())

    def toggle_bottom_panel(self) -> None:
        self.bottom_panel.setVisible(not self.bottom_panel.isVisible())

    # ------------------------------------------------------------------
    # DICOM Loading (Threaded, Non-blocking, Crash-Safe)
    # ------------------------------------------------------------------
    def open_dicom_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select DICOM Study Folder")
        if folder:
            self.load_paths([folder])

    def open_dicom_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select DICOM Files", "", "DICOM Files (*.dcm *.dicom *.ima);;All Files (*)"
        )
        if files:
            self.load_paths(files)

    def load_philips_demo(self) -> None:
        """Generate & load a realistic 3-series Philips Ingenia 3T MRI demo study."""
        if self._demo_dir is None or not self._demo_dir.exists():
            self._demo_dir = Path(tempfile.mkdtemp(prefix="neuroview_philips_demo_"))
            self.log("Generating synthetic Philips Ingenia Elition X 3T MRI demo study (3 series)...")
            generate_sample_philips_study(self._demo_dir)
        self.load_paths([self._demo_dir])

    def load_paths(self, paths: list[str | Path], synchronous: bool = False) -> None:
        """Load DICOM files/folders either asynchronously (default) or synchronously (tests/CLI)."""
        if synchronous:
            patients, warnings = load_dicom_paths(paths)
            self._on_load_finished(patients, warnings)
            return

        if self._load_thread is not None and self._load_thread.isRunning():
            self.log("A DICOM load is already in progress; please wait...")
            return

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.log(f"Scanning DICOM path(s): {', '.join(str(p) for p in paths)}")

        self._load_thread = QThread(self)
        self._load_worker = _DicomLoadWorker(paths)
        self._load_worker.moveToThread(self._load_thread)
        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.progress.connect(self._on_load_progress)
        self._load_worker.finished.connect(self._on_load_finished)
        self._load_worker.failed.connect(self._on_load_failed)
        self._load_worker.finished.connect(self._load_thread.quit)
        self._load_worker.failed.connect(self._load_thread.quit)
        self._load_thread.start()

    def _on_load_progress(self, cur: int, tot: int, _name: str) -> None:
        self.progress_bar.setRange(0, max(tot, 1))
        self.progress_bar.setValue(cur)

    def _on_load_failed(self, err: str) -> None:
        self.progress_bar.setVisible(False)
        self.log(f"ERROR loading DICOM: {err}")
        QMessageBox.warning(self, "DICOM Load Error", f"Could not load DICOM files:\n{err}")

    def _on_load_finished(self, patients: list[PatientRecord], warnings: list[str]) -> None:
        self.progress_bar.setVisible(False)
        for w in warnings[:10]:
            self.log(f"Warning: {w}")
        if not patients:
            self.log("No valid DICOM images were found.")
            return

        self.patients = patients
        self.series_by_uid.clear()
        all_series: list[SeriesData] = []
        for pat in patients:
            for st in pat.studies:
                for ser in st.series_list:
                    self.series_by_uid[ser.series_instance_uid] = ser
                    all_series.append(ser)

        self.explorer_panel.populate(patients)
        self.log(f"Loaded {len(all_series)} series ({sum(s.num_slices for s in all_series)} total slices).")

        # Populate viewports automatically (series 0 in VP0, series 1 in VP1, etc.)
        for i, vp in enumerate(self.viewports):
            if i < len(all_series):
                vp.set_series(all_series[i])
            else:
                vp.set_series(None)

        if all_series:
            self._on_viewport_activated(self.viewports[0])
            if self._current_layout == "mpr3d":
                self.mpr_workspace.set_series(all_series[0])
            self._update_localizer_lines()

    # ------------------------------------------------------------------
    # Viewport & Layout Management
    # ------------------------------------------------------------------
    def set_layout_mode(self, mode: str) -> None:
        self._current_layout = mode
        for k, act in self._layout_actions.items():
            act.setChecked(k == mode)
        self.mpr_panel.set_active_layout(mode)

        if mode == "mpr3d":
            self.viewport_stack.setCurrentIndex(1)
            self.status_layout_lbl.setText("Layout: MPR + 3D")
            if self.active_viewport.series is not None:
                self.mpr_workspace.set_series(self.active_viewport.series)
        else:
            self.viewport_stack.setCurrentIndex(0)
            self._apply_grid_layout(mode)
            self.status_layout_lbl.setText(f"Layout: {mode.replace('x', '×')}")
            self._update_localizer_lines()

    def _apply_grid_layout(self, mode: str) -> None:
        # Remove all from layout and explicitly hide every viewport (prevents orphan widgets at (0,0))
        while self.grid_layout.count():
            self.grid_layout.takeAt(0)
        for vp in self.viewports:
            vp.setVisible(False)

        self.grid_layout.setRowStretch(0, 1)
        self.grid_layout.setRowStretch(1, 0)
        self.grid_layout.setColumnStretch(0, 1)
        self.grid_layout.setColumnStretch(1, 0)

        if mode == "1x1":
            self.grid_layout.addWidget(self.viewports[0], 0, 0)
            self.viewports[0].setVisible(True)
            self._on_viewport_activated(self.viewports[0])
        elif mode == "1x2":
            self.grid_layout.setColumnStretch(1, 1)
            self.grid_layout.addWidget(self.viewports[0], 0, 0)
            self.grid_layout.addWidget(self.viewports[1], 0, 1)
            self.viewports[0].setVisible(True)
            self.viewports[1].setVisible(True)
        else:  # 2x2
            self.grid_layout.setRowStretch(1, 1)
            self.grid_layout.setColumnStretch(1, 1)
            positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
            for vp, (r, c) in zip(self.viewports, positions):
                self.grid_layout.addWidget(vp, r, c)
                vp.setVisible(True)

    def _on_viewport_activated(self, vp: DicomViewport2D) -> None:
        self.active_viewport = vp
        for v in self.viewports:
            v.set_active_highlight(v is vp)
        sl = vp.current_slice
        self.tags_panel.set_slice(sl)
        self.bottom_tags.set_slice(sl)
        self._update_localizer_lines()

    def _on_active_slice_changed(self, _idx: int) -> None:
        sl = self.active_viewport.current_slice
        self.tags_panel.set_slice(sl)
        self.bottom_tags.set_slice(sl)
        self._update_localizer_lines()

    def _load_series_into_active_viewport(self, series: SeriesData) -> None:
        self.active_viewport.set_series(series)
        if self._current_layout == "mpr3d":
            self.mpr_workspace.set_series(series)
        self._on_active_slice_changed(self.active_viewport.slice_index)

    def _load_series_into_next_viewport(self, series: SeriesData) -> None:
        if self._current_layout == "1x1":
            self.set_layout_mode("1x2")
            self.viewports[1].set_series(series)
            self._on_viewport_activated(self.viewports[1])
        else:
            next_idx = (self.active_viewport.viewport_index + 1) % (2 if self._current_layout == "1x2" else 4)
            self.viewports[next_idx].set_series(series)
            self._on_viewport_activated(self.viewports[next_idx])

    def _set_localizer_mode(self, mode: str) -> None:
        self._localizer_mode = mode
        self._update_localizer_lines()

    def _update_localizer_lines(self) -> None:
        sources: list[tuple[SeriesData, int]] = []
        for vp in self.viewports:
            if vp.isVisible() and vp.series is not None:
                sources.append((vp.series, vp.slice_index))
        for vp in self.viewports:
            if vp.isVisible():
                vp.set_localizer_sources(self._localizer_mode, sources)

    # ------------------------------------------------------------------
    # Tools, Cine, Presets & Measurements
    # ------------------------------------------------------------------
    def set_active_tool(self, tool: ViewerTool) -> None:
        if tool in self._tool_actions:
            self._tool_actions[tool].setChecked(True)
        for vp in self.viewports:
            vp.set_tool(tool)
        self.status_tool_lbl.setText(f"Tool: {tool.name.replace('_', ' ').title()}")

    def _apply_wl_preset(self, preset_name: str) -> None:
        for p in WL_PRESETS:
            if p.name == preset_name:
                if p.window is None or p.level is None:
                    self.active_viewport.apply_auto_window()
                else:
                    self.active_viewport.set_window_level(p.window, p.level, is_auto=False)
                break

    def _set_2d_colormap(self, name: str) -> None:
        for vp in self.viewports:
            vp.set_colormap(name)
        self.mpr_workspace.set_mpr_options(colormap=name)

    def auto_window_active(self) -> None:
        self.active_viewport.apply_auto_window()

    def reset_active_view(self) -> None:
        self.active_viewport.reset_view(keep_wl=False)

    def invert_active_view(self) -> None:
        self.active_viewport.toggle_invert()

    def toggle_overlays(self) -> None:
        vis = not self.active_viewport.show_overlays
        self.act_toggle_overlays.setChecked(vis)
        for vp in self.viewports:
            vp.set_overlays_visible(vis)

    def toggle_cine(self) -> None:
        self._set_cine_playing(not self._cine_timer.isActive())

    def _set_cine_playing(self, playing: bool) -> None:
        if playing and (self.active_viewport.series is None or self.active_viewport.series.num_slices <= 1):
            self.explorer_panel.set_cine_playing(False)
            return
        if playing:
            self._cine_timer.start()
        else:
            self._cine_timer.stop()
        self.explorer_panel.set_cine_playing(playing)

    def _on_cine_tick(self) -> None:
        self.active_viewport.step_slice(1, wrap=True)

    def _on_measurements_updated(self) -> None:
        self.measurements_panel.refresh()
        for vp in self.viewports:
            vp.update()

    def undo_measurement(self) -> None:
        if self.measurement_store.undo():
            self._on_measurements_updated()

    def redo_measurement(self) -> None:
        if self.measurement_store.redo():
            self._on_measurements_updated()

    def _delete_measurement(self, item_id: str) -> None:
        if self.measurement_store.delete(item_id):
            self._on_measurements_updated()

    def _clear_all_measurements(self) -> None:
        self.measurement_store.clear_series(None)
        self._on_measurements_updated()

    def _jump_to_series_slice(self, series_uid: str, slice_index: int) -> None:
        ser = self.series_by_uid.get(series_uid)
        if ser is not None:
            if self.active_viewport.series is None or self.active_viewport.series.series_instance_uid != series_uid:
                self.active_viewport.set_series(ser, slice_index=slice_index)
            else:
                self.active_viewport.set_slice_index(slice_index)

    # ------------------------------------------------------------------
    # ML Image Processing & Detection Integration
    # ------------------------------------------------------------------
    def _set_ml_processors(self, proc_ids: list[str]) -> None:
        self._enabled_processor_ids = list(proc_ids)
        fn = (
            (lambda arr, ids=list(proc_ids): self.ml_registry.run_processors(arr, ids))
            if proc_ids
            else None
        )
        for vp in self.viewports:
            vp.set_ml_processor(fn)
        self.status_ml_lbl.setText(
            f"ML Filter: {', '.join(proc_ids)}" if proc_ids else "ML: Idle"
        )

    def run_ml_detector(self, detector_id: str, sensitivity: float, full_volume: bool = False) -> None:
        ser = self.active_viewport.series
        sl = self.active_viewport.current_slice
        if ser is None or sl is None:
            self.log("Load a DICOM series before running ML detection.")
            return
        det = self.ml_registry.get_detector(detector_id)
        if det is None:
            return

        self.status_ml_lbl.setText(f"ML: Running {det.name}...")
        QApplication.processEvents()

        try:
            if full_volume:
                imgs = [
                    self.ml_registry.run_processors(s.pixel_array, self._enabled_processor_ids)
                    if self._enabled_processor_ids
                    else s.pixel_array
                    for s in ser.slices
                ]
                result = det.detect_volume(
                    imgs,
                    series_uid=ser.series_instance_uid,
                    pixel_spacing=sl.pixel_spacing,
                    sensitivity=sensitivity,
                )
            else:
                img = (
                    self.ml_registry.run_processors(sl.pixel_array, self._enabled_processor_ids)
                    if self._enabled_processor_ids
                    else sl.pixel_array
                )
                result = det.detect_slice(
                    img,
                    slice_index=self.active_viewport.slice_index,
                    series_uid=ser.series_instance_uid,
                    pixel_spacing=sl.pixel_spacing,
                    sensitivity=sensitivity,
                )
        except Exception as exc:
            self.log(f"ML Detector failed safely: {exc}")
            self.status_ml_lbl.setText("ML: Error (see log)")
            return

        self._last_detection = result
        self.ml_panel.set_detection_output(result)
        for vp in self.viewports:
            vp.set_detection_output(result)
        self.status_ml_lbl.setText(
            f"ML: {len(result.findings)} finding(s) ({result.runtime_ms:.0f} ms)"
        )
        self.log(f"{result.detector_name}: {len(result.findings)} finding(s) in {result.runtime_ms:.1f} ms.")

    def clear_ml_detections(self) -> None:
        self._last_detection = None
        self.ml_panel.set_detection_output(None)
        for vp in self.viewports:
            vp.set_detection_output(None)
        self.status_ml_lbl.setText("ML: Idle")

    def _set_ml_opacity(self, opacity: float) -> None:
        for vp in self.viewports:
            vp.set_ml_overlay_opacity(opacity)

    def _set_ml_visibility(self, visible: bool) -> None:
        for vp in self.viewports:
            vp.show_ml_overlay = visible
            vp.update()

    # ------------------------------------------------------------------
    # Export Utilities
    # ------------------------------------------------------------------
    def export_snapshot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Viewport Snapshot", "neuroview_snapshot.png", "PNG Images (*.png)")
        if not path:
            return
        target = self.mpr_workspace if self._current_layout == "mpr3d" else self.active_viewport
        pm = target.grab()
        pm.save(path, "PNG")
        self.log(f"Saved snapshot to {path}")

    def export_measurements_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Measurements CSV", "measurements.csv", "CSV Files (*.csv)")
        if path:
            self.measurement_store.export_csv(path)
            self.log(f"Exported measurements CSV to {path}")

    def export_measurements_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Measurements JSON", "measurements.json", "JSON Files (*.json)")
        if path:
            self.measurement_store.export_json(path)
            self.log(f"Exported measurements JSON to {path}")

    def export_ml_report(self) -> None:
        if self._last_detection is None:
            self.log("No ML detection result to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export ML Detection Report", "ml_report.json", "JSON Files (*.json)")
        if path:
            self._last_detection.export_json(path)
            self.log(f"Exported ML report to {path}")

    # ------------------------------------------------------------------
    # Command Palette (Ctrl+Shift+P)
    # ------------------------------------------------------------------
    def open_command_palette(self) -> None:
        commands = [
            PaletteCommand("open_folder", "Open DICOM Folder", "File", "Ctrl+O", self.open_dicom_folder),
            PaletteCommand("demo", "Load Philips Ingenia 3T Demo Study", "File", "", self.load_philips_demo),
            PaletteCommand("lay_1x1", "Switch Layout: 1×1 Single", "Layout", "Alt+1", lambda: self.set_layout_mode("1x1")),
            PaletteCommand("lay_1x2", "Switch Layout: 1×2 Dual + Localizer", "Layout", "Alt+2", lambda: self.set_layout_mode("1x2")),
            PaletteCommand("lay_2x2", "Switch Layout: 2×2 Quad", "Layout", "Alt+3", lambda: self.set_layout_mode("2x2")),
            PaletteCommand("lay_mpr", "Switch Layout: Synchronized 3D + MPR", "Layout", "Alt+4", lambda: self.set_layout_mode("mpr3d")),
            PaletteCommand("tool_wl", "Tool: Window / Level", "Tools", "W", lambda: self.set_active_tool(ViewerTool.WINDOW_LEVEL)),
            PaletteCommand("tool_len", "Tool: Linear Distance (Ruler)", "Tools", "L", lambda: self.set_active_tool(ViewerTool.LENGTH)),
            PaletteCommand("tool_ang", "Tool: 3-Point Angle", "Tools", "", lambda: self.set_active_tool(ViewerTool.ANGLE)),
            PaletteCommand("tool_cobb", "Tool: 4-Point Cobb Angle", "Tools", "", lambda: self.set_active_tool(ViewerTool.COBB_ANGLE)),
            PaletteCommand("tool_ell", "Tool: Ellipse ROI (Area/Mean/SD)", "Tools", "E", lambda: self.set_active_tool(ViewerTool.ELLIPSE)),
            PaletteCommand("tool_poly", "Tool: Polygon / Freehand ROI", "Tools", "", lambda: self.set_active_tool(ViewerTool.POLYGON)),
            PaletteCommand("tool_loupe", "Tool: Magnifier Loupe", "Tools", "G", lambda: self.set_active_tool(ViewerTool.LOUPE)),
            PaletteCommand("ml_lesion", "Run ML Focal Hyperintensity Detector (Slice)", "ML", "", lambda: self.run_ml_detector("hyperintense_lesion", 0.55, False)),
            PaletteCommand("ml_lesion3d", "Run ML Focal Hyperintensity Detector (Full 3D)", "ML", "", lambda: self.run_ml_detector("hyperintense_lesion", 0.55, True)),
            PaletteCommand("ml_tissue", "Run ML Multi-Class Tissue Segmenter", "ML", "", lambda: self.run_ml_detector("tissue_segmenter", 0.50, False)),
            PaletteCommand("auto_wl", "Auto Window / Level", "View", "A", self.auto_window_active),
            PaletteCommand("invert", "Invert Grayscale", "View", "I", self.invert_active_view),
            PaletteCommand("reset", "Reset Active Viewport", "View", "R", self.reset_active_view),
            PaletteCommand("cine", "Play / Pause Cine Loop", "View", "Space", self.toggle_cine),
            PaletteCommand("theme", "Toggle Dark / Light Theme", "View", "", self.toggle_theme),
            PaletteCommand("sidebar", "Toggle Sidebar", "View", "Ctrl+B", self.toggle_sidebar),
            PaletteCommand("bottom", "Toggle Bottom Output & Tags Panel", "View", "Ctrl+`", self.toggle_bottom_panel),
            PaletteCommand("tags", "Open DICOM & Philips Tag Inspector", "View", "", lambda: self._open_sidebar_panel(4)),
            PaletteCommand("snap", "Export Viewport Snapshot (PNG)", "Export", "", self.export_snapshot),
        ]
        dlg = CommandPaletteDialog(commands, parent=self)
        top_center = self.mapToGlobal(self.rect().topLeft())
        dlg.move(top_center.x() + (self.width() - dlg.width()) // 2, top_center.y() + 64)
        dlg.exec()

    # ------------------------------------------------------------------
    # Drag & Drop DICOM Folder/Files
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
        if paths:
            self.load_paths(paths)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._cine_timer.stop()
        if self._load_thread is not None and self._load_thread.isRunning():
            self._load_thread.quit()
            self._load_thread.wait(2000)
        super().closeEvent(event)
