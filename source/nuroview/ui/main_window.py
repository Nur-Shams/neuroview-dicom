"""nuroView MainWindow — VS Code-inspired Qt6 Medical Imaging, Analysis & Reporting Workstation."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPoint, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from nuroview import __app_name__, __version__
from nuroview.core.dicom_loader import (
    decode_remaining_slices,
    load_dicom_headers,
    load_dicom_paths,
)
from nuroview.core.geometry import format_slice_location, slice_position_along_normal
from nuroview.core.measurements import MeasurementStore
from nuroview.core.models import PatientRecord, SeriesData, StudyRecord
from nuroview.core.report_generator import (
    ReportConfig,
    ReportFigure,
    SliceNoteStore,
    collect_report_slice_candidates,
    generate_docx_report,
    generate_pdf_report,
)
from nuroview.core.sample_generator import generate_sample_philips_study
from nuroview.core.settings import AppSettings
from nuroview.core.windowing import WL_PRESETS
from nuroview.ml import create_default_registry
from nuroview.ml.base import DetectionOutput
from nuroview.ui.analysis_dialog import IntensityAnalysisDialog
from nuroview.ui.icons import get_app_logo_icon, get_icon
from nuroview.ui.panels.activity_bar import ActivityBar
from nuroview.ui.panels.explorer_panel import ExplorerPanel
from nuroview.ui.panels.measurements_panel import MeasurementsPanel
from nuroview.ui.panels.ml_panel import MLStudioPanel
from nuroview.ui.panels.mpr_3d_panel import MPR3DPanel
from nuroview.ui.panels.report_panel import ReportPanel
from nuroview.ui.panels.settings_panel import SettingsPanel
from nuroview.ui.panels.tags_panel import TagsPanel
from nuroview.ui.theme import DARK_THEME_QSS, LIGHT_THEME_QSS
from nuroview.ui.title_bar import CustomTitleMenuBar
from nuroview.ui.viewport_2d import DicomViewport2D, ViewerTool
from nuroview.ui.viewport_mpr import MPR3DWorkspace

logger = logging.getLogger(__name__)


class _ProgressiveDicomWorker(QObject):
    """Two-Phase Progressive DICOM loader: instant Phase-1 headers + background Phase-2 pixel streaming."""

    progress = Signal(int, int, str)
    initial_ready = Signal(list, list)  # Phase 1 done: (patients, warnings) — UI renders immediately!
    all_decoded = Signal(int)  # Phase 2 done: count of background-decoded slices
    failed = Signal(str)

    def __init__(self, paths: list[str | Path]) -> None:
        super().__init__()
        self._paths = paths
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            # Phase 1: fast header-only scan + middle slice per series for instant thumbnails & display
            patients, warnings = load_dicom_headers(
                self._paths,
                progress_cb=lambda cur, tot, name: self.progress.emit(cur, tot, name),
                decode_middle_slices=True,
            )
            self.initial_ready.emit(patients, warnings)
            if not patients or self._cancelled:
                self.all_decoded.emit(0)
                return

            # Phase 2: stream-decode remaining slices outward from middle of priority series
            first_uid = None
            for pat in patients:
                for st in pat.studies:
                    if st.series_list:
                        first_uid = st.series_list[0].series_instance_uid
                        break
                if first_uid:
                    break

            decoded = decode_remaining_slices(
                patients,
                priority_series_uid=first_uid,
                progress_cb=lambda cur, tot, name: self.progress.emit(cur, tot, name),
                cancel_check=lambda: self._cancelled,
            )
            self.all_decoded.emit(decoded)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Main VS Code-style DICOM Viewer, Analysis, ML & Clinical Reporting Workstation."""

    _RESIZE_MARGIN = 6

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setWindowTitle(f"{__app_name__} v{__version__}")
        self.setWindowIcon(get_app_logo_icon())
        self.resize(1460, 880)
        self.setAcceptDrops(True)

        # Core state & settings
        self.settings = AppSettings()
        self.patients: list[PatientRecord] = []
        self.series_by_uid: dict[str, SeriesData] = {}
        self.measurement_store = MeasurementStore(history_depth=self.settings.history_depth)
        self.note_store = SliceNoteStore()
        self.ml_registry = create_default_registry()
        self._enabled_processor_ids: list[str] = []
        self._processor_params: dict[str, dict[str, float]] = {}
        self._last_detection: DetectionOutput | None = None
        self._dark_theme: bool = self.settings.dark_theme
        self._current_layout: str = "1x1"
        self._localizer_mode: str = "current"
        self._sync_scroll: bool = False
        self._syncing_scroll_guard: bool = False
        self._load_thread: QThread | None = None
        self._load_worker: _ProgressiveDicomWorker | None = None
        self._demo_dir: Path | None = None
        self._toolbar_icon_specs: list[tuple[QAction, str, str | None, str | None]] = []

        # Cine playback timer
        self._cine_timer = QTimer(self)
        self._cine_timer.setInterval(100)  # 10 fps default
        self._cine_timer.timeout.connect(self._on_cine_tick)

        # Build UI shell
        self._build_central_workspace()
        self._build_menus_and_toolbar()
        self._build_status_bar()
        self._connect_signals()
        self.set_active_tool(ViewerTool.SELECT)
        self._apply_theme(dark=self.settings.dark_theme)

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self.log("nuroView initialized. Drop a DICOM folder, press Ctrl+O, or open File → Demo Project.")

    # ------------------------------------------------------------------
    # UI Construction (VS Code Layout)
    # ------------------------------------------------------------------
    def _build_central_workspace(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        root_h = QHBoxLayout(root)
        root_h.setContentsMargins(0, 0, 0, 0)
        root_h.setSpacing(0)

        # 1. Far-left VS Code Activity Bar (Explorer, Measurements, MPR/3D, ML, Tags, Report, Settings)
        self.activity_bar = ActivityBar(self)
        root_h.addWidget(self.activity_bar)

        # 2. Horizontal splitter: Left Sidebar | Central Viewport Area
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setHandleWidth(2)
        root_h.addWidget(self.main_splitter, 1)

        # Left Collapsible Sidebar Stack
        self.sidebar_container = QWidget(self)
        self.sidebar_container.setObjectName("SideBar")
        self.sidebar_container.setMinimumWidth(250)
        self.sidebar_container.setMaximumWidth(450)
        sb_layout = QVBoxLayout(self.sidebar_container)
        sb_layout.setContentsMargins(0, 0, 0, 0)
        sb_layout.setSpacing(0)

        self.sidebar_stack = QStackedWidget(self.sidebar_container)
        self.explorer_panel = ExplorerPanel(self.sidebar_stack)
        self.measurements_panel = MeasurementsPanel(self.measurement_store, self.sidebar_stack)
        self.mpr_panel = MPR3DPanel(self.sidebar_stack)
        self.ml_panel = MLStudioPanel(self.ml_registry, self.sidebar_stack)
        self.tags_panel = TagsPanel(compact=False, parent=self.sidebar_stack)
        self.report_panel = ReportPanel(self.note_store, parent=self.sidebar_stack)
        self.settings_panel = SettingsPanel(self.settings, parent=self.sidebar_stack)

        self.sidebar_stack.addWidget(self.explorer_panel)      # 0
        self.sidebar_stack.addWidget(self.measurements_panel)  # 1
        self.sidebar_stack.addWidget(self.mpr_panel)           # 2
        self.sidebar_stack.addWidget(self.ml_panel)            # 3
        self.sidebar_stack.addWidget(self.tags_panel)          # 4
        self.sidebar_stack.addWidget(self.report_panel)        # 5
        self.sidebar_stack.addWidget(self.settings_panel)      # 6
        sb_layout.addWidget(self.sidebar_stack)
        self.main_splitter.addWidget(self.sidebar_container)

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
        for vp in self.viewports:
            vp.set_dynamic_guides_visible(self.settings.show_dynamic_guides)
            vp.set_slice_markers_visible(self.settings.show_slice_markers)
            vp.set_overlays_visible(self.settings.show_overlays)
            vp.set_noted_slices_provider(self.note_store.get_noted_slices)

        self.active_viewport: DicomViewport2D = self.viewports[0]
        self.active_viewport.set_active_highlight(True)

        self.mpr_workspace = MPR3DWorkspace(self.measurement_store, self)
        self.mpr_workspace.set_slice_markers_visible(self.settings.show_slice_markers)

        self.viewport_stack.addWidget(self.grid_container)  # 0
        self.viewport_stack.addWidget(self.mpr_workspace)   # 1
        self.main_splitter.addWidget(self.viewport_stack)

        self.main_splitter.setSizes([290, 1120])
        self._apply_grid_layout("1x1")

    def _register_toolbar_icon(
        self,
        action: QAction,
        icon_name: str,
        dark_color: str | None = None,
        light_color: str | None = None,
    ) -> None:
        self._toolbar_icon_specs.append((action, icon_name, dark_color, light_color))

    def _refresh_toolbar_icons(self, dark: bool) -> None:
        default_col = "#D4D4D4" if dark else "#2F2F2F"
        for action, icon_name, dark_col, light_col in self._toolbar_icon_specs:
            col = (dark_col if dark else light_col) or default_col
            action.setIcon(get_icon(icon_name, col, 22))

    def _build_menus_and_toolbar(self) -> None:
        # --- Unified Frameless Title + Menu Bar (removes white OS header) ---
        mb = QMenuBar(self)
        mb.setNativeMenuBar(False)
        self._menu_bar = mb
        self.title_bar = CustomTitleMenuBar(mb, self)
        self.title_bar.set_title_text(f"{__app_name__} v{__version__}")
        self.setMenuWidget(self.title_bar)

        file_menu = mb.addMenu("&File")
        self.act_open_folder = file_menu.addAction(get_icon("folder"), "Open DICOM Folder...", self.open_dicom_folder)
        self.act_open_folder.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open_files = file_menu.addAction(get_icon("file"), "Open DICOM Files...", self.open_dicom_files)
        self.act_open_files.setShortcut(QKeySequence("Ctrl+Shift+O"))

        # Demo Project submenu under File
        self.demo_menu = file_menu.addMenu("Demo Project")
        self.act_demo = self.demo_menu.addAction("Philips Ingenia 3T MRI", self.load_philips_demo)

        file_menu.addSeparator()
        self.act_export_pdf = file_menu.addAction(
            get_icon("report"), "Export Clinical Report (PDF)...", lambda: self.export_report_pdf()
        )
        self.act_export_docx = file_menu.addAction(
            get_icon("file"), "Export Clinical Report (DOCX)...", lambda: self.export_report_docx()
        )
        file_menu.addSeparator()
        self.act_snapshot = file_menu.addAction(get_icon("camera"), "Export Viewport Snapshot (PNG)...", self.export_snapshot)
        self.act_export_csv = file_menu.addAction("Export Measurements (CSV)...", self.export_measurements_csv)
        self.act_export_json = file_menu.addAction("Export Measurements (JSON)...", self.export_measurements_json)
        file_menu.addSeparator()
        file_menu.addAction("Exit", self.close, QKeySequence("Ctrl+Q"))

        view_menu = mb.addMenu("&View")
        view_menu.addAction("Layout: 1×1 Single", lambda: self.set_layout_mode("1x1"), QKeySequence("Alt+1"))
        view_menu.addAction("Layout: 1×2 Dual", lambda: self.set_layout_mode("1x2"), QKeySequence("Alt+2"))
        view_menu.addAction("Layout: 2×2 Quad", lambda: self.set_layout_mode("2x2"), QKeySequence("Alt+3"))
        view_menu.addAction("Layout: 3D + MPR", lambda: self.set_layout_mode("mpr3d"), QKeySequence("Alt+4"))
        view_menu.addSeparator()
        self.act_toggle_sidebar = view_menu.addAction("Toggle Sidebar", self.toggle_sidebar, QKeySequence("Ctrl+B"))
        self.act_toggle_overlays = view_menu.addAction("Toggle Clinical Overlays", self.toggle_overlays, QKeySequence("O"))
        self.act_toggle_overlays.setCheckable(True)
        self.act_toggle_overlays.setChecked(self.settings.show_overlays)
        self.act_sync_scroll = view_menu.addAction(
            get_icon("sync"), "Synchronize Multi-Series Scrolling", self.set_sync_scroll
        )
        self.act_sync_scroll.setCheckable(True)
        self.act_sync_scroll.setChecked(False)
        view_menu.addSeparator()
        self.act_report_tab = view_menu.addAction(
            get_icon("report"),
            "Documentation & Report Generator...",
            lambda: self._open_sidebar_panel(ActivityBar.REPORT_INDEX),
        )
        self.act_settings = view_menu.addAction(
            get_icon("settings"),
            "Settings & Preferences...",
            lambda: self._open_sidebar_panel(ActivityBar.SETTINGS_INDEX),
            QKeySequence("Ctrl+,"),
        )

        tools_menu = mb.addMenu("&Tools")
        self.act_undo = tools_menu.addAction(get_icon("undo"), "Undo Slice Annotation", self.undo_measurement, QKeySequence("Ctrl+Z"))
        self.act_redo = tools_menu.addAction(get_icon("redo"), "Redo Slice Annotation", self.redo_measurement, QKeySequence("Ctrl+Y"))
        tools_menu.addSeparator()
        tools_menu.addAction("Auto Window/Level", self.auto_window_active, QKeySequence("A"))
        tools_menu.addAction("Reset View", self.reset_active_view, QKeySequence("R"))
        tools_menu.addAction("Invert Grayscale", self.invert_active_view, QKeySequence("I"))
        tools_menu.addAction("Play / Pause Cine", self.toggle_cine, QKeySequence("Space"))

        ml_menu = mb.addMenu("&ML / AI")
        ml_menu.addAction(get_icon("ml", "#CE93D8"), "Open ML & Image Processing Studio", lambda: self._open_sidebar_panel(3))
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

        # --- Top Clinical Toolbar (Standard compact height, 20x20 crisp icons) ---
        self.main_toolbar = QToolBar("Main Toolbar", self)
        tb = self.main_toolbar
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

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
            act = QAction(get_icon(icon, size=22), tip, self)
            act.setCheckable(True)
            act.setToolTip(tip)
            act.triggered.connect(lambda _=False, k=key: self.set_layout_mode(k))
            lay_group.addAction(act)
            tb.addAction(act)
            self._layout_actions[key] = act
            self._register_toolbar_icon(act, icon)
        self._layout_actions["1x1"].setChecked(True)
        tb.addAction(self.act_sync_scroll)
        self._register_toolbar_icon(self.act_sync_scroll, "sync")
        tb.addSeparator()

        # Interactive Selection, Navigation & Measurement Tools (click active tool to deactivate -> Select)
        self._tool_actions: dict[ViewerTool, QAction] = {}
        tool_specs = [
            (ViewerTool.SELECT, "select", "Selection Cursor (V)  [Default — select, move, edit, delete annotations]", "V"),
            (None, None, None, None),
            (ViewerTool.WINDOW_LEVEL, "wl", "Window / Level (W)  [also Right-Drag anytime]", "W"),
            (ViewerTool.WL_ROI, "wl_roi", "Window / Level ROI Box  [Drag box to optimize local tissue contrast]", ""),
            (ViewerTool.SCROLL, "scroll", "Stack Scroll (S)  [also Mouse Wheel anytime]", "S"),
            (ViewerTool.PAN, "pan", "Pan (P)  [also Middle-Drag anytime]", "P"),
            (ViewerTool.ZOOM, "zoom", "Zoom (Z)  [also Ctrl+Wheel anytime]", "Z"),
            (ViewerTool.LOUPE, "loupe", "Magnifier Loupe (G)", "G"),
            (None, None, None, None),
            (ViewerTool.LENGTH, "length", "Linear Distance / Ruler (L)", "L"),
            (ViewerTool.BIDIRECTIONAL, "bidirectional", "Bidirectional RECIST 1.1 Caliper (Long × Short Axis)", "B"),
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
            assert icon is not None and tip is not None
            act = QAction(get_icon(icon, size=22), tip, self)
            act.setCheckable(True)
            act.setToolTip(tip)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            act.triggered.connect(lambda _=False, t=tool: self._toggle_tool(t))
            tb.addAction(act)
            self._tool_actions[tool] = act
            self._register_toolbar_icon(act, icon)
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
            act = QAction(get_icon(icon, size=22), tip, self)
            act.setToolTip(tip)
            act.triggered.connect(slot)
            tb.addAction(act)
            self._register_toolbar_icon(act, icon)

        tb.addSeparator()
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addAction(self.act_snapshot)
        self._register_toolbar_icon(self.act_undo, "undo")
        self._register_toolbar_icon(self.act_redo, "redo")
        self._register_toolbar_icon(self.act_snapshot, "camera")
        tb.addSeparator()

        act_ml_quick = QAction(get_icon("ml", "#CE93D8", 22), "ML & Image Processing Studio", self)
        act_ml_quick.setToolTip("Open ML & Image Processing Studio")
        act_ml_quick.triggered.connect(lambda: self._open_sidebar_panel(3))
        tb.addAction(act_ml_quick)
        self._register_toolbar_icon(act_ml_quick, "ml", "#CE93D8", "#7B1FA2")

        act_rep_quick = QAction(get_icon("report", "#4FC1FF", 22), "Documentation & Report Generator", self)
        act_rep_quick.setToolTip("Open Documentation & Report Generator (PDF / DOCX)")
        act_rep_quick.triggered.connect(lambda: self._open_sidebar_panel(ActivityBar.REPORT_INDEX))
        tb.addAction(act_rep_quick)
        self._register_toolbar_icon(act_rep_quick, "report", "#4FC1FF", "#005FB8")

    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.setStatusBar(sb)

        self.status_tool_lbl = QLabel("Tool: Select")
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

        # Explorer Panel
        self.explorer_panel.open_folder_requested.connect(self.open_dicom_folder)
        self.explorer_panel.series_selected.connect(self._load_series_into_active_viewport)
        self.explorer_panel.series_open_in_next.connect(self._load_series_into_next_viewport)
        self.explorer_panel.preset_selected.connect(self._apply_wl_preset)
        self.explorer_panel.localizer_mode_changed.connect(self._set_localizer_mode)
        self.explorer_panel.cine_toggled.connect(self._set_cine_playing)
        self.explorer_panel.cine_fps_changed.connect(lambda fps: self._cine_timer.setInterval(max(15, int(1000 / max(fps, 1)))))

        # Measurements Panel
        self.measurements_panel.jump_to_measurement.connect(self._jump_to_series_slice)
        self.measurements_panel.measurement_selected.connect(lambda mid: self.active_viewport.set_selected_measurement(mid))
        self.measurements_panel.edit_label_requested.connect(self._edit_measurement_label)
        self.measurements_panel.analyze_requested.connect(self.open_intensity_analysis)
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
        self.ml_panel.jump_to_finding.connect(self._jump_to_ml_finding)
        self.ml_panel.export_report_requested.connect(self.export_ml_report)

        # Report / Documentation Panel
        self.report_panel.add_current_slice_requested.connect(self._bookmark_current_slice_for_report)
        self.report_panel.jump_to_slice_requested.connect(self._jump_to_series_slice)
        self.report_panel.slice_note_changed.connect(self._on_slice_note_changed)
        self.report_panel.slice_inclusion_changed.connect(self._on_slice_inclusion_changed)
        self.report_panel.auto_rules_changed.connect(self._refresh_report_panel)
        self.report_panel.export_pdf_requested.connect(lambda: self.export_report_pdf())
        self.report_panel.export_docx_requested.connect(lambda: self.export_report_docx())

        # Settings Panel
        self.settings_panel.theme_changed.connect(self.set_dark_theme)
        self.settings_panel.dynamic_guides_changed.connect(self.set_dynamic_guides_visible)
        self.settings_panel.history_depth_changed.connect(self.set_history_depth)
        self.settings_panel.overlays_changed.connect(self.set_overlays_visible)
        self.settings_panel.slice_markers_changed.connect(self.set_slice_markers_visible)

        # 2D Viewports
        for vp in self.viewports:
            vp.activated.connect(self._on_viewport_activated)
            vp.slice_changed.connect(self._on_active_slice_changed)
            vp.cursor_info_changed.connect(self.status_cursor_lbl.setText)
            vp.measurements_changed.connect(self._on_measurements_updated)
            vp.measurement_selected.connect(self.measurements_panel.select_item)
            vp.analyze_measurement_requested.connect(self.open_intensity_analysis)

    # ------------------------------------------------------------------
    # Logging, Theme & Settings
    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        logger.info(message)

    def _apply_theme(self, dark: bool) -> None:
        self._dark_theme = dark
        self.settings.dark_theme = dark
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(DARK_THEME_QSS if dark else LIGHT_THEME_QSS)
        if hasattr(self, "title_bar"):
            self.title_bar.set_theme_dark(dark)
        self._refresh_toolbar_icons(dark)
        self.settings_panel.sync_from_settings(self.settings)

    def set_dark_theme(self, dark: bool) -> None:
        self._apply_theme(dark)
        self.log(f"Switched theme to {'Dark+' if dark else 'Light+'}.")

    def toggle_theme(self) -> None:
        self.set_dark_theme(not self._dark_theme)

    def set_dynamic_guides_visible(self, visible: bool) -> None:
        self.settings.show_dynamic_guides = visible
        for vp in self.viewports:
            vp.set_dynamic_guides_visible(visible)
        self.settings_panel.sync_from_settings(self.settings)

    def set_slice_markers_visible(self, visible: bool) -> None:
        self.settings.show_slice_markers = visible
        for vp in self.viewports:
            vp.set_slice_markers_visible(visible)
        self.mpr_workspace.set_slice_markers_visible(visible)
        self.settings_panel.sync_from_settings(self.settings)

    def set_history_depth(self, depth: int) -> None:
        self.settings.history_depth = max(1, int(depth))
        self.measurement_store.set_history_depth(self.settings.history_depth)
        self.settings_panel.sync_from_settings(self.settings)

    def set_overlays_visible(self, visible: bool) -> None:
        self.settings.show_overlays = visible
        self.act_toggle_overlays.setChecked(visible)
        for vp in self.viewports:
            vp.set_overlays_visible(visible)
        self.settings_panel.sync_from_settings(self.settings)

    def set_sync_scroll(self, enabled: bool) -> None:
        self._sync_scroll = bool(enabled)
        self.act_sync_scroll.blockSignals(True)
        self.act_sync_scroll.setChecked(self._sync_scroll)
        self.act_sync_scroll.blockSignals(False)

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    def _open_sidebar_panel(self, index: int) -> None:
        self.sidebar_container.setVisible(True)
        self.sidebar_stack.setCurrentIndex(index)
        self.activity_bar.set_active_panel(index)
        if index == ActivityBar.REPORT_INDEX:
            self._refresh_report_panel()

    def toggle_sidebar(self) -> None:
        self.sidebar_container.setVisible(not self.sidebar_container.isVisible())

    # ------------------------------------------------------------------
    # Two-Phase Progressive DICOM Loading (Fast Phase-1 + Background Phase-2)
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
            self._demo_dir = Path(tempfile.mkdtemp(prefix="nuroview_philips_demo_"))
            self.log("Generating synthetic Philips Ingenia Elition X 3T MRI demo study (3 series)...")
            generate_sample_philips_study(self._demo_dir)
        self.load_paths([self._demo_dir])

    def load_paths(self, paths: list[str | Path], synchronous: bool = False) -> None:
        """Load DICOM files/folders via Two-Phase Progressive Loading (async) or synchronous eager load."""
        if synchronous:
            patients, warnings = load_dicom_paths(paths, eager=True)
            self._on_initial_load_ready(patients, warnings)
            self._on_all_slices_decoded(0)
            return

        if self._load_thread is not None and self._load_thread.isRunning():
            if self._load_worker is not None:
                self._load_worker.cancel()
            self._load_thread.quit()
            self._load_thread.wait(1500)

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.log(f"Phase-1 header scan: {', '.join(str(p) for p in paths)}")

        self._load_thread = QThread(self)
        self._load_worker = _ProgressiveDicomWorker(paths)
        self._load_worker.moveToThread(self._load_thread)
        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.progress.connect(self._on_load_progress)
        self._load_worker.initial_ready.connect(self._on_initial_load_ready)
        self._load_worker.all_decoded.connect(self._on_all_slices_decoded)
        self._load_worker.failed.connect(self._on_load_failed)
        self._load_worker.all_decoded.connect(self._load_thread.quit)
        self._load_worker.failed.connect(self._load_thread.quit)
        self._load_thread.start()

    def _on_load_progress(self, cur: int, tot: int, _name: str) -> None:
        self.progress_bar.setRange(0, max(tot, 1))
        self.progress_bar.setValue(cur)

    def _on_load_failed(self, err: str) -> None:
        self.progress_bar.setVisible(False)
        self.log(f"ERROR loading DICOM: {err}")
        QMessageBox.warning(self, "DICOM Load Error", f"Could not load DICOM files:\n{err}")

    def _on_initial_load_ready(self, patients: list[PatientRecord], warnings: list[str]) -> None:
        for w in warnings[:10]:
            self.log(f"Warning: {w}")
        if not patients:
            self.progress_bar.setVisible(False)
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
        self.log(f"Study ready: {len(all_series)} series ({sum(s.num_slices for s in all_series)} total slices).")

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
            self._refresh_report_panel()

    def _on_all_slices_decoded(self, count: int) -> None:
        self.progress_bar.setVisible(False)
        if count > 0:
            self.log(f"Phase-2 background cache complete ({count} additional slices pre-decoded).")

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

    def _sync_window_title(self) -> None:
        if hasattr(self, "title_bar"):
            ser = self.active_viewport.series
            if ser is not None:
                self.title_bar.set_title_text(f"{ser.display_title}  —  {__app_name__} v{__version__}")
            else:
                self.title_bar.set_title_text(f"{__app_name__} v{__version__}")

    def _on_viewport_activated(self, vp: DicomViewport2D) -> None:
        self.active_viewport = vp
        for v in self.viewports:
            v.set_active_highlight(v is vp)
        sl = vp.current_slice
        self.tags_panel.set_slice(sl)
        self._sync_window_title()
        self._update_localizer_lines()
        self._sync_report_active_slice()

    def _on_active_slice_changed(self, _idx: int) -> None:
        sl = self.active_viewport.current_slice
        self.tags_panel.set_slice(sl)
        self._sync_report_active_slice()

        # Optional synchronized multi-series scrolling by physical 3D LPS slice location
        if self._sync_scroll and not self._syncing_scroll_guard and sl is not None:
            self._syncing_scroll_guard = True
            try:
                ref_pos = slice_position_along_normal(sl)
                for vp in self.viewports:
                    if vp is self.active_viewport or not vp.isVisible() or vp.series is None or vp.series.num_slices <= 1:
                        continue
                    best_i = min(
                        range(vp.series.num_slices),
                        key=lambda idx: abs(slice_position_along_normal(vp.series.slices[idx]) - ref_pos),
                    )
                    vp.set_slice_index(best_i)
            finally:
                self._syncing_scroll_guard = False

        self._update_localizer_lines()

    def _load_series_into_active_viewport(self, series: SeriesData) -> None:
        self.active_viewport.set_series(series)
        if self._current_layout == "mpr3d":
            self.mpr_workspace.set_series(series)
        self._sync_window_title()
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
    # Tools (Click to Activate / Deactivate -> Default Selection Cursor)
    # ------------------------------------------------------------------
    def _toggle_tool(self, tool: ViewerTool) -> None:
        if tool != ViewerTool.SELECT and self.active_viewport.active_tool == tool:
            self.set_active_tool(ViewerTool.SELECT)
        else:
            self.set_active_tool(tool)

    def set_active_tool(self, tool: ViewerTool) -> None:
        for t, act in self._tool_actions.items():
            act.blockSignals(True)
            act.setChecked(t == tool)
            act.blockSignals(False)
        for vp in self.viewports:
            vp.set_tool(tool)
        label = "Select (Cursor)" if tool == ViewerTool.SELECT else tool.name.replace("_", " ").title()
        self.status_tool_lbl.setText(f"Tool: {label}")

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
        self.set_overlays_visible(not self.active_viewport.show_overlays)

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

    # ------------------------------------------------------------------
    # Per-Slice Measurements, Intensity Analysis & History
    # ------------------------------------------------------------------
    def _on_measurements_updated(self) -> None:
        self.measurements_panel.refresh(selected_id=self.active_viewport.selected_measurement_id)
        for vp in self.viewports:
            vp.update()
        self.mpr_workspace.refresh_slice_markers()
        self._refresh_report_panel()

    def open_intensity_analysis(self, item_id: str) -> None:
        item = self.measurement_store.get_by_id(item_id)
        if item is None:
            return
        ser = self.series_by_uid.get(item.series_uid)
        sl = ser.get_slice(item.slice_index) if ser is not None else self.active_viewport.current_slice
        if sl is None:
            return
        dlg = IntensityAnalysisDialog(item, sl, parent=self)
        dlg.exec()

    def undo_measurement(self) -> None:
        vp = self.active_viewport
        changed = (
            self.measurement_store.undo(vp.series.series_instance_uid, vp.slice_index)
            if vp.series is not None
            else self.measurement_store.undo()
        )
        if changed:
            if vp.selected_measurement_id is not None and self.measurement_store.get_by_id(vp.selected_measurement_id) is None:
                vp.set_selected_measurement(None)
            self._on_measurements_updated()

    def redo_measurement(self) -> None:
        vp = self.active_viewport
        changed = (
            self.measurement_store.redo(vp.series.series_instance_uid, vp.slice_index)
            if vp.series is not None
            else self.measurement_store.redo()
        )
        if changed:
            self._on_measurements_updated()

    def _edit_measurement_label(self, item_id: str, new_label: str) -> None:
        item = self.measurement_store.get_by_id(item_id)
        if item is None:
            return
        ser = self.series_by_uid.get(item.series_uid)
        sl = ser.get_slice(item.slice_index) if ser is not None else self.active_viewport.current_slice
        if self.measurement_store.update_label(item_id, new_label, sl):
            self._on_measurements_updated()

    def _delete_measurement(self, item_id: str) -> None:
        if self.measurement_store.delete(item_id):
            for vp in self.viewports:
                if vp.selected_measurement_id == item_id:
                    vp.set_selected_measurement(None)
            self._on_measurements_updated()

    def _clear_all_measurements(self) -> None:
        self.measurement_store.clear_series(None)
        for vp in self.viewports:
            vp.set_selected_measurement(None)
        self._on_measurements_updated()

    def _jump_to_series_slice(self, series_uid: str, slice_index: int) -> None:
        if self._cine_timer.isActive():
            self._set_cine_playing(False)
        ser = self.series_by_uid.get(series_uid)
        if ser is not None:
            if self.active_viewport.series is None or self.active_viewport.series.series_instance_uid != series_uid:
                self.active_viewport.set_series(ser, slice_index=slice_index)
            else:
                self.active_viewport.set_slice_index(slice_index)

    # ------------------------------------------------------------------
    # Documentation & Clinical Report Generation (PDF & DOCX)
    # ------------------------------------------------------------------
    def _all_series(self) -> list[SeriesData]:
        return list(self.series_by_uid.values())

    def _primary_study(self) -> StudyRecord | None:
        for pat in self.patients:
            if pat.studies:
                return pat.studies[0]
        return None

    def _sync_report_active_slice(self) -> None:
        ser = self.active_viewport.series
        if ser is None:
            self.report_panel.set_active_slice(None, "", 0)
        else:
            self.report_panel.set_active_slice(
                ser.series_instance_uid, f"Se {ser.series_number}", self.active_viewport.slice_index
            )

    def _refresh_report_panel(self) -> None:
        candidates = collect_report_slice_candidates(
            self._all_series(),
            self.measurement_store,
            self.note_store,
            detection_output=self._last_detection,
            auto_include_annotated=self.report_panel.auto_ann_cb.isChecked(),
            auto_include_ml=self.report_panel.auto_ml_cb.isChecked(),
        )
        self.report_panel.refresh_candidates(candidates)
        self._sync_report_active_slice()

    def _bookmark_current_slice_for_report(self) -> None:
        ser = self.active_viewport.series
        if ser is None:
            return
        self.note_store.set_included(ser.series_instance_uid, self.active_viewport.slice_index, True)
        self._refresh_report_panel()
        for vp in self.viewports:
            vp.update()

    def _on_slice_note_changed(self, series_uid: str, slice_index: int, comment: str) -> None:
        self.note_store.set_comment(series_uid, slice_index, comment)
        self._refresh_report_panel()
        for vp in self.viewports:
            vp.update()

    def _on_slice_inclusion_changed(self, series_uid: str, slice_index: int, included: bool) -> None:
        self.note_store.set_included(series_uid, slice_index, included)
        self._refresh_report_panel()
        for vp in self.viewports:
            vp.update()

    def _build_report_figures(self) -> list[ReportFigure]:
        candidates = collect_report_slice_candidates(
            self._all_series(),
            self.measurement_store,
            self.note_store,
            detection_output=self._last_detection,
            auto_include_annotated=self.report_panel.auto_ann_cb.isChecked(),
            auto_include_ml=self.report_panel.auto_ml_cb.isChecked(),
        )
        included = [c for c in candidates if c.included]
        # If nothing was explicitly annotated/noted yet, fall back to the active viewport slice
        if not included and self.active_viewport.series is not None:
            ser = self.active_viewport.series
            idx = self.active_viewport.slice_index
            sl = ser.get_slice(idx)
            included = [
                type("Fallback", (), {
                    "series_uid": ser.series_instance_uid,
                    "series_number": ser.series_number,
                    "series_description": ser.series_description,
                    "slice_index": idx,
                    "total_slices": ser.num_slices,
                    "location_text": format_slice_location(sl) if sl else "",
                    "comment": self.note_store.get_comment(ser.series_instance_uid, idx),
                    "measurement_summaries": [],
                })()
            ]

        figures: list[ReportFigure] = []
        for c in included:
            ser = self.series_by_uid.get(c.series_uid)
            if ser is None:
                continue
            sl = ser.get_slice(c.slice_index)
            png_bytes = self.active_viewport.render_slice_png_bytes(
                ser, c.slice_index, size=720, show_overlays=self.settings.show_overlays
            )
            phys_parts: list[str] = []
            if sl is not None:
                if sl.repetition_time is not None:
                    phys_parts.append(f"TR {sl.repetition_time:.0f} ms")
                if sl.echo_time is not None:
                    phys_parts.append(f"TE {sl.echo_time:.1f} ms")
                if sl.slice_thickness is not None:
                    phys_parts.append(f"Thk {sl.slice_thickness:.1f} mm")
            figures.append(
                ReportFigure(
                    series_number=c.series_number,
                    series_description=c.series_description,
                    slice_index=c.slice_index,
                    total_slices=c.total_slices,
                    location_text=c.location_text,
                    png_bytes=png_bytes,
                    comment=c.comment,
                    measurements=list(c.measurement_summaries),
                    physics_caption=" · ".join(phys_parts),
                )
            )
        return figures

    def export_report_pdf(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            chosen, _ = QFileDialog.getSaveFileName(
                self, "Export Clinical Radiology Report (PDF)", "neuroview_report.pdf", "PDF Documents (*.pdf)"
            )
            if not chosen:
                return None
            path = chosen
        cfg: ReportConfig = self.report_panel.build_config()
        figs = self._build_report_figures()
        out = generate_pdf_report(
            path,
            cfg,
            self._primary_study(),
            self._all_series(),
            figs,
            self.measurement_store.items,
            detection_output=self._last_detection,
        )
        self.report_panel.status_lbl.setText(f"Saved PDF ({cfg.page_size}, {cfg.grid_layout}): {out.name}")
        self.log(f"Exported PDF clinical report to {out}")
        return out

    def export_report_docx(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            chosen, _ = QFileDialog.getSaveFileName(
                self, "Export Clinical Radiology Report (DOCX)", "neuroview_report.docx", "Word Documents (*.docx)"
            )
            if not chosen:
                return None
            path = chosen
        cfg: ReportConfig = self.report_panel.build_config()
        figs = self._build_report_figures()
        out = generate_docx_report(
            path,
            cfg,
            self._primary_study(),
            self._all_series(),
            figs,
            self.measurement_store.items,
            detection_output=self._last_detection,
        )
        self.report_panel.status_lbl.setText(f"Saved DOCX ({cfg.page_size}, {cfg.grid_layout}): {out.name}")
        self.log(f"Exported DOCX clinical report to {out}")
        return out

    # ------------------------------------------------------------------
    # ML Image Processing & Detection Integration
    # ------------------------------------------------------------------
    def _set_ml_processors(
        self,
        proc_ids: list[str],
        proc_params: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self._enabled_processor_ids = list(proc_ids)
        if proc_params is not None:
            self._processor_params = {k: dict(v) for k, v in proc_params.items()}
        params_snap = {k: dict(v) for k, v in self._processor_params.items()}
        fn = (
            (lambda arr, ids=list(proc_ids), p=params_snap: self.ml_registry.run_processors(arr, ids, p))
            if proc_ids
            else None
        )
        for vp in self.viewports:
            vp.set_ml_processor(fn)
        self.status_ml_lbl.setText(
            f"ML Filter: {', '.join(proc_ids)}" if proc_ids else "ML: Idle"
        )

    def _jump_to_ml_finding(self, slice_index: int) -> None:
        if self._cine_timer.isActive():
            self._set_cine_playing(False)
        self.active_viewport.set_slice_index(slice_index)

    def run_ml_detector(self, detector_id: str, sensitivity: float, full_volume: bool = False) -> None:
        if self._cine_timer.isActive():
            self._set_cine_playing(False)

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
                    self.ml_registry.run_processors(
                        s.pixel_array, self._enabled_processor_ids, self._processor_params
                    )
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
                    self.ml_registry.run_processors(
                        sl.pixel_array, self._enabled_processor_ids, self._processor_params
                    )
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
            self.status_ml_lbl.setText("ML: Error")
            return

        self._last_detection = result
        self.ml_panel.set_detection_output(result)
        for vp in self.viewports:
            vp.set_detection_output(result)
        self.status_ml_lbl.setText(
            f"ML: {len(result.findings)} finding(s) ({result.runtime_ms:.0f} ms)"
        )
        self._refresh_report_panel()
        self.log(f"{result.detector_name}: {len(result.findings)} finding(s) in {result.runtime_ms:.1f} ms.")

    def clear_ml_detections(self) -> None:
        self._last_detection = None
        self.ml_panel.set_detection_output(None)
        for vp in self.viewports:
            vp.set_detection_output(None)
        self.status_ml_lbl.setText("ML: Idle")
        self._refresh_report_panel()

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
        path, _ = QFileDialog.getSaveFileName(self, "Save Viewport Snapshot", "nuroview_snapshot.png", "PNG Images (*.png)")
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
    # Frameless Window Resize & State Sync
    # ------------------------------------------------------------------
    def _resize_edges_at(self, local_pos: QPoint) -> Qt.Edge:
        edges = Qt.Edge(0)
        m = self._RESIZE_MARGIN
        if local_pos.x() <= m:
            edges |= Qt.Edge.LeftEdge
        elif local_pos.x() >= self.width() - m:
            edges |= Qt.Edge.RightEdge
        if local_pos.y() <= m:
            edges |= Qt.Edge.TopEdge
        elif local_pos.y() >= self.height() - m:
            edges |= Qt.Edge.BottomEdge
        return edges

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if not self.isVisible() or self.isMaximized() or self.isFullScreen():
            return super().eventFilter(watched, event)

        et = event.type()
        if et == QEvent.Type.MouseButtonPress and hasattr(event, "globalPosition") and hasattr(event, "button"):
            if event.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
                gpos = event.globalPosition().toPoint()  # type: ignore[attr-defined]
                lpos = self.mapFromGlobal(gpos)
                if self.rect().contains(lpos):
                    edges = self._resize_edges_at(lpos)
                    if edges:
                        handle = self.windowHandle()
                        if handle is not None and handle.startSystemResize(edges):
                            return True
        return super().eventFilter(watched, event)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "title_bar"):
            self.title_bar.sync_maximize_state(self.isMaximized())
        super().changeEvent(event)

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
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._cine_timer.stop()
        if self._load_worker is not None:
            self._load_worker.cancel()
        if self._load_thread is not None and self._load_thread.isRunning():
            self._load_thread.quit()
            self._load_thread.wait(2000)
        super().closeEvent(event)
