"""VS Code-style unified frameless Title + Menu Bar with right-side Minimize/Maximize/Close buttons."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenuBar, QToolButton, QWidget

from nuroview.ui.icons import get_app_logo_pixmap, get_icon


class CustomTitleMenuBar(QWidget):
    """Unified dark/light title & menu bar eliminating the native white Windows title header."""

    def __init__(self, menu_bar: QMenuBar, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TitleMenuBar")
        self.setFixedHeight(34)

        self._drag_offset: QPoint | None = None
        self._dark: bool = True

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 0, 0)
        layout.setSpacing(6)

        # 1. Left: nuroView product logo + crisp brand wordmark
        self.logo_lbl = QLabel(self)
        self.logo_lbl.setPixmap(get_app_logo_pixmap(20))
        self.logo_lbl.setFixedSize(22, 22)
        self.logo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.logo_lbl)

        self.brand_lbl = QLabel(self)
        self.brand_lbl.setObjectName("BrandLabel")
        self.brand_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._update_brand_html(dark=True)
        layout.addWidget(self.brand_lbl)

        # 2. Integrated Menu Bar (File, View, Tools, ML / AI)
        self.menu_bar = menu_bar
        self.menu_bar.setObjectName("InlineMenuBar")
        layout.addWidget(self.menu_bar)

        # 3. Draggable Center Title Readout
        layout.addStretch(1)
        self.title_lbl = QLabel("nuroView", self)
        self.title_lbl.setObjectName("WindowTitleLabel")
        self.title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.title_lbl)
        layout.addStretch(1)

        # 4. Right: Native-feel Minimize / Maximize-Restore / Close buttons
        self.min_btn = QToolButton(self)
        self.min_btn.setObjectName("WinControlBtn")
        self.min_btn.setToolTip("Minimize")
        self.min_btn.setFixedSize(44, 34)
        self.min_btn.setIconSize(QSize(14, 14))
        self.min_btn.clicked.connect(self._on_minimize)

        self.max_btn = QToolButton(self)
        self.max_btn.setObjectName("WinControlBtn")
        self.max_btn.setToolTip("Maximize")
        self.max_btn.setFixedSize(44, 34)
        self.max_btn.setIconSize(QSize(14, 14))
        self.max_btn.clicked.connect(self._on_toggle_maximize)

        self.close_btn = QToolButton(self)
        self.close_btn.setObjectName("WinCloseBtn")
        self.close_btn.setToolTip("Close")
        self.close_btn.setFixedSize(46, 34)
        self.close_btn.setIconSize(QSize(14, 14))
        self.close_btn.clicked.connect(self._on_close)

        layout.addWidget(self.min_btn)
        layout.addWidget(self.max_btn)
        layout.addWidget(self.close_btn)

        self._refresh_control_icons()

    def _update_brand_html(self, dark: bool) -> None:
        accent = "#38BDF8" if dark else "#007ACC"
        main_col = "#F0F6FC" if dark else "#1E1E1E"
        self.brand_lbl.setText(
            f'<span style="color:{accent}; font-weight:700; font-size:13px;">nuro</span>'
            f'<span style="color:{main_col}; font-weight:600; font-size:13px;">View</span>'
        )

    def set_theme_dark(self, dark: bool) -> None:
        self._dark = dark
        self._update_brand_html(dark=dark)
        self._refresh_control_icons()

    def set_title_text(self, text: str) -> None:
        self.title_lbl.setText(text)

    def sync_maximize_state(self, is_maximized: bool) -> None:
        col = "#D4D4D4" if self._dark else "#333333"
        self.max_btn.setIcon(get_icon("win_restore" if is_maximized else "win_max", col, 14))
        self.max_btn.setToolTip("Restore Down" if is_maximized else "Maximize")

    def _refresh_control_icons(self) -> None:
        col = "#D4D4D4" if self._dark else "#333333"
        self.min_btn.setIcon(get_icon("win_min", col, 14))
        win = self.window()
        is_max = bool(win.isMaximized()) if win is not None else False
        self.max_btn.setIcon(get_icon("win_restore" if is_max else "win_max", col, 14))
        self.close_btn.setIcon(get_icon("win_close", col, 14))

    def _on_minimize(self) -> None:
        win = self.window()
        if win is not None:
            win.showMinimized()

    def _on_toggle_maximize(self) -> None:
        win = self.window()
        if win is None:
            return
        if win.isMaximized():
            win.showNormal()
        else:
            win.showMaximized()
        self.sync_maximize_state(win.isMaximized())

    def _on_close(self) -> None:
        win = self.window()
        if win is not None:
            win.close()

    def _is_interactive_child(self, pos: QPoint) -> bool:
        child = self.childAt(pos)
        return child in (self.menu_bar, self.min_btn, self.max_btn, self.close_btn)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._is_interactive_child(event.position().toPoint()):
            win = self.window()
            if win is not None:
                handle = win.windowHandle()
                if handle is not None and handle.startSystemMove():
                    event.accept()
                    return
                self._drag_offset = event.globalPosition().toPoint() - win.frameGeometry().topLeft()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            win = self.window()
            if win is not None and not win.isMaximized():
                win.move(event.globalPosition().toPoint() - self._drag_offset)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._is_interactive_child(event.position().toPoint()):
            self._on_toggle_maximize()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
