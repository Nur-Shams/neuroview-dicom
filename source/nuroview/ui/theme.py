"""VS Code-inspired Dark+ and Light+ Qt Style Sheets (QSS) for nuroView."""

from __future__ import annotations

DARK_THEME_QSS = """
/* === Global Base (VS Code Dark+ Clinical) === */
QMainWindow, QDialog {
    background-color: #1E1E1E;
    color: #CCCCCC;
    font-family: "Segoe UI", "Inter", "Ubuntu", "Helvetica Neue", sans-serif;
    font-size: 12px;
}
QMainWindow {
    border: 1px solid #3C3C3C;
}

QWidget {
    color: #CCCCCC;
    selection-background-color: #094771;
    selection-color: #FFFFFF;
}

/* === Unified Frameless Title & Menu Bar (VS Code Style) === */
QWidget#TitleMenuBar {
    background-color: #2B2B2E;
    border-bottom: 1px solid #1A1A1A;
}
QLabel#WindowTitleLabel {
    color: #9DA5B4;
    font-size: 12px;
    font-weight: 500;
    background: transparent;
}
QToolButton#WinControlBtn {
    background-color: transparent;
    border: none;
    border-radius: 0px;
    padding: 0px;
}
QToolButton#WinControlBtn:hover {
    background-color: #3E3E44;
    border: none;
}
QToolButton#WinControlBtn:pressed {
    background-color: #4E4E56;
}
QToolButton#WinCloseBtn {
    background-color: transparent;
    border: none;
    border-radius: 0px;
    padding: 0px;
}
QToolButton#WinCloseBtn:hover {
    background-color: #E81123;
    border: none;
}
QToolButton#WinCloseBtn:pressed {
    background-color: #B80E1C;
}

/* === Menu Bar === */
QMenuBar, QMenuBar#InlineMenuBar {
    background-color: transparent;
    color: #CCCCCC;
    border: none;
    padding: 3px 4px;
    spacing: 2px;
}
QMenuBar::item {
    background: transparent;
    padding: 4px 9px;
    border-radius: 4px;
}
QMenuBar::item:selected, QMenuBar::item:pressed {
    background-color: #3E3E42;
    color: #FFFFFF;
}
QMenu {
    background-color: #252526;
    color: #CCCCCC;
    border: 1px solid #454545;
    padding: 4px 0px;
}
QMenu::item {
    padding: 6px 26px 6px 20px;
}
QMenu::item:selected {
    background-color: #094771;
    color: #FFFFFF;
}
QMenu::separator {
    height: 1px;
    background: #3E3E42;
    margin: 4px 10px;
}

/* === Top Toolbar === */
QToolBar {
    background-color: #252526;
    border-bottom: 1px solid #1A1A1A;
    spacing: 3px;
    padding: 3px 6px;
}
QToolBar::separator {
    width: 1px;
    background-color: #3E3E42;
    margin: 4px 5px;
}
QToolButton {
    background-color: transparent;
    color: #CCCCCC;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px 4px;
    min-width: 24px;
    min-height: 24px;
}
QToolButton:hover {
    background-color: #37373D;
    border: 1px solid #4A4A52;
    color: #FFFFFF;
}
QToolButton:checked {
    background-color: #0E639C;
    border: 1px solid #1177BB;
    color: #FFFFFF;
}
QToolButton:pressed {
    background-color: #094771;
}

/* === Activity Bar (Left Slim Icon Rail) === */
QWidget#ActivityBar {
    background-color: #333333;
    border-right: 1px solid #252526;
}
QToolButton#ActivityButton {
    background-color: transparent;
    border: none;
    border-left: 2px solid transparent;
    border-radius: 0px;
    padding: 10px 0px;
    min-width: 46px;
    min-height: 44px;
}
QToolButton#ActivityButton:hover {
    background-color: #3E3E42;
}
QToolButton#ActivityButton:checked {
    background-color: #252526;
    border-left: 2px solid #007ACC;
}

/* === Side Panel === */
QWidget#SideBar, QWidget#SideBarContent {
    background-color: #252526;
    border-right: 1px solid #1B1B1B;
}
QWidget#SideBarContent {
    border: none;
}
QFrame#ParamSubPanel {
    background-color: #252528;
    border-left: 2px solid #007ACC;
    border-radius: 3px;
}
QLabel#PanelTitle {
    color: #BBBBBB;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
    padding: 8px 10px 6px 10px;
    background-color: #252526;
    border-bottom: 1px solid #333333;
}
QLabel#SectionHeader {
    color: #9CDCFE;
    font-size: 11px;
    font-weight: 600;
    padding: 6px 2px 2px 2px;
}

/* === Group Boxes & Cards === */
QGroupBox {
    background-color: #2D2D30;
    border: 1px solid #3E3E42;
    border-radius: 6px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #D4D4D4;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    color: #4FC1FF;
    font-size: 11px;
}

/* === Push Buttons === */
QPushButton {
    background-color: #3C3C3C;
    color: #E0E0E0;
    border: 1px solid #4E4E54;
    border-radius: 4px;
    padding: 5px 10px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #4A4A50;
    border-color: #606068;
    color: #FFFFFF;
}
QPushButton:pressed {
    background-color: #2D2D30;
}
QPushButton:checked {
    background-color: #0E639C;
    border-color: #1177BB;
    color: #FFFFFF;
}
QPushButton#PrimaryButton {
    background-color: #0E639C;
    border: 1px solid #1177BB;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#PrimaryButton:hover {
    background-color: #1177BB;
}
QPushButton#DangerButton {
    background-color: #5A1D1D;
    border: 1px solid #8C2F2F;
    color: #FFD6D6;
}
QPushButton#DangerButton:hover {
    background-color: #7A2626;
}

/* === Inputs, Combos, Sliders === */
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #3C3C3C;
    color: #E0E0E0;
    border: 1px solid #4A4A50;
    border-radius: 4px;
    padding: 4px 7px;
    min-height: 22px;
}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #007ACC;
    background-color: #333337;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #252526;
    color: #E0E0E0;
    border: 1px solid #454545;
    selection-background-color: #094771;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #3E3E42;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #007ACC;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #E0E0E0;
    border: 1px solid #007ACC;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}

/* === Trees, Lists, Tables === */
QTreeWidget, QListWidget, QTableWidget {
    background-color: #1E1E1E;
    alternate-background-color: #242426;
    color: #D4D4D4;
    border: 1px solid #333333;
    border-radius: 4px;
    outline: none;
}
QTreeWidget::item, QListWidget::item {
    padding: 4px 6px;
    border-radius: 3px;
}
QTreeWidget::item:hover, QListWidget::item:hover {
    background-color: #2A2D2E;
}
QTreeWidget::item:selected, QListWidget::item:selected {
    background-color: #094771;
    color: #FFFFFF;
}
QHeaderView::section {
    background-color: #2D2D30;
    color: #CCCCCC;
    padding: 4px 6px;
    border: none;
    border-right: 1px solid #3E3E42;
    border-bottom: 1px solid #3E3E42;
    font-weight: 600;
    font-size: 11px;
}

/* === ScrollArea === */
QScrollArea {
    background: transparent;
    border: none;
}

/* === Splitters & Scrollbars === */
QSplitter::handle {
    background-color: #2D2D30;
}
QSplitter::handle:hover {
    background-color: #007ACC;
}
QScrollBar:vertical {
    background: #1E1E1E;
    width: 10px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #424242;
    min-height: 24px;
    border-radius: 4px;
    margin: 2px;
}
QScrollBar::handle:vertical:hover {
    background: #5A5A5A;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: #1E1E1E;
    height: 10px;
}
QScrollBar::handle:horizontal {
    background: #424242;
    min-width: 24px;
    border-radius: 4px;
    margin: 2px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

/* === VS Code Status Bar === */
QStatusBar {
    background-color: #007ACC;
    color: #FFFFFF;
    font-size: 11px;
    min-height: 22px;
}
QStatusBar QLabel {
    color: #FFFFFF;
    padding: 0px 8px;
    font-size: 11px;
}
QStatusBar::item {
    border: none;
}

/* === Checkboxes & Radio Buttons === */
QCheckBox, QRadioButton {
    spacing: 6px;
    color: #D4D4D4;
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #5A5A60;
    background-color: #2D2D30;
    border-radius: 3px;
}
QRadioButton::indicator {
    border-radius: 7px;
}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {
    background-color: #007ACC;
    border-color: #007ACC;
}
"""

LIGHT_THEME_QSS = """
QMainWindow, QDialog {
    background-color: #F3F3F3;
    color: #222222;
    font-family: "Segoe UI", "Inter", "Ubuntu", "Helvetica Neue", sans-serif;
    font-size: 12px;
}
QWidget {
    color: #222222;
    selection-background-color: #0060C0;
    selection-color: #FFFFFF;
}
QWidget#TitleMenuBar {
    background-color: #E5E5E5;
    border-bottom: 1px solid #CCCCCC;
}
QLabel#WindowTitleLabel {
    color: #555555;
    font-size: 12px;
    font-weight: 500;
    background: transparent;
}
QToolButton#WinControlBtn {
    background-color: transparent;
    border: none;
    border-radius: 0px;
}
QToolButton#WinControlBtn:hover {
    background-color: #D4D4D4;
}
QToolButton#WinCloseBtn {
    background-color: transparent;
    border: none;
    border-radius: 0px;
}
QToolButton#WinCloseBtn:hover {
    background-color: #E81123;
}
QMenuBar, QMenuBar#InlineMenuBar {
    background-color: transparent;
    color: #222222;
    border: none;
    padding: 3px 4px;
}
QMenuBar::item {
    background: transparent;
    padding: 4px 9px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #D6D6D6;
}
QMenu {
    background-color: #FFFFFF;
    color: #222222;
    border: 1px solid #CCCCCC;
}
QMenu::item:selected {
    background-color: #0060C0;
    color: #FFFFFF;
}
QToolBar {
    background-color: #EFEFEF;
    border-bottom: 1px solid #D4D4D4;
    spacing: 3px;
    padding: 3px 6px;
}
QToolButton {
    background: transparent;
    color: #333333;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px 4px;
    min-width: 24px;
    min-height: 24px;
}
QToolButton:hover {
    background-color: #E0E0E0;
}
QToolButton:checked {
    background-color: #007ACC;
    color: #FFFFFF;
}
QWidget#ActivityBar {
    background-color: #2C2C2C;
}
QToolButton#ActivityButton {
    background-color: transparent;
    border: none;
    border-left: 2px solid transparent;
    min-width: 46px;
    min-height: 44px;
}
QToolButton#ActivityButton:hover {
    background-color: #3A3A3D;
}
QToolButton#ActivityButton:checked {
    background-color: #1E1E1E;
    border-left: 2px solid #007ACC;
}
QWidget#SideBar, QWidget#SideBarContent {
    background-color: #F3F3F3;
    border-right: 1px solid #D4D4D4;
}
QWidget#SideBarContent {
    border: none;
}
QFrame#ParamSubPanel {
    background-color: #F5F7FA;
    border-left: 2px solid #007ACC;
    border-radius: 3px;
}
QScrollArea {
    background: transparent;
    border: none;
}
QLabel#PanelTitle {
    color: #444444;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
    padding: 8px 10px 6px 10px;
    border-bottom: 1px solid #DCDCDC;
}
QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #D4D4D4;
    border-radius: 6px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #005FB8;
    font-size: 11px;
}
QPushButton {
    background-color: #FFFFFF;
    color: #222222;
    border: 1px solid #C8C8C8;
    border-radius: 4px;
    padding: 5px 10px;
}
QPushButton:hover {
    background-color: #EAEAEA;
}
QPushButton#PrimaryButton {
    background-color: #007ACC;
    border-color: #0063A5;
    color: #FFFFFF;
}
QPushButton#DangerButton {
    background-color: #D32F2F;
    border: 1px solid #B71C1C;
    color: #FFFFFF;
}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    color: #222222;
    border: 1px solid #C8C8C8;
    border-radius: 4px;
    padding: 4px 7px;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #D0D0D0;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #007ACC;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 1px solid #007ACC;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #999999;
    background-color: #FFFFFF;
    border-radius: 3px;
}
QRadioButton::indicator {
    border-radius: 7px;
}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {
    background-color: #007ACC;
    border-color: #007ACC;
}
QScrollBar:vertical {
    background: #EDEDED;
    width: 10px;
}
QScrollBar::handle:vertical {
    background: #B8B8B8;
    min-height: 24px;
    border-radius: 4px;
    margin: 2px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: #EDEDED;
    height: 10px;
}
QScrollBar::handle:horizontal {
    background: #B8B8B8;
    min-width: 24px;
    border-radius: 4px;
    margin: 2px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
QTreeWidget, QListWidget, QTableWidget {
    background-color: #FFFFFF;
    alternate-background-color: #F7F7F7;
    color: #222222;
    border: 1px solid #D4D4D4;
}
QHeaderView::section {
    background-color: #EAEAEA;
    color: #333333;
    padding: 4px 6px;
    border: none;
    border-right: 1px solid #D4D4D4;
    border-bottom: 1px solid #D4D4D4;
}
QStatusBar {
    background-color: #007ACC;
    color: #FFFFFF;
    min-height: 22px;
}
QStatusBar QLabel {
    color: #FFFFFF;
    padding: 0px 8px;
}
"""
