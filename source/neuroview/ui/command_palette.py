"""VS Code-style Ctrl+Shift+P Command Palette with instant fuzzy filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)


@dataclass
class PaletteCommand:
    id: str
    title: str
    category: str
    shortcut: str
    callback: Callable[[], None]


class CommandPaletteDialog(QDialog):
    """Floating keyboard-first command palette modeled after VS Code."""

    def __init__(self, commands: list[PaletteCommand], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CommandPalette")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Popup)
        self.setFixedWidth(540)
        self._commands = commands

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("Type a command (e.g. MPR, Lesion, Cobb, Window, Theme, Demo)...")
        self.search_input.textChanged.connect(self._filter)
        layout.addWidget(self.search_input)

        self.list_widget = QListWidget(self)
        self.list_widget.setMaximumHeight(320)
        self.list_widget.itemActivated.connect(self._execute_selected)
        layout.addWidget(self.list_widget)

        self._filter("")
        self.search_input.setFocus()

    def _filter(self, query: str) -> None:
        q = query.strip().lower()
        self.list_widget.clear()
        for cmd in self._commands:
            hay = f"{cmd.category}: {cmd.title} {cmd.shortcut}".lower()
            if not q or all(tok in hay for tok in q.split()):
                label = f"[{cmd.category}]  {cmd.title}"
                if cmd.shortcut:
                    label += f"    ({cmd.shortcut})"
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, cmd)
                self.list_widget.addItem(item)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _execute_selected(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        cmd: PaletteCommand = item.data(Qt.ItemDataRole.UserRole)
        self.accept()
        if cmd and cmd.callback:
            cmd.callback()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.reject()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._execute_selected()
            return
        if key == Qt.Key.Key_Down:
            row = min(self.list_widget.currentRow() + 1, self.list_widget.count() - 1)
            self.list_widget.setCurrentRow(row)
            return
        if key == Qt.Key.Key_Up:
            row = max(self.list_widget.currentRow() - 1, 0)
            self.list_widget.setCurrentRow(row)
            return
        super().keyPressEvent(event)
