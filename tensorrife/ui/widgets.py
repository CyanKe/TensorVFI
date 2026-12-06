"""可复用的小部件。"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from ..theme import C


class Card(QFrame):
    """带标题的圆角面板。"""

    def __init__(self, title: str = '', hint: str = '', parent=None):
        super().__init__(parent)
        self.setObjectName('Card')
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(16, 13, 16, 15)
        self._root.setSpacing(11)

        if title:
            self.header = head = QHBoxLayout()
            head.setSpacing(8)
            self.title_label = QLabel(title)
            self.title_label.setObjectName('CardTitle')
            head.addWidget(self.title_label)
            head.addStretch(1)
            self.hint_label = QLabel(hint)
            self.hint_label.setObjectName('CardHint')
            head.addWidget(self.hint_label)
            self._root.addLayout(head)

    def body(self) -> QVBoxLayout:
        return self._root

    def add(self, widget: QWidget) -> QWidget:
        self._root.addWidget(widget)
        return widget

    def add_layout(self, layout) -> None:
        self._root.addLayout(layout)


class StatTile(QWidget):
    """大数字 + 小标签，用来展示分析结果。"""

    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self._label = label
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(1)
        self.value_label = QLabel('—')
        self.value_label.setObjectName('StatValue')
        self.caption = QLabel(label)
        self.caption.setObjectName('CardHint')
        box.addWidget(self.value_label)
        box.addWidget(self.caption)

    def set(self, value: str, color: str | None = None) -> None:
        self.value_label.setText(value)
        self.value_label.setStyleSheet(f'color: {color};' if color else '')

    def reset(self) -> None:
        self.set('—')
        self.caption.setText(self._label)


class Segmented(QWidget):
    """一排互斥的分段按钮。"""

    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self._shell = QFrame()
        self.apply_theme()
        inner = QHBoxLayout(self._shell)
        inner.setContentsMargins(3, 3, 3, 3)
        inner.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._keys: list[str] = []
        for key, label in options:
            button = QPushButton(label)
            button.setObjectName('Segment')
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            self._group.addButton(button)
            self._keys.append(key)
            inner.addWidget(button)
            button.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
        row.addWidget(self._shell)
        if options:
            self.set(options[0][0])

    def apply_theme(self) -> None:
        self._shell.setStyleSheet(
            'QFrame {'
            f' background: {C["shell_bg"]};'
            f' border: 1px solid {C["border"]};'
            f' border-radius: {C["radius_shell"]};'
            ' }')

    def set(self, key: str) -> None:
        for button, name in zip(self._group.buttons(), self._keys):
            button.setChecked(name == key)

    def current(self) -> str:
        for button, name in zip(self._group.buttons(), self._keys):
            if button.isChecked():
                return name
        return self._keys[0] if self._keys else ''


class FieldRow(QWidget):
    """左标签右控件的一行。"""

    def __init__(self, label: str, widget: QWidget, hint: str = '', parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.label = QLabel(label)
        self.label.setObjectName('FieldLabel')
        self.label.setFixedWidth(74)
        row.addWidget(self.label)
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row.addWidget(widget, 1)
        self.hint_label: QLabel | None = None
        if hint:
            tip = QLabel(hint)
            tip.setObjectName('CardHint')
            row.addWidget(tip)
            self.hint_label = tip


class DropEdit(QWidget):
    """可拖放的路径输入框（内部是 QLineEdit#Drop）。"""

    pathDropped = Signal(str)
    clicked = Signal()

    def __init__(self, placeholder: str, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QLineEdit
        self.edit = QLineEdit()
        self.edit.setObjectName('Drop')
        self.edit.setPlaceholderText(placeholder)
        self.edit.setReadOnly(True)
        self.edit.setCursor(Qt.PointingHandCursor)
        self.edit.setMinimumHeight(34)
        self.edit.mousePressEvent = lambda event: self.clicked.emit()  # type: ignore
        shortcut = QShortcut(self.edit)
        shortcut.setKeys([QKeySequence(Qt.Key_Return), QKeySequence(Qt.Key_Enter)])
        shortcut.setContext(Qt.WidgetShortcut)
        shortcut.activated.connect(self.clicked)
        self.setAcceptDrops(True)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.edit)

    def text(self) -> str:
        return self.edit.text()

    def setText(self, text: str) -> None:
        self.edit.setText(text)
        self.edit.setToolTip(text)
        self.edit.setCursorPosition(0)

    def dragEnterEvent(self, event):  # noqa: N802
        if event.mimeData().hasUrls():
            self.edit.setProperty('hot', 'true')
            self.edit.style().unpolish(self.edit)
            self.edit.style().polish(self.edit)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):  # noqa: N802
        self.edit.setProperty('hot', 'false')
        self.edit.style().unpolish(self.edit)
        self.edit.style().polish(self.edit)

    def dropEvent(self, event):  # noqa: N802
        self.dragLeaveEvent(event)
        urls = event.mimeData().urls()
        if urls:
            self.pathDropped.emit(urls[0].toLocalFile())
            event.acceptProposedAction()


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName('Divider')
    line.setFixedHeight(1)
    return line


def badge(text: str, kind: str = '') -> QLabel:
    label = QLabel(text)
    label.setObjectName({'good': 'BadgeGood', 'warn': 'BadgeWarn'}.get(kind, 'Badge'))
    return label
