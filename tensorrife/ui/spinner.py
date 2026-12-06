"""一个极小的转圈指示器（纯 QPainter，无外部资源）。

用途：探测文件、分析画面这些"看起来卡住"的阶段显示它，
让用户知道程序在动。
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..theme import C


class Spinner(QWidget):
    """旋转圆弧。start()/stop() 控制，尺寸固定 18px（可改）。"""

    def __init__(self, parent: QWidget | None = None, size: int = 18,
                 color: str | None = None) -> None:
        super().__init__(parent)
        self._angle = 0
        self._fixed_color = color
        self._color = QColor(color or C.get('good') or '#3FB27F')
        self.setFixedSize(size, size)
        self.setVisible(False)
        self._timer = QTimer(self)
        self._timer.setInterval(60)          # ~16 fps，够用且几乎不耗 CPU
        self._timer.timeout.connect(self._tick)

    def apply_theme(self) -> None:
        """皮肤切换后同步加载弧线颜色。"""
        self._color = QColor(self._fixed_color or C.get('good') or '#3FB27F')
        self.update()

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start()
        self.setVisible(True)

    def stop(self) -> None:
        self._timer.stop()
        self.setVisible(False)

    def _tick(self) -> None:
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(self._color)
        pen.setWidthF(2.2)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        rect = QRectF(2.5, 2.5, self.width() - 5, self.height() - 5)
        # 画 270° 的弧，留个缺口看起来像在转
        painter.drawArc(rect, int(-self._angle * 16), int(270 * 16))
        painter.end()


class BusyBar:
    """把 QProgressBar 切到"不确定"状态的小工具，省得每处都写两行。"""

    def __init__(self, bar) -> None:
        self.bar = bar
        self._saved: tuple[int, int] | None = None

    def start(self, text: str | None = None) -> None:
        if self._saved is None:
            self._saved = (self.bar.minimum(), self.bar.maximum())
        self.bar.setRange(0, 0)              # Qt 的不确定进度条
        if text is not None:
            self.bar.setFormat(text)

    def stop(self) -> None:
        if self._saved is not None:
            self.bar.setRange(*self._saved)
            self._saved = None
        self.bar.setFormat('')
