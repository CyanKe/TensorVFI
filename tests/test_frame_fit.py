"""分析画面里背景帧的贴合规则：必须"整幅可见 + 不变形"。

历史行为是 cover（裁掉多余部分铺满），用户明确要求改成 contain：
长宽都不超过绘图区。这个测试守两件事：

1. 画面完整落在绘图区内（不裁切）
2. 画面长宽比与源一致（不拉伸）

Qt 在离屏模式下也能算这些几何量，所以不需要真显示窗口。
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PySide6.QtGui import QColor, QImage, QPixmap
    from PySide6.QtWidgets import QApplication
    HAS_QT = True
except Exception:                                    # noqa: BLE001
    HAS_QT = False


def _app():
    return QApplication.instance() or QApplication([])


@unittest.skipUnless(HAS_QT, '需要 PySide6')
class FrameFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _app()

    def _geometry(self, img_w: int, img_h: int, view_w: int, view_h: int):
        from tensorrife.ui.curve import CurveView

        curve = CurveView()
        curve.resize(view_w, view_h)
        curve.show()
        _app().processEvents()
        curve.set_data([i * 0.04 for i in range(600)], [2.0] * 600, 240.0, 24.0)
        _app().processEvents()
        image = QImage(img_w, img_h, QImage.Format_RGB32)
        image.fill(QColor('#ff0000'))
        curve.set_frame(QPixmap.fromImage(image))
        _app().processEvents()
        curve._place_frame()
        _app().processEvents()
        rect = curve._frame_item.sceneBoundingRect()
        box = curve.fps_plot.getPlotItem().vb.sceneBoundingRect()
        curve.deleteLater()
        return rect, box

    def test_landscape_into_wide_box(self) -> None:
        rect, box = self._geometry(1920, 1080, 900, 420)
        self.assertAlmostEqual(rect.width() / rect.height(), 16 / 9, delta=0.02)
        self.assertLessEqual(rect.height(), box.height() + 1)

    def test_portrait_into_wide_box(self) -> None:
        rect, box = self._geometry(1080, 1920, 900, 420)
        self.assertAlmostEqual(rect.width() / rect.height(), 1080 / 1920, delta=0.02)
        self.assertGreater(rect.width(), 0)
        self.assertGreater(rect.height(), 0)

    def test_square_into_wide_box(self) -> None:
        rect, _box = self._geometry(1000, 1000, 900, 420)
        self.assertAlmostEqual(rect.width() / rect.height(), 1.0, delta=0.02)

    def test_always_inside_box(self) -> None:
        for img in ((1920, 1080), (1080, 1920), (1000, 1000), (3840, 2160)):
            with self.subTest(image=img):
                rect, box = self._geometry(*img, 880, 400)
                self.assertGreaterEqual(rect.left(), box.left() - 1)
                self.assertLessEqual(rect.right(), box.right() + 1)
                self.assertGreaterEqual(rect.top(), box.top() - 1)
                self.assertLessEqual(rect.bottom(), box.bottom() + 1)

    def test_fit_uses_one_dimension_fully(self) -> None:
        """contain 应该至少顶满一个方向，否则就是白缩了一圈。"""
        rect, box = self._geometry(1920, 1080, 900, 420)
        fill_w = rect.width() / box.width()
        fill_h = rect.height() / box.height()
        self.assertGreater(max(fill_w, fill_h), 0.97)


if __name__ == '__main__':
    unittest.main()
