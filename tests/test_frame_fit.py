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
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QPixmap, QWheelEvent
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

    def _make_curve_with_frame(self, span: float = 318.83, fps: float = 60.0):
        from tensorrife.ui.curve import CurveView

        curve = CurveView()
        curve.resize(900, 480)
        curve.show()
        _app().processEvents()
        xs = [i * (span / 500.0) for i in range(501)]
        ys = [fps] * 501
        curve.set_data(xs, ys, target_fps=fps, duration=span,
                       density=[0.1] * 200, source_fps=fps)
        image = QImage(960, 540, QImage.Format_RGB32)
        image.fill(QColor('#4488cc'))
        curve.set_frame(QPixmap.fromImage(image))
        _app().processEvents()
        return curve

    def _assert_frame_healthy(self, curve, expected_aspect: float = 16 / 9) -> None:
        rect = curve._frame_item.sceneBoundingRect()
        box = curve.fps_plot.getPlotItem().vb.sceneBoundingRect()
        self.assertGreater(rect.width(), 10.0)
        self.assertGreater(rect.height(), 10.0)
        self.assertAlmostEqual(rect.width() / rect.height(), expected_aspect, delta=0.03)
        self.assertGreaterEqual(rect.left(), box.left() - 2.0)
        self.assertLessEqual(rect.right(), box.right() + 2.0)
        self.assertGreaterEqual(rect.top(), box.top() - 2.0)
        self.assertLessEqual(rect.bottom(), box.bottom() + 2.0)

    def test_extreme_wheel_zoom_after_focus_never_squashes_preview(self) -> None:
        """定位指定时刻后连续滚轮缩小/放大，X 轴严格受限且预览图始终保持原始长宽比。"""
        span = 318.83
        curve = self._make_curve_with_frame(span=span, fps=60.0)
        try:
            curve.focus_time(15584 / 60.0)
            _app().processEvents()
            vb = curve.fps_plot.getPlotItem().vb
            vp = curve.fps_plot.viewport()
            center = QPointF(vp.width() * 0.5, vp.height() * 0.5)

            # 连续 100 次缩小滚轮：绝不能炸到 ±1e7 或压扁预览图
            for _ in range(100):
                ev = QWheelEvent(center, center, QPoint(0, 0), QPoint(0, -120),
                                 Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
                QApplication.sendEvent(vp, ev)
            _app().processEvents()
            (x0, x1), _ = vb.viewRange()
            self.assertGreaterEqual(x0, -span * 0.02 - 0.1)
            self.assertLessEqual(x1, span * 1.02 + 0.1)
            self._assert_frame_healthy(curve)

            # 连续 200 次放大滚轮：绝不能缩到 1e-9 导致预览图被拉爆
            for _ in range(200):
                ev = QWheelEvent(center, center, QPoint(0, 0), QPoint(0, 120),
                                 Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
                QApplication.sendEvent(vp, ev)
            _app().processEvents()
            (x0, x1), _ = vb.viewRange()
            self.assertGreaterEqual(x1 - x0, 0.049)
            self._assert_frame_healthy(curve)

            # 再连续 100 次缩小滚轮回到全景 + 极端平移测试
            for _ in range(100):
                ev = QWheelEvent(center, center, QPoint(0, 0), QPoint(0, -120),
                                 Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
                QApplication.sendEvent(vp, ev)
            vb.translateBy(x=-1e5)
            vb.translateBy(x=1e5)
            _app().processEvents()
            (x0, x1), _ = vb.viewRange()
            self.assertGreaterEqual(x0, -span * 0.02 - 0.1)
            self.assertLessEqual(x1, span * 1.02 + 0.1)
            self._assert_frame_healthy(curve)
        finally:
            curve.deleteLater()
            _app().processEvents()

    def test_resize_preserves_frame_aspect_ratio(self) -> None:
        """窗口或面板高度变化时，vb.sigResized 必须立即重算预览图比例。"""
        curve = self._make_curve_with_frame(span=120.0, fps=60.0)
        try:
            for size in ((500, 480), (500, 720), (1100, 360)):
                with self.subTest(size=size):
                    curve.resize(*size)
                    _app().processEvents()
                    self._assert_frame_healthy(curve)
        finally:
            curve.deleteLater()
            _app().processEvents()

    def test_focus_time_pans_zoomed_view_and_marks_pinned_line(self) -> None:
        """放大状态点击定位烂帧时，自动平移时间线到目标时刻并保持预览比例。"""
        curve = self._make_curve_with_frame(span=318.83, fps=60.0)
        try:
            curve.fps_plot.setXRange(10.0, 30.0, padding=0.0)
            _app().processEvents()
            target_t = 259.73
            curve.focus_time(target_t)
            _app().processEvents()
            (x0, x1), _ = curve.fps_plot.getPlotItem().vb.viewRange()
            self.assertLess(x0, target_t)
            self.assertGreater(x1, target_t)
            self.assertAlmostEqual(x1 - x0, 20.0, delta=0.5)
            self.assertTrue(curve._pinned_line.isVisible())
            self.assertAlmostEqual(curve._pinned_line.value(), target_t, delta=1e-3)
            self._assert_frame_healthy(curve)
        finally:
            curve.deleteLater()
            _app().processEvents()


if __name__ == '__main__':
    unittest.main()
