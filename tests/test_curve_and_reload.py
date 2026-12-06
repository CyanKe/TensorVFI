"""镜头内 0.5s 全程贴边曲线 + 后端智能热重载/热重启测试。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from tensorrife import config, main as app_main, media
from tensorrife.adapters import reloader
from tensorrife.domain.media_types import MediaInfo


class ShotAwareCurveTest(unittest.TestCase):
    def test_full_span_and_sharp_cut_step_no_lag(self) -> None:
        # 5.0 秒 60fps 素材（299 间隙）：
        # * 0..28（前 0.5s）全为 60fps 真实变化
        # * 29 为转场红线（t = 29/60 ≈ 0.483s）
        # * 30..298 为精确 24fps 3:2 pulldown（每 5 帧 2 次变化：T, F, T, F, F）
        n_gaps = 299
        change = [True] * 29 + [True] + [((i % 5) in (0, 2)) for i in range(n_gaps - 30)]
        cuts = [False] * n_gaps
        cuts[29] = True
        an = media.Analysis(diffs=[5.0 if c else 0.0 for c in change], fps=60.0, total_frames=300)

        xs, ys = an.curve(dup=1.0, change=change, cuts=cuts)
        self.assertAlmostEqual(xs[0], 0.0, places=4)
        self.assertAlmostEqual(xs[-1], 5.0, places=4)

        cut_t = 29 / 60.0
        left_ys = [y for x, y in zip(xs, ys) if x <= cut_t + 1e-6]
        right_ys = [y for x, y in zip(xs, ys) if x > cut_t + 1e-6]
        self.assertTrue(left_ys and all(abs(y - 60.0) < 1e-3 for y in left_ys))
        # 转场右侧第一个点（紧贴 0.483s）立即落到 24.0 fps，无斜坡滞后，且全程笔直至 5.0s
        self.assertTrue(right_ys and all(abs(y - 24.0) < 0.5 for y in right_ys))

    def test_30fps_on_twos_even_window_no_jitter(self) -> None:
        # 30fps 源的一拍二（15fps）：W 偶数对齐为 16 帧，全程应笔直为 15.0 fps
        n_gaps = 149
        change = [(i % 2 == 0) for i in range(n_gaps)]
        an = media.Analysis(diffs=[5.0 if c else 0.0 for c in change], fps=30.0, total_frames=150)
        xs, ys = an.curve(dup=1.0, change=change)
        self.assertAlmostEqual(xs[0], 0.0, places=4)
        self.assertAlmostEqual(xs[-1], 5.0, places=4)
        self.assertTrue(all(abs(y - 15.0) < 1e-3 for y in ys))

    def test_long_video_adaptive_step_caps_point_count(self) -> None:
        # 1 小时 60fps（216,000 间隙）采样点数自动受控，不会拖慢绘图
        n_gaps = 216_000
        change = [(i % 2 == 0) for i in range(n_gaps)]
        an = media.Analysis(diffs=[0.0] * n_gaps, fps=60.0, total_frames=n_gaps + 1)
        xs, ys = an.curve(dup=1.0, change=change)
        self.assertLessEqual(len(xs), 2500)
        self.assertAlmostEqual(xs[0], 0.0, places=3)
        self.assertAlmostEqual(xs[-1], (n_gaps + 1) / 60.0, places=2)


class ReloaderAndSmartRefreshTest(unittest.TestCase):
    def test_detect_changes_classifies_ui_backend_and_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'tensorrife' / 'domain').mkdir(parents=True)
            (root / 'tensorrife' / 'ui').mkdir(parents=True)
            (root / 'engine').mkdir(parents=True)
            f_dom = root / 'tensorrife' / 'domain' / 'gap.py'
            f_ui = root / 'tensorrife' / 'ui' / 'main_window.py'
            f_cfg = root / 'tensorrife' / 'config.py'
            f_eng = root / 'engine' / 'interp.py'
            for f in (f_dom, f_ui, f_cfg, f_eng):
                f.write_text('x = 1\n', encoding='utf-8')

            snap0 = reloader.snapshot_mtimes(root)
            d0 = reloader.detect_changes(root, snap0)
            self.assertFalse(d0.any_changed)
            self.assertFalse(d0.needs_restart)

            # 仅改后端 domain + engine -> 不需重启
            snap_fake = dict(snap0)
            snap_fake['tensorrife/domain/gap.py'] -= 10_000
            snap_fake['engine/interp.py'] -= 10_000
            d1 = reloader.detect_changes(root, snap_fake)
            self.assertEqual(d1.backend_changed, ['tensorrife/domain/gap.py'])
            self.assertEqual(d1.engine_changed, ['engine/interp.py'])
            self.assertEqual(d1.ui_changed, [])
            self.assertFalse(d1.needs_restart)

            # 改了 ui 或 config -> 标记需要原地热重启
            snap_fake2 = dict(snap0)
            snap_fake2['tensorrife/ui/main_window.py'] -= 10_000
            snap_fake2['tensorrife/config.py'] -= 10_000
            d2 = reloader.detect_changes(root, snap_fake2)
            self.assertTrue(d2.needs_restart)
            self.assertEqual(
                d2.ui_changed,
                ['tensorrife/config.py', 'tensorrife/ui/main_window.py'],
            )

    def test_parse_open_arg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / 'demo.mp4'
            clip.write_bytes(b'abc')
            found, cleaned = app_main._parse_open_arg(
                ['main.py', '--open', str(clip), '--flag'])
            self.assertEqual(found, clip)
            self.assertEqual(cleaned, ['main.py', '--flag'])

            missing, cleaned2 = app_main._parse_open_arg(
                ['main.py', '--open', str(Path(tmp) / 'nope.mp4')])
            self.assertIsNone(missing)
            self.assertEqual(cleaned2, ['main.py'])

    def test_real_reload_backend_in_isolated_process(self) -> None:
        import subprocess, sys
        res = subprocess.run(
            [sys.executable, '-c',
             'import tensorrife.schedule_build, tensorrife.application.render; '
             'from tensorrife.adapters import reloader; '
             'mods = reloader.reload_backend(); '
             'assert "tensorrife.schedule_build" in mods and "tensorrife.domain.policy.adaptive" in mods'],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_gui_smart_refresh_reloads_backend_and_rebuilds_curve(self) -> None:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from tensorrife.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig_cfg, orig_out, orig_cache = (
                config.CONFIG_PATH, config.OUTPUT_DIR, config.ANALYSIS_CACHE_DIR)
            config.CONFIG_PATH = root / 'config.json'
            config.OUTPUT_DIR = root / 'out'
            config.OUTPUT_DIR.mkdir()
            config.ANALYSIS_CACHE_DIR = root / 'cache'
            win = MainWindow()
            try:
                win.info = MediaInfo(
                    path=root / 'sample.mp4', width=1920, height=1080,
                    fps=60.0, frames=60, duration=1.0, codec='hevc', pix_fmt='yuv420p',
                )
                win.analysis = media.Analysis(
                    diffs=[6.0, 0.05] * 29 + [6.0],
                    fps=60.0,
                    total_frames=60,
                    chroma=[0.1] * 59,
                )
                win._build_schedule()
                win._render_analysis()

                # 触发一次无前端改动的智能刷新 → 原地热重载后端并重绘曲线
                with patch.object(reloader, 'reload_backend', return_value=['tensorrife.schedule_build']) as mock_rl:
                    win._smart_refresh(force_restart=False)
                mock_rl.assert_called_once()
                self.assertIn('已热重载后端', win.status_label.text())
                self.assertIn('0.5 秒镜头内滑窗', win.curve_hint.text())
                self.assertIsNotNone(win._sched)
            finally:
                win.close()
                config.CONFIG_PATH = orig_cfg
                config.OUTPUT_DIR = orig_out
                config.ANALYSIS_CACHE_DIR = orig_cache
                app.processEvents()


if __name__ == '__main__':
    unittest.main()
