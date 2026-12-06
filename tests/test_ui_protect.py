"""UI 保护框 + 重复间隙自动差分贴回单元测试（领域 / 缓存 / 渲染计划 / GUI）。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from tensorrife import config, media
from tensorrife.adapters import analysis_store
from tensorrife.application.render import RenderOptions, plan_render
from tensorrife.domain.media_types import MediaInfo
from tensorrife.domain.ui_mask import (
    UiBox,
    format_ui_boxes_arg,
    normalize_ui_boxes,
    parse_ui_boxes_arg,
)


class UiProtectDomainAndPlanTest(unittest.TestCase):
    def test_ui_box_normalize_and_arg_roundtrip(self) -> None:
        raw = [
            UiBox(0.3, 0.1, 0.1, 0.02),   # 反转坐标自动规整
            UiBox(0.5, 0.5, 0.501, 0.501),  # 过小忽略
            UiBox(-0.1, 0.8, 1.2, 0.95),  # 越界裁切
        ]
        norm = normalize_ui_boxes(raw)
        self.assertEqual(len(norm), 2)
        self.assertEqual(norm[0], UiBox(0.1, 0.02, 0.3, 0.1))
        self.assertEqual(norm[1], UiBox(0.0, 0.8, 1.0, 0.95))

        arg = format_ui_boxes_arg(norm)
        parsed = parse_ui_boxes_arg(arg)
        self.assertEqual(parsed, norm)

    def test_config_and_render_plan_ui_protect_args(self) -> None:
        c = config.sanitize({'ui_protect_mode': 'boxes', 'ui_diff_thr': 12.5})
        self.assertEqual(c['ui_protect_mode'], 'boxes')
        self.assertAlmostEqual(c['ui_diff_thr'], 12.5, places=3)
        c2 = config.sanitize({'ui_protect_mode': 'invalid', 'ui_diff_thr': 999.0})
        self.assertEqual(c2['ui_protect_mode'], 'off')
        self.assertAlmostEqual(c2['ui_diff_thr'], 40.0, places=3)

        # boxes 模式带框 → 输出 --ui-protect boxes --ui-boxes ...
        p_box = plan_render(RenderOptions(
            mode='auto', source=Path('a.mp4'), output=Path('b.mp4'),
            model='4.22_lite', cq=18, dup_thr=0.5, scene_thr=20.0,
            schedule=Path('s.csv'), schedule_valid=True,
            ui_protect_mode='boxes',
            ui_boxes=(UiBox(0.1, 0.05, 0.4, 0.15),),
            ui_diff_thr=10.0,
        ))
        self.assertIsNone(p_box.error)
        self.assertIn('--ui-protect', p_box.args)
        self.assertIn('boxes', p_box.args)
        self.assertIn('--ui-boxes', p_box.args)

        # boxes 模式无框 → 不传 --ui-protect 并给出提示
        p_empty = plan_render(RenderOptions(
            mode='auto', source=Path('a.mp4'), output=Path('b.mp4'),
            model='4.22_lite', cq=18, dup_thr=0.5, scene_thr=20.0,
            schedule=Path('s.csv'), schedule_valid=True,
            ui_protect_mode='boxes',
            ui_boxes=(),
        ))
        self.assertNotIn('--ui-protect', p_empty.args)
        self.assertTrue(any('尚未在预览图上框选' in n for n in p_empty.notes))

        # auto 全图自动差分模式 → 无需框直接输出 --ui-protect auto
        p_auto = plan_render(RenderOptions(
            mode='auto', source=Path('a.mp4'), output=Path('b.mp4'),
            model='4.22_lite', cq=18, dup_thr=0.5, scene_thr=20.0,
            schedule=Path('s.csv'), schedule_valid=True,
            ui_protect_mode='auto',
            ui_diff_thr=6.0,
        ))
        self.assertIn('--ui-protect', p_auto.args)
        self.assertIn('auto', p_auto.args)

    def test_cache_roundtrip_ui_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'hud.mp4'
            src.write_bytes(b'1' * 512)
            cache_dir = root / 'cache'
            info = MediaInfo(
                path=src, width=2560, height=1440, fps=60.0,
                frames=20, duration=20 / 60.0, codec='hevc', pix_fmt='yuv420p',
            )
            an = media.Analysis(diffs=[5.0, 0.05] * 9 + [5.0], fps=60.0, total_frames=20)
            boxes = [UiBox(0.18, 0.02, 0.48, 0.12)]
            analysis_store.save_cache(
                src, an, info=info, backend='engine',
                ui_boxes=boxes, cache_dir=cache_dir)
            loaded = analysis_store.load_cache(src, info=info, cache_dir=cache_dir)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.ui_boxes, boxes)

            boxes2 = [UiBox(0.05, 0.05, 0.25, 0.20), UiBox(0.7, 0.8, 0.95, 0.95)]
            self.assertTrue(analysis_store.save_ui_boxes(src, boxes2, cache_dir=cache_dir))
            loaded2 = analysis_store.load_cache(src, info=info, cache_dir=cache_dir)
            assert loaded2 is not None
            self.assertEqual(loaded2.ui_boxes, boxes2)


class UiProtectGuiTest(unittest.TestCase):
    def test_gui_ui_box_add_clear_and_auto_switch(self) -> None:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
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
                self.assertEqual(win.ui_protect_combo.currentData(), 'off')
                win._on_ui_box_added(0.20, 0.04, 0.45, 0.14)
                win._on_ui_box_added(0.60, 0.70, 0.90, 0.90)
                # 添加框后自动将模式从 off 切到 boxes
                self.assertEqual(win.ui_protect_combo.currentData(), 'boxes')
                self.assertEqual(len(win._ui_boxes), 2)
                self.assertTrue(win.ui_clear_btn.isEnabled())

                # Ctrl+Z 撤销最后一个框
                win._undo_last_ui_box()
                self.assertEqual(len(win._ui_boxes), 1)
                # 右键删除指定索引框
                win._on_ui_box_removed(0)
                self.assertEqual(len(win._ui_boxes), 0)
                self.assertFalse(win.ui_clear_btn.isEnabled())

                # 导出编码器默认 hevc_nvenc，切到 av1_nvenc / libx264 自动同步量程与等效参考值
                self.assertEqual(win.encoder_combo.currentData(), 'hevc_nvenc')
                self.assertEqual(win.cq_spin.value(), 29)
                win.encoder_combo.setCurrentIndex(win.encoder_combo.findData('av1_nvenc'))
                self.assertEqual(win.cq_spin.maximum(), 63)
                self.assertEqual(win.cq_spin.value(), 36)
                self.assertEqual(win.cfg['encoder'], 'av1_nvenc')
                win.encoder_combo.setCurrentIndex(win.encoder_combo.findData('libx264'))
                self.assertEqual(win.cq_spin.maximum(), 51)
                self.assertEqual(win.cq_spin.value(), 24)

                # 动态输出命名随模型/编码器/CQ实时更新
                win.info = MediaInfo(
                    path=root / 'demo.mp4', width=1920, height=1080,
                    fps=60.0, frames=60, duration=1.0, codec='hevc', pix_fmt='yuv420p',
                )
                win._output_custom = False
                win.model.setCurrentIndex(win.model.findData('4.22_lite'))
                win.encoder_combo.setCurrentIndex(win.encoder_combo.findData('hevc_nvenc'))
                self.assertTrue(
                    win.output_edit.text().endswith('demo_rife4.22l_hevc_nvenc_cq29.mp4'))
                win.model.setCurrentIndex(win.model.findData('gimm_fast'))
                win.encoder_combo.setCurrentIndex(win.encoder_combo.findData('av1_nvenc'))
                self.assertTrue(
                    win.output_edit.text().endswith('demo_gimm_fast_av1_nvenc_cq36.mp4'))
                win.cq_spin.setValue(30)
                self.assertTrue(
                    win.output_edit.text().endswith('demo_gimm_fast_av1_nvenc_cq30.mp4'))

                win.ui_protect_combo.setCurrentIndex(
                    win.ui_protect_combo.findData('auto'))
                self.assertEqual(win.cfg['ui_protect_mode'], 'auto')
                win._reset_adv_detect()
                self.assertEqual(win.ui_protect_combo.currentData(), 'off')
            finally:
                win.close()
                config.CONFIG_PATH = orig_cfg
                config.OUTPUT_DIR = orig_out
                config.ANALYSIS_CACHE_DIR = orig_cache
                app.processEvents()


if __name__ == '__main__':
    unittest.main()
