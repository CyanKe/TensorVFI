"""GIMM-VFI-R-P 与逐区间多模型覆写（配置、引擎缓存、渲染计划、耗时预估、调度表、GUI）测试。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from engine.interp import load_schedule
from tensorrife import config, media, schedule_build
from tensorrife.adapters import engines, gimm, rife
from tensorrife.application import estimate, render
from tensorrife.domain.media_types import MediaInfo
from tensorrife.domain.rate_cap import RateOverride, resolve_keep_models


class GimmAndMultiModelConfigTest(unittest.TestCase):
    def test_config_sanitizes_models_and_retires_legacy_hybrid_and_repair(self) -> None:
        c = config.sanitize({'model': 'gimm_quality', 'rhythm_mode': 'fps_cap'})
        self.assertEqual(c['model'], 'gimm_quality')
        self.assertEqual(c['rhythm_mode'], 'fps_cap')

        # 旧版 hybrid / repair_fake60 配置自动优雅回退到推荐默认值
        legacy = config.sanitize({
            'model': 'hybrid',
            'rhythm_mode': 'repair_fake60',
            'hybrid_rife_model': '4.26_heavy',
            'forensics_on': True,
        })
        self.assertEqual(legacy['model'], '4.22_lite')
        self.assertEqual(legacy['rhythm_mode'], 'standard')
        self.assertNotIn('hybrid_rife_model', legacy)
        self.assertNotIn('forensics_on', legacy)

        # 多模型统一对齐步长取最大值（4.22_lite=32 与 4.26_heavy=64 混用 → 64）
        self.assertEqual(config.model_modulo('4.22_lite'), 32)
        self.assertEqual(config.model_modulo('4.22_lite', ('4.26_heavy',)), 64)
        self.assertEqual(config.model_modulo('gimm_quality', ('4.17_lite',)), 32)

    def test_low_res_quality_clamps_to_fast(self) -> None:
        self.assertEqual(gimm.effective_profile('quality', 640, 360), 'fast')
        self.assertEqual(gimm.effective_profile('quality', 960, 540), 'quality')
        self.assertEqual(gimm.effective_profile('quality', 1920, 1080), 'quality')
        self.assertEqual(gimm.effective_profile('fast', 3840, 2160), 'fast')

    def test_engines_cache_check_for_gimm_and_multi_model_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertFalse(engines.has_engine('gimm_fast', 1920, 1080, False, d))
            for name in gimm.engine_names('fast').values():
                (d / name).write_bytes(b'x' * 2048)
            self.assertTrue(engines.has_engine('gimm_fast', 1920, 1080, False, d))
            pred_g = engines.predict('gimm_fast', 1920, 1080, False, d)
            self.assertEqual(pred_g.seconds, 0.0)
            self.assertTrue(pred_g.confident)

            # 全局 4.22_lite + 区间 gimm_fast：必须同时存在 RIFE 与 GIMM 全动态引擎组
            self.assertFalse(engines.has_engine(
                '4.22_lite', 1920, 1080, True, d, extra_models=('gimm_fast',)))
            for name in rife.engine_names('4.22_lite').values():
                (d / name).write_bytes(b'x' * 2048)
            self.assertTrue(engines.has_engine(
                '4.22_lite', 1920, 1080, True, d, extra_models=('gimm_fast',)))

            # 2560x1440 下 4.22_lite + 4.26_heavy 混用：两者均为全动态拆分引擎组
            self.assertFalse(engines.has_engine(
                '4.22_lite', 2560, 1440, True, d, extra_models=('4.26_heavy',)))
            for name in rife.engine_names('4.26_heavy').values():
                (d / name).write_bytes(b'x' * 2048)
            self.assertTrue(engines.has_engine(
                '4.22_lite', 2560, 1440, True, d, extra_models=('4.26_heavy',)))


class MultiModelRenderPlanAndEstimateTest(unittest.TestCase):
    def _opts(self, **kw) -> render.RenderOptions:
        base = dict(
            mode='auto',
            source=Path('D:/v/in.mp4'),
            output=Path('D:/v/out.mp4'),
            model='4.22_lite',
            cq=25,
            dup_thr=0.5,
            scene_thr=20.0,
            source_fps=60.0,
            schedule=Path('D:/v/in.schedule.csv'),
            schedule_valid=True,
        )
        base.update(kw)
        return render.RenderOptions(**base)

    def test_gimm_missing_assets_rejected_for_global_and_region_override(self) -> None:
        p1 = render.plan_render(self._opts(
            model='gimm_fast', gimm_available=False, gimm_reason='缺少 gimm_core_480x272.onnx'))
        self.assertIsNotNone(p1.error)
        self.assertEqual(p1.error.title, 'GIMM-VFI 不可用')

        p2 = render.plan_render(self._opts(
            model='4.22_lite', has_overrides=True, override_models=('gimm_fast',),
            gimm_available=False, gimm_reason='缺少 gimm_core_480x272.onnx'))
        self.assertIsNotNone(p2.error)
        self.assertEqual(p2.error.title, 'GIMM-VFI 不可用')

    def test_gimm_only_rejects_drba_while_mixed_region_warns_only(self) -> None:
        p_gimm = render.plan_render(self._opts(
            model='gimm_fast', mode='classic', target_fps=120.0, drba=True, drba_strength=1.0))
        self.assertIsNotNone(p_gimm.error)
        self.assertEqual(p_gimm.error.title, '策略冲突')

        p_mix = render.plan_render(self._opts(
            model='4.22_lite', mode='classic', target_fps=120.0,
            has_overrides=True, override_models=('gimm_fast',),
            drba=True, drba_strength=1.0))
        self.assertIsNone(p_mix.error)
        self.assertIn(render.REGION_GIMM_DRBA_NOTE, p_mix.notes)

    def test_gimm_only_omits_rife_scale_but_mixed_keeps_it(self) -> None:
        p_gimm = render.plan_render(self._opts(model='gimm_fast', rife_scale='0.5'))
        self.assertIsNone(p_gimm.error)
        self.assertNotIn('--rife-scale', p_gimm.args)

        p_mix = render.plan_render(self._opts(
            model='gimm_fast', rife_scale='0.5',
            has_overrides=True, override_models=('4.22_lite',)))
        self.assertIsNone(p_mix.error)
        self.assertIn('--rife-scale', p_mix.args)

    def test_estimate_scales_single_and_weighted_multi_model(self) -> None:
        stats = {'keep': 120, 'insert': 100}
        t_rife = estimate.estimate_seconds(stats, 3840, 2160, '4.22_lite', startup=0.0)
        t_mix = estimate.estimate_seconds(
            stats, 3840, 2160, '4.22_lite', startup=0.0,
            model_counts={'4.22_lite': 75, 'gimm_fast': 25})
        t_fast = estimate.estimate_seconds(stats, 3840, 2160, 'gimm_fast', startup=0.0)
        t_qual = estimate.estimate_seconds(stats, 3840, 2160, 'gimm_quality', startup=0.0)
        self.assertLess(t_rife, t_mix)
        self.assertLess(t_mix, t_fast)
        self.assertLess(t_fast, t_qual)
        t_low_q = estimate.estimate_seconds(stats, 640, 360, 'gimm_quality', startup=0.0)
        t_low_f = estimate.estimate_seconds(stats, 640, 360, 'gimm_fast', startup=0.0)
        self.assertAlmostEqual(t_low_q, t_low_f, places=4)


class RegionModelScheduleRoundtripTest(unittest.TestCase):
    def test_inherit_mode_preserves_rhythm_and_emits_model_column(self) -> None:
        diffs = [5.0, 0.05] * 10  # 20 gaps (21 frames), 30->60 cadence
        base = schedule_build.build(diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, adaptive=False)
        ovs = [
            RateOverride(4, 12, 'inherit', None, '4.26_heavy'),
            RateOverride(14, 20, 'inherit', None, 'gimm_fast'),
        ]
        with_ov = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, adaptive=False, overrides=ovs)
        # inherit 模式绝不扰动原有去重节奏
        self.assertEqual(base.keep, with_ov.keep)
        self.assertEqual(base.insert, with_ov.insert)
        self.assertEqual(base.hold_mask, with_ov.hold_mask)

        # 写出 5 列 Model CSV 并由引擎 load_schedule 原样读回
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'sched.csv'
            with_ov.write_csv(csv_path)
            header = csv_path.read_text(encoding='utf-8').splitlines()[0]
            self.assertEqual(header, 'KeepIndex,InsertAfter,Chroma,Static,Model')
            keep, insert_before, total, _fi, _st, model_route = load_schedule(csv_path)
            self.assertEqual(keep, set(with_ov.keep))
            self.assertEqual(total, with_ov.total_frames)
            self.assertEqual(model_route, with_ov.model_route)
            self.assertEqual(model_route.get(5), '4.26_heavy')
            self.assertEqual(model_route.get(15), 'gimm_fast')
            self.assertNotIn(1, model_route)

    def test_static_keep_gaps_excluded_from_model_route(self) -> None:
        keep = [0, 2, 10, 12]
        ovs = [RateOverride(0, 12, 'inherit', None, 'gimm_fast')]
        route = resolve_keep_models(keep, ovs, total_frames=13, static_keep={10})
        self.assertEqual(route.get(2), 'gimm_fast')
        self.assertNotIn(10, route)
        self.assertEqual(route.get(12), 'gimm_fast')


class RegionModelGuiControlsTest(unittest.TestCase):
    def test_region_model_dropdown_persists_and_updates_schedule(self) -> None:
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
                # 确认全局模型列表已去除 hybrid，保留 GIMM 与 RIFE
                self.assertEqual(win.model.findData('hybrid'), -1)
                self.assertGreaterEqual(win.model.findData('gimm_fast'), 0)
                self.assertGreaterEqual(win.model.findData('4.22_lite'), 0)

                # 切到全量 GIMM Fast -> 置灰 RIFE 光流缩放下拉
                win.model.setCurrentIndex(win.model.findData('gimm_fast'))
                self.assertFalse(win.rife_scale_combo.isEnabled())
                win.model.setCurrentIndex(win.model.findData('4.22_lite'))
                self.assertTrue(win.rife_scale_combo.isEnabled())

                # 载入分析并创建区间，单独把区间模型设为 4.26_heavy
                video = root / 'clip.mp4'
                video.write_bytes(b'clip-data')
                win.info = MediaInfo(
                    path=video, width=1920, height=1080,
                    fps=60.0, frames=61, duration=61 / 60.0, codec='hevc', bit_depth=8)
                win.analysis = media.Analysis(
                    diffs=[4.0, 0.05] * 30, fps=60.0, total_frames=61, chroma=[0.1] * 60)
                win._mode_changed('auto')
                win._build_schedule()
                win._render_analysis()

                win._on_region_created(0.2, 0.6)  # frames 12..36
                self.assertEqual(len(win._overrides), 1)
                self.assertEqual(win._overrides[0].mode, 'inherit')
                self.assertIsNone(win._overrides[0].model)

                idx_heavy = win.ov_model.findData('4.26_heavy')
                self.assertGreaterEqual(idx_heavy, 0)
                win.ov_model.setCurrentIndex(idx_heavy)
                self.assertEqual(win._overrides[0].model, '4.26_heavy')
                self.assertIn('4.26_heavy', win._sched.model_route.values())
                self.assertIn('4.26h', win.ov_combo.itemText(0))
                # 纯 RIFE（全局+区间）时隐藏 GIMM 动态流场提示
                self.assertTrue(win.gimm_work_hint.isHidden())

                # 区间切到 gimm_quality → 显示区间 GIMM 动态流场尺寸（1920x1088 对齐下按 64 等比）
                win.ov_model.setCurrentIndex(win.ov_model.findData('gimm_quality'))
                self.assertFalse(win.gimm_work_hint.isHidden())
                wq, hq = gimm.compute_work_dims(1920, 1088, 'quality')
                self.assertIn(f'{wq}×{hq}', win.gimm_work_hint.text())
                self.assertIn('区间 GIMM 动态流场', win.gimm_work_hint.text())
            finally:
                win.close()
                config.CONFIG_PATH = orig_cfg
                config.OUTPUT_DIR = orig_out
                config.ANALYSIS_CACHE_DIR = orig_cache
                app.processEvents()

    def test_dynamic_gimm_gui_labels_for_portrait_ultrawide_and_lowres(self) -> None:
        """横屏 / 9:16 竖屏 / 21:9 超宽 / 低分辨率降档时，GUI 实时显示与引擎一致的动态流场尺寸。"""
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
                win.model.setCurrentIndex(win.model.findData('gimm_quality'))
                # 未导入视频时展示通用动态说明
                self.assertFalse(win.gimm_work_hint.isHidden())
                self.assertIn('导入视频后', win.gimm_work_hint.text())

                cases = [
                    ('portrait.mp4', 1080, 1920, False),
                    ('ultrawide.mp4', 2560, 1080, False),
                    ('lowres.mp4', 640, 360, True),
                ]
                for fname, w, h, expect_clamp in cases:
                    with self.subTest(video=fname, size=(w, h)):
                        p = root / fname
                        p.write_bytes(b'stub')
                        win.info = MediaInfo(
                            path=p, width=w, height=h, fps=60.0, frames=60,
                            duration=1.0, codec='hevc', bit_depth=8)
                        win._refresh_model_controls()
                        pw = (w + 31) // 32 * 32
                        ph = (h + 31) // 32 * 32
                        wf, hf = gimm.compute_work_dims(pw, ph, 'fast')
                        eff_q = gimm.effective_profile('quality', pw, ph)
                        wq, hq = gimm.compute_work_dims(pw, ph, eff_q)
                        self.assertIn(f'{wf}×{hf}', win.model.itemText(win.model.findData('gimm_fast')))
                        self.assertIn(f'{wq}×{hq}', win.model.itemText(win.model.findData('gimm_quality')))
                        self.assertIn(f'{wf}×{hf}', win.ov_model.itemText(win.ov_model.findData('gimm_fast')))
                        self.assertIn(f'{wq}×{hq}', win.ov_model.itemText(win.ov_model.findData('gimm_quality')))
                        self.assertIn(f'{wq}×{hq}', win.gimm_work_hint.text())
                        if expect_clamp:
                            self.assertIn('自动按 Fast', win.gimm_work_hint.text())
                            self.assertIn('降档Fast', win.model.itemText(win.model.findData('gimm_quality')))
                        else:
                            self.assertIn('等比无拉伸', win.gimm_work_hint.text())
            finally:
                win.close()
                config.CONFIG_PATH = orig_cfg
                config.OUTPUT_DIR = orig_out
                config.ANALYSIS_CACHE_DIR = orig_cache
                app.processEvents()


if __name__ == '__main__':
    unittest.main()
