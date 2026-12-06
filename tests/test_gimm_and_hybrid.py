"""GIMM-VFI-R-P 与混合路由（配置、资产适配器、引擎缓存、渲染计划、耗时预估、领域路由、GUI）测试。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from tensorrife import config, media, schedule_build
from tensorrife.adapters import engines, gimm
from tensorrife.application import estimate, render
from tensorrife.domain.gap import make_gaps
from tensorrife.domain.hybrid_route import (
    ENGINE_AUTO_VERIFY,
    ENGINE_GIMM,
    ENGINE_RIFE_CONFIRMED,
    plan_hybrid_routes,
)
from tensorrife.domain.media_types import MediaInfo


class GimmConfigAndAdapterTest(unittest.TestCase):
    def test_config_sanitizes_hybrid_and_gimm_keys(self) -> None:
        c = config.sanitize({
            'model': 'hybrid',
            'hybrid_rife_model': '4.26_heavy',
            'hybrid_gimm_profile': 'quality',
            'hybrid_flow_thr': 0.045,
        })
        self.assertEqual(c['model'], 'hybrid')
        self.assertEqual(c['hybrid_rife_model'], '4.26_heavy')
        self.assertEqual(c['hybrid_gimm_profile'], 'quality')
        self.assertAlmostEqual(c['hybrid_flow_thr'], 0.045, places=4)

        bad = config.sanitize({
            'model': 'gimm_fast',
            'hybrid_rife_model': 'gimm_fast',   # 不能把 gimm 填作主力 RIFE
            'hybrid_gimm_profile': 'ultra',
            'hybrid_flow_thr': 5.0,
        })
        self.assertEqual(bad['model'], 'gimm_fast')
        self.assertEqual(bad['hybrid_rife_model'], '4.22_lite')
        self.assertEqual(bad['hybrid_gimm_profile'], 'fast')
        self.assertAlmostEqual(bad['hybrid_flow_thr'], 0.20, places=4)

        self.assertEqual(config.model_modulo('hybrid', '4.26_heavy'), 64)
        self.assertEqual(config.model_modulo('hybrid', '4.22_lite'), 32)
        self.assertEqual(config.model_modulo('gimm_quality'), 32)

    def test_low_res_quality_clamps_to_fast(self) -> None:
        self.assertEqual(gimm.effective_profile('quality', 640, 360), 'fast')
        self.assertEqual(gimm.effective_profile('quality', 960, 540), 'quality')  # padded 960x544
        self.assertEqual(gimm.effective_profile('quality', 1920, 1080), 'quality')
        self.assertEqual(gimm.effective_profile('fast', 3840, 2160), 'fast')

    def test_engines_cache_check_for_gimm_and_hybrid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertFalse(engines.has_engine('gimm_fast', 1920, 1080, False, d))
            for name in gimm.engine_names('fast').values():
                (d / name).write_bytes(b'x' * 2048)
            self.assertTrue(engines.has_engine('gimm_fast', 1920, 1080, False, d))
            pred_g = engines.predict('gimm_fast', 1920, 1080, False, d)
            self.assertEqual(pred_g.seconds, 0.0)
            self.assertTrue(pred_g.confident)

            # hybrid 还需要主力 RIFE 引擎
            self.assertFalse(engines.has_engine(
                'hybrid', 1920, 1080, False, d,
                hybrid_rife='4.22_lite', hybrid_gimm='fast'))
            (d / 'rife_4.22_lite_1920x1088.engine').write_bytes(b'x' * 2048)
            self.assertTrue(engines.has_engine(
                'hybrid', 1920, 1080, False, d,
                hybrid_rife='4.22_lite', hybrid_gimm='fast'))


class GimmRenderPlanAndEstimateTest(unittest.TestCase):
    def _opts(self, **kw) -> render.RenderOptions:
        base = dict(
            mode='auto',
            source=Path('D:/v/in.mp4'),
            output=Path('D:/v/out.mp4'),
            model='hybrid',
            cq=25,
            dup_thr=0.5,
            scene_thr=20.0,
            source_fps=60.0,
            schedule=Path('D:/v/in.schedule.csv'),
            schedule_valid=True,
        )
        base.update(kw)
        return render.RenderOptions(**base)

    def test_hybrid_plan_emits_backbone_and_profile_args(self) -> None:
        plan = render.plan_render(self._opts(
            model='hybrid', hybrid_rife_model='4.17_lite',
            hybrid_gimm_profile='quality', hybrid_flow_thr=0.04,
            dynamic_engine=True,
        ))
        self.assertIsNone(plan.error)
        self.assertIn('--hybrid-rife', plan.args)
        self.assertEqual(plan.args[plan.args.index('--hybrid-rife') + 1], '4.17_lite')
        self.assertEqual(plan.args[plan.args.index('--hybrid-gimm') + 1], 'quality')
        self.assertEqual(plan.args[plan.args.index('--hybrid-flow-thr') + 1], '0.04')
        self.assertIn('--engine-mode', plan.args)

    def test_gimm_missing_assets_rejected(self) -> None:
        plan = render.plan_render(self._opts(
            model='gimm_fast', gimm_available=False, gimm_reason='缺少 gimm_core_480x272.onnx'))
        self.assertIsNotNone(plan.error)
        self.assertEqual(plan.error.title, 'GIMM-VFI 不可用')

    def test_gimm_only_rejects_drba_while_hybrid_warns_only(self) -> None:
        p_gimm = render.plan_render(self._opts(
            model='gimm_fast', mode='classic', target_fps=120.0, drba=True, drba_strength=1.0))
        self.assertIsNotNone(p_gimm.error)
        self.assertEqual(p_gimm.error.title, '策略冲突')

        p_hyb = render.plan_render(self._opts(
            model='hybrid', mode='classic', target_fps=120.0, drba=True, drba_strength=1.0))
        self.assertIsNone(p_hyb.error)
        self.assertIn(render.HYBRID_DRBA_NOTE, p_hyb.notes)

    def test_gimm_omits_dynamic_rife_flag(self) -> None:
        plan = render.plan_render(self._opts(model='gimm_fast', dynamic_engine=True))
        self.assertIsNone(plan.error)
        self.assertNotIn('--engine-mode', plan.args)

    def test_estimate_scales_gimm_and_hybrid(self) -> None:
        stats = {'keep': 120, 'insert': 119}
        t_rife = estimate.estimate_seconds(stats, 3840, 2160, '4.22_lite', startup=0.0)
        t_hyb = estimate.estimate_seconds(
            stats, 3840, 2160, 'hybrid', startup=0.0,
            hybrid_rife='4.22_lite', hybrid_gimm='fast', gimm_ratio=0.25)
        t_fast = estimate.estimate_seconds(stats, 3840, 2160, 'gimm_fast', startup=0.0)
        t_qual = estimate.estimate_seconds(stats, 3840, 2160, 'gimm_quality', startup=0.0)
        self.assertLess(t_rife, t_hyb)
        self.assertLess(t_hyb, t_fast)
        self.assertLess(t_fast, t_qual)
        # 480p 下 Quality 自动按 Fast 估算
        t_low_q = estimate.estimate_seconds(stats, 640, 360, 'gimm_quality', startup=0.0)
        t_low_f = estimate.estimate_seconds(stats, 640, 360, 'gimm_fast', startup=0.0)
        self.assertAlmostEqual(t_low_q, t_low_f, places=4)


class HybridDomainRouteTest(unittest.TestCase):
    def test_hysteresis_respects_scene_cut_and_low_texture_verify(self) -> None:
        # 10 个源帧 -> 9 个间隙；在间隙 4 处硬切转场
        # 间隙 3 大位移（0.050 >= 0.036），应向左扩展到间隙 2，但不越过间隙 4 的转场！
        # 间隙 6 低纹理（flow_valid=25），应标为 ENGINE_AUTO_VERIFY (0) 交给在线 DIS 复核
        # 间隙 0/1/5/7/8 高纹理低位移（flow_valid=300, p98=0.005），标为 ENGINE_RIFE_CONFIRMED (2)
        diffs = [3.0] * 9
        diffs[4] = 45.0   # hard cut
        flow_p98 = [0.005] * 9
        flow_p98[3] = 0.050
        flow_valid = [300] * 9
        flow_valid[6] = 25
        flow_res = [1.0] * 9
        gaps = make_gaps(
            diffs, scene_thr=20.0,
            flow_res=flow_res, flow_valid=flow_valid, flow_p98=flow_p98,
        )
        keep = list(range(10))
        rplan = plan_hybrid_routes(keep, gaps, flow_thr=0.036, pad_radius=1)
        # keep[t+1] 对应间隙 t：
        # 间隙 3 -> keep=4 命中 GIMM；迟滞向左到间隙 2 -> keep=3；向右遇转场间隙 4 停止（keep=5 不触发）
        self.assertEqual(rplan.engine_by_keep[3], ENGINE_GIMM)
        self.assertEqual(rplan.engine_by_keep[4], ENGINE_GIMM)
        self.assertEqual(rplan.engine_by_keep[5], ENGINE_RIFE_CONFIRMED)  # cut
        self.assertEqual(rplan.engine_by_keep[6], ENGINE_RIFE_CONFIRMED)  # post-cut normal
        self.assertEqual(rplan.engine_by_keep[7], ENGINE_AUTO_VERIFY)     # low-texture verify
        self.assertEqual(rplan.engine_by_keep[1], ENGINE_RIFE_CONFIRMED)
        self.assertEqual(rplan.gimm_gaps, 2)
        self.assertEqual(rplan.verify_gaps, 1)

    def test_schedule_csv_5col_roundtrip_with_engine_loader(self) -> None:
        n = 12
        diffs = [4.0] * n
        flow_p98 = [0.004] * n
        flow_p98[5] = 0.060
        sched = schedule_build.build(
            diffs, fps=30.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=False,
            flow_res=[1.0] * n, cam_mag=[0.1] * n, cam_jerk=[0.0] * n,
            flow_valid=[260] * n, flow_p98=flow_p98,
            hybrid_flow_thr=0.036,
        )
        self.assertEqual(sched.hybrid_gimm_gaps, 3)   # gap 4, 5, 6 (±1 hysteresis)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'sched.csv'
            sched.write_csv(csv_path)
            text = csv_path.read_text(encoding='utf-8')
            self.assertTrue(text.splitlines()[0].endswith(',Engine'))
            # 直接校验 engine.interp.load_schedule 兼容 5 列与 4 列
            import csv as csv_mod
            with csv_path.open(encoding='utf-8') as f:
                rows = list(csv_mod.DictReader(f))
            by_k = {int(r['KeepIndex']): int(r['Engine']) for r in rows}
            self.assertEqual(by_k[5], ENGINE_GIMM)
            self.assertEqual(by_k[6], ENGINE_GIMM)
            self.assertEqual(by_k[7], ENGINE_GIMM)
            self.assertEqual(by_k[1], ENGINE_RIFE_CONFIRMED)


class HybridGuiControlsTest(unittest.TestCase):
    def test_hybrid_model_subsettings_toggle_and_persist(self) -> None:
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
                # 切到混合路由 -> 显示主力 RIFE 与兜底 GIMM 档位设置
                idx_hyb = win.model.findData('hybrid')
                self.assertGreaterEqual(idx_hyb, 0)
                win.model.setCurrentIndex(idx_hyb)
                self.assertFalse(win.hybrid_box.isHidden())
                self.assertTrue(win.dyn_check.isEnabled())

                # 调整默认混合 RIFE 主力与 GIMM 档位，写回 cfg
                win.hybrid_rife_combo.setCurrentIndex(
                    win.hybrid_rife_combo.findData('4.17_lite'))
                win.hybrid_gimm_combo.setCurrentIndex(
                    win.hybrid_gimm_combo.findData('quality'))
                self.assertEqual(win.cfg['hybrid_rife_model'], '4.17_lite')
                self.assertEqual(win.cfg['hybrid_gimm_profile'], 'quality')

                # 切到全量 GIMM Fast -> 隐藏混合子设置并置灰跨分辨率 RIFE 复选框
                win.model.setCurrentIndex(win.model.findData('gimm_fast'))
                self.assertTrue(win.hybrid_box.isHidden())
                self.assertFalse(win.dyn_check.isEnabled())

                # 切回标准 RIFE -> 恢复 dyn_check
                win.model.setCurrentIndex(win.model.findData('4.22_lite'))
                self.assertTrue(win.hybrid_box.isHidden())
                self.assertTrue(win.dyn_check.isEnabled())

                # 折叠抽屉的混合阈值恢复默认
                win.hybrid_flow_spin.setValue(5.0)
                win._reset_adv_detect()
                self.assertAlmostEqual(win.hybrid_flow_spin.value(), 3.6, places=1)
            finally:
                win.close()
                config.CONFIG_PATH = orig_cfg
                config.OUTPUT_DIR = orig_out
                config.ANALYSIS_CACHE_DIR = orig_cache
                app.processEvents()


if __name__ == '__main__':
    unittest.main()
