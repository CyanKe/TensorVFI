"""Benchmark 2 GPU 伪 60fps 鉴伪、双档修复调度与 GUI 联动离线测试。"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

from tensorrife import config, media, schedule_build
from tensorrife.adapters import analysis_store, analyze_engine
from tensorrife.application.render import (
    REPAIR_PURE_RIFE_NOTE,
    RHYTHM_CONFLICT,
    RenderOptions,
    plan_render,
)
from tensorrife.domain.forensics import (
    FAKE_SCORE_THR,
    ForensicsData,
    analyze_forensics,
    build_repair_plan,
)
from tensorrife.domain.gap import make_gaps
from tensorrife.domain.hybrid_route import ENGINE_GIMM, ENGINE_RIFE_CONFIRMED
from tensorrife.domain.media_types import MediaInfo
from tensorrife.domain.rate_cap import RateOverride


def _make_forensics(
    n: int,
    *,
    fake_parity: int | None = None,
    bad_frames: dict[int, float] | None = None,
    parity_by_frame: dict[int, int] | None = None,
) -> ForensicsData:
    """构造可控的合成 S1..S4 鉴伪信号。"""
    s1 = [0.004 if (t & 1) else 0.005 for t in range(n)]
    s2 = [0.006 if (t & 1) else 0.005 for t in range(n)]
    s3 = [0.003 if (t & 1) else 0.004 for t in range(n)]
    s4 = [0.005 if (t & 1) else 0.004 for t in range(n)]
    mot = [0.25] * n

    for t in range(n):
        par = (
            parity_by_frame[t]
            if (parity_by_frame is not None and t in parity_by_frame)
            else fake_parity
        )
        if par in (0, 1) and (t & 1) == par:
            # 典型伪 60fps 假帧：温和全通道抬升，s_fused ≈ 0.30（低于坏帧阈值 0.35）
            s1[t] = 0.032 + (t % 5) * 0.001
            s2[t] = 0.035 + (t % 3) * 0.001
            s3[t] = 0.030 + (t % 4) * 0.001
            s4[t] = 0.055 + (t % 3) * 0.002

    if bad_frames:
        for f, boost in bad_frames.items():
            if 0 <= f < n:
                s1[f] += 0.20 * boost
                s2[f] += 0.25 * boost
                s3[f] += 0.20 * boost
                s4[f] += 0.15 * boost

    return ForensicsData(s1, s2, s3, s4, mot)


class ForensicsDomainTest(unittest.TestCase):
    def test_native_60fps_no_false_positive(self) -> None:
        data = _make_forensics(120, fake_parity=None)
        rep = analyze_forensics(data)
        self.assertFalse(rep.is_fake)
        self.assertEqual(rep.fake_parity, -1)
        self.assertLess(rep.fake_score, FAKE_SCORE_THR)

    def test_b_pyramid_and_av1_gop_ripple_not_false_positive(self) -> None:
        # 场景 A：x264/x265 4 帧 B 金字塔（P-B_leaf-B_ref-B_leaf）导致仅 S1/S2 奇偶掉锐度，S3/S4 ≈ 0
        n = 640
        b_pyr = ForensicsData(
            s1_sharp=[0.10 if (t & 1) else -0.02 for t in range(n)],
            s2_part=[0.07 if (t & 1) else -0.01 for t in range(n)],
            s3_ghost=[0.004 if (t & 1) else -0.002 for t in range(n)],
            s4_linear_dip=[0.002 if (t & 1) else -0.001 for t in range(n)],
            mot_frac=[0.30] * n,
        )
        rep_b = analyze_forensics(b_pyr)
        self.assertFalse(rep_b.has_fake_frames)
        self.assertEqual(rep_b.fake_parity, -1)

        # 场景 B：SVT-AV1 分层 AltRef QP 波动（仅 S3/S4 极小规律偏移，S1/S2 未激活且 sf_diff 极小）
        av1_gop = ForensicsData(
            s1_sharp=[-0.01 if (t & 1) else -0.02 for t in range(n)],
            s2_part=[0.005 if (t & 1) else 0.001 for t in range(n)],
            s3_ghost=[0.018 if (t & 1) else -0.001 for t in range(n)],
            s4_linear_dip=[0.025 if (t & 1) else -0.003 for t in range(n)],
            mot_frac=[0.05] * n,
        )
        rep_a = analyze_forensics(av1_gop)
        self.assertFalse(rep_a.has_fake_frames)
        self.assertEqual(rep_a.fake_parity, -1)

    def test_single_shot_odd_and_even_parity_lock(self) -> None:
        odd = analyze_forensics(_make_forensics(120, fake_parity=1))
        self.assertTrue(odd.is_fake)
        self.assertEqual(odd.fake_parity, 1)
        self.assertGreaterEqual(odd.fake_score, FAKE_SCORE_THR)

        even = analyze_forensics(_make_forensics(120, fake_parity=0))
        self.assertTrue(even.is_fake)
        self.assertEqual(even.fake_parity, 0)
        self.assertGreaterEqual(even.fake_score, FAKE_SCORE_THR)

    def test_local_fake_run_survives_native_frames_in_same_shot(self) -> None:
        n = 1800
        data = _make_forensics(
            n,
            parity_by_frame={f: 0 for f in range(600, 840)},
            bad_frames={666: 0.5, 1301: 4.0},
        )
        diffs = [6.0] * (n - 1)
        for strategy in ('drop_parity', 'bad_only'):
            with self.subTest(strategy=strategy):
                schedule = schedule_build.build(
                    diffs, fps=60.0, out_fps=60.0, forensics=data,
                    repair_mode=strategy, repair_bad_thr=0.35,
                )
                report = schedule.forensics_report
                assert report is not None
                self.assertFalse(report.is_fake)  # 整片与整镜头投票均未通过
                self.assertFalse(report.shots[0].is_fake)
                self.assertTrue(report.has_fake_frames)
                self.assertEqual(report.frame_fake_parity[666], 0)
                self.assertEqual(report.frame_fake_parity[1301], -1)
                candidates = {f for f, _ in report.bad_frames}
                self.assertIn(666, candidates)
                self.assertNotIn(1301, candidates)
                self.assertNotIn(666, schedule.keep)
                self.assertEqual(schedule.engine_route[667], ENGINE_GIMM)
                self.assertIn(667, schedule.keep)
                self.assertIn(1301, schedule.keep)
                self.assertEqual(schedule.total_frames, n)

    def test_cut_adjacent_exclusion_and_multi_shot_parity_flip(self) -> None:
        n = 140
        cut_mask = [False] * (n - 1)
        cut_mask[69] = True  # Shot 0: 0..69 (odd fake), Shot 1: 70..139 (even fake)
        p_map = {t: (1 if t <= 69 else 0) for t in range(n)}
        # 在转场 ±2 帧处注入巨大尖峰，验证一定被屏蔽为 0.0 且不污染锁相
        data = _make_forensics(
            n,
            parity_by_frame=p_map,
            bad_frames={68: 10.0, 69: 10.0, 70: 10.0, 71: 10.0},
        )
        rep = analyze_forensics(data, cut_mask=cut_mask)
        self.assertTrue(rep.is_fake)
        self.assertEqual(len(rep.shots), 2)
        self.assertEqual(rep.shots[0].fake_parity, 1)
        self.assertEqual(rep.shots[1].fake_parity, 0)
        for cut_f in (68, 69, 70, 71):
            self.assertEqual(rep.s_fused[cut_f], 0.0)

        diffs = [6.0] * (n - 1)
        diffs[69] = 45.0
        gaps = make_gaps(diffs, scene_thr=20.0)
        plan = build_repair_plan(
            data,
            gaps,
            cut_mask=cut_mask,
            base_static_mask=[False] * (n - 1),
            strategy='drop_parity',
            parity_mode='auto',
        )
        # Shot 0 丢奇数帧，Shot 1 丢偶数帧；转场边界 69/70 绝对保留
        self.assertTrue(plan.hold_mask[10])   # f=11 (odd in shot 0)
        self.assertFalse(plan.hold_mask[11])  # f=12 (even in shot 0)
        self.assertFalse(plan.hold_mask[68])  # f=69 (cut end)
        self.assertFalse(plan.hold_mask[69])  # f=70 (cut start)
        self.assertTrue(plan.hold_mask[89])   # f=90 (even in shot 1)
        self.assertFalse(plan.hold_mask[90])  # f=91 (odd in shot 1)

    def test_bad_only_surgical_gimm_routing_and_csv(self) -> None:
        n = 100
        bad_set = {21, 41, 61, 81}
        data = _make_forensics(
            n,
            fake_parity=1,
            bad_frames={f: 1.5 for f in bad_set},
        )
        diffs = [6.0] * (n - 1)
        # 故意给所有间隙极低 flow_p98 + 高纹理，验证 bad_only 依然把 100% 破损帧强制送给 GIMM
        flow_p98 = [0.005] * (n - 1)
        flow_valid = [300] * (n - 1)
        flow_res = [1.0] * (n - 1)

        sched = schedule_build.build(
            diffs,
            fps=60.0,
            out_fps=60.0,
            dup_thr=0.5,
            scene_thr=20.0,
            adaptive=True,
            flow_res=flow_res,
            flow_valid=flow_valid,
            flow_p98=flow_p98,
            forensics=data,
            repair_mode='bad_only',
            repair_parity='auto',
            repair_bad_thr=0.35,
        )
        self.assertEqual(sched.total_frames, n)
        self.assertEqual(sched.repaired_frames, len(bad_set))
        self.assertEqual(sched.repair_gimm_frames, len(bad_set))
        dropped = set(range(n)) - set(sched.keep)
        self.assertEqual(dropped, bad_set)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'bad_only.csv'
            sched.write_csv(csv_path)
            with csv_path.open('r', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertIn('Engine', rows[0])
            by_keep = {int(r['KeepIndex']): (int(r['InsertAfter']), int(r['Engine'])) for r in rows}
            # 被丢弃的 4 帧紧后一个保留帧（22, 42, 62, 82）均必须 Engine=1 (GIMM)，前一个保留帧 InsertAfter=1
            for bf in bad_set:
                self.assertEqual(by_keep[bf - 1][0], 1)
                self.assertEqual(by_keep[bf + 1][1], ENGINE_GIMM)
            # pad_radius=0：紧邻好帧不被扩展成 GIMM
            self.assertEqual(by_keep[20][1], ENGINE_RIFE_CONFIRMED)
            self.assertEqual(by_keep[23][1], ENGINE_RIFE_CONFIRMED)

    def test_bad_only_catches_high_disp_amputation_with_hysteresis(self) -> None:
        # 模拟 RIFE 硬边截肢（s_fused 低于 0.35 但跨对 flow_p98 >= 3.6%）：
        # 帧 51 大位移触发，应同时拉起同镜头相邻假帧 49 和 53，且 100% 走 GIMM；绝不跨转场
        n = 100
        data = _make_forensics(n, fake_parity=1)
        diffs = [6.0] * (n - 1)
        diffs[52] = 45.0  # 帧 52 -> 53 之间为转场，阻止向右扩到 53
        flow_p98 = [0.005] * (n - 1)
        flow_p98[50] = 0.025
        flow_p98[51] = 0.025  # 帧 51 跨对 0.050 >= 0.036
        sched = schedule_build.build(
            diffs,
            fps=60.0,
            out_fps=60.0,
            dup_thr=0.5,
            scene_thr=20.0,
            adaptive=True,
            flow_res=[1.0] * (n - 1),
            flow_valid=[300] * (n - 1),
            flow_p98=flow_p98,
            forensics=data,
            repair_mode='bad_only',
            repair_parity='auto',
            repair_bad_thr=0.35,
            hybrid_flow_thr=0.036,
        )
        dropped = set(range(n)) - set(sched.keep)
        self.assertEqual(dropped, {49, 51})
        self.assertEqual(sched.engine_route[50], ENGINE_GIMM)
        self.assertEqual(sched.engine_route[52], ENGINE_GIMM)
        self.assertIn(53, sched.keep)  # 未跨转场误扩

    def test_drop_parity_marks_bad_frames_for_gimm_and_respects_overrides(self) -> None:
        n = 100
        data = _make_forensics(n, fake_parity=1, bad_frames={51: 1.5})
        diffs = [6.0] * (n - 1)
        flow_p98 = [0.005] * (n - 1)
        flow_valid = [300] * (n - 1)
        flow_res = [1.0] * (n - 1)
        overrides = [
            RateOverride(20, 30, 'native', None),
            RateOverride(70, 76, 'static', None),
        ]
        sched = schedule_build.build(
            diffs,
            fps=60.0,
            out_fps=60.0,
            dup_thr=0.5,
            scene_thr=20.0,
            adaptive=True,
            flow_res=flow_res,
            flow_valid=flow_valid,
            flow_p98=flow_p98,
            overrides=overrides,
            forensics=data,
            repair_mode='drop_parity',
            repair_parity='auto',
            repair_bad_thr=0.35,
        )
        self.assertEqual(sched.total_frames, n)
        # native 保护区间 [20..29] 的奇数帧全部保留
        for f in (21, 23, 25, 27, 29):
            self.assertIn(f, sched.keep)
        # 破损帧 51 被丢弃并强制标 GIMM（后一保留帧 52 Engine=1），未破损的 11 仍走确认 RIFE
        self.assertNotIn(51, sched.keep)
        self.assertEqual(sched.engine_route[52], ENGINE_GIMM)
        self.assertNotIn(11, sched.keep)
        self.assertEqual(sched.engine_route[12], ENGINE_RIFE_CONFIRMED)
        # static 区间生效
        self.assertTrue(all(sched.static_mask[70:76]))


class ForensicsStorageConfigPlanTest(unittest.TestCase):
    def test_forensics_csv_cache_roundtrip_and_v2_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'clip.mp4'
            src.write_bytes(b'0' * 1024)
            cache_dir = root / 'cache'
            info = MediaInfo(
                path=src, width=3840, height=2160, fps=60.0,
                frames=40, duration=40 / 60.0, codec='hevc', pix_fmt='yuv420p10le',
            )
            fdata = _make_forensics(40, fake_parity=1, bad_frames={15: 2.0})
            analysis = media.Analysis(
                diffs=[5.0] * 39,
                fps=60.0,
                total_frames=40,
                chroma=[0.2] * 39,
                forensics=fdata,
            )
            saved = analysis_store.save_cache(
                src, analysis, info=info, backend='engine', cache_dir=cache_dir)
            self.assertIsNotNone(saved)
            loaded = analysis_store.load_cache(src, info=info, cache_dir=cache_dir)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertIsNotNone(loaded.forensics_file)
            self.assertIsNotNone(loaded.analysis.forensics)
            assert loaded.analysis.forensics is not None
            self.assertEqual(loaded.analysis.forensics.n_frames, 40)
            self.assertAlmostEqual(
                loaded.analysis.forensics.s2_part[15], fdata.s2_part[15], places=4)

            # 向后兼容：旧 v2 JSON 不含 forensics_file 字段时仍正常加载
            meta_p = analysis_store.meta_path(src, cache_dir)
            raw = json.loads(meta_p.read_text(encoding='utf-8'))
            raw['analysis'].pop('forensics_file', None)
            meta_p.write_text(json.dumps(raw), encoding='utf-8')
            loaded_old = analysis_store.load_cache(src, info=info, cache_dir=cache_dir)
            self.assertIsNotNone(loaded_old)
            assert loaded_old is not None
            self.assertIsNone(loaded_old.forensics_file)
            self.assertIsNone(loaded_old.analysis.forensics)

    def test_config_sanitize_and_plan_render_repair_checks(self) -> None:
        cfg = config.sanitize({
            'rhythm_mode': 'repair_fake60',
            'forensics_on': False,
            'repair_strategy': 'bad_only',
            'repair_parity': 'odd',
            'repair_bad_thr': 9.9,
        })
        self.assertEqual(cfg['rhythm_mode'], 'repair_fake60')
        self.assertFalse(cfg['forensics_on'])
        self.assertEqual(cfg['repair_strategy'], 'bad_only')
        self.assertEqual(cfg['repair_parity'], 'odd')
        self.assertAlmostEqual(cfg['repair_bad_thr'], 3.0, places=3)

        bad_cfg = config.sanitize({
            'repair_strategy': 'unknown',
            'repair_parity': 'weird',
        })
        self.assertEqual(bad_cfg['repair_strategy'], 'drop_parity')
        self.assertEqual(bad_cfg['repair_parity'], 'auto')

        # DRBA 与 伪60修复 互斥报错
        p_conflict = plan_render(RenderOptions(
            mode='auto', source=Path('a.mp4'), output=Path('b.mp4'),
            model='hybrid', cq=18, dup_thr=0.5, scene_thr=20.0,
            drba=True, drba_strength=1.0, repair_fake60_enabled=True,
            schedule=Path('s.csv'), schedule_valid=True,
        ))
        self.assertIsNotNone(p_conflict.error)
        assert p_conflict.error is not None
        self.assertEqual(p_conflict.error.message, RHYTHM_CONFLICT)

        # 纯 RIFE + 伪60修复 给出推荐改用混合路由的温和提示
        p_rife = plan_render(RenderOptions(
            mode='auto', source=Path('a.mp4'), output=Path('b.mp4'),
            model='4.22_lite', cq=18, dup_thr=0.5, scene_thr=20.0,
            repair_fake60_enabled=True, schedule=Path('s.csv'), schedule_valid=True,
        ))
        self.assertIsNone(p_rife.error)
        self.assertIn(REPAIR_PURE_RIFE_NOTE, p_rife.notes)

        # 混合路由 + 伪60修复 不产生纯 RIFE 提示
        p_hyb = plan_render(RenderOptions(
            mode='auto', source=Path('a.mp4'), output=Path('b.mp4'),
            model='hybrid', cq=18, dup_thr=0.5, scene_thr=20.0,
            repair_fake60_enabled=True, schedule=Path('s.csv'), schedule_valid=True,
        ))
        self.assertIsNone(p_hyb.error)
        self.assertNotIn(REPAIR_PURE_RIFE_NOTE, p_hyb.notes)


class ForensicsGuiTest(unittest.TestCase):
    def test_fake60_banner_quick_bad_only_repair_and_auto_hybrid_switch(self) -> None:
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
                # 初始模型为纯 RIFE，喂入一份伪 60fps 分析数据
                win.model.setCurrentIndex(win.model.findData('4.22_lite'))
                n = 100
                fdata = _make_forensics(n, fake_parity=1, bad_frames={21: 1.8, 51: 2.2})
                win.info = MediaInfo(
                    path=root / 'fake60.mp4', width=3840, height=2160, fps=60.0,
                    frames=n, duration=n / 60.0, codec='hevc', pix_fmt='yuv420p',
                )
                win.analysis = media.Analysis(
                    diffs=[6.0] * (n - 1),
                    fps=60.0,
                    total_frames=n,
                    chroma=[0.1] * (n - 1),
                    flow_res=[1.0] * (n - 1),
                    flow_valid=[300] * (n - 1),
                    flow_p98=[0.006] * (n - 1),
                    forensics=fdata,
                )
                win._build_schedule()
                win._render_analysis()

                # 顶部检出横幅应自动浮出
                self.assertFalse(win.forensics_banner.isHidden())
                self.assertIn('伪 60fps', win.forensics_label.text())

                # 点「仅修破损帧(GIMM)」→ 切至伪60修复 + bad_only + 自动切混合路由
                win._apply_quick_repair('bad_only')
                self.assertTrue(win._is_repair_fake60_on())
                self.assertEqual(win._repair_strategy(), 'bad_only')
                self.assertEqual(win.model.currentData(), 'hybrid')
                self.assertIsNotNone(win._sched)
                assert win._sched is not None
                self.assertEqual(win._sched.repaired_frames, 2)
                self.assertEqual(win._sched.repair_gimm_frames, 2)

                # 点 × 关闭横幅
                win._dismiss_forensics_banner()
                self.assertTrue(win.forensics_banner.isHidden())

                # 折叠抽屉中「同步跑 GPU 伪60鉴伪」重置后恢复默认开启
                win.forensics_check.setChecked(False)
                win._reset_adv_detect()
                self.assertTrue(win.forensics_check.isChecked())
            finally:
                win.close()
                config.CONFIG_PATH = orig_cfg
                config.OUTPUT_DIR = orig_out
                config.ANALYSIS_CACHE_DIR = orig_cache
                app.processEvents()


if __name__ == '__main__':
    unittest.main()
