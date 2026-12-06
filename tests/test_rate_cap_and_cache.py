"""「源帧率上限」、时间线手动区间覆写、JSON 历史缓存与互斥规则的单元测试。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from tensorrife import config, media, schedule_build
from tensorrife.adapters import analysis_store
from tensorrife.application import render
from tensorrife.domain.media_types import MediaInfo
from tensorrife.domain.rate_cap import (
    RateOverride,
    effective_cap_fps,
    normalize_overrides,
    override_from_dict,
    override_to_dict,
    resolve_cap_ratio,
)
from tensorrife.ui.curve import snap_to_cuts


class RateCapHelperTest(unittest.TestCase):
    def test_ntsc_ratio_alignment(self) -> None:
        self.assertAlmostEqual(resolve_cap_ratio(59.94, 30.0), 2.0, places=4)
        self.assertAlmostEqual(resolve_cap_ratio(59.94, 29.97), 2.0, places=4)
        self.assertAlmostEqual(resolve_cap_ratio(59.94, 24.0), 2.5, places=4)
        self.assertAlmostEqual(resolve_cap_ratio(59.94, 23.976), 2.5, places=4)
        self.assertAlmostEqual(resolve_cap_ratio(60.0, 24.0), 2.5, places=4)
        self.assertAlmostEqual(resolve_cap_ratio(60.0, 25.0), 2.4, places=4)

    def test_effective_cap_fps(self) -> None:
        self.assertIsNone(effective_cap_fps(60.0, enabled=False))
        self.assertEqual(effective_cap_fps(60.0, enabled=True, mode='half'), 30.0)
        self.assertEqual(effective_cap_fps(59.94, enabled=True, mode='half'), 29.97)
        self.assertEqual(effective_cap_fps(60.0, enabled=True, mode='custom', custom_fps=24.0), 24.0)
        self.assertIsNone(effective_cap_fps(30.0, enabled=True, mode='custom', custom_fps=30.0))
        self.assertIsNone(effective_cap_fps(30.0, enabled=True, mode='custom', custom_fps=60.0))

    def test_normalize_overrides_splits_overlaps_latest_wins(self) -> None:
        raw = [
            RateOverride(10, 100, 'cap', 30.0),
            RateOverride(40, 70, 'native', None),
        ]
        norm = normalize_overrides(raw, total_frames=200)
        self.assertEqual(norm, [
            RateOverride(10, 40, 'cap', 30.0),
            RateOverride(40, 70, 'native', None),
            RateOverride(70, 100, 'cap', 30.0),
        ])

    def test_override_dict_roundtrip_and_invalid(self) -> None:
        ov = RateOverride(12, 48, 'cap', 24.0)
        self.assertEqual(override_from_dict(override_to_dict(ov)), ov)
        self.assertIsNone(override_from_dict({'start_frame': 20, 'end_frame': 10, 'mode': 'native'}))
        self.assertIsNone(override_from_dict({'start_frame': 0, 'end_frame': 10, 'mode': 'bogus'}))


class RateCapScheduleTest(unittest.TestCase):
    def test_30_in_60_with_60fps_small_overlay_capped_cleanly(self) -> None:
        """模拟 test3.mp4：30→60 底片 + 左上角 60fps 小特效（奇数间隙 PeakTile 高达 18）。"""
        n = 120
        diffs = [1.5 if i % 2 == 0 else 0.07 for i in range(n)]
        box = [1.2 if i % 2 == 0 else 0.05 for i in range(n)]
        peak = [25.0 if i % 2 == 0 else 18.0 for i in range(n)]
        signed = [0.02 if i % 2 == 0 else -0.005 for i in range(n)]
        anchor = list(peak)

        # 未开上限时，PeakTile 保护会把它判成 60fps
        s_off = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=signed, anchor_peaks=anchor,
        )
        self.assertLess(s_off.dups, 5)

        # 开启源帧率上限 30fps：全部 60 个奇数重复帧都被精准压下，偶数真帧 0 误杀
        s_on = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=signed, anchor_peaks=anchor,
            fps_cap=30.0,
        )
        even_holds = sum(1 for i in range(0, n, 2) if s_on.hold_mask[i])
        odd_holds = sum(1 for i in range(1, n, 2) if s_on.hold_mask[i])
        self.assertEqual(even_holds, 0)
        self.assertEqual(odd_holds, n // 2)
        self.assertEqual(s_on.total_frames, n + 1)

    def test_24_in_60_pulldown_combines_existing_detection_and_preserves_2323(self) -> None:
        """24→60（3:2 pulldown）+ 60fps 小特效 + 中段全局 60fps 渐变：必须精确锁住 2-3-2-3 相位。"""
        # 真实 24fps 变化落在 gap % 5 in (1, 3) → 保留帧落在 0, 2, 4? 实际 gap g=f-1:
        # 保留帧 0, 2, 5, 7, 10, 12, ... → 变化间隙为 g = 1, 4, 6, 9, 11, 14 (即 g%5 in {1, 4})
        n = 150
        diffs, box, peak = [], [], []
        for g in range(n):
            if 50 <= g < 90:
                # 中段全局 60fps 平滑渐变：所有帧差都均匀 1.0，既有节拍检测抓不到
                diffs.append(1.0)
                box.append(1.0)
                peak.append(12.0)
            elif g % 5 in (1, 4):
                diffs.append(3.0)
                box.append(2.6)
                peak.append(30.0)
            else:
                diffs.append(0.08)
                box.append(0.05)
                peak.append(16.0)

        sched = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            fps_cap=24.0,
        )
        # 任意连续 5 帧窗口内保留帧数 ≤ 2（即 24fps 上限绝不突破）
        kept_set = set(sched.keep)
        for f0 in range(0, n - 4):
            cnt = sum(1 for f in range(f0, f0 + 5) if f in kept_set)
            self.assertLessEqual(cnt, 2, f'窗口 [{f0}, {f0 + 5}) 保留了 {cnt} 帧 > 2')
        # 前后干净 3:2 段必须精确命中全部真变化间隙 (g % 5 in {1, 4})
        for g in list(range(0, 50)) + list(range(95, n)):
            if g % 5 in (1, 4):
                self.assertFalse(sched.hold_mask[g], f'24→60 真帧间隙 g={g} 被误丢')
            else:
                self.assertTrue(sched.hold_mask[g], f'24→60 重复间隙 g={g} 未被丢弃')

    def test_lower_rates_static_and_cuts_are_preserved_under_cap(self) -> None:
        """上限 30fps 下：一拍三（20fps）、一拍五（12fps）、真静止段与转场都必须原样保留。"""
        # [0..30): 20fps 一拍三 (H, L, L)
        # g=30: 转场 (diff=45)
        # [31..71): 40 帧真静止 (box=0.01, peak=0.1)
        # g=71: 转场 (diff=45)
        # [72..120): 一拍四 (H, L, L, L)
        diffs, box, peak = [], [], []
        for g in range(120):
            if g in (30, 71):
                diffs.append(45.0); box.append(44.0); peak.append(80.0)
            elif g < 30:
                hi = (g % 3 == 0)
                diffs.append(4.0 if hi else 0.04)
                box.append(3.5 if hi else 0.02)
                peak.append(20.0 if hi else 0.3)
            elif g < 71:
                diffs.append(0.02); box.append(0.01); peak.append(0.1)
            else:
                hi = ((g - 72) % 4 == 0)
                diffs.append(4.0 if hi else 0.04)
                box.append(3.5 if hi else 0.02)
                peak.append(20.0 if hi else 0.3)

        sched = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * 120, anchor_peaks=list(peak),
            fps_cap=30.0,
        )
        # 两个转场都完整保留
        self.assertTrue(sched.cut_mask[30])
        self.assertTrue(sched.cut_mask[71])
        self.assertFalse(sched.hold_mask[30])
        self.assertFalse(sched.hold_mask[71])
        # 一拍三段保持 20fps（没有被强拉回 30fps）
        holds_20 = sum(1 for g in range(0, 30) if sched.hold_mask[g])
        self.assertGreaterEqual(holds_20, 18)
        # 真静止段被判为 STATIC（零推理复制）
        statics_mid = sum(1 for g in range(31, 71) if sched.static_mask[g])
        self.assertGreaterEqual(statics_mid, 35)
        # 一拍四段保持 15fps
        holds_15 = sum(1 for g in range(72, 120) if sched.hold_mask[g])
        self.assertGreaterEqual(holds_15, 34)

    def test_manual_overrides_native_auto_cap_static(self) -> None:
        """验证曲线手动四类覆写：全局 30fps 上限时，局部 native 保 60fps、auto 走自动、static 强静止。"""
        n = 160
        # 全片 30→60 + 60fps 小特效
        diffs = [2.0 if i % 2 == 0 else 0.08 for i in range(n)]
        box = [1.8 if i % 2 == 0 else 0.05 for i in range(n)]
        peak = [25.0 if i % 2 == 0 else 15.0 for i in range(n)]

        overrides = [
            RateOverride(20, 50, 'native', None),    # 纯 60fps 特效段：强制全保留
            RateOverride(60, 90, 'auto', None),      # 解除上限走自动：PeakTile 会保护成 60fps
            RateOverride(100, 120, 'static', None),  # 强制真静止
        ]
        sched = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            fps_cap=30.0, overrides=overrides,
        )
        # [0..20): 受全局 30fps 上限压制
        self.assertGreaterEqual(sum(1 for g in range(0, 20) if sched.hold_mask[g]), 9)
        # [20..50): native 强制全保留（0 丢帧）
        self.assertEqual(sum(1 for g in range(20, 50) if sched.hold_mask[g]), 0)
        # [60..90): auto 解除全局上限，原有 PeakTile 保护生效
        self.assertEqual(sum(1 for g in range(60, 90) if sched.hold_mask[g]), 0)
        # [100..120): static 全部标为真静止
        self.assertTrue(all(sched.static_mask[g] for g in range(100, 120)))
        self.assertTrue(all(sched.hold_mask[g] for g in range(100, 120)))

    def test_25_in_60_general_ratio_cap(self) -> None:
        """非小分母比例 25→60（5/12）同样严格不超 25fps。"""
        n = 120
        diffs = [1.5] * n
        sched = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, fps_cap=25.0,
        )
        kept = set(sched.keep)
        for f0 in range(0, n - 11):
            cnt = sum(1 for f in range(f0, f0 + 12) if f in kept)
            self.assertLessEqual(cnt, 5, f'12帧窗口 [{f0},{f0+12}) 保留 {cnt} > 5')


class AnalysisStoreTest(unittest.TestCase):
    def test_save_and_auto_load_roundtrip_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'clip.mp4'
            video.write_bytes(b'fake-video-content-0123456789')
            cache_dir = root / 'cache'
            info = MediaInfo(path=video, width=1920, height=1080,
                             fps=60.0, frames=11, duration=11 / 60.0,
                             codec='hevc', bit_depth=8)
            an = media.Analysis(
                diffs=[1.2, 0.05] * 5,
                fps=60.0,
                total_frames=11,
                chroma=[0.5, 0.02] * 5,
                box_diffs=[1.0, 0.03] * 5,
                peak_tiles=[15.0, 12.0] * 5,
                signed_diffs=[0.01, -0.01] * 5,
                anchor_peaks=[15.0, 12.0] * 5,
            )
            ov = [
                RateOverride(2, 6, 'native', None, '4.26_heavy'),
                RateOverride(7, 10, 'cap', 24.0, 'gimm_fast'),
            ]

            meta = analysis_store.save_cache(
                video, an, info=info, backend='engine',
                overrides=ov, cache_dir=cache_dir,
            )
            self.assertIsNotNone(meta)
            loaded = analysis_store.load_cache(video, info=info, cache_dir=cache_dir)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.backend, 'engine')
            self.assertEqual(len(loaded.analysis.diffs), 10)
            self.assertEqual(len(loaded.analysis.box_diffs), 10)
            self.assertAlmostEqual(loaded.analysis.peak_tiles[1], 12.0, places=3)
            self.assertEqual(loaded.overrides, ov)

            # 增量更新 overrides 后重新加载应同步生效
            ov2 = [RateOverride(1, 5, 'static', None)]
            self.assertTrue(analysis_store.save_overrides(
                video, ov2, total_frames=11, cache_dir=cache_dir))
            loaded2 = analysis_store.load_cache(video, info=info, cache_dir=cache_dir)
            assert loaded2 is not None
            self.assertEqual(loaded2.overrides, ov2)

            # 源文件被改写（大小变化）→ 历史缓存自动失效
            video.write_bytes(b'modified-video-content-longer-bytes')
            self.assertIsNone(analysis_store.load_cache(video, info=info, cache_dir=cache_dir))

    def test_different_folders_same_filename_do_not_collide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / 'dir_a' / 'test.mp4'
            b = root / 'dir_b' / 'test.mp4'
            a.parent.mkdir(); b.parent.mkdir()
            a.write_bytes(b'aaa'); b.write_bytes(b'bbb')
            self.assertNotEqual(analysis_store.cache_key(a), analysis_store.cache_key(b))


class MutualExclusionConfigAndRenderTest(unittest.TestCase):
    def test_config_rhythm_mode_mutual_exclusion(self) -> None:
        # 显式 rhythm_mode='fps_cap' 强制把 drba 置 False
        c1 = config.sanitize({'rhythm_mode': 'fps_cap', 'drba': True, 'fps_cap': 24.0})
        self.assertEqual(c1['rhythm_mode'], 'fps_cap')
        self.assertFalse(c1['drba'])
        self.assertEqual(c1['fps_cap'], 24.0)

        # 旧配置仅有 drba=True 自动迁移到 rhythm_mode='drba'
        c2 = config.sanitize({'drba': True})
        self.assertEqual(c2['rhythm_mode'], 'drba')
        self.assertTrue(c2['drba'])

        # 越界 fps_cap 被钳位
        c3 = config.sanitize({'fps_cap': 999.0, 'fps_cap_mode': 'weird'})
        self.assertEqual(c3['fps_cap'], 240.0)
        self.assertEqual(c3['fps_cap_mode'], 'half')

    def test_plan_render_blocks_drba_plus_fps_cap(self) -> None:
        plan = render.plan_render(render.RenderOptions(
            mode='auto', source=Path('D:/in.mp4'), output=Path('D:/out.mp4'),
            model='4.22_lite', cq=25, dup_thr=0.5, scene_thr=20.0,
            drba=True, drba_strength=1.0, fps_cap_enabled=True,
            schedule=Path('D:/in.schedule.csv'), schedule_valid=True,
        ))
        self.assertIsNotNone(plan.error)
        self.assertEqual(plan.error.title, '策略冲突')

    def test_plan_render_requires_analysis_for_fps_cap_or_overrides(self) -> None:
        for kwargs in ({'fps_cap_enabled': True}, {'has_overrides': True}):
            with self.subTest(**kwargs):
                plan = render.plan_render(render.RenderOptions(
                    mode='auto', source=Path('D:/in.mp4'), output=Path('D:/out.mp4'),
                    model='4.22_lite', cq=25, dup_thr=0.5, scene_thr=20.0,
                    **kwargs,
                ))
                self.assertIsNotNone(plan.error)
                self.assertEqual(plan.error.title, '需要先分析画面')

    def test_plan_render_classic_with_fps_cap_adds_note_only(self) -> None:
        plan = render.plan_render(render.RenderOptions(
            mode='classic', source=Path('D:/in.mp4'), output=Path('D:/out.mp4'),
            model='4.22_lite', cq=25, dup_thr=0.5, scene_thr=20.0,
            source_fps=60.0, target_fps=120.0, fps_cap_enabled=True,
        ))
        self.assertIsNone(plan.error)
        self.assertIn(render.CAP_CLASSIC_NOTE, plan.notes)


class CutSnapTest(unittest.TestCase):
    def test_snap_to_cuts_adapts_to_zoom(self) -> None:
        cuts = [2.50, 7.25]
        # 在 10 秒视图下容差约 0.18s，2.58s 吸附到 2.50s
        t, hit = snap_to_cuts(2.58, cuts, span=10.0, view_span=10.0)
        self.assertTrue(hit)
        self.assertAlmostEqual(t, 2.50, places=4)
        # 放大到 2 秒视图后容差收紧到 ~0.036s，2.58s 不再误吸附
        t2, hit2 = snap_to_cuts(2.58, cuts, span=10.0, view_span=2.0)
        self.assertFalse(hit2)
        self.assertAlmostEqual(t2, 2.58, places=4)
        # 靠近开头 0.0 也会吸附到 0.0
        t3, hit3 = snap_to_cuts(0.05, cuts, span=10.0, view_span=10.0)
        self.assertTrue(hit3)
        self.assertEqual(t3, 0.0)


class MainWindowRhythmAndOverrideUiTest(unittest.TestCase):
    def test_rhythm_card_overrides_and_history_autoload(self) -> None:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from tensorrife.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'demo_clip.mp4'
            video.write_bytes(b'demo-video-bytes-for-cache-test')
            cache_dir = root / 'cache'
            info = MediaInfo(
                path=video, width=1280, height=720,
                fps=60.0, frames=61, duration=61 / 60.0,
                codec='h264', bit_depth=8,
            )
            an = media.Analysis(
                diffs=[1.5 if i % 2 == 0 else 0.06 for i in range(60)],
                fps=60.0,
                total_frames=61,
                chroma=[0.4 if i % 2 == 0 else 0.02 for i in range(60)],
                box_diffs=[1.2 if i % 2 == 0 else 0.04 for i in range(60)],
                peak_tiles=[24.0 if i % 2 == 0 else 16.0 for i in range(60)],
                signed_diffs=[0.0] * 60,
                anchor_peaks=[24.0 if i % 2 == 0 else 16.0 for i in range(60)],
            )
            init_ov = [RateOverride(10, 30, 'native', None)]
            analysis_store.save_cache(
                video, an, info=info, backend='engine',
                overrides=init_ov, cache_dir=cache_dir,
            )

            orig_cache = config.ANALYSIS_CACHE_DIR
            orig_out = config.OUTPUT_DIR
            orig_cfg = config.CONFIG_PATH
            config.ANALYSIS_CACHE_DIR = cache_dir
            config.OUTPUT_DIR = root / 'out'
            config.OUTPUT_DIR.mkdir(exist_ok=True)
            config.CONFIG_PATH = root / 'config.json'
            win = MainWindow()
            try:
                # 1) 节奏策略三选一互斥
                win._mode_changed('auto')
                win._rhythm_mode_changed('drba')
                self.assertTrue(win._is_drba_on())
                self.assertFalse(win._is_fps_cap_on())
                win._rhythm_mode_changed('fps_cap')
                self.assertFalse(win._is_drba_on())
                self.assertTrue(win._is_fps_cap_on())
                self.assertFalse(win.cfg['drba'])

                # 2) 导入匹配源自动加载历史分析与手动区间
                win.info = info
                win._apply_probe(info)
                self.assertIsNotNone(win.analysis)
                self.assertEqual(win._overrides, init_ov)
                self.assertEqual(len(win.curve._region_items), 1)
                self.assertTrue(win.edit_regions_btn.isEnabled())
                self.assertFalse(win.override_bar.isHidden())
                # [10..30) native → 0 holds; 其余奇数帧全部压下
                self.assertEqual(sum(win._sched.hold_mask[10:30]), 0)
                self.assertGreaterEqual(sum(win._sched.hold_mask[30:60]), 14)

                # 3) 曲线新建区间 → 立即写入 JSON 并刷新调度表
                win._on_region_created(0.6, 0.9)  # frames 36..54
                self.assertEqual(len(win._overrides), 2)
                reloaded = analysis_store.load_cache(video, info=info, cache_dir=cache_dir)
                self.assertIsNotNone(reloaded)
                assert reloaded is not None
                self.assertEqual(len(reloaded.overrides), 2)

                # 4) 修改选中区间为 static → 立即标为真静止
                win._on_region_selected(1)
                idx_static = win.ov_mode.findData('static')
                win.ov_mode.setCurrentIndex(idx_static)
                self.assertEqual(win._overrides[1].mode, 'static')
                self.assertTrue(all(win._sched.static_mask[36:54]))

                # 5) 删除区间 & 清空
                win._ov_delete_selected()
                self.assertEqual(len(win._overrides), 1)
                win._ov_clear_all()
                self.assertEqual(len(win._overrides), 0)
                self.assertEqual(len(win.curve._region_items), 0)
            finally:
                win.close()
                config.ANALYSIS_CACHE_DIR = orig_cache
                config.OUTPUT_DIR = orig_out
                config.CONFIG_PATH = orig_cfg
                app.processEvents()


if __name__ == '__main__':
    unittest.main()
