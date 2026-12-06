"""多特征重复帧 / 真静止帧判定的回归测试。

覆盖针对以下典型难例的规则不变量：
1. 30→60 压制带噪点重复帧（含慢运动高噪点、镜头中途相位翻转、20→60 一拍三、24→60 3:2）
2. 拒绝 B 帧周期-4 伪波动误判
3. 纯黑背景缓慢文字淡入/淡出保护（自适应与全局模式均不误杀，且 Chroma=1 禁止静止跳过）
4. 静止说明页小图标变化保护（局部块峰值保护 + 禁止静止跳过）
5. 静止说明页微弱呼吸小图标保护（锚点累积漂移保护，同时不误伤真静止画面）
6. 30fps 背景叠加 60fps 前景动画时不误删前景帧
7. 真静止段保留首尾边界 + CSV Static=1 + 帧数守恒
8. analyze_engine 兼容 3 列旧 CSV 与 7 列新 CSV
9. UI 高级判定参数默认折叠、可展开与恢复默认
"""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path

from tensorrife import schedule_build as sb
from tensorrife.adapters import analyze_engine


class NoisyCadenceTest(unittest.TestCase):
    def test_noisy_30_to_60_slow_motion_detected(self) -> None:
        """慢运动 30→60 压制重复帧：谷位被噪点抬到 0.55，峰位 1.15。"""
        n = 40
        diffs = [1.15 if i % 2 == 0 else 0.55 for i in range(n)]
        box = [1.00 if i % 2 == 0 else 0.42 for i in range(n)]
        peak = [35.0 if i % 2 == 0 else 2.2 for i in range(n)]
        sig = [0.05 if i % 2 == 0 else 0.01 for i in range(n)]
        anc = [35.0 if i % 2 == 0 else 2.2 for i in range(n)]

        sched = sb.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, chroma=[0.2] * n,
            box_diffs=box, peak_tiles=peak, signed_diffs=sig, anchor_peaks=anc,
        )
        self.assertEqual(sched.dups, 20)
        self.assertEqual(sched.statics, 0)
        for i in range(n):
            self.assertEqual(sched.hold_mask[i], i % 2 == 1)

    def test_mid_shot_phase_flip_handled_by_sliding_window(self) -> None:
        """同一无硬切镜头中途相位翻转（剪辑/丢帧导致），滑窗节拍应两端都抓住。"""
        # 前 24 间隙偶数位为峰，后 24 间隙奇数位为峰
        diffs = ([6.0 if i % 2 == 0 else 0.35 for i in range(24)]
                 + [0.35 if i % 2 == 0 else 6.0 for i in range(24)])
        box = [d * 0.85 for d in diffs]
        peak = [40.0 if d > 1.0 else 1.8 for d in diffs]
        sig = [0.0] * len(diffs)
        anc = list(peak)

        sched = sb.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.1, scene_thr=20.0,
            adaptive=True, chroma=[0.1] * len(diffs),
            box_diffs=box, peak_tiles=peak, signed_diffs=sig, anchor_peaks=anc,
        )
        # 相位翻转边界处允许 1 帧过渡，整体应抓到绝大多数重复帧（真值 24）
        self.assertGreaterEqual(sched.dups, 22)

    def test_on_threes_and_pulldown_3_2_detected(self) -> None:
        """20→60（一拍三）与 24→60（3:2 pulldown）均能识别。"""
        # 一拍三：H, L, L
        d3 = [7.0 if i % 3 == 0 else 0.3 for i in range(30)]
        s3 = sb.build(d3, fps=60.0, out_fps=60.0, dup_thr=0.1, adaptive=True)
        self.assertEqual(s3.holds, 20)

        # 3:2 pulldown：H, L, H, L, L
        d5 = [7.0 if (i % 5 in (0, 2)) else 0.3 for i in range(40)]
        s5 = sb.build(d5, fps=60.0, out_fps=60.0, dup_thr=0.1, adaptive=True)
        self.assertEqual(s5.holds, 24)

    def test_bframe_period4_ripple_not_misclassified(self) -> None:
        """连续缓慢运动叠着 B 帧金字塔周期-4 波动（[0.22, 0.23, 0.28, 0.33]）不能判成重复。"""
        pattern = [0.22, 0.23, 0.28, 0.33]
        diffs = pattern * 10
        box = [d * 0.9 for d in diffs]
        peak = [6.5] * len(diffs)
        sig = [0.02] * len(diffs)
        anc = [6.5] * len(diffs)

        sched = sb.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.1, adaptive=True,
            chroma=[0.2] * len(diffs),
            box_diffs=box, peak_tiles=peak, signed_diffs=sig, anchor_peaks=anc,
        )
        self.assertEqual(sched.holds, 0)

    def test_60fps_overlay_over_30fps_video_protected(self) -> None:
        """30fps 背景上叠着 60fps 移动前景（谷位局部块能量仍高达 60），绝不删去谷位帧。"""
        n = 30
        diffs = [1.1 if i % 2 == 0 else 0.55 for i in range(n)]
        box = [0.9 if i % 2 == 0 else 0.48 for i in range(n)]
        peak = [70.0 if i % 2 == 0 else 65.0 for i in range(n)]
        sig = [0.2 if i % 2 == 0 else 0.1 for i in range(n)]
        anc = list(peak)

        sched = sb.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, adaptive=True,
            chroma=[0.2] * n,
            box_diffs=box, peak_tiles=peak, signed_diffs=sig, anchor_peaks=anc,
        )
        self.assertEqual(sched.holds, 0)


class SubtleContentProtectionTest(unittest.TestCase):
    def test_black_bg_text_fade_protected_in_both_modes(self) -> None:
        """纯黑背景文字缓慢淡出（Y≈0.02, Chroma=0, SignedY=-0.02）不得被判成重复或静止。"""
        # 20 帧静止文字 + 30 帧缓慢淡出 + 20 帧纯黑静止
        diffs = [0.0] * 20 + [0.02] * 30 + [0.0] * 20
        box = [0.0] * 20 + [0.019] * 30 + [0.0] * 20
        peak = [0.0] * 20 + [2.4] * 30 + [0.0] * 20
        sig = [0.0] * 20 + [-0.019] * 30 + [0.0] * 20
        anc = ([0.0] * 20
               + [min(12.0, ((i % 5) + 1) * 2.4) for i in range(30)]
               + [0.0] * 20)

        for adaptive in (True, False):
            with self.subTest(adaptive=adaptive):
                sched = sb.build(
                    diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
                    adaptive=adaptive, chroma=[0.0] * 70,
                    box_diffs=box, peak_tiles=peak, signed_diffs=sig, anchor_peaks=anc,
                )
                # 中间 30 帧淡出必须全部保留且标为强制推理（禁止 --skip-static 跳过）
                self.assertFalse(any(sched.hold_mask[20:50]))
                self.assertTrue(all(sched.chroma_mask[20:50]))
                # 前后两段真静止必须被分离成 STATIC
                self.assertTrue(all(sched.static_mask[0:20]))
                self.assertTrue(all(sched.static_mask[50:70]))

    def test_static_slide_small_icon_protected_in_both_modes(self) -> None:
        """静止说明页 + 小图标旋转（全图 Y=0.026，局部 PeakTile=16.0）必须全部保留。"""
        n = 30
        diffs = [0.026] * n
        box = [0.015] * n
        peak = [16.0] * n
        sig = [0.0] * n
        anc = [16.0] * n

        for adaptive in (True, False):
            with self.subTest(adaptive=adaptive):
                sched = sb.build(
                    diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
                    adaptive=adaptive, chroma=[0.0] * n,
                    box_diffs=box, peak_tiles=peak, signed_diffs=sig, anchor_peaks=anc,
                )
                self.assertEqual(sched.holds, 0)
                self.assertTrue(all(sched.chroma_mask))

    def test_pulsing_micro_icon_protected_while_true_static_is_not(self) -> None:
        """静止页极微弱呼吸小图标（Y=0.002, PeakTile=0.9, Anchor 周期起伏 4→11）应保留；
        后段真静止卡片（Anchor 恒 ≤0.7）应判为真静止。"""
        pulse_n = 40
        static_n = 40
        diffs = [0.002] * pulse_n + [0.0002] * static_n
        box = [0.0018] * pulse_n + [0.0001] * static_n
        peak = [0.9] * pulse_n + [0.05] * static_n
        sig = [0.0] * (pulse_n + static_n)
        # 前 40 帧相对锚点从 1 爬升到 10 再回落；后 40 帧始终 ≤ 0.6
        anc_pulse = [1.0 + 9.0 * (1.0 - abs(i - 20) / 20.0) for i in range(pulse_n)]
        anc = anc_pulse + [0.5] * static_n

        sched = sb.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, chroma=[0.0] * (pulse_n + static_n),
            box_diffs=box, peak_tiles=peak, signed_diffs=sig, anchor_peaks=anc,
        )
        self.assertFalse(any(sched.hold_mask[:pulse_n]))
        self.assertTrue(all(sched.static_mask[pulse_n:]))


class StaticBoundaryScheduleTest(unittest.TestCase):
    def test_static_run_keeps_both_boundaries_and_marks_static_csv(self) -> None:
        """真静止段（帧 10..30 相同，帧 31 画面突变）必须同时保留帧 10 与帧 30，
        且 CSV 第 30 行标记 Static=1，绝不把帧 31 的变化跨 20 帧提前抹平。"""
        # 0..9 运动，10..29 静止（20 个静止间隙 → 帧 10..30 相同），30..39 运动
        diffs = [5.0] * 10 + [0.0] * 20 + [5.0] * 10
        for out_fps in (60.0, 120.0):
            with self.subTest(out_fps=out_fps):
                sched = sb.build(diffs, fps=60.0, out_fps=out_fps,
                                 dup_thr=0.5, adaptive=True)
                self.assertIn(10, sched.keep)
                self.assertIn(30, sched.keep, '真静止段的末帧必须保留作为边界')
                self.assertIn(31, sched.keep)
                self.assertIn(30, sched.static_keep)
                self.assertNotIn(31, sched.static_keep)
                # 帧数严格守恒
                self.assertEqual(len(sched.keep) + sum(sched.insert.values()),
                                 sched.total_frames)
                # CSV 往返校验 Static 列
                with tempfile.TemporaryDirectory() as td:
                    csv_path = Path(td) / 'sched.csv'
                    sched.write_csv(csv_path)
                    with csv_path.open(encoding='utf-8') as handle:
                        rows = list(csv.DictReader(handle))
                by_idx = {int(r['KeepIndex']): r for r in rows}
                self.assertEqual(by_idx[30]['Static'], '1')
                self.assertEqual(by_idx[31]['Static'], '0')

    def test_a49_style_4_to_5_frame_motion_holds_stay_dup_not_static(self) -> None:
        """A49 典型场景：运动中错误压制导致单帧连续重复 4~5 次（如 6.5, 0.04, 0.06, 0.04, 0.08, 6.2）。
        自适应的局部 p90 必须把这些连续重复检出为 DUP（交给 RIFE 插平滑），绝不能被误标成 STATIC 冻结。"""
        # 不规则 3~5 次运动重复（12~15fps in 60fps）
        diffs: list[float] = []
        for rep in (4, 5, 4, 3, 5, 4, 4, 5):
            diffs.append(6.5)
            diffs.extend([0.05] * rep)
        diffs.append(6.5)

        sched = sb.build(diffs, fps=60.0, out_fps=60.0, dup_thr=0.5,
                         scene_thr=20.0, adaptive=True)
        expected_dups = sum((4, 5, 4, 3, 5, 4, 4, 5))
        self.assertEqual(sched.dups, expected_dups)
        self.assertEqual(sched.statics, 0, '运动中 4~5 帧重复必须走 DUP 插值，不能标成 STATIC 冻结')
        # 即使手动把 static_min_run 调低到 4，运动夹心守卫也应挡住误冻结
        sched_low = sb.build(diffs, fps=60.0, out_fps=60.0, dup_thr=0.5,
                             scene_thr=20.0, adaptive=True, static_min_run=4)
        self.assertEqual(sched_low.dups, expected_dups)
        self.assertEqual(sched_low.statics, 0)


class AnalyzeCsvCompatTest(unittest.TestCase):
    def test_read_legacy_3col_and_rich_7col_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p3 = Path(td) / 'old.csv'
            p3.write_text('Index,Y,Chroma\n1,0.5,0.2\n2,3.1,1.0\n', encoding='utf-8')
            d3 = analyze_engine.read_analysis(p3)
            self.assertEqual(d3.diffs, [0.5, 3.1])
            self.assertEqual(d3.chroma, [0.2, 1.0])
            self.assertEqual(d3.box_diffs, [])
            self.assertEqual(d3.peak_tiles, [])

            p7 = Path(td) / 'new.csv'
            p7.write_text(
                'Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak\n'
                '1,0.02,0.0,0.019,2.4,-0.019,4.8\n',
                encoding='utf-8',
            )
            d7 = analyze_engine.read_analysis(p7)
            self.assertEqual(d7.diffs, [0.02])
            self.assertEqual(d7.box_diffs, [0.019])
            self.assertEqual(d7.peak_tiles, [2.4])
            self.assertEqual(d7.signed_diffs, [-0.019])
            self.assertEqual(d7.anchor_peaks, [4.8])


class CollapsibleAdvUiTest(unittest.TestCase):
    def test_adv_panel_starts_collapsed_and_toggles(self) -> None:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        try:
            from PySide6.QtWidgets import QApplication
            from tensorrife.ui.main_window import MainWindow
        except Exception:  # noqa: BLE001
            self.skipTest('需要 PySide6')

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        try:
            self.assertFalse(win.adv_detect_toggle.isChecked())
            self.assertTrue(win.adv_detect_panel.isHidden())
            self.assertIn('展开', win.adv_detect_toggle.text())

            win.adv_detect_toggle.setChecked(True)
            app.processEvents()
            self.assertFalse(win.adv_detect_panel.isHidden())
            self.assertIn('收起', win.adv_detect_toggle.text())

            win.local_peak_spin.setValue(9.5)
            win.static_protect_check.setChecked(False)
            self.assertFalse(win.static_run_spin.isEnabled())
            win._reset_adv_detect()
            self.assertAlmostEqual(win.local_peak_spin.value(), 5.0)
            self.assertTrue(win.static_protect_check.isChecked())
            self.assertTrue(win.static_run_spin.isEnabled())
        finally:
            if win._gpu_proc is not None:
                win._gpu_proc.kill()
                win._gpu_proc.waitForFinished(1000)
            win.close()
            win.deleteLater()
            app.processEvents()


if __name__ == '__main__':
    unittest.main()
