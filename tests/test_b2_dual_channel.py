"""B0 + B2_gpu 双通道融合、防误杀收口、剧烈震屏保护、v2 缓存升级与 GUI 测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from tensorrife import config, media, schedule_build
from tensorrife.adapters import analysis_store, analyze_engine
from tensorrife.domain.media_types import MediaInfo
from tensorrife.domain.rate_cap import RateOverride


class DualChannelFusionTest(unittest.TestCase):
    def test_smooth_zoom_on_30fps_base_detected_while_b0_fails(self) -> None:
        """60fps 平滑缩放叠在 30fps 底片上：B0 像素全图都在变，B2_gpu 应精准抓出全部奇数重复帧。"""
        n = 100
        # 镜头在平滑缩放：B0 像素差奇偶都很高（PeakTile 也高），纯 B0 无法去重
        diffs = [6.5 if i % 2 == 0 else 4.2 for i in range(n)]
        box = [5.8 if i % 2 == 0 else 3.8 for i in range(n)]
        peak = [30.0 if i % 2 == 0 else 25.0 for i in range(n)]
        # B2_gpu 扣除全局缩放后：偶帧残差 2.8px，奇帧残差 0.12px，相机平稳移动 4.8px（急转 0.4px）
        flow_res = [2.8 if i % 2 == 0 else 0.12 for i in range(n)]
        cam_mag = [4.8] * n
        cam_jerk = [0.4] * n
        flow_valid = [320] * n

        # 关闭相机运动补偿 → 退回纯 B0，识别失败
        s_b0 = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=False,
        )
        self.assertEqual(s_b0.dups, 0)

        # 开启相机运动补偿（默认） → B2 通道精准抓出全部 50 个奇数重复帧，0 误杀偶帧、0 误冻静止
        s_b2 = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True, shake_protect_thr=2.0,
        )
        self.assertEqual(sum(1 for i in range(0, n, 2) if s_b2.hold_mask[i]), 0)
        self.assertEqual(sum(1 for i in range(1, n, 2) if s_b2.hold_mask[i]), n // 2)
        self.assertEqual(s_b2.statics, 0)
        self.assertTrue(all(s_b2.cam_mask))

    def test_static_scene_with_60fps_camera_pan_never_duped_or_frozen(self) -> None:
        """纯静态画面 + 60fps 镜头平滑移动：B2 残差处处接近 0，但绝不能判重复或冻成真静止。"""
        n = 80
        diffs = [3.0] * n
        box = [2.5] * n
        peak = [15.0] * n
        flow_res = [0.08 + 0.02 * (i % 2) for i in range(n)]
        cam_mag = [3.2] * n
        cam_jerk = [0.1] * n
        flow_valid = [400] * n

        sched = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True,
        )
        self.assertEqual(sched.dups, 0)
        self.assertEqual(sched.statics, 0)

    def test_false_positive_hardening_invalid_tracking_and_fast_60fps(self) -> None:
        """防误杀收口：追踪失效（nv<12, flow_res=-1）与高速真 60fps 运动（6~12px）绝不被误杀。"""
        n = 60
        diffs = [10.0] * n
        box = [8.0] * n
        peak = [35.0] * n
        # 周围运动高达 45px，中段有 7~10px 真运动帧（< 0.25*45 但远超 1.5px 绝对封顶），
        # 以及 3 帧追踪失效（flow_valid=5, flow_res=-1.0）
        flow_res = [42.0] * n
        flow_valid = [250] * n
        for k in (15, 25, 35):
            flow_res[k] = 7.5
        for k in (40, 41, 42):
            flow_res[k] = -1.0
            flow_valid[k] = 5
        cam_mag = [5.0] * n
        cam_jerk = [0.5] * n

        sched = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True,
        )
        self.assertEqual(sched.dups, 0)
        self.assertEqual(sum(sched.hold_mask), 0)

    def test_violent_shake_auto_preserved_in_standard_but_capped_in_fps_cap(self) -> None:
        """剧烈震屏在标准模式自动保留原 60fps；主动开「源帧率上限」时服从上限压到 ≤30fps。"""
        n = 80
        diffs = [6.0 if i % 2 == 0 else 4.5 for i in range(n)]
        box = [5.0 if i % 2 == 0 else 3.8 for i in range(n)]
        peak = [28.0] * n
        flow_res = [3.0 if i % 2 == 0 else 0.15 for i in range(n)]
        cam_mag = [4.0] * n
        # 剧烈高频震屏：CamJerk = 3.2px >= 默认阈值 2.0px
        cam_jerk = [3.2] * n
        flow_valid = [300] * n

        # ① 标准模式（shake_protect_thr=2.0）：全部保留原 60fps，且 shake_mask 只标真正被救回的奇数重复候选
        s_std = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True, shake_protect_thr=2.0,
        )
        self.assertEqual(s_std.dups, 0)
        self.assertTrue(all(s_std.shake_mask[1::2]))
        self.assertFalse(any(s_std.shake_mask[0::2]))

        # ② 关闭震屏保护（shake_protect_thr=0）：去重生效
        s_noshake = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True, shake_protect_thr=0.0,
        )
        self.assertEqual(s_noshake.dups, n // 2)

        # ③ 主动启用「源帧率上限 ≤30fps」（优先级 B）：即使震屏保护开启也服从上限，精准锁定 30fps 相位
        s_cap = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box, peak_tiles=peak,
            signed_diffs=[0.0] * n, anchor_peaks=list(peak),
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True, shake_protect_thr=2.0,
            fps_cap=30.0,
        )
        self.assertEqual(sum(1 for i in range(0, n, 2) if s_cap.hold_mask[i]), 0)
        self.assertEqual(sum(1 for i in range(1, n, 2) if s_cap.hold_mask[i]), n // 2)


class CsvAndV2CacheUpgradeTest(unittest.TestCase):
    def test_11col_csv_roundtrip_and_v1_upgrade_preserves_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'zoom_clip.mp4'
            video.write_bytes(b'dummy-video-bytes-for-v2-cache')
            cache_dir = root / 'cache'
            info = MediaInfo(path=video, width=1920, height=1080,
                             fps=60.0, frames=11, duration=11 / 60.0,
                             codec='hevc', bit_depth=10)
            ov = [RateOverride(2, 7, 'native', None)]

            # 先写一个模拟的 v1 单通道缓存
            st = video.stat()
            m_path = analysis_store.meta_path(video, cache_dir)
            d_path = analysis_store.diffs_path(video, cache_dir)
            m_path.parent.mkdir(parents=True, exist_ok=True)
            d_path.write_text('Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak\n'
                              + '\n'.join(f'{i+1},1.0,0.1,0.8,5.0,0.0,5.0' for i in range(10)) + '\n',
                              encoding='utf-8')
            m_path.write_text(json.dumps({
                'version': 1,
                'source': {'path': str(video), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns,
                           'width': 1920, 'height': 1080, 'fps': 60.0, 'frames': 11},
                'analysis': {'backend': 'engine', 'diffs_file': d_path.name, 'gaps': 10, 'total_frames': 11},
                'overrides': [{'start_frame': 2, 'end_frame': 7, 'mode': 'native', 'fps': None}],
            }), encoding='utf-8')

            # v1 缓存不再直接加载，但 inspect_legacy_overrides 完整保留手动区间
            self.assertIsNone(analysis_store.load_cache(video, info=info, cache_dir=cache_dir))
            legacy = analysis_store.inspect_legacy_overrides(video, info=info, cache_dir=cache_dir)
            self.assertEqual(legacy, ov)

            # 升级保存为 v2（11 列双通道）后可完整自动加载
            an = media.Analysis(
                diffs=[2.0, 1.5] * 5,
                fps=60.0,
                total_frames=11,
                chroma=[0.5, 0.4] * 5,
                box_diffs=[1.8, 1.2] * 5,
                peak_tiles=[20.0, 18.0] * 5,
                signed_diffs=[0.0] * 10,
                anchor_peaks=[20.0, 18.0] * 5,
                flow_res=[2.4, 0.11] * 5,
                cam_mag=[4.5] * 10,
                cam_jerk=[0.35] * 10,
                flow_valid=[310] * 10,
                flow_p98=[0.042, 0.004] * 5,
            )
            analysis_store.save_cache(video, an, info=info, backend='engine',
                                      overrides=legacy or [], cache_dir=cache_dir)
            loaded = analysis_store.load_cache(video, info=info, cache_dir=cache_dir)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(len(loaded.analysis.flow_res), 10)
            self.assertAlmostEqual(loaded.analysis.flow_res[1], 0.11, places=4)
            self.assertAlmostEqual(loaded.analysis.cam_mag[0], 4.5, places=4)
            self.assertEqual(loaded.analysis.flow_valid[0], 310)
            self.assertEqual(len(loaded.analysis.flow_p98), 10)
            self.assertAlmostEqual(loaded.analysis.flow_p98[0], 0.042, places=4)
            self.assertEqual(loaded.overrides, ov)
            self.assertIsNone(analysis_store.inspect_legacy_overrides(video, info=info, cache_dir=cache_dir))

            # 11 列旧 v2 CSV 仍可无损兼容读取（flow_p98 为空，不报错）
            csv11 = root / 'v2_11col.csv'
            csv11.write_text(
                analyze_engine.CSV_HEADER_V2_11 + '\n'
                + '1,2.0,0.5,1.8,20.0,0.0,20.0,2.4,4.5,0.35,310\n',
                encoding='utf-8',
            )
            ed11 = analyze_engine.read_analysis(csv11)
            self.assertEqual(len(ed11.flow_res), 1)
            self.assertEqual(ed11.flow_p98, [])

    def test_config_sanitizes_camera_comp_and_shake_thr(self) -> None:
        c = config.sanitize({'camera_comp': None, 'b2_only': True, 'shake_protect_thr': 99.0})
        self.assertIs(c['camera_comp'], False)
        self.assertIs(c['b2_only'], True)
        self.assertEqual(c['shake_protect_thr'], 10.0)
        c2 = config.sanitize({'shake_protect_thr': -5.0})
        self.assertEqual(c2['shake_protect_thr'], 0.0)
        self.assertIs(c2['camera_comp'], True)
        self.assertIs(c2['b2_only'], False)

    def test_b2_only_standalone_mode_and_static_safety(self) -> None:
        # 1) 静镜头（cam_mag=0.05 < 0.35）下 B0 因重度闪烁/局部噪声给出高 BoxY/PeakTile，
        #    双通道默认走 B0 会误保全部帧；开启 b2_only 后纯按 B2 光流残差精准抓出全部奇数重复帧。
        n = 60
        diffs = [4.0] * n
        box_diffs = [3.5] * n
        peak_tiles = [18.0] * n
        flow_res = [2.6 if (i % 2 == 0) else 0.12 for i in range(n)]
        cam_mag = [0.05] * n
        cam_jerk = [0.05] * n
        flow_valid = [260] * n

        sc_dual = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box_diffs, peak_tiles=peak_tiles,
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True, b2_only=False,
        )
        self.assertEqual(sc_dual.dups, 0)

        sc_b2 = schedule_build.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=box_diffs, peak_tiles=peak_tiles,
            flow_res=flow_res, cam_mag=cam_mag, cam_jerk=cam_jerk,
            flow_valid=flow_valid, camera_comp=True, b2_only=True,
        )
        self.assertEqual(sc_b2.dups, n // 2)
        self.assertTrue(all(sc_b2.hold_mask[i] == (i % 2 == 1) for i in range(n)))

        # 2) 静镜头纯静止段在 b2_only 下仍能判为真静止（Static=1），而 60fps 运镜纯静态绝不判重/不冻结
        sc_static = schedule_build.build(
            [0.3] * 24, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=[0.2] * 24, peak_tiles=[1.0] * 24,
            flow_res=[0.08] * 24, cam_mag=[0.02] * 24, cam_jerk=[0.01] * 24,
            flow_valid=[220] * 24, camera_comp=True, b2_only=True,
        )
        self.assertEqual(sc_static.statics, 24)

        sc_pan = schedule_build.build(
            [4.5] * 30, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, box_diffs=[4.0] * 30, peak_tiles=[15.0] * 30,
            flow_res=[0.10] * 30, cam_mag=[5.0] * 30, cam_jerk=[0.15] * 30,
            flow_valid=[300] * 30, camera_comp=True, b2_only=True,
        )
        self.assertEqual(sc_pan.holds, 0)
        self.assertEqual(sc_pan.statics, 0)

        # 3) 无光流数据时优雅回退 B0，不报错
        sc_fallback = schedule_build.build(
            [5.0, 0.05] * 20, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0,
            adaptive=True, b2_only=True,
        )
        self.assertEqual(sc_fallback.dups, 20)

    def test_compute_cam_jerks_3_2_zoom_and_isolated_violent_shake(self) -> None:
        from engine.interp import _compute_cam_jerks

        # 1) 24→60 (3:2) 平滑缩放：底片更新峰(0,2,5,7)前景大动作拉偏 RANSAC (tx=14, fres=20)，
        #    重复谷(1,3,4,6,8,9)为纯净缩放 (tx=3.0, fres=0.15)；谷位 CamJerk 应极低 (<0.2)
        models = []
        raw_ys = [6.0] * 10
        for i in range(10):
            if i in (0, 2, 5, 7):
                models.append([1.0, 0.0, 14.0, 0.0, 14.0, 20.0, 130.0, 80.0, 0.04])
            else:
                models.append([1.0, 0.0, 3.0 + 0.02 * i, 0.0, 3.0, 0.15, 140.0, 120.0, 0.01])
        jerks = _compute_cam_jerks(models, raw_ys, 960, 540, 2.0)
        for v_idx in (1, 3, 4, 6, 8, 9):
            self.assertLess(jerks[v_idx], 0.25)

        # 2) 剧烈隔帧反向震屏：奇数帧 RANSAC 失效 (ninl=2)，偶帧 0 (+10px) 与偶帧 2 (-10px)
        #    仍必须通过 ±2 干净邻域检出极高 CamJerk（不归零）
        shake_models = [
            [1.0, 0.0, +10.0, 0.0, 20.0, 0.4, 40.0, 30.0, 0.02],
            [1.0, 0.0,   0.0, 0.0,  0.0, 30.0, 20.0,  2.0, 0.05],
            [1.0, 0.0, -10.0, 0.0, 20.0, 0.4, 40.0, 30.0, 0.02],
        ]
        s_jerks = _compute_cam_jerks(shake_models, [8.0, 12.0, 8.0], 960, 540, 2.0)
        self.assertGreater(s_jerks[0], 10.0)
        self.assertGreater(s_jerks[2], 10.0)

    def test_gui_advanced_controls_and_v1_cache_upgrade_prompt(self) -> None:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from tensorrife.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'legacy_clip.mp4'
            video.write_bytes(b'legacy-video-content')
            cache_dir = root / 'cache'
            info = MediaInfo(path=video, width=1280, height=720,
                             fps=60.0, frames=31, duration=31 / 60.0,
                             codec='h264', bit_depth=8)
            st = video.stat()
            m_path = analysis_store.meta_path(video, cache_dir)
            m_path.parent.mkdir(parents=True, exist_ok=True)
            m_path.write_text(json.dumps({
                'version': 1,
                'source': {'path': str(video), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns,
                           'width': 1280, 'height': 720, 'fps': 60.0, 'frames': 31},
                'analysis': {'backend': 'engine', 'gaps': 30, 'total_frames': 31},
                'overrides': [{'start_frame': 5, 'end_frame': 15, 'mode': 'native', 'fps': None}],
            }), encoding='utf-8')

            orig_cache, orig_out, orig_cfg = (
                config.ANALYSIS_CACHE_DIR, config.OUTPUT_DIR, config.CONFIG_PATH)
            config.ANALYSIS_CACHE_DIR = cache_dir
            config.OUTPUT_DIR = root / 'out'
            config.OUTPUT_DIR.mkdir(exist_ok=True)
            config.CONFIG_PATH = root / 'config.json'
            win = MainWindow()
            try:
                self.assertTrue(win.camera_comp_check.isChecked())
                self.assertFalse(win.b2_only_check.isChecked())
                self.assertAlmostEqual(win.shake_protect_spin.value(), 2.0, places=2)
                win.camera_comp_check.setChecked(False)
                self.assertFalse(win.shake_protect_spin.isEnabled())
                # 勾选「仅 B2」→ 自动开启相机补偿与震屏保护，并置灰纯 B0 保护微调
                win.b2_only_check.setChecked(True)
                self.assertTrue(win.camera_comp_check.isChecked())
                self.assertTrue(win.shake_protect_spin.isEnabled())
                self.assertFalse(win.local_peak_spin.isEnabled())
                self.assertFalse(win.fade_drift_spin.isEnabled())
                self.assertTrue(win.cfg['b2_only'])
                # 取消相机补偿 → 自动取消「仅 B2」并恢复 B0 微调
                win.camera_comp_check.setChecked(False)
                self.assertFalse(win.b2_only_check.isChecked())
                self.assertTrue(win.local_peak_spin.isEnabled())
                win._reset_adv_detect()
                self.assertTrue(win.camera_comp_check.isChecked())
                self.assertFalse(win.b2_only_check.isChecked())
                self.assertTrue(win.shake_protect_spin.isEnabled())
                self.assertTrue(win.local_peak_spin.isEnabled())

                # 打开命中 v1 缓存的源视频 → 保留手动区间并提示重跑升级
                win.info = info
                win._apply_probe(info)
                self.assertIsNone(win.analysis)
                self.assertEqual(win._overrides, [RateOverride(5, 15, 'native', None)])
                self.assertIn('双通道', win.status_label.text())
            finally:
                win.close()
                config.ANALYSIS_CACHE_DIR = orig_cache
                config.OUTPUT_DIR = orig_out
                config.CONFIG_PATH = orig_cfg
                app.processEvents()


if __name__ == '__main__':
    unittest.main()
