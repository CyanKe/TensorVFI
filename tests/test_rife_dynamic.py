"""全动态拆分 RIFE 管线的性质测试、图结构校验与缓存状态机回归测试。"""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import unittest

from tensorrife import config
from tensorrife.adapters import rife
from tensorrife.domain.media_types import MediaInfo


class RifeScaleAndDimsPropertyTest(unittest.TestCase):
    def test_normalize_rife_scale_sanitizes_invalid_and_extreme_values(self) -> None:
        self.assertEqual(rife.normalize_rife_scale(None), 'auto')
        self.assertEqual(rife.normalize_rife_scale('auto'), 'auto')
        self.assertEqual(rife.normalize_rife_scale('  AUTO '), 'auto')
        self.assertEqual(rife.normalize_rife_scale('garbage'), 'auto')
        self.assertEqual(rife.normalize_rife_scale(float('nan')), '1.0')
        self.assertEqual(rife.normalize_rife_scale(float('inf')), '1.0')
        self.assertEqual(rife.normalize_rife_scale(0.05), '0.25')
        self.assertEqual(rife.normalize_rife_scale(2.5), '1.0')
        self.assertEqual(rife.normalize_rife_scale(0.75), '0.75')
        self.assertEqual(rife.normalize_rife_scale('0.6'), '0.6')

    def test_auto_scale_is_area_symmetric_for_landscape_and_portrait(self) -> None:
        self.assertEqual(rife.resolve_rife_scale(1920, 1080, 'auto'), 1.0)
        self.assertEqual(rife.resolve_rife_scale(1080, 1920, 'auto'), 1.0)
        self.assertEqual(rife.resolve_rife_scale(2560, 1440, 'auto'), 1.0)
        self.assertEqual(rife.resolve_rife_scale(1440, 2560, 'auto'), 1.0)
        self.assertEqual(rife.resolve_rife_scale(3840, 2160, 'auto'), 0.5)
        self.assertEqual(rife.resolve_rife_scale(2160, 3840, 'auto'), 0.5)

    def test_work_dims_invariants_across_models_scales_and_aspects(self) -> None:
        cases = [
            (64, 64),
            (320, 240),
            (640, 360),
            (1080, 1920),
            (1920, 1080),
            (2560, 1080),
            (2560, 1440),
            (1440, 2560),
            (3840, 2160),
            (2160, 3840),
            (4096, 2304),
            (2304, 4096),
            (5120, 2880),
            (2048, 2048),
        ]
        for model in rife.MODELS:
            spec = rife.spec_for(model)
            mod = spec.modulo
            for w, h in cases:
                for scale in ('auto', '1.0', '0.75', '0.5', '0.25', '0.6'):
                    wf, hf = rife.compute_rife_work_dims(w, h, scale, model)
                    # 1. modulo 对齐与下限安全
                    self.assertEqual(wf % mod, 0, f'{model} {w}x{h} s={scale} -> {wf}x{hf}')
                    self.assertEqual(hf % mod, 0, f'{model} {w}x{h} s={scale} -> {wf}x{hf}')
                    self.assertGreaterEqual(wf, rife.MIN_WORK_DIM)
                    self.assertGreaterEqual(hf, rife.MIN_WORK_DIM)
                    # 2. 双 Profile 边界安全
                    if wf >= hf:
                        self.assertLessEqual(wf, rife.MAX_WORK_LONG)
                        self.assertLessEqual(hf, rife.MAX_WORK_SHORT)
                    else:
                        self.assertLessEqual(wf, rife.MAX_WORK_SHORT)
                        self.assertLessEqual(hf, rife.MAX_WORK_LONG)
                    # 3. 严格转置对称
                    wf_t, hf_t = rife.compute_rife_work_dims(h, w, scale, model)
                    self.assertEqual((wf_t, hf_t), (hf, wf),
                                     f'transpose asymmetry {model} {w}x{h} s={scale}')
                    # 4. scale=1.0 在 Profile 范围内零缩放误差
                    w_pad = ((w + mod - 1) // mod) * mod
                    h_pad = ((h + mod - 1) // mod) * mod
                    fits = (
                        w_pad >= rife.MIN_WORK_DIM and h_pad >= rife.MIN_WORK_DIM
                        and max(w_pad, h_pad) <= rife.MAX_WORK_LONG
                        and min(w_pad, h_pad) <= rife.MAX_WORK_SHORT
                        and (w_pad != h_pad or w_pad <= rife.MAX_WORK_SHORT)
                    )
                    if scale == '1.0' and fits:
                        self.assertEqual((wf, hf), (w_pad, h_pad))

    def test_spec_channel_formulas_and_pruning(self) -> None:
        s417 = rife.spec_for('4.17_lite')
        self.assertEqual((s417.c_enc, s417.c_feat, s417.n_blocks), (4, 0, 4))
        self.assertEqual((s417.b0_in_channels, s417.b_mid_in_channels), (15, 20))
        self.assertEqual([s417.block_out_channels(i) for i in range(4)], [5, 5, 5, 5])

        s422 = rife.spec_for('4.22_lite')
        self.assertEqual((s422.c_enc, s422.c_feat, s422.n_blocks), (4, 8, 4))
        self.assertEqual((s422.b0_in_channels, s422.b_mid_in_channels), (15, 28))
        self.assertEqual([s422.block_out_channels(i) for i in range(4)], [13, 13, 13, 5])

        s426 = rife.spec_for('4.26_heavy')
        self.assertEqual((s426.c_enc, s426.c_feat, s426.n_blocks), (16, 8, 5))
        self.assertEqual((s426.b0_in_channels, s426.b_mid_in_channels), (39, 52))
        self.assertEqual([s426.block_out_channels(i) for i in range(5)], [13, 13, 13, 13, 5])

    def test_config_sanitize_rife_scale(self) -> None:
        self.assertEqual(config.sanitize({'rife_scale': 'auto'})['rife_scale'], 'auto')
        self.assertEqual(config.sanitize({'rife_scale': '0.5'})['rife_scale'], '0.5')
        self.assertEqual(config.sanitize({'rife_scale': 0.1})['rife_scale'], '0.25')
        self.assertEqual(config.sanitize({'rife_scale': 9.0})['rife_scale'], '1.0')
        self.assertEqual(config.sanitize({'rife_scale': 'bad'})['rife_scale'], 'auto')
        self.assertEqual(config.sanitize({'rife_scale': float('nan')})['rife_scale'], '1.0')


class RifeEncodeCacheStateMachineTest(unittest.TestCase):
    """纯 Python 验证 RifeTrtPipeline.prepare_pair 跨帧 encode 缓存状态机。"""

    def _make_stub_pipe(self):
        from engine.rife_trt import RifeTrtPipeline

        class _FakeBuf:
            def __init__(self, name: str):
                self.name = name
                self.data = type('D', (), {'ptr': id(self)})()
                self.nbytes = 64

        class _FakeRt:
            class cudaMemcpyKind:
                cudaMemcpyDeviceToDevice = 3

            def cudaMemcpyAsync(self, dst, src, nbytes, kind, stream):
                return 0

        pipe = object.__new__(RifeTrtPipeline)
        pipe._rt = _FakeRt()
        pipe._check = lambda r, n: None
        pipe.is_scaled = False
        pipe._f0 = _FakeBuf('f0')
        pipe._f1 = _FakeBuf('f1')
        pipe._img0_full = _FakeBuf('i0')
        pipe._img1_full = _FakeBuf('i1')
        pipe._img0_work = pipe._img0_full
        pipe._img1_work = pipe._img1_full
        pipe._f0_id = None
        pipe._f1_id = None
        pipe.encode_hits = 0
        pipe.encode_runs = 0
        encoded_ptrs: list[int] = []

        def fake_encode(rgb_ptr, img_full, img_work, feat_buf, stream_ptr, ext_stream):
            encoded_ptrs.append(rgb_ptr)
            pipe.encode_runs += 1

        pipe._encode_slot = fake_encode
        return pipe, encoded_ptrs

    def test_sequential_hits_and_invalidation(self) -> None:
        pipe, log = self._make_stub_pipe()
        # Pair (0, 1): cold -> 2 encodes
        pipe.prepare_pair(0, 1, 100, 101, 0, None)
        self.assertEqual((pipe.encode_runs, pipe.encode_hits), (2, 0))
        # Pair (1, 2): frame 1 hits via slot swap -> only 1 encode (102)
        pipe.prepare_pair(1, 2, 101, 102, 0, None)
        self.assertEqual((pipe.encode_runs, pipe.encode_hits), (3, 1))
        self.assertEqual(log[-1], 102)
        # Repeated pair (1, 2): both hit -> 0 encodes
        pipe.prepare_pair(1, 2, 101, 102, 0, None)
        self.assertEqual((pipe.encode_runs, pipe.encode_hits), (3, 3))
        # Cut / invalidation -> next pair (2, 3) must re-encode both
        pipe.invalidate_cache()
        pipe.prepare_pair(2, 3, 102, 103, 0, None)
        self.assertEqual((pipe.encode_runs, pipe.encode_hits), (5, 3))
        # Non-sequential jump (10, 11) -> 2 encodes
        pipe.prepare_pair(10, 11, 110, 111, 0, None)
        self.assertEqual((pipe.encode_runs, pipe.encode_hits), (7, 3))
        # Same frame (11, 11) -> frame 11 hits twice (0 new encodes)
        pipe.prepare_pair(11, 11, 111, 111, 0, None)
        self.assertEqual((pipe.encode_runs, pipe.encode_hits), (7, 5))


class RifeScaleGuiTest(unittest.TestCase):
    def test_4k_auto_scale_hint_and_config_sync(self) -> None:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from tensorrife.ui.main_window import MainWindow

        _app = QApplication.instance() or QApplication([])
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
                video = root / 'clip4k.mp4'
                video.write_bytes(b'x')
                win.info = MediaInfo(
                    path=video, width=3840, height=2160,
                    fps=60.0, frames=61, duration=61 / 60.0, codec='hevc', bit_depth=10)
                win.model.setCurrentIndex(win.model.findData('4.22_lite'))
                win.rife_scale_combo.setCurrentIndex(win.rife_scale_combo.findData('auto'))
                win._refresh_model_controls()
                self.assertFalse(win.gimm_work_hint.isHidden())
                self.assertIn('1920×1088', win.gimm_work_hint.text())

                # 切到 1.0 -> 无缩放，不显示多余缩放提示
                win.rife_scale_combo.setCurrentIndex(win.rife_scale_combo.findData('1.0'))
                self.assertEqual(win.cfg['rife_scale'], '1.0')
                self.assertTrue(win.gimm_work_hint.isHidden())
            finally:
                win.close()
                config.CONFIG_PATH = orig_cfg
                config.OUTPUT_DIR = orig_out
                config.ANALYSIS_CACHE_DIR = orig_cache


if __name__ == '__main__':
    unittest.main()
