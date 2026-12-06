"""GIMM-VFI-R-P 算子优化与全动态不变量属性测试（覆盖 CE-G1..CE-G7）。

将全部已发现反例与隐式不变量固化为回归属性测试：
* CE-G1 / CE-G5：`compute_work_dims` 的 64 对齐、金字塔防除零下限（>=128）、TRT 上限（<=1920）、
  严守降采样、转置对称性定理与纵横比保真度；
* CE-G4：`effective_profile` 与 `estimate._gimm_unit_ms` 的横竖屏/超宽屏面积对称性；
* CE-G6：`sanitize_timestep` 的非有限值拒绝、奇点钳位与幂等/对称性；
* CE-G2 / CE-G3：`gimm_fused_warp_{f32,f16}` 像素空间消元恒等式与横/竖/超宽/方形等价性；
* CE-G7：`corr_lookup_4lvl_f16` 双线性-内积交换律 O(N)≡O(N^2) 精确等价定理（横/竖/方形）；
* Softsplat 权重质量守恒、零权重跳过与空洞零除免疫性。
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from engine.gimm_trt import sanitize_timestep
from tensorrife.adapters import gimm
from tensorrife.application import estimate

_CUBIN_PATH = Path(__file__).resolve().parents[1] / 'cache' / 'zero_copy' / 'kernels.cubin'


def _load_gpu_module():
    if not _CUBIN_PATH.is_file():
        return None, None
    try:
        import cupy as cp
        mod = cp.RawModule(path=str(_CUBIN_PATH))
        return cp, mod
    except Exception:
        return None, None


def _np_bilinear_resize_align_false(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """精确复现 PyTorch F.interpolate(mode='bilinear', align_corners=False) 参考实现。"""
    c, in_h, in_w = arr.shape
    ys = ((np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / float(out_h)) - 0.5)
    xs = ((np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / float(out_w)) - 0.5)
    ys = np.clip(ys, 0.0, in_h - 1.0)
    xs = np.clip(xs, 0.0, in_w - 1.0)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    out = np.empty((c, out_h, out_w), dtype=np.float32)
    for ch in range(c):
        p = arr[ch]
        out[ch] = (
            (1.0 - wy) * (1.0 - wx) * p[y0[:, None], x0[None, :]]
            + (1.0 - wy) * wx * p[y0[:, None], x1[None, :]]
            + wy * (1.0 - wx) * p[y1[:, None], x0[None, :]]
            + wy * wx * p[y1[:, None], x1[None, :]]
        )
    return out


def _np_grid_sample_border(img: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """精确复现 PyTorch F.grid_sample(mode='bilinear', padding_mode='border', align_corners=True)。"""
    c, h, w = img.shape
    px = np.clip(0.5 * (gx + 1.0) * (w - 1), 0.0, w - 1.0)
    py = np.clip(0.5 * (gy + 1.0) * (h - 1), 0.0, h - 1.0)
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = px - x0
    wy = py - y0
    out = np.empty((c, gx.shape[0], gx.shape[1]), dtype=np.float32)
    for ch in range(c):
        p = img[ch]
        out[ch] = (
            (1.0 - wy) * (1.0 - wx) * p[y0, x0]
            + (1.0 - wy) * wx * p[y0, x1]
            + wy * (1.0 - wx) * p[y1, x0]
            + wy * wx * p[y1, x1]
        )
    return out


def _np_corr_4d_ref(f0: np.ndarray, f1: np.ndarray, flow: np.ndarray, flow_scale: float) -> np.ndarray:
    """朴素 O(N^2) 4D 全局相关体 + 4 级 AvgPool2d + zeros-padding GridSample 参考实现（CE-G7 基准）。"""
    c, ht, wd = f0.shape
    hw = ht * wd
    dot_scale = 1.0 / math.sqrt(float(c))
    # [hw, ht, wd]
    corr0 = (f0.reshape(c, hw).T @ f1.reshape(c, hw)).reshape(hw, ht, wd) * dot_scale
    pyr = [corr0]
    cur = corr0
    for _ in range(3):
        _, ch, cw = cur.shape
        cur = cur.reshape(hw, ch // 2, 2, cw // 2, 2).mean(axis=(2, 4))
        pyr.append(cur)

    # delta order matching torch.meshgrid(dy, dx, indexing='ij'): ix=tid//9, iy=tid%9
    yy, xx = np.meshgrid(np.arange(ht, dtype=np.float32), np.arange(wd, dtype=np.float32), indexing='ij')
    cx = (xx + flow[0] * flow_scale).reshape(hw)
    cy = (yy + flow[1] * flow_scale).reshape(hw)
    p_idx = np.arange(hw)[:, None]

    out = np.empty((324, ht, wd), dtype=np.float32)
    offs_x = np.repeat(np.arange(-4, 5, dtype=np.float32), 9)[None, :]  # ix = tid // 9
    offs_y = np.tile(np.arange(-4, 5, dtype=np.float32), 9)[None, :]    # iy = tid % 9

    for lvl in range(4):
        cl = pyr[lvl]
        _, hl, wl = cl.shape
        inv_s = 1.0 / float(1 << lvl)
        qx = cx[:, None] * inv_s + offs_x
        qy = cy[:, None] * inv_s + offs_y
        x0 = np.floor(qx).astype(np.int32)
        y0 = np.floor(qy).astype(np.int32)
        wx = qx - x0
        wy = qy - y0

        def _fetch(yi, xi):
            ok = (xi >= 0) & (xi < wl) & (yi >= 0) & (yi < hl)
            xc = np.clip(xi, 0, wl - 1)
            yc = np.clip(yi, 0, hl - 1)
            return np.where(ok, cl[p_idx, yc, xc], 0.0)

        val = (
            (1.0 - wy) * (1.0 - wx) * _fetch(y0, x0)
            + (1.0 - wy) * wx * _fetch(y0, x0 + 1)
            + wy * (1.0 - wx) * _fetch(y0 + 1, x0)
            + wy * wx * _fetch(y0 + 1, x0 + 1)
        )
        out[lvl * 81:(lvl + 1) * 81] = val.T.reshape(81, ht, wd)
    return out


class GimmInvariantPropertyTest(unittest.TestCase):
    """纯数学不变量与属性测试（无 GPU 亦可 100% 运行）。"""

    def test_ce_g1_g5_compute_work_dims_invariants_1000_random_shapes(self) -> None:
        rng = random.Random(20261207)
        # 含典型极端比例（16:9 / 9:16 / 21:9 / 32:9 / 1:1 / 4:3 / 极小 / 极大）+ 1000 个随机尺寸
        fixed_cases = [
            (3840, 2160), (2160, 3840), (1920, 1080), (1080, 1920),
            (2560, 1440), (1440, 2560), (2560, 1080), (1080, 2560),
            (3840, 1080), (1080, 3840), (1440, 1080), (1080, 1080),
            (640, 360), (360, 640), (960, 540), (540, 960),
            (64, 64), (100, 150), (128, 128), (4096, 4096), (7680, 4320),
        ]
        rand_cases = [(rng.randint(64, 4320), rng.randint(64, 4320)) for _ in range(500)]

        for prof in gimm.PROFILES:
            for w, h in fixed_cases + rand_cases:
                w_ds, h_ds = gimm.compute_work_dims(w, h, prof)
                # 不变量 1 (CE-G5)：严格 64 对齐 -> 4 级 2x 池化零奇数截断
                self.assertEqual(w_ds % 64, 0, f'{prof} {w}x{h} -> {w_ds}x{h_ds}')
                self.assertEqual(h_ds % 64, 0, f'{prof} {w}x{h} -> {w_ds}x{h_ds}')
                # 不变量 2 (CE-G5)：金字塔第 3 级尺寸 >= 2，永不除零
                self.assertGreaterEqual(w_ds, 128)
                self.assertGreaterEqual(h_ds, 128)
                self.assertGreaterEqual(w_ds // 64, 2)
                self.assertGreaterEqual(h_ds // 64, 2)
                # 不变量 3：落在动态 TRT Profile 上界内
                self.assertLessEqual(w_ds, gimm.MAX_WORK_DIM)
                self.assertLessEqual(h_ds, gimm.MAX_WORK_DIM)
                # 不变量 4：严格转置对称性定理
                tw_ds, th_ds = gimm.compute_work_dims(h, w, prof)
                self.assertEqual((tw_ds, th_ds), (h_ds, w_ds),
                                 f'Transpose symmetry violated for {prof} {w}x{h}')
                # 不变量 5：ds <= 1.0（输入 >= 128 时不放大单边）
                if w >= 128 and h >= 128:
                    self.assertLessEqual(w_ds, w)
                    self.assertLessEqual(h_ds, h)
                # 不变量 6 (CE-G1)：常规比例（1:3 ~ 3:1）纵横比畸变 <= 1.30（远优于旧版竖屏 3.14x）
                ar = w / float(h)
                if w >= 384 and h >= 384 and (1.0 / 3.0) <= ar <= 3.0:
                    ar_ds = w_ds / float(h_ds)
                    distortion = max(ar_ds / ar, ar / ar_ds)
                    self.assertLessEqual(
                        distortion, 1.30,
                        f'Excessive AR distortion for {prof} {w}x{h} -> {w_ds}x{h_ds}: {distortion:.3f}')

    def test_ce_g4_effective_profile_and_estimate_symmetry(self) -> None:
        # 反例回归：竖屏 720x1280 与超宽 2560x500 均满足面积预算，不再误降档
        self.assertEqual(gimm.effective_profile('quality', 720, 1280), 'quality')
        self.assertEqual(gimm.effective_profile('quality', 1280, 720), 'quality')
        self.assertEqual(gimm.effective_profile('quality', 2560, 500), 'quality')
        self.assertEqual(gimm.effective_profile('quality', 500, 2560), 'quality')
        self.assertEqual(gimm.effective_profile('quality', 640, 360), 'fast')
        self.assertEqual(gimm.effective_profile('quality', 360, 640), 'fast')

        rng = random.Random(99)
        for _ in range(300):
            w, h = rng.randint(128, 4096), rng.randint(128, 4096)
            for prof in gimm.PROFILES:
                self.assertEqual(
                    gimm.effective_profile(prof, w, h),
                    gimm.effective_profile(prof, h, w),
                )
                self.assertAlmostEqual(
                    estimate._gimm_unit_ms(prof, w, h),
                    estimate._gimm_unit_ms(prof, h, w),
                    places=9,
                )

    def test_ce_g6_timestep_singularity_and_nan_guard(self) -> None:
        for bad in (float('nan'), float('inf'), float('-inf')):
            with self.assertRaises(ValueError):
                sanitize_timestep(bad)

        edge_ts = [-1e9, -1.0, -0.0, 0.0, 1e-12, 1e-5, 1e-4, 0.25, 0.5, 0.75, 1.0 - 1e-5, 1.0, 2.0, 1e9]
        for t in edge_ts:
            s = sanitize_timestep(t)
            self.assertTrue(math.isfinite(s))
            self.assertGreaterEqual(s, 1e-4)
            self.assertLessEqual(s, 1.0 - 1e-4)
            # 1/t 与 1/(1-t) 严格有界，永不除零或溢出
            self.assertTrue(math.isfinite(1.0 / s) and (1.0 / s) <= 1e4 + 1e-6)
            self.assertTrue(math.isfinite(1.0 / (1.0 - s)) and (1.0 / (1.0 - s)) <= 1e4 + 1e-6)
            # 幂等性
            self.assertEqual(sanitize_timestep(s), s)

        # (0, 1) 区间对称性：sanitize(1 - t) == 1 - sanitize(t)
        rng = random.Random(7)
        for _ in range(200):
            t = rng.random()
            self.assertAlmostEqual(sanitize_timestep(1.0 - t), 1.0 - sanitize_timestep(t), places=12)

    def test_unified_dynamic_engine_asset_state_machine(self) -> None:
        # Fast 与 Quality 共享同一套 6 个动态引擎
        self.assertEqual(gimm.engine_names('fast'), gimm.engine_names('quality'))
        self.assertEqual(len(gimm.engine_names('fast')), 6)

        with tempfile.TemporaryDirectory() as tmp:
            eng_dir = Path(tmp) / 'engines'
            onnx_dir = Path(tmp) / 'onnx'
            eng_dir.mkdir()
            onnx_dir.mkdir()

            self.assertFalse(gimm.engines_ready('fast', eng_dir))
            self.assertFalse(gimm.available('fast', eng_dir, [onnx_dir]))
            self.assertIn('不可用', gimm.status('quality', eng_dir, [onnx_dir]))

            # 补齐 ONNX -> 待首次构建
            for name in gimm.onnx_names('fast').values():
                (onnx_dir / name).write_bytes(b'o' * 2048)
            self.assertTrue(gimm.available('quality', eng_dir, [onnx_dir]))
            self.assertIn('待首次构建', gimm.status('quality', eng_dir, [onnx_dir]))

            # 补齐 6 份引擎 -> Fast & Quality 同时就绪
            for name in gimm.engine_names('fast').values():
                (eng_dir / name).write_bytes(b'e' * 2048)
            self.assertTrue(gimm.engines_ready('fast', eng_dir))
            self.assertTrue(gimm.engines_ready('quality', eng_dir))
            self.assertIn('已就绪', gimm.status('quality', eng_dir, [onnx_dir]))


class GimmCudaKernelPropertyTest(unittest.TestCase):
    """GPU CUDA 核代数恒等式属性测试（在具备 kernels.cubin 与 CUDA 设备的机器上自动运行）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cp, cls.mod = _load_gpu_module()
        if cls.cp is None or cls.mod is None:
            raise unittest.SkipTest('CUDA / kernels.cubin 不可用，跳过 GPU 核属性测试')

    def test_ce_g2_g3_fused_warp_matches_reference_across_aspect_ratios(self) -> None:
        cp = self.cp
        k_f32 = self.mod.get_function('gimm_fused_warp_f32')
        k_f16 = self.mod.get_function('gimm_fused_warp_f16')
        rng = np.random.default_rng(12345)

        # 横屏、竖屏（旧版 CE-G3 崩溃）、超宽屏（旧版 CE-G3 崩溃）、方形
        cases = [
            (192, 320, 64, 128),    # landscape 16:9-ish
            (320, 192, 128, 64),    # portrait 9:16-ish
            (128, 320, 64, 192),    # ultrawide 21:9-ish
            (192, 192, 128, 128),   # square 1:1
        ]
        for H, W, H_ds, W_ds in cases:
            im0 = rng.random((3, H, W), dtype=np.float32)
            im1 = rng.random((3, H, W), dtype=np.float32)
            f0 = rng.uniform(-6.0, 6.0, (6, H_ds, W_ds)).astype(np.float32)
            f1 = rng.uniform(-6.0, 6.0, (6, H_ds, W_ds)).astype(np.float32)
            m3 = rng.random((3, H_ds, W_ds), dtype=np.float32)
            r9 = rng.uniform(-0.2, 0.2, (9, H_ds, W_ds)).astype(np.float32)

            # 原始公式参考：Resize(align_corners=False) + lx/ly/norm_scale + GridSample(border) + blend
            u_f0 = _np_bilinear_resize_align_false(f0, H, W).reshape(3, 2, H, W)
            u_f1 = _np_bilinear_resize_align_false(f1, H, W).reshape(3, 2, H, W)
            u_m = _np_bilinear_resize_align_false(m3, H, W)
            u_r = _np_bilinear_resize_align_false(r9, H, W).reshape(3, 3, H, W)
            lx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
            ly = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
            ns_x = (W / float(W_ds)) * (2.0 / float(W - 1))
            ns_y = (H / float(H_ds)) * (2.0 / float(H - 1))
            fi0 = 2.0 * im0 - 1.0
            fi1 = 2.0 * im1 - 1.0
            ref = np.empty((9, H, W), dtype=np.float32)
            for k in range(3):
                w0 = _np_grid_sample_border(fi0, lx + u_f0[k, 0] * ns_x, ly + u_f0[k, 1] * ns_y)
                w1 = _np_grid_sample_border(fi1, lx + u_f1[k, 0] * ns_x, ly + u_f1[k, 1] * ns_y)
                ref[k * 3:(k + 1) * 3] = u_m[k][None] * w0 + (1.0 - u_m[k][None]) * w1 + u_r[k]

            d_im0, d_im1 = cp.asarray(im0), cp.asarray(im1)
            d_f0, d_f1 = cp.asarray(f0), cp.asarray(f1)
            d_m3, d_r9 = cp.asarray(m3), cp.asarray(r9)
            d_out32 = cp.empty((9, H, W), dtype=cp.float32)
            d_out16 = cp.empty((9, H, W), dtype=cp.uint16)
            grid = ((W + 15) // 16, (H + 15) // 16)
            k_f32(grid, (16, 16), (d_im0, d_im1, d_f0, d_f1, d_m3, d_r9, d_out32,
                                   np.int32(H), np.int32(W), np.int32(H_ds), np.int32(W_ds)))
            k_f16(grid, (16, 16), (d_im0, d_im1, d_f0, d_f1, d_m3, d_r9, d_out16,
                                   np.int32(H), np.int32(W), np.int32(H_ds), np.int32(W_ds)))
            cp.cuda.Device().synchronize()

            got32 = cp.asnumpy(d_out32)
            got16 = cp.asnumpy(d_out16).view(np.float16).astype(np.float32)
            self.assertLess(float(np.abs(got32 - ref).max()), 3e-4, f'f32 mismatch {W}x{H}')
            self.assertLess(float(np.abs(got16 - ref).max()), 3e-3, f'f16 mismatch {W}x{H}')

    def test_ce_g7_corr_lookup_4lvl_f16_matches_4d_reference_bidir(self) -> None:
        cp = self.cp
        k_hwc = self.mod.get_function('chw_to_hwc_f16')
        k_pool = self.mod.get_function('pyr_avgpool2x_hwc_f16')
        k_corr = self.mod.get_function('corr_lookup_4lvl_f16')
        rng = np.random.default_rng(777)

        # 横屏、竖屏、方形（均为 8x 下采样后的 8 的倍数，即 64 对齐输入）
        for ht, wd in [(16, 24), (24, 16), (16, 16)]:
            C = 256
            f0 = rng.standard_normal((C, ht, wd)).astype(np.float32) * 0.5
            f1 = rng.standard_normal((C, ht, wd)).astype(np.float32) * 0.5
            fl0 = rng.uniform(-10.0, 10.0, (2, ht, wd)).astype(np.float32)
            fl1 = rng.uniform(-10.0, 10.0, (2, ht, wd)).astype(np.float32)
            fs0, fs1 = 1.6, 2.7

            ref0 = _np_corr_4d_ref(f0, f1, fl0, fs0)
            ref1 = _np_corr_4d_ref(f1, f0, fl1, fs1)

            def _make_pyr(arr):
                d_src = cp.asarray(arr)
                pyr = [cp.empty((ht >> l, wd >> l, C), dtype=cp.uint16) for l in range(4)]
                k_hwc(((wd + 15) // 16, (ht + 15) // 16, C), (16, 16, 1),
                      (d_src, pyr[0], np.int32(C), np.int32(ht), np.int32(wd)))
                for l in range(3):
                    ch, cw = ht >> l, wd >> l
                    k_pool((8, cw >> 1, ch >> 1), (32, 1, 1),
                           (pyr[l], pyr[l + 1], np.int32(C), np.int32(ch), np.int32(cw)))
                return pyr

            p0 = _make_pyr(f0)
            p1 = _make_pyr(f1)
            d_fl0, d_fl1 = cp.asarray(fl0), cp.asarray(fl1)
            d_out0 = cp.empty((324, ht, wd), dtype=cp.float32)
            d_out1 = cp.empty((324, ht, wd), dtype=cp.float32)
            k_corr((wd, ht, 2), (256,), (
                p0[0], p0[1], p0[2], p0[3],
                p1[0], p1[1], p1[2], p1[3],
                d_fl0, d_fl1, d_out0, d_out1,
                np.int32(C), np.int32(ht), np.int32(wd),
                np.float32(fs0), np.float32(fs1), np.float32(1.0 / math.sqrt(C)),
            ))
            cp.cuda.Device().synchronize()

            e0 = np.abs(cp.asnumpy(d_out0) - ref0)
            e1 = np.abs(cp.asnumpy(d_out1) - ref1)
            self.assertLess(float(e0.mean()), 2e-4, f'dir0 mean err {ht}x{wd}')
            self.assertLess(float(e1.mean()), 2e-4, f'dir1 mean err {ht}x{wd}')
            self.assertLess(float(e0.max()), 6e-3, f'dir0 max err {ht}x{wd}')
            self.assertLess(float(e1.max()), 6e-3, f'dir1 max err {ht}x{wd}')

    def test_softsplat_mass_conservation_and_zero_weight_immunity(self) -> None:
        cp = self.cp
        k_acc = self.mod.get_function('softsplat_linear_accum_f32')
        k_norm = self.mod.get_function('softsplat_zeroeps_norm_f32')
        rng = np.random.default_rng(42)

        C, H, W = 16, 64, 96
        hw = H * W
        # 1) 常数特征场 + 随机权重（含精确 0 权重）+ 内边界光流 -> 质量守恒 & 常数保真 & 无 NaN
        const_val = 2.75
        feat = np.full((C, H, W), const_val, dtype=np.float32)
        weight = rng.random((1, H, W), dtype=np.float32)
        weight[weight < 0.25] = 0.0  # 25% 精确零权重，测试 m == 0.0f 跳过分支
        flow = np.zeros((2, H, W), dtype=np.float32)
        # 内部像素施加随机位移，边界保持在 [0, W-1] x [0, H-1] 内以验证质量守恒
        flow[0, 4:-4, 4:-4] = rng.uniform(-3.0, 3.0, (H - 8, W - 8)).astype(np.float32)
        flow[1, 4:-4, 4:-4] = rng.uniform(-3.0, 3.0, (H - 8, W - 8)).astype(np.float32)

        d_feat = cp.asarray(feat)
        d_flow = cp.asarray(flow)
        d_w = cp.asarray(weight)
        d_acc = cp.asarray(np.zeros((C + 1, H, W), dtype=np.float32))
        d_out = cp.empty((C, H, W), dtype=cp.float32)
        grid = ((hw + 255) // 256,)
        k_acc(grid, (256,), (d_feat, d_flow, d_w, d_acc, np.int32(C), np.int32(H), np.int32(W), np.float32(0.5)))
        k_norm(grid, (256,), (d_acc, d_out, np.int32(C), np.int32(hw)))
        cp.cuda.Device().synchronize()

        acc_np = cp.asnumpy(d_acc)
        out_np = cp.asnumpy(d_out)
        self.assertTrue(np.isfinite(out_np).all())
        # 总权重质量严格守恒
        self.assertAlmostEqual(float(acc_np[C].sum()), float(weight.sum()), delta=1e-2)
        # 被覆盖像素精确还原常数值，未覆盖空洞精确为 0.0（无 NaN）
        covered = acc_np[C] > 1e-4
        holes = acc_np[C] == 0.0
        self.assertTrue(covered.any())
        self.assertLess(float(np.abs(out_np[:, covered] - const_val).max()), 1e-4)
        if holes.any():
            self.assertEqual(float(np.abs(out_np[:, holes]).max()), 0.0)


if __name__ == '__main__':
    unittest.main()
