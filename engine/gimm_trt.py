"""零 PyTorch 依赖的全动态 O(N) GIMM-VFI-R-P 纯 TensorRT FP16 推理管线。

设计铁律：
1. 零 PyTorch 运行时依赖：仅依赖 tensorrt_bindings + cupy + cuda.bindings.runtime + 预编译 kernels.cubin；
2. 零 NVRTC 编译：严禁调用 cp.full / cp.linspace / .fill()，只用 cp.asarray(np....)、cudaMemsetAsync 与 cudaMemcpyAsync；
3. 全动态任意分辨率与纵横比：6 个通用动态 FP16 引擎 + O(N) 局部相关 CUDA 核 + 融合 Warp CUDA 核，
   原生支持 16:9 / 9:16 竖屏 / 21:9 超宽屏 / 1:1 方形，彻底消除 4D 相关矩阵显存爆炸；
4. 同一帧对插多帧（h > 1）复用 Head（RAFT + 提升后的 AMT upsample + 特征金字塔），仅按 t 跑 softsplat + Core + Combine。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from tensorrife.adapters import gimm as gimm_adapter

# 动态引擎优化 Profile 规范：(min_hw, opt_hw, max_hw, fp16_inputs, shape_builder)
_DYN_PROFILES = {
    'raft_enc': (
        (128, 128), (512, 960), (1280, 1280), (),
        lambda H, W: {'im0_ds': (1, 3, H, W), 'im1_ds': (1, 3, H, W)},
    ),
    'raft_upd': (
        (16, 16), (64, 120), (160, 160), (),
        lambda ht, wd: {
            'net_b2': (2, 128, ht, wd), 'inp_b2': (2, 128, ht, wd),
            'corr': (2, 324, ht, wd), 'flow': (2, 2, ht, wd),
        },
    ),
    'head_post': (
        (128, 128), (512, 960), (1280, 1280), (),
        lambda H, W: {
            'flow_low': (2, 2, H // 8, W // 8), 'up_mask': (2, 576, H // 8, W // 8),
            'lx_ds': (1, 1, 1, W), 'ly_ds': (1, 1, H, 1), 'inv_ds': (1, 2, 1, 1),
        },
    ),
    'core_a': (
        (128, 128), (512, 960), (1280, 1280), (),
        lambda H, W: {
            'im0_ds': (1, 3, H, W), 'im1_ds': (1, 3, H, W),
            'pl0': (1, 16, H, W), 'pl1': (1, 16, H, W),
            'tp0': (1, 16, H, W), 'tp1': (1, 16, H, W),
            'flow_scaler': (1, 1, 1, 1),
            'u0': (1, 128, H // 4, W // 4), 'u1': (1, 128, H // 4, W // 4),
            't_val': (1, 1, 1, 1), 'yx_coord': (1, 2, H, W),
            'lx_4': (1, 1, 1, W // 4), 'ly_4': (1, 1, H // 4, 1), 'inv_4': (1, 2, 1, 1),
        },
    ),
    'core_b': (
        (128, 128), (512, 960), (1280, 1280), (),
        lambda H, W: {
            'im0_ds': (1, 3, H, W), 'im1_ds': (1, 3, H, W),
            'fd0': (1, 64, H, W), 'fd1': (1, 64, H, W),
            'ft_4': (1, 128, H // 4, W // 4), 'mask_4': (1, 1, H // 4, W // 4),
            'flow0_4': (1, 2, H // 4, W // 4), 'flow1_4': (1, 2, H // 4, W // 4),
            'f0_8': (1, 2, H // 8, W // 8), 'f1_8': (1, 2, H // 8, W // 8),
            'corr_4': (1, 648, H // 8, W // 8),
            'lx_ds': (1, 1, 1, W), 'ly_ds': (1, 1, H, 1), 'inv_ds': (1, 2, 1, 1),
        },
    ),
    'combine': (
        (128, 128), (2176, 3840), (4096, 4096), ('warps',),
        lambda H, W: {'warps': (1, 9, H, W)},
    ),
}

_T_EPS = 1e-4
_RAFT_ITERS = 8


def sanitize_timestep(t: float) -> float:
    """校验证明不变量 CE-G6：拒绝非有限值并将 t 钳位到 [1e-4, 1-1e-4]，杜绝 1/t 与 1/(1-t) 除零。"""
    t_f = float(t)
    if not math.isfinite(t_f):
        raise ValueError(f'GIMM timestep must be finite, got {t!r}')
    if t_f < _T_EPS:
        return _T_EPS
    if t_f > 1.0 - _T_EPS:
        return 1.0 - _T_EPS
    return t_f


def _build_trt_engine(role: str, onnx_path: Path, out_path: Path, timing_cache: Path) -> Path:
    """直接通过 tensorrt_bindings 构建动态 FP16 引擎（无需 trtexec 子进程或中转目录）。"""
    import tensorrt_bindings as trt

    min_hw, opt_hw, max_hw, fp16_inputs, shape_fn = _DYN_PROFILES[role]
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f'GIMM ONNX 解析失败（{onnx_path.name}）：\n{errs}')

    for i in range(network.num_inputs):
        inp = network.get_input(i)
        if inp.name in fp16_inputs:
            inp.dtype = trt.float16

    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.builder_optimization_level = 3
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    tc_bytes = timing_cache.read_bytes() if timing_cache.is_file() else b''
    cfg.set_timing_cache(cfg.create_timing_cache(tc_bytes), ignore_mismatch=False)

    prof = builder.create_optimization_profile()
    s_min, s_opt, s_max = shape_fn(*min_hw), shape_fn(*opt_hw), shape_fn(*max_hw)
    for name in s_min:
        prof.set_shape(name, s_min[name], s_opt[name], s_max[name])
    cfg.add_optimization_profile(prof)

    print(f'[GIMM] Building dynamic TRT FP16 engine: {out_path.name}', flush=True)
    started = time.perf_counter()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError(f'GIMM TensorRT 引擎构建失败：{out_path.name}')
    wall = time.perf_counter() - started

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(plan))
    try:
        timing_cache.write_bytes(bytes(cfg.get_timing_cache().serialize()))
        (out_path.parent / (out_path.name + '.build.time')).write_text(
            json.dumps({'model': out_path.stem, 'dynamic': True, 'wall_seconds': round(wall, 2)},
                       ensure_ascii=False),
            encoding='utf-8',
        )
    except OSError:
        pass
    return out_path


def ensure_gimm_engines(
    profile: str,
    *,
    engine_dir: Path,
    staging_dir: Path | None = None,
    prefer_staging: bool = False,
    trtexec: Path | None = None,
    search_dirs: list[Path] | None = None,
) -> dict[str, Path]:
    """确保 6 份通用动态 GIMM TensorRT 引擎全部落在 engine_dir 中。"""
    del staging_dir, prefer_staging, trtexec  # 纯 tensorrt_bindings 构建，不再依赖 trtexec 中转
    prof = gimm_adapter.normalize_profile(profile)
    eng_paths = gimm_adapter.engine_paths(prof, engine_dir)
    ox_names = gimm_adapter.onnx_names(prof)
    dirs = search_dirs if search_dirs is not None else gimm_adapter.default_onnx_dirs()
    engine_dir.mkdir(parents=True, exist_ok=True)
    timing_cache = engine_dir / '_timing.cache'

    resolved: dict[str, Path] = {}
    for role in gimm_adapter.ENGINE_ROLES:
        dst = eng_paths[role]
        if dst.is_file() and dst.stat().st_size > 1024:
            resolved[role] = dst
            continue
        prebuilt = gimm_adapter.find_prebuilt_engine(dst.name, dirs)
        if prebuilt is not None:
            print(f'[GIMM] Staging prebuilt engine: {prebuilt.name} -> {dst}', flush=True)
            shutil.copy2(prebuilt, dst)
            resolved[role] = dst
            continue
        onnx = gimm_adapter.find_onnx(ox_names[role], dirs)
        if onnx is None:
            raise RuntimeError(
                f'找不到 GIMM-VFI 模型 ONNX：{ox_names[role]}（已查找：{", ".join(str(d) for d in dirs)}）')
        resolved[role] = _build_trt_engine(role, onnx, dst, timing_cache)
    return resolved


class _TrtRunner:
    """零分配动态 TensorRT 执行封装（支持跨引擎共享动态显存工作区）。"""

    def __init__(self, engine_path: Path, runtime, trt_mod,
                 input_shapes: dict[str, tuple[int, ...]] | None = None):
        self.path = engine_path
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Failed to deserialize GIMM TRT engine: {engine_path}')
        if hasattr(self.engine, 'create_execution_context_without_device_memory'):
            self.context = self.engine.create_execution_context_without_device_memory()
            self.uses_shared_scratch = True
        else:
            self.context = self.engine.create_execution_context()
            self.uses_shared_scratch = False
        self.io_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = [n for n in self.io_names
                        if self.engine.get_tensor_mode(n) == trt_mod.TensorIOMode.OUTPUT]
        if input_shapes:
            for k, shp in input_shapes.items():
                if not self.context.set_input_shape(k, shp):
                    raise RuntimeError(
                        f'GIMM TRT set_input_shape failed on {engine_path.name}: {k}={shp}')
        self.scratch_bytes = (
            int(self.context.update_device_memory_size_for_shapes())
            if self.uses_shared_scratch else 0
        )

    def bind_scratch(self, ptr: int, nbytes: int) -> None:
        if self.uses_shared_scratch and self.scratch_bytes > 0:
            self.context.set_device_memory(int(ptr), int(nbytes))

    def output_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes = {}
        for name in self.outputs:
            shp = tuple(self.context.get_tensor_shape(name))
            if any(d < 0 for d in shp):
                raise RuntimeError(
                    f'GIMM TRT unresolved output shape on {self.path.name}: {name}={shp}')
            shapes[name] = shp
        return shapes

    def run_ptrs(self, ptr_map: dict[str, int], stream_ptr: int) -> None:
        for name in self.io_names:
            self.context.set_tensor_address(name, int(ptr_map[name]))
        if not self.context.execute_async_v3(stream_handle=int(stream_ptr)):
            raise RuntimeError(f'GIMM TRT execute_async_v3 failed on {self.path.name}')


class GimmTrtPipeline:
    """全动态 O(N) 纯 TensorRT + CUDA GIMM-VFI-R-P 零拷贝管线。"""

    def __init__(
        self,
        runtime,
        trt_mod,
        cp_mod,
        rt_mod,
        check_fn,
        kernel_module,
        *,
        h_pad: int,
        w_pad: int,
        profile: str,
        engine_paths: dict[str, Path],
        work_dims: tuple[int, int] | None = None,
    ):
        self._cp = cp_mod
        self._rt = rt_mod
        self._check = check_fn
        self.h_pad = int(h_pad)
        self.w_pad = int(w_pad)
        self.profile = gimm_adapter.normalize_profile(profile)
        if work_dims is not None:
            self.w_ds, self.h_ds = int(work_dims[0]), int(work_dims[1])
        else:
            self.w_ds, self.h_ds = gimm_adapter.compute_work_dims(self.w_pad, self.h_pad, self.profile)
        if self.w_ds % 64 != 0 or self.h_ds % 64 != 0 or self.w_ds < 128 or self.h_ds < 128:
            raise ValueError(f'GIMM work_dims must be 64-aligned and >=128, got {self.w_ds}x{self.h_ds}')

        self._h4, self._w4 = self.h_ds // 4, self.w_ds // 4
        self._ht, self._wd = self.h_ds // 8, self.w_ds // 8
        self._hw_ds = self.h_ds * self.w_ds
        self._grid_ds = ((self._hw_ds + 255) // 256,)
        self._grid_full = ((self.w_pad + 15) // 16, (self.h_pad + 15) // 16)
        self._block = (256,)

        # 绑定全部 6 个动态引擎的实际形状并共享单一按需显存工作区
        self.raft_enc = _TrtRunner(
            engine_paths['raft_enc'], runtime, trt_mod,
            input_shapes=_DYN_PROFILES['raft_enc'][4](self.h_ds, self.w_ds))
        self.raft_upd = _TrtRunner(
            engine_paths['raft_upd'], runtime, trt_mod,
            input_shapes=_DYN_PROFILES['raft_upd'][4](self._ht, self._wd))
        self.head_post = _TrtRunner(
            engine_paths['head_post'], runtime, trt_mod,
            input_shapes=_DYN_PROFILES['head_post'][4](self.h_ds, self.w_ds))
        self.core_a = _TrtRunner(
            engine_paths['core_a'], runtime, trt_mod,
            input_shapes=_DYN_PROFILES['core_a'][4](self.h_ds, self.w_ds))
        self.core_b = _TrtRunner(
            engine_paths['core_b'], runtime, trt_mod,
            input_shapes=_DYN_PROFILES['core_b'][4](self.h_ds, self.w_ds))
        self.combine = _TrtRunner(
            engine_paths['combine'], runtime, trt_mod,
            input_shapes={'warps': (1, 9, self.h_pad, self.w_pad)})

        runners = (self.raft_enc, self.raft_upd, self.head_post, self.core_a, self.core_b, self.combine)
        max_scratch = max((r.scratch_bytes for r in runners), default=0)
        self._trt_scratch = cp_mod.empty((max(1, max_scratch),), dtype=cp_mod.uint8) if max_scratch > 0 else None
        if self._trt_scratch is not None:
            s_ptr = int(self._trt_scratch.data.ptr)
            for r in runners:
                r.bind_scratch(s_ptr, max_scratch)

        # 加载预编译 CUDA 核
        self.k_splat_acc = kernel_module.get_function('softsplat_linear_accum_f32')
        self.k_splat_norm = kernel_module.get_function('softsplat_zeroeps_norm_f32')
        self.k_resize = kernel_module.get_function('bilinear_resize_rgb_f32')
        self.k_fused_warp_f16 = kernel_module.get_function('gimm_fused_warp_f16')
        self.k_chw_to_hwc_f16 = kernel_module.get_function('chw_to_hwc_f16')
        self.k_pyr_pool_f16 = kernel_module.get_function('pyr_avgpool2x_hwc_f16')
        self.k_corr_4lvl_f16 = kernel_module.get_function('corr_lookup_4lvl_f16')

        # 静态坐标张量（零 NVRTC：纯 cp.asarray(np....)）
        cy_s = -1.0 + 2.0 * (0.5 + np.arange(self.h_ds, dtype=np.float32)) / float(self.h_ds)
        cx_s = -1.0 + 2.0 * (0.5 + np.arange(self.w_ds, dtype=np.float32)) / float(self.w_ds)
        yy, xx = np.meshgrid(cy_s, cx_s, indexing='ij')
        yx_coord = np.stack([yy, xx], axis=0)[None, ...].astype(np.float32)

        self.buf: dict[str, object] = {
            'im0_ds': cp_mod.empty((1, 3, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'im1_ds': cp_mod.empty((1, 3, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'tp0': cp_mod.empty((1, 16, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'tp1': cp_mod.empty((1, 16, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'splat_accum0': cp_mod.empty((17, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'splat_accum1': cp_mod.empty((17, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            't_val': cp_mod.asarray(np.full((1, 1, 1, 1), 0.5, dtype=np.float32)),
            'yx_coord': cp_mod.asarray(yx_coord),
            'lx_ds': cp_mod.asarray(np.linspace(-1.0, 1.0, self.w_ds, dtype=np.float32).reshape(1, 1, 1, self.w_ds)),
            'ly_ds': cp_mod.asarray(np.linspace(-1.0, 1.0, self.h_ds, dtype=np.float32).reshape(1, 1, self.h_ds, 1)),
            'inv_ds': cp_mod.asarray(np.array([2.0 / (self.w_ds - 1), 2.0 / (self.h_ds - 1)], dtype=np.float32).reshape(1, 2, 1, 1)),
            'lx_4': cp_mod.asarray(np.linspace(-1.0, 1.0, self._w4, dtype=np.float32).reshape(1, 1, 1, self._w4)),
            'ly_4': cp_mod.asarray(np.linspace(-1.0, 1.0, self._h4, dtype=np.float32).reshape(1, 1, self._h4, 1)),
            'inv_4': cp_mod.asarray(np.array([2.0 / (self._w4 - 1), 2.0 / (self._h4 - 1)], dtype=np.float32).reshape(1, 2, 1, 1)),
            'corr_raft': cp_mod.empty((2, 324, self._ht, self._wd), dtype=cp_mod.float32),
            'corr_4': cp_mod.empty((1, 648, self._ht, self._wd), dtype=cp_mod.float32),
            'flow_a': cp_mod.empty((2, 2, self._ht, self._wd), dtype=cp_mod.float32),
            'flow_b': cp_mod.empty((2, 2, self._ht, self._wd), dtype=cp_mod.float32),
            'net_alt': cp_mod.empty((2, 128, self._ht, self._wd), dtype=cp_mod.float32),
            'warps': cp_mod.empty((1, 9, self.h_pad, self.w_pad), dtype=cp_mod.uint16),
        }
        for r in (self.raft_enc, self.head_post, self.core_a, self.core_b):
            for name, shp in r.output_shapes().items():
                self.buf[name] = cp_mod.empty(shp, dtype=cp_mod.float32)
        self.buf['up_mask'] = cp_mod.empty((2, 576, self._ht, self._wd), dtype=cp_mod.float32)

        # 4 级 FP16 HWC 特征金字塔（fmap0/1 给 RAFT，p_fmap0/1 给 Core BidirCorr）
        def _alloc_pyr():
            return [
                cp_mod.empty((self._ht >> lvl, self._wd >> lvl, 256), dtype=cp_mod.uint16)
                for lvl in range(4)
            ]
        self._pyr_f0 = _alloc_pyr()
        self._pyr_f1 = _alloc_pyr()
        self._pyr_p0 = _alloc_pyr()
        self._pyr_p1 = _alloc_pyr()

        self._ptrs: dict[str, int] = {name: int(arr.data.ptr) for name, arr in self.buf.items()}
        self._t_host = np.array([0.5], dtype=np.float32)
        self._last_t: float | None = 0.5

    def _build_f16_pyramid(self, src_chw, pyr: list, ext_stream) -> None:
        ht, wd = self._ht, self._wd
        with ext_stream:
            self.k_chw_to_hwc_f16(
                ((wd + 15) // 16, (ht + 15) // 16, 256), (16, 16, 1),
                (src_chw, pyr[0], np.int32(256), np.int32(ht), np.int32(wd)))
            for lvl in range(3):
                ch, cw = ht >> lvl, wd >> lvl
                self.k_pyr_pool_f16(
                    (8, cw >> 1, ch >> 1), (32, 1, 1),
                    (pyr[lvl], pyr[lvl + 1], np.int32(256), np.int32(ch), np.int32(cw)))

    def _launch_corr_bidir(
        self, pyr0: list, pyr1: list,
        flow0_ptr: int, flow1_ptr: int,
        out0_ptr: int, out1_ptr: int,
        fs0: float, fs1: float, ext_stream,
    ) -> None:
        with ext_stream:
            self.k_corr_4lvl_f16(
                (self._wd, self._ht, 2), (256,),
                (pyr0[0], pyr0[1], pyr0[2], pyr0[3],
                 pyr1[0], pyr1[1], pyr1[2], pyr1[3],
                 np.uint64(flow0_ptr), np.uint64(flow1_ptr),
                 np.uint64(out0_ptr), np.uint64(out1_ptr),
                 np.int32(256), np.int32(self._ht), np.int32(self._wd),
                 np.float32(fs0), np.float32(fs1), np.float32(1.0 / 16.0)))

    def prepare_pair(self, im0_ptr: int, im1_ptr: int,
                     stream_ptr: int, ext_stream) -> None:
        """为当前帧对 (im0, im1) 计算 1 次下采样、RAFT、提升后的 AMT upsample 与 4 级特征金字塔。"""
        s_ptr = int(stream_ptr)
        with ext_stream:
            self.k_resize(
                self._grid_ds, self._block,
                (int(im0_ptr), self.buf['im0_ds'],
                 np.int32(self.h_pad), np.int32(self.w_pad),
                 np.int32(self.h_ds), np.int32(self.w_ds)))
            self.k_resize(
                self._grid_ds, self._block,
                (int(im1_ptr), self.buf['im1_ds'],
                 np.int32(self.h_pad), np.int32(self.w_pad),
                 np.int32(self.h_ds), np.int32(self.w_ds)))

        # 1) Encoder + hoisted upsamples
        self.raft_enc.run_ptrs(self._ptrs, s_ptr)

        # 2) Build O(N) FP16 HWC pyramids ONCE for RAFT & Core BidirCorr
        self._build_f16_pyramid(self.buf['fmap0'], self._pyr_f0, ext_stream)
        self._build_f16_pyramid(self.buf['fmap1'], self._pyr_f1, ext_stream)
        self._build_f16_pyramid(self.buf['p_fmap0'], self._pyr_p0, ext_stream)
        self._build_f16_pyramid(self.buf['p_fmap1'], self._pyr_p1, ext_stream)

        # 3) 8x RAFT GRU iterations using O(N) CUDA correlation (zero 4D matrix!)
        self._check(
            self._rt.cudaMemsetAsync(self._ptrs['flow_a'], 0, self.buf['flow_a'].nbytes, s_ptr),
            'gimm zero raft flow')
        flow_stride = 2 * self._ht * self._wd * 4
        corr_stride = 324 * self._ht * self._wd * 4
        net_in, net_out = self._ptrs['net_b2'], self._ptrs['net_alt']
        fl_in, fl_out = self._ptrs['flow_a'], self._ptrs['flow_b']
        upd_ptrs = {
            'inp_b2': self._ptrs['inp_b2'],
            'corr': self._ptrs['corr_raft'],
            'up_mask': self._ptrs['up_mask'],
        }
        c0_ptr = self._ptrs['corr_raft']
        c1_ptr = c0_ptr + corr_stride
        for _ in range(_RAFT_ITERS):
            self._launch_corr_bidir(
                self._pyr_f0, self._pyr_f1,
                fl_in, fl_in + flow_stride,
                c0_ptr, c1_ptr, 1.0, 1.0, ext_stream)
            upd_ptrs['net_b2'] = net_in
            upd_ptrs['net_out'] = net_out
            upd_ptrs['flow'] = fl_in
            upd_ptrs['flow_out'] = fl_out
            self.raft_upd.run_ptrs(upd_ptrs, s_ptr)
            net_in, net_out = net_out, net_in
            fl_in, fl_out = fl_out, fl_in

        # 4) Post-head: convex 8x upsample + flow norm + splat weights + cnn_encoder
        self._ptrs['flow_low'] = fl_in
        self.head_post.run_ptrs(self._ptrs, s_ptr)

    def synthesize_at(self, t: float, im0_ptr: int, im1_ptr: int, out_ptr: int,
                      stream_ptr: int, ext_stream) -> None:
        """基于已准备好的 Head 特征，在任意时刻 t ∈ (0, 1) 合成全分辨率中间帧。"""
        t_f = sanitize_timestep(t)
        s_ptr = int(stream_ptr)

        # 1) CUDA softsplat (<0.5 ms)
        self._check(
            self._rt.cudaMemsetAsync(self._ptrs['splat_accum0'], 0, self.buf['splat_accum0'].nbytes, s_ptr),
            'gimm memset splat0')
        self._check(
            self._rt.cudaMemsetAsync(self._ptrs['splat_accum1'], 0, self.buf['splat_accum1'].nbytes, s_ptr),
            'gimm memset splat1')
        with ext_stream:
            self.k_splat_acc(
                self._grid_ds, self._block,
                (self.buf['pl0'], self.buf['f01'], self.buf['w1'], self.buf['splat_accum0'],
                 np.int32(16), np.int32(self.h_ds), np.int32(self.w_ds), np.float32(t_f)))
            self.k_splat_norm(
                self._grid_ds, self._block,
                (self.buf['splat_accum0'], self.buf['tp0'],
                 np.int32(16), np.int32(self._hw_ds)))
            self.k_splat_acc(
                self._grid_ds, self._block,
                (self.buf['pl1'], self.buf['f10'], self.buf['w2'], self.buf['splat_accum1'],
                 np.int32(16), np.int32(self.h_ds), np.int32(self.w_ds), np.float32(1.0 - t_f)))
            self.k_splat_norm(
                self._grid_ds, self._block,
                (self.buf['splat_accum1'], self.buf['tp1'],
                 np.int32(16), np.int32(self._hw_ds)))

        # 2) 异步更新时刻标量 t_val（受 sanitize_timestep 保护，无 NaN 粘滞）
        if self._last_t is None or abs(t_f - self._last_t) > 1e-6:
            self._t_host[0] = t_f
            self._check(
                self._rt.cudaMemcpyAsync(
                    self._ptrs['t_val'], int(self._t_host.ctypes.data), 4,
                    self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice, s_ptr),
                'gimm upload t_val')
            self._last_t = t_f

        # 3) CoreA (HypoNet + AMT Init) -> O(N) BidirCorr -> CoreB (AMT Update4 + Final)
        self.core_a.run_ptrs(self._ptrs, s_ptr)
        corr_stride = 324 * self._ht * self._wd * 4
        c4_ptr = self._ptrs['corr_4']
        self._launch_corr_bidir(
            self._pyr_p0, self._pyr_p1,
            self._ptrs['f1_8'], self._ptrs['f0_8'],
            c4_ptr, c4_ptr + corr_stride,
            1.0 / (1.0 - t_f), 1.0 / t_f, ext_stream)
        self.core_b.run_ptrs(self._ptrs, s_ptr)

        # 4) Fused CUDA Warp (零 4K 中间张量，直接写 FP16 warps) + Slim 7x7 Combine TRT
        with ext_stream:
            self.k_fused_warp_f16(
                self._grid_full, (16, 16),
                (np.uint64(int(im0_ptr)), np.uint64(int(im1_ptr)),
                 self.buf['flow0_3'], self.buf['flow1_3'],
                 self.buf['mask_3'], self.buf['img_res'], self.buf['warps'],
                 np.int32(self.h_pad), np.int32(self.w_pad),
                 np.int32(self.h_ds), np.int32(self.w_ds)))
        self._ptrs['pred_full'] = int(out_ptr)
        self.combine.run_ptrs(self._ptrs, s_ptr)

    def infer_ptrs(self, im0_ptr: int, im1_ptr: int, out_ptr: int,
                   stream_ptr: int, ext_stream, t: float = 0.5) -> None:
        self.prepare_pair(im0_ptr, im1_ptr, stream_ptr, ext_stream)
        self.synthesize_at(t, im0_ptr, im1_ptr, out_ptr, stream_ptr, ext_stream)

    def close(self) -> None:
        self.buf.clear()
        self._ptrs.clear()
        self._pyr_f0.clear()
        self._pyr_f1.clear()
        self._pyr_p0.clear()
        self._pyr_p1.clear()
        self._trt_scratch = None
        self.raft_enc = None
        self.raft_upd = None
        self.head_post = None
        self.core_a = None
        self.core_b = None
        self.combine = None
