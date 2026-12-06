"""零 PyTorch 依赖的 GIMM-VFI-R-P 模块化纯 TensorRT FP16 推理管线。

设计铁律（对齐 bench/flow_bench/HANDOFF.md）：
1. 零 PyTorch 运行时依赖：仅依赖 tensorrt_bindings + cupy + cuda.bindings.runtime + 预编译 kernels.cubin；
2. 零 NVRTC 编译：严禁调用 cp.full / cp.linspace / .fill()，只用 cp.asarray(np....)、cudaMemsetAsync 与 cudaMemcpyAsync；
3. 与 RIFE 零拷贝共享显存：直接读取 engine/interp.py 的 input_tensor (ch0-2 / ch3-5) 并写入 output_tensor，
   天然复用 NVDEC / 8-bit NV12 / 10-bit P010 / 色彩矩阵 / NVENC / 音频封装；
4. 同一帧对插多帧（h > 1）复用 Head（RAFT + 编码器），仅按 t 重复执行 softsplat + Core + Combine。
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from tensorrife.adapters import gimm as gimm_adapter

_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

# 放宽后的动态 Combine 形状范围：原生覆盖 480p/720p/1080p/2K/4K 及 1088x1920 / 2016x2688 等竖屏素材
COMBINE_DYN_ARGS = [
    '--minShapes=im0_full:1x3x256x256,im1_full:1x3x256x256,'
    'flow0_3:1x6x272x480,flow1_3:1x6x272x480,'
    'mask_3:1x3x272x480,img_res:1x9x272x480,'
    'lx_full:1x1x1x256,ly_full:1x1x256x1,norm_scale:1x2x1x1',
    '--optShapes=im0_full:1x3x2176x3840,im1_full:1x3x2176x3840,'
    'flow0_3:1x6x544x960,flow1_3:1x6x544x960,'
    'mask_3:1x3x544x960,img_res:1x9x544x960,'
    'lx_full:1x1x1x3840,ly_full:1x1x2176x1,norm_scale:1x2x1x1',
    '--maxShapes=im0_full:1x3x4096x4096,im1_full:1x3x4096x4096,'
    'flow0_3:1x6x576x1024,flow1_3:1x6x576x1024,'
    'mask_3:1x3x576x1024,img_res:1x9x576x1024,'
    'lx_full:1x1x1x4096,ly_full:1x1x4096x1,norm_scale:1x2x1x1',
]


def _log_tail(path: Path, count: int = 12) -> str:
    try:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return ''
    interesting = [ln for ln in lines
                   if '[E]' in ln or 'Cannot write' in ln or 'Failed to lock' in ln]
    return '\n'.join((interesting or lines)[-count:])


def _build_gimm_engine(
    onnx: Path,
    engine_name: str,
    engine_dir: Path,
    staging_dir: Path | None,
    prefer_staging: bool,
    trtexec: Path,
    extra_args: list[str] | None = None,
) -> Path:
    final_path = engine_dir / engine_name
    if final_path.is_file() and final_path.stat().st_size > 1024:
        return final_path
    engine_dir.mkdir(parents=True, exist_ok=True)
    timing_cache = engine_dir / '_timing.cache'

    order = [engine_dir]
    if staging_dir and staging_dir != engine_dir:
        order = ([staging_dir, engine_dir] if prefer_staging
                 else [engine_dir, staging_dir])

    for target in order:
        if target != engine_dir:
            staged = target / engine_name
            if staged.is_file() and staged.stat().st_size > 1024:
                print(f'[GIMM] Reusing engine from staging dir: {staged}', flush=True)
                shutil.copy2(staged, final_path)
                return final_path
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f'[GIMM] Skipping {target}: {exc}', flush=True)
            continue

        built = target / engine_name
        cmd = [
            str(trtexec),
            f'--onnx={onnx}',
            f'--saveEngine={built}',
            f'--timingCacheFile={timing_cache}',
            '--fp16',
            '--memPoolSize=workspace:4096',
            '--skipInference',
            '--noTF32',
            '--builderOptimizationLevel=3',
        ]
        if extra_args:
            cmd.extend(extra_args)

        log_path = engine_dir / (engine_name + '.build.log')
        print(f'[GIMM] Building TensorRT engine: {built}', flush=True)
        started = time.perf_counter()
        with log_path.open('w', encoding='utf-8') as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=_NO_WINDOW)
        wall = time.perf_counter() - started
        ok = proc.returncode == 0 and built.is_file() and built.stat().st_size > 1024
        if ok:
            if built != final_path:
                shutil.copy2(built, final_path)
                print(f'[GIMM] Engine built in staging dir and copied back: {final_path}',
                      flush=True)
                try:
                    built.unlink()
                except OSError:
                    pass
            try:
                stats = engine_dir / (engine_name + '.build.time')
                stats.write_text(json.dumps({
                    'model': engine_name.replace('.engine', ''),
                    'width': 0,
                    'height': 0,
                    'dynamic': 'dyn' in engine_name,
                    'wall_seconds': round(wall, 2),
                }, ensure_ascii=False), encoding='utf-8')
            except OSError:
                pass
            return final_path

        tail = _log_tail(log_path)
        if target == order[-1] or 'Cannot write' not in tail:
            raise RuntimeError(
                f'GIMM TensorRT 引擎构建失败（{engine_name}，目标 {target}）\n'
                f'日志: {log_path}\n{tail}')
        print('[GIMM] 换到备用目录重试 …', flush=True)
    raise RuntimeError(f'GIMM engine build failed for {engine_name}')


def ensure_gimm_engines(
    profile: str,
    *,
    engine_dir: Path,
    staging_dir: Path | None,
    prefer_staging: bool,
    trtexec: Path,
    search_dirs: list[Path] | None = None,
) -> dict[str, Path]:
    """确保 head / core / combine 三份 TensorRT 引擎全部落在 engine_dir 中。"""
    prof = gimm_adapter.normalize_profile(profile)
    eng_paths = gimm_adapter.engine_paths(prof, engine_dir)
    ox_names = gimm_adapter.onnx_names(prof)
    dirs = search_dirs if search_dirs is not None else gimm_adapter.default_onnx_dirs()
    engine_dir.mkdir(parents=True, exist_ok=True)

    resolved: dict[str, Path] = {}
    for role in ('head', 'core', 'combine'):
        dst = eng_paths[role]
        if dst.is_file() and dst.stat().st_size > 1024:
            resolved[role] = dst
            continue
        # 若本地预研资产中已有完全同名的已验证引擎，直接复用进缓存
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
        extra: list[str] | None = None
        if role == 'combine':
            extra = [
                '--tacticSources=+EDGE_MASK_CONVOLUTIONS,+JIT_CONVOLUTIONS',
            ] + list(COMBINE_DYN_ARGS)
        resolved[role] = _build_gimm_engine(
            onnx, dst.name, engine_dir, staging_dir, prefer_staging, trtexec, extra_args=extra)
    return resolved


class _TrtRunner:
    """零分配 TensorRT 执行封装（支持动态与静态引擎）。"""

    def __init__(self, engine_path: Path, runtime, trt_mod,
                 input_shapes: dict[str, tuple[int, ...]] | None = None):
        self.path = engine_path
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Failed to deserialize GIMM TRT engine: {engine_path}')
        self.context = self.engine.create_execution_context()
        self.io_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.io_names
                       if self.engine.get_tensor_mode(n) == trt_mod.TensorIOMode.INPUT]
        self.outputs = [n for n in self.io_names
                        if self.engine.get_tensor_mode(n) == trt_mod.TensorIOMode.OUTPUT]
        if input_shapes:
            for k, shp in input_shapes.items():
                if not self.context.set_input_shape(k, shp):
                    raise RuntimeError(
                        f'GIMM TRT set_input_shape failed on {engine_path.name}: {k}={shp}')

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
    """纯 TensorRT + CUDA GIMM-VFI-R-P 零拷贝管线。

    直接消费外部 NCHW float32 RGB `[1, 3, h_pad, w_pad]` 显存指针并写回同形状输出指针，
    无需任何主机往返或额外 RGB 拷贝。
    """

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
    ):
        self._cp = cp_mod
        self._rt = rt_mod
        self._check = check_fn
        self.h_pad = int(h_pad)
        self.w_pad = int(w_pad)
        self.profile = gimm_adapter.normalize_profile(profile)
        self.w_ds, self.h_ds = gimm_adapter.profile_dims(self.profile)
        self._hw_ds = self.h_ds * self.w_ds
        self._grid_ds = ((self._hw_ds + 255) // 256,)
        self._block = (256,)

        self.head = _TrtRunner(engine_paths['head'], runtime, trt_mod)
        self.core = _TrtRunner(engine_paths['core'], runtime, trt_mod)
        comb_shapes = {
            'im0_full': (1, 3, self.h_pad, self.w_pad),
            'im1_full': (1, 3, self.h_pad, self.w_pad),
            'flow0_3': (1, 6, self.h_ds, self.w_ds),
            'flow1_3': (1, 6, self.h_ds, self.w_ds),
            'mask_3': (1, 3, self.h_ds, self.w_ds),
            'img_res': (1, 9, self.h_ds, self.w_ds),
            'lx_full': (1, 1, 1, self.w_pad),
            'ly_full': (1, 1, self.h_pad, 1),
            'norm_scale': (1, 2, 1, 1),
        }
        self.combine = _TrtRunner(
            engine_paths['combine'], runtime, trt_mod, input_shapes=comb_shapes)

        self.k_splat_acc = kernel_module.get_function('softsplat_linear_accum_f32')
        self.k_splat_norm = kernel_module.get_function('softsplat_zeroeps_norm_f32')
        self.k_resize = kernel_module.get_function('bilinear_resize_rgb_f32')

        # 全部持久显存缓冲一次性预分配（严格遵守零 NVRTC 铁律：用 cp.asarray(np....)）
        self.buf: dict[str, object] = {
            'im0_ds': cp_mod.empty((1, 3, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'im1_ds': cp_mod.empty((1, 3, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'tp0': cp_mod.empty((1, 16, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'tp1': cp_mod.empty((1, 16, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'splat_accum0': cp_mod.empty((17, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            'splat_accum1': cp_mod.empty((17, self.h_ds, self.w_ds), dtype=cp_mod.float32),
            't_val': cp_mod.asarray(np.full((1, 1, 1, 1), 0.5, dtype=np.float32)),
            'lx_full': cp_mod.asarray(
                np.linspace(-1.0, 1.0, self.w_pad, dtype=np.float32).reshape(1, 1, 1, self.w_pad)),
            'ly_full': cp_mod.asarray(
                np.linspace(-1.0, 1.0, self.h_pad, dtype=np.float32).reshape(1, 1, self.h_pad, 1)),
            'norm_scale': cp_mod.asarray(
                np.array(
                    [
                        (self.w_pad / float(self.w_ds)) * (2.0 / float(max(1, self.w_pad - 1))),
                        (self.h_pad / float(self.h_ds)) * (2.0 / float(max(1, self.h_pad - 1))),
                    ],
                    dtype=np.float32,
                ).reshape(1, 2, 1, 1)),
        }
        for name, shp in self.head.output_shapes().items():
            self.buf[name] = cp_mod.empty(shp, dtype=cp_mod.float32)
        for name, shp in self.core.output_shapes().items():
            self.buf[name] = cp_mod.empty(shp, dtype=cp_mod.float32)

        self._ptrs: dict[str, int] = {
            name: int(arr.data.ptr) for name, arr in self.buf.items()
        }
        self._t_host = np.array([0.5], dtype=np.float32)
        self._last_t: float | None = 0.5

    def prepare_pair(self, im0_ptr: int, im1_ptr: int,
                     stream_ptr: int, ext_stream) -> None:
        """为当前帧对 (im0, im1) 计算 1 次下采样与 Head（RAFT + 编码 + splat 权重）。"""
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
        self.head.run_ptrs(self._ptrs, stream_ptr)

    def synthesize_at(self, t: float, im0_ptr: int, im1_ptr: int, out_ptr: int,
                      stream_ptr: int, ext_stream) -> None:
        """基于已准备好的 Head 特征，在任意时刻 t ∈ (0, 1) 合成全分辨率中间帧。"""
        t_f = float(t)
        s_ptr = int(stream_ptr)

        # 1) CUDA softsplat (<0.5 ms，纯 cudaMemsetAsync，零 NVRTC)
        self._check(
            self._rt.cudaMemsetAsync(
                self._ptrs['splat_accum0'], 0, self.buf['splat_accum0'].nbytes, s_ptr),
            'gimm memset splat0')
        self._check(
            self._rt.cudaMemsetAsync(
                self._ptrs['splat_accum1'], 0, self.buf['splat_accum1'].nbytes, s_ptr),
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

        # 2) 异步更新时刻标量 t_val（修复原型在非 0.5 后切回 0.5 时漏更新的粘滞 bug）
        if self._last_t is None or abs(t_f - self._last_t) > 1e-6:
            self._t_host[0] = t_f
            self._check(
                self._rt.cudaMemcpyAsync(
                    self._ptrs['t_val'],
                    int(self._t_host.ctypes.data),
                    4,
                    self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    s_ptr),
                'gimm upload t_val')
            self._last_t = t_f

        # 3) Core TRT FP16 (HypoNet + BidirCorr + AMT)
        self.core.run_ptrs(self._ptrs, s_ptr)

        # 4) Dynamic Combine TRT FP16 -> 直接写进主工程 output_tensor
        self._ptrs['im0_full'] = int(im0_ptr)
        self._ptrs['im1_full'] = int(im1_ptr)
        self._ptrs['pred_full'] = int(out_ptr)
        self.combine.run_ptrs(self._ptrs, s_ptr)

    def infer_ptrs(self, im0_ptr: int, im1_ptr: int, out_ptr: int,
                   stream_ptr: int, ext_stream, t: float = 0.5) -> None:
        self.prepare_pair(im0_ptr, im1_ptr, stream_ptr, ext_stream)
        self.synthesize_at(t, im0_ptr, im1_ptr, out_ptr, stream_ptr, ext_stream)

    def close(self) -> None:
        self.buf.clear()
        self._ptrs.clear()
        self.head = None
        self.core = None
        self.combine = None
