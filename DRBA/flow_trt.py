"""用 TensorRT 跑 RIFE 4.26-heavy 的 flow-only 引擎（替掉 DIS）。

引擎由 `export_flow.py` + trtexec 生成，输入两帧 RGB（fp32 CHW，0~1），
输出 1×4×H×W：`[:2]` 是从中间时刻指向 frame_a 的采样位移，`[2:]` 指向 frame_b。
两者锚在同一点，所以模长的比值（DRM）是有意义的。

用法（单独验证）：
    python DRBA/flow_trt.py --engine cache/zero_copy/drba_flow.engine \
        --input IN.mp4 --start 240 --size 1920x1088
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ASSETS = Path(os.environ.get('TENSORRIFE_ASSETS') or r'D:\VSCODE\TensorRT')

CUDA13 = ASSETS / 'runtime' / 'cuda13'
TRT_DLLS = ASSETS / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'vsmlrt-cuda'
os.environ.setdefault('CUDA_PATH', str(CUDA13))
os.environ['PATH'] = os.pathsep.join(
    [str(CUDA13 / 'bin'), str(TRT_DLLS), os.environ.get('PATH', '')])
for _d in (CUDA13 / 'bin', TRT_DLLS):
    if hasattr(os, 'add_dll_directory') and _d.is_dir():
        os.add_dll_directory(str(_d))

from cuda.bindings import runtime as rt  # noqa: E402
import tensorrt_bindings as trt  # noqa: E402


def _check(result, name):
    if isinstance(result, tuple):
        error = result[0]
        if int(error) != 0:
            raise RuntimeError(f'{name} failed: {error}')
        return result[1] if len(result) > 1 else None
    if int(result) != 0:
        raise RuntimeError(f'{name} failed: {result}')
    return None


class TrtFlow:
    """两帧 RGB → 4 通道光流。"""

    def __init__(self, engine_path: str | Path):
        path = Path(engine_path)
        if not path.is_file():
            raise RuntimeError(f'找不到光流引擎：{path}')
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'反序列化失败：{path}')
        self.context = self.engine.create_execution_context()
        self.stream = _check(rt.cudaStreamCreate(), 'cudaStreamCreate')
        self._cache: dict[tuple[int, int], tuple] = {}

    # ------------------------------------------------------------------
    def _buffers(self, height: int, width: int):
        key = (height, width)
        if key in self._cache:
            return self._cache[key]
        self.context.set_input_shape('frame_a', (1, 3, height, width))
        self.context.set_input_shape('frame_b', (1, 3, height, width))
        out_shape = tuple(self.context.get_tensor_shape('flow'))
        if out_shape[0] < 0:
            raise RuntimeError(f'光流输出形状未解析：{out_shape}')
        a_dev = _check(rt.cudaMalloc(3 * height * width * 4), 'cudaMalloc a')
        b_dev = _check(rt.cudaMalloc(3 * height * width * 4), 'cudaMalloc b')
        out_dev = _check(rt.cudaMalloc(int(np.prod(out_shape)) * 4), 'cudaMalloc out')
        self.context.set_tensor_address('frame_a', int(a_dev))
        self.context.set_tensor_address('frame_b', int(b_dev))
        self.context.set_tensor_address('flow', int(out_dev))
        entry = (a_dev, b_dev, out_dev, out_shape)
        self._cache[key] = entry
        return entry

    def run(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """a/b: (H, W, 3) uint8 RGB → (4, H, W) float32 光流。"""
        height, width = a.shape[:2]
        a_dev, b_dev, out_dev, out_shape = self._buffers(height, width)
        plan_a = np.ascontiguousarray(
            a.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        plan_b = np.ascontiguousarray(
            b.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        nbytes = plan_a.nbytes
        _check(rt.cudaMemcpyAsync(a_dev, plan_a.ctypes.data, nbytes,
                                  rt.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream),
               'upload frame_a')
        _check(rt.cudaMemcpyAsync(b_dev, plan_b.ctypes.data, nbytes,
                                  rt.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream),
               'upload frame_b')
        if not self.context.execute_async_v3(stream_handle=int(self.stream)):
            raise RuntimeError('光流引擎执行失败')
        out = np.empty(out_shape, np.float32)
        _check(rt.cudaMemcpyAsync(out.ctypes.data, out_dev, out.nbytes,
                                  rt.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream),
               'download flow')
        _check(rt.cudaStreamSynchronize(self.stream), 'stream sync')
        return out[0]

    def close(self) -> None:
        for a_dev, b_dev, out_dev, _ in self._cache.values():
            for ptr in (a_dev, b_dev, out_dev):
                rt.cudaFree(ptr)
        self._cache.clear()
        rt.cudaStreamDestroy(self.stream)


# ---------------------------------------------------------------- 自检
def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', default=str(PROJECT / 'cache' / 'zero_copy' / 'drba_flow.engine'))
    parser.add_argument('--input', required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--size', default='1920x1088', help='必须 16 的倍数')
    args = parser.parse_args()

    sys.path.insert(0, str(HERE))
    from drba import read_rgb_padded
    import shutil

    width, height = (int(v) for v in args.size.lower().split('x'))
    frames, _, _ = read_rgb_padded(Path(args.input), args.start, 3,
                                   width, height, shutil.which('ffmpeg'))
    flow = TrtFlow(args.engine)
    t0 = __import__('time').perf_counter()
    out = flow.run(frames[0], frames[1])
    elapsed = __import__('time').perf_counter() - t0
    mag_a = np.sqrt(out[0] ** 2 + out[1] ** 2)
    mag_b = np.sqrt(out[2] ** 2 + out[3] ** 2)
    print(f'  flow shape={out.shape}  单次 {elapsed * 1000:.1f} ms')
    print(f'  |flow→a| 均值 {mag_a.mean():.2f} p95 {np.percentile(mag_a, 95):.1f}  '
          f'|flow→b| 均值 {mag_b.mean():.2f} p95 {np.percentile(mag_b, 95):.1f}')
    drm = mag_a / (mag_a + mag_b + 1e-4)
    print(f'  DRM 均值 {drm.mean():.3f}  <0.3 占 {np.mean(drm < 0.3) * 100:.1f}%  '
          f'>0.7 占 {np.mean(drm > 0.7) * 100:.1f}%')
    flow.close()
    return 0


if __name__ == '__main__':
    sys.exit(_main())
