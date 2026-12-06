"""把 RIFE 的 ONNX 转成 torch 模块并测推理耗时（fp32 / fp16）。

这是"不走 TensorRT、直接用基础模型"的对照实验：ONNX 由 onnx2torch 转成
普通 `torch.fx.GraphModule`，forward 全由 torch 算子组成。

输入布局与管线一致（`1×11×H×W`）：
    ch0-2 上一帧 RGB · ch3-5 当前帧 RGB · ch6 timestep · ch7-10 坐标网格

用法（必须用装了 torch/onnx2torch 的解释器）：
    python bench/torch_rife_bench.py --model 4.17_lite --height 1088 --width 1920

注意：`torch.save` 出来的 module 仍依赖 onnx2torch 才能反序列化；
要脱离它就 `torch.jit.trace` 成 TorchScript（本脚本 `--export` 可选）。
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ASSETS = Path(r'D:\VSCODE\TensorRT\runtime\vapoursynth\vs-plugins\models\rife')
ONNX = {
    '4.17_lite': ASSETS / 'rife_v4.17_lite.onnx',
    '4.22_lite': ASSETS / 'rife_v4.22_lite.onnx',
    '4.26_heavy': ASSETS / 'rife_v4.26_heavy.onnx',
}


def make_input(height: int, width: int, dtype):
    """按管线布局造输入：两帧 RGB + timestep + 归一化坐标网格。"""
    prev = torch.rand(1, 3, height, width, device='cuda', dtype=dtype)
    cur = torch.rand(1, 3, height, width, device='cuda', dtype=dtype)
    timestep = torch.full((1, 1, height, width), 0.5, device='cuda', dtype=dtype)
    # ch7/ch8 = 归一化坐标，ch9/ch10 = 坐标步长（与 engine/zero_copy_kernels.cu 一致）
    ys = torch.linspace(-1, 1, height, device='cuda', dtype=dtype).view(1, 1, height, 1)
    xs = torch.linspace(-1, 1, width, device='cuda', dtype=dtype).view(1, 1, 1, width)
    grid_y = ys.expand(1, 1, height, width)
    grid_x = xs.expand(1, 1, height, width)
    step_x = torch.full((1, 1, height, width), 2.0 / width, device='cuda', dtype=dtype)
    step_y = torch.full((1, 1, height, width), 2.0 / height, device='cuda', dtype=dtype)
    return torch.cat([prev, cur, timestep, grid_x, grid_y, step_x, step_y], dim=1)


def convert(path: Path):
    import onnx
    import onnx2torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import onnx_ext                            # noqa: F401  注册缺失的 GridSample

    model = onnx.load(str(path))
    module = onnx2torch.convert(model)
    return module.eval()


def bench(module, height: int, width: int, dtype, runs: int = 5,
          autocast: bool = False) -> tuple[float, float]:
    module = (module.float() if autocast else module.to(dtype)).cuda()
    x = make_input(height, width, torch.float16 if autocast else dtype)
    torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(2):
            if autocast:
                with torch.autocast('cuda', dtype=torch.float16):
                    module(x)
            else:
                module(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(runs):
            started = time.perf_counter()
            if autocast:
                with torch.autocast('cuda', dtype=torch.float16):
                    module(x)
            else:
                module(x)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples), torch.cuda.max_memory_allocated() / 1e6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='4.17_lite', choices=tuple(ONNX))
    ap.add_argument('--height', type=int, default=1088)
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--export', type=Path, help='导出 TorchScript（脱离 onnx2torch）')
    ap.add_argument('--check', action='store_true', help='语义自检：timestep=0/1 是否贴住首尾帧')
    args = ap.parse_args()

    path = ONNX[args.model]
    if not path.is_file():
        print(f'  缺模型: {path}')
        return 1
    print(f'  torch {torch.__version__} · {torch.cuda.get_device_name(0)}')
    print(f'  模型: {args.model} · ONNX {path.stat().st_size / 1e6:.1f} MB · '
          f'输入 {args.width}×{args.height}')

    started = time.perf_counter()
    module = convert(path)
    print(f'  转换耗时: {time.perf_counter() - started:.2f}s · '
          f'节点数 {sum(1 for _ in module.graph.nodes)}')

    for label, kwargs in (('fp32', dict(dtype=torch.float32)),
                          ('fp16', dict(dtype=torch.float16)),
                          ('fp16(autocast)', dict(dtype=torch.float32, autocast=True))):
        try:
            ms, peak = bench(module, args.height, args.width, runs=args.runs, **kwargs)
            print(f'  {label:15s} {ms:8.2f} ms/帧   峰值显存 {peak:6.0f} MB')
        except Exception as exc:                      # noqa: BLE001
            print(f'  {label:15s} 失败：{type(exc).__name__}: {str(exc)[:120]}')

    if args.check:
        # 语义自检：timestep=0 应贴住前一帧，=1 应贴住后一帧。
        # 不依赖任何参考实现，能把"转换接错线"暴露出来。
        module_f = module.float().cuda()
        h, w = args.height, args.width
        prev = torch.rand(1, 3, h, w, device='cuda')
        cur = torch.rand(1, 3, h, w, device='cuda')
        with torch.no_grad():
            for t_val in (0.0, 0.5, 1.0):
                x = make_input(h, w, torch.float32)
                x[:, 0:3] = prev
                x[:, 3:6] = cur
                x[:, 6:7] = t_val
                out = module_f(x)
                print(f'  timestep={t_val:.1f}: |out-prev|={float((out - prev).abs().mean()):.4f}  '
                      f'|out-cur|={float((out - cur).abs().mean()):.4f}')

    if args.export:
        example = make_input(args.height, args.width, torch.float32)
        traced = torch.jit.trace(module.float(), example)
        traced.save(str(args.export))
        print(f'  已导出 TorchScript: {args.export} '
              f'({args.export.stat().st_size / 1e6:.1f} MB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
