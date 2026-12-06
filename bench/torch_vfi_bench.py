"""在 torch 里测 VFI 模型的单帧推理开销（fp32 / fp16），作为"不走 TensorRT"的对照。

注意：这测的是 **IFRNet**（本机有它的 torch 权重），不是 RIFE 4.17_lite——
RIFE 这边只有 ONNX、没有 .pth，而 torch 不能导入 ONNX（见 README 的说明）。
所以这个脚本回答的是：**同一个任务、同一分辨率下，torch 直跑大概是什么量级**。

用法：
    python bench/torch_vfi_bench.py [--height 1088] [--width 1920]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(r'D:\VSCODE\TensorRT\downloads\IFRNet\IFRNet-main')
CKPT = Path(r'D:\VSCODE\TensorRT\downloads\IFRNet\ckpt\IFRNet_Vimeo90K.pth')
sys.path.insert(0, str(REPO))


def load_model():
    from models.IFRNet import Model       # noqa: WPS433 (repo 在 sys.path 里)
    core = Model().eval()
    state = torch.load(str(CKPT), map_location='cpu', weights_only=False)
    core.load_state_dict(state)
    return core.cuda()


def bench(core, height: int, width: int, dtype, runs: int = 5) -> float:
    """测的是 IFRNet 的推理入口 `core.inference(img0, img1, embt)`。

    `Model.forward` 需要额外的 imgt（中间帧），推理路径不该走它——
    `bench/export_ifrnet.py` 导出 ONNX 时用的也是 `inference()`。
    """
    device = 'cuda'
    img0 = torch.rand(1, 3, height, width, device=device, dtype=dtype)
    img1 = torch.rand(1, 3, height, width, device=device, dtype=dtype)
    embt = torch.full((1, 1, 1, 1), 0.5, device=device, dtype=dtype)
    core = core.to(dtype)
    torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(2):                       # 预热
            core.inference(img0, img1, embt)
        torch.cuda.synchronize()
        samples = []
        for _ in range(runs):
            started = time.perf_counter()
            core.inference(img0, img1, embt)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--height', type=int, default=1088)
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--runs', type=int, default=5)
    args = ap.parse_args()

    print(f'  torch {torch.__version__} · CUDA {torch.version.cuda} · '
          f'{torch.cuda.get_device_name(0)}')
    print(f'  模型: IFRNet_Vimeo90K @ {args.width}×{args.height}')
    core = load_model()
    for label, dtype in (('fp32', torch.float32), ('fp16', torch.float16)):
        torch.cuda.reset_peak_memory_stats()
        ms = bench(core, args.height, args.width, dtype, args.runs)
        peak = torch.cuda.max_memory_allocated() / 1e6
        print(f'  {label}: {ms:7.2f} ms/帧  峰值显存 {peak:6.0f} MB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
