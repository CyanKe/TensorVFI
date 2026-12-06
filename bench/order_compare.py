"""插帧顺序对比：高分辨率插帧再缩小 vs 先缩小再插帧。

都在**浮点域**里比，不经过任何编码器，避免"多一代压缩"污染结论。

真值来自真实的 60fps 素材：拿偶数帧插出中间帧，与真实的奇数帧比。

用法：
    python bench/order_compare.py --src 片源.mp4 --wide-h 1440 --narrow-h 1080 --frames 24
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

ONNX = (Path(r'D:\VSCODE\TensorRT\runtime\vapoursynth\vs-plugins\models\rife')
        / 'rife_v4.22_lite.onnx')


def load(path: Path):
    import onnx
    import onnx2torch
    import onnx_ext                       # noqa: F401

    return onnx2torch.convert(onnx.load(str(path))).eval().cuda()


def extract(src: Path, count: int, height: int, width: int, parity: int,
            scale_to: tuple[int, int] | None = None) -> np.ndarray:
    """抽出连续 count 帧里奇/偶 parity 的帧，返回 (N,3,H,W) float32 in [0,1]。

    ``scale_to`` 是 (宽, 高)——ffmpeg 的 scale 第一个参数是**宽**，
    写成 ``scale=1080:-2`` 会得到 1080 宽而不是 1080 高（踩过）。
    """
    vf = f"select='eq(mod(n\\,2)\\,{parity})',trim=end_frame={count}"
    if scale_to:
        vf += f",scale={scale_to[0]}:{scale_to[1]}:flags=lanczos"
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(src), '-vf', vf,
                          '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True).stdout
    frame_bytes = 3 * height * width
    usable = (len(raw) // frame_bytes) * frame_bytes
    data = np.frombuffer(raw[:usable], dtype=np.uint8)
    return (data.reshape(-1, height, width, 3).transpose(0, 3, 1, 2)
            .astype(np.float32) / 255.0)


def pack(prev: np.ndarray, cur: np.ndarray) -> torch.Tensor:
    _, h, w = prev.shape
    ys = torch.linspace(-1, 1, h).view(1, 1, h, 1).expand(1, 1, h, w)
    xs = torch.linspace(-1, 1, w).view(1, 1, 1, w).expand(1, 1, h, w)
    ts = torch.full((1, 1, h, w), 0.5)
    sx = torch.full((1, 1, h, w), 2.0 / w)
    sy = torch.full((1, 1, h, w), 2.0 / h)
    stack = np.concatenate([prev, cur], axis=0)
    rgb = torch.from_numpy(stack).unsqueeze(0)          # 1,6,H,W
    return torch.cat([rgb, ts, xs, ys, sx, sy], dim=1).cuda()


def down(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(t, size=(h, w), mode='area')


def pad32(t: torch.Tensor):
    """RIFE 的跳跃连接要求边长是 32 的倍数；1080 不满足，像引擎那样先补再裁。"""
    h, w = t.shape[-2:]
    ph = (h + 31) // 32 * 32
    pw = (w + 31) // 32 * 32
    if (ph, pw) == (h, w):
        return t, h, w
    return F.pad(t, (0, pw - w, 0, ph - h), mode='replicate'), h, w


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(F.mse_loss(a, b).item())
    return 99.0 if mse <= 1e-12 else 10 * np.log10(1.0 / mse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--wide-h', type=int, default=1440)
    ap.add_argument('--narrow-h', type=int, default=1080)
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--onnx', type=Path, default=ONNX)
    args = ap.parse_args()

    src = Path(args.src)
    wh, nh = args.wide_h, args.narrow_h
    ww, nw = wh * 16 // 9, nh * 16 // 9
    module = load(args.onnx)
    print(f'  源 {src.name} · 宽路 {ww}x{wh} · 窄路 {nw}x{nh} · {args.frames} 对')

    # 源分辨率可能和"宽路"不同（例如 4K 源测 1440p 宽路），必须显式缩放到宽路尺寸
    even_w = extract(src, args.frames * 2, wh, ww, 0, scale_to=(ww, wh))
    odd_w = extract(src, args.frames * 2, wh, ww, 1, scale_to=(ww, wh))
    truth = extract(src, args.frames * 2, nh, nw, 1, scale_to=(nw, nh))

    n = min(len(even_w) - 1, len(odd_w), len(truth), args.frames)
    rows = {'A 宽路插帧→缩窄': [], 'B 先缩窄→窄路插帧': []}
    for i in range(n):
        pair_w = pack(even_w[i], even_w[i + 1])
        pair_n = pack(down(torch.from_numpy(even_w[i]).unsqueeze(0).cuda(), nh, nw)[0].cpu().numpy(),
                      down(torch.from_numpy(even_w[i + 1]).unsqueeze(0).cuda(), nh, nw)[0].cpu().numpy())
        ref = torch.from_numpy(truth[i]).unsqueeze(0).cuda()
        wide_pad, wh0, ww0 = pad32(pair_w)      # 4K 的 2160 也不整除 32
        narrow_pad, nh0, nw0 = pad32(pair_n)
        with torch.no_grad():
            wide = module(wide_pad)[..., :wh0, :ww0].clamp(0, 1)
            narrow = module(narrow_pad)[..., :nh0, :nw0].clamp(0, 1)
        rows['A 宽路插帧→缩窄'].append(psnr(down(wide, nh, nw), ref))
        rows['B 先缩窄→窄路插帧'].append(psnr(narrow, ref))

    print(f"\n  {'方案':20s} {'PSNR 均值':>10s} {'中位':>8s} {'最差':>8s}")
    for label, values in rows.items():
        arr = np.array(values)
        print(f'  {label:20s} {arr.mean():10.2f} {np.median(arr):8.2f} {arr.min():8.2f}')
    diff = np.array(rows['B 先缩窄→窄路插帧']) - np.array(rows['A 宽路插帧→缩窄'])
    print(f'  B - A（正数=先缩窄更好）: 均值 {diff.mean():+.2f} dB，'
          f'{int((diff > 0).sum())}/{len(diff)} 帧更优')
    return 0


if __name__ == '__main__':
    sys.exit(main())
