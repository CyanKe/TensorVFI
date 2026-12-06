"""精度对画质的影响：fp32（基准）/ fp16 / bf16 各自插一帧，再算 PSNR、SSIM、VMAF。

为什么不直接比引擎输出的视频：NVENC 即使 CQ 20 也只有 ~45 dB，
会把精度差异（通常 50+ dB）整个盖住。所以在**同一张图的 float 空间**里比，
这是纯精度差；VMAF 则用无损视频跑一遍作为补充。

用法（需要 torch + onnx2torch 的解释器）：
    python bench/precision_quality.py --frames 16 --vmaf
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

SRC = Path(r'D:\Chrome Download\HIDE\Video\FRIEREN PATREON VER test.mp4')
ONNX = (Path(r'D:\VSCODE\TensorRT\runtime\vapoursynth\vs-plugins\models\rife')
        / 'rife_v4.17_lite.onnx')


def load_module():
    import onnx
    import onnx2torch
    import onnx_ext                       # noqa: F401  注册 GridSample

    return onnx2torch.convert(onnx.load(str(ONNX))).eval()


def read_frames(count: int, start: int, height: int, width: int) -> np.ndarray:
    """取连续 frame，缩放到目标尺寸，返回 (N,3,H,W) float32 in [0,1]。"""
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error',
           '-i', str(SRC), '-vf', f'select=between(n\\,{start}\\,{start + count})',
           '-vsync', '0', '-frames:v', str(count + 1),
           '-vf', f'scale={width}:{height}:flags=bicubic',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8)
    frames = frames[: (len(frames) // (3 * height * width)) * 3 * height * width]
    return frames.reshape(-1, height, width, 3).transpose(0, 3, 1, 2).astype(np.float32) / 255.0


def pack(prev: np.ndarray, cur: np.ndarray, t: float) -> np.ndarray:
    """按管线布局打包 1×11 输入（ch9/ch10 = 坐标步长）。"""
    _, h, w = prev.shape
    timestep = np.full((1, h, w), t, np.float32)
    ys = np.broadcast_to(np.linspace(-1, 1, h, dtype=np.float32)[:, None], (h, w))
    xs = np.broadcast_to(np.linspace(-1, 1, w, dtype=np.float32)[None, :], (h, w))
    return np.concatenate([prev, cur, timestep,
                           xs[None], ys[None],
                           np.full((1, h, w), 2.0 / w, np.float32),
                           np.full((1, h, w), 2.0 / h, np.float32)], axis=0)[None]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 1e-12 else 10 * np.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """亮度通道 SSIM（高斯窗 11×11），只看 Y。"""
    from scipy.ndimage import gaussian_filter

    def luma(img):
        return 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]

    x, y = luma(a), luma(b)
    sigma, c1, c2 = 1.5, (0.01 ** 2), (0.03 ** 2)
    mu_x = gaussian_filter(x, sigma)
    mu_y = gaussian_filter(y, sigma)
    var_x = gaussian_filter(x * x, sigma) - mu_x ** 2
    var_y = gaussian_filter(y * y, sigma) - mu_y ** 2
    cov = gaussian_filter(x * y, sigma) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(np.mean(num / den))


def run_dtype(module, x: np.ndarray, dtype) -> np.ndarray:
    tensor = torch.from_numpy(x).cuda()
    with torch.no_grad():
        out = module.to(dtype).cuda()(tensor.to(dtype))
    return out.float().clamp(0, 1).cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--height', type=int, default=1088)
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--vmaf', action='store_true')
    args = ap.parse_args()

    module = load_module()
    frames = read_frames(args.frames, args.start, args.height, args.width)
    pairs = [(pack(frames[i], frames[i + 1], 0.5), f'pair{i}') for i in range(len(frames) - 1)]
    print(f'  对照帧对 {len(pairs)} 组 · {args.width}×{args.height} · t=0.5')

    results: dict[str, list[np.ndarray]] = {}
    for label, dtype in (('fp32', torch.float32), ('fp16', torch.float16),
                         ('bf16', torch.bfloat16)):
        outs = [run_dtype(module, x, dtype)[0] for x, _ in pairs]
        results[label] = outs
        print(f'  跑完 {label}')

    ref = results['fp32']
    print(f"\n  {'精度':6s} {'PSNR(dB)':>9s} {'SSIM':>8s}   （相对 fp32，逐帧平均）")
    for label in ('fp16', 'bf16'):
        ps = [psnr(r, o) for r, o in zip(ref, results[label])]
        ss = [ssim(r, o) for r, o in zip(ref, results[label])]
        print(f'  {label:6s} {np.mean(ps):9.2f} {np.mean(ss):8.5f}   '
              f'(最差帧 PSNR {np.min(ps):.2f})')

    if args.vmaf:
        import json

        work = Path('output') / '_vmaf'          # 相对路径：libvmaf 的 log_path 里有冒号会解析失败
        work.mkdir(parents=True, exist_ok=True)

        def write_video(label: str) -> str:
            name = f'{label}.mp4'
            raw = np.stack(results[label], 0)
            raw = (raw.transpose(0, 2, 3, 1) * 255).round().astype(np.uint8)
            subprocess.run(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                            '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                            '-s', f'{args.width}x{args.height}', '-r', '24', '-i', '-',
                            '-c:v', 'libx264', '-qp', '0', '-pix_fmt', 'yuv444p', name],
                           input=raw.tobytes(), check=True, cwd=work)
            return name

        base = write_video('fp32')
        for label in ('fp16', 'bf16'):
            dist = write_video(label)
            log = f'vmaf_{label}.json'
            r = subprocess.run(['ffmpeg', '-hide_banner', '-i', dist, '-i', base,
                                '-lavfi', f'libvmaf=log_fmt=json:log_path={log}',
                                '-f', 'null', '-'],
                               capture_output=True, text=True, cwd=work)
            path = work / log
            if path.is_file():
                data = json.loads(path.read_text(encoding='utf-8'))
                print(f'  {label:6s} VMAF(mean) = {data["pooled_metrics"]["vmaf"]["mean"]:.3f}')
            else:
                tail = (r.stderr or '').strip().splitlines()
                print(f'  {label:6s} VMAF 失败: {tail[-1][:110] if tail else "?"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
