"""多模型对照：画质 / 显存 / 性能。

方法（标准的"降帧率反推"协议）：

    1. 取真 60fps 源，抽掉奇数帧、但**保持时间戳**（偶数帧留在原来的时间位置）
       → 得到一个真 30fps 的输入，第 i 帧 = 源的 2i 帧
    2. 用各模型把它补回 60fps → 输出的奇数帧是"模型猜出来的中间帧"
    3. 拿这些猜测帧和**源里被抽掉的奇数帧**比 PSNR / SSIM —— 那才是标准答案
    4. 同时记录插值耗时与峰值显存

注意：只评插值帧，评测帧不参与（源帧是透传的，所有模型都是满分，没有区分度）。

用法：
    python bench/model_bench.py --input SRC.mp4 --models 4.22_lite,4.25,4.26_heavy
    # 可选：--frames 240 --target-fps 120 --cq 8 --keep
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VMAF_TMP = ROOT / 'output' / '_bench'


# ------------------------------------------------------------------ 工具
def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding='utf-8', errors='replace', **kw)


def ffmpeg_bin() -> str:
    from tensorrife import config
    path = config.find_tool('ffmpeg')
    if not path:
        raise SystemExit('找不到 ffmpeg')
    return path


def probe(path: Path) -> dict:
    from tensorrife import media
    info = media.probe(str(path))
    return {'width': info.width, 'height': info.height,
            'fps': info.fps, 'frames': info.frames}


def drop_half(src: Path, dst: Path, frames: int, fps: float) -> None:
    """抽掉奇数帧、保持时间戳 → 真 fps/2 的输入。"""
    half = fps / 2.0
    cmd = [ffmpeg_bin(), '-y', '-v', 'error', '-i', str(src),
           '-frames:v', str(frames),
           '-vf', f"select='not(mod(n\\,2))',setpts=N/({half})/TB",
           '-r', f'{half}', '-c:v', 'libx264', '-qp', '0', '-an', str(dst)]
    proc = _run(cmd)
    if proc.returncode != 0 or not dst.is_file():
        raise SystemExit(f'降帧失败：{proc.stderr[-800:]}')


def frame_psnr(src: Path, out: Path, w: int, h: int, count: int) -> dict:
    """源（原 60fps）的奇数帧 vs 输出的奇数帧。"""
    def grab(path: Path, parity: int, n: int):
        cmd = [ffmpeg_bin(), '-v', 'error', '-i', str(path), '-frames:v', str(n),
               '-vf', ("select='not(mod(n\\,2))'" if parity == 0
                       else "select='mod(n\\,2)'"),
               '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1']
        proc = subprocess.run(cmd, capture_output=True)
        buf = proc.stdout
        size = w * h
        return [buf[i * size:(i + 1) * size] for i in range(len(buf) // size)]

    import numpy as np
    ref = grab(src, 1, count)      # 源里被抽掉的奇数帧 = 标准答案
    got = grab(out, 1, count)      # 模型生成的奇数帧
    pairs = min(len(ref), len(got))
    if not pairs:
        return {'psnr': float('nan'), 'ssim': float('nan'), 'n': 0}
    psnrs, ssims = [], []
    for i in range(pairs):
        a = np.frombuffer(ref[i], np.uint8).astype(np.float32)
        b = np.frombuffer(got[i], np.uint8).astype(np.float32)
        mse = float(((a - b) ** 2).mean())
        psnrs.append(99.0 if mse <= 1e-9 else 10 * np.log10(255 * 255 / mse))
        # 简易 SSIM：用 8x8 块的均值/方差/协方差（够用来排序）
        ah = a[: (len(a) // 64) * 64].reshape(-1, 64)
        bh = b[: (len(b) // 64) * 64].reshape(-1, 64)
        ma, mb = ah.mean(1), bh.mean(1)
        va, vb = ah.var(1), bh.var(1)
        cov = ((ah - ma[:, None]) * (bh - mb[:, None])).mean(1)
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
        ssims.append(float(s.mean()))
    return {'psnr': float(np.mean(psnrs)), 'ssim': float(np.mean(ssims)),
            'n': pairs}


def vram_used() -> int:
    """当前显存占用（MB）。"""
    proc = _run(['nvidia-smi', '--query-gpu=memory.used',
                 '--format=csv,noheader,nounits'])
    try:
        return int(proc.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def start_vram_sampler(log: Path):
    """让 nvidia-smi 自己轮询、把 stdout 重定向到文件。

    注意别在 python 线程里反复 spawn 子进程（主线程也在跑子进程，会互相卡管道）；
    也别用 nvidia-smi 的 -f 参数（那次实测写出来是空的）。
    """
    log.unlink(missing_ok=True)
    handle = log.open('w', encoding='utf-8')
    proc = subprocess.Popen(
        ['nvidia-smi', '--query-gpu=memory.used',
         '--format=csv,noheader,nounits', '-lms', '80'],
        stdout=handle, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return proc, handle


def stop_vram_sampler(proc, handle, log: Path) -> int:
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:  # noqa: BLE001
        pass
    try:
        handle.flush()
        handle.close()
    except OSError:
        pass
    try:
        vals = [int(x) for x in log.read_text(errors="ignore").split()]
        return max(vals) if vals else 0
    except (OSError, ValueError):
        return 0


# ------------------------------------------------------------------ 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--models', default='4.17_lite,4.22_lite,4.26_heavy')
    ap.add_argument('--frames', type=int, default=240, help='源帧数（偶数）')
    ap.add_argument('--target-fps', type=float, default=0.0,
                    help='默认 = 源帧率（配合降帧率输入就是补回原帧率）')
    ap.add_argument('--cq', type=int, default=8, help='编码质量，越高越接近无损')
    ap.add_argument('--dinov2', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--reuse-half', action='store_true',
                    help='复用上次生成的降帧文件')
    args = ap.parse_args()

    src = Path(args.input).resolve()
    info = probe(src)
    fps = info['fps']
    target = args.target_fps or fps
    VMAF_TMP.mkdir(parents=True, exist_ok=True)
    half = VMAF_TMP / f'{src.stem}_half.mp4'

    n = args.frames if args.frames % 2 == 0 else args.frames - 1
    print(f'源 {src.name}  {info["width"]}×{info["height"]} {fps:g}fps  取 {n} 帧')
    print(f'降帧率输入：{fps/2:g}fps（抽掉奇数帧，保持时间戳）→ 补回 {target:g}fps')
    if half.is_file() and args.reuse_half:
        print(f'复用已有降帧文件：{half.name}')
    else:
        drop_half(src, half, n, fps)

    python = sys.executable
    rows = []
    for model in [m.strip() for m in args.models.split(',') if m.strip()]:
        out = VMAF_TMP / f'{src.stem}_{model}.mp4'
        out.unlink(missing_ok=True)
        base_vram = vram_used()
        vram_log = VMAF_TMP / f'_vram_{model}.txt'
        sampler, vram_handle = start_vram_sampler(vram_log)
        t0 = time.perf_counter()
        proc = _run([python, str(ROOT / 'engine' / 'interp.py'),
                     '--input', str(half), '--output', str(out),
                     '--model', model, '--match-source', '--scene-detect',
                     '--target-fps', f'{target:g}', '--cq', str(args.cq),
                     '--max-frames', str(n // 2)])
        elapsed = time.perf_counter() - t0
        peak_v = stop_vram_sampler(sampler, vram_handle, vram_log)
        if proc.returncode != 0 or not out.is_file():
            print(f'  {model}: 失败\n{proc.stdout[-600:]}{proc.stderr[-600:]}')
            continue
        pipe = next((l for l in proc.stdout.splitlines() if 'GPU pipeline' in l), '')
        interpolated = 0
        # 从 "N original + M interpolated encodes" 里取 M
        if 'interpolated' in pipe:
            try:
                interpolated = int(pipe.split('original + ')[1].split(' interpolated')[0])
            except (IndexError, ValueError):
                interpolated = 0
        quality = frame_psnr(src, out, info['width'], info['height'], n)
        # 用引擎自报的循环时间，别把引擎加载/解码启动算进去
        loop_s = None
        m = re.search(r'encodes,\s*([\d.]+)s', pipe)
        if m:
            loop_s = float(m.group(1))
        gpu_ms = ((loop_s if loop_s is not None else elapsed) * 1000 / interpolated
                  if interpolated else float('nan'))
        base_v = base_vram
        delta = max(0, peak_v - base_v)
        rows.append({'model': model, 'psnr': quality['psnr'], 'ssim': quality['ssim'],
                     'n': quality['n'], 'interp': interpolated,
                     'ms': gpu_ms, 'vram_delta': delta, 'vram_peak': peak_v,
                     'vram_base': base_v, 'wall_s': round(elapsed, 2)})
        print(f'  {model:12s} PSNR {quality["psnr"]:6.2f} dB  SSIM {quality["ssim"]:.4f}  '
              f'{interpolated:4d} 帧  {gpu_ms:6.2f} ms/帧  '
              f'显存 峰 {peak_v} MB（基线 {base_v}，+{delta}）')

    if rows:
        print('\n汇总（按 PSNR）:')
        print(f'  {"模型":12s} {"PSNR":>8s} {"SSIM":>8s} {"ms/帧":>8s} {"显存":>8s}')
        for r in sorted(rows, key=lambda x: -x['psnr']):
            print(f'  {r["model"]:12s} {r["psnr"]:8.2f} {r["ssim"]:8.4f} '
                  f'{r["ms"]:8.2f} {r["vram_peak"]:6d} MB  (+{r["vram_delta"]})')
        (VMAF_TMP / 'bench_result.json').write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\n明细已存：{VMAF_TMP / "bench_result.json"}')
    if not args.keep:
        half.unlink(missing_ok=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
