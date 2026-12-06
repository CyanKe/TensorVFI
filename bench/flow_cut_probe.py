"""验证：用"运动补偿后的残差"能不能比裸差值更准地区分转场和快速运动。

裸差值（现在用的 |ΔY| 均值）分不清两件事：
  · 真转场   → 画面整体换了，**任何位移都解释不了**
  · 快速运动 → 画面对不上，但**存在一个位移能解释大部分**

所以这里算三个数：
  E0   = 不做补偿的平均绝对差（≈ 现在的 d）
  s*   = 全图最佳整体位移（±48 px 粗搜 + 精修）
  E1   = 按 s* 补偿后的平均绝对差
  gain = 1 - E1 / E0        # 位移能解释掉多少

  转场：gain ≈ 0（补偿没用）     运动：gain 明显 > 0
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

W = 480          # 分析宽度（和 GUI 分析一致）


def ffmpeg() -> str:
    sys.path.insert(0, r'D:\VSCODE\TensorRIFE')
    from tensorrife import config
    return config.find_tool('ffmpeg')


def grab_gray(path: Path, start: float, count: int, fps: float) -> np.ndarray:
    """取从 start 秒起的 count 帧，480 宽灰度。"""
    cmd = [ffmpeg(), '-v', 'error', '-nostdin', '-ss', f'{start:.4f}', '-i', str(path),
           '-vf', f'scale={W}:-2,format=gray', '-frames:v', str(count),
           '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1']
    sys.path.insert(0, r'D:\VSCODE\TensorRIFE')
    from tensorrife import media
    info = media.probe(path)
    h = max(2, round(info.height * W / info.width / 2) * 2)
    raw = subprocess.run(cmd, capture_output=True).stdout
    frame = W * h
    if not raw or len(raw) < frame:
        return np.zeros((0, 0, 0), np.uint8)
    got = len(raw) // frame          # 片子可能比要求的短
    return np.frombuffer(raw[:got * frame], np.uint8).reshape(got, h, W)


def best_shift(a: np.ndarray, b: np.ndarray, radius: int = 48) -> tuple[int, int, float]:
    """粗到细搜全局位移，返回 (dy, dx, 补偿后平均绝对差)。"""
    a = a.astype(np.int16)
    b = b.astype(np.int16)
    h, w = a.shape
    pad = radius + 2
    best = (0, 0, 1e9)
    # 粗搜：2 倍下采样 + 步长 4
    a2 = a[::2, ::2]
    b2 = b[::2, ::2]
    h2, w2 = a2.shape
    for dy in range(-radius // 2, radius // 2 + 1, 4):
        for dx in range(-radius // 2, radius // 2 + 1, 4):
            ya, xa = max(0, dy), max(0, dx)
            yb, xb = max(0, -dy), max(0, -dx)
            hh = min(h2 - ya, h2 - yb)
            ww = min(w2 - xa, w2 - xb)
            if hh < 8 or ww < 8:
                continue
            err = np.abs(a2[ya:ya + hh, xa:xa + ww] - b2[yb:yb + hh, xb:xb + ww]).mean()
            if err < best[2]:
                best = (dy * 2, dx * 2, float(err))
    dy0, dx0, _ = best
    # 精修：原分辨率 ±3
    best = (dy0, dx0, 1e9)
    for dy in range(dy0 - 3, dy0 + 4):
        for dx in range(dx0 - 3, dx0 + 4):
            ya, xa = max(0, dy), max(0, dx)
            yb, xb = max(0, -dy), max(0, -dx)
            hh = min(h - ya, h - yb)
            ww = min(w - xa, w - xb)
            if hh < 8 or ww < 8:
                continue
            err = np.abs(a[ya:ya + hh, xa:xa + ww] - b[yb:yb + hh, xb:xb + ww]).mean()
            if err < best[2]:
                best = (dy, dx, float(err))
    return best


def main() -> int:
    path = Path(sys.argv[1])
    fps = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    start = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 40.0

    n = int(seconds * fps)
    frames = grab_gray(path, start, n, fps)
    if frames.size == 0:
        print('取帧失败')
        return 1
    print(f'  {frames.shape[0]} 帧  {frames.shape[2]}×{frames.shape[1]}  '
          f'（{start:.0f}s 起 {seconds:.0f}s）')

    rows = []
    for i in range(0, frames.shape[0] - 1, 3):     # 每 3 帧抽一个间隙
        a, b = frames[i], frames[i + 1]
        e0 = float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
        if e0 < 3.0:
            continue                                # 静止间隙不用看
        dy, dx, e1 = best_shift(a, b)
        rows.append(((start + i / fps), e0, e1, 1 - e1 / max(e0, 1e-6), dy, dx))

    rows.sort(key=lambda r: -r[1])
    big = [r for r in rows if r[1] >= 12.0]        # 只有大差值才可能被误判成转场
    print(f'\n  差值 >= 12 的间隙 {len(big)} 个（现行规则里 >=20 的会当转场）:')
    print(f'  {"时间":>7s} {"裸差值":>7s} {"补偿后":>7s} {"gain":>6s}  {"位移":>10s}  真判定')
    false_cut = true_cut = 0
    for t, e0, e1, gain, dy, dx in big[:20]:
        if gain < 0.25:
            verdict, true_cut = '真转场', true_cut + 1
        elif gain > 0.5:
            verdict, false_cut = '其实是运动', false_cut + 1
        else:
            verdict = '模糊'
        print(f'  {t:7.2f} {e0:7.2f} {e1:7.2f} {gain:6.2f}  '
              f'({dy:+3d},{dx:+3d})  {verdict}')
    print(f'\n  汇总：真转场 {true_cut} 个，其实是运动 {false_cut} 个'
          f'（后者就是现行规则会误冻结的地方）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
