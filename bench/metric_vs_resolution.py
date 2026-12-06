"""同一对帧、不同缩放宽度下的 |ΔY| 均值：看指标是否随分辨率变化。

三件事要分开看：
  · 硬切   ：大结构主导，理论上几乎不变（缩放滤波会略微压低）
  · 静止帧 ：噪声被下采样平均掉 → 分辨率越低越接近 0
  · 小运动 ：位移占比缩小 + 高频被平滑 → 分辨率越低越偏小

同时模拟引擎那份"全分辨率 + 抽样网格"的口径，看和 480p 分析口径差多少。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r'D:\VSCODE\TensorRIFE')
from tensorrife import media, config  # noqa: E402


def ffmpeg() -> str:
    return config.find_tool('ffmpeg')


def pair_gray(path: Path, t: float, fps: float, width: int) -> tuple[np.ndarray, np.ndarray]:
    """取 t 前 1/fps 至 t 的两帧，缩到指定宽度，灰度。"""
    info = media.probe(path)
    h = max(2, round(info.height * width / info.width / 2) * 2)
    pre = max(0.0, t - 1.0 / fps)
    cmd = [ffmpeg(), '-v', 'error', '-nostdin', '-ss', f'{pre:.4f}', '-i', str(path),
           '-vf', f'scale={width}:{h},format=gray', '-frames:v', '2',
           '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1']
    raw = subprocess.run(cmd, capture_output=True).stdout
    frame = width * h
    if len(raw) < 2 * frame:
        return np.zeros((1, 1), np.uint8), np.zeros((1, 1), np.uint8)
    a = np.frombuffer(raw[:frame], np.uint8).reshape(h, width)
    b = np.frombuffer(raw[frame:2 * frame], np.uint8).reshape(h, width)
    return a, b


def engine_metric(a: np.ndarray, b: np.ndarray) -> float:
    """模拟引擎：全分辨率 + 抽样网格（interp.py 的 diff_step 公式）。"""
    h, w = a.shape
    step = max(1, int((w * h / 100000.0) ** 0.5))
    return float(np.abs(a[::step, ::step].astype(np.int16)
                        - b[::step, ::step].astype(np.int16)).mean())


def main() -> int:
    path = Path(sys.argv[1])
    fps = float(sys.argv[2])
    info = media.probe(path)
    print(f'  {path.name}  原生 {info.width}×{info.height}  {fps:g}fps')
    widths = [480, 720, 960, info.width]

    # 先按 480p 扫一遍，挑出三类样本
    from tensorrife.adapters import analyze_ffmpeg
    diffs = analyze_ffmpeg.analyze(path)
    def pick(lo, hi):
        for i, d in enumerate(diffs):
            if lo <= d < hi:
                return (i + 1) / fps, d
        return None

    samples = []
    for label, lo, hi in (('硬切', 25.0, 1e9), ('中等运动', 8.0, 14.0),
                          ('小运动', 1.5, 4.0), ('静止帧', 0.0, 0.2)):
        got = pick(lo, hi)
        if got:
            samples.append((label, got[0], got[1]))
    # 再挑一个 0.2~1.0 的"噪声级"
    got = pick(0.2, 1.0)
    if got:
        samples.append(('噪声级', got[0], got[1]))

    header = '  ' + f'{"类型":8s}' + ''.join(f'{f"{w}px":>10s}' for w in widths)
    print(header)
    for label, t, d480 in samples:
        cells = []
        for w in widths:
            a, b = pair_gray(path, t, fps, w)
            cells.append(f'{engine_metric(a, b):10.2f}')
        print(f'  {label:8s}' + ''.join(cells) + f'   @{t:6.2f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
