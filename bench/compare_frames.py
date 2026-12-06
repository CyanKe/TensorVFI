"""把六个模型的插值帧和"标准答案"拼成一张对照图，看实际效果差异。

选帧逻辑：在若干间隙里找 4.25_lite 与标准答案差最大的那一帧（最难的case），
这样差异最容易被肉眼看出来。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BENCH = ROOT / 'output' / '_bench'
SRC = Path(r'D:\Chrome Download\HIDE\Video\【HMV-肥臀摇】.mp4')
MODELS = ['4.26_heavy', '4.22_lite', '4.17_lite']
W, H = 1920, 1080


def ffmpeg() -> str:
    from tensorrife import config
    return config.find_tool('ffmpeg')


def grab(path: Path, n: int) -> np.ndarray:
    """取第 n 帧（BGR，全分辨率）。"""
    cmd = [ffmpeg(), '-v', 'error', '-i', str(path),
           '-vf', f"select='eq(n\\,{n})'", '-vsync', '0', '-frames:v', '1',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    out = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(out, np.uint8)[:W * H * 3].reshape(H, W, 3)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255 * 255 / mse)


def main() -> int:
    outs = {m: BENCH / f'【HMV-肥臀摇】_{m}.mp4' for m in MODELS}
    for p in outs.values():
        if not p.is_file():
            raise SystemExit(f'缺输出：{p}')

    # 源奇数帧 = 标准答案（输出第 2k+1 帧 ← 源第 2k+1 帧）
    print('  找模型之间分歧最大的一帧 …')
    best = None
    for k in range(4, 90, 3):
        out_n = 2 * k + 1
        gt = grab(SRC, out_n)
        scores = {m: psnr(gt, grab(outs[m], out_n)) for m in ('4.26_heavy', '4.25_lite')}
        spread = scores['4.26_heavy'] - scores['4.25_lite']
        if best is None or spread > best[0]:
            best = (spread, out_n, k)
    _, out_n, gap = best
    print(f'  选中：间隙 {gap}，输出第 {out_n} 帧（最好与最差模型差 {best[0]:.2f} dB）')

    gt = grab(SRC, out_n)
    frames = {m: grab(outs[m], out_n) for m in MODELS}

    # 差分最大的区域，决定放大裁切位置
    diff = np.abs(frames['4.25_lite'].astype(np.float32) - gt.astype(np.float32)).mean(2)
    diff[:80, :] = 0
    ys, xs = np.where(diff > np.percentile(diff, 99.5))
    cx, cy = int(xs.mean()), int(ys.mean())

    # ---------- 图1：4×2 拼图（半分辨率，带 PSNR 标注）----------
    tw, th = W // 2, H // 2
    tiles = [('GT  (ground truth)', gt, (120, 255, 120))]
    tiles += [(f'{m}', frames[m], (255, 255, 255)) for m in MODELS]
    while len(tiles) < 8:
        tiles.append(None)

    rows = []
    for r in range(2):
        row = []
        for c in range(4):
            item = tiles[r * 4 + c]
            if item is None:
                row.append(np.full((th, tw, 3), 24, np.uint8))
                continue
            label, img, color = item
            small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(small, (0, 0), (tw, 40), (0, 0, 0), -1)
            sub = '' if label.startswith('GT') else f'   PSNR {psnr(gt, img):.2f} dB'
            cv2.putText(small, label + sub, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, color, 2, cv2.LINE_AA)
            row.append(small)
        rows.append(np.hstack(row))
    grid = np.vstack(rows)
    cv2.imwrite(str(BENCH / 'compare_models_frame.png'), grid)

    # ---------- 图2：局部 3× 放大（标准答案 / 最好 / 最差）----------
    cw, chh = 420, 240
    x0 = max(0, min(W - cw, cx - cw // 2))
    y0 = max(0, min(H - chh, cy - chh // 2))
    picks = [('GT', gt), ('4.22_lite  (picked)', frames['4.22_lite']),
             ('4.25_lite  (worst)', frames['4.25_lite'])]
    zoom = []
    for label, img in picks:
        crop = img[y0:y0 + chh, x0:x0 + cw]
        big = cv2.resize(crop, (cw * 3, chh * 3), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(big, (0, 0), (big.shape[1], 46), (0, 0, 0), -1)
        txt = label if label == 'GT' else f'{label}   {psnr(gt, img):.2f} dB'
        cv2.putText(big, txt, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                    cv2.LINE_AA)
        zoom.append(big)
    sep = np.full((zoom[0].shape[0], 8, 3), 255, np.uint8)
    cv2.imwrite(str(BENCH / 'compare_models_zoom.png'),
                np.hstack([zoom[0], sep, zoom[1], sep, zoom[2]]))

    print(f'  已存 {BENCH / "compare_models_frame.png"}')
    print(f'  已存 {BENCH / "compare_models_zoom.png"}  (裁切起点 {x0},{y0})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
