"""模型 Pareto（开销 vs 效果），效果用 VMAF + PSNR 双口径。

VMAF 只在**插值帧**上算：
    参考 = 原始 60fps 源的奇数帧（被抽掉的那些）
    失真 = 各模型输出 60fps 的奇数帧
两边都抽成 30fps 原始 yuv420p 裸流再喂 libvmaf —— 不做二次编码，避免引入编码损失。

用法：
    python bench/pareto.py            # 用 output/_bench 里已有的输出
    python bench/pareto.py --full     # 另外再算一遍整段（含源帧）的 VMAF 作对照
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BENCH = ROOT / 'output' / '_bench'
SRC = Path(r'D:\Chrome Download\HIDE\Video\【HMV-肥臀摇】.mp4')
MODELS = ['4.17_lite', '4.22_lite', '4.26_heavy']
W, H, FPS = 1920, 1080, 60


def ffmpeg() -> str:
    from tensorrife import config
    path = config.find_tool('ffmpeg')
    if not path:
        raise SystemExit('找不到 ffmpeg')
    return path


def extract_yuv(src: Path, dst: Path, parity: int | None, frames: int) -> None:
    """parity=None 取全部；0/1 取偶数/奇数帧。输出原始 yuv420p。"""
    select = '' if parity is None else (
        f"select='mod(n\\,2)'" if parity == 1 else f"select='not(mod(n\\,2))'")
    cmd = [ffmpeg(), '-y', '-v', 'error', '-i', str(src), '-frames:v', str(frames)]
    if select:
        cmd += ['-vf', select, '-vsync', '0']
    cmd += ['-f', 'rawvideo', '-pix_fmt', 'yuv420p', str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
    if proc.returncode != 0 or not dst.is_file():
        raise SystemExit(f'抽帧失败 {src.name}: {proc.stderr[-500:]}')


def vmaf(ref: Path, dist: Path, log: Path, fps: int, threads: int = 8) -> dict:
    # 滤镜串里的 Windows 路径要避开盘符冒号和反斜杠，所以在 BENCH 目录里用相对文件名
    cmd = [ffmpeg(), '-y', '-v', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', str(fps),
           '-i', str(ref),
           '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', str(fps),
           '-i', str(dist),
           '-lavfi', f'[0:v][1:v]libvmaf=n_threads={threads}:'
                     f'log_fmt=json:log_path={log.name}',
           '-f', 'null', '-']
    proc = subprocess.run(cmd, capture_output=True, text=True, errors='replace',
                          cwd=str(log.parent))
    if proc.returncode != 0:
        raise SystemExit(f'vmaf 失败: {proc.stderr[-800:]}')
    data = json.loads(log.read_text(encoding='utf-8'))
    pooled = data.get('pooled_metrics', {}).get('vmaf', {})
    return {'mean': float(pooled.get('mean', 0.0)),
            'min': float(pooled.get('min', 0.0)),
            'harm': float(pooled.get('harmonic_mean', 0.0)),
            'n': int(len(data.get('frames', [])))}


def draw(rows: list[dict], png: Path) -> None:
    """用 pyqtgraph 离屏画 Pareto 图（环境里没有 matplotlib）。"""
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    os.environ.setdefault('QT_QPA_FONTDIR', r'C:\Windows\Fonts')
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont
    from PySide6.QtCore import Qt

    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont('SimHei', 9))
    pg.setConfigOptions(antialias=True, background='w', foreground='#222')

    win = pg.GraphicsLayoutWidget()
    win.resize(1360, 900)
    win.setBackground('w')
    win.ci.setContentsMargins(14, 10, 16, 12)
    win.addLabel(
        '<span style="font-size:14pt"><b>RIFE 模型：开销 vs 效果</b></span>'
        '<br><span style="font-size:9pt;color:#555">1920×1080 · 30→60fps 插值帧 · '
        '参考=源里被抽掉的原始帧 · 虚线为 Pareto 前沿（左下更省、右上更好）</span>',
        row=0, col=0)

    keys = (('vmaf', 'VMAF (vmaf_v0.6.1)'), ('psnr', 'PSNR (dB)'))
    cols = ['#F2B544', '#E8616D', '#4C8DFF', '#9B6BDF', '#3FB27F', '#22A6C4']
    color_of = {r['model']: cols[i % len(cols)] for i, r in enumerate(rows)}

    for pi, (key, label) in enumerate(keys):
        plot = win.addPlot(row=pi + 1, col=0)
        plot.setLabel('bottom', '开销 — ms / 插值帧（对数轴）' if pi == 1 else '')
        plot.setLogMode(x=True)
        plot.setLabel('left', label)
        plot.showGrid(x=True, y=True, alpha=0.22)
        plot.setMenuEnabled(False)

        xs = [r['ms'] for r in rows]
        ys = [r[key] for r in rows]
        order = sorted(range(len(rows)), key=lambda i: xs[i])
        frontier, best = [], -1e9
        for i in order:
            if ys[i] > best:
                best = ys[i]
                frontier.append(i)
        plot.plot([xs[i] for i in frontier], [ys[i] for i in frontier],
                  pen=pg.mkPen('#999', width=1.2, style=Qt.DashLine))
        for i, r in enumerate(rows):
            on = i in frontier
            plot.plot([xs[i]], [ys[i]], pen=None, symbol='o',
                      symbolSize=14 if on else 9,
                      symbolBrush=pg.mkBrush(color_of[r['model']]),
                      symbolPen=pg.mkPen('#222' if on else '#888',
                                         width=1.6 if on else 0.8))
            # 挤在一起的几个点把标签上下错开，别叠字
            same_cluster = sum(1 for j in range(len(rows))
                               if j != i and abs(xs[j] - xs[i]) < 1.2)
            above = (i % 2 == 0) or same_cluster == 0
            txt = pg.TextItem(r['model'], color='#111',
                              anchor=(0.5, 1.5) if above else (0.5, -0.55))
            import math
            txt.setPos(math.log10(xs[i]), ys[i])
            plot.addItem(txt)
        lo, hi = min(ys), max(ys)
        pad = (hi - lo) * 0.55 if hi > lo else 1.0
        plot.setYRange(lo - pad * 0.5, hi + pad * 0.5)
        import math
        plot.setXRange(math.log10(min(xs)) - 0.08, math.log10(max(xs)) + 0.10)

    png.parent.mkdir(parents=True, exist_ok=True)
    win.grab().save(str(png))
    print(f'  图已存：{png}')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=240)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()

    metrics = json.loads((BENCH / 'bench_result.json').read_text(encoding='utf-8'))
    by_model = {m['model']: m for m in metrics}

    print('抽参考帧（源奇数帧）…')
    ref = BENCH / '_ref_odd.yuv'
    extract_yuv(SRC, ref, parity=1, frames=args.frames)

    rows = []
    for model in MODELS:
        out = BENCH / f'【HMV-肥臀摇】_{model}.mp4'
        if not out.is_file():
            print(f'  {model}: 缺输出，跳过')
            continue
        dist = BENCH / f'_dist_{model}.yuv'
        print(f'  {model}: 抽插值帧 → VMAF …', end='', flush=True)
        extract_yuv(out, dist, parity=1, frames=args.frames)
        res = vmaf(ref, dist, BENCH / f'_vmaf_{model}.json', 30)
        dist.unlink(missing_ok=True)
        m = by_model[model]
        row = {'model': model, 'vmaf': res['mean'], 'vmaf_min': res['min'],
               'psnr': m['psnr'], 'ssim': m['ssim'], 'ms': m['ms'],
               'vram': m['vram_delta']}
        if args.full:
            full_ref = BENCH / '_ref_full.yuv'
            if not full_ref.is_file():
                extract_yuv(SRC, full_ref, parity=None, frames=args.frames)
            full_dist = BENCH / f'_full_{model}.yuv'
            extract_yuv(out, full_dist, parity=None, frames=args.frames)
            row['vmaf_full'] = vmaf(full_ref, full_dist,
                                    BENCH / f'_vmaffull_{model}.json', 60)['mean']
            full_dist.unlink(missing_ok=True)
        rows.append(row)
        print(f" VMAF {row['vmaf']:.2f}"
              + (f"（整段 {row['vmaf_full']:.2f}）" if args.full else ''))

    ref.unlink(missing_ok=True)
    (BENCH / 'pareto_result.json').write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

    rows.sort(key=lambda r: r['ms'])
    print(f"\n  {'模型':12s} {'VMAF':>7s} {'PSNR':>7s} {'SSIM':>7s} "
          f"{'ms/帧':>7s} {'显存':>8s}")
    for r in rows:
        print(f"  {r['model']:12s} {r['vmaf']:7.2f} {r['psnr']:7.2f} {r['ssim']:7.4f} "
              f"{r['ms']:7.2f} {r['vram']:6d} MB")

    # Pareto 前沿（VMAF 口径）
    best, front = -1e9, []
    for r in rows:
        if r['vmaf'] > best:
            best = r['vmaf']
            front.append(r['model'])
    print(f"\n  Pareto 前沿（开销↓ 效果↑）：{' → '.join(front)}")

    draw(rows, ROOT / 'DRBA' / 'out' / 'pareto_models.png')
    return 0


if __name__ == '__main__':
    sys.exit(main())
