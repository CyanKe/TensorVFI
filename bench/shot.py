"""离屏渲染主窗口，用来在没有显示器的情况下检查界面。

用法： <venv>\\python.exe bench\\shot.py [输出 png]
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', os.environ.get('SHOT_PLATFORM', 'offscreen'))
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tensorrife import media  # noqa: E402
from tensorrife.theme import FONT_UI, QSS  # noqa: E402
from tensorrife.ui.main_window import MainWindow  # noqa: E402


def fake_diffs(frames: int = 3600, fps: float = 60.0) -> list[float]:
    """造一段"前 20 秒靠重复帧撑时长"的曲线，用于确认绘制效果。"""
    rng = random.Random(7)
    diffs: list[float] = []
    for index in range(frames - 1):
        moment = index / fps
        if moment < 20:
            value = 0.04 + rng.random() * 0.2 if index % 3 else 5.0 + rng.random() * 3
        else:
            value = 6.0 + rng.random() * 4.0
            if rng.random() < 0.10:
                value = 0.05
        if index in (1200, 2100, 3000):
            value = 33.0
        diffs.append(value)
    return diffs


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / 'logs' / 'shot.png'
    app = QApplication(sys.argv[:1])
    font = QFont(FONT_UI)
    font.setPointSizeF(10.5)
    app.setFont(font)
    app.setStyleSheet(QSS)

    window = MainWindow()
    window.resize(1320, 860)

    info = media.MediaInfo(path=Path(r'D:\Chrome Download\a49.mp4'), width=2560,
                           height=1440, fps=60.0, frames=3600, duration=60.0,
                           codec='h264', pix_fmt='yuv420p', bit_depth=8)
    window.info = info
    window.drop.setText(str(info.path))
    window.src_res.setText(f'{info.width}×{info.height}')
    window.src_fps.setText(f'{info.fps:g}')
    window.src_frames.setText(f'{info.frames}')
    window.src_codec.setText('h264 8bit')
    window.output_edit.setText(r'D:\Chrome Download\a49.rife.mp4')
    window.analysis = media.Analysis(diffs=fake_diffs(), fps=60.0, total_frames=3600)
    window.export_btn.setEnabled(True)
    window._render_analysis()
    window._refresh_engine_badge()
    window._append_log('已载入：a49.mp4 · 2560×1440 · 60fps · 3600 帧 · 60.0s')
    window._append_log('分析完成：3600 帧 / 41.2s')
    window.status_label.setText('待机 · 引擎已缓存')

    window.show()
    app.processEvents()
    window.grab().save(str(output))
    print('saved', output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
