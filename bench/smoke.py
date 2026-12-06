"""端到端冒烟测试：驱动真实主窗口跑完 分析 → 补帧，并截图。

用法： <venv>\\python.exe bench\\smoke.py [源剪辑] [截图路径]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', os.environ.get('SMOKE_PLATFORM', 'windows'))
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from PySide6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tensorrife import media  # noqa: E402
from tensorrife.theme import FONT_UI, QSS  # noqa: E402
from tensorrife.ui.main_window import MainWindow  # noqa: E402


def pump(app: QApplication, seconds: float) -> None:
    loop = QEventLoop()
    QTimer.singleShot(int(seconds * 1000), loop.quit)
    loop.exec()
    app.processEvents()


def wait_until(app: QApplication, predicate, timeout: float, label: str) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        pump(app, 0.05)
    print(f'  ✘ 超时：{label}')
    return False


def main() -> int:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / 'output' / 'test_src.mp4'
    shot = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJECT / 'logs' / 'smoke.png'
    app = QApplication(sys.argv[:1])
    font = QFont(FONT_UI)
    font.setPointSizeF(10.5)
    app.setFont(font)
    app.setStyleSheet(QSS)

    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(1320, 860)

    print('[1] 载入源文件')
    window._set_input(str(source))
    assert window.info, '探测失败'
    print('   ', window.info.summary)

    mode = os.environ.get('SMOKE_MODE')
    if mode:
        window.mode.set(mode)
        window._mode_changed(mode)
    if os.environ.get('SMOKE_TARGET'):
        window.target_spin.setValue(float(os.environ['SMOKE_TARGET']))
        window._mode_changed(window.mode.current())
    if mode:
        print(f'    模式 {window.mode.current()} · 目标 {window._target_fps()}')

    print('[2] 分析画面节奏')
    window._start_analysis()
    if not wait_until(app, lambda: window.analysis is not None, 180, '分析'):
        return 1
    stats = window.analysis.stats(window.dup_spin.value(),
                                  window.scene_spin.value(),
                                  window._target_fps(),
                                  window._dedupe())
    print(f'    保留 {stats["keep_all"]} / 插值 {stats["insert"]} / '
          f'转场 {len(stats["cuts"])} 处（冻结 {stats["frozen"]} 帧）/ '
          f'输出 {stats["total"]} 帧 @ {stats["out_fps"]:g}fps')

    print('[3] 导出调度表')
    schedule = PROJECT / 'logs' / 'smoke.schedule.csv'
    keep_rows, insert_total = window.analysis.write_schedule(
        schedule, window.dup_spin.value())
    print(f'    {keep_rows} 行 / 插值 {insert_total} 帧 → {schedule.name}')

    window.grab().save(str(shot))
    print('    截图', shot)

    if os.environ.get('SMOKE_SKIP_RUN'):
        print('[4] 跳过补帧（SMOKE_SKIP_RUN=1）')
        return 0

    print('[4] 跑补帧（自动调度）')
    target = Path(window.output_edit.text())
    if target.exists():
        target.unlink()
    window._start_run()
    if not wait_until(app, lambda: window._run_proc is None, 600, '补帧'):
        return 1
    ok = target.is_file() and target.stat().st_size > 1000
    print('    ' + ('✔ 输出存在' if ok else '✘ 输出缺失'), target)
    if ok:
        info = media.probe(target)
        print(f'    {info.summary} · {info.codec}')
        print(f'    大小 {target.stat().st_size / 1024:.0f} KB')
    window.grab().save(str(shot.with_name(shot.stem + '_done.png')))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
