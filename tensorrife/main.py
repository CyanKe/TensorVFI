"""TensorRIFE 入口。"""
from __future__ import annotations

import sys
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QMessageBox

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tensorrife import config  # noqa: E402
    from tensorrife.theme import FONT_UI, activate  # noqa: E402
    from tensorrife.ui.main_window import MainWindow  # noqa: E402
else:
    from . import config  # noqa: E402
    from .theme import FONT_UI, activate  # noqa: E402
    from .ui.main_window import MainWindow  # noqa: E402


def _log_crash(exc_type, exc, tb) -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    text = ''.join(traceback.format_exception(exc_type, exc, tb))
    path = config.LOG_DIR / 'gui-error.log'
    try:
        with path.open('a', encoding='utf-8') as handle:
            handle.write(f'\n=== {datetime.now():%Y-%m-%d %H:%M:%S} ===\n{text}')
    except OSError:
        pass
    if QApplication.instance():
        QMessageBox.critical(None, 'TensorRIFE 出错', f'{exc}\n\n详情见 {path}')


def _parse_open_arg(argv: list[str]) -> tuple[Path | None, list[str]]:
    """提取 ``--open <path>``（供热重启原地恢复视频），不干扰 Qt 参数。"""
    open_path: Path | None = None
    cleaned: list[str] = [argv[0]] if argv else []
    i = 1
    while i < len(argv):
        if argv[i] == '--open' and i + 1 < len(argv):
            cand = Path(argv[i + 1])
            if cand.is_file():
                open_path = cand
            i += 2
            continue
        cleaned.append(argv[i])
        i += 1
    return open_path, cleaned


def main() -> int:
    open_path, qt_argv = _parse_open_arg(sys.argv)
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(qt_argv)
    app.setApplicationName('TensorRIFE')
    font = QFont(FONT_UI)
    font.setPointSizeF(10.5)
    app.setFont(font)
    app.setStyleSheet(activate(config.load().get('theme')))
    sys.excepthook = _log_crash

    window = MainWindow()
    window.show()
    if open_path is not None:
        QTimer.singleShot(0, lambda p=str(open_path): window._set_input(p))
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
