"""用 ffmpeg 采帧间差（480p，兜底路径）。

一次解码同时拿到三个 signalstats 键：

* ``YAVG`` —— 亮度差，主判据
* ``UAVG`` / ``VAVG`` —— 色度差，用来兜住"等亮度换色"

注意：``tblend`` 之后 ``signalstats`` 统计的是**差分图**，所以 ``UAVG`` 本身就是
该间隙的平均 ``|ΔU|``，不能再对相邻值作差（那会得到"差分的差"）。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .. import config

__all__ = ['FILTER', 'command', 'parse', 'analyze_av', 'analyze']

# GUI 用 pythonw 启动、没有控制台；子进程若不强加此标志就会**新开一个控制台窗口**（闪一下）
_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if sys.platform == 'win32' else 0

# 缩到 480 宽再做差分：长片也只是几十秒的 CPU 活
FILTER = ('scale=480:-2,tblend=all_mode=difference,signalstats,'
          'metadata=mode=print:file=-')


def command(path: str | Path, ffmpeg: str | None = None) -> list[str]:
    """给 GUI（QProcess）和 `analyze_av` 共用的命令行。"""
    binary = ffmpeg or config.find_tool('ffmpeg')
    if not binary:
        raise RuntimeError('找不到 ffmpeg，请在 config.json 里指定路径')
    return [binary, '-v', 'error', '-nostdin', '-i', str(path),
            '-vf', FILTER, '-f', 'null', 'NUL']


def parse(text: str) -> tuple[list[float], list[float]]:
    """解析 ffmpeg 的元数据输出 → ``(diffs, chroma)``。"""
    ys: list[float] = []
    us: list[float] = []
    vs: list[float] = []
    for line in text.splitlines():
        if 'lavfi.signalstats.YAVG=' in line:
            ys.append(float(line.split('=')[1]))
        elif 'lavfi.signalstats.UAVG=' in line:
            us.append(float(line.split('=')[1]))
        elif 'lavfi.signalstats.VAVG=' in line:
            vs.append(float(line.split('=')[1]))
    count = min(len(ys), len(us), len(vs))
    chroma = [us[i] + vs[i] for i in range(count)]
    return ys[:count], chroma


def analyze_av(path: str | Path) -> tuple[list[float], list[float]]:
    """跑一遍 ffmpeg，返回 ``(diffs, chroma)``。"""
    result = subprocess.run(command(path), capture_output=True, text=True,
                            errors='replace', creationflags=_NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError(f'ffmpeg 分析失败（exit={result.returncode}）：'
                           f'{(result.stderr or "").strip()[-200:]}')
    return parse(result.stdout or '')


def analyze(path: str | Path) -> list[float]:
    """兼容旧调用：只要亮度序列。"""
    return analyze_av(path)[0]
