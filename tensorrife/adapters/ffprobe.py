"""用 ffprobe 探测媒体信息（分辨率 / 帧率 / 帧数 / 编码）。

GUI 走 QProcess 异步调用（`command()`），CLI 与测试走同步 `probe()`。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .. import config
from ..domain.media_types import MediaInfo, parse_rate

__all__ = ['FFPROBE_ENTRIES', 'command', 'parse', 'probe']

# GUI 用 pythonw 启动、没有控制台；子进程若不强加此标志就会新开一个控制台窗口（闪一下）
_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if sys.platform == 'win32' else 0

FFPROBE_ENTRIES = (
    'stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,'
    'codec_name,pix_fmt,color_range,color_space,color_transfer,nb_read_frames'
    ':format=duration')


def command(path: str | Path) -> list[str]:
    """ffprobe 命令。GUI 走 QProcess 异步调用，避免界面卡住。"""
    ffprobe = config.find_tool('ffprobe')
    if not ffprobe:
        raise RuntimeError('找不到 ffprobe，请在设置里指定路径')
    return [ffprobe, '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', FFPROBE_ENTRIES, '-of', 'json', str(path)]


def probe(path: str | Path) -> MediaInfo:
    ffprobe = config.find_tool('ffprobe')
    if not ffprobe:
        raise RuntimeError('找不到 ffprobe，请在设置里指定路径')
    result = subprocess.run(
        creationflags=_NO_WINDOW,
        args=[ffprobe, '-v', 'error', '-select_streams', 'v:0',
         '-show_entries',
         'stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,'
         'codec_name,pix_fmt,color_range,color_space,color_transfer,nb_read_frames'
         ':format=duration',
         '-of', 'json', str(path)],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    return parse(result.stdout or '{}', path)


def parse(text: str, path: str | Path) -> MediaInfo:
    """把 ffprobe 的 JSON 解析成 MediaInfo（GUI 与 CLI 共用）。"""
    payload = json.loads(text or '{}')
    streams = payload.get('streams') or [{}]
    container = payload.get('format') or {}
    stream = streams[0]
    info = MediaInfo(path=Path(path), raw=stream)
    info.width = int(stream.get('width') or 0)
    info.height = int(stream.get('height') or 0)
    info.fps = parse_rate(stream.get('avg_frame_rate')) or parse_rate(
        stream.get('r_frame_rate')) or 60.0
    info.codec = str(stream.get('codec_name') or '')
    info.pix_fmt = str(stream.get('pix_fmt') or '')
    info.matrix = str(stream.get('color_space') or '')
    info.color_range = str(stream.get('color_range') or '')
    try:
        info.frames = int(stream.get('nb_frames') or 0)
    except (TypeError, ValueError):
        info.frames = 0
    try:
        info.duration = float(stream.get('duration') or 0.0)
    except (TypeError, ValueError):
        info.duration = 0.0
    if not info.duration:
        # MKV 不存逐流时长与帧数（ffprobe 报 N/A），只能退到容器时长
        try:
            info.duration = float(container.get('duration') or 0.0)
        except (TypeError, ValueError):
            info.duration = 0.0
    if not info.frames and info.duration:
        info.frames = int(round(info.duration * info.fps))
    if not info.duration and info.frames:
        info.duration = info.frames / info.fps
    info.bit_depth = 10 if any(tag in info.pix_fmt for tag in ('10', 'p010', 'p016')) else 8
    return info


# ---------------------------------------------------------------- 分析


