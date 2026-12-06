"""媒体信息的数据结构（纯数据，无 I/O）。

放在领域层是因为它只是"一段视频是什么样"的词汇表；
真正去问 ffprobe 的代码在 `adapters/ffprobe.py`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = ['MediaInfo', 'parse_rate']


@dataclass
class MediaInfo:
    path: Path
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frames: int = 0
    duration: float = 0.0
    codec: str = ''
    pix_fmt: str = ''
    bit_depth: int = 8
    matrix: str = ''
    color_range: str = ''
    raw: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        if not self.width:
            return '未知'
        return (f'{self.width}x{self.height} · {self.fps:g}fps · '
                f'{self.frames} 帧 · {self.duration:.1f}s')


def parse_rate(text: str) -> float:
    """``"60/1"`` → ``60.0``；解析不了就返回 0。"""
    num, _, den = (text or '').partition('/')
    try:
        value = float(num) / float(den or 1) if num else 0.0
    except ValueError:
        value = 0.0
    return value if value > 0 else 0.0
