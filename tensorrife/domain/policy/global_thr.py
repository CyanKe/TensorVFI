"""全局单一阈值：``effective_diff <= dup_thr`` 即重复。

有引擎分块特征时，使用 8x8 去噪块差（天然压制高频压制噪声），
再配合共享保护闸门（色度 / 小图标局部变化 / 单向文字渐变），
避免全局阈值模式一刀切误杀静止文本介绍场景。
无分块特征时完全等价于传统 ``diff <= dup_thr``。
"""

from __future__ import annotations

from ..gap import Gap
from .base import Thresholds, sharpen

__all__ = ['GlobalThresholdPolicy']


class GlobalThresholdPolicy:
    name = 'global'

    def classify(self, gaps: list[Gap],
                 opts: Thresholds) -> tuple[list[bool], list[bool]]:
        hold = [bool((not gap.cut) and gap.effective_diff <= opts.dup) for gap in gaps]
        return sharpen(hold), [bool(gap.cut) for gap in gaps]
