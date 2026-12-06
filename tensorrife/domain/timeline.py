"""时间轴映射：源帧索引 ↔ 输出槽位。

这是整个项目最该只有一份实现的公式。原本它被抄在三个地方：

    app/media.py:183          app/schedule_build.py:90          engine/interp.py:526

任何一份漂移，都会让「曲线数字」「面板预估」「成片帧数」三处对不上。

三条不变量（`tests/test_timeline.py` 逐条验证）：

1. ``slot(0) == 0``，且 index 递增时 slot 单调不减。
2. 输出总帧数 ``== slot(源帧数 - 1) + 1``。
   注意它**不等于** ``round(源帧数 × 比率)``——比率不是整数时，末尾那个
   槽位并不存在（24fps→48fps：360 帧源得到 719 帧，不是 720）。
3. 相邻两个保留帧之间的插入数 + 1 ``==`` 两者槽位之差。

本模块只允许 import 标准库：这一层要能脱离 GPU / ffmpeg / Qt 单独测试。
"""

from __future__ import annotations

__all__ = [
    'rate_ratio',
    'slot',
    'insert_count',
    'output_frames',
    'nominal_frames',
    'timestep',
    'alpha_table',
]


def rate_ratio(out_fps: float, fps: float) -> float:
    """输出帧率 ÷ 源帧率。``fps`` 为 0 时按 2 倍兜底（历史行为）。"""
    return float(out_fps) / float(fps) if fps else 2.0


def slot(index: int, ratio: float) -> int:
    """源帧 ``index`` 落在输出时间轴的第几个槽位。"""
    return int(round(index * ratio))


def insert_count(previous: int, current: int, ratio: float) -> int:
    """两个保留帧之间要插几帧（不小于 0）。"""
    return max(0, slot(current, ratio) - slot(previous, ratio) - 1)


def output_frames(source_frames: int, ratio: float) -> int:
    """按「末帧必留」规则算出的实际输出帧数。"""
    if source_frames <= 0:
        return 0
    return slot(source_frames - 1, ratio) + 1


def nominal_frames(source_frames: int, ratio: float) -> int:
    """名义帧数 ``round(源帧数 × 比率)``。只用于进度预估，不是实际输出。"""
    return int(round(source_frames * ratio))


def timestep(k: int, h: int) -> float:
    """间隙内第 k 张插值帧的时间位置（k 从 1 开始，h 是插入总数）。"""
    return k / (h + 1)


def alpha_table(h: int) -> list[float]:
    """一个间隙里所有插值帧的 timestep 序列。"""
    return [timestep(k, h) for k in range(1, h + 1)]
