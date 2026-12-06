"""可复用的测试输入：构造已知答案的差分序列。

每个函数返回 ``(diffs, chroma)``，可以直接喂给 ``schedule_build.build()``。
全部是确定性的，不读视频文件——测试因此不需要 GPU 也不需要素材。
"""

from __future__ import annotations

__all__ = ['on_twos', 'with_cut', 'chroma_jump', 'static_run']


def on_twos(groups: int = 20, gap: float = 8.0) -> tuple[list[float], list[float]]:
    """一拍二：每组 2 帧，间隙序列 = [0, 8, 0, 8, ...]。

    真值：``groups`` 组共 ``2*groups`` 个间隙，其中 ``groups`` 个是保持帧。
    """
    diffs: list[float] = []
    for _ in range(groups):
        diffs.append(0.0)
        diffs.append(gap)
    return diffs, [0.0] * len(diffs)


def with_cut(cut_at: int = 30, cut_value: float = 40.0,
             length: int = 60, gap: float = 5.0) -> tuple[list[float], list[float]]:
    """一段匀速运动，中间插一个转场间隙。"""
    diffs = [gap] * length
    diffs[cut_at] = cut_value
    return diffs, [1.0] * length


def chroma_jump(at: int = 10, length: int = 20,
                y: float = 0.02, chroma: float = 280.0) -> tuple[list[float], list[float]]:
    """亮度几乎不变、但颜色在某一个间隙大跳（等亮度换色）。

    这是纯亮度判据的盲区：只看 Y 会把这个间隙当成重复帧。
    """
    diffs = [y] * length
    chroma_values = [0.0] * length
    chroma_values[at] = chroma
    return diffs, chroma_values


def static_run(start: int = 10, run: int = 6,
               length: int = 40) -> tuple[list[float], list[float]]:
    """中间有一段连续 ``run`` 个保持间隙，其余是正常运动。"""
    diffs = [6.0] * length
    for i in range(start, min(length, start + run)):
        diffs[i] = 0.0
    return diffs, [0.0] * length
