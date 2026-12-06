"""UI 保护区域（归一化矩形框）领域模型与序列化（纯标准库）。

用于在去重补帧时把被丢弃源帧中跳动的 60fps UI / 血条 / 字幕像素无损贴回合成帧：
* ``boxes`` 模式：仅在用户手选框内按重复间隙差分自动抠出 60fps UI 像素；
* ``auto`` 模式：全图按重复间隙差分自动抠出 60fps 局部变化像素（无需手框）；
* ``off`` 模式：关闭 UI 原帧贴回。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

__all__ = [
    'UI_PROTECT_MODES',
    'DEFAULT_UI_DIFF_THR',
    'UiBox',
    'normalize_ui_boxes',
    'ui_box_to_dict',
    'ui_box_from_dict',
    'format_ui_boxes_arg',
    'parse_ui_boxes_arg',
]

UI_PROTECT_MODES = ('off', 'boxes', 'auto')
DEFAULT_UI_DIFF_THR = 8.0


@dataclass(frozen=True)
class UiBox:
    """归一化到画面 [0, 1] 坐标系的 UI 保护矩形框（分辨率无关）。"""

    x0: float
    y0: float
    x1: float
    y1: float

    def normalized(self) -> 'UiBox | None':
        vals = (float(self.x0), float(self.y0), float(self.x1), float(self.y1))
        if not all(math.isfinite(v) for v in vals):
            return None
        a0 = max(0.0, min(1.0, vals[0]))
        b0 = max(0.0, min(1.0, vals[1]))
        a1 = max(0.0, min(1.0, vals[2]))
        b1 = max(0.0, min(1.0, vals[3]))
        if a1 < a0:
            a0, a1 = a1, a0
        if b1 < b0:
            b0, b1 = b1, b0
        if (a1 - a0) < 0.005 or (b1 - b0) < 0.005:
            return None
        return UiBox(round(a0, 5), round(b0, 5), round(a1, 5), round(b1, 5))


def normalize_ui_boxes(boxes: list[UiBox] | tuple[UiBox, ...]) -> list[UiBox]:
    out: list[UiBox] = []
    for box in boxes:
        nb = box.normalized()
        if nb is not None:
            out.append(nb)
    return out[:16]


def ui_box_to_dict(box: UiBox) -> dict[str, float]:
    return {'x0': box.x0, 'y0': box.y0, 'x1': box.x1, 'y1': box.y1}


def ui_box_from_dict(raw: object) -> UiBox | None:
    if not isinstance(raw, dict):
        return None
    try:
        box = UiBox(float(raw['x0']), float(raw['y0']),
                    float(raw['x1']), float(raw['y1']))
    except (KeyError, TypeError, ValueError):
        return None
    return box.normalized()


def format_ui_boxes_arg(boxes: list[UiBox] | tuple[UiBox, ...]) -> str:
    norm = normalize_ui_boxes(boxes)
    return ';'.join(f'{b.x0:.5f},{b.y0:.5f},{b.x1:.5f},{b.y1:.5f}' for b in norm)


def parse_ui_boxes_arg(text: str | None) -> list[UiBox]:
    if not text:
        return []
    out: list[UiBox] = []
    for part in str(text).split(';'):
        part = part.strip()
        if not part:
            continue
        nums = part.split(',')
        if len(nums) != 4:
            continue
        try:
            b = UiBox(float(nums[0]), float(nums[1]),
                      float(nums[2]), float(nums[3])).normalized()
        except ValueError:
            continue
        if b is not None:
            out.append(b)
    return out[:16]
