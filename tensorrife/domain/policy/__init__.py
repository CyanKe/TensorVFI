"""判定策略注册表。

新增一种判定方法只要两步：
1. 在本包里写一个类，实现 ``classify(gaps, opts) -> (hold, cut)``；
2. 在下面的 ``POLICIES`` 里登记一行。

建表代码 (`tensorrife/schedule_build.py`) 不需要知道具体是哪个策略。
"""

from __future__ import annotations

from typing import Iterable

from .adaptive import AdaptivePolicy
from .base import (
    CADENCE_RATIO,
    CAM_ACTIVE_THR,
    CAMERA_COMP,
    CHROMA_THR,
    FADE_DRIFT_THR,
    LOCAL_PEAK_THR,
    SHAKE_PROTECT_THR,
    STATIC_MIN_RUN,
    DetectionPolicy,
    Thresholds,
    apply_chroma_gate,
    classify_static_runs,
    compute_cam_moving_mask,
    detect_protected_active,
    detect_shake_protected,
    sharpen,
)
from .global_thr import GlobalThresholdPolicy

__all__ = [
    'CHROMA_THR',
    'LOCAL_PEAK_THR',
    'FADE_DRIFT_THR',
    'CADENCE_RATIO',
    'STATIC_MIN_RUN',
    'CAMERA_COMP',
    'SHAKE_PROTECT_THR',
    'CAM_ACTIVE_THR',
    'DetectionPolicy',
    'Thresholds',
    'apply_chroma_gate',
    'compute_cam_moving_mask',
    'detect_shake_protected',
    'detect_protected_active',
    'classify_static_runs',
    'sharpen',
    'POLICIES',
    'get_policy',
    'names',
]

POLICIES: dict[str, DetectionPolicy] = {
    AdaptivePolicy.name: AdaptivePolicy(),
    GlobalThresholdPolicy.name: GlobalThresholdPolicy(),
}


def get_policy(adaptive: bool) -> DetectionPolicy:
    """按 GUI 的「镜头自适应」开关选策略。"""
    return POLICIES['adaptive' if adaptive else 'global']


def names() -> Iterable[str]:
    return POLICIES.keys()
