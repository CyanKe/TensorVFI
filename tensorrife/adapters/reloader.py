"""开发/调优辅助：后端策略热重载与代码变更检测（不依赖 Qt）。

分层热更新边界：
* ``engine/*.py`` / ``kernels.cubin``：每次分析/渲染本身就是独立子进程，天然解耦，无需重启 GUI；
* ``tensorrife/domain/*``、``schedule_build``、``application/*``、``adapters/*``、``media``：
  无状态纯逻辑模块，可按拓扑依赖顺序毫秒级 ``importlib.reload`` 并立即重算当前调度表与曲线；
* ``tensorrife/ui/*``、``config.py``、``theme.py``、``main.py``：
  涉及 Qt 窗口实例与全局样式/配置定义，改动后应走原地热重启并自动恢复当前打开的视频。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from pathlib import Path
import sys

__all__ = [
    'BACKEND_MODULES',
    'ChangeSummary',
    'snapshot_mtimes',
    'detect_changes',
    'reload_backend',
]

# 严格按依赖自底向上排列，确保 reload 后上游模块拿到最新引用
BACKEND_MODULES: tuple[str, ...] = (
    'tensorrife.domain.timeline',
    'tensorrife.domain.media_types',
    'tensorrife.domain.gap',
    'tensorrife.domain.policy.base',
    'tensorrife.domain.policy.global_',
    'tensorrife.domain.policy.adaptive',
    'tensorrife.domain.policy',
    'tensorrife.domain.rate_cap',
    'tensorrife.domain.ui_mask',
    'tensorrife.domain.forensics',
    'tensorrife.domain.hybrid_route',
    'tensorrife.adapters.analyze_engine',
    'tensorrife.adapters.engines',
    'tensorrife.adapters.gimm',
    'tensorrife.adapters.drba',
    'tensorrife.media',
    'tensorrife.adapters.analysis_store',
    'tensorrife.schedule_build',
    'tensorrife.application.estimate',
    'tensorrife.application.render',
)

_UI_ROOT_FILES = frozenset({'config.py', 'theme.py', 'main.py'})


@dataclass(frozen=True)
class ChangeSummary:
    ui_changed: list[str] = field(default_factory=list)
    backend_changed: list[str] = field(default_factory=list)
    engine_changed: list[str] = field(default_factory=list)
    snapshot: dict[str, int] = field(default_factory=dict)

    @property
    def needs_restart(self) -> bool:
        return bool(self.ui_changed)

    @property
    def any_changed(self) -> bool:
        return bool(self.ui_changed or self.backend_changed or self.engine_changed)


def snapshot_mtimes(project_root: Path) -> dict[str, int]:
    """记录 ``tensorrife/`` 与 ``engine/`` 下源码文件的 mtime（纳秒）。"""
    snap: dict[str, int] = {}
    for sub in ('tensorrife', 'engine'):
        base = project_root / sub
        if not base.is_dir():
            continue
        for path in base.rglob('*.py'):
            if '__pycache__' in path.parts:
                continue
            try:
                rel = path.relative_to(project_root).as_posix()
                snap[rel] = path.stat().st_mtime_ns
            except OSError:
                continue
    return snap


def detect_changes(project_root: Path, baseline: dict[str, int]) -> ChangeSummary:
    """对比当前磁盘源码与基线快照，区分前端重启类 / 后端热重载类 / 引擎子进程类改动。"""
    current = snapshot_mtimes(project_root)
    ui_changed: list[str] = []
    backend_changed: list[str] = []
    engine_changed: list[str] = []

    all_keys = set(baseline) | set(current)
    for rel in sorted(all_keys):
        if baseline.get(rel) == current.get(rel):
            continue
        if rel.startswith('engine/'):
            engine_changed.append(rel)
        elif rel.startswith('tensorrife/ui/') or (
            rel.startswith('tensorrife/') and rel.count('/') == 1
            and rel.split('/', 1)[1] in _UI_ROOT_FILES
        ):
            ui_changed.append(rel)
        elif rel.startswith('tensorrife/'):
            backend_changed.append(rel)

    return ChangeSummary(
        ui_changed=ui_changed,
        backend_changed=backend_changed,
        engine_changed=engine_changed,
        snapshot=current,
    )


def reload_backend() -> list[str]:
    """按拓扑顺序热重载全部已加载的后端纯逻辑模块。"""
    importlib.invalidate_caches()
    reloaded: list[str] = []
    for mod_name in BACKEND_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            importlib.reload(mod)
            reloaded.append(mod_name)
    return reloaded
