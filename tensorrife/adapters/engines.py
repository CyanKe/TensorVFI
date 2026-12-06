"""TensorRT 引擎缓存与**构建耗时**：能测就测，测不到才估。

## 能精确测量吗？

能，而且是现成的：trtexec 每次构建都会在日志里写

    Engine generation completed in 32.6995 seconds

`_build_engine` 把这份日志落在 `cache/zero_copy/<engine>.build.log`，
所以**历史构建时间一直是可查的**，本模块只是把它解析出来。

## 能精准预测吗？

不能，只到"量级"。同一模型、同一像素数、不同朝向的两个形状实测差 25%：

| 模型 | 形状 | 像素 | 构建 |
| --- | --- | --- | --- |
| 4.26_heavy | 1088×1920 | 2.09 M | 36.5 s |
| 4.26_heavy | 1920×1088 | 2.09 M | 45.5 s |

更反直觉的：4.22_lite 的 3840×2176（8.36 Mpx）用了 **57.5 s**，
而更大的 4096×2304（9.44 Mpx）只用 **47.0 s**。原因是构建时间由
**tactic 搜索**主导（TRT 在候选 kernel 里试跑择优），搜索空间随
版本 / GPU / 层形状变化，不随像素单调增长。

所以本模块的策略是：

1. **该形状有实测记录** → 直接用那个数（精确）
2. 没有 → **不给数字**（``seconds=None``）。历史值只作为事实列出，不做内插/外推

而且这部分成本**只发生一次**：引擎命名是确定的，第二次运行就是 0。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .. import config
from . import gimm as gimm_adapter
from . import rife as rife_adapter

__all__ = ['BuildRecord', 'BuildPrediction', 'records', 'has_engine', 'predict',
           'parse_log']

TIME_RE = re.compile(r'Engine generation completed in ([\d.]+) seconds')
SHAPE_RE = re.compile(r'--shapes=input:1x11x(\d+)x(\d+)')
OPT_RE = re.compile(r'--optShapes=input:1x11x(\d+)x(\d+)')
MIN_RE = re.compile(r'--minShapes=input:1x11x(\d+)x(\d+)')

@dataclass(frozen=True)
class BuildRecord:
    model: str
    height: int
    width: int
    dynamic: bool
    seconds: float
    source: str = ''


@dataclass(frozen=True)
class BuildPrediction:
    """``seconds`` 为 None 表示「不知道，也不猜」。"""

    seconds: float | None
    confident: bool          # True 表示这个形状有实测值（或已缓存）
    detail: str


def model_from_name(name: str) -> str | None:
    """`rife_4.22_lite_1920x1088.engine` / `rife_4.22_lite_dyn.engine` → 模型名。"""
    stem = name.split('.engine')[0]
    if not stem.startswith('rife_'):
        return None
    rest = stem[len('rife_'):]
    if rest.endswith('_dyn'):
        return rest[:-len('_dyn')] or None
    model, _, _size = rest.rpartition('_')
    return model or None


def parse_log(text: str, name: str = '') -> BuildRecord | None:
    """从 trtexec 日志里读出「构建耗时 + 形状」。"""
    seconds = TIME_RE.findall(text)
    if not seconds:
        return None
    try:
        value = float(seconds[-1])
    except ValueError:
        return None
    match = SHAPE_RE.search(text) or OPT_RE.search(text)
    height = width = 0
    if match:
        height, width = int(match.group(1)), int(match.group(2))
    model = model_from_name(name) or '?'
    return BuildRecord(model=model, height=height, width=width,
                       dynamic=bool(MIN_RE.search(text)), seconds=value,
                       source=name)


def records(directory: Path | None = None) -> list[BuildRecord]:
    """历史构建记录，**优先取实际耗时**（``*.build.time``），日志只作兜底。

    trtexec 自报的 ``Engine generation completed in X seconds`` 只统计引擎生成，
    不含它自己的启动与 ONNX 解析——实测比用户实际等待的时间少约 23 s。
    所以新构建会额外写一份 ``*.build.time``，这里优先用它。
    """
    import json

    folder = Path(directory or config.ENGINE_DIR)
    out: list[BuildRecord] = []
    seen: set[tuple] = set()

    for stats in sorted(folder.glob('*.build.time')):
        try:
            data = json.loads(stats.read_text(encoding='utf-8'))
            record = BuildRecord(
                model=str(data['model']), height=int(data.get('height', 0)),
                width=int(data.get('width', 0)), dynamic=bool(data.get('dynamic', True)),
                seconds=float(data['wall_seconds']), source='wall')
        except (OSError, ValueError, KeyError):
            continue
        out.append(record)
        seen.add((record.model, record.width, record.height, record.dynamic))

    for log in sorted(folder.glob('*.build.log')):
        try:
            text = log.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        record = parse_log(text, log.name[:-len('.build.log')])
        if record is None:
            continue
        key = (record.model, record.width, record.height, record.dynamic)
        if key in seen:
            continue                       # 已有实际耗时，日志里的自报值不再用
        out.append(record)
    return out


def _rife_engine_path(rife_model: str, width: int, height: int,
                      dynamic: bool = False, directory: Path | None = None, *,
                      modulo: int | None = None) -> Path:
    mod = int(modulo) if modulo else config.MODEL_MODULO.get(rife_model, 64)
    if directory is not None:
        pw = (width + mod - 1) // mod * mod
        ph = (height + mod - 1) // mod * mod
        name = (f'rife_{rife_model}_dyn.engine' if dynamic
                else f'rife_{rife_model}_{pw}x{ph}.engine')
        return Path(directory) / name
    return config.engine_file(rife_model, width, height, dynamic, modulo=mod)


def _distinct_models(model: str, extra_models: tuple[str, ...] | list[str] = ()) -> list[str]:
    out: list[str] = []
    for m in (model, *extra_models):
        if m and m not in out:
            out.append(m)
    return out


def has_engine(model: str, width: int, height: int, dynamic: bool = True,
               directory: Path | None = None, *,
               extra_models: tuple[str, ...] | list[str] = ()) -> bool:
    """引擎是否已经缓存（命中就不需要构建；校验全局与手动区间涉及的全部动态子引擎）。"""
    del dynamic
    models = _distinct_models(model, extra_models)
    if not models:
        return False
    checked_any = False
    for m in models:
        gimm_prof = config.gimm_profile_for(m)
        rife_model = config.rife_backbone_for(m)
        if gimm_prof is not None:
            checked_any = True
            eff_prof = gimm_adapter.effective_profile(gimm_prof, width, height)
            if not gimm_adapter.engines_ready(eff_prof, directory):
                return False
        if rife_model is not None:
            checked_any = True
            if not rife_adapter.engines_ready(rife_model, directory):
                return False
    return checked_any


def predict(model: str, width: int, height: int, dynamic: bool = True,
            directory: Path | None = None, *,
            extra_models: tuple[str, ...] | list[str] = ()) -> BuildPrediction:
    """这一次要不要构建、以及缺失哪些动态子引擎。

    RIFE 与 GIMM 均已全面切换为双 Profile / O(N) 全动态 FP16 引擎组，
    单个模型构建一次后跨任意分辨率与纵横比永久复用。
    """
    if has_engine(model, width, height, dynamic, directory, extra_models=extra_models):
        return BuildPrediction(0.0, True, '全动态引擎已缓存（跨分辨率复用，无需构建）')

    models = _distinct_models(model, extra_models)
    missing: list[str] = []
    for m in models:
        rife_model = config.rife_backbone_for(m)
        if rife_model is not None:
            missing.extend(rife_adapter.missing_engines(rife_model, directory))
        gimm_prof = config.gimm_profile_for(m)
        if gimm_prof is not None:
            eff_prof = gimm_adapter.effective_profile(gimm_prof, width, height)
            missing.extend(gimm_adapter.missing_engines(eff_prof, directory))
    if missing:
        return BuildPrediction(
            None, False,
            '首次需准备全动态引擎：' + '、'.join(dict.fromkeys(missing)) + '（构建一次后跨分辨率永久复用）')

    return BuildPrediction(None, False, f'未知模型 {model}：没有可用引擎缓存')
