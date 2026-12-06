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
                model=str(data['model']), height=int(data['height']),
                width=int(data['width']), dynamic=bool(data['dynamic']),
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
                      dynamic: bool = False, directory: Path | None = None) -> Path:
    if directory is not None:
        modulo = config.MODEL_MODULO.get(rife_model, 64)
        pw = (width + modulo - 1) // modulo * modulo
        ph = (height + modulo - 1) // modulo * modulo
        name = (f'rife_{rife_model}_dyn.engine' if dynamic
                else f'rife_{rife_model}_{pw}x{ph}.engine')
        return Path(directory) / name
    return config.engine_file(rife_model, width, height, dynamic)


def has_engine(model: str, width: int, height: int, dynamic: bool = False,
               directory: Path | None = None, *,
               hybrid_rife: str = '4.22_lite',
               hybrid_gimm: str = 'fast') -> bool:
    """引擎是否已经缓存（命中就不需要构建；GIMM/混合路由校验全部所需子引擎）。"""
    gimm_prof = config.gimm_profile_for(model, hybrid_gimm)
    rife_model = config.rife_backbone_for(model, hybrid_rife)
    if gimm_prof is not None:
        eff_prof = gimm_adapter.effective_profile(gimm_prof, width, height)
        if not gimm_adapter.engines_ready(eff_prof, directory):
            return False
    if rife_model is not None:
        path = _rife_engine_path(rife_model, width, height, dynamic, directory)
        if not (path.is_file() and path.stat().st_size > 1024):
            return False
    return (gimm_prof is not None) or (rife_model is not None)


def predict(model: str, width: int, height: int, dynamic: bool = False,
            directory: Path | None = None, *,
            hybrid_rife: str = '4.22_lite',
            hybrid_gimm: str = 'fast') -> BuildPrediction:
    """这一次要不要构建、以及**如果知道**要多久。

    只有两种情况给数字：已缓存（0 秒）、该形状有实测记录。
    其它情况返回 ``None``——构建时间由 tactic 搜索主导，同像素不同形状能差 25%，
    更大的形状反而更快（3840×2176 57.5 s vs 4096×2304 47.0 s），
    拿别的形状内插/外推没有意义，宁可不给。
    """
    if has_engine(model, width, height, dynamic, directory,
                  hybrid_rife=hybrid_rife, hybrid_gimm=hybrid_gimm):
        return BuildPrediction(0.0, True, '引擎已缓存（无需构建）')

    gimm_prof = config.gimm_profile_for(model, hybrid_gimm)
    rife_model = config.rife_backbone_for(model, hybrid_rife)
    missing: list[str] = []
    if rife_model is not None:
        rpath = _rife_engine_path(rife_model, width, height, dynamic, directory)
        if not (rpath.is_file() and rpath.stat().st_size > 1024):
            missing.append(rpath.name)
    if gimm_prof is not None:
        eff_prof = gimm_adapter.effective_profile(gimm_prof, width, height)
        missing.extend(gimm_adapter.missing_engines(eff_prof, directory))
    if gimm_prof is not None:
        return BuildPrediction(
            None, False,
            '首次需准备引擎：' + '、'.join(missing) + '（构建一次后永久复用）')

    known = records(directory)
    for record in known:
        if (record.model == model and record.dynamic == dynamic
                and record.height == height and record.width == width):
            how = ('实际耗时' if record.source == 'wall'
                   else 'trtexec 自报，实际约 +23 s')
            return BuildPrediction(record.seconds, True,
                                   f'{width}×{height} 有实测构建记录（{how}）')

    # 不知道就说不不知道；把历史值当"事实"列出来，但绝不据此推算
    same = sorted(r.seconds for r in known if r.model == model)
    history = ('；该模型历史实测 ' + ' / '.join(f'{s:.0f}s' for s in same)
               if same else '；该模型还没有任何构建记录')
    return BuildPrediction(None, False,
                           f'首次构建该形状，耗时未知{history}（不做外推）')
