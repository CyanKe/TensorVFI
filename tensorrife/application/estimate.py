"""耗时预估：按"所选模型 + 分辨率 + 是否开 DRBA"算，不再按已经下架的 4.25 折算。

## 现在怎么做

预估只依赖三样东西：

1. **要编码的原帧数**（`stats['keep']`）—— 每帧走"解码 → 编码"
2. **要生成的插值帧数**（`stats['insert']`）—— 每帧还要多跑一次 RIFE 推理
3. **模型与分辨率** —— 决定上面两个单价

```
秒数 ≈ 启动 + 原帧数 × 原帧单价 + 插帧数 × (插帧单价 + DRBA 增量)
```

单价在 1080p / 1440p 各实测一次，中间按像素数线性插值，两端按同斜率外推。

## 标定数据（2026-11-23，RTX 5070 Ti Laptop）

| 项目 | 1080p | 1440p |
|---|---|---|
| 原帧（解码+NVENC，与模型无关） | 2.83 ms | 7.00 ms |
| 插值 · 4.17_lite | 10.97 ms | 17.34 ms |
| 插值 · 4.22_lite | 13.00 ms | 20.73 ms |
| 插值 · 4.26_heavy | 18.94 ms | 31.07 ms |
| DRBA 增量（每张插值帧） | 3.56 ms | 4.92 ms |

测法：同一段素材，分别用 ratio 1.0（只有原帧）与 ratio 2.0（60 原 + 59 插）跑，
从引擎自己的 `GPU pipeline: … N original + M interpolated …` 行反解两个单价。

## 不算在内的东西

* **首次构建 TensorRT 引擎**（60 秒~3 分钟）—— 只在某个「模型 × 分辨率」第一次用到时发生
* **阈值带来的判定变化**会算进去：阈值改 → 保持帧数变 → keep/insert 变 → 预估跟着变（见下）

> 阈值与预估的关系容易反直觉：去重模式下插值帧数是"填满时间轴的剩余槽位"，
> 所以**判定重复越多，插值帧越多、总时间反而更长**（插帧比原帧贵 4~5 倍）。
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ['COSTS', 'DRBA_COST', 'STARTUP_SECONDS', 'estimate_seconds', 'explain']

# 参考分辨率：1080p 与 1440p 各一组实测值
_M1080 = 1920 * 1080 / 1e6      # 2.0736 Mpx
_M1440 = 2560 * 1440 / 1e6      # 3.6864 Mpx

STARTUP_SECONDS = 2.5           # 引擎加载 + 进程启动（不含首次构建）


@dataclass(frozen=True)
class FrameCost:
    """某模型在 1080p / 1440p 下每张插值帧的耗时（毫秒）。"""

    interp_1080: float
    interp_1440: float


# 只保留当前 GUI 里可选的纯 RIFE 三档（Pareto 前沿上的三个）
COSTS: dict[str, FrameCost] = {
    '4.17_lite': FrameCost(10.97, 17.34),
    '4.22_lite': FrameCost(13.00, 20.73),
    '4.26_heavy': FrameCost(18.94, 31.07),
}

# GIMM-VFI-R-P 模块化纯 TRT FP16 单价：fixed_ms（锚定 Head+Core）+ per_mpx（动态 Combine + 色彩/编码）
# 标定源：RTX 5070 Ti 4K (8.294 Mpx) Fast=69.2ms (33.8+35.4), Quality=179.4ms (140.7+38.7)
GIMM_COSTS: dict[str, tuple[float, float]] = {
    'fast': (33.8, 4.27),
    'quality': (140.7, 4.67),
}
DEFAULT_HYBRID_GIMM_RATIO = 0.20       # 无分析路由数据时按 20% 高危帧兜底估算

DRBA_COST = FrameCost(3.56, 4.92)      # 每张插值帧的光流引擎开销
ORIGINAL_COST = FrameCost(2.83, 7.00)  # 原帧：只解码+编码，与模型无关

DEFAULT_MODEL = '4.22_lite'            # 未知模型时按它估（中间档，不夸大也不乐观）


def _mpx(width: int, height: int) -> float:
    return max(1, width * height) / 1e6


def _scale(cost: FrameCost, width: int, height: int) -> float:
    """在 1080p / 1440p 两个实测点之间线性插值，两端同斜率外推。"""
    mpx = _mpx(width, height)
    slope = (cost.interp_1440 - cost.interp_1080) / (_M1440 - _M1080)
    return max(0.2, cost.interp_1080 + (mpx - _M1080) * slope)


def _gimm_unit_ms(profile: str, width: int, height: int) -> float:
    prof = 'quality' if profile == 'quality' else 'fast'
    if prof == 'quality' and (width < 960 or height < 544):
        prof = 'fast'
    fixed_ms, per_mpx = GIMM_COSTS[prof]
    return fixed_ms + per_mpx * _mpx(width, height)


def _cost_for(model: str) -> FrameCost:
    return COSTS.get(model, COSTS[DEFAULT_MODEL])


def _interp_unit_ms(model: str, width: int, height: int, *,
                    drba: bool = False,
                    hybrid_rife: str = DEFAULT_MODEL,
                    hybrid_gimm: str = 'fast',
                    gimm_ratio: float | None = None) -> tuple[float, float]:
    """返回 (每张插值帧综合耗时 ms, 其中 DRBA 增量 ms)。"""
    drba_ms = _scale(DRBA_COST, width, height) if drba else 0.0
    if model in ('gimm_fast', 'gimm_quality'):
        prof = 'quality' if model == 'gimm_quality' else 'fast'
        return _gimm_unit_ms(prof, width, height), 0.0
    if model == 'hybrid':
        rife_ms = _scale(_cost_for(hybrid_rife), width, height)
        gimm_ms = _gimm_unit_ms(hybrid_gimm, width, height)
        ratio = (DEFAULT_HYBRID_GIMM_RATIO if gimm_ratio is None
                 else min(1.0, max(0.0, float(gimm_ratio))))
        # DRBA 仅作用在 RIFE 帧上
        eff_drba = drba_ms * (1.0 - ratio)
        return (1.0 - ratio) * rife_ms + ratio * gimm_ms + eff_drba, eff_drba
    return _scale(_cost_for(model), width, height) + drba_ms, drba_ms


def estimate_seconds(stats: dict, width: int, height: int,
                     model: str = DEFAULT_MODEL, *,
                     drba: bool = False,
                     startup: float | None = None,
                     hybrid_rife: str = DEFAULT_MODEL,
                     hybrid_gimm: str = 'fast',
                     gimm_ratio: float | None = None) -> float:
    """按实测单价估算一次补帧要多久（秒）。

    ``stats`` 需要 ``keep``（原帧数）与 ``insert``（插值帧数），
    两者都来自调度表，所以**阈值一改，预估就会跟着改**。
    """
    keep = max(0, int(stats.get('keep', 0)))
    insert = max(0, int(stats.get('insert', 0)))
    unit_interp, _ = _interp_unit_ms(
        model, width, height, drba=drba,
        hybrid_rife=hybrid_rife, hybrid_gimm=hybrid_gimm,
        gimm_ratio=gimm_ratio)
    unit_original = _scale(ORIGINAL_COST, width, height)
    lead = STARTUP_SECONDS if startup is None else float(startup)
    return lead + (keep * unit_original + insert * unit_interp) / 1000.0


def explain(stats: dict, width: int, height: int,
            model: str = DEFAULT_MODEL, *, drba: bool = False,
            startup: float | None = None, note: str = '',
            hybrid_rife: str = DEFAULT_MODEL,
            hybrid_gimm: str = 'fast',
            gimm_ratio: float | None = None) -> str:
    """把预估拆开写成人话，给界面的 tooltip / 日志用。"""
    keep = max(0, int(stats.get('keep', 0)))
    insert = max(0, int(stats.get('insert', 0)))
    unit_interp, drba_unit = _interp_unit_ms(
        model, width, height, drba=drba,
        hybrid_rife=hybrid_rife, hybrid_gimm=hybrid_gimm,
        gimm_ratio=gimm_ratio)
    unit_original = _scale(ORIGINAL_COST, width, height)
    lead = STARTUP_SECONDS if startup is None else float(startup)
    total = estimate_seconds(
        stats, width, height, model, drba=drba, startup=lead,
        hybrid_rife=hybrid_rife, hybrid_gimm=hybrid_gimm,
        gimm_ratio=gimm_ratio)
    if model == 'hybrid':
        pct = int(round((DEFAULT_HYBRID_GIMM_RATIO if gimm_ratio is None else gimm_ratio) * 100))
        tag = f'hybrid({hybrid_rife}+GIMM-{hybrid_gimm}, GIMM约{pct}%)'
    else:
        tag = model
    parts = [
        f'{width}×{height} · {tag}' + (' + DRBA' if (drba and drba_unit > 0) else ''),
        f'原帧 {keep} × {unit_original:.2f} ms',
        f'插值 {insert} × {unit_interp:.2f} ms'
        + (f'（含 DRBA {drba_unit:.2f}）' if drba_unit > 0 else ''),
        (f'启动 {lead:.1f} s' + (f'（{note}）' if note else '')),
        f'合计 {total:.1f} s',
    ]
    return ' · '.join(parts)
