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

from ..adapters import rife as rife_adapter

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


# 全动态拆分 FP16 RIFE 实测单价（RTX 5070 Ti Laptop，scale=1.0 下 1080p / 1440p 每插值帧 ms）
COSTS: dict[str, FrameCost] = {
    '4.17_lite': FrameCost(6.79, 12.20),
    '4.22_lite': FrameCost(7.07, 13.01),
    '4.26_heavy': FrameCost(11.80, 19.74),
}

# GIMM-VFI-R-P 全动态 O(N) 纯 TRT FP16 单价：fixed_ms（Head+Core）+ per_mpx（融合 Warp+SlimComb + 色彩/编码）
# 标定源：RTX 5070 Ti 4K (8.294 Mpx) Fast=51.1ms 推理 / ~61ms 端到端, Quality=167.1ms 推理 / ~177ms 端到端
GIMM_COSTS: dict[str, tuple[float, float]] = {
    'fast': (31.5, 3.55),
    'quality': (146.5, 3.65),
}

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
    if prof == 'quality' and width > 0 and height > 0 and (width * height) < (960 * 540):
        prof = 'fast'
    fixed_ms, per_mpx = GIMM_COSTS[prof]
    return fixed_ms + per_mpx * _mpx(width, height)


def _cost_for(model: str) -> FrameCost:
    return COSTS.get(model, COSTS[DEFAULT_MODEL])


def _single_model_ms(model: str, width: int, height: int, *,
                     drba: bool = False,
                     rife_scale: str | float = 'auto') -> tuple[float, float]:
    """返回单个模型的 (每张插值帧耗时 ms, 其中 DRBA 增量 ms)。"""
    if model in ('gimm_fast', 'gimm_quality'):
        prof = 'quality' if model == 'gimm_quality' else 'fast'
        return _gimm_unit_ms(prof, width, height), 0.0
    base_ms = _scale(_cost_for(model), width, height)
    if width > 0 and height > 0:
        eff_model = model if model in COSTS else DEFAULT_MODEL
        spec = rife_adapter.spec_for(eff_model)
        w_pad = ((int(width) + spec.modulo - 1) // spec.modulo) * spec.modulo
        h_pad = ((int(height) + spec.modulo - 1) // spec.modulo) * spec.modulo
        w_f, h_f = rife_adapter.compute_rife_work_dims(width, height, rife_scale, eff_model)
        ratio = min(1.0, float(w_f * h_f) / max(1.0, float(w_pad * h_pad)))
        if ratio < 0.999:
            # 神经网络前向按工作像素等比下降，末级全分辨率 Warp + YUV/NVENC 保留约 20% 固定下界
            base_ms = base_ms * (0.20 + 0.80 * ratio)
    drba_ms = _scale(DRBA_COST, width, height) if drba else 0.0
    return base_ms + drba_ms, drba_ms


def _interp_unit_ms(model: str, width: int, height: int, *,
                    drba: bool = False,
                    model_counts: dict[str, int] | None = None,
                    rife_scale: str | float = 'auto') -> tuple[float, float]:
    """返回 (每张插值帧综合耗时 ms, 其中 DRBA 增量 ms)。"""
    if model_counts:
        total = sum(max(0, int(c)) for c in model_counts.values())
        if total > 0:
            weighted_ms = 0.0
            weighted_drba = 0.0
            for m, cnt in model_counts.items():
                n = max(0, int(cnt))
                if n <= 0:
                    continue
                u, d = _single_model_ms(
                    m or model, width, height, drba=drba, rife_scale=rife_scale)
                weighted_ms += u * n
                weighted_drba += d * n
            return weighted_ms / total, weighted_drba / total
    return _single_model_ms(model, width, height, drba=drba, rife_scale=rife_scale)


def estimate_seconds(stats: dict, width: int, height: int,
                     model: str = DEFAULT_MODEL, *,
                     drba: bool = False,
                     startup: float | None = None,
                     model_counts: dict[str, int] | None = None,
                     rife_scale: str | float = 'auto') -> float:
    """按实测单价估算一次补帧要多久（秒）。

    ``stats`` 需要 ``keep``（原帧数）与 ``insert``（插值帧数），
    可选 ``model_counts`` 按各模型插值帧数加权计算多模型区间混用耗时，
    可选 ``rife_scale`` 按光流工作像素比例折算 RIFE 推理耗时。
    """
    keep = max(0, int(stats.get('keep', 0)))
    insert = max(0, int(stats.get('insert', 0)))
    unit_interp, _ = _interp_unit_ms(
        model, width, height, drba=drba, model_counts=model_counts,
        rife_scale=rife_scale)
    unit_original = _scale(ORIGINAL_COST, width, height)
    lead = STARTUP_SECONDS if startup is None else float(startup)
    return lead + (keep * unit_original + insert * unit_interp) / 1000.0


def explain(stats: dict, width: int, height: int,
            model: str = DEFAULT_MODEL, *, drba: bool = False,
            startup: float | None = None, note: str = '',
            model_counts: dict[str, int] | None = None,
            rife_scale: str | float = 'auto') -> str:
    """把预估拆开写成人话，给界面的 tooltip / 日志用。"""
    keep = max(0, int(stats.get('keep', 0)))
    insert = max(0, int(stats.get('insert', 0)))
    unit_interp, drba_unit = _interp_unit_ms(
        model, width, height, drba=drba, model_counts=model_counts,
        rife_scale=rife_scale)
    unit_original = _scale(ORIGINAL_COST, width, height)
    lead = STARTUP_SECONDS if startup is None else float(startup)
    total = estimate_seconds(
        stats, width, height, model, drba=drba, startup=lead,
        model_counts=model_counts, rife_scale=rife_scale)
    if model_counts and len([k for k, v in model_counts.items() if v > 0]) > 1:
        tag = '+'.join(f'{m}({c})' for m, c in model_counts.items() if c > 0)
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
