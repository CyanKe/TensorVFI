"""全动态拆分 RIFE 管线规格、工作分辨率计算与引擎缓存管理（不依赖 Qt / PyTorch / TensorRT）。

每个 RIFE 模型（4.17_lite / 4.22_lite / 4.26_heavy）按 encode + block0..blockN 拆分为
双 Profile（横屏 + 竖屏）FP16-I/O 动态 TensorRT 引擎组，单组引擎原生覆盖任意分辨率与
任意纵横比，并支持连续光流缩放（rife_scale）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from .. import config

__all__ = [
    'MODELS',
    'RifeSpec',
    'RIFE_SPECS',
    'SCALE_PRESETS',
    'MIN_SCALE',
    'MAX_SCALE',
    'AUTO_4K_AREA',
    'MIN_WORK_DIM',
    'MAX_WORK_LONG',
    'MAX_WORK_SHORT',
    'normalize_model',
    'spec_for',
    'normalize_rife_scale',
    'resolve_rife_scale',
    'compute_rife_work_dims',
    'source_onnx_path',
    'engine_names',
    'split_onnx_names',
    'engine_paths',
    'split_onnx_paths',
    'engines_ready',
    'missing_engines',
]

MODELS: tuple[str, ...] = ('4.17_lite', '4.22_lite', '4.26_heavy')
SCALE_PRESETS: tuple[str, ...] = ('auto', '1.0', '0.75', '0.5', '0.25')
MIN_SCALE = 0.25
MAX_SCALE = 1.0
# 4K+（按像素面积判定，横竖屏严格对称）：>= 3200×1800 自动取 0.5，<= 2K 取 1.0
AUTO_4K_AREA = 3200 * 1800

MIN_WORK_DIM = 128
MAX_WORK_LONG = 4096
MAX_WORK_SHORT = 2304
MIN_ENGINE_BYTES = 1024


@dataclass(frozen=True)
class RifeSpec:
    """单个 RIFE 模型的结构参数。"""

    name: str
    c_enc: int
    c_feat: int
    scales: tuple[int, ...]
    modulo: int
    prune_all_blocks: bool
    onnx_filename: str

    @property
    def n_blocks(self) -> int:
        return len(self.scales)

    @property
    def roles(self) -> tuple[str, ...]:
        return ('enc',) + tuple(f'b{i}' for i in range(self.n_blocks))

    @property
    def b0_in_channels(self) -> int:
        # [img0(3), img1(3), f0(c_enc), f1(c_enc), t(1)]
        return 6 + 2 * self.c_enc + 1

    @property
    def b_mid_in_channels(self) -> int:
        # [w_img0(3), w_img1(3), w_f0(c_enc), w_f1(c_enc), t(1), mask(1), feat(c_feat), flow(4)]
        return 12 + 2 * self.c_enc + self.c_feat

    def block_in_channels(self, idx: int) -> int:
        return self.b0_in_channels if idx == 0 else self.b_mid_in_channels

    def should_prune_block(self, idx: int) -> bool:
        """是否裁剪该块末层 lastconv.0 死通道至 5 输出通道（df[4] + mask[1]）。"""
        return self.prune_all_blocks or (idx == self.n_blocks - 1)

    def block_out_channels(self, idx: int) -> int:
        return 5 if self.should_prune_block(idx) else (5 + self.c_feat)


RIFE_SPECS: dict[str, RifeSpec] = {
    '4.17_lite': RifeSpec(
        name='4.17_lite',
        c_enc=4,
        c_feat=0,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=True,
        onnx_filename='rife_v4.17_lite.onnx',
    ),
    '4.22_lite': RifeSpec(
        name='4.22_lite',
        c_enc=4,
        c_feat=8,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=False,
        onnx_filename='rife_v4.22_lite.onnx',
    ),
    '4.26_heavy': RifeSpec(
        name='4.26_heavy',
        c_enc=16,
        c_feat=8,
        scales=(16, 8, 4, 2, 1),
        modulo=64,
        prune_all_blocks=False,
        onnx_filename='rife_v4.26_heavy.onnx',
    ),
}


def normalize_model(model: str | None) -> str:
    val = str(model or '4.22_lite').strip()
    return val if val in RIFE_SPECS else '4.22_lite'


def spec_for(model: str | None) -> RifeSpec:
    return RIFE_SPECS[normalize_model(model)]


def normalize_rife_scale(value: str | float | int | None) -> str:
    """将用户输入/配置中的 rife_scale 归一化为 `'auto'` 或 `[0.25, 1.0]` 字符串。"""
    if value is None:
        return 'auto'
    if isinstance(value, str):
        s = value.strip().lower()
        if not s or s == 'auto':
            return 'auto'
        try:
            num = float(s)
        except ValueError:
            return 'auto'
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 'auto'
    if not math.isfinite(num):
        return '1.0'
    num = max(MIN_SCALE, min(MAX_SCALE, num))
    for preset in (1.0, 0.75, 0.5, 0.25):
        if abs(num - preset) < 1e-6:
            return str(preset)
    return f'{num:.3f}'.rstrip('0').rstrip('.')


def resolve_rife_scale(
    width: int,
    height: int,
    scale: str | float | int | None = 'auto',
) -> float:
    """解析给定分辨率下的实际光流缩放倍率（横竖屏按面积严格对称）。"""
    norm = normalize_rife_scale(scale)
    if norm == 'auto':
        w, h = int(width), int(height)
        if w > 0 and h > 0 and w * h >= AUTO_4K_AREA:
            return 0.5
        return 1.0
    return float(norm)


def compute_rife_work_dims(
    width: int,
    height: int,
    scale: str | float | int | None = 'auto',
    model: str = '4.22_lite',
) -> tuple[int, int]:
    """计算 RIFE 内部光流工作分辨率 `(wf, hf)`。

    不变量保证：
    1. modulo 对齐：`wf % mod == 0` 且 `hf % mod == 0`（4.17/4.22 为 32，4.26 为 64）；
    2. 边界安全：`wf, hf >= 128`，且落在双 Profile 动态引擎范围（横屏 <= 4096×2304，
       竖屏 <= 2304×4096，方形 <= 2304×2304）；
    3. 转置对称：`compute_rife_work_dims(h, w, s, m) == (hf, wf)` 对任意正整数成立；
    4. 无缩放零误差：当 `scale == 1.0` 且补齐分辨率在 Profile 范围内时，`(wf, hf) == (w_pad, h_pad)`。
    """
    spec = spec_for(model)
    mod = spec.modulo
    lo = ((MIN_WORK_DIM + mod - 1) // mod) * mod

    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        return (1920, 1088)

    w_pad = ((w + mod - 1) // mod) * mod
    h_pad = ((h + mod - 1) // mod) * mod
    s = resolve_rife_scale(w, h, scale)

    if w_pad > h_pad:
        cap_w = (MAX_WORK_LONG // mod) * mod
        cap_h = (MAX_WORK_SHORT // mod) * mod
    elif h_pad > w_pad:
        cap_w = (MAX_WORK_SHORT // mod) * mod
        cap_h = (MAX_WORK_LONG // mod) * mod
    else:
        cap_w = cap_h = (MAX_WORK_SHORT // mod) * mod

    def _axis(pad_dim: int, cap_dim: int) -> int:
        raw = int(round((pad_dim * s) / mod)) * mod
        upper = max(lo, min(pad_dim, cap_dim))
        return max(lo, min(upper, raw))

    return _axis(w_pad, cap_w), _axis(h_pad, cap_h)


def source_onnx_path(model: str, cfg: dict | None = None) -> Path:
    spec = spec_for(model)
    return (
        config.assets_root(cfg)
        / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'models' / 'rife'
        / spec.onnx_filename
    )


def engine_names(model: str) -> dict[str, str]:
    spec = spec_for(model)
    return {role: f'rife_{spec.name}_{role}_dyn_fp16.engine' for role in spec.roles}


def split_onnx_names(model: str) -> dict[str, str]:
    spec = spec_for(model)
    return {role: f'rife_{spec.name}_{role}_dyn.onnx' for role in spec.roles}


def engine_paths(model: str, directory: Path | None = None) -> dict[str, Path]:
    folder = Path(directory) if directory is not None else config.ENGINE_DIR
    return {role: folder / name for role, name in engine_names(model).items()}


def split_onnx_paths(model: str, directory: Path | None = None) -> dict[str, Path]:
    folder = Path(directory) if directory is not None else (config.ENGINE_DIR / 'rife_split')
    return {role: folder / name for role, name in split_onnx_names(model).items()}


def missing_engines(model: str, directory: Path | None = None) -> list[str]:
    paths = engine_paths(model, directory)
    return [
        p.name for p in paths.values()
        if not (p.is_file() and p.stat().st_size > MIN_ENGINE_BYTES)
    ]


def engines_ready(model: str, directory: Path | None = None) -> bool:
    return not missing_engines(model, directory)
