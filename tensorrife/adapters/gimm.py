"""GIMM-VFI-R-P 全动态 O(N) 纯 TensorRT 资产与分辨率管理（不依赖 Qt / PyTorch）。

核心资产（6 个通用动态 FP16 引擎，Fast / Quality / 横屏 / 竖屏 / 超宽屏完全共用，零重复构建）：
* `gimm_raft_enc_dyn_fp16.engine`  ：RAFT 特征/上下文编码 + 提升到 Head 端的 AMT upsample
* `gimm_raft_upd_dyn_fp16.engine`  ：RAFT GRU 迭代更新（配合 CUDA O(N) 局部相关核，零 4D 矩阵）
* `gimm_head_post_dyn_fp16.engine` ：8× 凸上采样 + 光流归一化 + splat 权重 + cnn_encoder
* `gimm_core_a_dyn_fp16.engine`    ：res_conv + HypoNet + AMT Init Decoder
* `gimm_core_b_dyn_fp16.engine`    ：AMT Update4 + AMT Final Decoder
* `gimm_comb_slim_dyn_fp16.engine` ：末级 7×7 融合卷积（消费融合 CUDA Warp 核直接产出的 FP16 warps）

内部工作分辨率由 `compute_work_dims(width, height, profile)` 按像素预算等比例缩放并对齐到 64
（下限 128、上限 1920），保证 4 级相关金字塔零截断、零除零，且严格满足转置对称性。
"""

from __future__ import annotations

import math
from pathlib import Path

from .. import config

__all__ = [
    'PROFILES',
    'PROFILE_DIMS',
    'PROFILE_BUDGETS',
    'WORK_ALIGN',
    'MIN_WORK_DIM',
    'MAX_WORK_DIM',
    'QUALITY_MIN_AREA',
    'ENGINE_ROLES',
    'COMBINE_ENGINE_NAME',
    'COMBINE_ONNX_NAME',
    'normalize_profile',
    'profile_dims',
    'compute_work_dims',
    'effective_profile',
    'default_onnx_dirs',
    'engine_names',
    'onnx_names',
    'engine_paths',
    'find_onnx',
    'find_prebuilt_engine',
    'engines_ready',
    'missing_engines',
    'missing_onnx',
    'available',
    'status',
]

PROFILES = ('fast', 'quality')
WORK_ALIGN = 64
MIN_WORK_DIM = 128
MAX_WORK_DIM = 1280
# Quality 档最低输入像素面积（960×540 = 518,400，横屏/竖屏/超宽屏一视同仁，修复 CE-G4）
QUALITY_MIN_AREA = 960 * 540

# 按像素预算划档（严格等比例缩放，横竖屏与超宽屏无各向异性拉伸，修复 CE-G1/CE-G5）
PROFILE_BUDGETS: dict[str, int] = {
    'fast': 448 * 256,      # ~0.115 Mpx（16:9 -> 448×256，9:16 -> 256×448）
    'quality': 960 * 512,   # ~0.492 Mpx（16:9 -> 960×512，9:16 -> 512×960）
}
# 默认 16:9 展示尺寸（兼容旧调用方）
PROFILE_DIMS: dict[str, tuple[int, int]] = {
    'fast': (448, 256),
    'quality': (960, 512),
}

ENGINE_ROLES = ('raft_enc', 'raft_upd', 'head_post', 'core_a', 'core_b', 'combine')
_ROLE_STEMS: dict[str, str] = {
    'raft_enc': 'gimm_raft_enc_dyn',
    'raft_upd': 'gimm_raft_upd_dyn',
    'head_post': 'gimm_head_post_dyn',
    'core_a': 'gimm_core_a_dyn',
    'core_b': 'gimm_core_b_dyn',
    'combine': 'gimm_comb_slim_dyn',
}
COMBINE_ONNX_NAME = f"{_ROLE_STEMS['combine']}.onnx"
COMBINE_ENGINE_NAME = f"{_ROLE_STEMS['combine']}_fp16.engine"
MIN_ENGINE_BYTES = 1024


def normalize_profile(profile: str | None) -> str:
    val = str(profile or 'fast').strip().lower()
    return val if val in PROFILE_BUDGETS else 'fast'


def profile_dims(profile: str) -> tuple[int, int]:
    return PROFILE_DIMS[normalize_profile(profile)]


def compute_work_dims(
    width: int,
    height: int,
    profile: str = 'fast',
    *,
    align: int = WORK_ALIGN,
    min_dim: int = MIN_WORK_DIM,
    max_dim: int = MAX_WORK_DIM,
) -> tuple[int, int]:
    """按像素预算等比例计算内部光流工作分辨率 `(w_ds, h_ds)`。

    不变量保证：
    1. 64 对齐：`w_ds % align == 0` 且 `h_ds % align == 0`（4 级 2× 池化无奇数截断）；
    2. 边界安全：`min_dim <= w_ds, h_ds <= max_dim`（第 3 级金字塔尺寸 >= 2，永不除零）；
    3. 严守降采样：当输入两维均 >= `min_dim` 时，`w_ds * h_ds <= max(min_dim**2, width * height)`；
    4. 转置对称：`compute_work_dims(h, w, p) == (h_ds, w_ds)` 对任意正整数 `(w, h)` 成立。
    """
    prof = normalize_profile(profile)
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        return PROFILE_DIMS[prof]

    step = max(64, int(align))
    lo = max(128, ((int(min_dim) + step - 1) // step) * step)
    hi = max(lo, (int(max_dim) // step) * step)
    budget = PROFILE_BUDGETS[prof]
    area = float(w) * float(h)
    scale = min(1.0, math.sqrt(float(budget) / area))
    rw = float(w) * scale
    rh = float(h) * scale

    # 若源分辨率在某一维本身较大，上界不超过源尺寸向下对齐（同时不低于 lo）
    cap_w = min(hi, max(lo, (w // step) * step))
    cap_h = min(hi, max(lo, (h // step) * step))

    def _cands(val: float, cap: int) -> tuple[int, ...]:
        f = max(lo, min(cap, int(math.floor(val / step)) * step))
        c = max(lo, min(cap, int(math.ceil(val / step)) * step))
        return (f,) if f == c else (f, c)

    target_ar = float(w) / float(h)
    target_area = min(float(budget), area)
    best: tuple[float, int, int] | None = None
    for cw in _cands(rw, cap_w):
        for ch in _cands(rh, cap_h):
            ar_err = abs(math.log((float(cw) / float(ch)) / target_ar))
            area_err = abs(math.log((float(cw) * float(ch)) / max(1.0, target_area)))
            # 严格对称代价函数：优先保纵横比，其次贴近像素预算
            score = ar_err + 0.25 * area_err
            # 确定性对称破平局：先比代价，再比是否保持长短边方向，再比总像素更小
            orient_pen = 0 if (cw == ch or w == h or (cw > ch) == (w > h)) else 1
            key = (round(score, 12), orient_pen, cw * ch, max(cw, ch))
            if best is None or key < best[0]:
                best = (key, cw, ch)
    assert best is not None
    return best[1], best[2]


def effective_profile(profile: str, width: int = 0, height: int = 0) -> str:
    """按输入像素面积判定是否允许 Quality 档（面积不足时自动回落至 Fast，横竖屏对称）。"""
    prof = normalize_profile(profile)
    if prof == 'quality' and width > 0 and height > 0:
        if int(width) * int(height) < QUALITY_MIN_AREA:
            return 'fast'
    return prof


def default_onnx_dirs(cfg: dict | None = None) -> list[Path]:
    """ONNX / 预构建资产查找顺序：项目 assets -> 外部 assets_root -> 预研保留目录。"""
    dirs = [
        config.PROJECT / 'assets' / 'models' / 'gimm_vfi',
        config.assets_root(cfg) / 'models' / 'gimm_vfi',
        config.PROJECT / 'bench' / 'flow_bench' / 'models' / 'gimm_modular_trt',
    ]
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def engine_names(profile: str = 'fast') -> dict[str, str]:
    normalize_profile(profile)
    return {role: f'{stem}_fp16.engine' for role, stem in _ROLE_STEMS.items()}


def onnx_names(profile: str = 'fast') -> dict[str, str]:
    normalize_profile(profile)
    return {role: f'{stem}.onnx' for role, stem in _ROLE_STEMS.items()}


def engine_paths(profile: str = 'fast', directory: Path | None = None) -> dict[str, Path]:
    folder = Path(directory) if directory is not None else config.ENGINE_DIR
    return {role: folder / name for role, name in engine_names(profile).items()}


def find_onnx(filename: str, search_dirs: list[Path] | tuple[Path, ...] | None = None) -> Path | None:
    dirs = list(search_dirs) if search_dirs is not None else default_onnx_dirs()
    for base in dirs:
        cand = Path(base) / filename
        if cand.is_file() and cand.stat().st_size > MIN_ENGINE_BYTES:
            return cand
    return None


def find_prebuilt_engine(filename: str, search_dirs: list[Path] | tuple[Path, ...] | None = None) -> Path | None:
    """复用精确同名的预编译引擎。"""
    return find_onnx(filename, search_dirs)


def _file_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > MIN_ENGINE_BYTES


def missing_engines(profile: str = 'fast', directory: Path | None = None) -> list[str]:
    return [
        path.name
        for path in engine_paths(profile, directory).values()
        if not _file_ready(path)
    ]


def engines_ready(profile: str = 'fast', directory: Path | None = None) -> bool:
    return not missing_engines(profile, directory)


def missing_onnx(profile: str = 'fast', directory: Path | None = None,
                 search_dirs: list[Path] | tuple[Path, ...] | None = None) -> list[str]:
    """找出既没有已缓存引擎、又找不到 ONNX（或同名预构建引擎）的缺失项。"""
    eng_map = engine_paths(profile, directory)
    ox_names = onnx_names(profile)
    missing: list[str] = []
    for role, eng_path in eng_map.items():
        if _file_ready(eng_path):
            continue
        if find_prebuilt_engine(eng_path.name, search_dirs) is not None:
            continue
        if find_onnx(ox_names[role], search_dirs) is None:
            missing.append(ox_names[role])
    return missing


def available(profile: str = 'fast', directory: Path | None = None,
              search_dirs: list[Path] | tuple[Path, ...] | None = None) -> bool:
    """判断该档位是否可运行（引擎已齐，或缺失部分均具备 ONNX 可自动构建）。"""
    return not missing_onnx(profile, directory, search_dirs)


def status(profile: str = 'fast', directory: Path | None = None,
           search_dirs: list[Path] | tuple[Path, ...] | None = None) -> str:
    prof = normalize_profile(profile)
    tag = f'{prof.capitalize()} 动态 O(N)'
    miss_eng = missing_engines(prof, directory)
    if not miss_eng:
        return f'GIMM-VFI-R-P（{tag}）引擎已就绪'
    miss_ox = missing_onnx(prof, directory, search_dirs)
    if miss_ox:
        return f'GIMM-VFI-R-P（{tag}）不可用：缺少 ' + '、'.join(miss_ox)
    return f'GIMM-VFI-R-P（{tag}）待首次构建（{", ".join(miss_eng)}）'
