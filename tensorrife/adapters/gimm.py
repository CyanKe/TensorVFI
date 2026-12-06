"""GIMM-VFI-R-P 模块化纯 TensorRT 资产管理（不依赖 Qt / PyTorch）。

核心资产（锚定内部工作分辨率，与输出分辨率解耦）：
* Fast 档（480×272）   ：`gimm_head_480x272_fp16.engine` + `gimm_core_480x272_fp16.engine`
* Quality 档（960×544）：`gimm_head_960x544_fp16.engine` + `gimm_core_960x544_fp16.engine`
* 动态末级融合引擎      ：`gimm_combine_dyn_v2_fp16.engine`（支持 256×256 ~ 4096×4096，含竖屏）

与 `adapters/drba.py` 保持一致：只负责路径解析、可用性检查与人话状态提示。
"""

from __future__ import annotations

from pathlib import Path

from .. import config

__all__ = [
    'PROFILES',
    'PROFILE_DIMS',
    'COMBINE_ENGINE_NAME',
    'COMBINE_ONNX_NAME',
    'effective_profile',
    'profile_dims',
    'default_onnx_dirs',
    'engine_names',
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
PROFILE_DIMS: dict[str, tuple[int, int]] = {
    'fast': (480, 272),
    'quality': (960, 544),
}
COMBINE_ONNX_NAME = 'gimm_combine_dyn.onnx'
COMBINE_ENGINE_NAME = 'gimm_combine_dyn_v2_fp16.engine'
MIN_ENGINE_BYTES = 1024


def normalize_profile(profile: str | None) -> str:
    val = str(profile or 'fast').strip().lower()
    return val if val in PROFILE_DIMS else 'fast'


def profile_dims(profile: str) -> tuple[int, int]:
    return PROFILE_DIMS[normalize_profile(profile)]


def effective_profile(profile: str, width: int = 0, height: int = 0) -> str:
    """按 HANDOFF 规范锁死 ds <= 1.0：低分辨率输入选 Quality 时自动回落至 Fast (480×272)。"""
    prof = normalize_profile(profile)
    if prof == 'quality' and width > 0 and height > 0:
        w_pad = (int(width) + 31) // 32 * 32
        h_pad = (int(height) + 31) // 32 * 32
        if w_pad < 960 or h_pad < 544:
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


def engine_names(profile: str) -> dict[str, str]:
    w_ds, h_ds = profile_dims(profile)
    tag = f'{w_ds}x{h_ds}'
    return {
        'head': f'gimm_head_{tag}_fp16.engine',
        'core': f'gimm_core_{tag}_fp16.engine',
        'combine': COMBINE_ENGINE_NAME,
    }


def onnx_names(profile: str) -> dict[str, str]:
    w_ds, h_ds = profile_dims(profile)
    tag = f'{w_ds}x{h_ds}'
    return {
        'head': f'gimm_head_{tag}.onnx',
        'core': f'gimm_core_{tag}.onnx',
        'combine': COMBINE_ONNX_NAME,
    }


def engine_paths(profile: str, directory: Path | None = None) -> dict[str, Path]:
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
    """仅复用精确同名的预编译引擎（例如 head/core 固定形状引擎）。"""
    dirs = list(search_dirs) if search_dirs is not None else default_onnx_dirs()
    for base in dirs:
        cand = Path(base) / filename
        if cand.is_file() and cand.stat().st_size > MIN_ENGINE_BYTES:
            return cand
    return None


def _file_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > MIN_ENGINE_BYTES


def missing_engines(profile: str, directory: Path | None = None) -> list[str]:
    return [
        path.name
        for path in engine_paths(profile, directory).values()
        if not _file_ready(path)
    ]


def engines_ready(profile: str, directory: Path | None = None) -> bool:
    return not missing_engines(profile, directory)


def missing_onnx(profile: str, directory: Path | None = None,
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
    w_ds, h_ds = profile_dims(prof)
    tag = f'{prof.capitalize()} {w_ds}×{h_ds}'
    miss_eng = missing_engines(prof, directory)
    if not miss_eng:
        return f'GIMM-VFI-R-P（{tag}）引擎已就绪'
    miss_ox = missing_onnx(prof, directory, search_dirs)
    if miss_ox:
        return f'GIMM-VFI-R-P（{tag}）不可用：缺少 ' + '、'.join(miss_ox)
    return f'GIMM-VFI-R-P（{tag}）待首次构建（{", ".join(miss_eng)}）'
