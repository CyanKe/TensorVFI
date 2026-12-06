"""配置读写：项目根目录下的 config.json。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT / 'config.json'
ENGINE_DIR = PROJECT / 'cache' / 'zero_copy'
ANALYSIS_CACHE_DIR = PROJECT / 'cache' / 'analysis'
LOG_DIR = PROJECT / 'logs'
OUTPUT_DIR = PROJECT / 'output'

DEFAULTS = {
    'assets_root': r'D:\VSCODE\TensorRT',
    'engine_staging_dir': r'D:\VSCODE\TensorRT\cache\zero_copy',
    'engine_prefer_staging': True,
    'python': '',
    'ffmpeg': '',
    'ffprobe': '',
    'model': '4.22_lite',
    'hybrid_rife_model': '4.22_lite',
    'hybrid_gimm_profile': 'fast',
    'hybrid_flow_thr': 0.036,
    'encoder': 'hevc_nvenc',
    'cq': 29,
    'dup_threshold': 0.5,
    'dup_adaptive': True,
    'local_peak_thr': 5.0,
    'fade_drift_thr': 3.0,
    'cadence_ratio': 2.0,
    'static_protect': True,
    'static_min_run': 8,
    'camera_comp': True,
    'b2_only': False,
    'shake_protect_thr': 2.0,
    'forensics_on': True,
    'repair_strategy': 'drop_parity',
    'repair_parity': 'auto',
    'repair_bad_thr': 0.35,
    'ui_protect_mode': 'off',
    'ui_diff_thr': 8.0,
    'scene_threshold': 20.0,
    'skip_static_on': False,
    'skip_static': 1.0,
    'mode': 'classic',
    'mult': 2,
    'target_fps': 0.0,
    'engine_mode': 'static',
    'rhythm_mode': 'standard',
    'drba': False,
    'drba_strength': 1.0,
    'fps_cap_mode': 'half',
    'fps_cap': 30.0,
    'last_input_dir': '',
    'last_output_dir': '',
    'max_frames': 0,
    'theme': 'studio',
}

# 与 engine/interp.py 的 MODEL_MODULO 保持一致（用于推算引擎缓存文件名）
RIFE_MODELS = ('4.17_lite', '4.22_lite', '4.26_heavy')
GIMM_MODELS = ('gimm_fast', 'gimm_quality')
GIMM_PROFILES = ('fast', 'quality')

# 导出编码器配置（已剔除画质过差的 h264_nvenc/qsv/amf、非 N 卡硬编及不实用的 H.266）
# 每项: (显示名, 质量参数名, 默认参考值[等效 x264 crf24], 最小, 最大, 速度预设说明)
ENCODER_SPECS = {
    'hevc_nvenc': ('hevc_nvenc · H.265 10bit N卡（默认）', 'CQ',  29, 0, 51, 'P4'),
    'av1_nvenc':  ('av1_nvenc · AV1 10bit N卡（40/50系）', 'CQ',  36, 0, 63, 'P4'),
    'libx265':    ('libx265 · H.265 CPU',            'CRF', 25, 0, 51, 'medium'),
    'libsvtav1':  ('libsvtav1 · AV1 CPU',            'CRF', 34, 0, 63, 'preset 8'),
    'libx264':    ('libx264 · H.264 CPU',            'CRF', 24, 0, 51, 'medium'),
}
ENCODER_LABELS = {k: v[0] for k, v in ENCODER_SPECS.items()}

MODEL_MODULO = {
    '4.17_lite': 32,
    '4.22_lite': 32,
    '4.26_heavy': 64,
    'gimm_fast': 32,
    'gimm_quality': 32,
    'hybrid': 32,
}
RIFE_MODEL_LABELS = {
    '4.17_lite': 'RIFE 4.17 lite · 快速（11.5 ms）',
    '4.22_lite': 'RIFE 4.22 lite · 均衡（13.3 ms）',
    '4.26_heavy': 'RIFE 4.26 heavy · 高质量（17.1 ms）',
}
GIMM_PROFILE_LABELS = {
    'fast': 'Fast · 480×272（推荐，14.5 FPS @ 4K）',
    'quality': 'Quality · 960×544（高精度，5.6 FPS @ 4K）',
}
# 顺序即模型下拉框顺序：推荐的混合路由置顶，其次全量 GIMM-VFI-R-P，再是纯 RIFE 帕累托前沿。
MODEL_LABELS = {
    'hybrid': '混合路由（RIFE + GIMM-VFI-R-P）· 推荐',
    'gimm_fast': 'GIMM-VFI-R-P · Fast（480×272）',
    'gimm_quality': 'GIMM-VFI-R-P · Quality（960×544）',
    '4.17_lite': RIFE_MODEL_LABELS['4.17_lite'],
    '4.22_lite': RIFE_MODEL_LABELS['4.22_lite'],
    '4.26_heavy': RIFE_MODEL_LABELS['4.26_heavy'],
}


def is_rife_model(model: str) -> bool:
    return model in RIFE_MODELS


def is_gimm_model(model: str) -> bool:
    return model in GIMM_MODELS


def is_hybrid_model(model: str) -> bool:
    return model == 'hybrid'


def gimm_profile_for(model: str, hybrid_profile: str = 'fast') -> str | None:
    if model == 'gimm_fast':
        return 'fast'
    if model == 'gimm_quality':
        return 'quality'
    if model == 'hybrid':
        return hybrid_profile if hybrid_profile in GIMM_PROFILES else 'fast'
    return None


def rife_backbone_for(model: str, hybrid_rife: str = '4.22_lite') -> str | None:
    if model in RIFE_MODELS:
        return model
    if model == 'hybrid':
        return hybrid_rife if hybrid_rife in RIFE_MODELS else '4.22_lite'
    return None


def model_modulo(model: str, hybrid_rife: str = '4.22_lite') -> int:
    backbone = rife_backbone_for(model, hybrid_rife)
    if backbone is not None:
        return max(32, MODEL_MODULO.get(backbone, 32))
    return MODEL_MODULO.get(model, 32)


def output_suffix(
    model: str,
    *,
    hybrid_rife: str = '4.22_lite',
    hybrid_gimm: str = 'fast',
    encoder: str = 'hevc_nvenc',
    cq: int = 29,
) -> str:
    """按模型 + 编码器 + 质量参数生成紧凑输出文件名后缀（不含扩展名）。

    示例：``rife4.22l_hevc_nvenc_cq29``、``gimm_fast_av1_nvenc_cq36``、
    ``hybrid_4.22l_gimmf_libx265_crf25``。
    """
    rife_short = {
        '4.17_lite': '4.17l',
        '4.22_lite': '4.22l',
        '4.26_heavy': '4.26h',
    }
    if model in rife_short:
        m_tag = f'rife{rife_short[model]}'
    elif model == 'gimm_fast':
        m_tag = 'gimm_fast'
    elif model == 'gimm_quality':
        m_tag = 'gimm_quality'
    elif model == 'hybrid':
        r_tag = rife_short.get(hybrid_rife, '4.22l')
        g_tag = 'gimmq' if hybrid_gimm == 'quality' else 'gimmf'
        m_tag = f'hybrid_{r_tag}_{g_tag}'
    else:
        m_tag = str(model or 'rife')
    enc = encoder if encoder in ENCODER_SPECS else 'hevc_nvenc'
    q_name = ENCODER_SPECS[enc][1].lower()  # 'cq' or 'crf'
    return f'{m_tag}_{enc}_{q_name}{int(cq)}'


_RANGES = {
    'cq': (0.0, 63.0),
    'dup_threshold': (0.0, 10.0),
    'local_peak_thr': (0.0, 30.0),
    'fade_drift_thr': (0.0, 12.0),
    'cadence_ratio': (1.2, 5.0),
    'static_min_run': (0.0, 60.0),
    'shake_protect_thr': (0.0, 10.0),
    'repair_bad_thr': (0.05, 3.0),
    'ui_diff_thr': (2.0, 40.0),
    'hybrid_flow_thr': (0.005, 0.20),
    'scene_threshold': (0.0, 255.0),
    'mult': (1.0, 10.0),
    'target_fps': (0.0, 1000.0),
    'drba_strength': (0.0, 1.5),
    'fps_cap': (1.0, 240.0),
    'skip_static': (0.0, 255.0),
}
_FLAGS = ('dup_adaptive', 'static_protect', 'camera_comp', 'b2_only', 'forensics_on',
          'skip_static_on', 'drba', 'engine_prefer_staging')
_RHYTHM_MODES = ('standard', 'drba', 'fps_cap', 'repair_fake60')
_FPS_CAP_MODES = ('half', 'custom')
_REPAIR_STRATEGIES = ('drop_parity', 'bad_only')
_REPAIR_PARITIES = ('auto', 'odd', 'even')
_UI_PROTECT_MODES = ('off', 'boxes', 'auto')


def sanitize(data: dict) -> dict:
    """把配置修正成当前版本能用的值。

    历史遗留会被纠正：下架的模型（4.25 / IFRNet）、越界阈值、
    存成 None 的布尔、以及早就没用的 ``adaptive`` 键。
    """
    clean = dict(DEFAULTS)
    clean.update({k: v for k, v in data.items()
                  if isinstance(k, str) and not k.startswith('_')})
    clean.pop('adaptive', None)                     # 旧键，现名 dup_adaptive
    for key, (low, high) in _RANGES.items():
        try:
            value = float(clean.get(key, DEFAULTS[key]))
        except (TypeError, ValueError):
            value = float(DEFAULTS[key])
        if not math.isfinite(value):
            value = float(DEFAULTS[key])
        value = min(max(value, low), high)
        clean[key] = int(round(value)) if key in ('cq', 'mult', 'static_min_run') else value
    for key in _FLAGS:
        clean[key] = bool(clean.get(key, DEFAULTS[key]))
    if str(clean.get('model') or '') not in MODEL_LABELS:
        clean['model'] = DEFAULTS['model']          # 下架模型退回推荐档
    if str(clean.get('encoder') or '') not in ENCODER_SPECS:
        clean['encoder'] = DEFAULTS['encoder']
    enc_spec = ENCODER_SPECS[clean['encoder']]
    clean['cq'] = int(max(enc_spec[3], min(enc_spec[4], int(round(clean['cq'])))))
    if str(clean.get('hybrid_rife_model') or '') not in RIFE_MODELS:
        clean['hybrid_rife_model'] = DEFAULTS['hybrid_rife_model']
    if str(clean.get('hybrid_gimm_profile') or '') not in GIMM_PROFILES:
        clean['hybrid_gimm_profile'] = DEFAULTS['hybrid_gimm_profile']
    if str(clean.get('mode') or '') not in ('classic', 'auto', 'target', 'csv'):
        clean['mode'] = DEFAULTS['mode']
    if str(clean.get('engine_mode') or '') not in ('static', 'dynamic'):
        clean['engine_mode'] = DEFAULTS['engine_mode']
    if str(clean.get('fps_cap_mode') or '') not in _FPS_CAP_MODES:
        clean['fps_cap_mode'] = DEFAULTS['fps_cap_mode']
    if str(clean.get('repair_strategy') or '') not in _REPAIR_STRATEGIES:
        clean['repair_strategy'] = DEFAULTS['repair_strategy']
    if str(clean.get('repair_parity') or '') not in _REPAIR_PARITIES:
        clean['repair_parity'] = DEFAULTS['repair_parity']
    if str(clean.get('ui_protect_mode') or '') not in _UI_PROTECT_MODES:
        clean['ui_protect_mode'] = DEFAULTS['ui_protect_mode']
    raw_rhythm = str(data.get('rhythm_mode') or '') if isinstance(data, dict) else ''
    if raw_rhythm in _RHYTHM_MODES:
        clean['rhythm_mode'] = raw_rhythm
        clean['drba'] = (raw_rhythm == 'drba')
    else:
        clean['rhythm_mode'] = 'drba' if clean['drba'] else 'standard'
    return clean


def load() -> dict:
    data = dict(DEFAULTS)
    if CONFIG_PATH.is_file():
        try:
            data.update(json.loads(CONFIG_PATH.read_text(encoding='utf-8')))
        except (OSError, ValueError):
            pass
    return sanitize(data)


def save(data: dict) -> None:
    # 以 DEFAULTS 打底，再原样保留调用方塞进来的其它键
    # （dup_adaptive / skip_static* 之类不在 DEFAULTS 里，过去会被丢掉）
    payload = sanitize(data)
    try:
        CONFIG_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    except OSError:
        pass


def assets_root(cfg: dict | None = None) -> Path:
    cfg = cfg or load()
    return Path(os.environ.get('TENSORRIFE_ASSETS') or cfg.get('assets_root')
                or DEFAULTS['assets_root'])


def interp_script() -> Path:
    return PROJECT / 'engine' / 'interp.py'


def engine_file(model: str, width: int, height: int,
                dynamic: bool = False) -> Path:
    modulo = MODEL_MODULO.get(model, 64)
    pw = (width + modulo - 1) // modulo * modulo
    ph = (height + modulo - 1) // modulo * modulo
    # 动态引擎一个模型一份，与分辨率无关；静态引擎才按形状命名
    name = (f'rife_{model}_dyn.engine' if dynamic
            else f'rife_{model}_{pw}x{ph}.engine')
    return ENGINE_DIR / name


def find_tool(name: str, cfg: dict | None = None) -> str | None:
    """优先用配置里的绝对路径，其次 PATH，最后在 assets 目录里找。"""
    cfg = cfg or load()
    configured = (cfg.get(name) or '').strip()
    if configured and Path(configured).is_file():
        return configured
    from shutil import which
    found = which(name)
    if found:
        return found
    exe = name + '.exe'
    for base in (assets_root(cfg) / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'vsmlrt-cuda',
                 Path(r'D:\[Programe]\ffmpeg-7.1.1-full_build\bin')):
        candidate = base / exe
        if candidate.is_file():
            return str(candidate)
    return None
