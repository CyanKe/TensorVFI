"""源视频分析数据与手动区间覆写的 JSON 历史缓存（不依赖 Qt）。

每个源视频按规范化路径哈希映射到 ``cache/analysis/<stem>_<hash10>.json`` 与
配套的 ``.diffs.csv``：
* 重新导入同一个源视频时，校验文件大小、修改时间及分辨率/帧率指纹，
  匹配即自动恢复上次分析结果与曲线上的彩色手动编辑区间，无需重新分析；
* 同名但位于不同目录的两个视频哈希不同，互不覆盖；
* 若源文件被重新压制/替换（大小或 mtime 变化），自动失效不加载脏数据。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path

from .. import config
from ..domain.forensics import ForensicsData
from ..domain.media_types import MediaInfo
from ..domain.rate_cap import (
    RateOverride,
    normalize_overrides,
    override_from_dict,
    override_to_dict,
)
from ..domain.ui_mask import (
    UiBox,
    normalize_ui_boxes,
    ui_box_from_dict,
    ui_box_to_dict,
)
from ..media import Analysis
from . import analyze_engine

__all__ = [
    'CACHE_VERSION',
    'CachedAnalysis',
    'cache_key',
    'meta_path',
    'diffs_path',
    'forensics_path',
    'write_diffs_csv',
    'write_forensics_csv',
    'save_cache',
    'save_overrides',
    'save_ui_boxes',
    'load_cache',
    'inspect_legacy_overrides',
]

CACHE_VERSION = 2
_SAFE_RE = re.compile(r'[^0-9A-Za-z_\-\u4e00-\u9fff]+')
_MTIME_TOL_NS = 2_000_000   # 2 ms，兼容 FAT/网络盘时间粒度


@dataclass
class CachedAnalysis:
    """命中的源视频历史分析与手动区间。"""

    analysis: Analysis
    backend: str
    overrides: list[RateOverride] = field(default_factory=list)
    ui_boxes: list[UiBox] = field(default_factory=list)
    meta_file: Path | None = None
    diffs_file: Path | None = None
    forensics_file: Path | None = None


def _default_dir() -> Path:
    return getattr(config, 'ANALYSIS_CACHE_DIR', config.PROJECT / 'cache' / 'analysis')


def _norm_path(source: str | Path) -> str:
    try:
        resolved = Path(source).resolve()
    except OSError:
        resolved = Path(source)
    return str(resolved).lower()


def cache_key(source: str | Path) -> str:
    """生成稳定且可读的缓存键：``<安全文件名>_<10位路径哈希>``。"""
    p = Path(source)
    digest = hashlib.sha1(_norm_path(p).encode('utf-8')).hexdigest()[:10]
    safe = _SAFE_RE.sub('_', p.stem).strip('_')[:48] or 'video'
    return f'{safe}_{digest}'


def meta_path(source: str | Path, cache_dir: Path | None = None) -> Path:
    base = cache_dir if cache_dir is not None else _default_dir()
    return base / f'{cache_key(source)}.json'


def diffs_path(source: str | Path, cache_dir: Path | None = None) -> Path:
    base = cache_dir if cache_dir is not None else _default_dir()
    return base / f'{cache_key(source)}.diffs.csv'


def forensics_path(source: str | Path, cache_dir: Path | None = None) -> Path:
    base = cache_dir if cache_dir is not None else _default_dir()
    return base / f'{cache_key(source)}.forensics.csv'


def write_forensics_csv(csv_path: Path, data: ForensicsData) -> None:
    """把逐帧伪 60fps 鉴伪四通道信号落盘为 6 列 CSV。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    n = data.n_frames
    tmp = csv_path.with_suffix(csv_path.suffix + '.tmp')
    lines = [analyze_engine.FORENSICS_HEADER]
    for t in range(n):
        lines.append(
            f'{t},{data.s1_sharp[t]:.6f},{data.s2_part[t]:.6f},'
            f'{data.s3_ghost[t]:.6f},{data.s4_linear_dip[t]:.6f},'
            f'{data.mot_frac[t]:.6f}'
        )
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(csv_path)


def _fingerprint(source: Path, info: MediaInfo | None = None) -> dict[str, object] | None:
    try:
        st = source.stat()
    except OSError:
        return None
    fp: dict[str, object] = {
        'path': str(source.resolve()) if source.exists() else str(source),
        'size': int(st.st_size),
        'mtime_ns': int(st.st_mtime_ns),
    }
    if info is not None:
        fp.update({
            'width': int(info.width),
            'height': int(info.height),
            'fps': round(float(info.fps), 6),
            'frames': int(info.frames),
            'codec': str(info.codec or ''),
        })
    return fp


def write_diffs_csv(csv_path: Path, analysis: Analysis) -> None:
    """把 ``Analysis`` 落盘为引擎同格式 CSV（11 列双通道 / 7 列 B0 / 3 列兜底）。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(analysis.diffs)
    chroma = analysis.chroma if len(analysis.chroma) == n else [0.0] * n
    has_rich = (
        len(analysis.box_diffs) == n
        and len(analysis.peak_tiles) == n
        and len(analysis.signed_diffs) == n
        and len(analysis.anchor_peaks) == n
    )
    has_flow = (
        has_rich
        and len(analysis.flow_res) == n
        and len(analysis.cam_mag) == n
        and len(analysis.cam_jerk) == n
        and len(analysis.flow_valid) == n
    )
    has_p98 = has_flow and len(analysis.flow_p98) == n
    tmp = csv_path.with_suffix(csv_path.suffix + '.tmp')
    if has_p98:
        header = analyze_engine.CSV_HEADER
        rows = [
            f'{i + 1},{d:.6f},{c:.6f},{bd:.6f},{pt:.6f},{sd:.6f},{ap:.6f},'
            f'{fr:.5f},{cm:.5f},{cj:.5f},{int(fv)},{p98:.5f}'
            for i, (d, c, bd, pt, sd, ap, fr, cm, cj, fv, p98) in enumerate(zip(
                analysis.diffs, chroma, analysis.box_diffs, analysis.peak_tiles,
                analysis.signed_diffs, analysis.anchor_peaks, analysis.flow_res,
                analysis.cam_mag, analysis.cam_jerk, analysis.flow_valid, analysis.flow_p98))
        ]
    elif has_flow:
        header = analyze_engine.CSV_HEADER_V2_11
        rows = [
            f'{i + 1},{d:.6f},{c:.6f},{bd:.6f},{pt:.6f},{sd:.6f},{ap:.6f},'
            f'{fr:.5f},{cm:.5f},{cj:.5f},{int(fv)}'
            for i, (d, c, bd, pt, sd, ap, fr, cm, cj, fv) in enumerate(zip(
                analysis.diffs, chroma, analysis.box_diffs, analysis.peak_tiles,
                analysis.signed_diffs, analysis.anchor_peaks, analysis.flow_res,
                analysis.cam_mag, analysis.cam_jerk, analysis.flow_valid))
        ]
    elif has_rich:
        header = analyze_engine.CSV_HEADER_V1
        rows = [
            f'{i + 1},{d:.6f},{c:.6f},{bd:.6f},{pt:.6f},{sd:.6f},{ap:.6f}'
            for i, (d, c, bd, pt, sd, ap) in enumerate(zip(
                analysis.diffs, chroma, analysis.box_diffs, analysis.peak_tiles,
                analysis.signed_diffs, analysis.anchor_peaks))
        ]
    else:
        header = 'Index,Y,Chroma'
        rows = [
            f'{i + 1},{d:.6f},{c:.6f}'
            for i, (d, c) in enumerate(zip(analysis.diffs, chroma))
        ]
    tmp.write_text(header + '\n' + '\n'.join(rows) + '\n', encoding='utf-8')
    tmp.replace(csv_path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    tmp.replace(path)


def save_cache(
    source: str | Path,
    analysis: Analysis,
    *,
    info: MediaInfo | None = None,
    backend: str = 'engine',
    overrides: list[RateOverride] | tuple[RateOverride, ...] = (),
    ui_boxes: list[UiBox] | tuple[UiBox, ...] = (),
    diffs_csv: Path | None = None,
    forensics_csv: Path | None = None,
    cache_dir: Path | None = None,
) -> Path | None:
    """保存源视频的分析 CSV、可选鉴伪 CSV 与 JSON 元数据（含源指纹与手动区间）。"""
    src = Path(source)
    fp = _fingerprint(src, info)
    if fp is None or not analysis.diffs:
        return None
    if 'fps' not in fp:
        fp['fps'] = round(float(analysis.fps), 6)
    if 'frames' not in fp or not fp['frames']:
        fp['frames'] = int(analysis.total_frames)

    d_path = diffs_path(src, cache_dir)
    f_path = forensics_path(src, cache_dir)
    m_path = meta_path(src, cache_dir)
    # 若引擎已经把 CSV 直接写到 d_path 则复用，否则补写一份统一格式
    if diffs_csv is None or Path(diffs_csv).resolve() != d_path.resolve() or not d_path.is_file():
        try:
            write_diffs_csv(d_path, analysis)
        except OSError:
            return None

    forensics_name = ''
    if analysis.forensics is not None and analysis.forensics.valid():
        if (forensics_csv is None
                or Path(forensics_csv).resolve() != f_path.resolve()
                or not f_path.is_file()):
            try:
                write_forensics_csv(f_path, analysis.forensics)
                forensics_name = f_path.name
            except OSError:
                forensics_name = ''
        else:
            forensics_name = f_path.name

    norm_ov = normalize_overrides(overrides, analysis.total_frames)
    has_rich = bool(analysis.box_diffs and len(analysis.box_diffs) == len(analysis.diffs))
    has_flow = bool(analysis.flow_res and len(analysis.flow_res) == len(analysis.diffs))
    payload: dict[str, object] = {
        'version': CACHE_VERSION,
        'source': fp,
        'analysis': {
            'backend': str(backend or 'engine'),
            'diffs_file': d_path.name,
            'forensics_file': forensics_name,
            'gaps': len(analysis.diffs),
            'total_frames': int(analysis.total_frames),
            'fps': round(float(analysis.fps), 6),
            'rich': has_rich,
            'flow': has_flow,
            'forensics': bool(forensics_name),
        },
        'overrides': [override_to_dict(item) for item in norm_ov],
        'ui_boxes': [ui_box_to_dict(b) for b in normalize_ui_boxes(ui_boxes)],
        'updated_at': datetime.now().isoformat(timespec='seconds'),
    }
    try:
        _atomic_write_json(m_path, payload)
    except OSError:
        return None
    return m_path


def _update_cache_field(
    source: str | Path,
    field_name: str,
    value: object,
    *,
    cache_dir: Path | None = None,
) -> bool:
    m_path = meta_path(source, cache_dir)
    if not m_path.is_file():
        return False
    try:
        data = json.loads(m_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    data[field_name] = value
    data['updated_at'] = datetime.now().isoformat(timespec='seconds')
    try:
        _atomic_write_json(m_path, data)
    except OSError:
        return False
    return True


def save_overrides(
    source: str | Path,
    overrides: list[RateOverride] | tuple[RateOverride, ...],
    *,
    total_frames: int,
    cache_dir: Path | None = None,
) -> bool:
    """仅更新已存在缓存 JSON 中的 ``overrides`` 字段（曲线拖动后即时落盘）。"""
    norm_ov = normalize_overrides(overrides, total_frames)
    return _update_cache_field(
        source, 'overrides', [override_to_dict(item) for item in norm_ov],
        cache_dir=cache_dir,
    )


def save_ui_boxes(
    source: str | Path,
    ui_boxes: list[UiBox] | tuple[UiBox, ...],
    *,
    cache_dir: Path | None = None,
) -> bool:
    """仅更新已存在缓存 JSON 中的 ``ui_boxes`` 字段。"""
    return _update_cache_field(
        source, 'ui_boxes', [ui_box_to_dict(b) for b in normalize_ui_boxes(ui_boxes)],
        cache_dir=cache_dir,
    )


def _fingerprint_matches(src: Path, saved: dict[str, object],
                         info: MediaInfo | None) -> bool:
    try:
        st = src.stat()
    except OSError:
        return False
    try:
        saved_size = int(saved.get('size', -1))
        saved_mtime = int(saved.get('mtime_ns', -1))
    except (TypeError, ValueError):
        return False
    if saved_size != st.st_size:
        return False
    if abs(saved_mtime - st.st_mtime_ns) > _MTIME_TOL_NS:
        return False
    if info is not None:
        if saved.get('width') and int(saved['width']) != int(info.width):
            return False
        if saved.get('height') and int(saved['height']) != int(info.height):
            return False
        if saved.get('fps') and abs(float(saved['fps']) - float(info.fps)) > 0.05:
            return False
    return True


def load_cache(
    source: str | Path,
    *,
    info: MediaInfo | None = None,
    cache_dir: Path | None = None,
) -> CachedAnalysis | None:
    """按源视频指纹匹配并自动加载历史分析数据与手动区间；不匹配或损坏返回 ``None``。"""
    src = Path(source)
    m_path = meta_path(src, cache_dir)
    if not m_path.is_file():
        return None
    try:
        data = json.loads(m_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get('version') != CACHE_VERSION:
        return None
    saved_src = data.get('source')
    saved_an = data.get('analysis')
    if not isinstance(saved_src, dict) or not isinstance(saved_an, dict):
        return None
    if not _fingerprint_matches(src, saved_src, info):
        return None

    diffs_name = str(saved_an.get('diffs_file') or '')
    d_path = (m_path.parent / diffs_name) if diffs_name else diffs_path(src, cache_dir)
    if not d_path.is_file():
        return None

    ed = analyze_engine.read_analysis(d_path)
    expected_gaps = int(saved_an.get('gaps') or 0)
    if len(ed.diffs) < 1 or (expected_gaps > 0 and len(ed.diffs) != expected_gaps):
        return None

    fps = (float(info.fps) if info is not None and info.fps
           else float(saved_an.get('fps') or saved_src.get('fps') or 60.0))
    total_frames = len(ed.diffs) + 1
    forensics_data = None
    f_path: Path | None = None
    f_name = str(saved_an.get('forensics_file') or '')
    if f_name:
        cand = m_path.parent / f_name
        if cand.is_file():
            f_path = cand
            forensics_data = analyze_engine.read_forensics(f_path)
    analysis = Analysis(
        diffs=ed.diffs,
        fps=fps,
        total_frames=total_frames,
        chroma=ed.chroma,
        box_diffs=ed.box_diffs,
        peak_tiles=ed.peak_tiles,
        signed_diffs=ed.signed_diffs,
        anchor_peaks=ed.anchor_peaks,
        flow_res=ed.flow_res,
        cam_mag=ed.cam_mag,
        cam_jerk=ed.cam_jerk,
        flow_valid=ed.flow_valid,
        flow_p98=ed.flow_p98,
        forensics=forensics_data,
    )

    raw_ov = data.get('overrides')
    parsed_ov: list[RateOverride] = []
    if isinstance(raw_ov, list):
        for entry in raw_ov:
            ov = override_from_dict(entry)
            if ov is not None:
                parsed_ov.append(ov)
    norm_ov = normalize_overrides(parsed_ov, total_frames)

    raw_boxes = data.get('ui_boxes')
    parsed_boxes: list[UiBox] = []
    if isinstance(raw_boxes, list):
        for entry in raw_boxes:
            box = ui_box_from_dict(entry)
            if box is not None:
                parsed_boxes.append(box)
    norm_boxes = normalize_ui_boxes(parsed_boxes)

    return CachedAnalysis(
        analysis=analysis,
        backend=str(saved_an.get('backend') or 'engine'),
        overrides=norm_ov,
        ui_boxes=norm_boxes,
        meta_file=m_path,
        diffs_file=d_path,
        forensics_file=f_path,
    )


def inspect_legacy_overrides(
    source: str | Path,
    *,
    info: MediaInfo | None = None,
    cache_dir: Path | None = None,
) -> list[RateOverride] | None:
    """探测是否存在匹配当前源视频指纹的旧版（v1）单通道缓存。

    命中时返回旧缓存里保存的手动区间列表（即使为空列表 ``[]`` 也表示需要升级重跑分析），
    以便 GUI 提示用户点一次「分析画面」升级到 v2 双通道，同时绝不丢失已编辑的手动区间；
    不存在或不匹配时返回 ``None``。
    """
    src = Path(source)
    m_path = meta_path(src, cache_dir)
    if not m_path.is_file():
        return None
    try:
        data = json.loads(m_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    ver = data.get('version')
    if isinstance(ver, bool) or not isinstance(ver, int) or ver >= CACHE_VERSION or ver < 1:
        return None
    saved_src = data.get('source')
    if not isinstance(saved_src, dict) or not _fingerprint_matches(src, saved_src, info):
        return None
    saved_an = data.get('analysis') if isinstance(data.get('analysis'), dict) else {}
    total_frames = int(
        (info.frames if info is not None and info.frames else 0)
        or saved_an.get('total_frames')
        or (int(saved_an.get('gaps') or 0) + 1)
    )
    raw_ov = data.get('overrides')
    parsed_ov: list[RateOverride] = []
    if isinstance(raw_ov, list):
        for entry in raw_ov:
            ov = override_from_dict(entry)
            if ov is not None:
                parsed_ov.append(ov)
    return normalize_overrides(parsed_ov, max(total_frames, 2)) if parsed_ov else []
