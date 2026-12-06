"""用引擎采帧间差（NVDEC 解码 + 全分辨率 CUDA 分块多特征统计）。

这是默认路径：它和渲染阶段用的是**同一块 cubin**，
所以判定与冻结/静止跳过在一把尺子上。ffmpeg 那条（`analyze_ffmpeg.py`）
是它不可用时的兜底。

产物是一个 CSV（``Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak``，兼容旧 3 列），
由 `read_analysis` / `read_diffs` 读回来。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import subprocess
import sys
from pathlib import Path

from ..domain.forensics import ForensicsData

__all__ = ['CSV_HEADER', 'FORENSICS_HEADER', 'EngineDiffs', 'command',
           'read_analysis', 'read_forensics', 'read_diffs', 'analyze']

# GUI 用 pythonw 启动、没有控制台；子进程若不强加此标志就会新开一个控制台窗口（闪一下）
_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if sys.platform == 'win32' else 0

CSV_HEADER_V1 = 'Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak'
CSV_HEADER_V2_11 = ('Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak,'
                    'FlowRes,CamMag,CamJerk,FlowValid')
CSV_HEADER = ('Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak,'
              'FlowRes,CamMag,CamJerk,FlowValid,FlowP98')
FORENSICS_HEADER = 'Frame,S1,S2,S3,S4,MotFrac'


@dataclass
class EngineDiffs:
    """引擎导出的多特征帧间差分与稀疏光流序列（兼容 3 / 7 / 11 / 12 列 CSV）。"""

    diffs: list[float] = field(default_factory=list)
    chroma: list[float] = field(default_factory=list)
    box_diffs: list[float] = field(default_factory=list)
    peak_tiles: list[float] = field(default_factory=list)
    signed_diffs: list[float] = field(default_factory=list)
    anchor_peaks: list[float] = field(default_factory=list)
    # B2_gpu 相机运动补偿通道（归一化 1080p 等效像素）与混合路由原始位移 p98（% 短边）
    flow_res: list[float] = field(default_factory=list)
    cam_mag: list[float] = field(default_factory=list)
    cam_jerk: list[float] = field(default_factory=list)
    flow_valid: list[int] = field(default_factory=list)
    flow_p98: list[float] = field(default_factory=list)


def command(python: str, source: str | Path, csv_path: str | Path, *,
            forensics_csv: str | Path | None = None,
            max_frames: int | None = None,
            project_root: str | Path | None = None) -> list[str]:
    """给 GUI（QProcess）用的命令行。

    ``project_root`` 是 `engine/interp.py` 所在的仓库根；GUI 会把工作目录设过去，
    这样 `--analyze-only` 里的相对导入才成立。
    """
    args = ['engine/interp.py', '--input', str(source),
            '--analyze-only', '--dump-diffs', str(csv_path), '--progress']
    if forensics_csv is not None:
        args += ['--dump-forensics', str(forensics_csv)]
    if max_frames:
        args += ['--max-frames', str(max_frames)]
    return [python] + args


def read_forensics(csv_path: str | Path) -> ForensicsData | None:
    """读取引擎同趟写出的 6 列逐帧伪 60fps 鉴伪 CSV（Frame,S1,S2,S3,S4,MotFrac）。"""
    path = Path(csv_path)
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return None
    if len(lines) < 7:
        return None
    s1: list[float] = []
    s2: list[float] = []
    s3: list[float] = []
    s4: list[float] = []
    mot: list[float] = []
    for line in lines[1:]:
        parts = line.split(',')
        if len(parts) < 6:
            continue
        try:
            s1.append(float(parts[1]))
            s2.append(float(parts[2]))
            s3.append(float(parts[3]))
            s4.append(float(parts[4]))
            mot.append(float(parts[5]))
        except ValueError:
            continue
    data = ForensicsData(s1_sharp=s1, s2_part=s2, s3_ghost=s3,
                         s4_linear_dip=s4, mot_frac=mot)
    return data if data.valid() else None


def read_analysis(csv_path: str | Path) -> EngineDiffs:
    """读取引擎导出的 CSV（兼容 3 列旧表、7 列 B0 表与 11/12 列 B0+B2_gpu 双通道表）。"""
    path = Path(csv_path)
    out = EngineDiffs()
    if not path.is_file():
        return out
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return out
    if not lines:
        return out
    header = [col.strip() for col in lines[0].split(',')]
    has_rich = len(header) >= 7
    has_flow = len(header) >= 11
    has_p98 = len(header) >= 12
    for line in lines[1:]:
        parts = line.split(',')
        if len(parts) < 3:
            continue
        try:
            y = float(parts[1])
            c = float(parts[2])
            if has_rich and len(parts) >= 7:
                by = float(parts[3])
                pt = float(parts[4])
                sy = float(parts[5])
                ap = float(parts[6])
            else:
                has_rich = False
                has_flow = False
                has_p98 = False
                by = pt = sy = ap = 0.0
            if has_flow and len(parts) >= 11:
                fr = float(parts[7])
                cm = float(parts[8])
                cj = float(parts[9])
                fv = int(round(float(parts[10])))
            else:
                has_flow = False
                has_p98 = False
                fr = cm = cj = 0.0
                fv = 0
            if has_p98 and len(parts) >= 12:
                fp98 = float(parts[11])
            else:
                has_p98 = False
                fp98 = -1.0
        except ValueError:
            continue
        out.diffs.append(y)
        out.chroma.append(c)
        if has_rich:
            out.box_diffs.append(by)
            out.peak_tiles.append(pt)
            out.signed_diffs.append(sy)
            out.anchor_peaks.append(ap)
        if has_flow:
            out.flow_res.append(fr)
            out.cam_mag.append(cm)
            out.cam_jerk.append(cj)
            out.flow_valid.append(fv)
        if has_p98:
            out.flow_p98.append(fp98)
    if not has_rich:
        out.box_diffs.clear()
        out.peak_tiles.clear()
        out.signed_diffs.clear()
        out.anchor_peaks.clear()
    if not has_flow:
        out.flow_res.clear()
        out.cam_mag.clear()
        out.cam_jerk.clear()
        out.flow_valid.clear()
    if not has_p98:
        out.flow_p98.clear()
    return out


def read_diffs(csv_path: str | Path) -> tuple[list[float], list[float]]:
    """读取引擎导出的 CSV → ``(diffs, chroma)``；文件缺失时返回空序列。"""
    data = read_analysis(csv_path)
    return data.diffs, data.chroma


def analyze(python: str, source: str | Path, csv_path: str | Path,
            **kwargs) -> tuple[list[float], list[float]]:
    """跑一遍引擎分析（同步版，给脚本 / 测试用）。"""
    root = Path(kwargs.pop('project_root', None) or Path(__file__).resolve().parents[2])
    argv = command(python, source, csv_path, **kwargs)
    result = subprocess.run(argv, cwd=str(root), capture_output=True,
                            text=True, errors='replace',
                            creationflags=_NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError(f'引擎分析失败（exit={result.returncode}）：'
                           f'{(result.stderr or "").strip()[-300:]}')
    return read_diffs(csv_path)
