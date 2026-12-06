"""媒体相关：逐帧差异序列的结构、曲线统计、耗时预估。

探测与分析的**实现**都在 `adapters/`：
* `adapters/ffprobe.py`        —— 元数据
* `adapters/analyze_ffmpeg.py` —— 480p 差分（兜底）
* `adapters/analyze_engine.py` —— 全分辨率差分（默认）

本模块只保留：`Analysis`（差分序列的统计）、`analysis_command` 的转接、
以及给界面用的耗时预估。这样 `app/media.py` 里不再出现 subprocess。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .adapters import ffprobe as _ffprobe
from .domain import timeline
from .domain.forensics import ForensicsData
from .domain.media_types import MediaInfo  # noqa: F401  （对外仍可 media.MediaInfo）

# 兼容旧调用点：main_window 里用的 media.probe / media.probe_command / media.parse_probe_json
probe = _ffprobe.probe
probe_command = _ffprobe.command
parse_probe_json = _ffprobe.parse


# ---------------------------------------------------------------- 分析


def analysis_command(path: str | Path) -> list[str]:
    """ffmpeg 分析命令。实现在 adapters/analyze_ffmpeg.py，这里只是转接。"""
    from .adapters import analyze_ffmpeg
    return analyze_ffmpeg.command(path)


def parse_signal_line(line: str) -> tuple[str, float] | None:
    """解析一行 lavfi.signalstats 元数据：返回 (键名, 数值)。"""
    key = 'lavfi.signalstats.'
    pos = line.find(key)
    if pos < 0:
        return None
    name, sep, value = line[pos + len(key):].partition('=')
    if not sep:
        return None
    try:
        return name.strip(), float(value)
    except ValueError:
        return None


def parse_progress_line(line: str) -> int | None:
    if not line.startswith('frame='):
        return None
    try:
        return int(line.split('=', 1)[1].strip())
    except ValueError:
        return None


# ---------------------------------------------------------------- 统计


@dataclass
class Analysis:
    diffs: list[float]
    fps: float
    total_frames: int
    # 逐间隙 |ΔU|+|ΔV|：亮度相同但颜色变化时靠它兜底，
    # 否则纯色跳变会被整段判成"重复帧"
    chroma: list[float] = field(default_factory=list)
    # 引擎分块多特征统计（ffmpeg 480p 兜底时为空，领域层自动退化到纯 Y+Chroma）
    box_diffs: list[float] = field(default_factory=list)
    peak_tiles: list[float] = field(default_factory=list)
    signed_diffs: list[float] = field(default_factory=list)
    anchor_peaks: list[float] = field(default_factory=list)
    # B2_gpu 相机运动补偿通道（1080p 等效像素）与混合路由原始位移 p98（% 短边）
    flow_res: list[float] = field(default_factory=list)
    cam_mag: list[float] = field(default_factory=list)
    cam_jerk: list[float] = field(default_factory=list)
    flow_valid: list[int] = field(default_factory=list)
    flow_p98: list[float] = field(default_factory=list)
    # Benchmark 2 伪 60fps 鉴伪四通道逐帧信号（可选，未跑鉴伪或旧缓存时为 None）
    forensics: ForensicsData | None = None

    def stats(self, dup: float, scene: float, target_fps: float | None = None,
              dedupe: bool = True) -> dict:
        """按阈值统计：保留帧、插入帧、转场冻结帧、转场时间点。

        target_fps 给定时，按"源帧 i 映射到输出槽位 round(i * target/source)"
        计算每个间隙要插多少帧，与 engine/interp.py 的 slot() 完全一致。
        dedupe=False 即经典模式：不跳过重复帧，只保留转场检测。
        """
        source_fps = self.fps or 60.0
        invalid = bool(target_fps) and float(target_fps) < source_fps - 1e-6
        if target_fps and not invalid:
            ratio = float(target_fps) / source_fps
        else:
            ratio = 1.0 if dedupe else 2.0

        def slot(index: int) -> int:
            return timeline.slot(index, ratio)

        keep = 1
        insert = 0
        frozen = 0
        dup_count = 0
        cuts: list[float] = []
        pending = 0
        prev_keep = 0
        for index, value in enumerate(self.diffs):
            if value < dup:
                dup_count += 1
                if dedupe:
                    pending += 1
                    continue
            frame = index + 1
            keep += 1
            gap = max(0, slot(frame) - slot(prev_keep) - 1)
            if value >= scene:
                cuts.append(frame / source_fps)
                frozen += gap
            insert += gap
            prev_keep = frame
            pending = 0
        # 引擎一定会处理最后一帧：若尾部连续重复，把它补作最后保留帧以对齐末槽位
        last_index = len(self.diffs)
        if prev_keep < last_index:
            insert += max(0, slot(last_index) - slot(prev_keep) - 1)
            prev_keep = last_index
        # 输出总槽位 = round(源帧数 × 倍率)；尾部剩下的槽位重复最后一帧填满
        source_frames = len(self.diffs) + 1
        # 名义帧数（进度预估用）；权威的总帧数看 Schedule.total_frames
        total = timeline.nominal_frames(source_frames, ratio)
        tail = max(0, total - 1 - slot(prev_keep))
        out_fps = (float(target_fps) if (target_fps and not invalid)
                   else source_fps * ratio)
        return {'keep': keep, 'insert': insert, 'frozen': frozen, 'cuts': cuts,
                'tail': tail, 'total': total,
                'source_total': source_frames,
                'out_fps': out_fps,
                'keep_all': keep + tail,
                'ratio': ratio,
                'invalid': invalid,
                'dup_ratio': dup_count / max(1, len(self.diffs))}

    def curve(self, dup: float, window_s: float = 0.5,
              step_s: float = 0.1,
              change: 'list[bool] | None' = None,
              cuts: 'list[bool] | None' = None,
              ) -> tuple[list[float], list[float]]:
        """镜头内 0.5 秒满窗贴边滑窗，计算全程 [0, duration] 的有效帧率曲线。

        特点：
        * 全程铺满 ``0.0s ~ duration``（不再丢掉片头与片尾半秒）；
        * 只要镜头长度 ≥ 窗口宽度 ``W``，靠近镜头边缘时使用完整 ``W`` 帧贴边滑动而非缩成半窗，
          避免边缘量化抖动放大；
        * 传入 ``cuts`` 时严格在镜头内部滑窗，并在转场红线两侧贴边采样，消除跨转场滞后斜坡；
        * 长片自适应步长（上限约 2000 点），保证曲线渲染流畅。
        """
        fps = float(self.fps or 60.0)
        n_gaps = len(self.diffs)
        count = n_gaps + 1
        if n_gaps <= 0:
            return [0.0], [fps]

        flags = (change if (change is not None and len(change) == n_gaps)
                 else [value >= dup for value in self.diffs])
        pref = [0] * (n_gaps + 1)
        acc = 0
        for idx, flag in enumerate(flags):
            if flag:
                acc += 1
            pref[idx + 1] = acc

        width = max(2, int(round(window_s * fps)))
        if fps >= 24.0 and (width % 2 == 1):
            width += 1  # 30fps→16、60fps→30、24fps→12，一拍二与 3:2 零锯齿
        duration = count / fps
        eff_step_s = max(float(step_s), duration / 2000.0)
        step = max(1, int(round(eff_step_s * fps)))

        # 按转场切分镜头（每个镜头对应非转场间隙区间 [s_lo, s_hi)）
        shot_spans: list[tuple[int, int]] = []
        if cuts is not None and len(cuts) == n_gaps:
            s_lo = 0
            for g_idx, is_cut in enumerate(cuts):
                if is_cut:
                    shot_spans.append((s_lo, g_idx))
                    s_lo = g_idx + 1
            shot_spans.append((s_lo, n_gaps))
        else:
            shot_spans = [(0, n_gaps)]

        def rate_in_shot(center_g: int, s_lo: int, s_hi: int) -> float:
            shot_len = s_hi - s_lo
            if shot_len <= 0:
                return fps
            w = min(width, shot_len)
            lo = center_g - (w // 2)
            if lo < s_lo:
                lo = s_lo
            hi = lo + w
            if hi > s_hi:
                hi = s_hi
                lo = max(s_lo, hi - w)
            span = max(1, hi - lo)
            changes = pref[hi] - pref[lo]
            return float(min(fps, (changes / float(span)) * fps))

        xs: list[float] = []
        ys: list[float] = []
        eps = min(1e-3, 0.05 / fps)

        for idx_s, (s_lo, s_hi) in enumerate(shot_spans):
            # 镜头时间边界对齐转场红线位置（红线画在 cut_gap_idx / fps）
            t_left = 0.0 if idx_s == 0 else ((s_lo - 1) / fps + eps)
            t_right = duration if idx_s == len(shot_spans) - 1 else (s_hi / fps)
            if t_right < t_left:
                t_right = t_left

            if s_hi <= s_lo:
                # 极短单帧镜头
                xs.append(t_left)
                ys.append(fps)
                if t_right > t_left:
                    xs.append(t_right)
                    ys.append(fps)
                continue

            xs.append(t_left)
            ys.append(rate_in_shot(s_lo, s_lo, s_hi))

            g = s_lo + step
            while g < s_hi - 1:
                t = g / fps
                if t > t_left and t < t_right:
                    xs.append(t)
                    ys.append(rate_in_shot(g, s_lo, s_hi))
                g += step

            if t_right > xs[-1]:
                xs.append(t_right)
                ys.append(rate_in_shot(s_hi - 1, s_lo, s_hi))

        return xs, ys

    def histogram(self, dup: float, scene: float,
                  hold: 'list[bool] | None' = None) -> list[float]:
        """把时间轴切成 100 段，每段的重复帧比例（给曲线底部条带用）。"""
        buckets = [0] * 100
        counts = [0] * 100
        span = max(1, len(self.diffs))
        flags = hold if hold and len(hold) == len(self.diffs) else None
        for index, value in enumerate(self.diffs):
            slot = min(99, index * 100 // span)
            counts[slot] += 1
            if (flags[index] if flags is not None else value < dup):
                buckets[slot] += 1
        return [buckets[i] / counts[i] if counts[i] else 0.0 for i in range(100)]

    def schedule_rows(self, dup: float) -> list[tuple[int, int]]:
        """生成 (KeepIndex, InsertAfter) 表，语义与 engine/interp.py 的 load_schedule 一致。

        两条硬要求：
        * 索引 0 必须进表——CSV 路径靠 keep_set 过滤，不列出来第一帧就会被丢掉；
        * 尾部连续重复帧写成"保留原帧 + 不插值"的行，否则片尾被裁短。
        """
        keeps: list[int] = [0]
        for index, value in enumerate(self.diffs):
            if value >= dup:
                keeps.append(index + 1)
        last = keeps[-1]
        if last < len(self.diffs):
            keeps += list(range(last + 1, len(self.diffs) + 1))
        return [(keep, (keeps[i + 1] - keep - 1) if i + 1 < len(keeps) else 0)
                for i, keep in enumerate(keeps)]

    def write_schedule(self, path: str | Path, dup: float) -> tuple[int, int]:
        rows = self.schedule_rows(dup)
        lines = ['KeepIndex,InsertAfter']
        lines += [f'{keep},{insert}' for keep, insert in rows]
        Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        # 最后一行的 InsertAfter 没有"下一帧"可挂，引擎不会用它，统计里也不该算
        return len(rows), sum(insert for _, insert in rows[:-1])


def estimate_seconds(stats: dict, width: int, height: int,
                     model: str = "4.22_lite", *, drba: bool = False) -> float:
    """耗时预估。实现在 `application/estimate.py`（按所选模型 + DRBA 标定）。

    保留这个转接只为兼容旧调用点；新代码直接用
    `tensorrife.application.estimate`。
    """
    from .application import estimate
    return estimate.estimate_seconds(stats, width, height, model, drba=drba)
