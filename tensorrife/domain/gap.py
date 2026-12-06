"""间隙（gap）与镜头（shot）：判定规则的输入结构。

一个「间隙」是源帧 ``i`` 与 ``i+1`` 之间那一段。判定规则只关心它，不关心帧的内容。
本模块只允许 import 标准库，保证领域层能脱离 GPU / ffmpeg / Qt 单独测试。
"""

from __future__ import annotations

from bisect import bisect_left, insort
import statistics
from dataclasses import dataclass

__all__ = [
    'Gap',
    'make_gaps',
    'shots_from',
    'assign_shots',
    'local_p90',
    'sliding_p90',
    'local_cadence_holds',
]


def _fast_median(vals: list[float]) -> float:
    vals.sort()
    n = len(vals)
    mid = n >> 1
    return vals[mid] if (n & 1) else 0.5 * (vals[mid - 1] + vals[mid])


@dataclass
class Gap:
    """两个相邻源帧之间的一段。"""

    index: int                  # 源帧 index → index+1
    diff: float                 # mean |ΔY|（8-bit 码值）
    chroma: float = 0.0         # mean|ΔU| + mean|ΔV|：亮度相同但颜色变化时靠它兜底
    box_diff: float = -1.0      # 8x8 去噪块差（<0 表示未提供，退化为 diff）
    peak_tile: float = -1.0     # 32x32 局部最强 4x4 去噪块超额差（<0 表示未提供）
    signed_diff: float = 0.0    # mean(ΔY) 带符号均值
    anchor_peak: float = -1.0   # 相对动态锚点帧的局部超额漂移（<0 表示未提供）
    flow_res: float = -1.0      # B2_gpu 相机补偿截尾残差（1080p 等效像素；<0 表示无效/未提供）
    cam_mag: float = 0.0        # B2_gpu 4 角平均全局相机位移（1080p 等效像素）
    cam_jerk: float = 0.0       # B2_gpu 抗一拍二污染的相机二阶急转强度（1080p 等效像素）
    flow_valid: int = -1        # B2_gpu 有效追踪点数（<0 表示未提供；<12 表示追踪失效）
    flow_p98: float = -1.0      # B2_gpu 原始稀疏光流位移 98 分位（占短边比例；<0 表示未提供）
    cut: bool = False           # 是不是转场
    hold: bool = False          # 是不是"非变化"（运动重复帧或真静止帧）
    static: bool = False        # 是不是"真静止段"（保留首尾边界，渲染零推理复制）
    force_infer: bool = False   # 亮度差虽小但有真实变化（色度/小图标/渐变），禁止静止跳过
    shot: int = 0               # 属于第几个镜头

    @property
    def has_features(self) -> bool:
        """是否带有全分辨率分块多特征统计（引擎路径有，ffmpeg 兜底/旧 CSV 无）。"""
        return self.box_diff >= 0.0 and self.peak_tile >= 0.0

    @property
    def has_flow(self) -> bool:
        """是否带有有效的 B2_gpu 稀疏光流相机补偿结果（有效追踪点 ≥ 12）。"""
        return self.flow_res >= 0.0 and self.flow_valid >= 12

    @property
    def effective_diff(self) -> float:
        """去噪后的主差分口径：有 8x8 去噪块差时优先用它，否则退回裸 |ΔY|。"""
        return self.box_diff if self.box_diff >= 0.0 else self.diff


def make_gaps(diffs: list[float], chroma: list[float] | None = None,
              scene_thr: float = 20.0, *,
              box_diffs: list[float] | None = None,
              peak_tiles: list[float] | None = None,
              signed_diffs: list[float] | None = None,
              anchor_peaks: list[float] | None = None,
              flow_res: list[float] | None = None,
              cam_mag: list[float] | None = None,
              cam_jerk: list[float] | None = None,
              flow_valid: list[int] | None = None,
              flow_p98: list[float] | None = None) -> list[Gap]:
    """把差分序列包成 Gap 列表；长度不一致的辅助序列会被忽略。"""
    n = len(diffs)
    gaps = [Gap(index, float(d), cut=float(d) >= scene_thr)
            for index, d in enumerate(diffs)]
    if chroma and len(chroma) == n:
        for gap, value in zip(gaps, chroma):
            gap.chroma = float(value)
    if box_diffs and len(box_diffs) == n:
        for gap, value in zip(gaps, box_diffs):
            gap.box_diff = float(value)
    if peak_tiles and len(peak_tiles) == n:
        for gap, value in zip(gaps, peak_tiles):
            gap.peak_tile = float(value)
    if signed_diffs and len(signed_diffs) == n:
        for gap, value in zip(gaps, signed_diffs):
            gap.signed_diff = float(value)
    if anchor_peaks and len(anchor_peaks) == n:
        for gap, value in zip(gaps, anchor_peaks):
            gap.anchor_peak = float(value)
    if flow_res and len(flow_res) == n:
        for gap, value in zip(gaps, flow_res):
            gap.flow_res = float(value)
    if cam_mag and len(cam_mag) == n:
        for gap, value in zip(gaps, cam_mag):
            gap.cam_mag = float(value)
    if cam_jerk and len(cam_jerk) == n:
        for gap, value in zip(gaps, cam_jerk):
            gap.cam_jerk = float(value)
    if flow_valid and len(flow_valid) == n:
        for gap, value in zip(gaps, flow_valid):
            gap.flow_valid = int(value)
    if flow_p98 and len(flow_p98) == n:
        for gap, value in zip(gaps, flow_p98):
            gap.flow_p98 = float(value)

    # 多特征联合转场判别（兜底 scene_thr 之外的自适应补充）：
    # 21:9 加黑边封装成 16:9 或暗场切换时，全图平均 |ΔY| 会被黑边按比例打折到 13~19；
    # 若该间隙满足「中等全局跳变 + 邻域孤立主峰 + 稀疏光流断层 + 局部块/色彩突变」，仍判定为转场。
    if n >= 3 and scene_thr > 0.0:
        smart_floor = max(8.0, 0.50 * float(scene_thr))
        for i, gap in enumerate(gaps):
            if gap.cut or gap.diff < smart_floor:
                continue
            if gap.flow_valid < 0 or gap.peak_tile < 0.0:
                continue
            if gap.flow_valid > 4 or gap.peak_tile < 40.0 or gap.chroma < 4.0:
                continue
            adj_max = max((gaps[k].diff for k in (i - 1, i + 1) if 0 <= k < n), default=0.0)
            if gap.diff < 1.8 * adj_max:
                continue
            lo = max(0, i - 6)
            hi = min(n, i + 7)
            nbrs = [gaps[k].diff for k in range(lo, hi) if k != i]
            med = statistics.median(nbrs) if nbrs else 0.0
            if gap.diff >= 4.0 * max(med, 0.25):
                gap.cut = True
    return gaps


def shots_from(gaps: list[Gap]) -> list[tuple[int, int]]:
    """按转场切分，返回每个镜头的 ``[start_gap, end_gap)`` 区间。"""
    spans: list[tuple[int, int]] = []
    start = 0
    for gap in gaps:
        if gap.cut:
            if start < gap.index:
                spans.append((start, gap.index))
            start = gap.index + 1
    if start < len(gaps):
        spans.append((start, len(gaps)))
    return spans


def assign_shots(gaps: list[Gap], spans: list[tuple[int, int]]) -> None:
    """把镜头编号写回每个间隙（供曲线分段着色 / 诊断用）。"""
    for shot, (start, end) in enumerate(spans):
        for index in range(start, min(end, len(gaps))):
            gaps[index].shot = shot


def local_p90(diffs: list[float], index: int, half: int = 12) -> float:
    """``index`` 附近 ``±half`` 个间隙的 90 分位——「当地运动幅度」。"""
    if not diffs:
        return 0.0
    lo = max(0, index - half)
    hi = min(len(diffs), index + half + 1)
    if hi <= lo:
        return 0.0
    window = sorted(diffs[lo:hi])
    return window[int(len(window) * 0.9)]


def sliding_p90(values: list[float], half: int = 12) -> list[float]:
    """整段 O(N log W) 滑窗 90 分位，与逐点 ``local_p90(values, i, half)`` 逐位一致。"""
    n = len(values)
    if n == 0:
        return []
    out = [0.0] * n
    hi_init = min(n, half + 1)
    win = sorted(values[:hi_init])
    hi = hi_init
    lo = 0
    for i in range(n):
        target_hi = min(n, i + half + 1)
        while hi < target_hi:
            insort(win, values[hi])
            hi += 1
        target_lo = max(0, i - half)
        while lo < target_lo:
            v = values[lo]
            del win[bisect_left(win, v)]
            lo += 1
        out[i] = win[int(len(win) * 0.9)]
    return out


def _peak_tile_ok_local(pt: list[float], offset: int, refs: tuple[int, ...],
                        cap: float) -> bool:
    p_cur = pt[offset]
    if p_cur < 0.0:
        return True
    s = 0.0
    cnt = 0
    for k in refs:
        pk = pt[k]
        if pk >= 0.0:
            s += pk
            cnt += 1
    if cnt == 0:
        return True
    p_ref = s / cnt
    lim = 0.35 * p_ref
    if p_cur >= cap and p_cur > lim:
        return False
    return p_cur <= (cap if cap >= lim else lim)


def local_cadence_holds(spans: list[tuple[int, int]], gaps: list[Gap],
                        *, ratio: float = 2.0, half_window: int = 12,
                        local_peak_thr: float = 5.0) -> set[int]:
    """局部滑窗节拍检测：同时支持 30→60（一拍二）、20→60（一拍三）与 24→60（3:2）。

    相比旧版整镜头均值比，有四点本质提升：
    1. 滑窗局部判定：镜头中途相位翻转、或前端有 60fps 渐变时不会整段失效或跨界污染；
    2. 中位数 + 逐对一致性（≥75%）：天然抗单帧大尖峰，也拒绝 B 帧周期-4 伪波动；
    3. 逐点严格谷值校验：当前间隙必须明显低于紧邻峰位，防误杀相位切换处的真运动帧；
    4. 局部块能量守卫：当 30fps 背景叠着 60fps 前景动画时，谷位 ``peak_tile`` 仍然很大，
       自动放过以保留 60fps 前景流畅度。
    """
    holds: set[int] = set()
    eff_ratio = max(1.2, float(ratio))
    eff_ratio3 = max(eff_ratio * 1.1, 2.2)
    pt_cap = max(local_peak_thr * 0.9, 4.5) if local_peak_thr > 0 else 4.5

    for start, end in spans:
        length = end - start
        if length < 4:
            continue
        m = [gaps[k].effective_diff for k in range(start, end)]
        pt = [gaps[k].peak_tile for k in range(start, end)]
        has_pt = any(v >= 0.0 for v in pt)

        # ---- 预计算 O(1) 前缀和：周期 2 逐对一致性 ----
        pref2_0 = [0] * length
        pref2_1 = [0] * length
        acc0 = 0
        acc1 = 0
        for j in range(length - 1):
            a = m[j]
            b = m[j + 1]
            if (j & 1) == 0:
                if a < b:
                    acc0 += 1
                elif b < a:
                    acc1 += 1
            else:
                if b < a:
                    acc0 += 1
                elif a < b:
                    acc1 += 1
            pref2_0[j + 1] = acc0
            pref2_1[j + 1] = acc1

        # ---- 预计算 O(1) 前缀和：周期 3 周期一致性 ----
        pref3: list[list[int]] | None = None
        if length >= 6:
            p3_0 = [0] * (length + 1)
            p3_1 = [0] * (length + 1)
            p3_2 = [0] * (length + 1)
            a0 = a1 = a2 = 0
            lim3 = length - 2
            for j in range(length):
                if j < lim3:
                    mj = m[j]
                    if mj > m[j + 1] and mj > m[j + 2]:
                        r = j % 3
                        if r == 0:
                            a0 += 1
                        elif r == 1:
                            a1 += 1
                        else:
                            a2 += 1
                p3_0[j + 1] = a0
                p3_1[j + 1] = a1
                p3_2[j + 1] = a2
            pref3 = [p3_0, p3_1, p3_2]

        # ---- 预计算 O(1) 前缀和：周期 5 (3:2) 周期一致性 ----
        pref5: list[list[int]] | None = None
        if length >= 10:
            pref5 = [[0] * (length + 1) for _ in range(5)]
            acc5 = [0, 0, 0, 0, 0]
            lim5 = length - 4
            for j in range(length):
                if j < lim5:
                    a = m[j]
                    c = m[j + 2]
                    hi_min = a if a < c else c
                    b = m[j + 1]
                    d = m[j + 3]
                    e = m[j + 4]
                    lo_max = b if b > d else d
                    if e > lo_max:
                        lo_max = e
                    if hi_min > lo_max:
                        acc5[j % 5] += 1
                jp1 = j + 1
                pref5[0][jp1] = acc5[0]
                pref5[1][jp1] = acc5[1]
                pref5[2][jp1] = acc5[2]
                pref5[3][jp1] = acc5[3]
                pref5[4][jp1] = acc5[4]

        min_n2 = 2 if length < 8 else 3
        last_off = length - 1

        for offset in range(length):
            cur = m[offset]
            lo = offset - half_window
            if lo < 0:
                lo = 0
            hi = offset + half_window + 1
            if hi > length:
                hi = length

            # ---- ① 周期 2（30→60 / 一拍二：H, L 交替）----
            # 先过 O(1) 严格局部谷值 + O(1) 前缀和一致性，不通过直接零排序跳过
            if offset == 0:
                n_min = m[1]
                n_mean = n_min
                nbr_t: tuple[int, ...] = (1,)
            elif offset == last_off:
                n_min = m[last_off - 1]
                n_mean = n_min
                nbr_t = (last_off - 1,)
            else:
                vl = m[offset - 1]
                vr = m[offset + 1]
                n_min = vl if vl < vr else vr
                n_mean = 0.5 * (vl + vr)
                nbr_t = (offset - 1, offset + 1)

            if cur < n_min and cur <= 0.72 * n_mean:
                phase2 = offset & 1
                pairs_tot = hi - 1 - lo
                if pairs_tot > 0:
                    pref2 = pref2_0 if phase2 == 0 else pref2_1
                    pairs_ok = pref2[hi - 1] - pref2[lo]
                    if pairs_ok / pairs_tot >= 0.75:
                        lo_s = lo if (lo & 1) == phase2 else lo + 1
                        hi_s = lo if (lo & 1) != phase2 else lo + 1
                        lows2 = m[lo_s:hi:2]
                        highs2 = m[hi_s:hi:2]
                        if len(lows2) >= min_n2 and len(highs2) >= min_n2:
                            high_med = _fast_median(highs2)
                            if high_med >= 0.08:
                                low_med = _fast_median(lows2)
                                if high_med / (low_med if low_med > 1e-6 else 1e-6) >= eff_ratio:
                                    if (not has_pt) or _peak_tile_ok_local(pt, offset, nbr_t, pt_cap):
                                        holds.add(start + offset)
                                        continue

            # ---- ② 周期 3（20→60 / 一拍三：H, L, L）----
            if pref3 is not None:
                matched3 = False
                off_mod3 = offset % 3
                hi_m2 = hi - 2
                hi_m3 = hi - 3
                lo_mod3 = lo % 3
                for pk in (0, 1, 2):
                    if off_mod3 == pk:
                        continue
                    # O(1) 前缀和一致性最先过滤（非一拍三区 95%+ 直接跳过，零浮点与列表开销）
                    cyc_ok = pref3[pk][hi_m2] - pref3[pk][lo]
                    if cyc_ok < 2:
                        continue
                    first_pk = lo + (pk - lo_mod3) % 3
                    if first_pk > hi_m3:
                        continue
                    cyc_tot = (hi_m3 - first_pk) // 3 + 1
                    if cyc_tot < 2 or cyc_ok * 4 < cyc_tot * 3:
                        continue
                    cyc_pk = offset - ((offset - pk) % 3)
                    k0_ok = cyc_pk >= 0
                    k1_ok = cyc_pk + 3 < length
                    if k0_ok and k1_ok:
                        ref_val = 0.5 * (m[cyc_pk] + m[cyc_pk + 3])
                    elif k0_ok:
                        ref_val = m[cyc_pk]
                    elif k1_ok:
                        ref_val = m[cyc_pk + 3]
                    else:
                        continue
                    if cur > 0.65 * ref_val:
                        continue
                    highs3 = m[first_pk:hi:3]
                    if len(highs3) < 2:
                        continue
                    s1 = lo + (pk + 1 - lo) % 3
                    s2 = lo + (pk + 2 - lo) % 3
                    lows3 = m[s1:hi:3] + m[s2:hi:3]
                    if len(lows3) < 4:
                        continue
                    high_med = _fast_median(highs3)
                    if high_med < 0.08:
                        continue
                    low_med = _fast_median(lows3)
                    if high_med / (low_med if low_med > 1e-6 else 1e-6) < eff_ratio3:
                        continue
                    if has_pt:
                        pk_t = (cyc_pk, cyc_pk + 3) if (k0_ok and k1_ok) else ((cyc_pk,) if k0_ok else (cyc_pk + 3,))
                        if not _peak_tile_ok_local(pt, offset, pk_t, pt_cap):
                            continue
                    holds.add(start + offset)
                    matched3 = True
                    break
                if matched3:
                    continue

            # ---- ③ 周期 5（24→60 3:2 pulldown：H, L, H, L, L）----
            if pref5 is not None:
                hi_m4 = hi - 4
                hi_m5 = hi - 5
                lo_mod5 = lo % 5
                for base in (0, 1, 2, 3, 4):
                    rel = (offset - base) % 5
                    if rel == 0 or rel == 2:
                        continue
                    # O(1) 前缀和一致性最先过滤（非 3:2 区 95%+ 直接跳过）
                    cyc_ok = pref5[base][hi_m4] - pref5[base][lo]
                    if cyc_ok < 2:
                        continue
                    first_b = lo + (base - lo_mod5) % 5
                    if first_b > hi_m5:
                        continue
                    cyc_tot = (hi_m5 - first_b) // 5 + 1
                    if cyc_tot < 2 or cyc_ok * 4 < cyc_tot * 3:
                        continue
                    cyc_start = offset - rel
                    s_sum = 0.0
                    s_cnt = 0
                    if 0 <= cyc_start < length:
                        s_sum += m[cyc_start]
                        s_cnt += 1
                    if 0 <= cyc_start + 2 < length:
                        s_sum += m[cyc_start + 2]
                        s_cnt += 1
                    if 0 <= cyc_start + 5 < length:
                        s_sum += m[cyc_start + 5]
                        s_cnt += 1
                    if s_cnt == 0 or cur > 0.65 * (s_sum / s_cnt):
                        continue
                    h0 = lo + (base - lo) % 5
                    h2 = lo + (base + 2 - lo) % 5
                    highs5 = m[h0:hi:5] + m[h2:hi:5]
                    if len(highs5) < 4:
                        continue
                    l1 = lo + (base + 1 - lo) % 5
                    l3 = lo + (base + 3 - lo) % 5
                    l4 = lo + (base + 4 - lo) % 5
                    lows5 = m[l1:hi:5] + m[l3:hi:5] + m[l4:hi:5]
                    if len(lows5) < 6:
                        continue
                    high_med = _fast_median(highs5)
                    if high_med < 0.08:
                        continue
                    low_med = _fast_median(lows5)
                    if high_med / (low_med if low_med > 1e-6 else 1e-6) < eff_ratio3:
                        continue
                    if has_pt:
                        p5_refs = tuple(kk for kk in (cyc_start, cyc_start + 2, cyc_start + 5) if 0 <= kk < length)
                        if not _peak_tile_ok_local(pt, offset, p5_refs, pt_cap):
                            continue
                    holds.add(start + offset)
                    break
    return holds
