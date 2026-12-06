"""镜头自适应：滑窗节拍检测 + 去噪相对判据 + 多特征保护。

核心改进：
1. 有分块多特征（引擎路径）时，主判据使用 8x8 去噪块差 ``effective_diff``，
   天然压制 30→60 压制视频的 P/B 帧高频量化噪点；
2. 节拍检测升级为「局部滑窗 + 严格谷值 + 局部块守卫」，支持 30→60 / 20→60 / 3:2，
   抗中途相位翻转，也不误伤 60fps 渐变与前景叠加层；
3. 有多特征保护时不再依赖一刀切抹杀安静场景的固定 ``FLOOR = 0.15``：
   真正安静无变化的画面用极低静默地板（0.05）捕获并交由真静止段分离处理，
   而文字渐变/小图标变化由共享保护闸门兜住。
"""

from __future__ import annotations

from bisect import bisect_left, insort

from ..gap import Gap, local_cadence_holds, shots_from, sliding_p90
from .base import Thresholds, compute_cam_moving_mask, sharpen

__all__ = ['AdaptivePolicy']

HALF_WINDOW = 16       # 滑窗 ±16 个间隙（33 帧内可稳健覆盖连续 4~8 帧不规则运动重复）
RATIO_OF_LOCAL = 0.30  # 相对阈值：当地运动幅度的 30%
LEGACY_FLOOR = 0.15    # 无分块特征（ffmpeg 480p / 旧 CSV）时的兼容地板
RICH_FLOOR = 0.05      # 有分块特征时的真静默地板（渐变/小图标由保护闸门护住）
CEIL = 2.5             # 绝对上限（会与 dup_thr 取大）

# B2_gpu 相机运动补偿通道参数（全部归一化到 1080p 等效像素）
B2_NOISE_FLOOR = 0.22   # 重采样 / 仿射残差基线噪底（px）
B2_CADENCE_RATIO = 1.65 # B2 残差滑窗节拍峰谷比上限（压制/运镜下依然敏锐）
B2_REL_RATIO = 0.25     # 不规则低拍数回退相对比例
B2_REL_ABS_CAP = 1.50   # 相对回退绝对封顶（px），杜绝快速真 60fps 运动被误杀


def _apply_b2_camera_channel(
    hold: list[bool],
    gaps: list[Gap],
    spans: list[tuple[int, int]],
    opts: Thresholds,
    *,
    force_all: bool = False,
    cam_moving: list[bool] | None = None,
) -> None:
    """在相机运动激活区间（或 ``force_all=True`` 时全片）切入 B2_gpu 补偿残差判定（含防误杀收口）。

    收口要点：
    1. 光流追踪失效（``flow_valid < 12`` / ``flow_res < 0``）永不判为重复，且仅在连续有效光流子段内
       跑 B2 节拍检测，绝不用哨兵大值制造虚假峰位；
    2. 纯静态画面 + 60fps 运镜/缩放（``cam_moving`` 且局部 ``p90 < 1.8 × eff_noise``）永不判为重复；
       而在 ``force_all``（仅 B2）的静镜头真静止区（``not cam_moving`` 且残差在噪底内），正常判为保持帧；
    3. 相对回退必须同时满足绝对封顶（``<= 1.5px``）与严格局部谷值守卫，
       把真 60fps 误杀压到 <1%，同时保留 24→60 / 30→60 / 20→60 与不规则一拍三/四/五。
    """
    if cam_moving is None:
        cam_moving = compute_cam_moving_mask(gaps, opts, spans=spans)
    if (not force_all) and (not any(cam_moving)):
        return

    # 预提取光流有效标志与残差数组，消除内层百万次 property 分发
    has_f = [g.flow_res >= 0.0 and g.flow_valid >= 12 for g in gaps]
    fres = [g.flow_res for g in gaps]
    cmags = [g.cam_mag for g in gaps]

    # 仅把连续有效光流的片段送入 B2 节拍检测，消除旧哨兵值 999.0 制造假峰导致 1-in-3 丢点误杀
    b2_spans: list[tuple[int, int]] = []
    for start, end in spans:
        k = start
        while k < end:
            while k < end and not has_f[k]:
                k += 1
            s0 = k
            while k < end and has_f[k]:
                k += 1
            if k - s0 >= 4:
                b2_spans.append((s0, k))

    b2_cad: set[int] = set()
    if b2_spans:
        b2_gaps = [
            Gap(
                index=g.index,
                diff=(fres[idx] if has_f[idx] else 0.0),
                cut=g.cut,
                shot=g.shot,
            )
            for idx, g in enumerate(gaps)
        ]
        b2_ratio = min(max(1.2, float(opts.cadence_ratio)), B2_CADENCE_RATIO)
        b2_cad = local_cadence_holds(
            b2_spans, b2_gaps, ratio=b2_ratio, half_window=12, local_peak_thr=0.0,
        )

    for start, end in spans:
        # 镜头内 O(N log W) 维护 ±12 有效 flow_res 的有序滑窗
        win: list[float] = []
        hi = start
        lo = start
        for i in range(start, end):
            t_hi = i + 13 if i + 13 < end else end
            while hi < t_hi:
                if has_f[hi]:
                    insort(win, fres[hi])
                hi += 1
            t_lo = i - 12 if i - 12 > start else start
            while lo < t_lo:
                if has_f[lo]:
                    v = fres[lo]
                    del win[bisect_left(win, v)]
                lo += 1

            if (not force_all) and (not cam_moving[i]):
                continue
            if not has_f[i]:
                hold[i] = False
                continue

            if len(win) < 3:
                hold[i] = False
                continue
            loc_p90 = win[int(len(win) * 0.9)]
            cmag = cmags[i]
            if cmag < 0.0:
                cmag = 0.0
            elif cmag > 8.0:
                cmag = 8.0
            eff_noise = B2_NOISE_FLOOR * (1.0 + 0.12 * cmag)
            r = fres[i]

            # 纯静态画面 + 60fps 运镜/缩放：无真实主体残差峰，绝不判重；
            # 仅 B2 模式下静镜头纯静止画面则按噪底判重（交由真静止段分离处理）
            if loc_p90 < eff_noise * 1.8:
                hold[i] = (not cam_moving[i]) and (r <= eff_noise * 1.15)
                continue

            has_l = (i > start and has_f[i - 1])
            has_r = (i + 1 < end and has_f[i + 1])
            if has_l and has_r:
                nl = fres[i - 1]
                nr = fres[i + 1]
                n_max = nl if nl > nr else nr
                n_min = nl if nl < nr else nr
                has_nbr = True
            elif has_l:
                n_max = n_min = fres[i - 1]
                has_nbr = True
            elif has_r:
                n_max = n_min = fres[i + 1]
                has_nbr = True
            else:
                n_max = n_min = 0.0
                has_nbr = False

            # ① 节拍谷位路（30→60 / 20→60 / 24→60 3:2）
            if i in b2_cad and has_nbr and n_max >= eff_noise * 1.6:
                hold[i] = True
                continue

            # ② 重采样噪底直判路（含不规则连续重复帧 1-in-3/4/5）
            if r <= eff_noise * 1.15:
                hold[i] = True
                continue

            # ③ 防误杀收口的相对回退路：绝对封顶 ≤1.5px + 严格局部谷值守卫
            rel_lim = B2_REL_RATIO * loc_p90
            if rel_lim > B2_REL_ABS_CAP:
                rel_lim = B2_REL_ABS_CAP
            if r <= rel_lim and has_nbr and r < n_min * 0.85:
                hold[i] = True
                continue

            hold[i] = False


class AdaptivePolicy:
    name = 'adaptive'

    def classify_with_cadence(
        self,
        gaps: list[Gap],
        opts: Thresholds,
        *,
        spans: list[tuple[int, int]] | None = None,
        cam_moving: list[bool] | None = None,
    ) -> tuple[list[bool], list[bool], set[int]]:
        if spans is None:
            spans = shots_from(gaps)
        has_flow = any(g.has_flow for g in gaps)
        if opts.b2_only and has_flow:
            hold = [False] * len(gaps)
            _apply_b2_camera_channel(
                hold, gaps, spans, opts, force_all=True, cam_moving=cam_moving,
            )
            return sharpen(hold), [bool(gap.cut) for gap in gaps], set()

        has_rich = any(g.has_features for g in gaps)
        diffs = [gap.effective_diff for gap in gaps]
        cadence = local_cadence_holds(
            spans, gaps,
            ratio=opts.cadence_ratio,
            half_window=12,
            local_peak_thr=opts.local_peak_thr,
        )
        ceiling = max(CEIL, opts.dup)      # dup_thr 在这里只当上限兜底
        floor = RICH_FLOOR if has_rich else LEGACY_FLOOR
        peak_thr = opts.local_peak_thr if (has_rich and opts.local_peak_thr > 0) else 0.0

        hold = [False] * len(gaps)
        for start, end in spans:
            p90s = sliding_p90(diffs[start:end], HALF_WINDOW)
            for offset, local in enumerate(p90s):
                index = start + offset
                threshold = RATIO_OF_LOCAL * local
                if threshold < floor:
                    threshold = floor
                if threshold > ceiling:
                    threshold = ceiling
                is_rel_hold = diffs[index] <= threshold
                if is_rel_hold and peak_thr > 0.0 and gaps[index].peak_tile >= peak_thr:
                    is_rel_hold = False
                hold[index] = is_rel_hold or (index in cadence)

        if opts.camera_comp and has_flow:
            _apply_b2_camera_channel(
                hold, gaps, spans, opts, force_all=False, cam_moving=cam_moving,
            )

        return sharpen(hold), [bool(gap.cut) for gap in gaps], cadence

    def classify(
        self,
        gaps: list[Gap],
        opts: Thresholds,
        *,
        spans: list[tuple[int, int]] | None = None,
        cam_moving: list[bool] | None = None,
    ) -> tuple[list[bool], list[bool]]:
        hold, cuts, _ = self.classify_with_cadence(
            gaps, opts, spans=spans, cam_moving=cam_moving,
        )
        return hold, cuts
