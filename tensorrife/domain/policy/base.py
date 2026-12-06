"""判定策略的公共契约与共享保护闸门。

一个「策略」只做一件事：吃进 ``Gap`` 列表，吐出 ``(hold_mask, cut_mask)``。
建表（算插入数、真静止边界保留、写 CSV）留在 `tensorrife/schedule_build.py`。

共享闸门放在策略之外，因为它们和"用哪种判据"无关，全局阈值与镜头自适应都要过：
1. 色度闸门（等亮度换色）
2. 局部变化闸门（静止说明页上的小图标 / 逐字弹出文字 / 局部 UI 变化）
3. 单向渐变与锚点累积漂移闸门（纯黑背景文字淡入淡出 / 微弱呼吸小图标）
4. 真静止段分离（连续真静止画面保留首尾边界，渲染期零推理复制）
"""

from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Protocol

from ..gap import Gap, shots_from

__all__ = [
    'CHROMA_THR',
    'LOCAL_PEAK_THR',
    'FADE_DRIFT_THR',
    'CADENCE_RATIO',
    'STATIC_MIN_RUN',
    'CAMERA_COMP',
    'B2_ONLY',
    'SHAKE_PROTECT_THR',
    'CAM_ACTIVE_THR',
    'Thresholds',
    'DetectionPolicy',
    'apply_chroma_gate',
    'compute_cam_moving_mask',
    'detect_shake_protected',
    'detect_protected_active',
    'classify_static_runs',
    'sharpen',
]

CHROMA_THR = 4.0       # mean|ΔU|+mean|ΔV| 超过它就不算"相同内容"（纯噪声约 0~2）
LOCAL_PEAK_THR = 5.0   # 32x32 局部 4x4 去噪块超额差 ≥ 此值视为有效局部变化（小图标/逐字文字）
FADE_DRIFT_THR = 3.0   # 相对锚点帧的局部累积漂移 / 单向渐变保护阈值（文字淡入淡出/呼吸图标）
CADENCE_RATIO = 2.0    # 滑窗节拍检测的峰/谷中位数比值（30→60 / 20→60 / 3:2）
STATIC_MIN_RUN = 8     # 连续多少帧无运动/局部变化/漂移才划为「真静止段」（避开 4~6 帧一拍五/六运动重复）
CAMERA_COMP = True     # 默认开启 B2_gpu 相机运动补偿（平滑运镜/缩放穿透识别 30/24fps 底片）
B2_ONLY = False        # 仅使用 B2_gpu 光流补偿通道判定（停用 B0 像素/分块判定与局部保护）
SHAKE_PROTECT_THR = 2.0  # 相机二阶急转强度（1080p px）≥ 此值视为剧烈震屏，自动保留原 60fps（0=关闭）
CAM_ACTIVE_THR = 0.35  # 4 角平均相机位移 ≥ 此值视为存在明显镜头运动（触发 B2 通道与防静止误冻）


@dataclass(frozen=True)
class Thresholds:
    """一次判定用到的全部参数。冻结的，策略不能改它。"""

    dup: float = 1.0
    scene: float = 20.0
    chroma: float = CHROMA_THR
    adaptive: bool = False
    # 高级判定微调参数（默认即开箱即用的推荐值，UI 里折叠收纳）
    local_peak_thr: float = LOCAL_PEAK_THR
    fade_drift_thr: float = FADE_DRIFT_THR
    cadence_ratio: float = CADENCE_RATIO
    static_min_run: int = STATIC_MIN_RUN
    static_protect: bool = True
    camera_comp: bool = CAMERA_COMP
    b2_only: bool = B2_ONLY
    shake_protect_thr: float = SHAKE_PROTECT_THR


class DetectionPolicy(Protocol):
    """判定策略接口。返回的两个掩码长度都等于间隙数。"""

    name: str

    def classify(self, gaps: list[Gap],
                 opts: Thresholds) -> tuple[list[bool], list[bool]]:
        ...


def apply_chroma_gate(hold: list[bool], gaps: list[Gap],
                      opts: Thresholds) -> list[bool]:
    """色度闸门：亮度像静止、但颜色在变 → 不算重复帧。

    放在策略之外，是因为它和"用哪种判据"无关：任何策略都要过这道闸门。
    """
    if not any(gap.chroma for gap in gaps):
        return hold
    return [flag and gap.chroma <= opts.chroma for flag, gap in zip(hold, gaps)]


def _is_deep_cadence_valley(gaps: list[Gap], i: int, start: int, end: int) -> bool:
    """判断 ``i`` 在 ``peak_tile`` 和 ``effective_diff`` 上是否都远低于紧邻两侧。

    仅用于防止极重压制下运动边缘偶尔冲过 ``local_peak_thr`` 的单个噪声谷位被误保护。
    """
    if i <= start or i >= end - 1:
        return False
    p_cur = gaps[i].peak_tile
    p_prev = gaps[i - 1].peak_tile
    p_next = gaps[i + 1].peak_tile
    if p_cur < 0.0 or p_prev < 0.0 or p_next < 0.0:
        return False
    m_cur = gaps[i].effective_diff
    m_prev = gaps[i - 1].effective_diff
    m_next = gaps[i + 1].effective_diff
    return (p_cur * 4.5 <= min(p_prev, p_next)
            and m_cur * 3.0 <= min(m_prev, m_next))


def _mark_signed_fades(gaps: list[Gap], spans: list[tuple[int, int]],
                       protected: list[bool], drift_thr: float) -> None:
    """全图单向渐变保护：连续同号 ``signed_diff`` 且高方向性 → 保纯黑文字渐变与全屏淡入淡出。

    压制噪声正负抵消（|SignedY|/Y 很低且符号随机跳变）；
    单向淡入/淡出时 |SignedY|/Y ≈ 0.7~1.0 且连续多帧同号累加。
    若是 30→60 步进式渐变（0, +0.04, 0, +0.04），零步进帧 |SignedY|≈0 不会被保护，
    因此仍会被去重插成丝滑 60fps 渐变。
    """
    scale = max(0.15, drift_thr / 3.0)
    min_step = 0.0025
    min_dir = 0.62
    min_sum = 0.06 * scale

    for start, end in spans:
        i = start
        while i < end:
            g = gaps[i]
            sign = 1 if g.signed_diff >= min_step else (-1 if g.signed_diff <= -min_step else 0)
            if sign == 0 or abs(g.signed_diff) / max(g.diff, 1e-6) < min_dir:
                i += 1
                continue
            # 向右扩展同号渐变段（容忍单帧 8-bit 量化步进导致的微小凹陷，但不把零步进帧标为保护）
            run_steps: list[int] = [i]
            total = g.signed_diff
            j = i + 1
            while j < end:
                gj = gaps[j]
                sj = (1 if gj.signed_diff >= min_step
                      else (-1 if gj.signed_diff <= -min_step else 0))
                if sj == sign and abs(gj.signed_diff) / max(gj.diff, 1e-6) >= min_dir:
                    run_steps.append(j)
                    total += gj.signed_diff
                    j += 1
                    continue
                # 容忍 1 帧极小量化停顿（diff < 0.008 且下一帧延续同号渐变）
                if (gj.diff < 0.008 and j + 1 < end):
                    gn = gaps[j + 1]
                    sn = (1 if gn.signed_diff >= min_step
                          else (-1 if gn.signed_diff <= -min_step else 0))
                    if sn == sign and abs(gn.signed_diff) / max(gn.diff, 1e-6) >= min_dir:
                        # 若该微小帧本身也是同号高方向性（如 8-bit 舍入步进 -0.0029），顺带保留
                        if (gj.signed_diff * sign > 0.0008
                                and abs(gj.signed_diff) / max(gj.diff, 1e-6) >= min_dir):
                            run_steps.append(j)
                            total += gj.signed_diff
                        j += 1
                        continue
                break
            if ((len(run_steps) >= 3 and abs(total) >= min_sum)
                    or (len(run_steps) >= 2 and abs(total) >= 0.15 * scale)):
                for k in run_steps:
                    protected[k] = True
            i = j


def _mark_anchor_drift(gaps: list[Gap], spans: list[tuple[int, int]],
                       protected: list[bool], drift_thr: float) -> None:
    """相对锚点累积漂移保护：区分「静止页微弱呼吸小图标 / 极慢文字渐变」与「真静止」。

    真静止画面（哪怕有编码噪点）相对锚点帧的 ``anchor_peak`` 不会持续累积或周期起伏；
    静止说明页的微弱呼吸图标（每帧 Y 仅 0.001~0.005）相对锚点会平稳爬升/振荡 4~15 灰阶。
    只在「连续安静微动段（≥3 帧）」内触发，绝不跨界吞进 30→60 运动帧的谷位。
    """
    if not any(g.anchor_peak >= 0.0 for g in gaps):
        return

    for start, end in spans:
        # 按引擎锚点刷新边界切出「纯安静子段」：
        # 明显运动帧（diff >= 1.5 或 peak_tile >= 6.0）本身不属于安静漂移段，不纳入 [sub_start, sub_end)
        sub_start = start
        for k in range(start, end):
            g = gaps[k]
            is_big = (g.diff >= 1.5 or g.peak_tile >= 6.0)
            if is_big:
                if k > sub_start:
                    _scan_anchor_subspan(gaps, sub_start, k, protected, drift_thr)
                sub_start = k + 1
                continue
            hit_cap = g.anchor_peak >= 12.0
            sharp_reset = (
                k + 1 < end and gaps[k + 1].anchor_peak >= 0.0
                and g.anchor_peak >= 1.5
                and gaps[k + 1].anchor_peak < 0.5 * g.anchor_peak - 1.0
                and gaps[k + 1].peak_tile < 2.0
            )
            if hit_cap or sharp_reset or k == end - 1:
                _scan_anchor_subspan(gaps, sub_start, k + 1, protected, drift_thr)
                sub_start = k + 1


def _scan_anchor_subspan(gaps: list[Gap], sub_start: int, sub_end: int,
                         protected: list[bool], drift_thr: float) -> None:
    """在一个无锚点刷新的安静子段里，找出「持续微动（≥3 帧）且锚点峰谷差 ≥ drift_thr」的微段。"""
    if sub_end - sub_start < 3:
        return
    # 在子段内切出有微动贡献的连续微段（peak_tile >= 0.25，允许桥接 ≤2 帧波峰/波谷折返停顿）
    k = sub_start
    while k < sub_end:
        if gaps[k].peak_tile < 0.25 or gaps[k].anchor_peak < 0.0:
            k += 1
            continue
        r0 = k
        r1 = k
        quiet_gap = 0
        j = k + 1
        while j < sub_end:
            gj = gaps[j]
            if gj.anchor_peak < 0.0:
                break
            if gj.peak_tile >= 0.25:
                r1 = j
                quiet_gap = 0
            else:
                quiet_gap += 1
                if quiet_gap > 1:
                    break
            j += 1

        if r1 - r0 + 1 >= 3:
            # 基线锚点值：若微段紧贴子段起点（刚刷新完锚点），基线为 0；否则为微段前一帧的锚点值
            base_ap = 0.0 if r0 == sub_start else max(0.0, gaps[r0 - 1].anchor_peak)
            vals = [base_ap] + [gaps[t].anchor_peak for t in range(r0, r1 + 1)]
            ap_span = max(vals) - min(vals)
            if ap_span >= drift_thr:
                for t in range(r0, r1 + 1):
                    if gaps[t].peak_tile >= 0.15 or gaps[t].diff >= 0.0005:
                        protected[t] = True
        k = r1 + 1


def compute_cam_moving_mask(
    gaps: list[Gap],
    opts: Thresholds,
    *,
    spans: list[tuple[int, int]] | None = None,
) -> list[bool]:
    """判断哪些间隙处于「相机运动激活区间」（应切到 B2_gpu 补偿残差通道）。

    仅当 ``opts.camera_comp`` 开启、当前间隙带有效光流（``flow_valid >= 12``），
    且当前位移或局部 ±2 邻域中位相机位移 ≥ ``CAM_ACTIVE_THR`` 时置 True，
    避免慢摇/缩放时奇偶帧在 B0 与 B2 之间反复横跳，同时保证静镜头 100% 走纯 B0。
    """
    n = len(gaps)
    moving = [False] * n
    if (not (opts.camera_comp or opts.b2_only)) or n == 0 or not any(g.has_flow for g in gaps):
        return moving
    if spans is None:
        spans = shots_from(gaps)
    for start, end in spans:
        for i in range(start, end):
            g = gaps[i]
            if not g.has_flow:
                continue
            if g.cam_mag >= CAM_ACTIVE_THR:
                moving[i] = True
                continue
            lo = i - 2 if i - 2 > start else start
            hi = i + 3 if i + 3 < end else end
            mags = [gaps[k].cam_mag for k in range(lo, hi) if gaps[k].has_flow]
            if mags:
                mags.sort()
                nm = len(mags)
                mid = nm >> 1
                med = mags[mid] if (nm & 1) else 0.5 * (mags[mid - 1] + mags[mid])
                if med >= CAM_ACTIVE_THR:
                    moving[i] = True
    return moving


def detect_shake_protected(gaps: list[Gap], opts: Thresholds) -> list[bool]:
    """识别高频剧烈震屏间隙（高相机二阶急转强度 → 自动保留原 60fps，防拉平震屏）。"""
    n = len(gaps)
    shake = [False] * n
    if (not (opts.camera_comp or opts.b2_only)) or opts.shake_protect_thr <= 0.0 or n == 0:
        return shake
    thr = float(opts.shake_protect_thr)
    for i, g in enumerate(gaps):
        if (not g.cut) and g.has_flow and g.cam_mag >= CAM_ACTIVE_THR and g.cam_jerk >= thr:
            shake[i] = True
    return shake


def detect_protected_active(
    gaps: list[Gap],
    opts: Thresholds,
    *,
    spans: list[tuple[int, int]] | None = None,
    cam_moving: list[bool] | None = None,
    shake_mask: list[bool] | None = None,
) -> list[bool]:
    """判定哪些间隙存在必须保留的真实变化（色度 / 小图标局部变化 / 文字渐变 / 呼吸微动 / 剧烈震屏）。

    被标为 True 的间隙：
    * 不会被任何策略判成重复帧（``hold = False``）；
    * 不会被判成真静止段（``static = False``）；
    * 若其全局亮度差偏小，写入调度表 ``Chroma=1``（对渲染期 ``--skip-static`` 一票否决）。

    双通道协作：在有效平滑运镜/缩放区间（``cam_moving[i] == True``），B0 像素级
    ``PeakTile / Chroma / SignedY / AnchorPeak`` 会因镜头整体位移而处处触发，
    因此让位给 B2_gpu 补偿残差与剧烈震屏保护；静镜头区间 100% 沿用 B0 四道保护。
    """
    n = len(gaps)
    protected = [False] * n
    if not n:
        return protected

    if spans is None:
        spans = shots_from(gaps)
    has_rich = any(g.has_features for g in gaps)
    has_flow = any(g.has_flow for g in gaps)
    pure_b2 = bool(opts.b2_only and opts.adaptive and has_flow)
    if cam_moving is None:
        cam_moving = compute_cam_moving_mask(gaps, opts, spans=spans) if opts.adaptive else [False] * n
    if shake_mask is None:
        shake_mask = detect_shake_protected(gaps, opts)

    # 仅使用 B2 光流判定时，停用全部 B0 像素/分块保护闸门，仅保留 B2 剧烈震屏保护
    if not pure_b2:
        # ① 色度闸门（静镜头路径始终生效；平滑运镜区交由 B2 通道处理）
        for i, gap in enumerate(gaps):
            if (not gap.cut) and (not cam_moving[i]) and gap.chroma > opts.chroma:
                protected[i] = True

        if has_rich:
            # 仅在非运镜子段跑 B0 局部峰值 / 渐变 / 锚点漂移保护
            b0_spans: list[tuple[int, int]] = []
            for start, end in spans:
                k = start
                while k < end:
                    while k < end and cam_moving[k]:
                        k += 1
                    s0 = k
                    while k < end and not cam_moving[k]:
                        k += 1
                    if k > s0:
                        b0_spans.append((s0, k))

            # ② 局部变化闸门（小图标、字幕弹出、局部 UI 动画、60fps 前景叠加层）
            if opts.local_peak_thr > 0:
                for start, end in b0_spans:
                    for i in range(start, end):
                        g = gaps[i]
                        if g.peak_tile >= opts.local_peak_thr:
                            if not _is_deep_cadence_valley(gaps, i, start, end):
                                protected[i] = True

            # ③ 单向渐变闸门（纯黑背景文字淡入/淡出、全屏渐变）
            # ④ 相对锚点累积漂移闸门（静止说明页微弱呼吸小图标、极慢渐变）
            if opts.fade_drift_thr > 0 and b0_spans:
                _mark_signed_fades(gaps, b0_spans, protected, opts.fade_drift_thr)
                _mark_anchor_drift(gaps, b0_spans, protected, opts.fade_drift_thr)

    # ⑤ 剧烈震屏保护闸门（B2_gpu 相机二阶急转强度高 → 自动保留原 60fps）
    for i, is_shake in enumerate(shake_mask):
        if is_shake:
            protected[i] = True

    return protected


def classify_static_runs(hold: list[bool], cuts: list[bool],
                         protected: list[bool], gaps: list[Gap],
                         opts: Thresholds) -> list[bool]:
    """把 ``hold`` 里连续 ≥ ``static_min_run`` 且无局部/漂移变化的段落识别为「真静止段」。

    真静止段与运动重复帧的本质区别：
    * 运动重复帧（如 30→60 一拍二）：夹在运动之间，应删去并由 RIFE 补出平滑中间帧；
    * 真静止段（如 2 秒静止标题卡片、黑屏停顿）：删成单个大间隙会导致跨停顿形变或白跑几十次推理，
      应保留首尾边界帧，把中间标为 ``Static=1`` 供渲染零推理直接复制。
    """
    n = len(gaps)
    static = [False] * n
    if not opts.static_protect or opts.static_min_run <= 0 or n == 0:
        return static

    max_box = max(0.25, opts.dup)
    max_peak = opts.local_peak_thr if opts.local_peak_thr > 0 else 5.0

    i = 0
    has_flow = any(g.has_flow for g in gaps)
    pure_b2 = bool(opts.b2_only and opts.adaptive and has_flow)
    cam_on = bool(opts.camera_comp or opts.b2_only)
    while i < n:
        g = gaps[i]
        cam_block = cam_on and g.has_flow and g.cam_mag >= CAM_ACTIVE_THR
        is_cand = (hold[i] and not cuts[i] and not protected[i] and not cam_block
                   and (pure_b2 or (
                       g.effective_diff <= max_box
                       and (g.peak_tile < 0.0 or g.peak_tile < max_peak))))
        if not is_cand:
            i += 1
            continue
        j = i + 1
        while j < n:
            gj = gaps[j]
            cam_block_j = cam_on and gj.has_flow and gj.cam_mag >= CAM_ACTIVE_THR
            if (hold[j] and not cuts[j] and not protected[j] and not cam_block_j
                    and (pure_b2 or (
                        gj.effective_diff <= max_box
                        and (gj.peak_tile < 0.0 or gj.peak_tile < max_peak)))):
                j += 1
            else:
                break
        run_len = j - i
        if run_len >= opts.static_min_run:
            # 运动夹心守卫：若较短保持段（< max(12, 2*static_min_run)）紧夹在两个非转场明显运动跳变之间
            # （例如错误压制/12fps 导致的运动中 4~8 帧连续重复），属于低帧率运动重复而非真静止卡片，
            # 保留为 DUP 交给 RIFE 插平滑，绝不冻结成 STATIC。
            prev_motion = (i > 0 and not cuts[i - 1]
                           and gaps[i - 1].effective_diff >= 1.5)
            next_motion = (j < n and not cuts[j]
                           and gaps[j].effective_diff >= 1.5)
            short_cap = max(12, opts.static_min_run * 2)
            if not (run_len < short_cap and prev_motion and next_motion):
                for k in range(i, j):
                    static[k] = True
        i = j
    return static


def sharpen(hold: list[bool]) -> list[bool]:
    """把布尔列表规整成真正的 ``list[bool]``（策略里可能返回 numpy/生成器）。"""
    return [bool(flag) for flag in hold]
