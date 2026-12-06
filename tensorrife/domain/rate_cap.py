"""源帧率上限与时间线手动区间覆写（纯领域层，仅用标准库）。

解决两类自动判定难以单靠阈值处理的问题：
1. 「源帧率上限」：已知视频本是 30fps / 24fps 却被压成 60fps（甚至叠加了 60fps 特效、
   全局渐变或缩放）时，将有效帧率压在设定上限以内，同时：
   * 完整保留转场检测（绝不跨转场抽帧）；
   * 保留比上限更低的运动拍数（一拍三/一拍四/一拍五）与真静止段（绝不强制减半）；
   * 对非整数倍压制（如 24→60 3:2 pulldown）优先结合既有重复帧/节拍判定锁定真实相位，
     仅在仍有超额密度的片段上以最优相位动态规划压到目标速率上限。
2. 「手动区间覆写」：在分析曲线上选中任意时间段，局部指定节奏规则与可选补帧模型：
   * ``inherit``：跟随全局节奏（可仅覆写该段的补帧模型，不打断全局上限/去重判定）；
   * ``native`` ：强制原帧率全保留（保护纯 60fps 特效不被压低）；
   * ``auto``   ：解除全局上限，按默认判定处理；
   * ``cap``    ：单独指定该段的帧率上限；
   * ``static`` ：强制标为真静止段（保留首尾边界，渲染零推理复制）。
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

from .gap import Gap, local_cadence_holds, shots_from
from .policy.base import (
    DetectionPolicy,
    Thresholds,
    compute_cam_moving_mask,
    detect_shake_protected,
)

__all__ = [
    'OVERRIDE_MODES',
    'OVERRIDE_MODELS',
    'RateOverride',
    'normalize_overrides',
    'override_to_dict',
    'override_from_dict',
    'effective_cap_fps',
    'resolve_cap_ratio',
    'apply_rate_cap_and_overrides',
    'resolve_keep_models',
]

OVERRIDE_MODES = ('inherit', 'native', 'auto', 'cap', 'static')
OVERRIDE_MODELS = ('4.17_lite', '4.22_lite', '4.26_heavy', 'gimm_fast', 'gimm_quality')


def _clean_model(value: object) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    return text if text in OVERRIDE_MODELS else None


@dataclass(frozen=True)
class RateOverride:
    """时间线上的单段手动规则（节奏覆写 + 可选模型覆写）。

    区间语义：``[start_frame, end_frame)``，对应间隙索引
    ``range(start_frame, min(end_frame, num_gaps))``。
    """

    start_frame: int
    end_frame: int
    mode: str = 'inherit'
    fps: float | None = None
    model: str | None = None

    def resolved_cap(self, source_fps: float) -> float:
        """``mode == 'cap'`` 时解析实际帧率上限（缺省取源帧率的一半）。"""
        if self.fps is not None and self.fps > 0:
            return float(self.fps)
        return max(1.0, float(source_fps) / 2.0)


def override_to_dict(item: RateOverride) -> dict[str, object]:
    """序列化为 JSON 友好字典。"""
    return {
        'start_frame': int(item.start_frame),
        'end_frame': int(item.end_frame),
        'mode': str(item.mode),
        'fps': (round(float(item.fps), 4)
                if item.mode == 'cap' and item.fps is not None and item.fps > 0
                else None),
        'model': _clean_model(item.model),
    }


def override_from_dict(data: object) -> RateOverride | None:
    """从字典反序列化，字段非法时返回 ``None``。"""
    if not isinstance(data, dict):
        return None
    mode = str(data.get('mode') or '').strip().lower()
    if mode not in OVERRIDE_MODES:
        return None
    try:
        start = int(data['start_frame'])
        end = int(data['end_frame'])
    except (KeyError, TypeError, ValueError):
        return None
    start = max(0, start)
    if end <= start:
        return None
    fps_val: float | None = None
    if mode == 'cap':
        raw_fps = data.get('fps')
        if raw_fps is not None:
            try:
                parsed = float(raw_fps)
                if math.isfinite(parsed) and parsed > 0:
                    fps_val = min(max(parsed, 1.0), 240.0)
            except (TypeError, ValueError):
                fps_val = None
    model_val = _clean_model(data.get('model'))
    return RateOverride(start_frame=start, end_frame=end,
                        mode=mode, fps=fps_val, model=model_val)


def normalize_overrides(overrides: list[RateOverride] | tuple[RateOverride, ...],
                        total_frames: int) -> list[RateOverride]:
    """裁剪越界、按「后者覆盖前者」拆分重叠区间，并按起点排序。

    输出保证互不重叠、起止有效，方便算法和 UI 曲线直接一一对应。
    """
    limit = max(0, int(total_frames))
    if limit <= 1 or not overrides:
        return []
    resolved: list[RateOverride] = []
    for raw in overrides:
        if raw.mode not in OVERRIDE_MODES:
            continue
        s = max(0, min(int(raw.start_frame), limit))
        e = max(0, min(int(raw.end_frame), limit))
        if e <= s:
            continue
        fps = (float(raw.fps) if raw.mode == 'cap' and raw.fps is not None
               and math.isfinite(raw.fps) and raw.fps > 0 else None)
        model = _clean_model(raw.model)
        cur = RateOverride(s, e, raw.mode, fps, model)
        next_list: list[RateOverride] = []
        for old in resolved:
            if old.end_frame <= cur.start_frame or old.start_frame >= cur.end_frame:
                next_list.append(old)
                continue
            if old.start_frame < cur.start_frame:
                next_list.append(RateOverride(
                    old.start_frame, cur.start_frame, old.mode, old.fps, old.model))
            if old.end_frame > cur.end_frame:
                next_list.append(RateOverride(
                    cur.end_frame, old.end_frame, old.mode, old.fps, old.model))
        next_list.append(cur)
        resolved = next_list
    resolved.sort(key=lambda o: (o.start_frame, o.end_frame))
    return resolved


def effective_cap_fps(source_fps: float, *,
                      enabled: bool,
                      mode: str = 'half',
                      custom_fps: float = 30.0) -> float | None:
    """根据全局配置解析生效的源帧率上限；未启用或上限不低于源帧率时返回 ``None``。"""
    if not enabled or source_fps <= 0:
        return None
    cap = (float(source_fps) / 2.0 if mode == 'half' else float(custom_fps))
    if not math.isfinite(cap) or cap <= 0 or cap >= source_fps - 1e-3:
        return None
    return cap


def resolve_cap_ratio(source_fps: float, cap_fps: float) -> float:
    """把 ``source_fps / cap_fps`` 规整为精确步长，妥善处理 NTSC（59.94 / 29.97 / 23.976）。

    例如 59.94fps 源片、用户输入名义上限 ``30`` 或 ``24``，
    会对齐到 ``60/30 = 2.0`` 与 ``60/24 = 2.5``，避免 ``59.94/30 = 1.998`` 向下取整成 1。
    """
    if source_fps <= 0 or cap_fps <= 0 or cap_fps >= source_fps - 1e-6:
        return 1.0
    ntsc_nom = round(source_fps * 1.001)
    if (ntsc_nom >= 2
            and abs(source_fps - ntsc_nom / 1.001) < 0.02
            and abs(cap_fps - round(cap_fps)) < 1e-3):
        nom_cap = round(cap_fps)
        if 1 <= nom_cap < ntsc_nom:
            return ntsc_nom / float(nom_cap)
    return source_fps / cap_fps


def _match_small_rational(ratio: float, max_window: int = 8,
                          tol: float = 0.015) -> tuple[int, int] | None:
    """寻找满足 ``|W / K - ratio| <= tol`` 且分母最小的 ``(W, K)``。

    典型命中：
    * 2.0 (30/60) → (2, 1)
    * 2.5 (24/60) → (5, 2)
    * 3.0 (20/60) → (3, 1)
    * 4.0 (15/60) → (4, 1)
    * 1.5 (40/60) → (3, 2)
    """
    if ratio <= 1.0 + 1e-6:
        return None
    best: tuple[float, int, int] | None = None
    for w in range(2, max_window + 1):
        k = int(round(w / ratio))
        if k < 1 or k >= w:
            continue
        if math.gcd(w, k) != 1:
            continue
        err = abs((w / k) - ratio)
        if err <= tol:
            cand = (err, w, k)
            if best is None or (cand[1] < best[1]) or (cand[1] == best[1] and cand[0] < best[0]):
                best = cand
    if best is None:
        return None
    return best[1], best[2]


def _dp_min_spacing(cand: list[bool], weights: list[float],
                    spacing: int, allow_t1: bool) -> set[int]:
    """整数倍上限（如 30/60 步长 2、20/60 步长 3）的 O(N) 最优相位选帧。

    局部索引 ``0`` 为段首锚点（始终保留）；在 ``1..L-1`` 中仅从 ``cand[t]=True`` 选帧，
    保证任意相邻两保留帧距 ``>= spacing``（当 ``allow_t1=True`` 时允许段首半拍 ``0→1``）。
    """
    length = len(cand)
    kept: set[int] = {0}
    if length <= 1:
        return kept
    step = max(2, int(spacing))
    # dp[t] = 考虑 0..t 时能获得的最大总得分（包含段首 0）
    dp = [0.0] * length
    take = [False] * length
    first_valid = 1 if allow_t1 else step
    for t in range(1, length):
        best_skip = dp[t - 1]
        best_take = -1.0
        if t >= first_valid and cand[t]:
            prev_idx = t - step
            base = dp[prev_idx] if prev_idx >= 0 else 0.0
            # 微弱等距奖励：全屏均匀 60fps 渐变/缩放时锁住干净周期，不乱飘
            bonus = 1e-4 if (prev_idx == 0 or (prev_idx > 0 and take[prev_idx])) else 0.0
            best_take = base + weights[t] + bonus
        if best_take > best_skip:
            dp[t] = best_take
            take[t] = True
        else:
            dp[t] = best_skip
            take[t] = False
    t = length - 1
    while t >= 1:
        if take[t]:
            kept.add(t)
            t -= step
        else:
            t -= 1
    return kept


def _dp_window_budget(cand: list[bool], weights: list[float],
                      window: int, budget: int, d_min: int,
                      allow_t1: bool) -> set[int]:
    """精确小窗预算状态 DP（核心用于 24→60 3:2 pulldown ``W=5, K=2, d_min=2`` 等）。

    约束：
    * 仅能保留 ``cand[t] == True`` 的候选帧（已判重复帧永不被复活）；
    * 任意相邻保留帧距 ``>= d_min``；
    * 任意连续 ``window`` 帧内最多保留 ``budget`` 帧。
    """
    length = len(cand)
    kept: set[int] = {0}
    if length <= 1:
        return kept

    hist_bits = window - 1
    full_mask = (1 << hist_bits) - 1
    low_d_mask = (1 << max(0, d_min - 1)) - 1

    # 仅枚举合法历史掩码（popcount <= budget 且内部间距 >= d_min）
    valid_masks: list[int] = []
    for m in range(1 << hist_bits):
        if m.bit_count() > budget:
            continue
        if d_min > 1:
            ok = True
            prev_b = -99
            for b in range(hist_bits):
                if (m >> b) & 1:
                    if b - prev_b < d_min:
                        ok = False
                        break
                    prev_b = b
            if not ok:
                continue
        valid_masks.append(m)

    mask_to_id = {m: idx for idx, m in enumerate(valid_masks)}
    num_states = len(valid_masks)
    neg_inf = -1e18

    # 预计算状态转移表
    skip_next = [mask_to_id[(m << 1) & full_mask] for m in valid_masks]
    take_next: list[int] = []
    take_bonus: list[float] = []
    for m in valid_masks:
        if m.bit_count() < budget and (m & low_d_mask) == 0:
            nm = ((m << 1) | 1) & full_mask
            take_next.append(mask_to_id.get(nm, -1))
            # 偏好恰好落在期望窗口边界的均匀节拍（如 24→60 的 2,3,2,3）
            at_ideal = 1 if (hist_bits > 0 and ((m >> (hist_bits - 1)) & 1)) else 0
            take_bonus.append(1e-4 if at_ideal else 0.0)
        else:
            take_next.append(-1)
            take_bonus.append(0.0)

    init_mask = 1
    init_id = mask_to_id.get(init_mask, 0)
    dp = [neg_inf] * num_states
    dp[init_id] = 0.0

    # 回溯表：每步每个状态记录 (前驱状态 id, 是否保留 t)
    back_prev: list[list[int]] = []
    back_take: list[list[bool]] = []

    for t in range(1, length):
        ndp = [neg_inf] * num_states
        bprev = [-1] * num_states
        btake = [False] * num_states
        can_take = cand[t]
        wt = weights[t]
        for s in range(num_states):
            cur = dp[s]
            if cur <= neg_inf * 0.5:
                continue
            # 转移 1：跳过 t
            ns = skip_next[s]
            if cur > ndp[ns]:
                ndp[ns] = cur
                bprev[ns] = s
                btake[ns] = False
            # 转移 2：保留 t
            if can_take:
                nt = take_next[s]
                bonus = take_bonus[s]
                # allow_t1 仅允许段首 0→1 一次半拍对齐（不抹除帧 0 在跳过 t=1 时的窗口计数）
                if nt < 0 and allow_t1 and t == 1 and s == init_id:
                    nt = init_id
                    bonus = 0.0
                if nt >= 0:
                    val = cur + wt + bonus
                    if val > ndp[nt]:
                        ndp[nt] = val
                        bprev[nt] = s
                        btake[nt] = True
        dp = ndp
        back_prev.append(bprev)
        back_take.append(btake)

    best_s = max(range(num_states), key=lambda s: dp[s])
    if dp[best_s] <= neg_inf * 0.5:
        return kept
    s = best_s
    for t in range(length - 1, 0, -1):
        step_idx = t - 1
        if back_take[step_idx][s]:
            kept.add(t)
        s = back_prev[step_idx][s]
    return kept


def _solve_general_cap(cand: list[bool], weights: list[float],
                       ratio: float, source_fps: float,
                       allow_t1: bool) -> set[int]:
    """任意非小分母上限（如 25/60 = 5/12、17/60）的通用两阶段压限。

    1. 先用 ``d_min = floor(ratio)`` 做最优间距 DP，消除明显超密聚集；
    2. 再用合理窗口 ``(W, K)``（由 ``Fraction(1/ratio).limit_denominator`` 给出）
       从超额窗口里删去得分最低、且删除后间距最均衡的保留帧。
    """
    d_min = max(1, int(math.floor(ratio + 1e-6)))
    if d_min >= 2:
        kept = _dp_min_spacing(cand, weights, d_min, allow_t1)
    else:
        kept = {0} | {t for t in range(1, len(cand)) if cand[t]}

    max_den = max(12, int(round(source_fps))) if source_fps > 0 else 60
    frac = Fraction(1.0 / ratio).limit_denominator(max_den)
    window = max(2, frac.denominator)
    budget = max(1, frac.numerator)
    if budget >= window:
        return kept

    vals = sorted(kept)
    m = len(vals)
    if m <= budget:
        return kept

    # 单趟 O(N·W) 双向链表滑窗：删除当前超限窗 [left..right] 内最低能量帧不会让任何更左的窗口超限，
    # 因此无需每次从 0 重扫或 O(N) list.pop，且淘汰顺序与全量重扫完全等价。
    prv = [i - 1 for i in range(m)]
    nxt = [i + 1 if i + 1 < m else -1 for i in range(m)]
    alive = [True] * m
    left = 0
    right = 0
    count = 1
    while right != -1:
        r_val = vals[right]
        while left != -1 and r_val - vals[left] >= window:
            left = nxt[left]
            count -= 1
        if count > budget:
            victim = -1
            best_w = 0.0
            best_span = 0
            p = left
            while True:
                f = vals[p]
                if f > 0:
                    pp = prv[p]
                    pn = nxt[p]
                    span_nbr = (vals[pn] - vals[pp]) if (pp != -1 and pn != -1) else 10**6
                    wf = weights[f]
                    if victim == -1 or wf < best_w or (wf == best_w and span_nbr < best_span):
                        victim = p
                        best_w = wf
                        best_span = span_nbr
                if p == right:
                    break
                p = nxt[p]
            if victim != -1:
                alive[victim] = False
                vp = prv[victim]
                vn = nxt[victim]
                if vp != -1:
                    nxt[vp] = vn
                if vn != -1:
                    prv[vn] = vp
                count -= 1
                if victim == left:
                    left = vn
                if victim == right:
                    right = vn
                    if right != -1:
                        count += 1
                    continue
        right = nxt[right]
        if right != -1:
            count += 1
    return {vals[i] for i in range(m) if alive[i]}


def _select_capped_frames(cand: list[bool], weights: list[float],
                          source_fps: float, cap_fps: float) -> set[int]:
    """在单段 ``[0..L-1]`` 内根据 ``cap_fps`` 选出最优保留帧集合。"""
    length = len(cand)
    if length <= 1 or cap_fps <= 0 or source_fps <= 0 or cap_fps >= source_fps - 1e-3:
        return {0} | {t for t in range(1, length) if cand[t]}

    ratio = resolve_cap_ratio(source_fps, cap_fps)
    if ratio <= 1.0 + 1e-4:
        return {0} | {t for t in range(1, length) if cand[t]}

    # 若段首第 0 帧恰好落在上一周期尾巴上（既有判定已明确标出 t=1 为真变化、t=2 为重复），
    # 允许段首 0→1 一次半拍对齐，从而避免把 t=1 整帧错位丢掉。
    allow_t1 = (length >= 3 and cand[1] and not cand[2])

    # ① 纯整数倍（如 30/60 → 2、20/60 → 3、15/60 → 4、10/60 → 6）
    nearest_int = round(ratio)
    if nearest_int >= 2 and abs(ratio - nearest_int) <= 0.015:
        return _dp_min_spacing(cand, weights, nearest_int, allow_t1)

    # ② 常见小分母有理比（重点覆盖 24/60 = 2/5 3:2 pulldown、40/60 = 2/3、45/60 = 3/4 等）
    small = _match_small_rational(ratio, max_window=8, tol=0.015)
    if small is not None:
        window, budget = small
        d_min = max(1, window // budget)
        return _dp_window_budget(cand, weights, window, budget, d_min, allow_t1)

    # ③ 任意其他比例（如 25/60 = 5/12、17/60 等）
    return _solve_general_cap(cand, weights, ratio, source_fps, allow_t1)


def _compute_relaxed_hold(
    gaps: list[Gap],
    opts: Thresholds,
    policy: DetectionPolicy,
    *,
    spans: list[tuple[int, int]] | None = None,
    cam_moving: list[bool] | None = None,
) -> list[bool]:
    """在「源帧率上限」区间内结合既有重复帧/节拍判定：放开局部块峰值否决，保留主画面节拍。

    好处：
    * 30→60 / 20→60 / 24→60（3:2）叠加小面积 60fps 特效时，既有滑窗节拍检测
      直接基于 8×8 去噪块差锁定精确相位（包括 24→60 的 2-3-2-3）；
    * 运动中的一拍三/一拍四/一拍五与静止段也会直接被标为重复帧，绝不会被强行抬回上限；
    * 同时保护节拍峰位不被邻近未切开的镜头大跳变连带误杀。
    """
    n = len(gaps)
    if n == 0:
        return []
    no_peak_gaps = [
        Gap(
            index=g.index,
            diff=g.diff,
            chroma=g.chroma,
            box_diff=g.box_diff,
            peak_tile=-1.0,
            signed_diff=g.signed_diff,
            anchor_peak=-1.0,
            flow_res=g.flow_res,
            cam_mag=g.cam_mag,
            cam_jerk=g.cam_jerk,
            flow_valid=g.flow_valid,
            cut=g.cut,
            shot=g.shot,
        )
        for g in gaps
    ]
    relaxed_opts = Thresholds(
        dup=opts.dup,
        scene=opts.scene,
        chroma=opts.chroma,
        adaptive=opts.adaptive,
        local_peak_thr=0.0,
        fade_drift_thr=0.0,
        cadence_ratio=opts.cadence_ratio,
        static_min_run=opts.static_min_run,
        static_protect=opts.static_protect,
        camera_comp=opts.camera_comp,
        b2_only=opts.b2_only,
        shake_protect_thr=0.0,  # 源帧率上限模式下服从上限（优先压到 ≤cap_fps）
    )
    if spans is None:
        spans = shots_from(no_peak_gaps)
    cadence: set[int] | None = None
    if hasattr(policy, 'classify_with_cadence'):
        hold, _cuts, cadence = policy.classify_with_cadence(
            no_peak_gaps, relaxed_opts, spans=spans, cam_moving=cam_moving,
        )
    else:
        hold, _cuts = policy.classify(no_peak_gaps, relaxed_opts)
    hold = list(hold)

    # 自适应模式下保护已被节拍检出的峰位（防止高转场阈值下邻近镜头切换拉爆 local_p90 误杀慢动峰位）
    if opts.adaptive:
        if cadence is None:
            cadence = local_cadence_holds(
                spans, no_peak_gaps,
                ratio=opts.cadence_ratio,
                half_window=12,
                local_peak_thr=0.0,
            )
        if cadence:
            for i in range(n):
                if not hold[i] or i in cadence or gaps[i].cut:
                    continue
                cur_d = gaps[i].effective_diff
                if cur_d < 0.12:
                    continue
                nbr_vals = [
                    gaps[k].effective_diff
                    for k in (i - 1, i + 1)
                    if 0 <= k < n and k in cadence and not gaps[k].cut
                ]
                if nbr_vals and cur_d >= 2.0 * max(nbr_vals):
                    hold[i] = False

    return hold


def apply_rate_cap_and_overrides(
    gaps: list[Gap],
    *,
    source_fps: float,
    normal_hold: list[bool],
    cut_mask: list[bool],
    protected_mask: list[bool],
    opts: Thresholds,
    policy: DetectionPolicy,
    global_cap_fps: float | None = None,
    overrides: list[RateOverride] | tuple[RateOverride, ...] = (),
    spans: list[tuple[int, int]] | None = None,
    cam_moving: list[bool] | None = None,
    shake_mask: list[bool] | None = None,
) -> tuple[list[bool], list[bool], list[bool]]:
    """按「全局源帧率上限 + 曲线手动区间覆写」统一生成最终掩码。

    返回 ``(final_hold, forced_static, forced_native)``：
    * ``final_hold``   ：逐间隙是否视为非变化帧（重复帧或静止帧）；
    * ``forced_static``：用户手动指定为 ``static`` 的间隙；
    * ``forced_native``：用户手动指定为 ``native``（原帧率全保留）的间隙。
    """
    n = len(gaps)
    total_frames = n + 1
    norm_ov = normalize_overrides(overrides, total_frames)
    rhythm_ov = [o for o in norm_ov if o.mode != 'inherit']
    has_global_cap = (global_cap_fps is not None
                      and math.isfinite(global_cap_fps)
                      and 0.0 < global_cap_fps < source_fps - 1e-3)
    has_cap_ov = any(o.mode == 'cap' for o in rhythm_ov)

    if not has_global_cap and not rhythm_ov:
        return list(normal_hold), [False] * n, [False] * n

    # 1. 为每个间隙分配规则：(mode, cap_fps)；inherit 区间保持全局规则且不切段
    default_rule: tuple[str, float | None] = (
        ('cap', float(global_cap_fps)) if has_global_cap else ('auto', None)
    )
    gap_rules: list[tuple[str, float | None]] = [default_rule] * n
    for ov in rhythm_ov:
        g_start = max(0, min(ov.start_frame, n))
        g_end = max(0, min(ov.end_frame, n))
        rule = (ov.mode, ov.resolved_cap(source_fps) if ov.mode == 'cap' else None)
        for g in range(g_start, g_end):
            gap_rules[g] = rule

    need_cap = has_global_cap or has_cap_ov
    if need_cap:
        if spans is None:
            spans = shots_from(gaps)
        if cam_moving is None:
            cam_moving = (compute_cam_moving_mask(gaps, opts, spans=spans)
                          if opts.adaptive else [False] * n)
        if shake_mask is None:
            shake_mask = detect_shake_protected(gaps, opts)
        relaxed_hold = _compute_relaxed_hold(
            gaps, opts, policy, spans=spans, cam_moving=cam_moving,
        )
    else:
        relaxed_hold = list(normal_hold)
        cam_moving = [False] * n
        shake_mask = [False] * n

    final_hold = list(normal_hold)
    forced_static = [False] * n
    forced_native = [False] * n

    # 2. 按「转场硬边界 ∪ 规则切换边界」切出每个同质子段独立求解
    seg_start = 0
    while seg_start < n:
        if cut_mask[seg_start]:
            final_hold[seg_start] = False
            seg_start += 1
            continue
        rule = gap_rules[seg_start]
        seg_end = seg_start + 1
        while seg_end < n and not cut_mask[seg_end] and gap_rules[seg_end] == rule:
            seg_end += 1

        mode, cap_fps = rule
        if mode == 'auto':
            for g in range(seg_start, seg_end):
                final_hold[g] = bool(normal_hold[g])
        elif mode == 'native':
            for g in range(seg_start, seg_end):
                final_hold[g] = False
                forced_native[g] = True
        elif mode == 'static':
            for g in range(seg_start, seg_end):
                final_hold[g] = True
                forced_static[g] = True
        elif mode == 'cap':
            # 子段包含帧 f = seg_start .. seg_end（局部索引 t = 0 .. L-1，L = seg_end - seg_start + 1）
            seg_len = seg_end - seg_start
            cand = [True] * (seg_len + 1)
            weights = [0.0] * (seg_len + 1)
            for t in range(1, seg_len + 1):
                g_idx = seg_start + t - 1
                g_obj = gaps[g_idx]
                is_hold = bool(relaxed_hold[g_idx])
                # 静镜头下被「单向文字渐变 / 呼吸漂移 / 色度跳变」保护（非 PeakTile / 非震屏）的间隙
                # 仍允许进入候选集并由上限 DP 抽到 ≤cap_fps，防止慢速文字渐变被抹成静止；
                # 运镜/震屏区间服从「源帧率上限」优先级，并优先采用 B2_gpu 补偿残差做相位打分。
                non_peak_prot = (
                    protected_mask[g_idx]
                    and (not shake_mask[g_idx])
                    and (not cam_moving[g_idx])
                    and (opts.local_peak_thr <= 0.0
                         or g_obj.peak_tile < 0.0
                         or g_obj.peak_tile < opts.local_peak_thr)
                )
                cand[t] = (not is_hold) or non_peak_prot
                if cam_moving[g_idx] and g_obj.has_flow:
                    score = g_obj.flow_res
                else:
                    score = g_obj.effective_diff
                    if score < 0.02 and non_peak_prot:
                        score = 0.02
                weights[t] = max(score, 0.005)
            eff_cap = cap_fps if cap_fps is not None else (source_fps / 2.0)
            kept_local = _select_capped_frames(cand, weights, source_fps, eff_cap)
            for t in range(1, seg_len + 1):
                g_idx = seg_start + t - 1
                final_hold[g_idx] = (t not in kept_local)

        seg_start = seg_end

    # 转场永远不为 hold/static
    for i, is_cut in enumerate(cut_mask):
        if is_cut:
            final_hold[i] = False
            forced_static[i] = False

    return final_hold, forced_static, forced_native


def resolve_keep_models(
    keep: list[int],
    overrides: list[RateOverride] | tuple[RateOverride, ...],
    total_frames: int,
    *,
    static_keep: set[int] | frozenset[int] = frozenset(),
) -> dict[int, str]:
    """按手动区间的 ``model`` 覆写，为调度表的每个有效保留帧间隙分配补帧模型。

    返回值以「后一保留帧索引 ``cur_frame``」为键，与 ``schedule.csv`` 的
    ``Chroma`` / ``Static`` / ``Model`` 列语义完全一致（描述 ``[prev_frame, cur_frame)``）。
    未命中任何模型覆写的间隙不写入字典（渲染时使用全局 ``--model``）。
    """
    if len(keep) < 2 or not overrides:
        return {}
    norm_ov = normalize_overrides(overrides, total_frames)
    model_ovs = [o for o in norm_ov if o.model in OVERRIDE_MODELS]
    if not model_ovs:
        return {}
    out: dict[int, str] = {}
    j = 0
    m = len(model_ovs)
    for idx in range(1, len(keep)):
        prev_f = keep[idx - 1]
        cur_f = keep[idx]
        if cur_f in static_keep or cur_f <= prev_f:
            continue
        while j < m and model_ovs[j].end_frame <= prev_f:
            j += 1
        best_model: str | None = None
        best_overlap = 0
        k = j
        while k < m and model_ovs[k].start_frame < cur_f:
            ov = model_ovs[k]
            overlap = min(ov.end_frame, cur_f) - max(ov.start_frame, prev_f)
            if overlap > best_overlap:
                best_overlap = overlap
                best_model = ov.model
            k += 1
        if best_model is not None:
            out[cur_f] = best_model
    return out
