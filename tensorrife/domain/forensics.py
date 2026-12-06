"""伪 60fps 鉴伪与烂帧定位/修复领域逻辑（纯标准库，可离线单测）。

对应 Benchmark 2 四通道无参考信号（由 GPU CUDA 核单趟计算、逐帧输出）：
* ``s1_sharp``      ：运动掩码区 3×3 Laplacian 锐度跌落
* ``s2_part``       ：5×5 椭圆 Top-Hat/Black-Hat 小粒子能量跌落
* ``s3_ghost``      ：线性混叠残影超额分
* ``s4_linear_dip`` ：三帧光流二阶加速度异常偏低 + FB 不一致

领域能力：
1. **全片、逐镜头与局部窗口鉴伪 + 奇偶锁相**（剔除转场前后 ±2 帧干扰，支持多镜头剪辑奇偶相位翻转）；
2. **Top-N 最可疑烂帧定位**（供时间线跳转核查与高亮标记）；
3. **双档修复调度生成**：
   * ``drop_parity``（全量重补）：丢弃锁定的假相位帧，其中破损严重帧（``s_fused >= bad_thr``）
     强制标记 ``forced_gimm``，在混合路由下确保走 GIMM-VFI-R-P；
   * ``bad_only``（仅修烂帧 / 外科手术模式）：仅丢弃破损严重的假相位帧（好帧原样保留零推理），
     且 **100% 强制路由给 GIMM-VFI-R-P** 精准重补！
   两种模式均尊重转场、真静止段与用户曲线手动区间（``RateOverride``）。
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
import math

from .gap import Gap, shots_from
from .rate_cap import RateOverride, normalize_overrides

__all__ = [
    'FAKE_SCORE_THR',
    'DEFAULT_BAD_FRAME_THR',
    'REPAIR_STRATEGIES',
    'REPAIR_PARITIES',
    'ForensicsData',
    'ChannelStat',
    'ShotForensics',
    'ForensicsReport',
    'RepairResult',
    'compute_fused_scores',
    'analyze_forensics',
    'build_repair_plan',
]

FAKE_SCORE_THR = 1.60
DEFAULT_BAD_FRAME_THR = 0.35
MIN_ORTHO_GROUP_VOTE = 0.30     # 空间(S1+S2)与时间(S3+S4)双组同向最小票数（防 B-pyramid / AV1 QP 误报）
MIN_FUSED_PARITY_GAP = 0.08     # 假/真相位 s_fused 中位数绝对差下限（过滤微小编码波动）
MIN_FUSED_PARITY_HI = 0.12      # 假相位 s_fused 中位数绝对值下限
MIN_SHOT_MOVING_FRAMES = 48     # 独立镜头触发鉴伪所需最少运动帧（~0.8s，避开闪切短镜头噪声）
MIN_FAKE_SHOT_COVERAGE = 0.25   # 整片未过阈但靠分镜头检出时，伪 60fps 镜头占全片运动帧的最低比例
LOCAL_WINDOW_FRAMES = 240      # 60fps 下取四秒证据，避免短时编码节拍干扰
LOCAL_WINDOW_STEP = 30
MIN_LOCAL_FAKE_SCORE = 3.20    # 局部扫描比整片投票更严格，避免多次扫描引入误报
REPAIR_STRATEGIES = ('drop_parity', 'bad_only')
REPAIR_PARITIES = ('auto', 'odd', 'even')


@dataclass
class ForensicsData:
    """逐帧无参考伪 60fps 鉴伪四通道信号（长度 = 总帧数 N）。"""

    s1_sharp: list[float] = field(default_factory=list)
    s2_part: list[float] = field(default_factory=list)
    s3_ghost: list[float] = field(default_factory=list)
    s4_linear_dip: list[float] = field(default_factory=list)
    mot_frac: list[float] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return min(
            len(self.s1_sharp),
            len(self.s2_part),
            len(self.s3_ghost),
            len(self.s4_linear_dip),
            len(self.mot_frac),
        )

    def valid(self) -> bool:
        return self.n_frames >= 6


@dataclass(frozen=True)
class ChannelStat:
    med_diff: float
    effect_d: float
    consistency: float


@dataclass(frozen=True)
class ShotForensics:
    """单个镜头（帧区间 [start_frame, end_frame] 闭区间）的独立鉴伪与奇偶锁相结果。"""

    shot_index: int
    start_frame: int
    end_frame: int
    is_fake: bool
    fake_parity: int      # 1=奇数帧假, 0=偶数帧假, -1=未锁定
    fake_score: float
    moving_frames: int


@dataclass
class ForensicsReport:
    """整片 + 逐镜头的伪 60fps 鉴伪诊断报告。"""

    n_frames: int
    is_fake: bool
    fake_parity: int                           # 全片投票相位，-1 表示未锁定全片
    fake_score: float
    s_fused: list[float] = field(default_factory=list)
    channel_stats: dict[str, ChannelStat] = field(default_factory=dict)
    shots: list[ShotForensics] = field(default_factory=list)
    # 逐帧有效假相位（1/0/-1），跨镜头支持相位翻转
    frame_fake_parity: list[int] = field(default_factory=list)
    # 按 s_fused 降序排列的可疑烂帧 [(frame_idx, score), ...]
    bad_frames: list[tuple[int, float]] = field(default_factory=list)

    @property
    def has_fake_frames(self) -> bool:
        return self.is_fake or any(p >= 0 for p in self.frame_fake_parity)

    @property
    def parity_label(self) -> str:
        phases = {p for p in self.frame_fake_parity if p >= 0}
        if len(phases) > 1:
            return '按区间锁相（奇偶混合）'
        parity = next(iter(phases), self.fake_parity)
        if parity == 1:
            return '奇数帧 (1,3,5…)'
        if parity == 0:
            return '偶数帧 (0,2,4…)'
        return '未检出'

    def top_bad_frames(self, limit: int | None = 12, min_score: float = 0.25) -> list[tuple[int, float]]:
        return [(f, s) for f, s in self.bad_frames if s >= min_score][:limit]


@dataclass
class RepairResult:
    """伪 60fps 修复模式产出的调度掩码与 GIMM 强制路由帧集。"""

    hold_mask: list[bool]
    forced_static: list[bool]
    forced_native: list[bool]
    forced_gimm_frames: set[int]               # 被丢弃且应由 GIMM-VFI-R-P 修复的源帧索引（落入相邻保留过渡）
    repaired_frames: int                       # 被丢弃重补的总帧数
    gimm_targeted_frames: int                  # 其中强制指向 GIMM 的破损帧数
    report: ForensicsReport | None = None


def compute_fused_scores(data: ForensicsData) -> list[float]:
    n = data.n_frames
    out = [0.0] * n
    for t in range(n):
        out[t] = (
            2.4 * max(0.0, data.s1_sharp[t])
            + 2.8 * max(0.0, data.s2_part[t])
            + 2.6 * max(0.0, data.s3_ghost[t])
            + 0.7 * max(0.0, data.s4_linear_dip[t])
        )
    return out


def _cut_blocked_frames(n_frames: int, cut_mask: list[bool] | None) -> set[int]:
    """转场前后 ±2 帧的三帧窗会跨镜头污染 S1..S4，投票与烂帧排名必须排除。"""
    blocked: set[int] = {0, 1, max(0, n_frames - 2), max(0, n_frames - 1)}
    if not cut_mask:
        return blocked
    for g_idx, is_cut in enumerate(cut_mask):
        if is_cut:
            # 间隙 g_idx 位于源帧 g_idx -> g_idx+1 之间
            for f in range(max(0, g_idx - 1), min(n_frames, g_idx + 3)):
                blocked.add(f)
    return blocked


def _fast_median(vals: list[float]) -> float:
    vals.sort()
    n = len(vals)
    mid = n >> 1
    return vals[mid] if (n & 1) else 0.5 * (vals[mid - 1] + vals[mid])


def _parity_stat(arr: list[float], valid_even: list[int], valid_odd: list[int]) -> ChannelStat:
    n_ev = len(valid_even)
    n_od = len(valid_odd)
    if n_ev < 5 or n_od < 5:
        return ChannelStat(0.0, 0.0, 0.5)
    ev = [arr[t] for t in valid_even]
    od = [arr[t] for t in valid_odd]
    s_ev = sum(ev)
    s_od = sum(od)
    s2_ev = sum(x * x for x in ev)
    s2_od = sum(x * x for x in od)
    mean_ev = s_ev / n_ev
    mean_od = s_od / n_od
    var_ev = max(0.0, s2_ev / n_ev - mean_ev * mean_ev)
    var_od = max(0.0, s2_od / n_od - mean_od * mean_od)
    std = math.sqrt(0.5 * (var_ev + var_od)) + 1e-6

    m = n_ev if n_ev < n_od else n_od
    ev_ord = list(ev)
    od_ord = list(od)
    med_ev = _fast_median(ev)
    med_od = _fast_median(od)
    diff = med_od - med_ev
    d = diff / std
    if diff >= 0.0:
        cons = sum(1 for k in range(m) if od_ord[k] > ev_ord[k]) / float(m)
    else:
        cons = sum(1 for k in range(m) if ev_ord[k] > od_ord[k]) / float(m)
    return ChannelStat(diff, d, cons)


def _vote_range(
    data: ForensicsData,
    start_f: int,
    end_f: int,
    blocked: set[int],
    s_fused: list[float],
    *,
    all_even: list[int] | None = None,
    all_odd: list[int] | None = None,
) -> tuple[bool, int, float, dict[str, ChannelStat], int]:
    if all_even is not None and all_odd is not None:
        valid_even = all_even[bisect_left(all_even, start_f):bisect_right(all_even, end_f)]
        valid_odd = all_odd[bisect_left(all_odd, start_f):bisect_right(all_odd, end_f)]
    else:
        valid_even = [
            t for t in range(start_f, end_f + 1)
            if (t & 1) == 0 and t not in blocked and data.mot_frac[t] >= 0.002
        ]
        valid_odd = [
            t for t in range(start_f, end_f + 1)
            if (t & 1) == 1 and t not in blocked and data.mot_frac[t] >= 0.002
        ]
    st_s1 = _parity_stat(data.s1_sharp, valid_even, valid_odd)
    st_s2 = _parity_stat(data.s2_part, valid_even, valid_odd)
    st_s3 = _parity_stat(data.s3_ghost, valid_even, valid_odd)
    st_s4 = _parity_stat(data.s4_linear_dip, valid_even, valid_odd)

    def _ch_vote(st: ChannelStat, min_mag: float) -> float:
        if abs(st.med_diff) <= min_mag:
            return 0.0
        sign = 1.0 if st.med_diff > 0.0 else -1.0
        return sign * min(3.0, abs(st.effect_d))

    v_spatial = 1.1 * _ch_vote(st_s1, 0.012) + 1.2 * _ch_vote(st_s2, 0.015)
    v_temporal = 1.3 * _ch_vote(st_s3, 0.015) + 1.0 * _ch_vote(st_s4, 0.020)
    total_vote = v_spatial + v_temporal
    score = abs(total_vote)

    # 双组正交交叉确认 + 绝对损坏幅度下限：
    # * x264/x265 4帧 B 金字塔（P-B_leaf-B_ref-B_leaf）会让 S1/S2 交替掉锐度，但 S3/S4 ≈ 0；
    # * SVT-AV1 分层 AltRef QP 波动幅度极小（sf_diff ≈ 0.04）且仅单组微弱偏移；
    # * 真实 AI 补帧 / 帧混合同时存在空间锐度/粒子退化与时间残影/线性运动跌落，双组必然同向确认。
    ortho_confirmed = (
        (v_spatial * v_temporal > 0.0)
        and min(abs(v_spatial), abs(v_temporal)) >= MIN_ORTHO_GROUP_VOTE
    )
    if len(valid_even) >= 5 and len(valid_odd) >= 5:
        sf_ev = _fast_median([s_fused[t] for t in valid_even])
        sf_od = _fast_median([s_fused[t] for t in valid_odd])
        sf_diff = abs(sf_od - sf_ev)
        sf_hi = max(sf_ev, sf_od)
    else:
        sf_diff = 0.0
        sf_hi = 0.0
    mag_confirmed = (sf_diff >= MIN_FUSED_PARITY_GAP) and (sf_hi >= MIN_FUSED_PARITY_HI)

    is_fake = (score >= FAKE_SCORE_THR) and ortho_confirmed and mag_confirmed
    parity = (1 if total_vote >= 0.0 else 0) if is_fake else -1
    stats = {
        'S1_sharp': st_s1,
        'S2_part': st_s2,
        'S3_ghost': st_s3,
        'S4_linear_dip': st_s4,
    }
    return is_fake, parity, score, stats, len(valid_even) + len(valid_odd)


def _lock_local_parity(
    data: ForensicsData,
    start_f: int,
    end_f: int,
    blocked: set[int],
    s_fused: list[float],
    frame_parity: list[int],
    *,
    all_even: list[int] | None = None,
    all_odd: list[int] | None = None,
) -> float:
    """在未锁相的镜头内，只锁定相邻两个同相位高分窗的重叠区间。"""
    last_start = end_f - LOCAL_WINDOW_FRAMES + 1
    if last_start <= start_f:
        return 0.0
    starts = list(range(start_f, last_start + 1, LOCAL_WINDOW_STEP))
    if starts[-1] != last_start:
        starts.append(last_start)

    votes = [0] * (end_f - start_f + 1)
    prev_parity = -1
    prev_score = 0.0
    prev_end = start_f
    best_score = 0.0
    for start in starts:
        end = start + LOCAL_WINDOW_FRAMES - 1
        is_fake, parity, score, _, moving = _vote_range(
            data, start, end, blocked, s_fused,
            all_even=all_even, all_odd=all_odd,
        )
        if not is_fake or score < MIN_LOCAL_FAKE_SCORE or moving < MIN_SHOT_MOVING_FRAMES:
            prev_parity = -1
            continue
        if parity == prev_parity:
            for i in range(start - start_f, prev_end - start_f + 1):
                votes[i] |= 1 << parity
            best_score = max(best_score, min(score, prev_score))
        prev_parity, prev_score, prev_end = parity, score, end

    for f, vote in enumerate(votes, start_f):
        if vote in (1, 2):
            frame_parity[f] = vote - 1
    return best_score


def analyze_forensics(
    data: ForensicsData,
    *,
    cut_mask: list[bool] | None = None,
) -> ForensicsReport:
    """运行全片、逐镜头与局部窗口的伪 60fps 鉴伪和奇偶锁相。"""
    n = data.n_frames
    if n < 6:
        return ForensicsReport(n_frames=n, is_fake=False, fake_parity=-1, fake_score=0.0)

    blocked = _cut_blocked_frames(n, cut_mask)
    s_fused = compute_fused_scores(data)
    for b in blocked:
        if 0 <= b < n:
            s_fused[b] = 0.0

    # 预构建有效运动奇偶帧索引表，供全片/逐镜头/滑窗投票 O(log N) 切片复用
    all_even: list[int] = []
    all_odd: list[int] = []
    mot = data.mot_frac
    for t in range(n):
        if t not in blocked and mot[t] >= 0.002:
            if (t & 1) == 0:
                all_even.append(t)
            else:
                all_odd.append(t)

    g_fake, g_parity, g_score, g_stats, g_mov = _vote_range(
        data, 0, n - 1, blocked, s_fused, all_even=all_even, all_odd=all_odd,
    )

    # 按转场切分镜头（帧闭区间 [sf, ef]）
    shot_ranges: list[tuple[int, int]] = []
    if cut_mask and len(cut_mask) >= n - 1:
        sf = 0
        for g_idx in range(n - 1):
            if cut_mask[g_idx]:
                shot_ranges.append((sf, g_idx))
                sf = g_idx + 1
        if sf <= n - 1:
            shot_ranges.append((sf, n - 1))
    else:
        shot_ranges = [(0, n - 1)]

    shot_reports: list[ShotForensics] = []
    frame_parity = [-1] * n
    fake_shot_mov = 0
    best_shot_score = 0.0
    best_shot_parity = -1

    for s_idx, (sf, ef) in enumerate(shot_ranges):
        s_fake, s_par, s_sc, _, mov = _vote_range(
            data, sf, ef, blocked, s_fused, all_even=all_even, all_odd=all_odd,
        )
        if mov < MIN_SHOT_MOVING_FRAMES:
            # 短镜头不做独立触发（避开多镜头混剪中的闪切偶然过阈），但整片判假时继承全局锁相
            if g_fake:
                s_fake, s_par, s_sc = True, g_parity, g_score
            else:
                s_fake, s_par = False, -1
        shot_reports.append(ShotForensics(
            shot_index=s_idx,
            start_frame=sf,
            end_frame=ef,
            is_fake=s_fake,
            fake_parity=s_par,
            fake_score=round(s_sc, 3),
            moving_frames=mov,
        ))
        if s_fake and s_par in (0, 1):
            fake_shot_mov += mov
            if s_sc > best_shot_score:
                best_shot_score = s_sc
                best_shot_parity = s_par
            for f in range(sf, ef + 1):
                frame_parity[f] = s_par

    # 若多镜头因剪辑相位翻转导致全片投票抵消，只有当独立检出的伪 60fps 镜头覆盖足够比例运动帧时才判整片为伪 60fps
    shot_coverage = fake_shot_mov / float(max(1, g_mov))
    multi_shot_fake = (not g_fake) and (best_shot_parity in (0, 1)) and (shot_coverage >= MIN_FAKE_SHOT_COVERAGE)
    overall_fake = g_fake or multi_shot_fake
    overall_parity = g_parity if g_fake else (best_shot_parity if multi_shot_fake else -1)
    overall_score = g_score if g_fake else (best_shot_score if multi_shot_fake else g_score)

    if not overall_fake:
        frame_parity = [-1] * n

    # 同一镜头内可能混有原生帧与补帧，整镜头的中位数会稀释局部伪帧信号。
    local_score = 0.0
    for sf, ef in shot_ranges:
        if frame_parity[sf] == -1:
            local_score = max(local_score, _lock_local_parity(
                data, sf, ef, blocked, s_fused, frame_parity,
                all_even=all_even, all_odd=all_odd,
            ))

    has_fake_frames = any(p >= 0 for p in frame_parity)
    if not has_fake_frames and overall_fake:
        frame_parity = [overall_parity] * n
        has_fake_frames = True
    if not overall_fake and has_fake_frames:
        overall_score = local_score

    # 优先呈现已锁相区间中的假相位候选（排除转场与极静帧）。
    candidates: list[tuple[int, float]] = []
    for f in range(2, n - 2):
        if f in blocked or data.mot_frac[f] < 0.002:
            continue
        sc = s_fused[f]
        if sc <= 0.05:
            continue
        fp = frame_parity[f]
        if has_fake_frames and (f & 1) != fp:
            continue
        candidates.append((f, round(sc, 4)))
    candidates.sort(key=lambda item: item[1], reverse=True)

    return ForensicsReport(
        n_frames=n,
        is_fake=overall_fake,
        fake_parity=overall_parity,
        fake_score=round(overall_score, 3),
        s_fused=s_fused,
        channel_stats=g_stats,
        shots=shot_reports,
        frame_fake_parity=frame_parity,
        bad_frames=candidates,
    )


def build_repair_plan(
    data: ForensicsData | None,
    gaps: list[Gap],
    *,
    cut_mask: list[bool],
    base_static_mask: list[bool],
    strategy: str = 'drop_parity',
    parity_mode: str = 'auto',
    bad_thr: float = DEFAULT_BAD_FRAME_THR,
    flow_thr: float = 0.036,
    overrides: list[RateOverride] | tuple[RateOverride, ...] = (),
) -> RepairResult:
    """生成伪 60fps 修复模式的 ``hold_mask`` 与强制 GIMM 路由帧集合。

    规则：
    * ``hold_mask[f - 1] = True`` 表示丢弃源帧 ``f`` 并在其两侧保留帧之间重补；
    * ``drop_parity``：丢弃锁相假相位帧，其中 ``s_fused[f] >= bad_thr`` 的破损帧标入 ``forced_gimm_frames``；
    * ``bad_only``：仅丢弃锁相假相位中「``s_fused[f] >= bad_thr``（模糊/粒子丢失/残影）或
      跨对大位移 ``flow_p98[f-1]+flow_p98[f] >= flow_thr``（含同镜头 ±1 假帧迟滞，专抓 RIFE 硬边截肢）」
      的破损帧，且 **100% 标入 ``forced_gimm_frames``**，好帧原样直通零推理；
    * 严格保护首尾帧、转场邻接帧、真静止段与用户曲线手动 ``native / static`` 区间。
    """
    n_gaps = len(gaps)
    n_frames = n_gaps + 1
    hold = [False] * n_gaps
    forced_static = [False] * n_gaps
    forced_native = [False] * n_gaps
    forced_gimm_frames: set[int] = set()

    if n_gaps == 0:
        return RepairResult(hold, forced_static, forced_native, forced_gimm_frames, 0, 0, None)

    report = (
        analyze_forensics(data, cut_mask=cut_mask)
        if (data is not None and data.valid() and data.n_frames >= n_frames)
        else None
    )
    strat = strategy if strategy in REPAIR_STRATEGIES else 'drop_parity'
    pmode = parity_mode if parity_mode in REPAIR_PARITIES else 'auto'
    thr = max(0.05, float(bad_thr))

    # 解析每帧的手动曲线覆写
    ov_by_gap: list[RateOverride | None] = [None] * n_gaps
    if overrides:
        for ov in normalize_overrides(overrides, n_frames):
            for g in range(max(0, ov.start_frame), min(n_gaps, ov.end_frame)):
                ov_by_gap[g] = ov

    # 决定每一帧的假帧相位（1=奇数假, 0=偶数假, -1=不丢弃）
    target_parity = [-1] * n_frames
    if pmode == 'odd':
        target_parity = [1] * n_frames
    elif pmode == 'even':
        target_parity = [0] * n_frames
    elif report is not None:
        target_parity = list(report.frame_fake_parity[:n_frames])

    s_fused = (report.s_fused[:n_frames] if report is not None else [0.0] * n_frames)
    f_thr = float(flow_thr)
    # 局部大位移高危区（专抓 RIFE 硬边截肢/撕裂等全图均值易漏的严重破损）+ 同镜头 ±1 假帧迟滞
    high_disp_bad: set[int] = set()
    if f_thr > 0.0:
        raw_disp_bad: list[int] = []
        for f in range(1, n_frames - 1):
            par = target_parity[f]
            if par not in (0, 1) or (f & 1) != par:
                continue
            g = f - 1
            if cut_mask[g] or (f < n_gaps and cut_mask[f]):
                continue
            p0 = gaps[g].flow_p98
            p1 = gaps[f].flow_p98 if f < n_gaps else -1.0
            if p0 >= 0.0 and p1 >= 0.0 and (p0 + p1) >= f_thr:
                raw_disp_bad.append(f)
        for f in raw_disp_bad:
            high_disp_bad.add(f)
            # 向左扩展 1 个同相位假帧（不跨越转场）
            if f - 2 >= 1 and target_parity[f - 2] == target_parity[f]:
                if not any(cut_mask[k] for k in range(f - 2, f)):
                    high_disp_bad.add(f - 2)
            # 向右扩展 1 个同相位假帧（不跨越转场）
            if f + 2 <= n_frames - 2 and target_parity[f + 2] == target_parity[f]:
                if not any(cut_mask[k] for k in range(f, min(n_gaps, f + 2))):
                    high_disp_bad.add(f + 2)

    repaired = 0
    gimm_cnt = 0

    # 遍历全部间隙 g = 0 .. n_gaps - 1（对应帧 f = g + 1），确保末间隙与转场邻接的静止段和手动覆写不遗漏
    for g in range(n_gaps):
        f = g + 1
        if cut_mask[g]:
            continue
        ov = ov_by_gap[g]
        if ov is not None:
            if ov.mode == 'native':
                forced_native[g] = True
                continue
            if ov.mode == 'static':
                hold[g] = True
                forced_static[g] = True
                continue

        # 真静止段保持原静止标记（零推理复制，无需重补），含紧贴转场或片尾的静止段
        if base_static_mask and base_static_mask[g]:
            hold[g] = True
            continue

        # 首尾帧与转场邻接帧绝不按伪60丢弃重补
        if f >= n_frames - 1 or (f < n_gaps and cut_mask[f]):
            continue

        par = target_parity[f]
        if par not in (0, 1) or (f & 1) != par:
            continue

        is_bad = (s_fused[f] >= thr) or (f in high_disp_bad)
        if strat == 'bad_only':
            if is_bad:
                hold[g] = True
                forced_gimm_frames.add(f)
                repaired += 1
                gimm_cnt += 1
        else:
            hold[g] = True
            repaired += 1
            if is_bad:
                forced_gimm_frames.add(f)
                gimm_cnt += 1

    return RepairResult(
        hold_mask=hold,
        forced_static=forced_static,
        forced_native=forced_native,
        forced_gimm_frames=forced_gimm_frames,
        repaired_frames=repaired,
        gimm_targeted_frames=gimm_cnt,
        report=report,
    )
