"""混合路由（RIFE + GIMM-VFI-R-P）的领域层纯函数决策（仅标准库，可离线单测）。

策略（对齐 bench/flow_bench/HANDOFF.md + RIFE 补烂.mp4 实测校准）：
1. 分析阶段 B2_gpu 已零成本输出逐间隙原始光流位移 98 分位 ``flow_p98``（占短边比例）与有效追踪点数 ``flow_valid``；
2. 对调度表中的每个保留帧过渡区间 ``[prev_keep, cur_keep]``：
   * 若区间累计/峰值 ``flow_p98 >= flow_thr``（默认 3.6%），直接预标 ``ENGINE_GIMM (1)``（渲染期 0 ms 路由）；
   * 若区间属于高纹理且低位移区（``min_valid >= 120`` 且 ``disp < 0.55 * flow_thr`` 且 ``flow_res < 12.0``），
     预标 ``ENGINE_RIFE_CONFIRMED (2)``（渲染期直接走 RIFE，跳过在线 DIS 复核，0 ms 开销）；
   * 若处于边界区或低纹理/强遮挡丢点区（例如干净背景快速交叉腿 ``min_valid < 120``），
     标为 ``ENGINE_AUTO_VERIFY (0)``，交由渲染期零拷贝 GPU 480×270 DIS（~1 ms/对）复核兜底；
3. 对所有 ``ENGINE_GIMM`` 命中施加 **同镜头 ±1 帧时序迟滞**（绝不跨越转场红线或侵入真静止段），
   保证 RIFE ↔ GIMM 切换无视觉跳变。
"""

from __future__ import annotations

from dataclasses import dataclass

from .gap import Gap

__all__ = [
    'ENGINE_AUTO_VERIFY',
    'ENGINE_GIMM',
    'ENGINE_RIFE_CONFIRMED',
    'DEFAULT_FLOW_THR',
    'DEFAULT_PAD_RADIUS',
    'MIN_CONFIDENT_VALID_PTS',
    'HybridRoutePlan',
    'plan_hybrid_routes',
]

ENGINE_AUTO_VERIFY = 0      # 渲染期在线复核（GPU 480x270 DIS；静止/低差值跳过）
ENGINE_GIMM = 1             # 确认走 GIMM-VFI-R-P（0 ms 渲染期路由）
ENGINE_RIFE_CONFIRMED = 2   # 确认走 RIFE（高纹理低位移，跳过在线复核，0 ms 路由）

DEFAULT_FLOW_THR = 0.036
DEFAULT_PAD_RADIUS = 1
MIN_CONFIDENT_VALID_PTS = 120
SAFE_RIFE_RATIO = 0.55
MAX_SAFE_FLOW_RES = 12.0


@dataclass(frozen=True)
class HybridRoutePlan:
    """每个保留帧过渡（按后一保留帧索引 ``keep[i]`` 键入）的路由预判结果。"""

    engine_by_keep: dict[int, int]   # keep_frame_idx -> 0(verify) / 1(gimm) / 2(confirmed_rife)
    gimm_gaps: int                   # 预标走 GIMM 的保留过渡数
    rife_confirmed_gaps: int         # 预标确认走 RIFE 的保留过渡数
    verify_gaps: int                 # 需在线 GPU DIS 复核的保留过渡数
    total_active_gaps: int           # 非转场、非真静止的需插值过渡总数

    @property
    def gimm_ratio(self) -> float | None:
        if self.total_active_gaps <= 0:
            return None
        return self.gimm_gaps / float(self.total_active_gaps)


def plan_hybrid_routes(
    keep: list[int],
    gaps: list[Gap],
    *,
    static_keep: set[int] | None = None,
    forced_gimm_frames: set[int] | None = None,
    flow_thr: float = DEFAULT_FLOW_THR,
    pad_radius: int = DEFAULT_PAD_RADIUS,
) -> HybridRoutePlan:
    """根据分析阶段的 ``Gap`` 序列与保留帧列表，生成混合路由预判表。

    ``forced_gimm_frames`` 可传入伪 60fps 鉴伪检出的严重破损源帧集合：
    只要某个保留帧过渡 ``(prev_f, cur_f)`` 跨越其中任意破损帧，直接标记 ``ENGINE_GIMM (1)``，
    配合「仅修烂帧」或「全量重补」模式确保破损帧 100% 交由 GIMM-VFI-R-P 修复。
    """
    static_set = static_keep or set()
    forced_gimm = forced_gimm_frames or set()
    n_trans = max(0, len(keep) - 1)
    if n_trans == 0 or (not gaps and not forced_gimm):
        return HybridRoutePlan({}, 0, 0, 0, 0)

    thr = max(0.005, float(flow_thr))
    radius = max(0, int(pad_radius))
    n_gaps = len(gaps)

    is_cut = [False] * n_trans
    is_static = [False] * n_trans
    raw_gimm = [False] * n_trans
    confident_rife = [False] * n_trans

    for t in range(n_trans):
        prev_f = keep[t]
        cur_f = keep[t + 1]
        lo = max(0, min(prev_f, n_gaps))
        hi = max(lo, min(cur_f, n_gaps))
        span = gaps[lo:hi]
        if span and any(g.cut for g in span):
            is_cut[t] = True
            continue
        if cur_f in static_set:
            is_static[t] = True
            continue

        # 伪 60fps 鉴伪命中的破损帧：无条件路由至 GIMM-VFI-R-P
        if forced_gimm and any(f in forced_gimm for f in range(prev_f + 1, cur_f)):
            raw_gimm[t] = True
            continue

        if not span:
            continue

        valid_p98 = [g.flow_p98 for g in span if g.flow_p98 >= 0.0]
        if not valid_p98:
            # 旧版 11 列 CSV / ffmpeg 分析不含 FlowP98：全部交给渲染期在线 GPU DIS 路由
            continue

        # 单步直接取该间隙位移；多步跨距（去重或丢假帧）累加各步位移，
        # 真重复间隙 flow_p98≈0 不会抬高总和，半步接力（伪 60fps）累加恰好还原完整步长。
        disp = valid_p98[0] if len(valid_p98) == 1 else sum(valid_p98)
        if disp >= thr:
            raw_gimm[t] = True
            continue

        # 只有全部间隙都高纹理（flow_valid >= 120）且位移与残差都远离阈值时，才敢 0ms 跳过在线复核
        all_high_tex = all(g.flow_valid >= MIN_CONFIDENT_VALID_PTS for g in span)
        max_res = max((g.flow_res for g in span if g.flow_res >= 0.0), default=0.0)
        if (all_high_tex and len(valid_p98) == len(span)
                and disp < thr * SAFE_RIFE_RATIO and max_res < MAX_SAFE_FLOW_RES):
            confident_rife[t] = True

    # 同镜头 ±pad_radius 帧时序迟滞扩展：不跨越转场、不侵入真静止段
    final_gimm = list(raw_gimm)
    if radius > 0:
        for t, flag in enumerate(raw_gimm):
            if not flag:
                continue
            # 向左扩展（遇转场或真静止段即停，绝不跨静止段跳跃）
            for step in range(1, radius + 1):
                j = t - step
                if j < 0 or is_cut[j] or is_static[j]:
                    break
                final_gimm[j] = True
            # 向右扩展（遇转场或真静止段即停）
            for step in range(1, radius + 1):
                j = t + step
                if j >= n_trans or is_cut[j] or is_static[j]:
                    break
                final_gimm[j] = True

    engine_by_keep: dict[int, int] = {}
    gimm_cnt = 0
    rife_cnt = 0
    verify_cnt = 0
    active_cnt = 0
    for t in range(n_trans):
        cur_f = keep[t + 1]
        if is_cut[t] or is_static[t]:
            engine_by_keep[cur_f] = ENGINE_RIFE_CONFIRMED
            continue
        active_cnt += 1
        if final_gimm[t]:
            engine_by_keep[cur_f] = ENGINE_GIMM
            gimm_cnt += 1
        elif confident_rife[t]:
            engine_by_keep[cur_f] = ENGINE_RIFE_CONFIRMED
            rife_cnt += 1
        else:
            engine_by_keep[cur_f] = ENGINE_AUTO_VERIFY
            verify_cnt += 1

    return HybridRoutePlan(
        engine_by_keep=engine_by_keep,
        gimm_gaps=gimm_cnt,
        rife_confirmed_gaps=rife_cnt,
        verify_gaps=verify_cnt,
        total_active_gaps=active_cnt,
    )
