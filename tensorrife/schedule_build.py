"""把「逐帧差分」变成「调度表」：判定规则在 `domain/policy`，这里只负责组装。

对外只有两个入口：

* ``build(diffs, ...) -> Schedule``  —— 判定 + 建表（签名向后兼容）
* ``python -m tensorrife.schedule_build ...`` —— 命令行，顺带对比两种规则

判定策略本身不在这里：见 `tensorrife/domain/policy/`（`adaptive` / `global`）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .domain import timeline
from .domain.gap import Gap, assign_shots, make_gaps, shots_from  # noqa: F401
from .domain.policy import (
    CADENCE_RATIO,
    CAMERA_COMP,
    CHROMA_THR,
    FADE_DRIFT_THR,
    LOCAL_PEAK_THR,
    SHAKE_PROTECT_THR,
    STATIC_MIN_RUN,
    Thresholds,
    classify_static_runs,
    compute_cam_moving_mask,
    detect_protected_active,
    detect_shake_protected,
    get_policy,
)
from .domain.forensics import (
    DEFAULT_BAD_FRAME_THR,
    ForensicsData,
    ForensicsReport,
    analyze_forensics,
    build_repair_plan,
)
from .domain.hybrid_route import (
    DEFAULT_FLOW_THR,
    ENGINE_AUTO_VERIFY,
    ENGINE_GIMM,
    plan_hybrid_routes,
)
from .domain.rate_cap import (
    RateOverride,
    apply_rate_cap_and_overrides,
)

__all__ = ['Gap', 'RateOverride', 'Schedule', 'build', 'CHROMA_THR', 'main']


@dataclass
class Schedule:
    """一次判定的结果：哪些帧保留、每段插几帧、哪些段是真静止或强制推理。"""

    fps: float
    out_fps: float
    keep: list[int] = field(default_factory=list)
    insert: dict[int, int] = field(default_factory=dict)
    shots: list[tuple[int, int]] = field(default_factory=list)
    holds: int = 0
    dups: int = 0
    statics: int = 0
    cuts: int = 0
    # 逐间隙（长度 = 间隙数）的判定结果，供曲线/诊断复用同一套结论
    hold_mask: list[bool] = field(default_factory=list)
    static_mask: list[bool] = field(default_factory=list)
    protected_mask: list[bool] = field(default_factory=list)
    cut_mask: list[bool] = field(default_factory=list)
    cam_mask: list[bool] = field(default_factory=list)     # B2_gpu 运镜穿透激活的间隙
    shake_mask: list[bool] = field(default_factory=list)   # 剧烈震屏自动保留原帧率的间隙
    # 逐间隙：低亮度差但有真实变化（色度跳变 / 小图标 / 文字渐变 / 呼吸微动）。
    # 引擎看到这些间隙**不许跳过推理**，否则会把真实变化复制掉/推迟。
    chroma_mask: list[bool] = field(default_factory=list)
    # 保留帧索引集合：该保留帧与上一保留帧之间属于已验证的「真静止段」，
    # 引擎直接复制而不跑 RIFE，避免跨静止段形变与纹理呼吸。
    static_keep: set[int] = field(default_factory=set)
    # 混合路由预判（keep_frame_idx -> 0:在线复核 / 1:预标GIMM / 2:确认RIFE）
    engine_route: dict[int, int] = field(default_factory=dict)
    hybrid_gimm_gaps: int = 0
    hybrid_rife_gaps: int = 0
    hybrid_verify_gaps: int = 0
    hybrid_active_gaps: int = 0
    # Benchmark 2 伪 60fps 鉴伪报告与修复统计
    forensics_report: ForensicsReport | None = None
    repaired_frames: int = 0
    repair_gimm_frames: int = 0

    @property
    def total_frames(self) -> int:
        return len(self.keep) + sum(self.insert.values())

    @property
    def duration(self) -> float:
        return self.total_frames / self.out_fps if self.out_fps else 0.0

    def rows(self) -> list[tuple[int, int]]:
        return [(i, self.insert.get(i, 0)) for i in self.keep]

    def write_csv(self, path: Path) -> None:
        """写 (KeepIndex, InsertAfter, Chroma, Static[, Engine])。

        * ``Chroma=1`` 表示"这一行与上一行之间存在被保护的细微真实变化
          （色度跳变 / 局部小图标 / 文字渐变）"，引擎必须真跑推理，不能被静止跳过吞掉；
        * ``Static=1`` 表示"这一行与上一行之间是已确认的真静止段（首尾帧内容相同）"，
          引擎直接零推理复制，既省算力又杜绝静止画面呼吸/形变；
        * ``Engine``（可选第 5 列，混合路由时由引擎读取）：0=在线复核、1=GIMM 兜底、2=确认 RIFE。
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.rows()
        has_route = bool(self.engine_route)
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            header = ['KeepIndex', 'InsertAfter', 'Chroma', 'Static']
            if has_route:
                header.append('Engine')
            writer.writerow(header)
            for pos, (index, count) in enumerate(rows):
                force_flag = 0
                static_flag = 0
                if pos:
                    prev_idx = rows[pos - 1][0]
                    if index in self.static_keep:
                        static_flag = 1
                    elif self.chroma_mask:
                        span = self.chroma_mask[prev_idx:index]
                        force_flag = 1 if any(span) else 0
                row_out = [index, count, force_flag, static_flag]
                if has_route:
                    row_out.append(int(self.engine_route.get(index, ENGINE_AUTO_VERIFY)))
                writer.writerow(row_out)


def build(diffs: list[float], *, fps: float, out_fps: float,
          dup_thr: float = 1.0, scene_thr: float = 20.0,
          adaptive: bool = False,
          chroma: list[float] | None = None,
          chroma_thr: float = CHROMA_THR,
          box_diffs: list[float] | None = None,
          peak_tiles: list[float] | None = None,
          signed_diffs: list[float] | None = None,
          anchor_peaks: list[float] | None = None,
          flow_res: list[float] | None = None,
          cam_mag: list[float] | None = None,
          cam_jerk: list[float] | None = None,
          flow_valid: list[int] | None = None,
          flow_p98: list[float] | None = None,
          local_peak_thr: float = LOCAL_PEAK_THR,
          fade_drift_thr: float = FADE_DRIFT_THR,
          cadence_ratio: float = CADENCE_RATIO,
          static_min_run: int = STATIC_MIN_RUN,
          static_protect: bool = True,
          camera_comp: bool = CAMERA_COMP,
          b2_only: bool = False,
          shake_protect_thr: float = SHAKE_PROTECT_THR,
          fps_cap: float | None = None,
          overrides: list[RateOverride] | tuple[RateOverride, ...] = (),
          hybrid_flow_thr: float = DEFAULT_FLOW_THR,
          forensics: ForensicsData | None = None,
          repair_mode: str | None = None,
          repair_parity: str = 'auto',
          repair_bad_thr: float = DEFAULT_BAD_FRAME_THR,
          ) -> Schedule:
    """把逐帧差分变成调度表。

    ``adaptive=False``：全局单一阈值（有引擎分块特征时走去噪块差 + 保护闸门）。
    ``adaptive=True`` ：B0 + B2_gpu 双通道（滑窗节拍 + 局部相对 + 相机运动补偿 + 剧烈震屏保留）。
    ``fps_cap``       ：可选「源帧率上限」（与 DRBA 互斥），将有效帧率压在上限以内，
                        同时保留转场、真静止段与比上限更低的运动拍数（如一拍三/更多）。
    ``overrides``     ：可选时间线手动区间覆写（原帧率 / 自动 / 指定上限 / 强制静止）。
    """
    ratio = timeline.rate_ratio(out_fps, fps)
    opts = Thresholds(
        dup=dup_thr,
        scene=scene_thr,
        chroma=chroma_thr,
        adaptive=adaptive,
        local_peak_thr=local_peak_thr,
        fade_drift_thr=fade_drift_thr,
        cadence_ratio=cadence_ratio,
        static_min_run=static_min_run,
        static_protect=static_protect,
        camera_comp=camera_comp,
        b2_only=b2_only,
        shake_protect_thr=shake_protect_thr,
    )
    gaps = make_gaps(
        diffs, chroma, scene_thr,
        box_diffs=box_diffs,
        peak_tiles=peak_tiles,
        signed_diffs=signed_diffs,
        anchor_peaks=anchor_peaks,
        flow_res=flow_res,
        cam_mag=cam_mag,
        cam_jerk=cam_jerk,
        flow_valid=flow_valid,
        flow_p98=flow_p98,
    )
    spans = shots_from(gaps)
    assign_shots(gaps, spans)

    policy = get_policy(adaptive)
    cam_mask = (compute_cam_moving_mask(gaps, opts, spans=spans)
                if adaptive else [False] * len(gaps))
    shake_mask = detect_shake_protected(gaps, opts)
    if hasattr(policy, 'classify_with_cadence'):
        raw_hold, cut_mask, _ = policy.classify_with_cadence(
            gaps, opts, spans=spans, cam_moving=cam_mask,
        )
    else:
        raw_hold, cut_mask = policy.classify(gaps, opts)
    protected_mask = detect_protected_active(
        gaps, opts, spans=spans, cam_moving=cam_mask, shake_mask=shake_mask,
    )
    hold_mask = [flag and (not prot) for flag, prot in zip(raw_hold, protected_mask)]

    forced_static = [False] * len(gaps)
    forced_native = [False] * len(gaps)
    forced_gimm_frames: set[int] = set()
    forensics_report: ForensicsReport | None = None
    repaired_frames = 0
    repair_gimm_frames = 0

    if repair_mode in ('drop_parity', 'bad_only'):
        base_static = classify_static_runs(hold_mask, cut_mask, protected_mask, gaps, opts)
        rep = build_repair_plan(
            forensics,
            gaps,
            cut_mask=cut_mask,
            base_static_mask=base_static,
            strategy=repair_mode,
            parity_mode=repair_parity,
            bad_thr=repair_bad_thr,
            flow_thr=hybrid_flow_thr,
            overrides=overrides,
        )
        hold_mask = rep.hold_mask
        forced_static = rep.forced_static
        forced_native = rep.forced_native
        forced_gimm_frames = rep.forced_gimm_frames
        repaired_frames = rep.repaired_frames
        repair_gimm_frames = rep.gimm_targeted_frames
        forensics_report = rep.report
        static_mask = [
            (True if fs else (False if fn else st))
            for st, fs, fn in zip(base_static, forced_static, forced_native)
        ]
    else:
        if forensics is not None and forensics.valid():
            forensics_report = analyze_forensics(forensics, cut_mask=cut_mask)
        if fps_cap is not None or overrides:
            hold_mask, forced_static, forced_native = apply_rate_cap_and_overrides(
                gaps,
                source_fps=fps,
                normal_hold=hold_mask,
                cut_mask=cut_mask,
                protected_mask=protected_mask,
                opts=opts,
                policy=policy,
                global_cap_fps=fps_cap,
                overrides=overrides,
                spans=spans,
                cam_moving=cam_mask,
                shake_mask=shake_mask,
            )
        static_mask = classify_static_runs(hold_mask, cut_mask, protected_mask, gaps, opts)
        if any(forced_static) or any(forced_native):
            static_mask = [
                (True if fs else (False if fn else st))
                for st, fs, fn in zip(static_mask, forced_static, forced_native)
            ]

    schedule = Schedule(fps=fps, out_fps=out_fps, shots=spans)
    schedule.hold_mask = hold_mask
    schedule.static_mask = static_mask
    schedule.protected_mask = protected_mask
    schedule.cut_mask = cut_mask
    schedule.cam_mask = cam_mask
    schedule.forensics_report = forensics_report
    schedule.repaired_frames = repaired_frames
    schedule.repair_gimm_frames = repair_gimm_frames
    # 仅标记真正被震屏保护救回（原判重复但因剧烈震屏保留原 60fps）的间隙，避免把正常有效帧误标为震屏
    schedule.shake_mask = [
        rh and s and (not h)
        for rh, s, h in zip(raw_hold, shake_mask, hold_mask)
    ]

    # 亮度差虽小但有真实变化（色度跳变 / 小图标 / 文字渐变 / 呼吸微动 / 手动原帧率）的间隙强制推理；
    # 正常大运动本身不会被 --skip-static 误杀，无需置位
    has_rich = any(gap.has_features for gap in gaps)
    force_thr = max(2.0, dup_thr) if has_rich else max(0.30, dup_thr)
    schedule.chroma_mask = [
        (not forced_static[i]) and (
            (protected_mask[i] and (gap.diff < force_thr or gap.chroma > chroma_thr))
            or (forced_native[i] and gap.diff < force_thr)
        )
        for i, gap in enumerate(gaps)
    ]
    schedule.holds = sum(hold_mask)
    schedule.statics = sum(static_mask)
    schedule.dups = sum(1 for h, s in zip(hold_mask, static_mask) if h and not s)
    schedule.cuts = sum(cut_mask)

    # ---- 定保留帧：运动重复段只留首帧；真静止段保留首尾边界；首末帧永远保留 ----
    frames = len(diffs) + 1
    keep: list[int] = []
    previous: int | None = None
    for frame in range(frames):
        if frame > 0 and hold_mask[frame - 1]:
            # 真静止段的首尾边界都必须保留：
            # * 尾边界不留：静止结束瞬间的变化会被跨整段静止拉成缓慢形变；
            # * 首边界不留（例如紧接运动重复帧后进入真静止段）：会令 all(static_mask[prev:end]) 失效，
            #   导致整段真静止失去 Static=1 而退化成跨段推理。
            is_static_start = (
                frame < len(diffs)
                and static_mask[frame]
                and not static_mask[frame - 1]
            )
            is_static_end = (
                static_mask[frame - 1]
                and (frame >= len(diffs) or not static_mask[frame])
            )
            if not (is_static_start or is_static_end):
                continue
        keep.append(frame)
        if previous is not None:
            # CSV 语义是「这一行之后、下一行之前插几帧」，
            # 所以计数挂在**前一个**保留帧上；最后一行恒为 0。
            schedule.insert[previous] = timeline.insert_count(
                previous, frame, ratio)
            if frame > previous and all(static_mask[previous:frame]):
                schedule.static_keep.add(frame)
        previous = frame

    # 最后一帧永远保留：否则时间轴会短一格（719/48 = 14.979s ≠ 15.000s）
    if keep and keep[-1] != frames - 1:
        prev = keep[-1]
        last = frames - 1
        keep.append(last)
        schedule.insert[prev] = timeline.insert_count(prev, last, ratio)
        if last > prev and all(static_mask[prev:last]):
            schedule.static_keep.add(last)
    schedule.keep = keep
    if keep:
        schedule.insert[keep[-1]] = 0
    if any(g.flow_p98 >= 0.0 for g in gaps) or forced_gimm_frames:
        # 仅修烂帧模式下无需把 GIMM 扩展到相邻好帧（相邻好帧未丢弃，insert=0）
        pad_r = 0 if repair_mode == 'bad_only' else 1
        rplan = plan_hybrid_routes(
            keep, gaps,
            static_keep=schedule.static_keep,
            forced_gimm_frames=forced_gimm_frames,
            flow_thr=hybrid_flow_thr,
            pad_radius=pad_r,
        )
        schedule.engine_route = dict(rplan.engine_by_keep)
        schedule.hybrid_gimm_gaps = rplan.gimm_gaps
        schedule.hybrid_rife_gaps = rplan.rife_confirmed_gaps
        schedule.hybrid_verify_gaps = rplan.verify_gaps
        schedule.hybrid_active_gaps = rplan.total_active_gaps
    return schedule


def main() -> int:
    ap = argparse.ArgumentParser(description='逐帧差分 → 调度表（调试用）')
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--fps', type=float, required=True)
    ap.add_argument('--target-fps', type=float, required=True)
    ap.add_argument('--dup', type=float, default=1.0)
    ap.add_argument('--scene', type=float, default=20.0)
    ap.add_argument('--compare', action='store_true',
                    help='同时跑全局与自适应两条规则')
    ap.add_argument('--csv', type=Path, help='按自适应结果写出调度表')
    args = ap.parse_args()

    from .adapters import analyze_engine      # 适配器只在这里出现，build() 不依赖它
    if args.input.suffix.lower() == '.csv':
        ed = analyze_engine.read_analysis(args.input)
    else:
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as td:
            csv_tmp = Path(td) / 'diffs.csv'
            subprocess.run(analyze_engine.command(sys.executable, args.input, csv_tmp), check=True)
            ed = analyze_engine.read_analysis(csv_tmp)
    diffs, chroma = ed.diffs, ed.chroma
    if not diffs:
        raise SystemExit('没拿到差分序列')
    print(f'  {args.input.name}: {len(diffs)} 个间隙  '
          f'{args.fps:g} → {args.target_fps:g} fps'
          f'（ratio {args.target_fps / args.fps:.3f}）')

    rules = [('全局阈值', False)] + ([('镜头自适应', True)] if args.compare else [])
    for label, adaptive in rules:
        sched = build(diffs, fps=args.fps, out_fps=args.target_fps,
                      dup_thr=args.dup, scene_thr=args.scene,
                      adaptive=adaptive, chroma=chroma or None)
        print(f'  [{label}] 转场 {sched.cuts}  重复 {sched.dups}  真静止 {sched.statics}  '
              f'保留 {len(sched.keep)}/{len(diffs) + 1} 帧  '
              f'输出 {sched.total_frames} 帧 / {sched.duration:.3f}s  '
              f'镜头 {len(sched.shots)} 个')
        if adaptive:
            if args.csv:
                sched.write_csv(args.csv)
                print(f'      已写 {args.csv}')
            if args.compare:
                per_shot = [f'#{shot}({end - start}间隙)'
                            for shot, (start, end) in enumerate(sched.shots)]
                print('      镜头:' + ' '.join(per_shot[:12])
                      + (' …' if len(per_shot) > 12 else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
