r"""重复帧诊断：区分「设置漏判」和「真静止场景」。

判据只有一个，但很硬：**看这段间隙的"当地运动幅度"**。

    local[i] = p90( d[i-12 … i+12] )        # 这一段周围真实的运动有多大

分三种情况：

    ① 残余重复 + local 大   → **漏判**（设置问题）
       周围明明在动（local ≥ 2），却还有连续近零间隙留着没去掉。
       典型原因：绝对阈值追不上压缩噪声，把 4~8 帧的保持段劈开了。

    ② 残余重复 + local 小   → **真静止**（素材问题，正常）
       周围本来就不动，插帧造不出运动，重复是对的。

    ③ 判成重复但 d 不够小   → **过判**（设置问题）
       d 占 local 的比例偏高（> 15%），说明它更像真运动而不是保持。
       典型后果：慢摇镜被抽成卡顿。

用法：
    python -m tensorrife.diag_dups --input 片.mp4 --fps 60 --target-fps 60
    python -m tensorrife.diag_dups --input 片.mp4 --fps 60 --target-fps 60 --source 已补过的输出.mp4
"""
from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

from tensorrife import schedule_build as sb
from tensorrife.adapters import analyze_engine

NEAR_ZERO = 0.30      # 算"近重复"的差值上限
STATIC_LOCAL = 2.00   # local p90 低于它 → 认为是真静止场景
LOOSE_RATIO = 0.15    # d / local 超过它 → 可疑过判


@dataclass
class Segment:
    start: int          # 起始间隙编号
    length: int
    mean: float
    local: float
    kind: str           # '漏判' / '真静止'
    seconds: float = 0.0


@dataclass
class Report:
    gaps: int
    holds: int
    leaks: list[Segment] = field(default_factory=list)      # 漏判的残余段
    statics: list[Segment] = field(default_factory=list)    # 真静止的残余段
    over: list[Segment] = field(default_factory=list)       # 可疑过判段

    @property
    def leak_frames(self) -> int:
        return sum(s.length for s in self.leaks)

    @property
    def static_frames(self) -> int:
        return sum(s.length for s in self.statics)

    @property
    def ambiguous(self) -> int:
        return sum(s.length for s in self.over)

    def verdict(self) -> str:
        share = self.ambiguous / max(1, self.holds) * 100
        if not self.leaks and share < 2:
            return (f'设置没问题：残余重复全部落在真静止场景（{len(self.statics)} 段）；'
                    f'模糊判定占 {share:.1f}%，可忽略')
        if self.leak_frames > self.static_frames:
            return ('主要是漏判：残余重复多数出现在有运动的段落 → 判定过严，'
                    '打开「镜头自适应」或提高阈值')
        if share >= 5:
            return (f'判定偏松：{share:.1f}% 的重复判定落在模糊带（差值是当地运动的 '
                    f'15~30%）→ 慢摇可能被抽成卡顿，把系数从 0.30 调小')
        if share >= 2:
            return (f'基本正常：漏判 {self.leak_frames} 帧、真静止 {self.static_frames} 帧，'
                    f'模糊判定占 {share:.1f}%（建议抽查）')
        return '两类都有：既有漏判也有真静止，看下面明细'


def local_motion(diffs: list[float], i: int, half: int = 12) -> float:
    window = sorted(diffs[max(0, i - half):min(len(diffs), i + half + 1)])
    return window[int(len(window) * 0.9)] if window else 0.0


def diagnose(diffs: list[float], *, fps: float, dup_thr: float = 0.1,
             scene_thr: float = 20.0, adaptive: bool = True) -> Report:
    """用当前设置判一遍，再回头检查"没被去掉的重复"和"被错判成重复的"。"""
    sched = sb.build(diffs, fps=fps, out_fps=fps, dup_thr=dup_thr,
                     scene_thr=scene_thr, adaptive=adaptive)
    hold = set()
    # 建表里"帧 k+1 丢弃 ⇔ 间隙 k 被判成保持"，反推哪些间隙判成了保持
    keep = set(sched.keep)
    for i in range(len(diffs)):
        if (i + 1) not in keep:
            hold.add(i)

    report = Report(gaps=len(diffs), holds=len(hold))
    near = [i for i, d in enumerate(diffs) if d < NEAR_ZERO]

    # ① ② 残余重复段：近零但没被判成重复
    runs, cur = [], None
    for i, d in enumerate(diffs):
        if d < NEAR_ZERO and i not in hold:
            cur = i if cur is None else cur
        else:
            if cur is not None:
                runs.append((cur, i - cur))
            cur = None
    if cur is not None:
        runs.append((cur, len(diffs) - cur))

    for start, length in runs:
        if length < 2:
            continue
        mean = statistics.fmean(diffs[start:start + length])
        local = local_motion(diffs, start + length // 2)
        seg = Segment(start, length, mean, local,
                      '漏判' if local >= STATIC_LOCAL else '真静止',
                      seconds=start / fps)
        (report.leaks if seg.kind == '漏判' else report.statics).append(seg)

    # ③ 过判：被判成重复，但 d 相对 local 不够小
    over_runs, cur = [], None
    for i, d in enumerate(diffs):
        local = local_motion(diffs, i)
        # 只有"周围确实在动"的地方才谈得上过判：静止区里 0.2 的噪声差值不该报警
        suspicious = (i in hold and local >= STATIC_LOCAL
                      and d > LOOSE_RATIO * local and d > 0.05)
        if suspicious:
            cur = i if cur is None else cur
        else:
            if cur is not None:
                over_runs.append((cur, i - cur))
            cur = None
    if cur is not None:
        over_runs.append((cur, len(diffs) - cur))
    for start, length in over_runs:
        if length < 2:
            continue
        mean = statistics.fmean(diffs[start:start + length])
        local = local_motion(diffs, start + length // 2)
        report.over.append(Segment(start, length, mean, local, '过判',
                                   seconds=start / fps))
    return report


def print_report(report: Report, fps: float, label: str = '') -> None:
    print(f'\n=== {label} ===')
    print(f'  间隙 {report.gaps}  判为重复 {report.holds} 处')
    print(f'  漏判（有运动却留着重复）: {len(report.leaks)} 段 / {report.leak_frames} 帧')
    for s in report.leaks[:8]:
        print(f'      {s.seconds:6.2f}s  长 {s.length} 帧  d={s.mean:.2f}  '
              f'当地运动={s.local:.2f}')
    if len(report.leaks) > 8:
        print(f'      …还有 {len(report.leaks) - 8} 段')
    print(f'  真静止（正常，不该去）: {len(report.statics)} 段 / {report.static_frames} 帧')
    for s in report.statics[:5]:
        print(f'      {s.seconds:6.2f}s  长 {s.length} 帧  d={s.mean:.2f}  '
              f'当地运动={s.local:.2f}')
    if len(report.statics) > 5:
        print(f'      …还有 {len(report.statics) - 5} 段')
    print(f'  模糊带（差值是当地运动的 15~30%，可能过判）: {len(report.over)} 段 / '
          f'{report.ambiguous} 帧  = 全部判定的 {report.ambiguous / max(1, report.holds) * 100:.1f}%')
    for s in report.over[:5]:
        print(f'      {s.seconds:6.2f}s  长 {s.length} 帧  d={s.mean:.2f}  '
              f'当地运动={s.local:.2f}  d/local={s.mean / max(s.local, 1e-6) * 100:.0f}%')
    print(f'\n  结论：{report.verdict()}')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--fps', type=float, required=True)
    ap.add_argument('--dup', type=float, default=0.1)
    ap.add_argument('--scene', type=float, default=20.0)
    ap.add_argument('--compare', action='store_true', help='同时给出全局/自适应两份诊断')
    args = ap.parse_args()

    if args.input.suffix.lower() == '.csv':
        diffs = analyze_engine.read_analysis(args.input).diffs
    else:
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as td:
            csv_tmp = Path(td) / 'diffs.csv'
            subprocess.run(analyze_engine.command(sys.executable, args.input, csv_tmp), check=True)
            diffs = analyze_engine.read_analysis(csv_tmp).diffs
    if not diffs:
        raise SystemExit('拿不到差分序列')
    print(f'  {args.input.name}: {len(diffs)} 个间隙')
    rules = [('全局阈值', False)] + ([('镜头自适应', True)] if args.compare else [])
    for label, adaptive in rules:
        rep = diagnose(diffs, fps=args.fps, dup_thr=args.dup,
                       scene_thr=args.scene, adaptive=adaptive)
        print_report(rep, args.fps, label)
    return 0


if __name__ == '__main__':
    sys.exit(main())
