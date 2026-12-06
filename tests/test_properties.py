"""全量历史 Bug 回归属性测试（Property-Based Testing + Shrinking）与不变量验证套件。

纯标准库 + 确定性随机种子（无第三方依赖），覆盖：
1. 全部历史修复过的缺陷与防回归守卫（时间轴守恒、等亮度换色、跨转场 local_p90、
   中途相位翻转、B 帧周期-4、60fps 前景叠层、单向渐变、锚点呼吸漂移、运动夹心守卫、
   黑边转场提升、B2_gpu 相机补偿与剧烈震屏、NTSC 压限与覆写、伪 60fps 鉴伪与外科修复、
   混合路由迟滞与守恒、渲染计划契约、配置清洗、UI 框归一化、帧率曲线、CSV 与缓存往返）；
2. 12 条新发现的不变量反例修复（CE-1 .. CE-12）；
3. 优化后算法（local_cadence_holds、sliding_p90、O(N) _solve_general_cap、向量化 _compute_cam_jerks）
   与教科书参考实现的逐位等价性。
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import statistics
import tempfile
import unittest

import numpy as np

from engine.interp import _compute_cam_jerks, load_schedule
from tensorrife import config, media, schedule_build
from tensorrife.adapters import analysis_store
from tensorrife.application import render
from tensorrife.domain import (
    forensics,
    gap as gap_mod,
    hybrid_route,
    rate_cap,
    timeline,
    ui_mask,
)
from tensorrife.domain.gap import Gap
from tensorrife.domain.policy import base as pbase


def _forall(
    case: unittest.TestCase,
    *,
    trials: int,
    seed: int,
    gen,
    prop,
    shrink=None,
    label: str = '',
) -> None:
    """轻量确定性属性测试器：失败时自动缩减到最小反例。"""
    rng = random.Random(seed)
    for idx in range(trials):
        sample = gen(rng)
        try:
            ok = prop(sample)
            err_msg = None if ok else 'property returned False'
        except AssertionError as exc:
            ok = False
            err_msg = str(exc) or 'AssertionError'
        if not ok:
            minimal = sample
            if shrink is not None:
                for _ in range(30):
                    improved = False
                    for cand in shrink(minimal):
                        try:
                            c_ok = prop(cand)
                        except AssertionError:
                            c_ok = False
                        if not c_ok:
                            minimal = cand
                            improved = True
                            break
                    if not improved:
                        break
            case.fail(f'[{label}] falsified at trial {idx}: {err_msg}\n  minimal counterexample={minimal!r}')


# ------------------------------------------------------------------ 教科书参考实现（用于等价性验证）

def _ref_local_cadence_holds(
    spans: list[tuple[int, int]],
    gaps: list[Gap],
    *,
    ratio: float = 2.0,
    half_window: int = 12,
    local_peak_thr: float = 5.0,
) -> set[int]:
    holds: set[int] = set()
    eff_ratio = max(1.2, float(ratio))
    eff_ratio3 = max(eff_ratio * 1.1, 2.2)

    def _pt_ok(i: int, nbr_idxs: list[int]) -> bool:
        p_cur = gaps[i].peak_tile
        if p_cur < 0.0:
            return True
        p_refs = [gaps[k].peak_tile for k in nbr_idxs if gaps[k].peak_tile >= 0.0]
        if not p_refs:
            return True
        p_ref = statistics.fmean(p_refs)
        cap = max(local_peak_thr * 0.9, 4.5) if local_peak_thr > 0 else 4.5
        if p_cur >= cap and p_cur > 0.35 * p_ref:
            return False
        return p_cur <= max(cap, 0.35 * p_ref)

    for start, end in spans:
        length = end - start
        if length < 4:
            continue
        m = [gaps[k].effective_diff for k in range(start, end)]
        for offset in range(length):
            idx = start + offset
            lo = max(0, offset - half_window)
            hi = min(length, offset + half_window + 1)
            phase2 = offset & 1
            lows2 = [m[j] for j in range(lo, hi) if (j & 1) == phase2]
            highs2 = [m[j] for j in range(lo, hi) if (j & 1) != phase2]
            min_n2 = 2 if length < 8 else 3
            if len(lows2) >= min_n2 and len(highs2) >= min_n2:
                high_med = statistics.median(highs2)
                low_med = statistics.median(lows2)
                if high_med >= 0.08 and high_med / max(low_med, 1e-6) >= eff_ratio:
                    pairs_ok = 0
                    pairs_tot = 0
                    for j in range(lo, hi - 1):
                        lo_v = m[j] if (j & 1) == phase2 else m[j + 1]
                        hi_v = m[j + 1] if (j & 1) == phase2 else m[j]
                        pairs_tot += 1
                        if lo_v < hi_v:
                            pairs_ok += 1
                    if pairs_tot > 0 and pairs_ok / pairs_tot >= 0.75:
                        nbrs = [k for k in (offset - 1, offset + 1) if 0 <= k < length]
                        nbr_vals = [m[k] for k in nbrs]
                        if (nbr_vals and m[offset] < min(nbr_vals)
                                and m[offset] <= 0.72 * statistics.fmean(nbr_vals)
                                and _pt_ok(idx, [start + k for k in nbrs])):
                            holds.add(idx)
                            continue
            if length >= 6:
                matched3 = False
                for pk in range(3):
                    if offset % 3 == pk:
                        continue
                    highs3 = [m[j] for j in range(lo, hi) if j % 3 == pk]
                    lows3 = [m[j] for j in range(lo, hi) if j % 3 != pk]
                    if len(highs3) < 2 or len(lows3) < 4:
                        continue
                    high_med = statistics.median(highs3)
                    low_med = statistics.median(lows3)
                    if high_med < 0.08 or high_med / max(low_med, 1e-6) < eff_ratio3:
                        continue
                    cyc_ok = 0
                    cyc_tot = 0
                    first_pk = lo + (pk - lo % 3) % 3
                    for j in range(first_pk, hi - 2, 3):
                        cyc_tot += 1
                        if m[j] > m[j + 1] and m[j] > m[j + 2]:
                            cyc_ok += 1
                    if cyc_tot < 2 or cyc_ok / cyc_tot < 0.75:
                        continue
                    cyc_pk = offset - ((offset - pk) % 3)
                    pk_refs = [k for k in (cyc_pk, cyc_pk + 3) if 0 <= k < length]
                    if pk_refs:
                        ref_val = statistics.fmean(m[k] for k in pk_refs)
                        if m[offset] <= 0.65 * ref_val and _pt_ok(idx, [start + k for k in pk_refs]):
                            holds.add(idx)
                            matched3 = True
                            break
                if matched3:
                    continue
            if length >= 10:
                for base in range(5):
                    rel = (offset - base) % 5
                    if rel in (0, 2):
                        continue
                    highs5 = [m[j] for j in range(lo, hi) if (j - base) % 5 in (0, 2)]
                    lows5 = [m[j] for j in range(lo, hi) if (j - base) % 5 not in (0, 2)]
                    if len(highs5) < 4 or len(lows5) < 6:
                        continue
                    high_med = statistics.median(highs5)
                    low_med = statistics.median(lows5)
                    if high_med < 0.08 or high_med / max(low_med, 1e-6) < eff_ratio3:
                        continue
                    cyc_ok = 0
                    cyc_tot = 0
                    first_b = lo + (base - lo % 5) % 5
                    for j in range(first_b, hi - 4, 5):
                        cyc_tot += 1
                        if min(m[j], m[j + 2]) > max(m[j + 1], m[j + 3], m[j + 4]):
                            cyc_ok += 1
                    if cyc_tot < 2 or cyc_ok / cyc_tot < 0.75:
                        continue
                    cyc_start = offset - rel
                    pk_refs = [k for k in (cyc_start, cyc_start + 2, cyc_start + 5) if 0 <= k < length]
                    if pk_refs:
                        ref_val = statistics.fmean(m[k] for k in pk_refs)
                        if m[offset] <= 0.65 * ref_val and _pt_ok(idx, [start + k for k in pk_refs]):
                            holds.add(idx)
                            break
    return holds


def _ref_solve_general_cap_n2(
    cand: list[bool], weights: list[float], ratio: float, source_fps: float, allow_t1: bool,
) -> set[int]:
    from fractions import Fraction
    d_min = max(1, int(math.floor(ratio + 1e-6)))
    if d_min >= 2:
        kept = rate_cap._dp_min_spacing(cand, weights, d_min, allow_t1)
    else:
        kept = {0} | {t for t in range(1, len(cand)) if cand[t]}
    max_den = max(12, int(round(source_fps))) if source_fps > 0 else 60
    frac = Fraction(1.0 / ratio).limit_denominator(max_den)
    window = max(2, frac.denominator)
    budget = max(1, frac.numerator)
    if budget >= window:
        return kept
    kept_sorted = sorted(kept)
    while True:
        removed = False
        n_k = len(kept_sorted)
        left = 0
        for right in range(n_k):
            while kept_sorted[right] - kept_sorted[left] >= window:
                left += 1
            if right - left + 1 > budget:
                cands = [pos for pos in range(left, right + 1) if kept_sorted[pos] > 0]
                if not cands:
                    continue
                def _dk(pos: int) -> tuple[float, int]:
                    f = kept_sorted[pos]
                    sp = (kept_sorted[pos + 1] - kept_sorted[pos - 1]) if 0 < pos < n_k - 1 else 10**6
                    return (weights[f], sp)
                kept_sorted.pop(min(cands, key=_dk))
                removed = True
                break
        if not removed:
            break
    return set(kept_sorted)


class TimelinePropertyTest(unittest.TestCase):
    def test_p01_timeline_conservation_for_ratio_ge_1_and_boundary_below_1(self) -> None:
        def gen(rng: random.Random):
            n = rng.randint(1, 200)
            ratio = rng.choice([1.0, 1.25, 1.5, 2.0, 2.5, 3.0, rng.uniform(1.0, 5.0)])
            mids = sorted(rng.sample(range(1, n - 1), rng.randint(0, max(0, n - 2)))) if n > 2 else []
            keep = [0] + mids + ([n - 1] if n > 1 else [])
            return n, ratio, keep

        def prop(sample) -> bool:
            n, ratio, keep = sample
            self.assertEqual(timeline.slot(0, ratio), 0)
            slots = [timeline.slot(k, ratio) for k in keep]
            for a, b in zip(slots, slots[1:]):
                self.assertLess(a, b)  # ratio >= 1 => strictly increasing on strictly increasing keep
            inserts = [timeline.insert_count(a, b, ratio) for a, b in zip(keep, keep[1:])]
            for a, b, ins in zip(keep, keep[1:], inserts):
                self.assertGreaterEqual(ins, 0)
                self.assertEqual(ins + 1, timeline.slot(b, ratio) - timeline.slot(a, ratio))
                alphas = timeline.alpha_table(ins)
                self.assertEqual(len(alphas), ins)
                for k in range(ins):
                    self.assertGreater(alphas[k], 0.0)
                    self.assertLess(alphas[k], 1.0)
                    self.assertAlmostEqual(alphas[k] + alphas[ins - 1 - k], 1.0, places=12)
            self.assertEqual(len(keep) + sum(inserts), timeline.output_frames(n, ratio))
            return True

        _forall(self, trials=200, seed=101, gen=gen, prop=prop, label='timeline-conservation')

        # Boundary theorem (CE-7): ratio < 1.0 breaks telescoping conservation on adjacent kept frames
        s_down = schedule_build.build([5.0] * 10, fps=60.0, out_fps=30.0, adaptive=False)
        self.assertNotEqual(s_down.total_frames, timeline.output_frames(11, 0.5))


class ScheduleAndMaskInvariantsTest(unittest.TestCase):
    def test_p02_universal_schedule_invariants_across_all_modes(self) -> None:
        """覆盖 CE-1（真静止段首尾边界）、CE-2（伪60修复末间隙/转场邻接静止）及全部守恒律。"""
        def gen(rng: random.Random):
            n = rng.randint(12, 160)
            diffs = []
            chroma = []
            box = []
            peak = []
            signed = []
            anchor = []
            fres = []
            cmag = []
            cjerk = []
            fval = []
            fp98 = []
            i = 0
            while i < n:
                kind = rng.choice(['motion', '30in60', '20in60', 'static', 'dup_then_static', 'cut', 'cam'])
                seg = min(n - i, rng.randint(4, 24))
                if kind == 'cut':
                    diffs.append(rng.uniform(25.0, 90.0))
                    chroma.append(rng.uniform(5.0, 40.0))
                    box.append(diffs[-1]); peak.append(60.0); signed.append(0.0); anchor.append(60.0)
                    fres.append(-1.0); cmag.append(0.0); cjerk.append(0.0); fval.append(0); fp98.append(-1.0)
                    i += 1
                    continue
                for k in range(seg):
                    if kind == 'static' or (kind == 'dup_then_static' and k >= 2):
                        d, c, bd, pt, sd, ap, fr, cm, cj, fv, p98 = 0.01, 0.01, 0.01, 0.05, 0.0, 0.05, 0.02, 0.0, 0.0, 40, 0.001
                    elif kind == 'dup_then_static':
                        d, c, bd, pt, sd, ap, fr, cm, cj, fv, p98 = 0.7, 0.1, 0.7, 1.0, 0.0, 0.5, 0.4, 0.0, 0.0, 40, 0.005
                    elif kind == '30in60' and (k % 2 == 1):
                        d, c, bd, pt, sd, ap, fr, cm, cj, fv, p98 = 0.05, 0.05, 0.05, 0.2, 0.0, 0.2, 0.05, 0.0, 0.0, 40, 0.002
                    elif kind == '20in60' and (k % 3 != 0):
                        d, c, bd, pt, sd, ap, fr, cm, cj, fv, p98 = 0.05, 0.05, 0.05, 0.2, 0.0, 0.2, 0.05, 0.0, 0.0, 40, 0.002
                    elif kind == 'cam':
                        is_dup = (k % 2 == 1)
                        d, c, bd, pt, sd, ap = 4.0, 1.0, 3.8, 12.0, 0.1, 10.0
                        fr = 0.08 if is_dup else 2.2
                        cm, cj, fv, p98 = 2.0, 0.1, 40, (0.002 if is_dup else 0.04)
                    else:
                        d = rng.uniform(2.5, 8.0)
                        c = rng.uniform(0.1, 6.0)
                        bd, pt, sd, ap = d * 0.9, d * 2.5, rng.uniform(-0.5, 0.5), d * 2.0
                        fr, cm, cj, fv, p98 = d * 0.5, 0.1, 0.05, 140, rng.uniform(0.005, 0.05)
                    diffs.append(d); chroma.append(c); box.append(bd); peak.append(pt)
                    signed.append(sd); anchor.append(ap); fres.append(fr); cmag.append(cm)
                    cjerk.append(cj); fval.append(fv); fp98.append(p98)
                    i += 1
            adaptive = rng.choice([True, False])
            fps = rng.choice([30.0, 59.94, 60.0])
            out_fps = fps * rng.choice([1.0, 1.5, 2.0])
            mode_pick = rng.choice(['std', 'cap30', 'cap24', 'cap25', 'ov', 'repair_bad', 'repair_drop'])
            fps_cap = {'cap30': 30.0, 'cap24': 24.0, 'cap25': 25.0}.get(mode_pick)
            if fps_cap is not None and fps_cap >= fps:
                fps_cap = fps / 2.0
            ovs = []
            if mode_pick in ('ov', 'repair_bad', 'repair_drop'):
                for _ in range(rng.randint(1, 3)):
                    s = rng.randint(0, n)
                    e = rng.randint(s + 1, n + 1)
                    m = rng.choice(['native', 'static', 'auto', 'cap'])
                    ovs.append(rate_cap.RateOverride(s, e, m, 24.0 if m == 'cap' else None))
            repair_mode = {'repair_bad': 'bad_only', 'repair_drop': 'drop_parity'}.get(mode_pick)
            fdata = None
            if repair_mode:
                nf = n + 1
                fdata = forensics.ForensicsData(
                    s1_sharp=[0.25 if (f % 2) else 0.0 for f in range(nf)],
                    s2_part=[0.25 if (f % 2) else 0.0 for f in range(nf)],
                    s3_ghost=[0.25 if (f % 2) else 0.0 for f in range(nf)],
                    s4_linear_dip=[0.25 if (f % 2) else 0.0 for f in range(nf)],
                    mot_frac=[0.2] * nf,
                )
            return (diffs, chroma, box, peak, signed, anchor, fres, cmag, cjerk, fval, fp98,
                    adaptive, fps, out_fps, fps_cap, ovs, repair_mode, fdata)

        def prop(sample) -> bool:
            (diffs, chroma, box, peak, signed, anchor, fres, cmag, cjerk, fval, fp98,
             adaptive, fps, out_fps, fps_cap, ovs, repair_mode, fdata) = sample
            n = len(diffs)
            nf = n + 1
            sched = schedule_build.build(
                diffs, fps=fps, out_fps=out_fps, dup_thr=0.25, scene_thr=20.0,
                adaptive=adaptive, chroma=chroma, box_diffs=box, peak_tiles=peak,
                signed_diffs=signed, anchor_peaks=anchor, flow_res=fres,
                cam_mag=cmag, cam_jerk=cjerk, flow_valid=fval, flow_p98=fp98,
                static_min_run=6, fps_cap=fps_cap, overrides=ovs,
                forensics=fdata, repair_mode=repair_mode,
            )
            # 1. All masks match gap length
            for m in (sched.hold_mask, sched.static_mask, sched.protected_mask,
                      sched.cut_mask, sched.cam_mask, sched.shake_mask, sched.chroma_mask):
                self.assertEqual(len(m), n)
            # 2. Cut => not hold and not static; Static => hold
            for g in range(n):
                if sched.cut_mask[g]:
                    self.assertFalse(sched.hold_mask[g], f'cut gap {g} marked hold')
                    self.assertFalse(sched.static_mask[g], f'cut gap {g} marked static')
                if sched.static_mask[g]:
                    self.assertTrue(sched.hold_mask[g], f'static gap {g} not marked hold')
            # 3. Count conservation: holds == dups + statics
            self.assertEqual(sched.holds, sched.dups + sched.statics)
            # 4. Keep bounds & strict ordering & last insert == 0
            self.assertEqual(sched.keep[0], 0)
            self.assertEqual(sched.keep[-1], nf - 1)
            for a, b in zip(sched.keep, sched.keep[1:]):
                self.assertLess(a, b)
            self.assertEqual(sched.insert[sched.keep[-1]], 0)
            # 5. Frame conservation (ratio >= 1.0)
            self.assertEqual(sched.total_frames, timeline.output_frames(nf, out_fps / fps))
            # 6. Every maximal static run preserves BOTH start & end frames and sets Static=1 (CE-1)
            keep_set = set(sched.keep)
            g = 0
            while g < n:
                if not sched.static_mask[g]:
                    g += 1
                    continue
                s = g
                while g < n and sched.static_mask[g]:
                    g += 1
                e = g
                self.assertIn(s, keep_set, f'static run [{s}, {e}] dropped start frame {s}')
                self.assertIn(e, keep_set, f'static run [{s}, {e}] dropped end frame {e}')
                self.assertIn(e, sched.static_keep, f'static run [{s}, {e}] missing Static=1')
            return True

        _forall(self, trials=120, seed=202, gen=gen, prop=prop, label='schedule-universal-invariants')


class HistoricalBugPropertyTest(unittest.TestCase):
    def test_p03_isoluminant_chroma_gate_both_policies(self) -> None:
        def gen(rng: random.Random):
            n = rng.randint(15, 60)
            jump_idxs = sorted(rng.sample(range(n), rng.randint(1, 5)))
            chroma = [rng.uniform(5.0, 40.0) if i in jump_idxs else rng.uniform(0.0, 2.0) for i in range(n)]
            adaptive = rng.choice([True, False])
            return n, jump_idxs, chroma, adaptive

        def prop(sample) -> bool:
            n, jump_idxs, chroma, adaptive = sample
            sched = schedule_build.build([0.0] * n, fps=60.0, out_fps=60.0, dup_thr=1.0,
                                         adaptive=adaptive, chroma=chroma, chroma_thr=4.0)
            for idx in jump_idxs:
                self.assertFalse(sched.hold_mask[idx])
                self.assertFalse(sched.static_mask[idx])
                self.assertTrue(sched.chroma_mask[idx])
            return True

        _forall(self, trials=60, seed=303, gen=gen, prop=prop, label='chroma-gate')

    def test_p04_cross_cut_local_p90_isolation(self) -> None:
        def gen(rng: random.Random):
            shot_len = rng.randint(20, 40)
            shot = [rng.uniform(0.2, 2.0) for _ in range(shot_len)]
            cut_spike = rng.uniform(25.0, 255.0)
            return shot, cut_spike

        def prop(sample) -> bool:
            shot, cut_spike = sample
            s_alone = schedule_build.build(shot, fps=60.0, out_fps=60.0, adaptive=True, scene_thr=20.0)
            s_with_cut = schedule_build.build(shot + [cut_spike] + [5.0] * 10, fps=60.0, out_fps=60.0,
                                              adaptive=True, scene_thr=20.0)
            self.assertEqual(s_alone.hold_mask, s_with_cut.hold_mask[:len(shot)])
            return True

        _forall(self, trials=60, seed=404, gen=gen, prop=prop, label='cross-cut-isolation')

    def test_p05_cadence_phase_flip_and_bframe_ripple_rejection(self) -> None:
        # 30->60 with random phase flip in the middle
        def gen_flip(rng: random.Random):
            n1 = rng.randint(16, 30) * 2
            n2 = rng.randint(16, 30) * 2
            hi = rng.uniform(2.0, 6.0)
            lo = rng.uniform(0.05, 0.35)
            d1 = [hi if (i % 2 == 0) else lo for i in range(n1)]
            d2 = [lo if (i % 2 == 0) else hi for i in range(n2)]
            return n1, d1 + d2

        def prop_flip(sample) -> bool:
            n1, diffs = sample
            sched = schedule_build.build(diffs, fps=60.0, out_fps=60.0, adaptive=True, dup_thr=0.5)
            # Deep inside each half, valley frames must be held and peak frames kept
            for i in range(4, n1 - 4):
                self.assertEqual(sched.hold_mask[i], i % 2 == 1)
            for i in range(n1 + 4, len(diffs) - 4):
                self.assertEqual(sched.hold_mask[i], (i - n1) % 2 == 0)
            return True

        _forall(self, trials=40, seed=505, gen=gen_flip, prop=prop_flip, label='phase-flip-cadence')

        # B-frame period-4 ripple (P, B_leaf, B_ref, B_leaf) never misclassified as cadence
        def gen_bframe(rng: random.Random):
            base = rng.uniform(2.0, 5.0)
            n = rng.randint(24, 60)
            pat = [base * 1.15, base * 0.90, base * 1.05, base * 0.85]
            return [pat[i % 4] for i in range(n)]

        def prop_bframe(diffs) -> bool:
            gaps = gap_mod.make_gaps(diffs)
            holds = gap_mod.local_cadence_holds([(0, len(gaps))], gaps, ratio=2.0)
            self.assertEqual(holds, set())
            return True

        _forall(self, trials=40, seed=506, gen=gen_bframe, prop=prop_bframe, label='bframe-ripple')

    def test_p06_overlay_fade_and_anchor_drift_protection(self) -> None:
        # 60fps small overlay on 30fps background must NOT be held
        def gen_ov(rng: random.Random):
            n = rng.randint(24, 50)
            bg_hi = rng.uniform(3.0, 7.0)
            pt_val = rng.uniform(10.0, 25.0)
            diffs = [bg_hi if (i % 2 == 0) else 0.08 for i in range(n)]
            box = [bg_hi * 0.9 if (i % 2 == 0) else 0.05 for i in range(n)]
            peak = [pt_val] * n
            return diffs, box, peak

        def prop_ov(sample) -> bool:
            diffs, box, peak = sample
            sched = schedule_build.build(
                diffs, fps=60.0, out_fps=60.0, adaptive=True,
                box_diffs=box, peak_tiles=peak, signed_diffs=[0.0] * len(diffs),
                anchor_peaks=list(peak),
            )
            self.assertEqual(sched.holds, 0)
            return True

        _forall(self, trials=30, seed=601, gen=gen_ov, prop=prop_ov, label='60fps-overlay-protect')

        # Unidirectional fade protected
        def gen_fade(rng: random.Random):
            n = rng.randint(10, 30)
            sign = rng.choice([-1.0, 1.0])
            step = rng.uniform(0.02, 0.08)
            diffs = [step] * n
            signed = [sign * step * 0.92] * n
            return diffs, signed

        def prop_fade(sample) -> bool:
            diffs, signed = sample
            n = len(diffs)
            sched = schedule_build.build(
                diffs, fps=60.0, out_fps=60.0, adaptive=True, dup_thr=0.5,
                box_diffs=diffs, peak_tiles=[0.5] * n, signed_diffs=signed,
                anchor_peaks=[0.5] * n,
            )
            self.assertEqual(sched.holds, 0)
            return True

        _forall(self, trials=30, seed=602, gen=gen_fade, prop=prop_fade, label='unidirectional-fade')

    def test_p07_motion_sandwich_stays_dup_not_static(self) -> None:
        def gen(rng: random.Random):
            min_run = rng.randint(4, 8)
            hold_len = rng.randint(min_run, max(12, min_run * 2) - 1)
            return min_run, hold_len

        def prop(sample) -> bool:
            min_run, hold_len = sample
            diffs = [4.0] * 4 + [0.02] * hold_len + [4.0] * 4
            sched = schedule_build.build(
                diffs, fps=60.0, out_fps=60.0, dup_thr=0.5,
                adaptive=False, static_min_run=min_run,
            )
            self.assertEqual(sched.statics, 0)
            self.assertEqual(sched.dups, hold_len)
            return True

        _forall(self, trials=40, seed=707, gen=gen, prop=prop, label='motion-sandwich-guard')

    def test_p08_letterbox_smart_cut_promotion(self) -> None:
        def gen(rng: random.Random):
            scene_thr = rng.uniform(18.0, 26.0)
            cut_diff = rng.uniform(max(8.5, 0.55 * scene_thr), scene_thr - 0.5)
            return scene_thr, cut_diff

        def prop(sample) -> bool:
            scene_thr, cut_diff = sample
            n = 15
            diffs = [1.0] * n
            diffs[7] = cut_diff
            chroma = [0.5] * n
            chroma[7] = 8.0
            peak = [3.0] * n
            peak[7] = 55.0
            fval = [40] * n
            fval[7] = 2
            gaps = gap_mod.make_gaps(diffs, chroma, scene_thr, peak_tiles=peak, flow_valid=fval)
            self.assertTrue(gaps[7].cut)
            return True

        _forall(self, trials=40, seed=808, gen=gen, prop=prop, label='letterbox-smart-cut')

    def test_p09_b2_dual_channel_and_ce10_no_sentinel_false_holds(self) -> None:
        # CE-10: periodic invalid flow (flow_valid < 12) on pure 60fps motion must NEVER trigger phantom cadence holds
        def gen(rng: random.Random):
            n = rng.randint(15, 45)
            period = rng.choice([2, 3, 5])
            base_res = rng.uniform(1.6, 4.0)
            fres = [-1.0 if (i % period == 0) else base_res for i in range(n)]
            fval = [0 if (i % period == 0) else 40 for i in range(n)]
            return n, fres, fval

        def prop(sample) -> bool:
            n, fres, fval = sample
            sched = schedule_build.build(
                [5.0] * n, fps=60.0, out_fps=60.0, adaptive=True,
                flow_res=fres, flow_valid=fval, cam_mag=[2.5] * n, cam_jerk=[0.1] * n,
            )
            self.assertEqual(sum(sched.hold_mask), 0)
            return True

        _forall(self, trials=50, seed=909, gen=gen, prop=prop, label='b2-no-sentinel-false-hold')

        # Static scene + 60fps camera pan never held or frozen
        def gen_pan(rng: random.Random):
            n = rng.randint(15, 40)
            cm = rng.uniform(0.6, 6.0)
            fr = rng.uniform(0.02, 0.15)
            return n, cm, fr

        def prop_pan(sample) -> bool:
            n, cm, fr = sample
            sched = schedule_build.build(
                [3.0] * n, fps=60.0, out_fps=60.0, adaptive=True,
                flow_res=[fr] * n, flow_valid=[50] * n, cam_mag=[cm] * n, cam_jerk=[0.05] * n,
            )
            self.assertEqual(sched.holds, 0)
            self.assertEqual(sched.statics, 0)
            return True

        _forall(self, trials=40, seed=910, gen=gen_pan, prop=prop_pan, label='b2-static-pan-never-held')


class AlgorithmicEquivalencePropertyTest(unittest.TestCase):
    def test_p10_vectorized_cam_jerks_matches_scalar_reference(self) -> None:
        def ref_jerks(models, raw_ys, w0, h0, scale_full):
            n = len(models)
            corners = np.array([[0.0, 0.0], [float(w0), 0.0], [0.0, float(h0)], [float(w0), float(h0)]], dtype=np.float32)
            vecs = np.zeros((n, 4, 2), dtype=np.float32)
            valid = [False] * n
            clean_cam = [False] * n
            for i, (m, ry) in enumerate(zip(models, raw_ys)):
                a, b, tx, ty = float(m[0]), float(m[1]), float(m[2]), float(m[3])
                fres, nv, ninl = float(m[5]), float(m[6]), float(m[7])
                if nv >= 12.0 and ninl >= 8.0 and ry < 18.0:
                    vecs[i, :, 0] = ((a * corners[:, 0] - b * corners[:, 1] + tx) - corners[:, 0]) * scale_full
                    vecs[i, :, 1] = ((b * corners[:, 0] + a * corners[:, 1] + ty) - corners[:, 1]) * scale_full
                    valid[i] = True
                    if 0.0 <= fres < 1.5:
                        clean_cam[i] = True
            jerks = [0.0] * n
            for i in range(n):
                if not valid[i]:
                    continue
                if clean_cam[i]:
                    c_near = [float(np.linalg.norm(vecs[i] - vecs[i + d], axis=1).mean())
                              for d in (-1, 1, -2, 2) if 0 <= i + d < n and clean_cam[i + d]]
                    if not c_near:
                        c_near = [float(np.linalg.norm(vecs[i] - vecs[i + d], axis=1).mean())
                                  for d in (-3, 3) if 0 <= i + d < n and clean_cam[i + d]]
                    if c_near:
                        jerks[i] = min(c_near)
                        continue
                s1 = [float(np.linalg.norm(vecs[i] - vecs[i + d], axis=1).mean())
                      for d in (-1, 1) if 0 <= i + d < n and valid[i + d]]
                s2 = [float(np.linalg.norm(vecs[i] - vecs[i + d], axis=1).mean())
                      for d in (-2, 2) if 0 <= i + d < n and valid[i + d]]
                if s1 and s2:
                    jerks[i] = min(min(s1), 0.75 * min(s2))
                elif s1:
                    jerks[i] = min(s1)
                elif s2:
                    jerks[i] = 0.75 * min(s2)
            return jerks

        def gen(rng: random.Random):
            n = rng.randint(1, 50)
            models = []
            raw_ys = []
            for _ in range(n):
                models.append([
                    rng.uniform(0.98, 1.02), rng.uniform(-0.02, 0.02),
                    rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0),
                    0.0,
                    rng.choice([-1.0, rng.uniform(0.0, 3.0)]),
                    rng.choice([0.0, 10.0, 20.0, 40.0]),
                    rng.choice([0.0, 6.0, 12.0, 30.0]),
                ])
                raw_ys.append(rng.choice([1.0, 5.0, 25.0]))
            return models, raw_ys

        def prop(sample) -> bool:
            models, raw_ys = sample
            got = _compute_cam_jerks(models, raw_ys, 480, 270, 4.0)
            exp = ref_jerks(models, raw_ys, 480, 270, 4.0)
            self.assertEqual(len(got), len(exp))
            for a, b in zip(got, exp):
                self.assertLessEqual(abs(a - b), 1e-4 + 1e-5 * abs(b))
            return True

        _forall(self, trials=50, seed=1010, gen=gen, prop=prop, label='cam-jerks-equiv')

    def test_p11_fast_local_cadence_and_sliding_p90_bit_exact(self) -> None:
        def gen(rng: random.Random):
            n = rng.randint(4, 90)
            mode = rng.choice(['rand', 'p2', 'p3', 'p5', 'mixed'])
            gaps = []
            use_pt = rng.choice([True, False])
            for i in range(n):
                if mode == 'p2':
                    d = rng.uniform(3.0, 6.0) if (i % 2 == 0) else rng.uniform(0.02, 0.4)
                elif mode == 'p3':
                    d = rng.uniform(3.0, 6.0) if (i % 3 == 0) else rng.uniform(0.02, 0.4)
                elif mode == 'p5':
                    d = rng.uniform(3.0, 6.0) if (i % 5 in (0, 2)) else rng.uniform(0.02, 0.4)
                else:
                    d = rng.uniform(0.0, 8.0)
                pt = rng.uniform(0.0, 20.0) if use_pt else -1.0
                gaps.append(Gap(i, d, peak_tile=pt))
            ratio = rng.uniform(1.2, 3.0)
            half = rng.randint(4, 14)
            pt_thr = rng.choice([0.0, 5.0, 8.0])
            return gaps, ratio, half, pt_thr

        def prop(sample) -> bool:
            gaps, ratio, half, pt_thr = sample
            spans = [(0, len(gaps))]
            got = gap_mod.local_cadence_holds(spans, gaps, ratio=ratio, half_window=half, local_peak_thr=pt_thr)
            exp = _ref_local_cadence_holds(spans, gaps, ratio=ratio, half_window=half, local_peak_thr=pt_thr)
            self.assertEqual(got, exp)
            vals = [g.effective_diff for g in gaps]
            self.assertEqual(gap_mod.sliding_p90(vals, half),
                             [gap_mod.local_p90(vals, i, half) for i in range(len(vals))])
            return True

        _forall(self, trials=80, seed=1111, gen=gen, prop=prop, label='cadence-and-p90-bit-exact')

    def test_p12_rate_cap_overrides_dp_and_on_general_cap_bit_exact(self) -> None:
        # 1. normalize_overrides: disjoint, ordered, bounded, idempotent
        def gen_ov(rng: random.Random):
            total = rng.randint(2, 200)
            raw = [
                rate_cap.RateOverride(
                    rng.randint(-10, total + 10),
                    rng.randint(-10, total + 10),
                    rng.choice(['native', 'auto', 'cap', 'static', 'bogus']),
                    rng.choice([None, -5.0, 0.0, 24.0, float('nan')]),
                )
                for _ in range(rng.randint(0, 12))
            ]
            return raw, total

        def prop_ov(sample) -> bool:
            raw, total = sample
            norm = rate_cap.normalize_overrides(raw, total)
            for a in norm:
                self.assertGreaterEqual(a.start_frame, 0)
                self.assertLess(a.start_frame, a.end_frame)
                self.assertLessEqual(a.end_frame, total)
                self.assertIn(a.mode, rate_cap.OVERRIDE_MODES)
            for a, b in zip(norm, norm[1:]):
                self.assertLessEqual(a.end_frame, b.start_frame)
            self.assertEqual(rate_cap.normalize_overrides(norm, total), norm)
            return True

        _forall(self, trials=100, seed=1201, gen=gen_ov, prop=prop_ov, label='normalize-overrides')

        # 2. CE-5: override_from_dict never returns inverted interval
        for s, e in [(-10, -5), (-10, 0), (5, 5), (10, 3)]:
            self.assertIsNone(rate_cap.override_from_dict({'start_frame': s, 'end_frame': e, 'mode': 'native'}))

        # 3. CE-6: _dp_window_budget with allow_t1=True never exceeds K in [0..W-1] when t=1 skipped
        kept6 = rate_cap._dp_window_budget([True, True, True, False, True], [0.0, 0.01, 10.0, 0.0, 10.0], 5, 2, 2, True)
        if 1 not in kept6:
            self.assertLessEqual(len(kept6), 2)

        # 4. O(N) _solve_general_cap bit-exact equivalence to O(N^2) reference
        def gen_cap(rng: random.Random):
            n = rng.randint(5, 120)
            cand = [True] + [rng.random() > 0.2 for _ in range(n - 1)]
            weights = [0.0] + [rng.uniform(0.01, 5.0) for _ in range(n - 1)]
            cap_fps = rng.choice([25.0, 17.0, 22.0, 35.0, 42.0])
            allow_t1 = rng.choice([True, False])
            return cand, weights, 60.0 / cap_fps, 60.0, allow_t1

        def prop_cap(sample) -> bool:
            cand, weights, ratio, sfps, allow_t1 = sample
            got = rate_cap._solve_general_cap(cand, weights, ratio, sfps, allow_t1)
            exp = _ref_solve_general_cap_n2(cand, weights, ratio, sfps, allow_t1)
            self.assertEqual(got, exp)
            self.assertIn(0, got)
            for t in got:
                if t > 0:
                    self.assertTrue(cand[t])
            return True

        _forall(self, trials=80, seed=1202, gen=gen_cap, prop=prop_cap, label='general-cap-bit-exact')


class ForensicsHybridConfigUIPropertyTest(unittest.TestCase):
    def test_p13_forensics_bpyramid_av1_and_cut_blocking(self) -> None:
        # B-pyramid (spatial-only S1/S2 alternating, S3=S4=0) never triggers is_fake
        def gen_bp(rng: random.Random):
            n = rng.randint(60, 140)
            amp = rng.uniform(0.05, 0.6)
            return forensics.ForensicsData(
                s1_sharp=[amp if (i % 2) else 0.0 for i in range(n)],
                s2_part=[amp if (i % 2) else 0.0 for i in range(n)],
                s3_ghost=[0.0] * n,
                s4_linear_dip=[0.0] * n,
                mot_frac=[0.2] * n,
            )

        def prop_bp(fd) -> bool:
            rep = forensics.analyze_forensics(fd)
            self.assertFalse(rep.is_fake)
            self.assertFalse(rep.has_fake_frames)
            return True

        _forall(self, trials=30, seed=1301, gen=gen_bp, prop=prop_bp, label='forensics-bpyramid-no-fp')

        # Cut ±2 frames ALWAYS blocked (s_fused == 0.0 and excluded from bad_frames)
        n = 80
        cuts = [i == 40 for i in range(n - 1)]
        fd = forensics.ForensicsData([0.9] * n, [0.9] * n, [0.9] * n, [0.9] * n, [0.5] * n)
        rep = forensics.analyze_forensics(fd, cut_mask=cuts)
        for f in (0, 1, 39, 40, 41, 42, n - 2, n - 1):
            self.assertEqual(rep.s_fused[f], 0.0)
        bad_idxs = {f for f, _ in rep.bad_frames}
        self.assertTrue(bad_idxs.isdisjoint({0, 1, 39, 40, 41, 42, n - 2, n - 1}))
        scores = [sc for _, sc in rep.bad_frames]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_p14_hybrid_route_conservation_and_ce11_static_barrier(self) -> None:
        def gen(rng: random.Random):
            n = rng.randint(10, 60)
            gaps = []
            for i in range(n):
                is_cut = (rng.random() < 0.08)
                fv = rng.choice([20, 80, 150, 220])
                p98 = rng.uniform(0.0, 0.06) if rng.random() > 0.1 else -1.0
                gaps.append(Gap(i, 40.0 if is_cut else 2.0, flow_res=rng.uniform(0.0, 15.0),
                                flow_valid=fv, flow_p98=p98, cut=is_cut))
            keep = [0] + sorted(rng.sample(range(1, n), rng.randint(1, n - 1))) + [n]
            static_keep = {k for k in keep[1:] if rng.random() < 0.15}
            pad_r = rng.choice([0, 1, 2, 3])
            return keep, gaps, static_keep, pad_r

        def prop(sample) -> bool:
            keep, gaps, static_keep, pad_r = sample
            plan = hybrid_route.plan_hybrid_routes(keep, gaps, static_keep=static_keep, pad_radius=pad_r)
            self.assertEqual(
                plan.gimm_gaps + plan.rife_confirmed_gaps + plan.verify_gaps,
                plan.total_active_gaps,
            )
            for k, eng in plan.engine_by_keep.items():
                self.assertIn(eng, (0, 1, 2))
                if k in static_keep:
                    self.assertEqual(eng, hybrid_route.ENGINE_RIFE_CONFIRMED)
            return True

        _forall(self, trials=80, seed=1401, gen=gen, prop=prop, label='hybrid-route-conservation')

        # CE-11: pad_radius=2 must stop at static_keep and never jump across it
        gaps11 = [Gap(0, 5.0, flow_p98=0.05, flow_valid=200),
                  Gap(1, 0.0, flow_p98=0.0, flow_valid=200),
                  Gap(2, 1.0, flow_p98=0.01, flow_valid=200)]
        rp11 = hybrid_route.plan_hybrid_routes([0, 1, 2, 3], gaps11, static_keep={2}, pad_radius=2)
        self.assertEqual(rp11.engine_by_keep[3], hybrid_route.ENGINE_RIFE_CONFIRMED)

    def test_p15_config_sanitize_and_uibox_finiteness_ce3_ce4(self) -> None:
        weird_vals = [
            float('nan'), float('inf'), float('-inf'), 'nan', 'inf', '-inf',
            None, '', 'abc', -9999, 99999, True, False, [], {}, 0.0, 29, 36.7,
        ]

        def gen_cfg(rng: random.Random):
            d = {}
            for k in list(config.DEFAULTS) + ['adaptive', '_internal_tmp']:
                if rng.random() < 0.5:
                    d[k] = rng.choice(weird_vals)
            return d

        def prop_cfg(d) -> bool:
            c = config.sanitize(d)
            self.assertNotIn('adaptive', c)
            self.assertNotIn('_internal_tmp', c)
            for k, (lo, hi) in config._RANGES.items():
                v = c[k]
                self.assertTrue(math.isfinite(v), f'{k}={v!r} not finite')
                self.assertGreaterEqual(v, lo)
                self.assertLessEqual(v, hi)
            for k in config._FLAGS:
                self.assertIsInstance(c[k], bool)
            self.assertIn(c['model'], config.MODEL_LABELS)
            self.assertIn(c['encoder'], config.ENCODER_SPECS)
            self.assertEqual(c['drba'], c['rhythm_mode'] == 'drba')
            # Idempotency
            self.assertEqual(config.sanitize(c), c)
            return True

        _forall(self, trials=150, seed=1501, gen=gen_cfg, prop=prop_cfg, label='config-sanitize')

        # CE-4: UiBox finiteness + normalization + round-trip
        for bad in (float('nan'), float('inf'), float('-inf')):
            self.assertIsNone(ui_mask.UiBox(bad, 0.0, 0.5, 1.0).normalized())
            self.assertIsNone(ui_mask.UiBox(0.0, bad, 0.5, 1.0).normalized())

        def gen_boxes(rng: random.Random):
            return [
                ui_mask.UiBox(rng.uniform(-0.5, 1.5), rng.uniform(-0.5, 1.5),
                              rng.uniform(-0.5, 1.5), rng.uniform(-0.5, 1.5))
                for _ in range(rng.randint(0, 24))
            ]

        def prop_boxes(boxes) -> bool:
            norm = ui_mask.normalize_ui_boxes(boxes)
            self.assertLessEqual(len(norm), 16)
            for b in norm:
                self.assertTrue(0.0 <= b.x0 < b.x1 <= 1.0)
                self.assertTrue(0.0 <= b.y0 < b.y1 <= 1.0)
                self.assertGreaterEqual(b.x1 - b.x0, 0.00499)
                self.assertGreaterEqual(b.y1 - b.y0, 0.00499)
            rt = ui_mask.parse_ui_boxes_arg(ui_mask.format_ui_boxes_arg(norm))
            self.assertEqual(rt, norm)
            return True

        _forall(self, trials=80, seed=1502, gen=gen_boxes, prop=prop_boxes, label='uibox-roundtrip')

    def test_p16_render_plan_contracts(self) -> None:
        src = Path('in.mp4')
        dst = Path('out.mp4')
        tbl = Path('sched.csv')
        # Valid schedule MUST emit --schedule
        for mode in ('classic', 'target', 'auto'):
            p = render.plan_render(render.RenderOptions(
                mode=mode, source=src, output=dst, model='4.22_lite', cq=29,
                dup_thr=0.5, scene_thr=20.0, source_fps=60.0,
                target_fps=(120.0 if mode in ('classic', 'target') else None),
                schedule=tbl, schedule_valid=True,
            ))
            self.assertIsNone(p.error)
            self.assertIn('--schedule', p.args)
            self.assertTrue(p.used_schedule)
        # DRBA + fps_cap / repair / gimm always rejected
        for kw in ({'fps_cap_enabled': True}, {'repair_fake60_enabled': True}, {'model': 'gimm_fast'}):
            opts = {'mode': 'auto', 'source': src, 'output': dst, 'model': '4.22_lite',
                    'cq': 29, 'dup_thr': 0.5, 'scene_thr': 20.0, 'drba': True, 'drba_strength': 1.0}
            opts.update(kw)
            self.assertIsNotNone(render.plan_render(render.RenderOptions(**opts)).error)

    def test_p17_curve_stats_csv_and_cache_roundtrip_ce8_ce9_ce12(self) -> None:
        # CE-8: cut at gap 0 counted in stats()['frozen']
        an8 = media.Analysis(diffs=[30.0, 5.0, 5.0], fps=30.0, total_frames=4)
        self.assertEqual(an8.stats(dup=1.0, scene=20.0, target_fps=60.0)['frozen'], 1)
        self.assertEqual([k for k, _ in an8.schedule_rows(dup=1.0)], [0, 1, 2, 3])

        # Curve invariants
        def gen_curve(rng: random.Random):
            n = rng.randint(5, 300)
            fps = rng.choice([24.0, 30.0, 60.0])
            diffs = [rng.choice([0.05, 4.0, 35.0]) for _ in range(n)]
            cuts = [d >= 20.0 for d in diffs]
            return media.Analysis(diffs=diffs, fps=fps, total_frames=n + 1), cuts

        def prop_curve(sample) -> bool:
            an, cuts = sample
            xs, ys = an.curve(dup=0.5, cuts=cuts)
            self.assertEqual(len(xs), len(ys))
            self.assertEqual(xs[0], 0.0)
            self.assertAlmostEqual(xs[-1], an.total_frames / an.fps, places=6)
            for a, b in zip(xs, xs[1:]):
                self.assertLessEqual(a, b)
            for y in ys:
                self.assertGreaterEqual(y, 0.0)
                self.assertLessEqual(y, an.fps + 1e-9)
            return True

        _forall(self, trials=60, seed=1701, gen=gen_curve, prop=prop_curve, label='curve-invariants')

        # CE-9: 2-frame video cache round-trip + bool version rejected
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            vid = tdp / 'two.mp4'
            vid.write_bytes(b'abc')
            an = media.Analysis(diffs=[5.0], fps=60.0, total_frames=2)
            self.assertIsNotNone(analysis_store.save_cache(vid, an, cache_dir=tdp))
            loaded = analysis_store.load_cache(vid, cache_dir=tdp)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.analysis.diffs, [5.0])

            # CE-12: load_schedule ignores non-zero last-row InsertAfter in total
            csv_p = tdp / 'sched.csv'
            csv_p.write_text('KeepIndex,InsertAfter,Chroma,Static,Engine\n0,1,0,0,2\n2,99,0,1,1\n', encoding='utf-8')
            keep, ins_before, total, _fi, static_rows, route = load_schedule(csv_p)
            self.assertEqual(keep, {0, 2})
            self.assertEqual(ins_before, {2: 1})
            self.assertEqual(total, 3)  # 2 kept + 1 insert, NOT 2 + 100
            self.assertEqual(static_rows, {2})
            self.assertEqual(route, {0: 2, 2: 1})


if __name__ == '__main__':
    unittest.main()
