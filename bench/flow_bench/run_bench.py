"""End-to-end runner for Benchmark 1 (60fps cam + 30fps base) & Benchmark 2 (VFI forensics).

Generates datasets if not cached, runs all candidate detectors, computes full diagnostic
metrics (including real TensorRIFE end-to-end Oracle60 verification), and writes:
  - bench/flow_bench/results/metrics.json
  - bench/flow_bench/results/report.md
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

BENCH_ROOT = Path(__file__).resolve().parent
PROJECT = BENCH_ROOT.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bench.flow_bench.datasets import build_all_datasets, decode_frames_bgr, OUT_W, OUT_H, PY
from bench.flow_bench.detectors_b1 import (
    B3DrbaFlowRunner,
    _iter_video_frames_bgr,
    run_b0,
    run_b1a_phase_gmc,
    run_b1b_affine_gmc,
    run_b2_sparse_voting,
)
from bench.flow_bench.detectors_b2 import analyze_b2_signals
from tensorrife.schedule_build import Schedule
from tensorrife.domain import timeline

RESULTS_DIR = BENCH_ROOT / "results"


# ---------------------------------------------------------------------------
# Metric helpers (stdlib + numpy only, no sklearn dependency)
# ---------------------------------------------------------------------------

def prf1(pred: list[int], gt: list[int]) -> dict:
    tp = sum(1 for p, g in zip(pred, gt) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(pred, gt) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(pred, gt) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(pred, gt) if p == 0 and g == 0)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1, "fpr": fpr}


def phase_tolerant_f1(pred: list[int], gt: list[int]) -> float:
    """Best F1 over lag in {-1, 0, +1} to separate phase-shift from missed cadence."""
    best = prf1(pred, gt)["f1"]
    n = len(gt)
    if n > 4:
        for shift in (-1, 1):
            if shift == 1:
                f = prf1(pred[1:], gt[:-1])["f1"]
            else:
                f = prf1(pred[:-1], gt[1:])["f1"]
            best = max(best, f)
    return best


def effective_fps_mae(pred_dup: list[int], gt_dup: list[int], fps: float = 60.0) -> float:
    """1-second sliding window effective-fps MAE."""
    w = min(int(round(fps)), len(gt_dup))
    if w <= 0:
        return 0.0
    errs = []
    for s in range(0, len(gt_dup) - w + 1, max(1, w // 4)):
        p_fps = sum(1 for x in pred_dup[s:s + w] if x == 0) * (fps / w)
        g_fps = sum(1 for x in gt_dup[s:s + w] if x == 0) * (fps / w)
        errs.append(abs(p_fps - g_fps))
    return float(statistics.fmean(errs)) if errs else 0.0


def average_precision(scores: list[float], labels: list[int]) -> float:
    """Compute PR-AUC (Average Precision) cleanly with numpy."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = int(y.sum())
    if pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    prec = tp / ranks
    return float((prec * y_sorted).sum() / pos)


def roc_auc(scores: list[float], labels: list[int]) -> float:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    sum_pos = float(ranks[y == 1].sum())
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def best_f1_at_threshold(scores: list[float], labels: list[int]) -> tuple[float, float]:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = int(y.sum())
    if pos == 0:
        return float("nan"), 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    prec = tp / ranks
    rec = tp / pos
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    idx = int(np.argmax(f1s))
    return float(f1s[idx]), float(s_sorted[idx])


def recall_at_fpr(scores: list[float], labels: list[int], max_fpr: float = 0.05) -> float:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    fpr = fp / neg
    ok = np.where(fpr <= max_fpr)[0]
    if len(ok) == 0:
        return 0.0
    return float(tp[ok[-1]] / pos)


# ---------------------------------------------------------------------------
# End-to-End Oracle60 RIFE Verification (Benchmark 1 Tier 3)
# ---------------------------------------------------------------------------

def _write_schedule_from_dup(pred_dup: list[int], n_frames: int, csv_path: Path) -> None:
    """Convert binary pred_dup[n_frames-1] into 4-col Schedule CSV (60->60 dedupe)."""
    sch = Schedule(fps=60.0, out_fps=60.0)
    keep: list[int] = []
    prev = None
    for f in range(n_frames):
        if f > 0 and pred_dup[f - 1]:
            continue
        keep.append(f)
        if prev is not None:
            sch.insert[prev] = timeline.insert_count(prev, f, 1.0)
        prev = f
    if keep and keep[-1] != n_frames - 1:
        p = keep[-1]
        last = n_frames - 1
        keep.append(last)
        sch.insert[p] = timeline.insert_count(p, last, 1.0)
    sch.keep = keep
    if keep:
        sch.insert[keep[-1]] = 0
    sch.write_csv(csv_path)


def _psnr_ssim_seq(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean PSNR (dB) and fast structural similarity (SSIM on Y) over interior frames."""
    n = min(len(a), len(b))
    psnrs, ssims = [], []
    # Skip first & last 2 frames
    for t in range(2, n - 2):
        ya = cv2.cvtColor(a[t], cv2.COLOR_BGR2GRAY).astype(np.float32)
        yb = cv2.cvtColor(b[t], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mse = float(np.mean((ya - yb) ** 2))
        psnrs.append(50.0 if mse < 1e-4 else float(10.0 * math.log10((255.0 ** 2) / mse)))
        # Standard Gaussian-window SSIM
        mu_a = cv2.GaussianBlur(ya, (11, 11), 1.5)
        mu_b = cv2.GaussianBlur(yb, (11, 11), 1.5)
        sig_a2 = cv2.GaussianBlur(ya * ya, (11, 11), 1.5) - mu_a * mu_a
        sig_b2 = cv2.GaussianBlur(yb * yb, (11, 11), 1.5) - mu_b * mu_b
        sig_ab = cv2.GaussianBlur(ya * yb, (11, 11), 1.5) - mu_a * mu_b
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
        den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
        ssims.append(float(np.mean(num / np.maximum(den, 1e-6))))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def run_e2e_oracle_eval(b1_entries: list[dict], b1_preds: dict[str, dict[str, dict]]) -> list[dict]:
    """Run actual RIFE 4.22_lite using predicted schedules and measure gain vs V_oracle60."""
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for entry in b1_entries:
            if not entry.get("oracle_path"):
                continue
            cid = entry["id"]
            in_path = Path(entry["path"])
            oracle_frames = decode_frames_bgr(Path(entry["oracle_path"]), entry["n_frames"], OUT_W, OUT_H)
            in_frames = decode_frames_bgr(in_path, entry["n_frames"], OUT_W, OUT_H)
            base_psnr, base_ssim = _psnr_ssim_seq(in_frames, oracle_frames)
            row = {
                "id": cid,
                "cam_model": entry["cam_model"],
                "input_no_dedupe": {"psnr": round(base_psnr, 3), "ssim": round(base_ssim, 4)},
            }
            schedules_to_test = [
                ("B0_default", b1_preds["B0_default"][cid]["pred_dup"]),
                ("B1b_affine_gmc", b1_preds["B1b_affine_gmc"][cid]["pred_dup"]),
                ("B2_sparse_voting", b1_preds["B2_sparse_voting"][cid]["pred_dup"]),
                ("B3_drba_flow", b1_preds["B3_drba_flow"][cid]["pred_dup"]),
                ("Oracle_GT", entry["gt_dup"]),
            ]
            for tag, dup_mask in schedules_to_test:
                sched_csv = td_path / f"{cid}_{tag}.csv"
                out_mp4 = td_path / f"{cid}_{tag}.mp4"
                _write_schedule_from_dup(dup_mask, entry["n_frames"], sched_csv)
                cmd = [
                    PY, str(PROJECT / "engine" / "interp.py"),
                    "--input", str(in_path),
                    "--output", str(out_mp4),
                    "--model", "4.22_lite",
                    "--match-source",
                    "--schedule", str(sched_csv),
                    "--cq", "16",
                ]
                res = subprocess.run(cmd, cwd=str(PROJECT), capture_output=True, text=True, errors="replace")
                if res.returncode != 0 or not out_mp4.is_file():
                    row[tag] = {"error": res.stderr[-200:]}
                    continue
                out_frames = decode_frames_bgr(out_mp4, entry["n_frames"], OUT_W, OUT_H)
                p, s = _psnr_ssim_seq(out_frames, oracle_frames)
                row[tag] = {
                    "psnr": round(p, 3),
                    "ssim": round(s, 4),
                    "d_psnr": round(p - base_psnr, 3),
                    "d_ssim": round(s - base_ssim, 4),
                }
            rows.append(row)
            print(f"  [E2E Oracle60] {cid}: raw={base_psnr:.2f}dB | "
                  f"B0={row['B0_default'].get('psnr')} | "
                  f"B1b={row['B1b_affine_gmc'].get('psnr')} | "
                  f"B2={row['B2_sparse_voting'].get('psnr')} | "
                  f"B3={row['B3_drba_flow'].get('psnr')} | "
                  f"GT={row['Oracle_GT'].get('psnr')}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Benchmark 1 Execution
# ---------------------------------------------------------------------------

def run_benchmark_1(b1_entries: list[dict]) -> dict:
    print("\n================ RUNNING BENCHMARK 1 ================", flush=True)
    b3_runner = B3DrbaFlowRunner(width=960, height=544)
    algo_names = ["B0_default", "B0_nopk", "B1a_phase_gmc", "B1b_affine_gmc",
                  "B2_sparse_voting", "B3_drba_flow"]
    preds: dict[str, dict[str, dict]] = {a: {} for a in algo_names}

    try:
        for entry in b1_entries:
            cid = entry["id"]
            p = Path(entry["path"])
            print(f"  Evaluating B1 clip: {cid} ({entry['category']})...", flush=True)
            frames = _iter_video_frames_bgr(p)
            preds["B0_default"][cid] = run_b0(p, local_peak_thr=5.0)
            preds["B0_nopk"][cid] = run_b0(p, local_peak_thr=0.0)
            preds["B1a_phase_gmc"][cid] = run_b1a_phase_gmc(p, frames)
            preds["B1b_affine_gmc"][cid] = run_b1b_affine_gmc(p, frames)
            preds["B2_sparse_voting"][cid] = run_b2_sparse_voting(p, frames)
            preds["B3_drba_flow"][cid] = b3_runner.run(p, frames)
    finally:
        b3_runner.close()

    # Aggregate metrics per algorithm
    summary: dict[str, dict] = {}
    per_clip: dict[str, dict[str, dict]] = {a: {} for a in algo_names}

    for algo in algo_names:
        pos_f1s, pos_tf1s, pos_recs, pos_precs, pos_maes = [], [], [], [], []
        neg60_fprs, neg_stat_fprs, neg_stat_freezes = [], [], []
        cut_hits, cut_total = 0, 0
        fps_list = []
        by_cat: dict[str, list[float]] = defaultdict(list)

        for entry in b1_entries:
            cid = entry["id"]
            res = preds[algo][cid]
            fps_list.append(res["fps"])
            gt_dup = entry["gt_dup"]
            gt_cut = entry["gt_cut"]
            pred_dup = res["pred_dup"]
            pred_cut = res["pred_cut"]
            pred_stat = res["pred_static"]

            if gt_dup is None:
                # Real-world golden failure case: report dup ratio, effective fps, residual odd/even ratio
                n_g = len(pred_dup)
                dup_rate = sum(pred_dup) / max(1, n_g)
                sc = res["score"]
                ev_m = statistics.median(sc[0::2]) if sc else 0.0
                od_m = statistics.median(sc[1::2]) if sc else 0.0
                oe_ratio = max(ev_m, od_m) / max(min(ev_m, od_m), 1e-6)
                even_d = sum(pred_dup[0::2])
                odd_d = sum(pred_dup[1::2])
                per_clip[algo][cid] = {
                    "dup_count": sum(pred_dup),
                    "total_gaps": n_g,
                    "dup_rate": round(dup_rate, 3),
                    "eff_fps": round(60.0 * (1.0 - dup_rate), 1),
                    "even_dups": even_d,
                    "odd_dups": odd_d,
                    "score_oe_ratio": round(oe_ratio, 2),
                    "cam_mag_med": round(statistics.median(res["cam_mag"]), 2),
                    "fps": round(res["fps"], 1),
                    "extra": res["extra"],
                }
                continue

            if entry["category"] == "hard_neg_static_cam":
                # Pure static image + 60fps camera pan/zoom -> true desired dup label is ALL 0!
                eval_gt = [0] * len(pred_dup)
            else:
                eval_gt = gt_dup

            m = prf1(pred_dup, eval_gt)
            tf1 = phase_tolerant_f1(pred_dup, eval_gt)
            mae = effective_fps_mae(pred_dup, eval_gt, 60.0)

            for pc, gc in zip(pred_cut, gt_cut):
                if gc == 1:
                    cut_total += 1
                    if pc == 1:
                        cut_hits += 1

            per_clip[algo][cid] = {
                "category": entry["category"],
                "f1": round(m["f1"], 4),
                "tol_f1": round(tf1, 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "fpr": round(m["fpr"], 4),
                "fps_mae": round(mae, 2),
                "pred_dups": sum(pred_dup),
                "gt_dups": sum(gt_dup),
                "pred_statics": sum(pred_stat),
                "fps": round(res["fps"], 1),
            }

            if entry["category"] == "hard_neg_60":
                neg60_fprs.append(m["fpr"])
                by_cat["hard_neg_60_FPR"].append(m["fpr"])
            elif entry["category"] == "hard_neg_static_cam":
                neg_stat_fprs.append(m["fpr"])
                neg_stat_freezes.append(sum(pred_stat) / max(1, len(pred_stat)))
                by_cat["hard_neg_static_FPR"].append(m["fpr"])
            else:
                pos_f1s.append(m["f1"])
                pos_tf1s.append(tf1)
                pos_recs.append(m["recall"])
                pos_precs.append(m["precision"])
                pos_maes.append(mae)
                by_cat[entry["category"]].append(m["f1"])

        summary[algo] = {
            "pos_exact_f1": round(float(np.mean(pos_f1s)), 4),
            "pos_tol_f1": round(float(np.mean(pos_tf1s)), 4),
            "pos_precision": round(float(np.mean(pos_precs)), 4),
            "pos_recall": round(float(np.mean(pos_recs)), 4),
            "pos_fps_mae": round(float(np.mean(pos_maes)), 2),
            "neg60_fpr": round(float(np.mean(neg60_fprs)), 4),
            "neg_static_cam_fpr": round(float(np.mean(neg_stat_fprs)), 4),
            "neg_static_freeze_rate": round(float(np.mean(neg_stat_freezes)), 4),
            "cut_recall": round(cut_hits / max(1, cut_total), 4),
            "mean_fps": round(float(np.mean(fps_list)), 1),
            "by_cat": {k: round(float(np.mean(v)), 4) for k, v in by_cat.items()},
        }

    print("\n[B1] Running End-to-End Oracle60 RIFE verification...", flush=True)
    e2e_rows = run_e2e_oracle_eval(b1_entries, preds)
    return {"summary": summary, "per_clip": per_clip, "e2e_oracle": e2e_rows}


# ---------------------------------------------------------------------------
# Benchmark 2 Execution
# ---------------------------------------------------------------------------

def run_benchmark_2(b2_entries: list[dict]) -> dict:
    print("\n================ RUNNING BENCHMARK 2 ================", flush=True)
    clip_results = {}
    for entry in b2_entries:
        cid = entry["id"]
        print(f"  Evaluating B2 clip: {cid} ({entry['method']}, crf={entry['crf']})...", flush=True)
        clip_results[cid] = analyze_b2_signals(Path(entry["path"]))

    # Task A: Shot-level pseudo-60fps detection & parity lock
    task_a_by_method: dict[str, dict] = defaultdict(lambda: {"total": 0, "correct": 0, "parity_ok": 0, "scores": []})
    neg_total, neg_fp = 0, 0
    neg_scores = []

    # Task B: Frame-level bad-frame localization across all synthetic clips (including hard negatives!)
    sig_keys = ["s1_sharp", "s2_part", "s3_ghost", "s4_linear_dip", "s_fused"]
    all_scores: dict[str, list[float]] = {k: [] for k in sig_keys}
    all_gt_fake: list[int] = []
    all_gt_bad_mot: list[int] = []
    all_gt_p_drop: list[int] = []

    by_method_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: {k: [] for k in sig_keys})
    by_method_gt_mot: dict[str, list[int]] = defaultdict(list)
    by_method_gt_pdrop: dict[str, list[int]] = defaultdict(list)

    by_crf_scores: dict[int, dict[str, list[float]]] = defaultdict(lambda: {k: [] for k in sig_keys})
    by_crf_gt_mot: dict[int, list[int]] = defaultdict(list)
    by_crf_gt_pdrop: dict[int, list[int]] = defaultdict(list)

    real_diag = None
    fps_list = []

    for entry in b2_entries:
        cid = entry["id"]
        res = clip_results[cid]
        fps_list.append(res["fps"])

        if entry["gt"] is None:
            # Real-world RIFE 补烂.mp4 diagnostic
            sf = res["s_fused"]
            top_idx = sorted(range(2, len(sf) - 2), key=lambda t: sf[t], reverse=True)[:12]
            real_diag = {
                "id": cid,
                "n_frames": res["n_frames"],
                "pred_is_fake_video": res["pred_is_fake_video"],
                "pred_fake_parity": res["pred_fake_parity"],
                "fake_score": res["fake_score"],
                "channel_stats": res["channel_stats"],
                "fps": round(res["fps"], 1),
                "top_bad_frames": [
                    {
                        "frame": t,
                        "time_s": round(t / 60.0, 2),
                        "fused": round(sf[t], 3),
                        "s1_sharp": round(res["s1_sharp"][t], 3),
                        "s2_part": round(res["s2_part"][t], 3),
                        "s3_ghost": round(res["s3_ghost"][t], 3),
                        "s4_linear_dip": round(res["s4_linear_dip"][t], 3),
                    }
                    for t in top_idx
                ],
            }
            continue

        method = entry["method"]
        crf = entry["crf"]
        if not entry["is_fake_video"]:
            neg_total += 1
            if res["pred_is_fake_video"]:
                neg_fp += 1
            neg_scores.append(res["fake_score"])
        else:
            key = f"{method}_crf{crf}"
            rec = task_a_by_method[key]
            rec["total"] += 1
            if res["pred_is_fake_video"]:
                rec["correct"] += 1
            if res["pred_fake_parity"] == 1:
                rec["parity_ok"] += 1
            rec["scores"].append(res["fake_score"])

        # Frame-level vectors (interior frames 2..n-3)
        gt = entry["gt"]
        n = min(res["n_frames"], gt["n_frames"])
        sl = slice(2, n - 2)
        for k in sig_keys:
            vals = res[k][sl]
            all_scores[k].extend(vals)
            by_crf_scores[crf][k].extend(vals)
            if entry["is_fake_video"]:
                by_method_scores[method][k].extend(vals)

        all_gt_fake.extend(gt["gt_is_fake"][sl])
        all_gt_bad_mot.extend(gt["gt_bad_motion"][sl])
        all_gt_p_drop.extend(gt["gt_particle_drop"][sl])

        by_crf_gt_mot[crf].extend(gt["gt_bad_motion"][sl])
        by_crf_gt_pdrop[crf].extend(gt["gt_particle_drop"][sl])
        if entry["is_fake_video"]:
            by_method_gt_mot[method].extend(gt["gt_bad_motion"][sl])
            by_method_gt_pdrop[method].extend(gt["gt_particle_drop"][sl])

    def _eval_signal_set(scores_map: dict[str, list[float]], gt_labels: list[int]) -> dict:
        out = {}
        for k, sc in scores_map.items():
            ap = average_precision(sc, gt_labels)
            auc = roc_auc(sc, gt_labels)
            bf1, thr = best_f1_at_threshold(sc, gt_labels)
            r05 = recall_at_fpr(sc, gt_labels, 0.05)
            out[k] = {
                "pr_auc": None if math.isnan(ap) else round(ap, 4),
                "roc_auc": None if math.isnan(auc) else round(auc, 4),
                "best_f1": None if math.isnan(bf1) else round(bf1, 4),
                "rec_at_fpr5": None if math.isnan(r05) else round(r05, 4),
            }
        return out

    task_a_summary = {
        "hard_neg_total": neg_total,
        "hard_neg_fp": neg_fp,
        "hard_neg_fpr": round(neg_fp / max(1, neg_total), 4),
        "hard_neg_max_score": round(max(neg_scores), 3) if neg_scores else 0.0,
        "by_method": {
            k: {
                "total": v["total"],
                "det_acc": round(v["correct"] / max(1, v["total"]), 4),
                "parity_acc": round(v["parity_ok"] / max(1, v["total"]), 4),
                "med_score": round(statistics.median(v["scores"]), 3),
            }
            for k, v in sorted(task_a_by_method.items())
        },
        "per_clip": {
            e["id"]: {
                "method": e["method"],
                "source": e["source"],
                "crf": e["crf"],
                "is_fake": e["is_fake_video"],
                "pred_fake": clip_results[e["id"]]["pred_is_fake_video"],
                "pred_parity": clip_results[e["id"]]["pred_fake_parity"],
                "fake_score": clip_results[e["id"]]["fake_score"],
                "channels": clip_results[e["id"]]["channel_stats"],
            }
            for e in b2_entries if e["gt"] is not None
        },
    }

    task_b_summary = {
        "counts": {
            "total_frames": len(all_gt_fake),
            "gt_is_fake": sum(all_gt_fake),
            "gt_bad_motion": sum(all_gt_bad_mot),
            "gt_particle_drop": sum(all_gt_p_drop),
        },
        "overall_bad_motion": _eval_signal_set(all_scores, all_gt_bad_mot),
        "overall_particle_drop": _eval_signal_set(all_scores, all_gt_p_drop),
        "overall_any_fake_frame": _eval_signal_set(all_scores, all_gt_fake),
        "by_method_bad_motion": {
            m: _eval_signal_set(by_method_scores[m], by_method_gt_mot[m])
            for m in sorted(by_method_scores)
        },
        "by_method_particle_drop": {
            m: _eval_signal_set(by_method_scores[m], by_method_gt_pdrop[m])
            for m in sorted(by_method_scores)
        },
        "by_crf_bad_motion": {
            str(c): _eval_signal_set(by_crf_scores[c], by_crf_gt_mot[c])
            for c in sorted(by_crf_scores)
        },
        "by_crf_particle_drop": {
            str(c): _eval_signal_set(by_crf_scores[c], by_crf_gt_pdrop[c])
            for c in sorted(by_crf_scores)
        },
        "mean_fps": round(float(np.mean(fps_list)), 1),
    }
    return {"task_a": task_a_summary, "task_b": task_b_summary, "real_bad_rife": real_diag}


# ---------------------------------------------------------------------------
# Markdown Report Writer
# ---------------------------------------------------------------------------

def write_markdown_report(b1: dict, b2: dict, out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# TensorRIFE Optical-Flow Cadence & VFI Forensics Benchmark Report\n")

    # ---- Benchmark 1 ----
    lines.append("## 1. Benchmark 1：全屏 60fps 镜头微摇 / 平移 / 缩放 + 30fps/24fps 底片\n")
    lines.append("### 1.1 总览成绩表（1080p 统一压制基准）\n")
    lines.append("| 算法 | 正样本 Exact F1 | Phase-Tol F1 | Precision | Recall | 有效帧率 MAE | 真60fps误杀率 (FPR) | 纯静态+相机误杀率 | 纯静态误冻率 | 转场召回 | 速度 (FPS) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for algo, s in b1["summary"].items():
        lines.append(
            f"| `{algo}` | **{s['pos_exact_f1']:.3f}** | {s['pos_tol_f1']:.3f} | "
            f"{s['pos_precision']:.3f} | {s['pos_recall']:.3f} | {s['pos_fps_mae']:.2f} | "
            f"{s['neg60_fpr']*100:.1f}% | {s['neg_static_cam_fpr']*100:.1f}% | "
            f"{s['neg_static_freeze_rate']*100:.1f}% | {s['cut_recall']*100:.0f}% | {s['mean_fps']:.1f} |"
        )

    lines.append("\n### 1.2 按场景分桶 Exact F1 / 负样本 FPR\n")
    cats = ["pan", "shake", "zoom", "low_scr", "shake_hud", "24in60", "crf28", "anime2d", "flip_cut",
            "hard_neg_60_FPR", "hard_neg_static_FPR"]
    lines.append("| 算法 | " + " | ".join(cats) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(cats)) + " |")
    for algo, s in b1["summary"].items():
        vals = []
        for c in cats:
            v = s["by_cat"].get(c)
            if v is None:
                vals.append("—")
            elif c.endswith("FPR"):
                vals.append(f"{v*100:.1f}%")
            else:
                vals.append(f"{v:.3f}")
        lines.append(f"| `{algo}` | " + " | ".join(vals) + " |")

    lines.append("\n### 1.3 实战翻车样本：`镜头缩放-底片30.mp4`（300 帧 / 299 间隙）\n")
    lines.append("| 算法 | 检出重复帧 | 重复率 | 估算有效帧率 | 偶/奇重复分布 | 残差奇偶比 | 估计相机位移 (px) | 速度 (FPS) |")
    lines.append("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for algo in b1["summary"]:
        r = b1["per_clip"][algo]["real_zoom30"]
        lines.append(
            f"| `{algo}` | {r['dup_count']}/{r['total_gaps']} | {r['dup_rate']*100:.1f}% | "
            f"**{r['eff_fps']:.1f} fps** | {r['even_dups']} / {r['odd_dups']} | "
            f"{r['score_oe_ratio']:.2f}× | {r['cam_mag_med']:.2f} | {r['fps']:.1f} |"
        )

    if b1["e2e_oracle"]:
        lines.append("\n### 1.4 端到端 RIFE 4.22 补帧画质收益（对照真 60fps `V_oracle60`）\n")
        lines.append("| 场景 | 直出未去重 PSNR / SSIM | `B0` PSNR (Δ) | `B1b_affine` PSNR (Δ) | `B2_sparse` PSNR (Δ) | `B3_drba_flow` PSNR (Δ) | `Oracle_GT` PSNR (Δ) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in b1["e2e_oracle"]:
            base = row["input_no_dedupe"]
            def fmt(tag):
                v = row.get(tag, {})
                if "psnr" not in v:
                    return "ERR"
                return f"{v['psnr']:.2f} ({v['d_psnr']:+.2f})"
            lines.append(
                f"| `{row['id']}` ({row['cam_model']}) | {base['psnr']:.2f} / {base['ssim']:.4f} | "
                f"{fmt('B0_default')} | {fmt('B1b_affine_gmc')} | {fmt('B2_sparse_voting')} | "
                f"{fmt('B3_drba_flow')} | {fmt('Oracle_GT')} |"
            )

    # ---- Benchmark 2 ----
    lines.append("\n---\n")
    lines.append("## 2. Benchmark 2：伪 60fps（30→60 光流/烂 RIFE）鉴伪与坏帧抓捕\n")
    ta = b2["task_a"]
    lines.append(f"### 2.1 任务 A：镜头级伪 60fps 鉴伪 + 奇偶相位锁定（原生 60fps 负样本误报：{ta['hard_neg_fp']}/{ta['hard_neg_total']} = **{ta['hard_neg_fpr']*100:.1f}%**，最高分 {ta['hard_neg_max_score']:.2f}）\n")
    lines.append("| 补帧方式 & 码率 | 样本数 | 伪 60fps 检出率 | 奇偶相位命中率 | 中位鉴伪分 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for mkey, v in ta["by_method"].items():
        lines.append(f"| `{mkey}` | {v['total']} | **{v['det_acc']*100:.0f}%** | {v['parity_acc']*100:.0f}% | {v['med_score']:.2f} |")

    tb = b2["task_b"]
    cnt = tb["counts"]
    lines.append(f"\n### 2.2 任务 B：帧级坏帧定位（共 {cnt['total_frames']} 帧：其中运动估错真值 {cnt['gt_bad_motion']} 帧，小粒子丢失真值 {cnt['gt_particle_drop']} 帧；平均分析速度 {tb['mean_fps']:.1f} fps）\n")
    lines.append("| 信号 | 运动估错 PR-AUC | 运动估错 ROC-AUC | 运动估错 Rec@FPR5% | 粒子丢失 PR-AUC | 粒子丢失 ROC-AUC | 粒子丢失 Rec@FPR5% |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k in ("s1_sharp", "s2_part", "s3_ghost", "s4_linear_dip", "s_fused"):
        bm = tb["overall_bad_motion"][k]
        bp = tb["overall_particle_drop"][k]
        def fv(d, f):
            return "—" if d[f] is None else f"{d[f]:.3f}"
        lines.append(
            f"| `{k}` | **{fv(bm, 'pr_auc')}** | {fv(bm, 'roc_auc')} | {fv(bm, 'rec_at_fpr5')} | "
            f"**{fv(bp, 'pr_auc')}** | {fv(bp, 'roc_auc')} | {fv(bp, 'rec_at_fpr5')} |"
        )

    lines.append("\n### 2.3 任务 B 按补帧器分桶（`s_fused` / 最强单通道 PR-AUC）\n")
    lines.append("| 补帧器 | 运动估错 `s_fused` PR-AUC | 运动估错 `s1_sharp` | 运动估错 `s3_ghost` | 粒子丢失 `s_fused` PR-AUC | 粒子丢失 `s2_part` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m in sorted(tb["by_method_bad_motion"]):
        bm = tb["by_method_bad_motion"][m]
        bp = tb["by_method_particle_drop"][m]
        def fv(d, k):
            v = d[k]["pr_auc"]
            return "—" if v is None else f"{v:.3f}"
        lines.append(
            f"| `{m}` | **{fv(bm, 's_fused')}** | {fv(bm, 's1_sharp')} | {fv(bm, 's3_ghost')} | "
            f"**{fv(bp, 's_fused')}** | {fv(bp, 's2_part')} |"
        )

    lines.append("\n### 2.4 任务 B 抗二压稳健性（CRF 22 vs CRF 28，`s_fused`）\n")
    lines.append("| 压制等级 | 运动估错 PR-AUC / ROC-AUC | 粒子丢失 PR-AUC / ROC-AUC |")
    lines.append("| --- | ---: | ---: |")
    for c in sorted(tb["by_crf_bad_motion"]):
        bm = tb["by_crf_bad_motion"][c]["s_fused"]
        bp = tb["by_crf_particle_drop"][c]["s_fused"]
        lines.append(
            f"| CRF {c} | {bm['pr_auc']} / {bm['roc_auc']} | {bp['pr_auc']} / {bp['roc_auc']} |"
        )

    if b2["real_bad_rife"]:
        rd = b2["real_bad_rife"]
        lines.append("\n### 2.5 实战翻车样本：`RIFE 补烂.mp4`（240 帧）\n")
        lines.append(f"- 鉴伪判定：**{'伪 60fps（检出）' if rd['pred_is_fake_video'] else '未检出'}** · 鉴伪分 = `{rd['fake_score']}` · 锁定假帧相位 = `{'奇数帧 (1,3,5...)' if rd['pred_fake_parity']==1 else ('偶数帧 (0,2,4...)' if rd['pred_fake_parity']==0 else '无')}`\n")
        lines.append("| 通道 | 奇偶中位差 (`odd - even`) | 效应量 `d` | 逐对相位一致性 |")
        lines.append("| --- | ---: | ---: | ---: |")
        for cname, cs in rd["channel_stats"].items():
            lines.append(f"| `{cname}` | {cs['med_diff']:+.4f} | {cs['effect_d']:+.2f} | {cs['cons']*100:.1f}% |")
        lines.append("\nTop 10 最可疑坏帧：\n")
        lines.append("| 帧号 | 时刻 (s) | 融合分 | `S1_sharp` | `S2_part` | `S3_ghost` | `S4_linear_dip` |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in rd["top_bad_frames"][:10]:
            lines.append(
                f"| {r['frame']} | {r['time_s']:.2f} | **{r['fused']:.3f}** | "
                f"{r['s1_sharp']:+.3f} | {r['s2_part']:+.3f} | {r['s3_ghost']:+.3f} | {r['s4_linear_dip']:+.3f} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    t_all = time.perf_counter()
    force = "--force" in sys.argv
    manifest = build_all_datasets(force=force)
    b1_res = run_benchmark_1(manifest["b1"])
    b2_res = run_benchmark_2(manifest["b2"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "metrics.json"
    report_path = RESULTS_DIR / "report.md"
    metrics_path.write_text(
        json.dumps({"b1": b1_res, "b2": b2_res}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown_report(b1_res, b2_res, report_path)
    print(f"\n[DONE] Total elapsed: {time.perf_counter() - t_all:.1f}s")
    print(f"  Metrics: {metrics_path}")
    print(f"  Report:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
