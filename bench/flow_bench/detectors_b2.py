"""Benchmark 2 detectors: No-reference pseudo-60fps (30->60 VFI) forensics & bad-frame catchers.

Four orthogonal per-frame no-reference signals:
- S1_sharpness:  Motion-masked high-frequency sharpness dip (Laplacian/Sobel odd-even collapse)
- S2_particle:   Small-scale Top-Hat + Black-Hat blob energy dip (catches vanished/halved particles)
- S3_ghost:      Linear frame-blend / ghosting excess in high-change regions
- S4_flow_accel: 3-frame optical-flow second-order acceleration spike + FB consistency excess
- S_fused:       Combined score for shot-level fake-60fps detection (Task A) & bad-frame catching (Task B)
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import cv2
import numpy as np


def _decode_gray_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {path}")
    grays: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    return grays


def analyze_b2_signals(path: Path, grays: list[np.ndarray] | None = None) -> dict:
    """Compute per-frame no-reference VFI artifact signals S1..S4 + shot-level fake-60 decision."""
    if grays is None:
        grays = _decode_gray_frames(path)
    t0 = time.perf_counter()
    n = len(grays)
    h, w = grays[0].shape

    # Precompute 1/2-res grays for fast DIS optical flow (S4) and 5x5 morph kernel for S2
    hw, hh = w // 2, h // 2
    grays_half = [cv2.resize(g, (hw, hh), interpolation=cv2.INTER_AREA) for g in grays]
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    # Precompute per-frame HF (Laplacian) and small-particle (Top-Hat) maps
    # Computing on full 1080p preserves tiny 1-3px particles & fine grain!
    lap_maps: list[np.ndarray] = []
    th_maps: list[np.ndarray] = []
    for g in grays:
        lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
        lap_maps.append(lap)
        wth = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k5)
        bth = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k5)
        th_maps.append(np.maximum(wth, bth).astype(np.float32))

    # Precompute pairwise DIS optical flow (t -> t+1) & (t+1 -> t) at 1/2 res for S4
    flows_fwd: list[np.ndarray] = []
    fb_err_gap: list[np.ndarray] = []
    gx, gy = np.meshgrid(np.arange(hw, dtype=np.float32), np.arange(hh, dtype=np.float32))
    for t in range(n - 1):
        f_fwd = dis.calc(grays_half[t], grays_half[t + 1], None)
        f_bwd = dis.calc(grays_half[t + 1], grays_half[t], None)
        # Forward-backward consistency at frame t
        bwd_at_fwd = cv2.remap(
            f_bwd,
            np.clip(gx + f_fwd[..., 0], 0, hw - 1),
            np.clip(gy + f_fwd[..., 1], 0, hh - 1),
            cv2.INTER_LINEAR,
        )
        fb = np.linalg.norm(f_fwd + bwd_at_fwd, axis=2)
        flows_fwd.append(f_fwd)
        fb_err_gap.append(fb)

    # Per-frame signals (indices 0 and n-1 have no two-sided neighbors -> 0.0)
    s1_sharp = [0.0] * n      # HF collapse inside moving region
    s2_part = [0.0] * n       # Small-particle Top-Hat energy dip
    s3_ghost_raw = [0.0] * n  # Raw linear-blend score on high-change pixels
    s3_ghost = [0.0] * n      # Excess ghosting vs neighbors
    s4_accel = [0.0] * n      # 3-frame flow acceleration + FB consistency spike
    mot_frac = [0.0] * n

    for t in range(1, n - 1):
        gp = grays[t - 1].astype(np.float32)
        gc = grays[t].astype(np.float32)
        gn = grays[t + 1].astype(np.float32)

        two_diff = np.abs(gn - gp)
        mot = two_diff >= 8.0
        mot_n = int(mot.sum())
        mot_frac[t] = mot_n / float(h * w)

        if mot_n >= 256:
            # S1: High-frequency Laplacian dip inside motion mask
            lp = float(lap_maps[t - 1][mot].mean())
            lc = float(lap_maps[t][mot].mean())
            ln = float(lap_maps[t + 1][mot].mean())
            l_ref = 0.5 * (lp + ln)
            # Positive => frame t is noticeably blurrier than both neighbors
            s1_sharp[t] = (l_ref - lc) / max(l_ref, 1.0)

            # S2: Small-particle Top-Hat energy dip inside moving bright/dark particle pixels
            # Union of particle masks in t-1 and t+1 so vanished particles in t are included!
            tp_map = th_maps[t - 1]
            tc_map = th_maps[t]
            tn_map = th_maps[t + 1]
            p_union = mot & ((tp_map >= 10.0) | (tn_map >= 10.0) | (tc_map >= 10.0))
            if int(p_union.sum()) >= 64:
                ep = float(tp_map[p_union].mean())
                ec = float(tc_map[p_union].mean())
                en = float(tn_map[p_union].mean())
                e_min = min(ep, en)
                e_ref = 0.5 * (ep + en)
                s2_part[t] = (e_min - ec) / max(e_ref, 1.0)
            else:
                # Fallback: whole-motion Top-Hat dip
                ep = float(tp_map[mot].mean())
                ec = float(tc_map[mot].mean())
                en = float(tn_map[mot].mean())
                e_ref = 0.5 * (ep + en)
                s2_part[t] = (0.5 * (ep + en) - ec) / max(e_ref, 1.0)

            # S3: Linear frame-blending / semi-transparent ghosting score
            big = two_diff >= 18.0
            if int(big.sum()) >= 128:
                mid_err = np.abs(gc[big] - 0.5 * (gp[big] + gn[big]))
                span = two_diff[big]
                # 1.0 when gc == 0.5*(gp+gn) exactly; ~0 when gc equals gp or gn
                blend_sim = np.clip(1.0 - 2.0 * mid_err / np.maximum(span, 1.0), 0.0, 1.0)
                s3_ghost_raw[t] = float(blend_sim.mean())

        # S4: 3-frame optical-flow acceleration & FB-error asymmetry at frame t
        # Compare flow(t-1 -> t) warped to t vs flow(t -> t+1)
        f_prev = flows_fwd[t - 1]  # defined at t-1 pointing to t
        f_next = flows_fwd[t]      # defined at t pointing to t+1
        # Pull f_prev into frame t coordinates approximately via backward lookup (-f_next or direct)
        f_prev_at_t = cv2.remap(
            f_prev,
            np.clip(gx - f_prev[..., 0], 0, hw - 1),
            np.clip(gy - f_prev[..., 1], 0, hh - 1),
            cv2.INTER_LINEAR,
        )
        spd = 0.5 * (np.linalg.norm(f_prev_at_t, axis=2) + np.linalg.norm(f_next, axis=2))
        fast_m = spd >= 1.0  # >= 2.0 px/frame at 1080p
        if int(fast_m.sum()) >= 64:
            accel = np.linalg.norm(f_next - f_prev_at_t, axis=2)
            # Combine normalized acceleration (p90 captures localized bad-warp/tearing!)
            # + FB consistency error on the outgoing/incoming gaps
            fb_local = 0.5 * (fb_err_gap[t - 1] + fb_err_gap[t])
            acc_p90 = float(np.percentile((accel / (spd + 1.0))[fast_m], 90))
            fb_p90 = float(np.percentile((fb_local / (spd + 1.0))[fast_m], 90))
            s4_accel[t] = 0.6 * acc_p90 + 0.4 * fb_p90

    # Convert S3 raw blend score and S4 accel into neighbor-contrast signals:
    # - S3_ghost: fake interpolated frames sit suspiciously close to 0.5*(F_{t-1}+F_{t+1}) -> positive excess
    # - S4_linear_dip: 30->60 VFI enforces piecewise-linear motion between even knots, so FAKE odd frames
    #   have artificially LOW 2nd-order flow acceleration while REAL even knots have acceleration kinks!
    #   Hence neighbor_avg(accel) - accel[t] is systematically POSITIVE on fake frames.
    s4_linear_dip = [0.0] * n
    for t in range(2, n - 2):
        s3_ghost[t] = s3_ghost_raw[t] - 0.5 * (s3_ghost_raw[t - 1] + s3_ghost_raw[t + 1])
        s4_linear_dip[t] = 0.5 * (s4_accel[t - 1] + s4_accel[t + 1]) - s4_accel[t]

    # Fused per-frame bad-frame score (all 4 channels aligned: positive => likely bad/interpolated frame)
    s_fused = [
        float(
            2.4 * max(0.0, s1_sharp[t])
            + 2.8 * max(0.0, s2_part[t])
            + 2.6 * max(0.0, s3_ghost[t])
            + 0.7 * max(0.0, s4_linear_dip[t])
        )
        for t in range(n)
    ]

    # ----------------------------------------------------------------
    # Task A: Shot-level pseudo-60fps (30->60 VFI) detection + parity lock
    # Compare even frames (2,4,6,...) vs odd frames (1,3,5,...) across S1, S2, S3, S4_linear_dip.
    # On genuine 60fps videos, E[even] ~= E[odd] across all signals!
    # On 30->60 VFI videos, the fake parity systematically exceeds the real parity.
    # ----------------------------------------------------------------
    valid_even = [t for t in range(2, n - 2, 2) if mot_frac[t] >= 0.002]
    valid_odd = [t for t in range(3, n - 2, 2) if mot_frac[t] >= 0.002]

    def _parity_stat(arr: list[float]) -> tuple[float, float, float]:
        """Return (odd_minus_even_med, cohen_d_like, pair_consistency_for_winning_parity)."""
        if len(valid_even) < 5 or len(valid_odd) < 5:
            return 0.0, 0.0, 0.5
        ev = np.array([arr[t] for t in valid_even], dtype=np.float64)
        od = np.array([arr[t] for t in valid_odd], dtype=np.float64)
        diff = float(np.median(od) - np.median(ev))
        std = float(np.sqrt(0.5 * (np.var(ev) + np.var(od)))) + 1e-6
        d = diff / std
        m = min(len(ev), len(od))
        if diff >= 0:
            cons = float((od[:m] > ev[:m]).mean())
        else:
            cons = float((ev[:m] > od[:m]).mean())
        return diff, d, cons

    st_s1 = _parity_stat(s1_sharp)
    st_s2 = _parity_stat(s2_part)
    st_s3 = _parity_stat(s3_ghost)
    st_s4 = _parity_stat(s4_linear_dip)

    # Signed asymmetry vote across S1, S2, S3, S4 (positive => odd frames are fake; negative => even fake)
    # Require both effect size and practical magnitude so tiny random fluctuations on native 60fps stay near 0
    vote_s1 = np.sign(st_s1[0]) * min(3.0, abs(st_s1[1])) if abs(st_s1[0]) > 0.012 else 0.0
    vote_s2 = np.sign(st_s2[0]) * min(3.0, abs(st_s2[1])) if abs(st_s2[0]) > 0.015 else 0.0
    vote_s3 = np.sign(st_s3[0]) * min(3.0, abs(st_s3[1])) if abs(st_s3[0]) > 0.015 else 0.0
    vote_s4 = np.sign(st_s4[0]) * min(3.0, abs(st_s4[1])) if abs(st_s4[0]) > 0.020 else 0.0
    total_vote = float(1.1 * vote_s1 + 1.2 * vote_s2 + 1.3 * vote_s3 + 1.0 * vote_s4)

    # Max single-channel consistency & combined score
    fake_score = abs(total_vote)
    pred_is_fake_video = fake_score >= 1.60
    pred_fake_parity = (1 if total_vote >= 0 else 0) if pred_is_fake_video else -1

    elapsed = time.perf_counter() - t0
    return {
        "n_frames": n,
        "s1_sharp": s1_sharp,
        "s2_part": s2_part,
        "s3_ghost": s3_ghost,
        "s3_ghost_raw": s3_ghost_raw,
        "s4_accel": s4_accel,
        "s4_linear_dip": s4_linear_dip,
        "s_fused": s_fused,
        "pred_is_fake_video": bool(pred_is_fake_video),
        "pred_fake_parity": int(pred_fake_parity),
        "fake_score": round(fake_score, 3),
        "channel_stats": {
            "S1_sharp":      {"med_diff": round(st_s1[0], 4), "effect_d": round(st_s1[1], 2), "cons": round(st_s1[2], 3)},
            "S2_part":       {"med_diff": round(st_s2[0], 4), "effect_d": round(st_s2[1], 2), "cons": round(st_s2[2], 3)},
            "S3_ghost":      {"med_diff": round(st_s3[0], 4), "effect_d": round(st_s3[1], 2), "cons": round(st_s3[2], 3)},
            "S4_linear_dip": {"med_diff": round(st_s4[0], 4), "effect_d": round(st_s4[1], 2), "cons": round(st_s4[2], 3)},
        },
        "fps": n / max(elapsed, 1e-6),
        "elapsed_s": elapsed,
    }
