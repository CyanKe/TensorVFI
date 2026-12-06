"""Benchmark 1 detectors: B0 (existing pixel), B1a/B1b (GMC), B2 (Geekerwan sparse flow), B3 (TRT drba_flow).

All detectors return a unified dict:
    {
        'pred_dup': list[int],     # len = n_frames - 1 (1 = duplicate/redundant gap)
        'pred_cut': list[int],     # len = n_frames - 1 (1 = scene cut)
        'pred_static': list[int],  # len = n_frames - 1 (1 = true static)
        'score': list[float],      # primary residual motion signal per gap (for diagnostics)
        'cam_mag': list[float],    # estimated global camera displacement per gap (px @ 1080p)
        'fps': float,              # analysis throughput (frames/sec)
        'elapsed_s': float,
        'extra': dict,
    }
"""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

os.environ.setdefault("CUPY_CACHE_DIR", str(PROJECT / "cache" / "cupy"))

from tensorrife.adapters import analyze_engine
from tensorrife.domain.gap import make_gaps, shots_from, local_cadence_holds
from tensorrife.schedule_build import build as build_schedule

PY = str(PROJECT / ".venv" / "Scripts" / "python.exe")
DRBA_ENGINE = PROJECT / "cache" / "zero_copy" / "drba_flow.engine"


def _iter_video_frames_bgr(path: Path) -> list[np.ndarray]:
    """Decode all frames of an MP4 via OpenCV VideoCapture."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def _classify_from_residual(
    raw_diffs: list[float],
    res_scores: list[float],
    cam_mags: list[float],
    *,
    scene_thr: float = 20.0,
    noise_floor: float = 0.20,
    cadence_ratio: float = 1.65,
    rel_ratio: float = 0.35,
    allow_static_under_cam: bool = False,
) -> tuple[list[int], list[int], list[int]]:
    """Convert per-gap camera-compensated residual motion scores into (dup, cut, static).

    Key anti-false-positive logic for pure-static-scene + 60fps-camera-pan/zoom:
    * When global camera motion is active (cam_mag >= 0.35 px), a gap is NEVER marked
      as STATIC, and a low residual alone does NOT mark dup unless the local shot exhibits
      genuine residual motion cadence (neighboring peaks clearly above noise_floor)!
    * When global camera motion is near zero (cam_mag < 0.35 px), normal relative/floor
      dup + static detection applies seamlessly.
    """
    n = len(res_scores)
    cuts = [1 if d >= scene_thr else 0 for d in raw_diffs]
    gaps = make_gaps(res_scores, scene_thr=1e9)  # pass cuts explicitly via spans
    for i, c in enumerate(cuts):
        gaps[i].cut = bool(c)
    spans = shots_from(gaps)

    # 1) Cadence valleys on compensated residual (30->60, 20->60, 24->60 3:2)
    #    Use no PeakTile guard here because residual itself is already outlier-trimmed!
    cad_holds = local_cadence_holds(
        spans, gaps, ratio=cadence_ratio, half_window=12, local_peak_thr=0.0,
    )

    # Filter out cadence hits on pure noise (e.g., static scene + 60fps pan where all
    # residuals are ~0.05 resampling noise with tiny random 1.7x ripples!)
    dups = [0] * n
    statics = [0] * n

    for start, end in spans:
        shot_r = res_scores[start:end]
        if not shot_r:
            continue
        shot_p90 = sorted(shot_r)[int(len(shot_r) * 0.9)]
        cam_med = statistics.median(cam_mags[start:end]) if end > start else 0.0
        has_cam = cam_med >= 0.35

        for offset in range(end - start):
            i = start + offset
            r = res_scores[i]
            # Local window p90 of residual
            lo = max(0, offset - 12)
            hi = min(end - start, offset + 13)
            win = sorted(shot_r[lo:hi])
            loc_p90 = win[int(len(win) * 0.9)]

            # Require genuine underlying motion peaks above camera-resampling noise floor
            # When camera is moving strongly, resampling/affine error scales slightly with cam_mag
            eff_noise = noise_floor * (1.0 + 0.12 * min(cam_mags[i], 8.0))

            if loc_p90 < eff_noise * 1.8:
                # No real content residual peaks in this neighborhood:
                # - If camera is moving -> pure 60fps camera motion on static scene -> NOT dup!
                # - If camera is still  -> genuinely static scene -> dup/static!
                if not has_cam and r <= eff_noise:
                    dups[i] = 1
                continue

            # Genuine underlying content motion exists!
            if i in cad_holds:
                # Verify peak neighbor really exceeds resampling noise
                nbrs = [res_scores[k] for k in (i - 1, i + 1) if start <= k < end]
                if nbrs and max(nbrs) >= eff_noise * 1.6:
                    dups[i] = 1
                    continue

            # Also catch irregular low-fps holds (1-in-3/4/5) when residual drops far below local p90
            if r <= max(eff_noise, rel_ratio * loc_p90):
                # Under camera motion, require a stricter drop vs immediate neighbors or low floor
                if not has_cam or r <= eff_noise * 1.15 or r <= 0.25 * loc_p90:
                    dups[i] = 1

        # Static run check ONLY when camera is still (never freeze a 60fps camera pan!)
        if not has_cam or allow_static_under_cam:
            run_s = start
            while run_s < end:
                if not dups[run_s]:
                    run_s += 1
                    continue
                run_e = run_s
                while run_e < end and dups[run_e] and cam_mags[run_e] < 0.35:
                    run_e += 1
                if run_e - run_s >= 8:
                    for k in range(run_s, run_e):
                        statics[k] = 1
                run_s = max(run_e, run_s + 1)

    return dups, cuts, statics


# ---------------------------------------------------------------------------
# B0: Existing y_tile_stats + AdaptivePolicy (default & local_peak=0)
# ---------------------------------------------------------------------------

def run_b0(path: Path, *, local_peak_thr: float = 5.0) -> dict:
    """Run existing engine/interp.py --analyze-only + AdaptivePolicy."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "diffs.csv"
        cmd = [
            PY, str(PROJECT / "engine" / "interp.py"),
            "--input", str(path),
            "--analyze-only", "--dump-diffs", str(csv_path),
        ]
        res = subprocess.run(cmd, cwd=str(PROJECT), capture_output=True, text=True, errors="replace")
        if res.returncode != 0 or not csv_path.is_file():
            raise RuntimeError(f"B0 analyze failed: {res.stderr[-400:]}")
        ed = analyze_engine.read_analysis(csv_path)
    elapsed = time.perf_counter() - t0
    sch = build_schedule(
        ed.diffs, fps=60.0, out_fps=60.0,
        dup_thr=1.0, scene_thr=20.0, adaptive=True,
        chroma=ed.chroma, box_diffs=ed.box_diffs,
        peak_tiles=ed.peak_tiles, signed_diffs=ed.signed_diffs,
        anchor_peaks=ed.anchor_peaks, local_peak_thr=local_peak_thr,
    )
    n_frames = len(ed.diffs) + 1
    return {
        "pred_dup": [1 if (h and not s) else 0 for h, s in zip(sch.hold_mask, sch.static_mask)],
        "pred_cut": [1 if c else 0 for c in sch.cut_mask],
        "pred_static": [1 if s else 0 for s in sch.static_mask],
        "score": ed.box_diffs or ed.diffs,
        "cam_mag": [0.0] * len(ed.diffs),
        "fps": n_frames / max(elapsed, 1e-6),
        "elapsed_s": elapsed,
        "extra": {"peak_tiles_med": statistics.median(ed.peak_tiles) if ed.peak_tiles else 0.0},
    }


# ---------------------------------------------------------------------------
# B1a: Phase-Correlation (Translation-only GMC) + denoised tile residual
# B1b: 1/4-res Affine/Similarity GMC (grid LK + RANSAC) + warped tile residual
# ---------------------------------------------------------------------------

def _box_tile_trimmed_residual(a: np.ndarray, b: np.ndarray, trim_pct: float = 95.0) -> float:
    """8x8 denoised block abs diff with top-5% tile outlier trimming (resists local 60fps HUD)."""
    h, w = a.shape
    # Crop 6% border to avoid warp boundary padding artifacts
    my, mx = max(8, int(h * 0.06)), max(8, int(w * 0.06))
    diff = a[my:h - my, mx:w - mx].astype(np.int16) - b[my:h - my, mx:w - mx].astype(np.int16)
    ch, cw = (diff.shape[0] // 8) * 8, (diff.shape[1] // 8) * 8
    diff = diff[:ch, :cw]
    # 4x4 box denoise -> mean per 8x8 tile
    b4 = np.abs(diff.reshape(ch // 4, 4, cw // 4, 4).mean(axis=(1, 3)))
    t8 = b4.reshape(ch // 8, 2, cw // 8, 2).mean(axis=(1, 3))
    flat = t8.ravel()
    if trim_pct < 100.0 and len(flat) > 20:
        cut = np.percentile(flat, trim_pct)
        kept = flat[flat <= cut]
        return float(kept.mean()) if len(kept) else float(flat.mean())
    return float(flat.mean())


def run_b1a_phase_gmc(path: Path, frames: list[np.ndarray] | None = None) -> dict:
    """B1a: 1/4-res Phase Correlation (translation-only GMC) + trimmed tile residual."""
    if frames is None:
        frames = _iter_video_frames_bgr(path)
    t0 = time.perf_counter()
    h0, w0 = frames[0].shape[:2]
    sw, sh = 480, 270
    sx, sy = w0 / sw, h0 / sh
    hann = cv2.createHanningWindow((sw, sh), cv2.CV_32F)

    prev = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    prev_f = prev.astype(np.float32)

    raw_diffs: list[float] = []
    res_scores: list[float] = []
    cam_mags: list[float] = []

    for i in range(1, len(frames)):
        cur = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
        cur_f = cur.astype(np.float32)
        raw_diffs.append(float(np.abs(cur_f - prev_f).mean()))

        (dx, dy), resp = cv2.phaseCorrelate(prev_f, cur_f, hann)
        cam_mag_full = float(np.hypot(dx * sx, dy * sy))
        if resp < 0.12 or cam_mag_full > 120.0:
            dx, dy, cam_mag_full = 0.0, 0.0, 0.0
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        warped = cv2.warpAffine(prev, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        res_scores.append(_box_tile_trimmed_residual(warped, cur, trim_pct=95.0))
        cam_mags.append(cam_mag_full)
        prev, prev_f = cur, cur_f

    elapsed = time.perf_counter() - t0
    dups, cuts, statics = _classify_from_residual(
        raw_diffs, res_scores, cam_mags,
        noise_floor=0.35, cadence_ratio=1.65, rel_ratio=0.35,
    )
    return {
        "pred_dup": dups,
        "pred_cut": cuts,
        "pred_static": statics,
        "score": res_scores,
        "cam_mag": cam_mags,
        "fps": len(frames) / max(elapsed, 1e-6),
        "elapsed_s": elapsed,
        "extra": {"cam_mag_med": statistics.median(cam_mags) if cam_mags else 0.0},
    }


def _make_grid_pts(w: int, h: int, cols: int = 24, rows: int = 14) -> np.ndarray:
    xs = np.linspace(w * 0.06, w * 0.94, cols, dtype=np.float32)
    ys = np.linspace(h * 0.06, h * 0.94, rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1).reshape(-1, 1, 2)


def _corner_disp(M: np.ndarray, w: int, h: int, scale_to_full: float) -> float:
    """Mean displacement of 4 image corners under 2x3 affine M (scaled to 1080p pixels)."""
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float32)
    dst = corners @ M.T
    d = np.hypot(dst[:, 0] - corners[:, 0], dst[:, 1] - corners[:, 1])
    return float(d.mean() * scale_to_full)


def run_b1b_affine_gmc(path: Path, frames: list[np.ndarray] | None = None) -> dict:
    """B1b: 1/4-res Fast Similarity/Affine GMC (LK+RANSAC) + warped trimmed pixel residual.

    Handles pan + handheld shake + zoom + rotation cleanly while staying very fast.
    """
    if frames is None:
        frames = _iter_video_frames_bgr(path)
    t0 = time.perf_counter()
    h0, w0 = frames[0].shape[:2]
    sw, sh = 480, 270
    scale_full = w0 / sw
    grid_pts = _make_grid_pts(sw, sh, cols=20, rows=12)
    lk_params = dict(winSize=(15, 15), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03))

    prev = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)

    raw_diffs: list[float] = []
    res_scores: list[float] = []
    cam_mags: list[float] = []

    for i in range(1, len(frames)):
        cur = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
        raw_diffs.append(float(np.abs(cur.astype(np.float32) - prev.astype(np.float32)).mean()))

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, grid_pts, None, **lk_params)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk_params)
        fb = np.linalg.norm((grid_pts - p0r).reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)

        M = None
        if ok.sum() >= 12:
            src_p = grid_pts[ok].reshape(-1, 2)
            dst_p = p1[ok].reshape(-1, 2)
            M, inl = cv2.estimateAffinePartial2D(
                src_p, dst_p, method=cv2.RANSAC,
                ransacReprojThreshold=1.0, maxIters=500, confidence=0.99,
            )
            if M is not None and inl is not None and inl.sum() < 8:
                M = None

        if M is None:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            cam_mag = 0.0
        else:
            cam_mag = _corner_disp(M.astype(np.float32), sw, sh, scale_full)

        warped = cv2.warpAffine(prev, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        res_scores.append(_box_tile_trimmed_residual(warped, cur, trim_pct=95.0))
        cam_mags.append(cam_mag)
        prev = cur

    elapsed = time.perf_counter() - t0
    dups, cuts, statics = _classify_from_residual(
        raw_diffs, res_scores, cam_mags,
        noise_floor=0.35, cadence_ratio=1.65, rel_ratio=0.35,
    )
    return {
        "pred_dup": dups,
        "pred_cut": cuts,
        "pred_static": statics,
        "score": res_scores,
        "cam_mag": cam_mags,
        "fps": len(frames) / max(elapsed, 1e-6),
        "elapsed_s": elapsed,
        "extra": {"cam_mag_med": statistics.median(cam_mags) if cam_mags else 0.0},
    }


# ---------------------------------------------------------------------------
# B2: Geekerwan-Style Sparse Grid Optical Flow + RANSAC Outlier Voting
# ---------------------------------------------------------------------------

def run_b2_sparse_voting(path: Path, frames: list[np.ndarray] | None = None) -> dict:
    """B2: Dense-grid sparse KLT tracking (1/2 res) + texture/FB rejection + RANSAC affine residual voting."""
    if frames is None:
        frames = _iter_video_frames_bgr(path)
    t0 = time.perf_counter()
    h0, w0 = frames[0].shape[:2]
    sw, sh = 960, 540
    scale_full = w0 / sw
    base_grid = _make_grid_pts(sw, sh, cols=32, rows=18)  # 576 grid points (like Geekerwan)
    gx_i = np.clip(base_grid[:, 0, 0].astype(np.int32), 2, sw - 3)
    gy_i = np.clip(base_grid[:, 0, 1].astype(np.int32), 2, sh - 3)
    lk_params = dict(winSize=(19, 19), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))

    prev = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)

    raw_diffs: list[float] = []
    res_scores: list[float] = []
    cam_mags: list[float] = []
    used_counts: list[int] = []
    rej_counts: list[int] = []
    spreads: list[float] = []

    for i in range(1, len(frames)):
        cur = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
        raw_diffs.append(float(np.abs(cur.astype(np.float32) - prev.astype(np.float32)).mean()))

        # Texture rejection (like red crosses on flat asphalt in Geekerwan's screenshots)
        gx = cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.blur(np.hypot(gx, gy), (9, 9))
        tex_ok = gmag[gy_i, gx_i] >= 8.0
        pts = base_grid[tex_ok]
        n_total = len(base_grid)

        if len(pts) < 16:
            pts = base_grid
            tex_ok = np.ones(n_total, dtype=bool)

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **lk_params)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk_params)
        fb = np.linalg.norm((pts - p0r).reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        n_used = int(ok.sum())
        used_counts.append(n_used)
        rej_counts.append(n_total - n_used)

        if n_used < 12:
            res_scores.append(0.0)
            cam_mags.append(0.0)
            spreads.append(0.0)
            prev = cur
            continue

        src_p = pts[ok].reshape(-1, 2)
        dst_p = p1[ok].reshape(-1, 2)
        M, inl = cv2.estimateAffinePartial2D(
            src_p, dst_p, method=cv2.RANSAC,
            ransacReprojThreshold=0.8, maxIters=1000, confidence=0.995,
        )
        if M is None:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            cam_mag = 0.0
        else:
            cam_mag = _corner_disp(M.astype(np.float32), sw, sh, scale_full)

        # Predict each tracked point from global camera model -> per-point residual vector
        src_h = np.concatenate([src_p, np.ones((len(src_p), 1), dtype=np.float32)], axis=1)
        pred_p = src_h @ M.T
        res_vec = np.linalg.norm(dst_p - pred_p, axis=1) * scale_full  # in 1080p px!

        # Outlier-trimmed upper-band residual: ignore top 4% points (60fps HUD/sparks/bad matches)
        # while capturing 5%~50% moving subjects (p85 + p75 blend + trimmed mean)
        p50, p75, p85, p92 = np.percentile(res_vec, [50, 75, 85, 92])
        spreads.append(float(p75 - p50))
        # Score combines trimmed energy & upper-band residual so both full-scene and ~10% subject motion register
        score = float(0.45 * p85 + 0.35 * p92 + 0.20 * res_vec[res_vec <= p92].mean())
        res_scores.append(score)
        cam_mags.append(cam_mag)
        prev = cur

    elapsed = time.perf_counter() - t0
    dups, cuts, statics = _classify_from_residual(
        raw_diffs, res_scores, cam_mags,
        noise_floor=0.22, cadence_ratio=1.65, rel_ratio=0.35,
    )
    return {
        "pred_dup": dups,
        "pred_cut": cuts,
        "pred_static": statics,
        "score": res_scores,
        "cam_mag": cam_mags,
        "fps": len(frames) / max(elapsed, 1e-6),
        "elapsed_s": elapsed,
        "extra": {
            "points_used_med": int(statistics.median(used_counts)) if used_counts else 0,
            "points_rej_med": int(statistics.median(rej_counts)) if rej_counts else 0,
            "spread_med": round(statistics.median(spreads), 3) if spreads else 0.0,
            "cam_mag_med": round(statistics.median(cam_mags), 2) if cam_mags else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# B3: Reuse repo's TensorRT drba_flow.engine -> Robust Affine Subtraction -> Residual
# ---------------------------------------------------------------------------

def _fit_affine_flow_irls(xs: np.ndarray, ys: np.ndarray,
                          vx: np.ndarray, vy: np.ndarray,
                          iters: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Fit 6-DOF affine flow field (vx, vy) = A*[x, y, 1] via Huber-IRLS (<0.2ms)."""
    A = np.stack([xs, ys, np.ones_like(xs)], axis=1)  # (K, 3)
    w = np.ones(len(xs), dtype=np.float32)
    px = np.zeros(3, dtype=np.float32)
    py = np.zeros(3, dtype=np.float32)
    for _ in range(iters):
        Aw = A * w[:, None]
        # Solve weighted normal equations (3x3)
        ATA = Aw.T @ A + 1e-6 * np.eye(3, dtype=np.float32)
        px = np.linalg.solve(ATA, Aw.T @ vx)
        py = np.linalg.solve(ATA, Aw.T @ vy)
        rx = vx - A @ px
        ry = vy - A @ py
        r = np.hypot(rx, ry)
        scale = max(float(np.median(r)) * 1.4826, 0.25)
        w = np.minimum(1.0, (1.5 * scale) / np.maximum(r, 1e-5)).astype(np.float32)
    return px, py


class B3DrbaFlowRunner:
    """Reusable TensorRT drba_flow.engine wrapper so engine loads only once across benchmark."""

    def __init__(self, width: int = 960, height: int = 544):
        from DRBA.flow_trt import TrtFlow
        self.tf = TrtFlow(DRBA_ENGINE)
        self.w = width
        self.h = height
        # Subsample grid inside interior (skip 6% edges where flow padding/boundary artifacts live)
        ys = np.linspace(int(height * 0.06), int(height * 0.94), 28, dtype=np.int32)
        xs = np.linspace(int(width * 0.06), int(width * 0.94), 48, dtype=np.int32)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        self.gy = gy.ravel()
        self.gx = gx.ravel()
        # Normalized coordinates [-1, 1] for numerically well-conditioned affine fit
        self.nx = (self.gx.astype(np.float32) / width) * 2.0 - 1.0
        self.ny = (self.gy.astype(np.float32) / height) * 2.0 - 1.0

    def run(self, path: Path, frames: list[np.ndarray] | None = None) -> dict:
        if frames is None:
            frames = _iter_video_frames_bgr(path)
        t0 = time.perf_counter()
        h0, w0 = frames[0].shape[:2]
        scale_full = w0 / self.w

        prev_rgb = cv2.cvtColor(
            cv2.resize(frames[0], (self.w, self.h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        prev_gray = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        raw_diffs: list[float] = []
        res_scores: list[float] = []
        cam_mags: list[float] = []

        for i in range(1, len(frames)):
            cur_rgb = cv2.cvtColor(
                cv2.resize(frames[i], (self.w, self.h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            cur_gray = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            raw_diffs.append(float(np.abs(cur_gray - prev_gray).mean()))

            # flow shape: (4, H, W) — [:2] midpoint->a, [2:] midpoint->b => full a->b = [2:] - [:2]
            flow = self.tf.run(prev_rgb, cur_rgb)
            vx = (flow[2, self.gy, self.gx] - flow[0, self.gy, self.gx]) * scale_full
            vy = (flow[3, self.gy, self.gx] - flow[1, self.gy, self.gx]) * scale_full

            px, py = _fit_affine_flow_irls(self.nx, self.ny, vx, vy, iters=3)
            A = np.stack([self.nx, self.ny, np.ones_like(self.nx)], axis=1)
            pred_vx = A @ px
            pred_vy = A @ py
            # Use p90 (outer-region) displacement so center-anchored zoom registers true camera motion
            cam_mag = float(np.percentile(np.hypot(pred_vx, pred_vy), 90))
            res_mag = np.hypot(vx - pred_vx, vy - pred_vy)

            # Trimmed upper-band residual (resists <=5% local 60fps HUDs)
            p75, p85, p92 = np.percentile(res_mag, [75, 85, 92])
            score = float(0.45 * p85 + 0.35 * p92 + 0.20 * res_mag[res_mag <= p92].mean())
            res_scores.append(score)
            cam_mags.append(cam_mag)

            prev_rgb, prev_gray = cur_rgb, cur_gray

        elapsed = time.perf_counter() - t0
        dups, cuts, statics = _classify_from_residual(
            raw_diffs, res_scores, cam_mags,
            noise_floor=0.25, cadence_ratio=1.60, rel_ratio=0.35,
        )
        return {
            "pred_dup": dups,
            "pred_cut": cuts,
            "pred_static": statics,
            "score": res_scores,
            "cam_mag": cam_mags,
            "fps": len(frames) / max(elapsed, 1e-6),
            "elapsed_s": elapsed,
            "extra": {"cam_mag_med": round(statistics.median(cam_mags), 2) if cam_mags else 0.0},
        }

    def close(self) -> None:
        self.tf.close()
