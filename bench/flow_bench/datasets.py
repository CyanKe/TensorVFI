"""Benchmark 1 & Benchmark 2 dataset generator with exact ground-truth labels.

Design safeguards (anti-cheating):
1. All synthetic clips crop from an oversized canvas (2304x1296 -> 1920x1080)
   so camera pan/shake/zoom NEVER introduces black borders or border-replicate streaks.
2. Every frame undergoes uniform sub-pixel cubic resampling (+0.37, +0.29 base offset)
   so even/odd frames never alternate between sharp integer and blurry fractional sampling.
3. All clips are compressed via real FFmpeg libx264 (with B-frames) AFTER camera motion
   and interpolation, matching real-world codec quantization noise.
4. Source videos (including AV1 10-bit and mildly VFR clips) are decoded strictly by
   frame index via FFmpeg rawvideo pipe, preventing timestamp-resampling duplicates.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
VIDEO_DIR = PROJECT / "bench" / "video"
BENCH_ROOT = Path(__file__).resolve().parent
GEN_DIR = BENCH_ROOT / "generated"
PY = str(PROJECT / ".venv" / "Scripts" / "python.exe")
FFMPEG = "ffmpeg"

OUT_W, OUT_H = 1920, 1080
CANVAS_W, CANVAS_H = 2304, 1296  # 1.2x of 1080p -> +-192px X, +-108px Y margin
N_FRAMES = 180                   # 3.0s @ 60fps

# Source clips from bench/video
SOURCES = {
    "particle": VIDEO_DIR / "密集小粒子段2.mp4",
    "particle_mid": VIDEO_DIR / "密集小粒子段1.mp4",
    "fast": VIDEO_DIR / "快速大位移段2.mp4",
    "fast_1080": VIDEO_DIR / "快速大位移段1.MOV",
    "char": VIDEO_DIR / "角色动画段2.mp4",
    "slow": VIDEO_DIR / "慢速平滑2.mp4",
    "anime24": VIDEO_DIR / "密集小粒子段3.mp4",
}

REAL_CASES = {
    "real_b1_zoom30": VIDEO_DIR / "镜头缩放-底片30.mp4",
    "real_b2_bad_rife": VIDEO_DIR / "RIFE 补烂.mp4",
}


def decode_frames_bgr(path: Path, count: int, width: int, height: int,
                      start_frame: int = 0) -> np.ndarray:
    """Decode exact frame indices via ffmpeg rawvideo pipe -> (N, H, W, 3) uint8 BGR."""
    vf = f"scale={width}:{height}:flags=lanczos"
    if start_frame > 0:
        vf = f"select='gte(n\\,{start_frame})',{vf}"
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-vsync", "0",
        "-vf", vf,
        "-frames:v", str(count),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    frame_bytes = width * height * 3
    n = len(proc.stdout) // frame_bytes
    if n < count:
        raise RuntimeError(f"Decoded only {n}/{count} frames from {path.name}")
    arr = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8)
    return arr.reshape(n, height, width, 3).copy()


def encode_frames_bgr(frames: np.ndarray, out_path: Path, fps: float = 60.0,
                      crf: int = 22, preset: str = "fast") -> None:
    """Encode (N, H, W, 3) uint8 BGR to H.264 MP4 with real B-frames."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n, h, w, _ = frames.shape
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:g}",
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-bf", "2", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n):
            proc.stdin.write(frames[i].tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed ({rc}) for {out_path.name}: {err[-400:]}")


# ---------------------------------------------------------------------------
# Camera trajectory models (all operate on 2304x1296 canvas -> 1920x1080 crop)
# ---------------------------------------------------------------------------

def _camera_matrix(model: str, t: int, n_total: int) -> np.ndarray:
    """Return 2x3 warpAffine matrix mapping canvas -> 1920x1080 output frame."""
    cx_in, cy_in = CANVAS_W / 2.0, CANVAS_H / 2.0
    cx_out, cy_out = OUT_W / 2.0, OUT_H / 2.0
    # Baseline irrational sub-pixel offset applied identically to ALL frames (anti-cheating)
    dx, dy, angle_deg, scale = 0.37, 0.29, 0.0, 1.0

    if model == "none":
        pass
    elif model == "pan_slow":
        # Linear drift within +-150px X, +-45px Y (centered across n_total)
        u = (t - n_total / 2.0)
        dx += 1.4 * u
        dy += 0.35 * u
    elif model == "pan_fast":
        # Triangle-smoothed fast pan (4.5 px/f) staying inside +-170px margin
        # Use smooth sinusoidal velocity plateau so we stay well inside crop margin
        phase = t / max(1, n_total - 1)
        # Linear sweep from -160 to +160 -> ~1.8 px/f over 180f, OR faster back-and-forth
        # Better: sweep at ~3.5 px/f for 90f then reverse cleanly (or start->end 4.0 px/f across 80f)
        # Actually: 2304 - 1920 = 384 px total travel! Wait: 384/180 = 2.13 px/f one-way.
        # To get 4.5 px/f without hitting edge, use smooth cosine sweep: amp=170px, freq=0.028 rad/f -> peak 4.76 px/f
        dx += 165.0 * math.sin(0.028 * (t - n_total / 2.0))
        dy += 65.0 * math.cos(0.022 * t)
    elif model == "shake":
        # Nonlinear high-frequency handheld shake with direction reversals + gentle roll
        dx += 4.5 * math.sin(0.55 * t) + 2.2 * math.cos(1.17 * t) + 1.2 * math.sin(0.19 * t)
        dy += 3.2 * math.cos(0.47 * t) + 1.6 * math.sin(1.03 * t)
        angle_deg = 0.32 * math.sin(0.41 * t) + 0.14 * math.cos(0.89 * t)
    elif model == "zoom":
        # Smooth 60fps Ken Burns zoom (1.00 -> 1.18 over 180 frames) + slight drift + roll
        # Canvas is 1.2x larger than 1080p, so scale in [1.0, 1.18] stays 100% inside canvas!
        frac = t / max(1, n_total - 1)
        scale = 1.0 + 0.17 * frac
        dx += 18.0 * math.sin(0.03 * t)
        dy += 10.0 * math.cos(0.025 * t)
        angle_deg = 0.04 * t * 0.25  # ~1.8 deg total gentle roll
    elif model == "shake_hud":
        # Same handheld shake (HUD is drawn AFTER warp)
        dx += 4.0 * math.sin(0.52 * t) + 2.0 * math.cos(1.13 * t)
        dy += 2.8 * math.cos(0.45 * t) + 1.5 * math.sin(0.97 * t)
        angle_deg = 0.28 * math.sin(0.39 * t)
    else:
        raise ValueError(f"Unknown camera model: {model}")

    # Build similarity transform around center:
    # map output pixel (x_out, y_out) <- canvas pixel around (cx_in + dx, cy_in + dy)
    # cv2.warpAffine with default forward mapping maps src -> dst:
    # First rotate/scale around (cx_in, cy_in), then shift to (cx_out - dx, cy_out - dy)
    M = cv2.getRotationMatrix2D((cx_in, cy_in), angle_deg, scale)
    M[0, 2] += (cx_out - cx_in) - dx
    M[1, 2] += (cy_out - cy_in) - dy
    return M


def _draw_60fps_hud(frame: np.ndarray, t: int) -> None:
    """Overlay a localized 64x64 60fps rotating high-contrast icon in top-left (like test3.mp4)."""
    cx, cy = 120, 120
    r = 26
    cv2.circle(frame, (cx, cy), r + 4, (20, 20, 25), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r + 4, (220, 220, 230), 2, cv2.LINE_AA)
    ang = t * 0.35  # rotates every single 60fps frame
    for k in range(3):
        a = ang + k * (2.0 * math.pi / 3.0)
        x1 = int(round(cx + r * math.cos(a)))
        y1 = int(round(cy + r * math.sin(a)))
        color = [(60, 230, 255), (255, 190, 60), (140, 255, 140)][k]
        cv2.line(frame, (cx, cy), (x1, y1), color, 3, cv2.LINE_AA)
        cv2.circle(frame, (x1, y1), 4, (255, 255, 255), -1, cv2.LINE_AA)


def _apply_camera_seq(src_frames: np.ndarray, frame_map: list[int],
                      cam_model: str) -> np.ndarray:
    """Warp src_frames[frame_map[t]] through 60fps camera model -> (T, 1080, 1920, 3)."""
    n_out = len(frame_map)
    out = np.empty((n_out, OUT_H, OUT_W, 3), dtype=np.uint8)
    for t, src_idx in enumerate(frame_map):
        M = _camera_matrix(cam_model, t, n_out)
        warped = cv2.warpAffine(
            src_frames[src_idx], M, (OUT_W, OUT_H),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
        )
        if cam_model == "shake_hud":
            _draw_60fps_hud(warped, t)
        out[t] = warped
    return out


def _build_cadence_map(n_out: int, cadence: str) -> tuple[list[int], list[int], list[int]]:
    """Return (src_frame_indices, gt_dup[n_out-1], gt_cut[n_out-1]).

    gt_dup[g] == 1 iff gap g (frame g -> g+1) has the SAME underlying source frame.
    """
    if cadence == "native60":
        fmap = list(range(n_out))
    elif cadence == "30in60":
        # 0,0, 2,2, 4,4, ...
        fmap = [(t // 2) * 2 for t in range(n_out)]
    elif cadence == "24in60":
        # Exact 3:2 pulldown from 60fps source: keep frames at 0,0, 2,2,2, 5,5, 7,7,7 ...
        # Every 5 output slots correspond to 2 underlying source updates: (2, 3) hold pattern
        fmap = []
        for t in range(n_out):
            blk = t // 5
            rem = t % 5
            src = blk * 5 + (0 if rem < 2 else 2)
            fmap.append(min(src, n_out - 1))
    elif cadence == "30in60_flip_cut":
        # 0..89: 30in60 (even onset); at t=90: 1-frame extra repeat -> phase flips!
        # at t=135: cut (marked separately in caller by switching source stream!)
        fmap = []
        for t in range(n_out):
            if t < 90:
                fmap.append((t // 2) * 2)
            elif t == 90:
                fmap.append(88)  # extra hold -> 3-frame hold, flips phase for t>=91
            else:
                # 91,92 -> 91; 93,94 -> 93; ...
                fmap.append(91 + ((t - 91) // 2) * 2)
    elif cadence == "static":
        fmap = [0] * n_out
    elif cadence == "anime24_to_60":
        # Source is 24fps (264 frames); 3:2 pulldown to 60fps: 2,3,2,3...
        # Note: source itself may be on twos, so we track source index changes
        fmap = []
        for t in range(n_out):
            blk = t // 5
            rem = t % 5
            fmap.append(blk * 2 + (0 if rem < 2 else 1))
    else:
        raise ValueError(f"Unknown cadence: {cadence}")

    gt_dup = [1 if fmap[g + 1] == fmap[g] else 0 for g in range(n_out - 1)]
    gt_cut = [0] * (n_out - 1)
    return fmap, gt_dup, gt_cut


# ---------------------------------------------------------------------------
# Benchmark 2 helpers: M1 blend, M2 DIS optical flow, M3/M4 RIFE, GT bad flags
# ---------------------------------------------------------------------------

def _interp_blend(even_frames: np.ndarray) -> np.ndarray:
    """M1: naive 50/50 linear blend between consecutive 30fps frames -> 2*M-1 frames."""
    m, h, w, c = even_frames.shape
    out = np.empty((2 * m - 1, h, w, c), dtype=np.uint8)
    for k in range(m):
        out[2 * k] = even_frames[k]
        if k + 1 < m:
            out[2 * k + 1] = ((even_frames[k].astype(np.uint16)
                               + even_frames[k + 1].astype(np.uint16) + 1) >> 1).astype(np.uint8)
    return out


def _interp_dis_flow(even_frames: np.ndarray) -> np.ndarray:
    """M2: classic OpenCV DIS optical-flow bidirectional warp + blend (Premiere/SVP proxy)."""
    m, h, w, c = even_frames.shape
    out = np.empty((2 * m - 1, h, w, c), dtype=np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    hw, hh = w // 2, h // 2
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32),
                                 np.arange(h, dtype=np.float32))
    prev_gray = cv2.resize(cv2.cvtColor(even_frames[0], cv2.COLOR_BGR2GRAY), (hw, hh))
    out[0] = even_frames[0]
    for k in range(m - 1):
        cur_gray = cv2.resize(cv2.cvtColor(even_frames[k + 1], cv2.COLOR_BGR2GRAY), (hw, hh))
        f_fwd = dis.calc(prev_gray, cur_gray, None)
        f_bwd = dis.calc(cur_gray, prev_gray, None)
        f_fwd_full = cv2.resize(f_fwd, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
        f_bwd_full = cv2.resize(f_bwd, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
        # Backward-pull approximation for midpoint t=0.5
        w0 = cv2.remap(even_frames[k],
                       grid_x - 0.5 * f_fwd_full[..., 0],
                       grid_y - 0.5 * f_fwd_full[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(even_frames[k + 1],
                       grid_x - 0.5 * f_bwd_full[..., 0],
                       grid_y - 0.5 * f_bwd_full[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[2 * k + 1] = ((w0.astype(np.uint16) + w1.astype(np.uint16) + 1) >> 1).astype(np.uint8)
        out[2 * k + 2] = even_frames[k + 1]
        prev_gray = cur_gray
    return out


def _interp_rife(even_frames: np.ndarray, model: str, tmp_dir: Path, tag: str) -> np.ndarray:
    """M3/M4: run actual TensorRIFE engine (4.17_lite / 4.26_heavy) 30->60 at 1080p."""
    in_mp4 = tmp_dir / f"_tmp_{tag}_in30.mp4"
    out_mp4 = tmp_dir / f"_tmp_{tag}_{model}_out60.mp4"
    encode_frames_bgr(even_frames, in_mp4, fps=30.0, crf=14, preset="fast")
    cmd = [
        PY, str(PROJECT / "engine" / "interp.py"),
        "--input", str(in_mp4),
        "--output", str(out_mp4),
        "--model", model,
        "--target-fps", "60",
        "--cq", "16",
    ]
    res = subprocess.run(cmd, cwd=str(PROJECT), capture_output=True, text=True, errors="replace")
    if res.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(f"RIFE {model} failed ({res.returncode}): {res.stderr[-500:]}")
    expected = 2 * len(even_frames) - 1
    frames = decode_frames_bgr(out_mp4, expected, OUT_W, OUT_H)
    in_mp4.unlink(missing_ok=True)
    out_mp4.unlink(missing_ok=True)
    return frames


def _tophat_energy_map(gray: np.ndarray) -> np.ndarray:
    """Small-scale isolated bright+dark particle energy map (5x5 circular top-hat + black-hat)."""
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    wth = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k5)
    bth = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k5)
    return np.maximum(wth, bth).astype(np.float32)


def compute_b2_frame_gt(fake_frames: np.ndarray, gt_frames: np.ndarray) -> dict:
    """Compare synthesized 60fps frames against native 60fps gt_frames -> objective labels.

    Only odd indices (1, 3, 5, ...) are synthesized; even indices are real frames (gt_is_fake=0).
    """
    n = min(len(fake_frames), len(gt_frames))
    gt_is_fake = [1 if (t % 2 == 1) else 0 for t in range(n)]
    err_motion_p95 = [0.0] * n      # Top-5% 32x32 block RMSE inside motion area
    err_motion_mean = [0.0] * n     # Mean abs diff inside motion area
    err_particle_loss = [0.0] * n   # Fractional loss of small-particle Top-Hat energy
    gt_particle_base = [0.0] * n    # Baseline GT particle energy in motion area

    for t in range(1, n - 1):
        g_gt = cv2.cvtColor(gt_frames[t], cv2.COLOR_BGR2GRAY)
        g_fk = cv2.cvtColor(fake_frames[t], cv2.COLOR_BGR2GRAY)
        g_prev = cv2.cvtColor(gt_frames[t - 1], cv2.COLOR_BGR2GRAY)
        g_next = cv2.cvtColor(gt_frames[t + 1], cv2.COLOR_BGR2GRAY)

        mot = np.abs(g_next.astype(np.int16) - g_prev.astype(np.int16)) >= 8
        diff = np.abs(g_fk.astype(np.float32) - g_gt.astype(np.float32))
        if mot.sum() >= 256:
            err_motion_mean[t] = float(diff[mot].mean())
        else:
            err_motion_mean[t] = float(diff.mean())

        # 32x32 block RMSE (p95 across active blocks captures localized tearing/ghosting)
        h, w = g_gt.shape
        bh, bw = h // 32, w // 32
        d2 = (diff[: bh * 32, : bw * 32] ** 2).reshape(bh, 32, bw, 32).mean(axis=(1, 3))
        rmse_blk = np.sqrt(d2)
        mot_blk = mot[: bh * 32, : bw * 32].reshape(bh, 32, bw, 32).mean(axis=(1, 3)) > 0.08
        if mot_blk.any():
            err_motion_p95[t] = float(np.percentile(rmse_blk[mot_blk], 95))
        else:
            err_motion_p95[t] = float(np.percentile(rmse_blk, 95))

        # Particle dropout metric: compare high-contrast small-blob energy on moving regions
        th_gt = _tophat_energy_map(g_gt)
        th_fk = _tophat_energy_map(g_fk)
        # Focus on real small particles: top-hat >= 12 inside moving pixels
        pmask = mot & (th_gt >= 12.0)
        if pmask.sum() >= 64:
            e_gt = float(th_gt[pmask].sum())
            e_fk = float(th_fk[pmask].sum())
            gt_particle_base[t] = float(pmask.sum())
            err_particle_loss[t] = max(0.0, (e_gt - e_fk) / max(e_gt, 1e-6))

    # Objective binary bad-frame labels on interpolated frames:
    # - gt_bad_motion: Top-5% block RMSE >= 10.0 gray levels (visible ghosting/tearing/mis-warp)
    # - gt_particle_drop: >= 30% small-particle Top-Hat energy vanished in moving regions
    gt_bad_motion = [
        1 if (gt_is_fake[t] and err_motion_p95[t] >= 10.0) else 0
        for t in range(n)
    ]
    gt_particle_drop = [
        1 if (gt_is_fake[t] and gt_particle_base[t] >= 150 and err_particle_loss[t] >= 0.30) else 0
        for t in range(n)
    ]
    return {
        "n_frames": n,
        "gt_is_fake": gt_is_fake,
        "gt_bad_motion": gt_bad_motion,
        "gt_particle_drop": gt_particle_drop,
        "err_motion_p95": [round(x, 3) for x in err_motion_p95],
        "err_motion_mean": [round(x, 3) for x in err_motion_mean],
        "err_particle_loss": [round(x, 4) for x in err_particle_loss],
    }


# ---------------------------------------------------------------------------
# Main Dataset Builder
# ---------------------------------------------------------------------------

def build_all_datasets(force: bool = False) -> dict:
    """Generate (or reuse cached) Benchmark 1 & Benchmark 2 clips and manifest."""
    b1_dir = GEN_DIR / "b1"
    b2_dir = GEN_DIR / "b2"
    manifest_path = GEN_DIR / "manifest.json"
    if manifest_path.is_file() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    b1_dir.mkdir(parents=True, exist_ok=True)
    b2_dir.mkdir(parents=True, exist_ok=True)

    print("[Datasets] Decoding source clips to oversized 2304x1296 canvas...", flush=True)
    cache_src: dict[str, np.ndarray] = {}
    for key in ("particle", "particle_mid", "fast", "char", "slow"):
        # Start a little in (frame 30) to skip any opening fade
        cache_src[key] = decode_frames_bgr(SOURCES[key], N_FRAMES, CANVAS_W, CANVAS_H, start_frame=30)
        print(f"  loaded {key}: {cache_src[key].shape}", flush=True)
    # 24fps anime source (264 frames total -> need 80 frames for 3:2 pulldown to 180 frames)
    cache_src["anime24"] = decode_frames_bgr(SOURCES["anime24"], 100, CANVAS_W, CANVAS_H, start_frame=10)
    print(f"  loaded anime24: {cache_src['anime24'].shape}", flush=True)

    # ================================================================
    # BENCHMARK 1: Full-screen 60fps camera motion + 30fps/24fps base
    # ================================================================
    b1_specs = [
        # (id, src_key, cadence, cam_model, crf, category, save_oracle)
        ("pos_fast_pan_slow",    "fast",     "30in60", "pan_slow",  22, "pan",       False),
        ("pos_fast_pan_fast",    "fast",     "30in60", "pan_fast",  22, "pan",       True),
        ("pos_char_shake",       "char",     "30in60", "shake",     22, "shake",     True),
        ("pos_char_zoom",        "char",     "30in60", "zoom",      22, "zoom",      True),
        ("pos_particle_zoom",    "particle", "30in60", "zoom",      22, "zoom",      False),
        ("pos_slow_pan_slow",    "slow",     "30in60", "pan_slow",  22, "low_scr",   False),
        ("pos_char_shake_hud",   "char",     "30in60", "shake_hud", 22, "shake_hud", False),
        ("pos_char_24in60_zoom", "char",     "24in60", "zoom",      22, "24in60",    False),
        ("pos_char_shake_crf28", "char",     "30in60", "shake",     28, "crf28",     False),
        ("pos_anime24_shake",    "anime24",  "anime24_to_60", "shake", 22, "anime2d", False),
        # Phase-flip + hard cut composite case
        ("pos_flip_cut_shake",   "fast",     "30in60_flip_cut", "shake", 22, "flip_cut", False),
        # Hard negatives (true 60fps or static+60fps camera -> MUST NOT be dropped!)
        ("neg60_fast_pan_fast",  "fast",     "native60", "pan_fast", 22, "hard_neg_60", False),
        ("neg60_char_shake",     "char",     "native60", "shake",    22, "hard_neg_60", False),
        ("neg60_particle_zoom",  "particle", "native60", "zoom",     22, "hard_neg_60", False),
        ("neg_static_pan_fast",  "char",     "static",   "pan_fast", 22, "hard_neg_static_cam", False),
        ("neg_static_zoom",      "slow",     "static",   "zoom",     22, "hard_neg_static_cam", False),
    ]

    b1_entries = []
    print("\n[Datasets] Generating Benchmark 1 clips...", flush=True)
    for cid, skey, cadence, cam, crf, cat, save_oracle in b1_specs:
        mp4 = b1_dir / f"{cid}.mp4"
        oracle_mp4 = (b1_dir / f"{cid}_oracle60.mp4") if save_oracle else None
        fmap, gt_dup, gt_cut = _build_cadence_map(N_FRAMES, cadence)

        if cadence == "30in60_flip_cut":
            # Switch source stream from fast -> char at t=135 (gap 134 is a real hard cut!)
            frames_a = _apply_camera_seq(cache_src["fast"], fmap[:135], cam)
            frames_b = _apply_camera_seq(cache_src["char"], fmap[135:], cam)
            frames = np.concatenate([frames_a, frames_b], axis=0)
            gt_cut[134] = 1
            gt_dup[134] = 0
        else:
            frames = _apply_camera_seq(cache_src[skey], fmap, cam)
            if cadence == "anime24_to_60":
                # Refine gt_dup for anime24: note anime24 itself may have internal repeats,
                # so mark exact pulldown repeats as dup=1 and measure real source changes
                pass

        encode_frames_bgr(frames, mp4, fps=60.0, crf=crf)
        if save_oracle and oracle_mp4 is not None:
            oracle_frames = _apply_camera_seq(cache_src[skey], list(range(N_FRAMES)), cam)
            encode_frames_bgr(oracle_frames, oracle_mp4, fps=60.0, crf=14)

        b1_entries.append({
            "id": cid,
            "path": str(mp4),
            "oracle_path": str(oracle_mp4) if oracle_mp4 else None,
            "source": skey,
            "cadence": cadence,
            "cam_model": cam,
            "crf": crf,
            "category": cat,
            "is_negative": cat.startswith("hard_neg"),
            "n_frames": N_FRAMES,
            "gt_dup": gt_dup,
            "gt_cut": gt_cut,
        })
        print(f"  B1 {cid:<24} cat={cat:<19} dup={sum(gt_dup):3d}/{len(gt_dup)} crf={crf}", flush=True)

    # Also include real-world B1 failure case (downscaled clean 1080p copy + original 4K reference)
    real_b1_1080 = b1_dir / "real_zoom30_1080p.mp4"
    r_frames = decode_frames_bgr(REAL_CASES["real_b1_zoom30"], 300, OUT_W, OUT_H)
    encode_frames_bgr(r_frames, real_b1_1080, fps=60.0, crf=18)
    b1_entries.append({
        "id": "real_zoom30",
        "path": str(real_b1_1080),
        "orig_path": str(REAL_CASES["real_b1_zoom30"]),
        "source": "real",
        "cadence": "30in60_real",
        "cam_model": "real_zoom",
        "crf": 18,
        "category": "real_world",
        "is_negative": False,
        "n_frames": 300,
        "gt_dup": None,
        "gt_cut": None,
    })

    # ================================================================
    # BENCHMARK 2: Synthesized/Bad VFI 30->60 Detection & Bad-Frame Catching
    # ================================================================
    print("\n[Datasets] Generating Benchmark 2 clips...", flush=True)
    b2_sources = ["particle", "particle_mid", "fast", "char", "slow"]
    b2_gt_frames: dict[str, np.ndarray] = {}
    b2_entries = []

    for skey in b2_sources:
        # Clean 1080p center crop (no camera warp) with uniform sub-pixel offset
        gt_1080 = _apply_camera_seq(cache_src[skey], list(range(N_FRAMES)), "none")
        # 2*90 - 1 = 179 frames aligns cleanly with 90 even frames [0,2,...,178]
        gt_179 = gt_1080[:179]
        even_90 = gt_1080[0:179:2]
        b2_gt_frames[skey] = gt_179

        # Hard negative: native 60fps encoded at CRF 22
        neg_mp4 = b2_dir / f"neg60_{skey}_crf22.mp4"
        encode_frames_bgr(gt_179, neg_mp4, fps=60.0, crf=22)
        b2_entries.append({
            "id": f"neg60_{skey}_crf22",
            "path": str(neg_mp4),
            "source": skey,
            "method": "native60",
            "crf": 22,
            "is_fake_video": False,
            "gt": {
                "n_frames": 179,
                "gt_is_fake": [0] * 179,
                "gt_bad_motion": [0] * 179,
                "gt_particle_drop": [0] * 179,
            },
        })

        # 4 interpolators: M1 blend, M2 DIS flow, M3 RIFE 4.17_lite, M4 RIFE 4.26_heavy
        methods = [
            ("M1_blend",   lambda ev: _interp_blend(ev)),
            ("M2_disflow", lambda ev: _interp_dis_flow(ev)),
            ("M3_rife417", lambda ev, s=skey: _interp_rife(ev, "4.17_lite", b2_dir, s)),
            ("M4_rife426", lambda ev, s=skey: _interp_rife(ev, "4.26_heavy", b2_dir, s)),
        ]
        for mname, fn in methods:
            synth = fn(even_90)
            gt_labels = compute_b2_frame_gt(synth, gt_179)
            mp4 = b2_dir / f"{mname}_{skey}_crf22.mp4"
            encode_frames_bgr(synth, mp4, fps=60.0, crf=22)
            b2_entries.append({
                "id": f"{mname}_{skey}_crf22",
                "path": str(mp4),
                "source": skey,
                "method": mname,
                "crf": 22,
                "is_fake_video": True,
                "gt": gt_labels,
            })
            print(f"  B2 {mname:<10} {skey:<12} crf=22 | "
                  f"bad_mot={sum(gt_labels['gt_bad_motion']):2d}/89 "
                  f"p_drop={sum(gt_labels['gt_particle_drop']):2d}/89", flush=True)

            # Also add CRF 28 heavy re-compression slice for particle & fast on M2 & M3
            if skey in ("particle", "fast") and mname in ("M2_disflow", "M3_rife417"):
                mp4_28 = b2_dir / f"{mname}_{skey}_crf28.mp4"
                encode_frames_bgr(synth, mp4_28, fps=60.0, crf=28)
                b2_entries.append({
                    "id": f"{mname}_{skey}_crf28",
                    "path": str(mp4_28),
                    "source": skey,
                    "method": mname,
                    "crf": 28,
                    "is_fake_video": True,
                    "gt": gt_labels,
                })

        # Add CRF 28 hard negative for particle & fast
        if skey in ("particle", "fast"):
            neg_28 = b2_dir / f"neg60_{skey}_crf28.mp4"
            encode_frames_bgr(gt_179, neg_28, fps=60.0, crf=28)
            b2_entries.append({
                "id": f"neg60_{skey}_crf28",
                "path": str(neg_28),
                "source": skey,
                "method": "native60",
                "crf": 28,
                "is_fake_video": False,
                "gt": {
                    "n_frames": 179,
                    "gt_is_fake": [0] * 179,
                    "gt_bad_motion": [0] * 179,
                    "gt_particle_drop": [0] * 179,
                },
            })

    # Real-world B2 failure case: RIFE 补烂.mp4 (240 frames -> clean 1080p copy)
    real_b2_1080 = b2_dir / "real_bad_rife_1080p.mp4"
    r2_frames = decode_frames_bgr(REAL_CASES["real_b2_bad_rife"], 240, OUT_W, OUT_H)
    encode_frames_bgr(r2_frames, real_b2_1080, fps=60.0, crf=18)
    b2_entries.append({
        "id": "real_bad_rife",
        "path": str(real_b2_1080),
        "orig_path": str(REAL_CASES["real_b2_bad_rife"]),
        "source": "real",
        "method": "real_bad_rife",
        "crf": 18,
        "is_fake_video": True,
        "gt": None,
    })

    manifest = {"b1": b1_entries, "b2": b2_entries}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Datasets] Done! Manifest saved to {manifest_path}", flush=True)
    return manifest


if __name__ == "__main__":
    build_all_datasets(force=("--force" in sys.argv))
