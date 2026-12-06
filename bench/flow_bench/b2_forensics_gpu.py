"""Zero-copy GPU implementation of Benchmark 2 (No-Reference Pseudo-60fps Forensics & Bad-Frame Catcher).

Runs directly on NVDEC NV12 (8-bit) and P010 (10-bit) Y planes with ZERO per-frame host sync
and ZERO NVRTC JIT calls (100% compatible with TensorRIFE's slim runtime `.venv`).

Computes S1_sharp, S2_part, S3_ghost, S4_linear_dip, S_fused, and shot-level fake-60 + parity lock.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parent
PROJECT = BENCH_ROOT.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import engine.interp as interp
import cupy as cp
from cuda.bindings import runtime as rt
import PyNvVideoCodec as nvc

from bench.flow_bench.detectors_b2 import analyze_b2_signals as analyze_b2_cpu

CU_SRC = BENCH_ROOT / "b2_forensics_kernels.cu"
CUBIN = BENCH_ROOT / "b2_forensics_kernels.cubin"
VIDEO_DIR = PROJECT / "bench" / "video"
OUT_DIR = BENCH_ROOT / "results" / "b2_gpu"


def ensure_b2_cubin() -> Path:
    if CUBIN.is_file() and CUBIN.stat().st_mtime >= CU_SRC.stat().st_mtime:
        return CUBIN
    cmd = (
        f'call "{interp.VCVARS}" -vcvars_ver=14.44 >nul && '
        f'"{interp.NVCC}" -allow-unsupported-compiler '
        f'-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH '
        f'-D_ENABLE_EXTENDED_ALIGNED_STORAGE -std=c++17 -O3 '
        f'-cubin -arch=sm_120 -o "{CUBIN}" "{CU_SRC}"'
    )
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    if res.returncode != 0 or not CUBIN.is_file():
        raise RuntimeError(f"nvcc compile failed:\n{res.stdout}\n{res.stderr}")
    return CUBIN


def finalize_b2_from_stats(stats_host: np.ndarray, n: int, h_ana: int, w_ana: int, elapsed: float, gpu_ms_total: float = 0.0) -> dict:
    """Convert raw GPU per-frame accumulator table [N, 14] into exact Benchmark 2 signals & decisions."""
    n_pix = float(h_ana * w_ana)
    s1_sharp = [0.0] * n
    s2_part = [0.0] * n
    s3_ghost_raw = [0.0] * n
    s3_ghost = [0.0] * n
    s4_accel = [0.0] * n
    mot_frac = [0.0] * n

    for t in range(1, n - 1):
        row = stats_host[t]
        mot_n = float(row[0])
        mot_frac[t] = mot_n / n_pix
        if mot_n >= 256.0:
            lp = float(row[1]) / mot_n
            lc = float(row[2]) / mot_n
            ln = float(row[3]) / mot_n
            l_ref = 0.5 * (lp + ln)
            s1_sharp[t] = (l_ref - lc) / max(l_ref, 1.0)

            p_cnt = float(row[4])
            if p_cnt >= 64.0:
                ep = float(row[5]) / p_cnt
                ec = float(row[6]) / p_cnt
                en = float(row[7]) / p_cnt
                e_min = min(ep, en)
                e_ref = 0.5 * (ep + en)
                s2_part[t] = (e_min - ec) / max(e_ref, 1.0)
            else:
                ep = float(row[8]) / mot_n
                ec = float(row[9]) / mot_n
                en = float(row[10]) / mot_n
                e_ref = 0.5 * (ep + en)
                s2_part[t] = (e_ref - ec) / max(e_ref, 1.0)

            big_n = float(row[11])
            if big_n >= 128.0:
                s3_ghost_raw[t] = float(row[12]) / big_n

        s4_accel[t] = float(row[13])

    s4_linear_dip = [0.0] * n
    for t in range(2, n - 2):
        s3_ghost[t] = s3_ghost_raw[t] - 0.5 * (s3_ghost_raw[t - 1] + s3_ghost_raw[t + 1])
        s4_linear_dip[t] = 0.5 * (s4_accel[t - 1] + s4_accel[t + 1]) - s4_accel[t]

    s_fused = [
        float(
            2.4 * max(0.0, s1_sharp[t])
            + 2.8 * max(0.0, s2_part[t])
            + 2.6 * max(0.0, s3_ghost[t])
            + 0.7 * max(0.0, s4_linear_dip[t])
        )
        for t in range(n)
    ]

    valid_even = [t for t in range(2, n - 2, 2) if mot_frac[t] >= 0.002]
    valid_odd = [t for t in range(3, n - 2, 2) if mot_frac[t] >= 0.002]

    def _parity_stat(arr: list[float]) -> tuple[float, float, float]:
        if len(valid_even) < 5 or len(valid_odd) < 5:
            return 0.0, 0.0, 0.5
        ev = np.array([arr[t] for t in valid_even], dtype=np.float64)
        od = np.array([arr[t] for t in valid_odd], dtype=np.float64)
        diff = float(np.median(od) - np.median(ev))
        std = float(np.sqrt(0.5 * (np.var(ev) + np.var(od)))) + 1e-6
        d = diff / std
        m = min(len(ev), len(od))
        cons = float((od[:m] > ev[:m]).mean()) if diff >= 0 else float((ev[:m] > od[:m]).mean())
        return diff, d, cons

    st_s1 = _parity_stat(s1_sharp)
    st_s2 = _parity_stat(s2_part)
    st_s3 = _parity_stat(s3_ghost)
    st_s4 = _parity_stat(s4_linear_dip)

    vote_s1 = np.sign(st_s1[0]) * min(3.0, abs(st_s1[1])) if abs(st_s1[0]) > 0.012 else 0.0
    vote_s2 = np.sign(st_s2[0]) * min(3.0, abs(st_s2[1])) if abs(st_s2[0]) > 0.015 else 0.0
    vote_s3 = np.sign(st_s3[0]) * min(3.0, abs(st_s3[1])) if abs(st_s3[0]) > 0.015 else 0.0
    vote_s4 = np.sign(st_s4[0]) * min(3.0, abs(st_s4[1])) if abs(st_s4[0]) > 0.020 else 0.0
    total_vote = float(1.1 * vote_s1 + 1.2 * vote_s2 + 1.3 * vote_s3 + 1.0 * vote_s4)

    fake_score = abs(total_vote)
    pred_is_fake_video = fake_score >= 1.60
    pred_fake_parity = (1 if total_vote >= 0 else 0) if pred_is_fake_video else -1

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
        "total_fps": n / max(elapsed, 1e-6),
        "elapsed_s": elapsed,
        "gpu_ms_per_frame": gpu_ms_total / max(1, n - 2) if gpu_ms_total > 0 else 0.0,
    }


class GpuB2Forensics:
    """Zero-copy NVDEC -> CUDA Benchmark 2 forensics runner (S1..S4)."""

    def __init__(self):
        ensure_b2_cubin()
        mod = cp.RawModule(path=str(CUBIN))
        self.k_nv12 = mod.get_function("nv12_y_to_f32")
        self.k_p010 = mod.get_function("p010_y_to_f32")
        self.k_lap_th = mod.get_function("fused_lap_tophat_f32")
        self.k_reduce = mod.get_function("reduce_s1_s2_s3_f32")
        self.k_down2 = mod.get_function("pyr_down_2x_f32")
        self.k_pyrlk = mod.get_function("pyrlk_track_fb_ext")
        self.k_s4 = mod.get_function("compute_s4_sparse_accel_p90")

    def analyze_video(
        self,
        path: Path,
        *,
        max_w: int = 1920,
        max_h: int = 1080,
        run_s4: bool = True,
        measure_gpu_events: bool = False,
        max_frames: int = 0,
    ) -> dict:
        """Analyze video directly from NVDEC with zero per-frame host sync."""
        probe = nvc.SimpleDecoder(
            str(path), gpu_id=0, use_device_memory=True,
            output_color_type=nvc.OutputColorType.NATIVE,
        )
        meta_n = int(probe.get_stream_metadata().num_frames)
        del probe
        cap_n = (min(meta_n, max_frames) if max_frames > 0 and meta_n > 0 else (max_frames if max_frames > 0 else meta_n))
        alloc_n = max(cap_n, 256) + 64

        stream_ptr = interp.check(rt.cudaStreamCreate(), "stream create")
        ext_stream = cp.cuda.ExternalStream(int(stream_ptr))
        ev0 = interp.check(rt.cudaEventCreate(), "ev0") if measure_gpu_events else None
        ev1 = interp.check(rt.cudaEventCreate(), "ev1") if measure_gpu_events else None

        dec = nvc.ThreadedDecoder(
            str(path), buffer_size=8, gpu_id=0, cuda_context=0,
            cuda_stream=int(stream_ptr), use_device_memory=True,
            output_color_type=nvc.OutputColorType.NATIVE, start_frame=0,
            need_scanned_stream_metadata=False,
        )

        # Lazy-allocated after first decoded frame reveals exact (src_w, src_h, bit_depth)
        y_ring = lap_ring = th_ring = None
        pyr_a = pyr_b = None
        pts_a = pts_b = None
        stats_dev = cp.empty((alloc_n, 14), dtype=cp.float32)
        interp.check(rt.cudaMemsetAsync(int(stats_dev.data.ptr), 0, stats_dev.nbytes, stream_ptr), "memset stats")

        w_ana = h_ana = 0
        w0 = h0 = w1 = h1 = w2 = h2 = 0
        cols, rows = 64, 36
        n_pts = cols * rows
        min_grad = np.float32(1.5)
        max_fb = np.float32(20.0)
        min_spd = np.float32(0.5)  # 0.5 px @ 480x270 == 2.0 px @ 1080p!

        t_start = time.perf_counter()
        n = 0
        gpu_ms_total = 0.0

        while True:
            if max_frames > 0 and n >= max_frames:
                break
            batch = dec.get_batch_frames(1)
            if not batch:
                break

            views = batch[0].cuda()
            y_cai = views[0].__cuda_array_interface__
            src_h, src_w = int(y_cai["shape"][0]), int(y_cai["shape"][1])
            y_ptr = int(y_cai["data"][0])
            y_pitch = int(y_cai["strides"][0])
            is_16bit = ("u2" in y_cai["typestr"]) or ("i2" in y_cai["typestr"])

            if y_ring is None:
                # Cap analysis resolution to 1080p (preserves 1-3px particles while bounding 4K cost)
                if src_w > max_w or src_h > max_h:
                    scale = min(max_w / float(src_w), max_h / float(src_h))
                    w_ana = max(64, int(round(src_w * scale)) & ~1)
                    h_ana = max(64, int(round(src_h * scale)) & ~1)
                else:
                    w_ana, h_ana = src_w, src_h
                n_pix = w_ana * h_ana
                y_ring = [cp.empty(n_pix, dtype=cp.float32) for _ in range(3)]
                lap_ring = [cp.empty(n_pix, dtype=cp.float32) for _ in range(3)]
                th_ring = [cp.empty(n_pix, dtype=cp.float32) for _ in range(3)]

                g_ana = ((w_ana + 15) // 16, (h_ana + 15) // 16)
                red_blocks = min(512, (n_pix + 255) // 256)

                if run_s4:
                    # Run 3-level PyrLK at 1/4 analysis res (480x270) with 64x36 grid -> 2x larger receptive field!
                    w_half, h_half = w_ana // 2, h_ana // 2
                    w0, h0 = w_half // 2, h_half // 2
                    w1, h1 = w0 // 2, h0 // 2
                    w2, h2 = w1 // 2, h1 // 2
                    y_half = cp.empty(w_half * h_half, dtype=cp.float32)
                    pyr_a = (cp.empty(w0 * h0, dtype=cp.float32), cp.empty(w1 * h1, dtype=cp.float32), cp.empty(w2 * h2, dtype=cp.float32))
                    pyr_b = (cp.empty(w0 * h0, dtype=cp.float32), cp.empty(w1 * h1, dtype=cp.float32), cp.empty(w2 * h2, dtype=cp.float32))
                    pts_a = cp.empty(n_pts * 6, dtype=cp.float32)
                    pts_b = cp.empty(n_pts * 6, dtype=cp.float32)
                    g_half = ((w_half + 15) // 16, (h_half + 15) // 16)
                    g_p0 = ((w0 + 15) // 16, (h0 + 15) // 16)
                    g_p1 = ((w1 + 15) // 16, (h1 + 15) // 16)
                    g_p2 = ((w2 + 15) // 16, (h2 + 15) // 16)

            if n >= alloc_n:
                break

            slot_cur = n % 3
            if measure_gpu_events:
                interp.check(rt.cudaEventRecord(ev0, stream_ptr), "ev0")

            with ext_stream:
                # 1) Extract Y -> float32 [0, 255]
                if is_16bit:
                    self.k_p010(g_ana, (16, 16), (
                        y_ptr, np.int32(y_pitch), np.int32(src_w), np.int32(src_h),
                        y_ring[slot_cur], np.int32(w_ana), np.int32(h_ana),
                    ))
                else:
                    self.k_nv12(g_ana, (16, 16), (
                        y_ptr, np.int32(y_pitch), np.int32(src_w), np.int32(src_h),
                        y_ring[slot_cur], np.int32(w_ana), np.int32(h_ana),
                    ))

                # 2) Fused 3x3 Laplacian + 5x5 Elliptical Top-Hat / Black-Hat in shared memory
                self.k_lap_th(g_ana, (16, 16), (
                    y_ring[slot_cur], lap_ring[slot_cur], th_ring[slot_cur],
                    np.int32(w_ana), np.int32(h_ana),
                ))

                # 3) Build 3-level PyrLK pyramid (480x270 -> 240x135 -> 120x67) & track 64x36 flow for S4
                if run_s4:
                    cur_pyr = pyr_a if (n % 2 == 0) else pyr_b
                    prev_pyr = pyr_b if (n % 2 == 0) else pyr_a
                    self.k_down2(g_half, (16, 16), (y_ring[slot_cur], np.int32(w_ana), np.int32(h_ana), y_half, np.int32(w_half), np.int32(h_half)))
                    self.k_down2(g_p0, (16, 16), (y_half, np.int32(w_half), np.int32(h_half), cur_pyr[0], np.int32(w0), np.int32(h0)))
                    self.k_down2(g_p1, (16, 16), (cur_pyr[0], np.int32(w0), np.int32(h0), cur_pyr[1], np.int32(w1), np.int32(h1)))
                    self.k_down2(g_p2, (16, 16), (cur_pyr[1], np.int32(w1), np.int32(h1), cur_pyr[2], np.int32(w2), np.int32(h2)))

                    if n >= 1:
                        cur_pts = pts_a if ((n - 1) % 2 == 0) else pts_b
                        prev_pts = pts_b if ((n - 1) % 2 == 0) else pts_a
                        self.k_pyrlk((n_pts,), (256,), (
                            prev_pyr[0], cur_pyr[0], np.int32(w0), np.int32(h0),
                            prev_pyr[1], cur_pyr[1], np.int32(w1), np.int32(h1),
                            prev_pyr[2], cur_pyr[2], np.int32(w2), np.int32(h2),
                            np.int32(cols), np.int32(rows), min_grad, max_fb,
                            cur_pts,
                        ))

                # 4) Once we have (t-1, t, t+1) = (n-2, n-1, n), reduce S1/S2/S3 and S4 for center frame t = n-1!
                if n >= 2:
                    t_center = n - 1
                    sp = (n - 2) % 3
                    sc = (n - 1) % 3
                    sn = slot_cur
                    out_row_ptr = int(stats_dev.data.ptr) + (t_center * 14 * 4)
                    self.k_reduce((red_blocks,), (256,), (
                        y_ring[sp], y_ring[sc], y_ring[sn],
                        lap_ring[sp], lap_ring[sc], lap_ring[sn],
                        th_ring[sp], th_ring[sc], th_ring[sn],
                        np.int32(n_pix), out_row_ptr,
                    ))
                    if run_s4:
                        cur_pts = pts_a if ((n - 1) % 2 == 0) else pts_b
                        prev_pts = pts_b if ((n - 1) % 2 == 0) else pts_a
                        s4_slot_ptr = out_row_ptr + (13 * 4)
                        self.k_s4((1,), (256,), (
                            prev_pts, cur_pts,
                            np.int32(cols), np.int32(rows), np.int32(w0), np.int32(h0),
                            min_spd, s4_slot_ptr,
                        ))

            if measure_gpu_events:
                interp.check(rt.cudaEventRecord(ev1, stream_ptr), "ev1")
                interp.check(rt.cudaEventSynchronize(ev1), "ev1 sync")
                if n >= 2:
                    gpu_ms_total += float(interp.check(rt.cudaEventElapsedTime(ev0, ev1), "elapsed"))

            n += 1

        interp.check(rt.cudaStreamSynchronize(stream_ptr), "final sync")
        elapsed = time.perf_counter() - t_start

        stats_host = stats_dev[:n].get()
        del dec
        if ev0 is not None:
            rt.cudaEventDestroy(ev0)
            rt.cudaEventDestroy(ev1)
        rt.cudaStreamDestroy(stream_ptr)

        return finalize_b2_from_stats(stats_host, n, h_ana, w_ana, elapsed, gpu_ms_total)


def pearson_r(a: list[float], b: list[float]) -> float:
    x = np.array(a[2:-2], dtype=np.float64)
    y = np.array(b[2:-2], dtype=np.float64)
    if x.size < 4 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eng = GpuB2Forensics()

    # Warmup GPU module
    _ = eng.analyze_video(VIDEO_DIR / "RIFE 补烂.mp4", max_frames=20)

    # ------------------------------------------------------------------
    # 1. Parity vs CPU detectors_b2.py on real 4K `RIFE 补烂.mp4`
    # ------------------------------------------------------------------
    bad_clip = VIDEO_DIR / "RIFE 补烂.mp4"
    print("\n=== [1] ACCURACY PARITY: GPU vs CPU detectors_b2.py on `RIFE 补烂.mp4` (240f) ===", flush=True)
    gpu_bad = eng.analyze_video(bad_clip, run_s4=True, measure_gpu_events=False)
    # Decode 1080p grays for CPU baseline (exact same 1080p scale)
    from bench.flow_bench.datasets import decode_frames_bgr
    import cv2
    grays_1080 = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in decode_frames_bgr(bad_clip, 240, 1920, 1080)]
    cpu_bad = analyze_b2_cpu(bad_clip, grays=grays_1080)

    print(f"  CPU: fake={cpu_bad['pred_is_fake_video']} parity={cpu_bad['pred_fake_parity']} score={cpu_bad['fake_score']:.3f} | {cpu_bad['fps']:.1f} FPS ({cpu_bad['elapsed_s']:.2f}s)")
    print(f"  GPU: fake={gpu_bad['pred_is_fake_video']} parity={gpu_bad['pred_fake_parity']} score={gpu_bad['fake_score']:.3f} | {gpu_bad['total_fps']:.1f} FPS ({gpu_bad['elapsed_s']:.2f}s)")
    for ch in ("s1_sharp", "s2_part", "s3_ghost", "s4_linear_dip", "s_fused"):
        r = pearson_r(cpu_bad[ch], gpu_bad[ch])
        print(f"    channel {ch:<14} Pearson r = {r:+.4f}")
    top10_cpu = sorted(range(2, 238), key=lambda t: cpu_bad["s_fused"][t], reverse=True)[:10]
    top10_gpu = sorted(range(2, 238), key=lambda t: gpu_bad["s_fused"][t], reverse=True)[:10]
    odd_gpu = sum(t % 2 == 1 for t in top10_gpu)
    print(f"    Top-10 worst frames CPU: {top10_cpu}")
    print(f"    Top-10 worst frames GPU: {top10_gpu} ({odd_gpu}/10 odd fake frames!)")

    # ------------------------------------------------------------------
    # 2. Real-World False Positive & Positive Sweep across ALL bench/video clips + our 4K fast renders
    # ------------------------------------------------------------------
    print("\n=== [2] REAL-WORLD SWEEP (Native 60fps Hard Negatives vs Real/Fake 60fps Positives) ===", flush=True)
    print(f"{'Clip':<32} | {'Expected':<8} | {'Frames':>6} | {'Fake?':>5} | {'Par':>3} | {'Score':>6} | {'Total FPS':>9}")
    print("-" * 88)
    sweep_clips = [
        ("角色动画段1.mp4",                     VIDEO_DIR / "角色动画段1.mp4",                    "Native60"),
        ("角色动画段2.mp4",                     VIDEO_DIR / "角色动画段2.mp4",                    "Native60"),
        ("快速大位移段1.MOV",                   VIDEO_DIR / "快速大位移段1.MOV",                  "Native60"),
        ("快速大位移段2.mp4",                   VIDEO_DIR / "快速大位移段2.mp4",                  "Native60"),
        ("慢速平滑1.mp4",                       VIDEO_DIR / "慢速平滑1.mp4",                      "Native60"),
        ("慢速平滑2.mp4",                       VIDEO_DIR / "慢速平滑2.mp4",                      "Native60"),
        ("密集小粒子段1.mp4 (10b AV1)",         VIDEO_DIR / "密集小粒子段1.mp4",                  "Native60"),
        ("密集小粒子段2.mp4 (10b AV1)",         VIDEO_DIR / "密集小粒子段2.mp4",                  "Native60"),
        ("RIFE 补烂.mp4",                       VIDEO_DIR / "RIFE 补烂.mp4",                      "Fake60"),
        ("hybrid_rife_gimm_fast_4k.mp4",        BENCH_ROOT / "results/hybrid_proto/hybrid_rife_gimm_fast_4k.mp4", "Fake60"),
        ("gimm_trt_all_fast_4k.mp4",            BENCH_ROOT / "results/hybrid_proto/gimm_trt_all_fast_4k.mp4",     "Fake60"),
    ]
    sweep_out = []
    for label, p, exp in sweep_clips:
        if not p.is_file():
            continue
        res = eng.analyze_video(p, run_s4=True, measure_gpu_events=False)
        print(f"{label:<32} | {exp:<8} | {res['n_frames']:6d} | {str(res['pred_is_fake_video']):>5} | {res['pred_fake_parity']:3d} | {res['fake_score']:6.3f} | {res['total_fps']:7.1f}fps", flush=True)
        sweep_out.append({
            "clip": label, "expected": exp, "n_frames": res["n_frames"],
            "pred_fake": res["pred_is_fake_video"], "parity": res["pred_fake_parity"],
            "score": res["fake_score"], "fps": round(res["total_fps"], 1),
            "channels": res["channel_stats"],
        })

    # ------------------------------------------------------------------
    # 3. Pure GPU Kernel Timing & Steady-State Throughput (with & without S4 PyrLK)
    # ------------------------------------------------------------------
    print("\n=== [3] STEADY-STATE THROUGHPUT & GPU-ONLY KERNEL TIME ===", flush=True)
    print(f"{'Clip & Mode':<38} | {'Frames':>6} | {'NVDEC+GPU FPS':>13} | {'GPU-only ms/f':>13} | {'GPU-only FPS':>12}")
    print("-" * 96)
    bench_targets = [
        ("1080p 角色动画段1 (Full S1-S4)",      VIDEO_DIR / "角色动画段1.mp4",   True),
        ("1080p 角色动画段1 (S1-S3 only)",      VIDEO_DIR / "角色动画段1.mp4",   False),
        ("4K    慢速平滑1   (Full S1-S4)",      VIDEO_DIR / "慢速平滑1.mp4",     True),
        ("4K    慢速平滑1   (S1-S3 only)",      VIDEO_DIR / "慢速平滑1.mp4",     False),
        ("4K10b 密集小粒子1 (Full S1-S4)",      VIDEO_DIR / "密集小粒子段1.mp4", True),
        ("4K10b 密集小粒子1 (S1-S3 only)",      VIDEO_DIR / "密集小粒子段1.mp4", False),
    ]
    speed_out = []
    for label, p, run_s4 in bench_targets:
        if not p.is_file():
            continue
        # Pass 1: true zero-sync end-to-end throughput
        r_e2e = eng.analyze_video(p, run_s4=run_s4, measure_gpu_events=False)
        # Pass 2: CUDA event GPU-only kernel latency (on first 300 frames for speed)
        r_gpu = eng.analyze_video(p, run_s4=run_s4, measure_gpu_events=True, max_frames=300)
        gms = r_gpu["gpu_ms_per_frame"]
        gfps = 1000.0 / max(gms, 1e-6)
        print(f"{label:<38} | {r_e2e['n_frames']:6d} | {r_e2e['total_fps']:10.1f}fps | {gms:10.3f} ms | {gfps:9.1f}fps", flush=True)
        speed_out.append({
            "label": label, "n_frames": r_e2e["n_frames"],
            "e2e_fps": round(r_e2e["total_fps"], 1), "gpu_ms": round(gms, 3), "gpu_fps": round(gfps, 1),
        })

    (OUT_DIR / "b2_gpu_report.json").write_text(
        json.dumps({"sweep": sweep_out, "speed": speed_out}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved report to {OUT_DIR / 'b2_gpu_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
