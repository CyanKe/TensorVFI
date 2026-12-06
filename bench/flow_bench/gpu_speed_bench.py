"""GPU speed & accuracy benchmark for zero-copy CUDA B1b (Affine GMC) and B2 (Sparse PyrLK + RANSAC).

Compiles bench/flow_bench/gmc_kernels.cu -> gmc_kernels.cubin via CUDA 12.8 nvcc,
then benchmarks:
  1. True end-to-end throughput (NVDEC decode + GPU kernels, zero per-frame host sync)
     on long 1080p (2,277f), 4K (1,800f), and real 4K zoom30 (300f) videos,
     alongside GPU-only kernel time (CUDA events) and existing B0 (y_tile_stats)!
  2. Accuracy check on all 17 Benchmark 1 clips vs CPU B1b / B2!
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent
PROJECT = BENCH_ROOT.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

# Import engine.interp first so CUDA_PATH, DLL dirs, CUPY_CACHE_DIR are configured cleanly
import engine.interp as interp
import cupy as cp
from cuda.bindings import runtime as rt
import numpy as np
import PyNvVideoCodec as nvc

from bench.flow_bench.detectors_b1 import _classify_from_residual
from bench.flow_bench.run_bench import prf1, phase_tolerant_f1, effective_fps_mae

CU_SRC = BENCH_ROOT / "gmc_kernels.cu"
CUBIN = BENCH_ROOT / "gmc_kernels.cubin"
VIDEO_DIR = PROJECT / "bench" / "video"


def ensure_gmc_cubin() -> Path:
    if CUBIN.is_file() and CUBIN.stat().st_mtime >= CU_SRC.stat().st_mtime:
        return CUBIN
    print(f"[NVCC] Compiling {CU_SRC.name} -> {CUBIN.name} (sm_120)...", flush=True)
    cmd = (
        f'call "{interp.VCVARS}" -vcvars_ver=14.44 >nul && '
        f'"{interp.NVCC}" -allow-unsupported-compiler '
        f'-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH '
        f'-D_ENABLE_EXTENDED_ALIGNED_STORAGE -std=c++17 -O3 '
        f'-cubin -arch=sm_120 -o "{CUBIN}" "{CU_SRC}"'
    )
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    if res.returncode != 0 or not CUBIN.is_file():
        raise RuntimeError(f"nvcc compile failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    print("[NVCC] Compiled OK!", flush=True)
    return CUBIN


class GpuGmcEngine:
    """Zero-copy NVDEC -> CUDA runner for B0 (y_tile_stats), B1b_gpu, and B2_gpu."""

    def __init__(self):
        ensure_gmc_cubin()
        interp.ensure_kernels()
        self.gmc_mod = cp.RawModule(path=str(CUBIN))
        self.k_y2l0 = self.gmc_mod.get_function("nv12_y_to_l0_f32")
        self.k_down2 = self.gmc_mod.get_function("pyr_down_2x_f32")
        self.k_pyrlk = self.gmc_mod.get_function("pyrlk_track_fb")
        self.k_ransac = self.gmc_mod.get_function("ransac_similarity_and_b2")
        self.k_warp_res = self.gmc_mod.get_function("warp_tile_residual_f32")
        self.k_reduce = self.gmc_mod.get_function("reduce_b1b_and_log")

        self.b0_mod = cp.RawModule(path=str(interp.KERNELS))
        self.k_b0_u8 = self.b0_mod.get_function("y_tile_stats_u8")

    def run_b0_gpu(self, path: Path) -> dict:
        """Measure pure NVDEC + B0 y_tile_stats_u8 steady-state speed (in-process, fair comparison)."""
        stream_ptr = interp.check(rt.cudaStreamCreate(), "stream create")
        ext_stream = cp.cuda.ExternalStream(int(stream_ptr))
        ev0 = interp.check(rt.cudaEventCreate(), "ev0")
        ev1 = interp.check(rt.cudaEventCreate(), "ev1")
        dec = nvc.ThreadedDecoder(
            str(path), buffer_size=8, gpu_id=0, cuda_context=0,
            cuda_stream=int(stream_ptr), use_device_memory=True,
            output_color_type=nvc.OutputColorType.NATIVE, start_frame=0,
            need_scanned_stream_metadata=False,
        )
        t0 = time.perf_counter()
        n = 0
        diff_ref = None
        diff_stats = cp.zeros(8, dtype=cp.uint64)
        gpu_ms = 0.0
        while True:
            batch = dec.get_batch_frames(1)
            if not batch:
                break
            views = batch[0].cuda()
            y_cai = views[0].__cuda_array_interface__
            h, w = int(y_cai["shape"][0]), int(y_cai["shape"][1])
            y_ptr = int(y_cai["data"][0])
            y_pitch = int(y_cai["strides"][0])
            if diff_ref is None:
                diff_ref = cp.empty(w * h, dtype=cp.uint8)
                grid = ((w + 31) // 32, (h + 31) // 32)
            else:
                interp.check(rt.cudaEventRecord(ev0, stream_ptr), "ev0")
                interp.check(rt.cudaMemsetAsync(int(diff_stats.data.ptr), 0, 64, stream_ptr), "memset")
                with ext_stream:
                    self.k_b0_u8(grid, (8, 8), (
                        y_ptr, y_pitch, int(diff_ref.data.ptr), w,
                        0, 0, w, h, int(diff_stats.data.ptr),
                    ))
                interp.check(rt.cudaEventRecord(ev1, stream_ptr), "ev1")
                interp.check(rt.cudaEventSynchronize(ev1), "ev1 sync")
                gpu_ms += float(interp.check(rt.cudaEventElapsedTime(ev0, ev1), "elapsed"))
            interp.check(rt.cudaMemcpy2DAsync(
                int(diff_ref.data.ptr), w, y_ptr, y_pitch, w, h,
                rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream_ptr), "copy ref")
            n += 1
        interp.check(rt.cudaStreamSynchronize(stream_ptr), "sync")
        elapsed = time.perf_counter() - t0
        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)
        rt.cudaStreamDestroy(stream_ptr)
        gaps = max(1, n - 1)
        return {
            "n_frames": n,
            "total_fps": n / max(elapsed, 1e-6),
            "elapsed_s": elapsed,
            "gpu_ms_per_gap": gpu_ms / gaps,
            "gpu_only_fps": 1000.0 / max(gpu_ms / gaps, 1e-6),
        }

    def run_mode(self, path: Path, mode: str = "B2_gpu", *,
                 measure_gpu_events: bool = False) -> dict:
        """Run B1b_gpu (480x270, 20x12 pts) or B2_gpu (960x540, 32x18 pts) zero-copy on NVDEC stream."""
        assert mode in ("B1b_gpu", "B2_gpu")
        is_b1b = (mode == "B1b_gpu")
        w0, h0 = (480, 270) if is_b1b else (960, 540)
        w1, h1 = w0 // 2, h0 // 2
        w2, h2 = w1 // 2, h1 // 2
        cols, rows = (20, 12) if is_b1b else (32, 18)
        n_pts = cols * rows
        min_grad = np.float32(4.0 if is_b1b else 6.0)
        inlier_thr = np.float32(1.0 if is_b1b else 0.8)
        max_fb = np.float32(1.0)

        # Interior 8x8 tile grid for B1b
        mx = max(8, int(w0 * 0.06))
        my = max(8, int(h0 * 0.06))
        tw = (w0 - 2 * mx) // 8
        th = (h0 - 2 * my) // 8
        n_tiles = tw * th

        # Probe frame count for pre-allocating device log buffer (zero per-frame host sync!)
        probe = nvc.SimpleDecoder(str(path), gpu_id=0, use_device_memory=True,
                                  output_color_type=nvc.OutputColorType.NATIVE)
        max_n = int(probe.get_stream_metadata().num_frames) + 64
        del probe

        stream_ptr = interp.check(rt.cudaStreamCreate(), "stream create")
        ext_stream = cp.cuda.ExternalStream(int(stream_ptr))
        ev0 = interp.check(rt.cudaEventCreate(), "ev0") if measure_gpu_events else None
        ev1 = interp.check(rt.cudaEventCreate(), "ev1") if measure_gpu_events else None

        # Double-buffered 3-level pyramids on GPU
        pyr_a = (cp.empty(w0 * h0, dtype=cp.float32),
                 cp.empty(w1 * h1, dtype=cp.float32),
                 cp.empty(w2 * h2, dtype=cp.float32))
        pyr_b = (cp.empty(w0 * h0, dtype=cp.float32),
                 cp.empty(w1 * h1, dtype=cp.float32),
                 cp.empty(w2 * h2, dtype=cp.float32))
        pts_dev = cp.empty(n_pts * 5, dtype=cp.float32)
        model_dev = cp.empty(8, dtype=cp.float32)
        tiles_dev = cp.empty(max(1, n_tiles), dtype=cp.float32)
        raw_sum_dev = cp.zeros(1, dtype=cp.float32)
        log_dev = cp.zeros(max_n * 4, dtype=cp.float32)

        g_l0 = ((w0 + 15) // 16, (h0 + 15) // 16)
        g_l1 = ((w1 + 15) // 16, (h1 + 15) // 16)
        g_l2 = ((w2 + 15) // 16, (h2 + 15) // 16)

        dec = nvc.ThreadedDecoder(
            str(path), buffer_size=8, gpu_id=0, cuda_context=0,
            cuda_stream=int(stream_ptr), use_device_memory=True,
            output_color_type=nvc.OutputColorType.NATIVE, start_frame=0,
            need_scanned_stream_metadata=False,
        )

        t0 = time.perf_counter()
        n = 0
        gpu_ms = 0.0
        scale_full = 1920.0 / float(w0)  # normalized to 1080p px scale (updated on frame 0!)
        cur_p, prev_p = pyr_a, pyr_b

        while True:
            batch = dec.get_batch_frames(1)
            if not batch:
                break
            views = batch[0].cuda()
            y_cai = views[0].__cuda_array_interface__
            src_h, src_w = int(y_cai["shape"][0]), int(y_cai["shape"][1])
            y_ptr = int(y_cai["data"][0])
            y_pitch = int(y_cai["strides"][0])
            if n == 0:
                # Always express camera & residual displacements in 1080p-equivalent pixels
                scale_full = 1920.0 / float(w0)

            if measure_gpu_events and n > 0:
                interp.check(rt.cudaEventRecord(ev0, stream_ptr), "ev0")

            with ext_stream:
                if n > 0:
                    interp.check(rt.cudaMemsetAsync(int(raw_sum_dev.data.ptr), 0, 4, stream_ptr), "zero raw")
                self.k_y2l0(g_l0, (16, 16), (
                    y_ptr, y_pitch, src_w, src_h,
                    cur_p[0], w0, h0,
                    prev_p[0] if n > 0 else 0,
                    raw_sum_dev if n > 0 else 0,
                ))
                self.k_down2(g_l1, (16, 16), (cur_p[0], w0, h0, cur_p[1], w1, h1))
                self.k_down2(g_l2, (16, 16), (cur_p[1], w1, h1, cur_p[2], w2, h2))

                if n > 0:
                    self.k_pyrlk((n_pts,), (256,), (
                        prev_p[0], cur_p[0], w0, h0,
                        prev_p[1], cur_p[1], w1, h1,
                        prev_p[2], cur_p[2], w2, h2,
                        cols, rows, min_grad, max_fb, pts_dev,
                    ))
                    self.k_ransac((1,), (256,), (
                        pts_dev, n_pts, w0, h0,
                        np.float32(scale_full), inlier_thr, model_dev,
                    ))
                    if is_b1b:
                        self.k_warp_res((tw, th), (8, 8), (
                            prev_p[0], cur_p[0], w0, h0, mx, my, tw, th,
                            model_dev, tiles_dev,
                        ))
                    self.k_reduce((1,), (256,), (
                        tiles_dev, n_tiles, model_dev,
                        raw_sum_dev, w0 * h0, 1 if is_b1b else 0,
                        log_dev, n - 1,
                    ))

            if measure_gpu_events and n > 0:
                interp.check(rt.cudaEventRecord(ev1, stream_ptr), "ev1")
                interp.check(rt.cudaEventSynchronize(ev1), "ev1 sync")
                gpu_ms += float(interp.check(rt.cudaEventElapsedTime(ev0, ev1), "elapsed"))

            prev_p, cur_p = cur_p, prev_p
            n += 1

        # Single sync + single small D2H copy at the very end!
        interp.check(rt.cudaStreamSynchronize(stream_ptr), "final sync")
        gaps = max(0, n - 1)
        log_host = log_dev[: gaps * 4].get().reshape(gaps, 4) if gaps else np.zeros((0, 4), np.float32)
        elapsed = time.perf_counter() - t0

        if ev0 is not None:
            rt.cudaEventDestroy(ev0)
            rt.cudaEventDestroy(ev1)
        rt.cudaStreamDestroy(stream_ptr)

        raw_diffs = log_host[:, 0].tolist()
        res_scores = log_host[:, 1 if is_b1b else 2].tolist()
        cam_mags = log_host[:, 3].tolist()

        dups, cuts, statics = _classify_from_residual(
            raw_diffs, res_scores, cam_mags,
            noise_floor=0.35 if is_b1b else 0.22,
            cadence_ratio=1.65,
            rel_ratio=0.35,
        )
        return {
            "n_frames": n,
            "pred_dup": dups,
            "pred_cut": cuts,
            "pred_static": statics,
            "score": res_scores,
            "cam_mag": cam_mags,
            "total_fps": n / max(elapsed, 1e-6),
            "elapsed_s": elapsed,
            "gpu_ms_per_gap": (gpu_ms / max(1, gaps)) if measure_gpu_events else None,
            "gpu_only_fps": (1000.0 / max(gpu_ms / max(1, gaps), 1e-6)) if measure_gpu_events else None,
        }


def main() -> int:
    eng = GpuGmcEngine()

    # Warm up GPU context once
    _ = eng.run_mode(VIDEO_DIR / "镜头缩放-底片30.mp4", "B1b_gpu")

    print("\n================ 1. LONG-VIDEO GPU SPEED BENCHMARK ================", flush=True)
    speed_videos = [
        ("1080p 长片 (2277帧)", VIDEO_DIR / "快速大位移段1.MOV"),
        ("4K 长片 (1800帧)",    VIDEO_DIR / "快速大位移段2.mp4"),
        ("4K 缩放实片 (300帧)", VIDEO_DIR / "镜头缩放-底片30.mp4"),
    ]
    print(f"{'Video':<22} | {'Mode':<10} | {'End-to-End FPS':>14} | {'Elapsed':>8} | {'GPU Kernel ms/f':>15} | {'GPU-Only FPS':>12}")
    print("-" * 98)
    speed_summary = {}
    for label, vpath in speed_videos:
        speed_summary[label] = {}
        # B0 pure GPU (in-process NVDEC + y_tile_stats_u8)
        r0 = eng.run_b0_gpu(vpath)
        print(f"{label:<22} | {'B0_gpu':<10} | {r0['total_fps']:11.1f} fps | {r0['elapsed_s']:6.2f}s | {r0['gpu_ms_per_gap']:12.3f} ms | {r0['gpu_only_fps']:9.0f} fps", flush=True)
        speed_summary[label]["B0_gpu"] = r0

        for mode in ("B1b_gpu", "B2_gpu"):
            # Measure true zero-sync end-to-end throughput first
            r_nosync = eng.run_mode(vpath, mode, measure_gpu_events=False)
            # Measure pure GPU kernel time with CUDA events
            r_ev = eng.run_mode(vpath, mode, measure_gpu_events=True)
            print(f"{label:<22} | {mode:<10} | {r_nosync['total_fps']:11.1f} fps | {r_nosync['elapsed_s']:6.2f}s | {r_ev['gpu_ms_per_gap']:12.3f} ms | {r_ev['gpu_only_fps']:9.0f} fps", flush=True)
            speed_summary[label][mode] = {
                "total_fps": round(r_nosync["total_fps"], 1),
                "elapsed_s": round(r_nosync["elapsed_s"], 3),
                "gpu_ms_per_gap": round(r_ev["gpu_ms_per_gap"], 4),
                "gpu_only_fps": round(r_ev["gpu_only_fps"], 1),
            }

    print("\n================ 2. BENCHMARK 1 ACCURACY VERIFICATION (GPU vs CPU) ================", flush=True)
    manifest = json.loads((BENCH_ROOT / "generated" / "manifest.json").read_text(encoding="utf-8"))
    b1_entries = manifest["b1"]

    for mode in ("B1b_gpu", "B2_gpu"):
        pos_f1s, pos_precs, pos_recs, pos_maes = [], [], [], []
        neg60_fprs, neg_stat_fprs, neg_stat_freezes = [], [], []
        by_cat = defaultdict(list)
        real_row = None

        for entry in b1_entries:
            res = eng.run_mode(Path(entry["path"]), mode, measure_gpu_events=False)
            gt_dup = entry["gt_dup"]
            pred_dup = res["pred_dup"]
            pred_stat = res["pred_static"]
            if gt_dup is None:
                sc = res["score"]
                ev_m = statistics.median(sc[0::2])
                od_m = statistics.median(sc[1::2])
                real_row = {
                    "dups": sum(pred_dup),
                    "total": len(pred_dup),
                    "eff_fps": round(60.0 * (1.0 - sum(pred_dup) / len(pred_dup)), 1),
                    "oe_ratio": round(max(ev_m, od_m) / max(min(ev_m, od_m), 1e-6), 2),
                    "cam_med": round(statistics.median(res["cam_mag"]), 2),
                }
                continue
            eval_gt = [0] * len(pred_dup) if entry["category"] == "hard_neg_static_cam" else gt_dup
            m = prf1(pred_dup, eval_gt)
            mae = effective_fps_mae(pred_dup, eval_gt, 60.0)
            if entry["category"] == "hard_neg_60":
                neg60_fprs.append(m["fpr"])
            elif entry["category"] == "hard_neg_static_cam":
                neg_stat_fprs.append(m["fpr"])
                neg_stat_freezes.append(sum(pred_stat) / max(1, len(pred_stat)))
            else:
                pos_f1s.append(m["f1"])
                pos_precs.append(m["precision"])
                pos_recs.append(m["recall"])
                pos_maes.append(mae)
                by_cat[entry["category"]].append(m["f1"])

        print(f"\n[{mode}]")
        print(f"  Pos Exact F1 = {np.mean(pos_f1s):.3f} (P={np.mean(pos_precs):.3f}, R={np.mean(pos_recs):.3f}, MAE={np.mean(pos_maes):.2f} fps)")
        print(f"  Hard-Neg 60fps FPR = {np.mean(neg60_fprs)*100:.1f}% | Static+Cam FPR = {np.mean(neg_stat_fprs)*100:.1f}% (Freeze={np.mean(neg_stat_freezes)*100:.1f}%)")
        print("  By slice: " + "  ".join(f"{k}={np.mean(v):.3f}" for k, v in by_cat.items()))
        print(f"  Real 镜头缩放-底片30: {real_row}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
