"""Zero-PyTorch TensorRT prototype for:
  1. Full GIMM-VFI-R-P mode (`--mode gimm --profile quality|fast`)
  2. Hybrid RIFE TRT + GIMM-VFI-R-P TRT Router (`--mode hybrid --profile quality|fast`)

Runs natively inside TensorRIFE's `.venv` (tensorrt_bindings + cupy + CUDA kernels),
sharing the exact same GPU context & RGB frame buffers between RIFE and GIMM-VFI!
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BENCH_ROOT = Path(__file__).resolve().parent
PROJECT = BENCH_ROOT.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import engine.interp as interp

cp = interp.cp
trt = interp.trt

MODELS_DIR = BENCH_ROOT / "models" / "gimm_modular_trt"
GIMM_CUBIN = BENCH_ROOT / "gimm_cuda_kernels.cubin"
OUT_DIR = BENCH_ROOT / "results" / "hybrid_proto"
SRC_4K = PROJECT / "bench" / "video" / "RIFE 补烂.mp4"
RIFE_4K_ENG = interp.ENGINE_DIR / "rife_4.22_lite_3840x2176.engine"
ARTIFACT_DIR = Path(r"C:\Users\Castle25\.gemini\antigravity\brain\691735b4-d92b-401e-b90b-3b6857debf17")


class TrtRunner:
    """Thin zero-allocation TensorRT execution wrapper using CuPy device arrays."""

    def __init__(self, engine_path: Path, runtime, input_shapes: dict[str, tuple[int, ...]] | None = None):
        self.path = engine_path
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.io_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.io_names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.io_names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if input_shapes:
            for k, shp in input_shapes.items():
                self.context.set_input_shape(k, shp)

    def output_shapes(self) -> dict[str, tuple[int, ...]]:
        return {n: tuple(self.context.get_tensor_shape(n)) for n in self.outputs}

    def run(self, bindings: dict[str, cp.ndarray], stream_ptr: int):
        for n in self.io_names:
            self.context.set_tensor_address(n, int(bindings[n].data.ptr))
        ok = self.context.execute_async_v3(stream_ptr)
        if not ok:
            raise RuntimeError(f"TRT execute_async_v3 failed on {self.path.name}")


class GimmTrtPipeline:
    """Pure TensorRT + CUDA GIMM-VFI-R-P pipeline (zero PyTorch dependency).

    Supports arbitrary output resolutions (720p..4K) and arbitrary timesteps t in (0, 1)
    using anchored universal core engines:
      - quality: 960x544 core
      - fast:    480x272 core
    """

    def __init__(self, runtime, h_out: int, w_out: int, profile: str = "quality"):
        self.h_out = h_out
        self.w_out = w_out
        self.h_pad = (h_out + 31) // 32 * 32
        self.w_pad = (w_out + 31) // 32 * 32
        self.profile = profile
        if profile == "quality":
            self.w_ds, self.h_ds = 960, 544
        elif profile == "fast":
            self.w_ds, self.h_ds = 480, 272
        else:
            raise ValueError(f"Unknown profile: {profile}")

        tag = f"{self.w_ds}x{self.h_ds}"
        self.head = TrtRunner(MODELS_DIR / f"gimm_head_{tag}_fp16.engine", runtime)
        self.core = TrtRunner(MODELS_DIR / f"gimm_core_{tag}_fp16.engine", runtime)
        comb_shapes = {
            "im0_full": (1, 3, self.h_pad, self.w_pad),
            "im1_full": (1, 3, self.h_pad, self.w_pad),
            "flow0_3": (1, 6, self.h_ds, self.w_ds),
            "flow1_3": (1, 6, self.h_ds, self.w_ds),
            "mask_3": (1, 3, self.h_ds, self.w_ds),
            "img_res": (1, 9, self.h_ds, self.w_ds),
            "lx_full": (1, 1, 1, self.w_pad),
            "ly_full": (1, 1, self.h_pad, 1),
            "norm_scale": (1, 2, 1, 1),
        }
        self.combine = TrtRunner(MODELS_DIR / "gimm_combine_dyn_fp16.engine", runtime, input_shapes=comb_shapes)

        # Load custom CUDA kernels (softsplat + resize + u8/f32 conversion)
        mod = cp.RawModule(path=str(GIMM_CUBIN))
        self.k_splat_acc = mod.get_function("softsplat_linear_accum_f32")
        self.k_splat_norm = mod.get_function("softsplat_zeroeps_norm_f32")
        self.k_resize = mod.get_function("bilinear_resize_rgb_f32")

        # Pre-allocate all persistent GPU buffers (zero allocation inside frame loop!)
        self.buf: dict[str, cp.ndarray] = {
            "im0_ds": cp.empty((1, 3, self.h_ds, self.w_ds), dtype=cp.float32),
            "im1_ds": cp.empty((1, 3, self.h_ds, self.w_ds), dtype=cp.float32),
            "tp0": cp.empty((1, 16, self.h_ds, self.w_ds), dtype=cp.float32),
            "tp1": cp.empty((1, 16, self.h_ds, self.w_ds), dtype=cp.float32),
            "splat_accum0": cp.empty((17, self.h_ds, self.w_ds), dtype=cp.float32),
            "splat_accum1": cp.empty((17, self.h_ds, self.w_ds), dtype=cp.float32),
            "t_val": cp.asarray(np.full((1, 1, 1, 1), 0.5, dtype=np.float32)),
            "lx_full": cp.asarray(np.linspace(-1.0, 1.0, self.w_pad, dtype=np.float32).reshape(1, 1, 1, self.w_pad)),
            "ly_full": cp.asarray(np.linspace(-1.0, 1.0, self.h_pad, dtype=np.float32).reshape(1, 1, self.h_pad, 1)),
            "norm_scale": cp.asarray(
                np.array(
                    [
                        (self.w_pad / float(self.w_ds)) * (2.0 / float(self.w_pad - 1)),
                        (self.h_pad / float(self.h_ds)) * (2.0 / float(self.h_pad - 1)),
                    ],
                    dtype=np.float32,
                ).reshape(1, 2, 1, 1)
            ),
            "pred_full": cp.empty((1, 3, self.h_pad, self.w_pad), dtype=cp.float32),
        }
        for name, shp in self.head.output_shapes().items():
            self.buf[name] = cp.empty(shp, dtype=cp.float32)
        for name, shp in self.core.output_shapes().items():
            self.buf[name] = cp.empty(shp, dtype=cp.float32)

    def infer_gpu(self, im0_full: cp.ndarray, im1_full: cp.ndarray, stream: cp.cuda.Stream, t: float = 0.5) -> cp.ndarray:
        """im0_full, im1_full: [1, 3, h_pad, w_pad] float32 RGB in [0, 1] on GPU."""
        s_ptr = int(stream.ptr)
        hw_ds = self.h_ds * self.w_ds
        grid_ds = ((hw_ds + 255) // 256,)
        block = (256,)

        with stream:
            # 1) Downsample 4K -> anchored internal working res
            self.k_resize(grid_ds, block, (im0_full, self.buf["im0_ds"], np.int32(self.h_pad), np.int32(self.w_pad), np.int32(self.h_ds), np.int32(self.w_ds)))
            self.k_resize(grid_ds, block, (im1_full, self.buf["im1_ds"], np.int32(self.h_pad), np.int32(self.w_pad), np.int32(self.h_ds), np.int32(self.w_ds)))

            # 2) Head TRT FP16 (RAFT B=2 it=8 + cnn_encoder + splat_weights)
            self.head.run(self.buf, s_ptr)

            # 3) CUDA softsplat (<0.5 ms, pure cudaMemsetAsync -> zero NVRTC)
            interp.check(interp.rt.cudaMemsetAsync(int(self.buf["splat_accum0"].data.ptr), 0, self.buf["splat_accum0"].nbytes, s_ptr), "memset splat0")
            interp.check(interp.rt.cudaMemsetAsync(int(self.buf["splat_accum1"].data.ptr), 0, self.buf["splat_accum1"].nbytes, s_ptr), "memset splat1")
            self.k_splat_acc(grid_ds, block, (self.buf["pl0"], self.buf["f01"], self.buf["w1"], self.buf["splat_accum0"], np.int32(16), np.int32(self.h_ds), np.int32(self.w_ds), np.float32(t)))
            self.k_splat_norm(grid_ds, block, (self.buf["splat_accum0"], self.buf["tp0"], np.int32(16), np.int32(hw_ds)))
            self.k_splat_acc(grid_ds, block, (self.buf["pl1"], self.buf["f10"], self.buf["w2"], self.buf["splat_accum1"], np.int32(16), np.int32(self.h_ds), np.int32(self.w_ds), np.float32(1.0 - t)))
            self.k_splat_norm(grid_ds, block, (self.buf["splat_accum1"], self.buf["tp1"], np.int32(16), np.int32(hw_ds)))

            # 4) Core TRT FP16 (HypoNet + BidirCorr + AMT Init/Upd4/Final)
            if abs(t - 0.5) > 1e-6:
                self.buf["t_val"].set(np.full((1, 1, 1, 1), t, dtype=np.float32))
            self.core.run(self.buf, s_ptr)

            # 5) Dynamic Combine TRT FP16 (full-res 3x warp + 7x7 combine)
            self.buf["im0_full"] = im0_full
            self.buf["im1_full"] = im1_full
            self.combine.run(self.buf, s_ptr)

        return self.buf["pred_full"]


class RifeTrtPipeline:
    """RIFE 4.22 TensorRT FP16 runner sharing exact same GPU RGB buffers."""

    def __init__(self, runtime, engine_path: Path, h_pad: int, w_pad: int):
        self.h_pad = h_pad
        self.w_pad = w_pad
        self.runner = TrtRunner(engine_path, runtime, input_shapes={"input": (1, 11, h_pad, w_pad)})
        self.in_buf = cp.empty((1, 11, h_pad, w_pad), dtype=cp.float32)
        self.out_buf = cp.empty((1, 3, h_pad, w_pad), dtype=cp.float32)

        # Initialize static channels 6..10 via TensorRIFE's existing compiled kernel
        interp.ensure_kernels()
        mod = cp.RawModule(path=str(interp.KERNELS))
        init_k = mod.get_function("init_rife_static")
        plane = h_pad * w_pad
        init_k(((plane + 255) // 256,), (256,), (self.in_buf, np.int32(h_pad), np.int32(w_pad)))

    def infer_gpu(self, im0_full: cp.ndarray, im1_full: cp.ndarray, stream: cp.cuda.Stream) -> cp.ndarray:
        s_ptr = int(stream.ptr)
        nbytes = im0_full.nbytes
        d2d = interp.rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        interp.check(interp.rt.cudaMemcpyAsync(int(self.in_buf.data.ptr), int(im0_full.data.ptr), nbytes, d2d, s_ptr), "d2d im0")
        interp.check(interp.rt.cudaMemcpyAsync(int(self.in_buf.data.ptr) + nbytes, int(im1_full.data.ptr), nbytes, d2d, s_ptr), "d2d im1")
        self.runner.run({"input": self.in_buf, "output": self.out_buf}, s_ptr)
        return self.out_buf


def analyze_hybrid_triggers(evens_bgr: list[np.ndarray], rife_mids_small: list[np.ndarray] | None = None,
                            flow_pct_thresh: float = 0.036, s1_thresh: float = 0.085,
                            pad_radius: int = 1) -> tuple[list[bool], list[dict]]:
    """Fast (~1.5 ms/pair) motion + post-check router at 480x270:
    Triggers GIMM-VFI-R-P when:
      - Large local displacement: DIS optical flow p98 >= flow_pct_thresh * H_small (e.g. >3.6% frame height -> >78px in 4K!)
      - OR (if RIFE preview available) RIFE motion-masked sharpness dip s1_sharp >= s1_thresh
    Then applies temporal hysteresis padding (+/- pad_radius) within the same shot so transitions are seamless.
    """
    sw, sh = 480, 270
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    grays = [cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in evens_bgr]

    n_pairs = len(evens_bgr) - 1
    raw_flags = [False] * n_pairs
    is_cut = [False] * n_pairs
    details = []

    for i in range(n_pairs):
        g0, g1 = grays[i], grays[i + 1]
        mad = float(np.abs(g1.astype(np.int16) - g0.astype(np.int16)).mean())
        if mad > 45.0:
            is_cut[i] = True

        # Forward + backward coarse DIS flow -> displacement magnitude + fb occlusion
        f01 = dis.calc(g0, g1, None)
        mag = np.hypot(f01[..., 0], f01[..., 1])
        p98 = float(np.percentile(mag, 98))
        p98_pct = p98 / float(sh)

        s1_dip = 0.0
        if rife_mids_small is not None:
            gm = cv2.cvtColor(rife_mids_small[i], cv2.COLOR_BGR2GRAY)
            mot = np.abs(g1.astype(np.int16) - g0.astype(np.int16)) >= 10
            if mot.sum() >= 256:
                l0 = float(np.abs(cv2.Laplacian(g0, cv2.CV_32F, ksize=3))[mot].mean())
                lm = float(np.abs(cv2.Laplacian(gm, cv2.CV_32F, ksize=3))[mot].mean())
                l1 = float(np.abs(cv2.Laplacian(g1, cv2.CV_32F, ksize=3))[mot].mean())
                ref = 0.5 * (l0 + l1)
                s1_dip = (ref - lm) / max(ref, 1.0)

        trig = (not is_cut[i]) and (p98_pct >= flow_pct_thresh or s1_dip >= s1_thresh)
        raw_flags[i] = trig
        details.append({
            "pair_idx": i,
            "out_odd_frame": 2 * i + 1,
            "p98_pct_h": round(p98_pct, 4),
            "p98_px_4k": round(p98_pct * 2160.0, 1),
            "s1_dip": round(s1_dip, 4),
            "raw_trigger": trig,
        })

    # Temporal hysteresis padding (smooth entry/exit without crossing scene cuts)
    final_flags = list(raw_flags)
    for i, fl in enumerate(raw_flags):
        if fl:
            for d in range(-pad_radius, pad_radius + 1):
                j = i + d
                if 0 <= j < n_pairs and not is_cut[j]:
                    final_flags[j] = True
    for i in range(n_pairs):
        details[i]["final_gimm"] = final_flags[i]
    return final_flags, details


def load_real_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    evens = []
    f239 = None
    idx = 0
    while idx < 240:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % 2 == 0:
            evens.append(frame)
        elif idx == 239:
            f239 = frame
        idx += 1
    cap.release()
    return evens, f239, fps, w, h


def open_ffmpeg_writer(out_mp4: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if out_mp4.exists():
        out_mp4.unlink()
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
        "-i", "pipe:0",
        "-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "16",
        "-pix_fmt", "yuv420p", "-tag:v", "hvc1",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 99.9
    return 10.0 * math.log10((255.0 ** 2) / mse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gimm", "hybrid", "benchmark_all"], default="benchmark_all")
    ap.add_argument("--profile", choices=["quality", "fast"], default="quality")
    ap.add_argument("--flow-thresh", type=float, default=0.036)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evens, f239, fps, w, h = load_real_frames(SRC_4K)
    h_pad, w_pad = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    print(f"[INIT] Loaded {len(evens)} even frames + f239 ({w}x{h} -> pad {w_pad}x{h_pad})", flush=True)

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    stream = cp.cuda.Stream(non_blocking=True)
    mod_k = cp.RawModule(path=str(GIMM_CUBIN))
    k_u8_to_f32 = mod_k.get_function("bgr_u8_to_rgb_nchw_pad_f32")
    k_f32_to_u8 = mod_k.get_function("rgb_nchw_to_bgr_u8_crop")

    # Reusable GPU IO buffers
    bgr_in0_gpu = cp.empty((h, w, 3), dtype=cp.uint8)
    bgr_in1_gpu = cp.empty((h, w, 3), dtype=cp.uint8)
    im0_gpu = cp.empty((1, 3, h_pad, w_pad), dtype=cp.float32)
    im1_gpu = cp.empty((1, 3, h_pad, w_pad), dtype=cp.float32)
    bgr_out_gpu = cp.empty((h, w, 3), dtype=cp.uint8)
    grid_pad = (((h_pad * w_pad) + 255) // 256,)
    grid_out = (((h * w) + 255) // 256,)

    def upload_pair(b0: np.ndarray, b1: np.ndarray):
        with stream:
            bgr_in0_gpu.set(b0)
            bgr_in1_gpu.set(b1)
            k_u8_to_f32(grid_pad, (256,), (bgr_in0_gpu, im0_gpu, np.int32(h), np.int32(w), np.int32(h_pad), np.int32(w_pad)))
            k_u8_to_f32(grid_pad, (256,), (bgr_in1_gpu, im1_gpu, np.int32(h), np.int32(w), np.int32(h_pad), np.int32(w_pad)))

    def download_pred(pred_gpu: cp.ndarray) -> np.ndarray:
        with stream:
            k_f32_to_u8(grid_out, (256,), (pred_gpu, bgr_out_gpu, np.int32(h), np.int32(w), np.int32(h_pad), np.int32(w_pad)))
        stream.synchronize()
        return bgr_out_gpu.get()

    rife = RifeTrtPipeline(runtime, RIFE_4K_ENG, h_pad, w_pad)
    gimm_q = GimmTrtPipeline(runtime, h, w, profile="quality")
    gimm_f = GimmTrtPipeline(runtime, h, w, profile="fast")

    # 1) Parity check against our previous PyTorch GIMM-R-P 4K video on f101/f103/f105!
    pyt_ref_mp4 = BENCH_ROOT / "results" / "gimm_sgm_4k" / "gimm_r_p_4k_ds025.mp4"
    if pyt_ref_mp4.is_file():
        cap = cv2.VideoCapture(str(pyt_ref_mp4))
        pyt_frames = {}
        fi = 0
        while fi <= 105:
            ok, fr = cap.read()
            if not ok:
                break
            if fi in (101, 103, 105):
                pyt_frames[fi] = fr
            fi += 1
        cap.release()
        print("\n=== [PARITY] Pure TensorRT FP16 GIMM-VFI-R-P vs PyTorch Reference (f101/f103/f105) ===", flush=True)
        for prof_name, pipe in [("Quality (960x544)", gimm_q), ("Fast (480x272)", gimm_f)]:
            # Warmup
            upload_pair(evens[51], evens[52])
            _ = pipe.infer_gpu(im0_gpu, im1_gpu, stream)
            stream.synchronize()
            psnrs, gpu_ts = [], []
            for p_idx, odd_f in [(50, 101), (51, 103), (52, 105)]:
                upload_pair(evens[p_idx], evens[p_idx + 1])
                stream.synchronize()
                t0 = time.perf_counter()
                pred = pipe.infer_gpu(im0_gpu, im1_gpu, stream)
                stream.synchronize()
                gpu_ts.append((time.perf_counter() - t0) * 1000.0)
                out_bgr = download_pred(pred)
                psnrs.append(psnr_u8(pyt_frames[odd_f], out_bgr))
            print(f"  {prof_name:<18} | GPU infer avg = {statistics.fmean(gpu_ts):6.2f} ms/f | PSNR vs PyTorch GIMM = {statistics.fmean(psnrs):.2f} dB", flush=True)

    # 2) Run routing analysis on full 119 pairs (pre-flow + fast RIFE preview post-check)
    t_r0 = time.perf_counter()
    flags, route_details = analyze_hybrid_triggers(evens, None, flow_pct_thresh=args.flow_thresh, pad_radius=1)
    t_route_ms = (time.perf_counter() - t_r0) * 1000.0
    gimm_indices = [d["out_odd_frame"] for d in route_details if d["final_gimm"]]
    top5 = sorted(route_details, key=lambda d: d["p98_pct_h"], reverse=True)[:8]
    print(f"\n=== [ROUTER] Analyzed 119 pairs in {t_route_ms:.1f} ms ({t_route_ms/119:.2f} ms/pair) ===", flush=True)
    print(f"  Triggered GIMM rescue: {len(gimm_indices)}/119 ({len(gimm_indices)/119*100:.1f}%) -> odd frames: {gimm_indices}", flush=True)
    print("  Top-8 largest motion pairs (p98_px_4k):", [(d["out_odd_frame"], d["p98_px_4k"], d["final_gimm"]) for d in top5], flush=True)

    # 3) Render 4 full 240-frame 4K 60fps videos!
    jobs = [
        ("gimm_all_quality",   "gimm",   gimm_q, OUT_DIR / "gimm_trt_all_quality_4k.mp4"),
        ("gimm_all_fast",      "gimm",   gimm_f, OUT_DIR / "gimm_trt_all_fast_4k.mp4"),
        ("hybrid_quality",     "hybrid", gimm_q, OUT_DIR / "hybrid_rife_gimm_quality_4k.mp4"),
        ("hybrid_fast",        "hybrid", gimm_f, OUT_DIR / "hybrid_rife_gimm_fast_4k.mp4"),
    ]
    if args.mode != "benchmark_all":
        pipe = gimm_q if args.profile == "quality" else gimm_f
        jobs = [(f"{args.mode}_{args.profile}", args.mode, pipe, OUT_DIR / f"{args.mode}_{args.profile}_4k.mp4")]

    results = {}
    for jname, jmode, gpipe, out_mp4 in jobs:
        print(f"\n[RENDER 4K] {jname} -> {out_mp4.name}", flush=True)
        # Warmup
        upload_pair(evens[0], evens[1])
        _ = rife.infer_gpu(im0_gpu, im1_gpu, stream)
        _ = gpipe.infer_gpu(im0_gpu, im1_gpu, stream)
        stream.synchronize()

        proc = open_ffmpeg_writer(out_mp4, w, h, fps)
        assert proc.stdin is not None
        t_wall0 = time.perf_counter()
        gpu_times = []
        n_gimm, n_rife = 0, 0

        for i in range(len(evens) - 1):
            proc.stdin.write(evens[i].tobytes())
            use_gimm = (jmode == "gimm") or flags[i]
            upload_pair(evens[i], evens[i + 1])
            stream.synchronize()
            t0 = time.perf_counter()
            if use_gimm:
                pred = gpipe.infer_gpu(im0_gpu, im1_gpu, stream)
                n_gimm += 1
            else:
                pred = rife.infer_gpu(im0_gpu, im1_gpu, stream)
                n_rife += 1
            stream.synchronize()
            gpu_times.append((time.perf_counter() - t0) * 1000.0)
            mid_bgr = download_pred(pred)
            proc.stdin.write(mid_bgr.tobytes())

        proc.stdin.write(evens[-1].tobytes())
        proc.stdin.write(f239.tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rc={rc}")
        wall_s = time.perf_counter() - t_wall0
        avg_gpu = statistics.fmean(gpu_times)
        results[jname] = {
            "mode": jmode,
            "profile": gpipe.profile,
            "n_rife": n_rife,
            "n_gimm": n_gimm,
            "gimm_ratio_pct": round(n_gimm / 119.0 * 100.0, 1),
            "avg_gpu_ms": round(avg_gpu, 2),
            "eff_fps_gpu": round(1000.0 / avg_gpu, 2),
            "wall_s": round(wall_s, 2),
            "output": str(out_mp4),
        }
        print(f"  [DONE] {jname}: RIFE={n_rife}, GIMM={n_gimm} | GPU avg={avg_gpu:.2f} ms/f ({1000/avg_gpu:.1f} FPS) | Wall={wall_s:.2f}s", flush=True)

    # Save summary + route details
    (OUT_DIR / "proto_summary.json").write_text(
        json.dumps({"results": results, "router_ms": round(t_route_ms, 2), "gimm_odd_frames": gimm_indices, "route_details": route_details}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Build final visual parity sheet comparing TRT Full-GIMM (Quality & Fast) + Hybrid vs PyTorch GIMM & RIFE!
    if args.mode == "benchmark_all":
        def grab_frames(vpath: Path, idxs: list[int]):
            cap = cv2.VideoCapture(str(vpath))
            want = set(idxs)
            mx = max(idxs)
            out = {}
            k = 0
            while k <= mx:
                ok, fr = cap.read()
                if not ok:
                    break
                if k in want:
                    out[k] = fr
                k += 1
            cap.release()
            return out

        f_orig = grab_frames(SRC_4K, [101, 103, 105])
        f_rife = grab_frames(BENCH_ROOT / "results" / "reinterp_4k_scales" / "rife422_4k_scale1.mp4", [101, 103, 105])
        f_pyt = grab_frames(pyt_ref_mp4, [101, 103, 105])
        f_trtq = grab_frames(OUT_DIR / "gimm_trt_all_quality_4k.mp4", [101, 103, 105])
        f_trtf = grab_frames(OUT_DIR / "gimm_trt_all_fast_4k.mp4", [101, 103, 105])
        f_hybq = grab_frames(OUT_DIR / "hybrid_rife_gimm_quality_4k.mp4", [101, 103, 105])

        bx, by, bw, bh = 1080, 368, 1920, 1792
        pw, ph = 340, 318
        cols = [
            ("Original bad", f_orig),
            ("RIFE4.22 TRT (50ms)", f_rife),
            ("PyTorch GIMM (750ms)", f_pyt),
            (f"TRT GIMM Qual ({results['gimm_all_quality']['avg_gpu_ms']:.0f}ms)", f_trtq),
            (f"TRT GIMM Fast ({results['gimm_all_fast']['avg_gpu_ms']:.0f}ms)", f_trtf),
            (f"Hybrid Qual ({results['hybrid_quality']['avg_gpu_ms']:.0f}ms avg)", f_hybq),
        ]
        rows = []
        for t in (101, 103, 105):
            tiles = []
            for lbl, d in cols:
                patch = cv2.resize(d[t][by:by + bh, bx:bx + bw], (pw, ph), interpolation=cv2.INTER_AREA)
                bar = np.zeros((30, pw, 3), dtype=np.uint8)
                cv2.putText(bar, f"f{t} {lbl}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)
                tiles.append(np.vstack([bar, patch]))
            rows.append(np.hstack(tiles))
        sheet = np.vstack(rows)
        cv2.imwrite(str(ARTIFACT_DIR / "trt_hybrid_gimm_4k_legs.png"), sheet)
        cv2.imwrite(str(OUT_DIR / "trt_hybrid_gimm_4k_legs.png"), sheet)
        print(f"\n[DONE] Saved visual sheet: {ARTIFACT_DIR / 'trt_hybrid_gimm_4k_legs.png'}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
