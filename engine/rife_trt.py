"""零 PyTorch 依赖的全动态拆分 RIFE 纯 TensorRT FP16 推理管线。

核心优化：
1. 动态图拆分 + 死通道裁剪：将任意 RIFE 模型（4.17_lite / 4.22_lite / 4.26_heavy）按
   `encode + block0..blockN` 拆分为纯卷积动态 ONNX 子图，彻底消除 TRT 内部 GridSample/Resize/
   Cast/Concat 及 4K 过度全分辨率 Warp，并裁剪末级 ConvTranspose 死输出通道；
2. 双 Profile 全动态 FP16-I/O 引擎：每个模型仅需 1 组动态引擎（Profile 0 横屏/方形，
   Profile 1 竖屏），原生覆盖 16:9 / 9:16 / 21:9 / 任意比例与分辨率，零按分辨率重复构建；
3. 连续光流缩放（rife_scale）：支持 `'auto'`（<=2K 取 1.0，4K+ 取 0.5）或任意 `(0.25..1.0]`，
   通过独立 `(flow_mul_x, flow_mul_y)` 消除任意比例下的坐标漂移；
4. 跨帧 encode 特征复用：连续帧对 `(i-1, i) -> (i, i+1)` 命中时复用已编码特征与 FP16 帧，
   每帧对仅执行 1 次 `encode`，并在转场/静止跳过/跨模型切换时严格失效；
5. 原生兼容 DRBA 逐像素 `t_map`（`t_map_ptr == 0` 时零额外开销）。
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from tensorrife.adapters import rife as rife_adapter

# Profile 0（横屏 / 方形）基准全分辨率三点；Profile 1（竖屏）为其严格转置
_LAND_BASE_MIN = (128, 128)
_LAND_BASE_OPT = (1088, 1920)
_LAND_BASE_MAX = (2304, 4096)


def _extract_sub_onnx(
    src_model,
    nodes,
    in_name: str,
    in_ch: int,
    out_name: str,
    out_ch: int,
    save_path: Path,
    init_overrides: dict | None = None,
) -> Path:
    import onnx
    from onnx import TensorProto, helper

    all_inits = {x.name: x for x in src_model.graph.initializer}
    if init_overrides:
        all_inits.update(init_overrides)

    used_inits = []
    seen = set()
    for node in nodes:
        for inp in node.input:
            if inp in all_inits and inp not in seen:
                used_inits.append(all_inits[inp])
                seen.add(inp)

    inp_vi = helper.make_tensor_value_info(in_name, TensorProto.FLOAT, [1, in_ch, 'H', 'W'])
    out_vi = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, out_ch, 'H', 'W'])
    graph = helper.make_graph(nodes, save_path.stem, [inp_vi], [out_vi], initializer=used_inits)
    sub = helper.make_model(graph, opset_imports=src_model.opset_import)
    sub.ir_version = src_model.ir_version
    onnx.checker.check_model(sub)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(sub, str(save_path))
    return save_path


def split_rife_onnx(
    src_onnx: Path,
    model_name: str,
    out_dir: Path,
    *,
    force: bool = False,
) -> dict[str, Path]:
    """按节点名称将完整 RIFE ONNX 拆分为 encode + block0..blockN 动态纯卷积子图。"""
    spec = rife_adapter.spec_for(model_name)
    out_paths = rife_adapter.split_onnx_paths(spec.name, out_dir)
    if not force and all(p.is_file() and p.stat().st_size > 1024 for p in out_paths.values()):
        return out_paths

    import onnx
    from onnx import numpy_helper

    src_path = Path(src_onnx)
    if not src_path.is_file():
        raise FileNotFoundError(f'RIFE 源 ONNX 不存在：{src_path}')

    model = onnx.load(str(src_path))
    nodes = list(model.graph.node)
    init_arrays = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}

    # 1) encode 子图：所有 /encode/ 节点
    enc_nodes = [n for n in nodes if n.name.startswith('/encode/')]
    if not enc_nodes:
        raise RuntimeError(f'无法在 {src_path.name} 中定位 /encode/ 子图节点')
    _extract_sub_onnx(
        model,
        enc_nodes,
        enc_nodes[0].input[0],
        3,
        enc_nodes[-1].output[0],
        spec.c_enc,
        out_paths['enc'],
    )

    # 2) block0..block{N-1} 子图：从 /block{k}/conv0/ 起至 /block{k}/lastconv/.../DepthToSpace 止
    for k in range(spec.n_blocks):
        prefix_start = f'/block{k}/conv0/'
        prefix_block = f'/block{k}/'
        start_idx = next((i for i, n in enumerate(nodes) if n.name.startswith(prefix_start)), None)
        end_idx = next(
            (i for i, n in enumerate(nodes)
             if n.name.startswith(prefix_block) and n.op_type == 'DepthToSpace'),
            None,
        )
        if start_idx is None or end_idx is None or end_idx < start_idx:
            raise RuntimeError(f'无法在 {src_path.name} 中定位 block{k} 纯卷积子图范围')
        sub_nodes = nodes[start_idx:end_idx + 1]

        overrides = None
        if spec.should_prune_block(k):
            # DepthToSpace(blocksize=2, mode='CRD'): 输出通道 c 对应 ConvTranspose 通道 [4c..4c+3]
            # 仅保留前 5 通道（df[4] + mask[1]）= 裁剪 lastconv.0 输出至前 20 通道
            conv_t = next(
                (n for n in reversed(sub_nodes) if n.op_type == 'ConvTranspose'),
                None,
            )
            if conv_t is None or len(conv_t.input) < 3:
                raise RuntimeError(f'block{k} 缺少可裁剪的末级 ConvTranspose 节点')
            w_name, b_name = conv_t.input[1], conv_t.input[2]
            w_arr = init_arrays[w_name]
            b_arr = init_arrays[b_name]
            if w_arr.shape[1] < 20 or b_arr.shape[0] < 20:
                raise RuntimeError(f'block{k} lastconv 通道数异常：{w_arr.shape}')
            overrides = {
                w_name: numpy_helper.from_array(w_arr[:, :20, :, :].copy(), w_name),
                b_name: numpy_helper.from_array(b_arr[:20].copy(), b_name),
            }

        _extract_sub_onnx(
            model,
            sub_nodes,
            sub_nodes[0].input[0],
            spec.block_in_channels(k),
            sub_nodes[-1].output[0],
            spec.block_out_channels(k),
            out_paths[f'b{k}'],
            init_overrides=overrides,
        )

    return out_paths


def _role_profile_hw(spec: rife_adapter.RifeSpec, role: str) -> tuple[int, tuple[int, int], tuple[int, int], tuple[int, int]]:
    """返回该子图的 (in_ch, land_min_hw, land_opt_hw, land_max_hw)。"""
    if role == 'enc':
        return 3, _LAND_BASE_MIN, _LAND_BASE_OPT, _LAND_BASE_MAX
    idx = int(role[1:])
    div = spec.scales[idx]
    l_min = (_LAND_BASE_MIN[0] // div, _LAND_BASE_MIN[1] // div)
    l_opt = (_LAND_BASE_OPT[0] // div, _LAND_BASE_OPT[1] // div)
    l_max = (_LAND_BASE_MAX[0] // div, _LAND_BASE_MAX[1] // div)
    return spec.block_in_channels(idx), l_min, l_opt, l_max


def _build_rife_sub_engine(
    spec: rife_adapter.RifeSpec,
    role: str,
    onnx_path: Path,
    out_path: Path,
    timing_cache: Path,
) -> Path:
    """用 tensorrt_bindings 构建单份双 Profile（横屏 + 竖屏）FP16-I/O 动态 RIFE 引擎。"""
    import tensorrt_bindings as trt

    in_ch, l_min, l_opt, l_max = _role_profile_hw(spec, role)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f'RIFE ONNX 解析失败（{onnx_path.name}）：\n{errs}')

    inp = network.get_input(0)
    inp.dtype = trt.float16
    out = network.get_output(0)
    out.dtype = trt.float16

    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.builder_optimization_level = 3
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    tc_bytes = timing_cache.read_bytes() if timing_cache.is_file() else b''
    cfg.set_timing_cache(cfg.create_timing_cache(tc_bytes), ignore_mismatch=False)

    # Profile 0：横屏 / 方形（H <= W）
    p0 = builder.create_optimization_profile()
    p0.set_shape(
        inp.name,
        (1, in_ch, l_min[0], l_min[1]),
        (1, in_ch, l_opt[0], l_opt[1]),
        (1, in_ch, l_max[0], l_max[1]),
    )
    cfg.add_optimization_profile(p0)

    # Profile 1：竖屏（H > W，严格转置）
    p1 = builder.create_optimization_profile()
    p1.set_shape(
        inp.name,
        (1, in_ch, l_min[1], l_min[0]),
        (1, in_ch, l_opt[1], l_opt[0]),
        (1, in_ch, l_max[1], l_max[0]),
    )
    cfg.add_optimization_profile(p1)

    print(f'[RIFE] Building dynamic TRT FP16 engine: {out_path.name}', flush=True)
    started = time.perf_counter()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError(f'RIFE TensorRT 引擎构建失败：{out_path.name}')
    wall = time.perf_counter() - started

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(plan))
    try:
        timing_cache.write_bytes(bytes(cfg.get_timing_cache().serialize()))
        (out_path.parent / (out_path.name + '.build.time')).write_text(
            json.dumps(
                {'model': spec.name, 'role': role, 'dynamic': True, 'wall_seconds': round(wall, 2)},
                ensure_ascii=False,
            ),
            encoding='utf-8',
        )
    except OSError:
        pass
    return out_path


def ensure_rife_engines(
    model_name: str,
    src_onnx: Path,
    *,
    engine_dir: Path,
) -> dict[str, Path]:
    """确保指定 RIFE 模型的全部双 Profile 动态 FP16 引擎已就绪。"""
    spec = rife_adapter.spec_for(model_name)
    eng_paths = rife_adapter.engine_paths(spec.name, engine_dir)
    if all(p.is_file() and p.stat().st_size > 1024 for p in eng_paths.values()):
        return eng_paths

    engine_dir.mkdir(parents=True, exist_ok=True)
    split_dir = engine_dir / 'rife_split'
    split_paths = split_rife_onnx(src_onnx, spec.name, split_dir)
    timing_cache = engine_dir / '_timing.cache'

    for role in spec.roles:
        dst = eng_paths[role]
        if dst.is_file() and dst.stat().st_size > 1024:
            continue
        _build_rife_sub_engine(spec, role, split_paths[role], dst, timing_cache)
    return eng_paths


class _DualProfileRunner:
    """支持横/竖屏双 Profile 与共享动态工作区的零分配 TensorRT 执行器。"""

    def __init__(self, engine_path: Path, runtime):
        self.path = engine_path
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Failed to deserialize RIFE TRT engine: {engine_path}')
        if hasattr(self.engine, 'create_execution_context_without_device_memory'):
            self.context = self.engine.create_execution_context_without_device_memory()
            self.uses_shared_scratch = True
        else:
            self.context = self.engine.create_execution_context()
            self.uses_shared_scratch = False
        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.scratch_bytes = 0

    def configure(self, in_shape: tuple[int, int, int, int], stream_ptr: int) -> None:
        prof_idx = 1 if in_shape[2] > in_shape[3] else 0
        self.context.set_optimization_profile_async(prof_idx, int(stream_ptr))
        if not self.context.set_input_shape(self.in_name, in_shape):
            raise RuntimeError(f'RIFE TRT set_input_shape failed on {self.path.name}: {in_shape}')
        self.scratch_bytes = (
            int(self.context.update_device_memory_size_for_shapes())
            if self.uses_shared_scratch else 0
        )

    def bind_scratch(self, ptr: int, nbytes: int) -> None:
        if self.uses_shared_scratch and self.scratch_bytes > 0:
            self.context.set_device_memory(int(ptr), int(nbytes))

    def run(self, in_ptr: int, out_ptr: int, stream_ptr: int) -> None:
        self.context.set_tensor_address(self.in_name, int(in_ptr))
        self.context.set_tensor_address(self.out_name, int(out_ptr))
        if not self.context.execute_async_v3(stream_handle=int(stream_ptr)):
            raise RuntimeError(f'RIFE TRT execute_async_v3 failed on {self.path.name}')


class RifeTrtPipeline:
    """全动态拆分 RIFE 纯 TensorRT FP16 + 融合 CUDA 核推理管线。"""

    def __init__(
        self,
        runtime,
        cp_mod,
        rt_mod,
        check_fn,
        kernel_module,
        *,
        model_name: str,
        h_pad: int,
        w_pad: int,
        engine_paths: dict[str, Path],
        rife_scale: str | float = 'auto',
        stream_ptr: int = 0,
    ):
        self._cp = cp_mod
        self._rt = rt_mod
        self._check = check_fn
        self.spec = rife_adapter.spec_for(model_name)
        self.model_name = self.spec.name
        self.h_pad = int(h_pad)
        self.w_pad = int(w_pad)
        self.scale_setting = rife_adapter.normalize_rife_scale(rife_scale)
        self.w_f, self.h_f = rife_adapter.compute_rife_work_dims(
            self.w_pad, self.h_pad, self.scale_setting, self.model_name,
        )
        self.is_scaled = (self.w_f != self.w_pad) or (self.h_f != self.h_pad)
        self.flow_mul_x = np.float32(float(self.w_pad) / float(self.w_f))
        self.flow_mul_y = np.float32(float(self.h_pad) / float(self.h_f))

        # 加载 4 个融合 FP16 CUDA 核
        self._k_resize_f16 = kernel_module.get_function('rgb_f32_resize_f16')
        self._k_pack_b0 = kernel_module.get_function('rife_pack_b0_f16')
        self._k_warp_pack = kernel_module.get_function('rife_warp_pack_f16')
        self._k_final_blend = kernel_module.get_function('rife_final_warp_blend_f16')

        # 反序列化并配置全部子引擎（共享 1 块动态工作区）
        self._r_enc = _DualProfileRunner(engine_paths['enc'], runtime)
        self._r_blocks = [
            _DualProfileRunner(engine_paths[f'b{i}'], runtime)
            for i in range(self.spec.n_blocks)
        ]
        self._r_enc.configure((1, 3, self.h_f, self.w_f), stream_ptr)
        for k, runner in enumerate(self._r_blocks):
            div = self.spec.scales[k]
            runner.configure(
                (1, self.spec.block_in_channels(k), self.h_f // div, self.w_f // div),
                stream_ptr,
            )

        all_runners = [self._r_enc] + self._r_blocks
        max_scratch = max((r.scratch_bytes for r in all_runners), default=0)
        self._scratch = cp_mod.empty((max(1, max_scratch),), dtype=cp_mod.uint8)
        if max_scratch > 0:
            sc_ptr = int(self._scratch.data.ptr)
            for r in all_runners:
                r.bind_scratch(sc_ptr, max_scratch)

        # 预分配全部 FP16 中间显存（零运行期分配、零 NVRTC）
        self._img0_full = cp_mod.empty((3, self.h_pad, self.w_pad), dtype=cp_mod.uint16)
        self._img1_full = cp_mod.empty((3, self.h_pad, self.w_pad), dtype=cp_mod.uint16)
        if self.is_scaled:
            self._img0_work = cp_mod.empty((3, self.h_f, self.w_f), dtype=cp_mod.uint16)
            self._img1_work = cp_mod.empty((3, self.h_f, self.w_f), dtype=cp_mod.uint16)
        else:
            self._img0_work = self._img0_full
            self._img1_work = self._img1_full

        self._f0 = cp_mod.empty((self.spec.c_enc, self.h_f, self.w_f), dtype=cp_mod.uint16)
        self._f1 = cp_mod.empty((self.spec.c_enc, self.h_f, self.w_f), dtype=cp_mod.uint16)

        self._b_in = []
        self._b_out = []
        self._fl_buf: list[object | None] = []
        self._grid_blocks = []
        for k in range(self.spec.n_blocks):
            div = self.spec.scales[k]
            hk, wk = self.h_f // div, self.w_f // div
            self._b_in.append(cp_mod.empty((self.spec.block_in_channels(k), hk, wk), dtype=cp_mod.uint16))
            self._b_out.append(cp_mod.empty((self.spec.block_out_channels(k), hk, wk), dtype=cp_mod.uint16))
            # 仅中间块（1..N-2）需要独立 flow 累计缓冲；末块 flow_in_scale==1.0，直接复用 b_in[-1] 后 4 通道
            if 0 < k < self.spec.n_blocks - 1:
                self._fl_buf.append(cp_mod.empty((4, hk, wk), dtype=cp_mod.uint16))
            else:
                self._fl_buf.append(None)
            self._grid_blocks.append(((wk + 15) // 16, (hk + 15) // 16))

        self._grid_full = ((self.w_pad + 15) // 16, (self.h_pad + 15) // 16)
        self._grid_work = ((self.w_f + 15) // 16, (self.h_f + 15) // 16)
        # 末块输入里后 4 通道（flow * 1.0）的字节偏移
        ch_fl_last = 8 + 2 * self.spec.c_enc + self.spec.c_feat
        self._last_fl_ptr = int(self._b_in[-1].data.ptr) + ch_fl_last * self.h_f * self.w_f * 2

        # 跨帧 encode 缓存状态（保存当前 _f0 / _f1 对应的源帧序号）
        self._f0_id: int | None = None
        self._f1_id: int | None = None
        self.encode_hits = 0
        self.encode_runs = 0

    def invalidate_cache(self) -> None:
        """清空跨帧 encode 特征缓存（在转场、静止跳过或切换模型时调用）。"""
        self._f0_id = None
        self._f1_id = None

    def _encode_slot(self, rgb_ptr: int, img_full, img_work, feat_buf, stream_ptr: int, ext_stream) -> None:
        with ext_stream:
            self._k_resize_f16(
                self._grid_full, (16, 16),
                (np.uint64(rgb_ptr), img_full,
                 np.int32(self.h_pad), np.int32(self.w_pad),
                 np.int32(self.h_pad), np.int32(self.w_pad)),
            )
            if self.is_scaled:
                self._k_resize_f16(
                    self._grid_work, (16, 16),
                    (np.uint64(rgb_ptr), img_work,
                     np.int32(self.h_pad), np.int32(self.w_pad),
                     np.int32(self.h_f), np.int32(self.w_f)),
                )
        self._r_enc.run(int(img_work.data.ptr), int(feat_buf.data.ptr), stream_ptr)
        self.encode_runs += 1

    def prepare_pair(
        self,
        prev_idx: int | None,
        cur_idx: int | None,
        rgb0_ptr: int,
        rgb1_ptr: int,
        stream_ptr: int,
        ext_stream,
    ) -> None:
        """准备帧对 (prev_idx, cur_idx) 的 FP16 帧与 encode 特征（自动跨帧复用）。"""
        if prev_idx is not None and prev_idx == self._f1_id:
            self._f0, self._f1 = self._f1, self._f0
            self._img0_full, self._img1_full = self._img1_full, self._img0_full
            if self.is_scaled:
                self._img0_work, self._img1_work = self._img1_work, self._img0_work
            else:
                self._img0_work, self._img1_work = self._img0_full, self._img1_full
            self._f0_id, self._f1_id = self._f1_id, self._f0_id

        if prev_idx is not None and prev_idx == self._f0_id:
            self.encode_hits += 1
        else:
            self._encode_slot(rgb0_ptr, self._img0_full, self._img0_work, self._f0, stream_ptr, ext_stream)
            self._f0_id = prev_idx

        if cur_idx is not None and cur_idx == self._f1_id:
            self.encode_hits += 1
        elif cur_idx is not None and cur_idx == self._f0_id:
            d2d = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
            self._check(
                self._rt.cudaMemcpyAsync(
                    int(self._f1.data.ptr), int(self._f0.data.ptr), self._f0.nbytes, d2d, stream_ptr,
                ),
                'rife cache dup feat',
            )
            self._check(
                self._rt.cudaMemcpyAsync(
                    int(self._img1_full.data.ptr), int(self._img0_full.data.ptr), self._img0_full.nbytes, d2d, stream_ptr,
                ),
                'rife cache dup img_full',
            )
            if self.is_scaled:
                self._check(
                    self._rt.cudaMemcpyAsync(
                        int(self._img1_work.data.ptr), int(self._img0_work.data.ptr), self._img0_work.nbytes, d2d, stream_ptr,
                    ),
                    'rife cache dup img_work',
                )
            self._f1_id = cur_idx
            self.encode_hits += 1
        else:
            self._encode_slot(rgb1_ptr, self._img1_full, self._img1_work, self._f1, stream_ptr, ext_stream)
            self._f1_id = cur_idx

    def synthesize_at(
        self,
        alpha: float,
        out_ptr: int,
        stream_ptr: int,
        ext_stream,
        *,
        t_map_ptr: int = 0,
    ) -> None:
        """在指定 timestep `alpha`（或 DRBA 逐像素 `t_map_ptr`）合成一帧 FP32 RGB。"""
        t_val = np.float32(float(alpha))
        t_ptr = np.uint64(int(t_map_ptr) if t_map_ptr else 0)
        ht_map = np.int32(self.h_pad if t_map_ptr else 0)
        wt_map = np.int32(self.w_pad if t_map_ptr else 0)
        c_enc = np.int32(self.spec.c_enc)
        c_feat = np.int32(self.spec.c_feat)

        # block0 pack + TRT
        div0 = self.spec.scales[0]
        h0, w0 = self.h_f // div0, self.w_f // div0
        with ext_stream:
            self._k_pack_b0(
                self._grid_blocks[0], (16, 16),
                (self._img0_work, self._img1_work, self._f0, self._f1,
                 t_ptr, self._b_in[0],
                 np.int32(self.h_f), np.int32(self.w_f),
                 np.int32(h0), np.int32(w0),
                 ht_map, wt_map, c_enc, t_val),
            )
        self._r_blocks[0].run(int(self._b_in[0].data.ptr), int(self._b_out[0].data.ptr), stream_ptr)

        # block0 -> block1 -> ... -> block{N-1}
        n_blocks = self.spec.n_blocks
        for k in range(n_blocks - 1):
            div_cur = self.spec.scales[k]
            div_nxt = self.spec.scales[k + 1]
            hb, wb = self.h_f // div_cur, self.w_f // div_cur
            ht, wt = self.h_f // div_nxt, self.w_f // div_nxt
            fl_prev = np.uint64(0) if self._fl_buf[k] is None else np.uint64(int(self._fl_buf[k].data.ptr))
            fl_next = np.uint64(0) if self._fl_buf[k + 1] is None else np.uint64(int(self._fl_buf[k + 1].data.ptr))
            df_scale = np.float32(float(div_cur))
            fl_in_scale = np.float32(1.0 / float(div_nxt))
            with ext_stream:
                self._k_warp_pack(
                    self._grid_blocks[k + 1], (16, 16),
                    (self._img0_work, self._img1_work, self._f0, self._f1,
                     fl_prev, self._b_out[k], t_ptr,
                     self._b_in[k + 1], fl_next,
                     np.int32(self.h_f), np.int32(self.w_f),
                     np.int32(hb), np.int32(wb),
                     np.int32(ht), np.int32(wt),
                     ht_map, wt_map, c_enc, c_feat,
                     df_scale, fl_in_scale, t_val),
                )
            self._r_blocks[k + 1].run(
                int(self._b_in[k + 1].data.ptr),
                int(self._b_out[k + 1].data.ptr),
                stream_ptr,
            )

        # 末级融合 Warp + Sigmoid Blend -> FP32 RGB [3, h_pad, w_pad]
        with ext_stream:
            self._k_final_blend(
                self._grid_full, (16, 16),
                (self._img0_full, self._img1_full,
                 np.uint64(self._last_fl_ptr), self._b_out[-1],
                 np.uint64(out_ptr),
                 np.int32(self.h_pad), np.int32(self.w_pad),
                 np.int32(self.h_f), np.int32(self.w_f),
                 self.flow_mul_x, self.flow_mul_y),
            )

    def close(self) -> None:
        self._r_blocks.clear()
        self._r_enc = None
        self._b_in.clear()
        self._b_out.clear()
        self._fl_buf.clear()
        self._scratch = None
        self._f0 = self._f1 = None
        self._img0_full = self._img1_full = None
        self._img0_work = self._img1_work = None
        self._f0_id = self._f1_id = None
