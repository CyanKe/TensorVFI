# TensorRIFE 预研交接文档（Handoff to Main Agent）

> 本次所有预研、基准评测、CUDA 核函数与 TensorRT 原型均严格隔离在 `D:\VSCODE\TensorRIFE\bench\flow_bench\` 下，**主工程代码（`engine/`、`tensorrife/`、`DRBA/`）未做任何修改**。所有淘汰实验产物（~2.16 GB）已清理完毕，仅保留可直接参考和复用的核心资产（585 MB）。

---

## 一、已与用户确认的核心架构决策

### 1. 去重分析升级：`B0 (y_tile_stats)` + `B2_gpu` 双通道融合
- **结论**：`B2_gpu`（稀疏 KLT 特征追踪 + GPU 256-hyp 4-DOF 相似变换 RANSAC + 中位残差投票）在全屏 60fps 运镜（平移/抖动/缩放）+ 30/24fps 角色底片场景下全面胜出：
  - **速度**：4K **693 FPS**（CUDA 核仅 `0.317 ms/帧`，完全被 NVDEC 吞吐掩盖，相对现有 `B0` **0.00s 额外开销**）；1080p **1,857 FPS**。
  - **精度**：Benchmark 1 正例 Exact F1 = **`0.877`**（vs `B0_default 0.301`、`B1b_gpu 0.787`）；硬负例静止+运镜 FPR/Freeze = `0.0% / 0.0%`；实测 4K `镜头缩放-底片30.mp4` 准确锁定真实 `24.0 fps`（3:2 pulldown）并将残差奇偶比从 `1.19×` 提升至 `12.69×`。
- **集成细化要求（用户已确认）**：
  1. **保留 `B0` 做双通道互补**：当相机位移 `cam_mag < 0.35 px` 时，依赖 `B0` 保护静态文字渐变、色度微变和静止 HUD 图标。
  2. **剧烈高频抖动保护（Camera Jerk Guard）**：E2E `Oracle60` 验证发现平滑平移/缩放收益显著（`+1.33 ~ +3.06 dB`），但极端高频非线性抖动强行抽帧再补会拉直抖动轨迹。用户明确同意：**检测到剧烈高频抖动时保留原生 60fps 不抽帧，让平滑/慢速运镜特效被补偿**。
  3. **低误杀补丁**（已定位根因，集成时直接修入）：
     - `gmc_kernels.cu` 中有效追踪点数 `nv < 12`（追踪丢失）时不要输出 `b2_score = 0.0`，应回退为“不判重”（大值/NaN）；
     - 取消或封顶 `val <= 0.25 * lp90` 在 `lp90` 极大时的误触发，并加局部极小值（valley）守卫，可将原生 60fps 误杀率压至 `< 0.5%`。
  4. **10-bit 支持**：集成到主工程时为 `gmc_kernels.cu` 补齐 `p010_y_to_l0_f32` 输入转换核。

### 2. 伪 60fps 鉴别与烂帧定位（Benchmark 2 — 已完成纯 GPU 零拷贝 CUDA 化！）
- 四通道无参考信号现已全部移植到纯 CUDA 零拷贝核函数（`b2_forensics_kernels.cu` / `.cubin` + `b2_forensics_gpu.py`，零 NVRTC、零每帧主机同步，原生支持 **8-bit NV12 与 10-bit P010**）：
  - `S1_sharp`（3×3 Laplacian 运动区锐度跌落，与 CPU Pearson **`+0.9872`**）
  - `S2_part`（5×5 椭圆 Top-Hat/Black-Hat，单核 `24×24` shared memory 片上融合与 `S1` 一趟完成，与 CPU Pearson **`+0.9781`**）
  - `S3_ghost`（线性混叠残影，与 `S1/S2` 三帧融合归约，与 CPU Pearson **`+0.9860`**）
  - `S4_linear_dip`（480×270 `64×36` 高密 GPU PyrLK + 256-bin 并行直方图分位数，不截断 FB 误差）
- **实测速度（彻底解决 CPU 13.7 FPS 瓶颈，可直接并入主分析流程！）**：
  - **完整 4 通道（`S1–S4`）**：4K `RIFE 补烂.mp4` **`651.9 FPS`**（`0.37s` vs CPU `16.96s` = **45.8×**）；4K 10-bit AV1 **`1,051.6 FPS`**（GPU 裸核 **`0.517 ms/f`**）；长片最高 **`1,521.9 FPS`**（`0.672 ms/f`）。
  - **仅 `S1–S3`（复用主流程光流时）**：GPU 裸核仅 **`0.241–0.305 ms/帧`**（**3,275–4,149 FPS**），端到端最高 **`2,658.9 FPS`**，在 4K 693 FPS 的主分析流中几乎 **0 额外耗时**。
- **实测精度**：
  - 合成全套（CPU 基准）：24/24 (100%) 检出、100% 奇偶锁相、0% FPR；帧级烂帧 ROC-AUC `0.924` / 小粒子 ROC-AUC `0.941`。
  - 真实全套（GPU 实测 11 个视频、>10,600 帧）：**8/8 原生 60fps 硬负例 0% 误报**（最高分 `1.141`）；**3/3 伪 60fps 100% 检出 + 100% 奇偶锁相**（最低分 `4.365`）；`RIFE 补烂.mp4` Top-10 烂帧 **10/10 奇数假帧**，`S_fused` 与 CPU 相关性 **`+0.8727`**。

### 3. 大位移补帧引擎升级：`GIMM-VFI-R-P` 纯 TensorRT FP16 模块化方案
- 在 4K 大位移腿部交叉实测（`bench/video/RIFE 补烂.mp4` `f101/f103/f105`）中，**`GIMM-VFI-R-P`（RAFT + LPIPS）画质断档领先**，100% 完整自然还原 RIFE 与 SGM-VFI 截肢/重影的脚掌。
- 已完成**零 PyTorch 运行时依赖**的纯 `.venv` TensorRT FP16 拆分重构（`RAFT B=2 iters=8` 去 38 次冗余上采样 + `HypoNet` 转 1×1 Conv + 独立 CUDA `softsplat` 核函数，支持任意时刻 `t`）：
  - **锚定内部工作分辨率，与输出分辨率解耦**（720p / 1080p / 2K / 4K 全部复用同一套核心引擎，零重编译！）：
    - **Fast 核心 (`480×272`)**：`gimm_head_480x272_fp16.engine` (`7.1 ms`) + `gimm_core_480x272_fp16.engine` (`26.5 ms`)
    - **Quality 核心 (`960×544`)**：`gimm_head_960x544_fp16.engine` (`31.0 ms`) + `gimm_core_960x544_fp16.engine` (`109.2 ms`)
    - **动态末级融合引擎**：`gimm_combine_dyn_fp16.engine` (`0.5 MB`，单引擎通吃 `720p..4K` × `272p..544p`)
    - **独立 CUDA 核**：`gimm_cuda_kernels.cubin`（`softsplat_linear_zeroeps` < 0.5 ms + `bilinear_resize` + BGR/RGB 转换）

### 4. 用户最终确认的产品模式与实测速度（4K 3840×2160, RTX 5070 Ti）
用户验收 4 个 4K 60fps 成品视频后确认：**`Fast` 档与 `Quality` 档肉眼观感几乎无差，`全量 GIMM Fast` 与 `混合路由 Fast` 均可胜任**：
- **默认推荐：混合路由模式（RIFE 4.22 TRT 主力 + GIMM-VFI-R-P TRT 兜底）**
  - 路由器（480×270 DIS 光流 `p98 >= 3.6% H` + 可选后验 `S1_sharp` + ±1 帧同镜头时序迟滞）耗时仅 `4.65 ms/对`，在 `RIFE 补烂.mp4` 上精准命中 29/119 (24.4%) 高危帧。
  - **Hybrid Fast**：4K GPU 均摊 **`54.7 ms/帧`**（**18.3 FPS**），整片 240 帧 **`9.73 s`**（仅比纯 RIFE 4.22 慢 1.3s）。
  - **Hybrid Quality**：4K GPU 均摊 **`81.5 ms/帧`**（**12.3 FPS**），整片 **`12.91 s`**。
- **可选模式：模型选择器支持强制全量使用 `GIMM-VFI-R-P`**
  - **Full GIMM Fast (`480×272`)**：4K **`69.2 ms/帧`**（**14.5 FPS**），整片 **`11.53 s`**（较原版 PyTorch 125s 提速 **10.8×**）。
  - **Full GIMM Quality (`960×544`)**：4K **`179.4 ms/帧`**（**5.6 FPS**），整片 **`24.64 s`**（提速 **5.1×**）。

---

## 二、已证伪方案与关键工程避坑（主代理切勿踩坑）

1. **不要使用 `B3_drba_flow` 做去重**：最慢（78 FPS）、负例 FPR 最高（8.0%）、缩放外推不稳定。
2. **不要复用 RIFE `block1` 做 `ext5`/`ext6` 扩展金字塔**：未训练的重复 block 会使残影翻倍（`S3_ghost 0.021 → 0.055`），效果不及格。
3. **不要集成 `SGM-VFI` 或 `GIMM-VFI-F-P`（FlowFormer）**：`SGM-VFI` 仍有脚掌截肢+棋盘格白边；`GIMM-VFI-F-P` 速度慢 1.8× 且主观画质与 `GIMM-VFI-R-P` 无明显差距。
4. **严禁对低分辨率输入死板套用 `ds=0.125`**：
   - `720p × 0.125 = 160×92` 会直接因尺寸无法被 8 整除而触发 `grid_sampler` 崩溃；`1080p × 0.125 = 240×136` 会导致细小目标涂抹劣化。
   - **正确规则**：始终锚定内部工作分辨率并锁死下限 **`≥ 480×272`（32 像素对齐，且 `ds <= 1.0`）**；输入 ≤540p 时直接使用原分辨率（或对 720p 选 `Fast 480×272` 即可，已实测 `1080p -> 480×272` PSNR `46.94 dB`、`720p -> 640×368` PSNR `49.33 dB`）。
5. **`.venv` CuPy 零 NVRTC 铁律**：主工程 `engine/interp.py` 将 `CUDA_PATH` 指向精简 `cuda13` 运行时（不含头文件）。**严禁调用 `cp.full` / `cp.linspace` / `.fill()` 等会触发 NVRTC 编译的方法**，必须使用 `cp.asarray(np....)`、`cudaMemsetAsync`、`cudaMemcpyAsync` 与预编译 `.cubin`。
6. **后续可选进一步提速点**：当前 `gimm_combine_dyn_fp16.engine` 单模块在 `trtexec` 测得 `113 ms`（在完整管线里因流水/缓存略快），若后续针对 1080p/4K 额外构建静态 `combine` 或加上 `--tacticSources=+EDGE_MASK_CONVOLUTIONS`，全量 GIMM 还能再降 `20–30 ms`。

---

## 三、保留在 `bench/flow_bench/` 的核心资产清单

| 路径 | 作用 |
| :--- | :--- |
| `bench/flow_bench/gmc_kernels.cu` & `.cubin` | `B2_gpu` 稀疏 KLT + 256-hyp 4-DOF 相似变换 RANSAC CUDA 核函数（4K 693 FPS） |
| `bench/flow_bench/gpu_speed_bench.py` | `B2_gpu` NVDEC 零拷贝调用与速度/精度评测参考实现 |
| `bench/flow_bench/detectors_b1.py` & `detectors_b2.py` | Benchmark 1 去重与 Benchmark 2 伪 60fps/烂帧检测 CPU 参考实现 |
| `bench/flow_bench/b2_forensics_kernels.cu` & `.cubin` | **新增**：Benchmark 2 纯 GPU 零拷贝 CUDA 核（支持 NV12 + 10-bit P010，0.24–0.67 ms/f） |
| `bench/flow_bench/b2_forensics_gpu.py` & `results/b2_gpu/b2_gpu_report.json` | **新增**：Benchmark 2 GPU 封装与 11 个真实视频精度/吞吐验收报告 |
| `bench/flow_bench/results/report.md` & `metrics.json` | Benchmark 1 + 2 完整量化报告 |
| `bench/flow_bench/gimm_cuda_kernels.cu` & `.cubin` | 零 PyTorch 的 CUDA `softsplat_linear_zeroeps` + `bilinear_resize` + BGR/RGB 转换核 |
| `bench/flow_bench/export_gimm_modular_trt.py` | 一键从官方 `.pt/.pth` 重导 ONNX 与编译模块化 TRT FP16 引擎（需用 `py310` PyTorch 环境） |
| `bench/flow_bench/models/gimm_modular_trt/` | 5 个已验证的 ONNX + 5 个 TRT FP16 引擎（`head/core` `480x272` & `960x544` + `combine_dyn`） |
| `bench/flow_bench/hybrid_rife_gimm_proto.py` | **核心集成参考**：零 PyTorch `.venv` 纯 TensorRT 的 `GimmTrtPipeline`、`RifeTrtPipeline` 与 `HybridRouter` 原型 |
| `bench/flow_bench/third_party/GIMM-VFI/` | 官方代码 + 仅保留 `raft-things.pth` 与 `gimmvfi_r_arb_lpips.pt`（供未来重导） |
| `bench/flow_bench/results/hybrid_proto/` | 最终实测数据 `proto_summary.json`、对比图 `trt_hybrid_gimm_4k_legs.png` 及 2 个 Fast 4K 成品样例 |

---

## 四、建议主代理的分阶段集成路线

1. **Phase 1（分析与去重升级）**：
   - 将 `gmc_kernels.cu`（补上 `nv < 12` 守卫、valley 守卫、相机 jerk 保护及 10-bit `p010` 入口）合入主工程零拷贝分析管线，与现有 `B0` 形成双通道分析。
2. **Phase 2（`GIMM-VFI-R-P` 纯 TensorRT 引擎接入）**：
   - 参考 `hybrid_rife_gimm_proto.py` 将 `GimmTrtPipeline` 与 `gimm_cuda_kernels.cu` 接入 `engine/`；
   - 引擎缓存沿用 `engine/interp.py` 的 `ENGINE_DIR` / `ENGINE_STAGING` 策略，直接从 `gimm_modular_trt/*.onnx` 自动按需构建；
   - 在模型选择器中增加 **`GIMM-VFI-R-P (Fast / Quality)`**（全量模式）与 **`Hybrid (RIFE + GIMM-VFI-R-P)`**（混合模式）。
3. **Phase 3（混合路由与 NVDEC/NVENC 零拷贝贯通）**：
   - 在主工程零拷贝管线中接入 `HybridRouter`（可把 480×270 缩略图直接从 GPU 缩放拷贝或直接用 `B2_gpu` 已算出的稀疏光流 p98 零成本触发！**注意：`B2_gpu` 在分析阶段已经算过整片稀疏光流，混合路由甚至可以直接复用 `B2_gpu` 的大位移统计，几乎 0 ms 额外开销！**）；
   - 按需将 Benchmark 2 的伪 60fps 鉴伪/奇偶锁相作为“修复伪 60fps 视频”功能入口接入。
