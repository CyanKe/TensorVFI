# TensorVFI

全 GPU 零拷贝视频补帧工作站：**NVDEC 解码 → CUDA 预处理 → 全动态 TensorRT FP16 推理（拆分 RIFE / O(N) GIMM-VFI-R-P 逐区间多模型）→ 10-bit NVENC 编码**。  
运行时**零 PyTorch 依赖**，支持镜头自适应去重、运镜补偿、DRBA 节奏保护、源帧率上限、逐区间模型覆写与 UI 原帧贴回。

![TensorVFI GUI](docs/assets/gui-overview.png)

---

## 界面分区说明

### 1. 顶部栏与源视频区
- **状态指示**：自动检测本机 GPU、TensorRT 引擎缓存、运行环境，支持一键热刷新与 5 套主题皮肤切换（Studio / Claude / NVIDIA / Linear / Ink）。
- **源视频导入**：拖拽或选择视频后自动探测分辨率、帧率、总帧数、编码与位深，并按文件指纹自动恢复历史分析缓存与曲线手动区间。

### 2. 左侧 · 帧率时间线与交互区
- **有效帧率曲线**：镜头内 0.5 秒滑窗实时呈现真实内容帧率（区分 30→60 一拍二、20→60 一拍三、24→60 3:2 pulldown、真静止段与原生 60fps），红线标出硬切转场，底部条带显示重复帧密度。
- **分析画面**：单趟 NVDEC + GPU CUDA 核同步输出 **B0（分块去噪/色度/局部峰/渐变/锚点漂移）+ B2_gpu（稀疏光流 + 4-DOF 相机运动补偿）** 特征。
- **区间编辑与 UI 框选**：可在曲线上拖拽覆写任意区间的帧率策略（跟随全局 / 原帧率全保留 / 自动 / 帧率上限 / 强制静止）并**按区间单独指定补帧模型**（RIFE / GIMM 混排）；支持在帧预览上框选或全图自动保护 60fps UI/血条/字幕。
- **底部实时统计**：基于统一时间轴代数实时联动输出帧数、保留原帧、插值帧、转场冻结与预计耗时。

### 3. 右侧 · 补帧设置、节奏策略与输出区
- **补帧模式**：支持 **倍率（经典）** / **目标帧率** / **自动调度（去重保时长）** / **调度表 CSV**。
- **全动态 FP16 模型与光流缩放**：
  - **拆分动态 RIFE**（`4.17 lite` / `4.22 lite` / `4.26 heavy`）：按 `encode + block0..N` 拆分为双 Profile（横屏/竖屏）FP16-I/O 引擎组，单次构建跨任意分辨率与画幅永久复用，配合跨帧 `encode` 特征缓存与可选**光流缩放**（`auto`：`≤2K` 原分、`4K+` `0.5×` 约 4–7× 提速，末级全分辨率融合）；
  - **全动态 O(N) GIMM-VFI-R-P**（Fast `~0.12 Mpx` / Quality `~0.49 Mpx`）：6 份通用动态 FP16 引擎 + O(N) 局部相关与融合 Warp CUDA 核，按像素预算等比缩放（原生支持 16:9 / 9:16 竖屏 / 21:9 超宽屏）；
  - **单趟零拷贝多模型混排**：默认全局主力 RIFE，可在时间线区间中将指定高动态/大位移片段切为 GIMM 或 `4.26 heavy`，无需二次编解码。
- **节奏策略（三选一互斥）**：
  - **标准**：B0 + B2_gpu 双通道去重，支持剧烈高频震屏自动保留原帧率；
  - **DRBA 节奏保护**：零拷贝内联逐像素 `t_map` 调节，保留动画卡点与原画节奏；
  - **源帧率上限（FPS Cap）**：最优相位 DP 将混有 60fps 特效/渐变的压制片稳压在目标底片帧率内（含 NTSC 59.94 对齐）。
- **编码输出**：支持 **HEVC / AV1 10-bit（P010）NVENC 硬编** 与 `libx265` / `libsvtav1` / `libx264` CPU 编码，输出名自动携带模型与编码参数后缀。

### 4. 底部 · 执行与日志区
- 独立子进程驱动零拷贝 GPU 管线，实时显示进度条、日志窗口与输出目录快捷入口。

---

## 快速开始

1. **环境要求**：Windows + NVIDIA GPU（CUDA 12/13、TensorRT 10、`PyNvVideoCodec`、`cupy`、`PySide6`、`pyqtgraph`、`ffmpeg`/`ffprobe`）。
2. **准备模型权重**（本仓库不含权重与视频素材）：
   - RIFE ONNX（`rife_v4.17_lite.onnx` / `rife_v4.22_lite.onnx` / `rife_v4.26_heavy.onnx`）与可选 GIMM-VFI ONNX / DRBA 光流引擎，在本地 `config.json` 的 `assets_root` 中指向对应目录即可（首次运行自动构建 TensorRT `.engine` 缓存至 `cache/zero_copy/`）。
3. **启动与测试**：
   ```bat
   TensorRIFE.cmd
   ```
   离线单元测试与属性测试（无需 GPU / 视频素材）：
   ```bat
   python -m unittest discover -s tests -v
   ```

更多架构分层与判定细节见 [docs/architecture.md](docs/architecture.md) 与 [docs/重复帧判定流程.md](docs/重复帧判定流程.md)。

---

## 上游项目与第三方引用（Credits）

本项目参考、复刻或集成了以下开源项目与组件（权重与第三方源码未随本仓库分发，请按各自协议从原仓库获取）：

| 项目 / 组件 | 用途说明 | 来源仓库 |
| --- | --- | --- |
| **DRBA** | 逐像素 Distance Ratio Based Adjuster 动画节奏保护思想与 DRM 公式（本项目在 `DRBA/` 中实现了零拷贝 TensorRT 光流 + CUDA 核内联版本，并复用其上游 RIFE 4.26 heavy `IFNet_HDv3` 光流导出结构） | [routineLife1/DRBA](https://github.com/routineLife1/DRBA) |
| **RIFE / Practical-RIFE** | 主力光流插帧骨干网络（v4.17 lite / v4.22 lite / v4.26 heavy） | [hzwer/ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE) / [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE) |
| **vs-mlrt** | RIFE 预导出 ONNX 模型规格与 `trtexec` / TensorRT 运行时参考 | [AmusementClub/vs-mlrt](https://github.com/AmusementClub/vs-mlrt) |
| **GIMM-VFI** | 大位移模型 `GIMM-VFI-R-P`（RAFT + LPIPS），本项目拆分为零 PyTorch 的 6 份全动态 O(N) TensorRT FP16 引擎 + 局部相关 / `softsplat` / 融合 Warp CUDA 核 | [GIMM-VFI (ZJU-3DV)](https://github.com/GIMM-VFI/GIMM-VFI) |
| **RAFT** | GIMM-VFI-R-P 光流编码器基础架构 | [princeton-vl/RAFT](https://github.com/princeton-vl/RAFT) |
| **NVIDIA TensorRT & PyNvVideoCodec** | FP16 推理加速、零拷贝 NVDEC 硬解与 10-bit NVENC 硬编 | [NVIDIA/TensorRT](https://github.com/NVIDIA/TensorRT) / [NVIDIA/VideoProcessingFramework](https://github.com/NVIDIA/VideoProcessingFramework) |
| **FFmpeg / PySide6 / pyqtgraph / CuPy** | 媒体探测封装、桌面界面、交互曲线与 CUDA 核调度 | [FFmpeg](https://ffmpeg.org/) / [Qt for Python](https://wiki.qt.io/Qt_for_Python) / [pyqtgraph](https://github.com/pyqtgraph/pyqtgraph) / [CuPy](https://github.com/cupy/cupy) |
