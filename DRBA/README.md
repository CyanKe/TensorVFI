# DRBA 接入实验（隔离目录）

DRBA = **Distance Ratio Based Adjuster for Animeinterp**（[routineLife1/DRBA](https://github.com/routineLife1/DRBA)）。
它不是一个新网络，而是把 RIFE 的 **timestep 从"一个标量"换成"一张逐像素的图"**：

- 线性运动区域（背景平移、镜头摇）→ timestep ≈ 0.5 → 正常插值
- 非线性区域（角色卡点、一拍二/一拍三）→ timestep → 0 或 1 → 输出贴住原帧，等于不插

## 为什么能接进来（关键）

查了 `zero_copy_kernels.cu`：RIFE 输入张量是 **planar** 的，timestep 就是
`input[6 * plane + idx]` 这一段连续的 float32 平面。原来 `set_timestep` 往里写常数 alpha，
DRBA 只是把它换成一张图 —— 所以：

> **不需要新内核、不需要改 ONNX、不需要重新构建 TensorRT 引擎，一次 `cudaMemcpyAsync` 就够。**

## 目录内容

| 文件 | 作用 |
| --- | --- |
| `drba.py` | DRM（距离比率图）生成器。复刻官方 `models/drm.py` 的公式，输出 `drm_<index>.npy`（uint8，尺寸=补齐后的 WxH） |
| `patch_interp.py` | 给 `engine/interp.py` 加 `--drm-dir` 开关（幂等，带 `.orig` 备份） |
| `engine.interp.py.orig` | 打补丁前的原件，`revert` 用 |
| `rollback.cmd` | 一键回滚 |
| `drm/` | 生成的 DRM 图 |
| `out/` | 对比图与中间产物 |

## 用法

```bat
rem 1) 生成某一帧段的 DRM（示例：第 3600 帧起 66 帧，补到 1920x1088）
.venv\Scripts\python.exe DRBA\drba.py --input IN.mp4 --start 3600 --count 66 ^
    --pad 1920x1088 --scale 0.5

rem 2) 打补丁
.venv\Scripts\python.exe DRBA\patch_interp.py apply

rem 3) 带 DRM 跑（不传 --drm-dir 就和以前完全一样）
.venv\Scripts\python.exe engine\interp.py --input IN.mp4 --output OUT.mp4 ^
    --match-source --scene-detect --target-fps 48 --drm-dir DRBA\drm
```

引擎会打印 `[DRBA] timestep map: N gaps used, M fell back to constant`。
没有对应图帧的间隙自动退回常数 timestep，所以可以只覆盖一段做实验。

## 回滚

```bat
.venv\Scripts\python.exe DRBA\patch_interp.py revert
```

或者直接删掉整个 `DRBA/` 目录（补丁里不传 `--drm-dir` 时行为与原来逐字节一致，
删目录后唯一的残留是 `engine/interp.py` 里那个默认 `None` 的参数，不影响任何路径）。

## 实测（本机 RTX 5070 Ti Laptop）

| 项目 | 数据 |
| --- | --- |
| DRM 生成 | 60 张 1920×1088 用 3.2 s（约 53 ms/张，DIS 光流 960×540 + numpy splat） |
| 引擎开销 | 3665 源帧 / 7330 输出帧：无 DRM 48.24 s → 带 DRM 49.05 s（**+1.7%**） |
| 通道语义验证 | 灰度斜坡剪辑（每帧 +4）：t=0 图 → 距前一帧 2.0 / 距后一帧 6.0；t=1 图 → 距前一帧 3.0 / 距后一帧 1.0 ✅ |
| Frieren 素材效果 | 插值帧 plain ↔ DRM 差 **0.6 / 255** —— 几乎看不出 |

最后一行不是 bug：那条素材本身帧间差只有 0.02~2（一拍二 / 静帧为主），
DRM 大部分像素趋于 0（冻结），而本来 "对几乎相同的两帧插值" 结果也是复制。
**要看 DRBA 的真本事，得用真正有连续运动的素材。**

## 已知的取舍

**光流是替换过的。** 官方用 RIFE 自己的 `block0` 输出（`calc_flow`），
要用就必须再导出一个"只出 flow"的 ONNX 再建一个引擎，还要装 torch（约 3 GB）。
这一版用 OpenCV DIS 光流代替，DRM 公式部分完全照抄。差异在于：

- RIFE 的 flow 在 1/16 分辨率算、带 QVI 校正；DIS 在 1/2 分辨率算
- 所以 DRM 的区域边界会比官方更"糙"一些，但量级和分布是对的

## 第二阶段：已完成（零拷贝内联模式）

上面那套"预生成 .npy 文件"的路线有两个问题：光流要过一次 PCIe 往返（81 MB/间隙）、
numpy softsplat 要 35 ms、而且 2 MB/间隙落盘（全片 17 GB）。现在改成 **`--drba` 一个开关**：

```bat
.venv\Scripts\python.exe engine\interp.py --input IN.mp4 --output OUT.mp4 ^
    --match-source --scene-detect --target-fps 48 --drba
```

数据流完全不落地：

```
to_rgb(prev) → 张量 ch0-2 ┐
to_rgb(cur)  → 张量 ch3-5 ┘ 光流引擎直接读这两段（set_tensor_address 指进去）
        ↓ 光流输出留在显存（1×4×Hp×Wp）
drm_timestep kernel：d12=|flow→cur|，d10=上一次的 |flow→cur|
        ↓ drm = d10/(d10+d12) 写进 ch6 = timestep
RIFE 推理
```

关键点：**每个间隙只需要一次光流推理**（不是两次）。上一个间隙的"朝后走的半帧位移"
缓存下来正好当这个间隙的"朝前走的半帧位移"，两者都是半帧量级、量纲一致，
所以比值成立。

| 项目 | 文件版 | **零拷贝版** |
| --- | --- | --- |
| 光流 PCIe 往返 | 83.8 ms/间隙 | **0** |
| numpy softsplat | 34.6 ms/间隙 | **0**（内核 0.05 ms） |
| 磁盘 | 2 MB/间隙 → 全片 17 GB | **0** |
| 预生成步骤 | 200 ms/间隙（全片 19 分钟） | **不存在** |
| 运行期增量 | +3.9 ms/间隙 | **+2.6 ms/间隙** |

实测（Frieren 一拍二片段，234 源帧 / 233 插值帧）：

| 路径 | GPU pipeline 耗时 | 每间隙 | 跳变处距离前帧 |
| --- | --- | --- | --- |
| plain RIFE | 4.37 s | 18.8 ms | 6.46（躺在中点） |
| 文件版 DRM | 4.86 s | 20.9 ms | 1.73（≈保持旧画稿） |
| **零拷贝 `--drba`** | **4.98 s** | **21.4 ms** | **1.74（与文件版差 0.01）** |

零拷贝比文件版慢 0.12 s，因为它是真算光流（2.68 ms）而不是读文件（2.1 ms）；
但文件版要先花 18 秒预生成 184 MB。全片尺度上零拷贝是压倒性优势。

`--drba-sharpen 0.6` 可以对 drm 取幂，让冻结更硬（默认 1.0 = 原值）。

## 仍然没做的

1. **第一个间隙**没有"往回"的量，退回常数 timestep 0.5
2. `h>1`（非整数倍率、需要 t=1/3、2/3）时一个间隙只有一张 DRM，`get_drm_t` 的二分没实测
3. 没有做 softsplat 空间对齐（官方有），所以运动边缘的 DRM 会略有错位
4. GUI 还没接（只有命令行 `--drba`）
5. `--drba` 与 `--drm-dir` 互斥；与去重/CSV 调度模式也没接

---

## 现状（2026-11）：代码已并入主程序，本目录只剩资产与历史

DRBA 的运行时**不再是"打补丁"**，已经在 `engine/interp.py` 里：
`--drba`（零拷贝内联）与 `--drm-dir`（预计算逐像素 timestep）两条路径都在。
所以本目录里各文件的定位变了：

| 文件 | 现在是什么 |
| --- | --- |
| `drba_kernel.cu` / `drba_kernel.cubin` | **真资产**：`drm_timestep` / `drm_scale` / `drm_offset` 三个核，引擎运行时加载 |
| `cache/zero_copy/drba_flow.engine`（不在本目录） | **真资产**：光流 TensorRT 引擎 |
| `METHOD.md` | 方法说明，仍然有效 |
| `export_flow.py` / `flow_trt.py` | 构建/调试光流引擎的工具（一次性，不必每次跑） |
| `drba.py` | 早期原型（主程序不再 import 它） |
| `patch_interp.py` / `engine.interp.py.orig` / `rollback.cmd` | **历史补丁工作流**：引擎已经把这些改动吸收进去了，保留仅供对照与回滚 |
| `upstream/flow_1920x1088.onnx` | **重建 flow 引擎的输入**（11.6 MB），配合 `export_flow.py` / `flow_trt.py` 与 `upstream/models/rife_426_heavy/` 的网络定义 |
| `upstream/weights/` / `drm/` / `out/` | **已删除**（2026-11-23）：24 MB 的 PyTorch 权重、251 MB 的逐像素 timestep 预计算、1.29 GB 的实验视频与截图。要么可重算，要么只是当时的产物 |

> 重导 flow ONNX 需要 RIFE 4.26 heavy 的 `flownet.pkl`（已随 `upstream/weights/` 删除）。
> 现有 `cache/zero_copy/drba_flow.engine` 可以直接用；只有在引擎丢失、
> 或需要换分辨率重新导出时才需要重新下载那个 pkl。

### 界面侧怎么用

GUI 的「作画节奏保护 · DRBA」勾选框 → `plan_render()` 生成 `--drba --drba-strength X`。
资产是否齐全由 `app/adapters/drba.py` 统一判断，缺文件时：

* 提示条直接显示缺哪个（`DRBA 不可用：缺少 …`）
* 点「开始补帧」会被拦下并给出同一句原因，不会让引擎跑到一半才崩

### 和去重模式的关系（内耗）

去重模式会先把"保持帧"删掉、再用插值帧填回原槽位，保持就变成平滑过渡了 ——
DRBA 想保的节拍已经被抹掉，救不回来。**要保节奏请用「倍率」模式。**
这条提示在界面里也会亮出来。
