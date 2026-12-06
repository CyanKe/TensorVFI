# 架构与目录规则

> 这份文档只回答一个问题：**「我改这里，会不会踩到别处？」**
> 如果某条规则没写在这里，那就是还没定；定了就补进来。

---

## 1. 分层与依赖方向

```
 入站适配（谁调用我们）        应用层（编排）           领域层（规则）
 ┌──────────────────┐      ┌──────────────────┐     ┌──────────────────┐
 │ tensorrife/ui/          │─────▶│ application/     │────▶│ domain/          │
 │  main_window.py  │      │  render.py       │     │  timeline.py     │
 │  curve.py        │      │  (plan_render)   │     │  gap.py          │
 │  fetcher.py      │      │ media.py (统计)  │     │  media_types.py  │
 │ cli/ (计划)      │      │ schedule_build   │     │  policy/         │
 └──────────────────┘      │  (组装 Schedule) │     │   adaptive/global│
                           └────────┬─────────┘     └──────────────────┘
                                    │ 依赖"接口"，不依赖实现
                          ┌─────────▼──────────────────────────────────┐
 出站适配（我们调用谁）    │ adapters/                                  │
                          │  analyze_ffmpeg.py / analyze_engine.py     │
                          │  model_rife.py / model_ifrnet.py           │
                          │  nvdec_source.py / nvenc_sink.py           │
                          │  config_store.py                           │
                          └────────────────────────────────────────────┘
                          engine_native/  CUDA 侧（interp.py + *.cu）
```

箭头只能**从上往下**：上层知道下层，下层不认识上层。

---

## 2. 硬性规则（可执行，不是口号）

| 层 | 目录 | 允许 import | 禁止 import |
|---|---|---|---|
| 领域 | `tensorrife/domain/` | **只有标准库** | 一切第三方：Qt、pyqtgraph、cupy、numpy、tensorrt、`app.config` |
| 应用 | `tensorrife/application/`（计划） | `domain` + `ports` | 具体适配器类、`ui` |
| 适配 | `tensorrife/adapters/`、`engine/` | 标准库、第三方、`domain` 的数据类 | `ui`、`application` 的用例函数 |
| 入站 | `tensorrife/ui/`、`cli/` | `application` + `domain` 的数据类 | 适配器的具体类（由组装点注入） |

`tests/test_layering.py` 会用 AST 扫描 `tensorrife/domain/*.py`，**违反就红**。
这条规则是「领域层能脱离 GPU / ffmpeg / Qt 单独测试」的唯一保证。

---

## 3. 三个扩展点

### 3.1 加一个补帧模型

现状：`engine/interp.py` 里的 `MODEL_FILES` / `MODEL_MODULO` 两个字典，加一行即可，
但**输入张量布局是 RIFE 专属的**（`1×11×H×W`：ch0-2 上一帧 RGB、ch3-5 当前帧 RGB、
ch6 timestep、ch7-10 坐标网格）。

| 情况 | 怎么做 |
|---|---|
| 同家族（RIFE 各种权重） | `MODEL_FILES` / `MODEL_MODULO` / `config.MODEL_LABELS` 各加一行 + 放 ONNX |
| 不同家族（如 IFRNet：`img0, img1, timestep, scale` 四输入） | 需要单独的打包器；参考 `bench/export_ifrnet.py` 与 `models/ifrnet/` |

目标形态（待做）：

```python
class InterpolationModel(Protocol):
    def prepare(self, prev, cur) -> None      # 写进引擎输入
    def run(self, alpha: float) -> Frame      # 一次推理
```

这样 `model_rife.py` 和 `model_ifrnet.py` 各自实现，渲染循环不认识具体模型。

### 3.2 换探测 / 判定方法

现状：`tensorrife/schedule_build.build()` 里写死了「相对判据 + 节拍检测 + 色度闸门」，
引擎侧还有一份 `is_cut` / `static_gap`。

目标形态（待做）：把规则拆成策略类，实现同一个接口：

```python
class DetectionPolicy(Protocol):
    def classify(self, series: DiffSeries, opts: Options) -> Schedule
```

已有两种可拆：`adaptive`（当前默认）、`global_thr`（自适应关闭时的全局阈值）。
再写一个（比如「只信色度」）就能证明可插拔。

### 3.3 换前端

现状：编排逻辑（分析 → 建表 → 渲染）长在 `tensorrife/ui/main_window.py` 里，
换前端等于重写编排。

目标形态（待做）：`application/` 提供与界面无关的用例，
GUI 与 CLI 都只是它的两个入站适配器：

```python
analyze(source)              -> Schedule
render(source, schedule, opts, sink: ProgressSink) -> Result
```

**加前端时的验收标准**：`ui/` 里不再出现 `QProcess` 拼引擎参数、不再出现 `if 模式 == …`。

---

## 4. 测试与验证

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

不依赖 pytest、不需要素材、不需要 GPU（`tests/fixtures.py` 全部是构造出来的差分序列）。

| 文件 | 守什么 |
|---|---|
| `tests/test_timeline.py` | 时隙代数的三条不变量（末帧必留、插入数守恒、timestep 对称） |
| `tests/test_schedule.py` | 判定规则：一拍二识别、转场、色度闸门、帧数守恒、CSV 三列 |
| `tests/test_policy.py` | 策略注册表、两种规则的差异、色度闸门对所有策略生效 |
| `tests/test_render_plan.py` | 渲染参数的黄金用例（含"有表必须用表"的回归锁） |
| `tests/test_layering.py` | 目录规则：`domain/` 只能标准库、`adapters/` 不许碰 Qt |

改动判定或时间轴的代码后，**先跑这套**，再谈端到端。

---

## 5. 迁移进度

| 步 | 内容 | 状态 |
|---|---|---|
| 1 | 建 `tests/`，把现有行为固化成用例 | ✅ 完成（55 用例） |
| 2 | 抽 `tensorrife/domain/timeline.py`，三处 `slot()` 改成 import（`media.py` / `schedule_build.py` / `engine/interp.py`） | ✅ 完成 |
| 3 | `DetectionPolicy` 协议，adaptive / global 拆成 `domain/policy/` | ✅ 完成（加策略 = 写一个类 + 登记一行） |
| 4 | `analyze_av` → `adapters/analyze_ffmpeg.py`，引擎分析 → `adapters/analyze_engine.py`，元数据 → `adapters/ffprobe.py` | ✅ 完成（`tensorrife/media.py` 里已无 subprocess） |
| 5 | `application/render.py`：`plan_render()` 纯函数，`_start_run` 只负责收集参数与展示 | ✅ 完成（`tests/test_render_plan.py` 16 用例） |
| 6 | 目录改名：`app/` → `tensorrife/`（导入语句、启动脚本、测试、文档同步） | ✅ 完成（`engine/` 刻意留在根目录，见下） |

**顺序不能颠倒**：先有测试和接口，最后再动目录——反过来做就是在没有安全网的时候给整个仓库改名。

---

## 6. 刻意不做的事

| 不做 | 原因 |
|---|---|
| 插件系统（`entry_points` / 配置里写类路径） | 单人工具用不上；「换模型」会从改两行字典变成调导入错误。构造函数注入足够 |
| 加 `api` 层 | 桌面工具没有 HTTP 入口；`ui/` 和 `cli/` 就是入站适配器 |
| 把 `bench/` 打进包 | 测量脚本是探索性代码（允许粗糙、绑本机路径）；混进产品代码会让新人以为仓库很乱 |
| 用 DDD 的聚合/仓储全套术语 | 这个项目的领域只有「时间轴 + 内容分类」两件事，够用就好 |

---

### 为什么 `engine/` 留在包外

`engine/interp.py` 不放进 `tensorrife/` 是有意的：

* 它是**独立可执行脚本**（`python engine/interp.py ...`），不属于 GUI 的导入图，
  放进去反而要额外处理 `python -m` 的启动方式；
* 它有自己的一套构建流程（`nvcc` 编 cubin、`trtexec` 建引擎），
  和 Python 包的分发方式天然不同；
* 唯一访问入口是 `config.interp_script()`，界面与脚本都通过它拿路径，
  位置本身不再是"约定"，而是一处可查的常量。

代价是仓库里有两个"顶层代码目录"（`tensorrife/` 与 `engine/`），
换来的是引擎侧保持可单独运行、可单独调试。

## 7. 无头测试的两个坑（都踩过）

**① 模态框会永久阻塞。** `QMessageBox.warning/question` 在 `QT_QPA_PLATFORM=offscreen`
下没有"人"去点，`exec()` 直接挂住。症状是"测试跑了 10 分钟没输出"。
脚本里先打桩：

```python
from PySide6.QtWidgets import QMessageBox
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)
```

**② 卡住时先看栈，不要猜。** 一行就能定位：

```python
import faulthandler
faulthandler.dump_traceback_later(20, repeat=True)
```

上次就是靠它在 20 秒后直接指出卡在 `_probe_failed → QMessageBox.warning`，
而不是"离屏渲染慢"这种想当然的判断。

---

## 8. DRBA（作画节奏保护）放在哪

DRBA 不是一个独立子程序，而是**引擎里的一条分支**：把 RIFE 的 timestep 从一个标量
换成一张逐像素的图。分层上的位置：

| 部分 | 位置 | 说明 |
| --- | --- | --- |
| 逐像素 timestep 核 | `DRBA/drba_kernel.cubin`（资产） | `drm_timestep` / `drm_scale` / `drm_offset`，引擎用 `cp.RawModule` 加载 |
| 光流引擎 | `cache/zero_copy/drba_flow.engine`（资产） | TensorRT，输入就是 RIFE 张量里已打包的两帧（零拷贝） |
| 资产定位与可用性 | `tensorrife/adapters/drba.py` | **唯一一处**说"它在哪、齐不齐" |
| 参数拼装 | `tensorrife/application/render.py` → `--drba --drba-strength X` | 纯函数，可单测 |
| 界面 | `tensorrife/ui/main_window.py` 的 DRBA 卡片 | 勾选 + 强度滑块 + 资产/内耗提示 |

规则：**资产缺失时在计划阶段就拒绝运行**（`PlanError('DRBA 不可用', …)`），
而不是让引擎跑到第 N 帧才崩。`tests/test_drba.py` 断言这条，并且断言
`tensorrife/adapters/drba.py` 里的路径与引擎里的默认路径指向同一个位置（两处不许漂移）。

`DRBA/patch_interp.py`、`DRBA/engine.interp.py.orig`、`rollback.cmd` 是**历史补丁工作流**，
引擎早已吸收这些改动，保留仅供对照与回滚，不参与运行。
