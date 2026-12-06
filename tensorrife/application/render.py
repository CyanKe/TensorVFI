"""「点开始补帧」到底会给引擎什么参数——纯函数，可以单测。

为什么值得单独一个模块：这一层历史上出过最贵的 bug（`schedule_path` 在复用
判断之前被清空，导致「镜头自适应」一次都没进过成片）。当时它埋在 1400 行
窗口类的中间，只有跑完整 GUI 才能发现。现在它是一条纯函数：

    plan = plan_render(RenderOptions(mode='auto', schedule=table, schedule_valid=True, ...))
    assert '--schedule' in plan.args          # 有表就必须用表

不启动进程、不读文件、不弹窗——文件是否存在由调用方用 `csv_exists` /
`schedule_valid` 告诉它。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..domain.ui_mask import UiBox, format_ui_boxes_arg

__all__ = ['RenderOptions', 'RenderPlan', 'PlanError', 'plan_render',
           'MODES', 'THRESHOLD_ARGS']

MODES = ('classic', 'target', 'auto', 'csv')
THRESHOLD_ARGS = ('--dup-threshold', '--scene-threshold')

# 未使用调度表时的醒目提示（GUI 用同一条文案）
NO_SCHEDULE_WARNING = (
    '未使用调度表：这次走的是引擎内部的全局阈值（纯亮度）判定，'
    '镜头自适应和色度兜底都不会生效。想要精确判定，请先点「分析画面」。')

CSV_MISSING_ERROR = ('调度表模式需要先分析画面并导出 CSV，'
                     '或者在自动调度下直接运行。')
TARGET_BELOW_SOURCE = ('目标 {target:g}fps 低于源 {source:g}fps。'
                       '这条管线只做插帧，目标必须 ≥ 源帧率。')

DRBA_CONFLICT = ('提示：当前是去重模式，被删掉的重复帧会用插值帧填回原槽位，'
                 'DRBA 无法恢复原来的保持节奏。要保一拍二/一拍三请切到「倍率」。')
RHYTHM_CONFLICT = '「源帧率上限 / 伪60修复」与「DRBA」不能同时开启，请在节奏策略中单选。'
GIMM_DRBA_CONFLICT = ('全量 GIMM-VFI-R-P 使用全局标量时刻，不支持 DRBA 逐像素节奏保护。'
                      '请切回 RIFE / 混合路由，或关闭 DRBA。')
HYBRID_DRBA_NOTE = ('提示：混合路由下 DRBA 仅作用于 RIFE 常规帧，'
                    '触发 GIMM-VFI-R-P 兜底的大位移帧使用标量插值时刻。')
CAP_REQUIRES_ANALYSIS = ('已启用「源帧率上限」、「伪60修复」或曲线手动区间，'
                         '必须先点击「分析画面」生成调度表才能生效。')
CAP_CLASSIC_NOTE = ('提示：当前是「倍率」模式，不会抽帧，「源帧率上限 / 伪60修复」和曲线手动区间不会生效。'
                    '要按上限去重或修复伪 60fps 请切到「自动调度」或「目标帧率」。')
REPAIR_PURE_RIFE_NOTE = ('提示：当前处于「伪60修复」模式但模型为纯 RIFE，'
                         '遇到大位移烂帧可能再次补坏，建议改选「混合路由」或「GIMM-VFI-R-P」。')


@dataclass(frozen=True)
class RenderOptions:
    """一次补帧请求的全部输入。冻结的，plan_render 不会改它。"""

    mode: str
    source: Path
    output: Path
    model: str
    cq: int
    dup_thr: float
    scene_thr: float
    encoder: str = 'hevc_nvenc'
    source_fps: float = 60.0
    multiplier: int = 2
    target_fps: float | None = None        # None 表示"这个模式不需要"
    dynamic_engine: bool = False
    skip_static: float = 0.0               # <=0 表示关闭
    drba: bool = False
    drba_strength: float = 1.0
    fps_cap_enabled: bool = False          # 「源帧率上限」模式（与 DRBA 互斥）
    repair_fake60_enabled: bool = False    # 「伪60修复」模式（与 DRBA 互斥）
    has_overrides: bool = False            # 时间线曲线存在手动区间覆写
    hybrid_rife_model: str = '4.22_lite'   # 混合路由默认主力 RIFE 模型
    hybrid_gimm_profile: str = 'fast'      # 混合路由默认 GIMM 档位（fast / quality）
    hybrid_flow_thr: float = 0.036         # 混合路由大位移阈值（占短边比例）
    gimm_available: bool = True            # GIMM 资产是否齐全（由 adapters/gimm 判定）
    gimm_reason: str = ''                  # GIMM 不可用时的原因
    schedule: Path | None = None           # 可复用的调度表（已确认存在）
    schedule_valid: bool = False           # 它的签名是否与当前参数匹配
    csv_target: Path | None = None         # 调度表模式会用的 CSV
    csv_exists: bool = False               # 上面那个文件是否已经存在
    drba_available: bool = True            # DRBA 资产是否齐全（由 adapters/drba 判定）
    drba_reason: str = ''                  # 不可用时的原因，直接展示给用户
    drba_kernel: Path | None = None        # 缺省用 adapters/drba.KERNEL
    drba_flow_engine: Path | None = None   # 缺省用 adapters/drba.FLOW_ENGINE
    ui_protect_mode: str = 'off'           # 'off' | 'boxes' | 'auto'
    ui_boxes: tuple[UiBox, ...] = ()       # 归一化手选 UI 保护框
    ui_diff_thr: float = 8.0               # 重复间隙 UI 差分贴回阈值


@dataclass(frozen=True)
class PlanError:
    title: str
    message: str


@dataclass
class RenderPlan:
    args: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: PlanError | None = None
    used_schedule: bool = False
    effective_target_fps: float | None = None

    def command(self, python: str) -> list[str]:
        """拼成可执行命令行（第一个元素是解释器）。"""
        return [python] + list(self.args)


def _thresholds(opts: RenderOptions) -> list[str]:
    return ['--dup-threshold', f'{opts.dup_thr:g}',
            '--scene-threshold', f'{opts.scene_thr:g}']


def _reusable(opts: RenderOptions) -> bool:
    return bool(opts.schedule and opts.schedule_valid)


def plan_render(opts: RenderOptions) -> RenderPlan:
    """把界面参数翻译成引擎参数。不产生副作用。"""
    if opts.mode not in MODES:
        return RenderPlan(error=PlanError('模式未知', f'不认识的模式：{opts.mode}'))

    if opts.drba and opts.drba_strength > 0 and (opts.fps_cap_enabled or opts.repair_fake60_enabled):
        return RenderPlan(error=PlanError('策略冲突', RHYTHM_CONFLICT))

    is_gimm = opts.model in ('gimm_fast', 'gimm_quality')
    is_hybrid = (opts.model == 'hybrid')
    if (is_gimm or is_hybrid) and not opts.gimm_available:
        return RenderPlan(error=PlanError(
            'GIMM-VFI 不可用',
            opts.gimm_reason or 'GIMM-VFI-R-P 引擎或 ONNX 资产缺失'))
    if is_gimm and opts.drba and opts.drba_strength > 0:
        return RenderPlan(error=PlanError('策略冲突', GIMM_DRBA_CONFLICT))

    args = ['--input', str(opts.source), '--output', str(opts.output),
            '--model', opts.model, '--match-source',
            '--encoder', str(opts.encoder or 'hevc_nvenc'),
            '--cq', str(opts.cq), '--progress']
    if is_hybrid:
        args += [
            '--hybrid-rife', str(opts.hybrid_rife_model or '4.22_lite'),
            '--hybrid-gimm', str(opts.hybrid_gimm_profile or 'fast'),
            '--hybrid-flow-thr', f'{float(opts.hybrid_flow_thr):g}',
        ]
    if opts.dynamic_engine and not is_gimm:
        args += ['--engine-mode', 'dynamic']

    plan = RenderPlan(args=args)
    reuse = _reusable(opts)

    if opts.mode in ('classic', 'target'):
        target = opts.target_fps
        if target is None:
            return RenderPlan(args=args, error=PlanError(
                '目标帧率不合法', '当前模式下没有可用的目标帧率。'))
        if target < opts.source_fps - 1e-6:
            return RenderPlan(args=args, error=PlanError(
                '目标帧率不合法',
                TARGET_BELOW_SOURCE.format(target=target, source=opts.source_fps)))
        plan.effective_target_fps = float(target)
        args += ['--scene-detect'] + _thresholds(opts)
        if reuse:
            args += ['--schedule', str(opts.schedule),
                     '--target-fps', f'{target:g}']
            plan.used_schedule = True
            plan.notes.append(f'复用调度表（不再重新判定）：{opts.schedule.name}')
        else:
            if opts.mode == 'target':
                args += ['--auto-schedule']
            args += ['--target-fps', f'{target:g}']
            plan.warnings.append(NO_SCHEDULE_WARNING)

    elif opts.mode == 'auto':
        if reuse:
            args += ['--schedule', str(opts.schedule)] + _thresholds(opts)
            plan.used_schedule = True
            plan.notes.append(f'复用调度表（不再重新判定）：{opts.schedule.name}')
        else:
            args += ['--auto-schedule'] + _thresholds(opts)
            plan.warnings.append(NO_SCHEDULE_WARNING)

    else:                                   # csv
        if opts.csv_target is None:
            return RenderPlan(args=args, error=PlanError(
                '需要调度表', CSV_MISSING_ERROR))
        args += ['--schedule', str(opts.csv_target)]
        plan.used_schedule = True
        plan.notes.append(
            f'使用已有的调度表：{opts.csv_target.name}' if opts.csv_exists
            else f'未找到现成调度表，已按当前规则生成：{opts.csv_target.name}')

    if opts.fps_cap_enabled or opts.repair_fake60_enabled or opts.has_overrides:
        if opts.mode == 'classic':
            plan.notes.append(CAP_CLASSIC_NOTE)
        elif not plan.used_schedule:
            return RenderPlan(args=args, error=PlanError(
                '需要先分析画面', CAP_REQUIRES_ANALYSIS))
    if opts.repair_fake60_enabled and not (is_hybrid or is_gimm):
        plan.notes.append(REPAIR_PURE_RIFE_NOTE)

    if opts.skip_static and opts.skip_static > 0:
        args += ['--skip-static', f'{opts.skip_static:g}']

    ui_mode = str(opts.ui_protect_mode or 'off')
    if ui_mode in ('boxes', 'auto') and opts.mode != 'classic':
        boxes_str = format_ui_boxes_arg(opts.ui_boxes)
        if ui_mode == 'auto' or boxes_str:
            args += ['--ui-protect', ui_mode,
                     '--ui-diff-thr', f'{max(2.0, float(opts.ui_diff_thr)):g}']
            if boxes_str:
                args += ['--ui-boxes', boxes_str]
        else:
            plan.notes.append('提示：已选「手选框 UI 保留」，但尚未在预览图上框选任何 UI 区域，本次未启用 UI 贴回。')

    if opts.drba and opts.drba_strength > 0:
        if not opts.drba_available:
            # 资产缺失就别让引擎跑到一半才崩：直接拒，并说清楚缺什么
            return RenderPlan(args=args, error=PlanError(
                'DRBA 不可用',
                opts.drba_reason or 'DRBA 资产缺失（drba_kernel.cubin / drba_flow.engine）'))
        from ..adapters import drba as drba_adapter       # 只有拼参数时才用到
        args += drba_adapter.command_args(
            opts.drba_strength, kernel=opts.drba_kernel,
            flow_engine=opts.drba_flow_engine)
        if opts.mode != 'classic':
            plan.notes.append(DRBA_CONFLICT)
        if is_hybrid:
            plan.notes.append(HYBRID_DRBA_NOTE)

    return plan
