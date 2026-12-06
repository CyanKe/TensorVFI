"""TensorRIFE 主窗口。"""
from __future__ import annotations

import os
import sys
import time
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QActionGroup, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFileDialog,
                               QHBoxLayout, QLabel,
                               QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QSpinBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import config, media, schedule_build
from ..theme import C, THEME_NAMES, activate, current
from .curve import CurveView
from ..adapters import analysis_store, analyze_engine, drba, gimm, reloader
from ..application import render
from ..domain.rate_cap import (RateOverride, effective_cap_fps,
                               normalize_overrides)
from ..domain.ui_mask import UiBox, normalize_ui_boxes
from .fetcher import FrameFetcher, drop as _drop
from .spinner import BusyBar, Spinner
from .widgets import Card, DropEdit, FieldRow, Segmented, StatTile, badge, divider


def _human(seconds: float) -> str:
    if not seconds or seconds != seconds:
        return '—'
    if seconds < 90:
        return f'{seconds:.0f} 秒'
    if seconds < 3600:
        return f'{seconds / 60:.1f} 分钟'
    return f'{seconds / 3600:.1f} 小时'


class LineBuffer:
    """把 QProcess 的字节流切成完整行。"""

    def __init__(self) -> None:
        self._rest = ''

    def feed(self, data: bytes) -> list[str]:
        text = self._rest + data.decode('utf-8', 'replace')
        lines = text.split('\n')
        self._rest = lines.pop()
        return lines

    def flush(self) -> list[str]:
        rest, self._rest = self._rest, ''
        return [rest] if rest else []


class MainWindow(QMainWindow):
    analysis_ready = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.cfg = config.load()
        self.setWindowTitle('TensorRIFE · 零拷贝补帧')
        self.setMinimumSize(1180, 700)
        self._apply_default_geometry()
        self.setAcceptDrops(True)

        self.info: media.MediaInfo | None = None
        self.analysis: media.Analysis | None = None
        self.schedule_path: Path | None = None

        self._analysis_proc: QProcess | None = None
        self._analysis_buf = LineBuffer()
        self._analysis_err = LineBuffer()
        self._analysis_diffs: list[float] = []
        self._analysis_u: list[float] = []
        self._analysis_v: list[float] = []
        self._analysis_box: list[float] = []
        self._analysis_peak: list[float] = []
        self._analysis_signed: list[float] = []
        self._analysis_anchor: list[float] = []
        self._analysis_flow_res: list[float] = []
        self._analysis_cam_mag: list[float] = []
        self._analysis_cam_jerk: list[float] = []
        self._analysis_flow_valid: list[int] = []
        self._analysis_flow_p98: list[float] = []
        self._analysis_forensics = None
        self._analysis_started = 0.0

        self._run_proc: QProcess | None = None
        self._probe_proc: QProcess | None = None
        self._analysis_backend = 'ffmpeg'
        self._analysis_csv = None
        self._analysis_forensics_csv = None
        self._force_ffmpeg_analysis = False
        self._fetcher: FrameFetcher | None = None
        self._gpu_proc: QProcess | None = None
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(250)
        self._busy_started = 0.0
        self._run_buf = LineBuffer()
        self._run_err = LineBuffer()
        self._cancel_requested = False
        self._run_started = 0.0
        self._run_total = 0
        self._run_current = 0
        self._run_output: Path | None = None
        self._run_last_render = 0.0
        self._output_for: Path | None = None
        self._skip_inited = False
        self._pinned_moment = 0.0
        self._overrides: list[RateOverride] = []
        self._selected_override = -1
        self._syncing_override_bar = False
        self._syncing_cap_ui = False
        self._last_saved_diffs_csv: Path | None = None
        self._last_saved_forensics_csv: Path | None = None
        self._forensics_dismissed = False
        self._forensics_bad_frames: list[tuple[int, float]] = []
        self._ui_boxes: list[UiBox] = []
        self._output_custom: bool = False
        self._code_snapshot: dict[str, int] = reloader.snapshot_mtimes(config.PROJECT)

        self._build()
        self._shortcut_refresh = QShortcut(QKeySequence('Ctrl+R'), self)
        self._shortcut_refresh.activated.connect(lambda: self._smart_refresh(False))
        self._shortcut_restart = QShortcut(QKeySequence('Ctrl+Shift+R'), self)
        self._shortcut_restart.activated.connect(lambda: self._smart_refresh(True))
        self._shortcut_undo_ui = QShortcut(QKeySequence('Ctrl+Z'), self)
        self._shortcut_undo_ui.activated.connect(self._undo_last_ui_box)
        self._restore_form()
        self._refresh_engine_badge()
        self._append_log('等待导入视频。')

    def _apply_default_geometry(self) -> None:
        """按可用桌面区域定窗口尺寸。

        写死 1320×860 会踩 Windows 缩放：150% 时 1440p 屏幕的逻辑高度只有 ~960，
        扣掉标题栏和任务栏后，左栏（约 780 逻辑 px）就塞不下了。
        """
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1340, 940)
            return
        avail = screen.availableGeometry()
        width = min(1500, max(1180, int(avail.width() * 0.94)))
        height = min(1080, max(700, int(avail.height() * 0.98)))
        self.resize(width, height)
        self.move(avail.center().x() - width // 2,
                  max(avail.top(), avail.center().y() - height // 2))

    # ================================================================ 构建
    def _build(self) -> None:
        root = QWidget()
        root.setObjectName('Root')
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 14, 20, 16)
        outer.setSpacing(12)
        outer.addLayout(self._build_header())
        outer.addWidget(self._build_source_card())

        workspace = QHBoxLayout()
        workspace.setSpacing(12)
        self.workspace_view = QStackedWidget()
        self.timeline_panel = self._build_curve_card()
        self.log_panel = self._build_log_card()
        self.workspace_view.addWidget(self.timeline_panel)
        self.workspace_view.addWidget(self.log_panel)
        workspace.addWidget(self.workspace_view, 1)

        inspector = QWidget()
        settings = QVBoxLayout(inspector)
        settings.setContentsMargins(0, 0, 8, 0)
        settings.setSpacing(10)
        settings.addWidget(self._build_strategy_card())
        self.adv_detect_panel = self._build_adv_detect_card()
        self.adv_detect_toggle = QPushButton()
        self.adv_detect_toggle.setObjectName('Disclosure')
        self.adv_detect_toggle.setCheckable(True)
        self.adv_detect_toggle.setChecked(False)

        def show_adv_detect(expanded: bool) -> None:
            self.adv_detect_panel.setVisible(expanded)
            self.adv_detect_toggle.setText(
                ('收起' if expanded else '展开') + '高级判定参数 · 防误杀与节拍')

        self.adv_detect_toggle.toggled.connect(show_adv_detect)
        show_adv_detect(False)
        settings.addWidget(self.adv_detect_toggle)
        settings.addWidget(self.adv_detect_panel)
        settings.addWidget(self._build_rhythm_card())
        settings.addWidget(self._build_output_card())
        settings.addStretch(1)

        inspector_scroll = QScrollArea()
        inspector_scroll.setWidget(inspector)
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inspector_scroll.setFixedWidth(392)
        workspace.addWidget(inspector_scroll)
        outer.addLayout(workspace, 1)
        outer.addWidget(self._build_run_card())

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        title = QLabel('TensorRIFE')
        title.setObjectName('AppTitle')
        row.addWidget(title)
        subtitle = QLabel('GPU 视频补帧')
        subtitle.setObjectName('AppSub')
        subtitle.setToolTip('NVDEC → TensorRT RIFE → NVENC · 全 GPU 零拷贝')
        row.addWidget(subtitle)
        row.addStretch(1)

        self.gpu_badge = badge('GPU 检测中…')
        self.engine_badge = badge('引擎 —')
        self.assets_badge = badge('运行环境 —')
        row.addWidget(self.gpu_badge)
        row.addWidget(self.engine_badge)
        row.addWidget(self.assets_badge)

        self.refresh_btn = QPushButton('刷新')
        self.refresh_btn.setObjectName('Ghost')
        self.refresh_btn.setAccessibleName('智能刷新代码')
        self.refresh_btn.setToolTip(
            '智能刷新（Ctrl+R）：\n'
            '· 仅改了后端判定/鉴伪/路由策略：不关窗口，毫秒级热重载并重算曲线；\n'
            '· 改了前端界面或配置：自动原地热重启并恢复当前打开的视频；\n'
            '· Shift+点击 或 Ctrl+Shift+R：强制原地热重启。')
        self.refresh_btn.clicked.connect(self._on_refresh_clicked)
        row.addWidget(self.refresh_btn)

        self.skin_btn = QPushButton(THEME_NAMES[current()])
        self.skin_btn.setObjectName('Skin')
        self.skin_btn.setAccessibleName('界面外观')
        self.skin_btn.setToolTip('更改界面外观')
        menu = QMenu(self.skin_btn)
        group = QActionGroup(menu)
        for key, name in THEME_NAMES.items():
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(key == current())
            group.addAction(action)
            action.triggered.connect(lambda checked, key=key: self._set_skin(key) if checked else None)
        self.skin_btn.setMenu(menu)
        row.addWidget(self.skin_btn)
        return row

    def _build_source_card(self) -> Card:
        card = Card()
        row = QHBoxLayout()
        row.setSpacing(16)
        title = QLabel('源视频')
        title.setObjectName('CardTitle')
        row.addWidget(title)
        self.drop = DropEdit('拖入视频或点击选择')
        self.drop.clicked.connect(self._choose_input)
        self.drop.pathDropped.connect(self._set_input)
        row.addWidget(self.drop, 1)

        self.src_res = QLabel('—')
        self.src_fps = QLabel('—')
        self.src_frames = QLabel('—')
        self.src_codec = QLabel('—')
        for name, widget in (
                ('分辨率', self.src_res), ('帧率', self.src_fps),
                ('总帧数', self.src_frames), ('编码', self.src_codec)):
            widget.setObjectName('Mono')
            label = QLabel(name)
            label.setObjectName('CardHint')
            column = QVBoxLayout()
            column.setSpacing(0)
            column.addWidget(label)
            column.addWidget(widget)
            row.addLayout(column)
        card.add_layout(row)
        return card

    def _build_strategy_card(self) -> Card:
        card = Card('补帧设置')
        card.body().setSpacing(8)
        self.mode = Segmented([('classic', '倍率'), ('target', '目标帧率'),
                               ('auto', '自动调度'), ('csv', '调度表')])
        self.mode.changed.connect(self._mode_changed)
        card.add(self.mode)

        mult_box = QWidget()
        mult_row = QHBoxLayout(mult_box)
        mult_row.setContentsMargins(0, 0, 0, 0)
        mult_row.setSpacing(10)
        self.mult_spin = QSpinBox()
        self.mult_spin.setRange(2, 8)
        self.mult_spin.setSingleStep(1)
        self.mult_spin.setValue(int(self.cfg.get('mult') or 2))
        self.mult_spin.setSuffix(' 倍')
        self.mult_spin.valueChanged.connect(self._thresholds_changed)
        mult_row.addWidget(self.mult_spin, 1)
        self.mult_hint = QLabel('')
        self.mult_hint.setObjectName('CardHint')
        mult_row.addWidget(self.mult_hint)
        self.mult_row = FieldRow('倍率', mult_box)
        card.add(self.mult_row)

        target_box = QWidget()
        target_row = QHBoxLayout(target_box)
        target_row.setContentsMargins(0, 0, 0, 0)
        target_row.setSpacing(10)
        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(1.0, 480.0)
        self.target_spin.setDecimals(3)
        self.target_spin.setSingleStep(1.0)
        self.target_spin.setValue(float(self.cfg.get('target_fps') or 60.0))
        self.target_spin.valueChanged.connect(self._thresholds_changed)
        target_row.addWidget(self.target_spin, 1)
        self.target_hint = QLabel('')
        self.target_hint.setObjectName('CardHint')
        self.target_hint.setToolTip('相对源帧率的倍数；非整数倍率会产生 3:2 抖动')
        target_row.addWidget(self.target_hint)
        self.target_row = FieldRow('目标帧率', target_box)
        card.add(self.target_row)

        self.model = QComboBox()
        self.model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model.setMinimumContentsLength(14)
        for key, label in config.MODEL_LABELS.items():
            self.model.addItem(label, key)
        # 旧配置里可能存着已经下架的模型（4.25 / IFRNet 等），退回推荐档
        saved_model = str(self.cfg.get('model') or '')
        index = self.model.findData(saved_model)
        if index < 0:
            index = self.model.findData('4.22_lite')
        if index >= 0:
            self.model.setCurrentIndex(index)
        self.model.currentIndexChanged.connect(self._model_changed)
        card.add(FieldRow('模型', self.model))

        # 混合路由专属设置：配置默认主力 RIFE 模型与 GIMM-VFI 兜底档位（非混合模式自动隐藏）
        self.hybrid_box = QWidget()
        hybrid_lay = QVBoxLayout(self.hybrid_box)
        hybrid_lay.setContentsMargins(0, 0, 0, 0)
        hybrid_lay.setSpacing(6)

        self.hybrid_rife_combo = QComboBox()
        self.hybrid_rife_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.hybrid_rife_combo.setMinimumContentsLength(12)
        for key, label in config.RIFE_MODEL_LABELS.items():
            self.hybrid_rife_combo.addItem(label, key)
        hr_idx = self.hybrid_rife_combo.findData(
            str(self.cfg.get('hybrid_rife_model') or '4.22_lite'))
        if hr_idx >= 0:
            self.hybrid_rife_combo.setCurrentIndex(hr_idx)
        self.hybrid_rife_combo.currentIndexChanged.connect(self._model_changed)
        hybrid_lay.addWidget(FieldRow('混合主力', self.hybrid_rife_combo))

        self.hybrid_gimm_combo = QComboBox()
        self.hybrid_gimm_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.hybrid_gimm_combo.setMinimumContentsLength(12)
        for key, label in config.GIMM_PROFILE_LABELS.items():
            self.hybrid_gimm_combo.addItem(label, key)
        hg_idx = self.hybrid_gimm_combo.findData(
            str(self.cfg.get('hybrid_gimm_profile') or 'fast'))
        if hg_idx >= 0:
            self.hybrid_gimm_combo.setCurrentIndex(hg_idx)
        self.hybrid_gimm_combo.currentIndexChanged.connect(self._model_changed)
        hybrid_lay.addWidget(FieldRow('兜底档位', self.hybrid_gimm_combo))

        self.hybrid_hint = QLabel('')
        self.hybrid_hint.setObjectName('CardHint')
        self.hybrid_hint.setWordWrap(True)
        hybrid_lay.addWidget(self.hybrid_hint)
        card.add(self.hybrid_box)

        self.dyn_check = QCheckBox('跨分辨率复用 TensorRT 引擎')
        self.dyn_check.setChecked(self.cfg.get('engine_mode') == 'dynamic')
        self.dyn_check.setToolTip(
            '省构建与磁盘：不再为每个分辨率建一份引擎。'
            '代价是偏离 opt 分辨率时慢 6~12%（1080p 无损失）。')
        self.dyn_check.toggled.connect(self._engine_mode_changed)
        card.add(self.dyn_check)

        self.dup_spin = QDoubleSpinBox()
        self.dup_spin.setRange(0.02, 20.0)
        self.dup_spin.setSingleStep(0.05)
        self.dup_spin.setDecimals(2)
        self.dup_spin.setValue(float(self.cfg['dup_threshold']))
        self.dup_spin.valueChanged.connect(self._thresholds_changed)
        self.dup_row = FieldRow('重复阈值', self.dup_spin, '低于视为重复帧')
        card.add(self.dup_row)

        self.adapt_check = QCheckBox('按镜头运动判断重复帧')
        self.adapt_check.setChecked(bool(self.cfg.get('dup_adaptive', True)))
        self.adapt_check.setToolTip(
            '关掉＝单一全局阈值（有引擎分块统计时使用 8×8 去噪块差并保留防误杀保护）。\n'
            '打开＝滑窗节拍检测（30→60 / 20→60 / 3:2）+ 局部相对判据 + 局部/渐变保护。\n'
            '好处：压制噪声导致的重复帧能被准确识别，纯黑文字渐变与静止页小图标不再被误杀。\n'
            '需要微调保护灵敏度或真静止策略时，可展开下方「高级判定参数」。')
        self.adapt_check.toggled.connect(self._adapt_changed)
        self._sched_timer = QTimer(self)
        self._sched_timer.setSingleShot(True)
        self._sched_timer.setInterval(300)
        self._sched_timer.timeout.connect(self._rebuild_schedule_now)
        card.add(self.adapt_check)

        self.scene_spin = QDoubleSpinBox()
        self.scene_spin.setRange(1.0, 120.0)
        self.scene_spin.setSingleStep(1.0)
        self.scene_spin.setDecimals(1)
        self.scene_spin.setValue(float(self.cfg['scene_threshold']))
        self.scene_spin.valueChanged.connect(self._thresholds_changed)
        card.add(FieldRow('转场阈值', self.scene_spin, '达到则冻结插帧'))

        skip_box = QWidget()
        skip_row = QHBoxLayout(skip_box)
        skip_row.setContentsMargins(0, 0, 0, 0)
        skip_row.setSpacing(8)
        self.skip_check = QCheckBox('跳过静止与黑屏')
        self.skip_check.setToolTip('低于帧间差阈值时，复制原帧以跳过插值。')
        self.skip_check.setChecked(bool(self.cfg.get('skip_static_on')))
        self.skip_check.toggled.connect(self._skip_changed)
        skip_row.addWidget(self.skip_check, 1)
        self.skip_spin = QDoubleSpinBox()
        self.skip_spin.setRange(0.05, 20.0)
        self.skip_spin.setSingleStep(0.1)
        self.skip_spin.setDecimals(2)
        self.skip_spin.setValue(float(self.cfg.get('skip_static') or 1.0))
        self.skip_spin.setToolTip('帧间差低于此值就当作静止（8-bit 灰阶）')
        self.skip_spin.valueChanged.connect(self._skip_changed)
        skip_row.addWidget(self.skip_spin)
        card.add(skip_box)
        self.mode_hint = QLabel('')
        self.mode_hint.setObjectName('CardHint')
        self.mode_hint.setWordWrap(True)
        card.add(self.mode_hint)
        return card

    def _build_adv_detect_card(self) -> Card:
        card = Card('高级判定参数', '默认即可')
        card.body().setSpacing(8)

        self.local_peak_spin = QDoubleSpinBox()
        self.local_peak_spin.setRange(0.0, 30.0)
        self.local_peak_spin.setSingleStep(0.5)
        self.local_peak_spin.setDecimals(1)
        self.local_peak_spin.setValue(float(self.cfg.get('local_peak_thr', 5.0)))
        self.local_peak_spin.setToolTip(
            '局部变化保护阈值（32×32 区域 4×4 去噪块超额差）。\n'
            '静止说明页上出现小图标旋转、字幕弹出、光标闪烁时，全图均值很小但该值很大。\n'
            '越低越敏感，设为 0 关闭此保护。')
        self.local_peak_spin.valueChanged.connect(self._adv_detect_changed)
        card.add(FieldRow('局部保护', self.local_peak_spin, '0=关 · 保小图标'))

        self.fade_drift_spin = QDoubleSpinBox()
        self.fade_drift_spin.setRange(0.0, 12.0)
        self.fade_drift_spin.setSingleStep(0.5)
        self.fade_drift_spin.setDecimals(1)
        self.fade_drift_spin.setValue(float(self.cfg.get('fade_drift_thr', 3.0)))
        self.fade_drift_spin.setToolTip(
            '渐变与微变保护阈值（相对动态锚点的局部累积漂移 / 单向亮度趋势）。\n'
            '保护纯黑背景下的文字淡入淡出与静止页微弱呼吸小图标，不误伤真静止画面。\n'
            '越低越敏感，设为 0 关闭此保护。')
        self.fade_drift_spin.valueChanged.connect(self._adv_detect_changed)
        card.add(FieldRow('渐变保护', self.fade_drift_spin, '0=关 · 保文字渐变'))

        self.cadence_spin = QDoubleSpinBox()
        self.cadence_spin.setRange(1.2, 5.0)
        self.cadence_spin.setSingleStep(0.1)
        self.cadence_spin.setDecimals(1)
        self.cadence_spin.setValue(float(self.cfg.get('cadence_ratio', 2.0)))
        self.cadence_spin.setToolTip(
            '局部滑窗节拍检测的峰/谷中位数比值（支持 30→60、20→60、24→60 3:2）。\n'
            '压制噪声大、重复帧差值偏高时可适当调小（如 1.6）；\n'
            '若慢摇被误判成交替节拍可调大（如 2.5）。')
        self.cadence_spin.valueChanged.connect(self._adv_detect_changed)
        card.add(FieldRow('节拍倍率', self.cadence_spin, '低=更抓压制重复'))

        self.static_protect_check = QCheckBox('真静止段保留边界并跳过推理')
        self.static_protect_check.setChecked(bool(self.cfg.get('static_protect', True)))
        self.static_protect_check.setToolTip(
            '将长静止卡片/黑屏停顿与运动重复帧分开处理：\n'
            '保留静止段首尾边界帧，中间直接零推理复制，\n'
            '避免画面在停顿期间被拉成缓慢形变，也避免无用推理与纹理呼吸。')
        self.static_protect_check.toggled.connect(self._adv_detect_changed)
        card.add(self.static_protect_check)

        self.static_run_spin = QSpinBox()
        self.static_run_spin.setRange(2, 60)
        self.static_run_spin.setSingleStep(1)
        self.static_run_spin.setSuffix(' 帧')
        self.static_run_spin.setValue(max(2, int(self.cfg.get('static_min_run', 8))))
        self.static_run_spin.setEnabled(self.static_protect_check.isChecked())
        self.static_run_spin.setToolTip('连续至少多少帧无运动且无局部/漂移变化才划为真静止段。')
        self.static_run_spin.valueChanged.connect(self._adv_detect_changed)
        card.add(FieldRow('静止帧数', self.static_run_spin, '≥此数判真静止'))

        self.camera_comp_check = QCheckBox('相机运动补偿（运镜/缩放穿透）')
        self.camera_comp_check.setChecked(bool(self.cfg.get('camera_comp', True)))
        self.camera_comp_check.setToolTip(
            '使用 B2_gpu 稀疏光流与 4-DOF 相似变换扣除平滑运镜/缩放，\n'
            '识别 60fps 推拉平移下隐藏的 30/24fps 底片，同时不误冻纯静态镜头移动。\n'
            '取消勾选可即时退回纯像素 B0 通道做对比，无需重新分析。')
        self.camera_comp_check.toggled.connect(self._camera_comp_toggled)
        card.add(self.camera_comp_check)

        self.b2_only_check = QCheckBox('仅使用 B2 光流判定（停用 B0 像素通道）')
        self.b2_only_check.setChecked(bool(self.cfg.get('b2_only', False)))
        if self.b2_only_check.isChecked() and not self.camera_comp_check.isChecked():
            self.camera_comp_check.setChecked(True)
        self.b2_only_check.setToolTip(
            '全片（含静镜头）统一由 B2_gpu 稀疏光流补偿残差判定重复帧，\n'
            '停用 B0 像素/分块判定与局部/渐变保护（仍保留转场检测与剧烈震屏保护）。\n'
            '适合重度噪点/闪烁素材或对比纯 B2 效果；无光流数据时自动回退 B0。')
        self.b2_only_check.toggled.connect(self._b2_only_toggled)
        card.add(self.b2_only_check)

        self.local_peak_spin.setEnabled(not self.b2_only_check.isChecked())
        self.fade_drift_spin.setEnabled(not self.b2_only_check.isChecked())

        self.shake_protect_spin = QDoubleSpinBox()
        self.shake_protect_spin.setRange(0.0, 10.0)
        self.shake_protect_spin.setSingleStep(0.2)
        self.shake_protect_spin.setDecimals(1)
        self.shake_protect_spin.setValue(float(self.cfg.get('shake_protect_thr', 2.0)))
        self.shake_protect_spin.setEnabled(
            self.camera_comp_check.isChecked() or self.b2_only_check.isChecked())
        self.shake_protect_spin.setToolTip(
            '剧烈震屏自动保留阈值（相机二阶急转强度，1080p 等效像素）。\n'
            '平滑平移/缩放会放行补帧，剧烈高频手持震屏自动保留原 60fps；\n'
            '越低越敏感，设为 0 关闭震屏保护（源帧率上限模式下服从上限）。')
        self.shake_protect_spin.valueChanged.connect(self._adv_detect_changed)
        card.add(FieldRow('震屏保护', self.shake_protect_spin, '0=关 · 保剧烈震屏'))

        self.hybrid_flow_spin = QDoubleSpinBox()
        self.hybrid_flow_spin.setRange(0.5, 20.0)
        self.hybrid_flow_spin.setSingleStep(0.2)
        self.hybrid_flow_spin.setDecimals(1)
        self.hybrid_flow_spin.setSuffix(' %')
        self.hybrid_flow_spin.setValue(
            round(float(self.cfg.get('hybrid_flow_thr', 0.036)) * 100.0, 1))
        self.hybrid_flow_spin.setToolTip(
            '混合路由触发 GIMM-VFI-R-P 兜底的局部大位移阈值（光流 p98 占画面短边百分比）。\n'
            '默认 3.6%（4K 约 78 px），并自动加 ±1 帧同镜头迟滞；调低更积极启用 GIMM。')
        self.hybrid_flow_spin.valueChanged.connect(self._adv_detect_changed)
        card.add(FieldRow('混合阈值', self.hybrid_flow_spin, '大位移切 GIMM'))

        self.forensics_check = QCheckBox('伪 60fps 鉴伪检测（GPU 单趟）')
        self.forensics_check.setChecked(bool(self.cfg.get('forensics_on', True)))
        self.forensics_check.setToolTip(
            '在「分析画面」时顺带运行纯 GPU 零拷贝四通道鉴伪（S1–S4），\n'
            '自动识别光流/劣质补帧生成的伪 60fps 视频并定位破损帧（4K 约 0.5 ms/帧）。\n'
            '正常原生 60fps 与重复帧视频零误报，仅在下次「分析画面」时生效。')
        self.forensics_check.toggled.connect(self._adv_detect_changed)
        card.add(self.forensics_check)

        self.ui_protect_combo = QComboBox()
        self.ui_protect_combo.addItem('关闭', 'off')
        self.ui_protect_combo.addItem('手选框 + 自动差分', 'boxes')
        self.ui_protect_combo.addItem('全图自动差分', 'auto')
        ui_idx = self.ui_protect_combo.findData(
            str(self.cfg.get('ui_protect_mode') or 'off'))
        if ui_idx >= 0:
            self.ui_protect_combo.setCurrentIndex(ui_idx)
        self.ui_protect_combo.setToolTip(
            '去重补帧时把被丢弃源帧中 60fps 跳动的 UI / 血条 / 字幕像素无损贴回合成帧：\n'
            '· 手选框 + 自动差分：仅在预览图手选框内按重复间隙差分抠出跳动 UI（无 UI 镜头自动不触发）；\n'
            '· 全图自动差分：无需手框，全图按重复间隙差分自动抠出 60fps 局部变化像素。')
        self.ui_protect_combo.currentIndexChanged.connect(self._adv_detect_changed)
        card.add(FieldRow('UI 保留', self.ui_protect_combo))

        ui_thr_box = QWidget()
        ui_thr_row = QHBoxLayout(ui_thr_box)
        ui_thr_row.setContentsMargins(0, 0, 0, 0)
        ui_thr_row.setSpacing(6)
        self.ui_diff_spin = QDoubleSpinBox()
        self.ui_diff_spin.setRange(2.0, 40.0)
        self.ui_diff_spin.setSingleStep(1.0)
        self.ui_diff_spin.setDecimals(1)
        self.ui_diff_spin.setValue(float(self.cfg.get('ui_diff_thr', 8.0)))
        self.ui_diff_spin.setEnabled(self.ui_protect_combo.currentData() != 'off')
        self.ui_diff_spin.setToolTip(
            '重复间隙 |丢弃帧 - 前保留帧| 触发 UI 像素贴回的 8-bit 阈值（默认 8.0；调低更敏感，调高防噪点）。')
        self.ui_diff_spin.valueChanged.connect(self._adv_detect_changed)
        ui_thr_row.addWidget(self.ui_diff_spin, 1)
        self.ui_clear_btn = QPushButton('清除框')
        self.ui_clear_btn.setObjectName('Ghost')
        self.ui_clear_btn.setEnabled(False)
        self.ui_clear_btn.clicked.connect(self._clear_ui_boxes)
        ui_thr_row.addWidget(self.ui_clear_btn)
        card.add(FieldRow('UI 阈值', ui_thr_box))

        reset_row = QHBoxLayout()
        reset_row.setContentsMargins(0, 0, 0, 0)
        adv_hint = QLabel('需「引擎分析」双通道生效')
        adv_hint.setObjectName('CardHint')
        reset_row.addWidget(adv_hint, 1)
        self.adv_reset_btn = QPushButton('恢复默认')
        self.adv_reset_btn.setObjectName('Ghost')
        self.adv_reset_btn.clicked.connect(self._reset_adv_detect)
        reset_row.addWidget(self.adv_reset_btn)
        card.add_layout(reset_row)
        return card

    def _camera_comp_toggled(self, checked: bool) -> None:
        if not checked and self.b2_only_check.isChecked():
            self.b2_only_check.blockSignals(True)
            self.b2_only_check.setChecked(False)
            self.b2_only_check.blockSignals(False)
        self._adv_detect_changed()

    def _b2_only_toggled(self, checked: bool) -> None:
        if checked and not self.camera_comp_check.isChecked():
            self.camera_comp_check.blockSignals(True)
            self.camera_comp_check.setChecked(True)
            self.camera_comp_check.blockSignals(False)
        self._adv_detect_changed()

    def _adv_detect_changed(self, *_args) -> None:
        b2_only = self.b2_only_check.isChecked()
        self.static_run_spin.setEnabled(self.static_protect_check.isChecked())
        self.shake_protect_spin.setEnabled(self.camera_comp_check.isChecked() or b2_only)
        self.local_peak_spin.setEnabled(not b2_only)
        self.fade_drift_spin.setEnabled(not b2_only)
        self.cfg['local_peak_thr'] = float(self.local_peak_spin.value())
        self.cfg['fade_drift_thr'] = float(self.fade_drift_spin.value())
        self.cfg['cadence_ratio'] = float(self.cadence_spin.value())
        self.cfg['static_protect'] = self.static_protect_check.isChecked()
        self.cfg['static_min_run'] = int(self.static_run_spin.value())
        self.cfg['camera_comp'] = self.camera_comp_check.isChecked()
        self.cfg['b2_only'] = b2_only
        self.cfg['shake_protect_thr'] = float(self.shake_protect_spin.value())
        self.cfg['hybrid_flow_thr'] = round(float(self.hybrid_flow_spin.value()) / 100.0, 4)
        self.cfg['forensics_on'] = self.forensics_check.isChecked()
        ui_mode = str(self.ui_protect_combo.currentData() or 'off')
        self.ui_diff_spin.setEnabled(ui_mode != 'off')
        self.cfg['ui_protect_mode'] = ui_mode
        self.cfg['ui_diff_thr'] = float(self.ui_diff_spin.value())
        if self.analysis:
            self.curve_hint.setText('判定参数已改，正在重算…')
            self._sched_timer.start()

    def _reset_adv_detect(self) -> None:
        widgets = (self.local_peak_spin, self.fade_drift_spin,
                   self.cadence_spin, self.static_protect_check,
                   self.static_run_spin, self.camera_comp_check,
                   self.b2_only_check, self.shake_protect_spin,
                   self.hybrid_flow_spin, self.forensics_check,
                   self.ui_protect_combo, self.ui_diff_spin)
        for widget in widgets:
            widget.blockSignals(True)
        self.local_peak_spin.setValue(float(config.DEFAULTS['local_peak_thr']))
        self.fade_drift_spin.setValue(float(config.DEFAULTS['fade_drift_thr']))
        self.cadence_spin.setValue(float(config.DEFAULTS['cadence_ratio']))
        self.static_protect_check.setChecked(bool(config.DEFAULTS['static_protect']))
        self.static_run_spin.setValue(int(config.DEFAULTS['static_min_run']))
        self.camera_comp_check.setChecked(bool(config.DEFAULTS['camera_comp']))
        self.b2_only_check.setChecked(bool(config.DEFAULTS['b2_only']))
        self.shake_protect_spin.setValue(float(config.DEFAULTS['shake_protect_thr']))
        self.hybrid_flow_spin.setValue(
            round(float(config.DEFAULTS['hybrid_flow_thr']) * 100.0, 1))
        self.forensics_check.setChecked(bool(config.DEFAULTS['forensics_on']))
        ui_idx = self.ui_protect_combo.findData(str(config.DEFAULTS['ui_protect_mode']))
        if ui_idx >= 0:
            self.ui_protect_combo.setCurrentIndex(ui_idx)
        self.ui_diff_spin.setValue(float(config.DEFAULTS['ui_diff_thr']))
        for widget in widgets:
            widget.blockSignals(False)
        self._adv_detect_changed()

    def _build_rhythm_card(self) -> Card:
        card = Card('节奏策略', '四选一互斥')
        card.body().setSpacing(8)
        self.rhythm_mode = Segmented([
            ('standard', '标准'),
            ('drba', 'DRBA'),
            ('fps_cap', '源帧率上限'),
            ('repair_fake60', '伪60修复'),
        ])
        self.rhythm_mode.changed.connect(self._rhythm_mode_changed)
        card.add(self.rhythm_mode)

        # ---- ① 标准模式提示 ----
        self._rhythm_std_hint = QLabel(
            '按补帧设置自动判定；手绘保拍选 DRBA，升帧压制选源帧率上限，烂补帧片选伪60修复。')
        self._rhythm_std_hint.setObjectName('CardHint')
        self._rhythm_std_hint.setWordWrap(True)
        card.add(self._rhythm_std_hint)

        # ---- ② DRBA 参数区 ----
        self._rhythm_drba_box = QWidget()
        drba_lay = QVBoxLayout(self._rhythm_drba_box)
        drba_lay.setContentsMargins(0, 0, 0, 0)
        drba_lay.setSpacing(6)

        slider_box = QWidget()
        slider_row = QHBoxLayout(slider_box)
        slider_row.setContentsMargins(0, 0, 0, 0)
        slider_row.setSpacing(10)
        self.drba_slider = QSlider(Qt.Horizontal)
        self.drba_slider.setRange(0, 150)
        self.drba_slider.setSingleStep(5)
        self.drba_slider.setPageStep(10)
        self.drba_slider.setValue(
            int(round(float(self.cfg.get('drba_strength', 1.0)) * 100)))
        self.drba_slider.valueChanged.connect(self._drba_strength_changed)
        slider_row.addWidget(self.drba_slider, 1)
        self.drba_value = QLabel(f'{self.drba_slider.value()}%')
        self.drba_value.setMinimumWidth(46)
        slider_row.addWidget(self.drba_value)
        self.drba_row = FieldRow('强度', slider_box, '0% = 关闭')
        drba_lay.addWidget(self.drba_row)

        self.drba_hint = QLabel('')
        self.drba_hint.setObjectName('CardHint')
        self.drba_hint.setWordWrap(True)
        drba_lay.addWidget(self.drba_hint)
        card.add(self._rhythm_drba_box)

        # ---- ③ 源帧率上限参数区 ----
        self._rhythm_cap_box = QWidget()
        cap_lay = QVBoxLayout(self._rhythm_cap_box)
        cap_lay.setContentsMargins(0, 0, 0, 0)
        cap_lay.setSpacing(6)

        self.cap_preset = QComboBox()
        for key, label in (
            ('half', '压制帧率的一半（自动）'),
            ('30', '30 fps'),
            ('29.97', '29.97 fps（NTSC）'),
            ('25', '25 fps（PAL）'),
            ('24', '24 fps（3:2 压制）'),
            ('23.976', '23.976 fps（NTSC 3:2）'),
            ('20', '20 fps（一拍三）'),
            ('15', '15 fps（一拍四）'),
            ('custom', '自定义帧率…'),
        ):
            self.cap_preset.addItem(label, key)
        self.cap_preset.currentIndexChanged.connect(self._cap_preset_changed)
        cap_lay.addWidget(FieldRow('上限设定', self.cap_preset))

        self.cap_spin = QDoubleSpinBox()
        self.cap_spin.setRange(1.0, 240.0)
        self.cap_spin.setDecimals(3)
        self.cap_spin.setSingleStep(1.0)
        self.cap_spin.setSuffix(' fps')
        self.cap_spin.setValue(float(self.cfg.get('fps_cap', 30.0)))
        self.cap_spin.valueChanged.connect(self._cap_spin_changed)
        self.cap_custom_row = FieldRow('自定义上限', self.cap_spin, '低于源帧率生效')
        cap_lay.addWidget(self.cap_custom_row)

        self.cap_hint = QLabel('')
        self.cap_hint.setObjectName('CardHint')
        self.cap_hint.setWordWrap(True)
        cap_lay.addWidget(self.cap_hint)
        card.add(self._rhythm_cap_box)

        # ---- ④ 伪 60fps 修复参数区 ----
        self._rhythm_repair_box = QWidget()
        rep_lay = QVBoxLayout(self._rhythm_repair_box)
        rep_lay.setContentsMargins(0, 0, 0, 0)
        rep_lay.setSpacing(6)

        self.repair_strategy_combo = QComboBox()
        self.repair_strategy_combo.addItem('全量重补（丢假相位，破损走 GIMM）', 'drop_parity')
        self.repair_strategy_combo.addItem('仅修破损帧（好帧保留，直走 GIMM）', 'bad_only')
        self.repair_strategy_combo.currentIndexChanged.connect(self._repair_opts_changed)
        rep_lay.addWidget(FieldRow('修复策略', self.repair_strategy_combo))

        self.repair_parity_combo = QComboBox()
        self.repair_parity_combo.addItem('自动逐镜头锁相（推荐）', 'auto')
        self.repair_parity_combo.addItem('丢弃奇数帧 (1, 3, 5…)', 'odd')
        self.repair_parity_combo.addItem('丢弃偶数帧 (0, 2, 4…)', 'even')
        self.repair_parity_combo.currentIndexChanged.connect(self._repair_opts_changed)
        rep_lay.addWidget(FieldRow('假帧相位', self.repair_parity_combo))

        self.repair_bad_spin = QDoubleSpinBox()
        self.repair_bad_spin.setRange(0.05, 3.0)
        self.repair_bad_spin.setSingleStep(0.05)
        self.repair_bad_spin.setDecimals(2)
        self.repair_bad_spin.setValue(float(self.cfg.get('repair_bad_thr', 0.35)))
        self.repair_bad_spin.setToolTip(
            '假帧破损分阈值（S_fused）：\n'
            '· 仅修破损帧：仅重补 ≥ 此值的严重破损假帧，且 100% 强制走 GIMM-VFI-R-P；\n'
            '· 全量重补：全部假相位帧重补，且 ≥ 此值的破损帧在混合路由中强制走 GIMM。')
        self.repair_bad_spin.valueChanged.connect(self._repair_opts_changed)
        rep_lay.addWidget(FieldRow('破损阈值', self.repair_bad_spin, '越高越保守'))

        self.repair_hint = QLabel('')
        self.repair_hint.setObjectName('CardHint')
        self.repair_hint.setWordWrap(True)
        rep_lay.addWidget(self.repair_hint)
        card.add(self._rhythm_repair_box)

        # 按配置初始化四段式状态与预设
        self._restore_rhythm_controls()
        return card

    def _restore_rhythm_controls(self) -> None:
        self._syncing_cap_ui = True
        try:
            rhythm = str(self.cfg.get('rhythm_mode') or 'standard')
            if rhythm not in ('standard', 'drba', 'fps_cap', 'repair_fake60'):
                rhythm = 'drba' if self.cfg.get('drba') else 'standard'
            self.rhythm_mode.set(rhythm)

            rs_idx = self.repair_strategy_combo.findData(
                str(self.cfg.get('repair_strategy') or 'drop_parity'))
            if rs_idx >= 0:
                self.repair_strategy_combo.setCurrentIndex(rs_idx)
            rp_idx = self.repair_parity_combo.findData(
                str(self.cfg.get('repair_parity') or 'auto'))
            if rp_idx >= 0:
                self.repair_parity_combo.setCurrentIndex(rp_idx)
            self.repair_bad_spin.setValue(float(self.cfg.get('repair_bad_thr', 0.35)))

            cap_mode = str(self.cfg.get('fps_cap_mode') or 'half')
            cap_val = float(self.cfg.get('fps_cap', 30.0))
            self.cap_spin.setValue(cap_val)
            if cap_mode == 'half':
                self.cap_preset.setCurrentIndex(0)
                self.cap_custom_row.setVisible(False)
            else:
                matched = -1
                for idx in range(1, self.cap_preset.count() - 1):
                    try:
                        if abs(float(self.cap_preset.itemData(idx)) - cap_val) < 0.005:
                            matched = idx
                            break
                    except (TypeError, ValueError):
                        pass
                if matched >= 0:
                    self.cap_preset.setCurrentIndex(matched)
                    self.cap_custom_row.setVisible(False)
                else:
                    self.cap_preset.setCurrentIndex(self.cap_preset.count() - 1)
                    self.cap_custom_row.setVisible(True)
        finally:
            self._syncing_cap_ui = False
        self._refresh_rhythm_ui()

    def _is_drba_on(self) -> bool:
        return self.rhythm_mode.current() == 'drba' and self.drba_slider.value() > 0

    def _is_fps_cap_on(self) -> bool:
        return self.rhythm_mode.current() == 'fps_cap'

    def _is_repair_fake60_on(self) -> bool:
        return self.rhythm_mode.current() == 'repair_fake60'

    def _repair_strategy(self) -> str:
        return str(self.repair_strategy_combo.currentData() or 'drop_parity')

    def _repair_parity(self) -> str:
        return str(self.repair_parity_combo.currentData() or 'auto')

    def _repair_bad_thr(self) -> float:
        return float(self.repair_bad_spin.value())

    def _repair_opts_changed(self, *_args) -> None:
        if self._syncing_cap_ui:
            return
        self.cfg['repair_strategy'] = self._repair_strategy()
        self.cfg['repair_parity'] = self._repair_parity()
        self.cfg['repair_bad_thr'] = self._repair_bad_thr()
        self._refresh_rhythm_ui()
        if self.analysis and self._is_repair_fake60_on():
            self.curve_hint.setText('修复参数已改，正在重算…')
            self._sched_timer.start()

    def _active_fps_cap(self) -> float | None:
        """当前应传入调度表的全局源帧率上限（倍率模式或未开启时返回 None）。"""
        if not self._is_fps_cap_on() or self.mode.current() == 'classic':
            return None
        source_fps = (self.analysis.fps if self.analysis
                      else (self.info.fps if self.info else 60.0)) or 60.0
        return effective_cap_fps(
            source_fps,
            enabled=True,
            mode=str(self.cfg.get('fps_cap_mode', 'half')),
            custom_fps=float(self.cfg.get('fps_cap', 30.0)),
        )

    def _rhythm_mode_changed(self, key: str) -> None:
        self.rhythm_mode.set(key)
        self.cfg['rhythm_mode'] = key
        self.cfg['drba'] = (key == 'drba')
        self._refresh_rhythm_ui()
        if self.analysis:
            self._build_schedule()
            self._render_analysis()

    def _drba_strength_changed(self, *_args) -> None:
        value = self.drba_slider.value() / 100.0
        self.drba_value.setText(f'{self.drba_slider.value()}%')
        self.cfg['drba_strength'] = value
        self._refresh_rhythm_ui()
        if self.analysis:
            self._render_analysis()      # DRBA 仅改变预估耗时，不改调度表

    def _cap_preset_changed(self, *_args) -> None:
        if self._syncing_cap_ui:
            return
        data = self.cap_preset.currentData()
        if data == 'half':
            self.cfg['fps_cap_mode'] = 'half'
            self.cap_custom_row.setVisible(False)
        elif data == 'custom':
            self.cfg['fps_cap_mode'] = 'custom'
            self.cap_custom_row.setVisible(True)
            self.cfg['fps_cap'] = float(self.cap_spin.value())
        else:
            self.cfg['fps_cap_mode'] = 'custom'
            self.cap_custom_row.setVisible(False)
            val = float(data)
            self.cfg['fps_cap'] = val
            self._syncing_cap_ui = True
            self.cap_spin.setValue(val)
            self._syncing_cap_ui = False
        self._refresh_rhythm_ui()
        if self.analysis:
            self._build_schedule()
            self._render_analysis()

    def _cap_spin_changed(self, value: float) -> None:
        if self._syncing_cap_ui:
            return
        self.cfg['fps_cap_mode'] = 'custom'
        self.cfg['fps_cap'] = float(value)
        self._refresh_rhythm_ui()
        if self.analysis:
            self.curve_hint.setText('源帧率上限已改，正在重算…')
            self._sched_timer.start()

    def _drba_conflicts(self) -> bool:
        """DRBA 保护"保持"，去重又先删掉"保持" —— 这两个凑一起是内耗。"""
        return (self._is_drba_on()
                and self.mode.current() in ('target', 'auto'))

    def _refresh_rhythm_ui(self) -> None:
        rhythm = self.rhythm_mode.current()
        self._rhythm_std_hint.setVisible(rhythm == 'standard')
        self._rhythm_drba_box.setVisible(rhythm == 'drba')
        self._rhythm_cap_box.setVisible(rhythm == 'fps_cap')
        self._rhythm_repair_box.setVisible(rhythm == 'repair_fake60')

        # DRBA 提示
        if rhythm == 'drba':
            self.drba_value.setText(f'{self.drba_slider.value()}%')
            cur_model = str(self.model.currentData() or '4.22_lite')
            if not drba.available():
                self.drba_hint.setText(drba.status())
                self.drba_hint.setStyleSheet(f'color: {C["warn"]};')
            elif config.is_gimm_model(cur_model) and self.drba_slider.value() > 0:
                self.drba_hint.setText(
                    '冲突：全量 GIMM-VFI 使用标量时刻，不支持 DRBA。请改选 RIFE / 混合路由，或把强度拉到 0%。')
                self.drba_hint.setStyleSheet(f'color: {C["warn"]};')
            else:
                self.drba_hint.setStyleSheet('')
                if self.drba_slider.value() <= 0:
                    self.drba_hint.setText('强度为 0%，等同关闭 DRBA。')
                elif self._drba_conflicts():
                    self.drba_hint.setText(
                        '注意：去重模式会先删掉重复帧，DRBA 救不回原拍数。保手绘节奏请切到「倍率」。')
                    self.drba_hint.setStyleSheet(f'color: {C["warn"]};')
                elif config.is_hybrid_model(cur_model):
                    self.drba_hint.setText(
                        '混合路由下 DRBA 作用于 RIFE 常规帧，大位移 GIMM 兜底帧使用标量时刻。')
                else:
                    self.drba_hint.setText('强度越高，逐像素插值时刻的偏移越大；适合手绘动画一拍二/三。')

        # 源帧率上限提示
        if rhythm == 'fps_cap':
            src_fps = (self.analysis.fps if self.analysis
                       else (self.info.fps if self.info else 60.0)) or 60.0
            eff = effective_cap_fps(
                src_fps,
                enabled=True,
                mode=str(self.cfg.get('fps_cap_mode', 'half')),
                custom_fps=float(self.cfg.get('fps_cap', 30.0)),
            )
            if self.mode.current() == 'classic':
                self.cap_hint.setText(
                    '注意：「倍率」模式不做抽帧，源帧率上限不会生效；请切到「自动调度」或「目标帧率」。')
                self.cap_hint.setStyleSheet(f'color: {C["warn"]};')
            elif eff is None:
                self.cap_hint.setText(
                    f'当前上限不低于源帧率（{src_fps:g} fps），不会压低帧率。')
                self.cap_hint.setStyleSheet(f'color: {C["warn"]};')
            else:
                self.cap_hint.setStyleSheet('')
                self.cap_hint.setText(
                    f'上限 ≤ {eff:g} fps（结合既有节拍防错位，保留转场、真静止与一拍三/更多；与 DRBA 互斥）。')

        # 伪 60fps 修复提示
        if rhythm == 'repair_fake60':
            cur_model = str(self.model.currentData() or '4.22_lite')
            sched = getattr(self, '_sched', None)
            rep = sched.forensics_report if sched is not None else None
            if self.mode.current() == 'classic':
                self.repair_hint.setText(
                    '注意：「倍率」模式不会抽帧修复，请切到「自动调度」。')
                self.repair_hint.setStyleSheet(f'color: {C["warn"]};')
            elif config.is_rife_model(cur_model):
                self.repair_hint.setText(
                    '提示：当前模型为纯 RIFE，大位移烂帧可能再次补坏，建议改选「混合路由」或「GIMM-VFI-R-P」。')
                self.repair_hint.setStyleSheet(f'color: {C["warn"]};')
            elif self.analysis is None:
                self.repair_hint.setStyleSheet('')
                self.repair_hint.setText('请先点「分析画面」完成 GPU 四通道鉴伪与奇偶锁相。')
            elif rep is None and self._repair_parity() == 'auto':
                self.repair_hint.setText(
                    '当前分析缓存无鉴伪数据：请重跑「分析画面」，或手动指定奇/偶假帧相位。')
                self.repair_hint.setStyleSheet(f'color: {C["warn"]};')
            elif rep is not None and not rep.has_fake_frames and self._repair_parity() == 'auto':
                self.repair_hint.setText(
                    f'未检出明显伪 60fps（鉴伪分 {rep.fake_score:.2f}）；如确为补帧片可手动选定奇/偶相位。')
                self.repair_hint.setStyleSheet(f'color: {C["warn"]};')
            else:
                self.repair_hint.setStyleSheet('')
                repaired = sched.repaired_frames if sched is not None else 0
                g_cnt = sched.repair_gimm_frames if sched is not None else 0
                par_txt = (rep.parity_label if (rep is not None and self._repair_parity() == 'auto')
                           else ('奇数帧' if self._repair_parity() == 'odd' else '偶数帧'))
                if self._repair_strategy() == 'bad_only':
                    self.repair_hint.setText(
                        f'锁定 {par_txt} · 仅重补 {repaired} 帧严重破损（100% 直走 GIMM-VFI-R-P），其余原帧无损保留。')
                else:
                    self.repair_hint.setText(
                        f'锁定 {par_txt} · 全量重补 {repaired} 帧（其中 {g_cnt} 帧高破损强制 GIMM 兜底）。')

    def _hybrid_rife_model(self) -> str:
        return str(self.hybrid_rife_combo.currentData() or '4.22_lite')

    def _hybrid_gimm_profile(self) -> str:
        return str(self.hybrid_gimm_combo.currentData() or 'fast')

    def _hybrid_flow_thr(self) -> float:
        return round(float(self.hybrid_flow_spin.value()) / 100.0, 4)

    def _model_changed(self, *_args) -> None:
        model = str(self.model.currentData() or '4.22_lite')
        h_rife = self._hybrid_rife_model()
        h_gimm = self._hybrid_gimm_profile()
        self.cfg['model'] = model
        self.cfg['hybrid_rife_model'] = h_rife
        self.cfg['hybrid_gimm_profile'] = h_gimm
        self._refresh_model_controls()
        self._refresh_engine_badge()
        self._refresh_rhythm_ui()
        self._refresh_auto_output()
        if self.analysis:
            self._render_analysis()

    def _refresh_model_controls(self) -> None:
        model = str(self.model.currentData() or '4.22_lite')
        is_hybrid = config.is_hybrid_model(model)
        is_gimm_only = config.is_gimm_model(model)
        self.hybrid_box.setVisible(is_hybrid)
        self.dyn_check.setEnabled(not is_gimm_only)
        if is_gimm_only:
            self.dyn_check.setToolTip('GIMM-VFI-R-P 已内置跨分辨率锚定工作引擎，无需按分辨率重建。')
        else:
            self.dyn_check.setToolTip(
                '省构建与磁盘：不再为每个分辨率建一份 RIFE 引擎。'
                '代价是偏离 opt 分辨率时慢 6~12%（1080p 无损失）。')
        if is_hybrid:
            h_rife = self._hybrid_rife_model()
            h_gimm = self._hybrid_gimm_profile()
            w = self.info.width if self.info else 0
            h = self.info.height if self.info else 0
            eff_prof = gimm.effective_profile(h_gimm, w, h)
            w_ds, h_ds = gimm.profile_dims(eff_prof)
            note = f'常规帧走 RIFE {h_rife}，大位移自动切 GIMM {eff_prof.capitalize()}（{w_ds}×{h_ds}，±1 帧迟滞）。'
            if h_gimm == 'quality' and eff_prof == 'fast':
                note += ' 低分辨率自动按 Fast 运行。'
            sched = getattr(self, '_sched', None)
            if sched is not None and sched.hybrid_active_gaps > 0:
                note += (f' 预标 GIMM {sched.hybrid_gimm_gaps} 处'
                         + (f' / 待在线复核 {sched.hybrid_verify_gaps} 处'
                            if sched.hybrid_verify_gaps else '') + '。')
            self.hybrid_hint.setText(note)

    def _engine_mode_changed(self, *_args) -> None:
        self.cfg['engine_mode'] = 'dynamic' if self.dyn_check.isChecked() else 'static'
        self._refresh_engine_badge()
        if self.analysis:
            self._render_analysis()

    def _skip_changed(self, *_args) -> None:
        self.skip_spin.setEnabled(self.skip_check.isChecked())
        self.cfg['skip_static_on'] = self.skip_check.isChecked()
        self.cfg['skip_static'] = float(self.skip_spin.value())

    def _build_output_card(self) -> Card:
        card = Card('输出设置', 'MP4')
        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        self.output_edit = DropEdit('输出路径 · 自动命名')
        self.output_edit.clicked.connect(self._choose_output)
        out_row.addWidget(self.output_edit, 1)
        pick = QPushButton('浏览')
        pick.setToolTip('选择输出路径')
        pick.clicked.connect(self._choose_output)
        out_row.addWidget(pick)
        card.add_layout(out_row)

        self.encoder_combo = QComboBox()
        self.encoder_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.encoder_combo.setMinimumContentsLength(8)
        self.encoder_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        for key, label in config.ENCODER_LABELS.items():
            self.encoder_combo.addItem(label, key)
        saved_enc = str(self.cfg.get('encoder') or 'hevc_nvenc')
        enc_idx = self.encoder_combo.findData(saved_enc)
        if enc_idx >= 0:
            self.encoder_combo.setCurrentIndex(enc_idx)
        self.encoder_combo.currentIndexChanged.connect(self._encoder_changed)
        card.add(FieldRow('编码器', self.encoder_combo))

        cq_box = QWidget()
        cq_row = QHBoxLayout(cq_box)
        cq_row.setContentsMargins(0, 0, 0, 0)
        cq_row.setSpacing(8)
        self.cq_spin = QSpinBox()
        self.cq_spin.setMaximumWidth(96)
        spec = config.ENCODER_SPECS.get(
            str(self.encoder_combo.currentData() or 'hevc_nvenc'),
            config.ENCODER_SPECS['hevc_nvenc'])
        self.cq_spin.setRange(spec[3], spec[4])
        self.cq_spin.setValue(max(spec[3], min(spec[4], int(self.cfg.get('cq', spec[2])))))
        self.cq_spin.setToolTip('数值越小画质越清晰、文件体积越大')
        self.cq_spin.valueChanged.connect(self._cq_changed)
        cq_row.addWidget(self.cq_spin)
        self.cq_hint = QLabel(f'{spec[1]} · 参考 {spec[2]}')
        self.cq_hint.setObjectName('CardHint')
        self.cq_hint.setToolTip('参考值等效于 x264 crf 24，数值越小越清晰')
        cq_row.addWidget(self.cq_hint, 1)
        card.add(FieldRow('质量参数', cq_box))
        return card

    def _encoder_changed(self, *_args) -> None:
        enc = str(self.encoder_combo.currentData() or 'hevc_nvenc')
        spec = config.ENCODER_SPECS.get(enc, config.ENCODER_SPECS['hevc_nvenc'])
        self.cfg['encoder'] = enc
        self.cq_spin.blockSignals(True)
        self.cq_spin.setRange(spec[3], spec[4])
        self.cq_spin.setValue(spec[2])
        self.cq_spin.blockSignals(False)
        self.cfg['cq'] = int(spec[2])
        self.cq_hint.setText(f'{spec[1]} · 参考 {spec[2]}')
        self._refresh_auto_output()

    def _cq_changed(self, value: int) -> None:
        self.cfg['cq'] = int(value)
        self._refresh_auto_output()

    def _build_curve_card(self) -> Card:
        card = Card('帧率时间线')
        card.setObjectName('TimelineCard')
        self.diff_check = QCheckBox('差值放大 ×16')
        self.diff_check.setToolTip('在时间线里显示 |帧n − 帧n-1| 的差分图')
        self.diff_check.toggled.connect(lambda _v: self._show_frame_at(self._pinned_moment))
        self.prev_frame_btn = QPushButton('◀')
        self.prev_frame_btn.setToolTip('上一帧')
        self.prev_frame_btn.clicked.connect(lambda: self._step_frame(-1))
        self.next_frame_btn = QPushButton('▶')
        self.next_frame_btn.setToolTip('下一帧')
        self.next_frame_btn.clicked.connect(lambda: self._step_frame(+1))
        self.edit_regions_btn = QPushButton('区间编辑')
        self.edit_regions_btn.setCheckable(True)
        self.edit_regions_btn.setEnabled(False)
        self.edit_regions_btn.setToolTip(
            '开启后可在曲线上直接拖拽框选区间或拖动边界（自动吸附红线转场）。\n'
            '未开启时也可按住 Shift + 左键拖拽快速新建区间。')
        self.edit_regions_btn.toggled.connect(self._toggle_region_edit)
        self.ui_box_btn = QPushButton('框选 UI')
        self.ui_box_btn.setCheckable(True)
        self.ui_box_btn.setEnabled(False)
        self.ui_box_btn.setToolTip(
            '开启后在预览画面上左键拖拽框选 60fps UI / 血条 / 字幕区域（支持多框）。\n'
            '右键点击某个框可直接删除该框；按 Ctrl+Z 撤销最后画的一个框。\n'
            '渲染时仅在框内检测到 60fps 独立变化时才贴回原帧，无 UI 镜头自动不生效。')
        self.ui_box_btn.toggled.connect(self._toggle_ui_box_mode)
        self.export_btn = QPushButton('导出调度表')
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_schedule)
        self.analyze_btn = QPushButton('分析画面')
        self.analyze_btn.clicked.connect(self._start_analysis)
        for widget in (self.prev_frame_btn, self.next_frame_btn,
                       self.diff_check, self.edit_regions_btn,
                       self.ui_box_btn, self.export_btn, self.analyze_btn):
            widget.setObjectName('Ghost')
            card.header.addWidget(widget)

        body = card.body()
        body.addWidget(divider())
        self.curve = CurveView()
        self.curve.hovered.connect(self._curve_hover)
        self.curve.clicked.connect(self._curve_click)
        self.curve.regionCreated.connect(self._on_region_created)
        self.curve.regionSelected.connect(self._on_region_selected)
        self.curve.regionMoved.connect(self._on_region_moved)
        self.curve.uiBoxAdded.connect(self._on_ui_box_added)
        self.curve.uiBoxRemoved.connect(self._on_ui_box_removed)
        self._fetcher = FrameFetcher(self)
        self._fetcher.ready.connect(self._frame_ready)
        self._fetcher.failed.connect(lambda _i: self.curve.set_loading(False))
        body.addWidget(self.curve, 1)

        # ---- 伪 60fps 自动检出横幅（仅检出时显示，正常视频完全隐藏零干扰）----
        self.forensics_banner = QWidget()
        fb_row = QHBoxLayout(self.forensics_banner)
        fb_row.setContentsMargins(6, 4, 6, 4)
        fb_row.setSpacing(6)
        self.forensics_label = QLabel('')
        self.forensics_label.setObjectName('CardHint')
        self.forensics_label.setStyleSheet(f'color: {C["warn"]}; font-weight: 600;')
        fb_row.addWidget(self.forensics_label, 1)

        self.forensics_fix_all_btn = QPushButton('一键全量修复')
        self.forensics_fix_all_btn.setObjectName('Ghost')
        self.forensics_fix_all_btn.setToolTip(
            '切至「伪60修复（全量重补）」并自动选用「混合路由（RIFE + GIMM-VFI-R-P）」。')
        self.forensics_fix_all_btn.clicked.connect(
            lambda: self._apply_quick_repair('drop_parity'))
        fb_row.addWidget(self.forensics_fix_all_btn)

        self.forensics_fix_bad_btn = QPushButton('仅修破损帧(GIMM)')
        self.forensics_fix_bad_btn.setObjectName('Ghost')
        self.forensics_fix_bad_btn.setToolTip(
            '只重补破损最严重的假帧并 100% 强制走 GIMM-VFI-R-P，其余好帧原样保留！')
        self.forensics_fix_bad_btn.clicked.connect(
            lambda: self._apply_quick_repair('bad_only'))
        fb_row.addWidget(self.forensics_fix_bad_btn)

        self.forensics_jump_btn = QPushButton('定位烂帧')
        self.forensics_jump_btn.setObjectName('Ghost')
        self.forensics_jump_btn.setToolTip('从当前时间线位置跳转到下一处破损假帧')
        self.forensics_jump_btn.clicked.connect(self._jump_next_bad_frame)
        fb_row.addWidget(self.forensics_jump_btn)

        self.forensics_close_btn = QPushButton('×')
        self.forensics_close_btn.setObjectName('Ghost')
        self.forensics_close_btn.setFixedWidth(26)
        self.forensics_close_btn.setToolTip('忽略本次提示')
        self.forensics_close_btn.clicked.connect(self._dismiss_forensics_banner)
        fb_row.addWidget(self.forensics_close_btn)

        self.forensics_banner.setVisible(False)
        card.add(self.forensics_banner)

        # ---- 紧凑单行手动区间编辑条（无区间且未开编辑态时隐藏）----
        self.override_bar = QWidget()
        ov_row = QHBoxLayout(self.override_bar)
        ov_row.setContentsMargins(0, 2, 0, 0)
        ov_row.setSpacing(6)
        self.ov_combo = QComboBox()
        self.ov_combo.setMinimumWidth(190)
        self.ov_combo.currentIndexChanged.connect(self._ov_combo_changed)
        ov_row.addWidget(self.ov_combo, 1)

        self.ov_mode = QComboBox()
        for key, label in (
            ('native', '原帧率（全保留）'),
            ('auto', '自动（不限上限）'),
            ('cap', '指定上限'),
            ('static', '强制静止'),
        ):
            self.ov_mode.addItem(label, key)
        self.ov_mode.currentIndexChanged.connect(self._ov_mode_changed)
        ov_row.addWidget(self.ov_mode)

        self.ov_fps_spin = QDoubleSpinBox()
        self.ov_fps_spin.setRange(1.0, 240.0)
        self.ov_fps_spin.setDecimals(2)
        self.ov_fps_spin.setSingleStep(1.0)
        self.ov_fps_spin.setSuffix(' fps')
        self.ov_fps_spin.setValue(30.0)
        self.ov_fps_spin.valueChanged.connect(self._ov_fps_changed)
        ov_row.addWidget(self.ov_fps_spin)

        self.ov_del_btn = QPushButton('删除')
        self.ov_del_btn.setObjectName('Ghost')
        self.ov_del_btn.clicked.connect(self._ov_delete_selected)
        ov_row.addWidget(self.ov_del_btn)

        self.ov_clear_btn = QPushButton('清空')
        self.ov_clear_btn.setObjectName('Ghost')
        self.ov_clear_btn.clicked.connect(self._ov_clear_all)
        ov_row.addWidget(self.ov_clear_btn)

        self.override_bar.setVisible(False)
        card.add(self.override_bar)

        details = QHBoxLayout()
        self.curve_hint = QLabel('')
        self.curve_hint.setObjectName('CardHint')
        details.addWidget(self.curve_hint)
        details.addStretch(1)
        self.hover_label = QLabel('')
        self.hover_label.setObjectName('CardHint')
        details.addWidget(self.hover_label)
        card.add_layout(details)
        body.addWidget(divider())

        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.tile_out = StatTile('输出帧数')
        self.tile_keep = StatTile('保留原帧')
        self.tile_insert = StatTile('插值帧')
        self.tile_frozen = StatTile('转场冻结')
        self.tile_time = StatTile('预计耗时')
        for tile in (self.tile_out, self.tile_keep, self.tile_insert,
                     self.tile_frozen, self.tile_time):
            stats.addWidget(tile, 1)
        card.add_layout(stats)
        return card

    def _build_run_card(self) -> Card:
        card = Card()
        row = QHBoxLayout()
        row.setSpacing(8)
        self.status_label = QLabel('等待导入视频')
        self.status_label.setObjectName('Mono')
        row.addWidget(self.status_label)
        self.spinner = Spinner(self)
        row.addWidget(self.spinner)
        row.addStretch(1)

        self.log_btn = QPushButton('查看日志')
        self.log_btn.setCheckable(True)
        self.log_btn.toggled.connect(self._set_log_visible)
        row.addWidget(self.log_btn)
        self.open_dir_btn = QPushButton('打开输出目录')
        self.open_dir_btn.clicked.connect(self._open_output_dir)
        row.addWidget(self.open_dir_btn)

        self.cancel_btn = QPushButton('取消')
        self.cancel_btn.setObjectName('Danger')
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_run)
        row.addWidget(self.cancel_btn)

        self.run_btn = QPushButton('开始补帧')
        self.run_btn.setObjectName('Primary')
        self.run_btn.setMinimumWidth(132)
        self.run_btn.clicked.connect(self._start_run)
        row.addWidget(self.run_btn)
        card.add_layout(row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        card.add(self.progress)

        # 未用调度表时的醒目提示（不再只是一行日志）
        self.run_hint = QLabel('')
        self.run_hint.setObjectName('CardHint')
        self.run_hint.setWordWrap(True)
        self.run_hint.setVisible(False)
        card.add(self.run_hint)
        return card

    def _build_log_card(self) -> Card:
        card = Card('运行日志')
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName('Log')
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        card.add(self.log_view)
        return card

    def _set_log_visible(self, visible: bool) -> None:
        self.workspace_view.setCurrentWidget(self.log_panel if visible else self.timeline_panel)
        self.log_btn.setText('返回时间线' if visible else '查看日志')
        if visible:
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    # ================================================================ 状态
    def _restore_form(self) -> None:
        key = self.cfg.get('model') or config.DEFAULTS['model']
        index = self.model.findData(key)
        if index >= 0:
            self.model.setCurrentIndex(index)
        hr_idx = self.hybrid_rife_combo.findData(
            self.cfg.get('hybrid_rife_model') or config.DEFAULTS['hybrid_rife_model'])
        if hr_idx >= 0:
            self.hybrid_rife_combo.setCurrentIndex(hr_idx)
        hg_idx = self.hybrid_gimm_combo.findData(
            self.cfg.get('hybrid_gimm_profile') or config.DEFAULTS['hybrid_gimm_profile'])
        if hg_idx >= 0:
            self.hybrid_gimm_combo.setCurrentIndex(hg_idx)
        self._refresh_model_controls()
        mode = self.cfg.get('mode') or 'classic'
        if mode not in ('classic', 'auto', 'target', 'csv'):
            mode = 'classic'
        self.mode.set(mode)
        self._mode_changed(mode)
        self._refresh_dup_hint()
        self.skip_spin.setEnabled(self.skip_check.isChecked())
        self._update_gpu_badge()
        assets = config.assets_root(self.cfg)
        ok = (assets / 'runtime' / 'cuda13').is_dir()
        self.assets_badge.setText(
            f'运行环境{"就绪" if ok else "缺失"}')
        self.assets_badge.setObjectName('BadgeGood' if ok else 'BadgeWarn')
        self.assets_badge.setToolTip(str(assets))
        self._repolish(self.assets_badge)

    def _update_gpu_badge(self) -> None:
        """异步取显卡型号：以前是同步 subprocess（最多等 6 秒，窗口会晚出现）。"""
        self.gpu_badge.setText('GPU 检测中…')
        proc = QProcess(self)
        _quiet(proc)
        proc.finished.connect(lambda _c, _s, p=proc: self._gpu_badge_done(p))
        proc.start('nvidia-smi', ['--query-gpu=name,memory.total',
                                 '--format=csv,noheader'])
        self._gpu_proc = proc

    def _gpu_badge_done(self, proc=None) -> None:
        if proc is not None and proc is not self._gpu_proc:
            _drop(proc)
            return
        proc, self._gpu_proc = self._gpu_proc, None
        try:
            text = (bytes(proc.readAllStandardOutput()).decode('utf-8', 'replace')
                    if proc else '')
        except RuntimeError:
            text = ''
        if proc:
            _drop(proc)
        name = '未检测到 GPU'
        lines = [line for line in text.strip().splitlines() if line.strip()]
        if lines:
            parts = [part.strip() for part in lines[0].split(',')]
            name = ' · '.join(parts[:2])
        self.gpu_badge.setText(name)
        self.gpu_badge.setToolTip(name)

    def _refresh_engine_badge(self) -> None:
        model = str(self.model.currentData() or '4.22_lite')
        h_rife = self._hybrid_rife_model()
        h_gimm = self._hybrid_gimm_profile()
        gimm_prof = config.gimm_profile_for(model, h_gimm)
        if gimm_prof is not None:
            w = self.info.width if self.info else 0
            h = self.info.height if self.info else 0
            eff_prof = gimm.effective_profile(gimm_prof, w, h)
            if not gimm.available(eff_prof):
                self.engine_badge.setText('GIMM 资产缺失')
                self.engine_badge.setObjectName('BadgeWarn')
                self.engine_badge.setToolTip(gimm.status(eff_prof))
                self._repolish(self.engine_badge)
                return
        if not self.info:
            if config.is_gimm_model(model) and gimm_prof is not None:
                ready = gimm.engines_ready(gimm_prof)
                self.engine_badge.setText('引擎已缓存' if ready else '待构建引擎')
                self.engine_badge.setObjectName('BadgeGood' if ready else 'BadgeWarn')
                self.engine_badge.setToolTip(gimm.status(gimm_prof))
            else:
                self.engine_badge.setText('引擎 —')
                self.engine_badge.setObjectName('Badge')
                self.engine_badge.setToolTip('导入视频后检查引擎缓存')
            self._repolish(self.engine_badge)
            return
        from ..adapters import engines
        pred = engines.predict(
            model, self.info.width, self.info.height,
            dynamic=self.dyn_check.isChecked(),
            hybrid_rife=h_rife, hybrid_gimm=h_gimm,
        )
        if pred.seconds == 0.0 and pred.confident:
            self.engine_badge.setText('引擎已缓存')
            self.engine_badge.setObjectName('BadgeGood')
            self.engine_badge.setToolTip(pred.detail)
        else:
            self.engine_badge.setText('待构建引擎')
            self.engine_badge.setObjectName('BadgeWarn')
            self.engine_badge.setToolTip(pred.detail)
        self._repolish(self.engine_badge)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _set_skin(self, name: str) -> None:
        self.cfg['theme'] = name
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(activate(name))
        self.skin_btn.setText(THEME_NAMES[name])
        self.mode.apply_theme()
        self.rhythm_mode.apply_theme()
        self.curve.apply_theme()
        self.spinner.apply_theme()
        self._refresh_rhythm_ui()
        if hasattr(self, 'forensics_label'):
            self.forensics_label.setStyleSheet(f'color: {C["warn"]}; font-weight: 600;')
        if self.analysis:
            self._render_analysis()

    def _mode_changed(self, mode: str) -> None:
        self.mode.set(mode)
        self.cfg['mode'] = mode
        self.mult_row.setVisible(mode == 'classic')
        self.target_row.setVisible(mode == 'target')
        # 倍率模式不跳重复帧，重复阈值不起作用，藏起来免得误调
        self.dup_row.setVisible(mode != 'classic')
        if mode == 'target' and self.info:
            if self.target_spin.value() < self.info.fps - 1e-6:
                self.target_spin.setValue(round(self.info.fps * 2, 3))
        hints = {
            'classic': '按整数倍均匀插帧。',
            'target': '非整数倍率可能带来画面节奏不均。',
            'auto': '替换重复帧，保留源帧率与时长。',
            'csv': '分析后按生成的 CSV 调度表补帧。',
        }
        self.mode_hint.setText(hints.get(mode, ''))
        self._refresh_rhythm_ui()
        self._refresh_engine_badge()
        if self.analysis:
            self._render_analysis()

    def _refresh_dup_hint(self) -> None:
        if self.dup_row.hint_label is not None:
            self.dup_row.hint_label.setText(
                '自适应时仅作上限' if self.adapt_check.isChecked() else '低于视为重复帧')

    def _adapt_changed(self, *_args) -> None:
        self.cfg['dup_adaptive'] = self.adapt_check.isChecked()
        self._refresh_dup_hint()
        self.schedule_path = None
        if self.analysis:
            self._build_schedule()
            self._render_analysis()

    def _schedule_signature(self) -> tuple:
        info = self.info
        cap = self._active_fps_cap()
        active_ov = () if self.mode.current() == 'classic' else tuple(self._overrides)
        return (
            str(info.path) if info else '',
            getattr(info, 'frames', None),
            round(self.analysis.fps, 4) if self.analysis else 0.0,
            self.mode.current(),
            self._target_fps(),
            round(self.dup_spin.value(), 4),
            round(self.scene_spin.value(), 4),
            self.adapt_check.isChecked(),
            round(self.local_peak_spin.value(), 3),
            round(self.fade_drift_spin.value(), 3),
            round(self.cadence_spin.value(), 3),
            self.static_protect_check.isChecked(),
            int(self.static_run_spin.value()),
            self.camera_comp_check.isChecked(),
            self.b2_only_check.isChecked(),
            round(self.shake_protect_spin.value(), 2),
            self._hybrid_flow_thr(),
            self.rhythm_mode.current(),
            round(cap, 4) if cap is not None else None,
            self._repair_strategy() if self._is_repair_fake60_on() else '',
            self._repair_parity() if self._is_repair_fake60_on() else '',
            round(self._repair_bad_thr(), 3) if self._is_repair_fake60_on() else 0.0,
            active_ov,
        )

    def _schedule_numbers(self) -> dict | None:
        sched = getattr(self, '_sched', None)
        if sched is None:
            return None
        rows = sched.rows()
        infer_insert = sum(
            count for pos, (_idx, count) in enumerate(rows[:-1])
            if rows[pos + 1][0] not in sched.static_keep
        )
        return {'keep': len(sched.keep), 'insert': sum(sched.insert.values()),
                'infer_insert': infer_insert,
                'cuts': sched.cuts, 'holds': sched.holds,
                'dups': sched.dups, 'statics': sched.statics,
                'total': sched.total_frames, 'duration': sched.duration}

    def _build_schedule(self) -> None:
        """把分析结果落成权威调度表：渲染阶段照表执行，不再自己判定。"""
        if not self.analysis or not self.info:
            return
        # 自动调度模式的输出帧率就是源帧率（ratio 1.0）：
        # 丢掉重复帧、在原位置补一帧真的，帧数与时长都不变
        target = self._target_fps() or (self.info.fps or 60.0)
        cap_fps = self._active_fps_cap()
        repair_mode = (
            self._repair_strategy()
            if (self._is_repair_fake60_on() and self.mode.current() != 'classic')
            else None
        )
        active_ov = () if self.mode.current() == 'classic' else self._overrides
        self._schedule_sig = self._schedule_signature()
        try:
            sched = schedule_build.build(
                self.analysis.diffs,
                fps=self.analysis.fps,
                out_fps=float(target),
                dup_thr=self.dup_spin.value(),
                scene_thr=self.scene_spin.value(),
                adaptive=self.adapt_check.isChecked(),
                chroma=self.analysis.chroma or None,
                box_diffs=self.analysis.box_diffs or None,
                peak_tiles=self.analysis.peak_tiles or None,
                signed_diffs=self.analysis.signed_diffs or None,
                anchor_peaks=self.analysis.anchor_peaks or None,
                flow_res=self.analysis.flow_res or None,
                cam_mag=self.analysis.cam_mag or None,
                cam_jerk=self.analysis.cam_jerk or None,
                flow_valid=self.analysis.flow_valid or None,
                flow_p98=self.analysis.flow_p98 or None,
                local_peak_thr=float(self.local_peak_spin.value()),
                fade_drift_thr=float(self.fade_drift_spin.value()),
                cadence_ratio=float(self.cadence_spin.value()),
                static_min_run=int(self.static_run_spin.value()),
                static_protect=self.static_protect_check.isChecked(),
                camera_comp=self.camera_comp_check.isChecked(),
                b2_only=self.b2_only_check.isChecked(),
                shake_protect_thr=float(self.shake_protect_spin.value()),
                fps_cap=cap_fps,
                overrides=active_ov,
                hybrid_flow_thr=self._hybrid_flow_thr(),
                forensics=self.analysis.forensics,
                repair_mode=repair_mode,
                repair_parity=self._repair_parity(),
                repair_bad_thr=self._repair_bad_thr(),
            )
        except Exception as exc:  # noqa: BLE001
            self.schedule_path = None
            self._append_log(f'调度表生成失败：{exc}')
            return
        self._sched = sched
        csv_target = config.OUTPUT_DIR / (self.info.path.stem + '.schedule.csv')
        try:
            sched.write_csv(csv_target)
        except OSError as exc:
            self.schedule_path = None
            self._append_log(f'调度表写入失败：{exc}')
            return
        self.schedule_path = csv_target
        rule = ('伪60修复·仅修破损' if repair_mode == 'bad_only' else
                '伪60修复·全量重补' if repair_mode == 'drop_parity' else
                ('镜头自适应·仅B2光流' if (self.adapt_check.isChecked() and self.b2_only_check.isChecked()) else
                 '镜头自适应' if self.adapt_check.isChecked() else '全局阈值'))
        if cap_fps is not None and repair_mode is None:
            rule += f' · 上限≤{cap_fps:g}fps'
        if active_ov:
            rule += f' · 手动{len(active_ov)}段'
        summary = (len(sched.keep), sched.dups, sched.statics,
                   sched.cuts, sched.total_frames, rule)
        if getattr(self, '_sched_summary', None) != summary:
            self._sched_summary = summary
            self._append_log(
                f'调度表（{rule}）：保留 {len(sched.keep)} 帧，运动重复 {sched.dups} 处，'
                f'真静止 {sched.statics} 处，转场 {sched.cuts} 处 → 输出 {sched.total_frames} 帧 / '
                f'{sched.duration:.2f}s')

    def _rebuild_schedule_now(self) -> None:
        if self.analysis:
            self._build_schedule()
            self._render_analysis()

    def _thresholds_changed(self) -> None:
        self.cfg['dup_threshold'] = self.dup_spin.value()
        self.cfg['scene_threshold'] = self.scene_spin.value()
        if self.analysis:
            # 曲线和调度表必须一起更新，否则画面上是旧判定、成片是新判定
            self.curve_hint.setText('判定参数已改，正在重算…')
            self._sched_timer.start()

    # ================================================================ 输入
    def _choose_input(self) -> None:
        start = self.cfg.get('last_input_dir') or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, '选择源视频', start,
            '视频 (*.mp4 *.mkv *.mov *.m4v *.ts *.m2ts *.webm *.avi);;所有文件 (*)')
        if path:
            self._set_input(path)

    def _set_input(self, path: str | Path) -> None:
        if not path:
            return
        path = str(path)
        if not Path(path).is_file():
            return
        self.cfg['last_input_dir'] = str(Path(path).parent)
        self.drop.setText(Path(path).name)
        self.drop.edit.setToolTip(path)
        self.analysis = None
        self._sched = None
        self.schedule_path = None
        self._overrides = []
        self._selected_override = -1
        self._last_saved_diffs_csv = None
        self._last_saved_forensics_csv = None
        self._analysis_forensics = None
        self._forensics_dismissed = False
        self._forensics_bad_frames = []
        self.forensics_banner.setVisible(False)
        if self._fetcher is not None:
            self._fetcher.cancel()
        self.curve.set_loading(False)
        self.export_btn.setEnabled(False)
        self.edit_regions_btn.setChecked(False)
        self.edit_regions_btn.setEnabled(False)
        self.ui_box_btn.setChecked(False)
        self.ui_box_btn.setEnabled(False)
        self._ui_boxes = []
        self.curve.set_ui_boxes([])
        self.ui_clear_btn.setEnabled(False)
        self.curve.clear()
        self._refresh_override_bar()
        self.curve_hint.clear()
        self.hover_label.clear()
        self._pinned_moment = 0.0
        for tile in (self.tile_keep, self.tile_insert, self.tile_frozen,
                     self.tile_out, self.tile_time):
            tile.reset()
        self.info = None
        for label in (self.src_res, self.src_fps, self.src_frames, self.src_codec):
            label.setText('—')
        self._start_probe(path)

    def _start_probe(self, path: str) -> None:
        """异步 ffprobe：探测几百毫秒内完成，但界面不能因此卡住。"""
        if self._probe_proc is not None:
            try:
                self._probe_proc.finished.disconnect()   # 先断信号，避免回调打到新进程
            except (RuntimeError, TypeError):
                pass
            self._probe_proc.kill()
            _drop(self._probe_proc)
            self._probe_proc = None
        try:
            command = media.probe_command(path)
        except Exception as exc:  # noqa: BLE001
            self._probe_failed(str(exc))
            return
        self.status_label.setText('读取视频信息…')
        self.spinner.start()
        self._busy_start('读取中…')
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.SeparateChannels)
        _quiet(proc)
        proc.finished.connect(
            lambda code, _s, p=proc: self._probe_finished(code, path, p))
        proc.start(command[0], command[1:])
        self._probe_proc = proc

    def _probe_finished(self, code: int, path: str, proc=None) -> None:
        if proc is not None and proc is not self._probe_proc:
            _drop(proc)                         # 已被新文件取代
            return
        proc, self._probe_proc = self._probe_proc, None
        try:
            text = (bytes(proc.readAllStandardOutput()).decode('utf-8', 'replace')
                    if proc else '')
        except RuntimeError:
            text = ''
        if proc:
            _drop(proc)
        self.spinner.stop()
        self._busy_end()
        if code != 0 or not text.strip():
            self._probe_failed('ffprobe 没有返回可用的流信息')
            return
        try:
            info = media.parse_probe_json(text, path)
        except Exception as exc:  # noqa: BLE001
            self._probe_failed(str(exc))
            return
        self.info = info
        self._apply_probe(info)

    def _probe_failed(self, message: str) -> None:
        self.spinner.stop()
        self._busy_end()
        self.info = None
        for label in (self.src_res, self.src_fps, self.src_frames, self.src_codec):
            label.setText('—')
        self.status_label.setText('读取视频失败')
        self.curve.set_empty_message('读取视频失败', '请选择其他源视频。')
        self._refresh_engine_badge()
        self._append_log(f'探测失败：{message}')
        QMessageBox.warning(self, '探测失败', message)

    def _apply_probe(self, info) -> None:
        self.status_label.setText('源视频已就绪')
        self.curve.set_empty_message('等待分析', '点击「分析画面」查看有效帧率与转场。')
        self.src_res.setText(f'{self.info.width}×{self.info.height}')
        self.src_fps.setText(f'{self.info.fps:g} fps')
        self.src_frames.setText(f'{self.info.frames:,}')
        self.src_codec.setText(
            f'{self.info.codec or "?"} {self.info.bit_depth}bit')
        # 换片必须重新命名：以前只在留空时补，导致处理第二部片时
        # 还挂着上一部片的名字（甚至上一部片的目录）
        if self.info.path != self._output_for or not self.output_edit.text():
            self._output_custom = False
            self.output_edit.setText(str(self._suggest_output()))
            self._output_for = self.info.path
        self._refresh_model_controls()
        self._refresh_engine_badge()
        self._refresh_rhythm_ui()
        self._append_log(f'已载入：{self.info.path.name} · {self.info.summary}')
        if self.info.codec == 'av1':
            self._append_log('注意：AV1 源不在支持范围（cuvid OBU 解析不可靠）。')

        # 匹配源视频历史分析缓存（校验大小/修改时间/分辨率/帧率），命中即自动恢复曲线与手动区间
        cached = analysis_store.load_cache(self.info.path, info=self.info)
        if cached is not None:
            self.analysis = cached.analysis
            self._overrides = list(cached.overrides)
            self._selected_override = 0 if self._overrides else -1
            self._ui_boxes = list(cached.ui_boxes)
            self.curve.set_ui_boxes(self._ui_boxes)
            self.ui_clear_btn.setEnabled(bool(self._ui_boxes))
            self._last_saved_diffs_csv = cached.diffs_file
            self._last_saved_forensics_csv = cached.forensics_file
            self._forensics_dismissed = False
            self._forensics_bad_frames = []
            self.export_btn.setEnabled(True)
            self.edit_regions_btn.setEnabled(True)
            self.ui_box_btn.setEnabled(True)
            ov_note = f'（含 {len(self._overrides)} 个手动区间）' if self._overrides else ''
            self.status_label.setText(f'已自动载入历史分析{ov_note}')
            self._append_log(
                f'命中历史缓存：自动恢复 {self.analysis.total_frames} 帧分析数据{ov_note} '
                f'· {cached.backend}')
            self._build_schedule()
            self._render_analysis()
            sched = getattr(self, '_sched', None)
            rep = sched.forensics_report if sched is not None else None
            if rep is not None and rep.has_fake_frames:
                self._append_log(
                    f'⚠ 检测到伪 60fps 补帧痕迹：鉴伪分 {rep.fake_score:.2f} · '
                    f'假帧相位 {rep.parity_label} · 可疑烂帧 {len(rep.top_bad_frames(None, self._repair_bad_thr()))} 处')
        else:
            legacy_ov = analysis_store.inspect_legacy_overrides(
                self.info.path, info=self.info)
            if legacy_ov is not None:
                self._overrides = list(legacy_ov)
                self._selected_override = 0 if self._overrides else -1
                ov_note = f'（已保留 {len(self._overrides)} 个手动区间）' if self._overrides else ''
                self.status_label.setText(f'旧版缓存需重跑分析以升级双通道{ov_note}')
                self.curve.set_empty_message(
                    '发现旧版单通道缓存',
                    f'请点击「分析画面」升级为 B0+B2 双通道分析{ov_note}。')
                self._append_log(
                    f'检测到旧版（v1）单通道缓存，请重跑「分析画面」升级为 B0+B2 双通道{ov_note}。')

    def _tick_busy(self) -> None:
        if self._busy_started:
            elapsed = time.perf_counter() - self._busy_started
            self.status_label.setText(f'分析中… {elapsed:.1f}s')

    def _busy_start(self, text: str) -> None:
        if not hasattr(self, '_busy'):
            self._busy = BusyBar(self.progress)
        self._busy.start(text)
        self.progress.setTextVisible(True)

    def _busy_end(self) -> None:
        if getattr(self, '_busy', None) is not None:
            self._busy.stop()
        self.progress.setTextVisible(False)

    def _warn_no_schedule(self) -> None:
        """没用上调度表时的醒目提示（状态栏 + 卡片里的黄字 + 日志）。"""
        message = ('未使用调度表：这次走的是引擎内部的全局阈值（纯亮度）判定，'
                   '镜头自适应和色度兜底都不会生效。想要精确判定，请先点「分析画面」。')
        self.run_hint.setText('⚠ ' + message)
        self.run_hint.setStyleSheet(f'color: {C["warn"]};')
        self.run_hint.setVisible(True)
        self.status_label.setText('注意：未使用调度表')
        self._append_log('⚠ ' + message)

    def _clear_run_hint(self) -> None:
        self.run_hint.setVisible(False)
        self.run_hint.clear()

    def _suggest_output(self) -> Path:
        if not self.info:
            return config.OUTPUT_DIR / 'out.mp4'
        suffix = config.output_suffix(
            str(self.model.currentData() or '4.22_lite'),
            hybrid_rife=self._hybrid_rife_model(),
            hybrid_gimm=self._hybrid_gimm_profile(),
            encoder=str(self.encoder_combo.currentData() or 'hevc_nvenc'),
            cq=int(self.cq_spin.value()),
        )
        return self.info.path.with_name(f'{self.info.path.stem}_{suffix}.mp4')

    def _refresh_auto_output(self) -> None:
        if self.info is not None and not self._output_custom:
            self.output_edit.setText(str(self._suggest_output()))
            self._output_for = self.info.path

    def _choose_output(self) -> None:
        start = self.cfg.get('last_output_dir') or str(config.OUTPUT_DIR)
        current = self.output_edit.text() or str(self._suggest_output())
        path, _ = QFileDialog.getSaveFileName(
            self, '输出文件', current, 'MP4 (*.mp4)')
        if path:
            if not path.lower().endswith('.mp4'):
                path += '.mp4'
            self.cfg['last_output_dir'] = str(Path(path).parent)
            self.output_edit.setText(path)
            self._output_for = self.info.path if self.info else None
            self._output_custom = True

    # ================================================================ 分析
    def _start_analysis(self) -> None:
        if not self.info:
            QMessageBox.information(self, '先选文件', '请先选择源视频。')
            return
        if self._analysis_proc:
            return
        try:
            command = media.analysis_command(self.info.path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, '无法分析', str(exc))
            return
        self._analysis_diffs = []
        self._analysis_u = []
        self._analysis_v = []
        self._analysis_box = []
        self._analysis_peak = []
        self._analysis_signed = []
        self._analysis_anchor = []
        self._analysis_flow_res = []
        self._analysis_cam_mag = []
        self._analysis_cam_jerk = []
        self._analysis_flow_valid = []
        self._analysis_flow_p98 = []
        self._analysis_forensics = None
        self._analysis_buf = LineBuffer()
        self._analysis_csv = None
        self._analysis_forensics_csv = None
        # 优先走引擎（NVDEC + CUDA 差分，和渲染同一把尺子，实测快 1.6x）
        python = self._python_exe()
        if python and not self._force_ffmpeg_analysis:
            self._analysis_backend = 'engine'
            self._analysis_csv = analysis_store.diffs_path(self.info.path)
            self._analysis_csv.parent.mkdir(parents=True, exist_ok=True)
            if self.forensics_check.isChecked():
                self._analysis_forensics_csv = analysis_store.forensics_path(self.info.path)
            proc = QProcess(self)
            proc.setWorkingDirectory(str(config.PROJECT))
            proc.setProcessChannelMode(QProcess.SeparateChannels)
            _quiet(proc)
            proc.readyReadStandardOutput.connect(self._analysis_stdout)
            proc.readyReadStandardError.connect(self._analysis_stderr)
            proc.finished.connect(self._analysis_finished)
            argv = analyze_engine.command(
                python, self.info.path, self._analysis_csv,
                forensics_csv=self._analysis_forensics_csv)
            proc.start(argv[0], argv[1:])
            self._analysis_proc = proc
            self._analysis_started = time.perf_counter()
            self._append_log(
                '分析后端：引擎（NVDEC + CUDA 全分辨率'
                + (' + GPU 伪60鉴伪' if self._analysis_forensics_csv else '') + '）')
            self.spinner.start()
            self._busy_start('分析中…')
            self._busy_started = time.perf_counter()
            if not getattr(self, '_busy_linked', False):
                self._busy_timer.timeout.connect(self._tick_busy)
                self._busy_linked = True
            self._busy_timer.start()
            return
        self._analysis_backend = 'ffmpeg'
        self._analysis_err = LineBuffer()
        self._analysis_started = time.perf_counter()
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setText('分析中…')
        self.spinner.start()
        self._busy_start('分析中…')
        self._busy_started = time.perf_counter()
        if not getattr(self, '_busy_linked', False):
            self._busy_timer.timeout.connect(self._tick_busy)
            self._busy_linked = True
        self._busy_timer.start()
        self.status_label.setText('正在分析画面…')
        self.curve.set_empty_message('正在分析画面', '可在底部查看进度。')
        self._append_log('开始分析：480p 逐帧差异 + 转场统计…')

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.SeparateChannels)
        _quiet(proc)
        proc.readyReadStandardOutput.connect(self._analysis_stdout)
        proc.readyReadStandardError.connect(self._analysis_stderr)
        proc.finished.connect(self._analysis_finished)
        proc.errorOccurred.connect(
            lambda err: self._append_log(f'分析进程异常：{err}'))
        proc.start(command[0], command[1:])
        self._analysis_proc = proc

    def _analysis_stdout(self) -> None:
        if not self._analysis_proc:
            return
        for line in self._analysis_buf.feed(bytes(self._analysis_proc.readAllStandardOutput())):
            if self._analysis_backend == 'engine':
                if line.startswith('ANALYZE_PROGRESS '):
                    try:
                        import json
                        event = json.loads(line.split(' ', 1)[1])
                        total = self.info.frames if self.info else 0
                        if total:
                            self._busy_end()
                            self.progress.setValue(
                                min(1000, int(1000 * event.get('index', 0) / total)))
                    except ValueError:
                        pass
                continue
            parsed = media.parse_signal_line(line)
            if parsed is None:
                continue
            key, value = parsed
            if key == 'YAVG':
                self._analysis_diffs.append(value)
            elif key == 'UAVG':
                self._analysis_u.append(value)
            elif key == 'VAVG':
                self._analysis_v.append(value)

    def _analysis_stderr(self) -> None:
        if not self._analysis_proc:
            return
        for line in self._analysis_err.feed(bytes(self._analysis_proc.readAllStandardError())):
            frame = media.parse_progress_line(line)
            if frame is not None and self.info and self.info.frames:
                self._busy_end()          # 有进度就切回确定模式
                self.progress.setValue(
                    min(1000, int(1000 * frame / max(1, self.info.frames))))

    def _analysis_finished(self, code: int, _status) -> None:
        proc, self._analysis_proc = self._analysis_proc, None
        if proc:
            _drop(proc)
        self._busy_timer.stop()
        self.spinner.stop()
        self._busy_end()
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText('分析画面')
        elapsed = time.perf_counter() - self._analysis_started

        if self._analysis_backend == 'engine':
            data = self._read_engine_csv()
            if code == 0 and len(data.diffs) >= 10:
                self._analysis_diffs = data.diffs
                self._analysis_u = list(data.chroma)
                self._analysis_v = [0.0] * len(data.diffs)
                self._analysis_box = data.box_diffs
                self._analysis_peak = data.peak_tiles
                self._analysis_signed = data.signed_diffs
                self._analysis_anchor = data.anchor_peaks
                self._analysis_flow_res = data.flow_res
                self._analysis_cam_mag = data.cam_mag
                self._analysis_cam_jerk = data.cam_jerk
                self._analysis_flow_valid = data.flow_valid
                self._analysis_flow_p98 = data.flow_p98
                f_path, self._analysis_forensics_csv = self._analysis_forensics_csv, None
                self._last_saved_forensics_csv = f_path
                self._analysis_forensics = (
                    analyze_engine.read_forensics(f_path) if f_path is not None else None)
                self._forensics_dismissed = False
                self._forensics_bad_frames = []
                self._apply_analysis(elapsed, 'engine')
                return
            # 引擎不可用（显卡/驱动/依赖缺失）→ 退回 ffmpeg，别让用户卡死
            self._append_log('引擎分析失败，回退到 ffmpeg（480p）')
            self._force_ffmpeg_analysis = True
            self._start_analysis()
            return

        if code != 0 or len(self._analysis_diffs) < 10:
            self.status_label.setText('分析失败')
            self.curve.set_empty_message('分析失败', '查看日志了解详情，或再次分析。')
            self._append_log(f'分析失败（exit={code}，样本 {len(self._analysis_diffs)} 帧）')
            return
        self._apply_analysis(elapsed, 'ffmpeg')

    def _apply_analysis(self, elapsed: float, backend: str) -> None:
        self._force_ffmpeg_analysis = False
        n = min(len(self._analysis_diffs), len(self._analysis_u), len(self._analysis_v))
        self.analysis = media.Analysis(
            diffs=self._analysis_diffs,
            fps=self.info.fps if self.info else 60.0,
            total_frames=len(self._analysis_diffs) + 1,
            chroma=[self._analysis_u[i] + self._analysis_v[i] for i in range(n)],
            box_diffs=list(self._analysis_box),
            peak_tiles=list(self._analysis_peak),
            signed_diffs=list(self._analysis_signed),
            anchor_peaks=list(self._analysis_anchor),
            flow_res=list(self._analysis_flow_res),
            cam_mag=list(self._analysis_cam_mag),
            cam_jerk=list(self._analysis_cam_jerk),
            flow_valid=list(self._analysis_flow_valid),
            flow_p98=list(self._analysis_flow_p98),
            forensics=self._analysis_forensics)
        self._overrides = normalize_overrides(
            self._overrides, self.analysis.total_frames)
        if self._selected_override >= len(self._overrides):
            self._selected_override = len(self._overrides) - 1
        self.export_btn.setEnabled(True)
        self.edit_regions_btn.setEnabled(True)
        self.ui_box_btn.setEnabled(True)
        self.progress.setValue(0)
        if self.info is not None:
            saved = analysis_store.save_cache(
                self.info.path,
                self.analysis,
                info=self.info,
                backend=backend,
                overrides=self._overrides,
                ui_boxes=self._ui_boxes,
                diffs_csv=self._last_saved_diffs_csv,
                forensics_csv=self._last_saved_forensics_csv,
            )
            if saved is not None:
                self._append_log(f'已保存分析历史缓存：{saved.name}')
        rule = ('引擎·全分辨率双通道（B0+B2）' if (backend == 'engine' and self._analysis_flow_res) else
                '引擎·全分辨率多特征' if (backend == 'engine' and self._analysis_box) else
                '引擎·全分辨率' if backend == 'engine' else 'ffmpeg·480p')
        self.status_label.setText(f'分析完成 · {elapsed:.1f}s')
        self._append_log(
            f'分析完成：{len(self._analysis_diffs) + 1} 帧 / {elapsed:.1f}s · {rule}')
        self._build_schedule()
        self._render_analysis()
        sched = getattr(self, '_sched', None)
        rep = sched.forensics_report if sched is not None else None
        if rep is not None and rep.has_fake_frames:
            self._append_log(
                f'⚠ 检测到伪 60fps 补帧痕迹：鉴伪分 {rep.fake_score:.2f} · '
                f'假帧相位 {rep.parity_label} · 可疑烂帧 {len(rep.top_bad_frames(None, self._repair_bad_thr()))} 处')

    def _read_engine_csv(self) -> analyze_engine.EngineDiffs:
        """引擎导出的 CSV（兼容 3 列与 7 列多特征）→ EngineDiffs。"""
        path, self._analysis_csv = self._analysis_csv, None
        self._last_saved_diffs_csv = path
        if not path:
            return analyze_engine.EngineDiffs()
        return analyze_engine.read_analysis(path)

    def _target_fps(self) -> float | None:
        """当前模式下要用的目标帧率；自动调度/调度表返回 None。"""
        mode = self.mode.current()
        if mode == 'classic':
            source = (self.info.fps if self.info else None) or 60.0
            return round(source * self.mult_spin.value(), 3)
        if mode == 'target':
            return float(self.target_spin.value())
        return None

    def _dedupe(self) -> bool:
        """是否跳过重复帧。经典模式不跳；调度表本来就是按保留帧生成的。"""
        return self.mode.current() != 'classic'

    def _render_analysis(self) -> None:
        if not self.analysis:
            return
        # 曲线必须和"真正送进引擎的判定"同源：先确保调度表是最新的
        if getattr(self, '_schedule_sig', None) != self._schedule_signature():
            self._build_schedule()
        sched = getattr(self, '_sched', None)
        dup = self.dup_spin.value()
        scene = self.scene_spin.value()
        target = self._target_fps()
        stats = self.analysis.stats(dup, scene, target, self._dedupe())
        duration = (self.analysis.total_frames / self.analysis.fps)
        hold = sched.hold_mask if sched is not None else None
        change = [not h for h in hold] if hold else None
        cuts_mask = sched.cut_mask if sched is not None else None
        xs, ys = self.analysis.curve(dup, change=change, cuts=cuts_mask)
        density = self.analysis.histogram(dup, scene, hold=hold)
        self.curve.set_data(xs, ys, stats['out_fps'], duration, density,
                            source_fps=self.analysis.fps)
        cap_fps = self._active_fps_cap()
        self.curve.set_cap_fps(cap_fps)
        if sched is not None:
            fps = self.analysis.fps or 60.0
            self.curve.set_cuts([i / fps for i, c in enumerate(sched.cut_mask) if c])
        else:
            self.curve.set_cuts(stats['cuts'])
        self.curve.set_overrides(
            self._overrides, self.analysis.fps or 60.0, self._selected_override)
        self._refresh_forensics_ui()
        self._refresh_override_bar()
        self._refresh_rhythm_ui()
        is_repair = self._is_repair_fake60_on() and self.mode.current() != 'classic'
        rule = ('伪60修复·仅修破损' if (is_repair and self._repair_strategy() == 'bad_only') else
                '伪60修复·全量重补' if is_repair else
                ('镜头自适应·仅B2光流' if (self.adapt_check.isChecked() and self.b2_only_check.isChecked()) else
                 '镜头自适应' if self.adapt_check.isChecked() else '全局阈值'))
        if cap_fps is not None and not is_repair:
            rule += f' · 源上限≤{cap_fps:g}fps'
        if self._overrides and self.mode.current() != 'classic':
            rule += f' · 手动{len(self._overrides)}段'
        if sched is not None and sched.hold_mask:
            total_gaps = max(1, len(sched.hold_mask))
            dup_pct = sched.dups / total_gaps * 100
            static_pct = sched.statics / total_gaps * 100
            detail = (f'{rule} · 重复 {dup_pct:.0f}% · 真静止 {static_pct:.0f}%'
                      if sched.statics else f'{rule}判定重复占 {dup_pct:.0f}%')
        else:
            detail = f'{rule}判定重复占 {stats["dup_ratio"] * 100:.0f}%'
        self.curve_hint.setText(
            f'0.5 秒镜头内滑窗 · 目标 {stats["out_fps"]:g}fps · {detail}')
        if target and stats['invalid']:
            self.target_hint.setText('低于源帧率')
            self.target_hint.setStyleSheet(f'color: {C["bad"]};')
        elif target:
            self.target_hint.setText(f'×{stats["ratio"]:.2f}')
            self.target_hint.setStyleSheet(f'color: {C["muted"]};')
        else:
            self.target_hint.setText('')

        numbers = self._schedule_numbers()
        if numbers:
            # 面板直接显示调度表的真实判定，避免和日志/渲染不一致
            stats = dict(stats)
            stats['keep_all'] = numbers['keep']
            stats['insert'] = numbers['insert']
            stats['frozen'] = numbers['cuts']
            stats['total'] = numbers['total']
            stats['cuts'] = list(range(numbers['cuts']))
            stats['dup_ratio'] = numbers['holds'] / max(1, stats['total'])
        self.tile_keep.set(f'{stats["keep_all"]:,}')
        self.tile_keep.caption.setText(
            f'保留原帧 · {stats["keep_all"] / max(1, stats["total"]) * 100:.0f}%')
        self.tile_insert.set(f'{stats["insert"]:,}', C['curve'])
        self.tile_frozen.set(f'{stats["frozen"]:,}', C['cut'])
        self.tile_out.set(f'{stats["total"]:,}')
        self.tile_out.caption.setText(
            f'输出帧数 · {stats["total"] / max(1e-6, stats["out_fps"]):.2f}s')
        width = self.info.width if self.info else 2560
        height = self.info.height if self.info else 1440
        from ..adapters import engines
        from ..application import estimate as estimate_mod
        drba_on = self._is_drba_on()
        model = str(self.model.currentData() or '4.22_lite')
        h_rife = self._hybrid_rife_model()
        h_gimm = self._hybrid_gimm_profile()
        dynamic = self.dyn_check.isChecked()
        build = engines.predict(
            model, width, height, dynamic,
            hybrid_rife=h_rife, hybrid_gimm=h_gimm)
        # 只有"已缓存"或"同形状有实测"才把构建时间算进总数；未知就不算，也不猜
        lead = estimate_mod.STARTUP_SECONDS + (build.seconds or 0.0)
        note = build.detail if build.seconds else ('首次构建耗时未知，未计入'
                                                   if build.seconds is None else '')
        infer_insert = numbers['infer_insert'] if numbers else stats['insert']
        est_numbers = {'keep': stats['keep_all'] + (stats['insert'] - infer_insert),
                       'insert': infer_insert}
        gimm_ratio = None
        if self._is_repair_fake60_on() and self._repair_strategy() == 'bad_only':
            gimm_ratio = 1.0
        elif sched is not None and sched.hybrid_active_gaps > 0 and sched.hybrid_verify_gaps == 0:
            gimm_ratio = sched.hybrid_gimm_gaps / float(sched.hybrid_active_gaps)
        seconds = estimate_mod.estimate_seconds(
            est_numbers, width, height, model, drba=drba_on, startup=lead,
            hybrid_rife=h_rife, hybrid_gimm=h_gimm, gimm_ratio=gimm_ratio)
        self.tile_time.set(_human(seconds))
        self.tile_time.setToolTip(estimate_mod.explain(
            est_numbers, width, height, model, drba=drba_on,
            startup=lead, note=note,
            hybrid_rife=h_rife, hybrid_gimm=h_gimm, gimm_ratio=gimm_ratio))
        self._refresh_model_controls()

    def _curve_hover(self, moment: float, value: float) -> None:
        # 悬停只更新读数，不移动帧预览（预览改为点击定位）
        self.hover_label.setText(f'{moment:.1f} s · {value:.0f} fps')

    def _curve_click(self, moment: float, value: float) -> None:
        """点击曲线：画面就地铺在时间线底层，曲线作为半透明遮罩叠在上面。"""
        self._pinned_moment = float(moment)
        self.hover_label.setText(f'定位 {moment:.2f} s · {value:.0f} fps')
        self._show_frame_at(moment)

    # ------------------------------------------------------------ 伪 60fps 鉴伪横幅与快捷修复

    def _refresh_forensics_ui(self) -> None:
        sched = getattr(self, '_sched', None)
        rep = sched.forensics_report if sched is not None else None
        fps = (self.analysis.fps if self.analysis else 60.0) or 60.0
        if rep is None or not (rep.has_fake_frames or self._is_repair_fake60_on()):
            self._forensics_bad_frames = []
            self.forensics_banner.setVisible(False)
            self.curve.set_bad_frames([])
            return
        thr = self._repair_bad_thr()
        self._forensics_bad_frames = sorted(rep.top_bad_frames(limit=None, min_score=thr))
        self.curve.set_bad_frames([f / fps for f, _s in self._forensics_bad_frames])
        if rep.has_fake_frames and not self._forensics_dismissed:
            scope = '' if rep.is_fake else '局部'
            self.forensics_label.setText(
                f'⚠ 检出{scope}伪 60fps（鉴伪分 {rep.fake_score:.2f} · 假帧：{rep.parity_label} · '
                f'破损 ≥{thr:.2f} 共 {len(self._forensics_bad_frames)} 帧）')
            self.forensics_jump_btn.setEnabled(bool(self._forensics_bad_frames))
            self.forensics_banner.setVisible(True)
        else:
            self.forensics_banner.setVisible(False)

    def _apply_quick_repair(self, strategy: str) -> None:
        """一键切至「伪60修复」，若当前模型为纯 RIFE 则自动切到「混合路由」。"""
        if self.mode.current() == 'classic':
            self._mode_changed('auto')
        cur_model = str(self.model.currentData() or '4.22_lite')
        if config.is_rife_model(cur_model):
            idx_hyb = self.model.findData('hybrid')
            if idx_hyb >= 0:
                self.model.setCurrentIndex(idx_hyb)
        self._syncing_cap_ui = True
        try:
            idx_s = self.repair_strategy_combo.findData(strategy)
            if idx_s >= 0:
                self.repair_strategy_combo.setCurrentIndex(idx_s)
            idx_p = self.repair_parity_combo.findData('auto')
            if idx_p >= 0:
                self.repair_parity_combo.setCurrentIndex(idx_p)
            self.cfg['repair_strategy'] = strategy
            self.cfg['repair_parity'] = 'auto'
        finally:
            self._syncing_cap_ui = False
        self._rhythm_mode_changed('repair_fake60')
        label = '仅修破损帧（直走 GIMM）' if strategy == 'bad_only' else '全量重补（混合路由）'
        self._append_log(f'已切换至「伪60修复 · {label}」并启用混合路由，可直接点「开始补帧」。')

    def _jump_next_bad_frame(self) -> None:
        frames = self._forensics_bad_frames
        if not frames or not self.info:
            return
        fps = self.info.fps or 60.0
        current = round(self._pinned_moment * fps)
        pos = bisect_right(frames, current, key=lambda item: item[0]) % len(frames)
        frame_idx, score = frames[pos]
        self._pinned_moment = frame_idx / fps
        self._show_frame_at(self._pinned_moment)
        self.status_label.setText(
            f'烂帧 #{pos + 1}/{len(frames)} · 第 {frame_idx} 帧（伪帧分 {score:.2f}）')

    def _dismiss_forensics_banner(self) -> None:
        self._forensics_dismissed = True
        self.forensics_banner.setVisible(False)

    # ------------------------------------------------------------ 曲线手动区间

    def _toggle_region_edit(self, enabled: bool) -> None:
        if enabled and self.ui_box_btn.isChecked():
            self.ui_box_btn.setChecked(False)
        self.curve.set_edit_mode(enabled)
        self._refresh_override_bar()
        if enabled:
            self.hover_label.setText('区间编辑态：左键拖拽框选新区间，或拖动已有区间边界（靠近红线自动吸附）')

    def _toggle_ui_box_mode(self, enabled: bool) -> None:
        if enabled and self.edit_regions_btn.isChecked():
            self.edit_regions_btn.setChecked(False)
        self.curve.set_ui_box_mode(enabled)
        if enabled and self.analysis is not None:
            if self._pinned_moment is None:
                mid = (self.analysis.total_frames / max(1.0, self.analysis.fps)) * 0.5
                self._pinned_moment = mid
                self._show_frame_at(mid)
            self.status_label.setText('UI 框选模式：在预览画面上拖拽框选 60fps UI 区域')

    def _on_ui_box_added(self, x0: float, y0: float, x1: float, y1: float) -> None:
        box = UiBox(x0, y0, x1, y1).normalized()
        if box is None:
            return
        self._ui_boxes = normalize_ui_boxes(self._ui_boxes + [box])
        self.curve.set_ui_boxes(self._ui_boxes)
        self.ui_clear_btn.setEnabled(bool(self._ui_boxes))
        if self.info is not None:
            analysis_store.save_ui_boxes(self.info.path, self._ui_boxes)
        if self.ui_protect_combo.currentData() == 'off':
            idx = self.ui_protect_combo.findData('boxes')
            if idx >= 0:
                self.ui_protect_combo.setCurrentIndex(idx)
        self.status_label.setText(f'已添加 UI 保护框（共 {len(self._ui_boxes)} 个）')
        self._append_log(
            f'添加 UI 保护框 #{len(self._ui_boxes)}：'
            f'({box.x0:.3f}, {box.y0:.3f}) - ({box.x1:.3f}, {box.y1:.3f})')

    def _clear_ui_boxes(self) -> None:
        self._ui_boxes = []
        self.curve.set_ui_boxes([])
        self.ui_clear_btn.setEnabled(False)
        if self.info is not None:
            analysis_store.save_ui_boxes(self.info.path, [])
        self.status_label.setText('已清除全部 UI 保护框')

    def _on_ui_box_removed(self, idx: int) -> None:
        if not (0 <= idx < len(self._ui_boxes)):
            return
        self._ui_boxes.pop(idx)
        self.curve.set_ui_boxes(self._ui_boxes)
        self.ui_clear_btn.setEnabled(bool(self._ui_boxes))
        if self.info is not None:
            analysis_store.save_ui_boxes(self.info.path, self._ui_boxes)
        self.status_label.setText(f'已删除 UI 保护框（剩余 {len(self._ui_boxes)} 个）')

    def _undo_last_ui_box(self) -> None:
        if not self._ui_boxes:
            return
        self._on_ui_box_removed(len(self._ui_boxes) - 1)

    def _format_override_entry(self, idx: int, ov: RateOverride, fps: float) -> str:
        t0 = ov.start_frame / fps
        t1 = ov.end_frame / fps
        if ov.mode == 'native':
            tag = f'原{fps:g}fps'
        elif ov.mode == 'cap':
            tag = f'≤{ov.resolved_cap(fps):g}fps'
        elif ov.mode == 'static':
            tag = '静止'
        else:
            tag = '自动'
        return f'#{idx + 1}  {t0:.2f}–{t1:.2f}s ({ov.start_frame}–{ov.end_frame}帧) · {tag}'

    def _refresh_override_bar(self) -> None:
        has_an = self.analysis is not None
        show = has_an and (self.edit_regions_btn.isChecked() or bool(self._overrides))
        self.override_bar.setVisible(show)
        if not show:
            return
        fps = (self.analysis.fps if self.analysis else 60.0) or 60.0
        self._syncing_override_bar = True
        try:
            self.ov_combo.clear()
            if not self._overrides:
                self.ov_combo.addItem('拖拽曲线空白处添加手动区间（自动吸附转场红线）', -1)
                self.ov_combo.setEnabled(False)
                self.ov_mode.setEnabled(False)
                self.ov_fps_spin.setVisible(False)
                self.ov_del_btn.setEnabled(False)
                self.ov_clear_btn.setEnabled(False)
                return
            self.ov_combo.setEnabled(True)
            for idx, ov in enumerate(self._overrides):
                self.ov_combo.addItem(self._format_override_entry(idx, ov, fps), idx)
            sel = (self._selected_override
                   if 0 <= self._selected_override < len(self._overrides) else 0)
            self._selected_override = sel
            self.ov_combo.setCurrentIndex(sel)
            ov = self._overrides[sel]
            self.ov_mode.setEnabled(True)
            mode_idx = self.ov_mode.findData(ov.mode)
            if mode_idx >= 0:
                self.ov_mode.setCurrentIndex(mode_idx)
            is_cap = (ov.mode == 'cap')
            self.ov_fps_spin.setVisible(is_cap)
            self.ov_fps_spin.setEnabled(is_cap)
            if is_cap:
                self.ov_fps_spin.setValue(ov.resolved_cap(fps))
            self.ov_del_btn.setEnabled(True)
            self.ov_clear_btn.setEnabled(True)
        finally:
            self._syncing_override_bar = False

    def _persist_overrides(self) -> None:
        if self.info is not None and self.analysis is not None:
            analysis_store.save_overrides(
                self.info.path,
                self._overrides,
                total_frames=self.analysis.total_frames,
            )

    def _apply_override_change(self, new_list: list[RateOverride],
                               select_target: RateOverride | None = None) -> None:
        if not self.analysis:
            return
        self._overrides = normalize_overrides(new_list, self.analysis.total_frames)
        if select_target is not None and self._overrides:
            # 寻找新区间（或最接近它起点的区间）作为选中项
            best_idx = min(
                range(len(self._overrides)),
                key=lambda i: (
                    abs(self._overrides[i].start_frame - select_target.start_frame)
                    + abs(self._overrides[i].end_frame - select_target.end_frame)
                ),
            )
            self._selected_override = best_idx
        elif self._selected_override >= len(self._overrides):
            self._selected_override = len(self._overrides) - 1
        self._persist_overrides()
        self._build_schedule()
        self._render_analysis()

    def _on_region_created(self, t0: float, t1: float) -> None:
        if not self.analysis:
            return
        fps = self.analysis.fps or 60.0
        total = self.analysis.total_frames
        f0 = max(0, min(int(round(min(t0, t1) * fps)), total - 1))
        f1 = max(f0 + 1, min(int(round(max(t0, t1) * fps)), total))
        # 智能默认策略：开了全局「源帧率上限」或「伪60修复」时，框选默认保护纯特效/原画段为原帧率；
        # 没开全局上限时，框选默认将该段压到压制帧率的一半。
        if self._is_fps_cap_on() or self._is_repair_fake60_on():
            created = RateOverride(f0, f1, 'native', None)
        else:
            created = RateOverride(f0, f1, 'cap', round(fps / 2.0, 3))
        self._apply_override_change(self._overrides + [created], select_target=created)

    def _on_region_selected(self, idx: int) -> None:
        self._selected_override = idx if 0 <= idx < len(self._overrides) else -1
        self._refresh_override_bar()

    def _on_region_moved(self, idx: int, t0: float, t1: float) -> None:
        if not self.analysis or not (0 <= idx < len(self._overrides)):
            return
        fps = self.analysis.fps or 60.0
        total = self.analysis.total_frames
        f0 = max(0, min(int(round(min(t0, t1) * fps)), total - 1))
        f1 = max(f0 + 1, min(int(round(max(t0, t1) * fps)), total))
        old = self._overrides[idx]
        updated = RateOverride(f0, f1, old.mode, old.fps)
        # 移到列表末尾再规整，保证拖动的这段优先覆盖被它压到的旧区间
        new_list = [o for i, o in enumerate(self._overrides) if i != idx] + [updated]
        self._apply_override_change(new_list, select_target=updated)

    def _ov_combo_changed(self, combo_idx: int) -> None:
        if self._syncing_override_bar or not self.analysis:
            return
        if not (0 <= combo_idx < len(self._overrides)):
            return
        self._selected_override = combo_idx
        self.curve.set_overrides(
            self._overrides, self.analysis.fps or 60.0, self._selected_override)
        self._refresh_override_bar()
        # 切换下拉时同步预览该区间起点画面，方便肉眼核对
        fps = self.analysis.fps or 60.0
        self._pinned_moment = self._overrides[combo_idx].start_frame / fps
        self._show_frame_at(self._pinned_moment)

    def _ov_mode_changed(self, *_args) -> None:
        if self._syncing_override_bar or not self.analysis:
            return
        idx = self._selected_override
        if not (0 <= idx < len(self._overrides)):
            return
        mode = str(self.ov_mode.currentData() or 'native')
        old = self._overrides[idx]
        fps = self.analysis.fps or 60.0
        new_fps = (old.resolved_cap(fps) if mode == 'cap' else None)
        updated = RateOverride(old.start_frame, old.end_frame, mode, new_fps)
        new_list = list(self._overrides)
        new_list[idx] = updated
        self._apply_override_change(new_list, select_target=updated)

    def _ov_fps_changed(self, value: float) -> None:
        if self._syncing_override_bar or not self.analysis:
            return
        idx = self._selected_override
        if not (0 <= idx < len(self._overrides)):
            return
        old = self._overrides[idx]
        if old.mode != 'cap':
            return
        updated = RateOverride(old.start_frame, old.end_frame, 'cap', float(value))
        new_list = list(self._overrides)
        new_list[idx] = updated
        self._apply_override_change(new_list, select_target=updated)

    def _ov_delete_selected(self) -> None:
        idx = self._selected_override
        if not (0 <= idx < len(self._overrides)):
            return
        new_list = [o for i, o in enumerate(self._overrides) if i != idx]
        self._selected_override = min(idx, len(new_list) - 1)
        self._apply_override_change(new_list)

    def _ov_clear_all(self) -> None:
        if not self._overrides:
            return
        self._selected_override = -1
        self._apply_override_change([])

    def _step_frame(self, delta: int) -> None:
        if not self.info:
            return
        fps = self.info.fps or 30.0
        index = int(round(self._pinned_moment * fps)) + delta
        index = max(0, min(index, max(0, self.info.frames - 1)))
        self._pinned_moment = index / fps
        self._show_frame_at(self._pinned_moment)

    def _show_frame_at(self, moment: float) -> None:
        """异步取该时刻的画面铺到时间线背景：点击不再卡 0.4 秒。"""
        if not self.info or self._fetcher is None:
            return
        fps = self.info.fps or 30.0
        index = max(0, min(int(round(moment * fps)),
                           max(0, self.info.frames - 1)))
        width = 960
        height = max(2, round(width * self.info.height
                             / max(1, self.info.width) / 2) * 2)
        self.curve.set_loading(True)
        self._fetcher.request(str(self.info.path), fps, index, width, height,
                              diff=self.diff_check.isChecked())

    def _frame_ready(self, index: int, pix, dy: float, dc: float) -> None:
        self.curve.set_loading(False)
        if pix is not None and not pix.isNull():
            self.curve.set_frame(pix)
        self._update_frame_label(index, dy, dc)

    def _update_frame_label(self, index: int, dy: float, dc: float) -> None:
        """时间线里的读数：帧号 / 时间 / 亮度差 / 色度差 / 局部峰值 / 调度判定。"""
        fps = (self.info.fps if self.info else 30.0) or 30.0
        total = (self.info.frames - 1) if self.info else 0
        extra = ''
        sched = getattr(self, '_sched', None)
        gap_idx = index - 1
        if index <= 0:
            text = '第 0 帧（没有上一帧可比）'
        elif sched is not None and 0 <= gap_idx < len(sched.hold_mask):
            is_cam = bool(sched.cam_mask and gap_idx < len(sched.cam_mask)
                          and sched.cam_mask[gap_idx])
            is_shake = bool(sched.shake_mask and gap_idx < len(sched.shake_mask)
                            and sched.shake_mask[gap_idx])
            if sched.cut_mask[gap_idx]:
                text = '转场（冻结）'
            elif sched.static_mask and sched.static_mask[gap_idx]:
                text = '真静止（复制跳过）'
            elif is_shake:
                text = '剧烈震屏（保留原帧率）'
            elif sched.hold_mask[gap_idx]:
                text = '重复帧（运镜穿透）' if is_cam else '重复帧（去重插值）'
            elif sched.protected_mask and sched.protected_mask[gap_idx] and dy <= 1.0:
                text = '局部/渐变保护（保留）'
            else:
                text = '有效变化（保留）'
            if (self.analysis and self.analysis.cam_mag
                    and gap_idx < len(self.analysis.cam_mag)
                    and self.analysis.cam_mag[gap_idx] >= 0.35):
                cm = self.analysis.cam_mag[gap_idx]
                extra += f' · 镜头 {cm:.1f}px'
                if is_shake and self.analysis.cam_jerk and gap_idx < len(self.analysis.cam_jerk):
                    extra += f' · 急转 {self.analysis.cam_jerk[gap_idx]:.1f}px'
                elif (self.analysis.flow_res and gap_idx < len(self.analysis.flow_res)
                      and self.analysis.flow_res[gap_idx] >= 0.0):
                    extra += f' · 残差 {self.analysis.flow_res[gap_idx]:.2f}px'
            elif (self.analysis and self.analysis.peak_tiles
                    and gap_idx < len(self.analysis.peak_tiles)):
                pt = self.analysis.peak_tiles[gap_idx]
                extra = f' · 局部峰 {pt:.1f}'
        elif dy <= 0.30 and dc <= 4.0:
            text = '重复/保持'
        elif dy <= 0.30:
            text = '颜色跳变（不算重复）'
        elif dy <= 1.00:
            text = '近似静止'
        elif dy <= 2.00:
            text = '慢速运动'
        else:
            text = '正常运动'
        if index > 0 and dc > 4.0 and dy > 0.30 and sched is None:
            text += '（颜色在变）'
        if (sched is not None and sched.forensics_report is not None
                and 0 <= index < len(sched.forensics_report.s_fused)):
            fs = sched.forensics_report.s_fused[index]
            if fs >= 0.20:
                extra += f' · 伪帧分 {fs:.2f}'
        self.hover_label.setText(
            f'帧 {index}/{total} · {index / fps:.2f}s · '
            f'|ΔY| {dy:.2f} · |ΔU|+|ΔV| {dc:.1f}{extra} → {text}')

    def _export_schedule(self) -> None:
        if not self.analysis:
            return
        default = str(config.OUTPUT_DIR / (
            (self.info.path.stem if self.info else 'schedule') + '.schedule.csv'))
        path, _ = QFileDialog.getSaveFileName(
            self, '导出调度表', default, 'CSV (*.csv)')
        if not path:
            return
        if getattr(self, '_sched', None) is None:
            self._build_schedule()
        sched = self._sched
        sched.write_csv(Path(path))
        keep, insert = len(sched.keep), sum(sched.insert.values())
        self.schedule_path = Path(path)
        self._append_log(f'调度表已导出：{keep} 行 / 插值 {insert} 帧 → {path}')

    # ================================================================ 运行
    def _start_run(self) -> None:
        if self._run_proc:
            return
        if not self.info:
            QMessageBox.information(self, '先选文件', '请先选择源视频。')
            return
        output = self.output_edit.text().strip()
        if not output:
            output = str(self._suggest_output())
            self.output_edit.setText(output)
        output_path = Path(output)
        if output_path.suffix.lower() != '.mp4':
            QMessageBox.warning(self, '输出格式', '输出必须是 .mp4。')
            return
        stale_output: Path | None = None
        if output_path.exists():
            answer = QMessageBox.question(
                self, '文件已存在', f'{output_path.name} 已存在，覆盖吗？')
            if answer != QMessageBox.Yes:
                return
            # 别在这里删：进程启动失败就把用户原来的文件弄丢了。
            # 等 waitForStarted 成功后再删（见下面）。
            stale_output = output_path

        python = self._python_exe()
        if not python:
            QMessageBox.critical(
                self, '缺少解释器',
                '找不到带 PySide6/CuPy 的 Python。请检查 .venv 或 config.json 的 python 字段。')
            return

        # 调度表模式要先确定 CSV 落在哪里（涉及文件系统，留在界面层）
        mode = self.mode.current()
        csv_target = None
        csv_exists = False
        if mode == 'csv':
            if not self.analysis:
                QMessageBox.information(self, '需要调度表', render.CSV_MISSING_ERROR)
                return
            csv_target = config.OUTPUT_DIR / (self.info.path.stem + '.schedule.csv')
            csv_exists = csv_target.is_file()
            if not csv_exists:
                # 没有现成的表就按当前判定规则生成一张（和曲线同源）
                if getattr(self, '_sched', None) is None:
                    self._build_schedule()
                self._sched.write_csv(csv_target)
            self.schedule_path = csv_target

        # 参数可能在分析之后被改过，这里补一次，避免拿旧表渲染
        if self.analysis and getattr(self, '_schedule_sig', None) != self._schedule_signature():
            self._build_schedule()

        cur_model = str(self.model.currentData() or '4.22_lite')
        h_rife = self._hybrid_rife_model()
        h_gimm = self._hybrid_gimm_profile()
        gimm_prof = config.gimm_profile_for(cur_model, h_gimm)
        eff_gimm_prof = (
            gimm.effective_profile(gimm_prof, self.info.width, self.info.height)
            if gimm_prof is not None else None
        )
        gimm_ok = gimm.available(eff_gimm_prof) if eff_gimm_prof is not None else True
        gimm_msg = gimm.status(eff_gimm_prof) if eff_gimm_prof is not None else ''

        plan = render.plan_render(render.RenderOptions(
            mode=mode,
            source=self.info.path,
            output=output_path,
            model=cur_model,
            encoder=str(self.encoder_combo.currentData() or 'hevc_nvenc'),
            cq=int(self.cq_spin.value()),
            dup_thr=float(self.dup_spin.value()),
            scene_thr=float(self.scene_spin.value()),
            source_fps=self.info.fps or 60.0,
            multiplier=int(self.mult_spin.value()),
            target_fps=self._target_fps(),
            dynamic_engine=self.dyn_check.isChecked(),
            skip_static=(float(self.skip_spin.value())
                         if self.skip_check.isChecked() else 0.0),
            drba=self._is_drba_on(),
            drba_strength=self.drba_slider.value() / 100.0,
            fps_cap_enabled=self._is_fps_cap_on(),
            repair_fake60_enabled=self._is_repair_fake60_on(),
            has_overrides=bool(self._overrides),
            hybrid_rife_model=h_rife,
            hybrid_gimm_profile=h_gimm,
            hybrid_flow_thr=self._hybrid_flow_thr(),
            gimm_available=gimm_ok,
            gimm_reason=gimm_msg,
            drba_available=drba.available(),
            drba_reason=drba.status(),
            schedule=(self.schedule_path
                      if self.schedule_path and self.schedule_path.is_file() else None),
            schedule_valid=(getattr(self, '_schedule_sig', None)
                            == self._schedule_signature()),
            csv_target=csv_target,
            csv_exists=csv_exists,
            ui_protect_mode=str(self.ui_protect_combo.currentData() or 'off'),
            ui_boxes=tuple(self._ui_boxes),
            ui_diff_thr=float(self.ui_diff_spin.value()),
        ))
        if plan.error is not None:
            QMessageBox.warning(self, plan.error.title, plan.error.message)
            return
        if self.analysis and not plan.used_schedule:
            # 引擎自搜用的是另一套规则（无自适应、无局部 p90、无色度闸门），
            # 和面板/曲线显示的判定不一致。宁可停下来，也不偷偷换一套结果。
            QMessageBox.warning(
                self, '调度表缺失',
                '分析结果在，但调度表没写出来，无法保证引擎按面板的判定执行。\n'
                '请重新点一次「分析画面」。')
            return
        if plan.used_schedule and self._sched is not None:
            self._append_log(
                f'引擎按调度表执行：保留 {len(self._sched.keep)} 帧 / '
                f'插值 {sum(self._sched.insert.values())} 帧')
        elif not self.analysis:
            self._append_log('引擎自搜（未做画面分析）')
        for note in plan.notes:
            self._append_log(note)
        if plan.used_schedule:
            self._clear_run_hint()
        if plan.warnings:
            self._warn_no_schedule()
        args = plan.args
        self.cfg['target_fps'] = float(self.target_spin.value())
        self.cfg['mult'] = int(self.mult_spin.value())
        config.save(self.cfg)      # 每次开跑都落盘：崩溃也不丢设置

        self._run_output = output_path
        self._run_total = 0
        self._run_current = 0
        self._run_started = time.perf_counter()
        self._run_last_render = self._run_started
        self._run_buf = LineBuffer()
        self._run_err = LineBuffer()
        self._cancel_requested = False
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.status_label.setText('启动中…')
        self._set_running(True)
        # 不清曲线：保留画面节奏图，改成在上面画进度线
        self.curve.set_playhead(0.0)
        self._append_log('—' * 28)
        self._append_log(f'运行：{self.info.path.name} → {output_path.name}')
        self._append_log(f'模式 {mode} · 模型 {self.model.currentData()} · '
                         f'CQ {self.cq_spin.value()}')

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.SeparateChannels)
        proc.readyReadStandardOutput.connect(self._run_stdout)
        proc.readyReadStandardError.connect(self._run_stderr)
        proc.finished.connect(self._run_finished)
        proc.errorOccurred.connect(
            lambda err: self._append_log(f'进程异常：{err}'))
        env = os.environ.copy()
        env.setdefault('PYTHONIOENCODING', 'utf-8')
        env['PYTHONUNBUFFERED'] = '1'
        _quiet(proc)
        proc.setProcessEnvironment(_to_env(env))
        proc.setWorkingDirectory(str(config.PROJECT))
        proc.start(python, [str(config.interp_script())] + args)
        if not proc.waitForStarted(8000):
            self._append_log('引擎进程启动失败')
            self.status_label.setText('启动失败')
            self._set_running(False)
            _drop(proc)
            return
        if stale_output is not None:
            stale_output.unlink(missing_ok=True)     # 确认起得来，才覆盖旧文件
        self._run_proc = proc

    def _python_exe(self) -> str | None:
        """优先 pythonw：子进程不再弹出黑窗口，管道照样能读。"""
        candidates = []
        configured = (self.cfg.get('python') or '').strip()
        if configured:
            candidates += [configured,
                           str(Path(configured).with_name('pythonw.exe'))]
        for base in (config.PROJECT / '.venv' / 'Scripts',
                     Path(r'D:\RIFE-env\Scripts')):
            candidates += [str(base / 'pythonw.exe'), str(base / 'python.exe')]
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return candidate
        return None

    def _run_stdout(self) -> None:
        if not self._run_proc:
            return
        import json
        for line in self._run_buf.feed(bytes(self._run_proc.readAllStandardOutput())):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith('RIFE_PROGRESS '):
                try:
                    event = json.loads(stripped[len('RIFE_PROGRESS '):])
                except ValueError:
                    continue
                self._handle_event(event)
                continue
            self._append_log(stripped)

    def _run_stderr(self) -> None:
        if not self._run_proc:
            return
        for line in self._run_err.feed(bytes(self._run_proc.readAllStandardError())):
            text = line.strip()
            if text:
                self._append_log('! ' + text)

    def _handle_event(self, event: dict) -> None:
        phase = event.get('phase')
        if phase == 'source':
            self._append_log(
                f'源 {event.get("width")}×{event.get("height")} '
                f'{event.get("fps_in")}fps → 输出 {event.get("fps_out")}fps')
        elif phase == 'render':
            total = int(event.get('total') or 0)
            current = int(event.get('current') or 0)
            self._run_total = total or self._run_total
            self._run_current = current
            src = event.get('src')
            if src is not None:
                span = (self.info.frames if self.info and self.info.frames
                        else int(event.get('src_total') or 0))
                if span:
                    self.curve.set_playhead(int(src) / span)
            if self._run_total:
                self.progress.setValue(
                    min(1000, int(1000 * current / self._run_total)))
                now = time.perf_counter()
                spent = now - self._run_started
                if current > 0 and spent > 1.0:
                    rate = current / spent
                    remaining = (self._run_total - current) / rate if rate else 0
                    self.status_label.setText(
                        f'{current}/{self._run_total} · '
                        f'{rate:.1f} 帧/秒 · 剩余 {_human(remaining)}')
                self._run_last_render = now
        elif phase == 'done':
            self.status_label.setText('完成')
        elif phase == 'engine':
            self._append_log('TensorRT 引擎就绪')

    def _run_finished(self, code: int, _status) -> None:
        proc, self._run_proc = self._run_proc, None
        if proc:
            _drop(proc)
        self._set_running(False)
        for line in self._run_buf.flush():
            if line.strip():
                self._append_log(line.strip())
        for line in self._run_err.flush():
            if line.strip():
                self._append_log('! ' + line.strip())
        elapsed = time.perf_counter() - self._run_started
        self.curve.set_playhead(None)
        if getattr(self, '_cancel_requested', False):
            self._cancel_requested = False
            self.status_label.setText('已取消')
            self._append_log(f'已取消（用时 {_human(elapsed)}）')
            return
        if code == 0:
            self.progress.setValue(1000)
            self.status_label.setText(f'完成 · {_human(elapsed)}')
            self._append_log(f'✔ 完成，用时 {_human(elapsed)}')
            if self._run_output and self._run_output.is_file():
                size = self._run_output.stat().st_size / 1024 / 1024
                self._append_log(f'输出 {self._run_output} · {size:.0f} MB')
        else:
            self.status_label.setText(f'失败 · exit {code}')
            self._append_log(f'✘ 退出码 {code}，用时 {_human(elapsed)}')

    def _cancel_run(self) -> None:
        if not self._run_proc:
            return
        self._append_log('取消中…')
        self._cancel_requested = True
        self._run_proc.kill()
        self.status_label.setText('已取消')

    def _set_running(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        for widget in (self.drop, self.mode, self.model,
                       self.hybrid_rife_combo, self.hybrid_gimm_combo,
                       self.dup_spin,
                       self.scene_spin, self.encoder_combo, self.cq_spin, self.output_edit,
                       self.target_spin, self.analyze_btn,
                       self.local_peak_spin, self.fade_drift_spin,
                       self.cadence_spin, self.static_protect_check,
                       self.static_run_spin, self.camera_comp_check,
                       self.b2_only_check, self.shake_protect_spin,
                       self.hybrid_flow_spin,
                       self.forensics_check, self.ui_protect_combo,
                       self.ui_diff_spin, self.ui_clear_btn,
                       self.adv_reset_btn, self.refresh_btn,
                       self.rhythm_mode, self.drba_slider,
                       self.cap_preset, self.cap_spin,
                       self.repair_strategy_combo, self.repair_parity_combo,
                       self.repair_bad_spin,
                       self.forensics_fix_all_btn, self.forensics_fix_bad_btn,
                       self.forensics_jump_btn,
                       self.edit_regions_btn, self.ui_box_btn, self.ov_combo, self.ov_mode,
                       self.ov_fps_spin, self.ov_del_btn, self.ov_clear_btn):
            widget.setEnabled(not running)
        if not running:
            self.static_run_spin.setEnabled(self.static_protect_check.isChecked())
            b2_only = self.b2_only_check.isChecked()
            self.shake_protect_spin.setEnabled(self.camera_comp_check.isChecked() or b2_only)
            self.local_peak_spin.setEnabled(not b2_only)
            self.fade_drift_spin.setEnabled(not b2_only)
            self.edit_regions_btn.setEnabled(self.analysis is not None)
            self.ui_box_btn.setEnabled(self.analysis is not None)
            self.ui_diff_spin.setEnabled(self.ui_protect_combo.currentData() != 'off')
            self.ui_clear_btn.setEnabled(bool(self._ui_boxes))
            self._refresh_model_controls()
            self._refresh_override_bar()
        self.run_btn.setText('运行中…' if running else '开始补帧')

    def _open_output_dir(self) -> None:
        target = self._run_output or Path(self.output_edit.text().strip() or '')
        folder = target.parent if target and target.name else config.OUTPUT_DIR
        if not folder.is_dir():
            folder = config.PROJECT
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ================================================================ 其他
    def _on_refresh_clicked(self) -> None:
        mods = QApplication.keyboardModifiers()
        force_restart = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        self._smart_refresh(force_restart=force_restart)

    def _smart_refresh(self, force_restart: bool = False) -> None:
        """智能刷新：后端纯逻辑热重载 + 重算曲线；前端/配置改动则原地热重启并恢复视频。"""
        if self._analysis_proc or self._run_proc:
            self.status_label.setText('任务运行中，暂不可刷新')
            self._append_log('提示：分析或渲染进程运行中，请等待完成或取消后再刷新。')
            return

        if force_restart:
            self._restart_gui('手动触发强制热重启')
            return

        diff = reloader.detect_changes(config.PROJECT, self._code_snapshot)
        if diff.needs_restart:
            names = ', '.join(Path(p).name for p in diff.ui_changed[:4])
            self._restart_gui(f'检测到前端/配置更新（{names}）')
            return

        try:
            reloaded = reloader.reload_backend()
            # 刷新主窗口模块级直接导入的领域符号，避免旧类引用残留
            from ..domain import rate_cap as _rc
            globals()['RateOverride'] = _rc.RateOverride
            globals()['effective_cap_fps'] = _rc.effective_cap_fps
            globals()['normalize_overrides'] = _rc.normalize_overrides
            if self._overrides:
                self._overrides = [
                    _rc.RateOverride(ov.start_frame, ov.end_frame, ov.mode, ov.fps)
                    for ov in self._overrides
                ]
            if self.analysis is not None:
                # 若 media.Analysis 类已重载，原样迁出字段到新 Analysis 类以便使用最新 curve() 等方法
                self.analysis = media.Analysis(
                    diffs=self.analysis.diffs,
                    fps=self.analysis.fps,
                    total_frames=self.analysis.total_frames,
                    chroma=self.analysis.chroma,
                    box_diffs=self.analysis.box_diffs,
                    peak_tiles=self.analysis.peak_tiles,
                    signed_diffs=self.analysis.signed_diffs,
                    anchor_peaks=self.analysis.anchor_peaks,
                    flow_res=self.analysis.flow_res,
                    cam_mag=self.analysis.cam_mag,
                    cam_jerk=self.analysis.cam_jerk,
                    flow_valid=self.analysis.flow_valid,
                    flow_p98=self.analysis.flow_p98,
                    forensics=self.analysis.forensics,
                )
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText('热重载失败，请查看日志')
            self._append_log(f'后端热重载异常：{exc}（可按 Ctrl+Shift+R 强制原地热重启）')
            return

        self._code_snapshot = diff.snapshot
        self._schedule_sig = None
        if self.analysis is not None:
            self._build_schedule()
            self._render_analysis()
        self._refresh_engine_badge()

        notes: list[str] = []
        if diff.backend_changed:
            changed = ', '.join(Path(p).name for p in diff.backend_changed[:4])
            notes.append(f'已热重载后端策略（{changed}）')
        else:
            notes.append(f'已刷新 {len(reloaded)} 个后端模块')
        if diff.engine_changed:
            eng = ', '.join(Path(p).name for p in diff.engine_changed[:3])
            notes.append(f'engine/ 更新（{eng}）会在下次分析/补帧自动生效')
        msg = ' · '.join(notes)
        self.status_label.setText('已热重载后端并刷新曲线' if self.analysis else '已热重载后端')
        self._append_log(msg)

    def _restart_gui(self, reason: str = '') -> None:
        """保存配置并原地拉起新 GUI 进程，自动带回当前打开的视频。"""
        config.save(self.cfg)
        entry = config.PROJECT / 'tensorrife' / 'main.py'
        argv = [str(entry)]
        if self.info is not None and self.info.path.is_file():
            argv += ['--open', str(self.info.path)]
        self._append_log(f'{reason}，正在原地热重启 GUI…' if reason else '正在原地热重启 GUI…')
        ok = QProcess.startDetached(sys.executable, argv, str(config.PROJECT))
        if not ok:
            self.status_label.setText('热重启失败')
            self._append_log('拉起新进程失败，请手动重启。')
            return
        QTimer.singleShot(50, self.close)

    def _append_log(self, text: str) -> None:
        # 窗口关闭后仍可能有排队的子进程信号打进来，直接丢掉即可
        try:
            self.log_view.toPlainText()
        except RuntimeError:
            return
        stamp = datetime.now().strftime('%H:%M:%S')
        self.log_view.appendPlainText(f'{stamp}  {text}')
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def dragEnterEvent(self, event):  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            self._set_input(urls[0].toLocalFile())
            event.acceptProposedAction()

    def closeEvent(self, event):  # noqa: N802
        for proc in (self._analysis_proc, self._run_proc,
                     self._probe_proc, self._gpu_proc):
            if proc:
                try:
                    proc.finished.disconnect()
                except (RuntimeError, TypeError):
                    pass
                proc.kill()
                proc.waitForFinished(1500)
        config.save(self.cfg)
        super().closeEvent(event)


def _to_env(mapping: dict):
    from PySide6.QtCore import QProcessEnvironment
    env = QProcessEnvironment()
    for key, value in mapping.items():
        env.insert(key, value)
    return env


CREATE_NO_WINDOW = 0x08000000


def _quiet(proc: QProcess) -> None:
    """让子进程不弹控制台窗口（ffmpeg / python 都是控制台程序）。"""
    try:
        proc.setCreateProcessArgumentsModifier(
            lambda args: setattr(args, 'flags', args.flags | CREATE_NO_WINDOW))
    except (AttributeError, TypeError):
        pass
