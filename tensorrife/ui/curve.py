"""帧率曲线 + 转场标定视图（pyqtgraph）。

上面一块：1 秒滑窗算出的有效帧率，以及和目标帧率的差距。
下面一条：时间轴上重复帧的密度。
红线贯穿两块：检测到的转场。颜色全部来自当前皮肤的令牌。
"""
from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPixmap, QTransform, QFont
from PySide6.QtWidgets import (QGraphicsPixmapItem, QGraphicsRectItem,
                               QHBoxLayout, QLabel, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import config
from ..domain.rate_cap import RateOverride
from ..domain.ui_mask import UiBox
from ..theme import C
from .spinner import Spinner

pg.setConfigOptions(antialias=True)
pg.setConfigOption('background', pg.mkColor(0, 0, 0, 0))


def _qc(hex_color: str, alpha: int | None = None) -> QColor:
    color = QColor(hex_color)
    if alpha is not None:
        color.setAlpha(int(alpha))
    return color


def _axis_style(plot: pg.PlotItem, hide_bottom: bool = False) -> None:
    for name in ('left', 'bottom', 'right', 'top'):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen(C['border']))
        axis.setTextPen(pg.mkPen(C['muted']))
        font = QFont('Cascadia Mono')
        font.setPointSizeF(7.5)
        axis.setStyle(tickFont=font, tickLength=-3)
    plot.getAxis('left').setWidth(38)
    plot.hideAxis('right')
    plot.hideAxis('top')
    if hide_bottom:
        plot.hideAxis('bottom')


def snap_to_cuts(moment: float, cuts: list[float], span: float,
                 view_span: float) -> tuple[float, bool]:
    """把时刻吸附到最近的转场红线或首尾边界；返回 ``(吸附后时刻, 是否命中)``。"""
    t = max(0.0, min(float(moment), max(0.0, float(span))))
    tol = min(0.30, max(0.03, float(view_span) * 0.018))
    best_t = t
    best_dist = tol
    snapped = False
    for cand in (*cuts, 0.0, float(span)):
        dist = abs(cand - t)
        if dist <= best_dist:
            best_dist = dist
            best_t = cand
            snapped = True
    return best_t, snapped


def _override_style(item: RateOverride) -> tuple[str, int]:
    """不同手动区间模式的色带主色与填充透明度。"""
    if item.mode == 'native':
        return C['good'], 54
    if item.mode == 'cap':
        return C['warn'], 58
    if item.mode == 'static':
        return C['muted'], 64
    if item.mode == 'inherit':
        return (C['cyan'], 52) if item.model else (C['curve'], 38)
    return C['curve'], 48


def _override_badge(item: RateOverride, source_fps: float) -> str:
    if item.mode == 'native':
        rhythm = f'原{source_fps:g}fps'
    elif item.mode == 'cap':
        cap = item.resolved_cap(source_fps)
        rhythm = f'≤{cap:g}fps'
    elif item.mode == 'static':
        rhythm = '静止'
    elif item.mode == 'auto':
        rhythm = '自动'
    else:
        rhythm = ''
    model_tag = config.MODEL_SHORT_LABELS.get(item.model or '', '')
    if rhythm and model_tag:
        return f'{rhythm} · {model_tag}'
    if model_tag:
        return model_tag
    return rhythm or '跟随全局'


class CurveView(QWidget):
    hovered = Signal(float, float)
    clicked = Signal(float, float)
    regionCreated = Signal(float, float)
    regionSelected = Signal(int)
    regionMoved = Signal(int, float, float)
    uiBoxAdded = Signal(float, float, float, float)
    uiBoxRemoved = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOption('foreground', C['muted'])
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        box.addWidget(self._stack)

        self._empty = QWidget()
        empty = QVBoxLayout(self._empty)
        empty.setSpacing(6)
        self._empty_title = QLabel()
        self._empty_title.setObjectName('EmptyTitle')
        self._empty_hint = QLabel()
        self._empty_hint.setObjectName('CardHint')
        empty.addStretch(1)
        empty.addWidget(self._empty_title, 0, Qt.AlignHCenter)
        empty.addWidget(self._empty_hint, 0, Qt.AlignHCenter)
        empty.addStretch(1)
        self._stack.addWidget(self._empty)

        self._charts = QWidget()
        charts = QVBoxLayout(self._charts)
        charts.setContentsMargins(0, 0, 0, 0)
        charts.setSpacing(2)
        self.legend = QLabel()
        self.legend.setObjectName('CardHint')
        charts.addWidget(self.legend)
        self._stack.addWidget(self._charts)

        self.fps_plot = pg.PlotWidget(background=None)
        self.fps_plot.setMenuEnabled(False)
        self.fps_plot.setMouseEnabled(x=True, y=False)
        self.fps_plot.setMinimumHeight(150)
        item = self.fps_plot.getPlotItem()
        item.showGrid(x=False, y=True, alpha=0.44)
        item.setContentsMargins(0, 4, 6, 0)
        _axis_style(item, hide_bottom=True)

        self.strip_plot = pg.PlotWidget(background=None)
        self.strip_plot.setMenuEnabled(False)
        self.strip_plot.setMouseEnabled(x=True, y=False)
        self.strip_plot.setMaximumHeight(60)
        self.strip_plot.setMinimumHeight(46)
        strip_item = self.strip_plot.getPlotItem()
        strip_item.setContentsMargins(0, 0, 6, 2)
        _axis_style(strip_item)
        self.strip_plot.setXLink(self.fps_plot)

        charts.addWidget(self.fps_plot, 1)
        charts.addWidget(self.strip_plot, 0)

        for plot in (self.fps_plot, self.strip_plot):
            plot.setStyleSheet('background: transparent; border: none;')
            plot.setBackground(pg.mkColor(0, 0, 0, 0))
            plot.viewport().setAutoFillBackground(False)

        self.curve = pg.PlotDataItem(
            [], [], pen=pg.mkPen(C['curve'], width=float(C['curve_width'])),
            fillLevel=0, brush=pg.mkBrush(_qc(C['curve'], C['curve_fill_alpha'])))
        self.fps_plot.addItem(self.curve)

        self.target_line = pg.InfiniteLine(angle=0, movable=False)
        self.fps_plot.addItem(self.target_line)

        self.thirty_line = pg.InfiniteLine(
            angle=0, movable=False,
            pen=pg.mkPen(C['warn'], width=1, style=Qt.DotLine))
        self.fps_plot.addItem(self.thirty_line)

        self.source_line = pg.InfiniteLine(angle=0, movable=False)
        self.source_line.setVisible(False)
        self.fps_plot.addItem(self.source_line)

        self.cap_line = pg.InfiniteLine(angle=0, movable=False)
        self.cap_line.setVisible(False)
        self.fps_plot.addItem(self.cap_line)

        self.crosshair = pg.InfiniteLine(angle=90, movable=False)
        self.crosshair.setVisible(False)
        self.fps_plot.addItem(self.crosshair)

        # 吸附红线时的高亮引导线
        self._snap_line = pg.InfiniteLine(angle=90, movable=False)
        self._snap_line.setZValue(30)
        self._snap_line.setVisible(False)
        self.fps_plot.addItem(self._snap_line)

        # 框选新区间时的实时预览带
        self._draft_region = pg.LinearRegionItem(
            values=(0, 0), orientation='vertical', movable=False,
            brush=pg.mkBrush(_qc(C['warn'], 72)),
            pen=pg.mkPen(C['warn'], width=1.5, style=Qt.DashLine))
        self._draft_region.setZValue(25)
        self._draft_region.setVisible(False)
        self.fps_plot.addItem(self._draft_region)


        self.played = pg.LinearRegionItem(
            values=(0, 0), orientation='vertical', movable=False,
            brush=pg.mkBrush(_qc(C['played'], C['played_alpha'])), pen=None)
        self.played.setZValue(-10)
        self.played.setVisible(False)
        self.fps_plot.addItem(self.played)

        self.playhead = pg.InfiniteLine(angle=90, movable=False)
        self.playhead.setVisible(False)
        self.fps_plot.addItem(self.playhead)

        self.playhead_strip = pg.InfiniteLine(angle=90, movable=False)
        self.playhead_strip.setVisible(False)
        self.strip_plot.addItem(self.playhead_strip)

        # 当前预览/定位帧标记线（点击曲线、步进帧、定位烂帧时同步显示）
        self._pinned_line = pg.InfiniteLine(angle=90, movable=False)
        self._pinned_line.setZValue(18)
        self._pinned_line.setVisible(False)
        self.fps_plot.addItem(self._pinned_line)

        self._pinned_line_strip = pg.InfiniteLine(angle=90, movable=False)
        self._pinned_line_strip.setZValue(18)
        self._pinned_line_strip.setVisible(False)
        self.strip_plot.addItem(self._pinned_line_strip)

        for plot in (self.fps_plot.getPlotItem(), self.strip_plot.getPlotItem()):
            plot.hideButtons()          # 去掉 "A"（自动量程）与菜单按钮
            plot.vb.disableAutoRange()  # 任何路径都不许自动量程
        self._span = 1.0
        self._frame_pix: QPixmap | None = None
        self._frame_item = QGraphicsPixmapItem()
        self._frame_item.setZValue(-1000)
        self._frame_item.setOpacity(0.55)      # 让曲线在上面依然清楚
        self._frame_item.setVisible(False)
        self.fps_plot.getPlotItem().addItem(self._frame_item, ignoreBounds=True)
        fps_vb = self.fps_plot.getPlotItem().vb
        fps_vb.sigRangeChanged.connect(lambda *_: self._place_frame())
        fps_vb.sigResized.connect(lambda *_: self._place_frame())
        self.strip_item = None
        # 取帧是异步的：等的时候在绘图区右下角挂一个「转圈 + 文字」
        self._loading = QWidget(self)
        loading_row = QHBoxLayout(self._loading)
        loading_row.setContentsMargins(9, 4, 11, 4)
        loading_row.setSpacing(6)
        # 半透明底：压在画面上也能看清
        self._loading.setAttribute(Qt.WA_StyledBackground, True)
        self._loading.setStyleSheet(
            'background: rgba(12, 16, 24, 0.78); border-radius: 8px;')
        self._loading_spinner = Spinner(self._loading, size=14)
        loading_row.addWidget(self._loading_spinner)
        self._loading_text = QLabel('载入中…')
        self._loading_text.setObjectName('CardHint')
        loading_row.addWidget(self._loading_text)
        self._loading.adjustSize()
        self._loading.setVisible(False)
        self._cut_items: list[pg.InfiniteLine] = []
        self._cut_items_strip: list[pg.InfiniteLine] = []
        self._cut_times: list[float] = []
        self._target_fps = 60.0
        self._source_fps = 60.0
        self._cap_fps: float | None = None
        self._xs: list[float] = []
        self._ys: list[float] = []
        # 曲线手动区间状态
        self._edit_mode = False
        self._overrides: list[RateOverride] = []
        self._selected_override = -1
        self._region_items: list[pg.LinearRegionItem] = []
        self._region_labels: list[pg.TextItem] = []
        self._region_bounds_cache: list[tuple[float, float]] = []
        self._syncing_regions = False
        self._drag_origin_px: float | None = None
        self._drag_start_t: float | None = None
        self._drag_end_t: float | None = None
        self._dragging_new = False
        # 预览图手选 UI 保护框状态（作为 _frame_item 的子图元，缩放/平移自动像素对齐）
        self._ui_box_mode = False
        self._ui_boxes: list[UiBox] = []
        self._ui_box_items: list[QGraphicsRectItem] = []
        self._ui_draft_item = QGraphicsRectItem(self._frame_item)
        self._ui_draft_item.setZValue(50)
        self._ui_draft_item.setVisible(False)
        self._ui_drag_start: tuple[float, float] | None = None
        self._ui_drag_end: tuple[float, float] | None = None
        self._dragging_ui_box = False
        self.apply_theme()
        self.set_empty_message('导入视频开始', '拖入视频，或通过上方的源视频栏选择文件。')

        self._proxy = pg.SignalProxy(self.fps_plot.scene().sigMouseMoved,
                                     rateLimit=45, slot=self._on_mouse)
        self.fps_plot.scene().sigMouseClicked.connect(self._on_click)
        self.fps_plot.getPlotItem().vb.sigRangeChanged.connect(
            lambda *_: self._reposition_region_labels())
        self.fps_plot.viewport().installEventFilter(self)

    def apply_theme(self) -> None:
        """皮肤切换后重刷笔触。数据不重算。"""
        pg.setConfigOption('foreground', C['muted'])
        _axis_style(self.fps_plot.getPlotItem(), hide_bottom=True)
        strip = self.strip_plot.getPlotItem()
        _axis_style(strip, hide_bottom=False)
        strip.getAxis('left').setStyle(showValues=False, tickLength=0)
        strip.getAxis('left').setPen(pg.mkPen(None))
        strip.getAxis('bottom').setLabel('时间（秒）', color=C['muted'])
        self.curve.setPen(pg.mkPen(C['curve'], width=float(C['curve_width'])))
        self.curve.setBrush(pg.mkBrush(_qc(C['curve'], C['curve_fill_alpha'])))
        target_style = Qt.SolidLine if C.get('target_solid') else Qt.DashLine
        self.target_line.setPen(pg.mkPen(C['good'], width=1, style=target_style))
        self.thirty_line.setPen(pg.mkPen(C['warn'], width=1, style=Qt.DotLine))
        self.source_line.setPen(pg.mkPen(C['muted'], width=1, style=Qt.DashDotLine))
        self.cap_line.setPen(pg.mkPen(C['warn'], width=1.5, style=Qt.DashLine))
        self.crosshair.setPen(pg.mkPen(C['border_hi'], width=1))
        self._snap_line.setPen(pg.mkPen(C['cut'], width=2.2))
        self._draft_region.setBrush(pg.mkBrush(_qc(C['warn'], 72)))
        for line in self._draft_region.lines:
            line.setPen(pg.mkPen(C['warn'], width=1.5, style=Qt.DashLine))
        head = pg.mkPen(C['playhead'], width=2)
        self.playhead.setPen(head)
        self.playhead_strip.setPen(head)
        pinned = pg.mkPen(C['warn'], width=1.4, style=Qt.DashLine)
        self._pinned_line.setPen(pinned)
        self._pinned_line_strip.setPen(pinned)
        self.played.setBrush(pg.mkBrush(_qc(C['played'], C['played_alpha'])))
        top = self.fps_plot.getViewBox().viewRange()[1][1]
        self.thirty_line.setVisible(bool(C.get('show_guide')) and top > 34)
        self.set_cuts(self._cut_times)
        if self._overrides:
            self.set_overrides(self._overrides, self._source_fps,
                               self._selected_override)
        self._update_legend()
        overlay_bg = C.get('overlay_bg', 'rgba(12, 16, 24, 0.78)')
        overlay_fg = C.get('overlay_fg', C['text'])
        self._loading.setStyleSheet(
            f'background: {overlay_bg}; border: 1px solid {C["border"]};'
            f' border-radius: {C.get("radius_btn", "8px")};')
        self._loading_text.setStyleSheet(f'color: {overlay_fg};')
        self._loading_spinner.apply_theme()
        if self._ui_boxes:
            self._rebuild_ui_box_items()

    def _update_legend(self) -> None:
        target = '━' if C['target_solid'] else '┄'
        keys = [('━', '有效帧率（fps）', C['curve']),
                (target, '目标帧率', C['good']),
                ('▂', '重复帧密度', C['strip']),
                ('│', '转场', C['cut'])]
        if self.cap_line.isVisible() and self._cap_fps:
            keys.append(('┄', f'源上限 {self._cap_fps:g}fps', C['warn']))
        if self.source_line.isVisible():
            keys.append(('┄', '源帧率', C['muted']))
        if self.thirty_line.isVisible() and not self.cap_line.isVisible():
            keys.append(('··', '30 fps', C['warn']))
        if self._overrides:
            keys.append(('■', f'手动区间({len(self._overrides)})', C['good']))
        if self._ui_boxes:
            keys.append(('▢', f'UI保护框({len(self._ui_boxes)})', C['curve']))
        self.legend.setText('&nbsp;&nbsp;&nbsp;'.join(
            f'<span style="color:{color}">{mark}</span> {label}' for mark, label, color in keys))

    def set_empty_message(self, title: str, hint: str) -> None:
        self._empty_title.setText(title)
        self._empty_hint.setText(hint)
        self._stack.setCurrentWidget(self._empty)

    def _hit_override_index(self, moment: float) -> int:
        fps = self._source_fps or 60.0
        for idx, item in enumerate(self._overrides):
            t0 = item.start_frame / fps
            t1 = item.end_frame / fps
            if t0 <= moment <= t1:
                return idx
        return -1

    def _on_click(self, event) -> None:
        """点击曲线 → 发出该时刻（用于帧预览定位）；若落在手动区间内顺带选中它。"""
        if event.button() != Qt.LeftButton or not self._xs:
            return
        if not self.fps_plot.sceneBoundingRect().contains(event.scenePos()):
            return
        point = self.fps_plot.getPlotItem().vb.mapSceneToView(event.scenePos())
        if point.x() < 0 or point.x() > self._span:
            return
        hit = self._hit_override_index(point.x())
        if hit != self._selected_override:
            self._selected_override = hit
            self._refresh_region_selection()
            self.regionSelected.emit(hit)
        nearest = min(range(len(self._xs)), key=lambda i: abs(self._xs[i] - point.x()))
        self.clicked.emit(self._xs[nearest], self._ys[nearest])
        event.accept()

    def clear(self) -> None:
        self.set_frame(None)
        self._xs, self._ys = [], []
        self.curve.setData([], [])
        self.set_cuts([])
        self.set_cap_fps(None)
        self.set_overrides([], 60.0, -1)
        self.crosshair.setVisible(False)
        self._snap_line.setVisible(False)
        self._draft_region.setVisible(False)
        self._pinned_line.setVisible(False)
        self._pinned_line_strip.setVisible(False)
        self.set_playhead(None)

    def set_cap_fps(self, cap_fps: float | None) -> None:
        """设置全局「源帧率上限」水平参考线（None 隐藏）。"""
        self._cap_fps = float(cap_fps) if (cap_fps and cap_fps > 0) else None
        if self._cap_fps is not None:
            self.cap_line.setPos(self._cap_fps)
            self.cap_line.setVisible(True)
        else:
            self.cap_line.setVisible(False)
        self._update_legend()

    def set_edit_mode(self, enabled: bool) -> None:
        """切换曲线手动区间编辑态：允许直接左键框选与拖动区间边界。"""
        self._edit_mode = bool(enabled)
        self.fps_plot.viewport().setCursor(
            Qt.CrossCursor if self._edit_mode else Qt.ArrowCursor)
        for item in self._region_items:
            item.setMovable(self._edit_mode)
        if not self._edit_mode:
            self._snap_line.setVisible(False)
            self._draft_region.setVisible(False)
            self._dragging_new = False

    def _apply_view_limits(self, span: float, y_top: float) -> None:
        """锁住时间线 X/Y 缩放和平移边界，防止滚轮把时间轴缩爆导致预览图被冻结压扁。"""
        eff_span = max(1e-3, float(span))
        pad = max(1e-4, eff_span * 0.012)
        x_min = -pad
        x_max = eff_span + pad
        max_x_range = x_max - x_min
        min_x_range = min(eff_span, max(0.05, 4.0 / max(1.0, self._source_fps)))
        eff_top = max(1.0, float(y_top))
        y_pad = max(0.5, eff_top * 0.03)
        self.fps_plot.getPlotItem().vb.setLimits(
            xMin=x_min, xMax=x_max,
            minXRange=min_x_range, maxXRange=max_x_range,
            yMin=-y_pad, yMax=eff_top + y_pad,
            minYRange=eff_top, maxYRange=eff_top + 2.0 * y_pad,
        )
        self.strip_plot.getPlotItem().vb.setLimits(
            xMin=x_min, xMax=x_max,
            minXRange=min_x_range, maxXRange=max_x_range,
            yMin=-0.01, yMax=1.01,
            minYRange=1.0, maxYRange=1.02,
        )

    def focus_time(self, moment: float) -> None:
        """在时间线上标出当前预览帧位置；若已放大且该时刻在视野外，则保持倍率平移过去。"""
        t = max(0.0, min(float(moment), max(0.0, self._span)))
        self._pinned_line.setPos(t)
        self._pinned_line.setVisible(True)
        self._pinned_line_strip.setPos(t)
        self._pinned_line_strip.setVisible(True)
        vb = self.fps_plot.getPlotItem().vb
        (x0, x1), _yr = vb.viewRange()
        view_span = x1 - x0
        if not math.isfinite(view_span) or view_span <= 0:
            return
        if view_span < self._span * 0.98:
            margin = view_span * 0.05
            if t < x0 + margin or t > x1 - margin:
                pad = max(1e-4, self._span * 0.012)
                x_min = -pad
                x_max = self._span + pad
                new_x0 = max(x_min, min(t - view_span * 0.5, x_max - view_span))
                self.fps_plot.setXRange(new_x0, new_x0 + view_span, padding=0.0)

    def set_data(self, xs: list[float], ys: list[float], target_fps: float,
                 duration: float = 0.0, density: list[float] | None = None,
                 source_fps: float | None = None) -> None:
        was_empty = not self._xs
        old_span = self._span
        self._stack.setCurrentWidget(self._charts)
        self._xs, self._ys = xs, ys
        new_span = max(duration, xs[-1] if xs else 1.0)
        self._span = new_span
        self._target_fps = target_fps
        if source_fps and source_fps > 0:
            self._source_fps = float(source_fps)
        self.curve.setData(xs, ys)
        top = max(target_fps * 1.06, max(ys) * 1.06 if ys else target_fps)
        self._apply_view_limits(new_span, top)
        self.fps_plot.setYRange(0, top, padding=0.02)
        if was_empty or abs(new_span - old_span) > 0.25:
            self.fps_plot.setXRange(0, new_span, padding=0.01)
        self.target_line.setPos(target_fps)
        self.thirty_line.setPos(30.0)
        self.thirty_line.setVisible(bool(C.get('show_guide')) and top > 34)
        show_source = bool(source_fps) and abs(source_fps - target_fps) > 0.5
        self.source_line.setVisible(show_source)
        if show_source:
            self.source_line.setPos(source_fps)
        if density:
            self._draw_strip(density, new_span)
        if self._frame_pix is not None and not self._frame_pix.isNull():
            self._place_frame()
        self._reposition_region_labels()
        self._update_legend()

    def _draw_strip(self, density: list[float], span: float) -> None:
        """密度画成一条**连续**的色带（原来一根根柱子之间有 8% 的缝）。"""
        # 用 QGraphicsPixmapItem 而不是 ImageItem：后者只吃 ndarray，
        # 传 QImage 会在 image.view() 处崩掉
        if self.strip_item is None:
            self.strip_item = QGraphicsPixmapItem()
            self.strip_item.setZValue(-10)
            self.strip_plot.addItem(self.strip_item, ignoreBounds=True)
        count = len(density)
        image = QImage(count, 1, QImage.Format_ARGB32)
        base = QColor(C['strip'])
        hot = QColor(C.get('warn') or C['strip'])
        for i, value in enumerate(density):
            ratio = min(1.0, max(0.0, float(value)))
            color = QColor(
                int(base.red() + (hot.red() - base.red()) * ratio),
                int(base.green() + (hot.green() - base.green()) * ratio),
                int(base.blue() + (hot.blue() - base.blue()) * ratio))
            color.setAlpha(int(95 + ratio * 160))   # 0 也留底色，条带连续不断
            image.setPixelColor(i, 0, color)
        self.strip_item.setPixmap(QPixmap.fromImage(image))
        self.strip_item.setTransform(
            QTransform().scale(max(span, 1e-6) / max(1, count), 1.0))
        self.strip_item.setPos(0.0, 0.0)
        self.strip_plot.setYRange(0, 1, padding=0)

    def set_loading(self, busy: bool) -> None:
        self._loading.setVisible(bool(busy))
        if busy:
            self._loading_spinner.start()
            self._loading.adjustSize()
            self._place_loading()
            self._loading.raise_()
        else:
            self._loading_spinner.stop()

    def _place_loading(self) -> None:
        """贴绘图区右下角（避开右侧刻度与底部时间轴）。"""
        x = max(4, self.width() - self._loading.width() - 26)
        y = max(4, self.height() - self._loading.height() - 96)   # 抬到密度条带之上
        self._loading.move(x, y)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self._loading.isVisible():
            self._place_loading()

    def set_frame(self, pixmap: QPixmap | None) -> None:
        """把某一帧铺满绘图区，作为时间线的半透明背景。None 则清掉。"""
        self._frame_pix = pixmap
        if pixmap is None or pixmap.isNull():
            self._frame_item.setVisible(False)
            self.curve.setBrush(pg.mkBrush(_qc(C['curve'], C['curve_fill_alpha'])))
            return
        self._frame_item.setPixmap(pixmap)
        self._frame_item.setVisible(True)
        self._frame_item.setOpacity(0.78)
        # 画面在底下时，把曲线下的填充调淡，否则整块被蓝色糊住
        self.curve.setBrush(pg.mkBrush(_qc(C['curve'], C['curve_fill_alpha'] * 0.45)))
        self._rebuild_ui_box_items()
        self._place_frame()

    def _place_frame(self) -> None:
        """contain 适配：整幅画面都进框，长宽都不超过绘图区，不裁切也不拉伸。

        关键是要在**像素空间**里算：数据坐标到屏幕像素的横竖比例并不相同
        （量程各自独立），所以在数据坐标里按位图长宽比摆会变形。
        先在像素空间求出能放下的最大画面尺寸，再换算回数据坐标。
        """
        pix = self._frame_pix
        if pix is None or pix.isNull():
            return
        item = self.fps_plot.getPlotItem()
        view = item.vb
        (x0, x1), (y0, y1) = view.viewRange()
        # 量程退化 / 非有限值时直接放弃本次贴合（否则缩放因子会溢出）
        if not all(math.isfinite(v) for v in (x0, x1, y0, y1)):
            return
        if not (x1 - x0 > 1e-9 and y1 - y0 > 1e-9):
            return
        if (x1 - x0) > 1e7 or (y1 - y0) > 1e7:
            return
        if not all(abs(v) < 1e7 for v in (x0, x1, y0, y1)):
            return
        width_px = float(view.width())
        height_px = float(view.height())
        if width_px < 2 or height_px < 2:
            return
        src_w, src_h = pix.width(), pix.height()
        if src_w < 2 or src_h < 2:
            return

        aspect = src_w / src_h
        # 像素空间：按"长宽都不超框"取最大尺寸
        if width_px / height_px > aspect:      # 框比画面宽 → 高度顶满
            draw_h = height_px
            draw_w = height_px * aspect
        else:                                   # 框比画面高 → 宽度顶满
            draw_w = width_px
            draw_h = width_px / aspect

        # 换算回数据坐标（横竖比例不同，必须分开算）
        scale_x = (x1 - x0) / width_px
        scale_y = (y1 - y0) / height_px
        span_x = draw_w * scale_x
        span_y = draw_h * scale_y

        if self._frame_item.pixmap().cacheKey() != pix.cacheKey():
            self._frame_item.setPixmap(pix)
        sx = span_x / src_w
        sy = span_y / src_h
        # 位图局部 y 轴朝下、数据 y 轴朝上：sy 取负，原点落在画面**上边缘**
        self._frame_item.setTransform(QTransform().scale(sx, -sy))
        self._frame_item.setPos(x0 + ((x1 - x0) - span_x) / 2.0,
                                y0 + ((y1 - y0) + span_y) / 2.0)

    def set_ui_box_mode(self, enabled: bool) -> None:
        """开启/关闭预览图手选 UI 保护框模式。"""
        self._ui_box_mode = bool(enabled)
        if self._ui_box_mode and self._edit_mode:
            self.set_edit_mode(False)
        self._dragging_ui_box = False
        self._ui_draft_item.setVisible(False)
        self.fps_plot.setCursor(
            Qt.CrossCursor if (self._ui_box_mode or self._edit_mode) else Qt.ArrowCursor)

    def set_ui_boxes(self, boxes: list[UiBox]) -> None:
        self._ui_boxes = list(boxes)
        self._rebuild_ui_box_items()
        self._update_legend()

    def _rebuild_ui_box_items(self) -> None:
        for item in self._ui_box_items:
            if item.scene() is not None:
                item.scene().removeItem(item)
            item.setParentItem(None)
        self._ui_box_items.clear()
        pix = self._frame_pix
        if pix is None or pix.isNull() or not self._ui_boxes:
            return
        sw, sh = float(pix.width()), float(pix.height())
        pen = pg.mkPen(C['curve'], width=2.0)
        pen.setCosmetic(True)
        brush = pg.mkBrush(_qc(C['curve'], 56))
        for b in self._ui_boxes:
            rect = QGraphicsRectItem(
                b.x0 * sw, b.y0 * sh,
                max(1.0, (b.x1 - b.x0) * sw),
                max(1.0, (b.y1 - b.y0) * sh),
                self._frame_item,
            )
            rect.setPen(pen)
            rect.setBrush(brush)
            rect.setZValue(40)
            self._ui_box_items.append(rect)

    def _viewport_to_frame_norm(self, pos) -> tuple[float, float] | None:
        pix = self._frame_pix
        if pix is None or pix.isNull() or not self._frame_item.isVisible():
            return None
        sw, sh = float(pix.width()), float(pix.height())
        if sw < 2.0 or sh < 2.0:
            return None
        scene_pos = self.fps_plot.mapToScene(pos.toPoint())
        local_pt = self._frame_item.mapFromScene(scene_pos)
        nx = float(local_pt.x()) / sw
        ny = float(local_pt.y()) / sh
        if nx < -0.05 or nx > 1.05 or ny < -0.05 or ny > 1.05:
            return None
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))

    def set_playhead(self, fraction: float | None) -> None:
        """渲染进度：fraction 0~1 映射到时间轴；None 隐藏。"""
        if fraction is None:
            self.played.setVisible(False)
            self.playhead.setVisible(False)
            self.playhead_strip.setVisible(False)
            return
        frac = min(1.0, max(0.0, float(fraction)))
        x = frac * self._span
        self.playhead.setPos(x)
        self.playhead_strip.setPos(x)
        self.played.setRegion((0, x))
        for item in (self.playhead, self.playhead_strip, self.played):
            item.setVisible(True)

    def set_cuts(self, times: list[float], limit: int = 400) -> None:
        self._cut_times = list(times)
        for item in self._cut_items:
            self.fps_plot.removeItem(item)
        for item in self._cut_items_strip:
            self.strip_plot.removeItem(item)
        self._cut_items.clear()
        self._cut_items_strip.clear()
        pen = pg.mkPen(_qc(C['cut'], C['cut_alpha']), width=1)
        for moment in self._cut_times[:limit]:
            upper = pg.InfiniteLine(pos=moment, angle=90, pen=pen, movable=False)
            self.fps_plot.addItem(upper)
            self._cut_items.append(upper)
            lower = pg.InfiniteLine(pos=moment, angle=90, pen=pen, movable=False)
            self.strip_plot.addItem(lower)
            self._cut_items_strip.append(lower)

    def _on_mouse(self, event) -> None:
        position = event[0]
        if not self._xs or not self.fps_plot.sceneBoundingRect().contains(position):
            self.crosshair.setVisible(False)
            return
        point = self.fps_plot.getPlotItem().vb.mapSceneToView(position)
        self.crosshair.setPos(point.x())
        self.crosshair.setVisible(True)
        nearest = min(range(len(self._xs)), key=lambda i: abs(self._xs[i] - point.x()))
        self.hovered.emit(self._xs[nearest], self._ys[nearest])

    # ------------------------------------------------------------ 手动区间编辑

    def set_overrides(self, overrides: list[RateOverride], fps: float,
                      selected: int = -1) -> None:
        """在曲线上重绘所有手动区间色带与标签。"""
        self._syncing_regions = True
        try:
            for item in self._region_items:
                self.fps_plot.removeItem(item)
            for label in self._region_labels:
                self.fps_plot.removeItem(label)
            self._region_items.clear()
            self._region_labels.clear()
            self._region_bounds_cache.clear()
            self._overrides = list(overrides)
            if fps > 0:
                self._source_fps = float(fps)
            self._selected_override = (
                selected if 0 <= selected < len(self._overrides) else -1
            )
            eff_fps = self._source_fps or 60.0
            for idx, ov in enumerate(self._overrides):
                t0 = max(0.0, ov.start_frame / eff_fps)
                t1 = min(self._span, ov.end_frame / eff_fps) if self._span > 0 else (ov.end_frame / eff_fps)
                color_hex, alpha = _override_style(ov)
                is_sel = (idx == self._selected_override)
                fill_alpha = min(220, alpha + (34 if is_sel else 0))
                border_w = 2.2 if is_sel else 1.2
                region = pg.LinearRegionItem(
                    values=(t0, t1),
                    orientation='vertical',
                    bounds=(0.0, max(self._span, t1)),
                    movable=self._edit_mode,
                    swapMode='sort',
                    brush=pg.mkBrush(_qc(color_hex, fill_alpha)),
                    hoverBrush=pg.mkBrush(_qc(color_hex, min(220, fill_alpha + 20))),
                    pen=pg.mkPen(color_hex, width=border_w),
                    hoverPen=pg.mkPen(color_hex, width=max(2.0, border_w)),
                )
                region.setZValue(-4 if not is_sel else -3)
                region.sigRegionChanged.connect(
                    lambda reg=region, i=idx: self._on_region_changed(i, reg))
                region.sigRegionChangeFinished.connect(
                    lambda reg=region, i=idx: self._on_region_finished(i, reg))
                self.fps_plot.addItem(region)
                self._region_items.append(region)
                self._region_bounds_cache.append((t0, t1))

                badge = pg.TextItem(
                    text=_override_badge(ov, eff_fps),
                    color=color_hex,
                    fill=pg.mkBrush(*C.get('overlay_rgba', (12, 16, 24, 185))),
                    border=pg.mkPen(color_hex, width=1.0 if is_sel else 0.7),
                    anchor=(0.0, 0.0),
                )
                font = QFont('Cascadia Mono')
                font.setPointSizeF(7.5)
                badge.setFont(font)
                badge.setZValue(20)
                self.fps_plot.addItem(badge)
                self._region_labels.append(badge)
            self._reposition_region_labels()
            self._update_legend()
        finally:
            self._syncing_regions = False

    def _refresh_region_selection(self) -> None:
        if not self._overrides:
            return
        self.set_overrides(self._overrides, self._source_fps,
                           self._selected_override)

    def _reposition_region_labels(self) -> None:
        if not self._region_labels:
            return
        try:
            _xr, (y0, y1) = self.fps_plot.getPlotItem().vb.viewRange()
        except Exception:  # noqa: BLE001
            return
        top_y = y1 - (y1 - y0) * 0.03
        for idx, (region, badge) in enumerate(zip(self._region_items, self._region_labels)):
            r0, _r1 = region.getRegion()
            badge.setPos(r0, top_y)

    def _view_x_span(self) -> float:
        try:
            x0, x1 = self.fps_plot.getPlotItem().vb.viewRange()[0]
            return max(1e-3, float(x1 - x0))
        except Exception:  # noqa: BLE001
            return max(1.0, self._span)

    def _snap_time(self, moment: float) -> tuple[float, bool]:
        return snap_to_cuts(moment, self._cut_times, self._span, self._view_x_span())

    def _on_region_changed(self, idx: int, region: pg.LinearRegionItem) -> None:
        if self._syncing_regions or idx >= len(self._region_bounds_cache):
            return
        r0, r1 = region.getRegion()
        old0, old1 = self._region_bounds_cache[idx]
        snapped_pos: float | None = None
        new0, new1 = r0, r1
        if abs(r1 - old1) < 1e-6 and abs(r0 - old0) >= 1e-6:
            s0, hit = self._snap_time(r0)
            if hit and s0 < r1:
                new0 = s0
                snapped_pos = s0
        elif abs(r0 - old0) < 1e-6 and abs(r1 - old1) >= 1e-6:
            s1, hit = self._snap_time(r1)
            if hit and s1 > r0:
                new1 = s1
                snapped_pos = s1
        else:
            # 整体平移区间：优先吸附左端或右端并保持宽度
            width = r1 - r0
            s0, hit0 = self._snap_time(r0)
            s1, hit1 = self._snap_time(r1)
            if hit0 and (not hit1 or abs(s0 - r0) <= abs(s1 - r1)):
                new0 = s0
                new1 = min(self._span, s0 + width)
                snapped_pos = s0
            elif hit1:
                new1 = s1
                new0 = max(0.0, s1 - width)
                snapped_pos = s1
        if abs(new0 - r0) > 1e-6 or abs(new1 - r1) > 1e-6:
            self._syncing_regions = True
            try:
                region.setRegion((new0, new1))
            finally:
                self._syncing_regions = False
        self._region_bounds_cache[idx] = (new0, new1)
        if snapped_pos is not None:
            self._snap_line.setPos(snapped_pos)
            self._snap_line.setVisible(True)
        else:
            self._snap_line.setVisible(False)
        if idx < len(self._region_labels):
            _xr, (y0, y1) = self.fps_plot.getPlotItem().vb.viewRange()
            self._region_labels[idx].setPos(new0, y1 - (y1 - y0) * 0.03)

    def _on_region_finished(self, idx: int, region: pg.LinearRegionItem) -> None:
        self._snap_line.setVisible(False)
        if self._syncing_regions or idx >= len(self._overrides):
            return
        r0, r1 = region.getRegion()
        self._selected_override = idx
        self.regionMoved.emit(idx, float(min(r0, r1)), float(max(r0, r1)))

    def _viewport_to_time(self, pos) -> float | None:
        scene_pos = self.fps_plot.mapToScene(pos.toPoint())
        if not self.fps_plot.getPlotItem().vb.sceneBoundingRect().contains(scene_pos):
            return None
        point = self.fps_plot.getPlotItem().vb.mapSceneToView(scene_pos)
        return max(0.0, min(float(point.x()), self._span))

    def _hit_region_edge_or_body(self, pos, moment: float) -> int:
        """编辑态下判断鼠标是否点在已有区间或其左右边线（8px 容差）上。"""
        vb = self.fps_plot.getPlotItem().vb
        px_per_sec = max(1e-6, vb.width() / self._view_x_span())
        edge_tol_s = 8.0 / px_per_sec
        for idx, region in enumerate(self._region_items):
            r0, r1 = region.getRegion()
            if (r0 - edge_tol_s) <= moment <= (r1 + edge_tol_s):
                return idx
        return -1

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is not self.fps_plot.viewport() or not self._xs:
            return super().eventFilter(obj, event)
        etype = event.type()
        if self._ui_box_mode:
            if etype == QEvent.MouseButtonPress and event.button() == Qt.RightButton:
                pt = self._viewport_to_frame_norm(event.position())
                if pt is not None:
                    nx, ny = pt
                    for idx in range(len(self._ui_boxes) - 1, -1, -1):
                        b = self._ui_boxes[idx]
                        if b.x0 <= nx <= b.x1 and b.y0 <= ny <= b.y1:
                            self.uiBoxRemoved.emit(idx)
                            return True
                return True
            if etype == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                pt = self._viewport_to_frame_norm(event.position())
                if pt is None:
                    return super().eventFilter(obj, event)
                self._ui_drag_start = pt
                self._ui_drag_end = pt
                self._dragging_ui_box = True
                pen = pg.mkPen(C['warn'], width=2.0, style=Qt.DashLine)
                pen.setCosmetic(True)
                self._ui_draft_item.setPen(pen)
                self._ui_draft_item.setBrush(pg.mkBrush(_qc(C['warn'], 50)))
                self._ui_draft_item.setRect(0, 0, 0, 0)
                self._ui_draft_item.setVisible(True)
                return True
            if etype == QEvent.MouseMove and self._dragging_ui_box:
                pt = self._viewport_to_frame_norm(event.position())
                if pt is not None and self._ui_drag_start is not None and self._frame_pix is not None:
                    self._ui_drag_end = pt
                    sw, sh = float(self._frame_pix.width()), float(self._frame_pix.height())
                    x0 = min(self._ui_drag_start[0], pt[0]) * sw
                    y0 = min(self._ui_drag_start[1], pt[1]) * sh
                    x1 = max(self._ui_drag_start[0], pt[0]) * sw
                    y1 = max(self._ui_drag_start[1], pt[1]) * sh
                    self._ui_draft_item.setRect(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))
                return True
            if etype == QEvent.MouseButtonRelease and self._dragging_ui_box:
                self._dragging_ui_box = False
                self._ui_draft_item.setVisible(False)
                p0, p1 = self._ui_drag_start, self._ui_drag_end
                self._ui_drag_start = None
                self._ui_drag_end = None
                if p0 is not None and p1 is not None:
                    x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
                    y0, y1 = min(p0[1], p1[1]), max(p0[1], p1[1])
                    if (x1 - x0) >= 0.008 and (y1 - y0) >= 0.008:
                        self.uiBoxAdded.emit(x0, y0, x1, y1)
                return True
        if etype == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            shift = bool(event.modifiers() & Qt.ShiftModifier)
            if not (self._edit_mode or shift):
                return super().eventFilter(obj, event)
            t = self._viewport_to_time(event.position())
            if t is None:
                return super().eventFilter(obj, event)
            # 编辑态且未按 Shift：若点在已有区间上，让 LinearRegionItem 接管拖动/改边界
            if self._edit_mode and not shift:
                hit = self._hit_region_edge_or_body(event.position(), t)
                if hit >= 0:
                    if hit != self._selected_override:
                        self._selected_override = hit
                        self._refresh_region_selection()
                        self.regionSelected.emit(hit)
                    return super().eventFilter(obj, event)
            snapped, hit_cut = self._snap_time(t)
            self._drag_origin_px = float(event.position().x())
            self._drag_start_t = snapped
            self._drag_end_t = snapped
            self._dragging_new = True
            self._draft_region.setRegion((snapped, snapped))
            self._draft_region.setVisible(True)
            if hit_cut:
                self._snap_line.setPos(snapped)
                self._snap_line.setVisible(True)
            else:
                self._snap_line.setVisible(False)
            return True

        if etype == QEvent.MouseMove and self._dragging_new:
            t = self._viewport_to_time(event.position())
            if t is not None and self._drag_start_t is not None:
                snapped, hit_cut = self._snap_time(t)
                self._drag_end_t = snapped
                self._draft_region.setRegion(
                    (min(self._drag_start_t, snapped),
                     max(self._drag_start_t, snapped)))
                if hit_cut:
                    self._snap_line.setPos(snapped)
                    self._snap_line.setVisible(True)
                else:
                    self._snap_line.setVisible(False)
            return True

        if etype == QEvent.MouseButtonRelease and self._dragging_new:
            self._dragging_new = False
            self._draft_region.setVisible(False)
            self._snap_line.setVisible(False)
            origin_px = self._drag_origin_px or 0.0
            t0 = self._drag_start_t
            t1 = self._drag_end_t
            self._drag_origin_px = None
            self._drag_start_t = None
            self._drag_end_t = None
            if abs(float(event.position().x()) - origin_px) < 4.0:
                # 轻点空白处：取消区间选中并预览该时刻画面
                if self._selected_override != -1:
                    self._selected_override = -1
                    self._refresh_region_selection()
                    self.regionSelected.emit(-1)
                if t0 is not None and self._xs:
                    nearest = min(range(len(self._xs)),
                                  key=lambda i: abs(self._xs[i] - t0))
                    self.clicked.emit(self._xs[nearest], self._ys[nearest])
                return True
            if t0 is not None and t1 is not None:
                lo, hi = min(t0, t1), max(t0, t1)
                min_span = 1.0 / max(1.0, self._source_fps)
                if hi - lo >= min_span:
                    self.regionCreated.emit(lo, hi)
            return True

        return super().eventFilter(obj, event)
