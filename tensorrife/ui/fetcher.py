"""异步取帧 / 差值图：时间线内嵌预览的唯一数据源。

原来的独立「逐帧预览」窗口已经并进来，这里负责：
* 取第 i 帧（连同上一帧）→ 返回画面 + 实测 |ΔY|、|ΔU|+|ΔV|
* 差值模式 → 返回放大后的差分图（|ΔY|×16 + 色度差×6）
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, QProcess, Signal
from PySide6.QtGui import QImage, QPixmap

from .. import config


def quiet(proc) -> None:
    """不给 ffmpeg 弹控制台窗口。"""
    try:
        proc.setCreateProcessArgumentsModifier(
            lambda args: setattr(args, 'flags', args.flags | 0x08000000))
    except Exception:  # noqa: BLE001
        pass


def drop(proc) -> None:
    """安全释放可能已被销毁的 QProcess。"""
    try:
        proc.deleteLater()
    except RuntimeError:
        pass


def split_planes(raw: bytes, plane: int):
    """yuv444p 原始字节 → ((Y1,U1,V1), (Y2,U2,V2))；不足两帧返回 None。"""
    need = plane * 3 * 2
    if len(raw) < need:
        return None
    buf = np.frombuffer(raw[:need], np.uint8)
    frames = []
    for k in range(2):
        base = k * plane * 3
        frames.append(tuple(buf[base + i * plane: base + (i + 1) * plane]
                            for i in range(3)))
    return tuple(frames)


def to_rgb(yuv, width: int, height: int) -> bytes:
    """BT.709 有限范围 YUV → RGB（只为显示）。"""
    if yuv is None:
        return bytes(width * height * 3)
    y, u, v = (np.asarray(pl, np.float32) for pl in yuv)
    yy = (y - 16.0) / 219.0
    uu = (u - 128.0) / 224.0
    vv = (v - 128.0) / 224.0
    r = np.clip(yy + 1.5748 * vv, 0, 1) * 255.0
    g = np.clip(yy - 0.1873 * uu - 0.4681 * vv, 0, 1) * 255.0
    b = np.clip(yy + 1.8556 * uu, 0, 1) * 255.0
    return np.stack([r, g, b], axis=1).astype(np.uint8).tobytes()


def diff_image(planes, width: int, height: int) -> bytes:
    """差分图：亮度差 ×16 + 色度差 ×6，单通道复制成 RGB。"""
    (y1, u1, v1), (y2, u2, v2) = planes
    d = (np.abs(y1.astype(np.int16) - y2.astype(np.int16)) * 16
         + (np.abs(u1.astype(np.int16) - u2.astype(np.int16))
            + np.abs(v1.astype(np.int16) - v2.astype(np.int16))) * 6)
    d = np.clip(d, 0, 255).astype(np.uint8).reshape(height, width, 1)
    return np.repeat(d, 3, axis=2).tobytes()


def measurements(planes) -> tuple[float, float]:
    """(mean|ΔY|, mean|ΔU|+mean|ΔV|)。"""
    (y1, u1, v1), (y2, u2, v2) = planes
    dy = float(np.abs(y1.astype(np.int16) - y2.astype(np.int16)).mean())
    dc = float(np.abs(u1.astype(np.int16) - u2.astype(np.int16)).mean()
               + np.abs(v1.astype(np.int16) - v2.astype(np.int16)).mean())
    return dy, dc


class FrameFetcher(QObject):
    ready = Signal(int, QPixmap, float, float)   # 帧号, 画面, |ΔY|, |ΔU|+|ΔV|
    failed = Signal(int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._proc: QProcess | None = None
        self._current: tuple | None = None
        self._pending: tuple | None = None

    # ------------------------------------------------------------ 对外
    def request(self, path: str, fps: float, index: int, width: int,
                height: int, diff: bool = False) -> None:
        """在途时只记最新一次；连点不会排队。"""
        self._pending = (str(path), float(fps), int(index),
                         int(width), int(height), bool(diff))
        if self._proc is None:
            self._take_next()

    def cancel(self) -> None:
        self._pending = None
        self._current = None
        if self._proc is not None:
            try:
                self._proc.finished.disconnect()
            except (RuntimeError, TypeError):
                pass
            self._proc.kill()
            drop(self._proc)
            self._proc = None

    # ------------------------------------------------------------ 内部
    def _take_next(self) -> None:
        job, self._pending = self._pending, None
        if job is None:
            return
        path, fps, index, width, height, diff = job
        ffmpeg = config.find_tool('ffmpeg')
        if not ffmpeg:
            self.failed.emit(index)
            return
        self._current = job
        # 输入侧 -ss 的语义是"第一个 PTS >= 该时刻"，落在 i-2 帧中间才能
        # 保证解码出的两帧正好是 (i-1, i)
        pre = max(0.0, (index - 1.5) / max(1e-6, fps)) if index > 0 else 0.0
        proc = QProcess(self)
        quiet(proc)
        proc.finished.connect(lambda code, _s, p=proc: self._done(code, p))
        proc.start(ffmpeg, ['-v', 'error', '-nostdin',
                            '-ss', f'{pre:.6f}', '-i', path,
                            '-vf', f'scale={width}:{height},format=yuv444p',
                            '-fps_mode', 'passthrough', '-frames:v', '2',
                            '-f', 'rawvideo', '-pix_fmt', 'yuv444p', 'pipe:1'])
        self._proc = proc

    def _done(self, code: int, proc) -> None:
        if proc is not self._proc:          # 已被新请求取代，丢掉
            drop(proc)
            return
        self._proc = None
        try:
            raw = bytes(proc.readAllStandardOutput())
        except RuntimeError:
            raw = b''
        drop(proc)
        job, self._current = self._current, None
        if job is None:
            return
        _path, _fps, index, width, height, diff = job
        planes = split_planes(raw, width * height) if raw else None
        if code != 0 or planes is None:
            self.failed.emit(index)
            if self._pending is not None:
                self._take_next()
            return
        dy, dc = measurements(planes)
        if index == 0:
            # 第 0 帧没有上一帧：画面用第一帧，差值为 0
            rgb = to_rgb(planes[0], width, height)
        elif diff:
            rgb = diff_image(planes, width, height)
        else:
            rgb = to_rgb(planes[1], width, height)
        img = QImage(rgb, width, height, width * 3,
                     QImage.Format_RGB888).copy()
        self.ready.emit(index, QPixmap.fromImage(img),
                        0.0 if index == 0 else dy, 0.0 if index == 0 else dc)
        if self._pending is not None:
            self._take_next()
