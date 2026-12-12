"""The two sound lanes of SoundSync: the camera's sound on top, the
recording's matching part below, on one time scale (the video's), so that
claps and words can be seen lining up.

Click or drag on the top lane or the scale to move the playhead; drag the
lower lane to move the recording against the video; the mouse wheel zooms
around the pointer, Shift+wheel scrolls."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..gui.common import fmt_time

SR = 8000  # the lanes' sample rate (the matching sound)
RULER = 18  # px


def _nice_step(seconds_per_px: float) -> float:
    target = seconds_per_px * 90
    for s in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600):
        if s >= target:
            return s
    return 1200.0


class Waveform(QWidget):
    seek = Signal(float)  # a time in the video, s
    shifted = Signal(float)  # the recording moved by this many seconds (live, while dragging)
    viewChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setMouseTracking(True)
        self.cam = np.zeros(0, np.float32)
        self.rec = np.zeros(0, np.float32)
        self.duration = 0.0
        self.a, self.b = 0.0, 1.0  # recording time = a + b * t
        self.missing: list[tuple[float, float]] = []
        self.pos = 0.0
        self.v0, self.v1 = 0.0, 1.0  # the visible time range
        self._cam_scale = 1.0
        self._rec_scale = 1.0
        self._drag: str | None = None
        self._drag_x = 0.0

    # ------------------------------------------------------------ data
    def set_clip(self, cam: np.ndarray, rec: np.ndarray, duration: float) -> None:
        self.cam, self.rec, self.duration = cam, rec, duration
        self.v0, self.v1 = 0.0, max(duration, 0.1)
        self._cam_scale = self._scale(cam)
        self.update()
        self.viewChanged.emit()

    def clear(self) -> None:
        self.set_clip(np.zeros(0, np.float32), np.zeros(0, np.float32), 0.0)

    def set_mapping(self, a: float, b: float, missing) -> None:
        self.a, self.b, self.missing = a, b, list(missing)
        i0 = max(0, int(a * SR))
        i1 = min(len(self.rec), int((a + b * self.duration) * SR))
        self._rec_scale = self._scale(self.rec[i0:i1]) if i1 > i0 else self._scale(self.rec)
        self.update()

    def set_position(self, t: float, follow: bool = False) -> None:
        self.pos = t
        if follow and not (self.v0 <= t <= self.v1):
            w = self.v1 - self.v0
            self.set_view(t - w * 0.1, t + w * 0.9)
        self.update()

    @staticmethod
    def _scale(x: np.ndarray) -> float:
        if not len(x):
            return 1.0
        a = np.abs(x[::max(1, len(x) // 200000)])
        p = float(np.percentile(a, 99.9)) if len(a) else 0.0
        return 1.0 / p if p > 1e-6 else 1.0

    # ------------------------------------------------------------ view
    def set_view(self, v0: float, v1: float) -> None:
        dur = max(self.duration, 0.1)
        w = min(max(v1 - v0, 0.02), dur)
        v0 = min(max(v0, 0.0), dur - w)
        self.v0, self.v1 = v0, v0 + w
        self.update()
        self.viewChanged.emit()

    def zoom(self, factor: float, around: float | None = None) -> None:
        c = self.pos if around is None else around
        self.set_view(c - (c - self.v0) * factor, c + (self.v1 - c) * factor)

    def _t(self, x: float) -> float:
        return self.v0 + (x / max(1, self.width())) * (self.v1 - self.v0)

    def _x(self, t: float) -> float:
        return (t - self.v0) / max(1e-9, self.v1 - self.v0) * self.width()

    # ------------------------------------------------------------ paint
    @staticmethod
    def _columns(data: np.ndarray, t0: float, step: float, n: int, a: float = 0.0, b: float = 1.0):
        """Min and max of `data` (8 kHz) over each column; column k covers the
        times a + b * (t0 + k * step) to one step on (at least one sample)."""
        lo, hi = np.zeros(n, np.float32), np.zeros(n, np.float32)
        if not len(data):
            return lo, hi
        edges = np.floor((a + b * (t0 + np.arange(n + 1) * step)) * SR).astype(np.int64)
        s, e = edges[:-1], np.maximum(edges[1:], edges[:-1] + 1)
        valid = (e > 0) & (s < len(data))
        if not valid.any():
            return lo, hi
        s = np.clip(s[valid], 0, len(data) - 1)
        e = np.clip(e[valid], s + 1, len(data))
        ext = np.append(data, np.float32(0))  # so that len(data) is a valid index
        idx = np.empty(2 * len(s), np.int64)
        idx[0::2], idx[1::2] = s, e
        hi[valid] = np.maximum.reduceat(ext, idx)[0::2]
        lo[valid] = np.minimum.reduceat(ext, idx)[0::2]
        return lo, hi

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(28, 28, 30))
        if self.duration <= 0:
            return
        lane_h = (h - RULER) / 2
        top = QRectF(0, RULER, w, lane_h)
        bottom = QRectF(0, RULER + lane_h, w, lane_h)
        p.fillRect(bottom, QColor(32, 34, 40))
        n = max(1, w)
        step = (self.v1 - self.v0) / n

        # the parts the recording does not reach
        for a, b in self.missing:
            x0, x1 = self._x(a), self._x(b)
            if x1 > 0 and x0 < w:
                p.fillRect(QRectF(x0, bottom.top(), x1 - x0, lane_h), QColor(110, 60, 40, 140))

        for rect, data, color, scale, a, b in (
                (top, self.cam, QColor(150, 150, 160), self._cam_scale, 0.0, 1.0),
                (bottom, self.rec, QColor(90, 170, 240), self._rec_scale, self.a, self.b)):
            lo, hi = self._columns(data, self.v0, step, n, a, b)
            mid, half = rect.center().y(), rect.height() / 2 - 3
            ylo = mid - np.clip(lo * scale, -1, 1) * half
            yhi = mid - np.clip(hi * scale, -1, 1) * half
            ylo = np.maximum(ylo, yhi + 1)
            p.setPen(QPen(color, 1))
            p.drawLines([QLineF(x + 0.5, yhi[x], x + 0.5, ylo[x]) for x in range(n)])

        # ruler
        p.fillRect(QRectF(0, 0, w, RULER), QColor(45, 45, 50))
        f = QFont(self.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        tick = _nice_step(step)
        t = np.ceil(self.v0 / tick) * tick
        p.setPen(QColor(150, 150, 150))
        while t <= self.v1:
            x = self._x(t)
            p.drawLine(QPointF(x, RULER - 5), QPointF(x, RULER))
            label = fmt_time(t) if tick >= 0.1 else f"{t:.3f}"
            p.drawText(QPointF(x + 3, RULER - 6), label)
            t += tick
        p.setPen(QColor(70, 70, 75))
        p.drawLine(QPointF(0, bottom.top()), QPointF(w, bottom.top()))

        # lane names
        p.setPen(QColor(170, 170, 170))
        p.drawText(QPointF(6, top.top() + 14), self.tr_cam)
        p.drawText(QPointF(6, bottom.top() + 14), self.tr_rec)

        # playhead
        x = self._x(self.pos)
        p.setPen(QPen(QColor(240, 200, 60), 1.5))
        p.drawLine(QPointF(x, 0), QPointF(x, h))

    tr_cam = "Camera"
    tr_rec = "Recording"

    # ------------------------------------------------------------ mouse
    def _lane(self, y: float) -> str:
        return "rec" if y > RULER + (self.height() - RULER) / 2 else "seek"

    def mousePressEvent(self, e):
        if self.duration <= 0 or e.button() != Qt.MouseButton.LeftButton:
            return
        x, y = e.position().x(), e.position().y()
        self._drag = self._lane(y)
        self._drag_x = x
        if self._drag == "seek":
            self.seek.emit(min(max(self._t(x), 0.0), self.duration))
        else:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if self._drag == "seek":
            self.seek.emit(min(max(self._t(x), 0.0), self.duration))
        elif self._drag == "rec":
            dx = x - self._drag_x
            self._drag_x = x
            if dx:
                # dragging the recording right makes it play later: an earlier part under each moment
                self.shifted.emit(-dx * (self.v1 - self.v0) / max(1, self.width()) * self.b)
        elif self.duration > 0:
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._lane(y) == "rec" else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def wheelEvent(self, e):
        if self.duration <= 0:
            return
        d = e.angleDelta().y() or e.angleDelta().x()
        if not d:
            return
        if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            w = self.v1 - self.v0
            self.set_view(self.v0 - w * 0.15 * np.sign(d), self.v1 - w * 0.15 * np.sign(d))
        else:
            self.zoom(0.8 if d > 0 else 1.25, self._t(e.position().x()))
        e.accept()
