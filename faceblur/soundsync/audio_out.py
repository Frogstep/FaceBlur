"""Sound playback for the preview: plays a mono float32 buffer on the default
output device through Qt Multimedia, and tells how far it has played (the
clock the picture follows). The buffer can be swapped while playing (A/B
between the camera's and the new sound, or after a nudge) without a jump."""

from __future__ import annotations

import threading
import time

import numpy as np
from PySide6.QtCore import QIODevice, QObject, QTimer
from scipy import signal

# Qt Multimedia is imported only when sound is played: the window (and its
# tests) then also work where it cannot load, e.g. a server without sound.


class _Source(QIODevice):
    """Feeds the sink from a NumPy buffer, converting to the device's format."""

    def __init__(self, fmt):
        super().__init__()
        self.channels = fmt.channelCount()
        self.kind = fmt.sampleFormat().name  # Int16 / Int32 / UInt8 / Float
        self.frame_bytes = fmt.bytesPerFrame()
        self.lock = threading.Lock()
        self.data = np.zeros(0, np.float32)  # mono, at the device's rate
        self.pos = 0

    def set_data(self, data: np.ndarray, pos: int | None = None) -> None:
        with self.lock:
            self.data = data
            if pos is not None:
                self.pos = pos

    def isSequential(self) -> bool:
        return True

    def bytesAvailable(self) -> int:
        with self.lock:
            left = max(0, len(self.data) - self.pos)
        return left * self.frame_bytes + super().bytesAvailable()

    def readData(self, maxlen: int):
        frames = maxlen // self.frame_bytes
        with self.lock:
            chunk = self.data[self.pos:self.pos + frames]
            self.pos += len(chunk)
        if not len(chunk):
            return bytes()
        x = np.clip(chunk, -1.0, 1.0)
        if self.kind == "Int16":
            x = (x * 32767).astype("<i2")
        elif self.kind == "Int32":
            x = (x * 2147483647).astype("<i4")
        elif self.kind == "UInt8":
            x = (x * 127 + 128).astype(np.uint8)
        else:
            x = x.astype("<f4")
        if self.channels > 1:
            x = np.repeat(x, self.channels)
        return x.tobytes()

    def writeData(self, data) -> int:
        return -1


class AudioOut(QObject):
    """play(samples, sr, start_sample) / stop(); clock() is thread-safe."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sink = None  # QAudioSink
        self.source: _Source | None = None
        self.rate = 48000
        self._sr = 48000
        self._base = 0.0  # clock at the start of playing
        self._played = 0.0  # seconds played, as of _stamp
        self._stamp = 0.0
        self._running = False
        self._timer = QTimer(self, interval=20)
        self._timer.timeout.connect(self._update)
        self.error = ""

    def _format(self):
        try:
            from PySide6.QtMultimedia import QAudioFormat, QMediaDevices
        except ImportError as e:
            self.error = str(e)
            return None
        dev = QMediaDevices.defaultAudioOutput()
        if dev.isNull():
            self.error = "no sound output device"
            return None
        fmt = dev.preferredFormat()
        want = QAudioFormat(fmt)
        want.setSampleRate(48000)
        if dev.isFormatSupported(want):
            fmt = want
        return fmt

    def _to_device(self, x: np.ndarray, sr: int) -> np.ndarray:
        if sr == self.rate:
            return x
        g = np.gcd(sr, self.rate)
        return signal.resample_poly(x, self.rate // g, sr // g).astype(np.float32)

    def play(self, samples: np.ndarray, sr: int, start: int = 0) -> bool:
        """Play from sample `start`; False when there is no output device."""
        self.stop()
        fmt = self._format()
        if fmt is None:
            return False
        self.rate, self._sr = fmt.sampleRate(), sr
        self.source = _Source(fmt)
        self.source.open(QIODevice.OpenModeFlag.ReadOnly)
        self.source.set_data(self._to_device(samples, sr), int(start * self.rate / sr))
        from PySide6.QtMultimedia import QAudioSink

        self.sink = QAudioSink(fmt, self)
        self.sink.setBufferSize(int(self.rate * fmt.bytesPerFrame() * 0.1))  # 100 ms: little delay
        self._played, self._stamp, self._running = 0.0, time.perf_counter(), True
        self.sink.start(self.source)
        err = self.sink.error()
        if getattr(err, "name", str(err)) != "NoError":  # (QAudio became QtAudio in Qt 6.7: compare by name)
            self.error = str(err)
            self.stop()
            return False
        self._timer.start()
        return True

    def swap(self, samples: np.ndarray, sr: int) -> None:
        """Play this buffer from the same place on."""
        if self.source is not None:
            self.source.set_data(self._to_device(samples, sr))

    def stop(self) -> None:
        self._timer.stop()
        self._running = False
        if self.sink is not None:
            self.sink.stop()
            self.sink.deleteLater()
            self.sink = None
        if self.source is not None:
            self.source.close()
            self.source = None

    def _update(self) -> None:
        if self.sink is None:
            return
        played = self.sink.processedUSecs() / 1e6
        # what the sink holds but has not played yet is not heard yet
        buffered = max(0, self.sink.bufferSize() - self.sink.bytesFree()) / max(1, self.sink.format().bytesPerFrame())
        self._played = max(0.0, played - buffered / self.rate)
        self._stamp = time.perf_counter()

    def clock(self) -> float:
        """Seconds heard since play() (between updates, moved on by the wall clock)."""
        if not self._running:
            return self._played
        return self._played + (time.perf_counter() - self._stamp)
