"""Startup splash: shown within a fraction of a second of the click, while
PyTorch and the rest load (several seconds), so it is clear the app is coming.

Only PySide6 is imported before the splash is on screen. The heavy imports
then run on a background thread while the splash keeps animating. A lock held
until the main window is up makes a second start (impatient double clicks)
quit at once instead of loading a second copy.
"""

from __future__ import annotations

import sys
import threading
from typing import Callable

from PySide6.QtCore import QDir, QEventLoop, QLockFile, QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QProgressBar, QVBoxLayout, QWidget

from . import i18n
from .i18n import tr

_splash: QWidget | None = None
_status: QLabel | None = None
_lock: QLockFile | None = None


def start() -> bool:
    """Show the splash. False if another FaceBlur is still starting up (then quit)."""
    global _splash, _status, _lock
    app = QApplication.instance() or QApplication(sys.argv)
    app.setOrganizationName("FaceBlur")
    app.setApplicationName("FaceBlur")
    _lock = QLockFile(QDir.temp().filePath("faceblur-starting.lock"))
    _lock.setStaleLockTime(0)  # stale only when its process is gone, however long loading takes
    if not _lock.tryLock(0):
        return False
    i18n.set_language(str(QSettings().value("language", i18n.system_language())))
    app.setStyle("Fusion")

    w = QWidget(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint)
    w.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    w.setWindowTitle("FaceBlur")
    panel = QFrame(w)
    panel.setObjectName("panel")
    panel.setStyleSheet(
        "#panel { background: #252528; border: 1px solid #3d78dc; border-radius: 8px; }"
        "QLabel { color: #e1e1e1; background: transparent; }"
        "QProgressBar { background: #1c1c1e; border: none; border-radius: 3px; max-height: 6px; }"
        "QProgressBar::chunk { background: #3d78dc; border-radius: 3px; }")
    title = QLabel("FaceBlur")
    title.setStyleSheet("font-size: 22pt; font-weight: bold;")
    _status = QLabel(tr("Starting…"))
    _status.setStyleSheet("color: #a0a0a8;")
    bar = QProgressBar()
    bar.setRange(0, 0)  # busy, no percentage
    bar.setTextVisible(False)
    lay = QVBoxLayout(panel)
    lay.setContentsMargins(28, 22, 28, 24)
    lay.setSpacing(10)
    lay.addWidget(title)
    lay.addWidget(_status)
    lay.addWidget(bar)
    outer = QVBoxLayout(w)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(panel)
    w.resize(380, 140)
    screen = app.primaryScreen()
    if screen is not None:
        area = screen.availableGeometry()
        w.move(area.center() - w.rect().center())
    w.show()
    _splash = w
    app.processEvents()
    return True


def status(text: str) -> None:
    if _status is not None:
        _status.setText(tr(text))
        QApplication.processEvents()


def load(text: str, work: Callable[[], None]) -> None:
    """Run `work` (imports) on a thread while the splash keeps painting."""
    if _splash is None:
        work()
        return
    status(text)
    error: list[BaseException] = []

    def target():
        try:
            work()
        except BaseException as e:  # re-raised below, on the main thread
            error.append(e)

    t = threading.Thread(target=target, daemon=True)
    t.start()
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: loop.quit() if not t.is_alive() else None)
    timer.start(30)
    loop.exec()
    timer.stop()
    t.join()
    if error:
        raise error[0]


def finish() -> None:
    """The main window is up: close the splash and let another start go ahead."""
    global _splash, _status, _lock
    if _splash is not None:
        _splash.close()
        _splash.deleteLater()
    _splash = _status = None
    if _lock is not None:
        _lock.unlock()
        _lock = None
