"""SoundSync main window.

Workflow: add the recording (one or more audio files) and the videos (one or
more) -> the place of each video in the recording is found by comparing the
sounds -> check it by watching and listening, nudge it if needed -> Export: one
new file per video, the video copied as it is and the new sound in AAC.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollBar, QSlider, QSplitter,
                               QToolButton, QVBoxLayout, QWidget)

from .. import __version__
from .. import audiosync as sync
from ..gui import i18n
from ..gui.common import PRIMARY_STYLE, VIDEO_EXTS, dark_theme, fmt_time, transport_icon
from ..gui.i18n import HELP_SOUNDSYNC as HELP
from ..gui.i18n import LANGUAGES, tr, trn
from ..gui.widgets import VideoView
from ..gui.workers import Player, Task
from ..video_io import FrameGrabber
from .audio_out import AudioOut
from .waveform import SR as WAVE_SR
from .waveform import Waveform

SR = sync.SR_OUT

HINT = ("Add the recording and the videos: where each video lies in the recording is found by comparing the "
        "sounds. Listen to check it (A switches between the new and the camera's sound), nudge it if needed, "
        "then export.")
_WINDOWS: list = []
_STATUS_MARK = {"ok": "✓", "weak": "?", "guessed": "≈", "none": "✗", "manual": "✎"}


def _audio_filter() -> str:
    return f"{tr('Sound files')} ({sync.AUDIO_EXTS});;{tr('All files')} (*)"


def _video_filter() -> str:
    return f"{tr('Videos')} ({VIDEO_EXTS});;{tr('All files')} (*)"


def _ms(seconds: float) -> str:
    v = round(seconds * 1000, 1)
    return f"{v + 0.0:+.1f}"  # (no "-0.0")


class SyncWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SoundSync")
        self._fit_to_screen()
        self.setAcceptDrops(True)

        self.audio_files: list[sync.AudioFile] = []
        self.rec: sync.Recording | None = None
        self.clips: list[sync.Clip] = []
        self.syncs: dict[Path, sync.ClipSync] = {}
        self.drift = 0.0
        self.drift_found = False
        self.settings = sync.Settings()
        self.rec8: np.ndarray | None = None  # the recording at 8 kHz (matching, lanes)
        self.cam8: dict[Path, np.ndarray] = {}
        self.cur: int = -1
        self.grabber: FrameGrabber | None = None
        self.frame = 0

        self.task: Task | None = None  # matching or exporting
        self.preview_task: Task | None = None
        self._preview_pending = False
        self._cam48: tuple[Path, np.ndarray] | None = None
        self._raw: tuple[Path, str, float, np.ndarray] | None = None  # (clip, channel, t0, samples)
        self._audio: tuple[Path, np.ndarray] | None = None  # the rendered new sound of the current clip
        self.player: Player | None = None
        self.audio_out = AudioOut(self)
        self._play_when_ready = False
        self._hear_camera = False
        self._outputs: dict[Path, Path] = {}
        self._stage_t0: float | None = None
        self._dirty: set[Path] = set()
        self._wave_clip: Path | None = None  # whose sound the lanes show

        self._build_ui()
        self._build_menu()
        self._save_timer = QTimer(self, singleShot=True, interval=800)
        self._save_timer.timeout.connect(self.save_all)
        self._preview_timer = QTimer(self, singleShot=True, interval=150)
        self._preview_timer.timeout.connect(self._start_preview)
        self._set_enabled()

    # ================================================================ UI
    def _build_ui(self) -> None:
        split = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(split)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 6, 6)
        self.view = VideoView()
        self.view.drawing_enabled = False
        lv.addWidget(self.view, 1)
        self.wave = Waveform()
        self.wave.tr_cam, self.wave.tr_rec = tr("Camera"), tr("Recording")
        self.wave.seek.connect(lambda t: self.seek(self._frame_at(t)))
        self.wave.shifted.connect(self._drag_shift)
        self.wave.viewChanged.connect(self._sync_scroll)
        lv.addWidget(self.wave)
        self.scroll = QScrollBar(Qt.Orientation.Horizontal)
        self.scroll.valueChanged.connect(self._scrolled)
        lv.addWidget(self.scroll)

        bar = QHBoxLayout()
        icon_color = self.palette().buttonText().color()
        self._play_icons = {k: transport_icon(k, icon_color) for k in ("play", "pause")}

        def tbtn(kind, tip, fn):
            b = QToolButton()
            b.setIcon(self._play_icons.get(kind) or transport_icon(kind, icon_color))
            b.setIconSize(QSize(22, 22))
            b.setToolTip(tr(tip))
            b.setMinimumSize(44, 36)
            b.clicked.connect(fn)
            bar.addWidget(b)
            return b
        tbtn("back_second", "Previous second (Shift+Left)", lambda: self.step(-self._fps_int()))
        tbtn("back_frame", "Previous frame (Left)", lambda: self.step(-1))
        self.play_btn = tbtn("play", "Play / pause (Space)", self.toggle_play)
        tbtn("frame", "Next frame (Right)", lambda: self.step(1))
        tbtn("second", "Next second (Shift+Right)", lambda: self.step(self._fps_int()))
        self.ab_btn = QPushButton()
        self.ab_btn.setCheckable(True)
        self.ab_btn.setMinimumWidth(170)
        self.ab_btn.setToolTip(tr("Switch between the new sound and the camera's own sound (A)"))
        self.ab_btn.toggled.connect(self._set_hear_camera)
        bar.addWidget(self.ab_btn)
        self.pos_label = QLabel("–")
        self.pos_label.setMinimumWidth(170)
        bar.addWidget(self.pos_label)
        bar.addStretch(1)
        zoom_in = QPushButton(tr("Zoom in"))
        zoom_in.setToolTip(tr("Zoom the sound lanes in around the playhead (mouse wheel over the lanes)"))
        zoom_in.clicked.connect(lambda: self.wave.zoom(0.25))
        zoom_out = QPushButton(tr("Whole video"))
        zoom_out.clicked.connect(lambda: self.wave.set_view(0, self.wave.duration))
        bar.addWidget(zoom_in)
        bar.addWidget(zoom_out)
        lv.addLayout(bar)

        self.nudge_bar = QWidget()
        nb = QHBoxLayout(self.nudge_bar)
        nb.setContentsMargins(0, 0, 0, 0)
        nb.addWidget(QLabel(tr("Move the sound:")))

        def nbtn(text, tip, seconds):
            b = QPushButton(text)
            b.setToolTip(tr(tip))
            b.clicked.connect(lambda: self.nudge(seconds() if callable(seconds) else seconds))
            nb.addWidget(b)
            return b
        nbtn(tr("◀ 1 frame"), "Sound one frame earlier", lambda: -1 / self._fps())
        nbtn("◀ 10 ms", "Sound 10 ms earlier ([)", -0.010)
        nbtn("◀ 1 ms", "Sound 1 ms earlier (,)", -0.001)
        self.nudge_label = QLabel("0.0 ms")
        self.nudge_label.setMinimumWidth(90)
        self.nudge_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.nudge_label.setToolTip(tr("How far the sound was moved from where it was found "
                                       "(+ = later, − = earlier)"))
        nb.addWidget(self.nudge_label)
        nbtn("1 ms ▶", "Sound 1 ms later (.)", 0.001)
        nbtn("10 ms ▶", "Sound 10 ms later (])", 0.010)
        nbtn(tr("1 frame ▶"), "Sound one frame later", lambda: 1 / self._fps())
        self.reset_nudge_btn = QPushButton(tr("Back to found"))
        self.reset_nudge_btn.setToolTip(tr("Put the sound back where it was found"))
        self.reset_nudge_btn.clicked.connect(self.reset_nudge)
        nb.addWidget(self.reset_nudge_btn)
        nb.addSpacing(12)
        self.together_cb = QCheckBox(tr("All videos together"))
        self.together_cb.setChecked(True)
        self.together_cb.setToolTip(tr("Move the sound of every video by the same amount (e.g. when the camera's "
                                       "sound is always a little late)"))
        nb.addWidget(self.together_cb)
        nb.addStretch(1)
        lv.addWidget(self.nudge_bar)

        self.hint = QLabel(tr(HINT))
        self.hint.setStyleSheet("color: #999;")
        self.hint.setWordWrap(True)
        lv.addWidget(self.hint)
        split.addWidget(left)

        # ---- right: side panel
        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(6, 6, 6, 6)

        g = QGroupBox(tr("Recording"))
        gv = QVBoxLayout(g)
        self.rec_label = QLabel(tr("No recording yet."))
        self.rec_label.setWordWrap(True)
        self.rec_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        gv.addWidget(self.rec_label)
        row = QHBoxLayout()
        b = QPushButton(tr("Add recording…"))
        b.setToolTip(tr("The sound file(s) from the better recorder"))
        b.clicked.connect(self.add_audio_dialog)
        row.addWidget(b, 1)
        self.clear_rec_btn = QPushButton(tr("Clear"))
        self.clear_rec_btn.clicked.connect(self.clear_recording)
        row.addWidget(self.clear_rec_btn)
        gv.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Stereo:")))
        self.channel_combo = QComboBox()
        for code, text in (("mix", "Both channels mixed"), ("left", "Left channel only"),
                           ("right", "Right channel only")):
            self.channel_combo.addItem(tr(text), code)
        self.channel_combo.setToolTip(tr("The output is mono. For a recorder with a different microphone on each "
                                         "channel, pick the better one."))
        self.channel_combo.currentIndexChanged.connect(self._channel_changed)
        row.addWidget(self.channel_combo, 1)
        gv.addLayout(row)
        sv.addWidget(g)

        g = QGroupBox(tr("Videos"))
        gv = QVBoxLayout(g)
        self.clip_list = QListWidget()
        self.clip_list.setMinimumHeight(110)
        self.clip_list.currentRowChanged.connect(self.select)
        gv.addWidget(self.clip_list)
        row = QHBoxLayout()
        b = QPushButton(tr("Add videos…"))
        b.clicked.connect(self.add_video_dialog)
        row.addWidget(b, 1)
        self.remove_btn = QPushButton(tr("Remove"))
        self.remove_btn.setToolTip(tr("Take the selected video off the list"))
        self.remove_btn.clicked.connect(self.remove_clip)
        row.addWidget(self.remove_btn)
        gv.addLayout(row)
        sv.addWidget(g)

        g = QGroupBox(tr("Sync"))
        gv = QVBoxLayout(g)
        self.summary = QLabel("–")
        self.summary.setWordWrap(True)
        gv.addWidget(self.summary)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Starts in the recording at")))
        self.place_spin = QDoubleSpinBox()
        self.place_spin.setDecimals(3)
        self.place_spin.setSuffix(" s")
        self.place_spin.setRange(-86400, 86400)
        self.place_spin.setSingleStep(0.001)
        self.place_spin.setKeyboardTracking(False)
        self.place_spin.setToolTip(tr("Where the selected video's first frame is in the recording. Type a place "
                                      "to put the sound there by hand."))
        self.place_spin.valueChanged.connect(self._place_typed)
        row.addWidget(self.place_spin, 1)
        gv.addLayout(row)
        self.drift_cb = QCheckBox(tr("Correct the clock drift"))
        self.drift_cb.setChecked(True)
        self.drift_cb.toggled.connect(self._drift_toggled)
        gv.addWidget(self.drift_cb)
        self.drift_label = QLabel("")
        self.drift_label.setWordWrap(True)
        self.drift_label.setStyleSheet("color: #999;")
        gv.addWidget(self.drift_label)
        self.match_btn = QPushButton(tr("Find again"))
        self.match_btn.setToolTip(tr("Compare the sounds again and forget the nudges"))
        self.match_btn.clicked.connect(lambda: self.start_match(reset=True))
        gv.addWidget(self.match_btn)
        sv.addWidget(g)

        g = QGroupBox(tr("Volume"))
        gv = QVBoxLayout(g)
        row = QHBoxLayout()
        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        lo, hi = sync.GAIN_RANGE
        self.gain_slider.setRange(int(lo * 2), int(hi * 2))  # half dB steps
        self.gain_slider.setValue(0)
        self.gain_slider.valueChanged.connect(self._gain_changed)
        row.addWidget(self.gain_slider, 1)
        self.gain_label = QLabel("+0.0 dB")
        self.gain_label.setMinimumWidth(64)
        row.addWidget(self.gain_label)
        self.auto_btn = QPushButton(tr("Auto"))
        self.auto_btn.setToolTip(tr("Pick a volume from how loud the recording is"))
        self.auto_btn.clicked.connect(self._auto_gain)
        row.addWidget(self.auto_btn)
        gv.addLayout(row)
        note = QLabel(tr("Loud peaks are turned down smoothly (limiter), so raising the volume does not crackle."))
        note.setStyleSheet("color: #999;")
        note.setWordWrap(True)
        gv.addWidget(note)
        sv.addWidget(g)

        g = QGroupBox(tr("Export"))
        gv = QVBoxLayout(g)
        self.replace_rb = QRadioButton(tr("Replace the camera's sound"))
        self.keep_rb = QRadioButton(tr("Keep the camera's sound as a second track"))
        self.replace_rb.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.replace_rb)
        grp.addButton(self.keep_rb)
        self.keep_rb.toggled.connect(self._keep_toggled)
        gv.addWidget(self.replace_rb)
        gv.addWidget(self.keep_rb)
        row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText(tr("Next to each video"))
        self.folder_edit.setToolTip(tr("Folder for the new files (empty: next to each video)"))
        browse = QPushButton(tr("…"))
        browse.setMaximumWidth(36)
        browse.setToolTip(tr("Choose the folder"))
        browse.clicked.connect(self._browse_folder)
        row.addWidget(self.folder_edit, 1)
        row.addWidget(browse)
        gv.addLayout(row)
        note = QLabel(tr("One new file per video, <name>.sound.mp4: the video is copied (no quality loss), the new "
                         "sound is AAC 128 kbps mono."))
        note.setStyleSheet("color: #999;")
        note.setWordWrap(True)
        gv.addWidget(note)
        row = QHBoxLayout()
        self.export_btn = QPushButton(tr("Export  (Ctrl+E)"))
        self.export_btn.setMinimumHeight(40)
        self.export_btn.setStyleSheet(PRIMARY_STYLE)
        self.export_btn.clicked.connect(self.start_export)
        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.clicked.connect(self.cancel_task)
        row.addWidget(self.export_btn, 2)
        row.addWidget(self.cancel_btn, 1)
        gv.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setMaximumHeight(18)
        gv.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        gv.addWidget(self.status)
        row = QHBoxLayout()
        self.videocut_btn = QPushButton(tr("Open in VideoCut"))
        self.videocut_btn.setToolTip(tr("Open the selected video's new file in VideoCut, to cut it"))
        self.videocut_btn.clicked.connect(self._open_in_videocut)
        self.show_btn = QPushButton(tr("Show in folder"))
        self.show_btn.clicked.connect(self._show_output)
        row.addWidget(self.videocut_btn)
        row.addWidget(self.show_btn)
        gv.addLayout(row)
        sv.addWidget(g)
        sv.addStretch(1)
        side.setMinimumWidth(360)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([1100, 400])

        self.view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.wave.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for key, fn in (("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1)),
                        ("Shift+Left", lambda: self.step(-self._fps_int())),
                        ("Shift+Right", lambda: self.step(self._fps_int())),
                        ("Home", lambda: self.seek(0)), ("End", lambda: self.seek(10**9)),
                        ("Space", self.toggle_play), ("A", self.ab_btn.toggle),
                        (",", lambda: self.nudge(-0.001)), (".", lambda: self.nudge(0.001)),
                        ("[", lambda: self.nudge(-0.010)), ("]", lambda: self.nudge(0.010)),
                        ("+", lambda: self.wave.zoom(0.5)), ("-", lambda: self.wave.zoom(2.0))):
            sc = QShortcut(QKeySequence(key), left)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        self._update_ab()

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu(tr("&File"))
        a = QAction(tr("Add &recording…"), self)
        a.triggered.connect(self.add_audio_dialog)
        m.addAction(a)
        a = QAction(tr("Add &videos…"), self)
        a.setShortcut(QKeySequence.StandardKey.Open)
        a.triggered.connect(self.add_video_dialog)
        m.addAction(a)
        self.export_action = QAction(tr("&Export"), self)
        self.export_action.setShortcut(QKeySequence("Ctrl+E"))
        self.export_action.triggered.connect(self.start_export)
        m.addAction(self.export_action)
        self.videocut_action = QAction(tr("Open the new file in VideoCut"), self)
        self.videocut_action.triggered.connect(self._open_in_videocut)
        m.addAction(self.videocut_action)
        m.addSeparator()
        a = QAction(tr("E&xit"), self)
        a.triggered.connect(self.close)
        m.addAction(a)
        lang = self.menuBar().addMenu(tr("&Language"))
        self.lang_actions = {}
        group = QActionGroup(self)
        for code, name in LANGUAGES.items():
            a = QAction(name, self, checkable=True, checked=code == i18n.language())
            a.triggered.connect(lambda _=False, c=code: self._set_language(c))
            group.addAction(a)
            lang.addAction(a)
            self.lang_actions[code] = a
        h = self.menuBar().addMenu(tr("&Help"))
        a = QAction(tr("How to use"), self)
        a.triggered.connect(lambda: QMessageBox.information(self, tr("How to use"), tr(HELP)))
        h.addAction(a)
        h.addSeparator()
        a = QAction(f"SoundSync {__version__}", self)
        a.setEnabled(False)
        h.addAction(a)

    def _fit_to_screen(self) -> None:
        saved = QSettings().value("geometry")
        if saved is not None and self.restoreGeometry(saved):
            return
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1400, 900)
            return
        area = screen.availableGeometry()
        w, h = min(1500, int(area.width() * 0.9)), min(980, int(area.height() * 0.9))
        self.resize(w, h)
        self.move(area.x() + (area.width() - w) // 2, area.y() + (area.height() - h) // 2)

    def _set_enabled(self) -> None:
        busy = self.task is not None
        clip = self._clip()
        synced = clip is not None and clip.path in self.syncs
        ready = self.rec is not None and bool(self.clips) and len(self.syncs) == len(self.clips)
        self.export_btn.setEnabled(ready and not busy)
        self.export_action.setEnabled(ready and not busy)
        self.cancel_btn.setEnabled(busy)
        self.nudge_bar.setEnabled(synced and not busy)
        self.place_spin.setEnabled(synced and not busy)
        self.match_btn.setEnabled(self.rec is not None and bool(self.clips) and not busy)
        self.remove_btn.setEnabled(clip is not None and not busy)
        self.clear_rec_btn.setEnabled(self.rec is not None and not busy)
        self.channel_combo.setEnabled(self.rec is not None and self.rec.channels >= 2 and not busy)
        self.drift_cb.setEnabled(self.drift_found and not busy)
        self.auto_btn.setEnabled(ready and self.rec8 is not None and not busy)
        out = self._outputs.get(clip.path) if clip else None
        has_out = out is not None and out.exists()
        self.videocut_btn.setEnabled(has_out)
        self.videocut_action.setEnabled(has_out)
        self.show_btn.setEnabled(has_out)

    # ============================================================ helpers
    def _clip(self) -> sync.Clip | None:
        return self.clips[self.cur] if 0 <= self.cur < len(self.clips) else None

    def _fps(self) -> float:
        c = self._clip()
        return c.info.fps_float if c else 30.0

    def _fps_int(self) -> int:
        return int(round(self._fps()))

    def _frame_at(self, t: float) -> int:
        return int(round(t * self._fps()))

    def _mapping(self, clip: sync.Clip) -> tuple[float, float]:
        return sync.mapping(self.syncs[clip.path], self.drift, clip.duration, self.settings.drift_fix)

    def _missing(self, clip: sync.Clip) -> list[tuple[float, float]]:
        return sync.missing_parts(self.syncs[clip.path], self.drift, clip, self.rec.duration,
                                  self.settings.drift_fix)

    # ============================================================ adding files
    def add_audio_dialog(self) -> None:
        start = QSettings().value("last_dir", "")
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Add recording"), start, _audio_filter())
        if paths:
            self.add_files(paths, kind="audio")

    def add_video_dialog(self) -> None:
        start = QSettings().value("last_dir", "")
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Add videos"), start, _video_filter())
        if paths:
            self.add_files(paths, kind="video")

    def add_files(self, paths, kind: str | None = None) -> None:
        """Add sound files to the recording and videos to the list (kind None:
        told apart by whether the file has video frames)."""
        if self.task is not None:
            QMessageBox.information(self, "SoundSync", tr("Finish or cancel the current job first."))
            return
        audio, videos, errors = [], [], []
        for path in paths:
            p = Path(path)
            try:
                if kind == "audio":
                    audio.append(sync.probe_audio(p))
                    continue
                try:
                    videos.append(sync.probe_clip(p))
                except Exception:
                    if kind == "video":
                        raise
                    audio.append(sync.probe_audio(p))
            except Exception as e:
                errors.append(f"{p.name}: {tr(str(e).splitlines()[0]) if str(e) else type(e).__name__}")
        if paths:
            QSettings().setValue("last_dir", str(Path(paths[0]).parent))
        if errors:
            QMessageBox.warning(self, tr("Cannot open"), "\n".join(errors))
        changed = False
        if audio:
            known = {f.path.resolve() for f in self.audio_files}
            new = [f for f in audio if f.path.resolve() not in known]
            if new:
                self.audio_files = sync.Recording.order(self.audio_files + new)
                self.rec = sync.Recording(self.audio_files)
                self.rec8 = None
                self.syncs.clear()  # placed in a different recording now
                changed = True
        if videos:
            known = {c.path.resolve() for c in self.clips}
            new = [c for c in videos if c.path.resolve() not in known]
            if new:
                self.clips = sync.order_clips(self.clips + new)
                changed = True
        if changed:
            self._files_changed()

    def clear_recording(self) -> None:
        if self.task is not None:
            return
        self.save_all()
        self._stop_player()
        self.audio_files, self.rec, self.rec8 = [], None, None
        self.syncs.clear()
        self._raw = self._audio = None
        self._files_changed()

    def remove_clip(self) -> None:
        clip = self._clip()
        if clip is None or self.task is not None:
            return
        self.save_all()
        self._stop_player()
        self.clips.remove(clip)
        self.syncs.pop(clip.path, None)
        self.cam8.pop(clip.path, None)
        self._files_changed()

    def _files_changed(self) -> None:
        if self.rec is None:
            self.rec_label.setText(tr("No recording yet."))
        else:
            lines = [f"{f.path.name}  ({fmt_time(f.duration)}, {f.channels} ch, {f.codec})"
                     for f in self.rec.files]
            if len(lines) > 1:
                lines.append(tr("{n} files, {total} in all, played one after another.", n=len(lines),
                                total=fmt_time(self.rec.duration)))
            self.rec_label.setText("\n".join(lines))
        cur = self._clip()
        self.clip_list.blockSignals(True)
        self.clip_list.clear()
        for c in self.clips:
            self.clip_list.addItem(QListWidgetItem(c.path.name))
        self.clip_list.blockSignals(False)
        self._refresh_list()
        idx = self.clips.index(cur) if cur in self.clips else (0 if self.clips else -1)
        self.cur = -2  # make select() load it again
        self.clip_list.setCurrentRow(idx)
        if idx < 0:
            self.select(-1)
        self._set_enabled()
        if self.rec is not None and self.clips:
            self._restore_or_match()

    # ============================================================ matching
    def _restore_or_match(self) -> None:
        missing = [c for c in self.clips if c.path not in self.syncs]
        if not missing:
            return
        restored = {}
        for c in missing:
            saved = sync.load_sync(c, self.rec)
            if saved:
                restored[c.path] = saved
        if len(restored) == len(missing):
            first = next(iter(restored.values()))
            if not self.syncs:  # take the saved drift and settings
                self.drift, self.drift_found = first["drift"], first["drift_found"]
                self._apply_settings(first["settings"])
            for p, saved in restored.items():
                self.syncs[p] = saved["sync"]
            self.status.setText(tr("The places saved for these videos were restored."))
            self.start_match(read_only=True)
        else:
            self.start_match()

    def start_match(self, reset: bool = False, read_only: bool = False) -> None:
        """Find every clip in the recording (read_only: only read the sounds for
        the lanes, the places are known)."""
        if self.rec is None or not self.clips or self.task is not None:
            return
        self._stop_player()
        rec, clips, rec8, channel = self.rec, list(self.clips), self.rec8, self.settings.channel
        cam8 = dict(self.cam8)
        shifts = {} if reset else {p: s.shift for p, s in self.syncs.items()}

        def job(progress, cancel):
            nonlocal rec8
            if rec8 is None:
                progress("Reading the recording", 0, 1)
                rec8 = rec.read(0.0, rec.duration, sync.SR_MATCH, "mix", cancel)
            for k, c in enumerate(clips):
                if c.path not in cam8:
                    progress("Reading the videos' sound", k, len(clips))
                    cam8[c.path] = sync.clip_sound(c, sync.SR_MATCH, cancel)
            res = None if read_only else sync.match(rec, clips, progress, cancel, rec8=rec8,
                                                    clip8s=[cam8[c.path] for c in clips])
            return rec8, cam8, res

        def done(result):
            rec8_, cam8_, res = result
            if self.rec is not rec:
                return
            self.rec8 = rec8_
            self.cam8.update(cam8_)
            if res is not None:
                self.drift, self.drift_found = res.drift, res.drift_found
                for c, s in zip(clips, res.syncs):
                    s.shift = shifts.get(c.path, 0.0)
                    self.syncs[c.path] = s
                    self._dirty.add(c.path)
                self._save_timer.start()
                self.status.setText(self._match_report(clips))
            self._refresh_list()
            self._show_clip_sync()
            self._schedule_preview()

        self.task = Task(job, self)
        self.task.progress.connect(self._on_progress)
        self.task.done.connect(done)
        self.task.failed.connect(self._on_failed)
        self.task.cancelled.connect(lambda: self.status.setText(tr("Cancelled.")))
        self.task.finished.connect(self._on_task_finished)
        self._stage_t0 = None
        self.progress.setRange(0, 0)
        self.progress.setFormat(tr("Reading the sound") if read_only else tr("Matching"))
        if not read_only:
            self.status.setText(tr("Comparing the sounds…"))
        self.task.start()
        self._set_enabled()

    def _match_report(self, clips) -> str:
        counts = {}
        for c in clips:
            st = self.syncs[c.path].status
            counts[st] = counts.get(st, 0) + 1
        parts = []
        if counts.get("ok"):
            parts.append(trn(counts["ok"], "{n} video found.", "{n} videos found."))
        if counts.get("weak"):
            parts.append(trn(counts["weak"], "{n} video found, but not for sure: check it.",
                             "{n} videos found, but not for sure: check them."))
        if counts.get("guessed"):
            parts.append(trn(counts["guessed"], "{n} video could not be found by its sound and was placed by "
                                                "guess: check it.",
                             "{n} videos could not be found by their sound and were placed by guess: check them."))
        if counts.get("none"):
            parts.append(trn(counts["none"], "{n} video was not found: place it by hand.",
                             "{n} videos were not found: place them by hand."))
        if self.drift_found:
            parts.append(tr("Clock drift found and corrected (see Sync)."))
        return " ".join(parts)

    def _refresh_list(self) -> None:
        for k, c in enumerate(self.clips):
            item = self.clip_list.item(k)
            if item is None:
                continue
            s = self.syncs.get(c.path)
            if s is None or self.rec is None:
                item.setText(f"   {c.path.name}   {fmt_time(c.duration)}")
                item.setToolTip("")
                continue
            a, _ = self._mapping(c)
            miss = self._missing(c)
            text = f"{_STATUS_MARK.get(s.status, '?')}  {c.path.name}   {fmt_time(c.duration)}   " + \
                tr("at {t}", t=fmt_time(a))
            if miss:
                text += "   " + tr("(partly no recording)")
            item.setText(text)
            item.setToolTip(self._status_text(s))

    @staticmethod
    def _status_text(s: sync.ClipSync) -> str:
        return {
            "ok": tr("Found by its sound ({k} of {n} checks agree).", k=s.windows, n=s.windows_total),
            "weak": tr("Found, but not for sure ({k} of {n} checks agree): check it by ear.", k=s.windows,
                       n=s.windows_total),
            "guessed": tr("Not found by its sound: placed right after the previous video, or by the files' "
                          "times. Check it."),
            "none": tr("Not found. Drag the recording lane or type where the video starts in the recording."),
            "manual": tr("Placed by hand."),
        }.get(s.status, "")

    # ============================================================ selection
    def select(self, row: int) -> None:
        if row == self.cur:
            return
        self._stop_player()
        self.cur = row
        clip = self._clip()
        self._audio = None
        if clip is None:
            self.grabber = None
            self.view.set_image(None)
            self.wave.clear()
            self._wave_clip = None
            self.setWindowTitle("SoundSync")
            self.summary.setText("–")
            self.pos_label.setText("–")
            self._set_enabled()
            return
        self.setWindowTitle(f"SoundSync – {clip.path.name}")
        self.grabber = FrameGrabber(clip.info)
        self.frame = 0
        self.wave.clear()
        self._wave_clip = None
        self._show_clip_sync()
        self.show_frame()
        self._schedule_preview()
        self._set_enabled()
        self.view.setFocus()

    def _show_clip_sync(self) -> None:
        """The selected clip's lanes, place and notes."""
        clip = self._clip()
        if clip is None:
            return
        s = self.syncs.get(clip.path)
        cam = self.cam8.get(clip.path)
        if cam is not None and self.rec8 is not None and self._wave_clip != clip.path:
            self.wave.set_clip(cam, self.rec8, clip.duration)
            self._wave_clip = clip.path
        self._update_drift_label()
        if s is None or self.rec is None:
            self.summary.setText(tr("Add the recording.") if self.rec is None else tr("Comparing the sounds…"))
            self.nudge_label.setText("–")
            self._set_enabled()
            return
        a, b = self._mapping(clip)
        miss = self._missing(clip)
        self.wave.set_mapping(a, b, miss)
        lines = [tr("Starts at {t} in the recording.", t=fmt_time(a)), self._status_text(s)]
        if sync.stretched(clip.audio_duration, clip):
            diff = clip.audio_duration - clip.duration
            lines.append(tr("The camera's own sound is {s} s {way} than its picture (a wrong sample rate): it is "
                            "stretched to the picture's length.", s=f"{abs(diff):.2f}",
                            way=tr("shorter") if diff < 0 else tr("longer")))
        if abs(s.shift) > 1e-6:
            lines.append(tr("Moved by hand: {ms} ms.", ms=_ms(-s.shift)))
        for x, y in miss:
            lines.append(tr("No recording for {a}–{b}: the camera's sound is used there.", a=fmt_time(x),
                            b=fmt_time(y)))
        if self.cur > 0:
            prev = self.clips[self.cur - 1]
            ps = self.syncs.get(prev.path)
            if ps is not None:
                pa, pb = self._mapping(prev)
                gap = a - (pa + pb * prev.duration)
                if gap < -0.5:
                    lines.append(tr("⚠ Overlaps the previous video by {s} s in the recording: check the order of "
                                    "the videos or the place found.", s=f"{-gap:.1f}"))
                elif abs(gap) <= 0.5:
                    lines.append(tr("Follows the previous video without a break."))
                else:
                    lines.append(tr("Starts {t} after the previous video ends.", t=fmt_time(gap)))
        self.summary.setText("\n".join(lines))
        self.nudge_label.setText(f"{_ms(-s.shift)} ms")
        self.place_spin.blockSignals(True)
        self.place_spin.setValue(a)
        self.place_spin.blockSignals(False)
        self._refresh_list()
        self._set_enabled()

    def _update_drift_label(self) -> None:
        if not self.syncs:
            self.drift_label.setText("")
            return
        clip = self._clip()
        s = self.syncs.get(clip.path) if clip else None
        drift = s.drift if s is not None and s.drift is not None else self.drift
        if not self.drift_found or not drift:
            self.drift_label.setText(tr("No clock drift between the devices."))
            return
        ppm = drift * 1e6
        over = abs(drift) * (clip.duration if clip else 60)
        text = tr("The recorder's clock runs {ppm} ppm {way} than the camera's: {ms} ms over this video.",
                  ppm=f"{abs(ppm):.0f}", way=tr("faster") if ppm > 0 else tr("slower"), ms=f"{over * 1000:.1f}")
        text += " " + (tr("Corrected.") if self.settings.drift_fix else tr("Not corrected."))
        self.drift_label.setText(text)

    # ============================================================ moving the sound
    def _shift_by(self, delta: float) -> None:
        """Move the recording by delta s (recording time) for this clip or all."""
        clip = self._clip()
        if clip is None or clip.path not in self.syncs:
            return
        targets = self.clips if self.together_cb.isChecked() else [clip]
        for c in targets:
            s = self.syncs.get(c.path)
            if s is not None:
                s.shift += delta
                self._dirty.add(c.path)
        self._save_timer.start()
        self._show_clip_sync()
        self._schedule_preview()

    def nudge(self, seconds: float) -> None:
        """Sound later (+) or earlier (−) by `seconds`."""
        self._shift_by(-seconds)

    def _drag_shift(self, delta: float) -> None:
        self._shift_by(delta)

    def reset_nudge(self) -> None:
        clip = self._clip()
        if clip is None or clip.path not in self.syncs:
            return
        targets = self.clips if self.together_cb.isChecked() else [clip]
        for c in targets:
            s = self.syncs.get(c.path)
            if s is not None:
                s.shift = 0.0
                if s.status == "manual":
                    s.status = "none"
                self._dirty.add(c.path)
        self._save_timer.start()
        self._show_clip_sync()
        self._schedule_preview()

    def _place_typed(self, value: float) -> None:
        clip = self._clip()
        if clip is None or clip.path not in self.syncs:
            return
        a, _ = self._mapping(clip)
        s = self.syncs[clip.path]
        if s.status == "none":
            s.status = "manual"
        s.shift += value - a  # only this video: typing is about this one
        self._dirty.add(clip.path)
        self._save_timer.start()
        self._show_clip_sync()
        self._schedule_preview()

    # ============================================================ settings
    def _apply_settings(self, st: sync.Settings) -> None:
        self.settings = st
        for w in (self.drift_cb, self.gain_slider, self.channel_combo, self.keep_rb, self.replace_rb):
            w.blockSignals(True)
        self.drift_cb.setChecked(st.drift_fix)
        self.gain_slider.setValue(int(round(st.gain_db * 2)))
        self.gain_label.setText(f"{st.gain_db:+.1f} dB")
        i = self.channel_combo.findData(st.channel)
        self.channel_combo.setCurrentIndex(max(0, i))
        self.keep_rb.setChecked(st.keep_camera)
        self.replace_rb.setChecked(not st.keep_camera)
        for w in (self.drift_cb, self.gain_slider, self.channel_combo, self.keep_rb, self.replace_rb):
            w.blockSignals(False)

    def _settings_changed(self, render: bool = True) -> None:
        self._dirty.update(self.syncs)
        self._save_timer.start()
        if render:
            self._schedule_preview()

    def _drift_toggled(self, on: bool) -> None:
        self.settings.drift_fix = on
        self._settings_changed()
        self._show_clip_sync()

    def _gain_changed(self, v: int) -> None:
        self.settings.gain_db = v / 2
        self.gain_label.setText(f"{self.settings.gain_db:+.1f} dB")
        self._settings_changed()

    def _channel_changed(self, _i: int) -> None:
        self.settings.channel = self.channel_combo.currentData() or "mix"
        self._raw = None
        self._settings_changed()

    def _keep_toggled(self, on: bool) -> None:
        self.settings.keep_camera = on
        self._settings_changed(render=False)

    def _auto_gain(self) -> None:
        if self.rec8 is None:
            return
        parts = []
        for c in self.clips:
            if c.path not in self.syncs:
                continue
            a, b = self._mapping(c)
            i0, i1 = max(0, int(a * WAVE_SR)), min(len(self.rec8), int((a + b * c.duration) * WAVE_SR))
            if i1 > i0:
                parts.append(self.rec8[i0:i1])
        level = sync.loudness_db(np.concatenate(parts), WAVE_SR) if parts else None
        self.gain_slider.setValue(int(round(sync.auto_gain(level) * 2)))

    # ============================================================ preview sound
    def _schedule_preview(self) -> None:
        self._preview_timer.start()

    def _start_preview(self) -> None:
        clip = self._clip()
        if clip is None or self.rec is None or clip.path not in self.syncs:
            return
        if self.preview_task is not None:
            self._preview_pending = True
            return
        rec, s = self.rec, sync.ClipSync(**vars(self.syncs[clip.path]))
        drift, st = self.drift, sync.Settings(**vars(self.settings))
        cam48 = self._cam48[1] if self._cam48 and self._cam48[0] == clip.path else None
        raw = self._raw if self._raw and self._raw[0] == clip.path and self._raw[1] == st.channel else None

        def job(progress, cancel):
            cam = cam48 if cam48 is not None else sync.clip_sound(clip, SR, cancel)
            a, b = sync.mapping(s, drift, clip.duration, st.drift_fix)
            end = a + b * clip.duration
            r = raw
            if r is None or not (r[2] <= a and end <= r[2] + len(r[3]) / SR):
                t0, data = sync.read_around(rec, a, end - a, SR, st.channel, margin=3.0, cancel=cancel)
                r = (clip.path, st.channel, t0, data)
            audio = sync.render(rec, clip, s, drift, st, sr=SR, camera=cam, raw=(r[2], r[3]), cancel=cancel)
            return clip.path, cam, r, audio

        def done(result):
            path, cam, r, audio = result
            self._cam48, self._raw = (path, cam), r
            clip_now = self._clip()
            if clip_now is not None and clip_now.path == path:
                self._audio = (path, audio)
                if self.player is not None:
                    self.audio_out.swap(cam if self._hear_camera else audio, SR)
                if self._play_when_ready:
                    self._play_when_ready = False
                    self.toggle_play()

        def finished():
            self.preview_task = None
            if self._preview_pending:
                self._preview_pending = False
                self._start_preview()

        self.preview_task = Task(job, self)
        self.preview_task.done.connect(done)
        self.preview_task.failed.connect(lambda msg: self.status.setText(tr("Could not prepare the sound: ")
                                                                         + msg.splitlines()[0]))
        self.preview_task.finished.connect(finished)
        self.preview_task.start()

    def _set_hear_camera(self, on: bool) -> None:
        self._hear_camera = on
        self._update_ab()
        clip = self._clip()
        if self.player is not None and clip is not None:
            buf = self._cam48[1] if on and self._cam48 and self._cam48[0] == clip.path else \
                (self._audio[1] if self._audio else None)
            if buf is not None:
                self.audio_out.swap(buf, SR)

    def _update_ab(self) -> None:
        self.ab_btn.setText(tr("Hearing: camera (A)") if self._hear_camera else tr("Hearing: new sound (A)"))
        self.ab_btn.setStyleSheet("QPushButton { color: #f0b040; }" if self._hear_camera else "")

    # ============================================================ view & playback
    def seek(self, f: int) -> None:
        self._stop_player()
        clip = self._clip()
        if clip is None:
            return
        self.frame = int(min(max(f, 0), clip.info.num_frames - 1))
        self.show_frame()

    def step(self, d: int) -> None:
        self.seek(self.frame + d)

    def show_frame(self, img: np.ndarray | None = None, follow: bool = False) -> None:
        clip = self._clip()
        if clip is None:
            return
        if img is None:
            img = self.grabber.get(self.frame)
        if img is not None:
            self.view.set_image(img)
        t = self.frame / clip.info.fps_float
        self.wave.set_position(t, follow=follow)
        self.pos_label.setText(f"{fmt_time(t)} / {fmt_time(clip.duration)}")

    def toggle_play(self) -> None:
        if self.player is not None or self._play_when_ready:
            self._play_when_ready = False
            self._stop_player()
            return
        clip = self._clip()
        if clip is None:
            return
        if self._audio is None or self._audio[0] != clip.path:
            if clip.path in self.syncs:
                self._play_when_ready = True  # starts when the sound is ready
                self.status.setText(tr("Preparing the sound…"))
                self._schedule_preview()
                return
        start = self.frame if self.frame < clip.info.num_frames - 1 else 0
        self.frame = start
        clock = None
        buf = None
        if self._hear_camera and self._cam48 and self._cam48[0] == clip.path:
            buf = self._cam48[1]
        elif self._audio is not None and self._audio[0] == clip.path:
            buf = self._audio[1]
        if buf is not None and self.audio_out.play(buf, SR, int(start / clip.info.fps_float * SR)):
            clock = self.audio_out.clock
        self.player = Player(clip.info, start, self, clock=clock)
        self.player.tick.connect(self._on_play_tick)
        self.player.finished.connect(self._on_play_finished)
        self.player.start()
        self.play_btn.setIcon(self._play_icons["pause"])
        if self.status.text() == tr("Preparing the sound…"):
            self.status.setText("")

    def _on_play_tick(self) -> None:
        if self.player is None:
            return
        item = self.player.latest()
        if item is not None:
            self.frame = item[0]
            self.show_frame(item[1], follow=True)

    def _on_play_finished(self) -> None:
        if self.player is not None and self.sender() is self.player:
            self.player = None
            self.audio_out.stop()
            self.play_btn.setIcon(self._play_icons["play"])

    def _stop_player(self) -> None:
        self.audio_out.stop()
        if self.player is not None:
            p, self.player = self.player, None
            p.stop()
            p.wait(2000)
            self.play_btn.setIcon(self._play_icons["play"])

    def _sync_scroll(self) -> None:
        dur = self.wave.duration
        w = self.wave.v1 - self.wave.v0
        self.scroll.blockSignals(True)
        if dur <= 0 or w >= dur - 1e-6:
            self.scroll.setRange(0, 0)
        else:
            self.scroll.setRange(0, int((dur - w) * 1000))
            self.scroll.setPageStep(int(w * 1000))
            self.scroll.setSingleStep(max(1, int(w * 100)))
            self.scroll.setValue(int(self.wave.v0 * 1000))
        self.scroll.blockSignals(False)

    def _scrolled(self, v: int) -> None:
        w = self.wave.v1 - self.wave.v0
        self.wave.set_view(v / 1000, v / 1000 + w)

    # ============================================================ export
    def _browse_folder(self) -> None:
        start = self.folder_edit.text() or QSettings().value("last_dir", "")
        d = QFileDialog.getExistingDirectory(self, tr("Folder for the new files"), start)
        if d:
            self.folder_edit.setText(d)

    def _out_path(self, clip: sync.Clip) -> Path:
        out = sync.output_path(clip.path)
        folder = self.folder_edit.text().strip()
        return Path(folder) / out.name if folder else out

    def start_export(self) -> None:
        if self.rec is None or not self.clips or self.task is not None or len(self.syncs) < len(self.clips):
            return
        folder = self.folder_edit.text().strip()
        if folder and not Path(folder).is_dir():
            QMessageBox.warning(self, tr("Export"), tr("The folder {folder} does not exist.", folder=folder))
            return
        unsure = [c.path.name for c in self.clips if self.syncs[c.path].status in ("none", "guessed")]
        if unsure and QMessageBox.question(
                self, tr("Export"), tr("These videos were not found by their sound, so their new sound may be "
                                       "out of place:\n{names}\n\nExport anyway?", names="\n".join(unsure))) \
                != QMessageBox.StandardButton.Yes:
            return
        jobs = [(c, self._out_path(c)) for c in self.clips]
        if any(out.resolve() == c.path.resolve() for c, out in jobs):
            QMessageBox.warning(self, tr("Export"), tr("The output must be a different file from the original video."))
            return
        exist = [out.name for _, out in jobs if out.exists()]
        if exist and QMessageBox.question(self, tr("Overwrite"), tr("These files exist:\n{names}\n\nOverwrite them?",
                                                                    names="\n".join(exist))) \
                != QMessageBox.StandardButton.Yes:
            return
        self.save_all()
        self._stop_player()
        rec, drift, st = self.rec, self.drift, sync.Settings(**vars(self.settings))
        syncs = {c.path: sync.ClipSync(**vars(self.syncs[c.path])) for c, _ in jobs}
        n = len(jobs)

        def job(progress, cancel):
            done = []
            for k, (c, out) in enumerate(jobs):
                def prog(stage, d, t, k=k):
                    frac = min(max(d / t, 0.0), 1.0) if t > 0 else 0.0
                    progress("Exporting", int((k + 0.15 + 0.85 * frac) * 1000) if stage == "Exporting"
                             else k * 1000, n * 1000)
                sync.export(rec, c, syncs[c.path], drift, st, out, prog, cancel)
                done.append((c.path, out))
            return done

        self.task = Task(job, self)
        self.task.progress.connect(self._on_progress)
        self.task.done.connect(self._on_export_done)
        self.task.failed.connect(self._on_failed)
        self.task.cancelled.connect(lambda: self.status.setText(tr("Export cancelled.")))
        self.task.finished.connect(self._on_task_finished)
        self._stage_t0 = None
        self.progress.setRange(0, 0)
        self.progress.setFormat(tr("Exporting"))
        self.status.setText(tr("Exporting…"))
        self.task.start()
        self._set_enabled()

    def _on_export_done(self, done) -> None:
        for src, out in done:
            self._outputs[Path(src)] = Path(out)
        names = [Path(out).name for _, out in done]
        text = trn(len(names), "Saved {n} file:", "Saved {n} files:") + "\n" + "\n".join(names)
        notes = [c.path.name for c in self.clips if c.path in self.syncs and self._missing(c)]
        if notes:
            text += "\n" + tr("Partly with the camera's sound (no recording there): {names}", names=", ".join(notes))
        self.status.setText(text)
        self._set_enabled()

    def _on_progress(self, stage: str, done: int, total: int) -> None:
        now = time.monotonic()
        if self._stage_t0 is None:
            self._stage_t0 = now
        if total <= 0:
            return
        self.progress.setRange(0, total)
        self.progress.setValue(min(done, total))
        fmt = tr(stage) + "  %p%"
        elapsed = now - self._stage_t0
        if stage == "Exporting" and done > 0 and elapsed >= 3:
            left = int(elapsed * (total - done) / done)
            fmt += tr("  ·  about {left} left", left=tr("{s} s", s=max(left, 1)) if left < 60
                      else tr("{m} min {s} s", m=left // 60, s=f"{left % 60:02d}"))
        self.progress.setFormat(fmt)

    def _on_failed(self, msg: str) -> None:
        self.status.setText(tr("Failed: ") + msg.splitlines()[0])
        box = QMessageBox(QMessageBox.Icon.Critical, tr("Error"), msg.split("\n\n")[0], parent=self)
        box.setDetailedText(msg)
        box.exec()

    def _on_task_finished(self) -> None:
        self.task = None
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("")
        self._set_enabled()

    def cancel_task(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText(tr("Cancelling…"))

    def _selected_output(self) -> Path | None:
        clip = self._clip()
        out = self._outputs.get(clip.path) if clip else None
        return out if out is not None and out.exists() else None

    def _open_in_videocut(self) -> None:
        out = self._selected_output()
        if out is None:
            return
        from ..videocut import launch

        launch(out)

    def _show_output(self) -> None:
        out = self._selected_output()
        if out is None:
            return
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(out)])
        else:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out.parent)))

    # ============================================================ saving
    def save_all(self) -> None:
        if self.rec is None:
            self._dirty.clear()
            return
        failed = None
        for c in self.clips:
            if c.path in self._dirty and c.path in self.syncs:
                try:
                    sync.save_sync(c, self.rec, self.syncs[c.path], self.drift, self.drift_found, self.settings)
                except OSError as e:  # e.g. a read-only folder: just not remembered
                    failed = e
        self._dirty.clear()
        if failed is not None:
            self.status.setText(tr("Could not save the places found: {e}", e=failed))

    # ============================================================ window
    def closeEvent(self, e) -> None:
        if self.task is not None:
            if QMessageBox.question(self, "SoundSync", tr("A job is running. Cancel it and quit?")) \
                    != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.task.cancel()
            self.task.wait(10000)
        self.save_all()
        self._stop_player()
        if self.preview_task is not None:
            self.preview_task.cancel()
            self.preview_task.wait(10000)
        QSettings().setValue("geometry", self.saveGeometry())
        super().closeEvent(e)

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile()]
        if paths:
            self.add_files(paths)

    def _set_language(self, code: str) -> None:
        if code == i18n.language():
            return
        if self.task is not None:
            QMessageBox.information(self, tr("Language"),
                                    tr("Finish or cancel the current job before changing the language."))
            self.lang_actions[i18n.language()].setChecked(True)
            return
        self.save_all()
        i18n.set_language(code)
        QSettings().setValue("language", code)
        files = [str(f.path) for f in self.audio_files]
        videos = [str(c.path) for c in self.clips]
        folder = self.folder_edit.text()
        win = SyncWindow()
        win.restoreGeometry(self.saveGeometry())
        _WINDOWS[:] = [win]
        win.show()
        self.close()
        self.deleteLater()
        win.folder_edit.setText(folder)
        if files or videos:
            win.add_files(files + videos)


def run(paths: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setOrganizationName("FaceBlur")
    app.setApplicationName("SoundSync")
    dark_theme(app)
    default = QSettings("FaceBlur", "FaceBlur").value("language", i18n.system_language())
    i18n.set_language(str(QSettings().value("language", default)))
    win = SyncWindow()
    _WINDOWS[:] = [win]
    win.show()
    if paths:
        QTimer.singleShot(0, lambda: win.add_files(paths))
    return app.exec()
