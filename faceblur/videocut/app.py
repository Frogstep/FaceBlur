"""VideoCut main window.

Workflow: open a video -> mark the parts to keep (split at the playhead and
remove parts, or cut the start and end: the same tools and keys as FaceBlur's
cut & crop) -> Export: the kept parts joined into one file, copied without
re-encoding. The cut list is saved next to the video (<video>.videocut.json).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSplitter, QToolButton, QVBoxLayout, QWidget)

from .. import __version__, cutter
from ..edit import CutList
from ..gui import i18n
from ..gui.common import PRIMARY_STYLE, dark_theme, fmt_time, transport_icon, video_filter
from ..gui.i18n import LANGUAGES, tr, trn
from ..gui.widgets import Timeline, VideoView
from ..gui.workers import Player, Task
from ..video_io import FrameGrabber, VideoInfo, probe

HINT = ("Split at the playhead (S) and remove the parts you don't need (Delete), or cut the start and end "
        "(I / O). Export joins the kept parts without re-encoding.")
HELP = (
    "1. File > Open a video (or drop it on the window).\n\n"
    "2. Mark what to keep: split the timeline at the playhead (S) and remove the parts you don't need "
    "(Delete; again brings a part back), or cut everything before or after the playhead (I / O). "
    "Ctrl+Z / Ctrl+Y undo and redo. Play skips the removed parts.\n\n"
    "3. Export. The kept parts are joined into one file, copied as they are: no re-encoding, so the "
    "quality, size and shape stay the same and it only takes as long as copying the file.\n\n"
    "Without re-encoding a part can only start on a keyframe (the small ticks under the timeline), so "
    "each part starts at the keyframe at or before where you marked it; the frames this adds are shaded "
    "yellow. At the end of a part the last frame or two may be out of order.\n\n"
    "Keys: Space play/pause, ←/→ frame, Shift+←/→ one second, Home/End.\n"
    "The cuts are saved next to the video as .videocut.json, so the video opens with them next time.")

_WINDOWS: list = []  # keeps the current window alive across language switches


class CutWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VideoCut")
        self._fit_to_screen()
        self.setAcceptDrops(True)

        self.info: VideoInfo | None = None
        self.grabber: FrameGrabber | None = None
        self.cuts: CutList | None = None
        self.kf: cutter.Keyframes | None = None
        self._kf_set: set[int] = set()  # keyframes as frame numbers
        self.frame = 0
        self._undo: list = []
        self._redo: list = []
        self.task: Task | None = None  # the export
        self.kf_task: Task | None = None  # reading the keyframes
        self.player: Player | None = None
        self._play_info: VideoInfo | None = None
        self._stage_t0: float | None = None
        self.dirty = False

        self._build_ui()
        self._build_menu()
        self._save_timer = QTimer(self, singleShot=True, interval=1000)
        self._save_timer.timeout.connect(self.save_cuts)
        self._set_enabled()

    # ================================================================ UI
    def _build_ui(self) -> None:
        split = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(split)

        # ---- left: video, timeline, transport, cut tools
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 6, 6)
        self.view = VideoView()
        self.view.drawing_enabled = False
        lv.addWidget(self.view, 1)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek)
        lv.addWidget(self.timeline)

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
        self.pos_label = QLabel("–")
        self.pos_label.setMinimumWidth(190)
        bar.addWidget(self.pos_label)
        bar.addStretch(1)
        lv.addLayout(bar)

        self.edit_bar = QWidget()
        eb = QHBoxLayout(self.edit_bar)
        eb.setContentsMargins(0, 0, 0, 0)

        def ebtn(text, tip, fn):
            b = QPushButton(tr(text))
            b.setToolTip(tr(tip))
            b.clicked.connect(fn)
            eb.addWidget(b)
            return b
        ebtn("⇤ Start here", "Cut everything before the playhead (I)", self._cut_in)
        ebtn("End here ⇥", "Cut everything after the playhead (O)", self._cut_out)
        ebtn("Split", "Split the part under the playhead (S)", self._cut_split)
        self.cut_toggle_btn = ebtn("Remove part", "Remove the part under the playhead, or bring it back (Delete)",
                                   self._cut_toggle)
        eb.addSpacing(18)
        ebtn("Keyframe ⇤", "Go to the keyframe before the playhead (Ctrl+Left): a part that starts there "
                           "is cut exactly", lambda: self._to_keyframe(-1))
        ebtn("Keyframe ⇥", "Go to the next keyframe (Ctrl+Right)", lambda: self._to_keyframe(1))
        eb.addStretch(1)
        self.undo_btn = ebtn("Undo", "Undo (Ctrl+Z)", self._undo_edit)
        self.redo_btn = ebtn("Redo", "Redo (Ctrl+Y)", self._redo_edit)
        lv.addWidget(self.edit_bar)

        self.hint = QLabel(tr(HINT))
        self.hint.setStyleSheet("color: #999;")
        self.hint.setWordWrap(True)
        lv.addWidget(self.hint)
        split.addWidget(left)

        # ---- right: side panel
        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(6, 6, 6, 6)
        open_btn = QPushButton(tr("Open video…"))
        open_btn.setMinimumHeight(36)
        open_btn.clicked.connect(self.open_dialog)
        sv.addWidget(open_btn)

        g = QGroupBox(tr("Video"))
        gv = QVBoxLayout(g)
        self.video_label = QLabel("–")
        self.video_label.setWordWrap(True)
        self.video_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        gv.addWidget(self.video_label)
        sv.addWidget(g)

        g = QGroupBox(tr("Cut"))
        gv = QVBoxLayout(g)
        self.summary = QLabel("–")
        self.summary.setWordWrap(True)
        gv.addWidget(self.summary)
        self.reset_btn = QPushButton(tr("Keep the whole video"))
        self.reset_btn.setToolTip(tr("Remove all splits and cuts"))
        self.reset_btn.clicked.connect(self._reset_cuts)
        gv.addWidget(self.reset_btn)
        sv.addWidget(g)

        g = QGroupBox(tr("Export"))
        gv = QVBoxLayout(g)
        row = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText(tr("Output file"))
        browse = QPushButton(tr("…"))
        browse.setMaximumWidth(36)
        browse.setToolTip(tr("Choose the output file"))
        browse.clicked.connect(self._browse_output)
        row.addWidget(self.out_edit, 1)
        row.addWidget(browse)
        gv.addLayout(row)
        note = QLabel(tr("Same format, size and quality as the original: the video and sound are copied, "
                         "not re-encoded."))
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
        self.show_btn = QPushButton(tr("Show in folder"))
        self.show_btn.clicked.connect(self._show_output)
        self.show_btn.setVisible(False)
        gv.addWidget(self.show_btn)
        sv.addWidget(g)
        sv.addStretch(1)
        side.setMinimumWidth(340)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([1100, 380])

        # keyboard transport and cut keys work while the video side has focus
        self.view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.timeline.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for key, fn in (("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1)),
                        ("Shift+Left", lambda: self.step(-self._fps_int())),
                        ("Shift+Right", lambda: self.step(self._fps_int())),
                        ("Ctrl+Left", lambda: self._to_keyframe(-1)), ("Ctrl+Right", lambda: self._to_keyframe(1)),
                        ("Home", lambda: self.seek(0)), ("End", lambda: self.seek(10**9)),
                        ("Space", self.toggle_play),
                        ("I", self._cut_in), ("O", self._cut_out), ("S", self._cut_split),
                        ("Delete", self._cut_toggle), ("Ctrl+Z", self._undo_edit), ("Ctrl+Y", self._redo_edit),
                        ("Ctrl+Shift+Z", self._redo_edit)):
            sc = QShortcut(QKeySequence(key), left)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu(tr("&File"))
        a = QAction(tr("&Open video…"), self)
        a.setShortcut(QKeySequence.StandardKey.Open)
        a.triggered.connect(self.open_dialog)
        m.addAction(a)
        self.export_action = QAction(tr("&Export"), self)
        self.export_action.setShortcut(QKeySequence("Ctrl+E"))
        self.export_action.triggered.connect(self.start_export)
        m.addAction(self.export_action)
        self.sound_action = QAction(tr("Replace the sound (SoundSync)…"), self)
        self.sound_action.triggered.connect(self._open_in_soundsync)
        m.addAction(self.sound_action)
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
        a = QAction(f"VideoCut {__version__}", self)
        a.setEnabled(False)
        h.addAction(a)

    def _set_enabled(self) -> None:
        busy = self.task is not None
        ready = self.info is not None
        self.export_btn.setEnabled(ready and not busy)
        self.export_action.setEnabled(ready and not busy)
        self.cancel_btn.setEnabled(busy)
        self.edit_bar.setEnabled(ready and not busy)
        self.undo_btn.setEnabled(bool(self._undo) and not busy)
        self.redo_btn.setEnabled(bool(self._redo) and not busy)
        self.reset_btn.setEnabled(ready and not busy and self.cuts is not None and len(self.cuts.parts) > 1)
        self.out_edit.setEnabled(ready and not busy)
        self.sound_action.setEnabled(ready)

    def _open_in_soundsync(self) -> None:
        """The cut video when it has been exported, else the open one."""
        if self.info is None:
            return
        from ..soundsync import launch

        out = getattr(self, "_last_output", None)  # (of this video: it is the output file shown)
        cut = out is not None and out.exists() and out == Path(self.out_edit.text().strip())
        launch(out if cut else self.info.path)

    def _fit_to_screen(self) -> None:
        saved = QSettings().value("geometry")
        if saved is not None and self.restoreGeometry(saved):
            return
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1400, 850)
            return
        area = screen.availableGeometry()
        w, h = min(1500, int(area.width() * 0.9)), min(950, int(area.height() * 0.9))
        self.resize(w, h)
        self.move(area.x() + (area.width() - w) // 2, area.y() + (area.height() - h) // 2)

    def _fps_int(self) -> int:
        return int(round(self.info.fps_float)) if self.info else 30

    # ============================================================ open
    def open_dialog(self) -> None:
        start = QSettings().value("last_dir", "")
        path, _ = QFileDialog.getOpenFileName(self, tr("Open video"), start, video_filter())
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> None:
        if self.task is not None:
            QMessageBox.information(self, tr("Export"), tr("Finish or cancel the export first."))
            return
        p = Path(path)
        try:
            info = probe(p)
            if info.num_frames <= 1:
                raise ValueError(tr("This file has no video frames."))
        except Exception as e:
            QMessageBox.critical(self, tr("Cannot open"), f"{path}\n\n{e}")
            return
        self.save_cuts()
        self._stop_player()
        QSettings().setValue("last_dir", str(p.parent))
        self.info, self.grabber = info, FrameGrabber(info)
        self.cuts = CutList(info.num_frames)
        saved = cutter.load_cuts(p, info.num_frames)
        if saved:
            self.cuts.restore(tuple(tuple(x) for x in saved))
        self._undo.clear()
        self._redo.clear()
        self.dirty = False
        self.kf = None
        self.frame = 0
        self.setWindowTitle(f"VideoCut – {p.name}")
        self.out_edit.setText(str(cutter.default_output(p)))
        self.show_btn.setVisible(False)
        self.status.setText(tr("The cuts saved for this video were restored.") if saved else "")
        self.timeline.set_length(info.num_frames, info.fps_float)
        self.timeline.set_parts(self.cuts.parts)
        self.timeline.set_keyframes([])
        audio = trn(len(info.audio), "{n} sound track", "{n} sound tracks") if info.audio else tr("no sound")
        self.video_label.setText(f"{p.name}\n{info.width} × {info.height}, {float(info.fps):.3g} fps, "
                                 f"{fmt_time(info.duration)}, {audio}")
        self._load_keyframes()
        self._update_summary()
        self._set_enabled()
        self.show_frame()
        self.view.setFocus()

    def _load_keyframes(self) -> None:
        path = self.info.path
        task = Task(lambda progress, cancel: cutter.keyframes(path), self)

        def done(kf):
            if self.info is not None and self.info.path == path:
                self.kf = kf
                self._update_summary()
        task.done.connect(done)
        task.failed.connect(lambda msg: self.status.setText(tr("Could not read the keyframes: ")
                                                            + msg.splitlines()[0]))
        task.finished.connect(lambda: setattr(self, "kf_task", None) if self.kf_task is task else None)
        self.kf_task = task
        task.start()

    # ============================================================ cut list
    def save_cuts(self) -> None:
        if self.info is None or not self.dirty:
            return
        try:
            cutter.save_cuts(self.info.path, self.info.num_frames, self.cuts.parts)
            self.dirty = False
        except OSError as e:  # e.g. a read-only folder: the cuts just aren't remembered
            self.status.setText(tr("Could not save the cuts: {e}", e=e))

    def _change(self, fn) -> None:
        """Run fn(), which changes the cuts and returns True when it did, with undo."""
        if self.cuts is None or self.task is not None:
            return
        before = self.cuts.state()
        if not fn():
            return
        self._undo.append(before)
        del self._undo[:-200]
        self._redo.clear()
        self._changed()

    def _changed(self) -> None:
        self.dirty = True
        self._save_timer.start()
        self._play_info = None
        self.timeline.set_parts(self.cuts.parts)
        self._update_summary()
        self._set_enabled()
        self.show_frame()

    def _cut_in(self) -> None:
        self._change(lambda: self.cuts.set_in(self.frame))

    def _cut_out(self) -> None:
        self._change(lambda: self.cuts.set_out(self.frame))

    def _cut_split(self) -> None:
        self._change(lambda: self.cuts.split(self.frame))

    def _cut_toggle(self) -> None:
        if self.cuts is None:
            return
        a, b, removed = self.cuts.parts[self.cuts.index_at(self.frame)]
        if not removed and self.cuts.kept_frames() <= b - a:
            self.statusBar().showMessage(tr("At least one part of the video must stay."), 4000)
            return
        self._change(lambda: self.cuts.toggle_at(self.frame))

    def _reset_cuts(self) -> None:
        self._change(lambda: (self.cuts.restore(((0, self.cuts.n, False),)), True)[1])

    def _undo_edit(self) -> None:
        if self.cuts is None or not self._undo or self.task is not None:
            return
        self._redo.append(self.cuts.state())
        self.cuts.restore(self._undo.pop())
        self._changed()

    def _redo_edit(self) -> None:
        if self.cuts is None or not self._redo or self.task is not None:
            return
        self._undo.append(self.cuts.state())
        self.cuts.restore(self._redo.pop())
        self._changed()

    def _to_keyframe(self, d: int) -> None:
        if self.info is None or self.kf is None:
            return
        frames = self.timeline.keyframes
        if d < 0:
            before = [f for f in frames if f < self.frame]
            target = before[-1] if before else 0
        else:
            after = [f for f in frames if f > self.frame]
            target = after[0] if after else self.frame
        self.seek(target)

    def _update_summary(self) -> None:
        if self.info is None:
            self.summary.setText("–")
            return
        info, keep = self.info, self.cuts.keep()
        fps = info.fps_float
        total = fmt_time(info.num_frames / fps)
        if keep:
            text = tr("Keeps {kept} of {total} ({parts}).", kept=fmt_time(self.cuts.kept_frames() / fps),
                      total=total, parts=trn(len(keep), "{n} part", "{n} parts"))
        else:
            text = tr("The whole video ({total}). Split it and remove the parts you don't need.", total=total)
        if self.kf is None:
            text += "\n" + tr("Reading the keyframes…")
            self._kf_set = set()
            self.timeline.set_keyframes([])
        else:
            snaps = cutter.snapped_starts(keep, info.num_frames, fps, self.kf)
            frames = self.kf.frames(fps)
            self._kf_set = set(frames)
            self.timeline.set_keyframes(frames, snaps)
            if snaps:
                extra = sum(a - f for f, a in snaps)
                text += "\n" + tr("{n} of the parts start between keyframes, so the copy starts a little "
                                  "earlier: {s} s more in all (shaded yellow).", n=len(snaps), s=f"{extra / fps:.1f}")
            gaps = cutter.merged_gaps(keep, info.num_frames, fps, self.kf)
            if gaps:
                text += "\n" + trn(gaps, "{n} removed part is too short to remove without re-encoding: it stays in.",
                                   "{n} removed parts are too short to remove without re-encoding: they stay in.")
        self.summary.setText(text)

    # ============================================================ view
    def seek(self, f: int) -> None:
        self._stop_player()
        if self.info is None:
            return
        self.frame = int(min(max(f, 0), self.info.num_frames - 1))
        self.show_frame()

    def step(self, d: int) -> None:
        self.seek(self.frame + d)

    def show_frame(self, img: np.ndarray | None = None) -> None:
        if self.info is None:
            return
        f = self.frame
        if img is None:
            img = self.grabber.get(f)
        if img is not None:
            self.view.set_image(img)
        self.timeline.set_position(f)
        n, fps = self.info.num_frames, self.info.fps_float
        cut = self.cuts.removed_at(f)
        key = " · " + tr("keyframe") if f in self._kf_set else ""
        self.pos_label.setText(f"{fmt_time(f / fps)} / {fmt_time(n / fps)}"
                               + tr("   frame {f} / {last}", f=f, last=n - 1) + (tr("  · cut") if cut else "") + key)
        self.cut_toggle_btn.setText(tr("Bring part back") if cut else tr("Remove part"))

    # ============================================================ playback
    def toggle_play(self) -> None:
        if self.player is not None:
            self._stop_player()
            return
        if self.info is None:
            return
        keep = self.cuts.keep()  # play the kept parts, skipping what is cut
        info = self._play_info = self.info.with_edit(keep) if keep else self.info
        start = info.from_source(self.frame, after=True)
        if start is None or start >= info.num_frames - 1:
            start = 0
        self.player = Player(info, start, self)
        self.player.tick.connect(self._on_play_tick)
        self.player.finished.connect(self._on_play_finished)
        self.player.start()
        self.play_btn.setIcon(self._play_icons["pause"])

    def _on_play_tick(self) -> None:
        if self.player is None:
            return
        item = self.player.latest()
        if item is not None and self._play_info is not None:
            k, img = item
            self.frame = self._play_info.to_source(k)
            self.show_frame(img)

    def _on_play_finished(self) -> None:
        if self.player is not None and self.sender() is self.player:
            self.player = None
            self.play_btn.setIcon(self._play_icons["play"])

    def _stop_player(self) -> None:
        if self.player is not None:
            p, self.player = self.player, None
            p.stop()
            p.wait(2000)
            self.play_btn.setIcon(self._play_icons["play"])

    # ============================================================ export
    def _browse_output(self) -> None:
        if self.info is None:
            return
        cur = self.out_edit.text() or str(cutter.default_output(self.info.path))
        ext = self.info.path.suffix or ".mp4"
        path, _ = QFileDialog.getSaveFileName(self, tr("Output file"), cur,
                                              f"{tr('Same format as the original')} (*{ext})")
        if path:
            if not Path(path).suffix:
                path += ext
            self.out_edit.setText(path)

    def start_export(self) -> None:
        if self.info is None or self.task is not None:
            return
        text = self.out_edit.text().strip()
        if not text:
            QMessageBox.information(self, tr("Export"), tr("Choose an output file first."))
            return
        out = Path(text)
        if not out.suffix:
            out = out.with_suffix(self.info.path.suffix or ".mp4")
        if out.resolve() == self.info.path.resolve():
            QMessageBox.warning(self, tr("Export"), tr("The output must be a different file from the original video."))
            return
        if out.suffix.lower() != self.info.path.suffix.lower():
            QMessageBox.warning(self, tr("Export"), tr("The output must have the same format as the original ({ext}): "
                                                       "the video is copied, not converted.",
                                                       ext=self.info.path.suffix))
            return
        if not out.parent.is_dir():
            QMessageBox.warning(self, tr("Export"), tr("The folder {folder} does not exist.", folder=out.parent))
            return
        if out.exists() and QMessageBox.question(self, tr("Overwrite"), tr("{name} exists. Overwrite it?",
                                                                            name=out.name)) \
                != QMessageBox.StandardButton.Yes:
            return
        self.save_cuts()
        self._stop_player()
        info, keep, kf = self.info, self.cuts.keep(), self.kf
        self.task = Task(lambda progress, cancel: cutter.export(info, keep, out, kf, progress, cancel), self)
        self.task.progress.connect(self._on_progress)
        self.task.done.connect(self._on_export_done)
        self.task.failed.connect(self._on_failed)
        self.task.cancelled.connect(lambda: self.status.setText(tr("Export cancelled.")))
        self.task.finished.connect(self._on_task_finished)
        self._stage_t0 = None
        self.progress.setRange(0, 0)
        self.progress.setFormat(tr("Exporting"))
        self.status.setText(tr("Exporting…"))
        self.show_btn.setVisible(False)
        self.task.start()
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
        if done > 0 and elapsed >= 3:
            left = int(elapsed * (total - done) / done)
            fmt += tr("  ·  about {left} left", left=tr("{s} s", s=max(left, 1)) if left < 60
                      else tr("{m} min {s} s", m=left // 60, s=f"{left % 60:02d}"))
        self.progress.setFormat(fmt)

    def _on_export_done(self, out) -> None:
        self._last_output = Path(out)
        size = self._last_output.stat().st_size / 1e6
        self.status.setText(tr("Saved {name} ({size} MB).", name=self._last_output.name, size=f"{size:,.1f}" if size < 10 else f"{size:,.0f}"))
        self.show_btn.setVisible(True)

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

    def _show_output(self) -> None:
        out = getattr(self, "_last_output", None)
        if out is None or not out.exists():
            return
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(out)])
        else:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out.parent)))

    # ============================================================ window
    def closeEvent(self, e) -> None:
        if self.task is not None:
            if QMessageBox.question(self, tr("Export"), tr("An export is running. Cancel it and quit?")) \
                    != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.task.cancel()
            self.task.wait(10000)
        self.save_cuts()
        self._stop_player()
        if self.kf_task is not None:
            self.kf_task.wait(10000)
        QSettings().setValue("geometry", self.saveGeometry())
        super().closeEvent(e)

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        urls = e.mimeData().urls()
        if urls:
            self.open_path(urls[0].toLocalFile())

    def _set_language(self, code: str) -> None:
        if code == i18n.language():
            return
        if self.task is not None:
            QMessageBox.information(self, tr("Language"),
                                    tr("Finish or cancel the current job before changing the language."))
            self.lang_actions[i18n.language()].setChecked(True)
            return
        self.save_cuts()
        i18n.set_language(code)
        QSettings().setValue("language", code)
        path, frame = (self.info.path, self.frame) if self.info is not None else (None, 0)
        out = self.out_edit.text()
        win = CutWindow()
        win.restoreGeometry(self.saveGeometry())
        _WINDOWS[:] = [win]
        win.show()
        self.close()
        self.deleteLater()
        if path:
            win.open_path(str(path))
            win.out_edit.setText(out)
            win.seek(frame)


def run(path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setOrganizationName("FaceBlur")
    app.setApplicationName("VideoCut")
    dark_theme(app)
    # the same language as FaceBlur until it is changed here
    default = QSettings("FaceBlur", "FaceBlur").value("language", i18n.system_language())
    i18n.set_language(str(QSettings().value("language", default)))
    win = CutWindow()
    _WINDOWS[:] = [win]
    win.show()
    if path:
        QTimer.singleShot(0, lambda: win.open_path(path))
    return app.exec()
