"""VideoCut: lossless cutting, re-encoded turn & crop (faceblur/cutter.py) and its window.

  .venv/Scripts/python -m pytest tests/test_cutter.py -q
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from faceblur import cutter
from faceblur.cancel import Cancelled
from faceblur.video_io import FrameGrabber, FrameReader, _ffbin, probe

ROOT = Path(__file__).resolve().parent.parent


def _make_video(path: Path, seconds: int = 6, rotate: int | None = None) -> Path:
    """10 fps with a keyframe every second (frames 0, 10, 20, ...) and a sound track."""
    cmd = [_ffbin("ffmpeg"), "-v", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=10:duration={seconds}",
           "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
           "-c:v", "libx264", "-g", "10", "-keyint_min", "10", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    if rotate is not None:
        turned = path.with_name("turned_" + path.name)
        ff = [_ffbin("ffmpeg"), "-v", "error", "-y"]
        r = subprocess.run(ff + ["-display_rotation", str(rotate), "-i", str(path), "-c", "copy", str(turned)])
        if r.returncode:  # FFmpeg before 7 (e.g. Ubuntu 24.04's 6.1): the old rotate tag
            subprocess.run(ff + ["-i", str(path), "-c", "copy", "-metadata:s:v:0", f"rotate={(360 - rotate) % 360}",
                                 str(turned)], check=True)
        return turned
    return path


def _streams(path: Path) -> list[dict]:
    out = subprocess.run([_ffbin("ffprobe"), "-v", "error", "-count_frames", "-print_format", "json",
                          "-show_streams", str(path)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"]


def _audio_gaps(path: Path) -> list[tuple[float, float]]:
    out = subprocess.run([_ffbin("ffprobe"), "-v", "error", "-select_streams", "a", "-show_entries",
                          "packet=pts_time", "-of", "csv=p=0", str(path)], capture_output=True, text=True,
                         check=True).stdout
    t = [float(x) for x in out.split()]
    return [(a, b) for a, b in zip(t, t[1:]) if b - a > 0.05]  # an AAC packet is 23 ms


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    return _make_video(tmp_path_factory.mktemp("cut") / "clip.mp4")


# ------------------------------------------------------------------ snapping (no video needed)
KF = cutter.Keyframes((0.0, 1.0, 2.0, 3.0, 4.0, 5.0), 0.0)


def test_snap_moves_starts_back_to_keyframes():
    pieces = cutter.snap([[15, 25], [40, 50]], 60, 10.0, KF)
    assert [(p.start, p.end) for p in pieces] == [(1.0, 2.5), (4.0, 5.0)]
    assert [p.frames for p in pieces] == [(15, 25), (40, 50)]
    assert cutter.snapped_starts([[15, 25], [40, 50]], 60, 10.0, KF) == [(10, 15)]  # 40 is a keyframe
    assert cutter.snap([], 60, 10.0, KF)[0].start == 0.0  # nothing cut: the whole video


def test_a_removed_part_shorter_than_the_keyframe_distance_stays_in():
    keep = [[10, 24], [27, 40]]  # 24-27 removed, but 27 would start the copy at keyframe 20
    pieces = cutter.snap(keep, 60, 10.0, KF)
    assert [(p.start, p.end, p.frames) for p in pieces] == [(1.0, 4.0, (10, 40))]
    assert cutter.merged_gaps(keep, 60, 10.0, KF) == 1
    assert cutter.merged_gaps([[10, 20], [30, 40]], 60, 10.0, KF) == 0


def test_snap_with_a_file_start_time():
    kf = cutter.Keyframes((1.4, 2.4, 3.4), 1.4)  # e.g. a camera file whose clock starts at 1.4 s
    (p,) = cutter.snap([[15, 20]], 30, 10.0, kf)
    assert (p.start, p.end) == (2.4, pytest.approx(3.4))
    assert kf.frames(10.0) == [0, 10, 20]


# ------------------------------------------------------------------ real files
def test_keyframes(clip):
    kf = cutter.keyframes(clip)
    assert kf.frames(10.0) == [0, 10, 20, 30, 40, 50]


def test_export_copies_the_kept_parts(clip, tmp_path):
    info = probe(clip)
    out = cutter.export(info, [[15, 25], [40, 50]], tmp_path / "out.mp4")
    v, a = (next(s for s in _streams(out) if s["codec_type"] == t) for t in ("video", "audio"))
    assert (v["codec_name"], v["width"], v["height"]) == ("h264", 320, 240)  # copied, not re-encoded
    assert int(v["nb_read_frames"]) == 25  # 10-25 and 40-50: the first part starts at keyframe 10
    assert a["codec_name"] == "aac" and 2.5 <= float(a["duration"]) <= 3.3
    gaps = _audio_gaps(out)
    assert gaps == [], f"sound missing at the join: {gaps}"
    assert not list(tmp_path.glob(".videocut-*"))  # the part files are gone


def test_export_one_part_and_keeps_the_rotation(tmp_path):
    src = _make_video(tmp_path / "clip.mp4", seconds=4, rotate=90)
    info = probe(src)
    assert (info.width, info.height) == (240, 320)
    out = cutter.export(info, [[10, 30]], cutter.default_output(src))
    assert out.name == "turned_clip.cut.mp4"
    v = next(s for s in _streams(out) if s["codec_type"] == "video")
    assert int(v["nb_read_frames"]) == 20
    rotations = [sd.get("rotation") for sd in v.get("side_data_list", [])]
    assert rotations and abs(rotations[0]) == 90
    assert probe(out).width == 240


def test_export_refuses_to_overwrite_the_original(clip):
    with pytest.raises(ValueError):
        cutter.export(probe(clip), [[0, 10]], clip)


def test_export_cancel_leaves_nothing(clip, tmp_path):
    with pytest.raises(Cancelled):
        cutter.export(probe(clip), [[15, 25], [40, 50]], tmp_path / "out.mp4", cancel=lambda: True)
    assert list(tmp_path.iterdir()) == []


def test_saved_cuts(tmp_path):
    video = tmp_path / "v.mp4"
    parts = [[0, 10, True], [10, 40, False], [40, 60, True]]
    assert cutter.save_cuts(video, 60, parts) == tmp_path / "v.mp4.videocut.json"
    assert cutter.load_cuts(video, 60) == cutter.SavedCut(parts, None, 0)
    assert cutter.load_cuts(video, 61) is None  # made for another video of the same name
    assert cutter.save_cuts(video, 60, [[0, 60, False]]) is None  # nothing to remember
    assert not (tmp_path / "v.mp4.videocut.json").exists()
    (tmp_path / "v.mp4.videocut.json").write_text("{broken", encoding="utf-8")
    assert cutter.load_cuts(video, 60) is None


def test_saved_crop_and_turn(tmp_path):
    video = tmp_path / "v.mp4"
    whole = [[0, 60, False]]
    assert cutter.save_cuts(video, 60, whole, [10, 20, 100, 50], 90)  # no cut, but a crop and turn to keep
    assert cutter.load_cuts(video, 60) == cutter.SavedCut(whole, [10, 20, 100, 50], 90)
    # a file from before turn and crop (version 1)
    sidecar = tmp_path / "v.mp4.videocut.json"
    sidecar.write_text(json.dumps({"version": 1, "frames": 60, "parts": [[0, 10, True], [10, 60, False]]}),
                       encoding="utf-8")
    assert cutter.load_cuts(video, 60) == cutter.SavedCut([[0, 10, True], [10, 60, False]], None, 0)
    sidecar.write_text(json.dumps({"version": 2, "frames": 60, "parts": whole, "turn": 45}), encoding="utf-8")
    assert cutter.load_cuts(video, 60) is None


# ------------------------------------------------------------------ re-encoded export (turn & crop)
def _video_stream(path: Path) -> dict:
    return next(s for s in _streams(path) if s["codec_type"] == "video")


def test_encoded_export_matches_the_window_frame_for_frame(tmp_path):
    src = _make_video(tmp_path / "clip.mp4", seconds=6, rotate=90)  # shown 240 x 320
    info = probe(src)
    keep, crop = [[3, 17], [33, 48]], [20, 40, 160, 200]
    assert cutter.default_output(src, encoded=True).name == "turned_clip.cut.mp4"
    out = cutter.export_encoded(info, keep, tmp_path / "out.mp4", turn=90, crop=crop, fmt="h264",
                                quality="best", codec="libx264")
    v = _video_stream(out)
    assert (v["codec_name"], v["width"], v["height"]) == ("h264", 160, 200)
    assert cutter.encoded_size(info, 90, crop) == (160, 200)
    assert int(v["nb_read_frames"]) == 29  # frame-exact: no keyframe snapping when re-encoding
    assert not v.get("side_data_list")  # turned for real: no rotation tag left to apply
    a = next(s for s in _streams(out) if s["codec_type"] == "audio")
    assert abs(float(a["duration"]) - 2.9) < 0.05
    # each frame is the one the window shows (turned, cut and cropped), not a neighbour
    shown = FrameGrabber(info.turned(90).with_edit(keep, crop))
    frames = list(FrameReader(probe(out), hwaccel=False))
    assert len(frames) == 29
    for k in (0, 13, 14, 28):
        same = np.abs(frames[k].astype(int) - shown.get(k).astype(int)).mean()
        assert same < 1.0, (k, same)
        if k < 28:
            assert np.abs(frames[k].astype(int) - shown.get(k + 1).astype(int)).mean() > same
    assert not list(tmp_path.glob(".videocut-*"))


def test_encoded_export_turn_only(clip, tmp_path):
    out = cutter.export_encoded(probe(clip), [], tmp_path / "out.mkv", turn=270, fmt="h264", codec="libx264")
    v = _video_stream(out)
    assert (v["width"], v["height"], int(v["nb_read_frames"])) == (240, 320, 60)


def test_encoded_export_keeps_10_bit_and_colour(tmp_path):
    src = tmp_path / "hlg.mp4"
    subprocess.run([_ffbin("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=2",
                    "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
                    "-x265-params", "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
                    str(src)], check=True)
    out = cutter.export_encoded(probe(src), [[0, 10]], tmp_path / "out.mp4", crop=[0, 0, 160, 120],
                                fmt="h265", codec="libx265")
    v = _video_stream(out)
    assert (v["codec_name"], v["pix_fmt"], v["width"]) == ("hevc", "yuv420p10le", 160)
    assert (v.get("color_transfer"), v.get("color_primaries")) == ("arib-std-b67", "bt2020")


def test_encoded_export_cancel_leaves_nothing(clip, tmp_path):
    with pytest.raises(Cancelled):
        cutter.export_encoded(probe(clip), [[15, 25]], tmp_path / "out.mp4", turn=90, codec="libx264",
                              cancel=lambda: True)
    assert list(tmp_path.iterdir()) == []


def test_videocut_does_not_load_the_face_pipeline():
    code = ("import sys, faceblur.videocut.app, faceblur.cutter; "
            "print(sorted(m for m in ('torch', 'cv2', 'onnxruntime', 'faceblur.pipeline') if m in sys.modules))")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ------------------------------------------------------------------ the window
@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    QCoreApplication.setOrganizationName("FaceBlurTest")
    return QApplication.instance() or QApplication([])


def _wait(qapp, cond, timeout=30.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        qapp.processEvents()
        time.sleep(0.01)


def test_window_cut_export_and_reopen(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from faceblur.videocut.app import CutWindow

    src = _make_video(tmp_path / "clip.mp4")
    w = CutWindow()
    w.open_path(str(src))
    _wait(qapp, lambda: w.kf is not None)
    assert w.timeline.keyframes == [0, 10, 20, 30, 40, 50]
    w.seek(15)
    w._cut_in()
    w.seek(25)
    w._cut_split()
    w.seek(40)
    w._cut_split()
    w.seek(30)
    w._cut_toggle()  # 25-40 removed
    w.seek(50)
    w._cut_out()
    assert w.cuts.keep() == [[15, 25], [40, 51]]
    assert w.timeline.snaps == [(10, 15)]
    w._undo_edit()
    w._redo_edit()
    assert w.cuts.keep() == [[15, 25], [40, 51]]
    assert w.out_edit.text() == str(tmp_path / "clip.cut.mp4")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    w.start_export()
    _wait(qapp, lambda: w.task is None)
    assert (tmp_path / "clip.cut.mp4").is_file() and w.show_btn.isVisibleTo(w)
    assert (tmp_path / "clip.mp4.videocut.json").is_file()  # saved before exporting
    w.close()

    w2 = CutWindow()  # the same video opens with its cuts
    w2.open_path(str(src))
    assert w2.cuts.keep() == [[15, 25], [40, 51]]
    _wait(qapp, lambda: w2.kf is not None)
    w2.close()


def test_window_turn_and_crop_re_encode(qapp, tmp_path, monkeypatch):
    from faceblur import device
    from faceblur.videocut.app import CutWindow

    monkeypatch.setattr(device, "encoder", lambda fmt="h265": {"h265": "libx265", "h264": "libx264"}[fmt])
    src = _make_video(tmp_path / "clip.mov")  # 320 x 240
    w = CutWindow()
    w.open_path(str(src))
    assert not w._encoding() and not w.encode_row.isVisibleTo(w)
    w._turn(90)  # now 240 x 320
    assert w._encoding() and w.encode_row.isVisibleTo(w) and w.timeline.keyframes == []
    assert w.grabber.info.width == 240
    w._on_crop_changed((10, 20, 101, 150))
    assert w.crop == [10, 20, 100, 150]  # rounded to even numbers
    w._turn(270)  # back: the crop turns with the picture
    assert w.turn == 0 and w.crop == [20, 130, 150, 100]
    w._undo_edit()
    assert w.turn == 90 and w.crop == [10, 20, 100, 150]
    w.aspect_combo.setCurrentIndex(w.aspect_combo.findText("1:1"))
    assert w.crop[2] == w.crop[3] == 100
    w.seek(30)
    w._cut_in()
    assert w.out_edit.text() == str(tmp_path / "clip.cut.mov")
    w.codec_combo.setCurrentIndex(w.codec_combo.findData("h264"))
    w.start_export()
    _wait(qapp, lambda: w.task is None)
    out = tmp_path / "clip.cut.mov"
    v = _video_stream(out)
    assert (v["codec_name"], v["width"], v["height"], int(v["nb_read_frames"])) == ("h264", 100, 100, 30)
    w._crop_reset()
    w._turn(270)
    assert not w._encoding() and w.timeline.keyframes  # a copy again: the keyframes are back
    w._undo_edit()
    w._undo_edit()
    assert (w.turn, w.crop) == (90, [10, 44, 100, 100])
    w.close()

    w2 = CutWindow()  # the crop and turn come back with the cuts
    w2.open_path(str(src))
    assert (w2.turn, w2.crop, w2.cuts.keep()) == (90, [10, 44, 100, 100], [[30, 60]])
    assert w2.view.crop_rect() == (10, 44, 100, 100)
    _wait(qapp, lambda: w2.kf is not None)
    w2.close()


def test_faceblur_menu_opens_videocut(qapp, tmp_path, monkeypatch):
    from faceblur import pipeline, videocut
    from faceblur.gui import app as gui

    src = _make_video(tmp_path / "clip.mp4", seconds=2)
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    w = gui.MainWindow()
    monkeypatch.setattr(w, "_run_task", lambda *a: None)
    w.open_path(str(src))
    launched = []
    monkeypatch.setattr(videocut, "launch", launched.append)
    assert w.cut_src_action.isEnabled() and not w.cut_out_action.isEnabled()  # nothing rendered yet
    w.cut_src_action.trigger()
    assert launched == [w.project.video]
    w.dirty = False
    w.close()
