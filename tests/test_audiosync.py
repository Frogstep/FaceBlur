"""SoundSync: matching, rendering and export (faceblur/audiosync.py).

Uses made-up sound: a "recording" of noise bursts, and short videos whose
sound is a part of it, made worse (filtered, noisy, quieter) and running at a
slightly different clock rate.

  .venv/Scripts/python -m pytest tests/test_audiosync.py -q
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

from faceblur import audiosync as a
from faceblur.video_io import _ffbin

ROOT = Path(__file__).resolve().parent.parent

SR = 48000
REC_SECONDS = 90.0


def _bursts(seconds: float, seed: int = 1) -> np.ndarray:
    """Speech-like sound: noise bursts of random length, pitch and loudness."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    out = np.zeros(n, np.float32)
    t = 0.0
    while t < seconds:
        length = rng.uniform(0.05, 0.6)
        i, j = int(t * SR), min(n, int((t + length) * SR))
        lo = rng.uniform(150, 1500)
        sos = signal.butter(2, (lo, lo * rng.uniform(1.5, 4)), btype="band", fs=SR, output="sos")
        burst = signal.sosfilt(sos, rng.standard_normal(j - i)) * rng.uniform(0.05, 0.4)
        out[i:j] += (burst * np.hanning(j - i)).astype(np.float32)
        t += length + rng.uniform(0.02, 0.5)
    return out


def _camera(rec: np.ndarray, start: float, seconds: float, drift: float, seed: int = 2,
            rumble: float = 0.0) -> np.ndarray:
    """What a bad camera microphone hears: the recording from `start` at a clock
    off by `drift`, low-passed, quieter and noisy (plus a steady low rumble)."""
    n = int(seconds * SR)
    pos = (start + (1 + drift) * np.arange(n) / SR) * SR
    x = np.interp(pos, np.arange(len(rec)), rec, left=0.0, right=0.0)
    sos = signal.butter(4, 2500, btype="low", fs=SR, output="sos")
    rng = np.random.default_rng(seed)
    x = signal.sosfilt(sos, x) * 0.3 + rng.standard_normal(n) * 0.01
    if rumble:
        low = signal.butter(4, 200, btype="low", fs=SR, output="sos")
        x += signal.sosfilt(low, rng.standard_normal(n)) * rumble
    return x.astype(np.float32)


def _video(path: Path, sound: np.ndarray, seconds: float, shortest: bool = True) -> Path:
    wav = path.with_suffix(".cam.wav")
    wavfile.write(wav, SR, sound)
    subprocess.run([_ffbin("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc=size=160x120:rate=10:duration={seconds}", "-i", str(wav),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
                    *(["-shortest"] if shortest else []), str(path)], check=True)
    wav.unlink()
    return path


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("sync")
    rec = _bursts(REC_SECONDS)
    wavfile.write(d / "2026_12_12_08_58_22.wav", SR, rec)
    drift = 150e-6
    v1 = _video(d / "take1.mp4", _camera(rec, 12.5, 40, drift), 40)
    v2 = _video(d / "take2.mp4", _camera(rec, 70.0, 30, drift, seed=3), 30)  # runs past the recording's end
    return d, rec, drift, v1, v2


def _session(setup):
    d, _, _, v1, v2 = setup
    rec = a.Recording([a.probe_audio(d / "2026_12_12_08_58_22.wav")])
    return rec, [a.probe_clip(v1), a.probe_clip(v2)]


def test_match_finds_place_and_drift(setup):
    rec, clips = _session(setup)
    res = a.match(rec, clips)
    s1, s2 = res.syncs
    assert s1.status == "ok", s1
    assert abs(s1.offset - 12.5) < 0.002
    assert res.drift_found
    assert abs(res.drift - setup[2]) < 40e-6
    assert s2.status in ("ok", "weak"), s2
    assert abs(s2.offset - 70.0) < 0.003


def test_missing_parts_and_camera_fill(setup):
    rec, clips = _session(setup)
    res = a.match(rec, clips)
    gaps = a.missing_parts(res.syncs[1], res.drift, clips[1], rec.duration)
    assert len(gaps) == 1 and abs(gaps[0][0] - 20.0) < 0.05 and gaps[0][1] == pytest.approx(clips[1].duration)
    assert a.missing_parts(res.syncs[0], res.drift, clips[0], rec.duration) == []
    x = a.render(rec, clips[1], res.syncs[1], res.drift, a.Settings(), sr=8000)
    tail = x[int(22 * 8000):int(29 * 8000)]  # past the recording's end: the camera's sound, not silence
    assert np.sqrt(np.mean(tail ** 2)) > 0.01


def test_rendered_sound_is_the_recording(setup):
    rec, clips = _session(setup)
    res = a.match(rec, clips)
    x = a.render(rec, clips[0], res.syncs[0], res.drift, a.Settings(), sr=SR)
    expect = setup[1]
    for t in (2.0, 20.0, 37.0):  # the recording at 12.5 + (1 + drift) * t
        i = int(t * SR)
        seg = x[i:i + SR]
        j = int(round((12.5 + (1 + setup[2]) * t) * SR))
        ref = expect[j - 480:j + SR + 480]
        lag, _ = a._gcc_phat(seg, ref, SR)
        # within 1 ms (the camera's low-pass filter itself delays its sound a little)
        assert abs(lag - 480) < 0.001 * SR


def test_without_drift_fix_one_offset(setup):
    rec, clips = _session(setup)
    res = a.match(rec, clips)
    a0, b0 = a.mapping(res.syncs[0], res.drift, clips[0].duration, drift_fix=False)
    assert b0 == 1.0
    mid = clips[0].duration / 2
    assert abs(a0 + mid - (12.5 + (1 + setup[2]) * mid)) < 0.002


def test_unmatchable_clip_follows_previous(setup, tmp_path):
    rec, clips = _session(setup)
    quiet = _video(tmp_path / "quiet.mp4", np.zeros(int(10 * SR), np.float32), 10)
    res = a.match(rec, [clips[0], a.probe_clip(quiet)])
    s = res.syncs[1]
    assert s.status == "guessed"
    assert abs(s.offset - (res.syncs[0].offset + (1 + res.drift) * clips[0].duration)) < 1e-6


def test_limiter_never_over_ceiling():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR * 3) * 0.2).astype(np.float32)
    x[SR:SR + 200] *= 12  # a loud clap
    y = a.limit(x * 4, SR)
    ceil = 10 ** (a.LIMIT_DB / 20)
    assert np.abs(y).max() <= ceil + 1e-6
    quiet = x * 0.1
    assert np.array_equal(a.limit(quiet, SR), quiet)  # nothing over: untouched


def test_auto_gain():
    x = np.full(SR * 2, 0.01, np.float32)  # -40 dBFS
    assert a.loudness_db(x, SR) == pytest.approx(-40, abs=0.1)
    assert a.auto_gain(-40) == pytest.approx(a.TARGET_DB + 40)
    assert a.auto_gain(None) == 0.0
    assert a.auto_gain(-100) == a.GAIN_RANGE[1]


def test_coverage_weight_fades_inside_recorded_part():
    valid = np.r_[np.ones(1000, bool), np.zeros(1000, bool)]
    w = a.coverage_weight(valid, 8000)
    assert w[0] == 1.0 and w[999] < 0.01 and (w[1000:] == 0).all()
    assert np.all(np.diff(w[:1000]) <= 1e-6)


def test_file_time_and_order(tmp_path):
    assert a.file_time(Path("2026_12_12_08_58_22.wav")) == datetime(2026, 12, 12, 8, 58, 22)
    assert a.file_time(Path("REC20261212-085822.wav")) == datetime(2026, 12, 12, 8, 58, 22)
    assert a.file_time(Path("MOV00009.mp4")) is None
    assert a.file_time(Path("x.mp4"), {"creation_time": "2026-12-12T08:58:22.000000Z"}) == \
        datetime(2026, 12, 12, 8, 58, 22)


def test_output_path():
    assert a.output_path("C:/v/clip.MP4") == Path("C:/v/clip.sound.mp4")
    assert a.output_path("C:/v/clip.avi") == Path("C:/v/clip.sound.mkv")


def _streams(path: Path) -> list[dict]:
    out = subprocess.run([_ffbin("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"]


@pytest.mark.parametrize("keep", [False, True])
def test_export(setup, tmp_path, keep):
    rec, clips = _session(setup)
    res = a.match(rec, clips)
    out = tmp_path / f"take1_{keep}.sound.mp4"
    seen = []
    a.export(rec, clips[0], res.syncs[0], res.drift, a.Settings(keep_camera=keep), out,
             progress=lambda s, d, t: seen.append(s))
    st = _streams(out)
    assert [s["codec_type"] for s in st] == ["video", "audio"] + (["audio"] if keep else [])
    v, new = st[0], st[1]
    src_v = _streams(clips[0].path)[0]
    assert v["codec_name"] == "h264" and v["nb_frames"] == src_v["nb_frames"]  # copied, not re-encoded
    assert new["codec_name"] == "aac" and int(new["channels"]) == 1 and int(new["sample_rate"]) == 48000
    assert abs(float(new["duration"]) - clips[0].duration) < 0.05
    assert new["disposition"]["default"] == 1
    if keep:
        assert st[2]["disposition"]["default"] == 0
    assert "Exporting" in seen
    # the new track lines up with the camera's sound (no shift from the AAC encoder delay)
    got = a.decode(out, 8000, stream=1)
    cam = a.clip_sound(clips[0], 8000)
    i = 10 * 8000
    lag, _ = a._gcc_phat(cam[i:i + 16000], got[i - 400:i + 16000 + 400], 8000)
    assert abs(lag - 400) < 8  # 1 ms
    assert not list(tmp_path.glob(".soundsync-*"))


def test_sidecar_roundtrip(setup, tmp_path):
    rec, clips = _session(setup)
    clip = clips[0]
    sync = a.ClipSync(offset=12.5, shift=0.01, status="ok", score=3.0, windows=9, windows_total=10)
    st = a.Settings(gain_db=6.0, keep_camera=True)
    path = a.save_sync(clip, rec, sync, 1.5e-4, True, st)
    try:
        got = a.load_sync(clip, rec)
        assert got["sync"] == sync and got["settings"] == st and got["drift"] == 1.5e-4 and got["drift_found"]
        other = a.Recording([a.AudioFile(Path("other.wav"), 10.0, 1, "pcm", SR)])
        assert a.load_sync(clip, other) is None
    finally:
        path.unlink(missing_ok=True)


def test_recording_of_several_files(setup, tmp_path):
    rec_audio = setup[1]
    half = len(rec_audio) // 2
    wavfile.write(tmp_path / "part1.wav", SR, rec_audio[:half])
    wavfile.write(tmp_path / "part2.wav", SR, rec_audio[half:])
    files = a.Recording.order([a.probe_audio(tmp_path / "part2.wav"), a.probe_audio(tmp_path / "part1.wav")])
    rec = a.Recording(files)
    assert [f.path.name for f in rec.files] == ["part1.wav", "part2.wav"]
    assert rec.duration == pytest.approx(REC_SECONDS, abs=0.01)
    t0 = half / SR - 0.5  # across the join
    got = rec.read(t0, 1.0, SR)
    assert np.allclose(got, rec_audio[half - SR // 2:half + SR // 2], atol=1e-6)
    res = a.match(rec, [a.probe_clip(setup[3])])
    assert abs(res.syncs[0].offset - 12.5) < 0.002


def test_soundsync_does_not_load_the_face_pipeline():
    code = ("import sys, faceblur.soundsync.app, faceblur.audiosync; "
            "print(sorted(m for m in ('torch', 'cv2', 'onnxruntime', 'faceblur.pipeline') if m in sys.modules))")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_window_finds_and_exports(setup, tmp_path):
    """The window end to end, without a screen: add files, wait for the match,
    nudge, export."""
    import shutil

    from PySide6.QtWidgets import QApplication

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from faceblur.soundsync.app import SyncWindow

    d = setup[0]
    for name in ("2026_12_12_08_58_22.wav", "take1.mp4"):
        shutil.copy(d / name, tmp_path / name)
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("FaceBlurTest")
    app.setApplicationName("SoundSyncTest")
    w = SyncWindow()

    def wait(cond, seconds=60):
        t = time.monotonic()
        while not cond():
            app.processEvents()
            time.sleep(0.01)
            assert time.monotonic() - t < seconds
    try:
        w.add_files([str(tmp_path / "take1.mp4"), str(tmp_path / "2026_12_12_08_58_22.wav")])
        wait(lambda: w.task is None and len(w.syncs) == 1)
        s = next(iter(w.syncs.values()))
        assert s.status == "ok" and abs(s.offset - 12.5) < 0.002
        w.nudge(0.010)  # sound 10 ms later: an earlier part of the recording under each moment
        assert s.shift == pytest.approx(-0.010)
        w.keep_rb.setChecked(True)
        w.start_export()
        wait(lambda: w.task is None)
        out = tmp_path / "take1.sound.mp4"
        assert out.exists() and w._outputs
        assert [x["codec_type"] for x in _streams(out)] == ["video", "audio", "audio"]
        w.save_all()
        saved = json.loads((tmp_path / "take1.mp4.soundsync.json").read_text(encoding="utf-8"))
        assert saved["sync"]["shift"] == pytest.approx(-0.010) and saved["settings"]["keep_camera"]
    finally:
        w.close()
        w.deleteLater()


def test_camera_with_a_wrong_sample_rate(setup, tmp_path):
    """A cheap camera: its sound is written at a sample rate 0.25 % off, so it
    is 0.25 % shorter than the picture, and it has a loud low rumble of its own.
    The sound is stretched to the picture and found; a clip cut from such a
    file (sound as long as the picture, so running 0.25 % fast) is found too,
    with its own drift, also when matched together with the first."""
    rec_audio = setup[1]
    rec = a.Recording([a.probe_audio(setup[0] / "2026_12_12_08_58_22.wav")])
    slow = 1 / (1 - 0.0025) - 1  # 40 s of the scene in 39.9 s of samples
    v1 = a.probe_clip(_video(tmp_path / "cam.mp4", _camera(rec_audio, 15.0, 40 * (1 - 0.0025), slow, rumble=0.08),
                             40, shortest=False))
    assert a.stretched(v1.audio_duration, v1)
    v2 = a.probe_clip(_video(tmp_path / "cut.mp4", _camera(rec_audio, 60.0, 25, 0.003, seed=4, rumble=0.08), 25))
    assert not a.stretched(v2.audio_duration, v2)
    alone = [a.match(rec, [v]).syncs[0] for v in (v1, v2)]
    both = a.match(rec, [v1, v2]).syncs
    for s1, s2 in (alone, both):
        assert s1.status == "ok" and abs(s1.offset - 15.0) < 0.003, s1
        # stretched to the picture: only a little drift left (AAC pads the end of the sound by up to 21 ms)
        assert abs(s1.drift) < 600e-6
        assert s2.status in ("ok", "weak") and abs(s2.offset - 60.0) < 0.01, s2
    assert abs(both[1].drift - 0.003) < 300e-6 or abs(alone[1].drift - 0.003) < 300e-6

