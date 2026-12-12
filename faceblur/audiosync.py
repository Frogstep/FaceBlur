"""SoundSync core: put the sound of a separate recorder under videos whose own
sound is bad. No Qt here.

The recording is one or more audio files that follow each other (a recorder
that splits long recordings). The videos are one or more files (a camera that
splits long videos, or separate takes); each is matched on its own, so they do
not have to follow each other.

Matching compares the camera's own sound with the recording:
  1. coarse: onset curves (rises in loudness in four bands, 200 per second)
     cross-correlated over the whole recording -> where the video lies, to a
     few ms, and how sure that is;
  2. fine: GCC-PHAT of the 8 kHz sound in windows along the video, each near
     the coarse place -> an offset per window, to a fraction of a ms;
  3. a line through the windows' offsets, one start per video and a common
     slope: the slope is the drift between the two devices' clocks.

The mapping for one video: recording time = offset + shift + (1 + drift) * t,
where t is the time in the video from its first frame, `offset` was found by
matching and `shift` is the user's nudge.

Export renders the new sound in NumPy (48 kHz mono: the recorder's part, the
camera's sound where the recording does not reach, gain and a limiter), writes
it to a WAV next to the output and has FFmpeg copy the video and encode the
sound to AAC. The settings are saved next to each video as
<video>.soundsync.json.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

from .cancel import Cancelled
from .video_io import _NOWIN, VideoInfo, _ffbin, probe

SR_MATCH = 8000  # matching sample rate
SR_OUT = 48000  # output sample rate
AAC_BITRATE = "128k"
SIDECAR_SUFFIX = ".soundsync.json"
AUDIO_EXTS = "*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.wma *.aif *.aiff *.caf *.w64 *.mka"
_KEEP_CONTAINER = {".mp4", ".m4v", ".mov", ".mkv"}  # can hold copied video + AAC; others become .mkv
_MP4_LIKE = {".mp4", ".m4v", ".mov"}

DRIFT_NOTICE_PPM = 20.0  # drift is reported (and corrected) from here on
CROSSFADE = 0.05  # s, where the sound switches between recorder and camera
LIMIT_DB = -1.0  # limiter ceiling, dBFS
TARGET_DB = -18.0  # "Auto" gain: gated loudness of the recorder's part
GAIN_RANGE = (-12.0, 30.0)
CHANNELS = ("mix", "left", "right")


# ================================================================ files
@dataclass(frozen=True)
class AudioFile:
    path: Path
    duration: float
    channels: int
    codec: str
    sample_rate: int
    time: datetime | None = None  # when the file starts, if the file says (tag or name)


@dataclass(frozen=True)
class Clip:
    """One video: frame 0 is t = 0."""
    path: Path
    info: VideoInfo
    duration: float  # num_frames / fps
    video_start: float  # the video stream's start time in the file
    audio_shift: float  # camera sound's first sample, in t (audio start - video start)
    audio_stream: int | None  # stream index of the camera sound, None without sound
    channels: int
    time: datetime | None = None


_NAME_TIME = re.compile(r"(20\d\d)[-_.]?(\d\d)[-_.]?(\d\d)[-_ T.]?(\d\d)[-_.:h]?(\d\d)[-_.:m]?(\d\d)")


def file_time(path: Path, tags: dict | None = None) -> datetime | None:
    """When a file starts, from a creation_time tag or a date and time in its
    name (e.g. 2026_12_12_08_58_22.wav); None when neither is there. Only a
    hint: camera clocks are often off."""
    for key in ("creation_time", "date"):
        v = (tags or {}).get(key)
        if v:
            try:
                return datetime.fromisoformat(v.replace("Z", "+00:00")).replace(tzinfo=None)
            except ValueError:
                pass
    m = _NAME_TIME.search(path.stem)
    if m:
        try:
            return datetime(*map(int, m.groups()))
        except ValueError:
            pass
    return None


def _ffprobe(path: Path) -> dict:
    out = subprocess.run([_ffbin("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams",
                          "-show_format", str(path)], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", check=True, **_NOWIN).stdout
    return json.loads(out)


def _float(v, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def probe_audio(path: str | Path) -> AudioFile:
    path = Path(path)
    info = _ffprobe(path)
    st = next((s for s in info["streams"] if s.get("codec_type") == "audio"
               and int(s.get("channels") or 0) > 0), None)
    if st is None:
        raise ValueError("This file has no sound.")
    dur = _float(st.get("duration")) or _float(info["format"].get("duration"))
    if dur <= 0:
        raise ValueError("Could not read how long this file is.")
    tags = {**info["format"].get("tags", {}), **st.get("tags", {})}
    return AudioFile(path, dur, int(st["channels"]), st.get("codec_name", "?"), int(st.get("sample_rate") or 0),
                     file_time(path, tags))


def probe_clip(path: str | Path) -> Clip:
    path = Path(path)
    vi = probe(path)
    if vi.num_frames <= 1:
        raise ValueError("This file has no video frames.")
    info = _ffprobe(path)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    v_start = _float(vs.get("start_time"))
    a_idx, a_start, ch = None, v_start, 1
    if vi.audio:
        a_idx = vi.audio[0][0]
        st = next(s for s in info["streams"] if int(s["index"]) == a_idx)
        a_start = _float(st.get("start_time"), v_start)
        ch = int(st.get("channels") or 1)
    tags = {**info["format"].get("tags", {}), **vs.get("tags", {})}
    return Clip(path, vi, vi.num_frames / vi.fps_float, v_start, a_start - v_start, a_idx, ch, file_time(path, tags))


# ================================================================ decoding
def _pan(channels: int, channel: str) -> list[str]:
    if channels >= 2 and channel == "left":
        return ["-af", "pan=mono|c0=c0"]
    if channels >= 2 and channel == "right":
        return ["-af", "pan=mono|c0=c1"]
    return ["-ac", "1"]


def decode(path: Path, sr: int, start: float = 0.0, duration: float | None = None, stream: int | None = None,
           channels: int = 1, channel: str = "mix", cancel=None) -> np.ndarray:
    """Mono float32 samples at `sr` from `start` (s) for `duration` (s, None = to the end)."""
    cmd = [_ffbin("ffmpeg"), "-v", "error", "-nostdin"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{max(duration, 0.0):.6f}"]
    cmd += ["-map", f"0:{stream}" if stream is not None else "0:a:0", "-vn", *_pan(channels, channel),
            "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_NOWIN)
    chunks, ok = [], False
    try:
        while True:
            if cancel and cancel():
                raise Cancelled()
            buf = proc.stdout.read(1 << 20)
            if not buf:
                ok = True
                break
            chunks.append(buf)
    finally:
        if not ok:
            proc.kill()
        proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace")
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg could not read {path.name}:\n{err.strip()}")
    data = b"".join(chunks)
    return np.frombuffer(data[:len(data) // 4 * 4], np.float32).copy()


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros(n - len(x), np.float32)])


class Recording:
    """The recorder's files, one after another, as one recording."""

    def __init__(self, files: list[AudioFile]):
        if not files:
            raise ValueError("no audio files")
        self.files = list(files)
        self.starts = np.cumsum([0.0] + [f.duration for f in self.files[:-1]]).tolist()
        self.duration = float(sum(f.duration for f in self.files))
        self.channels = max(f.channels for f in self.files)

    @staticmethod
    def order(files: list[AudioFile]) -> list[AudioFile]:
        """By start time when every file has one, else by name."""
        if all(f.time for f in files):
            return sorted(files, key=lambda f: (f.time, f.path.name.lower()))
        return sorted(files, key=lambda f: f.path.name.lower())

    @property
    def time(self) -> datetime | None:
        return self.files[0].time

    def key(self) -> list[str]:
        return [f.path.name for f in self.files]

    def read(self, t0: float, duration: float, sr: int, channel: str = "mix", cancel=None) -> np.ndarray:
        """Samples of the recording from t0 for `duration` s; silence outside it."""
        n = max(0, int(round(duration * sr)))
        out = np.zeros(n, np.float32)
        t1 = t0 + duration
        for f, fs in zip(self.files, self.starts):
            a, b = max(t0, fs), min(t1, fs + f.duration)
            if b <= a:
                continue
            x = decode(f.path, sr, a - fs, b - a, channels=f.channels, channel=channel, cancel=cancel)
            i = int(round((a - t0) * sr))
            x = x[:max(0, n - i)]
            out[i:i + len(x)] = x
        return out


def clip_sound(clip: Clip, sr: int, cancel=None) -> np.ndarray:
    """The camera's sound with sample 0 at the first frame, as long as the video
    (silence when the video has no sound)."""
    n = int(round(clip.duration * sr))
    if clip.audio_stream is None:
        return np.zeros(n, np.float32)
    x = decode(clip.path, sr, stream=clip.audio_stream, channels=clip.channels, cancel=cancel)
    k = int(round(clip.audio_shift * sr))
    x = np.concatenate([np.zeros(k, np.float32), x]) if k > 0 else x[-k:]
    return _fit(x, n)


# ================================================================ matching
@dataclass
class ClipSync:
    offset: float = 0.0  # recording time at the clip's first frame (drift not counted in)
    shift: float = 0.0  # the user's nudge, s
    status: str = "none"  # ok | weak | guessed | none | manual
    score: float = 0.0  # coarse peak over the next best (1 = no better than chance)
    windows: int = 0  # fine windows that agree with the line
    windows_total: int = 0


@dataclass
class SyncResult:
    syncs: list[ClipSync]
    drift: float = 0.0  # recorder seconds per camera second, minus 1
    drift_found: bool = False  # big enough to notice and to correct


_HOP = 40  # samples at 8 kHz: 200 onset values a second
_BANDS = ((150, 400), (400, 1000), (1000, 2000), (2000, 3800))


def onsets(x: np.ndarray, sr: int = SR_MATCH) -> np.ndarray:
    """Rises in loudness in four bands, summed: 200 values a second. Clap and
    speech onsets look alike from both microphones even when the sound itself
    differs a lot."""
    n = len(x) // _HOP
    if n < 4:
        return np.zeros(max(n, 0), np.float32)
    total = np.zeros(n - 1, np.float32)
    for lo, hi in _BANDS:
        sos = signal.butter(4, (lo, min(hi, sr / 2 * 0.95)), btype="band", fs=sr, output="sos")
        y = signal.sosfilt(sos, x)
        e = (y[:n * _HOP].astype(np.float32) ** 2).reshape(n, _HOP).mean(axis=1)
        le = np.log10(e + 1e-10)
        d = np.maximum(np.diff(le), 0.0)
        s = d.std()
        total += d / s if s > 0 else d
    total -= ndimage.uniform_filter1d(total, 41)  # take out slow changes (0.2 s)
    return total.astype(np.float32)


@dataclass(frozen=True)
class Coarse:
    offset: float  # recording time at the clip's first frame
    score: float  # peak over the next best peak more than a second away


def coarse_match(clip_on: np.ndarray, rec_on: np.ndarray) -> Coarse:
    """Where the clip's onset curve fits best in the recording's (it may hang
    over the recording's start or end)."""
    m, n = len(clip_on), len(rec_on)
    if m < 50 or n < 50:
        return Coarse(0.0, 0.0)
    pad = np.zeros(m, np.float32)
    r = np.concatenate([pad, rec_on, pad])
    raw = signal.correlate(r, clip_on, mode="valid", method="fft")  # lag k: clip starts at r[k]
    c2 = np.cumsum(np.concatenate([[0.0], r.astype(np.float64) ** 2]))
    local = np.sqrt(np.maximum(c2[m:] - c2[:-m], 0.0))[:len(raw)]
    norm = np.linalg.norm(clip_on) * local
    score = np.where(norm > 1e-9, raw / np.maximum(norm, 1e-9), 0.0)
    # need at least a quarter of the clip (or 20 s) on the recording
    need = min(m // 4, 20 * SR_MATCH // _HOP)
    lags = np.arange(len(score)) - m
    overlap = np.minimum(lags + m, n) - np.maximum(lags, 0)
    score[overlap < need] = 0.0
    k = int(np.argmax(score))
    best = score[k]
    if best <= 0:
        return Coarse(0.0, 0.0)
    away = SR_MATCH // _HOP  # 1 s
    rest = score.copy()
    rest[max(0, k - away):k + away + 1] = 0.0
    second = float(rest.max()) if rest.size else 0.0
    lag = k - m
    if 0 < k < len(score) - 1:  # parabolic peak
        y0, y1, y2 = score[k - 1], score[k], score[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            lag += 0.5 * (y0 - y2) / den
    return Coarse(lag * _HOP / SR_MATCH, float(best / second) if second > 0 else 10.0)


def _gcc_phat(x: np.ndarray, y: np.ndarray, sr: int, interp: int = 8) -> tuple[float, float]:
    """Where x fits in y (lag in samples, x[i] ~ y[i + lag]) and how clearly:
    the peak over the spread of the rest."""
    nfft = 1 << int(math.ceil(math.log2(len(x) + len(y))))
    X = np.fft.rfft(x, nfft)
    Y = np.fft.rfft(y, nfft)
    cross = np.conj(X) * Y
    f = np.fft.rfftfreq(nfft, 1 / sr)
    w = np.where((f >= 200) & (f <= 3500), 1.0 / np.maximum(np.abs(cross), 1e-12), 0.0)
    cc = np.fft.irfft(cross * w, nfft * interp)
    span = (len(y) - len(x)) * interp
    cc = cc[:span + 1]
    k = int(np.argmax(cc))
    peak = cc[k]
    lag = float(k)
    if 0 < k < len(cc) - 1:
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            lag += 0.5 * (y0 - y2) / den
    rest = np.delete(cc, np.arange(max(0, k - 4 * interp), min(len(cc), k + 4 * interp + 1)))
    spread = float(np.std(rest)) if rest.size else 0.0
    return lag / interp, float(peak / spread) if spread > 0 else 0.0


@dataclass(frozen=True)
class Point:
    t: float  # time in the clip (window start)
    delta: float  # recording time minus clip time there
    weight: float


FINE_WIN = 6.0  # s
FINE_MARGIN = 0.25  # s searched around the coarse place
FINE_MIN_PSR = 8.0


def fine_points(clip8: np.ndarray, rec8: np.ndarray, coarse_offset: float, cancel=None) -> list[Point]:
    sr = SR_MATCH
    dur = len(clip8) / sr
    W, M = int(FINE_WIN * sr), int(FINE_MARGIN * sr)
    if len(clip8) < W:
        W = len(clip8)
    step = max(3.0, (dur - FINE_WIN) / 40)
    pts = []
    t = 0.0
    while t + W / sr <= dur + 1e-9:
        if cancel and cancel():
            raise Cancelled()
        i = int(t * sr)
        x = clip8[i:i + W]
        j = int(round((coarse_offset + t) * sr)) - M
        if j >= 0 and j + W + 2 * M <= len(rec8) and np.abs(x).max() > 1e-4:
            y = rec8[j:j + W + 2 * M]
            if np.abs(y).max() > 1e-5:
                lag, psr = _gcc_phat(x, y, sr)
                if psr >= FINE_MIN_PSR:
                    pts.append(Point(t, (j + lag) / sr - t, psr))
        t += step
    return pts


def fit_drift(points: list[list[Point]]) -> tuple[float, list[float | None], list[int]]:
    """A common slope (drift) and one intercept per clip through the points,
    leaving out the ones that disagree. Returns (drift, intercept per clip or
    None without points, points kept per clip)."""
    sets = [list(p) for p in points]
    keep = [[True] * len(p) for p in sets]
    drift = 0.0
    inter: list[float | None] = [None] * len(sets)
    for _ in range(4):
        num = den = 0.0
        for j, ps in enumerate(sets):
            sel = [p for p, k in zip(ps, keep[j]) if k]
            if not sel:
                continue
            w = np.array([p.weight for p in sel])
            t = np.array([p.t for p in sel])
            d = np.array([p.delta for p in sel])
            tm, dm = np.average(t, weights=w), np.average(d, weights=w)
            num += float(np.sum(w * (t - tm) * (d - dm)))
            den += float(np.sum(w * (t - tm) ** 2))
        drift = num / den if den > 1e-9 else 0.0
        drift = float(np.clip(drift, -2e-3, 2e-3))
        resid_all = []
        for j, ps in enumerate(sets):
            sel = [p for p, k in zip(ps, keep[j]) if k]
            if not sel:
                inter[j] = None
                continue
            w = np.array([p.weight for p in sel])
            inter[j] = float(np.average([p.delta - drift * p.t for p in sel], weights=w))
            resid_all += [p.delta - drift * p.t - inter[j] for p in ps]
        if not resid_all:
            break
        mad = float(np.median(np.abs(resid_all))) if resid_all else 0.0
        lim = max(0.002, 4 * 1.4826 * mad)
        changed = False
        for j, ps in enumerate(sets):
            if inter[j] is None:
                continue
            for i, p in enumerate(ps):
                k = bool(abs(p.delta - drift * p.t - inter[j]) <= lim)
                if k != keep[j][i]:
                    keep[j][i] = k
                    changed = True
        if not changed:
            break
    return drift, inter, [int(sum(k)) for k in keep]


def match(rec: Recording, clips: list[Clip], progress=None, cancel=None, channel: str = "mix",
          rec8: np.ndarray | None = None, clip8s: list | None = None) -> SyncResult:
    """Find where each clip lies in the recording, and the drift. The sound at
    SR_MATCH can be passed in when already read (rec8; clip8s, None per clip
    not read yet)."""
    def report(stage, done, total):
        if progress:
            progress(stage, done, total)
        if cancel and cancel():
            raise Cancelled()

    total = len(clips) * 2 + 2
    report("Reading the recording", 0, total)
    if rec8 is None:
        rec8 = rec.read(0.0, rec.duration, SR_MATCH, channel, cancel)
    rec_on = onsets(rec8)
    report("Matching", 2, total)
    given = list(clip8s or [])
    coarse, points = [], []
    for k, clip in enumerate(clips):
        x = given[k] if k < len(given) and given[k] is not None else clip_sound(clip, SR_MATCH, cancel)
        c = coarse_match(onsets(x), rec_on)
        coarse.append(c)
        report("Matching", 3 + 2 * k, total)
        points.append(fine_points(x, rec8, c.offset, cancel) if c.score > 0 else [])
        report("Matching", 4 + 2 * k, total)
    drift, inter, kept = fit_drift(points)

    syncs = []
    for k, clip in enumerate(clips):
        n_pts, c = len(points[k]), coarse[k]
        s = ClipSync(score=c.score, windows=kept[k], windows_total=n_pts)
        if inter[k] is not None and kept[k] >= 2 and c.score >= 1.15:
            s.offset = inter[k]
            s.status = "ok" if (kept[k] >= 4 or kept[k] >= 0.5 * n_pts) and c.score >= 1.3 else "weak"
        elif inter[k] is not None and kept[k] >= 1:
            s.offset, s.status = inter[k], "weak"
        elif c.score >= 1.5:
            s.offset, s.status = c.offset, "weak"
        syncs.append(s)
    _guess_missing(rec, clips, syncs, drift)
    # a drift is only believed with enough fine windows behind it
    span = max((max((p.t for p in pts), default=0) - min((p.t for p in pts), default=0)
                for pts in points), default=0.0)
    found = abs(drift) * 1e6 >= DRIFT_NOTICE_PPM and sum(kept) >= 6 and span >= 30
    if not found:
        # with the drift left out, the intercept is the mean offset over the clip
        for k, s in enumerate(syncs):
            if s.status in ("ok", "weak") and inter[k] is not None:
                s.offset += drift * clips[k].duration / 2
        drift = 0.0
    report("Matching", total, total)
    return SyncResult(syncs, drift, found)


def _guess_missing(rec: Recording, clips: list[Clip], syncs: list[ClipSync], drift: float) -> None:
    """Clips that could not be matched: right after the previous matched clip
    (a camera that splits a long video), else from the files' times."""
    for k, s in enumerate(syncs):
        if s.status != "none":
            continue
        if k > 0 and syncs[k - 1].status in ("ok", "weak", "guessed"):
            p = syncs[k - 1]
            s.offset = p.offset + (1 + drift) * clips[k - 1].duration
            s.status = "guessed"
        elif clips[k].time and rec.time:
            s.offset = (clips[k].time - rec.time).total_seconds()
            if -clips[k].duration < s.offset < rec.duration:
                s.status = "guessed"
            else:
                s.offset = 0.0


# ================================================================ mapping
def mapping(sync: ClipSync, drift: float, duration: float, drift_fix: bool) -> tuple[float, float]:
    """(a, b): recording time = a + b * t for this clip."""
    if drift_fix:
        return sync.offset + sync.shift, 1.0 + drift
    # one fixed offset: right in the middle of the clip
    return sync.offset + sync.shift + drift * duration / 2, 1.0


def missing_parts(sync: ClipSync, drift: float, clip: Clip, rec_duration: float,
                  drift_fix: bool = True) -> list[tuple[float, float]]:
    """Clip time ranges the recording does not reach."""
    a, b = mapping(sync, drift, clip.duration, drift_fix)
    t_lo = (0.0 - a) / b  # recording time 0
    t_hi = (rec_duration - a) / b
    out = []
    if t_lo > 0:
        out.append((0.0, min(t_lo, clip.duration)))
    if t_hi < clip.duration:
        out.append((max(t_hi, 0.0), clip.duration))
    return [(x, y) for x, y in out if y - x > 1e-3]


# ================================================================ rendering
@dataclass
class Settings:
    drift_fix: bool = True
    gain_db: float = 0.0
    channel: str = "mix"  # mix | left | right (stereo recordings)
    keep_camera: bool = False  # keep the camera's sound as a second track


def rec_part(rec: Recording, a: float, b: float, n: int, sr: int, channel: str, cancel=None) -> np.ndarray:
    """Recording samples at times a + b * k / sr, k < n."""
    dur = n / sr
    if abs(b - 1.0) < 1e-9:
        return rec.read(a, dur, sr, channel, cancel)
    hi = 2 * sr  # read at twice the rate, then interpolate
    lo_t = a - 0.01
    span = (b * dur) + 0.02
    x = rec.read(lo_t, span, hi, channel, cancel)
    pos = ((a + b * np.arange(n) / sr) - lo_t) * hi
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


def coverage_weight(valid: np.ndarray, sr: int) -> np.ndarray:
    """1 where only the recording plays, 0 where only the camera does, with
    short fades inside the recorded part."""
    if valid.all():
        return np.ones(len(valid), np.float32)
    if not valid.any():
        return np.zeros(len(valid), np.float32)
    d = ndimage.distance_transform_edt(valid)
    return np.clip(d / max(1, int(CROSSFADE * sr)), 0.0, 1.0).astype(np.float32)


def limit(x: np.ndarray, sr: int, ceiling_db: float = LIMIT_DB, hold: float = 0.015) -> np.ndarray:
    """Turn the loud peaks down smoothly so nothing goes over the ceiling (no
    clipping crackle). The gain dips a little before a peak and recovers after
    it; it never lets a sample through above the ceiling."""
    ceil = 10 ** (ceiling_db / 20)
    a = np.abs(x)
    if a.size == 0 or a.max() <= ceil:
        return x
    g = np.minimum(1.0, ceil / np.maximum(a, 1e-12)).astype(np.float32)
    h = max(1, int(hold * sr))
    g = ndimage.minimum_filter1d(g, 2 * h + 1, mode="nearest")
    g = ndimage.uniform_filter1d(g, h | 1, mode="nearest")
    return np.clip(x * g, -ceil, ceil).astype(np.float32)


def loudness_db(x: np.ndarray, sr: int) -> float | None:
    """Gated loudness (dBFS RMS of the 0.4 s blocks not much quieter than the
    rest), None for silence."""
    n = int(0.4 * sr)
    if len(x) < n:
        return None
    k = len(x) // n
    e = (x[:k * n].astype(np.float64) ** 2).reshape(k, n).mean(axis=1)
    e = e[e > 10 ** (-70 / 10)]
    if not e.size:
        return None
    e = e[e > e.mean() * 10 ** (-20 / 10)]
    return float(10 * np.log10(e.mean()))


def auto_gain(level_db: float | None) -> float:
    if level_db is None:
        return 0.0
    return float(np.clip(round(TARGET_DB - level_db, 1), *GAIN_RANGE))


def render(rec: Recording, clip: Clip, sync: ClipSync, drift: float, settings: Settings,
           sr: int = SR_OUT, camera: np.ndarray | None = None, raw: tuple | None = None,
           cancel=None) -> np.ndarray:
    """The clip's new sound at `sr`: the recording where it reaches, the
    camera's sound (at a matching level) where it does not, gain, limiter.
    `camera` (clip_sound at sr) and `raw` (from raw_part) can be passed in when
    already at hand."""
    n = int(round(clip.duration * sr))
    a, b = mapping(sync, drift, clip.duration, settings.drift_fix)
    x = raw_part(rec, a, b, n, sr, settings.channel, raw, cancel)
    t = a + b * np.arange(n) / sr
    valid = (t >= 0) & (t < rec.duration)
    if not valid.all():
        cam = camera if camera is not None else clip_sound(clip, sr, cancel)
        cam = _fit(cam, n)
        lr, lc = loudness_db(x[valid], sr), loudness_db(cam[valid], sr)
        if lr is None or lc is None:  # nothing to compare: compare with the camera's part alone
            lc = loudness_db(cam, sr)
            lr = loudness_db(x[valid], sr) if valid.any() else None
        ratio = 10 ** ((lr - lc) / 20) if lr is not None and lc is not None else 1.0
        w = coverage_weight(valid, sr)
        x = w * x + (1 - w) * cam * np.float32(min(max(ratio, 0.05), 20.0))
    if settings.gain_db:
        x = x * np.float32(10 ** (settings.gain_db / 20))
    return limit(x.astype(np.float32), sr)


def raw_part(rec: Recording, a: float, b: float, n: int, sr: int, channel: str, raw: tuple | None = None,
             cancel=None) -> np.ndarray:
    """rec_part, cut from `raw` when it covers the range: raw = (t0, samples at
    sr) of the recording around the clip (see read_around)."""
    if raw is not None:
        t0, data = raw
        if abs(b - 1.0) < 1e-9:
            i = int(round((a - t0) * sr))
            if 0 <= i and i + n <= len(data):
                return data[i:i + n].copy()
        else:  # (linear interpolation at the output rate: good enough to listen to)
            pos = (a + b * np.arange(n) / sr - t0) * sr
            if pos[0] >= 0 and pos[-1] <= len(data) - 1:
                return np.interp(pos, np.arange(len(data)), data).astype(np.float32)
    return rec_part(rec, a, b, n, sr, channel, cancel)


def read_around(rec: Recording, a: float, duration: float, sr: int, channel: str, margin: float = 3.0,
                cancel=None) -> tuple[float, np.ndarray]:
    """The recording around a clip, with a margin for nudging without reading again."""
    t0 = a - margin
    return t0, rec.read(t0, duration + 2 * margin, sr, channel, cancel)


# ================================================================ export
def output_path(video: str | Path) -> Path:
    video = Path(video)
    ext = video.suffix.lower() if video.suffix.lower() in _KEEP_CONTAINER else ".mkv"
    return video.with_name(f"{video.stem}.sound{ext}")


def export(rec: Recording, clip: Clip, sync: ClipSync, drift: float, settings: Settings, out: str | Path,
           progress=None, cancel=None) -> Path:
    """Write `out`: the clip's video copied as it is, the new sound in AAC
    (and the camera's sound copied as a second track when asked)."""
    from .cutter import _run

    out = Path(out)
    if out.resolve() == clip.path.resolve():
        raise ValueError("The output must be a different file from the original video.")
    if progress:
        progress("Preparing the sound", 0, 1)
    audio = render(rec, clip, sync, drift, settings, cancel=cancel)
    if cancel and cancel():
        raise Cancelled()
    fd, wav = tempfile.mkstemp(prefix=".soundsync-", suffix=".wav", dir=out.parent)
    os.close(fd)
    tmp_out = out.with_name(f".soundsync-{os.getpid()}-{out.name}")
    try:
        wavfile.write(wav, SR_OUT, audio)
        keep = settings.keep_camera and clip.audio_stream is not None
        cmd = [_ffbin("ffmpeg"), "-v", "error", "-nostdin", "-y", "-i", str(clip.path)]
        if clip.video_start:
            cmd += ["-itsoffset", f"{clip.video_start:.6f}"]
        cmd += ["-i", wav, "-map", "0:v:0", "-map", "1:a:0"]
        if keep:
            cmd += ["-map", f"0:{clip.audio_stream}"]
        cmd += ["-c:v", "copy", "-c:a:0", "aac", "-b:a:0", AAC_BITRATE, "-ac:a:0", "1", "-ar:a:0", str(SR_OUT),
                "-map_metadata", "0", "-disposition:a:0", "default", "-metadata:s:a:0", "title=SoundSync"]
        if keep:
            cmd += ["-c:a:1", "copy", "-disposition:a:1", "0", "-metadata:s:a:1", "title=Camera"]
        if out.suffix.lower() in _MP4_LIKE:
            cmd += ["-movflags", "+faststart"]
        cmd += [str(tmp_out)]
        _run(cmd, clip.duration, progress, 0.0, clip.duration, cancel)
        os.replace(tmp_out, out)
    finally:
        Path(wav).unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
    return out


# ================================================================ saved settings
def sidecar_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + SIDECAR_SUFFIX)


def save_sync(clip: Clip, rec: Recording, sync: ClipSync, drift: float, drift_found: bool,
              settings: Settings) -> Path:
    path = sidecar_path(clip.path)
    data = {"version": 1, "video": clip.path.name, "frames": clip.info.num_frames, "recording": rec.key(),
            "sync": asdict(sync), "drift": drift, "drift_found": drift_found, "settings": asdict(settings)}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_sync(clip: Clip, rec: Recording) -> dict | None:
    """What was saved for this video with this recording: {sync, drift,
    drift_found, settings}, or None."""
    try:
        data = json.loads(sidecar_path(clip.path).read_text(encoding="utf-8"))
        if data.get("recording") != rec.key() or int(data.get("frames", -1)) != clip.info.num_frames:
            return None
        names = {f.name for f in ClipSync.__dataclass_fields__.values()}
        sync = ClipSync(**{k: v for k, v in data["sync"].items() if k in names})
        snames = {f.name for f in Settings.__dataclass_fields__.values()}
        settings = Settings(**{k: v for k, v in data.get("settings", {}).items() if k in snames})
        return {"sync": sync, "drift": float(data.get("drift", 0.0)),
                "drift_found": bool(data.get("drift_found", False)), "settings": settings}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def order_clips(clips: list[Clip]) -> list[Clip]:
    return sorted(clips, key=lambda c: c.path.name.lower())

