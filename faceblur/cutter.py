"""Lossless cutting for VideoCut: keep some parts of a video and join them,
copying the video and audio as they are (no re-encoding, so no quality loss and
no change of size or shape).

Without re-encoding a part can only start on a keyframe, so each kept part's
start moves back to the keyframe at or before it (snap). Its end stays where it
was marked: exactly as many video frames are copied as the part has. When a part
ends inside a group of B-frames, its last frame or two may be out of order (a
B-frame shown after the end is copied instead of one before it).

Sound and picture stay in sync: both are shifted together, so a part can start
with a fraction of a second of sound from just before its first frame.

Export: each part is copied to its own file next to the output, then the parts
are joined with FFmpeg's concat demuxer and the part files are deleted.

The cut list is saved next to the video as <video>.videocut.json, so a video
opens with the cuts it had. No Qt here.
"""

from __future__ import annotations

import bisect
import json
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from .cancel import Cancelled
from .video_io import _NOWIN, VideoInfo, _ffbin

SIDECAR_SUFFIX = ".videocut.json"
_MP4_LIKE = {".mp4", ".m4v", ".mov"}


# ---------------------------------------------------------------- keyframes
@dataclass(frozen=True)
class Keyframes:
    times: tuple[float, ...]  # keyframe times in seconds, file timestamps (sorted)
    start: float  # the file's start time: frame N is shown at start + N / fps

    def frames(self, fps: float) -> list[int]:
        """Keyframes as frame numbers (for the timeline)."""
        return sorted({max(0, round((t - self.start) * fps)) for t in self.times})


def keyframes(path: str | Path) -> Keyframes:
    """The video's keyframes, read from the packet flags (fast: nothing is decoded)."""
    out = subprocess.run(
        [_ffbin("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,flags:format=start_time", "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, **_NOWIN,
    ).stdout
    info = json.loads(out)
    times = set()
    for pkt in info.get("packets", []):
        if "K" in pkt.get("flags", ""):
            try:
                times.add(float(pkt["pts_time"]))
            except (KeyError, ValueError):  # N/A
                pass
    try:
        start = float(info.get("format", {}).get("start_time", 0.0))
    except ValueError:
        start = 0.0
    if not times:
        times = {start}
    return Keyframes(tuple(sorted(times)), start)


# ---------------------------------------------------------------- snapping
@dataclass(frozen=True)
class Piece:
    """One part of the output, as copied: file times in seconds."""
    start: float  # a keyframe
    end: float
    frames: tuple[int, int]  # the frames [a, b) the user kept (a may be later than `start`)


def snap(keep, n: int, fps: float, kf: Keyframes) -> list[Piece]:
    """The kept frame ranges as pieces that can be copied: each start moved back
    to the keyframe at or before it. Pieces that would overlap after that (a cut
    away part shorter than the distance to the keyframe) are joined into one:
    such a short part can't be removed without re-encoding."""
    ranges = [tuple(r) for r in keep] or [(0, n)]
    half = 0.5 / fps
    out: list[Piece] = []
    for a, b in ranges:
        t_a = kf.start + a / fps
        t_b = kf.start + b / fps
        i = bisect.bisect_right(kf.times, t_a + half) - 1
        start = kf.times[i] if i >= 0 else kf.times[0]
        start = min(start, t_a)
        if out and start < out[-1].end - half:
            prev = out.pop()
            out.append(Piece(prev.start, t_b, (prev.frames[0], b)))
        else:
            out.append(Piece(start, t_b, (a, b)))
    return out


def snapped_starts(keep, n: int, fps: float, kf: Keyframes) -> list[tuple[int, int]]:
    """For the timeline: (frame the copy starts at, frame the user marked) per
    piece whose start moves."""
    out = []
    for p in snap(keep, n, fps, kf):
        f = max(0, round((p.start - kf.start) * fps))
        if f < p.frames[0]:
            out.append((f, p.frames[0]))
    return out


def merged_gaps(keep, n: int, fps: float, kf: Keyframes) -> int:
    """How many cut away parts stay in the output because they are too short to
    remove without re-encoding."""
    return max(0, len(keep) - len(snap(keep, n, fps, kf))) if keep else 0


# ---------------------------------------------------------------- export
def default_output(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(f"{video.stem}.cut{video.suffix or '.mp4'}")


def _run(cmd: list[str], duration: float, progress, base: float, total: float, cancel) -> None:
    """Run FFmpeg, reporting progress in milliseconds of `total`."""
    proc = subprocess.Popen(cmd + ["-progress", "pipe:1", "-nostats"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **_NOWIN)
    err: list[str] = []
    t = threading.Thread(target=lambda: err.extend(proc.stderr), daemon=True)
    t.start()
    try:
        for line in proc.stdout:
            if cancel and cancel():
                proc.kill()
                proc.wait()
                raise Cancelled()
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.lstrip("-").isdigit() and progress:
                done = base + min(max(int(value) / 1e6, 0.0), duration)
                progress("Exporting", int(done * 1000), int(total * 1000))
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    t.join(5)
    if proc.returncode != 0:
        raise RuntimeError("FFmpeg failed:\n" + "".join(err[-20:]).strip())


def _streams(info: VideoInfo) -> list[str]:
    args = ["-map", "0:v:0"]
    for idx, _ in info.audio:
        args += ["-map", f"0:{idx}"]
    return args


def _concat_line(path: Path) -> str:
    return "file '" + path.as_posix().replace("'", "'\\''") + "'\n"


def export(info: VideoInfo, keep, out: str | Path, kf: Keyframes | None = None,
           progress=None, cancel=None) -> Path:
    """Write the kept frame ranges of `info` (an unedited video) to `out`,
    joined, without re-encoding. progress(stage, done, total) and cancel() are
    the GUI's hooks. Returns the output path."""
    src, out = Path(info.path), Path(out)
    if out.resolve() == src.resolve():
        raise ValueError("The output must be a different file from the original video.")
    kf = kf or keyframes(src)
    pieces = snap(keep, info.num_frames, info.fps_float, kf)
    total = sum(p.end - p.start for p in pieces) * (2 if len(pieces) > 1 else 1)
    ext = out.suffix or src.suffix
    faststart = ["-movflags", "+faststart"] if ext.lower() in _MP4_LIKE else []
    ff = [_ffbin("ffmpeg"), "-v", "error", "-nostdin", "-y"]
    tmp = Path(tempfile.mkdtemp(prefix=".videocut-", dir=out.parent))
    try:
        files, base = [], 0.0
        for i, p in enumerate(pieces):
            # seek a hair past the keyframe so rounding can't land on the one before
            seek = p.start + min(0.001, 0.25 / info.fps_float)
            dur = p.end - p.start
            frames = max(1, round(dur * info.fps_float))
            part = tmp / f"part{i:03d}{ext}"
            single = len(pieces) == 1
            target = tmp / f"joined{ext}" if single else part
            _run(ff + ["-ss", f"{seek:.6f}", "-i", str(src), "-t", f"{dur:.6f}", "-frames:v", str(frames), *_streams(info),
                       "-c", "copy", "-map_metadata", "0", "-avoid_negative_ts", "make_zero",
                       *(faststart if single else []), str(target)],
                 dur, progress, base, total, cancel)
            if not single:
                files.append(part)
            base += dur
        if len(pieces) > 1:
            lst = tmp / "parts.txt"
            lst.write_text("ffconcat version 1.0\n" + "".join(_concat_line(f) for f in files), encoding="utf-8")
            _run(ff + ["-f", "concat", "-safe", "0", "-i", str(lst), "-map", "0", "-c", "copy",
                       *faststart, str(tmp / f"joined{ext}")],
                 base, progress, base, total, cancel)
        os.replace(tmp / f"joined{ext}", out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if progress:
        progress("Exporting", int(total * 1000), int(total * 1000))
    return out


# ---------------------------------------------------------------- the saved cut list
def sidecar_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + SIDECAR_SUFFIX)


def save_cuts(video: str | Path, n: int, parts) -> Path | None:
    """Save the parts ([start, end, removed]) next to the video. With no split
    the file is deleted (there is nothing to remember). Returns the path written."""
    path = sidecar_path(video)
    parts = [[int(a), int(b), bool(r)] for a, b, r in parts]
    if len(parts) <= 1:
        path.unlink(missing_ok=True)
        return None
    data = {"version": 1, "video": Path(video).name, "frames": int(n), "parts": parts}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_cuts(video: str | Path, n: int) -> list[list] | None:
    """The saved parts for this video, or None (no file, unreadable, or made for
    a video with a different number of frames)."""
    path = sidecar_path(video)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        parts = [[int(a), int(b), bool(r)] for a, b, r in data["parts"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if int(data.get("frames", -1)) != int(n) or not parts or parts[0][0] != 0 or parts[-1][1] != n:
        return None
    if any(p[1] != q[0] for p, q in zip(parts, parts[1:])) or all(r for _, _, r in parts):
        return None
    return parts
