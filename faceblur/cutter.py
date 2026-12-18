"""Cutting for VideoCut: keep some parts of a video and join them.

A cut alone is lossless: the video and audio are copied as they are (no
re-encoding, so no quality loss and no change of size or shape). A turned or
cropped picture can't be copied, so then the kept parts are re-encoded instead
(export_encoded): frame-exact, with FaceBlur's encoders and quality levels.

Without re-encoding a part can only start on a keyframe, so each kept part's
start moves back to the keyframe at or before it (snap). Its end stays where it
was marked: exactly as many video frames are copied as the part has. When a part
ends inside a group of B-frames, its last frame or two may be out of order (a
B-frame shown after the end is copied instead of one before it).

Sound and picture stay in sync: both are shifted together, so a part can start
with a fraction of a second of sound from just before its first frame.

Export: each part is copied to its own file next to the output, then the parts
are joined with FFmpeg's concat demuxer and the part files are deleted.

The cut list (with the turn and crop) is saved next to the video as
<video>.videocut.json, so a video opens with the cuts it had. No Qt here.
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
from .video_io import (_NOWIN, _TURN_FILTER, ENCODERS, NVENC_MIN, VideoInfo, _ffbin, encoder_args, fit_crop,
                       quality_value)

SIDECAR_SUFFIX = ".videocut.json"
_MP4_LIKE = {".mp4", ".m4v", ".mov"}
# containers a re-encoded export may be written to (others get .mp4)
ENCODED_EXTS = (".mp4", ".mov", ".m4v", ".mkv")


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
def default_output(video: str | Path, encoded: bool = False) -> Path:
    """<video>.cut.<ext>: the original's format for a copy; for a re-encoded
    export too when that container can hold it, else .mp4."""
    video = Path(video)
    ext = video.suffix or ".mp4"
    if encoded and ext.lower() not in ENCODED_EXTS:
        ext = ".mp4"
    return video.with_name(f"{video.stem}.cut{ext}")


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


def _color(path: Path) -> tuple[str, list[str]]:
    """The video's pixel format, and the options that keep its colour tags
    (an HDR phone video stays HDR); filters don't pass all of them on."""
    out = subprocess.run([_ffbin("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=pix_fmt,color_range,color_space,color_transfer,color_primaries",
                          "-of", "json", str(path)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", **_NOWIN).stdout
    try:
        s = json.loads(out)["streams"][0]
    except (ValueError, KeyError, IndexError):
        return "", []
    args = []
    for key, opt in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"),
                     ("color_space", "-colorspace"), ("color_range", "-color_range")):
        value = s.get(key)
        if value and value not in ("unknown", "reserved"):
            args += [opt, value]
    return s.get("pix_fmt", ""), args


def encoded_size(info: VideoInfo, turn: int = 0, crop=None) -> tuple[int, int]:
    """Width and height of the re-encoded picture: `info` (unedited) turned,
    then cropped (crop in the turned picture, as the window shows it)."""
    turned = info.turned(turn)
    box = fit_crop(crop, turned.width, turned.height)
    return (box[2], box[3]) if box else (turned.width, turned.height)


def export_encoded(info: VideoInfo, keep, out: str | Path, turn: int = 0, crop=None, fmt: str = "h265",
                   quality: str = "high", codec: str | None = None, progress=None, cancel=None) -> Path:
    """Write the kept frame ranges of `info` (an unedited video) to `out`,
    joined, turned `turn` degrees clockwise and cropped to `crop` ([x, y, w, h]
    in the turned picture; None = full frame), re-encoded as `fmt` at
    `quality` (FaceBlur's levels). Cuts are frame-exact: frame N is the one
    FaceBlur and VideoCut show as frame N. The sound is cut to match and
    encoded as AAC. A 10-bit H.265 output stays 10-bit. Returns the output path."""
    src, out = Path(info.path), Path(out)
    if out.resolve() == src.resolve():
        raise ValueError("The output must be a different file from the original video.")
    turn = int(turn) % 360
    if turn % 90:
        raise ValueError(f"the video can only be turned by 90, 180 or 270 degrees (got {turn})")
    turned = info.turned(turn)
    box = fit_crop(crop, turned.width, turned.height)
    w, h = (box[2], box[3]) if box else (turned.width, turned.height)
    if codec is None:
        from .device import encoder

        if fmt not in ENCODERS:
            raise ValueError(f"format must be one of {', '.join(ENCODERS)}, not {fmt!r}")
        codec = encoder(fmt)
    fmt = "h264" if "264" in codec else "h265"
    small = NVENC_MIN.get(codec)
    if small and (w < small[0] or h < small[1]):
        codec = ENCODERS[fmt][1]
    src_pix, color = _color(src)
    ten_bit = fmt == "h265" and "10" in src_pix
    pix = ("p010le" if codec.endswith("_nvenc") else "yuv420p10le") if ten_bit else "yuv420p"

    n, fps = info.num_frames, info.fps_float
    ranges = [(max(0, int(a)), min(n, int(b))) for a, b in (keep or [(0, n)])]
    ranges = [(a, b) for a, b in ranges if b > a]
    if not ranges:
        raise ValueError("the cut leaves no frames")
    total = sum(b - a for a, b in ranges) / fps
    ext = out.suffix or ".mp4"

    # one input per kept part, each opened with an accurate seek (the same
    # convention as FrameGrabber), so the parts cut away are never decoded
    cmd = [_ffbin("ffmpeg"), "-v", "error", "-nostdin", "-y"]
    graph, joined = [], []
    for i, (a, b) in enumerate(ranges):
        skip = 0.0
        if a > 0:
            skip = 0.25 / fps
            cmd += ["-ss", f"{(a - 0.25) / fps:.6f}"]
        cmd += ["-i", str(src)]
        count = b - a
        graph.append(f"[{i}:v:0]fps={info.fps},trim=end_frame={count},setpts=PTS-STARTPTS[v{i}]")
        joined.append(f"[v{i}]")
        for k, (index, _) in enumerate(info.audio):
            graph.append(f"[{i}:{index}]atrim=start={skip:.6f}:duration={count / fps:.6f},"
                         f"asetpts=PTS-STARTPTS[a{i}_{k}]")
            joined.append(f"[a{i}_{k}]")
    nk = len(info.audio)
    graph.append("".join(joined) + f"concat=n={len(ranges)}:v=1:a={nk}[vj]" + "".join(f"[aj{k}]" for k in range(nk)))
    picture = [_TURN_FILTER[turn]] if turn else []
    if box:
        x, y, bw, bh = box
        picture.append(f"crop={bw}:{bh}:{x}:{y}")
    picture.append(f"format={pix}")
    graph.append("[vj]" + ",".join(picture) + "[vout]")
    cmd += ["-filter_complex", ";".join(graph), "-map", "[vout]"]
    for k in range(nk):
        cmd += ["-map", f"[aj{k}]", f"-c:a:{k}", "aac", f"-b:a:{k}", "192k"]
    cmd += ["-map_metadata", "0", "-map_chapters", "-1", "-c:v", codec,
            *encoder_args(codec, quality_value(fmt, quality)), *color]
    if ext.lower() in _MP4_LIKE:
        if fmt == "h265":
            cmd += ["-tag:v", "hvc1"]  # so Apple players open it
        cmd += ["-movflags", "+faststart"]
    tmp = Path(tempfile.mkdtemp(prefix=".videocut-", dir=out.parent))
    try:
        target = tmp / f"encoded{ext}"
        _run(cmd + [str(target)], total, progress, 0.0, total, cancel)
        os.replace(target, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if progress:
        progress("Exporting", int(total * 1000), int(total * 1000))
    return out


# ---------------------------------------------------------------- the saved cut list
def sidecar_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + SIDECAR_SUFFIX)


@dataclass
class SavedCut:
    parts: list[list]  # [start, end, removed] covering all frames
    crop: list[int] | None = None  # [x, y, w, h] in the turned picture; None = full frame
    turn: int = 0  # degrees clockwise


def save_cuts(video: str | Path, n: int, parts, crop=None, turn: int = 0) -> Path | None:
    """Save the parts ([start, end, removed]), crop and turn next to the video.
    With no split, crop or turn the file is deleted (there is nothing to
    remember). Returns the path written."""
    path = sidecar_path(video)
    parts = [[int(a), int(b), bool(r)] for a, b, r in parts]
    turn = int(turn) % 360
    if len(parts) <= 1 and not crop and not turn:
        path.unlink(missing_ok=True)
        return None
    data = {"version": 2, "video": Path(video).name, "frames": int(n), "parts": parts,
            "crop": [int(v) for v in crop] if crop else None, "turn": turn}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_cuts(video: str | Path, n: int) -> SavedCut | None:
    """What was saved for this video, or None (no file, unreadable, or made for
    a video with a different number of frames). Files from before crop and
    turn (version 1) load with neither."""
    path = sidecar_path(video)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        parts = [[int(a), int(b), bool(r)] for a, b, r in data["parts"]]
        crop = data.get("crop")
        crop = [int(v) for v in crop] if crop else None
        turn = int(data.get("turn") or 0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if int(data.get("frames", -1)) != int(n) or not parts or parts[0][0] != 0 or parts[-1][1] != n:
        return None
    if any(p[1] != q[0] for p, q in zip(parts, parts[1:])) or all(r for _, _, r in parts):
        return None
    if turn not in (0, 90, 180, 270) or (crop is not None and (len(crop) != 4 or min(crop[2:]) <= 0)):
        return None
    return SavedCut(parts, crop, turn)
