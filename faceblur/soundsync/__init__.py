"""SoundSync: replace a video's bad sound with the matching part of a better
recording made by another device. A third app in the FaceBlur install:
python -m faceblur.soundsync [FILES...], or SoundSync.bat.

The video is copied as it is; the new sound is AAC. Like VideoCut it loads only
Qt, NumPy/SciPy and FFmpeg (not the face models), so it starts quickly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def launch(*files: str | Path) -> None:
    """Start SoundSync as its own process (e.g. from FaceBlur's or VideoCut's File menu)."""
    exe = Path(sys.executable)
    if sys.platform == "win32" and exe.name.lower() == "python.exe" and exe.with_name("pythonw.exe").exists():
        exe = exe.with_name("pythonw.exe")  # no console window
    cmd = [str(exe), "-m", "faceblur.soundsync", *map(str, files)]
    flags = {"creationflags": subprocess.DETACHED_PROCESS} if sys.platform == "win32" else {"start_new_session": True}
    subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, **flags)
