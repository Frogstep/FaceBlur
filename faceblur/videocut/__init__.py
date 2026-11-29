"""VideoCut: keep the parts of a video you want and join them without
re-encoding (no quality loss, same size and shape). A second app in the
FaceBlur install: python -m faceblur.videocut [VIDEO], or VideoCut.bat.

It loads only Qt, NumPy and FFmpeg (not the face models), so it starts quickly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def launch(video: str | Path | None = None) -> None:
    """Start VideoCut as its own process (e.g. from FaceBlur's File menu)."""
    exe = Path(sys.executable)
    if sys.platform == "win32" and exe.name.lower() == "python.exe" and exe.with_name("pythonw.exe").exists():
        exe = exe.with_name("pythonw.exe")  # no console window
    cmd = [str(exe), "-m", "faceblur.videocut"] + ([str(video)] if video else [])
    flags = {"creationflags": subprocess.DETACHED_PROCESS} if sys.platform == "win32" else {"start_new_session": True}
    subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, **flags)
