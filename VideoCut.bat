@echo off
rem Starts VideoCut (lossless cutting). Drag a video onto this file to open it directly.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m faceblur.videocut %*
