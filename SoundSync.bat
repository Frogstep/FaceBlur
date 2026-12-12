@echo off
rem Starts SoundSync (replace a video's sound with a better recording). Drag the recording and videos onto this file to open them.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m faceblur.soundsync %*
