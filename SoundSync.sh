#!/bin/sh
# Starts SoundSync (replace a video's sound with a better recording): ./SoundSync.sh [RECORDING] [VIDEOS...]
DIR="$(dirname "$(readlink -f "$0")")"
export PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$DIR/.venv/bin/python" -m faceblur.soundsync "$@"
