#!/bin/sh
# Starts VideoCut (lossless cutting): ./VideoCut.sh [VIDEO]
DIR="$(dirname "$(readlink -f "$0")")"
export PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$DIR/.venv/bin/python" -m faceblur.videocut "$@"
