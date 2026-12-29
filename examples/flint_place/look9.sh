#!/bin/bash
# places in /tmp/v.txt (x z nx nz distance pitch [js]) -> nine pictures
cd "$(dirname "$0")"; mkdir -p build/look; STEPS="$(python3 views.py)" bash sh9.sh 2>&1 | tail -4 | cut -c1-400; md5sum build/look/place_m9.jpg
