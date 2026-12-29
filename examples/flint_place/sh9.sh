#!/bin/bash
# STEPS=... bash sh9.sh   nine pictures at desktop size; bash sh9.sh SEED X Z R = nine random street views
cd "$(dirname "$0")"; mkdir -p build/look; [ -n "$1" ] && STEPS=$(python3 tour.py $1 9 $2 $3 $4)
rm -f build/look/place_m?.jpg; STEPS="$STEPS" SIZE=1280x800 ARGS="${A:-gpu=low&full}" timeout 56 python3 shots.py aspen 1 2>&1 | grep "LOG\|ready\|None$" | grep -v "None" | cut -c1-120; ls build/look/place_m?.jpg | wc -l
