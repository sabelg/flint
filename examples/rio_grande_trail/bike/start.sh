#!/bin/bash
# light first, then the whole ride
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export VIEWS=$T/bikemeter.bin; bash run.sh 640 360 24 5; $PY bike/meter.py > bike/meter.log 2>&1 || exit 1; rm -f out/*.f32
export VIEWS=$T/bike.bin; $PY bike/frames.py 1280 720 0 1103 > bike/frames.log 2>&1 & bash run.sh 1280 720 48 6
