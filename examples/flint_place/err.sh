#!/bin/bash
# bash err.sh : why the page does not start
cd "$(dirname "$0")"; mkdir -p build/look; sed 's/range(40)/range(12)/' check.py > _ck.py; GPU=low ARGS="${ARGS:-gpu=low&touch&full}" SIZE=844x500 timeout 35 python3 _ck.py aspen 1 "x:4007,3535,18" 2>&1 | grep "ready\|LOG" | cut -c1-900 | head -8; rm _ck.py
