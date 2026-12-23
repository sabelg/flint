#!/bin/bash
# the film, then the whole trail for the bicycle in full HD
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
say() { echo "$(date +%T) $*" >> night.log; }
sweep() { while [ -e night.run ]; do n=$(grep '^view' shoot.log | tail -n 1 | cut -d' ' -f2); for f in water/*.bin; do b=$(basename $f .bin); [ "$b" != '*' ] && [ $((10#$b)) -lt ${n:-0} ] && rm -f $f; done; sleep 15; done; }
make() { rm -rf water; mkdir water; $PY riverwork.py $1 water > water.log 2>&1 & W=$!; while [ $(ls water/*.bin 2>/dev/null | wc -l) -lt 48 ]; do kill -0 $W || { say "water failed"; exit 1; }; sleep 2; done; }
draw() { # scene views W H SPP BOUNCES view...
  local s=$1 v=$2; shift 2; rm -f shoot.log; touch shoot.log night.run; sweep & S=$!; say "start $s $v"; SCENE=$T/$s VIEWS=$T/$v bash run.sh "$@"; say "$s $v $(tail -n 1 shoot.log)"; cp shoot.log night-$s-$v.log; rm -f night.run; wait $S; }
rm -f out/*.f32
if [ "$1" != ride ]; then
  $PY film.py 1920 804 480 ev2.npy > film.log 2>&1 & F=$!
  make film.bin; draw half0 film.bin 1920 804 80 7; wait $F; say "film: $(tail -n 1 film.log)"
fi
rm -f out/*.f32; SCENE=$T/half0 VIEWS=$T/longmeter.bin bash run.sh 640 360 24 5 $(seq 0 44); SCENE=$T/half1 VIEWS=$T/longmeter.bin bash run.sh 640 360 24 5 $(seq 45 89); $PY bike/meter_long.py > bike/meter.log 2>&1 || { say "meter failed"; exit 1; }; rm -f out/*.f32
SRC=bikehd RIDE=long.bin EV=long_ev.npy $PY bike/frames_hd.py 1920 1080 0 2147 > bike/frames_hd.log 2>&1 & F=$!
make long.bin; draw half0 long.bin 1920 1080 36 6 $(seq 0 1072); draw half1 long.bin 1920 1080 36 6 $(seq 1073 2146); wait $F; say "ride: $(tail -n 1 bike/frames_hd.log)"
