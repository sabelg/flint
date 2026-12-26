#!/bin/bash
# packs the last frames when they are drawn, and makes every film piece as soon as its frames are there
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
( while [ ! -s bikehd/2146_z.png ] || [ ! -s bikehd/2146.png ]; do sleep 5; done; sleep 4; while pgrep -f "pack_dir.py 0 2040" >/dev/null; do sleep 2; done; RIDE=long.bin SRC=bikehd nice -n 10 $PY bike/pack_dir.py 2040 2147 2147 1920 bikepack > bike/pack_dir2.log 2>&1 ) &
S=(0 160 444 728 1012 1296 1580 1864); for i in 0 1 2 3 4 5 6 7; do a=${S[$i]}; b=${S[$((i+1))]:-2135}; n=$((b-a+12)); l=$(printf %04d $((b+11))); while [ ! -s bikepack/$l.jpg ]; do sleep 4; done; sleep 6
 [ $(ls bikepack/*.jpg | awk -F/ -v a=$(printf %04d $a) -v b=$l '{f=substr($2,1,4); if (f>=a && f<=b) n++} END{print n}') = $n ] || sleep 20
 Q=45 bash enc/enc.sh hd h$i $a $n; Q=41 bash enc/enc.sh sd s$i $a $n; Q=25 bash enc/enc.sh std q$i $a $n; echo "piece $i $a $n"; done; echo alldone
