#!/bin/bash
# bash make.sh PLACE [step ...]   steps: fetch land town trees wasm check pack   (none = all; finished downloads are kept)
set -e; cd "$(dirname "$0")"; P=$1; shift; PY=${PY:-python3}; mkdir -p build/look $P/web; S=${*:-fetch land town trees wasm check pack}
for s in $S; do echo "== $s"; case $s in
 fetch) $PY fetch.py $P; [ -f $P/city.py ] && $PY $P/city.py $P || true;;
 land) $PY bake_land.py $P;; town) $PY bake_town.py $P; $PY things.py $P; [ -f $P/rides.json ] && $PY rides.py $P; [ -f free/people/Male_Adult_12.npz ] && $PY bake_folk.py $P || true; [ -f free/piste.json ] && $PY runs.py $P; $PY extra_tex.py $P; $PY needles.py $P; $PY slim.py $P; [ -f $P/blocks.txt ] && $PY blocks.py $P; [ -f $P/tenants.txt ] && $PY tenants.py $P; [ -f $P/paint.txt ] && $PY paint.py $P; $PY yards.py $P; [ -f $P/drives.json ] && $PY drives.py $P; $PY bake_air.py $P; $PY bake_small.py $P;; trees) $PY bake_trees.py $P;;
 wasm) (cd player && python3 build_wasm.py --out ../$P/web/flint_place.wasm);;
 check) ARGS=full python3 check.py $P 2 $(cat $P/views.txt);; pack) bash pack.sh $P;; esac; done
