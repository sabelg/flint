#!/bin/bash
# bash rebuild.sh PLACE : everything after a change in facades.txt, parking, cars, yards or the ground (about 3 minutes)
export PY=${PY:-python3}; cd "$(dirname "$0")"; bash quick.sh $1 | tail -3 | cut -c1-200; $PY streettrees.py $1 | tail -1 | cut -c1-200; $PY facades.py $1 | tail -1 | cut -c1-200; [ -d $1/scan ] && $PY roofs.py $1 | tail -1; $PY faceground.py $1 write; [ -f $1/plaza.txt ] && $PY plaza.py $1 | tail -1; [ -f $1/raw/city/v/driveways.json ] && $PY curbgap.py $1 | tail -1; $PY bake_small.py $1 | tail -1; $PY garages.py $1
$PY details.py $1
[ -f $1/alleys.txt ] && $PY alleys.py $1
$PY winter.py $1
$PY season.py $1 | cut -c1-120
$PY trails.py $1
[ -f $1/raw/city/v/skitrails.json ] && $PY skitrails.py $1
[ -f $1/raw/osm.json ] && $PY lifts.py $1
[ -f $1/raw/city/v/parkthings.json ] && $PY parkthings.py $1
[ -f $1/raw/city/v/plow.json ] && $PY plow.py $1
$PY curbside.py $1
[ -f $1/raw/snow/winter.npz ] && $PY snowmap.py $1
