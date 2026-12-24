#!/bin/bash
# bash rebuild.sh PLACE : everything after a change in facades.txt, parking, cars, yards or the ground (about 2 minutes)
export PY=${PY:-python3}; cd "$(dirname "$0")"; bash quick.sh $1 | tail -2; $PY faceground.py $1 write | tail -1; $PY bake_small.py $1 | tail -1; $PY garages.py $1; $PY details.py $1
