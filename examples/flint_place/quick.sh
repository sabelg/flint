#!/bin/bash
# bash quick.sh PLACE : place things, corners and paints again without a full build (10 s)
PY=${PY:-python3}; cd "$(dirname "$0")"; [ -f $1/world_base.json ] || cp $1/web/world.json $1/world_base.json; cp $1/world_base.json $1/web/world.json; $PY things.py $1 | tail -1; [ -f $1/mainroad.json ] && $PY mainroad.py $1; [ -f $1/streetpaint.json ] && $PY streetpaint.py $1; [ -f $1/parking.txt ] && $PY parking.py $1; [ -f $1/realcars.txt ] && $PY realcars.py $1; $PY blocks.py $1; [ -f $1/tenants.txt ] && $PY tenants.py $1; $PY paint.py $1; $PY yards.py $1 | tail -1; [ -f $1/drives.json ] && $PY drives.py $1
[ -f $1/web/trees.bin ] && $PY streettrees.py $1; [ -f $1/facades.txt ] && $PY facades.py $1 | tail -1  # always last: the houses built from photographs
