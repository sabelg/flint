#!/bin/bash
# bash city.sh PLACE [fetch] [fit] : everything the City's and the County's maps know, in the right order (about 9 minutes after the downloads)
#   fetch  read the maps and the older air photos first (about 90 MB), and the winter pictures from space (parts of 29 days, some 15 minutes)
#   fit    measure the fronts of houses with sloped roofs on their true walls again (needed when facades.txt or slopeskip.txt changed)
export PY=${PY:-python3}; cd "$(dirname "$0")"; P=$1
[ -f $P/pins.json ] || [ ! -f $P/pins_first.json ] || cp $P/pins_first.json $P/pins.json
case " $* " in *" fetch "*) $PY citymap.py $P; $PY countymap.py $P; $PY oldphotos.py $P; $PY wires.py $P; $PY dating.py $P; $PY snowdepth.py $P; $PY wintersat.py $P; [ -f $P/pits.txt ] && $PY fillground.py $P pits;; esac
case " $* " in *" fit "*) $PY newhouses.py $P look slopes; bash quick.sh $P; $PY streettrees.py $P; $PY facades.py $P parts; $PY slopefronts.py $P say;; esac
$PY newhouses.py $P look; $PY recut.py $P; $PY years.py $P; $PY cityground.py $P; $PY citywater.py $P; bash rebuild.sh $P
