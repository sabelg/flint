#!/bin/bash
# bash robot.sh PLACE : a robot cyclist rides every street and trail and lists where it gets stuck -> /tmp/robot_N.json
cd "$(dirname "$0")"; N=${N:-1}; K=${K:-0}
BENCH=1 SIZE=500x400 ARGS='gpu=low&touch' STEPS="r|(async()=>{window.RB=null;(await import('./robot.js')).ride(PLACE,$K,$N).then(s=>window.RB=s,e=>window.RB='ERR '+e+e.stack)})()|${W:-46};;r2|window.RB|.1" python3 shots.py $1 1 2>&1 | grep "^r2\|^ready\|LOG" > /tmp/robot_$K.txt
