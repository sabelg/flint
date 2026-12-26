#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
S=(0 160 444 728 1012 1296 1580 1864)
for i in 0 1 2 3 4 5 6 7; do a=${S[$i]}; b=${S[$((i+1))]:-2135}; n=$((b-a+12)); Q=51 bash enc/enc.sh sd l$i $a $n; Q=33 bash enc/enc.sh std m$i $a $n; done; echo alldone
