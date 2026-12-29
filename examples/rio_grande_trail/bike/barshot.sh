#!/bin/bash
# barshot.sh W H SPP FIRST LAST
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export LD_LIBRARY_PATH=$E/lib LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libdrm.so.2 /usr/lib/x86_64-linux-gnu/libdrm_amdgpu.so.1"  # the preload is for Radeon cards
for k in $(seq -f %02g $4 $5); do mkdir -p bar/o$k bar/s$k; ln -sf $T/bar/$k.bin bar/s$k/trail.bin; printf '\0\0\0\0' > bar/s$k/water.bin; ./bin/shoot $T/bar/s$k/trail.bin $T/bar.view $T/sky.hdr $T/bar/o$k $1 $2 $3 6 > bar/$k.log 2>&1; echo "exit $?" >> bar/$k.log; done; echo done > bar/done
