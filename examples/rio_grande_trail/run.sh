#!/bin/bash
# run.sh W H SPP BOUNCES VIEWS...
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export LD_LIBRARY_PATH=$E/lib LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libdrm.so.2 /usr/lib/x86_64-linux-gnu/libdrm_amdgpu.so.1"  # the preload is for Radeon cards
./bin/shoot ${SCENE:-$T}/trail.bin ${VIEWS:-$T/views.bin} $T/sky.hdr $T/out "$@" > $T/shoot.log 2>&1; echo "exit $?" >> $T/shoot.log
