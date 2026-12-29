#!/bin/bash
# go.sh PROGRAM ARGS...
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export LD_LIBRARY_PATH=$E/lib LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libdrm.so.2 /usr/lib/x86_64-linux-gnu/libdrm_amdgpu.so.1"  # the preload is for Radeon cards
P=$1; shift; ./bin/$P "$@"; echo "exit $?"
