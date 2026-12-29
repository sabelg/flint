#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export MODULAR_HOME=$E/share/max CONDA_PREFIX=$E PATH=$E/bin:$PATH LD_LIBRARY_PATH=$E/lib LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libdrm.so.2 /usr/lib/x86_64-linux-gnu/libdrm_amdgpu.so.1"
cd "$REPO"
mojo build -I src -I $T/bike -O1 --fp-mode contract=off -Xlinker -lm -Xlinker -ldl $T/bike/$1.mojo -o $T/bin/$1 > $T/bike/$1.log 2>&1; echo "build $?" >> $T/bike/$1.log
