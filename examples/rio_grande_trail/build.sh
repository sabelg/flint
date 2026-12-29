#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export MODULAR_HOME=$E/share/max CONDA_PREFIX=$E PATH=$E/bin:$PATH LD_LIBRARY_PATH=$E/lib LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libdrm.so.2 /usr/lib/x86_64-linux-gnu/libdrm_amdgpu.so.1"
cd "$REPO"
mojo build -I src -O1 --fp-mode contract=off -Xlinker -lm -Xlinker -ldl $T/shoot.mojo -o $T/bin/shoot > $T/build.log 2>&1; echo "build $?" >> $T/build.log
