#!/bin/bash
# look.sh VIEWS.bin W H SPP VIEW...: stills of the full scene, water made for each
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
V=$1 W=$2 H=$3 S=$4; shift 4; rm -f out/*.f32
$PY riverwork.py $V still $1 $(( $1 + 1 )) > /dev/null; mv still/$(printf %04d $1).bin water.bin; VIEWS=$T/$V bash run.sh $W $H $S 6 "$@"
$PY - $V $W $H "$@" <<'PYE'
import sys, struct, numpy as np, cv2; import grade as g
V, W, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); v = open(V, 'rb').read(); az, el, st, *tone, n = struct.unpack_from('<6fI', v, 0); a, e = np.radians(az), np.radians(el); SD = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
for i in map(int, sys.argv[4:]): im, z = g.load(f'out/shot-{i}.f32', W, H); c = struct.unpack_from('<9f', v, 28 + 60 * i); o = g.develop(im, z, (c[:3], c[3:6], c[6]), np.array(tone) * st, SD, g.meter(im, z), grain=.3, vig=0.); cv2.imwrite(f'look/look{i}.jpg', o[..., ::-1], [1, 92])
PYE
