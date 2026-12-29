"""Pack the observed slat frequency, wood tones and firebox span into an editable build recipe."""
import json
from pathlib import Path
from statistics import median
import struct
import sys

src = Path(sys.argv[1])
scan = json.loads((src/'capture.json').read_text())
nx,ny = scan['shape']
blob = (src/'patch.surface').read_bytes()
assert struct.unpack_from('<5I',blob)==(0x50414346,1,len(blob)-12,nx,ny)
points = list(struct.iter_unpack('<8fII',blob[20:]))
left,top,right,bottom = max(scan['regions'],key=lambda q:q['pixels'])['bounds']
assert top>ny*.55 and right-left>nx*.44
n=scan['vertical_repeats']
assert 30<=n<=106
colors=[]
for i in range(n):
    strip=[points[y*nx+x] for y in range(5,top-4) for x in range(i*nx//n,(i+1)*nx//n)]
    # Use lit strips only. Do not transfer the dark fluting shadows into a physical slat.
    support=[p for p in strip if p[8]==2 and .15<p[3]<.87]
    if not support: support=strip
    rgb=[round(255*max(0,min(1,1.055*(median(p[c] for p in support)*.96)**(1/2.4)-.055))) for c in (3,4,5)]
    colors.append('0x%02X%02X%02X'%tuple(rgb))
out=Path(__file__).with_name("lounge_recipe.mojo")
out.write_text('"""Inferred lounge joinery. Rebuild with cook_lounge.py."""\n'
    f'comptime FIRE_SPAN=Float32({(right-left)*3.479/nx:.6f})\n'
    f'comptime SLATS={n}\n\ndef oak_strips() -> List[Int]:\n    return [\n'
    +',\n'.join('        '+', '.join(colors[i:i+9]) for i in range(0,n,9))+'\n    ]\n')
