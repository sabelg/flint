"""Convert a reviewed Flint patch into procedural masonry parameters. No photos in the viewer."""
import json
from pathlib import Path
from statistics import median
import struct
import sys

here = Path(__file__).parent
src = Path(sys.argv[1])
scan = json.loads((src / 'capture.json').read_text())
nx, ny = scan['shape']
data = (src / 'patch.surface').read_bytes()
assert struct.unpack_from('<5I', data) == (0x50414346, 1, len(data)-12, nx, ny)
points = list(struct.iter_unpack('<8fII', data[20:]))
assert len(points) == nx*ny
bounds = [item['bounds'] for item in scan['regions'] if item['pixels'] > nx*ny*.025]
assert len(bounds) == 2, 'review new opening segmentation before cooking'
left, right = sorted(bounds)
assert left[2] < right[0] and abs(left[1]-right[1]) <= 2 and abs(left[3]-right[3]) <= 2
# A narrow structural post between the two openings stays in the model.
edge = 1.696
top = edge - 1.36 * (left[1]+right[1])/(2*ny)
bottom = edge - 1.36 * (left[3]+right[3])/(2*ny)
post = (left[2]+right[0])*.5/nx
span = (right[0]-left[2])/nx
# Aggregate only broad colour and finish evidence per course. Do not transfer baked highlights.
def srgb(x):
    return round(255*max(0,min(1,1.055*max(0,x)**(1/2.4)-.055)))
tints, depths, finish = [], [], []
for j in range(8):
    for i in range(12):
        patch = [points[y*nx+x] for y in range(j*ny//8,(j+1)*ny//8)
                 for x in range(i*nx//12,(i+1)*nx//12)]
        valid = [p for p in patch if p[8]>=2 and p[9]==1 and max(p[3:6])<.91]
        if len(valid)<4:
            valid = [p for p in patch if p[9]==1 and max(p[3:6])<.95]
        if valid:
            # Keep the outdoor capture from applying daylight to the stone a second time.
            rgb=[srgb(median(p[c] for p in valid)*.71) for c in (3,4,5)]
            tints.append('0x%02X%02X%02X' % tuple(rgb))
            supported=[p[2] for p in valid if p[7]>.03]
            depths.append(str(round(max(-.014,min(.014,median(supported)*.25)) if supported else 0,4)))
            finish.append(str(round(median(p[6] for p in valid),3)))
        else:
            tints.append('0x947C5C')
            depths.append('0')
            finish.append('0.69')
def array(name, kind, values):
    rows = [', '.join(values[k:k+12]) for k in range(0,len(values),12)]
    return 'def '+name+'() -> List['+kind+']:\n    return [\n        '+',\n        '.join(rows)+'\n    ]\n'
(here/'fountain_recipe.mojo').write_text(
    '"""Inferred local geometry and stone finishes. Rebuild with cook_fountain.py."""\n'
    f'comptime SILL = Float32({bottom:.5f})\ncomptime HEAD = Float32({top:.5f})\n'
    f'comptime PIER = Float32({post:.6f})\ncomptime PIER_WIDTH = Float32({span:.6f})\n\n'
    +array('stone_tints','Int',tints)+'\n'+array('stone_depths','Float32',depths)+'\n'
    +array('stone_finishes','Float32',finish))
