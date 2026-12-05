"""Bake the upstream eight-subvoxel shape masks used by the crossing and Workbench."""
import itertools
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

from import_region import WIDTH, HEIGHT, DEPTH, ORIGIN, inflate

# src/galois/js/assets/shapes.ts defines these unions in integer eighths.
BOXES = {
    1: [(0,0,0,8,8,8)],
    2: [(0,0,0,8,4,8)],
    3: [(0,0,0,8,4,8), (0,4,4,8,8,8)],
    5: [(0,0,3,2,8,5), (6,0,3,8,8,5), (0,1,3,8,3,5), (0,5,3,8,7,5)],
    11: [(0,0,0,8,1,8)],
    12: [(3,0,3,5,8,5)],
}
PERMUTATIONS = tuple(itertools.permutations((0, 1, 2)))


def read_shapes(records):
    result = {}
    for x, y, z, _, _, _, shapes in records:
        if not shapes:
            continue
        data = inflate(shapes)
        endian, fmt, count = struct.unpack_from("<BII", data)
        if (endian, fmt, len(data)) != (1, 1, 9 + count*8):
            raise ValueError("Unknown shard shape encoding")
        for location, shape in struct.iter_unpack("<II", data[9:]):
            lx = x + (location & 31) - ORIGIN[0]
            ly = y + ((location >> 5) & 31) - ORIGIN[1]
            lz = z + (location >> 10) - ORIGIN[2]
            if 0 <= lx < WIDTH and 0 <= ly < HEIGHT and 0 <= lz < DEPTH and shape >> 6 > 1:
                result[(ly*DEPTH+lz)*WIDTH+lx] = shape
    return result


def mask(shape):
    perm = PERMUTATIONS[(shape & 63)//8]
    out = set()
    # Galois uses numpy.transpose(mask_zyx, (pz, py, px)) then
    # flips the selected output axes. Invert it to sample the source boxes.
    for p in itertools.product(range(8), repeat=3):
        source = [0,0,0]
        for axis in range(3):
            source[2-perm[axis]] = 7-p[axis] if shape & (1 << axis) else p[axis]
        if any(all(lo <= v < hi for lo, v, hi in zip(box[:3], source, box[3:]))
               for box in BOXES[shape >> 6]):
            out.add(p)
    return out


def rectangles(cells):
    """Combine coplanar, equally facing exposed eighth-tile faces."""
    for axis in range(3):
        a, b = (axis+1)%3, (axis+2)%3
        for side, sign in ((2*axis, 1), (2*axis+1, -1)):
            layers = defaultdict(set)
            for p in cells:
                adjacent = list(p)
                adjacent[axis] += sign
                if tuple(adjacent) not in cells:
                    layers[p[axis]+int(sign > 0)].add((p[a],p[b]))
            for layer, faces in sorted(layers.items()):
                while faces:
                    u,v = min(faces)
                    w = h = 1
                    while (u+w,v) in faces:
                        w += 1
                    while all((uu,v+h) in faces for uu in range(u,u+w)):
                        h += 1
                    faces.difference_update(itertools.product(range(u,u+w),range(v,v+h)))
                    start, end = [0]*3, [0]*3
                    start[axis] = end[axis] = layer
                    start[a], start[b], end[a], end[b] = u, v, u+w, v+h
                    yield (side, *start, *end, 0)


def literal(words):
    return "".join(chr(65+n) for n in words)


def bake(slots):
    shapes = sorted({64, 235, 238, *slots.values()})
    masks, facets, spans = [], [], []
    for shape in shapes:
        cells = mask(shape)
        for y in range(8):
            for z in range(8):
                row = sum((1 << x) for x in range(8) if (x,y,z) in cells)
                masks.extend((row >> 4, row & 15))
        start = len(facets)//8
        for facet in rectangles(cells):
            facets.extend(facet)
        spans.append((start,len(facets)//8-start))

    entries = sorted(slots.items())
    key_bytes = [(key >> shift) & 15 for key, _ in entries for shift in (16,12,8,4,0)]
    value_bytes = [(value >> shift) & 15 for _, value in entries for shift in (8,4,0)]
    result = f'''"""Original Biomes river crossing isomorphisms; rebuilt by import_shapes.py."""
from .data import WIDTH, HEIGHT, DEPTH

comptime _KEYS: StaticString = "{literal(key_bytes)}"
comptime _ISO: StaticString = "{literal(value_bytes)}"
comptime _MASKS: StaticString = "{literal(masks)}"
comptime _FACES: StaticString = "{literal(facets)}"

@always_inline
def _at(s: StaticString,i: Int) -> Int:
    return Int(s.as_bytes()[i])-65

def geometry(x: Int, y: Int, z: Int) -> Int:
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT and 0 <= z < DEPTH): return 0
    var key = (y*DEPTH+z)*WIDTH+x
    var lo = 0
    var hi = {len(entries)}
    while lo < hi:
        var mid = (lo+hi)//2
        var trial = 0
        comptime for j in range(5):
            trial = (trial << 4) | _at(_KEYS,5*mid+j)
        if trial == key:
            return (_at(_ISO,3*mid) << 8) | (_at(_ISO,3*mid+1) << 4) | _at(_ISO,3*mid+2)
        if trial < key: lo = mid+1
        else: hi = mid
    return 0

def _mask_id(shape: Int) -> Int:
'''
    for i,s in enumerate(shapes[1:], 1):
        result += f"    if shape == {s}: return {i}\n"
    result += "    return 0\n"
    result += '''
def occupied(shape: Int, sub_x: Int, sub_y: Int, sub_z: Int) -> Bool:
    if not (0 <= sub_x < 8 and 0 <= sub_y < 8 and 0 <= sub_z < 8): return False
    var row = (_mask_id(shape)*64+sub_y*8+sub_z)*2
    var bits = (_at(_MASKS,row) << 4) | _at(_MASKS,row+1)
    return (bits & (1 << sub_x)) != 0

def _span(shape: Int) -> SIMD[DType.int32,2]:
'''
    for s,(first,count) in zip(shapes[1:],spans[1:]):
        result += f"    if shape == {s}: return [{first},{count}]\n"
    result += f"    return [{spans[0][0]},{spans[0][1]}]\n"
    result += '''
def facets(shape: Int) -> Int:
    return Int(_span(shape)[1])

def facet(shape: Int, index: Int) -> SIMD[DType.int32,8]:
    """Outward side, xyz minimum, xyz maximum in eighths, padding."""
    var span = _span(shape)
    var rect = SIMD[DType.int32,8](0)
    if 0 <= index < Int(span[1]):
        var first = (Int(span[0])+index)*8
        comptime for j in range(8):
            rect[j] = Int32(_at(_FACES,first+j))
    return rect
'''
    return result


if __name__ == "__main__":
    with open(sys.argv[1]) as stream:
        slots = read_shapes(json.loads(line) for line in stream)
    Path(sys.argv[2]).write_text(bake(slots))
