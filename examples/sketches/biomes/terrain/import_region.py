"""Bake terrain-only Biomes Backup v2 shards into a freestanding Flint Mojo lookup."""
import argparse
import base64
import json
import struct
import subprocess
from pathlib import Path

AIR, WATER = 0, 192
SHARD = 32


def compact(value):
    if value >> 24 == 1 and 1 <= value & 0xffffff <= 62:
        return 128 + (value & 0xffffff)
    if value >> 24 == 2:
        return 191
    if 0 <= value <= 84:
        return value
    raise ValueError(f"Unknown terrain ID {value}")


def inflate(encoded):
    return subprocess.run(["zstd", "-dq"], input=base64.b64decode(encoded),
                          capture_output=True, check=True).stdout


def cube(seed, diff, water):
    """VolumeBlock uses x/y/z bit order. Water's RankDict uses x/z/y."""
    block = bytearray(SHARD**3)
    data = inflate(seed)
    endian, fmt, count = struct.unpack_from("<BII", data)
    if endian != 1 or fmt != 2 or len(data) != 9 + count * 12:
        raise ValueError("Unsupported seed encoding")
    for lo, hi, value in struct.iter_unpack("<III", data[9:]):
        if not 0 <= lo < hi <= len(block):
            raise ValueError("Invalid seed span")
        block[lo:hi] = bytes([compact(value)]) * (hi-lo)
    if diff:
        data = inflate(diff)
        endian, fmt, count = struct.unpack_from("<BII", data)
        if (endian, fmt, len(data)) != (1, 1, 9 + count * 8):
            raise ValueError("Unsupported terrain diff")
        for index, value in struct.iter_unpack("<II", data[9:]):
            block[index] = compact(value)

    if water:
        data = base64.b64decode(water)
        endian, x, y, z, maximum, size = struct.unpack_from("<BIIIHI", data)
        if (endian, x, y, z, maximum) != (1, 32, 32, 32, 32767):
            raise ValueError("Unsupported water tensor")
        levels = struct.unpack_from(f"<{size}I", data, 19)
        pos = 19 + 4 * size
        count, = struct.unpack_from("<I", data, pos)
        values = data[pos+4:]
        if len(values) != count:
            raise ValueError("Truncated water tensor")
        previous = rank = 0
        branch = levels[0] * 2
        leaf = levels[branch] * 2
        for y in range(32):
            if not levels[1] & (1 << y):
                continue
            for z in range(32):
                if not levels[branch+1] & (1 << z):
                    continue
                mask = levels[leaf+1]
                while mask:
                    bit = mask & -mask
                    end = (y << 10) | (z << 5) | (bit.bit_length()-1)
                    if values[rank]:
                        for i in range(previous, end+1):
                            index = (i & 31) | ((i >> 5) & 0x3e0) | ((i & 0x3e0) << 5)
                            if not block[index]:
                                block[index] = WATER
                    previous = end + 1
                    rank += 1
                    mask ^= bit
                leaf += 2
            branch += 2
        if previous != len(block) or rank != count:
            raise ValueError("Water rank count disagrees with shape")
    return block


WIDTH, HEIGHT, DEPTH = 64, 48, 64
ORIGIN = (-32, 18, -24)


def region(records):
    shards = {}
    for x, y, z, seed, diff, water, *_ in records:
        if any(p + 32 <= origin or p >= origin + extent for p, origin, extent in
               zip((x, y, z), ORIGIN, (WIDTH, HEIGHT, DEPTH))):
            continue
        key = (x // 32, y // 32, z // 32)
        if key in shards:
            raise ValueError(f"Duplicate shard {key}")
        shards[key] = cube(seed, diff, water)

    volume = bytearray()
    for ly in range(HEIGHT):
        y = ly + ORIGIN[1]
        for lz in range(DEPTH):
            z = lz + ORIGIN[2]
            for lx in range(WIDTH):
                x = lx + ORIGIN[0]
                shard = shards[x//32, y//32, z//32]
                volume.append(shard[(x % 32) + 32*(y % 32) + 1024*(z % 32)])
    return volume


def bake(volume):
    # Deduplicate 4³ bricks, then encode each byte as two printable nibbles
    # for constant-time reads in native and freestanding Mojo. A constant brick
    # uses its material directly without storing 64 identical bytes.
    page_ids = bytearray()
    lookup = {}
    bricks = bytearray()
    for y in range(0, HEIGHT, 4):
        for z in range(0, DEPTH, 4):
            for x in range(0, WIDTH, 4):
                brick = bytearray()
                for dy in range(4):
                    for dz in range(4):
                        begin = ((y+dy)*DEPTH + z+dz)*WIDTH + x
                        brick.extend(volume[begin:begin+4])
                if brick.count(brick[0]) == 64:
                    index = brick[0]
                else:
                    key = bytes(brick)
                    if key not in lookup:
                        lookup[key] = 256 + len(bricks)//64
                        bricks.extend(brick)
                    index = lookup[key]
                page_ids.extend(struct.pack("<H", index))

    def literal(data):
        return "".join(chr(65+(v >> 4)) + chr(65+(v & 15)) for v in data)

    return f'''"""Generated by import_region.py from the Biomes river crossing terrain snapshot."""
comptime WIDTH = {WIDTH}
comptime HEIGHT = {HEIGHT}
comptime DEPTH = {DEPTH}
comptime SPAWN_X = 17
comptime SPAWN_Y = 15
comptime SPAWN_Z = 29
comptime _PAGES: StaticString = "{literal(page_ids)}"
comptime _BRICKS: StaticString = "{literal(bricks)}"

@always_inline
def _byte(data: StaticString, offset: Int) -> Int:
    var span = data.as_bytes()
    return ((Int(span[offset*2])-65) << 4) | (Int(span[offset*2+1])-65)

def original(x: Int, y: Int, z: Int) -> Int:
    if x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT or z < 0 or z >= DEPTH:
        return 0
    var page = ((y//4)*(DEPTH//4) + z//4)*(WIDTH//4) + x//4
    var brick = _byte(_PAGES, page*2) | (_byte(_PAGES, page*2+1) << 8)
    if brick < 256:
        return brick
    var local = (y%4)*16 + (z%4)*4 + x%4
    return _byte(_BRICKS, (brick-256)*64 + local)
'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.shards.open() as stream:
        volume = region(json.loads(line) for line in stream)
    args.output.write_text(bake(volume))
