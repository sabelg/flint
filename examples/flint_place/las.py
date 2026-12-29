"""Laser scan of the City of Aspen, 2024: reads LAS 1.4 files straight into numpy. las.points(file) -> x, z, height in metres of the world, kind (2 ground, 5 trees, 6 building, 1 the rest), number of the return, returns, brightness"""
import struct, json, numpy as np
def points(f, C, step=1):
    h = open(f, 'rb').read(375); off = struct.unpack_from('<I', h, 96)[0]; fmt = h[104] & 63; rl = struct.unpack_from('<H', h, 105)[0]; n = struct.unpack_from('<Q', h, 247)[0] or struct.unpack_from('<I', h, 107)[0]; sx, sy, sz, ox, oy, oz = struct.unpack_from('<6d', h, 131)
    big = fmt >= 6; d = np.dtype({'names': ['x', 'y', 'z', 'i', 'r', 'c'], 'formats': ['<i4', '<i4', '<i4', '<u2', 'u1', 'u1'], 'offsets': [0, 4, 8, 12, 14, 16 if big else 15], 'itemsize': rl}); a = np.memmap(f, d, 'r', off, (n,))[::step]; F = C['unit']
    x = ((a['x'] * sx + ox) - C['x0']) * F; z = C['deep'] - ((a['y'] * sy + oy) - C['y0']) * F; y = (a['z'] * sz + oz) * F; r = np.asarray(a['r']); return x, z, y, np.asarray(a['c']) if big else np.asarray(a['c']) & 31, (r & 15) if big else (r & 7), (r >> 4) if big else (r >> 3) & 7, np.asarray(a['i'])
