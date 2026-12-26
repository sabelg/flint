"""Which streets are clear in winter: the City's snow plan (citymap.py, layer plow). python plow.py PLACE   (after skitrails.py)
Downtown, bus routes and streets with deicer are ploughed at any snow and lie dark; the others wait for three inches and stay packed white: code 16 in the ground map, which only the winter picture reads."""
import sys, json, struct, zlib, numpy as np, cv2
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; A = json.load(open(f'{P}/raw/city/v/plow.json'))
def load(F):
    b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; p = 4 + n * 8; o = []
    for h in H: o.append(b[p:p + h[1]]); p += h[1]
    return H, o
def dist(f):
    m = np.ones((D, W), 'u1')
    for a in A:
        if f(a['a'].get('Route') or ''): [cv2.polylines(m, [np.round((np.array(p)[:, :2] - .5) * 16).astype('i4')], False, 0, 1, cv2.LINE_8, 4) for p in a['p'] if len(p) > 1]
    return cv2.distanceTransform(m, cv2.DIST_L2, 5)
q, f = dist(lambda r: r.startswith('3')), dist(lambda r: not r.startswith('3')); H, o = load(f'{P}/web/near.bin'); road = np.cumsum(np.frombuffer(zlib.decompress(o[0]), 'u1').reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063
white = (road > -.8) & (q < 9) & (q < f - .5)
for F in ('near.bin', 'nears.bin'):
    H, o = load(f'{P}/web/{F}'); c = np.frombuffer(zlib.decompress(o[4]), 'u1').reshape(D, W).copy(); c[c == 16] = 0; c[white & (road > 0) & ~np.isin(c, (13, 14, 10, 11, 12))] = 16; o[4] = zlib.compress(c.tobytes(), 9); H[4] = (W * D, len(o[4])); open(f'{P}/web/{F}', 'wb').write(struct.pack('<I', len(o)) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(o))
print('streets that stay white', int((c == 16).sum()), 'm2 of', int((road > 0).sum()))
