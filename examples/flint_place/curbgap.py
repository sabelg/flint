"""A curb opens where a driveway or a lot crosses it (the City's shapes, citymap.py). python curbgap.py PLACE   (in rebuild.sh after plaza.py)"""
import sys, json, struct, zlib, numpy as np, cv2
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; F = f'{P}/web/props.bin'; K = 2
b = open(f'{P}/web/near.bin', 'rb').read(); h = struct.unpack_from('<II', b, 4); n = struct.unpack_from('<I', b)[0]; road = np.cumsum(np.frombuffer(zlib.decompress(b[4 + n * 8:4 + n * 8 + h[1]]), 'u1').reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 8.06
m = np.zeros((D * K, W * K), 'u1')
for f in ('driveways', 'parking'):
    for o in json.load(open(f'{P}/raw/city/v/{f}.json')):
        t = [np.round((np.array(q)[:, :2] * K - .5) * 16).astype('i4') for q in o['p'] if len(q) > 3]
        if t: cv2.fillPoly(m, t[:1], 1, shift=4)
b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; B = []
for i in range(n): k = struct.unpack_from('<I', b, 8 + i * 8)[0]; B.append(zlib.decompress(b[p:p + k])); p += k
A = np.frombuffer(B[4], '<f4').reshape(-1, 2); q = np.frombuffer(B[5], 'i1').reshape(-1, 4).copy(); print('curb points', len(A), q[:3].tolist())
d = np.roll(A, -1, 0) - A; l = np.hypot(*d.T); far = l > 14; d2 = A - np.roll(A, 1, 0); d = np.where(far[:, None], d2, d); l = np.maximum(np.hypot(*d.T), 1e-6); N = np.c_[d[:, 1], -d[:, 0]] / l[:, None]
def at(M, X, k): i, j = np.clip((X[:, 0] * k).astype(int), 0, M.shape[1] - 1), np.clip((X[:, 1] * k).astype(int), 0, M.shape[0] - 1); return M[j, i]
ra, rb = at(road, A + N * 2.2, 1), at(road, A - N * 2.2, 1); back = np.where((ra < rb)[:, None], A + N * 1.6, A - N * 1.6); back2 = np.where((ra < rb)[:, None], A + N * 3, A - N * 3)
go = (np.minimum(ra, rb) > .3) | (at(m, back, K) > 0) & (at(m, back2, K) > 0) & (np.maximum(ra, rb) > .3); q[1:, 3] |= go[:-1].astype('i1'); B[4], B[5] = A[~go].tobytes(), q[~go].tobytes(); c = [zlib.compress(a, 9) for a in B]
open(F, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', len(a), len(z)) for a, z in zip(B, c)) + b''.join(c)); print('curb opened at', int(go.sum()), 'points')
