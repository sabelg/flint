"""Squares and village streets that are paved for walking, not asphalt. python plaza.py PLACE : reads PLACE/plaza.txt (one polygon a line: x z x z ...), changes the ground map; and lets gullies in PLACE/dry.txt lie dry; after it bake_small.py"""
import sys, os, struct, zlib, json, numpy as np, cv2
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']
for F in (f'{P}/near_drives.bin', f'{P}/web/near.bin'):
    if not os.path.exists(F): continue
    b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; p = 4 + n * 8; B = []
    for h in H: B.append(b[p:p + h[1]]); p += h[1]
    raw = [np.cumsum(np.frombuffer(zlib.decompress(B[k]), 'u1').reshape(D, W), axis=1, dtype='u1') for k in (0, 1)]; road, walk = [r.astype('f4') * .063 - 128 * .063 for r in raw]; c = np.frombuffer(zlib.decompress(B[4]), 'u1').reshape(D, W); ch = 0
    for l in open(f'{P}/plaza.txt'):
        if l[0] == '%': continue
        q = np.array([float(v) for v in l.split()]).reshape(-1, 2); x0, z0 = (q.min(0) - 16).astype(int); x1, z1 = (q.max(0) + 16).astype(int); s = (slice(z0, z1), slice(x0, x1)); K = 4; m = np.zeros(((z1 - z0) * K, (x1 - x0) * K), 'u1'); cv2.fillPoly(m, [np.int32((q - (x0, z0)) * K)], 1); inside = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5); inside = cv2.resize(inside / K, (x1 - x0, z1 - z0), interpolation=cv2.INTER_AREA)
        lawn = np.isin(c[s], (1, 2, 6)) & (road[s] < 0); e = cv2.resize(lawn.astype('f4'), None, fx=K, fy=K, interpolation=cv2.INTER_LINEAR) > .5; e = cv2.resize((cv2.distanceTransform(e.astype('u1'), cv2.DIST_L2, 5) - cv2.distanceTransform((~e).astype('u1'), cv2.DIST_L2, 5)) / K, (x1 - x0, z1 - z0), interpolation=cv2.INTER_AREA)
        new = np.minimum(inside, -e); a = road[s]; ch += int((a > 0).sum()); road[s] = np.minimum(a, -inside); ch -= int((road[s] > 0).sum()); walk[s] = np.maximum(walk[s], new)
    for k, a in ((0, road), (1, walk)): v = np.clip(np.round(a / .063 + 128), 0, 255).astype('u1'); d = v.copy(); d[:, 1:] -= v[:, :-1]; B[k] = zlib.compress(d.tobytes(), 9); H[k] = (W * D, len(B[k]))
    if os.path.exists(f'{P}/lotislands.txt'):  # planted islands in parking lots, 2.4 m wide
        c = c.copy(); k_ = 0
        for l in open(f'{P}/lotislands.txt'):
            if l[0] == '%': continue
            ax, az, bx, bz = map(float, l.split()); x0, x1, z0, z1 = int(min(ax, bx) - 5), int(max(ax, bx) + 6), int(min(az, bz) - 5), int(max(az, bz) + 6); Y, X = np.mgrid[z0:z1, x0:x1] + .5; L2 = (bx - ax) ** 2 + (bz - az) ** 2; t = np.clip(((X - ax) * (bx - ax) + (Y - az) * (bz - az)) / max(L2, 1e-6), 0, 1); e = np.hypot(X - ax - t * (bx - ax), Y - az - t * (bz - az)) - 1.25; s = (slice(z0, z1), slice(x0, x1)); on = road[s] > 0; road[s] = np.minimum(road[s], e); m = on & (e < 0); c[s][m] = 1; k_ += int(m.sum())
        B[4] = zlib.compress(c.tobytes(), 9); H[4] = (W * D, len(B[4])); print('island squares', k_); rows_ = [(0, road)]
        for k, a in rows_: v = np.clip(np.round(a / .063 + 128), 0, 255).astype('u1'); d = v.copy(); d[:, 1:] -= v[:, :-1]; B[k] = zlib.compress(d.tobytes(), 9); H[k] = (W * D, len(B[k]))
    if os.path.exists(f'{P}/dry.txt'):  # gullies that only run in spring lie dry
        w = np.cumsum(np.frombuffer(zlib.decompress(B[5]), 'u1').reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063; m = [np.ones((D, W), 'u1') for _ in '12']
        for l in open(f'{P}/dry.txt'):
            if l[0] == '%': continue
            k = l[0] == 'w'; cv2.polylines(m[k], [np.int32(np.reshape([float(v) for v in l.split()[k:]], (-1, 1, 2)) * 16)], False, 0, 1, cv2.LINE_8, 4)
        d0, d1 = [cv2.distanceTransform(a, cv2.DIST_L2, 5) for a in m]; pond = cv2.dilate((w > 1.9).astype('u1'), np.ones((13, 13), 'u1')) > 0; off = (d0 < 3.6) & (d1 > 4.5) & ~pond; print('dry squares', int((off & (w > 0)).sum()), 'of', int((w > 0).sum())); w[off] = np.minimum(w[off], -1.6 - .1 * (3.6 - d0[off])); v = np.clip(np.round(w / .063 + 128), 0, 255).astype('u1'); d = v.copy(); d[:, 1:] -= v[:, :-1]; B[5] = zlib.compress(d.tobytes(), 9); H[5] = (W * D, len(B[5]))
    open(F, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(B)); print(F, 'asphalt squares turned into paving', ch)
