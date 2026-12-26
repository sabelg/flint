"""The guided rides: a comfortable line along trails and streets through a list of places. python rides.py PLACE -> extra.rides in world.json"""
import sys, json, struct, zlib, heapq, numpy as np, cv2
P = sys.argv[1]; W, D = json.load(open(f'{P}/place.json'))['wide'], json.load(open(f'{P}/place.json'))['deep']
def load(f): b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []; [(o.append(np.frombuffer(zlib.decompress(b[p + sum(struct.unpack_from('<I', b, 8 + j * 8)[0] for j in range(i)):][:struct.unpack_from('<I', b, 8 + i * 8)[0]]), 'u1'))) for i in range(n)]; return o
N = load(f'{P}/web/near.bin'); m = [np.cumsum(N[k].reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063 for k in (0, 1, 2, 5)]; road, walk, path, wet = [a[::2, ::2] for a in m]; cov = N[4].reshape(D, W)[::2, ::2]
c = np.full(road.shape, 9., 'f4'); c[walk > .4] = 2.6; c[cov == 14] = 1.3; c[road > .3] = 3.; c[road > 3.4] = 1.25; c[path > .2] = 1.0; c[(wet > -.4) & (path < .1) & (road < .1)] = 400; c[cov == 13] = 400; br_ = np.zeros(c.shape, 'u1'); [cv2.polylines(br_, [np.int32(np.array(b['p']) / 2)], False, 1, 2) for b in json.load(open(f'{P}/web/world.json'))['bridges']]; c[br_ > 0] = 1.1; solid = cv2.dilate((cov == 13).astype('u1'), np.ones((3, 3), 'u1')) > 0; c[solid] = np.maximum(c[solid], 40)
for x, z in np.frombuffer(load(f'{P}/web/props.bin')[1].tobytes(), '<f4').reshape(-1, 4)[:, :2]: cv2.circle(c, (int(x / 2), int(z / 2)), 2, 90., -1)
K_ = np.argwhere(c <= 1.3) * 2. + 1; snap = lambda q: tuple(K_[np.argmin(np.hypot(K_[:, 1] - q[0], K_[:, 0] - q[1]))][::-1])
def way(a, b):
    s = (int(a[1] / 2), int(a[0] / 2)); g = (int(b[1] / 2), int(b[0] / 2)); best = {s: 0.}; came = {}; q = [(0., s)]
    while q:
        f, p = heapq.heappop(q)
        if p == g: break
        d0 = best[p]
        if f > d0 + np.hypot(p[0] - g[0], p[1] - g[1]) + 1e-3: continue
        for dy, dx, l in ((0, 1, 1), (1, 0, 1), (0, -1, 1), (-1, 0, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
            y, x = p[0] + dy, p[1] + dx
            if not (4 < y < D // 2 - 4 and 4 < x < W // 2 - 4): continue
            d = d0 + l * float(c[y, x])
            if d < best.get((y, x), 1e18): best[(y, x)] = d; came[(y, x)] = p; heapq.heappush(q, (d + np.hypot(y - g[0], x - g[1]), (y, x)))
    o = [g]
    while o[-1] != s: o.append(came[o[-1]])
    return [(x * 2 + 1., y * 2 + 1.) for y, x in o[::-1]]
R = []
for name, pts in json.load(open(f'{P}/rides.json')):
    pts = [snap(q) for q in pts]; L = []; [L.extend(way(a, b)[(1 if L else 0):]) for a, b in zip(pts, pts[1:])]; L = np.array(L); s = np.r_[0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]; t = np.arange(0, s[-1], 1.); q = np.c_[np.interp(t, s, L[:, 0]), np.interp(t, s, L[:, 1])]; k = np.exp(-np.arange(-9, 10) ** 2 / 24.); k /= k.sum(); q = np.c_[[np.convolve(np.pad(q[:, i], 9, 'edge'), k, 'valid') for i in (0, 1)]].T; q = q[::3].round(1); co = c[(q[:, 1] / 2).astype(int), (q[:, 0] / 2).astype(int)]; print(name, len(q) * 3, 'm; share off the ways', round(float((co > 3.1).mean()), 3), 'worst', [tuple(v) for v in q[co > 20][:4]]); R.append(dict(name=name, p=q.ravel().tolist()))
J = json.load(open(f'{P}/web/world.json')); J['extra']['rides'] = R; json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':'))
