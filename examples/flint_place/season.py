"""Where summer happens: python season.py PLACE -> extra.season in world.json: the river downstream (rafts, fishermen), the dancing fountain, the lawn of the Music Tent, a run for the torches. After winter.py."""
import sys, json, struct, zlib, math, numpy as np
from pyproj import Transformer
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = f'{P}/web/world.json'; W = json.load(open(F)); u = C['unit']; w, d = W['wide'], W['deep']; tr = Transformer.from_crs(4326, C['crs'], always_xy=True)
def xy(lo, la): X, Y = tr.transform(lo, la); return (np.asarray(X) - C['x0']) * u, C['deep'] - (np.asarray(Y) - C['y0']) * u
b = open(f'{P}/web/near.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; B = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; B.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
wat = np.cumsum(B[5].reshape(d, w), 1, dtype='u1').astype('f4') * .063 - 8.06; road = np.cumsum(B[0].reshape(d, w), 1, dtype='u1').astype('f4') * .063 - 8.06; cov = B[4].reshape(d, w)
J = json.load(open(f'{P}/raw/osm.json'))['elements']; R = [e for e in J if (e.get('tags') or {}).get('waterway') == 'river' and 'Roaring Fork' in (e['tags'].get('name') or '') and e.get('geometry')]
L = [np.stack(xy(np.array([g['lon'] for g in e['geometry']]), np.array([g['lat'] for g in e['geometry']])), 1) for e in R]; go = True
while go:
    go = False
    for i in range(len(L)):
        for j in range(len(L)):
            if i != j and np.hypot(*(L[i][-1] - L[j][0])) < 3: L[i] = np.r_[L[i], L[j][1:]]; L.pop(j); go = True; break
        if go: break
L = max(L, key=lambda q: np.hypot(*np.diff(q, axis=0).T).sum()); s = np.r_[0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]; t = np.arange(0, s[-1], 6.); q = np.stack([np.interp(t, s, L[:, k]) for k in (0, 1)], 1); q = q[(q[:, 0] > 12) & (q[:, 0] < w - 12) & (q[:, 1] > 12) & (q[:, 1] < d - 12)]
at = lambda a, x, z: a[int(np.clip(z, 0, d - 1)), int(np.clip(x, 0, w - 1))]
for _ in range(2):  # into the middle of the water
    for i in range(1, len(q) - 1):
        v = q[i + 1] - q[i - 1]; v = v / max(np.hypot(*v), 1e-6); o = np.arange(-7, 7.1, 1); m = q[i] + o[:, None] * np.array([-v[1], v[0]]); k = np.array([at(wat, *e) - .08 * abs(a) for e, a in zip(m, o)]); q[i] = m[k.argmax()]
    q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
wet = np.array([at(wat, *e) for e in q]); fish = []
for i in range(6, len(q) - 6, 9):
    v = q[i + 1] - q[i - 1]; v /= np.hypot(*v)
    for sd in (1, -1):
        nn = np.array([-v[1], v[0]]) * sd
        for r in np.arange(1.5, 14, .5):
            e = q[i] + nn * r
            if at(wat, *e) < -.2 and at(wat, *e) > -1.6 and at(road, *e) < -3 and at(cov, *e) != 13: fish.append([round(float(e[0]), 1), round(float(e[1]), 1), round(math.atan2(-nn[1], -nn[0]), 2)]); break
M = W['extra']['more']; W['extra']['season'] = dict(river=[round(float(c), 1) for c in q.ravel()], fish=fish, dance=[e[:3] for e in M.get('dance', [])], jet=[e[:2] for e in M.get('jet', [])], tent=[3404, 2274])
json.dump(W, open(F, 'w'), separators=(',', ':'), ensure_ascii=False); print('river', len(q), 'points', round(len(q) * 6), 'm, on water', round(float((wet > .3).mean()), 2), 'fishing places', len(fish), 'dance', W['extra']['season']['dance'], 'jets', W['extra']['season']['jet'][:6], 'runs', len(W['extra'].get('runs') or []), [[round(v) for v in r[:2] + r[-2:]] for r in (W['extra'].get('runs') or [])][:40])
