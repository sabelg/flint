"""Signs stand at the curb, not in the street; a street's middle line keeps clear of houses. python curbside.py PLACE. After parkthings.py.
The City's sign points are some metres off in places, or older than the curb. A sign in the road goes to the nearest free ground; one with none within 9 m is left out."""
import sys, json, struct, zlib, numpy as np
from scipy import ndimage as nd
P = sys.argv[1]; F = f'{P}/web/world.json'; J = json.load(open(F)); W, D = J['wide'], J['deep']; E = J['extra']
b = open(f'{P}/web/near.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; L = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; L.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
sd = np.cumsum(L[0].reshape(D, W), 1, dtype='u1').astype('f4') * .063 - 8.06; cov = L[4].reshape(D, W); free = (sd < -.35) & (cov != 13); dist, (iz, ix) = nd.distance_transform_edt(~free, return_indices=True)
at = lambda x, z: float(nd.map_coordinates(sd, [[z - .5], [x - .5]], order=1, mode='nearest')[0])
def curb(q, i, j, taken, most=9.):
    x, z = q[i], q[j]
    if not (1 < x < W - 1 and 1 < z < D - 1) or at(x, z) <= .15: taken.append((x, z)); return q
    a, c = int(z), int(x)
    if dist[a, c] > most: return None
    x1, z1 = ix[a, c] + .5, iz[a, c] + .5; q = list(q)
    for k in range(6):  # two signs never in one place
        if all((x1 - t[0]) ** 2 + (z1 - t[1]) ** 2 > .5 for t in taken[-400:]): break
        d = np.array([x1 - x, z1 - z]); d /= max(np.hypot(*d), .1); t = np.array([-d[1], d[0]]) * (.9 if k % 2 else -.9) * (k // 2 + 1)
        if free[int(np.clip(z1 + t[1], 0, D - 1)), int(np.clip(x1 + t[0], 0, W - 1))]: x1, z1 = x1 + t[0], z1 + t[1]; break
    q[i], q[j] = round(float(x1), 2), round(float(z1), 2); taken.append((x1, z1)); return q
say = {}
for k, L_, i, j in (('stop signs', E['stops'], 0, 1), ('speed signs', E['speeds'], 0, 1), ('name posts', E['sname']['p'], 0, 1), ('park things', (E.get('pk') or {}).get('o', []), 1, 2)):
    if not isinstance(L_, list) or not L_: continue
    if k == 'park things': todo = [q for q in L_]
    t = []; o = [curb(q, i, j, t) for q in L_]; mv = sum(a is not None and a is not b_ for a, b_ in zip(o, L_)); say[k] = (len(L_), 'moved', mv, 'left out', sum(a is None for a in o))
    if k == 'name posts': keep = [m for m, a in enumerate(o) if a is not None]; E['sname']['_'] = 0; del E['sname']['_']; L_[:] = [a if a is not None else b_ for a, b_ in zip(o, L_)]
    else: L_[:] = [a for a in o if a is not None]
house, (hz, hx) = nd.distance_transform_edt(cov != 13, return_indices=True); mv = 0
for name, l in J['streets']:
    q = np.array(l, float).reshape(-1, 2); ch = False; new = [q[0]]
    for a, c in zip(q[:-1], q[1:]):  # look every 4 m, so that a long straight piece can bend around a corner
        m = max(1, int(np.hypot(*(c - a)) / 4)); pts = [a + (c - a) * t / m for t in range(1, m + 1)]; near = [1 < v[0] < W - 1 and 1 < v[1] < D - 1 and house[int(v[1]), int(v[0])] < 2.6 for v in pts]
        if not any(near): new.append(c); continue
        for v, k in zip(pts, near):
            if k and at(*v) > .5:
                for _ in range(8):
                    z_, x_ = int(v[1]), int(v[0])
                    if house[z_, x_] >= 2.9: break
                    d = np.array([x_ - hx[z_, x_], z_ - hz[z_, x_]], float)
                    if not d.any(): break
                    w = v + d / np.hypot(*d) * .5
                    if at(*w) < 1.1: break
                    v = w; ch = True
            new.append(v)
    if ch: l[:] = [round(float(v), 1) for r in new for v in r]; mv += 1
print('at the curb', say, 'street lines moved off a house', mv); json.dump(J, open(F, 'w'), separators=(',', ':'))
