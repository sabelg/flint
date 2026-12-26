"""Where to stand to see a landmark: on a street, a path or paving, sun on its face, nothing in the way. python spots.py PLACE name:x,z[,lo,hi] ..."""
import sys, json, math, struct, zlib, numpy as np
from scipy.spatial import cKDTree
P = sys.argv[1]; W, D = json.load(open(f'{P}/place.json'))['wide'], json.load(open(f'{P}/place.json'))['deep']
def un(f): b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; o = []; p = 4 + n * 8; [(o.append(np.frombuffer(zlib.decompress(b[p:p + struct.unpack_from('<I', b, 8 + i * 8)[0]]), 'u1')), globals().__setitem__('_p', 0)) and None for i in range(0)]; \
    q = p; out = []; \
    [out.append(None) for _ in range(n)]; \
    return b, n, p
def load(f):
    b, n, p = un(f); out = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; out.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    return out
N = load(f'{P}/web/near.bin'); m = [np.cumsum(N[k].reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063 for k in (0, 1, 2, 5)]; road, walk, path, wet = m; cov = N[4].reshape(D, W)
t = load(f'{P}/web/trees.bin'); tx = np.frombuffer(t[0].tobytes(), '<u2') / 65535 * W; tz = np.frombuffer(t[1].tobytes(), '<u2') / 65535 * D; th = t[2] / 6; big = th > 2.2; TX = np.c_[tx, tz][big]; TH = th[big]; TK = t[3][big] & 7; K = cKDTree(TX)
cars = np.frombuffer(load(f'{P}/web/props.bin')[1].tobytes(), '<f4').reshape(-1, 4); KC = cKDTree(cars[:, :2]); sun = np.array([math.sin(math.radians(222)), -math.cos(math.radians(222))])
for a in sys.argv[2:]:
    n, q = a.split(':'); q = [float(v) for v in q.split(',')]; T = np.array(q[:2]); lo, hi = (q[2:] + [20, 62])[:2] if len(q) > 2 else (20, 62); best = []
    for x in range(int(T[0] - hi), int(T[0] + hi) + 1, 2):
        for z in range(int(T[1] - hi), int(T[1] + hi) + 1, 2):
            p = np.array([x + .5, z + .5]); d = np.hypot(*(p - T))
            if not (lo < d < hi and 5 < x < W - 5 and 5 < z < D - 5) or cov[z, x] == 13 or wet[z, x] > -.5 or max(road[z, x], walk[z, x], path[z, x]) < .6: continue
            u = (T - p) / d; s = np.arange(1, d, 1.); L = p + u * s[:, None]; c = cov[np.clip(L[:, 1], 0, D - 1).astype(int), np.clip(L[:, 0], 0, W - 1).astype(int)] == 13
            wall = s[np.argmax(c)] if c.any() else d
            if wall < 14: continue
            nb = K.query_ball_point(p + u * wall * .5, wall * .5 + 6); cost = 0
            for i in nb:
                r = TX[i] - p; al = r @ u; ac = abs(r[0] * u[1] - r[1] * u[0]); rad = TH[i] * (.24 if TK[i] < 2 else .34)
                if np.hypot(*r) < rad + 2.5: cost += 5
                elif 0 < al < wall - 2 and ac < rad + .25 * al * .5: cost += 1.6 * min(1, 9 / al + .2)
            if len(KC.query_ball_point(p, 4.5)): cost += 4
            cost += .6 * len(KC.query_ball_point(p + u * 9, 5)); lit = (-u) @ sun; best.append((cost - 2.2 * lit + abs(wall - 32) * .03 - .5 * (road[z, x] > 1), x + .5, z + .5, round(math.degrees(math.atan2(u[0], -u[1]))) % 360, round(wall), round(float(lit), 2)))
    best.sort(); o = []
    for b in best:
        if all(math.hypot(b[1] - c[1], b[2] - c[2]) > 9 for c in o): o.append(b)
        if len(o) == 4: break
    print(n, [(round(b[0], 1), *b[1:]) for b in o])
