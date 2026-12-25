"""Signs with the names of the trails where they meet, boards with a map at the trailheads, benches with a view, log steps and water bars where it is steep, a post for the dogs.
python trails.py PLACE -> extra.trail and more signs in extra.sname in world.json. Last step, after season.py."""
import sys, json, struct, zlib, math, numpy as np
from scipy.spatial import cKDTree
P = sys.argv[1]; F = f'{P}/web/world.json'; W = json.load(open(F)); w, d = W['wide'], W['deep']; X = W['extra']; r = np.random.default_rng(8)
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    return o
N = load(f'{P}/web/near.bin'); road, walk, path, wat = [np.cumsum(N[k].reshape(d, w), 1, dtype='u1').astype('f4') * .063 - 8.06 for k in (0, 1, 2, 5)]; cov = N[4].reshape(d, w)
o = load(f'{P}/web/land.bin'); z_ = (o[0].astype('u4') | (o[1].astype('u4') << 8)).reshape(d // 2, w // 2).astype('u2'); z_[:, 0] = np.cumsum(z_[:, 0], dtype='u2'); H = np.cumsum(z_, axis=1, dtype='u2') * W['scale']
at = lambda a, q: float(a[int(np.clip(q[1], 0, d - 1)), int(np.clip(q[0], 0, w - 1))]); hz = lambda q: float(H[int(np.clip(q[1] / 2, 0, d // 2 - 1)), int(np.clip(q[0] / 2, 0, w // 2 - 1))]); ins = lambda q, e=12: e < q[0] < w - e and e < q[1] < d - e
FIX = {'Cemetary Lane Trail': 'Cemetery Lane Trail', 'Mollie Gibston Trail': 'Mollie Gibson Trail', 'High School Trail;Marolt': 'High School Trail', 'Ute Ave Trail': 'Ute Avenue Trail'}
T = []  # every trail as points two metres apart
for n, p in W['streets']:
    if not n.strip(): continue
    q = np.reshape(p, (-1, 2)); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if s[-1] < 6: continue
    t = np.arange(0, s[-1] + .1, 2.); T.append((FIX.get(n, n), np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1), any(k in n for k in ('Trail', 'Path')) and 'Bike' not in n))
A = np.concatenate([q for _, q, _ in T]); own = np.concatenate([np.full(len(q), i) for i, (_, q, _) in enumerate(T)]); K = cKDTree(A); S = X['sname']; texts = S['t']; S['p'] = [p for p in S['p'] if p[6] < 2]
def idx(s): return texts.index(s) if s in texts else (texts.append(s) or len(texts) - 1)
def clear(q, e=.35): return ins(q) and max(at(road, q), at(walk, q), at(path, q)) < -e and at(wat, q) < -1.2 and at(cov, q) != 13
used, board, bench, step, bag, seen = [], [], [], [], [], {}
def beside(q, v, lo=.7, hi=3.6):  # the first free spot next to the way, to the right and to the left
    for e in np.arange(lo, hi, .3):
        for s in (1, -1):
            g = q + np.array([-v[1], v[0]]) * s * e
            if clear(g): return g, s
    return None, 0
for i, (n, q, trail) in enumerate(T):
    if not trail or len(q) < 14: continue
    for e, v in ((0, q[6] - q[0]), (len(q) - 1, q[-7] - q[-1])):  # where it begins or ends at another way: a sign, and a board at a street
        a = q[e]
        if not ins(a) or any(np.hypot(*(a - u)) < 45 for u in used): continue
        j = {own[k] for k in K.query_ball_point(a, 9)} - {i}; o_ = sorted({T[k][0] for k in j if T[k][0] != n}); v = v / max(np.hypot(*v), .01); m = a + v * 5; g, s = beside(m, v)
        if g is None: continue
        used.append(a); u = [k for k in j if T[k][0] == (o_[0] if o_ else '')]; b = -1; yb = 0.
        if u and T[u[0]][2]: c = T[u[0]][1]; k = int(np.argmin(np.hypot(*(c - a).T))); f = c[min(k + 5, len(c) - 1)] - c[max(k - 5, 0)]; b = idx('|' + o_[0]); yb = math.atan2(f[1], f[0])
        S['p'].append([round(float(g[0]), 1), round(float(g[1]), 1), round(math.atan2(v[1], v[0]), 2), idx('|' + n), round(yb, 2), b, 2])
        if u and not T[u[0]][2] and len(q) > 90:
            h = m + v * 5; g2, s2 = beside(h, v, 1.5, 4.5)
            if g2 is not None: board.append([round(float(g2[0]), 1), round(float(g2[1]), 1), round(math.atan2(-v[0] * s2, v[1] * s2) if False else math.atan2(h[1] - g2[1], h[0] - g2[0]), 2), round(float(r.random()), 2)])
        if u and not T[u[0]][2]:
            g3, _ = beside(m + v * 9, v, .9, 3.)
            if g3 is not None: bag.append([round(float(g3[0]), 1), round(float(g3[1]), 1), round(math.atan2(-v[1], -v[0]), 2), .5])
    last = -1e9; bar = 0
    for k in range(4, len(q) - 5):
        a = q[k]
        if not ins(a) or k and np.hypot(*(a - q[k - 1])) < .5: continue
        v = q[k + 3] - q[k - 3]; L = np.hypot(*v)
        if L < 3: continue
        v /= L; sl = (hz(a + v * 5) - hz(a - v * 5)) / 10; dirt = at(path, a) > .3 and max(at(road, a), at(walk, a)) < -1; nn = np.array([-v[1], v[0]]); side = (hz(a + nn * 9) - hz(a - nn * 9)) / 18
        if dirt:
            bar += 2
            if abs(sl) > .24 or abs(sl) > .11 and bar > 13:
                for f in ((0., 1.) if abs(sl) > .24 else (0.,)): c = a + v * f; up = math.atan2(v[1], v[0]) + (0 if sl > 0 else math.pi) + (.0 if abs(sl) > .24 else .5); step.append([round(float(c[0]), 1), round(float(c[1]), 1), round(up, 2), round(float(r.random()), 2)])
                bar = 0
        if abs(side) > .13 and k * 2 - last > 420 and at(path, a) + at(walk, a) > -9:  # a view over the valley: a seat on the uphill side
            g = a + nn * np.sign(side) * (max(at(path, a), at(walk, a), 0) + 1.1)
            if clear(g, .5) and not any(np.hypot(*(g - np.array(e[:2]))) < 180 for e in bench): bench.append([round(float(g[0]), 1), round(float(g[1]), 1), round(math.atan2(v[1], v[0]), 2), round(float(r.random()), 2)]); last = k * 2
# on top of the mountain: fingers that point the true way
sx, sz = 3998.5, 7588.
for t, n, a in (('11,212 ft', 'Aspen Mountain', None), ('', 'Maroon Bells', math.atan2(8.86, -14.55)), ('', 'Independence Pass', math.atan2(4.65, 22.1)), ('', 'Aspen', math.atan2(-1, .06))): seen[n] = (idx(f'{t}|{n}'), a)
S['p'] += [[sx, sz, 1.57, seen['Aspen Mountain'][0], 0, -1, 2], [3951.5, 7611.5, round(seen['Maroon Bells'][1], 2), seen['Maroon Bells'][0], round(seen['Independence Pass'][1], 2), seen['Independence Pass'][0], 2], [4012., 7583., round(seen['Aspen'][1], 2), seen['Aspen'][0], 0, -1, 2]]
X['trail'] = dict(tboard=board, lbench=bench, tstep=step[:2600], bagpost=bag); json.dump(W, open(F, 'w'), separators=(',', ':'), ensure_ascii=False); print('trail signs', len(used), 'boards', len(board), 'benches', len(bench), 'log steps', len(step), 'dog posts', len(bag), 'names', len(texts))
