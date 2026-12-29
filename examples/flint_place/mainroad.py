"""Main Street's own paint, parking and parked cars, read block by block from the air photo and pulled onto the photographed line.
python mainroad.py PLACE [check] -> extra.more.mark (stripes), .sign2 (arrows, words), .cars (parked), extra.main (where the lanes are); 'check' also draws it over the photo.
Places are metres along the street (s, from its west end) and across it (v, south is plus)."""
import sys, json, os, math, numpy as np, cv2
from mainstrip import axis
P = sys.argv[1]; r = np.random.default_rng(82); A = axis(); S_ = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]; dA = np.gradient(A, axis=0); dA /= np.hypot(*dA.T)[:, None]
def at(s, v): c = np.array([np.interp(s, S_, A[:, 0]), np.interp(s, S_, A[:, 1])]); d = np.array([np.interp(s, S_, dA[:, 0]), np.interp(s, S_, dA[:, 1])]); return c + np.array([-d[1], d[0]]) * v
yaw = lambda s: math.atan2(np.interp(s, S_, dA[:, 1]), np.interp(s, S_, dA[:, 0]))
B = json.load(open(f'{P}/mainroad.json')); O = np.load('/tmp/main.npz')['O'].astype('f4') if os.path.exists('/tmp/main.npz') else None; cache = f'{P}/mainroad_fit.json'; FIT = json.load(open(cache)) if os.path.exists(cache) and O is None else {}
if O is not None:
    g_ = O.mean(-1); g_ = g_ - cv2.blur(g_, (1, 25)); y_ = (O[..., 2] + O[..., 1]) / 2 - O[..., 0]; y_ = y_ - cv2.blur(y_, (1, 41)); IM = [cv2.blur(g_, (25, 3)), cv2.blur(y_, (25, 3))]
def fit(kind, pts):
    """the rough line, moved onto the painted one wherever the photo shows it"""
    key = json.dumps([kind, pts])
    if O is None: return FIT.get(key, pts)
    p = np.array(pts, 'f8'); s = np.arange(p[0, 0], p[-1, 0] + 1e-6, 1.); s = np.r_[s, p[-1, 0]] if p[-1, 0] - s[-1] > .2 else s; v = np.interp(s, p[:, 0], p[:, 1]); I = IM[kind]; k = np.arange(-6, 7); o = np.full(len(s), np.nan)
    for i, (a, b) in enumerate(zip(s, v)):
        j = min(int(a * 10), I.shape[1] - 1); y0 = int(round((b + 15) * 10)); w = I[y0 + k, j] - np.abs(k) * .5
        if w.max() > (9 if kind else 16): o[i] = k[w.argmax()] / 10
    ok = np.isfinite(o); d = np.interp(s, s[ok], o[ok]) if ok.sum() > 3 else np.zeros(len(s)); n = min(9, len(s) // 2 * 2 - 1); d = np.array([np.median(d[max(0, i - n // 2):i + n // 2 + 1]) for i in range(len(s))]); d = np.convolve(np.pad(d, 2, 'edge'), np.ones(5) / 5, 'valid'); q = np.c_[s, v + d]
    straight = len(pts) == 2; q = np.c_[s, np.polyval(np.polyfit(s, q[:, 1], 1), s)] if straight else np.c_[s, np.convolve(np.pad(q[:, 1], 4, mode='reflect', reflect_type='odd'), np.hanning(11)[1:-1] / np.hanning(11).sum(), 'valid')]; out = q[::4 if straight else 2].tolist() + ([q[-1].tolist()] if (len(q) - 1) % (4 if straight else 2) else []); FIT[key] = [[round(a, 2), round(b, 2)] for a, b in out]; return FIT[key]
M, X, G = [], [], []; world = lambda q: [round(float(c), 2) for a, b in q for c in at(a, b)]
def stripe(kind, w, q): M.append([kind, w, *world(q)])
def dashes(s0, s1, v, period=12.19, long=3.05):
    key = f'd{s0},{s1},{v}'
    if O is not None:
        j = np.arange(int(s0 * 10), int(s1 * 10)); I = IM[0]; best = (-1, 0, v, period)
        for dv in np.arange(-.6, .61, .1):
            w = I[int(round((v + dv + 15) * 10)), j].clip(0, 40)
            for per in (12.19, 11.6, 11., 10.7, 10.4, 10.1, 9.8, 9.5):
                for f in np.arange(0, per, .25): t = ((j / 10 - s0 - f) % per) < long; e = w[t].mean() - w[~t].mean(); best = max(best, (e, s0 + f, v + dv, per))
        FIT[key] = [float(q_) for q_ in best]
    e, f, v, period = FIT.get(key, (0, s0, v, period)); a = f + math.ceil((s0 - f) / period) * period
    while a + long < s1: stripe(0, .10, [[a, v], [a + long, v]]); a += period
    return round(v, 1), round(e, 1), period
rep = []
for b in B['blocks']:
    s0, s1 = b['s']
    for l in b.get('white', []): stripe(0, .13, fit(0, l))
    for l in b.get('yellow', []): stripe(1, .10, fit(1, l))
    for l in b.get('dots', []): p = np.array(l); [stripe(0, .10, [[a, float(np.interp(a, p[:, 0], p[:, 1]))], [a + .75, float(np.interp(a + .75, p[:, 0], p[:, 1]))]]) for a in np.arange(p[0, 0], p[-1, 0] - .8, 2.05)]
    dv = [dashes(*l) for l in b.get('dash', [])]; rep.append((b['s'], dv))
    for s, v0, v1 in b.get('stop', []): stripe(0, .60, [[s, v0], [s, v1]])
    for k, s, v in b.get('arrow', []): X.append([k, *[round(float(c), 2) for c in at(s, v)], round(yaw(s) + (math.pi if k in 'WM' else 0), 3)])
    for s, v in b.get('bus', []): X += [['ONLY', *[round(float(c), 2) for c in at(s, v)], round(yaw(s) + math.pi, 3)], ['BUS', *[round(float(c), 2) for c in at(s + 5.2, v)], round(yaw(s) + math.pi, 3)]]
# ---- cars along the kerb: how far out the kerb is, from the baked road
Z = np.load(f'{P}/raster.npz'); C = json.load(open(f'{P}/place.json')); big = (C['deep'] * 2, C['wide'] * 2); road = np.unpackbits(Z['road'])[:big[0] * big[1]].reshape(big)
def kerb(s, sg):
    d = 5.
    while d < 16:
        q = at(s, d * sg)
        if not road[int(q[1] * 2), int(q[0] * 2)]: break
        d += .1
    return d
J = json.load(open(f'{P}/web/world.json')); more = J['extra']['more']; ap = [l for l in json.load(open(f'{P}/town.json'))['lanes'] if 'Main Street' not in l['name']]; al = np.concatenate([np.c_[np.interp(k, s, p[:, 0]), np.interp(k, s, p[:, 1])] for l in ap for p in (np.array(l['p']),) if len(p) > 1 for s in (np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))],) for k in (np.arange(0, s[-1] + .5, .8),)]); al = al[(al[:, 0] > 2900) & (al[:, 0] < 4600) & (al[:, 1] > 2800) & (al[:, 1] < 3500)]
no = [q[:3] for q in more.get('nocar', []) if len(q) > 2 and q[2] != 7.0]; near = lambda q, l, d: any(math.hypot(q[0] - e[0], q[1] - e[1]) < d for e in l); stop = [b for b in more.get('busstop', [])]; cars, tick, skip = [], [], {}
for side, s0, s1, fill in B['park']:
    n = int((s1 - s0) / 6.75); u = (s1 - s0) / n; ks = [kerb(s0 + (i + .5) * u, side) for i in range(n)]
    for i in range(n):
        s = s0 + (i + .5) * u; k = float(np.median(ks[max(0, i - 1):i + 2])); v = side * (k - 1.22); q = at(s, v); drive = any(np.hypot(*(al - at(s + e, side * (k + .5))).T).min() < 2.6 for e in (-1.6, 1.6)); why = 'drive' if drive else 'stop' if near(q, stop, 11) else 'narrow' if k < 8.3 else ''
        if why: skip[why] = skip.get(why, 0) + 1; continue
        for e in (-u / 2, u / 2): tick.append((round(s + e, 1), side, k))
        if r.random() < fill: cars.append([*[round(float(c), 2) for c in at(s + (r.random() - .5) * .7, v + (r.random() - .5) * .16)], round(yaw(s) + (0 if side > 0 else math.pi) + (r.random() - .5) * .03, 3), int(r.integers(0, 256))])
for s, side, k in sorted(set((a, b) for a, b, _ in tick)) and {(a, b): (a, b, k) for a, b, k in tick}.values(): stripe(0, .10, [[s, side * (k - .15)], [s - side * .0, side * (k - 2.35)]])
# the few cars that stood on Main Street before make way
old = [c for c in more.get('cars', []) if min(np.hypot(*(A - c[:2]).T)) > 14]; print('parked cars before', len(more.get('cars', [])), 'kept', len(old), 'new', len(cars), 'left out', skip)
more['cars'] = old + cars; more['mark'] = M; more['sign2'] = X; more['cone'] = [[round(float(c), 2) for c in at(s, v)] for s, v in B.get('cones', [])]; more['canopy'] = [[*[round(float(c), 1) for c in at(s, v)], round(yaw(s), 3), l, w, h] for s, v, l, w, h in B.get('canopy', [])]; J['extra']['main'] = dict(x=[round(float(at(130, 0)[0])), round(float(at(1500, 0)[0]))], e=B['lanes']['east'], w=B['lanes']['west'], p=[round(float(v), 1) for q in range(1000, len(A), 40) if S_[q] < 1480 for v in A[q]])
for n_, p_ in J['streets']:
    if 'Main Street' in n_:
        for i in range(0, len(p_), 2): k = int(np.argmin(np.hypot(*(A - p_[i:i + 2]).T))); p_[i:i + 2] = [round(float(q_), 1) for q_ in A[k]] if np.hypot(*(A[k] - p_[i:i + 2])) < 3 else p_[i:i + 2]
json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':'))
if O is not None: json.dump(FIT, open(cache, 'w'))
print('stripes', len(M), 'arrows and words', len(X)); [print(*q) for q in rep] if 'check' in sys.argv else 0
if 'check' in sys.argv and O is not None:
    I = np.uint8(O * .75); c = np.load('/tmp/main.npz')['c']; n = np.load('/tmp/main.npz')['n']
    def back(x, z): j = np.argmin((c[:, 0] - x) ** 2 + (c[:, 1] - z) ** 2); e = np.array([x, z]) - c[j]; return j, int(round((e @ n[j] + 15) * 10))
    for k, w, *p in M: q = [back(p[i], p[i + 1]) for i in range(0, len(p), 2)]; cv2.polylines(I, [np.int32(q)], False, (255, 0, 255) if k == 0 else (0, 255, 0), 1)
    for x, z, a, _ in cars: j, i = back(x, z); cv2.rectangle(I, (j - 23, i - 9), (j + 23, i + 9), (255, 255, 0), 1)
    for k, x, z, a in X: j, i = back(x, z); cv2.putText(I, k, (j - 4, i + 4), 0, .4, (0, 128, 255), 1)
    R = [np.pad(q, ((0, 0), (0, 1300 - q.shape[1]), (0, 0))) for k in range(0, I.shape[1], 1300) for q in (I[20:280, k:k + 1300],)]; [cv2.imwrite(f'build/look/mstrip{i // 5}.jpg', np.concatenate(R[i:i + 5]), [1, 90]) for i in range(0, len(R), 5)]
