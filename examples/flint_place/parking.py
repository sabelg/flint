"""Downtown's parking as the air photo shows it, bay lines, stop bars and bike symbols. python parking.py PLACE (after things.py, mainroad.py, streetpaint.py)"""
import sys, os, json, math, struct, zlib, shutil, numpy as np, cv2, streetpaint as sp
from scipy.spatial import cKDTree
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D, U = C['wide'], C['deep'], C['unit']; r = np.random.default_rng(31); J = json.load(open(f'{P}/web/world.json')); more = J['extra']['more']; Q = json.load(open(f'{P}/streetpaint.json')); Z = np.load(f'{P}/raster.npz'); big = (D * 2, W * 2); road = np.unpackbits(Z['road'])[:big[0] * big[1]].reshape(big); T = json.load(open(f'{P}/town.json'))
def piece(name, x, z):
    best = None
    for q in Q:
        if q['name'] != name: continue
        A = np.array(q['a'], float); k = (A[:, 0] > 3840) & (A[:, 0] < 4560) & (A[:, 1] > 3180) & (A[:, 1] < 3790)
        if k.sum() < 12: continue
        A = A[k]; ew = abs(A[-1, 0] - A[0, 0]) > abs(A[-1, 1] - A[0, 1]); A = A if A[0, 0 if ew else 1] < A[-1, 0 if ew else 1] else A[::-1]; A = sp.smooth(A); d = math.hypot(A[0, 0] - x, A[0, 1] - z)
        if best is None or d < best[0]: best = (d, A)
    assert best and best[0] < 6, (name, x, z, best and best[0]); return best[1]
class Way:
    def __init__(s, A): s.A = A; s.S = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]; d = np.gradient(A, axis=0); s.d = d / np.hypot(*d.T)[:, None]
    def at(s, u, v): c = np.array([np.interp(u, s.S, s.A[:, k]) for k in (0, 1)]); d = np.array([np.interp(u, s.S, s.d[:, k]) for k in (0, 1)]); return c + np.array([-d[1], d[0]]) * v, d
    def kerb(s, u, sg):
        v = 3.
        while v < 13:
            q, _ = s.at(u, v * sg)
            if not road[int(q[1] * 2), int(q[0] * 2)]: break
            v += .1
        return v
WAY = {}; get = lambda n, xz: WAY.setdefault((n, xz), Way(piece(n, *map(float, xz.split())))); cars, M, X, zone, free = [], [], [], [], {}
svc = np.concatenate([np.c_[np.interp(k, s, p[:, 0]), np.interp(k, s, p[:, 1])] for l in T['lanes'] if l['kind'] in ('service', 'trail') and len(l['p']) > 1 for p in (np.array(l['p']),) for s in (np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))],) for k in (np.arange(0, s[-1] + .5, .8),)]); KS = cKDTree(svc)
b = open(f'{P}/props_base.bin' if os.path.exists(f'{P}/props_base.bin') else f'{P}/web/props.bin', 'rb').read()
if not os.path.exists(f'{P}/props_base.bin'): shutil.copy(f'{P}/web/props.bin', f'{P}/props_base.bin')
n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; o = 4 + n * 8; B = []
for _, c in H: B.append(zlib.decompress(b[o:o + c])); o += c
zeb = cKDTree(np.frombuffer(B[0], '<f4').reshape(-1, 4)[:, :2]); no = np.array([q[:3] for q in more.get('nocar', [])] + ([[float(v) for v in l.split()[:3]] for l in open(f'{P}/nocar.txt') if l.strip() and l[0] != '%'] if __import__('os').path.exists(f'{P}/nocar.txt') else [])); bays = 0; gone = {}
clear = lambda q, e: not len(no) or (np.hypot(no[:, 0] - q[0], no[:, 1] - q[1]) > no[:, 2] - 1.2 + e).all()
for ln in open(f'{P}/parking.txt'):
    if ln[0] in '#\n': continue
    q = [v.strip() for v in ln.split('|')]
    if q[0][0] == '*':
        w = get(q[0][1:], q[1])
        for u in map(float, q[2].split()):
            for v, f in ((-1.9, -1), (1.6, 1)): p, d = w.at(u, v); X.append(['BIKE', round(float(p[0]), 2), round(float(p[1]), 2), round(math.atan2(d[1] * f, d[0] * f), 3)])
        continue
    w = get(q[0], q[1]); a, e = map(float, q[2].split('-')); sg = -1 if q[3] == 'L' else 1; kind = q[4]; full = float(q[5]); zone.append((w, a, e, sg)); free.setdefault((q[0], q[1]), []).append((a, e, sg, kind))
    if kind == '-': continue
    step = 6.6 if kind == 'P' else 3.0; m = int((e - a) / step); K = np.array([w.kerb(a + (i + .5) * step, sg) for i in range(m)]); md = np.median(K)
    for i in range(m):
        u = a + (i + .5) * step; k = float(np.median(K[max(0, i - 1):i + 2])); p, d = w.at(u, sg * (k - (1.2 if kind == 'P' else 2.75))); kp, _ = w.at(u, sg * k); why = 'alley' if KS.query(kp)[0] < (4.2 if kind == 'P' else 3.) else 'crossing' if zeb.query(p)[0] < 4.6 else 'sign' if not clear(p, 0) else 'bulb' if k < md - .8 else 'narrow' if k < (3.6 if kind == 'P' else 5.4) else ''
        if why: gone[why] = gone.get(why, 0) + 1; continue
        bays += 1; nrm = np.array([-d[1], d[0]]) * sg; go = d * sg; h = go if kind == 'P' else (go if kind == 'S' else -go) * .5 + nrm * .866
        for s_ in ((-1, 1) if True else ()):
            c, _ = w.at(u + s_ * step / 2, sg * (k - .15)); t = c - (nrm * 2.2 if kind == 'P' else h * 4.7); M.append([0, .10, *[round(float(v), 2) for v in (*c, *t)]])
        if r.random() < full and zeb.query(p)[0] > 9.2: cars.append([round(float(p[0] + (r.random() - .5) * .3 * h[0]), 2), round(float(p[1] + (r.random() - .5) * .3 * h[1]), 2), round(math.atan2(h[1], h[0]) + (r.random() - .5) * .04, 3), int(r.integers(0, 256))])
seen = set(); M = [l for l in M if not (tuple(np.round(l[2:], 0)) in seen or seen.add(tuple(np.round(l[2:], 0))))]  # neighbours share a line
# the guessed cars on these pieces make way
CR = np.frombuffer(B[1], '<f4').reshape(-1, 4); keep = np.ones(len(CR), bool)
def on(w, a, e, sg, xz): t = cKDTree(w.A); dd, i = t.query(xz); v = ((xz - w.A[i]) * np.c_[-w.d[i, 1], w.d[i, 0]]).sum(1); return (dd < 13) & (v * sg > 0) & (w.S[i] > a - 9) & (w.S[i] < e + 9)
for z in zone: keep &= ~on(*z, CR[:, :2].astype(float))
B[1] = CR[keep].tobytes(); H = [(len(a), 0) for a in B]; c_ = [zlib.compress(a, 9) for a in B]; open(f'{P}/web/props.bin', 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', len(a), len(c)) for a, c in zip(B, c_)) + b''.join(c_))
# ---- stop bars where the photo shows one before a stop sign
PH = sp.Photo(); bars = 0; from pyproj import Transformer; TF = Transformer.from_crs(4326, C['crs'], always_xy=True)
st = [f for f in json.load(open(f'{P}/raw/city/stops.json'))['features'] if f.get('geometry')]; sx, sy = TF.transform([f['geometry']['x'] for f in st], [f['geometry']['y'] for f in st]); sp_ = np.c_[(np.array(sx) - C['x0']) * U, D - (np.array(sy) - C['y0']) * U]; ends = []
for q in Q:
    A = sp.smooth(np.array(q['a'], float)); ends.append((q, A, cKDTree(A)))
for p in sp_:
    if not (30 < p[0] < W - 30 and 30 < p[1] < D - 30): continue
    best = None
    for q, A, t in ends:
        d, i = t.query(p)
        if d > 11: continue
        dd = np.gradient(A, axis=0)[i]; dd /= np.hypot(*dd) + 1e-9; side = float((p - A[i]) @ np.array([-dd[1], dd[0]])); jn = min([abs(v - i * .5) for v in q['jn']] + [0 if False else 99])
        go = dd if side > 0 else -dd; ahead = [v - i * .5 for v in q['jn'] + [0, len(A) * .5] if (v - i * .5) * (1 if side > 0 else -1) > 1]
        if not ahead or min(map(abs, ahead)) > 24: continue
        if best is None or d < best[0]: best = (d, q, A, i, go, abs(side))
    if not best: continue
    d, q, A, i, go, sd = best; w = Way(A); u = i * .5; f = 1 if go @ w.d[i] > 0 else -1; hw = max(2.6, sd - 1.2); s0 = max(0, u - 12); a, b_ = int(s0 / .5), int(min(len(A), (u + 12) / .5)); 
    if b_ - a < 24: continue
    O, c, nn = PH.strip(A[a:b_], 13); g = O.astype('f4').min(-1); v0, v1 = (.9, min(hw, 4.4)) if f > 0 else (-min(hw, 4.4), -.9); R = sp.R; pr = np.median(g[int((v0 + 13) * R):int((v1 + 13) * R)], 0); pr = cv2.blur(pr[None], (3, 1))[0]; k = int(1. * R); e = pr - np.maximum(np.roll(pr, k), np.roll(pr, -k)); e[:k * 2] = e[-k * 2:] = -99; j = int(e.argmax())
    if e[j] < 32: continue
    uu = a * .5 + j / R; kb = min(w.kerb(uu, f), 6.2); x0, _ = w.at(uu, .35 * f); x1, _ = w.at(uu, (kb - .5 if kb < 5 else 4.6) * f); M.append([0, .55, *[round(float(v), 2) for v in (*x0, *x1)]]); bars += 1
# ---- how far the middle of the free roadway is from the middle of the street, block by block
sh = []
for (nm, xz), l in free.items():
    w = get(nm, xz); L = len(w.A) * .5; g = np.arange(0, L, 2.); f = {}
    for sg in (-1, 1):
        k = np.array([w.kerb(u, sg) for u in g]); k = np.array([np.median(k[max(0, i - 3):i + 4]) for i in range(len(k))]); room = np.full(len(g), np.nan)
        for a, e, s_, kind in l:
            if s_ == sg: m = (g >= a - 1) & (g <= e + 1); room[m] = (k - dict(P=2.25, S=5.25, X=5.25).get(kind, .5))[m]
        f[sg] = (room, k)
    v = np.zeros(len(g))
    for i in range(len(g)):
        a, b_ = f[-1][0][i], f[1][0][i]
        if np.isnan(a) and np.isnan(b_): continue
        a = min(f[-1][1][i] - .5, 6.5) if np.isnan(a) else a; b_ = min(f[1][1][i] - .5, 6.5) if np.isnan(b_) else b_; v[i] = np.clip((b_ - a) / 2, -2.3, 2.3)
    v = np.convolve(np.pad(v, 3, 'edge'), np.hanning(9)[1:-1] / np.hanning(9).sum(), 'valid'); sh.append([nm, np.round(w.A, 2).tolist(), g.tolist(), np.round(v, 2).tolist()])
json.dump(sh, open(f'{P}/shift.json', 'w')); from shiftlanes import Shift; SH = Shift(P); J['streets'] = [[n_, np.asarray(SH.line(n_, p_) if n_ in SH.W else p_).ravel().tolist()] for n_, p_ in J['streets']]; print('lanes moved', {q[0] + ' ' + str(round(q[1][0][0])): [min(q[3]), max(q[3])] for q in sh})
more['mark'] = more.get('mark', []) + M; more['sign2'] = more.get('sign2', []) + X; more['cars'] = more.get('cars', []) + cars; json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('downtown bays', bays, 'cars', len(cars), 'guessed cars gone', int((~keep).sum()), 'left out', gone, 'bike symbols', len(X), 'stop bars', bars, 'of', len(sp_))
