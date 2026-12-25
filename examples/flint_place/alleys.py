"""Behind the shops: garbage bins, compactors, cardboard and terrace umbrellas where the air photo shows them (alleys.txt), and on the walls along the alleys back doors, meters, kitchen ducts and lamps, thought up. python alleys.py PLACE (last, after details.py) -> extra.more"""
import sys, json, struct, zlib, math, numpy as np, town_io as tio
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; J = json.load(open(f'{P}/web/world.json')); M = J['extra']['more']
b_ = open(f'{P}/web/near.bin', 'rb').read(); n_ = struct.unpack_from('<I', b_)[0]; p_ = 4 + n_ * 8; o = []
for i in range(n_): c_ = struct.unpack_from('<I', b_, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b_[p_:p_ + c_]), 'u1')); p_ += c_
cov = o[4].reshape(D, W); road_ = np.cumsum(o[0].reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063
_, V, ii, pos, _, raw_ = tio.load(P) # the walls as they are drawn, as lines on the ground
sel = (pos[:, 0] > 3700) & (pos[:, 0] < 4750) & (pos[:, 2] > 3050) & (pos[:, 2] < 3900); S = []
for x, z, nx, nz, w, lo, hi, *_ in tio.walls(V, pos, sel):
    k = math.hypot(nx, nz); nx, nz = nx / k, nz / k; u = -nz * x + nx * z; S.append((nx, nz, nx * x + nz * z, u - w / 2, u + w / 2, lo, hi))
S = np.array(S); print('walls', len(S)); T = [l.split() for l in open(f'{P}/alleys.txt') if l.strip() and l[0] != '%']; R2 = lambda *a: [round(float(v), 2) for v in a]; r = np.random.default_rng(31)
lines = [np.array([[float(v) for v in l[1:3]], [float(v) for v in l[3:5]]]) for l in T if l[0] == 'line']; col = dict(g=0, y=1, b=2, r=3, w=4)
def hit(q, d, far=7., tall=0):
    """how far the first wall is from q in direction d, and which way it faces"""
    k = S[:, 0] * d[0] + S[:, 1] * d[1]; t = np.where(k < -.3, (S[:, 2] - S[:, 0] * q[0] - S[:, 1] * q[1]) / np.minimum(k, -.01), 99.); x, z = q[0] + d[0] * t, q[1] + d[1] * t; u = -S[:, 1] * x + S[:, 0] * z; good = (t > 0) & (t < far) & (u > S[:, 3] - .01) & (u < S[:, 4] + .01) & (S[:, 6] - S[:, 5] > tall)
    if not good.any(): return None
    i = np.where(good, t, 99).argmin(); return float(t[i]), S[i, :2], float(S[i, 6])
to_wall = lambda q, d, far=7.: (hit(q, d, far) or [None])[0]
def near_line(q):
    best = None
    for a, e in lines:
        d = (e - a) / np.hypot(*(e - a)); t = float(np.clip((q - a) @ d, 0, np.hypot(*(e - a)))); f = a + d * t; k = float(np.hypot(*(q - f)))
        if best is None or k < best[0]: best = (k, f, d)
    return best
# shop windows look at the streets: behind the houses there are plain walls. Only named shops near the end of an alley stay
keep, away = [], []
for s_ in J['signs']:
    q = np.array([s_[1], s_[3]]); n2 = np.array(s_[4:6]); bad = False
    for a, e in lines:
        L = np.hypot(*(e - a)); d = (e - a) / L; t = (q - a) @ d; v = a + d * t - q
        if -1 < t < L + 1 and np.hypot(*v) < 7.5 and n2 @ v / (np.hypot(*v) + 1e-9) > .8 and not (s_[0] and min(t, L - t) < 9): bad = True
    (away if bad else keep).append(s_)
spare = [i for i, s_ in enumerate(keep) if not s_[0]]; moved = 0; hang = [] # their names go to the nearest front on a street that has none
for s_ in sorted((s_ for s_ in away if s_[0]), key=lambda s_: s_[0]):
    c = sorted((math.hypot(keep[i][1] - s_[1], keep[i][3] - s_[3]), i) for i in spare)[:1]
    if c and c[0][0] < 22: i = c[0][1]; keep[i][0] = s_[0]; keep[i][7] = s_[7]; spare.remove(i); moved += 1
    else: hang.append(s_)
# the others hang out a small sign on the nearest wall that looks at a street or a mall
b_ = open(f'{P}/web/land.bin', 'rb').read(); n_ = struct.unpack_from('<I', b_)[0]; p_ = 4 + n_ * 8; o_ = []
for i in range(n_): c_ = struct.unpack_from('<I', b_, 8 + i * 8)[0]; o_.append(np.frombuffer(zlib.decompress(b_[p_:p_ + c_]), 'u1')); p_ += c_
d_ = (o_[0].astype('u4') | (o_[1].astype('u4') << 8)).reshape(D // 2, W // 2).astype('u2'); d_[:, 0] = np.cumsum(d_[:, 0], dtype='u2'); HZ = np.cumsum(d_, axis=1, dtype='u2') * J['scale'] + J['low']
def front(q, n2): # is there a street or a mall before it, and no alley?
    if any(cov[int(q[1] + n2[1] * t), int(q[0] + n2[0] * t)] == 13 for t in (1.5, 2.5, 4, 5.5, 7, 8.5)): return False
    for a, e in lines:
        L = np.hypot(*(e - a)); d = (e - a) / L; t = (q - a) @ d
        if -2 < t < L + 2 and np.hypot(*(a + d * t - q)) < 9: return False
    return max(road_[int(q[1] + n2[1] * t), int(q[0] + n2[0] * t)] for t in np.arange(2, 13, .5)) > .5 or cov[int(q[1] + n2[1] * 3), int(q[0] + n2[0] * 3)] == 14
C_ = [(np.array([nx * c + -nz * u, nz * c + nx * u]), np.array([nx, nz])) for nx, nz, c, u0, u1, lo, hi in S if hi - lo > 2.8 and u1 - u0 > 2 for u in np.arange(u0 + .8, u1 - .7, .6)] + [(np.array(f[:2]) + np.array([f[3], -f[2]]) * u, np.array(f[2:4]) / math.hypot(f[2], f[3])) for f in J['extra']['facades'] if f[4] > 2.5 for u in np.arange(-f[4] / 2 + .8, f[4] / 2 - .7, .6)]
CP = np.array([c[0] for c in C_]); lost_ = []
for s_ in hang:
    q0 = np.array([s_[1], s_[3]]); taken = np.array([[k[1], k[3]] for k in keep if k[9] or len(k) > 10 or True])
    for i in np.argsort(np.hypot(*(CP - q0).T))[:6000]:
        q, n2 = C_[i]
        if np.hypot(*(q - q0)) > 60: i = None; break
        if any(abs((q[0] - k[1]) * k[5] - (q[1] - k[3]) * k[4]) < k[6] / 2 - .35 and abs((q[0] - k[1]) * k[4] + (q[1] - k[3]) * k[5]) < 1.2 for k in keep if k[0] and not k[9] and abs(q[0] - k[1]) < 9 and abs(q[1] - k[3]) < 9): continue # not before another shop's name
        if not front(q, n2) or np.hypot(*(np.array([[k[1], k[3]] for k in keep if k[9]] or [[0, 0]]) - q).T).min() < 3.2: continue
        keep.append([s_[0], round(float(q[0]), 2), round(float(HZ[int(q[1] / 2), int(q[0] / 2)]), 2), round(float(q[1]), 2), round(float(n2[0]), 3), round(float(n2[1]), 3), 2., s_[7], s_[8], 1]); break
    else: i = None
    if i is None: lost_.append(s_[0])
print('small signs hung out', len(hang) - len(lost_), 'no place for', lost_)
J['signs'] = keep; st_ = V['q'][:, 0] & 63; side = (st_ < 2) & (np.abs(V['n'][:, 1]) < 30); V['n'][st_ < 2, 3] = 0; nn = V['n'][:, [0, 2]] / 127.; k_ = 0
for a, e in lines: # and the wall itself is told that it is a back wall
    L = np.hypot(*(e - a)); d = (e - a) / L; q = pos[:, [0, 2]] - a; t = q @ d; o_ = q - t[:, None] * d; h_ = np.hypot(*o_.T); b_ = side & (t > -14) & (t < L + 14) & (h_ < 9) & (h_ > 1) & (-(nn * o_).sum(1) / (h_ + 1e-9) > .9)
    V['n'][b_, 3] = 1; k_ += int(b_.sum())
tio.save(P, V, raw_); print('points of back walls', k_, 'names moved', moved)
print('shop fronts behind houses taken away', len(away), 'named', [s_[0] for s_ in away if s_[0]])
cars = np.array([c[:2] for c in M['cars']]); out = {k: [] for k in ('dump', 'comp', 'card', 'brolly', 'sun', 'meter', 'duct', 'alamp', 'bdoor')}; busy = []; lost = 0
for l in T:
    if l[0] in ('line', 'stalls'): continue
    q = np.array([float(l[1]), float(l[2])]); k = l[0]
    if k in ('brolly', 'sun'): out[k].append(R2(*q, math.radians(15.6) + (math.pi / 2 if k == 'sun' else 0), r.random())); continue
    _, f, d = near_line(q); nrm = q - f; nrm = nrm / (np.hypot(*nrm) + 1e-9); nrm = np.array([-d[1], d[0]]) * np.sign(np.array([-d[1], d[0]]) @ nrm); half = dict(dump=.72, comp=1.0, card=.6)[k]
    s = f + d * ((q - f) @ d); w = to_wall(s + nrm * .5, nrm, 9.); off = (q - s) @ nrm
    if w is not None and (off > w + .5 - half - .06 or (w + .5 - off) < 2.2): off = w + .5 - half - .06 # against the wall
    if off < 1.9 and k != 'comp': lost += 1; continue
    q = s + nrm * off
    if any(np.hypot(*(q - x)) < h + half + .25 for x, h in busy) and any(np.hypot(*(q - x)) < 1.75 for x, h in busy) or len(cars) and np.hypot(*(cars - q).T).min() < 2.6: lost += 1; continue
    a = math.atan2(-nrm[1], -nrm[0]); out[k].append(R2(*q, a + r.normal(0, .035), r.random()) + ([col[l[3]]] if len(l) > 3 else [])); busy.append((q, half))
import os
if os.path.exists(f'{P}/raw/city/v/waste.json'):  # and where the City's own count of garbage containers has one that the photo does not show
    c0 = len(out['dump']); bins = 0; have = [np.array(q[:2]) for q in M.get('bin', [])]
    for g in json.load(open(f'{P}/raw/city/v/waste.json')):
        q = np.array(g['p'][0][0][:2]); t, size = g['a'].get('CONTAINTYPE'), g['a'].get('CONTAINSIZE') or 0; big_ = t in ('D', 'C') or 1.5 <= size <= 10; half = .72 if big_ else .35
        if not (6 < q[0] < W - 6 and 6 < q[1] < D - 6): continue
        for r_ in np.arange(0, 4, .5):  # out of a wall
            z_ = [q + r_ * np.array([math.cos(v), math.sin(v)]) for v in np.arange(0, 6.28, .5)]; z_ = [v for v in z_ if cov[int(v[1]), int(v[0])] != 13]
            if z_: q = z_[0]; break
        else: continue
        w = [(hit(q, np.array([math.cos(v), math.sin(v)]), 4.), v) for v in np.arange(0, 6.28, .26)]; w = min(((h_[0], v, h_[1]) for h_, v in w if h_), default=None, key=lambda v: v[0])
        if w: q = q + np.array([math.cos(w[1]), math.sin(w[1])]) * (w[0] - half - .08); a = math.atan2(w[2][1], w[2][0])
        else: a = r.uniform(-3, 3)
        if any(np.hypot(*(q - x)) < h + half + (.9 if big_ else .1) for x, h in busy) or road_[int(q[1]), int(q[0])] > 2.4: lost += 1; continue
        busy.append((q, half))
        if big_: out['dump'].append(R2(*q, a + r.normal(0, .035), r.random()) + [2 if g['a'].get('WASTETYPE') == 'R' else 0])
        elif not have or min(np.hypot(*(q - x)) for x in have) > .8: M['bin'].append(R2(*q, a, r.random())); have.append(q); bins += 1
    print('containers from the City count: large', len(out['dump']) - c0, 'small', bins)
# the walls along the alleys, looked at every 40 cm
for a, e in lines:
    L = np.hypot(*(e - a)); d = (e - a) / L
    for sg in (-1, 1):
        nrm = np.array([-d[1], d[0]]) * sg; run = [(u, hit(a + d * u + nrm * .8, nrm, 5.5)) for u in np.arange(0, L, .4)]; next_ = r.uniform(1.5, 4)
        for i, (u, w) in enumerate(run):
            if u < next_ or w is None or w[0] < .9: continue
            A = [v for _, v in run[max(0, i - 3):i + 4]]
            if any(v is None for v in A) or max(v[0] for v in A) - min(v[0] for v in A) > .12 or w[1] @ nrm > -.97: continue # a flat piece of wall 2.4 m wide
            q = a + d * u + nrm * (.8 + w[0]); yaw = math.atan2(w[1][1], w[1][0]); k = r.choice(['bdoor', 'meter', 'duct', 'alamp'], p=[.38, .27, .15, .20]); free = all(np.hypot(*(q - x)) > h + 1.25 for x, h in busy)
            if k != 'alamp' and not free: k = 'alamp'
            out[k].append(R2(*q, yaw, r.random()))
            if k == 'bdoor': s_ = q + d * 1.05; out['alamp'].append(R2(*s_, yaw, r.random()))
            next_ = u + r.uniform(3.2, 7.5)
for l in T: # the painted spaces of car parks: stalls x z along-x along-z number line-x line-z colour
    if l[0] != 'stalls': continue
    x, z, dx, dz, n_, lx, lz, c_ = map(float, l[1:9])
    for i in range(int(n_) + 1): M['mark'].append([int(c_), .1, *[round(v, 2) for v in (x + dx * i, z + dz * i, x + dx * i + lx, z + dz * i + lz)]])
for f in J['extra']['facades']: # the front at Hopkins and Mill stopped 4 m short of its corner
    if P == 'aspen' and math.hypot(f[0] - 4080.7, f[1] - 3345.86) < .6 and f[4] < 15:
        w0, w1 = f[4], 20.1; t_ = (f[3], -f[2]); f[0] = round(f[0] + t_[0] * (w1 - w0) / 2, 3); f[1] = round(f[1] + t_[1] * (w1 - w0) / 2, 3); f[4] = w1
        for q in f[9]:
            if q[0] == 'b' and abs(q[3] - 14.963) < .01: q[3] = w1 + .07
            if q[0] == 'n' and abs(q[3] - 14.32) < .01: q[3] = w1 - .3
            if q[0] == 'm': q[3] = w1
        f[9][5:5] = [['w', 15.9, 4.96, 16.8, 6.817, 1, 2, 1908771, 0, 2435116], ['w', 15.5, .95, 17.9, 3.844, 3, 2, 1908771, 32, 0, .13, 8667706, 0]]
for k, v in out.items(): M[k] = v
json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('alleys', {k: len(v) for k, v in out.items()}, 'left out', lost)
