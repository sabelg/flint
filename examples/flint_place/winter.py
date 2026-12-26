"""Life in winter, thought up: smoke over some chimneys, snowmen in gardens by the street. python winter.py PLACE (after alleys.py) -> extra.more.smoke, .snowman"""
import sys, os, json, struct, zlib, math, numpy as np, town_io as t
P = sys.argv[1]; W, V, ii, pos, _, b = t.load(P); w, d = W['wide'], W['deep']; r = np.random.default_rng(24); M = W['extra']['more']; R2 = lambda *a: [round(float(v), 2) for v in a]
L = [q for q in t.walls(V, pos, np.ones(len(V), bool)) if .35 < q[4] < 1.35 and 1.7 < q[6] - q[5] < 3.6]; g = {}
for q in L: g.setdefault((round(q[0] / 1.6), round(q[1] / 1.6), round(q[6])), []).append(q)
C = [(np.mean([q[0] for q in v]), np.mean([q[1] for q in v]), max(q[6] for q in v)) for v in g.values() if len(v) >= 2 and len({(round(q[2]), round(q[3])) for q in v}) >= 2]
K = []
for c in C:
    if all(math.hypot(c[0] - k[0], c[1] - k[1]) > 4 for k in K[-400:]): K.append(c)
M['smoke'] = [[*R2(x, z), round(float(y) - W['low'], 2), round(float(r.random()), 2)] for x, z, y in K if r.random() < .55]
o = []; B = open(f'{P}/web/near.bin', 'rb').read(); n = struct.unpack_from('<I', B)[0]; p = 4 + n * 8
for i in range(n): c = struct.unpack_from('<I', B, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(B[p:p + c]), 'u1')); p += c
sd = [np.cumsum(o[k].reshape(d, w), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063 for k in (0, 1, 2)]; cov = o[4].reshape(d, w); S = []
z, x = np.nonzero((cov == 1) & (sd[0] < -4) & (sd[0] > -7.9) & (sd[1] < -1.2) & (sd[2] < -1.5)); i = r.permutation(len(x)); T = open(f'{P}/web/trees.bin', 'rb').read(); n = struct.unpack_from('<I', T)[0]; p = 4 + n * 8; e = []
for k in range(n): c = struct.unpack_from('<I', T, 8 + k * 8)[0]; e.append(zlib.decompress(T[p:p + c])); p += c
from scipy.spatial import cKDTree
KT = cKDTree(np.c_[np.frombuffer(e[0], '<u2') / 65535 * w, np.frombuffer(e[1], '<u2') / 65535 * d])
for k in i:
    a, c = x[k] + .5, z[k] + .5
    if KT.query((a, c))[0] < 3.6 or (cov[max(0, z[k] - 3):z[k] + 4, max(0, x[k] - 3):x[k] + 4] == 13).any() or any(math.hypot(a - q[0], c - q[1]) < 70 for q in S): continue
    q0 = (sd[0][min(d - 1, z[k] + 1), x[k]] - sd[0][z[k] - 1, x[k]], sd[0][z[k], min(w - 1, x[k] + 1)] - sd[0][z[k], x[k] - 1]); S.append(R2(a, c, math.atan2(q0[0], q0[1]), r.random()))
    if len(S) > 260: break
M['snowman'] = S
if P == 'aspen': M['rink'] = [[4036.8, 3630.4, .2723, 37, 18.5]] # the outdoor rink on Durant, measured in the County's 2025 air photo
if os.path.exists(f'{P}/lotedges.txt'):  # ploughed snow heaped up beside the parking lots, never in a way
    D_ = lambda k: np.cumsum(o[k].reshape(d, w), axis=1, dtype='u1').astype('f4') * .063 - 8.06; rd, wk = D_(0), D_(1); cv_ = o[4].reshape(d, w); K_ = np.array([q[:2] for q in M['cars']]); M['heap'] = []
    for l in open(f'{P}/lotedges.txt'):
        if l[0] == '%': continue
        p_ = np.reshape([float(v) for v in l.split()], (-1, 2)); s_ = 1 if sum((b_[0] - a_[0]) * (b_[1] + a_[1]) for a_, b_ in zip(p_, np.roll(p_, -1, 0))) > 0 else -1
        for a_, b_ in zip(p_, np.roll(p_, -1, 0)):
            L_ = math.hypot(*(b_ - a_))
            if L_ < 5: continue
            u_ = (b_ - a_) / L_
            for t_ in np.arange(4 + r.random() * 6, L_ - 3, 11.):
                x, z = a_ + u_ * t_ + np.array([-u_[1], u_[0]]) * s_ * 1.7; i, j = int(z), int(x)
                if r.random() < .62 and 0 < i < d and 0 < j < w and rd[i, j] < -.6 and wk[i, j] < -.4 and cv_[i, j] != 13 and np.hypot(*(K_ - (x, z)).T).min() > 3.4: M['heap'].append(R2(x, z, math.atan2(u_[1], u_[0]), r.random()))
    print('snow heaps', len(M['heap']))
if os.path.exists(f'{P}/lotlines.txt'):  # white lines of the parking lots
    M['mark'] += [[0, .1, *map(float, l.split())] for l in open(f'{P}/lotlines.txt') if l[0] != '%']
big = []
for q in sorted([q for q in M['court'] if q[5] == 2], key=lambda q: -q[3] * q[4]):  # the map stacks small practice pitches on big ones: keep the biggest
    if all(math.hypot(q[0] - b_[0], q[1] - b_[1]) > (q[3] + b_[3]) * .42 for b_ in big): big.append(q)
M['court'] = [q for q in M['court'] if q[5] != 2 or q in big]
if os.path.exists(f'{P}/bluecourts.txt'):  # tennis courts: green all over unless they are blue in the air photo
    J_ = [tuple(map(float, l.split())) for l in open(f'{P}/bluecourts.txt') if l[0] != '%']
    for q in M['court']:
        if q[5] == 0 and not any(math.hypot(q[0] - x, q[1] - z) < 4 for x, z in J_): q[6:] = [1]
if os.path.exists(f'{P}/more.txt'):  # terraces and squares, seen in the air photo
    for l in open(f'{P}/more.txt'):
        if l[0] != '%': q = l.split(); v = [float(v) for v in q[1:4]] + ([.5, 1] if q[4] == 'red' else [float(v) for v in q[4:]]); L_ = M.setdefault(q[0], []); L_ += [v] * (v not in L_)
json.dump(W, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('chimneys', len(K), 'smoking', len(M['smoke']), 'snowmen', len(S), M['smoke'][:2])
