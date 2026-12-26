"""Street trees back in their pits and strips: the full build takes every plant off the ways, also the city's own trees that stand beside or in a pavement.
python streettrees.py PLACE -> web/trees.bin and the count in world.json (keeps the first trees.bin as PLACE/trees_base.bin)"""
import sys, os, re, json, struct, zlib, shutil, numpy as np, cv2
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from pyproj import Transformer
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D, U = C['wide'], C['deep'], C['unit']; F = f'{P}/web/trees.bin'; O = f'{P}/trees_base.bin'
if not os.path.exists(O): shutil.copy(F, O)
b = open(O, 'rb').read(); n = struct.unpack_from('<I', b)[0]; o = 4 + n * 8; B = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; B.append(zlib.decompress(b[o:o + c])); o += c
x, z = (np.frombuffer(B[i], '<u2') for i in (0, 1)); h, k = (np.frombuffer(B[i], 'u1') for i in (2, 3)); X = np.c_[x / 65535 * W, z / 65535 * D]
src = open('bake_town.py').read(); KD = eval(re.search(r'KD = (dict\(.*?\));', src).group(1)); f = [q for q in json.load(open(f'{P}/raw/city/trees.json'))['features'] if q['attributes']['STATUS'] == 'Alive' and q.get('geometry')]
TF = Transformer.from_crs(4326, C['crs'], always_xy=True); a, e = TF.transform([q['geometry']['x'] for q in f], [q['geometry']['y'] for q in f]); cp = np.c_[(np.array(a) - C['x0']) * U, D - (np.array(e) - C['y0']) * U]; kd = np.array([KD.get(q['attributes']['SPECIES_CO'], 3) for q in f]); dbh = np.array([float(q['attributes']['DBH_EXACT'] or 0) for q in f])
Z = np.load(f'{P}/raster.npz'); big = (D * 2, W * 2); un = lambda q: np.unpackbits(Z[q])[:big[0] * big[1]].reshape(big); road = un('road'); T = json.load(open(f'{P}/town.json')); bl = np.zeros(big, 'u1'); [cv2.fillPoly(bl, [np.int32(np.round(np.asarray(r) * 32)) for r in q['o'] if len(r) > 2], 1, cv2.LINE_8, 4) for q in T['buildings']]
if os.path.exists(f'{P}/cityfoot.npy'): bl = np.maximum(bl, np.load(f'{P}/cityfoot.npy'))
ok = (cp[:, 0] > 3) & (cp[:, 1] > 3) & (cp[:, 0] < W - 3) & (cp[:, 1] < D - 3); cp, kd, dbh = cp[ok], kd[ok], dbh[ok]; H = Z['H']
low = (k & 7) < 5; dd = cKDTree(X[low]).query(cp)[0]; miss = dd > 1.6; cp, kd, dbh = cp[miss], kd[miss], dbh[miss]; n0 = len(cp)
at = lambda p: (np.clip((p[:, 1] * 2).astype(int), 0, big[0] - 1), np.clip((p[:, 0] * 2).astype(int), 0, big[1] - 1))
bn = open(f'{P}/web/near.bin', 'rb').read(); nn_ = struct.unpack_from('<I', bn)[0]; pn = 4 + nn_ * 8; NB = []  # the ground as the City draws it today: asphalt, trails, water, houses
for i_ in range(nn_): c_ = struct.unpack_from('<I', bn, 8 + i_ * 8)[0]; NB.append(np.frombuffer(zlib.decompress(bn[pn:pn + c_]), 'u1')); pn += c_
rs, ps, ws = [np.cumsum(NB[i_].reshape(D, W), 1, dtype='u1').astype('f4') * .063 - 8.06 for i_ in (0, 2, 5)]; hs = cv2.distanceTransform(np.uint8(NB[4].reshape(D, W) != 13), cv2.DIST_L2, 5); m1 = lambda a, p: nd.map_coordinates(a, [p[:, 1] - .5, p[:, 0] - .5], order=1, mode='nearest'); gz_, gx_ = np.gradient(rs)
for _ in range(3):  # a trunk stands a little behind the kerb
    q = m1(rs, cp); g_ = np.c_[m1(gx_, cp), m1(gz_, cp)]; g_ /= np.maximum(np.hypot(*g_.T), .2)[:, None]; cp = cp - g_ * np.where((q > -.6) & (q < 1.8), q + .6, 0)[:, None]
ok = (m1(rs, cp) < -.35) & (m1(hs, cp) > 1.1) & (m1(ps, cp) < -.3) & (m1(ws, cp) < .1)
J = json.load(open(f'{P}/web/world.json')); zb = zlib.decompress((lambda b_: b_[4 + struct.unpack_from('<I', b_)[0] * 8:][:struct.unpack_from('<I', b_, 8)[0]])(open(f'{P}/web/props.bin', 'rb').read())); zb = np.frombuffer(zb, '<f4').reshape(-1, 4); ok &= cKDTree(zb[:, :2]).query(cp)[0] > 2.2
_, ii = np.unique(np.round(cp / .9), axis=0, return_index=True); one = np.zeros(len(cp), bool); one[ii] = True; ok &= one; cp, kd, dbh = cp[ok], kd[ok], dbh[ok]
hm = nd.maximum_filter(np.where(bl > 0, 0, H), 5)[at(cp)]; hh = np.where(hm > 2, hm, np.clip(2.5 + dbh * .55, 2.5, 16)); hh = np.where(kd >= 16, np.minimum(hh, 6.5), hh); hh = np.where((kd & 7) >= 5, np.minimum(hh, 3.2), hh); hh = np.minimum(hh, np.where((kd & 7) < 2, 33., np.where(kd == 4, 27., 21.)))
X = np.r_[X, cp]; x = np.uint16(np.round(X[:, 0] / W * 65535)); z = np.uint16(np.round(X[:, 1] / D * 65535)); h = np.r_[h, np.uint8(np.clip(np.round(hh * 6), 1, 255))]; k = np.r_[k, np.uint8(kd)]
fix = [l for g in ('treefix.txt', 'towntrees.txt') if os.path.exists(f'{P}/{g}') for l in open(f'{P}/{g}')]
if fix:  # x z height: trees that are smaller today than in the old count, or gone
    h = h.copy(); k = k.copy(); keep = np.ones(len(X), bool)
    for l in fix:
        if l[0] == '%' or not l.strip(): continue
        q_ = l.split('#')[0].split(); new = q_[0] == '+'; q_ = [float(v) for v in q_[new:]]; fx, fz, fh = q_[:3]  # + x z height kind: a tree the count does not know. kind = 0-4 plus 8 red, 16 deep red, 24 blue, 32 purple
        if new: X = np.r_[X, [[fx, fz]]]; x = np.r_[x, np.uint16([round(fx / W * 65535)])]; z = np.r_[z, np.uint16([round(fz / D * 65535)])]; h = np.r_[h, np.uint8([round(fh * 6)])]; k = np.r_[k, np.uint8([int(q_[3])])]; keep = np.r_[keep, True]; continue
        d = np.hypot(X[:, 0] - fx, X[:, 1] - fz); i = int(d.argmin())
        if d[i] > 1.5: print('no tree at', fx, fz); continue
        if fh: h[i] = max(1, round(fh * 6))
        else: keep[i] = False
        if len(q_) > 3: k = k.copy(); k[i] = int(q_[3])
    X, x, z, h, k = X[keep], x[keep], z[keep], h[keep], k[keep]
if os.path.exists(f'{P}/slopetrees.npz'):  # the woods on the slopes, from the County's 2025 air photo: green there and no tree of ours
    q_ = np.load(f'{P}/slopetrees.npz'); x, z, h, k = [np.r_[a_, q_[n_]] for a_, n_ in ((x, 'x'), (z, 'z'), (h, 'h'), (k, 'k'))]; X = np.c_[x / 65535 * W, z / 65535 * D]
if os.path.exists(f'{P}/clear.txt'):  # x z angle length width: no plants there
    for l in open(f'{P}/clear.txt'):
        if l[0] == '%': continue
        a_, b_, g_, l_, w_ = map(float, l.split()[:5]); u_ = (X[:, 0] - a_) * np.cos(g_) + (X[:, 1] - b_) * np.sin(g_); v_ = -(X[:, 0] - a_) * np.sin(g_) + (X[:, 1] - b_) * np.cos(g_); q_ = (abs(u_) > l_ / 2) | (abs(v_) > w_ / 2); X, x, z, h, k = X[q_], x[q_], z[q_], h[q_], k[q_]
if os.path.exists(f'{P}/paved.txt'):  # no bushes on the runway
    m_ = np.zeros((D, W), 'u1'); [cv2.fillPoly(m_, [np.int32(np.reshape([float(v) for v in l.split()[1:]], (-1, 1, 2)))], 1) for l in open(f'{P}/paved.txt') if l[:4] in ('pave', 'slab')]; q_ = m_[X[:, 1].astype(int).clip(0, D - 1), X[:, 0].astype(int).clip(0, W - 1)] == 0; X, x, z, h, k = X[q_], x[q_], z[q_], h[q_], k[q_]
kd_ = k & 7; gone = np.zeros(len(X), bool)  # no trunk inside another: of two that stand too close the taller one stays
for m_, r_ in ((kd_ < 2, 2.7), ((kd_ >= 2) & (kd_ < 5), 1.35)):
    j_ = np.nonzero(m_)[0]
    for a_, b_ in cKDTree(X[j_]).query_pairs(r_, output_type='ndarray'):
        a_, b_ = j_[a_], j_[b_]
        if not gone[a_] and not gone[b_] and np.hypot(*(X[a_] - X[b_])) < max(1., min(r_, .14 * max(h[a_], h[b_]) / 6 + .3)): gone[b_ if h[a_] >= h[b_] else a_] = True
b_ = open(f'{P}/web/near.bin', 'rb').read(); n_ = struct.unpack_from('<I', b_)[0]; p_ = 4 + n_ * 8; B_ = []
for i_ in range(n_): c_ = struct.unpack_from('<I', b_, 8 + i_ * 8)[0]; B_.append(np.frombuffer(zlib.decompress(b_[p_:p_ + c_]), 'u1')); p_ += c_
sd_ = [np.cumsum(B_[i_].reshape(D, W), 1, dtype='u1').astype('f4') * .063 - 8.06 for i_ in (2, 5)]; at_ = lambda a_: a_[X[:, 1].astype(int).clip(0, D - 1), X[:, 0].astype(int).clip(0, W - 1)]; wet_ = (at_(sd_[1]) > .2) | (at_(sd_[0]) > -.25); gone |= wet_  # nor in the river or on a trail
if os.path.exists(f'{P}/raw/city/v/skitrails.json'):  # nor on a trail that is groomed for skiing, unless the City counts that tree
    L_ = [np.array(p_)[:, :2] for o_ in json.load(open(f'{P}/raw/city/v/skitrails.json')) if o_['a'].get('difficulty') or o_['a'].get('ski') == 'yes' for p_ in o_['p'] if len(p_) > 1]; S_ = np.concatenate([np.stack([np.interp(np.arange(0, s_[-1], 1.), s_, q_[:, k_]) for k_ in (0, 1)], 1) for q_ in L_ for s_ in [np.r_[0, np.cumsum(np.hypot(*np.diff(q_, axis=0).T))]] if s_[-1] > 2])
    a_, e_ = TF.transform([q['geometry']['x'] for q in f], [q['geometry']['y'] for q in f]); mine_ = cKDTree(np.c_[(np.array(a_) - C['x0']) * U, D - (np.array(e_) - C['y0']) * U]).query(X)[0] > 1.7; on_ = (cKDTree(S_).query(X)[0] < 2.9) & mine_; gone |= on_; print('trees taken off ski trails', int(on_.sum()))
# nothing grows in a road: a trunk near the edge steps back to the curb, and what the height map took for bushes on asphalt were parked cars, buses and sheds
R_ = np.cumsum(B_[0].reshape(D, W), 1, dtype='u1').astype('f4') * .063 - 8.06; in_ = nd.map_coordinates(R_, [X[:, 1] - .5, X[:, 0] - .5], order=1, mode='nearest'); free_ = R_ < -.45; dst_, (fz_, fx_) = nd.distance_transform_edt(~free_, return_indices=True); j_ = np.nonzero((in_ > .35) & ~gone)[0]; zi_, xi_ = X[j_, 1].astype(int).clip(0, D - 1), X[j_, 0].astype(int).clip(0, W - 1); d_ = dst_[zi_, xi_]; hm_ = h[j_] / 6.
back_ = (d_ < 3.2) & (hm_ > 1.2) | (d_ < 6.5) & (hm_ > 5); off_ = ~back_ & (hm_ < 5.5); m_ = j_[back_]; X = X.copy(); x, z = x.copy(), z.copy(); X[m_] = np.c_[fx_[zi_, xi_][back_] + .5, fz_[zi_, xi_][back_] + .5]; x[m_], z[m_] = np.round(X[m_, 0] / W * 65535), np.round(X[m_, 1] / D * 65535); gone[j_[off_]] = True
t_ = cKDTree(X); near_ = np.array([len([b for b in t_.query_ball_point(X[a], 1.1) if b != a and not gone[b] and h[b] >= h[a]]) > 0 for a in m_], bool) if len(m_) else np.zeros(0, bool); gone[m_[near_]] = True; print('plants in a road: back to the curb', int((~near_).sum()), 'taken away', int(off_.sum() + near_.sum()), 'tall trees left standing', int((~back_ & ~off_).sum()))
X, x, z, h, k = X[~gone], x[~gone], z[~gone], h[~gone], k[~gone]; print('trees that stood inside another, in the water or on a trail', int(gone.sum()), int(wet_.sum()))
cell = (X[:, 1] // 64).astype(int) * 256 + (X[:, 0] // 64).astype(int); q = np.argsort(cell, kind='stable'); cell = cell[q]; out = [a_.tobytes() for a_ in (x[q], z[q], h[q], k[q], np.searchsorted(cell, np.arange(256 * 128 + 1)).astype('<u4'))]; z_ = [zlib.compress(a_, 9) for a_ in out]; open(F, 'wb').write(struct.pack('<I', len(out)) + b''.join(struct.pack('<II', len(a_), len(c_)) for a_, c_ in zip(out, z_)) + b''.join(z_))
for g in (f'{P}/web/world.json', f'{P}/world_base.json'): J = json.load(open(g)); J['trees'] = len(X); json.dump(J, open(g, 'w'), separators=(',', ':'))
print('missing city trees', n0, 'back in place', len(cp), 'trees now', len(X), 'kinds', np.bincount(kd))
