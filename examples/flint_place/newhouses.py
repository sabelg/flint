"""Houses as the City's height map of 2024 shows them. python newhouses.py PLACE [look]
The City's 3D buildings are older than its height map. Here every building is laid against the map: roofs move up or down to the measured height,
houses that stand in the map but not in the 3D model are built from it (roof planes, steps and walls), houses that are gone are taken away.
PLACE/newhouses.txt: `skip x z reach` leave alone | `gone x z reach` take away | `keep x z reach` never take away | `new x z reach [style]` build again from the map | `box top x z x z ...` a flat house not finished when the heights were measured | `take x z reach` use the City's drawn roof whatever the checks say | `not x z reach` nothing stands there (water, tents drawn elsewhere).
Reads PLACE/build_first.bin and world_first.json (kept at the first run), writes build_plain.bin, world_base.json and the houses of the ground map. Then rebuild.sh."""
import sys, os, json, math, shutil, struct, zlib, collections, numpy as np, cv2, shapely, town_io
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
P = sys.argv[1]; G = .5; LOOK = 'look' in sys.argv
for a, b in (('build_plain.bin', 'build_first.bin'), ('world_base.json', 'world_first.json')):
    if not os.path.exists(f'{P}/{b}'): shutil.copy(f'{P}/{a}', f'{P}/{b}')
T_ = f'{P}/_first'; os.makedirs(T_ + '/web', exist_ok=True); shutil.copy(f'{P}/build_first.bin', T_ + '/web/build.bin'); shutil.copy(f'{P}/world_first.json', T_ + '/web/world.json'); W, V, ii, pos, _, _ = town_io.load(T_); shutil.rmtree(T_); low = W['low']; ii = np.array(ii)
til = np.zeros(len(ii) // 3, int)
for k, q in enumerate(W['tiles']): ii[q[3]:q[3] + q[4]] += q[2]; til[q[3] // 3:(q[3] + q[4]) // 3] = k
tri = ii.reshape(-1, 3); T = pos[tri]; X = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ar = np.linalg.norm(X, axis=1) / 2; up = np.abs(X[:, 1]) / (2 * ar + 1e-9); mat = V['q'][:, 0] & 63
Z = np.load(f'{P}/raster.npz'); H = Z['H'].astype('f4'); Gd = cv2.resize(Z['G'].astype('f4'), (H.shape[1], H.shape[0]), interpolation=cv2.INTER_LINEAR); photo = np.load(f'{P}/photo.npy', mmap_mode='r'); water = np.unpackbits(Z['water'])[:H.size].reshape(H.shape) > 0; road = np.unpackbits(Z['road'])[:H.size].reshape(H.shape) > 0
R = [l.split('%')[0].split() for l in open(f'{P}/newhouses.txt')] if os.path.exists(f'{P}/newhouses.txt') else []; R = [r for r in R if r]
for r in R:  # `box top x z x z ...`: a flat house that was not finished when the heights were measured, corner by corner, up to this height above the sea
    if r[0] == 'box': m_ = np.zeros(H.shape, 'u1'); cv2.fillPoly(m_, [np.round((np.array(r[2:], float).reshape(-1, 2) / G - .5) * 16).astype('i4')], 1, shift=4); H[m_ > 0] = float(r[1]) - Gd[m_ > 0]
    if r[0] == 'tent':  # `tent eave ridge x z x z x z x z`: a long roof with its ridge down the middle, first corner to second = a gable end
        q_ = np.array(r[3:11], float).reshape(-1, 2); m_ = np.zeros(H.shape, 'u1'); cv2.fillPoly(m_, [np.round((q_ / G - .5) * 16).astype('i4')], 1, shift=4); zz_, xx_ = np.nonzero(m_); e_ = q_[1] - q_[0]; v_ = (((np.c_[xx_, zz_] + .5) * G - q_[0]) @ e_) / (e_ @ e_); H[zz_, xx_] = float(r[1]) + (float(r[2]) - float(r[1])) * (1 - np.abs(2 * v_ - 1).clip(0, 1)) - Gd[zz_, xx_]
def ruled(kind, x, z): return next((r for r in R if r[0] == kind and math.hypot(float(r[1]) - x, float(r[2]) - z) < float(r[3])), None)
nf = [0]; PINS = [[*v, k] for k, v in json.load(open(f'{P}/pins_first.json')).items() if k in set(open(f'{P}/facades.txt', encoding='utf8').read().split('\n'))] if os.path.exists(f'{P}/pins.json') else []
def facade_spots():
    o = [];
    for l in open(f'{P}/facades.txt') if os.path.exists(f'{P}/facades.txt') else []:
        if l.startswith(('% National Register houses', '% City register')): break  # those stand on the new walls
        if l.startswith('F '): x_, z_, a_ = map(float, l.split('|')[1].split()); a_ = math.radians(a_); o.append((x_ - math.sin(a_) * 4, z_ + math.cos(a_) * 4))
    nf[0] = len(o)
    b = open(f'{P}/web/fronts.bin' if not os.path.exists(f'{P}/fronts0.bin') else f'{P}/fronts0.bin', 'rb').read(); r0, c0 = struct.unpack_from('<II', b, 4); Q = np.frombuffer(zlib.decompress(b[12:12 + c0]), '<f4').reshape(-1, 3, 8); m = Q[:, :, [0, 2]].mean(1) - Q[:, 0, [3, 5]] * 3; o += [tuple(v) for v in np.unique(np.round(m / 3) * 3, axis=0)]; print('walls with a photograph', len(m)); o += [(q[1] - q[4] * 4, q[3] - q[5] * 4) for q in W['signs'] if q[0]]; return np.array(o + [(q[1], q[2]) for q in W['marks']] + [(q[1], q[2]) for q in W['extra']['blocks']]) if o else np.zeros((1, 2))
FA = facade_spots()
# ---- which triangles belong together: shared corners, then neighbours with the same number (walls and eaves of one house)
key = np.round(pos * [8, 8, 8]).astype('i8'); _, u = np.unique(key, axis=0, return_inverse=True); u = u.ravel(); e = np.r_[tri[:, :2], tri[:, 1:]]; n, L = connected_components(coo_matrix((np.ones(len(e)), (u[e[:, 0]], u[e[:, 1]])), (u.max() + 1,) * 2), directed=False); c = L[u]
b0, b1 = np.full((n, 2), 1e9), np.full((n, 2), -1e9); xz = pos[:, [0, 2]]; np.minimum.at(b0, c, xz); np.maximum.at(b1, c, xz); wall_ = (mat < 8) | (mat == 13); seed = np.zeros(n, int); seed[c[wall_]] = V['q'][wall_, 1]; hasw = np.zeros(n, bool); hasw[c[wall_]] = True
roofseed = np.zeros(n, int) - 1; pit = (mat >= 8) & (mat < 12); roofseed[c[pit]] = V['q'][pit, 1]; roofseed[hasw] = seed[hasw]; roofseed[roofseed < 0] = np.zeros(n, int)[roofseed < 0]
flat = np.zeros(n, bool); f12 = mat == 12; roofseed[np.unique(c[f12])] = np.where(hasw[np.unique(c[f12])], seed[np.unique(c[f12])], 0); tmp = np.zeros(n, int); tmp[c[f12]] = V['q'][f12, 1]; roofseed = np.where(~hasw & (roofseed == 0), tmp, roofseed)
by = collections.defaultdict(list); [by[int(s)].append(k) for k, s in enumerate(roofseed)]; ea, eb = [], []
for s, ks in by.items():
    ks = np.array(ks); o = np.argsort(b0[ks, 0]); ks = ks[o]
    for i, k in enumerate(ks):
        j = ks[i + 1:]; j = j[:np.searchsorted(b0[j, 0], b1[k, 0] + .9)]; j = j[(b0[j, 1] < b1[k, 1] + .9) & (b1[j, 1] > b0[k, 1] - .9)]; ea += [k] * len(j); eb += list(j)
n2, L2 = connected_components(coo_matrix((np.ones(len(ea)), (ea, eb)), (n, n)), directed=False); g = L2[c]; tg = g[tri[:, 0]]; print('houses in the model', n2)
# ---- pictures: our roofs with the house that owns them, and the hard roofs of the City
ours = np.zeros(H.shape, 'f4'); own = np.full(H.shape, -1, 'i4')
def draw(tris, ids, Z_, I_=None):
    for p, k in zip(tris, ids):
        u_, v_ = p[:, 0] / G, p[:, 2] / G; i0, i1, j0, j1 = int(max(0, u_.min())), int(min(H.shape[1] - 1, u_.max())) + 1, int(max(0, v_.min())), int(min(H.shape[0] - 1, v_.max())) + 1; d = (v_[1] - v_[2]) * (u_[0] - u_[2]) + (u_[2] - u_[1]) * (v_[0] - v_[2])
        if i1 <= i0 or j1 <= j0 or abs(d) < 1e-6: continue
        X_, Y_ = np.meshgrid(np.arange(i0, i1) + .5, np.arange(j0, j1) + .5); s = ((v_[1] - v_[2]) * (X_ - u_[2]) + (u_[2] - u_[1]) * (Y_ - v_[2])) / d; t = ((v_[2] - v_[0]) * (X_ - u_[2]) + (u_[0] - u_[2]) * (Y_ - v_[2])) / d; q = Z_[j0:j1, i0:i1]; z = s * p[0, 1] + t * p[1, 1] + (1 - s - t) * p[2, 1]; m = (s >= -.01) & (t >= -.01) & (s + t <= 1.01) & (z > q); q[m] = z[m]
        if I_ is not None: I_[j0:j1, i0:i1][m] = k
rf = np.nonzero((up > .25) & (ar > .02))[0]; draw(T[rf], tg[rf], ours, own)
def rough(h):
    y, x = np.mgrid[-2:3, -2:3].astype('f4'); m = nd.uniform_filter(h, 5); mx = cv2.filter2D(h, -1, x / 50); my = cv2.filter2D(h, -1, y / 50); v = nd.uniform_filter(h * h, 5) - m * m; return np.sqrt(np.maximum(v - (mx ** 2 + my ** 2) * 2, 0)), mx, my
A = H + Gd; ro, _, _ = rough(H); _, gx, gy = rough(A - low); seen = nd.uniform_filter((H != 0).astype('f4'), 41) > .3; hard = nd.binary_opening((ro < .22) & (H > 2.3), np.ones((3, 3))); wet = nd.binary_dilation(water, np.ones((9, 9)))
hard &= ~wet & (np.hypot(gx, gy) / G < 2.2)
# ---- lay every house against the map
sl = nd.find_objects(own + 1); piece = set(); shift = {}; gone = set(); again = set(); tall = {}; note = collections.Counter()
FRONT, PHOTO = set(), set()
for k_, (x_, z_) in enumerate(FA): j, i = int(z_ / G), int(x_ / G); (FRONT if k_ < nf[0] else PHOTO).update(np.unique(own[max(0, j - 3):j + 4, max(0, i - 3):i + 4]).tolist())
FRONT |= PHOTO
# the walls that carry a photograph, as fronts: a new roof keeps them where they are
def photo_walls():
    b = open(f'{P}/fronts0.bin' if os.path.exists(f'{P}/fronts0.bin') else f'{P}/web/fronts.bin', 'rb').read(); c0 = struct.unpack_from('<I', b, 8)[0]; Q = np.frombuffer(zlib.decompress(b[12:12 + c0]), '<f4').reshape(-1, 3, 8); k = collections.defaultdict(list); o = []
    for i, t in enumerate(Q):
        n = t[0, [3, 5]].astype(float); l = math.hypot(*n)
        if l < .7: continue
        n /= l; m = t[:, [0, 2]].mean(0); k[round(math.atan2(n[1], n[0]) / .06), round(float(n @ m) / .6)].append(i)
    for ix in k.values():
        T3 = Q[ix]; n = T3[:, 0, [3, 5]].mean(0).astype(float); n /= math.hypot(*n); t = np.array([n[1], -n[0]]); u = T3[:, :, [0, 2]] @ t; d = float(np.median(T3[:, :, [0, 2]] @ n)); od = np.argsort(u.min(1)); runs = []
        for i in od:
            if runs and u[i].min() < runs[-1][1] + .4: runs[-1][0].append(i); runs[-1][1] = max(runs[-1][1], u[i].max())
            else: runs.append([[i], u[i].max()])
        for r, _ in runs:
            a, b_ = float(u[r].min()), float(u[r].max()); y = T3[r][:, :, 1] + low
            if b_ - a > 1.5: c = n * d + t * (a + b_) / 2; o.append([c.tolist(), n.tolist(), t.tolist(), None, b_ - a, float(y.min()), float(np.percentile(y.max(1), 60)), 0, 0, -7, f'photo {len(o)}'])
    return o
PHW = photo_walls() if os.path.exists(f'{P}/pins.json') else []
def covered(f): return any(np.dot(g[1], f[1]) > .9 and abs(np.dot(np.subtract(f[0], g[0]), g[1])) < 1.4 and abs(np.dot(np.subtract(f[0], g[0]), g[2])) < g[4] / 2 for g in PINS)
PHW = [f for f in PHW if not covered(f)]; NAMEDB = {int(v) for q in [*W['marks'], *W['extra']['blocks']] for v in np.unique(own[max(0, int(q[2] / G) - 3):int(q[2] / G) + 4, max(0, int(q[1] / G) - 3):int(q[1] / G) + 4])} - {-1}; print('photographed walls without a front of ours', len(PHW), 'buildings drawn by hand', len(NAMEDB))
for k in range(n2):
    s = sl[k] if k < len(sl) else None
    if s is None: continue
    m = own[s] == k; area = m.sum() * G * G; cz, cx = [float(v) * G + s[i].start * G for i, v in enumerate(nd.center_of_mass(m))]
    if area < 12: continue
    if ruled('gone', cx, cz): gone.add(k); note['gone by hand'] += 1; continue
    if ruled('new', cx, cz): again.add(k); note['new by hand'] += 1; continue
    if ruled('skip', cx, cz): note['left alone by hand'] += 1; continue
    front = k in FRONT; h, r = A[s][m], ours[s][m]; hh = H[s][m]; hd = hard[s][m]; sn = seen[s][m].mean(); fl = ((hh < 1.2) & (ro[s][m] < .35)).mean()
    if sn < .8: note['outside the map'] += 1; continue
    if fl > .72 and not ruled('keep', cx, cz):
        if front: note['gone, but has a front: kept'] += 1; print('  front on empty ground', round(cx), round(cz)); continue
        gone.add(k); note['gone'] += 1; continue
    if hd.sum() * G * G < 12 or hd.mean() < .22: note['under trees'] += 1; continue
    if np.median((r - Gd[s][m])[hd]) < 1.3: again.add(k); note['was a hole in the ground'] += 1; continue
    d = (h - r)[hd]; o = np.median(d); fit = (np.abs(d - o) < .7).mean(); grow = nd.binary_dilation(m, np.ones((3, 3)), 1)
    if (fit > .62 or (np.abs(d - o) < 1.1).mean() > .78) and (front or (np.abs(d - o) > 1.2).sum() * G * G < 60):
        note['fits'] += 1
        if abs(o) > .3 and not front: shift[k] = float(o); note['moved up' if o > 0 else 'moved down'] += 1
        elif abs(o) > .25: piece.add(k); note['roof levels behind a front'] += 1
    elif front: piece.add(k); note['does not fit, but has a front: kept'] += 1; print('  front, but the roof is off by', round(float(np.abs(d).mean()), 1), 'm at', round(cx), round(cz), round(area), 'm2')
    else: again.add(k); note['built again'] += 1
print(dict(note)); print('moved: middle', round(float(np.median(list(shift.values()))), 2), 'spread', np.round(np.percentile(list(shift.values()), [2, 10, 50, 90, 98]), 2))
# ---- the City's own drawn roofs (citymap.py, wires.py): every building where they follow the height map as well as ours or better, and all that trees hide
WNEW, WALLS, wired, wmask, wz, wname = [], [], set(), np.zeros(H.shape, bool), np.zeros(H.shape, 'f4'), []
if os.path.exists(f'{P}/raw/city/v/rooflines.json') and 'nowires' not in sys.argv:
    import wires, pickle, subprocess
    if not os.path.exists(f'{P}/wires.pkl') or os.path.getmtime(f'{P}/wires.pkl') < os.path.getmtime('wires.py'): subprocess.run([sys.executable, 'wires.py', P], check=True)
    WI = [w for w in pickle.load(open(f'{P}/wires.pkl', 'rb')) if w[2]]; RS = []; DZ = .19; area_ = np.bincount(own[own >= 0], minlength=n2); ea, eb = [], []; cw = collections.Counter(); WHY, PIN_, HID = [], {}, []; DROP = []; SLP = {}; SLOPE = None if 'slopes' in sys.argv else set(json.load(open(f'{P}/slope_ok.json'))) if os.path.exists(f'{P}/slope_ok.json') else set()
    def poly_to(m, g, i0, j0, v=1):
        for q in shapely.get_parts(g):
            if q.geom_type == 'Polygon': cv2.fillPoly(m, [np.round((np.array(r.coords)[:, :2] / G - [i0, j0] - .5) * 16).astype('i4') for r in [q.exterior, *q.interiors]], v, shift=4)
    for w, (_, pg, fs) in enumerate(WI):
        x0, z0, x1, z1 = shapely.union_all([f[0] for f in fs]).bounds; i0, j0, i1, j1 = max(0, int(x0 / G) - 2), max(0, int(z0 / G) - 2), min(H.shape[1], int(x1 / G) + 3), min(H.shape[0], int(z1 / G) + 3)
        if i1 - i0 < 6 or j1 - j0 < 6: RS.append(None); continue
        q = np.zeros((j1 - j0, i1 - i0), 'f4'); s_ = np.s_[j0:j1, i0:i1]
        for f, a, b, c1, *_ in fs: m = np.zeros(q.shape, 'u1'); poly_to(m, f, i0, j0); y, x = np.nonzero(m); q[y, x] = a * (x + i0 + .5) * G + b * (y + j0 + .5) * G + c1 + DZ
        o_, c_ = np.unique(own[s_][q > 0], return_counts=True); RS.append((s_, q)); n_ = (q > 0).sum()
        for v, c in zip(o_, c_):
            if v >= 0 and (c > .3 * area_[v] or c > .3 * n_ or c > 60): ea.append(w); eb.append(len(WI) + v)
    nw, lw = connected_components(coo_matrix((np.ones(len(ea)), (ea, eb)), (len(WI) + n2,) * 2), directed=False); mem = collections.defaultdict(lambda: ([], [])); [mem[lw[w]][0].append(w) for w in range(len(WI)) if RS[w]]; [mem[lw[len(WI) + v]][1].append(v) for v in range(n2) if area_[v]]
    see = hard | (seen & (H < 1) & (ro < .3)); photo_ = photo
    for ws, vs in mem.values():
        if not ws: continue
        cx, cz = WI[ws[0]][1].centroid.coords[0]; mine = []; keep_ph = []; why = lambda r: (cw.update({r: len(ws)}), WHY.append((r, [[round(v, 1) for v in WI[w][1].centroid.coords[0]] for w in ws])))
        tk = ruled('take', cx, cz)  # looked at by eye: the City's drawn roof is right here
        if any(v in NAMEDB for v in vs) and not tk: why('drawn by hand'); continue
        if ruled('skip', cx, cz) or ruled('not', cx, cz) or ruled('new', cx, cz) or ruled('gone', cx, cz): why('by hand'); continue
        i0, j0 = min(RS[w][0][1].start for w in ws), min(RS[w][0][0].start for w in ws); i1, j1 = max(RS[w][0][1].stop for w in ws), max(RS[w][0][0].stop for w in ws)
        for v in vs: b_ = sl[v]; i0, j0, i1, j1 = min(i0, b_[1].start), min(j0, b_[0].start), max(i1, b_[1].stop), max(j1, b_[0].stop)
        s_ = np.s_[j0:j1, i0:i1]; q = np.zeros((j1 - j0, i1 - i0), 'f4')
        for w in ws: (a, b), t = RS[w]; u_ = np.s_[a.start - j0:a.stop - j0, b.start - i0:b.stop - i0]; q[u_] = np.where(t > 0, t, q[u_])
        old = np.isin(own[s_], vs) & (own[s_] >= 0); new = q > 0; both = old | new; k = both & see[s_]; h = A[s_]; pol = np.zeros(q.shape, 'u1'); [poly_to(pol, WI[w][1], i0, j0) for w in ws]
        iou = (new & (pol > 0)).sum() / max(1, (new | (pol > 0)).sum()); eo = np.minimum(np.abs(np.where(old, ours[s_], Gd[s_]) - h), 3)[k].mean() if k.any() else 9; en = np.minimum(np.abs(np.where(new, q, Gd[s_]) - h), 3)[k].mean() if k.any() else 9; hs_ = k.sum() / max(1, both.sum()); share = (old & new).sum() / max(1, old.sum()) if vs else 1
        if any(v in FRONT for v in vs) and not tk:  # a new roof behind an approved front: flat there, and the outline must run along it
            keep_ph = []; mine = [f for f in PINS if 0 <= (j := int((f[0][1] - f[1][1] * 2.5) / G) - j0) < q.shape[0] and 0 <= (i := int((f[0][0] - f[1][0] * 2.5) / G) - i0) < q.shape[1] and (old | new)[j, i]]
            ph_ = [f for f in PHW if 0 <= (j := int((f[0][1] - f[1][1] * 1.5) / G) - j0) < q.shape[0] and 0 <= (i := int((f[0][0] - f[1][0] * 1.5) / G) - i0) < q.shape[1] and (old | new)[j, i]]
            if not mine and not ph_ and any(v in FRONT - PHOTO for v in vs): why('a front we cannot place'); continue
            U_ = shapely.union_all([WI[w][1].buffer(.05) for w in ws]); fl_ = shapely.union_all([f[0].buffer(.02) for w in ws for f in WI[w][2] if math.hypot(f[1], f[2]) < .09]); bad = ''; slope_ = False; key_ = f'{cx:.1f} {cz:.1f}'
            for f in mine:
                c_, n_, t_ = [np.array(v) for v in f[:3]]; us = np.arange(-f[4] / 2 + .3, f[4] / 2 - .2, .5); hit = np.mean([U_.boundary.intersects(shapely.LineString([c_ + t_ * u + n_ * 1.5, c_ + t_ * u - n_ * 1.5])) and not U_.contains(shapely.Point(c_ + t_ * u + n_ * 2)) for u in us]) if len(us) else 0
                if hit < .7: bad = 'outline not along the front'; continue
                in_ = [c_ + t_ * u - n_ * o for u in us for o in (1.5, 3., 4.5)]; fs_ = np.mean([fl_.contains(shapely.Point(p)) for p in in_]); tp = [q[j, i] for p in in_[::3] if 0 <= (j := int(p[1] / G) - j0) < q.shape[0] and 0 <= (i := int(p[0] / G) - i0) < q.shape[1] and q[j, i] > 0]
                if fs_ < .75: bad = bad or 'a sloped roof behind the front'; slope_ = True; continue  # an approved front with a slope behind it stays whole as it is
                if not tp or np.median(tp) < f[6] - 1.4: bad = bad or 'lower than its front'; continue
            for f in ph_ if not bad else []:  # a photographed wall must run along the true outline, and not stand up over the roof
                c_, n_, t_ = [np.array(v) for v in f[:3]]; us = np.arange(-f[4] / 2 + .3, f[4] / 2 - .2, .5); hit = np.mean([U_.boundary.intersects(shapely.LineString([c_ + t_ * u + n_ * 1.8, c_ + t_ * u - n_ * 1.8])) and not U_.contains(shapely.Point(c_ + t_ * u + n_ * 2.2)) for u in us]) if len(us) else 1
                tp = [q[j, i] for u in us for p in [c_ + t_ * u - n_ * 1.5] if 0 <= (j := int(p[1] / G) - j0) < q.shape[0] and 0 <= (i := int(p[0] / G) - i0) < q.shape[1] and q[j, i] > 0]; big_ = f[4] * (f[6] - f[5]) > 14
                if hit < .65 or not tp or np.median(tp) < f[6] - 1.6:
                    if big_: bad = 'a photographed wall that does not fit'; break
                    DROP.append(f)
                else: keep_ph.append(f)
            if (slope_ and bad == 'a sloped roof behind the front' or bad in ('outline not along the front', 'lower than its front')) and (SLOPE is None or key_ in SLOPE):  # its fronts are measured again on the true walls (slopefronts.py)
                SLP[key_] = [f[10] for f in mine]; mine = []; bad = ''
            if bad: why(bad); continue
        if not tk and (iou < .8 or share < .5): why('lines do not fill the outline'); continue
        if not tk and hs_ > .2 and not (en < .5 and en < eo + .03 and (np.abs(np.where(new, q, Gd[s_]) - h) > 1.2)[k].mean() < .12): why('ours fits better' if en >= eo + .03 else 'older than the height map'); continue
        if not tk and hs_ <= .2 and (iou < .8 or k.sum() > 30 and en > eo + .1 or k.sum() <= 30 and iou < .82): why('hidden, not sure'); HID.append((round(cx), round(cz), round(float(iou), 2), int(k.sum()), round(float(en), 2), round(float(eo), 2), round(float(hs_), 2), len(vs))); continue
        why('taken behind a photographed wall' if keep_ph else 'taken behind its front' if mine else 'taken' if hs_ > .2 else 'taken, under trees'); PIN_.update({w: mine + keep_ph for w in ws}); wired |= set(vs); wmask[s_] |= new; wz[s_] = np.where(new, q, wz[s_])
        for w in ws:
            (a, b), t = RS[w]; o_ = own[a, b][(t > 0) & np.isin(own[a, b], vs)]; v = int(np.bincount(o_).argmax()) if len(o_) else -1; tv = np.nonzero(tg == v)[0] if v >= 0 else []; mv_ = mat[tri[tv, 0]] if len(tv) else np.array([], int); wl_, rf_ = tv[mv_ < 8] if len(tv) else [], tv[(mv_ >= 8) & (mv_ < 13)] if len(tv) else []
            if len(wl_): c = V['q'][tri[wl_, 0]]; st = int(np.bincount(mat[tri[wl_, 0]]).argmax()); sd = int(np.bincount(c[mat[tri[wl_, 0]] == st, 1]).argmax())
            else: sd = (w * 37) % 256; st = (4, 6, 5, 4, 6, 3)[sd % 6]
            if len(rf_): rs = int(np.bincount(V['q'][tri[rf_, 0], 1]).argmax()); p_ = mat[tri[rf_, 0]]; p_ = p_[p_ < 12]; rk = int(np.bincount(p_).argmax()) if len(p_) else 8 + (sd >> 3) % 4
            else: rs, rk = -1, 8 + (sd >> 3) % 4
            wname.append((w, st, sd, rk, rs, a, b, t))
    json.dump(WHY, open(f'{P}/why.json', 'w')); json.dump(HID, open(f'{P}/hidden.json', 'w')); json.dump(SLP, open(f'{P}/slope_try.json', 'w')); json.dump([f[:7] for f in DROP], open(f'{P}/photo_drop.json', 'w')); print('photographed walls that stand nowhere now', len(DROP)); print('houses with a slope behind an approved front', len(SLP)); print("the City's drawn roofs:", dict(cw)); again -= wired; gone |= wired
# ---- where a new house goes: hard roofs that no house of ours holds
hold = np.zeros(n2 + 1, bool); hold[:] = True; hold[list(gone | again)] = False; kept = (own >= 0) & hold[own]; room = ~nd.binary_dilation(kept | wmask, np.ones((3, 3)))
free = nd.binary_opening(hard & room, np.ones((5, 5))); ix_ = nd.distance_transform_edt(~hard, return_distances=False, return_indices=True); edge = (H > 1.9) & (np.abs(A - A[ix_[0], ix_[1]]) < 1.3) & nd.binary_dilation(hard, np.ones((3, 3)), 3); body = nd.binary_propagation(free, mask=(hard | edge) & room & ~wet); body = nd.binary_closing(body, np.ones((3, 3))) & room; ho, nh = nd.label(~body); sz_ = np.bincount(ho.ravel()); body |= (sz_[ho] < 30) & (ho > 0) & room; Lb, nb = nd.label(body); obs = nd.find_objects(Lb); rng = np.random.default_rng(7)
STY = (4, 6, 5, 4, 6, 3); GAMMA = lambda c_: (c_[::-1] / 255.) ** 2.2 * .8
def tint(c):  # the colour of a roof in the City's air photo: its lit half, in two spare bytes of each corner (5 + 6 + 5 bits, never 0)
    if len(c) < 6: return None
    c = np.asarray(c, 'f4'); l = c.sum(1); b, g_, r = np.median(c[l >= np.percentile(l, 50)], 0); v = max(1, int(r / 255 * 31 + .5) << 11 | int(g_ / 255 * 63 + .5) << 5 | int(b / 255 * 31 + .5)); return v >> 8, v & 255
import city_model as cm
OUTL = []; built = []; made = np.zeros(H.shape, bool)
def facets(h, m, hd):
    """roof planes: number per cell and (a, b, c) with height = a x + b y + c in cells"""
    q, qx, qy = rough(h); ys, xs = np.mgrid[0:h.shape[0], 0:h.shape[1]]; left = hd.copy(); lab = np.zeros(h.shape, int); pl = []; r_ = np.random.default_rng(3)
    while left.sum() > 26 and len(pl) < 26:
        c_ = np.argwhere(left & (q < .12)); c_ = c_ if len(c_) > 5 else np.argwhere(left); best = None
        for y0, x0 in c_[r_.permutation(len(c_))[:70]]:
            a, b = qx[y0, x0], qy[y0, x0]; w = h[max(0, y0 - 1):y0 + 2, max(0, x0 - 1):x0 + 2].mean()
            if math.hypot(a, b) / G < .05: a = b = 0
            s_ = np.abs(h - (w + a * (xs - x0) + b * (ys - y0))) < .2; s_ &= left; t = s_.sum()
            if best is None or t > best[0]: best = (t, s_, y0, x0)
        k_, _ = nd.label(nd.binary_opening(best[1], np.ones((2, 2)))); cnt = np.bincount(k_.ravel()); cnt[0] = 0
        if cnt.max(initial=0) < 14: left &= ~best[1]; continue
        s_ = k_ == cnt.argmax(); M = np.c_[xs[s_], ys[s_], np.ones(s_.sum())]; p_ = np.linalg.lstsq(M, h[s_], rcond=None)[0]
        if math.hypot(p_[0], p_[1]) / G < .06: p_ = np.array([0, 0, np.median(h[s_])])
        s_ = (np.abs(h - (p_[0] * xs + p_[1] * ys + p_[2])) < .24) & (left | s_) & nd.binary_dilation(s_, np.ones((3, 3)), 2); pl.append(p_); lab[s_] = len(pl); left &= ~nd.binary_dilation(s_, np.ones((2, 2)))
    if not pl: return lab, pl
    for i in range(len(pl)):  # flat pieces of nearly one height are one roof
        for j in range(i):
            if not np.any(pl[i][:2]) and not np.any(pl[j][:2]) and abs(pl[i][2] - pl[j][2]) < .45 and (lab == i + 1).any() and (lab == j + 1).any(): w1, w2 = (lab == i + 1).sum(), (lab == j + 1).sum(); pl[j][2] = (pl[i][2] * w1 + pl[j][2] * w2) / (w1 + w2); lab[lab == i + 1] = j + 1; break
    # cells without a plane take the neighbour whose plane passes closest
    PZ = np.stack([p_[0] * xs + p_[1] * ys + p_[2] for p_ in pl]); D_ = np.stack([nd.distance_transform_edt(lab != i + 1) if (lab == i + 1).any() else np.full(h.shape, 99.) for i in range(len(pl))]); cost = D_ + 1.6 * np.minimum(np.abs(PZ - h), 3); w = cost.argmin(0) + 1; lab = np.where(m & (lab == 0), w, lab) * m
    for _ in range(2):  # no crumbs
        votes = np.stack([nd.uniform_filter((lab == i).astype('f4'), 3) for i in range(len(pl) + 1)]); votes[0] *= m == 0; v_ = votes.argmax(0); lab = np.where(m, np.where(v_ > 0, v_, lab), 0)
    for i in range(1, len(pl) + 1):
        k_, n_ = nd.label(lab == i)
        for j in range(1, n_ + 1):
            z_ = k_ == j
            if z_.sum() < 14: ring = nd.binary_dilation(z_) & ~z_; cand = lab[ring]; cand = cand[cand > 0]; lab[z_] = np.bincount(cand).argmax() if len(cand) else 0
    return lab, pl
def turn(lab, m, pl):
    """the angle in which the house stands: where its edges and its roof planes look"""
    f = nd.gaussian_filter(np.pad(m, 4).astype('f4'), 1.6); gy_, gx_ = np.gradient(f); w = np.hypot(gx_, gy_); k = w > .05; a = np.degrees(np.arctan2(gy_[k], gx_[k])) % 90; hi = np.bincount((a * 2).astype(int) % 180, w[k] / w[k].sum(), 180)
    for i, p in enumerate(pl):
        if math.hypot(p[0], p[1]) / G > .1: hi[int(math.degrees(math.atan2(p[1], p[0])) % 90 * 2) % 180] += .5 * (lab == i + 1).sum() / max((lab > 0).sum(), 1)
    x = np.arange(-90, 90); g_ = np.exp(-(x / 7.) ** 2); r = np.real(np.fft.ifft(np.fft.fft(hi) * np.fft.fft(np.roll(g_, -90)))); return math.radians(int(r.argmax()) / 2 + .25)
def arcs(L_):
    """borders between the numbers of a grid as chains of corners: (points, left, right)"""
    h_, w_ = L_.shape; E_ = collections.defaultdict(list); d = np.argwhere(L_[:, 1:] != L_[:, :-1])
    for y, x in d: a, b = L_[y, x], L_[y, x + 1]; p, q = (x + 1, y), (x + 1, y + 1); E_[p].append((q, b, a)); E_[q].append((p, a, b))  # going down: left hand (east) is b
    d = np.argwhere(L_[1:] != L_[:-1])
    for y, x in d: a, b = L_[y, x], L_[y + 1, x]; p, q = (x, y + 1), (x + 1, y + 1); E_[p].append((q, a, b)); E_[q].append((p, b, a))  # going east: left hand (north) is a
    used = set(); out = []
    def walk(p, i):
        q, l, r = E_[p][i]; ch = [p, q]; used.add((p, q)); used.add((q, p))
        while len(E_[q]) == 2 and q != ch[0]:
            nx = next((e_ for e_ in E_[q] if (q, e_[0]) not in used), None)
            if nx is None: break
            used.add((q, nx[0])); used.add((nx[0], q)); q = nx[0]; ch.append(q)
        return ch, int(l), int(r)
    for p in list(E_):
        if len(E_[p]) != 2:
            for i in range(len(E_[p])):
                if (p, E_[p][i][0]) not in used: out.append(walk(p, i))
    for p in list(E_):
        for i in range(len(E_[p])):
            if (p, E_[p][i][0]) not in used: out.append(walk(p, i))
    return out
def simple(ch, eps):
    p = np.array(ch, float)
    def dp(a, b):
        if b - a < 2: return [a]
        q = p[a:b + 1]; d = q[-1] - q[0]; l = np.hypot(*d); v = np.abs((q[:, 0] - q[0, 0]) * d[1] - (q[:, 1] - q[0, 1]) * d[0]) / l if l > 1e-6 else np.hypot(*(q - q[0]).T); i = int(v.argmax())
        return [a] if v[i] < eps else dp(a, a + i) + dp(a + i, b)
    if ch[0] == ch[-1]: i = int(np.hypot(*(p - p[0]).T).argmax()); ix = dp(0, i) + dp(i, len(p) - 1) + [len(p) - 1]
    else: ix = dp(0, len(p) - 1) + [len(p) - 1]
    return [ch[i] for i in ix]
def square(ch, cut=15.):
    """short slanted pieces between two walls at right angles are a corner that the map has rounded off (lengths in quarter metres)"""
    q = [tuple(map(float, p)) for p in ch]; ring = q[0] == q[-1]
    def way(a, b): d = (abs(b[0] - a[0]), abs(b[1] - a[1])); return 0 if d[1] < .34 * d[0] else 1 if d[0] < .34 * d[1] else 2
    if ring:
        q = q[:-1]
        if len(q) < 4: return ch
        l_ = [math.dist(q[i], q[(i + 1) % len(q)]) * (way(q[i], q[(i + 1) % len(q)]) < 2) for i in range(len(q))]; i = int(np.argmax(l_)); mid = ((q[i][0] + q[(i + 1) % len(q)][0]) / 2, (q[i][1] + q[(i + 1) % len(q)][1]) / 2); q = [mid] + [q[(i + 1 + j) % len(q)] for j in range(len(q))] + [mid]
    for _ in range(60):
        hit = False
        for i in range(1, len(q) - 2):
            w_, l_ = way(q[i], q[i + 1]), math.dist(q[i], q[i + 1])
            if w_ < 2 and l_ < 3.3 and way(q[i - 1], q[i]) == way(q[i + 1], q[i + 2]) == 1 - w_:  # a step of less than 80 cm is none
                a_ = 0 if w_ == 0 else 1; l0, l1 = math.dist(q[i - 1], q[i]), math.dist(q[i + 1], q[i + 2]); v = (q[i][a_] * l0 + q[i + 1][a_] * l1) / (l0 + l1)
                for j in (i - 1, i, i + 1, i + 2):
                    if 0 < j < len(q) - 1: p = list(q[j]); p[a_] = v; q[j] = tuple(p)
                q[i:i + 2] = [((q[i][0] + q[i + 1][0]) / 2, (q[i][1] + q[i + 1][1]) / 2)]; hit = True; break
            if way(q[i], q[i + 1]) != 2 or math.dist(q[i], q[i + 1]) > cut: continue
            w0, w1 = way(q[i - 1], q[i]), way(q[i + 1], q[i + 2])
            if w0 == 2 or w1 == 2: continue
            if w0 != w1: c_ = (q[i + 1][0], q[i][1]) if w0 == 0 else (q[i][0], q[i + 1][1]); q[i:i + 2] = [c_]
            elif w0 == 0: m_ = (q[i][0] + q[i + 1][0]) / 2; q[i:i + 2] = [(m_, q[i][1]), (m_, q[i + 1][1])]
            else: m_ = (q[i][1] + q[i + 1][1]) / 2; q[i:i + 2] = [(q[i][0], m_), (q[i + 1][0], m_)]
            hit = True; break
        if not hit: break
    o = [q[0]]
    for p in q[1:]:
        if math.dist(p, o[-1]) > .3: o.append(p)
    if ring and o[-1] != o[0]: o[-1] = o[0]
    return o if len(o) > 1 else ch
hzG = lambda x, z: cv2.remap(Gd, np.float32([[x / G - .5]]), np.float32([[z / G - .5]]), cv2.INTER_LINEAR)[0, 0]
def house(k):
    s = obs[k]; m = Lb[s] == k + 1; area = m.sum() * G * G; cz, cx = [float(v) * G + s[i].start * G for i, v in enumerate(nd.center_of_mass(m))]
    if area < 24 or min(m.shape) * G < 3.6 or hard[s][m].mean() < .4 or ruled('not', cx, cz) or road[s][m].mean() > .35: return
    if m.mean() < .22 and area < 150: return
    s = tuple(slice(max(0, q.start - 4), q.stop + 4) for q in s); m = Lb[s] == k + 1; h = A[s] - low; lab, pl = facets(np.where(m, h, h), m, hard[s] & m)
    if not pl or not lab.any(): return
    th = turn(lab, m, pl); F_ = 2; hh_, ww_ = lab.shape; c_, s_ = math.cos(th), math.sin(th); mid = np.array([ww_ / 2, hh_ / 2]); S = int(math.hypot(hh_, ww_) * F_) + 8; gx_, gy_ = np.meshgrid((np.arange(S) + .5 - S / 2) / F_, (np.arange(S) + .5 - S / 2) / F_); bx, by_ = gx_ * c_ - gy_ * s_ + mid[0], gx_ * s_ + gy_ * c_ + mid[1]; ix, iy = np.floor(bx).astype(int), np.floor(by_).astype(int); ok = (ix >= 0) & (iy >= 0) & (ix < ww_) & (iy < hh_); L_ = np.where(ok, lab[np.clip(iy, 0, hh_ - 1), np.clip(ix, 0, ww_ - 1)], 0)
    vv = [cv2.blur((L_ == i).astype('f4'), (5, 5)) for i in range(len(pl) + 1)]; L_ = np.stack(vv).argmax(0)
    AR = [(square(simple(ch, 1.9)), l, r) for ch, l, r in arcs(L_)]; ids = {}; pt = []
    for ch, _, _ in AR:
        for p_ in ch:
            if p_ not in ids: ids[p_] = len(pt); pt.append(p_)
    pt = np.array(pt, float); seg = [(ids[a], ids[b]) for ch, _, _ in AR for a, b in zip(ch[:-1], ch[1:]) if a != b]
    for ax in (0, 1):  # walls that nearly follow the house's direction follow it
        par = list(range(len(pt)))
        def root(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for a, b in sorted(seg, key=lambda q: -np.hypot(*(pt[q[0]] - pt[q[1]]))):
            d = np.abs(pt[a] - pt[b])
            if d[ax] < .22 * d[1 - ax] and d[ax] < 3.2: par[root(a)] = root(b)
        gr = collections.defaultdict(list); [gr[root(i)].append(i) for i in range(len(pt))]
        for q in gr.values():
            v = pt[q, ax]
            if len(q) > 1 and np.ptp(v) < 5: pt[q, ax] = np.median(v)
    loc = (pt - S / 2) / F_; wx = np.c_[loc[:, 0] * c_ - loc[:, 1] * s_ + mid[0], loc[:, 0] * s_ + loc[:, 1] * c_ + mid[1]]; XZ = (wx + [s[1].start, s[0].start]) * G
    zf = lambda i, f: float(pl[f - 1][0] * (wx[i, 0] - .5) + pl[f - 1][1] * (wx[i, 1] - .5) + pl[f - 1][2]); at = collections.defaultdict(set); segs = []
    for ch, l, r in AR:
        q = [ids[p_] for p_ in ch]
        for a, b in zip(q[:-1], q[1:]):
            if np.hypot(*(XZ[a] - XZ[b])) > .05: segs.append((a, b, l, r)); [at[i].add(f) for i in (a, b) for f in (l, r) if f]
    top = float(np.percentile(h[lab > 0], 99.5)) + .5; hv = {}
    for i, fs in at.items():
        o = sorted((min(zf(i, f), top), f) for f in fs); grp = [[o[0]]]
        for v in o[1:]: (grp[-1].append(v) if v[0] - grp[-1][-1][0] < .55 else grp.append([v]))
        for g_ in grp:
            for _, f in g_: hv[i, f] = sum(v[0] for v in g_) / len(g_)
    out_ = [q for q in segs if 0 in q[2:]]
    if len(out_) < 3: return
    gnd = np.array([hzG(*XZ[i]) for q in out_ for i in q[:2]]) - low; base = float(gnd.min()) - .3; sd = int(rng.integers(0, 256)); rl = ruled('new', cx, cz); st = int(rl[4]) if rl and len(rl) > 4 else STY[sd % 6]; px = np.asarray(photo[s])[:, :, :3][lab > 0].astype('f4'); col = GAMMA(np.median(px, 0)); rs = int(np.argsort(((cm.RC - col) ** 2).sum(1))[int(rng.integers(0, 10))]); P_, N_, U_, Q_, I_ = [], [], [], [], []
    def put(p_, n_, u_, q_, t_): o = len(P_); P_.extend(p_); N_.extend([n_] * len(p_)); U_.extend(u_); Q_.extend([q_] * len(p_)); I_.extend([[o + v for v in t] for t in t_])
    nroof = 0
    for f in range(1, len(pl) + 1):
        ls = [shapely.LineString([XZ[a], XZ[b]]) for a, b, l, r in segs if f in (l, r) and l != r]
        if len(ls) < 3: continue
        look = {tuple(np.round(XZ[i], 6)): i for i in at if f in at[i]}; a, b, c1 = pl[f - 1]; nn = np.array([-a / G, 1, -b / G]); nn /= np.linalg.norm(nn); steep = math.hypot(a, b) / G
        for po in shapely.get_parts(shapely.polygonize(ls)):
            q = po.representative_point(); w = (np.array([q.x, q.y]) / G - [s[1].start, s[0].start]).astype(int).clip(0, [ww_ - 1, hh_ - 1])
            if lab[w[1], w[0]] != f and po.area < 200 and nd.binary_dilation(lab == f)[w[1], w[0]] == 0: continue
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(po)):
                q3 = [look.get(tuple(np.round(v, 6))) for v in list(t.exterior.coords)[:3]]
                if None in q3: continue
                p3 = np.array([[XZ[i, 0], hv[i, f], XZ[i, 1]] for i in q3]); n3 = np.cross(p3[1] - p3[0], p3[2] - p3[0]); n3 = n3 * (1 if n3[1] > 0 else -1) / max(np.linalg.norm(n3), 1e-9)
                if steep > .08: tx = np.cross([0, 1., 0], nn); tx /= np.linalg.norm(tx); ty = np.cross(nn, tx); uv = np.c_[p3 @ tx, p3 @ ty]
                else: uv = p3[:, [0, 2]]
                put(p3, n3, uv % 500 if np.ptp(uv % 500) < 200 else uv % 487, (8 + (sd >> 3) % 4 if steep > .08 else 12, rs, 0, 0), [[0, 1, 2]]); nroof += 1
    if not nroof: return
    for a, b, l, r in segs:
        if l == r: continue
        pa, pb = XZ[a], XZ[b]; L__ = float(np.hypot(*(pb - pa)))
        za = {f: hv.get((a, f), base) if f else base for f in (l, r)}; zb = {f: hv.get((b, f), base) if f else base for f in (l, r)}
        hi = l if za[l] + zb[l] > za[r] + zb[r] else r; lo_ = r if hi == l else l
        if max(za[hi] - za[lo_], zb[hi] - zb[lo_]) < .12: continue
        nn = np.array([pb[1] - pa[1], 0, -(pb[0] - pa[0])]) / L__; m_ = (pa + pb) / 2; probe = m_ + nn[[0, 2]] * .4; w = (probe / G - [s[1].start, s[0].start]).astype(int).clip(0, [ww_ - 1, hh_ - 1]); w2 = ((m_ - nn[[0, 2]] * .4) / G - [s[1].start, s[0].start]).astype(int).clip(0, [ww_ - 1, hh_ - 1])
        side = (1 if lab[w[1], w[0]] == lo_ else 0) + (-1 if lab[w2[1], w2[0]] == lo_ else 0) + (-1 if lab[w[1], w[0]] == hi else 0) + (1 if lab[w2[1], w2[0]] == hi else 0)
        if side < 0: nn = -nn
        if lo_ == 0: y0a = y0b = float(min(hzG(*pa), hzG(*pb)) - low - .3); y0a = y0b = max(base, y0a)
        else: y0a, y0b = min(za[lo_], za[hi]), min(zb[lo_], zb[hi])
        yh = min(za[hi], zb[hi]) - (y0a if lo_ == 0 else base); v0 = y0a if lo_ == 0 else base
        if abs(za[hi] - zb[hi]) > .5 * L__ and False: yh = 0
        put(np.array([[pa[0], y0a, pa[1]], [pb[0], y0b, pb[1]], [pb[0], zb[hi], pb[1]], [pa[0], za[hi], pa[1]]]), nn, [[0, y0a - v0], [L__, y0b - v0], [L__, zb[hi] - v0], [0, za[hi] - v0]], (st, sd, min(255, int(L__ * 4)), int(np.clip(yh * 8, 1, 254))), [[0, 1, 2], [0, 2, 3]])
        a_, b_, _ = pl[hi - 1]; steep = math.hypot(a_, b_) / G; o = nn[[0, 2]] * (.42 if steep > .08 else .22)  # the roof reaches a little over the wall, with a board at its edge
        if lo_ == 0 or min(za[hi] - za[lo_], zb[hi] - zb[lo_]) > .8:
            dz = (a_ * o[0] + b_ * o[1]) / G; dz = max(-.6, min(.3, dz)); d = (pb - pa) / L__ * min(.2, L__ / 4); qa, qb = pa + o - d, pb + o + d; p4 = np.array([[pa[0], za[hi], pa[1]], [pb[0], zb[hi], pb[1]], [qb[0], zb[hi] + dz, qb[1]], [qa[0], za[hi] + dz, qa[1]]]); n3 = np.cross(p4[1] - p4[0], p4[2] - p4[0]); n3 = n3 * (1 if n3[1] > 0 else -1) / max(np.linalg.norm(n3), 1e-9); put(p4, n3, [[0, 0], [L__, 0], [L__, .4], [0, .4]], (8 + (sd >> 3) % 4 if steep > .08 else 12, rs, 0, 0), [[0, 1, 2], [0, 2, 3]])
            f_ = .24; put(np.array([p4[3] - [0, f_, 0], p4[2] - [0, f_, 0], p4[2], p4[3]]), nn, [[0, 0], [L__, 0], [L__, .24], [0, .24]], (13, sd, 0, 0), [[0, 1, 2], [0, 2, 3]])
            put(np.array([p4[0] - [0, f_, 0], p4[1] - [0, f_, 0], p4[2] - [0, f_, 0], p4[3] - [0, f_, 0]]), np.array([0, -1., 0]), [[0, 0], [L__, 0], [L__, .24], [0, .24]], (13, sd, 0, 0), [[0, 1, 2], [0, 2, 3]])
    OUTL.extend([(XZ[a], XZ[b], 0 in (l, r)) for a, b, l, r in segs]); built.append((round(cx), round(cz), round(area), len(set(lab[lab > 0].tolist())), len(segs), st)); return np.array(P_), np.array(N_), np.array(U_), np.array(Q_), np.array(I_), (cx, cz)
cand = {}
for k in range(nb):
    if (Lb[obs[k]] == k + 1).sum() < 90: continue
    m0, n0_ = len(OUTL), len(built); o = house(k)
    if o is not None: cand[k] = (o, OUTL[m0:], built[n0_])
PORCH = []
for w, st, sd, rk, rs, a, b, t in wname:
    if rs < 0: px = np.asarray(photo[a, b])[:, :, :3][t > 0].astype('f4'); rs = int(np.argsort(((cm.RC - GAMMA(np.median(px, 0))) ** 2).sum(1))[w % 10])
    def rgb(ps):  # the lit half of the photo inside these faces
        x0, z0, x1, z1 = shapely.union_all(ps).bounds; i0, j0 = max(0, int(x0 / G)), max(0, int(z0 / G)); im = np.asarray(photo[j0:int(z1 / G) + 2, i0:int(x1 / G) + 2])[:, :, :3]; m = np.zeros(im.shape[:2], 'u1'); [poly_to(m, q.buffer(-.4) if q.area > 6 and not q.buffer(-.4).is_empty else q, i0, j0) for q in ps]; return tint(im[m > 0])
    def street(x, z, dx, dz):  # is there a street in front?
        if ruled('porch', x, z): return True
        for t in np.arange(3, 30, .7):
            j, i = int((z + dz * t) / G), int((x + dx * t) / G)
            if not (0 <= j < H.shape[0] and 0 <= i < H.shape[1]) or t > 4 and own[j, i] >= 0: return False
            if road[j, i]: return True
        return False
    o = wires.emit(WI[w][2], st, sd, rk, rs, low, DZ, hzG, rgb, street if sum(f[0].area for f in WI[w][2]) < 480 and not PIN_.get(w) else None, PIN_.get(w) or ())
    if o is None: continue
    WNEW.append(o[:6]); WALLS += o[6]; PORCH.extend(o[7])
json.dump([[round(float(v), 2) for v in q[:9]] for q in WALLS], open(f'{P}/walls.json', 'w')); print('buildings from the drawn roofs', len(WNEW), 'triangles', sum(len(o[4]) for o in WNEW), 'outer walls', len(WALLS), 'open porches', len(PORCH)); json.dump([[round(float(v), 2) for v in q] for q in PORCH], open(f'{P}/porches.json', 'w'))
# a new house only stands if it follows the map clearly better than what was there
newz = np.zeros(H.shape, 'f4')
for o, _, _ in cand.values(): p, ix = o[0], o[4]; t = p[ix] + [0, low, 0]; x = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); draw(t[np.abs(x[:, 1]) > .25 * np.linalg.norm(x, axis=1)], range(10 ** 9), newz)
gr2 = sorted(again); gi = {q: i for i, q in enumerate(gr2)}; ck = sorted(cand); ci = {k: i for i, k in enumerate(ck)}; ea, eb = [], []
for k in ck:
    v, c0_ = np.unique(own[obs[k]][Lb[obs[k]] == k + 1], return_counts=True)
    for q, c0__ in zip(v, c0_):
        if q in gi and c0__ > 12: ea.append(ci[k]); eb.append(len(ck) + gi[q])
nn_, lb_ = connected_components(coo_matrix((np.ones(len(ea)), (ea, eb)), (len(ck) + len(gr2),) * 2), directed=False); bef, aft, num = np.zeros(nn_), np.zeros(nn_), np.zeros(nn_); miss = lambda a_, b_: np.minimum(np.abs(a_ - b_), 3)
who = np.zeros(H.shape, 'i4') - 1
for q, i in gi.items(): m = own[sl[q]] == q; who[sl[q]][m] = lb_[len(ck) + i]
for k, i in ci.items(): m = Lb[obs[k]] == k + 1; who[obs[k]][m] = lb_[i]
m = (who >= 0) & (hard | (seen & (H < 1) & (ro < .3))); rb, ra = np.where(ours > 0, ours, Gd), np.where(newz > 0, newz, Gd); bef = np.bincount(who[m], miss(rb, A)[m], nn_); aft = np.bincount(who[m], miss(ra, A)[m], nn_); num = np.bincount(who[m], minlength=nn_); good_ = (aft < .62 * bef) & (bef - aft > .22 * num); NEW, OUTL, built, made = [], [], [], np.zeros(H.shape, bool); back = 0
for k, i in ci.items():
    if good_[lb_[i]]:
        t_ = tint(np.asarray(photo[obs[k]])[:, :, :3][Lb[obs[k]] == k + 1]); Q_ = cand[k][0][3]
        if t_: Q_[(Q_[:, 0] >= 8) & (Q_[:, 0] < 13), 2:4] = t_
        NEW.append(cand[k][0]); OUTL += cand[k][1]; built.append(cand[k][2]); made[obs[k]] |= Lb[obs[k]] == k + 1
for q, i in gi.items():
    if not good_[lb_[len(ck) + i]]: again.discard(q); back += 1
print('better than before', len(NEW), 'of', len(cand), '; old houses that stay after all', back, '; error before', round(float(bef[good_].sum() / num[good_].sum()), 2), 'after', round(float(aft[good_].sum() / num[good_].sum()), 2)); hold[list(again)] = False; hold_ = np.ones(n2 + 1, bool); hold_[list(gone | again)] = False; kept = (own >= 0) & hold_[own]
if LOOK:
    import pickle; pickle.dump(OUTL, open(f'{P}/outl.pkl', 'wb'))
print('built from the map', len(built), 'houses, biggest', sorted(built, key=lambda q: -q[2])[:12])
# ---- move the roofs; the foot of the walls stays, what stood on a roof rises with it
S = np.zeros(n2); [S.__setitem__(k, v) for k, v in shift.items()]; foot = np.full(n2, 1e9); np.minimum.at(foot, g, pos[:, 1]); gr_ = np.array([0.]); gy0 = nd.map_coordinates(Gd, [pos[:, 2] / G - .5, pos[:, 0] / G - .5], order=1, mode='nearest'); mv = (S[g] != 0) & (pos[:, 1] > np.maximum(foot[g] + .9, gy0 + 1.2)); dy = S[g] * mv; dy = np.maximum(dy, np.where(mv, gy0 + 2.2 - pos[:, 1], 0) * (S[g] < 0)); pos[:, 1] += dy
# houses with a measured front keep their walls; every piece of roof behind goes to its own height, and the wall ends that touch it with it
rt = np.nonzero((up > .25) & (ar > .02) & np.isin(tg, list(piece)))[0]
if len(rt):
    N3 = X[rt] / (2 * ar[rt, None]); N3 *= np.where(N3[:, 1:2] < 0, -1, 1); of = (N3 * T[rt, 0]).sum(1); e1 = np.r_[u[tri[rt][:, 0]], u[tri[rt][:, 1]], u[tri[rt][:, 2]]]; e2 = np.tile(np.arange(len(rt)), 3); o = np.argsort(e1); e1, e2 = e1[o], e2[o]; ja, jb = [], []
    for i0, i1 in zip(np.r_[0, np.nonzero(np.diff(e1))[0] + 1], np.r_[np.nonzero(np.diff(e1))[0] + 1, len(e1)]):
        for i in range(i0, i1):
            for j in range(i0, i):
                p, q = e2[i], e2[j]
                if N3[p] @ N3[q] > .995 and abs((N3[p] * T[rt[q], 0]).sum() - of[p]) < .12: ja.append(p); jb.append(q)
    nf, lf = connected_components(coo_matrix((np.ones(len(ja)), (ja, jb)), (len(rt),) * 2), directed=False); zf_, wf_ = np.zeros(H.shape, 'f4'), np.full(H.shape, -1, 'i4'); draw(T[rt], lf, zf_, wf_); k = (wf_ >= 0) & hard; dd = (A - zf_)[k]; id_ = wf_[k]; o = np.argsort(id_); fs = np.zeros(nf); cn = np.bincount(id_, minlength=nf); at_ = np.searchsorted(id_[o], np.arange(nf)); mvd = 0; fronted = set(); lev = np.ones(nf); lev[lf] = N3[:, 1]
    for x_, z_ in FA: j, i = int(z_ / G), int(x_ / G); fronted |= set(np.unique(wf_[max(0, j - 7):j + 8, max(0, i - 7):i + 8]).tolist())
    for f in range(nf):
        if cn[f] < 14: continue
        d = dd[o[at_[f]:at_[f] + cn[f]]]; v = np.median(d)
        if v < 0 and f in fronted and not (v > -1.3 and lev[f] > .996): continue  # behind its measured front a roof sinks no deeper than a parapet stands, and only a flat one
        if abs(v) > .25 and abs(v) < 10 and np.median(np.abs(d - v)) < .6: fs[f] = v; mvd += 1
    su, sn_ = np.zeros(u.max() + 1), np.zeros(u.max() + 1); np.add.at(su, u[tri[rt].ravel()], np.repeat(fs[lf], 3)); np.add.at(sn_, u[tri[rt].ravel()], 1); d2 = (su / np.maximum(sn_, 1))[u]; ph = np.isin(g, list(piece)); d2 = np.where(ph, np.maximum(d2, gy0 + 2.4 - pos[:, 1]) * (d2 != 0), 0); pos[:, 1] += d2; mv |= d2 != 0; dy = dy + d2; print('pieces of roof behind measured fronts moved', mvd, 'of', nf)
wl = mat < 8; q = tri[wl[tri[:, 0]]]; onfoot = ~mv; wf = np.zeros(len(V), bool); has = onfoot[q].any(1); wf[q[has].ravel()] = True; k = wf & mv; V['uv'][k, 1] = np.clip(V['uv'][k, 1].astype(float) + dy[k] * 128, 0, 65535); k = wf & wl & (V['q'][:, 3] < 255); V['q'][k, 3] = np.clip(V['q'][k, 3].astype(float) + dy[k] * 8, 4, 254)
NEW += WNEW; made |= nd.binary_erosion(wmask); 
rv = (mat >= 8) & (mat < 13); tn = np.zeros((n2, 2), 'u1')
for k in range(n2):
    if k < len(sl) and sl[k] is not None and k not in gone and k not in again:
        t_ = tint(np.asarray(photo[sl[k]])[:, :, :3][own[sl[k]] == k])
        if t_: tn[k] = t_
V['q'][rv, 2] = tn[g[rv], 0]; V['q'][rv, 3] = tn[g[rv], 1]
out = np.zeros(n2, bool); out[list(gone | again)] = True; kt = ~out[tg]
# ---- write: old triangles by tile, then the new ones
Vn, In, tiles = [], [], []; vo = io = 0; nt = collections.defaultdict(list); [nt[int(o[5][0] // 512) + 20 * int(o[5][1] // 512)].append(o) for o in NEW]; index = {int((q[0] - 256) // 512) + 20 * int((q[1] - 256) // 512): k for k, q in enumerate(W['tiles'])}
for t in sorted(set(index) | set(nt)):
    ox, oz = (t % 20) * 512 + 256, (t // 20) * 512 + 256; vs, xs = [], []; cnt = 0
    if t in index:
        k = index[t]; f = tri[(til == k) & kt]; us, inv = np.unique(f, return_inverse=True); v = V[us].copy(); v['p'][:, 1] = np.round((pos[us, 1] - 1000 - low) * 32 ).astype('i2'); vs.append(v); xs.append(inv.reshape(-1, 3)); cnt = len(us)
    for p, n_, uv, pr, ix, _ in nt.get(t, []):
        a, b, c1 = p[ix[:, 0]], p[ix[:, 1]], p[ix[:, 2]]; fl = (np.cross(b - a, c1 - a) * n_[ix[:, 0]]).sum(1) < 0; ix = ix.copy(); ix[fl] = ix[fl][:, [0, 2, 1]]; q = np.zeros(len(p), town_io.DT); q['p'][:, 0] = np.round((p[:, 0] - ox) * 64); q['p'][:, 1] = np.round(p[:, 1] * 32 - 32000); q['p'][:, 2] = np.round((p[:, 2] - oz) * 64); q['n'][:, :3] = np.round(n_ * 127); q['uv'] = np.clip(np.round(uv * 128), 0, 65535); q['q'] = pr; vs.append(q); xs.append(ix + cnt); cnt += len(p)
    v, x = np.concatenate(vs), np.concatenate(xs)
    if not len(x): continue
    y = v['p'][:, 1] / 32. + 1000 + low; tiles.append([ox, oz, vo, io, int(x.size), float(y.min()), float(y.max())]); Vn.append(v); In.append(x.ravel()); vo += len(v); io += x.size
print('tiles before', W['tiles'][1], 'now', tiles[1]); Vn, In = np.concatenate(Vn), np.concatenate(In)
raw = Vn.view('u1').reshape(len(Vn), 20); dl = raw.copy(); dl[1:] -= raw[:-1]; i4 = In.astype('i4'); di = i4.copy(); di[1:] -= i4[:-1]; di = np.uint32((di << 1) ^ (di >> 31)); r1 = np.ascontiguousarray(dl.T).tobytes(); r2 = np.ascontiguousarray(di.view('u1').reshape(-1, 4).T).tobytes(); c1, c2 = zlib.compress(r1, 9), zlib.compress(r2, 9); blob = struct.pack('<IIIII', 2, len(r1), len(c1), len(r2), len(c2)) + c1 + c2
for f in ('build_plain.bin', 'build0.bin', 'web/build.bin'): open(f'{P}/{f}', 'wb').write(blob)
W['tiles'] = tiles; W['vertices'] = len(Vn); W['indices'] = len(In)
# ---- what hung on the walls
bad = own.copy(); bad = np.where((own >= 0) & out[own], 1, 0).astype('u1'); bad = cv2.dilate(bad, np.ones((5, 5), 'u1')) & ~cv2.erode(np.uint8(kept), np.ones((3, 3), 'u1')); own2 = np.where(own >= 0, own, 0); far = nd.distance_transform_edt(own < 0, return_distances=False, return_indices=True)
cell = lambda x, z: (int(np.clip(z / G, 0, H.shape[0] - 1)), int(np.clip(x / G, 0, H.shape[1] - 1)))
def lift(x, z): c_ = cell(x, z); f = own[far[0][c_], far[1][c_]]; return S[f] if math.hypot(far[0][c_] - c_[0], far[1][c_] - c_[1]) < 5 else 0
if WALLS:  # what hung on a wall goes to the new wall in the same place
    import scipy.spatial as sp
    WA = np.array(WALLS); WM = (WA[:, :2] + WA[:, 2:4]) / 2; WT = sp.cKDTree(WM); isw = np.zeros(n2, bool); isw[list(wired)] = True
    def onto(x, z, nx, nz, y=None, far_=1.5):
        c_ = cell(x, z); c_ = far[0][c_], far[1][c_]
        if not isw[own[c_]] or math.hypot(c_[0] * G - z, c_[1] * G - x) > 4: return None
        best = None
        for i in WT.query_ball_point([x, z], 32):
            w = WA[i]; d = float((x - w[0]) * w[4] + (z - w[1]) * w[5]); L = math.hypot(w[2] - w[0], w[3] - w[1]); t = float((x - w[0]) * (w[2] - w[0]) + (z - w[1]) * (w[3] - w[1])) / max(L, .01)
            if w[4] * nx + w[5] * nz < .95 or abs(d) > far_ or t < -.1 or t > L + .1 or (y is not None and w[7] < y - .6): continue
            if best is None or abs(d) < abs(best[0]): best = (d, i)
        return (x - best[0] * WA[best[1], 4], z - best[0] * WA[best[1], 5], WA[best[1]]) if best else False
    T_ = W['extra']['trim']; cnt_ = collections.Counter()
    def move(L, f):
        o = []
        for q in L:
            r = f(q)
            if r is None: o.append(('old', q))
            elif r: o.append(('new', r))
        return o
    flat_ = list(json.load(open(f'{P}/pins.json')).values()) if os.path.exists(f'{P}/pins.json') else []
    flat_ += [[*g_['at'], None, g_['w']] for v_ in (json.load(open(f'{P}/slope_split.json')).values() if os.path.exists(f'{P}/slope_split.json') else []) for g_ in v_]
    def f_p(q):  # our invented porch goes where none is known: not at a real one, nor before a front that was drawn from a photograph
        r = onto(q[0], q[1], q[2], q[3])
        if not r or ruled('bare', r[0], r[1]) or any(math.hypot(p[0] - r[0], p[1] - r[1]) < 4.5 for p in PORCH) or any(abs((r[0] - f[0][0]) * f[1][0] + (r[1] - f[0][1]) * f[1][1]) < 2.5 and abs((r[0] - f[0][0]) * f[2][0] + (r[1] - f[0][1]) * f[2][1]) < f[4] / 2 + 1 for f in flat_): return False
        return [round(r[0], 2), round(r[1], 2), *q[2:]]
    def f_g(q): r = onto(q[0], q[1], q[2], q[3]); return r if not r else [round(float(r[2][0] + (r[2][2] - r[2][0]) * r[2][10] / r[2][11]), 2), round(float(r[2][1] + (r[2][3] - r[2][1]) * r[2][10] / r[2][11]), 2), round(float(r[2][4]), 2), round(float(r[2][5]), 2), round(r[2][7], 2), round(float(min(w_[10], w_[11] - w_[10])), 2), round(float(w_[7] - max(w_[6], w_[8])), 2), *q[7:]] if (w_ := r[2])[7] - max(w_[6], w_[8]) > .9 and abs(w_[10] - w_[11] / 2) < .22 * w_[11] and w_[11] < 9.5 else False
    def f_b(q): r = onto((q[0] + q[2]) / 2, (q[1] + q[3]) / 2, q[4], q[5], q[6] - 1); return r if not r else [round(q[0] + r[0] - (q[0] + q[2]) / 2, 2), round(q[1] + r[1] - (q[1] + q[3]) / 2, 2), round(q[2] + r[0] - (q[0] + q[2]) / 2, 2), round(q[3] + r[1] - (q[1] + q[3]) / 2, 2), *q[4:]]
    def f_s(q):
        r = onto(q[1], q[3], q[4], q[5], None, 4.2 if q[0] else 2.)
        if r is False and q[0]:  # a shop's name never gets lost: the nearest wall that looks the same way, a little along or back
            b_ = None
            for i in WT.query_ball_point([q[1], q[3]], 40):
                w = WA[i]; L = math.hypot(w[2] - w[0], w[3] - w[1]); d = float((q[1] - w[0]) * w[4] + (q[3] - w[1]) * w[5])
                if L < 2.6 or w[4] * q[4] + w[5] * q[5] < .9 or abs(d) > 7: continue
                t = float((q[1] - w[0]) * (w[2] - w[0]) + (q[3] - w[1]) * (w[3] - w[1])) / L; m = min(L / 2, q[6] / 2); u = min(max(t, m), L - m); c = abs(u - t) * 1.5 + abs(d)
                if abs(u - t) < 5 and (b_ is None or c < b_[0]): b_ = (c, w[0] + (w[2] - w[0]) * u / L, w[1] + (w[3] - w[1]) * u / L, w)
            r = (b_[1], b_[2], b_[3]) if b_ else r
        return r if not r else [q[0], round(float(r[0]), 2), q[2], round(float(r[1]), 2), *q[4:]]
    KEEP_ = {k: move(v, f_p if k == 'porch' else f_g) for k, v in T_.items()}; KEEP_['balc'] = move(W['extra']['balc'], f_b); KEEP_['signs'] = move(W['signs'], f_s)
    for k in T_: T_[k] = [q for t, q in KEEP_[k] if t == 'old']
    W['extra']['balc'] = [q for t, q in KEEP_['balc'] if t == 'old']; W['signs'] = [q for t, q in KEEP_['signs'] if t == 'old']; print('kept on the new walls', {k: sum(t == 'new' for t, _ in v) for k, v in KEEP_.items()})
    rz = [q for q in W['extra']['roof'] if wz[cell(q[0], q[2])] > 0]; W['extra']['roof'] = [q for q in W['extra']['roof'] if not wz[cell(q[0], q[2])] > 0]
E_ = W['extra']; n0 = len(E_['roof']), len(E_['balc']), len(E_['trim']['porch']), len(E_['trim']['gable']) if 'gable' in E_['trim'] else 0
E_['roof'] = [[q[0], round(q[1] + lift(q[0], q[2]), 2), *q[2:]] for q in E_['roof'] if not bad[cell(q[0], q[2])]]; E_['balc'] = [q for q in E_['balc'] if not bad[cell((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)]]
for q in E_['balc']: q[7] = round(max(2.4, q[7] + lift((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)), 2)
for k in E_['trim']: E_['trim'][k] = [q for q in E_['trim'][k] if not bad[cell(q[0], q[1])]]
for k, v in E_['trim'].items(): print('  trim', k, v[:1])
for k, v in E_['trim'].items():
    if k != 'porch':
        for q in v: q[4] = round(q[4] + lift(q[0], q[1]), 2)
W['signs'] = [q for q in W['signs'] if not bad[cell(q[1], q[3])]]; print('things on roofs, balconies, porches, gables', n0, '->', (len(E_['roof']), len(E_['balc']), len(E_['trim']['porch'])), 'signs', len(W['signs']))
if WALLS:
    for k in E_['trim']: E_['trim'][k] += [q for t, q in KEEP_[k] if t == 'new']
    E_['balc'] += [q for t, q in KEEP_['balc'] if t == 'new']; W['signs'] += [q for t, q in KEEP_['signs'] if t == 'new']; E_['roof'] += [[q[0], round(q[1] + float(wz[cell(q[0], q[2])] - ours[cell(q[0], q[2])]), 2) if ours[cell(q[0], q[2])] > 0 else round(float(wz[cell(q[0], q[2])]), 2), *q[2:]] for q in rz]
json.dump(W, open(f'{P}/world_base.json', 'w'), separators=(',', ':')); shutil.copy(f'{P}/world_base.json', f'{P}/web/world.json')
# ---- the ground map learns where houses stand now
g1 = np.uint8(cv2.resize(np.uint8(out[own2] & (own >= 0)), (W['wide'], W['deep']), interpolation=cv2.INTER_AREA) > 0); m1 = cv2.resize(made.astype('f4'), (W['wide'], W['deep']), interpolation=cv2.INTER_AREA) > .5; k1 = cv2.resize(kept.astype('f4'), (W['wide'], W['deep']), interpolation=cv2.INTER_AREA) > .3
for F in (f'{P}/near_drives.bin', f'{P}/near_base.bin', f'{P}/web/near.bin'):
    K = F.replace('near', 'nearfirst', 1) if 'web' not in F else f'{P}/nearfirst_web.bin'
    if not os.path.exists(K): shutil.copy(F, K)
    b = open(K, 'rb').read(); n_ = struct.unpack_from('<I', b)[0]; hd = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n_)]; p = 4 + n_ * 8; B = []
    for h in hd: B.append(b[p:p + h[1]]); p += h[1]
    c_ = np.frombuffer(zlib.decompress(B[4]), 'u1').reshape(W['deep'], W['wide']).copy(); c_[(c_ == 13) & (g1 > 0) & ~k1] = 0; c_[m1] = 13; B[4] = zlib.compress(c_.tobytes(), 9); hd[4] = (c_.size, len(B[4])); open(F, 'wb').write(struct.pack('<I', n_) + b''.join(struct.pack('<II', *h) for h in hd) + b''.join(B))
print('ground: houses taken', int(((g1 > 0) & ~k1).sum()), 'm2, added', int(m1.sum()), 'm2')
if LOOK: Oz = np.zeros(H.shape, 'f4'); W2, V2, i2, p2, _, _ = town_io.load(P); i2 = np.array(i2); [i2.__setitem__(slice(q[3], q[3] + q[4]), i2[q[3]:q[3] + q[4]] + q[2]) for q in W2['tiles']]; T2 = p2[i2.reshape(-1, 3)]; x = np.cross(T2[:, 1] - T2[:, 0], T2[:, 2] - T2[:, 0]); r = np.nonzero(np.abs(x[:, 1]) > .25 * np.linalg.norm(x, axis=1))[0]; draw(T2[r], r, Oz); O = np.where(Oz > 0, Oz - Gd, 0); np.save(f'{P}/ours.npy', O); d = np.abs(H - O)[hard & (O > 1.5)]; print('now within .5 m', round(float((d < .5).mean()), 3), 'within 1 m', round(float((d < 1).mean()), 3), 'within 1.5', round(float((d < 1.5).mean()), 3))
