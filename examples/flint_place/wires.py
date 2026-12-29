"""Real roofs from the City's drawn roof lines. python wires.py PLACE -> PLACE/wires.pkl
Every building outline (raw/city/v/structures.json) collects the 3D lines that lie in it (rooflines.json: ridges, eaves, dormers, wall corners).
The lines cut the outline into faces, every face gets its plane from the heights drawn at its border. newhouses.py lays the result against the height map and takes the better one."""
import sys, json, math, collections, pickle, numpy as np, shapely, cv2
from shapely.strtree import STRtree
from multiprocessing import Pool
if __name__ == '__main__':
    P = sys.argv[1]; V = f'{P}/raw/city/v/'; Z = np.load(f'{P}/raster.npz'); GR = Z['G'].astype('f4')
    S = json.load(open(V + 'structures.json')); R = json.load(open(V + 'rooflines.json'))
    from scipy import ndimage as nd
    HM = Z['H'].astype('f4'); AM = HM + cv2.resize(GR, (HM.shape[1], HM.shape[0]), interpolation=cv2.INTER_LINEAR); y_, x_ = np.mgrid[-2:3, -2:3].astype('f4'); m_ = nd.uniform_filter(HM, 5); a_ = cv2.filter2D(HM, -1, x_ / 50); b_ = cv2.filter2D(HM, -1, y_ / 50); HD = nd.binary_opening((np.sqrt(np.maximum(nd.uniform_filter(HM * HM, 5) - m_ * m_ - (a_ * a_ + b_ * b_) * 2, 0)) < .22) & (HM > 2), np.ones((3, 3)))
    def cells(f):  # the height map inside a face, a little away from its border
        g = f.buffer(-.3); g = g if g.area > 1.5 else f; b = np.array(g.bounds) * 2; i0, j0, i1, j1 = max(0, int(b[0])), max(0, int(b[1])), min(HM.shape[1], int(b[2]) + 2), min(HM.shape[0], int(b[3]) + 2)
        if i1 <= i0 or j1 <= j0: return np.zeros((0, 3))
        m = np.zeros((j1 - j0, i1 - i0), 'u1')
        for q in shapely.get_parts(g): cv2.fillPoly(m, [np.round((np.array(r.coords) * 2 - [i0, j0] - .5) * 16).astype('i4') for r in [q.exterior, *q.interiors]], 1, shift=4)
        j, i = np.nonzero((m > 0) & HD[j0:j1, i0:i1]); return np.c_[(i + i0 + .5) / 2, (j + j0 + .5) / 2, AM[j + j0, i + i0] - .19]
    def ground(x, z): return cv2.remap(GR, np.float32([[x - .5]]), np.float32([[z - .5]]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0, 0]
    seg = []; src = []
    for o in R:
        for q in o['p']:
            for a, b in zip(q[:-1], q[1:]):
                if a != b: seg.append(a + b); src.append(1 if '2016' in str(o['a']) else 0)
    seg = np.array(seg, float); seg = np.unique(np.round(np.where((seg[:, :1] + seg[:, 1:2] * 1.7 <= seg[:, 3:4] + seg[:, 4:5] * 1.7), seg, seg[:, [3, 4, 5, 0, 1, 2]]), 2), axis=0); mid = (seg[:, :3] + seg[:, 3:]) / 2; print('lines', len(seg)); TR = STRtree(shapely.points(mid[:, :2]))
def poly(o):
    r = [np.array(q)[:, :2] for q in o['p'] if len(q) > 3]
    if not r: return None
    p = shapely.make_valid(shapely.Polygon(r[0], [q for q in r[1:] if shapely.Polygon(r[0]).contains(shapely.Point(q[0]))])); return p if p.area > 6 else None
def crease(f):
    if f.area < 14: return None
    h = cells(f)
    if len(h) < max(40, .35 * f.area * 4): return None
    r = np.random.default_rng(9); h = h[r.permutation(len(h))[:900]]; o = h.mean(0); X = np.c_[h[:, :2] - o[:2], np.ones(len(h))]; z = h[:, 2]
    def best(id_):
        b = (0, None)
        for _ in range(120):
            i = r.choice(id_, 3, replace=False)
            if abs(np.linalg.det(X[i])) < 1: continue
            p = np.linalg.solve(X[i], z[i])
            if math.hypot(p[0], p[1]) > 2.5: continue
            n = (np.abs(X[id_] @ p - z[id_]) < .2).sum()
            if n > b[0]: b = (n, p)
        if b[1] is None: return None
        k = id_[np.abs(X[id_] @ b[1] - z[id_]) < .25]; return np.linalg.lstsq(X[k], z[k], rcond=None)[0]
    a = best(np.arange(len(h)))
    if a is None: return None
    ra = np.abs(X @ a - z); rest = np.nonzero(ra > .35)[0]
    if (ra < .35).mean() > .72 or len(rest) < max(20, .16 * len(h)): return None
    b = best(rest)
    if b is None: return None
    rb = np.abs(X @ b - z); two = np.minimum(ra, rb); d = a - b
    if (two < .35).mean() < .62 or (two < .35).mean() < (ra < .35).mean() + .15 or math.hypot(d[0], d[1]) < .12: return None
    s = X @ d; ok = two < .35; lab_ = ra < rb; far = ok & (np.abs(s) > .15); up = ((s < 0) == lab_)[far].mean() if far.any() else 0
    if max(up, 1 - up) < .88: return None  # the two slopes do not meet in one straight line
    n = d[:2] / math.hypot(d[0], d[1]); c = o[:2] - n * d[2] / math.hypot(d[0], d[1]); t = np.array([-n[1], n[0]]); g = shapely.intersection(f, shapely.LineString([c - t * 90, c + t * 90]))
    g = [q for q in shapely.get_parts(g) if q.geom_type == 'LineString' and q.length > .3]
    if not g: return None
    e = t * .02; o_ = []
    for q in g: q = np.array(q.coords); q = q[np.argsort(q @ t)]; o_.append(shapely.LineString([q[0] - e, q[-1] + e]))
    return shapely.MultiLineString(o_)
def faces(k):
    pg = poly(S[k])
    if pg is None: return None
    ix = TR.query(pg.buffer(.7), 'intersects'); s = seg[ix].copy()
    if len(s) < 3: return k, pg, None
    # corners drawn a hand's breadth apart are one corner
    p2 = np.r_[s[:, :2], s[:, 3:5]]; z2 = np.r_[s[:, 2], s[:, 5]]; from_ = np.arange(len(p2)); D = np.hypot(p2[:, None, 0] - p2[None, :, 0], p2[:, None, 1] - p2[None, :, 1]) if len(p2) < 6000 else None
    if D is None: return k, pg, None
    lab = np.full(len(p2), -1); n = 0; cen = []
    for i in np.argsort(-(D < .2).sum(1), kind='stable'):
        if lab[i] >= 0: continue
        m = (D[i] < .2) & (lab < 0); lab[m] = n; cen.append(p2[m].mean(0)); n += 1
    cen = np.array(cen); m = len(s); ia, ib = lab[:m], lab[m:]; gz = np.array([ground(*c) for c in cen]); topz = np.full(n, -1e9); np.maximum.at(topz, lab, z2)
    low = lambda i, z: (z < gz[i] + .9) & (topz[i] > z + 1.2); keep = (ia != ib) & ~(low(ia, s[:, 2]) & low(ib, s[:, 5]))
    ia, ib, za, zb = ia[keep], ib[keep], s[keep, 2], s[keep, 5]
    if len(ia) < 3: return k, pg, None
    L = shapely.linestrings(np.stack([cen[ia], cen[ib]], 1)); net = shapely.unary_union(L); fs = [f for f in shapely.get_parts(shapely.polygonize(list(shapely.get_parts(net)))) if f.area > .12]
    cov = shapely.union_all(fs).area if fs else 0
    if cov < .86 * pg.area:  # where lines are missing, the outline closes the shape and the height map gives the height
        rim = shapely.snap(shapely.simplify(pg, .15), shapely.MultiPoint(cen), .4).boundary; net = shapely.unary_union([net, rim]); fs = [f for f in shapely.get_parts(shapely.polygonize(list(shapely.get_parts(net)))) if f.area > .12 and pg.buffer(.5).covers(f.representative_point())]
    if not fs: return k, pg, None
    for _ in range(3):  # a ridge or valley that was drawn but does not reach the border: the height map shows it, and it cuts the face there
        more = [l for l in map(crease, fs) if l is not None]
        if not more: break
        net = shapely.unary_union([net, *more]); fs = [f for f in shapely.get_parts(shapely.polygonize(list(shapely.get_parts(net)))) if f.area > .12 and pg.buffer(.5).covers(f.representative_point())]
    T2 = STRtree(L); A3, B3 = np.c_[cen[ia], za], np.c_[cen[ib], zb]
    def zs(p):  # heights drawn at a point
        q = shapely.Point(p); c = T2.query(q, 'dwithin', .1); o = []
        for i in c: d = B3[i, :2] - A3[i, :2]; t = min(1, max(0, float((p - A3[i, :2]) @ d / (d @ d)))); o.append(A3[i, 2] + t * (B3[i, 2] - A3[i, 2]))
        o = sorted(o); r = []
        for v in o:
            if not r or v - r[-1][-1] > .12: r.append([v])
            else: r[-1].append(v)
        return [sum(v) / len(v) for v in r]
    memo = {}; at = lambda p: memo.setdefault((round(p[0], 3), round(p[1], 3)), None) or memo.__setitem__((round(p[0], 3), round(p[1], 3)), zs(np.asarray(p))) or memo[(round(p[0], 3), round(p[1], 3))]
    hp = cells(pg); hi_ = max(za.max(), zb.max(), np.percentile(hp[:, 2], 99) if len(hp) > 40 else -1e9)
    out = []; rng = np.random.default_rng(5)
    for f in fs:
        c = np.array(f.exterior.coords)[:-1]; rings = [c] + [np.array(q.coords)[:-1] for q in f.interiors]; pts, w = [], []
        for ri, q in enumerate(rings):
            for a, b in zip(q, np.roll(q, -1, 0)):
                l = np.hypot(*(b - a)); pts += [a, (a + b) / 2]; w += [min(l, 6) * (1 if ri == 0 else .35)] * 2
        pts, w = np.array(pts), np.array(w); zc = [at(p) for p in pts]; o0 = pts.mean(0); best = None; good = [i for i in range(len(pts)) if zc[i]]
        hc = cells(f); hc = hc[rng.permutation(len(hc))[:400]]; hm = len(hc) >= max(8, .15 * f.area * 4)
        if len(good) < 3 and not hm: continue
        mx = max(1, max(map(len, zc))); ZC = np.full((len(pts), mx), 1e6); [ZC.__setitem__((i, slice(0, len(v))), v) for i, v in enumerate(zc)]; X_ = np.c_[pts - o0, np.ones(len(pts))]
        def score(pl): d = np.abs(ZC - (X_ @ pl)[:, None]).min(1); return float((w * np.clip(1.6 - d / .15, 0, 1)).sum() / w.sum())
        tries = [np.array([0, 0, v]) for v in sorted({round(v, 1) for i in good for v in zc[i]})[-24:]]; pr = w[good] / w[good].sum() if good else None
        for _ in range(0 if len(good) < 3 else 140 if len(good) > 6 else 60):
            t = rng.choice(good, 3, replace=False, p=pr); M = X_[t]
            if abs(np.linalg.det(M)) < .25: continue
            tries.append(np.linalg.solve(M, [zc[i][rng.integers(len(zc[i]))] for i in t]))
        Xh = np.c_[hc[:, :2] - o0, np.ones(len(hc))]
        if hm:
            for _ in range(40):
                t = rng.choice(len(hc), 3, replace=False)
                if abs(np.linalg.det(Xh[t])) > .5: tries.append(np.linalg.solve(Xh[t], hc[t, 2]))
            tries.append(np.array([0, 0, np.median(hc[:, 2])]))
        agree = lambda pl: float(np.clip(1.6 - np.abs(Xh @ pl - hc[:, 2]) / .22, 0, 1).mean()) if hm else 0.
        for pl in tries:
            if math.hypot(pl[0], pl[1]) > 3.2 or (X_ @ pl).max() > hi_ + .8: continue
            sc = score(pl); v = sc + 1.3 * agree(pl) + .012 * min(pl[2] - gz.min(), 14)  # of two that fit, the upper one is the roof
            if best is None or v > best[0]: best = (v, sc, pl)
        if best is None: continue
        pl = best[2]; d = ZC - (X_ @ pl)[:, None]; j = np.abs(d).argmin(1); r = np.abs(d[np.arange(len(pts)), j]); k_ = r < .3
        if k_.sum() >= 3 and np.linalg.matrix_rank(X_[k_], .05) == 3: p2_ = np.linalg.lstsq(X_[k_] * np.sqrt(w[k_])[:, None], ZC[np.arange(len(pts)), j][k_] * np.sqrt(w[k_]), rcond=None)[0]; pl = p2_ if best[1] > .6 and score(p2_) >= best[1] - .02 and agree(p2_) >= agree(pl) - .05 else pl
        if math.hypot(pl[0], pl[1]) < .025: pl = np.array([0, 0, float(pl[0] * 0 + pl[2])])
        out.append((f, pl[0], pl[1], pl[2] - pl[0] * o0[0] - pl[1] * o0[1], best[1], agree(pl) if hm else -1))
    # neighbours in one plane are one face
    par = list(range(len(out)))
    def root(i):
        while par[i] != i: i = par[i]
        return i
    ed = collections.defaultdict(list)
    for i, o in enumerate(out):
        for r in [o[0].exterior, *o[0].interiors]:
            c = [(round(x, 3), round(y, 3)) for x, y in r.coords]; [ed[tuple(sorted((a, b)))].append(i) for a, b in zip(c[:-1], c[1:])]
    for (a, b), q in ed.items():
        if len(q) == 2 and all(abs((out[q[0]][1] - out[q[1]][1]) * p[0] + (out[q[0]][2] - out[q[1]][2]) * p[1] + out[q[0]][3] - out[q[1]][3]) < .07 for p in (a, b)) and math.hypot(out[q[0]][1] - out[q[1]][1], out[q[0]][2] - out[q[1]][2]) < .045: par[root(q[0])] = root(q[1])
    grp = collections.defaultdict(list); [grp[root(i)].append(i) for i in range(len(out))]; res = []
    for q in grp.values():
        b = max(q, key=lambda i: out[i][0].area)
        for g in shapely.get_parts(shapely.union_all([out[i][0] for i in q]) if len(q) > 1 else out[b][0]):
            if g.geom_type == 'Polygon' and g.area > .1: res.append((g, *out[b][1:]))
    # crumbs go to the neighbour with the longest common side, and steps of a hand's breadth along a line are drawn straight
    for _ in range(3):
        sm = [i for i, r in enumerate(res) if r[0].area < .6 or shapely.minimum_rotated_rectangle(r[0]).area > 0 and r[0].area / max(r[0].length, .1) < .15]; hit = False
        for i in sorted(sm, key=lambda i: res[i][0].area):
            if res[i] is None: continue
            best = None
            for j in range(len(res)):
                if j == i or res[j] is None or not res[j][0].intersects(res[i][0]): continue
                l = shapely.intersection(res[j][0].boundary, res[i][0].boundary).length
                if l > .15 and (best is None or l > best[0]): best = (l, j)
            if best:
                g = shapely.union(res[best[1]][0], res[i][0])
                if g.geom_type == 'Polygon': res[best[1]] = (g, *res[best[1]][1:]); res[i] = None; hit = True
        res = [r for r in res if r is not None]
        if not hit: break
    if res:
        g = shapely.coverage_simplify([r[0] for r in res], .3); res = [(q, *r[1:]) for q, r in zip(g, res) if q is not None and q.geom_type == 'Polygon' and not q.is_empty and q.is_valid and q.area > .1]
        hi_ += .6; lo_ = gz.min() + 1.2
        for i, (q, a, b, c, *r_) in enumerate(res):  # no roof higher than the highest line drawn: a slope that shoots past it leans less
            p = np.array(q.exterior.coords); z = a * p[:, 0] + b * p[:, 1] + c; m_ = q.centroid; zm = min(max(a * m_.x + b * m_.y + c, lo_), hi_); up = z.max() - (a * m_.x + b * m_.y + c); dn = (a * m_.x + b * m_.y + c) - z.min()
            f_ = min(1., (hi_ - zm) / max(up, 1e-6), (zm - lo_) / max(dn, 1e-6))
            if f_ < .999: res[i] = (q, a * f_, b * f_, zm - a * f_ * m_.x - b * f_ * m_.y, *r_)
    return k, pg, res
def emit(fs, st, sd, roof, rs, low, dz, hz, rgb=None, street=None, pins=()):
    """one building as triangles: roofs by their planes, walls under the edges (gable walls in one piece), the roof a little over the wall where it is steep.
    (points, normals, uv, (kind, number, a, b), triangles, middle, outer walls [(ax, az, bx, bz, nx, nz, top a, highest, top b)])"""
    F_ = [(shapely.geometry.polygon.orient(f, 1.), a, b, c + dz - low) for f, a, b, c, *_ in fs]; id_ = {}; pt = []
    def node(p):
        k = (round(p[0], 3), round(p[1], 3))
        if k not in id_: id_[k] = len(pt); pt.append((p[0], p[1]))
        return id_[k]
    rings = [[[node(p) for p in q.coords[:-1]] for q in [f.exterior, *f.interiors]] for f, *_ in F_]; P0 = np.array(pt); E = {}
    for f, rr in enumerate(rings, 1):
        for q in rr:
            for a, b in zip(q, q[1:] + q[:1]): E[a, b] = f
    pl = [None] + [(a, b, c) for _, a, b, c in F_]; steep = lambda f: math.hypot(pl[f][0], pl[f][1]); out = [(a, b) for a, b in E if (b, a) not in E]; into, frm = collections.defaultdict(list), collections.defaultdict(list)
    for a, b in out: into[b].append((a, b)); frm[a].append((a, b))
    def nrm(a, b): d = P0[b] - P0[a]; l = math.hypot(*d); return np.array([d[1], -d[0]]) / max(l, 1e-9)
    P1 = P0.copy(); porch = set()
    if street:  # a low roof that leans on a higher wall and falls towards the street: a porch, open under its roof
        for f, rr in enumerate(rings, 1):
            g = F_[f - 1][0]; s_ = steep(f)
            if not (s_ < .8 and 3.5 < g.area < 42): continue
            z_ = lambda p: pl[f][0] * p[0] + pl[f][1] * p[1] + pl[f][2]; ed_ = [(a, b) for q in rr for a, b in zip(q, q[1:] + q[:1])]; o_ = [e for e in ed_ if (e[1], e[0]) not in E]; i_ = [e for e in ed_ if (e[1], e[0]) in E]; ln = lambda e: math.hypot(*(P0[e[1]] - P0[e[0]]))
            if not o_ or not i_: continue
            d = -np.array(pl[f][:2]) / s_ if s_ > .06 else nrm(*max(o_, key=ln)); fall = sum(ln(e) for e in o_ if nrm(*e) @ d > .8); m_ = np.array(g.centroid.coords[0]); eave = min(z_(P0[i]) for e in o_ for i in e) - (hz(*(m_ + d * 1.5)) - low)
            up_ = 0
            for e in i_: h = E[e[1], e[0]]; q = (P0[e[0]] + P0[e[1]]) / 2; up_ += ln(e) * ((pl[h][0] * q[0] + pl[h][1] * q[1] + pl[h][2]) - z_(q) > 1.)
            if fall > 2.2 and up_ > 1.8 and 2. < eave < 3.7 and 1.2 < g.area / max(fall, .1) < 3.6 and street(*m_, *d): porch.add(f)
    for i in range(len(P0)):
        if len(into[i]) != 1 or len(frm[i]) != 1: continue
        e1, e2 = into[i][0], frm[i][0]; n1, n2 = nrm(*e1), nrm(*e2); d1, d2 = [.38 if steep(E[e]) > .08 else .1 for e in (e1, e2)]; M = np.array([n1, n2])
        v = -(n1 * d1 + n2 * d2) / 2 if abs(np.linalg.det(M)) < .3 else np.linalg.solve(M, [-d1, -d2]); l = math.hypot(*v); P1[i] = P0[i] + v * min(1, 1.1 / max(l, 1e-9))
    lean = {}
    for f_ in list(pins) * 2:  # an approved front stays where it is: the wall behind it comes to it
        c_, n_, t_, w_ = np.array(f_[0]), np.array(f_[1]), np.array(f_[2]), f_[4]; nn = set()
        for a, b in out:
            m_ = (P1[a] + P1[b]) / 2 - c_
            if nrm(a, b) @ n_ > .95 and (abs(m_ @ t_) < w_ / 2 + .3 or min((P1[a] - c_) @ t_, (P1[b] - c_) @ t_) < 0 < max((P1[a] - c_) @ t_, (P1[b] - c_) @ t_)) and abs(m_ @ n_) < 1.9: nn |= {a, b}; steep(E[a, b]) > .08 and lean.setdefault(tuple(n_), set()).update((a, b))
        if nn: nn |= {i for i in range(len(P1)) if abs((P1[i] - c_) @ t_) < w_ / 2 + .3 and -.06 < (P1[i] - c_) @ n_ < 1.9}
        for i in nn: P1[i] = P1[i] - n_ * ((P1[i] - c_) @ n_ + .06); P0[i] = P1[i]
    for n_, nn in lean.items():  # the eaves of a slope stand over the front
        for i in nn: P0[i] = P0[i] + np.array(n_) * .35
    for _ in range(6):  # a small piece at the edge must not turn over
        bad = [rr for f, rr in enumerate(rings, 1) if not (lambda g: g.is_valid and g.exterior.is_ccw and g.area > .35 * F_[f - 1][0].area)(shapely.Polygon(P1[rr[0]], [P1[q] for q in rr[1:]]))]
        if not bad: break
        for rr in bad:
            for q in rr: P1[q] = P0[q]
    at = collections.defaultdict(set); [at[i].add(f) for f, rr in enumerate(rings, 1) for q in rr for i in q]; zf = lambda p, f: pl[f][0] * p[0] + pl[f][1] * p[1] + pl[f][2]; hv = {}
    for i, ff in at.items():
        o = sorted((zf(P1[i], f), f) for f in ff); grp = [[o[0]]]
        for v in o[1:]: (grp[-1].append(v) if v[0] - grp[-1][-1][0] < .3 else grp.append([v]))
        for g_ in grp:
            for _, f in g_: hv[i, f] = sum(v[0] for v in g_) / len(g_)
    P_, N_, U_, Q_, I_, WL = [], [], [], [], [], []; gz = [hz(*P1[a]) - low for e in out for a in e]
    if not gz: return None
    base = min(gz) - .3
    def put(p_, n_, u_, q_, t_): o = len(P_); P_.extend(p_); N_.extend([n_] * len(p_)); U_.extend(u_); Q_.extend([q_] * len(p_)); I_.extend([[o + v for v in t] for t in t_])
    kind = lambda f: 12 if steep(f) <= .08 else roof; tone = [(0, 0)] * len(pl)
    if rgb:  # flat roofs each have their own colour, the slopes of a house share one
        s_ = [f for f in range(1, len(pl)) if steep(f) > .08]; c_ = rgb([F_[f - 1][0] for f in s_]) if s_ else None
        for f in range(1, len(pl)): c = c_ if steep(f) > .08 else rgb([F_[f - 1][0]]); tone[f] = c or (0, 0)
    for f, rr in enumerate(rings, 1):
        g = shapely.Polygon(P1[rr[0]], [P1[q] for q in rr[1:]]); look = {(round(P1[i][0], 6), round(P1[i][1], 6)): i for q in rr for i in q}; nn = np.array([-pl[f][0], 1, -pl[f][1]]); nn /= np.linalg.norm(nn)
        if not g.is_valid: continue
        tr = []
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)):
            q3 = [look.get((round(v[0], 6), round(v[1], 6))) for v in list(t.exterior.coords)[:3]]
            if None not in q3: tr.append(q3)
        if not tr: continue
        us = sorted({i for t in tr for i in t}); nr = {i: k for k, i in enumerate(us)}; p3 = np.array([[P1[i][0], hv[i, f], P1[i][1]] for i in us])
        if steep(f) > .08: tx = np.cross([0, 1., 0], nn); tx /= np.linalg.norm(tx); uv = np.c_[p3 @ tx, p3 @ np.cross(nn, tx)]
        else: uv = p3[:, [0, 2]]
        uv = uv - np.floor(uv.min(0) / 8) * 8; put(p3, nn, uv, (kind(f), rs, *tone[f]), [[nr[i] for i in t] for t in tr])
    wall = lambda L, h: (st, sd, min(255, max(1, int(L * 4))), int(np.clip(h * 8, 1, 254)))
    for (a, b), f in E.items():  # steps between two roofs
        o = E.get((b, a), 0)
        if not o or o == f or a > b: continue
        za, zb, ya, yb = hv[a, f], hv[b, f], hv[a, o], hv[b, o]; p, q = P1[a], P1[b]; d = q - p; L = math.hypot(*d)
        if L < .04: continue
        n = np.array([d[1], 0, -d[0]]) / L
        if (f in porch) != (o in porch):  # the house wall behind a porch, from its floor to the higher roof; its face looks into the porch
            fl = max(base, min(hz(*p), hz(*q)) - low - .3); ta, tb = max(za, ya), max(zb, yb)
            if f in porch: n = -n
            put(np.array([[p[0], fl, p[1]], [q[0], fl, q[1]], [q[0], tb, q[1]], [p[0], ta, p[1]]]), n, [[0, 0], [L, 0], [L, tb - fl], [0, ta - fl]], wall(L, min(ta, tb) - fl), [[0, 1, 2], [0, 2, 3]]); continue
        if max(abs(za - ya), abs(zb - yb)) < .12: continue
        if za + zb < ya + yb: za, zb, ya, yb, n = ya, yb, za, zb, -n
        ya, yb = min(ya, za), min(yb, zb)
        put(np.array([[p[0], ya, p[1]], [q[0], yb, q[1]], [q[0], zb, q[1]], [p[0], za, p[1]]]), n, [[0, ya - base], [L, yb - base], [L, zb - base], [0, za - base]], wall(L, min(za, zb) - base), [[0, 1, 2], [0, 2, 3]])
    nxt = {a: e[0][1] for a, e in frm.items() if len(e) == 1 and len(into[a]) == 1}; prv = {b: e[0][0] for b, e in into.items() if len(e) == 1 and len(frm[b]) == 1}; done = set()
    def dirn(a, b): d = P1[b] - P1[a]; return d / max(math.hypot(*d), 1e-9)
    def on(a, b): c = nxt.get(b); return c if c is not None and (b, c) in E and dirn(a, b) @ dirn(b, c) > .9986 and abs(hv[b, E[a, b]] - hv[b, E[b, c]]) < 1.7 and (E[a, b] in porch) == (E[b, c] in porch) else None
    def bk(a, b): c = prv.get(a); return c if c is not None and (c, a) in E and on(c, a) == b else None
    for e in out:
        if e in done: continue
        a, b = e; n_ = 0
        while bk(a, b) is not None and n_ < 400 and (bk(a, b), a) != e: a, b = bk(a, b), a; n_ += 1
        while (a, b) in done and (c := on(a, b)) is not None and (b, c) != e: a, b = b, c
        if (a, b) in done: a, b = e
        zz = [hv[a, E[a, b]], hv[b, E[a, b]]]; run = [(a, b)]; done.add((a, b))  # one straight wall, also where the roof above it steps by less than half a storey
        while (c := on(*run[-1])) is not None and (run[-1][1], c) not in done and sum(math.hypot(*(P1[q] - P1[p])) for p, q in run) < 58:
            b_ = run[-1][1]; z2 = [hv[b_, E[b_, c]], hv[c, E[b_, c]]]
            if max(zz + z2) - min(zz + z2) > 1.9 and abs(z2[0] - hv[b_, E[run[-1]]]) > .15: break
            zz += z2; run.append((b_, c)); done.add(run[-1])
        p, q = P1[run[0][0]], P1[run[-1][1]]; d = q - p; L = math.hypot(*d)
        if L < .05: continue
        d /= L; n = np.array([d[1], 0, -d[0]]); y0 = max(base, min(hz(*P1[i]) for e_ in run for i in e_) - low - .3); T = [(0., hv[run[0][0], E[run[0]]])]; [T.append(v_) for x, y in run for v_ in ((float((P1[x] - p) @ d), hv[x, E[x, y]]), (float((P1[y] - p) @ d), hv[y, E[x, y]])) if abs(v_[0] - T[-1][0]) + abs(v_[1] - T[-1][1]) > .02]
        k = 1
        while k < len(T) - 1: (t0, z0), (t1, z1), (t2, z2) = T[k - 1:k + 2]; (T.pop(k) if abs(z0 + (z2 - z0) * (t1 - t0) / max(t2 - t0, 1e-6) - z1) < .04 else None) is None and (k := k + 1)
        if E[run[0]] in porch and all(E[e_] in porch for e_ in run):  # posts, a rail and a floor in place of a wall
            fl = y0 + .3 + .35; k_ = max(1, round(L / 2.3)); zt = lambda t: float(np.interp(t, [v[0] for v in T], [v[1] for v in T]))
            def bar(t0, t1, y_0, y_1, w_=.1, off=0.):
                A_, B_ = p + d * t0 - n[[0, 2]] * off, p + d * t1 - n[[0, 2]] * off; I2 = -n[[0, 2]] * w_
                for u0, u1, nn in ((A_, B_, n), (B_ + I2, A_ + I2, -n), (A_ + I2, A_, np.array([-d[0], 0, -d[1]])), (B_, B_ + I2, np.array([d[0], 0, d[1]]))): put(np.array([[u0[0], y_0, u0[1]], [u1[0], y_0, u1[1]], [u1[0], y_1, u1[1]], [u0[0], y_1, u0[1]]]), nn, [[0, 0], [.2, 0], [.2, .2], [0, .2]], (13, sd, 0, 0), [[0, 1, 2], [0, 2, 3]])
            for j in range(k_ + 1): t = min(L - .13, max(0., L * j / k_ - .06)); bar(t, t + .13, fl - .1, max(fl + 1.8, zt(t)), .13)
            bar(0, L, min(zt(0), zt(L)) - .24, min(zt(0), zt(L)), .1); bar(0, L, y0, fl, .08)
            gate = int(k_ // 2) if L > 2.6 else -1
            for j in range(k_):
                if j != gate: a0, a1 = L * j / k_ + .1, L * (j + 1) / k_ - .1; bar(a0, a1, fl + .82, fl + .9, .07, .03); bar(a0, a1, fl + .12, fl + .18, .06, .03); [bar(t, t + .035, fl + .18, fl + .82, .035, .045) for t in np.arange(a0 + .1, a1 - .05, .16)]
            continue
        yh = min(z for _, z in T) - y0; V_, U2, X_ = [], [], []
        for t, z in T: x = p + d * t; V_ += [[x[0], y0, x[1]], [x[0], max(z, y0 + .05), x[1]]]; U2 += [[t, 0], [t, max(z - y0, .05)]]
        for j in range(len(T) - 1): X_ += [[2 * j, 2 * j + 2, 2 * j + 3], [2 * j, 2 * j + 3, 2 * j + 1]]
        put(np.array(V_), n, U2, wall(L, yh), X_); tp = max(range(len(T)), key=lambda j: T[j][1]); WL.append((*p, *q, n[0], n[2], T[0][1] + low, T[tp][1] + low, T[-1][1] + low, y0 + low, T[tp][0], L))
    seen_ = set(); d0 = lambda a, b: (P0[b] - P0[a]) / max(math.hypot(*(P0[b] - P0[a])), 1e-9)
    for e in out:  # what of the roof stands over the wall, with a board at its edge (one piece along a straight edge)
        if e in seen_: continue
        a, b = e; f = E[e]; seen_.add(e); lone = lambda i: len(into[i]) == 1 and len(frm[i]) == 1; same = lambda p, q: E.get(q) == f and q not in seen_ and d0(*p) @ d0(*q) > .9995 and dirn(*p) @ dirn(*q) > .9995
        while b in nxt and lone(b) and same((a, b), (b, nxt[b])): seen_.add((b, nxt[b])); b = nxt[b]
        while a in prv and lone(a) and same((prv[a], a), (prv[a], a)) and d0(prv[a], a) @ d0(a, b) > .9995 and dirn(prv[a], a) @ dirn(a, b) > .9995: seen_.add((prv[a], a)); a = prv[a]
        oa, ob = P0[a], P0[b]
        if math.hypot(*(oa - P1[a])) + math.hypot(*(ob - P1[b])) < .06: continue
        za, zb, L = zf(oa, f), zf(ob, f), math.hypot(*(ob - oa)); p4 = np.array([[P1[a][0], hv[a, f], P1[a][1]], [P1[b][0], hv[b, f], P1[b][1]], [ob[0], zb, ob[1]], [oa[0], za, oa[1]]]); nn = np.array([-pl[f][0], 1, -pl[f][1]]); nn /= np.linalg.norm(nn); n = nrm(a, b); n = np.array([n[0], 0, n[1]]); dn = np.array([0, .22, 0])
        put(p4, nn, [[0, 0], [L, 0], [L, .4], [0, .4]], (kind(f), rs, *tone[f]), [[0, 1, 2], [0, 2, 3]]); put(np.array([p4[3] - dn, p4[2] - dn, p4[2], p4[3]]), n, [[0, 0], [L, 0], [L, .22], [0, .22]], (13, sd, 0, 0), [[0, 1, 2], [0, 2, 3]])
    for f in porch:  # its floor
        rr = rings[f - 1]; g = shapely.Polygon(P1[rr[0]]); y_ = max(base, min(hz(*P1[i]) for i in rr[0]) - low - .3) + .65
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)) if g.is_valid else []: c = np.array(t.exterior.coords)[:3]; put(np.c_[c[:, 0], np.full(3, y_), c[:, 1]], np.array([0, 1., 0]), (c % 100).tolist(), (13, sd, 0, 0), [[0, 1, 2]])
    if not I_: return None
    P_ = np.array(P_, float); return P_, np.array(N_, float), np.array(U_, float), np.array(Q_), np.array(I_), tuple(P0.mean(0)), WL, [(*F_[f - 1][0].centroid.coords[0], *(max((nrm(a, b) for q in rings[f - 1] for a, b in zip(q, q[1:] + q[:1]) if (b, a) not in E), key=lambda n: -n @ np.array(pl[f][:2])))) for f in porch]
if __name__ == '__main__':
    with Pool(14) as po: O = [o for o in po.imap(faces, range(len(S)), chunksize=8) if o]
    pickle.dump(O, open(f'{P}/wires.pkl', 'wb')); n = [len(o[2]) for o in O if o[2]]; print('buildings', len(O), 'with roof lines', len(n), 'faces', sum(n), 'faces whose border fits', np.mean([f[4] > .8 for o in O if o[2] for f in o[2]]).round(3))
