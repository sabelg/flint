"""The look of a building from the year it was built (County map, countymap.py), where no photograph shows it. python years.py PLACE   (after newhouses.py, before cityground.py)
Aspen's building periods: to 1915 miners' houses in painted boards | 1916-45 log and board cabins | 1946-59 first ski houses | 1960-79 chalets and lodges, dark wood on stone | 1980-94 plaster and boards | 1995-2009 timber and stone | from 2010 flat modern walls with tall glass (style 7).
Buildings of one complex (same year, close together, same size) get one look. Fronts drawn from photographs, shops and photographed walls stay as they are."""
import sys, json, math, collections, shutil, numpy as np, cv2, shapely, town_io, city_model as cm
from shapely.strtree import STRtree
P = sys.argv[1]; W, V, ii, pos, _, old = town_io.load(P); HS = np.array(cm.HS).T; G = 4
import os, time
raw_ = json.load(open(f'{P}/raw/city/c/years.json')); A_ = [(i, shapely.Polygon(o['p'][0]).buffer(0), o['a'].get('yr_built', 0), o['a']) for i, o in enumerate(raw_) if len(o['p'][0]) > 3]; A_ = [q for q in A_ if q[1].geom_type == 'Polygon' and q[1].area > 12]; S = [(p, int(y), a) for _, p, y, a in A_ if 1870 < y < 2030]; U_ = [q for q in A_ if not 1870 < q[2] < 2030]; how = collections.Counter()
TK = STRtree([p for p, _, _ in S]); YK = np.array([y for _, y, _ in S])
def found():
    """the buildings without a year: papers of a condominium first, then the City's old air photos (dating.py) with whole groups voting together, then the main house they belong to"""
    C_ = [(shapely.union_all([shapely.Polygon(r).buffer(0) for r in o['p'] if len(r) > 3]), time.gmtime(o['a']['recpt_date'] / 1000).tm_year, o['a'].get('name', '')) for o in json.load(open(f'{P}/raw/city/c/condos.json')) if o['a'].get('recpt_date')]; CT = STRtree([c[0] for c in C_])
    d_ = [abs(C_[int(k)][1] - y) for p, y, _ in S for k in CT.query(p.representative_point()) if C_[int(k)][0].covers(p.representative_point()) and y > 1965]; print('condominium papers against known years: within 5 years', round(float(np.mean(np.array(d_) <= 5)), 2), 'of', len(d_))
    LL = json.load(open(f'{P}/dated.json')) if os.path.exists(f'{P}/dated.json') else {}; big = [q for q in U_ if q[1].area > 70]; TB = STRtree([q[1] for q in big]); pr = list(range(len(big))); year = {}
    def rt_(i):
        while pr[i] != i: pr[i] = pr[pr[i]]; i = pr[i]
        return i
    for i, q in enumerate(big):
        for j in TB.query(q[1].buffer(22)):
            j = int(j); a = sorted((q[1].area, big[j][1].area))
            if j > i and q[1].distance(big[j][1]) < 22 and a[0] / a[1] > .6: pr[rt_(j)] = rt_(i)
    G_ = collections.defaultdict(list); [G_[rt_(i)].append(i) for i in range(len(big))]
    for g_ in G_.values():
        pa = [C_[int(k)][1] for i in g_ for k in CT.query(big[i][1].representative_point()) if C_[int(k)][0].covers(big[i][1].representative_point())]; y = None; s_ = 0
        if pa: y = int(np.median(pa)); how['condominium papers'] += len(g_)
        else:
            v = collections.defaultdict(float); [v.__setitem__(a, v[a] + b) for i in g_ for a, b in LL.get(str(big[i][0]), [])]; ys = sorted(v)
            if len(ys) > 5:
                n_ = max(1, len(g_)) ** .5; w = np.array([v[a] for a in ys]) / n_; sc = np.array([-w[:k].sum() + w[k:].sum() for k in range(len(ys) + 1)]); k = int(sc.argmax()); s_ = float(np.sort(sc)[-1] - np.sort(sc)[-2]); lo, hi = (1955 if k == 0 else ys[k - 1]), (ys[k] if k < len(ys) else 2024)
                m_ = shapely.union_all([big[i][1] for i in g_]); nb = [YK[int(k_)] for k_ in TK.query(m_.buffer(60)) if S[int(k_)][0].distance(m_) < 60 and lo - 1 <= YK[int(k_)] <= hi + 1]
                if s_ > 1.2 or len(g_) > 3 or nb: y = int(np.median(nb)) if nb else (lo + hi + 1) // 2; how['old air photos'] += len(g_)
        if y is None and any((big[i][3].get('source') or '')[:4] in ('2018', '2021', '2022', '2025') for i in g_): y = 2016; how['new in a recent survey'] += len(g_)
        if y is not None: [year.__setitem__(i, y) for i in g_]
    N = [(big[i][1], y, dict(guess=1)) for i, y in year.items()]; both = S + N; TT = STRtree([p for p, _, _ in both]); left = 0
    for q in U_:
        if q[1].area > 70 and any(big[i][0] == q[0] for i in year): continue
        k = [int(j) for j in TT.query(q[1].buffer(30 if q[1].area >= 90 else 90))]; k = sorted(k, key=lambda j: both[j][0].distance(q[1]))[:1]
        if k and both[k[0]][0].distance(q[1]) < (90 if q[1].area < 90 else 14): N.append((q[1], both[k[0]][1], dict(of=k[0]))); how['belongs to the house beside it'] += 1
        else: left += 1
    how['still unknown'] = left; return N
SEEN = [tuple(map(float, l.split('%')[0].split()[:3])) for l in open(f'{P}/years_seen.txt') if l.split('%')[0].strip()] if os.path.exists(f'{P}/years_seen.txt') else []
for x_, z_, y_ in SEEN:  # dates read by eye from the air photos
    k_ = next((k for k, q in enumerate(U_) if q[1].distance(shapely.Point(x_, z_)) < .5), None)
    if k_ is not None: q = U_.pop(k_); S.append((q[1], int(y_), dict(guess=1))); how['read from the air photos'] += 1
    else:  # a new house where the County still has the one before it
        S = [q for q in S if not q[0].contains(shapely.Point(x_, z_))]; S.append((shapely.Point(x_, z_).buffer(5), int(y_), dict(guess=1))); how['new since the County\'s map'] += 1
kn_ = len(S); new_ = found() if os.path.exists(f'{P}/raw/city/c/condos.json') else []; S += [q for q in new_]; print('years found', dict(how))
T = STRtree([p for p, _, _ in S]); par = list(range(len(S)))
def root(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
for i, (p, y, _) in enumerate(S):
    for j in T.query(p.buffer(14)):
        if j <= i or S[j][1] != y: continue
        d = p.distance(S[j][0]); a = sorted((p.area, S[j][0].area))
        if S[i][2].get('of') == j or S[j][2].get('of') == i or d < .6 or (y > 1955 and d < 14 and a[0] / a[1] > .72 and a[0] > 60): par[root(int(j))] = root(i)
H, D = W['deep'] * G // 2, W['wide'] * G // 2; lab = np.zeros((H, D), 'i4')  # half metres
for i, (p, _, _) in enumerate(S): cv2.fillPoly(lab, [np.round((np.array(p.exterior.coords) * 2 - .5) * 16).astype('i4')], i + 1, shift=4)
from scipy import ndimage as nd
dd_, ix_ = nd.distance_transform_edt(lab == 0, return_indices=True); lab = np.where(dd_ < 9, lab[ix_[0], ix_[1]], 0); del dd_, ix_  # a wall up to 4 m outside a drawn outline belongs to it
def at(x, z): return lab[np.clip((np.asarray(z) * 2).astype(int), 0, H - 1), np.clip((np.asarray(x) * 2).astype(int), 0, D - 1)] - 1
def period(y): return next(k for k, e in enumerate((1915, 1945, 1959, 1979, 1994, 2009, 9999)) if y <= e)
x, y, z = HS[:, 0], HS[:, 1], HS[:, 2]; col = (z * 5.99).astype(int); F = np.zeros(256, bool)
LOOKS = [  # per period: (share, style, which of the 256 numbers fit)
    [(1., 3, (y < .45) & np.isin(col, (0, 1, 2, 5, 4)) & (x < .72))],
    [(.45, 5, x < .6), (.55, 3, (y < .45) & np.isin(col, (0, 2, 3, 4)))],
    [(.6, 4, x < .72), (.4, 6, y > .3)],
    [(.55, 4, (x > .5) & (y < .8)), (.33, 6, y > .5), (.12, 3, np.isin(col, (3, 4, 5)))],
    [(.42, 6, F | True), (.33, 3, np.isin(col, (1, 2, 5))), (.25, 4, F | True)],
    [(.42, 4, x > .5), (.26, 5, F | True), (.18, 6, z > .4), (.14, 3, np.isin(col, (1, 3, 5)))],
    [(1., 7, F | True)]]
q = V['q']; st = q[:, 0] & 63; own = (q[:, 0] & 64) > 0; n = V['n'] / 127.
sel = np.nonzero((st >= 3) & (st < 7) & ~own & (np.abs(n[:, 1]) < .35) & ~((st == 5) & (q[:, 2] == 4) & (q[:, 3] == 60)))[0]; h = at(pos[sel, 0] - n[sel, 0] * 1.1, pos[sel, 2] - n[sel, 2] * 1.1)
rt = np.array([root(i) for i in range(len(S))]); ok = h >= 0; sel, h = sel[ok], h[ok]; g = rt[h]; new = {}; cnt = collections.Counter(); same = 0; per = collections.Counter()
for r in np.unique(g):
    k = sel[g == r]; pr = period(S[r][1]); (s0, sd0), _ = collections.Counter(zip(st[k].tolist(), q[k, 1].tolist())).most_common(1)[0]; L = LOOKS[pr]
    fit = next((l for l in L if l[1] == s0 and l[2][sd0]), None); rnd = np.random.default_rng(int(r) * 7 + 3)
    if fit: new[r] = (s0, sd0); same += 1
    else: l = L[int(rnd.choice(len(L), p=[a[0] for a in L]))]; new[r] = (l[1], int(rnd.choice(np.nonzero(l[2])[0])))
    cnt[new[r][0]] += 1; per[pr] += 1
a = np.array([new[r] for r in g], 'u1').reshape(-1, 2); q[sel, 0] = (q[sel, 0] & 192) | a[:, 0]; q[sel, 1] = a[:, 1]; E = W['extra']; mv = 0
def fix(L, xz, nn, si, ti=None):
    global mv
    for b in L:
        X, Z = xz(b); N = nn(b); k = int(at([X - N[0] * .9], [Z - N[1] * .9])[0])
        if k < 0 or rt[k] not in new: continue
        b[si] = float(new[rt[k]][1]); mv += 1
        if ti is not None and 3 <= b[ti] <= 7: b[ti] = float(new[rt[k]][0])
fix(E['balc'], lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), lambda b: b[4:6], 8, 10); [fix(E['trim'][k], lambda b: b[:2], lambda b: b[2:4], 7) for k in E['trim']]
late = 0
for k_ in E['trim']:  # a carved porch or gable of our own belongs to a miner's house, not to a ski lodge
    o_ = []
    for b in E['trim'][k_]:
        k = int(at([b[0] - b[2] * .9], [b[1] - b[3] * .9])[0])
        if k >= 0 and S[k][1] > 1915: late += 1
        else: o_.append(b)
    E['trim'][k_] = o_
print('carved porches and gables taken off younger houses', late)
town_io.save(P, V, old); [shutil.copy(f'{P}/web/build.bin', f'{P}/{f}') for f in ('build_plain.bin', 'build0.bin')]; json.dump(W, open(f'{P}/world_base.json', 'w'), separators=(',', ':')); shutil.copy(f'{P}/world_base.json', f'{P}/web/world.json')
wl = np.nonzero((st >= 3) & (st < 7) & ~own)[0]; print('buildings with a year', len(S), 'looks', len(new), 'already right', same, 'style now', dict(cnt), 'per period', [per[k] for k in range(7)], 'share of house walls', round(len(sel) / max(len(wl), 1), 2), 'balconies and trims', mv)
