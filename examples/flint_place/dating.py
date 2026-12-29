"""When a building without a year first stands in the City's air photos (oldphotos.py). Learnt on the buildings whose year the County knows, tried on those it has not seen. python dating.py PLACE -> PLACE/dated.json {index in years.json: [from, to]}"""
import sys, json, glob, os, collections, numpy as np, cv2, shapely
P = sys.argv[1]; Y = json.load(open(f'{P}/raw/city/c/years.json')); S = [(shapely.Polygon(o['p'][0]).buffer(0) if len(o['p'][0]) > 3 else None, o['a'].get('yr_built', 0)) for o in Y]
F = sorted(glob.glob(f'{P}/raw/old/*.jpg')); yr = [int(os.path.basename(f)[:4]) for f in F]; I = {}; GR = {}
for y, f in zip(yr, F): m = cv2.imread(f, 0); I[y] = m; b = cv2.GaussianBlur(m, (0, 0), .8).astype('f4'); GR[y] = (cv2.Sobel(b, cv2.CV_32F, 1, 0) / 4, cv2.Sobel(b, cv2.CV_32F, 0, 1) / 4)
W, D = I[yr[-1]].shape[::-1]; LAST = [y for y in (2024, 2020) if y in I]
def outline(p):
    q = np.array(p.exterior.coords); o = []; n = []
    for a, b in zip(q[:-1], q[1:]):
        l = float(np.hypot(*(b - a)))
        if l < .8: continue
        k = max(1, int(l)); t = (np.arange(k) + .5)[:, None] / k; o.append(a + (b - a) * t); n.append(np.tile([(b - a)[1] / l, -(b - a)[0] / l], (k, 1)))
    return (np.concatenate(o), np.concatenate(n)) if o else (None, None)
def feats(p):
    """per year: how well the outline is drawn by edges in the photo, how the patch agrees with the newest photos, how the roof differs from around it"""
    q, n = outline(p)
    if q is None: return None
    x0, z0, x1, z1 = p.bounds; m = 12; X0, Z0, X1, Z1 = int(x0) - m, int(z0) - m, int(x1) + m, int(z1) + m
    if X0 < 8 or Z0 < 8 or X1 > W - 8 or Z1 > D - 8 or max(X1 - X0, Z1 - Z0) > 260: return None
    R = 6; sh = [(a, b) for a in range(-R, R + 1) for b in range(-R, R + 1)]; out = {}; mk = np.zeros((Z1 - Z0, X1 - X0), 'u1'); cv2.fillPoly(mk, [np.int32(np.round((np.array(p.exterior.coords) - [X0, Z0]) * 16 - 8))], 1, cv2.LINE_8, 4); ring = cv2.dilate(mk, np.ones((9, 9))) - cv2.dilate(mk, np.ones((3, 3))); ref = {y: [g[Z0:Z1, X0:X1] for g in GR[y]] for y in LAST}
    zone = cv2.dilate(mk, np.ones((5, 5))) > 0
    for y in yr:
        pt = I[y][Z0:Z1, X0:X1]
        if (pt < 5).mean() > .2: continue
        gx, gz = GR[y]; E = np.zeros(len(sh)); mag = np.hypot(gx[Z0:Z1, X0:X1], gz[Z0:Z1, X0:X1]); mm = float(mag.mean()) + .5
        for k, (a, b) in enumerate(sh): u = np.floor(q[:, 0] + a).astype(int); v = np.floor(q[:, 1] + b).astype(int); E[k] = np.minimum(np.abs(gx[v, u] * n[:, 0] + gz[v, u] * n[:, 1]), 40).mean()
        b = int(E.argmax()); a_, b_ = sh[b]; cc = []
        for r in LAST:  # the picture against today's, a few metres around
            if r == y: continue
            g0 = np.hypot(*ref[r]) * zone; g0 = np.minimum(g0, 40); best = -1
            for a in range(-6, 7, 2):
                for c in range(-6, 7, 2):
                    g1 = np.minimum(np.hypot(gx[Z0 + c:Z1 + c, X0 + a:X1 + a], gz[Z0 + c:Z1 + c, X0 + a:X1 + a]), 40); s, t = g0[zone], g1[zone]; best = max(best, float(np.corrcoef(s, t)[0, 1]) if s.std() > .1 and t.std() > .1 else 0)
            cc.append(best)
        M = np.roll(np.roll(mk, b_, 0), a_, 1) > 0; G = np.roll(np.roll(ring, b_, 0), a_, 1) > 0; i_, o_ = pt[M], pt[G]
        out[y] = [E.max() / mm, (E.max() - E.mean()) / (E.std() + .1), E.max(), np.hypot(a_, b_), max(cc or [0]), float(np.mean(cc or [0])), abs(float(i_.mean()) - float(o_.mean())) if i_.size and o_.size else 0, float(i_.std()) if i_.size else 0, float(o_.std()) if o_.size else 0, float(mag[M].mean()) if M.any() else 0, np.sqrt(p.area), y]
    return out
rng = np.random.default_rng(1); K = [i for i, (p, y) in enumerate(S) if p is not None and p.geom_type == 'Polygon' and p.area > 70 and 1870 < y < 2024]; U = [i for i, (p, y) in enumerate(S) if p is not None and p.geom_type == 'Polygon' and p.area > 70 and not 1870 < y < 2030]; FE = {i: feats(S[i][0]) for i in K + U}; print('known', len(K), 'unknown', len(U), 'photos', yr)
def table(ids, margin=1):
    X, L, w = [], [], []
    for i in ids:
        for y, f in (FE[i] or {}).items():
            if y == LAST[0] or abs(y - S[i][1]) <= margin: continue
            X.append(f); L.append(int(S[i][1] < y)); w.append((i, y))
    return np.float32(X), np.int32(L), w
rng.shuffle(K); fold = np.array_split(np.array(K), 4)
def fit(ids):
    X, L, _ = table(ids); n0, n1 = np.nonzero(L == 0)[0], np.nonzero(L == 1)[0]; k = min(len(n0), len(n1)); s = np.r_[rng.permutation(n0)[:k], rng.permutation(n1)[:k]]; t = cv2.ml.RTrees_create(); t.setMaxDepth(12); t.setMinSampleCount(12); t.setActiveVarCount(4); t.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 160, 0)); t.train(X[s], cv2.ml.ROW_SAMPLE, L[s]); return t
def prob(t, X): v = t.getVotes(np.float32(X), 0)[1:]; return np.clip(v[:, 1] / v.sum(1), .03, .97)
def date(t, f):
    ys = [y for y in sorted(f) if y != LAST[0]]; p = prob(t, [f[y] for y in ys]); l1, l0 = np.log(p), np.log(1 - p); sc = [l0[:k].sum() + l1[k:].sum() for k in range(len(ys) + 1)]; k = int(np.argmax(sc)); o = np.sort(sc)[::-1]; return ([1880 if k == 0 else ys[k - 1], ys[k] if k < len(ys) else 2024], float(o[0] - o[1]))
per = lambda y: next(k for k, e in enumerate((1915, 1945, 1959, 1979, 1994, 2009, 9999)) if y <= e); hit = n = near = 0; err = []; conf = collections.defaultdict(list)
for q in range(4):
    t = fit([i for j in range(4) if j != q for i in fold[j]]); X, L, _ = table(fold[q]); print('photo by photo right', round(float(((prob(t, X) > .5) == L).mean()), 3))
    for i in fold[q]:
        if not FE[i] or len(FE[i]) < 6: continue
        (a, b), c = date(t, FE[i]); y = S[i][1]; ok = a - 2 <= y <= b + 2; hit += ok; n += 1; conf[min(4, int(c))].append(ok); e = 0 if ok else min(abs(y - a), abs(y - b)); err.append(e)
err = np.array(err); print('interval right', round(hit / n, 3), 'within 10 years of it', round(float((err <= 10).mean()), 3), 'by sureness', {k: (len(v), round(float(np.mean(v)), 2)) for k, v in sorted(conf.items())})
t = fit(K); O = {}
for i in U:
    f = FE[i]
    if not f or len(f) < 6: continue
    ys = [y for y in sorted(f) if y != LAST[0]]; p = prob(t, [f[y] for y in ys]); O[i] = [[y, round(float(np.log(v / (1 - v))), 2)] for y, v in zip(ys, p)]
json.dump(O, open(f'{P}/dated.json', 'w')); print('dated now', len(O))
