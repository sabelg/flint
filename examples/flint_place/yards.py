"""Yards round the houses, name signs on the street corners, long planters downtown. python yards.py PLACE -> extra.more, extra.yard, extra.sname in world.json
The gardens are thought up: they follow the lawns, walls, streets and paving of the maps, not anybody's real garden. No owner or parcel data is used."""
import sys, json, math, os, struct, zlib, numpy as np, cv2
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; F = f'{P}/web/world.json'; J = json.load(open(F)); X = J['extra']; M = X['more']; T = json.load(open(f'{P}/town.json')); r = np.random.default_rng(23); R2 = lambda *a: [round(float(v), 2) for v in a]
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    return o
N = load(f'{P}/web/near.bin'); road, walk, path = [np.cumsum(N[k].reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063 for k in (0, 1, 2)]; path = np.maximum(path, np.cumsum(N[5].reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063); cov = N[4].reshape(D, W); wall = cov == 13; sd = cv2.distanceTransform(np.uint8(~wall), cv2.DIST_L2, 3)
ph = np.load(f'{P}/photo.npy', mmap_mode='r'); print('photo', ph.shape, ph.dtype)
ph = cv2.resize(np.asarray(ph)[..., :3], (W, D), interpolation=cv2.INTER_AREA).astype('f4'); hi, lo = ph.max(-1), ph.min(-1); hidden = np.abs(ph - 128).max(-1) < 3; paved = cv2.morphologyEx(np.uint8(((hi - lo) < .12 * hi) & (hi > 92) & ~hidden & (cov == 1)), cv2.MORPH_OPEN, np.ones((3, 3), 'u1')) > 0; paved = cv2.dilate(np.uint8(paved), np.ones((3, 3), 'u1')) > 0; print('paved share of lawns', round(float(paved.sum() / (cov == 1).sum()), 3))
at = lambda A, q: A[min(D - 1, max(0, int(q[1]))), min(W - 1, max(0, int(q[0])))]; on = lambda q: 8 < q[0] < W - 8 and 8 < q[1] < D - 8
CX, CZ = 4090, 3450; town = lambda q, a=330: math.hypot(q[0] - CX, q[1] - CZ) < a
# what stands about already
busy = [np.array([q[:2] for q in l], 'f4') for k, l in M.items() if k in ('cars', 'bin', 'lounge', 'grill', 'tramp', 'cafe', 'tubhot', 'pit', 'play', 'art', 'flag', 'bench', 'table', 'signal', 'bed', 'shelter', 'busstop', 'charger', 'mail', 'drink') and l]
busy = np.vstack(busy); occ = np.zeros((D, W), 'u1')
for x, z in busy: occ[max(0, int(z) - 1):int(z) + 2, max(0, int(x) - 1):int(x) + 2] = 1
for w_, *p in M.get('path', []): cv2.line(occ, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), 1, 3)
for l in M.get('line', []):
    p = np.reshape(l[1:], (-1, 2)).astype(int)
    for a, b in zip(p[:-1], p[1:]): cv2.line(occ, tuple(map(int, a)), tuple(map(int, b)), 1, 3)
for a, _ in M.get('pool', []): cv2.fillPoly(occ, [np.reshape(a, (-1, 2)).astype(np.int32)], 1); cv2.polylines(occ, [np.reshape(a, (-1, 2)).astype(np.int32)], True, 1, 3)
free = lambda q, a=.9: on(q) and at(cov, q) == 1 and at(sd, q) > a and at(road, q) < -.8 and at(walk, q) < -.45 and at(path, q) < -.6 and not at(paved, q) and not at(occ, q)
def mark(q, k=1): occ[max(0, int(q[1]) - k):int(q[1]) + k + 1, max(0, int(q[0]) - k):int(q[0]) + k + 1] = 1
L = [(np.array(q['p'], 'f8'), q) for q in T['lanes']]; S = np.array([(*a, *b, max(q.get('l') or 0, q.get('r') or 0, q['w'] / 2)) for p, q in L if q['kind'] in ('residential', 'secondary', 'primary', 'tertiary', 'trunk', 'unclassified', 'living_street') for a, b in zip(p[:-1], p[1:])]); dv = S[:, 2:4] - S[:, :2]; l2 = np.maximum((dv ** 2).sum(1), .01)
def street(q): t = np.clip(((q - S[:, :2]) * dv).sum(1) / l2, 0, 1); o = S[:, :2] + dv * t[:, None]; d = np.hypot(*(o - q).T); k = int(np.argmin(d - S[:, 4])); return o[k], float(d[k] - S[k, 4]), dv[k] / math.sqrt(l2[k])
n, lab, st, cen = cv2.connectedComponentsWithStats(np.uint8(wall), connectivity=4); Y = dict(run=[], shrub=[], brush2=[], wood=[], veg=[], swing=[], adk=[], patio=[], lounge=[], grill=[], pit=[], cafe=[], bed=[], path=[]); homes = 0
for i in range(1, n):
    x0, z0, w_, h_, area = st[i]; c = cen[i]
    if not 45 < area < 900 or not on(c) or town(c): continue
    sub = lab[z0:z0 + h_, x0:x0 + w_] == i; zz, xx = np.nonzero(sub); pts = np.c_[xx + x0 + .5, zz + z0 + .5]
    ring = cv2.dilate(np.uint8(np.pad(sub, 5)), np.ones((9, 9), 'u1')) > 0; a0, b0 = max(0, z0 - 5), max(0, x0 - 5); cr = cov[a0:z0 + h_ + 5, b0:x0 + w_ + 5]; rg = ring[a0 - z0 + 5:a0 - z0 + 5 + cr.shape[0], b0 - x0 + 5:b0 - x0 + 5 + cr.shape[1]]
    if cr.shape != rg.shape or (cr[rg] == 1).sum() < .45 * (rg.sum() - area): continue
    o, gap, t = street(c)
    if gap > 42: continue
    k = np.array([-t[1], t[0]]); k = k if (o - c) @ k > 0 else -k; u, v = (pts - c) @ t, (pts - c) @ k; ua, ub, vf, vb = *np.percentile(u, [2, 98]), np.percentile(v, 98), np.percentile(v, 2); homes += 1; west = c[0] < 4000 and 2550 < c[1] < 3500
    end = lambda s: next((d for d in np.arange(max(0, vf) + .5, max(0, vf) + 26, .4) if on(c + t * s + k * d) and (at(road, c + t * s + k * d) > -.5 or at(walk, c + t * s + k * d) > -.15)), None)
    g_ = r.random(); style = 0 if g_ < .24 else 1 if g_ < (.40 if west else .30) else 2 if g_ < .52 else 3 if g_ < .62 else 4 if g_ < .86 else 5; door = r.uniform(ua * .4, ub * .4) if ub > ua else 0; runs, cur = [], []
    for s in np.arange(ua - 3.2, ub + 3.3, 1.):
        e = end(s); q = None if e is None else c + t * s + k * (e - (.75 if style else 1.05))
        ok = q is not None and e - vf > 2.6 and free(q, 1.6) and abs(s - door) > 1.05 and not (cur and np.hypot(*(q - cur[-1])) > 1.7)
        if ok: cur.append(q)
        else:
            if len(cur) > 2: runs.append(cur)
            cur = [q] if q is not None and e - vf > 2.6 and free(q, 1.6) and abs(s - door) > 1.05 else []
    if len(cur) > 2: runs.append(cur)
    for a in runs:
        a = np.array(a)
        if style < 4 and len(a) < 5: continue
        if style < 4: a = cv2.approxPolyDP(np.float32(a), .10, False)[:, 0]; Y['run'].append([style, int(r.integers(0, 256)), *R2(*a.ravel())]); [cv2.line(occ, tuple(map(int, p)), tuple(map(int, q)), 1, 2) for p, q in zip(a[:-1], a[1:])]
        elif style == 4:
            for q in a: b_ = q + r.normal(0, .22, 2); (Y['shrub'] if r.random() < .55 else Y['brush2'] if r.random() < .5 else Y['bed']).append(R2(*b_, r.random() * 6.28, r.random())); mark(b_, 0)
    e = end(door)  # a walk to the front door, where the maps have none
    if e is not None and e - vf > 2.2 and runs:
        a, b = c + t * door + k * (vf + .3), c + t * door + k * (e + .3); m = a + (b - a) * np.linspace(.12, .8, 9)[:, None]
        if all(at(cov, q) == 1 and at(sd, q) > .4 and not at(occ, q) for q in m): Y['path'].append([1.15, *R2(*a, *b)]); cv2.line(occ, tuple(map(int, a)), tuple(map(int, b)), 1, 2)
    for s in (ua + 1.2, ub - 1.2):  # flowers and shrubs under the front windows
        q = c + t * s + k * (vf + .95)
        if free(q, .45) and r.random() < .6: (Y['bed'] if r.random() < .6 else Y['shrub']).append(R2(*q, math.atan2(t[1], t[0]), r.random())); mark(q, 0)
    # behind the house: a stone terrace against the back wall and what goes on it
    for s in r.permutation(np.linspace(ua * .7, ub * .7, 4)):
        base = next((d for d in np.arange(vb - 6, vb + abs(vb) + 6, .5) if at(lab, c + t * s + k * d) == i), None); side = -1
        if base is None: break
        l_, w2 = r.uniform(4.2, 6.6), r.uniform(3.4, 4.6); q = c + t * s + k * (base - w2 / 2 + .1); cs = [q + t * e_ * l_ * .46 + k * f_ * w2 * .5 for e_ in (-1, 0, 1) for f_ in (-.9, -.2)]
        if not all(free(z_, .5) for z_ in cs): continue
        an = math.atan2(t[1], t[0]); Y['patio'].append(R2(*q, an, l_, w2, r.random())); kd = r.random(); out = q - k * .5
        if kd < .42: Y['cafe'].append(R2(*out, r.random() * 6.28, r.random()))
        elif kd < .72:
            Y['pit'].append(R2(*out, 0, r.random()))
            for a_ in (0.3, 1.6, 2.9): e_ = an + a_ + math.pi; z_ = out + np.array([math.cos(e_), math.sin(e_)]) * 1.45; Y['adk'].append(R2(*z_, e_ + math.pi, r.random()))
        else: Y['lounge'] += [R2(*(out + t * e_ * .8), math.atan2(-k[1], -k[0]), r.random()) for e_ in (-1, 1)]
        if r.random() < .55: Y['grill'].append(R2(*(q + t * l_ * .40 + k * (w2 * .5 - .75)), an + math.pi, r.random()))
        cv2.fillPoly(occ, [np.array([q + t * e_ * l_ / 2 + k * f_ * w2 / 2 for e_, f_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).astype(np.int32)], 1); break
    for s_, e_ in ((ua, -1), (ub, 1)):  # firewood along a side wall
        if r.random() < .22:
            for v_ in r.uniform(vb * .5, vf * .5, 3):
                g = next((d for d in np.arange(abs(s_) + 3, 0, -.25) if at(lab, c + t * e_ * d + k * v_) == i), None)
                if g is None: continue
                q = c + t * e_ * (g + .62) + k * v_
                if at(cov, q) == 1 and at(road, q) < -1 and not at(occ, q) and at(sd, q) < 1.6: Y['wood'].append(R2(*q, math.atan2(k[1], k[0]), r.random())); mark(q, 1); break
    q = c - k * (abs(vb) + r.uniform(5, 9)) + t * r.uniform(ua, ub); g_ = r.random()
    if free(q, 3.2) and all(free(q + np.array(d) * 1.6, 2) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))):
        if g_ < .16: Y['veg'] += [R2(*(q + t * e_ * .85), math.atan2(k[1], k[0]), r.random()) for e_ in (-1, 1)]; mark(q, 2)
        elif g_ < .27: Y['swing'].append(R2(*q, math.atan2(t[1], t[0]), r.random())); mark(q, 2)
# corners: which streets meet, and a post on the best of the four corners
SUF = dict(Street='St', Avenue='Ave', Drive='Dr', Road='Rd', Lane='Ln', Court='Ct', Place='Pl', Circle='Cir', Way='Way'); DIR = dict(North='N', South='S', East='E', West='W')
EW = {k: v for v, k in enumerate(['Garmisch', 'Aspen', 'Monarch', 'Mill', 'Galena', 'Hunter', 'Spring', 'Original', 'West End', 'Cleveland'], 1)}; EWW = {k: v for v, k in enumerate(['Garmisch', '1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th'], 1)}; ORD = dict(First='1st', Second='2nd', Third='3rd', Fourth='4th', Fifth='5th', Sixth='6th', Seventh='7th', Eighth='8th'); NS = {'Main': 1, 'Hopkins': 2, 'Hyman': 3, 'Cooper': 4, 'Durant': 5, 'Dean': 6}; NN = {'Main': 1, 'Bleeker': 2, 'Hallam': 3, 'Francis': 4, 'Smuggler': 5, 'Lake': 6}
def short(nm, other):  # "200S|ASPEN ST"
    w = nm.split(); d = DIR.get(w[0], ''); core = ' '.join(w[1:-1] if d and len(w) > 2 else w[:-1]) if w[-1] in SUF else ' '.join(w[1:] if d else w); suf = SUF.get(w[-1], ''); o = other.split(); oc = ' '.join(o[1:-1] if o[0] in DIR and len(o) > 2 else o[:-1]); oc = ORD.get(oc, oc); core = core.replace('Bleecker', 'Bleeker')
    n_ = {'E': EW, 'W': EWW, 'S': NS, 'N': NN}.get(d, {}).get(oc.replace('Bleecker', 'Bleeker')); return f"{'' if n_ is None else n_ * 100}{d}|{core} {suf}".strip().upper()
node = {}
for li, (p, q) in enumerate(L):
    if q['kind'] in ('service', 'trail', 'track') or not q.get('name'): continue
    for j, a in enumerate(p):
        for b in (p[j - 1] if j else None, p[j + 1] if j + 1 < len(p) else None):
            if b is None: continue
            d = b - a; d = d / max(np.hypot(*d), .01); node.setdefault((round(a[0], 1), round(a[1], 1)), []).append((q['name'], d, max(q.get('l') or 0, q.get('r') or 0, q['w'] / 2)))
texts, posts, used = [], [], []
def idx(s): return texts.index(s) if s in texts else (texts.append(s) or len(texts) - 1)
fixed = np.array([q[:2] for k in ('stops', 'speeds') for q in X.get(k, [])] + [q[:2] for q in M.get('signal', [])] + [[0, 0]])
for a, l in sorted(node.items(), key=lambda q: math.hypot(q[0][0] - CX, q[0][1] - CZ)):
    names = sorted({q[0] for q in l}); a = np.array(a)
    if len(names) < 2 or not on(a) or any(np.hypot(*(a - b)) < 24 for b in used): continue
    best = None
    for A, da, wa in l:
        for B, db, wb in l:
            cr = abs(da[0] * db[1] - da[1] * db[0])
            if A >= B or cr < .55: continue
            for g in np.arange(.9, 3.4, .5):
                q = a + (da * (wb + g) + db * (wa + g)) / cr
                if not on(q) or at(sd, q) < .7 or at(road, q) > -.35 or at(path, q) > -.9: continue
                near = float(np.min(np.hypot(*(fixed - q).T))); sc = g + (3 if near < .8 else 0) + (.6 if at(occ, q) else 0) + abs(at(road, q) + .8) * .3
                if best is None or sc < best[0]: best = (sc, q, A, da, B, db)
    if not best: continue
    _, q, A, da, B, db = best; used.append(a); posts.append([*R2(*q, math.atan2(da[1], da[0])), idx(short(A, B)), round(math.atan2(db[1], db[0]), 2), idx(short(B, A)), int(town(q, 900))])
# downtown: long planters at the kerb, where the pavement is wide enough
kr = [np.array(v, 'f4') for v in (M.get('hue', []), M.get('signal', []), M.get('tent', []), M.get('nocar', []))]; kr = np.vstack([v[:, :2] for v in kr if len(v)]); pr = np.frombuffer(load(f'{P}/web/props.bin')[3].tobytes(), '<f4').reshape(-1, 5)[:, :2]; lamps = np.frombuffer(load(f'{P}/web/props.bin')[2].tobytes(), '<f4').reshape(-1, 4)[:, :2]; pr = np.vstack([pr, lamps, fixed, [q[:2] for q in posts]]); nm = np.array([[s[1], s[3], s[4], s[5]] for s in J['signs'] if s[0]]); tr = []
for p, q in L:
    if q['kind'] in ('service', 'trail', 'track'): continue
    for a, b in zip(p[:-1], p[1:]):
        ln = np.hypot(*(b - a))
        if ln < 14 or not town((a + b) / 2, 420): continue
        d = (b - a) / ln; k = np.array([-d[1], d[0]])
        for sg in (-1, 1):
            for s in np.arange(9 + r.random() * 4, ln - 9, 3.):
                m = a + d * s; h = next((e for e in np.arange(2.5, 13, .1) if at(road, m + k * sg * e) < .05), None)
                if h is None: continue
                g = m + k * sg * (h + .62)
                if at(sd, g) < 2.4 or any(at(road, g + d * e) > -.35 for e in (-.9, .9)) or not (at(walk, g) > -.4 or at(cov, g) in (14, 15)) or np.min(np.hypot(*(pr - g).T)) < 1.7 or np.min(np.hypot(*(kr - g).T)) < 5 or np.min(np.hypot(*(nm[:, :2] - g).T)) > 13 or any(math.hypot(g[0] - z_[0], g[1] - z_[1]) < 15 for z_ in tr): continue
                tr.append(R2(*g, math.atan2(d[1], d[0]), r.random()))
Y['trough'] = tr
for k, l in Y.items():
    if k in ('run',): continue
    if l: M[k] = [q for q in M.get(k, [])] + l
X['yard'] = Y['run']; X['sname'] = dict(t=texts, p=posts); json.dump(J, open(F, 'w'), separators=(',', ':'))
print('homes', homes, {k: len(v) for k, v in Y.items()}, 'corners', len(posts), 'names', len(texts), texts[:14], 'world.json', round(os.path.getsize(F) / 1e6, 2), 'MB')
