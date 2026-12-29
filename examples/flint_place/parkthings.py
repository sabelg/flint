"""The City's own list of what stands in its parks and along its trails, each thing as its kind and with the words written on it. python parkthings.py PLACE   (last in rebuild.sh; citymap.py fetches the list)
-> world.json extra.pk: o [[kind, x, z, front x, front z, text or -1]], t texts, w boulder walls, f fences [kind, x, z, ...]"""
import sys, json, math, re, collections, numpy as np, cv2, struct, zlib
P = sys.argv[1]; F = f'{P}/web/world.json'; W = json.load(open(F)); D, L = W['deep'], W['wide']; V = f'{P}/raw/city/v/'; A = json.load(open(V + 'parkthings.json')); B = json.load(open(V + 'parklines.json'))
b = open(f'{P}/web/near.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; N = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; N.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
un = lambda k: np.cumsum(N[k].reshape(D, L), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063
road, walk, path, more = [un(k) for k in (0, 1, 2, 5)]; cov = N[4].reshape(D, L); way = np.maximum(np.maximum(road, walk), path); way = cv2.GaussianBlur(way, (0, 0), 1.6); gz, gx = np.gradient(way); far = cv2.distanceTransform(np.uint8(way < 0), cv2.DIST_L2, 5); far = cv2.GaussianBlur(far, (0, 0), 1.5); hz_, hx_ = np.gradient(far)
KIND = dict(stone=0, bare=1, recycle=2, trash=3, dogcan=4, cig=5, dogbag=6, toilet=7, tools=8, trail=9, nav=10, rules=11, story=12, name=13, logtable=14)
SMALL = {'of', 'the', 'and', 'for', 'at', 'in', 'to', 'a'}
def words(s, rule):
    s = re.sub(r'\s+', ' ', s).strip(' .'); s = s.replace('sawmilll', 'sawmill').replace('closes a sunset', 'closes at sunset')
    if len(s) < 3 or len(s) > 46 or re.search(r'plaque|stone|sign$|office|marker|poly|\?', s, re.I): return None
    return s[0].upper() + s[1:] if rule or s.endswith('!') else ' '.join('ABC' if w == 'abc' else 'mi' if w == 'mi' else '-'.join(v[:1].upper() + v[1:] for v in w.split('-')) if '-' in w or w in ('abc', 'mi') else w if w.lower() in SMALL and i else w[:1].upper() + w[1:] for i, w in enumerate(s.lower().split(' ')))
o, t, out = [], [], collections.Counter()
for q in A:
    x, z = q['p'][0][0][:2]; a = q['a']; k, s = a.get('Asset_Type'), (a.get('Subtype_') or '').strip()
    if not (4 < x < L - 4 and 4 < z < D - 4): continue
    kd = {0: {'Stone': 'stone', 'Arbor no back': 'bare'}.get(s), 2: {'Recycle': 'recycle', 'Dog Waste': 'dogcan', 'Cigarette': 'cig'}.get(s, 'trash'), 3: 'dogbag', 9: 'toilet', 11: 'tools', 7: 'logtable' if s.startswith('Log') else None, 10: {'Trailhead': 'trail', 'Navigational': 'nav', 'Rules': 'rules', 'Playground': 'rules', 'In-street': 'rules', 'Interpretive': 'story'}.get(s, 'nav')}.get(k)
    if not kd: continue
    j, i = int(z), int(x)
    if cov[j, i] == 13 or road[j, i] > .5: out['in a house or on the road'] += 1; continue
    if kd == 'toilet':
        if s == 'Permanent' or (cov[max(0, j - 7):j + 8, max(0, i - 7):i + 8] == 13).any(): out['restrooms inside a building'] += 1; continue
    g = np.array([gx[j, i], gz[j, i]]) if way[j, i] > -7.5 else -np.array([hx_[j, i], hz_[j, i]]); l = float(np.hypot(*g)); g = g / l if l > 1e-3 else np.array([0., 1.])
    tx = words(a['Sign1Text'], kd == 'rules') if k == 10 and a.get('Sign1Text') else None
    if tx and re.search('waste|leash|park use|parking|personnel|watch|slow|private', tx, re.I): kd = 'rules'; tx = tx[0].upper() + tx[1:].lower()
    if tx and kd in ('nav', 'trail') and not tx.endswith('!'): kd = 'name'
    if tx:
        if tx not in t: t.append(tx)
    if KIND[kd] in (9, 10, 11, 12, 13) and max(walk[j, i], path[j, i]) > -.2:  # a board stands beside the way, not on it
        for st in np.arange(.25, 3.6, .25):
            X, Z = x - g[0] * st, z - g[1] * st; J, I = int(Z), int(X)
            if cov[J, I] == 13 or road[J, I] > -.3: break
            if max(walk[J, I], path[J, I]) < -.35: x, z = float(X), float(Z); out['set beside the way'] += 1; break
    o.append([KIND[kd], round(x, 2), round(z, 2), round(float(g[0]), 3), round(float(g[1]), 3), t.index(tx) if tx else -1]); out[kd] += 1
B_ = [q for q in o if q[0] in (9, 10, 11, 12, 13)]
for i, q in enumerate(B_):  # two boards on one spot stand side by side
    for r in B_[:i]:
        d = math.hypot(q[1] - r[1], q[2] - r[2]); w_ = 1.7 if {q[0], r[0]} & {9, 13} else .8
        if d < w_:
            for m_ in (1, -1):
                X, Z = r[1] - r[4] * w_ * m_, r[2] + r[3] * w_ * m_
                if cov[int(Z), int(X)] != 13 and max(road[int(Z), int(X)], path[int(Z), int(X)], walk[int(Z), int(X)]) < 0: q[1], q[2], q[3], q[4] = round(X, 2), round(Z, 2), r[3], r[4]; out['moved apart'] += 1; break
wl, fe = [], []; old = W.get('fences') or []; keep = []; near_ = lambda p, q: math.hypot(p[0] - q[0], p[1] - q[1]) < 2.5
for q in B:
    k, s = q['a'].get('Asset_Type'), (q['a'].get('Subtype_') or '')
    for p in q['p']:
        flat = [v for r in p for v in r[:2]]
        if len(p) < 2: continue
        if k == 4: wl.append(flat)
        if k == 2 and s in ('Chainlink', '3 rail round', 'Split rail, natural'): fe.append([('Chainlink', '3 rail round', 'Split rail, natural').index(s), *flat])
fe += [[2, *l] for l in (W['extra'].get('east') or {}).get('split', [])]
for l in old:
    if not any(near_(l[:2], f[1:3]) and near_(l[-2:], f[-2:]) for f in fe): keep.append(l)
M = W['extra']['more']; M['mark'] = [q for q in M['mark'] if q[0] < 20]; R1 = lambda v: round(float(v), 2)
def text(s):
    if s not in t: t.append(s)
    return t.index(s)
def side(x, z, u):  # which side of a line along the kerb is the street
    for d in (1.2, 2., 3., 4.5):
        a, b = [(x - u[1] * s * d, z + u[0] * s * d) for s in (1, -1)]; ra, rb = road[int(a[1]), int(a[0])], road[int(b[1]), int(b[0])]
        if abs(ra - rb) > .5: return np.array([-u[1], u[0]]) * (1 if ra > rb else -1)
WHEEL = [[(math.cos(a) * .30 - .02, math.sin(a) * .30 - .28) for a in np.linspace(.9, 5.6, 14)], [(-.10, .52), (-.06, .02), (.26, .0), (.42, -.42), (.56, -.40)], [(-.09, .26), (.18, .24)], [(math.cos(a) * .06 - .12, math.sin(a) * .06 + .66) for a in np.linspace(0, 6.3, 8)]]
for q in json.load(open(V + 'disabled.json')) if __import__('os').path.exists(V + 'disabled.json') else []:
    p = np.array(q['p'][0])[:, :2]; L_ = float(np.hypot(*(p[-1] - p[0]))); u = (p[-1] - p[0]) / max(L_, .1); n_ = max(1, int(q['a'].get('spaces') or 1)); c0 = p.mean(0); v = side(*c0, u) if L_ > .5 else None
    if v is None: out['bays not at a street'] += 1; continue
    hov = 'HOV' in q['a']['type']
    for i in range(n_):
        c = p[0] + u * L_ * (i + .5) / n_; k = c.copy()
        for st in np.arange(-3., 3.1, .2):  # the kerb: where the street begins
            if road[int((c + v * st)[1]), int((c + v * st)[0])] > 0: k = c + v * st; break
        if any(math.hypot(w[0] - k[0], w[1] - k[1]) < 9 for w in W['extra']['more'].get('stick', [])): out['bays given up for the bike lane'] += 1; continue
        if not hov:
            g = k + v * 1.3; free = all(road[int((g + u * a_ + v * b_)[1]), int((g + u * a_ + v * b_)[0])] > .15 for a_ in (-1.1, 0, 1.1) for b_ in (-.7, 0, .9))
            for S in WHEEL if free else []: M['mark'].append([20, .10, *[R1(w) for a, b_ in S for w in g + u * a * 1.25 + (-v) * -b_ * 1.25 * -1]])
            s_ = k - v * .55; o.append([15, R1(s_[0]), R1(s_[1]), round(float(v[0]), 3), round(float(v[1]), 3), -1]); out['parking for the disabled'] += 1
    if hov: s_ = p[0] - v * .5; o.append([11, R1(s_[0]), R1(s_[1]), round(float(v[0]), 3), round(float(v[1]), 3), text('^HOV Parking')]); out['bays for shared cars'] += 1
F_ = f'{P}/raw/city/c/miles.json'
for q in json.load(open(F_)) if __import__('os').path.exists(F_) else []:
    x, z = q['p'][0][0]
    if not (8 < x < L - 8 and 8 < z < D - 8): continue
    for _ in range(60):  # to the edge of the road
        g = np.array([gx[int(z), int(x)], gz[int(z), int(x)]]); g /= max(np.hypot(*g), 1e-3)
        if road[int(z), int(x)] < -1.3: break
        x, z = x - g[0] * .4, z - g[1] * .4
    o.append([16, R1(x), R1(z), round(float(-g[1]), 3), round(float(g[0]), 3), text('~MILE ' + q['a']['mile_marker'])]); out['mile posts'] += 1
F_ = V + 'busstops.json'; near2 = [q[:2] for k in ('busstop', 'shelter') for q in W['extra']['more'].get(k, [])]
for q in json.load(open(F_)) if __import__('os').path.exists(F_) else []:  # a pole with the name of the stop where none stands yet
    x, z = q['p'][0][0][:2]; nm = re.sub(r'\s+', ' ', str(q['a'].get('Names') or '')).strip()
    if not (8 < x < L - 8 and 8 < z < D - 8) or any(math.hypot(x - a_[0], z - a_[1]) < 14 for a_ in near2): out['stops that stand already'] += 1; continue
    for _ in range(40):  # off the road, beside the kerb
        g = np.array([cv_[int(z), int(x)] for cv_ in np.gradient(cv2.GaussianBlur(road[int(z) - 6:int(z) + 7, int(x) - 6:int(x) + 7], (0, 0), 1.2))[::-1]]) if False else np.array([road[int(z), int(x) + 1] - road[int(z), int(x) - 1], road[int(z) + 1, int(x)] - road[int(z) - 1, int(x)]]); l = float(np.hypot(*g))
        if l < .01: break
        g /= l; r_ = road[int(z), int(x)]
        if -1.4 < r_ < -.4: break
        x, z = (x - g[0] * .35, z - g[1] * .35) if r_ > -.9 else (x + g[0] * .35, z + g[1] * .35)
    if road[int(z), int(x)] > -.2 or cov[int(z), int(x)] == 13 or l < .01: out['stops not at a road'] += 1; continue
    near2.append((x, z)); nm = re.sub(r'[^A-Za-z0-9 .&/\'-]', '', nm)[:34]; o.append([17, R1(x), R1(z), round(float(-g[1]), 3), round(float(g[0]), 3), text('_' + (nm or 'Bus Stop'))]); out['bus stops'] += 1
rg = np.random.default_rng(8); S_ = V + 'slabs.json'
for q in json.load(open(S_)) if __import__('os').path.exists(S_) else []:  # slabs of the sidewalk that the City found cracked, sunken or lifted
    x, z = q['p'][0][0]; k = (q['a'].get('CONDITION') or 'C')[0].upper()
    if not (4 < x < L - 4 and 4 < z < D - 4) or walk[int(z), int(x)] < -.8 or k == 'V': continue
    for _ in range(2 if k == 'C' else 1):
        a = rg.random() * 6.28; P_ = [np.array([x, z]) + rg.normal(0, .12, 2)]
        for _ in range(17): a += rg.normal(0, .16); w_ = a + rg.normal(0, .55); P_.append(P_[-1] + np.array([math.cos(w_), math.sin(w_)]) * .085)
        P_ = [w for w in P_ if walk[int(w[1]), int(w[0])] > -.1]
        if len(P_) > 3: M['mark'].append([21, .007 if k == 'C' else .014, *[R1(v) for w in P_ for v in w]]); out['cracks in sidewalks'] += 1
W['fences'] = keep; W['streets'] = [[n.replace('Cemetary', 'Cemetery'), p] for n, p in W['streets']]; W['extra']['pk'] = dict(o=o, t=t, w=wl, f=fe); json.dump(W, open(F, 'w'), separators=(',', ':')); print('park things', dict(out), 'texts', len(t), 'boulder walls', len(wl), 'fences of their own kind', len(fe), 'taken from the plain ones', len(old) - len(keep))
