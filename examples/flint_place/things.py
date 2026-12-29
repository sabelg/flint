"""Everything small the maps know about: traffic lights, pools, hot tubs, courts, playgrounds, shelters, sculptures, flagpoles, fences, walls. python things.py PLACE -> extra.more in world.json"""
import sys, json, math, os, struct, zlib, numpy as np, cv2
from pyproj import Transformer
from scipy.spatial import cKDTree
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; TF = Transformer.from_crs(4326, C['crs'], always_xy=True); E = json.load(open(f'{P}/raw/osm.json'))['elements']; T = json.load(open(f'{P}/town.json')); r = np.random.default_rng(11)
def loc(lon, lat): e, n = TF.transform(lon, lat); return np.c_[(np.atleast_1d(e) - C['x0']) * C['unit'], D - (np.atleast_1d(n) - C['y0']) * C['unit']]
def ring(e): g = e.get('geometry') or []; return loc([v['lon'] for v in g], [v['lat'] for v in g]) if g else np.zeros((0, 2))
def pos(e): return loc(e['lon'], e['lat'])[0] if e['type'] == 'node' else (ring(e).mean(0) if len(ring(e)) else None)
on = lambda q: q is not None and 8 < q[0] < W - 8 and 8 < q[1] < D - 8
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    return o
N = load(f'{P}/web/near.bin'); road, walk = [np.cumsum(N[k].reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063 for k in (0, 1)]; cov = N[4].reshape(D, W); solid = lambda q: cov[int(q[1]), int(q[0])] == 13
L = [(np.array(q['p']), q) for q in T['lanes'] if q['kind'] not in ('trail', 'track')]; SG = np.array([(*a, *b, q.get('l', q['w'] / 2), q.get('r', q['w'] / 2), q['kind'] == 'service') for p, q in L for a, b in zip(p[:-1], p[1:])]); dv = SG[:, 2:4] - SG[:, :2]; sl = np.maximum(np.hypot(*dv.T), .1); dv = dv / sl[:, None]
def near(q): t = np.clip(((q - SG[:, :2]) * dv).sum(1), 0, sl); o = SG[:, :2] + dv * t[:, None]; return o, np.hypot(*(q - o).T)
def face(q): o, e = near(q); k = int(np.argmin(e)); return math.atan2(*(o[k] - q)[::-1]), float(e[k])
tag = lambda k, *v: [e for e in E if (e.get('tags') or {}).get(k) in v]; M = {}; R2 = lambda *a: [round(float(v), 2) for v in a]
def pts(name, els, clear=1.2, turn=True, gap=2.):
    out = M.setdefault(name, [])
    for e in els:
        q = pos(e)
        if not on(q) or solid(q) or any(math.hypot(q[0] - o[0], q[1] - o[1]) < gap for o in out): continue
        if road[int(q[1]), int(q[0])] > -clear and name not in ('jet',): o, e_ = near(q); k = int(np.argmin(e_)); v = q - o[k]; l = np.hypot(*v); v = v / l if l > .3 else np.array([-dv[k][1], dv[k][0]]); q = o[k] + v * (max(SG[k, 4], SG[k, 5]) + clear)
        if on(q) and not solid(q): out.append(R2(*q, face(q)[0] if turn else r.random() * 6.28, r.random()))
pts('art', tag('tourism', 'artwork'), turn=False); pts('jet', tag('amenity', 'fountain'), turn=False); pts('shelter', [e for e in tag('amenity', 'shelter') if (e['tags'].get('shelter_type') or 'public_transport') in ('public_transport', 'picnic_shelter')], 1.6); pts('flag', tag('man_made', 'flagpole'), turn=False); pts('play', tag('leisure', 'playground'), turn=False, gap=9.); pts('tubhot', tag('leisure', 'hot_tub'), .2, gap=1.8); pts('table', tag('leisure', 'picnic_table'), turn=False); pts('bench', tag('amenity', 'bench')); pts('drink', tag('amenity', 'drinking_water')); pts('busstop', tag('highway', 'bus_stop'), .6); pts('mail', tag('amenity', 'post_box')); pts('pit', tag('leisure', 'firepit'), .3, turn=False)
CT = f'{P}/raw/city/'
if os.path.exists(CT + 'ev.json'):
    ll = Transformer.from_crs(4326, C['crs'], always_xy=True); pseudo = lambda q: dict(type='node', lon=q['geometry']['x'], lat=q['geometry']['y'], tags={}); pts('charger', [pseudo(q) for q in json.load(open(CT + 'ev.json'))['features'] if q.get('geometry')], .5)
    A = [q for q in json.load(open(CT + 'assets.json'))['features'] if q.get('geometry')]; a0 = A[0]['geometry']['x']
    if abs(a0) < 200: pts('play', [pseudo(q) for q in A if q['attributes']['Asset_Type'] == 8], turn=False, gap=14.); pts('drink', [pseudo(q) for q in A if q['attributes']['Asset_Type'] == 4])
    M['hump'] = []
    for q in json.load(open(CT + 'bumps.json'))['features']:
        for p in (q.get('geometry') or {}).get('paths', []):
            a = loc([v[0] for v in p], [v[1] for v in p]); m = (a[0] + a[-1]) / 2
            if on(m): d = a[-1] - a[0]; M['hump'].append(R2(*m, math.atan2(d[0], -d[1]), min(np.hypot(*d), 14)))
# benches and tables that the City list already has are left out
pr = np.frombuffer(load(f'{P}/web/props.bin')[3].tobytes(), '<f4').reshape(-1, 5); K = cKDTree(pr[:, :2])
for n in ('bench', 'table'): M[n] = [q for q in M[n] if K.query(q[:2])[0] > 3.5]
# yards: cars in the drives, bins at the kerb, small lights along the way, chairs and a grill by the hot tubs
solid_d = cv2.distanceTransform(np.uint8(cov != 13), cv2.DIST_L2, 3); far_c = lambda q: math.hypot(q[0] - 4090, q[1] - 3450) > 330; free = lambda q, a=1.2: on(q) and solid_d[int(q[1]), int(q[0])] > a; ST = SG[SG[:, 6] == 0]; std = ST[:, 2:4] - ST[:, :2]; stl = np.maximum((std ** 2).sum(1), .01)
def street(q): t = np.clip(((q - ST[:, :2]) * std).sum(1) / stl, 0, 1); return float(np.min(np.hypot(*(ST[:, :2] + std * t[:, None] - q).T) - np.maximum(ST[:, 4], ST[:, 5])))
for n in ('cars', 'bin', 'glow', 'lounge', 'grill', 'tramp', 'cafe'): M[n] = []
for p, q in L:
    if q['kind'] != 'service': continue
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if not 9 < s[-1] < 90 or not on(p[0]) or not on(p[-1]) or not far_c(p.mean(0)): continue
    a, b = street(p[0]), street(p[-1])
    if min(a, b) > 5 or max(a, b) < 9: continue
    if a > b: p = p[::-1]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; at = lambda d: np.array([np.interp(d, s, p[:, 0]), np.interp(d, s, p[:, 1])]); e = p[-1]
    if solid_d[int(e[1]), int(e[0])] > 14: continue
    dirn = lambda d: (lambda v: v / max(np.hypot(*v), .1))(at(min(d + .6, s[-1])) - at(max(d - .6, 0)))
    v = dirn(s[-1] - 4); c = at(s[-1] - 3.6); nn = np.array([-v[1], v[0]]); yaw = math.atan2(v[1], v[0]) + (0 if r.random() < .7 else math.pi)
    if r.random() < .62 and free(c, 1.6) and s[-1] > 12: M['cars'].append(R2(*c, yaw, r.random() * 255 // 1))
    if r.random() < .28 and free(c + nn * 2.7, 1.6) and s[-1] > 12: M['cars'].append(R2(*(c + nn * 2.7), yaw, r.random() * 255 // 1))
    st_ = max(0, -street(p[0])) + 1.6; g = at(st_) + np.array([-dirn(st_)[1], dirn(st_)[0]]) * 2.5
    if r.random() < .55 and free(g, .8): M['bin'].append(R2(*g, math.atan2(*(-dirn(st_))[::-1]), r.random()))
    for k_, d in enumerate(np.arange(st_ + 3, s[-1] - 2, 4.6)):
        w = dirn(d); g = at(d) + np.array([-w[1], w[0]]) * (2.3 if k_ % 2 else -2.3)
        if free(g, .5) and street(g) > .8: M['glow'].append(R2(*g, 0, r.random()))
for t_ in M['tubhot']:
    q = np.array(t_[:2]); a = r.random() * 6.28
    for k_ in range(6):
        g = q + np.array([math.cos(a), math.sin(a)]) * 2.7
        if free(g, 1.) and street(g) > 3: break
        a += 1.05
    else: continue
    if r.random() < .6: M['lounge'].append(R2(*g, a + 1.57, r.random())); h_ = g + np.array([-math.sin(a), math.cos(a)]) * 0 + np.array([math.cos(a + .55), math.sin(a + .55)]) * 1.0; M['lounge'].append(R2(*(q + np.array([math.cos(a + .36), math.sin(a + .36)]) * 2.9), a + 1.57, r.random())) if free(q + np.array([math.cos(a + .36), math.sin(a + .36)]) * 2.9, 1.) else None
    if r.random() < .45:
        g = q + np.array([math.cos(a + 2.2), math.sin(a + 2.2)]) * 2.6
        if free(g, .9): M['grill'].append(R2(*g, r.random() * 6.28, r.random()))
lawn = np.argwhere((cov == 1) & (solid_d > 4.5) & (solid_d < 12) & (road < -6) & (walk < -3)); lawn = lawn[r.permutation(len(lawn))]; kept = []
for z, x in lawn:
    if len(kept) > 190: break
    if not far_c((x, z)) or any(math.hypot(x - a, z - b) < 26 for a, b in kept): continue
    kept.append((x, z)); M['tramp' if len(kept) % 5 == 0 else 'cafe'].append(R2(x + .5, z + .5, r.random() * 6.28, r.random()))
# traffic lights: a mast on the far right corner for each way in
M['signal'] = []
for e in tag('highway', 'traffic_signals'):
    q = pos(e)
    if not on(q): continue
    o, d = near(q); seen = []
    for k in np.nonzero((d < 1.5) & (SG[:, 6] == 0))[0]:
        for s in (1, -1):
            v = dv[k] * s
            if ((q - SG[k, :2]) @ dv[k] * s < 2 and s > 0) or ((SG[k, 2:4] - q) @ dv[k] < 2 and s < 0) or any(v @ w > .8 for w in seen): continue  # nobody comes from there
            seen.append(v); rt = np.array([-v[1], v[0]]); h = SG[k, 5] if s > 0 else SG[k, 4]; c = q + v * 11 + rt * (h + 1.); 
            if on(c) and not solid(c): M['signal'].append(R2(*c, math.atan2(-rt[1], -rt[0]), min(h + .5, 7.5)))
# courts and fields: turned rectangles
M['court'] = []
KIND = dict(tennis=0, pickleball=0, basketball=1, soccer=2, american_football=2, rugby_league=2, beachvolleyball=3, baseball=4)
for e in tag('leisure', 'pitch'):
    k = KIND.get(e['tags'].get('sport')); a = ring(e)
    if k is None or len(a) < 4 or not on(a.mean(0)): continue
    (cx, cy), (w, h), an = cv2.minAreaRect(np.float32(a)); an = math.radians(an)
    if w < h: w, h, an = h, w, an + math.pi / 2
    if k == 0 and h > 25:  # several courts drawn as one
        n = max(1, round(w / 17.5)); ax = np.array([math.cos(an), math.sin(an)])
        for i in range(n): c = np.array([cx, cy]) + ax * ((i + .5) / n - .5) * w; M['court'].append(R2(*c, an + math.pi / 2, h, w / n, 0))
    else: M['court'].append(R2(cx, cy, an, w, h, k))
# pools: outline and triangles
def ear(p):
    n = len(p); ar = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]); L = list(range(n)) if ar > 0 else list(range(n))[::-1]; out = []; cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); g = 0
    while len(L) > 3 and g < 900:
        g += 1; ok = False
        for i in range(len(L)):
            a, b, c = L[i - 1], L[i], L[(i + 1) % len(L)]
            if cr(p[a], p[b], p[c]) <= 1e-9 or any(cr(p[a], p[b], p[q]) >= 0 and cr(p[b], p[c], p[q]) >= 0 and cr(p[c], p[a], p[q]) >= 0 for q in L if q not in (a, b, c)): continue
            out += [a, b, c]; L.pop(i); ok = True; break
        if not ok: L.pop(0)
    return out + (L if len(L) == 3 else [])
M['pool'] = []
for e in tag('leisure', 'swimming_pool') + [e for e in tag('leisure', 'hot_tub') if e['type'] == 'way']:
    a = ring(e)
    if len(a) < 4 or not on(a.mean(0)) or solid(a.mean(0)): continue
    a = a[:-1] if np.hypot(*(a[0] - a[-1])) < .2 else a; a = cv2.approxPolyDP(np.float32(a), .12, True)[:, 0]
    if len(a) >= 3: M['pool'].append([a.round(2).ravel().tolist(), ear(a.astype('f8'))])
# fences and walls
def poly(els, kind):
    out = []
    for e in els:
        a = ring(e)
        if len(a) < 2 or not all(on(q) for q in a): continue
        a = cv2.approxPolyDP(np.float32(a), .15, False)[:, 0]; keep = [a[0]]
        for p, q in zip(a[:-1], a[1:]):  # not across a road
            m = p + (q - p) * np.linspace(0, 1, max(3, int(np.hypot(*(q - p)) / 2)))[:, None]
            if (road[m[:, 1].astype(int), m[:, 0].astype(int)] > .3).any():
                if len(keep) > 1: out.append([kind, *np.round(np.ravel(keep), 2).tolist()])
                keep = [q]
            else: keep.append(q)
        if len(keep) > 1: out.append([kind, *np.round(np.ravel(keep), 2).tolist()])
    return out
M['line'] = poly([e for e in tag('barrier', 'fence') if e['tags'].get('fence_type') not in ('avalanche',)], 0) + poly(tag('barrier', 'wall'), 1) + poly(tag('barrier', 'retaining_wall'), 1) + poly(tag('barrier', 'guard_rail'), 2)
M['step'] = [[2, *a.round(2).ravel().tolist()] for e in tag('highway', 'steps') for a in (ring(e),) if len(a) > 1 and all(on(q) for q in a)]
if os.path.exists(f'{P}/ground.json'): M['step'] += [[s_['wide'], *s_['from'], *s_['to']] for s_ in json.load(open(f'{P}/ground.json')).get('stairs', [])]
# downtown's dancing fountain has no basin; the brook with its flowers and boulders on Cooper mall
M['dance'] = [q for q in M.get('jet', []) if math.hypot(q[0] - 4034, q[1] - 3422) < 25]; M['jet'] = [q for q in M.get('jet', []) if q not in M['dance']]; M['brook'] = []; M['rock'] = []; M['bed2'] = []
if P == 'aspen':
    a_, b_ = np.array([4030., 3503.]), np.array([4106., 3524.]); d_ = (b_ - a_) / np.hypot(*(b_ - a_)); n_ = np.array([-d_[1], d_[0]]); M['brook'].append([.8, *R2(*a_), *R2(*b_)])
    for s_ in np.arange(1.2, np.hypot(*(b_ - a_)) - 1, 1.45):
        for e_ in (-1, 1):
            q = a_ + d_ * s_ + n_ * e_ * (1.1 + .9 * r.random()) + d_ * r.random(); u_ = r.random() * 1.45
            if not free(q, 1.) or u_ > 1: continue
            M['bed2' if u_ < .62 else 'rock'].append(R2(*q, math.atan2(d_[1], d_[0]) + (r.random() - .5) * .7, r.random()))
# the old houses: a walk from the porch to the street, flowers by the steps, a white fence in front of some
M['path'], M['bed'] = [], []
for x, z, nx, nz, L_, y0, sd_, rt_ in (json.load(open(f'{P}/web/world.json'))['extra'].get('trim') or {}).get('porch', []):
    o = np.array([x, z]); n = np.array([nx, nz]); t_ = np.array([-nz, nx]); sd_ = int(sd_); w = min(L_ * .86, 6.2) / 2; k = max(2, int(w * 2 / 1.7 + .5)); gap = k // 2
    c_ = -w + .07 + (w * 2 - .14) * (gap + .5) / k; a = o + t_ * c_ + n * 2.2; end = None
    for d in np.arange(0, 24, .5):
        q = a + n * d
        if not on(q) or solid(q): break
        if walk[int(q[1]), int(q[0])] > -.1 or road[int(q[1]), int(q[0])] > -.4: end = d; break
    for s in (-w + .9, w - .9, -w + 2.6, w - 2.6):
        q = o + t_ * s + n * 2.3
        if abs(s - c_) > 1.5 and free(q, .4) and r.random() < .8: M['bed'].append(R2(*q, math.atan2(t_[1], t_[0]), r.random()))
    if end is None or end < 1.2: continue
    M['path'].append([1.25, *R2(*a, *(a + n * (end + .2)))])
    if sd_ % 5 < 2 and end > 3.2:
        f = a + n * (end - .7)
        for e in (-1, 1):
            p_ = [f + t_ * e * .95]
            for d in np.arange(1.5, w + 5.5, 1.):
                q = f + t_ * e * d
                if not free(q, 1.) or road[int(q[1]), int(q[0])] > -.6 or walk[int(q[1]), int(q[0])] > -.05: break
                p_ = [p_[0], q]
            if len(p_) > 1 and np.hypot(*(p_[1] - p_[0])) > 1.4: M['line'].append([3, *R2(*np.ravel(p_))])
    elif sd_ % 5 == 3 and end > 3.2: M['bed'] += [R2(*(a + n * (end - .8) + t_ * e * 1.5), math.atan2(t_[1], t_[0]), r.random()) for e in (-1, 1)]
# golf: a flag on every green, a cart beside some
M['pin'], M['cart'] = [], []
for i_, e in enumerate(tag('golf', 'green')):
    q = pos(e)
    if not on(q) or solid(q): continue
    M['pin'].append(R2(*q, r.random() * 6.28, r.random())); a = r.random() * 6.28
    for k_ in range(8):
        g = q + np.array([math.cos(a + k_ * .8), math.sin(a + k_ * .8)]) * 15
        if i_ % 3 < 2 and free(g, 2.) and cov[int(g[1]), int(g[0])] not in (4, 5) and road[int(g[1]), int(g[0])] < -1: M['cart'].append(R2(*g, r.random() * 6.28, r.random())); break
for k_, l_ in (json.load(open(f'{P}/ground.json')).get('put', {}) if os.path.exists(f'{P}/ground.json') else {}).items(): M[k_] = M.get(k_, []) + [q_ for q_ in l_ if not solid(q_)]
GJ_ = json.load(open(f'{P}/ground.json')) if os.path.exists(f'{P}/ground.json') else {}; M['tent'], M['hue'], M['stick'] = [], [], []; M['nocar'] = M.get('nocar', [])
def kerb(p, n):  # how far the kerb is from the middle of the street
    d = 2.
    while d < 12 and road[int(p[1] + n[1] * d), int(p[0] + n[0] * d)] > .15: d += .1
    return d
for x0, z0, x1, z1 in GJ_.get('market', []):  # stalls on both sides of a street, facing the middle
    a_, b_ = np.array([x0, z0]), np.array([x1, z1]); L_ = np.hypot(*(b_ - a_)); d_ = (b_ - a_) / L_; n_ = np.array([-d_[1], d_[0]])
    for sg in (-1, 1):
        for s_ in np.arange(13.5, L_ - 12.5, 3.35):
            p = a_ + d_ * s_; k_ = kerb(p, n_ * sg)
            if not 4 < k_ < 9 or r.random() < .07: continue
            q = p + n_ * sg * (k_ - 1.75); M['tent'].append(R2(*q, math.atan2(-n_[1] * sg, -n_[0] * sg), r.random())); M['nocar'].append(R2(*q, 4.6, 0))
for x0, z0, dx, dz in GJ_.get('painted', []):  # painted corners with white posts: crossing, direction of the street
    d_ = np.array([dx, dz]) / math.hypot(dx, dz); n_ = np.array([-d_[1], d_[0]])
    for e_ in (-1, 1):
        for sg in (-1, 1):
            p = np.array([x0, z0]) + d_ * e_ * 14.6; k_ = kerb(p, n_ * sg)
            if not 4 < k_ < 11: continue
            q = p + n_ * sg * (k_ - 1.25); M['hue'].append(R2(*q, math.atan2(d_[1], d_[0]), 8.2, 2.3, r.random())); M['nocar'].append(R2(*q, 7., 0)); [M['stick'].append(R2(*(p + d_ * u_ + n_ * sg * (k_ - 2.55)), 0, 0)) for u_ in (-3.9, -1.95, 0, 1.95, 3.9)]
M['sail'] = [[*map(float, q_)] for q_ in GJ_.get('sails', [])]; M['wflag'] = []
SG_ = {s_[0]: s_ for s_ in json.load(open(f'{P}/web/world.json')).get('signs', []) if s_[0]}
for nm_ in GJ_.get('flags', []):  # a pair of flags beside these names
    s_ = SG_.get(nm_)
    if s_:
        for sd_, k_ in ((-1, 0), (1, 1)): M['wflag'].append(R2(s_[1] - s_[5] * sd_ * .75 + s_[4] * .05, s_[3] + s_[4] * sd_ * .75 + s_[5] * .05, math.atan2(s_[5], s_[4]), k_))
    else: print('no front for the flags of', nm_)
BL_ = [e for e in tag('amenity', 'place_of_worship') + tag('building', 'church') if 'Mary' in (e['tags'].get('name') or '')]
J = json.load(open(f'{P}/web/world.json')); J['extra'].update({'bell': R2(*pos(BL_[0]))} if BL_ else {}); M['bed'] = M.get('bed', []) + M.pop('bed2', []); J['extra']['more'] = {k: v for k, v in M.items() if v}; json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':'))
print('things', {k: len(v) for k, v in M.items()}, 'fence km', round(sum(np.hypot(*np.diff(np.reshape(l[1:], (-1, 2)), axis=0).T).sum() for l in M['line']) / 1000, 1), 'world.json', round(os.path.getsize(f'{P}/web/world.json') / 1e6, 2), 'MB')
