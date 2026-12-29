"""Step 2b: the compact world the browser loads. python bake_town.py PLACE -> PLACE/web/*.bin
land.bin   heights (2 m, u16) | near.bin splat maps (1 m) | build.bin buildings | trees.bin | props.bin | world.json"""
import sys, json, math, struct, zlib, os, numpy as np, cv2
from scipy import ndimage as nd
from scipy.spatial import cKDTree
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; Z = np.load(f'{P}/raster.npz'); G = Z['G']; H = Z['H']; big = (D * 2, W * 2); un = lambda k: np.unpackbits(Z[k])[:big[0] * big[1]].reshape(big); road, walk, brick, path, water, no = [un(k) for k in ('road', 'walk', 'brick', 'path', 'water', 'no')]; cover = Z['cover']; ph = np.load(f'{P}/photo.npy', mmap_mode='r'); T = json.load(open(f'{P}/town.json')); OUT = f'{P}/web/'; os.makedirs(OUT, exist_ok=True); say = lambda *a: print(*a, flush=True); r = np.random.default_rng(3)


def pack(name, *arrays):
    """Little container: count, then for each array its length and deflated bytes."""
    b = struct.pack('<I', len(arrays)); body = b''
    for a in arrays: raw = np.ascontiguousarray(a).tobytes(); c = zlib.compress(raw, 9); b += struct.pack('<II', len(raw), len(c)); body += c
    open(OUT + name, 'wb').write(b + body); say(name, round((len(b) + len(body)) / 1e6, 2), 'MB from', round(sum(np.asarray(a).nbytes for a in arrays) / 1e6, 1))


at1 = lambda A, x, z: nd.map_coordinates(A, [np.asarray(z) - .5, np.asarray(x) - .5], order=1, mode='nearest')
# ---- ground: roads smoothed across, footprints levelled, rivers sunk
rd1 = cv2.resize(road, (W, D), interpolation=cv2.INTER_AREA) > 0; rw = nd.gaussian_filter(cv2.dilate(np.float32(rd1), np.ones((3, 3), 'u1')), 1.2); G = G * (1 - rw) + nd.gaussian_filter(G, 2.4) * rw; wt1 = cv2.resize(water.astype('f4'), (W, D), interpolation=cv2.INTER_AREA); G = G - .55 * nd.gaussian_filter(np.clip(wt1 * 1.4 - .3, 0, 1), 1.0); G2 = cv2.resize(G, (W // 2, D // 2), interpolation=cv2.INTER_AREA); lo = float(np.floor(G2.min())); sc = 65535 / (float(G2.max()) - lo + 1); h16 = np.uint16((G2 - lo) * sc); d = h16.astype('i4'); d[:, 1:] -= h16[:, :-1]; d[1:, 0] -= h16[:-1, 0]; d = np.uint16(d & 65535); pack('land.bin', np.uint8(d & 255), np.uint8(d >> 8)); hz = lambda x, z: nd.map_coordinates(G2, [np.asarray(z) / 2 - .5, np.asarray(x) / 2 - .5], order=1, mode='nearest')
# ---- buildings
B = T['buildings']; mask = np.zeros(big, 'u1'); fix = lambda a: np.int32(np.round(np.asarray(a) * 32))
for b in B: cv2.fillPoly(mask, [fix(a) for a in b['o'] if len(a) > 2], 1, cv2.LINE_8, 4)
core = [q for q in T['places'] if q[3] not in ('peak', 'spring', 'park', 'playground', 'tree', 'golf_course')]; KC = cKDTree(np.array([[q[0], q[1]] for q in core])); com = {'retail', 'commercial', 'hotel', 'office', 'civic', 'public', 'church', 'school', 'hospital', 'supermarket'}
V, I, tiles = [], [], {}


def biggest(m):
    """Largest full rectangle in a small mask: r0, r1, c0, c1."""
    best = (0, 0, 0, 0, 0); h = np.zeros(m.shape[1], int)
    for i in range(m.shape[0]):
        h = np.where(m[i], h + 1, 0); st = []
        for j in range(len(h) + 1):
            x = h[j] if j < len(h) else 0; s = j
            while st and st[-1][1] >= x:
                s, y = st.pop()
                if y * (j - s) > best[0]: best = (y * (j - s), i - y + 1, i + 1, s, j)
            st.append((s, x))
    return best


def tile(x, z): return int(x // 512) + 20 * int(z // 512)
def add(tl, p, n, uv, par, idx): t = tiles.setdefault(tl, [[], [], [], [], [], 0]); t[0].append(p); t[1].append(n); t[2].append(uv); t[3].append(par); t[4].append(np.asarray(idx) + t[5]); t[5] += len(p)


def ear(poly):
    """Ear clipping for one outline."""
    p = np.asarray(poly); n = len(p); ar = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]); L = list(range(n)) if ar > 0 else list(range(n))[::-1]; out = []; g = 0; cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    while len(L) > 3 and g < 4000:
        g += 1; ok = False
        for i in range(len(L)):
            a, b, c = L[i - 1], L[i], L[(i + 1) % len(L)]
            if cr(p[a], p[b], p[c]) <= 1e-9: continue
            if any(cr(p[a], p[b], p[q]) >= 0 and cr(p[b], p[c], p[q]) >= 0 and cr(p[c], p[a], p[q]) >= 0 for q in L if q not in (a, b, c)): continue
            out.append((a, b, c)); L.pop(i); ok = True; break
        if not ok: L.pop(0)
    if len(L) == 3: out.append(tuple(L))
    return out


WL = []; DR = nd.distance_transform_edt(road == 0).astype('f4')
def walls(tl, ring, y0, y1, style, seed, front):
    """Upright walls round an outline; uv in metres, wall length and height travel along for the windows."""
    p = np.asarray(ring); q = np.roll(p, -1, 0); ar = np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]); 
    if ar < 0: p, q = q[::-1], p[::-1]
    y0, y1 = np.broadcast_to(y0, len(p)), np.broadcast_to(y1, len(p))
    for a, b, t0, t1 in zip(p, q, y0, y1):
        l = math.hypot(*(b - a))
        if l < .25: continue
        n = np.array([(b[1] - a[1]) / l, 0, -(b[0] - a[0]) / l]); h = t1 - t0
        if front and style < 2 and l > 5 and h > 3.9 and seed % 3:  # cloth over some of the shop windows
            m_ = (a + b) / 2 + np.array([n[0], n[2]]) * 6; near_ = DR[min(max(int(m_[1] * 2), 0), big[0] - 1), min(max(int(m_[0] * 2), 0), big[1] - 1)]; k_ = max(1, round(l / 3.1)); w_ = l / k_; dr_ = (b - a) / l; nn_ = np.array([n[0], n[2]])
            if near_ < 9:
                for j_ in range(k_):
                    if (seed * 7 + j_ * 5) % 4 == 0: continue
                    p0, p1 = a + dr_ * (j_ * w_ + .22), a + dr_ * ((j_ + 1) * w_ - .22); q0, q1 = p0 + nn_ * 1.15, p1 + nn_ * 1.15; yt, yb = t0 + 3.62, t0 + 2.98; pr4 = np.repeat([[14, seed, 0, 0]], 4, 0); fn_ = np.array([nn_[0] * .49, .87, nn_[1] * .49]); add(tl, np.array([[p0[0], yt, p0[1]], [p1[0], yt, p1[1]], [q1[0], yb, q1[1]], [q0[0], yb, q0[1]]]), np.repeat(fn_[None], 4, 0), np.array([[0, 0], [w_ - .44, 0], [w_ - .44, 1.3], [0, 1.3]]), pr4, [[0, 1, 2], [0, 2, 3]]); add(tl, np.array([[q0[0], yb - .20, q0[1]], [q1[0], yb - .20, q1[1]], [q1[0], yb, q1[1]], [q0[0], yb, q0[1]]]), np.repeat(n[None], 4, 0), np.array([[0, 1.3], [w_ - .44, 1.3], [w_ - .44, 1.5], [0, 1.5]]), pr4, [[0, 1, 2], [0, 2, 3]])
        if style < 3 and l > 3.9 and h > 3.6: WL.append((a[0], a[1], b[0], b[1], n[0], n[2], t0, style, h, 0))
        add(tl, np.array([[a[0], t0, a[1]], [b[0], t0, b[1]], [b[0], t1, b[1]], [a[0], t1, a[1]]]), np.repeat(n[None], 4, 0), np.array([[0, 0], [l, 0], [l, h], [0, h]]), np.repeat([[style, seed, min(255, l * 4), min(255, h * 8)]], 4, 0), [[0, 1, 2], [0, 2, 3]])


HV = f'{P}/raw/city/'; HAS2 = os.path.exists(HV + 'sidewalks.json'); HIST = np.zeros((D, W), 'u1'); more = {}
if HAS2:
    from pyproj import Transformer
    TF2 = Transformer.from_crs(4326, C['crs'], always_xy=True)
    def loc2(p_): e_ = TF2.transform(np.asarray(p_, float)[:, 0], np.asarray(p_, float)[:, 1]); return np.c_[(np.asarray(e_[0]) - C['x0']) * C['unit'], D - (np.asarray(e_[1]) - C['y0']) * C['unit']]
    feat = lambda n_: [f_ for f_ in json.load(open(HV + n_ + '.json'))['features'] if f_.get('geometry')]
    sw_ = np.zeros(big, 'u1')
    for f_ in feat('sidewalks'): cv2.fillPoly(sw_, [fix(loc2(a_)) for a_ in f_['geometry']['rings'] if len(a_) > 2], 1, cv2.LINE_8, 4)
    walk = np.maximum(walk, sw_); say('real pavements', round(float(sw_.sum()) / 4e4, 2), 'hectares')
    for f_ in feat('historic'): cv2.fillPoly(HIST, [np.int32(np.round(loc2(a_) * 16)) for a_ in f_['geometry']['rings'] if len(a_) > 2], 1, cv2.LINE_8, 4)
    more['zeb'] = [(lambda a_: [*(a_[0] + a_[-1]) / 2, math.atan2(-(a_[-1] - a_[0])[0], (a_[-1] - a_[0])[1]), float(np.hypot(*(a_[-1] - a_[0])))])(loc2(l_)) for f_ in feat('crosswalks') for l_ in f_['geometry']['paths']]
    pt = lambda n_: [(loc2([[f_['geometry']['x'], f_['geometry']['y']]])[0], f_['attributes']) for f_ in feat(n_)]; on_ = lambda q_: 3 < q_[0] < W - 3 and 3 < q_[1] < D - 3
    for n_ in ('stops', 'speeds', 'inlets', 'manholes', 'bikes'): more[n_] = [(q_, a_) for q_, a_ in pt(n_) if on_(q_)]
    say('real street things', {k_: len(v_) for k_, v_ in more.items()}, 'historic', int(HIST.sum()))
kinds = {}; info = []; PO = {}; GA = []; marks_ = []
import city_model as cm
CITY = cm.load(P, C, None) if os.path.exists(f'{P}/raw/city/nodes.json') else []; cityfoot = np.zeros(big, 'u1'); FR = np.zeros((0, 8), 'f4'); FW = np.zeros((0, 2))
for b_ in CITY:  # the Jerome's covered entrance is a closed box in the City's model; ours is open, on posts
    if b_['node'] not in (192, 283, 282): continue
    q_ = b_['t'].mean(1); f_ = (q_[:, 0] - 4064.828) * -.277 + (q_[:, 2] - 3218.195) * .961; g_ = hz(q_[:, 0], q_[:, 2]); keep_ = ~((f_ > .25) & (f_ < 10) & (np.abs((q_[:, 0] - 4064.8) * .961 + (q_[:, 2] - 3218.2) * .277) < 9) & (q_[:, 1] < g_ + 9.5))
    for k_ in ('t', 'n', 'uv', 'reg'): b_[k_] = b_[k_][keep_] if b_[k_] is not None else None
    if (~keep_).sum(): say('entrance opened', b_['node'], int((~keep_).sum()))
CITY = [b_ for b_ in CITY if len(b_['t'])]
if CITY:
    pages, fr_ = cm.fronts(CITY, P, 48); FV = []; FW = []; fronted = {}; say('city buildings', len(CITY), 'photographed fronts', len(fr_), 'on', len(pages), 'pages')
    for bi, idx, pg_, uv_, mc in fr_: fronted.setdefault(bi, []).append((idx, pg_, uv_, mc))
    NAMED = np.array([[.33, .13, .08], [.43, .30, .20], [.24, .2, .18], [.56, .54, .5]])
    for bi, b in enumerate(CITY):
        t, n = b['t'].copy(), b['n']; c = b['c']; tl = tile(*c); fp = np.int32(np.round(t[n[:, 1] > .35][:, :, [0, 2]] * 32)); m_ = None
        for q in fp: cv2.fillConvexPoly(cityfoot, q, 1, cv2.LINE_8, 4)
        ymin = t[:, :, 1].min(); fl_ = t.reshape(-1, 3); gr = hz(fl_[:, 0], fl_[:, 2]); low_ = fl_[:, 1] < ymin + .5; fl_[low_, 1] = np.minimum(fl_[low_, 1], gr[low_] - .3); t = fl_.reshape(-1, 3, 3); base = float(np.percentile(gr, 5)) - .3; ar = float((np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2)[n[:, 1] > .35].sum())
        dc = KC.query(c)[0]; shop = ((dc < 32 and c[0] > 3650 and c[1] > 3000) or (math.hypot(c[0] - 4080, c[1] - 3450) < 330 and ar > 140)) and ar > 60; seed = int(r.integers(0, 256)); style = (0, 0, 1, 0, 1, 0, 2)[seed % 7] if shop and ar < 900 else ((0, 0, 2, 1)[seed % 4] if shop else ((3, 3, 4, 3, 3, 5, 6)[seed % 7] if 2800 < c[0] < 3850 and 2350 < c[1] < 3350 else 3 + seed % 4))
        old_ = HIST[max(0, min(D - 1, int(c[1]))), max(0, min(W - 1, int(c[0])))]
        if HAS2 and not shop: style = 3 if old_ else (4, 6, 5, 4, 6, 3)[seed % 6]
        isf = np.zeros(len(t), bool)
        for idx, pg_, uv_, mc in fronted.get(bi, []):
            isf[idx] = True; k_ = t[idx]; FV.append(np.c_[k_.reshape(-1, 3), np.repeat(n[idx], 3, 0), uv_.reshape(-1, 2) + [pg_, 0]]); FW.append(k_.reshape(-1, 3).mean(0)[[0, 2]]); style = int(np.argmin(((NAMED - (mc[::-1] / 255.) ** 2.2) ** 2).sum(1)))
        # the roof takes the nearest of our roof colours to what the City's aerial photo shows there
        rf = t[n[:, 1] > .5].mean(1); rs = seed
        if len(rf): px_ = np.asarray(ph[np.clip((rf[:, 2] * 2).astype(int), 0, big[0] - 1), np.clip((rf[:, 0] * 2).astype(int), 0, big[1] - 1)]).astype('f4'); col = (np.median(px_, 0)[::-1] / 255.) ** 2.2 * .8; o_ = np.argsort(((cm.RC - col) ** 2).sum(1) + .002 * r.random(256)); rs = int(o_[int(r.integers(0, 10))])
        w = np.abs(n[:, 1]) < .35; keys = {}
        for i in np.nonzero(w & isf)[0]: keys.setdefault((round(math.atan2(n[i, 2], n[i, 0]) / .05), round(float(n[i, 0] * t[i, 0, 0] + n[i, 2] * t[i, 0, 2]) / .25)), []).append(i)
        for idx in keys.values():
            nn_ = n[idx].mean(0); nn_[1] = 0; nn_ /= max(np.linalg.norm(nn_), 1e-6); P3 = t[idx].reshape(-1, 3); U = P3 @ np.array([-nn_[2], 0, nn_[0]]); e0, e1 = P3[U.argmin()], P3[U.argmax()]
            mk_ = {275: (0, 4024, 3398, 30), 282: (1, 4080, 3215, 34), 283: (1, 4080, 3215, 34)}.get(b['node']); mc_ = (e0 + e1) / 2
            if mk_ and np.ptp(U) > 3 and np.ptp(P3[:, 1]) > 13 and math.hypot(mc_[0] - mk_[1], mc_[2] - mk_[2]) < mk_[3]: marks_.append([mk_[0], *[round(float(v_), 3) for v_ in (mc_[0], mc_[2], nn_[0], nn_[2], np.ptp(U), hz(np.array([mc_[0]]), np.array([mc_[2]]))[0], P3[:, 1].max())]])
            elif np.ptp(U) > 3.9 and np.ptp(P3[:, 1]) > 3.6: WL.append((e0[0], e0[2], e1[0], e1[2], nn_[0], nn_[2], base, 0, float(np.ptp(P3[:, 1])), 1))
        keys = {}
        for i in np.nonzero(w & ~isf)[0]: keys.setdefault((round(math.atan2(n[i, 2], n[i, 0]) / .05), round(float(n[i, 0] * t[i, 0, 0] + n[i, 2] * t[i, 0, 2]) / .25)), []).append(i)
        for idx in keys.values():
            nn_ = n[idx].mean(0); nn_[1] = 0; nn_ /= max(np.linalg.norm(nn_), 1e-6); tg = np.array([-nn_[2], 0, nn_[0]]); T3 = t[idx]; u_ = T3 @ tg; o_ = np.argsort(u_.min(1)); hi = -1e9; runs = []
            for k in o_:
                if u_[k].min() > hi + .3: runs.append([])
                runs[-1].append(k); hi = max(hi, u_[k].max())
            for g in runs:
                P3 = T3[g].reshape(-1, 3); U = P3 @ tg; u0, L_ = U.min(), np.ptp(U); 
                if L_ < .05: continue
                tops = [P3[np.abs(U - u0 - f * L_) < max(.3, L_ * .2), 1].max(initial=-1e9) for f in (0, 1)]; env = [P3[(U >= u0 + f * L_ - .06 * L_ - .3) & (U <= u0 + f * L_ + .06 * L_ + .3), 1].max(initial=-1e9) for f in np.linspace(.04, .96, 9)]; env = [e_ for e_ in env if e_ > -1e8] or [base + 2]; Ht = max(float(np.percentile(env + tops, 25)), base + 2) - base; ends = P3[U.argmin()], P3[U.argmax()]
                if style in (3, 6) and not shop and old_ and L_ > 3.4 and Ht > 2.4: PO.setdefault(bi, []).append((L_ * (1.6 if Ht < 9 else 1), ends[0][0] / 2 + ends[1][0] / 2, ends[0][2] / 2 + ends[1][2] / 2, nn_[0], nn_[2], L_, float(P3[:, 1].min()), seed))
                if style in (3, 6) and not shop and old_ and 2.4 < L_ < 12:
                    it_ = P3[:, 1].argmax(); rise_ = float(P3[it_, 1] - max(tops)); off_ = abs(float(U[it_] - u0) - L_ / 2)
                    if rise_ > .9 and off_ < L_ * .22: GA.append([round(float(v_), 2) for v_ in (P3[it_, 0], P3[it_, 2], nn_[0], nn_[2], P3[it_, 1], L_ / 2, rise_, seed)])
                if L_ > 3.9 and Ht > 3.6 and (style < 3 or KC.query(c)[0] < 90): WL.append((ends[0][0], ends[0][2], ends[1][0], ends[1][2], nn_[0], nn_[2], base, style, Ht, 0))
                bw_ = float(hz(np.linspace(ends[0][0], ends[1][0], 5), np.linspace(ends[0][2], ends[1][2], 5)).min()) - .3; bw_ = max(base, min(bw_, float(P3[:, 1].min()) + 3.)); Ht = max(Ht + base - bw_, .5); (globals().setdefault('BLC', []).append([round(float(v_), 2) for v_ in (ends[0][0], ends[0][2], ends[1][0], ends[1][2], nn_[0], nn_[2], bw_, Ht, seed, u0, style)]) if 3 <= style <= 6 and not shop and L_ > 8.5 and Ht > 5.3 and ar > 200 else None); add(tl, P3, np.repeat(nn_[None], len(P3), 0), np.c_[U - u0, np.maximum(P3[:, 1] - bw_, 0)], np.repeat([[style, seed, min(255, L_ * 4), min(254, Ht * 8)]], len(P3), 0), np.arange(len(P3)).reshape(-1, 3))
        for kind_ in (0, 1, 2):
            k = np.nonzero((n[:, 1] >= .35) & (n[:, 1] < .985) if kind_ == 0 else (n[:, 1] >= .985 if kind_ == 1 else (n[:, 1] <= -.35) & (t[:, :, 1].min(1) > ymin + 1.5)))[0]
            if not len(k): continue
            nk = n[k]; th = np.cross([0, 1., 0], nk); ln_ = np.linalg.norm(th, axis=1, keepdims=True); th = np.where(ln_ > .05, th / np.maximum(ln_, 1e-6), [1., 0, 0]); ts = np.cross(nk, th); T3 = t[k]; uv_ = np.stack([(T3 * th[:, None]).sum(-1), (T3 * ts[:, None]).sum(-1)], -1).reshape(-1, 2); uv_ = uv_ - np.floor(uv_.min(0) / 10) * 10; add(tl, T3.reshape(-1, 3), np.repeat(nk, 3, 0), np.mod(uv_, 500), np.repeat([[(8 + (seed >> 3) % 4, 12, 13)[kind_], rs, 0, 0]], len(k) * 3, 0), np.arange(len(k) * 3).reshape(-1, 3))
        ny_ = n[:, 1]; a_ = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; pit_ = (ny_ > .35) & (ny_ < .975)
        if not shop and seed % 4 < 3 and a_[pit_].sum() > .45 * max(ar, 1) and ar > 70:  # a chimney by the ridge
            v_ = t[pit_].reshape(-1, 3); q_ = v_[v_[:, 1].argmax()]; m0 = v_[v_[:, 1] > q_[1] - .5].mean(0); q_ = q_ * .75 + m0 * .25; mid_ = v_.mean(0); d_ = mid_[[0, 2]] - q_[[0, 2]]; d_ = d_ / max(np.hypot(*d_), .1); ang = math.atan2(n[pit_][0][2], n[pit_][0][0]); ca, sa = math.cos(ang), math.sin(ang); cx_, cz_ = q_[0] + d_[0] * 1.3, q_[2] + d_[1] * 1.3; y0_, y1_ = q_[1] - 1.6, q_[1] + .75 + (seed % 5) * .1; w_, e_ = .38 + (seed % 3) * .08, .55
            co_ = [(cx_ + ca * u_ * w_ - sa * v2 * e_, cz_ + sa * u_ * w_ + ca * v2 * e_) for u_, v2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for i_ in range(4):
                p0, p1 = co_[i_], co_[(i_ + 1) % 4]; nn3 = np.array([p1[1] - p0[1], 0, -(p1[0] - p0[0])]); nn3 = nn3 / max(np.linalg.norm(nn3), 1e-6); mm = np.array([(p0[0] + p1[0]) / 2 - cx_, 0, (p0[1] + p1[1]) / 2 - cz_]); nn3 = nn3 if nn3 @ mm > 0 else -nn3; l_ = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); h2 = y1_ - y0_
                add(tl, np.array([[p0[0], y0_, p0[1]], [p1[0], y0_, p1[1]], [p1[0], y1_, p1[1]], [p0[0], y1_, p0[1]]]), np.repeat(nn3[None], 4, 0), np.array([[0, .36], [l_, .36], [l_, 1.36], [0, 1.36]]), np.repeat([[5, seed, 4, 60]], 4, 0), [[0, 1, 2], [0, 2, 3]])
            add(tl, np.array([[p_[0], y1_, p_[1]] for p_ in co_]), np.repeat([[0, 1., 0]], 4, 0), np.zeros((4, 2)), np.repeat([[12, seed, 0, 0]], 4, 0), [[0, 1, 2], [0, 2, 3]]); chim_ = globals().get('chim_', 0) + 1
        fl_k = np.nonzero(ny_ >= .985)[0]
        if len(fl_k) and a_[fl_k].sum() > 130 and (shop or a_[fl_k].sum() > 260):  # what stands on a flat roof
            o_ = t[fl_k].reshape(-1, 3)[:, [0, 2]].min(0) - 1; sz = np.ceil((np.ptp(t[fl_k].reshape(-1, 3)[:, [0, 2]], 0) + 2) * 2).astype(int)
            if sz.max() < 400:
                R_ = np.full((sz[1], sz[0]), -1e4, 'f4')
                for k_ in fl_k[np.argsort(t[fl_k][:, :, 1].mean(1))]: cv2.fillConvexPoly(R_, np.int32(np.round((t[k_][:, [0, 2]] - o_) * 2 * 16)), float(t[k_][:, 1].mean()), cv2.LINE_8, 4)
                ok_ = (R_ > ymin + 2.4) & (cv2.dilate(R_, np.ones((3, 3))) - cv2.erode(R_, np.ones((3, 3))) < .25); D_r = cv2.distanceTransform(np.uint8(ok_), cv2.DIST_L2, 3); rg = np.random.default_rng(int(seed) * 977 + int(c[0])); P_ = np.argwhere(D_r > 4.4); got = []
                if len(P_):
                    tr_ = t[fl_k[np.argmax(a_[fl_k])]]; e_ = tr_[1] - tr_[0]; yaw_ = math.atan2(e_[2], e_[0])
                    for j_ in rg.permutation(len(P_))[:60]:
                        z_, x_ = P_[j_]; q_ = o_ + np.array([x_ + .5, z_ + .5]) / 2
                        if len(got) >= min(9, 1 + a_[fl_k].sum() / 110): break
                        if any(np.hypot(*(q_ - g_)) < 3.6 for g_ in got): continue
                        got.append(q_); globals().setdefault('ROOF', []).append([round(float(v_), 2) for v_ in (q_[0], R_[z_, x_] - lo, q_[1], yaw_ + 1.5708 * rg.integers(0, 4), rg.random())] + [int(rg.choice([0, 0, 1, 1, 2]))])
        kinds[('city', style)] = kinds.get(('city', style), 0) + 1; info.append((c[0], c[1], 0))
    FR = np.float32(np.concatenate(FV)); FW = np.array(FW); FR[:, 1] -= lo
    for i_, pg_ in enumerate(pages): cv2.imwrite(OUT + f'front{i_}.webp', pg_, [cv2.IMWRITE_WEBP_QUALITY, 80]); cv2.imwrite(OUT + f'front{i_}s.webp', cv2.resize(pg_, (2048, 2048), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 80])
for bi, b in enumerate(B):
    ring = np.array(b['o'][0]) if b['o'] else np.zeros((0, 2))
    if len(ring) < 4: continue
    ring = ring[:-1] if np.hypot(*(ring[0] - ring[-1])) < .3 else ring; c = ring.mean(0)
    if len(ring) < 3 or not (4 < c[0] < W - 4 and 4 < c[1] < D - 4): continue
    if CITY:
        x0_, z0_ = (ring.min(0) * 2).astype(int).clip(0); x1_, z1_ = (ring.max(0) * 2).astype(int) + 2; m_ = np.zeros((z1_ - z0_, x1_ - x0_), 'u1'); cv2.fillPoly(m_, [np.int32(np.round(ring * 2 - [x0_, z0_]))], 1); cf_ = cityfoot[z0_:z1_, x0_:x1_]; m_ = m_[:cf_.shape[0], :cf_.shape[1]]
        if (m_ * cf_).sum() > .25 * max(m_.sum(), 1): mask[z0_:z1_, x0_:x1_][m_ > 0] = 0; continue  # the City has this one
    ring = cv2.approxPolyDP(np.float32(ring).reshape(-1, 1, 2), .22, True).reshape(-1, 2).astype('f8') if len(ring) > 4 else ring
    if len(ring) < 3: continue
    x0, z0 = np.floor(ring.min(0) * 2).astype(int) - 1; x1, z1 = np.ceil(ring.max(0) * 2).astype(int) + 2; x0, z0 = max(x0, 0), max(z0, 0); m = np.zeros((z1 - z0, x1 - x0), 'u1'); cv2.fillPoly(m, [np.int32(np.round((ring * 2 - [x0, z0]) * 16))], 1, cv2.LINE_8, 4); hh = H[z0:z1, x0:x1]; m = m[:hh.shape[0], :hh.shape[1]]; inn = cv2.erode(m, np.ones((3, 3), 'u1')); s = hh[(inn if inn.sum() > 12 else m) > 0]; area = m.sum() / 4.; t = b['t']; seen = len(s) > 6 and not no[z0:z1, x0:x1][:m.shape[0], :m.shape[1]][m > 0].mean() > .4 and np.median(s) > 1.8
    gy = hz(ring[:, 0], ring[:, 1]); base = float(gy.min()) - .3; floor_ = float(np.median(gy)); lev = t.get('building:levels', ''); lev = float(lev) if lev.replace('.', '').isdigit() else (2 if area > 70 else 1); dc = KC.query(c)[0]; shop = (dc < 32 and c[0] > 3650 and c[1] > 3000) or (math.hypot(c[0] - 4080, c[1] - 3450) < 330 and area > 140) or t['building'] in com or 'shop' in t or 'amenity' in t; seed = int(r.integers(0, 256)); tl = tile(*c)
    if seen: p15, p50, p95 = np.percentile(s, [15, 50, 95]); spread = p95 - p15
    else: p15, p50, p95 = lev * 2.9, lev * 3.1 + .4, lev * 3.1 + (2.2 if not shop else .4); spread = p95 - p15
    flat = shop and spread < 3.2 or spread < 1.25 or (area > 900 and spread < 4); big_ = area > 420
    style = (0, 0, 1, 0, 1, 0, 2)[seed % 7] if shop and not big_ else ((0, 0, 2, 1)[seed % 4] if shop else ((3, 3, 4, 3, 3, 5, 6)[seed % 7] if 2800 < c[0] < 3850 and 2350 < c[1] < 3350 else 3 + seed % 4))  # 0 brick, 1 sandstone, 2 lodge stone and timber, 3 painted boards, 4 dark wood, 5 log and stone, 6 stucco
    kinds[(style, flat)] = kinds.get((style, flat), 0) + 1; roof = 8 + (seed >> 3) % 4
    if flat:
        top = floor_ + max(2.6, (np.percentile(s, 70) if seen else p95)); walls(tl, ring, base, top + .55, style, seed, 1); e = ear(ring); add(tl, np.c_[ring[:, 0], np.full(len(ring), top), ring[:, 1]], np.repeat([[0, 1., 0]], len(ring), 0), ring - ring.min(0), np.repeat([[12, seed, 0, 0]], len(ring), 0), e); info.append((c[0], c[1], top - floor_)); continue
    (cx, cz), (w_, d_), an = cv2.minAreaRect(np.float32(ring)); a = math.radians(an); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]]); q = (ring - c) @ np.stack([u, v], 1); lo_ = q.min(0) - .5; nx, ny = np.ceil((q.max(0) - lo_ + .5) * 2).astype(int); M = np.zeros((ny, nx), 'u1'); cv2.fillPoly(M, [np.int32(np.round((q - lo_) * 32))], 1, cv2.LINE_8, 4); M0 = M.copy(); parts = 0; total = M.sum()
    while parts < 5 and M.sum() > .07 * total and M.sum() > 24:
        A_, r0, r1, c0, c1 = biggest(M > 0)
        if A_ < 24 or min(r1 - r0, c1 - c0) < 4: break
        M[r0:r1, c0:c1] = 0; parts += 1; x_a, x_b, y_a, y_b = c0 / 2 + lo_[0], c1 / 2 + lo_[0], r0 / 2 + lo_[1], r1 / 2 + lo_[1]; W2 = lambda X, Y: c + u * X + v * Y; long_x = (x_b - x_a) >= (y_b - y_a)
        if seen:
            gx_, gy_ = np.meshgrid(np.linspace(x_a + .6, x_b - .6, 12), np.linspace(y_a + .6, y_b - .6, 12)); w2 = c + gx_[..., None] * u + gy_[..., None] * v; hs = H[np.clip((w2[..., 1] * 2).astype(int), 0, big[0] - 1), np.clip((w2[..., 0] * 2).astype(int), 0, big[1] - 1)]; hs = np.where(hs < 1.5, np.nan, hs); L_ = np.nanmedian(hs, 1 if long_x else 0) if np.isfinite(hs).any() else np.array([p15] * 12); L_ = np.nan_to_num(L_, nan=p50); ea, ri = np.percentile(L_[[0, 1, -2, -1]], 40), np.percentile(L_, 92); hs = np.nan_to_num(hs, nan=p50)
        else: ea, ri = p15, p95
        half = ((y_b - y_a) if long_x else (x_b - x_a)) / 2; ri = np.clip(ri, ea + .12, ea + half * 1.25); ea = max(2.3, ea); ri = max(ri, ea + (.25 if ri - ea < .5 else half * .28)); fl = ri - ea < .6; ye, yr = floor_ + ea, floor_ + ri
        cn = [W2(x_a, y_a), W2(x_b, y_a), W2(x_b, y_b), W2(x_a, y_b)]; walls(tl, cn, base, ye, style, seed, parts == 1); o = .55  # eaves
        if long_x: e1, e2, g1, g2 = [W2(x_a - o, y_a - o), W2(x_b + o, y_a - o)], [W2(x_b + o, y_b + o), W2(x_a - o, y_b + o)], W2(x_a - o, (y_a + y_b) / 2), W2(x_b + o, (y_a + y_b) / 2); gables = [(cn[0], cn[3], W2(x_a, (y_a + y_b) / 2), -u), (cn[2], cn[1], W2(x_b, (y_a + y_b) / 2), u)]; out1, out2 = -v, v
        else: e1, e2, g1, g2 = [W2(x_a - o, y_b + o), W2(x_a - o, y_a - o)], [W2(x_b + o, y_a - o), W2(x_b + o, y_b + o)], W2((x_a + x_b) / 2, y_b + o), W2((x_a + x_b) / 2, y_a - o); gables = [(cn[0], cn[1], W2((x_a + x_b) / 2, y_a), -v), (cn[2], cn[3], W2((x_a + x_b) / 2, y_b), v)]; out1, out2 = -u, u
        sl = (yr - ye) / max(half, .5); yo = ye - o * sl; run = math.hypot(half + o, yr - yo); ln = math.hypot(*(np.asarray(e1[1]) - e1[0]))
        for e, (ga, gb), ou in ((e1, (g2, g1), out1), (e2, (g1, g2), out2)):
            n = np.array([ou[0] * sl, 1, ou[1] * sl]); n /= np.linalg.norm(n); ps = np.array([[e[0][0], yo, e[0][1]], [e[1][0], yo, e[1][1]], [ga[0], yr, ga[1]], [gb[0], yr, gb[1]]]); add(tl, ps, np.repeat(n[None], 4, 0), np.array([[0, 0], [ln, 0], [ln, run], [0, run]]), np.repeat([[roof, seed, 0, 0]], 4, 0), [[0, 1, 2], [0, 2, 3]]); fd = np.array([ou[0], 0, ou[1]]); add(tl, np.array([ps[0] - [0, .24, 0], ps[1] - [0, .24, 0], ps[1], ps[0]]), np.repeat(fd[None], 4, 0), np.array([[0, 0], [ln, 0], [ln, .24], [0, .24]]), np.repeat([[13, seed, 0, 0]], 4, 0), [[0, 1, 2], [0, 2, 3]])  # and the fascia
        for ga, gb, gp, gn in gables: wd = math.hypot(*(np.asarray(gb) - ga)); add(tl, np.array([[ga[0], ye, ga[1]], [gb[0], ye, gb[1]], [gp[0], yr, gp[1]]]), np.repeat([[gn[0], 0, gn[1]]], 3, 0), np.array([[0, ye - base], [wd, ye - base], [wd / 2, yr - base]]), np.repeat([[style, seed, min(255, wd * 4), 255]], 3, 0), [[0, 1, 2]])
        if parts == 1 and style > 2 and not fl:
            sq = lambda q_, a_, b_: [np.asarray(q_) + u * i_ * a_ + v * j_ * b_ for i_, j_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; ax_ = u if long_x else v; mid_ = W2((x_a + x_b) / 2, (y_a + y_b) / 2); half_l = ((x_b - x_a) if long_x else (y_b - y_a)) / 2
            if seed % 3: walls(tl, sq(mid_ + ax_ * half_l * (.30 + .3 * (seed % 5) / 5) + (out1 * .9), .52, .40), yr - 1.6, yr + 1.05, (0, 1)[seed % 2], seed, 0); cp_ = np.array(sq(mid_ + ax_ * half_l * (.30 + .3 * (seed % 5) / 5) + (out1 * .9), .60, .48)); add(tl, np.c_[cp_[:, 0], np.full(4, yr + 1.06), cp_[:, 1]], np.repeat([[0, 1., 0]], 4, 0), cp_ - cp_[0], np.repeat([[12, seed, 0, 0]], 4, 0), [[0, 1, 2], [0, 2, 3]])  # a chimney
            if seed % 4 and ye - floor_ > 2.9 and half_l > 3:  # a porch on the side that looks at the street
                dst = [DR[min(max(int(q_[1] * 2), 0), big[0] - 1), min(max(int(q_[0] * 2), 0), big[1] - 1)] for q_ in (mid_ + out1 * (half + 4), mid_ + out2 * (half + 4))]; ou = out1 if dst[0] < dst[1] else out2; pl_ = min(half_l * .8, 5.5); a0, b0 = mid_ + ou * half - ax_ * pl_, mid_ + ou * half + ax_ * pl_; dp_ = 2.1; yh, ylw = floor_ + 2.95, floor_ + 2.55; n = np.array([ou[0] * .19, 1, ou[1] * .19]); n /= np.linalg.norm(n); a1_, b1_ = a0 + ou * (dp_ + .3), b0 + ou * (dp_ + .3); add(tl, np.array([[a0[0], yh, a0[1]], [b0[0], yh, b0[1]], [b1_[0], ylw, b1_[1]], [a1_[0], ylw, a1_[1]]]), np.repeat(n[None], 4, 0), np.array([[0, 0], [2 * pl_, 0], [2 * pl_, dp_], [0, dp_]]), np.repeat([[roof, seed, 0, 0]], 4, 0), [[0, 1, 2], [0, 2, 3]]); add(tl, np.array([[a1_[0], ylw - .22, a1_[1]], [b1_[0], ylw - .22, b1_[1]], [b1_[0], ylw, b1_[1]], [a1_[0], ylw, a1_[1]]]), np.repeat([[ou[0], 0, ou[1]]], 4, 0), np.array([[0, 0], [2 * pl_, 0], [2 * pl_, .22], [0, .22]]), np.repeat([[13, seed, 0, 0]], 4, 0), [[0, 1, 2], [0, 2, 3]])
                for q_ in np.linspace(-.97, .97, max(3, int(pl_ / 1.3) + 1)): walls(tl, sq(mid_ + ou * (half + dp_) + ax_ * pl_ * q_, .14, .14), base, ylw - .1, 13, seed, 0)
    if parts == 0: top = floor_ + max(2.6, p50); walls(tl, ring, base, top, style, seed, 1); add(tl, np.c_[ring[:, 0], np.full(len(ring), top), ring[:, 1]], np.repeat([[0, 1., 0]], len(ring), 0), ring - ring.min(0), np.repeat([[12, seed, 0, 0]], len(ring), 0), ear(ring))
    info.append((c[0], c[1], p95))
mask = np.maximum(mask, cityfoot); np.save(f'{P}/cityfoot.npy', mask); pack('fronts.bin', FR)
vb, ib, meta, vo, io_ = [], [], [], 0, 0
for k in sorted(tiles):
    p, n, uv, pr, ix = [np.concatenate(a) for a in tiles[k][:5]]; ix = np.asarray(ix, 'u4').reshape(-1, 3); ox, oz = (k % 20) * 512 + 256, (k // 20) * 512 + 256
    a, b_, c_ = p[ix[:, 0]], p[ix[:, 1]], p[ix[:, 2]]; f = (np.cross(b_ - a, c_ - a) * n[ix[:, 0]]).sum(1) < 0; ix[f] = ix[f][:, [0, 2, 1]]
    q = np.zeros(len(p), [('p', '<i2', 4), ('n', 'i1', 4), ('uv', '<u2', 2), ('q', 'u1', 4)]); q['p'][:, 0] = np.round((p[:, 0] - ox) * 64); q['p'][:, 1] = np.round((p[:, 1] - lo) * 32 - 32000); q['p'][:, 2] = np.round((p[:, 2] - oz) * 64); q['n'][:, :3] = np.round(n * 127); q['uv'] = np.clip(np.round(uv * 128), 0, 65535); q['q'] = pr; vb.append(q); ib.append(ix.ravel()); meta.append([ox, oz, vo, io_, ix.size, float(p[:, 1].min()), float(p[:, 1].max())]); vo += len(q); io_ += ix.size
Vb, Ib = np.concatenate(vb), np.concatenate(ib); raw = Vb.view('u1').reshape(len(Vb), 20); dl = raw.copy(); dl[1:] -= raw[:-1]; ii = Ib.astype('i4'); di = ii.copy(); di[1:] -= ii[:-1]; di = np.uint32((di << 1) ^ (di >> 31)); pack('build.bin', dl.T, di.view('u1').reshape(-1, 4).T); say('buildings', len(info), 'vertices', len(Vb), 'triangles', len(Ib) // 3, kinds)
# ---- trees: tops of the crowns in the scan; colour of the spring photograph tells needles from leaves
hs = H.copy(); hs[mask > 0] = 0; hs[cv2.dilate(road, np.ones((3, 3), 'u1')) > 0] *= .0; sm = nd.gaussian_filter(hs, 1.3); pk = np.zeros(big, bool)
for a, b, w in ((2.2, 5, 5), (5, 10, 9), (10, 17, 13), (17, 46, 17)): pk |= (sm == nd.maximum_filter(sm, w)) & (sm >= a) & (sm < b)
i, j = np.nonzero(pk); t_ = nd.maximum_filter(H, 3)[i, j]; hsv = cv2.cvtColor(cv2.blur(np.asarray(ph), (5, 5)), cv2.COLOR_BGR2HSV)[i, j].astype('f4'); needle = (hsv[:, 0] > 30) & (hsv[:, 0] < 98) & (hsv[:, 1] > 42) & (hsv[:, 2] < 138) & (t_ > 3); X = np.c_[j / 2 + .25, i / 2 + .25]; say('scanned trees', len(X), 'needle share', needle.mean().round(2))
gap = cv2.resize(np.uint8(no), (W, D), interpolation=cv2.INTER_AREA) > 0; lum = cv2.resize(np.asarray(ph), (W, D), interpolation=cv2.INTER_AREA); hv = cv2.cvtColor(lum, cv2.COLOR_BGR2HSV).astype('f4'); lm = lum.mean(-1); sd = np.sqrt(np.maximum(cv2.blur(lm ** 2, (7, 7)) - cv2.blur(lm, (7, 7)) ** 2, 0)); scan = np.zeros((D, W), 'f4'); np.add.at(scan, (np.minimum(X[:, 1].astype(int), D - 1), np.minimum(X[:, 0].astype(int), W - 1)), 1.); scan = cv2.blur(scan, (9, 9)); f0 = np.clip(cv2.blur(lm, (7, 7)) / 14, 0, 17).astype(int); f1 = np.clip(sd / 6, 0, 8).astype(int); f2 = np.clip(cv2.blur(hv[..., 1], (7, 7)) / 28, 0, 5).astype(int); key = (f0 * 9 + f1) * 6 + f2; num = np.bincount(key[~gap], scan[~gap], 18 * 54); den = np.bincount(key[~gap], minlength=18 * 54); rate = np.where(den > 200, num / np.maximum(den, 1), 0); free = cv2.resize(np.uint8((road | walk | path | brick | water | mask) > 0), (W, D), interpolation=cv2.INTER_AREA) == 0; dens = np.where(gap & free & (lm > 4), rate[key], 0); pt = np.argwhere(r.random((D, W)) < dens * 1.1); dk = hv[pt[:, 0], pt[:, 1]]; nd2 = (dk[:, 0] > 30) & (dk[:, 0] < 98) & (dk[:, 1] > 42) & (dk[:, 2] < 120); pool = t_[t_ < 24]; X2 = np.c_[pt[:, 1] + r.random(len(pt)), pt[:, 0] + r.random(len(pt))]; say('from the photograph', len(X2))
X = np.vstack([X, X2]); t_ = np.r_[t_, pool[r.integers(0, len(pool), len(X2))]]; needle = np.r_[needle, nd2]; cv_ = cover[np.clip((X[:, 1] * 2).astype(int), 0, big[0] - 1), np.clip((X[:, 0] * 2).astype(int), 0, big[1] - 1)]; ok = (~np.isin(cv_, (3, 4, 5))) & (X[:, 0] > 1) & (X[:, 1] > 1) & (X[:, 0] < W - 1) & (X[:, 1] < D - 1); X, t_, needle = X[ok], t_[ok], needle[ok]; dw = nd.distance_transform_edt(cv2.resize(water, (W, D), interpolation=cv2.INTER_NEAREST) == 0)[X[:, 1].astype(int), X[:, 0].astype(int)]
kind = np.where(needle, np.where(r.random(len(X)) < .5, 0, 1), np.where(t_ < 4.2, 5 + (r.random(len(X)) < .45), np.where((dw < 28) | (t_ > 15), np.where(r.random(len(X)) < .6, 4, 3), np.where(r.random(len(X)) < .72, 2, 3))))  # 0,1 spruce and fir; 2,3 aspen gold and amber; 4 cottonwood; 5,6 scrub red and yellow
# ---- the city's own list of park and street trees: the real kind, in the real place
CT = f'{P}/raw/city/'; HAS = os.path.exists(CT + 'trees.json')
if HAS:
    from pyproj import Transformer
    TF = Transformer.from_crs(4326, C['crs'], always_xy=True); loc = lambda x_, y_: (lambda e_: ((np.asarray(e_[0]) - C['x0']) * C['unit'], D - (np.asarray(e_[1]) - C['y0']) * C['unit']))(TF.transform(np.asarray(x_, float), np.asarray(y_, float)))
    KD = dict(POAN=4, POAC5=4, PO=4, POAL=4, POFR=4, SA=4, POTR1=2, PIPU=1, PIEN=0, ABCO=1, PSME=0, AB=0, PIPO=0, PICO=0, PINI=0, PISY=0, PIED=0, PIST2=0, PI2=0, FRPE=2, FRAM=3, TICO=3, ULS=3, ULAM=3, ULPU=3, ROPS=3, BE=2, AEGL=3, ACPL=3 + 8, ACSA1=3 + 8, ACFR=3 + 8, ACRU=3 + 8, AC=3 + 8, ACNE=2, ACGI=5, ACTA=5, MA2=3 + 16, PRVI=5, CR=5, SO=3 + 8, PR=5, SYRE=6, JUSC=0); ct = [q for q in json.load(open(CT + 'trees.json'))['features'] if q['attributes']['STATUS'] == 'Alive' and q.get('geometry') and q['attributes']['SPECIES_CO'] in KD]; cx, cz = loc([q['geometry']['x'] for q in ct], [q['geometry']['y'] for q in ct]); cp = np.c_[cx, cz]; ck = np.array([KD[q['attributes']['SPECIES_CO']] for q in ct]); cd = np.array([float(q['attributes']['DBH_EXACT'] or 0) for q in ct]); ok = (cp[:, 0] > 3) & (cp[:, 1] > 3) & (cp[:, 0] < W - 3) & (cp[:, 1] < D - 3); cp, ck, cd = cp[ok], ck[ok], cd[ok]
    hm = nd.maximum_filter(np.where(mask > 0, 0, H), 5)[(cp[:, 1] * 2).astype(int), (cp[:, 0] * 2).astype(int)]; hh_ = np.where(hm > 2, hm, np.clip(2.5 + cd * .55, 2.5, 16)); hh_ = np.where(ck >= 16, np.minimum(hh_, 6.5), hh_); tk_ = cKDTree(X); dd_, ii_ = tk_.query(cp, distance_upper_bound=4.); drop = np.zeros(len(X), bool); drop[ii_[np.isfinite(dd_)]] = True; X = np.vstack([X[~drop], cp]); t_ = np.r_[t_[~drop], hh_]; kind = np.r_[kind[~drop], ck]; say('city trees', len(cp), 'matched the scan', int(drop.sum()))
# low scrub, sage and oak in drifts over the open slopes
nz = sum(cv2.resize(r.random((D // q_ + 2, W // q_ + 2)).astype('f4'), (W, D), interpolation=cv2.INTER_CUBIC) * w_ for q_, w_ in ((90, .5), (28, .32), (9, .18))); cs = cover[::2, ::2]; Hs = H[::2, ::2]; far_ = np.minimum(nd.distance_transform_edt(1 - np.maximum(np.maximum(road, path), water)[::2, ::2]), nd.distance_transform_edt(1 - np.minimum(mask[::2, ::2], 1)) - 15); far_[np.hypot(*(np.mgrid[0:D, 0:W] - np.array([3450, 4080])[:, None, None])) < 420] = 0; gy_, gx_ = np.gradient(cv2.resize(G.astype('f4'), (W, D), interpolation=cv2.INTER_AREA)); st = np.hypot(gx_, gy_); pr_ = np.clip((nz - .47) * 5, 0, 1) * np.clip(.25 + st * 2.2, 0, 1) * np.isin(cs, (0, 7, 8, 10)) * (Hs < 1.2) * (far_ > 3.2); z3, x3 = np.nonzero(r.random((D, W)) < pr_ * .034); say('scrub', len(x3)); q3 = np.c_[x3 + r.random(len(x3)), z3 + r.random(len(x3))]; q3 = q3[(q3[:, 0] > 2) & (q3[:, 1] > 2) & (q3[:, 0] < W - 2) & (q3[:, 1] < D - 2)]; gp = nd.distance_transform_edt(1 - path[::2, ::2]); gw = nd.distance_transform_edt(1 - water[::2, ::2]); cl_ = cv2.resize(r.random((D // 11 + 2, W // 11 + 2)).astype('f4'), (W, D), interpolation=cv2.INTER_CUBIC); wildc = np.isin(cs, (0, 7, 8, 6, 9)) & (nd.distance_transform_edt(1 - np.maximum(road, walk)[::2, ::2]) > 3.6) & (nd.distance_transform_edt(1 - np.minimum(mask[::2, ::2], 1)) > 9) & (Hs < 6); edge_ = np.maximum(((gp > 3.0) & (gp < 11)) * np.clip(1.25 - gp / 9, 0, 1), ((gw > 1.2) & (gw < 9) & (gp > 2.2)) * np.clip(1.3 - gw / 7, 0, 1) * 1.5) * wildc; ud = np.clip((cl_ - .42) * 4, 0, 1) * edge_; z4, x4 = np.nonzero(r.random((D, W)) < ud * .055); q4 = np.c_[x4 + r.random(len(x4)), z4 + r.random(len(x4))]; z5, x5 = np.nonzero(r.random((D, W)) < np.clip((.62 - cl_) * 4, 0, 1) * edge_ * (Hs < 2) * .015); q5 = np.c_[x5 + r.random(len(x5)), z5 + r.random(len(x5))]; k4_ = np.where(cl_[z4, x4] + r.random(len(z4)) * .3 > .82, 5, 6); X = np.vstack([X, q4, q5]); t_ = np.r_[t_, r.uniform(.8, 2.3, len(q4)), r.uniform(3.2, 7.5, len(q5))]; kind = np.r_[kind, k4_, np.where(r.random(len(q5)) < .75, 2, 3)]; say('bushes and young aspens by the trails and water', len(q4), len(q5))
X = np.vstack([X, q3]); t_ = np.r_[t_, r.uniform(.7, 1.9, len(q3))]; kind = np.r_[kind, np.where(nz[q3[:, 1].astype(int), q3[:, 0].astype(int)] + r.random(len(q3)) * .16 > .72, 5, 6)]
ix_ = (np.clip((X[:, 1] * 2).astype(int), 0, big[0] - 1), np.clip((X[:, 0] * 2).astype(int), 0, big[1] - 1)); way_ = nd.distance_transform_edt(1 - np.maximum(np.maximum(road, path), walk)) / 2; kb_ = kind & 7; ok = (mask[ix_] == 0) & (way_[ix_] > np.where(kb_ >= 5, 2.3, .8)); br_ = np.zeros(big, 'u1'); [cv2.polylines(br_, [fix(b_['p'])], False, 1, int(max(b_['w'], 3) * 2 + 6), cv2.LINE_8, 4) for b_ in T['bridges']]; ok &= br_[ix_] == 0
if os.path.exists(f'{P}/raw/osm.json'):  # nothing grows on courts, fields and in pools
    from pyproj import Transformer as TR2_
    t7_ = TR2_.from_crs(4326, C['crs'], always_xy=True); bare_ = np.zeros(big, 'u1')
    for e_ in json.load(open(f'{P}/raw/osm.json'))['elements']:
        if (e_.get('tags') or {}).get('leisure') in ('pitch', 'swimming_pool', 'playground') and len(e_.get('geometry') or []) > 3: q_ = t7_.transform([v['lon'] for v in e_['geometry']], [v['lat'] for v in e_['geometry']]); cv2.fillPoly(bare_, [fix(np.c_[(np.asarray(q_[0]) - C['x0']) * C['unit'], D - (np.asarray(q_[1]) - C['y0']) * C['unit']])], 1, cv2.LINE_8, 4)
    bare_ = cv2.dilate(bare_, np.ones((7, 7), 'u1')); ok &= bare_[ix_] == 0
say('plants taken off ways, roofs and bridges', int((~ok).sum())); X, t_, kind = X[ok], t_[ok], kind[ok]; t_ = np.minimum(t_, np.where((kind & 7) < 2, 33., np.where((kind & 7) == 4, 27., 21.)))
o = np.lexsort((X[:, 0] // 32, X[:, 1] // 64 * 1)); cell = (X[:, 1] // 64).astype(int) * 256 + (X[:, 0] // 64).astype(int); o = np.argsort(cell, kind='stable'); X, t_, kind, cell = X[o], t_[o], kind[o], cell[o]; tr = np.zeros(len(X), [('x', '<u2'), ('z', '<u2'), ('h', 'u1'), ('k', 'u1')]); tr['x'] = np.round(X[:, 0] / W * 65535); tr['z'] = np.round(X[:, 1] / D * 65535); tr['h'] = np.clip(np.round(t_ * 6), 1, 255); tr['k'] = kind; start = np.searchsorted(cell, np.arange(256 * 128 + 1)).astype('<u4'); pack('trees.bin', tr['x'], tr['z'], tr['h'], tr['k'], start); say('trees', len(X), np.bincount(kind))
# ---- ground cover maps
def sdf(m, lim=8.):
    q = nd.distance_transform_edt(m) - nd.distance_transform_edt(1 - m); q = q / 2; return np.uint8(np.clip(np.round(cv2.resize(q.astype('f4'), (W, D), interpolation=cv2.INTER_AREA) * 127 / lim + 128), 0, 255))
side = np.zeros(big, 'u1'); lat = np.full(big, 99., 'f4')
for q in T['lanes']:
    a = np.array(q['p'])
    if q['kind'] in ('residential', 'tertiary', 'secondary', 'primary', 'trunk', 'unclassified', 'living_street') and q['name']:
        mid = a.mean(0)
        if not HAS2 and (mid[0] > 3000 and mid[1] > 2500 or KC.query(mid)[0] < 120): cv2.polylines(side, [fix(a)], False, 1, int((q['w'] + 5.2) * 2), cv2.LINE_8, 4)  # town streets have pavements
        if not q['one'] and q['kind'] in ('trunk', 'primary', 'secondary', 'tertiary') and q['w'] > 8 and not (os.path.exists(f'{P}/mainroad.json') and 'Main Street' in q['name'] and mid[0] > 3085): # signed distance to the middle of the street; the small streets have no line
            for s0, s1 in zip(a[:-1], a[1:]):
                l = np.hypot(*(s1 - s0))
                if l < .2: continue
                x0, z0 = np.floor((np.minimum(s0, s1) - 7) * 2).astype(int); x1, z1 = np.ceil((np.maximum(s0, s1) + 7) * 2).astype(int); x0, z0, x1, z1 = max(x0, 0), max(z0, 0), min(x1, big[1]), min(z1, big[0])
                if x1 <= x0 or z1 <= z0: continue
                gx, gz = np.meshgrid((np.arange(x0, x1) + .5) / 2 - s0[0], (np.arange(z0, z1) + .5) / 2 - s0[1]); t0 = (gx * (s1 - s0)[0] + gz * (s1 - s0)[1]) / l; dd = (gx * (s1 - s0)[1] - gz * (s1 - s0)[0]) / l; e = np.maximum(np.maximum(-t0, t0 - l), 0); v = np.where(e < .6, dd, 99); s = lat[z0:z1, x0:x1]; s[:] = np.where(np.abs(v) < np.abs(s), v, s)
ap = [q for q in T['lanes'] if q['kind'] not in ('trail', 'service', 'track') and q['name']]; ends = {}
for q in ap:
    for p_ in q['p']: k = (round(p_[0]), round(p_[1])); ends.setdefault(k, set()).add(q['name'])
cross = np.array([k for k, v in ends.items() if len(v) > 1], 'f4').reshape(-1, 2); jn = np.ones(big, 'u1'); [cv2.circle(jn, (int(x * 2), int(z * 2)), 15, 0, -1) for x, z in cross]; lat = np.where(jn > 0, lat, 99.)  # no lines across a junction
yq_, xq_ = np.mgrid[0:big[0], 0:big[1]]; dt2_ = (((xq_ - 8160) ** 2 + (yq_ - 6900) ** 2) < 680 ** 2) & np.isin(cover, (0, 7, 8)) & (mask == 0) & (water == 0) & (nd.distance_transform_edt(np.maximum(mask, cityfoot) == 0) < 44); del yq_, xq_; walk[dt2_] = 1; walk = np.maximum(walk, side); walk[road > 0] = 0; road0 = road.copy(); soft = lambda m, s=1.6: np.uint8(cv2.GaussianBlur(m.astype('f4'), (0, 0), s) > .5); road = soft(road); A = np.stack([sdf(road), sdf(soft(np.maximum(np.maximum(walk, brick), cv2.erode(road, np.ones((7, 7), 'u1'))), 1.6)), sdf(path), np.uint8(np.where(np.abs(cv2.resize(lat, (W, D), interpolation=cv2.INTER_NEAREST)) > 7.8, 255, np.clip(cv2.resize(lat, (W, D), interpolation=cv2.INTER_NEAREST) * 16 + 127, 0, 254)))]); cv1 = cover[::2, ::2].copy(); cv1[cv2.resize(brick, (W, D), interpolation=cv2.INTER_AREA) > 0] = 14; way_c = np.zeros((D, W), 'u1'); [cv2.polylines(way_c, [np.int32(np.round(np.array(q_['p']) * 16))], False, 1, 3 if q_['kind'] == 'trail' else 5, cv2.LINE_8, 4) for q_ in T['lanes'] if len(q_['p']) > 1]; cv1[(cv2.resize(mask, (W, D), interpolation=cv2.INTER_AREA) > 0) & (way_c == 0)] = 13; tm = cv2.resize(cv2.blur(np.uint8(H > 2.5), (1, 1)).astype('f4'), (W, D), interpolation=cv2.INTER_AREA); shade = np.uint8(np.clip(nd.gaussian_filter(np.where(cv1 == 13, 0, tm), 2.5) * 255, 0, 255)); wt = sdf(water); dq = lambda a: np.uint8(np.diff(a.astype('i2'), axis=1, prepend=0) & 255)
bd = nd.distance_transform_edt(cv1 != 13); wild_ = np.isin(cv1, (0, 7, 8)); yy, xx = np.mgrid[0:D, 0:W]; dtown = (np.hypot(xx - 4080, yy - 3450) < 340) & (bd < 30); cv1[wild_ & (bd < 17) & ~dtown] = 1; cv1[wild_ & dtown] = 15  # gardens round houses, paving round shops
pack('near.bin', *[dq(a) for a in A], cv1, dq(wt), dq(shade[::2, ::2]))
bare = np.float32(cv2.resize(np.asarray(ph), (W, D), interpolation=cv2.INTER_AREA)); k = ((tm < .3) & (cv1 != 13) & (bare.mean(-1) > 50) & (bare.mean(-1) < 225)).astype('f4'); num = np.zeros((D // 4, W // 4, 3), 'f4'); left = np.ones((D // 4, W // 4), 'f4'); b4 = cv2.resize(bare * k[..., None], (W // 4, D // 4), interpolation=cv2.INTER_AREA); k4 = cv2.resize(k, (W // 4, D // 4), interpolation=cv2.INTER_AREA)
for s in (1., 3, 9, 30, 90): ww = cv2.GaussianBlur(k4, (0, 0), s); a = np.clip(ww * 3 - .3, 0, 1) * left; num += cv2.GaussianBlur(b4, (0, 0), s) / np.maximum(ww, 1e-4)[..., None] * a[..., None]; left = left - a
num += left[..., None] * np.array([90, 110, 125.]); cv2.imwrite(OUT + 'tint.webp', np.uint8(np.clip(num, 0, 255)), [cv2.IMWRITE_WEBP_QUALITY, 82])
# ---- crossings, lamps and parked cars
zeb = []; lamps = []; cars = []; dirs = {}
for q in ap:
    a = np.array(q['p'])
    for i_, p_ in enumerate(a):
        for j_ in (i_ - 1, i_ + 1):
            if 0 <= j_ < len(a): v = a[j_] - p_; l = np.hypot(*v); dirs.setdefault((round(p_[0]), round(p_[1])), []).append((v / max(l, .1), q['w'])) if l > 1 else None
town = lambda x, z: x > 3250 and z > 2650
for k in cross:
    if town(*k):
        for v, w in dirs.get((int(k[0]), int(k[1])), []): c = k + v * 8.6; zeb.append([c[0], c[1], math.atan2(v[1], v[0]), w - .6])
if HAS2: zeb = [z_ for z_ in more['zeb'] if on_(z_) and 3 < z_[3] < 30]
for q in ap:
    a = np.array(q['p']); seg = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]
    if q['w'] < 7 or seg[-1] < 20: continue
    f = lambda s: np.array([np.interp(s, seg, a[:, 0]), np.interp(s, seg, a[:, 1])])
    hl, hr = q.get('l', q['w'] / 2), q.get('r', q['w'] / 2); wide_ = hl + hr
    if town(*a.mean(0)) and q['kind'] not in ('trunk', 'primary'):
        v0 = a[-1] - a[0]; v0 = v0 / max(np.hypot(*v0), .1)
        for sg, hw in ((-1, hl), (1, hr)):
            if wide_ < 9.6 or (wide_ < 12.6 and sg < 0): continue  # narrow streets: one side only, or none
            n0 = np.array([-v0[1], v0[0]]) * sg; slant = wide_ > 15.2 and n0[1] - n0[0] > 0  # on the wide streets cars stand slantwise on the south and west side
            for s in np.arange(14, seg[-1] - 12, 3.25 if slant else 6.4):
                if r.random() < (.66 if slant else .60):
                    p_ = f(s); v = f(s + 1) - f(s - 1); v /= max(np.hypot(*v), .1); n = np.array([-v[1], v[0]]) * sg; d_ = np.array([n[1], -n[0]]); c = p_ + n * (hw - (2.75 if slant else 1.2)); h_ = d_ * .5 + n * .866 if slant else d_; cars.append([c[0], c[1], math.atan2(h_[1], h_[0]), r.integers(0, 256)])
    if town(*a.mean(0)):
        for s in np.arange(10, seg[-1] - 6, 27.): p_ = f(s); v = f(s + 1) - f(s - 1); v /= max(np.hypot(*v), .1); sg = 1 if int(s / 27) % 2 else -1; c = p_ + np.array([-v[1], v[0]]) * sg * ((hr if sg > 0 else hl) + .8); lamps.append([c[0], c[1], math.atan2(v[1], v[0]), sg])
if HAS2 and os.path.exists(f'{P}/raw/osm.json'):  # where someone has mapped the real lamps, those
    real_ = np.array([loc2([[e_['lon'], e_['lat']]])[0] for e_ in json.load(open(f'{P}/raw/osm.json'))['elements'] if e_['type'] == 'node' and (e_.get('tags') or {}).get('highway') == 'street_lamp']).reshape(-1, 2); real_ = real_[[bool(on_(q_)) for q_ in real_]]; lt_ = cKDTree(real_); n0_ = len(lamps); lamps = [l_ for l_ in lamps if lt_.query(l_[:2])[0] > 45] + [[x_, z_, 0, 1] for x_, z_ in real_ if not mask[int(z_ * 2), int(x_ * 2)]]; say('lamps', n0_, '->', len(lamps), 'mapped', len(real_))
cj = cKDTree(cross); cars = [c for c in cars if 3 < c[0] < W - 3 and 3 < c[1] < D - 3 and cj.query(c[:2])[0] > 15 and road[int(c[1] * 2), int(c[0] * 2)] and not mask[int(c[1] * 2), int(c[0] * 2)]]; _sv = [np.c_[np.interp(np.arange(0, s_[-1] + .5), s_, p_[:, 0]), np.interp(np.arange(0, s_[-1] + .5), s_, p_[:, 1])] for q_ in T['lanes'] if q_['kind'] in ('service', 'trail') for p_ in (np.array(q_['p']),) for s_ in (np.r_[0, np.cumsum(np.hypot(*np.diff(p_, axis=0).T))],)]; sv_ = cKDTree(np.concatenate(_sv)); zt_ = cKDTree(np.array([z_[:2] for z_ in zeb])); n0_ = len(cars); cars = [c for c in cars if sv_.query(c[:2])[0] > 4.3 and zt_.query(c[:2])[0] > 5.5]; say('cars that blocked an alley, a drive, a trail or a crossing', n0_ - len(cars)); ck_ = cKDTree(np.array([c[:2] for c in cars])); cars = [c for i_, c in enumerate(cars) if not any(j_ < i_ for j_ in ck_.query_ball_point(c[:2], 2.3))]; 
eb = nd.distance_transform_edt(brick) / 2; gz_, gx2 = np.gradient(nd.gaussian_filter(eb, 3)); mall = []
for lo_e, hi_e, gap, kind_ in ((3.0, 3.6, 26., 2), (4.4, 5.0, 6.4, 0), (4.4, 5.0, 11., 1), (2.0, 2.5, 13., 1)):  # lamps, then benches in two rows, then flower tubs
    ii_, jj_ = np.nonzero((eb >= lo_e) & (eb < hi_e) & (np.hypot(gx2, gz_) > .32)); o_ = np.argsort(jj_ * .96 + ii_ * .28)
    for k_ in o_:
        x_, z_ = jj_[k_] / 2, ii_[k_] / 2
        if math.hypot(x_ - 4080, z_ - 3450) > 420 or any((x_ - m_[0]) ** 2 + (z_ - m_[1]) ** 2 < (gap if m_[4] == kind_ else 2.6) ** 2 for m_ in mall): continue
        mall.append((x_, z_, math.atan2(gz_[ii_[k_], jj_[k_]], gx2[ii_[k_], jj_[k_]]) + math.pi / 2, r.random(), kind_))

if HAS:  # and its street furniture; each piece turned to face the nearest way
    AS = [q for q in json.load(open(CT + 'assets.json'))['features'] if q.get('geometry')]; ax_, az_ = loc([q['geometry']['x'] for q in AS], [q['geometry']['y'] for q in AS]); wy = nd.gaussian_filter(np.minimum(nd.distance_transform_edt(np.maximum(np.maximum(road, path), np.maximum(walk, brick))[::2, ::2] == 0), 12).astype('f4') - np.minimum(nd.distance_transform_edt(np.maximum(np.maximum(road, path), np.maximum(walk, brick))[::2, ::2]), 12), 1.5); wz, wx = np.gradient(wy); real = []
    for q, x_, z_ in zip(AS, ax_, az_):
        k_ = {0: 0, 1: 3, 2: 4, 5: 2, 7: 5, 10: 6}.get(q['attributes']['Asset_Type'], -1)
        if k_ < 0 or not (3 < x_ < W - 3 and 3 < z_ < D - 3) or mask[int(z_ * 2), int(x_ * 2)]: continue
        real.append((x_, z_, math.atan2(wz[int(z_), int(x_)], wx[int(z_), int(x_)]) + math.pi / 2, r.random(), k_))
    rb = cKDTree(np.array([m_[:2] for m_ in real if m_[4] == 0])); mall = [m_ for m_ in mall if m_[4] != 0 or rb.query(m_[:2])[0] > 14] + real; say('city furniture', len(real))
say('chimneys', globals().get('chim_', 0)); say('mall', len(mall)); kb = []
if HAS2 and os.path.exists(HV + 'curbs.json'):
    import curbs
    ramps_ = np.array([loc2([[q_['geometry']['x'], q_['geometry']['y']]])[0] for q_ in feat('ramps')]); kb = curbs.kerbs(curbs.lines(HV, loc2, W, D), road0, ramps_); say('kerbs', len(kb), 'lines', sum(map(len, kb)), 'points')
kp_ = np.concatenate(kb) if kb else np.zeros((0, 5)); kq_ = np.zeros((len(kp_), 4), 'i1'); kq_[:, :2] = np.round(kp_[:, 2:4] * 127); kq_[:, 2] = np.round(kp_[:, 4] * 100); kq_[np.r_[0, np.cumsum([len(k_) for k_ in kb])[:-1]].astype(int) if kb else [], 3] = 1
pack('props.bin', np.float32(zeb), np.float32(cars), np.float32(lamps), np.float32(mall).reshape(-1, 5), np.float32(kp_[:, :2]), kq_); say('crossings', len(zeb), 'cars', len(cars), 'lamps', len(lamps))
far = None
try: import rasterio; far = rasterio.open(f'{P}/raw/far.tif').read(1).astype('f4')
except Exception as e: say('no far', e)
far = cv2.resize(far, (1025, 1025), interpolation=cv2.INTER_AREA); fl = float(far.min()); fs = 65535 / (float(far.max()) - fl + 1); f16 = np.uint16((far - fl) * fs); q = f16.astype('i4'); q[:, 1:] -= f16[:, :-1]; q = np.uint16(q & 65535); pack('far.bin', np.uint8(q & 255), np.uint8(q >> 8))
# ---- shops: each behind its own stretch of wall
import shops as sh_
signs = []; hard_ = nd.distance_transform_edt(np.maximum(np.maximum(road, walk), brick)[::2, ::2] == 0); bl1 = cv2.resize(np.maximum(mask, cityfoot), (W, D), interpolation=cv2.INTER_AREA) > 0
def front_(c, n):
    for t_ in (1.6, 2.6, 4.):
        q_ = c + n * t_
        if not (2 < q_[0] < W - 2 and 2 < q_[1] < D - 2) or bl1[int(q_[1]), int(q_[0])]: return None
    d_ = min(float(hard_[int(q_[1]), int(q_[0])]) for q_ in (c + n * 3, c + n * 6) if 0 < q_[0] < W and 0 < q_[1] < D); rd_ = min(float(DR[min(int(q_[1] * 2), big[0] - 1), min(int(q_[0] * 2), big[1] - 1)]) / 2 for q_ in (c + n * 5, c + n * 10)); br_ = brick[min(int((c + n * 5)[1] * 2), big[0] - 1), min(int((c + n * 5)[0] * 2), big[1] - 1)]
    return None if d_ > 7 else d_ + (0 if br_ else min(rd_, 20) * .5)
SL = sh_.slots(WL, front_); LS = sh_.shops(P, loc2, T['places']) if HAS2 else []; got_ = sh_.place(LS, SL) if LS and SL else []
for q, s_ in got_[:360]:
    x_, z_ = s_[0], s_[1]; g_ = float(hz(np.array([x_ + s_[2] * .3]), np.array([z_ + s_[3] * .3]))[0]); signs.append([q[0], round(float(x_), 2), round(g_, 2), round(float(z_), 2), round(float(s_[2]), 3), round(float(s_[3]), 3), round(float(s_[4]), 2), q[1], int(r.integers(0, 256)), int(s_[6])])
used_ = {id(s_) for q, s_ in got_}; more_ = [s_ for s_ in SL if id(s_) not in used_ and not s_[6] and math.hypot(s_[0] - 4090, s_[1] - 3450) < 345 and s_[7] < 14]; more_.sort(key=lambda s_: s_[7]); more_ = more_[:380]
for s_ in more_: g_ = float(hz(np.array([s_[0] + s_[2] * .3]), np.array([s_[1] + s_[3] * .3]))[0]); signs.append(['', round(float(s_[0]), 2), round(g_, 2), round(float(s_[1]), 2), round(float(s_[2]), 3), round(float(s_[3]), 3), round(float(s_[4]), 2), int(r.choice([0, 0, 1, 2, 5, 6, 7, 9, 10, 10])), int(r.integers(0, 256)), 0])
say('shops', len(LS), 'stretches of wall', len(SL), 'placed', len(got_), 'on photographed walls', sum(q[9] for q in signs))
say('signs', len(signs)); fen = []
if HAS:
    for q in json.load(open(CT + 'lines.json'))['features']:
        if q['attributes']['Asset_Type'] is None or 'Fence' not in str(q['attributes']['MERGE_SRC']): continue
        for l_ in q['geometry']['paths']: a_, b_ = loc([v[0] for v in l_], [v[1] for v in l_]); fen.append(np.c_[a_, b_].round(2).ravel().tolist())
ex = {}
if HAS2:
    SG = np.array([(*a_, *b_) for q in ap for a_, b_ in zip(q['p'][:-1], q['p'][1:])]); d_ = SG[:, 2:] - SG[:, :2]; l_ = np.maximum(np.hypot(*d_.T), .1); d_ = d_ / l_[:, None]
    def way(q_, corner=False):
        t_ = np.clip(((q_ - SG[:, :2]) * d_).sum(1), 0, l_); o_ = SG[:, :2] + d_ * t_[:, None]; e_ = np.hypot(*(q_ - o_).T); k_ = int(np.argmin(e_)); v_ = d_[k_].copy()
        if corner:  # the driver comes from the side away from the crossing, with the sign on the right
            c_ = cross[cj.query(q_)[1]]; near_ = np.argsort(e_)[:8]; k_ = min(near_, key=lambda i_: e_[i_] + 6 * abs(((c_ - q_) @ np.array([-d_[i_][1], d_[i_][0]])) < 0) * 0); v_ = d_[k_].copy(); v_ = v_ if (c_ - q_) @ v_ > 0 else -v_
        return v_, o_[k_], float(e_[k_])
    r1 = lambda v_: round(float(v_), 2)
    ex['stops'] = [[r1(q_[0]), r1(q_[1]), r1(math.atan2(-v_[1], -v_[0]))] for q_, a_ in more['stops'] for v_ in (way(q_, True)[0],)]
    ex['speeds'] = [[r1(q_[0]), r1(q_[1]), r1(math.atan2(*( (lambda v_, o_: (-v_[1], -v_[0]) if v_[0] * (q_ - o_)[1] - v_[1] * (q_ - o_)[0] > 0 else (v_[1], v_[0]))(*way(q_)[:2])))), int(''.join(c_ for c_ in str(a_.get('text') or '25') if c_.isdigit())[:2] or 25)] for q_, a_ in more['speeds']]
    ex['holes'] = [[r1(q_[0]), r1(q_[1])] for q_, a_ in more['manholes']]; ex['inlets'] = [[r1(q_[0]), r1(q_[1]), r1(math.atan2(*way(q_)[0][::-1]))] for q_, a_ in more['inlets']]
    ex['bikes'] = [[r1(q_[0]), r1(q_[1]), r1(math.atan2(*(q_ - way(q_)[1])[::-1])), int(a_.get('DOCK_PTS') or 8)] for q_, a_ in more['bikes'] if a_.get('STATIONTYPE') in ('Existing', None)]
    say('signs and covers', {k_: len(v_) for k_, v_ in ex.items()})
if os.path.exists(f'{P}/raw/osm.json'):
    from pyproj import Transformer as TR_
    t6_ = TR_.from_crs(4326, C['crs'], always_xy=True); ex['lifts'] = []
    for e_ in json.load(open(f'{P}/raw/osm.json'))['elements']:
        k_ = (e_.get('tags') or {}).get('aerialway')
        if k_ in ('gondola', 'chair_lift') and len(e_.get('geometry') or []) > 4:
            q_ = t6_.transform([v['lon'] for v in e_['geometry']], [v['lat'] for v in e_['geometry']]); a_ = np.c_[(np.asarray(q_[0]) - C['x0']) * C['unit'], D - (np.asarray(q_[1]) - C['y0']) * C['unit']].round(1)
            if ((a_[:, 0] > -1500) & (a_[:, 0] < W + 1500) & (a_[:, 1] < D + 5000)).any(): ex['lifts'].append(dict(kind='gondola' if k_ == 'gondola' else 'chair', name=e_['tags'].get('name', ''), p=a_.tolist()))
    say('lifts', [(l_['name'], len(l_['p'])) for l_ in ex['lifts']])
_rd = nd.distance_transform_edt(1 - np.asarray(road > 0, 'u1')) / 2; pch = []
for v_ in PO.values():  # one porch a house: on the wall that looks at the nearest street
    def sc_(q_): X_, Z_ = q_[1] + q_[3] * 6, q_[2] + q_[4] * 6; i_ = (int(np.clip(Z_ * 2, 0, big[0] - 1)), int(np.clip(X_ * 2, 0, big[1] - 1))); j_ = (int(np.clip(q_[2] * 2, 0, big[0] - 1)), int(np.clip(q_[1] * 2, 0, big[1] - 1))); return (_rd[j_] - _rd[i_]) * 1.4 - _rd[j_] * .25 + min(q_[0], 9) * .35
    q_ = max(v_, key=sc_); pch.append([round(float(a_), 2) for a_ in (q_[1], q_[2], q_[3], q_[4], q_[5], q_[6], q_[7], 0)])
ex['roof'] = globals().get('ROOF', []); say('roof units', len(ex['roof'])); ex['balc'] = globals().get('BLC', []); say('balcony walls', len(ex['balc'])); ex['trim'] = dict(porch=pch, gable=GA); say('porches', len(pch), 'gables', len(GA))
if C.get('buses'): ex['buses'] = C['buses']
json.dump(dict(extra=ex, air=os.path.exists(OUT + 'mid.webp'), fronts=len(pages) if CITY else 0, fences=fen, signs=signs, marks=marks_, name=C['name'], wide=W, deep=D, low=lo, scale=1 / sc, farlow=fl, farscale=1 / fs, farsize=32768, tiles=meta, trees=len(X), vertices=len(Vb), indices=len(Ib), places=T['places'], bridges=[dict(w=b['w'], p=b['p']) for b in T['bridges']], streets=[[q['name'], np.array(q['p']).round(0).astype(int).ravel().tolist()] for q in T['lanes'] if q['name']]), open(OUT + 'world.json', 'w'), separators=(',', ':')); say('done', {f: round(os.path.getsize(OUT + f) / 1e6, 2) for f in os.listdir(OUT)})
