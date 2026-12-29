"""Roofs in the right steps where a building keeps its old walls: python recut.py PLACE [say]. After newhouses.py, before years.py.
newhouses.py can only lift or lower a whole piece of roof. Where the City's height map shows a lower part, a court or a raised part inside one flat roof,
that part is cut out here and put at its measured height, with walls between the steps. Fronts drawn from photographs and walls drawn by hand keep their full height;
behind them stays a parapet. PLACE/newhouses.txt: `whole x z reach` leaves a roof as it is | `open x z reach` nothing stands on these places, photographed walls go too | `cut height x z x z ...` a corner by corner outline at this height over the ground."""
import sys, json, math, struct, zlib, shutil, collections, re, numpy as np, cv2, shapely, town_io
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union
from scipy import ndimage as nd
P = sys.argv[1]; G = .5; W, V, ii, pos, TI, old_ = town_io.load(P); low = W['low']; ii = np.array(ii)
for q in W['tiles']: ii[q[3]:q[3] + q[4]] += q[2]
tri = ii.reshape(-1, 3); T = pos[tri]; X = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ar = np.linalg.norm(X, axis=1) / 2; up = np.abs(X[:, 1]) / (2 * ar + 1e-9); mat = V['q'][:, 0] & 63
Z = np.load(f'{P}/raster.npz'); H = Z['H'].astype('f4'); Gd = cv2.resize(Z['G'].astype('f4'), (H.shape[1], H.shape[0]), interpolation=cv2.INTER_LINEAR); water = np.unpackbits(Z['water'])[:H.size].reshape(H.shape) > 0; A = H + Gd
R = [l.split('%')[0].split() for l in open(f'{P}/newhouses.txt')]; R = [r for r in R if r]
def ruled(kind, x, z): return any(r[0] == kind and math.hypot(float(r[1]) - x, float(r[2]) - z) < float(r[3]) for r in R)
src = open('newhouses.py').read()  # the builder's own tools for outlines and roof planes
for a, b in (('def draw(', '\nrf = '), ('def rough(', '\nA = H'), ('def facets(', '\ndef turn('), ('def arcs(', '\nhzG = ')): i = src.index(a); exec(src[i:src.index(b, i)])
ours = np.zeros(H.shape, 'f4'); rf = np.nonzero((up > .25) & (ar > .02))[0]; draw(T[rf], rf, ours); ro, _, _ = rough(H)
seen = (nd.uniform_filter((H != 0).astype('f4'), 81) > .55) & (nd.uniform_filter((H != 0).astype('f4'), 41) > .3); hard = nd.binary_opening((ro < .22) & (H > 2.2), np.ones((3, 3))) & ~nd.binary_dilation(water, np.ones((9, 9))); bare = seen & (H < .9) & (ro < .25)
stand = ours - Gd > 1.6; off = stand & seen & (hard & (np.abs(A - ours) > .95) | bare & (ours - Gd > 1.9)); off = nd.binary_opening(off, np.ones((5, 5))); Lb, nb = nd.label(off); ob = nd.find_objects(Lb)
# ---- walls that must stay: fronts, photographs, blocks and marks drawn by hand
keep = [(np.array(f[:2]), np.array(f[2:4]), f[4], f[6]) for f in W['extra'].get('facades', [])] + [(np.array(q[1:3]), np.array(q[3:5]), q[5], q[7]) for q in W['extra']['blocks'] + W['marks'] if len(q) > 7]
L0_ = set(open(f'{P}/facades.txt', encoding='utf8').read().split('\n')); F0 = {k: v for k, v in json.load(open(f'{P}/pins.json')).items() if k in L0_}; keep += [(np.array(f[0]), np.array(f[1]), f[4], f[6]) for f in F0.values()]
import os
b_ = open(f'{P}/fronts0.bin' if os.path.exists(f'{P}/fronts0.bin') else f'{P}/web/fronts.bin', 'rb').read(); c0 = struct.unpack_from('<I', b_, 8)[0]; Q = np.frombuffer(zlib.decompress(b_[12:12 + c0]), '<f4').reshape(-1, 3, 8)
for t in Q:
    n = t[0, [3, 5]].astype(float); l = math.hypot(*n)
    if l < .7: continue
    n /= l; tt = np.array([n[1], -n[0]]); u = t[:, [0, 2]] @ tt; m = t[:, [0, 2]].mean(0); m = m + tt * ((u.min() + u.max()) / 2 - m @ tt); keep.append((m.astype(float), n, float(np.ptp(u)), float(t[:, 1].max()) + low))
KL = [LineString([c + np.array([n[1], -n[0]]) * w / 2, c - np.array([n[1], -n[0]]) * w / 2]) for c, n, w, _ in keep]; KT = shapely.STRtree(KL)
def strip(i, d0, d1): c, n, w, _ = keep[i]; t = np.array([n[1], -n[0]]) * (w / 2 + .05); return Polygon([c + t - n * d0, c - t - n * d0, c - t - n * d1, c + t - n * d1])
bx = shapely.box(T[:, :, 0].min(1), T[:, :, 2].min(1), T[:, :, 0].max(1), T[:, :, 2].max(1)); BT = shapely.STRtree(bx)
flat = lambda i: Polygon(T[i][:, [0, 2]])
def outline(mask, i0, j0, th):  # a mask in cells to straight walls in the direction of the building
    h, w = mask.shape; S = int(math.hypot(h, w) * 2) + 12; c, s = math.cos(th), math.sin(th); gx, gy = np.meshgrid((np.arange(S) + .5 - S / 2) / 2, (np.arange(S) + .5 - S / 2) / 2); x, y = np.floor(gx * c - gy * s + w / 2).astype(int), np.floor(gx * s + gy * c + h / 2).astype(int); ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    M = np.uint8(ok & mask[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]); M = cv2.morphologyEx(cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((7, 7), 'u1')), cv2.MORPH_OPEN, np.ones((9, 9), 'u1')); o = []
    for ch, l, r in arcs(M.astype(int)):
        q = square(simple(ch, 1.9))
        if len(q) >= 4 and q[0] == q[-1]: o.append(Polygon(q))
    if not o: return None
    o.sort(key=lambda p: -p.area); g = Polygon()
    for p in o: p = p.buffer(0); g = g.symmetric_difference(p)
    f = lambda a: np.c_[((a[:, 0] - S / 2) / 2 * c - (a[:, 1] - S / 2) / 2 * s + w / 2 + i0) * G, ((a[:, 0] - S / 2) / 2 * s + (a[:, 1] - S / 2) / 2 * c + h / 2 + j0) * G]
    return shapely.transform(g, f)
polys = lambda g: [q for q in shapely.get_parts(g) if q.geom_type == 'Polygon' and q.area > .02]
drop = np.zeros(len(tri), bool); newv, newt = [], []; done = []; note = collections.Counter(); nv = len(V)
def add(v, t):  # v: vertices as town points with a place; t: triangles in them
    newv.append(v); newt.append(t + nv + sum(len(q[0]) for q in newv[:-1]))
def like(i, p3):  # corners inside triangle i, everything on them read from its three corners
    t = T[i]; e1, e2 = t[1] - t[0], t[2] - t[0]; d = p3 - t[0]; a, b, c = e1 @ e1, e1 @ e2, e2 @ e2; x, y = d @ e1, d @ e2; k = a * c - b * b + 1e-12; s, r = (c * x - b * y) / k, (a * y - b * x) / k; q = V[tri[i]]; o = np.repeat(q[:1], len(p3)); w = np.c_[1 - s - r, s, r]
    o['uv'] = np.clip(np.round(w @ q['uv'].astype(float)), 0, 65535); o['q'] = q['q'][w.argmax(1)]; o['n'] = q['n'][w.argmax(1)]; return o
def cutroof(i, g):  # what is left of a roof triangle outside g
    f = flat(i); r = f.difference(g)
    if r.area > f.area - .01: return
    drop[i] = True; n = X[i] / (2 * ar[i])
    for q in polys(r):
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(q)):
            a = np.array(t.exterior.coords)[:3]
            if t.area < .004: continue
            y = T[i][0][1] - ((a[:, 0] - T[i][0][0]) * n[0] + (a[:, 1] - T[i][0][2]) * n[2]) / n[1]; p = np.c_[a[:, 0], y, a[:, 1]]; add((like(i, p), p, TI[tri[i][0]]), np.array([[0, 1, 2]]))
def cutwall(i, g, y1):  # take away what stands over g above y1
    t = T[i]; n = X[i][[0, 2]]; l = math.hypot(*n)
    if l < 1e-6 or t[:, 1].max() < y1 + .05: return
    d = np.array([-n[1], n[0]]) / l; o = t[0][[0, 2]]; u = (t[:, [0, 2]] - o) @ d; a, b = o + d * u.min(), o + d * u.max(); hit = LineString([a, b]).intersection(g)
    seg = [s for s in shapely.get_parts(hit) if s.length > .12]
    if not seg: return
    tr = Polygon(np.c_[u, t[:, 1]]); r = tr.difference(unary_union([box(*(lambda k: (min(k), y1, max(k), 1e5))([(np.array(c) - o) @ d for c in s.coords])) for s in seg]))
    if r.area > tr.area - .01: return
    drop[i] = True
    for q in polys(r):
        for s in shapely.get_parts(shapely.constrained_delaunay_triangles(q)):
            c = np.array(s.exterior.coords)[:3]
            if s.area < .004: continue
            p = np.c_[o[0] + d[0] * c[:, 0], c[:, 1], o[1] + d[1] * c[:, 0]]; add((like(i, p), p, TI[tri[i][0]]), np.array([[0, 1, 2]]))
def put(p, n, uv, q, ti): v = np.zeros(len(p), town_io.DT); v['n'][:, :3] = np.round(np.array(n) * 127); v['uv'] = np.clip(np.round(np.array(uv) * 128), 0, 65535); v['q'] = q; add((v, np.array(p), ti), np.array([[0, 1, 2]] if len(p) == 3 else [[0, 1, 2], [0, 2, 3]]))
JOB = []; CUT = [(float(r[1]), Polygon(np.array(r[2:], float).reshape(-1, 2))) for r in R if r[0] == 'cut']; GO = []
for k in range(nb + len(CUT)):
    by = CUT[k - nb] if k >= nb else None
    if by: x0, z0, x1, z1 = by[1].bounds; s = np.s_[int(z0 / G):int(z1 / G) + 1, int(x0 / G):int(x1 / G) + 1]; m = np.ones(ours[s].shape, bool)
    else: s = ob[k]; m = Lb[s] == k + 1
    area = by[1].area if by else m.sum() * G * G
    if area < 18 or m.shape[0] < 6 or m.shape[1] < 6: continue
    cz, cx = [float(v) * G + s[i].start * G for i, v in enumerate(nd.center_of_mass(m))]
    if by: cx, cz = by[1].centroid.coords[0]
    elif any(c[1].buffer(2).contains(Point(cx, cz)) for c in CUT): continue
    if ruled('whole', cx, cz) or ruled('not', cx, cz) or ruled('skip', cx, cz): note['left alone by hand'] += 1; continue
    s = tuple(slice(max(0, q.start - 6), q.stop + 6) for q in s); m = np.zeros(ours[s].shape, bool) if by else Lb[s] == k + 1; x0, z0, x1, z1 = s[1].start * G, s[0].start * G, s[1].stop * G, s[0].stop * G
    near = BT.query(box(x0, z0, x1, z1)); rs = [i for i in near if up[i] > .25 and ar[i] > .02 and T[i][:, 1].max() > Gd[int(cz / G), int(cx / G)] + 1.4]
    if not rs: continue
    foot = unary_union([flat(i).buffer(.02) for i in rs]).buffer(.15, join_style='mitre').buffer(-.17, join_style='mitre'); part = [q for q in polys(foot) if q.distance(Point(cx, cz)) < 2 or q.intersects(box(cx - 2, cz - 2, cx + 2, cz + 2))]; foot = shapely.set_precision(unary_union(part) if part else foot, .01).buffer(0)
    e = np.concatenate([np.diff(np.array(r.coords), axis=0) for q in polys(foot) for r in [q.exterior, *q.interiors]]); L_ = np.hypot(*e.T); an = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 90; hi = np.convolve(np.tile(np.bincount((an * 2).astype(int) % 180, L_, 180), 3), np.exp(-(np.arange(-8, 9) / 3.) ** 2), 'same')[180:360]; th = math.radians(hi.argmax() / 2 + .25)
    h = A[s] - low; st = stand[s]; gone_ = m & bare[s]; lv = []
    if gone_.sum() * G * G > 18: lv.append((gone_, None))
    mh = m & hard[s]
    if mh.sum() * G * G > 18:
        lab, pl = facets(h, mh | m & ~gone_, mh)
        for f in range(1, len(pl) + 1):
            q = lab == f
            if q.sum() * G * G < 14: continue
            gr = q | nd.binary_propagation(q, mask=st & (np.abs(h - np.median(h[q])) < .45) & nd.binary_dilation(q, np.ones((3, 3)), 3)); lv.append((gr, pl[f - 1]))
    taken = Polygon(); mine = []
    for q, p in sorted(lv, key=lambda v: -v[0].sum()):
        g = outline(q, s[1].start, s[0].start, th)
        if g is None or g.is_empty: continue
        g = shapely.set_precision(g.buffer(0), .01).buffer(0).intersection(foot)
        rim = foot.difference(foot.buffer(-1.1, join_style='mitre')); g = unary_union([g, shapely.set_precision(g.buffer(1.15, join_style='mitre').buffer(0), .01).intersection(rim)]).buffer(.05, join_style='mitre').buffer(-.05, join_style='mitre').intersection(foot).difference(taken); g = unary_union([r for r in polys(g.buffer(-.35, join_style='mitre').buffer(.35, join_style='mitre')) if r.area > 12] or [Polygon()])
        if g.is_empty: continue
        if p is not None and math.hypot(p[0], p[1]) / G > .08: pa = (p[0] / G, p[1] / G, float(p[2] - (s[1].start * p[0] + s[0].start * p[1]) - .5 * (p[0] + p[1]) + low), 1)
        elif p is not None: pa = (0, 0, float(np.median(A[s][q & hard[s]])), 0)
        else: pa = None
        taken = unary_union([taken, g.buffer(.01)]); mine.append((g, pa))
    if by: mine = [(q, (0, 0, by[0] + float(Gd[int(cz / G), int(cx / G)]), 0) if by[0] > 0 else None) for q in polys(by[1].intersection(foot))]
    mine = [(g, p) for g, p in mine if by or g.area > (30 if p is None or p[3] else 15)]
    if mine: JOB.append((cx, cz, area, rs, near, foot, mine, bool(by), ruled('open', cx, cz)))
print('places where a roof has more steps than ours', len(JOB), dict(note))
hz = lambda x, z: float(Gd[int(np.clip(z / G, 0, H.shape[0] - 1)), int(np.clip(x / G, 0, H.shape[1] - 1))]); LOW = []
for cx, cz, area, rs, near, foot, mine, byhand, away in JOB:
    fr = [i for i in KT.query(foot.buffer(1.2)) if KL[i].distance(foot) < 1.2 and not away]; ok = []
    guard = unary_union([strip(i, -1.6, .42) for i in fr]) if fr else Polygon(); yo = float(np.median([ours[int(p[1] / G), int(p[0] / G)] for p in [(cx, cz)]]))
    for g, pa in mine:
        lev = (lambda x, z, pa=pa: pa[0] * x + pa[1] * z + pa[2]) if pa else None
        if fr:  # behind a front that is drawn a roof sinks no deeper than a parapet hides
            g2 = g.difference(guard)
            if (pa is None or not pa[3]) and not byhand:
                y = pa[2] if pa else -1e9; rest = g2
                for i in fr:
                    top = keep[i][3]; b = strip(i, 0, 2.6).intersection(rest)
                    if top - y < 1.6 or b.area < .5 or top - 1.35 < hz(cx, cz) + 1.6: continue
                    rest = rest.difference(strip(i, 0, 2.6)); ok += [(q, (0, 0, top - 1.35, 0)) for q in polys(b) if q.area > .4]
                g2 = rest
            g = g2
        ok += [(q, pa) for q in polys(g.buffer(-.1, join_style='mitre').buffer(.1, join_style='mitre')) if q.area > (.5 if byhand else 6)]
    if not ok: note['only a front there'] += 1; continue
    wl = [i for i in near if up[i] < .25 and ar[i] > .01 and T[i][:, 1].max() > hz(cx, cz) + 1]; eav = [i for i in near if mat[tri[i][0]] == 13 or (up[i] > .25 and not flat(i).buffer(-.02).intersects(foot.buffer(-.1)))]
    st = collections.Counter((int(V['q'][tri[i][0], 0]), int(V['q'][tri[i][0], 1])) for i in wl if mat[tri[i][0]] < 8); sty = st.most_common(1)[0][0] if st else (4, 7); rq = collections.Counter(tuple(int(v) for v in V['q'][tri[i][0]]) for i in rs if 8 <= mat[tri[i][0]] < 13); rq = next((q for q, _ in rq.most_common() if q[0] & 63 == 12), (12, 5, 0, 0)); ti = TI[tri[rs[0]][0]]
    allg = unary_union([g.buffer(.005) for g, _ in ok]); 
    before = {}
    for g, pa in ok:
        lv = lambda x, z: pa[0] * x + pa[1] * z + pa[2] if pa else hz(x, z)
        c = g.representative_point(); y = lv(c.x, c.y); b_ = g.buffer(.28, join_style='mitre').difference(guard)
        for i in wl:
            if not drop[i] and shapely.intersects(bx[i], b_): cutwall(i, b_, y if pa else (hz(cx, cz) if byhand else hz(c.x, c.y)) - .3)
        for i in eav:
            if not drop[i] and T[i][:, 1].max() > y + .25 and flat(i).distance(g) < .9 and Point(*T[i][:, [0, 2]].mean(0)).distance(guard) > .4 and Point(*T[i][:, [0, 2]].mean(0)).distance(g) < .6: drop[i] = True
        if pa:
            nn = np.array([-pa[0], 1., -pa[1]]); nn /= np.linalg.norm(nn)
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)):
                a = np.array(t.exterior.coords)[:3]; p = np.c_[a[:, 0], [lv(*v) for v in a], a[:, 1]]
                if t.area > .004: put(p, nn, p[:, [0, 2]] % 487 if np.ptp(p[:, [0, 2]] % 487) < 200 else p[:, [0, 2]] % 401, rq, ti)
    for i in rs: 
        if not drop[i]: cutroof(i, allg)
    # walls between the steps: ask on the far side of every edge what stands there now
    for g, pa in ok:
        lv = lambda x, z: pa[0] * x + pa[1] * z + pa[2] if pa else hz(x, z) - .1
        for r in [g.exterior, *g.interiors]:
            co = np.array(r.coords)
            for a, b in zip(co[:-1], co[1:]):
                l = float(np.hypot(*(b - a)))
                if l < .05: continue
                n = np.array([b[1] - a[1], -(b[0] - a[0])]) / l; m0 = (a + b) / 2
                if g.contains(Point(*(m0 + n * .03))): n = -n
                ns = max(1, int(l / .5)); hs = []
                for j in range(ns):
                    q = Point(*(a + (b - a) * (j + .5) / ns + n * .12)); o = next((p_ for g_, p_ in ok if g_ is not g and g_.contains(q)), 0)
                    if o == 0: o_ = [i for i in rs if bx[i].contains(q) and flat(i).contains(q)]; hs.append(max(float(T[i][0][1] - ((q.x - T[i][0][0]) * X[i][0] + (q.y - T[i][0][2]) * X[i][2]) / X[i][1]) for i in o_) if o_ and foot.contains(q) else None)
                    else: hs.append(None if o is None else o[0] * q.x + o[1] * q.y + o[2]); 
                    if o != 0 and o is None: hs[-1] = hz(q.x, q.y) - .1
                j = 0
                while j < ns:
                    e = j
                    while e + 1 < ns and (hs[e + 1] is None) == (hs[j] is None) and (hs[j] is None or abs(hs[e + 1] - hs[j]) < .25): e += 1
                    p, q = a + (b - a) * j / ns, a + (b - a) * (e + 1) / ns; yp, yq = lv(*p), lv(*q); o = hs[j]; w_ = float(np.hypot(*(q - p))); j0, j = j, e + 1
                    if o is None:  # the outside of the building: an old wall ends lower than the new step, or there is none
                        mid = (p + q) / 2; ex = [T[i][:, 1].max() for i in wl if up[i] < .25 and LineString(T[i][:, [0, 2]]).distance(Point(*mid)) < .35 and mat[tri[i][0]] < 8]; o = max(ex) if ex else hz(*mid) - .3
                        if o > min(yp, yq) - .15: continue
                        lo, hi_, nn = (o, o), (yp, yq), n
                    elif o > (yp + yq) / 2 + .12: lo, hi_, nn = (yp, yq), (o, o), -n
                    elif o < (yp + yq) / 2 - .12 and not any(True for g_, p_ in ok if g_ is not g and g_.contains(Point(*((p + q) / 2 + n * .12)))): lo, hi_, nn = (o, o), (yp, yq), n
                    else: continue
                    v0 = min(lo); yh = max(hi_) - v0; put([[p[0], lo[0], p[1]], [q[0], lo[1], q[1]], [q[0], hi_[1], q[1]], [p[0], hi_[0], p[1]]], [nn[0], 0, nn[1]], [[0, lo[0] - v0], [w_, lo[1] - v0], [w_, hi_[1] - v0], [0, hi_[0] - v0]], (sty[0], sty[1], min(255, int(w_ * 4)) if yh > 2.1 else 2, int(np.clip(yh * 8, 1, 254))), ti)
    for g, pa in ok: LOW.append((g, pa)); GO += [g.buffer(1.3)] if away else []
    done.append((round(cx), round(cz), round(area), [round(pa[2] - hz(cx, cz), 1) if pa and not pa[3] else 'slope' if pa else 'open' for _, pa in ok]))
print('roofs cut into their real steps', len(done), dict(note)); [print('  ', *d) for d in done]
# ---- what stood on those roofs stands on the new ones
LT = shapely.STRtree([g for g, _ in LOW]) if LOW else None; E = W['extra']; n0 = len(E['roof']); o = []; mv = 0
for q in E['roof']:
    k = [i for i in LT.query(Point(q[0], q[2])) if LOW[i][0].contains(Point(q[0], q[2]))] if LT else []
    if k:
        pa = LOW[k[0]][1]
        if pa is None or pa[3]: mv += 1; continue
        d = pa[2] - float(ours[int(q[2] / G), int(q[0] / G)]); q = [q[0], round(q[1] + d, 2), *q[2:]]; mv += 1
    o.append(q)
E['roof'] = o; o = []
for q in E['balc']:
    x, z = (q[0] + q[2]) / 2 - q[4] * .6, (q[1] + q[3]) / 2 - q[5] * .6; k = [i for i in LT.query(Point(x, z)) if LOW[i][0].contains(Point(x, z))] if LT else []
    if k and (LOW[k[0]][1] is None or LOW[k[0]][1][3] == 0 and LOW[k[0]][1][2] < q[6] + 1.6 and LOW[k[0]][1][2] < float(ours[int(z / G), int(x / G)]) - .5): continue
    o.append(q)
print('things on those roofs moved', mv, 'balconies taken off', len(E['balc']) - len(o)); E['balc'] = o
if GO:  # photographed walls on places that are open now
    f_ = f'{P}/photo_drop.json'; D = json.load(open(f_)) if os.path.exists(f_) else []; g_ = unary_union(GO); n0 = len(D)
    D += [[c.tolist(), n.tolist(), [float(n[1]), -float(n[0])], None, w, 0, 0] for c, n, w, _ in keep if abs(c[0] - g_.centroid.x) < 200 and g_.contains(Point(*c))]; print('photographed walls taken off open places', len(D) - n0); 'say' in sys.argv or json.dump(D, open(f_, 'w'))
# ---- write
Vn = np.concatenate([V, *[q[0] for q in newv]]); pn = np.concatenate([pos, *[q[1] for q in newv]]); tn = np.concatenate([TI, *[np.full(len(q[0]), q[2]) for q in newv]]); In = np.concatenate([tri[~drop], *newt]); tt = tn[In[:, 0]]; vs, xs, tiles = [], [], []; vo = io = 0
a, b, c = pn[In[:, 0]], pn[In[:, 1]], pn[In[:, 2]]; isn = In[:, 0] >= len(V); fl = isn & ((np.cross(b - a, c - a) * Vn['n'][In[:, 0], :3]).sum(1) < 0); In[fl] = In[fl][:, [0, 2, 1]]
for k, t in enumerate(W['tiles']):
    f = In[tt == k]; us, inv = np.unique(f, return_inverse=True); v = Vn[us].copy(); p = pn[us]; ne = us >= len(V); v['p'][ne, 0] = np.round((p[ne, 0] - t[0]) * 64); v['p'][ne, 1] = np.round((p[ne, 1] - 1000 - low) * 32); v['p'][ne, 2] = np.round((p[ne, 2] - t[1]) * 64); y = p[:, 1]; tiles.append([t[0], t[1], vo, io, int(f.size), float(y.min()), float(y.max())]); vs.append(v); xs.append(inv.reshape(-1)); vo += len(v); io += f.size
Vo, Io = np.concatenate(vs), np.concatenate(xs); raw = Vo.view('u1').reshape(len(Vo), 20); dl = raw.copy(); dl[1:] -= raw[:-1]; i4 = Io.astype('i4'); di = i4.copy(); di[1:] -= i4[:-1]; di = np.uint32((di << 1) ^ (di >> 31)); r1, r2 = np.ascontiguousarray(dl.T).tobytes(), np.ascontiguousarray(di.view('u1').reshape(-1, 4).T).tobytes(); c1, c2 = zlib.compress(r1, 9), zlib.compress(r2, 9); blob = struct.pack('<IIIII', 2, len(r1), len(c1), len(r2), len(c2)) + c1 + c2
W['tiles'] = tiles; W['vertices'] = len(Vo); W['indices'] = len(Io)
if 'say' not in sys.argv:
    for f in ('build_plain.bin', 'build0.bin', 'web/build.bin'): open(f'{P}/{f}', 'wb').write(blob)
    json.dump(W, open(f'{P}/world_base.json', 'w'), separators=(',', ':')); shutil.copy(f'{P}/world_base.json', f'{P}/web/world.json')
new = np.zeros(H.shape, 'f4'); t = pn[In]; x = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); r = np.nonzero(np.abs(x[:, 1]) > .25 * np.linalg.norm(x, axis=1))[0]; draw(t[r], r, new)
for n, q in (('before', ours), ('after', new)): g_ = q - Gd; k = hard & seen & (g_ > 1.5); d = np.abs(A - q)[k]; print(n, 'within .5 m %.3f, 1 m %.3f, 1.5 m %.3f' % tuple((d < v).mean() for v in (.5, 1, 1.5)))
print('triangles', len(tri), '->', len(In)); np.save(f'{P}/recut.npy', new) if 'say' in sys.argv else None
