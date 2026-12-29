"""python facades.py PLACE : house fronts measured from what stands in the street, PLACE/facades.txt -> world.json extra.facades. Run last.
F name | x z facing | lat lon heading pitch [eye height] | material #colour | left right (pixels, or `city`) | top (pixels, `city` or 9.0m)
then one part a line, in pixels of a 1280 x 651 view with 90 degrees up and down (`3.2m` = metres on the wall):
w x0 y0 x1 y1 COLSxROWS #frame [letters] [#sill] | ww N x0 y0 x1 y1 xlast ... | d door | v x0 y0 x1 y1 depth #  | b x0 y0 x1 y1 out # [mat] | n x0 y0 x1 y1 gap width out # | a x0 x1 top bottom out #
s x0 x1 top bottom outTop outBottom # mat skirt [#trim] | g x0 x1 base peak # mat #trim | p x bottom top out r # | e x0 x1 y0 y1 o0 o1 # [mat] | t x0 y0 x1 y1 "words" # [font] | m x0 y0 x1 y1 mat #
letters: A round arch, S flat arch, H hood over the arch, L lintel, C wooden casing, T a narrow row at the top, B blinds"""
import sys, json, os, re, shlex, math, shutil, numpy as np, planes, town_io
from rasterio.warp import transform
P = sys.argv[1]; F = f'{P}/web/world.json'; W = json.load(open(F)); M = json.load(open(f'{P}/place.json')); u = M['unit']; f_ = 1 if M['crs'] in (26913, 32613) else u; K = {k: i for i, k in enumerate('brick clap shingle stone plain glass door cloth text seam roof board log stucco dark green'.split())}
S0 = f'{P}/signs0.json'; B0 = f'{P}/build0.bin'; BB = f'{P}/web/build.bin'
if W['extra'].get('facades') is not None and os.path.exists(S0): W['signs'], W['marks'], W['extra']['roof'], W['extra']['balc'] = json.load(open(S0)); shutil.copy(B0, BB)
else: json.dump([W['signs'], W['marks'], W['extra']['roof'], W['extra']['balc']], open(S0, 'w')); shutil.copy(BB, B0)
T0 = f'{P}/trim0.json'  # the general porches and carved gables of the old houses
if W['extra'].get('facades') is not None and os.path.exists(T0): W['extra']['trim'] = json.load(open(T0))
elif W['extra'].get('trim'): json.dump(W['extra']['trim'], open(T0, 'w'))
if not os.path.exists(f'{P}/fronts0.bin'): shutil.copy(f'{P}/web/fronts.bin', f'{P}/fronts0.bin')
def world(la, lo): x, y = transform('EPSG:4326', f"EPSG:{M['crs']}", [lo], [la]); return np.array([(x[0] - M['x0']) * f_, M['deep'] - (y[0] - M['y0']) * f_])
L = [l.rstrip() for l in open(f'{P}/facades.txt') if l.strip() and l.strip()[0] != '%']; out = []; cur = None; n_ = 0; cache = {}
rd = lambda v: round(float(v), 3); hexc = lambda c: int(c[1:], 16)
def heights():
    b = open(f'{P}/web/land.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    d = (o[0].astype('u4') | (o[1].astype('u4') << 8)).reshape(W['deep'] // 2, W['wide'] // 2).astype('u2'); d[:, 0] = np.cumsum(d[:, 0], dtype='u2'); return np.cumsum(d, axis=1, dtype='u2') * W['scale'] + W['low']
import struct, zlib
HZ = heights(); hz = lambda p: float(HZ[int(p[1] / 2), int(p[0] / 2)])
PINS = json.load(open(f'{P}/pins_first.json' if 'parts' in sys.argv else f'{P}/pins.json')) if os.path.exists(f'{P}/pins.json') and 'pins' not in sys.argv else {}  # where each front stood when it was approved: a new roof behind it never moves it
def half(f): return f.w / 2 + (float(f.opt.split('wide')[1].split()[0]) if 'wide' in f.opt else 0)
class Front:
    def __init__(s, l):
        q = [v.strip() for v in l[2:].split('|')]; s.name = q[0]; s.opt = q[6] if len(q) > 6 else ''; cx, cz, fa = [float(v) for v in q[1].split()]; v = q[2].split(); s.cam = world(float(v[0]), float(v[1])); s.head, s.pitch = math.radians(float(v[2])), math.radians(float(v[3])); eye = float(v[4]) if len(v) > 4 else 2.45
        key = (round(cx / 40), round(cz / 40)); c_ = cache.setdefault(key, planes.planes(P, (cx - 45, cz - 45, cx + 45, cz + 45), .7)); cand = [p for p in c_ if abs((p[2] - fa + 180) % 360 - 180) < 9]
        def dist(p): a = math.radians(p[2]); n = np.array([math.sin(a), -math.cos(a)]); t = np.array([n[1], -n[0]]); d = np.array([cx, cz]) - p[:2]; return abs(d @ n) * 3 + max(0, abs(d @ t) - p[3] / 2)
        b = min(cand, key=dist, default=None); free = b is None or dist(b) > 4 or 'free' in q[4]
        if free: a = math.radians(fa); s.n = np.array([math.sin(a), -math.cos(a)]); s.c = np.array([cx, cz]); s.foot = float(q[4].split('free')[1]) if 'free' in q[4] else min(c_, key=lambda p: math.hypot(p[0] - cx, p[1] - cz))[4]; s.w = 10.; s.top = s.foot + 8
        else: a = math.radians(b[2]); s.n = np.array([math.sin(a), -math.cos(a)]); s.c = np.array(b[:2]); s.w = b[3]; s.foot, s.top = b[4], b[5]
        g_ = hz(s.c + s.n * 2)
        if 'foot' in s.opt: s.foot = float(s.opt.split('foot')[1].split()[0])
        if 'free' not in q[4] and 'foot' not in s.opt and g_ - s.foot > .6: print('   ', s.name, 'stands', round(g_ - s.foot, 2), 'm in the ground: lifted'); s.foot = g_ - .05
        s.t = np.array([-math.cos(a), -math.sin(a)]) * -1; s.t = np.array([s.n[1], -s.n[0]]); s.eye = s.foot + eye; s.o0 = None; m = q[3].split(); s.mat = -1 if m[0] == 'none' else K[m[0]]; s.col = hexc(m[1]) if len(m) > 1 else 0; s.parts = []; ext = q[4].replace('free', '').split()
        if 'fit' in s.opt:  # both ends of the wall are in the picture: that fixes where the camera stood. fit left right base
            z = [float(v) for v in s.opt.split('fit')[1].split()[:3]]; full = ext[0][-1] != 'm'; W_ = s.w if full else float(ext[1][:-1]) - float(ext[0][:-1]); m_ = 0 if full else (float(ext[1][:-1]) + float(ext[0][:-1])) / 2; k_ = math.cos(s.pitch); D = W_ / (z[1] - z[0]) * 325.5 * k_; s.head = math.atan2(-s.n[0], s.n[1]); s.cam = s.c + s.n * (D + .16) + s.t * (m_ - ((z[0] + z[1]) / 2 - 640) / 325.5 * D / k_); s.eye = s.foot; s.eye = s.foot - s.at((z[0] + z[1]) / 2, z[2])[1]; print('   camera', s.cam.round(1), 'from the wall', round(D, 1), 'eye', round(s.eye - s.foot, 2))
        lo, hi = -s.w / 2, s.w / 2
        if ext and len(ext) >= 2: z = [(-1, 1)[i] * s.w / 2 if e == 'city' else s.at(e, 480)[0] if not e.endswith('m') else float(e[:-1]) for i, e in enumerate(ext[:2])]; lo, hi = min(z), max(z)
        s.c = s.c + s.t * (lo + hi) / 2; s.w = hi - lo; T = q[5].split() if len(q) > 5 else ['city']; s.line = l
        if T[0] != 'city': s.top = s.foot + (float(T[0][:-1]) if T[0].endswith('m') else s.at(640, T[0])[1] if len(T) == 1 else s.at(T[1], T[0])[1])
        if (z := PINS.get(l)): s.c, s.n, s.t, s.cam = [np.array(v) for v in z[:4]]; s.w, s.foot, s.top, s.eye, s.head = z[4:9]
        print(f'{s.name}: middle {s.c.round(1)}, {s.w:.1f} wide, {s.top - s.foot:.1f} high', 'free' if free else '')
    def at(s, px, py, off=.16):
        """a point of the picture -> metres along the wall from its middle, and up"""
        a, b = (float(px) - 640) / 325.5, (325.5 - float(py)) / 325.5; fw = np.array([math.sin(s.head), 0, -math.cos(s.head)]); rt = np.array([math.cos(s.head), 0, math.sin(s.head)]); up = np.array([0, 1, 0]); f = fw * math.cos(s.pitch) + up * math.sin(s.pitch); uu = up * math.cos(s.pitch) - fw * math.sin(s.pitch); d = f + rt * a + uu * b; n3 = np.array([s.n[0], 0, s.n[1]]); e = np.array([s.cam[0], s.eye, s.cam[1]]); c = np.array([s.c[0], s.foot, s.c[1]]) + n3 * off; k = ((c - e) @ n3) / (d @ n3); h = e + d * k; return float((h - c) @ np.array([s.t[0], 0, s.t[1]])), float(h[1] - s.foot)
    def box(s, a, off=.16):
        X = [s.x(a[0], a[1], off), s.x(a[2], a[3], off)]; Y = [s.y(a[1], a[0], off), s.y(a[3], a[2], off)]; return [rd(min(X)), rd(min(Y)), rd(max(X)), rd(max(Y))]
    def x(s, v, y=400, off=.16): return float(v[:-1]) if v.endswith('m') else s.at(v, 400 if str(y).endswith('m') else y, off)[0] + s.w / 2
    def y(s, v, x=640, off=.16): return (s.top - s.foot + float(v[1:-1]) if v[0] == 'T' else float(v[:-1])) if v.endswith('m') else s.at(640 if str(x).endswith('m') else x, v, off)[1]
for l in L:
    if l.startswith('F '): cur = Front(l); out.append(cur); continue
    q = shlex.split(l, comments=False); k = q[0]; q = q[1:]; s = cur
    if k in ('w', 'ww', 'd', 'dd'):
        n = 1
        if len(k) > 1: n = int(q[0]); q = q[1:]
        gd = next((int(v[2:]) for v in q if v.startswith('g=')), None); q = [v for v in q if not v.startswith('g=')]
        b = s.box(q[:4]); last = b[0]
        if n > 1: last = s.x(q[4], q[1]); q = q[:4] + q[5:]
        c, r = [int(v) for v in q[4].split('x')]; fr = hexc(q[5]); st = q[6] if len(q) > 6 and q[6][0] != '#' else ''; si = hexc(q[-1]) if len(q) > 6 and q[-1][0] == '#' else 0; bits = sum({'A': 1, 'S': 2, 'H': 4, 'L': 8, 'C': 16, 'T': 32, 'B': 64}[v] for v in st if v != '-')
        for i in range(n): dx = (last - b[0]) * i / max(n - 1, 1); s.parts.append([k[0], rd(b[0] + dx), b[1], rd(b[2] + dx), b[3], c, r, fr, bits, si] + ([.13, s.col, gd] if gd is not None else []))
    elif k == 'v': s.parts.append(['v', *s.box(q[:4]), float(q[4]), hexc(q[5])] + ([K[q[6]]] if len(q) > 6 else []))
    elif k == 'b': o = float(q[4]); s.parts.append(['b', *s.box(q[:4]), rd(.16 + o), hexc(q[5])] + ([K[q[6]]] if len(q) > 6 else []))
    elif k == 'f': s.parts.append(['f', *s.box(q[:4]), rd(.16 + float(q[4])), hexc(q[5])] + ([K[q[6]]] if len(q) > 6 else []))
    elif k == 'n': s.parts.append(['n', *s.box(q[:4], .16 + float(q[6])), float(q[4]), float(q[5]), .13, rd(.16 + float(q[6])), hexc(q[7])])
    elif k == 'nn': s.parts.append(['n', *s.box(q[:4], float(q[7])), float(q[4]), float(q[5]), float(q[6]), float(q[7]), hexc(q[8])])
    elif k == 'a': o = float(q[4]); X = sorted([s.x(q[0], q[3], o), s.x(q[1], q[3], o)]); s.parts.append(['a', rd(X[0]), rd(X[1]), rd(s.y(q[2], q[0])), rd(s.y(q[3], q[0], o)), o, hexc(q[5])])
    elif k == 's': oa, oc = float(q[4]), float(q[5]); X = sorted([s.x(q[0], q[3], oc), s.x(q[1], q[3], oc)]); sk = float(q[8]) if len(q) > 8 else 0; s.parts.append(['s', rd(X[0] + sk), rd(X[1] - sk), rd(s.y(q[2], q[0], oa)), oa, rd(s.y(q[3], q[0], oc)), oc, hexc(q[6]), K[q[7]], sk] + ([hexc(q[9])] if len(q) > 9 else []))
    elif k == 'g': X = sorted([s.x(q[0], q[2]), s.x(q[1], q[2])]); s.parts.append(['g', rd(X[0]), rd(X[1]), rd(s.y(q[2], q[0])), rd(s.y(q[3], q[0])), hexc(q[4]), K[q[5]], hexc(q[6])])
    elif k == 'p': o = float(q[3]); s.parts.append(['p', rd(s.x(q[0], q[1], o)), rd(s.y(q[1], q[0], o)), rd(s.y(q[2], q[0], o)), o, float(q[4]), hexc(q[5])])
    elif k == 'e': o = float(q[5]); X = sorted([s.x(q[0], q[2], o), s.x(q[1], q[2], o)]); Y = sorted([s.y(q[2], q[0], o), s.y(q[3], q[0], o)]); s.parts.append(['e', rd(X[0]), rd(X[1]), rd(Y[0]), rd(Y[1]), float(q[4]), o, hexc(q[6])] + ([K[q[7]]] if len(q) > 7 else []))
    elif k == 'q': o = float(q[4]); s.parts.append(['q', rd(s.x(q[0], q[1], o)), rd(s.y(q[1], q[0], o)), rd(s.y(q[2], q[0], o)), float(q[3]), o, float(q[5]), float(q[6]), hexc(q[7])])  # q x bottom top o0 o1 gap wide #
    elif k == 'h': X = sorted([s.x(q[0], q[3]), s.x(q[1], q[3])]); s.parts.append(['h', rd(X[0]), rd(X[1]), float(q[2]), rd(s.y(q[3], q[0])), rd(s.y(q[4], q[0])), int(q[5]), K[q[6]], hexc(q[7]), hexc(q[8]), hexc(q[9])])  # h x0 x1 deep eave ridge 0|1 mat # roof# trim#
    elif k == 't': s.parts.append(['t', *s.box(q[:4]), q[4], hexc(q[5]), q[6] if len(q) > 6 else ''] + ([float(q[7])] if len(q) > 7 else []))
    elif k == 'm': s.parts.append(['m', *s.box(q[:4]), K[q[4]], hexc(q[5])])
    else: print('??', l)
if 'parts' in sys.argv: json.dump({f.line: f.parts for f in out}, open(f'{P}/front_parts.json', 'w')); print('parts of', len(out)); sys.exit()
# a front that was one piece where the City's walls are several: every part stands on the wall that carries it (slopefronts.py)
SPLIT = json.load(open(f'{P}/slope_split.json')) if os.path.exists(f'{P}/slope_split.json') and 'pins' not in sys.argv else {}
if SPLIT:
    import copy; o_ = []
    for f in out:
        if f.line not in SPLIT: o_.append(f); continue
        for j, g in enumerate(SPLIT[f.line]):
            n = copy.copy(f); n.name = f'{f.name} {j + 1}'; n.c, n.n, n.t = [np.array(v) for v in g['at']]; n.w, n.top = g['w'], g['top']; n.parts = g['parts']; n.line = f'{f.line} #{j}'; n.opt = ' '.join(w for w in f.opt.split() if w in ('nopaint', 'overpaint')) + ' cap 0'; o_.append(n)
    print('fronts on several walls', len(SPLIT), '->', len(o_) - len(out) + len(SPLIT)); out = o_
if 'pins' in sys.argv: json.dump({f.line: [f.c.tolist(), f.n.tolist(), f.t.tolist(), np.array(f.cam).tolist(), float(f.w), float(f.foot), float(f.top), float(f.eye), float(f.head), f.mat] for f in out}, open(f'{P}/pins.json', 'w')); print('pinned', len(out)); sys.exit()
# where the photograph shows a lower house than the City's map, the house behind the front comes down to it
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
WW, V, ii, pos, T_, old = town_io.load(P); tri = ii.reshape(-1, 3); tile = np.searchsorted([q[3] for q in WW['tiles']], np.arange(0, len(ii), 3), 'right') - 1; tri = tri + np.array([q[2] for q in WW['tiles']])[tile][:, None]; wall = (V['q'][:, 0] & 63) < 8; low_ = 0
for f in out:
    d = pos[:, [0, 2]] - f.c
    if 'clear' in f.opt:  # whatever the map has standing before this wall goes into the ground
        far = float(f.opt.split('clear')[1].split()[0]); ct = d[tri].mean(1); tm = (np.abs(ct @ f.t) < half(f) + .5) & (ct @ f.n > .3) & (ct @ f.n < far); m = np.zeros(len(V), bool); m[tri[tm].ravel()] = True; V['p'][m, 1] = np.round((f.foot - 6 - 1000 - WW['low']) * 32).astype('i2'); pos[m, 1] = f.foot - 6; low_ += int(m.sum()); print(f.name, 'cleared', int(m.sum()))
    if f.mat >= 0 and any(q[0] == 'v' and q[5] > .3 for q in f.parts):  # a deep entrance: the map's flat wall behind this front would close it
        o = (d @ f.n)[tri]; uu = (d @ f.t)[tri]; tm = (np.abs(o) < .5).all(1) & (np.abs(uu) < f.w / 2 + 1.5).all(1); m = np.zeros(len(V), bool); m[tri[tm].ravel()] = True; V['p'][m, 1] = np.round((f.foot - 6 - 1000 - WW['low']) * 32).astype('i2'); pos[m, 1] = f.foot - 6; low_ += int(m.sum()); print(f.name, 'opened', int(tm.sum()))
# the house behind each front is cut to the height that the photograph shows: whatever stands higher in the box behind it goes, a flat roof closes the hole and a wall the step
raw = {}; near_t = np.zeros(len(tri), bool); ctr = pos[tri]; add = []; gone_t = []
import struct, zlib
F0 = f'{P}/fronts0.bin'; bf = open(F0, 'rb').read(); r0, c0 = struct.unpack_from('<II', bf, 4); Q = np.frombuffer(zlib.decompress(bf[12:12 + c0]), '<f4').reshape(-1, 3, 8).copy(); Q[:, :, 1] += WW['low']
def fore(f): return float(f.opt.split('fore')[1].split()[0]) if 'fore' in f.opt else 1.2
class Before:  # the space in front of a front, for what the map has standing there
    def __init__(s, f, far): s.o, s.c, s.n, s.t, s.w, s.top, s.opt, s.foot = f, f.c + f.n * (far - 1.2), f.n, f.t, half(f) * 2 + .1, f.foot - 1, '', f.foot
class Skin:  # wall pieces of the true house that would stand through a front that covers them
    def __init__(s, f): s.o, s.n, s.t, s.w, s.top, s.lid, s.opt, s.foot = f, f.n, f.t, f.w - .56, f.foot - 1, f.top - .05, 'fore 1.9', f.foot; s.c = f.c
SKIN = set(json.load(open(f'{P}/slope_skin.json'))) if os.path.exists(f'{P}/slope_skin.json') else set()
def low_part(f, dep, q, new):
    """thin leftovers just outside the box lose what stands higher than the front, or they stand up like blades"""
    pu, po = (q[:, [0, 2]] - f.c) @ f.t, (q[:, [0, 2]] - f.c) @ f.n
    if not (q[:, 1].max() > f.top + .1 and np.abs(pu).max() < half(f) + 1.1 and po.min() > -dep - 1.1 and po.max() < fore(f) + .3): new.append(q); return
    up = q[:, 1] - f.top; lowp = []
    for a in range(len(q)):
        b = (a + 1) % len(q)
        if up[a] <= 0: lowp.append(q[a])
        if up[a] * up[b] < 0: lowp.append(q[a] + (q[b] - q[a]) * up[a] / (up[a] - up[b]))
    if len(lowp) > 2: new.append(np.array(lowp))
def cut(poly, f, dep):
    """polygon rows start with x y z; returns (pieces outside the box, piece inside or None)"""
    pl = []; n3, t3 = np.array([f.n[0], 0, f.n[1]]), np.array([f.t[0], 0, f.t[1]]); c3 = np.array([f.c[0], 0, f.c[1]]); hw = half(f) + .25
    for nn, d in ((-n3, -(n3 @ c3) - fore(f)), (n3, n3 @ c3 - dep), (t3, t3 @ c3 - hw), (-t3, -(t3 @ c3) - hw), (np.array([0, 1., 0]), f.top - .02), *([(np.array([0, -1., 0]), -f.lid)] if hasattr(f, 'lid') else [])): pl.append((nn, d))  # inside: nn.p > d
    out_ = []; cur = poly
    for nn, d in pl:
        s_ = cur[:, :3] @ nn - d
        if (s_ >= -1e-6).all(): continue
        if (s_ <= 1e-6).all(): return None, None
        A, B_ = [], []
        for a in range(len(cur)):
            b = (a + 1) % len(cur); p, q = cur[a], cur[b]; sa, sb = s_[a], s_[b]
            (A if sa >= 0 else B_).append(p)
            if sa * sb < 0: m = p + (q - p) * sa / (sa - sb); A.append(m); B_.append(m)
        out_.append(np.array(B_)); cur = np.array(A)
    return out_, cur
RZ = np.load(f'{P}/raster.npz') if os.path.exists(f'{P}/raster.npz') else None; HM, GM = (RZ['H'], RZ['G']) if RZ is not None else (None, None); held = 0
def deep(f, dep):
    """how far back the house is as low as its front: the City's height map knows where it steps up"""
    global held
    if HM is None or dep <= .6 or 'whole' in f.opt: return dep
    w_ = np.linspace(-f.w / 2 + .7, f.w / 2 - .7, max(3, int(f.w)))
    for o in np.arange(.75, dep, .5):
        q = f.c[None] - f.n * o + f.t * w_[:, None]; j, i = (q[:, 1] * 2).astype(int).clip(0, HM.shape[0] - 1), (q[:, 0] * 2).astype(int).clip(0, HM.shape[1] - 1); h = HM[j, i]; k = h > 2; z = h + GM[j // 2, i // 2]
        if k.mean() > .6 and np.percentile(z[k], 35) > f.top + 1.1 and np.percentile(z[k], 75) - np.percentile(z[k], 35) < 1.5: held += 1; return max(.5, o - .4)
    return dep
def boxes():
    for f in out:
        if f.mat < 0: continue
        if f.line in SKIN: yield Skin(f), .02
        w_ = f.opt.split('cap')[1].split() if 'cap' in f.opt else []; yield f, deep(f, float(w_[0]) if w_ and re.match(r'[0-9.]+$', w_[0]) else 8.)
        if 'clear' in f.opt: far = float(f.opt.split('clear')[1].split()[0]); yield Before(f, far), far - 1.5
work = {}; nT = 0; BX = [(f, dep) for f, dep in boxes() if dep > 0 and not isinstance(f, (Before, Skin))]
def beyond(m, f):  # how high things stay at a point that another front's box may also cut
    return min([g.top for g, dep in BX if g is not f and abs((m - g.c) @ g.t) < half(g) + .25 and -dep < (m - g.c) @ g.n < fore(g)], default=1e9)
for f, dep in boxes():
    if dep <= 0: continue
    d = ctr[:, :, [0, 2]] - f.c; u_ = d @ f.t; o_ = d @ f.n; m = (u_.min(1) < half(f) + 1.) & (u_.max(1) > -half(f) - 1.) & (o_.min(1) < fore(f)) & (o_.max(1) > -dep) & (ctr[:, :, 1].max(1) > f.top + .30)
    for k in np.nonzero(m)[0]:
        if k not in work: work[k] = [np.c_[ctr[k]]]
    kinds = {}
    for k in np.nonzero(m)[0]:
        roof = V['n'][tri[k, 0], 1] > 90; new = []
        for poly in work[k]:
            if roof and isinstance(f, Skin): new.append(poly); continue
            if not roof and not isinstance(f, Skin):  # a neighbour's own side wall looks into this box: it stays
                nn = V['n'][tri[k, 0], :3] / 127.; pu, po = (poly[:, [0, 2]] - f.c) @ f.t, (poly[:, [0, 2]] - f.c) @ f.n; nu = nn[0] * f.t[0] + nn[2] * f.t[1]
                if (pu.min() > half(f) - .35 and nu < -.8) or (pu.max() < -half(f) + .35 and nu > .8): new.append(poly); continue
            o2, ins = cut(poly, f, dep)
            if o2 is None or ins is None or len(ins) < 3:
                if isinstance(f, Skin): new.append(poly)
                elif roof or abs(nu) > .8 or abs(nn[0] * f.n[0] + nn[2] * f.n[1]) > .8: low_part(f, dep, poly, new)
                else: new.append(poly)
                continue
            for q in o2:
                if len(q) > 2: (new.append(q) if isinstance(f, Skin) else low_part(f, dep, q, new))
            if roof:
                g = ins.copy(); g[:, 1] = f.top - .04; add.append((f, 'r', g))
                for a in range(len(ins)):  # the step up to what stays higher
                    p, q = ins[a], ins[(a + 1) % len(ins)]; e = (np.array([p[[0, 2]], q[[0, 2]]]) - f.c); 
                    if (np.abs(e @ f.n + dep) < .02).all() or (np.abs(np.abs(e @ f.t) - half(f) - .25) < .02).all(): 
                        md = (p + q)[[0, 2]] / 2; md = md + (md - f.c - f.n * (((md - f.c) @ f.n) if (np.abs(np.abs(e @ f.t) - half(f) - .25) < .02).all() else 0) - f.t * (0 if (np.abs(np.abs(e @ f.t) - half(f) - .25) < .02).all() else (md - f.c) @ f.t)) * .02 + 0; hi_ = beyond(md, f)
                        if hi_ < f.top + .1: continue
                        p_, q_ = p.copy(), q.copy(); p_[1], q_[1] = min(p[1], hi_), min(q[1], hi_); add.append((f, 'w', np.array([[p[0], f.top - .05, p[2]], [q[0], f.top - .05, q[2]], q_, p_])))
        work[k] = new
# the other walls of a house with a built front wear its colour
PN = W['extra'].setdefault('paint0', len(W['extra']['paint'])); PT = W['extra']['paint'] = W['extra']['paint'][:PN]; KD_ = {0: 0, 1: 3, 2: 3, 3: 1, 11: 4, 12: 5, 13: 6, 4: 6, 9: 6}; hex_ = lambda c: '#%06x' % c; dun = {}; own_n = 0; miss_ = 0; up_ = (V['q'][:, 0] & 63) < 8
lum = lambda c: sum(((c >> k & 255) / 255) ** 2.2 for k in (16, 8, 0)) / 3
for f in sorted(out, key=lambda f: -f.w):
    if f.mat not in KD_ or 'nopaint' in f.opt: continue
    d = np.hypot(pos[:, 0] - f.c[0], pos[:, 2] - f.c[1]); j_ = np.nonzero(up_ & (np.abs((pos[:, [0, 2]] - f.c) @ f.n) < .7) & (np.abs((pos[:, [0, 2]] - f.c) @ f.t) < f.w / 2 + .5) & (V['n'][:, [0, 2]] @ f.n > 100))[0]
    if not len(j_) or (V['q'][j_[0], 0] >= 64 and (V['q'][j_[0], 1] >= PN or 'overpaint' not in f.opt)): continue
    s_, k_ = V['q'][j_[0], 1], V['q'][j_[0], 0]; m_ = up_ & (V['q'][:, 1] == s_) & (V['q'][:, 0] == k_) & (d < 45); tr = next((p[8] for p in f.parts if p[0] == 'w' and len(p) > 8 and isinstance(p[8], int) and lum(p[8]) > .3), 0xd8d5cb); st_ = KD_[f.mat]; e_ = [hex_(f.col), .2, hex_(tr), 2. if st_ < 3 else 0.]
    rgb_ = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float); own_ = [(np.abs(rgb_(q[0]) - rgb_(e_[0])).sum() + np.abs(rgb_(q[2]) - rgb_(e_[2])).sum() * .2, i) for i, q in enumerate(PT) if i >= PN]; bd = min(own_, default=(1e9, 0))
    if bd[0] < 13 or len(PT) > 255 and bd[0] < 50: at_ = bd[1]  # the table holds 256 coats: nearly the same colour shares one
    elif len(PT) > 255: miss_ += 1; continue
    else: at_ = len(PT); PT.append(e_)
    V['q'][m_, 0] = 64 | st_; V['q'][m_, 1] = at_; own_n += 1
if os.path.exists(f'{P}/register_outlines.json'):  # every wall inside the outline of a house of the City's register, not only those beside its front; small boxes are chimneys and stay
    import shapely
    for name_, L_ in json.load(open(f'{P}/register_outlines.json')).items():
        f = next((f for f in out if f.name == name_ + ' 1'), None); at_ = None if f is None else next((i for i, q in enumerate(PT) if i >= PN and np.abs(np.array([int(q[0][k:k + 2], 16) - (f.col >> (16 - (k - 1) * 4) & 255) for k in (1, 3, 5)])).sum() < 14), None)
        if at_ is None or f.mat not in KD_: continue
        g_ = shapely.union_all([shapely.Polygon(np.array(r).reshape(-1, 2)) for r in L_]).buffer(.7); b_ = g_.bounds; j_ = np.nonzero(up_ & (pos[:, 0] > b_[0]) & (pos[:, 0] < b_[2]) & (pos[:, 2] > b_[1]) & (pos[:, 2] < b_[3]) & ((V['q'][:, 0] < 64) | (V['q'][:, 1] < PN)))[0]; j_ = j_[shapely.contains_xy(g_, pos[j_, 0], pos[j_, 2])]
        for k_, s_ in {(int(a), int(b)) for a, b in V['q'][j_][:, :2]}:
            m_ = j_[(V['q'][j_, 0] == k_) & (V['q'][j_, 1] == s_)]
            if len(m_) > 16: V['q'][m_, 0] = 64 | KD_[f.mat]; V['q'][m_, 1] = at_; own_n += 1
print('houses that wear the colour of their front', own_n, 'coats', len(PT), 'no room for', miss_)
changed = [k for k, v in work.items() if not (len(v) == 1 and len(v[0]) == 3 and np.allclose(v[0], ctr[k]))]
idx = ii.reshape(-1, 3).copy()
for k in changed:
    idx[k] = idx[k, 0]; roof = V['n'][tri[k, 0], 1] > 90; f = min(out, key=lambda f: np.hypot(*(ctr[k].mean(0)[[0, 2]] - f.c)))
    for poly in work[k]: add.append((f, 'r' if roof else 'w', poly))
Fq = []; cutq = 0
for q in Q:
    polys = [q]
    for f, dep in boxes():
        if dep <= 0 or isinstance(f, Skin) or np.hypot(*(q[:, [0, 2]].mean(0) - f.c)) > 70: continue
        new = []
        for poly in polys:
            o2, ins = cut(poly, f, dep)
            if o2 is None or ins is None or len(ins) < 3: new.append(poly)
            else: new += [z for z in o2 if len(z) > 2]; cutq += 1
        polys = new
    for poly in polys:
        for a in range(1, len(poly) - 1): Fq.append(poly[[0, a, a + 1]])
Q = np.array(Fq, 'f4'); Q[:, :, 1] -= WW['low']
for f in out: f.raw = {'r': [], 'w': []}
for f, k, poly in add:
    f = getattr(f, 'o', f)
    for a in range(1, len(poly) - 1):
        t_ = poly[[0, a, a + 1], :3]
        if np.linalg.norm(np.cross(t_[1] - t_[0], t_[2] - t_[0])) > .02: f.raw[k] += [round(float(v), 2) for v in (t_ - [0, WW['low'], 0]).ravel()]
print('pieces of houses cut', len(changed), 'photo walls cut', cutq, 'new pieces', sum(len(f.raw['r']) + len(f.raw['w']) for f in out) // 9)
if changed:
    z = np.diff(np.r_[0, idx.ravel()].astype('i8')); z = ((z << 1) ^ (z >> 63)).astype('<u4'); I_new = np.ascontiguousarray(z.view('u1').reshape(-1, 4).T).tobytes()
else: I_new = None
if low_ or changed or own_n: town_io.save(P, V, old, I_new); print('lowered', low_, 'points')
# photographed walls behind a built front are not needed any more
FF = f'{P}/web/fronts.bin'; mid_ = Q[:, :, [0, 2]].mean(1); nn_ = Q[:, 0, [3, 5]]; gone = np.zeros(len(Q), bool)
for f in out:
    if f.mat < 0: continue
    d = mid_ - f.c; gone |= (np.abs(d @ f.n) < 1.3) & (np.abs(d @ f.t) < f.w / 2) & (nn_ @ f.n > .8)
for c_, n_, t_, _, w_, *_ in json.load(open(f'{P}/photo_drop.json')) if os.path.exists(f'{P}/photo_drop.json') else []:  # small photographed walls that the true outline does not have
    d = mid_ - c_; gone |= (np.abs(d @ np.array(n_)) < .5) & (np.abs(d @ np.array(t_)) < w_ / 2 + .1) & (nn_ @ np.array(n_) > .8)
rw = Q[~gone].tobytes(); cz = zlib.compress(rw, 9); open(FF, 'wb').write(struct.pack('<III', 1, len(rw), len(cz)) + cz); print('photo walls taken away:', int(gone.sum()), 'of', len(Q), 'triangles')
# what stood on or before those houses
def zone(x, z, f, a, b): d = np.array([x, z]) - f.c; return abs(d @ f.t) < f.w / 2 + .4 and a < d @ f.n < b
rf = []
for q in W['extra']['roof']:
    y = q[1] + W['low']; keep = True
    for f in out:
        if 'cap' in f.opt and zone(q[0], q[2], f, -float((f.opt.split('cap')[1].split() or ['14'])[0]), 1) and y > f.top - .3: q[1] = round(f.top - .05 - W['low'], 2)
        if 'clear' in f.opt and zone(q[0], q[2], f, .5, float(f.opt.split('clear')[1].split()[0])): keep = False
    if keep: rf.append(q)
print('roof things', len(W['extra']['roof']), '->', len(rf)); W['extra']['roof'] = rf
if W['extra'].get('trim'):  # a house with its own porch or gable does not need the general one
    TR = W['extra']['trim']
    def own(q, kind):
        for f in out:
            if not (any(p[0] in kind for p in f.parts) or 'bare' in f.opt) or q[2] * f.n[0] + q[3] * f.n[1] < .9: continue
            d = np.array([q[0], q[1]]) - f.c
            if abs(d @ f.n) < (3 if 'bare' in f.opt else 1.8) and abs(d @ f.t) < f.w / 2 + (1.4 if 'bare' in f.opt else .6): return True
        return False
    was = len(TR['porch']), len(TR['gable']); TR['porch'] = [q for q in TR['porch'] if not own(q, 'shp')]; TR['gable'] = [q for q in TR['gable'] if not own(q, 'gh')]; print('general porches', was[0], '->', len(TR['porch']), 'gables', was[1], '->', len(TR['gable']))
W['extra']['balc'] = [q for q in W['extra']['balc'] if not any(zone((q[0] + q[2]) / 2, (q[1] + q[3]) / 2, f, -2.5, 9 if 'clear' in f.opt else 2.5) for f in out)]
W['signs'] = [q for q in W['signs'] if not any('clear' in f.opt and zone(q[1], q[3], f, .3, float(f.opt.split('clear')[1].split()[0])) for f in out)]
for box in (W['extra'], W['extra'].get('more') or {}):  # no firewood stacked before a front door
    if isinstance(box, dict) and box.get('wood'): was = len(box['wood']); box['wood'] = [q for q in box['wood'] if not any(zone(q[0], q[1], f, -.3, 4.6) for f in out)]; print('firewood', was, '->', len(box['wood']))
near = lambda x, z, nx, nz, f: (abs((np.array([x, z]) - f.c) @ f.n) < 1.6 and abs((np.array([x, z]) - f.c) @ f.t) < f.w / 2 and nx * f.n[0] + nz * f.n[1] > .85)
a, b = len(W['signs']), len(W['marks']); W['signs'] = [q for q in W['signs'] if not any(near(q[1], q[3], q[4], q[5], f) for f in out)]; W['marks'] = [m for m in W['marks'] if not any(near(m[1], m[2], m[3], m[4], f) and 'keepmark' not in f.name for f in out)]
for f in out:
    f.parts = [q for q in f.parts if not (q[0] in 'wdmv' and f.mat >= 0 and (q[1] > f.w - .3 or q[3] < .3))]
    for q in f.parts:
        if q[0] in 'bne' and f.mat >= 0:
            i, j = (1, 2) if q[0] == 'e' else (1, 3); q[i] = rd(max(q[i], -.95)); q[j] = rd(min(q[j], f.w + .95) if q[j] < 60 else f.w)
W['extra']['facades'] = [[rd(f.c[0]), rd(f.c[1]), rd(f.n[0]), rd(f.n[1]), rd(f.w), rd(f.foot), rd(f.top), f.mat, f.col, f.parts + ([['R', f.raw['r'], f.raw['w']]] if f.raw['r'] or f.raw['w'] else []), i % 61 + 1] for i, f in enumerate(out)]
if os.path.exists(f'{P}/street.txt'):  # small things seen in the open street photographs: road x z x z (where twin lamps stand), lamp x z angle, line kind x z x z (0 boards, 3 pickets, 9 only solid)
    M_ = W['extra']['more']; n0_ = W['extra'].setdefault('line0', len(M_['line'])); M_['line'] = M_['line'][:n0_]; M_['line'] = [[0, *q[1:]] if q[0] in (8, 9) else q for q in M_['line']]; E_ = W['extra']['east'] = {'p': [], 'lamps': []}
    for l in open(f'{P}/street.txt'):
        q = l.split()
        if not q or q[0][0] == '%': continue
        v = [float(e) for e in q[1:]]
        if q[0] == 'road': E_['p'] = v
        elif q[0] == 'lamp': E_['lamps'].append(v)
        elif q[0] in ('mesh', 'iron'):  # x z reach: board fences there are dark wire ones
            for e in M_['line'][:n0_]:
                if e[0] == 0 and all(np.hypot(e[i] - v[0], e[i + 1] - v[1]) < v[2] for i in range(1, len(e) - 1, 2)): e[0] = 8 if q[0] == 'mesh' else 5
        elif q[0] == 'split':  # x z reach: board fences there are low rail fences (drawn by parkthings.py)
            for e in M_['line'][:n0_]:
                if e[0] == 0 and all(np.hypot(e[i] - v[0], e[i + 1] - v[1]) < v[2] for i in range(1, len(e) - 1, 2)): e[0] = 9; E_.setdefault('split', []).append(e[1:])
        elif q[0] == 'line': M_['line'].append([int(v[0]), *v[1:]])
json.dump(W, open(F, 'w'), separators=(',', ':'), ensure_ascii=False); print(len(out), 'fronts,', sum(len(f.parts) for f in out), 'parts; shop fronts', a, '->', len(W['signs']), 'marks', b, '->', len(W['marks']))
