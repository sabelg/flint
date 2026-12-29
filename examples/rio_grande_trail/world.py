"""Rio Grande Trail, 700 m by the Roaring Fork in autumn: python world.py -> trail.bin views.bin sky.hdr
World frame: x east, y up, z south, metres. Trees, ground, river and path come from the 2024 city scan."""
import sys, os, time, re
import numpy as np, cv2, rasterio
from scipy import ndimage as nd
GP = os.path.dirname(os.path.abspath(__file__)) + '/'
import pack
from pack import lin, srgb, place, picture
from site_ import R, F
rng = np.random.default_rng(8)
exec(open(GP + 'nature_kit.py').read())  # stones, leaf cards, trunks and the tree builder
t0 = time.time(); say = lambda *a: print('%5.1fs' % (time.time() - t0), *a, flush=True)
D = np.load('layers.npz'); px, datum = float(D['px']), float(D['datum']); G = D['G'] - datum; canopy = D['h']; river = D['river']; path = D['path'].copy(); path[:, 1] -= datum; T = D['trees']; col = D['colour'].astype('f4'); n = len(G)
P = pack.Pack(); unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def at(A, x, z, r=R, s=px):
    x, z = np.asarray(x, 'f8'), np.asarray(z, 'f8'); sh = np.broadcast(x, z).shape
    return nd.map_coordinates(A, [np.broadcast_to((z + r) / s - .5, sh).ravel(), np.broadcast_to((x + r) / s - .5, sh).ravel()], order=1, mode='nearest').reshape(sh)


# finer path and its frame
seg = np.r_[0, np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 2])))]; S = np.arange(0, seg[-1], .5); C = np.stack([np.interp(S, seg, nd.gaussian_filter1d(path[:, k], 2, mode='nearest')) for k in range(3)], 1); C[:, 1] += .05
tan = unit(np.gradient(C, axis=0) * [1, 0, 1]); side = np.stack([-tan[:, 2], 0 * S, tan[:, 0]], 1)
i, j = np.mgrid[0:n, 0:n]; gx, gz = (j + .5) * px - R, (i + .5) * px - R
GRID = gx, gz
from scipy.spatial import cKDTree
KT = cKDTree(C[:, [0, 2]]); box = (np.abs(gx - 40) < 330) & (np.abs(gz + 60) < 340); dist = np.full((n, n), 99., 'f4'); ds, idx = KT.query(np.c_[gx[box], gz[box]], distance_upper_bound=12); dist[box] = np.minimum(ds, 99)
near = dist < 6; k = np.zeros((n, n), int); k[box] = np.minimum(idx, len(C) - 1); w = np.clip((dist[near] - 1.9) / 2.6, 0, 1); w = w * w * (3 - 2 * w); G[near] = G[near] * w + (C[k[near], 1] - .10) * (1 - w)
# river surface, bed and rapids
rd = nd.distance_transform_edt(river) * px; ww = nd.gaussian_filter(river.astype('f4'), 7); lev = nd.gaussian_filter(np.where(river, G, 0), 7) / np.maximum(ww, 1e-3); lev = np.where(ww > .004, lev, -999)
sy, sx = np.gradient(np.where(lev > -900, lev, 0), px); fall = np.where(river & (rd > .5), np.hypot(sx, sy), 0); fall[~river] = 0; print('river fall %', np.round(np.percentile(fall[river], [10, 50, 90, 97]) * 100, 1))
bed = lev - .10 - .75 * np.minimum(rd / 5, 1) + .10 * nd.gaussian_filter(rng.normal(size=(n, n)), 3) * 3; G = np.where(river, np.minimum(G, bed), G); bank = nd.distance_transform_edt(~river) * px; low = (bank < 1.6) & (bank > 0) & (lev > -900); G = np.where(low, np.maximum(G, lev + .02), G)
ground = lambda x, z: at(G, x, z)

# ---- views
def along(s, up=1.62, off=0.): q = int(s / .5); c = C[q] + side[q] * off; return (c[0], c[1] + up, c[2])
cams = [(along(166, 1.55, .35), along(196, 2.6, .0), 58, .15), (along(84, 1.7, .5), along(116, 1.2, -1.6), 62, .15), ]
i, j = np.nonzero(river & (np.abs(gx - C[int(120 / .5), 0]) < 30) & (rd > 6)); q = np.argmin(np.hypot(gx[0, j] - C[int(105 / .5), 0], gz[i, 0] - C[int(105 / .5), 2])); o = (gx[0, j[q]], float(lev[i[q], j[q]]) + 5.5, gz[i[q], 0]); cams.append((o, along(215, -1.), 56, .14))
cams.append(((C[90, 0] + 30, 58, C[90, 2] + 40), along(420, -6), 54, .13)); cams.append((along(300, 1.6, .3), along(335, 2.2), 60, .15))
eyes = np.array([(c[0][0], c[0][2]) for c in cams if c[0][1] < 30]); look = np.array([unit(np.array([c[1][0] - c[0][0], c[1][2] - c[0][2]])) for c in cams if c[0][1] < 30])

# ---- ground
N = len(col); q_ = 2 * R / N
leafy = T[(T[:, 3] == 0) & (T[:, 2] > 4)]; lit = np.zeros((1400, 1400), 'f4'); np.add.at(lit, (np.clip(leafy[:, 1] + R, 0, 1399).astype(int), np.clip(leafy[:, 0] + R, 0, 1399).astype(int)), leafy[:, 2] / 10); lit = np.clip(nd.gaussian_filter(lit, 4) * 40, 0, 1)
need = T[T[:, 3] == 1]; ned = np.zeros((1400, 1400), 'f4'); np.add.at(ned, (np.clip(need[:, 1] + R, 0, 1399).astype(int), np.clip(need[:, 0] + R, 0, 1399).astype(int)), need[:, 2] / 10); ned = np.clip(nd.gaussian_filter(ned, 3) * 26, 0, 1)
stone = np.clip(1.3 - bank / 3.2, 0, 1) * ((bank < 5) & (np.abs(G - lev) < 2.2)); TILE = 2048
nz_ = [cv2.resize(rng.normal(size=(TILE // s, TILE // s)).astype('f4'), (TILE, TILE), interpolation=cv2.INTER_CUBIC) for s in (1, 2, 5, 14, 60)]


def paint(ox, oz, size):
    p = (np.arange(TILE) + .5) * size / TILE; x, z = np.meshgrid((ox + p).astype('f4'), (oz + p).astype('f4')); m = lambda A, s: cv2.remap(A.astype('f4'), (x + R) / s - .5, (z + R) / s - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fine = .35 * nz_[0] + .35 * nz_[1] + .3 * nz_[2]; broad = .5 * nz_[3] + .5 * nz_[4]
    c = m(col, q_); l = c.mean(-1, keepdims=True); c = .55 * c + .45 * l * np.array([1.22, 1.0, .62]); c = c * np.array([.98, .97, .72]) * .40 * (1 + .30 * np.clip(nz_[2] * .5 + nz_[3] * .6, -1.2, 1.2))[..., None]  # late-season grass
    a = m(lit, 1.)[..., None]; litter = np.array([.150, .098, .038]) * (1 + .35 * fine[..., None]) + np.array([.17, .10, .0]) * (nz_[1] + .5 * broad > .9)[..., None]; c = c * (1 - .72 * a) + litter * .72 * a
    a = m(ned, 1.)[..., None]; c = c * (1 - .7 * a) + np.array([.085, .062, .036]) * .7 * a
    a = m(stone, px)[..., None]; cob = np.array([.23, .215, .19]) * (1 + .5 * nz_[2] + .25 * nz_[3])[..., None].clip(.35, 1.7); c = c * (1 - a) + cob * a
    a = m(river, px)[..., None]; c = c * (1 - a) + cob * np.array([.62, .55, .42]) * a
    a = np.clip(1.6 - np.abs(m(dist, px)) / 1.6, 0, 1)[..., None] * .8; c = c * (1 - a) + np.array([.135, .112, .068]) * (1 + .30 * fine)[..., None] * a
    return srgb(np.clip(c * (1 + .16 * fine + .08 * broad)[..., None], .004, 1))


def sheet(name, X, Y, Z, U, V, skip=None, tint=(1, 1, 1)):
    gy, gx = np.gradient(Y); hx, hz = X[0, 1] - X[0, 0], Z[1, 0] - Z[0, 0]; nr = np.stack([-gx / hx, np.ones_like(Y), -gy / hz], -1); a, b = Y.shape; k = np.arange(a * b).reshape(a, b); ok = np.ones((a - 1, b - 1), bool) if skip is None else ~skip
    I = np.concatenate([np.stack([k[:-1, :-1][ok], k[:-1, 1:][ok], k[1:, 1:][ok]], -1), np.stack([k[:-1, :-1][ok], k[1:, 1:][ok], k[1:, :-1][ok]], -1)]); P.add(name, np.stack([X, Y, Z], -1), nr, np.stack([U, V], -1).clip(.0006, .9994), tint, I)


A0, B0, SZ, NT = -335., -400., 680., 4; ts = SZ / NT; m_ = int(round(ts / .625))
for b in range(NT):
    for a in range(NT):
        ox, oz = A0 + a * ts, B0 + b * ts; P.mat(f'g{b}{a}', .95, albedo=paint(ox, oz, ts)); g = np.linspace(0, ts, m_ + 1); X, Z = np.meshgrid(ox + g, oz + g); sheet(f'g{b}{a}', X, ground(X, Z), Z, (X - ox) / ts, (Z - oz) / ts)
say('near ground')
g = np.linspace(-R + 2, R - 2, 571); X, Z = np.meshgrid(g, g); c = (X[:-1, :-1] + 1.2, Z[:-1, :-1] + 1.2); hole = (c[0] > A0 + 2.5) & (c[0] < A0 + SZ - 2.5) & (c[1] > B0 + 2.5) & (c[1] < B0 + SZ - 2.5); inn = (X > A0 + 1) & (X < A0 + SZ - 1) & (Z > B0 + 1) & (Z < B0 + SZ - 1)
Y = ground(X, Z) - .5 * inn; big = cv2.resize(col, (2048, 2048), interpolation=cv2.INTER_AREA); l = big.mean(-1, keepdims=True); big = (.6 * big + .4 * l * np.array([1.05, 1.0, .60])) * .44; P.mat('outer', .96, albedo=srgb(big)); sheet('outer', X, Y, Z, (X + R) / (2 * R), (Z + R) / (2 * R), hole)


def autumn(im, s):
    c = lin(im[..., ::-1] / 255.); l = c.mean(-1, keepdims=True); gr = np.clip((c[..., 1:2] - np.maximum(c[..., :1], c[..., 2:])) / np.maximum(l, .01) * 5, 0, 1); r = cv2.resize(np.random.default_rng(s).normal(size=(im.shape[0] // 12, im.shape[1] // 12)).astype('f4'), im.shape[1::-1], interpolation=cv2.INTER_CUBIC)[..., None]
    gold = np.clip(r * 1.6 - .5, 0, 1) * gr * np.clip((l - .03) * 30, 0, 1); return c * (1 - .75 * gold) + l * np.array([2.0, 1.25, .28]) * .75 * gold


HZ = np.array([.21, .235, .28])
def valley(tif, half, pre, size, inner, drop):
    h = rasterio.open(tif).read(1).astype('f8'); h = (h * F if h.mean() > 5000 else h) - datum; m = len(h); s = 2 * half / m; lim = 2 * size
    for b in range(4):
        for a in range(4):
            ox, oz = -lim + a * size, -lim + b * size; k = {1000.: 100, 2500.: 110, 8000.: 100}[size]; g = np.linspace(0, size, k + 1); X, Z = np.meshgrid(ox + g, oz + g); Y = at(h, X, Z, half, s); c = (X[:-1, :-1] + size / k / 2, Z[:-1, :-1] + size / k / 2); e = size / k; hole = (np.abs(c[0]) < inner - e) & (np.abs(c[1]) < inner - e)
            if hole.all(): continue
            Y = Y - drop * ((np.abs(X) < inner) & (np.abs(Z) < inner)); im = cv2.imread(f'{pre}{b}{a}.jpg')
            if im is None: im = np.full((256, 256, 3), (70, 95, 90), 'u1')
            c = autumn(im, b * 4 + a) * np.array([.60, .62, .56]); q = (np.arange(len(c)) + .5) * size / len(c); f = (1 - np.exp(-np.maximum(np.hypot(*np.meshgrid(ox + q, oz + q)) - 500, 0) / 14000))[..., None]; P.mat(f'{pre}{b}{a}', .97, albedo=srgb(c * (1 - f) + HZ * f)); sheet(f'{pre}{b}{a}', X, Y, Z, (X - ox) / size, (Z - oz) / size, hole)
valley('m.tif', 5000, 'a', 1000., 690., 6); valley('m.tif', 5000, 'b', 2500., 1990., 8); valley('w.tif', 16000, 'c', 8000., 4970., 30); say('mountains')

# ---- gravel ribbon with a tiling stone texture
r = np.random.default_rng(4); M = 1024; hgt = np.zeros((M, M), 'f4'); tone = np.zeros((M, M), 'f4')
for lo, hi, cnt in ((2, 3.4, 22000), (3, 7, 7600), (7, 11.5, 900)):
    for u, v, rad, t in zip(r.integers(0, M, cnt), r.integers(0, M, cnt), r.uniform(lo, hi, cnt), r.normal(size=cnt)):
        for du in (0, -M, M):
            for dv in (0, -M, M):
                if -12 < u + du < M + 12 and -12 < v + dv < M + 12: cv2.circle(hgt, (int(u + du), int(v + dv)), int(rad), float(rad / 11), -1); cv2.circle(tone, (int(u + du), int(v + dv)), int(rad), float(t), -1)
hgt = cv2.GaussianBlur(np.pad(hgt, 8, mode='wrap'), (0, 0), 1.1)[8:-8, 8:-8]; gy, gx = np.gradient(hgt); nm = unit(np.stack([-gx * 5.5, gy * 5.5, np.ones_like(gx)], -1)); dust = nd.gaussian_filter(r.normal(size=(M, M)), 40, mode='wrap'); dust /= dust.std()
gv = np.array([.196, .168, .108]) * (1 + .34 * tone + .10 * dust + .12 * r.normal(size=(M, M)))[..., None] * (.62 + .85 * hgt)[..., None]; P.mat('gravel', .93, albedo=srgb(np.clip(gv, .02, 1)), normal=nm * .5 + .5)
v = np.linspace(-1.75, 1.75, 29); wob = nd.gaussian_filter1d(r.normal(size=(len(S), 2)), 5, axis=0) * .45; lat = v[None] * (1 + np.where(v[None] < 0, wob[:, :1], wob[:, 1:]) * .5); rut = -.018 * np.exp(-((np.abs(v) - .62) / .22) ** 2); prof = .035 * (1 - (v / 1.75) ** 2) + rut - .10 * np.clip((np.abs(v) - 1.45) / .30, 0, 1); bump = nd.gaussian_filter(r.normal(size=(len(S), len(v))), 1.5) * .012
p = C[:, None] + side[:, None] * lat[..., None]; p[..., 1] += prof + bump; du = np.gradient(p, axis=0); dv = np.gradient(p, axis=1); nn = np.cross(dv, du); nn *= np.sign(nn[..., 1:2]); a, b = p.shape[:2]; k = np.arange(a * b).reshape(a, b); I = np.concatenate([np.stack([k[:-1, :-1], k[:-1, 1:], k[1:, 1:]], -1).reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, 1:], k[1:, :-1]], -1).reshape(-1, 3)])
edge = np.clip(1.25 - np.abs(v) / 1.75 * .45, .7, 1)[None, :, None] * np.ones((a, 1, 3)); P.add('gravel', p, nn, np.stack([lat / 1.6, np.repeat(S[:, None], b, 1) / 1.6], -1), edge.reshape(-1, 3), I); say('gravel')


def top(x, z):
    """Height of what you would step on: gravel or ground."""
    d, q = KT.query(np.c_[x, z]); q = np.minimum(q, len(C) - 1); return np.where(d < 1.5, C[q, 1] + .02, ground(x, z)), d


# ---- river
gx, gz = GRID; P.mat('water', .03, glass=((.50, .62, .52), 1.33, .55)); s = .4; ii, jj = np.nonzero(river & (np.abs(gx - 40) < 420) & (np.abs(gz + 60) < 420)); x0, x1, z0, z1 = gx[0, jj.min()] - 1, gx[0, jj.max()] + 1, gz[ii.min(), 0] - 1, gz[ii.max(), 0] + 1
X, Z = np.meshgrid(np.arange(x0, x1, s), np.arange(z0, z1, s)); keep = at(cv2.dilate(river.astype('u1'), np.ones((3, 3), 'u1')).astype('f4'), X, Z) > .5; cell = keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:] & keep[1:, 1:]; L = np.where(keep, at(np.where(lev > -900, lev, 0), X, Z), 0); fl = np.clip((at(nd.gaussian_filter(fall, 2), X, Z) - .008) * 40, 0, 1)
r1, r2, r3 = [nd.gaussian_filter(r.normal(size=X.shape), q) for q in (1., 2.4, 6)]; r1, r2, r3 = r1 / r1.std(), r2 / r2.std(), r3 / r3.std(); Y = L + (.012 + .055 * fl) * r1 + (.016 + .075 * fl) * r2 + .010 * r3; gy, gx_ = np.gradient(Y, s); k = np.arange(X.size).reshape(X.shape); a, b, c, d = k[:-1, :-1][cell], k[:-1, 1:][cell], k[1:, 1:][cell], k[1:, :-1][cell]
P.add('water', np.stack([X, Y, Z], -1), np.stack([-gx_, np.ones_like(Y), -gy], -1), None, (1, 1, 1), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))
pr = (fl * keep * np.clip(r2 + .6 * r1 - .2, 0, None)).ravel(); m = min(60000, int(pr.sum() * 1.6)); q = r.choice(pr.size, m, p=pr / pr.sum()); P.mat('foam', .6); cc = np.c_[X.ravel()[q] + r.uniform(-.3, .3, m), Y.ravel()[q] + r.uniform(.0, .05, m), Z.ravel()[q] + r.uniform(-.3, .3, m)]; an = r.random(m) * 6.3; sz = r.uniform(.03, .13, m)[:, None]; dd = np.c_[np.cos(an), r.normal(size=m) * .3, np.sin(an)] * sz * 1.6; ss = np.c_[-np.sin(an), r.normal(size=m) * .3, np.cos(an)] * sz
pp, nn, I = cards(cc, dd, ss, np.tile([0., 1, 0], (m, 1))); P.add('foam', pp, nn, None, (.80, .83, .82), I)
rk = lin(picture('rock_face.jpg', (512, 512))[0]); rk = .85 * rk.mean(-1, keepdims=True) + .15 * rk; P.mat('rock', .9, albedo=srgb(np.clip(rk / rk.mean() * .30, 0, 1)))
ii, jj = np.nonzero((bank > 0) & (bank < 3.6) & (np.abs(G - lev) < 1.8) & (np.abs(gx - 40) < 330)); q = r.choice(len(ii), min(4200, len(ii)), replace=False); x, z = gx[0, jj[q]] + r.normal(size=len(q)) * .3, gz[ii[q], 0] + r.normal(size=len(q)) * .3; sz = .14 + .60 * r.random(len(q)) ** 4; K_ = [(a, float(ground(a, b)) + c * .15, b, r.random() * 6.3, c, 2 if r.random() < .8 else 0) for a, b, c in zip(x, z, sz)]
ii, jj = np.nonzero(river & (rd > 1) & (np.abs(gx - 40) < 330)); pr = .06 + np.clip((fall[ii, jj] - .008) * 40, 0, 1); q = r.choice(len(ii), 900, replace=False, p=pr / pr.sum()); K_ += [(gx[0, j], float(lev[i, j]) - .12, gz[i, 0], r.random() * 6.3, .22 + .62 * r.random() ** 2.5, 2) for i, j in zip(ii[q], jj[q])]
boulders(P, K_); say('river', m, 'foam', len(K_), 'stones')

# ---- trees where the scan found them, in October colours
P.mat('leaf', .62); x, z, t = T[:, 0], T[:, 1], T[:, 2]; d, _ = KT.query(np.c_[x, z]); ok = (d > np.where(t > 4, 2.0, 2.6)) & (t > .9) & (at(river.astype('f4'), x, z) < .5) & (np.hypot(x - 20, z + 40) < 640); T, d = T[ok], d[ok]; x, z, t, nl = T[:, 0], T[:, 1], T[:, 2], T[:, 3] > 0
u = np.random.default_rng(3).random((len(T), 4)); near = np.min(np.hypot(x[:, None] - eyes[:, 0], z[:, None] - eyes[:, 1]), 1) < 26; kind = np.where(nl, 1, np.where(t > 6.5, np.where(u[:, 0] < .45, 2, 0), 3)); rad = np.where(nl, .13 * t + .7, np.where(t > 6.5, .17 * t + .9, .38 * t + .5)) * (.85 + .3 * u[:, 1])
GOLD = [(.70, .47, .035), (.74, .55, .055), (.52, .44, .065), (.66, .36, .028), (.33, .34, .070)]; PG = [.34, .30, .16, .08, .12]; BUSH = [(.33, .19, .045), (.42, .27, .05), (.24, .20, .07), (.36, .12, .045)]; PB = [.34, .28, .24, .14]; pick = np.where(kind == 3, np.searchsorted(np.cumsum(PB), u[:, 2] * .999), np.where(nl, (u[:, 2] * 3).astype(int), np.searchsorted(np.cumsum(PG), u[:, 2] * .999)))
pick = np.where(near, pick % 2, pick)  # detailed trees share fewer models
cnt = 0
for fine in (1, 5):
    for kd in range(4):
        for c in range(5):
            q = (near == (fine > 1)) & (kind == kd) & (pick == c)
            if not q.any(): continue
            wd, bark, p, nn, I, cl = tree(0 if kd == 3 else kd, kd * 7 + c, fine)
            if fine > 1: h_ = len(p) // 4; z_ = np.sort(r.choice(h_, int(h_ * (.72 if kd == 1 else .62)), replace=False)); p, nn, cl = [v.reshape(h_, 4, 3)[z_].reshape(-1, 3) for v in (p, nn, cl)]; z_ = np.arange(len(z_))[:, None] * 4; I = np.concatenate([z_ + [0, 1, 2], z_ + [0, 2, 3]])
            if kd != 1: g = cl.mean(-1, keepdims=True); base = np.array((BUSH if kd == 3 else GOLD)[c]); cl = np.clip(base * (.35 + .65 * g / g.mean()) * (1 + .10 * r.normal(size=(len(cl) // 4, 1)).repeat(4, 0)), .004, 1)
            else: cl = np.maximum(cl * np.array([.62, .74, .46]), .004)
            if kd in (0, 3): bark = np.array([.20, .175, .145])
            if kd == 2: bark = np.array([.52, .50, .43])
            P.add('leaf', np.concatenate([wd[0], p]), np.concatenate([wd[1], nn]), None, np.concatenate([np.repeat(np.asarray(bark, 'f4')[None], len(wd[0]), 0), cl]), np.concatenate([wd[2], I + len(wd[0])]), place(x[q], ground(x[q], z[q]) - .1 - (.12 * t[q] if kd == 3 else 0), z[q], u[q, 3] * 6.3, rad[q], t[q] * (1.12 if kd == 3 else 1), rad[q])); cnt += int(q.sum())
say(cnt, 'trees and shrubs,', int(near.sum()), 'detailed,', int(nl.sum()), 'evergreen')

def lean(M, x, z, e=.6):
    gx_, gz_ = (ground(x + e, z) - ground(x - e, z)) / (2 * e), (ground(x, z + e) - ground(x, z - e)) / (2 * e); M = M.copy(); M[:, 1, 0] = gx_ * M[:, 0, 0] + gz_ * M[:, 2, 0]; M[:, 1, 2] = gx_ * M[:, 0, 2] + gz_ * M[:, 2, 2]; return M


# ---- grass, seed heads and fallen leaves near the cameras
P.mat('blade', .7); cells = set()
for (ex, ez), l in zip(eyes, look):
    a, b = np.meshgrid(np.arange(np.floor(ex - 25), ex + 25), np.arange(np.floor(ez - 25), ez + 25)); a, b = a.ravel() + .5, b.ravel() + .5; dd = np.hypot(a - ex, b - ez); q = (dd < 25) & (((a - ex) * l[0] + (b - ez) * l[1]) > .25 * dd - 3); cells |= set(zip(a[q], b[q]))
Q = np.array(sorted(cells)); d, _ = KT.query(Q); Q = Q[(d > 1.75) & (at(river.astype('f4'), Q[:, 0], Q[:, 1]) < .3) & (at(stone, Q[:, 0], Q[:, 1]) < .5)]; pat = nd.gaussian_filter(np.random.default_rng(12).normal(size=(1400, 1400)), 2.5); pat /= pat.std(); f = pat[(Q[:, 1] + R).astype(int), (Q[:, 0] + R).astype(int)]; tall = np.clip(.75 + .35 * f, .25, 1.6); Q = Q + r.uniform(-.5, .5, Q.shape)
for v_ in range(5):
    m = 760; b = np.c_[r.uniform(-.62, .62, m), np.zeros(m), r.uniform(-.62, .62, m)]; cl = r.integers(0, 26, m); ce = r.uniform(-.55, .55, (26, 2)); b[:, [0, 2]] = ce[cl] + r.normal(size=(m, 2)) * .055; h_ = r.uniform(.16, .46, m) * (.6 + .8 * r.random(26))[cl]; le = r.normal(size=(m, 2)) * .10; th = r.random(m) * 6.3; s = np.stack([np.cos(th), 0 * th, np.sin(th)], 1) * .0034; mid = b + np.stack([le[:, 0] * .4, h_ * .6, le[:, 1] * .4], 1); tip = b + np.stack([le[:, 0], h_, le[:, 1]], 1)
    p = np.stack([b - s, b + s, mid + s * .8, mid - s * .8, tip], 1).reshape(-1, 3); i = np.arange(m)[:, None] * 5; I = np.concatenate([i + [0, 1, 2], i + [0, 2, 3], i + [3, 2, 4]]); g = r.random((m, 1)); c = (np.array([.40, .29, .125]) * (1 - g) + np.array([.17, .19, .060]) * g ** 1.5) * r.uniform(.6, 1.15, (m, 1)); nn = np.repeat(np.stack([-s[:, 2] * 120, np.full(m, .6), s[:, 0] * 120], 1), 5, 0); q = np.arange(len(Q)) % 5 == v_
    P.add('blade', p, nn, None, np.repeat(c, 5, 0), I, lean(place(Q[q, 0], ground(Q[q, 0], Q[q, 1]) - .015, Q[q, 1], r.random(q.sum()) * 6.3, 1.12, tall[q]), Q[q, 0], Q[q, 1]))
def spread(w, step, tight, lo=0., hi=1e9):
    a, b = np.meshgrid(np.arange(-260, 330, step), np.arange(-330, 200, step)); a, b = a.ravel() + r.uniform(-.4, .4, a.size) * step, b.ravel() + r.uniform(-.4, .4, b.size) * step; d, _ = KT.query(np.c_[a, b]); q = (d > tight) & (d < w) & (at(river.astype('f4'), a, b) < .05) & (bank_at(a, b) > 3); e = np.min(np.hypot(a[:, None] - eyes[:, 0], b[:, None] - eyes[:, 1]), 1); q &= (e > lo) & (e < hi); return a[q], b[q]
bank_at = lambda a, b: at(bank.astype('f4'), a, b)
a, b = spread(60, 4.0, 4.2, 23, 80); m = 420  # coarser grass further off
for v_ in range(3):
    c0 = r.uniform(-2.2, 2.2, (m, 2)); h_ = r.uniform(.18, .5, m); th = r.random(m) * 6.3; s = np.stack([np.cos(th), 0 * th, np.sin(th)], 1) * .035; b0 = np.c_[c0[:, 0], np.zeros(m), c0[:, 1]]; tp = b0 + np.c_[r.normal(size=m) * .1, h_, r.normal(size=m) * .1]; p = np.stack([b0 - s, b0 + s, tp], 1).reshape(-1, 3); I = np.arange(m * 3).reshape(-1, 3); g = r.random((m, 1)); c = (np.array([.30, .225, .10]) * (1 - g) + np.array([.14, .16, .052]) * g) * r.uniform(.6, 1.1, (m, 1)); q = np.arange(len(a)) % 3 == v_
    P.add('blade', p, np.tile([0., 1, 0], (m * 3, 1)), None, np.repeat(c, 3, 0), I, lean(place(a[q], ground(a[q], b[q]) - .02, b[q], r.random(q.sum()) * 6.3, 1., r.uniform(.7, 1.3, q.sum())), a[q], b[q], 1.5))
far_ = len(a); a, b = spread(130, 9., 6.5); q = r.random(len(a)) < 1 - .8 * at(lit, a, b, R, 1.); a, b = a[q], b[q]  # sagebrush on the dry slopes, five to a patch
for v_ in range(3):
    pp, nn, I, c = [], [], [], []; o_ = 0
    for _ in range(5):
        m = 420; w = r.uniform(.35, .75); cx_ = np.r_[r.uniform(-3, 3), 0, r.uniform(-3, 3)]; u = unit(r.normal(size=(m, 3))); u[:, 1] = np.abs(u[:, 1]); ce = cx_ + u * (r.random((m, 1)) ** .35) * [w, w * .85, w]; dd = unit(r.normal(size=(m, 3)) + u) * .055; ss = unit(np.cross(dd, r.normal(size=(m, 3)))) * .028; x_ = cards(ce, dd, ss, u * .7 + [0, .4, 0]); pp.append(x_[0]); nn.append(x_[1]); I.append(x_[2] + o_); o_ += len(x_[0]); c.append(np.repeat(np.array([.150, .165, .105]) * (.5 + .6 * u[:, 1:2] + .35 * r.random((m, 1))), 4, 0))
    q = np.arange(len(a)) % 3 == v_; P.add('leaf', np.concatenate(pp), np.concatenate(nn), None, np.concatenate(c), np.concatenate(I), lean(place(a[q], ground(a[q], b[q]) - .04, b[q], r.random(q.sum()) * 6.3, 1., r.uniform(.7, 1.2, q.sum())), a[q], b[q], 2.))
say(far_, 'far grass patches,', len(a), 'sage patches')
nl_ = []
for (ex, ez), l in zip(eyes, look):
    m = 26000; dd = 30 * r.random(m) ** .8; an = np.arctan2(l[1], l[0]) + r.uniform(-.95, .95, m); nl_.append(np.c_[ex + np.cos(an) * dd, ez + np.sin(an) * dd])
Lf = np.concatenate(nl_); y, d = top(Lf[:, 0], Lf[:, 1]); w = at(lit, Lf[:, 0], Lf[:, 1], R, 1.) * np.where(d < 1.0, .16, np.where(d < 1.7, .62, .9)); q = (r.random(len(Lf)) < w) & (at(river.astype('f4'), Lf[:, 0], Lf[:, 1]) < .2); Lf, y = Lf[q], y[q]; m = len(Lf); an = r.random(m) * 6.3; sz = r.uniform(.020, .034, m)[:, None]; dd = np.c_[np.cos(an), r.normal(size=m) * .25, np.sin(an)] * sz; ss = np.c_[-np.sin(an), r.normal(size=m) * .25, np.cos(an)] * sz * .8
pp, nn, I = cards(np.c_[Lf[:, 0], y + .012 + .02 * r.random(m), Lf[:, 1]], dd, ss, np.tile([0., 1, 0], (m, 1)) + r.normal(size=(m, 3)) * .25); c = np.array([(.62, .38, .035), (.55, .30, .03), (.34, .20, .06), (.66, .47, .08)])[r.integers(0, 4, m)] * r.uniform(.55, 1.05, (m, 1)); P.add('leaf', pp, nn, None, np.repeat(c, 4, 0), I); say(len(Q), 'm2 of grass,', m, 'fallen leaves')
P.save('trail.bin'); pack.views('views.bin', (236, 29, 5.4), (1., .85, .64), cams); pack.make_sky('morning.gz', 'sky.hdr', .32, .9); say('done')
