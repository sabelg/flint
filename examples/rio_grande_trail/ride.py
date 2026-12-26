"""The film stretch of the Rio Grande Trail: python ride.py -> trail.bin views.bin sky.hdr cams.npz
Ground, river, path, and every tree's place and height come from the 2024 city scan through world.py's loaders."""
W_ = open('world.py').read().replace("'layers.npz'", "'layers_long.npz'"); SH = 70.  # the path starts 70 m before the scan does
part = lambda a, b: W_[W_.index(a):W_.index(b)]
exec(part('import sys', '# ---- views'))
import plants as pl, sky, riverwork as rw
FAST = '--fast' in sys.argv; S0, S1 = -40., 695.; AZ, EL = 243., 21.
def OLD(name, rough=.8, sway=0., fall=0., **k):
    """sway: how far a metre of height leans in the wind."""
    pack.Pack.mat(P, name, rough, **k)
    if not k.get('glass'): b = bytearray(P.mats[-1]); b[40:44] = np.float32(sway).tobytes(); b[44:48] = np.float32(fall).tobytes(); P.mats[-1] = bytes(b)


P.mat = OLD


def thin(name, share, **k):
    """A leaf-like sheet that lets part of the light through."""
    OLD(name, **k); b = bytearray(P.mats[-1]); b[24:28] = np.float32(-share).tobytes(); P.mats[-1] = bytes(b)


ADD = P.add


def add(name, pos, nrm, uv, col, idx, places=None):
    if uv is None or np.abs(uv).max() <= 1.3: return ADD(name, pos, nrm, uv, col, idx, places)
    pos, nrm, uv = [np.asarray(v, 'f8').reshape(-1, k) for v, k in ((pos, 3), (nrm, 3), (uv, 2))]; idx = np.asarray(idx).reshape(-1, 3); col = np.broadcast_to(np.asarray(col, 'f4'), (len(pos), 3)); cell = np.floor(uv[idx].mean(1) + .5).astype(int); key = (cell[:, 0] + 5000) * 100003 + cell[:, 1] + 50000; f = np.repeat(key, 3) * 10000000 + idx.ravel(); un, first, inv = np.unique(f, return_index=True, return_inverse=True); vi = idx.ravel()[first]; sh = np.repeat(cell, 3, 0)[first]; ADD(name, pos[vi], nrm[vi], uv[vi] - sh, col[vi], inv.reshape(-1, 3), places)


P.add = add


def along(s, up=1.62, off=0.): q = (s + SH) / .5; c = np.array([np.interp(q, np.arange(len(C)), C[:, k]) for k in range(3)]); d = np.array([np.interp(q, np.arange(len(C)), side[:, k]) for k in range(3)]); c = c + d * off; return (c[0], c[1] + up, c[2])


cams = [  # eye, target, vertical fov, focus distance, f-stop
    (along(170, 1.55, .45), along(200, 2.6, .1), 30, 14., 5.6),
    (along(196, .42, -.55), along(204, .75, .25), 30, 3.2, 2.8),
    (along(214, 1.5, .9), along(224, 6.5, -3.0), 34, 9., 4.),
    (along(158, 1.6, -.9), along(172, 1.9, 5.), 32, 9., 4.),
    (along(236, 1.7, .4), along(262, 2.4, -.6), 26, 16., 5.6)]
eyes = np.array([along(s, 0)[::2] for s in np.arange(S0, S1, 6)]); look = None
def under(x, z): d, q = KT.query(np.c_[x.ravel(), z.ravel()]); q = q * .5 - SH; return (np.clip((13.6 - d) / 1., 0, 1) * ((q > S0 - 12) & (q < S1 + 58))).reshape(x.shape)
exec(part('# ---- ground', '# ---- gravel ribbon').replace('l * np.array([1.05, 1.0, .60])', 'l * np.array([1.05, 1.0, .62])').replace("HZ = np.array([.21, .235, .28])", "HZ = np.array([.21, .235, .28]) * 0").replace('/ 14000', '/ 1e9').replace("sheet(f'g{b}{a}', X, ground(X, Z)", "sheet(f'g{b}{a}', X, ground(X, Z) - .45 * under(X, Z)"))

# ---- close ground: photographed grit, cleaned of its weeds, in two colours
im = lin(picture('grass_path_2.jpg', (1024, 1024))[0]).astype('f4'); wd = np.clip((im[..., 1] - np.maximum(im[..., 0], im[..., 2])) * 60, 0, 1); wd = cv2.GaussianBlur(cv2.dilate(np.float32(wd > .25), np.ones((25, 25), 'u1')), (0, 0), 9)
fill = im * (1 - wd[..., None]); w0 = 1 - wd
for dy, dx in ((311, 170), (90, 480), (600, 333), (450, 720), (777, 101)): z = np.roll(1 - wd, (dy, dx), (0, 1)) * np.clip(1 - w0, 0, 1); fill += np.roll(im, (dy, dx), (0, 1)) * z[..., None]; w0 = w0 + z
im = fill / np.maximum(w0, .05)[..., None]; l = im.mean(-1); low_ = nd.gaussian_filter(l, 60, mode='wrap'); l = l / low_; l /= l.mean(); hue = im / np.maximum(im.mean(-1, keepdims=True), 1e-4); hue = 1 + (hue / hue.mean((0, 1)) - 1) * .8; bigl = lambda a: cv2.resize(a.astype('f4'), (2048, 2048), interpolation=cv2.INTER_CUBIC)
r = np.random.default_rng(4); g1 = nd.gaussian_filter(r.normal(size=(2048, 2048)), .8, mode='wrap'); g1 /= g1.std(); L2 = bigl(l) * (1 + .10 * g1); H2 = bigl(hue); hh = nd.gaussian_filter(L2, .8) - nd.gaussian_filter(L2, 9, mode='wrap')
P.mat('gravel', rough=.92, albedo=srgb(np.clip(np.array([.385, .315, .225])[None, None] * (np.clip(L2, .1, 2.6) ** .85)[..., None] * H2, .02, .85)), normal=pl.normal_of(hh, 2.6)); duff = nd.gaussian_filter(r.normal(size=(2048, 2048)), (2, 2), mode='wrap'); duff /= duff.std(); st = nd.gaussian_filter(r.normal(size=(2048, 2048)), (1, 7), mode='wrap'); st /= st.std(); st2 = nd.gaussian_filter(r.normal(size=(2048, 2048)), (8, 1), mode='wrap'); st2 /= st2.std(); thatch = np.maximum(st, st2)
so = np.array([.150, .108, .068]) * (np.clip(L2, .2, 2.) ** .6 * (1 + .30 * duff))[..., None]; so = np.where((thatch > 1.15)[..., None], np.array([.40, .30, .155]) * (.6 + .3 * thatch[..., None]), so); P.mat('soil', rough=.95, albedo=srgb(np.clip(so, .01, .8)), normal=pl.normal_of(duff * 1.2 + 2.2 * np.clip(thatch - 1, 0, 1.5), .5))
s_ = np.arange(S0 - 14, S1 + 60, .125); q = (s_ + SH) / .5; Cf = np.stack([np.interp(q, np.arange(len(C)), C[:, k]) for k in range(3)], 1); sf = unit(np.stack([np.interp(q, np.arange(len(C)), side[:, k]) for k in range(3)], 1)); nS = len(s_)


def ribbon(name, v, prof, tile, tint, bump):
    p = Cf[:, None] + sf[:, None] * v[None, :, None]; y = prof(p, v); p[..., 1] = y + bump; du = np.gradient(p, axis=0); dv = np.gradient(p, axis=1); nn = np.cross(dv, du); nn *= np.sign(nn[..., 1:2]); a, b = p.shape[:2]; k = np.arange(a * b).reshape(a, b); I = np.concatenate([np.stack([k[:-1, :-1], k[:-1, 1:], k[1:, 1:]], -1).reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, 1:], k[1:, :-1]], -1).reshape(-1, 3)])
    P.add(name, p, nn, np.stack([np.broadcast_to(v, (a, b)) / tile, np.repeat(s_[:, None], b, 1) / tile], -1), tint.reshape(-1, 3), I); return p


HW = 1.55; r = np.random.default_rng(14); noise = lambda sh, *s: (lambda g: g / g.std())(nd.gaussian_filter(r.normal(size=sh), s))
edge_n = np.stack([noise((nS,), 6), noise((nS,), 6)], 1) * .10 + np.stack([noise((nS,), 28), noise((nS,), 28)], 1) * .09


def crown(v, e=0.): return .045 * (1 - np.minimum((v / HW) ** 2, 1)) - .022 * np.exp(-((np.abs(v) - .58) / .20) ** 2)


vv = np.r_[np.linspace(-15, -2.0, 60), np.linspace(-1.9, 1.9, 39), np.linspace(2.0, 15, 60)]
# the earth under and beside the path; the gravel lies on top and thins out over it
def earth(p, v): w = np.clip((np.abs(v) - 1.6) / 1.6, 0, 1); w = w * w * (3 - 2 * w); return ground(p[..., 0], p[..., 2]) * w + (Cf[:, None, 1] - .035 + 0 * v) * (1 - w) + .035 * w
bmp = noise((nS, len(vv)), 2.0, 1.2) * .012 * np.clip((np.abs(vv) - 1.2) / .8, 0, 1) + noise((nS, len(vv)), 8, 3) * .022 * np.clip((np.abs(vv) - 1.6) / 2, 0, 1)
bmp = bmp * np.clip((11 - np.abs(vv)) / 3, 0, 1); px_ = Cf[:, None] + sf[:, None] * vv[None, :, None]; litn = at(lit, px_[..., 0], px_[..., 2], R, 1.); sh = (np.array([1.0, 1.0, 1.0]) * (1 + .10 * noise(litn.shape, 10, 4))[..., None]) * (1 - .30 * litn[..., None]); E_ = ribbon('soil', vv, earth, 1.3, np.clip(sh * .85, .05, 1), bmp)
vg = np.linspace(-1.95, 1.95, 66)
def gravel(p, v): lim = HW + np.where(v < 0, edge_n[:, :1], edge_n[:, 1:]); over = np.clip((np.abs(v) - lim) / .22, 0, 1.4); return Cf[:, None, 1] + crown(v) - .10 * over
wet = noise((nS, len(vg)), 26, 7); tr = np.exp(-((np.abs(vg) - .58) / .20) ** 2)[None]; tone = 1 + .055 * wet + .05 * tr - .05 * np.exp(-(vg / .22) ** 2)[None] - .13 * np.clip((np.abs(vg) - 1.15) / .4, 0, 1)[None]; G_ = ribbon('gravel', vg, gravel, 1.45, np.clip(np.array([.93, .93, .93]) * tone[..., None], .1, 1), noise((nS, len(vg)), 1.1, 1.1) * .0025 + noise((nS, len(vg)), 5, 3) * .005)
say('close ground')


def top(x, z):
    """Height of what you would step on, and the distance from the path's middle."""
    d, q = KT.query(np.c_[x, z]); q = np.minimum(q, len(C) - 1); w = np.clip((d - 1.6) / 1.6, 0, 1); w = w * w * (3 - 2 * w); inside = d < HW; return np.where(inside, C[q, 1] + crown(d), ground(x, z) * w + (C[q, 1] - .035) * (1 - w) + .035 * w), d, q * .5 - SH


def lean(M, x, z, e=.55):
    a, b = [top(x + e, z)[0] - top(x - e, z)[0], top(x, z + e)[0] - top(x, z - e)[0]]; a, b = a / (2 * e), b / (2 * e); M = M.copy(); M[:, 1, 0] = a * M[:, 0, 0] + b * M[:, 2, 0]; M[:, 1, 2] = a * M[:, 0, 2] + b * M[:, 2, 2]; return M


# ---- river: where each drop is along and across the stream, how fast it falls, and the stones it runs around
gx, gz = GRID; P.mat('water', .02, glass=((.66, .74, .62), 1.33, .30)); P.mat('foam', .9); P.mat('stone', .88); r = np.random.default_rng(4)
from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import dijkstra
ii, jj = np.nonzero(river); num = np.full((n, n), -1); num[ii, jj] = np.arange(len(ii)); E = [[], [], []]
for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
    q = num[np.minimum(ii + di, n - 1), np.clip(jj + dj, 0, n - 1)]; k = q >= 0; E[0] += [np.arange(len(ii))[k]]; E[1] += [q[k]]; E[2] += [np.full(k.sum(), px * np.hypot(di, dj))]
GR = csr_matrix((np.concatenate(E[2]), (np.concatenate(E[0]), np.concatenate(E[1]))), (len(ii), len(ii))); main = np.argmin(np.hypot(gx[0, jj] - C[280, 0], gz[ii, 0] - C[280, 2])); d0 = dijkstra(GR, False, main); d0[~np.isfinite(d0)] = -1; hi = [k for k in np.argsort(-d0)[:4000]]; top_ = max(hi, key=lambda k: lev[ii[k], jj[k]]); du_ = dijkstra(GR, False, top_); bad = ~np.isfinite(du_); du_[bad] = 0; Ug = np.zeros((n, n)); Ug[ii, jj] = du_; fill_ = nd.distance_transform_edt(~(river & (Ug > 0)), return_distances=False, return_indices=True); Ug = nd.gaussian_filter(Ug[tuple(fill_)], 2.5)
guz, gux = np.gradient(Ug, px); gl = np.maximum(np.hypot(gux, guz), .3); from scipy.sparse.linalg import spsolve
eh = (num[:, :-1] >= 0) & (num[:, 1:] >= 0); ev_ = (num[:-1] >= 0) & (num[1:] >= 0); p0 = np.r_[num[:, :-1][eh], num[:-1][ev_]]; p1 = np.r_[num[:, 1:][eh], num[1:][ev_]]; tg = np.r_[(-guz / gl)[:, :-1][eh], (gux / gl)[:-1][ev_]] * px; m_ = len(p0); AA = csr_matrix((np.r_[-np.ones(m_), np.ones(m_)], (np.r_[np.arange(m_), np.arange(m_)], np.r_[p0, p1])), (m_, len(ii))); LL = (AA.T @ AA + csr_matrix((np.full(len(ii), 1e-6), (np.arange(len(ii)), np.arange(len(ii)))))).tocsc(); vv_ = spsolve(LL, AA.T @ tg); Vg = np.zeros((n, n)); Vg[ii, jj] = vv_; Vg = nd.gaussian_filter(Vg[tuple(fill_)], 1.5)
fs = nd.gaussian_filter(fall, 3) / np.maximum(nd.gaussian_filter((river & (rd > .5)).astype('f4'), 3), .05); Tg = np.clip((fs - .012) / .032, 0, 1) * np.clip(rd / 1.6, 0, 1); say('stream', np.round(np.percentile(Ug[river], [0, 50, 100])), 'fast water', round(float((Tg[river] > .3).mean()), 2))
dP = np.full((n, n), 999., 'f4'); q = (np.abs(gx - 80) < 420) & (np.abs(gz) < 420); dd_, sk = KT.query(np.c_[gx[q], gz[q]]); dP[q] = dd_; sP = np.zeros((n, n), 'f4'); sP[q] = sk * .5 - SH; fine_w = river & (dP < 62) & (sP > S0 - 14) & (sP < S1 + 40)
# boulders standing in the stream, more of them where it runs fast
ii, jj = np.nonzero(river & (rd > .9) & (dP < 160)); pr = .10 + Tg[ii, jj] * 1.4; q = r.choice(len(ii), 950, replace=False, p=pr / pr.sum()); bx, bz = gx[0, jj[q]] + r.uniform(-.3, .3, 950), gz[ii[q], 0] + r.uniform(-.3, .3, 950); bs = .20 + .75 * r.random(950) ** 2.6; bl = at(lev, bx, bz); by = bl - bs * r.uniform(.12, .55, 950)
ii, jj = np.nonzero((bank > 0) & (bank < 4.2) & (np.abs(G - lev) < 2.4) & (dP < 160)); q = r.choice(len(ii), 2600, replace=False); cx, cz = gx[0, jj[q]] + r.uniform(-.3, .3, 2600), gz[ii[q], 0] + r.uniform(-.3, .3, 2600); cs = .13 + .62 * r.random(2600) ** 4
for v_ in range(12):
    p, nn_, _, c, f_ = rw.boulder(v_, True); q = np.arange(950) % 12 == v_; P.add('stone', p, nn_, None, c, f_, place(bx[q], by[q], bz[q], r.random(q.sum()) * 6.28, bs[q])); p, nn_, _, c, f_ = rw.boulder(20 + v_); q = np.arange(2600) % 12 == v_; P.add('stone', p, nn_, None, c, f_, place(cx[q], ground(cx[q], cz[q]) + cs[q] * .12, cz[q], r.random(q.sum()) * 6.28, cs[q]))
# cobbles: the bar beside the water and the bed under it
ST_ = 1.12; a, b = np.meshgrid(np.arange(-330, 420, ST_), np.arange(-360, 330, ST_)); a, b = a.ravel() + r.uniform(-.2, .2, a.size), b.ravel() + r.uniform(-.2, .2, b.size); on = (at(dP, a, b) < 95) & (at(np.abs(G - lev), a, b) < 2.4); w_ = at(rd.astype('f4'), a, b); l_ = at(bank.astype('f4'), a, b); dry = on & (l_ > .35) & (l_ < 3.6) & (r.random(len(a)) < np.clip(1.5 - l_ / 3.4, 0, 1)); wetc = on & (l_ <= .35) & (at(dP, a, b) < 75)
def lean0(M, x, z, e=.5): a, b = (ground(x + e, z) - ground(x - e, z)) / (2 * e), (ground(x, z + e) - ground(x, z - e)) / (2 * e); M = M.copy(); M[:, 1, 0] = a * M[:, 0, 0] + b * M[:, 2, 0]; M[:, 1, 2] = a * M[:, 0, 2] + b * M[:, 2, 2]; return M
k = r.integers(0, 7, len(a)); yt_, dt_, st_ = top(a, b); yc_ = np.where((dt_ < 14.8) & (st_ > S0 - 12) & (st_ < S1 + 58), yt_, ground(a, b))
for v_ in range(7):
    for m_c, wt in ((dry, False), (wetc, True)): q = m_c & (k == v_); tl = rw.cobbles(v_ + 10 * wt, 240 if not wt else 130, wet=wt, lo=.018 if not wt else .032, hi=.105 if v_ < 5 else .15); P.add('stone', tl[0], tl[1], None, tl[3], tl[4], lean0(place(a[q], yc_[q] - .008, b[q], r.random(q.sum()) * 6.28, 1.), a[q], b[q]))
for v_ in range(4): q = on & (l_ < 4.4) & (w_ < 3) & (k % 4 == v_); tl = pl.pebble_tile(300 + v_, 900, W=1.2, L=1.2, lo=.006, hi=.034, big=4); P.add('stone', tl[0], tl[1], None, np.asarray(tl[3]) * .85, tl[4], lean0(place(a[q], yc_[q] + .003, b[q], r.random(q.sum()) * 6.28, 1.), a[q], b[q]))
say(int(dry.sum() + wetc.sum()), 'square metres of cobbles')


def stream(X, Z):
    """Everything the water needs to know at these places."""
    T_ = at(Tg, X, Z); B = np.zeros(X.shape); K = np.zeros(X.shape); U = at(Ug, X, Z); V = at(Vg, X, Z); BU, BV = at(Ug, bx, bz), at(Vg, bx, bz); tr_ = cKDTree(np.c_[bx, bz]); pt = np.c_[X.ravel(), Z.ravel()]; d_, i_ = tr_.query(pt, k=4, distance_upper_bound=4.5); d_, i_ = d_.reshape(*X.shape, 4), np.minimum(i_.reshape(*X.shape, 4), 949)
    for q in range(4): s = bs[i_[..., q]]; near_ = d_[..., q] < 4.4; a_, c_ = (U - BU[i_[..., q]]) / s, (V - BV[i_[..., q]]) / s; sp = .25 + .9 * at(Tg, bx, bz)[i_[..., q]]; bu = np.exp(-((a_ + 1.15) / .55) ** 2 - (c_ / 1.0) ** 2) * .16 - np.exp(-((a_ - 1.4) / .8) ** 2 - (c_ / .9) ** 2) * .14; arm = np.exp(-((np.abs(c_) - .75 - .33 * np.maximum(a_, 0)) / .28) ** 2) * np.clip(a_ + .6, 0, 1) * np.exp(-np.maximum(a_, 0) / 3.2); B += np.where(near_, (bu + .075 * arm) * s * sp, 0); K += np.where(near_, (.75 * arm + .9 * np.exp(-((a_ - 1.3) / .9) ** 2 - (c_ / .75) ** 2)) * np.clip(sp - .22, 0, 1), 0)
    return np.stack([X, Z, at(np.where(lev > -900, lev, 0), X, Z), U, V, T_, B, np.minimum(K, 1.2)])


g1_ = lambda s, m_c: (lambda i_, j_: np.meshgrid(np.arange(gx[0, j_.min()] - 1, gx[0, j_.max()] + 1, s), np.arange(gz[i_.min(), 0] - 1, gz[i_.max(), 0] + 1, s)))(*np.nonzero(m_c)); wide = cv2.dilate(river.astype('u1'), np.ones((3, 3), 'u1')).astype('f4'); lv_ = np.where(lev > -900, lev, 0)
WS = .20 if FAST else .11; X, Z = g1_(WS, fine_w); ok = (at(wide, X, Z) > .5) & (at(nd.binary_dilation(fine_w, iterations=2).astype('f4'), X, Z) > .5); WG = np.zeros((8, *X.shape)); WG[:, ok] = stream(X[ok], Z[ok]); WG[0], WG[1] = X, Z
X, Z = g1_(.6, river & (dP < 420)); Kc = (at(wide, X, Z) > .5) & (at(nd.binary_erosion(fine_w, iterations=1).astype('f4'), X, Z) < .5); c = Kc[:-1, :-1] & Kc[1:, :-1] & Kc[:-1, 1:] & Kc[1:, 1:]; Y = at(lv_, X, Z) - .02 + rw.surface(0., at(Ug, X, Z), at(Vg, X, Z), at(Tg, X, Z), 0.); gy, gx_ = np.gradient(Y, .6); k = np.arange(X.size).reshape(X.shape); q = [k[:-1, :-1][c], k[:-1, 1:][c], k[1:, 1:][c], k[1:, :-1][c]]; P.add('water', np.stack([X, Y, Z], -1), np.stack([-gx_, np.ones_like(Y), -gy], -1), None, (1, 1, 1), np.concatenate([np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)]))
fp = .10; X, Z = g1_(fp, fine_w); X, Z = X.ravel(), Z.ravel(); q = at(fine_w.astype('f4'), X, Z) > .6; X, Z = X[q], Z[q]; pre = stream(X, Z); q = 1.25 * pre[5] + 1.5 * pre[7] > .30; X, Z = X[q], Z[q]; o9 = np.array([(a_, b_) for b_ in (0, 1, 2) for a_ in (0, 1, 2)]) * fp / 2; X9, Z9 = (X[:, None] + o9[None, :, 0]).ravel(), (Z[:, None] + o9[None, :, 1]).ravel(); FG = stream(X9, Z9).T
ok_w = ok; np.savez('water.npz', wg=WG.astype('f4'), wk=ok, ws=WS, fg=FG.astype('f4'), names=np.array(P.names, dtype=object)); say('water', int(ok.sum()), 'points,', len(X), 'patches that can turn white')

# ---- trees where the scan found them
thin('blade', .38, rough=.60, sway=.055); thin('leaf', .46, rough=.60, sway=.0045); thin('dry', .22, rough=.95); thin('needle', .12, rough=.92, sway=.0025); [thin(f'leaf{q_}', .46, rough=.60, sway=.0045, fall=-float(q_)) for q_ in range(1, 9)]; P.mat('wood', rough=.85, sway=.0045); a_, h_ = pl.bark_aspen(); P.mat('aspen', rough=.72, sway=.0045, albedo=srgb(a_), normal=pl.normal_of(h_, .9)); a_, h_ = pl.bark_rough(); P.mat('rough', rough=.92, sway=.0045, albedo=srgb(a_), normal=pl.normal_of(h_, .55))
x, z, t = T[:, 0], T[:, 1], T[:, 2]; d, _ = KT.query(np.c_[x, z]); ok = (d > np.where(t > 4, 2.2, 2.4)) & (t > .9) & (at(river.astype('f4'), x, z) < .5) & (np.hypot(x - 20, z + 40) < 640); T, d = T[ok], d[ok]; x, z, t, nl = T[:, 0], T[:, 1], T[:, 2], T[:, 3] > 0; u = np.random.default_rng(3).random((len(T), 6)); de = np.min(np.hypot(x[:, None] - eyes[:, 0], z[:, None] - eyes[:, 1]), 1)
kind = np.where(nl, 1, np.where(t > 6.5, np.where(u[:, 0] < .52, 2, 0), 3)); lod = np.where(de < (17 if not FAST else 9), 0, np.where(de < 70, 1, 2)); lod = np.where((kind == 1), np.where(de < 34, 0, 1), lod); y = np.where(de < 26, top(x, z)[0], ground(x, z)) - .06
MIX = [(6, 4, .8, .3, .2), (2, 6, .3, 2.6, .1), (3, 1, 4.5, .1, .9), (5, 5, .6, .8, .1), (.8, 2, .2, 8, .1)]; WB = np.array([.50, .48, .40]), np.array([.20, .165, .13]); cnt = {}


def put(kd, L, var, sel, H0, parts, mats, ratio):
    """One object per part and tree."""
    if not sel.any(): return
    k = t[sel] / H0; w = k * ratio[sel]; M = place(x[sel], y[sel], z[sel], u[sel, 3] * 6.28, w, k, w)
    for p, m in zip(parts, mats):
        if m[0] == 'leaf' and L == 0:  # eight groups of leaves, each moving on its own
            g_ = np.random.default_rng(int(H0 * 10) + var).integers(0, 8, len(p[0]) // 6); f_ = g_[p[-1][:, 0] // 6]
            for q_ in range(8): P.add(f'leaf{q_ + 1}', p[0], p[1], None, p[3], p[-1][f_ == q_], M)
            continue
        P.add(m[0], p[0], p[1], p[2] if m[0] in ('aspen', 'rough') else None, m[1] if m[1] is not None else p[3], p[-1], M)
    cnt[(kd, L)] = cnt.get((kd, L), 0) + int(sel.sum())


def scaled(tr, su, sv): return (tr[0], tr[1], tr[2] * [su, sv], tr[3], tr[4])


for kd in (0, 2):
    asp = kd == 2; Hs = (11., 15.5, 21.) if asp else (12., 17., 23.)
    for L in range(3):
        for hi, H in enumerate(Hs):
            for var in range(2 if L == 0 else 5):
                size_ok = np.argmin(np.abs(np.log(t[:, None] / np.array(Hs)[None])), 1) == hi; mixv = (u[:, 2] * 5).astype(int); sel = (kind == kd) & (lod == L) & size_ok & ((mixv % 2 if L == 0 else mixv) == var)
                if not sel.any(): continue
                R0 = (.105 * H + .75) if asp else (.150 * H + .95); sd = kd * 100 + hi * 10 + var; mx = MIX[(var * 3 + hi) % 4 if L == 0 else var]
                if L == 0: b = pl.broad(sd, H, R0, asp, per=int(10 + H * .55), prim=int(40 + H * 1.3), size=.055, mix=mx)
                elif L == 1: b = pl.broad(sd, H, R0, asp, per=int(21000 * (R0 / 2.4) ** 1.7), size=.074, prim=44, quad=True, mix=mx)
                else: b = pl.broad(sd, H, R0, asp, per=6500, size=.125, prim=26, quad=True, mix=mx)
                circ = 1. if asp else 2.; mats = [('aspen' if asp else 'rough', None), ('wood', WB[0] if asp else WB[1]), ('leaf', None)]; put(kd, L, var, sel, H, [scaled(b[0], circ, .46 if asp else .8), b[1], b[2]], mats, .85 + .3 * u[:, 1])
for L in range(2):
    for var in range(2 if L == 0 else 4):
        sel = (kind == 1) & (np.minimum(lod, 1) == L) & ((u[:, 2] * (2 if L == 0 else 4)).astype(int) == var)
        if sel.any(): b = pl.spruce(var + 1, 11., 2.1, L == 0); put(1, L, var, sel, 11., b, [('wood', (.13, .095, .07)), ('wood', (.12, .09, .065)), ('needle', None)], (.85 + .35 * u[:, 1]) * (1 + 1.0 * np.clip((6 - t) / 5, 0, 1)))
BU = [[(.62, .40, .055), (.66, .50, .08), (.40, .36, .08)], [(.50, .085, .045), (.42, .12, .05), (.56, .20, .05)], [(.52, .30, .06), (.44, .22, .05), (.38, .32, .09)], [(.36, .34, .085), (.50, .44, .10), (.30, .30, .08)]]
for L in range(3):
    for var in range(4):
      for lo, hi, H in ((0, 2.6, 1.8), (2.6, 9, 4.2)):
        sel = (kind == 3) & (lod == L) & ((u[:, 2] * 4).astype(int) == var) & (t > lo) & (t <= hi)
        if sel.any(): b = pl.shrub(var + 1, H, H * .55, BU[var], m=int((26000, 9000, 2600)[L] * (H / 3) ** 1.3), stems=int(22 + 7 * H), size=(.045, .070, .12)[L], shape='willow' if var in (0, 3) else 'oval', quad=L > 0); put(3, L, var, sel, H, b, [('wood', (.22, .12, .085) if var == 1 else (.19, .155, .12)), ('leaf', None)], .8 + .4 * u[:, 1])
r = np.random.default_rng(77); ii, jj = np.nonzero((bank > 2.6) & (bank < 6.5) & (dP < 40) & (np.abs(G - lev) < 4) & (lev > -900)); q = r.choice(len(ii), 1150, replace=False); a, b = gx[0, jj[q]], gz[ii[q], 0]; q = (KT.query(np.c_[a, b])[0] > 4.5) & (nd.map_coordinates(nd.gaussian_filter(r.normal(size=(n, n)), 9) * 32, [(b + R) / px, (a + R) / px], order=1) > -.1); a, b = a[q], b[q]; k = r.integers(0, 4, len(a))
for v_ in range(4): q = k == v_; H = (1.5, 2.0, 1.2, 1.7)[v_]; bu = pl.shrub(60 + v_, H, H * .62, [BU[0], BU[1], BU[2], [(.52, .46, .09), (.44, .44, .12), (.60, .46, .07)]][v_], m=11000, size=(.052, .042, .042, .055)[v_], shape=('willow', 'oval', 'oval', 'willow')[v_], stems=40); M = place(a[q], ground(a[q], b[q]) - .06, b[q], r.random(q.sum()) * 6.28, r.uniform(.65, 1.3, q.sum())); P.add('wood', *bu[0][:2], None, (.30, .10, .07) if v_ == 1 else (.24, .18, .12), bu[0][3], M); P.add('leaf', bu[1][0], bu[1][1], None, bu[1][3], bu[1][4], M)
say('trees', cnt, len(a), 'willows')
# scrub on the open slopes, where the aerial photograph is darker than its surroundings
r = np.random.default_rng(31); N2 = 1400; cl = cv2.resize(col, (N2, N2), interpolation=cv2.INTER_AREA).mean(-1); dk = np.clip((nd.gaussian_filter(cl, 9) / np.maximum(nd.gaussian_filter(cl, 1.), .01) - .98) * 4, 0, 1); a, b = r.uniform(-420, 480, 60000), r.uniform(-480, 360, 60000); sy_, sx_ = np.gradient(nd.gaussian_filter(G, 2), px); stp = np.clip((np.hypot(sx_, sy_) - .28) * 4, 0, 1); q = (r.random(60000) < .06 + .8 * at(dk, a, b, R, 1.) + .55 * at(stp, a, b) * (KT.query(np.c_[a, b])[0] < 240)) & (KT.query(np.c_[a, b])[0] > 16) & (at(river.astype('f4'), a, b) < .05) & (at(bank.astype('f4'), a, b) > 3); a, b = a[q][:17000], b[q][:17000]; k = r.integers(0, 6, len(a)); near_ = np.min(np.hypot(a[:, None] - eyes[:, 0], b[:, None] - eyes[:, 1]), 1) < 75
SG = [[(.30, .33, .21), (.36, .38, .26), (.42, .38, .20)], [(.52, .36, .12), (.44, .28, .10), (.36, .30, .12)], [(.26, .30, .13), (.33, .34, .17)]]
for v_ in range(6):
    for L in (1, 2):
        q = (k == v_) & (near_ == (L == 1)); bu = pl.shrub(40 + v_, .75 if v_ % 3 != 1 else 1.3, .62 if v_ % 3 != 1 else .85, SG[v_ % 3], m=5200 if L == 1 else 1300, size=.030 if L == 1 else .062, shape='willow', stems=34, quad=True)
        if q.any(): M = place(a[q], ground(a[q], b[q]) - .06, b[q], r.random(q.sum()) * 6.28, r.uniform(.6, 1.7, q.sum()) * np.where(r.random(q.sum()) < .28, 2.1, 1.), None); [P.add(m[0], p_[0], p_[1], None, m[1] if m[1] is not None else p_[3], p_[-1], M) for p_, m in zip(bu, [('wood', (.17, .14, .11)), ('leaf', None)])]
say(len(a), 'scrub'); a, b = r.uniform(-330, 420, 60000), r.uniform(-400, 330, 60000); d_ = KT.query(np.c_[a, b])[0]; q = (d_ > 21) & (d_ < 230) & (at(river.astype('f4'), a, b) < .05) & (at(bank.astype('f4'), a, b) > 3) & (r.random(60000) < .15 + .85 * at(stp, a, b)); a, b = a[q][:21000], b[q][:21000]; k = r.integers(0, 6, len(a))
for v_ in range(6):
    m = 420; W_f = 2.6; c0 = r.uniform(-W_f / 2, W_f / 2, (m, 2)); c0 = c0[r.integers(0, 26, m)] + r.normal(size=(m, 2)) * .10; bl_ = pl.blades(r, np.c_[c0[:, 0], np.zeros(m), c0[:, 1]], r.uniform(.14, .48, m), r.normal(size=(m, 2)) * .13, r.uniform(.006, .014, m), np.array([(.66, .54, .32), (.58, .50, .30), (.40, .42, .20)])[r.integers(0, 3, m)] * r.uniform(.65, 1.1, (m, 1))); q = k == v_; P.add('blade', bl_[0], bl_[1], None, bl_[3], bl_[4], lean0(place(a[q], ground(a[q], b[q]) - .03, b[q], r.random(q.sum()) * 6.28, r.uniform(.8, 1.5, q.sum())), a[q], b[q], 1.))
say(len(a), 'clumps on the slopes')
exec(open('slopes.py').read())

# ---- the forest floor beside the path: grass by the square metre, leaves, sticks, loose stones
ST = 1.12; a, b = np.meshgrid(np.arange(Cf[:, 0].min() - 24, Cf[:, 0].max() + 24, ST), np.arange(Cf[:, 2].min() - 24, Cf[:, 2].max() + 24, ST)); r = np.random.default_rng(21); a, b = a.ravel(), b.ravel(); a, b = a + r.uniform(-.25, .25, a.size), b + r.uniform(-.25, .25, a.size); yy, dd, ss = top(a, b); q = (ss > S0 - 6) & (ss < S1 + 30) & (dd < 22) & (at(river.astype('f4'), a, b) < .05) & (at(stone, a, b) < .5); a, b, yy, dd = a[q], b[q], yy[q], dd[q]
pat = nd.gaussian_filter(np.random.default_rng(12).normal(size=(1400, 1400)), 2.2); pat /= pat.std(); f = pat[(b + R).astype(int), (a + R).astype(int)]; li = at(lit, a, b, R, 1.); tall = np.clip(.42 + .10 * dd + .22 * f - .20 * li, .30, 1.35); g_on = (dd > HW + .30) & (r.random(len(a)) < np.clip(1.05 - .38 * li * (f < .4), .3, 1)); cls = np.clip((tall * 3.2).astype(int), 0, 3); V = 5
for c in range(4):
    for v_ in range(V):
        q = g_on & (cls == c) & (r.integers(0, V, len(a)) == v_)
        if q.any(): tl = pl.grass_tile(c * 10 + v_, (1500, 2100, 2300, 2300)[c] // (2 if FAST else 1), (.11, .20, .32, .46)[c], (1.0, .72, .46, .30)[c], W=1.34, seeds=(.01, .05, .12, .16)[c]); P.add('blade', tl[0], tl[1], None, tl[3], tl[4], lean(place(a[q], yy[q] - .012, b[q], r.random(q.sum()) * 6.28, 1., r.uniform(.8, 1.2, q.sum())), a[q], b[q]))
q0 = ~g_on & (dd > HW + .30); kk = r.integers(0, 4, len(a))  # thin growth and stones where the ground stays open
for v_ in range(4):
    q = q0 & (kk == v_); tl = pl.grass_tile(60 + v_, 420, .13, .45, W=1.4, seeds=.06); P.add('blade', tl[0], tl[1], None, tl[3], tl[4], lean(place(a[q], yy[q] - .01, b[q], r.random(q.sum()) * 6.28, 1., r.uniform(.6, 1.3, q.sum())), a[q], b[q])); q = (dd > HW + .5) & (kk == v_) & (r.random(len(a)) < .5); tl = pl.pebble_tile(70 + v_, 90, W=1.2, L=1.2, lo=.006, hi=.030, big=2); P.add('wood', tl[0], tl[1], None, np.asarray(tl[3]) * .8, tl[4], lean(place(a[q], yy[q], b[q], r.random(q.sum()) * 6.28, 1.), a[q], b[q], .3))
# short sward hugging the gravel
qe = np.arange(S0, S1 + 25, .55); 
for sd in (-1, 1):
    o = np.array([along(s, 0, sd * (HW + .28 + .16 * r.random())) for s in qe]); yy2 = top(o[:, 0], o[:, 2])[0]; m = r.integers(0, 4, len(o))
    for v_ in range(4): q = m == v_; tl = pl.grass_tile(80 + v_, 520, .085, .9, W=.62, seeds=0.); P.add('blade', tl[0], tl[1], None, tl[3], tl[4], lean(place(o[q, 0], yy2[q] - .008, o[q, 2], r.random(q.sum()) * 6.28, 1., r.uniform(.6, 1.5, q.sum())), o[q, 0], o[q, 2], .2))
for lv, m in enumerate((26, 90, 230)):  # fallen leaves: a few on the gravel, drifts beside it
    want = np.where(dd < HW - .35, li * .45, np.where(dd < HW + .8, .45 + li * 1.3, li * 1.5)) + r.normal(size=len(a)) * .18; lvl = np.clip((want * 2.2).astype(int), 0, 2); lvl = np.where(want < .10, -1, lvl)
    for v_ in range(5):
        q = (lvl == lv) & (r.integers(0, 5, len(a)) == v_)
        if q.any(): tl = pl.litter_tile(lv * 10 + v_, m, W=1.25, size=.055, twigs=(1, 5, 9)[lv]); P.add('dry', tl[0], tl[1], None, tl[3], tl[4], lean(place(a[q], yy[q] + .004, b[q], r.random(q.sum()) * 6.28, 1.), a[q], b[q], .3))
for lane, m in ((-1.38, 1100), (-.98, 620), (-.58, 260), (-.12, 520), (.12, 520), (.58, 260), (.98, 620), (1.38, 1100), (-1.75, 420), (1.75, 420)):
    o = np.array([along(s, 0, lane + .06 * r.normal()) for s in np.arange(S0, S1, 1.)]); hd = np.array([np.arctan2(*(np.subtract(along(s + .5, 0), along(s - .5, 0))[[0, 2]] * [-1, 1])) for s in np.arange(S0, S1, 1.)]); k = r.integers(0, 3, len(o)); yy2 = top(o[:, 0], o[:, 2])[0]
    for v_ in range(3): q = k == v_; tl = pl.pebble_tile(int(abs(lane) * 100) + v_ * 7 + (lane > 0), m, W=.52, L=1.08, big=max(1, m // 160)); P.add('wood', tl[0], tl[1], None, tl[3], tl[4], lean(place(o[q, 0], yy2[q], o[q, 2], hd[q], 1.), o[q, 0], o[q, 2], .25))
exec(part('def spread(', "nl_ = []").replace('lean(', 'lean0(').replace("P.add('leaf'", "P.add('blade'").replace("spread(60, 4.0, 4.2, 23, 80)", "spread(60, 4.0, 4.2, 26, 90)"))if False else None
thin('fall', .46, rough=.6, fall=1.)  # leaves on their way down
for v_ in range(4):
    lp, ln_, li_, _ = pl.leaves(np.zeros((1, 3)) - [0, 0, .026], np.array([[0., 0, 1]]), .056, r, 'aspen', fold=.2, curl=.25); s_f = np.r_[r.uniform(148, 246, 55), r.uniform(300, 640, 120)]; o = np.array([along(q_, 0, r.normal() * 4.2) for q_ in s_f]); P.add('fall', lp, ln_, None, np.array([(.86, .62, .03), (.84, .50, .025), (.88, .70, .06), (.62, .54, .07)][v_]), li_, place(o[:, 0], top(o[:, 0], o[:, 2])[0], o[:, 2], 0., 1.))
say('ground cover', len(a), 'tiles')
P.inst, n_obj = 0, P.inst; rw.write('water.bin', dict(wg=WG, wk=ok_w, ws=WS, fg=FG), 0., P.names); P.save('trail.bin'); print(n_obj, 'objects; ', 'unique vertices', sum(struct_nv for struct_nv in [int.from_bytes(m[4:8], 'little') for m in P.meshes]) / 1e6, 'M'); by = {}
for m in P.meshes: k = [n for n, i in P.names.items() if i == int.from_bytes(m[:4], 'little')][0]; k = k[:1] if k[1:].isdigit() else k; by[k] = by.get(k, 0) + int.from_bytes(m[4:8], 'little')
print({k: round(v / 1e6, 2) for k, v in by.items()})
sun, _ = sky.make('sky.hdr', AZ, EL, cirrus=.30, strength=6.0); print('sun', sun)
import struct
def save_views(path, cams):
    b = struct.pack('<6fI', AZ, EL, float(sun.max()), *(sun / sun.max()), len(cams))
    for e, t_, fv, fo, fs, *z in cams: e2, t2 = z if z else (e, t_); b += struct.pack('<15f', e[0], e[1], -e[2], t_[0], t_[1], -t_[2], fv, fo, fs, e2[0], e2[1], -e2[2], t2[0], t2[1], -t2[2])
    open(path, 'wb').write(b)
save_views('views.bin', cams)
FPS = 24; sm = lambda a, w: nd.gaussian_filter1d(a, w, axis=0, mode='nearest'); film = []; pick_ = lambda A, f: A[int(round((f + 1) * 4))]  # two shots, ten seconds each
for V0, V1, off, aim_, lift in ((24., 76., -.35, -3.6, .15), (153., 207., .42, .10, .75)):
    N_F = 240; tt = np.linspace(-1, N_F + 1, (N_F + 2) * 4 + 1); prog = V0 + (V1 - V0) * tt / N_F; sec = tt / FPS
    ey = np.array([along(s_1, 0, off + .22 * np.sin(s_1 / 11.)) for s_1 in prog]); am = np.array([along(s_1 + 15, 0, aim_) for s_1 in prog]); ey, am = sm(ey, 26), sm(am, 40); ey[:, 1] += 1.52 + .010 * np.sin(sec * 2 * np.pi * 1.35) + .008 * np.sin(sec * 2 * np.pi * .43 + 1); am[:, 1] = ey[:, 1] * .5 + am[:, 1] * .5 + (.76 + .87) * .5 + lift * np.sin(np.clip(sec / 10, 0, 1) * np.pi) ** 2 + .035 * np.sin(sec * 2 * np.pi * .9) + .03 * np.sin(sec * 2 * np.pi * .37 + 2); am[:, [0, 2]] += np.stack([.05 * np.sin(sec * 3.1), .05 * np.sin(sec * 2.3 + 1)], 1)
    film += [(pick_(ey, f), pick_(am, f), 32., 13., 5.6, pick_(ey, f + .5), pick_(am, f + .5)) for f in range(N_F)]
save_views('film.bin', film); import json; json.dump(P.names, open('names.json', 'w')); np.savez('ride.npz', C=C, side=side, sun=sun, S0=S0, S1=S1); say('done')
