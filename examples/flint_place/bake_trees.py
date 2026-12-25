"""Step 2c: seven kinds of tree, each as a light near shape and as eight photographs from around it. python bake_trees.py PLACE
Uses Flint's plant builders. -> web/trees_near.bin, web/tree_color.webp, web/tree_shape.webp, web/leaves.webp"""
import sys, json, struct, zlib, numpy as np, cv2
import plants as pl
P = sys.argv[1]; OUT = f'{P}/web/'; unit = pl.unit; r = np.random.default_rng(5); TW, TH, NV = 384, 512, 8
GOLD, AMB, MIXC = (6, 4, .6, .3, .2), (2, 6, 1.2, 1.2, .3), (3, 3, 1.5, 2.6, .5)


def shape(k):
    """trunk and wood (pos, nrm, uv, idx), leaves (pos, nrm, _, col, idx), height, wood colour, how many cards near"""
    if k in (0, 1):  # two sets of whorls in one crown, so that no gaps show
        a, b = pl.spruce(k + 1, 12., (2.1, 2.6)[k], False), pl.spruce(k + 21, 11.9, (1.9, 2.4)[k], False); two = lambda x, y: tuple(None if x[q] is None else np.concatenate([x[q], y[q]]) for q in range(len(x) - 1)) + (np.concatenate([np.asarray(x[-1]), np.asarray(y[-1]) + len(x[0])]),); w, l = two(a[1], b[1]), two(a[2], b[2]); return a[0], w, l, 12., (.15, .11, .08), 6800
    if k == 2: b = pl.broad(21, 12., 1.95, True, per=30000, size=.07, prim=44, quad=True, mix=GOLD); return b[0], b[1], b[2], 12., (.56, .54, .46), 2900
    if k == 3: b = pl.broad(22, 12., 2.2, True, per=30000, size=.07, prim=44, quad=True, mix=AMB); return b[0], b[1], b[2], 12., (.56, .54, .46), 2900
    if k == 4: b = pl.broad(31, 16., 3.6, False, per=46000, size=.085, prim=40, quad=True, mix=MIXC); return b[0], b[1], b[2], 16., (.23, .19, .15), 3600
    T = [[(.50, .085, .045), (.42, .12, .05), (.56, .20, .05)], [(.62, .42, .08), (.56, .48, .11), (.42, .38, .10)]][k - 5]; b = pl.shrub(k, 2.6, 1.5, T, m=9000, size=.06, stems=26, quad=True, shape='oval'); return None, b[0], b[1], 2.6, (.22, .16, .12), 1300


def splat(parts, H, az, w=TW, h=TH, ss=2):
    """One orthographic view: colour, coverage, normal and depth by points on every triangle."""
    c, s = np.cos(az), np.sin(az); Wm = H * w / h * 1.02; col, nr, pos = [], [], []
    for p, n, cc, idx in parts:
        idx = np.asarray(idx).astype(int)
        a = [p[idx[:, q]] for q in range(3)]; area = np.linalg.norm(np.cross(a[1] - a[0], a[2] - a[0]), axis=1) / 2; px = (H * 1.02 / (h * ss)) ** 2; m = np.clip(np.ceil(area / px * 1.5), 1, 60).astype(int); t = np.repeat(np.arange(len(idx)), m); u, v = r.random(len(t)), r.random(len(t)); f = u + v > 1; u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v); w0 = 1 - u - v; g = lambda A: A[idx[t, 0]] * w0[:, None] + A[idx[t, 1]] * u[:, None] + A[idx[t, 2]] * v[:, None]; pos.append(g(p)); nr.append(g(n)); col.append(g(cc))
    p, n, cc = np.concatenate(pos), np.concatenate(nr), np.concatenate(col); x = p[:, 0] * c + p[:, 2] * s; z = -p[:, 0] * s + p[:, 2] * c; nx, nz = n[:, 0] * c + n[:, 2] * s, -n[:, 0] * s + n[:, 2] * c; I = ((x / Wm + .5) * w * ss).astype(int); J = ((1 - p[:, 1] / (H * 1.02)) * h * ss).astype(int); ok = (I >= 0) & (I < w * ss) & (J >= 0) & (J < h * ss); q = J[ok] * w * ss + I[ok]; o = np.argsort(z[ok], kind='stable'); q = q[o]; A = np.zeros((h * ss * w * ss, 8), 'f4'); fl = np.where(nz[ok] < 0, -1, 1)[:, None]; A[q] = np.c_[cc[ok], np.stack([nx, n[:, 1], nz], 1)[ok] * fl, z[ok], np.ones(ok.sum())][o]; A = A.reshape(h * ss, w * ss, 8); B = cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA); return B


colr = np.zeros((TH * 7, TW * NV, 4), 'u1'); shp = np.zeros((TH * 7, TW * NV, 3), 'u1') + 128; near = []; info = []
for k in range(7):
    tk, wd, lf, H, wc, cards = shape(k); parts = []; H = float(max(H * .8, lf[0][:, 1].max() * 1.01)); lp, ln, lc, li = lf[0], lf[1], lf[3], lf[4]
    if k < 5:  # give the crown its real outline: a spire for spruce, an egg for aspen, a dome for cottonwood
        y0, y1 = np.percentile(lp[:, 1], 1), lp[:, 1].max(); nb = 14; tb = np.clip((lp[:, 1] - y0) / (y1 - y0), 0, .9999); rr = np.hypot(lp[:, 0], lp[:, 2]); e = np.array([np.percentile(rr[(tb * nb).astype(int) == q], 93) if ((tb * nb).astype(int) == q).sum() > 20 else .1 for q in range(nb)]); mid = (np.arange(nb) + .5) / nb; want = (H * (.215, .185)[k] * ((1 - mid) ** .88 + .02) if k < 2 else H * (.20, .23, .33)[k - 2] * np.sqrt(np.clip(1 - ((mid - .40) / .66) ** 2, .03, 1))); fac = np.clip(want / np.maximum(e, .05), .3, 2.3)
        def fit(p_): p_ = p_.copy(); t_ = np.clip((p_[:, 1] - y0) / (y1 - y0), 0, 1); f_ = np.interp(t_, mid, fac); w_ = np.clip((p_[:, 1] - y0 * .4) / max(y0 * .6, .3), 0, 1); f_ = 1 + (f_ - 1) * w_; p_[:, 0] *= f_; p_[:, 2] *= f_; return p_
        lp = fit(lp); wd = (fit(wd[0]),) + tuple(wd[1:]); lc = lc * (np.array([1.02, .98, .66]) if k < 2 else np.array([1., .86, .62]))
    if k in (2, 3) and tk is not None: ax_ = tk[0].copy(); ax_[:, [0, 2]] *= 1.35; tk = (ax_,) + tuple(tk[1:])
    R = np.percentile(np.hypot(lp[:, 0], lp[:, 2]), 97)
    crown = lp.mean(0); d = lp - [0, np.median(lp[:, 1]), 0]; soft = unit(d * [1, .75, 1] / [R, H * .4, R] + [0, .25, 0]); ln2 = unit(ln * .45 + soft); dep = np.clip(np.sqrt((lp[:, 0] ** 2 + lp[:, 2] ** 2)) / R, 0, 1); ao = .52 + .48 * dep ** 1.2; ao *= .80 + .20 * np.clip(lp[:, 1] / H, 0, 1); lc2 = lc * ao[:, None]
    if tk is not None: parts.append((tk[0], tk[1], np.tile(np.array(wc), (len(tk[0]), 1)) * (.8 + .2 * r.random((len(tk[0]), 1))), tk[-1]))
    if k in (2, 3, 4) and tk is not None: fat = tk[0].copy(); fat[:, [0, 2]] *= 1.7; parts[0] = (fat, tk[1], np.tile(np.array(wc) * .72, (len(fat), 1)), tk[-1])
    parts += [(wd[0], wd[1], np.tile(np.array(wc) * .8, (len(wd[0]), 1)), wd[3]), (lp, ln2, lc2, li)]
    for v in range(NV):
        B = splat(parts, H, v / NV * 2 * np.pi); a = B[..., 7:8]; al = np.clip(a * 1.35, 0, 1); c_ = B[..., :3] / np.maximum(a, .02); n_ = B[..., 3:6] / np.maximum(a, .02); n_ = unit(n_ + 1e-5); f = c_.copy(); w_ = (a[..., 0] > .02).astype('f4')
        for s_ in (3, 7, 15, 31): bw = cv2.blur(w_, (s_, s_)); f = np.where((w_ < .5)[..., None] & (bw > .01)[..., None], cv2.blur(f * w_[..., None], (s_, s_)) / np.maximum(bw, .01)[..., None], f); w_ = np.maximum(w_, (bw > .01).astype('f4'))
        colr[k * TH:(k + 1) * TH, v * TW:(v + 1) * TW] = np.uint8(np.clip(np.dstack([np.clip(f[..., ::-1], 0, 1) ** (1 / 2.2), al]), 0, 1) * 255 + .5); shp[k * TH:(k + 1) * TH, v * TW:(v + 1) * TW] = np.uint8(np.clip(np.dstack([np.clip(B[..., 6] / np.maximum(a[..., 0], .02) / R * .5 + .5, 0, 1), n_[..., 1] * .5 + .5, n_[..., 0] * .5 + .5]), 0, 1) * 255 + .5)
    # near: bark tubes and a few thousand cards, each standing for a small spray of leaves
    q = lp.reshape(-1, 4, 3) if len(li) * 2 == len(lp) else lp.reshape(-1, 4, 3); m = len(q); pick = r.permutation(m)[:cards]; c0 = q.mean(1)[pick]; gr = np.sqrt(m / cards) * (1.05 if k > 1 else 1.0); ax = unit(q[pick, 2] - q[pick, 0]); wd_ = unit(q[pick, 3] - q[pick, 1]); L_ = np.linalg.norm(q[pick, 2] - q[pick, 0], axis=1); L_ = np.clip(L_ * gr * (.72 if k > 1 else .9), .16, (.56, .56, .50, .50, .66, .34, .34)[k])[:, None]; w2 = L_ * (.5 if k > 1 else .42)
    cp = np.stack([c0 - ax * L_ * .5 - wd_ * w2, c0 - ax * L_ * .5 + wd_ * w2, c0 + ax * L_ * .5 + wd_ * w2, c0 + ax * L_ * .5 - wd_ * w2], 1).reshape(-1, 3); cn = np.repeat(ln2.reshape(-1, 4, 3)[pick].mean(1), 4, 0); cc = np.repeat(lc2.reshape(-1, 4, 3)[pick].mean(1), 4, 0); sl = 1 + r.integers(0, 3, cards) if k > 1 else np.zeros(cards, int); u0 = np.repeat(sl, 4) * 64; uv = np.tile(np.array([[0, 0], [63, 0], [63, 255], [0, 255]]), (cards, 1)); uv[:, 0] += u0; I_ = np.arange(cards)[:, None] * 4; ci = np.concatenate([I_ + [0, 1, 2], I_ + [0, 2, 3]])
    tubesv = [(p_, n_, c_, np.asarray(i_).astype(int)) for p_, n_, c_, i_ in ([(tk[0], tk[1], parts[0][2], tk[-1])] if tk is not None else []) + parts[-2:-1]]; keep = []
    for p_, n_, c_, i_ in tubesv:  # thick wood only
        e = np.linalg.norm(p_[i_[:, 0]] - p_[i_[:, 1]], axis=1) + np.linalg.norm(p_[i_[:, 1]] - p_[i_[:, 2]], axis=1); i_ = i_[np.argsort(-e)[:(440 if len(p_) < 900 else 900)]]; us, iv = np.unique(i_, return_inverse=True); keep.append((p_[us], n_[us], c_[us], iv.reshape(-1, 3)))
    vv, ii, o = [], [], 0
    for p_, n_, c_, i_ in keep: q_ = np.zeros(len(p_), [('p', '<i2', 4), ('n', 'i1', 4), ('c', 'u1', 4)]); q_['p'][:, :3] = np.round(p_ / H * 16000); q_['n'][:, :3] = np.round(n_ * 127); q_['c'][:, :3] = np.clip(c_ ** (1 / 2.2) * 255, 0, 255); q_['c'][:, 3] = 255; vv.append(q_); ii.append(i_ + o); o += len(p_)
    q_ = np.zeros(len(cp), [('p', '<i2', 4), ('n', 'i1', 4), ('c', 'u1', 4)]); q_['p'][:, :3] = np.round(cp / H * 16000); q_['p'][:, 3] = uv[:, 0].astype(int) * 1; q_['n'][:, :3] = np.round(cn * 127); q_['n'][:, 3] = uv[:, 1] // 2; q_['c'][:, :3] = np.clip(np.clip(cc, 0, 1) ** (1 / 2.2) * 255, 0, 255); q_['c'][:, 3] = 0; vv.append(q_); ii.append(ci + o); Vv = np.concatenate(vv); Ii = np.concatenate([a_.ravel() for a_ in ii]).astype('<u4'); near.append((Vv, Ii)); info.append([len(Vv), len(Ii), float(R / H)]); print(k, 'near', len(Vv), len(Ii) // 3, 'crown', round(R / H, 2), flush=True)
# spray pictures: needles, then three sprays of leaves, 128 x 256 each
lt = np.zeros((256, 512, 2), 'u1'); S4 = 4
def paint(x, f): m = np.zeros((256 * S4, 128 * S4), 'u1'); g = np.zeros((256 * S4, 128 * S4), 'u1') + 128; f(m, g); lt[:, x:x + 128, 0] = cv2.resize(m, (128, 256), interpolation=cv2.INTER_AREA); lt[:, x:x + 128, 1] = cv2.resize(g, (128, 256), interpolation=cv2.INTER_AREA)
def needles(m, g):
    def finger(a, ang, L, lt_, w):  # one twig: a soft brush of short needles, a little curved
        n = int(L / 5.2)
        for k in range(n):
            f = k / n; an = ang + .28 * f * f * np.sign(np.cos(ang)); p = np.array(a) + np.array([np.cos(an), -np.sin(an)]) * L * f
            for sg in (-1, 1):
                b_ = an + sg * r.uniform(.55, 1.0); ln_ = w * r.uniform(.75, 1.15) * (1 - .35 * f); e = p + np.array([np.cos(b_), -np.sin(b_)]) * ln_; t = int(np.clip(lt_ + 46 * f + r.integers(-26, 30), 26, 240)); cv2.line(m, tuple(int(v) for v in p), tuple(int(v) for v in e), 255, 6, cv2.LINE_AA); cv2.line(g, tuple(int(v) for v in p), tuple(int(v) for v in e), t, 6, cv2.LINE_AA)
    for y in np.arange(70, 900, 74):
        for sg in (-1, 1): finger([256 + sg * 4, 1000 - y + r.uniform(-20, 20)], np.pi / 2 - sg * r.uniform(.72, 1.0), (188 * (1 - (y / 1000) ** 1.6) + 46) * r.uniform(.68, 1.08), int(r.integers(70, 120)), 27)
    finger([256, 1010], np.pi / 2, 950, 84, 30)
def spray(m, g):
    for _ in range(26):
        c = np.array([r.uniform(70, 442), r.uniform(70, 954)]); a = r.random() * 6.3; s = r.uniform(74, 112); o = pl.SHAPE['aspen'][:, ::1].copy(); o = (o - [0, .5]) * s * 1.5; t = np.linspace(0, 1, 8, endpoint=False)[:, None]; e = np.concatenate([o[i_] * (1 - t) + o[(i_ + 1) % 6] * t for i_ in range(6)]); e = np.stack([cv2.blur(np.r_[e[-6:, q], e[:, q], e[:6, q]].reshape(-1, 1).astype('f4'), (1, 7)).ravel()[6:-6] for q in (0, 1)], 1); rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); e = np.int32(e @ rot + c); tn = int(r.integers(90, 185)); cv2.fillPoly(m, [e], 255, cv2.LINE_AA); cv2.fillPoly(g, [e], tn, cv2.LINE_AA); v = np.array([[0, -s * .7], [0, s * .7]]) @ rot + c; cv2.line(g, tuple(int(q) for q in v[0]), tuple(int(q) for q in v[1]), min(255, tn + 26), 5, cv2.LINE_AA)
paint(0, needles); [paint(128 * q, spray) for q in (1, 2, 3)]
b = struct.pack('<I', 14); body = b''
for V_, I_ in near:
    for a in (V_, I_): raw = a.tobytes(); c = zlib.compress(raw, 9); b += struct.pack('<II', len(raw), len(c)); body += c
open(OUT + 'trees_near.bin', 'wb').write(b + body); json.dump(info, open(OUT + 'trees_near.json', 'w')); q_ = [cv2.IMWRITE_WEBP_QUALITY, 88]; cv2.imwrite(OUT + 'tree_color.webp', colr, q_); cv2.imwrite(OUT + 'tree_shape.webp', cv2.resize(shp, (1536, 1792), interpolation=cv2.INTER_AREA), q_); cv2.imwrite(OUT + 'leaves.webp', np.dstack([lt[..., 1], lt[..., 0], lt[..., 0]]), [cv2.IMWRITE_WEBP_QUALITY, 92]); al = colr[..., 3:] / 255.; cv2.imwrite('build/look/trees.jpg', np.uint8(colr[..., :3] * al + np.array([200, 170, 140]) * (1 - al))[:, :TW * 4]); print('near file', len(b + body) / 1e6, 'MB')
