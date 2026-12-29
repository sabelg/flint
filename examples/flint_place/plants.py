"""Trees, shrubs, grass, leaves and stones in metres. Every maker returns lists of (pos, nrm, uv, col, idx) parts."""
import numpy as np
import cv2
from scipy import ndimage as nd

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
UP = np.array([0., 1, 0])


def tubes(p, rad, k, v0=None, scale=1.):
    """Swept tubes. p (B, K, 3) centre lines, rad (B, K) radii, k sides. uv: around in turns, along in metres."""
    B, K = p.shape[:2]; t = unit(np.gradient(p, axis=1)); ref = np.where(np.abs(t[:, :1, 1:2]) < .8, UP, np.array([1., 0, 0])); s = unit(np.cross(t, ref)); u = np.cross(t, s)
    a = np.arange(k + 1) / k * 2 * np.pi; n = np.cos(a)[None, None, :, None] * s[:, :, None] + np.sin(a)[None, None, :, None] * u[:, :, None]; q = p[:, :, None] + n * rad[:, :, None, None]
    ln = np.concatenate([np.zeros((B, 1)), np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=-1), 1)], 1)
    uv = np.stack([np.broadcast_to(np.arange(k + 1) / k, (B, K, k + 1)), np.broadcast_to(ln[:, :, None] * scale, (B, K, k + 1))], -1)
    i = np.arange(B)[:, None, None] * K * (k + 1) + np.arange(K - 1)[None, :, None] * (k + 1) + np.arange(k)[None, None]; i = i.ravel()
    return q.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate([np.stack([i, i + 1, i + k + 2], 1), np.stack([i, i + k + 2, i + k + 1], 1)])


SHAPE = {  # leaf outlines: across, along
    'aspen': np.array([[0, 0], [-.46, .24], [-.40, .66], [0, 1.02], [.40, .66], [.46, .24]]),
    'willow': np.array([[0, 0], [-.17, .30], [-.14, .68], [0, 1.0], [.14, .68], [.17, .30]]),
    'oval': np.array([[0, 0], [-.30, .28], [-.30, .70], [0, 1.0], [.30, .70], [.30, .28]]),
}


def leaves(c, axis, size, r, shape='aspen', fold=.16, curl=.10, quad=False):
    """Folded, slightly curled leaves starting at c and pointing along axis."""
    m = len(c); axis = unit(axis); w = unit(np.cross(axis, r.normal(size=(m, 3)))); nn = np.cross(w, axis); o = SHAPE[shape]
    if quad: o = o[[0, 1, 3, 5]] * [1.25, 1] + [0, .0]; o[1:4:2, 1] = .46
    size = np.broadcast_to(size, m)[:, None, None]; f = fold * (.4 + 1.2 * r.random((m, 1, 1))); g = curl * r.normal(size=(m, 1, 1)) * 2
    p = c[:, None] + size * (w[:, None] * o[None, :, :1] + axis[:, None] * o[None, :, 1:] + nn[:, None] * (np.abs(o[None, :, :1]) * f * 2 - g * (o[None, :, 1:] - .5) ** 2 * 2))
    n = unit(nn[:, None] - w[:, None] * np.sign(o[None, :, :1]) * f * 1.3); k = len(o); i = np.arange(m)[:, None] * k
    tri = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]] if k == 6 else [[0, 1, 2], [0, 2, 3]]
    return p.reshape(-1, 3), n.reshape(-1, 3), np.concatenate([i + t for t in tri]), k


GOLDS = np.array([[.86, .62, .030], [.88, .70, .055], [.84, .47, .022], [.56, .56, .070], [.62, .36, .040]])  # reflected + transmitted


def leaf_colour(m, r, mix, tone=1.):
    q = r.choice(5, m, p=np.array(mix) / np.sum(mix)); c = GOLDS[q] * np.exp(r.normal(size=(m, 1)) * .13) * np.exp(r.normal(size=(m, 3)) * [.03, .06, .15]); return np.clip(c * tone, .004, .93)


def broad(seed, H, R, asp=True, per=12, size=.052, prim=52, quad=False, mix=(5, 4, 1.2, .6, .3), thin_wood=False, clear=None):
    """Aspen (asp) or cottonwood, H metres tall with crown radius R. Returns trunk, branches, leaves."""
    r = np.random.default_rng(seed); y0 = clear if clear else (.38 if asp else .27); ys = np.r_[-1.1 / H, 0, .12 / H, .3 / H, .6 / H, 1.1 / H, np.linspace(1.7 / H, .985, 26)]; K = len(ys); bend = np.cumsum(r.normal(size=(K, 2)) * np.sqrt(np.diff(ys, prepend=ys[0]))[:, None], 0) * (.021 if asp else .034) * H; bend -= bend[:1]; e_ = np.clip(ys * H / 3.2, 0, 1)[:, None]; bend = nd.gaussian_filter1d(bend, 1.6, axis=0, mode='nearest') * e_ * e_ * (3 - 2 * e_)
    P0 = np.stack([bend[:, 0], ys * H, bend[:, 1]], 1); r0 = (.0105 if asp else .0165) * H + .012; rt = r0 * np.clip(1 - ys, 0, 1) ** .85 + .010; rt = rt * (1 + .62 * np.exp(-np.maximum(ys, 0) * H / .20))
    trunk = tubes(P0[None], rt[None], 20 if not quad else 7)
    kk = 21 if not quad else 8; an = np.tile(np.arange(kk) / (kk - 1) * 2 * np.pi, K); hy = np.repeat(np.maximum(ys, 0) * H, kk); ph = r.random(3) * 6.3; lob = (np.sin(3 * an + ph[0]) + .7 * np.sin(5 * an + ph[1])) * .5; ax_ = np.repeat(P0, kk, 0); grow = 1 + lob * (.17 * np.exp(-hy / .22) + .025); trunk = (ax_ + (trunk[0] - ax_) * grow[:, None], trunk[1], trunk[2], trunk[3]); sm = .5 + .5 * np.sin(2 * an + ph[2]); tc = 1 - (.62 if asp else .25) * np.clip(np.exp(-hy / (.32 + .5 * sm)) * 1.25, 0, 1); trunk = (*trunk[:3], np.clip(tc, .1, 1)[:, None] * np.array([1., 1 - .02 * 1, 1 - .05]) , trunk[3])
    at = lambda y: np.stack([np.interp(y, ys, P0[:, k]) for k in range(3)], -1)
    # limbs
    f = (np.arange(prim) + r.random(prim)) / prim; h = y0 + (.965 - y0) * f ** .9; az = np.arange(prim) * 2.39996 + r.normal(size=prim) * .45
    prof = np.sin(np.pi * np.clip(f * .93 + .07, 0, 1) ** .72) ** .62; L = R * prof * r.uniform(.62, 1.15, prim) + .25; pit = np.radians(r.uniform(20, 48, prim) + 24 * f if asp else r.uniform(34, 62, prim) + 14 * f); u = np.stack([np.cos(az), 0 * az, np.sin(az)], 1)
    k = 7; s = np.linspace(0, 1, k)[None, :, None]; rise = np.tan(pit)[:, None, None] * (s * .55 + s ** 2 * .35 - (1 - f)[:, None, None] * .30 * s ** 2.5); wob = np.cumsum(r.normal(size=(prim, k, 3)), 1) * (.030 if asp else .050) * L[:, None, None]; wob -= wob[:, :1]
    A = at(h)[:, None] + L[:, None, None] * (u[:, None] * s + UP * rise) + wob; ra = (np.interp(h, ys, rt)[:, None] * .34 * (L / R)[:, None] ** .5 + .004) * (1 - .86 * s[..., 0]) + .003
    W = [tubes(A, ra, 6 if not quad else 4)]
    # side branches
    nb = 8; g = np.tile((np.arange(nb) + .5) / nb, prim) * .80 + .20 + r.normal(size=prim * nb) * .03; g = np.clip(g, .1, 1); pi = np.repeat(np.arange(prim), nb); x = g * (k - 1); i0 = np.minimum(x.astype(int), k - 2); fr = (x - i0)[:, None]
    o = A[pi, i0] * (1 - fr) + A[pi, i0 + 1] * fr; d0 = unit(A[pi, i0 + 1] - A[pi, i0]); d1 = unit(np.cross(d0, r.normal(size=d0.shape))); dr = unit(d0 * .75 + d1 * .95 + UP * .22); lb = L[pi] * .50 * (1.12 - g) + .28 * r.uniform(.7, 1.3, len(g)); s4 = np.linspace(0, 1, 4)[None, :, None]
    Bp = o[:, None] + lb[:, None, None] * (dr[:, None] * s4 + UP * (.10 * s4 ** 2)) + np.cumsum(r.normal(size=(len(g), 4, 3)), 1) * .05 * lb[:, None, None] * (s4 > 0); W.append(tubes(Bp, .0058 * (1 - .7 * s4[..., 0]) * np.sqrt(lb)[:, None] + .0016, 4 if not quad else 3))
    # twigs
    nt = 7; pj = np.repeat(np.arange(len(g)), nt); q = np.tile((np.arange(nt) + .7) / nt, len(g)) * 3; j0 = np.minimum(q.astype(int), 2); fr = (q - j0)[:, None]; o = Bp[pj, j0] * (1 - fr) + Bp[pj, j0 + 1] * fr; d0 = unit(Bp[pj, j0 + 1] - Bp[pj, j0]); dr = unit(d0 * .6 + unit(r.normal(size=d0.shape)) * .85 + UP * .12); lt = r.uniform(.14, .40, len(pj)) * (.8 + .06 * H / 2)
    Tp = o[:, None] + lt[:, None, None] * (dr[:, None] * np.linspace(0, 1, 3)[None, :, None]) + r.normal(size=(len(pj), 3, 3)) * .012 * np.array([0, 1, 1])[None, :, None]
    if not quad: W.append(tubes(Tp, np.array([.0022, .0016, .0009])[None].repeat(len(pj), 0), 3))
    # leaves hang from the twigs on thin stalks
    m = len(pj) * per if not quad else per; tw = np.repeat(np.arange(len(pj)), per) if not quad else r.integers(0, len(pj), m); e = r.random(m) ** .8; c = Tp[tw, 0] * (1 - e)[:, None] + Tp[tw, 2] * e[:, None]; side = unit(r.normal(size=(m, 3))); c = c + side * r.uniform(.008, .05, (m, 1)) - UP * r.uniform(0, .03, (m, 1))
    ax = side * .75 + dr[tw] * .25 - UP * r.uniform(.15, 1.1, (m, 1)); p, n, I, kv = leaves(c, ax, size * r.uniform(.72, 1.22, m), r, 'aspen', quad=quad); lim = r.normal(size=(prim, 1)) * .10
    col = leaf_colour(m, r, mix) * np.exp(lim[pi[pj[tw]]]); inner = np.clip(1 - np.hypot(c[:, 0], c[:, 2]) / (R * .6), 0, 1)[:, None]; col = col * (1 - .10 * inner) * np.array([1 - .0, 1, 1]); cut = max(1, 1)
    w = [np.concatenate([v[q] for v in W]) for q in range(3)]; off = np.cumsum([0] + [len(v[0]) for v in W[:-1]]); wi = np.concatenate([v[3] + o_ for v, o_ in zip(W, off)])
    return trunk, (w[0], w[1], w[2], wi), (p, n, None, np.repeat(np.clip(col, .004, .93), kv, 0), I)


def spruce(seed, H, R, fine=True):
    r = np.random.default_rng(seed); nw = int(H * (4.4 if fine else 4.4)) + 6; f = np.sort(r.random(nw) * .10 + np.linspace(0, .90, nw)); tr = tubes(np.array([[[0, -.1, 0], [0, H * .5, 0], [0, H * .985, 0]]]), np.array([[.012 * H + .02, .007 * H + .01, .006]]), 10 if fine else 5)
    pts, dirs, wide, tone = [], [], [], []; br = []
    for t in f:
        y = H * (.035 + .96 * t); L = R * (1 - t) ** .78 * r.uniform(.80, 1.12) + .10; k = int(r.integers(5, 8) if t < .8 else 4); a0 = r.random() * 6.3
        for b in range(k):
            a = a0 + 6.283 * (b + .3 * r.normal()) / k; l = L * r.uniform(.72, 1.15); u = np.array([np.cos(a), 0, np.sin(a)]); v = np.array([-u[2], 0, u[0]]); drop = .10 + .28 * (1 - t); q = np.linspace(0, 1, 5)[:, None]; line = np.array([0, y, 0]) + u * l * q + UP * l * (-drop * q + .55 * drop * q ** 2.4 + .12 * t * q); br.append((line, .006 + .010 * l / R))
            m = int(l / (.085 if fine else .10)) + 3; g = (np.arange(m) + r.random(m) * .5) / m; c = np.stack([np.interp(g, q[:, 0], line[:, z]) for z in range(3)], 1); fan = np.minimum(.42 * l * (1.05 - g) + .06, .55)
            for e in (-1, 1):
                kk = np.maximum(1, (fan / (.115 if fine else .15)).astype(int)); w = np.repeat(np.arange(m), kk); z = np.concatenate([np.arange(x) for x in kk]); dd = unit(u * .75 + v * e * .85 + UP * r.normal(size=(len(w), 1)) * .30); pts.append(c[w] + dd * (z * (.115 if fine else .15))[:, None] - UP * (.05 * (z * .1) ** 1.2)[:, None] + r.normal(size=(len(w), 3)) * [.012, .034, .012]); dirs.append(unit(dd + r.normal(size=(len(w), 3)) * .22 - UP * .10)); tone.append(np.c_[z / np.maximum(kk[w], 1), g[w], np.full(len(w), t)])
            pts.append(line[-1:] - u * .03); dirs.append(u[None]); tone.append(np.array([[1., 1, t]]))
    c, d, h = [np.concatenate(v) for v in (pts, dirs, tone)]; m = len(c); s = unit(np.cross(d, UP + r.normal(size=(m, 3)) * .25)); n = np.cross(s, d); n *= np.sign(n[:, 1:2] + 1e-6); ln = r.uniform(.095, .15, m) * (1 if fine else 1.9)
    base = np.array([.090, .135, .085]) if seed % 2 else np.array([.115, .165, .135]); col = base * (.70 + .55 * h[:, :1] + .25 * r.random((m, 1)))
    if fine:  # needles: six pairs of slim blades around each shoot
        nk = 8; e = np.tile(np.arange(nk), m); w = np.repeat(np.arange(m), nk); an = e * 2.4 + r.random(m * nk) * .8; rd = np.cos(an)[:, None] * s[w] + np.abs(np.sin(an))[:, None] * n[w] * .8; o = c[w] + d[w] * ((e / nk) * ln[w])[:, None]; tip = o + unit(rd + d[w] * .75) * r.uniform(.022, .034, (m * nk, 1)); sd = unit(np.cross(rd, d[w])) * .0042 + d[w] * .003
        p = np.stack([o - sd, o + sd, tip], 1).reshape(-1, 3); nn = np.repeat(unit(rd * .6 + n[w] * .8), 3, 0); cc = np.repeat(col[w] * r.uniform(.8, 1.2, (m * nk, 1)), 3, 0); I = np.arange(m * nk * 3).reshape(-1, 3)
    else:
        wd = .046; p = np.stack([c - d * .01, c + d * (ln * .5)[:, None] + s * wd, c + d * ln[:, None], c + d * (ln * .5)[:, None] - s * wd], 1).reshape(-1, 3); nn = np.repeat(unit(n + d * .3 + r.normal(size=(m, 3)) * .25), 4, 0); cc = np.repeat(col, 4, 0); i = np.arange(m)[:, None] * 4; I = np.concatenate([i + [0, 1, 2], i + [0, 2, 3]])
    bl = np.stack([x[0] for x in br]); bw = np.array([x[1] for x in br])[:, None] * np.array([[1, .8, .6, .4, .2]]); b = tubes(bl, bw, 4 if fine else 3)
    return tr, b, (p, nn, None, np.clip(cc, .004, 1), I)


def shrub(seed, H, R, tone, m=9000, size=.040, shape='oval', stems=26, quad=False):
    """Many-stemmed bush: willow, dogwood, chokecherry, oak."""
    r = np.random.default_rng(seed); a = r.random(stems) * 6.3; b = np.stack([np.cos(a), 0 * a, np.sin(a)], 1); out = r.uniform(.15, 1, stems) ** .7; k = 6; s = np.linspace(0, 1, k)[None, :, None]; h = H * (1.05 - .45 * out ** 2) * r.uniform(.75, 1.05, stems)
    A = b[:, None] * .10 * R + b[:, None] * (out * R)[:, None, None] * (.35 * s + .65 * s ** 2) + UP * h[:, None, None] * (s * 1.15 - .15 * s ** 2) + np.cumsum(r.normal(size=(stems, k, 3)), 1) * .025 * H * (s > 0); W = [tubes(A, (.004 + .0024 * H) * (1 - .8 * s[..., 0]).repeat(stems, 0) + .0015, 5 if not quad else 3)]
    nt = 14; pi = np.repeat(np.arange(stems), nt); g = np.tile((np.arange(nt) + .5) / nt, stems) * .78 + .22; x = g * (k - 1); i0 = np.minimum(x.astype(int), k - 2); fr = (x - i0)[:, None]; o = A[pi, i0] * (1 - fr) + A[pi, i0 + 1] * fr; dr = unit(unit(A[pi, i0 + 1] - A[pi, i0]) * .7 + unit(r.normal(size=o.shape)) * .8 + UP * .15); lt = (.42 * R * (1.15 - g) + .10) * r.uniform(.6, 1.2, len(g)); T = o[:, None] + dr[:, None] * lt[:, None, None] * np.linspace(0, 1, 4)[None, :, None] + r.normal(size=(len(g), 4, 3)) * .014 * np.array([0, 1, 1, 1])[None, :, None]; W.append(tubes(T, np.array([.0028, .0022, .0016, .0009])[None].repeat(len(g), 0), 3))
    tw = r.integers(0, len(g), m); e = r.random(m) * 3; j = np.minimum(e.astype(int), 2); e = (e - j)[:, None]; c = T[tw, j] * (1 - e) + T[tw, j + 1] * e; sd = unit(r.normal(size=(m, 3))); p, n, I, kv = leaves(c + sd * .008, sd * .8 + dr[tw] * .7 - UP * .2, size * r.uniform(.6, 1.25, m), r, shape, quad=quad)
    tone = np.atleast_2d(tone); col = tone[r.integers(0, len(tone), m)] * np.exp(r.normal(size=(m, 1)) * .22); w = [np.concatenate([v[q] for v in W]) for q in range(3)]; wi = np.concatenate([W[0][3], W[1][3] + len(W[0][0])])
    return (w[0], w[1], w[2], wi), (p, n, None, np.repeat(np.clip(col, .004, .93), kv, 0), I)


def blades(r, b, h, lean, width, col, bow=.5):
    """Curved grass blades, three segments each."""
    m = len(b); th = r.random(m) * 6.283; s = np.stack([np.cos(th), 0 * th, np.sin(th)], 1); d = np.c_[lean[:, 0], np.zeros(m), lean[:, 1]]; P = []; q = [0, .38, .74, 1.]
    for t, w in zip(q, (1., .85, .5, 0)):
        c = b + UP * (h * (t - bow * .28 * t ** 2.2 * np.minimum(np.linalg.norm(d, axis=1) / np.maximum(h, .01), 1.2)))[:, None] + d * t ** 1.8
        P += [c - s * (width * w)[:, None], c + s * (width * w)[:, None]] if w else [c]
    p = np.stack(P, 1); f = np.stack([-s[:, 2], np.full(m, .35), s[:, 0]], 1); i = np.arange(m)[:, None] * 7; I = np.concatenate([i + t for t in ([0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4], [4, 5, 6])]); shade = np.array([.55, .55, .85, .85, 1.0, 1.0, 1.05])[None, :, None]
    return p.reshape(-1, 3), np.repeat(unit(f), 7, 0), None, np.clip(col[:, None] * shade, .004, .95).reshape(-1, 3), I


def join(parts):
    """Merge (pos, nrm, uv, col, idx) parts."""
    o = np.cumsum([0] + [len(p[0]) for p in parts[:-1]]); return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), None, np.concatenate([p[3] for p in parts]), np.concatenate([p[4] + k for p, k in zip(parts, o)]))


def grass_tile(seed, m, tall, green, W=1.3, seeds=.12):
    r = np.random.default_rng(seed); tuft = 34; ce = r.uniform(-W / 2, W / 2, (tuft, 2)); ts = r.uniform(.55, 1.25, tuft); q = r.integers(0, tuft, m); loose = r.random(m) < .30; b2 = np.where(loose[:, None], r.uniform(-W / 2, W / 2, (m, 2)), ce[q] + r.normal(size=(m, 2)) * .045); b = np.c_[b2[:, 0], np.zeros(m), b2[:, 1]]
    h = tall * r.uniform(.35, 1.05, m) * np.where(loose, .55, ts[q]); out = (b2 - ce[q]) * np.where(loose, 0, 2.2)[:, None] + r.normal(size=(m, 2)) * .10 + r.normal(size=(1, 2)) * .05; g = np.clip(r.beta(1.2, 2.0, m) * green * 2.2, 0, 1)[:, None]; straw = np.array([.68, .565, .345]) * r.uniform(.65, 1.15, (m, 1)); gr = np.array([.20, .32, .080]) * r.uniform(.7, 1.25, (m, 1)); parts = [blades(r, b, h, out * h[:, None] * 2.2, r.uniform(.0016, .0036, m), straw * (1 - g) + gr * g)]
    k = int(m * seeds)  # seed heads
    if k:
        z = r.choice(m, k, replace=False); hh = h[z] * 1.35 + .06; o2 = out[z] * hh[:, None] * 1.5; tip = b[z] + np.c_[o2[:, 0], hh * .93, o2[:, 1]]; parts.append(blades(r, b[z], hh, o2, np.full(k, .0010), np.tile([.66, .50, .25], (k, 1)), .3)); e = 7; w = np.repeat(np.arange(k), e); c = tip[w] - UP * (np.tile(np.arange(e), k) * .013)[:, None] + r.normal(size=(k * e, 3)) * .005; p, n, I, kv = leaves(c, UP + r.normal(size=(k * e, 3)) * .5, .017, r, 'willow', quad=True); parts.append((p, n, None, np.repeat(np.array([.70, .53, .28]) * r.uniform(.7, 1.15, (k * e, 1)), kv, 0), I))
    return join(parts)


def litter_tile(seed, m, W=1.3, size=.050, twigs=8):
    """Fallen aspen leaves, some curled and brown, with a few sticks."""
    r = np.random.default_rng(seed); c = np.c_[r.uniform(-W / 2, W / 2, m), r.uniform(.003, .022, m), r.uniform(-W / 2, W / 2, m)]; a = r.random(m) * 6.283; ax = np.c_[np.cos(a), r.normal(size=m) * .16, np.sin(a)]; p, n, I, kv = leaves(c, ax, size * r.uniform(.7, 1.2, m), r, 'aspen', fold=.10, curl=.35); p = p.reshape(m, kv, 3)
    w = np.stack([-np.sin(a), 0 * a, np.cos(a)], 1); x = p - c[:, None]; al = (x * unit(ax)[:, None]).sum(-1); rel = x - unit(ax)[:, None] * al[..., None]; sd = np.linalg.norm(rel, axis=-1) * np.tile(np.array([0, -1, -1, 0, 1, 1]), (m, 1)); tl = r.normal(size=(m, 1)) * .22; up = r.normal(size=(m, 1)) * .18; cu = np.abs(r.normal(size=(m, 1))) * 9; p = c[:, None] + unit(ax)[:, None] * al[..., None] + w[:, None] * sd[..., None] + UP * (tl * sd + cu * sd ** 2 + up * 0 + cu * .5 * (al - .025) ** 2)[..., None]; p[..., 1] = np.maximum(p[..., 1], .0015)
    n = np.repeat(unit(UP - w * tl), kv, 0) + np.repeat(w, kv, 0) * (np.tile(np.array([0, 1, 1, 0, -1, -1]), m) * .25)[:, None]; q = r.random(m); col = np.where((q < .60)[:, None], leaf_colour(m, r, (5, 4, 1.6, .3, 1)), np.where((q < .85)[:, None], np.array([.56, .34, .085]) * r.uniform(.7, 1.2, (m, 1)), np.array([.26, .150, .062]) * r.uniform(.6, 1.2, (m, 1)))) * .86
    parts = [(p.reshape(-1, 3), n, None, np.repeat(col, kv, 0), I)]
    for _ in range(twigs):
        a_, l = r.random() * 6.3, r.uniform(.06, .32); o = np.r_[r.uniform(-W / 2, W / 2), .008, r.uniform(-W / 2, W / 2)]; q_ = np.linspace(0, 1, 4)[:, None]; t = tubes((o + np.array([np.cos(a_), .02, np.sin(a_)]) * l * q_ + r.normal(size=(4, 3)) * [.008, .002, .008])[None], np.array([[1, .9, .7, .4]]) * r.uniform(.0018, .005), 4); parts.append((t[0], t[1], None, np.tile(np.array([.20, .155, .115]) * r.uniform(.6, 1.4), (len(t[0]), 1)), t[3]))
    return join(parts)


def pebble_tile(seed, m, W=.7, L=1.0, lo=.003, hi=.012, big=6):
    r = np.random.default_rng(seed); v = unit(np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [.7, .6, .7], [-.7, .6, .7], [.7, .6, -.7], [-.7, .6, -.7]], 'f8')); from scipy.spatial import ConvexHull; F_ = ConvexHull(v).simplices; s = lo * (hi / lo) ** (r.random(m) ** 2.2); s[:big] = r.uniform(.012, .022, min(big, m)); k = len(v)
    q = v[None] * (1 + r.normal(size=(m, k, 1)) * .16) * s[:, None, None] * np.stack([r.uniform(.8, 1.35, m), r.uniform(.45, .85, m), r.uniform(.8, 1.2, m)], 1)[:, None]; a = r.random(m) * 6.3; c, z = np.cos(a)[:, None], np.sin(a)[:, None]; x = np.stack([q[..., 0] * c - q[..., 2] * z, q[..., 1], q[..., 0] * z + q[..., 2] * c], -1); o = np.c_[r.uniform(-W / 2, W / 2, m), s * .22, r.uniform(-L / 2, L / 2, m)]
    n = np.repeat(v[None], m, 0); n = np.stack([n[..., 0] * c - n[..., 2] * z, n[..., 1], n[..., 0] * z + n[..., 2] * c], -1); hue = np.array([[.50, .43, .33], [.40, .37, .33], [.55, .42, .31], [.33, .29, .25], [.58, .52, .44]])[r.integers(0, 5, m)] * r.uniform(.75, 1.2, (m, 1)); return (x + o[:, None]).reshape(-1, 3), n.reshape(-1, 3), None, np.repeat(hue, k, 0), (np.arange(m)[:, None, None] * k + F_[None]).reshape(-1, 3)


# ---- bark
def bark_aspen(S=1024, V=2048):
    r = np.random.default_rng(5); n = lambda a, b: (lambda g: g / g.std())(nd.gaussian_filter(r.normal(size=(V, S)), (a, b), mode='wrap')); h = np.zeros((V, S)); c = np.array([.70, .685, .585]) * (1 + .055 * n(60, 60) + .05 * n(4, 26) + .03 * n(1, 1))[..., None]; c = c * (1 - .10 * np.clip(n(90, 40), 0, 1.5)[..., None] * [.5, .3, .9])
    dark = np.zeros((V, S), 'f4')
    for _ in range(560):  # lenticels
        y, x, l = r.integers(0, V), r.integers(0, S), r.integers(4, 26); [cv2.line(dark, (x + d, y), (x + d + int(l), y + int(r.integers(-1, 2))), float(r.uniform(.25, .7)), int(r.integers(1, 3))) for d in (0, -S)]
    for _ in range(17):  # branch scars like eyes
        y, x, w = r.integers(60, V - 60), r.integers(0, S), 8 + 62 * r.random() ** 2.6
        for d in (0, -S, S):
            cv2.ellipse(dark, (int(x + d), int(y)), (int(w), int(w * r.uniform(.25, .75))), float(r.normal() * 9), 0, 360, .95, -1); cv2.ellipse(dark, (int(x + d), int(y - w * .15)), (int(w * 1.5), int(w * .95)), 0, 198, 342, .55, max(1, int(w * .07)))
    for _ in range(70):
        y, x, l = r.integers(8, V - 8), r.integers(0, S), int(r.uniform(60, 420)); q = np.stack([np.arange(0, l, 12), np.cumsum(r.normal(size=len(range(0, l, 12)))) * 1.1], 1)
        for d in (0, -S): cv2.polylines(dark, [np.int32(q + [x + d, y])], False, float(r.uniform(.2, .6)), int(r.integers(1, 4)))
    dark = dark * (1 + .35 * np.clip(n(3, 3), -1.5, 1)); dark = np.clip(cv2.GaussianBlur(np.float32(dark), (0, 0), 1.3) + .25 * np.clip(n(2, 14) - 1.9, 0, 1), 0, 1); c = c * (1 - dark[..., None]) + np.array([.050, .042, .034]) * dark[..., None]; h = -dark * 2.4 + .5 * n(3, 18) + .3 * n(1.2, 2); return c, h


def bark_rough(S=1024):
    r = np.random.default_rng(6); g = np.zeros((S, S))
    for a, b, w in ((70, 7, 1.), (38, 4, .55), (14, 2.2, .3)): z = nd.gaussian_filter(r.normal(size=(S, S)), (a, b), mode='wrap'); g += w * (1 - np.abs(z / z.std()))
    g = (g - g.min()) / np.ptp(g); g = np.clip((g - .35) * 1.9, 0, 1) ** .8; f = nd.gaussian_filter(r.normal(size=(S, S)), (2.5, 1.2), mode='wrap'); f /= f.std(); return (np.array([.060, .050, .040]) + np.array([.235, .205, .165]) * g[..., None]) * (1 + .13 * f)[..., None], g * 9 + .5 * f


def normal_of(h, k):
    gy, gx = np.gradient(np.pad(h, 4, mode='wrap')); return unit(np.stack([-gx * k, gy * k, np.ones_like(gx)], -1))[4:-4, 4:-4] * .5 + .5
