"""Handlebars and gloved hands seen from the rider's chest, one scene per steering angle: python bar.py -> bar/NN.bin, bar.view"""
import sys, os, struct, numpy as np
from scipy import ndimage as nd
T = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'); sys.path.insert(0, T)
import pack, plants as pl
unit = pl.unit; os.makedirs(T + 'bar', exist_ok=True); V = np.array; HEAD = np.radians(278.)


def nets(f, lo, hi, h):
    """Surface of f = 0 on a grid (surface nets)."""
    ax = [np.arange(a, b, h) for a, b in zip(lo, hi)]; X = np.stack(np.meshgrid(*ax, indexing='ij'), -1).astype('f4'); d = f(X); s = d < 0; c = np.zeros([n - 1 for n in s.shape], 'i4'); P = np.zeros(c.shape + (3,), 'f4'); n = np.zeros(c.shape, 'f4'); off = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]; cr = lambda A, o: A[o[0]:A.shape[0] - 1 + o[0], o[1]:A.shape[1] - 1 + o[1], o[2]:A.shape[2] - 1 + o[2]]
    for a in range(8):
        for b in range(a + 1, 8):
            u, v = off[a], off[b]
            if sum(abs(x - y) for x, y in zip(u, v)) != 1: continue
            da, db = cr(d, u), cr(d, v); m = (da < 0) != (db < 0); t = np.where(m, da / np.where(m, da - db, 1), 0); P += m[..., None] * (V(u, 'f4') + t[..., None] * (V(v, 'f4') - V(u, 'f4'))); n += m
    ok = n > 0; c[ok] = np.arange(ok.sum()); idx = np.argwhere(ok); p = V(lo) + h * (idx + P[ok] / n[ok][:, None]); F = []
    for a in range(3):
        b, e = (a + 1) % 3, (a + 2) % 3; sl = [slice(1, -1)] * 3; sl[a] = slice(0, -1); s0 = s[tuple(sl)]; sl2 = list(sl); sl2[a] = slice(1, None); s1 = s[tuple(sl2)]; e_ = np.argwhere(s0 != s1); base = e_.copy(); base[:, b] += 1; base[:, e] += 1; q = []
        for db_, de in ((0, 0), (1, 0), (1, 1), (0, 1)): z = base.copy(); z[:, b] -= db_; z[:, e] -= de; q.append(c[z[:, 0], z[:, 1], z[:, 2]])
        F += [np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)]
    g = np.stack(np.gradient(nd.gaussian_filter(d, .8), h), -1); nr = unit(np.stack([nd.map_coordinates(g[..., k], ((p - V(lo)) / h).T, order=1, mode='nearest') for k in range(3)], 1)); return p, nr, np.concatenate(F)


def cap(X, a, b, ra, rb=None):
    a, b = V(a, 'f4'), V(b, 'f4'); rb = ra if rb is None else rb; ab = b - a; t = np.clip(((X - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1); return np.linalg.norm(X - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)


def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)


def ell(X, c, r, ax): q = (X - V(c, 'f4')) @ V(ax, 'f4').T / V(r, 'f4'); l = np.linalg.norm(q, axis=-1); return (l - 1) * min(r)


def glove(sg, x0, elbow):
    """Right hand for sg = 1. The bar runs along x at the origin, z points back at the rider."""
    S = V([sg, 1, 1.]); f = lambda p: V(p) * S; fx = [x0 - .031, x0 - .010, x0 + .011, x0 + .031]; el = V(elbow); wr = V([x0 + .004, .020, .098]) * S
    def d(X):
        r_ = np.radians(-14); A = V([[1, 0, 0], [0, np.cos(r_), np.sin(r_)], [0, -np.sin(r_), np.cos(r_)]]); o = ell(X, f([x0, .029, .040]), (.047, .0185, .052), A); o = smin(o, cap(X, f([x0 - .02, .028, .062]), wr, .022, .025), .018); o = smin(o, cap(X, f([x0 + .022, .026, .062]), wr, .020, .025), .018)
        for i, x in enumerate(fx):
            c = -.0035 * abs(i - 1.3); K = f([x, .037 + c, .004]); path = [K, f([x, .030 + c, -.030]), f([x, -.004, -.0375]), f([x, -.022, -.013])] if i else [K, f([x, .029, -.034]), f([x - .002, .017, -.062]), f([x - .003, -.002, -.072])]; q = cap(X, path[0], path[1], .0118, .0108); q = np.minimum(q, cap(X, path[1], path[2], .0110, .0102)); q = np.minimum(q, cap(X, path[2], path[3], .0104, .0092)); o = smin(o, q, .0055)
        t = cap(X, f([x0 - .036, .018, .046]), f([x0 - .052, .010, .014]), .0145, .0125); t = np.minimum(t, cap(X, f([x0 - .052, .010, .014]), f([x0 - .047, -.012, -.012]), .0125, .0105)); return smin(o, t, .010)
    return d, wr, el


def sleeve(wr, el):
    ax = unit(el - wr); n = unit(np.cross(ax, [0, 1, 0])); m = np.cross(n, ax); L = np.linalg.norm(el - wr); st = 90; k = 48; t = np.linspace(0, 1, st); a = np.arange(k + 1) / k * 2 * np.pi; r = np.random.default_rng(3); ph = r.random(12) * 6.3
    R = (.0345 + .020 * t ** .8)[:, None] * (1 + .035 * np.sin(t[:, None] * L * 95 + 1.6 * np.sin(a + ph[0]) + ph[1]) * np.exp(-t[:, None] * 1.2) + .03 * np.sin(t[:, None] * L * 38 + 2 * np.sin(a * 2 + ph[2])) + .015 * np.sin(5 * a + t[:, None] * 9)); R[:3] = [[.029], [.0355], [.0365]]; p = wr + (t[:, None, None] * L - .012) * ax + R[..., None] * (np.cos(a)[None, :, None] * n + np.sin(a)[None, :, None] * m); dt, da = np.gradient(p, axis=0), np.gradient(p, axis=1); nr = unit(np.cross(da, dt)); c = p.mean(1, keepdims=True); nr *= np.sign((nr * (p - c)).sum(-1, keepdims=True).mean()); i = np.arange((st - 1) * (k + 1)).reshape(st - 1, k + 1)[:, :-1].ravel(); return p.reshape(-1, 3), nr.reshape(-1, 3), np.concatenate([np.stack([i, i + 1, i + k + 2], 1), np.stack([i, i + k + 2, i + k + 1], 1)])


def scene(ang, out):
    P = pack.Pack(); P.mat('alu', .32, 1.); P.mat('black', .34, .6); P.mat('rubber', .82); P.mat('cloth', .88); P.mat('jacket', .62); P.mat('steel', .22, 1.); a = np.radians(ang); pv = V([0, 0, .055]); Rm = V([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]); turn = lambda p: (p - pv) @ Rm.T + pv; hx = V([np.cos(HEAD), 0, np.sin(HEAD)]); hz = -V([np.sin(HEAD), 0, -np.cos(HEAD)]); W = np.stack([hx, V([0, 1., 0]), hz], 1); r = np.random.default_rng(1)
    def put(m, p, n, i, c, rot=True): P.add(m, (turn(p) if rot else p) @ W.T, (n @ Rm.T if rot else n) @ W.T, None, c, i)
    def tube(m, pts, rad, c, k=22):
        pts = V(pts, 'f8'); s = np.linspace(0, len(pts) - 1, max(3, 8 * (len(pts) - 1) + 1)); q = np.stack([np.interp(s, np.arange(len(pts)), pts[:, j]) for j in range(3)], 1); q = nd.gaussian_filter1d(q, 1.6, axis=0, mode='nearest') if len(pts) > 2 else q; rr = np.interp(s, np.arange(len(pts)), np.broadcast_to(rad, len(pts))); t = pl.tubes(q[None], rr[None], k); put(m, t[0], t[1], t[3], c)
    # riser bar with a gentle sweep back, stem, cap
    B = lambda x: V([x, .010 * np.clip((abs(x) - .05) / .08, 0, 1) - .012, .020 * np.clip((abs(x) - .1) / .25, 0, 1) ** 1.5]); xs = np.linspace(-.375, .375, 41); pts = V([B(x) for x in xs]); rb = np.interp(np.abs(xs), [0, .05, .09, .4], [.0159, .0159, .0112, .0112]); tube('black', pts, rb, (.035, .035, .038))
    tube('black', [[0, -.012, -.022], [0, -.012, .062]], [.0215, .0185], (.03, .03, .033)); tube('black', [[0, -.055, .058], [0, .010, .058]], .0205, (.03, .03, .033)); tube('alu', [[0, .009, .058], [0, .0125, .058]], [.0175, .0165], (.62, .62, .64))
    for sg in (-1, 1):
        for x in (-.012, .012): tube('steel', [[x * 1.2, -.034, -.0225], [x * 1.2, .010, -.0225]], .0026, (.7, .7, .72), 10)
        gx = np.linspace(.245, .375, 160); g = V([B(sg * x) for x in gx]); rr = .0158 + .0009 * (np.sin(gx * 1500) > 0) + .0012 * (gx > .371) + .0018 * (gx < .2475); t = pl.tubes(g[None], rr[None], 28); put('rubber', t[0], t[1], t[3], (.030, .030, .032)); tube('alu', [B(sg * .238), B(sg * .245)], .0172, (.55, .20, .05))
        c = B(sg * .205); tube('black', [c + V([-.007, 0, 0]), c + V([.007, 0, 0])], .0165, (.04, .04, .043)); tube('black', [c + V([0, -.004, -.012]), c + V([sg * .010, -.010, -.034])], [.010, .008], (.04, .04, .043)); tube('alu', [c + V([sg * .006, -.010, -.036]), c + V([sg * .030, -.012, -.062]), c + V([sg * .070, -.013, -.072]), c + V([sg * .108, -.012, -.066])], [.0058, .0052, .0046, .0050], (.60, .60, .62), 14)
        tube('rubber', [c + V([-sg * .004, -.008, -.030]), c + V([-sg * .05, .004, -.066]), [sg * .070, .004, -.095], [sg * .018, -.040, -.098], [sg * .006, -.14, -.075]], .0025, (.02, .02, .022), 10)
    tube('black', [B(.115) + V([-.013, 0, 0]), B(.115) + V([.013, 0, 0])], .0145, (.03, .03, .033)); q = B(.115) + V([0, .030, 0]); s = np.linspace(0, np.pi / 2, 14); th = np.arange(37) / 36 * 2 * np.pi; p = q + np.stack([.021 * np.cos(s)[:, None] * np.cos(th), (.0145 * np.sin(s))[:, None] + 0 * th, .021 * np.cos(s)[:, None] * np.sin(th)], -1); nr = unit((p - q) / V([.021, .0145, .021])); i = np.arange(13 * 37).reshape(13, 37)[:, :-1].ravel(); put('steel', p.reshape(-1, 3), nr.reshape(-1, 3), np.concatenate([np.stack([i, i + 1, i + 38], 1), np.stack([i, i + 38, i + 37], 1)]), (.78, .62, .33)); tube('black', [q - V([0, .018, 0]), q + V([0, .001, 0])], [.008, .019], (.04, .04, .043))
    for sg in (-1, 1):  # gloves on the grips, arms back to the rider
        x0 = .300; sh = B(sg * x0); inv = lambda p: (p - pv) @ Rm + pv; el = inv(V([sg * .47, -.085, .60])) - sh; d, wr, e = glove(sg, x0 - x0, el); lo = V([-.075, -.045, -.095]); hi = V([.075, .062, .135]); p, n_, i = nets(d, lo, hi, .0019); w = nd.gaussian_filter(r.normal(size=(64, 64)), 1.); fine = 1 + .10 * r.normal(size=len(p)); back = np.clip((p[:, 1] - .030) / .012, 0, 1) * np.clip((p[:, 2] - .008) / .02, 0, 1); kn = np.exp(-((p[:, 2] - .006) / .012) ** 2) * np.clip((p[:, 1] - .034) / .008, 0, 1); col = V([.026, .027, .031]) * (1 - back[:, None]) + V([.046, .049, .056]) * back[:, None]; col = col * (1 - .7 * kn[:, None]) + V([.62, .27, .06]) * .7 * kn[:, None]; cuff = (p[:, 2] > .088)[:, None]; col = np.where(cuff, V([.018, .018, .021]), col); weave = np.sin(p[:, 0] * 2600) * np.sin(p[:, 2] * 2600); n_ = unit(n_ + .10 * np.stack([np.cos(p[:, 0] * 2600), 0 * weave, np.cos(p[:, 2] * 2600)], 1) + r.normal(size=p.shape) * .035); put('cloth', p + sh, n_, i, col * fine[:, None]); p, n_, i = sleeve(wr, e); put('jacket', p + sh, unit(n_ + r.normal(size=p.shape) * .02), i, V([.045, .105, .130]) * (1 + .04 * r.normal(size=(len(p), 1))))
    P.save(out)


if __name__ == '__main__':
    A = np.linspace(-22, 22, 23)
    for k, a in enumerate(A): scene(a, T + f'bar/{k:02d}.bin')
    E = V([0, .315, .60]); hz = V([np.sin(HEAD), 0, -np.cos(HEAD)]); e = V([0, .283, 0]) - hz * .60; pit = np.radians(-4.2); t = e + (hz * np.cos(pit) + V([0, np.sin(pit), 0])) * 5; v = open(T + 'views.bin', 'rb').read(); q = (e[0], e[1], -e[2], t[0], t[1], -t[2]); open(T + 'bar.view', 'wb').write(v[:24] + struct.pack('<I', 1) + struct.pack('<15f', *q, 52., .6, 0., *q))
