"""Stones, leaf cards, trunks and the tree builder. Run by world.py inside its own names."""
def boulders(P, R):
    """R rows: x, y, z, yaw, size, tint (0 mixed, 1 red sandstone, 2 pale granite)."""
    from numpy.random import default_rng
    for v in range(3):
        r = default_rng(v); a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 13), np.linspace(0, np.pi, 8)); q = np.stack([np.cos(a) * np.sin(b), np.cos(b), np.sin(a) * np.sin(b)], -1); D = r.normal(size=(7, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True); rad = np.minimum(1., np.min(np.where((q @ D.T) > .2, (.62 + .2 * r.random(7)) / np.maximum(q @ D.T, .2), 9), -1)); p = q * rad[..., None] * [1.25, .8, 1.]
        i = np.arange(7 * 12).reshape(7, 12) // 12 * 13 + np.arange(12); I = np.concatenate([np.stack([i, i + 1, i + 14], -1).reshape(-1, 3), np.stack([i, i + 14, i + 13], -1).reshape(-1, 3)]); M_ = np.array(R)[v::3]
        for t, c in enumerate(((.98, .90, .80), (.86, .47, .36), (1., .95, .86))):
            M = M_[M_[:, 5] == t]
            if not len(M): continue
            m = place(M[:, 0], M[:, 1], M[:, 2], M[:, 3], M[:, 4]); p_ = p.reshape(-1, 3); n_ = (q * .6 + p * .4).reshape(-1, 3); K_ = len(p_)  # one mesh, not one object per stone
            P.add('rock', np.einsum('nij,kj->nki', m[:, :3, :3], p_) + m[:, None, :3, 3], np.einsum('nij,kj->nki', m[:, :3, :3], n_), np.tile(np.stack([a / 3, b / 2], -1).reshape(-1, 2), (len(M), 1)), c, (I[None] + np.arange(len(M))[:, None, None] * K_).reshape(-1, 3))


def cards(c, d, w, nrm):
    """Leaf quads: centres c, long half axes d, half widths along w."""
    p = np.stack([c - d, c + w, c + d, c - w], 1); n = len(c); i = np.arange(n)[:, None] * 4
    return p.reshape(-1, 3), np.repeat(nrm, 4, 0), np.concatenate([i + [0, 1, 2], i + [0, 2, 3]])


def tube(a, b, ra, rb, k=7):
    a, b = np.asarray(a, 'f8'), np.asarray(b, 'f8'); d = b - a; d /= np.linalg.norm(d); s = np.cross(d, [0, 1, 0] if abs(d[1]) < .9 else [1, 0, 0]); s /= np.linalg.norm(s); t = np.cross(d, s); an = np.arange(k + 1) / k * 2 * np.pi; r = np.cos(an)[:, None] * s + np.sin(an)[:, None] * t; i = np.arange(k)
    return np.concatenate([a + r * ra, b + r * rb]), np.concatenate([r, r]), np.concatenate([np.stack([i, i + 1, i + k + 2], 1), np.stack([i, i + k + 2, i + k + 1], 1)])


def tree(kind, seed, fine=1):
    """Unit tree: height 1, crown radius 1 (scaled separately)."""
    r = np.random.default_rng(seed); W = []; L = []
    unit = lambda n: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(r.normal(size=(n, 3)))
    if kind == 1:
        W.append(tube((0, -.02, 0), (0, .97, 0), .06, .006)); C = []; D = []; S = []; Q = []; H = []
        for t in np.linspace(.045, .985, 46 if fine == 1 else 74):
            R = (1 - t) ** .74 * (.84 + .30 * r.random()); k = int(7 + 8 * (1 - t)); a0 = r.random() * 6.3
            for b in range(k):
                a = a0 + 6.283 * (b + .35 * r.normal()) / k; RR = R * (.82 + .3 * r.random()); u = np.array([np.cos(a), 0, np.sin(a)]); v = np.array([-u[2], 0, u[0]]); m = max(3, int(9 * RR + 2)) * (1 if fine == 1 else 2); f = (np.arange(m) + .6) / m
                for e in (-1, 0, 1):
                    droop = -.10 * f ** 1.3 * RR * 1. + .015; c = u * (f * RR)[:, None] + v * (e * .10 * (1.15 - f) * (.4 + RR))[:, None] + np.stack([np.zeros(m), t + droop * .55 + r.normal(size=m) * .004, np.zeros(m)], 1)
                    dd = u * .085 + v * e * .055 + np.array([0, -.010, 0]); C.append(c); D.append(np.repeat(dd[None], m, 0) * (.7 + .5 * r.random((m, 1)))); ww = np.cross(dd, [0, 1, 0]); ww /= np.linalg.norm(ww); S.append(np.repeat((ww * (.021 if fine == 1 else .012) + np.array([0, r.normal() * .005, 0]))[None], m, 0)); Q.append(np.repeat((u * .55 + np.array([0, .85, 0]))[None], m, 0) + r.normal(size=(m, 3)) * .3); H.append(np.stack([f, np.full(m, t)], 1))
        C, D, S, Q, H = [np.concatenate(v) for v in (C, D, S, Q, H)]; p, n, I = cards(C, D, S, Q); col = np.array([[.082, .132, .078], [.125, .172, .150], [.104, .150, .118]])[seed % 3] * (.62 + .75 * H[:, :1] + .30 * r.random((len(H), 1)))
        bark = np.array([.09, .065, .045])
    else:
        asp = kind == 2; base = .20 if asp else .13; bark = np.array([.46, .45, .38]) if asp else np.array([.15, .125, .10]); lean = r.normal(size=2) * .06; C = []; S = []
        env = (lambda t: .62 * np.sin(np.pi * np.clip(t, 0, 1) ** .62) ** .75 + .12) if asp else (lambda t: np.sin(np.pi * np.clip(t * .94 + .04, 0, 1) ** .78) ** .6 * .92)
        stem = lambda y: np.array([lean[0] * y * y, y, lean[1] * y * y]); ys = np.linspace(-.02, .90, 7); rad = lambda y: (.040 if asp else .070) * (1.02 - y) ** 1.1 + .004
        for i in range(6): W.append(tube(stem(ys[i]), stem(ys[i + 1]), rad(ys[i]), rad(ys[i + 1]), 8))
        m = 34 if asp else 40
        for i in range(m):  # limbs rise from the trunk and carry several sprays each
            t = (i + r.random()) / m; y = base + (1 - base) * t; a = i * 2.39996 + r.normal() * .3; reach = env(t) * (.78 + .34 * r.random()); u = np.array([np.cos(a), 0, np.sin(a)]); y0 = max(base * .7, y - (.10 + .16 * reach)); p0 = stem(y0); p1 = stem(y) + u * reach; W.append(tube(p0, p0 * .45 + p1 * .55 - [0, .012, 0], rad(y0) * .45, .010, 5)); W.append(tube(p0 * .45 + p1 * .55 - [0, .012, 0], p1, .010, .004, 4))
            for f in np.linspace(.38, 1., 4 if reach > .5 else 3): C.append(p0 * (1 - f) + p1 * f + r.normal(size=3) * [.10, .020, .10]); S.append((.13 + .10 * r.random()) * (.85 if asp else 1.))
        for y in (.90, .95, .99): C.append(stem(y)); S.append(.13)
        cen, size = np.array(C), np.array(S); K_ = len(cen); n_ = (15000 if not asp else 13000) * (1 if fine == 1 else 5); z_ = .92 if fine == 1 else .42; w = r.choice(K_, n_, p=size ** 2 / np.sum(size ** 2)); u = unit(n_); rd = r.random((n_, 1)) ** .45; c = cen[w] + u * rd * size[w][:, None] * [1.15, .30, 1.15]; o = c - [0, base + (1 - base) * .42, 0]; o = o * [1, 1.8, 1]; o /= np.linalg.norm(o, axis=1, keepdims=True)
        d = unit(n_) * [.040 * z_, .0105 * z_, .040 * z_]; s = np.cross(d, unit(n_)); s = s / np.linalg.norm(s, axis=1, keepdims=True) * [.027 * z_, .0070 * z_, .027 * z_]
        p, n, I = cards(c, d, s, o * .62 + u * .35 + [0, .38, 0] + r.normal(size=(n_, 3)) * .26); g = np.array([[.155, .240, .070], [.180, .262, .082], [.140, .215, .072]])[seed % 3] if not asp else np.array([[.185, .275, .085], [.205, .295, .098], [.170, .255, .090]])[seed % 3]; col = g * (.62 + .42 * rd + .34 * r.random((n_, 1))) * (.80 + .40 * r.random(K_))[w][:, None]
    out = [np.concatenate([w[0] for w in W]), np.concatenate([w[1] for w in W]), np.concatenate([w[2] + o for w, o in zip(W, np.cumsum([0] + [len(w[0]) for w in W[:-1]]))])]
    return out, bark, p, n, I, np.repeat(col, 4, 0)
