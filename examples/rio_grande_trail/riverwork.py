"""The Roaring Fork beside the trail: moving water, foam, boulders and cobbles. Used by ride.py (set-up) and by itself for the frames:
python riverwork.py VIEWS.bin FOLDER [FIRST LAST] -> FOLDER/0000.bin ..."""
import sys, os, struct, time
import numpy as np, cv2
from scipy import ndimage as nd
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def ico(n):
    t = (1 + 5 ** .5) / 2; v = unit(np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], 'f8')); f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(n):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel(); m = len(v) + inv.reshape(3, -1); v = np.concatenate([v, unit(v[u[:, 0]] + v[u[:, 1]])]); f = np.concatenate([np.stack([f[:, 0], m[0], m[2]], 1), np.stack([f[:, 1], m[1], m[0]], 1), np.stack([f[:, 2], m[2], m[1]], 1), np.stack([m[0], m[1], m[2]], 1)])
    return v, f


def smooth_normals(p, f): c = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]); n = np.zeros_like(p); [np.add.at(n, f[:, k], c) for k in range(3)]; n = unit(n); return n * np.sign((n * p).sum(1).mean())


def lumps(v, r, k, amp):
    """Smooth random relief on the sphere."""
    o = np.zeros(len(v))
    for i in range(k): d = unit(r.normal(size=3)); w = r.uniform(1.2, 6.5); o += np.sin(v @ d * w + r.random() * 6.3) / w
    return o * amp


def boulder(seed, wet=False):
    r = np.random.default_rng(seed); v, f = ico(5); D = unit(r.normal(size=(9, 3))); c = r.uniform(.66, .95, 9); q = v @ D.T; rad = np.where(q > .15, c / np.maximum(q, .15), 9); k = 16.; s = -np.log(np.exp(-k * np.minimum(rad, 1.25)).sum(1) + np.exp(-k * 1.05)) / k; s = np.clip(s, .4, 1.1) + lumps(v, r, 9, .07); p = v * s[:, None] * np.array([1.25, .78, 1.0]) * r.uniform(.85, 1.15, 3)
    crack = np.abs(lumps(v * 2.2, r, 12, 1.)); p += v * (lumps(v * 3.1, r, 16, .030) + lumps(v * 9, r, 18, .0085) + lumps(v * 26, r, 22, .0022) - .022 * np.exp(-(crack / .035) ** 2) + .0012 * r.normal(size=len(v)))[:, None]; n = smooth_normals(p, f); base = np.array([[.40, .375, .345], [.47, .43, .39], [.36, .30, .255], [.42, .34, .29], [.30, .29, .28]])[seed % 5]; g = lumps(v * 5, r, 16, .5) + lumps(v * 24, r, 22, .35) + .13 * r.normal(size=len(v)) - .5 * np.exp(-(crack / .05) ** 2); c = base * np.exp(np.clip(g, -.6, .5))[:, None] * (.80 + .25 * n[:, 1:2]); lich = np.clip(lumps(v * 4 + 9, r, 14, 1.) * 2.4 - .9, 0, 1)[:, None] * np.clip(n[:, 1:2] * 1.5, 0, 1); c = c * (1 - .45 * lich) + np.array([.36, .36, .22]) * .45 * lich
    if wet: w = np.clip((.10 - p[:, 1:2]) / .14, 0, 1); c = c * (1 - .62 * w)
    return p, n, np.stack([p[:, 0] + p[:, 2] * .5, p[:, 1] + p[:, 2] * .6], 1) * .55 % 1.25 * 1. - .1 if False else None, np.clip(c, .01, .9), f


def cobbles(seed, m, W=1.25, lo=.022, hi=.13, wet=False):
    r = np.random.default_rng(seed); v, f = ico(2); k = len(v); s = lo * (hi / lo) ** (r.random(m) ** 1.7); s = np.sort(s)[::-1]; bury = r.uniform(-.25, .30, m); o = np.zeros((m, 2)); 
    for i in range(m):  # large stones first, small ones into the gaps
        for _ in range(12):
            o[i] = r.uniform(-W / 2, W / 2, 2)
            if i == 0 or (np.hypot(*(o[:i] - o[i]).T) > (s[:i] + s[i]) * .72).all(): break
    q = v[None] * (1 + np.stack([lumps(v * 1.25, r, 6, .30) for _ in range(24)])[r.integers(0, 24, m)][..., None]) * s[:, None, None] * np.stack([r.uniform(.85, 1.35, m), r.uniform(.45, 1.0, m), r.uniform(.7, 1.05, m)], 1)[:, None]; a = r.random(m) * 6.3; c, z = np.cos(a)[:, None], np.sin(a)[:, None]; rot = lambda x: np.stack([x[..., 0] * c - x[..., 2] * z, x[..., 1], x[..., 0] * z + x[..., 2] * c], -1); x = rot(q); n = rot(unit(v[None] / np.array([1.1, .6, .95]) + 0 * q))
    hue = np.array([[.42, .40, .37], [.50, .45, .40], [.33, .32, .32], [.46, .36, .30], [.68, .65, .60], [.20, .19, .19], [.40, .33, .25], [.52, .36, .27], [.36, .39, .37]])[r.integers(0, 9, m)] * np.exp(r.normal(size=(m, 1)) * .26); hue = hue * (.42 if wet else .92); return (x + np.stack([o[:, 0], s * bury, o[:, 1]], 1)[:, None]).reshape(-1, 3), n.reshape(-1, 3), None, np.repeat(hue, k, 0) * (.75 + .25 * np.tile(v[:, 1:2], (m, 1))), (np.arange(m)[:, None, None] * k + f[None]).reshape(-1, 3)


def noise_tile(seed, slope=1.7, lo=3, hi=300, S=1024, ax=1., ay=1.):
    """Tiling noise with a band of wavelengths, unit variance."""
    r = np.random.default_rng(seed); F = np.fft.fftfreq(S) * S; fx, fy = np.meshgrid(F / ax, F / ay); q = np.hypot(fx, fy); w = np.where(q > 0, np.maximum(q, 1e-3) ** -slope, 0) * np.exp(-(q / hi) ** 2) * (1 - np.exp(-(q / lo) ** 4)); a = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(S, S))) * w)); return np.float32(a / a.std())


N_ = [noise_tile(1, 1.2, 4, 90), noise_tile(2, 1.4, 3, 60, ax=.8), noise_tile(3, 1.1, 5, 160), noise_tile(4, 1.3, 3, 110, ay=.35), noise_tile(5, .9, 10, 330)]


def tex(N, a, b):
    """Sample a tile at positions given in tiles."""
    S = N.shape[0]; x = np.float32(np.mod(a, 1) * S); y = np.float32(np.mod(b, 1) * S); sh = x.shape; x, y = x.reshape(-1, 1), y.reshape(-1, 1); P_ = np.pad(N, ((0, 2), (0, 2)), mode='wrap'); out = np.empty(len(x), 'f4'); step = 32000
    for i in range(0, len(x), step): out[i:i + step] = cv2.remap(P_, x[i:i + step], y[i:i + step], cv2.INTER_LINEAR)[:, 0]
    return out.reshape(sh)


# bands without the finest ripples: the meshes can only carry waves longer than two of their cells
M_ = [noise_tile(21, 1.1, 3, 30), noise_tile(22, 1.2, 3, 26, ay=.4), noise_tile(23, 1.0, 4, 44), noise_tile(24, .9, 8, 70)]


def cells_tile(seed, m, S=1024):
    """Tiling net like the lace that old foam leaves on the water: 0 in the middle of a hole, 1 on the threads."""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed); p = r.random((m, 2)); q = np.concatenate([p + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); y, x = np.mgrid[:S, :S] / S; x = x + .012 * tex(M_[2], x, y); y = y + .012 * tex(M_[2].T, x, y); d, _ = cKDTree(q).query(np.c_[x.ravel(), y.ravel()], k=2, workers=-1); e = (d[:, 1] - d[:, 0]).reshape(S, S) * np.sqrt(m); return np.float32(np.exp(-(e / .30) ** 2))


L_ = cells_tile(5, 260)


def surface(t, u, v, T, still):
    """Water height above its mean level: small ripples everywhere, short steep waves where it runs fast."""
    calm = .0044 * tex(N_[0], (u - .55 * t) / 5.2, v / 5.2 + .02 * t) + .0058 * tex(N_[0].T, (u - .75 * t) / 9.0, v / 7.3 - .015 * t) + .0085 * tex(N_[1], (u - .35 * t) / 15., v / 12.)
    q = tex(M_[0], (u - 1.35 * t) / 8.5, v / 7. + .03 * t); w = tex(M_[1], (u - .22 * t) / 11., v / 9.); ridge = 1 - 2 * np.abs(np.tanh(w * .8)); fast = .040 * q + .062 * ridge + .012 * tex(M_[0].T, (u - 1.7 * t) / 7.6, v / 6.8)
    return calm * (1 + .5 * T) + fast * T + still


def foam_at(t, u, v, T, wake):
    """Above zero where the water is white."""
    s = tex(M_[1], (u - 1.15 * t) / 9., v / 6.5); f = tex(M_[0], (u - 1.35 * t) / 8.0, v / 6.0); k = 1.25 * T + 1.5 * wake + .46 * s + .40 * f - 1.10; lace = tex(L_, (u - 1.2 * t) / 4.2 + .02 * f, v / 3.4 + .02 * s); fine = tex(M_[3], (u - 1.2 * t) / 5., v / 4.); return k - .62 * (1 - lace) * np.clip(1.15 - 1.1 * k, 0, 1) + .10 * fine


def boil(t, u, v, th):
    """Relief of broken water: round billows, never sharp."""
    a = tex(M_[0], (u - 1.25 * t) / 4.6, v / 3.8 + .06 * t); b_ = tex(M_[2], (u - 1.2 * t) / 4.2, v / 3.6 - .05 * t); return (.026 * (np.abs(a) - .5) + .013 * (np.abs(b_) - .5)) * th


def clip_white(p, n, c, F, I):
    """Cut the triangles where the foam ends, so that its edge is a smooth line."""
    f = F[I]; m = (f > 0).sum(1); whole = I[m == 3]; P_, N, K, tri = [p], [n], [c], [whole]; at = len(p)
    for want in (1, 2):
        J = I[m == want]; g = F[J] > 0
        if not len(J): continue
        k = np.argmax(g if want == 1 else ~g, 1); J = np.stack([J[np.arange(len(J)), (k + q) % 3] for q in range(3)], 1); w1 = F[J[:, 0]] / (F[J[:, 0]] - F[J[:, 1]]); w2 = F[J[:, 0]] / (F[J[:, 0]] - F[J[:, 2]])
        mix = lambda A, w, q: A[J[:, 0]] * (1 - w[:, None]) + A[J[:, q]] * w[:, None]; o = len(J); r_ = np.arange(o)
        for L, A in ((P_, p), (N, n), (K, c)): L += [mix(A, w1, 1), mix(A, w2, 2)]
        a, b_ = at + r_, at + o + r_; at += 2 * o; tri += [np.stack([J[:, 0], a, b_], 1)] if want == 1 else [np.stack([J[:, 1], J[:, 2], b_], 1), np.stack([J[:, 1], b_, a], 1)]
    return np.concatenate(P_), np.concatenate(N), np.concatenate(K), np.concatenate(tri)


def foam(W, t, k, less=0.):
    """Foam patches of 10 cm, k x k cells each, from the corners given in groups of nine."""
    n = len(W) // 9; A = W.reshape(n, 3, 3, 8)
    if k > 2:  # finer grid near the camera, straight lines between the known corners
        g = np.linspace(0, 2, k + 1); i = np.minimum(g.astype(int), 1); f = (g - i).astype('f4'); A = A[:, i] * (1 - f)[None, :, None, None] + A[:, i + 1] * f[None, :, None, None]; A = A[:, :, i] * (1 - f)[None, None, :, None] + A[:, :, i + 1] * f[None, None, :, None]
    X, Z, L, U, V, T, B, K = np.moveaxis(A, -1, 0); F = foam_at(t, U, V, T, K) - less; q = F.reshape(n, -1).max(1) > 0; X, Z, L, U, V, T, B, F = [a[q] for a in (X, Z, L, U, V, T, B, F)]; s = .10 / k
    th = np.clip(F * 1.3, 0, 1.); th = th * th * (3 - 2 * th); y = L + surface(t, U, V, T, B) + .004 + (.030 if not less else .014) * th + boil(t, U, V, th) * (1 if not less else .6)
    m = k + 1; gz, gx = np.gradient(y, s, axis=(1, 2)); nn = np.stack([-gx, np.ones_like(y), -gz], -1); wh = np.clip((.60 if not less else .50) + .42 * th + 1.5 * boil(t, U, V, th) + .03 * tex(M_[3], U / 3., V / 3.), .45, .95); c = wh[..., None] * np.array([.955, .985, 1.0]); i = np.arange(len(y))[:, None] * m * m; j = np.arange(m * m).reshape(m, m); a, b, c_, d = j[:-1, :-1].ravel(), j[:-1, 1:].ravel(), j[1:, 1:].ravel(), j[1:, :-1].ravel(); tri = np.concatenate([np.stack([a, b, c_], 1), np.stack([a, c_, d], 1)]); I = (i[..., None] + tri[None]).reshape(-1, 3)
    return clip_white(np.stack([X, y, Z], -1).reshape(-1, 3), nn.reshape(-1, 3), c.reshape(-1, 3), F.reshape(-1), I)


BALL = {6: (np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], 'f8'), np.array([[0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0], [0, 4, 3], [4, 1, 3], [1, 5, 3], [5, 0, 3]])), 12: ico(0)}


def froth(G, t, near, d, reach, m, r0, kind, seed):
    """White water as what it is, bubbles and drops: each one rides along with the stream for a moment, drawn out by the shutter."""
    k = np.where((d >= reach[0]) & (d < reach[1]) & (1.25 * G[4::9, 5] + 1.5 * G[4::9, 7] > .22))[0]
    if len(k) < 9: return None
    W = G.reshape(-1, 9, 8); f = foam_at(t, W[k, 4, 3], W[k, 4, 4], W[k, 4, 5], W[k, 4, 7]); k = k[f > -.45]; C = W[k, 4]; du = np.stack([W[k, 5, 3] - W[k, 3, 3], W[k, 7, 3] - W[k, 1, 3]], 1); du /= np.maximum(np.hypot(du[:, 0], du[:, 1]), 1e-4)[:, None]; n = len(k); g = np.repeat(np.arange(n), m); j = np.tile(np.arange(m), n); id_ = k[g] * 131. + j * 17.17
    h = lambda q, s_: np.float32(np.mod(np.sin(np.mod(id_ * .61803 + q * 7.137 + s_ * 3.31, 6283.1853)) * 43758.5453, 1)); life = .20 + .22 * h(0., 1.); x = t / life + h(0., 2.); q = np.floor(x); a = (x - q) * life; env = np.sqrt(np.sin(np.pi * np.clip(a / life, .02, .98))); X, Z, L, U, V, T, B, K = C[g].T; o1, o2 = (h(q, 3.) - .5) * .13, (h(q, 4.) - .5) * .13; sp = 1.2 * (.75 + .5 * h(q, 5.)); D = du[g]; X = X + o1 + D[:, 0] * sp * (a - life / 2); Z = Z + o2 + D[:, 1] * sp * (a - life / 2); U1 = U + D[:, 0] * o1 + D[:, 1] * o2 + sp * (a - life / 2); V1 = V + D[:, 0] * o2 - D[:, 1] * o1
    F = foam_at(t, U1, V1, T, K) + .16 * (h(q, 6.) - .5); ok = F > 0; th = np.clip(F * 1.3, 0, 1); th = th * th * (3 - 2 * th); thrown = h(q, 7.) < .10; up = np.where(thrown, (.25 + .95 * h(q, 8.) ** 2) * np.clip(F * 1.5, 0, 1), 0); y = L + surface(t, U1, V1, T, B) + .003 + (.014 * th + boil(t, U1, V1, th) * .6) + .020 * th * h(q, 9.) + np.maximum(up * a - 4.9 * a * a, 0); vy = np.where(thrown, up - 9.8 * a, 0); s_ = r0 * (.45 + 1.15 * h(q, 10.) ** 2.2) * env * np.where(thrown, .55, 1) * (.65 + .5 * np.clip(F * 2, 0, 1)); s_, y, X, Z, D, sp, vy, th = [A[ok] for A in (s_, y, X, Z, D, sp, vy, th)]
    v, f = BALL[kind]; ax = np.stack([D[:, 0] * sp, vy, D[:, 1] * sp], 1); ax_ = unit(ax); e = np.linalg.norm(ax, axis=1) / 96.; lat = unit(np.stack([-ax_[:, 2], 0 * e, ax_[:, 0]], 1)); upv = np.cross(lat, ax_); upv *= np.sign(upv[:, 1:2] + 1e-9); R = np.stack([ax_ * (s_ + e)[:, None], upv * s_[:, None] * .8, lat * s_[:, None]], 1); p = np.einsum('vk,nkj->nvj', v, R); nn = np.einsum('vk,nkj->nvj', v, np.stack([ax_ * .5, upv, lat], 1)); p += np.stack([X, y, Z], 1)[:, None]; c = np.repeat(np.clip(.70 + .25 * th, 0, .95), len(v))[:, None] * np.array([.96, .985, 1.])
    return p.reshape(-1, 3), nn.reshape(-1, 3), c, (np.arange(len(p))[:, None, None] * len(v) + f[None]).reshape(-1, 3)


def frame(z, t, eye=None):
    """Triangles for one moment: water and foam. The foam is finest around the eye."""
    def net(W, ok, s, skip=None, down=0.):
        a, b = W.shape[1:]; X, Z, L, U, V, T, B, K = W; Y = L + surface(t, U, V, T, B) - down; Y = np.where(ok, Y, L); gy, gx = np.gradient(Y, s); cell = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]; k = np.arange(a * b).reshape(a, b)
        if skip is not None: cell = cell & ~skip(X[:-1, :-1] + s / 2, Z[:-1, :-1] + s / 2)
        q = [k[:-1, :-1][cell], k[:-1, 1:][cell], k[1:, 1:][cell], k[1:, :-1][cell]]; return ('water', np.stack([X, Y, Z], -1), np.stack([-gx, np.ones_like(Y), -gy], -1), None, (1, 1, 1), np.concatenate([np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)]))
    W, ok, s = z['wg'], z['wk'], float(z['ws'])
    if eye is None: out = [net(np.float64(W), ok, s)]
    else:  # full detail within 85 m of the eye, a wider net beyond
        x, y = W[0, 0], W[1, :, 0]; I, J = np.where(np.abs(y - eye[1]) < 85)[0], np.where(np.abs(x - eye[0]) < 85)[0]; I, J = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); x0, x1, y0, y1 = x[J][0], x[J][-1], y[I][0], y[I][-1]; q = 5; out = [net(np.float64(W[:, I, J]), ok[I, J], s), net(np.float64(W[:, ::q, ::q]), ok[::q, ::q], s * q, lambda X, Z: (X > x0 + 1) & (X < x1 - 1) & (Z > y0 + 1) & (Z < y1 - 1), .015)]
    G = np.float64(z['fg']); d = np.full(len(G) // 9, 99.) if eye is None else np.hypot(G[4::9, 0] - eye[0], G[4::9, 1] - eye[1]); pick = lambda m: G[np.repeat(m, 9)]
    for m, c, less in ((d < 11, 4, .16), ((d >= 11) & (d < 62), 2, .16), ((d >= 62) & (d < 190), 2, 0.)):
        if m.any(): p, n, col, i = foam(pick(m), t, c, less); out.append(('foam', p, n, None, col, i))
    if eye is not None:
        for reach, m, r0, kind in (((0, 7), 44, .0060, 12), ((7, 15), 24, .0080, 6), ((15, 32), 9, .0130, 6), ((32, 62), 4, .021, 6)):
            g = froth(G, t, eye, d, reach, m, r0, kind, 0)
            if g is not None: out.append(('foam', g[0], g[1], None, g[2], g[3]))
    return out


def write(path, z, t, names, eye=None):
    import pack; P = pack.Pack(); P.names = names; P.mats = [b''] * len(names)
    for name, p, n, uv, c, i in frame(z, t, eye): P.add(name, p.reshape(-1, 3), n.reshape(-1, 3), uv, c, i)
    with open(path, 'wb') as f: f.write(struct.pack('<I', len(P.meshes))); [f.write(m) for m in P.meshes]


def job(a):
    path, t, eye = a; cv2.setNumThreads(1)
    done = path.replace('.bin', '.done')
    if os.path.exists(path) or os.path.exists(done): return path
    while len(os.listdir(os.path.dirname(path))) > 150: time.sleep(2)
    write(path + '.tmp', Z_, t, NM, eye); os.replace(path + '.tmp', path)
    return path


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    z = np.load('water.npz', allow_pickle=True); Z_ = {k: z[k] for k in z.files}; NM = Z_['names'].item(); V_ = open(sys.argv[1], 'rb').read(); D_ = sys.argv[2]; n_ = struct.unpack_from('<I', V_, 24)[0]; ids = range(n_) if len(sys.argv) < 4 else range(int(sys.argv[3]), min(n_, int(sys.argv[4]))); os.makedirs(D_, exist_ok=True); E_ = lambda i: (lambda e: (e[0], -e[2]))(struct.unpack_from('<3f', V_, 28 + 60 * i))
    with ProcessPoolExecutor(8) as ex:
        for p in ex.map(job, [(f'{D_}/{i:04d}.bin', 5 + i / 24., E_(i)) for i in ids]): pass
    print('finished', len(ids))
