"""Lengthen the path past both ends of the city scan and plant what the aerial photograph shows there -> layers_long.npz"""
import numpy as np, cv2
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from site_ import p, s, O, R, F
D = dict(np.load('layers.npz')); G, px, path, T = D['G'], float(D['px']), D['path'], D['trees']; n = len(G); SH = 70.
q = np.arange(800, 1950, 2.); x, z = (np.interp(q, s, p[:, 0]) - O[0]) * F, -(np.interp(q, s, p[:, 1]) - O[1]) * F; x, z = [nd.gaussian_filter1d(a, 4) for a in (x, z)]
at = lambda A, x, z: nd.map_coordinates(A, [(z + R) / px - .5, (x + R) / px - .5], order=1, mode='nearest')


def piece(end):
    """35 points (70 m) beyond one end, eased from the measured centre line onto the mapped one."""
    e = path[0 if end == 0 else -1]; k = np.argmin(np.hypot(x - e[0], z - e[2])); i = k + (-1 if end == 0 else 1) * np.arange(1, 36); w = np.clip(1 - np.arange(1, 36) / 18, 0, 1) ** 2; ox, oz = e[0] - x[k], e[2] - z[k]; a, b = x[i] + ox * w, z[i] + oz * w; h = at(nd.gaussian_filter(G, 5), a, b); h = nd.gaussian_filter1d(h, 5, mode='nearest'); h = h + (e[1] - h[0]) * np.exp(-np.arange(35) / 8.); return np.c_[a, h, b]


A, B = piece(0)[::-1], piece(1); D['path'] = np.vstack([A, path, B]); st = np.hypot(*np.diff(D['path'][:, [0, 2]], axis=0).T); print('length', st.sum(), 'steps', st.min().round(2), st.max().round(2), 'heights', A[[0, -1], 1] - path[0, 1], B[[0, -1], 1] - path[-1, 1], 'shift', st[:35].sum())
# trees where the scan has none: density learnt from the photograph inside the scan
g = np.load('site.npz')['ground']; miss = np.isnan(g); im = np.vstack([np.hstack([cv2.imread(f'im{a}{b}.jpg') for b in range(4)]) for a in (3, 2, 1, 0)]); im = cv2.resize(im, (1400, 1400), interpolation=cv2.INTER_AREA).astype('f4'); lum = im.mean(-1); sd = np.sqrt(np.maximum(cv2.blur(lum * lum, (7, 7)) - cv2.blur(lum, (7, 7)) ** 2, 0)); m = cv2.blur(lum, (7, 7)); gr = cv2.blur(im[..., 1] - im[..., [0, 2]].mean(-1), (7, 7)); ms = cv2.resize(miss.astype('u1'), (1400, 1400)) > 0; blk = cv2.blur(np.float32(lum < 3), (9, 9)) > .5
a = np.clip((m / 16).astype(int), 0, 15), np.clip((sd / 6).astype(int), 0, 9), np.clip(((gr + 10) / 8).astype(int), 0, 5); key = a[0] * 60 + a[1] * 6 + a[2]; cnt = np.zeros((1400, 1400), 'f4'); big = T[T[:, 2] > 3]; np.add.at(cnt, (np.clip((big[:, 1] + R).astype(int), 0, 1399), np.clip((big[:, 0] + R).astype(int), 0, 1399)), 1); cnt = cv2.blur(cnt, (9, 9)); ok = ~ms & ~blk; num = np.bincount(key[ok], cnt[ok], 960); den = np.bincount(key[ok], minlength=960); rate = np.where(den > 60, num / np.maximum(den, 1), num.sum() / den.sum()); dens = np.where(ms & ~blk, cv2.blur(rate[key].astype('f4'), (7, 7)), 0)
r = np.random.default_rng(12); pt = r.uniform(-R, R, (200000, 2)); pr = dens[np.clip((pt[:, 1] + R).astype(int), 0, 1399), np.clip((pt[:, 0] + R).astype(int), 0, 1399)]; C = cKDTree(D['path'][:, [0, 2]]); d = C.query(pt)[0]; keep = (r.random(len(pt)) < pr * (2 * R) ** 2 / len(pt) * 1.9) & (d > 2.6) & (d < 330); pt = pt[keep]; tr = cKDTree(pt); drop = set()
for i, j in tr.query_pairs(2.2): drop.add(max(i, j))
pt = np.delete(pt, list(drop), 0); d = C.query(pt)[0]; near = cKDTree(T[:, :2]).query(pt)[1]; pool = T[(T[:, 4] < 60)]; pick = pool[r.integers(0, len(pool), len(pt))]; dark = gr[np.clip((pt[:, 1] + R).astype(int), 0, 1399), np.clip((pt[:, 0] + R).astype(int), 0, 1399)]
new = np.c_[pt, pick[:, 2] * r.uniform(.85, 1.1, len(pt)), (r.random(len(pt)) < np.clip(pick[:, 3] * .9, 0, 1)), d]; D['trees'] = np.vstack([T, new]); print('trees', len(T), '+', len(new), 'near the path', (d < 40).sum()); D['shift'] = SH; np.savez('layers_long.npz', **D)
v = im.copy(); [cv2.circle(v, (int(a + R), int(b + R)), 2, (0, 200, 255) if not k else (40, 120, 30), -1) for a, b, k in zip(new[:, 0], new[:, 1], new[:, 3])]; rv = cv2.resize(D['river'].astype('u1'), (1400, 1400)) > 0; v[rv] = (200, 120, 40); cv2.polylines(v, [np.int32(D['path'][:, [0, 2]] + R)], False, (0, 0, 255), 2); cv2.imwrite('look/map.jpg', v[350:1000, 200:1200])
