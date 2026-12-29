"""Turn the scans into clean layers: true path centre, river, autumn ground colour, sorted trees -> layers.npz"""
import numpy as np, cv2, rasterio
from scipy import ndimage as nd
from site_ import O, R, F
D = np.load('site.npz'); g, h, tr, trail, px = D['ground'], D['canopy'], D['trees'], D['trail'], float(D['px'])
n = len(g); up = rasterio.open('n.tif').read(1)
up = cv2.resize(up, (n, n), interpolation=cv2.INTER_CUBIC)
unit = F if up.mean() > 5000 else 1.; up = up * unit
bad = np.isnan(g); off = float(np.median((g - up)[~bad])); print('national minus city height', off, 'missing', bad.mean())
w = nd.gaussian_filter((~bad).astype('f4'), 8); d = nd.gaussian_filter(np.where(bad, 0, g - up), 8) / np.maximum(w, 1e-3)
G = np.where(bad, up + np.where(w > .02, d, off), g).astype('f4')
im = np.vstack([np.hstack([cv2.imread(f'im{a}{b}.jpg') for b in range(4)]) for a in (3, 2, 1, 0)]); K = im.shape[0] / (2 * R)
black = im.max(-1) < 4; black = cv2.morphologyEx(black.astype('u1'), cv2.MORPH_OPEN, np.ones((9, 9), 'u1')) > 0
# path centre: follow the pale gravel within 6 m of the mapped line
tx, tz = trail[:, 0], -trail[:, 1]; s = np.r_[0, np.cumsum(np.hypot(np.diff(tx), np.diff(tz)))]
q = np.arange(0, s[-1], 2.); cx, cz = np.interp(q, s, tx), np.interp(q, s, tz); cx, cz = nd.gaussian_filter1d(cx, 4, mode='nearest'), nd.gaussian_filter1d(cz, 4, mode='nearest')
dx, dz = np.gradient(cx), np.gradient(cz); l = np.hypot(dx, dz); nx, nz = -dz / l, dx / l; of = np.arange(-6, 6.01, .25)
f = cv2.GaussianBlur(im, (0, 0), 4).astype('f4'); X = ((cx[:, None] + nx[:, None] * of + R) * K).astype('f4'); Z = ((cz[:, None] + nz[:, None] * of + R) * K).astype('f4')
S = cv2.remap(f, X, Z, cv2.INTER_LINEAR); lum = S.mean(-1); sat = S.max(-1) - S.min(-1)
lum = nd.gaussian_filter(lum, (3, 4)); score = lum - lum.mean(1, keepdims=True) - .6 * nd.gaussian_filter(sat, (3, 2)); score /= score.std(1, keepdims=True) + 1e-3
C = np.zeros_like(score); B = np.zeros(score.shape, int); C[0] = score[0]
for i in range(1, len(C)):
    for j in range(C.shape[1]):
        a = slice(max(0, j - 1), j + 2); k = np.argmax(C[i - 1, a] - .35 * np.abs(np.arange(a.start, min(a.stop, C.shape[1])) - j)) + a.start; B[i, j] = k; C[i, j] = score[i, j] + C[i - 1, k]
j = int(np.argmax(C[-1])); J = []
for i in range(len(C) - 1, -1, -1): J.append(j); j = B[i, j]
o = nd.gaussian_filter1d(of[np.array(J[::-1])], 6, mode='nearest'); print('mapped line moved by', np.round([o.min(), o.mean(), o.max()], 2), 'm'); cx, cz = cx + nx * o, cz + nz * o
at = lambda A, x, z: cv2.remap(A.astype('f4'), np.atleast_2d(((np.asarray(x) + R) / px - .5).astype('f4')), np.atleast_2d(((np.asarray(z) + R) / px - .5).astype('f4')), cv2.INTER_LINEAR)
py = nd.gaussian_filter1d(at(nd.gaussian_filter(G, 1.5), cx, cz)[0], 6, mode='nearest')
# river: low, flat, no canopy, joined up, seeded in the dark channel
small = cv2.resize(G, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); lo = nd.minimum_filter(small, 21); lo = nd.gaussian_filter(lo, 5); lo = cv2.resize(lo, (n, n), interpolation=cv2.INTER_CUBIC)
gy, gx = np.gradient(nd.gaussian_filter(G, 1.5), px); flat = np.hypot(gx, gy) < .13
rgb = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA).astype('f4'); blk = cv2.resize(black.astype('u1'), (n, n)) > 0
m = (G < lo + 1.5) & flat & (h < 1.2) & ~blk; m = nd.binary_closing(nd.binary_opening(m, iterations=2), iterations=6); L, c = nd.label(m); size = nd.sum(m, L, range(1, c + 1))
near = np.zeros_like(m); Ii, Jj = ((cz + R) / px).astype(int), ((cx + R) / px).astype(int); near[Ii, Jj] = 1; near = nd.distance_transform_edt(~near) * px
keep = [k + 1 for k in np.argsort(-size)[:12] if size[k] * px * px > 900 and near[L == k + 1].min() < 70]; river = np.isin(L, keep); river = nd.binary_fill_holes(river)
print('river pieces', [(int(size[k - 1] * px * px), round(float(near[L == k].min())), round(float(np.median(G[L == k]) - py.mean()), 1)) for k in keep])
# trees: roofs out, needle or leaf from the spring photo (leaf trees are still bare)
x, z, t = tr[:, 0], -tr[:, 1], tr[:, 3]; hsv = cv2.cvtColor(np.uint8(cv2.blur(rgb, (5, 5))), cv2.COLOR_BGR2HSV)
ii, jj = np.clip(((z + R) / px).astype(int), 0, n - 1), np.clip(((x + R) / px).astype(int), 0, n - 1); H, Sv, V = hsv[ii, jj].T.astype('f4')
rough = nd.generic_gradient_magnitude(nd.gaussian_filter(h, 1), nd.sobel); lap = nd.gaussian_filter(np.abs(nd.laplace(h)), 3)[ii, jj]
town = (x < -150) & (z > -60); roof = town & (t < 14) & (lap < .55); green = (H > 32) & (H < 95) & (Sv > 45) & (V < 135); needle = green & (t > 4)
nr = near[ii, jj]; T = np.c_[x, z, t, needle, nr][~roof]; print('trees', len(T), 'needle', int(T[:, 3].sum()), 'near trail', int((T[:, 4] < 30).sum()), 'needle near', int(((T[:, 4] < 30) & (T[:, 3] > 0)).sum()))
# ground colour without crowns and shadows
lin = lambda c: np.power(c / 255., 2.2); im2 = cv2.resize(im, (3500, 3500), interpolation=cv2.INTER_AREA); f = lin(im2[..., ::-1].astype('f4')).astype('f4'); N = 3500
can = cv2.resize(h, (N, N)) > .8; can = cv2.dilate(can.astype('u1'), np.ones((9, 9), 'u1')) > 0; Lm = cv2.GaussianBlur(im2, (0, 0), 1.2).mean(-1); w = ((~can) & (Lm > 62) & (Lm < 215)).astype('f4')
out = np.zeros_like(f); left = np.ones((N, N), 'f4')
for sg in (1., 4, 12, 40):
    k = max(1, int(sg / 2)); sm = lambda a: cv2.resize(cv2.GaussianBlur(cv2.resize(a, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA), (0, 0), sg / k * 1.4), (N, N), interpolation=cv2.INTER_LINEAR)
    ww = sm(w); cc = sm(f * w[..., None]) / np.maximum(ww, 1e-4)[..., None]; a = np.clip(ww * 3 - .4, 0, 1) * left; out += cc * a[..., None]; left -= a
out += np.array([.16, .13, .08]) * left[..., None]
np.savez('layers.npz', G=G, h=np.where(roof.any(), h, h), river=river, near=near.astype('f4'), path=np.c_[cx, py, cz], trees=T, colour=out.astype('f2'), px=px, datum=float(py.mean()))
v = np.uint8(np.power(np.clip(out, 0, 1), 1 / 2.2) * 255)[..., ::-1].copy(); v = cv2.resize(v, (1400, 1400), interpolation=cv2.INTER_AREA); rv = cv2.resize(river.astype('u1'), (1400, 1400)) > 0; v[rv] = (170, 110, 40)
for a in T[T[:, 2] > 3]: cv2.circle(v, (int(a[0] + R), int(a[1] + R)), 2, (40, 90, 20) if a[3] else (0, 190, 240), -1)
cv2.polylines(v, [np.int32(np.c_[cx + R, cz + R])], False, (0, 0, 255), 2, cv2.LINE_AA); cv2.imwrite('look/trail_layers.jpg', v[350:1000, 200:1150], [1, 90])
P = im[int((cz[60] - 60 + R) * K):int((cz[60] + 60 + R) * K), int((cx[60] - 60 + R) * K):int((cx[60] + 60 + R) * K)].copy(); cv2.polylines(P, [np.int32(np.c_[(cx - cx[60] + 60) * K, (cz - cz[60] + 60) * K])], False, (0, 0, 255), 2, cv2.LINE_AA); cv2.imwrite('look/trail_centre.jpg', P)
