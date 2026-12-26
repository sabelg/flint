"""Where is the model wrong? python accuracy.py PLACE -> PLACE/accuracy.json (roofs too low, too high, missing or gone) and ../look/accuracy.png
Compares our roofs with the City's height map of 2024 (half a metre), only where that map is smooth like a roof and not rough like a tree. Reads only what is already here."""
import sys, json, numpy as np, cv2, town_io
P = sys.argv[1]; G = .5; W, V, ii, pos, _, _ = town_io.load(P); low = W['low']; ii = np.array(ii)
for q in W['tiles']: ii[q[3]:q[3] + q[4]] += q[2]
T = pos[ii.reshape(-1, 3)]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2; up = np.abs(n[:, 1]) / (2 * A + 1e-9)
raw = [np.reshape(p[1], (-1, 3, 3)) for f in W['extra']['facades'] for p in f[9] if p[0] == 'R' and len(p[1])]; R0 = np.concatenate([T[(up > .25) & (A > .02)], *[r + [0, low, 0] for r in raw]])
Z = np.load(f'{P}/raster.npz'); H = Z['H'].astype('f4'); Gd = cv2.resize(Z['G'].astype('f4'), (H.shape[1], H.shape[0]), interpolation=cv2.INTER_LINEAR); R = np.zeros(H.shape, 'f4')
for p in R0:
    u, v = p[:, 0] / G, p[:, 2] / G; i0, i1, j0, j1 = int(max(0, u.min())), int(min(H.shape[1] - 1, u.max())) + 1, int(max(0, v.min())), int(min(H.shape[0] - 1, v.max())) + 1; d = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
    if i1 <= i0 or j1 <= j0 or abs(d) < 1e-6: continue
    X, Y = np.meshgrid(np.arange(i0, i1) + .5, np.arange(j0, j1) + .5); s = ((v[1] - v[2]) * (X - u[2]) + (u[2] - u[1]) * (Y - v[2])) / d; t = ((v[2] - v[0]) * (X - u[2]) + (u[0] - u[2]) * (Y - v[2])) / d; q = R[j0:j1, i0:i1]; k = (s >= -.01) & (t >= -.01) & (s + t <= 1.01); q[k] = np.maximum(q[k], (s * p[0, 1] + t * p[1, 1] + (1 - s - t) * p[2, 1])[k])
print('ranges', float(np.median(H[R > 0])), float(np.median(R[R > 0])), low, float(np.median(Gd)))
from scipy import ndimage as nd
print('heights', H.shape, 'covered', round(float((nd.uniform_filter((H != 0).astype('f4'), 41) > .3).mean()), 2))
def rough(h):  # how far the ground around a cell is from a plane, metres
    n = 5; y, x = np.mgrid[-2:3, -2:3].astype('f4'); m = nd.uniform_filter(h, n); mx = cv2.filter2D(h, -1, x / (x ** 2).sum()); my = cv2.filter2D(h, -1, y / (y ** 2).sum()); v = nd.uniform_filter(h * h, n) - m * m; return np.sqrt(np.maximum(v - (mx ** 2 + my ** 2) * (x ** 2).mean(), 0))
q = rough(H); hard = (q < .22) & (H > 2.4); hard = nd.binary_opening(hard, np.ones((3, 3))); seen = nd.uniform_filter((H != 0).astype('f4'), 41) > .3
ours = np.where(R > 0, R - Gd, 0); road = np.unpackbits(Z['road'])[:H.size].reshape(H.shape) > 0; out = []
def add(kind, mask, least):
    L, n = nd.label(nd.binary_opening(mask, np.ones((5, 5)))); 
    for k, s in enumerate(nd.find_objects(L)):
        m = L[s] == k + 1; A = m.sum() * G * G
        if A < least or m.mean() < .3 or min(m.shape) * G < 4: continue
        z, x = np.nonzero(m); out.append(dict(kind=kind, x=round(float(x.mean() + s[1].start) * G, 1), z=round(float(z.mean() + s[0].start) * G, 1), area=round(float(A)), city=round(float(np.median(H[s][m])), 1), ours=round(float(np.median(ours[s][m])), 1)))
if len(sys.argv) > 2: np.save(sys.argv[2], ours)
near = nd.binary_dilation(ours > 1.5, np.ones((5, 5)))
add('missing', hard & ~near & ~road, 30); add('low', hard & (ours > 1.5) & (H - ours > 1.5), 30); add('high', hard & (ours > 1.5) & (ours - H > 1.5), 30); add('gone', (ours > 1.8) & seen & (H < 1) & (q < .3), 30)
json.dump(out, open(f'{P}/accuracy.json', 'w')); good = hard & (ours > 1.5); d = np.abs(H - ours)[good]
print('roof checked', round(good.sum() * G * G), 'm2; within .5 m', round(float((d < .5).mean()), 3), 'within 1 m', round(float((d < 1).mean()), 3), 'within 1.5', round(float((d < 1.5).mean()), 3))
C = {'missing': (60, 60, 255), 'low': (0, 170, 255), 'high': (255, 160, 0), 'gone': (255, 60, 220)}
for k in C: s = [o for o in out if o['kind'] == k]; print(k, len(s), 'places', sum(o['area'] for o in s), 'm2', [(o['x'], o['z'], o['area'], o['city'], o['ours']) for o in sorted(s, key=lambda o: -o['area'])[:12]])
im = np.full((*H.shape, 3), 24, 'u1'); im[road] = 60; im[ours > 1.5] = (110, 125, 110)
for o in out: cv2.circle(im, (int(o['x'] / G), int(o['z'] / G)), int(10 + o['area'] ** .5), C[o['kind']], -1)
cv2.imwrite(f'{P}/../../look/accuracy.png', cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)); cv2.imwrite(f'{P}/../../look/accuracy_town.png', cv2.resize(im[5200:8000, 5600:9400], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
