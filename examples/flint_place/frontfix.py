"""Photographed walls where trees and cars stood before the camera: they become a plain wall in the photo's own colour, with windows. python frontfix.py PLACE [list] -> web/fronts.bin (first one kept as PLACE/fronts_base.bin)"""
import sys, os, struct, zlib, shutil, json, numpy as np, cv2, glob
P = sys.argv[1]; F = f'{P}/web/fronts.bin'; O = f'{P}/fronts_base.bin'
if not os.path.exists(O): shutil.copy(F, O)
b = open(O, 'rb').read(); c = struct.unpack_from('<I', b, 8)[0]; V = np.frombuffer(zlib.decompress(b[12:12 + c]), '<f4').reshape(-1, 3, 8).copy(); pg = [cv2.imread(f'{P}/web/front{i}.webp') for i in range(len(glob.glob(f'{P}/web/front[0-9].webp')))]; hsv = [cv2.cvtColor(a, cv2.COLOR_BGR2HSV) for a in pg]
key = {}; m = V.mean(1)
for i in range(len(V)): n = V[i, 0, 3:6]; key.setdefault((round(float(np.arctan2(n[2], n[0])) / .06), round(float(n[0] * m[i, 0] + n[2] * m[i, 2]) / .5)), []).append(i)
G = []
for k, l in key.items():  # one flat wall can be two houses: split where there is a gap
    n = V[l[0], 0, 3:6]; t = np.array([n[2], -n[0]]); u = V[l][..., [0, 2]] @ t; o = np.argsort(u.min(1)); cur = [o[0]]; hi = u[o[0]].max()
    for j in o[1:]:
        if u[j].min() > hi + .6: G.append([l[q] for q in cur]); cur = []
        cur.append(j); hi = max(hi, u[j].max())
    G.append([l[q] for q in cur])
done = area = 0; tell = []
for l in G:
    n = V[l[0], 0, 3:6]; t = np.array([n[2], -n[0]]); green = tot = 0; col = []
    if abs(n[1]) > .5: continue
    for i in l:
        k = int(np.floor(V[i, 0, 6] * .99999)); a = pg[k]; uv = np.c_[V[i, :, 6] - k, V[i, :, 7]] * [a.shape[1], a.shape[0]]; x0, y0 = np.floor(uv.min(0)).astype(int); x1, y1 = np.ceil(uv.max(0)).astype(int) + 1; x0, y0 = max(x0, 0), max(y0, 0); w = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), 'u1'); cv2.fillConvexPoly(w, np.int32(uv - [x0, y0]), 1); h = hsv[k][y0:y1, x0:x1]; p = a[y0:y1, x0:x1]; w = w[:h.shape[0], :h.shape[1]] > 0
        if not w.any(): continue
        h, p = h[w], p[w]; g = (h[:, 0] > 27) & (h[:, 0] < 95) & (h[:, 1] > 45) & (h[:, 2] > 18); e = np.linalg.norm(np.cross(V[i, 1, :3] - V[i, 0, :3], V[i, 2, :3] - V[i, 0, :3])) / 2; green += g.mean() * e; tot += e; q = p[~g & (h[:, 2] > 60)]; col.append((q.mean(0) if len(q) > 20 else np.array([90, 110, 150.]), e))
    if tot < 12: continue
    s = green / tot; ctr = V[l][..., :3].reshape(-1, 3).mean(0)
    if s < .17: continue
    r = sum(c_ * e for c_, e in col) / sum(e for _, e in col); r = r * np.array([.66, .80, 1.]) if r[2] > r[0] * 1.18 else r; q = np.clip(np.round(r[::-1] / 17), 0, 15).astype(int); y = V[l][..., 1]; y0, H = float(y.min()), float(np.ptp(y)); u = V[l][..., [0, 2]] @ t; u0 = float(u.min()); Lw = float(np.ptp(u)); done += 1; area += tot; tell.append((round(float(s), 2), np.round(ctr[[0, 2]]).astype(int).tolist(), round(Lw, 1), round(H, 1), q.tolist()))
    for i in l: V[i, :, 6] = 32 + q[0] * 256 + q[1] * 16 + q[2] + np.clip((V[i, :, [0, 2]].T @ t - u0) / 100 + .002, .001, .998); V[i, :, 7] = np.floor(min(H, 60)) + np.clip((V[i, :, 1] - y0) / 80, 0, .99)
raw = np.float32(V).tobytes(); z = zlib.compress(raw, 9); open(F, 'wb').write(struct.pack('<I', 1) + struct.pack('<II', len(raw), len(z)) + z); print('walls', len(G), 'with trees in the picture', done, 'area', round(area))
if 'list' in sys.argv: [print(*q) for q in sorted(tell, reverse=True)]
