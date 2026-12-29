"""Garage doors only where a driveway, an alley or a parking pad really meets the wall. python garages.py PLACE (after facades.py). The place on the wall goes into the free fourth number of the wall's normal, in 127ths of its width."""
import sys, json, struct, zlib, math, numpy as np, cv2, town_io as t
P = sys.argv[1]; W, V, ii, pos, T, b = t.load(P); w, d = W['wide'], W['deep']; o = []; B = open(f'{P}/web/near.bin', 'rb').read(); n = struct.unpack_from('<I', B)[0]; p = 4 + n * 8
for i in range(n): c = struct.unpack_from('<I', B, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(B[p:p + c]), 'u1')); p += c
cov = o[4].reshape(d, w); road = np.cumsum(o[0].reshape(d, w), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063; hard = (road > -.3) | (cov == 15); m, lab = cv2.connectedComponents((hard).astype('u1'), connectivity=4); drive = np.zeros(m, bool); drive[np.unique(lab[road > 0])] = True; drive[0] = False; ok = drive[lab]; nb, house = cv2.connectedComponents((cov == 13).astype('u1'), connectivity=4)
q = V['q']; I = np.nonzero((q[:, 0] >= 3) & (q[:, 0] < 8) & (q[:, 3] < 255) & (q[:, 2] >= 24) & (q[:, 2] < 160) & (q[:, 3] / 8 - .3 > 2.7) & (np.abs(V['n'][:, 1]) < 20))[0]; key = {}
for j in I: N = V['n'][j] / 127.; key.setdefault((T[j], round(float(math.atan2(N[2], N[0])) / .06), round(float(N[0] * pos[j, 0] + N[2] * pos[j, 2]) / .5), *q[j].tolist()), []).append(j)
at = lambda A, x, z: A[min(d - 1, max(0, int(z))), min(w - 1, max(0, int(x)))]; C = []; V['n'][:, 3] = 0
for js in key.values():
    js = np.array(js); u = V['uv'][js, 0] / 128.; y = V['uv'][js, 1] / 128.
    if y.min() > 1.2 or np.ptp(u) < 5.6: continue
    N = V['n'][js[0], [0, 2]] / 127.; N = N / np.hypot(*N); a, e = int(u.argmin()), int(u.argmax()); s = (pos[js[e]][[0, 2]] - pos[js[a]][[0, 2]]) / (u[e] - u[a]); o0 = pos[js[a]][[0, 2]] - s * u[a]; L = q[js[0], 2] / 4; best = None
    for g in np.arange(u.min() + 2.7, u.max() - 2.6, .5):
        c = o0 + s * g; f = [bool(at(ok, *(c + s * v + N * r))) for v in (-1.7, 0, 1.7) for r in (1.2, 2.4, 3.8, 5.4)]
        sc = np.mean(f) - .004 * abs(g - L * .5)
        if np.mean(f) > .86 and (best is None or sc > best[0]): best = (sc, g)
    if best: c = o0 + s * best[1]; C.append((best[0], int(at(house, *(c - N * 1.5))), js, max(1, min(126, round(best[1] / L * 127)))))
C.sort(key=lambda c: -c[0]); got = {}; k = 0
for sc, h, js, v in C:
    if h and got.get(h, 0) >= 2: continue
    got[h] = got.get(h, 0) + 1; V['n'][js, 3] = v; k += 1
t.save(P, V, b); print('garage doors', k, 'on', len(got), 'houses, of', len(key), 'walls')
