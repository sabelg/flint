"""The small things at the doors: where every painted front door and garage door is, so that the page can put a mat, a lamp, a number, steps, pots and carts there; green utility boxes along the alleys. python details.py PLACE (after garages.py). Numbers and belongings are thought up."""
import sys, json, struct, zlib, math, numpy as np, cv2, town_io as t
P = sys.argv[1]; W, V, ii, pos, T, b = t.load(P); w, d = W['wide'], W['deep']; q = V['q']; r = np.random.default_rng(31); f4 = np.float32
def unpack(f):
    B = open(f, 'rb').read(); n = struct.unpack_from('<I', B)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', B, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(B[p:p + c]), 'u1')); p += c
    return o
o = unpack(f'{P}/web/near.bin'); cov = o[4].reshape(d, w); sdf = lambda k: np.cumsum(o[k].reshape(d, w), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063; road = sdf(0); walk = sdf(1)
l = unpack(f'{P}/web/land.bin'); z_ = (l[0].astype('u4') | (l[1].astype('u4') << 8)).reshape(d // 2, w // 2).astype('u2'); z_[:, 0] = np.cumsum(z_[:, 0], dtype='u2'); G = np.cumsum(z_, axis=1, dtype='u2') * W['scale']
def hz(p): x, z = p[0] / 2 - .5, p[1] / 2 - .5; i, j = min(G.shape[1] - 2, max(0, int(x))), min(G.shape[0] - 2, max(0, int(z))); a, c = min(1, max(0, x - i)), min(1, max(0, z - j)); return float((G[j, i] * (1 - a) + G[j, i + 1] * a) * (1 - c) + (G[j + 1, i] * (1 - a) + G[j + 1, i + 1] * a) * c)
fr = lambda v: v - np.floor(v)
def hash_(x, y): x, y = fr(f4(x) * f4(.1031)), fr(f4(y) * f4(.1030)); k = x * (y + f4(33.33)) + y * (x + f4(33.33)); a, c = x + k, y + k; return float(fr((a + c) * a * f4(13.7)))
at = lambda A, p: A[min(d - 1, max(0, int(p[1]))), min(w - 1, max(0, int(p[0])))]
I = np.nonzero((q[:, 0] >= 3) & (q[:, 0] < 8) & (q[:, 3] < 255) & (q[:, 2] > 28) & (np.abs(V['n'][:, 1]) < 20))[0]; key = {}
for j in I: N = V['n'][j] / 127.; key.setdefault((T[j], round(float(math.atan2(N[2], N[0])) / .06), round(float(N[0] * pos[j, 0] + N[2] * pos[j, 2]) / .5), *q[j].tolist(), int(V['n'][j, 3])), []).append(j)
out = []; bins = []; seen = set()
for js in key.values():
    js = np.array(js); u = V['uv'][js, 0] / 128.; y = V['uv'][js, 1] / 128.
    if y.min() > 1. or np.ptp(u) < 1.2: continue
    N = V['n'][js[0], [0, 2]] / 127.; N = N / np.hypot(*N); a, e = int(u.argmin()), int(u.argmax()); s = (pos[js[e]][[0, 2]] - pos[js[a]][[0, 2]]) / (u[e] - u[a])
    if abs(np.hypot(*s) - 1) > .06: continue
    o0 = pos[js[a]][[0, 2]] - s * u[a]; L = q[js[0], 2] / 4; seed = float(q[js[0], 1]); base = float(np.median(V['p'][js, 1] / 32 + 1000 - y)) + .3; g = int(V['n'][js[0], 3]); gx = L * g / 127 if g else -9; gw = 2.42 if hash_(seed, 71.) > .5 else 1.32
    bw = L / max(1., round(L / (2.5 + 1.1 * hash_(seed, seed * .37 + 3.)))); dx = (math.floor(L / bw * .4) + .5) * bw; lo, hi = u.min(), u.max(); t_ = s if (s @ [N[1], -N[0]]) > 0 else -s
    if L > 7 and lo + .5 < dx < hi - .5 and abs(dx - gx) > gw + .75:
        c = o0 + s * dx; gr = hz(c + N * .9); up = base - gr
        if -.35 < up < 1.7 and at(cov, c + N * 1.1) != 13 and at(road, c + N * .8) < 0 and (round(c[0]), round(c[1])) not in seen: seen.add((round(c[0]), round(c[1]))); room = min(dx - lo, hi - dx); out.append([round(float(c[0]), 2), round(base, 2), round(float(c[1]), 2), round(float(N[0]), 3), round(float(N[1]), 3), 0, int(r.integers(0, 4096)), round(float(room), 1), round(max(0., up), 2)])
    if g:
        c = o0 + s * gx; gr = hz(c + N * .6); out.append([round(float(c[0]), 2), round(max(base, gr), 2), round(float(c[1]), 2), round(float(N[0]), 3), round(float(N[1]), 3), 1, int(r.integers(0, 4096)), gw, 0])
        for sg in (1, -1):
            e_ = gx + sg * (gw + 1.15); k = o0 + s * e_ + N * .5
            if lo + .7 < e_ < hi - .7 and abs(e_ - dx) > 1.5 and at(cov, k + N * .4) != 13 and r.random() < .34: bins.append([round(float(k[0]), 2), round(float(k[1]), 2), round(math.atan2(N[1], N[0]), 3), round(float(r.random()), 2)]); break
TJ = json.load(open(f'{P}/town.json')); ub = 0; bd = cv2.distanceTransform((cov != 13).astype('u1'), cv2.DIST_L2, 3)
for l in TJ['lanes']:
    if l['kind'] != 'service' or len(l['p']) < 2: continue
    p = np.array(l['p'], float); S = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if S[-1] < 45 or not (3000 < p[:, 0].mean() < 5100 and 2300 < p[:, 1].mean() < 4200): continue
    for v in np.arange(r.uniform(12, 30), S[-1] - 10, 62.):
        c = np.array([np.interp(v, S, p[:, 0]), np.interp(v, S, p[:, 1])]); e = np.array([np.interp(v + 1, S, p[:, 0]), np.interp(v + 1, S, p[:, 1])]) - c; e /= max(np.hypot(*e), .01); sg = 1 if r.random() < .5 else -1; n = np.array([-e[1], e[0]]) * sg
        for f in np.arange(2.5, 9, .4):
            k = c + n * f
            if at(road, k) < -.75: break
        else: continue
        if at(cov, k) in (1, 15) and at(bd, k) > 1.4 and at(walk, k) < .3 or at(cov, k) == 1 and at(bd, k) > 1.2: out.append([round(float(k[0]), 2), round(hz(k), 2), round(float(k[1]), 2), round(float(-n[0]), 3), round(float(-n[1]), 3), 2, int(r.integers(0, 4096)), 0, 0]); ub += 1
J = json.load(open(f'{P}/web/world.json')); M = J['extra']['more']; M['bin'] = [q for q in M['bin'] if len(q) < 5] + [q + [1] for q in bins]; J['extra']['door'] = out; json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('doors', sum(q[5] == 0 for q in out), 'garages', sum(q[5] == 1 for q in out), 'with steps', sum(q[5] == 0 and q[8] > .16 for q in out), 'carts', len(bins), 'utility boxes', ub)
