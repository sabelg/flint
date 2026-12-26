"""What really stands on the roofs: machines, vents, skylights, chimneys and stair houses where the City's laser scan of 2024 measured them. python roofs.py PLACE [look] (after facades.py; scan.py made the maps)"""
import sys, os, glob, json, math, numpy as np, cv2, town_io
from scipy import ndimage as nd
P = sys.argv[1]; G = .25; W, V, ii, pos, _, old = town_io.load(P); low = W['low']; ii = np.array(ii); rel = ii.copy()
for q in W['tiles']: ii[q[3]:q[3] + q[4]] += q[2]
T = pos[ii.reshape(-1, 3)]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2; up = np.abs(n[:, 1]) / (2 * A + 1e-9)
raw = [np.reshape(p[1], (-1, 3, 3)) for f in W['extra']['facades'] for p in f[9] if p[0] == 'R' and len(p[1])]; R0 = np.concatenate([T[(up > .25) & (A > .02)] - [0, low, 0], *raw])
def ours(x0, z0, N):
    """the highest of our own roofs in every cell, metres above low"""
    R = np.zeros(N, 'f4'); a, b = R0[:, :, [0, 2]].min(1), R0[:, :, [0, 2]].max(1); S = R0[(b[:, 0] > x0) & (a[:, 0] < x0 + N[1] * G) & (b[:, 1] > z0) & (a[:, 1] < z0 + N[0] * G)]
    for p in S:
        u, v = (p[:, 0] - x0) / G, (p[:, 2] - z0) / G; i0, i1, j0, j1 = int(max(0, u.min())), int(min(N[1] - 1, u.max())) + 1, int(max(0, v.min())), int(min(N[0] - 1, v.max())) + 1; d = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
        if i1 <= i0 or j1 <= j0 or abs(d) < 1e-6: continue
        X, Y = np.meshgrid(np.arange(i0, i1) + .5, np.arange(j0, j1) + .5); s = ((v[1] - v[2]) * (X - u[2]) + (u[2] - u[1]) * (Y - v[2])) / d; t = ((v[2] - v[0]) * (X - u[2]) + (u[0] - u[2]) * (Y - v[2])) / d; q = R[j0:j1, i0:i1]; k = (s >= -.01) & (t >= -.01) & (s + t <= 1.01); q[k] = np.maximum(q[k], (s * p[0, 1] + t * p[1, 1] + (1 - s - t) * p[2, 1])[k])
    return R
out = []; seen = []
for f in sorted(glob.glob(f'{P}/scan/*.npz')):
    Z = np.load(f); h = Z['h'].astype('f4') / 100; k = Z['k']; x0, z0 = Z['o']; N = h.shape; R = ours(x0, z0, N); hole = (h == 0) & (nd.grey_dilation(h, 3) > 0); h = np.where(hole, nd.maximum_filter(h, 3), h); own = R > 0; on = nd.binary_closing(k > 0, np.ones((5, 5))) & own; seen.append((x0, z0, x0 + N[1] * G, z0 + N[0] * G))
    med = nd.median_filter(np.where(on, h, 0), 13); lo = nd.grey_opening(np.where(on, h, 0), (29, 29)); c1 = (h - med > .42) & on; c2 = (h - lo > .42) & on & (nd.maximum_filter(lo, 9) - nd.minimum_filter(lo, 9) < 1.2)
    for c in (c2, c1):
        c = nd.binary_opening(c, np.ones((2, 2))); L, m = nd.label(c, np.ones((3, 3))); obj = nd.find_objects(L); cnt = 0
        for e, s in enumerate(obj):
            a_ = (L[s] == e + 1); ar = a_.sum() * G * G
            if ar < .25 or ar > 90 or max(a_.shape) * G > 14: continue
            s2 = tuple(slice(max(0, q.start - 6), q.stop + 6) for q in s); a = L[s2] == e + 1; near = nd.binary_dilation(a, np.ones((3, 3)), 1); ring = nd.binary_dilation(near, np.ones((3, 3)), 4) & ~near; rc = ring & (k[s2] > 0) & own[s2]
            if rc.sum() < .55 * ring.sum(): continue
            y, x = np.nonzero(rc); hr = h[s2][rc]; M = np.c_[x, y, np.ones(len(x))]; w = np.ones(len(x), bool)
            for _ in range(3): B = np.linalg.lstsq(M[w], hr[w], rcond=None)[0]; e_ = hr - M @ B; w = np.abs(e_) < max(.18, 1.6 * np.median(np.abs(e_)))
            if w.sum() < 8 or w.mean() < .5: continue
            res = float(np.std(e_[w])); y, x = np.nonzero(a); hb = h[s2][a]; H = float(np.percentile(hb - np.c_[x, y, np.ones(len(x))] @ B, 80)); slope = float(np.hypot(B[0], B[1]) / G)
            if res > .22 or not .35 < H < 5: continue
            (cx, cy), (w_, d_), an = cv2.minAreaRect(np.float32(np.c_[x + .5, y + .5])); w_, d_ = max(w_ + .7, 1.6) * G, max(d_ + .7, 1.6) * G
            if ar / (w_ * d_) < .5: continue
            xx, zz = x0 + (s2[1].start + cx) * G, z0 + (s2[0].start + cy) * G; b = float(np.median(R[s2][a & own[s2]])) if (a & own[s2]).any() else 0
            if any(abs(q[0] - xx) < (q[3] + w_) / 2 and abs(q[2] - zz) < (q[4] + d_) / 2 for q in out[-400:]): continue
            out.append([xx, b, zz, w_, d_, H, math.radians(an), slope, float(B @ [cx, cy, 1]) - b]); cnt += 1
        print(f[-14:-4], 'found', cnt)
def inscan(x, z): return any(a < x < c and b < z < d for a, b, c, d in seen)
# the chimneys and machines that were only guessed go wherever the scan has looked
ti = rel.reshape(-1, 3); own_t = np.zeros(len(ti), 'i4')
for j, q in enumerate(W['tiles']): own_t[q[3] // 3:(q[3] + q[4]) // 3] = j
q0 = V['q'][ii.reshape(-1, 3)[:, 0]]; side = (q0[:, 0] == 5) & (q0[:, 2] == 4) & (q0[:, 3] == 60); lid = np.zeros(len(ti), bool); e = np.nonzero(side[:-1] & ~side[1:])[0] + 1
for j in e: lid[j:j + 2] = q0[j:j + 2, 0] == 12
sc = np.zeros(len(ti), bool); mid = T.mean(1)
for a, b, c, d in seen: sc |= (mid[:, 0] > a) & (mid[:, 0] < c) & (mid[:, 2] > b) & (mid[:, 2] < d)
keep = ~((side | lid) & sc); print('guessed chimneys away', int((~keep).sum()) // 10)
tiles = {}; roof = [q for q in W['extra']['roof'] if q[5] == 3 or not inscan(q[0], q[2])]; was = len(W['extra']['roof']); cnt = dict(box=0, chimney=0, hvac=0, skylight=0, pipe=0); key = {(q[0], q[1]): j for j, q in enumerate(W['tiles'])}
def block(x, y0, y1, z, w, d, a, st, seed):
    j = key.get((int(x // 512) * 512 + 256, int(z // 512) * 512 + 256))
    if j is None: return
    ca, sa = math.cos(a), math.sin(a); co = [(x + ca * u * w / 2 - sa * v * d / 2, z + sa * u * w / 2 + ca * v * d / 2) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; t = tiles.setdefault(j, ([], [])); ox, oz = W['tiles'][j][:2]
    def quad(P4, nn, uv, q):
        n0 = len(t[0]); t[0].extend(((round((p[0] - ox) * 64), round(p[1] * 32 - 32000), round((p[2] - oz) * 64), 0), (*[round(e * 127) for e in nn], 0), tuple(max(0, min(65535, round(e * 128))) for e in c), q) for p, c in zip(P4, uv)); a_, b_, c_ = (np.array(p) for p in P4[:3]); f = np.cross(b_ - a_, c_ - a_) @ np.array(nn); t[1].extend([n0, n0 + 1, n0 + 2, n0, n0 + 2, n0 + 3] if f > 0 else [n0, n0 + 2, n0 + 1, n0, n0 + 3, n0 + 2])
    for i in range(4):
        p, q = co[i], co[(i + 1) % 4]; l = math.hypot(q[0] - p[0], q[1] - p[1]); nn = ((p[0] + q[0]) / 2 - x, 0, (p[1] + q[1]) / 2 - z); L = math.hypot(nn[0], nn[2]); nn = (nn[0] / L, 0, nn[2] / L); h = y1 - y0
        quad([(p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1])], nn, [(0, .36), (l, .36), (l, .36 + h), (0, .36 + h)], (st, seed, 4, 60) if st < 8 else (st, seed, 0, 0))
    quad([(p[0], y1, p[1]) for p in co], (0, 1, 0), [(0, 0)] * 4, (12, seed, 0, 0)); 
for x, b, z, w, d, H, a, slope, off in out:
    if b < 2: continue
    ar = w * d; seed = int(abs(x * 7 + z * 13)) % 250 + 1; rs = round(seed / 251, 2)
    if d > w: w, d, a = d, w, a + math.pi / 2
    if slope > .15:
        if ar > .45 and H > .55: block(x, b - .9 - slope, b + H, z, min(w, 2.4), min(d, 1.6), a, (0, 5, 0, 1)[seed % 4] if ar > .7 else 5, seed); cnt['chimney'] += 1
        else: roof.append([round(x, 2), round(b - .1, 2), round(z, 2), round(a, 2), rs, 4, round(min(H, 1.5), 2)]); cnt['pipe'] += 1
    elif ar < .75: roof.append([round(x, 2), round(b, 2), round(z, 2), round(a, 2), rs, 4, round(min(H, 1.9), 2)]); cnt['pipe'] += 1
    elif H < .62 and ar < 9 and w / d < 3: roof.append([round(x, 2), round(b, 2), round(z, 2), round(a, 2), rs, 2, round(min(1.8, max(.5, math.sqrt(ar / 2.9))), 2)]); cnt['skylight'] += 1
    elif 1.4 < ar < 9 and .7 < H < 2.4 and w / d < 2.3: roof.append([round(x, 2), round(b, 2), round(z, 2), round(a, 2), rs, 0, round(min(1.7, max(.5, math.sqrt(ar / 3.4))), 2)]); cnt['hvac'] += 1
    else: block(x, b - .3, b + H, z, w, d, a, 12, seed); cnt['box'] += 1
W['extra']['roof'] = roof; nv = []; ni = []; vo = io = 0
for j, q in enumerate(W['tiles']):
    e_ = W['tiles'][j + 1][2] if j + 1 < len(W['tiles']) else len(V); v = V[q[2]:e_]; i_ = ti[(own_t == j) & keep].ravel()
    if j in tiles: a = np.array(tiles[j][0], V.dtype); i_ = np.r_[i_, np.array(tiles[j][1]) + len(v)]; v = np.r_[v, a]; q[6] = max(q[6], low + float((a['p'][:, 1].max() + 32000) / 32))
    q[2], q[3], q[4] = vo, io, len(i_); vo += len(v); io += len(i_); nv.append(v); ni.append(i_)
V2 = np.ascontiguousarray(np.concatenate(nv)); I2 = np.concatenate(ni).astype('i8'); z_ = np.diff(np.r_[0, I2]); z_ = ((z_ << 1) ^ (z_ >> 63)).astype('<u4'); W['vertices'], W['indices'] = len(V2), len(I2); town_io.save(P, V2, old, np.ascontiguousarray(z_.view('u1').reshape(-1, 4).T).tobytes()); json.dump(W, open(f'{P}/web/world.json', 'w'), separators=(',', ':'), ensure_ascii=False)
print('on the roofs', cnt, 'things', was, '->', len(roof), 'triangles', len(ti), '->', len(I2) // 3)
