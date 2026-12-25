"""Streets, lots, walks and driveways as the City drew them (citymap.py): exact edges in the ground map. python cityground.py PLACE   (after newhouses.py, before rebuild.sh)
Asphalt: pavement and paved parking. Paving: walks and driveways. Our own lanes and patios stay where the City drew nothing."""
import sys, json, struct, zlib, collections, numpy as np, cv2
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; V = f'{P}/raw/city/v/'; K = 4; T = 512; M = 16
def shapes(n, f=lambda o: True): return [[np.array(q)[:, :2] for q in o['p'] if len(q) > 3] for o in json.load(open(V + n + '.json')) if f(o)]
lay = lambda o: o['a'].get('LAYER') or ''
road_ = shapes('pavement', lambda o: 'DIRT' not in lay(o)) + shapes('parking', lambda o: 'DIRT' not in lay(o)); walk_ = shapes('walks'); drive_ = shapes('driveways', lambda o: 'DIRT' not in lay(o))
G = json.load(open(V + 'fairways.json'))
def box(S): return np.array([[*np.min([q.min(0) for q in s], 0), *np.max([q.max(0) for q in s], 0)] if s else [1e9, 1e9, -1e9, -1e9] for s in S])
B = {k: (s, box(s)) for k, s in dict(road=road_, walk=walk_, drive=drive_).items()}
def paint(m, L, x0, z0, k):
    S, b = L
    for i in np.nonzero((b[:, 0] < x0 + m.shape[1] / k) & (b[:, 2] > x0) & (b[:, 1] < z0 + m.shape[0] / k) & (b[:, 3] > z0))[0]:
        t = np.zeros_like(m); cv2.fillPoly(t, [np.round(((q - [x0, z0]) * k - .5) * 16).astype('i4') for q in S[i]], 1, shift=4); m |= t
    return m
dt = lambda m: cv2.distanceTransform(m, cv2.DIST_L2, 5) / K
def load(F):
    b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; p = 4 + n * 8; o = []
    for h in H: o.append(b[p:p + h[1]]); p += h[1]
    return H, o
un = lambda z: np.cumsum(np.frombuffer(zlib.decompress(z), 'u1').reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063
def pack(a): v = np.clip(np.round(a / .063 + 128), 0, 255).astype('u1'); d = v.copy(); d[:, 1:] -= v[:, :-1]; return zlib.compress(d.tobytes(), 9)
# a driveway that our map has as a lane of asphalt stays one
H0, o0 = load(f'{P}/near_drives.bin'); r0 = un(o0[0]); lane = []
for s in drive_:
    a = np.concatenate(s); x0, z0 = np.maximum(0, a.min(0).astype(int) - 1); x1, z1 = np.minimum([W, D], a.max(0).astype(int) + 2)
    if x1 - x0 < 2 or z1 - z0 < 2: lane.append(False); continue
    m = np.zeros((z1 - z0, x1 - x0), 'u1'); cv2.fillPoly(m, [np.round((q - [x0, z0] - .5) * 16).astype('i4') for q in s], 1, shift=4); lane.append(bool(m.any()) and (r0[z0:z1, x0:x1] > 0)[m > 0].mean() > .45)
B['road'] = ((r := road_ + [s for s, l in zip(drive_, lane) if l]), box(r)); B['drive'] = ((r := [s for s, l in zip(drive_, lane) if not l]), box(r)); print('driveways of asphalt', sum(lane), 'paved', len(lane) - sum(lane))
kind = {}; LN = [np.array(p, float).reshape(-1, 2) for nm, p in json.load(open(f'{P}/web/world.json'))['streets'] if not any(k in nm for k in ('Trail', 'Path', 'Bike'))]; LB = np.array([[*q.min(0), *q.max(0)] for q in LN])
for F in (f'{P}/near_drives.bin', f'{P}/near_base.bin', f'{P}/web/near.bin'):
    H, o = load(F); road, walk = un(o[0]), un(o[1]); c = np.frombuffer(zlib.decompress(o[4]), 'u1').reshape(D, W).copy(); nr, nw, nc = road.copy(), walk.copy(), c.copy(); st = collections.Counter()
    for z in range(0, D, T):
        for x in range(0, W, T):
            z0, x0, z1, x1 = max(0, z - M), max(0, x - M), min(D, z + T + M), min(W, x + T + M); sh = ((z1 - z0) * K, (x1 - x0) * K); up = lambda a: cv2.resize(a[z0:z1, x0:x1].astype('f4'), sh[::-1], interpolation=cv2.INTER_LINEAR)
            CR, CW, DR = [paint(np.zeros(sh, 'u1'), B[k], x0, z0, K) for k in ('road', 'walk', 'drive')]
            if not (CR.any() or CW.any() or DR.any()): continue
            hs = cv2.resize(np.uint8(c[z0:z1, x0:x1] == 13), sh[::-1], interpolation=cv2.INTER_NEAREST); mall = cv2.resize(np.uint8(np.isin(c[z0:z1, x0:x1], (14, 10, 11, 12))), sh[::-1], interpolation=cv2.INTER_NEAREST)
            CR &= 1 - hs & 1 - mall; O = np.uint8(up(road) > 0); far = O & np.uint8(dt(1 - CR) > 5.) if CR.any() else O; keep = far | O & np.uint8(dt(1 - far) < 6.4) if far.any() else far; ways = np.zeros(sh, 'u1'); [cv2.polylines(ways, [np.round(((LN[i] - [x0, z0]) * K - .5) * 16).astype('i4')], False, 1, int(4.6 * K), cv2.LINE_8, 4) for i in np.nonzero((LB[:, 0] < x1) & (LB[:, 2] > x0) & (LB[:, 1] < z1) & (LB[:, 3] > z0))[0]]; R = CR | keep | (ways & O & (1 - hs) & (1 - mall))
            known = CR | CW | DR; OW = np.uint8(up(walk) > 0) & (1 - np.uint8(cv2.erode(O, np.ones((9, 9), 'u1')))); fw = OW & np.uint8(dt(1 - known) > 1.6); kw = fw | OW & np.uint8(dt(1 - fw) < 2.2) if fw.any() else fw; Wk = (CW | DR | kw | mall & OW) & (1 - R) & (1 - hs) | np.uint8(dt(R) > 1.75)
            sd = lambda m: np.minimum(dt(m), 8.) - np.minimum(dt(1 - m), 8.) if m.any() else np.full(sh, -8., 'f4')
            dn = lambda a: cv2.resize(a, (x1 - x0, z1 - z0), interpolation=cv2.INTER_AREA)
            a, h = z - z0, x - x0; s_ = np.s_[z:min(D, z + T), x:min(W, x + T)]; q_ = np.s_[a:a + s_[0].stop - z, h:h + s_[1].stop - x]; near_ = dn(np.uint8(dt(1 - known) < 7).astype('f4'))[q_] > .5 if known.any() else np.zeros((1, 1), bool)
            rn, wn = dn(sd(R))[q_], dn(sd(Wk))[q_]; nr[s_] = np.where(near_, rn, road[s_]); nw[s_] = np.where(near_, wn, walk[s_]); pv = (dn((DR | CW).astype('f4'))[q_] > .5); k = c[s_].copy(); t = near_ & (k != 13) & (k != 14)
            was = (road[s_] > 0) | (walk[s_] > 0); now = (rn > 0) | (wn > 0); left = t & was & ~now & np.isin(k, (0, 7, 8, 10, 15)); k[left] = 1; newp = t & pv & (rn <= 0) & np.isin(k, (0, 1, 2, 6, 7, 8)); k[newp] = 15; nc[s_] = k; st['new asphalt'] += int((near_ & (rn > 0) & (road[s_] <= 0)).sum()); st['asphalt taken away'] += int((near_ & (rn <= 0) & (road[s_] > 0)).sum()); st['new paving'] += int(newp.sum()); st['back to garden'] += int(left.sum())
    if not kind:  # what each part of a golf course is in our map
        for t in ('fairway', 'green', 'sand', 'tee'):
            m = np.zeros((D, W), 'u1'); [cv2.fillPoly(m, [np.round((np.array(q)[:, :2] - .5) * 16).astype('i4') for q in g['p']], 1, shift=4) for g in G if g['a'].get('TYPE') == t]; kind[t] = m > 0; print(t, int(m.sum()), collections.Counter(c[m > 0].tolist()).most_common(4))
    H[0] = (W * D, len(z := pack(nr))); o[0] = z; H[1] = (W * D, len(z := pack(nw))); o[1] = z; z = zlib.compress(nc.tobytes(), 9); H[4] = (W * D, len(z)); o[4] = z
    open(F, 'wb').write(struct.pack('<I', len(o)) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(o)); print(F, dict(st))
