"""Driveways, parking pads and patios from the County's 2025 air photo: garden squares that are paved in the photo become paving. python drivesground.py PLACE [write]; after it bake_small.py and quick.sh"""
import sys, struct, zlib, json, numpy as np, cv2, air
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; F = f'{P}/web/near.bin'; b = open(f'{P}/near_base.bin' if __import__('os').path.exists(f'{P}/near_base.bin') else F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; p = 4 + n * 8; B = []
for h in H: B.append(b[p:p + h[1]]); p += h[1]
sdf = lambda k: np.cumsum(np.frombuffer(zlib.decompress(B[k]), 'u1').reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063
c = np.frombuffer(zlib.decompress(B[4]), 'u1').reshape(D, W).copy(); road, walk, path = sdf(0), sdf(1), sdf(2); A = air.Air(P, 0); part = np.zeros((D, W), 'f4'); known = np.zeros((D, W), 'f4'); S = 256; garden = c == 1; M = .25; q = int(1 / M)
for z in range(0, D, S):
    for x in range(0, W, S):
        if garden[z:z + S, x:x + S].sum() < 40: continue
        im = A.patch(x + S / 2, z + S / 2, 0, S, S, M).astype('f4'); hi, lo = im.max(-1), im.min(-1); lit = (hi > 96); grey = lit & ((hi - lo) < .19 * hi) & (im[..., 1] < 1.03 * np.maximum(im[..., 0], im[..., 2])); f = lambda m: m.reshape(S, q, S, q).mean((1, 3)); g, k = f(grey.astype('f4')), f(lit.astype('f4')); h_, w_ = min(S, D - z), min(S, W - x); part[z:z + S, x:x + S] = g[:h_, :w_]; known[z:z + S, x:x + S] = k[:h_, :w_]
pav = garden & (known > .35) & (part > .62 * known); dark = garden & (known <= .35); solid = pav | (road > -.4) | (walk > -.3)
near = cv2.blur((pav).astype('f4'), (5, 5)); pav |= dark & (near > .42); pav = cv2.morphologyEx(pav.astype('u1'), cv2.MORPH_OPEN, np.ones((2, 2), 'u1')) > 0; pav = garden & (cv2.morphologyEx(pav.astype('u1'), cv2.MORPH_CLOSE, np.ones((3, 3), 'u1')) > 0)
wall = c == 13; m, lab, st, _ = cv2.connectedComponentsWithStats((pav).astype('u1'), connectivity=4); touch = cv2.dilate(((road > -.6) | (walk > -.4) | wall).astype('u1'), np.ones((3, 3), 'u1')) > 0; ok = np.zeros(m, bool); ok[np.unique(lab[touch])] = True; ok[0] = False; ok &= st[:, 4] >= 9; new = ok[lab]
core = new & (road < -1.7) & (walk < -1.3); m2, l2, s2, _ = cv2.connectedComponentsWithStats(core.astype('u1'), connectivity=4); k2 = s2[:, 4] >= 6; k2[0] = False; core = k2[l2]; new &= cv2.dilate(core.astype('u1'), np.ones((5, 5), 'u1')) > 0  # not the thin verge beside a kerb
print('paved squares', int(new.sum()), 'in', int(ok.sum()), 'pieces; garden left', int(garden.sum() - new.sum())); c[new] = 15
# the edge as a distance to the pavement's own line, so that it is drawn as smooth as a sidewalk's
wn = walk.copy()
for z in range(0, D, 512):
    for x in range(0, W, 512):
        z0, z1, x0, x1 = max(0, z - 12), min(D, z + 524), max(0, x - 12), min(W, x + 524); m = new[z0:z1, x0:x1]
        if not m.any(): continue
        m = m | (road[z0:z1, x0:x1] > -.2) & (cv2.dilate(m.astype('u1'), np.ones((3, 3), 'u1')) > 0) | wall[z0:z1, x0:x1] & (cv2.dilate(m.astype('u1'), np.ones((3, 3), 'u1')) > 0)
        u = cv2.GaussianBlur(cv2.resize(m.astype('f4'), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR), (0, 0), 3.4) > .5; e = (cv2.distanceTransform(u.astype('u1'), cv2.DIST_L2, 5) - cv2.distanceTransform((~u).astype('u1'), cv2.DIST_L2, 5)) / 4; e = cv2.resize(e, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA); a, h = z - z0, x - x0; k = e[a:a + 512, h:h + 512]; t = wn[z:z + 512, x:x + 512]; t[:] = np.maximum(t, k[:t.shape[0], :t.shape[1]])
if 'write' in sys.argv:
    q = np.clip(np.round(wn / .063 + 128), 0, 255).astype('u1'); o = np.frombuffer(zlib.decompress(B[1]), 'u1').reshape(D, W); o = np.cumsum(o, axis=1, dtype='u1'); q = np.where(wn > walk + .01, q, o); g = q.copy(); g[:, 1:] = q[:, 1:] - q[:, :-1]
    for k, a in ((1, g), (4, c)): B[k] = zlib.compress(a.tobytes(), 9); H[k] = (W * D, len(B[k]))
    open(F, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(B))
