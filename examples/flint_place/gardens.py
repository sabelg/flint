"""Lawns and beds inside the blocks downtown, where our ground was one big pavement: green in the County's 2025 air photo (town_green.png, 40 cm a point, turned with the streets) and not beside the kerb. python gardens.py PLACE (after drivesground.py write; from near_drives.bin) -> web/near.bin"""
import sys, os, shutil, struct, zlib, json, math, numpy as np, cv2
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; F = f'{P}/web/near.bin'; K = f'{P}/near_drives.bin'
if 'fresh' in sys.argv or not os.path.exists(K): shutil.copy(F, K)
b = open(K, 'rb').read(); n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; p = 4 + n * 8; B = []
for h in H: B.append(b[p:p + h[1]]); p += h[1]
raw = lambda k: np.cumsum(np.frombuffer(zlib.decompress(B[k]), 'u1').reshape(D, W), axis=1, dtype='u1'); sdf = lambda k: raw(k).astype('f4') * .063 - 128 * .063
road, walk = sdf(0), sdf(1); c = np.frombuffer(zlib.decompress(B[4]), 'u1').reshape(D, W).copy(); G = cv2.imread(f'{P}/town_green.png', 0); TH = math.radians(15.6); x0, z0, x1, z1 = 3640, 2960, 4760, 4010; S = 4
u = (np.arange((x1 - x0) * S) + .5) / S + x0 - 4200; v = (np.arange((z1 - z0) * S) + .5) / S + z0 - 3485; U, V = np.meshgrid(u, v); mx = ((math.cos(TH) * U + math.sin(TH) * V + 440) / .4 - .5).astype('f4'); my = ((-math.sin(TH) * U + math.cos(TH) * V + 400) / .4 - .5).astype('f4')
g = cv2.remap(G, mx, my, cv2.INTER_LINEAR, borderValue=0) > 127; big = lambda a: cv2.resize(a[z0:z1, x0:x1], None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR)
rd = big(road); wall = cv2.resize((c[z0:z1, x0:x1] == 13).astype('u1'), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST) > 0; wk = big(walk)
g = cv2.morphologyEx(cv2.morphologyEx(g.astype('u1'), cv2.MORPH_CLOSE, np.ones((5, 5), 'u1')), cv2.MORPH_OPEN, np.ones((7, 7), 'u1')); mall = np.zeros(G.shape, 'u1') # the brick malls, tenths of metres in the turned picture
for a in ((2590, 3690, 3640, 3905), (2560, 3905, 2755, 4262), (2325, 4222, 2755, 4272), (2630, 4262, 2765, 4800), (2750, 4585, 3690, 4815), (3596, 4796, 3800, 5110)): mall[a[1] // 4:a[3] // 4, a[0] // 4:a[2] // 4] = 1
mb = cv2.remap(mall, mx, my, cv2.INTER_NEAREST, borderValue=0) > 0; ms = mb[S // 2::S, S // 2::S]; brick = np.zeros((D, W), bool); brick[z0:z1, x0:x1] = ms; brick &= (c != 13) & (walk > .1) & (road < 0); brick |= c == 14
g &= (rd < -3.4) & (wk > .2) & ~mb & ~(cv2.resize(brick[z0:z1, x0:x1].astype('u1'), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST) > 0) # the pavement along the street, 3.4 m, stays
m, lab, st, _ = cv2.connectedComponentsWithStats(g, connectivity=4); ok = st[:, 4] > 8 * S * S; ok[0] = False; g = ok[lab]; g = cv2.GaussianBlur(g.astype('f4'), (0, 0), 2.6) > .5
e = (cv2.distanceTransform(g.astype('u1'), cv2.DIST_L2, 5) - cv2.distanceTransform((~g).astype('u1'), cv2.DIST_L2, 5)) / S; e = cv2.resize(e, (x1 - x0, z1 - z0), interpolation=cv2.INTER_AREA)
w2 = walk.copy(); w2[z0:z1, x0:x1] = np.minimum(walk[z0:z1, x0:x1], -e); ch = w2 < walk - .01; t = (w2 < 0) & (walk > 0) & (c != 13); c[t] = 1; new = int((brick & (c != 14)).sum()); c[brick] = 14
q = np.where(ch, np.clip(np.round(w2 / .063 + 128), 0, 255).astype('u1'), raw(1)); d = q.copy(); d[:, 1:] = q[:, 1:] - q[:, :-1]
for k, a in ((1, d), (4, c)): B[k] = zlib.compress(a.tobytes(), 9); H[k] = (W * D, len(B[k]))
open(F, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(B)); print('garden instead of pavement', int(t.sum()), 'square metres; new brick', new)
