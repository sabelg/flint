"""python faceground.py PLACE [write] : the ground map learns what facades.py changed: no wall where a phantom house stood (clear), a wall where a cottage was added (part h). After it: bake_small.py"""
import sys, struct, zlib, json, re, numpy as np
P = sys.argv[1]; F = f'{P}/web/near.bin'; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; p = 4 + n * 8; B = []
for h in H: B.append(b[p:p + h[1]]); p += h[1]
c = np.frombuffer(zlib.decompress(B[4]), 'u1').reshape(D, W).copy(); J = json.load(open(f'{P}/web/world.json')); fr = J['extra']['facades']; names = [l[2:].split('|') for l in open(f'{P}/facades.txt') if l.startswith('F ')]; ch = 0
Z, X = np.mgrid[0:D, 0:W]
for f, q in zip(fr, names):
    cx, cz, nx, nz, w = f[:5]; x0, x1, z0, z1 = int(cx - 45), int(cx + 45), int(cz - 45), int(cz + 45); x = X[z0:z1, x0:x1] + .5 - cx; z = Z[z0:z1, x0:x1] + .5 - cz; o = x * nx + z * nz; u = x * nz - z * nx + w / 2; s = c[z0:z1, x0:x1]; k = re.search(r'clear (\S+)', ''.join(q[6:]) )
    wd = re.search(r'wide (\S+)', ''.join(q[6:])); wd = float(wd[1]) if wd else 0
    if k: m = (o > .5) & (o < float(k[1])) & (u > -.4 - wd) & (u < w + .4 + wd) & (s == 13); s[m] = 15; ch += int(m.sum()); print(q[0], 'freed', int(m.sum()))
    for a in f[9]:
        if a[0] == 'h': m = (o < .2) & (o > -a[3]) & (u > a[1]) & (u < a[2]) & (s != 13); s[m] = 13; ch += int(m.sum()); print(q[0], 'solid', int(m.sum()))
        if a[0] == 'e' and a[5] < -3 and a[3] < .5: m = (o < .2) & (o > a[5]) & (u > a[1]) & (u < a[2]) & (s != 13); s[m] = 13; ch += int(m.sum()); print(q[0], 'solid', int(m.sum()))
print('squares changed', ch)
if 'write' in sys.argv: B[4] = zlib.compress(c.tobytes(), 9); H[4] = (W * D, len(B[4])); open(F, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(B))
