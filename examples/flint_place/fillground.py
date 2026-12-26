"""python fillground.py PLACE x0 z0 x1 z1 : fills a hole (an old building pit) in the heights: the inside becomes a smooth skin between the edges
python fillground.py PLACE pits : the same for every line `x0 z0 x1 z1` of PLACE/pits.txt, in the first ground (land_first.bin) and in raster.npz; heights over the ground shrink by as much"""
import sys, json, struct, zlib, numpy as np
if sys.argv[2] == 'pits':
    import os, subprocess
    P = sys.argv[1]; f = f'{P}/raster.npz'; Z = dict(np.load(f)); G, H = Z['G'], Z['H']; first = f'{P}/land_first.bin' if os.path.exists(f'{P}/land_first.bin') else f'{P}/web/land.bin'
    for l in open(f'{P}/pits.txt'):
        l = l.split('%')[0].split()
        if len(l) < 4: continue
        x0, z0, x1, z1 = [int(float(v)) for v in l[:4]]; a = G[z0:z1 + 1, x0:x1 + 1].astype('f8'); was = a.copy(); a[1:-1, 1:-1] = a[[0, -1]].mean()
        for _ in range(6000): a[1:-1, 1:-1] = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4
        d = a - was
        if np.abs(d).max() < .05: print('filled already', l[:4]); continue
        G[z0:z1 + 1, x0:x1 + 1] = a; up = np.kron(d, np.ones((2, 2))); q = H[z0 * 2:z1 * 2 + 2, x0 * 2:x1 * 2 + 2]; q[:] = np.where(q != 0, np.maximum(q - up, 0), 0); print('pit', l[:4], 'filled by', round(float(d.max()), 1), 'm')
        subprocess.run([sys.executable, __file__, P, *l[:4], first], check=True)
    np.savez(f, **Z); sys.exit()
P = sys.argv[1]; F = sys.argv[6] if len(sys.argv) > 6 else f'{P}/web/land.bin'; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []; S = json.load(open(f'{P}/web/world.json'))['scale']
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
d = (o[0].astype('u4') | (o[1].astype('u4') << 8)).reshape(D // 2, W // 2).astype('u2'); d[:, 0] = np.cumsum(d[:, 0], dtype='u2'); h = np.cumsum(d, axis=1, dtype='u2').astype('i4')
x0, z0, x1, z1 = [int(float(v) / 2) for v in sys.argv[2:6]]; a = h[z0:z1 + 1, x0:x1 + 1].astype('f8'); was = a.copy(); a[1:-1, 1:-1] = a[[0, -1]].mean()
for _ in range(4000): a[1:-1, 1:-1] = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4
h[z0:z1 + 1, x0:x1 + 1] = np.round(a / 2) * 2; print('changed by', round(float((a - was).min() * S), 2), 'to', round(float((a - was).max() * S), 2), 'm')
e = h.copy(); e[:, 1:] -= h[:, :-1]; e[1:, 0] -= h[:-1, 0]; e = np.uint16(e & 65535); z = [zlib.compress(np.uint8(k).tobytes(), 9) for k in (e & 255, e >> 8)]
open(F, 'wb').write(struct.pack('<I', 2) + b''.join(struct.pack('<II', e.size, len(k)) for k in z) + b''.join(z))
