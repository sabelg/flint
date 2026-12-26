"""python3 slim.py PLACE : heights keep 2.6 cm near streets, trails and houses and 10 cm out in the open; the file gets a third smaller."""
import struct, zlib, numpy as np, cv2, json, sys, os
P = sys.argv[1]; F = f'{P}/web/land.bin'; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
d = (o[0].astype('u4') | (o[1].astype('u4') << 8)).reshape(D // 2, W // 2).astype('u2'); d[:, 0] = np.cumsum(d[:, 0], dtype='u2'); h = np.cumsum(d, axis=1, dtype='u2'); Z = np.load(f'{P}/raster.npz'); big = (D * 2, W * 2); un = lambda k: np.unpackbits(Z[k])[:big[0] * big[1]].reshape(big)
m = (cv2.resize((un('road') | un('walk') | un('brick') | un('path')).astype('f4'), (W // 2, D // 2), interpolation=cv2.INTER_AREA) > 0).astype('u1')
if os.path.exists(f'{P}/cityfoot.npy'): m[cv2.resize((np.load(f'{P}/cityfoot.npy') > 0).astype('f4'), (W // 2, D // 2), interpolation=cv2.INTER_AREA) > 0] = 1
near = cv2.dilate(m, np.ones((13, 13), 'u1')) > 0; q = lambda s: np.minimum((h.astype('i4') + s // 2) // s * s, 65535); h = np.where(near, q(2), q(8)).astype('i4'); e = h.copy(); e[:, 1:] -= h[:, :-1]; e[1:, 0] -= h[:-1, 0]; e = np.uint16(e & 65535)
z = [zlib.compress(np.uint8(k).tobytes(), 9) for k in (e & 255, e >> 8)]; raw = [e.size] * 2; out = struct.pack('<I', 2) + b''.join(struct.pack('<II', *(struct.unpack_from('<I', b, 4 + i * 8)[0], len(z[i]))) for i in range(2)) + b''.join(z); open(F, 'wb').write(out); print('land.bin', round(len(b) / 1e6, 2), '->', round(len(out) / 1e6, 2), 'MB')
