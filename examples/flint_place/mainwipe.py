"""Take the simple yellow middle line off Main Street in near.bin, where mainroad.py paints the real one: python mainwipe.py PLACE (then bake_small.py)"""
import sys, struct, zlib, json, numpy as np, cv2
sys.argv = sys.argv[:2]; from mainstrip import axis
P = sys.argv[1]; F = f'{P}/web/near.bin'; b = open(F, 'rb').read(); n = struct.unpack('<I', b[:4])[0]; H = [struct.unpack('<II', b[4 + i * 8:12 + i * 8]) for i in range(n)]; o = 4 + n * 8; B = []
for raw, c in H: B.append(b[o:o + c]); o += c
C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; a = np.frombuffer(zlib.decompress(B[3]), 'u1').reshape(D, W); a = np.cumsum(a, 1, dtype='u1').copy(); m = np.zeros((D, W), 'u1'); m[:] = 1;  # streetpaint.py and mainroad.py paint every line now
print('dots of line taken off', int(((a < 255) & (m > 0)).sum())); a[m > 0] = 255
B[3] = zlib.compress(np.uint8(np.diff(a.astype('i2'), axis=1, prepend=0) & 255).tobytes(), 9); H[3] = (W * D, len(B[3])); open(F, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(B))
# the brick pavement before the Hotel Jerome, the Aspen Times and the pharmacy, and the red one along the Courthouse
c = np.frombuffer(zlib.decompress(B[4]), 'u1').reshape(D, W).copy(); A = axis(); S = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]; d = np.gradient(A, axis=0); d /= np.hypot(*d.T)[:, None]; n_ = np.c_[-d[:, 1], d[:, 0]]; un = lambda i: np.cumsum(np.frombuffer(zlib.decompress(B[i]), 'u1').reshape(D, W), 1, dtype='u1'); rd, wk = un(0), un(1); hit = 0
for s0, s1, v0, v1 in json.load(open(f'{P}/mainroad.json')).get('brick', []):
    for s in np.arange(s0, s1, .4):
        i = int(np.searchsorted(S, s))
        for v in np.arange(v0, v1, .4):
            x, z = (A[i] + n_[i] * v).astype(int)
            if rd[z, x] < 128 and c[z, x] != 13 and c[z, x] != 14 and wk[z, x] > 118: c[z, x] = 14; hit += 1
B[4] = zlib.compress(c.tobytes(), 9); H[4] = (W * D, len(B[4])); open(F, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(B)); print('brick squares', hit)
