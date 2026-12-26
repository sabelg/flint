"""Water lies level from bank to bank: every wet cell of the ground takes the height of the middle of the stream next to it.
python river.py PLACE -> web/land.bin (the first one is kept as PLACE/land0.bin). Once, after the ground is made (slim.py, fillground.py)."""
import sys, os, json, struct, zlib, shutil, numpy as np
from scipy import ndimage as nd
P = sys.argv[1]; F, O = f'{P}/web/land.bin', f'{P}/land0.bin'; os.path.exists(O) or shutil.copy(F, O); J = json.load(open(f'{P}/web/world.json')); W, D, S = J['wide'], J['deep'], J['scale']
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    return o
o = load(O); d = (o[0].astype('u4') | (o[1].astype('u4') << 8)).reshape(D // 2, W // 2).astype('u2'); d[:, 0] = np.cumsum(d[:, 0], dtype='u2'); h = np.cumsum(d, axis=1, dtype='u2').astype('i4')
wat = np.cumsum(load(f'{P}/web/near.bin')[5].reshape(D, W), 1, dtype='u1').astype('f4') * .063 - 8.06; w2 = wat.reshape(D // 2, 2, W // 2, 2).mean((1, 3)); m = w2 > -1.45; g = h * S
top = nd.maximum_filter(w2, 9); mid = m & (w2 > .72 * top - .1); k = mid.astype('f4'); lv = np.where(mid, g, 0)
s = nd.gaussian_filter(lv, 1.6) / np.maximum(nd.gaussian_filter(k, 1.6), 1e-4); low = nd.minimum_filter(np.where(mid, s, 1e9), 3); s = np.where(mid, np.minimum(s, low + .15), 0)
_, (iz, ix) = nd.distance_transform_edt(~mid, return_indices=True); lev = s[iz, ix]; k = m.astype('f4'); lev = nd.gaussian_filter(np.where(m, lev, 0), 1.4) / np.maximum(nd.gaussian_filter(k, 1.4), 1e-4)
df = np.where(m, lev - .04 - g, 0); big = np.abs(df) > 1.6; keep = np.clip(1 - nd.gaussian_filter(big.astype('f4'), 2.0) * 3, 0, 1); n = g + np.clip(df, -1.6, 1.6) * keep; rim = nd.binary_dilation(m) & ~m; rl = nd.minimum_filter(np.where(m, n, 1e9), 3); n[rim] = np.maximum(n[rim], np.minimum(rl[rim] + .14, n[rim] + .5))  # and the bank stands a hand above it
def across(a): gx, gz = np.gradient(a, 2.0)[::-1]; q = np.hypot(gx, gz)[m]; return round(float(np.median(q)), 3), round(float(np.percentile(q, 90)), 3)
print('water cells', int(m.sum()), 'slope before', across(g), 'after', across(n), 'moved', round(float(np.abs(n - g)[m].mean()), 2), 'm, at most', round(float(np.abs(n - g).max()), 2))
h2 = np.where(m | rim, np.round(n / S).astype('i4'), h); e = h2.copy(); e[:, 1:] -= h2[:, :-1]; e[1:, 0] -= h2[:-1, 0]; e = np.uint16(e & 65535); z = [zlib.compress(np.uint8(q).tobytes(), 9) for q in (e & 255, e >> 8)]
open(F, 'wb').write(struct.pack('<I', 2) + b''.join(struct.pack('<II', e.size, len(q)) for q in z) + b''.join(z)); print('left alone, too steep', int(big.sum())); print('land.bin', os.path.getsize(F) // 1000, 'KB')
