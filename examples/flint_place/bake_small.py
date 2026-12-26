"""Lighter files for phones, made from the finished ones: maps at 2 m, smaller pictures. python bake_small.py PLACE"""
import sys, struct, zlib, json, os, numpy as np, cv2
O = f'{sys.argv[1]}/web/'; W = json.load(open(O + 'world.json')); w, d = W['wide'], W['deep']
b = open(O + 'near.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; P = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; P.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
for i in (0, 1, 2, 3, 5): a = np.cumsum(P[i].reshape(d, w), 1, dtype='u1')[::2, ::2]; q = a.copy(); q[:, 1:] = a[:, 1:] - a[:, :-1]; P[i] = q
C = [zlib.compress(a.tobytes(), 9) for a in P]; open(O + 'nears.bin', 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', a.size, len(c)) for a, c in zip(P, C)) + b''.join(C))
def pic(f, g, k, q, alpha=0):
    a = cv2.imread(O + f, cv2.IMREAD_UNCHANGED); s = (int(a.shape[1] * k), int(a.shape[0] * k)); m = a.astype('f4')
    if a.shape[2] == 4 and alpha: m[..., :3] *= m[..., 3:] / 255.; m = cv2.resize(m, s, interpolation=cv2.INTER_AREA); m[..., :3] /= np.maximum(m[..., 3:], 1) / 255.
    else: m = cv2.resize(m, s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(O + g, np.uint8(np.clip(m + .5, 0, 255)), [cv2.IMWRITE_WEBP_QUALITY, q])
pic('tree_color.webp', 'tree_colors.webp', .75, 84); pic('tree_shape.webp', 'tree_shapes.webp', .5, 84); pic('hands.webp', 'handss.webp', .5, 88); pic('peaks.webp', 'peakss.webp', .5, 82); pic('mid.webp', 'mids.webp', .5, 80); pic('detail.webp', 'details.webp', 1, 66)
print({f: os.path.getsize(O + f) // 1000 for f in ('nears.bin', 'tree_colors.webp', 'tree_shapes.webp', 'handss.webp', 'peakss.webp', 'mids.webp', 'details.webp')})
