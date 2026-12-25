"""A better picture of the two spruces for trees further off: single boughs cut from the first picture, hung round the trunk from the ground up to a real tip.
python spruce.py PLACE -> web/tree_color.webp and tree_shape.webp (the first ones are kept as PLACE/tree_color0.webp, tree_shape0.webp). Before bake_small.py."""
import sys, os, shutil, numpy as np, cv2
P = sys.argv[1]; F = [f'{P}/web/tree_color.webp', f'{P}/web/tree_shape.webp']; O = [f'{P}/tree_color0.webp', f'{P}/tree_shape0.webp']
for f, o in zip(F, O): os.path.exists(o) or shutil.copy(f, o)
C, S = [cv2.imread(o, cv2.IMREAD_UNCHANGED).astype('f4') for o in O]; H = C.shape[0] // 7; W = C.shape[1] // 8; r = np.random.default_rng(4); S2 = cv2.resize(S, (C.shape[1], C.shape[0]), interpolation=cv2.INTER_LINEAR); C0 = C.copy(); cx = W / 2
for kind, (wide, pw, N, rows) in enumerate(((.375, .86, 200, (300, 470)), (.325, .94, 190, (330, 450)))):
    ends = []  # ragged ends of branches, root on the left, tip on the right
    for v in range(8):
        a = C0[kind * H:(kind + 1) * H, v * W:(v + 1) * W]
        for y in range(rows[0], rows[1] - 26, 9):
            q = a[y:y + 26]; c = np.nonzero((q[..., 3] > 110).any(0))[0]
            if len(c): ends += [q[:, c[-1] - 86:c[-1] + 1], q[:, c[0]:c[0] + 87][:, ::-1]]
    ends = [e for e in ends if e.shape == (26, 87, 4)]
    for v in range(8):
        out = np.zeros((H, W, 4), 'f4'); sh = np.zeros((H, W, 3), 'f4'); sh[:] = (0, 128, 128); yy, xx = np.mgrid[0:H, 0:W].astype('f4')
        tr = (np.abs(xx - cx) < .8 + 3.6 * yy / H) & (yy > 12); out[tr] = (30, 42, 54, 255); sh[tr] = (120, 140, 128); core = (np.abs(xx - cx) < (wide * W * .62) * np.clip((yy - 22) / H, 0, 1) ** pw * (.86 + .14 * np.sin(yy * .21 + v))) & (yy < H * .955) & (yy > 40); out[core] = (22, 34, 24, 255); sh[core] = (70, 128, 128)
        B = []
        for i in range(N):
            t = ((i + r.random()) / N) ** .92; az = i * 2.39996 + v * .7854 + r.random() * .5; B.append((np.cos(az) < 0, t, az))
        B.sort(key=lambda b: (not b[0], b[1]))
        for back, t, az in B:
            s, c = np.sin(az), np.cos(az); full = wide * W * (1 - t) ** pw * (.80 + .34 * r.random()) + 3.5; L = full * (.30 + .70 * abs(s)); y0 = H * .985 - t * (H * .985 - 16) - full * .10; th = (11 + 20 * (1 - t)) * (.85 + .5 * r.random()) * (1 + .35 * max(c, 0)); g = 1 if s >= 0 else -1; x0 = cx + s * full * .10 + (r.random() - .5) * full * .22
            sag = L * (.16 + .16 * r.random()) + (full * .34 * max(c, 0)); a0, a1, b0, b1 = int(max(y0 - th * 1.2, 0)), int(min(y0 + sag + th * 1.6, H)), int(max(min(x0 - 3, x0 + g * L), 0)), int(min(max(x0 + 3, x0 + g * L) + 1, W))
            if a1 - a0 < 2 or b1 - b0 < 2: continue
            X, Y = xx[a0:a1, b0:b1], yy[a0:a1, b0:b1]; u = (X - x0) * g / L; m = (Y - (y0 + sag * np.clip(u, 0, 1) ** 1.25)) / (th * (1.12 - .72 * np.clip(u, 0, 1))) + .5; on = (u > -.05) & (u < 1) & (m > 0) & (m < 1); e = ends[r.integers(len(ends))]
            q = cv2.remap(e.copy(), np.clip(u * 86, 0, 86).astype('f4'), (m * 25).astype('f4'), cv2.INTER_LINEAR); al = (q[..., 3] / 255 * on); al = np.clip((al - .25) * 1.7, 0, 1)[..., None]
            shade = ((.46 if back else .74 + .22 * max(c, 0)) + .42 * np.clip(u, 0, 1) * (.4 if back else 1) + .26 * (.5 - m))[..., None] * (.88 + .24 * r.random()); o = out[a0:a1, b0:b1]; o[..., :3] = o[..., :3] * (1 - al) + q[..., :3] * shade * al; o[..., 3:] = np.maximum(o[..., 3:], al * 255)
            n = np.dstack([np.full(m.shape, 60 + 150 * max(c, 0) + 30), 188 + 44 * (.55 - m), np.full(m.shape, 128 + 100 * s)]); w = sh[a0:a1, b0:b1]; w[:] = w * (1 - al) + n * al
        C[kind * H:(kind + 1) * H, v * W:(v + 1) * W] = out; S2[kind * H:(kind + 1) * H, v * W:(v + 1) * W] = sh
m = C[:2 * H]; a = m[..., 3:] / 255; g_ = cv2.GaussianBlur(a, (0, 0), 4)[..., None]; bl = cv2.GaussianBlur(m[..., :3] * a, (0, 0), 4) / np.maximum(g_, 1e-3); m[..., :3] = np.where(a > .5, m[..., :3], np.where(g_ > .004, bl, m[..., :3]))  # colour spreads a little past the edge: no dark rim when the picture is made small
S[:H] = cv2.resize(S2[:2 * H], (S.shape[1], H), interpolation=cv2.INTER_AREA)
cv2.imwrite(F[0], np.uint8(np.clip(C, 0, 255)), [cv2.IMWRITE_WEBP_QUALITY, 90]); cv2.imwrite(F[1], np.uint8(np.clip(S, 0, 255)), [cv2.IMWRITE_WEBP_QUALITY, 90]); print('spruces', [os.path.getsize(f) // 1000 for f in F], 'KB')
if 'see' in sys.argv: o = C[:H * 2, :W * 4]; al = o[..., 3:] / 255; cv2.imwrite(f'{P}/../build/look/place_atl.jpg', np.uint8(o[..., :3] * al + 205 * (1 - al))); s0 = cv2.imread(O[1]); print([s0[y, x].tolist() for y, x in ((190, 40), (190, 96), (190, 150), (150, 96))])
# the models for trees close by: the same gaps between the layers near the top are closed (kept as PLACE/trees_near0.bin)
import struct, zlib
G, G0 = f'{P}/web/trees_near.bin', f'{P}/trees_near0.bin'; os.path.exists(G0) or shutil.copy(G, G0); b = open(G0, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(bytearray(zlib.decompress(b[p:p + c]))); p += c
for k, (a_, b_, f) in enumerate((([0, .66, .70, .78, .80, .88, .942, 1], [0, .66, .675, .755, .765, .845, .853, .911], .925), ([0, .80, .845, .87, .90, 1], [0, .80, .815, .84, .855, .955], .96))):
    v = np.frombuffer(o[k * 2], 'u1').reshape(-1, 16).copy(); q = v[:, :8].copy().view('<i2').reshape(-1, 4).copy(); y = q[:, 1] / 16000; q[:, 1] = np.round(np.where(y > 0, np.interp(y, a_, b_) / f, y) * 16000); v[:, :8] = q.view('u1').reshape(-1, 8); o[k * 2] = v.tobytes()
z = [zlib.compress(bytes(a), 9) for a in o]; open(G, 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', len(a), len(c)) for a, c in zip(o, z)) + b''.join(z)); print('models', os.path.getsize(G) // 1000, 'KB')
