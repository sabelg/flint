"""Six walking people from Microsoft Rocketbox (MIT) -> web/folk.bin (places of every point in 12 moments of a step) and web/folk.webp"""
import sys, struct, zlib, json, numpy as np, cv2
def tga(f):
    import os
    if not os.path.exists(f): return None
    b = open(f, 'rb').read(); w, h, bp, ds = struct.unpack_from('<HHBB', b, 12); assert b[2] == 2, b[2]; a = np.frombuffer(b, 'u1', w * h * bp // 8, 18 + b[0]).reshape(h, w, bp // 8); return np.ascontiguousarray(a if ds & 32 else a[::-1])
P = sys.argv[1]; D = 'free/people/'; S = []; A = []; info = []
for k, (n, c) in enumerate((('Female_Adult_04', 'f004'), ('Female_Adult_09', 'f009'), ('Female_Adult_14', 'f017'), ('Male_Adult_04', 'm006'), ('Male_Adult_05', 'm009'), ('Male_Adult_12', 'm007'))):
    z = np.load(D + n + '.npz'); X = z['P'][..., [1, 2, 0]] * [-1, 1, -1]; T, lv, uv, mt = z['T'], z['lv'], z['uv'], z['mt']; m = np.array([('body', 'head', 'opacity').index(str(q).split('_')[1]) for q in z['mats']])[mt]
    
    for g0, g1 in ((0, 12), (12, 17), (17, 24), (24, 27)):  # each movement on its own feet, about its own middle
        Y = X[g0:g1]; Y -= [0, Y[..., 1].min(), 0]; mv = Y[..., [0, 2]].mean(1, keepdims=True); mv = mv if g0 == 0 else np.repeat(mv[:1], g1 - g0, 0); Y[..., 0] -= mv[..., 0]; Y[..., 2] -= mv[..., 1]
        if g0 == 12: hip = (Y[0][:, 1] > .42) & (Y[0][:, 1] < .60); print('sitting', Y[0].min(0), Y[0].max(0), 'hip x', Y[0][hip][:, 0].min(), Y[0][hip][:, 0].max())
    print(n, X.shape, 'triangles', len(T), 'uv', uv.min(0), uv.max(0), 'tall', X[..., 1].max())
    low = X[0][:, 1] < .12; spread = [np.ptp(x[x[:, 1] < .16][:, 0]) for x in X[:12]]; q0 = int(np.argmin(spread)); X[:12] = np.roll(X[:12], -q0, 0)
    tri = lv[T]; N = np.zeros_like(X)
    for f in range(len(X)):
        fn = np.cross(X[f][tri[:, 1]] - X[f][tri[:, 0]], X[f][tri[:, 2]] - X[f][tri[:, 0]]); [np.add.at(N[f], tri[:, q], fn) for q in range(3)]
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    u = np.mod(uv, 1.0001); box = np.array([[0, 0, .5, 2 / 3], [.5, 0, .5, 2 / 3], [0, 2 / 3, .5, 1 / 3]]); cm = np.repeat(m, 3); cv_ = tri.ravel(); cu = u[T.ravel()]; b = box[cm]; at = np.c_[b[:, 0] + (.004 + .992 * cu[:, 0]) * b[:, 2], b[:, 1] + (.004 + .992 * (1 - cu[:, 1])) * b[:, 3]]
    key = np.c_[cv_, np.round(at * 4096)].astype('i4'); un, ix, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); order = np.full(len(un), -1); seen = np.unique(inv, return_index=True)[1]; o = np.argsort(seen); order[o] = np.arange(len(un)); ind = order[inv]; pick = ix[o]; vi = cv_[pick]; at = at[pick]
    q = np.round(X[:, vi] * 14000).astype('i2'); nn = N[:, vi]; l1 = np.abs(nn).sum(2, keepdims=True); e = nn[..., [0, 2]] / l1; back = nn[..., 1] < 0; e = np.where(back[..., None], (1 - np.abs(e[..., ::-1])) * np.where(e >= 0, 1, -1), e); oc = np.round(e * 127).astype('i1').view('u1').astype('u2'); w = np.dstack([q.view('u2'), (oc[..., 0] | oc[..., 1] << 8)[..., None]]); d = w.copy(); d[1:] = w[1:] - w[:-1]
    S += [np.uint8(d & 255).transpose(0, 2, 1).tobytes(), np.uint8(d >> 8).transpose(0, 2, 1).tobytes(), np.uint16(np.round(at * 65535)).tobytes(), np.r_[ind, ind[-1:]][:len(ind) + len(ind) % 2].astype('<u2').tobytes()]; info.append([len(pick), len(ind)])
    t = lambda w_: tga(f'{D}{c}_{w_}_color.tga'); L = np.zeros((768, 1024, 4), 'u1'); L[..., 3] = 255; L[:512, :512, :3] = cv2.resize(t('body')[..., :3], (512, 512), interpolation=cv2.INTER_AREA); L[:512, 512:, :3] = cv2.resize(t('head')[..., :3], (512, 512), interpolation=cv2.INTER_AREA); op = t('opacity')
    if op is not None: L[512:, :512] = np.maximum(cv2.resize(op, (512, 256), interpolation=cv2.INTER_AREA), np.array([0, 0, 0, 8], 'u1'))
    A.append(L)
C = [zlib.compress(b, 9) for b in S]; open(f'{P}/web/folk.bin', 'wb').write(struct.pack('<I', len(S)) + b''.join(struct.pack('<II', len(a), len(b)) for a, b in zip(S, C)) + b''.join(C)); cv2.imwrite(f'{P}/web/folk.webp', np.concatenate(A), [cv2.IMWRITE_WEBP_QUALITY, 82]); W = json.load(open(f'{P}/web/world.json')); W['extra']['folk'] = info; json.dump(W, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); import os; print(info, {q: os.path.getsize(f'{P}/web/{q}') // 1000 for q in ('folk.bin', 'folk.webp')})
