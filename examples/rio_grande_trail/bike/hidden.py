"""The picture behind the near things: taken from later frames, when the bicycle has moved on and the view behind each trunk and branch has opened."""
import numpy as np, cv2, struct
import os
V = open((os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/') + os.environ.get('RIDE', 'bike.bin'), 'rb').read(); TV = np.tan(np.radians(26.))


def cam(i):
    q = struct.unpack_from('<6f', V, 28 + 60 * i); e = np.array(q[:3]); f = np.array(q[3:]) - e; f /= np.linalg.norm(f); s = np.cross(f, [0, 1, 0]); s /= np.linalg.norm(s); return e, np.stack([s, np.cross(s, f), f])


def hidden(i, color, near, load, last, W=640, H=360, jumps=(3, 6, 10, 15, 21, 28) if 'RIDE' not in os.environ else (2, 4, 7, 11, 16, 22)):
    """color HxWx3 and near HxW of frame i; load(j) gives the same for frame j. Returns the layer behind and its nearness."""
    e0, M0 = cam(i); best = np.full(H * W, 0., 'f4'); out = np.zeros((H * W, 3), 'f4'); have = np.zeros(H * W, bool); lim = cv2.dilate(near, np.ones((5, 5), 'u1')).ravel(); x = (np.arange(W) + .5) / W * 2 - 1; y = 1 - (np.arange(H) + .5) / H * 2; X, Y = np.meshgrid(x * TV * W / H, y * TV); ray = np.stack([X.ravel(), Y.ravel(), np.ones(W * H)], 1)
    for k in jumps:
        j = i + k
        if j >= last: break
        c, q = load(j); q = cv2.erode(q, np.ones((3, 3), 'u1')); e1, M1 = cam(j); L = np.sqrt((ray ** 2).sum(1)); d = .8 / np.maximum(q.ravel(), .02) ** 2; p = (ray / L[:, None] * d[:, None]) @ M1 + e1 - e0; p = p @ M0.T; w = p[:, 2]; ok = w > .5; u = ((p[:, 0] / np.maximum(w, .5) / (TV * W / H) + 1) * W / 2).astype(int); v = ((1 - p[:, 1] / np.maximum(w, .5) / TV) * H / 2).astype(int); ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H); t = np.where(ok)[0]; g = v[t] * W + u[t]; qn = np.sqrt(.8 / np.maximum(np.linalg.norm(p[t], axis=1), .8)); far = (qn < lim[g] * .90) & ~have[g]; t, g, qn = t[far], g[far], qn[far]; o = np.argsort(qn); t, g, qn = t[o], g[o], qn[o]; best[g] = qn; out[g] = c.reshape(-1, 3)[t]; new = np.zeros(H * W, bool); new[g] = True; have |= new
    return have.reshape(H, W), out.reshape(H, W, 3), best.reshape(H, W)


def fill(have, out, best, color, near):
    """Close the pin-holes; where nothing was seen, keep the picture itself."""
    have = have.astype('f4'); a, b, w = out * have[..., None], best * have, have
    for s, lo in ((3, .20), (3, .30), (5, .30), (9, .34)):
        k = lambda A: cv2.blur(A, (s, s)); wb = k(w); m = (w < .5) & (wb > lo); a = np.where(m[..., None], k(a) / np.maximum(wb, 1e-3)[..., None], a); b = np.where(m, k(b) / np.maximum(wb, 1e-3), b); w = np.where(m, 1., w).astype('f4')
    C = a * w[..., None] + color * (1 - w[..., None]); Q = np.float32(b * w + near * (1 - w)); low = cv2.erode(Q, np.ones((9, 9), 'u1')); bad = (Q > low * 1.22 + .008) & (cv2.blur(np.float32(w), (11, 11)) > .30); g = 1. - np.float32(cv2.dilate(np.uint8(bad), np.ones((3, 3), 'u1'))); a, b, k = np.float32(C * g[..., None]), Q * g, g  # rims of trunks that stayed behind: close them from both sides
    for s in (5, 9, 17, 31): wb = cv2.blur(k, (s, s)); m = (k < .5) & (wb > .15); a = np.where(m[..., None], cv2.blur(a, (s, s)) / np.maximum(wb, 1e-3)[..., None], a); b = np.where(m, cv2.blur(b, (s, s)) / np.maximum(wb, 1e-3), b); k = np.where(m, 1., k).astype('f4')
    k = k[..., None]; return np.uint8(np.clip(a * k + C * (1 - k), 0, 255)), cv2.GaussianBlur(np.float32(b * k[..., 0] + Q * (1 - k[..., 0])), (0, 0), 1.2), w


if __name__ == '__main__':
    import time
    def load(j): return cv2.resize(cv2.imread(f'bikeframes/{j:04d}.png'), (640, 360), interpolation=cv2.INTER_AREA).astype('f4'), cv2.imread(f'bikeframes/{j:04d}_z.png', 0).astype('f4') / 255
    R = []
    for i in (4, 146, 300):
        c, q = load(i); t = time.time(); h, o, b = hidden(i, c, q, load, 560); f, qb, w = fill(h, o, b, c, q); print(i, h.mean().round(3), w.mean().round(3), round(time.time() - t, 2), 's'); R.append(np.hstack([c, o * h[..., None], f, np.repeat(qb[..., None] * 255, 3, 2)]))
    cv2.imwrite('look/hidden.png', np.vstack(R))
