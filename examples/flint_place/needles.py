"""python3 needles.py PLACE : the spruce frond in leaves.webp (first quarter): many fine twigs with short needles, so its outline is a feather and not a hand."""
import cv2, numpy as np, sys
def frond(seed=7, W=128, H=256, S=8):
    r = np.random.default_rng(seed); m = np.zeros((H * S, W * S), 'u1'); v = np.zeros_like(m) + 70; P = lambda q: tuple(int(round(c * 16)) for c in q)
    def twig(p, an, L, bright):
        n = int(L / (1.15 * S)); pts = [np.array(p, 'f8')]; a = an
        for k in range(n): a += (np.pi / 2 - a) * .012 + r.normal(0, .012); pts.append(pts[-1] + np.array([np.cos(a), -np.sin(a)]) * L / n)
        for k, q in enumerate(pts):
            t = k / max(n, 1); ln = (4.6 + 2.4 * np.sin(min(t * 3.4, 3.14 / 2)) ) * S * (1 - .55 * t ** 3) * r.uniform(.8, 1.15); d = pts[min(k + 1, n)] - pts[max(k - 1, 0)]; aa = np.arctan2(-d[1], d[0])
            for s in (-1, 1):
                b = aa + s * r.uniform(.55, .95); e = q + np.array([np.cos(b), -np.sin(b)]) * ln; w = int(1.05 * S); c = int(np.clip(bright * (.72 + .5 * t) * r.uniform(.8, 1.2), 20, 250))
                cv2.line(m, P(q), P(e), 255, w, cv2.LINE_AA, 4); cv2.line(v, P(q), P(e), c, w + 4, cv2.LINE_AA, 4)
        for q, e in zip(pts[:-1], pts[1:]): cv2.line(m, P(q), P(e), 255, int(1.6 * S), cv2.LINE_AA, 4); cv2.line(v, P(q), P(e), int(46), int(1.4 * S), cv2.LINE_AA, 4)
    base = np.array([W * S / 2, H * S * .995]); top = np.array([W * S / 2 + r.uniform(-4, 4) * S, H * S * .06]); N = 15
    for k in range(N):
        t = .03 + .86 * k / (N - 1); p = base + (top - base) * t
        for s in (-1, 1):
            t2 = min(t + (.028 if s > 0 else 0), .95); q = base + (top - base) * t2; L = 86 * S * (min(1, .42 + t2 * 3.2)) * (1 - t2) ** .62 * r.uniform(.82, 1.08) + 5 * S; twig(q, np.pi / 2 + s * (1.12 - .40 * t2 + r.normal(0, .05)), min(L, (62) * S / np.sin(1.12 - .40 * t2)), r.uniform(80, 165))
    twig(base, np.pi / 2, np.hypot(*(top - base)), 138); f = lambda x: cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA); return f(m), f(v)
if __name__ == '__main__':
    f = f'{sys.argv[1]}/web/leaves.webp'; lv = cv2.imread(f); a, v = frond(); print('covered', round(float((lv[:, :128, 1] > 114).mean()), 2), '->', round(float((a > 114).mean()), 2)); g = a > 90; v = np.clip(v * (118 / v[g].mean()), 20, 250); lv = lv.copy(); lv[:, :128, 0] = v; lv[:, :128, 1] = a; lv[:, :128, 2] = a
    cv2.imwrite(f, lv, [cv2.IMWRITE_WEBP_QUALITY, 95]); cv2.imwrite('build/look/fr.jpg', np.hstack([cv2.resize(x, None, fx=4, fy=4) for x in (a, np.uint8(v * (a / 255.)))]))
