"""python leafart.py PLACE : crisp small leaves for the near trees. leaves.webp 1024 x 512: four sprays side by side: spruce (kept), aspen, cottonwood, maple and scrub.
blue channel of the file: light and dark, green: leaves and twigs, red: bare twigs in winter"""
import sys, os, shutil, numpy as np, cv2
O = f'{sys.argv[1]}/web/leaves.webp'; K = f'{sys.argv[1]}/leaves_base.webp'
if not os.path.exists(K): shutil.copy(O, K)
B = cv2.imread(K); W, H, S = 256, 512, 4; r = np.random.default_rng(12); big = cv2.resize(B, (1024, 512), interpolation=cv2.INTER_CUBIC)
def outline(kind):
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    if kind == 1: q = np.c_[.50 * np.sin(t) * (1 + .10 * np.cos(t)), .50 * np.cos(t)]; q[:, 1] += .13 * np.exp(-(t / .34) ** 2) + .13 * np.exp(-((t - 2 * np.pi) / .34) ** 2); q *= (1 + .018 * np.sin(t * 22))[:, None]  # aspen: round with a little point
    elif kind == 2: w = np.interp(np.cos(t), [-1, -.72, -.45, .2, 1], [.30, .55, .56, .36, .02]); q = np.c_[np.sign(np.sin(t)) * w * np.minimum(1, np.abs(np.sin(t)) * 2.2), .56 * np.cos(t)]; q *= (1 + .02 * np.sin(t * 26))[:, None]  # cottonwood: a delta
    else: a = np.abs(np.cos(t * 2.5)); f = .30 + .28 * a ** .8 + .035 * np.cos(t * 15); q = np.c_[np.sin(t) * f, np.cos(t) * f]  # five lobes
    return q
def spray(kind, n, size):
    C = np.full((H * S, W * S), 0, 'u1'); A = np.zeros((H * S, W * S), 'u1'); zz = []
    # a twig from the foot to the tip with side twigs; leaves hang along them
    stem = [np.array([.5, .99])]; a = -np.pi / 2 + r.normal(0, .05)
    for _ in range(14): a += r.normal(0, .10); stem.append(stem[-1] + np.array([np.cos(a) * .5, np.sin(a)]) * .062)
    stem = np.array(stem); tw = [stem]; pts = []
    for i in range(2, 14):
        for sg in (-1, 1):
            if r.random() < .22: continue
            b = -np.pi / 2 + sg * r.uniform(.55, 1.05); q = [stem[i]]; L = r.uniform(.065, .092) * (1.15 - .5 * i / 14)
            for _ in range(5): b += r.normal(0, .14) - sg * .05; q.append(q[-1] + np.array([np.cos(b) * 2., np.sin(b)]) * L * .62)
            tw.append(np.array(q))
    px = lambda q: np.int32(np.round(q * [W * S, H * S] * 16))
    for k, q in enumerate(tw): cv2.polylines(A, [px(q)], False, 255, 5 * S // 2 if k == 0 else 3 * S // 2, cv2.LINE_AA, 4); cv2.polylines(C, [px(q)], False, 64, 5 * S // 2 if k == 0 else 3 * S // 2, cv2.LINE_AA, 4)
    N = np.zeros((H * S, W * S), 'u1')  # the same twig in winter, with finer side twigs
    for k, q in enumerate(tw):
        cv2.polylines(N, [px(q)], False, 255, 4 * S // 2 if k == 0 else 5 * S // 4, cv2.LINE_AA, 4)
        for i in range(1, len(q)):
            for sg in (-1, 1):
                if r.random() < .25: continue
                d = q[i] - q[i - 1]; b = np.arctan2(d[1], d[0] * .5) + sg * r.uniform(.5, .95); L = r.uniform(.020, .045); e = [q[i], q[i] + np.array([np.cos(b) * 2., np.sin(b)]) * L * .6]; b += sg * r.uniform(-.3, .1); e.append(e[-1] + np.array([np.cos(b) * 2., np.sin(b)]) * L * .5); cv2.polylines(N, [px(np.array(e))], False, 255, S, cv2.LINE_AA, 4)
    al = np.concatenate([q[1:] for q in tw[1:]] + [stem[8:]]); shp = outline(kind)
    order = np.linspace(0, 1, n)
    for d in order:  # from the back to the front: the ones behind are darker
        p = al[r.integers(len(al))] + r.normal(0, 1, 2) * [.095, .040]; s = size * r.uniform(.78, 1.18); an = r.uniform(-1.15, 1.15) + (np.pi if r.random() < .75 else 0); fx, fy = r.uniform(.55, 1.), r.uniform(.8, 1.); R = np.array([[np.cos(an), -np.sin(an)], [np.sin(an), np.cos(an)]]); q = (shp * [fx, fy] * s) @ R.T; c = p * [W * S, H * S]
        if not (.05 < p[0] < .95 and .03 < p[1] < .97): continue
        poly = np.int32(np.round((q * S + c) * 16)); v = int(np.clip(62 + 100 * d + r.normal(0, 26), 40, 235)); cv2.fillPoly(A, [poly], 255, cv2.LINE_AA, 4); m = np.zeros_like(A); x0, y0 = np.maximum((poly // 16).min(0) - 2, 0); x1, y1 = (poly // 16).max(0) + 3; loc = m[y0:y1, x0:x1].copy(); cv2.fillPoly(loc, [poly - [x0 * 16, y0 * 16]], 255, cv2.LINE_AA, 4); hh, ww = loc.shape
        if hh < 3 or ww < 3: continue
        yy, xx = np.mgrid[0:hh, 0:ww]; e = np.stack([xx + x0 - c[0], yy + y0 - c[1]], -1) @ R / (s * S); fold = np.where(e[..., 0] > 0, 1.13, .90); vein = 1 - .24 * np.exp(-(e[..., 0] / .022) ** 2) - .10 * np.clip(np.cos((np.abs(e[..., 0]) * .9 + e[..., 1]) * 34) - .72, 0, 1); val = np.clip(v * fold * vein * (1. - .18 * np.clip(np.hypot(e[..., 0], e[..., 1]) * 2 - .5, 0, 1)), 24, 250); w = loc / 255.; C[y0:y1, x0:x1] = np.uint8(C[y0:y1, x0:x1] * (1 - w) + val * w); t0 = c; t1 = c + (np.array([0, -.95]) * s) @ R.T * S; cv2.line(A, tuple(np.int32(t0)), tuple(np.int32(t1)), 200, 2, cv2.LINE_AA)
    a = cv2.resize(A, (W, H), interpolation=cv2.INTER_AREA); c = cv2.resize(C, (W, H), interpolation=cv2.INTER_AREA); k = cv2.resize((A > 100).astype('f4'), (W, H), interpolation=cv2.INTER_AREA); f = cv2.blur(c.astype('f4') * (a > 60), (9, 9)) / np.maximum(cv2.blur((a > 60).astype('f4'), (9, 9)), .03); c = np.where(a > 60, c, np.clip(f, 30, 220)); return a, np.uint8(c), cv2.resize(N, (W, H), interpolation=cv2.INTER_AREA)
for kind, n, size in ((1, 250, 33), (2, 205, 36), (3, 185, 40)):
    a, c, tw_ = spray(kind, n, size); x = kind * W; old = (B[:, kind * 128:(kind + 1) * 128, 1] > 114).mean(); print('covered', round(float(old), 2), '->', round(float((a > 114).mean()), 2)); big[:, x:x + W, 0] = np.clip(c * (118 / max(c[a > 120].mean(), 1)), 20, 250); big[:, x:x + W, 1] = a; big[:, x:x + W, 2] = tw_
cv2.imwrite(O, big, [cv2.IMWRITE_WEBP_QUALITY, 90]); print(os.path.getsize(O) // 1000, 'kB'); cv2.imwrite('build/look/leaves.png', np.hstack([big[..., 0], big[..., 1], big[..., 2]]))
