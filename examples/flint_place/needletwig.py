"""python needletwig.py PLACE : the spruce twig in the first quarter of leaves.webp, with single needles on side twigs. Blue: light and dark, green and red: what is there (needles stay in winter)"""
import sys, os, numpy as np, cv2
O = f'{sys.argv[1]}/web/leaves.webp'; big = cv2.imread(sys.argv[2] if len(sys.argv) > 2 else O); W, H, S = 256, 512, 4; r = np.random.default_rng(31); A = np.zeros((H * S, W * S), 'u1'); C = np.zeros((H * S, W * S), 'u1'); V = np.array([W * S, H * S])
def line(im, a, b, v, w): cv2.line(im, tuple(np.int32(np.round(a * 16))), tuple(np.int32(np.round(b * 16))), int(v), int(w), cv2.LINE_AA, 4)
def twig(p, a, L, lay, depth=0):
    """a twig of L pixels with needles all round it, dark below, light on top"""
    n = int(L / 9); q = [np.array(p, float)]; ang = [a]
    for i in range(n): a += r.normal(0, .035) - np.sin(a + np.pi / 2) * .006; q.append(q[-1] + 9 * np.array([np.cos(a), np.sin(a)])); ang.append(a)
    if depth == 0:
        for sg in (-1, 1):
            i = 6 + r.integers(0, 6)
            while i < n - 8: twig(q[i], ang[i] + sg * r.uniform(.62, .95), L * .25 * (1.18 - .85 * i / n) * r.uniform(.6, 1.2) + 62, lay, 1); i += r.integers(11, 20)
    for i in range(n): line(A, q[i], q[i + 1], 255, 5 if depth else 9); line(C, q[i], q[i + 1], 66, 5 if depth else 9)
    for lv in (0, 1, 2):
        for i in range(n + 1):
            for _ in range(1 + (r.random() < .35)):
                sg = r.choice((-1, 1)); b = ang[i] + sg * (r.uniform(.55, 1.15) if lv < 2 else r.uniform(.1, .6)); l = r.uniform(28, 50) * (1 if i < n - 3 else .8); e = q[i] + l * np.array([np.cos(b), np.sin(b)]); line(A, q[i], e, 255, 4); line(C, q[i], e, np.clip(70 + 42 * lv + r.normal(0, 22), 34, 235), 5); line(C, q[i] + .55 * (e - q[i]), e, np.clip(96 + 46 * lv + r.normal(0, 22), 40, 245), 3)
twig([.5 * V[0], .985 * V[1]], -np.pi / 2, H * S * .93, 0)
a = cv2.resize(A, (W, H), interpolation=cv2.INTER_AREA); c = cv2.resize(C, (W, H), interpolation=cv2.INTER_AREA).astype('f4'); f = cv2.blur(c * (a > 60), (9, 9)) / np.maximum(cv2.blur((a > 60).astype('f4'), (9, 9)), .03); c = np.where(a > 60, c, np.clip(f, 30, 220)); old = big[:, :W].copy(); print('covered', (old[..., 1] > 114).mean().round(2), '->', (a > 114).mean().round(2), 'light', old[..., 0][old[..., 1] > 114].mean().round(), c[a > 114].mean().round()); c *= old[..., 0][old[..., 1] > 114].mean() / c[a > 114].mean()
big[:, :W, 0] = np.clip(c, 20, 250); big[:, :W, 1] = a; big[:, :W, 2] = a; cv2.imwrite(O, big, [cv2.IMWRITE_WEBP_QUALITY, 90]); print(os.path.getsize(O) // 1000, 'kB'); cv2.imwrite('build/look/place_nt.jpg', np.hstack([old[..., 0], old[..., 1], big[:, :W, 0], big[:, :W, 1]]))
