"""Pictures from free libraries (all CC0): real ground close up, a real fir twig, and the mountains from the satellite. python extra_tex.py PLACE"""
import sys, cv2, json, numpy as np, os
from scipy import ndimage as nd
P = sys.argv[1]; OUT = f'{P}/web/'; F = 'free/'
# 1. four materials, each divided by its own mean, so they add detail and leave the colour of the map alone; height in alpha
L = []
for k in ('Ground077', 'Grass004', 'ScatteredLeaves008', 'Snow010A'):
    c = (cv2.imread(f'{F}{k}/{k}_1K-JPG_Color.jpg') / 255.) ** 2.2; h = cv2.imread(f'{F}{k}/{k}_1K-JPG_Displacement.jpg', 0).astype('f4'); c = cv2.resize(c, (512, 512), interpolation=cv2.INTER_AREA); h = cv2.resize(h, (512, 512), interpolation=cv2.INTER_AREA)
    if k == 'ScatteredLeaves008': keep = c / c.mean((0, 1)); m = c.mean((0, 1)); c = c / np.array([m.mean() * .30, m.mean() * 1.0, m.mean() * 1.25])
    else: low = nd.gaussian_filter(c, (60, 60, 0), mode='wrap') if k != 'Snow010A' else c.mean((0, 1)); c = c / low; g = c @ [.1, .6, .3]; c = g[..., None] * .6 + c * .4
    lo, hi = np.percentile(h, (1, 99)); h = np.clip((h - lo) / (hi - lo), 0, 1) * 215 + 40; print(k, c.mean((0, 1)).round(2), np.percentile(c, 99).round(2)); L.append(np.dstack([np.clip(np.sqrt(c / 4.) * 255, 0, 255), h]))
cv2.imwrite(OUT + 'detail.webp', np.uint8(np.concatenate(L)), [cv2.IMWRITE_WEBP_QUALITY, 84])
# 2. the twig: coverage and brightness, a card 128 x 256
a = cv2.imread(F + 'fir_tree_01_twig_alpha_2k.jpg', 0); d = cv2.imread(F + 'fir_tree_01_twig_diff_2k.jpg').astype('f4') @ [.1, .6, .3]; x0, x1, y0, y1 = 625, 1310, 800, 1610; a, d = a[y0:y1, x0:x1], d[y0:y1, x0:x1]; n_, lab, st, _ = cv2.connectedComponentsWithStats((a > 90).astype('u1')); big = 1 + np.argmax(st[1:, 4]); a = np.where(cv2.dilate((lab == big).astype('u1'), np.ones((5, 5))) > 0, a, 0); X, Y, Wd, Hd = st[big, :4]; a, d = a[Y:Y + Hd, X:X + Wd], d[Y:Y + Hd, X:X + Wd]
a = cv2.dilate(a, np.ones((5, 5), 'u1')); f = a > 90; v = np.clip((d / d[f].mean()) ** 1.3 * 118, 24, 250); a = cv2.resize(a, (128, 256), interpolation=cv2.INTER_AREA); v = cv2.resize(v, (128, 256), interpolation=cv2.INTER_AREA); lv = cv2.imread(OUT + 'leaves.webp'); print('needles covered', (lv[:, :128, 1] > 114).mean().round(2), '->', (a > 114).mean().round(2)); lv[:, :128, 0] = v; lv[:, :128, 1] = a; lv[:, :128, 2] = a
rr = np.random.default_rng(4)
def twig(m, p, an, L, w):
    if L < 26: return
    e = p + np.array([np.cos(an), -np.sin(an)]) * L; cv2.line(m, tuple(int(q) for q in p), tuple(int(q) for q in e), 255, max(5, int(w)), cv2.LINE_AA)
    for f, s_ in ((.45, 1), (.7, -1), (1., 0)): twig(m, p + (e - p) * f, an + s_ * rr.uniform(.45, .85) + rr.uniform(-.2, .2), L * rr.uniform(.52, .74), w * .66)
for k in (1, 2, 3): m = np.zeros((1024, 512), 'u1'); [twig(m, np.array([x0_, 1010.]), np.pi / 2 + rr.uniform(-.25, .25), rr.uniform(300, 400), 13) for x0_ in (170, 340)]; lv[:, 128 * k:128 * (k + 1), 2] = cv2.resize(m, (128, 256), interpolation=cv2.INTER_AREA)
lv = lv.copy(); cv2.imwrite(OUT + 'leaves.webp', lv, [cv2.IMWRITE_WEBP_QUALITY, 93])
# 3. the mountains: three dates of one autumn; clouds of the golden one filled from the clear ones, sunshine of the picture taken out
import rasterio
A, B, C = [(cv2.imread(f'{P}/raw/{q}.png') / 255.) for q in ('far_s2_2', 'far_s2_0', 'far_s2_1')]; N = A.shape[0]; H = cv2.resize(rasterio.open(f'{P}/raw/far.tif').read(1).astype('f4'), (N, N), interpolation=cv2.INTER_CUBIC); mp = 32768 / N
cl = nd.gaussian_filter(np.clip((A[..., 0] - B[..., 0] - .035) / .05, 0, 1), 6); cl = np.clip(cl * 2.2, 0, 1)[..., None]; br = B[..., 1]; green = np.clip((B[..., 1] / np.maximum(B[..., 2], .02) - 1.22) / .22, 0, 1) * np.clip((br - .19) / .10, 0, 1) * np.clip((C[..., 2] / np.maximum(C[..., 1], .02) - .85) / .3, 0, 1); fill = B * (1 - green[..., None]) + green[..., None] * np.dstack([br * .22, br * 1.05, br * 1.30]); K = A * (1 - cl) + fill * cl
yel = np.clip((np.minimum(K[..., 2], K[..., 1]) - K[..., 0] * 2.0) / .12, 0, 1) * np.clip((K[..., 1] - .20) / .10, 0, 1); K = K * (1 - .55 * yel[..., None]) + .55 * yel[..., None] * np.dstack([K[..., 1] * .16, K[..., 1] * .92, K[..., 1] * 1.32])
gz, gx = np.gradient(nd.gaussian_filter(H, 1.5), mp); n = np.dstack([-gx, np.ones_like(gx), -gz]); n /= np.linalg.norm(n, axis=2, keepdims=True); az, el = np.radians(163), np.radians(47); s = np.array([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)]); ci = np.clip(n @ s, 0, 1); K = K * np.clip((np.sin(el) + .22) / (ci + .22), .55, 1.9)[..., None] ** .8
K = np.maximum(K - np.array([.045, .030, .018]) * .9, .004); alb = K * .3558 * 1.3; cv2.imwrite(OUT + 'peaks.webp', np.uint8(np.clip(np.clip(alb / .5, 0, 1) ** (1 / 2.2) * 255, 0, 255)), [cv2.IMWRITE_WEBP_QUALITY, 80]); cv2.imwrite('build/look/s2.jpg', cv2.resize(np.uint8(np.clip(np.clip(alb / .4, 0, 1) ** (1 / 2.2) * 255, 0, 255)), (1100, 1100), interpolation=3))
cv2.imwrite('build/look/tex.jpg', np.hstack([lv[:, :128, k] for k in (0, 1)])); print({q: round(os.path.getsize(OUT + q) / 1e6, 2) for q in ('detail.webp', 'peaks.webp', 'leaves.webp')})
