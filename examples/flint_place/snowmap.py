"""How snow lies over the ground in winter, 8 m: thin where January and February pictures from space show bare slopes, deep where the City measured deep snow from the air. python snowmap.py PLACE [say] -> web/snow.webp"""
import sys, json, struct, zlib, numpy as np, cv2, rasterio, os
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; w, d = W // 8, D // 8; F = f'{P}/raw/snow/'
b = open(f'{P}/web/near.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; o = 4 + n * 8; L = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; L.append(np.frombuffer(zlib.decompress(b[o:o + c]), 'u1')); o += c
lay = lambda i, k=1: np.cumsum(L[i].reshape(D // k, W // k), 1, dtype='u1') if i != 4 else L[4].reshape(D, W)
sml = lambda a: cv2.resize(a.astype('f4'), (w, d), interpolation=cv2.INTER_AREA)
cover = L[4].reshape(D, W); built = sml((cover >= 13) & (cover <= 16)) + sml(lay(0) > 128) + sml(lay(1) > 128); J = json.load(open(f'{P}/web/world.json'))
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; r = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; r.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    return r
t = load(f'{P}/web/trees.bin'); X = np.frombuffer(t[0].tobytes(), '<u2') / 65535 * W; Z = np.frombuffer(t[1].tobytes(), '<u2') / 65535 * D; H = t[2] / 6; kind = t[3] & 7; g = np.zeros((D // 2, W // 2), 'u1')
for x, y, h, k in zip(X, Z, H, kind): cv2.circle(g, (int(x / 2), int(y / 2)), max(1, int(round(h * (.17 if k < 2 else .21) / 2 + .3))), 255, -1)
tree = sml(g) / 255.; tree = np.maximum(tree, cv2.blur(tree, (3, 3)))
q = load(f'{P}/web/land.bin'); a = (q[0].astype('u2') | q[1].astype('u2') << 8).reshape(D // 2, W // 2).copy(); a[:, 0] = np.cumsum(a[:, 0], dtype='u2'); hh = sml(np.cumsum(a, 1, dtype='u2') * J['scale']); gz, gx = np.gradient(cv2.GaussianBlur(hh, (0, 0), 1), 8.); steep = np.hypot(gx, gz); south = -gz / np.sqrt(1 + steep ** 2)
z = np.load(F + 'winter.npz'); N, K, R = z['ndsi'].astype('f4'), z['seen'], z['red'].astype('f4'); part = np.clip(1.45 * N - .01, 0, 1); part[~K] = np.nan
lit = R > 450; part[~lit] = np.nan; fsc = np.nanmedian(part, 0); seen = np.isfinite(part).sum(0); mean = np.nanmean(part, 0); mean[seen < 4] = 1.
S = [np.where((a := rasterio.open(f'{F}{y}.tif').read(1)) < -1, np.nan, a) for y in ('Apr2023', 'Apr2024', 'Apr2025')]
dep = np.nanmean([cv2.resize(np.nan_to_num(a), (w, d), interpolation=cv2.INTER_AREA) / np.maximum(cv2.resize(np.isfinite(a).astype('f4'), (w, d), interpolation=cv2.INTER_AREA), .2) for a in S[:1]], 0)
open_ = np.clip((.36 + .5 * np.clip((south - .06) / .16, 0, 1) - tree) / .20, 0, 1) * np.clip((steep - .07) / .08, 0, 1) * np.clip(1 - built * 3, 0, 1); thin = np.clip((.80 - mean) / .55, 0, 1) * open_; deep = np.clip((dep - .30) / 1.1, 0, 1) * np.clip(1 - built * 3, 0, 1) * (thin < .1)
v = 128 * (1 - thin) + 127 * deep; v = cv2.GaussianBlur(v.astype('f4'), (0, 0), .8); v = np.uint8(np.clip(v, 0, 255)); cv2.imwrite(f'{P}/web/snow.webp', v, [cv2.IMWRITE_WEBP_QUALITY, 80])
j = f'{P}/web/world.json'; J['snowmap'] = 1; json.dump(J, open(j, 'w'), separators=(',', ':'))
print('snow map: %d days, thin on %.1f%%, deep on %.1f%% of the ground, %d KB' % (len(N), 100 * (thin > .25).mean(), 100 * (deep > .25).mean(), os.path.getsize(f'{P}/web/snow.webp') // 1000))
if 'say' in sys.argv:
    k = (tree < .1) & (built < .02) & (steep > .15); print('open slopes, snow by how far they face south (rows) and height (columns 0, 120, 240, 360, 480+ m)')
    for lo in np.arange(-.6, .6, .15): print('%5.2f' % lo, [('%.2f' % mean[m].mean() if (m := k & (south >= lo) & (south < lo + .15) & (hh >= e) & (hh < e + 120)).sum() > 40 else '-') for e in range(0, 600, 120)])
    cv2.imwrite(f'{P}/raw/snow/say.png', np.hstack([v, np.uint8(np.nan_to_num(mean) * 255), np.uint8(tree * 255)]))
