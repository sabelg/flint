"""Step 2d: the aerial photograph as ground and roofs. python bake_air.py PLACE -> PLACE/web/air/X_Z.webp (1024, 25 cm), sX_Z.webp (512) and mid.webp (2 m).
Where the photograph shows something hard (tarmac, gravel, stone, roofs) alpha is 1 and rgb is its colour; where plants grow alpha is 0 and rgb is only light and dark, because our season is another one."""
import sys, json, os, math, numpy as np, cv2
from scipy import ndimage as nd
from pyproj import Transformer
from concurrent.futures import ProcessPoolExecutor
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D, U = C['wide'], C['deep'], C['unit']; S = f'{P}/raw/air25/'; g = json.load(open(S + 'grid.json')); OUT = f'{P}/web/air/'; X = Transformer.from_crs(C['crs'], 3857, always_xy=True); N = 1024; M = 96; R = 256 / N
def source(c0, c1, r0, r1):
    A = np.zeros(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 3), 'u1')
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            f = f'{S}{r}_{c}'
            if os.path.exists(f) and os.path.getsize(f) > 200:
                im = cv2.imdecode(np.fromfile(f, 'u1'), cv2.IMREAD_COLOR)
                e = f'{S}c{r}_{c}'
                if im is not None and os.path.exists(e) and os.path.getsize(e) > 200:  # beyond the sharp photograph the County's wider one goes on
                    k = cv2.imdecode(np.fromfile(e, 'u1'), cv2.IMREAD_COLOR); wm = np.uint8(im.min(-1) > 250); wm = cv2.morphologyEx(cv2.copyMakeBorder(wm, 24, 24, 24, 24, cv2.BORDER_REPLICATE), cv2.MORPH_OPEN, np.ones((9, 9), 'u1')); wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((23, 23), 'u1'))[24:-24, 24:-24] > 0
                    if k is not None: im = np.where(wm[..., None], k, im)
                if im is not None: A[(r - r0) * 256:(r - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = im
    return A
def one(q):
    i, j = q; Z = one.Z; x = (np.arange(-M, N + M) + .5) * R + i * 256; z = (np.arange(-M, N + M) + .5) * R + j * 256; gx, gz = np.meshgrid(x[::32], z[::32]); mx, my = X.transform(C['x0'] + gx / U, C['y0'] + (D - gz) / U); u = (np.asarray(mx) - g['ox']) / g['res']; v = (g['oy'] - np.asarray(my)) / g['res']; n2 = N + 2 * M; c0, c1, r0, r1 = int(u.min() // 256), int(u.max() // 256 + 1), int(v.min() // 256), int(v.max() // 256 + 1); A = source(c0, c1, r0, r1); k = np.arange(n2) / 32.; ku, kv = np.meshgrid(k, k); up = lambda a: nd.map_coordinates(a, [np.minimum(kv, a.shape[0] - 1.001), np.minimum(ku, a.shape[1] - 1.001)], order=1)
    # the last bit beyond the coarse grid is a straight line, good enough for the margin
    I = cv2.remap(A, np.float32(up(u) - c0 * 256 - .5), np.float32(up(v) - r0 * 256 - .5), cv2.INTER_LINEAR)
    lo = lambda A_: cv2.remap(A_, np.float32(np.tile(x * 2 - .5, (n2, 1))), np.float32(np.tile((z * 2 - .5)[:, None], (1, n2))), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    H = lo(Z['H']); bl = lo(Z['mask'].astype('f4')) > .5; rd = lo(Z['road'].astype('f4')) > .5; wt = lo(Z['water'].astype('f4')) > .5
    f = I.astype('f4') / 255; b, gg, r_ = cv2.split(f); s = b + gg + r_ + 1e-3; ex = (2 * gg - r_ - b) / s; L = (.12 * b + .6 * gg + .28 * r_); tall = cv2.dilate(np.uint8((H > 1.9) & ~bl), np.ones((7, 7), 'u1')) > 0
    veg = cv2.GaussianBlur(np.float32((ex > .055) & ~bl), (0, 0), 1.2) > .45; wh = np.uint8((f.min(-1) > .972) & ~bl); wh = cv2.morphologyEx(wh, cv2.MORPH_OPEN, np.ones((11, 11), 'u1')); cn, lb, stt, _ = cv2.connectedComponentsWithStats(wh); wh = np.isin(lb, [i_ for i_ in range(1, cn) if stt[i_, 4] > 40000]); wh = cv2.dilate(cv2.morphologyEx(np.uint8(wh), cv2.MORPH_CLOSE, np.ones((41, 41), 'u1')), np.ones((9, 9), 'u1')) > 0 if wh.any() else wh; none = (s < .03) | wh; dark = (L < .235) & (b > r_ * .97) & ~rd & ~bl; dark = cv2.dilate(np.uint8(dark), np.ones((5, 5), 'u1')) > 0; hard = ~(veg | tall | wt | none | dark); hard = cv2.morphologyEx(np.uint8(hard), cv2.MORPH_OPEN, np.ones((3, 3), 'u1')) > 0
    # shadows lifted: compared with the brightness round about, on hard ground only
    def lift(img, m, sig, pw):
        w = cv2.GaussianBlur(np.float32(m), (0, 0), sig) + 1e-3; mean = cv2.GaussianBlur(L * m, (0, 0), sig) / w; k = np.clip((mean / np.maximum(L, .04)), .6, 2.6) ** pw; return img * k[..., None]
    F = lift(f, hard & ~bl, 14, .55); Rf = lift(f, bl, 10, .30); ko = cv2.dilate(np.uint8(bl), np.ones((9, 9), 'u1')) > 0; gm = hard & ~ko; rm = cv2.erode(np.uint8(bl), np.ones((7, 7), 'u1')) > 0
    near = lambda img, m: img[tuple(nd.distance_transform_edt(~m, return_distances=False, return_indices=True))] if m.any() else img
    ring = ko & ~bl; F = np.where(ring[..., None], near(F, gm), F); hd_ = np.where(ring, near(np.float32(hard), ~ko), hard)
    roof = np.where((bl & ~rm)[..., None], near(Rf, rm), Rf) if rm.any() else Rf
    # plants: only the light and dark of the lawn, never the trees
    vm = ~hard & ~tall & ~bl & ~none; w = cv2.GaussianBlur(np.float32(vm), (0, 0), 9) + 1e-3; mean = cv2.GaussianBlur(L * vm, (0, 0), 9) / w; ra = np.where(vm, np.clip(L / np.maximum(mean, .03), .55, 1.7), 1.); ra = cv2.GaussianBlur(np.float32(ra), (0, 0), .7); blp = bl & ~none; a = cv2.GaussianBlur(np.float32(np.where(blp, 1, hd_)), (0, 0), 1.0); col = np.where(bl[..., None], roof, F); col = np.where((np.where(blp, 1, hd_) > .5)[..., None], col, (ra * .5)[..., None]); O_ = np.dstack([np.clip(col, 0, 1), np.maximum(a, .04)]); O_ = np.uint8(np.round(O_ * 255)); T = O_[M:-M, M:-M]
    cv2.imwrite(f'{OUT}{i}_{j}.webp', T, [cv2.IMWRITE_WEBP_QUALITY, 56]); cv2.imwrite(f'{OUT}s{i}_{j}.webp', cv2.resize(T, (N // 2, N // 2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 56]); return i, j, cv2.resize(T, (128, 128), interpolation=cv2.INTER_AREA), float(hard.mean())
def init():
    Z = np.load(f'{P}/raster.npz'); big = (D * 2, W * 2); un = lambda k: np.unpackbits(Z[k])[:big[0] * big[1]].reshape(big); m = np.zeros(big, 'u1'); T = json.load(open(f'{P}/town.json')); [cv2.fillPoly(m, [np.int32(np.round(np.asarray(a) * 32)) for a in b['o'] if len(a) > 2], 1, cv2.LINE_8, 4) for b in T['buildings']]
    if os.path.exists(f'{P}/cityfoot.npy'): m = np.load(f'{P}/cityfoot.npy')
    one.Z = dict(H=Z['H'].astype('f4'), mask=m, road=un('road'), water=un('water'))
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); J = [(i, j) for j in range(D // 256) for i in range(W // 256)]; J = [tuple(map(int, a.split(','))) for a in sys.argv[2:]] or J; mid = np.zeros((D // 2, W // 2, 4), 'u1'); mid[..., :3] = 128
    with ProcessPoolExecutor(5, initializer=init) as p:
        for n, (i, j, t, h) in enumerate(p.map(one, J)): mid[j * 128:j * 128 + 128, i * 128:i * 128 + 128] = t; (n % 40 == 0 or len(J) < 9) and print(n, i, j, round(h, 2), flush=True)
    if len(J) > 9: cv2.imwrite(f'{P}/web/mid.webp', mid, [cv2.IMWRITE_WEBP_QUALITY, 72]); sz = lambda k: round(sum(os.path.getsize(OUT + f) for f in os.listdir(OUT) if (f[0] == 's') == k) / 1e6, 1); print('done', len(J), 'big', sz(False), 'MB small', sz(True), 'MB mid', round(os.path.getsize(f'{P}/web/mid.webp') / 1e6, 2), flush=True)
