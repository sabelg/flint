"""Main Street laid out straight from the air photo, to read the paint: python mainstrip.py PLACE -> /tmp/main.npz (picture along the street, 10 px/m) """
import sys, json, os, numpy as np, cv2
from pyproj import Transformer
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); D, U = C['deep'], C['unit']; S = f'{P}/raw/air25/'; g = json.load(open(S + 'grid.json')); X = Transformer.from_crs(C['crs'], 3857, always_xy=True)
def axis(place=P):
    """the middle of the street from west to east, a point every half metre, smoothed"""
    T = json.load(open(f'{place}/town.json')); q = [np.array(l['p']) for l in T['lanes'] if 'Main Street' in l['name']]; q = [a if a[0, 0] < a[-1, 0] else a[::-1] for a in q]; q.sort(key=lambda a: a[0, 0]); a = np.concatenate(q); a = a[np.r_[True, np.hypot(*np.diff(a, axis=0).T) > .3]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]; k = np.arange(0, s[-1], .5); b = np.c_[np.interp(k, s, a[:, 0]), np.interp(k, s, a[:, 1])]; w = np.hanning(61); w /= w.sum(); p = np.pad(b, ((30, 30), (0, 0)), mode='reflect', reflect_type='odd'); return np.c_[np.convolve(p[:, 0], w, 'valid'), np.convolve(p[:, 1], w, 'valid')]
if __name__ == '__main__':
    A = axis(); s = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]; R = 10; L = int(s[-1] * R); H = int(30 * R); u = np.arange(L) / R; c = np.c_[np.interp(u, s, A[:, 0]), np.interp(u, s, A[:, 1])]; d = np.gradient(c, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]  # n points south
    v = (np.arange(H) + .5) / R - 15; x = c[None, :, 0] + n[None, :, 0] * v[:, None]; z = c[None, :, 1] + n[None, :, 1] * v[:, None]; mx, my = X.transform(C['x0'] + x / U, C['y0'] + (D - z) / U); px = (mx - g['ox']) / g['res']; py = (g['oy'] - my) / g['res']; c0, c1, r0, r1 = int(px.min() // 256), int(px.max() // 256), int(py.min() // 256), int(py.max() // 256); I = np.zeros(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 3), 'u1')
    for r in range(r0, r1 + 1):
        for q in range(c0, c1 + 1):
            f = f'{S}{r}_{q}'; im = cv2.imdecode(np.fromfile(f, 'u1'), 1) if os.path.exists(f) and os.path.getsize(f) > 200 else None
            if im is not None: I[(r - r0) * 256:(r - r0 + 1) * 256, (q - c0) * 256:(q - c0 + 1) * 256] = im
    O = np.concatenate([cv2.remap(I, np.float32(px[:, i:i + 8000] - c0 * 256 - .5), np.float32(py[:, i:i + 8000] - r0 * 256 - .5), cv2.INTER_CUBIC) for i in range(0, L, 8000)], 1); np.savez('/tmp/main.npz', O=O, c=c, n=n); print(O.shape, 'x from', c[0], 'to', c[-1])
    f = O.astype('f4'); yel = np.clip((f[..., 2] + f[..., 1]) / 2 - f[..., 0], 0, 255) - 8 * 0; yel = cv2.GaussianBlur(yel, (41, 5), 0)
    cv2.imwrite('/tmp/yel.jpg', np.clip(yel * 4, 0, 255))
