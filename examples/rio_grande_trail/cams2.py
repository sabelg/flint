"""Extra test cameras: python cams2.py -> river.bin (0 river bank, 1 low by the water, 2 across to the hill, 3 soil close up, 4 slope)"""
import struct, numpy as np
from scipy import ndimage as nd
z = np.load('ride.npz'); C, side = z['C'], z['side']; D = np.load('layers.npz'); R = 700; px = float(D['px']); datum = float(D['datum']); G = D['G'] - datum; river = D['river']; n = len(G)
ww = nd.gaussian_filter(river.astype('f4'), 7); lev = nd.gaussian_filter(np.where(river, G, 0), 7) / np.maximum(ww, 1e-3)
def along(s, up=1.62, off=0.): q = s / .5; c = np.array([np.interp(q, np.arange(len(C)), C[:, k]) for k in range(3)]); d = np.array([np.interp(q, np.arange(len(C)), side[:, k]) for k in range(3)]); c = c + d * off; return np.array([c[0], c[1] + up, c[2]])
def cell(p): return int((p[2] + R) / px), int((p[0] + R) / px)
def h(p): return float(G[cell(p)])
def shore(s):
    """First water going from the path towards the river."""
    for o in np.arange(3, 60, .5):
        for sg in (-1, 1):
            p = along(s, 0, sg * o)
            if river[cell(p)]: return sg, o, p, float(lev[cell(p)])
out = []
for s in (30, 70, 120, 200, 240): print(s, [np.round(v, 1) for v in shore(s)])
sg, o, p, l = shore(70); e = along(70, 0, sg * (o - 1.0)); t = along(110, 0, sg * (o + 7)); out.append(((e[0], max(h(e), l) + 1.55, e[2]), (t[0], l + .4, t[2]), 34, 12., 5.6))
sg, o, p, l = shore(78); e = along(78, 0, sg * (o + 1.2)); t = along(100, 0, sg * (o + 5)); out.append(((e[0], l + .45, e[2]), (t[0], l + .35, t[2]), 34, 4., 4.))
e = along(262, 1.7, .2); sg, o, p, l = shore(262); t = along(262, 0, sg * 110); out.append((tuple(e), (t[0], e[1] + 6, t[2]), 34, 40., 8.))
zz = np.load('water.npz', allow_pickle=True); W = zz['wg']; q = zz['wk'] & (W[5] > .8); X, Z, U = W[0][q], W[1][q], W[3][q]; dd = np.array([np.min(np.hypot(C[20:560, 0] - a, C[20:560, 2] - b)) for a, b in zip(X[::400], Z[::400])]); kk = np.argmin(dd); bx, bz = X[::400][kk], Z[::400][kk]; i_ = np.argmin(np.hypot(C[:, 0] - bx, C[:, 2] - bz)); print('rapids at', i_ * .5, dd[kk]); sg, o, p, l = shore(max(i_ * .5 - 14, 20)); e = along(max(i_ * .5 - 14, 20), 0, sg * (o - .6)); out.append(((e[0], max(h(e), l) + 1.3, e[2]), (bx, l + .2, bz), 34, 12., 5.6))
e = along(172, .95, 1.5); t = along(174.5, .0, 3.2); out.append((tuple(e), tuple(t), 36, 2.2, 5.6))
sg, o, p, l = shore(40); e = along(40, 1.6, 0); t = along(75, .2, sg * 14); out.append((tuple(e), tuple(t), 34, 18., 8.))
v = open('views.bin', 'rb').read(); b = v[:24] + struct.pack('<I', len(out))
for e, t, f, a, s in out: q = (e[0], e[1], -e[2], t[0], t[1], -t[2]); b += struct.pack('<15f', *q, f, a, s, *q)
open('river.bin', 'wb').write(b)
