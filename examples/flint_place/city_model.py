"""The City of Aspen's own 3D buildings (I3S scene layer, CC BY 4.0 Map Aspen) read into walls, roofs and photographed fronts."""
import json, struct, math, os, numpy as np, cv2
from pyproj import Transformer


def f32hash(x, y):
    x, y = np.float32(x), np.float32(y); q0, q1 = np.modf(x * np.float32(.1031))[0], np.modf(y * np.float32(.1030))[0]; d = q0 * (q1 + np.float32(33.33)) + q1 * (q0 + np.float32(33.33)); a0, a1 = q0 + d, q1 + d; return np.modf((a0 + a1) * a0 * np.float32(13.7))[0]


S = np.arange(256); HS = [f32hash(S + o, S * .37 + 3 + o) for o in (0, 17.3, 41.9)]
ROOF = np.array([(.105, .10, .098), (.17, .125, .09), (.075, .078, .085), (.22, .175, .135), (.15, .155, .15), (.24, .105, .06), (.10, .135, .115), (.19, .185, .18)]); RC = ROOF[np.minimum((HS[0] * 7.99).astype(int), 7)]


def load(P, C, gz):
    """gz(x, z) -> ground height in metres. Returns buildings: list of dict(pos (n,3,3), nrm (n,3), uv (n,3,2) or None, node, color, centre)."""
    O = f'{P}/raw/city/'; N = json.load(open(O + 'nodes.json')); A = Transformer.from_crs(3857, C['crs'], always_xy=True); out = []
    for n in N:
        if n.get('children') or not n.get('mesh'): continue
        b = open(f'{O}b/{n["index"]}.geo', 'rb').read(); vc, fc = struct.unpack_from('<II', b); o = 8; p = np.frombuffer(b, '<f4', vc * 3, o).reshape(-1, 3).astype('f8') + n['obb']['center']; o += vc * 12; nr = np.frombuffer(b, '<f4', vc * 3, o).reshape(-1, 3); o += vc * 12; uv = np.frombuffer(b, '<f4', vc * 2, o).reshape(-1, 2); o += vc * 8; c = np.frombuffer(b, 'u1', vc * 4, o).reshape(-1, 4); o += vc * 4; d = n['mesh']['material']['definition']
        reg = None
        if len(b) - o == vc * 8 + fc * 16: reg = np.frombuffer(b, '<u2', vc * 4, o).reshape(-1, 4) / 65535.; o += vc * 8
        o += fc * 8; fr = np.frombuffer(b, '<u4', fc * 2, o).reshape(-1, 2); e, nn = A.transform(p[:, 0], p[:, 1]); q = np.c_[(e - C['x0']) * C['unit'], p[:, 2], C['deep'] - (nn - C['y0']) * C['unit']]
        for a, z in fr:
            i = slice(a * 3, (z + 1) * 3); t = q[i].reshape(-1, 3, 3); 
            if not len(t): continue
            g = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); ar = np.linalg.norm(g, axis=1); ok = ar > 1e-3; t, g = t[ok], g[ok] / ar[ok, None]; m = t.reshape(-1, 3).mean(0)
            if not len(t) or not (4 < m[0] < C['wide'] - 4 and 4 < m[2] < C['deep'] - 4): continue
            s = nr[i].reshape(-1, 3, 3)[ok].mean(1); s = np.c_[s[:, 0], s[:, 2], -s[:, 1]]; g *= np.where((g * s).sum(1) < 0, -1, 1)[:, None]; u = uv[i].reshape(-1, 3, 2)[ok]; out.append(dict(t=t, n=g, uv=u if d == 2 else None, reg=(reg[i][::3][ok] if reg is not None else np.tile([[0., 0, 1, 1]], (len(t), 1))) if d == 2 else None, node=n['index'], col=np.median(c[i][:, :3], 0) / 255., c=m[[0, 2]]))
    return out


def fronts(blds, P, px=26, size=4096, cap=9.):
    """Pack the photographed walls into pictures. Each triangle keeps its place in the atlas."""
    O = f'{P}/raw/city/b/'; jobs = []
    for bi, b in enumerate(blds):
        if b['uv'] is None: continue
        w = np.abs(b['n'][:, 1]) < .45; ext = np.ptp(b['uv'], axis=1).max(1) > 2e-3; k = np.nonzero(w & ext)[0]; key = {}
        for i in k: n = b['n'][i]; key.setdefault((round(math.atan2(n[2], n[0]) / .06), round(float(n[0] * b['t'][i, 0, 0] + n[2] * b['t'][i, 0, 2]) / .3), tuple(np.round(b['reg'][i] * 4096).astype(int))), []).append(i)
        for idx in key.values(): idx = np.array(idx); jobs.append((bi, idx, b['uv'][idx].reshape(-1, 2).min(0), b['uv'][idx].reshape(-1, 2).max(0)))
    cache = {}; rect = []
    for bi, idx, lo, hi in jobs:
        b = blds[bi]; t = b['t'][idx].reshape(-1, 3); H = np.ptp(t[:, 1]); n = b['n'][idx[0]]; L = np.ptp(t[:, 0] * -n[2] + t[:, 2] * n[0]); f = f'{O}{b["node"]}.jpg'
        if L < .5 or H < .8 or not os.path.exists(f): rect.append(None); continue
        im = cache.get(f)
        if im is None: im = cache[f] = cv2.imread(f)
        h, w = im.shape[:2]; rg = b['reg'][idx[0]]; cell = im[int(rg[1] * h):max(int(rg[1] * h) + 2, int(math.ceil(rg[3] * h))), int(rg[0] * w):max(int(rg[0] * w) + 2, int(math.ceil(rg[2] * w)))]
        if min(cell.shape[:2]) < 4 or (hi - lo).max() > 60: rect.append(None); continue
        nat = max(cell.shape[1] * (hi[0] - lo[0]) / max(L, .1), cell.shape[0] * (hi[1] - lo[1]) / max(H, .1)); px_ = min(px, max(20, nat * 1.1)); cw, ch = max(12, min(int(L * px_), 2600)), max(12, min(int(H * px_), 1250)); gx, gy = np.meshgrid(lo[0] + (np.arange(cw) + .5) / cw * (hi[0] - lo[0]), lo[1] + (np.arange(ch) + .5) / ch * (hi[1] - lo[1])); sx, sy = cell.shape[1] * (hi[0] - lo[0]) / cw, cell.shape[0] * (hi[1] - lo[1]) / ch; g_ = cv2.resize(cell, (max(4, int(cell.shape[1] / max(sx, 1))), max(4, int(cell.shape[0] / max(sy, 1)))), interpolation=cv2.INTER_AREA); m = lambda v: np.where((v < 0) | (v > 1), v - np.floor(v), v); crop = cv2.remap(g_, np.float32(m(gx) * g_.shape[1] - .5), np.float32(m(gy) * g_.shape[0] - .5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); rect.append([crop, cw, ch, L, H])
    order = sorted([i for i, r in enumerate(rect) if r], key=lambda i: -rect[i][2]); pages = []; pg = np.zeros((size, size, 3), 'u1'); x = y = sh = 0; place = {}
    for i in order:
        c, cw, ch, _, _ = rect[i]
        if x + cw + 8 > size: x = 0; y += sh; sh = 0
        if y + ch + 8 > size: pages.append(pg); pg = np.zeros((size, size, 3), 'u1'); x = y = sh = 0
        pg[y:y + ch + 8, x:x + cw + 8] = cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_REPLICATE); place[i] = (len(pages), x + 4, y + 4, cw, ch); x += cw + 8; sh = max(sh, ch + 8)
    pages.append(pg); T = []
    for i, (bi, idx, lo, hi) in enumerate(jobs):
        if i not in place: continue
        pgn, X, Y, cw, ch = place[i]; b = blds[bi]; u = (b['uv'][idx] - lo) / np.maximum(hi - lo, 1e-9); T.append((bi, idx, pgn, np.stack([(X + u[..., 0] * cw) / size, (Y + u[..., 1] * ch) / size], -1), rect[i][0].reshape(-1, 3).mean(0)))
    return pages, T
