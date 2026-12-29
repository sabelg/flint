"""Closer pieces of the County's 2025 aerial photograph, kept in raw/airfine. import air; a = air.Air(P); a.patch(cx, cz, ang, w, h, m) -> picture turned so that ang points right, m metres a pixel"""
import json, os, math, time, urllib.request, concurrent.futures as cf, numpy as np, cv2
from pyproj import Transformer
A = 'https://maps.pitkincounty.com/arcgis/rest/services/AspenArea_2025/MapServer'
class Air:
    def __init__(s, P, up=2):
        s.C = json.load(open(f'{P}/place.json')); g = json.load(open(f'{P}/raw/air25/grid.json')); s.z = g['level'] + up; s.r = g['res'] / 2 ** up; s.t, s.ox, s.oy = g['tile'], g['ox'], g['oy']; s.d = f'{P}/raw/airfine/{s.z}/' if up else f'{P}/raw/air25/'; os.makedirs(s.d, exist_ok=True); s.X = Transformer.from_crs(s.C['crs'], 3857, always_xy=True); s.m = {}
    def px(s, x, z):
        C = s.C; e, n = s.X.transform(C['x0'] + np.asarray(x) / C['unit'], C['y0'] + (C['deep'] - np.asarray(z)) / C['unit']); return (e - s.ox) / s.r, (s.oy - n) / s.r
    def one(s, q):
        f = f'{s.d}{q[1]}_{q[0]}'
        if not os.path.exists(f):
            b = None
            for k in range(4):
                try: b = urllib.request.urlopen(urllib.request.Request(f'{A}/tile/{s.z}/{q[1]}/{q[0]}', headers={'User-Agent': 'flint-place/1 (personal project)'}), timeout=40).read(); break
                except urllib.error.HTTPError as e:
                    if e.code == 404: b = b''; break
                    time.sleep(1 + k)
                except Exception: time.sleep(1 + k)
            if b is None: return None
            open(f, 'wb').write(b)
        b = np.fromfile(f, 'u1'); return cv2.imdecode(b, cv2.IMREAD_COLOR) if len(b) else None
    def get(s, L):
        L = [q for q in L if q not in s.m]
        with cf.ThreadPoolExecutor(6) as p:
            for q, im in zip(L, p.map(s.one, L)): s.m[q] = im
        while len(s.m) > 3000: s.m.pop(next(iter(s.m)))
    def patch(s, cx, cz, a, w, h, m):
        u, v = np.meshgrid((np.arange(int(w / m)) + .5) * m - w / 2, (np.arange(int(h / m)) + .5) * m - h / 2); X, Y = s.px(cx + math.cos(a) * u - math.sin(a) * v, cz + math.sin(a) * u + math.cos(a) * v); t = s.t; i0, i1, j0, j1 = int(X.min() // t), int(X.max() // t), int(Y.min() // t), int(Y.max() // t)
        s.get([(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]); B = np.zeros(((j1 - j0 + 1) * t, (i1 - i0 + 1) * t, 3), 'u1')
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                im = s.m.get((i, j))
                if im is not None: B[(j - j0) * t:(j - j0 + 1) * t, (i - i0) * t:(i - i0 + 1) * t] = im
        return cv2.remap(B, (X - i0 * t - .5).astype('f4'), (Y - j0 * t - .5).astype('f4'), cv2.INTER_AREA if m > s.r * 1.6 else cv2.INTER_LINEAR)
