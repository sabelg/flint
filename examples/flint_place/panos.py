"""python panos.py PLACE "Street name" STEP x0 x1 z0 z1 : points along a street as latitude and longitude, to look at in Street View"""
import json, sys, numpy as np
from rasterio.warp import transform
P, name, step = sys.argv[1], sys.argv[2], float(sys.argv[3]); x0, x1, z0, z1 = map(float, sys.argv[4:8]); M = json.load(open(f'{P}/place.json')); W = json.load(open(f'{P}/web/world.json')); u = M['unit']; f = 1 if M['crs'] in (26913, 32613) else u
got = []
for n, p in W['streets']:
    if n != name: continue
    q = np.array(p, float).reshape(-1, 2); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    for s in np.arange(step / 2, d[-1], step):
        c = np.array([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])])
        if x0 < c[0] < x1 and z0 < c[1] < z1 and all(np.hypot(*(c - g)) > step * .7 for g in got): got.append(c)
for c in sorted(got, key=lambda c: tuple(c)):
    lo, la = transform(f"EPSG:{M['crs']}", 'EPSG:4326', [c[0] / f + M['x0']], [M['y0'] + (M['deep'] - c[1]) / f]); print(name, c.round(0), f'{la[0]:.6f},{lo[0]:.6f}')
