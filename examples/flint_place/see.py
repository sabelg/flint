"""python see.py PLACE lat lon heading [pitch] : which walls of our world stand in that view, and where: pixels of 1280 x 651, 90 degrees up and down"""
import sys, json, math, numpy as np, planes
from rasterio.warp import transform
P = sys.argv[1]; M = json.load(open(f'{P}/place.json')); u = M['unit']
def world(la, lo): x, y = transform('EPSG:4326', f"EPSG:{M['crs']}", [lo], [la]); return np.array([(x[0] - M['x0']) * u, M['deep'] - (y[0] - M['y0']) * u])
def see(la, lo, head, pitch=0, reach=70):
    c = world(la, lo); h = math.radians(head); p = math.radians(pitch); fw = np.array([math.sin(h), -math.cos(h)]); rt = np.array([math.cos(h), math.sin(h)]); L = planes.planes(P, (c[0] - reach, c[1] - reach, c[0] + reach, c[1] + reach), 3.); near = min(L, key=lambda q: math.hypot(q[0] - c[0], q[1] - c[1])); gy = near[4]; out = []
    for q in L:
        a = math.radians(q[2]); n = np.array([math.sin(a), -math.cos(a)]); t = np.array([n[1], -n[0]]); m = np.array(q[:2]); d = (c - m) @ n
        if d < 1: continue
        X = []
        for s in (-1, 1):
            e = m + t * s * q[3] / 2 - c; z = e @ fw; X.append((640 + 325.5 * (e @ rt) / z, z) if z > .5 else None)
        if None in X: continue
        if X[1][0] < 0 or X[0][0] > 1280 or X[1][0] - X[0][0] < 12: continue
        out.append((round(X[0][0]), round(X[1][0]), round(325.5 - 325.5 * (q[5] - gy - 2.5) / X[0][1]), round(325.5 + 325.5 * (gy + 2.5 - q[4]) / X[0][1]), round(d, 1), *q))
    return c, sorted(out, key=lambda o: o[4])
if __name__ == '__main__':
    c, o = see(*[float(v) for v in sys.argv[2:]]); print('camera', c.round(1), '| left right top base dist | x z facing width foot top n kind')
    for q in o[:24]: print(*q)
