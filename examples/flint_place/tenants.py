"""python tenants.py PLACE : give the fronts without a name to the businesses of PLACE/tenants.txt, each to one near its place on the map. After blocks.py, before paint.py."""
import sys, json, numpy as np
from scipy.optimize import linear_sum_assignment
from rasterio.warp import transform
P = sys.argv[1]; M = json.load(open(f'{P}/place.json')); W = json.load(open(f'{P}/web/world.json')); u = M['unit']
Q = [l.rstrip('\n').split('|') for l in open(f'{P}/tenants.txt', encoding='utf8') if l.strip() and l[0] != '#']; have = {s[0] for s in W['signs']}; Q = [q for q in Q if q[0] not in have]
x, y = transform('EPSG:4326', f"EPSG:{M['crs']}", [float(q[2]) for q in Q], [float(q[3]) for q in Q]); f = 1 if M['crs'] in (26913, 32613) else u
A = np.array([[(a - M['x0']) * f, M['deep'] - (b - M['y0']) * f] for a, b in zip(x, y)]); F = [i for i, s in enumerate(W['signs']) if not s[0] and s[9] != 1 and s[6] > 3]; B = np.array([[W['signs'][i][1], W['signs'][i][3]] for i in F])
d = np.hypot(*(A[:, None] - B[None]).transpose(2, 0, 1)); same = np.array([[W['signs'][i][7] == int(q[1]) for i in F] for q in Q]); a, b = linear_sum_assignment(np.where(d < 62, d ** 1.4 - same * 9, 1e5)); n = 0; far = []
for i, j in zip(a, b):
    if d[i, j] > 62: far.append(Q[i][0]); continue
    s = W['signs'][F[j]]; s[0] = Q[i][0]; s[7] = int(Q[i][1]); n += 1
last = max(i for i, s in enumerate(W['signs']) if s[0]); W['signs'].sort(key=lambda s: not s[0]); json.dump(W, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('fronts given a name', n, 'left without', sum(1 for s in W['signs'] if not s[0]), 'no front near', far, 'median distance', round(float(np.median(d[a, b])), 1))
