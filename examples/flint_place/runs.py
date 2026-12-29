"""Ski runs of the mountain over town from OpenStreetMap, top to bottom. python runs.py PLACE -> extra.runs"""
import sys, json, numpy as np
from pyproj import Transformer
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); T = Transformer.from_crs(4326, C['crs'], always_xy=True); R = []
for e in json.load(open('free/piste.json'))['elements']:
    g = e.get('geometry') or []
    if e['type'] != 'way' or e['tags'].get('area') == 'yes' or len(g) < 3: continue
    x, y = T.transform([p['lon'] for p in g], [p['lat'] for p in g]); q = np.c_[(np.array(x) - C['x0']) * C['unit'], C['deep'] - (np.array(y) - C['y0']) * C['unit']]
    if not ((q[:, 0] > 2900) & (q[:, 0] < 5300) & (q[:, 1] > 3650) & (q[:, 1] < 8400)).all(): continue
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if s[-1] < 90: continue
    t = np.linspace(0, s[-1], max(3, int(s[-1] / 28))); R.append(np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])].round(1).ravel().tolist())
W = json.load(open(f'{P}/web/world.json')); W['extra']['runs'] = R; json.dump(W, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('ski runs', len(R))
