"""Lifts that the town bake left out: those the open map draws with only a few points. python lifts.py PLACE   (in rebuild.sh, before parkthings.py)
Nell Bell (2026) stands for the Little Nell and Bell Mountain chairs, and Lift 1A is gone: the County's list of lifts is older than that."""
import sys, json, math
from pyproj import Transformer
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; T = Transformer.from_crs(4326, C['crs'], always_xy=True); f = f'{P}/web/world.json'; W = json.load(open(f)); L = W['extra'].setdefault('lifts', []); have = {l['name'] for l in L}
SLOW = {'Panda Peak', 'Five Trees', 'Thunderbowl'}
for e in json.load(open(f'{P}/raw/osm.json'))['elements']:
    t = e.get('tags') or {}; n = t.get('name', '')
    if t.get('aerialway') != 'chair_lift' or n in have or not 1 < len(e.get('geometry') or []) < 5: continue
    q = [T.transform(v['lon'], v['lat']) for v in e['geometry']]; q = [((x - C['x0']) * F, C['deep'] - (y - C['y0']) * F) for x, y in q]
    if not all(-1500 < x < C['wide'] + 1500 and z < C['deep'] + 5000 for x, z in q): continue
    o = [q[0]]
    for a, b in zip(q[:-1], q[1:]): k = max(1, round(math.hypot(b[0] - a[0], b[1] - a[1]) / 105)); o += [(a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k) for i in range(1, k + 1)]
    L.append(dict(kind='chair', name=n, p=[[round(x, 1), round(z, 1)] for x, z in o])); print('lift', n, len(o), 'points', L[-1]['p'][0], L[-1]['p'][-1])
for l in L: l['slow'] = int(l['name'] in SLOW)
json.dump(W, open(f, 'w'), separators=(',', ':')); print('lifts', len(L))
