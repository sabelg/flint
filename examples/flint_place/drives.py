"""Scenic drives: the shortest way by road through a list of places. python drives.py PLACE -> extra.drives in world.json (PLACE/drives.json: [[name, [[x, z], ...]], ...])"""
import sys, json, math, heapq, numpy as np
P = sys.argv[1]; T = json.load(open(f'{P}/town.json')); F = f'{P}/web/world.json'; J = json.load(open(F)); W, D = J['wide'], J['deep']; G = {}; ok = ('residential', 'secondary', 'primary', 'tertiary', 'trunk', 'unclassified', 'living_street', 'secondary_link', 'primary_link', 'trunk_link'); C = dict(trunk=.9, primary=.9, secondary=.95)
key = lambda q: (round(q[0], 1), round(q[1], 1))
for l in T['lanes']:
    if l['kind'] not in ok: continue
    p = [q for q in l['p'] if 25 < q[0] < W - 25 and 25 < q[1] < D - 25]
    for a, b in zip(p, p[1:]):
        d = math.dist(a, b)
        if d > 260 or d < .01: continue
        d *= C.get(l['kind'], 1); G.setdefault(key(a), []).append((key(b), d))
        if not l.get('one'): G.setdefault(key(b), []).append((key(a), d))
        else: G.setdefault(key(b), [])
K = np.array(list(G)); L = list(G); snap = lambda q: L[int(np.argmin(np.hypot(*(K - q).T)))]
def way(a, b, last):
    best = {(a, last): 0.}; came = {}; h = [(0., a, last)]
    while h:
        f, p, pr = heapq.heappop(h)
        if p == b:
            o = [p]; s = (p, pr)
            while s in came: s = came[s]; o.append(s[0])
            return o[::-1], pr
        if f > best[(p, pr)] + 1e-6: continue
        for q, d in G[p]:
            c = f + d
            if pr is not None:  # no turning on the spot, few sharp corners
                u, v = np.subtract(p, pr), np.subtract(q, p); cs = float(u @ v / max(np.hypot(*u) * np.hypot(*v), .01)); c += 900 if cs < -.8 else 40 if cs < -.2 else 12 if cs < .5 else 0
            if c < best.get((q, p), 1e18): best[(q, p)] = c; came[(q, p)] = (p, pr); heapq.heappush(h, (c, q, p))
    raise SystemExit(f'no road from {a} to {b}')
from shiftlanes import Shift; SH = Shift(P); R = []
for name, pts in json.load(open(f'{P}/drives.json')):
    pts = [snap(q) for q in pts]; o, last = [], None
    for a, b in zip(pts, pts[1:]): w, last = way(a, b, last); o += w[1 if o else 0:]
    q = [o[0]]; [q.append(z) for z in o[1:] if math.dist(z, q[-1]) > .5]; n = round(sum(math.dist(a, b) for a, b in zip(q, q[1:]))); q = [tuple(map(float, z)) for z in np.asarray(SH.line(None, q)).reshape(-1, 2)]; print(name, n, 'm', len(q), 'points'); R.append(dict(name=name, p=[round(float(v), 1) for z in q for v in z]))
J['extra']['drives'] = R; json.dump(J, open(F, 'w'), separators=(',', ':'))
