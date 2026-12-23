"""Where the sharp 2025 photograph is white, the County-wide one of the same summer. python aspen/wider.py PLACE"""
import os, sys, json, numpy as np, cv2, concurrent.futures as cf, urllib.request, time, urllib.error
P = sys.argv[1]; S = f'{P}/raw/air25/'; g = json.load(open(S + 'grid.json')); J = []
for r in range(g['r0'], g['r1'] + 1):
    for c in range(g['c0'], g['c1'] + 1):
        f = f'{S}{r}_{c}'; im = cv2.imdecode(np.fromfile(f, 'u1'), cv2.IMREAD_COLOR) if os.path.exists(f) and os.path.getsize(f) else None
        if im is None or (im.min(-1) > 250).mean() > .10: J.append((r, c))
print('white', len(J), flush=True)
def one(q):
    f = f'{S}c{q[0]}_{q[1]}'
    if os.path.exists(f): return 1
    for k in range(4):
        try: b = urllib.request.urlopen(urllib.request.Request(f'https://maps.pitkincounty.com/arcgis/rest/services/Pitkin_2025/MapServer/tile/{g["level"]}/{q[0]}/{q[1]}', headers={'User-Agent': 'flint-place/1 (personal project)'}), timeout=40).read(); open(f, 'wb').write(b); return 1
        except urllib.error.HTTPError as e:
            if e.code == 404: return 0
            time.sleep(1 + k)
        except Exception: time.sleep(1 + k)
    return 0
with cf.ThreadPoolExecutor(10) as p:
    n = ok = 0
    for v in p.map(one, J):
        n += 1; ok += v
        if n % 200 == 0: print(n, ok, flush=True)
print('done', ok, flush=True)
