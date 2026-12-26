"""Step 1c (Aspen): the City's streets, stormwater, bike share and historic sites, and the County's 2025 aerial photograph. python aspen/more.py PLACE. Only shapes and plain descriptions are asked for, never who edited them."""
import json, sys, os, gzip, math, time, urllib.request, urllib.parse, concurrent.futures as cf
P = sys.argv[1]; O = f'{P}/raw/city/'; T = f'{P}/raw/air25/'; os.makedirs(T, exist_ok=True); C = json.load(open(f'{P}/place.json'))
def raw(u, n=4):
    for k in range(n):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'flint-place/1 (personal project)', 'Accept-Encoding': 'gzip'}), timeout=40); b = r.read(); return gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b
        except urllib.error.HTTPError as e:
            if e.code == 404: return b''
            time.sleep(1 + k)
        except Exception as e: time.sleep(1 + k)
    return None
S = 'https://maps.cityofaspen.com/server/rest/services/'
for n, u, fl in (('sidewalks', 'EngStreets/EngStreets/MapServer/11', 'LAYER'), ('curbs', 'EngStreets/EngStreets/MapServer/3', 'OBJECTID'), ('crosswalks', 'EngStreets/EngStreets/MapServer/16', 'COMMENT'), ('stops', 'EngStreets/EngStreets/MapServer/21', 'desc_'), ('speeds', 'EngStreets/EngStreets/MapServer/22', 'text,facing,angle'), ('ramps', 'EngStreets/EngStreets/MapServer/8', 'Desc_'), ('bumps', 'EngStreets/EngStreets/MapServer/17', 'OBJECTID'), ('inlets', 'Stormwater/Stormwater/MapServer/2', 'INLETTYPE,ACCESSTYPE'), ('manholes', 'Stormwater/Stormwater/MapServer/4', 'OBJECTID'), ('bikes', 'Parking/Parking/MapServer/6', 'NAME,DOCK_PTS,STATIONTYPE'), ('ev', 'Transportation/Transportation/MapServer/0', 'OBJECTID'), ('historic', 'ComDev/ComDev/MapServer/9', 'YEAR_BUILT,LANDMARK,TYPE,NAME,NAT_REGIST')):
    if os.path.exists(O + n + '.json'): continue
    F = []; k = 0
    while True:
        q = json.loads(raw(S + u + '/query?' + urllib.parse.urlencode(dict(f='json', where='1=1', outFields=fl, outSR=4326, resultOffset=k, resultRecordCount=1000)))); f = q.get('features', []); F += f; k += len(f)
        if not f or (len(f) < 1000 and not q.get('exceededTransferLimit')): break
    json.dump(dict(features=F), open(O + n + '.json', 'w')); print(n, len(F), q.get('error', ''), flush=True)
A = 'https://maps.pitkincounty.com/arcgis/rest/services/AspenArea_2025/MapServer'; m = json.loads(raw(A + '?f=json')); t = m['tileInfo']; L = {l['level']: l['resolution'] for l in t['lods']}; print('levels', {k: round(v, 3) for k, v in list(L.items())[-8:]}, t['rows'], t['format'], t['origin'], flush=True)
from pyproj import Transformer
z = min(L, key=lambda k: abs(L[k] - .2986)); r = L[z] * t['cols']; X = Transformer.from_crs(C['crs'], 3857, always_xy=True); ox, oy = t['origin']['x'], t['origin']['y']; U = C['unit']; co = [X.transform(C['x0'] + a / U, C['y0'] + b / U) for a in (-4, C['wide'] + 4) for b in (-4, C['deep'] + 4)]; c0, c1 = [int((f(p[0] for p in co) - ox) / r) for f in (min, max)]; r0, r1 = [int((oy - f(p[1] for p in co)) / r) for f in (max, min)]
json.dump(dict(level=z, res=L[z], tile=t['cols'], ox=ox, oy=oy, c0=c0, c1=c1, r0=r0, r1=r1), open(T + 'grid.json', 'w')); J = [(i, j) for j in range(r0, r1 + 1) for i in range(c0, c1 + 1)]; print('level', z, 'tiles', len(J), flush=True)
def one(q):
    f = f'{T}{q[1]}_{q[0]}'
    if os.path.exists(f): return os.path.getsize(f)
    b = raw(f'{A}/tile/{z}/{q[1]}/{q[0]}')
    if b is None: return -1
    open(f, 'wb').write(b); return len(b)
n = s = bad = 0
with cf.ThreadPoolExecutor(10) as p:
    for v in p.map(one, J):
        n += 1; s += max(v, 0); bad += v < 0
        if n % 500 == 0: print(n, round(s / 1e6), 'MB', 'failed', bad, flush=True)
print('done', n, round(s / 1e6), 'MB failed', bad, flush=True)
