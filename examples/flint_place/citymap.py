"""Step 1d (Aspen): the City's own drawn map, read only and only inside our window: outlines and roof lines of buildings, edge of pavement, paved walks, driveways, parking, bridges, water, golf.
python citymap.py PLACE -> PLACE/raw/city/v/*.json : [{'p': [[x, z, height in metres], ...] per ring or path, 'a': fields}]"""
import json, sys, os, urllib.request, urllib.parse, time
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; O = f'{P}/raw/city/v/'; os.makedirs(O, exist_ok=True); R = 'https://maps.cityofaspen.com/server/rest/services/'
E = [C['x0'], C['y0'], C['x0'] + C['wide'] / F, C['y0'] + C['deep'] / F]
L = dict(structures=('Aspen/AspenEditEnabled', 6), rooflines=('Aspen/AspenEditEnabled', 7), driveways=('Aspen/AspenEditEnabled', 9), walks=('Aspen/AspenEditEnabled', 10), pavement=('Aspen/AspenEditEnabled', 11), bridges=('Aspen/AspenEditEnabled', 12), parking=('Aspen/AspenEditEnabled', 13), ditches=('Aspen/AspenEditEnabled', 3), waterline=('Aspen/AspenEditEnabled', 4), water=('Aspen/AspenEditEnabled', 5), fairways=('Aspen/Aspen', 0), waste=('EnvHealth/EnvHealth', 4), skitrails=('Parks/Parks', 4), skisigns=('Parks/Parks', 3), culverts=('Stormwater/Stormwater', 1), disabled=('Parking/Parking', 2), parkthings=('Parks/Parks', 0), parklines=('Parks/Parks', 1), plow=('EngStreets/EngStreets', 18), slabs=('EngStreets/EngStreets', 19), busstops=('Aspen/AspenEditEnabled', 2))
KEEP = {'Names', 'Route', 'CONDITION', 'Asset_Type', 'Subtype_', 'Sign1Text', 'LAYER', 'Layer', 'Source', 'SOURCE', 'TYPE', 'COURSE', 'WASTETYPE', 'CONTAINTYPE', 'CONTAINSIZE', 'winter_type', 'trailtype', 'difficulty', 'nordic', 'ski', 'dog', 'ped', 'Type', 'Name1', 'Name2', 'Name3', 'name', 'type', 'spaces', 'desc_', 'Condition'}  # no names, no addresses, no editors
def get(s, i, **k):
    u = f'{R}{s}/MapServer/{i}/query?' + urllib.parse.urlencode(k)
    for t in range(4):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'flint-place/1'}), timeout=25).read())
        except Exception as e: err = e; print('again', str(e)[:60], flush=True); time.sleep(2 + t * 3)
    raise err
tot = 0
for n, (s, i) in L.items():
    if os.path.exists(O + n + '.json') and len(sys.argv) < 3: continue
    q = dict(where='1=1', geometry=','.join(map(str, E)), geometryType='esriGeometryEnvelope', inSR=C['crs'], spatialRel='esriSpatialRelIntersects', f='json'); ids = get(s, i, returnIdsOnly='true', **q).get('objectIds') or []; out = []
    for k in range(0, len(ids), 80):
        J = get(s, i, objectIds=','.join(map(str, ids[k:k + 80])), outFields='*', outSR=C['crs'], returnZ='true', geometryPrecision=2, f='json')
        for f in J.get('features', []):
            g = f.get('geometry') or {}; ps = g.get('rings') or g.get('paths') or ([[[g['x'], g['y']]]] if 'x' in g else [])
            out.append(dict(p=[[[round((v[0] - C['x0']) * F, 2), round(C['deep'] - (v[1] - C['y0']) * F, 2), round(v[2] * F, 2) if len(v) > 2 and v[2] else 0] for v in p] for p in ps], a={a: b for a, b in f['attributes'].items() if a in KEEP and b not in (None, '', ' ')}))
        time.sleep(.1)
    json.dump(out, open(O + n + '.json', 'w'), separators=(',', ':')); z = os.path.getsize(O + n + '.json'); tot += z; print(n, len(out), 'shapes', sum(len(p) for o in out for p in o['p']), 'points', round(z / 1e6, 2), 'MB', flush=True)
print('all', round(tot / 1e6, 1), 'MB')
