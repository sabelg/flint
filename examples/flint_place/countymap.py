"""Step 1e (Aspen): what the County's own map adds to the City's, read only and only inside our window: the year each building was built, its use and storeys, paved and unpaved driveways, what trails are made of, mile posts.
python countymap.py PLACE [again] -> PLACE/raw/city/c/*.json : [{'p': [[x, z], ...] per ring or path, 'a': fields}]. No owners, no names of people, no addresses."""
import json, sys, os, urllib.request, urllib.parse, time
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; O = f'{P}/raw/city/c/'; os.makedirs(O, exist_ok=True); R = 'https://maps.pitkincounty.com/arcgis/rest/services/Hosted/'
E = [C['x0'], C['y0'], C['x0'] + C['wide'] / F, C['y0'] + C['deep'] / F]
L = dict(years=('Structure', 'yr_built,buildingclass,numstories,source'), drives=('DrivewayPoly', 'surf_type'), trails=('Trail', 'surface,surface_detail,trail_type'), miles=('MileMarkers', 'road_name,mile_marker'), rec=('OST_Point', 'type,restroom,picnic'), lifts=('SkiLifts', 'name,type'), condos=('Condominium', 'name,recpt_date,unitcount'), subdiv=('Subdivisions', 'name,recpt_date'))
def get(u, **k):
    u = f'{R}{u}/FeatureServer/0/query?' + urllib.parse.urlencode(k)
    for t in range(4):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'flint-place/1'}), timeout=50).read())
        except Exception as e: err = e; print('again', str(e)[:60], flush=True); time.sleep(2 + t * 3)
    raise err
for n, (s, fl) in L.items():
    if os.path.exists(O + n + '.json') and len(sys.argv) < 3: continue
    out = []; k = 0
    while True:
        J = get(s, where='1=1', geometry=','.join(map(str, E)), geometryType='esriGeometryEnvelope', inSR=C['crs'], outSR=C['crs'], spatialRel='esriSpatialRelIntersects', outFields=fl, geometryPrecision=2, resultOffset=k, resultRecordCount=500, orderByFields='objectid', f='json'); fs = J.get('features', [])
        if J.get('error'): raise SystemExit(f'{n}: {J["error"]}')
        for f in fs:
            g = f.get('geometry') or {}; ps = g.get('rings') or g.get('paths') or ([[[g['x'], g['y']]]] if 'x' in g else [])
            out.append(dict(p=[[[round((v[0] - C['x0']) * F, 2), round(C['deep'] - (v[1] - C['y0']) * F, 2)] for v in p] for p in ps], a={a: b for a, b in f['attributes'].items() if b not in (None, '', ' ', 0)}))
        k += len(fs)
        if not fs or (len(fs) < 500 and not J.get('exceededTransferLimit')): break
    json.dump(out, open(O + n + '.json', 'w'), separators=(',', ':')); print(n, len(out), round(os.path.getsize(O + n + '.json') / 1e6, 2), 'MB', flush=True)
