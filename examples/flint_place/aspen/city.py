"""Step 1b (Aspen): the City's own park trees, street furniture and 3D buildings. python fetch_city.py PLACE -> PLACE/raw/city/"""
import json, sys, os, gzip, urllib.request, urllib.parse, concurrent.futures as cf
P = sys.argv[1]; O = f'{P}/raw/city/'; os.makedirs(O + 'b', exist_ok=True)
def raw(u, n=4):
    for k in range(n):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'flint-place/1', 'Accept-Encoding': 'gzip'}), timeout=40); b = r.read(); return gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b
        except Exception as e:
            if k == n - 1: print('FAILED', u[-90:], str(e)[:80], flush=True); return None
js = lambda u, **k: json.loads(raw(u + '?' + urllib.parse.urlencode(dict(f='json', **k))))
PK = 'https://maps.cityofaspen.com/server/rest/services/Parks/Parks/FeatureServer/'
for l, n, fl in ((0, 'assets', 'Asset_Type,Subtype_,MERGE_SRC,Ownership_Type,Style,BikeCapacity,Sign1Text,Name'), (1, 'lines', 'Asset_Type,Subtype_,MERGE_SRC,Ownership_Type'), (2, 'trees', 'SPECIES_CO,SPECIES_GE,DBH,DBH_EXACT,HEIGHT_RAN,STATUS,ARCHIVED')):
    if not os.path.exists(O + n + '.json'):
        m = js(PK + str(l)); F = []; k = 0
        while True:
            q = js(PK + f'{l}/query', where='1=1', outFields=fl, outSR=4326, resultOffset=k, resultRecordCount=1000, orderByFields='OBJECTID'); F += q['features']; k += len(q['features'])
            if len(q['features']) < 1000 and not q.get('exceededTransferLimit'): break
        dom = {f['name']: {str(c['code']): c['name'] for c in f['domain']['codedValues']} for f in m['fields'] if f.get('domain') and f['domain'].get('codedValues')}; json.dump(dict(domains=dom, features=F), open(O + n + '.json', 'w')); print(n, len(F), flush=True)
L = 'https://tiles.arcgis.com/tiles/5FkYBrhNzpVtlA6F/arcgis/rest/services/2020_Realistic_Buildings/SceneServer/layers/0'
D = js(L); json.dump(D, open(O + 'layer.json', 'w')); N = []; p = 0
while True:
    b = raw(f'{L}/nodepages/{p}', 2)
    if b is None: break
    q = json.loads(b).get('nodes', []); N += q; p += 1
    if len(q) < D['nodePages']['nodesPerPage']: break
json.dump(N, open(O + 'nodes.json', 'w')); leaf = [n for n in N if not n.get('children') and n.get('mesh')]; print('nodes', len(N), 'leaves', len(leaf), 'features', sum(n['mesh'].get('geometry', {}).get('featureCount', 0) for n in leaf), 'vertices', sum(n['mesh']['geometry'].get('vertexCount', 0) for n in leaf), 'materials', set(n['mesh'].get('material', {}).get('definition') for n in leaf), flush=True); print(json.dumps(D['geometryDefinitions'])[:900]); print(json.dumps(D['attributeStorageInfo'][16:19])[:700]); print(json.dumps(leaf[0])[:500])
K = {a['name']: a['key'] for a in D['attributeStorageInfo']}; want = [K[k] for k in ('HexColor', 'ROOFFORM', 'BLDGHEIGHT', 'EAVEHEIGHT', 'BASEELEV', 'Name', 'Address', 'BuildingID')]; J = []
for n in leaf:
    m = n['mesh']; g = m['geometry']['resource']; a = m.get('attribute', {}).get('resource', g); J.append((f'{L}/nodes/{g}/geometries/0', O + f'b/{n["index"]}.geo')); J += [(f'{L}/nodes/{a}/attributes/{k}/0', O + f'b/{n["index"]}.{k}') for k in want]
    if m['material']['definition'] == 2: J.append((f'{L}/nodes/{m["material"]["resource"]}/textures/0', O + f'b/{n["index"]}.jpg'))
J = [j for j in J if not os.path.exists(j[1])]; print('files to get', len(J), flush=True)
def one(j):
    b = raw(j[0]); 
    if b is not None: open(j[1], 'wb').write(b); return len(b)
    return 0
with cf.ThreadPoolExecutor(8) as ex: print('MB', sum(ex.map(one, J)) / 1e6)
