"""The City's air photos of earlier years at 1 metre, to see when a building first stood there (years.py). python oldphotos.py PLACE -> PLACE/raw/old/YEAR.jpg"""
import sys, json, os, urllib.request, urllib.parse, io, time
from concurrent.futures import ThreadPoolExecutor as T
from PIL import Image
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; O = f'{P}/raw/old/'; os.makedirs(O, exist_ok=True); B = 'https://gispub.cityofaspen.com/server/rest/services/Images/'
L = {1968: 'AspenArea_1968_WM', 1974: 'AspenArea_1974_3000_WM', 1980: 'AspenArea_1980_12000_WM', 1991: 'AspenArea_1991_WM', 1997: 'AspenArea_1997_WM', 2004: 'AspenArea_2004_WM', 2008: 'AspenArea_2008_WM', 2012: 'AspenArea_2012_WM', 2016: 'AspenArea_2016_WM', 2020: 'AspenArea_2020_WM', 2024: 'AspenArea_2024_WM'}
S = 1536; J = [(x, z) for z in range(0, C['deep'], S) for x in range(0, C['wide'], S)]
def one(a):
    y, x, z = a; w, d = min(S, C['wide'] - x), min(S, C['deep'] - z); y1 = C['y0'] + (C['deep'] - z) / F; b = (C['x0'] + x / F, y1 - d / F, C['x0'] + (x + w) / F, y1)
    u = B + L[y] + '/ImageServer/exportImage?' + urllib.parse.urlencode(dict(bbox=','.join('%.3f' % v for v in b), bboxSR=C['crs'], imageSR=C['crs'], size=f'{w},{d}', format='jpg', compressionQuality=82, f='image'))
    for t in range(3):
        try: return x, z, Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'flint-place/1'}), timeout=60).read())).convert('RGB')
        except Exception as e: err = e; time.sleep(2)
    print(y, x, z, str(err)[:60]); return x, z, None
for y in L:
    if os.path.exists(f'{O}{y}.jpg'): continue
    im = Image.new('RGB', (C['wide'], C['deep']))
    with T(4) as t:
        for x, z, q in t.map(one, [(y, *j) for j in J]):
            if q: im.paste(q, (x, z))
    im.save(f'{O}{y}.jpg', quality=84); print(y, round(os.path.getsize(f'{O}{y}.jpg') / 1e6, 1), 'MB', flush=True)
