"""Where snow really lies in the middle of winter: Copernicus Sentinel-2 pictures of January and February, only our window. python wintersat.py PLACE -> PLACE/raw/snow/winter.npz (part of the days with snow, days seen)"""
import sys, json, os, urllib.request, numpy as np, rasterio, cv2
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds
from rasterio.transform import from_origin
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', AWS_NO_SIGN_REQUEST='YES', GDAL_HTTP_MULTIRANGE='YES')
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; W, D = C['wide'], C['deep']; O = f'{P}/raw/snow/'; os.makedirs(O, exist_ok=True)
x0, y0, x1, y1 = C['x0'], C['y0'], C['x0'] + W / F, C['y0'] + D / F; crs = f"EPSG:{C['crs']}"; ll = transform_bounds(crs, 'EPSG:4326', x0, y0, x1, y1); S = 8; T = from_origin(x0, y1, S / F, S / F); sh = (D // S, W // S); L = []
for y in range(2019, 2027):
    q = dict(collections=['sentinel-2-l2a'], bbox=list(ll), datetime=f'{y}-01-05T00:00:00Z/{y}-02-25T23:59:59Z', limit=60, query={'eo:cloud_cover': {'lt': 25}})
    r = json.load(urllib.request.urlopen(urllib.request.Request('https://earth-search.aws.element84.com/v1/search', json.dumps(q).encode(), {'Content-Type': 'application/json'}), timeout=60)); seen = set()
    for f in sorted(r['features'], key=lambda f: f['properties']['eo:cloud_cover']):
        d = f['properties']['datetime'][:10]
        if d in seen or len(seen) >= 4: continue
        try:
            B = {}
            for k in ('green', 'swir16', 'red', 'scl'):
                with rasterio.open(f['assets'][k]['href']) as s:
                    b = transform_bounds(crs, s.crs, x0, y0, x1, y1); w = from_bounds(b[0] - 60, b[1] - 60, b[2] + 60, b[3] + 60, s.transform); a = s.read(1, window=w, boundless=True, fill_value=0).astype('f4'); o = np.zeros(sh, 'f4')
                    reproject(a, o, src_transform=s.window_transform(w), src_crs=s.crs, dst_transform=T, dst_crs=crs, resampling=Resampling.nearest if k == 'scl' else Resampling.average if s.res[0] < S else Resampling.bilinear); B[k] = o
        except Exception as e: print(d, 'no', str(e)[:80]); continue
        off = f['properties'].get('earthsearch:boa_offset_applied'); g, sw, rd = B['green'], B['swir16'], B['red']; ok = (g > 0) & ~np.isin(B['scl'], (0, 1, 3, 8, 9, 10))
        if ok.mean() < .5: continue
        n = (g - sw) / np.maximum(g + sw, 1); seen.add(d); L.append((d, n, rd, ok)); print(d, 'seen %.2f' % ok.mean(), 'snow %.2f' % (n[ok] > .4).mean(), 'offset', off, flush=True)
N = np.stack([a[1] for a in L]); K = np.stack([a[3] for a in L]); R = np.stack([a[2] for a in L])
np.savez_compressed(O + 'winter.npz', ndsi=N.astype('f2'), seen=K, red=R.astype('u2'), day=[a[0] for a in L]); print(N.shape, os.path.getsize(O + 'winter.npz') // 1000, 'KB')
