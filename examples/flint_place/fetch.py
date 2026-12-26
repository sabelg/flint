"""Step 1 of the place pipeline: python fetch.py PLACE -> PLACE/raw. Skips what is already there."""
import sys, os, json, urllib.request, urllib.parse, time
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; W, D = C['wide'], C['deep']; R = f'{P}/raw/'; X0, Y0 = C['x0'], C.get('base_y0', C['y0']); S0 = round((Y0 - C['y0']) * F); TL = Transformer.from_crs(C['crs'], 4326, always_xy=True)


def get(url, out, data=None, t=120):
    if os.path.exists(R + out): return out, 'kept'
    err = None
    for a in range(4):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, data=data, headers={'User-Agent': 'flint-place-pipeline'}), timeout=t).read()
            if b[:1] == b'{' and b'"error"' in b[:200] and not out.endswith('.json'): raise RuntimeError(b[:120])
            open(R + out + '.part', 'wb').write(b); os.replace(R + out + '.part', R + out); return out, len(b)
        except Exception as e: err = e; time.sleep(2 + 3 * a)
    return out, repr(err)[:160]


def image(service, x, y, w, d, res, fmt, out, crs=None, **k):
    """A square of an image service: metres from the south-west corner."""
    b = (X0 + x / F, Y0 + y / F, X0 + (x + w) / F, Y0 + (y + d) / F); return service + '/ImageServer/exportImage?' + urllib.parse.urlencode(dict(bbox=','.join('%.3f' % v for v in b), bboxSR=C['crs'], imageSR=C['crs'], size=f'{int(w / res)},{int(d / res)}', format=fmt, f='image', **k)), out


J = []; E = dict(pixelType='F32', interpolation='RSP_BilinearInterpolation')
for j in range(-((S0 + 1023) // 1024), -(-(D - S0) // 1024)):
    for i in range(-(-W // 1024)):
        J.append(image(C['ground'][0], i * 1024, j * 1024, 1024, 1024, 1., 'tiff', f'dtm_{i}_{j}.tif', **E)); J.append(image(C['top'][0], i * 1024, j * 1024, 1024, 1024, .5, 'tiff', f'dsm_{i}_{j}.tif', **E)); J.append(image(C['ground'][0], i * 1024, j * 1024, 1024, 1024, .5, 'tiff', f'dtmh_{i}_{j}.tif', **E))
        J.append(image('https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation', i * 1024, j * 1024, 1024, 1024, 2., 'tiff', f'ned_{i}_{j}.tif', **E)); J.append(image(C['photo'], i * 1024, j * 1024, 1024, 1024, .5, 'jpg', f'photo_{i}_{j}.jpg'))
J.append(image('https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation', W / 2 - 16384, D / 2 - 16384 - S0, 32768, 32768, 32., 'tiff', 'far.tif', **E)); J.append(image('https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus', W / 2 - 16384, D / 2 - 16384 - S0, 32768, 32768, 16., 'jpg', 'farphoto.jpg'))
lo, la = zip(*[TL.transform(X0 + x / F, Y0 + y / F) for x in (-200, W + 200) for y in (-200 - S0, D - S0 + 200)]); box = f'{min(la):.5f},{min(lo):.5f},{max(la):.5f},{max(lo):.5f}'; print('box', box)
Q = f'[out:json][timeout:120];(nwr["highway"]({box});nwr["building"]({box});nwr["building:part"]({box});nwr["landuse"]({box});nwr["leisure"]({box});nwr["golf"]({box});nwr["natural"]({box});nwr["waterway"]({box});nwr["water"]({box});nwr["amenity"]({box});nwr["shop"]({box});nwr["tourism"]({box});nwr["barrier"]({box});nwr["aerialway"]({box});nwr["man_made"]({box});nwr["bridge"]({box});nwr["surface"]({box}););out body geom;'
J.append(('https://overpass-api.de/api/interpreter', 'osm.json'))
with ThreadPoolExecutor(6) as ex:
    for o, r in ex.map(lambda a: get(*a, data=urllib.parse.urlencode({'data': Q}).encode() if a[1] == 'osm.json' else None), J):
        if r != 'kept': print(o, r, flush=True)
print('total MB', sum(os.path.getsize(R + f) for f in os.listdir(R)) / 1e6)
