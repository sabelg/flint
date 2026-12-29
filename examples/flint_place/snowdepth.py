"""How deep the snow lay, measured from the air (City of Aspen, 3 m): read once, only our window. python snowdepth.py PLACE -> PLACE/raw/snow/NAME.tif"""
import sys, json, os, urllib.request, urllib.parse
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; O = f'{P}/raw/snow/'; os.makedirs(O, exist_ok=True); W, D = C['wide'], C['deep']; b = (C['x0'], C['y0'], C['x0'] + W / F, C['y0'] + D / F)
for n in ('Apr2023', 'Apr2024', 'Apr2025'):
    if os.path.exists(f'{O}{n}.tif'): continue
    u = f'https://gispub.cityofaspen.com/server/rest/services/Images/Snowdepth_3m_{n}/ImageServer/exportImage?' + urllib.parse.urlencode(dict(bbox=','.join('%.3f' % v for v in b), bboxSR=C['crs'], imageSR=C['crs'], size=f'{W // 2},{D // 2}', format='tiff', pixelType='F32', interpolation='RSP_BilinearInterpolation', noData='-9999', f='image'))
    r = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'flint-place/1'}), timeout=90).read(); open(f'{O}{n}.tif', 'wb').write(r); print(n, round(len(r) / 1e6, 1), 'MB')
