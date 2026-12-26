"""The mountains around the map in autumn colours, from the free Sentinel-2 pictures. python far_photo.py PLACE date/tile ... -> raw/far_s2_N.png"""
import os, sys, rasterio, cv2, numpy as np
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds
os.environ['AWS_NO_SIGN_REQUEST'] = 'YES'; os.environ['GDAL_HTTP_MULTIPLEX'] = 'YES'; os.environ['GDAL_HTTP_MERGE_CONSECUTIVE_RANGES'] = 'YES'
P = sys.argv[1]; f = rasterio.open(f'{P}/raw/far.tif'); N = 2048; b = transform_bounds(f.crs, 'EPSG:32613', *f.bounds)
for i, q in enumerate(sys.argv[2:]):
    with rasterio.open(f'/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/13/S/CD/{q}/TCI.tif') as s:
        w = from_bounds(b[0] - 300, b[1] - 300, b[2] + 300, b[3] + 300, s.transform).round_offsets().round_lengths(); a = s.read(window=w, boundless=True); T = s.window_transform(w)
    o = np.zeros((3, N, N), 'u1'); reproject(a, o, src_transform=T, src_crs='EPSG:32613', dst_transform=rasterio.transform.from_bounds(*f.bounds, N, N), dst_crs=f.crs, resampling=Resampling.cubic); cv2.imwrite(f'{P}/raw/far_s2_{i}.png', o.transpose(1, 2, 0)[..., ::-1]); print(q, o.mean((1, 2)), flush=True)
