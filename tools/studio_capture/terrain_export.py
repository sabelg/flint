"""Convert the ground raster to a local Y-up GLB with the registered orthophoto."""

import io
import json
import struct
import sys

import numpy as np
from osgeo import gdal
from PIL import Image

gdal.UseExceptions()
surface = "--surface" in sys.argv
dem = gdal.Open("/flight/odm_dem/" + ("dsm.tif" if surface else "dtm.tif"))
rgb = gdal.Open("/flight/odm_orthophoto/odm_orthophoto.tif")


def dims(ds, limit):
    factor = min(1.0, limit / max(ds.RasterXSize, ds.RasterYSize))
    return [max(2, round(s * factor)) for s in (ds.RasterXSize, ds.RasterYSize)]


profile = sys.argv[1] if len(sys.argv) > 1 else "Legacy"
w, h = dims(dem, {"Balanced": 513, "Ultra": 769}.get(profile, 321))
if surface:
    # Retain native samples for small rasters. Do not average away canopy peaks.
    w, h = dims(dem, 1536)
tw, th = dims(rgb, 8192 if profile == "Ultra" else 4096)
elev = dem.GetRasterBand(1)
heights = elev.ReadAsArray(
    buf_xsize=w,
    buf_ysize=h,
    resample_alg=gdal.GRIORA_NearestNeighbour if surface else gdal.GRIORA_Average,
)
valid = np.isfinite(heights) & (heights != elev.GetNoDataValue())
r, c = np.mgrid[:h, :w]
x, dx, _, y, _, dy = dem.GetGeoTransform()
a, da, _, b, _, db = rgb.GetGeoTransform()
east = x + (c + 0.5) * dx * dem.RasterXSize / w
north = y + (r + 0.5) * dy * dem.RasterYSize / h
u = (east - a) / (da * rgb.RasterXSize)
v = (north - b) / (db * rgb.RasterYSize)
relative = x == 0 and y == 0 and a == 0 and b == 0
if relative:
    # ODX gives unregistered rasters a synthetic origin. Coverage is approximate.
    u = (c + 0.5) / w
    v = (r + 0.5) / h
    print("No geographic reference. Check scale and texture registration.")
valid &= (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
alpha = rgb.GetRasterBand(1).GetMaskBand().ReadAsArray(buf_xsize=w, buf_ysize=h)
valid &= (
    alpha[
        np.clip((v * h).astype(int), 0, h - 1), np.clip((u * w).astype(int), 0, w - 1)
    ]
    > 0
)
if valid.sum() < 3:
    raise ValueError("Insufficient ground coverage")
origin = [float(np.median(var[valid])) for var in (east, north, heights)]
if surface:
    with open("/flight/map.json") as metadata:
        reference = json.load(metadata)
    if not reference["metric"] or relative:
        raise ValueError("A shared projected frame is required for the DSM")
    origin = reference["origin"]
verts = (
    np.stack((east - origin[0], heights - origin[2], origin[1] - north), axis=-1)
    .astype("<f4")
    .reshape(-1, 3)
)
uv = np.stack((u, v), axis=-1).astype("<f4").reshape(-1, 2)
idx = (r * w + c)[:-1, :-1].ravel()
faces = np.vstack(
    (np.stack([idx, idx + w, idx + 1], 1), np.stack([idx + 1, idx + w, idx + w + 1], 1))
)
faces = faces[valid.ravel()[faces].all(axis=1)]
if surface:
    # Do not stretch the overhead photograph over cliff-like discontinuities.
    edges = np.ptp(verts[faces, 1], axis=1)
    faces = faces[edges <= max(0.75, 6 * abs(dx) * dem.RasterXSize / w)]
if not len(faces):
    raise ValueError("No continuous ground samples")
used, indices = np.unique(faces.ravel(), return_inverse=True)
faces = indices.reshape(-1, 3).astype("<u4")
verts = verts[used]
uv = uv[used]
normals = np.zeros_like(verts)
p, q, t = verts[faces].transpose(1, 0, 2)
n = np.cross(q - p, t - p)
for j in range(3):
    np.add.at(normals, faces[:, j], n)
normals /= np.maximum(1e-16, np.linalg.norm(normals, axis=1, keepdims=True))
img = rgb.ReadAsArray(
    buf_xsize=tw,
    buf_ysize=th,
    band_list=[1, 2, 3],
    buf_type=gdal.GDT_Byte,
    resample_alg=gdal.GRIORA_Bilinear,
)
jpg = io.BytesIO()
Image.fromarray(img.transpose(1, 2, 0)).save(jpg, format="JPEG", quality=93)
views = []
access = []
blob = bytearray()
for data in (verts, normals, uv, faces.ravel()):
    i = len(views)
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes})
    blob.extend(data.tobytes())
    access.append(
        {
            "bufferView": i,
            "componentType": 5125 if i == 3 else 5126,
            "count": len(data),
            "type": ["VEC3", "VEC3", "VEC2", "SCALAR"][i],
        }
    )
access[0].update(min=verts.min(0).tolist(), max=verts.max(0).tolist())
views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(jpg.getvalue())})
blob.extend(jpg.getvalue())
blob.extend(bytes(-len(blob) % 4))
doc = {
    "asset": {
        "version": "2.0",
        "generator": "DroneTerrain",
        "extras": {
            "originEastNorthHeight": origin,
            "relative": relative,
            "crs": dem.GetProjection() if not relative else None,
        },
    },
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [{"mesh": 0, "name": "Surface" if surface else "Ground"}],
    "meshes": [
        {
            "primitives": [
                {
                    "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                    "indices": 3,
                    "material": 0,
                }
            ]
        }
    ],
    "materials": [
        {
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0,
                "roughnessFactor": 1,
            },
        }
    ],
    "textures": [{"source": 0}],
    "images": [{"bufferView": 4, "mimeType": "image/jpeg"}],
    "buffers": [{"byteLength": len(blob)}],
    "bufferViews": views,
    "accessors": access,
}
s = json.dumps(doc).encode()
s += b" " * (-len(s) % 4)
with open("/layers/dsm.glb" if surface else "/flight/terrain.glb", "wb") as out:
    out.write(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(s) + len(blob), len(s), b"JSON")
    )
    out.write(s)
    out.write(struct.pack("<I4s", len(blob), b"BIN\0"))
    out.write(blob)
print("Terrain ready", len(verts), "vertices", len(faces), "triangles", access[0])
