"""Generate bounded analysis grids from completed ODX rasters. No scene graph inputs."""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage as nd

from cartography import surface_grid

DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))


def d8(z, dx, dy):
    """Strictly descending D8. Flats and pits terminate, gaps never receive flow."""
    valid = np.isfinite(z)
    grade = np.zeros(z.shape, np.float32)
    direction = np.zeros(z.shape, np.uint8)
    h, w = z.shape
    pad = np.pad(z, 1, constant_values=np.nan)
    dest = np.full(z.shape, -1, np.int32)
    index = np.arange(z.size, dtype=np.int32).reshape(z.shape)
    for code, (r, c) in enumerate(DIRECTIONS, 1):
        other = pad[1 + r : 1 + r + h, 1 + c : 1 + c + w]
        drop = (z - other) / math.hypot(dx * c, dy * r)
        take = drop > grade
        grade[take] = drop[take]
        direction[take] = code
        dest[take] = index[take] + r * w + c
    # Topological batches ensure all tributaries arrive before forwarding.
    flat = dest.ravel()
    indegree = np.bincount(flat[flat >= 0], minlength=z.size)
    accum = valid.ravel().astype("int32")
    frontier = np.where((indegree == 0) & (flat >= 0))[0]
    while len(frontier):
        to = flat[frontier]
        np.add.at(accum, to, accum[frontier])
        np.subtract.at(indegree, to, 1)
        frontier = np.unique(to[(indegree[to] == 0) & (flat[to] >= 0)])
    return direction, accum.reshape(z.shape) * np.float32(dx * dy)


def smooth(z, sigma):
    valid = np.isfinite(z)
    weight = nd.gaussian_filter(valid.astype("f4"), sigma)
    num = nd.gaussian_filter(np.where(valid, z, 0), sigma)
    return np.divide(
        num, weight, out=np.full_like(z, np.nan), where=valid & (weight > 0)
    )


def gradients(z, dx, dy):
    y, x = np.gradient(z, dy, dx)
    return np.hypot(x, y) * 100


def read_grid(path):
    with rasterio.open(path) as ds:
        if (
            not ds.crs
            or not ds.crs.is_projected
            or ds.crs.linear_units not in ("metre", "meter")
        ):
            raise ValueError("A projected metric elevation raster is required.")
        if (
            ds.transform.b
            or ds.transform.d
            or ds.transform.a <= 0
            or ds.transform.e >= 0
        ):
            raise ValueError("Expected north-up elevations.")
        z, m = surface_grid(ds)
        return z.astype("f4"), m, ds.crs, ds.res


def aligned(path, shape, m, crs):
    out = np.full(shape, np.nan, "f4")
    with rasterio.open(path) as ds:
        reproject(
            rasterio.band(ds, 1),
            out,
            dst_transform=m,
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
    return out


def inspect_views(root, frame, shape, m, crs, origin, level):
    counts = np.zeros(shape, np.uint16)
    support = None
    summary = {"views": 0, "gps": 0, "gsd": None, "footprints": 0}
    if not frame.is_file():
        return counts, support, summary
    doc = json.loads(frame.read_text())
    if crs.to_string() != doc["crs"] or not np.allclose(
        origin, doc["origin"], rtol=0, atol=1e-5
    ):
        raise ValueError("Camera frame does not match terrain.")
    gsd = []
    for v in doc["views"]:
        summary["views"] += 1
        x, y, f = v["w"] / 2, v["h"] / 2, v["f"]
        c = np.asarray(v["position"]) + origin
        rays = (
            np.array([[-x, -y, f], [x, -y, f], [x, y, f], [-x, y, f]])
            @ np.asarray(v["rotation"]).T
        )
        if c[2] <= level or np.any(rays[:, 2] >= -0.01 * f):
            continue
        corners = c + (level - c[2]) * rays / rays[:, 2:3]
        u, vv = (~m) * (corners[:, 0], corners[:, 1])
        poly = np.column_stack((u - 0.5, vv - 0.5)).round().astype("i4")
        mask = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(mask, poly, 1)
        counts += mask
        summary["footprints"] += 1
        gsd.append((c[2] - level) / f)
    if gsd:
        summary["gsd"] = float(np.median(gsd))
    solve = root / "opensfm/reconstruction.json"
    if solve.is_file() and solve.stat().st_size < 200_000_000:
        shots = json.loads(solve.read_text())[0]["shots"]
        summary["gps"] = sum(
            len(s.get("gps_position", [])) == 3 for s in shots.values()
        )
    cloud = frame.parent / "dense.bin"
    if cloud.is_file() and cloud.stat().st_size % 16 == 0 and cloud.stat().st_size:
        pts = np.memmap(cloud, dtype="3f,4u1", mode="r")
        xyz = pts["f0"] + np.array(doc["offset"]) + origin
        u, v = (~m) * (xyz[:, 0], xyz[:, 1])
        u, v = np.floor(u).astype(int), np.floor(v).astype(int)
        use = (
            (u >= 0)
            & (u < shape[1])
            & (v >= 0)
            & (v < shape[0])
            & (pts["f1"][:, 3] >= 2)
        )
        support = (v[use], u[use], xyz[use, 2])
    return counts, support, summary


def prepare(root, frame, meta, mode):
    dem = root / "odm_dem"
    ground = mode != "dsm"
    name = "dtm" if ground else "dsm"
    z, m, crs, res = read_grid(dem / (name + ".tif"))
    dx, dy = m.a, -m.e
    if not meta["metric"] or crs.to_string() != meta["crs"]:
        raise ValueError("Elevation reference mismatch.")
    valid = np.isfinite(z)
    if not valid.any():
        raise ValueError("Empty elevation grid.")
    filled = z.copy()
    if not valid.all():
        nearest = nd.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        filled = z[tuple(nearest)]
    median = nd.median_filter(filled, 5, mode="nearest")
    residual = np.abs(z - median)
    q = np.nanpercentile(z, [0, 2, 50, 98, 100])
    counts, support, summary = inspect_views(
        root, frame, z.shape, m, crs, meta["origin"], q[2]
    )
    # Flags describe evidence, not probabilities. Do not label a building as a tree.
    flags = np.zeros(z.shape, np.uint8)
    flags[~nd.binary_erosion(valid, iterations=max(1, min(12, round(0.5 / dx))))] |= 1
    flags[residual > max(0.15, 0.5 * dx)] |= 2
    if support is not None:
        rows, cols, heights = support
        hits = np.zeros(z.shape, bool)
        agree = np.abs(heights - z[rows, cols]) <= 0.25
        hits[rows[agree], cols[agree]] = True
        if hits.any():
            flags[nd.distance_transform_edt(~hits, sampling=(dy, dx)) > 0.4] |= 4
        else:
            flags[valid] |= 4
    other = dem / ("dsm.tif" if ground else "dtm.tif")
    if other.is_file():
        ref = aligned(other, z.shape, m, crs)
        flags[np.abs(ref - z) > 0.75] |= 8
    if summary["footprints"]:
        flags[counts < 3] |= 16
    flags[~valid] = 0
    if mode == "smooth":
        z = smooth(
            np.where(valid, median, np.float32(np.nan)), max(0.7, min(8, 0.22 / dx))
        )
    slope = gradients(z, dx, dy)
    direction = np.full(z.shape, 255, "u1")
    accum = np.full_like(z, np.nan)
    hydro = None
    if ground:
        # Exclude suspected discontinuities and poorly supported ground.
        hydro = np.where(valid & ((flags & 31) == 0), z, np.float32(np.nan))
        direction, accum = d8(hydro, dx, dy)
        alt, _ = d8(smooth(hydro, 1.5), dx, dy)
        flags[(direction != alt) & np.isfinite(hydro)] |= 32
        accum[~np.isfinite(hydro)] = np.nan
        direction[~np.isfinite(hydro)] = 255
    with rasterio.open(root / "odm_orthophoto/odm_orthophoto.tif") as photo:
        if photo.crs != crs:
            raise ValueError("Photo and elevation CRS mismatch.")
        bounds = list(photo.bounds)
    summary.update(
        {
            "mode": mode,
            "crs": crs.to_string(),
            "width": z.shape[1],
            "height": z.shape[0],
            "left": m.c,
            "top": m.f,
            "dx": dx,
            "dy": dy,
            "native": res,
            "photo": bounds,
            "raw": q.tolist(),
            "range": np.nanpercentile(z, [0, 2, 50, 98, 100]).tolist(),
            "support": support is not None,
            "valid": int(valid.sum()),
            "reference": other.is_file(),
            "flagCounts": [int(((flags & v) > 0).sum()) for v in (1, 2, 4, 8, 16, 32)],
            "flowCells": int(np.isfinite(hydro).sum()) if ground else 0,
            "maxPhotos": int(counts.max()),
            "filter": "5x5 median and masked Gaussian" if mode == "smooth" else "none",
        }
    )
    return summary, (z, slope, accum, counts, flags, direction)


def store(path, summary, bands):
    header = json.dumps(summary, allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    with path.open("xb") as stream:
        stream.write(len(header).to_bytes(4, "little"))
        stream.write(header)
        for band, dtype in zip(
            bands, ["<f4", "<f4", "<f4", "<u2", "u1", "u1"], strict=True
        ):
            np.asarray(band, dtype=dtype).tofile(stream)


if __name__ == "__main__":
    root, frame, meta, mode, out = sys.argv[1:]
    info, bands = prepare(
        Path(root), Path(frame), json.loads(Path(meta).read_text()), mode
    )
    store(Path(out), info, bands)
    print(json.dumps(info))
