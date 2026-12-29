"""Silhouette backend of object-centric reconstruction: a visual hull carved from the object's
masks, with a per-view image shift that absorbs small pose errors.

Suited to thin or textureless objects (poles, plain tanks) where stereo finds nothing. The hull is
the largest shape consistent with the silhouettes, so it is exact only where the object was seen
from enough directions; the report states the unseen sector. Colours come from the photographs.

Usage: object_hull.py <object dir> [--voxel 0.02] [--agree 0.85] [--views PHOTO,...]
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--voxel", type=float, default=0.02)
ap.add_argument("--agree", type=float, default=0.85, help="fraction of views that must see a voxel inside the mask")
ap.add_argument("--views")
ap.add_argument("--min-score", type=float, default=0.0)
ap.add_argument("--max-shift", type=int, default=40)
ap.add_argument("--auto-views", action="store_true", help="drop views whose silhouette area disagrees with the others")
a = ap.parse_args()
folder = Path(a.folder)
meta = json.loads((folder / "views.json").read_text())
obj = meta["object"]
keep = set(a.views.split(",")) if a.views else None
views = [v for v in meta["views"] if (keep is None or v["photo"][-4:] in keep) and v["mask_score"] >= a.min_score and v["mask_pixels"] > 30]
if a.auto_views and len(views) > 3:
    # silhouette area in square metres should agree between views; an occluder or a leaked mask stands out
    area = np.array([v["mask_pixels"] / v["pixels_per_m"] ** 2 for v in views])
    med = float(np.median(area))
    dropped = [v["photo"] for v, x in zip(views, area) if not 0.45 * med <= x <= 1.7 * med]
    views = [v for v, x in zip(views, area) if 0.45 * med <= x <= 1.7 * med]
else:
    dropped = []
masks = [cv2.imread(str(folder / "masks" / (v["image"] + ".png")), 0) > 0 for v in views]
photos = [cv2.imread(str(folder / "images" / v["image"])) for v in views]
e, n, z = obj["position"]
dx, dy, dz = obj["size"]
gx = np.arange(e - dx / 2, e + dx / 2, a.voxel)
gy = np.arange(n - dy / 2, n + dy / 2, a.voxel)
gz = np.arange(z - 0.05, z + dz, a.voxel)
X = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
shape = (len(gx), len(gy), len(gz))


def project(v, pts):
    c = (np.array(v["R"]) @ (pts - np.array(v["C"])).T).T
    return v["K"][0] * c[:, 0] / c[:, 2] + v["K"][2], v["K"][1] * c[:, 1] / c[:, 2] + v["K"][3], c[:, 2]


uv = [project(v, X) for v in views]
shift = np.zeros((len(views), 2))


def carve():
    votes = np.zeros(len(X), np.float32)
    seen = np.zeros(len(X), np.float32)
    for i, (m, (u, w, _)) in enumerate(zip(masks, uv)):
        ui, vi = np.round(u + shift[i, 0]).astype(int), np.round(w + shift[i, 1]).astype(int)
        ok = (ui >= 0) & (ui < m.shape[1]) & (vi >= 0) & (vi < m.shape[0])
        seen += ok
        votes[ok] += m[vi[ok], ui[ok]]
    return (seen >= max(2, 0.5 * len(views))) & (votes >= a.agree * seen)


occ = carve()
history = []
for it in range(3):
    pts = X[occ]
    if not len(pts):
        break
    for i, v in enumerate(views):
        u, w, _ = project(v, pts)
        sil = np.zeros(masks[i].shape, np.uint8)
        ui, vi = np.round(u).astype(int), np.round(w).astype(int)
        ok = (ui >= 0) & (ui < sil.shape[1]) & (vi >= 0) & (vi < sil.shape[0])
        sil[vi[ok], ui[ok]] = 1
        sil = cv2.dilate(sil, np.ones((3, 3), np.uint8))
        # the shift that best lays the hull silhouette over this view's mask
        f = max(1, max(sil.shape) // 400)
        sa = cv2.resize(sil, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA).astype(np.float32)
        sb = cv2.resize(masks[i].astype(np.uint8), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA).astype(np.float32)
        r = max(1, a.max_shift // f)
        corr = cv2.matchTemplate(cv2.copyMakeBorder(sb, r, r, r, r, cv2.BORDER_CONSTANT), sa, cv2.TM_CCORR)
        _, _, _, loc = cv2.minMaxLoc(corr)
        shift[i] = [(loc[0] - r) * f, (loc[1] - r) * f]
    occ = carve()
    history.append(int(occ.sum()))
vol = occ.reshape(shape)
vol = ndimage.binary_opening(vol, iterations=1) if vol.sum() > 5000 else vol
lab, count = ndimage.label(vol)
if count > 1:
    sizes = ndimage.sum(vol, lab, range(1, count + 1))
    vol = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= 0.05 * sizes.max()])
surface = vol & ~ndimage.binary_erosion(vol)
grad = np.stack(np.gradient(ndimage.gaussian_filter(vol.astype(np.float32), 1.2)), -1)
idx = np.argwhere(surface)
pts = np.stack([gx[idx[:, 0]], gy[idx[:, 1]], gz[idx[:, 2]]], 1)
normals = -grad[idx[:, 0], idx[:, 1], idx[:, 2]]
normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
colour = np.zeros((len(pts), 3))
weight = np.zeros(len(pts))
all_pts = X[vol.reshape(-1)]
report = []
for i, v in enumerate(views):
    u, w, d = project(v, all_pts)
    zbuf = np.full(masks[i].shape, np.inf, np.float32)
    ui, vi = np.round(u + shift[i, 0]).astype(int), np.round(w + shift[i, 1]).astype(int)
    ok = (ui >= 0) & (ui < zbuf.shape[1]) & (vi >= 0) & (vi < zbuf.shape[0])
    np.minimum.at(zbuf, (vi[ok], ui[ok]), d[ok])
    sil = np.isfinite(zbuf)
    iou = (sil & masks[i]).sum() / max(1, (sil | masks[i]).sum())
    report.append({"photo": v["photo"], "silhouette_iou": round(float(iou), 3), "shift_px": [float(s) for s in shift[i]], "shift_m": round(float(np.hypot(*shift[i]) / v["pixels_per_m"]), 3)})
    u, w, d = project(v, pts)
    ui, vi = np.round(u + shift[i, 0]).astype(int), np.round(w + shift[i, 1]).astype(int)
    ok = (ui >= 0) & (ui < zbuf.shape[1]) & (vi >= 0) & (vi < zbuf.shape[0])
    vis = np.zeros(len(pts), bool)
    vis[ok] = d[ok] <= zbuf[vi[ok], ui[ok]] + 2.5 * a.voxel
    to_cam = np.array(v["C"]) - pts
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
    facing = np.clip((normals * to_cam).sum(1), 0, 1)
    wgt = vis * facing ** 2 * v["pixels_per_m"]
    sel = wgt > 0
    colour[sel] += photos[i][vi[sel], ui[sel]][:, ::-1] * wgt[sel, None]
    weight[sel] += wgt[sel]
seen = weight > 0
colour[seen] /= weight[seen, None]
colour[~seen] = [255, 0, 255]  # never observed from any photograph: drawn magenta so it cannot pass as captured
out = folder / "hull"
out.mkdir(exist_ok=True)
with open(out / "hull.ply", "wb") as fh:
    fh.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    rec = np.zeros(len(pts), dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    rec["p"], rec["n"], rec["c"] = pts, normals, np.clip(colour, 0, 255)
    rec.tofile(fh)
az = sorted(v["azimuth_deg"] for v in views)
gaps = [(az[(i + 1) % len(az)] - x) % 360 for i, x in enumerate(az)] if len(az) > 1 else [360]
filled = np.argwhere(vol)
extent = (filled.max(0) - filled.min(0) + 1) * a.voxel if len(filled) else np.zeros(3)
(out / "hull.json").write_text(json.dumps({"voxel_m": a.voxel, "views": len(views), "agreement": a.agree, "surface_points": int(len(pts)), "unobserved_surface_fraction": round(float((~seen).mean()), 3) if len(pts) else None,
                                           "extent_m": [round(float(x), 2) for x in extent], "volume_m3": round(float(vol.sum() * a.voxel ** 3), 4), "largest_unseen_sector_deg": round(max(gaps), 1), "views_dropped_as_outliers": dropped,
                                           "median_silhouette_iou": round(float(np.median([r["silhouette_iou"] for r in report])), 3), "per_view": report, "carve_history": history}, indent=1))
print(obj["code"], "hull:", len(pts), "surface points, extent", [round(float(x), 2) for x in extent], "median IoU", round(float(np.median([r["silhouette_iou"] for r in report])), 3), "unseen sector", round(max(gaps), 1))
