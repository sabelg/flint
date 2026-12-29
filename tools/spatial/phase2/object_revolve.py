"""Rotational-symmetry backend: a body of revolution about a vertical axis, fitted to the
object's silhouettes (round tanks, drums, silos).

The axis position is solved so the silhouette is centred on it in every side view; the radius at
each height is the median half-width of the silhouettes. Surface points seen in a photograph take
its colour. Points on the side no photograph saw are written to a separate file as
"inferred by symmetry" and are never mixed with observed surface.

Usage: object_revolve.py <object dir> [--views PHOTO,...] [--step 0.015]
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--views")
ap.add_argument("--step", type=float, default=0.012)
a = ap.parse_args()
folder = Path(a.folder)
meta = json.loads((folder / "views.json").read_text())
obj = meta["object"]
keep = set(a.views.split(",")) if a.views else None
views = [v for v in meta["views"] if keep is None or v["photo"][-4:] in keep]
area = np.array([v["mask_pixels"] / v["pixels_per_m"] ** 2 for v in views])
side_area = np.median([x for v, x in zip(views, area) if v["elevation_deg"] < 35])
views = [v for v, x in zip(views, area) if v["elevation_deg"] >= 35 or 0.6 * side_area <= x <= 1.5 * side_area]
side = [v for v in views if v["elevation_deg"] < 35]
masks = {v["photo"]: cv2.imread(str(folder / "masks" / (v["image"] + ".png")), 0) > 0 for v in views}
photos = {v["photo"]: cv2.imread(str(folder / "images" / v["image"])) for v in views}


def project(v, p):
    c = np.array(v["R"]) @ (np.asarray(p, float) - np.array(v["C"]))
    return v["K"][0] * c[0] / c[2] + v["K"][2], v["K"][1] * c[1] / c[2] + v["K"][3], c[2]


axis = np.array(obj["position"][:2], float)
z0, heights = obj["position"][2], np.arange(0.03, obj["size"][2], 0.012)
for it in range(6):
    rows, rhs, radii = [], [], {h: [] for h in heights}
    for v in side:
        m = masks[v["photo"]]
        R = np.array(v["R"])
        lateral = R[0, :2]  # world direction that moves a point to the right in this image
        for h in heights:
            u, w, depth = project(v, [axis[0], axis[1], z0 + h])
            r = int(round(w))
            if not 0 <= r < m.shape[0]:
                continue
            xs = np.nonzero(m[r])[0]
            if len(xs) < 4:
                continue
            left, right = xs.min(), xs.max()
            if left <= 1 or right >= m.shape[1] - 2:
                continue
            scale = v["K"][0] / depth
            radii[h].append((right - left) / 2 / scale)
            rows.append(lateral / np.linalg.norm(lateral))
            rhs.append(((left + right) / 2 - u) / scale)
    if len(rows) < 6:
        break
    delta = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    axis += delta
    if np.linalg.norm(delta) < 0.003:
        break
profile = [(h, float(np.median(r)), float(np.std(r)), len(r)) for h, r in radii.items() if len(r) >= max(2, len(side) // 3)]
# Rows where the views disagree (something stands in front of the wall) take the radius of the agreeing rows around them.
profile.sort()
spread = np.array([p[2] for p in profile])
limit = max(0.03, 2.5 * float(np.median(spread)))
good = spread <= limit
if good.sum() >= 5:
    hs, rs = np.array([p[0] for p in profile]), np.array([p[1] for p in profile])
    filled = np.interp(hs, hs[good], rs[good])
    kernel = 7
    padded = np.pad(filled, kernel // 2, mode="edge")
    smooth = np.array([np.median(padded[i:i + kernel]) for i in range(len(filled))])
    disagreeing = int((~good).sum())
    profile = [(float(h), float(r), float(sd), n) for (h, _, sd, n), r in zip(profile, smooth)]
else:
    disagreeing = 0
top = max(h for h, *_ in profile)
lowest = min(h for h, *_ in profile)
# below the lowest silhouette row (hidden by things standing in front) the wall is continued straight down: inferred, never coloured
hidden = [(float(h), profile[0][1], 0.0, 0) for h in np.arange(0.03, lowest, 0.012)]
profile = hidden + profile
pts, nrm = [], []
for i, (h, r, _, _) in enumerate(profile):
    prev = profile[max(i - 1, 0)]
    nxt = profile[min(i + 1, len(profile) - 1)]
    slope = (nxt[1] - prev[1]) / max(1e-6, nxt[0] - prev[0])
    for ang in np.arange(0, 2 * math.pi, a.step / max(r, 0.05)):
        pts.append([axis[0] + r * math.cos(ang), axis[1] + r * math.sin(ang), z0 + h])
        nv = np.array([math.cos(ang), math.sin(ang), -slope])
        nrm.append(nv / np.linalg.norm(nv))
r_top = profile[-1][1]
for rr in np.arange(0, r_top, a.step):  # the top face, as far as the profile closes it
    for ang in np.arange(0, 2 * math.pi, a.step / max(rr, a.step)):
        pts.append([axis[0] + rr * math.cos(ang), axis[1] + rr * math.sin(ang), z0 + top])
        nrm.append([0, 0, 1])
pts, nrm = np.array(pts), np.array(nrm)
colour, weight = np.zeros((len(pts), 3)), np.zeros(len(pts))
for v in views:
    m, ph = masks[v["photo"]], photos[v["photo"]]
    c = (np.array(v["R"]) @ (pts - np.array(v["C"])).T).T
    u = np.round(v["K"][0] * c[:, 0] / c[:, 2] + v["K"][2]).astype(int)
    w = np.round(v["K"][1] * c[:, 1] / c[:, 2] + v["K"][3]).astype(int)
    to_cam = np.array(v["C"]) - pts
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
    facing = (nrm * to_cam).sum(1)
    ok = (u >= 0) & (u < m.shape[1]) & (w >= 0) & (w < m.shape[0]) & (facing > 0.25)
    ok[ok] &= m[w[ok], u[ok]]  # only where this photograph actually shows the object, not an occluder
    wgt = np.where(ok, facing ** 2 * v["pixels_per_m"], 0)
    colour[ok] += ph[w[ok], u[ok]][:, ::-1] * wgt[ok, None]
    weight += wgt
seen = (weight > 0) & (pts[:, 2] - z0 >= lowest - 1e-6)
colour[seen] /= weight[seen, None]
out = folder / "revolve"
out.mkdir(exist_ok=True)


def write(path, p, n, c):
    with open(path, "wb") as fh:
        fh.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(p)}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
        rec = np.zeros(len(p), dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["n"], rec["c"] = p, n, np.clip(c, 0, 255)
        rec.tofile(fh)


write(out / "observed.ply", pts[seen], nrm[seen], colour[seen])
mean = colour[seen].mean(0) if seen.any() else np.array([128, 128, 128])
write(out / "inferred.ply", pts[~seen], nrm[~seen], np.tile(mean, ((~seen).sum(), 1)))
rmax = max(r for _, r, _, _ in profile)
(out / "revolve.json").write_text(json.dumps({
    "axis_east_north": [round(float(x), 3) for x in axis], "base_z": z0, "height_m": round(top, 2), "max_diameter_m": round(2 * rmax, 2),
    "diameter_spread_m": round(2 * float(np.median([s for _, _, s, n in profile if n])), 3), "side_views": [v["photo"] for v in side], "views": [v["photo"] for v in views],
    "observed_points": int(seen.sum()), "inferred_points": int((~seen).sum()), "observed_fraction": round(float(seen.mean()), 3),
    "lowest_observed_height_m": round(float(lowest), 2), "rows_replaced_for_disagreement": disagreeing, "profile": [[round(h, 3), round(r, 3), round(s, 3), n] for h, r, s, n in profile],
    "note": "Dimensions come from silhouettes scaled by drone GPS; not tape-checked. The inferred part assumes the object is round."}, indent=1))
print(obj["code"], "revolve: height", round(top, 2), "m, max diameter", round(2 * rmax, 2), "m, observed", round(float(seen.mean()), 2), "of surface, axis", np.round(axis, 2))
