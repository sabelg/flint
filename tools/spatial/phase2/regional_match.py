"""Pose-guided regional matching on ground-rectified patches.

For each ground region, every photograph that sees it is warped onto the local ground plane at
one common ground sampling distance, so a nadir photograph and a low oblique of the same ground
look alike. ALIKED + LightGlue match those patches; a similarity RANSAC on patch coordinates
rejects anything that is not one consistent shift. Surviving keypoints are mapped back to exact
original pixel coordinates (the warp is known), so they can be added to the SfM database as
ordinary tie points. The current poses only decide where to look; they do not enter the result.

Usage: regional_match.py <model txt dir> <rasters dir> <image root> <out dir> [--spacing 12] [--gsd 0.012]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from lightglue import ALIKED, LightGlue
from lightglue.utils import rbd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from associate_views import Terrain, load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("rasters")
ap.add_argument("images")
ap.add_argument("out")
ap.add_argument("--spacing", type=float, default=12)
ap.add_argument("--size", type=float, default=14)
ap.add_argument("--gsd", type=float, default=0.012)
a = ap.parse_args()

images, terrain, out = load_model(Path(a.model)), Terrain(Path(a.rasters)), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
m = terrain.meta
side = int(a.size / a.gsd)
extractor = ALIKED(max_num_keypoints=3000, resize=None).eval().cuda()
matcher = LightGlue(features="aliked", filter_threshold=0.2).eval().cuda()
loaded = {}


def photo(stem):
    if stem not in loaded:
        if len(loaded) > 24:
            loaded.pop(next(iter(loaded)))
        loaded[stem] = cv2.imread(str(Path(a.images) / images[stem]["name"]))
    return loaded[stem]


def project(im, X):
    p = im["cam"]
    c = (im["R"] @ (X - im["C"]).T).T
    x, y = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]
    r2 = x * x + y * y
    rad = 1 + p[4] * r2 + p[5] * r2 * r2
    xd = x * rad + 2 * p[6] * x * y + p[7] * (r2 + 2 * x * x)
    yd = y * rad + p[6] * (r2 + 2 * y * y) + 2 * p[7] * x * y
    return np.stack([p[0] * xd + p[2], p[1] * yd + p[3]], 1), c[:, 2]


keypoints = {s: [] for s in images}   # original pixel coordinates added per photograph
matches = {}                          # (stem a, stem b) -> list of (index a, index b)
report = []
t0 = time.time()
grid = [(e, n) for n in np.arange(m["south"] + a.spacing / 2, m["north"], a.spacing) for e in np.arange(m["west"] + a.spacing / 2, m["east"], a.spacing)]
for gi, (e, n) in enumerate(grid):
    zs = np.array([[terrain.height(e + dx, n + dy) for dx in (-4, 0, 4)] for dy in (-4, 0, 4)])
    if np.isnan(zs).sum() > 2:
        continue
    # local ground plane from the terrain samples
    A = np.array([[dx, dy, 1] for dy in (-4, 0, 4) for dx in (-4, 0, 4)], float)
    ok = ~np.isnan(zs.ravel())
    coef = np.linalg.lstsq(A[ok], zs.ravel()[ok], rcond=None)[0]
    ii, jj = np.meshgrid(np.arange(side), np.arange(side))
    px = (ii - side / 2) * a.gsd
    py = (side / 2 - jj) * a.gsd
    X = np.stack([e + px, n + py, coef[0] * px + coef[1] * py + coef[2]], -1).reshape(-1, 3)
    centre = np.array([e, n, coef[2]])
    feats = {}
    for stem, im in images.items():
        d = centre - im["C"]
        rng = float(np.linalg.norm(d))
        elev = math.degrees(math.asin(-d[2] / rng))
        ppm = im["cam"][0] / rng
        if elev < 9 or ppm * math.sin(math.radians(elev)) < 22 or ppm < 30:
            continue
        uv, depth = project(im, X)
        w, h = 2 * im["cam"][2], 2 * im["cam"][3]
        inside = (uv[:, 0] > 2) & (uv[:, 0] < w - 3) & (uv[:, 1] > 2) & (uv[:, 1] < h - 3) & (depth > 1)
        if inside.mean() < 0.6:
            continue
        mapx = uv[:, 0].reshape(side, side).astype(np.float32)
        mapy = uv[:, 1].reshape(side, side).astype(np.float32)
        patch = cv2.remap(photo(stem), mapx, mapy, cv2.INTER_LINEAR, borderValue=0)
        t = torch.from_numpy(patch[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).cuda()
        with torch.inference_mode():
            f = extractor.extract(t, resize=None)
        kp = f["keypoints"][0].cpu().numpy()
        valid = inside.reshape(side, side)[np.clip(kp[:, 1].round().astype(int), 0, side - 1), np.clip(kp[:, 0].round().astype(int), 0, side - 1)]
        feats[stem] = (f, kp, valid, im["C"])
    stems = sorted(feats)
    found = 0
    shared = {}
    for i, s1 in enumerate(stems):
        for s2 in stems[i + 1:]:
            if np.linalg.norm(feats[s1][3] - feats[s2][3]) < 2.0:
                continue  # same standpoint: no parallax, nothing to gain
            with torch.inference_mode():
                mm = rbd(matcher({"image0": feats[s1][0], "image1": feats[s2][0]}))["matches"].cpu().numpy()
            mm = mm[feats[s1][2][mm[:, 0]] & feats[s2][2][mm[:, 1]]] if len(mm) else mm
            if len(mm) < 20:
                continue
            p1, p2 = feats[s1][1][mm[:, 0]], feats[s2][1][mm[:, 1]]
            T, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=3000)
            if T is None or inl.sum() < 18:
                continue
            scale = math.hypot(T[0, 0], T[1, 0])
            if not 0.9 < scale < 1.1:
                continue
            mm = mm[inl.ravel() > 0]
            pairs = matches.setdefault((s1, s2), [])
            for u, v in mm:
                idx = []
                for s, k in ((s1, u), (s2, v)):
                    if (s, int(k)) in shared:
                        idx.append(shared[(s, int(k))])
                        continue
                    x, y = feats[s][1][k]
                    Xk = np.array([[e + (x - side / 2) * a.gsd, n + (side / 2 - y) * a.gsd, 0.0]])
                    Xk[0, 2] = coef[0] * (Xk[0, 0] - e) + coef[1] * (Xk[0, 1] - n) + coef[2]
                    uv, _ = project(images[s], Xk)
                    keypoints[s].append((float(uv[0, 0]), float(uv[0, 1])))
                    shared[(s, int(k))] = len(keypoints[s]) - 1  # one keypoint per view and region, reused by every pair: multi-view tracks
                    idx.append(shared[(s, int(k))])
                pairs.append(tuple(idx))
            found += len(mm)
            report.append([gi, s1, s2, int(len(mm)), round(float(T[0, 2] * a.gsd), 3), round(float(T[1, 2] * a.gsd), 3)])
    print(f"region {gi + 1}/{len(grid)} at E {e:.0f} N {n:.0f}: {len(stems)} views, {found} matches, {time.time() - t0:.0f} s", flush=True)
(out / "regional.json").write_text(json.dumps({"keypoints": keypoints, "matches": [[k[0], k[1], v] for k, v in matches.items()], "pairs": report}))
print("pairs", len(matches), "matches", sum(len(v) for v in matches.values()))
