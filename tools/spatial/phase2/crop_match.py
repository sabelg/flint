"""Pose-guided matching on scale-normalised perspective crops.

Companion to regional_match.py for views that look across the field at a low angle, where a
ground-rectified patch has too little resolution. For each region every view is cropped around
the region, undistorted, and resampled to one common pixels-per-metre, so photographs taken from
27 m and 53 m see the same things at the same size. LightGlue matches pairs that look from
similar directions; an epipolar RANSAC keeps consistent matches; keypoints are mapped back to
original pixels. Output format equals regional_match.py.

Usage: crop_match.py <model txt dir> <rasters dir> <image root> <out dir> [--extra objects.json]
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
ap.add_argument("--box", type=float, default=9)
ap.add_argument("--extra")
a = ap.parse_args()
images, terrain, out = load_model(Path(a.model)), Terrain(Path(a.rasters)), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
m = terrain.meta
extractor = ALIKED(max_num_keypoints=2048, resize=None).eval().cuda()
matcher = LightGlue(features="aliked", filter_threshold=0.2).eval().cuda()
loaded = {}


def photo(stem):
    if stem not in loaded:
        if len(loaded) > 24:
            loaded.pop(next(iter(loaded)))
        loaded[stem] = cv2.imread(str(Path(a.images) / images[stem]["name"]))
    return loaded[stem]


def to_original(im, x, y):
    """Ideal pinhole pixel of the full photograph -> pixel of the original (distorted) photograph."""
    p = im["cam"]
    xn, yn = (x - p[2]) / p[0], (y - p[3]) / p[1]
    r2 = xn * xn + yn * yn
    rad = 1 + p[4] * r2 + p[5] * r2 * r2
    return (p[0] * (xn * rad + 2 * p[6] * xn * yn + p[7] * (r2 + 2 * xn * xn)) + p[2],
            p[1] * (yn * rad + p[6] * (r2 + 2 * yn * yn) + 2 * p[7] * xn * yn) + p[3])


centres = []
for n in np.arange(m["south"] + a.spacing / 2, m["north"], a.spacing):
    for e in np.arange(m["west"] + a.spacing / 2, m["east"], a.spacing):
        z = terrain.height(e, n)
        if not math.isnan(z):
            centres.append((float(e), float(n), z))
if a.extra:
    centres += [tuple(o["position"]) for o in json.loads(Path(a.extra).read_text())]
keypoints = {s: [] for s in images}
matches, report, t0 = {}, [], time.time()
for gi, (e, n, z) in enumerate(centres):
    centre = np.array([e, n, z + 1.0])
    box = np.array([[e + sx * a.box / 2, n + sy * a.box / 2, z + sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 3)])
    cand = []
    for stem, im in images.items():
        p = im["cam"]
        cam = (im["R"] @ (box - im["C"]).T).T
        if (cam[:, 2] < 1).any():
            continue
        und = np.stack([p[0] * cam[:, 0] / cam[:, 2] + p[2], p[1] * cam[:, 1] / cam[:, 2] + p[3]], 1)
        x0, y0, x1, y1 = und[:, 0].min(), und[:, 1].min(), und[:, 0].max(), und[:, 1].max()
        w0, h0 = 2 * p[2], 2 * p[3]
        if x0 < 0 or y0 < 0 or x1 > w0 or y1 > h0:
            continue
        d = centre - im["C"]
        rng = float(np.linalg.norm(d))
        if p[0] / rng < 45:
            continue
        cand.append((stem, im, (x0, y0, x1, y1), rng, d / rng))
    if len(cand) < 2:
        continue
    target = float(np.clip(np.median([c[1]["cam"][0] / c[3] for c in cand]), 60, 150))
    feats = {}
    for stem, im, (x0, y0, x1, y1), rng, direction in cand:
        p = im["cam"]
        s = min(1.6, target / (p[0] / rng))
        w, h = int((x1 - x0) * s), int((y1 - y0) * s)
        if w < 96 or h < 96 or w > 2600 or h > 2600:
            continue
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
        newK = np.array([[p[0] * s, 0, (p[2] - x0) * s], [0, p[1] * s, (p[3] - y0) * s], [0, 0, 1]])
        map1, map2 = cv2.initUndistortRectifyMap(K, p[4:8], None, newK, (w, h), cv2.CV_32FC1)
        crop = cv2.remap(photo(stem), map1, map2, cv2.INTER_AREA if s < 0.8 else cv2.INTER_LINEAR)
        t = torch.from_numpy(crop[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).cuda()
        with torch.inference_mode():
            f = extractor.extract(t, resize=None)
        feats[stem] = (f, f["keypoints"][0].cpu().numpy(), im, s, x0, y0, direction)
    stems, found, shared = sorted(feats), 0, {}
    for i, s1 in enumerate(stems):
        for s2 in stems[i + 1:]:
            f1, f2 = feats[s1], feats[s2]
            if np.linalg.norm(f1[2]["C"] - f2[2]["C"]) < 2.0 or f1[6] @ f2[6] < math.cos(math.radians(50)):
                continue
            with torch.inference_mode():
                mm = rbd(matcher({"image0": f1[0], "image1": f2[0]}))["matches"].cpu().numpy()
            if len(mm) < 25:
                continue
            F, inl = cv2.findFundamentalMat(f1[1][mm[:, 0]], f2[1][mm[:, 1]], cv2.FM_RANSAC, 2.0, 0.999)
            if F is None or inl is None or inl.sum() < 25:
                continue
            mm = mm[inl.ravel() > 0]
            pairs = matches.setdefault((s1, s2), [])
            for u, v in mm:
                idx = []
                for s, k, f in ((s1, u, f1), (s2, v, f2)):
                    if (s, int(k)) not in shared:  # one keypoint per view and region, reused by every pair: multi-view tracks
                        x, y = f[1][k]
                        keypoints[s].append(tuple(float(q) for q in to_original(f[2], x / f[3] + f[4], y / f[3] + f[5])))
                        shared[(s, int(k))] = len(keypoints[s]) - 1
                    idx.append(shared[(s, int(k))])
                pairs.append(tuple(idx))
            found += len(mm)
            report.append([gi, s1, s2, int(len(mm))])
    print(f"region {gi + 1}/{len(centres)} at E {e:.0f} N {n:.0f}: {len(stems)} views, {found} matches, {time.time() - t0:.0f} s", flush=True)
(out / "regional.json").write_text(json.dumps({"keypoints": keypoints, "matches": [[k[0], k[1], v] for k, v in matches.items()], "pairs": report}))
print("pairs", len(matches), "matches", sum(len(v) for v in matches.values()))
