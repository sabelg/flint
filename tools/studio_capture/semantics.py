"""Seed a separate procedural variant from matched returns in a metric capture.

The density and color rules produce hypotheses, never a classification for a DEM.
Use on a staging copy of a camera manifest. Reviewed anchors are project inputs.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def crowns(xyz, rgb, base):
    x, y, z = xyz.T
    candidates = (
        (z > base + 3.2)
        & (rgb[:, 1] > 1.06 * rgb[:, 0])
        & (rgb[:, 1] > 1.04 * rgb[:, 2])
    )
    if not candidates.any():
        return []
    west, south = np.floor(xyz[:, :2].min(0)).astype(int)
    w, h = np.floor(xyz[:, :2].max(0)).astype(int) - [west, south] + 1
    if w * h > 16000000:
        raise ValueError("Tile the point cloud for vegetation analysis")
    surface = np.zeros((h, w), np.float32)
    np.maximum.at(
        surface,
        ((y[candidates] - south).astype(int), (x[candidates] - west).astype(int)),
        z[candidates] - base,
    )
    peaks = gaussian_filter(surface, 1.45)
    output = []
    from scipy.spatial import cKDTree

    ids = np.where(candidates)[0]
    tree = cKDTree(xyz[ids, :2])
    for j, i in np.argwhere((maximum_filter(peaks, 8) == peaks) & (peaks > 3)):
        cx, cy = west + i + 0.5, south + j + 0.5
        near = ids[tree.query_ball_point([cx, cy], 3)]
        if len(near) < 200:
            continue
        output.append(
            {
                "kind": "tree",
                "center": [cx, cy, base],
                "height": float(np.percentile(z[near], 95) - base),
                "tint": np.median(rgb[near], axis=0).astype(int).tolist(),
                "evidence": f"{len(near)} green returns within 3 m. Crown hypothesis only. Trunk and branches inferred.",
            }
        )
    return output


def annotate(frame, cloud, review):
    data = json.loads(frame.read_text())
    points = np.fromfile(cloud, dtype="3f,4u1")
    xyz = points["f0"]
    base = review["base"]

    def local(v):
        x, y, z = np.array(v) + data["offset"]
        return [x, z, -y]

    items = crowns(xyz, points["f1"][:, :3], base)
    items += review.get("features", [])
    for feature in items:
        feature["center"] = local(feature["center"])
        feature["provenance"] = "generated"
    stops = []
    for s in review["stops"]:
        stops.append(
            {
                "title": s[0],
                "eye": local(s[1]),
                "target": local(s[2]),
                "fly": len(s) > 3 and s[3],
            }
        )
    data["navigation"] = {
        "stops": stops,
        "seed": review["seed"],
        "features": items,
        "base": base + data["offset"][2],
    }
    return data


if __name__ == "__main__":
    frame, cloud, review, dest = map(Path, sys.argv[1:])
    doc = annotate(frame, cloud, json.loads(review.read_text()))
    with dest.open("x") as stream:
        json.dump(doc, stream, allow_nan=False)
