"""Render one reconstructed object from its source cameras and from new angles, and compare
with the photographs. Usage: object_render.py <object dir> [--cloud stereo/fused.ply]

Writes compare.jpg (photograph | render at the same camera), orbit.jpg (four new angles) and
render.json (silhouette agreement and colour error per view).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rasters import read_ply  # noqa: E402


def splat(xyz, rgb, K, R, C, size, radius=1):
    cam = (R @ (xyz - C).T).T
    ok = cam[:, 2] > 0.2
    cam, col = cam[ok], rgb[ok]
    u = np.round(K[0] * cam[:, 0] / cam[:, 2] + K[2]).astype(int)
    v = np.round(K[1] * cam[:, 1] / cam[:, 2] + K[3]).astype(int)
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    depth = np.full((h, w), np.inf, np.float32)
    order = np.argsort(-cam[:, 2])
    u, v, z, col = u[order], v[order], cam[order, 2], col[order]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            uu, vv = u + dx, v + dy
            m = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            # far to near: later writes win, so the nearest point stays
            img[vv[m], uu[m]] = col[m]
            depth[vv[m], uu[m]] = z[m]
    return img, np.isfinite(depth)


def look_at(eye, target):
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--cloud", default="stereo/fused.ply")
    ap.add_argument("--holdout")
    a = ap.parse_args()
    folder = Path(a.folder)
    meta = json.loads((folder / "views.json").read_text())
    xyz, rgb = read_ply(folder / a.cloud)
    xyz = xyz.astype(np.float64)
    bgr = rgb[:, ::-1]
    rows, report = [], []
    for v in sorted(meta["views"], key=lambda v: v["range_m"]):
        K, R, C = v["K"], np.array(v["R"]), np.array(v["C"])
        radius = max(1, int(round(v["pixels_per_m"] * 0.012)))
        img, hit = splat(xyz, bgr, K, R, C, v["size"], radius)
        photo = cv2.imread(str(folder / "images" / v["image"]))
        mask = cv2.imread(str(folder / "masks" / (v["image"] + ".png")), 0) > 0
        both = hit & mask
        iou = both.sum() / max(1, (hit | mask).sum())
        err = float(np.abs(img[both].astype(float) - photo[both]).mean()) if both.any() else None
        report.append({"photo": v["photo"], "held_out": v["photo"] == a.holdout, "silhouette_iou": round(float(iou), 3), "mask_covered": round(float(both.sum() / max(1, mask.sum())), 3),
                       "mean_abs_colour_error_0_255": None if err is None else round(err, 1)})
        s = 300 / max(photo.shape[:2])
        pair = np.hstack([cv2.resize(photo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)])
        tile = np.full((330, 600, 3), 22, np.uint8)
        tile[:pair.shape[0], :pair.shape[1]] = pair[:300, :600]
        cv2.putText(tile, f"{v['photo'][-4:]}{' HELD OUT' if v['photo'] == a.holdout else ''} {v['range_m']:.0f} m  IoU {iou:.2f}", (4, 322), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        rows.append(tile)
    while len(rows) % 3:
        rows.append(np.full((330, 600, 3), 22, np.uint8))
    cv2.imwrite(str(folder / "compare.jpg"), np.vstack([np.hstack(rows[i:i + 3]) for i in range(0, len(rows), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    centre = np.median(xyz, axis=0)
    span = float(np.percentile(np.linalg.norm(xyz - centre, axis=1), 90)) * 1.25 if len(xyz) else 1.0
    tiles = []
    for az, el in [(20, 12), (110, 12), (200, 12), (290, 12), (20, 55), (200, 55)]:
        d = np.array([math.cos(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(el))])
        eye = centre + d * span * 3.2
        f = 520 / (2 * span / (span * 3.2)) * 0.8
        img, _ = splat(xyz, bgr, [f, f, 260, 260], look_at(eye, centre), eye, (520, 520), 2)
        cv2.putText(img, f"new view: from azimuth {az} deg, elevation {el} deg", (6, 510), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(img)
    cv2.imwrite(str(folder / "orbit.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    ious = [r["silhouette_iou"] for r in report]
    (folder / "render.json").write_text(json.dumps({"cloud": a.cloud, "points": int(len(xyz)), "median_silhouette_iou": round(float(np.median(ious)), 3), "views": report}, indent=1))
    print(folder.name, len(xyz), "points; median silhouette IoU", round(float(np.median(ious)), 3))


if __name__ == "__main__":
    main()
