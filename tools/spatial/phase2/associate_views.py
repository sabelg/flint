"""Associate per-photograph detections into physical instances.

Each detection is turned into a ray through the calibrated camera of its photograph and
intersected with the terrain model; detections of one class that land together on the ground
are one instance. An instance keeps every observation (photograph, box, viewing direction,
range), so its evidence is traceable and its side coverage can be measured.

Usage: associate_views.py <model txt dir> <rasters dir> <detections dir> <out json>
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merge_models import qvec2rot  # noqa: E402

GROUP = {"small_tree": "plant", "large_tree": "tree", "ambiguous:large_tree+small_tree": "plant", "pole": "pole", "ambiguous:pole+fence_post": "pole",
         "fence_post": "post", "tank": "tank", "container": "tank", "ambiguous:tank+container": "tank", "ambiguous:tank+vehicle": "tank",
         "ambiguous:tank+container+vehicle": "tank", "vehicle": "vehicle", "tyre": "tyre", "person": "person", "building": "building"}
RADIUS = {"plant": 0.9, "tree": 4.0, "pole": 1.0, "post": 0.8, "tank": 1.2, "vehicle": 2.5, "tyre": 1.0, "person": 1.0, "building": 6.0}


def load_model(folder):
    cams = {}
    for line in open(folder / "cameras.txt"):
        if not line.startswith("#"):
            f = line.split()
            cams[f[0]] = np.array(f[4:], float)
    images = {}
    rows = [line for line in open(folder / "images.txt") if not line.startswith("#")]
    for line in rows[::2]:
        f = line.split()
        R = qvec2rot(np.array(f[1:5], float))
        t = np.array(f[5:8], float)
        images[Path(f[9]).stem] = {"name": f[9], "R": R, "C": -R.T @ t, "cam": cams[f[8]]}
    return images


class Terrain:
    def __init__(self, folder):
        self.meta = json.loads((folder / "rasters.json").read_text())
        self.z = np.load(folder / "dtm.npy")

    def height(self, e, n):
        m = self.meta
        c, r = (e - m["west"]) / m["cell"] - 0.5, (m["north"] - n) / m["cell"] - 0.5
        ci, ri = int(round(c)), int(round(r))
        if not (0 <= ci < self.z.shape[1] and 0 <= ri < self.z.shape[0]):
            return math.nan
        return float(self.z[ri, ci])

    def hit(self, origin, direction, reach=120.0):
        last = None
        for s in np.arange(1.0, reach, 0.25):
            p = origin + direction * s
            h = self.height(p[0], p[1])
            if math.isnan(h):
                last = None
                continue
            d = p[2] - h
            if d <= 0 and last is not None:
                s0, d0 = last
                return origin + direction * (s0 + (s - s0) * d0 / (d0 - d)), s
            last = (s, d)
        return None, None


def ray(image, x, y):
    p = image["cam"]
    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
    u = cv2.undistortPoints(np.array([[[x, y]]], np.float64), K, p[4:8]).reshape(2)
    d = image["R"].T @ np.array([u[0], u[1], 1.0])
    return d / np.linalg.norm(d)


def main():
    model, rasters, dets, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    images, terrain = load_model(model), Terrain(rasters)
    obs = []
    for stem, image in sorted(images.items()):
        f = dets / (stem + ".json")
        if not f.exists():
            continue
        down = -(image["R"].T @ np.array([0, 0, 1.0]))[2]  # 1 when the camera looks straight down
        above = image["C"][2] - (terrain.height(image["C"][0], image["C"][1]) if not math.isnan(terrain.height(image["C"][0], image["C"][1])) else image["C"][2] - 50)
        for d in json.loads(f.read_text())["detections"]:
            group = GROUP.get(d["label"])
            if not group:
                continue
            x0, y0, x1, y1 = d["box"]
            if group == "plant" and above > 110:
                continue  # at this height a sapling is a few pixels; not trusted
            foot = ((x0 + x1) / 2, (y0 + y1) / 2) if down > 0.85 else ((x0 + x1) / 2, y1 - 0.08 * (y1 - y0))
            direction = ray(image, *foot)
            point, rng = terrain.hit(image["C"], direction)
            if point is None or -direction[2] < 0.12:
                continue
            obs.append({"photo": stem, "group": group, "label": d["label"], "score": d["score"], "box": d["box"], "p": point, "range": float(rng),
                        "azimuth": float(math.degrees(math.atan2(image["C"][1] - point[1], image["C"][0] - point[0])) % 360),
                        "elevation": float(math.degrees(math.asin(-direction[2]))), "px": float(max(x1 - x0, y1 - y0))})
    instances = []
    for group in sorted(RADIUS):
        items = sorted([o for o in obs if o["group"] == group], key=lambda o: -o["score"] / (1 + o["range"] / 40))
        clusters = []
        for o in items:
            best, bd = None, RADIUS[group] * (1 + o["range"] / 80)
            for c in clusters:
                dist = float(np.hypot(*(c["p"][:2] - o["p"][:2])))
                if dist < bd and o["photo"] not in c["photos"]:
                    best, bd = c, dist
            if best is None:
                clusters.append({"p": o["p"].copy(), "w": 0.0, "photos": set(), "obs": []})
                best = clusters[-1]
            w = o["score"] / (1 + o["range"] / 20) ** 2
            best["p"] = (best["p"] * best["w"] + o["p"] * w) / (best["w"] + w)
            best["w"] += w
            best["photos"].add(o["photo"])
            best["obs"].append(o)
        for c in clusters:
            az = sorted(o["azimuth"] for o in c["obs"])
            gaps = [(az[(i + 1) % len(az)] - a) % 360 for i, a in enumerate(az)] if len(az) > 1 else [360]
            spread = float(np.sqrt(np.mean([np.sum((o["p"][:2] - c["p"][:2]) ** 2) for o in c["obs"]])))
            instances.append({"group": group, "position": [round(float(v), 3) for v in c["p"]], "views": len(c["obs"]),
                              "oblique_views": sum(1 for o in c["obs"] if o["elevation"] < 60), "azimuth_coverage_deg": round(360 - max(gaps), 1),
                              "ground_spread_m": round(spread, 3), "mean_score": round(float(np.mean([o["score"] for o in c["obs"]])), 3),
                              "closest_range_m": round(min(o["range"] for o in c["obs"]), 1),
                              "observations": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items() if k not in ("p", "group")} for o in sorted(c["obs"], key=lambda o: o["range"])]})
    out.write_text(json.dumps({"photographs": len(images), "observations": len(obs), "instances": instances}))
    for group in sorted(RADIUS):
        g = [i for i in instances if i["group"] == group]
        print(group, len(g), "instances;", sum(1 for i in g if i["views"] >= 2), "seen in 2+ photographs;", sum(1 for i in g if i["views"] >= 4), "in 4+")


if __name__ == "__main__":
    main()
