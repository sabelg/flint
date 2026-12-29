"""Masks, triangulated position and size for multi-view detector instances (plants).

Each instance from associate_views.py lists the photographs that detected it and the box in
each. Here every side-on detection becomes an undistorted crop at original resolution, the
box prompts SAM 2.1 for a mask, and the foot of each mask (lowest centre) gives a ray. The
rays are intersected: the instance is a consistent object only if they meet. The result is
written in the same layout as object_views.py so contact sheets and cut-outs work on it.

Per instance: <out>/<CODE>/images, masks, views.json with
  object.position            triangulated foot (east, north, up)
  object.triangulation       {rays, rms_m, basis}
  object.height_m, width_m   medians over the side views, from the masks

Usage: instance_views.py <instances.json> <model txt> <originals> <out> [--group plant] [--min-views 2]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from associate_views import load_model  # noqa: E402

SAM = "facebook/sam2.1-hiera-large"


def intersect(origins, directions):
    """Least-squares point closest to a set of rays, and each ray's distance to it."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, directions):
        m = np.eye(3) - np.outer(d, d)
        A += m
        b += m @ o
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    dist = [float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p - o))) for o, d in zip(origins, directions)]
    return p, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instances")
    ap.add_argument("model")
    ap.add_argument("originals")
    ap.add_argument("out")
    ap.add_argument("--group", default="plant")
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--max-views", type=int, default=7)
    ap.add_argument("--max-elevation", type=float, default=62.0)
    ap.add_argument("--prefix", default="I")
    opts = ap.parse_args()
    images = load_model(Path(opts.model))
    originals, root = Path(opts.originals), Path(opts.out)
    instances = [i for i in json.loads(Path(opts.instances).read_text())["instances"] if i["group"] == opts.group and i["views"] >= opts.min_views]
    instances.sort(key=lambda i: (-round(i["position"][1] / 2), i["position"][0]))
    proc = Sam2Processor.from_pretrained(SAM)
    sam = Sam2Model.from_pretrained(SAM).to("cuda").eval()
    cache = {}
    for number, inst in enumerate(instances, 1):
        code = f"{opts.prefix}{number:04d}"
        out = root / code
        if (out / "views.json").exists():
            continue
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "masks").mkdir(exist_ok=True)
        side = [o for o in inst["observations"] if o["elevation"] <= opts.max_elevation and o["photo"] in images]
        chosen, taken = [], {}
        for o in sorted(side, key=lambda o: -o["px"]):  # largest first, at most two per 40 degree sector
            s = int(o["azimuth"] // 40)
            if taken.get(s, 0) < 2 and len(chosen) < opts.max_views:
                chosen.append(o)
                taken[s] = taken.get(s, 0) + 1
        views, origins, dirs = [], [], []
        for o in chosen:
            im = images[o["photo"]]
            p = im["cam"]
            K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
            q = cv2.undistortPoints(np.array(o["box"], np.float64).reshape(-1, 1, 2), K, p[4:8], P=K).reshape(-1, 2)
            x0, y0, x1, y1 = q[0, 0], q[0, 1], q[1, 0], q[1, 1]
            m = 0.4 * max(x1 - x0, y1 - y0) + 24
            cx0, cy0, cx1, cy1 = int(x0 - m), int(y0 - m), int(x1 + m), int(y1 + m)
            w, h = cx1 - cx0, cy1 - cy0
            if w < 40 or h < 40 or w > 2400 or h > 2400:
                continue
            newK = np.array([[p[0], 0, p[2] - cx0], [0, p[1], p[3] - cy0], [0, 0, 1]])
            if o["photo"] not in cache:
                if len(cache) > 70:
                    cache.pop(next(iter(cache)))
                cache[o["photo"]] = cv2.imread(str(originals / (o["photo"] + ".JPG")))
            map1, map2 = cv2.initUndistortRectifyMap(K, p[4:8], None, newK, (w, h), cv2.CV_32FC1)
            crop = cv2.remap(cache[o["photo"]], map1, map2, cv2.INTER_LANCZOS4)
            box = [float(x0 - cx0), float(y0 - cy0), float(x1 - cx0), float(y1 - cy0)]
            inp = proc(images=Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), return_tensors="pt", input_boxes=[[box]]).to("cuda")
            with torch.no_grad():
                res = sam(**inp, multimask_output=False)
            mask = proc.post_process_masks(res.pred_masks.cpu(), inp["original_sizes"])[0][0, 0].numpy().astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            if n < 2:
                continue
            mask = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
            ys, xs = np.nonzero(mask)
            if len(ys) < 120:
                continue
            low = ys >= np.percentile(ys, 92)
            foot = (float(np.median(xs[low])), float(ys.max()))
            d = im["R"].T @ np.array([(foot[0] - newK[0, 2]) / p[0], (foot[1] - newK[1, 2]) / p[1], 1.0])
            d /= np.linalg.norm(d)
            name = f"{o['photo']}.png"
            cv2.imwrite(str(out / "images" / name), crop)
            cv2.imwrite(str(out / "masks" / (name + ".png")), mask * 255)
            origins.append(im["C"])
            dirs.append(d)
            views.append({"photo": o["photo"], "image": name, "size": [w, h], "K": [float(p[0]), float(p[1]), float(newK[0, 2]), float(newK[1, 2])], "scale": 1.0,
                          "crop_origin_undistorted": [cx0, cy0], "detector": {"label": o["label"], "score": o["score"], "box": o["box"]},
                          "mask_pixels": int(mask.sum()), "mask_score": round(float(res.iou_scores.flatten()[0]), 3), "prompt_box": [round(v, 1) for v in box],
                          "mask_box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "foot": [round(foot[0], 1), round(foot[1], 1)],
                          "R": im["R"].tolist(), "C": im["C"].tolist()})
        obj = {"code": code, "kind": opts.group, "detector_position": inst["position"], "detector_views": inst["views"], "mean_score": inst["mean_score"]}
        position, tri = np.array(inst["position"], float), {"rays": len(views), "rms_m": None, "basis": "ground intersection of the detector boxes (no ray intersection possible)"}
        if len(views) >= 2:
            az = [math.degrees(math.atan2(d[1], d[0])) for d in dirs]
            spread = max(abs((a - b + 180) % 360 - 180) for a in az for b in az)
            if spread >= 12:
                keep = list(range(len(views)))
                for _ in range(2):  # drop a ray that misses the others by more than 0.6 m, at most twice
                    p3, dist = intersect([origins[k] for k in keep], [dirs[k] for k in keep])
                    worst = int(np.argmax(dist))
                    if dist[worst] > 0.6 and len(keep) > 2:
                        views[keep[worst]]["ray_rejected"] = True
                        keep.pop(worst)
                    else:
                        break
                p3, dist = intersect([origins[k] for k in keep], [dirs[k] for k in keep])
                if np.linalg.norm(p3[:2] - position[:2]) < 3.0:
                    position = p3
                    tri = {"rays": len(keep), "rms_m": round(float(np.sqrt(np.mean(np.square(dist)))), 3), "ray_spread_deg": round(spread, 1),
                           "basis": "intersection of the rays through the foot of each mask"}
        heights, widths = [], []
        for v in views:
            c = np.array(v["C"])
            delta = position - c
            rng = float(np.linalg.norm(delta))
            ppm = v["K"][0] / max(1e-3, float((np.array(v["R"]) @ delta)[2]))
            el = math.degrees(math.asin(-delta[2] / rng))
            x0, y0, x1, y1 = v["mask_box"]
            v.update(range_m=round(rng, 2), pixels_per_m=round(ppm, 1), azimuth_deg=round(math.degrees(math.atan2(-delta[1], -delta[0])) % 360, 1), elevation_deg=round(el, 1))
            if el < 45:
                heights.append((y1 - y0) / ppm / max(0.3, math.cos(math.radians(el))))
                widths.append((x1 - x0) / ppm)
        obj.update(position=[round(float(v), 3) for v in position], triangulation=tri,
                   height_m=round(float(np.median(heights)), 2) if heights else None, width_m=round(float(np.median(widths)), 2) if widths else None)
        az = sorted(v["azimuth_deg"] for v in views)
        gaps = [(az[(i + 1) % len(az)] - a) % 360 for i, a in enumerate(az)] if len(az) > 1 else [360]
        (out / "views.json").write_text(json.dumps({"object": obj, "segmenter": SAM, "views": views, "azimuth_coverage_deg": round(360 - max(gaps), 1),
                                                    "largest_unseen_sector_deg": round(max(gaps), 1)}, indent=1))
        print(code, len(views), "views", tri["rms_m"], "m ray rms", obj["height_m"], "m tall", flush=True)


if __name__ == "__main__":
    main()
