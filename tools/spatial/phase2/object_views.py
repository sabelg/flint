"""Stages 1 to 5 of object-centric reconstruction: choose the photographs of one object, cut
undistorted crops at original resolution with exact pinhole calibration, segment the object in
each crop (SAM 2.1), and lay out a COLMAP workspace for object-specific stereo.

The crops keep the photograph's calibrated pose; only the principal point moves, so every crop
pixel is still a calibrated ray in the farm frame.

Usage: object_views.py <objects.json> <model txt dir> <originals dir> <out root> [code ...]
objects.json: [{"code", "kind", "position": [e,n,z ground], "size": [dx,dy,dz], "max_range", "hints": {photo: [x0,y0,x1,y1]}}]
"""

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
MAX_SIDE = 2400


def corners(position, size):
    e, n, z = position
    dx, dy, dz = size
    return np.array([[e + sx * dx / 2, n + sy * dy / 2, z + sz * dz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.03, 1)])


def main():
    objects = json.loads(Path(sys.argv[1]).read_text())
    images = load_model(Path(sys.argv[2]))
    originals, root = Path(sys.argv[3]), Path(sys.argv[4])
    wanted = set(sys.argv[5:])
    proc = Sam2Processor.from_pretrained(SAM)
    sam = Sam2Model.from_pretrained(SAM).to("cuda").eval()
    cache = {}
    for obj in objects:
        if wanted and obj["code"] not in wanted:
            continue
        out = root / obj["code"]
        if (out / "views.json").exists():
            print(obj["code"], "views exist; skipped")
            continue
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "masks").mkdir(exist_ok=True)
        box3 = corners(obj["position"], obj["size"])
        centre = np.array(obj["position"]) + [0, 0, obj["size"][2] * obj.get("prompt_height", 0.5)]
        views = []
        order = sorted(images.items())
        if obj.get("max_views"):  # nearest first, at most two per 45 degree sector, so the sides are spread
            ranked = sorted(order, key=lambda kv: np.linalg.norm(centre - kv[1]["C"]))
            taken, chosen = {}, []
            for stem, im in ranked:
                d = im["C"] - centre
                sector = int((math.degrees(math.atan2(d[1], d[0])) % 360) // 45)
                if taken.get(sector, 0) < 2:
                    chosen.append((stem, im))
                    taken[sector] = taken.get(sector, 0) + 1
            order = chosen
        for stem, im in order:
            if obj.get("max_views") and len(views) >= obj["max_views"]:
                break
            p = im["cam"]
            K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
            cam = (im["R"] @ (box3 - im["C"]).T).T
            if (cam[:, 2] < 0.5).any():
                continue
            rng = float(np.linalg.norm(centre - im["C"]))
            if rng > obj.get("max_range", 60):
                continue
            if math.degrees(math.asin(min(1.0, max(-1.0, (im["C"][2] - centre[2]) / rng)))) > obj.get("max_elevation", 90):
                continue
            und = (K @ (cam / cam[:, 2:3]).T).T[:, :2]  # ideal pinhole pixels
            x0, y0, x1, y1 = und[:, 0].min(), und[:, 1].min(), und[:, 0].max(), und[:, 1].max()
            extent = max(x1 - x0, y1 - y0)
            if extent < obj.get("min_pixels", 70):
                continue
            m = 0.25 * extent + 24
            w0, h0 = int(round(2 * p[2])), int(round(2 * p[3]))
            cx0, cy0, cx1, cy1 = int(max(x0 - m, 0)), int(max(y0 - m, 0)), int(min(x1 + m, w0)), int(min(y1 + m, h0))
            inside = max(0, min(x1, w0) - max(x0, 0)) * max(0, min(y1, h0) - max(y0, 0)) / max(1.0, (x1 - x0) * (y1 - y0))
            if inside < 0.7 or cx1 - cx0 < 48 or cy1 - cy0 < 48:
                continue
            scale = min(1.0, MAX_SIDE / max(cx1 - cx0, cy1 - cy0))
            w, h = int((cx1 - cx0) * scale), int((cy1 - cy0) * scale)
            newK = np.array([[p[0] * scale, 0, (p[2] - cx0) * scale], [0, p[1] * scale, (p[3] - cy0) * scale], [0, 0, 1]])
            if stem not in cache:
                if len(cache) > 70:
                    cache.pop(next(iter(cache)))
                cache[stem] = cv2.imread(str(originals / (stem + ".JPG")))
            map1, map2 = cv2.initUndistortRectifyMap(K, p[4:8], None, newK, (w, h), cv2.CV_32FC1)
            crop = cv2.remap(cache[stem], map1, map2, cv2.INTER_LANCZOS4 if scale == 1 else cv2.INTER_AREA)
            name = f"{stem}.png"
            cv2.imwrite(str(out / "images" / name), crop)
            # prompt: the projected extent of the object, and its centre as a positive point
            pb = [(x0 - cx0) * scale, (y0 - cy0) * scale, (x1 - cx0) * scale, (y1 - cy0) * scale]
            pb = [max(0, pb[0]), max(0, pb[1]), min(w - 1, pb[2]), min(h - 1, pb[3])]
            cc = im["R"] @ (centre - im["C"])
            pt = (newK @ (cc / cc[2]))[:2]
            hint = obj.get("hints", {}).get(stem)
            if hint:  # a box given in original photograph pixels: bring it into this undistorted crop
                q = cv2.undistortPoints(np.array(hint, np.float64).reshape(-1, 1, 2), K, p[4:8], P=K).reshape(-1, 2)
                hint = [float(np.clip((q[0, 0] - cx0) * scale, 0, w - 1)), float(np.clip((q[0, 1] - cy0) * scale, 0, h - 1)),
                        float(np.clip((q[1, 0] - cx0) * scale, 0, w - 1)), float(np.clip((q[1, 1] - cy0) * scale, 0, h - 1))]
            elif obj.get("hints_only"):
                continue
            rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            kwargs = {"input_boxes": [[hint or pb]]}
            if obj.get("axis_points") and not hint:  # several positive points up the object's vertical axis (poles, trunks)
                pts = []
                for frac in obj["axis_points"]:
                    c3 = im["R"] @ (np.array(obj["position"]) + [0, 0, obj["size"][2] * frac] - im["C"])
                    q = (newK @ (c3 / c3[2]))[:2]
                    if 0 <= q[0] < w and 0 <= q[1] < h:
                        pts.append([float(q[0]), float(q[1])])
                if pts:
                    kwargs.update(input_points=[[pts]], input_labels=[[[1] * len(pts)]])
            elif obj.get("point_prompt", True) and not hint:
                kwargs.update(input_points=[[[[float(pt[0]), float(pt[1])]]]], input_labels=[[[1]]])
            inp = proc(images=rgb, return_tensors="pt", **kwargs).to("cuda")
            with torch.no_grad():
                res = sam(**inp, multimask_output=False)
            mask = proc.post_process_masks(res.pred_masks.cpu(), inp["original_sizes"])[0][0, 0].numpy()
            cv2.imwrite(str(out / "masks" / (name + ".png")), mask.astype(np.uint8) * 255)
            d = centre - im["C"]
            views.append({"photo": stem, "image": name, "size": [w, h], "K": [newK[0, 0], newK[1, 1], newK[0, 2], newK[1, 2]], "scale": scale,
                          "crop_origin_undistorted": [cx0, cy0], "range_m": round(rng, 2), "pixels_per_m": round(p[0] * scale / rng, 1),
                          "azimuth_deg": round(math.degrees(math.atan2(-d[1], -d[0])) % 360, 1), "elevation_deg": round(math.degrees(math.asin(-d[2] / rng)), 1),
                          "mask_pixels": int(mask.sum()), "mask_score": round(float(res.iou_scores.flatten()[0]), 3), "prompt_box": [round(v, 1) for v in (hint or pb)],
                          "R": im["R"].tolist(), "C": im["C"].tolist()})
        az = sorted(v["azimuth_deg"] for v in views)
        gaps = [(az[(i + 1) % len(az)] - a) % 360 for i, a in enumerate(az)] if len(az) > 1 else [360]
        (out / "views.json").write_text(json.dumps({"object": obj, "segmenter": SAM, "views": views, "azimuth_coverage_deg": round(360 - max(gaps), 1),
                                                    "largest_unseen_sector_deg": round(max(gaps), 1)}, indent=1))
        print(obj["code"], len(views), "views; azimuth coverage", round(360 - max(gaps), 1), "deg; best", max((v["pixels_per_m"] for v in views), default=0), "px/m", flush=True)


if __name__ == "__main__":
    main()
