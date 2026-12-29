"""Prepare a Phase II scene that keeps the identities of an earlier scene.

The Phase II reconstruction has its own frame (same origin, slightly different poses), so an
entity sits a little away from where the earlier scene had it. This tool
  1. lays out a capture root for build_scene.py that points at the Phase II reconstruction,
  2. copies the earlier scene database (the earlier scene itself is never written to),
  3. moves each earlier plant to the Phase II detection it corresponds to, so build_scene.py
     recognises it and keeps its UUID and code,
  4. writes the annotations: the earlier ones with corrected positions, added objects, and the
     multi-view plant instances that the orthophoto detection missed.

Usage: prepare_scene.py <earlier root> <phase2 folder> --dense <dense workspace parent>
                        [--instances <folder of instance_views.py>] [--corrections <json>]
Then:  build_scene.py <phase2 folder>/root --scene <phase2 folder>/scene
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import Scene  # noqa: E402

PLANTS = ("lemon_tree", "plant", "shrub", "tree", "ground_vegetation")


def link(target, name):
    if not name.exists():
        os.symlink(target, name)


def refine(views):
    """Foot rays of an instance (lowest of mask and detector box) and their intersection."""
    origins, dirs = [], []
    for v in views:
        if v.get("ray_rejected"):
            continue
        fx, fy, cx, cy = v["K"]
        x = (v["mask_box"][0] + v["mask_box"][2]) / 2
        y = max(v["mask_box"][3], v["prompt_box"][3] - 0.04 * (v["prompt_box"][3] - v["prompt_box"][1]))
        d = np.array(v["R"]).T @ np.array([(x - cx) / fx, (y - cy) / fy, 1.0])
        origins.append(np.array(v["C"]))
        dirs.append(d / np.linalg.norm(d))
    if len(dirs) < 2:
        return None
    az = [math.degrees(math.atan2(d[1], d[0])) for d in dirs]
    if max(abs((a - b + 180) % 360 - 180) for a in az for b in az) < 12:
        return None
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, dirs):
        m = np.eye(3) - np.outer(d, d)
        A += m
        b += m @ o
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    rms = float(np.sqrt(np.mean([np.sum(((np.eye(3) - np.outer(d, d)) @ (p - o)) ** 2) for o, d in zip(origins, dirs)])))
    return p, rms, len(dirs)


def load_instances(folder):
    """Instances with masks: position (ray intersection when the rays allow it), size and support."""
    out = []
    for f in sorted(Path(folder).glob("*/views.json")):
        meta = json.loads(f.read_text())
        obj, views = meta["object"], meta["views"]
        if not views:
            continue
        position, rms, rays = np.array(obj["position"], float), None, 0
        fit = refine(views)
        if fit is not None and np.linalg.norm(fit[0][:2] - np.array(obj["detector_position"])[:2]) < 3.0:
            position, rms, rays = fit
        heights, widths = [], []
        for v in views:
            delta = position - np.array(v["C"])
            depth = float((np.array(v["R"]) @ delta)[2])
            el = math.degrees(math.asin(-delta[2] / np.linalg.norm(delta)))
            if depth <= 0 or el > 45:
                continue
            ppm = v["K"][0] / depth
            top = min(v["mask_box"][1], v["prompt_box"][1])
            bottom = max(v["mask_box"][3], v["prompt_box"][3])
            heights.append((bottom - top) / ppm / max(0.3, math.cos(math.radians(el))))
            widths.append((v["mask_box"][2] - v["mask_box"][0]) / ppm)
        out.append(dict(code=obj["code"], dir=str(f.parent), position=[float(x) for x in position], ray_rms_m=rms, rays=rays, views=len(views),
                        detector_views=obj.get("detector_views"), mean_score=obj.get("mean_score"),
                        height_m=round(float(np.median(heights)), 2) if heights else None, width_m=round(float(np.median(widths)), 2) if widths else None,
                        azimuth_coverage_deg=meta.get("azimuth_coverage_deg"), photos=[v["photo"] for v in views]))
    return out


def consistent(i):
    """An instance counts as one real object when at least three rays meet within 0.4 m."""
    return i["rays"] >= 3 and i["ray_rms_m"] is not None and i["ray_rms_m"] <= 0.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("earlier")
    ap.add_argument("phase2")
    ap.add_argument("--dense", required=True, help="folder holding sparse-enu and dense/fused.ply")
    ap.add_argument("--instances")
    ap.add_argument("--corrections")
    opts = ap.parse_args()
    earlier, p2 = Path(opts.earlier), Path(opts.phase2)
    root, scene_dir = p2 / "root", p2 / "scene"
    root.mkdir(parents=True, exist_ok=True)
    scene_dir.mkdir(parents=True, exist_ok=True)
    link(earlier / "inventory", root / "inventory")
    link(Path(opts.dense).resolve(), root / "global-colmap")
    if not (scene_dir / "scene.db").exists():
        shutil.copyfile(earlier / "scene" / "scene.db", scene_dir / "scene.db")
        print("copied the earlier scene database")
    det = json.loads((root / "rasters/detections.json").read_text())
    items = [it for it in det["items"]]
    new_xy = np.array([[it["e"], it["n"]] for it in items])
    scene = Scene(scene_dir / "scene.db")
    old = [e for e in scene.entities(corrected=False) if e["category"] in PLANTS and e["position"]]
    report = dict(earlier_plant_entities=len(old), phase2_ortho_detections=len(items))

    # 3. Earlier entities -> Phase II detections: remove the common shift, then nearest one-to-one.
    if not (scene_dir / "prepared.json").exists():
        old_xy = np.array([e["position"][:2] for e in old])
        tree = cKDTree(new_xy)
        d, j = tree.query(old_xy)
        shift = np.median((new_xy[j] - old_xy)[d < 1.5], axis=0) if (d < 1.5).sum() >= 10 else np.zeros(2)
        d, j = tree.query(old_xy + shift, k=4)
        pairs = sorted((float(d[a, k]), a, int(j[a, k])) for a in range(len(old)) for k in range(4) if np.isfinite(d[a, k]))
        used_old, used_new, moved = set(), set(), 0
        for dist, a, b in pairs:
            big = old[a]["category"] in ("tree", "shrub", "ground_vegetation")
            if a in used_old or b in used_new or dist > (3.0 if big else 1.2):
                continue
            if big != (items[b]["kind"] in ("tree", "shrub", "ground_vegetation")):
                continue
            used_old.add(a)
            used_new.add(b)
            z = old[a]["position"][2]
            scene.update_entity(old[a]["uuid"], position=[items[b]["e"], items[b]["n"], z])
            moved += 1
        scene.db.commit()
        report.update(frame_shift_m=[round(float(v), 3) for v in shift], earlier_entities_matched=moved, earlier_entities_unmatched=len(old) - moved)
        (scene_dir / "prepared.json").write_text(json.dumps(report, indent=1))
    else:
        report.update(json.loads((scene_dir / "prepared.json").read_text()))

    # 4. Annotations.
    ann = json.loads((earlier / "annotations.json").read_text())["items"]
    corr = json.loads(Path(opts.corrections).read_text()) if opts.corrections else {}
    shift = report.get("frame_shift_m", [0, 0])
    for a in ann:  # earlier annotations were drawn in the earlier frame: carry them into this one
        if a["shape"] == "circle":
            a["centre"] = [round(a["centre"][0] + shift[0], 2), round(a["centre"][1] + shift[1], 2)]
        else:
            a["points"] = [[round(x + shift[0], 2), round(y + shift[1], 2)] for x, y in a["points"]]
        fix = corr.get("update", {}).get(a["name"])
        if fix:
            a.update(fix)
    ann = [a for a in ann if a["name"] not in corr.get("drop", [])] + corr.get("add", [])
    added = 0
    if opts.instances:
        inst = load_instances(opts.instances)
        (p2 / "instances-refined.json").write_text(json.dumps(inst))
        plant_xy = np.array([[it["e"], it["n"]] for it in items if it["kind"] == "plant"] or [[1e9, 1e9]])
        tree = cKDTree(plant_xy)
        big = [(it["e"], it["n"], it["diameter_m"] / 2) for it in items if it["kind"] in ("tree", "shrub")]
        taken = []
        for i in sorted(inst, key=lambda i: (-i["rays"], i["ray_rms_m"] or 9)):
            if not consistent(i) or not i["height_m"] or not (0.25 <= i["height_m"] <= 3.0):
                continue
            e, n = i["position"][:2]
            if tree.query([e, n])[0] < 0.9 or any(math.hypot(e - x, n - y) < r for x, y, r in big) or any(math.hypot(e - x, n - y) < 1.0 for x, y in taken):
                continue
            taken.append((e, n))
            ann.append(dict(category="plant", name=f"Plant seen in {i['views']} photographs", shape="circle", centre=[round(e, 2), round(n, 2)],
                            radius=round(max(0.2, min(0.8, (i["width_m"] or 0.5) / 2)), 2), solid=True, confidence=round(min(0.8, 0.3 + 0.1 * i["rays"]), 2),
                            evidence=f"Detected and masked in {i['views']} oblique photographs; the rays through its foot meet within {i['ray_rms_m']:.2f} m. Not visible as a separate green region in the orthophoto.",
                            instance=i["code"]))
            added += 1
        report.update(instances=len(inst), instances_consistent=sum(1 for i in inst if consistent(i)), plants_added_from_multi_view=added)
    (root / "annotations.json").write_text(json.dumps({"items": ann}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
