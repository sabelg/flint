"""Attach object-centric reconstructions to a scene so each entity owns what is drawn for it.

For every object in the specification this writes, under <scene>/assets/p2/<CODE>/:
  <kind>.bin        the object's own points, relative to the entity position (x, y, z float32, rgb, pad)
  cut-<photo>.png   the object's own pixels from one photograph, with the mask as transparency
  sheet/compare/orbit images as evidence
and records each as a representation of a new version of the entity. It also writes
<scene>/assets/phase2.json, which the Phase II viewer reads.

Nothing here invents geometry: a cloud comes from object stereo, silhouette carving or a stated
symmetry assumption (kept as its own "inferred" cloud), and a cut-out is a crop of a photograph.

Specification (JSON list), one item per object:
  code        entity code in the scene
  dir         object folder made by object_views.py (views.json, images/, masks/)
  clouds      [{kind, ply, status: captured|inferred, point_size_m, note}]
  cutouts     true to make photograph cut-outs
  status, notes, metrics, sheet, compare, orbit

Usage: build_phase2.py <scene folder> <specification.json> [--only CODE ...]
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import Scene  # noqa: E402
from rasters import read_ply  # noqa: E402

MAX_POINTS = 160_000


def pack(path, xyz, rgb):
    rec = np.zeros(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3), ("pad", "u1")])
    rec["p"], rec["c"] = xyz, rgb
    rec.tofile(path)


def thin(xyz, rgb, limit=MAX_POINTS):
    """Keep one point per voxel, growing the voxel until the cloud fits the limit."""
    if len(xyz) <= limit:
        return xyz, rgb, None
    voxel = 0.005
    while True:
        key = np.floor(xyz / voxel).astype(np.int64)
        _, first = np.unique(key[:, 0] * 73856093 ^ key[:, 1] * 19349663 ^ key[:, 2] * 83492791, return_index=True)
        if len(first) <= limit:
            return xyz[first], rgb[first], voxel
        voxel *= 1.25


def mask_quality(image, mask):
    """Share of masked pixels that are vegetation-green, for plant cut-outs."""
    c = image[mask > 0].astype(np.float32)
    if len(c) == 0:
        return 0.0
    exg = (2 * c[:, 1] - c[:, 0] - c[:, 2]) / (c.sum(1) + 1e-3)
    return float((exg > 0.03).mean())


def cutouts(folder, target, position, *, vegetation, limit, foot_anchor=False, max_elevation=58.0, min_score=0.5):
    """Photograph cut-outs of one object: [{file, photo, azimuth, elevation, size in metres, anchor}]."""
    meta = json.loads((folder / "views.json").read_text())
    centre = np.array(position, float)
    out = []
    for v in meta["views"]:
        if v["elevation_deg"] > max_elevation or v.get("mask_score", 0) < min_score or v.get("mask_pixels", 0) < 150:
            continue
        image = cv2.imread(str(folder / "images" / v["image"]))
        mask = cv2.imread(str(folder / "masks" / (v["image"] + ".png")), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            continue
        mask = (mask > 127).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            continue
        mask = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        h, w = mask.shape
        if x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1:
            continue  # the mask runs out of the crop: it caught more than the object
        green = mask_quality(image, mask)
        if vegetation and green < 0.3:
            continue
        pb = v.get("prompt_box")
        if pb and vegetation:  # a mask much larger than the detector's box caught the surroundings
            bw, bh = pb[2] - pb[0], pb[3] - pb[1]
            if (x1 - x0) > 1.35 * bw + 6 or (y1 - y0) > 1.35 * bh + 6:
                continue
        fx, fy, cx, cy = v["K"]
        cam = np.array(v["R"]) @ (centre - np.array(v["C"]))
        if cam[2] <= 0:
            continue
        u, vv = fx * cam[0] / cam[2] + cx, fy * cam[1] / cam[2] + cy
        ppm = fx / cam[2]
        width_m, height_m = (x1 - x0) / ppm, (y1 - y0) / ppm
        anchor = [(u - x0) / (x1 - x0), (vv - y0) / (y1 - y0)]
        if foot_anchor:  # the position is not known well enough to project: stand the cut-out on the foot of its mask
            low = ys >= np.percentile(ys, 92)
            anchor = [float(np.median(xs[low]) - x0) / (x1 - x0), 1.0]
        if not (-0.6 < anchor[0] < 1.6 and 0.0 < anchor[1] < 1.8):
            continue  # the mask does not stand on the object's position
        rgba = np.dstack([image[y0:y1, x0:x1], cv2.erode(mask[y0:y1, x0:x1], np.ones((2, 2), np.uint8)) * 255])
        name = f"cut-{v['photo']}.png"
        out.append(dict(_rgba=rgba, file=name, photo=v["photo"], azimuth_deg=v["azimuth_deg"], elevation_deg=v["elevation_deg"], range_m=v["range_m"],
                        pixels_per_m=round(ppm, 1), width_m=round(width_m, 3), height_m=round(height_m, 3), anchor=[round(a, 3) for a in anchor],
                        mask_score=v.get("mask_score"), green_share=round(green, 2)))
    if limit and len(out) > limit:  # keep the sharpest per 30 degree sector first
        out.sort(key=lambda c: -c["pixels_per_m"])
        seen, kept = set(), []
        for c in out:
            s = int(c["azimuth_deg"] // 30)
            if s not in seen:
                kept.append(c)
                seen.add(s)
        for c in out:
            if len(kept) >= limit:
                break
            if not any(c is k for k in kept):
                kept.append(c)
        out = kept[:limit]
    for c in out:
        cv2.imwrite(str(target / c["file"]), c.pop("_rgba"), [cv2.IMWRITE_PNG_COMPRESSION, 7])
    return sorted(out, key=lambda c: c["azimuth_deg"]), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("spec")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--reason", default="Phase II object-centric reconstruction")
    opts = ap.parse_args()
    out = Path(opts.scene)
    assets = out / "assets"
    spec = json.loads(Path(opts.spec).read_text())
    scene = Scene(out / "scene.db")
    by_code = {e["code"]: e for e in scene.entities(corrected=False)}
    manifest_path = assets / "phase2.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"objects": {}}
    done = 0
    for item in spec:
        if opts.only and item["code"] not in opts.only:
            continue
        e = by_code.get(item["code"])
        if e is None:
            print(f"{item['code']}: no such entity, skipped")
            continue
        folder = Path(item["dir"]) if item.get("dir") else None
        target = assets / "p2" / item["code"]
        target.mkdir(parents=True, exist_ok=True)
        position = list(item.get("position") or e["position"])
        entry = dict(code=item["code"], status=item.get("status"), notes=item.get("notes", []), metrics=item.get("metrics", {}), clouds=[], cutouts=[],
                     replaces_global=bool(item.get("replaces_global")), keep_global=bool(item.get("keep_global")))
        version = scene.new_version(e["uuid"], item.get("reason") or opts.reason)
        top = 0.0
        clouds = []
        for c in item.get("clouds", []):  # a silhouette hull marks surface no photograph saw in magenta: that part is its own inferred layer
            if c["kind"].startswith("hull") and c.get("split_unseen", True):
                clouds += [dict(c, _part="seen"), dict(c, kind=c["kind"] + "_unseen", status="inferred", _part="unseen", note="bounded by silhouettes only; no photograph saw this surface")]
            else:
                clouds.append(c)
        for c in clouds:
            xyz, rgb = read_ply(c["ply"])
            if c.get("_part"):
                unseen = (rgb[:, 0] > 200) & (rgb[:, 1] < 80) & (rgb[:, 2] > 200)
                xyz, rgb = (xyz[unseen], rgb[unseen]) if c["_part"] == "unseen" else (xyz[~unseen], rgb[~unseen])
                if c["_part"] == "unseen":
                    rgb = np.full_like(rgb, 150)
            if len(xyz) == 0:
                continue
            if c.get("clip"):  # keep what lies inside the object's box; the rest belongs to the ground or to neighbours
                dx, dy, z0, z1 = c["clip"]
                inside = (np.abs(xyz[:, 0] - position[0]) <= dx / 2) & (np.abs(xyz[:, 1] - position[1]) <= dy / 2) & (xyz[:, 2] - position[2] >= z0) & (xyz[:, 2] - position[2] <= z1)
                xyz, rgb = xyz[inside], rgb[inside]
            if len(xyz) == 0:
                continue
            if c.get("colour"):
                rgb = np.tile(np.array(c["colour"], np.uint8), (len(xyz), 1))
            xyz, rgb, voxel = thin(xyz.astype(np.float64) - np.array(position), rgb)
            name = f"{c['kind']}.bin"
            pack(target / name, xyz.astype(np.float32), rgb)
            status = c.get("status", "captured")
            if status != "inferred":
                top = max(top, float(np.percentile(xyz[:, 2], 99.5)))
            rep = dict(kind=c["kind"], file=f"p2/{item['code']}/{name}", count=int(len(xyz)), status=status, point_size_m=c.get("point_size_m", 0.02))
            if c.get("default_visible") is False:
                rep["default_visible"] = False
            entry["clouds"].append(rep)
            scene.add_representation(e["uuid"], c["kind"], Path("assets") / rep["file"], {"count": rep["count"], "status": status, "source": str(c["ply"]),
                                                                                           "thinned_to_voxel_m": voxel, "note": c.get("note")}, version)
        views = None
        if folder and (folder / "views.json").exists():
            vegetation = e["category"] in ("lemon_tree", "plant", "shrub", "tree", "ground_vegetation")
            cuts, views = cutouts(folder, target, position, vegetation=vegetation, limit=item.get("max_cutouts", 8), foot_anchor=bool(item.get("foot_anchor"))) if item.get("cutouts") else ([], json.loads((folder / "views.json").read_text()))
            for c in cuts:
                c["file"] = f"p2/{item['code']}/{c['file']}"
                top = max(top, c["height_m"] * c["anchor"][1])
            entry["cutouts"] = cuts
            entry["view_azimuths_deg"] = [v["azimuth_deg"] for v in views["views"]]
            entry["metrics"] = {"Photographs with a mask": len(views["views"]), "Directions covered": f"{views.get('azimuth_coverage_deg', 0):.0f}° of 360°",
                                "Largest unseen sector": f"{views.get('largest_unseen_sector_deg', 360):.0f}°",
                                "Best resolution": f"{max((v['pixels_per_m'] for v in views['views']), default=0):.0f} px/m", **entry["metrics"]}
            scene.add_representation(e["uuid"], "views", str(folder / "views.json"), {"views": len(views["views"]), "segmenter": views.get("segmenter"),
                                                                                        "photographs": [v["photo"] for v in views["views"]]}, version)
            if cuts:
                scene.add_representation(e["uuid"], "cutouts", Path("assets/p2") / item["code"], {"count": len(cuts), "photographs": [c["photo"] for c in cuts],
                                                                                                   "note": "the object's own pixels from each photograph; flat, shown from the nearest captured direction"}, version)
        for key in ("sheet", "compare", "orbit"):
            src = Path(item[key]) if item.get(key) else None
            if src and src.exists():
                shutil.copyfile(src, target / f"{key}.jpg")
                entry[key] = f"p2/{item['code']}/{key}.jpg"
        attrs = dict(e["attrs"] or {})
        attrs["phase2"] = {"views": len(views["views"]) if views else 0, **(item.get("attrs") or {}), "version": version,
                           "representations": [c["kind"] for c in entry["clouds"]] + (["cutouts"] if entry["cutouts"] else [])}
        if top > 0:
            attrs["height_m"] = round(top, 2)
            attrs["height_basis"] = "top of the object's own Phase II representation"
        fields = dict(attrs=attrs)
        if item.get("position"):
            fields["position"] = position
        if item.get("maturity"):
            fields["maturity"] = item["maturity"]
        if item.get("reconstruction_confidence") is not None:
            fields["reconstruction_confidence"] = item["reconstruction_confidence"]
        if item.get("needs_capture") is not None:
            fields["needs_capture"] = int(item["needs_capture"])
        scene.update_entity(e["uuid"], **fields)
        manifest["objects"][e["uuid"]] = entry
        done += 1
    scene.db.commit()
    manifest["counts"] = dict(objects=len(manifest["objects"]),
                              with_object_geometry=sum(1 for o in manifest["objects"].values() if any(c["kind"] != "global_segment" for c in o["clouds"])),
                              with_cutouts=sum(1 for o in manifest["objects"].values() if o["cutouts"]))
    manifest_path.write_text(json.dumps(manifest))
    print(f"{done} objects written; manifest counts {manifest['counts']}")


if __name__ == "__main__":
    main()
