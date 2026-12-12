"""Recover editable placements from annotated image contacts and calibrated support planes."""
import json
import math
from pathlib import Path
import shutil
import tempfile

from . import GALLERY, planner
from .jobs import run_json, write_json
from .review_render import browser, load, mask, open_plate, screenshot, set_camera, projected_box


def manifest(scene, space):
    seed = json.loads((scene / "project.json").read_text())
    if space == "stall":
        return seed
    if space != "market":
        raise ValueError("Unknown room coordinate space")
    module = (GALLERY / "market.js").as_uri()
    script = f"import {{marketProject}} from '{module}';import fs from 'node:fs';console.log(JSON.stringify(marketProject(JSON.parse(fs.readFileSync(0)))));"
    return run_json(
        ["node", "--experimental-default-type=module", "--input-type=module", "-e", script], seed
    )


def checked_box(box, w, h):
    if len(box) != 4 or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
        raise ValueError("Object bounds must be in source-image pixels")
    return box


def box_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def reconstruct(args):
    from PIL import Image

    evidence = json.loads(args.evidence.read_text())
    scene = args.project.resolve()
    project = manifest(scene, evidence["space"])
    assets = {a["id"]: a for a in project["assets"]}
    supports = {s["id"]: s for s in project["surfaces"]}
    layout = dict(
        project=project["id"],
        version=3 if project.get("stalls") else 2,
        placements=[
            dict(surface="counter", **p) if "surface" not in p else dict(p)
            for p in project["placements"]
        ],
    )
    poses = {p["id"]: p for p in layout["placements"]}
    image_path = args.evidence.parent / evidence["image"]
    with Image.open(image_path) as image:
        clean = image.convert("RGB")
    w, h = clean.size
    if max(w, h) > 4096:
        raise ValueError("Use a source image up to 4096 px")
    if not evidence["objects"] or not 0 < evidence["minimumBoxIoU"] <= 1:
        raise ValueError("Supply at least one object and a positive box overlap threshold")
    out = args.out
    if out.exists():
        raise ValueError("Choose a new reconstruction directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, browser(scene) as (c, url):
        stage = Path(tmp) / "room"
        stage.mkdir()
        open_plate(c, url, project["environment"]["desktop"]["page"], w, h)
        set_camera(c, evidence["camera"])

        if evidence.get("cleanPlate"):
            with Image.open(args.evidence.parent / evidence["cleanPlate"]) as plate:
                donor = plate.convert("RGB")
            if donor.size != clean.size:
                raise ValueError("The clean plate must match the source dimensions")
        else:
            donor = screenshot(c)
        seen = set()
        records = []
        for o in evidence["objects"]:
            pid = o["id"]
            if pid in seen:
                raise ValueError("Duplicate evidence ID")
            seen.add(pid)
            box = checked_box(o["boundsPx"], w, h)
            if not mask(clean.crop(box), donor.crop(box)).getbbox():
                raise ValueError(f"The source and clean plate are identical at {pid}")
            x, y = o["contactPx"]
            if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                raise ValueError("Contact is outside its prop bounds")
            if not o["materials"] or not o["observed"] or not o["inferred"]:
                raise ValueError("Describe materials and visible and inferred surfaces")
            asset = assets[o["asset"]]
            plane = supports[o["support"]]
            ray = c.evaluate(f"Array.from(v.rayAt({x/w},{y/h}))")
            if abs(ray[4]) < 1e-7:
                raise ValueError("Contact ray is parallel to the support")
            t = (plane["y"] - ray[1]) / ray[4]
            if t <= 0:
                raise ValueError("Support intersection is behind the camera")
            pos = [round(ray[k] + ray[k + 3] * t, 6) for k in range(3)]
            pose = dict(
                id=pid,
                asset=asset["id"],
                physics="static",
                surface=plane["id"],
                position=pos,
                yaw=o.get("yaw", 0),
            )
            poses[pid] = pose
            dims = load(c, scene / asset["mesh"], pos, pid)
            angle = pose["yaw"] * math.pi / 360
            c.evaluate(f"subject.setOrientation(0,{math.sin(angle)},0,{math.cos(angle)});tick()")
            predicted = projected_box(c, w, h, pose["yaw"])
            c.evaluate("subject.remove();tick()")
            fit = box_iou(box, predicted)
            if fit < evidence["minimumBoxIoU"]:
                raise ValueError(f"{pid} bounds IoU {fit:.3f} is below the specified minimum")
            records.append(
                dict(
                    **o,
                    position=pos,
                    dimensionsMetres=dims,
                    predictedBoundsPx=predicted,
                    boxIoU=round(fit, 5),
                )
            )
        for o in records:
            bounds = tuple(o["boundsPx"])
            clean.paste(donor.crop(bounds), bounds)
        clean.save(stage / "clean.webp", lossless=True)
        layout["placements"] = list(poses.values())
        checked = planner(project=project, layout=layout, validate=True)
        for o in records:
            pose = poses[o["id"]]
            load(c, scene / assets[pose["asset"]]["mesh"], pose["position"], pose["id"])
            a = pose["yaw"] * math.pi / 360
            c.evaluate(f"subject.setOrientation(0,{math.sin(a)},0,{math.cos(a)});tick()")
        screenshot(c).save(stage / "reconstruction.webp", lossless=True)
        shutil.copyfile(image_path, stage / ("source" + image_path.suffix))
        write_json(stage / "layout.json", checked)
        write_json(
            stage / "evidence.json",
            dict(
                **{
                    k: v for k, v in evidence.items() if k not in ("objects", "image", "cleanPlate")
                },
                image="source" + image_path.suffix,
                cleanPlate="clean.webp",
                objects=records,
                viewport=[w, h],
            ),
        )
        stage.rename(out)


def add_command(subs):
    p = subs.add_parser(
        "reconstruct", help="Place photo-annotated objects against measured supports"
    )
    p.add_argument("--project", type=Path, default=GALLERY)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=reconstruct)
