"""Score a frozen furnishing layout from a second, independently annotated camera."""
import json
import math
from pathlib import Path
from . import GALLERY, planner
from .evidence import manifest, checked_box, box_iou
from .jobs import write_json
from .review_render import browser, open_plate, set_camera, load, projected_box


def measure(args):
    from PIL import Image, ImageDraw

    data = json.loads(args.annotations.read_text())
    source = json.loads(args.source.read_text())
    if data["camera"]["eye"] == source["camera"]["eye"]:
        raise ValueError("Use a second camera position for held-out evaluation")
    project = manifest(args.project, source["space"])
    layout = planner(project=project, layout=json.loads(args.layout.read_text()), validate=True)
    poses = {p["id"]: p for p in layout["placements"]}
    meshes = {a["id"]: a["mesh"] for a in project["assets"]}
    ids = [o["id"] for o in data["objects"]]
    if (
        not ids
        or sorted(ids) != sorted(o["id"] for o in source["objects"])
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Annotate each source object once in the second view")
    if not (0 < data["minIoU"] <= 1 and 0 < data["maxCentreErrorPx"] < math.inf):
        raise ValueError("Invalid holdout thresholds")

    def score_view(c, url, marks, image_path):
        with Image.open(image_path) as image:
            annotated = image.convert("RGB")
        w, h = annotated.size
        draw = ImageDraw.Draw(annotated)
        rows = []
        open_plate(c, url, project["environment"]["desktop"]["page"], w, h)
        set_camera(c, marks["camera"])
        for obj in marks["objects"]:
            pose = poses[obj["id"]]
            observed = checked_box(obj["boundsPx"], w, h)
            load(c, args.project / meshes[pose["asset"]], pose["position"])
            predicted = projected_box(c, w, h, pose["yaw"])
            c.evaluate("subject.remove();tick()")
            dx, dy = [
                (predicted[k] + predicted[k + 2] - observed[k] - observed[k + 2]) / 2
                for k in (0, 1)
            ]
            error = math.hypot(dx, dy)
            fit = box_iou(observed, predicted)
            rows.append(
                dict(
                    id=pose["id"],
                    observed=observed,
                    predicted=predicted,
                    offsetPx=[dx, dy],
                    centreErrorPx=round(error, 2),
                    boxIoU=round(fit, 4),
                )
            )
            if marks is data:
                rows[-1]["passed"] = error <= data["maxCentreErrorPx"] and fit >= data["minIoU"]
            draw.rectangle(observed, outline="#ffe78c", width=2)
            draw.rectangle(predicted, outline="#50e1cd", width=1)
        return rows, annotated

    with browser(args.project) as (c, url):
        rows, annotated = score_view(c, url, data, args.annotations.parent / data["image"])
        front, front_image = score_view(c, url, source, args.source.parent / source["image"])
    args.out.mkdir(parents=True, exist_ok=False)
    annotated.save(args.out / "overlay.webp", lossless=True)
    front_image.save(args.out / "front.webp", lossless=True)
    report = dict(
        passed=all(r["passed"] for r in rows),
        objects=rows,
        camera=data["camera"],
        sourceImage=source["image"],
        holdoutImage=data["image"],
        origin=data.get("origin"),
        sourceView=front,
        sourceMinIoU=source["minimumBoxIoU"],
        maxCentreErrorPx=data["maxCentreErrorPx"],
        minIoU=data["minIoU"],
    )
    write_json(args.out / "report.json", report)
    return report


def add_command(subs):
    p = subs.add_parser("holdout", help="Check an existing layout from a second annotated camera")
    p.add_argument("--project", type=Path, default=GALLERY)
    p.add_argument("--layout", required=True, type=Path)
    p.add_argument("--source", required=True, type=Path, help="Original placement annotations")
    p.add_argument(
        "--annotations", required=True, type=Path, help="Independent second-view observations"
    )
    p.add_argument("--out", required=True, type=Path)

    def run(args):
        report = measure(args)
        if not report["passed"]:
            raise ValueError("Held-out camera check failed. See " + str(args.out / "report.json"))

    p.set_defaults(run=run)
