"""Per-part visual acceptance and a bounded missing-face repair on matching topology."""
import fcntl
import json
import math
from pathlib import Path
import subprocess
import tempfile
from acvd.scene import Scene
from flint_cli import (
    ROOT,
    _collect_transitive_flint_deps,
    _compile_mojo_incremental,
    _resolve_mojo_env,
)
from . import GALLERY
from .jobs import write_json
from .review import lighting, sha
from .review_render import browser, open_plate, frames


def native_scores(actual, reference, regions):
    entry = Path(__file__).with_name("part_scores.mojo")
    binary = ROOT / "build/flint-furnish-part-scores"
    binary.parent.mkdir(exist_ok=True)
    compiler, env = _resolve_mojo_env(ROOT)
    with binary.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        newest = max(p.stat().st_mtime for p in _collect_transitive_flint_deps(entry, ROOT / "src"))
        ok, _, error, _ = _compile_mojo_incremental(compiler, entry, binary, "-O3", env, newest, 0)
        if not ok:
            raise ValueError(error)
    with tempfile.TemporaryDirectory() as tmp:
        a, b = [Path(tmp) / k for k in ("actual", "reference")]
        a.write_bytes(actual.tobytes())
        b.write_bytes(reference.tobytes())
        args = [str(n) for r in regions for n in [r["name"], *r["box"]]]
        return json.loads(
            subprocess.check_output([binary, a, b, *map(str, actual.size), *args], env=env)
        )


def inspect(candidate, regions_path, project, baseline, out):
    regions = json.loads(regions_path.read_text())
    identity = json.loads((baseline / "identity.json").read_text())
    brief = identity["brief"]
    view = regions["view"]
    if view not in brief["views"]:
        raise ValueError("Choose a region view present in the reference")
    reference = baseline / (view + ".png")
    mask_path = baseline / (view + "-mask.png")
    manifest = json.loads((project / "project.json").read_text())
    page = manifest["environment"]["desktop"]["page"]
    for path in (reference, mask_path):
        if sha(path) != identity["files"][path.name]:
            raise ValueError("Reference checksum mismatch")
    if sha(project / page) != identity["plateSha256"] or manifest["light"] != identity["light"]:
        raise ValueError("Reference plate or light changed")
    with browser(project) as (c, url):
        open_plate(c, url, page, *identity["viewport"])
        lighting(c, manifest, brief)
        _, images = frames(c, {**brief, "views": {view: brief["views"][view]}}, candidate)
    return score_parts(*images[view], regions, baseline, candidate, out)


def score_parts(frame, silhouette, regions, baseline, candidate, out):
    from PIL import Image, ImageChops, ImageDraw

    view = regions["view"]
    ref = Image.open(baseline / (view + ".png")).convert("RGB")
    mask_path = baseline / (view + "-mask.png")
    boxes = regions["regions"]
    if not boxes or len({r["name"] for r in boxes}) != len(boxes):
        raise ValueError("Use unique named regions")
    for r in boxes:
        x, y, right, bottom = r["box"]
        if not (
            all(type(v) is int for v in r["box"])
            and 0 <= x < right <= ref.width
            and 0 <= y < bottom <= ref.height
            and 0 <= r["maxChangedFraction"] <= 1
            and 0 <= r.get("minimumIoUPct", 96) <= 100
        ):
            raise ValueError("Invalid image region")
    if not 0 <= regions["channelTolerance"] <= 255:
        raise ValueError("Invalid channel tolerance")
    native = native_scores(silhouette, Image.open(mask_path).convert("L"), boxes)
    bands = ImageChops.difference(ref, frame).split()
    changed = ImageChops.lighter(bands[0], ImageChops.lighter(bands[1], bands[2])).point(
        lambda v: 255 if v > regions["channelTolerance"] else 0
    )
    highlighted = frame.copy()
    highlighted.paste((255, 65, 70), mask=changed)
    rows = []
    for r, s in zip(boxes, native["parts"]):
        roi = changed.crop(r["box"])
        count = roi.histogram()[255]
        fraction = count / (roi.width * roi.height)
        passed = fraction <= r["maxChangedFraction"] and s["iou_pct"] >= r.get("minimumIoUPct", 96)
        rows.append(
            dict(
                **r,
                changedPixels=count,
                changedFraction=round(fraction, 6),
                silhouetteIoUPct=s["iou_pct"],
                passed=passed,
            )
        )
        ImageDraw.Draw(highlighted).rectangle(r["box"], outline="#64d6ab" if passed else "#ffdf66")
    out.mkdir(parents=True, exist_ok=False)
    silhouette.save(out / "mask.png")
    frame.save(out / "candidate.png")
    highlighted.save(out / "difference.png")
    result = dict(
        passed=all(r["passed"] for r in rows),
        view=view,
        meshSha256=sha(candidate),
        regions=rows,
        globalIoUPct=native["iou_pct"],
    )
    write_json(out / "report.json", result)
    return result


def rail_faces(scene, slot):
    primitives = [
        p
        for m in scene.doc["meshes"]
        for p in m["primitives"]
        if scene.doc["materials"][p["material"]].get("name") == "brass"
    ]
    if len(primitives) != 1 or slot not in range(6):
        raise ValueError("Expected the six-rail Fern lantern mesh")
    p = primitives[0]
    positions = scene.rows(p["attributes"]["POSITION"])
    values = [v[0] for v in scene.rows(p["indices"])]
    centre = (0.132 * math.cos(slot * math.pi / 3), 0.132 * math.sin(slot * math.pi / 3))
    rail, rest = [], []
    for i in range(0, len(values), 3):
        tri = values[i : i + 3]
        inside = all(
            0.074 <= positions[j][1] <= 0.412
            and math.hypot(positions[j][0] - centre[0], positions[j][2] - centre[1]) < 0.013
            for j in tri
        )
        (rail if inside else rest).extend(tri)
    return p, values, rail, rest


def set_indices(scene, primitive, values):
    original = scene.doc["accessors"][primitive["indices"]]
    primitive["indices"] = scene.append([(v,) for v in values], original["componentType"], "SCALAR")


def demo_defect(source, out):
    scene = Scene.read(source)
    p, _, rail, rest = rail_faces(scene, 1)
    if not rail:
        raise ValueError("Reference rail is absent")
    set_indices(scene, p, rest)
    out.write_bytes(scene.encode())


def restore_rail(source, candidate, out):
    ref = Scene.read(source)
    obj = Scene.read(candidate)
    rp, full, rail, rest = rail_faces(ref, 1)
    cp, current, remaining, _ = rail_faces(obj, 1)
    if (
        remaining
        or current != rest
        or not rail
        or rp["attributes"].keys() != cp["attributes"].keys()
    ):
        raise ValueError(
            "The candidate must be missing only the selected rail from its brass index list"
        )
    for attr in rp["attributes"]:
        if ref.rows(rp["attributes"][attr]) != obj.rows(cp["attributes"][attr]):
            raise ValueError("Brass vertex data differs from the approved mesh")
    set_indices(obj, cp, full)
    out.write_bytes(obj.encode())
    return len(rail) // 3


def repair(args):
    if args.out.exists():
        raise ValueError("Choose a new proposal directory")
    identity = json.loads((args.reference / "identity.json").read_text())
    if sha(args.source) != identity["meshSha256"]:
        raise ValueError("Repair donor differs from the approved reference")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "proposal"
        stage.mkdir()
        failed = inspect(
            args.candidate, args.regions, args.project, args.reference, stage / "before"
        )
        if [r["name"] for r in failed["regions"] if not r["passed"]] != ["cage"]:
            raise ValueError("This repair requires one isolated cage failure")
        triangles = restore_rail(args.source, args.candidate, stage / "repaired.glb")
        check = inspect(
            stage / "repaired.glb", args.regions, args.project, args.reference, stage / "after"
        )
        if not check["passed"]:
            raise ValueError("Restored rail failed visual acceptance")
        write_json(
            stage / "proposal.json",
            dict(
                operation="restore-rail",
                rail=1,
                material="brass",
                triangles=triangles,
                inputSha256=sha(args.candidate),
                outputSha256=sha(stage / "repaired.glb"),
                passed=True,
            ),
        )
        stage.rename(args.out)


def add_commands(subs):
    for action, help_text in (
        ("parts", "Score named image regions against the approved prop"),
        ("repair", "Restore the Fern lantern rail and verify the proposed mesh"),
    ):
        p = subs.add_parser(action, help=help_text)
        p.add_argument("--candidate", required=True, type=Path)
        p.add_argument("--project", default=GALLERY, type=Path)
        p.add_argument("--reference", default=GALLERY / "review/approved", type=Path)
        p.add_argument("--regions", default=GALLERY / "review/regions.json", type=Path)
        p.add_argument("--out", required=True, type=Path)
        if action == "repair":
            p.add_argument("--source", default=GALLERY / "assets/lantern.glb", type=Path)
            p.set_defaults(run=repair)
        else:

            def run(args):
                result = inspect(
                    args.candidate, args.regions, args.project, args.reference, args.out
                )
                if not result["passed"]:
                    raise ValueError(
                        "Per-part acceptance failed; see " + str(args.out / "report.json")
                    )

            p.set_defaults(run=run)
