"""Build offline Blender review bundles from Flint material exports and saved renders."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED


def pack(spec, base, output):
    from PIL import Image
    from .hidden_back import Scene, image, truth

    if output.exists():
        raise ValueError("Choose a new comparison directory")
    candidates, views = spec["candidates"], spec["views"]
    if not candidates or not views:
        raise ValueError("A comparison needs candidates and saved views")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        hashes = {}

        def receipt(path):
            name = path.relative_to(stage).as_posix()
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            return name

        def copy(path, name):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / path, target)
            return receipt(target)

        run = dict(
            format="flint.review.v1",
            title=spec["title"],
            metric=spec["metric"],
            inputs={},
            candidates=[],
            views=[],
            sha256=hashes,
        )
        for i, (label, path) in enumerate(spec["inputs"].items()):
            src = base / path
            prefix = f"inputs/{i:03d}-{src.name}"
            if src.is_dir():
                for entry in sorted(src.rglob("*")):
                    if entry.is_file():
                        copy(entry, prefix + "/" + entry.relative_to(src).as_posix())
                run["inputs"][label] = prefix
            else:
                run["inputs"][label] = copy(path, prefix)
        for i, (label, item) in enumerate(candidates.items()):
            folder = f"candidates/{i:03d}"
            asset = copy(item["asset"], folder + "/asset.glb")
            if item.get("sha256") and hashes[asset] != item["sha256"]:
                raise ValueError(f"Candidate differs from scored asset: {label}")
            scene = Scene.read(stage / asset)
            size = int(item["atlas_size"])
            if size < 1 or size > 4096 or not math.isfinite(item["score"]):
                raise ValueError(
                    "Expected a finite score and atlas size between 1 and 4096"
                )
            color, finish = truth(scene, size)
            for name, field in (("color", color), ("finish", finish)):
                image(field[:, :3], size).save(stage / folder / (name + ".png"))
            run["candidates"].append(
                dict(
                    name=label,
                    label=item.get("label", label),
                    asset=asset,
                    score=item["score"],
                    color=receipt(stage / folder / "color.png"),
                    finish=receipt(stage / folder / "finish.png"),
                )
            )
        for i, view in enumerate(views):
            prefix = f"views/{i:03d}"
            if set(view["renders"]) != set(candidates):
                raise ValueError(
                    "Each saved view must include exactly the same candidate names"
                )
            dimensions = set()
            for path in [view["reference"], *view["renders"].values()]:
                with Image.open(base / path) as im:
                    if im.format != "PNG":
                        raise ValueError("Saved comparison frames must be PNG")
                    dimensions.add(im.size)
                    im.verify()
            if len(dimensions) != 1:
                raise ValueError(
                    "Reference and candidate frames must have the same dimensions"
                )
            if not view.get("camera"):
                raise ValueError("Each saved view needs its camera settings")
            run["views"].append(
                dict(
                    name=view["name"],
                    camera=view["camera"],
                    reference=copy(view["reference"], prefix + "/reference.png"),
                    renders={
                        name: copy(view["renders"][name], prefix + f"/{j:03d}.png")
                        for j, name in enumerate(candidates)
                    },
                )
            )
        (stage / "review.json").write_text(json.dumps(run, indent=2))
        stage.rename(output)


def orb_spec(args):
    report = json.loads((args.scores / "report.json").read_text())
    source = report["source"]
    scene = source["scene"]
    data = args.dataset / "blender_LDR"
    scores = report["mean_novel_rendered_foreground_mae"]
    inputs = {
        "scores": args.scores / "report.json",
        "anchor mesh": args.prepared / "mesh.glb",
        "anchor camera table": data / scene / "transforms_test.json",
        "reserved camera table": data / scene / "transforms_novel.json",
    }
    for prepared in [args.prepared, *args.observation]:
        meta = json.loads((prepared / "source.json").read_text())
        if meta["scene"] != scene:
            raise ValueError("Observation and scored scene differ")
        name = meta["frame"]
        inputs[f"photo {name}"] = data / scene / "test" / (name + ".png")
        inputs[f"mask {name}"] = data / scene / "test_mask" / (name + ".png")
        inputs[f"registered observation {prepared.name}"] = prepared
    candidates = {}
    for arg in args.candidate:
        name, sep, path = arg.partition("=")
        if not sep or name not in scores or name in candidates:
            raise ValueError("Specify a unique scored method as METHOD=GLB")
        candidates[name] = dict(
            asset=Path(path),
            score=scores[name],
            atlas_size=source["atlas_size"],
            sha256=report.get("asset_sha256", {}).get(name),
        )
    for arg in args.label:
        name, sep, label = arg.partition("=")
        if not sep or name not in candidates or not label.strip():
            raise ValueError("A display label needs a selected METHOD=LABEL")
        candidates[name]["label"] = label.strip()
    anchor_table = json.loads(inputs["anchor camera table"].read_text())
    cameras = {
        (scene, Path(r["file_path"]).name): (
            r["transform_matrix"],
            anchor_table["camera_angle_x"],
        )
        for r in anchor_table["frames"]
    }
    novel_table = json.loads(inputs["reserved camera table"].read_text())
    cameras.update(
        {
            (r["scene_name"], Path(r["file_path"]).name): (
                r["transform_matrix"],
                r["camera_angle_x"],
            )
            for r in novel_table["frames"]
        }
    )
    views = []
    for row in report["views"]:
        target, name = row["scene"], row["frame"]
        prefix = args.scores / (target + "-" + name)
        reference = Path(str(prefix) + "-photo.png")
        if not reference.is_file():
            continue
        transform, fov = cameras[target, name]
        inputs["light probe " + target + "/" + name] = (
            args.dataset / "ground_truth" / target / "env_map" / (name + ".exr")
        )
        views.append(
            dict(
                name=target + "/" + name,
                reference=reference,
                camera=dict(
                    blender_camera_to_world=transform, horizontal_fov_radians=fov
                ),
                renders={
                    c: Path(str(prefix) + "-" + c.replace("/", "-") + ".png")
                    for c in candidates
                },
            )
        )
    return dict(
        title=scene + " material comparison",
        metric="Mean reserved foreground RGB MAE (lower is better)",
        inputs=inputs,
        candidates=candidates,
        views=views,
    )


def main(argv):
    parser = argparse.ArgumentParser(
        prog="flint picture-world blender-review", description=__doc__
    )
    commands = parser.add_subparsers(dest="action", required=True)
    addon = commands.add_parser(
        "addon", help="Package the Blender sidebar for installation"
    )
    addon.add_argument("output", type=Path)
    generic = commands.add_parser("pack", help="Package an explicit comparison JSON")
    generic.add_argument("spec", type=Path)
    generic.add_argument("output", type=Path)
    orb = commands.add_parser(
        "orb", help="Package saved Stanford-ORB scores and renders"
    )
    for key in ("dataset", "prepared", "scores", "output"):
        orb.add_argument(key, type=Path)
    orb.add_argument(
        "--candidate", action="append", required=True, metavar="METHOD=GLB"
    )
    orb.add_argument("--label", action="append", default=[], metavar="METHOD=LABEL")
    orb.add_argument("--observation", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    if args.action == "addon":
        folder = Path(__file__).resolve().parents[1] / "flint_blender_review"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.output, "x", ZIP_DEFLATED) as archive:
            for p in sorted(folder.glob("*.py")):
                archive.write(p, p.name)
            archive.write(folder / "blender_manifest.toml", "blender_manifest.toml")
            archive.write(folder.parents[1] / "LICENSE", "LICENSE")
    elif args.action == "orb":
        pack(orb_spec(args), Path.cwd(), args.output)
    else:
        pack(json.loads(args.spec.read_text()), args.spec.resolve().parent, args.output)
    print(args.output)
    return 0
