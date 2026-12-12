"""Generate and review individually replaceable picture-world assets."""

import argparse
import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from acvd.scene import Scene, surface, write_off
from acvd.workflows import envelope, kernel
from PIL import Image, ImageChops

from . import interpreter
from .native import run


def absolute(path):
    return Path(path).expanduser().resolve()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def photo_signature(path):
    # Identical pixels can appear in files with different metadata or compression.
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(f"RGB {rgb.width} {rgb.height}\n".encode())
        digest.update(rgb.tobytes())
        return digest.hexdigest()


def masked_input(photo, mask, dest):
    with Image.open(photo) as image, Image.open(mask) as selection:
        image = image.convert("RGBA")
        if image.size != selection.size:
            raise ValueError("photo and selection dimensions differ")
        alpha = (
            selection.getchannel("A")
            if selection.mode == "RGBA" and selection.getextrema()[3][0] < 255
            else selection.convert("L")
        )
        alpha = ImageChops.multiply(image.getchannel("A"), alpha)
        if not alpha.getbbox():
            raise ValueError("the selection contains no foreground")
        image.putalpha(alpha)
        image.save(dest)


def generate(a, work):
    rgba = work / "input.png"
    masked_input(a.photo, a.mask, rgba)
    asset = work / "asset.glb"
    if a.provider == "sam3d":
        weights = a.weights or a.repo / "checkpoints/hf/pipeline.yaml"
        if not weights.is_file():
            raise ValueError("supply the SAM checkpoint pipeline.yaml with --weights")
    else:
        weights = a.weights or "stabilityai/stable-fast-3d"
    script = Path(__file__).with_name("generate.py")
    subprocess.run(
        [a.python, script, a.provider, a.repo, weights, rgba, asset],
        cwd=a.repo,
        check=True,
    )
    scene = Scene.read(asset)
    primitives = [p for m in scene.doc["meshes"] for p in m["primitives"]]
    if not primitives:
        raise ValueError("generator returned an empty mesh")
    for prim in primitives:
        points, indices = scene.triangles(prim)
        if (
            not indices
            or len(indices) % 3
            or min(indices) < 0
            or max(indices) >= len(points)
        ):
            raise ValueError("generator returned invalid triangle indices")
        if a.provider == "sf3d":
            materials = scene.doc.get("materials", [])
            idx = prim.get("material", -1)
            info = (
                materials[idx]
                .get("pbrMetallicRoughness", {})
                .get("baseColorTexture", {})
                if 0 <= idx < len(materials)
                else {}
            )
            channel = info.get("texCoord", 0)
            if "index" not in info or f"TEXCOORD_{channel}" not in prim["attributes"]:
                raise ValueError(
                    "expected SF3D to bind a base-color texture and UV channel to each surface"
                )
            texture = scene.entry("textures", info["index"])
            scene.entry("images", texture["source"])
    return {
        "provider": a.provider,
        "asset": "asset.glb",
        "masked_sha256": checksum(rgba),
        "photo_sha256": checksum(a.photo),
        "photo_pixels_sha256": photo_signature(a.photo),
    }


def views(path):
    data = json.loads(path.read_text())
    rows = []
    for row in data["views"]:
        photo = (path.parent / row["image"]).resolve(strict=True)
        eye, target, fov = row["eye"], row["target"], row["fov_y"]
        if (
            len(eye) != 3
            or len(target) != 3
            or not all(map(math.isfinite, [*eye, *target, fov]))
            or math.dist(eye, target) < 1e-6
            or not 15 <= fov <= 120
        ):
            raise ValueError("invalid Y-up camera or vertical field of view")
        with Image.open(photo) as im:
            if not 1 <= max(im.size) <= 4096:
                raise ValueError(
                    "review images must fit within 4096 pixels on each side"
                )
            rows.append((photo, im.size, eye, target, fov))
    if not rows or len({photo_signature(row[0]) for row in rows}) != len(rows):
        raise ValueError("supply distinct held-out references")
    return rows


def review(assets, manifest, work, excluded=()):
    cameras = views(manifest)
    if any(
        photo_signature(row[0]) in excluded or checksum(row[0]) in excluded
        for row in cameras
    ):
        raise ValueError(
            "a reference image was also used to generate or train the candidate"
        )
    results = []
    for n, asset in enumerate(assets):
        folder = work / f"candidate-{n}"
        folder.mkdir()
        scores = []
        for i, (photo, size, eye, target, fov) in enumerate(cameras):
            capture = folder / f"view-{i}.png"
            run(
                "camera",
                "mesh" if asset.suffix.lower() == ".glb" else "cloud",
                asset,
                capture,
                *size,
                *eye,
                *target,
                fov,
            )
            with Image.open(photo) as ref, Image.open(capture) as pred:
                (folder / "ref.rgb").write_bytes(ref.convert("RGB").tobytes())
                (folder / "pred.rgb").write_bytes(pred.convert("RGB").tobytes())
            kernel(
                "flip",
                folder / "ref.rgb",
                folder / "flip.json",
                folder / "pred.rgb",
                *size,
                67,
                folder / "heat.rgb",
            )
            score = json.loads((folder / "flip.json").read_text())["mean"]
            Image.frombytes("RGB", size, (folder / "heat.rgb").read_bytes()).save(
                folder / f"error-{i}.png"
            )
            scores.append(
                {
                    "image": str(photo),
                    "capture": capture.name,
                    "mean_flip": score,
                    "eye": eye,
                    "target": target,
                    "fov_y": fov,
                    "size": size,
                    "heatmap": f"error-{i}.png",
                }
            )
        for name in ("ref.rgb", "pred.rgb", "heat.rgb", "flip.json"):
            (folder / name).unlink()
        results.append(
            {
                "asset": asset.name,
                "sha256": checksum(asset),
                "folder": folder.name,
                "views": scores,
                "metric": "LDR-FLIP",
                "pixels_per_degree": 67,
                "worst_flip": max(v["mean_flip"] for v in scores),
            }
        )
    return results


def lowpoly(a, work):
    scene, _, points, indices = surface(a.source, None, 0)
    if scene and (
        len(scene.doc["meshes"][0]["primitives"]) != 1 or scene.doc.get("skins")
    ):
        raise ValueError("export a single static prop primitive for topology review")
    if a.candidate:
        _, _, verts, tris = surface(a.candidate, None, 0)
    else:
        if not a.repo:
            raise ValueError("supply --repo or --candidate")
        input_obj = work / "source.obj"
        with input_obj.open("w") as f:
            for v in points:
                print("v", *v, file=f)
            for i in range(0, len(indices), 3):
                print("f", *(j + 1 for j in indices[i : i + 3]), file=f)
        samples = work / "source.npy"
        frame = work / "sample-frame.json"
        subprocess.run(
            [
                a.python,
                Path(__file__).with_name("mesh_samples.py"),
                input_obj,
                samples,
                frame,
            ],
            check=True,
        )
        subprocess.run(
            [
                a.python,
                "main.py",
                "--input_path",
                samples,
                "--input_type",
                "pc_normal",
                "--out_dir",
                work / "inference",
            ],
            cwd=a.repo,
            check=True,
        )
        files = list((work / "inference").rglob("*_gen.obj"))
        if len(files) != 1:
            raise ValueError("expected a single generated OBJ")
        _, _, verts, tris = surface(files[0], None, 0)
        transform = json.loads(frame.read_text())
        verts = [
            tuple(v[i] * transform["scale"] + transform["center"][i] for i in range(3))
            for v in verts
        ]
    if len(tris) // 3 > 1600:
        raise ValueError("candidate exceeds MeshAnything V2's 1600-face limit")
    write_off(work / "source.off", points, indices)
    write_off(work / "candidate.off", verts, tris)
    coverage = envelope(
        work / "source.off", work / "candidate.off", a.tolerance, 10, work
    )
    candidate = Scene.empty()
    candidate.add_mesh("low-poly", verts, tris)
    if scene:
        # Use the original node hierarchy so calibrated cameras see the same placement.
        placement_keys = {
            "name",
            "matrix",
            "translation",
            "rotation",
            "scale",
            "mesh",
            "children",
        }
        candidate.doc["nodes"] = [
            {k: v for k, v in n.items() if k in placement_keys}
            for n in scene.doc["nodes"]
        ]
        candidate.doc["scenes"] = copy.deepcopy(scene.doc["scenes"])
        candidate.doc["scene"] = scene.doc.get("scene", 0)
    asset = work / "candidate.glb"
    asset.write_bytes(candidate.encode())
    scores = review([asset], a.views, work)
    return {
        "triangles": len(tris) // 3,
        "coverage": coverage,
        "cameras": scores,
        "accepted": coverage["ok"] and scores[0]["worst_flip"] <= a.max_flip,
    }


def splat(a, work):
    field = a.cloud
    excluded = set()
    if not field:
        if not a.repo or not a.dataset:
            raise ValueError("supply --cloud or a training --repo and --dataset")
        if not (a.dataset / "sparse/0").is_dir():
            raise ValueError("expected a calibrated COLMAP dataset with sparse/0")
        photos = [
            p
            for p in (a.dataset / "images").rglob("*")
            if p.is_file() and p.suffix.lower() in Image.registered_extensions()
        ]
        if not photos:
            raise ValueError("no training photos")
        excluded = {photo_signature(p) for p in photos}
        if excluded.intersection(photo_signature(row[0]) for row in views(a.views)):
            raise ValueError("keep held-out photographs outside the training images")
        subprocess.run(
            [
                a.python,
                "train.py",
                "-s",
                a.dataset,
                "-m",
                work / "training",
                "--iterations",
                str(a.iterations),
                "--save_iterations",
                str(a.iterations),
                "--disable_viewer",
            ],
            cwd=a.repo,
            check=True,
        )
        field = (
            work
            / "training/point_cloud"
            / f"iteration_{a.iterations}"
            / "point_cloud.ply"
        )
    dest = work / ("capture" + field.suffix.lower())
    shutil.copyfile(field, dest)
    return {
        "cloud": dest.name,
        "trained": not bool(a.cloud),
        "cameras": review([dest], a.views, work, excluded),
    }


def main(argv):
    from .stages import comfy, texture
    from .material import material, unit

    parser = argparse.ArgumentParser(prog="flint picture-world", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    def command(name, help_text):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument(
            "--out", type=absolute, required=True, help="New stage directory"
        )
        return p

    def external(p, required=False):
        p.add_argument(
            "--repo",
            type=absolute,
            required=required,
            help="Configured local provider checkout",
        )
        p.add_argument(
            "--python",
            default=sys.executable,
            type=interpreter,
            help="Provider environment interpreter",
        )

    p = command(
        "generate", "Generate a replaceable prop from one image and selection mask"
    )
    external(p, True)
    p.add_argument("--provider", choices=("sam3d", "sf3d"), required=True)
    p.add_argument("--photo", type=absolute, required=True)
    p.add_argument("--mask", type=absolute, required=True)
    p.add_argument(
        "--weights", type=absolute, help="SAM pipeline.yaml or SF3D model directory"
    )
    p = command(
        "review",
        "Render each candidate at the same held-out cameras and measure LDR-FLIP",
    )
    p.add_argument("--views", type=absolute, required=True)
    p.add_argument("--asset", type=absolute, required=True, action="append")
    p.add_argument(
        "--source-photo",
        type=absolute,
        action="append",
        default=[],
        help="Exclude a generator input photo",
    )
    p = command(
        "low-poly",
        "Compare a MeshAnything V2 candidate against the original small prop",
    )
    external(p)
    p.add_argument("--source", type=absolute, required=True)
    p.add_argument(
        "--candidate",
        type=absolute,
        help="Precomputed triangular OBJ in source local coordinates",
    )
    p.add_argument(
        "--tolerance",
        type=float,
        required=True,
        help="Bidirectional envelope in source units",
    )
    p.add_argument("--views", type=absolute, required=True)
    p.add_argument(
        "--max-flip",
        type=float,
        required=True,
        help="Maximum allowed mean error in any view",
    )
    p = command(
        "splat",
        "Train a Gaussian cloud from a COLMAP dataset or review an existing cloud",
    )
    external(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset", type=absolute)
    g.add_argument("--cloud", type=absolute)
    p.add_argument("--iterations", type=int, default=30000)
    p.add_argument("--views", type=absolute, required=True)
    p = command(
        "texture",
        "Apply a Dream Textures image or projected UV bake to one selected surface",
    )
    p.add_argument("--source", type=absolute, required=True)
    p.add_argument("--image", type=absolute, required=True)
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--primitive", type=int, default=0)
    p.add_argument("--projection", choices=("uv", "xy", "xz", "zy"), default="uv")
    p = command("calibrate-material", "Fit material acceptance thresholds on independent objects")
    p.add_argument("--manifest", type=absolute, required=True)
    p.add_argument("--color-budget", type=float, required=True)
    p.add_argument("--finish-budget", type=float, required=True)
    for name in ("complete-material", "hidden-back"):
        p = command(name, "Complete registered material atlases" if name == "complete-material" else "Benchmark completion against a withheld texture")
        p.add_argument("--source", type=absolute, required=True)
        p.add_argument("--size", type=int, choices=(128,256,512,1024,2048), default=512)
        region = p.add_mutually_exclusive_group()
        region.add_argument("--regions", type=absolute, help="Aligned UV region IDs, zero outside geometry")
        region.add_argument("--match-components", action="store_true", help="Share material between geometrically matched pieces supported by an observed finish")
        p.add_argument("--component-overrides", type=absolute, help="JSON component ID to final group ID with --match-components")
        p.add_argument("--suggest-view", action="store_true", help="Write a confidence atlas and rank the next observation angles")
        region.add_argument("--component-regions", action="store_true", help="Use welded mesh components as material boundaries")
        region.add_argument("--height-split", type=float, action="append", default=[], help="Fraction of Y extent for geometry-only region boundaries")
        p.add_argument("--supra-glb", type=absolute, help="SUPRA output generated in this source mesh's canonical provider frame")
        p.add_argument("--native-fill", choices=("region", "surface", "adaptive", "selective", "multiview"), default="region",
                       help="Choose a native texture fill. Multiview compares five fills on held-out visible patches.")
        p.add_argument("--channel-select", action="store_true", help="Validate color and finish choices on withheld parts of the input")
        p.add_argument("--condition-atlas", type=absolute, help="Registered lit RGB for the donor conditioning image")
        p.add_argument("--calibration", type=absolute, help="Object-level calibration profile for accept/review masks")
        p.add_argument("--donor-runner", type=absolute, help="Local executable taking a reduced input directory and output GLB")
        p.add_argument("--targeted-donor",action="store_true",help="Use the registered SUPRA donor on uncertain multiview texels")
        p.add_argument("--color-mask", type=absolute, help="8-bit grayscale UV atlas weighting native RGB over SUPRA on inferred texels")
        if name == "hidden-back":
            p.add_argument("--compare-views",action="store_true",help="Simulate and score all twelve next-camera angles")
            p.add_argument("--material-lights", action="store_true", help="Score roughness and metallic under held-out lights")
            p.add_argument("--provider-input", action="store_true")
            p.add_argument("--extra-view", type=float, help="Second simulated observation azimuth in degrees")
            p.add_argument("--lod", type=absolute, help="Lower-detail mesh sharing the source UV layout")
            p.add_argument("--review", action="store_true")
        else:
            p.add_argument("--min-iou", type=unit, default=.8, help="Minimum silhouette overlap for a calibrated observation")
            p.add_argument("--observation", type=absolute, action="append", required=True, help="Registered UV maps or calibrated material camera JSON, first view wins overlaps")
    p = command("material", "Author and relight a textured static GLB prop")
    p.add_argument("--source", type=absolute, required=True)
    p.add_argument("--metallic", type=unit, help="glTF metallic factor from 0 to 1")
    p.add_argument("--roughness", type=unit, help="glTF roughness factor from 0 to 1")
    p.add_argument("--mr-atlas", type=absolute, help="UV atlas with roughness in G and metallic in B")
    p.add_argument("--reference", type=absolute, help="Aligned material observation and orthographic camera JSON")
    p.add_argument("--transfer", choices=("albedo", "detail"), default="albedo", help="Transfer observed color or only local luminance detail")
    p.add_argument("--min-iou", type=unit, default=.8, help="Minimum reference silhouette overlap")
    p.add_argument("--review", action="store_true", help="Render input and output under two lights")
    p = command(
        "comfy-stage", "Extract or locally run one ComfyUI-3D-Pack mesh output branch"
    )
    p.add_argument("--workflow", type=absolute, required=True)
    p.add_argument("--output-node", required=True)
    p.add_argument("--port", type=int, help="Submit to a local ComfyUI instance")
    p.add_argument("--output-dir", type=absolute, help="Local ComfyUI output directory")
    p.add_argument("--timeout", type=int, default=1800)
    a = parser.parse_args(argv)
    if getattr(a,"component_overrides",None) and not a.match_components:
        parser.error("--component-overrides requires --match-components")
    if getattr(a, "condition_atlas", None) and not a.donor_runner:
        parser.error("--condition-atlas requires --donor-runner")
    if getattr(a, "calibration", None) and not a.channel_select:
        parser.error("--calibration requires --channel-select")
    if getattr(a, "donor_runner", None) and not a.channel_select:
        parser.error("--donor-runner requires --channel-select")
    if getattr(a, "channel_select", False) and (a.native_fill != "multiview" or a.supra_glb or a.color_mask):
        parser.error("--channel-select requires --native-fill multiview and accepts donors through --donor-runner")
    if getattr(a,"targeted_donor",False) and (not a.supra_glb or a.native_fill!="multiview" or a.color_mask):
        parser.error("--targeted-donor requires --supra-glb and --native-fill multiview and is exclusive with --color-mask")
    if a.out.exists():
        parser.error("choose a new stage directory")
    if a.action == "low-poly" and not 0 <= a.max_flip <= 1:
        parser.error("--max-flip must be between zero and one")
    if a.action == "splat" and a.iterations < 1:
        parser.error("iterations must be positive")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        work = Path(tmp) / "stage"
        work.mkdir()
        if a.action == "review":
            excluded = {photo_signature(p) for p in a.source_photo}
            masks = set()
            for asset in a.asset:
                record = asset.parent / "report.json"
                if record.is_file():
                    info = json.loads(record.read_text())
                    if info.get("asset") == asset.name and "photo_sha256" in info:
                        excluded.add(
                            info.get("photo_pixels_sha256", info["photo_sha256"])
                        )
                        if "masked_sha256" in info:
                            masks.add(info["masked_sha256"])
            if len(masks) > 1:
                raise ValueError("generator comparison requires the same masked input")
            result = {"candidates": review(a.asset, a.views, work, excluded)}
        elif a.action == "calibrate-material":
            from .material_calibration import calibrate
            result = calibrate(a.manifest, work / "profile.json", (a.color_budget, a.finish_budget))
        elif a.action in ("hidden-back", "complete-material"):
            if a.color_mask and not a.supra_glb:
                raise ValueError("--color-mask requires --supra-glb")
            try:
                from .hidden_back import hidden_back, complete_material
            except ModuleNotFoundError as exc:
                if exc.name in ("numpy","scipy"):
                    raise ValueError("Use an authoring Python environment with Pillow, NumPy and SciPy (tools/asset_authoring/README.md)") from exc
                raise
            if a.action == "hidden-back" and a.extra_view is not None and (
                a.provider_input or a.supra_glb or not math.isfinite(a.extra_view)
            ):
                raise ValueError("the provider comparison requires a single front observation")
            result = (hidden_back if a.action == "hidden-back" else complete_material)(a, work)
        else:
            action = {
                "generate": generate,
                "low-poly": lowpoly,
                "splat": splat,
                "texture": texture,
                "material": material,
                "comfy-stage": comfy,
            }[a.action]
            result = action(a, work)
        (work / "report.json").write_text(json.dumps(result, indent=2))
        work.rename(a.out)
    print(json.dumps(result))
    return int(result.get("accepted") is False)
