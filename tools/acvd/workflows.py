"""Flint-native workflows around triangle assets and uint8 label volumes."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import tempfile

from .quality import compare_frames, isolate, qem_attributes
from .scene import Scene, surface, write_off


def arguments(sub):
    from . import lod

    lod.arguments(sub)
    measure = sub.add_parser(
        "distance", help="Measure bidirectional mean and sampled maximum surface error in asset units"
    )
    measure.add_argument("input", type=Path)
    measure.add_argument("target", type=Path)
    measure.add_argument("--mesh")
    measure.add_argument("--primitive", type=int, default=0)
    measure.add_argument("--target-mesh")
    measure.add_argument("--target-primitive", type=int, default=0)
    measure.add_argument("--divisions", type=int, default=4)
    env = sub.add_parser(
        "envelope", help="Check bidirectional continuous triangle coverage within a tolerance"
    )
    env.add_argument("input", type=Path)
    env.add_argument("target", type=Path)
    env.add_argument("--mesh")
    env.add_argument("--target-mesh")
    env.add_argument("--primitive", type=int, default=0)
    env.add_argument("--target-primitive", type=int, default=0)
    env.add_argument("--tolerance", type=float, required=True)
    env.add_argument("--depth", type=int, default=8)
    vis = sub.add_parser("visual", help="Compare identically named rendered PNG frames and part regions")
    vis.add_argument("input", type=Path)
    vis.add_argument("target", type=Path)
    vis.add_argument("--out", type=Path, required=True)
    vis.add_argument("--region", action="append", default=[], metavar="NAME=X0,Y0,X1,Y1")
    vis.add_argument("--ppd", type=float, default=67)
    for name, desc in [
        ("remesh", "Remesh a primitive with curvature-weighted surface clusters"),
        ("align", "Rigidly align a scan and export a colored surface-error GLB"),
        ("qem", "Create a geometry-only baseline using Flint's existing QEM decimator"),
        ("labels", "Extract a named mesh per nonzero label from an x-fastest uint8 volume"),
    ]:
        p = sub.add_parser(name, help=desc, description=desc)
        p.add_argument("input", type=Path)
        if name == "align":
            p.add_argument(
                "--coarse",
                action="store_true",
                help="Initialize using rigid triplet consensus before inlier-only refinement",
            )
            p.add_argument(
                "--landmarks",
                type=Path,
                help="JSON list of source/target vertex index pairs in original mesh indexing",
            )
            p.add_argument(
                "--inlier-distance",
                type=float,
                help="Model-unit tolerance for overlap and coarse fitting",
            )
            p.add_argument("target", type=Path)
            p.add_argument("--target-mesh")
            p.add_argument("--target-primitive", type=int, default=0)
            p.add_argument("--iterations", type=int, default=60)
            p.add_argument(
                "--center", action="store_true", help="Match centroids before local rigid alignment"
            )
            p.add_argument("--error-scale", type=float, help="Distance in model units that maps to red")
        p.add_argument("--out", type=Path, required=True, help="Destination GLB")
        if name != "labels":
            p.add_argument("--mesh", help="Source GLB mesh index or unique name (local coordinates)")
            p.add_argument("--primitive", type=int, default=0)
        if name == "remesh":
            p.add_argument("--vertices", required=True, type=int)
            p.add_argument("--gradation", type=float, default=1)
            p.add_argument(
                "--pin",
                type=int,
                action="append",
                default=[],
                help="Protect a source vertex index (repeatable)",
            )
            p.add_argument("--lock-boundary", action="store_true")
        if name == "qem":
            p.add_argument("--faces", required=True, type=int)
            p.add_argument(
                "--scene",
                action="store_true",
                help="Preserve GLB scene and attributes using endpoint collapses",
            )
            p.add_argument("--node", type=int, help="Edit only this instance of the selected mesh")
            p.add_argument("--pin", type=int, action="append", default=[])
            p.add_argument("--lock-boundary", action="store_true")
        if name in ("remesh", "qem"):
            p.add_argument(
                "--tolerance",
                type=float,
                help="Require bidirectional coverage in model units before saving",
            )
        if name == "labels":
            p.add_argument(
                "--smooth",
                action="store_true",
                help="Place shared dual vertices at bounded interface centroids",
            )
            p.add_argument("--size", nargs=3, type=int, metavar=("X", "Y", "Z"), required=True)
            p.add_argument("--spacing", nargs=3, type=float, default=(1, 1, 1))
            p.add_argument("--origin", nargs=3, type=float, default=(0, 0, 0))
            p.add_argument(
                "--names", type=Path, help="Optional JSON object mapping label IDs to part names"
            )


def kernel(action, *args):
    from flint_cli import (
        ROOT,
        _collect_transitive_flint_deps,
        _compile_mojo_incremental,
        _resolve_mojo_env,
    )

    entry = ROOT / "tools/acvd_tool.mojo"
    binary = ROOT / "build/flint-acvd-native"
    binary.parent.mkdir(exist_ok=True)
    mojo, env = _resolve_mojo_env(ROOT)
    env.update(FLINT_WERROR="1", FLINT_DETERMINISTIC_FP="1")
    with binary.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        newest = max(p.stat().st_mtime for p in _collect_transitive_flint_deps(entry, ROOT / "src"))
        ok, _, message, _ = _compile_mojo_incremental(mojo, entry, binary, "-O3", env, newest, 0.0)
        if not ok:
            raise ValueError(message)
    subprocess.run([binary, action, *map(str, args)], env=env, check=True)


def extract_labels(args, output):
    if min(args.size) < 1 or math.prod(args.size) != args.input.stat().st_size:
        raise ValueError("volume byte count must equal X × Y × Z")
    if not all(math.isfinite(v) for v in [*args.spacing, *args.origin]) or min(args.spacing) <= 0:
        raise ValueError("expected finite origin and positive finite spacing")
    names = json.loads(args.names.read_text()) if args.names else {}
    if not isinstance(names, dict) or any(not isinstance(v, str) or not v for v in names.values()):
        raise ValueError("label names must map numeric labels to nonempty strings")
    kernel("labels", args.input, output, *args.size, *args.spacing, *args.origin, int(args.smooth))
    scene = Scene.read(output)
    labels = {}
    for node in scene.doc["nodes"]:
        number = node["name"][len("label-") :]
        labels[number] = node["name"] = names.get(number, node["name"])
        node["extras"] = {"label": int(number)}
        scene.doc["meshes"][node["mesh"]]["name"] = node["name"]
    if names.keys() - labels.keys():
        raise ValueError("name map includes a label absent from the volume")
    return scene, dict(labels=labels)


def referenced(points, indices):
    # Ignore loose vertices when fitting or measuring the triangular surface.
    used = sorted(set(indices))
    if len(used) == len(points):
        return points, indices
    mapping = {value: i for i, value in enumerate(used)}
    return [points[i] for i in used], [mapping[i] for i in indices]


def prepare_surface(args, folder):
    scene, item, points, indices = surface(args.input, args.mesh, args.primitive)
    if args.action == "align":
        source_lookup = {v: i for i, v in enumerate(sorted(set(indices)))}
        points, indices = referenced(points, indices)
    if args.action in ("remesh", "qem") and scene and (args.action == "remesh" or args.scene):
        if args.out.resolve().parent != args.input.resolve().parent and any(
            "uri" in im and not im["uri"].startswith("data:") for im in scene.doc.get("images", [])
        ):
            raise ValueError("place the output beside the source GLB to retain external image paths")
    src = folder / "source.off"
    result = folder / "result.json"
    write_off(src, points, indices)
    stats = dict(input_vertices=len(points), input_triangles=len(indices) // 3)
    if args.action == "remesh":
        if not 3 <= args.vertices <= len(points) or not 0 <= args.gradation <= 30:
            raise ValueError("expected 3..input vertex count and gradation in [0,30]")
        kernel("remesh", src, result, args.vertices, args.gradation, int(args.lock_boundary), *args.pin)
        data = json.loads(result.read_text())
        keep, tri = data["source"], data["indices"]
        if scene is None:
            scene = Scene.empty()
            scene.add_mesh(args.input.stem, [points[i] for i in keep], tri)
        else:
            scene.replace(item, keep, tri)
        stats.update(vertices=len(keep), triangles=len(tri) // 3, pinned=len(set(args.pin)))
    elif args.action == "qem":
        if not 1 <= args.faces <= len(indices) // 3:
            raise ValueError("--faces must be within the source triangle count")
        if args.scene:
            if scene is None:
                raise ValueError("--scene requires GLB input")
            features = folder / "features.txt"
            locked = qem_attributes(scene, item, points, indices, args, features)
            kernel("qem", src, result, args.faces, features)
            data = json.loads(result.read_text())
            keep = data["source"]
            if not data["indices"] or not locked.intersection(indices).issubset(keep):
                raise ValueError("simplification would remove a protected feature")
            if len(data["indices"]) != len(indices):
                item = isolate(scene, item, args.node, args.primitive)
                scene.replace(item, keep, data["indices"])
            elif args.node is not None:
                if (
                    scene.entry("meshes", scene.entry("nodes", args.node)["mesh"])["primitives"][
                        args.primitive
                    ]
                    is not item
                ):
                    raise ValueError("--node must instance selected mesh")
            stats.update(vertices=len(keep), locked=len(locked))
        else:
            if args.pin or args.lock_boundary or args.node is not None:
                raise ValueError("scene constraints require --scene")
            kernel("qem", src, result, args.faces)
            data = json.loads(result.read_text())
            pos = data["positions"]
            scene = Scene.empty()
            scene.add_mesh(args.input.stem, list(zip(pos[::3], pos[1::3], pos[2::3])), data["indices"])
            stats.update(vertices=len(pos) // 3)
        stats.update(
            triangles=len(data["indices"]) // 3,
            requested_faces=args.faces,
            budget_reached=len(data["indices"]) // 3 <= args.faces,
        )
    else:
        if (
            not 0 <= args.iterations <= 1000
            or args.error_scale is not None
            and not (0 < args.error_scale < math.inf)
        ):
            raise ValueError("expected 0..1000 iterations and a positive finite error scale")
        _, _, target, faces = surface(args.target, args.target_mesh, args.target_primitive)
        dst = folder / "target.off"
        target_lookup = {v: i for i, v in enumerate(sorted(set(faces)))}
        target, faces = referenced(target, faces)
        write_off(dst, target, faces)
        spans = [max(axis) - min(axis) for axis in zip(*target)]
        tol = args.inlier_distance if args.inlier_distance is not None else max(
            1e-6, math.hypot(*spans) * 0.02
        )
        if not 0 < tol < math.inf:
            raise ValueError("inlier distance must be positive and finite")
        pairs = []
        if args.landmarks:
            if not args.coarse:
                raise ValueError("--landmarks requires --coarse")
            for a, b in json.loads(args.landmarks.read_text()):
                if type(a) is not int or type(b) is not int:
                    raise ValueError("landmarks must use integer vertex IDs")
                pairs.extend((source_lookup[a], target_lookup[b]))
        kernel(
            "align", src, result, dst, args.iterations, int(args.center), int(args.coarse), tol, *pairs
        )
        data = json.loads(result.read_text())
        dist = data["distances"]
        inliers = [d for d in dist if d <= tol]
        maximum = max(dist)
        scale = args.error_scale or max(maximum, 1e-12)
        colors = []
        for d in dist:
            u = min(1, d / scale)
            colors.append((round(255 * u), round(190 * (1 - u)), round(220 * (1 - u)), 255))
        scene = Scene.empty()
        pos = data["positions"]
        scene.add_mesh(args.input.stem, list(zip(pos[::3], pos[1::3], pos[2::3])), indices, colors)
        node = scene.doc["nodes"][0]
        stats.update(
            iterations=data["iterations"],
            rotation=data["rotation"],
            translation=data["translation"],
            source_overlap=sum(d <= tol for d in dist) / len(dist),
            target_overlap=data["target_overlap"],
            inlier_rms=math.sqrt(sum(d * d for d in inliers) / len(inliers)) if inliers else None,
            inlier_distance=tol,
            coarse=args.coarse,
            rms=math.sqrt(sum(d * d for d in dist) / len(dist)),
            maximum=maximum,
            error_scale=scale,
        )
        node["extras"] = dict(
            source_to_target=dict(rotation=data["rotation"], translation=data["translation"]),
            surface_error=dict(rms=stats["rms"], maximum=maximum, scale=scale),
        )
    return scene, stats


def envelope(src, dst, tol, depth, folder):
    if not 0 < tol < math.inf or not 0 <= depth <= 14:
        raise ValueError("expected a finite positive tolerance and depth between 0 and 14")
    result = folder / "coverage.json"
    kernel("envelope", src, result, dst, tol, depth)
    states = {1: "inside", 0: "outside", -1: "unresolved"}
    directions = {k: states[v] for k, v in json.loads(result.read_text()).items()}
    return dict(ok=all(v == "inside" for v in directions.values()), tolerance=tol, **directions)


def execute(args):
    if args.action in ("auto-lod", "panel-cage"):
        from . import lod

        return lod.execute(args, kernel)
    if args.action == "visual":
        return compare_frames(args, kernel)
    if args.action in ("distance", "envelope"):
        if args.action == "distance" and not 1 <= args.divisions <= 32:
            raise ValueError("--divisions must be 1..32")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for path, mesh, prim, name in [
                (args.input, args.mesh, args.primitive, "source.off"),
                (args.target, args.target_mesh, args.target_primitive, "target.off"),
            ]:
                _, _, points, indices = surface(path, mesh, prim)
                write_off(folder / name, *referenced(points, indices))
            if args.action == "envelope":
                report = envelope(
                    folder / "source.off", folder / "target.off", args.tolerance, args.depth, folder
                )
                print(json.dumps(report))
                return 0 if report["ok"] else 2
            result = folder / "distance.json"
            kernel("distance", folder / "source.off", result, folder / "target.off", args.divisions)
            print(json.dumps(dict(ok=True, divisions=args.divisions, **json.loads(result.read_text()))))
        return 0
    if args.out.suffix.lower() != ".glb":
        raise ValueError("--out must name a GLB")
    inputs = [args.input]
    if args.action == "align":
        inputs.append(args.target)
    if args.out.resolve() in (p.resolve() for p in inputs):
        raise ValueError("choose a separate output file to preserve the source")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flint-acvd-", dir=args.out.parent) as tmp:
        folder = Path(tmp)
        output = folder / "result.glb"
        if args.action == "labels":
            scene, stats = extract_labels(args, output)
        else:
            scene, stats = prepare_surface(args, folder)
        if args.action == "qem" and args.scene and stats["input_triangles"] == stats["triangles"]:
            shutil.copyfile(args.input, output)
        else:
            output.write_bytes(scene.encode())
        if getattr(args, "tolerance", None) is not None:
            selector = args.mesh if args.action == "remesh" or args.scene else None
            if args.action == "qem" and args.scene and args.node is not None:
                selector = str(scene.doc["nodes"][args.node]["mesh"])
            _, _, pts, idx = surface(
                output,
                selector,
                args.primitive if selector is not None or args.action == "remesh" or args.scene else 0,
            )
            candidate = folder / "candidate.off"
            write_off(candidate, pts, idx)
            stats["envelope"] = envelope(folder / "source.off", candidate, args.tolerance, 8, folder)
            if not stats["envelope"]["ok"]:
                raise ValueError("surface tolerance failed: " + json.dumps(stats["envelope"]))
        os.replace(output, args.out)
    print(json.dumps(dict(ok=True, action=args.action, output=str(args.out), **stats), allow_nan=False))
    return 0
