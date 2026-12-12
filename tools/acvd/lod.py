"""CLI orchestration for native per-part reduction, review and subdivision cages."""
import argparse
import base64
import copy
import hashlib
import json
import math
import mimetypes
from pathlib import Path
import shutil
import tempfile
from urllib.parse import unquote, unquote_to_bytes, urlsplit

from .quality import isolate, qem_attributes
from .scene import Scene, surface, write_off


def arguments(sub):
    lod = sub.add_parser("auto-lod", help="Choose the smallest passing budget per node and primitive")
    lod.add_argument("input", type=Path)
    lod.add_argument(
        "--out", required=True, type=Path, help="New directory for scene.glb, report and heatmaps"
    )
    lod.add_argument("--part", action="append", default=[], metavar="NODE:PRIMITIVE")
    lod.add_argument(
        "--plan", type=Path, help="JSON object keyed by NODE:PRIMITIVE with per-part options"
    )
    lod.add_argument("--retry", type=Path, help="Prior output directory; rerun only the named parts")
    lod.add_argument("--ratios", nargs="+", type=float, help="Candidate triangle fractions")
    lod.add_argument("--tolerance", type=float, help="Surface tolerance in mesh-local units")
    lod.add_argument(
        "--max-flip", type=float, help="Maximum mean FLIP across six part views (default 0.02)"
    )
    lod.add_argument(
        "--pin", action="append", type=int, help="Protect a source vertex on a single selected part"
    )
    lod.add_argument("--lock-boundary", action="store_true", default=None)
    cage = sub.add_parser(
        "panel-cage", help="Pair planar triangles into an editable OBJ subdivision cage"
    )
    cage.add_argument("input", type=Path)
    cage.add_argument("--mesh")
    cage.add_argument("--primitive", type=int, default=0)
    cage.add_argument("--angle", type=float, default=1, help="Maximum planar angle in degrees (0..30)")
    cage.add_argument("--out", required=True, type=Path)


def panel(args, kernel):
    if args.input.suffix.lower() not in {".glb", ".off"} or args.out.suffix.lower() != ".obj":
        raise ValueError("panel-cage expects a GLB primitive or triangular OFF and an OBJ destination")
    if not 0 <= args.angle <= 30:
        raise ValueError("--angle must be between 0 and 30 degrees")
    scene, item, points, indices = surface(args.input, args.mesh, args.primitive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp)
        write_off(work / "source.off", points, indices)
        uv = []
        if scene and "TEXCOORD_0" in item["attributes"]:
            attr = item["attributes"]["TEXCOORD_0"]
            spec = scene.entry("accessors", attr)
            uv = scene.rows(attr)
            if len(uv) != len(points) or spec["type"] != "VEC2":
                raise ValueError("invalid TEXCOORD_0 dimensions")
            if spec.get("normalized"):
                scale = {5121: 255, 5123: 65535}[spec["componentType"]]
                uv = [(u / scale, v / scale) for u, v in uv]
            if any(not math.isfinite(x) for row in uv for x in row):
                raise ValueError("invalid UV coordinate")
        (work / "uv").write_text("".join(f"{u} {v}\n" for u, v in uv))
        cage = work / "cage.obj"
        kernel("panel-cage", work / "source.off", cage, args.angle, work / "uv")
        faces = [line.split()[1:] for line in cage.read_text().splitlines() if line.startswith("f ")]
        quads = sum(len(f) == 4 for f in faces)
        cage.replace(args.out)
    print(json.dumps(dict(output=str(args.out), quads=quads, triangles=len(faces) - quads)))
    return 0


def part_indices(key):
    pieces = key.split(":")
    if len(pieces) != 2 or not all(p.isascii() and p.isdecimal() and str(int(p)) == p for p in pieces):
        raise ValueError(f"expected NODE:PRIMITIVE, got {key!r}")
    return tuple(map(int, pieces))


def primitive(scene, key):
    node, index = part_indices(key)
    mesh = scene.entry("nodes", node)["mesh"]
    return mesh, scene.select(str(mesh), index)


def settings(args, previous, overrides, points, indices):
    allowed = ("ratios", "tolerance", "max_flip", "pin", "lock_boundary")
    if not isinstance(overrides, dict) or overrides.keys() - set(allowed):
        raise ValueError("unknown per-part plan option")
    # Referenced vertices determine the default scale even when a mesh has loose points.
    bounds = list(zip(*(points[i] for i in set(indices))))
    if any(not math.isfinite(x) for axis in bounds for x in axis):
        raise ValueError("nonfinite source position")
    opts = dict(
        ratios=[0.25, 0.5, 0.75],
        tolerance=max(max(v) - min(v) for v in bounds) * 0.005,
        max_flip=0.02,
        pin=[],
        lock_boundary=False,
    )
    opts.update(previous)
    opts.update({k: getattr(args, k) for k in allowed if getattr(args, k) is not None})
    opts.update(overrides)

    def finite(n):
        return type(n) in (float, int) and math.isfinite(n)

    if not (
        finite(opts["tolerance"])
        and opts["tolerance"] > 0
        and finite(opts["max_flip"])
        and 0 <= opts["max_flip"] <= 1
        and isinstance(opts["ratios"], list)
        and opts["ratios"]
        and all(finite(x) and 0 < x <= 1 for x in opts["ratios"])
        and isinstance(opts["pin"], list)
        and all(type(x) is int for x in opts["pin"])
        and type(opts["lock_boundary"]) is bool
    ):
        raise ValueError("invalid part tolerance, visual threshold, ratios or constraints")
    return opts


def review(src, key, opts, points, indices, work, dest, kernel):
    mesh, item = primitive(src, key)
    node, index = part_indices(key)
    count = len(indices) // 3
    budgets = sorted({max(1, round(r * count)) for r in opts["ratios"]})
    write_off(work / "source.off", points, indices)
    qem_attributes(src, item, points, indices, argparse.Namespace(**opts), work / "features")
    # Render only this primitive, in source-local coordinates, with its own material and texture IDs.
    doc = dict(
        src.doc,
        meshes=[dict(primitives=[item])],
        nodes=[dict(mesh=0)],
        scenes=[dict(nodes=[0])],
        scene=0,
        animations=[],
        skins=[],
    )
    isolated = Scene(copy.deepcopy(doc), src.binary)
    if not doc.get("extensionsUsed"):
        isolated.compact()
    preview = work / "part.glb"
    preview.write_bytes(isolated.encode())
    dest.mkdir()
    native = work / "selection.json"
    kernel(
        "auto-lod",
        work / "source.off",
        native,
        preview,
        work / "features",
        opts["tolerance"],
        opts["max_flip"],
        dest,
        "authored" if "NORMAL" in item["attributes"] else "flat",
        *budgets,
    )
    result = json.loads(native.read_text())
    mapping = {field: result.pop(field) for field in ("source", "indices")}
    (dest / "selection.json").write_text(json.dumps(mapping, separators=(",", ":")))
    views = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
    for row in result["candidates"]:
        if "worst_view" in row:
            row["worst_view"] = views[row["worst_view"]]
            row["heatmap"] = f"{dest.name}/{row['heatmap']}"
            states = {-1: "unresolved", 0: "outside", 1: "inside"}
            row["envelope"] = dict(zip(("forward", "backward"), (states[v] for v in row["envelope"])))
    selected = next((r for r in result["candidates"] if r["budget"] == result["budget"]), None)
    return dict(
        node=node,
        primitive=index,
        mesh=mesh,
        name=src.doc["nodes"][node].get("name", ""),
        input_triangles=count,
        settings=opts,
        selected=selected or "source",
        **result,
    )


def embed_images(scene, source):
    """Make local and data-URI textures readable by the native GLB material renderer."""
    changed = False
    for image in scene.doc.get("images", []):
        if "uri" not in image:
            continue
        uri = image["uri"]
        if uri.startswith("data:"):
            header, payload = uri[5:].split(",", 1)
            mime, *params = header.split(";")
            data = unquote_to_bytes(payload)
            if "base64" in params:
                data = base64.b64decode(data, validate=True)
        else:
            parsed = urlsplit(uri)
            if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
                raise ValueError("use embedded images or local relative image paths")
            path = (source.parent / unquote(parsed.path)).resolve()
            if not path.is_relative_to(source.parent.resolve()):
                raise ValueError("external image is outside the source GLB directory")
            mime = mimetypes.guess_type(path.name)[0]
            data = path.read_bytes()
        mime = image.get("mimeType") or mime
        if not data or not mime:
            raise ValueError("image data and MIME type are required")
        scene.binary.extend(b"\0" * (-len(scene.binary) % 4))
        view = dict(buffer=0, byteOffset=len(scene.binary), byteLength=len(data))
        image.update(bufferView=len(scene.doc["bufferViews"]), mimeType=mime)
        del image["uri"]
        scene.doc["bufferViews"].append(view)
        scene.binary.extend(data)
        changed = True
    return changed


def execute(args, kernel):
    if args.action == "panel-cage":
        return panel(args, kernel)
    if args.out.exists():
        raise ValueError("choose a new output directory")
    if args.input.suffix.lower() != ".glb":
        raise ValueError("auto-lod requires a binary GLB scene")
    scene = Scene.read(args.input)
    embedded = embed_images(scene, args.input)
    # Include external image contents in the retry identity.
    digest = hashlib.sha256(scene.encode() if embedded else args.input.read_bytes()).hexdigest()
    plan = json.loads(args.plan.read_text()) if args.plan else {}
    if not isinstance(plan, dict):
        raise ValueError("expected a per-part plan object")
    requested = set(args.part) | plan.keys()
    previous = {}
    if args.retry:
        prior = json.loads((args.retry / "report.json").read_text())
        if prior["source_sha256"] != digest or not requested:
            raise ValueError("--retry needs the original source and explicit parts")
        previous = prior["parts"]
        if requested - previous.keys():
            raise ValueError("retry parts must exist in the previous review")
    if not requested:
        requested = {
            f"{i}:{j}"
            for i, n in enumerate(scene.doc["nodes"])
            if "mesh" in n
            for j, p in enumerate(scene.entry("meshes", n["mesh"])["primitives"])
            if p.get("mode", 4) == 4
        }
    if not requested or (args.pin and len(requested) != 1):
        raise ValueError("select at least one triangle part; --pin requires one part")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp)
        bundle = work / "bundle"
        bundle.mkdir()
        parts = {}
        cached = {}
        copies = {}
        geometry = {}
        for key in sorted(requested | previous.keys(), key=part_indices):
            dest = bundle / ("part-" + key.replace(":", "-"))
            if key in requested:
                mesh, item = primitive(scene, key)
                node, idx = part_indices(key)
                if (mesh, idx) not in geometry:
                    geometry[mesh, idx] = scene.triangles(item)
                points, indices = geometry[mesh, idx]
                if not indices or len(indices) % 3 or min(indices) < 0 or max(indices) >= len(points):
                    raise ValueError(f"invalid triangle indices on {key}")
                opts = settings(
                    args, previous.get(key, {}).get("settings", {}), plan.get(key, {}), points, indices
                )
                cache_key = mesh, idx, json.dumps(opts, sort_keys=True)
                if cache_key in cached:
                    prior_key = cached[cache_key]
                    parts[key] = dict(
                        parts[prior_key], node=node, name=scene.doc["nodes"][node].get("name", "")
                    )
                else:
                    parts[key] = review(scene, key, opts, points, indices, work, dest, kernel)
                    parts[key]["artifacts"] = dest.name
                    cached[cache_key] = key
            else:
                folder = previous[key]["artifacts"]
                stem = folder.removeprefix("prior-")
                if not stem.startswith("part-"):
                    raise ValueError("invalid review artifact directory")
                part_indices(stem[5:].replace("-", ":"))
                dest = copies.setdefault(folder, bundle / ("prior-part-" + key.replace(":", "-")))
                if not dest.exists():
                    shutil.copytree(args.retry / folder, dest)
                parts[key] = copy.deepcopy(previous[key])
                parts[key]["artifacts"] = dest.name
                for row in parts[key]["candidates"]:
                    if "heatmap" in row:
                        row["heatmap"] = dest.name + "/" + Path(row["heatmap"]).name
                if isinstance(parts[key]["selected"], dict):
                    parts[key]["selected"]["heatmap"] = (
                        dest.name + "/" + Path(parts[key]["selected"]["heatmap"]).name
                    )
        edits = {}
        for key, row in parts.items():
            if row["budget"]:
                node, idx = part_indices(key)
                edits.setdefault(node, []).append((idx, row["artifacts"]))
        variants = {}
        for node, entry in enumerate(scene.doc["nodes"]):
            if "mesh" in entry:
                variants.setdefault(entry["mesh"], set()).add(tuple(edits.get(node, ())))
        linked = {}
        for node, changes in edits.items():
            mesh = scene.entry("nodes", node)["mesh"]
            signature = mesh, tuple(changes)
            if signature in linked:
                scene.doc["nodes"][node]["mesh"] = linked[signature]
                continue
            for idx, folder in changes:
                mesh = scene.entry("nodes", node)["mesh"]
                item = scene.select(str(mesh), idx)
                if len(variants[signature[0]]) > 1:
                    item = isolate(scene, item, node, idx)
                mapping = json.loads((bundle / folder / "selection.json").read_text())
                scene.replace(item, mapping["source"], mapping["indices"])
            linked[signature] = scene.entry("nodes", node)["mesh"]
        output = bundle / "scene.glb"
        if embedded or any(row["budget"] for row in parts.values()):
            output.write_bytes(scene.encode())
        else:
            shutil.copyfile(args.input, output)
        report = dict(
            source_sha256=digest,
            views=["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
            view_size=160,
            parts=parts,
            triangles_saved=sum(row["input_triangles"] - row["triangles"] for row in parts.values()),
        )
        (bundle / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        bundle.rename(args.out)
    print(
        json.dumps(
            dict(
                output=str(args.out / "scene.glb"),
                report=str(args.out / "report.json"),
                parts=len(parts),
                triangles_saved=report["triangles_saved"],
            )
        )
    )
    return 0
