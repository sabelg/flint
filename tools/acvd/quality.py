"""Scene-preserving QEM inputs and matched-view perceptual comparison."""
import copy
import json
import math
from pathlib import Path
import tempfile


def qem_attributes(scene, item, points, indices, args, dest):
    from collections import Counter, defaultdict

    attrs = {name: scene.rows(index) for name, index in item["attributes"].items()}
    if any(len(rows) != len(points) for rows in attrs.values()):
        raise ValueError("all vertex attributes must match the position count")
    locked = set(args.pin)
    if any(i < 0 or i >= len(points) for i in locked):
        raise ValueError("invalid pin")
    # Duplicated positions are distinct wedges on a UV, shading or skin seam.
    groups = defaultdict(list)
    for i, p in enumerate(points):
        groups[p].append(i)
    for group in groups.values():
        if len(group) > 1:
            locked.update(group)
    if args.lock_boundary:
        edges = Counter(
            tuple(sorted(e))
            for a, b, c in zip(indices[::3], indices[1::3], indices[2::3])
            for e in ((a, b), (b, c), (c, a))
        )
        locked.update(v for e, n in edges.items() if n == 1 for v in e)

    def values(name, width):
        if name not in attrs:
            return [(0,) * width] * len(points)
        acc = scene.entry("accessors", item["attributes"][name])
        rows = attrs[name]
        if any(len(row) != width or not all(map(math.isfinite, row)) for row in rows):
            raise ValueError(f"invalid {name} values")
        if not acc.get("normalized"):
            return rows
        limits = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}
        scale = limits[acc["componentType"]]
        return [tuple(max(-1, x / scale) for x in row) for row in rows]

    with dest.open("w") as f:
        for i, (uv, n) in enumerate(zip(values("TEXCOORD_0", 2), values("NORMAL", 3))):
            print(int(i in locked), *uv, *n, file=f)
    return locked


def isolate(scene, item, node, primitive):
    if node is None:
        return item
    n = scene.entry("nodes", node)
    old = scene.entry("meshes", n["mesh"])
    if old["primitives"][primitive] is not item:
        raise ValueError("--node must instance the selected mesh")
    if sum(other.get("mesh") == n["mesh"] for other in scene.doc["nodes"]) > 1:
        dup = copy.deepcopy(old)
        n["mesh"] = len(scene.doc["meshes"])
        scene.doc["meshes"].append(dup)
        return dup["primitives"][primitive]
    return item


def compare_frames(args, kernel):
    from PIL import Image

    if args.out.exists():
        raise ValueError("choose a new output directory for frame comparison")
    if not 1 <= args.ppd <= 300:
        raise ValueError("ppd must be between 1 and 300")
    files = sorted(p.name for p in args.input.glob("*.png"))
    if not files or files != sorted(p.name for p in args.target.glob("*.png")):
        raise ValueError("inputs must contain identical, nonempty sets of PNG frame names")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp)
        export = work / "frames"
        export.mkdir()
        scores = []
        for name in files:
            with Image.open(args.input / name) as a, Image.open(args.target / name) as b:
                if a.size != b.size:
                    raise ValueError("frame sizes differ")
                regions = {"full_image": (0, 0, *a.size)}
                for spec in args.region:
                    label, coords = spec.split("=", 1)
                    bounds = tuple(map(int, coords.split(",")))
                    if (
                        not label.isidentifier()
                        or label in regions
                        or len(bounds) != 4
                        or not (
                            0 <= bounds[0] < bounds[2] <= a.width
                            and 0 <= bounds[1] < bounds[3] <= a.height
                        )
                    ):
                        raise ValueError("region must be a unique name and valid pixel rectangle")
                    regions[label] = bounds
                for label, rect in regions.items():
                    ref = a.crop(rect).convert("RGB")
                    test = b.crop(rect).convert("RGB")
                    (work / "a.rgb").write_bytes(ref.tobytes())
                    (work / "b.rgb").write_bytes(test.tobytes())
                    kernel(
                        "flip",
                        work / "a.rgb",
                        work / "score.json",
                        work / "b.rgb",
                        *ref.size,
                        args.ppd,
                        work / "heat.rgb",
                    )
                    score = json.loads((work / "score.json").read_text())["mean"]
                    heat = f"{Path(name).stem}.{label}.png"
                    Image.frombytes("RGB", ref.size, (work / "heat.rgb").read_bytes()).save(
                        export / heat
                    )
                    scores.append(dict(frame=name, region=label, mean=score, heatmap=heat))
        report = dict(
            metric="LDR-FLIP",
            pixels_per_degree=args.ppd,
            frames=scores,
            worst=max(scores, key=lambda row: row["mean"]),
        )
        (export / "report.json").write_text(json.dumps(report, indent=2))
        export.rename(args.out)
        print(json.dumps(report))
    return 0
