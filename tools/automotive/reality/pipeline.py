"""Run a single reviewed stationary RGB-D state with train-only geometry and a frozen holdout."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import gaussian
from reality import atlas, fusion


def read_capture(base):
    manifest = json.loads((base / "metadata/manifest-v2.json").read_text())
    frames = manifest["frames"]
    if not manifest.get("id") or not frames or not manifest.get("license"):
        raise ValueError("Missing identity, permissions or evidence")
    seen = set()
    for i, row in enumerate(frames):
        if (
            row["group"] != "exterior-closed"
            or row.get("id", manifest["id"]) != manifest["id"]
        ):
            raise ValueError("Never fuse unrelated subjects or capture states")
        # The shared Gaussian preparer currently reserves every tenth view from index 4.
        if row["role"] != ("validation" if i % 10 == 4 else "training"):
            raise ValueError("Capture disagrees with the shared validation split")
        if row["size"][0] * 3 != row["size"][1] * 4:
            raise ValueError("Expected upright 4:3 RGB")
        if Path(row["source"]).name != row["source"] or not row["source"].endswith(
            ".jpg"
        ):
            raise ValueError("Expected a JPEG basename")
        for key in ("image", "pose", "depth", "confidence"):
            part = row[key]
            path = (base / part["path"]).resolve()
            if not path.is_relative_to(base.resolve()):
                raise ValueError("Invalid evidence path")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != part["sha256"]:
                    raise ValueError("Evidence changed")
        if row["image"]["sha256"] in seen:
            raise ValueError("Duplicate RGB frame")
        seen.add(row["image"]["sha256"])
    if len(frames) < 10:
        raise ValueError("Insufficient camera samples")
    return frames


def prepare(root, config):
    read_capture(root)
    name = config["run"]
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("Invalid run name")
    dest = root / "exports" / (name + ".glb")
    if dest.exists():
        raise FileExistsError(dest)
    fusion.run(root, config)
    atlas.bake(root, name, dest, config.get("tiles", 5))


def optimize(root, run, output, brush, steps, frames=None):
    rows = read_capture(root)
    cameras = root / "derived/frames" / (frames or run) / "cameras.json"
    records = json.loads(cameras.read_text())
    if [(r["source"], r["role"]) for r in rows] != [
        (r["source"], r["role"]) for r in records
    ]:
        raise ValueError("Changed camera split")
    mesh = root / "derived/meshes" / run / "surface.ply"
    dest = root / "derived/gaussians" / output
    dest.mkdir()
    gaussian.prepare(cameras, mesh, dest, 960)
    exports = dest / "exports"
    exports.mkdir()
    cmd = [
        str(brush.resolve()),
        str((dest / "data").resolve()),
        "--total-steps",
        str(steps),
        "--max-resolution",
        "960",
        "--sh-degree",
        "1",
        "--seed",
        "42",
        "--max-splats",
        "210000",
        "--refine-every",
        "100",
        "--export-every",
        "1000",
        "--eval-every",
        "1000",
        "--eval-save-to-disk",
        "--export-path",
        str(exports.resolve()),
        "--export-name",
        "capture_{iter}.ply",
    ]
    (dest / "command.json").write_text(json.dumps(cmd))
    start = time.monotonic()
    with (dest / "train.log").open("x") as log:
        subprocess.run(cmd, check=True, cwd=dest, stdout=log, stderr=subprocess.STDOUT)
    (dest / "timing.json").write_text(json.dumps({"seconds": time.monotonic() - start}))
    prefix = root / "exports" / output
    a, b = Path(str(prefix) + ".splat"), Path(str(prefix) + ".shbin")
    if a.exists() or b.exists():
        raise FileExistsError(prefix)
    gaussian.export(exports / f"capture_{steps}.ply", a, b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("--brush", type=Path)
    p.add_argument("--steps", type=int, default=9000, choices=range(1000, 31000, 1000))
    options = p.parse_args()
    config = json.loads(options.config.read_text())
    prepare(options.root, config)
    if options.brush:
        optimize(
            options.root, config["run"], config["run"], options.brush, options.steps
        )
