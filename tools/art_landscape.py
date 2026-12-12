#!/usr/bin/env python3
"""Author Alder Pass landscape takes and inspect their visible layers with Flint."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from flint_cli import _resolve_mojo_env
from render_sequence import resolve_job

ROOT = Path(__file__).resolve().parent.parent
SHOT = ROOT / "examples/sketches/alder_pass"
CACHE = ROOT / "build/art-landscape"
SOLOS = ["beauty", "ridge", "canopy", "mist", "moss"]


def control(label, unit, low, high, step, default):
    return dict(label=label, unit=unit, min=low, max=high, step=step, default=default,
                type="integer" if unit == "seed" else "number")


CONTROLS = {
    "ridge_height_m": control("Wooded ridge elevation offset", "m", -6, 12, 0.25, 0),
    "valley_width_m": control("Valley floor width offset", "m", -12, 24, 0.5, 0),
    "canopy_scale": control("Montane spruce height", "multiplier", 0.25, 2.5, 0.05, 1),
    "mist_height_m": control("Pooled mist elevation offset", "m", -6, 8, 0.25, 0),
    "moss_growth_years": control("Outcrop moss growth", "years", 0, 30, 0.5, 12),
    "seed": control("Moss colony seed", "seed", 0, 65535, 1, 184),
}


PATINA = {
    "patina_amount": control("Copper oxidation", "fraction", 0, 1, 0.05, 0.5),
    "seed": control("Oxidation pattern seed", "seed", 0, 65535, 1, 184),
}


def normalized(path, controls=CONTROLS):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Recipe must be a JSON object")
    unknown = value.keys() - controls.keys()
    if unknown:
        raise ValueError("Unknown controls: " + ", ".join(sorted(unknown)))
    result = {}
    for name, desc in controls.items():
        v = value.get(name, desc["default"])
        if type(v) not in (int, float) or not desc["min"] <= v <= desc["max"] or not math.isfinite(v):
            raise ValueError(f'{name} must be between {desc["min"]} and {desc["max"]}')
        if desc["type"] == "integer" and type(v) is not int:
            raise ValueError(f"{name} must be an integer")
        result[name] = int(v) if desc["type"] == "integer" else float(v)
    return result


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def content(paths):
    return [(str(p.relative_to(ROOT)), digest_file(p)) for p in sorted(paths) if p.is_file()]


@contextmanager
def cached(parent, identifier):
    """Single writer per content key. Failed builds leave no partial cache entry."""
    parent.mkdir(exist_ok=True, parents=True)
    dest = parent / identifier
    with (parent / (identifier + ".lock")).open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if dest.is_dir():
            yield dest, True
            return
        with tempfile.TemporaryDirectory(dir=parent) as stage:
            folder = Path(stage) / "result"
            folder.mkdir()
            yield folder, False
            folder.rename(dest)


def run(command, env=None):
    p = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout).strip())
    return p.stdout


def binaries():
    mojo, env = _resolve_mojo_env(ROOT)
    sources = {"author": SHOT / "build_overlook.mojo", "finish": SHOT / "finish_overlook.mojo",
               "worker": ROOT / "tools/render_sequence.mojo"}
    shared = content((ROOT / "src").rglob("*.mojo")) + content(SHOT.glob("*.mojo"))
    identifier = key(shared, content([sources["worker"]]), str(mojo), run([mojo, "--version"], env))
    parent = CACHE / "tools"
    with cached(parent, identifier) as (folder, hit):
        if not hit:
            for name, source in sources.items():
                run([mojo, "build", source, "-I", SHOT, "-I", "src", "-I", "tests", "-O3",
                     "--fp-mode", "contract=off", "--Werror", "-o", folder / name], env)
    return parent / identifier


def geometry(recipe, bins):
    maps = (SHOT / "materials", SHOT.parent / "three_rivers/materials")
    identifier = key(recipe, digest_file(bins / "author"),
                     content(p for folder in maps for p in folder.rglob("*")))
    parent = CACHE / "geometry"
    with cached(parent, identifier) as (folder, hit):
        if not hit:
            path = folder / "recipe.json"
            path.write_text(json.dumps(recipe))
            log = run([bins / "author", folder / "scene.glb", "--landscape", path])
            if not (folder / "scene.glb.moss").stat().st_size:
                raise ValueError("Author emitted an empty moss mask")
            (folder / "author.log").write_text(log)
    return parent / identifier, hit


def raw_sample(scene, bins, frame, width, shot):
    height = 2 * round(width * shot["height"] / shot["width"] / 2)
    if not 64 <= height <= 4096:
        raise ValueError("The pinned aspect ratio requires a different preview width")
    job = dict(shot, scene=str(scene), width=width, height=height)
    renderer = ROOT / "tools/render_sequence.py"
    identifier = key(job, frame, digest_file(bins / "worker"), digest_file(renderer),
                     digest_file(Path(job["sequence"])), digest_file(Path(job["environment"])) if job.get("environment") else None)
    parent = CACHE / "raw"
    with cached(parent, identifier) as (folder, hit):
        if not hit:
            path = folder / "job.json"
            path.write_text(json.dumps(job))
            run([sys.executable, renderer, bins / "worker", path, folder / "capture",
                 "--sample", str(frame), "--frames-only"])
    return parent / identifier / "capture", hit


def patina_variant(recipe, dest):
    fern = SHOT.parent / "fern_exchange"
    mojo, env = _resolve_mojo_env(ROOT)
    identifier = key(content((ROOT / "src").rglob("*.mojo")), content(fern.glob("*.mojo")),
                     str(mojo), run([mojo, "--version"], env))
    with cached(CACHE / "tools", identifier) as (folder, hit):
        if not hit:
            for binary, filename in (("bake", "patina_variant.mojo"), ("fern", "main.mojo")):
                run([mojo, "build", fern / filename, "-I", fern, "-I", "src", "-I", "tests", "-O3",
                     "--fp-mode", "contract=off", "--Werror", "-o", folder / binary], env)
    bins = CACHE / "tools" / identifier
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        result = Path(tmp) / "material"
        result.mkdir()
        path = result / "recipe.json"
        path.write_text(json.dumps(recipe, indent=2)+"\n")
        run([bins / "bake", path, fern / "iron-wear.jpg", result])
        preview = result / "preview.png"
        run([bins / "fern", "--shots", "--out", preview],
            dict(env, FLINT_FERN_PATINA_DIR=str(result), FLINT_FORCE_TIER0="1"))
        receipt = dict(scene="Fern Exchange", material="Bronze and patinated iron", recipe=recipe,
                       source_sha256=digest_file(fern / "iron-wear.jpg"),
                       maps={name: digest_file(result / name) for name in ("albedo.png", "orm.png", "mask.png")},
                       preview_sha256=digest_file(preview), camera="Fern Exchange opening shot", lighting="overcast_studio")
        (result / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
        result.rename(dest)
    return receipt


def execute(args):
    if args.action == "schema":
        return dict(scene="Alder Pass", controls=CONTROLS, solos=SOLOS, materials={"fern-exchange": PATINA})
    recipe = normalized(args.recipe, PATINA if args.action == "patina" else CONTROLS)
    dest = args.output.resolve()
    if dest.exists():
        raise ValueError(f"Output already exists: {dest}")
    if args.action == "patina":
        return patina_variant(recipe, dest)
    if args.action == "preview":
        if args.width % 32 or not 160 <= args.width <= 1920:
            raise ValueError("Preview width must be a multiple of 32 from 160 to 1920")
        shot, count = resolve_job(args.job.resolve(strict=True))
        if shot["fps"] != json.loads(Path(shot["sequence"]).read_text())["fps"]:
            raise ValueError("The landscape finish needs the Director frame rate")
        if shot["placements"] or shot.get("bindings"):
            raise ValueError("The landscape depth preview needs baked transforms")
        if not 0 <= args.frame < count:
            raise ValueError(f"Frame must be from 0 to {count-1}")
    bins = binaries()
    geometry_recipe = recipe.copy()
    if args.action == "preview":
        geometry_recipe["mist_height_m"] = 0.0
    scene, geometry_hit = geometry(geometry_recipe, bins)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        if args.action == "export":
            copy = stage / "scene.glb"
            shutil.copyfile(scene / "scene.glb", copy)
            os.link(copy, dest)
            return dict(scene=str(dest), recipe=recipe, sha256=digest_file(dest))
        capture, raw_hit = raw_sample(scene / "scene.glb", bins, args.frame, args.width, shot)
        path = stage / "review.json"
        path.write_text(json.dumps(dict(solo=args.solo, mist_height_m=recipe["mist_height_m"],
                                        mask_path=str(scene / "scene.glb.moss"))))
        result = stage / "result"
        result.mkdir()
        frame = str(args.frame)
        run([bins / "finish", scene / "scene.glb", shot["sequence"], capture / "frames",
             result, frame, frame, "natural", path])
        (result / f"{frame}.png").rename(result / "preview.png")
        receipt = dict(scene="Alder Pass", recipe=recipe, frame=args.frame, solo=args.solo,
                       preview_sha256=digest_file(result / "preview.png"), raw_key=capture.parent.name,
                       geometry_key=scene.name, geometry_cache_hit=geometry_hit, raw_cache_hit=raw_hit,
                       width=args.width, height=json.loads((capture / "render.json").read_text())["height"],
                       sequence_sha256=digest_file(Path(shot["sequence"])), author=(scene / "author.log").read_text().splitlines())
        (result / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
        result.rename(dest)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("schema")
    for name in ("export", "preview", "patina"):
        sub = actions.add_parser(name)
        sub.add_argument("recipe", type=Path)
        sub.add_argument("output", type=Path)
        if name == "preview":
            sub.add_argument("--job", type=Path, default=SHOT / "natural-light.json", help="use this saved camera and lighting")
            sub.add_argument("--frame", type=int, default=106)
            sub.add_argument("--width", type=int, default=768)
            sub.add_argument("--solo", choices=SOLOS, default="beauty")
    try:
        print(json.dumps(execute(parser.parse_args()), indent=2))
    except (OSError, ValueError, RuntimeError) as err:
        parser.exit(1, str(err)+"\n")


if __name__ == "__main__":
    main()
