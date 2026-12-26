"""Reference views, named GLB finishes and matched candidate comparisons."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import fcntl
import tempfile
import time

from acvd.scene import Scene
from . import GALLERY
from flint_cli import (
    ROOT,
    _compile_mojo_incremental,
    _collect_transitive_flint_deps,
    _resolve_mojo_env,
)
from .jobs import write_json, durable, resolve, identity, provider_quote
from .review_render import browser, open_plate, frames, frame_latency


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def change_finish(source, material, roughness, metallic, destination):
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (roughness, metallic)):
        raise ValueError("Finish values must be between zero and one")
    scene = Scene.read(source)
    matches = [m for m in scene.doc.get("materials", []) if m.get("name") == material]
    if not matches:
        raise ValueError(f"No material named {material} in this GLB")
    for m in matches:
        pbr = m.setdefault("pbrMetallicRoughness", {})
        pbr.update(roughnessFactor=roughness, metallicFactor=metallic)
    destination.parent.mkdir(parents=True, exist_ok=True)
    durable(destination, scene.encode())


def score(image, silhouette, reference, reference_mask):
    from PIL import ImageChops, ImageStat

    intersection = ImageChops.darker(silhouette, reference_mask)
    union = ImageChops.lighter(silhouette, reference_mask)
    iou = intersection.histogram()[255] / max(1, union.histogram()[255])
    difference = ImageChops.difference(image, reference)
    appearance = 1 - statistics.mean(ImageStat.Stat(difference, mask=union).mean) / 255
    return {"silhouetteIoU": round(iou, 5), "appearance": round(appearance, 5)}


def lighting(c, project, brief):
    light = project["light"]
    pos = [a + b for a, b in zip(brief["shelfPosition"], light["offset"])]
    c.evaluate(
        f"v.addPlacementLight(...{json.dumps(pos)},...{json.dumps(light['color'])},{light['power']},{light['radius']});tick()"
    )


def reference(args):
    project = json.loads((args.project / "project.json").read_text())
    brief = json.loads(args.brief.read_text())
    asset = next(a for a in project["assets"] if a["id"] == brief["asset"])
    mesh = args.project / asset["mesh"]
    dest = args.out
    if not brief.get("views") or any(
        not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", name) for name in brief["views"]
    ):
        raise ValueError("Use named camera views with filesystem-safe identifiers")
    if dest.exists():
        raise ValueError("Choose a new reference directory to preserve existing references")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, browser(args.project) as (c, url):
        stage = Path(tmp) / "capture"
        stage.mkdir()
        env = project["environment"]["desktop"]["page"]
        open_plate(c, url, env, 560, 440)
        lighting(c, project, brief)
        size, views = frames(c, brief, mesh)
        for name, (image, silhouette) in views.items():
            image.save(stage / f"{name}.png")
            silhouette.save(stage / f"{name}-mask.png")
        mobile = project["environment"]["mobile"]["page"]
        open_plate(c, url, mobile, 390, 310, True)
        lighting(c, project, brief)
        mobile_view = "aisle" if "aisle" in brief["views"] else next(iter(brief["views"]))
        _, phone = frames(c, {**brief, "views": {mobile_view: brief["views"][mobile_view]}}, mesh)
        phone[mobile_view][0].save(stage / "mobile.png")
        phone[mobile_view][1].save(stage / "mobile-mask.png")
        record = dict(
            mobilePlateSha256=sha(args.project / mobile),
            mobileViewport=[390, 310],
            mobileView=mobile_view,
            brief=brief,
            dimensionsMetres=size,
            meshSha256=sha(mesh),
            plateSha256=sha(args.project / env),
            light=project["light"],
            viewport=[560, 440],
            source="Authored Fern Exchange mesh",
            files={p.name: sha(p) for p in stage.iterdir()},
        )
        write_json(stage / "identity.json", record)
        stage.rename(dest)


def prop_generator():
    entry = ROOT / "examples/sketches/fern_exchange/stall_props.mojo"
    binary = ROOT / "build/flint-furnish-props"
    binary.parent.mkdir(parents=True, exist_ok=True)
    mojo, env = _resolve_mojo_env(ROOT)
    with binary.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sources = [
            *_collect_transitive_flint_deps(entry, ROOT / "src"),
            entry.with_name("craft.mojo"),
        ]
        newest = max(p.stat().st_mtime for p in sources)
        ok, _, error, _ = _compile_mojo_incremental(mojo, entry, binary, "-O3", env, newest, 0)
        if not ok:
            raise ValueError(error)
    return binary, env


def preflight(items, brief, baseline, args):
    references = []
    for name in brief["views"]:
        filename = name + ".png"
        references.append(
            dict(
                view=name,
                path=str((args.reference / filename).resolve()),
                sha256=baseline["files"][filename],
            )
        )
    asset = dict(
        id=brief["asset"],
        asset=brief["asset"],
        variant=None,
        prompt=brief["brief"],
        referenceHashes={r["view"]: r["sha256"] for r in references},
    )
    pending = {}
    for item in items:
        if "adapter" not in item:
            continue
        provider = item.get("provider")
        if not provider or provider in pending:
            raise ValueError("Each adapter needs its own provider/model identifier")
        key, spec = identity(provider, asset)
        folder = args.cache.resolve() / key
        journal = folder / "job.json"
        if journal.exists():
            record = json.loads(journal.read_text())
            quote = 0 if record["state"] == "ready" else record["credits"]
        else:
            payload = dict(
                key=key,
                provider=provider,
                asset=spec,
                references=references,
                output_path=str(folder / "incoming.glb"),
            )
            quote = provider_quote((args.candidates.parent / item["adapter"]).resolve(), payload)
        pending[provider] = quote
    if sum(pending.values()) > args.max_credits:
        raise ValueError(
            f"Combined quotes of {sum(pending.values())} credits exceed the comparison cap"
        )
    return asset, references, pending


def compare(args):
    from PIL import Image

    project = json.loads((args.project / "project.json").read_text())
    baseline = json.loads((args.reference / "identity.json").read_text())
    brief = baseline["brief"]
    spec = json.loads(args.candidates.read_text())
    items = spec["candidates"]
    regions = json.loads(args.regions.read_text()) if getattr(args, "regions", None) else None
    if regions and regions["view"] not in brief["views"]:
        raise ValueError("Choose a region view present in the reference")
    if len(items) < 2 or len({item["name"] for item in items}) != len(items):
        raise ValueError("Supply at least two uniquely named candidates")
    if any(not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", item["name"]) for item in items):
        raise ValueError("Use filesystem-safe candidate identifiers")
    if not math.isfinite(args.max_credits) or args.max_credits < 0:
        raise ValueError("Invalid total spending cap")
    for name, expected in baseline["files"].items():
        if sha(args.reference / name) != expected:
            raise ValueError("Reference checksum changed: " + name)
    desktop = project["environment"]["desktop"]["page"]
    if (
        sha(args.project / desktop) != baseline["plateSha256"]
        or project["light"] != baseline["light"]
    ):
        raise ValueError("The reference lighting or desktop plate has changed")
    mobile = project["environment"]["mobile"]["page"]
    if sha(args.project / mobile) != baseline["mobilePlateSha256"]:
        raise ValueError("The reference mobile plate has changed")
    if args.out.exists():
        raise ValueError("Choose a new comparison directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp, browser(args.project) as (c, url):
        stage = Path(tmp) / "comparison"
        stage.mkdir()
        rows = []
        asset, references, budgets = preflight(items, brief, baseline, args)
        generator = prop_generator() if any("generator" in i for i in items) else None
        for item in items:
            name = item["name"]
            output = stage / (name + ".glb")
            start = time.monotonic()
            credits = 0
            local = args.candidates.parent
            if "adapter" in item:
                provider = item["provider"]
                results = resolve(
                    [asset],
                    args.cache.resolve(),
                    provider,
                    (local / item["adapter"]).resolve(),
                    budgets[provider],
                    60,
                    references=references,
                )
                key, _ = identity(provider, asset)
                receipt = json.loads((args.cache / key / "job.json").read_text())
                credits = receipt["credits"]
                output.write_bytes(results[0][1].read_bytes())
                method = "provider adapter"
            elif "generator" in item:
                recipe = item["generator"]
                if recipe not in ("inspection-fine", "inspection-lean"):
                    raise ValueError("Unknown local generator")
                subprocess.run([generator[0], recipe, output], env=generator[1], check=True)
                method = recipe
            elif "finish" in item:
                finish = item["finish"]
                change_finish(
                    local / item["source"],
                    finish["material"],
                    finish["roughness"],
                    finish["metallic"],
                    output,
                )
                method = "local material recipe"
            else:
                output.write_bytes((local / item["source"]).read_bytes())
                method = "imported GLB"
            elapsed = round(time.monotonic() - start, 4)
            open_plate(c, url, desktop, *baseline["viewport"])
            lighting(c, project, brief)
            size, views = frames(c, brief, output)
            scores = {}
            for key, (frame, silhouette) in views.items():
                frame.save(stage / f"{name}-{key}.webp", lossless=True)
                scores[key] = score(
                    frame,
                    silhouette,
                    Image.open(args.reference / f"{key}.png").convert("RGB"),
                    Image.open(args.reference / f"{key}-mask.png").convert("L"),
                )
            mobile_view = baseline["mobileView"]
            open_plate(c, url, mobile, *baseline["mobileViewport"], True)
            lighting(c, project, brief)
            _, phone = frames(
                c, {**brief, "views": {mobile_view: brief["views"][mobile_view]}}, output
            )
            mobile_score = score(
                *phone[mobile_view],
                Image.open(args.reference / "mobile.png").convert("RGB"),
                Image.open(args.reference / "mobile-mask.png").convert("L"),
            )
            phone[mobile_view][0].save(stage / f"{name}-mobile.webp", lossless=True)
            samples = frame_latency(c, brief["views"][mobile_view])
            threshold = brief["thresholds"]
            dimension_error = max(abs(a - b) for a, b in zip(size, baseline["dimensionsMetres"]))
            passed = dimension_error <= threshold["dimensionToleranceMetres"] and all(
                s["silhouetteIoU"] >= threshold["minimumViewIoU"]
                and s["appearance"] >= threshold["minimumAppearance"]
                for s in [*scores.values(), mobile_score]
            )
            rows.append(
                dict(
                    name=name,
                    method=method,
                    quotedCredits=credits,
                    acquisitionSeconds=elapsed,
                    bytes=output.stat().st_size,
                    sha256=sha(output),
                    dimensionsMetres=size,
                    dimensionErrorMetres=dimension_error,
                    views=scores,
                    mobileView=mobile_score,
                    passed=passed,
                    mobileFrameMedianMs=round(statistics.median(samples), 2),
                    mobileFrameSamplesMs=samples,
                )
            )
            if regions:
                from .parts import score_parts
                parts = score_parts(
                    *views[regions["view"]], regions, args.reference, output, stage / f"{name}-parts"
                )
                rows[-1]["parts"] = parts
                rows[-1]["passed"] = passed and parts["passed"]
        write_json(
            stage / "report.json",
            dict(
                brief=brief["brief"],
                referenceSha256=baseline["meshSha256"],
                thresholds=brief["thresholds"],
                timing="390 × 310 Chrome emulation, SwiftShader WebGL2; 12 synchronized moving-camera frames",
                candidates=rows,
            ),
        )
        stage.rename(args.out)


def finish(args):
    if args.out.exists():
        raise ValueError("Choose a new output GLB to preserve the source")
    change_finish(args.source, args.material, args.roughness, args.metallic, args.out)


def add_commands(subs):
    p = subs.add_parser("finish", help="Revise one named GLB material")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--material", required=True)
    p.add_argument("--roughness", type=float, required=True)
    p.add_argument("--metallic", type=float, required=True)
    p.set_defaults(run=finish)
    p = subs.add_parser("reference", help="Capture a versioned visual baseline")
    p.add_argument("--project", type=Path, default=GALLERY)
    p.add_argument("--brief", type=Path, default=GALLERY / "review/brief.json")
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(run=reference)
    p = subs.add_parser("compare", help="Compare candidate GLBs against one reference and brief")
    p.add_argument("--project", type=Path, default=GALLERY)
    p.add_argument("--reference", type=Path, default=GALLERY / "review/approved")
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--regions", type=Path, help="Include named part scores in candidate acceptance")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("build/furnish-cache"))
    p.add_argument("--max-credits", type=float, default=0)
    p.set_defaults(run=compare)
