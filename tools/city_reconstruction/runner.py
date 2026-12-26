"""Build, review and reuse articulated districts from agent-editable city recipes."""

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import uuid
import zipfile

from .building import BASE, BOUNDS, compile_building, style, number
from .evidence import ground, osm_address, osm_bbox, references, retrieve
from .review import export_review

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def load(path):
    return json.loads(Path(path).read_text())


def native():
    from flint_cli import _resolve_mojo_env, _collect_transitive_flint_deps

    src = HERE / "compiler.mojo"
    binary = ROOT / "build/flint-city-reconstruct"
    binary.parent.mkdir(exist_ok=True)
    mojo, env = _resolve_mojo_env(ROOT)
    with (binary.parent / "city-reconstruct-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        deps = [src, *_collect_transitive_flint_deps(src, ROOT / "src")]
        if (
            not binary.exists()
            or max(f.stat().st_mtime for f in deps) > binary.stat().st_mtime
        ):
            pending = binary.with_suffix(".pending")
            subprocess.run(
                [
                    mojo,
                    "build",
                    src,
                    "-I",
                    ROOT / "src",
                    "-I",
                    ROOT / "tests",
                    "-O3",
                    "--fp-mode",
                    "contract=off",
                    "--Werror",
                    "-o",
                    pending,
                ],
                env=env,
                check=True,
            )
            os.replace(pending, binary)
    return binary


def agent(command, job, folder):
    proc = subprocess.run(
        shlex.split(command),
        cwd=folder,
        input=json.dumps(job),
        text=True,
        capture_output=True,
        timeout=600,
    )
    if proc.returncode:
        raise ValueError(f"agent exited {proc.returncode}: {proc.stderr[-500:]}")
    return json.loads(proc.stdout)


def solve(spec, recipe, folder, compiler, evidence, args):
    views = [
        {**v, "file": str(folder / v["file"])}
        for v in evidence
        if v.get("file") and v.get("camera")
    ]
    job = {
        "task": "Write a facade for this building using the source evidence. Output exactly one JSON object with facade as a key. Optional keys are faces, zones and entrance. Exclude all schema documentation, feedback, dimensions and identifiers from your response. Omit unsupported or uncertain fields.",
        "schema": {
            "facade": BASE,
            "faces": {"0": "partial facade override"},
            "entrance": "outer edge index",
            "zones": [{"levels": spec["levels"], "height": spec["height"], "scale": 1}],
            "ornament": {
                "name": "cornice",
                "u": 0.5,
                "v": 0.95,
                "width": 0.95,
                "height": 0.04,
                "projection": 0.12,
            },
            "profile": "Optional ornament.profile has outer and hole rings of local XY coordinates in [-0.5,0.5], extruded by projection.",
            "parameter_bounds": BOUNDS,
        },
        "spec": spec,
        "evidence": evidence,
    }
    audit = []
    feedback = []
    render = []
    for r in range(args.rounds):
        try:
            if args.agent:
                recipe = agent(
                    args.agent,
                    {
                        **job,
                        "candidate": recipe,
                        "feedback": feedback,
                        "round": r + 1,
                        "renders": render,
                    },
                    folder,
                )
            assembly = compile_building(spec, recipe)
            write(folder / "assembly.json", assembly)
            write(
                folder / "classes.json", {p["id"]: p["kind"] for p in assembly["parts"]}
            )
            subprocess.run(
                [compiler, "bake", folder / "assembly.json", folder / "building.glb"],
                check=True,
            )
            render = export_review(folder, assembly, spec, views, compiler)
            if not render[0]["visible_pixels"]:
                raise ValueError("empty review render")
            defects = []
            if args.critic:
                review = agent(
                    args.critic,
                    {
                        "task": "Review geometry and appearance using the enclosed evidence and render files. Return JSON with defects, a list of concrete defects; an empty list means accepted.",
                        "spec": spec,
                        "evidence": evidence,
                        "renders": render,
                        "recipe": recipe,
                    },
                    folder,
                )
                defects = review["defects"]
                if not isinstance(defects, list) or not all(
                    isinstance(s, str) and s for s in defects
                ):
                    raise ValueError("critic returned invalid defects")
            audit.append(
                {
                    "round": r + 1,
                    "recipe": recipe,
                    "checks": assembly["checks"],
                    "defects": defects,
                }
            )
            if not defects:
                write(folder / "recipe.json", recipe)
                write(
                    folder / "review.json",
                    {"rounds": audit, "views": render, "critic": bool(args.critic)},
                )
                with zipfile.ZipFile(
                    folder / "building.urdf.zip", "w", zipfile.ZIP_DEFLATED
                ) as pack:
                    for asset in [
                        folder / "building.urdf",
                        *sorted(folder.glob("slab-*.obj")),
                    ]:
                        pack.write(asset, asset.name)
                return assembly["checks"]
            feedback = defects
        except (ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
            feedback = [str(exc)]
            audit.append({"round": r + 1, "defects": feedback})
        if not args.agent:
            break
    raise ValueError(f"{spec['id']} failed verification: {feedback}")


def context_parts(features):
    parts = []

    def box(id, kind, pivot, size, yaw, tint):
        parts.append(
            dict(
                id=id,
                kind=kind,
                pivot=pivot,
                size=size,
                offset=[0, 0, 0],
                yaw=yaw,
                color=tint,
            )
        )

    for i, f in enumerate(features):
        pts = f["points"]
        t = f["tags"]
        if f["kind"] == "road":
            width = float(t.get("width", 4))
            if not math.isfinite(width) or width <= 0:
                raise ValueError("invalid road width")
            for k, ((x, z), (u, v)) in enumerate(zip(pts, pts[1:])):
                length = math.hypot(u - x, v - z)
                if length > 0:
                    box(
                        f"road_{i}_{k}",
                        "road",
                        [(x + u) / 2, -0.07, (z + v) / 2],
                        [length, 0.1, width],
                        math.atan2(z - v, u - x),
                        0xFF585D60,
                    )
        else:
            x, z = pts[0]
            if t.get("amenity", t.get("kind")) == "bench":
                box(
                    f"seat_{i}", "bench", [x, 0.48, z], [1.5, 0.12, 0.48], 0, 0xFFA3784D
                )
                for k, dx in enumerate([-0.57, 0.57]):
                    box(
                        f"leg_{i}_{k}",
                        "bench",
                        [x + dx, 0.21, z],
                        [0.12, 0.42, 0.38],
                        0,
                        0xFF404443,
                    )
            else:
                box(
                    f"pole_{i}",
                    "street_lamp",
                    [x, 1.6, z],
                    [0.095, 3.2, 0.095],
                    0,
                    0xFF3D514F,
                )
                box(
                    f"lamp_{i}",
                    "street_lamp",
                    [x, 3.34, z],
                    [0.34, 0.28, 0.34],
                    0,
                    0xFFF8DA9C,
                )
    return parts


def evolve(districts, out, merger=None, baseline=None):
    comparison = {}
    if baseline:
        for b in load(baseline)["buildings"]:
            comparison[b["id"]] = load(baseline.parent / b["folder"] / "recipe.json")
    groups = defaultdict(list)
    for district in districts:
        manifest = load(district)
        for b in manifest["buildings"]:
            folder = district.parent / b["folder"]
            spec = load(folder / "spec.json")
            recipe = load(folder / "recipe.json")
            compile_building(spec, recipe)
            if not load(folder / "review.json")["rounds"][-1]["defects"]:
                groups[spec["usage"]].append((spec, style(recipe.get("facade", {}))))
    library = {}
    for usage, records in groups.items():
        distinct = {r[0]["id"]: r for r in records}
        if len(distinct) < 2:
            continue
        styles = [r[1] for r in distinct.values()]
        merged = {
            **styles[0],
            **{k: statistics.median(s[k] for s in styles) for k in BOUNDS},
        }
        # Retain only recurring details. Re-test every merged family on its training sites.
        merged["ornaments"] = [
            o
            for o in styles[0]["ornaments"]
            if sum(o in s["ornaments"] for s in styles) >= 2
        ]
        if merger:
            with tempfile.TemporaryDirectory() as tmp:
                merged = style(
                    agent(
                        merger,
                        {
                            "task": "Merge recurring facade designs into one reusable facade parameter object for this building usage. Return only the facade parameters. Preserve recurring ornaments and fit every site.",
                            "usage": usage,
                            "strong": [s for _, s in distinct.values()],
                            "base": [comparison.get(k) for k in distinct],
                            "candidate": merged,
                            "parameter_bounds": BOUNDS,
                        },
                        Path(tmp),
                    )
                )
        for spec, _ in distinct.values():
            compile_building(spec, {"facade": merged, "entrance": entry_edge(spec)})
        library[usage] = {"facade": merged, "sites": sorted(distinct)}
    if not library:
        raise ValueError("need two verified buildings of the same usage")
    write(out, {"version": 1, "families": library})
    return {"library": str(out), "families": len(library)}


def entry_edge(spec):
    ring = spec["rings"][0]
    return max(
        range(len(ring)), key=lambda i: math.dist(ring[i], ring[(i + 1) % len(ring)])
    )


def build(args):
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    source = args.source
    data = (
        osm_address(args.address, args.span)
        if args.address
        else osm_bbox(args.bbox)
        if args.bbox
        else json.loads(retrieve(source))
        if source.startswith(("http://", "https://"))
        else load(source)
    )
    evidence = load(args.evidence) if args.evidence else {}
    recipes = load(args.recipes) if args.recipes else {}
    families = load(args.library)["families"] if args.library else {}
    compiler = native()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        assets = stage / "district"
        assets.mkdir()
        specs, context, origin = ground(data, args.coordinates, compiler, stage)
        known = {s["id"] for s in specs}
        if set(evidence) - known or set(recipes) - known:
            raise ValueError("unknown building ID in recipes or evidence")
        cache = folder / ".city-cache"
        cache.mkdir(exist_ok=True)
        version = hashlib.sha256()
        for path in [compiler, *sorted(HERE.glob("*.py"))]:
            version.update(path.read_bytes())

        def process(item):
            i, spec = item
            dest = assets / f"b{i}"
            dest.mkdir()
            ev = references(
                spec,
                evidence.get(spec["id"], []),
                args.evidence.parent if args.evidence else Path.cwd(),
                dest,
                args.fetch_evidence,
                args.aerial_service,
            )
            # Evidence-backed corrections are explicit, persisted and available to every agent.
            for e in ev:
                for k, v in e.get("measured", {}).items():
                    if k not in ("height", "levels") or not e.get("source"):
                        raise ValueError(
                            "measured evidence needs a source and height/levels"
                        )
                    if k == "levels" and (type(v) != int or not 1 <= v <= 300):
                        raise ValueError("invalid measured storeys")
                    if k == "height" and (
                        type(v) not in (int, float) or not 2.25 <= v <= 1500
                    ):
                        raise ValueError("invalid measured height")
                    spec[k] = v
                    spec["provenance"][k] = e["source"]
            if args.grounder and ev:
                result = agent(
                    args.grounder,
                    {
                        "task": "Ground this site's height and storey count in the attached evidence. Return accepted and rejected evidence indices with reasons. Supply measurements only where supported. Return empty measurements when uncertain.",
                        "spec": spec,
                        "evidence": ev,
                    },
                    dest,
                )
                accepted = result["accepted"]
                rejected = result["rejected"]
                if not isinstance(accepted, list) or not isinstance(rejected, list):
                    raise ValueError("invalid evidence decisions")
                ids = [v["index"] for v in [*accepted, *rejected]]
                if sorted(ids) != list(range(len(ev))) or any(
                    not isinstance(v.get("reason"), str) or not v["reason"]
                    for v in [*accepted, *rejected]
                ):
                    raise ValueError(
                        "grounder must account for every evidence record once"
                    )
                for item in result["measurements"]:
                    k = item["field"]
                    idx = item["evidence"]
                    value = item["value"]
                    if k not in ("height", "levels") or idx not in [
                        v["index"] for v in accepted
                    ]:
                        raise ValueError("measurement needs accepted evidence")
                    number(
                        value,
                        1 if k == "levels" else 2.25,
                        300 if k == "levels" else 1500,
                        k,
                    )
                    if k == "levels" and int(value) != value:
                        raise ValueError("invalid storey count")
                    spec[k] = int(value) if k == "levels" else value
                    spec["provenance"][k] = {
                        "source": ev[idx].get("source"),
                        "reason": item["reason"],
                        "method": "agent inference",
                    }
                write(dest / "grounding.json", result)
                write(dest / "retrieved-evidence.json", ev)
                ev = [ev[v["index"]] for v in accepted]
            write(dest / "spec.json", spec)
            write(dest / "evidence.json", ev)
            base = families.get(spec["usage"], {}).get("facade", {})
            recipe = {
                "facade": base,
                "entrance": entry_edge(spec),
                **recipes.get(spec["id"], {}),
            }
            signature = hashlib.sha256(
                json.dumps(
                    [
                        version.hexdigest(),
                        spec,
                        recipe,
                        ev,
                        args.agent,
                        args.critic,
                        args.rounds,
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            entry = cache / signature
            with (cache / (signature + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                receipt = (
                    load(entry / "receipt.json")
                    if (entry / "receipt.json").is_file()
                    else {}
                )
                valid = (
                    not args.rebuild
                    and receipt
                    and all(
                        (entry / k).is_file()
                        and hashlib.sha256((entry / k).read_bytes()).hexdigest() == v
                        for k, v in receipt["hashes"].items()
                    )
                )
                if valid:
                    for name in receipt["hashes"]:
                        shutil.copy2(entry / name, dest / name)
                    checks = receipt["checks"]
                else:
                    checks = solve(spec, recipe, dest, compiler, ev, args)
                    entry.mkdir(exist_ok=True)
                    hashes = {}
                    for file in dest.iterdir():
                        if file.is_file() and (
                            file.name.startswith(
                                ("building.", "slab-", "review", "camera-")
                            )
                            or file.name
                            in ("recipe.json", "assembly.json", "classes.json")
                        ):
                            shutil.copy2(file, entry / file.name)
                            hashes[file.name] = hashlib.sha256(
                                file.read_bytes()
                            ).hexdigest()
                    write(entry / "receipt.json", {"checks": checks, "hashes": hashes})
            xs, zs = zip(*spec["rings"][0])
            return {
                "id": spec["id"],
                "name": spec["name"],
                "folder": dest.name,
                "bounds": [min(xs), min(zs), max(xs), max(zs), spec["height"]],
                "checks": checks,
            }

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            buildings = list(pool.map(process, enumerate(specs)))
        overview = None
        if len(specs) > 24:
            masses = [
                dict(
                    id=f"site_{i}",
                    kind="mass",
                    rings=spec["rings"],
                    color=0xFFB3A997,
                    pivot=[0, 0, 0],
                    offset=[0, 0, 0],
                    size=[1, spec["height"], 1],
                    yaw=0,
                )
                for i, spec in enumerate(specs)
            ]
            write(assets / "overview.json", {"parts": masses})
            subprocess.run(
                [compiler, "bake", assets / "overview.json", assets / "overview.glb"],
                check=True,
            )
            overview = "overview.glb"
        street = context_parts(context)
        if street:
            write(assets / "streets.json", {"parts": street})
            subprocess.run(
                [compiler, "bake", assets / "streets.json", assets / "streets.glb"],
                check=True,
            )
        write(assets / "input.geojson", data)
        key = "district-" + uuid.uuid4().hex[:12]
        for b in buildings:
            b["folder"] = key + "/" + b["folder"]
        manifest = {
            "version": 1,
            "origin": origin,
            "coordinates": args.coordinates,
            "attribution": data.get("attribution", ""),
            "buildings": buildings,
            "overview": key + "/" + overview if overview else None,
            "context": key + "/streets.glb" if street else None,
        }
        # Publish immutable assets before replacing the district pointer. Readers of an older
        # manifest can finish loading their assets even during a concurrent rebuild.
        os.replace(assets, folder / key)
        for src, name in [
            (ROOT / "tools/sketch_glb.js", "sketch_glb.js"),
            (HERE / "viewer.html", "index.html"),
            (HERE / "viewer.js", "viewer.js"),
        ]:
            staged = stage / name
            shutil.copyfile(src, staged)
            os.replace(staged, folder / name)
        if args.portable or args.packed_portable:
            embedded = {
                "district.json": base64.b64encode(
                    json.dumps(manifest).encode()
                ).decode()
            }
            for path in (folder / key).rglob("*"):
                if path.is_file() and (
                    path.name
                    in {
                        "building.glb",
                        "streets.glb",
                        "overview.glb",
                        "recipe.json",
                        "classes.json",
                        "review.json",
                        "building.urdf.zip",
                    }
                    or path.name.startswith("review-")
                    and path.suffix == ".png"
                ):
                    embedded[path.relative_to(folder).as_posix()] = base64.b64encode(
                        path.read_bytes()
                    ).decode()
            html = (
                (HERE / "viewer.html")
                .read_text()
                .replace(
                    '<script src="sketch_glb.js"></script>',
                    '<script type="application/json" id="embedded">'
                    + json.dumps(embedded)
                    + "</script><script>"
                    + (ROOT / "tools/sketch_glb.js").read_text()
                    + "</script>",
                )
                .replace(
                    '<script src="viewer.js"></script>',
                    "<script>" + (HERE / "viewer.js").read_text() + "</script>",
                )
            )
            if args.packed_portable:
                from .portable import pack_page

                html, _ = pack_page(html)
            local = stage / "portable.html"
            local.write_text(html)
            os.replace(local, folder / "portable.html")
        write(folder / "district.json", manifest)
    return {
        "district": str(folder / "district.json"),
        "viewer": str(folder / "index.html"),
        "buildings": len(buildings),
        "moving_parts": sum(b["checks"]["moving_parts"] for b in buildings),
    }


def main(argv):
    p = argparse.ArgumentParser(prog="flint city " + argv[0])
    if argv[0] == "pack":
        p.add_argument("source", type=Path)
        p.add_argument("--out", type=Path, required=True)
    elif argv[0] == "evaluate":
        p.add_argument("candidate", type=Path)
        p.add_argument("reference", type=Path)
        p.add_argument("--grid", type=float, default=0.5)
    elif argv[0] == "evolve":
        p.add_argument(
            "--baseline",
            type=Path,
            help="Matched base district to contrast with the strong runs",
        )
        group = p.add_mutually_exclusive_group()
        group.add_argument("--agent")
        group.add_argument("--agent-model")
        p.add_argument("--model-url", default="http://localhost:11434")
        p.add_argument("district", nargs="+", type=Path)
        p.add_argument("--out", type=Path, required=True)
    else:
        p.add_argument("source", nargs="?", help="GeoJSON file or HTTP(S) URL")
        p.add_argument(
            "--address", help="Geocode an address and import its surrounding block"
        )
        p.add_argument(
            "--span",
            type=float,
            default=150,
            help="Width in metres of the square around an address",
        )
        p.add_argument(
            "--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH")
        )
        p.add_argument(
            "--coordinates",
            choices=("wgs84", "local"),
            default="wgs84",
            help="local uses east/south metres",
        )
        for k in ("evidence", "recipes", "library"):
            p.add_argument("--" + k, type=Path)
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--fetch-evidence", action="store_true")
        a = p.add_mutually_exclusive_group()
        a.add_argument("--agent-model", help="Ollama builder model")
        c = p.add_mutually_exclusive_group()
        c.add_argument("--critic-model", help="Ollama vision critic model")
        g = p.add_mutually_exclusive_group()
        g.add_argument("--grounder", help="Optional evidence vetting executable")
        g.add_argument(
            "--grounder-model",
            help="Local model for evidence selection and coarse specification",
        )
        p.add_argument(
            "--aerial-service",
            help="ArcGIS MapServer URL to retrieve an aerial view per WGS84 footprint",
        )
        p.add_argument("--model-url", default="http://localhost:11434")
        a.add_argument(
            "--agent",
            help="Executable accepting a JSON building job on stdin and emitting a recipe on stdout",
        )
        c.add_argument(
            "--critic",
            help="Independent visual review executable returning a JSON defects list",
        )
        p.add_argument(
            "--packed-portable",
            action="store_true",
            help="Write the offline viewer with a lossless gzip district archive",
        )
        p.add_argument(
            "--portable",
            action="store_true",
            help="Also write a single offline HTML viewer with embedded district models",
        )
        p.add_argument(
            "--rebuild",
            action="store_true",
            help="Rerun even if an identical building was verified",
        )
        p.add_argument(
            "--jobs",
            type=int,
            default=1,
            choices=range(1, 17),
            help="Concurrent building jobs",
        )
        p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args(argv[1:])
    try:
        if argv[0] == "pack":
            from .portable import pack_file

            result = pack_file(args.source, args.out)
        elif argv[0] == "evaluate":
            from .evaluate import evaluate

            result = evaluate(args.candidate, args.reference, args.grid)
        elif argv[0] == "evolve":
            merger = (
                shlex.join(
                    [
                        sys.executable,
                        str(HERE / "ollama_agent.py"),
                        args.agent_model,
                        "--url",
                        args.model_url,
                    ]
                )
                if args.agent_model
                else args.agent
            )
            result = evolve(args.district, args.out, merger, args.baseline)
        else:
            if (
                sum(map(bool, (args.source, args.bbox, args.address))) != 1
                or not 1 <= args.rounds <= 20
            ):
                p.error("choose a GeoJSON source, --address or --bbox and 1–20 rounds")
            number(args.span, 10, 5000, "address span")
            if (args.address or args.bbox) and args.coordinates != "wgs84":
                p.error("OSM bounds use WGS84")
            for role in ("agent", "critic", "grounder"):
                model = getattr(args, role + "_model")
                if model:
                    setattr(
                        args,
                        role,
                        shlex.join(
                            [
                                sys.executable,
                                str(HERE / "ollama_agent.py"),
                                model,
                                "--url",
                                args.model_url,
                            ]
                        ),
                    )
            result = build(args)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        p.exit(1, f"flint city {argv[0]}: {exc}\n")
    print(json.dumps(result))
    return 0
