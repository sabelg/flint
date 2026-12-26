"""Translate measured stall supports to Flint's native layout solver."""
import fcntl
import subprocess

from flint_cli import ROOT, _collect_transitive_flint_deps, _compile_mojo_incremental, _resolve_mojo_env


def solve(project, plan):
    entry = ROOT / "tools/furnish/layout.mojo"
    binary = ROOT / "build/flint-furnish-layout"
    binary.parent.mkdir(exist_ok=True)
    mojo, env = _resolve_mojo_env(ROOT)
    env.update(FLINT_WERROR="1", FLINT_DETERMINISTIC_FP="1")
    with binary.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        newest = max(p.stat().st_mtime for p in _collect_transitive_flint_deps(entry, ROOT / "src"))
        ok, _, error, _ = _compile_mojo_incremental(mojo, entry, binary, "-O3", env, newest, 0)
        if not ok:
            raise ValueError(error)

    args = []
    supports = {}
    placements = plan["layout"]["placements"]
    for support in project["surfaces"]:
        if not any(p["surface"] == support["id"] for p in placements):
            continue
        supports[support["id"]] = len(supports)
        x, z = support["x"], support["z"]
        args.extend([-1, sum(x)/2, support["y"]-.01, sum(z)/2, (x[1]-x[0])/2, .01, (z[1]-z[0])/2])
    assets = {a["id"]: a for a in project["assets"]}
    for p in placements:
        asset = assets[p["asset"]]
        half_height = asset["height"]/2
        x, y, z = p["position"]
        target = supports[p["surface"]] if p["id"] in plan["changed"] else -1
        args.extend([target, x, y+half_height, z, asset["footprint"], half_height, asset["footprint"]])
    if plan["keepAisle"]:
        aisle = project["aisle"]
        args.extend(["aisle", *aisle["start"], *aisle["end"], aisle["width"]])
    run = subprocess.run([binary, *map(str, args)], env=env, capture_output=True, text=True)
    if run.returncode:
        raise ValueError(run.stderr.strip() or "Native layout solve failed")
    for line in run.stdout.splitlines():
        index, x, y, z = line.split()
        p = placements[int(index)-len(supports)]
        p["position"] = [round(float(x),6), round(float(y)-assets[p["asset"]]["height"]/2,6), round(float(z),6)]
