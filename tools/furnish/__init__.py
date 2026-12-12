"""Plan and build editable Fern Exchange furnishing briefs."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from flint_cli import ROOT
from .jobs import cached, resolve, run_json, write_json
from .native import solve

GALLERY = ROOT/"examples/art_gallery/fern-stall"
TRIAL = "Put two matching lanterns on the upper shelf, set a crate under the counter, and keep the aisle open."


def planner(**payload):
    return run_json(["node","--experimental-default-type=module",Path(__file__).with_name("planner.mjs")],payload)


def export_editor(source, staged, project, models):
    staged.mkdir()
    # Export the editor and its declared binary assets. Job journals live outside the bundle.
    for pattern in ("*.html", "*.js", "*.css", "*.webp"):
        for web_file in source.glob(pattern):
            shutil.copyfile(web_file, staged/web_file.name)
    if (source/"review").is_dir():
        shutil.copytree(source/"review",staged/"review",ignore=shutil.ignore_patterns("tmp*"))
    imported = {entry["mesh"]:path for entry,path in models}
    environment = project["environment"]
    paths = {entry["mesh"] for entry in project["assets"]}
    paths.add(environment["collider"])
    paths.update(environment[tier]["spz"] for tier in ("desktop","mobile"))
    for relative in paths:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Expected a relative project asset path: {path}")
        destination = staged/path
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(imported.get(relative,source/path),destination)
    for name in ("index.html", "market.html"):
        page=staged/name
        gallery_link='<a href="../index.html">Flint Art Gallery</a>'
        page.write_text(page.read_text().replace(gallery_link,""))


def main(argv):
    parser = argparse.ArgumentParser(prog="flint furnish")
    subs = parser.add_subparsers(dest="action",required=True)
    for action in ("plan","build"):
        p = subs.add_parser(action)
        group = p.add_mutually_exclusive_group()
        group.add_argument("--brief",default=TRIAL,help="Furnishing instruction (defaults to the Fern Exchange trial)")
        group.add_argument("--brief-file",type=Path,help="Structured JSON with asset requests")
        p.add_argument("--project",type=Path,default=GALLERY,help="Seed stall editor directory")
        p.add_argument("--layout",type=Path,help="Start from an exported layout")
        p.add_argument("--selected",help="Selected prop ID")
        p.add_argument("--cache",type=Path,default=ROOT/"build/furnish-cache")
        p.add_argument("--provider",help="Stable provider/account identifier")
        if action=="build":
            p.add_argument("--out",required=True,type=Path,help="New directory for the runnable editor")
            p.add_argument("--adapter",type=Path,help="Executable provider adapter")
            p.add_argument("--wait-seconds",type=int,default=60,help="Wait per existing generation job")
            p.add_argument("--max-credits",type=float,default=0,help="Limit for pending jobs in this build")
    from .review import add_commands
    add_commands(subs)
    from .evidence import add_command
    add_command(subs)
    from .holdout import add_command as holdout_command
    holdout_command(subs)
    from .parts import add_commands as part_commands
    part_commands(subs)
    from .light_review import add_command as lights_command
    lights_command(subs)
    args = parser.parse_args(argv)
    try:
        if hasattr(args,"run"):
            args.run(args)
            return 0
        source = args.project.resolve()
        project = json.loads((source/"project.json").read_text())
        layout_file = args.layout or (source/project["openingLayout"] if project.get("openingLayout") else None)
        brief = json.loads(args.brief_file.read_text()) if args.brief_file else args.brief
        inputs = dict(project=project,brief=brief,layout=json.loads(layout_file.read_text()) if layout_file else None,
                      selected=args.selected)
        plan = planner(**inputs)
        models = []
        if args.provider and not plan["ready"]:
            missing = [a for a in plan["assets"] if a["source"]=="generate"]
            models = cached(missing,args.cache.resolve(),args.provider)
            project["assets"].extend(a for a,_ in models)
            plan = planner(**inputs)
        if args.action=="build":
            out, cache = args.out.resolve(), args.cache.resolve()
            if out.exists() or out.is_relative_to(source) or cache.is_relative_to(out) or out.is_relative_to(cache):
                raise ValueError("Choose a new output directory outside the project and job cache")
            if args.wait_seconds < 0:
                raise ValueError("Invalid wait time")
            if not math.isfinite(args.max_credits) or args.max_credits<0:
                raise ValueError("Invalid credit limit")
            if not plan["ready"]:
                if not args.provider:
                    raise ValueError("The brief needs generated assets. Supply --provider and a compatible --adapter")
                missing = [item for item in plan["assets"] if item["source"]=="generate"]
                resolved = resolve(missing,cache,args.provider,args.adapter.resolve() if args.adapter else None,args.max_credits,args.wait_seconds)
                models.extend(resolved)
                project["assets"].extend(a for a,_ in resolved)
                plan = planner(**inputs)
                if not plan["ready"]:
                    raise ValueError("Generated assets did not satisfy the brief")
                plan["jobs"] = [dict(asset=a["id"],provider=a["provider"],job=a["job"],sha256=a["sha256"]) for a,_ in models]
                # Actual billing belongs to the provider. A reused GLB can be free on a later build.
                plan["credits"] = None
        if plan["ready"]:
            solve(project,plan)
            plan["layout"] = planner(project=project,layout=plan["layout"],validate=True,keepAisle=plan["keepAisle"])
            plan["solver"] = "flint.procedural.layout_solver"
        if args.action=="plan":
            print(json.dumps(plan,indent=2))
            return 0
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent,prefix=".flint-furnish-") as temp:
            staged = Path(temp)/"editor"
            export_editor(source, staged, project, models)
            project["openingLayout"]="layout.json"
            write_json(staged/"project.json",project)
            write_json(staged/"layout.json",plan["layout"])
            write_json(staged/"plan.json",plan)
            staged.rename(out)
        print(out/"index.html")
        return 0
    except (ValueError,OSError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError) as error:
        print(f"flint furnish: {error}",file=sys.stderr)
        return 1
