"""Build or resume individual assets for an editable Flint picture-world project."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = ROOT / "examples/art_gallery/fern-stall/project.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as temp:
        json.dump(value, temp, indent=2, sort_keys=True)
        temp.write("\n")
    os.replace(temp.name, path)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "blender-review":
        from asset_authoring.blender_review import main as blender_review
        return blender_review(argv[1:])
    if argv and argv[0] == "material-challenge":
        from asset_authoring.material_challenge import main as challenge
        return challenge(argv[1:])
    if argv and argv[0] not in ("build", "-h", "--help"):
        from asset_authoring.picture import main as author
        return author(argv)
    parser = argparse.ArgumentParser(prog="flint picture-world", description=__doc__)
    parser.add_argument("action", choices=("build", "generate", "review", "low-poly", "splat", "texture", "material", "material-challenge", "blender-review", "hidden-back", "complete-material", "comfy-stage"))
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT, help="Project manifest (defaults to Fern Exchange)")
    parser.add_argument("--asset", action="append", help="Build only this job (repeatable)")
    parser.add_argument("--rebuild", action="store_true", help="Rerun selected jobs even if verified")
    opts = parser.parse_args(argv)
    manifest = opts.project.resolve()
    scene = manifest.parent
    project = json.loads(manifest.read_text())
    recipe = project["build"]
    prop_builder = ROOT / recipe["propBuilder"]
    plate_sketch = ROOT / recipe["plateSketch"]
    jobs = {a["id"]: scene / a["mesh"] for a in project["assets"]}
    imported = {a["id"]: scene / a["sourceMesh"] for a in project["assets"] if "sourceMesh" in a}
    for key, source in imported.items():
        if source.resolve() == jobs[key].resolve() or source.suffix.lower() != ".glb":
            parser.error("sourceMesh must be a separate GLB source file")
    collider = Path(project["environment"]["collider"])
    jobs[collider.stem] = scene / collider
    variants = {key: project["environment"][key] for key in ("mobile", "desktop")}
    jobs.update({key: scene / v["page"] for key, v in variants.items()})
    previews = {"clean-plate": scene / project["reference"]["cleanPlate"], "reference": scene / project["reference"]["image"]}
    if project["reference"].get("aisle"):
        previews["aisle-reference"] = scene / project["reference"]["aisle"]["image"]
    if set(previews) & set(jobs) or len(set(jobs.values()) | set(previews.values())) != len(jobs)+len(previews):
        parser.error("Picture-world jobs must have unique IDs and output paths")
    jobs.update(previews)
    for key in opts.asset or ():
        if key not in jobs: parser.error(f"Unknown asset {key!r}. Choose from {', '.join(jobs)}")
    for output in jobs.values():
        if not output.resolve().is_relative_to(scene):
            parser.error(f"Output escapes the project folder: {output}")
    cache = ROOT / "build/picture-world" / hashlib.sha256(os.fsencode(manifest)).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_file = cache / "jobs.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        sdk = ROOT / ".pixi/envs/default"
        env = os.environ.copy()
        if (sdk / "bin/mojo").is_file():
            env.update(MOJO_PREFIX=str(sdk), MODULAR_HOME=str(sdk/"share/max"),
                       PATH=str(sdk/"bin")+os.pathsep+env["PATH"],
                       LD_LIBRARY_PATH=str(sdk/"lib")+os.pathsep+env.get("LD_LIBRARY_PATH",""))
        compiler = subprocess.check_output(["mojo","--version"], env=env, text=True)
        hashes = {}
        def fingerprint(paths):
            h = hashlib.sha256(compiler.encode())
            for path in sorted(set(paths)):
                if path not in hashes: hashes[path] = digest(path)
                h.update(os.path.relpath(path,ROOT).encode()+b"\0"+hashes[path].encode())
            return h.hexdigest()
        engine = list((ROOT / "src/flint").rglob("*.mojo"))
        shared = [*engine, *(ROOT / name for name in recipe["sharedInputs"]), Path(__file__).resolve()]
        props = [*shared, prop_builder]
        tool_key = fingerprint(props)
        tool = cache / ("props-" + tool_key)
        selected = set(opts.asset or jobs)
        if selected.intersection(previews):
            selected.add("desktop")
        if {"reference","aisle-reference"} & selected:
            selected.update(a["id"] for a in project["assets"])
        for key in (key for key in jobs if key in selected):
            dest = jobs[key]
            if key in variants:
                cloud = scene / variants[key]["spz"]
                inputs = [*shared, plate_sketch, *(ROOT/name for name in recipe["plateInputs"]),
                          *ROOT.glob("tools/sketch*.*"), *ROOT.glob("tools/flint*.sh"),
                          *(ROOT/"examples/sketch_host").rglob("*.mojo"), cloud, Path(__file__).resolve()]
            elif key in imported:
                inputs = [imported[key], Path(__file__).resolve()]
            elif key in previews:
                inputs = [jobs["desktop"], manifest, ROOT/"tools/picture_world_capture.py"]
                if key != "clean-plate":
                    inputs.extend(jobs[a["id"]] for a in project["assets"])
            else:
                inputs = props
            signature = hashlib.sha256((fingerprint(inputs)+key+str(dest)+recipe["backdropVariable"]).encode()).hexdigest()
            old = state.get(key,{})
            if not opts.rebuild and old.get("input")==signature and old.get("status")=="complete" and dest.is_file() and digest(dest)==old.get("sha256"):
                print("Verified",key,flush=True)
                continue
            source = manifest if key in previews else plate_sketch if key in variants else imported.get(key, prop_builder)
            state[key] = {"input":signature,"source":os.path.relpath(source, ROOT),
                          "output":str(dest.relative_to(scene)),"status":"running"}
            atomic_json(state_file,state)
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                    candidate=Path(temp)/dest.name
                    if key in previews:
                        from picture_world_capture import capture
                        capture(scene, project, candidate, dressed=key!="clean-plate", aisle=key=="aisle-reference")
                    elif key in imported:
                        from acvd.scene import Scene
                        model = Scene.read(imported[key])
                        if not model.doc.get("meshes"):
                            raise ValueError(f"Imported asset {key} has no meshes")
                        shutil.copyfile(imported[key], candidate)
                    elif key in variants:
                        cmd=["bash","tools/flint.sh","sketch",str(plate_sketch),"--web","--out",str(candidate)]
                        subprocess.run(cmd,cwd=ROOT,env={**env,recipe["backdropVariable"]:os.path.relpath(cloud,ROOT)},check=True)
                    else:
                        if not tool.is_file():
                            pending=tool.with_suffix(".pending")
                            subprocess.run(["mojo","build","-I","src","-I","tests","-O1","--fp-mode","contract=off","--Werror",str(prop_builder),"-o",str(pending)],cwd=ROOT,env=env,check=True)
                            os.replace(pending,tool)
                        subprocess.run([tool,key,candidate],cwd=ROOT,env=env,check=True)
                    state[key].update(sha256=digest(candidate),status="complete")
                    os.replace(candidate,dest)
            except Exception:
                state[key]["status"]="failed"
                atomic_json(state_file,state)
                raise
            atomic_json(state_file,state)
            print("Built",key,flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
