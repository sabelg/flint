"""Pin a shot, compare finished checkpoints, and approve a full-sequence render."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from render_sequence import resolve_job

ROOT = Path(__file__).resolve().parents[1]
LOOKS = ("native", "natural", "morning", "woodland", "sunbreak", *map(str, range(10)))
MEDIA = {".mp4", ".mov", ".webm", ".png", ".jpg", ".jpeg", ".webp"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
        json.dump(data, temp, indent=2)
        temp.write("\n")
    os.replace(temp.name, path)


def executable(name):
    path = os.environ.get("FLINT_REVIEW_" + name.upper())
    if path:
        return Path(path).resolve(strict=True)
    # The launcher uses the same compiler, flags and dependency checks as render-sequence.
    subprocess.run(["bash", ROOT / "tools/flint.sh", "art-review-worker", name], check=True)
    return ROOT / "build" / {"renderer": "flint-render-sequence", "finisher": "flint-alder-finish",
                             "clearance": "flint-alder-clearance"}[name]


def encoder():
    path = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    local = ROOT / "build/art-tools/ffmpeg"
    if not path and os.access(local, os.X_OK):
        path = str(local)
    if not path:
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise ValueError("Install ffmpeg or set FFMPEG to its executable") from None
    return path


def village(job):
    # Chalet meshes can store placement in vertices. Include mesh local bounds,
    # hierarchy and placement overrides as well as each node's local transform.
    with Path(job["scene"]).open("rb") as stream:
        size = struct.unpack("<5I", stream.read(20))[3]
        doc = json.loads(stream.read(size))
    nodes = doc["nodes"]
    if not any(n.get("name") == "Downhill trail and shaded shoulder" for n in nodes):
        return None
    buildings = ("Chalet ", "Stone footing ", "Long weatherboard hay barn", "Weathered barn boards",
                 "Stone masonry and slate", "Limewashed stone gable", "Stone bell tower",
                 "Dry-stone croft walls", "Pasture rails beside the cottages")
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    result = []
    for i, node in enumerate(nodes):
        if not node.get("name", "").startswith(buildings):
            continue
        chain = []
        seen = set()
        while i not in seen:
            seen.add(i)
            chain.append({k: nodes[i][k] for k in ("name","matrix","translation","rotation","scale") if k in nodes[i]})
            if i not in parents:
                break
            i = parents[i]
        bounds = []
        if "mesh" in node:
            for part in doc["meshes"][node["mesh"]]["primitives"]:
                pos = doc["accessors"][part["attributes"]["POSITION"]]
                bounds.append([pos.get("min"), pos.get("max")])
        result.append([chain, bounds])
    names = {a["name"] for chain, _ in result for a in chain if "name" in a}
    return key([result, [p for p in job["placements"] if p["node"] in names],
                [b for b in job.get("bindings", []) if b["node"] in names]]) if result else None


@contextmanager
def locked(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def configure(folder, workspace, job_file, reference, look, points=None, reset=False, mist=0, contact=None):
    job_file = job_file.resolve(strict=True)
    job_file.relative_to(workspace)
    job, count = resolve_job(job_file, workspace)
    ref = reference.resolve(strict=True)
    if not ref.is_file() or ref.suffix.lower() not in MEDIA:
        raise ValueError("Choose a local movie or still image as the reference")
    if look not in LOOKS or not -100 <= mist <= 100 or (mist and look != "natural"):
        raise ValueError("Choose a supported finish and a compatible mist height")
    if look != "native" and job["fps"] != read(Path(job["sequence"]))["fps"]:
        raise ValueError("The Alder finisher requires the sequence frame rate")
    points = sorted(set(points if points is not None else [0, (count-1)//2, count-1]))
    if not points or any(type(i) is not int or not 0 <= i < count for i in points):
        raise ValueError(f"Choose checkpoints between 0 and {count-1}")
    pins = dict(camera=sha(job["sequence"]), village=village(job), reference=sha(ref),
                fps=job["fps"], size=[job["width"], job["height"]])
    old = read(folder / "session.json") if (folder / "session.json").exists() else {}
    if old and old["pins"] != pins and not reset:
        raise ValueError("Camera, village, framing or reference changed. Start a new pin set explicitly.")
    cfg = dict(workspace=str(workspace), job=str(job_file), reference=str(ref), pins=pins,
               count=count, points=points, look=look, mist=mist)
    if look != "native" and (job["placements"] or job.get("bindings")):
        raise ValueError("The Alder depth finisher needs baked placements. Use the native finish for transform tracks.")
    if contact is not None:
        from art_contact_preflight import validate
        validate(contact, count)
        cfg["contact"] = contact
    if cfg != old.get("config"):
        previous = old.get("proof") if old.get("approved") else old.get("previous")
        state = dict(config=cfg, pins=pins)
        if old.get("pins") == pins and previous:
            state["previous"] = previous
        save(folder / "session.json", state)
    return read(folder / "session.json")


def inputs(cfg):
    job, count = resolve_job(Path(cfg["job"]), Path(cfg["workspace"]))
    hashes = {k: sha(job[k]) for k in ("sequence", "scene", "environment") if k in job}
    pins = cfg["pins"]
    if (count != cfg["count"] or hashes["sequence"] != pins["camera"] or
            village(job) != pins["village"] or sha(cfg["reference"]) != pins["reference"]
            or [job["width"], job["height"]] != pins["size"] or job["fps"] != pins["fps"]):
        raise ValueError("Pinned shot inputs have changed. Review the pins before continuing.")
    return job, hashes


def manifest(folder, files):
    return {f: sha(folder / f) for f in files}


def valid(folder, files):
    try:
        return read(folder / "hashes.json") == manifest(folder, files)
    except (OSError, ValueError):
        return False


def cached(folder, files, produce):
    if valid(folder, files):
        return True
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        produce(stage)
        save(stage / "hashes.json", manifest(stage, files))
        if folder.exists():
            shutil.rmtree(folder)
        stage.rename(folder)
    return False


def reference_frames(reference, fps, indices, out, ffmpeg):
    # Normalize the reference timeline to the shot rate. Hold a short reference's
    # last frame. Extract all requested samples in one decoder pass.
    if Path(reference).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        first = out / f"{indices[0]}.png"
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", reference, "-frames:v", "1", first], check=True)
        for i in indices[1:]:
            os.link(first, out / f"{i}.png")
        return
    filters = (f"setpts=PTS-STARTPTS,fps={fps}:start_time=0:round=near:eof_action=pass,"
               f"tpad=stop_mode=clone:stop_duration={(indices[-1]+2)/fps}")
    if indices != list(range(len(indices))):
        expr = "+".join(f"eq(n\\,{i})" for i in indices)
        filters += ",select=" + expr
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", reference, "-an", "-vf", filters,
                    "-fps_mode", "vfr", "-frames:v", str(len(indices)), "-start_number", "0",
                    out / "sample-%09d.png"], check=True)
    for j, i in enumerate(indices):
        (out / f"sample-{j:09d}.png").rename(out / f"{i}.png")


def snapshot(folder, source, digest):
    # Never let a render racing an editor save publish frames under the old input hash.
    name = "source" + Path(source).suffix
    dest = folder / "cache/inputs" / digest
    def copy(out):
        shutil.copyfile(source, out / name)
        if sha(out / name) != digest:
            raise ValueError("An input changed while preparing the review. Retry the proof.")
    cached(dest, [name], copy)
    return str(dest / name)


def run(folder, action, approval=None):
    state = read(folder / "session.json")
    cfg = state["config"]
    job, hashes = inputs(cfg)
    renderer = executable("renderer")
    finisher = executable("finisher") if cfg["look"] != "native" else None
    clearance = executable("clearance") if cfg["pins"]["village"] else None
    overrides = {k: v for k, v in job.items() if k not in hashes}
    native_id = key([overrides, hashes, sha(renderer)])
    finish_id = key([native_id, cfg["look"], cfg["mist"], sha(finisher) if finisher else None])
    ffmpeg = encoder()
    ref_id = key(["matched-reference-v2", cfg["pins"]["reference"], job["fps"], subprocess.check_output([ffmpeg, "-version"]).splitlines()[0].decode()])
    contact_hash = sha(ROOT / "tools/art_contact_preflight.py") if cfg.get("contact") is not None else None
    proof = key([finish_id, ref_id, cfg["points"], sha(clearance) if clearance else None, cfg.get("contact"), contact_hash])
    if action in ("approve", "render"):
        if approval != proof or state.get("proof", {}).get("id") != proof:
            raise ValueError("The proof or source changed. Render and inspect fresh checkpoints.")
        verify_result(folder, state["proof"])
        if contact_hash:
            evidence = state["proof"].get("checks", {}).get("contact", {})
            if (evidence.get("passed") is not True or evidence.get("source_hashes") != hashes
                    or evidence.get("worker_sha256") != sha(renderer) or evidence.get("spec") != cfg["contact"]
                    or evidence.get("evaluator_sha256") != contact_hash):
                raise ValueError("Contact evidence changed. Render the proof again.")
        if action == "approve":
            state["approved"] = proof
            save(folder / "session.json", state)
            return state
        if state.get("approved") != proof:
            raise ValueError("Approve the finished checkpoints before rendering the full shot")
    indices = list(range(cfg["count"])) if action == "render" else cfg["points"]
    mode = "full" if action == "render" else "checkpoints"
    # Separate native histories even when a full job happens to contain only three frames.
    batch = key([mode, indices])
    files = [f"{i}.png" for i in indices]
    native = folder / "cache/native" / native_id / batch
    def capture(out):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            resolved = Path(tmp) / "job.json"
            save(resolved, dict(render_job, indices=indices, frames=str(out)))
            subprocess.run([renderer, resolved], check=True)
        for f in files:
            with (out / f).open("rb") as stream:
                h = stream.read(24)
            if h[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", h[16:24]) != (job["width"], job["height"]):
                raise ValueError(f"Invalid native frame {f}")
    checks = {}
    render_job = dict(job)
    for field, digest in hashes.items():
        render_job[field] = snapshot(folder, job[field], digest)
    ref_source = snapshot(folder, cfg["reference"], cfg["pins"]["reference"])
    if cfg.get("contact") is not None:
        from art_contact_preflight import evaluate
        checks["contact"] = evaluate(job, cfg["count"], cfg["contact"], renderer)
        checks["contact"]["evaluator_sha256"] = contact_hash
        if not checks["contact"]["passed"]:
            save(folder / "failed-contact.json", checks["contact"])
            raise ValueError("Contact exceeded its tolerance. See failed-contact.json in this session.")
    if clearance:
        def audit(out):
            packet = out / "settings.json"
            save(packet, render_job)
            result = subprocess.run([clearance, packet], text=True, capture_output=True)
            if result.returncode != 0:
                raise ValueError(f"Trail clearance failed: {(result.stdout + result.stderr)[-1000:]}")
            (out / "clearance.txt").write_text(result.stdout)
        trail = folder / "cache/clearance" / key([hashes["scene"], job["placements"], job.get("bindings", []), sha(clearance)])
        cached(trail, ["clearance.txt"], audit)
        checks["trail"] = json.loads((trail / "clearance.txt").read_text().splitlines()[-1])
    native_hit = cached(native, files, capture)
    finish_hit = native_hit
    finished = native
    if finisher:
        finished = folder / "cache/finish" / finish_id / batch
        def grade(out):
            options = []
            if cfg["mist"]:
                options = [out / "settings.json"]
                save(options[0], {"solo":"beauty", "mist_height_m":cfg["mist"]})
            spans = [(indices[0], indices[-1])] if mode == "full" else [(i,i) for i in indices]
            for first, last in spans:
                subprocess.run([finisher, render_job["scene"], render_job["sequence"], native, out,
                                str(first), str(last), cfg["look"], *options], check=True)
        finish_hit = cached(finished, files, grade)
    ref = folder / "cache/reference" / ref_id / batch
    reference_hit = cached(ref, files, lambda out: reference_frames(ref_source, job["fps"], indices, out, ffmpeg))
    result = dict(id=proof, frames=indices, finished=str(finished.relative_to(folder)),
                  reference=str(ref.relative_to(folder)), mode=mode, checks=checks,
                  source_hashes=hashes, renderer_sha256=sha(renderer),
                  finisher_sha256=sha(finisher) if finisher else None,
                  cache_hits=dict(native=native_hit, finish=finish_hit, reference=reference_hit))
    if mode == "full":
        movie = folder / "cache/movie" / finish_id
        def encode(out):
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-framerate", str(job["fps"]),
                            "-i", finished / "%d.png", "-frames:v", str(len(indices)),
                            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", out / "shot.mp4"], check=True)
        cached(movie, ["shot.mp4"], encode)
        result["movie"] = str((movie / "shot.mp4").relative_to(folder))
    if inputs(cfg) != (job, hashes):
        raise ValueError("The source changed during rendering. Run the proof again.")
    if state.get("proof", {}).get("id") != proof:
        if state.get("approved") and state.get("proof"):
            state["previous"] = state["proof"]
        state.pop("approved", None)
        state.pop("master", None)
    state["master" if mode == "full" else "proof"] = result
    save(folder / "session.json", state)
    return state


def verify_result(folder, result):
    files = [f"{i}.png" for i in result["frames"]]
    if any(not valid(folder / result[k], files) for k in ("finished", "reference")):
        raise ValueError("A checkpoint changed on disk. Render the proof again.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, default=Path.cwd())
    p.add_argument("--session", type=Path, help="review folder (default build/art-review)")
    cmds = p.add_subparsers(dest="action", required=True)
    ui = cmds.add_parser("ui", help="open the local Studio review desk")
    ui.add_argument("--no-browser", action="store_true")
    ui.add_argument("--contact", action="store_true")
    init = cmds.add_parser("pin", help="select the shot, reference, finish and checkpoints")
    init.add_argument("job", type=Path)
    init.add_argument("reference", type=Path)
    init.add_argument("--look", choices=LOOKS, default="native")
    init.add_argument("--contact", type=Path, help="JSON attachment points, seated frame ranges and tolerance")
    init.add_argument("--mist", type=float, default=0)
    init.add_argument("--frames", type=int, nargs="+")
    init.add_argument("--repin", action="store_true")
    for cmd in ("status", "proof", "approve", "render"):
        sub = cmds.add_parser(cmd)
        if cmd in ("approve", "render"):
            sub.add_argument("proof_id")
    args = p.parse_args()
    ws = args.workspace.resolve(strict=True)
    folder = (args.session or ws / "build/art-review").resolve()
    if args.action == "ui":
        from art_review_server import serve
        return serve(folder, ws, args.no_browser, args.contact)
    with locked(folder):
        if args.action == "pin":
            data = configure(folder, ws, args.job, args.reference, args.look, args.frames, args.repin, args.mist, read(args.contact) if args.contact else None)
        elif args.action == "status":
            data = read(folder / "session.json")
        else:
            data = run(folder, args.action, getattr(args, "proof_id", None))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as err:
        sys.exit(f"art-review: {err}")
