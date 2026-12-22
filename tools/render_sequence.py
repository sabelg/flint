"""Run a camera sequence in Flint and optionally encode the numbered PNGs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


def integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer between {low} and {high}")
    return value


def triple(value, label):
    if not isinstance(value, list) or len(value) != 3 or not all(
        type(v) in (int, float) and math.isfinite(v) for v in value
    ):
        raise ValueError(f"{label} requires three finite numbers")


def resolve_job(file, workspace=None):
    settings = json.loads(file.read_text())
    if not isinstance(settings, dict):
        raise ValueError("expected a JSON render job")
    allowed = {"scene", "sequence", "width", "height", "fps", "mood",
               "environment", "sun", "placements", "exposure", "bindings"}
    if extra := settings.keys() - allowed:
        raise ValueError(f"unknown job settings: {sorted(extra)}")
    for key in ("scene", "sequence", "environment"):
        if key != "environment" or key in settings:
            settings[key] = str((file.parent / settings[key]).resolve(strict=True))
    if workspace:
        for key in ("scene", "sequence", "environment"):
            if key in settings:
                Path(settings[key]).relative_to(workspace)
        # The Studio tool accepts embedded GLBs: all renderer dependencies stay
        # in the validated scene file. The CLI also supports loose local glTF.
        with Path(settings["scene"]).open("rb") as model:
            header = model.read(20)
            if len(header) != 20 or header[:4] != b"glTF" or header[16:20] != b"JSON":
                raise ValueError("Studio render jobs require an embedded GLB")
            length = struct.unpack_from("<I", header, 12)[0]
            if length > Path(settings["scene"]).stat().st_size - 20:
                raise ValueError("invalid GLB document size")
            gltf = json.loads(model.read(length))
        if any("uri" in part for part in gltf.get("buffers", []) + gltf.get("images", [])):
            raise ValueError("Studio GLBs must embed their buffers and images")
    seq = json.loads(Path(settings["sequence"]).read_text())
    if seq.get("format") != "flseq" or seq.get("version") != 2:
        raise ValueError("expected a Studio .flseq v2 sequence")
    tracks = [t for t in seq["tracks"] if not t.get("muted", False)]
    if sum(t.get("kind") == 0 for t in tracks) != 1:
        raise ValueError("expected one active camera track")
    targets = set()
    duration = seq["duration_sec"]
    if not math.isfinite(duration) or duration < .5:
        raise ValueError("invalid sequence duration")
    for track in tracks:
        kind = track.get("kind")
        if kind not in (0, 1) or not track.get("keyframes"):
            raise ValueError("expected a keyed camera or entity transform track")
        if kind == 1:
            target = integer(track.get("target_entity_id"), "target entity id", 0, 2**31-1)
            if target in targets:
                raise ValueError("duplicate transform target")
            targets.add(target)
        previous = -1
        for key in track["keyframes"]:
            values = key.get("v", [])
            triple(values[:3], "eye or translation")
            triple(values[3:], "target or scale")
            if kind == 0 and (values[:3] == values[3:] or not 0 < key.get("fov", 52) < 179):
                raise ValueError("invalid camera pose")
            if kind == 1:
                triple(key.get("rot", [0, 0, 0]), "Euler rotation")
            time = key["t"]
            if (not math.isfinite(time) or not 0 <= time <= duration or time <= previous
                    or key.get("interp", 2) not in (0, 1, 2)):
                raise ValueError("invalid key order, time or interpolation")
            previous = time
    bindings = settings.get("bindings", [])
    if not isinstance(bindings, list):
        raise ValueError("bindings must be a list of target and node pairs")
    ids, names = set(), set()
    for binding in bindings:
        if not isinstance(binding, dict) or set(binding) != {"target", "node"}:
            raise ValueError("each binding needs a target and node")
        target = integer(binding["target"], "binding target", 0, 2**31-1)
        node = binding["node"]
        if not isinstance(node, str) or not node or target in ids or node in names:
            raise ValueError("expected a unique binding target and node")
        ids.add(target)
        names.add(node)
    if targets != ids:
        raise ValueError("every active transform track requires one matching GLB node binding")
    source_fps = integer(seq["fps"], "sequence fps", 1, 240)
    settings["fps"] = integer(settings.get("fps", source_fps), "fps", 1, 240)
    for key, default in (("width", 1280), ("height", 720)):
        settings[key] = integer(settings.get(key, default), key, 64, 4096)
        if settings[key] % 2:
            raise ValueError(f"{key} must be even for H.264")
    if "exposure" in settings and not .05 <= settings["exposure"] <= 16:
        raise ValueError("exposure must be between 0.05 and 16")
    if "sun" in settings:
        triple(settings["sun"], "sun azimuth, elevation and intensity")
    settings.setdefault("mood", "golden_hour")
    for edit in settings.setdefault("placements", []):
        if set(edit) != {"node", "translation"} or not edit["node"]:
            raise ValueError("placement requires a named node and a local translation")
        if edit["node"] in names:
            raise ValueError("a node cannot have both a static placement and an animated transform")
        triple(edit["translation"], "translation")
    return settings, math.ceil(duration * settings["fps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--sample", type=int, nargs="+", help="capture selected frame numbers only")
    parser.add_argument("--frames-only", action="store_true")
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True) if args.workspace else None
    if workspace:
        args.job.resolve(strict=True).relative_to(workspace)
        args.output.resolve().relative_to(workspace)
    job, count = resolve_job(args.job.resolve(), workspace)
    indices = sorted(set(args.sample)) if args.sample else range(count)
    if indices[0] < 0 or indices[-1] >= count:
        raise ValueError(f"frame number outside [0, {count-1}]")
    encode = not args.frames_only and not args.sample
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if encode and not ffmpeg:
        raise ValueError("set FFMPEG to an encoder or use --frames-only")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flint-render-", dir=out.parent) as staging:
        result = Path(staging) / "result"
        frames = result / "frames"
        frames.mkdir(parents=True)
        resolved = Path(staging) / "job.json"
        resolved.write_text(json.dumps(dict(job, indices=list(indices), frames=str(frames))))
        subprocess.run([args.worker.resolve(), resolved], check=True)
        for i in indices:
            with (frames / f"{i}.png").open("rb") as stream:
                header = stream.read(24)
            if (header[:8] != b"\x89PNG\r\n\x1a\n"
                    or struct.unpack(">II", header[16:24]) != (job["width"], job["height"])):
                raise ValueError(f"unexpected capture size or format at frame {i}")
        if encode:
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-framerate", str(job["fps"]),
                            "-i", str(frames / "%d.png"), "-frames:v", str(count),
                            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(result / "preview.mp4")], check=True)
        receipt = dict(job, frame_count=len(indices), frames=list(indices),
                       source_hashes={k: hashlib.sha256(Path(job[k]).read_bytes()).hexdigest()
                                      for k in ("scene", "sequence", "environment") if k in job})
        (result / "render.json").write_text(json.dumps(receipt, indent=2)+"\n")
        result.rename(out)
    print(out)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"render-sequence: {error}")
