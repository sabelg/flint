"""Sample rigid attachments in the actual native Director render job."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(spec, count):
    """Return sorted unique seated frames. Reject malformed or ambiguous inputs."""
    if type(count) is not int or count <= 0:
        raise ValueError("Contact requires at least one render frame")
    if not isinstance(spec, dict) or set(spec) != {"a", "b", "intervals", "tolerance_mm"}:
        raise ValueError("Contact requires a, b, intervals and tolerance_mm")
    for key in ("a", "b"):
        anchor = spec[key]
        if (not isinstance(anchor, dict) or set(anchor) != {"node", "point"}
                or not isinstance(anchor["node"], str) or not anchor["node"].strip()
                or not isinstance(anchor["point"], list) or len(anchor["point"]) != 3
                or any(type(v) not in (int, float) or not -3.4028234e38 <= v <= 3.4028234e38
                       for v in anchor["point"])):
            raise ValueError(f"Attachment {key} requires a named GLB node and three finite local meters")
    tolerance = spec["tolerance_mm"]
    if type(tolerance) not in (float, int) or not 0 <= tolerance <= 1.7976931348623157e308:
        raise ValueError("Contact tolerance_mm must be finite and nonnegative")
    intervals = spec["intervals"]
    if not isinstance(intervals, list) or not intervals:
        raise ValueError("Mark at least one seated interval")
    marked = set()
    for pair in intervals:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair)
                or not 0 <= pair[0] <= pair[1] < count):
            raise ValueError(f"Expected an inclusive frame interval within 0–{count-1}")
        marked.update(range(pair[0], pair[1]+1))
    return sorted(marked)


def validate_model(path, names):
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20 or header[:4] != b"glTF" or header[16:20] != b"JSON":
            raise ValueError("Contact preflight requires an embedded GLB")
        version, total, length = struct.unpack_from("<III", header, 4)
        if version != 2 or total != path.stat().st_size or not 0 < length <= total-20:
            raise ValueError("Invalid contact GLB header")
        gltf = json.loads(stream.read(length))
    if any("uri" in item for item in gltf.get("buffers", []) + gltf.get("images", [])):
        raise ValueError("Embed all contact GLB buffers and images in the scene file")
    nodes = gltf.get("nodes", [])
    for node in nodes:
        for key in ("translation", "scale", "rotation", "matrix"):
            if key in node and (not isinstance(node[key], list) or
                    any(type(x) not in (int, float) or not -3.4028234e38 <= x <= 3.4028234e38 for x in node[key])):
                raise ValueError("GLB node transforms must contain finite Float32 values")
    for name in names:
        if sum(n.get("name") == name for n in nodes) != 1:
            raise ValueError(f"Contact needs a unique named GLB node: {name}")


def evaluate(job, count, spec, worker):
    """Return passing or failing JSON evidence. Missing samples and invalid inputs raise ValueError."""
    indices = validate(spec, count)
    worker = Path(worker).resolve(strict=True)
    sources = {key: Path(job[key]) for key in ("scene", "sequence", "environment") if key in job}
    hashes = {key: digest(path) for key, path in sources.items()}
    worker_hash = digest(worker)
    # Asset bytes used by this evaluation remain fixed even if another artist re-exports the job.
    with tempfile.TemporaryDirectory(prefix="flint-contact-") as temp:
        tmp = Path(temp)
        resolved = dict(job, indices=indices, frames=str(tmp), contact_probe=spec)
        for key in ("scene", "sequence"):
            source = sources[key]
            snapshot = tmp / (key + source.suffix)
            shutil.copyfile(source, snapshot)
            if digest(snapshot) != hashes[key]:
                raise ValueError(f"The {key} input changed while opening the contact preflight")
            resolved[key] = str(snapshot)
        validate_model(Path(resolved["scene"]), {spec["a"]["node"], spec["b"]["node"]})
        packet = tmp / "resolved.json"
        packet.write_text(json.dumps(resolved, allow_nan=False))
        proc = subprocess.run([worker, packet], text=True, capture_output=True)
    if proc.returncode:
        raise ValueError(f"Native contact sampling failed: {(proc.stdout + proc.stderr)[-1000:]}")
    samples = []
    for line in proc.stdout.splitlines():
        if not line.startswith("FLINT_CONTACT "):
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError("Invalid native contact measurement")
        frame = int(fields[1])
        coords = list(map(float, fields[2:]))
        if not all(map(math.isfinite, coords)):
            raise ValueError(f"Nonfinite contact coordinates at frame {frame}")
        # Mojo prints shortest round-trippable Float32 coordinates. Restore their
        # exact values before subtracting two distant world-space positions.
        coords = struct.unpack("<6f", struct.pack("<6f", *coords))
        a, b = list(coords[:3]), list(coords[3:])
        gap = 1000 * math.dist(a, b)
        if not math.isfinite(gap):
            raise ValueError(f"Nonfinite contact gap at frame {frame}")
        samples.append(dict(frame=frame, a_world_m=a, b_world_m=b, gap_mm=gap))
    if [row["frame"] for row in samples] != indices:
        raise ValueError("Native contact samples do not match the marked seated frames")
    if worker_hash != digest(worker) or any(hashes[k] != digest(v) for k, v in sources.items()):
        raise ValueError("Render inputs or native worker changed during the contact preflight")
    worst = max(samples, key=lambda row: row["gap_mm"])
    # Include job overrides, particularly bindings, placements and FPS, in shot identity.
    job_hash = hashlib.sha256(json.dumps(job, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(format="flint-director-contact-v1", source_hashes=hashes, worker_sha256=worker_hash,
                job_sha256=job_hash, fps=job["fps"], frame_count=count, spec=spec, samples=samples,
                sample_count=len(samples), tolerance_mm=spec["tolerance_mm"], worst_frame=worst["frame"],
                worst_mm=worst["gap_mm"], passed=worst["gap_mm"] <= spec["tolerance_mm"])
