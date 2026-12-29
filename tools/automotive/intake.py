"""Read-only capture review with content-addressed, reusable analysis results."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def review(queue, cache):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform"))
    import pipelines

    cache.mkdir(exist_ok=True, parents=True)
    reports = []
    for region, kind, paths in queue:
        inputs = []
        for i, path in enumerate(paths):
            inputs.append(
                {
                    "id": str(i),
                    "name": path.name,
                    "path": str(path),
                    "digest": digest(path),
                    "media": "image/png"
                    if path.suffix.lower() == ".png"
                    else "image/jpeg",
                }
            )
        signature = [
            region,
            kind,
            [(item["name"], item["digest"]) for item in inputs],
            digest(Path(pipelines.__file__)),
            "review-1",
        ]
        key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        dest = cache / key
        if not (dest / "report.json").exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                staged = Path(tmp) / "result"
                staged.mkdir()
                if kind == "video":
                    previous = pipelines.OUT
                    try:
                        pipelines.OUT = staged
                        report = pipelines.video_frames({"max_frames": 48}, inputs)
                    finally:
                        pipelines.OUT = previous
                else:
                    report = pipelines.inspect_images({"operation": "analysis"}, inputs)
                    for row in report["images"]:
                        for k in ("latitude", "longitude", "altitude_exif_m"):
                            row.pop(k, None)
                report["source_hashes"] = [item["digest"] for item in inputs]
                (staged / "report.json").write_text(json.dumps(report, indent=2))
                try:
                    staged.rename(dest)
                except OSError:
                    if not (dest / "report.json").is_file():
                        raise
        report = json.loads((dest / "report.json").read_text())
        reports.append(
            {
                "region": region,
                "kind": kind,
                "checkpoint": key,
                "observations": report.get("unique", len(report.get("selected", []))),
                "weak_pairs": sum(
                    p["homography_inliers"] < 12
                    for p in report.get("adjacent_pair_evidence", [])
                ),
            }
        )
    return reports


def register(source, target, tolerance):
    """Fit an orientation-preserving similarity using corresponding static landmarks.

    Target points and error tolerance are in metres. This is a proposed transform
    only. Surface agreement and masks must be reviewed before combining layers.
    """
    import numpy as np

    a, b = np.asarray(source, float), np.asarray(target, float)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] != 3
        or len(a) < 4
        or not np.isfinite([a, b]).all()
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError(
            "Expected four or more corresponding landmarks and positive tolerance"
        )
    x, y = a - a.mean(0), b - b.mean(0)
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 3:
        raise ValueError("Use non-coplanar landmarks on static components")
    u, _, vh = np.linalg.svd(x.T @ y)
    rot = vh.T @ u.T
    if np.linalg.det(rot) < 0:
        raise ValueError("Mirrored frame or inconsistent point order")
    scale = float(((x @ rot.T) * y).sum() / (x * x).sum())
    m = np.eye(4)
    m[:3, :3] = scale * rot
    m[:3, 3] = b.mean(0) - m[:3, :3] @ a.mean(0)
    errors = np.linalg.norm(a @ m[:3, :3].T + m[:3, 3] - b, axis=1)
    if float(errors.max()) > tolerance:
        raise ValueError("Landmark residual exceeds the supplied tolerance")
    return {
        "matrix": m.tolist(),
        "residualsMetres": errors.tolist(),
        "approval": "Unreviewed",
    }
