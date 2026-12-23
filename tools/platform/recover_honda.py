"""Verify transferred Mac originals against the published baseline, then import them privately."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .client import Flint


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("project")
    args = parser.parse_args()
    docs = Path(__file__).resolve().parents[2] / "docs/research/automotive"
    capture = json.loads((docs / "capture.json").read_text())["photographs"]
    gauss = json.loads((docs / "baselines/gaussian.json").read_text())["result"]
    scan = json.loads((docs / "baselines/scanner.json").read_text())["sha256"]
    known = {
        scan: "scan",
        gauss["sha256"]: "gaussian",
        gauss["raw_ply_sha256"]: "checkpoint",
    }
    transferred = args.root / "display-hashes.json"
    if transferred.exists():
        display = json.loads(transferred.read_text())
        for name in ("photo.glb", "blind.glb", "rgbd.glb"):
            rel = "public/visuals/realcar/" + name
            if rel in display:
                path = args.root / rel
                if (
                    not path.is_file()
                    or path.is_symlink()
                    or checksum(path) != display[rel]
                ):
                    raise ValueError("Mac derivative checksum mismatch: " + rel)
                known[display[rel]] = Path(name).stem
    for d in capture.values():
        known[d["rgb_sha256"]] = "original"
        known[d["pose_sha256"]] = "camera"
    files = {}
    for p in args.root.rglob("*"):
        if (
            not p.is_file()
            or p.is_symlink()
            or p.suffix.lower() not in {".jpg", ".json", ".ply", ".glb", ".splat"}
        ):
            continue
        digest = checksum(p)
        if digest in known:
            files.setdefault(digest, p)
    if not files:
        raise SystemExit("No file matched the published Honda hashes")
    cl = Flint(
        os.environ["FLINT_URL"], Path(os.environ["FLINT_KEY_FILE"]).read_text().strip()
    )
    base = f"/v1/projects/{args.project}"
    photos = []
    poses = {}
    jobs = {}
    pose_assets = []
    photo_names = {d["rgb_sha256"]: name for name, d in capture.items()}
    for digest, p in files.items():
        role = known[digest]
        if role == "camera":
            poses[digest] = json.loads(p.read_text())
            pose_assets.append(cl.upload(args.project, p))
            continue
        if role == "original":
            photos.append((photo_names[digest], cl.upload(args.project, p)))
            continue
        cap = cl.capture(
            args.project,
            [p],
            kind="automotive",
            source="3DRealCar HQ200 2024_09_26_09_10_53, Du et al.; verified Mac baseline",
            license="Apache-2.0",
            metadata={
                "sha256": digest,
                "title": "Honda · " + role,
                "appearance": "photo",
            },
        )
        if role != "checkpoint":
            jobs[role] = cl.request(base + "/models", {"capture": cap})["id"]
    if pose_assets:
        cl.request(
            base + "/captures",
            {
                "kind": "automotive",
                "source": "3DRealCar HQ200, Du et al.; byte-verified ARKit metadata",
                "license": "Apache-2.0",
                "coordinate_system": "ARKit world metres",
                "assets": pose_assets,
                "metadata": {"role": "cameras", "capture": "2024_09_26_09_10_53"},
            },
        )
    if scan in files and gauss["sha256"] in files:
        cap = cl.capture(
            args.project,
            [files[scan], files[gauss["sha256"]]],
            kind="automotive",
            source="3DRealCar HQ200, Du et al.; byte-verified Mac scanner reference and calibrated Brush export",
            license="Apache-2.0",
            coordinate_system="ARKit world metres",
            metadata={
                "alignment": "shared-coordinate-frame",
                "title": "Honda · escaneo y gaussianas del Mac",
                "appearance": "photo",
            },
        )
        jobs["hybrid"] = cl.request(base + "/models", {"capture": cap})["id"]
    # Poses are indexed by their archived filename and digest. Keep each session under API size limits.
    for i in range(0, len(photos), 12):
        chunk = photos[i : i + 12]
        cl.request(
            base + "/captures",
            {
                "kind": "automotive",
                "source": "3DRealCar HQ200, Du et al.; byte-verified Mac originals",
                "license": "Apache-2.0",
                "assets": [key for _, key in chunk],
                "metadata": {
                    "capture": "2024_09_26_09_10_53",
                    "frames": [
                        {
                            "asset": key,
                            "original": name,
                            "pose_sha256": capture[name]["pose_sha256"],
                            "camera": poses.get(capture[name]["pose_sha256"]),
                        }
                        for name, key in chunk
                    ],
                },
            },
        )
    print(
        json.dumps(
            {
                "verified_photos": len(photos),
                "verified_poses": len(poses),
                "baseline_files": len(files),
                "jobs": jobs,
                "preserved_transfer": str(args.root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
