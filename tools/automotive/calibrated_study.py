"""Prepare a Brush study from ordered, calibrated, rectified RGB photographs.

Input records contain image, 3x3 K and 4x4 OpenCV camera-to-world. Final test
images stay outside Brush's input directory. Poses are supplied calibration.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image


def rectify(report, archive_data, download, destination, resolution):
    import io
    import zipfile

    from PIL import ImageOps
    from scipy.spatial.transform import Rotation

    frames = {r["sfm_name"]: r for r in report["images"] if r.get("sfm_name")}
    normalized = destination / "rectified"
    normalized.mkdir(parents=True, exist_ok=False)
    records = []
    with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:

        def lines(name):
            return [
                s
                for s in archive.read(name).decode().splitlines()
                if not s.startswith("#")
            ]

        cameras = {s.split()[0]: s.split()[1:] for s in lines("cameras.txt")}
        for row in sorted(lines("images.txt")[::2], key=lambda s: s.split()[-1]):
            tokens = row.split()
            cam = cameras[tokens[8]]
            r = frames[tokens[9]]
            if cam[0] != "SIMPLE_RADIAL":
                raise ValueError("Requires SIMPLE_RADIAL camera")
            W, H, f, cx, cy, k = map(float, cam[1:])
            with Image.open(io.BytesIO(download(r["asset"]))) as src:
                rgb = ImageOps.exif_transpose(src).convert("RGB")
                rgb.thumbnail((resolution, resolution), Image.Resampling.LANCZOS)
                K = np.diag([rgb.width / W, rgb.height / H, 1]) @ np.array(
                    [[f, 0, cx], [0, f, cy], [0, 0, 1]]
                )
                corrected = cv2.undistort(
                    np.asarray(rgb), K, np.array([k, 0, 0, 0.0]), None, K
                )
            w, x, y, z = map(float, tokens[1:5])
            rt = np.eye(4)
            rt[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
            rt[:3, 3] = np.array(tokens[5:8], float)
            name = f"view_{len(records):04}.png"
            Image.fromarray(corrected).save(normalized / name)
            records.append(
                {
                    "image": name,
                    "K": K.tolist(),
                    "c2w": np.linalg.inv(rt).tolist(),
                    "asset": r["asset"],
                }
            )
    manifest = normalized / "cameras.json"
    manifest.write_text(json.dumps(records))
    return manifest


def seed_points(views):
    """Triangulate neighbouring training views under fixed supplied calibration."""
    xyz, colors = [], []
    sift = cv2.SIFT_create(nfeatures=2400)
    all_features = []
    for rgb, P, K, pose in views:
        kp, desc = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        all_features.append((np.array([p.pt for p in kp]), desc))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i, (rgb, P, K, pose) in enumerate(views):
        uv, desc = all_features[i]
        if desc is None:
            continue
        for j in range(i + 1, min(i + 4, len(views))):
            uv2, desc2 = all_features[j]
            if desc2 is None or len(desc2) < 2:
                continue
            good = [
                a
                for a, b in matcher.knnMatch(desc, desc2, k=2)
                if a.distance < 0.75 * b.distance
            ]
            if len(good) < 8:
                continue
            a = uv[[m.queryIdx for m in good]]
            b = uv2[[m.trainIdx for m in good]]
            P2 = views[j][1]
            x = cv2.triangulatePoints(P, P2, a.T, b.T).T
            keep = np.abs(x[:, 3]) > 1e-10
            x, a, b = x[keep], a[keep], b[keep]
            x = x / x[:, 3, None]
            u = x @ P.T
            v = x @ P2.T
            r1 = x[:, :3] - pose[:3, 3]
            r2 = x[:, :3] - views[j][3][:3, 3]
            cosine = np.sum(r1 * r2, axis=1) / np.maximum(
                1e-12, np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1)
            )
            use = (
                (u[:, 2] > 0)
                & (v[:, 2] > 0)
                & (cosine < np.cos(np.deg2rad(1)))
                & (cosine > 0)
            )
            use &= (np.linalg.norm(u[:, :2] / u[:, 2:] - a, axis=1) < 1.6) & (
                np.linalg.norm(v[:, :2] / v[:, 2:] - b, axis=1) < 1.6
            )
            pix = np.rint(a[use]).astype(int)
            xyz.extend(x[use, :3])
            colors.extend(
                rgb[
                    pix[:, 1].clip(0, rgb.shape[0] - 1),
                    pix[:, 0].clip(0, rgb.shape[1] - 1),
                ]
            )
    if len(xyz) < 32:
        raise ValueError(
            "Insufficient training-view triangulation with supplied calibration"
        )
    return trimesh.points.PointCloud(xyz, colors=colors)


def prepare(source, dest, width):
    records = json.loads(source.read_text())
    if len(records) < 10:
        raise ValueError("Use at least ten ordered views for this three-way study")
    if dest.exists():
        raise FileExistsError("Use a new study directory")
    data = dest / "data"
    data.mkdir(parents=True)
    by_split = {"train": [], "val": [], "final": []}
    views = []
    sources = []
    seen = set()
    for i, rec in enumerate(records):
        path = source.parent / rec["image"]
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum in seen:
            raise ValueError("Duplicate photograph across study inputs")
        seen.add(checksum)
        split = "final" if i % 10 == 4 else "val" if i % 10 == 8 else "train"
        folder = dest / "final" if split == "final" else data
        folder.mkdir(exist_ok=True)
        filename = f"view_{i:04}.png"
        with Image.open(path) as src:
            if src.getexif().get(274, 1) != 1:
                raise ValueError("Rectify EXIF rotation before importing calibration")
            w, h = src.size
            im = src.convert("RGB")
            im.thumbnail((width, width), Image.Resampling.LANCZOS)
        im.save(folder / filename)
        K = np.diag([im.width / w, im.height / h, 1]) @ np.array(rec["K"])
        pose = np.asarray(rec["c2w"], float)
        frame = {
            "file_path": filename,
            "w": im.width,
            "h": im.height,
            "fl_x": K[0, 0],
            "fl_y": K[1, 1],
            "cx": K[0, 2],
            "cy": K[1, 2],
            "transform_matrix": (pose @ np.diag([1, -1, -1, 1])).tolist(),
        }
        by_split[split].append(frame)
        sources.append({"image": rec["image"], "split": split, "sha256": checksum})
        if split == "train":
            views.append((np.asarray(im), K @ np.linalg.inv(pose)[:3], K, pose))
    mesh = seed_points(views)
    mesh.export(data / "seed.ply")
    for split, frames in by_split.items():
        obj = {"frames": frames}
        if split == "train":
            obj["ply_file_path"] = "seed.ply"
        folder = dest / "final" if split == "final" else data
        (folder / f"transforms_{split}.json").write_text(json.dumps(obj))
    (dest / "split.json").write_text(
        json.dumps(
            {
                "resolution": width,
                "seed_points": len(mesh.vertices),
                "sources": sources,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--resolution",
        type=int,
        choices=range(128, 2049),
        metavar="128..2048",
        default=640,
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    prepare(args.cameras, args.dest, args.resolution)
