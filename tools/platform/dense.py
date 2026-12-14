"""Bounded COLMAP MVS from an immutable sparse model. Export supported camera patches."""

import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageOps
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

OUT = Path("output")


def dense(spec, inputs):
    files = {i["id"]: i["path"] for i in inputs}
    report = json.loads(Path(spec["derived"]["capture.json"]).read_text())
    root = Path("dense")
    sparse = Path("calibrated")
    photos = Path("rgb")
    for folder in (root, sparse, photos):
        folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(spec["derived"]["cameras.zip"]) as archive:
        for name in ("cameras.txt", "images.txt", "points3D.txt"):
            (sparse / name).write_bytes(archive.read(name))
    camrows = [
        s.split()
        for s in (sparse / "cameras.txt").read_text().splitlines()
        if s and not s.startswith("#")
    ]
    cameras = {r[0]: tuple(map(int, r[2:4])) for r in camrows}
    lines = [
        s
        for s in (sparse / "images.txt").read_text().splitlines()
        if not s.startswith("#")
    ]
    frames = {r["sfm_name"]: r for r in report["images"] if r.get("sfm_name")}
    if not 3 <= len(lines[::2]) <= 64:
        raise ValueError("Dense worker requires 3 to 64 registered views")
    for s in lines[::2]:
        row = s.split()
        name = row[9]
        if Path(name).name != name:
            raise ValueError("Invalid camera image name")
        with Image.open(files[frames[name]["asset"]], formats=("PNG", "JPEG")) as image:
            im = ImageOps.exif_transpose(image).convert("RGB")
            im = im.resize(cameras[row[8]], Image.Resampling.LANCZOS)
            im.save(photos / name, quality=94)
    # COLMAP skips existing maps. Discard only incomplete worker-generated binary maps before a retry.
    for subdir, channels in (("depth_maps", 1), ("normal_maps", 3)):
        for item in (root / "stereo" / subdir).glob("*.bin"):
            valid = False
            if item.is_file() and not item.is_symlink():
                with item.open("rb") as f:
                    parts = f.read(64).split(b"&", 3)
                if len(parts) == 4 and all(n.isdigit() for n in parts[:3]):
                    w, h, c = map(int, parts[:3])
                    valid = (
                        0 < w <= spec["resolution"]
                        and 0 < h <= spec["resolution"]
                        and c == channels
                        and item.stat().st_size
                        == len(b"&".join(parts[:3])) + 1 + 4 * w * h * c
                    )
            if not valid:
                item.unlink()
    width = spec["resolution"]

    def run(stage, *args):
        print(stage, flush=True)
        with Path("dense.log").open("ab") as log:
            result = subprocess.run(
                [os.environ["FLINT_COLMAP"], *map(str, args)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            with Path("dense.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 1600))
                tail = log.read().decode(errors="replace").strip().splitlines()
            raise ValueError(
                f"{stage} exited {result.returncode}: " + " ".join(tail[-2:])[:180]
            )

    run(
        "Rectifying registered cameras",
        "image_undistorter",
        "--image_path",
        photos,
        "--input_path",
        sparse,
        "--output_path",
        root,
        "--max_image_size",
        width,
    )
    cfg = root / "stereo/patch-match.cfg"
    fixed = spec.get("capture_manifest", {}).get("metadata", {}).get("colmap_cameras")
    extra = []
    if fixed and len(lines[::2]) >= 3:
        # With externally solved poses, pair views by actual projected overlap.
        # A solved model may have too few shared triangulated tracks for COLMAP's auto selector.
        xyz = np.loadtxt(
            sparse / "points3D.txt", comments="#", usecols=(1, 2, 3), ndmin=2
        )
        names = []
        seen = []
        eyes = []
        directions = []
        depths = []
        for s in lines[::2]:
            r = s.split()
            n = r[9]
            k = np.asarray(fixed[frames[n]["asset"]]["pinhole"])
            qw, qx, qy, qz = map(float, r[1:5])
            rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            translation = np.array(r[5:8], float)
            local = xyz @ rot.T + translation
            z = local[:, 2]
            pixel = local[:, :2] / np.maximum(z[:, None], 1e-7) * k[2:4] + k[4:6]
            inside = (z > 0) & (pixel >= 0).all(1) & (pixel < k[:2]).all(1)
            depths.extend(z[inside].tolist())
            seen.append(inside)
            eyes.append(-rot.T @ translation)
            names.append(n)
            directions.append(rot[2])
        if not depths:
            raise ValueError("Calibrated poses have no positive-depth landmarks")
        scale = np.median(depths)
        config = []
        for i, n in enumerate(names):
            ranked = []
            for j in range(len(names)):
                if i == j:
                    continue
                baseline = np.linalg.norm(eyes[i] - eyes[j]) / max(scale, 1e-8)
                overlap = np.count_nonzero(seen[i] & seen[j]) / max(
                    1, np.count_nonzero(seen[i] | seen[j])
                )
                score = (
                    overlap
                    + max(-1, np.dot(directions[i], directions[j])) * 0.5
                    - abs(baseline - 0.35) * 0.5
                )
                ranked.append((score, names[j]))
            config.extend(
                [n, ", ".join(name for _, name in sorted(ranked, reverse=True)[:5])]
            )
        cfg.write_text("\n".join(config) + "\n")
        near, far = np.percentile(depths, [2, 98])
        extra = [
            "--PatchMatchStereo.depth_min",
            max(0.001, float(near * 0.45)),
            "--PatchMatchStereo.depth_max",
            float(far * 1.8),
        ]
    else:
        cfg.write_text(cfg.read_text().replace("__auto__, 20", "__auto__, 5"))
    run(
        "Estimating multi-view depth",
        "patch_match_stereo",
        "--workspace_path",
        root,
        "--PatchMatchStereo.max_image_size",
        width,
        "--PatchMatchStereo.num_iterations",
        3,
        "--PatchMatchStereo.num_samples",
        8,
        "--PatchMatchStereo.window_radius",
        4,
        *extra,
        "--PatchMatchStereo.cache_size",
        0.5,
    )
    run(
        "Fusing depth maps",
        "stereo_fusion",
        "--workspace_path",
        root,
        "--output_path",
        root / "fused.ply",
        "--StereoFusion.min_num_pixels",
        3,
        "--StereoFusion.num_threads",
        2,
        "--StereoFusion.cache_size",
        0.5,
    )
    run(
        "Reading rectified poses",
        "model_converter",
        "--input_path",
        root / "sparse",
        "--output_path",
        sparse,
        "--output_type",
        "TXT",
    )
    (root / "fused.ply").rename(OUT / "dense.ply")
    cloud = trimesh.load(OUT / "dense.ply", process=False)
    if not hasattr(cloud, "vertices") or len(cloud.vertices) < 100:
        raise ValueError("Fewer than 100 fused samples; insufficient stereo support")
    supplied = (
        spec.get("capture_manifest", {}).get("metadata", {}).get("axis")
        if fixed
        else None
    )
    metrics = surface(root, sparse, cloud.vertices, supplied)
    if spec["georeference"]:
        from aerial import aerial

        geo = aerial(spec, inputs, dense_points=np.asarray(cloud.vertices))
        metrics.pop("opening_view", None)
        metrics["mesh_units"] = "m"
        metrics["georeferencing"] = geo
    with zipfile.ZipFile(
        OUT / "depth-maps.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        for path in sorted((root / "stereo/depth_maps").glob("*.geometric.bin")):
            archive.write(path, "depth/" + path.name)
        for name in ("cameras.txt", "images.txt"):
            archive.write(sparse / name, name)
    return {
        "representation": "Photographic multi-view surface",
        "fused_points": len(cloud.vertices),
        "backend": "COLMAP CUDA PatchMatch + geometric consistency and stereo fusion",
        "registered": len(lines[::2]),
        **metrics,
    }


def surface(root, sparse, points, supplied_axis=None):
    """Build a texture patch only where neighboring depths agree with the fused cloud."""
    from PIL import Image

    tree = cKDTree(points)
    cams = {
        r[0]: list(map(float, r[2:]))
        for r in (
            s.split()
            for s in (sparse / "cameras.txt").read_text().splitlines()
            if s and not s.startswith("#")
        )
    }
    lines = [
        s
        for s in (sparse / "images.txt").read_text().splitlines()
        if not s.startswith("#")
    ]
    scene = trimesh.Scene()
    faces_total = 0
    best_faces = 0
    view = None
    for s in lines[::2]:
        r = s.split()
        name = r[9]
        w, h, fx, fy, cx, cy = cams[r[8]]
        path = root / "stereo/depth_maps" / (name + ".geometric.bin")
        if not path.is_file():
            continue
        with path.open("rb") as f:
            header = b""
            while header.count(b"&") < 3 and len(header) < 50:
                header += f.read(1) or b"!"
            W, H, channels = map(int, header[:-1].split(b"&"))
            if channels != 1:
                raise ValueError("Unexpected depth layout")
            depth = np.fromfile(f, "<f4").reshape(H, W)
        step = max(3, int(max(W, H) / 160))
        y, x = np.mgrid[:H:step, :W:step]
        z = depth[::step, ::step]
        valid = np.isfinite(z) & (z > 0)
        z = np.where(valid, z, 0)
        local = np.stack(
            [((x + 0.5) * w / W - cx) * z / fx, ((y + 0.5) * h / H - cy) * z / fy, z],
            axis=-1,
        )
        qw, qx, qy, qz = map(float, r[1:5])
        rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        xyz = (local - np.array(r[5:8], float)) @ rot
        separation = z * (w / W) * step / fx
        distance = tree.query(xyz.reshape(-1, 3))[0].reshape(z.shape)
        valid &= distance < 2.4 * separation
        idx = np.arange(z.size).reshape(z.shape)
        triangles = np.vstack(
            [
                np.stack([idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:]], axis=-1).reshape(
                    -1, 3
                ),
                np.stack([idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(
                    -1, 3
                ),
            ]
        )
        triangles = triangles[valid.ravel()[triangles].all(1)]
        triangles = triangles[
            np.ptp(z.ravel()[triangles], axis=1)
            < separation.ravel()[triangles].min(1) * 4
        ]
        if not len(triangles):
            continue
        used, remap = np.unique(triangles, return_inverse=True)
        uv = np.stack([(x + 0.5) / W, 1 - (y + 0.5) / H], axis=-1).reshape(-1, 2)[used]
        with Image.open(root / "images" / name) as im:
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=im.copy(),
                metallicFactor=0,
                roughnessFactor=1,
                doubleSided=True,
            )
        mesh = trimesh.Trimesh(
            xyz.reshape(-1, 3)[used], remap.reshape(-1, 3), process=False
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        scene.add_geometry(mesh, node_name=name)
        faces_total += len(triangles)
        if len(triangles) > best_faces:
            from models import opening_view

            world = np.eye(4)
            world[:3, :3] = rot.T @ np.diag([1, -1, -1])
            world[:3, 3] = -rot.T @ np.asarray(r[5:8], float)
            view = opening_view({"transform_matrix": world, "h": h, "fl_y": fy}, points)
            best_faces = len(triangles)
    if not faces_total:
        raise ValueError("Depth maps do not support connected faces")
    transform = np.eye(4)
    if supplied_axis == "Z-up":
        transform[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        scene.apply_transform(transform)
        # Fit the observed main region rather than distant scaffold points.
        pts = points @ transform[:3, :3].T
        low, high = np.percentile(pts, [1, 99], axis=0)
        target = (low + high) / 2
        eye = target + np.array([0.83, 0.65, 0.92]) * np.linalg.norm(high - low) * 0.84
        view = {
            "eye": eye.tolist(),
            "up": [0, 1, 0],
            "target": target.tolist(),
            "vertical_fov_deg": 48,
        }
    scene.export(OUT / "surface.glb")
    return {
        "opening_view": view,
        "glb_from_sfm": transform.tolist(),
        "triangles": faces_total,
        "textured_views": len(scene.geometry),
        "coverage": "open patches supported by fusion; unobserved surfaces omitted",
    }
