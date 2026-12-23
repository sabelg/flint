"""Recover visible exterior patches from an incomplete 3DRealCar cache in ARKit coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation, Slerp
from skimage.measure import marching_cubes

HERE = Path(__file__).resolve().parent


def build(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    expected = json.loads((HERE / "capture.json").read_text())["photographs"]
    hold = {
        Path(n).stem
        for n in json.loads((HERE / "baselines/brush-split.json").read_text())[
            "held_out"
        ]
    }
    numbers = lambda p: int(p.stem.split("_")[1])
    poses = {numbers(p): json.loads(p.read_text()) for p in raw.glob("frame_*.json")}
    for p in raw.glob("frame_*.json"):
        ref = expected.get(p.with_suffix(".jpg").name)
        if ref and hashlib.sha256(p.read_bytes()).hexdigest() != ref["pose_sha256"]:
            raise ValueError("Camera checksum mismatch: " + p.name)
    keys = np.array(sorted(poses))
    extr = np.array([np.reshape(poses[k]["cameraPoseARFrame"], (4, 4)) for k in keys])
    rotations = Slerp(keys, Rotation.from_matrix(extr[:, :3, :3]))

    def camera(n):
        if n < keys[0] or n > keys[-1] or np.abs(keys - n).min() > 20:
            return None
        idx = np.abs(keys - n).argmin()
        K = np.reshape(poses[keys[idx]]["intrinsics"], (3, 3))
        R = rotations(n).as_matrix() @ np.diag([1, -1, -1])
        C = np.array([np.interp(n, keys, extr[:, i, 3]) for i in range(3)])
        return K, R, C

    # Same capture's published scanner bounds constrain the region of interest.
    low, high = np.array(
        json.loads((HERE / "baselines/scanner.json").read_text())["bounds"]
    )
    step = 0.023
    grid = np.stack(
        np.meshgrid(*(np.arange(a, b, step) for a, b in zip(low, high)), indexing="ij"),
        -1,
    )
    xyz = grid.reshape(-1, 3)
    sums = np.zeros(len(xyz))
    votes = np.zeros(len(xyz))
    depth_count = 0
    exact = 0
    for path in sorted(raw.glob("depth_*.png")):
        n = numbers(path)
        cam = camera(n)
        if cam is None or f"frame_{n:05d}" in hold:
            continue
        dep = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) * 0.001
        K, R, C = cam
        local = (xyz - C) @ R
        pixels = local @ K.T
        uv = pixels[:, :2] / np.maximum(0.001, pixels[:, 2:3])
        u, v = (
            np.floor((uv + 0.5) * [dep.shape[1] / 1920, dep.shape[0] / 1440])
            .astype(int)
            .T
        )
        valid = (
            (local[:, 2] > 0.1)
            & (u >= 0)
            & (v >= 0)
            & (u < dep.shape[1])
            & (v < dep.shape[0])
        )
        ids = np.flatnonzero(valid)
        d = dep[v[ids], u[ids]]
        delta = d - local[ids, 2]
        accept = (d > 0.2) & (d < 10) & (delta >= -0.09)
        ids = ids[accept]
        votes[ids] += 1
        sums[ids] += np.clip(delta[accept] / 0.09, -1, 1)
        depth_count += 1
        exact += n in poses
    shape = grid.shape[:-1]
    supported = ndimage.binary_erosion((votes >= 3).reshape(shape))
    field = np.where(votes, sums / np.maximum(votes, 1), 1).reshape(shape)
    verts, faces, _, _ = marching_cubes(
        field, 0, mask=supported, allow_degenerate=False
    )
    mesh = trimesh.Trimesh(low + verts * step, faces, process=True)
    # Keep the supported exterior inside the ROI; exclude disconnected ground observations.
    mesh = max(mesh.split(only_watertight=False), key=lambda m: m.area)
    centers = mesh.triangles_center
    norm = mesh.face_normals
    photos = []
    scores = []
    for path in sorted(raw.glob("frame_*.jpg")):
        cam = camera(numbers(path))
        if not cam or path.stem in hold:
            continue
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != expected[path.name]["rgb_sha256"]
        ):
            raise ValueError(path.name)
        K, R, C = cam
        local = (centers - C) @ R
        uv = local @ K.T
        uv = uv[:, :2] / np.maximum(0.001, uv[:, 2:3])
        rays = C - centers
        dist = np.linalg.norm(rays, axis=1)
        if (
            not scores
            and np.median(
                (mesh.vertex_normals * (mesh.vertices - mesh.centroid)).sum(1)
            )
            < 0
        ):
            mesh.invert()
            norm = mesh.face_normals
        facing = (rays * norm).sum(1) / dist
        vis = (
            (local[:, 2] > 0.1)
            & (uv[:, 0] > 4)
            & (uv[:, 1] > 4)
            & (uv[:, 0] < 1916)
            & (uv[:, 1] < 1436)
            & (facing > 0.14)
        )
        scores.append(np.where(vis, facing - 0.025 * dist, -np.inf))
        photos.append((path, K, R, C))
    scores = np.array(scores)
    owners = np.argmax(scores, axis=0)
    ok = np.isfinite(scores.max(0))
    scene = trimesh.Scene()
    for i, (path, K, R, C) in enumerate(photos):
        ff = mesh.faces[ok & (owners == i)]
        if not len(ff):
            continue
        indices, new = np.unique(ff, return_inverse=True)
        v = mesh.vertices[indices]
        uvw = ((v - C) @ R) @ K.T
        uv = uvw[:, :2] / uvw[:, 2:3] / [1920, 1440]
        uv[:, 1] = 1 - uv[:, 1]
        with Image.open(path) as img:
            im = img.copy()
            im.thumbnail((1280, 960))
            im.format = "JPEG"
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=im, metallicFactor=0, roughnessFactor=1, doubleSided=True
        )
        obj = trimesh.Trimesh(
            v,
            new.reshape(-1, 3),
            visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
            process=False,
        )
        scene.add_geometry(obj, node_name=path.stem)
    scene.export(out / "honda-depth.glb")
    report = {
        "representation": "partial captured exterior, measured depths and interpolated poses",
        "depth_maps": depth_count,
        "exact_depth_poses": int(exact),
        "photos": len(photos),
        "triangles": int(ok.sum()),
        "voxel_m": step,
        "reference_bounds": "Mac scanner manifest; same capture",
        "coverage": "unknown, unsupported cells omitted",
        "source": "3DRealCar 2024_09_26_09_10_53, Du et al., Apache-2.0",
    }
    (out / "evidence.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(args.raw, args.out)
