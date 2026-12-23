"""Bake an embedded photographic atlas with measured occlusion testing and foreground padding."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt
from surface import View, choose

cv2.setNumThreads(1)


def bake(root, run, dest, tiles=5):
    start = time.monotonic()
    frames = root / "derived/frames" / run
    src = frames / "cameras.json"
    records = [r for r in json.loads(src.read_text()) if r["role"] == "training"]
    views = [View(frames, r) for r in records]
    m = trimesh.load(root / "derived/meshes" / run / "surface.ply", process=False)
    capture = json.loads((root / "metadata/manifest-v2.json").read_text())
    sources = {
        Path(r["source"]).stem: r for r in capture["frames"] if r["role"] == "training"
    }
    if tiles < 1 or tiles * tiles > len(views):
        raise ValueError("Invalid tile count")
    active = choose(views, tiles * tiles, m.bounds.mean(axis=0))
    width = tiles * 1280
    height = tiles * 960
    pixels = Image.new("RGB", (width, height))
    xyz = m.triangles_center.astype("f")
    normal = m.face_normals.astype("f")
    score = np.full(len(xyz), -np.inf)
    best = np.zeros(len(xyz), int)
    layout = []
    for i, v in enumerate(active):
        raw = Path(v.path).stem
        ref = sources[raw]
        depth = cv2.imread(str(root / ref["depth"]["path"]), -1) * 0.001
        img = cv2.imread(str(root / ref["image"]["path"]))
        img = cv2.resize(img, (1280, 960), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(v.mask, (1280, 960)) > 127
        dist, nearest = distance_transform_edt(~mask, return_indices=True)
        img[~mask] = 0
        pad = (~mask) & (dist < 20)
        img[pad] = img[nearest[0][pad], nearest[1][pad]]
        x, y = (i % tiles) * 1280, (i // tiles) * 960
        pixels.paste(Image.fromarray(img[:, :, ::-1]), (x, y))
        layout.append((x, y))
        d, valid = v.sample(xyz)
        uv, z = v.project(xyz)
        sensor = depth[
            np.clip(
                (uv[:, 1] * depth.shape[0] / v.h).astype(int), 0, depth.shape[0] - 1
            ),
            np.clip(
                (uv[:, 0] * depth.shape[1] / v.w).astype(int), 0, depth.shape[1] - 1
            ),
        ]
        direction = v.center - xyz
        distance = np.linalg.norm(direction, axis=1)
        facing = np.sum(direction * normal, axis=1) / distance
        residual = np.abs(sensor - z)
        s = (
            facing
            - 0.16 * np.log(distance)
            - np.clip(0.2 - d / 35, 0, 1)
            - 1.1 * np.clip((residual - 0.067) * 6, 0, 1)
            - 10 * (~valid)
            - 3 * (d < 0)
        )
        improve = s > score
        best[improve] = i
        score[improve] = s[improve]
    uv = np.zeros((len(best), 3, 2), np.float32)
    for i, v in enumerate(active):
        ids = best == i
        coord, _ = v.project(m.triangles[ids].reshape(-1, 3))
        x, y = layout[i]
        uv[ids] = (
            (
                np.clip(coord, [1, 1], [v.w - 2, v.h - 2]) * [1280 / v.w, 960 / v.h]
                + [x + 0.5, y + 0.5]
            )
            / [width, height]
        ).reshape(-1, 3, 2)
    uv[:, :, 1] = 1 - uv[:, :, 1]
    pixels.format = "JPEG"
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=pixels, metallicFactor=0, roughnessFactor=1, doubleSided=True
    )
    vis = trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2), material=mat)
    mesh = trimesh.Trimesh(
        m.triangles.reshape(-1, 3),
        np.arange(len(best) * 3).reshape(-1, 3),
        vertex_normals=m.vertex_normals[m.faces].reshape(-1, 3),
        visual=vis,
        process=False,
    )
    mesh.metadata.update(
        source="Measured RGB-D", state="exterior-closed", identity=root.name
    )
    blob = mesh.export(file_type="glb")
    with dest.open("xb") as target:
        target.write(blob)
    np.savez_compressed(
        root / "derived/textures" / (run + ".npz"),
        view=best,
        score=score,
        sources=[v.name for v in active],
    )
    print(len(blob), len(best), time.monotonic() - start)


if __name__ == "__main__":
    bake(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
