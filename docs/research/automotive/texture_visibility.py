"""Compare texture ownership on the existing partial Honda mesh with one withheld RGB camera."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial.transform import Rotation, Slerp


def evaluate(raw, cached, output, validation):
    here = Path(__file__).parent
    declared = json.loads((here / "capture.json").read_text())["photographs"]
    final = {
        Path(n).stem
        for n in json.loads((here / "baselines/brush-split.json").read_text())[
            "held_out"
        ]
    }
    if Path(validation).stem in final:
        raise ValueError("Final camera is reserved")

    def number(p):
        return int(p.stem.split("_")[1])

    poses = {
        number(p): np.array(json.loads(p.read_text())["cameraPoseARFrame"]).reshape(
            4, 4
        )
        for p in raw.glob("frame_*.json")
    }
    keys = sorted(poses)
    rotations = Slerp(keys, Rotation.from_matrix([poses[k][:3, :3] for k in keys]))
    mesh = trimesh.load_scene(cached, process=False).to_geometry()
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    centers = mesh.triangles_center
    paths = sorted(p for p in raw.glob("frame_*.jpg") if p.stem not in final)
    items = []
    for p in paths:
        if hashlib.sha256(p.read_bytes()).hexdigest() != declared[p.name]["rgb_sha256"]:
            raise ValueError(p.name)
        n = number(p)
        k = min(keys, key=lambda i: abs(i - n))
        if abs(k - n) > 20 or not keys[0] <= n <= keys[-1]:
            continue
        intr = np.array(
            json.loads((raw / f"frame_{k:05d}.json").read_text())["intrinsics"]
        ).reshape(3, 3)
        rot = rotations(n).as_matrix() @ np.diag([1, -1, -1])
        eye = np.array(
            [np.interp(n, keys, [poses[i][axis, 3] for i in keys]) for axis in range(3)]
        )
        v = (centers - eye) @ rot
        depth = v[:, 2]
        pix = v @ intr.T
        xy = pix[:, :2] / np.maximum(0.001, pix[:, 2:])
        with Image.open(p) as im:
            rgb = np.array(im.convert("RGB"))
        h, w = rgb.shape[:2]
        u, vv = xy.T
        facing = ((eye - centers) * mesh.face_normals).sum(1) / np.maximum(
            0.001, np.linalg.norm(eye - centers, axis=1)
        )
        inside = (depth > 0.1) & (u > 4) & (vv > 4) & (u < w - 4) & (vv < h - 4)
        x = np.clip(u.astype(int), 0, w - 1)
        y = np.clip(vv.astype(int), 0, h - 1)
        nearest = np.full(((h + 3) // 4, (w + 3) // 4), np.inf)
        np.minimum.at(nearest, (y[inside] // 4, x[inside] // 4), depth[inside])
        near = minimum_filter(nearest, size=3)[y // 4, x // 4]
        visible = inside & (facing > 0.14)
        score = np.where(
            visible, facing - 0.025 * np.linalg.norm(eye - centers, axis=1), -np.inf
        )
        # A triangle farther than two TSDF voxels behind a supported foreground sample is occluded.
        filtered = np.where(depth - near <= 0.046, score, -np.inf)
        items.append((p, score, filtered, rgb[y, x], intr, rot, eye))
    hold = next(i for i in items if i[0].name == validation)
    train = [i for i in items if i is not hold]
    old, new = [np.stack([i[k] for i in train]) for k in (1, 2)]
    idx = np.arange(len(centers))
    observed = np.isfinite(hold[2])
    common = observed & np.isfinite(old.max(0)) & np.isfinite(new.max(0))
    colors = np.stack([i[3] for i in train]).astype(float)
    results = {
        "validation": validation,
        "common_visible_faces": int(common.sum()),
        "geometry": hashlib.sha256(cached.read_bytes()).hexdigest(),
    }
    if common.sum() < 100:
        raise ValueError("Insufficient common support")
    for label, scores in (("baseline", old), ("visibility", new)):
        sample = colors[scores.argmax(0), idx] - hold[3]
        results[label] = {
            "face_center_psnr_db": float(
                -10 * np.log10(np.mean(sample[common] ** 2) / 255**2)
            ),
            "visible_faces": int((observed & np.isfinite(scores.max(0))).sum()),
        }
    output.mkdir(exist_ok=True, parents=True)
    (output / "comparison.json").write_text(json.dumps(results, indent=2))
    print(results, flush=True)
    owners = new.argmax(0)
    supported = np.isfinite(new.max(0))
    scene = trimesh.Scene()
    for i, (path, _, _, _, intr, rot, eye) in enumerate(train):
        faces = mesh.faces[(owners == i) & supported]
        if not len(faces):
            continue
        ids, remap = np.unique(faces, return_inverse=True)
        v = mesh.vertices[ids]
        q = (v - eye) @ rot @ intr.T
        with Image.open(path) as im:
            uv = q[:, :2] / q[:, 2:] / im.size
            uv[:, 1] = 1 - uv[:, 1]
            im.load()
            mat = trimesh.visual.material.PBRMaterial(
                baseColorTexture=im.copy(),
                metallicFactor=0,
                roughnessFactor=1,
                doubleSided=True,
            )
        scene.add_geometry(
            trimesh.Trimesh(
                v,
                remap.reshape(-1, 3),
                visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
                process=False,
            ),
            node_name=path.stem,
        )
    scene.export(output / "visibility.glb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("raw", "cached", "output"):
        parser.add_argument(n, type=Path)
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    evaluate(args.raw, args.cached, args.output, args.validation)
