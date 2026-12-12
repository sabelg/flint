"""Prepare MeshAnything's 8192 oriented samples and record their exact input frame."""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh


def main():
    source, samples, frame = map(Path, sys.argv[1:])
    mesh = trimesh.load(source, force="mesh", process=False)
    points, faces = trimesh.sample.sample_surface(mesh, 8192, seed=0)
    cloud = np.column_stack((points, mesh.face_normals[faces])).astype(np.float32)
    lo, hi = cloud[:, :3].min(axis=0), cloud[:, :3].max(axis=0)
    center = (lo + hi) / 2
    radius = np.abs(cloud[:, :3] - center).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("degenerate surface sample")
    np.save(samples, cloud)
    frame.write_text(
        json.dumps({"center": center.tolist(), "scale": float(radius) / 0.9995})
    )


if __name__ == "__main__":
    main()
