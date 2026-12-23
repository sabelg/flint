"""Resolve a static calibrated RGB-D capture into a metric surface and a masked photo set."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

cv2.setNumThreads(1)


def calibration(base, row):
    data = json.loads((base / row["pose"]["path"]).read_text())
    camera = np.array(data["cameraPoseARFrame"], np.float32).reshape(4, 4) @ np.diag(
        np.float32([1, -1, -1, 1])
    )
    k = np.array(data["intrinsics"], np.float32).reshape(3, 3)
    depth = cv2.imread(str(base / row["depth"]["path"]), -1).astype(np.float32) * 0.001
    conf = cv2.imread(str(base / row["confidence"]["path"]), -1)
    sx, sy = np.array(depth.shape[::-1]) / row["size"]
    kd = np.diag(np.float32([sx, sy, 1])) @ k
    kd[:2, 2] += [(sx - 1) / 2, (sy - 1) / 2]
    return camera, k, depth, conf, kd


def foreground(xyz, selection):
    if not selection:
        return np.ones(xyz.shape[:-1], dtype=bool)
    x, y, z = np.moveaxis(xyz, -1, 0)
    angle = selection["yaw"]
    u = np.cos(angle) * x - np.sin(angle) * z + selection["offset"]
    v = np.cos(angle) * z + np.sin(angle) * x
    # Reviewed contact rectangles allow the tires to reach the pavement.
    # This operation can only exclude observations. It generates no surface.
    support = np.zeros_like(x, dtype=bool)
    for center, halfwidth, min_side, max_side in selection["contacts"]:
        support |= (
            (abs(v - center) < halfwidth) & (abs(u) > min_side) & (abs(u) < max_side)
        )
    return (y > selection["clearance"]) | support


def fuse(base, rows, lo, hi, step, selection):
    shape = np.ceil((hi - lo) / step).astype(int)
    coords = np.indices(shape, dtype=np.float32).reshape(3, -1).T * step + lo

    def batch(xyz):
        dist = np.zeros(len(xyz), np.float32)
        wt = dist.copy()
        hits = dist.copy()
        for proj, d, c in frames:
            x, y, z = proj[:, :3] @ xyz.T + proj[:, 3:]
            ix = (x / np.maximum(z, 0.01) + 0.5).astype(np.int32)
            iy = (y / np.maximum(z, 0.01) + 0.5).astype(np.int32)
            q = (
                (iy >= 0)
                & (ix >= 0)
                & (iy < d.shape[0])
                & (ix < d.shape[1])
                & (z > 0.1)
            )
            m = np.clip(iy, 0, d.shape[0] - 1) * d.shape[1] + np.clip(
                ix, 0, d.shape[1] - 1
            )
            val = d.ravel()[m]
            delta = val - z
            w = (
                (c.ravel()[m] * 0.46 + 0.08).astype(np.float32)
                * q
                * (delta > -0.12)
                * (val > 0.1)
            )
            w *= np.where(abs(delta) < 0.11, 1.0, 0.37)
            dist += w * np.clip(delta, -0.085, 0.085)
            wt += w
            hits += q * (abs(delta) < 0.067)
        return dist, wt, hits

    frames = []
    for row in rows:
        if row["role"] == "training":
            cam, _, d, c, k = calibration(base, row)
            frames.append((k @ np.linalg.inv(cam)[:3], d, c))
    with ThreadPoolExecutor(6) as pool:
        parts = list(
            pool.map(batch, np.array_split(coords, max(1, len(coords) // 24000)))
        )
    dist, wt, hits = [np.concatenate(a).reshape(shape) for a in zip(*parts)]
    field = gaussian_filter(dist, 1) / np.maximum(gaussian_filter(wt, 1), 1e-6)
    v, f, _n, _ = marching_cubes(
        field, 0, mask=(gaussian_filter(hits, 0.75) > 2.3), allow_degenerate=False
    )
    mesh = trimesh.Trimesh(v * step + lo, f, process=True)
    mesh.update_faces(foreground(mesh.triangles_center, selection))
    mesh.remove_unreferenced_vertices()
    groups = trimesh.graph.connected_components(mesh.edges_unique, min_len=50)
    keep = max(groups, key=len)
    mesh.update_faces(np.isin(mesh.faces, keep).all(1))
    mesh.remove_unreferenced_vertices()
    if mesh.volume < 0:
        mesh.invert()
    trimesh.smoothing.filter_taubin(mesh, iterations=4)
    return mesh


def mask(base, row, dest, lo, hi, selection):
    cam, k, d, _c, kd = calibration(base, row)
    y, x = np.indices(d.shape)
    xyz = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(kd).T * d[..., None]
    world = xyz @ cam[:3, :3].T + cam[:3, 3]
    inside = ((world > lo) & (world < hi)).all(2).astype(np.uint8)
    inside[~foreground(world, selection)] = 0
    inside = cv2.morphologyEx(inside, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, l, stats, _ = cv2.connectedComponentsWithStats(inside)
    if n == 1:
        raise ValueError(row["source"])
    fg = (l == np.argmax(stats[1:, 4]) + 1).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(fg, contours, -1, 1, -1)
    rgb = cv2.imread(str(base / row["image"]["path"]))
    rgb = cv2.resize(rgb, (960, 720), interpolation=cv2.INTER_AREA)
    s = cv2.resize(fg, (480, 360), interpolation=cv2.INTER_NEAREST)
    labels = np.where(s, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
    labels[cv2.erode(s, np.ones((13, 13), np.uint8)) > 0] = cv2.GC_FGD
    labels[cv2.dilate(s, np.ones((25, 25), np.uint8)) == 0] = cv2.GC_BGD
    cv2.grabCut(
        cv2.resize(rgb, (480, 360)), labels, None, None, None, 2, cv2.GC_INIT_WITH_MASK
    )
    m = labels % 2
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m[:] = 0
    cv2.drawContours(m, [max(contours, key=cv2.contourArea)], 0, 255, -1)
    png = row["source"].replace(".jpg", ".png")
    cv2.imwrite(str(dest / "images" / png), rgb, [16, 1])
    cv2.imwrite(str(dest / "masks" / png), cv2.resize(m, (960, 720)))
    return {
        "image": "images/" + png,
        "mask": "masks/" + png,
        "K": (np.diag([0.5, 0.5, 1]) @ k).tolist(),
        "c2w": cam.tolist(),
        "source": row["source"],
        "role": row["role"],
    }


def run(base, config):
    start = time.monotonic()
    rows = json.loads((base / "metadata/manifest-v2.json").read_text())["frames"]
    lo, hi = np.asarray(config["bounds"], np.float32)
    dst = base / "derived/frames" / config["run"]
    dst.mkdir(parents=True)
    (dst / "images").mkdir()
    (dst / "masks").mkdir()
    with ThreadPoolExecutor(6) as workers:
        pending = [
            workers.submit(mask, base, row, dst, lo, hi, config.get("selection"))
            for row in rows
        ]
        mesh = fuse(base, rows, lo, hi, config["step"], config.get("selection"))
        out = base / "derived/meshes" / config["run"]
        out.mkdir()
        mesh.export(out / "surface.ply")
        print(
            "fused", mesh.bounds, len(mesh.faces), time.monotonic() - start, flush=True
        )
        records = [f.result() for f in pending]
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "training": [r["image"] for r in records if r["role"] == "training"],
                "seconds": time.monotonic() - start,
                "triangles": len(mesh.faces),
                "config": config,
            }
        )
    )
    (dst / "cameras.json").write_text(json.dumps(records))
    print("complete", time.monotonic() - start)


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
