"""Export calibrated ODX layers without editing the solved flight."""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def dense_points(path, dest, limit=900000):
    # Support FPCFilter's explicit layout. Some builds store B before G.
    with path.open("rb") as src:
        header, sep, _ = src.read(4096).partition(b"end_header\n")
    fields = [
        s.decode().split()[1:]
        for s in header.splitlines()
        if s.startswith(b"property ")
    ]
    if (
        not sep
        or b"binary_little_endian" not in header
        or [v[1] for v in fields[:6]] != ["x", "y", "z", "nx", "ny", "nz"]
        or len(fields) != 10
        or [v[0] for v in fields] != ["float"] * 6 + ["uchar"] * 4
    ):
        raise ValueError("Unrecognized dense point layout")
    offset = len(header) + len(sep)
    dtype = np.dtype(
        [(name, "<f4" if fmt == "float" else "u1") for fmt, name in fields]
    )
    raw = np.memmap(path, mode="r", offset=offset, dtype=dtype)
    if f"element vertex {len(raw)}\n".encode() not in header:
        raise ValueError("Unexpected point count")
    rows = raw[:: max(1, int(np.ceil(len(raw) / limit)))]
    xyz = np.column_stack([rows[c] for c in ("x", "y", "z")])
    rgba = np.column_stack([rows[c] for c in ("red", "green", "blue", "views")])
    write_points(dest, xyz, rgba)
    return {
        "source": len(raw),
        "displayed": len(rows),
        "minimumViews": int(rows["views"].min()),
    }


def write_points(path, xyz, rgba):
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Empty or invalid point layer")
    packed = np.empty(len(xyz), dtype=[("position", "<f4", 3), ("rgba", "u1", 4)])
    packed["position"] = xyz
    packed["rgba"] = rgba
    packed.tofile(path)


def build(work, output):
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((work / "map.json").read_text())
    if not meta["metric"]:
        return
    origin = np.asarray(meta["origin"])
    east, north = map(
        float,
        (work / "odm_georeferencing/coords.txt").read_text().splitlines()[1].split(),
    )
    offset = np.array([east, north, 0]) - origin
    solve = json.loads((work / "opensfm/reconstruction.json").read_text())
    if len(solve) != 1:
        raise ValueError("Cannot overlay unaligned camera components")
    model = solve[0]
    frames = []
    for name, shot in sorted(model["shots"].items()):
        cam = model["cameras"][shot["camera"]]
        if cam["projection_type"] != "perspective":
            continue
        R = cv2.Rodrigues(np.asarray(shot["rotation"], float))[0].T
        center = -R @ shot["translation"]
        w, h = cam["width"], cam["height"]
        frames.append(
            {
                "name": name,
                "position": (center + offset).tolist(),
                "rotation": R.tolist(),
                "f": cam["focal"] * max(w, h),
                "w": w,
                "h": h,
            }
        )
    if not frames:
        raise ValueError("No compatible calibrated perspective views")
    pts = list(model["points"].values())
    write_points(
        output / "sparse.bin",
        [p["coordinates"] for p in pts],
        [[*p["color"], 0] for p in pts],
    )
    cloud = dense_points(
        work / "odm_filterpoints/point_cloud.ply", output / "dense.bin"
    )
    frame = {
        "offset": offset.tolist(),
        "origin": origin.tolist(),
        "crs": meta["crs"],
        "views": frames,
        "dense": cloud,
        "sparse": len(pts),
        "axes": "local east, north, elevation",
    }
    tmp = output / "frame.pending"
    tmp.write_text(json.dumps(frame, allow_nan=False))
    os.replace(tmp, output / "frame.json")
    print(len(frames), "camera views", cloud)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
