"""Interchange checks and a reproducible, synthetic two-part Gaussian hinge."""

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh

OUT = Path("output")


def imported(spec, inputs):
    if len(inputs) != 1:
        raise ValueError("Choose one self-contained model")
    source = Path(inputs[0]["path"])
    ext = Path(inputs[0]["name"]).suffix.lower()
    if ext == ".ply":
        model = trimesh.load(source, file_type="ply", process=False)
        if not len(model.vertices) or not np.isfinite(model.vertices).all():
            raise ValueError("Invalid PLY vertices")
        model.export(OUT / "model.glb")
        return {"representation": "imported PLY", "vertices": len(model.vertices)}
    if ext == ".splat":
        data = np.fromfile(source, dtype="u1")
        if not len(data) or len(data) % 32 or len(data) > 32 * 1_000_000:
            raise ValueError("Invalid compact splat length")
        rows = data.reshape(-1, 32)
        floats = rows[:, :24].copy().view("<f4").reshape(-1, 6)
        if (
            not np.isfinite(floats).all()
            or np.any(floats[:, 3:] <= 0)
            or np.any((rows[:, 28:] == 128).all(axis=1))
        ):
            raise ValueError("Invalid splat record")
        shutil.copyfile(source, OUT / "model.splat")
        return {
            "representation": "imported degree-zero gaussian",
            "count": len(rows),
            "bounds": [
                floats[:, :3].min(axis=0).tolist(),
                floats[:, :3].max(axis=0).tolist(),
            ],
        }
    if ext != ".glb":
        raise ValueError("Choose GLB, PLY or compact splats")
    with source.open("rb") as stream:
        magic, version, length, size, chunk = struct.unpack("<4sIIII", stream.read(20))
        if (
            (magic, version, chunk) != (b"glTF", 2, 0x4E4F534A)
            or length != source.stat().st_size
            or size > 4 << 20
        ):
            raise ValueError("Invalid GLB header")
        doc = json.loads(stream.read(size))

    def bounded(obj):
        if isinstance(obj, dict):
            if "uri" in obj:
                raise ValueError("Only self-contained GLB supported")
            for v in obj.values():
                bounded(v)
        elif isinstance(obj, list):
            for v in obj:
                bounded(v)

    bounded(doc)
    if (
        not doc.get("meshes")
        or sum(a["count"] for a in doc.get("accessors", [])) > 12_000_000
    ):
        raise ValueError("Invalid or excessive GLB geometry")
    # Verify the binary layout and positions with a parser inside the isolated job.
    scene = trimesh.load_scene(source, file_type="glb", process=False)
    if not len(scene.geometry) or not np.isfinite(scene.bounds).all():
        raise ValueError("Invalid GLB geometry")
    if any(
        i.get("mimeType") not in ("image/jpeg", "image/png", "image/webp")
        for i in doc.get("images", [])
    ):
        raise ValueError("Unsupported embedded texture")
    shutil.copyfile(source, OUT / "model.glb")
    return {
        "representation": "imported GLB",
        "nodes": len(doc.get("nodes", [])),
        "clips": len(doc.get("animations", [])),
    }


def hinge(spec, inputs):
    scene = trimesh.Scene()
    blocks = [
        ("Frame", [-0.53, 0.50, 0], [0.13, 1.1, 0.13], [61, 91, 84]),
        ("Panel", [0, 0.5, 0], [0.9, 0.96, 0.06], [191, 127, 59]),
    ]
    rows = []
    first = 0
    for name, center, size, color in blocks:
        mesh = trimesh.creation.box(extents=size)
        mesh.apply_translation(center)
        mesh.visual.face_colors = color + [255]
        scene.add_geometry(mesh, node_name=name)
        for x in np.linspace(-size[0] / 2, size[0] / 2, max(3, round(size[0] / 0.035))):
            for y in np.linspace(
                -size[1] / 2, size[1] / 2, max(3, round(size[1] / 0.035))
            ):
                for z in [-size[2] / 2, size[2] / 2]:
                    pos = np.array(center) + [x, y, z]
                    rows.append(
                        struct.pack(
                            "<6f8B",
                            *pos,
                            0.028,
                            0.025,
                            0.009,
                            *color,
                            240,
                            255,
                            128,
                            128,
                            128,
                        )
                    )
        if name == "Frame":
            first = len(rows)
    (OUT / "control.splat").write_bytes(b"".join(rows))
    scene.export(OUT / "proxy.glb")
    return {
        "representation": "synthetic articulated control",
        "pivot": [-0.45, 0.5, 0],
        "axis": [0, 1, 0],
        "node": "Panel",
        "first": first,
        "count": len(rows) - first,
        "bounds": [[-0.595, -0.05, -0.07], [0.45, 1.05, 0.07]],
    }
