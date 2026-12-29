"""Interchange checks and a reproducible, synthetic two-part Gaussian hinge."""

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

OUT = Path("output")


def depth_cloud(spec, inputs):
    paths = {item["id"]: item["path"] for item in inputs}
    xyz, colors, valid_counts = [], [], []
    stride = spec["pixel_stride"]
    for frame in spec["frames"]:
        if frame["color"] not in paths or frame["depth"] not in paths:
            raise ValueError("RGB and depth must belong to the selected capture")
        pose = np.array(frame["camera_to_world"], dtype=float)
        rotation = pose[:3, :3]
        if (
            not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
        ):
            raise ValueError("Expected a rigid camera-to-world transform in metres")
        with (
            Image.open(paths[frame["depth"]], formats=["PNG"]) as dep,
            Image.open(paths[frame["color"]], formats=["PNG", "JPEG"]) as rgb,
        ):
            if (
                dep.mode != "I;16"
                or rgb.size != dep.size
                or dep.width * dep.height > 32_000_000
            ):
                raise ValueError(
                    "Supply a rectified, registered RGB image and matching 16-bit depth PNG"
                )
            if ((dep.width + stride - 1) // stride) * (
                (dep.height + stride - 1) // stride
            ) + sum(valid_counts) > 1_000_000:
                raise ValueError(
                    "Increase pixel_stride to stay within the point budget"
                )
            depth = np.asarray(dep)[::stride, ::stride]
            rows, cols = np.nonzero(depth)
            z = depth[rows, cols].astype(float) * spec["metres_per_unit"]
            u, v = cols * stride, rows * stride
            local = np.column_stack(
                (
                    (u - frame["cx"]) * z / frame["fx"],
                    (v - frame["cy"]) * z / frame["fy"],
                    z,
                )
            )
            xyz.append(local @ rotation.T + pose[:3, 3])
            colors.append(np.asarray(rgb.convert("RGB"))[v, u])
            valid_counts.append(len(rows))
    if not sum(valid_counts):
        raise ValueError("No valid depth samples")
    vertices = np.concatenate(xyz)
    cloud = trimesh.points.PointCloud(vertices, colors=np.concatenate(colors))
    cloud.export(OUT / "depth.ply")
    cloud.export(OUT / "depth.glb")
    return {
        "representation": "measured axial depth samples",
        "coordinate_system": spec["coordinate_system"],
        "units": "m",
        "points": len(vertices),
        "frame_counts": valid_counts,
        "bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
        "pixel_stride": stride,
        "scale_source": "supplied depth units and calibrated poses",
    }


def opening_view(frame, positions):
    """Frame a photographic splat from a rectified training camera, in model space."""
    pose = np.asarray(frame["transform_matrix"], float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1)
    ):
        raise ValueError("Invalid opening camera basis")
    eye, up, forward = pose[:3, 3], pose[:3, 1], -pose[:3, 2]
    heights = float(frame["h"])
    focal = float(frame["fl_y"])
    if not (0 < heights <= 65536 and 0 < focal <= 1e6):
        raise ValueError("Invalid opening camera intrinsics")
    distances = (positions - eye) @ forward
    front = distances[distances > 0]
    if not len(front):
        raise ValueError("Opening camera faces away from the splat")
    return {
        "eye": eye.tolist(),
        "up": up.tolist(),
        "target": (eye + forward * np.median(front)).tolist(),
        "vertical_fov_deg": float(np.rad2deg(2 * np.arctan(heights / (2 * focal)))),
    }


def imported(spec, inputs):
    if (
        len(inputs) == 2
        and spec["capture_manifest"].get("metadata", {}).get("alignment")
        == "shared-coordinate-frame"
    ):
        parts = {Path(i["name"]).suffix.lower(): i for i in inputs}
        if set(parts) != {".glb", ".splat"}:
            raise ValueError("Hybrid import needs one GLB and one compact splat")
        mesh = imported(spec, [parts[".glb"]])
        splat = imported(spec, [parts[".splat"]])
        return {
            **mesh,
            **splat,
            "representation": "aligned mesh and photographic splats",
            "alignment": "supplied shared coordinate frame",
        }
    if len(inputs) != 1:
        raise ValueError(
            "Choose one self-contained model or an explicitly aligned mesh and splat"
        )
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
        camera = spec["capture_manifest"].get("metadata", {}).get("opening_camera")
        view = {"opening_view": opening_view(camera, floats[:, :3])} if camera else {}
        shutil.copyfile(source, OUT / "model.splat")
        return {
            **view,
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


def scale_model(spec, inputs):
    imported({"capture_manifest": {}}, inputs)
    p = OUT / "model.glb"
    with p.open("rb") as f:
        _, _, _, length, _ = struct.unpack("<4sIIII", f.read(20))
        doc = json.loads(f.read(length))
        binary = f.read()
    a, b = np.asarray(spec["point_a"]), np.asarray(spec["point_b"])
    distance = np.linalg.norm(a - b)
    if distance < 1e-9:
        raise ValueError("Reference points coincide")
    scale = float(spec["distance_mm"] * 0.001 / distance)
    if not 1e-9 < scale < 1e9:
        raise ValueError("Invalid reference scale")
    for scene in doc["scenes"]:
        root = len(doc["nodes"])
        doc["nodes"].append(
            {
                "name": "Reference scale",
                "scale": [scale] * 3,
                "children": scene.get("nodes", []),
            }
        )
        scene["nodes"] = [root]
    packed = json.dumps(doc, separators=(",", ":")).encode()
    packed += b" " * ((-len(packed)) % 4)
    with p.open("wb") as f:
        f.write(
            struct.pack(
                "<4sIIII",
                b"glTF",
                2,
                20 + len(packed) + len(binary),
                len(packed),
                0x4E4F534A,
            )
        )
        f.write(packed)
        f.write(binary)
    return {
        "representation": "model scaled to a supplied reference",
        "mesh_units": "m",
        "metres_per_source_unit": scale,
        "reference": spec["reference"],
        "reference_mm": spec["distance_mm"],
        "independent_dimension_validation": False,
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
