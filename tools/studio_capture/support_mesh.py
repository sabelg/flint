"""Constrain ODX's unindexed textured triangles to nearby matched observations."""

import copy
import io
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def constrain(source, cloud, destination, tolerance):
    raw = source.read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<4sIII4s", raw)
    if magic != b"glTF" or version != 2 or size != len(raw) or kind != b"JSON":
        raise ValueError("Expected GLB 2")
    doc = json.loads(raw[20 : 20 + n])
    data = memoryview(raw)[28 + n :]
    views = doc["bufferViews"]
    if destination.exists():
        raise FileExistsError(destination)
    if len(doc["meshes"]) != 1 or len(doc["buffers"]) != 1:
        raise ValueError("Expected one ODX surface")

    def read(index):
        v = views[index]
        if "byteStride" in v or v.get("buffer", 0) != 0:
            raise ValueError("Expected tightly packed texture or attribute")
        a = v.get("byteOffset", 0)
        return data[a : a + v["byteLength"]]

    points = np.memmap(cloud, mode="r", dtype="3f,4u1")["f0"]
    tree = cKDTree(points)
    blob = bytearray()
    out = copy.deepcopy(doc)
    out["bufferViews"] = []
    out["accessors"] = []

    def add(b):
        blob.extend(bytes(-len(blob) % 4))
        out["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(blob), "byteLength": len(b)}
        )
        blob.extend(b)
        return len(out["bufferViews"]) - 1

    def attribute(a, label):
        row = {
            "bufferView": add(a.tobytes()),
            "count": len(a),
            "type": label,
            "componentType": 5125 if label == "SCALAR" else 5126,
        }
        if label == "VEC3":
            row.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        out["accessors"].append(row)
        return len(out["accessors"]) - 1

    keep = []
    total = valid = vertices = 0
    for prim in out["meshes"][0]["primitives"]:
        if "indices" in prim or prim.get("mode", 4) != 4:
            raise ValueError("Expected unindexed triangles")

        def values(key, width, prim=prim):
            a = doc["accessors"][prim["attributes"][key]]
            if a.get("byteOffset", 0) or a["componentType"] != 5126:
                raise ValueError("Expected float attribute")
            return np.frombuffer(read(a["bufferView"]), "<f4").reshape(
                a["count"], width
            )

        xyz = values("POSITION", 3)
        uv = values("TEXCOORD_0", 2)
        tri = xyz.reshape(-1, 3, 3)
        matched = (
            tree.query(tri.mean(axis=1), distance_upper_bound=tolerance, workers=3)[0]
            < tolerance
        )
        combined = np.column_stack((xyz, uv))
        unique, idx = np.unique(combined, axis=0, return_inverse=True)
        idx = idx.reshape(-1, 3)
        support = (
            tree.query(unique[:, :3], distance_upper_bound=tolerance, workers=3)[0]
            < tolerance
        )
        mask = matched & support[idx].all(axis=1)
        total += len(mask)
        if not mask.any():
            continue
        used, inverse = np.unique(idx[mask], return_inverse=True)
        vertices += len(used)
        valid += int(mask.sum())
        prim["attributes"] = {
            "POSITION": attribute(unique[used, :3], "VEC3"),
            "TEXCOORD_0": attribute(unique[used, 3:], "VEC2"),
        }
        prim["indices"] = attribute(inverse.astype("<u4").ravel(), "SCALAR")
        keep.append(prim)
    if valid < 1:
        raise ValueError("No supported triangles")
    out["meshes"][0]["primitives"] = keep
    # Keep all original atlases outside the browser derivative. Allocate a
    # shared texture budget across materials before the GPU generates mipmaps.
    sizes = [Image.open(io.BytesIO(read(i["bufferView"]))).size for i in out["images"]]
    scale = min(
        1.0,
        8192 / max(max(size) for size in sizes),
        (96000000 / sum(w * h for w, h in sizes)) ** 0.5,
    )
    for img in out["images"]:
        jpg = read(img["bufferView"])
        if scale < 1:
            with Image.open(io.BytesIO(jpg)) as tex:
                tex.thumbnail(
                    tuple(max(1, round(n * scale)) for n in tex.size),
                    Image.Resampling.LANCZOS,
                )
                compressed = io.BytesIO()
                tex.save(compressed, "JPEG", quality=94, subsampling=0)
                jpg = compressed.getvalue()
        img["bufferView"] = add(jpg)
    blob.extend(bytes(-len(blob) % 4))
    out["buffers"][0]["byteLength"] = len(blob)
    stats = {
        "sourceAtlasPixels": sum(w * h for w, h in sizes),
        "browserTextureScale": scale,
        "sourceTriangles": total,
        "keptTriangles": valid,
        "vertices": vertices,
        "supportRadiusMeters": tolerance,
    }
    out["asset"]["extras"] = stats
    header = json.dumps(out, allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as f:
        f.write(
            struct.pack(
                "<4sIII4s",
                b"glTF",
                2,
                len(blob) + len(header) + 28,
                len(header),
                b"JSON",
            )
        )
        f.write(header)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        f.write(blob)
        f.flush()
        os.link(f.name, destination)
    print(stats)


if __name__ == "__main__":
    constrain(*map(Path, sys.argv[1:4]), float(sys.argv[4]))
