"""Adapt the snapshot workbench GLB's quantized positions and missing normals for Flint."""
import hashlib
import json
import math
import struct
import tarfile

ASSET = "buckets/biomes-bikkie/assets/43/434d37a2421c5db28336ec91fb7d4bf4ae7a7831"
DIGEST = "89eec246ae25cd9e5365c09af386b4ee1257adcf85a935175b49f9c303421a0f"


def read_workbench(archive):
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if member.name.removeprefix("./") == ASSET:
                data = source.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != DIGEST:
                    raise ValueError("Unexpected workbench asset digest")
                return data
    raise ValueError(f"Missing {ASSET} in {archive}")


def convert_workbench(data, destination):
    length = struct.unpack_from("<I", data, 12)[0]
    model = json.loads(data[20:20+length])
    buffers = bytearray(data[28+length:])
    primitive = model["meshes"][0]["primitives"][0]
    def attribute(index, fmt):
        accessor = model["accessors"][index]
        view = model["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stride = view.get("byteStride", struct.calcsize(fmt))
        return [struct.unpack_from(fmt, buffers, start+i*stride) for i in range(accessor["count"])]
    positions = attribute(primitive["attributes"]["POSITION"], "<3B")
    triangles = attribute(primitive["indices"], "<H")
    normals = [(0., 0., 0.)] * len(positions)
    for (a,), (b,), (c,) in zip(triangles[0::3], triangles[1::3], triangles[2::3]):
        ux, uy, uz = (positions[b][k]-positions[a][k] for k in range(3))
        vx, vy, vz = (positions[c][k]-positions[a][k] for k in range(3))
        normal = (uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx)
        unit = tuple(x / math.hypot(*normal) for x in normal)
        for i in (a,b,c):
            if normals[i] not in ((0.,0.,0.), unit):
                raise ValueError("Expected separate vertices on each voxel face")
            normals[i] = unit
    # Keep the source's vertex colors, pose and triangle indices byte-for-byte.
    for name, values in (("POSITION",positions), ("NORMAL",normals)):
        raw = b"".join(struct.pack("<3f", *v) for v in values)
        accessor = {"type":"VEC3", "componentType":5126, "count":len(values), "bufferView":len(model["bufferViews"])}
        if name == "POSITION":
            accessor.update(min=list(map(min, zip(*values))), max=list(map(max, zip(*values))))
        primitive["attributes"][name] = len(model["accessors"])
        model["accessors"].append(accessor)
        model["bufferViews"].append({"buffer":0, "target":34962, "byteOffset":len(buffers), "byteLength":len(raw)})
        buffers.extend(raw)
    model["buffers"][0]["byteLength"] = len(buffers)
    model["asset"]["copyright"] = "Copyright (c) 2023 Global Illumination, Inc. (MIT)"
    header = json.dumps(model, separators=(",", ":")).encode()
    header += b" " * (-len(header)%4)
    destination.write_bytes(struct.pack("<4sII", b"glTF", 2, 28+len(header)+len(buffers))
                            + struct.pack("<I4s", len(header), b"JSON") + header
                            + struct.pack("<I4s", len(buffers), b"BIN\0") + buffers)
