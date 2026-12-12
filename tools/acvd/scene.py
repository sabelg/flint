"""Read triangle assets and replace one GLB primitive while retaining the surrounding scene."""
import json
import math
import struct

FORMATS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


class Scene:
    def __init__(self, doc, binary):
        self.doc = doc
        self.binary = bytearray(binary)

    @classmethod
    def read(cls, path):
        data = path.read_bytes()
        if len(data) < 28 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
            raise ValueError("expected a complete glTF 2 binary scene")
        parts = {}
        offset = 12
        while offset < len(data):
            if len(data) - offset < 8:
                raise ValueError("incomplete GLB chunk header")
            size, kind = struct.unpack_from("<II", data, offset)
            offset += 8
            if size % 4 or size > len(data) - offset or kind in parts:
                raise ValueError("invalid GLB chunk")
            parts[kind] = data[offset : offset + size]
            offset += size
        if set(parts) != {JSON_CHUNK, BIN_CHUNK}:
            raise ValueError("expected a GLB with JSON and one embedded binary chunk")
        doc = json.loads(parts[JSON_CHUNK])
        buffers = doc["buffers"]
        if (
            len(buffers) != 1
            or "uri" in buffers[0]
            or not 0 <= buffers[0]["byteLength"] <= len(parts[BIN_CHUNK])
        ):
            raise ValueError("expected one embedded buffer")
        return cls(doc, parts[BIN_CHUNK][: buffers[0]["byteLength"]])

    @classmethod
    def empty(cls):
        return cls(
            dict(
                asset=dict(version="2.0", generator="Flint"),
                buffers=[dict(byteLength=0)],
                bufferViews=[],
                accessors=[],
                meshes=[],
                nodes=[],
                scenes=[dict(nodes=[])],
                scene=0,
            ),
            b"",
        )

    def select(self, mesh, primitive):
        meshes = self.doc["meshes"]
        if mesh is None:
            if len(meshes) != 1:
                raise ValueError("choose --mesh by index or unique name for a multi-mesh scene")
            mesh = "0"
        matches = [i for i, m in enumerate(meshes) if m.get("name") == mesh]
        index = int(mesh) if mesh.isdecimal() else matches[0] if len(matches) == 1 else -1
        if not 0 <= index < len(meshes) or not 0 <= primitive < len(meshes[index]["primitives"]):
            raise ValueError(f"unknown mesh or primitive: {mesh}/{primitive}")
        item = meshes[index]["primitives"][primitive]
        if item.get("mode", 4) != 4 or item.get("extensions"):
            raise ValueError("the selected primitive must contain uncompressed triangles")
        return item

    def triangles(self, item):
        pi = item["attributes"]["POSITION"]
        position = self.entry("accessors", pi)
        if position["componentType"] != 5126 or position["type"] != "VEC3":
            raise ValueError("expected float32 vertex positions")
        points = self.rows(pi)
        if "indices" in item:
            spec = self.entry("accessors", item["indices"])
            if spec["type"] != "SCALAR" or spec["componentType"] not in (5121, 5123, 5125):
                raise ValueError("expected unsigned scalar triangle indices")
            indices = [r[0] for r in self.rows(item["indices"])]
        else:
            indices = list(range(len(points)))
        return points, indices

    def entry(self, collection, index):
        if type(index) is not int or not 0 <= index < len(self.doc[collection]):
            raise ValueError(f"invalid {collection} index: {index}")
        return self.doc[collection][index]

    def rows(self, index):
        spec = self.entry("accessors", index)
        if "sparse" in spec or "bufferView" not in spec:
            raise ValueError("expand sparse accessors on the selected primitive first")
        view = self.entry("bufferViews", spec["bufferView"])
        if view.get("extensions") or view["buffer"] != 0:
            raise ValueError("the selected accessor must be in the embedded, uncompressed buffer")
        fmt = struct.Struct("<" + FORMATS[spec["componentType"]] * WIDTH[spec["type"]])
        start = view.get("byteOffset", 0)
        offset = spec.get("byteOffset", 0)
        stride = view.get("byteStride", fmt.size)
        count = spec["count"]
        if (
            start < 0
            or offset < 0
            or count <= 0
            or stride < fmt.size
            or offset + (count - 1) * stride + fmt.size > view["byteLength"]
            or start + view["byteLength"] > len(self.binary)
        ):
            raise ValueError("invalid accessor bounds")
        return [fmt.unpack_from(self.binary, start + offset + i * stride) for i in range(count)]

    def append(self, rows, component, kind, template=None, *, vertex=False):
        fmt = struct.Struct("<" + FORMATS[component] * WIDTH[kind])
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        offset = len(self.binary)
        padding = b"\0" * (-fmt.size % 4) if vertex else b""
        self.binary.extend(b"".join(fmt.pack(*r) + padding for r in rows))
        spec = dict(template or {})
        spec.update(
            bufferView=len(self.doc["bufferViews"]),
            byteOffset=0,
            count=len(rows),
            componentType=component,
            type=kind,
        )
        for key, fn in (("min", min), ("max", max)):
            if key in spec or kind == "VEC3" and component == 5126:
                spec[key] = [fn(c) for c in zip(*rows)]
        self.doc["bufferViews"].append(
            dict(buffer=0, byteOffset=offset, byteLength=len(self.binary) - offset)
        )
        if padding:
            self.doc["bufferViews"][-1]["byteStride"] = fmt.size + len(padding)
        self.doc["accessors"].append(spec)
        return len(self.doc["accessors"]) - 1

    def replace(self, primitive, selected, indices):
        for attributes in [primitive["attributes"], *primitive.get("targets", [])]:
            for name, old in list(attributes.items()):
                rows = self.rows(old)
                spec = self.doc["accessors"][old]
                attributes[name] = self.append(
                    [rows[v] for v in selected], spec["componentType"], spec["type"], spec, vertex=True
                )
        primitive["indices"] = self.append(
            [(i,) for i in indices], 5123 if max(indices) <= 65535 else 5125, "SCALAR"
        )
        # Extensions can refer directly to offsets or accessor IDs. Preserve their layout.
        if not self.doc.get("extensionsUsed"):
            self.compact()

    def compact(self):
        doc = self.doc
        refs = []
        for mesh in doc["meshes"]:
            for p in mesh["primitives"]:
                if "indices" in p:
                    refs.append((p, "indices"))
                for attrs in [p["attributes"], *p.get("targets", [])]:
                    refs.extend((attrs, k) for k in attrs)
        for animation in doc.get("animations", []):
            for s in animation["samplers"]:
                refs.extend([(s, "input"), (s, "output")])
        refs.extend(
            (s, "inverseBindMatrices") for s in doc.get("skins", []) if "inverseBindMatrices" in s
        )

        def prune(collection, references):
            ids = sorted({obj[key] for obj, key in references})
            mapping = {old: new for new, old in enumerate(ids)}
            doc[collection] = [self.entry(collection, i) for i in ids]
            for obj, key in references:
                obj[key] = mapping[obj[key]]

        prune("accessors", refs)
        views = [
            (a, "bufferView") for a in [*doc["accessors"], *doc.get("images", [])] if "bufferView" in a
        ]
        for a in doc["accessors"]:
            if "sparse" in a:
                views.extend((a["sparse"][name], "bufferView") for name in ("indices", "values"))
        prune("bufferViews", views)
        binary = bytearray()
        for view in doc["bufferViews"]:
            start = view.get("byteOffset", 0)
            if (
                view["buffer"] != 0
                or start < 0
                or not 0 <= view["byteLength"] <= len(self.binary) - start
            ):
                raise ValueError("invalid embedded buffer view bounds")
            binary.extend(b"\0" * (-len(binary) % 4))
            view["byteOffset"] = len(binary)
            binary.extend(self.binary[start : start + view["byteLength"]])
        self.binary = binary

    def add_mesh(self, name, points, indices, colors=None):
        pos = self.append(points, 5126, "VEC3")
        tri = self.append([(v,) for v in indices], 5123 if max(indices) <= 65535 else 5125, "SCALAR")
        attrs = {"POSITION": pos}
        if colors is not None:
            attrs["COLOR_0"] = self.append(colors, 5121, "VEC4", dict(normalized=True))
        self.doc["scenes"][0]["nodes"].append(len(self.doc["nodes"]))
        self.doc["nodes"].append(dict(mesh=len(self.doc["meshes"]), name=name))
        self.doc["meshes"].append(dict(name=name, primitives=[dict(attributes=attrs, indices=tri)]))

    def encode(self):
        self.doc["buffers"][0]["byteLength"] = len(self.binary)
        doc = json.dumps(self.doc, allow_nan=False, separators=(",", ":")).encode()
        doc += b" " * (-len(doc) % 4)
        binary = self.binary + b"\0" * (-len(self.binary) % 4)
        return (
            struct.pack("<4sIIII", b"glTF", 2, 28 + len(doc) + len(binary), len(doc), JSON_CHUNK)
            + doc
            + struct.pack("<II", len(binary), BIN_CHUNK)
            + binary
        )


def surface(path, mesh, primitive):
    scene = None
    item = None
    if path.suffix.lower() == ".glb":
        scene = Scene.read(path)
        item = scene.select(mesh, primitive)
        points, indices = scene.triangles(item)
    elif path.suffix.lower() in (".obj", ".off"):
        if mesh is not None or primitive:
            raise ValueError("mesh and primitive selectors apply to GLB scenes")
        with path.open() as f:
            lines = (s for line in f if (s := line.partition("#")[0].strip()))
            if path.suffix.lower() == ".off":
                if next(lines, None) != "OFF":
                    raise ValueError("expected ASCII OFF")
                nv, nf, _ = map(int, next(lines).split())
                points = [tuple(map(float, next(lines).split()[:3])) for _ in range(nv)]
                indices = []
                for _ in range(nf):
                    count, *face = map(int, next(lines).split())
                    if count != 3 or len(face) != 3:
                        raise ValueError("triangulate OFF polygons first")
                    indices.extend(face)
            else:
                points, indices = [], []
                for line in lines:
                    fields = line.split()
                    if fields[0] == "v":
                        points.append(tuple(map(float, fields[1:4])))
                    elif fields[0] == "f":
                        if len(fields) != 4:
                            raise ValueError("triangulate OBJ faces first")
                        for field in fields[1:]:
                            i = int(field.partition("/")[0])
                            indices.append(i - 1 if i >= 0 else len(points) + i)
    else:
        raise ValueError("choose a GLB, triangular OBJ, or ASCII OFF mesh")
    if (
        not points
        or not indices
        or len(indices) % 3
        or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in points)
        or any(type(i) is not int or i < 0 or i >= len(points) for i in indices)
    ):
        raise ValueError("invalid triangle data")
    return scene, item, points, indices


def write_off(path, points, indices):
    with path.open("w") as f:
        f.write(f"OFF\n{len(points)} {len(indices)//3} 0\n")
        f.writelines(f"{x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in points)
        f.writelines(f"3 {a} {b} {c}\n" for a, b, c in zip(indices[::3], indices[1::3], indices[2::3]))
