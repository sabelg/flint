"""Bake static KHR_texture_transform mappings into the two UV streams of each native primitive."""
from std.math import cos, isfinite, sin
from flint.assets.json import JsonDocument
from flint.assets.model import NativeMesh


@fieldwise_init
struct _Mapping(Copyable, Movable):
    var coordinate: Int
    var x: Float32
    var y: Float32
    var rotation: Float32
    var sx: Float32
    var sy: Float32

    def matches(self, other: Self) -> Bool:
        return (
            self.coordinate == other.coordinate
            and self.x == other.x
            and self.y == other.y
            and self.rotation == other.rotation
            and self.sx == other.sx
            and self.sy == other.sy
        )

    def bake(self, values: List[Float32]) -> List[Float32]:
        var result = List[Float32](capacity=len(values))
        var c = cos(self.rotation)
        var s = sin(self.rotation)
        for i in range(0, len(values), 2):
            var x = values[i] * self.sx
            var y = values[i + 1] * self.sy
            result.append(self.x + c * x - s * y)
            result.append(self.y + s * x + c * y)
        return result^


def _transform(doc: JsonDocument, info: Int) -> Int:
    return doc.object_get(doc.object_get(info, "extensions"), "KHR_texture_transform")


def bake_texture_transforms(
    doc: JsonDocument,
    infos: Array[Int, 5],
    mut mesh: NativeMesh,
    has_uv0: Bool,
    has_uv1: Bool,
) raises:
    var needed = False
    for info in infos:
        if _transform(doc, info) >= 0:
            needed = True
            break
    if not needed:
        return
    # Plan before changing the mesh: an optional extension can use its original fallback UVs.
    var unique = List[_Mapping]()
    var targets = List[Int]()
    var selected = Array[Int, 5](fill=0)
    for i in range(5):
        var info = infos[i]
        if info < 0:
            continue
        var ext = _transform(doc, info)
        var source = doc.integer(
            doc.object_get(ext, "texCoord"), doc.integer(doc.object_get(info, "texCoord"), 0)
        )
        if not ((source == 0 and has_uv0) or (source == 1 and has_uv1)):
            raise Error("missing or unsupported TEXCOORD_" + String(source))
        var off = doc.object_get(ext, "offset")
        var scale = doc.object_get(ext, "scale")
        if (off >= 0 and doc.array_size(off) != 2) or (scale >= 0 and doc.array_size(scale) != 2):
            raise Error("expected two values for texture offset and scale")
        var mapping = _Mapping(
            source,
            Float32(doc.number(doc.at(off, 0), 0)),
            Float32(doc.number(doc.at(off, 1), 0)),
            Float32(doc.number(doc.object_get(ext, "rotation"), 0)),
            Float32(doc.number(doc.at(scale, 0), 1)),
            Float32(doc.number(doc.at(scale, 1), 1)),
        )
        if not (
            isfinite(mapping.x)
            and isfinite(mapping.y)
            and isfinite(mapping.rotation)
            and isfinite(mapping.sx)
            and isfinite(mapping.sy)
        ):
            raise Error("non-finite texture transform")
        var group = -1
        for j in range(len(unique)):
            if unique[j].matches(mapping):
                group = j
                break
        if group < 0:
            if len(unique) == 2:
                raise Error("primitive needs more than two distinct texture mappings")
            group = len(unique)
            unique.append(mapping^)
            targets.append(1 - source if group == 1 and targets[0] == source else source)
        selected[i] = targets[group]
    # Read both original streams before replacing either; two mappings may use one source.
    var results = List[List[Float32]](capacity=len(unique))
    for mapping in unique:
        if mapping.coordinate == 0:
            results.append(mapping.bake(mesh.texcoords))
        else:
            results.append(mapping.bake(mesh.texcoords1))
    for i in range(len(unique)):
        if targets[i] == 0:
            swap(mesh.texcoords, results[i])
        else:
            swap(mesh.texcoords1, results[i])
    mesh.base_texcoord = selected[0]
    mesh.normal_texcoord = selected[1]
    mesh.metal_rough_texcoord = selected[2]
    mesh.emissive_texcoord = selected[3]
    mesh.occlusion_texcoord = selected[4]
