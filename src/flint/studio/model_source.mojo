"""Portable recipe source on an assembly root and stable placement keys on its children."""

from flint.assets.model import NativeModel
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.core.serial import BlobReader, BlobWriter, fnv64, fourcc
from flint.ecs.world import STORAGE_TABLE, comp_hash64
from flint.scene.transform_hierarchy import SerializableComponent


@fieldwise_init
struct StudioModelSource(SerializableComponent):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.studio.StudioModelSource")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "StudioModelSource"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("SMOD")
    comptime SCHEMA_VERSION: Int = 4

    var source: String
    var resolution: Int
    var key: String       # Empty on the owning root, otherwise the immutable placement name.
    var parent_key: String
    var authored_transform: UInt64
    var source_path: String
    var owner_editor_id: UInt64
    var authored_label: String

    def write_bin(self, mut out: BlobWriter):
        out.text(self.source)
        out.integer(self.resolution)
        out.text(self.key)
        out.text(self.parent_key)
        out.u64(self.authored_transform)
        out.text(self.source_path)
        out.u64(self.owner_editor_id)
        out.text(self.authored_label)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var source = reader.text()
        var resolution = reader.integer()
        var key = reader.text()
        var parent = reader.text()
        var transform = reader.u64()
        var path = reader.text() if version >= 2 else String("")
        var owner = reader.u64() if version >= 3 else UInt64(0)
        var label = reader.text() if version >= 4 else key.copy()
        if reader.failed or version < 1 or version > 4:
            raise Error("Invalid Studio model source")
        return Self(source^, resolution, key^, parent^, transform, path^, owner, label^)

    def write_json(self) -> String:
        return ('{"source":' + json_quote(self.source) + ',"resolution":' + String(self.resolution)
                + ',"key":' + json_quote(self.key) + ',"parent":' + json_quote(self.parent_key)
                + ',"transform":' + String(self.authored_transform) + ',"source_path":' + json_quote(self.source_path)
                + ',"owner_editor_id":' + String(self.owner_editor_id) + ',"authored_label":' + json_quote(self.authored_label) + "}")

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        return Self(
            doc.text(doc.object_get(node, "source")), doc.integer(doc.object_get(node, "resolution")),
            doc.text(doc.object_get(node, "key")), doc.text(doc.object_get(node, "parent")),
            doc.u64(doc.object_get(node, "transform")), doc.text(doc.object_get(node, "source_path")), doc.u64(doc.object_get(node, "owner_editor_id")),
            doc.text(doc.object_get(node, "authored_label"), doc.text(doc.object_get(node, "key"))),
        )

def _write_float_stream(mut w: BlobWriter, values: List[Float32]):
    w.integer(len(values))
    for value in values:
        w.f32(value)


def model_part_fingerprint(model: NativeModel, part: Int) -> UInt64:
    """Hash the vertex streams, opaque finish and image used by a generated model part."""
    ref mesh = model.meshes[part]
    var w = BlobWriter()
    _write_float_stream(w, mesh.positions)
    _write_float_stream(w, mesh.normals)
    _write_float_stream(w, mesh.tangents)
    _write_float_stream(w, mesh.texcoords)
    _write_float_stream(w, mesh.texcoords1)
    w.integer(len(mesh.indices))
    for ix in mesh.indices:
        w.integer(ix)
    w.integer(len(mesh.colors))
    for value in mesh.colors:
        w.u8(value)
    w.integer(len(mesh.ao))
    for value in mesh.ao:
        w.u8(value)
    w.u32(mesh.base_color)
    w.f32(mesh.roughness)
    w.f32(mesh.metallic)
    w.text(mesh.material_name)
    if mesh.texture >= 0:
        ref tex = model.textures[mesh.texture]
        w.integer(tex.width)
        w.integer(tex.height)
        for color in tex.pixels:
            w.u32(color)
    return fnv64(w.data)
