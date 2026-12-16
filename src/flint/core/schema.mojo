"""Unified Core Schema, Self-Describing TypeTree & TLV Serialization Engine (`flint.core.schema`).

Provides zero-dependency core schema primitives shared across checkpoints, ECS World snapshots,
binary Scenes (`.flscnb`), runtime POD hot-reload schemas, Wasm32 mod field validation, and
cooked binary asset headers:
- `schema_tag[name]()` / `schema_field_tag(name)`: deterministic FNV-1a 32-bit TLV field tags.
- `TypeTreeField` / `TypeTreeSchema`: self-describing `(schema_version, min_reader_version)`
  type metadata with forward/backward compatibility checks.
- `UnknownFieldEntry` / `UnknownFieldBag`: lossless preservation of unread/future TLV fields
  across older/newer engine builds.
- `SchemaTlvWriter` / `SchemaTlvReader`: tag-indexed TLV container (`FCK2` wire format)
  re-exported by `flint.assets.checkpoint` as `CheckpointV2Writer` / `CheckpointV2Reader`.
- `PodFieldDesc` / `PodComponentSchema`: value-marshaled POD component reflection schemas
  with strict field-type & offset validation shared by `HotReloadHost` and `ModSandboxVm`.
"""
from std.collections import Dict, List
from std.math import isfinite, max, min
from std.reflection import reflect
from std.sys import size_of
from flint.core.detmath import f64_bits, f64_from_bits
from flint.core.math import Quat, Vec2, Vec3
from flint.core.serial import (
    BlobReader,
    BlobWriter,
    float32_bits,
    float32_from_bits,
    fourcc,
)

comptime CKPT_V2_MAGIC: UInt32 = 0x324B4346  # "FCK2" little-endian
comptime CKPT_V2_FORMAT_VERSION: UInt16 = 2
comptime CKPT_V2_HEADER_BYTES: Int = 12
comptime CKPT_V2_MAX_FIELDS: Int = 1_048_576

comptime CKPT_TYPE_I64: UInt8 = 1
comptime CKPT_TYPE_U64: UInt8 = 2
comptime CKPT_TYPE_F32: UInt8 = 3
comptime CKPT_TYPE_F64: UInt8 = 4
comptime CKPT_TYPE_BOOL: UInt8 = 5
comptime CKPT_TYPE_STRING: UInt8 = 6
comptime CKPT_TYPE_BYTES: UInt8 = 7
comptime CKPT_TYPE_SUBRECORD: UInt8 = 8
comptime CKPT_TYPE_TYPETREE: UInt8 = 9
comptime CKPT_TAG_TYPETREE: UInt32 = 0x54545245  # "ERTT" reserved schema TypeTree tag

comptime POD_FIELD_BOOL: Int = 1
comptime POD_FIELD_INT: Int = 2
comptime POD_FIELD_F32: Int = 3
comptime POD_FIELD_STRING: Int = 4
comptime POD_FIELD_VEC3: Int = 5
comptime POD_FIELD_QUAT: Int = 6
comptime POD_FIELD_COLOR_RGB: Int = 7
comptime POD_SCHEMA_BLOB_FOURCC: UInt32 = fourcc("PODS")

comptime _SCHEMA_STORAGE_TABLE: Int = 0
comptime _SCHEMA_STORAGE_SPARSE: Int = 1


def _schema_comp_hash64_str(name: String) -> UInt64:
    """Identical FNV-1a + SplitMix64 hash as `flint.ecs.world.comp_hash64_str`."""
    var bytes = name.as_bytes()
    var h = UInt64(0xCBF29CE484222325)
    for i in range(len(bytes)):
        h = (h ^ UInt64(bytes[i])) * UInt64(0x100000001B3)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h if h != 0 else UInt64(1)


@always_inline
def _put_u16_le(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _put_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _put_u64_le(mut buf: List[UInt8], v: UInt64):
    for i in range(8):
        buf.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


@always_inline
def _get_u16_le(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << 8)


@always_inline
def _get_u32_le(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


@always_inline
def _get_u64_le(buf: List[UInt8], off: Int) -> UInt64:
    var out: UInt64 = 0
    for i in range(8):
        out |= UInt64(buf[off + i]) << UInt64(i * 8)
    return out


def schema_tag[name: StaticString]() -> UInt32:
    """Compile-time FNV-1a 32-bit field tag for zero-cost schema TLV encoding."""
    comptime raw = name.as_bytes()
    var h: UInt64 = 14695981039346656037
    for i in range(len(raw)):
        h ^= UInt64(raw[i])
        h *= 1099511628211
    return UInt32((h ^ (h >> 32)) & 0xFFFFFFFF)


def schema_field_tag(name: String) -> UInt32:
    """Derives a deterministic 32-bit field tag from a human-readable field name."""
    var raw = name.as_bytes()
    var h: UInt64 = 14695981039346656037
    for i in range(len(raw)):
        h ^= UInt64(raw[i])
        h *= 1099511628211
    return UInt32((h ^ (h >> 32)) & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# Versioned Header Contract (`(version, min_reader_version)`)
# ---------------------------------------------------------------------------

@fieldwise_init
struct SchemaVersionHeader(Copyable, ImplicitlyCopyable, Movable):
    """Canonical `(version, min_reader_version)` compatibility envelope for binary assets & blobs."""
    var version: UInt16
    var min_reader_version: UInt16

    def is_compatible(self, reader_version: Int) -> Bool:
        return reader_version >= Int(self.min_reader_version)

    def validate(self, reader_version: Int, label: String = "binary") raises:
        if not self.is_compatible(reader_version):
            raise Error(
                label
                + ": requires reader version >= "
                + String(Int(self.min_reader_version))
                + " (file version="
                + String(Int(self.version))
                + ", current reader="
                + String(reader_version)
                + ")"
            )


# ---------------------------------------------------------------------------
# Self-Describing TypeTreeSchema & UnknownFieldBag
# ---------------------------------------------------------------------------

@fieldwise_init
struct TypeTreeField(Copyable, Movable):
    """Describes one named, typed TLV field in a self-describing `TypeTreeSchema`."""
    var name: String
    var tag: UInt32
    var type_id: UInt8
    var version_added: UInt16


struct TypeTreeSchema(Copyable, Movable):
    """Self-describing comptime/runtime schema TypeTree for forward/backward-compatible TLV streams."""
    var type_name: String
    var schema_version: UInt16
    var min_reader_version: UInt16
    var fields: List[TypeTreeField]

    def __init__(
        out self,
        type_name: String = "",
        schema_version: Int = 1,
        min_reader_version: Int = 1,
    ):
        self.type_name = type_name
        self.schema_version = UInt16(max(0, min(65535, schema_version)))
        self.min_reader_version = UInt16(max(0, min(65535, min_reader_version)))
        self.fields = List[TypeTreeField]()

    def __init__(out self, *, copy: Self):
        self.type_name = copy.type_name
        self.schema_version = copy.schema_version
        self.min_reader_version = copy.min_reader_version
        self.fields = copy.fields.copy()

    def add_field(mut self, name: String, type_id: UInt8, version_added: Int = 1):
        self.fields.append(
            TypeTreeField(
                name,
                schema_field_tag(name),
                type_id,
                UInt16(max(0, min(65535, version_added))),
            )
        )

    def add_field_comptime[name: StaticString](mut self, type_id: UInt8, version_added: Int = 1):
        comptime t = schema_tag[name]()
        self.fields.append(
            TypeTreeField(
                String(name),
                t,
                type_id,
                UInt16(max(0, min(65535, version_added))),
            )
        )

    def is_compatible_with_reader(self, reader_version: Int) -> Bool:
        return reader_version >= Int(self.min_reader_version)

    def has_tag(self, tag: UInt32) -> Bool:
        for i in range(len(self.fields)):
            if self.fields[i].tag == tag:
                return True
        return False

    def encode(self) -> List[UInt8]:
        var out = List[UInt8]()
        var tn = self.type_name.as_bytes()
        _put_u16_le(out, UInt16(len(tn)))
        for i in range(len(tn)):
            out.append(tn[i])
        _put_u16_le(out, self.schema_version)
        _put_u16_le(out, self.min_reader_version)
        _put_u32_le(out, UInt32(len(self.fields)))
        for i in range(len(self.fields)):
            ref f = self.fields[i]
            var nb = f.name.as_bytes()
            _put_u16_le(out, UInt16(len(nb)))
            for k in range(len(nb)):
                out.append(nb[k])
            _put_u32_le(out, f.tag)
            out.append(f.type_id)
            _put_u16_le(out, f.version_added)
        return out^

    @staticmethod
    def decode(raw: List[UInt8]) raises -> Self:
        if len(raw) < 10:
            raise Error("TypeTreeSchema: truncated header")
        var off = 0
        var tn_len = Int(_get_u16_le(raw, off))
        off += 2
        if off + tn_len + 8 > len(raw):
            raise Error("TypeTreeSchema: truncated type name")
        var tnb = List[UInt8](capacity=tn_len)
        for i in range(tn_len):
            tnb.append(raw[off + i])
        off += tn_len
        var sver = Int(_get_u16_le(raw, off))
        off += 2
        var mver = Int(_get_u16_le(raw, off))
        off += 2
        var fcnt = Int(_get_u32_le(raw, off))
        off += 4
        if fcnt < 0 or fcnt > 65536:
            raise Error("TypeTreeSchema: invalid field count")
        var schema = Self(String(unsafe_from_utf8=tnb), sver, mver)
        for _ in range(fcnt):
            if off + 2 > len(raw):
                raise Error("TypeTreeSchema: truncated field name length")
            var flen = Int(_get_u16_le(raw, off))
            off += 2
            if off + flen + 7 > len(raw):
                raise Error("TypeTreeSchema: truncated field metadata")
            var fnb = List[UInt8](capacity=flen)
            for k in range(flen):
                fnb.append(raw[off + k])
            off += flen
            var tag = _get_u32_le(raw, off)
            off += 4
            var tid = raw[off]
            off += 1
            var vadd = _get_u16_le(raw, off)
            off += 2
            schema.fields.append(TypeTreeField(String(unsafe_from_utf8=fnb), tag, tid, vadd))
        return schema^


@fieldwise_init
struct UnknownFieldEntry(Copyable, Movable):
    """Raw preserved TLV record for lossless round-tripping across older/newer engine builds."""
    var tag: UInt32
    var type_id: UInt8
    var payload: List[UInt8]


struct UnknownFieldBag(Copyable, Movable):
    """Stores unread/unknown TLV fields captured from a `SchemaTlvReader` for lossless re-serialization."""
    var entries: List[UnknownFieldEntry]

    def __init__(out self):
        self.entries = List[UnknownFieldEntry]()

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()

    def count(self) -> Int:
        return len(self.entries)

    def clear(mut self):
        self.entries.clear()

    def add_raw(mut self, tag: UInt32, type_id: UInt8, payload: List[UInt8]):
        self.entries.append(UnknownFieldEntry(tag, type_id, payload.copy()))

    def has_tag(self, tag: UInt32) -> Bool:
        for i in range(len(self.entries)):
            if self.entries[i].tag == tag:
                return True
        return False

    def merge_from(mut self, other: UnknownFieldBag):
        """Appends any entries from `other` whose tag is not already present in `self`."""
        for i in range(len(other.entries)):
            ref e = other.entries[i]
            if not self.has_tag(e.tag):
                self.entries.append(UnknownFieldEntry(e.tag, e.type_id, e.payload.copy()))

    def write_to(self, mut writer: SchemaTlvWriter):
        """Re-emits every preserved unknown TLV entry verbatim into `writer`."""
        for i in range(len(self.entries)):
            ref e = self.entries[i]
            writer._begin_field(e.tag, e.type_id, len(e.payload))
            for k in range(len(e.payload)):
                writer.body.append(e.payload[k])

    def encode_bytes(self) -> List[UInt8]:
        """Encodes all preserved entries into a self-contained `SchemaTlvWriter` frame."""
        var w = SchemaTlvWriter(1)
        self.write_to(w)
        return w.finish()

    @staticmethod
    def decode_bytes(raw: List[UInt8]) raises -> Self:
        if len(raw) == 0:
            return Self()
        var r = SchemaTlvReader(raw.copy())
        return r.extract_unknown_fields()


@fieldwise_init
struct EntityComponentUnknownEntry(Copyable, Movable):
    """Associates a single `(entity_bits, comp_hash)` pair with its preserved `UnknownFieldBag` (#023)."""
    var entity_bits: UInt64
    var comp_hash: UInt64
    var bag: UnknownFieldBag


struct EntityComponentUnknownMap(Copyable, Movable):
    """Lossless `(Entity, comp_hash) -> UnknownFieldBag` side-table for `World` and `Scene` (#023).

    Fast-paths to zero cost when empty (`len(self.entries) == 0`), and guarantees collision-free
    exact `(entity_bits, comp_hash)` matching across `World.snapshot_blob`/`restore_blob` and
    `Scene.save_flscnb_tlv_bytes`/`load_flscnb_bytes` round-trips.
    """
    var entries: List[EntityComponentUnknownEntry]

    def __init__(out self):
        self.entries = List[EntityComponentUnknownEntry]()

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()

    @always_inline
    def count(self) -> Int:
        return len(self.entries)

    @always_inline
    def is_empty(self) -> Bool:
        return len(self.entries) == 0

    def clear(mut self):
        self.entries.clear()

    def _find(self, entity_bits: UInt64, comp_hash: UInt64) -> Int:
        for i in range(len(self.entries)):
            if self.entries[i].entity_bits == entity_bits and self.entries[i].comp_hash == comp_hash:
                return i
        return -1

    def has(self, entity_bits: UInt64, comp_hash: UInt64) -> Bool:
        if len(self.entries) == 0:
            return False
        return self._find(entity_bits, comp_hash) >= 0

    def get(self, entity_bits: UInt64, comp_hash: UInt64) -> UnknownFieldBag:
        if len(self.entries) == 0:
            return UnknownFieldBag()
        var idx = self._find(entity_bits, comp_hash)
        if idx < 0:
            return UnknownFieldBag()
        return self.entries[idx].bag.copy()

    def set(mut self, entity_bits: UInt64, comp_hash: UInt64, bag: UnknownFieldBag):
        var idx = self._find(entity_bits, comp_hash)
        if bag.count() == 0:
            if idx >= 0:
                self._remove_at(idx)
            return
        if idx >= 0:
            self.entries[idx].bag = bag.copy()
        else:
            self.entries.append(EntityComponentUnknownEntry(entity_bits, comp_hash, bag.copy()))

    def _remove_at(mut self, idx: Int):
        var last = len(self.entries) - 1
        if idx < 0 or idx > last:
            return
        if idx != last:
            self.entries[idx] = self.entries[last].copy()
        _ = self.entries.pop()

    def remove(mut self, entity_bits: UInt64, comp_hash: UInt64):
        if len(self.entries) == 0:
            return
        var idx = self._find(entity_bits, comp_hash)
        if idx >= 0:
            self._remove_at(idx)

    def remove_entity(mut self, entity_bits: UInt64):
        if len(self.entries) == 0:
            return
        var i = len(self.entries) - 1
        while i >= 0:
            if self.entries[i].entity_bits == entity_bits:
                self._remove_at(i)
            i -= 1


# ---------------------------------------------------------------------------
# Tag-Indexed Schema TLV Writer & Reader (shared by CheckpointV2, World, Scene)
# ---------------------------------------------------------------------------

struct SchemaTlvWriter(Copyable, Movable):
    """Schema-tolerant tag-indexed binary TLV writer.

    Fields are stored as `(tag: u32, type: u8, len: u32, payload)` so readers of older
    or newer schema versions can reorder fields, skip unknown fields, and default missing ones.
    """
    var schema_version: UInt16
    var field_count: Int
    var body: List[UInt8]

    def __init__(out self, schema_version: Int = 1):
        self.schema_version = UInt16(max(0, min(65535, schema_version)))
        self.field_count = 0
        self.body = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.schema_version = copy.schema_version
        self.field_count = copy.field_count
        self.body = copy.body.copy()

    def _begin_field(mut self, tag: UInt32, type_id: UInt8, byte_len: Int):
        _put_u32_le(self.body, tag)
        self.body.append(type_id)
        _put_u32_le(self.body, UInt32(byte_len))
        self.field_count += 1

    def write_i64(mut self, tag: UInt32, value: Int64):
        self._begin_field(tag, CKPT_TYPE_I64, 8)
        _put_u64_le(self.body, UInt64(value))

    def write_int(mut self, tag: UInt32, value: Int):
        self.write_i64(tag, Int64(value))

    def write_u64(mut self, tag: UInt32, value: UInt64):
        self._begin_field(tag, CKPT_TYPE_U64, 8)
        _put_u64_le(self.body, value)

    def write_f32(mut self, tag: UInt32, value: Float32):
        self._begin_field(tag, CKPT_TYPE_F32, 4)
        _put_u32_le(self.body, float32_bits(value))

    def write_f64(mut self, tag: UInt32, value: Float64):
        self._begin_field(tag, CKPT_TYPE_F64, 8)
        _put_u64_le(self.body, f64_bits(value))

    def write_bool(mut self, tag: UInt32, value: Bool):
        self._begin_field(tag, CKPT_TYPE_BOOL, 1)
        self.body.append(UInt8(1) if value else UInt8(0))

    def write_string(mut self, tag: UInt32, value: String):
        var raw = value.as_bytes()
        self._begin_field(tag, CKPT_TYPE_STRING, len(raw))
        for i in range(len(raw)):
            self.body.append(raw[i])

    def write_bytes(mut self, tag: UInt32, data: List[UInt8]):
        self._begin_field(tag, CKPT_TYPE_BYTES, len(data))
        for i in range(len(data)):
            self.body.append(data[i])

    def write_subrecord(mut self, tag: UInt32, sub: SchemaTlvWriter):
        var encoded = sub.finish()
        self._begin_field(tag, CKPT_TYPE_SUBRECORD, len(encoded))
        for i in range(len(encoded)):
            self.body.append(encoded[i])

    def write_type_tree(mut self, schema: TypeTreeSchema):
        """Embeds a self-describing `TypeTreeSchema` TLV record inside this frame."""
        var enc = schema.encode()
        self._begin_field(CKPT_TAG_TYPETREE, CKPT_TYPE_TYPETREE, len(enc))
        for i in range(len(enc)):
            self.body.append(enc[i])

    def write_unknown_bag(mut self, bag: UnknownFieldBag):
        """Re-emits all preserved unknown TLV fields from `bag` for lossless round-tripping."""
        bag.write_to(self)

    def finish(self) -> List[UInt8]:
        """Serializes the complete self-describing TLV frame."""
        var out = List[UInt8](capacity=CKPT_V2_HEADER_BYTES + len(self.body))
        _put_u32_le(out, CKPT_V2_MAGIC)
        _put_u16_le(out, CKPT_V2_FORMAT_VERSION)
        _put_u16_le(out, self.schema_version)
        _put_u32_le(out, UInt32(self.field_count))
        for i in range(len(self.body)):
            out.append(self.body[i])
        return out^


@fieldwise_init
struct _TlvFieldSpan(Copyable, ImplicitlyCopyable, Movable):
    var tag: UInt32
    var type_id: UInt8
    var offset: Int
    var length: Int


struct SchemaTlvReader(Copyable, Movable):
    """Schema-tolerant tag-indexed binary TLV reader.

    Indexes all TLV fields on construction so callers can read fields in any order,
    default missing fields when loading older frames, and preserve unknown fields
    written by newer engine builds via `extract_unknown_fields()`.
    """
    var format_version: Int
    var schema_version: Int
    var data: List[UInt8]
    var _fields: List[_TlvFieldSpan]
    var _tag_index: Dict[UInt32, Int]
    var _read_mask: List[Bool]

    def __init__(out self, var raw: List[UInt8]) raises:
        if len(raw) < CKPT_V2_HEADER_BYTES:
            raise Error("SchemaTlv: truncated header")
        var magic = _get_u32_le(raw, 0)
        if magic != CKPT_V2_MAGIC:
            raise Error("SchemaTlv: bad magic")
        var fmt_ver = Int(_get_u16_le(raw, 4))
        if fmt_ver != Int(CKPT_V2_FORMAT_VERSION):
            raise Error("SchemaTlv: unsupported format version " + String(fmt_ver))
        var schema_ver = Int(_get_u16_le(raw, 6))
        var count = Int(_get_u32_le(raw, 8))
        if count < 0 or count > CKPT_V2_MAX_FIELDS:
            raise Error("SchemaTlv: field count out of bounds")
        var fields = List[_TlvFieldSpan](capacity=min(count, 1024))
        var tag_index = Dict[UInt32, Int]()
        var off = CKPT_V2_HEADER_BYTES
        var total = len(raw)
        for i in range(count):
            if off + 9 > total:
                raise Error("SchemaTlv: truncated field header at index " + String(i))
            var tag = _get_u32_le(raw, off)
            var type_id = raw[off + 4]
            var flen = Int(_get_u32_le(raw, off + 5))
            off += 9
            if flen < 0 or off + flen > total:
                raise Error("SchemaTlv: field payload out of bounds for tag " + String(tag))
            var slot = len(fields)
            fields.append(_TlvFieldSpan(tag, type_id, off, flen))
            tag_index[tag] = slot
            off += flen
        self.format_version = fmt_ver
        self.schema_version = schema_ver
        self.data = raw^
        self._fields = fields^
        self._tag_index = tag_index^
        self._read_mask = List[Bool](length=count, fill=False)

    def __init__(out self, *, copy: Self):
        self.format_version = copy.format_version
        self.schema_version = copy.schema_version
        self.data = copy.data.copy()
        self._fields = copy._fields.copy()
        self._tag_index = copy._tag_index.copy()
        self._read_mask = copy._read_mask.copy()

    def field_count(self) -> Int:
        return len(self._fields)

    def has_field(self, tag: UInt32) -> Bool:
        return tag in self._tag_index

    def unread_field_count(self) -> Int:
        var n = 0
        for i in range(len(self._read_mask)):
            if not self._read_mask[i]:
                n += 1
        return n

    def _lookup(mut self, tag: UInt32, expected_type: UInt8) -> Int:
        var hit = self._tag_index.get(tag)
        if not hit:
            return -1
        var slot = hit.value()
        if self._fields[slot].type_id != expected_type:
            return -1
        self._read_mask[slot] = True
        return slot

    def read_i64(mut self, tag: UInt32, default: Int64 = 0) -> Int64:
        var slot = self._lookup(tag, CKPT_TYPE_I64)
        if slot < 0 or self._fields[slot].length != 8:
            return default
        return Int64(_get_u64_le(self.data, self._fields[slot].offset))

    def read_int(mut self, tag: UInt32, default: Int = 0) -> Int:
        return Int(self.read_i64(tag, Int64(default)))

    def read_u64(mut self, tag: UInt32, default: UInt64 = 0) -> UInt64:
        var slot = self._lookup(tag, CKPT_TYPE_U64)
        if slot < 0 or self._fields[slot].length != 8:
            return default
        return _get_u64_le(self.data, self._fields[slot].offset)

    def read_f32(mut self, tag: UInt32, default: Float32 = 0.0) -> Float32:
        var slot = self._lookup(tag, CKPT_TYPE_F32)
        if slot < 0 or self._fields[slot].length != 4:
            return default
        return float32_from_bits(_get_u32_le(self.data, self._fields[slot].offset))

    def read_f64(mut self, tag: UInt32, default: Float64 = 0.0) -> Float64:
        var slot = self._lookup(tag, CKPT_TYPE_F64)
        if slot < 0 or self._fields[slot].length != 8:
            return default
        return f64_from_bits(_get_u64_le(self.data, self._fields[slot].offset))

    def read_bool(mut self, tag: UInt32, default: Bool = False) -> Bool:
        var slot = self._lookup(tag, CKPT_TYPE_BOOL)
        if slot < 0 or self._fields[slot].length != 1:
            return default
        return self.data[self._fields[slot].offset] != 0

    def read_string(mut self, tag: UInt32, default: String = "") -> String:
        var slot = self._lookup(tag, CKPT_TYPE_STRING)
        if slot < 0:
            return default
        var off = self._fields[slot].offset
        var flen = self._fields[slot].length
        var out = List[UInt8](capacity=flen)
        for i in range(flen):
            out.append(self.data[off + i])
        return String(unsafe_from_utf8=out)

    def read_bytes(mut self, tag: UInt32) -> List[UInt8]:
        var slot = self._lookup(tag, CKPT_TYPE_BYTES)
        if slot < 0:
            return List[UInt8]()
        var off = self._fields[slot].offset
        var flen = self._fields[slot].length
        var out = List[UInt8](capacity=flen)
        for i in range(flen):
            out.append(self.data[off + i])
        return out^

    def read_subrecord(mut self, tag: UInt32) raises -> SchemaTlvReader:
        var slot = self._lookup(tag, CKPT_TYPE_SUBRECORD)
        if slot < 0:
            raise Error("SchemaTlv: missing subrecord tag " + String(tag))
        var off = self._fields[slot].offset
        var flen = self._fields[slot].length
        var sub = List[UInt8](capacity=flen)
        for i in range(flen):
            sub.append(self.data[off + i])
        return SchemaTlvReader(sub^)

    def has_type_tree(self) -> Bool:
        var hit = self._tag_index.get(CKPT_TAG_TYPETREE)
        if not hit:
            return False
        return self._fields[hit.value()].type_id == CKPT_TYPE_TYPETREE

    def read_type_tree(mut self) raises -> TypeTreeSchema:
        """Decodes the embedded `TypeTreeSchema` record if present."""
        var slot = self._lookup(CKPT_TAG_TYPETREE, CKPT_TYPE_TYPETREE)
        if slot < 0:
            raise Error("SchemaTlv: no embedded TypeTreeSchema")
        var off = self._fields[slot].offset
        var flen = self._fields[slot].length
        var raw = List[UInt8](capacity=flen)
        for i in range(flen):
            raw.append(self.data[off + i])
        return TypeTreeSchema.decode(raw)

    def validate_reader_version(mut self, reader_version: Int, label: String = "SchemaTlv") raises:
        """If a `TypeTreeSchema` is embedded, verifies `reader_version >= min_reader_version`."""
        if not self.has_type_tree():
            return
        var tt = self.read_type_tree()
        if not tt.is_compatible_with_reader(reader_version):
            raise Error(
                label
                + ": TypeTree '"
                + tt.type_name
                + "' requires reader >= "
                + String(Int(tt.min_reader_version))
                + " (current="
                + String(reader_version)
                + ")"
            )

    def extract_unknown_fields(self) -> UnknownFieldBag:
        """Captures all unread TLV fields into an `UnknownFieldBag` for lossless round-trip editing."""
        var bag = UnknownFieldBag()
        for i in range(len(self._fields)):
            if self._read_mask[i]:
                continue
            ref sp = self._fields[i]
            if sp.tag == CKPT_TAG_TYPETREE and sp.type_id == CKPT_TYPE_TYPETREE:
                continue
            var payload = List[UInt8](capacity=sp.length)
            for k in range(sp.length):
                payload.append(self.data[sp.offset + k])
            bag.entries.append(UnknownFieldEntry(sp.tag, sp.type_id, payload^))
        return bag^


# ---------------------------------------------------------------------------
# Runtime POD Component Schemas (Shared by HotReloadHost & ModSandboxVm)
# ---------------------------------------------------------------------------

struct PodFieldDesc(Copyable, Movable):
    """Describes a single reflected field inside a hot-reloadable / mod-exposed POD component."""
    var name: String
    var kind: Int
    var offset: Int
    var size: Int
    var min_val: Float32
    var max_val: Float32
    var step: Float32

    def __init__(
        out self,
        name: String = "",
        kind: Int = POD_FIELD_F32,
        offset: Int = 0,
        size: Int = 4,
        min_val: Float32 = 0.0,
        max_val: Float32 = 0.0,
        step: Float32 = 0.05,
    ):
        self.name = name
        self.kind = kind
        self.offset = offset
        self.size = size
        self.min_val = min_val
        self.max_val = max_val
        self.step = step

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.kind = copy.kind
        self.offset = copy.offset
        self.size = copy.size
        self.min_val = copy.min_val
        self.max_val = copy.max_val
        self.step = copy.step

    def is_valid(self, struct_byte_size: Int) -> Bool:
        if self.name.byte_length() == 0 or self.offset < 0 or self.size <= 0:
            return False
        if self.offset + self.size > struct_byte_size:
            return False
        if not isfinite(self.min_val) or not isfinite(self.max_val) or not isfinite(self.step):
            return False
        if self.kind == POD_FIELD_BOOL:
            return self.size == 1 or self.size == 4
        if self.kind == POD_FIELD_INT:
            return self.size == 4 or self.size == 8
        if self.kind == POD_FIELD_F32:
            return self.size == 4
        if self.kind == POD_FIELD_VEC3:
            return self.size == 12
        if self.kind == POD_FIELD_QUAT:
            return self.size == 16
        if self.kind == POD_FIELD_COLOR_RGB:
            return self.size == 12
        return False


struct PodComponentSchema(Copyable, Movable):
    """Value-marshaled layout & reflection schema for a gameplay POD component."""
    var name: String
    var byte_size: Int
    var alignment: Int
    var storage_mode: Int
    var component_hash: UInt64
    var schema_fourcc: UInt32
    var fields: List[PodFieldDesc]

    def __init__(
        out self,
        name: String = "",
        byte_size: Int = 0,
        alignment: Int = 4,
        storage_mode: Int = _SCHEMA_STORAGE_TABLE,
    ):
        self.name = name
        self.byte_size = byte_size
        self.alignment = alignment
        self.storage_mode = storage_mode
        if name.byte_length() > 0:
            self.component_hash = _schema_comp_hash64_str(name)
            self.schema_fourcc = UInt32(0x80000000) | UInt32(self.component_hash & 0x7FFFFFFF)
        else:
            self.component_hash = 0
            self.schema_fourcc = 0
        self.fields = List[PodFieldDesc]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.byte_size = copy.byte_size
        self.alignment = copy.alignment
        self.storage_mode = copy.storage_mode
        self.component_hash = copy.component_hash
        self.schema_fourcc = copy.schema_fourcc
        self.fields = copy.fields.copy()

    def add_field(mut self, desc: PodFieldDesc) -> Bool:
        if self.byte_size < 0 or not desc.is_valid(self.byte_size):
            return False
        for i in range(len(self.fields)):
            if self.fields[i].name == desc.name:
                return False
        self.fields.append(desc.copy())
        return True

    def validate(self) -> Bool:
        if self.name.byte_length() == 0 or self.byte_size < 0:
            return False
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            return False
        if self.storage_mode != _SCHEMA_STORAGE_TABLE and self.storage_mode != _SCHEMA_STORAGE_SPARSE:
            return False
        for i in range(len(self.fields)):
            if not self.fields[i].is_valid(self.byte_size):
                return False
            for j in range(i + 1, len(self.fields)):
                if self.fields[i].name == self.fields[j].name:
                    return False
        return True

    def validate_field_access(self, field_offset: Int, expected_kind: Int) -> Bool:
        """Checks that `field_offset` aligns with a declared field matching `expected_kind`
        (`POD_FIELD_F32` also permits 4-byte lanes of `VEC3`/`QUAT`/`COLOR_RGB`)."""
        if field_offset < 0 or (field_offset & 3) != 0:
            return False
        for i in range(len(self.fields)):
            ref f = self.fields[i]
            if expected_kind == POD_FIELD_F32:
                if f.kind == POD_FIELD_F32 and f.offset == field_offset and f.size == 4:
                    return True
                if (
                    (f.kind == POD_FIELD_VEC3 or f.kind == POD_FIELD_QUAT or f.kind == POD_FIELD_COLOR_RGB)
                    and field_offset >= f.offset
                    and field_offset + 4 <= f.offset + f.size
                    and ((field_offset - f.offset) & 3) == 0
                ):
                    return True
            elif expected_kind == POD_FIELD_INT:
                if f.kind == POD_FIELD_INT and f.offset == field_offset and f.size >= 4:
                    return True
            elif f.kind == expected_kind and f.offset == field_offset:
                return True
        return False

    def to_type_tree(self, schema_version: Int = 1, min_reader_version: Int = 1) -> TypeTreeSchema:
        """Projects this POD schema into a self-describing `TypeTreeSchema`."""
        var tt = TypeTreeSchema(self.name, schema_version, min_reader_version)
        for i in range(len(self.fields)):
            ref f = self.fields[i]
            var tid = CKPT_TYPE_BYTES
            if f.kind == POD_FIELD_BOOL:
                tid = CKPT_TYPE_BOOL
            elif f.kind == POD_FIELD_INT:
                tid = CKPT_TYPE_I64
            elif f.kind == POD_FIELD_F32:
                tid = CKPT_TYPE_F32
            elif f.kind == POD_FIELD_STRING:
                tid = CKPT_TYPE_STRING
            tt.add_field(f.name, tid, schema_version)
        return tt^

    def matches_layout(self, other: Self) -> Bool:
        if (
            self.name != other.name
            or self.byte_size != other.byte_size
            or self.alignment != other.alignment
            or self.storage_mode != other.storage_mode
            or len(self.fields) != len(other.fields)
        ):
            return False
        for i in range(len(self.fields)):
            ref a = self.fields[i]
            ref b = other.fields[i]
            if a.name != b.name or a.kind != b.kind or a.offset != b.offset or a.size != b.size:
                return False
        return True

    def encode_bytes(self) -> List[UInt8]:
        var out = BlobWriter()
        out.begin(POD_SCHEMA_BLOB_FOURCC, 1)
        out.text(self.name)
        out.integer(self.byte_size)
        out.integer(self.alignment)
        out.integer(self.storage_mode)
        out.u32(UInt32(len(self.fields)))
        for i in range(len(self.fields)):
            ref f = self.fields[i]
            out.text(f.name)
            out.integer(f.kind)
            out.integer(f.offset)
            out.integer(f.size)
            out.f32(f.min_val)
            out.f32(f.max_val)
            out.f32(f.step)
        out.end()
        var result = List[UInt8]()
        swap(result, out.data)
        return result^

    def encode_tlv(self, extra_unknown: UnknownFieldBag = UnknownFieldBag()) -> List[UInt8]:
        """Encodes this POD schema as a forward/backward-compatible TLV frame with embedded `TypeTreeSchema`."""
        var w = SchemaTlvWriter(1)
        w.write_type_tree(self.to_type_tree(1, 1))
        w.write_string(schema_tag["name"](), self.name)
        w.write_int(schema_tag["byte_size"](), self.byte_size)
        w.write_int(schema_tag["alignment"](), self.alignment)
        w.write_int(schema_tag["storage_mode"](), self.storage_mode)
        w.write_bytes(schema_tag["legacy_blob"](), self.encode_bytes())
        if extra_unknown.count() > 0:
            w.write_unknown_bag(extra_unknown)
        return w.finish()

    @staticmethod
    def decode_tlv(raw: List[UInt8], mut preserved_unknown: UnknownFieldBag) raises -> Self:
        var r = SchemaTlvReader(raw.copy())
        r.validate_reader_version(1, "PodComponentSchema")
        _ = r.read_string(schema_tag["name"](), "")
        _ = r.read_int(schema_tag["byte_size"](), 0)
        _ = r.read_int(schema_tag["alignment"](), 4)
        _ = r.read_int(schema_tag["storage_mode"](), 0)
        var blob = r.read_bytes(schema_tag["legacy_blob"]())
        if len(blob) == 0:
            raise Error("PodComponentSchema: missing TLV payload")
        var out = Self.decode_bytes(blob^)
        preserved_unknown = r.extract_unknown_fields()
        return out^

    @staticmethod
    def decode_bytes(var data: List[UInt8]) raises -> Self:
        var reader = BlobReader(data^)
        _ = reader.enter(POD_SCHEMA_BLOB_FOURCC, 1)
        var name = reader.text()
        var bsz = reader.integer()
        var aln = reader.integer()
        var smode = reader.integer()
        var n_fields = Int(reader.u32())
        if (
            reader.failed
            or n_fields < 0
            or n_fields > 1024
            or n_fields > max(0, reader.limit() - reader.offset) // 16
        ):
            raise Error("PodComponentSchema: invalid field count")
        var out = Self(name, bsz, aln, smode)
        for _ in range(n_fields):
            var fname = reader.text()
            var fkind = reader.integer()
            var foff = reader.integer()
            var fsize = reader.integer()
            var fmin = reader.f32()
            var fmax = reader.f32()
            var fstep = reader.f32()
            if reader.failed:
                raise Error("PodComponentSchema: truncated field")
            if not out.add_field(PodFieldDesc(fname, fkind, foff, fsize, fmin, fmax, fstep)):
                raise Error("PodComponentSchema: invalid field in decoded schema")
        reader.leave()
        if reader.failed or not out.validate():
            raise Error("PodComponentSchema: invalid schema layout")
        return out^


# ---------------------------------------------------------------------------
# Compile-Time Struct Reflection TLV Encoding / Decoding (`std.reflection`)
# ---------------------------------------------------------------------------


comptime MAX_TLV_RECURSION_DEPTH: Int = 8


def _static_contains(haystack: StaticString, needle: StaticString) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var hn = len(hb)
    var nn = len(nb)
    if nn == 0:
        return True
    if nn > hn:
        return False
    for i in range(hn - nn + 1):
        var ok = True
        for j in range(nn):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _is_forbidden_tlv_type_name(tname: StaticString) -> Bool:
    return (
        _static_contains(tname, "Pointer")
        or _static_contains(tname, "List[")
        or _static_contains(tname, "Dict[")
        or _static_contains(tname, "Set[")
        or _static_contains(tname, "Span[")
        or _static_contains(tname, "Optional[")
        or _static_contains(tname, "Variant[")
        or _static_contains(tname, "StringSlice[")
        or _static_contains(tname, "Deque[")
        or _static_contains(tname, "__mlir_type")
    )


def _is_explicit_tlv_leaf[F: AnyType]() -> Bool:
    comptime tname = reflect[F].name()
    return (
        tname == reflect[Int].name()
        or tname == reflect[Int64].name()
        or tname == reflect[Int32].name()
        or tname == reflect[Int16].name()
        or tname == reflect[Int8].name()
        or tname == reflect[UInt64].name()
        or tname == reflect[UInt32].name()
        or tname == reflect[UInt16].name()
        or tname == reflect[UInt8].name()
        or tname == reflect[Float32].name()
        or tname == reflect[Float64].name()
        or tname == reflect[Bool].name()
        or tname == reflect[String].name()
        or tname == reflect[Vec2].name()
        or tname == reflect[Vec3].name()
        or tname == reflect[Quat].name()
        or tname == reflect[List[UInt8]].name()
    )


def _static_startswith(haystack: StaticString, prefix: StaticString) -> Bool:
    var hb = haystack.as_bytes()
    var pb = prefix.as_bytes()
    if len(pb) > len(hb):
        return False
    for i in range(len(pb)):
        if hb[i] != pb[i]:
            return False
    return True


def _is_simd_pod_leaf[F: AnyType]() -> Bool:
    comptime tname = reflect[F].name()
    return _static_startswith(tname, "SIMD[") or _static_startswith(tname, "std.builtin.simd.SIMD[")


def _is_trivial_pod_tlv_type[T: AnyType, depth: Int = 0]() -> Bool:
    """Compile-time structural POD check (True iff `T` is TLV-serializable with zero heap fields)."""
    comptime tname = reflect[T].name()
    comptime if tname == reflect[String].name() or tname == reflect[List[UInt8]].name():
        return False
    comptime if _is_explicit_tlv_leaf[T]() or _is_simd_pod_leaf[T]():
        return True
    comptime if _is_forbidden_tlv_type_name(tname):
        return False
    comptime R = reflect[T]
    comptime if R.field_count() == 0:
        return size_of[T]() == 0
    comptime if depth >= MAX_TLV_RECURSION_DEPTH:
        return False
    else:
        comptime types = R.field_types()
        var all_triv = True
        comptime for i in range(R.field_count()):
            comptime F = types[i]
            comptime if not _is_trivial_pod_tlv_type[F, depth + 1]():
                all_triv = False
        return all_triv


def is_tlv_subrecord_field[F: AnyType]() -> Bool:
    """Returns True when field type `F` should be encoded recursively as `CKPT_TYPE_SUBRECORD`."""
    comptime if _is_explicit_tlv_leaf[F]() or _is_simd_pod_leaf[F]():
        return False
    comptime if _is_forbidden_tlv_type_name(reflect[F].name()):
        return False
    return reflect[F].field_count() > 0


def is_tlv_serializable[T: AnyType, depth: Int = 0]() -> Bool:
    """Compile-time non-POD safety predicate for `encode_struct_tlv[T]` / `decode_struct_tlv[T]`.

    Rejects raw pointers, handles, and unsupported heap containers (`List[T!=UInt8]`, `Dict`, `Set`,
    `Span`, `Optional`, `Pointer`, `UnsafePointer`, etc.) at compile time, including inside nested
    structs up to `MAX_TLV_RECURSION_DEPTH`.
    """
    comptime if _is_explicit_tlv_leaf[T]() or _is_simd_pod_leaf[T]():
        return True
    comptime if _is_forbidden_tlv_type_name(reflect[T].name()):
        return False
    comptime R = reflect[T]
    comptime if R.field_count() == 0:
        return size_of[T]() == 0
    comptime if depth >= MAX_TLV_RECURSION_DEPTH:
        return False
    else:
        comptime types = R.field_types()
        var all_ok = True
        comptime for i in range(R.field_count()):
            comptime F = types[i]
            comptime if not is_tlv_serializable[F, depth + 1]():
                all_ok = False
        return all_ok


def _tlv_type_id_for_field[F: AnyType]() -> UInt8:
    comptime tname = reflect[F].name()
    comptime if (
        tname == reflect[Int].name()
        or tname == reflect[Int64].name()
        or tname == reflect[Int32].name()
        or tname == reflect[Int16].name()
        or tname == reflect[Int8].name()
    ):
        return CKPT_TYPE_I64
    elif (
        tname == reflect[UInt64].name()
        or tname == reflect[UInt32].name()
        or tname == reflect[UInt16].name()
        or tname == reflect[UInt8].name()
    ):
        return CKPT_TYPE_U64
    elif tname == reflect[Float32].name():
        return CKPT_TYPE_F32
    elif tname == reflect[Float64].name():
        return CKPT_TYPE_F64
    elif tname == reflect[Bool].name():
        return CKPT_TYPE_BOOL
    elif tname == reflect[String].name():
        return CKPT_TYPE_STRING
    elif is_tlv_subrecord_field[F]():
        return CKPT_TYPE_SUBRECORD
    else:
        return CKPT_TYPE_BYTES


def reflect_type_tree[T: AnyType](
    schema_version: Int = 1,
    min_reader_version: Int = 1,
) -> TypeTreeSchema:
    """Builds a self-describing `TypeTreeSchema` from compile-time `std.reflection.reflect[T]`."""
    comptime assert is_tlv_serializable[T](), "reflect_type_tree: non-POD container or pointer field is unsupported"
    comptime R = reflect[T]
    comptime names = R.field_names()
    comptime types = R.field_types()
    var tt = TypeTreeSchema(String(R.name()), schema_version, min_reader_version)
    comptime for i in range(R.field_count()):
        comptime fname = names[i]
        comptime F = types[i]
        tt.add_field(String(fname), _tlv_type_id_for_field[F](), schema_version)
    return tt^


def encode_struct_tlv[T: AnyType, depth: Int = 0](
    val: T,
    schema_version: Int = 1,
    min_reader_version: Int = 1,
    extra_unknown: UnknownFieldBag = UnknownFieldBag(),
) -> List[UInt8]:
    """Encodes a Mojo struct into a self-describing, forward-compatible `SchemaTlv` byte stream
    using compile-time field reflection (`std.reflection.reflect[T]`).

    - Primitive integers, floats, `Bool`, `String`, `Vec2`/`Vec3`/`Quat`, and `List[UInt8]`
      are encoded as typed TLV fields keyed by field name.
    - Nested structs are encoded recursively as `CKPT_TYPE_SUBRECORD` TLV frames (up to
      `MAX_TLV_RECURSION_DEPTH`), preserving field-level schema evolution at every nesting level.
    - Non-POD containers/pointers (`List[T!=UInt8]`, `Dict`, `Pointer`, `UnsafePointer`, etc.)
      are rejected at compile time via `comptime assert is_tlv_serializable[T, depth]()`.
    """
    comptime assert is_tlv_serializable[T, depth](), "encode_struct_tlv: non-POD container, pointer, or max depth exceeded"
    comptime R = reflect[T]
    comptime names = R.field_names()
    comptime types = R.field_types()
    var w = SchemaTlvWriter(schema_version)
    w.write_type_tree(reflect_type_tree[T](schema_version, min_reader_version))
    var consumed_sub_tags = List[UInt32]()
    comptime for i in range(R.field_count()):
        comptime fname = names[i]
        comptime F = types[i]
        comptime tname = reflect[F].name()
        var tag = schema_field_tag(String(fname))
        comptime if tname == reflect[Int].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Int]()[unsafe_offset=0]
            w.write_int(tag, v)
        elif tname == reflect[Int64].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Int64]()[unsafe_offset=0]
            w.write_i64(tag, v)
        elif tname == reflect[Int32].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Int32]()[unsafe_offset=0]
            w.write_i64(tag, Int64(v))
        elif tname == reflect[Int16].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Int16]()[unsafe_offset=0]
            w.write_i64(tag, Int64(v))
        elif tname == reflect[Int8].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Int8]()[unsafe_offset=0]
            w.write_i64(tag, Int64(v))
        elif tname == reflect[UInt64].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[UInt64]()[unsafe_offset=0]
            w.write_u64(tag, v)
        elif tname == reflect[UInt32].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[UInt32]()[unsafe_offset=0]
            w.write_u64(tag, UInt64(v))
        elif tname == reflect[UInt16].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[UInt16]()[unsafe_offset=0]
            w.write_u64(tag, UInt64(v))
        elif tname == reflect[UInt8].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[UInt8]()[unsafe_offset=0]
            w.write_u64(tag, UInt64(v))
        elif tname == reflect[Float32].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Float32]()[unsafe_offset=0]
            w.write_f32(tag, v)
        elif tname == reflect[Float64].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Float64]()[unsafe_offset=0]
            w.write_f64(tag, v)
        elif tname == reflect[Bool].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Bool]()[unsafe_offset=0]
            w.write_bool(tag, v)
        elif tname == reflect[String].name():
            ref v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[String]()[unsafe_offset=0]
            w.write_string(tag, v)
        elif tname == reflect[Vec2].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Vec2]()[unsafe_offset=0]
            var b = List[UInt8](capacity=8)
            _put_u32_le(b, float32_bits(v.x))
            _put_u32_le(b, float32_bits(v.y))
            w.write_bytes(tag, b)
        elif tname == reflect[Vec3].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Vec3]()[unsafe_offset=0]
            var b = List[UInt8](capacity=12)
            _put_u32_le(b, float32_bits(v.x))
            _put_u32_le(b, float32_bits(v.y))
            _put_u32_le(b, float32_bits(v.z))
            w.write_bytes(tag, b)
        elif tname == reflect[Quat].name():
            var v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[Quat]()[unsafe_offset=0]
            var b = List[UInt8](capacity=16)
            _put_u32_le(b, float32_bits(v.x))
            _put_u32_le(b, float32_bits(v.y))
            _put_u32_le(b, float32_bits(v.z))
            _put_u32_le(b, float32_bits(v.w))
            w.write_bytes(tag, b)
        elif tname == reflect[List[UInt8]].name():
            ref v = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[List[UInt8]]()[unsafe_offset=0]
            w.write_bytes(tag, v)
        elif is_tlv_subrecord_field[F]():
            comptime if depth < MAX_TLV_RECURSION_DEPTH:
                ref sub_val = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[F]()[unsafe_offset=0]
                var sub_extra = UnknownFieldBag()
                if extra_unknown.count() > 0:
                    for ui in range(len(extra_unknown.entries)):
                        ref ue = extra_unknown.entries[ui]
                        if ue.tag == tag and ue.type_id == CKPT_TYPE_SUBRECORD:
                            try:
                                var decoded_sub = UnknownFieldBag.decode_bytes(ue.payload)
                                sub_extra.merge_from(decoded_sub)
                            except:
                                pass
                            consumed_sub_tags.append(tag)
                var sub_bytes = encode_struct_tlv[F, depth + 1](
                    sub_val, schema_version, min_reader_version, sub_extra
                )
                w._begin_field(tag, CKPT_TYPE_SUBRECORD, len(sub_bytes))
                for k in range(len(sub_bytes)):
                    w.body.append(sub_bytes[k])
        else:
            comptime assert (
                _is_trivial_pod_tlv_type[F]()
            ), "encode_struct_tlv: non-trivial leaf field cannot be raw-copied"
            comptime fsz = size_of[F]()
            var raw_ptr = Pointer(to=__struct_field_ref(i, val)).unsafe_bitcast[UInt8]()
            var b = List[UInt8](capacity=fsz)
            for k in range(fsz):
                b.append(raw_ptr[unsafe_offset=k])
            w.write_bytes(tag, b)
    if extra_unknown.count() > 0:
        if len(consumed_sub_tags) == 0:
            w.write_unknown_bag(extra_unknown)
        else:
            var remaining = UnknownFieldBag()
            for ui in range(len(extra_unknown.entries)):
                ref ue = extra_unknown.entries[ui]
                var is_consumed = False
                if ue.type_id == CKPT_TYPE_SUBRECORD:
                    for ci in range(len(consumed_sub_tags)):
                        if consumed_sub_tags[ci] == ue.tag:
                            is_consumed = True
                            break
                if not is_consumed:
                    remaining.entries.append(
                        UnknownFieldEntry(ue.tag, ue.type_id, ue.payload.copy())
                    )
            if remaining.count() > 0:
                w.write_unknown_bag(remaining)
    return w.finish()


def decode_struct_tlv[T: AnyType, depth: Int = 0](
    raw: List[UInt8],
    mut out: T,
    mut preserved_unknown: UnknownFieldBag,
    reader_version: Int = 1,
) raises -> Int:
    """Decodes a `SchemaTlv` payload into `out` via compile-time `std.reflection.reflect[T]`.

    - Missing fields retain their pre-populated defaults in `out`.
    - Nested structs decode recursively from `CKPT_TYPE_SUBRECORD` payloads (up to
      `MAX_TLV_RECURSION_DEPTH`), preserving field-level schema evolution at every nesting level.
    - Unknown/future TLV fields are preserved losslessly in `preserved_unknown`.
    - Validates any embedded `TypeTreeSchema` against `reader_version`.
    - Non-POD containers/pointers are rejected at compile time.
    Returns the number of struct fields decoded.
    """
    comptime assert is_tlv_serializable[T, depth](), "decode_struct_tlv: non-POD container, pointer, or max depth exceeded"
    comptime R = reflect[T]
    comptime names = R.field_names()
    comptime types = R.field_types()
    var r = SchemaTlvReader(raw.copy())
    r.validate_reader_version(reader_version, String(R.name()))
    var decoded = 0
    var nested_sub_unks = UnknownFieldBag()
    comptime for i in range(R.field_count()):
        comptime fname = names[i]
        comptime F = types[i]
        comptime tname = reflect[F].name()
        var tag = schema_field_tag(String(fname))
        if r.has_field(tag):
            comptime if tname == reflect[Int].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Int]()
                p[unsafe_offset=0] = r.read_int(tag, p[unsafe_offset=0])
                decoded += 1
            elif tname == reflect[Int64].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Int64]()
                p[unsafe_offset=0] = r.read_i64(tag, p[unsafe_offset=0])
                decoded += 1
            elif tname == reflect[Int32].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Int32]()
                p[unsafe_offset=0] = Int32(r.read_i64(tag, Int64(p[unsafe_offset=0])))
                decoded += 1
            elif tname == reflect[Int16].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Int16]()
                p[unsafe_offset=0] = Int16(r.read_i64(tag, Int64(p[unsafe_offset=0])))
                decoded += 1
            elif tname == reflect[Int8].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Int8]()
                p[unsafe_offset=0] = Int8(r.read_i64(tag, Int64(p[unsafe_offset=0])))
                decoded += 1
            elif tname == reflect[UInt64].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[UInt64]()
                p[unsafe_offset=0] = r.read_u64(tag, p[unsafe_offset=0])
                decoded += 1
            elif tname == reflect[UInt32].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[UInt32]()
                p[unsafe_offset=0] = UInt32(r.read_u64(tag, UInt64(p[unsafe_offset=0])))
                decoded += 1
            elif tname == reflect[UInt16].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[UInt16]()
                p[unsafe_offset=0] = UInt16(r.read_u64(tag, UInt64(p[unsafe_offset=0])))
                decoded += 1
            elif tname == reflect[UInt8].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[UInt8]()
                p[unsafe_offset=0] = UInt8(r.read_u64(tag, UInt64(p[unsafe_offset=0])))
                decoded += 1
            elif tname == reflect[Float32].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Float32]()
                p[unsafe_offset=0] = r.read_f32(tag, p[unsafe_offset=0])
                decoded += 1
            elif tname == reflect[Float64].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Float64]()
                p[unsafe_offset=0] = r.read_f64(tag, p[unsafe_offset=0])
                decoded += 1
            elif tname == reflect[Bool].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Bool]()
                p[unsafe_offset=0] = r.read_bool(tag, p[unsafe_offset=0])
                decoded += 1
            elif tname == reflect[String].name():
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[String]()
                p[unsafe_offset=0] = r.read_string(tag, p[unsafe_offset=0])
                decoded += 1
            elif tname == reflect[Vec2].name():
                var b = r.read_bytes(tag)
                if len(b) == 8:
                    var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Vec2]()
                    p[unsafe_offset=0] = Vec2(
                        float32_from_bits(_get_u32_le(b, 0)),
                        float32_from_bits(_get_u32_le(b, 4)),
                    )
                    decoded += 1
            elif tname == reflect[Vec3].name():
                var b = r.read_bytes(tag)
                if len(b) == 12:
                    var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Vec3]()
                    p[unsafe_offset=0] = Vec3(
                        float32_from_bits(_get_u32_le(b, 0)),
                        float32_from_bits(_get_u32_le(b, 4)),
                        float32_from_bits(_get_u32_le(b, 8)),
                    )
                    decoded += 1
            elif tname == reflect[Quat].name():
                var b = r.read_bytes(tag)
                if len(b) == 16:
                    var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[Quat]()
                    p[unsafe_offset=0] = Quat(
                        float32_from_bits(_get_u32_le(b, 0)),
                        float32_from_bits(_get_u32_le(b, 4)),
                        float32_from_bits(_get_u32_le(b, 8)),
                        float32_from_bits(_get_u32_le(b, 12)),
                    )
                    decoded += 1
            elif tname == reflect[List[UInt8]].name():
                var b = r.read_bytes(tag)
                var p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[List[UInt8]]()
                p[unsafe_offset=0] = b^
                decoded += 1
            elif is_tlv_subrecord_field[F]():
                comptime if depth < MAX_TLV_RECURSION_DEPTH:
                    var sub_r = r.read_subrecord(tag)
                    var sub_unk = UnknownFieldBag()
                    var sub_p = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[F]()
                    _ = decode_struct_tlv[F, depth + 1](
                        sub_r.data,
                        sub_p[unsafe_offset=0],
                        sub_unk,
                        reader_version,
                    )
                    if sub_unk.count() > 0:
                        nested_sub_unks.add_raw(tag, CKPT_TYPE_SUBRECORD, sub_unk.encode_bytes())
                    decoded += 1
            else:
                comptime assert (
                    _is_trivial_pod_tlv_type[F]()
                ), "decode_struct_tlv: non-trivial leaf field cannot be raw-copied"
                comptime fsz = size_of[F]()
                var b = r.read_bytes(tag)
                if len(b) == fsz:
                    var raw_ptr = Pointer(to=__struct_field_ref(i, out)).unsafe_bitcast[UInt8]()
                    for k in range(fsz):
                        raw_ptr[unsafe_offset=k] = b[k]
                    decoded += 1
    preserved_unknown = r.extract_unknown_fields()
    if nested_sub_unks.count() > 0:
        preserved_unknown.merge_from(nested_sub_unks)
    return decoded


# ---------------------------------------------------------------------------
# Reflection-Backed `SchemaRegistry` Component TLV Codecs (#023)
# ---------------------------------------------------------------------------

comptime _SchemaCodecEncodeFn = def(Int, Int, Int, UnknownFieldBag, mut List[UInt8]) thin -> Bool
comptime _SchemaCodecDecodeFn = def(List[UInt8], Int, mut UnknownFieldBag, Int) thin -> Int
comptime _SchemaCodecDefaultInitFn = def(Int) thin -> None


def _schema_codec_noop_default_init(_dst_addr: Int):
    pass


def _schema_codec_default_init_trampoline[T: Defaultable & Movable](dst_addr: Int):
    if dst_addr == 0:
        return
    var p = Pointer[T, MutAnyOrigin](unsafe_from_address=dst_addr)
    __get_address_as_uninit_lvalue(p._mlir_value) = T()


def _schema_codec_encode_trampoline[T: AnyType](
    val_addr: Int,
    schema_version: Int,
    min_reader_version: Int,
    extra_unknown: UnknownFieldBag,
    mut out_bytes: List[UInt8],
) -> Bool:
    if val_addr == 0:
        return False
    ref val = Pointer[T, ImmutAnyOrigin](unsafe_from_address=val_addr)[unsafe_offset=0]
    out_bytes = encode_struct_tlv[T](val, schema_version, min_reader_version, extra_unknown)
    return True


def _schema_codec_decode_trampoline[T: AnyType](
    raw: List[UInt8],
    out_val_addr: Int,
    mut preserved_unknown: UnknownFieldBag,
    reader_version: Int,
) -> Int:
    if out_val_addr == 0:
        return -1
    ref out_val = Pointer[T, MutAnyOrigin](unsafe_from_address=out_val_addr)[unsafe_offset=0]
    try:
        return decode_struct_tlv[T](raw, out_val, preserved_unknown, reader_version)
    except:
        return -1


struct SchemaCodecEntry(Copyable, Movable):
    """Registered reflection-backed component TLV codec entry inside `SchemaRegistry` (#023)."""
    var name: String
    var type_hash: UInt64
    var byte_size: Int
    var is_trivial_pod: Bool
    var schema_version: Int
    var min_reader_version: Int
    var type_tree: TypeTreeSchema
    var encode_fn: _SchemaCodecEncodeFn
    var decode_fn: _SchemaCodecDecodeFn
    var has_default_init: Bool
    var default_init_fn: _SchemaCodecDefaultInitFn

    def __init__(
        out self,
        name: String,
        type_hash: UInt64,
        byte_size: Int,
        is_trivial_pod: Bool,
        schema_version: Int,
        min_reader_version: Int,
        var type_tree: TypeTreeSchema,
        encode_fn: _SchemaCodecEncodeFn,
        decode_fn: _SchemaCodecDecodeFn,
        has_default_init: Bool = False,
        default_init_fn: _SchemaCodecDefaultInitFn = _schema_codec_noop_default_init,
    ):
        self.name = name
        self.type_hash = type_hash
        self.byte_size = byte_size
        self.is_trivial_pod = is_trivial_pod
        self.schema_version = schema_version
        self.min_reader_version = min_reader_version
        self.type_tree = type_tree^
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.has_default_init = has_default_init
        self.default_init_fn = default_init_fn

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.type_hash = copy.type_hash
        self.byte_size = copy.byte_size
        self.is_trivial_pod = copy.is_trivial_pod
        self.schema_version = copy.schema_version
        self.min_reader_version = copy.min_reader_version
        self.type_tree = copy.type_tree.copy()
        self.encode_fn = copy.encode_fn
        self.decode_fn = copy.decode_fn
        self.has_default_init = copy.has_default_init
        self.default_init_fn = copy.default_init_fn


struct SchemaRegistry(Copyable, Movable):
    """Registry of automatic reflection-backed TLV component codecs (`encode_struct_tlv[T]` /
    `decode_struct_tlv[T]`) with self-describing `TypeTreeSchema` and lossless
    `UnknownFieldBag` preservation (#023)."""
    var codecs: List[SchemaCodecEntry]
    var _by_name: Dict[String, Int]
    var _by_hash: Dict[UInt64, Int]

    def __init__(out self):
        self.codecs = List[SchemaCodecEntry]()
        self._by_name = Dict[String, Int]()
        self._by_hash = Dict[UInt64, Int]()

    def __init__(out self, *, copy: Self):
        self.codecs = copy.codecs.copy()
        self._by_name = copy._by_name.copy()
        self._by_hash = copy._by_hash.copy()

    def count(self) -> Int:
        return len(self.codecs)

    def has(self, name: String) -> Bool:
        return name in self._by_name

    def has_hash(self, type_hash: UInt64) -> Bool:
        return type_hash in self._by_hash

    def _upsert_entry(mut self, var entry: SchemaCodecEntry) -> Int:
        var resolved_name = entry.name
        var th = entry.type_hash
        var hit = self._by_hash.get(th)
        if hit:
            var idx = hit.value()
            self.codecs[idx] = entry^
            self._by_name[resolved_name] = idx
            return idx
        var name_hit = self._by_name.get(resolved_name)
        if name_hit:
            var idx = name_hit.value()
            self.codecs[idx] = entry^
            self._by_hash[th] = idx
            return idx
        var new_idx = len(self.codecs)
        self.codecs.append(entry^)
        self._by_name[resolved_name] = new_idx
        self._by_hash[th] = new_idx
        return new_idx

    def register[T: AnyType](
        mut self,
        name: String = "",
        schema_version: Int = 1,
        min_reader_version: Int = 1,
    ) -> Int:
        """Registers struct `T` with automatic `encode_struct_tlv[T]` / `decode_struct_tlv[T]` codecs."""
        comptime assert is_tlv_serializable[T](), "SchemaRegistry.register: non-POD container or pointer field is unsupported"
        var resolved_name = name if name.byte_length() > 0 else String(reflect[T].name())
        var th = _schema_comp_hash64_str(resolved_name)
        return self.register_with_hash[T](th, resolved_name, schema_version, min_reader_version)

    def register_with_hash[T: AnyType](
        mut self,
        type_hash: UInt64,
        name: String = "",
        schema_version: Int = 1,
        min_reader_version: Int = 1,
    ) -> Int:
        """Registers struct `T` under an explicit ECS `COMPONENT_ID` hash for `mode_tag == 3` TLV columns."""
        comptime assert is_tlv_serializable[T](), "SchemaRegistry.register_with_hash: non-POD container or pointer field is unsupported"
        comptime is_triv = _is_trivial_pod_tlv_type[T]()
        var resolved_name = name if name.byte_length() > 0 else String(reflect[T].name())
        var tt = reflect_type_tree[T](schema_version, min_reader_version)
        tt.type_name = resolved_name
        var entry = SchemaCodecEntry(
            resolved_name,
            type_hash,
            size_of[T](),
            is_triv,
            schema_version,
            min_reader_version,
            tt^,
            _schema_codec_encode_trampoline[T],
            _schema_codec_decode_trampoline[T],
        )
        return self._upsert_entry(entry^)

    def register_defaultable_with_hash[T: Defaultable & Movable](
        mut self,
        type_hash: UInt64,
        name: String = "",
        schema_version: Int = 1,
        min_reader_version: Int = 1,
    ) -> Int:
        """Registers a `Defaultable` struct `T` under `type_hash`, enabling safe non-trivial default
        construction before TLV decoding during `World.restore_blob` and `.flscnb` load (#023)."""
        comptime assert is_tlv_serializable[T](), "SchemaRegistry.register_defaultable_with_hash: non-POD container or pointer field is unsupported"
        comptime is_triv = _is_trivial_pod_tlv_type[T]()
        var resolved_name = name if name.byte_length() > 0 else String(reflect[T].name())
        var tt = reflect_type_tree[T](schema_version, min_reader_version)
        tt.type_name = resolved_name
        var entry = SchemaCodecEntry(
            resolved_name,
            type_hash,
            size_of[T](),
            is_triv,
            schema_version,
            min_reader_version,
            tt^,
            _schema_codec_encode_trampoline[T],
            _schema_codec_decode_trampoline[T],
            True,
            _schema_codec_default_init_trampoline[T],
        )
        return self._upsert_entry(entry^)

    def type_tree(self, name: String) -> Optional[TypeTreeSchema]:
        var hit = self._by_name.get(name)
        if not hit:
            return None
        return self.codecs[hit.value()].type_tree.copy()

    def type_tree_by_hash(self, type_hash: UInt64) -> Optional[TypeTreeSchema]:
        var hit = self._by_hash.get(type_hash)
        if not hit:
            return None
        return self.codecs[hit.value()].type_tree.copy()

    def schema_name_by_hash(self, type_hash: UInt64) -> String:
        var hit = self._by_hash.get(type_hash)
        if not hit:
            return String()
        return self.codecs[hit.value()].name

    def can_default_init_by_hash(self, type_hash: UInt64) -> Bool:
        var hit = self._by_hash.get(type_hash)
        if not hit:
            return False
        ref codec = self.codecs[hit.value()]
        return codec.has_default_init or codec.is_trivial_pod

    def default_init_by_hash(self, type_hash: UInt64, dst_addr: Int) -> Bool:
        """Initializes an uninitialized component slot at `dst_addr` to its default value before TLV decode."""
        if dst_addr == 0:
            return False
        var hit = self._by_hash.get(type_hash)
        if not hit:
            return False
        ref codec = self.codecs[hit.value()]
        if codec.has_default_init:
            var dfn = codec.default_init_fn
            dfn(dst_addr)
            return True
        if codec.is_trivial_pod:
            var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=dst_addr)
            for k in range(codec.byte_size):
                p[unsafe_offset=k] = 0
            return True
        return False

    def encode_raw_by_hash(
        self,
        type_hash: UInt64,
        val_addr: Int,
        extra_unknown: UnknownFieldBag = UnknownFieldBag(),
    ) raises -> List[UInt8]:
        """Encodes a registered component at `val_addr` by its `COMPONENT_ID` hash."""
        var hit = self._by_hash.get(type_hash)
        if not hit:
            raise Error("SchemaRegistry: unregistered component hash " + String(type_hash))
        ref codec = self.codecs[hit.value()]
        var out = List[UInt8]()
        var enc_fn = codec.encode_fn
        var ok = enc_fn(
            val_addr,
            codec.schema_version,
            codec.min_reader_version,
            extra_unknown,
            out,
        )
        if not ok:
            raise Error("SchemaRegistry: TLV encode failed for '" + codec.name + "'")
        return out^

    def decode_raw_by_hash(
        self,
        type_hash: UInt64,
        raw: List[UInt8],
        out_addr: Int,
        mut preserved_unknown: UnknownFieldBag,
        reader_version: Int = -1,
    ) raises -> Int:
        """Decodes a TLV payload into `out_addr` by its `COMPONENT_ID` hash."""
        var hit = self._by_hash.get(type_hash)
        if not hit:
            raise Error("SchemaRegistry: unregistered component hash " + String(type_hash))
        ref codec = self.codecs[hit.value()]
        var rver = codec.schema_version if reader_version < 0 else reader_version
        var dec_fn = codec.decode_fn
        var decoded = dec_fn(
            raw,
            out_addr,
            preserved_unknown,
            rver,
        )
        if decoded < 0:
            raise Error("SchemaRegistry: TLV decode failed or version incompatible for '" + codec.name + "'")
        return decoded

    def encode_raw(
        self,
        name: String,
        val_addr: Int,
        extra_unknown: UnknownFieldBag = UnknownFieldBag(),
    ) raises -> List[UInt8]:
        """Encodes a registered component at `val_addr` via its reflected TLV codec."""
        var hit = self._by_name.get(name)
        if not hit:
            raise Error("SchemaRegistry: unregistered component '" + name + "'")
        ref codec = self.codecs[hit.value()]
        var out = List[UInt8]()
        var enc_fn = codec.encode_fn
        var ok = enc_fn(
            val_addr,
            codec.schema_version,
            codec.min_reader_version,
            extra_unknown,
            out,
        )
        if not ok:
            raise Error("SchemaRegistry: TLV encode failed for '" + name + "'")
        return out^

    def encode_component[T: AnyType](
        self,
        name: String,
        val: T,
        extra_unknown: UnknownFieldBag = UnknownFieldBag(),
    ) raises -> List[UInt8]:
        """Encodes typed component `val` through its registered `SchemaRegistry` TLV codec."""
        var hit = self._by_name.get(name)
        if not hit:
            raise Error("SchemaRegistry: unregistered component '" + name + "'")
        if self.codecs[hit.value()].byte_size != size_of[T]():
            raise Error("SchemaRegistry: size mismatch encoding '" + name + "'")
        return self.encode_raw(name, Int(Pointer(to=val)), extra_unknown)

    def decode_raw(
        self,
        name: String,
        raw: List[UInt8],
        out_addr: Int,
        mut preserved_unknown: UnknownFieldBag,
        reader_version: Int = -1,
    ) raises -> Int:
        """Decodes a TLV payload into `out_addr` via its reflected codec, preserving unknown fields."""
        var hit = self._by_name.get(name)
        if not hit:
            raise Error("SchemaRegistry: unregistered component '" + name + "'")
        ref codec = self.codecs[hit.value()]
        var rver = codec.schema_version if reader_version < 0 else reader_version
        var dec_fn = codec.decode_fn
        var decoded = dec_fn(
            raw,
            out_addr,
            preserved_unknown,
            rver,
        )
        if decoded < 0:
            raise Error("SchemaRegistry: TLV decode failed or version incompatible for '" + name + "'")
        return decoded

    def decode_component[T: AnyType](
        self,
        name: String,
        raw: List[UInt8],
        mut out: T,
        mut preserved_unknown: UnknownFieldBag,
        reader_version: Int = -1,
    ) raises -> Int:
        """Decodes a TLV payload into typed `out` via its registered `SchemaRegistry` TLV codec."""
        var hit = self._by_name.get(name)
        if not hit:
            raise Error("SchemaRegistry: unregistered component '" + name + "'")
        if self.codecs[hit.value()].byte_size != size_of[T]():
            raise Error("SchemaRegistry: size mismatch decoding '" + name + "'")
        return self.decode_raw(name, raw, Int(Pointer(to=out)), preserved_unknown, reader_version)
