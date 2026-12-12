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
from flint.core.detmath import f64_bits, f64_from_bits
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
