"""LZ4-compressed, 64-bit integrity-hashed binary state checkpoints (`flint.assets.checkpoint`).

Bridges `flint.core.serial` (`BlobWriter` / `BlobReader`) and `flint.core.lz4` (`lz4_pack` /
`lz4_unpack`) with `flint.platform.os` (`write_file_durable` / `read_bytes`) so any Flint
simulation can atomically save and restore bit-exact versioned state snapshots.

v2 adds `CheckpointV2Writer` / `CheckpointV2Reader`: a versioned, tag/field-indexed TLV
container supporting forward- and backward-compatible schema evolution (reordered fields,
gracefully skipped unknown fields, and defaulted missing fields) with atomic durable writes.
"""
from std.collections import Dict, List
from flint.core.lz4 import lz4_pack, lz4_unpack
from flint.core.serial import (
    BlobReader,
    BlobWriter,
    float32_bits,
    float32_from_bits,
    fnv64,
)
from flint.core.detmath import f64_bits, f64_from_bits
from flint.platform.os import read_bytes, write_file_durable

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


def schema_tag[name: StaticString]() -> UInt32:
    """Compile-time FNV-1a 32-bit field tag for zero-cost schema TLV encoding."""
    comptime raw = name.as_bytes()
    var h: UInt64 = 14695981039346656037
    for i in range(len(raw)):
        h ^= UInt64(raw[i])
        h *= 1099511628211
    return UInt32((h ^ (h >> 32)) & 0xFFFFFFFF)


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
        self.fields.append(TypeTreeField(name, ckpt_field_tag(name), type_id, UInt16(max(0, min(65535, version_added)))))

    def add_field_comptime[name: StaticString](mut self, type_id: UInt8, version_added: Int = 1):
        comptime t = schema_tag[name]()
        self.fields.append(TypeTreeField(String(name), t, type_id, UInt16(max(0, min(65535, version_added)))))

    def is_compatible_with_reader(self, reader_version: Int) -> Bool:
        return reader_version >= Int(self.min_reader_version)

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
        var sver = Int(_get_u16_le(raw, off)); off += 2
        var mver = Int(_get_u16_le(raw, off)); off += 2
        var fcnt = Int(_get_u32_le(raw, off)); off += 4
        if fcnt < 0 or fcnt > 65536:
            raise Error("TypeTreeSchema: invalid field count")
        var schema = Self(String(unsafe_from_utf8=tnb), sver, mver)
        for _ in range(fcnt):
            if off + 2 > len(raw):
                raise Error("TypeTreeSchema: truncated field name length")
            var flen = Int(_get_u16_le(raw, off)); off += 2
            if off + flen + 7 > len(raw):
                raise Error("TypeTreeSchema: truncated field metadata")
            var fnb = List[UInt8](capacity=flen)
            for k in range(flen):
                fnb.append(raw[off + k])
            off += flen
            var tag = _get_u32_le(raw, off); off += 4
            var tid = raw[off]; off += 1
            var vadd = _get_u16_le(raw, off); off += 2
            schema.fields.append(TypeTreeField(String(unsafe_from_utf8=fnb), tag, tid, vadd))
        return schema^


@fieldwise_init
struct UnknownFieldEntry(Copyable, Movable):
    """Raw preserved TLV record for lossless round-tripping across older/newer engine builds."""
    var tag: UInt32
    var type_id: UInt8
    var payload: List[UInt8]


struct UnknownFieldBag(Copyable, Movable):
    """Stores unread/unknown TLV fields captured from a `CheckpointV2Reader` for lossless re-serialization."""
    var entries: List[UnknownFieldEntry]

    def __init__(out self):
        self.entries = List[UnknownFieldEntry]()

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()

    def count(self) -> Int:
        return len(self.entries)

    def clear(mut self):
        self.entries.clear()

    def write_to(self, mut writer: CheckpointV2Writer):
        """Re-emits every preserved unknown TLV entry verbatim into `writer`."""
        for i in range(len(self.entries)):
            ref e = self.entries[i]
            writer._begin_field(e.tag, e.type_id, len(e.payload))
            for k in range(len(e.payload)):
                writer.body.append(e.payload[k])


# ---------------------------------------------------------------------------
# Checkpoint v1 (positional BlobWriter/BlobReader + atomic durable LZ4 write)
# ---------------------------------------------------------------------------

def pack_checkpoint_lz4(writer: BlobWriter) -> List[UInt8]:
    """Compresses `writer.data` into a framed LZ4 block with magic + 64-bit raw hash."""
    return lz4_pack(writer.data)


def unpack_checkpoint_lz4(packed: List[UInt8]) raises -> BlobReader:
    """Verifies magic, size bounds, and 64-bit hash of `packed` and returns a `BlobReader`."""
    var raw = lz4_unpack(packed)
    if len(raw) == 0:
        raise Error("corrupt or unreadable LZ4 checkpoint frame")
    return BlobReader(raw^)


def save_checkpoint_lz4(path: String, writer: BlobWriter, sync: Bool = True) -> Bool:
    """Packs `writer` with LZ4 + integrity hash and writes atomically via temp-file + `fsync` + `rename`."""
    if len(writer.data) == 0:
        return False
    var packed = lz4_pack(writer.data)
    return write_file_durable(path, packed, sync=sync)


def load_checkpoint_lz4(path: String) raises -> BlobReader:
    """Reads `path`, verifies the LZ4 frame & 64-bit hash, and returns a `BlobReader`."""
    var packed = read_bytes(path)
    if len(packed) == 0:
        raise Error("checkpoint file missing or empty: " + path)
    return unpack_checkpoint_lz4(packed)


# ---------------------------------------------------------------------------
# Checkpoint v2 (versioned, tag/field-indexed schema-tolerant TLV checkpoints)
# ---------------------------------------------------------------------------

def ckpt_field_tag(name: String) -> UInt32:
    """Derives a deterministic 32-bit field tag from a human-readable field name."""
    var raw = name.as_bytes()
    var h: UInt64 = 14695981039346656037
    for i in range(len(raw)):
        h ^= UInt64(raw[i])
        h *= 1099511628211
    return UInt32((h ^ (h >> 32)) & 0xFFFFFFFF)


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


struct CheckpointV2Writer(Copyable, Movable):
    """Schema-tolerant tag-indexed binary checkpoint writer.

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

    def write_subrecord(mut self, tag: UInt32, sub: CheckpointV2Writer):
        var encoded = sub.finish()
        self._begin_field(tag, CKPT_TYPE_SUBRECORD, len(encoded))
        for i in range(len(encoded)):
            self.body.append(encoded[i])

    def write_type_tree(mut self, schema: TypeTreeSchema):
        """Embeds a self-describing `TypeTreeSchema` TLV record inside this checkpoint."""
        var enc = schema.encode()
        self._begin_field(CKPT_TAG_TYPETREE, CKPT_TYPE_TYPETREE, len(enc))
        for i in range(len(enc)):
            self.body.append(enc[i])

    def write_unknown_bag(mut self, bag: UnknownFieldBag):
        """Re-emits all preserved unknown TLV fields from `bag` for lossless round-tripping."""
        bag.write_to(self)

    def finish(self) -> List[UInt8]:
        """Serializes the complete self-describing Checkpoint v2 frame."""
        var out = List[UInt8](capacity=CKPT_V2_HEADER_BYTES + len(self.body))
        _put_u32_le(out, CKPT_V2_MAGIC)
        _put_u16_le(out, CKPT_V2_FORMAT_VERSION)
        _put_u16_le(out, self.schema_version)
        _put_u32_le(out, UInt32(self.field_count))
        for i in range(len(self.body)):
            out.append(self.body[i])
        return out^


@fieldwise_init
struct _CkptFieldSpan(Copyable, ImplicitlyCopyable, Movable):
    var tag: UInt32
    var type_id: UInt8
    var offset: Int
    var length: Int


struct CheckpointV2Reader(Copyable, Movable):
    """Schema-tolerant tag-indexed binary checkpoint reader.

    Indexes all TLV fields on construction so callers can read fields in any order,
    default missing fields when loading older checkpoints, and gracefully skip unknown
    fields written by newer engine builds.
    """
    var format_version: Int
    var schema_version: Int
    var data: List[UInt8]
    var _fields: List[_CkptFieldSpan]
    var _tag_index: Dict[UInt32, Int]
    var _read_mask: List[Bool]

    def __init__(out self, var raw: List[UInt8]) raises:
        if len(raw) < CKPT_V2_HEADER_BYTES:
            raise Error("CheckpointV2: truncated header")
        var magic = _get_u32_le(raw, 0)
        if magic != CKPT_V2_MAGIC:
            raise Error("CheckpointV2: bad magic")
        var fmt_ver = Int(_get_u16_le(raw, 4))
        if fmt_ver != Int(CKPT_V2_FORMAT_VERSION):
            raise Error("CheckpointV2: unsupported format version " + String(fmt_ver))
        var schema_ver = Int(_get_u16_le(raw, 6))
        var count = Int(_get_u32_le(raw, 8))
        if count < 0 or count > CKPT_V2_MAX_FIELDS:
            raise Error("CheckpointV2: field count out of bounds")
        var fields = List[_CkptFieldSpan](capacity=min(count, 1024))
        var tag_index = Dict[UInt32, Int]()
        var off = CKPT_V2_HEADER_BYTES
        var total = len(raw)
        for i in range(count):
            if off + 9 > total:
                raise Error("CheckpointV2: truncated field header at index " + String(i))
            var tag = _get_u32_le(raw, off)
            var type_id = raw[off + 4]
            var flen = Int(_get_u32_le(raw, off + 5))
            off += 9
            if flen < 0 or off + flen > total:
                raise Error("CheckpointV2: field payload out of bounds for tag " + String(tag))
            var slot = len(fields)
            fields.append(_CkptFieldSpan(tag, type_id, off, flen))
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
        """Counts fields present in the checkpoint that the reader skipped (unknown/newer fields)."""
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

    def read_subrecord(mut self, tag: UInt32) raises -> CheckpointV2Reader:
        var slot = self._lookup(tag, CKPT_TYPE_SUBRECORD)
        if slot < 0:
            raise Error("CheckpointV2: missing subrecord tag " + String(tag))
        var off = self._fields[slot].offset
        var flen = self._fields[slot].length
        var sub = List[UInt8](capacity=flen)
        for i in range(flen):
            sub.append(self.data[off + i])
        return CheckpointV2Reader(sub^)

    def read_type_tree(mut self) raises -> TypeTreeSchema:
        """Decodes the embedded `TypeTreeSchema` record if present."""
        var slot = self._lookup(CKPT_TAG_TYPETREE, CKPT_TYPE_TYPETREE)
        if slot < 0:
            raise Error("CheckpointV2: no embedded TypeTreeSchema")
        var off = self._fields[slot].offset
        var flen = self._fields[slot].length
        var raw = List[UInt8](capacity=flen)
        for i in range(flen):
            raw.append(self.data[off + i])
        return TypeTreeSchema.decode(raw)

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


def pack_checkpoint_v2_lz4(writer: CheckpointV2Writer) -> List[UInt8]:
    """Compresses a Checkpoint v2 frame with LZ4 + 64-bit integrity hash."""
    return lz4_pack(writer.finish())


def unpack_checkpoint_v2_lz4(packed: List[UInt8]) raises -> CheckpointV2Reader:
    """Verifies LZ4 + 64-bit hash and indexes all Checkpoint v2 TLV fields."""
    var raw = lz4_unpack(packed)
    if len(raw) == 0:
        raise Error("corrupt or unreadable LZ4 CheckpointV2 frame")
    return CheckpointV2Reader(raw^)


def save_checkpoint_v2_lz4(path: String, writer: CheckpointV2Writer, sync: Bool = True) -> Bool:
    """Packs `writer` with LZ4 + integrity hash and writes atomically via temp-file + `fsync` + `rename`."""
    var packed = pack_checkpoint_v2_lz4(writer)
    if len(packed) == 0:
        return False
    return write_file_durable(path, packed, sync=sync)


def load_checkpoint_v2_lz4(path: String) raises -> CheckpointV2Reader:
    """Reads `path`, verifies LZ4 + hash, and returns a schema-tolerant `CheckpointV2Reader`."""
    var packed = read_bytes(path)
    if len(packed) == 0:
        raise Error("CheckpointV2 file missing or empty: " + path)
    return unpack_checkpoint_v2_lz4(packed)
