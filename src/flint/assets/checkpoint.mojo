"""LZ4-compressed, 64-bit integrity-hashed binary state checkpoints (`flint.assets.checkpoint`).

Bridges `flint.core.serial` (`BlobWriter` / `BlobReader`), `flint.core.schema`
(`TypeTreeSchema` / `UnknownFieldBag` / `SchemaTlvWriter` / `SchemaTlvReader`), and
`flint.core.lz4` (`lz4_pack` / `lz4_unpack`) with `flint.platform.os`
(`write_file_durable` / `read_bytes`) so any Flint simulation can atomically save and
restore bit-exact versioned state snapshots.

v2 re-exports `CheckpointV2Writer` / `CheckpointV2Reader` (backed by `flint.core.schema`):
a versioned, tag/field-indexed TLV container supporting forward- and backward-compatible
schema evolution (reordered fields, gracefully skipped unknown fields, and defaulted
missing fields) with atomic durable writes.
"""
from std.collections import List
from flint.core.lz4 import lz4_pack, lz4_unpack
from flint.core.schema import (
    CKPT_TAG_TYPETREE,
    CKPT_TYPE_BOOL,
    CKPT_TYPE_BYTES,
    CKPT_TYPE_F32,
    CKPT_TYPE_F64,
    CKPT_TYPE_I64,
    CKPT_TYPE_STRING,
    CKPT_TYPE_SUBRECORD,
    CKPT_TYPE_TYPETREE,
    CKPT_TYPE_U64,
    CKPT_V2_FORMAT_VERSION,
    CKPT_V2_HEADER_BYTES,
    CKPT_V2_MAGIC,
    CKPT_V2_MAX_FIELDS,
    SchemaTlvReader,
    SchemaTlvWriter,
    TypeTreeField,
    TypeTreeSchema,
    UnknownFieldBag,
    UnknownFieldEntry,
    schema_field_tag,
    schema_tag,
)
from flint.core.serial import BlobReader, BlobWriter
from flint.platform.os import read_bytes, write_file_durable

comptime CheckpointV2Writer = SchemaTlvWriter
comptime CheckpointV2Reader = SchemaTlvReader


def ckpt_field_tag(name: String) -> UInt32:
    """Derives a deterministic 32-bit field tag from a human-readable field name."""
    return schema_field_tag(name)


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
# Checkpoint v2 (LZ4-framed SchemaTlvWriter / SchemaTlvReader)
# ---------------------------------------------------------------------------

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
