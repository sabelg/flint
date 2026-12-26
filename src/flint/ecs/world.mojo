"""Flint v5 Hybrid ECS v2 (`flint.ecs.world`).

Provides:
- `comp_hash64(StaticString) -> UInt64`: deterministic compile-time/runtime component hash
- `Entity(index: UInt32, generation: UInt32)`: 64-bit generational entity handle (unbounded archetypes)
- `trait Component(Copyable, Movable, Deinitable)`: `COMPONENT_ID`, `STORAGE_MODE` (`STORAGE_TABLE` / `STORAGE_SPARSE`)
- `ComponentBitSet` (`BitSet256` alias): hybrid inline-256 + dynamic overflow component signature set for O(1) archetype queries & schedule conflict analysis
- `ArchetypeChunk`: 64-byte aligned, 8-SIMD-lane-multiple columnar storage with per-8-row `changed_ticks`
- `ArchetypeGraph`: cached `add_edges` / `remove_edges` for O(1) `insert[C]` / `remove[C]` transitions
- `SparseSet`: paged sparse-set storage for `STORAGE_SPARSE` tags and volatile components
- `ParallelCommands`: per-worker lock-free (`MAX_WORKERS + 1` lanes) command buffers with provisional
  `Entity` remapping and deterministic `detsort` `(order_key / lane_id, seq)` playback
- `Events[T]`: double-buffered 2-frame event channel (`send`, `swap_buffers`, `read_since`)
- `World`: full ECS runtime with lifetime-safe `par_for_each1` / `par_for_each2` over `JobPool`
  and `<0.2 ms` portable binary `snapshot_blob` / `restore_blob` / `state_checksum`.
"""
from std.atomic import Atomic, Ordering
from std.collections import Dict, List
from std.ffi import external_call, _Global
from std.sys import size_of, align_of
from std.sys.info import CompilationTarget
from flint.core.detsort import stable_order, mix64
from flint.core.ecs import EntityHandle, ECB_PROV_GEN, run_parallel_ctx
from flint.core.jobs import JobPool, MAX_WORKERS
from flint.core.memory import MemCharge, MEM_ENTITIES
from flint.core.schema import (
    CKPT_TYPE_BYTES,
    CKPT_TYPE_I64,
    CKPT_V2_MAGIC,
    EntityComponentUnknownMap,
    SchemaRegistry,
    SchemaTlvReader,
    SchemaTlvWriter,
    TypeTreeSchema,
    UnknownFieldBag,
    schema_tag,
)
from flint.core.serial import BlobWriter, BlobReader, fourcc, fast_hash64


from flint.core.resource import Resource

comptime MAX_COMPONENTS: Int = 65536  # Soft legacy export; World imposes no fixed component limit
comptime _INITIAL_COMP_HASH_CAP: Int = 512
comptime WORLD_COL_MODE_RAW: UInt8 = 0
comptime WORLD_COL_MODE_CUSTOM: UInt8 = 1
comptime WORLD_COL_MODE_TLV: UInt8 = 3

comptime STORAGE_TABLE: Int = 0
comptime STORAGE_SPARSE: Int = 1

comptime CHUNK_ALIGN: Int = 64
comptime SIMD_LANES: Int = 8
comptime DEFAULT_CHUNK_ROWS: Int = 64

comptime SPARSE_PAGE_BITS: Int = 10
comptime SPARSE_PAGE_SIZE: Int = 1 << SPARSE_PAGE_BITS
comptime SPARSE_PAGE_MASK: Int = SPARSE_PAGE_SIZE - 1

comptime INVALID_ENTITY_INDEX: UInt32 = 0xFFFFFFFF
comptime PROVISIONAL_GEN_BIT: UInt32 = 0x80000000
comptime MAX_LIVE_GENERATION: UInt32 = 0x7FFFFFFE

comptime MAX_COMMAND_LANES: Int = MAX_WORKERS + 1

comptime CMD_SPAWN: UInt8 = 1
comptime CMD_DESPAWN: UInt8 = 2
comptime CMD_INSERT: UInt8 = 3
comptime CMD_REMOVE: UInt8 = 4

# Removal-event buffers rotate automatically past this many entries, so a World that never calls
# `update_removal_events()` (no EngineApp) stays bounded.
comptime REMOVAL_EVENT_SOFT_CAP: Int = 65536

comptime DespawnHookFn = def(Int, Entity) thin -> None
"""Called as `hook(world_addr, entity)` at the start of `World.despawn`, while `entity` is still alive."""

comptime ComponentHookFn = def(Int, Entity, Int) thin -> None
"""Called as `hook(world_addr, entity, comp_type_id)` on component addition (`on_add`), replacement (`on_replace`), or removal (`on_remove`)."""

comptime EntityRefRemapFn = def(Int, Int) thin -> None
"""Called as `remap_fn(payload_addr, resolver_ctx_addr)` during `World.flush_commands` so component payloads holding provisional `Entity` handles can remap them via `remap_provisional_entity`."""


@always_inline
def remap_provisional_entity(resolver_ctx_addr: Int, ent: Entity) -> Entity:
    """Resolves a provisional `Entity` handle inside an `EntityRefRemapFn` callback during `World.flush_commands`.
    Non-provisional entities are returned unchanged."""
    if not ent.is_provisional() or resolver_ctx_addr == 0:
        return ent
    ref prov_remap = Pointer[List[List[Entity]], ImmutAnyOrigin](
        unsafe_from_address=resolver_ctx_addr
    )[unsafe_offset=0]
    var l = ent.provisional_lane()
    var idx = Int(ent.index)
    if l >= 0 and l < len(prov_remap) and idx >= 0 and idx < len(prov_remap[l]):
        var resolved = prov_remap[l][idx]
        if resolved.valid():
            return resolved
    return ent


@fieldwise_init
struct RelationEdge(Copyable, ImplicitlyCopyable, Movable):
    """Lightweight ECS `(source, relation_id, target)` pair edge with optional cascade-despawn."""
    var source: Entity
    var relation_id: UInt64
    var target: Entity
    var cascade_despawn: Bool
    var alive: Bool

comptime WORLD_BLOB_TAG: UInt32 = 0x32534345  # "ECS2"
comptime WORLD_BLOB_VERSION: Int = 4  # v4: persists live ECS `(source, relation_id, target)` relation edges

# Dynamic process-local ECS runtime page (64x64B per-worker implicit order table)
comptime _ECS_RT_CTRL_KEY: StaticString = "FLINT_ECS_RT_CTRL"
comptime _ECS_RUNTIME_BYTES: Int = 8192
comptime _ECS_RUNTIME_MAGIC: Int = 0x31534345544E4C46  # "FLNTECS1"
comptime _RT_MAGIC_OFF: Int = 0
comptime _RT_PID_OFF: Int = 8
comptime _RT_WORKER_ORDER_OFF: Int = 256  # 64 slots * 64-byte cache line = 4096 B
comptime _WORKER_ORDER_SLOTS: Int = 64


def comp_hash64(name: StaticString) -> UInt64:
    """Deterministic 64-bit FNV-1a + SplitMix64 component identifier hash (never 0)."""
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


def comp_hash64_str(name: String) -> UInt64:
    """Runtime `String` equivalent of `comp_hash64` (identical FNV-1a + SplitMix64 hash)."""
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
def _next_entity_gen(gen: UInt32) -> UInt32:
    if gen >= MAX_LIVE_GENERATION or gen == 0:
        return 1
    return gen + 1


@fieldwise_init
struct Entity(Copyable, ImplicitlyCopyable, Movable, Equatable):
    """64-bit generational entity handle decoupled from archetype ID."""
    var index: UInt32
    var generation: UInt32

    def __init__(out self):
        self.index = INVALID_ENTITY_INDEX
        self.generation = 0

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.index == other.index and self.generation == other.generation

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    @always_inline
    def valid(self) -> Bool:
        return self.index != INVALID_ENTITY_INDEX and self.generation != 0

    @always_inline
    def is_null(self) -> Bool:
        return self.index == INVALID_ENTITY_INDEX or self.generation == 0

    @always_inline
    def is_provisional(self) -> Bool:
        return self.index != INVALID_ENTITY_INDEX and (self.generation & PROVISIONAL_GEN_BIT) != 0

    @always_inline
    def provisional_lane(self) -> Int:
        return Int(self.generation & ~PROVISIONAL_GEN_BIT)

    @always_inline
    def to_bits(self) -> UInt64:
        return (UInt64(self.generation) << 32) | UInt64(self.index)

    @staticmethod
    @always_inline
    def from_bits(bits: UInt64) -> Self:
        return Self(UInt32(bits & 0xFFFFFFFF), UInt32(bits >> 32))

    @always_inline
    def to_entity_handle(self, archetype_hint: Int = 0) -> EntityHandle:
        """Losslessly converts `flint.ecs.Entity` into `flint.core.ecs.EntityHandle`."""
        if not self.valid():
            return EntityHandle()
        if self.is_provisional():
            var arch_p = archetype_hint if archetype_hint > 0 else (self.provisional_lane() + 1)
            return EntityHandle(arch_p, Int(self.index), ECB_PROV_GEN)
        var arch = archetype_hint if archetype_hint > 0 else 1
        return EntityHandle(arch, Int(self.index), self.generation - 1)

    @staticmethod
    @always_inline
    def from_entity_handle(handle: EntityHandle) -> Self:
        """Losslessly converts `flint.core.ecs.EntityHandle` into `flint.ecs.Entity`."""
        if not handle.valid():
            return Self()
        if handle.generation == ECB_PROV_GEN:
            var lane = max(0, handle.archetype - 1)
            return Self(UInt32(handle.row), PROVISIONAL_GEN_BIT | UInt32(lane))
        return Self(UInt32(handle.row), handle.generation + 1)


comptime NULL_ENTITY: Entity = Entity()


trait Component(Copyable, Movable, Deinitable):
    """Trait implemented by all Flint v5 ECS components."""
    comptime COMPONENT_ID: UInt64
    comptime STORAGE_MODE: Int


@always_inline
def _ctz64(val: UInt64) -> Int:
    if val == 0:
        return 64
    var v = val
    var n = 0
    if (v & 0xFFFFFFFF) == 0:
        n += 32
        v >>= 32
    if (v & 0xFFFF) == 0:
        n += 16
        v >>= 16
    if (v & 0xFF) == 0:
        n += 8
        v >>= 8
    if (v & 0xF) == 0:
        n += 4
        v >>= 4
    if (v & 0x3) == 0:
        n += 2
        v >>= 2
    if (v & 0x1) == 0:
        n += 1
    return n


@always_inline
def _popcnt64(val: UInt64) -> Int:
    var x = val
    x = x - ((x >> 1) & UInt64(0x5555555555555555))
    x = (x & UInt64(0x3333333333333333)) + ((x >> 2) & UInt64(0x3333333333333333))
    x = (x + (x >> 4)) & UInt64(0x0F0F0F0F0F0F0F0F)
    return Int((x * UInt64(0x0101010101010101)) >> 56)


struct ComponentBitSet(Copyable, Movable, Equatable):
    """Hybrid inline-256 + dynamic overflow bitset for unbounded component signatures and schedule conflicts."""
    var w0: UInt64
    var w1: UInt64
    var w2: UInt64
    var w3: UInt64
    var overflow: List[UInt64]

    def __init__(out self):
        self.w0 = 0
        self.w1 = 0
        self.w2 = 0
        self.w3 = 0
        self.overflow = List[UInt64]()

    def __init__(out self, w0: UInt64, w1: UInt64, w2: UInt64, w3: UInt64):
        self.w0 = w0
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.overflow = List[UInt64]()

    def __init__(out self, *, copy: Self):
        self.w0 = copy.w0
        self.w1 = copy.w1
        self.w2 = copy.w2
        self.w3 = copy.w3
        self.overflow = copy.overflow.copy()

    @always_inline
    def _trim(mut self):
        while len(self.overflow) > 0 and self.overflow[len(self.overflow) - 1] == 0:
            _ = self.overflow.pop()

    @always_inline
    def trimmed_word_count(self) -> Int:
        var n = len(self.overflow)
        while n > 0:
            if self.overflow[n - 1] != 0:
                return 4 + n
            n -= 1
        if self.w3 != 0:
            return 4
        if self.w2 != 0:
            return 3
        if self.w1 != 0:
            return 2
        if self.w0 != 0:
            return 1
        return 0

    @always_inline
    def word_at(self, idx: Int) -> UInt64:
        if idx == 0:
            return self.w0
        if idx == 1:
            return self.w1
        if idx == 2:
            return self.w2
        if idx == 3:
            return self.w3
        var ov = idx - 4
        if ov >= 0 and ov < len(self.overflow):
            return self.overflow[ov]
        return 0

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        if (
            self.w0 != other.w0
            or self.w1 != other.w1
            or self.w2 != other.w2
            or self.w3 != other.w3
        ):
            return False
        var max_ov = max(len(self.overflow), len(other.overflow))
        for i in range(max_ov):
            var a = self.overflow[i] if i < len(self.overflow) else UInt64(0)
            var b = other.overflow[i] if i < len(other.overflow) else UInt64(0)
            if a != b:
                return False
        return True

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    @always_inline
    def is_empty(self) -> Bool:
        if (self.w0 | self.w1 | self.w2 | self.w3) != 0:
            return False
        for i in range(len(self.overflow)):
            if self.overflow[i] != 0:
                return False
        return True

    @always_inline
    def set(mut self, bit: Int):
        if bit < 0:
            return
        var word = bit >> 6
        var shift = UInt64(bit & 63)
        var mask = UInt64(1) << shift
        if word == 0:
            self.w0 |= mask
        elif word == 1:
            self.w1 |= mask
        elif word == 2:
            self.w2 |= mask
        elif word == 3:
            self.w3 |= mask
        else:
            var ov = word - 4
            while len(self.overflow) <= ov:
                self.overflow.append(0)
            self.overflow[ov] |= mask

    @always_inline
    def clear(mut self, bit: Int):
        if bit < 0:
            return
        var word = bit >> 6
        var shift = UInt64(bit & 63)
        var mask = ~(UInt64(1) << shift)
        if word == 0:
            self.w0 &= mask
        elif word == 1:
            self.w1 &= mask
        elif word == 2:
            self.w2 &= mask
        elif word == 3:
            self.w3 &= mask
        else:
            var ov = word - 4
            if ov < len(self.overflow):
                self.overflow[ov] &= mask
                self._trim()

    @always_inline
    def clear_all(mut self):
        self.w0 = 0
        self.w1 = 0
        self.w2 = 0
        self.w3 = 0
        self.overflow.clear()

    @always_inline
    def test(self, bit: Int) -> Bool:
        if bit < 0:
            return False
        var word = bit >> 6
        var shift = UInt64(bit & 63)
        if word == 0:
            return ((self.w0 >> shift) & 1) != 0
        if word == 1:
            return ((self.w1 >> shift) & 1) != 0
        if word == 2:
            return ((self.w2 >> shift) & 1) != 0
        if word == 3:
            return ((self.w3 >> shift) & 1) != 0
        var ov = word - 4
        if ov < len(self.overflow):
            return ((self.overflow[ov] >> shift) & 1) != 0
        return False

    @always_inline
    def has(self, bit: Int) -> Bool:
        return self.test(bit)

    @always_inline
    def with_bit(self, bit: Int) -> Self:
        var out = self.copy()
        out.set(bit)
        return out^

    @always_inline
    def without_bit(self, bit: Int) -> Self:
        var out = self.copy()
        out.clear(bit)
        return out^

    @always_inline
    def union(self, other: Self) -> Self:
        var out = Self(
            self.w0 | other.w0,
            self.w1 | other.w1,
            self.w2 | other.w2,
            self.w3 | other.w3,
        )
        var max_ov = max(len(self.overflow), len(other.overflow))
        if max_ov > 0:
            out.overflow = List[UInt64](capacity=max_ov)
            for i in range(max_ov):
                var a = self.overflow[i] if i < len(self.overflow) else UInt64(0)
                var b = other.overflow[i] if i < len(other.overflow) else UInt64(0)
                out.overflow.append(a | b)
            out._trim()
        return out^

    @always_inline
    def intersection(self, other: Self) -> Self:
        var out = Self(
            self.w0 & other.w0,
            self.w1 & other.w1,
            self.w2 & other.w2,
            self.w3 & other.w3,
        )
        var min_ov = min(len(self.overflow), len(other.overflow))
        if min_ov > 0:
            out.overflow = List[UInt64](capacity=min_ov)
            for i in range(min_ov):
                out.overflow.append(self.overflow[i] & other.overflow[i])
            out._trim()
        return out^

    @always_inline
    def without(self, other: Self) -> Self:
        var out = Self(
            self.w0 & ~other.w0,
            self.w1 & ~other.w1,
            self.w2 & ~other.w2,
            self.w3 & ~other.w3,
        )
        var n_ov = len(self.overflow)
        if n_ov > 0:
            out.overflow = List[UInt64](capacity=n_ov)
            for i in range(n_ov):
                var b = other.overflow[i] if i < len(other.overflow) else UInt64(0)
                out.overflow.append(self.overflow[i] & ~b)
            out._trim()
        return out^

    @always_inline
    def __or__(self, other: Self) -> Self:
        return self.union(other)

    @always_inline
    def __and__(self, other: Self) -> Self:
        return self.intersection(other)

    @always_inline
    def contains_all(self, required: Self) -> Bool:
        if (
            (self.w0 & required.w0) != required.w0
            or (self.w1 & required.w1) != required.w1
            or (self.w2 & required.w2) != required.w2
            or (self.w3 & required.w3) != required.w3
        ):
            return False
        for i in range(len(required.overflow)):
            var rw = required.overflow[i]
            if rw != 0:
                var sw = self.overflow[i] if i < len(self.overflow) else UInt64(0)
                if (sw & rw) != rw:
                    return False
        return True

    @always_inline
    def intersects(self, other: Self) -> Bool:
        if (
            (self.w0 & other.w0)
            | (self.w1 & other.w1)
            | (self.w2 & other.w2)
            | (self.w3 & other.w3)
        ) != 0:
            return True
        var min_ov = min(len(self.overflow), len(other.overflow))
        for i in range(min_ov):
            if (self.overflow[i] & other.overflow[i]) != 0:
                return True
        return False

    def popcount(self) -> Int:
        var cnt = _popcnt64(self.w0) + _popcnt64(self.w1) + _popcnt64(self.w2) + _popcnt64(self.w3)
        for i in range(len(self.overflow)):
            cnt += _popcnt64(self.overflow[i])
        return cnt

    def first_set(self) -> Int:
        if self.w0 != 0:
            return _ctz64(self.w0)
        if self.w1 != 0:
            return 64 + _ctz64(self.w1)
        if self.w2 != 0:
            return 128 + _ctz64(self.w2)
        if self.w3 != 0:
            return 192 + _ctz64(self.w3)
        for i in range(len(self.overflow)):
            if self.overflow[i] != 0:
                return (4 + i) * 64 + _ctz64(self.overflow[i])
        return -1

    def hash64(self) -> UInt64:
        var h = mix64(self.w0 ^ UInt64(0x9E3779B97F4A7C15))
        h = mix64(h ^ self.w1)
        h = mix64(h ^ self.w2)
        h = mix64(h ^ self.w3)
        var wc = self.trimmed_word_count()
        for i in range(4, wc):
            h = mix64(h ^ self.word_at(i))
        return h


comptime BitSet256 = ComponentBitSet


# ---------------------------------------------------------------------------
# Type-erased component lifecycle & dynamic per-worker implicit order
# ---------------------------------------------------------------------------

comptime _DropFn = def(Int) thin -> None
comptime _CopyInitFn = def(Int, Int) thin -> None
comptime _MoveInitFn = def(Int, Int) thin -> None
comptime _BinWriteFn = def(Int, Int) thin -> None
comptime _BinReadFn = def(Int, Int) thin -> Bool


def _raw_emplace[T: Movable](addr: Int, var val: T):
    var p = Pointer[T, MutAnyOrigin](unsafe_from_address=addr)
    __get_address_as_uninit_lvalue(p._mlir_value) = val^


def _raw_copy_init[T: Copyable](dst_addr: Int, src_addr: Int):
    """Initializes uninitialized `dst_addr` as a copy of live `src_addr`."""
    var src = Pointer[T, ImmutAnyOrigin](unsafe_from_address=src_addr)
    var dst = Pointer[T, MutAnyOrigin](unsafe_from_address=dst_addr)
    __get_address_as_uninit_lvalue(dst._mlir_value) = src[unsafe_offset=0].copy()


def _raw_move_init[T: Movable](dst_addr: Int, src_addr: Int):
    """Relocates live `src_addr` into uninitialized `dst_addr` without running `T.__deinit__`."""
    var src = Pointer[T, MutAnyOrigin](unsafe_from_address=src_addr)
    var dst = Pointer[T, MutAnyOrigin](unsafe_from_address=dst_addr)
    var moved_val = __get_address_as_owned_value(src._mlir_value)
    __get_address_as_uninit_lvalue(dst._mlir_value) = moved_val^


def _raw_destroy[T: Movable & Deinitable](addr: Int):
    """Runs `T.__deinit__` in-place on live `addr`."""
    var p = Pointer[T, MutAnyOrigin](unsafe_from_address=addr)
    var owned = __get_address_as_owned_value(p._mlir_value)
    _ = owned^


def _noop_drop(_addr: Int):
    pass


def _noop_copy_init(_dst: Int, _src: Int):
    pass


def _noop_move_init(_dst: Int, _src: Int):
    pass


def _noop_bin_write(_c: Int, _w: Int):
    pass


def _noop_bin_read(_c: Int, _r: Int) -> Bool:
    return True


def _noop_cmd_apply(_w: Int, _e: Entity, _p: Int):
    pass


@fieldwise_init
struct ComponentInfo(Copyable, ImplicitlyCopyable, Movable):
    """Metadata and type-erased lifecycle hooks for a registered component type."""
    var type_id: Int
    var component_hash: UInt64
    var byte_size: Int
    var alignment: Int
    var storage_mode: Int
    var is_trivial_pod: Bool
    var copy_init_fn: _CopyInitFn
    var move_init_fn: _MoveInitFn
    var destroy_fn: _DropFn
    var has_custom_bin: Bool
    var bin_write_fn: _BinWriteFn
    var bin_read_fn: _BinReadFn

    @always_inline
    def drop_at(self, addr: Int):
        if self.byte_size > 0 and not self.is_trivial_pod and addr != 0:
            var dfn = self.destroy_fn
            dfn(addr)

    @always_inline
    def copy_at(self, dst_addr: Int, src_addr: Int):
        if self.byte_size > 0 and dst_addr != 0 and src_addr != 0:
            if self.is_trivial_pod:
                _ = external_call["memcpy", Int](dst_addr, src_addr, self.byte_size)
            else:
                var cfn = self.copy_init_fn
                cfn(dst_addr, src_addr)

    @always_inline
    def move_at(self, dst_addr: Int, src_addr: Int):
        if self.byte_size > 0 and dst_addr != 0 and src_addr != 0:
            if self.is_trivial_pod:
                _ = external_call["memcpy", Int](dst_addr, src_addr, self.byte_size)
            else:
                var mfn = self.move_init_fn
                mfn(dst_addr, src_addr)

    @always_inline
    def write_custom_bin(self, comp_addr: Int, writer_addr: Int):
        self.bin_write_fn(comp_addr, writer_addr)

    @always_inline
    def read_custom_bin(self, comp_addr: Int, reader_addr: Int) -> Bool:
        return self.bin_read_fn(comp_addr, reader_addr)


# Process-immortal lock-free ECS runtime control block (64B aligned):
#   slot 0 (offset 0): active_base (0 = shut down, 1 = installing, >1 = published base)
#   slot 1 (offset 8): backing_blk (_ECS_RUNTIME_BYTES, allocated once and retained)
# Never freed during shutdown or process teardown so worker threads and late destructors
# never hit a use-after-free. Reset cleanly on fork() via pthread_atfork.

def _ecs_rt_on_child_fork() abi("C"):
    var ctrl = _ecs_rt_ctrl_addr()
    if ctrl == 0:
        return
    var active_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)
    active_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(0))


def _init_ecs_rt_ctrl() -> Int:
    var ctrl = external_call["aligned_alloc", Int](Int(64), Int(64))
    if ctrl == 0:
        return 0
    var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=ctrl)
    for i in range(8):
        p[unsafe_offset=i] = 0
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        _ = external_call["pthread_atfork", Int32](Int(0), Int(0), _ecs_rt_on_child_fork)
    return ctrl


comptime _ECS_RT_GLOBAL = _Global["FLINT_ECS_RT_CTRL", _init_ecs_rt_ctrl]


@always_inline
def _ecs_rt_ctrl_addr() -> Int:
    var slot = external_call["KGEN_CompilerRT_GetGlobalOrNull", Int](
        Int(_ECS_RT_CTRL_KEY.unsafe_ptr()), _ECS_RT_CTRL_KEY.byte_length()
    )
    if slot == 0:
        return 0
    return Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=slot)[unsafe_offset=0]


@always_inline
def _ecs_rt_ctrl_addr_or_create() -> Int:
    try:
        return _ECS_RT_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


@always_inline
def _ecs_runtime_base() -> Int:
    var ctrl = _ecs_rt_ctrl_addr()
    if ctrl == 0:
        return 0
    var v = Int(
        Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)[
            unsafe_offset=0
        ].load[ordering=Ordering.ACQUIRE]()
    )
    return v if v > 1 else 0


@always_inline
def _rt_word_at(base: Int, offset: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
    return Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=base + offset)


@always_inline
def _ecs_runtime_ready() -> Bool:
    var base = _ecs_runtime_base()
    if base == 0:
        return False
    var magic = Int(
        _rt_word_at(base, _RT_MAGIC_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
    )
    return magic == _ECS_RUNTIME_MAGIC


def _ecs_runtime_ensure() -> Bool:
    var ctrl = _ecs_rt_ctrl_addr_or_create()
    if ctrl == 0:
        return False
    var active_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)
    var backing_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl + 8)
    while True:
        var cur = Int(active_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        if cur > 1:
            var magic = Int(
                _rt_word_at(cur, _RT_MAGIC_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
            )
            return magic == _ECS_RUNTIME_MAGIC
        if cur == 1:
            continue
        var expected = Int64(0)
        if active_ptr[unsafe_offset=0].compare_exchange[
            failure_ordering=Ordering.RELAXED, success_ordering=Ordering.SEQUENTIAL
        ](expected, Int64(1)):
            var blk = Int(backing_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
            if blk == 0:
                blk = external_call["aligned_alloc", Int](Int(64), Int(_ECS_RUNTIME_BYTES))
                if blk == 0:
                    active_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(0))
                    return False
                backing_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(blk))
            _ = external_call["memset", Int](blk, Int32(0), _ECS_RUNTIME_BYTES)
            var cur_pid: Int
            comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
                cur_pid = Int(external_call["getpid", Int32]())
            else:
                cur_pid = Int(external_call["_getpid", Int32]())
            _rt_word_at(blk, _RT_PID_OFF)[unsafe_offset=0].store[ordering=Ordering.RELEASE](
                Int64(cur_pid)
            )
            _rt_word_at(blk, _RT_MAGIC_OFF)[unsafe_offset=0].store[ordering=Ordering.RELEASE](
                Int64(_ECS_RUNTIME_MAGIC)
            )
            active_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(blk))
            return True


def ecs_runtime_shutdown():
    """Disables the ECS runtime block without freeing the immortal control/backing blocks,
    preventing use-after-free while worker threads or late destructors may still be live."""
    var ctrl = _ecs_rt_ctrl_addr()
    if ctrl == 0:
        return
    var active_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)
    while True:
        var cur = active_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
        if cur == 0:
            return
        if cur == 1:
            continue
        var expected = cur
        if active_ptr[unsafe_offset=0].compare_exchange[
            failure_ordering=Ordering.RELAXED, success_ordering=Ordering.SEQUENTIAL
        ](expected, Int64(0)):
            return


@always_inline
def _lane_order_slot_from_base(base: Int, lane: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
    var slot = lane & (_WORKER_ORDER_SLOTS - 1)
    return _rt_word_at(base, _RT_WORKER_ORDER_OFF + slot * 64)


@always_inline
def _set_lane_implicit_order(lane: Int, implicit_order: UInt64):
    """Stores 1-based implicit entity order (`UInt64(order) + 1`, or `0` when inactive) in a
    dedicated 64-byte cache-line-padded slot for `lane`."""
    var base = _ecs_runtime_base()
    if base == 0:
        if not _ecs_runtime_ensure():
            return
        base = _ecs_runtime_base()
        if base == 0:
            return
    _lane_order_slot_from_base(base, lane)[unsafe_offset=0].store(Int64(implicit_order))


@always_inline
def _get_lane_implicit_order(lane: Int) -> UInt64:
    var base = _ecs_runtime_base()
    if base == 0:
        return 0
    return UInt64(_lane_order_slot_from_base(base, lane)[unsafe_offset=0].load())


# ---------------------------------------------------------------------------
# Hybrid Storage 1: 64-Byte Aligned, 8-SIMD-Lane-Multiple ArchetypeChunk
# ---------------------------------------------------------------------------

struct ArchetypeChunk(Movable):
    """64-byte aligned columnar table chunk with per-8-row SIMD changed_ticks."""
    var capacity: Int
    var count: Int
    var slab_ptr: Int
    var slab_bytes: Int
    var entities: List[Entity]
    var comp_type_ids: List[Int]
    var col_offsets: List[Int]
    var col_elem_sizes: List[Int]
    var changed_ticks: List[UInt32]
    var simd_groups: Int
    var charge: MemCharge

    def __init__(
        out self,
        comp_type_ids: List[Int],
        col_elem_sizes: List[Int],
        target_rows: Int = DEFAULT_CHUNK_ROWS,
    ):
        var cap = ((max(SIMD_LANES, target_rows) + (SIMD_LANES - 1)) // SIMD_LANES) * SIMD_LANES
        self.capacity = cap
        self.count = 0
        self.simd_groups = cap // SIMD_LANES
        self.entities = List[Entity](capacity=cap)
        self.comp_type_ids = comp_type_ids.copy()
        self.col_elem_sizes = col_elem_sizes.copy()
        var num_cols = len(comp_type_ids)
        self.col_offsets = List[Int](capacity=num_cols)

        var offset = 0
        var layout_ok = True
        var max_slab = Int(0x7FFFFFFFFFFFFF00)
        for c in range(num_cols):
            var esz = col_elem_sizes[c]
            if esz < 0 or offset > max_slab - CHUNK_ALIGN:
                layout_ok = False
                break
            offset = (offset + (CHUNK_ALIGN - 1)) & ~(CHUNK_ALIGN - 1)
            self.col_offsets.append(offset)
            if esz > 0 and cap > (max_slab - offset) // esz:
                layout_ok = False
                break
            offset += cap * esz
        var total_bytes = max(CHUNK_ALIGN, (offset + (CHUNK_ALIGN - 1)) & ~(CHUNK_ALIGN - 1)) if layout_ok else 0
        self.slab_ptr = external_call["aligned_alloc", Int](CHUNK_ALIGN, total_bytes) if (layout_ok and total_bytes > 0) else 0
        if self.slab_ptr != 0:
            self.slab_bytes = total_bytes
            _ = external_call["memset", Int](self.slab_ptr, Int32(0), total_bytes)
            self.changed_ticks = List[UInt32](length=max(1, num_cols) * self.simd_groups, fill=0)
            self.charge = MemCharge(MEM_ENTITIES, self.slab_bytes)
        else:
            self.capacity = 0
            self.slab_bytes = 0
            self.simd_groups = 0
            self.changed_ticks = List[UInt32]()
            self.charge = MemCharge(MEM_ENTITIES, 0)

    def __deinit__(deinit self):
        if self.slab_ptr != 0:
            external_call["free", NoneType](self.slab_ptr)

    @always_inline
    def keep_alive(self):
        """Anchors this chunk's slab and entity list past a parallel `JobPool` barrier."""
        var anchor = self.slab_ptr ^ Int(self.entities.unsafe_ptr())
        _ = anchor

    @always_inline
    def is_full(self) -> Bool:
        return self.count >= self.capacity

    @always_inline
    def column_ptr(self, col_idx: Int) -> Int:
        if self.slab_ptr == 0 or col_idx < 0 or col_idx >= len(self.col_offsets):
            return 0
        return self.slab_ptr + self.col_offsets[col_idx]

    @always_inline
    def cell_ptr(self, col_idx: Int, row: Int) -> Int:
        var base = self.column_ptr(col_idx)
        if base == 0:
            return 0
        return base + row * self.col_elem_sizes[col_idx]

    @always_inline
    def mark_changed(mut self, col_idx: Int, row: Int, tick: UInt32):
        if col_idx >= 0 and col_idx < len(self.comp_type_ids) and row >= 0 and row < self.capacity:
            self.changed_ticks[col_idx * self.simd_groups + (row >> 3)] = tick

    @always_inline
    def mark_all_groups_changed(mut self, col_idx: Int, tick: UInt32):
        if col_idx >= 0 and col_idx < len(self.comp_type_ids):
            var active_groups = (self.count + (SIMD_LANES - 1)) >> 3
            var base = col_idx * self.simd_groups
            for g in range(active_groups):
                self.changed_ticks[base + g] = tick

    @always_inline
    def group_changed_tick(self, col_idx: Int, simd_group: Int) -> UInt32:
        if col_idx < 0 or col_idx >= len(self.comp_type_ids) or simd_group < 0 or simd_group >= self.simd_groups:
            return 0
        return self.changed_ticks[col_idx * self.simd_groups + simd_group]

    @always_inline
    def row_changed_since(self, col_idx: Int, row: Int, since_tick: UInt32) -> Bool:
        if since_tick == 0:
            return True
        return self.group_changed_tick(col_idx, row >> 3) > since_tick

    @always_inline
    def any_group_changed_since(self, col_idx: Int, since_tick: UInt32) -> Bool:
        if since_tick == 0:
            return True
        if col_idx < 0 or col_idx >= len(self.comp_type_ids) or self.count <= 0:
            return False
        var active_groups = (self.count + (SIMD_LANES - 1)) >> 3
        var base = col_idx * self.simd_groups
        for g in range(active_groups):
            if self.changed_ticks[base + g] > since_tick:
                return True
        return False

    def push_uninit_row(mut self, entity: Entity, tick: UInt32) -> Int:
        if self.slab_ptr == 0 or self.count >= self.capacity:
            return -1
        var row = self.count
        self.entities.append(entity)
        self.count = row + 1
        var grp = row >> 3
        for c in range(len(self.comp_type_ids)):
            self.changed_ticks[c * self.simd_groups + grp] = tick
        return row

    def swap_remove_no_drop(
        mut self, row: Int, tick: UInt32, components: List[ComponentInfo]
    ) -> Entity:
        """Relocates last row into `row` via `move_at` (caller already dropped or moved `row`'s cells).
        Returns the entity that was moved into `row`, or `NULL_ENTITY` if `row` was last."""
        var last = self.count - 1
        var moved = NULL_ENTITY
        if row < last:
            moved = self.entities[last]
            self.entities[row] = moved
            var grp = row >> 3
            for c in range(len(self.comp_type_ids)):
                var tid = self.comp_type_ids[c]
                var info = components[tid]
                var esz = self.col_elem_sizes[c]
                if esz > 0 and self.slab_ptr != 0:
                    var base = self.slab_ptr + self.col_offsets[c]
                    info.move_at(base + row * esz, base + last * esz)
                self.changed_ticks[c * self.simd_groups + grp] = tick
        _ = self.entities.pop()
        self.count = last
        return moved


struct Archetype(Movable):
    """Table archetype with cached `ArchetypeGraph` O(1) add/remove transition edges."""
    var id: Int
    var table_mask: ComponentBitSet
    var comp_type_ids: List[Int]
    var col_elem_sizes: List[Int]
    var type_to_col: List[Int32]
    var add_edges: List[Int32]
    var remove_edges: List[Int32]
    var chunks: List[ArchetypeChunk]
    var chunk_rows: Int
    var _first_non_full: Int

    def __init__(
        out self,
        id: Int,
        table_mask: ComponentBitSet,
        comp_type_ids: List[Int],
        col_elem_sizes: List[Int],
        chunk_rows: Int = DEFAULT_CHUNK_ROWS,
    ):
        self.id = id
        self.table_mask = table_mask.copy()
        self.comp_type_ids = comp_type_ids.copy()
        self.col_elem_sizes = col_elem_sizes.copy()
        var max_tid = -1
        for c in range(len(comp_type_ids)):
            if comp_type_ids[c] > max_tid:
                max_tid = comp_type_ids[c]
        self.type_to_col = List[Int32](length=max(0, max_tid + 1), fill=-1)
        for c in range(len(comp_type_ids)):
            self.type_to_col[comp_type_ids[c]] = Int32(c)
        self.add_edges = List[Int32]()
        self.remove_edges = List[Int32]()
        self.chunks = List[ArchetypeChunk]()
        self.chunk_rows = ((max(SIMD_LANES, chunk_rows) + (SIMD_LANES - 1)) // SIMD_LANES) * SIMD_LANES
        self._first_non_full = 0

    @always_inline
    def _ensure_add_edge_cap(mut self, tid: Int):
        while len(self.add_edges) <= tid:
            self.add_edges.append(-1)

    @always_inline
    def _ensure_remove_edge_cap(mut self, tid: Int):
        while len(self.remove_edges) <= tid:
            self.remove_edges.append(-1)

    @always_inline
    def col_index(self, type_id: Int) -> Int:
        if type_id < 0 or type_id >= len(self.type_to_col):
            return -1
        return Int(self.type_to_col[type_id])

    @always_inline
    def note_chunk_has_space(mut self, ch_idx: Int):
        if ch_idx >= 0 and ch_idx < self._first_non_full:
            self._first_non_full = ch_idx

    def ensure_chunk_with_space(mut self) -> Int:
        var n_chunks = len(self.chunks)
        var start = self._first_non_full
        if start < 0:
            start = 0
        if start > n_chunks:
            start = n_chunks
        for i in range(start, n_chunks):
            if not self.chunks[i].is_full():
                self._first_non_full = i
                return i
        var idx = len(self.chunks)
        self.chunks.append(ArchetypeChunk(self.comp_type_ids, self.col_elem_sizes, self.chunk_rows))
        if self.chunks[idx].slab_ptr == 0 or self.chunks[idx].is_full():
            _ = self.chunks.pop()
            return -1
        self._first_non_full = idx
        return idx

    def entity_count(self) -> Int:
        var n = 0
        for i in range(len(self.chunks)):
            n += self.chunks[i].count
        return n


# ---------------------------------------------------------------------------
# Hybrid Storage 2: Paged SparseSet for STORAGE_SPARSE tags & rare components
# ---------------------------------------------------------------------------

struct SparseSet(Movable):
    """Paged sparse-set storage (`1024`-entity pages) for O(1) tag/volatile components."""
    var type_id: Int
    var elem_size: Int
    var pages: List[List[Int32]]
    var dense_entities: List[Entity]
    var changed_ticks: List[UInt32]
    var data_ptr: Int
    var data_capacity: Int
    var charge: MemCharge

    def __init__(out self, type_id: Int, elem_size: Int):
        self.type_id = type_id
        self.elem_size = max(0, elem_size)
        self.pages = List[List[Int32]]()
        self.dense_entities = List[Entity]()
        self.changed_ticks = List[UInt32]()
        self.data_ptr = 0
        self.data_capacity = 0
        self.charge = MemCharge(MEM_ENTITIES, 0)

    def __deinit__(deinit self):
        if self.data_ptr != 0:
            external_call["free", NoneType](self.data_ptr)

    @always_inline
    def keep_alive(self):
        var anchor = self.data_ptr ^ Int(self.dense_entities.unsafe_ptr())
        _ = anchor

    def _ensure_data_capacity(mut self, needed: Int, info: ComponentInfo) -> Bool:
        if self.elem_size == 0 or needed <= self.data_capacity:
            return True
        if needed < 0:
            return False
        var max_bytes = Int(0x7FFFFFFFFFFFFF00)
        var max_elems = (max_bytes - CHUNK_ALIGN) // self.elem_size
        if needed > max_elems:
            return False
        var new_cap = max(64, self.data_capacity * 2)
        while new_cap < needed:
            if new_cap > max_elems // 2:
                new_cap = needed
                break
            new_cap *= 2
        if new_cap > max_elems:
            new_cap = needed
        var raw_bytes = ((new_cap * self.elem_size) + (CHUNK_ALIGN - 1)) & ~(CHUNK_ALIGN - 1)
        var new_ptr = external_call["aligned_alloc", Int](CHUNK_ALIGN, raw_bytes)
        if new_ptr == 0:
            return False
        _ = external_call["memset", Int](new_ptr, Int32(0), raw_bytes)
        if self.data_ptr != 0:
            var used_count = len(self.dense_entities)
            if used_count > 0:
                if info.is_trivial_pod:
                    _ = external_call["memcpy", Int](
                        new_ptr, self.data_ptr, used_count * self.elem_size
                    )
                else:
                    for i in range(used_count):
                        info.move_at(
                            new_ptr + i * self.elem_size,
                            self.data_ptr + i * self.elem_size,
                        )
            external_call["free", NoneType](self.data_ptr)
        self.data_ptr = new_ptr
        self.data_capacity = new_cap
        self.charge.set(raw_bytes)
        return True

    def _ensure_page(mut self, page_idx: Int):
        while len(self.pages) <= page_idx:
            self.pages.append(List[Int32]())
        if len(self.pages[page_idx]) == 0:
            self.pages[page_idx] = List[Int32](length=SPARSE_PAGE_SIZE, fill=-1)

    @always_inline
    def dense_index_of(self, entity_index: UInt32) -> Int:
        if entity_index == INVALID_ENTITY_INDEX:
            return -1
        var idx = Int(entity_index)
        var page = idx >> SPARSE_PAGE_BITS
        if page < 0 or page >= len(self.pages):
            return -1
        if len(self.pages[page]) == 0:
            return -1
        return Int(self.pages[page][idx & SPARSE_PAGE_MASK])

    @always_inline
    def contains(self, entity: Entity) -> Bool:
        var di = self.dense_index_of(entity.index)
        return di >= 0 and di < len(self.dense_entities) and self.dense_entities[di] == entity

    @always_inline
    def value_ptr(self, dense_idx: Int) -> Int:
        if self.elem_size == 0:
            return Int(Pointer(to=self.dense_entities))
        if (
            self.data_ptr == 0
            or dense_idx < 0
            or dense_idx >= len(self.dense_entities)
            or dense_idx >= self.data_capacity
        ):
            return 0
        return self.data_ptr + dense_idx * self.elem_size

    def insert_uninit(mut self, entity: Entity, info: ComponentInfo, tick: UInt32) -> Int:
        """Allocates or overwrites slot for `entity`; returns address to emplace new `C`, or 0 on OOM."""
        var idx = Int(entity.index)
        var page = idx >> SPARSE_PAGE_BITS
        self._ensure_page(page)
        var slot_in_page = idx & SPARSE_PAGE_MASK
        var existing = Int(self.pages[page][slot_in_page])
        if existing >= 0 and existing < len(self.dense_entities):
            if self.elem_size > 0:
                if self.data_ptr == 0 or existing >= self.data_capacity:
                    return 0
                info.drop_at(self.data_ptr + existing * self.elem_size)
            self.dense_entities[existing] = entity
            self.changed_ticks[existing] = tick
            return self.value_ptr(existing)
        var di = len(self.dense_entities)
        if not self._ensure_data_capacity(di + 1, info):
            return 0
        self.pages[page][slot_in_page] = Int32(di)
        self.dense_entities.append(entity)
        self.changed_ticks.append(tick)
        return self.value_ptr(di)

    def remove(mut self, entity_index: UInt32, info: ComponentInfo) -> Bool:
        var di = self.dense_index_of(entity_index)
        if di < 0:
            return False
        var idx = Int(entity_index)
        self.pages[idx >> SPARSE_PAGE_BITS][idx & SPARSE_PAGE_MASK] = -1
        var last = len(self.dense_entities) - 1
        if self.elem_size > 0:
            info.drop_at(self.data_ptr + di * self.elem_size)
        if di < last:
            var moved_ent = self.dense_entities[last]
            self.dense_entities[di] = moved_ent
            self.changed_ticks[di] = self.changed_ticks[last]
            if self.elem_size > 0:
                info.move_at(
                    self.data_ptr + di * self.elem_size,
                    self.data_ptr + last * self.elem_size,
                )
            var midx = Int(moved_ent.index)
            self.pages[midx >> SPARSE_PAGE_BITS][midx & SPARSE_PAGE_MASK] = Int32(di)
        _ = self.dense_entities.pop()
        _ = self.changed_ticks.pop()
        return True

    def clear_with_drop(mut self, info: ComponentInfo):
        if self.elem_size > 0 and self.data_ptr != 0:
            for i in range(len(self.dense_entities)):
                info.drop_at(self.data_ptr + i * self.elem_size)
        for p in range(len(self.pages)):
            if len(self.pages[p]) > 0:
                for k in range(SPARSE_PAGE_SIZE):
                    self.pages[p][k] = -1
        self.dense_entities.clear()
        self.changed_ticks.clear()


# ---------------------------------------------------------------------------
# Per-Worker Lock-Free ParallelCommands + Deterministic Playback
# ---------------------------------------------------------------------------

comptime _CmdApplyInsertFn = def(Int, Entity, Int) thin -> None


@fieldwise_init
struct _RecordedCmd(Copyable, ImplicitlyCopyable, Movable):
    var op: UInt8
    var lane_id: Int
    var seq: Int
    var sort_key: UInt64
    var entity: Entity
    var component_hash: UInt64
    var payload_offset: Int
    var payload_size: Int
    var is_trivial_pod: Bool
    var apply_fn: _CmdApplyInsertFn
    var move_fn: _MoveInitFn
    var drop_fn: _DropFn


struct CommandLane(Movable):
    """Single-worker lock-free command buffer lane with inline payload arena."""
    var lane_id: Int
    var next_seq: Int
    var next_prov_index: UInt32
    var last_implicit_order: UInt64
    var implicit_sub_seq: UInt64
    var last_explicit_order: Int
    var explicit_sub_seq: UInt64
    var cmds: List[_RecordedCmd]
    var payload_ptr: Int
    var payload_used: Int
    var payload_cap: Int

    def __init__(out self, lane_id: Int):
        self.lane_id = lane_id
        self.next_seq = 0
        self.next_prov_index = 0
        self.last_implicit_order = 0
        self.implicit_sub_seq = 0
        self.last_explicit_order = -2
        self.explicit_sub_seq = 0
        self.cmds = List[_RecordedCmd]()
        self.payload_ptr = 0
        self.payload_used = 0
        self.payload_cap = 0

    def __deinit__(deinit self):
        self._drop_unconsumed_payloads()
        if self.payload_ptr != 0:
            external_call["free", NoneType](self.payload_ptr)

    def _reset_counters(mut self):
        self.cmds.clear()
        self.payload_used = 0
        self.next_seq = 0
        self.next_prov_index = 0
        self.last_implicit_order = 0
        self.implicit_sub_seq = 0
        self.last_explicit_order = -2
        self.explicit_sub_seq = 0

    def _drop_unconsumed_payloads(mut self):
        if self.payload_ptr != 0:
            for i in range(len(self.cmds)):
                var cmd = self.cmds[i]
                if cmd.op == CMD_INSERT and cmd.payload_size > 0 and not cmd.is_trivial_pod:
                    var dfn = cmd.drop_fn
                    dfn(self.payload_ptr + cmd.payload_offset)
        self._reset_counters()

    @always_inline
    def _compute_sort_key(mut self, order_key: Int, seq: Int) -> UInt64:
        if order_key >= 0:
            if order_key == self.last_explicit_order:
                self.explicit_sub_seq += 1
            else:
                self.last_explicit_order = order_key
                self.explicit_sub_seq = 0
            return ((UInt64(order_key) + 1) << 24) | (self.explicit_sub_seq & UInt64(0xFFFFFF))
        var imp = _get_lane_implicit_order(self.lane_id)
        if imp > 0:
            if imp == self.last_implicit_order:
                self.implicit_sub_seq += 1
            else:
                self.last_implicit_order = imp
                self.implicit_sub_seq = 0
            return (imp << 24) | (self.implicit_sub_seq & UInt64(0xFFFFFF))
        return (UInt64(1) << 61) | (UInt64(self.lane_id) << 32) | UInt64(seq & 0xFFFFFFFF)

    def _alloc_payload(mut self, byte_size: Int, align: Int) -> Int:
        if byte_size <= 0:
            return 0
        var a = max(8, align)
        var max_bytes = Int(0x7FFFFFFFFFFFFF00)
        if self.payload_used > max_bytes - a:
            return -1
        var aligned_off = (self.payload_used + (a - 1)) & ~(a - 1)
        if byte_size > max_bytes - aligned_off:
            return -1
        var needed = aligned_off + byte_size
        if needed > self.payload_cap:
            var new_cap = max(1024, self.payload_cap * 2)
            while new_cap < needed:
                if new_cap > max_bytes // 2:
                    new_cap = needed
                    break
                new_cap *= 2
            if new_cap > max_bytes - 64:
                return -1
            new_cap = (new_cap + 63) & ~63
            var new_ptr = external_call["aligned_alloc", Int](64, new_cap)
            if new_ptr == 0:
                return -1
            _ = external_call["memset", Int](new_ptr, Int32(0), new_cap)
            if self.payload_ptr != 0:
                for i in range(len(self.cmds)):
                    var cmd = self.cmds[i]
                    if cmd.op == CMD_INSERT and cmd.payload_size > 0:
                        if cmd.is_trivial_pod:
                            _ = external_call["memcpy", Int](
                                new_ptr + cmd.payload_offset,
                                self.payload_ptr + cmd.payload_offset,
                                cmd.payload_size,
                            )
                        else:
                            var mfn = cmd.move_fn
                            mfn(
                                new_ptr + cmd.payload_offset,
                                self.payload_ptr + cmd.payload_offset,
                            )
                external_call["free", NoneType](self.payload_ptr)
            self.payload_ptr = new_ptr
            self.payload_cap = new_cap
        self.payload_used = needed
        return aligned_off


def _apply_cmd_insert_typed[C: Component](world_addr: Int, entity: Entity, payload_addr: Int):
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    var p = Pointer[C, MutAnyOrigin](unsafe_from_address=payload_addr)
    var val = __get_address_as_owned_value(p._mlir_value)
    _ = world.insert[C](entity, val^)


struct ParallelCommands(Movable):
    """Lock-free per-worker (and dynamically growable per-system) deferred ECS command buffers
    with per-lane cache-line-isolated spinlocks preventing races when systems share a lane."""
    var lanes: List[CommandLane]
    var _lock_buf: Int
    var _lock_cap: Int

    def __init__(out self, initial_lanes: Int = MAX_COMMAND_LANES):
        var n = max(MAX_COMMAND_LANES, initial_lanes)
        self.lanes = List[CommandLane](capacity=n)
        for lane in range(n):
            self.lanes.append(CommandLane(lane))
        self._lock_buf = external_call["aligned_alloc", Int](64, n * 64)
        if self._lock_buf != 0:
            _ = external_call["memset", Int](self._lock_buf, Int32(0), n * 64)
            self._lock_cap = n
        else:
            self._lock_cap = 0

    def __deinit__(deinit self):
        if self._lock_buf != 0:
            external_call["free", NoneType](self._lock_buf)

    @always_inline
    def lane_count(self) -> Int:
        return len(self.lanes)

    def ensure_lanes(mut self, min_lanes: Int):
        """Grows command lanes to at least `min_lanes` before a parallel wave (never drops pending commands
        and never lets `len(self.lanes)` exceed `self._lock_cap` on allocation failure)."""
        var target = max(MAX_COMMAND_LANES, min_lanes)
        if target <= len(self.lanes):
            return
        if target > self._lock_cap:
            var new_buf = external_call["aligned_alloc", Int](64, target * 64)
            if new_buf == 0:
                return
            _ = external_call["memset", Int](new_buf, Int32(0), target * 64)
            if self._lock_buf != 0:
                external_call["free", NoneType](self._lock_buf)
            self._lock_buf = new_buf
            self._lock_cap = target
        for lane in range(len(self.lanes), target):
            self.lanes.append(CommandLane(lane))

    @always_inline
    def _lock_lane(self, lane: Int):
        if self._lock_buf == 0 or lane < 0 or lane >= self._lock_cap:
            return
        var lp = Pointer[Atomic[Int64], origin=MutAnyOrigin](
            unsafe_from_address=self._lock_buf + lane * 64
        )
        while True:
            var expected = Int64(0)
            if lp[unsafe_offset=0].compare_exchange[
                failure_ordering=Ordering.RELAXED, success_ordering=Ordering.ACQUIRE
            ](expected, Int64(1)):
                break

    @always_inline
    def _unlock_lane(self, lane: Int):
        if self._lock_buf == 0 or lane < 0 or lane >= self._lock_cap:
            return
        var lp = Pointer[Atomic[Int64], origin=MutAnyOrigin](
            unsafe_from_address=self._lock_buf + lane * 64
        )
        lp[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(0))

    @always_inline
    def _clamp_lane(self, lane: Int) -> Int:
        var n = len(self.lanes)
        if n <= 0 or lane < 0:
            return 0
        if lane >= n:
            return lane % n
        return lane

    def spawn_empty(mut self, lane: Int, order_key: Int = -1) -> Entity:
        """Allocates a thread-local provisional `Entity` safely synchronized per lane."""
        var l = self._clamp_lane(lane)
        self._lock_lane(l)
        ref cl = self.lanes[l]
        var pidx = cl.next_prov_index
        cl.next_prov_index += 1
        var seq = cl.next_seq
        cl.next_seq += 1
        var skey = cl._compute_sort_key(order_key, seq)
        var prov = Entity(pidx, PROVISIONAL_GEN_BIT | UInt32(l))
        cl.cmds.append(
            _RecordedCmd(
                CMD_SPAWN, l, seq, skey, prov, 0, 0, 0, True, _noop_cmd_apply, _noop_move_init, _noop_drop
            )
        )
        self._unlock_lane(l)
        return prov

    def despawn(mut self, lane: Int, entity: Entity, order_key: Int = -1):
        var l = self._clamp_lane(lane)
        self._lock_lane(l)
        ref cl = self.lanes[l]
        var seq = cl.next_seq
        cl.next_seq += 1
        var skey = cl._compute_sort_key(order_key, seq)
        cl.cmds.append(
            _RecordedCmd(
                CMD_DESPAWN, l, seq, skey, entity, 0, 0, 0, True, _noop_cmd_apply, _noop_move_init, _noop_drop
            )
        )
        self._unlock_lane(l)

    def insert[C: Component](mut self, lane: Int, entity: Entity, var component: C, order_key: Int = -1):
        comptime is_triv = C.__copy_ctor_is_trivial and C.__move_ctor_is_trivial and C.__del__is_trivial
        var l = self._clamp_lane(lane)
        self._lock_lane(l)
        ref cl = self.lanes[l]
        var bsz = size_of[C]()
        var off = cl._alloc_payload(bsz, align_of[C]())
        if bsz > 0 and (off < 0 or cl.payload_ptr == 0):
            self._unlock_lane(l)
            _ = component^
            return
        var seq = cl.next_seq
        cl.next_seq += 1
        var skey = cl._compute_sort_key(order_key, seq)
        if bsz > 0:
            _raw_emplace[C](cl.payload_ptr + off, component^)
        else:
            _ = component^
        var mfn: _MoveInitFn = _noop_move_init
        var dfn: _DropFn = _noop_drop
        if not is_triv:
            mfn = _raw_move_init[C]
            dfn = _raw_destroy[C]
        cl.cmds.append(
            _RecordedCmd(
                CMD_INSERT,
                l,
                seq,
                skey,
                entity,
                C.COMPONENT_ID,
                off,
                bsz,
                is_triv,
                _apply_cmd_insert_typed[C],
                mfn,
                dfn,
            )
        )
        self._unlock_lane(l)

    def remove[C: Component](mut self, lane: Int, entity: Entity, order_key: Int = -1):
        var l = self._clamp_lane(lane)
        self._lock_lane(l)
        ref cl = self.lanes[l]
        var seq = cl.next_seq
        cl.next_seq += 1
        var skey = cl._compute_sort_key(order_key, seq)
        cl.cmds.append(
            _RecordedCmd(
                CMD_REMOVE,
                l,
                seq,
                skey,
                entity,
                C.COMPONENT_ID,
                0,
                0,
                True,
                _noop_cmd_apply,
                _noop_move_init,
                _noop_drop,
            )
        )
        self._unlock_lane(l)

    def pending_count(self) -> Int:
        var total = 0
        for l in range(len(self.lanes)):
            total += len(self.lanes[l].cmds)
        return total

    def clear(mut self):
        for l in range(len(self.lanes)):
            self.lanes[l]._drop_unconsumed_payloads()


# ---------------------------------------------------------------------------
# Double-Buffered Events[T] (2-frame retention)
# ---------------------------------------------------------------------------

struct Events[T: Copyable & Deinitable](Movable):
    """Double-buffered ECS event channel keeping events live across 2 frames."""
    var older: List[Self.T]
    var current: List[Self.T]
    var older_start: Int
    var current_start: Int
    var total_sent: Int

    def __init__(out self):
        self.older = List[Self.T]()
        self.current = List[Self.T]()
        self.older_start = 0
        self.current_start = 0
        self.total_sent = 0

    def send(mut self, var event: Self.T) -> Int:
        var id = self.total_sent
        self.current.append(event^)
        self.total_sent += 1
        return id

    def swap_buffers(mut self):
        """Advances frame boundary: drops events from 2 frames ago, promotes current -> older."""
        self.older.clear()
        var recycled = self.older^
        self.older = self.current^
        self.current = recycled^
        self.older_start = self.current_start
        self.current_start = self.total_sent

    def read_since(self, mut cursor: Int) -> List[Self.T]:
        """Reads all retained events since `cursor` and advances `cursor` to `total_sent`."""
        var out = List[Self.T]()
        var start = max(cursor, self.older_start)
        if start < self.current_start:
            var idx_a = start - self.older_start
            for i in range(idx_a, len(self.older)):
                out.append(self.older[i].copy())
            start = self.current_start
        if start < self.total_sent:
            var idx_b = start - self.current_start
            for i in range(idx_b, len(self.current)):
                out.append(self.current[i].copy())
        cursor = self.total_sent
        return out^

    def active_count(self) -> Int:
        return len(self.older) + len(self.current)

    def clear(mut self):
        self.older.clear()
        self.current.clear()
        self.older_start = self.total_sent
        self.current_start = self.total_sent


# ---------------------------------------------------------------------------
# EntityRecord & Parallel Iteration Slices
# ---------------------------------------------------------------------------

@fieldwise_init
struct EntityRecord(Copyable, Movable):
    var generation: UInt32
    var alive: Bool
    var archetype_id: Int32
    var chunk_idx: Int32
    var row_in_chunk: Int32
    var sparse_mask: ComponentBitSet


def _blob_fits(reader: BlobReader, count: Int, elem_bytes: Int) -> Bool:
    """True when `count` records of `elem_bytes` each can still be read from `reader`
    (checked before allocating, so a corrupted count cannot request terabytes)."""
    if count < 0:
        return False
    var left = reader.limit() - reader.offset
    if left < 0:
        return False
    if elem_bytes <= 0:
        return count <= left
    return count <= left // elem_bytes


@fieldwise_init
struct Changed[C: Component](Copyable, ImplicitlyCopyable, Movable):
    """Query filter marker matching entities whose `C` component changed after `since_tick`."""
    comptime COMPONENT_ID: UInt64 = Self.C.COMPONENT_ID
    var since_tick: UInt32


# ---------------------------------------------------------------------------
# Flint v6 Cached QueryState & Zero-Indirect-Call Arbitrary-Arity Chunk Views
# ---------------------------------------------------------------------------

comptime MAX_CHUNK_QUERY_COLS: Int = 16
comptime _INITIAL_ARCH_HASH_CAP: Int = 64


@fieldwise_init
struct ChunkView(Copyable, Movable):
    """Contiguous column-slice view over one `ArchetypeChunk` run (arity 1..16, table + sparse)."""
    var archetype_id: Int
    var chunk_idx: Int
    var count: Int
    var entities_ptr: Int
    var global_offset: Int
    var num_cols: Int
    var col_ptrs: Array[Int, MAX_CHUNK_QUERY_COLS]
    var col_strides: Array[Int, MAX_CHUNK_QUERY_COLS]
    var world_addr: Int
    var col_is_sparse: Array[UInt8, MAX_CHUNK_QUERY_COLS]
    var col_sparse_sidx: Array[Int32, MAX_CHUNK_QUERY_COLS]

    @always_inline
    def len(self) -> Int:
        return self.count

    @always_inline
    def entity(self, row: Int) -> Entity:
        return Pointer[Entity, ImmutAnyOrigin](unsafe_from_address=self.entities_ptr)[unsafe_offset=row]

    @always_inline
    def col_addr(self, col: Int) -> Int:
        if col < 0 or col >= self.num_cols:
            return 0
        return self.col_ptrs[col]

    @always_inline
    def is_sparse_col(self, col: Int) -> Bool:
        if col < 0 or col >= self.num_cols:
            return False
        return self.col_is_sparse[col] != 0

    @always_inline
    def col_ptr[C: Component](self, col: Int) -> Pointer[C, MutAnyOrigin]:
        return Pointer[C, MutAnyOrigin](unsafe_from_address=self.col_ptrs[col])

    @always_inline
    def col_ptr_const[C: Component](self, col: Int) -> Pointer[C, ImmutAnyOrigin]:
        return Pointer[C, ImmutAnyOrigin](unsafe_from_address=self.col_ptrs[col])

    @always_inline
    def cell_ptr[C: Component](self, col: Int, row: Int) -> Pointer[C, MutAnyOrigin]:
        if self.col_is_sparse[col] != 0:
            var e = self.entity(row)
            ref w = Pointer[World, MutAnyOrigin](unsafe_from_address=self.world_addr)[unsafe_offset=0]
            var addr = w._sparse_value_ptr_by_sidx(Int(self.col_sparse_sidx[col]), e.index)
            if addr == 0 and self.col_strides[col] == 0:
                addr = self.entities_ptr
            return Pointer[C, MutAnyOrigin](unsafe_from_address=addr)
        var base = self.col_ptrs[col]
        if base == 0 and self.col_strides[col] == 0:
            return Pointer[C, MutAnyOrigin](unsafe_from_address=self.entities_ptr)
        return Pointer[C, MutAnyOrigin](unsafe_from_address=base + row * self.col_strides[col])


struct QueryState(Copyable, Movable):
    """Generation-validated ECS query cache backed by `World.comp_to_archetypes` inverted index.

    Supports both `STORAGE_TABLE` and `STORAGE_SPARSE` required/excluded components. Caches
    matched archetype IDs, pre-resolved column indices, sparse descriptors, and reusable
    `ChunkView` scratch storage across frames so steady-state `for_each_chunk` and
    `par_for_each_chunk` dispatches perform O(1) cache validation and zero per-dispatch heap allocs.
    """
    var required_tids: Array[Int, MAX_CHUNK_QUERY_COLS]
    var required_count: Int
    var required_mask: ComponentBitSet
    var excluded_mask: ComponentBitSet
    var req_sparse_mask: ComponentBitSet
    var ex_sparse_mask: ComponentBitSet
    var has_sparse_filter: Bool
    var sparse_driver_sidx: Int
    var col_is_sparse: Array[UInt8, MAX_CHUNK_QUERY_COLS]
    var col_sparse_sidx: Array[Int32, MAX_CHUNK_QUERY_COLS]
    var col_elem_sizes: Array[Int32, MAX_CHUNK_QUERY_COLS]
    var cached_generation: UInt64
    var cached_restore_epoch: UInt64
    var matched_archetypes: List[Int]
    var matched_col_indices: List[Array[Int32, MAX_CHUNK_QUERY_COLS]]
    var _chunk_scratch: List[ChunkView]
    var cache_hits: Int
    var cache_rebuilds: Int

    def __init__(
        out self,
        required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
        required_count: Int,
        excluded_mask: ComponentBitSet = ComponentBitSet(),
    ):
        var n_req = max(0, min(required_count, MAX_CHUNK_QUERY_COLS))
        self.required_tids = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        self.required_count = n_req
        var req = ComponentBitSet()
        for i in range(n_req):
            var tid = required_tids[i]
            self.required_tids[i] = tid
            if tid >= 0:
                req.set(tid)
        self.required_mask = req^
        self.excluded_mask = excluded_mask.copy()
        self.req_sparse_mask = ComponentBitSet()
        self.ex_sparse_mask = ComponentBitSet()
        self.has_sparse_filter = False
        self.sparse_driver_sidx = -1
        self.col_is_sparse = Array[UInt8, MAX_CHUNK_QUERY_COLS](fill=UInt8(0))
        self.col_sparse_sidx = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=Int32(-1))
        self.col_elem_sizes = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=Int32(0))
        self.cached_generation = 0
        self.cached_restore_epoch = 0
        self.matched_archetypes = List[Int]()
        self.matched_col_indices = List[Array[Int32, MAX_CHUNK_QUERY_COLS]]()
        self._chunk_scratch = List[ChunkView]()
        self.cache_hits = 0
        self.cache_rebuilds = 0

    def __init__(
        out self,
        required_tids: List[Int] = List[Int](),
        excluded_mask: ComponentBitSet = ComponentBitSet(),
    ):
        var n_req = min(len(required_tids), MAX_CHUNK_QUERY_COLS)
        self.required_tids = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        self.required_count = n_req
        var req = ComponentBitSet()
        for i in range(n_req):
            var tid = required_tids[i]
            self.required_tids[i] = tid
            if tid >= 0:
                req.set(tid)
        self.required_mask = req^
        self.excluded_mask = excluded_mask.copy()
        self.req_sparse_mask = ComponentBitSet()
        self.ex_sparse_mask = ComponentBitSet()
        self.has_sparse_filter = False
        self.sparse_driver_sidx = -1
        self.col_is_sparse = Array[UInt8, MAX_CHUNK_QUERY_COLS](fill=UInt8(0))
        self.col_sparse_sidx = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=Int32(-1))
        self.col_elem_sizes = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=Int32(0))
        self.cached_generation = 0
        self.cached_restore_epoch = 0
        self.matched_archetypes = List[Int]()
        self.matched_col_indices = List[Array[Int32, MAX_CHUNK_QUERY_COLS]]()
        self._chunk_scratch = List[ChunkView]()
        self.cache_hits = 0
        self.cache_rebuilds = 0

    def __init__(out self, *, copy: Self):
        self.required_tids = copy.required_tids.copy()
        self.required_count = copy.required_count
        self.required_mask = copy.required_mask.copy()
        self.excluded_mask = copy.excluded_mask.copy()
        self.req_sparse_mask = copy.req_sparse_mask.copy()
        self.ex_sparse_mask = copy.ex_sparse_mask.copy()
        self.has_sparse_filter = copy.has_sparse_filter
        self.sparse_driver_sidx = copy.sparse_driver_sidx
        self.col_is_sparse = copy.col_is_sparse.copy()
        self.col_sparse_sidx = copy.col_sparse_sidx.copy()
        self.col_elem_sizes = copy.col_elem_sizes.copy()
        self.cached_generation = copy.cached_generation
        self.cached_restore_epoch = copy.cached_restore_epoch
        self.matched_archetypes = copy.matched_archetypes.copy()
        self.matched_col_indices = copy.matched_col_indices.copy()
        self._chunk_scratch = copy._chunk_scratch.copy()
        self.cache_hits = copy.cache_hits
        self.cache_rebuilds = copy.cache_rebuilds

    @always_inline
    def invalidate(mut self):
        self.cached_generation = 0
        self.cached_restore_epoch = 0

    @always_inline
    def matched_archetype_count(self) -> Int:
        return len(self.matched_archetypes)

    def sync(mut self, world: World) -> Bool:
        """Synchronizes matched archetypes and `STORAGE_SPARSE` descriptors against
        `world.archetype_generation` and `world.restore_epoch`. Returns `False` on O(1) cache hit, `True` when rebuilt."""
        if (
            self.cached_generation != 0
            and self.cached_generation == world.archetype_generation
            and self.cached_restore_epoch == world.restore_epoch
        ):
            self.cache_hits += 1
            return False

        self.matched_archetypes.clear()
        self.matched_col_indices.clear()
        self.cache_rebuilds += 1
        self.cached_generation = world.archetype_generation
        self.cached_restore_epoch = world.restore_epoch

        var req_table = self.required_mask.intersection(world.table_comp_mask)
        var ex_table = self.excluded_mask.intersection(world.table_comp_mask)
        self.req_sparse_mask = self.required_mask.intersection(world.sparse_comp_mask)
        self.ex_sparse_mask = self.excluded_mask.intersection(world.sparse_comp_mask)
        self.has_sparse_filter = (
            (not self.req_sparse_mask.is_empty()) or (not self.ex_sparse_mask.is_empty())
        )
        var sparse_drv = world._smallest_sparse_driver(self.req_sparse_mask)
        self.sparse_driver_sidx = sparse_drv[0]
        var n_cols = min(self.required_count, MAX_CHUNK_QUERY_COLS)
        self.col_is_sparse = Array[UInt8, MAX_CHUNK_QUERY_COLS](fill=UInt8(0))
        self.col_sparse_sidx = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=Int32(-1))
        self.col_elem_sizes = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=Int32(0))
        for k in range(n_cols):
            var tid = self.required_tids[k]
            if tid >= 0 and tid < len(world.components):
                self.col_elem_sizes[k] = Int32(world.components[tid].byte_size)
                if world.sparse_comp_mask.test(tid):
                    self.col_is_sparse[k] = UInt8(1)
                    self.col_sparse_sidx[k] = Int32(world.comp_to_sparse[tid])

        # Pick the required table component with the smallest inverted archetype list.
        var best_tid = -1
        var best_len = 0x7FFFFFFF
        for i in range(n_cols):
            var tid = self.required_tids[i]
            if tid >= 0 and tid < len(world.comp_to_archetypes) and world.table_comp_mask.test(tid):
                var cnt = len(world.comp_to_archetypes[tid])
                if cnt < best_len:
                    best_len = cnt
                    best_tid = tid

        if best_tid >= 0:
            ref candidates = world.comp_to_archetypes[best_tid]
            for ci in range(len(candidates)):
                var a = candidates[ci]
                ref arch = world.archetypes[a]
                if not arch.table_mask.contains_all(req_table):
                    continue
                if arch.table_mask.intersects(ex_table):
                    continue
                var cols = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=-1)
                for k in range(n_cols):
                    if self.col_is_sparse[k] == 0:
                        cols[k] = Int32(arch.col_index(self.required_tids[k]))
                self.matched_archetypes.append(a)
                self.matched_col_indices.append(cols^)
        else:
            for a in range(len(world.archetypes)):
                ref arch = world.archetypes[a]
                if not arch.table_mask.contains_all(req_table):
                    continue
                if arch.table_mask.intersects(ex_table):
                    continue
                var cols = Array[Int32, MAX_CHUNK_QUERY_COLS](fill=-1)
                for k in range(n_cols):
                    if self.col_is_sparse[k] == 0:
                        cols[k] = Int32(arch.col_index(self.required_tids[k]))
                self.matched_archetypes.append(a)
                self.matched_col_indices.append(cols^)
        return True


def _query_cache_key_hash(
    required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
    required_count: Int,
    excluded_mask: ComponentBitSet,
) -> UInt64:
    var n_req = max(0, min(required_count, MAX_CHUNK_QUERY_COLS))
    var h = UInt64(0x9E3779B97F4A7C15) ^ UInt64(n_req)
    for i in range(n_req):
        h = mix64(h ^ UInt64(required_tids[i] + 1) ^ (UInt64(i) << 32))
    var wc = excluded_mask.trimmed_word_count()
    for wi in range(wc):
        h = mix64(h ^ excluded_mask.word_at(wi) ^ UInt64(wi * 0x517CC1B727220A95))
    return h


def _query_key_matches(
    qs: QueryState,
    required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
    required_count: Int,
    excluded_mask: ComponentBitSet,
) -> Bool:
    var n_req = max(0, min(required_count, MAX_CHUNK_QUERY_COLS))
    if qs.required_count != n_req:
        return False
    for i in range(n_req):
        if qs.required_tids[i] != required_tids[i]:
            return False
    return qs.excluded_mask == excluded_mask


struct _QueryCacheInner(Copyable, Movable):
    """Heap-pinned storage for `QueryCache`. Keeping `lock_word` at offset 0 on a stable
    heap address prevents Mojo `mut self` copy-in/copy-out register promotion from racing
    concurrent `JobPool` ECS systems on `entries` or `_hash_buckets`."""
    var lock_word: Int64
    var entries: List[QueryState]
    var _in_use: List[Bool]
    var _hash_buckets: Dict[UInt64, List[Int]]
    var hits: Int
    var misses: Int

    def __init__(out self):
        self.lock_word = Int64(0)
        self.entries = List[QueryState]()
        self._in_use = List[Bool]()
        self._hash_buckets = Dict[UInt64, List[Int]]()
        self.hits = 0
        self.misses = 0

    def __init__(out self, *, copy: Self):
        self.lock_word = Int64(0)
        self.entries = copy.entries.copy()
        self._in_use = List[Bool](length=len(self.entries), fill=False)
        self._hash_buckets = Dict[UInt64, List[Int]]()
        for i in range(len(self.entries)):
            var kh = _query_cache_key_hash(
                self.entries[i].required_tids,
                self.entries[i].required_count,
                self.entries[i].excluded_mask,
            )
            var existing = self._hash_buckets.get(kh)
            if existing:
                var b = existing.value().copy()
                b.append(i)
                self._hash_buckets[kh] = b^
            else:
                var b = List[Int](capacity=2)
                b.append(i)
                self._hash_buckets[kh] = b^
        self.hits = copy.hits
        self.misses = copy.misses


def _qc_lock(inner_addr: Int):
    var lp = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=inner_addr)
    while True:
        var expected = Int64(0)
        if lp[unsafe_offset=0].compare_exchange[
            failure_ordering=Ordering.RELAXED, success_ordering=Ordering.ACQUIRE
        ](expected, Int64(1)):
            break


def _qc_unlock(inner_addr: Int):
    var lp = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=inner_addr)
    lp[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(0))


def _qc_get_or_create_unlocked(
    mut inner: _QueryCacheInner,
    required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
    required_count: Int,
    excluded_mask: ComponentBitSet,
) -> Int:
    var n_req = max(0, min(required_count, MAX_CHUNK_QUERY_COLS))
    var kh = _query_cache_key_hash(required_tids, n_req, excluded_mask)
    var bucket_opt = inner._hash_buckets.get(kh)
    if bucket_opt:
        ref bucket = bucket_opt.value()
        for bi in range(len(bucket)):
            var idx = bucket[bi]
            if idx < len(inner.entries) and _query_key_matches(
                inner.entries[idx], required_tids, n_req, excluded_mask
            ):
                inner.hits += 1
                return idx
    var new_idx = len(inner.entries)
    inner.entries.append(QueryState(required_tids, n_req, excluded_mask))
    inner._in_use.append(False)
    if bucket_opt:
        var b = bucket_opt.value().copy()
        b.append(new_idx)
        inner._hash_buckets[kh] = b^
    else:
        var b = List[Int](capacity=2)
        b.append(new_idx)
        inner._hash_buckets[kh] = b^
    inner.misses += 1
    return new_idx


def _qc_checkout_into(
    inner_addr: Int,
    mut qs: QueryState,
    required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
    required_count: Int,
    excluded_mask: ComponentBitSet,
) -> Int:
    var n_req = max(0, min(required_count, MAX_CHUNK_QUERY_COLS))
    _qc_lock(inner_addr)
    ref inner = Pointer[_QueryCacheInner, MutAnyOrigin](unsafe_from_address=inner_addr)[unsafe_offset=0]
    var idx = _qc_get_or_create_unlocked(inner, required_tids, n_req, excluded_mask)
    if idx < len(inner._in_use) and not inner._in_use[idx]:
        inner._in_use[idx] = True
        qs = QueryState(required_tids, n_req, excluded_mask)
        swap(qs, inner.entries[idx])
        _qc_unlock(inner_addr)
        return idx
    _qc_unlock(inner_addr)
    qs = QueryState(required_tids, n_req, excluded_mask)
    return -1


def _qc_checkin(inner_addr: Int, idx: Int, var qs: QueryState):
    if idx < 0:
        return
    _qc_lock(inner_addr)
    ref inner = Pointer[_QueryCacheInner, MutAnyOrigin](unsafe_from_address=inner_addr)[unsafe_offset=0]
    if idx < len(inner.entries) and idx < len(inner._in_use):
        swap(qs, inner.entries[idx])
        inner._in_use[idx] = False
    _qc_unlock(inner_addr)


struct QueryCache(Resource, Copyable, Movable):
    """Persistent, thread-safe ECS `QueryState` cache resource keyed by fixed-size
    `(Array[Int, MAX_CHUNK_QUERY_COLS], required_count, excluded_mask)` (#019).

    Eliminates per-call `QueryState` & `List[Int]` allocations in `for_each1/2/3`,
    `par_for_each1/2/3`, `snapshot_prev_global_transforms`, and ad-hoc systems while
    validating against `World.archetype_generation` in O(1).
    """
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ecs.QueryCache")
    var _slot: List[_QueryCacheInner]

    def __init__(out self):
        self._slot = List[_QueryCacheInner](capacity=1)
        self._slot.append(_QueryCacheInner())

    def __init__(out self, *, copy: Self):
        self._slot = List[_QueryCacheInner](capacity=1)
        if len(copy._slot) > 0:
            self._slot.append(copy._slot[0].copy())
        else:
            self._slot.append(_QueryCacheInner())

    @always_inline
    def _inner_addr(self) -> Int:
        return Int(self._slot.unsafe_ptr())

    def entry_count(self) -> Int:
        if len(self._slot) == 0:
            return 0
        var addr = self._inner_addr()
        _qc_lock(addr)
        var n = len(Pointer[_QueryCacheInner, ImmutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0].entries)
        _qc_unlock(addr)
        return n

    def hit_count(self) -> Int:
        if len(self._slot) == 0:
            return 0
        var addr = self._inner_addr()
        _qc_lock(addr)
        var n = Pointer[_QueryCacheInner, ImmutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0].hits
        _qc_unlock(addr)
        return n

    def miss_count(self) -> Int:
        if len(self._slot) == 0:
            return 0
        var addr = self._inner_addr()
        _qc_lock(addr)
        var n = Pointer[_QueryCacheInner, ImmutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0].misses
        _qc_unlock(addr)
        return n

    def invalidate_all(self):
        if len(self._slot) == 0:
            return
        var addr = self._inner_addr()
        _qc_lock(addr)
        ref inner = Pointer[_QueryCacheInner, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
        for i in range(len(inner.entries)):
            inner.entries[i].invalidate()
        _qc_unlock(addr)

    def clear(self):
        if len(self._slot) == 0:
            return
        var addr = self._inner_addr()
        _qc_lock(addr)
        ref inner = Pointer[_QueryCacheInner, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
        inner.entries.clear()
        inner._in_use.clear()
        inner._hash_buckets.clear()
        _qc_unlock(addr)

    def checkout_into(
        self,
        mut qs: QueryState,
        required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
        required_count: Int,
        excluded_mask: ComponentBitSet = ComponentBitSet(),
    ) -> Int:
        """Thread-safe & re-entrancy-safe checkout of a cached `QueryState` slot into `qs`."""
        if len(self._slot) == 0:
            var n_req = max(0, min(required_count, MAX_CHUNK_QUERY_COLS))
            qs = QueryState(required_tids, n_req, excluded_mask)
            return -1
        return _qc_checkout_into(self._inner_addr(), qs, required_tids, required_count, excluded_mask)

    def checkout_into(
        self,
        mut qs: QueryState,
        required_tids: List[Int],
        excluded_mask: ComponentBitSet = ComponentBitSet(),
    ) -> Int:
        var arr = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        var n_req = min(len(required_tids), MAX_CHUNK_QUERY_COLS)
        for i in range(n_req):
            arr[i] = required_tids[i]
        return self.checkout_into(qs, arr, n_req, excluded_mask)

    def checkin(self, idx: Int, var qs: QueryState):
        """Returns a checked-out `QueryState` back into `entries[idx]` safely."""
        if idx < 0 or len(self._slot) == 0:
            return
        _qc_checkin(self._inner_addr(), idx, qs^)

    def get_or_create_index(
        self,
        required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
        required_count: Int,
        excluded_mask: ComponentBitSet = ComponentBitSet(),
    ) -> Int:
        if len(self._slot) == 0:
            return -1
        var addr = self._inner_addr()
        _qc_lock(addr)
        ref inner = Pointer[_QueryCacheInner, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
        var idx = _qc_get_or_create_unlocked(inner, required_tids, required_count, excluded_mask)
        _qc_unlock(addr)
        return idx

    def get_or_create_index(
        self,
        required_tids: List[Int],
        excluded_mask: ComponentBitSet = ComponentBitSet(),
    ) -> Int:
        var arr = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        var n_req = min(len(required_tids), MAX_CHUNK_QUERY_COLS)
        for i in range(n_req):
            arr[i] = required_tids[i]
        return self.get_or_create_index(arr, n_req, excluded_mask)


@fieldwise_init
struct _ParChunkDispatch(Copyable, ImplicitlyCopyable, Movable):
    var pool_addr: Int
    var slices_ptr: Int
    var user_ctx: Int
    var rt_base: Int


def _par_chunk_worker[
    body: def(ChunkView, Int, Int) thin -> None
](ctx_addr: Int, slice_idx: Int):
    """Zero-indirect-call, chunk-level-ordered parallel chunk worker (zero per-row atomics)."""
    var disp = Pointer[_ParChunkDispatch, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var worker_id = 0
    if disp.pool_addr != 0:
        ref pool = Pointer[JobPool, ImmutAnyOrigin](unsafe_from_address=disp.pool_addr)[unsafe_offset=0]
        worker_id = pool.current_thread_index()
    ref view = Pointer[ChunkView, ImmutAnyOrigin](unsafe_from_address=disp.slices_ptr)[unsafe_offset=slice_idx]
    var prev_imp = UInt64(0)
    if disp.rt_base != 0:
        var slot = _lane_order_slot_from_base(disp.rt_base, worker_id)
        prev_imp = UInt64(slot[unsafe_offset=0].load())
        slot[unsafe_offset=0].store(Int64(UInt64(view.global_offset) + 1))
    body(view, worker_id, disp.user_ctx)
    if disp.rt_base != 0:
        _lane_order_slot_from_base(disp.rt_base, worker_id)[unsafe_offset=0].store(Int64(prev_imp))


@fieldwise_init
struct _ParAdapterCtx1[C0: Component](Copyable, ImplicitlyCopyable, Movable):
    var kernel: def(Int, Int, Entity, Pointer[Self.C0, MutAnyOrigin], Int) thin -> None
    var user_ctx: Int


def _par_adapter_chunk1[C0: Component](view: ChunkView, lane: Int, ctx_addr: Int):
    var ctx = Pointer[_ParAdapterCtx1[C0], ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var kfn = ctx.kernel
    var n = view.len()
    if n <= 0:
        return
    var base_off = view.global_offset
    var uctx = ctx.user_ctx
    var ents = Pointer[Entity, ImmutAnyOrigin](unsafe_from_address=view.entities_ptr)
    if view.col_is_sparse[0] == 0:
        var stride0 = view.col_strides[0]
        var base0 = view.col_ptrs[0]
        var p0 = base0 if (base0 != 0 or stride0 != 0) else view.entities_ptr
        for r in range(n):
            kfn(
                lane,
                base_off + r,
                ents[unsafe_offset=r],
                Pointer[C0, MutAnyOrigin](unsafe_from_address=p0),
                uctx,
            )
            p0 += stride0
    else:
        for r in range(n):
            kfn(lane, base_off + r, ents[unsafe_offset=r], view.cell_ptr[C0](0, r), uctx)


@fieldwise_init
struct _ParAdapterCtx2[C0: Component, C1: Component](Copyable, ImplicitlyCopyable, Movable):
    var kernel: def(
        Int, Int, Entity, Pointer[Self.C0, MutAnyOrigin], Pointer[Self.C1, MutAnyOrigin], Int
    ) thin -> None
    var user_ctx: Int


def _par_adapter_chunk2[C0: Component, C1: Component](view: ChunkView, lane: Int, ctx_addr: Int):
    var ctx = Pointer[_ParAdapterCtx2[C0, C1], ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var kfn = ctx.kernel
    var n = view.len()
    if n <= 0:
        return
    var base_off = view.global_offset
    var uctx = ctx.user_ctx
    var ents = Pointer[Entity, ImmutAnyOrigin](unsafe_from_address=view.entities_ptr)
    if view.col_is_sparse[0] == 0 and view.col_is_sparse[1] == 0:
        var stride0 = view.col_strides[0]
        var stride1 = view.col_strides[1]
        var base0 = view.col_ptrs[0]
        var base1 = view.col_ptrs[1]
        var p0 = base0 if (base0 != 0 or stride0 != 0) else view.entities_ptr
        var p1 = base1 if (base1 != 0 or stride1 != 0) else view.entities_ptr
        for r in range(n):
            kfn(
                lane,
                base_off + r,
                ents[unsafe_offset=r],
                Pointer[C0, MutAnyOrigin](unsafe_from_address=p0),
                Pointer[C1, MutAnyOrigin](unsafe_from_address=p1),
                uctx,
            )
            p0 += stride0
            p1 += stride1
    else:
        for r in range(n):
            kfn(
                lane,
                base_off + r,
                ents[unsafe_offset=r],
                view.cell_ptr[C0](0, r),
                view.cell_ptr[C1](1, r),
                uctx,
            )


@fieldwise_init
struct _ParAdapterCtx3[C0: Component, C1: Component, C2: Component](Copyable, ImplicitlyCopyable, Movable):
    var kernel: def(
        Int,
        Int,
        Entity,
        Pointer[Self.C0, MutAnyOrigin],
        Pointer[Self.C1, MutAnyOrigin],
        Pointer[Self.C2, MutAnyOrigin],
        Int,
    ) thin -> None
    var user_ctx: Int


def _par_adapter_chunk3[C0: Component, C1: Component, C2: Component](
    view: ChunkView, lane: Int, ctx_addr: Int
):
    var ctx = Pointer[_ParAdapterCtx3[C0, C1, C2], ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var kfn = ctx.kernel
    var n = view.len()
    if n <= 0:
        return
    var base_off = view.global_offset
    var uctx = ctx.user_ctx
    var ents = Pointer[Entity, ImmutAnyOrigin](unsafe_from_address=view.entities_ptr)
    if (
        view.col_is_sparse[0] == 0
        and view.col_is_sparse[1] == 0
        and view.col_is_sparse[2] == 0
    ):
        var stride0 = view.col_strides[0]
        var stride1 = view.col_strides[1]
        var stride2 = view.col_strides[2]
        var base0 = view.col_ptrs[0]
        var base1 = view.col_ptrs[1]
        var base2 = view.col_ptrs[2]
        var p0 = base0 if (base0 != 0 or stride0 != 0) else view.entities_ptr
        var p1 = base1 if (base1 != 0 or stride1 != 0) else view.entities_ptr
        var p2 = base2 if (base2 != 0 or stride2 != 0) else view.entities_ptr
        for r in range(n):
            kfn(
                lane,
                base_off + r,
                ents[unsafe_offset=r],
                Pointer[C0, MutAnyOrigin](unsafe_from_address=p0),
                Pointer[C1, MutAnyOrigin](unsafe_from_address=p1),
                Pointer[C2, MutAnyOrigin](unsafe_from_address=p2),
                uctx,
            )
            p0 += stride0
            p1 += stride1
            p2 += stride2
    else:
        for r in range(n):
            kfn(
                lane,
                base_off + r,
                ents[unsafe_offset=r],
                view.cell_ptr[C0](0, r),
                view.cell_ptr[C1](1, r),
                view.cell_ptr[C2](2, r),
                uctx,
            )


# ---------------------------------------------------------------------------
# World — Hybrid Archetype + SparseSet ECS Runtime
# ---------------------------------------------------------------------------

struct World(Movable):
    """Flint v6 Hybrid ECS World supporting O(1) hashed archetype transitions, inverted-index
    cached `QueryState`, zero-indirect-call arbitrary-arity `for_each_chunk`/`par_for_each_chunk`,
    sparse tags, lock-free deterministic commands, and `<0.2 ms` snapshots."""
    var entities: List[EntityRecord]
    var free_indices: List[UInt32]
    var live_entities: Int
    var current_tick: UInt32
    var components: List[ComponentInfo]
    var comp_hash_keys: List[UInt64]
    var comp_hash_vals: List[Int32]
    var table_comp_mask: ComponentBitSet
    var sparse_comp_mask: ComponentBitSet
    var comp_to_sparse: List[Int]
    var sparse_sets: List[SparseSet]
    var archetypes: List[Archetype]
    var archetype_generation: UInt64
    var _arch_hash_keys: List[UInt64]
    var _arch_hash_vals: List[Int32]
    var comp_to_archetypes: List[List[Int]]
    var chunk_rows: Int
    var restore_epoch: UInt64
    var entity_topology_epoch: UInt64
    # One-frame removal / despawn event buffers (current frame + previous frame).
    var _rm_cur_ent: List[Entity]
    var _rm_cur_tid: List[Int]
    var _rm_prev_ent: List[Entity]
    var _rm_prev_tid: List[Int]
    var _desp_cur: List[Entity]
    var _desp_prev: List[Entity]
    var track_removals: Bool
    # Pre-despawn hooks (e.g. transform hierarchy link repair), deduplicated by key.
    var _despawn_hooks: List[DespawnHookFn]
    var _despawn_hook_keys: List[UInt64]
    # Per-component lifecycle hooks (`on_add` / `on_replace` / `on_remove`), deduplicated by `(tid, key)`.
    var _on_add_hooks: List[ComponentHookFn]
    var _on_add_tids: List[Int]
    var _on_add_keys: List[UInt64]
    var _on_replace_hooks: List[ComponentHookFn]
    var _on_replace_tids: List[Int]
    var _on_replace_keys: List[UInt64]
    var _on_remove_hooks: List[ComponentHookFn]
    var _on_remove_tids: List[Int]
    var _on_remove_keys: List[UInt64]
    # Provisional Entity payload remappers keyed by component hash (`C.COMPONENT_ID`)
    var _entity_remappers: Dict[UInt64, EntityRefRemapFn]
    # Lightweight ECS (Relation, Target) pair index with optional cascade-despawn
    var _rel_edges: List[RelationEdge]
    var _rel_by_source: Dict[UInt64, List[Int]]
    var _rel_by_target: Dict[UInt64, List[Int]]
    var _active_cmd_lane: Int
    var query_cache: QueryCache
    var preserved_unknown_fields: UnknownFieldBag
    var component_unknown_fields: EntityComponentUnknownMap
    var schema_registry: SchemaRegistry

    def __init__(out self, chunk_rows: Int = DEFAULT_CHUNK_ROWS):
        self.entities = List[EntityRecord]()
        self.free_indices = List[UInt32]()
        self.live_entities = 0
        self.current_tick = 1
        self.restore_epoch = 0
        self.entity_topology_epoch = 0
        self.components = List[ComponentInfo]()
        self.comp_hash_keys = List[UInt64](length=_INITIAL_COMP_HASH_CAP, fill=0)
        self.comp_hash_vals = List[Int32](length=_INITIAL_COMP_HASH_CAP, fill=-1)
        self.table_comp_mask = ComponentBitSet()
        self.sparse_comp_mask = ComponentBitSet()
        self.comp_to_sparse = List[Int]()
        self.sparse_sets = List[SparseSet]()
        self.chunk_rows = ((max(SIMD_LANES, chunk_rows) + (SIMD_LANES - 1)) // SIMD_LANES) * SIMD_LANES
        self.archetypes = List[Archetype]()
        self.archetype_generation = 1
        self._arch_hash_keys = List[UInt64](length=_INITIAL_ARCH_HASH_CAP, fill=0)
        self._arch_hash_vals = List[Int32](length=_INITIAL_ARCH_HASH_CAP, fill=-1)
        self.comp_to_archetypes = List[List[Int]]()
        var empty_ids = List[Int]()
        var empty_sizes = List[Int]()
        self.archetypes.append(Archetype(0, ComponentBitSet(), empty_ids, empty_sizes, self.chunk_rows))
        self._rm_cur_ent = List[Entity]()
        self._rm_cur_tid = List[Int]()
        self._rm_prev_ent = List[Entity]()
        self._rm_prev_tid = List[Int]()
        self._desp_cur = List[Entity]()
        self._desp_prev = List[Entity]()
        self.track_removals = True
        self._despawn_hooks = List[DespawnHookFn]()
        self._despawn_hook_keys = List[UInt64]()
        self._on_add_hooks = List[ComponentHookFn]()
        self._on_add_tids = List[Int]()
        self._on_add_keys = List[UInt64]()
        self._on_replace_hooks = List[ComponentHookFn]()
        self._on_replace_tids = List[Int]()
        self._on_replace_keys = List[UInt64]()
        self._on_remove_hooks = List[ComponentHookFn]()
        self._on_remove_tids = List[Int]()
        self._on_remove_keys = List[UInt64]()
        self._entity_remappers = Dict[UInt64, EntityRefRemapFn]()
        self._rel_edges = List[RelationEdge]()
        self._rel_by_source = Dict[UInt64, List[Int]]()
        self._rel_by_target = Dict[UInt64, List[Int]]()
        self._active_cmd_lane = 0
        self.query_cache = QueryCache()
        self.preserved_unknown_fields = UnknownFieldBag()
        self.component_unknown_fields = EntityComponentUnknownMap()
        self.schema_registry = SchemaRegistry()
        self._index_archetype(0)

    def __deinit__(deinit self):
        self._drop_all_live_components()

    @always_inline
    def keep_alive(self):
        """Anchors `World` and its chunk/sparse buffers past a parallel `JobPool` barrier."""
        var anchor = len(self.archetypes) ^ len(self.sparse_sets) ^ Int(Pointer(to=self))
        _ = anchor

    def _drop_all_live_components(mut self):
        for a in range(len(self.archetypes)):
            ref arch = self.archetypes[a]
            for ch in range(len(arch.chunks)):
                ref chunk = arch.chunks[ch]
                for c in range(len(arch.comp_type_ids)):
                    var tid = arch.comp_type_ids[c]
                    var info = self.components[tid]
                    if info.byte_size > 0 and not info.is_trivial_pod:
                        var base = chunk.column_ptr(c)
                        for r in range(chunk.count):
                            info.drop_at(base + r * info.byte_size)
                chunk.count = 0
                chunk.entities.clear()
        for s in range(len(self.sparse_sets)):
            var tid = self.sparse_sets[s].type_id
            self.sparse_sets[s].clear_with_drop(self.components[tid])

    def clear_entities(mut self):
        """Destroys all live entities and their components while preserving registered component types."""
        self._drop_all_live_components()
        for a in range(len(self.archetypes)):
            self.archetypes[a].chunks.clear()
        self.entities.clear()
        self.free_indices.clear()
        self.live_entities = 0
        self._rel_edges.clear()
        self._rel_by_source.clear()
        self._rel_by_target.clear()
        self.current_tick += 1
        self.entity_topology_epoch += 1

    @always_inline
    def entity_count(self) -> Int:
        return self.live_entities

    @always_inline
    def archetype_count(self) -> Int:
        return len(self.archetypes)

    def total_chunk_count(self) -> Int:
        var n = 0
        for a in range(len(self.archetypes)):
            n += len(self.archetypes[a].chunks)
        return n

    def _reclaim_empty_chunk(mut self, arch_id: Int, ch_idx: Int):
        """Reclaims an empty `ArchetypeChunk` via swap-pop so slab memory does not leak on despawn."""
        if ch_idx < 0 or ch_idx >= len(self.archetypes[arch_id].chunks):
            return
        if self.archetypes[arch_id].chunks[ch_idx].count != 0:
            self.archetypes[arch_id].note_chunk_has_space(ch_idx)
            return
        var last_ch = len(self.archetypes[arch_id].chunks) - 1
        if ch_idx < last_ch:
            var moved_chunk = self.archetypes[arch_id].chunks.pop()
            for r in range(moved_chunk.count):
                var e = moved_chunk.entities[r]
                self.entities[Int(e.index)].chunk_idx = Int32(ch_idx)
            self.archetypes[arch_id].chunks[ch_idx] = moved_chunk^
            self.archetypes[arch_id].note_chunk_has_space(ch_idx)
        else:
            _ = self.archetypes[arch_id].chunks.pop()
            self.archetypes[arch_id].note_chunk_has_space(len(self.archetypes[arch_id].chunks))

    @always_inline
    def to_entity_handle(self, entity: Entity) -> EntityHandle:
        """Converts `entity` into a `flint.core.ecs.EntityHandle` carrying its 1-based archetype ID."""
        if not self.is_alive(entity):
            return entity.to_entity_handle(0)
        var arch_hint = Int(self.entities[Int(entity.index)].archetype_id) + 1
        return entity.to_entity_handle(arch_hint)

    @always_inline
    def advance_tick(mut self) -> UInt32:
        self.current_tick += 1
        if self.current_tick == 0:
            self.current_tick = 1
        return self.current_tick

    @always_inline
    def find_component_by_hash(self, comp_hash: UInt64) -> Int:
        var cap = len(self.comp_hash_vals)
        if cap == 0:
            return -1
        var mask = cap - 1
        var slot = Int(comp_hash ^ (comp_hash >> 33)) & mask
        for _ in range(cap):
            var tid = Int(self.comp_hash_vals[slot])
            if tid < 0:
                return -1
            if self.comp_hash_keys[slot] == comp_hash:
                return tid
            slot = (slot + 1) & mask
        return -1

    def _rehash_component_table(mut self, new_cap: Int):
        var cap = max(_INITIAL_COMP_HASH_CAP, new_cap)
        var new_keys = List[UInt64](length=cap, fill=0)
        var new_vals = List[Int32](length=cap, fill=-1)
        var mask = cap - 1
        for i in range(len(self.comp_hash_vals)):
            var tid = self.comp_hash_vals[i]
            if tid >= 0:
                var k = self.comp_hash_keys[i]
                var slot = Int(k ^ (k >> 33)) & mask
                while new_vals[slot] >= 0:
                    slot = (slot + 1) & mask
                new_keys[slot] = k
                new_vals[slot] = tid
        self.comp_hash_keys = new_keys^
        self.comp_hash_vals = new_vals^

    def _index_component_hash(mut self, comp_hash: UInt64, tid: Int):
        var cap = len(self.comp_hash_vals)
        if len(self.components) * 2 >= cap:
            self._rehash_component_table(max(_INITIAL_COMP_HASH_CAP, cap * 2))
            cap = len(self.comp_hash_vals)
        var mask = cap - 1
        var slot = Int(comp_hash ^ (comp_hash >> 33)) & mask
        for _ in range(cap):
            if self.comp_hash_vals[slot] < 0 or self.comp_hash_keys[slot] == comp_hash:
                self.comp_hash_keys[slot] = comp_hash
                self.comp_hash_vals[slot] = Int32(tid)
                return
            slot = (slot + 1) & mask

    def register_component[C: Component](mut self) -> Int:
        """Idempotently registers `C` and returns its dense component type ID."""
        var existing = self.find_component_by_hash(C.COMPONENT_ID)
        if existing >= 0:
            return existing
        var tid = len(self.components)
        comptime is_triv = C.__copy_ctor_is_trivial and C.__move_ctor_is_trivial and C.__del__is_trivial
        var cfn: _CopyInitFn = _noop_copy_init
        var mfn: _MoveInitFn = _noop_move_init
        var dfn: _DropFn = _noop_drop
        if not is_triv:
            cfn = _raw_copy_init[C]
            mfn = _raw_move_init[C]
            dfn = _raw_destroy[C]
        var mode = C.STORAGE_MODE
        var bsz = size_of[C]()
        var aln = max(1, align_of[C]())
        self.components.append(
            ComponentInfo(
                tid,
                C.COMPONENT_ID,
                bsz,
                aln,
                mode,
                is_triv,
                cfn,
                mfn,
                dfn,
                False,
                _noop_bin_write,
                _noop_bin_read,
            )
        )
        if mode == STORAGE_SPARSE:
            self.sparse_comp_mask.set(tid)
            var sidx = len(self.sparse_sets)
            self.comp_to_sparse.append(sidx)
            self.sparse_sets.append(SparseSet(tid, bsz))
        else:
            self.comp_to_sparse.append(-1)
            self.table_comp_mask.set(tid)
        self.comp_to_archetypes.append(List[Int]())
        self._index_component_hash(C.COMPONENT_ID, tid)
        return tid

    def set_component_binary_hooks(mut self, type_id: Int, write_fn: _BinWriteFn, read_fn: _BinReadFn):
        """Registers custom binary hooks for components holding heap handles (`String`, `List`)."""
        if type_id >= 0 and type_id < len(self.components):
            self.components[type_id].has_custom_bin = True
            self.components[type_id].bin_write_fn = write_fn
            self.components[type_id].bin_read_fn = read_fn

    def register_schema[C: Component & Defaultable](
        mut self,
        name: String = "",
        schema_version: Int = 1,
        min_reader_version: Int = 1,
    ) -> Int:
        """Registers `C` in both `World` and `self.schema_registry` so `snapshot_blob`/`restore_blob`
        encode/decode `C` as schema-versioned `mode_tag == 3` TLV columns with default construction
        and forward/backward schema evolution (#023)."""
        var tid = self.register_component[C]()
        _ = self.schema_registry.register_defaultable_with_hash[C](
            C.COMPONENT_ID, name, schema_version, min_reader_version
        )
        return tid

    def register_schema_pod[C: Component](
        mut self,
        name: String = "",
        schema_version: Int = 1,
        min_reader_version: Int = 1,
    ) -> Int:
        """Registers a POD `Component` in both `World` and `self.schema_registry` (`mode_tag == 3`)."""
        var tid = self.register_component[C]()
        _ = self.schema_registry.register_with_hash[C](
            C.COMPONENT_ID, name, schema_version, min_reader_version
        )
        return tid

    def has_schema[C: Component](self) -> Bool:
        return self.schema_registry.has_hash(C.COMPONENT_ID)

    def register_pod_component(
        mut self,
        comp_hash: UInt64,
        byte_size: Int,
        alignment: Int = 8,
        storage_mode: Int = STORAGE_TABLE,
    ) -> Int:
        """Registers a POD component by runtime metadata (safe across `.so` plugin reloads)."""
        var bsz = max(0, byte_size)
        var existing = self.find_component_by_hash(comp_hash)
        if existing >= 0:
            if (
                self.components[existing].byte_size != bsz
                or self.components[existing].storage_mode != storage_mode
            ):
                return -1
            return existing
        var tid = len(self.components)
        var aln = max(1, alignment)
        self.components.append(
            ComponentInfo(
                tid,
                comp_hash,
                bsz,
                aln,
                storage_mode,
                True,
                _noop_copy_init,
                _noop_move_init,
                _noop_drop,
                False,
                _noop_bin_write,
                _noop_bin_read,
            )
        )
        if storage_mode == STORAGE_SPARSE:
            self.sparse_comp_mask.set(tid)
            var sidx = len(self.sparse_sets)
            self.comp_to_sparse.append(sidx)
            self.sparse_sets.append(SparseSet(tid, bsz))
        else:
            self.comp_to_sparse.append(-1)
            self.table_comp_mask.set(tid)
        self.comp_to_archetypes.append(List[Int]())
        self._index_component_hash(comp_hash, tid)
        return tid

    def migrate_pod_component(
        mut self,
        tid: Int,
        new_byte_size: Int,
        new_alignment: Int,
        src_offsets: List[Int],
        dst_offsets: List[Int],
        field_sizes: List[Int],
    ) -> Int:
        """Migrates a registered trivial-POD component `tid` to `(new_byte_size, new_alignment)`
        in-place across all live archetypes or sparse sets, remapping matching fields by offset
        and zero-initializing new fields. Returns number of live entities migrated, or `-1` on error."""
        if tid < 0 or tid >= len(self.components):
            return -1
        var old_info = self.components[tid]
        if not old_info.is_trivial_pod:
            return -1
        var old_sz = old_info.byte_size
        var new_sz = max(0, new_byte_size)
        var new_aln = max(1, new_alignment)
        var n_maps = min(len(src_offsets), min(len(dst_offsets), len(field_sizes)))
        var migrated = 0

        if old_info.storage_mode == STORAGE_SPARSE:
            var sidx = self.comp_to_sparse[tid]
            if sidx >= 0 and sidx < len(self.sparse_sets):
                ref sset = self.sparse_sets[sidx]
                var live_n = len(sset.dense_entities)
                var old_ptr = sset.data_ptr
                var new_ptr = 0
                var new_cap = 0
                var new_bytes = 0
                if new_sz > 0 and live_n > 0:
                    new_cap = max(64, live_n)
                    new_bytes = ((new_cap * new_sz) + (CHUNK_ALIGN - 1)) & ~(CHUNK_ALIGN - 1)
                    new_ptr = external_call["aligned_alloc", Int](CHUNK_ALIGN, new_bytes)
                    if new_ptr == 0:
                        return -1
                    _ = external_call["memset", Int](new_ptr, Int32(0), new_bytes)
                    if old_ptr != 0 and old_sz > 0:
                        for r in range(live_n):
                            var s_row = old_ptr + r * old_sz
                            var d_row = new_ptr + r * new_sz
                            for fi in range(n_maps):
                                var fs = field_sizes[fi]
                                var so = src_offsets[fi]
                                var do_ = dst_offsets[fi]
                                if fs > 0 and so >= 0 and so + fs <= old_sz and do_ >= 0 and do_ + fs <= new_sz:
                                    _ = external_call["memcpy", Int](d_row + do_, s_row + so, fs)
                    migrated = live_n
                if old_ptr != 0:
                    external_call["free", NoneType](old_ptr)
                sset.data_ptr = new_ptr
                sset.data_capacity = new_cap
                sset.elem_size = new_sz
                sset.charge = MemCharge(MEM_ENTITIES, new_bytes)
        else:
            for a in range(len(self.archetypes)):
                var col_idx = self.archetypes[a].col_index(tid)
                if col_idx < 0:
                    continue
                self.archetypes[a].col_elem_sizes[col_idx] = new_sz
                var num_chunks = len(self.archetypes[a].chunks)
                var num_cols = len(self.archetypes[a].comp_type_ids)
                for ch_i in range(num_chunks):
                    var new_chunk = ArchetypeChunk(
                        self.archetypes[a].comp_type_ids,
                        self.archetypes[a].col_elem_sizes,
                        self.archetypes[a].chunk_rows,
                    )
                    if new_chunk.slab_ptr == 0 and new_sz > 0:
                        return -1
                    ref old_ch = self.archetypes[a].chunks[ch_i]
                    var cnt = old_ch.count
                    new_chunk.count = cnt
                    for r in range(cnt):
                        new_chunk.entities.append(old_ch.entities[r])
                    for c in range(num_cols):
                        var c_tid = self.archetypes[a].comp_type_ids[c]
                        var c_info = self.components[c_tid]
                        var src_col = old_ch.column_ptr(c)
                        var dst_col = new_chunk.column_ptr(c)
                        if c == col_idx:
                            if src_col != 0 and dst_col != 0 and old_sz > 0 and new_sz > 0:
                                for r in range(cnt):
                                    var s_row = src_col + r * old_sz
                                    var d_row = dst_col + r * new_sz
                                    for fi in range(n_maps):
                                        var fs = field_sizes[fi]
                                        var so = src_offsets[fi]
                                        var do_ = dst_offsets[fi]
                                        if fs > 0 and so >= 0 and so + fs <= old_sz and do_ >= 0 and do_ + fs <= new_sz:
                                            _ = external_call["memcpy", Int](d_row + do_, s_row + so, fs)
                        else:
                            if c_info.byte_size > 0 and src_col != 0 and dst_col != 0:
                                for r in range(cnt):
                                    c_info.move_at(
                                        dst_col + r * c_info.byte_size,
                                        src_col + r * c_info.byte_size,
                                    )
                    var n_ticks = min(len(old_ch.changed_ticks), len(new_chunk.changed_ticks))
                    for ti in range(n_ticks):
                        new_chunk.changed_ticks[ti] = old_ch.changed_ticks[ti]
                    old_ch.count = 0
                    self.archetypes[a].chunks[ch_i] = new_chunk^
                    migrated += cnt

        self.components[tid].byte_size = new_sz
        self.components[tid].alignment = new_aln
        return migrated

    def _prepare_raw_pod_dst(mut self, entity: Entity, tid: Int) -> Tuple[Bool, Int]:
        """Allocates or prepares destination cell for POD component `tid` on `entity`, returning `(ok, dst_ptr)`."""
        if tid < 0 or tid >= len(self.components) or not self.is_alive(entity):
            return (False, 0)
        var info = self.components[tid]
        var idx = Int(entity.index)
        if info.storage_mode == STORAGE_SPARSE:
            var sidx = self.comp_to_sparse[tid]
            var dst_ptr = self.sparse_sets[sidx].insert_uninit(entity, info, self.current_tick)
            if info.byte_size > 0 and dst_ptr == 0:
                return (False, 0)
            self.entities[idx].sparse_mask.set(tid)
            return (True, dst_ptr if info.byte_size > 0 else 0)
        var src_arch = Int(self.entities[idx].archetype_id)
        var src_ch = Int(self.entities[idx].chunk_idx)
        var src_row = Int(self.entities[idx].row_in_chunk)
        var existing_col = self.archetypes[src_arch].col_index(tid)
        if existing_col >= 0:
            var cell = self.archetypes[src_arch].chunks[src_ch].cell_ptr(existing_col, src_row)
            if info.byte_size > 0:
                if cell == 0:
                    return (False, 0)
                info.drop_at(cell)
            self.archetypes[src_arch].chunks[src_ch].mark_changed(existing_col, src_row, self.current_tick)
            return (True, cell if info.byte_size > 0 else 0)
        var dst_arch = self._next_archetype_add(src_arch, tid)
        var dst_loc = self._move_entity_archetype(entity, src_arch, src_ch, src_row, dst_arch, -1)
        if dst_loc[0] < 0 or dst_loc[1] < 0:
            return (False, 0)
        var dst_col = self.archetypes[dst_arch].col_index(tid)
        var cell = self.archetypes[dst_arch].chunks[dst_loc[0]].cell_ptr(dst_col, dst_loc[1]) if info.byte_size > 0 else 0
        self.archetypes[dst_arch].chunks[dst_loc[0]].mark_changed(dst_col, dst_loc[1], self.current_tick)
        return (True, cell)

    def insert_raw_pod(mut self, entity: Entity, tid: Int, src_ptr: Int) -> Bool:
        """Inserts or overwrites a POD component `tid` on `entity` from `src_ptr`."""
        var res = self._prepare_raw_pod_dst(entity, tid)
        if not res[0]:
            return False
        var byte_size = self.components[tid].byte_size
        if byte_size > 0:
            if src_ptr != 0:
                _ = external_call["memcpy", Int](res[1], src_ptr, byte_size)
            else:
                _ = external_call["memset", Int](res[1], Int32(0), byte_size)
        return True

    def insert_raw_pod_bytes(mut self, entity: Entity, tid: Int, data: Span[UInt8, _]) -> Bool:
        """Inserts or overwrites a POD component `tid` on `entity` from an origin-tracked `Span[UInt8]`."""
        if tid < 0 or tid >= len(self.components) or not self.is_alive(entity):
            return False
        var byte_size = self.components[tid].byte_size
        if byte_size > 0 and len(data) < byte_size:
            return False
        var res = self._prepare_raw_pod_dst(entity, tid)
        if not res[0]:
            return False
        if byte_size > 0:
            var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=res[1])
            for i in range(byte_size):
                dst[unsafe_offset=i] = data[i]
        return True

    def insert_schema_tlv_raw(
        mut self,
        entity: Entity,
        comp_hash: UInt64,
        raw_tlv: List[UInt8],
        mut preserved_unknown: UnknownFieldBag,
        reader_version: Int = -1,
    ) raises -> Bool:
        """Inserts or updates a `SchemaRegistry`-registered component on `entity` from a TLV payload (#023).

        Returns False if `comp_hash` is not registered in this `World` or `self.schema_registry`.
        """
        var tid = self.find_component_by_hash(comp_hash)
        if tid < 0 or not self.is_alive(entity):
            return False
        if not self.schema_registry.has_hash(comp_hash) or not self.schema_registry.can_default_init_by_hash(comp_hash):
            return False
        var byte_size = self.components[tid].byte_size
        var res = self._prepare_raw_pod_dst(entity, tid)
        if not res[0]:
            return False
        if byte_size > 0:
            if not self.schema_registry.default_init_by_hash(comp_hash, res[1]):
                return False
            _ = self.schema_registry.decode_raw_by_hash(
                comp_hash, raw_tlv, res[1], preserved_unknown, reader_version
            )
        self.component_unknown_fields.set(entity.to_bits(), comp_hash, preserved_unknown)
        return True

    def set_component_unknown_fields(mut self, entity: Entity, comp_hash: UInt64, bag: UnknownFieldBag):
        """Attaches a preserved `UnknownFieldBag` to `(entity, comp_hash)` for lossless round-trip (#023)."""
        if self.is_alive(entity):
            self.component_unknown_fields.set(entity.to_bits(), comp_hash, bag)

    def get_component_unknown_fields(self, entity: Entity, comp_hash: UInt64) -> UnknownFieldBag:
        """Returns the preserved `UnknownFieldBag` attached to `(entity, comp_hash)` (empty if none, #023)."""
        if not self.is_alive(entity):
            return UnknownFieldBag()
        return self.component_unknown_fields.get(entity.to_bits(), comp_hash)

    def component_unknown_field_count(self) -> Int:
        """Returns the number of `(entity, comp_hash)` slots holding preserved unknown TLV fields (#023)."""
        return self.component_unknown_fields.count()

    def has_by_type_id(self, entity: Entity, tid: Int) -> Bool:
        if tid < 0 or tid >= len(self.components) or not self.is_alive(entity):
            return False
        ref rec = self.entities[Int(entity.index)]
        if self.components[tid].storage_mode == STORAGE_SPARSE:
            return rec.sparse_mask.test(tid)
        return self.archetypes[Int(rec.archetype_id)].table_mask.test(tid)

    def get_raw_ptr(self, entity: Entity, tid: Int) -> Int:
        if tid < 0 or tid >= len(self.components) or not self.is_alive(entity):
            return 0
        ref rec = self.entities[Int(entity.index)]
        var info = self.components[tid]
        if info.storage_mode == STORAGE_SPARSE:
            if not rec.sparse_mask.test(tid):
                return 0
            var sidx = self.comp_to_sparse[tid]
            var di = self.sparse_sets[sidx].dense_index_of(entity.index)
            return self.sparse_sets[sidx].value_ptr(di) if di >= 0 else 0
        var arch_id = Int(rec.archetype_id)
        var col = self.archetypes[arch_id].col_index(tid)
        if col < 0:
            return 0
        var addr = self.archetypes[arch_id].chunks[Int(rec.chunk_idx)].cell_ptr(col, Int(rec.row_in_chunk))
        if addr == 0 and info.byte_size == 0:
            addr = Int(Pointer(to=self.entities))
        return addr

    def get_raw_ptr_mut(mut self, entity: Entity, tid: Int) -> Int:
        if tid < 0 or tid >= len(self.components) or not self.is_alive(entity):
            return 0
        var idx = Int(entity.index)
        var info = self.components[tid]
        if info.storage_mode == STORAGE_SPARSE:
            if not self.entities[idx].sparse_mask.test(tid):
                return 0
            var sidx = self.comp_to_sparse[tid]
            var di = self.sparse_sets[sidx].dense_index_of(entity.index)
            if di < 0:
                return 0
            self.sparse_sets[sidx].changed_ticks[di] = self.current_tick
            return self.sparse_sets[sidx].value_ptr(di)
        var arch_id = Int(self.entities[idx].archetype_id)
        var ch = Int(self.entities[idx].chunk_idx)
        var row = Int(self.entities[idx].row_in_chunk)
        var col = self.archetypes[arch_id].col_index(tid)
        if col < 0:
            return 0
        self.archetypes[arch_id].chunks[ch].mark_changed(col, row, self.current_tick)
        var addr = self.archetypes[arch_id].chunks[ch].cell_ptr(col, row)
        if addr == 0 and info.byte_size == 0:
            addr = Int(Pointer(to=self.entities))
        return addr

    @always_inline
    def component_id[C: Component](self) -> Int:
        return self.find_component_by_hash(C.COMPONENT_ID)

    def bit_for[C: Component](mut self) -> ComponentBitSet:
        var tid = self.register_component[C]()
        return ComponentBitSet().with_bit(tid)

    @always_inline
    def is_alive(self, entity: Entity) -> Bool:
        if not entity.valid() or entity.is_provisional():
            return False
        var idx = Int(entity.index)
        if idx < 0 or idx >= len(self.entities):
            return False
        ref rec = self.entities[idx]
        return rec.alive and rec.generation == entity.generation

    def spawn_empty(mut self) -> Entity:
        """Spawns a live entity in the empty root archetype `0`."""
        var ch_idx = self.archetypes[0].ensure_chunk_with_space()
        if ch_idx < 0:
            return NULL_ENTITY
        var reused = len(self.free_indices) > 0
        var idx: UInt32
        var gen: UInt32
        if reused:
            # Pop lowest-index free slot if LIFO/sorted; deterministic across identical playback
            idx = self.free_indices.pop()
            gen = self.entities[Int(idx)].generation
        else:
            idx = UInt32(len(self.entities))
            gen = 1
            self.entities.append(EntityRecord(1, False, 0, 0, 0, ComponentBitSet()))
        var entity = Entity(idx, gen)
        var row = self.archetypes[0].chunks[ch_idx].push_uninit_row(entity, self.current_tick)
        if row < 0:
            if reused:
                self.free_indices.append(idx)
            else:
                _ = self.entities.pop()
            return NULL_ENTITY
        self.entities[Int(idx)] = EntityRecord(
            gen, True, 0, Int32(ch_idx), Int32(row), ComponentBitSet()
        )
        self.live_entities += 1
        self.entity_topology_epoch += 1
        return entity

    def spawn(mut self) -> Entity:
        return self.spawn_empty()

    # ---- Removal / Despawn Events & Despawn Hooks ----

    def _record_removed(mut self, entity: Entity, tid: Int):
        if not self.track_removals:
            return
        if len(self._rm_cur_ent) >= REMOVAL_EVENT_SOFT_CAP:
            swap(self._rm_prev_ent, self._rm_cur_ent)
            swap(self._rm_prev_tid, self._rm_cur_tid)
            self._rm_cur_ent.clear()
            self._rm_cur_tid.clear()
        self._rm_cur_ent.append(entity)
        self._rm_cur_tid.append(tid)

    def _record_despawned(mut self, entity: Entity):
        if not self.track_removals:
            return
        if len(self._desp_cur) >= REMOVAL_EVENT_SOFT_CAP:
            swap(self._desp_prev, self._desp_cur)
            self._desp_cur.clear()
        self._desp_cur.append(entity)

    def update_removal_events(mut self):
        """Ends a frame for removal events: this frame's events become the previous frame's and the
        previous frame's are dropped. `EngineApp.step_one_frame` calls it once per frame, so an event
        is visible to every system for one full frame after it happened."""
        swap(self._rm_prev_ent, self._rm_cur_ent)
        swap(self._rm_prev_tid, self._rm_cur_tid)
        swap(self._desp_prev, self._desp_cur)
        self._rm_cur_ent.clear()
        self._rm_cur_tid.clear()
        self._desp_cur.clear()

    def clear_removal_events(mut self):
        self._rm_cur_ent.clear()
        self._rm_cur_tid.clear()
        self._rm_prev_ent.clear()
        self._rm_prev_tid.clear()
        self._desp_cur.clear()
        self._desp_prev.clear()

    def removed_by_type_id(self, tid: Int) -> List[Entity]:
        """Entities that lost component `tid` (by `remove` or `despawn`) this frame or last frame,
        oldest first. Despawned entities are no longer alive; removed-only ones still are."""
        var out = List[Entity]()
        if tid < 0:
            return out^
        for i in range(len(self._rm_prev_ent)):
            if self._rm_prev_tid[i] == tid:
                out.append(self._rm_prev_ent[i])
        for i in range(len(self._rm_cur_ent)):
            if self._rm_cur_tid[i] == tid:
                out.append(self._rm_cur_ent[i])
        return out^

    def removed[C: Component](self) -> List[Entity]:
        """`Removed<C>`: entities that lost `C` this frame or last frame (see `removed_by_type_id`)."""
        return self.removed_by_type_id(self.find_component_by_hash(C.COMPONENT_ID))

    def despawned_entities(self) -> List[Entity]:
        """Entities despawned this frame or last frame, oldest first (handles are already dead)."""
        var out = List[Entity](capacity=len(self._desp_prev) + len(self._desp_cur))
        for i in range(len(self._desp_prev)):
            out.append(self._desp_prev[i])
        for i in range(len(self._desp_cur)):
            out.append(self._desp_cur[i])
        return out^

    def was_despawned(self, entity: Entity) -> Bool:
        for i in range(len(self._desp_cur)):
            if self._desp_cur[i] == entity:
                return True
        for i in range(len(self._desp_prev)):
            if self._desp_prev[i] == entity:
                return True
        return False

    def add_despawn_hook(mut self, key: UInt64, hook: DespawnHookFn) -> Bool:
        """Registers `hook` to run at the start of every `despawn` (while the entity is still alive).
        Idempotent per `key`; returns False when `key` was already registered."""
        for i in range(len(self._despawn_hook_keys)):
            if self._despawn_hook_keys[i] == key:
                return False
        self._despawn_hook_keys.append(key)
        self._despawn_hooks.append(hook)
        return True

    def has_despawn_hook(self, key: UInt64) -> Bool:
        for i in range(len(self._despawn_hook_keys)):
            if self._despawn_hook_keys[i] == key:
                return True
        return False

    def register_on_add_hook[C: Component](mut self, key: UInt64, hook: ComponentHookFn):
        """Registers an `on_add` lifecycle callback for component `C`, deduplicated by `(C, key)`."""
        var tid = self.register_component[C]()
        if tid < 0:
            return
        for i in range(len(self._on_add_keys)):
            if self._on_add_tids[i] == tid and self._on_add_keys[i] == key:
                return
        self._on_add_hooks.append(hook)
        self._on_add_tids.append(tid)
        self._on_add_keys.append(key)

    def register_on_replace_hook[C: Component](mut self, key: UInt64, hook: ComponentHookFn):
        """Registers an `on_replace` lifecycle callback fired when `insert[C]` overwrites an existing component."""
        var tid = self.register_component[C]()
        if tid < 0:
            return
        for i in range(len(self._on_replace_keys)):
            if self._on_replace_tids[i] == tid and self._on_replace_keys[i] == key:
                return
        self._on_replace_hooks.append(hook)
        self._on_replace_tids.append(tid)
        self._on_replace_keys.append(key)

    def register_on_remove_hook[C: Component](mut self, key: UInt64, hook: ComponentHookFn):
        """Registers an `on_remove` lifecycle callback for component `C`, deduplicated by `(C, key)`."""
        var tid = self.register_component[C]()
        if tid < 0:
            return
        for i in range(len(self._on_remove_keys)):
            if self._on_remove_tids[i] == tid and self._on_remove_keys[i] == key:
                return
        self._on_remove_hooks.append(hook)
        self._on_remove_tids.append(tid)
        self._on_remove_keys.append(key)

    def register_entity_ref_remapper[C: Component](mut self, remap_fn: EntityRefRemapFn):
        """Registers a payload remapper for component `C` so provisional `Entity` handles inside `C`
        are remapped automatically during `World.flush_commands`."""
        _ = self.register_component[C]()
        self._entity_remappers[C.COMPONENT_ID] = remap_fn

    def register_entity_ref_remapper_by_hash(mut self, component_hash: UInt64, remap_fn: EntityRefRemapFn):
        self._entity_remappers[component_hash] = remap_fn

    @always_inline
    def active_cmd_lane(self) -> Int:
        return self._active_cmd_lane

    @always_inline
    def set_active_cmd_lane(mut self, lane: Int):
        self._active_cmd_lane = max(0, lane)

    # ---- Lightweight ECS (Relation, Target) Pair Index ----

    def add_relation(
        mut self,
        source: Entity,
        relation_id: UInt64,
        target: Entity,
        cascade_despawn: Bool = False,
    ) -> Bool:
        """Links `source -(relation_id)-> target` in the ECS relation pair index.
        When `cascade_despawn=True`, despawning `target` automatically despawns `source`."""
        if not self.is_alive(source) or not self.is_alive(target):
            return False
        var s_bits = source.to_bits()
        var t_bits = target.to_bits()
        var s_opt = self._rel_by_source.get(s_bits)
        if s_opt:
            ref lst = s_opt.value()
            for i in range(len(lst)):
                var ei = lst[i]
                if ei >= 0 and ei < len(self._rel_edges):
                    ref edge = self._rel_edges[ei]
                    if edge.alive and edge.relation_id == relation_id and edge.target == target:
                        edge.cascade_despawn = cascade_despawn
                        return True
        var eidx = len(self._rel_edges)
        self._rel_edges.append(RelationEdge(source, relation_id, target, cascade_despawn, True))
        if s_opt:
            var nl = s_opt.value().copy()
            nl.append(eidx)
            self._rel_by_source[s_bits] = nl^
        else:
            var nl = List[Int](capacity=4)
            nl.append(eidx)
            self._rel_by_source[s_bits] = nl^
        var t_opt = self._rel_by_target.get(t_bits)
        if t_opt:
            var tl = t_opt.value().copy()
            tl.append(eidx)
            self._rel_by_target[t_bits] = tl^
        else:
            var tl = List[Int](capacity=4)
            tl.append(eidx)
            self._rel_by_target[t_bits] = tl^
        return True

    @staticmethod
    def _rel_idx_remove(mut map: Dict[UInt64, List[Int]], key: UInt64, edge_idx: Int):
        var opt = map.get(key)
        if not opt:
            return
        var lst = opt.value().copy()
        var kept = List[Int](capacity=len(lst))
        for i in range(len(lst)):
            if lst[i] != edge_idx:
                kept.append(lst[i])
        if len(kept) == 0:
            _ = map.pop(key, List[Int]())
        else:
            map[key] = kept^

    @staticmethod
    def _rel_idx_replace(mut map: Dict[UInt64, List[Int]], key: UInt64, old_idx: Int, new_idx: Int):
        var opt = map.get(key)
        if not opt:
            return
        var lst = opt.value().copy()
        var changed = False
        for i in range(len(lst)):
            if lst[i] == old_idx:
                lst[i] = new_idx
                changed = True
        if changed:
            map[key] = lst^

    def _remove_rel_edge_at(mut self, ei: Int):
        """Swap-pops relation edge `ei` out of `_rel_edges` and updates both adjacency indexes
        so zero dead tombstones accumulate in `_rel_edges`, `_rel_by_source`, or `_rel_by_target`."""
        var n = len(self._rel_edges)
        if ei < 0 or ei >= n:
            return
        var dead = self._rel_edges[ei]
        Self._rel_idx_remove(self._rel_by_source, dead.source.to_bits(), ei)
        Self._rel_idx_remove(self._rel_by_target, dead.target.to_bits(), ei)
        var last = n - 1
        if ei < last:
            var moved = self._rel_edges.pop()
            self._rel_edges[ei] = moved
            Self._rel_idx_replace(self._rel_by_source, moved.source.to_bits(), last, ei)
            Self._rel_idx_replace(self._rel_by_target, moved.target.to_bits(), last, ei)
        else:
            _ = self._rel_edges.pop()

    def remove_relation(mut self, source: Entity, relation_id: UInt64, target: Entity) -> Bool:
        """Removes the `(source, relation_id, target)` relation edge if present and compacts storage."""
        var s_bits = source.to_bits()
        var removed = False
        while True:
            var s_opt = self._rel_by_source.get(s_bits)
            if not s_opt:
                break
            var match_ei = -1
            ref lst = s_opt.value()
            for i in range(len(lst)):
                var ei = lst[i]
                if ei >= 0 and ei < len(self._rel_edges):
                    ref edge = self._rel_edges[ei]
                    if edge.alive and edge.relation_id == relation_id and edge.target == target:
                        match_ei = ei
                        break
            if match_ei < 0:
                break
            self._remove_rel_edge_at(match_ei)
            removed = True
        return removed

    def has_relation(self, source: Entity, relation_id: UInt64, target: Entity) -> Bool:
        if not self.is_alive(source) or not self.is_alive(target):
            return False
        var s_opt = self._rel_by_source.get(source.to_bits())
        if not s_opt:
            return False
        ref lst = s_opt.value()
        for i in range(len(lst)):
            var ei = lst[i]
            if ei >= 0 and ei < len(self._rel_edges):
                ref edge = self._rel_edges[ei]
                if edge.alive and edge.relation_id == relation_id and edge.target == target:
                    return True
        return False

    def targets_of(self, source: Entity, relation_id: UInt64) -> List[Entity]:
        """Returns all live `target` entities linked from `source` via `relation_id`."""
        var out = List[Entity]()
        if not self.is_alive(source):
            return out^
        var s_opt = self._rel_by_source.get(source.to_bits())
        if not s_opt:
            return out^
        ref lst = s_opt.value()
        for i in range(len(lst)):
            var ei = lst[i]
            if ei >= 0 and ei < len(self._rel_edges):
                ref edge = self._rel_edges[ei]
                if edge.alive and edge.relation_id == relation_id and self.is_alive(edge.target):
                    out.append(edge.target)
        return out^

    def sources_of(self, target: Entity, relation_id: UInt64) -> List[Entity]:
        """Returns all live `source` entities linked to `target` via `relation_id`."""
        var out = List[Entity]()
        if not self.is_alive(target):
            return out^
        var t_opt = self._rel_by_target.get(target.to_bits())
        if not t_opt:
            return out^
        ref lst = t_opt.value()
        for i in range(len(lst)):
            var ei = lst[i]
            if ei >= 0 and ei < len(self._rel_edges):
                ref edge = self._rel_edges[ei]
                if edge.alive and edge.relation_id == relation_id and self.is_alive(edge.source):
                    out.append(edge.source)
        return out^

    def _collect_and_detach_relations_on_despawn(mut self, entity: Entity) -> List[Entity]:
        var cascade = List[Entity]()
        var e_bits = entity.to_bits()
        while True:
            var t_opt = self._rel_by_target.get(e_bits)
            if not t_opt or len(t_opt.value()) == 0:
                break
            var ei = t_opt.value()[len(t_opt.value()) - 1]
            if ei >= 0 and ei < len(self._rel_edges):
                var edge = self._rel_edges[ei]
                if edge.alive and edge.cascade_despawn and edge.source != entity:
                    cascade.append(edge.source)
                self._remove_rel_edge_at(ei)
            else:
                Self._rel_idx_remove(self._rel_by_target, e_bits, ei)
        while True:
            var s_opt = self._rel_by_source.get(e_bits)
            if not s_opt or len(s_opt.value()) == 0:
                break
            var ei = s_opt.value()[len(s_opt.value()) - 1]
            if ei >= 0 and ei < len(self._rel_edges):
                self._remove_rel_edge_at(ei)
            else:
                Self._rel_idx_remove(self._rel_by_source, e_bits, ei)
        return cascade^

    @always_inline
    def _fire_on_add(mut self, entity: Entity, tid: Int):
        if len(self._on_add_hooks) == 0:
            return
        var self_addr = Int(Pointer(to=self))
        for i in range(len(self._on_add_hooks)):
            if self._on_add_tids[i] == tid:
                var hook = self._on_add_hooks[i]
                hook(self_addr, entity, tid)

    @always_inline
    def _fire_on_replace(mut self, entity: Entity, tid: Int):
        if len(self._on_replace_hooks) == 0:
            return
        var self_addr = Int(Pointer(to=self))
        for i in range(len(self._on_replace_hooks)):
            if self._on_replace_tids[i] == tid:
                var hook = self._on_replace_hooks[i]
                hook(self_addr, entity, tid)

    @always_inline
    def _fire_on_remove(mut self, entity: Entity, tid: Int):
        if len(self._on_remove_hooks) == 0:
            return
        var self_addr = Int(Pointer(to=self))
        for i in range(len(self._on_remove_hooks)):
            if self._on_remove_tids[i] == tid:
                var hook = self._on_remove_hooks[i]
                hook(self_addr, entity, tid)

    def despawn(mut self, entity: Entity) -> Bool:
        if not self.is_alive(entity):
            return False
        if len(self._despawn_hooks) > 0:
            var self_addr = Int(Pointer(to=self))
            for h in range(len(self._despawn_hooks)):
                var hook = self._despawn_hooks[h]
                hook(self_addr, entity)
            if not self.is_alive(entity):
                return False
        if len(self._on_remove_hooks) > 0:
            var idx0 = Int(entity.index)
            var arch0 = Int(self.entities[idx0].archetype_id)
            var smask0 = self.entities[idx0].sparse_mask.copy()
            var n_tids = len(self.archetypes[arch0].comp_type_ids)
            var rem_tids = List[Int](capacity=n_tids)
            for c in range(n_tids):
                rem_tids.append(self.archetypes[arch0].comp_type_ids[c])
            for c in range(len(rem_tids)):
                self._fire_on_remove(entity, rem_tids[c])
            var wc0 = smask0.trimmed_word_count()
            for wi in range(wc0):
                var w = smask0.word_at(wi)
                while w != 0:
                    var stid = wi * 64 + _ctz64(w)
                    w &= w - 1
                    self._fire_on_remove(entity, stid)
            if not self.is_alive(entity):
                return False
        var idx = Int(entity.index)
        var rec_gen = self.entities[idx].generation
        var arch_id = Int(self.entities[idx].archetype_id)
        var ch_idx = Int(self.entities[idx].chunk_idx)
        var row = Int(self.entities[idx].row_in_chunk)
        var smask = self.entities[idx].sparse_mask.copy()
        self.component_unknown_fields.remove_entity(entity.to_bits())

        # Drop table components at row, then swap-remove row in chunk
        for c in range(len(self.archetypes[arch_id].comp_type_ids)):
            var tid = self.archetypes[arch_id].comp_type_ids[c]
            self._record_removed(entity, tid)
            var info = self.components[tid]
            if info.byte_size > 0:
                info.drop_at(self.archetypes[arch_id].chunks[ch_idx].cell_ptr(c, row))
        var moved = self.archetypes[arch_id].chunks[ch_idx].swap_remove_no_drop(
            row, self.current_tick, self.components
        )
        if moved.valid():
            self.entities[Int(moved.index)].row_in_chunk = Int32(row)
        self._reclaim_empty_chunk(arch_id, ch_idx)

        # Remove any sparse components attached to this entity
        var wc = smask.trimmed_word_count()
        for wi in range(wc):
            var w = smask.word_at(wi)
            while w != 0:
                var stid = wi * 64 + _ctz64(w)
                w &= w - 1
                var sidx = self.comp_to_sparse[stid]
                if sidx >= 0:
                    _ = self.sparse_sets[sidx].remove(entity.index, self.components[stid])
                    self._record_removed(entity, stid)

        var cascade_sources = self._collect_and_detach_relations_on_despawn(entity)
        self._record_despawned(entity)
        var next_gen = _next_entity_gen(rec_gen)
        self.entities[idx] = EntityRecord(next_gen, False, -1, -1, -1, ComponentBitSet())
        self.free_indices.append(entity.index)
        self.live_entities -= 1
        self.entity_topology_epoch += 1
        for ci in range(len(cascade_sources)):
            if self.is_alive(cascade_sources[ci]):
                _ = self.despawn(cascade_sources[ci])
        return True

    # ---- ArchetypeGraph O(1) Hashed Lookup, Inverted Index & Transitions ----

    def _rehash_archetype_table(mut self, new_cap: Int):
        var cap = max(_INITIAL_ARCH_HASH_CAP, new_cap)
        var new_keys = List[UInt64](length=cap, fill=0)
        var new_vals = List[Int32](length=cap, fill=-1)
        var mask = cap - 1
        for i in range(len(self._arch_hash_vals)):
            var aid = self._arch_hash_vals[i]
            if aid >= 0:
                var k = self._arch_hash_keys[i]
                var slot = Int(k ^ (k >> 33)) & mask
                while new_vals[slot] >= 0:
                    slot = (slot + 1) & mask
                new_keys[slot] = k
                new_vals[slot] = aid
        self._arch_hash_keys = new_keys^
        self._arch_hash_vals = new_vals^

    def _index_archetype(mut self, arch_id: Int):
        var cap = len(self._arch_hash_vals)
        if len(self.archetypes) * 2 >= cap:
            self._rehash_archetype_table(max(_INITIAL_ARCH_HASH_CAP, cap * 2))
            cap = len(self._arch_hash_vals)
        var h = self.archetypes[arch_id].table_mask.hash64()
        var hmask = cap - 1
        var slot = Int(h ^ (h >> 33)) & hmask
        for _ in range(cap):
            if self._arch_hash_vals[slot] < 0:
                self._arch_hash_keys[slot] = h
                self._arch_hash_vals[slot] = Int32(arch_id)
                break
            slot = (slot + 1) & hmask
        # Populate component-to-archetype inverted index
        ref tids = self.archetypes[arch_id].comp_type_ids
        for c in range(len(tids)):
            var tid = tids[c]
            while len(self.comp_to_archetypes) <= tid:
                self.comp_to_archetypes.append(List[Int]())
            self.comp_to_archetypes[tid].append(arch_id)

    def _rebuild_archetype_indices(mut self):
        var cap = _INITIAL_ARCH_HASH_CAP
        while cap < len(self.archetypes) * 2:
            cap *= 2
        self._arch_hash_keys = List[UInt64](length=cap, fill=0)
        self._arch_hash_vals = List[Int32](length=cap, fill=-1)
        self.comp_to_archetypes = List[List[Int]](capacity=len(self.components))
        for _ in range(len(self.components)):
            self.comp_to_archetypes.append(List[Int]())
        for a in range(len(self.archetypes)):
            self._index_archetype(a)
        self.archetype_generation += 1
        if self.archetype_generation == 0:
            self.archetype_generation = 1

    def _find_or_create_archetype(mut self, mask: ComponentBitSet) -> Int:
        var cap = len(self._arch_hash_vals)
        if cap > 0:
            var h = mask.hash64()
            var hmask = cap - 1
            var slot = Int(h ^ (h >> 33)) & hmask
            for _ in range(cap):
                var aid = Int(self._arch_hash_vals[slot])
                if aid < 0:
                    break
                if self._arch_hash_keys[slot] == h and self.archetypes[aid].table_mask == mask:
                    return aid
                slot = (slot + 1) & hmask
        var ids = List[Int]()
        var sizes = List[Int]()
        var wc = mask.trimmed_word_count()
        for wi in range(wc):
            var w = mask.word_at(wi)
            while w != 0:
                var tid = wi * 64 + _ctz64(w)
                w &= w - 1
                ids.append(tid)
                sizes.append(self.components[tid].byte_size)
        var new_id = len(self.archetypes)
        self.archetypes.append(Archetype(new_id, mask, ids, sizes, self.chunk_rows))
        self._index_archetype(new_id)
        self.archetype_generation += 1
        if self.archetype_generation == 0:
            self.archetype_generation = 1
        return new_id

    def _next_archetype_add(mut self, src_arch: Int, tid: Int) -> Int:
        if tid >= 0 and tid < len(self.archetypes[src_arch].add_edges):
            var cached = Int(self.archetypes[src_arch].add_edges[tid])
            if cached >= 0:
                return cached
        var target_mask = self.archetypes[src_arch].table_mask.with_bit(tid)
        var dst_arch = self._find_or_create_archetype(target_mask)
        self.archetypes[src_arch]._ensure_add_edge_cap(tid)
        self.archetypes[src_arch].add_edges[tid] = Int32(dst_arch)
        self.archetypes[dst_arch]._ensure_remove_edge_cap(tid)
        self.archetypes[dst_arch].remove_edges[tid] = Int32(src_arch)
        return dst_arch

    def _next_archetype_remove(mut self, src_arch: Int, tid: Int) -> Int:
        if tid >= 0 and tid < len(self.archetypes[src_arch].remove_edges):
            var cached = Int(self.archetypes[src_arch].remove_edges[tid])
            if cached >= 0:
                return cached
        var target_mask = self.archetypes[src_arch].table_mask.without_bit(tid)
        var dst_arch = self._find_or_create_archetype(target_mask)
        self.archetypes[src_arch]._ensure_remove_edge_cap(tid)
        self.archetypes[src_arch].remove_edges[tid] = Int32(dst_arch)
        self.archetypes[dst_arch]._ensure_add_edge_cap(tid)
        self.archetypes[dst_arch].add_edges[tid] = Int32(src_arch)
        return dst_arch

    def _move_entity_archetype(
        mut self,
        entity: Entity,
        src_arch: Int,
        src_ch: Int,
        src_row: Int,
        dst_arch: Int,
        dropped_tid: Int,
    ) -> Tuple[Int, Int]:
        """Relocates shared table components via `move_at` from `src` to `dst` and swap-removes `src_row`."""
        _ = dropped_tid
        var dst_ch = self.archetypes[dst_arch].ensure_chunk_with_space()
        if dst_ch < 0:
            return (-1, -1)
        var dst_row = self.archetypes[dst_arch].chunks[dst_ch].push_uninit_row(entity, self.current_tick)
        if dst_row < 0:
            return (-1, -1)

        var src_n = len(self.archetypes[src_arch].comp_type_ids)
        for sc in range(src_n):
            var tid = self.archetypes[src_arch].comp_type_ids[sc]
            var info = self.components[tid]
            var esz = info.byte_size
            var s_ptr = self.archetypes[src_arch].chunks[src_ch].cell_ptr(sc, src_row)
            var dc = self.archetypes[dst_arch].col_index(tid)
            if dc >= 0:
                if esz > 0:
                    var d_ptr = self.archetypes[dst_arch].chunks[dst_ch].cell_ptr(dc, dst_row)
                    info.move_at(d_ptr, s_ptr)
            elif esz > 0:
                info.drop_at(s_ptr)

        var moved = self.archetypes[src_arch].chunks[src_ch].swap_remove_no_drop(
            src_row, self.current_tick, self.components
        )
        if moved.valid():
            self.entities[Int(moved.index)].row_in_chunk = Int32(src_row)

        var idx = Int(entity.index)
        self.entities[idx].archetype_id = Int32(dst_arch)
        self.entities[idx].chunk_idx = Int32(dst_ch)
        self.entities[idx].row_in_chunk = Int32(dst_row)
        self._reclaim_empty_chunk(src_arch, src_ch)
        return (dst_ch, dst_row)

    # ---- Component Insert / Remove / Has / Get / GetPtrMut ----

    def insert[C: Component](mut self, entity: Entity, var value: C) -> Bool:
        if not self.is_alive(entity):
            _ = value^
            return False
        var tid = self.register_component[C]()
        if tid < 0:
            _ = value^
            return False
        var idx = Int(entity.index)

        if C.STORAGE_MODE == STORAGE_SPARSE:
            var was_present = self.entities[idx].sparse_mask.test(tid)
            var sidx = self.comp_to_sparse[tid]
            var info = self.components[tid]
            var dst_ptr = self.sparse_sets[sidx].insert_uninit(entity, info, self.current_tick)
            if info.byte_size > 0:
                if dst_ptr == 0:
                    _ = value^
                    return False
                _raw_emplace[C](dst_ptr, value^)
            else:
                _ = value^
            self.entities[idx].sparse_mask.set(tid)
            if was_present:
                self._fire_on_replace(entity, tid)
            else:
                self._fire_on_add(entity, tid)
            return True

        var src_arch = Int(self.entities[idx].archetype_id)
        var src_ch = Int(self.entities[idx].chunk_idx)
        var src_row = Int(self.entities[idx].row_in_chunk)
        var existing_col = self.archetypes[src_arch].col_index(tid)
        if existing_col >= 0:
            var cell = self.archetypes[src_arch].chunks[src_ch].cell_ptr(existing_col, src_row)
            if self.components[tid].byte_size > 0:
                if cell == 0:
                    _ = value^
                    return False
                self.components[tid].drop_at(cell)
                _raw_emplace[C](cell, value^)
            else:
                _ = value^
            self.archetypes[src_arch].chunks[src_ch].mark_changed(existing_col, src_row, self.current_tick)
            self._fire_on_replace(entity, tid)
            return True

        var dst_arch = self._next_archetype_add(src_arch, tid)
        var dst_loc = self._move_entity_archetype(entity, src_arch, src_ch, src_row, dst_arch, -1)
        if dst_loc[0] < 0 or dst_loc[1] < 0:
            _ = value^
            return False
        var dst_col = self.archetypes[dst_arch].col_index(tid)
        if self.components[tid].byte_size > 0:
            var cell = self.archetypes[dst_arch].chunks[dst_loc[0]].cell_ptr(dst_col, dst_loc[1])
            _raw_emplace[C](cell, value^)
        else:
            _ = value^
        self.archetypes[dst_arch].chunks[dst_loc[0]].mark_changed(dst_col, dst_loc[1], self.current_tick)
        self._fire_on_add(entity, tid)
        return True

    def remove_by_type_id(mut self, entity: Entity, tid: Int) -> Bool:
        if tid < 0 or tid >= len(self.components) or not self.is_alive(entity):
            return False
        var idx = Int(entity.index)
        var info = self.components[tid]
        if info.storage_mode == STORAGE_SPARSE:
            if not self.entities[idx].sparse_mask.test(tid):
                return False
            self._fire_on_remove(entity, tid)
            if not self.is_alive(entity) or not self.entities[Int(entity.index)].sparse_mask.test(tid):
                return False
            idx = Int(entity.index)
            self.entities[idx].sparse_mask.clear(tid)
            var sidx = self.comp_to_sparse[tid]
            var removed_ok = self.sparse_sets[sidx].remove(entity.index, info)
            if removed_ok:
                self.component_unknown_fields.remove(entity.to_bits(), info.component_hash)
                self._record_removed(entity, tid)
            return removed_ok

        var src_arch = Int(self.entities[idx].archetype_id)
        if not self.archetypes[src_arch].table_mask.test(tid):
            return False
        self._fire_on_remove(entity, tid)
        if not self.is_alive(entity):
            return False
        idx = Int(entity.index)
        src_arch = Int(self.entities[idx].archetype_id)
        var src_ch = Int(self.entities[idx].chunk_idx)
        var src_row = Int(self.entities[idx].row_in_chunk)
        if not self.archetypes[src_arch].table_mask.test(tid):
            return False
        var dst_arch = self._next_archetype_remove(src_arch, tid)
        var dst_loc = self._move_entity_archetype(
            entity, src_arch, src_ch, src_row, dst_arch, tid
        )
        if dst_loc[0] < 0 or dst_loc[1] < 0:
            return False
        self.component_unknown_fields.remove(entity.to_bits(), info.component_hash)
        self._record_removed(entity, tid)
        return True

    def remove[C: Component](mut self, entity: Entity) -> Bool:
        var tid = self.find_component_by_hash(C.COMPONENT_ID)
        return self.remove_by_type_id(entity, tid)

    def has[C: Component](self, entity: Entity) -> Bool:
        if not self.is_alive(entity):
            return False
        var tid = self.find_component_by_hash(C.COMPONENT_ID)
        if tid < 0:
            return False
        ref rec = self.entities[Int(entity.index)]
        if C.STORAGE_MODE == STORAGE_SPARSE:
            return rec.sparse_mask.test(tid)
        return self.archetypes[Int(rec.archetype_id)].table_mask.test(tid)

    def get_ptr[C: Component](self, entity: Entity) -> Optional[Pointer[C, ImmutAnyOrigin]]:
        var tid = self.find_component_by_hash(C.COMPONENT_ID)
        var addr = self.get_raw_ptr(entity, tid)
        if addr == 0:
            return None
        return Pointer[C, ImmutAnyOrigin](unsafe_from_address=addr)

    def get[C: Component](self, entity: Entity) -> C:
        """Returns a copy of `C` on `entity` (caller must check `has[C]` or know `C` is present)."""
        var ptr = self.get_ptr[C](entity)
        return ptr.value()[unsafe_offset=0].copy()

    def get_ptr_mut[C: Component](mut self, entity: Entity) -> Optional[Pointer[C, MutAnyOrigin]]:
        """Returns a mutable pointer to `C` on `entity` and marks its 8-row SIMD `changed_ticks`."""
        var tid = self.find_component_by_hash(C.COMPONENT_ID)
        var addr = self.get_raw_ptr_mut(entity, tid)
        if addr == 0:
            return None
        return Pointer[C, MutAnyOrigin](unsafe_from_address=addr)

    # ---- Queries & Lifetime-Safe Parallel Iteration ----

    def _smallest_sparse_driver(self, req_sparse: ComponentBitSet) -> Tuple[Int, Int]:
        """Returns `(sparse_set_index, dense_len)` for the smallest required sparse set, or `(-1, 0)`."""
        var best_sidx = -1
        var best_len = 0
        var wc = req_sparse.trimmed_word_count()
        for wi in range(wc):
            var w = req_sparse.word_at(wi)
            while w != 0:
                var stid = wi * 64 + _ctz64(w)
                w &= w - 1
                if stid >= 0 and stid < len(self.comp_to_sparse):
                    var sidx = self.comp_to_sparse[stid]
                    if sidx >= 0:
                        var slen = len(self.sparse_sets[sidx].dense_entities)
                        if best_sidx < 0 or slen < best_len:
                            best_sidx = sidx
                            best_len = slen
        return (best_sidx, best_len)

    def _smallest_table_archetype_driver(self, req_table: ComponentBitSet) -> Int:
        """Returns the required table component `tid` with the smallest `comp_to_archetypes[tid]` list, or `-1`."""
        var best_tid = -1
        var best_len = 0x7FFFFFFF
        var wc = req_table.trimmed_word_count()
        for wi in range(wc):
            var w = req_table.word_at(wi)
            while w != 0:
                var tid = wi * 64 + _ctz64(w)
                w &= w - 1
                if tid >= 0 and tid < len(self.comp_to_archetypes):
                    var cnt = len(self.comp_to_archetypes[tid])
                    if cnt < best_len:
                        best_len = cnt
                        best_tid = tid
                        if cnt == 0:
                            return best_tid
        return best_tid

    def _matching_archetype_entity_count(
        self, req_table: ComponentBitSet, ex_table: ComponentBitSet
    ) -> Int:
        var total = 0
        var best_tid = self._smallest_table_archetype_driver(req_table)
        if best_tid >= 0:
            ref candidates = self.comp_to_archetypes[best_tid]
            for ci in range(len(candidates)):
                ref arch = self.archetypes[candidates[ci]]
                if arch.table_mask.contains_all(req_table) and not arch.table_mask.intersects(ex_table):
                    total += arch.entity_count()
            return total
        for a in range(len(self.archetypes)):
            ref arch = self.archetypes[a]
            if arch.table_mask.contains_all(req_table) and not arch.table_mask.intersects(ex_table):
                total += arch.entity_count()
        return total

    def query_entities_into(
        self,
        with_mask: ComponentBitSet,
        mut out: List[Entity],
        without_mask: ComponentBitSet = ComponentBitSet(),
    ):
        """Zero-allocation entity collection into caller-owned `out` buffer (clears `out` first)."""
        out.clear()
        var req_table = with_mask.intersection(self.table_comp_mask)
        var req_sparse = with_mask.intersection(self.sparse_comp_mask)
        var ex_table = without_mask.intersection(self.table_comp_mask)
        var ex_sparse = without_mask.intersection(self.sparse_comp_mask)
        var known = self.table_comp_mask.union(self.sparse_comp_mask)
        if not known.contains_all(with_mask):
            return

        if not req_sparse.is_empty():
            var drv = self._smallest_sparse_driver(req_sparse)
            if drv[0] >= 0:
                if drv[1] == 0:
                    return
                var use_sparse = req_table.is_empty() or (
                    drv[1] < self._matching_archetype_entity_count(req_table, ex_table)
                )
                if use_sparse:
                    var check_table = (not req_table.is_empty()) or (not ex_table.is_empty())
                    ref dense = self.sparse_sets[drv[0]].dense_entities
                    for i in range(len(dense)):
                        var e = dense[i]
                        if not self.is_alive(e):
                            continue
                        ref rec = self.entities[Int(e.index)]
                        if not rec.sparse_mask.contains_all(req_sparse) or rec.sparse_mask.intersects(ex_sparse):
                            continue
                        if check_table:
                            ref tm = self.archetypes[Int(rec.archetype_id)].table_mask
                            if not tm.contains_all(req_table) or tm.intersects(ex_table):
                                continue
                        out.append(e)
                    return

        var check_sparse = (not req_sparse.is_empty()) or (not ex_sparse.is_empty())
        var best_tid = self._smallest_table_archetype_driver(req_table)
        if best_tid >= 0:
            ref candidates = self.comp_to_archetypes[best_tid]
            if len(candidates) == 0:
                return
            if not check_sparse:
                var est = 0
                for ci in range(len(candidates)):
                    ref arch = self.archetypes[candidates[ci]]
                    if arch.table_mask.contains_all(req_table) and not arch.table_mask.intersects(ex_table):
                        est += arch.entity_count()
                if est == 0:
                    return
                out.reserve(est)
            for ci in range(len(candidates)):
                ref arch = self.archetypes[candidates[ci]]
                if not arch.table_mask.contains_all(req_table):
                    continue
                if arch.table_mask.intersects(ex_table):
                    continue
                for ch in range(len(arch.chunks)):
                    ref chunk = arch.chunks[ch]
                    for r in range(chunk.count):
                        var e = chunk.entities[r]
                        if check_sparse:
                            ref sm = self.entities[Int(e.index)].sparse_mask
                            if not sm.contains_all(req_sparse) or sm.intersects(ex_sparse):
                                continue
                        out.append(e)
            return

        for a in range(len(self.archetypes)):
            ref arch = self.archetypes[a]
            if not arch.table_mask.contains_all(req_table):
                continue
            if arch.table_mask.intersects(ex_table):
                continue
            for ch in range(len(arch.chunks)):
                ref chunk = arch.chunks[ch]
                for r in range(chunk.count):
                    var e = chunk.entities[r]
                    if check_sparse:
                        ref sm = self.entities[Int(e.index)].sparse_mask
                        if not sm.contains_all(req_sparse) or sm.intersects(ex_sparse):
                            continue
                    out.append(e)

    def query_entities(
        self,
        with_mask: ComponentBitSet,
        without_mask: ComponentBitSet = ComponentBitSet(),
    ) -> List[Entity]:
        """Collects all live entities matching `with_mask` and excluding `without_mask`."""
        var out = List[Entity]()
        self.query_entities_into(with_mask, out, without_mask)
        return out^

    def _collect_changed_in_archetype(
        self,
        arch_id: Int,
        tid: Int,
        is_sparse: Bool,
        since_tick: UInt32,
        check_sparse: Bool,
        req_sparse: ComponentBitSet,
        ex_sparse: ComponentBitSet,
        mut out: List[Entity],
    ):
        ref arch = self.archetypes[arch_id]
        var col_c = -1 if is_sparse else arch.col_index(tid)
        for ch in range(len(arch.chunks)):
            ref chunk = arch.chunks[ch]
            if chunk.count <= 0:
                continue
            if not is_sparse and since_tick > 0 and not chunk.any_group_changed_since(col_c, since_tick):
                continue
            if not is_sparse and since_tick > 0:
                var active_groups = (chunk.count + (SIMD_LANES - 1)) >> 3
                for g in range(active_groups):
                    if chunk.group_changed_tick(col_c, g) <= since_tick:
                        continue
                    var r_start = g << 3
                    var r_end = min(chunk.count, r_start + SIMD_LANES)
                    for r in range(r_start, r_end):
                        var e = chunk.entities[r]
                        if check_sparse:
                            ref sm = self.entities[Int(e.index)].sparse_mask
                            if not sm.contains_all(req_sparse) or sm.intersects(ex_sparse):
                                continue
                        out.append(e)
            else:
                for r in range(chunk.count):
                    var e = chunk.entities[r]
                    if check_sparse:
                        ref sm = self.entities[Int(e.index)].sparse_mask
                        if not sm.contains_all(req_sparse) or sm.intersects(ex_sparse):
                            continue
                    if is_sparse and since_tick > 0:
                        ref sset = self.sparse_sets[self.comp_to_sparse[tid]]
                        var di = sset.dense_index_of(e.index)
                        if di < 0 or sset.changed_ticks[di] <= since_tick:
                            continue
                    out.append(e)

    def query_changed_entities_into[C: Component](
        self,
        since_tick: UInt32,
        mut out: List[Entity],
        with_mask: ComponentBitSet = ComponentBitSet(),
        without_mask: ComponentBitSet = ComponentBitSet(),
    ):
        """Zero-allocation collection into caller-owned `out` buffer (clears `out` first) of all
        live entities with `C` (plus `with_mask`, excluding `without_mask`) whose `C` changed
        after `since_tick`, using `comp_to_archetypes` inverted index & 8-row SIMD change ticks (#019)."""
        out.clear()
        var tid = self.find_component_by_hash(C.COMPONENT_ID)
        if tid < 0:
            return
        var full_with = with_mask.with_bit(tid)
        var req_table = full_with.intersection(self.table_comp_mask)
        var req_sparse = full_with.intersection(self.sparse_comp_mask)
        var ex_table = without_mask.intersection(self.table_comp_mask)
        var ex_sparse = without_mask.intersection(self.sparse_comp_mask)
        var known = self.table_comp_mask.union(self.sparse_comp_mask)
        if not known.contains_all(full_with):
            return

        var is_sparse = (C.STORAGE_MODE == STORAGE_SPARSE)
        if not req_sparse.is_empty():
            var drv = self._smallest_sparse_driver(req_sparse)
            if drv[0] >= 0:
                if drv[1] == 0:
                    return
                var use_sparse = req_table.is_empty() or (
                    drv[1] < self._matching_archetype_entity_count(req_table, ex_table)
                )
                if use_sparse:
                    ref drv_set = self.sparse_sets[drv[0]]
                    var drv_is_c = is_sparse and (drv_set.type_id == tid)
                    for i in range(len(drv_set.dense_entities)):
                        var e = drv_set.dense_entities[i]
                        if not self.is_alive(e):
                            continue
                        ref rec = self.entities[Int(e.index)]
                        if not rec.sparse_mask.contains_all(req_sparse) or rec.sparse_mask.intersects(ex_sparse):
                            continue
                        ref arch = self.archetypes[Int(rec.archetype_id)]
                        if not req_table.is_empty() and not arch.table_mask.contains_all(req_table):
                            continue
                        if not ex_table.is_empty() and arch.table_mask.intersects(ex_table):
                            continue
                        if since_tick > 0:
                            if is_sparse:
                                if drv_is_c:
                                    if drv_set.changed_ticks[i] <= since_tick:
                                        continue
                                else:
                                    ref cset = self.sparse_sets[self.comp_to_sparse[tid]]
                                    var di = cset.dense_index_of(e.index)
                                    if di < 0 or cset.changed_ticks[di] <= since_tick:
                                        continue
                            else:
                                var col_c = arch.col_index(tid)
                                if col_c < 0 or not arch.chunks[Int(rec.chunk_idx)].row_changed_since(
                                    col_c, Int(rec.row_in_chunk), since_tick
                                ):
                                    continue
                        out.append(e)
                    return

        var check_sparse = (not req_sparse.is_empty()) or (not ex_sparse.is_empty())
        var best_tid = self._smallest_table_archetype_driver(req_table)
        if best_tid >= 0:
            ref candidates = self.comp_to_archetypes[best_tid]
            for ci in range(len(candidates)):
                var a = candidates[ci]
                ref arch = self.archetypes[a]
                if not arch.table_mask.contains_all(req_table):
                    continue
                if arch.table_mask.intersects(ex_table):
                    continue
                self._collect_changed_in_archetype(
                    a, tid, is_sparse, since_tick, check_sparse, req_sparse, ex_sparse, out
                )
            return

        for a in range(len(self.archetypes)):
            ref arch = self.archetypes[a]
            if not arch.table_mask.contains_all(req_table):
                continue
            if arch.table_mask.intersects(ex_table):
                continue
            self._collect_changed_in_archetype(
                a, tid, is_sparse, since_tick, check_sparse, req_sparse, ex_sparse, out
            )

    def query_changed_entities[C: Component](
        self,
        since_tick: UInt32,
        with_mask: ComponentBitSet = ComponentBitSet(),
        without_mask: ComponentBitSet = ComponentBitSet(),
    ) -> List[Entity]:
        """Collects all live entities with `C` (plus `with_mask`, excluding `without_mask`)
        whose `C` changed after `since_tick`, skipping unchanged chunks and 8-row SIMD groups."""
        var out = List[Entity]()
        self.query_changed_entities_into[C](since_tick, out, with_mask, without_mask)
        return out^

    def for_each_cached_chunk_fixed[
        body: def(ChunkView) capturing -> None
    ](
        mut self,
        required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
        required_count: Int,
        excluded_mask: ComponentBitSet = ComponentBitSet(),
        write_mask: ComponentBitSet = ComponentBitSet(),
        changed_since: UInt32 = 0,
    ) -> Int:
        """Executes zero-heap-alloc sequential `for_each_chunk` using fixed-size `QueryCache` keys (#019)."""
        var qs = QueryState()
        var idx = self.query_cache.checkout_into(qs, required_tids, required_count, excluded_mask)
        var visited = self.for_each_chunk[body](qs, write_mask, changed_since)
        self.query_cache.checkin(idx, qs^)
        return visited

    def par_for_each_cached_chunk_fixed[
        body: def(ChunkView, Int, Int) thin -> None
    ](
        mut self,
        required_tids: Array[Int, MAX_CHUNK_QUERY_COLS],
        required_count: Int,
        excluded_mask: ComponentBitSet,
        mut pool: JobPool,
        user_ctx: Int = 0,
        write_mask: ComponentBitSet = ComponentBitSet(),
        changed_since: UInt32 = 0,
    ) -> Int:
        """Executes zero-heap-alloc `par_for_each_chunk` using fixed-size `QueryCache` keys (#019)."""
        var qs = QueryState()
        var idx = self.query_cache.checkout_into(qs, required_tids, required_count, excluded_mask)
        var visited = self.par_for_each_chunk[body](
            qs, pool, user_ctx, write_mask, changed_since
        )
        self.query_cache.checkin(idx, qs^)
        return visited

    def for_each_cached_chunk[
        body: def(ChunkView) capturing -> None
    ](
        mut self,
        required_tids: List[Int],
        excluded_mask: ComponentBitSet = ComponentBitSet(),
        write_mask: ComponentBitSet = ComponentBitSet(),
        changed_since: UInt32 = 0,
    ) -> Int:
        """Executes sequential `for_each_chunk` using `self.query_cache` (zero per-call `QueryState` alloc)."""
        var arr = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        var n_req = min(len(required_tids), MAX_CHUNK_QUERY_COLS)
        for i in range(n_req):
            arr[i] = required_tids[i]
        return self.for_each_cached_chunk_fixed[body](arr, n_req, excluded_mask, write_mask, changed_since)

    def par_for_each_cached_chunk[
        body: def(ChunkView, Int, Int) thin -> None
    ](
        mut self,
        required_tids: List[Int],
        excluded_mask: ComponentBitSet,
        mut pool: JobPool,
        user_ctx: Int = 0,
        write_mask: ComponentBitSet = ComponentBitSet(),
        changed_since: UInt32 = 0,
    ) -> Int:
        """Executes `par_for_each_chunk` using `self.query_cache` (zero per-call `QueryState` alloc)."""
        var arr = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        var n_req = min(len(required_tids), MAX_CHUNK_QUERY_COLS)
        for i in range(n_req):
            arr[i] = required_tids[i]
        return self.par_for_each_cached_chunk_fixed[body](
            arr, n_req, excluded_mask, pool, user_ctx, write_mask, changed_since
        )

    def for_each1[
        C0: Component,
        body: def(Entity, Pointer[C0, MutAnyOrigin]) capturing -> None,
    ](
        mut self,
        without_mask: ComponentBitSet = ComponentBitSet(),
        read_only: Bool = False,
        changed_since: UInt32 = 0,
    ) -> Int:
        """Zero-heap-alloc typed sequential iteration over all entities with `C0`, directly
        traversing cached archetype chunks via `QueryCache` (#019)."""
        var tid0 = self.find_component_by_hash(C0.COMPONENT_ID)
        if tid0 < 0:
            return 0
        var req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        req[0] = tid0
        var wmask = ComponentBitSet() if read_only else ComponentBitSet().with_bit(tid0)

        var qs = QueryState()
        var idx = self.query_cache.checkout_into(qs, req, 1, without_mask)
        var visited = self._build_query_chunk_views(qs, wmask, changed_since)
        var n_slices = len(qs._chunk_scratch)
        for si in range(n_slices):
            ref view = qs._chunk_scratch[si]
            var n = view.len()
            if n <= 0:
                continue
            var ents = Pointer[Entity, ImmutAnyOrigin](unsafe_from_address=view.entities_ptr)
            if view.col_is_sparse[0] == 0:
                var stride0 = view.col_strides[0]
                var base0 = view.col_ptrs[0]
                var p0 = base0 if (base0 != 0 or stride0 != 0) else view.entities_ptr
                for r in range(n):
                    body(ents[unsafe_offset=r], Pointer[C0, MutAnyOrigin](unsafe_from_address=p0))
                    p0 += stride0
            else:
                for r in range(n):
                    body(ents[unsafe_offset=r], view.cell_ptr[C0](0, r))
        self.query_cache.checkin(idx, qs^)
        return visited

    def for_each2[
        C0: Component,
        C1: Component,
        body: def(Entity, Pointer[C0, MutAnyOrigin], Pointer[C1, MutAnyOrigin]) capturing -> None,
    ](
        mut self,
        without_mask: ComponentBitSet = ComponentBitSet(),
        read_only: Bool = False,
        changed_since: UInt32 = 0,
    ) -> Int:
        """Zero-heap-alloc typed sequential iteration over all entities with `(C0, C1)`, directly
        traversing cached archetype chunks via `QueryCache` (#019)."""
        var tid0 = self.find_component_by_hash(C0.COMPONENT_ID)
        var tid1 = self.find_component_by_hash(C1.COMPONENT_ID)
        if tid0 < 0 or tid1 < 0:
            return 0
        var req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        req[0] = tid0
        req[1] = tid1
        var wmask = ComponentBitSet() if read_only else ComponentBitSet().with_bit(tid0).with_bit(tid1)

        var qs = QueryState()
        var idx = self.query_cache.checkout_into(qs, req, 2, without_mask)
        var visited = self._build_query_chunk_views(qs, wmask, changed_since)
        var n_slices = len(qs._chunk_scratch)
        for si in range(n_slices):
            ref view = qs._chunk_scratch[si]
            var n = view.len()
            if n <= 0:
                continue
            var ents = Pointer[Entity, ImmutAnyOrigin](unsafe_from_address=view.entities_ptr)
            if view.col_is_sparse[0] == 0 and view.col_is_sparse[1] == 0:
                var stride0 = view.col_strides[0]
                var stride1 = view.col_strides[1]
                var base0 = view.col_ptrs[0]
                var base1 = view.col_ptrs[1]
                var p0 = base0 if (base0 != 0 or stride0 != 0) else view.entities_ptr
                var p1 = base1 if (base1 != 0 or stride1 != 0) else view.entities_ptr
                for r in range(n):
                    body(
                        ents[unsafe_offset=r],
                        Pointer[C0, MutAnyOrigin](unsafe_from_address=p0),
                        Pointer[C1, MutAnyOrigin](unsafe_from_address=p1),
                    )
                    p0 += stride0
                    p1 += stride1
            else:
                for r in range(n):
                    body(ents[unsafe_offset=r], view.cell_ptr[C0](0, r), view.cell_ptr[C1](1, r))
        self.query_cache.checkin(idx, qs^)
        return visited

    def for_each3[
        C0: Component,
        C1: Component,
        C2: Component,
        body: def(
            Entity,
            Pointer[C0, MutAnyOrigin],
            Pointer[C1, MutAnyOrigin],
            Pointer[C2, MutAnyOrigin],
        ) capturing -> None,
    ](
        mut self,
        without_mask: ComponentBitSet = ComponentBitSet(),
        read_only: Bool = False,
        changed_since: UInt32 = 0,
    ) -> Int:
        """Zero-heap-alloc typed sequential iteration over all entities with `(C0, C1, C2)`, directly
        traversing cached archetype chunks via `QueryCache` (#019)."""
        var tid0 = self.find_component_by_hash(C0.COMPONENT_ID)
        var tid1 = self.find_component_by_hash(C1.COMPONENT_ID)
        var tid2 = self.find_component_by_hash(C2.COMPONENT_ID)
        if tid0 < 0 or tid1 < 0 or tid2 < 0:
            return 0
        var req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        req[0] = tid0
        req[1] = tid1
        req[2] = tid2
        var wmask = (
            ComponentBitSet()
            if read_only
            else ComponentBitSet().with_bit(tid0).with_bit(tid1).with_bit(tid2)
        )

        var qs = QueryState()
        var idx = self.query_cache.checkout_into(qs, req, 3, without_mask)
        var visited = self._build_query_chunk_views(qs, wmask, changed_since)
        var n_slices = len(qs._chunk_scratch)
        for si in range(n_slices):
            ref view = qs._chunk_scratch[si]
            var n = view.len()
            if n <= 0:
                continue
            var ents = Pointer[Entity, ImmutAnyOrigin](unsafe_from_address=view.entities_ptr)
            if (
                view.col_is_sparse[0] == 0
                and view.col_is_sparse[1] == 0
                and view.col_is_sparse[2] == 0
            ):
                var stride0 = view.col_strides[0]
                var stride1 = view.col_strides[1]
                var stride2 = view.col_strides[2]
                var base0 = view.col_ptrs[0]
                var base1 = view.col_ptrs[1]
                var base2 = view.col_ptrs[2]
                var p0 = base0 if (base0 != 0 or stride0 != 0) else view.entities_ptr
                var p1 = base1 if (base1 != 0 or stride1 != 0) else view.entities_ptr
                var p2 = base2 if (base2 != 0 or stride2 != 0) else view.entities_ptr
                for r in range(n):
                    body(
                        ents[unsafe_offset=r],
                        Pointer[C0, MutAnyOrigin](unsafe_from_address=p0),
                        Pointer[C1, MutAnyOrigin](unsafe_from_address=p1),
                        Pointer[C2, MutAnyOrigin](unsafe_from_address=p2),
                    )
                    p0 += stride0
                    p1 += stride1
                    p2 += stride2
            else:
                for r in range(n):
                    body(
                        ents[unsafe_offset=r],
                        view.cell_ptr[C0](0, r),
                        view.cell_ptr[C1](1, r),
                        view.cell_ptr[C2](2, r),
                    )
        self.query_cache.checkin(idx, qs^)
        return visited

    def par_for_each1[C0: Component](
        mut self,
        mut pool: JobPool,
        kernel: def(Int, Int, Entity, Pointer[C0, MutAnyOrigin], Int) thin -> None,
        user_ctx: Int = 0,
        without_mask: ComponentBitSet = ComponentBitSet(),
        read_only: Bool = False,
        changed_since: UInt32 = 0,
    ):
        """Lifetime-safe parallel iteration over all entities with `C0` across `JobPool`,
        backed by fixed-key `QueryCache` + `comp_to_archetypes` + chunk-level `par_for_each_chunk`."""
        var tid0 = self.find_component_by_hash(C0.COMPONENT_ID)
        if tid0 < 0:
            return
        var req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        req[0] = tid0
        var wmask = ComponentBitSet() if read_only else ComponentBitSet().with_bit(tid0)
        var adapter = _ParAdapterCtx1[C0](kernel, user_ctx)
        _ = self.par_for_each_cached_chunk_fixed[_par_adapter_chunk1[C0]](
            req, 1, without_mask, pool, Int(Pointer(to=adapter)), wmask, changed_since
        )
        _ = adapter.user_ctx

    def par_for_each2[C0: Component, C1: Component](
        mut self,
        mut pool: JobPool,
        kernel: def(Int, Int, Entity, Pointer[C0, MutAnyOrigin], Pointer[C1, MutAnyOrigin], Int) thin -> None,
        user_ctx: Int = 0,
        without_mask: ComponentBitSet = ComponentBitSet(),
        read_only: Bool = False,
        changed_since: UInt32 = 0,
    ):
        """Lifetime-safe parallel iteration over all entities with `(C0, C1)` across `JobPool`,
        backed by fixed-key `QueryCache` + `comp_to_archetypes` + chunk-level `par_for_each_chunk`."""
        var tid0 = self.find_component_by_hash(C0.COMPONENT_ID)
        var tid1 = self.find_component_by_hash(C1.COMPONENT_ID)
        if tid0 < 0 or tid1 < 0:
            return
        var req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        req[0] = tid0
        req[1] = tid1
        var wmask = ComponentBitSet() if read_only else ComponentBitSet().with_bit(tid0).with_bit(tid1)
        var adapter = _ParAdapterCtx2[C0, C1](kernel, user_ctx)
        _ = self.par_for_each_cached_chunk_fixed[_par_adapter_chunk2[C0, C1]](
            req, 2, without_mask, pool, Int(Pointer(to=adapter)), wmask, changed_since
        )
        _ = adapter.user_ctx

    def par_for_each3[C0: Component, C1: Component, C2: Component](
        mut self,
        mut pool: JobPool,
        kernel: def(
            Int,
            Int,
            Entity,
            Pointer[C0, MutAnyOrigin],
            Pointer[C1, MutAnyOrigin],
            Pointer[C2, MutAnyOrigin],
            Int,
        ) thin -> None,
        user_ctx: Int = 0,
        without_mask: ComponentBitSet = ComponentBitSet(),
        read_only: Bool = False,
        changed_since: UInt32 = 0,
    ):
        """Lifetime-safe parallel iteration over all entities with `(C0, C1, C2)` across `JobPool`,
        backed by fixed-key `QueryCache` + `comp_to_archetypes` + chunk-level `par_for_each_chunk`."""
        var tid0 = self.find_component_by_hash(C0.COMPONENT_ID)
        var tid1 = self.find_component_by_hash(C1.COMPONENT_ID)
        var tid2 = self.find_component_by_hash(C2.COMPONENT_ID)
        if tid0 < 0 or tid1 < 0 or tid2 < 0:
            return
        var req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        req[0] = tid0
        req[1] = tid1
        req[2] = tid2
        var wmask = (
            ComponentBitSet()
            if read_only
            else ComponentBitSet().with_bit(tid0).with_bit(tid1).with_bit(tid2)
        )
        var adapter = _ParAdapterCtx3[C0, C1, C2](kernel, user_ctx)
        _ = self.par_for_each_cached_chunk_fixed[_par_adapter_chunk3[C0, C1, C2]](
            req, 3, without_mask, pool, Int(Pointer(to=adapter)), wmask, changed_since
        )
        _ = adapter.user_ctx

    # ---- Deterministic Command Playback ----

    @always_inline
    def _resolve_provisional(self, ent: Entity, prov_remap: List[List[Entity]]) -> Entity:
        if not ent.is_provisional():
            return ent
        var l = ent.provisional_lane()
        var idx = Int(ent.index)
        if l >= 0 and l < len(prov_remap) and idx >= 0 and idx < len(prov_remap[l]):
            return prov_remap[l][idx]
        return NULL_ENTITY

    def flush_commands(mut self, mut cmds: ParallelCommands):
        """Replays all per-worker commands in deterministic `detsort` order (`order_key`, active
        `par_for_each` implicit entity order, or `(lane_id, seq)`), remapping provisional `Entity`
        handles (both command targets and component payloads via registered `EntityRefRemapFn`s)
        cleanly regardless of OS worker thread scheduling."""
        var total = cmds.pending_count()
        if total == 0:
            return

        var n_lanes = len(cmds.lanes)
        var flat = List[_RecordedCmd](capacity=total)
        var keys = List[Int](capacity=total)
        for l in range(n_lanes):
            ref cl = cmds.lanes[l]
            for i in range(len(cl.cmds)):
                var cmd = cl.cmds[i]
                flat.append(cmd)
                keys.append(Int(cmd.sort_key))

        var order = stable_order(keys)

        var prov_remap = List[List[Entity]](capacity=n_lanes)
        for l in range(n_lanes):
            var n_prov = Int(cmds.lanes[l].next_prov_index)
            prov_remap.append(List[Entity](length=n_prov, fill=NULL_ENTITY))

        var prov_remap_addr = Int(Pointer(to=prov_remap))
        var has_remappers = len(self._entity_remappers) > 0
        var post_remap_ent = List[Entity]()
        var post_remap_hash = List[UInt64]()
        var post_remap_fn = List[EntityRefRemapFn]()

        var self_addr = Int(Pointer(to=self))
        for k in range(len(order)):
            var cmd = flat[order[k]]
            if cmd.op == CMD_SPAWN:
                var real_e = self.spawn_empty()
                prov_remap[cmd.lane_id][Int(cmd.entity.index)] = real_e
            elif cmd.op == CMD_DESPAWN:
                var target = self._resolve_provisional(cmd.entity, prov_remap)
                if target.valid():
                    _ = self.despawn(target)
            elif cmd.op == CMD_INSERT:
                var target = self._resolve_provisional(cmd.entity, prov_remap)
                var payload_addr = cmds.lanes[cmd.lane_id].payload_ptr + cmd.payload_offset
                if target.valid() and self.is_alive(target):
                    if has_remappers and cmd.payload_size > 0:
                        var rm_opt = self._entity_remappers.get(cmd.component_hash)
                        if rm_opt:
                            var rfn = rm_opt.value()
                            rfn(payload_addr, prov_remap_addr)
                            post_remap_ent.append(target)
                            post_remap_hash.append(cmd.component_hash)
                            post_remap_fn.append(rfn)
                    var afn = cmd.apply_fn
                    afn(self_addr, target, payload_addr)
                elif cmd.payload_size > 0 and not cmd.is_trivial_pod:
                    var dfn = cmd.drop_fn
                    dfn(payload_addr)
            elif cmd.op == CMD_REMOVE:
                var target = self._resolve_provisional(cmd.entity, prov_remap)
                if target.valid():
                    var tid = self.find_component_by_hash(cmd.component_hash)
                    if tid >= 0:
                        _ = self.remove_by_type_id(target, tid)

        # Post-spawn remap pass resolves cross-lane references to provisional entities spawned later in this batch
        for pi in range(len(post_remap_ent)):
            var ent = post_remap_ent[pi]
            if not self.is_alive(ent):
                continue
            var tid = self.find_component_by_hash(post_remap_hash[pi])
            if tid < 0:
                continue
            var raw_ptr = self.get_raw_ptr_mut(ent, tid)
            if raw_ptr != 0:
                var rfn = post_remap_fn[pi]
                rfn(raw_ptr, prov_remap_addr)

        # Anchor `prov_remap` past the post-spawn remap pass
        _ = len(prov_remap)

        # All payloads have been moved into World or dropped above; reset lanes without double-dropping
        for l in range(n_lanes):
            cmds.lanes[l]._reset_counters()

    # ---- Fast Checksum & <0.2 ms Binary World Snapshot / Restore ----

    def state_checksum(self) -> UInt64:
        """Computes a registration-order-independent deterministic 64-bit hash of the ECS World."""
        var h = mix64(UInt64(0xEC520005EC520005) ^ UInt64(self.live_entities))
        for i in range(len(self.entities)):
            ref rec = self.entities[i]
            if rec.alive:
                h = mix64(h ^ (UInt64(i) | (UInt64(rec.generation) << 32)))
                var sm_hash = UInt64(0)
                var wc = rec.sparse_mask.trimmed_word_count()
                for wi in range(wc):
                    var w = rec.sparse_mask.word_at(wi)
                    while w != 0:
                        var stid = wi * 64 + _ctz64(w)
                        w &= w - 1
                        if stid >= 0 and stid < len(self.components):
                            sm_hash ^= mix64(self.components[stid].component_hash)
                h = mix64(h ^ sm_hash)

        var arch_acc = UInt64(0)
        for a in range(len(self.archetypes)):
            ref arch = self.archetypes[a]
            var arch_live = arch.entity_count()
            if arch_live == 0:
                continue
            var sig_hash = UInt64(0xA2C47EA100000001)
            for c in range(len(arch.comp_type_ids)):
                sig_hash ^= mix64(self.components[arch.comp_type_ids[c]].component_hash)
            var ah = mix64(sig_hash ^ UInt64(arch_live))
            for ch in range(len(arch.chunks)):
                ref chunk = arch.chunks[ch]
                if chunk.count <= 0:
                    continue
                ah = mix64(
                    ah ^ fast_hash64(Int(chunk.entities.unsafe_ptr()), chunk.count * size_of[Entity]())
                )
                var cols_acc = UInt64(0)
                for c in range(len(arch.comp_type_ids)):
                    var tid = arch.comp_type_ids[c]
                    var info = self.components[tid]
                    var col_h = mix64(info.component_hash)
                    if info.byte_size > 0:
                        if info.has_custom_bin:
                            var tmp = BlobWriter()
                            var w_addr = Int(Pointer(to=tmp))
                            var base = chunk.column_ptr(c)
                            for r in range(chunk.count):
                                info.write_custom_bin(base + r * info.byte_size, w_addr)
                            col_h = mix64(col_h ^ fast_hash64(Int(tmp.data.unsafe_ptr()), len(tmp.data)))
                            var anchor_tmp = len(tmp.data)
                            _ = anchor_tmp
                        else:
                            col_h = mix64(
                                col_h ^ fast_hash64(chunk.column_ptr(c), chunk.count * info.byte_size)
                            )
                    cols_acc ^= mix64(col_h)
                ah = mix64(ah ^ cols_acc)
            arch_acc ^= mix64(ah)
        h = mix64(h ^ arch_acc)

        var sparse_acc = UInt64(0)
        for s in range(len(self.sparse_sets)):
            ref sset = self.sparse_sets[s]
            var scnt = len(sset.dense_entities)
            if scnt <= 0:
                continue
            var info = self.components[sset.type_id]
            var sh = mix64(info.component_hash ^ UInt64(scnt))
            sh = mix64(sh ^ fast_hash64(Int(sset.dense_entities.unsafe_ptr()), scnt * size_of[Entity]()))
            if info.byte_size > 0:
                if info.has_custom_bin:
                    var tmp = BlobWriter()
                    var w_addr = Int(Pointer(to=tmp))
                    for r in range(scnt):
                        info.write_custom_bin(sset.value_ptr(r), w_addr)
                    sh = mix64(sh ^ fast_hash64(Int(tmp.data.unsafe_ptr()), len(tmp.data)))
                    var anchor_tmp2 = len(tmp.data)
                    _ = anchor_tmp2
                else:
                    sh = mix64(sh ^ fast_hash64(sset.data_ptr, scnt * info.byte_size))
            sparse_acc ^= mix64(sh)
        var out_h = mix64(h ^ sparse_acc)
        var rel_count = UInt64(0)
        var rel_acc = UInt64(0)
        for ri in range(len(self._rel_edges)):
            ref edge = self._rel_edges[ri]
            if edge.alive and self.is_alive(edge.source) and self.is_alive(edge.target):
                var eh = mix64(edge.source.to_bits() ^ UInt64(0x52454C4544474531))
                eh = mix64(eh ^ edge.relation_id)
                eh = mix64(eh ^ mix64(edge.target.to_bits()))
                eh = mix64(eh ^ (UInt64(0xC45CA0E1) if edge.cascade_despawn else UInt64(0)))
                rel_acc ^= eh
                rel_count += 1
        if rel_count > 0:
            out_h = mix64(out_h ^ mix64(rel_count ^ UInt64(0x52454C434E543031)) ^ rel_acc)
        return out_h

    def copy_for_reload(self) raises -> Self:
        """In-process checkpoint using registered copy constructors, including non-serialized components."""
        var out = Self(self.chunk_rows)
        out.current_tick = self.current_tick
        out.live_entities = self.live_entities
        out.restore_epoch = self.restore_epoch
        out.entity_topology_epoch = self.entity_topology_epoch
        out.track_removals = self.track_removals
        out.entities = self.entities.copy()
        out.free_indices = self.free_indices.copy()
        out.components = self.components.copy()
        out.comp_hash_keys = self.comp_hash_keys.copy()
        out.comp_hash_vals = self.comp_hash_vals.copy()
        out.table_comp_mask = self.table_comp_mask.copy()
        out.sparse_comp_mask = self.sparse_comp_mask.copy()
        out.comp_to_sparse = self.comp_to_sparse.copy()
        out._rm_cur_ent = self._rm_cur_ent.copy()
        out._rm_cur_tid = self._rm_cur_tid.copy()
        out._rm_prev_ent = self._rm_prev_ent.copy()
        out._rm_prev_tid = self._rm_prev_tid.copy()
        out._desp_cur = self._desp_cur.copy()
        out._desp_prev = self._desp_prev.copy()
        out._despawn_hooks = self._despawn_hooks.copy()
        out._despawn_hook_keys = self._despawn_hook_keys.copy()
        out._on_add_hooks = self._on_add_hooks.copy()
        out._on_add_tids = self._on_add_tids.copy()
        out._on_add_keys = self._on_add_keys.copy()
        out._on_replace_hooks = self._on_replace_hooks.copy()
        out._on_replace_tids = self._on_replace_tids.copy()
        out._on_replace_keys = self._on_replace_keys.copy()
        out._on_remove_hooks = self._on_remove_hooks.copy()
        out._on_remove_tids = self._on_remove_tids.copy()
        out._on_remove_keys = self._on_remove_keys.copy()
        out._entity_remappers = self._entity_remappers.copy()
        out._rel_edges = self._rel_edges.copy()
        out._rel_by_source = self._rel_by_source.copy()
        out._rel_by_target = self._rel_by_target.copy()
        out._active_cmd_lane = self._active_cmd_lane
        out.archetypes.clear()
        for a in range(len(self.archetypes)):
            ref src = self.archetypes[a]
            out.archetypes.append(Archetype(src.id, src.table_mask, src.comp_type_ids, src.col_elem_sizes, src.chunk_rows))
            ref dst = out.archetypes[a]
            dst.add_edges = src.add_edges.copy()
            dst.remove_edges = src.remove_edges.copy()
            for ch in range(len(src.chunks)):
                ref chunk = src.chunks[ch]
                dst.chunks.append(ArchetypeChunk(src.comp_type_ids, src.col_elem_sizes, chunk.capacity))
                ref copy = dst.chunks[ch]
                if copy.slab_ptr == 0:
                    raise Error("could not allocate gameplay reload checkpoint")
                copy.entities = chunk.entities.copy()
                copy.changed_ticks = chunk.changed_ticks.copy()
                for col in range(len(src.comp_type_ids)):
                    var info = self.components[src.comp_type_ids[col]]
                    for row in range(chunk.count):
                        info.copy_at(copy.cell_ptr(col, row), chunk.cell_ptr(col, row))
                copy.count = chunk.count
        for i in range(len(self.sparse_sets)):
            ref src = self.sparse_sets[i]
            var info = self.components[src.type_id]
            out.sparse_sets.append(SparseSet(src.type_id, src.elem_size))
            ref dst = out.sparse_sets[i]
            if not dst._ensure_data_capacity(len(src.dense_entities), info):
                raise Error("could not allocate sparse gameplay reload checkpoint")
            for row in range(len(src.dense_entities)):
                var to = dst.insert_uninit(src.dense_entities[row], info, src.changed_ticks[row])
                if src.elem_size > 0 and to == 0:
                    raise Error("could not allocate sparse gameplay reload checkpoint")
                info.copy_at(to, src.value_ptr(row))
        out.schema_registry = self.schema_registry.copy()
        out.preserved_unknown_fields = self.preserved_unknown_fields.copy()
        out.component_unknown_fields = self.component_unknown_fields.copy()
        out._rebuild_archetype_indices()
        return out^

    def snapshot_blob(self) raises -> List[UInt8]:
        """Returns a portable schema-versioned TLV binary snapshot of this `World`
        with embedded `TypeTreeSchema` and lossless `UnknownFieldBag` preservation."""
        comptime TAG_WORLD_TICK = schema_tag["world_tick"]()
        comptime TAG_LIVE_ENTS = schema_tag["live_entities"]()
        comptime TAG_ECS2_BLOB = schema_tag["ecs2_blob"]()
        var writer = BlobWriter()
        self.snapshot_blob(writer)
        var raw_ecs2 = List[UInt8]()
        swap(raw_ecs2, writer.data)
        var tt = TypeTreeSchema("WorldSnapshot", schema_version=2, min_reader_version=1)
        tt.add_field_comptime["world_tick"](CKPT_TYPE_I64, 1)
        tt.add_field_comptime["live_entities"](CKPT_TYPE_I64, 1)
        tt.add_field_comptime["ecs2_blob"](CKPT_TYPE_BYTES, 1)
        var tlv = SchemaTlvWriter(2)
        tlv.write_type_tree(tt)
        tlv.write_int(TAG_WORLD_TICK, Int(self.current_tick))
        tlv.write_int(TAG_LIVE_ENTS, self.live_entities)
        tlv.write_bytes(TAG_ECS2_BLOB, raw_ecs2)
        if self.preserved_unknown_fields.count() > 0:
            tlv.write_unknown_bag(self.preserved_unknown_fields)
        return tlv.finish()

    def snapshot_blob(self, mut out: BlobWriter) raises:
        """Writes a portable `<0.2 ms` binary snapshot of component metadata, entities, archetypes,
        and sparse sets. Raises `Error` if any live non-trivial component lacks binary hooks."""
        # Pre-validate before mutating `out` so a failing snapshot leaves `out` intact.
        for a in range(len(self.archetypes)):
            ref arch = self.archetypes[a]
            if arch.entity_count() > 0:
                for c in range(len(arch.comp_type_ids)):
                    var tid = arch.comp_type_ids[c]
                    var info = self.components[tid]
                    if (
                        info.byte_size > 0
                        and not self.schema_registry.has_hash(info.component_hash)
                        and not info.has_custom_bin
                        and not info.is_trivial_pod
                    ):
                        raise Error(
                            "World.snapshot_blob: non-trivial component "
                            + String(info.component_hash)
                            + " lacks binary or SchemaRegistry TLV hooks"
                        )
        for s in range(len(self.sparse_sets)):
            ref sset = self.sparse_sets[s]
            if len(sset.dense_entities) > 0:
                var info = self.components[sset.type_id]
                if (
                    info.byte_size > 0
                    and not self.schema_registry.has_hash(info.component_hash)
                    and not info.has_custom_bin
                    and not info.is_trivial_pod
                ):
                    raise Error(
                        "World.snapshot_blob: non-trivial sparse component "
                        + String(info.component_hash)
                        + " lacks binary or SchemaRegistry TLV hooks"
                    )

        out.begin(WORLD_BLOB_TAG, WORLD_BLOB_VERSION)
        out.u32(self.current_tick)
        out.integer(self.live_entities)
        out.integer(len(self.entities))
        out.integer(len(self.free_indices))

        # Compute which registered components are actually referenced by non-empty storage
        var used_mask = ComponentBitSet()
        var non_empty_archs = 0
        for a in range(len(self.archetypes)):
            if self.archetypes[a].entity_count() > 0:
                non_empty_archs += 1
                used_mask = used_mask.union(self.archetypes[a].table_mask)
        var non_empty_sparse = 0
        for s in range(len(self.sparse_sets)):
            if len(self.sparse_sets[s].dense_entities) > 0:
                non_empty_sparse += 1
                used_mask.set(self.sparse_sets[s].type_id)

        # Registered component metadata table for saved_i -> local_i hash remapping
        out.integer(len(self.components))
        for i in range(len(self.components)):
            var info = self.components[i]
            out.u64(info.component_hash)
            out.integer(info.storage_mode)
            out.integer(info.byte_size)
            out.boolean(used_mask.test(i))

        for i in range(len(self.entities)):
            out.u32(self.entities[i].generation)
            out.boolean(self.entities[i].alive)
        if len(self.free_indices) > 0:
            out.write_bytes_raw(
                Int(self.free_indices.unsafe_ptr()),
                len(self.free_indices) * size_of[UInt32](),
            )

        out.integer(non_empty_archs)
        var out_addr = Int(Pointer(to=out))

        for a in range(len(self.archetypes)):
            ref arch = self.archetypes[a]
            if arch.entity_count() == 0:
                continue
            var wc = arch.table_mask.trimmed_word_count()
            out.u32(UInt32(wc))
            for wi in range(wc):
                out.u64(arch.table_mask.word_at(wi))
            out.integer(len(arch.chunks))
            for ch in range(len(arch.chunks)):
                ref chunk = arch.chunks[ch]
                out.integer(chunk.count)
                if chunk.count > 0:
                    out.write_bytes_raw(
                        Int(chunk.entities.unsafe_ptr()),
                        chunk.count * size_of[Entity](),
                    )
                    out.integer(len(arch.comp_type_ids))
                    for c in range(len(arch.comp_type_ids)):
                        var tid = arch.comp_type_ids[c]
                        var info = self.components[tid]
                        out.u64(info.component_hash)
                        if info.byte_size > 0:
                            var col_ptr = chunk.column_ptr(c)
                            if self.schema_registry.has_hash(info.component_hash):
                                out.u8(WORLD_COL_MODE_TLV)
                                for r in range(chunk.count):
                                    var row_ent = chunk.entities[r]
                                    var extra_unk = self.component_unknown_fields.get(
                                        row_ent.to_bits(), info.component_hash
                                    )
                                    var tlv_row = self.schema_registry.encode_raw_by_hash(
                                        info.component_hash,
                                        col_ptr + r * info.byte_size,
                                        extra_unk,
                                    )
                                    out.u32(UInt32(len(tlv_row)))
                                    if len(tlv_row) > 0:
                                        out.write_bytes_raw(Int(tlv_row.unsafe_ptr()), len(tlv_row))
                                    _ = len(tlv_row)
                            elif info.has_custom_bin:
                                out.u8(WORLD_COL_MODE_CUSTOM)
                                for r in range(chunk.count):
                                    info.write_custom_bin(col_ptr + r * info.byte_size, out_addr)
                            else:
                                out.u8(WORLD_COL_MODE_RAW)
                                out.write_bytes_raw(col_ptr, chunk.count * info.byte_size)

        out.integer(non_empty_sparse)
        for s in range(len(self.sparse_sets)):
            ref sset = self.sparse_sets[s]
            var scnt = len(sset.dense_entities)
            if scnt == 0:
                continue
            var info = self.components[sset.type_id]
            out.u64(info.component_hash)
            out.integer(scnt)
            out.write_bytes_raw(
                Int(sset.dense_entities.unsafe_ptr()),
                scnt * size_of[Entity](),
            )
            if info.byte_size > 0:
                if self.schema_registry.has_hash(info.component_hash):
                    out.u8(WORLD_COL_MODE_TLV)
                    for r in range(scnt):
                        var row_ent = sset.dense_entities[r]
                        var extra_unk = self.component_unknown_fields.get(
                            row_ent.to_bits(), info.component_hash
                        )
                        var tlv_row = self.schema_registry.encode_raw_by_hash(
                            info.component_hash,
                            sset.value_ptr(r),
                            extra_unk,
                        )
                        out.u32(UInt32(len(tlv_row)))
                        if len(tlv_row) > 0:
                            out.write_bytes_raw(Int(tlv_row.unsafe_ptr()), len(tlv_row))
                        _ = len(tlv_row)
                elif info.has_custom_bin:
                    out.u8(WORLD_COL_MODE_CUSTOM)
                    for r in range(scnt):
                        info.write_custom_bin(sset.value_ptr(r), out_addr)
                else:
                    out.u8(WORLD_COL_MODE_RAW)
                    out.write_bytes_raw(sset.data_ptr, scnt * info.byte_size)

        # v4: Deterministically serialize live ECS `(source, relation_id, target)` edges in sorted order
        var live_rels = List[RelationEdge](capacity=len(self._rel_edges))
        for ri in range(len(self._rel_edges)):
            var edge = self._rel_edges[ri]
            if edge.alive and self.is_alive(edge.source) and self.is_alive(edge.target):
                live_rels.append(edge)
        # Canonical ascending order by `(source.to_bits(), relation_id, target.to_bits())`
        for i in range(1, len(live_rels)):
            var key = live_rels[i]
            var ks = key.source.to_bits()
            var kr = key.relation_id
            var kt = key.target.to_bits()
            var j = i - 1
            while j >= 0:
                var cs = live_rels[j].source.to_bits()
                var cr = live_rels[j].relation_id
                var ct = live_rels[j].target.to_bits()
                if cs > ks or (cs == ks and (cr > kr or (cr == kr and ct > kt))):
                    live_rels[j + 1] = live_rels[j]
                    j -= 1
                else:
                    break
            live_rels[j + 1] = key
        out.integer(len(live_rels))
        for ri in range(len(live_rels)):
            var edge = live_rels[ri]
            out.u64(edge.source.to_bits())
            out.u64(edge.relation_id)
            out.u64(edge.target.to_bits())
            out.boolean(edge.cascade_despawn)
        out.end()

    def _abort_partial_chunk(
        self,
        mut chunk: ArchetypeChunk,
        col_ready: List[Bool],
        partial_col: Int,
        partial_rows: Int,
    ):
        for c in range(len(chunk.comp_type_ids)):
            var tid = chunk.comp_type_ids[c]
            var info = self.components[tid]
            if info.byte_size > 0 and not info.is_trivial_pod:
                var base = chunk.column_ptr(c)
                if col_ready[c]:
                    for r in range(chunk.count):
                        info.drop_at(base + r * info.byte_size)
                elif c == partial_col:
                    for r in range(partial_rows):
                        info.drop_at(base + r * info.byte_size)
        chunk.count = 0
        chunk.entities.clear()

    def _find_or_create_staged_archetype(
        self,
        mut staged_archetypes: List[Archetype],
        mask: ComponentBitSet,
    ) -> Int:
        for i in range(len(staged_archetypes)):
            if staged_archetypes[i].table_mask == mask:
                return i
        var ids = List[Int]()
        var sizes = List[Int]()
        var wc = mask.trimmed_word_count()
        for wi in range(wc):
            var w = mask.word_at(wi)
            while w != 0:
                var tid = wi * 64 + _ctz64(w)
                w &= w - 1
                ids.append(tid)
                sizes.append(self.components[tid].byte_size)
        var new_id = len(staged_archetypes)
        staged_archetypes.append(Archetype(new_id, mask, ids, sizes, self.chunk_rows))
        return new_id

    def _drop_staged_state(
        self,
        mut staged_archetypes: List[Archetype],
        mut staged_sparse: List[SparseSet],
    ):
        for a in range(len(staged_archetypes)):
            ref arch = staged_archetypes[a]
            for ch in range(len(arch.chunks)):
                ref chunk = arch.chunks[ch]
                for c in range(len(arch.comp_type_ids)):
                    var tid = arch.comp_type_ids[c]
                    var info = self.components[tid]
                    if info.byte_size > 0 and not info.is_trivial_pod:
                        var base = chunk.column_ptr(c)
                        for r in range(chunk.count):
                            info.drop_at(base + r * info.byte_size)
                chunk.count = 0
                chunk.entities.clear()
        for s in range(len(staged_sparse)):
            var tid = staged_sparse[s].type_id
            staged_sparse[s].clear_with_drop(self.components[tid])

    def restore_blob(mut self, data: Span[UInt8, _], reader_version: Int = 2) raises:
        """Restores `World` from either a `SchemaTlv` (`FCK2`) envelope (validating `TypeTreeSchema`
        and preserving unread fields into `self.preserved_unknown_fields`) or a raw legacy `ECS2` blob."""
        comptime TAG_WORLD_TICK = schema_tag["world_tick"]()
        comptime TAG_LIVE_ENTS = schema_tag["live_entities"]()
        comptime TAG_ECS2_BLOB = schema_tag["ecs2_blob"]()
        var buf = List[UInt8](capacity=max(1, len(data)))
        if len(data) > 0:
            buf.resize(unsafe_uninit_length=len(data))
            _ = external_call["memcpy", Int](
                Int(buf.unsafe_ptr()), Int(data.unsafe_ptr()), len(data)
            )
        var is_tlv = (
            len(buf) >= 4
            and (
                UInt32(buf[0])
                | (UInt32(buf[1]) << 8)
                | (UInt32(buf[2]) << 16)
                | (UInt32(buf[3]) << 24)
            )
            == CKPT_V2_MAGIC
        )
        if is_tlv:
            var tlv = SchemaTlvReader(buf^)
            tlv.validate_reader_version(reader_version, "World.restore_blob")
            _ = tlv.read_int(TAG_WORLD_TICK, 0)
            _ = tlv.read_int(TAG_LIVE_ENTS, 0)
            var ecs2_bytes = tlv.read_bytes(TAG_ECS2_BLOB)
            if len(ecs2_bytes) == 0:
                raise Error("World.restore_blob: missing ecs2_blob payload in TLV envelope")
            var unknown_bag = tlv.extract_unknown_fields()
            var reader = BlobReader(ecs2_bytes^)
            self.restore_blob(reader)
            self.preserved_unknown_fields = unknown_bag^
            return
        var reader = BlobReader(buf^)
        self.restore_blob(reader)
        self.preserved_unknown_fields.clear()

    def restore_blob(mut self, mut reader: BlobReader) raises:
        """Restores `World` from a `snapshot_blob` buffer (`<0.2 ms`), remapping component IDs by
        `COMPONENT_ID` hash and staging all data before mutating `self` so any error leaves `self` untouched."""
        var blob_ver = reader.enter(WORLD_BLOB_TAG, WORLD_BLOB_VERSION)
        if blob_ver != 3 and blob_ver != WORLD_BLOB_VERSION:
            raise Error("World.restore_blob: unsupported ECS2 blob version " + String(blob_ver))
        var saved_tick = reader.u32()
        var saved_live = reader.integer()
        var ent_len = reader.integer()
        var free_len = reader.integer()
        var saved_comp_count = reader.integer()
        if (
            reader.failed
            or saved_live < 0
            or ent_len < 0
            or free_len < 0
            or saved_comp_count < 0
            or saved_live > ent_len
        ):
            raise Error("World.restore_blob: corrupted ECS2 header")
        if (
            not _blob_fits(reader, ent_len, 5)
            or not _blob_fits(reader, free_len, size_of[UInt32]())
            or not _blob_fits(reader, saved_comp_count, 25)
        ):
            raise Error("World.restore_blob: header counts exceed blob size")

        # Validate & remap saved_i -> local_i BEFORE staging/mutating self!
        var saved_to_local = List[Int](length=saved_comp_count, fill=-1)
        var saved_local_bsz = List[Int](length=len(self.components), fill=-1)
        for si in range(saved_comp_count):
            var chash = reader.u64()
            var smode = reader.integer()
            var bsz = reader.integer()
            var is_used = reader.boolean()
            if reader.failed:
                raise Error("World.restore_blob: truncated component metadata table")
            var local_tid = self.find_component_by_hash(chash)
            var has_schema = self.schema_registry.has_hash(chash)
            if is_used:
                if local_tid < 0:
                    raise Error("World.restore_blob: unregistered component ID " + String(chash))
                if self.components[local_tid].storage_mode != smode:
                    raise Error(
                        "World.restore_blob: storage mode mismatch for component ID " + String(chash)
                    )
                if self.components[local_tid].byte_size != bsz and not has_schema:
                    raise Error(
                        "World.restore_blob: byte size mismatch for component ID " + String(chash)
                    )
                saved_to_local[si] = local_tid
                saved_local_bsz[local_tid] = bsz
            elif (
                local_tid >= 0
                and self.components[local_tid].storage_mode == smode
                and (self.components[local_tid].byte_size == bsz or has_schema)
            ):
                saved_to_local[si] = local_tid
                saved_local_bsz[local_tid] = bsz

        var staged_entities = List[EntityRecord](capacity=max(1, ent_len))
        var alive_count = 0
        for _ in range(ent_len):
            var gen = reader.u32()
            var is_alive = reader.boolean()
            if reader.failed:
                raise Error("World.restore_blob: truncated ECS2 entity records")
            if gen == 0 or (gen & PROVISIONAL_GEN_BIT) != 0 or gen > MAX_LIVE_GENERATION:
                raise Error("World.restore_blob: invalid or provisional entity generation")
            staged_entities.append(EntityRecord(gen, is_alive, -1, -1, -1, ComponentBitSet()))
            if is_alive:
                alive_count += 1
        if alive_count != saved_live:
            raise Error("World.restore_blob: live entity count does not match entity records")

        var staged_free = List[UInt32](capacity=max(1, free_len))
        staged_free.resize(unsafe_uninit_length=free_len)
        if free_len > 0:
            if not reader.read_bytes_raw(
                Int(staged_free.unsafe_ptr()), free_len * size_of[UInt32]()
            ):
                raise Error("World.restore_blob: truncated ECS2 free list")
        var seen_free = List[Bool](length=ent_len, fill=False)
        for i in range(free_len):
            var fidx = Int(staged_free[i])
            if fidx < 0 or fidx >= ent_len or staged_entities[fidx].alive or seen_free[fidx]:
                raise Error("World.restore_blob: free list names a live, duplicate, or out-of-range entity")
            seen_free[fidx] = True

        # Decode archetypes, chunks, and sparse sets into staged storage before mutating `self`.
        var staged_archetypes = List[Archetype]()
        var empty_ids = List[Int]()
        var empty_sizes = List[Int]()
        staged_archetypes.append(Archetype(0, ComponentBitSet(), empty_ids, empty_sizes, self.chunk_rows))
        var staged_sparse = List[SparseSet]()
        var staged_sparse_sidx = List[Int]()
        var staged_comp_unknown = EntityComponentUnknownMap()

        var reader_addr = Int(Pointer(to=reader))
        var num_archs = reader.integer()
        if num_archs < 0 or reader.failed or not _blob_fits(reader, num_archs, 12):
            raise Error("World.restore_blob: corrupted archetype count")

        for _ in range(num_archs):
            var wc = Int(reader.u32())
            if wc < 0 or reader.failed or not _blob_fits(reader, wc, 8):
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: corrupted archetype mask word count")
            var local_mask = ComponentBitSet()
            for wi in range(wc):
                var word = reader.u64()
                if reader.failed:
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: truncated archetype mask words")
                while word != 0:
                    var saved_tid = wi * 64 + _ctz64(word)
                    word &= word - 1
                    if saved_tid < 0 or saved_tid >= saved_comp_count or saved_to_local[saved_tid] < 0:
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error("World.restore_blob: unregistered component ID in archetype mask")
                    var local_tid = saved_to_local[saved_tid]
                    if not self.table_comp_mask.test(local_tid):
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error("World.restore_blob: non-table component in archetype table_mask")
                    local_mask.set(local_tid)

            var dst_arch = self._find_or_create_staged_archetype(staged_archetypes, local_mask)
            var num_chunks = reader.integer()
            if num_chunks < 0 or reader.failed or not _blob_fits(reader, num_chunks, 8):
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: corrupted chunk count")

            for _ in range(num_chunks):
                var cnt = reader.integer()
                if cnt < 0 or reader.failed or not _blob_fits(reader, cnt, size_of[Entity]()):
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: corrupted chunk row count")
                var dst_ch = len(staged_archetypes[dst_arch].chunks)
                var chunk = ArchetypeChunk(
                    staged_archetypes[dst_arch].comp_type_ids,
                    staged_archetypes[dst_arch].col_elem_sizes,
                    max(self.chunk_rows, cnt),
                )
                chunk.count = cnt
                if cnt > 0:
                    chunk.entities.resize(unsafe_uninit_length=cnt)
                    if not reader.read_bytes_raw(
                        Int(chunk.entities.unsafe_ptr()), cnt * size_of[Entity]()
                    ):
                        chunk.count = 0
                        chunk.entities.clear()
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error("World.restore_blob: truncated ECS2 chunk entities")
                    for r in range(cnt):
                        var e = chunk.entities[r]
                        var eidx = Int(e.index)
                        if (
                            eidx < 0
                            or eidx >= len(staged_entities)
                            or not staged_entities[eidx].alive
                            or staged_entities[eidx].generation != e.generation
                            or staged_entities[eidx].archetype_id != -1
                        ):
                            chunk.count = 0
                            chunk.entities.clear()
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error(
                                "World.restore_blob: chunk names a dead, stale, duplicate or out-of-range entity"
                            )
                        staged_entities[eidx].archetype_id = Int32(dst_arch)
                        staged_entities[eidx].chunk_idx = Int32(dst_ch)
                        staged_entities[eidx].row_in_chunk = Int32(r)

                    var saved_cols = reader.integer()
                    if saved_cols != len(staged_archetypes[dst_arch].comp_type_ids) or reader.failed:
                        chunk.count = 0
                        chunk.entities.clear()
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error("World.restore_blob: column count mismatch in archetype")

                    var col_ready = List[Bool](length=saved_cols, fill=False)
                    for _ in range(saved_cols):
                        var chash = reader.u64()
                        if reader.failed:
                            self._abort_partial_chunk(chunk, col_ready, -1, 0)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: truncated column component ID")
                        var tid = self.find_component_by_hash(chash)
                        if tid < 0:
                            self._abort_partial_chunk(chunk, col_ready, -1, 0)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: unregistered component ID " + String(chash))
                        var col_idx = staged_archetypes[dst_arch].col_index(tid)
                        if col_idx < 0:
                            self._abort_partial_chunk(chunk, col_ready, -1, 0)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: component column missing in archetype")
                        if col_ready[col_idx]:
                            self._abort_partial_chunk(chunk, col_ready, -1, 0)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: duplicate component column in archetype")
                        var info = self.components[tid]
                        chunk.mark_all_groups_changed(col_idx, saved_tick)
                        if info.byte_size > 0:
                            var col_ptr = chunk.column_ptr(col_idx)
                            if col_ptr == 0:
                                self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                self._drop_staged_state(staged_archetypes, staged_sparse)
                                raise Error("World.restore_blob: null column buffer")
                            var mode_tag = reader.u8()
                            if reader.failed:
                                self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                self._drop_staged_state(staged_archetypes, staged_sparse)
                                raise Error("World.restore_blob: truncated column encoding tag")
                            if mode_tag == WORLD_COL_MODE_TLV:
                                if (
                                    not self.schema_registry.has_hash(chash)
                                    or not self.schema_registry.can_default_init_by_hash(chash)
                                ):
                                    self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                    self._drop_staged_state(staged_archetypes, staged_sparse)
                                    raise Error(
                                        "World.restore_blob: missing SchemaRegistry TLV codec/default-init for component ID "
                                        + String(chash)
                                    )
                                for r in range(cnt):
                                    var row_len = Int(reader.u32())
                                    if reader.failed or row_len < 0 or not _blob_fits(reader, row_len, 1):
                                        self._abort_partial_chunk(chunk, col_ready, col_idx, r)
                                        self._drop_staged_state(staged_archetypes, staged_sparse)
                                        raise Error("World.restore_blob: truncated TLV column row length")
                                    var row_bytes = List[UInt8](length=row_len, fill=0)
                                    if row_len > 0:
                                        if not reader.read_bytes_raw(Int(row_bytes.unsafe_ptr()), row_len):
                                            self._abort_partial_chunk(chunk, col_ready, col_idx, r)
                                            self._drop_staged_state(staged_archetypes, staged_sparse)
                                            raise Error("World.restore_blob: truncated TLV column row bytes")
                                    var slot_addr = col_ptr + r * info.byte_size
                                    if not self.schema_registry.default_init_by_hash(chash, slot_addr):
                                        self._abort_partial_chunk(chunk, col_ready, col_idx, r)
                                        self._drop_staged_state(staged_archetypes, staged_sparse)
                                        raise Error("World.restore_blob: failed to default-init TLV column slot")
                                    var row_unk = UnknownFieldBag()
                                    try:
                                        _ = self.schema_registry.decode_raw_by_hash(
                                            chash, row_bytes, slot_addr, row_unk
                                        )
                                    except e:
                                        info.drop_at(slot_addr)
                                        self._abort_partial_chunk(chunk, col_ready, col_idx, r)
                                        self._drop_staged_state(staged_archetypes, staged_sparse)
                                        raise Error("World.restore_blob: TLV column decode failed: " + String(e))
                                    if row_unk.count() > 0:
                                        staged_comp_unknown.set(chunk.entities[r].to_bits(), chash, row_unk)
                            elif mode_tag == WORLD_COL_MODE_CUSTOM:
                                if not info.has_custom_bin:
                                    self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                    self._drop_staged_state(staged_archetypes, staged_sparse)
                                    raise Error("World.restore_blob: missing custom binary codec")
                                for r in range(cnt):
                                    if not info.read_custom_bin(col_ptr + r * info.byte_size, reader_addr):
                                        self._abort_partial_chunk(chunk, col_ready, col_idx, r)
                                        self._drop_staged_state(staged_archetypes, staged_sparse)
                                        raise Error("World.restore_blob: custom component binary read failed")
                                    # A successful hook owns the current row even if it advanced past the blob.
                                    if reader.failed or reader.offset < 0 or reader.offset > reader.limit():
                                        self._abort_partial_chunk(chunk, col_ready, col_idx, r + 1)
                                        self._drop_staged_state(staged_archetypes, staged_sparse)
                                        raise Error("World.restore_blob: custom component overran blob payload")
                            elif mode_tag == WORLD_COL_MODE_RAW:
                                if not info.is_trivial_pod:
                                    self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                    self._drop_staged_state(staged_archetypes, staged_sparse)
                                    raise Error("World.restore_blob: non-trivial component cannot raw-memcpy")
                                if saved_local_bsz[tid] >= 0 and saved_local_bsz[tid] != info.byte_size:
                                    self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                    self._drop_staged_state(staged_archetypes, staged_sparse)
                                    raise Error(
                                        "World.restore_blob: byte size mismatch for raw-memcpy component ID "
                                        + String(chash)
                                    )
                                if not reader.read_bytes_raw(col_ptr, cnt * info.byte_size):
                                    self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                    self._drop_staged_state(staged_archetypes, staged_sparse)
                                    raise Error("World.restore_blob: truncated ECS2 column bytes")
                            elif mode_tag == 2:
                                self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                self._drop_staged_state(staged_archetypes, staged_sparse)
                                raise Error(
                                    "World.restore_blob: legacy Clone Vault tag 2 is unsupported for component ID "
                                    + String(chash)
                                )
                            else:
                                self._abort_partial_chunk(chunk, col_ready, -1, 0)
                                self._drop_staged_state(staged_archetypes, staged_sparse)
                                raise Error("World.restore_blob: unknown column encoding tag")
                        col_ready[col_idx] = True
                staged_archetypes[dst_arch].chunks.append(chunk^)

        for i in range(len(staged_entities)):
            if staged_entities[i].alive and staged_entities[i].archetype_id < 0:
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: live entity is missing from every archetype chunk")

        var num_sparse = reader.integer()
        if num_sparse < 0 or reader.failed or not _blob_fits(reader, num_sparse, 16):
            self._drop_staged_state(staged_archetypes, staged_sparse)
            raise Error("World.restore_blob: corrupted sparse set count")

        var seen_sparse = ComponentBitSet()
        for _ in range(num_sparse):
            var chash = reader.u64()
            if reader.failed:
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: truncated sparse component ID")
            var tid = self.find_component_by_hash(chash)
            if tid < 0:
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: unregistered component ID " + String(chash))
            var scnt = reader.integer()
            if scnt < 0 or reader.failed or not _blob_fits(reader, scnt, size_of[Entity]()):
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: corrupted sparse entity count")
            var sidx = self.comp_to_sparse[tid]
            if sidx < 0:
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: component is not STORAGE_SPARSE")
            if seen_sparse.test(tid):
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: duplicate sparse component in blob")
            seen_sparse.set(tid)

            var info = self.components[tid]
            var sset = SparseSet(tid, info.byte_size)
            if not sset._ensure_data_capacity(scnt, info):
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: failed to allocate sparse buffer")
            var sp_ents = List[Entity](capacity=max(1, scnt))
            sp_ents.resize(unsafe_uninit_length=scnt)
            if scnt > 0:
                if not reader.read_bytes_raw(Int(sp_ents.unsafe_ptr()), scnt * size_of[Entity]()):
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: truncated ECS2 sparse entities")

            if info.byte_size > 0 and scnt > 0:
                if sset.data_ptr == 0:
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: null sparse buffer")
                var mode_tag = reader.u8()
                if reader.failed:
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: truncated sparse encoding tag")
                if mode_tag == WORLD_COL_MODE_TLV:
                    if (
                        not self.schema_registry.has_hash(chash)
                        or not self.schema_registry.can_default_init_by_hash(chash)
                    ):
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error(
                            "World.restore_blob: missing sparse SchemaRegistry TLV codec/default-init for component ID "
                            + String(chash)
                        )
                    for di in range(scnt):
                        var row_len = Int(reader.u32())
                        if reader.failed or row_len < 0 or not _blob_fits(reader, row_len, 1):
                            for prev_di in range(di):
                                info.drop_at(sset.data_ptr + prev_di * info.byte_size)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: truncated sparse TLV row length")
                        var row_bytes = List[UInt8](length=row_len, fill=0)
                        if row_len > 0:
                            if not reader.read_bytes_raw(Int(row_bytes.unsafe_ptr()), row_len):
                                for prev_di in range(di):
                                    info.drop_at(sset.data_ptr + prev_di * info.byte_size)
                                self._drop_staged_state(staged_archetypes, staged_sparse)
                                raise Error("World.restore_blob: truncated sparse TLV row bytes")
                        var slot_addr = sset.data_ptr + di * info.byte_size
                        if not self.schema_registry.default_init_by_hash(chash, slot_addr):
                            for prev_di in range(di):
                                info.drop_at(sset.data_ptr + prev_di * info.byte_size)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: failed to default-init sparse TLV slot")
                        var row_unk = UnknownFieldBag()
                        try:
                            _ = self.schema_registry.decode_raw_by_hash(
                                chash, row_bytes, slot_addr, row_unk
                            )
                        except e:
                            info.drop_at(slot_addr)
                            for prev_di in range(di):
                                info.drop_at(sset.data_ptr + prev_di * info.byte_size)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: sparse TLV decode failed: " + String(e))
                        if row_unk.count() > 0:
                            staged_comp_unknown.set(sp_ents[di].to_bits(), chash, row_unk)
                elif mode_tag == WORLD_COL_MODE_CUSTOM:
                    if not info.has_custom_bin:
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error("World.restore_blob: missing sparse custom binary codec")
                    for di in range(scnt):
                        if not info.read_custom_bin(sset.data_ptr + di * info.byte_size, reader_addr):
                            for prev_di in range(di):
                                info.drop_at(sset.data_ptr + prev_di * info.byte_size)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: sparse custom binary read failed")
                        if reader.failed or reader.offset < 0 or reader.offset > reader.limit():
                            for prev_di in range(di + 1):
                                info.drop_at(sset.data_ptr + prev_di * info.byte_size)
                            self._drop_staged_state(staged_archetypes, staged_sparse)
                            raise Error("World.restore_blob: sparse custom component overran blob payload")
                elif mode_tag == WORLD_COL_MODE_RAW:
                    if not info.is_trivial_pod:
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error("World.restore_blob: non-trivial sparse component cannot raw-memcpy")
                    if saved_local_bsz[tid] >= 0 and saved_local_bsz[tid] != info.byte_size:
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error(
                            "World.restore_blob: byte size mismatch for raw-memcpy sparse component ID "
                            + String(chash)
                        )
                    if not reader.read_bytes_raw(sset.data_ptr, scnt * info.byte_size):
                        self._drop_staged_state(staged_archetypes, staged_sparse)
                        raise Error("World.restore_blob: truncated ECS2 sparse bytes")
                elif mode_tag == 2:
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error(
                        "World.restore_blob: legacy Clone Vault tag 2 is unsupported for sparse component ID "
                        + String(chash)
                    )
                else:
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: unknown sparse encoding tag")

            sset.dense_entities = sp_ents^
            sset.changed_ticks = List[UInt32](length=scnt, fill=saved_tick)
            for di in range(scnt):
                var eidx = Int(sset.dense_entities[di].index)
                if (
                    eidx < 0
                    or eidx >= len(staged_entities)
                    or not staged_entities[eidx].alive
                    or staged_entities[eidx].generation != sset.dense_entities[di].generation
                    or staged_entities[eidx].sparse_mask.test(tid)
                ):
                    sset.clear_with_drop(info)
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: sparse set names a dead, stale, duplicate or out-of-range entity")
                var page = eidx >> SPARSE_PAGE_BITS
                sset._ensure_page(page)
                sset.pages[page][eidx & SPARSE_PAGE_MASK] = Int32(di)
                staged_entities[eidx].sparse_mask.set(tid)

            staged_sparse.append(sset^)
            staged_sparse_sidx.append(sidx)

        # v4: Stage live ECS relation edges (v3 blobs cleanly restore with empty relations)
        var staged_rel_edges = List[RelationEdge]()
        var staged_rel_by_source = Dict[UInt64, List[Int]]()
        var staged_rel_by_target = Dict[UInt64, List[Int]]()
        if blob_ver >= 4:
            var num_rels = reader.integer()
            if num_rels < 0 or reader.failed or not _blob_fits(reader, num_rels, 25):
                self._drop_staged_state(staged_archetypes, staged_sparse)
                raise Error("World.restore_blob: corrupted ECS2 relation edge count")
            staged_rel_edges.reserve(num_rels)
            for _ in range(num_rels):
                var src_bits = reader.u64()
                var rel_id = reader.u64()
                var dst_bits = reader.u64()
                var cascade = reader.boolean()
                if reader.failed:
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error("World.restore_blob: truncated ECS2 relation edges")
                var src_e = Entity.from_bits(src_bits)
                var dst_e = Entity.from_bits(dst_bits)
                var sidx_e = Int(src_e.index)
                var didx_e = Int(dst_e.index)
                if (
                    sidx_e < 0
                    or sidx_e >= len(staged_entities)
                    or not staged_entities[sidx_e].alive
                    or staged_entities[sidx_e].generation != src_e.generation
                    or didx_e < 0
                    or didx_e >= len(staged_entities)
                    or not staged_entities[didx_e].alive
                    or staged_entities[didx_e].generation != dst_e.generation
                ):
                    self._drop_staged_state(staged_archetypes, staged_sparse)
                    raise Error(
                        "World.restore_blob: relation edge names a dead, stale, or out-of-range entity"
                    )
                # Deduplicate identical `(source, relation_id, target)` triples cleanly
                var dup_idx = -1
                var s_opt = staged_rel_by_source.get(src_bits)
                if s_opt:
                    ref slst = s_opt.value()
                    for k in range(len(slst)):
                        var ei = slst[k]
                        if (
                            staged_rel_edges[ei].relation_id == rel_id
                            and staged_rel_edges[ei].target == dst_e
                        ):
                            dup_idx = ei
                            break
                if dup_idx >= 0:
                    staged_rel_edges[dup_idx].cascade_despawn = cascade
                    continue
                var eidx = len(staged_rel_edges)
                staged_rel_edges.append(RelationEdge(src_e, rel_id, dst_e, cascade, True))
                if s_opt:
                    var nl = s_opt.value().copy()
                    nl.append(eidx)
                    staged_rel_by_source[src_bits] = nl^
                else:
                    var nl = List[Int](capacity=4)
                    nl.append(eidx)
                    staged_rel_by_source[src_bits] = nl^
                var t_opt = staged_rel_by_target.get(dst_bits)
                if t_opt:
                    var tl = t_opt.value().copy()
                    tl.append(eidx)
                    staged_rel_by_target[dst_bits] = tl^
                else:
                    var tl = List[Int](capacity=4)
                    tl.append(eidx)
                    staged_rel_by_target[dst_bits] = tl^

        try:
            reader.leave()
        except err:
            self._drop_staged_state(staged_archetypes, staged_sparse)
            raise Error(String(err))

        # Commit staged state atomically after all validation & `reader.leave()` succeed.
        self._drop_all_live_components()
        self.current_tick = saved_tick
        self.restore_epoch += 1
        self.entity_topology_epoch += 1
        self.clear_removal_events()
        self.live_entities = saved_live
        self.entities = staged_entities^
        self.free_indices = staged_free^
        self.archetypes = staged_archetypes^
        self.component_unknown_fields = staged_comp_unknown^
        self._rel_edges = staged_rel_edges^
        self._rel_by_source = staged_rel_by_source^
        self._rel_by_target = staged_rel_by_target^
        self._rebuild_archetype_indices()
        self.query_cache.invalidate_all()
        for i in range(len(staged_sparse)):
            var sidx = staged_sparse_sidx[i]
            swap(self.sparse_sets[sidx], staged_sparse[i])

    # ---- Flint v6 Cached QueryState & Zero-Indirect-Call Arbitrary-Arity Chunk Iteration ----

    @always_inline
    def _sparse_value_ptr_by_sidx(self, sidx: Int, entity_index: UInt32) -> Int:
        if sidx < 0 or sidx >= len(self.sparse_sets):
            return 0
        var di = self.sparse_sets[sidx].dense_index_of(entity_index)
        if di < 0:
            return 0
        return self.sparse_sets[sidx].value_ptr(di)

    def query_state(
        self,
        required_tids: List[Int],
        excluded_mask: ComponentBitSet = ComponentBitSet(),
    ) -> QueryState:
        """Creates a cached `QueryState` pre-synced against the current `archetype_generation`."""
        var qs = QueryState(required_tids, excluded_mask)
        _ = qs.sync(self)
        return qs^

    def _build_query_chunk_views(
        mut self,
        mut query: QueryState,
        write_mask: ComponentBitSet,
        changed_since: UInt32,
    ) -> Int:
        """Populates `query._chunk_scratch` with contiguous matching `ChunkView` runs across
        both `STORAGE_TABLE` and `STORAGE_SPARSE` components, handling `changed_since` and `write_mask`."""
        _ = query.sync(self)
        query._chunk_scratch.clear()
        var n_cols = min(query.required_count, MAX_CHUNK_QUERY_COLS)
        var has_writes = not write_mask.is_empty()
        var total_visited = 0
        var tick = self.current_tick
        var w_addr = Int(Pointer(to=self))
        var ent_stride = size_of[Entity]()

        # Fast sparse-driver path when the smallest required STORAGE_SPARSE set is empty or much
        # smaller than the matched archetype entity count (avoids scanning large dense tables).
        if not query.req_sparse_mask.is_empty():
            var drv = self._smallest_sparse_driver(query.req_sparse_mask)
            if drv[0] < 0 or drv[1] == 0:
                return 0
            if drv[0] >= 0:
                var matched_table_ents = 0
                for mi in range(len(query.matched_archetypes)):
                    matched_table_ents += self.archetypes[query.matched_archetypes[mi]].entity_count()
                if drv[1] * 4 < matched_table_ents:
                    var drv_sidx = drv[0]
                    var req_table = query.required_mask.intersection(self.table_comp_mask)
                    var ex_table = query.excluded_mask.intersection(self.table_comp_mask)
                    var has_ex_sp = not query.ex_sparse_mask.is_empty()
                    var n_drv = len(self.sparse_sets[drv_sidx].dense_entities)
                    var matched_ents = List[Entity](capacity=min(n_drv, 256))
                    for di in range(n_drv):
                        var e = self.sparse_sets[drv_sidx].dense_entities[di]
                        var eidx = Int(e.index)
                        if eidx < 0 or eidx >= len(self.entities):
                            continue
                        ref erec = self.entities[eidx]
                        if not erec.alive or erec.generation != e.generation:
                            continue
                        if not erec.sparse_mask.contains_all(query.req_sparse_mask):
                            continue
                        if has_ex_sp and erec.sparse_mask.intersects(query.ex_sparse_mask):
                            continue
                        var arch_id = Int(erec.archetype_id)
                        if arch_id < 0 or arch_id >= len(self.archetypes):
                            continue
                        ref arch = self.archetypes[arch_id]
                        if not arch.table_mask.contains_all(req_table):
                            continue
                        if arch.table_mask.intersects(ex_table):
                            continue
                        var ch_idx = Int(erec.chunk_idx)
                        var row = Int(erec.row_in_chunk)
                        if changed_since > 0:
                            var row_chg = False
                            for k in range(n_cols):
                                if query.col_is_sparse[k] != 0:
                                    var sidx = Int(query.col_sparse_sidx[k])
                                    if sidx >= 0:
                                        var sdi = self.sparse_sets[sidx].dense_index_of(e.index)
                                        if sdi >= 0 and self.sparse_sets[sidx].changed_ticks[sdi] > changed_since:
                                            row_chg = True
                                            break
                                else:
                                    var ci = arch.col_index(query.required_tids[k])
                                    if ci >= 0 and arch.chunks[ch_idx].row_changed_since(ci, row, changed_since):
                                        row_chg = True
                                        break
                            if not row_chg:
                                continue
                        var base_ents_ptr = Int(arch.chunks[ch_idx].entities.unsafe_ptr())
                        var run_ptrs = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                        var col_strides = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                        for k in range(n_cols):
                            col_strides[k] = Int(query.col_elem_sizes[k])
                            if query.col_is_sparse[k] == 0:
                                var ci = arch.col_index(query.required_tids[k])
                                if ci >= 0:
                                    col_strides[k] = arch.chunks[ch_idx].col_elem_sizes[ci]
                                    var cptr = arch.chunks[ch_idx].column_ptr(ci)
                                    if cptr != 0:
                                        run_ptrs[k] = cptr + row * col_strides[k]
                        query._chunk_scratch.append(
                            ChunkView(
                                arch_id,
                                ch_idx,
                                1,
                                base_ents_ptr + row * ent_stride,
                                total_visited,
                                n_cols,
                                run_ptrs^,
                                col_strides^,
                                w_addr,
                                query.col_is_sparse.copy(),
                                query.col_sparse_sidx.copy(),
                            )
                        )
                        total_visited += 1
                        if has_writes:
                            matched_ents.append(e)
                    if has_writes:
                        for wi in range(len(matched_ents)):
                            var we = matched_ents[wi]
                            var weidx = Int(we.index)
                            var wa = Int(self.entities[weidx].archetype_id)
                            var wc = Int(self.entities[weidx].chunk_idx)
                            var wr = Int(self.entities[weidx].row_in_chunk)
                            for k in range(n_cols):
                                if write_mask.test(query.required_tids[k]):
                                    if query.col_is_sparse[k] != 0:
                                        var sidx = Int(query.col_sparse_sidx[k])
                                        if sidx >= 0:
                                            var sdi = self.sparse_sets[sidx].dense_index_of(we.index)
                                            if sdi >= 0:
                                                self.sparse_sets[sidx].changed_ticks[sdi] = tick
                                    else:
                                        var ci = self.archetypes[wa].col_index(query.required_tids[k])
                                        if ci >= 0:
                                            self.archetypes[wa].chunks[wc].mark_changed(ci, wr, tick)
                    return total_visited

        for mi in range(len(query.matched_archetypes)):
            var a = query.matched_archetypes[mi]
            ref cols = query.matched_col_indices[mi]
            var n_chunks = len(self.archetypes[a].chunks)
            for ch in range(n_chunks):
                var cnt = self.archetypes[a].chunks[ch].count
                if cnt <= 0:
                    continue
                var base_ents_ptr = Int(self.archetypes[a].chunks[ch].entities.unsafe_ptr())
                var base_col_ptrs = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                var col_strides = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                for k in range(n_cols):
                    col_strides[k] = Int(query.col_elem_sizes[k])
                    if query.col_is_sparse[k] == 0:
                        var ci = Int(cols[k])
                        if ci >= 0:
                            base_col_ptrs[k] = self.archetypes[a].chunks[ch].column_ptr(ci)
                            col_strides[k] = self.archetypes[a].chunks[ch].col_elem_sizes[ci]

                if not query.has_sparse_filter:
                    if changed_since == 0:
                        if has_writes:
                            for k in range(n_cols):
                                var ci = Int(cols[k])
                                if ci >= 0 and write_mask.test(query.required_tids[k]):
                                    self.archetypes[a].chunks[ch].mark_all_groups_changed(ci, tick)
                        query._chunk_scratch.append(
                            ChunkView(
                                a,
                                ch,
                                cnt,
                                base_ents_ptr,
                                total_visited,
                                n_cols,
                                base_col_ptrs^,
                                col_strides^,
                                w_addr,
                                query.col_is_sparse.copy(),
                                query.col_sparse_sidx.copy(),
                            )
                        )
                        total_visited += cnt
                    else:
                        var any_changed = False
                        for k in range(n_cols):
                            var ci = Int(cols[k])
                            if ci >= 0 and self.archetypes[a].chunks[ch].any_group_changed_since(ci, changed_since):
                                any_changed = True
                                break
                        if not any_changed:
                            continue
                        var active_groups = (cnt + (SIMD_LANES - 1)) >> 3
                        var run_start = -1
                        var run_end = 0
                        for g in range(active_groups):
                            var g_chg = False
                            for k in range(n_cols):
                                var ci = Int(cols[k])
                                if ci >= 0 and self.archetypes[a].chunks[ch].group_changed_tick(ci, g) > changed_since:
                                    g_chg = True
                                    break
                            var rs = g << 3
                            var re = min(cnt, rs + SIMD_LANES)
                            if g_chg:
                                if has_writes:
                                    for k in range(n_cols):
                                        var ci = Int(cols[k])
                                        if ci >= 0 and write_mask.test(query.required_tids[k]):
                                            self.archetypes[a].chunks[ch].mark_changed(ci, rs, tick)
                                if run_start < 0:
                                    run_start = rs
                                run_end = re
                            elif run_start >= 0:
                                var rc = run_end - run_start
                                var run_ptrs = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                                for k in range(n_cols):
                                    if base_col_ptrs[k] != 0:
                                        run_ptrs[k] = base_col_ptrs[k] + run_start * col_strides[k]
                                query._chunk_scratch.append(
                                    ChunkView(
                                        a,
                                        ch,
                                        rc,
                                        base_ents_ptr + run_start * ent_stride,
                                        total_visited,
                                        n_cols,
                                        run_ptrs^,
                                        col_strides.copy(),
                                        w_addr,
                                        query.col_is_sparse.copy(),
                                        query.col_sparse_sidx.copy(),
                                    )
                                )
                                total_visited += rc
                                run_start = -1
                        if run_start >= 0:
                            var rc = run_end - run_start
                            var run_ptrs = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                            for k in range(n_cols):
                                if base_col_ptrs[k] != 0:
                                    run_ptrs[k] = base_col_ptrs[k] + run_start * col_strides[k]
                            query._chunk_scratch.append(
                                ChunkView(
                                    a,
                                    ch,
                                    rc,
                                    base_ents_ptr + run_start * ent_stride,
                                    total_visited,
                                    n_cols,
                                    run_ptrs^,
                                    col_strides.copy(),
                                    w_addr,
                                    query.col_is_sparse.copy(),
                                    query.col_sparse_sidx.copy(),
                                )
                            )
                            total_visited += rc
                else:
                    # Sparse-filtered chunk: coalesce matching contiguous row runs into ChunkViews.
                    # Defer write-tick stamping until after scanning all rows in this chunk so
                    # marking an 8-row dense SIMD group on row `r` cannot falsely trigger
                    # `changed_since` on sibling rows `r+1..r+7` in the same group.
                    var has_req_sp = not query.req_sparse_mask.is_empty()
                    var has_ex_sp = not query.ex_sparse_mask.is_empty()
                    var run_start = -1
                    var run_end = 0
                    var write_runs = List[Tuple[Int, Int]]()
                    for r in range(cnt):
                        var e = self.archetypes[a].chunks[ch].entities[r]
                        ref sm = self.entities[Int(e.index)].sparse_mask
                        var ok = True
                        if has_req_sp and not sm.contains_all(query.req_sparse_mask):
                            ok = False
                        if ok and has_ex_sp and sm.intersects(query.ex_sparse_mask):
                            ok = False
                        if ok and changed_since > 0:
                            var row_chg = False
                            for k in range(n_cols):
                                if query.col_is_sparse[k] != 0:
                                    var sidx = Int(query.col_sparse_sidx[k])
                                    if sidx >= 0:
                                        var di = self.sparse_sets[sidx].dense_index_of(e.index)
                                        if di >= 0 and self.sparse_sets[sidx].changed_ticks[di] > changed_since:
                                            row_chg = True
                                            break
                                else:
                                    var ci = Int(cols[k])
                                    if ci >= 0 and self.archetypes[a].chunks[ch].row_changed_since(ci, r, changed_since):
                                        row_chg = True
                                        break
                            if not row_chg:
                                ok = False
                        if ok:
                            if run_start < 0:
                                run_start = r
                            run_end = r + 1
                        elif run_start >= 0:
                            if has_writes:
                                write_runs.append((run_start, run_end))
                            var rc = run_end - run_start
                            var run_ptrs = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                            for k in range(n_cols):
                                if query.col_is_sparse[k] == 0 and base_col_ptrs[k] != 0:
                                    run_ptrs[k] = base_col_ptrs[k] + run_start * col_strides[k]
                            query._chunk_scratch.append(
                                ChunkView(
                                    a,
                                    ch,
                                    rc,
                                    base_ents_ptr + run_start * ent_stride,
                                    total_visited,
                                    n_cols,
                                    run_ptrs^,
                                    col_strides.copy(),
                                    w_addr,
                                    query.col_is_sparse.copy(),
                                    query.col_sparse_sidx.copy(),
                                )
                            )
                            total_visited += rc
                            run_start = -1
                    if run_start >= 0:
                        if has_writes:
                            write_runs.append((run_start, run_end))
                        var rc = run_end - run_start
                        var run_ptrs = Array[Int, MAX_CHUNK_QUERY_COLS](fill=0)
                        for k in range(n_cols):
                            if query.col_is_sparse[k] == 0 and base_col_ptrs[k] != 0:
                                run_ptrs[k] = base_col_ptrs[k] + run_start * col_strides[k]
                        query._chunk_scratch.append(
                            ChunkView(
                                a,
                                ch,
                                rc,
                                base_ents_ptr + run_start * ent_stride,
                                total_visited,
                                n_cols,
                                run_ptrs^,
                                col_strides.copy(),
                                w_addr,
                                query.col_is_sparse.copy(),
                                query.col_sparse_sidx.copy(),
                            )
                        )
                        total_visited += rc
                    if has_writes:
                        for wi in range(len(write_runs)):
                            var wr = write_runs[wi]
                            for r in range(wr[0], wr[1]):
                                var we = self.archetypes[a].chunks[ch].entities[r]
                                for k in range(n_cols):
                                    if write_mask.test(query.required_tids[k]):
                                        if query.col_is_sparse[k] != 0:
                                            var sidx = Int(query.col_sparse_sidx[k])
                                            if sidx >= 0:
                                                var di = self.sparse_sets[sidx].dense_index_of(we.index)
                                                if di >= 0:
                                                    self.sparse_sets[sidx].changed_ticks[di] = tick
                                        else:
                                            var ci = Int(cols[k])
                                            if ci >= 0:
                                                self.archetypes[a].chunks[ch].mark_changed(ci, r, tick)
        return total_visited

    def for_each_chunk[
        body: def(ChunkView) capturing -> None
    ](
        mut self,
        mut query: QueryState,
        write_mask: ComponentBitSet = ComponentBitSet(),
        changed_since: UInt32 = 0,
    ) -> Int:
        """Zero-indirect-call, zero-allocation cached chunk-slice iteration over arbitrary arity (1..16).

        Supports both `STORAGE_TABLE` and `STORAGE_SPARSE` required/excluded components.
        Returns total entities visited.
        """
        var total_visited = self._build_query_chunk_views(query, write_mask, changed_since)
        var n_slices = len(query._chunk_scratch)
        for si in range(n_slices):
            body(query._chunk_scratch[si])
        return total_visited

    def par_for_each_chunk[
        body: def(ChunkView, Int, Int) thin -> None
    ](
        mut self,
        mut query: QueryState,
        mut pool: JobPool,
        user_ctx: Int = 0,
        write_mask: ComponentBitSet = ComponentBitSet(),
        changed_since: UInt32 = 0,
    ) -> Int:
        """Zero-indirect-call, zero-per-row-atomic parallel chunk-slice iteration over `JobPool`.

        Supports arbitrary component arity (1..16) across both `STORAGE_TABLE` and `STORAGE_SPARSE`,
        reuses `query._chunk_scratch` for zero per-dispatch heap allocations, sets chunk-level
        implicit `ParallelCommands` ordering, and dispatches one `JobPool` task per contiguous run.
        Returns total entities scheduled across chunks.
        """
        var total_visited = self._build_query_chunk_views(query, write_mask, changed_since)
        var n_slices = len(query._chunk_scratch)
        if n_slices > 0:
            var rt_base = _ecs_runtime_base() if _ecs_runtime_ensure() else 0
            var disp = _ParChunkDispatch(
                Int(Pointer(to=pool)),
                Int(query._chunk_scratch.unsafe_ptr()),
                user_ctx,
                rt_base,
            )
            run_parallel_ctx(pool, n_slices, disp, _par_chunk_worker[body])
            # Scope ASAP-destructor keep_alive() strictly to matched archetypes & referenced sparse sets (#019).
            for mi in range(len(query.matched_archetypes)):
                var a = query.matched_archetypes[mi]
                if a >= 0 and a < len(self.archetypes):
                    for ch in range(len(self.archetypes[a].chunks)):
                        self.archetypes[a].chunks[ch].keep_alive()
            var n_cols = min(query.required_count, MAX_CHUNK_QUERY_COLS)
            for k in range(n_cols):
                if query.col_is_sparse[k] != 0:
                    var sidx = Int(query.col_sparse_sidx[k])
                    if sidx >= 0 and sidx < len(self.sparse_sets):
                        self.sparse_sets[sidx].keep_alive()
            if query.sparse_driver_sidx >= 0 and query.sparse_driver_sidx < len(self.sparse_sets):
                self.sparse_sets[query.sparse_driver_sidx].keep_alive()
            self.keep_alive()
        var keep_scratch = len(query._chunk_scratch)
        _ = keep_scratch
        return total_visited

    def merge_from_staged(
        mut self,
        staged: World,
        staged_entities: List[Entity],
    ) -> List[Entity]:
        """Single-pass commit of entities decoded on a worker thread in `staged` into `self`.

        Copies all table and sparse components directly via `ComponentInfo.copy_at` (zero JSON/LZ4
        re-decoding) and returns the newly spawned live `Entity` handles in exact slot order.
        """
        var n_src_comps = len(staged.components)
        var tid_map = List[Int](length=n_src_comps, fill=-1)
        for stid in range(n_src_comps):
            var sinfo = staged.components[stid]
            var dtid = self.find_component_by_hash(sinfo.component_hash)
            if dtid < 0 and sinfo.is_trivial_pod:
                dtid = self.register_pod_component(
                    sinfo.component_hash, sinfo.byte_size, sinfo.alignment, sinfo.storage_mode
                )
            tid_map[stid] = dtid

        var count = len(staged_entities)
        var out = List[Entity](capacity=count)
        for i in range(count):
            var src_e = staged_entities[i]
            if not staged.is_alive(src_e):
                out.append(NULL_ENTITY)
                continue
            var dst_e = self.spawn_empty()
            out.append(dst_e)

            ref srec = staged.entities[Int(src_e.index)]
            var src_arch_id = Int(srec.archetype_id)
            var src_ch = Int(srec.chunk_idx)
            var src_row = Int(srec.row_in_chunk)
            ref src_arch = staged.archetypes[src_arch_id]

            # Build destination table mask & relocate dst_e once directly into target archetype.
            var dst_mask = ComponentBitSet()
            var n_tcols = len(src_arch.comp_type_ids)
            for sc in range(n_tcols):
                var dtid = tid_map[src_arch.comp_type_ids[sc]]
                if dtid >= 0 and self.components[dtid].storage_mode == STORAGE_TABLE:
                    dst_mask.set(dtid)

            if not dst_mask.is_empty():
                var dst_arch_id = self._find_or_create_archetype(dst_mask)
                ref drec0 = self.entities[Int(dst_e.index)]
                var dst_loc = self._move_entity_archetype(
                    dst_e,
                    Int(drec0.archetype_id),
                    Int(drec0.chunk_idx),
                    Int(drec0.row_in_chunk),
                    dst_arch_id,
                    -1,
                )
                if dst_loc[0] >= 0 and dst_loc[1] >= 0:
                    for sc in range(n_tcols):
                        var stid = src_arch.comp_type_ids[sc]
                        var dtid = tid_map[stid]
                        if dtid < 0 or self.components[dtid].storage_mode != STORAGE_TABLE:
                            continue
                        var dcol = self.archetypes[dst_arch_id].col_index(dtid)
                        if dcol < 0:
                            continue
                        var dinfo = self.components[dtid]
                        if dinfo.byte_size > 0:
                            var s_ptr = src_arch.chunks[src_ch].cell_ptr(sc, src_row)
                            var d_ptr = self.archetypes[dst_arch_id].chunks[dst_loc[0]].cell_ptr(dcol, dst_loc[1])
                            dinfo.copy_at(d_ptr, s_ptr)
                        self.archetypes[dst_arch_id].chunks[dst_loc[0]].mark_changed(
                            dcol, dst_loc[1], self.current_tick
                        )
                        self._fire_on_add(dst_e, dtid)

            # Copy sparse components attached to src_e.
            var wc = srec.sparse_mask.trimmed_word_count()
            for wi in range(wc):
                var w = srec.sparse_mask.word_at(wi)
                while w != 0:
                    var stid = wi * 64 + _ctz64(w)
                    w &= w - 1
                    var dtid = tid_map[stid]
                    if dtid < 0 or self.components[dtid].storage_mode != STORAGE_SPARSE:
                        continue
                    var src_sidx = staged.comp_to_sparse[stid]
                    var dst_sidx = self.comp_to_sparse[dtid]
                    if src_sidx < 0 or dst_sidx < 0:
                        continue
                    var s_di = staged.sparse_sets[src_sidx].dense_index_of(src_e.index)
                    if s_di < 0:
                        continue
                    var dinfo = self.components[dtid]
                    var d_ptr = self.sparse_sets[dst_sidx].insert_uninit(dst_e, dinfo, self.current_tick)
                    if dinfo.byte_size > 0 and d_ptr != 0:
                        dinfo.copy_at(d_ptr, staged.sparse_sets[src_sidx].value_ptr(s_di))
                    self.entities[Int(dst_e.index)].sparse_mask.set(dtid)
                    self._fire_on_add(dst_e, dtid)
        return out^


def for_each_chunk[
    body: def(ChunkView) capturing -> None
](
    mut world: World,
    mut query: QueryState,
    write_mask: ComponentBitSet = ComponentBitSet(),
    changed_since: UInt32 = 0,
) -> Int:
    """Module-level helper forwarding to `world.for_each_chunk[body](query, ...)`."""
    return world.for_each_chunk[body](query, write_mask, changed_since)


def par_for_each_chunk[
    body: def(ChunkView, Int, Int) thin -> None
](
    mut world: World,
    mut query: QueryState,
    mut pool: JobPool,
    user_ctx: Int = 0,
    write_mask: ComponentBitSet = ComponentBitSet(),
    changed_since: UInt32 = 0,
) -> Int:
    """Module-level helper forwarding to `world.par_for_each_chunk[body](query, pool, ...)`."""
    return world.par_for_each_chunk[body](query, pool, user_ctx, write_mask, changed_since)


def for_each_cached_chunk[
    body: def(ChunkView) capturing -> None
](
    mut world: World,
    required_tids: List[Int],
    excluded_mask: ComponentBitSet = ComponentBitSet(),
    write_mask: ComponentBitSet = ComponentBitSet(),
    changed_since: UInt32 = 0,
) -> Int:
    """Module-level helper forwarding to `world.for_each_cached_chunk[body](...)`."""
    return world.for_each_cached_chunk[body](required_tids, excluded_mask, write_mask, changed_since)


def par_for_each_cached_chunk[
    body: def(ChunkView, Int, Int) thin -> None
](
    mut world: World,
    required_tids: List[Int],
    excluded_mask: ComponentBitSet,
    mut pool: JobPool,
    user_ctx: Int = 0,
    write_mask: ComponentBitSet = ComponentBitSet(),
    changed_since: UInt32 = 0,
) -> Int:
    """Module-level helper forwarding to `world.par_for_each_cached_chunk[body](...)`."""
    return world.par_for_each_cached_chunk[body](
        required_tids, excluded_mask, pool, user_ctx, write_mask, changed_since
    )


def for_each1[
    C0: Component,
    body: def(Entity, Pointer[C0, MutAnyOrigin]) capturing -> None,
](
    mut world: World,
    without_mask: ComponentBitSet = ComponentBitSet(),
    read_only: Bool = False,
    changed_since: UInt32 = 0,
) -> Int:
    """Module-level helper forwarding to zero-heap-alloc `world.for_each1[C0, body](...)` (#019)."""
    return world.for_each1[C0, body](without_mask, read_only, changed_since)


def for_each2[
    C0: Component,
    C1: Component,
    body: def(Entity, Pointer[C0, MutAnyOrigin], Pointer[C1, MutAnyOrigin]) capturing -> None,
](
    mut world: World,
    without_mask: ComponentBitSet = ComponentBitSet(),
    read_only: Bool = False,
    changed_since: UInt32 = 0,
) -> Int:
    """Module-level helper forwarding to zero-heap-alloc `world.for_each2[C0, C1, body](...)` (#019)."""
    return world.for_each2[C0, C1, body](without_mask, read_only, changed_since)


def for_each3[
    C0: Component,
    C1: Component,
    C2: Component,
    body: def(
        Entity,
        Pointer[C0, MutAnyOrigin],
        Pointer[C1, MutAnyOrigin],
        Pointer[C2, MutAnyOrigin],
    ) capturing -> None,
](
    mut world: World,
    without_mask: ComponentBitSet = ComponentBitSet(),
    read_only: Bool = False,
    changed_since: UInt32 = 0,
) -> Int:
    """Module-level helper forwarding to zero-heap-alloc `world.for_each3[C0, C1, C2, body](...)` (#019)."""
    return world.for_each3[C0, C1, C2, body](without_mask, read_only, changed_since)
