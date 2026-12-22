"""Compact Causal `EDLT` v2 Op-Log & CRDT/LWW Merge Engine (`flint.net.coop_oplog`).

Enables Figma-like simultaneous Human + AI Agent 3D Studio co-editing without MB-scale
world snapshot blobs:
  - `HybridLogicalClock` (`ms: UInt64`, `ctr: UInt16`, `peer_id: UInt16`) with strict
    total order (`(ms, ctr, peer_id)`).
  - Collision-free 64-bit entity IDs: `(UInt64(peer_id) << 48) | (local_seq & 0xFFFFFFFFFFFF)`.
  - Compact binary `EDLT` v2 ops (~40-250 B per op, well inside the 1180 B IPv6 MTU):
    `EDLT_OP_SPAWN`, `EDLT_OP_DESPAWN`, `EDLT_OP_REPARENT`, `EDLT_OP_PATCH_TRANSFORM`,
    `EDLT_OP_PATCH_MATERIAL`, `EDLT_OP_PATCH_META`, `EDLT_OP_ENV_PATCH`, `EDLT_OP_TWEAK_SET`.
  - `CoopOpLog`: per-field LWW HLC registers (simultaneous Human transform + AI material
    edits on the same entity merge without losing either), OR-Set spawn/despawn tombstones,
    deterministic cycle-rejection for concurrent `REPARENT`, order-independent `state_hash()`,
    late-join `ops_since(hlc)`, MTU-bounded batching (`<= 1180 B`), and 20 Hz `CoopPeerPresence`.
"""
from std.collections import Dict, List
from std.math import isfinite, max
from std.memory import bitcast
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobWriter, fourcc
from flint.net.crypto import constant_time_eq, hmac_sha256

comptime EDLT_V2_FOURCC: UInt32 = fourcc("EDLT")
comptime EDLT_V2_VERSION: UInt8 = 2
comptime EDLT_V2_MTU_BYTES: Int = 1180

# Anti-cheat HLC clock-drift & per-peer capability constants
comptime MAX_HLC_DRIFT_MS: UInt64 = 30000  # Reject remote HLCs > 30 s ahead of local wall clock
comptime _HLC_POISON_SENTINEL_MS: UInt64 = UInt64(0xFFFF000000000000)

comptime OP_CAP_SPAWN: UInt32 = 1 << 0
comptime OP_CAP_DESPAWN: UInt32 = 1 << 1
comptime OP_CAP_TRANSFORM: UInt32 = 1 << 2
comptime OP_CAP_MATERIAL: UInt32 = 1 << 3
comptime OP_CAP_META: UInt32 = 1 << 4
comptime OP_CAP_REPARENT: UInt32 = 1 << 5
comptime OP_CAP_ENV_TWEAK: UInt32 = 1 << 6
comptime OP_CAP_ADMIN_ANY_ENTITY: UInt32 = 1 << 7
comptime OP_CAP_COMPONENT: UInt32 = 1 << 8
comptime OP_CAP_ALL: UInt32 = 0x1FF
comptime OP_CAP_NON_ADMIN: UInt32 = OP_CAP_ALL & ~OP_CAP_ADMIN_ANY_ENTITY

comptime EDLT_OP_SPAWN: UInt8 = 1
comptime EDLT_OP_DESPAWN: UInt8 = 2
comptime EDLT_OP_REPARENT: UInt8 = 3
comptime EDLT_OP_PATCH_TRANSFORM: UInt8 = 4
comptime EDLT_OP_PATCH_MATERIAL: UInt8 = 5
comptime EDLT_OP_PATCH_META: UInt8 = 6
comptime EDLT_OP_ENV_PATCH: UInt8 = 7
comptime EDLT_OP_TWEAK_SET: UInt8 = 8
comptime EDLT_OP_PATCH_COMPONENT: UInt8 = 9

comptime ACTOR_HUMAN: UInt8 = 0
comptime ACTOR_AI_AGENT: UInt8 = 1

comptime FIELD_MASK_POS: UInt32 = 1 << 0
comptime FIELD_MASK_ROT: UInt32 = 1 << 1
comptime FIELD_MASK_SCALE: UInt32 = 1 << 2
comptime FIELD_MASK_TRANSFORM_ALL: UInt32 = FIELD_MASK_POS | FIELD_MASK_ROT | FIELD_MASK_SCALE
comptime FIELD_MASK_MAT_ALL: UInt32 = 1 << 3


@always_inline
def make_coop_editor_id(peer_id: UInt16, local_seq: UInt64) -> UInt64:
    """Allocates a globally collision-free 64-bit `(peer_id_16 << 48) | local_seq_48` ID."""
    return (UInt64(peer_id) << UInt64(48)) | (local_seq & UInt64(0x0000FFFFFFFFFFFF))


@always_inline
def coop_editor_id_peer(editor_id: UInt64) -> UInt16:
    return UInt16((editor_id >> UInt64(48)) & UInt64(0xFFFF))


@always_inline
def coop_editor_id_seq(editor_id: UInt64) -> UInt64:
    return editor_id & UInt64(0x0000FFFFFFFFFFFF)


@always_inline
def _co_put_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _co_put_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _co_put_u64_le(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))


@always_inline
def _co_put_f32_le(mut out: List[UInt8], v: Float32):
    var clean = Float32(0.0) if v == Float32(0.0) else v
    _co_put_u32_le(out, bitcast[DType.uint32](clean))


@always_inline
def _co_get_u16_le(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << 8)


@always_inline
def _co_get_u32_le(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


@always_inline
def _co_get_u64_le(buf: List[UInt8], off: Int) -> UInt64:
    var v = UInt64(0)
    for s in range(8):
        v |= UInt64(buf[off + s]) << UInt64(s * 8)
    return v


@always_inline
def _co_get_f32_le(buf: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_co_get_u32_le(buf, off))


@always_inline
def _fnv64_u64(h: UInt64, v: UInt64) -> UInt64:
    var out = h
    for s in range(8):
        out ^= (v >> UInt64(s * 8)) & UInt64(0xFF)
        out *= UInt64(1099511628211)
    return out


@always_inline
def _fnv64_f32(h: UInt64, v: Float32) -> UInt64:
    var clean = Float32(0.0) if v == Float32(0.0) else v
    return _fnv64_u64(h, UInt64(bitcast[DType.uint32](clean)))


@fieldwise_init
struct HybridLogicalClock(Copyable, ImplicitlyCopyable, Movable, Equatable):
    """Hybrid Logical Clock `(ms, ctr, peer_id)` with strict deterministic total order."""
    var ms: UInt64
    var ctr: UInt16
    var peer_id: UInt16

    def __init__(out self, peer_id: UInt16 = 0):
        self.ms = 0
        self.ctr = 0
        self.peer_id = peer_id

    @always_inline
    def compare(self, other: Self) -> Int:
        if self.ms != other.ms:
            return -1 if self.ms < other.ms else 1
        if self.ctr != other.ctr:
            return -1 if self.ctr < other.ctr else 1
        if self.peer_id != other.peer_id:
            return -1 if self.peer_id < other.peer_id else 1
        return 0

    def __eq__(self, other: Self) -> Bool:
        return self.compare(other) == 0

    def __ne__(self, other: Self) -> Bool:
        return self.compare(other) != 0

    def __lt__(self, other: Self) -> Bool:
        return self.compare(other) < 0

    def __le__(self, other: Self) -> Bool:
        return self.compare(other) <= 0

    def __gt__(self, other: Self) -> Bool:
        return self.compare(other) > 0

    def __ge__(self, other: Self) -> Bool:
        return self.compare(other) >= 0

    def tick_local(mut self, physical_ms: UInt64) -> Self:
        if physical_ms > self.ms:
            self.ms = physical_ms
            self.ctr = 0
        else:
            self.ctr += 1
        return self

    def observe_remote(mut self, remote: Self, physical_ms: UInt64) -> Self:
        var prev_ms = self.ms
        var next_ms = max(prev_ms, max(remote.ms, physical_ms))
        if next_ms == prev_ms and next_ms == remote.ms:
            self.ctr = max(self.ctr, remote.ctr) + 1
        elif next_ms == prev_ms:
            self.ctr += 1
        elif next_ms == remote.ms:
            self.ctr = remote.ctr + 1
        else:
            self.ctr = 0
        self.ms = next_ms
        return self


@fieldwise_init
struct CoopOp(Copyable, Movable):
    """Single compact causal `EDLT` v2 operation (~40-250 B serialized)."""
    var hlc: HybridLogicalClock
    var op_kind: UInt8
    var actor_kind: UInt8
    var entity_id: UInt64
    var parent_id: UInt64
    var field_mask: UInt32
    var payload: List[UInt8]

    def __init__(out self):
        self.hlc = HybridLogicalClock()
        self.op_kind = EDLT_OP_PATCH_TRANSFORM
        self.actor_kind = ACTOR_HUMAN
        self.entity_id = 0
        self.parent_id = 0
        self.field_mask = 0
        self.payload = List[UInt8]()


def encode_transform_payload(pos: Vec3, rot: Quat, scale: Vec3) -> List[UInt8]:
    """Packs TRS (`Vec3` + `Quat` + `Vec3`) into 40 bytes."""
    var out = List[UInt8](capacity=40)
    _co_put_f32_le(out, pos.x); _co_put_f32_le(out, pos.y); _co_put_f32_le(out, pos.z)
    _co_put_f32_le(out, rot.x); _co_put_f32_le(out, rot.y); _co_put_f32_le(out, rot.z); _co_put_f32_le(out, rot.w)
    _co_put_f32_le(out, scale.x); _co_put_f32_le(out, scale.y); _co_put_f32_le(out, scale.z)
    return out^


def decode_transform_payload(payload: List[UInt8]) -> Tuple[Bool, Vec3, Quat, Vec3]:
    if len(payload) < 40:
        return (False, Vec3(), Quat(), Vec3(1.0, 1.0, 1.0))
    var pos = Vec3(_co_get_f32_le(payload, 0), _co_get_f32_le(payload, 4), _co_get_f32_le(payload, 8))
    var rot = Quat(
        _co_get_f32_le(payload, 12),
        _co_get_f32_le(payload, 16),
        _co_get_f32_le(payload, 20),
        _co_get_f32_le(payload, 24),
    )
    var scale = Vec3(_co_get_f32_le(payload, 28), _co_get_f32_le(payload, 32), _co_get_f32_le(payload, 36))
    return (True, pos, rot, scale)


def encode_material_payload(
    base_color: Vec3, roughness: Float32, metallic: Float32, emissive: Vec3, opacity: Float32 = 1.0
) -> List[UInt8]:
    """Packs PBR material override into 36 bytes."""
    var out = List[UInt8](capacity=36)
    _co_put_f32_le(out, base_color.x); _co_put_f32_le(out, base_color.y); _co_put_f32_le(out, base_color.z)
    _co_put_f32_le(out, roughness)
    _co_put_f32_le(out, metallic)
    _co_put_f32_le(out, emissive.x); _co_put_f32_le(out, emissive.y); _co_put_f32_le(out, emissive.z)
    _co_put_f32_le(out, opacity)
    return out^


def decode_material_payload(payload: List[UInt8]) -> Tuple[Bool, Vec3, Float32, Float32, Vec3, Float32]:
    if len(payload) < 36:
        return (False, Vec3(0.8, 0.8, 0.8), 0.5, 0.0, Vec3(), 1.0)
    var col = Vec3(_co_get_f32_le(payload, 0), _co_get_f32_le(payload, 4), _co_get_f32_le(payload, 8))
    var rough = _co_get_f32_le(payload, 12)
    var metal = _co_get_f32_le(payload, 16)
    var emis = Vec3(_co_get_f32_le(payload, 20), _co_get_f32_le(payload, 24), _co_get_f32_le(payload, 28))
    var opac = _co_get_f32_le(payload, 32)
    return (True, col, rough, metal, emis, opac)


def encode_edlt_v2(op: CoopOp) -> List[UInt8]:
    """Encodes a single causal `EDLT` v2 op into 40-byte header + compact payload (~40-250 B)."""
    var plen = len(op.payload)
    var out = List[UInt8](capacity=41 + plen)
    _co_put_u32_le(out, EDLT_V2_FOURCC)
    out.append(EDLT_V2_VERSION)
    out.append(op.op_kind)
    out.append(op.actor_kind)
    _co_put_u16_le(out, UInt16(plen & 0xFFFF))
    _co_put_u64_le(out, op.hlc.ms)
    _co_put_u16_le(out, op.hlc.ctr)
    _co_put_u16_le(out, op.hlc.peer_id)
    _co_put_u64_le(out, op.entity_id)
    _co_put_u64_le(out, op.parent_id)
    _co_put_u32_le(out, op.field_mask)
    for i in range(plen):
        out.append(op.payload[i])
    return out^


def decode_edlt_v2(buf: List[UInt8], offset: Int = 0) -> Tuple[Bool, CoopOp, Int]:
    """Decodes a compact causal `EDLT` v2 op starting at `offset`, returning `(ok, op, consumed)`."""
    if len(buf) - offset < 41:
        return (False, CoopOp(), 0)
    if _co_get_u32_le(buf, offset) != EDLT_V2_FOURCC:
        return (False, CoopOp(), 0)
    if buf[offset + 4] != EDLT_V2_VERSION:
        return (False, CoopOp(), 0)
    var op_kind = buf[offset + 5]
    var actor_kind = buf[offset + 6]
    var plen = Int(_co_get_u16_le(buf, offset + 7))
    if len(buf) - offset < 41 + plen:
        return (False, CoopOp(), 0)
    var hlc = HybridLogicalClock(
        _co_get_u64_le(buf, offset + 9),
        _co_get_u16_le(buf, offset + 17),
        _co_get_u16_le(buf, offset + 19),
    )
    var eid = _co_get_u64_le(buf, offset + 21)
    var pid = _co_get_u64_le(buf, offset + 29)
    var fmask = _co_get_u32_le(buf, offset + 37)
    var payload = List[UInt8](capacity=plen)
    for i in range(plen):
        payload.append(buf[offset + 41 + i])
    return (True, CoopOp(hlc, op_kind, actor_kind, eid, pid, fmask, payload^), 41 + plen)


def encode_edlt_v2_batch(ops: List[CoopOp], max_bytes: Int = EDLT_V2_MTU_BYTES) -> Tuple[List[UInt8], Int]:
    """Packs as many `EDLT` v2 ops as fit within `max_bytes` (default 1180 B IPv6 MTU)."""
    var out = List[UInt8](capacity=min(max_bytes, 1200))
    _co_put_u16_le(out, UInt16(0))  # placeholder count
    var packed = 0
    for i in range(len(ops)):
        var enc = encode_edlt_v2(ops[i])
        if len(out) + len(enc) > max_bytes:
            break
        for k in range(len(enc)):
            out.append(enc[k])
        packed += 1
    out[0] = UInt8(packed & 0xFF)
    out[1] = UInt8((packed >> 8) & 0xFF)
    return (out^, packed)


def decode_edlt_v2_batch(buf: List[UInt8]) -> List[CoopOp]:
    var ops = List[CoopOp]()
    if len(buf) < 2:
        return ops^
    var count = Int(_co_get_u16_le(buf, 0))
    var off = 2
    for _ in range(count):
        var res = decode_edlt_v2(buf, off)
        if not res[0]:
            break
        ops.append(res[1].copy())
        off += res[2]
    return ops^


def encode_component_payload(schema_fourcc: UInt32, blob: List[UInt8]) -> List[UInt8]:
    """Encodes a generic `EDLT_OP_PATCH_COMPONENT` payload (`[u32 SCHEMA_FOURCC | u32 blob_len | blob...]`)."""
    var out = List[UInt8](capacity=8 + len(blob))
    _co_put_u32_le(out, schema_fourcc)
    _co_put_u32_le(out, UInt32(len(blob)))
    for i in range(len(blob)):
        out.append(blob[i])
    return out^


def decode_component_payload(buf: List[UInt8]) -> Tuple[Bool, UInt32, List[UInt8]]:
    """Decodes an `EDLT_OP_PATCH_COMPONENT` payload into `(ok, schema_fourcc, blob)`."""
    if len(buf) < 8:
        return (False, UInt32(0), List[UInt8]())
    var fourcc_val = _co_get_u32_le(buf, 0)
    var blen = Int(_co_get_u32_le(buf, 4))
    if fourcc_val == UInt32(0) or blen < 0 or 8 + blen > len(buf):
        return (False, UInt32(0), List[UInt8]())
    var blob = List[UInt8](capacity=blen)
    for i in range(blen):
        blob.append(buf[8 + i])
    return (True, fourcc_val, blob^)


struct CoopEntityState(Copyable, Movable):
    """Per-entity CRDT/LWW state with independent per-component HLC registers."""
    var entity_id: UInt64
    var alive: Bool
    var spawn_hlc: HybridLogicalClock
    var despawn_hlc: HybridLogicalClock
    var parent_id: UInt64
    var parent_hlc: HybridLogicalClock

    var pos: Vec3
    var rot: Quat
    var scale: Vec3
    var transform_hlc: HybridLogicalClock

    var base_color: Vec3
    var roughness: Float32
    var metallic: Float32
    var emissive: Vec3
    var opacity: Float32
    var material_hlc: HybridLogicalClock

    var meta_name: String
    var meta_hlc: HybridLogicalClock

    # Arbitrary ECS component patches keyed by `SCHEMA_FOURCC` with independent LWW HLCs
    var comp_fourccs: List[UInt32]
    var comp_blobs: List[List[UInt8]]
    var comp_hlcs: List[HybridLogicalClock]

    def __init__(out self, entity_id: UInt64 = 0):
        self.entity_id = entity_id
        self.alive = False
        self.spawn_hlc = HybridLogicalClock()
        self.despawn_hlc = HybridLogicalClock()
        self.parent_id = 0
        self.parent_hlc = HybridLogicalClock()
        self.pos = Vec3()
        self.rot = Quat()
        self.scale = Vec3(1.0, 1.0, 1.0)
        self.transform_hlc = HybridLogicalClock()
        self.base_color = Vec3(0.8, 0.8, 0.8)
        self.roughness = 0.5
        self.metallic = 0.0
        self.emissive = Vec3()
        self.opacity = 1.0
        self.material_hlc = HybridLogicalClock()
        self.meta_name = String()
        self.meta_hlc = HybridLogicalClock()
        self.comp_fourccs = List[UInt32]()
        self.comp_blobs = List[List[UInt8]]()
        self.comp_hlcs = List[HybridLogicalClock]()

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.alive = copy.alive
        self.spawn_hlc = copy.spawn_hlc
        self.despawn_hlc = copy.despawn_hlc
        self.parent_id = copy.parent_id
        self.parent_hlc = copy.parent_hlc
        self.pos = copy.pos
        self.rot = copy.rot
        self.scale = copy.scale
        self.transform_hlc = copy.transform_hlc
        self.base_color = copy.base_color
        self.roughness = copy.roughness
        self.metallic = copy.metallic
        self.emissive = copy.emissive
        self.opacity = copy.opacity
        self.material_hlc = copy.material_hlc
        self.meta_name = copy.meta_name
        self.meta_hlc = copy.meta_hlc
        self.comp_fourccs = copy.comp_fourccs.copy()
        self.comp_blobs = copy.comp_blobs.copy()
        self.comp_hlcs = copy.comp_hlcs.copy()

    def get_component_blob(self, schema_fourcc: UInt32) -> Tuple[Bool, List[UInt8]]:
        for i in range(len(self.comp_fourccs)):
            if self.comp_fourccs[i] == schema_fourcc:
                return (True, self.comp_blobs[i].copy())
        return (False, List[UInt8]())


@fieldwise_init
struct CoopPeerPresence(Copyable, ImplicitlyCopyable, Movable):
    """20 Hz remote Human / AI viewport presence heartbeat (~56 B binary)."""
    var peer_id: UInt16
    var actor_kind: UInt8
    var cam_eye: Vec3
    var cam_target: Vec3
    var fov_y_deg: Float32
    var selected_entity_id: UInt64
    var gizmo_pos: Vec3

    def __init__(out self):
        self.peer_id = 0
        self.actor_kind = ACTOR_HUMAN
        self.cam_eye = Vec3(0.0, 2.0, 5.0)
        self.cam_target = Vec3()
        self.fov_y_deg = 52.0
        self.selected_entity_id = 0
        self.gizmo_pos = Vec3()

    def encode_bytes(self) -> List[UInt8]:
        var out = List[UInt8](capacity=51)
        _co_put_u16_le(out, self.peer_id)
        out.append(self.actor_kind)
        _co_put_f32_le(out, self.cam_eye.x); _co_put_f32_le(out, self.cam_eye.y); _co_put_f32_le(out, self.cam_eye.z)
        _co_put_f32_le(out, self.cam_target.x); _co_put_f32_le(out, self.cam_target.y); _co_put_f32_le(out, self.cam_target.z)
        _co_put_f32_le(out, self.fov_y_deg)
        _co_put_u64_le(out, self.selected_entity_id)
        _co_put_f32_le(out, self.gizmo_pos.x); _co_put_f32_le(out, self.gizmo_pos.y); _co_put_f32_le(out, self.gizmo_pos.z)
        return out^

    @staticmethod
    def decode_bytes(buf: List[UInt8]) -> Tuple[Bool, Self]:
        if len(buf) < 51:
            return (False, Self())
        var p = Self()
        p.peer_id = _co_get_u16_le(buf, 0)
        p.actor_kind = buf[2]
        p.cam_eye = Vec3(_co_get_f32_le(buf, 3), _co_get_f32_le(buf, 7), _co_get_f32_le(buf, 11))
        p.cam_target = Vec3(_co_get_f32_le(buf, 15), _co_get_f32_le(buf, 19), _co_get_f32_le(buf, 23))
        p.fov_y_deg = _co_get_f32_le(buf, 27)
        p.selected_entity_id = _co_get_u64_le(buf, 31)
        p.gizmo_pos = Vec3(_co_get_f32_le(buf, 39), _co_get_f32_le(buf, 43), _co_get_f32_le(buf, 47))
        return (True, p)


struct CoopOpLog(Movable):
    """Causal `EDLT` v2 op-log & deterministic CRDT/LWW state replicator for Human + AI co-editing."""
    var peer_id: UInt16
    var actor_kind: UInt8
    var clock: HybridLogicalClock
    var local_seq: UInt64
    var entities: List[CoopEntityState]
    var entity_index: Dict[UInt64, Int]
    var log: List[CoopOp]
    var seen_ops: Dict[UInt64, Bool]
    var tweaks_keys: List[String]
    var tweaks_vals: List[Float32]
    var tweaks_hlc: List[HybridLogicalClock]
    var env_patch_blob: List[UInt8]
    var env_patch_hlc: HybridLogicalClock
    var applied_count: Int
    var duplicate_count: Int
    var cycles_rejected: Int
    # Anti-cheat validation state
    var max_hlc_drift_ms: UInt64
    var enforce_capabilities: Bool
    var enforce_ownership: Bool
    var peer_capabilities: Dict[Int, UInt32]
    var hlc_drift_rejected: Int
    var invalid_payload_rejected: Int
    var capability_rejected: Int
    var peer_client_bindings: Dict[Int, UInt64]
    var identity_spoof_rejected: Int

    def __init__(
        out self,
        peer_id: UInt16,
        actor_kind: UInt8 = ACTOR_HUMAN,
        max_hlc_drift_ms: UInt64 = MAX_HLC_DRIFT_MS,
        enforce_capabilities: Bool = True,
        enforce_ownership: Bool = True,
    ):
        self.peer_id = peer_id
        self.actor_kind = actor_kind
        self.clock = HybridLogicalClock(peer_id)
        self.local_seq = 0
        self.entities = List[CoopEntityState]()
        self.entity_index = Dict[UInt64, Int]()
        self.log = List[CoopOp]()
        self.seen_ops = Dict[UInt64, Bool]()
        self.tweaks_keys = List[String]()
        self.tweaks_vals = List[Float32]()
        self.tweaks_hlc = List[HybridLogicalClock]()
        self.env_patch_blob = List[UInt8]()
        self.env_patch_hlc = HybridLogicalClock()
        self.applied_count = 0
        self.duplicate_count = 0
        self.cycles_rejected = 0
        self.max_hlc_drift_ms = max_hlc_drift_ms
        self.enforce_capabilities = enforce_capabilities
        self.enforce_ownership = enforce_ownership
        self.peer_capabilities = Dict[Int, UInt32]()
        self.peer_capabilities[Int(peer_id)] = OP_CAP_ALL
        self.hlc_drift_rejected = 0
        self.invalid_payload_rejected = 0
        self.capability_rejected = 0
        self.peer_client_bindings = Dict[Int, UInt64]()
        self.identity_spoof_rejected = 0

    def enable_anti_cheat(
        mut self,
        enforce_capabilities: Bool = True,
        enforce_ownership: Bool = True,
        max_hlc_drift_ms: UInt64 = MAX_HLC_DRIFT_MS,
    ):
        """Enables strict anti-cheat validation: bounded HLC drift, finite float checks,
        and per-peer capability & entity-ownership enforcement."""
        self.enforce_capabilities = enforce_capabilities
        self.enforce_ownership = enforce_ownership
        self.max_hlc_drift_ms = max_hlc_drift_ms

    def grant_peer_caps(mut self, peer_id: UInt16, caps: UInt32):
        self.peer_capabilities[Int(peer_id)] = caps

    def revoke_peer_caps(mut self, peer_id: UInt16):
        self.peer_capabilities[Int(peer_id)] = UInt32(0)

    def bind_peer_client_id(
        mut self, peer_id: UInt16, authenticated_client_id: UInt64, caps: UInt32 = OP_CAP_NON_ADMIN
    ):
        """Binds a CoopOpLog `peer_id` to a `NetHub.peer_client_id(cid)` identity to block spoofing."""
        self.peer_client_bindings[Int(peer_id)] = authenticated_client_id
        self.peer_capabilities[Int(peer_id)] = caps

    def apply_remote_authenticated(
        mut self,
        op: CoopOp,
        authenticated_client_id: UInt64,
        local_wall_ms: UInt64 = 0,
    ) -> Bool:
        """Applies a remote `CoopOp` only if `op.hlc.peer_id` is bound to `authenticated_client_id`."""
        var bound_opt = self.peer_client_bindings.get(Int(op.hlc.peer_id))
        if not bound_opt or bound_opt.value() != authenticated_client_id or authenticated_client_id == UInt64(0):
            self.identity_spoof_rejected += 1
            return False
        return self.apply_op(op, local_wall_ms)

    @staticmethod
    def _required_cap(op_kind: UInt8) -> UInt32:
        if op_kind == EDLT_OP_SPAWN:
            return OP_CAP_SPAWN
        if op_kind == EDLT_OP_DESPAWN:
            return OP_CAP_DESPAWN
        if op_kind == EDLT_OP_REPARENT:
            return OP_CAP_REPARENT
        if op_kind == EDLT_OP_PATCH_TRANSFORM:
            return OP_CAP_TRANSFORM
        if op_kind == EDLT_OP_PATCH_MATERIAL:
            return OP_CAP_MATERIAL
        if op_kind == EDLT_OP_PATCH_META:
            return OP_CAP_META
        if op_kind == EDLT_OP_ENV_PATCH or op_kind == EDLT_OP_TWEAK_SET:
            return OP_CAP_ENV_TWEAK
        if op_kind == EDLT_OP_PATCH_COMPONENT:
            return OP_CAP_COMPONENT
        return UInt32(0xFFFFFFFF)

    @staticmethod
    def _payload_floats_valid(op: CoopOp) -> Bool:
        if op.op_kind == EDLT_OP_SPAWN and len(op.payload) >= 40:
            var tr = decode_transform_payload(op.payload)
            if not tr[0]:
                return False
            var p = tr[1]; var r = tr[2]; var s = tr[3]
            return (
                isfinite(p.x) and isfinite(p.y) and isfinite(p.z)
                and isfinite(r.x) and isfinite(r.y) and isfinite(r.z) and isfinite(r.w)
                and isfinite(s.x) and isfinite(s.y) and isfinite(s.z)
            )
        if op.op_kind == EDLT_OP_PATCH_TRANSFORM:
            var tr = decode_transform_payload(op.payload)
            if not tr[0]:
                return False
            var p = tr[1]; var r = tr[2]; var s = tr[3]
            return (
                isfinite(p.x) and isfinite(p.y) and isfinite(p.z)
                and isfinite(r.x) and isfinite(r.y) and isfinite(r.z) and isfinite(r.w)
                and isfinite(s.x) and isfinite(s.y) and isfinite(s.z)
            )
        if op.op_kind == EDLT_OP_PATCH_MATERIAL:
            var mt = decode_material_payload(op.payload)
            if not mt[0]:
                return False
            var c = mt[1]; var e = mt[4]
            return (
                isfinite(c.x) and isfinite(c.y) and isfinite(c.z)
                and isfinite(mt[2]) and isfinite(mt[3]) and isfinite(mt[5])
                and isfinite(e.x) and isfinite(e.y) and isfinite(e.z)
            )
        if op.op_kind == EDLT_OP_TWEAK_SET:
            if len(op.payload) < 6:
                return False
            var klen = Int(_co_get_u16_le(op.payload, 0))
            if len(op.payload) < 2 + klen + 4:
                return False
            var val = _co_get_f32_le(op.payload, 2 + klen)
            return isfinite(val)
        if op.op_kind == EDLT_OP_PATCH_COMPONENT:
            return decode_component_payload(op.payload)[0]
        return True

    def alloc_entity_id(mut self) -> UInt64:
        self.local_seq += 1
        return make_coop_editor_id(self.peer_id, self.local_seq)

    def _find_entity_idx(self, entity_id: UInt64) -> Int:
        var found = self.entity_index.get(entity_id)
        if found:
            return found.value()
        return -1

    def _ensure_entity_idx(mut self, entity_id: UInt64) -> Int:
        var idx = self._find_entity_idx(entity_id)
        if idx >= 0:
            return idx
        var new_idx = len(self.entities)
        self.entities.append(CoopEntityState(entity_id))
        self.entity_index[entity_id] = new_idx
        return new_idx

    @staticmethod
    def _op_dedup_key(op: CoopOp) -> UInt64:
        var h = UInt64(14695981039346656037)
        h = _fnv64_u64(h, op.hlc.ms)
        h = _fnv64_u64(h, (UInt64(op.hlc.ctr) << 32) | (UInt64(op.hlc.peer_id) << 16) | UInt64(op.op_kind))
        h = _fnv64_u64(h, op.entity_id)
        return h

    def _already_logged(self, op: CoopOp) -> Bool:
        var k = Self._op_dedup_key(op)
        if not self.seen_ops.get(k, False):
            return False
        # Confirm exact match against hash collisions
        for i in range(len(self.log)):
            if self.log[i].hlc == op.hlc and self.log[i].entity_id == op.entity_id and self.log[i].op_kind == op.op_kind:
                return True
        return False

    def _recompute_reparents_acyclic(mut self):
        """Deterministically replays all logged `REPARENT` ops in descending HLC order,
        keeping higher-HLC edges and rejecting cycle-forming lower-HLC edges so every peer
        converges to the exact same acyclic hierarchy regardless of network arrival order."""
        # Reset parents to root before deterministic HLC replay
        for i in range(len(self.entities)):
            self.entities[i].parent_id = 0
            self.entities[i].parent_hlc = HybridLogicalClock()

        # Collect indices of REPARENT ops
        var rep_indices = List[Int]()
        for i in range(len(self.log)):
            if self.log[i].op_kind == EDLT_OP_REPARENT:
                rep_indices.append(i)
        # Insertion sort descending by HLC so highest-HLC reparent wins on concurrent cycle
        for i in range(1, len(rep_indices)):
            var key = rep_indices[i]
            var j = i - 1
            while j >= 0 and self.log[rep_indices[j]].hlc < self.log[key].hlc:
                rep_indices[j + 1] = rep_indices[j]
                j -= 1
            rep_indices[j + 1] = key

        for k in range(len(rep_indices)):
            var op_idx = rep_indices[k]
            var eid = self.log[op_idx].entity_id
            var new_pid = self.log[op_idx].parent_id
            var op_hlc = self.log[op_idx].hlc
            var eidx = self._find_entity_idx(eid)
            if eidx < 0:
                continue
            # Already assigned by an even newer HLC op for this same child?
            if self.entities[eidx].parent_hlc >= op_hlc:
                continue
            # Check if `new_pid` reaches `eid` (would form a cycle!)
            var creates_cycle = (new_pid == eid)
            var cur = new_pid
            var steps = 0
            while not creates_cycle and cur != 0 and steps <= len(self.entities):
                if cur == eid:
                    creates_cycle = True
                    break
                var pidx = self._find_entity_idx(cur)
                if pidx < 0:
                    break
                cur = self.entities[pidx].parent_id
                steps += 1
            if creates_cycle:
                self.cycles_rejected += 1
                continue
            self.entities[eidx].parent_id = new_pid
            self.entities[eidx].parent_hlc = op_hlc

    def apply_op(mut self, op: CoopOp, physical_ms: UInt64 = 0) -> Bool:
        """Applies a local or remote `EDLT` v2 op idempotently & commutatively with anti-cheat validation."""
        # 1. Anti-cheat: reject NaN/Inf float payloads before mutating clock or state
        if not Self._payload_floats_valid(op):
            self.invalid_payload_rejected += 1
            return False

        # 2. Anti-cheat: bounded HLC drift enforcement (rejects UInt64.MAX clock-poisoning DoS!)
        if op.hlc.ms >= _HLC_POISON_SENTINEL_MS:
            self.hlc_drift_rejected += 1
            return False
        if self.max_hlc_drift_ms > 0 and physical_ms > 0:
            if op.hlc.ms > physical_ms and (op.hlc.ms - physical_ms) > self.max_hlc_drift_ms:
                self.hlc_drift_rejected += 1
                return False

        # 3. Anti-cheat: per-peer capability & entity-ownership checks
        if self.enforce_capabilities or self.enforce_ownership:
            var caps = self.peer_capabilities.get(Int(op.hlc.peer_id), UInt32(0))
            if self.enforce_capabilities:
                var req = Self._required_cap(op.op_kind)
                if (caps & req) != req:
                    self.capability_rejected += 1
                    return False
            if self.enforce_ownership and op.op_kind != EDLT_OP_ENV_PATCH and op.op_kind != EDLT_OP_TWEAK_SET:
                var owner = coop_editor_id_peer(op.entity_id)
                if owner != op.hlc.peer_id and (caps & OP_CAP_ADMIN_ANY_ENTITY) == 0:
                    self.capability_rejected += 1
                    return False

        if self._already_logged(op):
            self.duplicate_count += 1
            return False

        if op.hlc.peer_id != self.peer_id:
            _ = self.clock.observe_remote(op.hlc, physical_ms)
        self.seen_ops[Self._op_dedup_key(op)] = True
        self.log.append(op.copy())
        self.applied_count += 1

        if op.op_kind == EDLT_OP_ENV_PATCH:
            if op.hlc > self.env_patch_hlc:
                self.env_patch_blob = op.payload.copy()
                self.env_patch_hlc = op.hlc
            return True

        if op.op_kind == EDLT_OP_TWEAK_SET:
            # Payload: u16 key_len + key_utf8 + f32 val
            if len(op.payload) >= 6:
                var klen = Int(_co_get_u16_le(op.payload, 0))
                if len(op.payload) >= 2 + klen + 4:
                    var kb = List[UInt8](capacity=klen)
                    for i in range(klen):
                        kb.append(op.payload[2 + i])
                    var kstr = String(unsafe_from_utf8=kb)
                    var val = _co_get_f32_le(op.payload, 2 + klen)
                    var found = -1
                    for i in range(len(self.tweaks_keys)):
                        if self.tweaks_keys[i] == kstr:
                            found = i
                            break
                    if found < 0:
                        self.tweaks_keys.append(kstr)
                        self.tweaks_vals.append(val)
                        self.tweaks_hlc.append(op.hlc)
                    elif op.hlc > self.tweaks_hlc[found]:
                        self.tweaks_vals[found] = val
                        self.tweaks_hlc[found] = op.hlc
            return True

        var idx = self._ensure_entity_idx(op.entity_id)
        if op.op_kind == EDLT_OP_SPAWN:
            if op.hlc > self.entities[idx].spawn_hlc:
                self.entities[idx].spawn_hlc = op.hlc
            self.entities[idx].alive = self.entities[idx].spawn_hlc > self.entities[idx].despawn_hlc
            if len(op.payload) >= 40 and op.hlc > self.entities[idx].transform_hlc:
                var tr = decode_transform_payload(op.payload)
                if tr[0]:
                    self.entities[idx].pos = tr[1]
                    self.entities[idx].rot = tr[2]
                    self.entities[idx].scale = tr[3]
                    self.entities[idx].transform_hlc = op.hlc
        elif op.op_kind == EDLT_OP_DESPAWN:
            if op.hlc > self.entities[idx].despawn_hlc:
                self.entities[idx].despawn_hlc = op.hlc
            self.entities[idx].alive = self.entities[idx].spawn_hlc > self.entities[idx].despawn_hlc
        elif op.op_kind == EDLT_OP_REPARENT:
            self._recompute_reparents_acyclic()
        elif op.op_kind == EDLT_OP_PATCH_TRANSFORM:
            if op.hlc > self.entities[idx].transform_hlc:
                var tr = decode_transform_payload(op.payload)
                if tr[0]:
                    self.entities[idx].pos = tr[1]
                    self.entities[idx].rot = tr[2]
                    self.entities[idx].scale = tr[3]
                    self.entities[idx].transform_hlc = op.hlc
        elif op.op_kind == EDLT_OP_PATCH_MATERIAL:
            if op.hlc > self.entities[idx].material_hlc:
                var mt = decode_material_payload(op.payload)
                if mt[0]:
                    self.entities[idx].base_color = mt[1]
                    self.entities[idx].roughness = mt[2]
                    self.entities[idx].metallic = mt[3]
                    self.entities[idx].emissive = mt[4]
                    self.entities[idx].opacity = mt[5]
                    self.entities[idx].material_hlc = op.hlc
        elif op.op_kind == EDLT_OP_PATCH_META:
            if op.hlc > self.entities[idx].meta_hlc:
                var nb = op.payload.copy()
                self.entities[idx].meta_name = String(unsafe_from_utf8=nb)
                self.entities[idx].meta_hlc = op.hlc
        elif op.op_kind == EDLT_OP_PATCH_COMPONENT:
            var dec = decode_component_payload(op.payload)
            if dec[0]:
                var fourcc_val = dec[1]
                var found_c = -1
                for ci in range(len(self.entities[idx].comp_fourccs)):
                    if self.entities[idx].comp_fourccs[ci] == fourcc_val:
                        found_c = ci
                        break
                if found_c < 0:
                    self.entities[idx].comp_fourccs.append(fourcc_val)
                    self.entities[idx].comp_blobs.append(dec[2].copy())
                    self.entities[idx].comp_hlcs.append(op.hlc)
                elif op.hlc > self.entities[idx].comp_hlcs[found_c]:
                    self.entities[idx].comp_blobs[found_c] = dec[2].copy()
                    self.entities[idx].comp_hlcs[found_c] = op.hlc
        return True

    def emit_spawn(
        mut self,
        physical_ms: UInt64,
        pos: Vec3 = Vec3(),
        rot: Quat = Quat(),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    ) -> CoopOp:
        var eid = self.alloc_entity_id()
        var ts = self.clock.tick_local(physical_ms)
        var op = CoopOp(ts, EDLT_OP_SPAWN, self.actor_kind, eid, 0, FIELD_MASK_TRANSFORM_ALL, encode_transform_payload(pos, rot, scale))
        _ = self.apply_op(op, physical_ms)
        return op^

    def emit_despawn(mut self, entity_id: UInt64, physical_ms: UInt64) -> CoopOp:
        var ts = self.clock.tick_local(physical_ms)
        var op = CoopOp(ts, EDLT_OP_DESPAWN, self.actor_kind, entity_id, 0, 0, List[UInt8]())
        _ = self.apply_op(op, physical_ms)
        return op^

    def emit_reparent(mut self, entity_id: UInt64, parent_id: UInt64, physical_ms: UInt64) -> CoopOp:
        var ts = self.clock.tick_local(physical_ms)
        var op = CoopOp(ts, EDLT_OP_REPARENT, self.actor_kind, entity_id, parent_id, 0, List[UInt8]())
        _ = self.apply_op(op, physical_ms)
        return op^

    def emit_patch_transform(
        mut self, entity_id: UInt64, pos: Vec3, rot: Quat, scale: Vec3, physical_ms: UInt64
    ) -> CoopOp:
        var ts = self.clock.tick_local(physical_ms)
        var op = CoopOp(ts, EDLT_OP_PATCH_TRANSFORM, self.actor_kind, entity_id, 0, FIELD_MASK_TRANSFORM_ALL, encode_transform_payload(pos, rot, scale))
        _ = self.apply_op(op, physical_ms)
        return op^

    def emit_patch_material(
        mut self,
        entity_id: UInt64,
        base_color: Vec3,
        roughness: Float32,
        metallic: Float32,
        emissive: Vec3,
        opacity: Float32,
        physical_ms: UInt64,
    ) -> CoopOp:
        var ts = self.clock.tick_local(physical_ms)
        var op = CoopOp(
            ts,
            EDLT_OP_PATCH_MATERIAL,
            self.actor_kind,
            entity_id,
            0,
            FIELD_MASK_MAT_ALL,
            encode_material_payload(base_color, roughness, metallic, emissive, opacity),
        )
        _ = self.apply_op(op, physical_ms)
        return op^

    def emit_patch_component(
        mut self,
        entity_id: UInt64,
        schema_fourcc: UInt32,
        blob: List[UInt8],
        physical_ms: UInt64,
    ) -> CoopOp:
        """Emits a generic `EDLT_OP_PATCH_COMPONENT` op carrying `(entity_id, SCHEMA_FOURCC, BlobWriter payload)`."""
        var ts = self.clock.tick_local(physical_ms)
        var op = CoopOp(
            ts,
            EDLT_OP_PATCH_COMPONENT,
            self.actor_kind,
            entity_id,
            0,
            schema_fourcc,
            encode_component_payload(schema_fourcc, blob),
        )
        _ = self.apply_op(op, physical_ms)
        return op^

    def emit_patch_component_writer(
        mut self,
        entity_id: UInt64,
        schema_fourcc: UInt32,
        writer: BlobWriter,
        physical_ms: UInt64,
    ) -> CoopOp:
        """Convenience overload accepting a `BlobWriter` directly for `EDLT_OP_PATCH_COMPONENT`."""
        return self.emit_patch_component(entity_id, schema_fourcc, writer.data, physical_ms)

    def ops_since(self, since_hlc: HybridLogicalClock) -> List[CoopOp]:
        var out = List[CoopOp]()
        for i in range(len(self.log)):
            if self.log[i].hlc > since_hlc:
                out.append(self.log[i].copy())
        return out^

    def get_entity(self, entity_id: UInt64) -> Tuple[Bool, CoopEntityState]:
        var idx = self._find_entity_idx(entity_id)
        if idx < 0:
            return (False, CoopEntityState())
        return (True, self.entities[idx].copy())

    def state_hash(self) -> UInt64:
        """Order-independent canonical FNV-1a 64-bit hash across all entities sorted by `entity_id`."""
        var order = List[Int](capacity=len(self.entities))
        for i in range(len(self.entities)):
            order.append(i)
        # Insertion sort ascending by entity_id
        for i in range(1, len(order)):
            var key = order[i]
            var j = i - 1
            while j >= 0 and self.entities[order[j]].entity_id > self.entities[key].entity_id:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = key

        var h = UInt64(14695981039346656037)
        for k in range(len(order)):
            ref e = self.entities[order[k]]
            h = _fnv64_u64(h, e.entity_id)
            h = _fnv64_u64(h, UInt64(1) if e.alive else UInt64(0))
            h = _fnv64_u64(h, e.parent_id)
            h = _fnv64_f32(h, e.pos.x); h = _fnv64_f32(h, e.pos.y); h = _fnv64_f32(h, e.pos.z)
            h = _fnv64_f32(h, e.rot.x); h = _fnv64_f32(h, e.rot.y); h = _fnv64_f32(h, e.rot.z); h = _fnv64_f32(h, e.rot.w)
            h = _fnv64_f32(h, e.scale.x); h = _fnv64_f32(h, e.scale.y); h = _fnv64_f32(h, e.scale.z)
            h = _fnv64_f32(h, e.base_color.x); h = _fnv64_f32(h, e.base_color.y); h = _fnv64_f32(h, e.base_color.z)
            h = _fnv64_f32(h, e.roughness); h = _fnv64_f32(h, e.metallic); h = _fnv64_f32(h, e.opacity)
            h = _fnv64_f32(h, e.emissive.x); h = _fnv64_f32(h, e.emissive.y); h = _fnv64_f32(h, e.emissive.z)
            # Include entity metadata name
            h = _fnv64_u64(h, UInt64(e.meta_name.byte_length()))
            for mb in e.meta_name.as_bytes():
                h = (h ^ UInt64(mb)) * UInt64(1099511628211)
            # Include generic component blobs sorted canonically by SCHEMA_FOURCC
            var nc = len(e.comp_fourccs)
            h = _fnv64_u64(h, UInt64(nc))
            if nc > 0:
                var corder = List[Int](capacity=nc)
                for ci in range(nc):
                    corder.append(ci)
                for ci in range(1, nc):
                    var ck = corder[ci]
                    var cj = ci - 1
                    while cj >= 0 and e.comp_fourccs[corder[cj]] > e.comp_fourccs[ck]:
                        corder[cj + 1] = corder[cj]
                        cj -= 1
                    corder[cj + 1] = ck
                for ci in range(nc):
                    var idx_c = corder[ci]
                    h = _fnv64_u64(h, UInt64(e.comp_fourccs[idx_c]))
                    ref cb = e.comp_blobs[idx_c]
                    h = _fnv64_u64(h, UInt64(len(cb)))
                    for bi in range(len(cb)):
                        h = (h ^ UInt64(cb[bi])) * UInt64(1099511628211)
        # Include tweaks sorted canonically by key
        var torder = List[Int](capacity=len(self.tweaks_keys))
        for i in range(len(self.tweaks_keys)):
            torder.append(i)
        for i in range(1, len(torder)):
            var tk = torder[i]
            var tj = i - 1
            while tj >= 0 and self.tweaks_keys[torder[tj]] > self.tweaks_keys[tk]:
                torder[tj + 1] = torder[tj]
                tj -= 1
            torder[tj + 1] = tk
        for k in range(len(torder)):
            var ti = torder[k]
            for kb in self.tweaks_keys[ti].as_bytes():
                h = (h ^ UInt64(kb)) * UInt64(1099511628211)
            h = _fnv64_f32(h, self.tweaks_vals[ti])
        # Include environment patch blob
        h = _fnv64_u64(h, UInt64(len(self.env_patch_blob)))
        for eb in range(len(self.env_patch_blob)):
            h = (h ^ UInt64(self.env_patch_blob[eb])) * UInt64(1099511628211)
        return h

    def state_commitment(self, key: List[UInt8]) -> List[UInt8]:
        """Cryptographic 32-byte HMAC-SHA256 state commitment over canonical `state_hash()`,
        entity count, applied op count, and HLC timestamp to detect tampered co-op state."""
        var sh = self.state_hash()
        var msg = List[UInt8](capacity=32)
        var vals = [
            sh,
            UInt64(len(self.entities)),
            UInt64(self.applied_count),
            self.clock.ms,
        ]
        for vi in range(4):
            var v = vals[vi]
            for s in range(8):
                msg.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))
        return hmac_sha256(key, msg)

    def verify_state_commitment(self, key: List[UInt8], expected_mac: List[UInt8]) -> Bool:
        """Constant-time verification of a peer's HMAC-SHA256 `state_commitment`."""
        var got = self.state_commitment(key)
        return constant_time_eq(got, expected_mac)
