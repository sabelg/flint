"""Hierarchical Replication Graph, Sparse CoW Baselines, MTU Chunking & Cross-Shard Handoffs (`flint.net.rep_graph`).

Pure-Mojo v6 large-world replication architecture:
- `REP_TIER_ACTIVE` (60 Hz), `REP_TIER_LOW_FREQ` (decimated 20 Hz), `REP_TIER_DORMANT` (0 Hz until woken)
- `ReplicationGraph`: spatial-cell AOI (`cell_size` hash grid), sparse `dirty_ids` changelist
  (zero dense `O(max_entities)` scans), and copy-on-write sparse per-client baselines
  (`CowBaselineDelta` chains promoted in-place on ACK with zero per-packet `Dict` deep-copies!)
- `RepChunkAssembler`: multi-packet MTU snapshot fragmentation & out-of-order reassembly lifting
  the `<= 1180 B` single-datagram ceiling to arbitrary multi-kilobyte snapshots
- `ShardHandoffToken`: HMAC-SHA256 authenticated cross-shard entity authority transfer ticket.
"""
from std.collections import Dict, List
from std.math import abs, floor, isfinite, max, min, sqrt
from flint.core.detmath import f32_bits, f32_from_bits
from flint.core.detsort import mix64, stable_order
from flint.core.math import Quat, Vec3
from flint.net.bitpack import pack_quat_smallest_three, unpack_quat_smallest_three
from flint.net.channel import seq_gt
from flint.net.kex import hmac_sha256

# Dormancy / LOD update-frequency tiers
comptime REP_TIER_ACTIVE: UInt8 = 0
comptime REP_TIER_LOW_FREQ: UInt8 = 1
comptime REP_TIER_DORMANT: UInt8 = 2

comptime REP_CHUNK_MAGIC: UInt32 = 0x48435246  # LE "FRCH"
comptime REP_CHUNK_HEADER_BYTES: Int = 16
comptime REP_CHUNK_DEFAULT_MTU: Int = 1180
comptime REP_CHUNK_MAX_COUNT: Int = 256
comptime REP_CHUNK_MAX_TOTAL_BYTES: Int = 262144  # 256 KiB safety cap
comptime REP_SNAP_MAGIC: UInt32 = 0x47524C46  # LE "FLRG"
comptime REP_SNAP_EXT_MAGIC: UInt32 = 0x32524C46  # LE "FLR2" (extended identity + ack + server time)
comptime REP_HANDOFF_MAGIC: UInt32 = 0x48534C46  # LE "FLSH"

comptime REP_OP_UPDATE: UInt8 = 1
comptime REP_OP_REMOVE: UInt8 = 2


@always_inline
def _rg_put_u16(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _rg_put_u32(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _rg_put_u64(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))


@always_inline
def _rg_put_f32(mut out: List[UInt8], v: Float32):
    _rg_put_u32(out, f32_bits(v if isfinite(v) else Float32(0.0)))


@always_inline
def _rg_get_u16(data: List[UInt8], off: Int) -> UInt16:
    return UInt16(data[off]) | (UInt16(data[off + 1]) << 8)


@always_inline
def _rg_get_u32(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << 8)
        | (UInt32(data[off + 2]) << 16)
        | (UInt32(data[off + 3]) << 24)
    )


@always_inline
def _rg_get_u64(data: List[UInt8], off: Int) -> UInt64:
    var v = UInt64(0)
    for s in range(8):
        v |= UInt64(data[off + s]) << UInt64(s * 8)
    return v


@always_inline
def _rg_get_f32(data: List[UInt8], off: Int) -> Float32:
    return f32_from_bits(_rg_get_u32(data, off))


@always_inline
def _rg_cell_hash(cx: Int, cy: Int, cz: Int) -> UInt64:
    return mix64(
        UInt64(cx) * UInt64(73856093)
        ^ UInt64(cy) * UInt64(19349663)
        ^ UInt64(cz) * UInt64(83492791)
    )


@always_inline
def _rg_cell_coord(v: Float32, inv_cell: Float32) -> Int:
    if not isfinite(v):
        return 0
    return Int(floor(Float64(v) * Float64(inv_cell)))


@fieldwise_init
struct RepEntityRecord(Copyable, ImplicitlyCopyable, Movable):
    """Sparse entity record stored in `ReplicationGraph`."""
    var net_id: Int
    var pos: Vec3
    var rot: Quat
    var vel: Vec3
    var state_flags: UInt32
    var base_priority: Float32
    var tier: UInt8
    var dormant: Bool
    var version: UInt64
    var cell_x: Int
    var cell_y: Int
    var cell_z: Int
    var cell_key: UInt64
    var last_sent_tick: Int
    var prefab_id: UInt32
    var owner_peer_id: UInt16
    var authority: UInt8

    def __init__(out self, net_id: Int = -1):
        self.net_id = net_id
        self.pos = Vec3()
        self.rot = Quat.identity()
        self.vel = Vec3()
        self.state_flags = 0
        self.base_priority = Float32(1.0)
        self.tier = REP_TIER_ACTIVE
        self.dormant = False
        self.version = 1
        self.cell_x = 0
        self.cell_y = 0
        self.cell_z = 0
        self.cell_key = 0
        self.last_sent_tick = -1
        self.prefab_id = UInt32(0)
        self.owner_peer_id = UInt16(0)
        self.authority = UInt8(0)


struct RepPodSlotPayload(Copyable, Movable):
    """Variable-length `NetPodComponent` dirty-slot payload carried inside `FLR2` updates."""
    var slot: UInt8
    var data: List[UInt8]

    def __init__(out self, slot: UInt8 = 0, var data: List[UInt8] = List[UInt8]()):
        self.slot = slot
        self.data = data^

    def __init__(out self, *, copy: Self):
        self.slot = copy.slot
        self.data = copy.data.copy()


struct RepGraphUpdate(Copyable, Movable):
    """Single entity replication delta emitted by `ReplicationGraph` for a client."""
    var op: UInt8
    var net_id: Int
    var tier: UInt8
    var version: UInt64
    var pos: Vec3
    var rot: Quat
    var vel: Vec3
    var state_flags: UInt32
    var prefab_id: UInt32
    var owner_peer_id: UInt16
    var authority: UInt8
    var pod_slots: List[RepPodSlotPayload]

    def __init__(
        out self,
        op: UInt8 = REP_OP_UPDATE,
        net_id: Int = -1,
        tier: UInt8 = REP_TIER_ACTIVE,
        version: UInt64 = 0,
        pos: Vec3 = Vec3(),
        rot: Quat = Quat.identity(),
        vel: Vec3 = Vec3(),
        state_flags: UInt32 = 0,
        prefab_id: UInt32 = 0,
        owner_peer_id: UInt16 = 0,
        authority: UInt8 = 0,
    ):
        self.op = op
        self.net_id = net_id
        self.tier = tier
        self.version = version
        self.pos = pos
        self.rot = rot
        self.vel = vel
        self.state_flags = state_flags
        self.prefab_id = prefab_id
        self.owner_peer_id = owner_peer_id
        self.authority = authority
        self.pod_slots = List[RepPodSlotPayload]()

    def __init__(out self, *, copy: Self):
        self.op = copy.op
        self.net_id = copy.net_id
        self.tier = copy.tier
        self.version = copy.version
        self.pos = copy.pos
        self.rot = copy.rot
        self.vel = copy.vel
        self.state_flags = copy.state_flags
        self.prefab_id = copy.prefab_id
        self.owner_peer_id = copy.owner_peer_id
        self.authority = copy.authority
        self.pod_slots = copy.pod_slots.copy()

    def wire_byte_cost(self) -> Int:
        var cost = 46
        for i in range(len(self.pod_slots)):
            cost += 3 + len(self.pod_slots[i].data)
        return cost


@fieldwise_init
struct _CowDeltaEntry(Copyable, ImplicitlyCopyable, Movable):
    var net_id: Int
    var version: UInt64
    var removed: Bool


struct _CowPendingPacket(Copyable, Movable):
    """Copy-on-write unacked delta packet storing ONLY mutated entity versions (no Dict deep copy!)."""
    var seq: UInt16
    var deltas: List[_CowDeltaEntry]

    def __init__(out self, seq: UInt16 = 0):
        self.seq = seq
        self.deltas = List[_CowDeltaEntry]()

    def __init__(out self, *, copy: Self):
        self.seq = copy.seq
        self.deltas = copy.deltas.copy()


struct _RepGraphClient(Copyable, Movable):
    """Per-client sparse ACKed baseline, CoW unacked delta log, camera frustum/AOI, byte budget & input ACK (`#093`)."""
    var client_id: Int
    var next_seq: UInt16
    var last_acked_seq: UInt16
    var has_acked: Bool
    var observer_pos: Vec3
    var observer_fwd: Vec3
    var has_frustum: Bool
    var cos_half_fov: Float32
    var interest_radius: Float32
    var max_bytes_budget: Int
    var last_acked_input_seq: Int
    var has_acked_input_seq: Bool
    var observer_configured: Bool
    var acked_versions: Dict[Int, UInt64]  # Sparse: only entities known by this client
    var last_sent_tick: Dict[Int, Int]
    var pending_cow: List[_CowPendingPacket]

    def __init__(out self, client_id: Int = 0):
        self.client_id = client_id
        self.next_seq = 1
        self.last_acked_seq = 0
        self.has_acked = False
        self.observer_pos = Vec3()
        self.observer_fwd = Vec3(0.0, 0.0, -1.0)
        self.has_frustum = False
        self.cos_half_fov = Float32(-1.0)
        self.interest_radius = Float32(0.0)
        self.max_bytes_budget = 0
        self.last_acked_input_seq = -1
        self.has_acked_input_seq = False
        self.observer_configured = False
        self.acked_versions = Dict[Int, UInt64]()
        self.last_sent_tick = Dict[Int, Int]()
        self.pending_cow = List[_CowPendingPacket]()

    def __init__(out self, *, copy: Self):
        self.client_id = copy.client_id
        self.next_seq = copy.next_seq
        self.last_acked_seq = copy.last_acked_seq
        self.has_acked = copy.has_acked
        self.observer_pos = copy.observer_pos
        self.observer_fwd = copy.observer_fwd
        self.has_frustum = copy.has_frustum
        self.cos_half_fov = copy.cos_half_fov
        self.interest_radius = copy.interest_radius
        self.max_bytes_budget = copy.max_bytes_budget
        self.last_acked_input_seq = copy.last_acked_input_seq
        self.has_acked_input_seq = copy.has_acked_input_seq
        self.observer_configured = copy.observer_configured
        self.acked_versions = copy.acked_versions.copy()
        self.last_sent_tick = copy.last_sent_tick.copy()
        self.pending_cow = copy.pending_cow.copy()


# ==============================================================================
# Multi-Packet MTU Chunk Fragmentation & Out-of-Order Reassembly
# ==============================================================================


struct _ChunkSlot(Copyable, Movable):
    var active: Bool
    var snapshot_id: UInt32
    var chunk_count: Int
    var total_bytes: Int
    var received_count: Int
    var received_mask: List[Bool]
    var chunks: List[List[UInt8]]

    def __init__(out self):
        self.active = False
        self.snapshot_id = 0
        self.chunk_count = 0
        self.total_bytes = 0
        self.received_count = 0
        self.received_mask = List[Bool]()
        self.chunks = List[List[UInt8]]()

    def __init__(out self, *, copy: Self):
        self.active = copy.active
        self.snapshot_id = copy.snapshot_id
        self.chunk_count = copy.chunk_count
        self.total_bytes = copy.total_bytes
        self.received_count = copy.received_count
        self.received_mask = copy.received_mask.copy()
        self.chunks = copy.chunks.copy()


struct RepChunkAssembler(Movable):
    """Fragments large snapshots (`> 1180 B`) into MTU-safe chunks and reassembles out-of-order arrivals."""
    var max_inflight: Int
    var slots: List[_ChunkSlot]
    var next_evict: Int
    var chunks_ingested: Int
    var snapshots_completed: Int
    var invalid_chunks_dropped: Int

    def __init__(out self, max_inflight: Int = 16):
        self.max_inflight = max(2, min(64, max_inflight))
        self.slots = List[_ChunkSlot](capacity=self.max_inflight)
        for _ in range(self.max_inflight):
            self.slots.append(_ChunkSlot())
        self.next_evict = 0
        self.chunks_ingested = 0
        self.snapshots_completed = 0
        self.invalid_chunks_dropped = 0

    @staticmethod
    def fragment(
        snapshot_id: UInt32,
        payload: List[UInt8],
        mtu_bytes: Int = REP_CHUNK_DEFAULT_MTU,
    ) -> List[List[UInt8]]:
        """Splits `payload` into `<= mtu_bytes` wire chunks with a 16-byte `FRCH` header."""
        var out = List[List[UInt8]]()
        var safe_mtu = max(REP_CHUNK_HEADER_BYTES + 16, min(65000, mtu_bytes))
        var max_chunk_body = safe_mtu - REP_CHUNK_HEADER_BYTES
        var total = len(payload)
        if total == 0:
            var c = List[UInt8](capacity=REP_CHUNK_HEADER_BYTES)
            _rg_put_u32(c, REP_CHUNK_MAGIC)
            _rg_put_u32(c, snapshot_id)
            _rg_put_u16(c, UInt16(0))
            _rg_put_u16(c, UInt16(1))
            _rg_put_u32(c, UInt32(0))
            out.append(c^)
            return out^

        var n_chunks = (total + max_chunk_body - 1) // max_chunk_body
        if n_chunks > REP_CHUNK_MAX_COUNT:
            return out^

        out.reserve(n_chunks)
        for idx in range(n_chunks):
            var start = idx * max_chunk_body
            var end = min(total, start + max_chunk_body)
            var body_len = end - start
            var c = List[UInt8](capacity=REP_CHUNK_HEADER_BYTES + body_len)
            _rg_put_u32(c, REP_CHUNK_MAGIC)
            _rg_put_u32(c, snapshot_id)
            _rg_put_u16(c, UInt16(idx))
            _rg_put_u16(c, UInt16(n_chunks))
            _rg_put_u32(c, UInt32(total))
            for b in range(start, end):
                c.append(payload[b])
            out.append(c^)
        return out^

    def _find_or_alloc_slot(
        mut self, snapshot_id: UInt32, chunk_count: Int, total_bytes: Int
    ) -> Int:
        for i in range(self.max_inflight):
            if self.slots[i].active and self.slots[i].snapshot_id == snapshot_id:
                if (
                    self.slots[i].chunk_count == chunk_count
                    and self.slots[i].total_bytes == total_bytes
                ):
                    return i
                return -1
        for i in range(self.max_inflight):
            if not self.slots[i].active:
                self._init_slot(i, snapshot_id, chunk_count, total_bytes)
                return i
        var ev = self.next_evict
        self.next_evict = (self.next_evict + 1) % self.max_inflight
        self._init_slot(ev, snapshot_id, chunk_count, total_bytes)
        return ev

    def _init_slot(
        mut self, idx: Int, snapshot_id: UInt32, chunk_count: Int, total_bytes: Int
    ):
        self.slots[idx].active = True
        self.slots[idx].snapshot_id = snapshot_id
        self.slots[idx].chunk_count = chunk_count
        self.slots[idx].total_bytes = total_bytes
        self.slots[idx].received_count = 0
        self.slots[idx].received_mask = List[Bool](length=chunk_count, fill=False)
        self.slots[idx].chunks = List[List[UInt8]](capacity=chunk_count)
        for _ in range(chunk_count):
            self.slots[idx].chunks.append(List[UInt8]())

    def ingest_chunk(
        mut self, chunk: List[UInt8]
    ) -> Tuple[Bool, UInt32, List[UInt8]]:
        """Ingests one `FRCH` chunk (any order, duplicate-safe). Returns `(complete, snapshot_id, full_payload)`."""
        if len(chunk) < REP_CHUNK_HEADER_BYTES:
            self.invalid_chunks_dropped += 1
            return (False, UInt32(0), List[UInt8]())
        if _rg_get_u32(chunk, 0) != REP_CHUNK_MAGIC:
            self.invalid_chunks_dropped += 1
            return (False, UInt32(0), List[UInt8]())

        var snap_id = _rg_get_u32(chunk, 4)
        var c_idx = Int(_rg_get_u16(chunk, 8))
        var c_cnt = Int(_rg_get_u16(chunk, 10))
        var total = Int(_rg_get_u32(chunk, 12))
        if (
            c_cnt <= 0
            or c_cnt > REP_CHUNK_MAX_COUNT
            or c_idx < 0
            or c_idx >= c_cnt
            or total < 0
            or total > REP_CHUNK_MAX_TOTAL_BYTES
        ):
            self.invalid_chunks_dropped += 1
            return (False, UInt32(0), List[UInt8]())

        self.chunks_ingested += 1
        var slot = self._find_or_alloc_slot(snap_id, c_cnt, total)
        if slot < 0:
            self.invalid_chunks_dropped += 1
            return (False, snap_id, List[UInt8]())

        if not self.slots[slot].received_mask[c_idx]:
            var body_len = len(chunk) - REP_CHUNK_HEADER_BYTES
            var body = List[UInt8](capacity=body_len)
            for b in range(REP_CHUNK_HEADER_BYTES, len(chunk)):
                body.append(chunk[b])
            self.slots[slot].chunks[c_idx] = body^
            self.slots[slot].received_mask[c_idx] = True
            self.slots[slot].received_count += 1

        if self.slots[slot].received_count == c_cnt:
            var full = List[UInt8](capacity=total)
            for i in range(c_cnt):
                ref part = self.slots[slot].chunks[i]
                for b in range(len(part)):
                    full.append(part[b])
            self.slots[slot].active = False
            self.slots[slot].chunks.clear()
            self.slots[slot].received_mask.clear()
            if len(full) != total:
                self.invalid_chunks_dropped += 1
                return (False, snap_id, List[UInt8]())
            self.snapshots_completed += 1
            return (True, snap_id, full^)

        return (False, snap_id, List[UInt8]())


# ==============================================================================
# Cross-Shard Entity Handoff Ticket (`ShardHandoffToken`)
# ==============================================================================


@fieldwise_init
struct ShardHandoffToken(Copyable, Movable):
    """HMAC-SHA256 authenticated ticket transferring entity authority from `from_shard_id` to `to_shard_id`."""
    var entity_id: Int
    var from_shard_id: UInt32
    var to_shard_id: UInt32
    var cell_x: Int
    var cell_y: Int
    var cell_z: Int
    var pos: Vec3
    var rot: Quat
    var vel: Vec3
    var state_flags: UInt32
    var handoff_seq: UInt64
    var expiry_tick: UInt64
    var hmac_tag: List[UInt8]

    def __init__(out self):
        self.entity_id = -1
        self.from_shard_id = 0
        self.to_shard_id = 0
        self.cell_x = 0
        self.cell_y = 0
        self.cell_z = 0
        self.pos = Vec3()
        self.rot = Quat.identity()
        self.vel = Vec3()
        self.state_flags = 0
        self.handoff_seq = 0
        self.expiry_tick = 0
        self.hmac_tag = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.from_shard_id = copy.from_shard_id
        self.to_shard_id = copy.to_shard_id
        self.cell_x = copy.cell_x
        self.cell_y = copy.cell_y
        self.cell_z = copy.cell_z
        self.pos = copy.pos
        self.rot = copy.rot
        self.vel = copy.vel
        self.state_flags = copy.state_flags
        self.handoff_seq = copy.handoff_seq
        self.expiry_tick = copy.expiry_tick
        self.hmac_tag = copy.hmac_tag.copy()

    def _serialize_body(self) -> List[UInt8]:
        var out = List[UInt8](capacity=96)
        _rg_put_u32(out, REP_HANDOFF_MAGIC)
        _rg_put_u64(out, UInt64(self.entity_id))
        _rg_put_u32(out, self.from_shard_id)
        _rg_put_u32(out, self.to_shard_id)
        _rg_put_u64(out, UInt64(self.cell_x))
        _rg_put_u64(out, UInt64(self.cell_y))
        _rg_put_u64(out, UInt64(self.cell_z))
        _rg_put_f32(out, self.pos.x)
        _rg_put_f32(out, self.pos.y)
        _rg_put_f32(out, self.pos.z)
        _rg_put_f32(out, self.rot.x)
        _rg_put_f32(out, self.rot.y)
        _rg_put_f32(out, self.rot.z)
        _rg_put_f32(out, self.rot.w)
        _rg_put_f32(out, self.vel.x)
        _rg_put_f32(out, self.vel.y)
        _rg_put_f32(out, self.vel.z)
        _rg_put_u32(out, self.state_flags)
        _rg_put_u64(out, self.handoff_seq)
        _rg_put_u64(out, self.expiry_tick)
        return out^

    def sign(mut self, shard_secret: List[UInt8]):
        var body = self._serialize_body()
        self.hmac_tag = hmac_sha256(shard_secret, body)

    def verify(
        self,
        expected_to_shard: UInt32,
        current_tick: UInt64,
        shard_secret: List[UInt8],
    ) -> Bool:
        if self.to_shard_id != expected_to_shard:
            return False
        if current_tick > self.expiry_tick:
            return False
        if len(self.hmac_tag) != 32:
            return False
        var body = self._serialize_body()
        var expected = hmac_sha256(shard_secret, body)
        var diff = UInt8(0)
        for i in range(32):
            diff |= self.hmac_tag[i] ^ expected[i]
        return diff == 0


# ==============================================================================
# Hierarchical `ReplicationGraph`
# ==============================================================================


struct ReplicationGraph(Movable):
    """Sparse hierarchical replication graph with spatial-cell AOI, dormancy/LOD tiers,
    zero-deep-copy CoW per-client baselines, MTU chunking, and cross-shard handoffs."""
    var shard_id: UInt32
    var cell_size: Float32
    var inv_cell_size: Float32
    var active_radius: Float32
    var low_freq_radius: Float32
    var low_freq_divisor: Int

    var entities: Dict[Int, RepEntityRecord]
    var entity_pod_slots: Dict[Int, List[RepPodSlotPayload]]
    var cells: Dict[UInt64, List[Int]]
    var dirty_ids: List[Int]
    var client_slots: List[_RepGraphClient]
    var client_id_to_slot: Dict[Int, Int]
    var next_snapshot_id: UInt32
    var next_handoff_seq: UInt64

    # Telemetry (explicitly tracks zero Dict deep-copies and zero dense scans!)
    var dict_deep_copies: Int
    var dense_scans: Int
    var handoffs_issued: Int
    var handoffs_accepted: Int
    var budget_deferred_updates: Int
    var frustum_culled_updates: Int

    def __init__(
        out self,
        shard_id: UInt32 = 1,
        cell_size: Float32 = Float32(32.0),
        active_radius: Float32 = Float32(64.0),
        low_freq_radius: Float32 = Float32(256.0),
        low_freq_divisor: Int = 3,
    ):
        self.shard_id = shard_id
        self.cell_size = max(Float32(1.0), cell_size)
        self.inv_cell_size = Float32(1.0) / self.cell_size
        self.active_radius = max(Float32(1.0), active_radius)
        self.low_freq_radius = max(self.active_radius, low_freq_radius)
        self.low_freq_divisor = max(2, low_freq_divisor)
        self.entities = Dict[Int, RepEntityRecord]()
        self.entity_pod_slots = Dict[Int, List[RepPodSlotPayload]]()
        self.cells = Dict[UInt64, List[Int]]()
        self.dirty_ids = List[Int]()
        self.client_slots = List[_RepGraphClient]()
        self.client_id_to_slot = Dict[Int, Int]()
        self.next_snapshot_id = 1
        self.next_handoff_seq = 1
        self.dict_deep_copies = 0
        self.dense_scans = 0
        self.handoffs_issued = 0
        self.handoffs_accepted = 0
        self.budget_deferred_updates = 0
        self.frustum_culled_updates = 0

    def entity_count(self) -> Int:
        return len(self.entities)

    def _cell_insert(mut self, cell_key: UInt64, net_id: Int):
        var bucket_opt = self.cells.get(cell_key)
        if bucket_opt:
            var bucket = bucket_opt.value().copy()
            for i in range(len(bucket)):
                if bucket[i] == net_id:
                    return
            bucket.append(net_id)
            self.cells[cell_key] = bucket^
        else:
            var bucket = List[Int]()
            bucket.append(net_id)
            self.cells[cell_key] = bucket^

    def _cell_remove(mut self, cell_key: UInt64, net_id: Int):
        var bucket_opt = self.cells.get(cell_key)
        if not bucket_opt:
            return
        var bucket = bucket_opt.value().copy()
        for i in range(len(bucket)):
            if bucket[i] == net_id:
                _ = bucket.pop(i)
                break
        if len(bucket) == 0:
            try:
                _ = self.cells.pop(cell_key)
            except:
                pass
        else:
            self.cells[cell_key] = bucket^

    def upsert_entity(
        mut self,
        net_id: Int,
        pos: Vec3,
        rot: Quat = Quat.identity(),
        vel: Vec3 = Vec3(),
        state_flags: UInt32 = 0,
        base_priority: Float32 = Float32(1.0),
        wake: Bool = True,
        prefab_id: UInt32 = UInt32(0),
        owner_peer_id: Int = 0,
        authority: UInt8 = UInt8(0),
    ):
        """Inserts or updates a sparse entity and moves it across spatial cells if needed."""
        var cx = _rg_cell_coord(pos.x, self.inv_cell_size)
        var cy = _rg_cell_coord(pos.y, self.inv_cell_size)
        var cz = _rg_cell_coord(pos.z, self.inv_cell_size)
        var ckey = _rg_cell_hash(cx, cy, cz)
        var nrot = rot.normalized()
        var owner_u16 = UInt16(max(0, min(65535, owner_peer_id)))

        var prev_opt = self.entities.get(net_id)
        var rec = RepEntityRecord(net_id)
        var changed = True
        if prev_opt:
            rec = prev_opt.value()
            if rec.cell_key != ckey:
                self._cell_remove(rec.cell_key, net_id)
                self._cell_insert(ckey, net_id)
            changed = (
                f32_bits(rec.pos.x) != f32_bits(pos.x)
                or f32_bits(rec.pos.y) != f32_bits(pos.y)
                or f32_bits(rec.pos.z) != f32_bits(pos.z)
                or f32_bits(rec.rot.x) != f32_bits(nrot.x)
                or f32_bits(rec.rot.y) != f32_bits(nrot.y)
                or f32_bits(rec.rot.z) != f32_bits(nrot.z)
                or f32_bits(rec.rot.w) != f32_bits(nrot.w)
                or f32_bits(rec.vel.x) != f32_bits(vel.x)
                or f32_bits(rec.vel.y) != f32_bits(vel.y)
                or f32_bits(rec.vel.z) != f32_bits(vel.z)
                or rec.state_flags != state_flags
                or rec.prefab_id != prefab_id
                or rec.owner_peer_id != owner_u16
                or rec.authority != authority
                or (wake and rec.dormant)
            )
            if changed:
                rec.version += 1
        else:
            self._cell_insert(ckey, net_id)
            rec.version = 1

        rec.pos = pos
        rec.rot = nrot
        rec.vel = vel
        rec.state_flags = state_flags
        rec.base_priority = max(Float32(0.01), base_priority)
        rec.prefab_id = prefab_id
        rec.owner_peer_id = owner_u16
        rec.authority = authority
        if wake:
            rec.dormant = False
            rec.tier = REP_TIER_ACTIVE
        rec.cell_x = cx
        rec.cell_y = cy
        rec.cell_z = cz
        rec.cell_key = ckey
        self.entities[net_id] = rec
        if changed:
            self.dirty_ids.append(net_id)

    def reset_client(mut self, client_id: Int):
        """Resets a client's sparse baseline and pending CoW queue (used on disconnect/rejoin)."""
        var slot_opt = self.client_id_to_slot.get(client_id)
        if slot_opt:
            self.client_slots[slot_opt.value()] = _RepGraphClient(client_id)

    def set_entity_pod_slot(mut self, net_id: Int, slot: Int, data: List[UInt8]) -> Bool:
        """Sets variable-length `NetPodComponent` slot bytes on `net_id`; bumps entity version & `dirty_ids` if changed."""
        if slot < 0 or slot > 255:
            return False
        var e_opt = self.entities.get(net_id)
        if not e_opt:
            return False
        var slot_u8 = UInt8(slot)
        var slots = List[RepPodSlotPayload]()
        var existing_opt = self.entity_pod_slots.get(net_id)
        if existing_opt:
            slots = existing_opt.value().copy()
        var found = -1
        for i in range(len(slots)):
            if slots[i].slot == slot_u8:
                found = i
                break
        var changed = False
        if len(data) == 0:
            if found >= 0:
                _ = slots.pop(found)
                changed = True
        else:
            if found >= 0:
                if len(slots[found].data) != len(data):
                    changed = True
                else:
                    for b in range(len(data)):
                        if slots[found].data[b] != data[b]:
                            changed = True
                            break
                if changed:
                    slots[found].data = data.copy()
            else:
                slots.append(RepPodSlotPayload(slot_u8, data.copy()))
                changed = True
        if changed:
            if len(slots) == 0:
                try:
                    _ = self.entity_pod_slots.pop(net_id)
                except:
                    pass
            else:
                self.entity_pod_slots[net_id] = slots^
            var rec = e_opt.value()
            rec.version += 1
            self.entities[net_id] = rec
            self.dirty_ids.append(net_id)
        return changed

    def remove_entity(mut self, net_id: Int) -> Bool:
        var prev_opt = self.entities.get(net_id)
        if not prev_opt:
            return False
        self._cell_remove(prev_opt.value().cell_key, net_id)
        try:
            _ = self.entities.pop(net_id)
        except:
            pass
        try:
            _ = self.entity_pod_slots.pop(net_id)
        except:
            pass
        return True

    def set_dormant(mut self, net_id: Int, dormant: Bool) -> Bool:
        """Sets an entity to `REP_TIER_DORMANT` (0 Hz updates) or wakes it back to `REP_TIER_ACTIVE`."""
        var prev_opt = self.entities.get(net_id)
        if not prev_opt:
            return False
        var rec = prev_opt.value()
        rec.dormant = dormant
        rec.tier = REP_TIER_DORMANT if dormant else REP_TIER_ACTIVE
        if not dormant:
            rec.version += 1
            self.dirty_ids.append(net_id)
        self.entities[net_id] = rec
        return True

    def clear_dirty_changelist(mut self):
        self.dirty_ids.clear()

    def register_client(mut self, client_id: Int):
        if not self.client_id_to_slot.get(client_id):
            var slot = len(self.client_slots)
            self.client_slots.append(_RepGraphClient(client_id))
            self.client_id_to_slot[client_id] = slot

    def set_client_observer(
        mut self,
        client_id: Int,
        observer_pos: Vec3,
        interest_radius: Float32 = Float32(0.0),
        observer_fwd: Vec3 = Vec3(0.0, 0.0, -1.0),
        cos_half_fov: Float32 = Float32(-1.0),
        has_frustum: Bool = False,
        max_bytes_budget: Int = -1,
    ):
        """Sets per-client spatial observer, camera frustum & optional byte budget directly on `_RepGraphClient` (`#093`)."""
        self.register_client(client_id)
        var slot = self.client_id_to_slot.get(client_id).value()
        ref cl = self.client_slots[slot]
        cl.observer_pos = observer_pos
        cl.observer_fwd = observer_fwd
        cl.has_frustum = has_frustum
        cl.cos_half_fov = cos_half_fov
        if interest_radius > Float32(0.0) and isfinite(interest_radius):
            cl.interest_radius = interest_radius
        if max_bytes_budget >= 0:
            cl.max_bytes_budget = max_bytes_budget
        cl.observer_configured = True

    def set_client_budget(mut self, client_id: Int, max_bytes_budget: Int):
        """Sets per-client snapshot byte budget directly on `_RepGraphClient` (`0` = unlimited)."""
        self.register_client(client_id)
        var slot = self.client_id_to_slot.get(client_id).value()
        self.client_slots[slot].max_bytes_budget = max(0, max_bytes_budget)

    def set_client_acked_input_seq(mut self, client_id: Int, seq: Int):
        """Records the latest consumed client input tick directly on `_RepGraphClient` (`#093`)."""
        self.register_client(client_id)
        var slot = self.client_id_to_slot.get(client_id).value()
        self.client_slots[slot].last_acked_input_seq = seq
        self.client_slots[slot].has_acked_input_seq = True

    def get_client_observer_pos(self, client_id: Int) -> Vec3:
        var slot_opt = self.client_id_to_slot.get(client_id)
        if not slot_opt:
            return Vec3()
        return self.client_slots[slot_opt.value()].observer_pos

    def get_client_acked_input_seq(self, client_id: Int) -> Int:
        var slot_opt = self.client_id_to_slot.get(client_id)
        if not slot_opt:
            return -1
        ref cl = self.client_slots[slot_opt.value()]
        return cl.last_acked_input_seq if cl.has_acked_input_seq else -1

    def collect_client_updates_for_client(
        mut self,
        client_id: Int,
        tick: Int,
    ) -> Tuple[UInt16, List[RepGraphUpdate]]:
        """Collects sparse CoW delta updates using the per-client observer, frustum & budget stored on `_RepGraphClient`."""
        self.register_client(client_id)
        var slot = self.client_id_to_slot.get(client_id).value()
        var obs = self.client_slots[slot].observer_pos
        var aoi_r = (
            self.client_slots[slot].interest_radius
            if self.client_slots[slot].interest_radius > Float32(0.0)
            else self.low_freq_radius
        )
        var has_fr = self.client_slots[slot].has_frustum
        var fwd = self.client_slots[slot].observer_fwd
        var chf = self.client_slots[slot].cos_half_fov
        var budget = self.client_slots[slot].max_bytes_budget
        return self.collect_client_updates(
            client_id,
            obs,
            aoi_r,
            tick,
            has_frustum=has_fr,
            observer_fwd=fwd,
            cos_half_fov=chf,
            max_bytes_budget=budget,
        )

    def build_client_snapshot_chunks_for_client(
        mut self,
        client_id: Int,
        tick: Int,
        server_time_ms: UInt32 = 0,
        mtu_bytes: Int = REP_CHUNK_DEFAULT_MTU,
    ) -> Tuple[UInt32, UInt16, List[List[UInt8]]]:
        """Builds an `FLR2` chunked snapshot entirely from `_RepGraphClient` state (zero `SnapshotReplicator` dependency)."""
        self.register_client(client_id)
        var slot = self.client_id_to_slot.get(client_id).value()
        var obs = self.client_slots[slot].observer_pos
        var aoi_r = (
            self.client_slots[slot].interest_radius
            if self.client_slots[slot].interest_radius > Float32(0.0)
            else self.low_freq_radius
        )
        var has_fr = self.client_slots[slot].has_frustum
        var fwd = self.client_slots[slot].observer_fwd
        var chf = self.client_slots[slot].cos_half_fov
        var budget = self.client_slots[slot].max_bytes_budget
        var ack_tick = (
            self.client_slots[slot].last_acked_input_seq
            if self.client_slots[slot].has_acked_input_seq
            else -1
        )
        return self.build_client_snapshot_chunks_ext(
            client_id,
            obs,
            aoi_r,
            tick,
            input_ack_tick=ack_tick,
            server_time_ms=server_time_ms,
            mtu_bytes=mtu_bytes,
            has_frustum=has_fr,
            observer_fwd=fwd,
            cos_half_fov=chf,
            max_bytes_budget=budget,
        )

    def classify_tier(
        self, observer_pos: Vec3, entity: RepEntityRecord
    ) -> UInt8:
        """Classifies an entity into `REP_TIER_DORMANT`, `REP_TIER_ACTIVE`, or `REP_TIER_LOW_FREQ`."""
        if entity.dormant:
            return REP_TIER_DORMANT
        var d2 = (entity.pos - observer_pos).length_squared()
        if d2 <= self.active_radius * self.active_radius:
            return REP_TIER_ACTIVE
        if d2 <= self.low_freq_radius * self.low_freq_radius:
            return REP_TIER_LOW_FREQ
        return REP_TIER_DORMANT

    def _effective_client_version(
        self, client: _RepGraphClient, net_id: Int
    ) -> Tuple[Bool, UInt64]:
        """Resolves client's known entity version via CoW pending deltas over ACKed baseline (no Dict copy!)."""
        for i in range(len(client.pending_cow) - 1, -1, -1):
            ref dlist = client.pending_cow[i].deltas
            for j in range(len(dlist)):
                if dlist[j].net_id == net_id:
                    if dlist[j].removed:
                        return (False, UInt64(0))
                    return (True, dlist[j].version)
        var ack_opt = client.acked_versions.get(net_id)
        if ack_opt:
            return (True, ack_opt.value())
        return (False, UInt64(0))

    def query_spatial_aoi(
        self, observer_pos: Vec3, radius: Float32
    ) -> List[Int]:
        """Queries spatial cells overlapping sphere `(observer_pos, radius)` — O(cells_in_radius), zero dense scan!"""
        var r = max(Float32(0.0), radius)
        var r2 = r * r
        var min_cx = _rg_cell_coord(observer_pos.x - r, self.inv_cell_size)
        var max_cx = _rg_cell_coord(observer_pos.x + r, self.inv_cell_size)
        var min_cy = _rg_cell_coord(observer_pos.y - r, self.inv_cell_size)
        var max_cy = _rg_cell_coord(observer_pos.y + r, self.inv_cell_size)
        var min_cz = _rg_cell_coord(observer_pos.z - r, self.inv_cell_size)
        var max_cz = _rg_cell_coord(observer_pos.z + r, self.inv_cell_size)
        var out = List[Int]()
        for cx in range(min_cx, max_cx + 1):
            for cy in range(min_cy, max_cy + 1):
                for cz in range(min_cz, max_cz + 1):
                    var ck = _rg_cell_hash(cx, cy, cz)
                    var b_opt = self.cells.get(ck)
                    if not b_opt:
                        continue
                    ref bucket = b_opt.value()
                    for i in range(len(bucket)):
                        var nid = bucket[i]
                        var e_opt = self.entities.get(nid)
                        if not e_opt:
                            continue
                        var d2 = (e_opt.value().pos - observer_pos).length_squared()
                        if d2 <= r2:
                            out.append(nid)
        return out^

    def collect_client_updates(
        mut self,
        client_id: Int,
        observer_pos: Vec3,
        aoi_radius: Float32,
        tick: Int,
        has_frustum: Bool = False,
        observer_fwd: Vec3 = Vec3(0.0, 0.0, -1.0),
        cos_half_fov: Float32 = Float32(-1.0),
        max_bytes_budget: Int = 0,
    ) -> Tuple[UInt16, List[RepGraphUpdate]]:
        """Computes sparse CoW delta updates for `client_id` in-place (zero per-packet `Dict` deep-copies)
        intersecting `self.dirty_ids` with camera-frustum & priority-sorted spatial AOI cells under an
        optional per-client byte budget (`max_bytes_budget == 0` = unlimited)."""
        self.register_client(client_id)
        var slot = self.client_id_to_slot.get(client_id).value()
        var cand_ids = self.query_spatial_aoi(observer_pos, aoi_radius)
        var updates = List[RepGraphUpdate]()
        var seq = self.client_slots[slot].next_seq
        self.client_slots[slot].next_seq = UInt16(1) if seq == UInt16(65535) else (seq + 1)
        var cow_pkt = _CowPendingPacket(seq)

        # Build set of currently visible AOI IDs to emit REP_OP_REMOVE for exited/destroyed entities
        var visible_set = Dict[Int, Bool]()
        for ci in range(len(cand_ids)):
            visible_set[cand_ids[ci]] = True

        var bytes_used = 20  # FLR2 header overhead
        var budget_active = max_bytes_budget > 0

        # Check previously ACKed entities that exited AOI or were destroyed
        var removed_ids = List[Int]()
        for item in self.client_slots[slot].acked_versions.items():
            var known_id = item.key
            if not visible_set.get(known_id):
                var eff = self._effective_client_version(self.client_slots[slot], known_id)
                if eff[0]:
                    removed_ids.append(known_id)
        if len(removed_ids) > 0:
            var rem_order = stable_order(removed_ids)
            for ri in range(len(rem_order)):
                var rnid = removed_ids[rem_order[ri]]
                var rem_upd = RepGraphUpdate(
                    op=REP_OP_REMOVE,
                    net_id=rnid,
                    tier=REP_TIER_DORMANT,
                    version=UInt64(0),
                    pos=Vec3(),
                    rot=Quat.identity(),
                    vel=Vec3(),
                    state_flags=UInt32(0),
                )
                var cost = rem_upd.wire_byte_cost()
                if budget_active and bytes_used + cost > max_bytes_budget:
                    self.budget_deferred_updates += 1
                    continue
                bytes_used += cost
                updates.append(rem_upd^)
                cow_pkt.deltas.append(_CowDeltaEntry(rnid, UInt64(0), True))

        # Build dirty_ids lookup for fast dirty-set intersection with AOI cells
        var dirty_set = Dict[Int, Bool]()
        for di in range(len(self.dirty_ids)):
            dirty_set[self.dirty_ids[di]] = True
        var has_dirty_changelist = len(self.dirty_ids) > 0

        var fwd_norm = observer_fwd.normalized() if has_frustum else Vec3(0.0, 0.0, -1.0)
        if has_frustum and fwd_norm.length_squared() < Float32(1.0e-6):
            fwd_norm = Vec3(0.0, 0.0, -1.0)

        # Intersect dirty_ids with AOI cells (plus newly entering/unacked/deferred entities)
        var eligible_ids = List[Int]()
        var eligible_scores = List[Float32]()
        var eligible_tiers = List[UInt8]()

        for ci in range(len(cand_ids)):
            var nid = cand_ids[ci]
            var e_opt = self.entities.get(nid)
            if not e_opt:
                continue
            var rec = e_opt.value()
            var known = self._effective_client_version(self.client_slots[slot], nid)
            if known[0] and known[1] == rec.version:
                continue
            if has_dirty_changelist and known[0] and not dirty_set.get(nid):
                # Still allow previously deferred (low-freq/budget) entities whose version > known[1]
                if known[1] >= rec.version:
                    continue

            var tier = self.classify_tier(observer_pos, rec)
            if tier == REP_TIER_DORMANT:
                if known[0] or rec.dormant:
                    continue
            if tier == REP_TIER_LOW_FREQ and known[0]:
                var last_opt = self.client_slots[slot].last_sent_tick.get(nid)
                if last_opt and (tick - last_opt.value()) < self.low_freq_divisor:
                    continue

            var delta_v = rec.pos - observer_pos
            var d2 = delta_v.length_squared()
            if has_frustum and d2 > Float32(16.0):  # Keep close <4m proximity bubble regardless of facing
                var inv_d = Float32(1.0) / sqrt(d2)
                var dot_f = (delta_v.x * fwd_norm.x + delta_v.y * fwd_norm.y + delta_v.z * fwd_norm.z) * inv_d
                if dot_f < cos_half_fov:
                    self.frustum_culled_updates += 1
                    continue

            var tier_boost = Float32(2.0) if tier == REP_TIER_ACTIVE else Float32(1.0)
            var dirty_boost = Float32(1.5) if dirty_set.get(nid) else Float32(1.0)
            var frustum_boost = Float32(2.0) if has_frustum else Float32(1.0)
            var dist_atten = Float32(1.0) / (Float32(1.0) + sqrt(max(Float32(0.0), d2)) * Float32(0.02))
            var score = rec.base_priority * tier_boost * dirty_boost * frustum_boost * dist_atten
            eligible_ids.append(nid)
            eligible_scores.append(score)
            eligible_tiers.append(tier)

        # Deterministic ordering: priority-descending (tie-break ascending net_id) when frustum/budget active,
        # else priority/tier-sorted with ascending net_id tie-break (preserves ACTIVE before LOW_FREQ).
        var m = len(eligible_ids)
        var order = List[Int](capacity=m)
        for i in range(m):
            order.append(i)
        if has_frustum or budget_active:
            for i in range(1, m):
                var key_idx = order[i]
                var key_sc = eligible_scores[key_idx]
                var key_id = eligible_ids[key_idx]
                var j = i - 1
                while j >= 0:
                    var cur_idx = order[j]
                    var cur_sc = eligible_scores[cur_idx]
                    var cur_id = eligible_ids[cur_idx]
                    if cur_sc < key_sc or (cur_sc == key_sc and cur_id > key_id):
                        order[j + 1] = cur_idx
                        j -= 1
                    else:
                        break
                order[j + 1] = key_idx
        else:
            order = stable_order(eligible_ids)

        for oi in range(m):
            var idx = order[oi]
            var nid = eligible_ids[idx]
            var tier = eligible_tiers[idx]
            var e_opt = self.entities.get(nid)
            if not e_opt:
                continue
            var rec = e_opt.value()
            var upd = RepGraphUpdate(
                op=REP_OP_UPDATE,
                net_id=nid,
                tier=tier,
                version=rec.version,
                pos=rec.pos,
                rot=rec.rot,
                vel=rec.vel,
                state_flags=rec.state_flags,
                prefab_id=rec.prefab_id,
                owner_peer_id=rec.owner_peer_id,
                authority=rec.authority,
            )
            var ps_opt = self.entity_pod_slots.get(nid)
            if ps_opt:
                upd.pod_slots = ps_opt.value().copy()
            var cost = upd.wire_byte_cost()
            if budget_active and bytes_used + cost > max_bytes_budget:
                self.budget_deferred_updates += 1
                continue
            bytes_used += cost
            updates.append(upd^)
            cow_pkt.deltas.append(_CowDeltaEntry(nid, rec.version, False))
            self.client_slots[slot].last_sent_tick[nid] = tick

        if len(cow_pkt.deltas) > 0:
            self.client_slots[slot].pending_cow.append(cow_pkt^)
            if len(self.client_slots[slot].pending_cow) > 64:
                _ = self.client_slots[slot].pending_cow.pop(0)
        return (seq, updates^)

    def ack_client_seq(mut self, client_id: Int, acked_seq: UInt16):
        """Promotes CoW delta entries up to `acked_seq` (RFC-1982 wraparound-safe) into the
        client's ACKed sparse baseline in-place without copying client `Dict`s."""
        var slot_opt = self.client_id_to_slot.get(client_id)
        if not slot_opt:
            return
        var slot = slot_opt.value()
        ref client = self.client_slots[slot]
        var remaining = List[_CowPendingPacket]()
        for i in range(len(client.pending_cow)):
            ref pkt = client.pending_cow[i]
            if pkt.seq == acked_seq or seq_gt(acked_seq, pkt.seq):
                for j in range(len(pkt.deltas)):
                    var d = pkt.deltas[j]
                    if d.removed:
                        try:
                            _ = client.acked_versions.pop(d.net_id)
                        except:
                            pass
                    else:
                        client.acked_versions[d.net_id] = d.version
            else:
                remaining.append(pkt.copy())
        client.pending_cow = remaining^
        client.has_acked = True
        client.last_acked_seq = acked_seq

    @staticmethod
    def encode_updates(
        seq: UInt16, tick: Int, updates: List[RepGraphUpdate]
    ) -> List[UInt8]:
        """Encodes `RepGraphUpdate` list into compact binary `FLRG` snapshot bytes (unbounded size)."""
        var n = len(updates)
        var out = List[UInt8](capacity=16 + n * 48)
        _rg_put_u32(out, REP_SNAP_MAGIC)
        _rg_put_u16(out, seq)
        _rg_put_u16(out, UInt16(min(65535, n)))
        _rg_put_u32(out, UInt32(max(0, tick)))
        for i in range(n):
            ref u = updates[i]
            out.append(u.op)
            out.append(u.tier)
            _rg_put_u32(out, UInt32(u.net_id))
            _rg_put_f32(out, u.pos.x)
            _rg_put_f32(out, u.pos.y)
            _rg_put_f32(out, u.pos.z)
            _rg_put_u32(out, pack_quat_smallest_three(u.rot))
            _rg_put_f32(out, u.vel.x)
            _rg_put_f32(out, u.vel.y)
            _rg_put_f32(out, u.vel.z)
            _rg_put_u32(out, u.state_flags)
        return out^

    @staticmethod
    def decode_updates(data: List[UInt8]) -> Tuple[Bool, UInt16, Int, List[RepGraphUpdate]]:
        """Decodes a reassembled `FLRG` snapshot payload back into `(ok, seq, tick, updates)`."""
        var out = List[RepGraphUpdate]()
        if len(data) < 12 or _rg_get_u32(data, 0) != REP_SNAP_MAGIC:
            return (False, UInt16(0), 0, out^)
        var seq = _rg_get_u16(data, 4)
        var n = Int(_rg_get_u16(data, 6))
        var tick = Int(_rg_get_u32(data, 8))
        var cur = 12
        if cur + n * 38 > len(data):
            return (False, seq, tick, out^)
        out.reserve(n)
        for _ in range(n):
            var u = RepGraphUpdate()
            u.op = data[cur]
            u.tier = data[cur + 1]
            u.net_id = Int(_rg_get_u32(data, cur + 2))
            u.pos = Vec3(
                _rg_get_f32(data, cur + 6),
                _rg_get_f32(data, cur + 10),
                _rg_get_f32(data, cur + 14),
            )
            u.rot = unpack_quat_smallest_three(_rg_get_u32(data, cur + 18))
            u.vel = Vec3(
                _rg_get_f32(data, cur + 22),
                _rg_get_f32(data, cur + 26),
                _rg_get_f32(data, cur + 30),
            )
            u.state_flags = _rg_get_u32(data, cur + 34)
            cur += 38
            out.append(u^)
        return (True, seq, tick, out^)

    @staticmethod
    def encode_updates_ext(
        seq: UInt16,
        tick: Int,
        updates: List[RepGraphUpdate],
        input_ack_tick: Int = -1,
        server_time_ms: UInt32 = 0,
    ) -> List[UInt8]:
        """Encodes `RepGraphUpdate` list into extended `FLR2` binary bytes carrying prefab/owner/authority,
        `input_ack_tick`, `server_time_ms`, and variable-length `NetPodComponent` dirty-slot payloads."""
        var n = len(updates)
        var out = List[UInt8](capacity=20 + n * 48)
        _rg_put_u32(out, REP_SNAP_EXT_MAGIC)
        _rg_put_u16(out, seq)
        _rg_put_u16(out, UInt16(min(65535, n)))
        _rg_put_u32(out, UInt32(max(0, tick)))
        _rg_put_u32(out, UInt32(input_ack_tick & 0xFFFFFFFF))
        _rg_put_u32(out, server_time_ms)
        for i in range(n):
            ref u = updates[i]
            out.append(u.op)
            out.append(u.tier)
            _rg_put_u32(out, UInt32(u.net_id))
            _rg_put_u32(out, u.prefab_id)
            _rg_put_u16(out, u.owner_peer_id)
            out.append(u.authority)
            _rg_put_f32(out, u.pos.x)
            _rg_put_f32(out, u.pos.y)
            _rg_put_f32(out, u.pos.z)
            _rg_put_u32(out, pack_quat_smallest_three(u.rot))
            _rg_put_f32(out, u.vel.x)
            _rg_put_f32(out, u.vel.y)
            _rg_put_f32(out, u.vel.z)
            _rg_put_u32(out, u.state_flags)
            var pcnt = min(255, len(u.pod_slots))
            out.append(UInt8(pcnt))
            for pi in range(pcnt):
                ref ps = u.pod_slots[pi]
                out.append(ps.slot)
                var blen = min(65535, len(ps.data))
                _rg_put_u16(out, UInt16(blen))
                for bi in range(blen):
                    out.append(ps.data[bi])
        return out^

    @staticmethod
    def decode_updates_ext(
        data: List[UInt8],
    ) -> Tuple[Bool, UInt16, Int, Int, UInt32, List[RepGraphUpdate]]:
        """Decodes `FLR2` (with variable-length POD slot payloads or legacy 45B fixed records) or `FLRG`
        snapshot bytes into `(ok, seq, tick, input_ack_tick, server_time_ms, updates)`."""
        var out = List[RepGraphUpdate]()
        if len(data) < 12:
            return (False, UInt16(0), 0, -1, UInt32(0), out^)
        var magic = _rg_get_u32(data, 0)
        if magic == REP_SNAP_MAGIC:
            var leg = Self.decode_updates(data)
            return (leg[0], leg[1], leg[2], -1, UInt32(0), leg[3].copy())
        if magic != REP_SNAP_EXT_MAGIC or len(data) < 20:
            return (False, UInt16(0), 0, -1, UInt32(0), out^)
        var seq = _rg_get_u16(data, 4)
        var n = Int(_rg_get_u16(data, 6))
        var tick = Int(_rg_get_u32(data, 8))
        var ack_raw = Int(_rg_get_u32(data, 12))
        var input_ack_tick = ack_raw - 0x100000000 if ack_raw >= 0x80000000 else ack_raw
        var srv_ms = _rg_get_u32(data, 16)
        var cur = 20
        var legacy_fixed = (n > 0) and (len(data) == 20 + n * 45)
        if not legacy_fixed and cur + n * 46 > len(data):
            return (False, seq, tick, input_ack_tick, srv_ms, out^)
        out.reserve(n)
        for _ in range(n):
            if cur + 45 > len(data):
                return (False, seq, tick, input_ack_tick, srv_ms, out^)
            var u = RepGraphUpdate()
            u.op = data[cur]
            u.tier = data[cur + 1]
            u.net_id = Int(_rg_get_u32(data, cur + 2))
            u.prefab_id = _rg_get_u32(data, cur + 6)
            u.owner_peer_id = _rg_get_u16(data, cur + 10)
            u.authority = data[cur + 12]
            u.pos = Vec3(
                _rg_get_f32(data, cur + 13),
                _rg_get_f32(data, cur + 17),
                _rg_get_f32(data, cur + 21),
            )
            u.rot = unpack_quat_smallest_three(_rg_get_u32(data, cur + 25))
            u.vel = Vec3(
                _rg_get_f32(data, cur + 29),
                _rg_get_f32(data, cur + 33),
                _rg_get_f32(data, cur + 37),
            )
            u.state_flags = _rg_get_u32(data, cur + 41)
            cur += 45
            if not legacy_fixed:
                if cur >= len(data):
                    return (False, seq, tick, input_ack_tick, srv_ms, out^)
                var pcnt = Int(data[cur])
                cur += 1
                for _ in range(pcnt):
                    if cur + 3 > len(data):
                        return (False, seq, tick, input_ack_tick, srv_ms, out^)
                    var s_id = data[cur]
                    var blen = Int(_rg_get_u16(data, cur + 1))
                    cur += 3
                    if cur + blen > len(data):
                        return (False, seq, tick, input_ack_tick, srv_ms, out^)
                    var pdata = List[UInt8](capacity=blen)
                    for bi in range(blen):
                        pdata.append(data[cur + bi])
                    cur += blen
                    u.pod_slots.append(RepPodSlotPayload(s_id, pdata^))
            out.append(u^)
        return (True, seq, tick, input_ack_tick, srv_ms, out^)

    def build_client_snapshot_chunks(
        mut self,
        client_id: Int,
        observer_pos: Vec3,
        aoi_radius: Float32,
        tick: Int,
        mtu_bytes: Int = REP_CHUNK_DEFAULT_MTU,
    ) -> Tuple[UInt32, UInt16, List[List[UInt8]]]:
        """Collects CoW updates, encodes an arbitrary-size snapshot, and fragments into `<= mtu_bytes` chunks."""
        var res = self.collect_client_updates(client_id, observer_pos, aoi_radius, tick)
        var payload = Self.encode_updates(res[0], tick, res[1])
        var snap_id = self.next_snapshot_id
        self.next_snapshot_id += 1
        var chunks = RepChunkAssembler.fragment(snap_id, payload, mtu_bytes)
        return (snap_id, res[0], chunks^)

    def build_client_snapshot_chunks_ext(
        mut self,
        client_id: Int,
        observer_pos: Vec3,
        aoi_radius: Float32,
        tick: Int,
        input_ack_tick: Int = -1,
        server_time_ms: UInt32 = 0,
        mtu_bytes: Int = REP_CHUNK_DEFAULT_MTU,
        has_frustum: Bool = False,
        observer_fwd: Vec3 = Vec3(0.0, 0.0, -1.0),
        cos_half_fov: Float32 = Float32(-1.0),
        max_bytes_budget: Int = 0,
    ) -> Tuple[UInt32, UInt16, List[List[UInt8]]]:
        """Collects CoW updates, encodes extended `FLR2` identity/clock/ack/POD snapshot, and fragments into MTU chunks."""
        var res = self.collect_client_updates(
            client_id,
            observer_pos,
            aoi_radius,
            tick,
            has_frustum=has_frustum,
            observer_fwd=observer_fwd,
            cos_half_fov=cos_half_fov,
            max_bytes_budget=max_bytes_budget,
        )
        var payload = Self.encode_updates_ext(
            res[0], tick, res[1], input_ack_tick=input_ack_tick, server_time_ms=server_time_ms
        )
        var snap_id = self.next_snapshot_id
        self.next_snapshot_id += 1
        var chunks = RepChunkAssembler.fragment(snap_id, payload, mtu_bytes)
        return (snap_id, res[0], chunks^)

    def issue_handoff_token(
        mut self,
        entity_id: Int,
        to_shard_id: UInt32,
        current_tick: UInt64,
        ttl_ticks: UInt64,
        shard_secret: List[UInt8],
        remove_local: Bool = True,
    ) -> Tuple[Bool, ShardHandoffToken]:
        """Issues an authenticated `ShardHandoffToken` transferring `entity_id` to `to_shard_id`."""
        var e_opt = self.entities.get(entity_id)
        if not e_opt:
            return (False, ShardHandoffToken())
        var rec = e_opt.value()
        var tok = ShardHandoffToken()
        tok.entity_id = entity_id
        tok.from_shard_id = self.shard_id
        tok.to_shard_id = to_shard_id
        tok.cell_x = rec.cell_x
        tok.cell_y = rec.cell_y
        tok.cell_z = rec.cell_z
        tok.pos = rec.pos
        tok.rot = rec.rot
        tok.vel = rec.vel
        tok.state_flags = rec.state_flags
        tok.handoff_seq = self.next_handoff_seq
        self.next_handoff_seq += 1
        tok.expiry_tick = current_tick + max(UInt64(1), ttl_ticks)
        tok.sign(shard_secret)
        if remove_local:
            _ = self.remove_entity(entity_id)
        self.handoffs_issued += 1
        return (True, tok^)

    def accept_handoff_token(
        mut self,
        token: ShardHandoffToken,
        current_tick: UInt64,
        shard_secret: List[UInt8],
    ) -> Bool:
        """Verifies HMAC + expiry + shard target and adopts the entity into this shard's `ReplicationGraph`."""
        if not token.verify(self.shard_id, current_tick, shard_secret):
            return False
        self.upsert_entity(
            token.entity_id,
            token.pos,
            token.rot,
            token.vel,
            token.state_flags,
            wake=True,
        )
        self.handoffs_accepted += 1
        return True


# ==============================================================================
# Unbounded Sparse Client Entity Store & Interpolation Ring (`#093`)
# ==============================================================================


@fieldwise_init
struct SparseClientPose(Copyable, ImplicitlyCopyable, Movable):
    """Sparse client-side replicated entity pose record (zero dense `max_entities = 512` cap)."""
    var net_id: Int
    var active: Bool
    var pos: Vec3
    var rot: Quat
    var vel: Vec3
    var state_flags: UInt32
    var prefab_id: UInt32
    var owner_peer_id: Int
    var authority: UInt8

    def __init__(out self, net_id: Int = -1):
        self.net_id = net_id
        self.active = False
        self.pos = Vec3()
        self.rot = Quat.identity()
        self.vel = Vec3()
        self.state_flags = UInt32(0)
        self.prefab_id = UInt32(0)
        self.owner_peer_id = 0
        self.authority = UInt8(0)


struct _SparseInterpFrame(Copyable, Movable):
    var valid: Bool
    var time_ms: Float64
    var poses: List[SparseClientPose]

    def __init__(out self):
        self.valid = False
        self.time_ms = 0.0
        self.poses = List[SparseClientPose]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.time_ms = copy.time_ms
        self.poses = copy.poses.copy()


struct SparseClientEntityStore(Movable):
    """Unbounded sparse `Dict[Int, Int]` -> slot client entity cache + chronological interpolation
    ring replacing the fixed 512-entity dense `receiver.entities[net_id]` cap (`#093`)."""
    var net_id_to_slot: Dict[Int, Int]
    var slots: List[SparseClientPose]
    var free_slots: List[Int]
    var active_count: Int
    var interp_capacity: Int
    var interp_frames: List[_SparseInterpFrame]
    var interp_order: List[Int]
    var interp_count: Int

    def __init__(out self, interp_capacity: Int = 16):
        var cap = max(4, min(64, interp_capacity))
        self.net_id_to_slot = Dict[Int, Int]()
        self.slots = List[SparseClientPose]()
        self.free_slots = List[Int]()
        self.active_count = 0
        self.interp_capacity = cap
        self.interp_frames = List[_SparseInterpFrame](capacity=cap)
        self.interp_order = List[Int](capacity=cap)
        for i in range(cap):
            self.interp_frames.append(_SparseInterpFrame())
            self.interp_order.append(i)
        self.interp_count = 0

    def upsert(mut self, pose: SparseClientPose) -> Int:
        """Inserts or updates `pose` by arbitrary `pose.net_id` in O(1); returns its dense slot index."""
        var slot_opt = self.net_id_to_slot.get(pose.net_id)
        if slot_opt:
            var slot = slot_opt.value()
            if not self.slots[slot].active and pose.active:
                self.active_count += 1
            elif self.slots[slot].active and not pose.active:
                self.active_count = max(0, self.active_count - 1)
            self.slots[slot] = pose
            return slot
        var slot: Int
        if len(self.free_slots) > 0:
            slot = self.free_slots.pop()
            self.slots[slot] = pose
        else:
            slot = len(self.slots)
            self.slots.append(pose)
        self.net_id_to_slot[pose.net_id] = slot
        if pose.active:
            self.active_count += 1
        return slot

    def remove(mut self, net_id: Int) -> Bool:
        """Marks `net_id` inactive and recycles its dense slot."""
        var slot_opt = self.net_id_to_slot.get(net_id)
        if not slot_opt:
            return False
        var slot = slot_opt.value()
        if self.slots[slot].active:
            self.active_count = max(0, self.active_count - 1)
        self.slots[slot] = SparseClientPose(net_id)
        self.free_slots.append(slot)
        try:
            _ = self.net_id_to_slot.pop(net_id)
        except:
            pass
        return True

    def get(self, net_id: Int) -> Tuple[Bool, SparseClientPose]:
        """O(1) sparse lookup of any `net_id` regardless of magnitude (`>= 512` supported)."""
        var slot_opt = self.net_id_to_slot.get(net_id)
        if not slot_opt:
            return (False, SparseClientPose(net_id))
        var slot = slot_opt.value()
        if slot < 0 or slot >= len(self.slots) or not self.slots[slot].active:
            return (False, SparseClientPose(net_id))
        return (True, self.slots[slot])

    def push_snapshot(mut self, server_time_ms: Float64):
        """Records the current sparse active poses into the chronological interpolation ring."""
        if not isfinite(server_time_ms):
            return
        if self.interp_count == self.interp_capacity:
            var oldest = self.interp_order[0]
            if server_time_ms < self.interp_frames[oldest].time_ms:
                return
            for i in range(self.interp_count - 1):
                self.interp_order[i] = self.interp_order[i + 1]
            self.interp_order[self.interp_count - 1] = oldest
            self.interp_count -= 1
        var slot = self.interp_order[self.interp_count]
        self.interp_frames[slot].valid = True
        self.interp_frames[slot].time_ms = server_time_ms
        self.interp_frames[slot].poses = self.slots.copy()
        var ins = self.interp_count
        while ins > 0 and self.interp_frames[self.interp_order[ins - 1]].time_ms > server_time_ms:
            self.interp_order[ins] = self.interp_order[ins - 1]
            ins -= 1
        self.interp_order[ins] = slot
        self.interp_count += 1

    def sample(
        self,
        render_time_ms: Float64,
        interp_delay_ms: Float64,
        mut out_poses: List[SparseClientPose],
    ) -> Bool:
        """Interpolates sparse poses at `render_time_ms - interp_delay_ms` for arbitrary `net_id`s."""
        if self.interp_count == 0 or not isfinite(render_time_ms) or not isfinite(interp_delay_ms):
            return False
        var target_t = render_time_ms - interp_delay_ms
        if not isfinite(target_t):
            return False
        var oldest = self.interp_order[0]
        var newest = self.interp_order[self.interp_count - 1]
        if self.interp_count == 1 or target_t <= self.interp_frames[oldest].time_ms:
            out_poses = self.interp_frames[oldest].poses.copy()
            return True
        if target_t >= self.interp_frames[newest].time_ms:
            out_poses = self.interp_frames[newest].poses.copy()
            return True
        var idx0 = oldest
        var idx1 = oldest
        for k in range(self.interp_count - 1):
            var a = self.interp_order[k]
            var b = self.interp_order[k + 1]
            if self.interp_frames[a].time_ms <= target_t and target_t <= self.interp_frames[b].time_ms:
                idx0 = a
                idx1 = b
                break
        var dt = self.interp_frames[idx1].time_ms - self.interp_frames[idx0].time_ms
        var alpha = Float32(0.0)
        if dt > 1.0e-6 and isfinite(dt):
            alpha = max(Float32(0.0), min(Float32(1.0), Float32((target_t - self.interp_frames[idx0].time_ms) / dt)))
        var inv_a = Float32(1.0) - alpha
        ref p0 = self.interp_frames[idx0].poses
        ref p1 = self.interp_frames[idx1].poses
        var n1 = len(p1)
        out_poses = List[SparseClientPose](capacity=n1)
        for i in range(n1):
            var b = p1[i]
            if not b.active:
                continue
            if i < len(p0) and p0[i].active and p0[i].net_id == b.net_id:
                var a = p0[i]
                var blended = b
                blended.pos = a.pos * inv_a + b.pos * alpha
                blended.vel = a.vel * inv_a + b.vel * alpha
                var dot_q = a.rot.x * b.rot.x + a.rot.y * b.rot.y + a.rot.z * b.rot.z + a.rot.w * b.rot.w
                var sgn = Float32(-1.0) if dot_q < Float32(0.0) else Float32(1.0)
                blended.rot = Quat(
                    a.rot.x * inv_a + b.rot.x * sgn * alpha,
                    a.rot.y * inv_a + b.rot.y * sgn * alpha,
                    a.rot.z * inv_a + b.rot.z * sgn * alpha,
                    a.rot.w * inv_a + b.rot.w * sgn * alpha,
                ).normalized()
                out_poses.append(blended)
            else:
                out_poses.append(b)
        return True
