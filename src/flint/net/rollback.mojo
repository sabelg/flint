"""GGPO-Grade Deterministic Rollback Netcode (`flint.net.rollback`).

Implements:
- `trait RollbackInput` & `trait RollbackWorld` + zero-copy `SnapshotReader`
- `SnapshotRingSlot`: O(1) pre-allocated 64-slot (`tick & 63`) ring reusing `BlobWriter` capacity
  (`0` heap allocations after warmup)
- `RollbackSession[InputT]`:
  - Redundant `K = 8` (`[tick - 7 .. tick]`) quantized input history in every UDP datagram
    (survives 7 consecutive dropped packets without losing a single input!)
  - Canonical local input quantization so local and remote peers execute bit-identical inputs
  - Exact misprediction detection, rollback snapshot restore, and fast multi-tick re-simulation
  - Periodic 4-way confirmed-tick `block_hash` (`core/lz4.mojo`) exchange & exact `desync_tick` detector
  - Rift remote tick-advantage estimator (`should_stall_frame()`)
  - Presentation-space exponential `VisualSmoother` (`det_exp`)
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs, max, min, sqrt
from std.time import monotonic
from flint.assets.flrp_ghost import GhostTrack, MAX_GHOST_URL_BYTES
from flint.assets.replay_stream import FlintReplayStream
from flint.core.detmath import (
    det_cos,
    det_exp,
    det_sin,
    f32_bits,
    f32_from_bits,
    hash_canonical_f32,
    normalize_zero_f32,
)
from flint.core.detsort import mix64
from flint.core.lz4 import address_of, hash_list, lz4_pack, lz4_unpack
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.ecs.world import Entity, EntityRecord, RelationEdge, SPARSE_PAGE_BITS, SPARSE_PAGE_MASK, World
from flint.net.bitpack import BitReader, BitWriter
from flint.net.channel import seq_gt
from flint.net.crypto import (
    AEAD_TAG_BYTES,
    AeadKey,
    ReplayWindow64,
    aead_open_raw,
    aead_seal_raw,
)
from flint.net.kex import (
    fill_secure_random,
    hkdf_sha256,
    is_all_zero,
    secure_random_bytes,
)
from flint.net.relay import (
    NAT_DIRECT_IDLE_FALLBACK_MS,
    NAT_PUNCH_DEFAULT_TIMEOUT_MS,
    NAT_PUNCH_MAGIC,
    NATPunchProbe,
    PUNCH_KIND_ACK,
    PUNCH_KIND_PROBE,
    RELAY_ENDPOINT_PAYLOAD_BYTES,
    RELAY_FLAG_COOKIE_CHALLENGE,
    RELAY_FLAG_DATA,
    RELAY_FLAG_PEER_ENDPOINT,
    RELAY_FLAG_REGISTER,
    RELAY_FLAG_REGISTER_ACK,
    RELAY_HEADER_BYTES,
    RELAY_WIRE_MAGIC,
    RelayForwardHeader,
    decode_relay_endpoint_at,
)
from flint.net.socket_udp import DatagramView, NetEndpoint, NetTransport
from flint.physics.events import CachedContact, ContactCache
from flint.physics.world import PhysicsWorld

comptime ROLLBACK_SNAPSHOT_RING: Int = 64
comptime ROLLBACK_SNAPSHOT_MASK: Int = 63
comptime ROLLBACK_INPUT_HISTORY_K: Int = 8
comptime ROLLBACK_MAX_INPUTS_PER_PACKET: Int = 64
comptime ROLLBACK_PACKET_MTU_BYTES: Int = 1160
comptime _INPUT_RING_CAP: Int = 256
comptime _INPUT_RING_MASK: Int = 255
comptime _CHECKSUM_RING_CAP: Int = 256
comptime _CHECKSUM_RING_MASK: Int = 255
comptime _RB_WIRE_MAGIC: UInt32 = 0x50474746  # "FGGP"
comptime _RB_RESYNC_WIRE_MAGIC: UInt32 = 0x52474746  # "FGGR" (single-packet AEAD ResyncSnapshot)
comptime _RB_RESYNC_CHUNK_WIRE_MAGIC: UInt32 = 0x43474746  # "FGGC" (MTU-chunked AEAD ResyncSnapshot)
comptime _RB_RESYNC_CHUNK_HDR_BYTES: Int = 10  # resync_id(2) + chunk_idx(2) + chunk_count(2) + total_len(4)
comptime _PHYS_FLAT_SNAP_MAGIC: UInt32 = 0x544C4650  # "PFLT" (zero-alloc flat physics snapshot)
comptime _RB_AEAD_HEADER_BYTES: Int = 21  # magic(4) + session_token(8) + sender_id(1) + nonce(8)
comptime _RB_AEAD_OVERHEAD_BYTES: Int = _RB_AEAD_HEADER_BYTES + AEAD_TAG_BYTES  # 37 bytes
comptime _RB_MAX_REMOTE_TICK_DRIFT: Int = 256
comptime DEFAULT_ROLLBACK_SESSION_TOKEN: UInt64 = 0x464C4E545F524235  # "FLNT_RB5"


@always_inline
def _rb_append_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _rb_append_u64_le(mut buf: List[UInt8], v: UInt64):
    for i in range(8):
        buf.append(UInt8((v >> UInt64(8 * i)) & 0xFF))


def _rb_derive_token_from_secret(secret: List[UInt8]) -> UInt64:
    var info_s = String("flint.net.v5 rollback token")
    var info = List[UInt8](capacity=info_s.byte_length())
    for i in range(info_s.byte_length()):
        info.append(info_s.as_bytes()[i])
    var okm = hkdf_sha256(List[UInt8](), secret, info, 8)
    var tok = UInt64(0)
    for i in range(8):
        tok |= UInt64(okm[i]) << UInt64(8 * i)
    if tok == UInt64(0):
        tok = UInt64(1)
    return tok


def _rb_derive_pair_key(
    secret: List[UInt8],
    session_token: UInt64,
    num_peers: Int,
    src_peer: Int,
    dst_peer: Int,
) -> AeadKey:
    """Derives a distinct ChaCha20-Poly1305 AEAD key for directed pair `(src_peer -> dst_peer)`."""
    var salt = List[UInt8](capacity=12)
    _rb_append_u64_le(salt, session_token)
    _rb_append_u32_le(salt, UInt32(num_peers))
    var ikm: List[UInt8]
    if len(secret) > 0:
        ikm = secret.copy()
    else:
        ikm = List[UInt8](capacity=16)
        _rb_append_u64_le(ikm, session_token)
        _rb_append_u64_le(ikm, session_token ^ UInt64(0x9E3779B97F4A7C15))
    var info_s = String("flint.net.v5 rollback aead")
    var info = List[UInt8](capacity=info_s.byte_length() + 2)
    for i in range(info_s.byte_length()):
        info.append(info_s.as_bytes()[i])
    info.append(UInt8(src_peer & 0xFF))
    info.append(UInt8(dst_peer & 0xFF))
    return AeadKey.from_bytes(hkdf_sha256(salt, ikm, info, 32))


trait RollbackInput(Deinitable, Copyable, ImplicitlyCopyable, Movable, Defaultable):
    """Quantizable per-tick player input frame for deterministic rollback simulation."""
    def encode_bits(self, mut writer: BitWriter): ...
    def decode_bits(mut self, mut reader: BitReader): ...
    def same_input(self, other: Self) -> Bool: ...


struct SnapshotReader(Copyable, ImplicitlyCopyable, Movable):
    """Zero-allocation binary reader over `(addr, length)` written by `BlobWriter`."""
    var addr: Int
    var length: Int
    var offset: Int
    var failed: Bool

    def __init__(out self, addr: Int, length: Int):
        self.addr = addr
        self.length = max(0, length)
        self.offset = 0
        self.failed = False

    @always_inline
    def remaining(self) -> Int:
        return max(0, self.length - self.offset)

    @always_inline
    def u8(mut self) -> UInt8:
        if self.offset >= self.length:
            self.failed = True
            return 0
        var b = Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=self.addr
        )[unsafe_offset=self.offset]
        self.offset += 1
        return b

    @always_inline
    def boolean(mut self) -> Bool:
        return self.u8() != 0

    @always_inline
    def u32(mut self) -> UInt32:
        if self.offset + 4 > self.length:
            self.failed = True
            self.offset = self.length
            return 0
        var v = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=self.addr + self.offset
        ).unsafe_load[alignment=1]()
        self.offset += 4
        return v

    @always_inline
    def u64(mut self) -> UInt64:
        if self.offset + 8 > self.length:
            self.failed = True
            self.offset = self.length
            return 0
        var v = Pointer[UInt64, ImmutAnyOrigin](
            unsafe_from_address=self.addr + self.offset
        ).unsafe_load[alignment=1]()
        self.offset += 8
        return v

    @always_inline
    def integer(mut self) -> Int:
        return Int(self.u64())

    @always_inline
    def f32(mut self) -> Float32:
        return f32_from_bits(self.u32())

    @always_inline
    def vec3(mut self) -> Vec3:
        var x = self.f32()
        var y = self.f32()
        var z = self.f32()
        return Vec3(x, y, z)

    @always_inline
    def quat(mut self) -> Quat:
        var x = self.f32()
        var y = self.f32()
        var z = self.f32()
        var w = self.f32()
        return Quat(x, y, z, w)


trait RollbackWorld(Movable):
    """Deterministic simulation world supporting O(1) snapshot save/restore and fixed-tick stepping."""
    def save_snapshot(self, mut writer: BlobWriter): ...
    def load_snapshot(mut self, addr: Int, length: Int): ...
    def step_rollback_tick(
        mut self, inputs_addr: Int, peer_count: Int, tick: Int
    ): ...
    def save_flat_snapshot(mut self, tick: Int) -> Tuple[Bool, UInt64]:
        """Optional zero-copy flat POD snapshot hook bypassing `BlobWriter` in `RollbackSession` (`#092`)."""
        return (False, UInt64(0))
    def load_flat_snapshot(mut self, tick: Int) -> Bool:
        """Optional zero-copy flat POD restore hook paired with `save_flat_snapshot` (`#092`)."""
        return False


struct SnapshotRingSlot(Movable):
    """Single slot in the 64-entry snapshot ring reusing `BlobWriter` heap capacity or flat POD ring."""
    var tick: Int
    var state_hash: UInt64
    var is_flat: Bool
    var writer: BlobWriter

    def __init__(out self):
        self.tick = -1
        self.state_hash = 0
        self.is_flat = False
        self.writer = BlobWriter()


@always_inline
def _rb_is_finite32(v: Float32) -> Bool:
    return (v - v) == Float32(0.0)


@always_inline
def _rb_vec3_finite(v: Vec3) -> Bool:
    return (
        _rb_is_finite32(v.x)
        and _rb_is_finite32(v.y)
        and _rb_is_finite32(v.z)
    )


@always_inline
def _rb_quat_finite(q: Quat) -> Bool:
    return (
        _rb_is_finite32(q.x)
        and _rb_is_finite32(q.y)
        and _rb_is_finite32(q.z)
        and _rb_is_finite32(q.w)
    )


struct VisualSmoother(Copyable, ImplicitlyCopyable, Movable):
    """Presentation-space exponential/linear error decay hiding prediction/rollback snap corrections."""
    var pos_offset: Vec3
    var rot_offset: Quat
    var half_life_rate: Float32
    var corrections_recorded: Int

    def __init__(out self, decay_rate: Float32 = 18.0):
        self.pos_offset = Vec3(0.0, 0.0, 0.0)
        self.rot_offset = Quat.identity()
        self.half_life_rate = max(Float32(0.5), decay_rate)
        self.corrections_recorded = 0

    def snap_if_exceeds(mut self, max_dist: Float32) -> Bool:
        """Clears residual visual offset immediately when a correction exceeds `max_dist` (teleport)."""
        var pos_ok = _rb_vec3_finite(self.pos_offset)
        var rot_ok = _rb_quat_finite(self.rot_offset)
        if not pos_ok or not rot_ok:
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
            self.rot_offset = Quat.identity()
            return True
        if not _rb_is_finite32(max_dist) or max_dist < Float32(0.0):
            return False
        var ax = abs(self.pos_offset.x)
        var ay = abs(self.pos_offset.y)
        var az = abs(self.pos_offset.z)
        var m = max(ax, max(ay, az))
        var d = Float32(0.0)
        if m > Float32(0.0):
            var sx = self.pos_offset.x / m
            var sy = self.pos_offset.y / m
            var sz = self.pos_offset.z / m
            d = m * sqrt(sx * sx + sy * sy + sz * sz)
        if not (d <= max_dist):
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
            self.rot_offset = Quat.identity()
            return True
        return False

    def record_correction(
        mut self,
        prev_visual_pos: Vec3,
        new_auth_pos: Vec3,
        prev_visual_rot: Quat = Quat.identity(),
        new_auth_rot: Quat = Quat.identity(),
        snap_threshold: Float32 = Float32(-1.0),
    ):
        if (
            not _rb_vec3_finite(prev_visual_pos)
            or not _rb_vec3_finite(new_auth_pos)
            or not _rb_quat_finite(prev_visual_rot)
            or not _rb_quat_finite(new_auth_rot)
        ):
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
            self.rot_offset = Quat.identity()
            return
        var pos_err = prev_visual_pos - new_auth_pos
        var rot_dot = abs(
            prev_visual_rot.x * new_auth_rot.x
            + prev_visual_rot.y * new_auth_rot.y
            + prev_visual_rot.z * new_auth_rot.z
            + prev_visual_rot.w * new_auth_rot.w
        )
        # Zero-error ACK: do not clobber any in-flight smooth offset or trigger a spurious snap.
        if (
            pos_err.length_squared() <= Float32(1.0e-10)
            and rot_dot >= Float32(0.999999)
        ):
            return
        self.pos_offset = pos_err
        self.rot_offset = (
            prev_visual_rot * new_auth_rot.conjugate()
        ).normalized()
        if not _rb_vec3_finite(self.pos_offset) or not _rb_quat_finite(
            self.rot_offset
        ):
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
            self.rot_offset = Quat.identity()
            return
        self.corrections_recorded += 1
        if snap_threshold >= Float32(0.0):
            _ = self.snap_if_exceeds(snap_threshold)

    def step(mut self, dt: Float32):
        if not (dt > Float32(0.0)) or not _rb_is_finite32(dt):
            return
        if not _rb_vec3_finite(self.pos_offset):
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
        if not _rb_quat_finite(self.rot_offset):
            self.rot_offset = Quat.identity()
        var decay = det_exp(-self.half_life_rate * dt)
        self.pos_offset = self.pos_offset * decay
        self.rot_offset = Quat.identity().slerp(self.rot_offset, decay)

    def step_linear(
        mut self,
        dt: Float32,
        linear_speed: Float32 = Float32(12.0),
        angular_rate: Float32 = Float32(10.0),
    ):
        """Decays residual visual offset at constant linear speed (`linear_speed * dt`)."""
        if not (dt > Float32(0.0)) or not _rb_is_finite32(dt):
            return
        if (
            not _rb_is_finite32(self.pos_offset.x)
            or not _rb_is_finite32(self.pos_offset.y)
            or not _rb_is_finite32(self.pos_offset.z)
        ):
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
        if (
            not _rb_is_finite32(self.rot_offset.x)
            or not _rb_is_finite32(self.rot_offset.y)
            or not _rb_is_finite32(self.rot_offset.z)
            or not _rb_is_finite32(self.rot_offset.w)
        ):
            self.rot_offset = Quat.identity()

        var spd = (
            linear_speed
            if (_rb_is_finite32(linear_speed) and linear_speed > Float32(0.0))
            else Float32(0.0)
        )
        var step_d = spd * dt
        var ax = abs(self.pos_offset.x)
        var ay = abs(self.pos_offset.y)
        var az = abs(self.pos_offset.z)
        var m = max(ax, max(ay, az))
        if m == Float32(0.0):
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
        elif not _rb_is_finite32(step_d):
            self.pos_offset = Vec3(0.0, 0.0, 0.0)
        else:
            var sx = self.pos_offset.x / m
            var sy = self.pos_offset.y / m
            var sz = self.pos_offset.z / m
            var d = m * sqrt(sx * sx + sy * sy + sz * sz)
            if not _rb_is_finite32(d) or d <= step_d:
                self.pos_offset = Vec3(0.0, 0.0, 0.0)
            else:
                self.pos_offset = self.pos_offset * ((d - step_d) / d)

        var ang_r = (
            angular_rate
            if (_rb_is_finite32(angular_rate) and angular_rate > Float32(0.0))
            else Float32(0.0)
        )
        var rot_t = min(Float32(1.0), ang_r * dt)
        if not _rb_is_finite32(rot_t):
            rot_t = Float32(1.0)
        self.rot_offset = self.rot_offset.slerp(Quat.identity(), rot_t)

    @always_inline
    def smooth_pos(self, auth_pos: Vec3) -> Vec3:
        return auth_pos + self.pos_offset

    @always_inline
    def smooth_rot(self, auth_rot: Quat) -> Quat:
        return (self.rot_offset * auth_rot).normalized()


struct RollbackSession[InputT: RollbackInput](Movable):
    """Multi-peer (`2..8` peers) deterministic GGPO rollback session."""
    var local_peer_id: Int
    var num_peers: Int
    var peer_endpoints: List[NetEndpoint]
    var session_token: UInt64

    var input_delay_ticks: Int
    var max_rollback_ticks: Int
    var tick_dt_ms: Float64
    var checksum_interval: Int

    var current_tick: Int
    var confirmed_tick: Int
    var confirmed_hash: UInt64
    var local_scheduled_tick: Int

    # 64-slot O(1) snapshot ring (`tick & 63`) + default zero-alloc flat ECS rollback arena
    var snapshots: List[SnapshotRingSlot]
    var ecs_arena: EcsRollbackArena
    var use_ecs_arena: Bool
    var _arena_entities_scratch: List[EcsRollbackEntitySlot]

    # Per-peer confirmed & predicted input rings (`num_peers * 256`)
    var auth_inputs: List[Self.InputT]
    var auth_input_tick: List[Int]
    var used_inputs: List[Self.InputT]
    var used_input_tick: List[Int]
    var peer_confirmed_tick: List[Int]
    var peer_acked_local_tick: List[Int]
    var step_inputs_scratch: List[Self.InputT]

    # Sequence & RTT / Rift tracking per peer
    var local_pkt_seq: UInt16
    var peer_last_seq: List[UInt16]
    var peer_has_seq: List[Bool]
    var peer_remote_tick: List[Int]
    var peer_sent_seq_time_ms: List[Float64]
    var peer_srtt_ms: List[Float64]
    var rift_advantage_ticks: Float32
    var rift_stall_threshold: Float32
    var enable_rift_pacing: Bool
    var _stall_cooldown: Int
    var clock_pacer: ClockPacer

    # Confirmed-tick checksum ring + full optional history for audit/fuzz verification
    var local_checksum_tick: List[Int]
    var local_checksum_hash: List[UInt64]
    var remote_checksum_tick: List[Int]
    var remote_checksum_hash: List[UInt64]
    var record_full_hash_history: Bool
    var confirmed_hash_history: List[UInt64]

    var desync_detected: Bool
    var desync_tick: Int
    var desync_peer: Int
    var resyncs_applied: Int
    var resync_packets_sent: Int
    var resync_packets_applied: Int
    var resync_chunks_sent: Int
    var resync_chunks_received: Int
    var auto_resync_on_desync: Bool
    var auto_resyncs_triggered: Int
    var _last_auto_resync_tick: Int
    var _next_resync_id: UInt16
    var _resync_rx_id: UInt16
    var _resync_rx_sender: Int
    var _resync_rx_total_chunks: Int
    var _resync_rx_total_len: Int
    var _resync_rx_count: Int
    var _resync_rx_received: List[Bool]
    var _resync_rx_buf: List[UInt8]

    # Reusable zero-alloc scratch buffers
    var tx_bit_writer: BitWriter
    var canon_writer: BitWriter
    var rx_views: List[DatagramView]

    # Per-match ChaCha20-Poly1305 AEAD keys & anti-replay windows
    var session_secret: List[UInt8]
    var has_explicit_secret: Bool
    var require_explicit_secret: Bool
    var _crypto_ready: Bool
    var peer_tx_keys: List[AeadKey]
    var peer_rx_keys: List[AeadKey]
    var peer_tx_nonce: List[UInt64]
    var peer_rx_replay: List[ReplayWindow64]
    var _tx_aead_scratch: List[UInt8]
    var _rx_decrypt_scratch: List[UInt8]
    var crypto_auth_failures: Int
    var crypto_replay_drops: Int

    # Telemetry
    var rollback_count: Int
    var resimulated_ticks: Int
    var max_observed_rollback: Int
    var last_resim_ms: Float64
    var peak_resim_ms: Float64
    var packets_sent: Int
    var packets_received: Int
    var spoofed_packets_dropped: Int
    var stall_frames: Int

    # NAT traversal & relay fallback topology (F9)
    var relay_enabled: Bool
    var relay_endpoint: NetEndpoint
    var relay_attempt_punch: Bool
    var relay_last_register_ms: Float64
    var relay_register_interval_ms: Float64
    var relay_has_cookie: Bool
    var relay_cookie: Array[UInt8, 16]
    var peer_punches: List[NATPunchProbe]
    var peer_using_relay: List[Bool]
    var relay_tx_scratch: List[UInt8]
    var relayed_packets_sent: Int
    var relayed_packets_received: Int
    var direct_packets_sent: Int
    var direct_packets_received: Int
    var punch_upgrades: Int
    var punch_fallbacks: Int

    # Unified `.flrp` V4 replay & ghost recording
    var replay_enabled: Bool
    var replay_keyframe_interval: Int
    var replay_last_recorded_tick: Int
    var replay_stream: FlintReplayStream
    var _replay_input_writer: BitWriter
    var flat_snapshots_saved: Int
    var flat_snapshots_restored: Int

    @staticmethod
    def generate_session_secret() raises -> List[UInt8]:
        """Generates a fresh 32-byte per-match CSPRNG secret (`getrandom(2)`)."""
        return secure_random_bytes(32)

    def __init__(
        out self,
        local_peer_id: Int,
        peer_endpoints: List[NetEndpoint],
        input_delay_ticks: Int = 2,
        max_rollback_ticks: Int = 8,
        tick_hz: Float64 = 60.0,
        checksum_interval: Int = 8,
        record_full_hash_history: Bool = True,
        session_token: UInt64 = DEFAULT_ROLLBACK_SESSION_TOKEN,
        session_secret: List[UInt8] = List[UInt8](),
        require_secret: Bool = False,
    ):
        self.local_peer_id = local_peer_id
        self.num_peers = max(1, len(peer_endpoints))
        self.peer_endpoints = peer_endpoints.copy()
        self.session_secret = List[UInt8]()
        self.has_explicit_secret = False
        self.require_explicit_secret = require_secret
        self._crypto_ready = True
        if len(session_secret) > 0:
            # Explicit per-match secret supplied: enforce >= 16 non-zero bytes (fail closed).
            if len(session_secret) < 16 or is_all_zero(session_secret):
                self.session_token = UInt64(0)
                self._crypto_ready = False
            else:
                self.session_secret = session_secret.copy()
                self.has_explicit_secret = True
                if (
                    session_token == UInt64(0)
                    or session_token == DEFAULT_ROLLBACK_SESSION_TOKEN
                ):
                    self.session_token = _rb_derive_token_from_secret(
                        self.session_secret
                    )
                else:
                    self.session_token = session_token
        elif session_token == UInt64(0):
            # Never fall back to hardcoded cleartext token when session_token == 0: sample CSPRNG secret.
            var rand_secret = List[UInt8]()
            if fill_secure_random(rand_secret, 32):
                self.session_secret = rand_secret^
                self.has_explicit_secret = True
                self.session_token = _rb_derive_token_from_secret(
                    self.session_secret
                )
            else:
                self.session_token = UInt64(0)
                self._crypto_ready = False
        else:
            # Legacy compatibility mode when caller supplies only a token (e.g. local tests).
            # When `require_secret=True`, fail closed until `set_session_secret(...)` is called.
            self.session_token = session_token
            if require_secret:
                self._crypto_ready = False

        self.input_delay_ticks = max(0, min(8, input_delay_ticks))
        self.max_rollback_ticks = max(
            1, min(ROLLBACK_SNAPSHOT_RING - 8, max_rollback_ticks)
        )
        self.tick_dt_ms = 1000.0 / max(1.0, tick_hz)
        self.checksum_interval = max(1, checksum_interval)

        self.current_tick = 0
        self.confirmed_tick = -1
        self.confirmed_hash = 0
        self.local_scheduled_tick = self.input_delay_ticks - 1

        self.snapshots = List[SnapshotRingSlot](
            capacity=ROLLBACK_SNAPSHOT_RING
        )
        for _ in range(ROLLBACK_SNAPSHOT_RING):
            self.snapshots.append(SnapshotRingSlot())
        self.ecs_arena = EcsRollbackArena(ring_capacity=ROLLBACK_SNAPSHOT_RING)
        self.use_ecs_arena = True
        self._arena_entities_scratch = List[EcsRollbackEntitySlot]()

        var total_in_slots = self.num_peers * _INPUT_RING_CAP
        self.auth_inputs = List[Self.InputT](
            length=total_in_slots, fill=Self.InputT()
        )
        self.auth_input_tick = List[Int](length=total_in_slots, fill=-1)
        self.used_inputs = List[Self.InputT](
            length=total_in_slots, fill=Self.InputT()
        )
        self.used_input_tick = List[Int](length=total_in_slots, fill=-1)
        self.peer_confirmed_tick = List[Int](
            length=self.num_peers, fill=self.input_delay_ticks - 1
        )
        self.peer_acked_local_tick = List[Int](
            length=self.num_peers, fill=self.input_delay_ticks - 1
        )
        self.step_inputs_scratch = List[Self.InputT](
            length=self.num_peers, fill=Self.InputT()
        )

        self.local_pkt_seq = 0
        self.peer_last_seq = List[UInt16](length=self.num_peers, fill=0)
        self.peer_has_seq = List[Bool](length=self.num_peers, fill=False)
        self.peer_remote_tick = List[Int](length=self.num_peers, fill=0)
        self.peer_sent_seq_time_ms = List[Float64](length=256, fill=0.0)
        self.peer_srtt_ms = List[Float64](length=self.num_peers, fill=60.0)
        self.rift_advantage_ticks = 0.0
        self.rift_stall_threshold = 2.25
        self.enable_rift_pacing = True
        self._stall_cooldown = 0
        self.clock_pacer = ClockPacer()

        self.local_checksum_tick = List[Int](
            length=_CHECKSUM_RING_CAP, fill=-1
        )
        self.local_checksum_hash = List[UInt64](
            length=_CHECKSUM_RING_CAP, fill=0
        )
        self.remote_checksum_tick = List[Int](
            length=self.num_peers * _CHECKSUM_RING_CAP, fill=-1
        )
        self.remote_checksum_hash = List[UInt64](
            length=self.num_peers * _CHECKSUM_RING_CAP, fill=0
        )
        self.record_full_hash_history = record_full_hash_history
        self.confirmed_hash_history = List[UInt64](capacity=1024)

        self.desync_detected = False
        self.desync_tick = -1
        self.desync_peer = -1
        self.resyncs_applied = 0
        self.resync_packets_sent = 0
        self.resync_packets_applied = 0
        self.resync_chunks_sent = 0
        self.resync_chunks_received = 0
        self.auto_resync_on_desync = True
        self.auto_resyncs_triggered = 0
        self._last_auto_resync_tick = -1
        self._next_resync_id = 1
        self._resync_rx_id = 0
        self._resync_rx_sender = -1
        self._resync_rx_total_chunks = 0
        self._resync_rx_total_len = 0
        self._resync_rx_count = 0
        self._resync_rx_received = List[Bool]()
        self._resync_rx_buf = List[UInt8]()

        self.tx_bit_writer = BitWriter(256)
        self.canon_writer = BitWriter(64)
        self.rx_views = List[DatagramView](capacity=64)

        self.peer_tx_keys = List[AeadKey](length=self.num_peers, fill=AeadKey())
        self.peer_rx_keys = List[AeadKey](length=self.num_peers, fill=AeadKey())
        self.peer_tx_nonce = List[UInt64](length=self.num_peers, fill=UInt64(1))
        self.peer_rx_replay = List[ReplayWindow64](
            length=self.num_peers, fill=ReplayWindow64()
        )
        self._tx_aead_scratch = List[UInt8](capacity=ROLLBACK_PACKET_MTU_BYTES)
        self._rx_decrypt_scratch = List[UInt8](
            capacity=ROLLBACK_PACKET_MTU_BYTES
        )
        self.crypto_auth_failures = 0
        self.crypto_replay_drops = 0

        self.rollback_count = 0
        self.resimulated_ticks = 0
        self.max_observed_rollback = 0
        self.last_resim_ms = 0.0
        self.peak_resim_ms = 0.0
        self.packets_sent = 0
        self.packets_received = 0
        self.spoofed_packets_dropped = 0
        self.stall_frames = 0

        self.relay_enabled = False
        self.relay_endpoint = NetEndpoint()
        self.relay_attempt_punch = True
        self.relay_last_register_ms = -1.0e9
        self.relay_register_interval_ms = 1000.0
        self.relay_has_cookie = False
        self.relay_cookie = Array[UInt8, 16](fill=UInt8(0))
        self.peer_punches = List[NATPunchProbe]()
        self.peer_using_relay = List[Bool](length=self.num_peers, fill=False)
        self.relay_tx_scratch = List[UInt8](capacity=256)
        self.relayed_packets_sent = 0
        self.relayed_packets_received = 0
        self.direct_packets_sent = 0
        self.direct_packets_received = 0
        self.punch_upgrades = 0
        self.punch_fallbacks = 0

        self.replay_enabled = False
        self.replay_keyframe_interval = 60
        self.replay_last_recorded_tick = -1
        self.replay_stream = FlintReplayStream()
        self._replay_input_writer = BitWriter(64)
        self.flat_snapshots_saved = 0
        self.flat_snapshots_restored = 0

        # Pre-seed deterministic neutral inputs for initial delay ticks `[0 .. input_delay_ticks - 1]`
        var neutral_canon = self._canonicalize_input(Self.InputT())
        for p in range(self.num_peers):
            for t in range(self.input_delay_ticks):
                self._store_auth_input(p, t, neutral_canon)
        if self._crypto_ready:
            self._derive_all_peer_keys()

    def _derive_all_peer_keys(mut self):
        for p in range(self.num_peers):
            self.peer_tx_keys[p] = _rb_derive_pair_key(
                self.session_secret,
                self.session_token,
                self.num_peers,
                self.local_peer_id,
                p,
            )
            self.peer_rx_keys[p] = _rb_derive_pair_key(
                self.session_secret,
                self.session_token,
                self.num_peers,
                p,
                self.local_peer_id,
            )
            self.peer_tx_nonce[p] = UInt64(1)
            self.peer_rx_replay[p].reset()

    def set_require_secret(mut self, require: Bool = True):
        """Enforces fail-closed AEAD: refuses TX/RX until a valid `>= 16`-byte per-match
        secret has been configured via `__init__(..., session_secret=...)` or `set_session_secret`."""
        self.require_explicit_secret = require
        if require and not self.has_explicit_secret:
            self._crypto_ready = False

    def is_crypto_authenticated(self) -> Bool:
        """Returns `True` iff AEAD keys are backed by an explicit or CSPRNG per-match secret
        (rather than the legacy cleartext-token fallback)."""
        return self._crypto_ready and self.has_explicit_secret

    def set_session_secret(mut self, secret: List[UInt8]) -> Bool:
        """Configures a per-match secret (>= 16 non-zero bytes) and re-derives per-direction AEAD keys."""
        if len(secret) < 16 or is_all_zero(secret):
            return False
        self.session_secret = secret.copy()
        self.has_explicit_secret = True
        if (
            self.session_token == UInt64(0)
            or self.session_token == DEFAULT_ROLLBACK_SESSION_TOKEN
        ):
            self.session_token = _rb_derive_token_from_secret(self.session_secret)
        self._crypto_ready = True
        self._derive_all_peer_keys()
        return True

    def enable_relay(
        mut self,
        relay_endpoint: NetEndpoint,
        attempt_nat_punch: Bool = True,
        probe_timeout_ms: Float64 = NAT_PUNCH_DEFAULT_TIMEOUT_MS,
        direct_idle_fallback_ms: Float64 = NAT_DIRECT_IDLE_FALLBACK_MS,
    ):
        """Enables NAT relay fallback and parallel UDP hole-punch probing for this session."""
        self.relay_enabled = relay_endpoint.port != 0
        self.relay_endpoint = relay_endpoint
        self.relay_attempt_punch = attempt_nat_punch
        self.relay_last_register_ms = -1.0e9
        self.relay_has_cookie = False
        self.relay_cookie = Array[UInt8, 16](fill=UInt8(0))
        self.peer_punches.clear()
        for p in range(self.num_peers):
            self.peer_punches.append(
                NATPunchProbe(
                    local_peer=self.local_peer_id,
                    relay_endpoint=relay_endpoint,
                    target_peer=p,
                    target_endpoint=self.peer_endpoints[p],
                    session_token=self.session_token,
                    probe_timeout_ms=probe_timeout_ms,
                    direct_idle_fallback_ms=direct_idle_fallback_ms,
                )
            )
            self.peer_using_relay[p] = (
                self.relay_enabled and p != self.local_peer_id
            )

    def disable_relay(mut self):
        self.relay_enabled = False
        self.relay_endpoint = NetEndpoint()
        self.relay_has_cookie = False
        self.relay_cookie = Array[UInt8, 16](fill=UInt8(0))
        self.peer_punches.clear()
        for p in range(self.num_peers):
            self.peer_using_relay[p] = False

    def _send_relay_register[TransT: NetTransport](
        mut self, mut transport: TransT, now_ms: Float64, pkt_seq: UInt16
    ):
        if not self.relay_enabled or self.relay_endpoint.port == 0:
            return
        var reg_hdr = RelayForwardHeader(
            session_token=self.session_token,
            src_peer=self.local_peer_id,
            dst_peer=self.local_peer_id,
            flags=RELAY_FLAG_REGISTER,
            seq=pkt_seq,
            hop_ttl=0,
        )
        var total_len = RELAY_HEADER_BYTES + (
            16 if self.relay_has_cookie else 0
        )
        if len(self.relay_tx_scratch) < total_len:
            self.relay_tx_scratch.resize(unsafe_uninit_length=total_len)
        reg_hdr.write_into(self.relay_tx_scratch)
        if self.relay_has_cookie:
            for b in range(16):
                self.relay_tx_scratch[RELAY_HEADER_BYTES + b] = (
                    self.relay_cookie[b]
                )
        _ = transport.queue_send_raw(
            self.relay_endpoint,
            Int(self.relay_tx_scratch.unsafe_ptr()),
            total_len,
        )
        self.relay_last_register_ms = now_ms

    @always_inline
    def is_peer_relayed(self, peer_id: Int) -> Bool:
        if peer_id < 0 or peer_id >= self.num_peers:
            return False
        return self.relay_enabled and self.peer_using_relay[peer_id]

    @always_inline
    def is_peer_direct(self, peer_id: Int) -> Bool:
        if peer_id < 0 or peer_id >= self.num_peers or peer_id == self.local_peer_id:
            return False
        return not self.is_peer_relayed(peer_id)

    def _canonicalize_input(mut self, raw_in: Self.InputT) -> Self.InputT:
        """Round-trips `raw_in` through bit quantization so local and remote peers step bit-exact values."""
        self.canon_writer.clear()
        raw_in.encode_bits(self.canon_writer)
        self.canon_writer.flush_align()
        var reader = BitReader.from_raw_ptr(
            Int(self.canon_writer.data.unsafe_ptr()),
            len(self.canon_writer.data),
        )
        var out = Self.InputT()
        out.decode_bits(reader)
        return out

    @always_inline
    def _in_idx(self, peer: Int, tick: Int) -> Int:
        return peer * _INPUT_RING_CAP + (tick & _INPUT_RING_MASK)

    @always_inline
    def _store_auth_input(mut self, peer: Int, tick: Int, val: Self.InputT):
        var idx = self._in_idx(peer, tick)
        self.auth_inputs[idx] = val
        self.auth_input_tick[idx] = tick

    @always_inline
    def _has_auth_input(self, peer: Int, tick: Int) -> Bool:
        if tick < 0:
            return True
        return self.auth_input_tick[self._in_idx(peer, tick)] == tick

    @always_inline
    def _get_auth_input(self, peer: Int, tick: Int) -> Self.InputT:
        if tick < 0:
            return Self.InputT()
        var idx = self._in_idx(peer, tick)
        if self.auth_input_tick[idx] == tick:
            return self.auth_inputs[idx]
        return Self.InputT()

    @always_inline
    def _predict_or_auth_input(self, peer: Int, tick: Int) -> Self.InputT:
        var idx = self._in_idx(peer, tick)
        if self.auth_input_tick[idx] == tick:
            return self.auth_inputs[idx]
        var last_c = self.peer_confirmed_tick[peer]
        if last_c >= 0:
            var c_idx = self._in_idx(peer, last_c)
            if self.auth_input_tick[c_idx] == last_c:
                return self.auth_inputs[c_idx]
        return Self.InputT()

    def bind_world[WorldT: RollbackWorld](mut self, mut world: WorldT):
        """Captures initial `tick = 0` pre-step world snapshot and pre-warms ring & `EcsRollbackArena`."""
        for s in range(ROLLBACK_SNAPSHOT_RING):
            self.snapshots[s].writer.clear()
            self.snapshots[s].tick = -1
            self.snapshots[s].state_hash = 0
            self.snapshots[s].is_flat = False
        self._save_slot(0, world)
        if not self.snapshots[0].is_flat:
            var h0 = hash_list(self.snapshots[0].writer.data)
            self.snapshots[0].state_hash = h0 if h0 != 0 else UInt64(1)
            var cap0 = max(64, len(self.snapshots[0].writer.data))
            for s in range(1, ROLLBACK_SNAPSHOT_RING):
                self.snapshots[s].writer.data.reserve(cap0)

    def _save_slot[WorldT: RollbackWorld](
        mut self, tick: Int, mut world: WorldT
    ):
        var slot = tick & ROLLBACK_SNAPSHOT_MASK
        var flat = world.save_flat_snapshot(tick)
        if flat[0]:
            var fh = flat[1] if flat[1] != 0 else UInt64(1)
            self.snapshots[slot].tick = tick
            self.snapshots[slot].state_hash = fh
            self.snapshots[slot].is_flat = True
            self.flat_snapshots_saved += 1
            if self.use_ecs_arena:
                var aslot = self.ecs_arena._slot_index(tick)
                self.ecs_arena.slot_ticks[aslot] = tick
                self.ecs_arena.slot_hashes[aslot] = fh
                self.ecs_arena.captures_performed += 1
            if (
                self.replay_enabled
                and self.replay_keyframe_interval > 0
                and tick > 0
                and ((tick - 1) % self.replay_keyframe_interval) == 0
            ):
                self.snapshots[slot].writer.clear()
                world.save_snapshot(self.snapshots[slot].writer)
            return
        self.snapshots[slot].is_flat = False
        self.snapshots[slot].writer.clear()
        world.save_snapshot(self.snapshots[slot].writer)
        self.snapshots[slot].tick = tick
        if self.use_ecs_arena:
            var sz = len(self.snapshots[slot].writer.data)
            self.ecs_arena.ensure_raw_capacity(sz)
            _ = self.ecs_arena.capture_tick(
                tick,
                self._arena_entities_scratch,
                address_of(self.snapshots[slot].writer.data),
                sz,
            )
            _ = len(self.snapshots[slot].writer.data)

    def _verify_checksum_pair(
        mut self, peer: Int, tick: Int, local_h: UInt64, remote_h: UInt64
    ):
        if local_h != 0 and remote_h != 0 and local_h != remote_h:
            if not self.desync_detected or tick < self.desync_tick:
                self.desync_detected = True
                self.desync_tick = tick
                self.desync_peer = peer

    def _record_local_confirmed_tick(mut self, tick: Int):
        var after_slot = (tick + 1) & ROLLBACK_SNAPSHOT_MASK
        if self.snapshots[after_slot].tick != tick + 1:
            return
        var h: UInt64
        if self.snapshots[after_slot].is_flat and self.snapshots[after_slot].state_hash != 0:
            h = self.snapshots[after_slot].state_hash
        else:
            h = hash_list(self.snapshots[after_slot].writer.data)
            if h == 0:
                h = 1
            self.snapshots[after_slot].state_hash = h
        self.confirmed_hash = h

        var c_slot = tick & _CHECKSUM_RING_MASK
        self.local_checksum_tick[c_slot] = tick
        self.local_checksum_hash[c_slot] = h

        if self.record_full_hash_history and tick == len(
            self.confirmed_hash_history
        ):
            self.confirmed_hash_history.append(h)

        for p in range(self.num_peers):
            if p == self.local_peer_id:
                continue
            var r_idx = p * _CHECKSUM_RING_CAP + c_slot
            if self.remote_checksum_tick[r_idx] == tick:
                self._verify_checksum_pair(
                    p, tick, h, self.remote_checksum_hash[r_idx]
                )

        if self.replay_enabled and tick > self.replay_last_recorded_tick:
            self._record_confirmed_tick_to_replay(tick)

    def _record_confirmed_tick_to_replay(mut self, tick: Int):
        """Appends canonical confirmed per-peer inputs and periodic keyframes into `.flrp` V4."""
        self._replay_input_writer.clear()
        for p in range(self.num_peers):
            var inp = self._predict_or_auth_input(p, tick)
            inp.encode_bits(self._replay_input_writer)
        self._replay_input_writer.flush_align()
        var dt_sec = Float32(self.tick_dt_ms / 1000.0)
        self.replay_stream.record_tick(dt_sec, self._replay_input_writer.data)
        if (
            self.replay_keyframe_interval > 0
            and tick > 0
            and (tick % self.replay_keyframe_interval) == 0
        ):
            var after_slot = (tick + 1) & ROLLBACK_SNAPSHOT_MASK
            if (
                self.snapshots[after_slot].tick == tick + 1
                and len(self.snapshots[after_slot].writer.data) > 0
            ):
                self.replay_stream.add_keyframe(
                    tick + 1, self.snapshots[after_slot].writer
                )
        self.replay_last_recorded_tick = tick

    def begin_replay_recording[
        WorldT: RollbackWorld
    ](
        mut self,
        app_name: String,
        world: WorldT,
        keyframe_interval: Int = 60,
        ghost_fps: Int = 10,
        seed: UInt32 = 0,
    ):
        """Starts recording confirmed rollback ticks, keyframes, and per-peer ghost tracks into `.flrp` V4."""
        var init_writer = BlobWriter()
        world.save_snapshot(init_writer)
        self.replay_stream.begin_recording(app_name, init_writer)
        for p in range(self.num_peers):
            _ = self.replay_stream.add_ghost_track(
                GhostTrack("peer_" + String(p), ghost_fps, seed)
            )
        self.replay_keyframe_interval = max(0, keyframe_interval)
        self.replay_last_recorded_tick = -1
        self.replay_enabled = True

    def record_replay_ghost_pose(
        mut self, peer_id: Int, pos: Vec3, yaw: Float32
    ):
        """Records a player pose sample into peer `peer_id`'s `.flrp` V4 ghost track."""
        if not self.replay_enabled:
            return
        if peer_id < 0 or peer_id >= self.replay_stream.ghost_track_count():
            return
        var t_sec = Float32(
            Float64(self.current_tick) * (self.tick_dt_ms / 1000.0)
        )
        self.replay_stream.record_ghost_pose(peer_id, t_sec, pos, yaw)

    def finish_replay_recording[
        WorldT: RollbackWorld
    ](mut self, world: WorldT) -> UInt64:
        """Finalizes the `.flrp` V4 stream with the authoritative final state checksum."""
        var final_writer = BlobWriter()
        world.save_snapshot(final_writer)
        var h = self.replay_stream.finish_recording(final_writer)
        self.replay_enabled = False
        return h

    def export_replay_bytes(self) -> List[UInt8]:
        """Returns LZ4-packed `.flrp` V4 binary bytes for storage or replay verification."""
        return self.replay_stream.pack_bytes()

    def export_ghost_hash(
        self,
        peer_id: Int = 0,
        max_bytes: Int = MAX_GHOST_URL_BYTES,
        quantized: Bool = True,
    ) raises -> String:
        """Exports a `<16 KB` shareable browser `#ghost=` hash (`peer_id < 0` exports all peers as V4)."""
        return self.replay_stream.export_ghost_hash(
            peer_id, max_bytes=max_bytes, quantized=quantized
        )

    def _advance_confirmed_ticks(mut self):
        var min_peer = self.current_tick - 1
        for p in range(self.num_peers):
            if self.peer_confirmed_tick[p] < min_peer:
                min_peer = self.peer_confirmed_tick[p]
        while self.confirmed_tick < min_peer:
            var next_c = self.confirmed_tick + 1
            self._record_local_confirmed_tick(next_c)
            self.confirmed_tick = next_c

    def rollback_and_resimulate[WorldT: RollbackWorld](
        mut self, from_tick: Int, mut world: WorldT
    ):
        """Restores `snapshots[from_tick & 63]` and re-simulates `[from_tick .. current_tick - 1]`."""
        if from_tick < 0 or from_tick >= self.current_tick:
            return
        var depth = self.current_tick - from_tick
        var slot0 = from_tick & ROLLBACK_SNAPSHOT_MASK
        if self.snapshots[slot0].tick != from_tick:
            self.desync_detected = True
            if self.desync_tick < 0:
                self.desync_tick = from_tick
            return

        var t0_ns = monotonic()
        if self.snapshots[slot0].is_flat and world.load_flat_snapshot(from_tick):
            self.flat_snapshots_restored += 1
            if self.use_ecs_arena:
                self.ecs_arena.restores_performed += 1
        elif (
            self.use_ecs_arena
            and self.ecs_arena.slot_ticks[slot0] == from_tick
            and self.ecs_arena.slot_raw_lengths[slot0] > 0
        ):
            var raw_base = slot0 * self.ecs_arena.raw_slot_capacity
            world.load_snapshot(
                Int(self.ecs_arena.raw_flat.unsafe_ptr()) + raw_base,
                self.ecs_arena.slot_raw_lengths[slot0],
            )
            self.ecs_arena.restores_performed += 1
        else:
            world.load_snapshot(
                address_of(self.snapshots[slot0].writer.data),
                len(self.snapshots[slot0].writer.data),
            )

        for t in range(from_tick, self.current_tick):
            if t > from_tick:
                self._save_slot(t, world)
            for p in range(self.num_peers):
                var inp = self._predict_or_auth_input(p, t)
                self.step_inputs_scratch[p] = inp
                var u_idx = self._in_idx(p, t)
                self.used_inputs[u_idx] = inp
                self.used_input_tick[u_idx] = t
            world.step_rollback_tick(
                Int(self.step_inputs_scratch.unsafe_ptr()), self.num_peers, t
            )

        self._save_slot(self.current_tick, world)
        var elapsed_ms = Float64(monotonic() - t0_ns) / 1.0e6
        self.last_resim_ms = elapsed_ms
        if elapsed_ms > self.peak_resim_ms:
            self.peak_resim_ms = elapsed_ms
        self.rollback_count += 1
        self.resimulated_ticks += depth
        if depth > self.max_observed_rollback:
            self.max_observed_rollback = depth

    def _broadcast_packet[TransT: NetTransport](
        mut self, mut transport: TransT, now_ms: Float64
    ):
        if (
            self.num_peers <= 1
            or self.local_scheduled_tick < 0
            or not self._crypto_ready
        ):
            return

        var head_t = self.local_scheduled_tick
        var min_in_ring = max(0, head_t - (_INPUT_RING_CAP - 1))

        var pkt_seq = self.local_pkt_seq
        self.local_pkt_seq = UInt16((Int(self.local_pkt_seq) + 1) & 0xFFFF)
        self.peer_sent_seq_time_ms[Int(pkt_seq) & 255] = now_ms

        var send_ck_tick = -1
        var send_ck_hash = UInt64(0)
        if self.confirmed_tick >= 0:
            var aligned_c = (
                self.confirmed_tick // self.checksum_interval
            ) * self.checksum_interval
            var c_slot = aligned_c & _CHECKSUM_RING_MASK
            if self.local_checksum_tick[c_slot] == aligned_c:
                send_ck_tick = aligned_c
                send_ck_hash = self.local_checksum_hash[c_slot]

        if self.relay_enabled and self.relay_endpoint.port != 0:
            if (
                now_ms - self.relay_last_register_ms
                >= self.relay_register_interval_ms
            ):
                self._send_relay_register(transport, now_ms, pkt_seq)

        # Peers with the same history and MTU share the encoded input bits.
        # Keep the plaintext only for this broadcast. ACKs, keys and nonces
        # are per destination, even when their history windows coincide.
        var encoded_first = -1
        var encoded_mtu = -1
        for dst_p in range(self.num_peers):
            if dst_p == self.local_peer_id:
                continue

            var use_relay = False
            if self.relay_enabled and self.relay_endpoint.port != 0:
                if (
                    self.relay_attempt_punch
                    and dst_p < len(self.peer_punches)
                ):
                    var prev_up = self.peer_punches[dst_p].direct_upgrades
                    var prev_fb = self.peer_punches[dst_p].relay_fallbacks
                    self.peer_punches[dst_p].poll(transport, now_ms)
                    self.punch_upgrades += (
                        self.peer_punches[dst_p].direct_upgrades - prev_up
                    )
                    self.punch_fallbacks += (
                        self.peer_punches[dst_p].relay_fallbacks - prev_fb
                    )
                    use_relay = not self.peer_punches[dst_p].is_direct()
                else:
                    use_relay = True
                self.peer_using_relay[dst_p] = use_relay

            var eff_pt_mtu = (
                ROLLBACK_PACKET_MTU_BYTES
                - _RB_AEAD_OVERHEAD_BYTES
                - (RELAY_HEADER_BYTES if use_relay else 0)
            )

            # ACK-driven retransmission: start from peer's acked tick + 1 (or at least K redundant ticks)
            var need_t = max(0, self.peer_acked_local_tick[dst_p] + 1)
            var want_first = min(
                need_t, max(0, head_t - (ROLLBACK_INPUT_HISTORY_K - 1))
            )
            var first_t = max(want_first, min_in_ring)
            while first_t < head_t and not self._has_auth_input(
                self.local_peer_id, first_t
            ):
                first_t += 1
            var max_count = min(
                ROLLBACK_MAX_INPUTS_PER_PACKET, max(1, head_t - first_t + 1)
            )
            var peer_next_needed = max(0, self.peer_confirmed_tick[dst_p] + 1)

            if first_t == encoded_first and eff_pt_mtu == encoded_mtu:
                # Patch the three peer fields in the LSB-first header. Byte
                # 17 also contains the checksum flag and the next six bits.
                ref data = self.tx_bit_writer.data
                var ack = self.peer_last_seq[dst_p]
                data[2] = UInt8(ack & 0xFF)
                data[3] = UInt8(ack >> 8)
                var needed = UInt32(peer_next_needed)
                comptime for i in range(4):
                    data[12 + i] = UInt8((needed >> UInt32(8 * i)) & 0xFF)
                data[17] = (data[17] & 0xFE) | UInt8(self.peer_has_seq[dst_p])
            else:
                encoded_first = first_t
                encoded_mtu = eff_pt_mtu
                # Encode plaintext body (authenticated & encrypted with ChaCha20-Poly1305 AEAD)
                self.tx_bit_writer.clear()
                self.tx_bit_writer.write_u16(pkt_seq)
                self.tx_bit_writer.write_u16(self.peer_last_seq[dst_p])
                self.tx_bit_writer.write_u32(UInt32(self.current_tick))
                self.tx_bit_writer.write_u32(UInt32(first_t))
                self.tx_bit_writer.write_u32(UInt32(peer_next_needed))
                self.tx_bit_writer.write_u8(0)  # byte 16: patched with actual_count
                self.tx_bit_writer.write_bool(self.peer_has_seq[dst_p])
                var has_ck = send_ck_tick >= 0 and send_ck_hash != 0
                self.tx_bit_writer.write_bool(has_ck)
                if has_ck:
                    self.tx_bit_writer.write_u32(UInt32(send_ck_tick))
                    self.tx_bit_writer.write_u64(send_ck_hash)

                var actual_count = 0
                for k in range(max_count):
                    var saved_mark = self.tx_bit_writer.mark()
                    var inp = self._get_auth_input(self.local_peer_id, first_t + k)
                    inp.encode_bits(self.tx_bit_writer)
                    if k > 0 and self.tx_bit_writer.byte_length() > eff_pt_mtu:
                        self.tx_bit_writer.restore(saved_mark)
                        break
                    actual_count += 1

                self.tx_bit_writer.flush_align()
                self.tx_bit_writer.data[16] = UInt8(actual_count & 0xFF)

            # Build AEAD packet: [magic(4) | token(8) | sender_id(1) | nonce(8)] (AAD) || ct || tag(16)
            var nonce = self.peer_tx_nonce[dst_p]
            self.peer_tx_nonce[dst_p] = nonce + 1
            var pt_len = len(self.tx_bit_writer.data)
            self._tx_aead_scratch.clear()
            self._tx_aead_scratch.reserve(_RB_AEAD_OVERHEAD_BYTES + pt_len)
            _rb_append_u32_le(self._tx_aead_scratch, _RB_WIRE_MAGIC)
            _rb_append_u64_le(self._tx_aead_scratch, self.session_token)
            self._tx_aead_scratch.append(UInt8(self.local_peer_id & 0xFF))
            _rb_append_u64_le(self._tx_aead_scratch, nonce)
            var n1 = UInt32(nonce & 0xFFFFFFFF)
            var n2 = UInt32(nonce >> 32)
            aead_seal_raw(
                self.peer_tx_keys[dst_p],
                UInt32(0),
                n1,
                n2,
                Int(self._tx_aead_scratch.unsafe_ptr()),
                _RB_AEAD_HEADER_BYTES,
                Int(self.tx_bit_writer.data.unsafe_ptr()),
                pt_len,
                self._tx_aead_scratch,
            )
            _ = len(self.tx_bit_writer.data)
            var inner_len = len(self._tx_aead_scratch)

            if use_relay:
                self.relay_tx_scratch.resize(
                    unsafe_uninit_length=RELAY_HEADER_BYTES + inner_len
                )
                var data_hdr = RelayForwardHeader(
                    session_token=self.session_token,
                    src_peer=self.local_peer_id,
                    dst_peer=dst_p,
                    flags=RELAY_FLAG_DATA,
                    seq=pkt_seq,
                    hop_ttl=1,
                )
                data_hdr.write_into(self.relay_tx_scratch)
                _ = external_call["memcpy", Int](
                    Int(self.relay_tx_scratch.unsafe_ptr())
                    + RELAY_HEADER_BYTES,
                    Int(self._tx_aead_scratch.unsafe_ptr()),
                    Int64(inner_len),
                )
                if transport.queue_send_raw(
                    self.relay_endpoint,
                    Int(self.relay_tx_scratch.unsafe_ptr()),
                    RELAY_HEADER_BYTES + inner_len,
                ):
                    self.packets_sent += 1
                    self.relayed_packets_sent += 1
            else:
                if transport.queue_send_raw(
                    self.peer_endpoints[dst_p],
                    Int(self._tx_aead_scratch.unsafe_ptr()),
                    inner_len,
                ):
                    self.packets_sent += 1
                    self.direct_packets_sent += 1
            _ = len(self._tx_aead_scratch)

        _ = transport.flush_sends()

    def poll_network[
        WorldT: RollbackWorld, TransT: NetTransport
    ](mut self, mut world: WorldT, mut transport: TransT, now_ms: Float64):
        """Drains incoming UDP packets, verifies ChaCha20-Poly1305 AEAD & replay window,
        triggers rollback re-simulation on mispredictions, and advances confirmed tick checksums."""
        var earliest_mispredict = self.current_tick

        while True:
            var n = transport.recv_batch(self.rx_views)
            if n <= 0:
                break
            for i in range(n):
                var view = self.rx_views[i]
                var reader = BitReader.from_raw_ptr(view.data_ptr, view.length)
                var magic = reader.read_u32()
                if reader.overflowed:
                    continue

                if magic == NAT_PUNCH_MAGIC:
                    if not self.relay_enabled or view.length < 24:
                        continue
                    var p_raw = Pointer[UInt8, ImmutAnyOrigin](
                        unsafe_from_address=view.data_ptr
                    )
                    var p_kind = p_raw[unsafe_offset=12]
                    var p_src = Int(p_raw[unsafe_offset=13])
                    if (
                        p_src >= 0
                        and p_src < len(self.peer_punches)
                        and p_src != self.local_peer_id
                    ):
                        var was_direct = self.peer_punches[p_src].is_direct()
                        if (
                            was_direct
                            and p_kind == PUNCH_KIND_PROBE
                            and view.sender
                            != self.peer_punches[p_src].target_endpoint
                        ):
                            self.spoofed_packets_dropped += 1
                            continue
                        if self.peer_punches[p_src].ingest_datagram(
                            view, transport, now_ms
                        ):
                            if self.peer_punches[p_src].is_direct():
                                if (
                                    not was_direct
                                    or p_kind == PUNCH_KIND_ACK
                                    or view.sender
                                    == self.peer_endpoints[p_src]
                                ):
                                    self.peer_endpoints[p_src] = (
                                        self.peer_punches[p_src].target_endpoint
                                    )
                                    self.peer_using_relay[p_src] = False
                                if not was_direct:
                                    self.punch_upgrades += 1
                        else:
                            self.spoofed_packets_dropped += 1
                    continue

                var is_relayed_rx = False
                var pkt_ptr = view.data_ptr
                var pkt_len = view.length
                var expected_src_peer = -1

                if magic == RELAY_WIRE_MAGIC:
                    var parsed = RelayForwardHeader.parse_from_ptr(
                        view.data_ptr, view.length
                    )
                    if not parsed[0]:
                        continue
                    var hdr = parsed[1]
                    if (
                        not self.relay_enabled
                        or view.sender != self.relay_endpoint
                        or hdr.session_token != self.session_token
                    ):
                        self.spoofed_packets_dropped += 1
                        continue
                    if hdr.flags == RELAY_FLAG_REGISTER_ACK:
                        continue
                    if hdr.flags == RELAY_FLAG_COOKIE_CHALLENGE:
                        if view.length >= RELAY_HEADER_BYTES + 16:
                            var p_ck = Pointer[UInt8, ImmutAnyOrigin](
                                unsafe_from_address=view.data_ptr
                                + RELAY_HEADER_BYTES
                            )
                            for b in range(16):
                                self.relay_cookie[b] = p_ck[unsafe_offset=b]
                            self.relay_has_cookie = True
                            for p_i in range(len(self.peer_punches)):
                                self.peer_punches[p_i].set_relay_cookie(
                                    self.relay_cookie
                                )
                            self._send_relay_register(
                                transport, now_ms, self.local_pkt_seq
                            )
                            _ = transport.flush_sends()
                        continue
                    if hdr.flags == RELAY_FLAG_PEER_ENDPOINT:
                        if (
                            view.length
                            >= RELAY_HEADER_BYTES + RELAY_ENDPOINT_PAYLOAD_BYTES
                        ):
                            var about_p = hdr.src_peer
                            var ep = decode_relay_endpoint_at(
                                view.data_ptr, RELAY_HEADER_BYTES
                            )
                            if (
                                about_p >= 0
                                and about_p < self.num_peers
                                and about_p != self.local_peer_id
                                and ep.port != 0
                            ):
                                if (
                                    about_p < len(self.peer_punches)
                                    and not self.peer_punches[about_p].is_direct()
                                ):
                                    self.peer_punches[about_p].set_target(
                                        about_p, ep
                                    )
                                    self.peer_endpoints[about_p] = ep
                        continue
                    if hdr.flags != RELAY_FLAG_DATA:
                        continue
                    if (
                        hdr.dst_peer != self.local_peer_id
                        or hdr.src_peer < 0
                        or hdr.src_peer >= self.num_peers
                        or hdr.src_peer == self.local_peer_id
                    ):
                        self.spoofed_packets_dropped += 1
                        continue
                    pkt_ptr = view.data_ptr + RELAY_HEADER_BYTES
                    pkt_len = view.length - RELAY_HEADER_BYTES
                    expected_src_peer = hdr.src_peer
                    is_relayed_rx = True
                elif (
                    magic != _RB_WIRE_MAGIC
                    and magic != _RB_RESYNC_WIRE_MAGIC
                    and magic != _RB_RESYNC_CHUNK_WIRE_MAGIC
                ):
                    continue

                if not self._crypto_ready or pkt_len < _RB_AEAD_OVERHEAD_BYTES:
                    self.spoofed_packets_dropped += 1
                    continue

                var hdr_r = BitReader.from_raw_ptr(
                    pkt_ptr, _RB_AEAD_HEADER_BYTES
                )
                var inner_magic = hdr_r.read_u32()
                var pkt_token = hdr_r.read_u64()
                var sender_id = Int(hdr_r.read_u8())
                var pkt_nonce = hdr_r.read_u64()
                if hdr_r.overflowed or (
                    inner_magic != _RB_WIRE_MAGIC
                    and inner_magic != _RB_RESYNC_WIRE_MAGIC
                    and inner_magic != _RB_RESYNC_CHUNK_WIRE_MAGIC
                ):
                    self.spoofed_packets_dropped += 1
                    continue

                if (
                    pkt_token != self.session_token
                    or sender_id < 0
                    or sender_id >= self.num_peers
                    or sender_id == self.local_peer_id
                    or (is_relayed_rx and sender_id != expected_src_peer)
                    or (
                        not is_relayed_rx
                        and view.sender != self.peer_endpoints[sender_id]
                    )
                ):
                    self.spoofed_packets_dropped += 1
                    continue

                if not self.peer_rx_replay[sender_id].would_accept(pkt_nonce):
                    self.spoofed_packets_dropped += 1
                    self.crypto_replay_drops += 1
                    continue

                var ct_len = pkt_len - _RB_AEAD_OVERHEAD_BYTES
                var ct_ptr = pkt_ptr + _RB_AEAD_HEADER_BYTES
                var tag_ptr = ct_ptr + ct_len
                var n1 = UInt32(pkt_nonce & 0xFFFFFFFF)
                var n2 = UInt32(pkt_nonce >> 32)
                if not aead_open_raw(
                    self.peer_rx_keys[sender_id],
                    UInt32(0),
                    n1,
                    n2,
                    pkt_ptr,
                    _RB_AEAD_HEADER_BYTES,
                    ct_ptr,
                    ct_len,
                    tag_ptr,
                    self._rx_decrypt_scratch,
                ):
                    self.spoofed_packets_dropped += 1
                    self.crypto_auth_failures += 1
                    continue
                self.peer_rx_replay[sender_id].record(pkt_nonce)

                if inner_magic == _RB_RESYNC_WIRE_MAGIC or inner_magic == _RB_RESYNC_CHUNK_WIRE_MAGIC:
                    var full_resync_pt = List[UInt8]()
                    var ready = False
                    if inner_magic == _RB_RESYNC_WIRE_MAGIC:
                        full_resync_pt = self._rx_decrypt_scratch.copy()
                        ready = True
                    else:
                        if len(self._rx_decrypt_scratch) < _RB_RESYNC_CHUNK_HDR_BYTES:
                            self.spoofed_packets_dropped += 1
                            continue
                        var cr = SnapshotReader(
                            Int(self._rx_decrypt_scratch.unsafe_ptr()),
                            len(self._rx_decrypt_scratch),
                        )
                        var r_id = UInt16(cr.u8()) | (UInt16(cr.u8()) << 8)
                        var c_idx = Int(UInt16(cr.u8()) | (UInt16(cr.u8()) << 8))
                        var c_cnt = Int(UInt16(cr.u8()) | (UInt16(cr.u8()) << 8))
                        var tot_len = Int(cr.u32())
                        _ = len(self._rx_decrypt_scratch)
                        if (
                            c_cnt <= 0
                            or c_cnt > 1024
                            or c_idx < 0
                            or c_idx >= c_cnt
                            or tot_len <= 0
                            or tot_len > (1 << 20)
                        ):
                            self.spoofed_packets_dropped += 1
                            continue
                        var payload_len = len(self._rx_decrypt_scratch) - _RB_RESYNC_CHUNK_HDR_BYTES
                        if (
                            self._resync_rx_id != r_id
                            or self._resync_rx_sender != sender_id
                            or self._resync_rx_total_chunks != c_cnt
                            or self._resync_rx_total_len != tot_len
                        ):
                            self._resync_rx_id = r_id
                            self._resync_rx_sender = sender_id
                            self._resync_rx_total_chunks = c_cnt
                            self._resync_rx_total_len = tot_len
                            self._resync_rx_count = 0
                            self._resync_rx_received = List[Bool](length=c_cnt, fill=False)
                            self._resync_rx_buf = List[UInt8](length=tot_len, fill=UInt8(0))
                        # Infer fixed stride from ceiling(tot_len / c_cnt) matching sender chunking
                        var chunk_stride = (tot_len + c_cnt - 1) // c_cnt
                        var dst_off = c_idx * chunk_stride
                        if dst_off + payload_len > tot_len:
                            self.spoofed_packets_dropped += 1
                            continue
                        if not self._resync_rx_received[c_idx]:
                            for bi in range(payload_len):
                                self._resync_rx_buf[dst_off + bi] = self._rx_decrypt_scratch[
                                    _RB_RESYNC_CHUNK_HDR_BYTES + bi
                                ]
                            self._resync_rx_received[c_idx] = True
                            self._resync_rx_count += 1
                        self.resync_chunks_received += 1
                        self.packets_received += 1
                        if self._resync_rx_count >= c_cnt:
                            full_resync_pt = self._resync_rx_buf.copy()
                            self._resync_rx_total_chunks = 0
                            self._resync_rx_count = 0
                            ready = True
                    if not ready:
                        continue
                    var resync_raw = full_resync_pt^
                    if (
                        len(resync_raw) > 1
                        and resync_raw[0] == UInt8(1)
                    ):
                        var packed = List[UInt8](capacity=len(resync_raw) - 1)
                        for ri in range(1, len(resync_raw)):
                            packed.append(resync_raw[ri])
                        resync_raw = lz4_unpack(packed)
                    elif len(resync_raw) > 1 and resync_raw[0] == UInt8(0):
                        var raw_only = List[UInt8](capacity=len(resync_raw) - 1)
                        for ri in range(1, len(resync_raw)):
                            raw_only.append(resync_raw[ri])
                        resync_raw = raw_only^
                    var dec_resync = ResyncSnapshot.decode_bytes(resync_raw)
                    if dec_resync[0] and self.apply_resync_snapshot(
                        dec_resync[1], world
                    ):
                        self.resync_packets_applied += 1
                        if inner_magic == _RB_RESYNC_WIRE_MAGIC:
                            self.packets_received += 1
                        earliest_mispredict = self.current_tick
                    else:
                        self.spoofed_packets_dropped += 1
                    continue

                var pt_r = BitReader.from_raw_ptr(
                    Int(self._rx_decrypt_scratch.unsafe_ptr()),
                    len(self._rx_decrypt_scratch),
                )
                var pkt_seq = pt_r.read_u16()
                var echo_seq = pt_r.read_u16()
                var remote_sim_tick = Int(pt_r.read_u32())
                var first_t = Int(pt_r.read_u32())
                var peer_next_needed = Int(pt_r.read_u32())
                var count = Int(pt_r.read_u8())
                var has_echo = pt_r.read_bool()
                var has_ck = pt_r.read_bool()
                var ck_tick = -1
                var ck_hash = UInt64(0)
                if has_ck:
                    ck_tick = Int(pt_r.read_u32())
                    ck_hash = pt_r.read_u64()
                if (
                    pt_r.overflowed
                    or count < 1
                    or count > ROLLBACK_MAX_INPUTS_PER_PACKET
                    or peer_next_needed < 0
                    or peer_next_needed > self.local_scheduled_tick + 1
                    or remote_sim_tick < self.current_tick - _RB_MAX_REMOTE_TICK_DRIFT
                    or remote_sim_tick > self.current_tick + _RB_MAX_REMOTE_TICK_DRIFT
                ):
                    self.spoofed_packets_dropped += 1
                    _ = len(self._rx_decrypt_scratch)
                    continue

                self.packets_received += 1
                if is_relayed_rx:
                    self.relayed_packets_received += 1
                else:
                    self.direct_packets_received += 1
                    if (
                        self.relay_enabled
                        and sender_id < len(self.peer_punches)
                    ):
                        self.peer_punches[sender_id].last_direct_rx_ms = now_ms

                var acked_local = peer_next_needed - 1
                if acked_local > self.peer_acked_local_tick[sender_id]:
                    self.peer_acked_local_tick[sender_id] = acked_local

                if (
                    not self.peer_has_seq[sender_id]
                    or seq_gt(pkt_seq, self.peer_last_seq[sender_id])
                ):
                    self.peer_has_seq[sender_id] = True
                    self.peer_last_seq[sender_id] = pkt_seq
                    self.peer_remote_tick[sender_id] = remote_sim_tick

                if has_echo:
                    var sent_t = self.peer_sent_seq_time_ms[Int(echo_seq) & 255]
                    var rtt = now_ms - sent_t
                    if rtt >= 0.0 and rtt < 2000.0:
                        self.peer_srtt_ms[sender_id] = (
                            self.peer_srtt_ms[sender_id] * 0.875 + rtt * 0.125
                        )

                if has_ck and ck_tick >= 0 and ck_hash != 0:
                    var c_slot = ck_tick & _CHECKSUM_RING_MASK
                    var r_idx = sender_id * _CHECKSUM_RING_CAP + c_slot
                    self.remote_checksum_tick[r_idx] = ck_tick
                    self.remote_checksum_hash[r_idx] = ck_hash
                    if self.local_checksum_tick[c_slot] == ck_tick:
                        self._verify_checksum_pair(
                            sender_id,
                            ck_tick,
                            self.local_checksum_hash[c_slot],
                            ck_hash,
                        )

                for k in range(count):
                    var t = first_t + k
                    var decoded = Self.InputT()
                    decoded.decode_bits(pt_r)
                    if pt_r.overflowed:
                        break
                    if t <= self.peer_confirmed_tick[sender_id]:
                        continue
                    # Prevent overwriting far-future slots beyond ring window
                    if t >= self.confirmed_tick + _INPUT_RING_CAP - 8:
                        continue
                    var already_had = self._has_auth_input(sender_id, t)
                    if not already_had:
                        self._store_auth_input(sender_id, t, decoded)
                        if t < self.current_tick:
                            var u_idx = self._in_idx(sender_id, t)
                            if (
                                self.used_input_tick[u_idx] != t
                                or not decoded.same_input(
                                    self.used_inputs[u_idx]
                                )
                            ):
                                if t < earliest_mispredict:
                                    earliest_mispredict = t

                _ = len(self._rx_decrypt_scratch)

                while self._has_auth_input(
                    sender_id, self.peer_confirmed_tick[sender_id] + 1
                ):
                    self.peer_confirmed_tick[sender_id] += 1

        # Update Rift remote tick-advantage estimate and ClockPacer against most-lagging peer
        var worst_adv = Float32(-1000.0)
        var worst_peer = -1
        var any_remote = False
        for p in range(self.num_peers):
            if p == self.local_peer_id or not self.peer_has_seq[p]:
                continue
            any_remote = True
            var one_way_ticks = Float32(
                (self.peer_srtt_ms[p] * 0.5) / self.tick_dt_ms
            )
            var est_remote_now = (
                Float32(self.peer_remote_tick[p]) + one_way_ticks
            )
            var adv = Float32(self.current_tick) - est_remote_now
            if adv > worst_adv:
                worst_adv = adv
                worst_peer = p
        if any_remote:
            self.rift_advantage_ticks = (
                self.rift_advantage_ticks * Float32(0.85)
                + worst_adv * Float32(0.15)
            )
            if worst_peer >= 0:
                _ = self.clock_pacer.observe_server_tick(
                    self.current_tick,
                    self.peer_remote_tick[worst_peer],
                    self.peer_srtt_ms[worst_peer],
                    self.tick_dt_ms,
                )

        if earliest_mispredict < self.current_tick:
            self.rollback_and_resimulate(earliest_mispredict, world)

        self._advance_confirmed_ticks()

        # Auto-trigger authoritative MTU-chunked ResyncSnapshot on desync_detected (host peer 0 -> desynced peer)
        if (
            self.auto_resync_on_desync
            and self.desync_detected
            and self.local_peer_id == 0
            and self.desync_peer >= 0
            and self.desync_peer < self.num_peers
            and self.desync_peer != self.local_peer_id
            and self.desync_tick != self._last_auto_resync_tick
        ):
            self._last_auto_resync_tick = self.desync_tick
            if self.send_resync_snapshot(world, transport, self.desync_peer, now_ms):
                self.auto_resyncs_triggered += 1

    def should_stall_frame(mut self) -> Bool:
        """Returns `True` when local simulation must pause 1 frame for prediction cap or Rift pacing."""
        if self.num_peers <= 1:
            return False
        var unconfirmed_span = self.current_tick - (self.confirmed_tick + 1)
        if unconfirmed_span >= self.max_rollback_ticks:
            return True
        if self._stall_cooldown > 0:
            self._stall_cooldown -= 1
            return False
        if (
            self.enable_rift_pacing
            and (
                self.rift_advantage_ticks > self.rift_stall_threshold
                or (
                    self.clock_pacer.samples >= 4
                    and self.clock_pacer.recommended_step_delta() < 0
                )
            )
        ):
            self._stall_cooldown = 6
            return True
        return False

    def step_frame[
        WorldT: RollbackWorld, TransT: NetTransport
    ](
        mut self,
        local_input: Self.InputT,
        mut world: WorldT,
        mut transport: TransT,
        now_ms: Float64,
    ) -> Bool:
        """Executes one GGPO frame: polls network, rolls back if needed, checks Rift/window stall,
        transmits `K = 8` redundant inputs, and steps simulation if unstalled."""
        if self.snapshots[0].tick != 0 and self.current_tick == 0:
            self.bind_world(world)

        self.poll_network(world, transport, now_ms)

        if self.should_stall_frame():
            self.stall_frames += 1
            self._broadcast_packet(transport, now_ms)
            return False

        var sched_t = self.current_tick + self.input_delay_ticks
        var canon_in = self._canonicalize_input(local_input)
        self._store_auth_input(self.local_peer_id, sched_t, canon_in)
        if sched_t > self.peer_confirmed_tick[self.local_peer_id]:
            self.peer_confirmed_tick[self.local_peer_id] = sched_t
        self.local_scheduled_tick = sched_t

        self._broadcast_packet(transport, now_ms)

        var t = self.current_tick
        if self.snapshots[t & ROLLBACK_SNAPSHOT_MASK].tick != t:
            self._save_slot(t, world)

        for p in range(self.num_peers):
            var inp = self._predict_or_auth_input(p, t)
            self.step_inputs_scratch[p] = inp
            var u_idx = self._in_idx(p, t)
            self.used_inputs[u_idx] = inp
            self.used_input_tick[u_idx] = t

        world.step_rollback_tick(
            Int(self.step_inputs_scratch.unsafe_ptr()), self.num_peers, t
        )
        self.current_tick = t + 1
        self._save_slot(self.current_tick, world)
        self._advance_confirmed_ticks()
        return True

    def export_resync_snapshot[
        WorldT: RollbackWorld
    ](self, world: WorldT, tick: Int = -1) -> ResyncSnapshot:
        """Builds an authoritative `ResyncSnapshot` for desync recovery at `tick` (default `current_tick`)."""
        var target_tick = self.current_tick if tick < 0 else tick
        var slot = target_tick & ROLLBACK_SNAPSHOT_MASK
        var snap = ResyncSnapshot(tick=target_tick)
        if self.snapshots[slot].tick == target_tick and len(
            self.snapshots[slot].writer.data
        ) > 0:
            snap.raw_payload = self.snapshots[slot].writer.data.copy()
            snap.state_hash = hash_list(snap.raw_payload)
        else:
            var w = BlobWriter()
            world.save_snapshot(w)
            snap.raw_payload = w.data.copy()
            snap.state_hash = hash_list(snap.raw_payload)
        if snap.state_hash == 0:
            snap.state_hash = 1
        return snap^

    def apply_resync_snapshot[
        WorldT: RollbackWorld
    ](mut self, snap: ResyncSnapshot, mut world: WorldT) -> Bool:
        """Applies an authoritative `ResyncSnapshot`, restores `world`, clears `desync_detected`, and aligns ticks."""
        if len(snap.raw_payload) == 0 or snap.tick < 0:
            return False
        var computed = hash_list(snap.raw_payload)
        if computed == 0:
            computed = 1
        if snap.state_hash != 0 and snap.state_hash != computed:
            return False
        world.load_snapshot(
            Int(snap.raw_payload.unsafe_ptr()), len(snap.raw_payload)
        )
        self.current_tick = snap.tick
        self.confirmed_tick = max(self.confirmed_tick, snap.tick - 1)
        self.confirmed_hash = computed
        var slot = snap.tick & ROLLBACK_SNAPSHOT_MASK
        self.snapshots[slot].writer.clear()
        self.snapshots[slot].writer.data.reserve(len(snap.raw_payload))
        for i in range(len(snap.raw_payload)):
            self.snapshots[slot].writer.data.append(snap.raw_payload[i])
        self.snapshots[slot].tick = snap.tick
        var eff_hash = computed
        var flat_post = world.save_flat_snapshot(snap.tick)
        if flat_post[0]:
            eff_hash = flat_post[1] if flat_post[1] != 0 else UInt64(1)
            self.snapshots[slot].is_flat = True
            self.flat_snapshots_saved += 1
        else:
            self.snapshots[slot].is_flat = False
        self.snapshots[slot].state_hash = eff_hash
        self.confirmed_hash = eff_hash
        if self.use_ecs_arena:
            var sz = len(snap.raw_payload)
            self.ecs_arena.ensure_raw_capacity(sz)
            _ = self.ecs_arena.capture_tick(
                snap.tick,
                snap.entities,
                Int(snap.raw_payload.unsafe_ptr()),
                sz,
            )
            _ = len(snap.raw_payload)
        var c_slot = max(0, snap.tick - 1) & _CHECKSUM_RING_MASK
        self.local_checksum_tick[c_slot] = max(0, snap.tick - 1)
        self.local_checksum_hash[c_slot] = eff_hash
        self.desync_detected = False
        self.desync_tick = -1
        self.desync_peer = -1
        self.resyncs_applied += 1
        return True

    def _send_aead_resync_frame[
        TransT: NetTransport
    ](
        mut self,
        mut transport: TransT,
        dst_peer: Int,
        wire_magic: UInt32,
        pt: List[UInt8],
    ) -> Bool:
        var pt_len = len(pt)
        var nonce = self.peer_tx_nonce[dst_peer]
        self.peer_tx_nonce[dst_peer] = nonce + 1
        self._tx_aead_scratch.clear()
        self._tx_aead_scratch.reserve(_RB_AEAD_OVERHEAD_BYTES + pt_len)
        _rb_append_u32_le(self._tx_aead_scratch, wire_magic)
        _rb_append_u64_le(self._tx_aead_scratch, self.session_token)
        self._tx_aead_scratch.append(UInt8(self.local_peer_id & 0xFF))
        _rb_append_u64_le(self._tx_aead_scratch, nonce)
        var n1 = UInt32(nonce & 0xFFFFFFFF)
        var n2 = UInt32(nonce >> 32)
        aead_seal_raw(
            self.peer_tx_keys[dst_peer],
            UInt32(0),
            n1,
            n2,
            Int(self._tx_aead_scratch.unsafe_ptr()),
            _RB_AEAD_HEADER_BYTES,
            Int(pt.unsafe_ptr()),
            pt_len,
            self._tx_aead_scratch,
        )
        _ = len(pt)
        var inner_len = len(self._tx_aead_scratch)
        var ok: Bool
        if self.is_peer_relayed(dst_peer):
            self.relay_tx_scratch.resize(
                unsafe_uninit_length=RELAY_HEADER_BYTES + inner_len
            )
            var data_hdr = RelayForwardHeader(
                session_token=self.session_token,
                src_peer=self.local_peer_id,
                dst_peer=dst_peer,
                flags=RELAY_FLAG_DATA,
                seq=self.local_pkt_seq,
                hop_ttl=1,
            )
            data_hdr.write_into(self.relay_tx_scratch)
            _ = external_call["memcpy", Int](
                Int(self.relay_tx_scratch.unsafe_ptr()) + RELAY_HEADER_BYTES,
                Int(self._tx_aead_scratch.unsafe_ptr()),
                Int64(inner_len),
            )
            ok = transport.queue_send_raw(
                self.relay_endpoint,
                Int(self.relay_tx_scratch.unsafe_ptr()),
                RELAY_HEADER_BYTES + inner_len,
            )
        else:
            ok = transport.queue_send_raw(
                self.peer_endpoints[dst_peer],
                Int(self._tx_aead_scratch.unsafe_ptr()),
                inner_len,
            )
        _ = len(self._tx_aead_scratch)
        return ok

    def send_resync_snapshot[
        WorldT: RollbackWorld, TransT: NetTransport
    ](
        mut self,
        world: WorldT,
        mut transport: TransT,
        dst_peer: Int,
        now_ms: Float64 = 0.0,
        tick: Int = -1,
    ) -> Bool:
        """Transmits an AEAD-protected authoritative `ResyncSnapshot` over `transport` to `dst_peer`,
        automatically MTU-chunking (`ROLLBACK_PACKET_MTU_BYTES = 1160`) payloads that exceed one datagram."""
        _ = now_ms
        if (
            not self._crypto_ready
            or dst_peer < 0
            or dst_peer >= self.num_peers
            or dst_peer == self.local_peer_id
        ):
            return False
        var snap = self.export_resync_snapshot(world, tick=tick)
        var raw_pt = snap.encode_bytes()
        if len(raw_pt) == 0:
            return False
        var packed_pt = lz4_pack(raw_pt)
        var pt = List[UInt8](capacity=1 + min(len(raw_pt), len(packed_pt)))
        if len(packed_pt) > 0 and len(packed_pt) < len(raw_pt):
            pt.append(UInt8(1))
            for pi in range(len(packed_pt)):
                pt.append(packed_pt[pi])
        else:
            pt.append(UInt8(0))
            for pi in range(len(raw_pt)):
                pt.append(raw_pt[pi])

        var relay_ovh = RELAY_HEADER_BYTES if self.is_peer_relayed(dst_peer) else 0
        var max_single_pt = ROLLBACK_PACKET_MTU_BYTES - _RB_AEAD_OVERHEAD_BYTES - relay_ovh
        if len(pt) <= max_single_pt:
            var ok = self._send_aead_resync_frame(
                transport, dst_peer, _RB_RESYNC_WIRE_MAGIC, pt
            )
            if ok:
                self.resync_packets_sent += 1
                self.packets_sent += 1
                _ = transport.flush_sends()
            return ok

        var max_chunk_data = max(
            64, max_single_pt - _RB_RESYNC_CHUNK_HDR_BYTES
        )
        var tot_len = len(pt)
        var chunk_cnt = (tot_len + max_chunk_data - 1) // max_chunk_data
        var chunk_stride = (tot_len + chunk_cnt - 1) // chunk_cnt
        var r_id = self._next_resync_id
        self._next_resync_id = UInt16((Int(self._next_resync_id) + 1) & 0xFFFF)
        if self._next_resync_id == 0:
            self._next_resync_id = 1
        var all_ok = True
        for c_idx in range(chunk_cnt):
            var off = c_idx * chunk_stride
            var clen = min(chunk_stride, tot_len - off)
            var chunk_pt = List[UInt8](capacity=_RB_RESYNC_CHUNK_HDR_BYTES + clen)
            chunk_pt.append(UInt8(r_id & 0xFF))
            chunk_pt.append(UInt8((r_id >> 8) & 0xFF))
            chunk_pt.append(UInt8(c_idx & 0xFF))
            chunk_pt.append(UInt8((c_idx >> 8) & 0xFF))
            chunk_pt.append(UInt8(chunk_cnt & 0xFF))
            chunk_pt.append(UInt8((chunk_cnt >> 8) & 0xFF))
            _rb_append_u32_le(chunk_pt, UInt32(tot_len))
            for bi in range(clen):
                chunk_pt.append(pt[off + bi])
            if self._send_aead_resync_frame(
                transport, dst_peer, _RB_RESYNC_CHUNK_WIRE_MAGIC, chunk_pt
            ):
                self.resync_chunks_sent += 1
                self.packets_sent += 1
            else:
                all_ok = False
        if all_ok:
            self.resync_packets_sent += 1
            _ = transport.flush_sends()
        return all_ok

    def capture_ecs_frame(
        mut self,
        tick: Int,
        entities: List[EcsRollbackEntitySlot],
        raw_src_addr: Int = 0,
        raw_len: Int = 0,
    ) -> UInt64:
        """Captures flat ECS state into `self.ecs_arena` (zero heap allocs) and records tick checksum."""
        var h = self.ecs_arena.capture_tick(tick, entities, raw_src_addr, raw_len)
        var c_slot = max(0, tick) & _CHECKSUM_RING_MASK
        self.local_checksum_tick[c_slot] = tick
        self.local_checksum_hash[c_slot] = h
        return h

    def restore_ecs_frame(
        mut self,
        tick: Int,
        mut out_entities: List[EcsRollbackEntitySlot],
        raw_dst_addr: Int = 0,
        raw_dst_cap: Int = 0,
    ) -> Bool:
        """Restores flat ECS state at `tick` from `self.ecs_arena` without heap allocation."""
        return self.ecs_arena.restore_tick(tick, out_entities, raw_dst_addr, raw_dst_cap)

    def verify_remote_ecs_checksum(mut self, tick: Int, remote_hash: UInt64) -> Bool:
        """Verifies remote ECS checksum against `self.ecs_arena`, propagating desync flags to the session."""
        var ok = self.ecs_arena.verify_checksum(tick, remote_hash)
        if not ok:
            self.desync_detected = True
            if self.desync_tick < 0 or tick < self.desync_tick:
                self.desync_tick = tick
        return ok

    def export_ecs_resync_bytes(self, tick: Int) -> List[UInt8]:
        """Exports an authoritative `ResyncSnapshot` from `self.ecs_arena` encoded for wire transfer."""
        return self.ecs_arena.build_resync_snapshot(tick).encode_bytes()

    def ingest_ecs_resync_bytes(
        mut self,
        data: List[UInt8],
        mut out_entities: List[EcsRollbackEntitySlot],
        raw_dst_addr: Int = 0,
        raw_dst_cap: Int = 0,
    ) -> Bool:
        """Decodes and applies an authoritative `ResyncSnapshot` directly into `self.ecs_arena` and clears desync."""
        var dec = ResyncSnapshot.decode_bytes(data)
        if not dec[0]:
            return False
        var ok = self.ecs_arena.apply_resync_snapshot(
            dec[1], out_entities, raw_dst_addr, raw_dst_cap
        )
        if ok:
            self.current_tick = dec[1].tick
            self.confirmed_tick = max(self.confirmed_tick, dec[1].tick - 1)
            self.confirmed_hash = dec[1].state_hash
            self.desync_detected = False
            self.desync_tick = -1
            self.desync_peer = -1
            self.resyncs_applied += 1
        return ok


# ============================================================================
# Concrete `PhysicsWorld` -> `RollbackWorld` Conformance (`PhysicsRollbackAdapter`)
# ============================================================================


@fieldwise_init
struct PhysicsRollbackInput(RollbackInput):
    """Quantized per-tick rigid-body player control input for `PhysicsRollbackAdapter`."""
    var impulse_x: Float32
    var impulse_y: Float32
    var impulse_z: Float32
    var torque_yaw: Float32
    var action_bits: Int

    def __init__(out self):
        self.impulse_x = 0.0
        self.impulse_y = 0.0
        self.impulse_z = 0.0
        self.torque_yaw = 0.0
        self.action_bits = 0

    def encode_bits(self, mut writer: BitWriter):
        writer.write_f32_quantized(self.impulse_x, -32.0, 32.0, 12)
        writer.write_f32_quantized(self.impulse_y, -32.0, 32.0, 12)
        writer.write_f32_quantized(self.impulse_z, -32.0, 32.0, 12)
        writer.write_f32_quantized(self.torque_yaw, -16.0, 16.0, 10)
        writer.write_int_bounded(self.action_bits, 0, 15)

    def decode_bits(mut self, mut reader: BitReader):
        self.impulse_x = reader.read_f32_quantized(-32.0, 32.0, 12)
        self.impulse_y = reader.read_f32_quantized(-32.0, 32.0, 12)
        self.impulse_z = reader.read_f32_quantized(-32.0, 32.0, 12)
        self.torque_yaw = reader.read_f32_quantized(-16.0, 16.0, 10)
        self.action_bits = reader.read_int_bounded(0, 15)

    def same_input(self, other: Self) -> Bool:
        return (
            f32_bits(self.impulse_x) == f32_bits(other.impulse_x)
            and f32_bits(self.impulse_y) == f32_bits(other.impulse_y)
            and f32_bits(self.impulse_z) == f32_bits(other.impulse_z)
            and f32_bits(self.torque_yaw) == f32_bits(other.torque_yaw)
            and self.action_bits == other.action_bits
        )


@fieldwise_init
struct PhysicsFlatBodyState(Copyable, ImplicitlyCopyable, Movable):
    """Flat POD mutable body snapshot stored in `PhysicsRollbackAdapter`'s zero-alloc ring."""
    var pos: Vec3
    var rot: Quat
    var linear_vel: Vec3
    var angular_vel: Vec3
    var force_accum: Vec3
    var torque_accum: Vec3
    var awake: Bool
    var sleep_ticks: Int
    var in_water: Bool
    var water_volume_id: Int
    var active: Bool

    def __init__(out self):
        self.pos = Vec3()
        self.rot = Quat.identity()
        self.linear_vel = Vec3()
        self.angular_vel = Vec3()
        self.force_accum = Vec3()
        self.torque_accum = Vec3()
        self.awake = True
        self.sleep_ticks = 0
        self.in_water = False
        self.water_volume_id = -1
        self.active = True


struct PhysicsFlatStateSlot(Movable):
    """Pre-allocated zero-heap-allocation rollback ring slot for `PhysicsWorld`."""
    var tick: Int
    var time_s: Float32
    var body_count: Int
    var bodies: List[PhysicsFlatBodyState]
    var cache_next_id: Int
    var cache_entries: List[CachedContact]
    var touching_a: List[Int]
    var touching_b: List[Int]
    var island_labels: List[Int]
    var island_link_a: List[Int]
    var island_link_b: List[Int]
    var island_pending: List[Int]
    var island_splits: Int
    var island_merges: Int
    var graph_keys: List[Int]
    var graph_colours: List[Int]
    var graph_overflow: Int
    var graph_used: Int

    def __init__(out self, body_cap: Int = 32):
        self.tick = -1
        self.time_s = 0.0
        self.body_count = 0
        self.bodies = List[PhysicsFlatBodyState](length=max(1, body_cap), fill=PhysicsFlatBodyState())
        self.cache_next_id = 0
        var pairs = min(64, max(1, body_cap))
        self.cache_entries = List[CachedContact](capacity=pairs)
        self.touching_a = List[Int](capacity=pairs)
        self.touching_b = List[Int](capacity=pairs)
        self.island_labels = List[Int](capacity=max(1, body_cap))
        self.island_link_a = List[Int](capacity=pairs)
        self.island_link_b = List[Int](capacity=pairs)
        self.island_pending = List[Int](capacity=max(1, body_cap))
        self.island_splits = 0
        self.island_merges = 0
        self.graph_keys = List[Int](capacity=pairs)
        self.graph_colours = List[Int](capacity=pairs)
        self.graph_overflow = 0
        self.graph_used = 0


    def restore_cache(self, mut cache: ContactCache):
        # Both lookup tables describe the abandoned tick. Rebuild the contact
        # index from the snapshot and start with an empty per-tick pair index.
        cache.clear()
        cache.next_id = self.cache_next_id
        for i in range(len(self.cache_entries)):
            cache.entries.append(self.cache_entries[i])
        for i in range(len(self.touching_a)):
            cache.touching_a.append(self.touching_a[i])
            cache.touching_b.append(self.touching_b[i])
        cache._rebuild_entry_index(0)
        cache._entries_dirty = True


struct PhysicsRollbackAdapter(RollbackWorld):
    """Drives a real `flint.physics.world.PhysicsWorld` inside `RollbackSession` via
    a zero-alloc flat POD state ring & direct `SnapshotReader` in-place restore (no `BlobReader`/
    `PhysicsWorld.deserialize` heap churn per rollback)."""
    var world: PhysicsWorld
    var player_body_ids: List[Int]
    var fixed_dt: Float32
    var snapshot_load_failed: Bool
    var snapshot_load_failures: Int
    var snapshot_load_error: String
    var flat_ring: List[PhysicsFlatStateSlot]
    var flat_restores_performed: Int

    def __init__(out self):
        """Lightweight standalone flat-ring adapter for driving an external ECS `PhysicsWorld` resource."""
        self.world = PhysicsWorld()
        self.world.settings.force_serial = True
        self.player_body_ids = List[Int]()
        self.fixed_dt = Float32(1.0 / 60.0)
        self.snapshot_load_failed = False
        self.snapshot_load_failures = 0
        self.snapshot_load_error = String("")
        self.flat_ring = List[PhysicsFlatStateSlot](capacity=ROLLBACK_SNAPSHOT_RING)
        for _ in range(ROLLBACK_SNAPSHOT_RING):
            self.flat_ring.append(PhysicsFlatStateSlot(16))
        self.flat_restores_performed = 0

    def __init__(
        out self,
        var world: PhysicsWorld,
        player_body_ids: List[Int],
        fixed_dt: Float32 = Float32(1.0 / 60.0),
    ):
        self.world = world^
        self.world.settings.force_serial = True
        var bcap = max(16, len(self.world.bodies))
        self.world.cache.entries.reserve(128)
        self.world.cache.touching_a.reserve(128)
        self.world.cache.touching_b.reserve(128)
        self.world.islands.label.reserve(bcap)
        self.world.islands.link_a.reserve(128)
        self.world.islands.link_b.reserve(128)
        self.world.islands.pending.reserve(bcap)
        self.world.graph.keys.reserve(128)
        self.world.graph.colours.reserve(128)
        self.player_body_ids = player_body_ids.copy()
        self.fixed_dt = fixed_dt
        self.snapshot_load_failed = False
        self.snapshot_load_failures = 0
        self.snapshot_load_error = String("")
        self.flat_ring = List[PhysicsFlatStateSlot](capacity=ROLLBACK_SNAPSHOT_RING)
        for _ in range(ROLLBACK_SNAPSHOT_RING):
            self.flat_ring.append(PhysicsFlatStateSlot(bcap))
        self.flat_restores_performed = 0

    @staticmethod
    def create_arena(
        num_peers: Int = 2,
        fixed_dt: Float32 = Float32(1.0 / 60.0),
    ) -> PhysicsRollbackAdapter:
        """Builds a walled rigid-body arena populated with player spheres and shared
        colliding dynamic boxes & spheres for deterministic multi-peer rollback."""
        var pw = PhysicsWorld(gravity=Float32(9.81))
        pw.settings.force_serial = True

        # Static arena floor + 4 containment walls
        _ = pw.add_box(
            Vec3(0.0, -0.5, 0.0),
            Vec3(18.0, 0.5, 18.0),
            mass=0.0,
            friction=0.65,
            restitution=0.35,
        )
        _ = pw.add_box(
            Vec3(14.0, 2.0, 0.0),
            Vec3(0.5, 2.5, 14.5),
            mass=0.0,
            friction=0.4,
            restitution=0.7,
        )
        _ = pw.add_box(
            Vec3(-14.0, 2.0, 0.0),
            Vec3(0.5, 2.5, 14.5),
            mass=0.0,
            friction=0.4,
            restitution=0.7,
        )
        _ = pw.add_box(
            Vec3(0.0, 2.0, 14.0),
            Vec3(14.5, 2.5, 0.5),
            mass=0.0,
            friction=0.4,
            restitution=0.7,
        )
        _ = pw.add_box(
            Vec3(0.0, 2.0, -14.0),
            Vec3(14.5, 2.5, 0.5),
            mass=0.0,
            friction=0.4,
            restitution=0.7,
        )

        # Player-controlled dynamic rigid-body spheres
        var pids = List[Int](capacity=max(1, num_peers))
        for p in range(max(1, num_peers)):
            var ang = Float32(p) * (
                Float32(6.2831853) / Float32(max(1, num_peers))
            )
            var slot = pw.add_sphere(
                Vec3(det_cos(ang) * 5.0, 1.0, det_sin(ang) * 5.0),
                radius=0.75,
                mass=2.0,
                friction=0.45,
                restitution=0.65,
            )
            pw.bodies[slot].linear_damping = 0.25
            pw.bodies[slot].angular_damping = 0.25
            pw.bodies[slot].can_sleep = False
            pids.append(pw.body_id(slot))

        # Shared dynamic colliding boxes & spheres in the center of the arena
        for b_idx in range(4):
            var bang = Float32(b_idx) * Float32(1.5707963) + Float32(0.4)
            var b_slot = pw.add_box(
                Vec3(
                    det_cos(bang) * 1.8,
                    0.65 + Float32(b_idx & 1) * 1.35,
                    det_sin(bang) * 1.8,
                ),
                Vec3(0.55, 0.55, 0.55),
                mass=1.4,
                rot=Quat.from_euler(0.0, bang, 0.0),
                friction=0.55,
                restitution=0.45,
            )
            pw.bodies[b_slot].linear_damping = 0.15
        var center_sphere = pw.add_sphere(
            Vec3(0.0, 2.6, 0.0),
            radius=0.65,
            mass=1.8,
            friction=0.4,
            restitution=0.7,
        )
        pw.bodies[center_sphere].linear_damping = 0.12

        return PhysicsRollbackAdapter(pw^, pids, fixed_dt=fixed_dt)

    def capture_flat_ring_from(mut self, tick: Int, pw: PhysicsWorld):
        """Captures an external `PhysicsWorld` dynamic state into pre-allocated `flat_ring[tick & 63]`
        with zero `BlobWriter` round-trips."""
        var s = tick & ROLLBACK_SNAPSHOT_MASK
        ref slot = self.flat_ring[s]
        var nb = len(pw.bodies)
        if nb > len(slot.bodies):
            slot.bodies.resize(nb, PhysicsFlatBodyState())
        slot.tick = tick
        slot.time_s = pw.time_s
        slot.body_count = nb
        for i in range(nb):
            ref b = pw.bodies[i]
            slot.bodies[i] = PhysicsFlatBodyState(
                b.pos, b.rot, b.linear_vel, b.angular_vel,
                b.force_accum, b.torque_accum,
                b.awake, b.sleep_ticks, b.in_water, b.water_volume_id, b.active,
            )
        slot.cache_next_id = pw.cache.next_id
        slot.cache_entries.clear()
        for i in range(len(pw.cache.entries)):
            slot.cache_entries.append(pw.cache.entries[i])
        slot.touching_a.clear()
        slot.touching_b.clear()
        for i in range(len(pw.cache.touching_a)):
            slot.touching_a.append(pw.cache.touching_a[i])
            slot.touching_b.append(pw.cache.touching_b[i])
        slot.island_labels.clear()
        for i in range(len(pw.islands.label)):
            slot.island_labels.append(pw.islands.label[i])
        slot.island_link_a.clear()
        slot.island_link_b.clear()
        for i in range(len(pw.islands.link_a)):
            slot.island_link_a.append(pw.islands.link_a[i])
            slot.island_link_b.append(pw.islands.link_b[i])
        slot.island_pending.clear()
        for i in range(len(pw.islands.pending)):
            slot.island_pending.append(pw.islands.pending[i])
        slot.island_splits = pw.islands.splits
        slot.island_merges = pw.islands.merges
        slot.graph_keys.clear()
        slot.graph_colours.clear()
        for i in range(len(pw.graph.keys)):
            slot.graph_keys.append(pw.graph.keys[i])
            slot.graph_colours.append(pw.graph.colours[i])
        slot.graph_overflow = pw.graph.overflow
        slot.graph_used = pw.graph.used

    def restore_flat_ring_into(mut self, tick: Int, mut pw: PhysicsWorld) -> Bool:
        """Restores an external `PhysicsWorld` in-place from `flat_ring[tick & 63]` with zero `BlobReader` allocs."""
        var s = tick & ROLLBACK_SNAPSHOT_MASK
        ref slot = self.flat_ring[s]
        if slot.tick != tick or slot.body_count != len(pw.bodies):
            return False
        pw.tick = tick
        pw.time_s = slot.time_s
        for i in range(slot.body_count):
            var fb = slot.bodies[i]
            pw.bodies[i].pos = fb.pos
            pw.bodies[i].rot = fb.rot
            pw.bodies[i].linear_vel = fb.linear_vel
            pw.bodies[i].angular_vel = fb.angular_vel
            pw.bodies[i].force_accum = fb.force_accum
            pw.bodies[i].torque_accum = fb.torque_accum
            pw.bodies[i].awake = fb.awake
            pw.bodies[i].sleep_ticks = fb.sleep_ticks
            pw.bodies[i].in_water = fb.in_water
            pw.bodies[i].water_volume_id = fb.water_volume_id
            pw.bodies[i].active = fb.active
        slot.restore_cache(pw.cache)
        pw.islands.label.clear()
        for i in range(len(slot.island_labels)):
            pw.islands.label.append(slot.island_labels[i])
        pw.islands.link_a.clear()
        pw.islands.link_b.clear()
        for i in range(len(slot.island_link_a)):
            pw.islands.link_a.append(slot.island_link_a[i])
            pw.islands.link_b.append(slot.island_link_b[i])
        pw.islands.pending.clear()
        for i in range(len(slot.island_pending)):
            pw.islands.pending.append(slot.island_pending[i])
        pw.islands.splits = slot.island_splits
        pw.islands.merges = slot.island_merges
        pw._island_index_dirty = True
        pw._bp_topology_dirty = True
        pw.graph.keys.clear()
        pw.graph.colours.clear()
        for i in range(len(slot.graph_keys)):
            pw.graph.keys.append(slot.graph_keys[i])
            pw.graph.colours.append(slot.graph_colours[i])
        pw.graph.overflow = slot.graph_overflow
        pw.graph.used = slot.graph_used
        pw.events.clear()
        pw.trigger_events.clear()
        pw.settings.force_serial = True
        self.flat_restores_performed += 1
        return True

    def capture_flat_ring(mut self, tick: Int):
        """Captures `self.world` dynamic state into pre-allocated `flat_ring[tick & 63]` with zero heap allocs."""
        var s = tick & ROLLBACK_SNAPSHOT_MASK
        ref slot = self.flat_ring[s]
        var nb = len(self.world.bodies)
        if nb > len(slot.bodies):
            slot.bodies.resize(nb, PhysicsFlatBodyState())
        slot.tick = tick
        slot.time_s = self.world.time_s
        slot.body_count = nb
        for i in range(nb):
            ref b = self.world.bodies[i]
            slot.bodies[i] = PhysicsFlatBodyState(
                b.pos, b.rot, b.linear_vel, b.angular_vel,
                b.force_accum, b.torque_accum,
                b.awake, b.sleep_ticks, b.in_water, b.water_volume_id, b.active,
            )
        slot.cache_next_id = self.world.cache.next_id
        slot.cache_entries.clear()
        for i in range(len(self.world.cache.entries)):
            slot.cache_entries.append(self.world.cache.entries[i])
        slot.touching_a.clear()
        slot.touching_b.clear()
        for i in range(len(self.world.cache.touching_a)):
            slot.touching_a.append(self.world.cache.touching_a[i])
            slot.touching_b.append(self.world.cache.touching_b[i])
        slot.island_labels.clear()
        for i in range(len(self.world.islands.label)):
            slot.island_labels.append(self.world.islands.label[i])
        slot.island_link_a.clear()
        slot.island_link_b.clear()
        for i in range(len(self.world.islands.link_a)):
            slot.island_link_a.append(self.world.islands.link_a[i])
            slot.island_link_b.append(self.world.islands.link_b[i])
        slot.island_pending.clear()
        for i in range(len(self.world.islands.pending)):
            slot.island_pending.append(self.world.islands.pending[i])
        slot.island_splits = self.world.islands.splits
        slot.island_merges = self.world.islands.merges
        slot.graph_keys.clear()
        slot.graph_colours.clear()
        for i in range(len(self.world.graph.keys)):
            slot.graph_keys.append(self.world.graph.keys[i])
            slot.graph_colours.append(self.world.graph.colours[i])
        slot.graph_overflow = self.world.graph.overflow
        slot.graph_used = self.world.graph.used

    def restore_flat_ring(mut self, tick: Int) -> Bool:
        """Restores `self.world` in-place from `flat_ring[tick & 63]` with zero heap allocations."""
        var s = tick & ROLLBACK_SNAPSHOT_MASK
        ref slot = self.flat_ring[s]
        if slot.tick != tick or slot.body_count != len(self.world.bodies):
            return False
        self.world.tick = tick
        self.world.time_s = slot.time_s
        for i in range(slot.body_count):
            var fb = slot.bodies[i]
            self.world.bodies[i].pos = fb.pos
            self.world.bodies[i].rot = fb.rot
            self.world.bodies[i].linear_vel = fb.linear_vel
            self.world.bodies[i].angular_vel = fb.angular_vel
            self.world.bodies[i].force_accum = fb.force_accum
            self.world.bodies[i].torque_accum = fb.torque_accum
            self.world.bodies[i].awake = fb.awake
            self.world.bodies[i].sleep_ticks = fb.sleep_ticks
            self.world.bodies[i].in_water = fb.in_water
            self.world.bodies[i].water_volume_id = fb.water_volume_id
            self.world.bodies[i].active = fb.active
        slot.restore_cache(self.world.cache)
        self.world.islands.label.clear()
        for i in range(len(slot.island_labels)):
            self.world.islands.label.append(slot.island_labels[i])
        self.world.islands.link_a.clear()
        self.world.islands.link_b.clear()
        for i in range(len(slot.island_link_a)):
            self.world.islands.link_a.append(slot.island_link_a[i])
            self.world.islands.link_b.append(slot.island_link_b[i])
        self.world.islands.pending.clear()
        for i in range(len(slot.island_pending)):
            self.world.islands.pending.append(slot.island_pending[i])
        self.world.islands.splits = slot.island_splits
        self.world.islands.merges = slot.island_merges
        self.world._island_index_dirty = True
        self.world._bp_topology_dirty = True
        self.world.graph.keys.clear()
        self.world.graph.colours.clear()
        for i in range(len(slot.graph_keys)):
            self.world.graph.keys.append(slot.graph_keys[i])
            self.world.graph.colours.append(slot.graph_colours[i])
        self.world.graph.overflow = slot.graph_overflow
        self.world.graph.used = slot.graph_used
        self.world.events.clear()
        self.world.trigger_events.clear()
        self.world.settings.force_serial = True
        self.flat_restores_performed += 1
        return True

    def _hash_flat_ring_slot(self, tick: Int) -> UInt64:
        var s = tick & ROLLBACK_SNAPSHOT_MASK
        ref slot = self.flat_ring[s]
        var h = mix64(UInt64(slot.tick) ^ (UInt64(slot.body_count) << UInt64(32)))
        h = mix64(h ^ UInt64(f32_bits(slot.time_s)))
        for i in range(slot.body_count):
            var fb = slot.bodies[i]
            h = mix64(h ^ (UInt64(f32_bits(fb.pos.x)) | (UInt64(f32_bits(fb.pos.y)) << UInt64(32))))
            h = mix64(h ^ (UInt64(f32_bits(fb.pos.z)) | (UInt64(f32_bits(fb.rot.x)) << UInt64(32))))
            h = mix64(h ^ (UInt64(f32_bits(fb.rot.y)) | (UInt64(f32_bits(fb.rot.z)) << UInt64(32))))
            h = mix64(h ^ (UInt64(f32_bits(fb.rot.w)) | (UInt64(f32_bits(fb.linear_vel.x)) << UInt64(32))))
            h = mix64(h ^ (UInt64(f32_bits(fb.linear_vel.y)) | (UInt64(f32_bits(fb.linear_vel.z)) << UInt64(32))))
            h = mix64(h ^ (UInt64(f32_bits(fb.angular_vel.x)) | (UInt64(f32_bits(fb.angular_vel.y)) << UInt64(32))))
            h = mix64(h ^ (UInt64(f32_bits(fb.angular_vel.z)) | (UInt64(fb.sleep_ticks) << UInt64(32))))
            var fl = (1 if fb.awake else 0) | (2 if fb.active else 0) | (4 if fb.in_water else 0)
            h = mix64(h ^ UInt64(fl))
        h = mix64(h ^ UInt64(slot.cache_next_id) ^ (UInt64(len(slot.cache_entries)) << UInt64(32)))
        return h if h != 0 else UInt64(1)

    def save_flat_snapshot(mut self, tick: Int) -> Tuple[Bool, UInt64]:
        """Captures `self.world` directly into `self.flat_ring[tick & 63]` bypassing `BlobWriter` (`#092`)."""
        self.capture_flat_ring(tick)
        return (True, self._hash_flat_ring_slot(tick))

    def load_flat_snapshot(mut self, tick: Int) -> Bool:
        """Restores `self.world` directly from `self.flat_ring[tick & 63]` with zero allocations (`#092`)."""
        return self.restore_flat_ring(tick)

    def save_snapshot(self, mut writer: BlobWriter):
        """Writes zero-alloc flat POD physics state directly into `writer` (reusing ring capacity)."""
        writer.u32(_PHYS_FLAT_SNAP_MAGIC)
        writer.integer(self.world.tick)
        writer.f32(self.world.time_s)
        var nb = len(self.world.bodies)
        writer.integer(nb)
        for i in range(nb):
            ref b = self.world.bodies[i]
            writer.vec3(b.pos)
            writer.quat(b.rot)
            writer.vec3(b.linear_vel)
            writer.vec3(b.angular_vel)
            writer.vec3(b.force_accum)
            writer.vec3(b.torque_accum)
            writer.boolean(b.awake)
            writer.integer(b.sleep_ticks)
            writer.boolean(b.in_water)
            writer.integer(b.water_volume_id)
            writer.boolean(b.active)
        writer.integer(self.world.cache.next_id)
        var nc = len(self.world.cache.entries)
        writer.integer(nc)
        for i in range(nc):
            ref c = self.world.cache.entries[i]
            writer.integer(c.a)
            writer.integer(c.b)
            writer.integer(c.feature)
            writer.integer(c.id)
            writer.integer(c.ticks)
            writer.vec3(c.normal)
            writer.vec3(c.anchor)
            writer.f32(c.impulse)
            writer.vec3(c.tangent)
            writer.boolean(c.seen)
        var nt = len(self.world.cache.touching_a)
        writer.integer(nt)
        for i in range(nt):
            writer.integer(self.world.cache.touching_a[i])
            writer.integer(self.world.cache.touching_b[i])
        var nl = len(self.world.islands.label)
        writer.integer(nl)
        for i in range(nl):
            writer.integer(self.world.islands.label[i])
        var nlk = len(self.world.islands.link_a)
        writer.integer(nlk)
        for i in range(nlk):
            writer.integer(self.world.islands.link_a[i])
            writer.integer(self.world.islands.link_b[i])
        var np = len(self.world.islands.pending)
        writer.integer(np)
        for i in range(np):
            writer.integer(self.world.islands.pending[i])
        writer.integer(self.world.islands.splits)
        writer.integer(self.world.islands.merges)
        var ng = len(self.world.graph.keys)
        writer.integer(ng)
        for i in range(ng):
            writer.integer(self.world.graph.keys[i])
            writer.integer(self.world.graph.colours[i])
        writer.integer(self.world.graph.overflow)
        writer.integer(self.world.graph.used)

    def load_snapshot(mut self, addr: Int, length: Int):
        """Restores `PhysicsWorld` directly from `(addr, length)` via zero-alloc `SnapshotReader`
        (eliminating per-rollback `BlobReader` / `List[UInt8]` / `PhysicsWorld.deserialize` heap allocs)."""
        if addr == 0 or length < 24:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("empty or truncated snapshot buffer")
            return
        var r = SnapshotReader(addr, length)
        var magic = r.u32()
        if r.failed or magic != _PHYS_FLAT_SNAP_MAGIC:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("invalid flat physics snapshot magic")
            return
        var w_tick = r.integer()
        var w_time = r.f32()
        var nb = r.integer()
        if r.failed or nb != len(self.world.bodies):
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("flat physics snapshot body count mismatch")
            return
        # Save into pre-allocated flat ring slot for atomic validation before committing
        var s = max(0, w_tick) & ROLLBACK_SNAPSHOT_MASK
        ref slot = self.flat_ring[s]
        if nb > len(slot.bodies):
            slot.bodies.resize(nb, PhysicsFlatBodyState())
        slot.tick = w_tick
        slot.time_s = w_time
        slot.body_count = nb
        for i in range(nb):
            var pos = r.vec3()
            var rot = r.quat()
            var lv = r.vec3()
            var av = r.vec3()
            var fa = r.vec3()
            var ta = r.vec3()
            var awk = r.boolean()
            var slp = r.integer()
            var inw = r.boolean()
            var wvid = r.integer()
            var act = r.boolean()
            if r.failed:
                self.snapshot_load_failed = True
                self.snapshot_load_failures += 1
                self.snapshot_load_error = String("truncated flat physics body payload")
                return
            slot.bodies[i] = PhysicsFlatBodyState(
                pos, rot, lv, av, fa, ta, awk, slp, inw, wvid, act
            )
        slot.cache_next_id = r.integer()
        var nc = r.integer()
        if r.failed or nc < 0 or nc > 65536:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("invalid flat physics cache count")
            return
        slot.cache_entries.clear()
        for _ in range(nc):
            var ca = r.integer()
            var cb = r.integer()
            var cf = r.integer()
            var cid = r.integer()
            var ct = r.integer()
            var cn = r.vec3()
            var can = r.vec3()
            var cimp = r.f32()
            var ctan = r.vec3()
            var cseen = r.boolean()
            if r.failed:
                self.snapshot_load_failed = True
                self.snapshot_load_failures += 1
                self.snapshot_load_error = String("truncated flat physics cache payload")
                return
            var cc = CachedContact(ca, cb, cf, cid, cn, can, cimp)
            cc.ticks = ct
            cc.tangent = ctan
            cc.seen = cseen
            slot.cache_entries.append(cc)
        var nt = r.integer()
        if r.failed or nt < 0 or nt > 65536:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("invalid flat physics touching count")
            return
        slot.touching_a.clear()
        slot.touching_b.clear()
        for _ in range(nt):
            slot.touching_a.append(r.integer())
            slot.touching_b.append(r.integer())
        var nl = r.integer()
        if r.failed or nl < 0 or nl > 65536:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("invalid flat physics island labels")
            return
        slot.island_labels.clear()
        for _ in range(nl):
            slot.island_labels.append(r.integer())
        var nlk = r.integer()
        if r.failed or nlk < 0 or nlk > 65536:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("invalid flat physics island links")
            return
        slot.island_link_a.clear()
        slot.island_link_b.clear()
        for _ in range(nlk):
            slot.island_link_a.append(r.integer())
            slot.island_link_b.append(r.integer())
        var np = r.integer()
        if r.failed or np < 0 or np > 65536:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("invalid flat physics island pending")
            return
        slot.island_pending.clear()
        for _ in range(np):
            slot.island_pending.append(r.integer())
        slot.island_splits = r.integer()
        slot.island_merges = r.integer()
        var ng = r.integer()
        if r.failed or ng < 0 or ng > 65536:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("invalid flat physics graph count")
            return
        slot.graph_keys.clear()
        slot.graph_colours.clear()
        for _ in range(ng):
            slot.graph_keys.append(r.integer())
            slot.graph_colours.append(r.integer())
        slot.graph_overflow = r.integer()
        slot.graph_used = r.integer()
        if r.failed:
            self.snapshot_load_failed = True
            self.snapshot_load_failures += 1
            self.snapshot_load_error = String("truncated flat physics tail")
            return
        _ = self.restore_flat_ring(w_tick)
        self.snapshot_load_failed = False
        self.snapshot_load_error = String("")

    def step_rollback_tick(
        mut self, inputs_addr: Int, peer_count: Int, tick: Int
    ):
        _ = tick
        var in_ptr = Pointer[PhysicsRollbackInput, ImmutAnyOrigin](
            unsafe_from_address=inputs_addr
        )
        var n_players = min(peer_count, len(self.player_body_ids))
        for p in range(n_players):
            var slot = self.world.find_slot_by_id(self.player_body_ids[p])
            if slot < 0:
                continue
            var cmd = in_ptr[unsafe_offset=p]
            var imp = (
                Vec3(cmd.impulse_x, cmd.impulse_y, cmd.impulse_z)
                * self.fixed_dt
            )
            if (cmd.action_bits & 1) != 0:
                imp = imp + Vec3(
                    cmd.impulse_x * Float32(0.14),
                    Float32(2.2),
                    cmd.impulse_z * Float32(0.14),
                )
            if imp.length_squared() > Float32(0.0):
                self.world.apply_impulse(slot, imp)
            if abs(cmd.torque_yaw) > Float32(1.0e-4):
                var wp = self.world.bodies[slot].pos + Vec3(0.0, 0.0, 0.5)
                self.world.apply_impulse_at(
                    slot,
                    Vec3(cmd.torque_yaw * self.fixed_dt, 0.0, 0.0),
                    wp,
                )

        self.world.step(self.fixed_dt)


# ============================================================================
# v6 Zero-Alloc `EcsRollbackArena`, `ResyncSnapshot` & `ClockPacer`
# ============================================================================

comptime RESYNC_SNAPSHOT_MAGIC: UInt32 = 0x53524C46  # "FLRS"
comptime RESYNC_SNAPSHOT_VERSION: UInt32 = 1


@fieldwise_init
struct EcsRollbackEntitySlot(Copyable, ImplicitlyCopyable, Movable):
    """Flat POD per-entity ECS transform + physics + combat rollback snapshot slot."""
    var entity_id: Int
    var pos: Vec3
    var vel: Vec3
    var rot: Quat
    var ang_vel: Vec3
    var hp: Float32
    var poise: Float32
    var team: Int
    var state_flags: UInt32
    var active: Bool

    def __init__(out self):
        self.entity_id = -1
        self.pos = Vec3()
        self.vel = Vec3()
        self.rot = Quat.identity()
        self.ang_vel = Vec3()
        self.hp = Float32(100.0)
        self.poise = Float32(50.0)
        self.team = 0
        self.state_flags = 0
        self.active = False

    def hash64(self) -> UInt64:
        var h = mix64(UInt64(self.entity_id) ^ (UInt64(1 if self.active else 0) << 63))
        h = hash_canonical_f32(normalize_zero_f32(self.pos.x), h)
        h = hash_canonical_f32(normalize_zero_f32(self.pos.y), h)
        h = hash_canonical_f32(normalize_zero_f32(self.pos.z), h)
        h = hash_canonical_f32(normalize_zero_f32(self.vel.x), h)
        h = hash_canonical_f32(normalize_zero_f32(self.vel.y), h)
        h = hash_canonical_f32(normalize_zero_f32(self.vel.z), h)
        h = hash_canonical_f32(normalize_zero_f32(self.rot.x), h)
        h = hash_canonical_f32(normalize_zero_f32(self.rot.y), h)
        h = hash_canonical_f32(normalize_zero_f32(self.rot.z), h)
        h = hash_canonical_f32(normalize_zero_f32(self.rot.w), h)
        h = hash_canonical_f32(normalize_zero_f32(self.ang_vel.x), h)
        h = hash_canonical_f32(normalize_zero_f32(self.ang_vel.y), h)
        h = hash_canonical_f32(normalize_zero_f32(self.ang_vel.z), h)
        h = hash_canonical_f32(normalize_zero_f32(self.hp), h)
        h = hash_canonical_f32(normalize_zero_f32(self.poise), h)
        h = mix64(h ^ (UInt64(self.state_flags) | (UInt64(self.team) << 32)))
        return h


struct ResyncSnapshot(Copyable, Movable):
    """Authoritative full-state snapshot transmitted to recover from a rollback checksum desync."""
    var tick: Int
    var state_hash: UInt64
    var entities: List[EcsRollbackEntitySlot]
    var raw_payload: List[UInt8]

    def __init__(out self, tick: Int = -1, state_hash: UInt64 = 0):
        self.tick = tick
        self.state_hash = state_hash
        self.entities = List[EcsRollbackEntitySlot]()
        self.raw_payload = List[UInt8]()

    def encode_bytes(self) -> List[UInt8]:
        var w = BlobWriter()
        w.u32(RESYNC_SNAPSHOT_MAGIC)
        w.u32(RESYNC_SNAPSHOT_VERSION)
        w.u64(UInt64(self.tick))
        w.u64(self.state_hash)
        w.u32(UInt32(len(self.entities)))
        for i in range(len(self.entities)):
            var e = self.entities[i]
            w.u64(UInt64(e.entity_id))
            w.f32(e.pos.x)
            w.f32(e.pos.y)
            w.f32(e.pos.z)
            w.f32(e.vel.x)
            w.f32(e.vel.y)
            w.f32(e.vel.z)
            w.f32(e.rot.x)
            w.f32(e.rot.y)
            w.f32(e.rot.z)
            w.f32(e.rot.w)
            w.f32(e.ang_vel.x)
            w.f32(e.ang_vel.y)
            w.f32(e.ang_vel.z)
            w.f32(e.hp)
            w.f32(e.poise)
            w.u32(UInt32(e.team))
            w.u32(e.state_flags)
            w.u8(UInt8(1 if e.active else 0))
        w.u32(UInt32(len(self.raw_payload)))
        for i in range(len(self.raw_payload)):
            w.u8(self.raw_payload[i])
        return w.data.copy()

    @staticmethod
    def decode_bytes(data: List[UInt8]) -> Tuple[Bool, Self]:
        var out = Self()
        if len(data) < 32:
            return (False, out^)
        var r = SnapshotReader(Int(data.unsafe_ptr()), len(data))
        var magic = r.u32()
        var ver = r.u32()
        if magic != RESYNC_SNAPSHOT_MAGIC or ver != RESYNC_SNAPSHOT_VERSION:
            return (False, out^)
        out.tick = r.integer()
        out.state_hash = r.u64()
        var ent_n = Int(r.u32())
        if r.failed or ent_n < 0 or ent_n > 65536:
            return (False, out^)
        out.entities.reserve(ent_n)
        for _ in range(ent_n):
            var e = EcsRollbackEntitySlot()
            e.entity_id = r.integer()
            e.pos = r.vec3()
            e.vel = r.vec3()
            e.rot = r.quat()
            e.ang_vel = r.vec3()
            e.hp = r.f32()
            e.poise = r.f32()
            e.team = Int(r.u32())
            e.state_flags = r.u32()
            e.active = r.boolean()
            if r.failed:
                return (False, out^)
            out.entities.append(e)
        var raw_n = Int(r.u32())
        if r.failed or raw_n < 0 or r.offset + raw_n > r.length:
            return (False, out^)
        out.raw_payload.reserve(raw_n)
        for _ in range(raw_n):
            out.raw_payload.append(r.u8())
        _ = len(data)
        return (not r.failed, out^)


@fieldwise_init
struct EcsColumnSpanBinding(Copyable, ImplicitlyCopyable, Movable):
    """Bound POD `ecs.World` archetype chunk `SimdColumn` span mirrored directly into `EcsRollbackArena`."""
    var arch_idx: Int
    var chunk_idx: Int
    var col_idx: Int
    var comp_type_id: Int
    var byte_offset_in_slot: Int
    var byte_len: Int
    var row_count: Int

    def __init__(out self):
        self.arch_idx = -1
        self.chunk_idx = -1
        self.col_idx = -1
        self.comp_type_id = -1
        self.byte_offset_in_slot = 0
        self.byte_len = 0
        self.row_count = 0


struct _ChunkSnapshotMeta(Copyable, Movable):
    var arch_idx: Int
    var chunk_idx: Int
    var row_count: Int
    var entities: List[Entity]

    def __init__(
        out self,
        arch_idx: Int = 0,
        chunk_idx: Int = 0,
        row_count: Int = 0,
        var entities: List[Entity] = List[Entity](),
    ):
        self.arch_idx = arch_idx
        self.chunk_idx = chunk_idx
        self.row_count = row_count
        self.entities = entities^

    def __init__(out self, *, copy: Self):
        self.arch_idx = copy.arch_idx
        self.chunk_idx = copy.chunk_idx
        self.row_count = copy.row_count
        self.entities = copy.entities.copy()


struct _CustomBinColSnapshot(Copyable, Movable):
    var arch_idx: Int
    var chunk_idx: Int
    var col_idx: Int
    var comp_type_id: Int
    var row_count: Int
    var payload: List[UInt8]

    def __init__(
        out self,
        arch_idx: Int = 0,
        chunk_idx: Int = 0,
        col_idx: Int = 0,
        comp_type_id: Int = 0,
        row_count: Int = 0,
        var payload: List[UInt8] = List[UInt8](),
    ):
        self.arch_idx = arch_idx
        self.chunk_idx = chunk_idx
        self.col_idx = col_idx
        self.comp_type_id = comp_type_id
        self.row_count = row_count
        self.payload = payload^

    def __init__(out self, *, copy: Self):
        self.arch_idx = copy.arch_idx
        self.chunk_idx = copy.chunk_idx
        self.col_idx = copy.col_idx
        self.comp_type_id = copy.comp_type_id
        self.row_count = copy.row_count
        self.payload = copy.payload.copy()


struct _SparseSetSnapshot(Copyable, Movable):
    """Reusable per-slot snapshot of one `World.sparse_sets` entry (`#092`)."""
    var sparse_idx: Int
    var comp_type_id: Int
    var elem_size: Int
    var dense_count: Int
    var dense_entities: List[Entity]
    var changed_ticks: List[UInt32]
    var raw_data_offset: Int
    var raw_data_len: Int
    var custom_bin_payload: List[UInt8]

    def __init__(out self):
        self.sparse_idx = 0
        self.comp_type_id = -1
        self.elem_size = 0
        self.dense_count = 0
        self.dense_entities = List[Entity]()
        self.changed_ticks = List[UInt32]()
        self.raw_data_offset = 0
        self.raw_data_len = 0
        self.custom_bin_payload = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.sparse_idx = copy.sparse_idx
        self.comp_type_id = copy.comp_type_id
        self.elem_size = copy.elem_size
        self.dense_count = copy.dense_count
        self.dense_entities = copy.dense_entities.copy()
        self.changed_ticks = copy.changed_ticks.copy()
        self.raw_data_offset = copy.raw_data_offset
        self.raw_data_len = copy.raw_data_len
        self.custom_bin_payload = copy.custom_bin_payload.copy()


struct _WorldSlotTopology(Copyable, Movable):
    """Reusable pre-allocated per-ring-slot snapshot of `World` entity slots, free list,
    chunk row counts, `has_custom_bin` columns, and `World.sparse_sets` (`#092`)."""
    var valid: Bool
    var entities: List[EntityRecord]
    var free_indices: List[UInt32]
    var live_entities: Int
    var chunks: List[_ChunkSnapshotMeta]
    var chunk_count: Int
    var custom_bins: List[_CustomBinColSnapshot]
    var custom_bin_count: Int
    var sparse_sets: List[_SparseSetSnapshot]
    var sparse_set_count: Int
    var rel_edges: List[RelationEdge]

    def __init__(out self):
        self.valid = False
        self.entities = List[EntityRecord]()
        self.free_indices = List[UInt32]()
        self.live_entities = 0
        self.chunks = List[_ChunkSnapshotMeta]()
        self.chunk_count = 0
        self.custom_bins = List[_CustomBinColSnapshot]()
        self.custom_bin_count = 0
        self.sparse_sets = List[_SparseSetSnapshot]()
        self.sparse_set_count = 0
        self.rel_edges = List[RelationEdge]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.entities = copy.entities.copy()
        self.free_indices = copy.free_indices.copy()
        self.live_entities = copy.live_entities
        self.chunks = copy.chunks.copy()
        self.chunk_count = copy.chunk_count
        self.custom_bins = copy.custom_bins.copy()
        self.custom_bin_count = copy.custom_bin_count
        self.sparse_sets = copy.sparse_sets.copy()
        self.sparse_set_count = copy.sparse_set_count
        self.rel_edges = copy.rel_edges.copy()


struct EcsRollbackArena(Movable):
    """Pre-allocated zero-heap-allocation-per-tick ring of flat ECS transform/physics/combat snapshots
    and direct `ecs.World` archetype `SimdColumn` spans (plus entity slots, chunk row counts,
    `has_custom_bin` columns & `World.sparse_sets`) with automatic checksum verification and
    authoritative `ResyncSnapshot` recovery."""
    var ring_capacity: Int
    var max_entities: Int
    var raw_slot_capacity: Int
    var slot_ticks: List[Int]
    var slot_entity_counts: List[Int]
    var slot_raw_lengths: List[Int]
    var slot_hashes: List[UInt64]
    var entities_flat: List[EcsRollbackEntitySlot]
    var raw_flat: List[UInt8]
    var column_bindings: List[EcsColumnSpanBinding]
    var slot_bindings: List[List[EcsColumnSpanBinding]]
    var slot_topologies: List[_WorldSlotTopology]
    var _scratch_prev_counts: List[Int]
    var _scratch_blob: BlobWriter
    var _scratch_reader: BlobReader
    var bound_column_bytes: Int
    var bound_archetype_count: Int
    var bound_total_chunks: Int
    var bound_total_rows: Int
    var rebind_count: Int
    var heap_allocs_per_tick: Int
    var captures_performed: Int
    var restores_performed: Int
    var desync_detected: Bool
    var desync_tick: Int
    var desync_count: Int
    var resyncs_applied: Int

    def __init__(
        out self,
        ring_capacity: Int = ROLLBACK_SNAPSHOT_RING,
        max_entities: Int = 128,
        raw_slot_capacity: Int = 4096,
    ):
        self.ring_capacity = max(2, ring_capacity)
        self.max_entities = max(1, max_entities)
        self.raw_slot_capacity = max(64, raw_slot_capacity)
        self.slot_ticks = List[Int](length=self.ring_capacity, fill=-1)
        self.slot_entity_counts = List[Int](length=self.ring_capacity, fill=0)
        self.slot_raw_lengths = List[Int](length=self.ring_capacity, fill=0)
        self.slot_hashes = List[UInt64](length=self.ring_capacity, fill=UInt64(0))
        # Reserve both rings up front, but do not touch every page for a
        # world that supplies its own flat snapshots. A slot is readable
        # only after capture publishes its tick and live lengths.
        self.entities_flat = List[EcsRollbackEntitySlot](capacity=self.ring_capacity * self.max_entities)
        self.raw_flat = List[UInt8](capacity=self.ring_capacity * self.raw_slot_capacity)
        self.column_bindings = List[EcsColumnSpanBinding]()
        self.slot_bindings = List[List[EcsColumnSpanBinding]](capacity=self.ring_capacity)
        self.slot_topologies = List[_WorldSlotTopology](capacity=self.ring_capacity)
        for _ in range(self.ring_capacity):
            self.slot_bindings.append(List[EcsColumnSpanBinding]())
            self.slot_topologies.append(_WorldSlotTopology())
        self._scratch_prev_counts = List[Int](capacity=64)
        self._scratch_blob = BlobWriter()
        self._scratch_reader = BlobReader(List[UInt8]())
        self.bound_column_bytes = 0
        self.bound_archetype_count = -1
        self.bound_total_chunks = -1
        self.bound_total_rows = -1
        self.rebind_count = 0
        self.heap_allocs_per_tick = 0
        self.captures_performed = 0
        self.restores_performed = 0
        self.desync_detected = False
        self.desync_tick = -1
        self.desync_count = 0
        self.resyncs_applied = 0

    @staticmethod
    def _world_layout_counts(world: World) -> Tuple[Int, Int, Int]:
        var n_arch = len(world.archetypes)
        var n_chunks = 0
        var n_rows = 0
        for ai in range(n_arch):
            ref arch = world.archetypes[ai]
            n_chunks += len(arch.chunks)
            for chi in range(len(arch.chunks)):
                n_rows += arch.chunks[chi].count
        return (n_arch, n_chunks, n_rows)

    def bind_world_columns(mut self, world: World) -> Int:
        """Binds directly to all POD `ecs.World` archetype chunk `SimdColumn` spans and pre-sizes
        `raw_flat` once during setup (or automatically when archetype/chunk layout changes)."""
        self.column_bindings.clear()
        var layout = Self._world_layout_counts(world)
        var offset = 0
        for ai in range(len(world.archetypes)):
            ref arch = world.archetypes[ai]
            for chi in range(len(arch.chunks)):
                ref chunk = arch.chunks[chi]
                if chunk.count <= 0 or chunk.slab_ptr == 0:
                    continue
                for ci in range(len(arch.comp_type_ids)):
                    var tid = arch.comp_type_ids[ci]
                    ref info = world.components[tid]
                    if info.byte_size <= 0 or info.has_custom_bin or not info.is_trivial_pod:
                        continue
                    var blen = chunk.count * info.byte_size
                    self.column_bindings.append(
                        EcsColumnSpanBinding(ai, chi, ci, tid, offset, blen, chunk.count)
                    )
                    offset += blen
        self.bound_column_bytes = offset
        self.bound_archetype_count = layout[0]
        self.bound_total_chunks = layout[1]
        self.bound_total_rows = layout[2]
        self.rebind_count += 1
        if offset > 0:
            self.ensure_raw_capacity(offset)
        return offset

    def save_flat_snapshot(mut self, tick: Int, world: World) -> UInt64:
        """Zero-copy steady-state flat snapshot of `ecs.World` archetype `SimdColumn` spans,
        entity slots, chunk row counts, `has_custom_bin` columns, and `World.sparse_sets`,
        reusing pre-allocated per-slot topology buffers (`#092`)."""
        var allocs_this_tick = 0
        var layout = Self._world_layout_counts(world)
        if (
            len(self.column_bindings) == 0
            or layout[0] != self.bound_archetype_count
            or layout[1] != self.bound_total_chunks
            or layout[2] != self.bound_total_rows
        ):
            var prev_cap = self.raw_slot_capacity
            _ = self.bind_world_columns(world)
            if self.raw_slot_capacity != prev_cap:
                allocs_this_tick += 1

        # Pre-compute POD sparse-set byte footprint so `raw_flat` grows at most once on warmup
        var sparse_pod_bytes = 0
        for si in range(len(world.sparse_sets)):
            ref ss = world.sparse_sets[si]
            var n_dense = len(ss.dense_entities)
            if (
                n_dense > 0
                and ss.elem_size > 0
                and ss.data_ptr != 0
                and ss.type_id >= 0
                and ss.type_id < len(world.components)
            ):
                ref sinfo = world.components[ss.type_id]
                if sinfo.is_trivial_pod and not sinfo.has_custom_bin:
                    sparse_pod_bytes += n_dense * ss.elem_size
        var required_raw = self.bound_column_bytes + sparse_pod_bytes
        if required_raw > self.raw_slot_capacity:
            self.ensure_raw_capacity(required_raw)
            allocs_this_tick += 1

        var slot = self._slot_index(tick)
        var raw_base = slot * self.raw_slot_capacity
        if required_raw > 0 and len(self.raw_flat) < raw_base + required_raw:
            self.raw_flat.resize(raw_base + required_raw, UInt8(0))
        var h = mix64(
            UInt64(tick)
            ^ UInt64(len(self.column_bindings))
            ^ (UInt64(world.live_entities) << UInt64(16))
            ^ (UInt64(len(world.sparse_sets)) << UInt64(32))
        )
        var total = 0

        # Reuse `slot_bindings[slot]` capacity in place
        ref sb = self.slot_bindings[slot]
        if sb.capacity() < len(self.column_bindings):
            allocs_this_tick += 1
        sb.clear()
        for bi in range(len(self.column_bindings)):
            var bd = self.column_bindings[bi]
            sb.append(bd)
            if bd.arch_idx < 0 or bd.arch_idx >= len(world.archetypes):
                continue
            ref arch = world.archetypes[bd.arch_idx]
            if bd.chunk_idx < 0 or bd.chunk_idx >= len(arch.chunks):
                continue
            ref chunk = arch.chunks[bd.chunk_idx]
            var col_ptr = chunk.column_ptr(bd.col_idx)
            var copy_len = min(bd.byte_len, chunk.count * chunk.col_elem_sizes[bd.col_idx])
            if col_ptr == 0 or copy_len <= 0 or bd.byte_offset_in_slot + copy_len > self.raw_slot_capacity:
                continue
            _ = external_call["memcpy", Int](
                Int(self.raw_flat.unsafe_ptr()) + raw_base + bd.byte_offset_in_slot,
                col_ptr,
                copy_len,
            )
            for k in range(copy_len):
                h = mix64(
                    h
                    ^ (
                        UInt64(self.raw_flat[raw_base + bd.byte_offset_in_slot + k])
                        + UInt64(bd.byte_offset_in_slot + k)
                    )
                )
            total = max(total, bd.byte_offset_in_slot + copy_len)

        # Reuse per-slot `_WorldSlotTopology` buffers in place (zero steady-state heap allocs!)
        ref topo = self.slot_topologies[slot]
        topo.valid = True
        topo.live_entities = world.live_entities

        if topo.entities.capacity() < len(world.entities):
            allocs_this_tick += 1
        topo.entities.clear()
        for ei in range(len(world.entities)):
            topo.entities.append(world.entities[ei].copy())

        if topo.free_indices.capacity() < len(world.free_indices):
            allocs_this_tick += 1
        topo.free_indices.clear()
        for fi in range(len(world.free_indices)):
            topo.free_indices.append(world.free_indices[fi])

        var chunk_idx_out = 0
        var cbin_idx_out = 0
        for ai in range(len(world.archetypes)):
            ref arch = world.archetypes[ai]
            for chi in range(len(arch.chunks)):
                ref chunk = arch.chunks[chi]
                if chunk_idx_out >= len(topo.chunks):
                    topo.chunks.append(_ChunkSnapshotMeta(ai, chi, chunk.count))
                    allocs_this_tick += 1
                ref cm = topo.chunks[chunk_idx_out]
                cm.arch_idx = ai
                cm.chunk_idx = chi
                cm.row_count = chunk.count
                if cm.entities.capacity() < len(chunk.entities):
                    allocs_this_tick += 1
                cm.entities.clear()
                for cei in range(len(chunk.entities)):
                    cm.entities.append(chunk.entities[cei])
                chunk_idx_out += 1
                h = mix64(h ^ UInt64(ai * 997 + chi * 31 + chunk.count))
                if chunk.count <= 0 or chunk.slab_ptr == 0:
                    continue
                for ci in range(len(arch.comp_type_ids)):
                    var tid = arch.comp_type_ids[ci]
                    ref info = world.components[tid]
                    if not info.has_custom_bin or info.byte_size <= 0:
                        continue
                    var col_ptr = chunk.column_ptr(ci)
                    if col_ptr == 0:
                        continue
                    self._scratch_blob.data.clear()
                    var w_addr = Int(Pointer(to=self._scratch_blob))
                    for row in range(chunk.count):
                        info.write_custom_bin(col_ptr + row * info.byte_size, w_addr)
                    if cbin_idx_out >= len(topo.custom_bins):
                        topo.custom_bins.append(_CustomBinColSnapshot(ai, chi, ci, tid, chunk.count))
                        allocs_this_tick += 1
                    ref cb = topo.custom_bins[cbin_idx_out]
                    cb.arch_idx = ai
                    cb.chunk_idx = chi
                    cb.col_idx = ci
                    cb.comp_type_id = tid
                    cb.row_count = chunk.count
                    var n_pay = len(self._scratch_blob.data)
                    if cb.payload.capacity() < n_pay:
                        allocs_this_tick += 1
                    cb.payload.clear()
                    for pb in range(n_pay):
                        var b = self._scratch_blob.data[pb]
                        cb.payload.append(b)
                        h = mix64(h ^ (UInt64(b) + UInt64(pb)))
                    cbin_idx_out += 1
        topo.chunk_count = chunk_idx_out
        topo.custom_bin_count = cbin_idx_out

        # Capture `World.sparse_sets` into reusable per-slot `_SparseSetSnapshot` buffers + flat POD tail
        var raw_cursor = total
        var sparse_out = 0
        for si in range(len(world.sparse_sets)):
            ref ss = world.sparse_sets[si]
            var tid = ss.type_id
            var n_dense = len(ss.dense_entities)
            if sparse_out >= len(topo.sparse_sets):
                topo.sparse_sets.append(_SparseSetSnapshot())
                allocs_this_tick += 1
            ref ssnap = topo.sparse_sets[sparse_out]
            ssnap.sparse_idx = si
            ssnap.comp_type_id = tid
            ssnap.elem_size = ss.elem_size
            ssnap.dense_count = n_dense
            ssnap.raw_data_offset = 0
            ssnap.raw_data_len = 0
            if ssnap.dense_entities.capacity() < n_dense:
                allocs_this_tick += 1
            ssnap.dense_entities.clear()
            if ssnap.changed_ticks.capacity() < n_dense:
                allocs_this_tick += 1
            ssnap.changed_ticks.clear()
            ssnap.custom_bin_payload.clear()
            h = mix64(h ^ UInt64(si * 131 + tid * 17 + n_dense))
            for di in range(n_dense):
                var ent = ss.dense_entities[di]
                var ct = ss.changed_ticks[di] if di < len(ss.changed_ticks) else UInt32(0)
                ssnap.dense_entities.append(ent)
                ssnap.changed_ticks.append(ct)
                h = mix64(h ^ UInt64(ent.index) ^ (UInt64(ent.generation) << UInt64(32)))
            if (
                n_dense > 0
                and ss.elem_size > 0
                and ss.data_ptr != 0
                and tid >= 0
                and tid < len(world.components)
            ):
                ref sinfo = world.components[tid]
                if sinfo.is_trivial_pod and not sinfo.has_custom_bin:
                    var blen = n_dense * ss.elem_size
                    if raw_cursor + blen <= self.raw_slot_capacity:
                        _ = external_call["memcpy", Int](
                            Int(self.raw_flat.unsafe_ptr()) + raw_base + raw_cursor,
                            ss.data_ptr,
                            blen,
                        )
                        for k in range(blen):
                            h = mix64(
                                h
                                ^ (
                                    UInt64(self.raw_flat[raw_base + raw_cursor + k])
                                    + UInt64(raw_cursor + k)
                                )
                            )
                        ssnap.raw_data_offset = raw_cursor
                        ssnap.raw_data_len = blen
                        raw_cursor += blen
                elif sinfo.has_custom_bin:
                    self._scratch_blob.data.clear()
                    var w_addr = Int(Pointer(to=self._scratch_blob))
                    for row in range(n_dense):
                        sinfo.write_custom_bin(ss.data_ptr + row * ss.elem_size, w_addr)
                    var n_pay = len(self._scratch_blob.data)
                    if ssnap.custom_bin_payload.capacity() < n_pay:
                        allocs_this_tick += 1
                    for pb in range(n_pay):
                        var b = self._scratch_blob.data[pb]
                        ssnap.custom_bin_payload.append(b)
                        h = mix64(h ^ (UInt64(b) + UInt64(pb)))
            sparse_out += 1
        topo.sparse_set_count = sparse_out
        total = max(total, raw_cursor)

        # Capture ECS relation pair edges into reusable per-slot `topo.rel_edges` and fold into checksum `h`
        if topo.rel_edges.capacity() < len(world._rel_edges):
            allocs_this_tick += 1
        topo.rel_edges.clear()
        var rel_acc = UInt64(0)
        var rel_live = UInt64(0)
        for ri in range(len(world._rel_edges)):
            var edge = world._rel_edges[ri]
            topo.rel_edges.append(edge)
            if edge.alive:
                var eh = mix64(edge.source.to_bits() ^ UInt64(0x52454C4544474531))
                eh = mix64(eh ^ edge.relation_id)
                eh = mix64(eh ^ mix64(edge.target.to_bits()))
                eh = mix64(eh ^ (UInt64(0xC45CA0E1) if edge.cascade_despawn else UInt64(0)))
                rel_acc ^= eh
                rel_live += 1
        if rel_live > 0:
            h = mix64(h ^ mix64(rel_live ^ UInt64(0x52454C434E543031)) ^ rel_acc)

        self.slot_raw_lengths[slot] = total
        if h == 0:
            h = 1
        self.slot_ticks[slot] = tick
        self.slot_hashes[slot] = h
        self.heap_allocs_per_tick = allocs_this_tick
        self.captures_performed += 1
        return h

    def load_flat_snapshot(mut self, tick: Int, mut world: World) -> Bool:
        """Restores `ecs.World` entity slots, chunk row counts, POD `SimdColumn` spans,
        `has_custom_bin` columns, and `World.sparse_sets` in-place from `tick` (`#092`)."""
        var slot = self._slot_index(tick)
        if self.slot_ticks[slot] != tick:
            return False
        ref bindings = self.slot_bindings[slot]
        ref topo = self.slot_topologies[slot]
        if len(bindings) == 0 and not topo.valid:
            return False
        var raw_base = slot * self.raw_slot_capacity
        var change_tick = world.current_tick

        # Record previous chunk row counts into reusable flat scratch buffer before mutating topology
        self._scratch_prev_counts.clear()
        for ai in range(len(world.archetypes)):
            ref arch = world.archetypes[ai]
            for chi in range(len(arch.chunks)):
                self._scratch_prev_counts.append(arch.chunks[chi].count)

        # 1. Restore chunk row counts, entity lists & World entity allocator slots in place
        if topo.valid:
            for ai in range(len(world.archetypes)):
                ref arch = world.archetypes[ai]
                for chi in range(len(arch.chunks)):
                    var saved_rows = 0
                    var saved_idx = -1
                    for si in range(topo.chunk_count):
                        if topo.chunks[si].arch_idx == ai and topo.chunks[si].chunk_idx == chi:
                            saved_rows = topo.chunks[si].row_count
                            saved_idx = si
                            break
                    ref chunk = arch.chunks[chi]
                    if chunk.count > saved_rows and chunk.slab_ptr != 0:
                        for ci in range(len(arch.comp_type_ids)):
                            var tid = arch.comp_type_ids[ci]
                            ref info = world.components[tid]
                            if not info.is_trivial_pod and info.byte_size > 0:
                                var col_ptr = chunk.column_ptr(ci)
                                if col_ptr != 0:
                                    for row in range(saved_rows, chunk.count):
                                        info.drop_at(col_ptr + row * info.byte_size)
                    if saved_idx >= 0 and saved_rows <= chunk.capacity:
                        chunk.count = saved_rows
                        chunk.entities.clear()
                        ref saved_ents = topo.chunks[saved_idx].entities
                        for cei in range(len(saved_ents)):
                            chunk.entities.append(saved_ents[cei])
                    elif saved_idx < 0:
                        chunk.count = 0
                        chunk.entities.clear()
            world.entities.clear()
            for ei in range(len(topo.entities)):
                world.entities.append(topo.entities[ei].copy())
            world.free_indices.clear()
            for fi in range(len(topo.free_indices)):
                world.free_indices.append(topo.free_indices[fi])
            world.live_entities = topo.live_entities

        # 2. Restore POD `SimdColumn` spans using the exact per-slot `slot_bindings[slot]`
        for bi in range(len(bindings)):
            var bd = bindings[bi]
            if bd.arch_idx < 0 or bd.arch_idx >= len(world.archetypes):
                continue
            ref arch = world.archetypes[bd.arch_idx]
            if bd.chunk_idx < 0 or bd.chunk_idx >= len(arch.chunks):
                continue
            ref chunk = arch.chunks[bd.chunk_idx]
            var col_ptr = chunk.column_ptr(bd.col_idx)
            var copy_len = min(bd.byte_len, chunk.count * chunk.col_elem_sizes[bd.col_idx])
            if col_ptr == 0 or copy_len <= 0 or bd.byte_offset_in_slot + copy_len > self.raw_slot_capacity:
                continue
            _ = external_call["memcpy", Int](
                col_ptr,
                Int(self.raw_flat.unsafe_ptr()) + raw_base + bd.byte_offset_in_slot,
                copy_len,
            )
            chunk.mark_all_groups_changed(bd.col_idx, change_tick)

        # 3. Restore `has_custom_bin` component columns via registered binary deserializers
        if topo.valid:
            for cbi in range(topo.custom_bin_count):
                ref cb = topo.custom_bins[cbi]
                if cb.arch_idx < 0 or cb.arch_idx >= len(world.archetypes):
                    continue
                ref arch = world.archetypes[cb.arch_idx]
                if cb.chunk_idx < 0 or cb.chunk_idx >= len(arch.chunks):
                    continue
                if cb.comp_type_id < 0 or cb.comp_type_id >= len(world.components):
                    continue
                ref chunk = arch.chunks[cb.chunk_idx]
                ref info = world.components[cb.comp_type_id]
                var col_ptr = chunk.column_ptr(cb.col_idx)
                if col_ptr == 0 or info.byte_size <= 0 or not info.has_custom_bin:
                    continue
                var flat_chunk_i = 0
                for pai in range(cb.arch_idx):
                    flat_chunk_i += len(world.archetypes[pai].chunks)
                flat_chunk_i += cb.chunk_idx
                var old_rows = (
                    self._scratch_prev_counts[flat_chunk_i]
                    if flat_chunk_i < len(self._scratch_prev_counts)
                    else 0
                )
                var drop_n = min(old_rows, cb.row_count)
                if not info.is_trivial_pod:
                    for row in range(drop_n):
                        info.drop_at(col_ptr + row * info.byte_size)
                # Zero-copy custom_bin span validation via SnapshotReader + zero-alloc swap into reusable BlobReader (#092)
                var span_r = SnapshotReader(Int(cb.payload.unsafe_ptr()), len(cb.payload))
                if span_r.remaining() > 0:
                    swap(self._scratch_reader.data, cb.payload)
                    self._scratch_reader.offset = 0
                    self._scratch_reader.failed = False
                    self._scratch_reader.ends.clear()
                    var r_addr = Int(Pointer(to=self._scratch_reader))
                    var restore_rows = min(cb.row_count, chunk.capacity)
                    for row in range(restore_rows):
                        _ = info.read_custom_bin(col_ptr + row * info.byte_size, r_addr)
                    var _keep_reader = self._scratch_reader.offset
                    _ = _keep_reader
                    swap(self._scratch_reader.data, cb.payload)
                chunk.mark_all_groups_changed(cb.col_idx, change_tick)

            # 4. Restore `World.sparse_sets` (tags, POD sparse components, & custom_bin sparse components)
            for si in range(len(world.sparse_sets)):
                ref ss = world.sparse_sets[si]
                var tid = ss.type_id
                var is_opaque_non_pod = (
                    ss.elem_size > 0
                    and tid >= 0
                    and tid < len(world.components)
                    and not world.components[tid].is_trivial_pod
                    and not world.components[tid].has_custom_bin
                )
                if is_opaque_non_pod:
                    # Non-POD sparse component without custom binary codec: drop/remove only entries
                    # that did not exist at `tick` so live retained elements are never double-freed.
                    var snap_i = -1
                    for ssi in range(topo.sparse_set_count):
                        if topo.sparse_sets[ssi].sparse_idx == si:
                            snap_i = ssi
                            break
                    ref info = world.components[tid]
                    var di = len(ss.dense_entities) - 1
                    while di >= 0:
                        var cur_e = ss.dense_entities[di]
                        var keep_e = False
                        if snap_i >= 0:
                            ref ssnap = topo.sparse_sets[snap_i]
                            for ki in range(ssnap.dense_count):
                                if ssnap.dense_entities[ki] == cur_e:
                                    keep_e = True
                                    break
                        if not keep_e:
                            _ = ss.remove(cur_e.index, info)
                        di -= 1
                    continue
                if (
                    tid >= 0
                    and tid < len(world.components)
                    and not world.components[tid].is_trivial_pod
                    and ss.elem_size > 0
                    and ss.data_ptr != 0
                ):
                    for row in range(len(ss.dense_entities)):
                        world.components[tid].drop_at(ss.data_ptr + row * ss.elem_size)
                for di in range(len(ss.dense_entities)):
                    var eidx = Int(ss.dense_entities[di].index)
                    var page = eidx >> SPARSE_PAGE_BITS
                    if page >= 0 and page < len(ss.pages) and len(ss.pages[page]) > 0:
                        ss.pages[page][eidx & SPARSE_PAGE_MASK] = Int32(-1)
                ss.dense_entities.clear()
                ss.changed_ticks.clear()

            for ssi in range(topo.sparse_set_count):
                ref ssnap = topo.sparse_sets[ssi]
                if ssnap.sparse_idx < 0 or ssnap.sparse_idx >= len(world.sparse_sets):
                    continue
                ref ss = world.sparse_sets[ssnap.sparse_idx]
                var tid = ssnap.comp_type_id
                var is_opaque_non_pod = (
                    ss.elem_size > 0
                    and tid >= 0
                    and tid < len(world.components)
                    and not world.components[tid].is_trivial_pod
                    and not world.components[tid].has_custom_bin
                )
                if is_opaque_non_pod:
                    continue
                var n_dense = ssnap.dense_count
                if n_dense <= 0:
                    continue
                if tid >= 0 and tid < len(world.components):
                    _ = ss._ensure_data_capacity(n_dense, world.components[tid])
                for di in range(n_dense):
                    var ent = ssnap.dense_entities[di]
                    var eidx = Int(ent.index)
                    var page = eidx >> SPARSE_PAGE_BITS
                    ss._ensure_page(page)
                    ss.pages[page][eidx & SPARSE_PAGE_MASK] = Int32(di)
                    ss.dense_entities.append(ent)
                    ss.changed_ticks.append(
                        ssnap.changed_ticks[di] if di < len(ssnap.changed_ticks) else change_tick
                    )
                if (
                    ssnap.raw_data_len > 0
                    and ss.data_ptr != 0
                    and ssnap.raw_data_offset + ssnap.raw_data_len <= self.raw_slot_capacity
                ):
                    _ = external_call["memcpy", Int](
                        ss.data_ptr,
                        Int(self.raw_flat.unsafe_ptr()) + raw_base + ssnap.raw_data_offset,
                        ssnap.raw_data_len,
                    )
                elif (
                    len(ssnap.custom_bin_payload) > 0
                    and tid >= 0
                    and tid < len(world.components)
                    and world.components[tid].has_custom_bin
                    and ss.data_ptr != 0
                ):
                    # Zero-copy sparse custom_bin span validation via SnapshotReader + zero-alloc swap (#092)
                    var sspan_r = SnapshotReader(
                        Int(ssnap.custom_bin_payload.unsafe_ptr()), len(ssnap.custom_bin_payload)
                    )
                    if sspan_r.remaining() > 0:
                        swap(self._scratch_reader.data, ssnap.custom_bin_payload)
                        self._scratch_reader.offset = 0
                        self._scratch_reader.failed = False
                        self._scratch_reader.ends.clear()
                        var r_addr = Int(Pointer(to=self._scratch_reader))
                        for row in range(n_dense):
                            _ = world.components[tid].read_custom_bin(ss.data_ptr + row * ss.elem_size, r_addr)
                        var _keep_sr = self._scratch_reader.offset
                        _ = _keep_sr
                        swap(self._scratch_reader.data, ssnap.custom_bin_payload)

            # 5. Restore ECS relation pair edges & rebuild both source/target adjacency Dict indexes
            world._rel_edges.clear()
            world._rel_by_source.clear()
            world._rel_by_target.clear()
            for ri in range(len(topo.rel_edges)):
                var edge = topo.rel_edges[ri]
                if not edge.alive:
                    continue
                var eidx = len(world._rel_edges)
                world._rel_edges.append(edge)
                var s_bits = edge.source.to_bits()
                var t_bits = edge.target.to_bits()
                var s_opt = world._rel_by_source.get(s_bits)
                if s_opt:
                    var sl = s_opt.value().copy()
                    sl.append(eidx)
                    world._rel_by_source[s_bits] = sl^
                else:
                    var sl = List[Int](capacity=4)
                    sl.append(eidx)
                    world._rel_by_source[s_bits] = sl^
                var t_opt = world._rel_by_target.get(t_bits)
                if t_opt:
                    var tl = t_opt.value().copy()
                    tl.append(eidx)
                    world._rel_by_target[t_bits] = tl^
                else:
                    var tl = List[Int](capacity=4)
                    tl.append(eidx)
                    world._rel_by_target[t_bits] = tl^

        world.restore_epoch += UInt64(1)
        world.entity_topology_epoch += UInt64(1)
        self.restores_performed += 1
        return True

    def capture_world_columns(mut self, tick: Int, world: World) -> UInt64:
        """Captures `ecs.World` archetype `SimdColumn` spans, topology, `has_custom_bin` columns &
        `World.sparse_sets` via `save_flat_snapshot` (`#092`)."""
        return self.save_flat_snapshot(tick, world)

    def restore_world_columns(mut self, tick: Int, mut world: World) -> Bool:
        """Restores `ecs.World` archetype `SimdColumn` spans, topology, `has_custom_bin` columns &
        `World.sparse_sets` via `load_flat_snapshot` (`#092`)."""
        return self.load_flat_snapshot(tick, world)

    def custom_bin_span_reader(self, tick: Int, custom_bin_idx: Int) -> SnapshotReader:
        """Returns a zero-copy `SnapshotReader` over the `custom_bin` span stored at `(tick, custom_bin_idx)`
        across both table `custom_bins` and sparse-set `custom_bin_payload` spans (`#092`)."""
        var slot = self._slot_index(tick)
        if self.slot_ticks[slot] != tick or custom_bin_idx < 0:
            return SnapshotReader(0, 0)
        ref topo = self.slot_topologies[slot]
        if custom_bin_idx < topo.custom_bin_count:
            ref cb = topo.custom_bins[custom_bin_idx]
            if len(cb.payload) == 0:
                return SnapshotReader(0, 0)
            return SnapshotReader(Int(cb.payload.unsafe_ptr()), len(cb.payload))
        var rem_idx = custom_bin_idx - topo.custom_bin_count
        var seen = 0
        for si in range(topo.sparse_set_count):
            ref ssnap = topo.sparse_sets[si]
            if len(ssnap.custom_bin_payload) > 0:
                if seen == rem_idx:
                    return SnapshotReader(
                        Int(ssnap.custom_bin_payload.unsafe_ptr()),
                        len(ssnap.custom_bin_payload),
                    )
                seen += 1
        return SnapshotReader(0, 0)

    @always_inline
    def _slot_index(self, tick: Int) -> Int:
        var m = tick % self.ring_capacity
        return m if m >= 0 else (m + self.ring_capacity)

    def ensure_raw_capacity(mut self, required_bytes: Int):
        """Grows per-slot raw capacity once during warmup if a world snapshot exceeds `raw_slot_capacity`."""
        if required_bytes <= self.raw_slot_capacity:
            return
        var new_cap = self.raw_slot_capacity
        while new_cap < required_bytes:
            new_cap *= 2
        var new_raw = List[UInt8](
            length=self.ring_capacity * new_cap, fill=UInt8(0)
        )
        for s in range(self.ring_capacity):
            var rlen = self.slot_raw_lengths[s]
            if rlen > 0:
                _ = external_call["memcpy", Int](
                    Int(new_raw.unsafe_ptr()) + s * new_cap,
                    Int(self.raw_flat.unsafe_ptr()) + s * self.raw_slot_capacity,
                    rlen,
                )
        self.raw_flat = new_raw^
        self.raw_slot_capacity = new_cap

    def capture_tick(
        mut self,
        tick: Int,
        entities: List[EcsRollbackEntitySlot],
        raw_src_addr: Int = 0,
        raw_len: Int = 0,
    ) -> UInt64:
        """Captures flat ECS entity & optional raw column bytes into the pre-allocated ring with zero heap allocation."""
        var slot = self._slot_index(tick)
        var base = slot * self.max_entities
        var n = min(len(entities), self.max_entities)
        if n > 0 and len(self.entities_flat) < base + n:
            self.entities_flat.resize(base + n, EcsRollbackEntitySlot())
        var h = mix64(UInt64(tick) ^ UInt64(n))
        for i in range(n):
            var e = entities[i]
            self.entities_flat[base + i] = e
            h = mix64(h ^ e.hash64())
        self.slot_entity_counts[slot] = n

        var clamped_raw = 0
        if raw_src_addr != 0 and raw_len > 0:
            clamped_raw = min(raw_len, self.raw_slot_capacity)
            var raw_base = slot * self.raw_slot_capacity
            if len(self.raw_flat) < raw_base + clamped_raw:
                self.raw_flat.resize(raw_base + clamped_raw, UInt8(0))
            _ = external_call["memcpy", Int](
                Int(self.raw_flat.unsafe_ptr()) + raw_base,
                raw_src_addr,
                clamped_raw,
            )
            for b in range(clamped_raw):
                h = mix64(h ^ (UInt64(self.raw_flat[raw_base + b]) + UInt64(b)))
        self.slot_raw_lengths[slot] = clamped_raw
        if h == 0:
            h = 1
        self.slot_ticks[slot] = tick
        self.slot_hashes[slot] = h
        self.captures_performed += 1
        return h

    def restore_tick(
        mut self,
        tick: Int,
        mut out_entities: List[EcsRollbackEntitySlot],
        raw_dst_addr: Int = 0,
        raw_dst_cap: Int = 0,
    ) -> Bool:
        """Restores flat ECS entity state from `tick` in-place (zero allocation when `out_entities` has capacity >= count)."""
        var slot = self._slot_index(tick)
        if self.slot_ticks[slot] != tick:
            return False
        var n = self.slot_entity_counts[slot]
        var base = slot * self.max_entities
        out_entities.clear()
        for i in range(n):
            out_entities.append(self.entities_flat[base + i])
        var rlen = self.slot_raw_lengths[slot]
        if raw_dst_addr != 0 and rlen > 0 and raw_dst_cap >= rlen:
            var raw_base = slot * self.raw_slot_capacity
            _ = external_call["memcpy", Int](
                raw_dst_addr,
                Int(self.raw_flat.unsafe_ptr()) + raw_base,
                rlen,
            )
        self.restores_performed += 1
        return True

    def tick_checksum(self, tick: Int) -> UInt64:
        var slot = self._slot_index(tick)
        if self.slot_ticks[slot] != tick:
            return UInt64(0)
        return self.slot_hashes[slot]

    def verify_checksum(mut self, tick: Int, remote_hash: UInt64) -> Bool:
        """Compares local ring checksum at `tick` against `remote_hash`, flagging `desync_detected` on mismatch."""
        var local_h = self.tick_checksum(tick)
        if local_h == 0 or remote_hash == 0:
            return True
        if local_h != remote_hash:
            self.desync_detected = True
            if self.desync_tick < 0 or tick < self.desync_tick:
                self.desync_tick = tick
            self.desync_count += 1
            return False
        return True

    def build_resync_snapshot(self, tick: Int) -> ResyncSnapshot:
        """Exports a serializable `ResyncSnapshot` from the authoritative ring slot at `tick`."""
        var snap = ResyncSnapshot(tick=tick)
        var slot = self._slot_index(tick)
        if self.slot_ticks[slot] != tick:
            return snap^
        snap.state_hash = self.slot_hashes[slot]
        var n = self.slot_entity_counts[slot]
        var base = slot * self.max_entities
        snap.entities.reserve(n)
        for i in range(n):
            snap.entities.append(self.entities_flat[base + i])
        var rlen = self.slot_raw_lengths[slot]
        var raw_base = slot * self.raw_slot_capacity
        snap.raw_payload.reserve(rlen)
        for b in range(rlen):
            snap.raw_payload.append(self.raw_flat[raw_base + b])
        return snap^

    def apply_resync_snapshot(
        mut self,
        snap: ResyncSnapshot,
        mut out_entities: List[EcsRollbackEntitySlot],
        raw_dst_addr: Int = 0,
        raw_dst_cap: Int = 0,
    ) -> Bool:
        """Applies an authoritative `ResyncSnapshot` to the arena and `out_entities`, clearing `desync_detected`."""
        if snap.tick < 0:
            return False
        var raw_addr = (
            Int(snap.raw_payload.unsafe_ptr()) if len(snap.raw_payload) > 0 else 0
        )
        var computed = self.capture_tick(
            snap.tick, snap.entities, raw_addr, len(snap.raw_payload)
        )
        _ = len(snap.raw_payload)
        if snap.state_hash != 0 and snap.state_hash != computed:
            return False
        var ok = self.restore_tick(snap.tick, out_entities, raw_dst_addr, raw_dst_cap)
        if ok:
            self.desync_detected = False
            self.desync_tick = -1
            self.resyncs_applied += 1
        return ok


struct ClockPacer(Copyable, ImplicitlyCopyable, Movable):
    """Adaptive client-server input-clock drift pacer keeping client inputs within target server buffer."""
    var target_buffer_ticks: Float32
    var ema_drift_ticks: Float32
    var ema_alpha: Float32
    var max_scale_delta: Float32
    var stall_threshold_ticks: Float32
    var catchup_threshold_ticks: Float32
    var time_scale: Float32
    var samples: Int

    def __init__(
        out self,
        target_buffer_ticks: Float32 = 2.0,
        ema_alpha: Float32 = 0.15,
        max_scale_delta: Float32 = 0.05,
        stall_threshold_ticks: Float32 = 3.0,
        catchup_threshold_ticks: Float32 = -2.0,
    ):
        self.target_buffer_ticks = max(Float32(0.0), target_buffer_ticks)
        self.ema_drift_ticks = Float32(0.0)
        self.ema_alpha = max(Float32(0.01), min(Float32(1.0), ema_alpha))
        self.max_scale_delta = max(Float32(0.005), min(Float32(0.25), max_scale_delta))
        self.stall_threshold_ticks = max(Float32(0.5), stall_threshold_ticks)
        self.catchup_threshold_ticks = min(Float32(-0.5), catchup_threshold_ticks)
        self.time_scale = Float32(1.0)
        self.samples = 0

    def observe_server_tick(
        mut self,
        local_tick: Int,
        server_tick: Int,
        rtt_ms: Float64,
        tick_dt_ms: Float64 = 16.6666667,
    ) -> Float32:
        """Updates smoothed drift error `(local_lead - desired_lead)` and returns recommended `time_scale`."""
        var safe_dt = max(1.0, tick_dt_ms)
        var one_way_ticks = Float32(max(0.0, rtt_ms) * 0.5 / safe_dt)
        var desired_local = Float32(server_tick) + one_way_ticks + self.target_buffer_ticks
        var drift = Float32(local_tick) - desired_local
        if self.samples == 0:
            self.ema_drift_ticks = drift
        else:
            self.ema_drift_ticks = (
                self.ema_drift_ticks * (Float32(1.0) - self.ema_alpha)
                + drift * self.ema_alpha
            )
        self.samples += 1
        # Positive drift = client too far ahead -> slow down (< 1.0). Negative = behind -> speed up (> 1.0).
        var raw_adj = -self.ema_drift_ticks * Float32(0.02)
        var clamped = max(-self.max_scale_delta, min(self.max_scale_delta, raw_adj))
        self.time_scale = Float32(1.0) + clamped
        return self.time_scale

    def recommended_step_delta(self) -> Int:
        """Returns `-1` (skip/stall 1 tick), `0` (normal), or `+1` (run 1 catch-up tick)."""
        if self.ema_drift_ticks >= self.stall_threshold_ticks:
            return -1
        if self.ema_drift_ticks <= self.catchup_threshold_ticks:
            return 1
        return 0
