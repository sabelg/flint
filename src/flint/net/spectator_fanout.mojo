"""200-Spectator Browser 3D DVR Cinema & O(1) Delta Fan-Out (`flint.net.spectator_fanout`).

Provides a pure-Mojo, zero-C-dependency broadcast & 3D DVR engine built over
`WebBridgeGateway` (`flint.net.ws_transport`), `RoomCode` (`flint.net.room`),
`CameraPathKnot` (`flint.assets.replay_stream`), `.flrp` V4 (`flint.assets.flrp_ghost`),
and LZ4 checkpoints (`flint.assets.checkpoint`):
  - `CinemaEntityDelta` & `CinemaWorldFrame`: compact quantized 20 Hz world pose delta +
    AI Director `CameraPathKnot` framing
  - `DvrRingBuffer`: O(1) 30-second rolling DVR ring (600 ticks @ 20 Hz) with periodic
    LZ4 keyframe checkpoints (every 2.0 s) and instant rewind/scrub lookup
  - `SpectatorFanoutChannel`: O(1) encode-once RFC 6455 binary frame broadcast fan-out
    supporting 200+ concurrent read-only spectators with bounded per-spectator TX backpressure
    (slow viewers drop stale non-keyframe deltas instead of stalling live broadcast)
  - `TimelineForkExport` & `unpack_timeline_fork`: "Fork Here" tick-snapshot export packing
    nearest LZ4 checkpoint + trailing deltas + fresh `RoomCode` into an alternate playable timeline
  - `WebBridgeGateway` integration (`poll_web_bridge`) handling browser spectator commands
    (`dvr_seek`, `dvr_rewind`, `dvr_live`, `dvr_speed`, `clip_ghost`, `fork_here`).
"""
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.assets.checkpoint import pack_checkpoint_lz4, unpack_checkpoint_lz4
from flint.assets.flrp_ghost import (
    GhostTrack,
    MAX_GHOST_URL_BYTES,
    encode_flrp_ghost_v4,
    encode_ghost_hash,
)
from flint.assets.replay_stream import CameraPathKnot
from flint.core.detmath import f32_bits, f32_from_bits
from flint.core.detsort import mix64
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.net.rep_graph import ReplicationGraph
from flint.net.room import RoomCode
from flint.net.socket_udp import NetEndpoint, NetTransport
from flint.net.ws_transport import WS_OP_BINARY, WebBridgeGateway, ws_encode_frame

comptime CINEMA_WIRE_MAGIC: UInt32 = fourcc("FCIN")
comptime CINEMA_WIRE_VERSION_V1: UInt16 = 1
comptime CINEMA_WIRE_VERSION: UInt16 = 2
comptime CINEMA_FORK_MAGIC: UInt32 = fourcc("FFRK")

comptime SPECTATOR_DEFAULT_MAX: Int = 200
comptime SPECTATOR_HARD_CAP: Int = 256
comptime SPECTATOR_DEFAULT_TX_BUDGET_BYTES: Int = 65536

comptime DVR_DEFAULT_HZ: Int = 20
comptime DVR_DEFAULT_WINDOW_SEC: Int = 30
comptime DVR_DEFAULT_CAPACITY_TICKS: Int = DVR_DEFAULT_HZ * DVR_DEFAULT_WINDOW_SEC  # 600 ticks = 30 s
comptime DVR_KEYFRAME_INTERVAL_TICKS: Int = 40  # 2.0 s @ 20 Hz

comptime CINEMA_FRAME_FLAG_KEYFRAME: UInt8 = 1 << 0
comptime CINEMA_FRAME_FLAG_DVR_PLAYBACK: UInt8 = 1 << 1


@always_inline
def _sf_fin(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _sf_put_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _sf_put_i16_le(mut out: List[UInt8], v: Int):
    var clamped = max(-32768, min(32767, v))
    _sf_put_u16_le(out, UInt16(clamped & 0xFFFF))


@always_inline
def _sf_put_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _sf_put_f32_le(mut out: List[UInt8], v: Float32):
    _sf_put_u32_le(out, f32_bits(_sf_fin(v)))


@always_inline
def _sf_get_u16_le(data: List[UInt8], off: Int) -> UInt16:
    return UInt16(data[off]) | (UInt16(data[off + 1]) << 8)


@always_inline
def _sf_get_i16_le(data: List[UInt8], off: Int) -> Int:
    var u = Int(_sf_get_u16_le(data, off))
    return u - 65536 if u >= 32768 else u


@always_inline
def _sf_get_u32_le(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << 8)
        | (UInt32(data[off + 2]) << 16)
        | (UInt32(data[off + 3]) << 24)
    )


@always_inline
def _sf_get_f32_le(data: List[UInt8], off: Int) -> Float32:
    return f32_from_bits(_sf_get_u32_le(data, off))


# ==============================================================================
# 1. Quantized Cinema World Frame & Wire Codec
# ==============================================================================

@fieldwise_init
struct CinemaEntityDelta(Copyable, ImplicitlyCopyable, Movable):
    """Compact quantized entity pose delta (12 bytes on wire) for 200-spectator fan-out."""
    var net_id: UInt16
    var pos: Vec3
    var yaw: Float32
    var anim_state: UInt8
    var flags: UInt8

    def __init__(out self):
        self.net_id = 0
        self.pos = Vec3()
        self.yaw = 0.0
        self.anim_state = 0
        self.flags = 0


struct CinemaWorldFrame(Copyable, Movable):
    """One 20 Hz 3D cinema frame: quantized entity deltas + director camera + optional LZ4 checkpoint."""
    var tick: Int
    var time_ms: Float64
    var is_keyframe: Bool
    var camera: CameraPathKnot
    var entities: List[CinemaEntityDelta]
    var checkpoint_lz4: List[UInt8]
    var wire_payload: List[UInt8]
    var ws_frame: List[UInt8]

    def __init__(out self, tick: Int = 0, time_ms: Float64 = 0.0, is_keyframe: Bool = False):
        self.tick = tick
        self.time_ms = time_ms
        self.is_keyframe = is_keyframe
        self.camera = CameraPathKnot(tick=tick)
        self.entities = List[CinemaEntityDelta]()
        self.checkpoint_lz4 = List[UInt8]()
        self.wire_payload = List[UInt8]()
        self.ws_frame = List[UInt8]()

    def encode_wire_once(mut self):
        """Encodes this frame ONCE into v2 full-range binary `wire_payload` (no `+/-256 m` clamp,
        supports `>10 km` coordinates + inline LZ4 checkpoint bytes) + RFC 6455 `ws_frame`."""
        var n_ent = min(65535, len(self.entities))
        var ck_len = min(65535, len(self.checkpoint_lz4))
        var out = List[UInt8](capacity=48 + n_ent * 18 + ck_len)
        _sf_put_u32_le(out, CINEMA_WIRE_MAGIC)
        _sf_put_u16_le(out, CINEMA_WIRE_VERSION)
        var fl: UInt8 = CINEMA_FRAME_FLAG_KEYFRAME if self.is_keyframe else UInt8(0)
        out.append(fl)
        out.append(UInt8(0))  # reserved
        _sf_put_u32_le(out, UInt32(max(0, self.tick)))
        _sf_put_u32_le(out, UInt32(max(0, Int(self.time_ms))))
        # Director camera knot (28 B)
        _sf_put_f32_le(out, self.camera.eye.x)
        _sf_put_f32_le(out, self.camera.eye.y)
        _sf_put_f32_le(out, self.camera.eye.z)
        _sf_put_f32_le(out, self.camera.target.x)
        _sf_put_f32_le(out, self.camera.target.y)
        _sf_put_f32_le(out, self.camera.target.z)
        _sf_put_f32_le(out, self.camera.fov_y)
        _sf_put_u16_le(out, UInt16(n_ent))
        _sf_put_u16_le(out, UInt16(ck_len))

        # v2 full-range 18-byte entity deltas: net_id(2), x(4), y(4), z(4), qyaw(2), anim(1), flags(1)
        for i in range(n_ent):
            var e = self.entities[i]
            _sf_put_u16_le(out, e.net_id)
            _sf_put_f32_le(out, e.pos.x)
            _sf_put_f32_le(out, e.pos.y)
            _sf_put_f32_le(out, e.pos.z)
            _sf_put_i16_le(out, Int(_sf_fin(e.yaw) * Float32(4096.0)))
            out.append(e.anim_state)
            out.append(e.flags)

        for b in range(ck_len):
            out.append(self.checkpoint_lz4[b])

        self.wire_payload = out^
        self.ws_frame = ws_encode_frame(WS_OP_BINARY, self.wire_payload, fin=True, masked=False)


def decode_cinema_wire_frame(data: List[UInt8]) raises -> CinemaWorldFrame:
    """Decodes a binary `FCIN` v1 or v2 cinema wire payload back into `CinemaWorldFrame`."""
    if len(data) < 48:
        raise Error("Cinema wire frame too short")
    if _sf_get_u32_le(data, 0) != CINEMA_WIRE_MAGIC:
        raise Error("Invalid FCIN cinema frame magic")
    var ver = _sf_get_u16_le(data, 4)
    var fl = data[6]
    var tick = Int(_sf_get_u32_le(data, 8))
    var t_ms = Float64(_sf_get_u32_le(data, 12))
    var f = CinemaWorldFrame(tick, t_ms, (fl & CINEMA_FRAME_FLAG_KEYFRAME) != 0)
    f.camera.tick = tick
    f.camera.eye = Vec3(_sf_get_f32_le(data, 16), _sf_get_f32_le(data, 20), _sf_get_f32_le(data, 24))
    f.camera.target = Vec3(_sf_get_f32_le(data, 28), _sf_get_f32_le(data, 32), _sf_get_f32_le(data, 36))
    f.camera.fov_y = _sf_get_f32_le(data, 40)
    var n_ent = Int(_sf_get_u16_le(data, 44))
    var ck_len = Int(_sf_get_u16_le(data, 46))
    var cur = 48
    if ver == CINEMA_WIRE_VERSION_V1:
        if cur + n_ent * 12 > len(data):
            raise Error("Truncated FCIN v1 entity delta payload")
        for _ in range(n_ent):
            var nid = _sf_get_u16_le(data, cur)
            var x = Float32(_sf_get_i16_le(data, cur + 2)) * Float32(1.0 / 128.0)
            var y = Float32(_sf_get_i16_le(data, cur + 4)) * Float32(1.0 / 128.0)
            var z = Float32(_sf_get_i16_le(data, cur + 6)) * Float32(1.0 / 128.0)
            var yaw = Float32(_sf_get_i16_le(data, cur + 8)) * Float32(1.0 / 4096.0)
            var anim = data[cur + 10]
            var efl = data[cur + 11]
            cur += 12
            f.entities.append(CinemaEntityDelta(nid, Vec3(x, y, z), yaw, anim, efl))
    else:
        if cur + n_ent * 18 > len(data):
            raise Error("Truncated FCIN v2 entity delta payload")
        for _ in range(n_ent):
            var nid = _sf_get_u16_le(data, cur)
            var x = _sf_get_f32_le(data, cur + 2)
            var y = _sf_get_f32_le(data, cur + 6)
            var z = _sf_get_f32_le(data, cur + 10)
            var yaw = Float32(_sf_get_i16_le(data, cur + 14)) * Float32(1.0 / 4096.0)
            var anim = data[cur + 16]
            var efl = data[cur + 17]
            cur += 18
            f.entities.append(CinemaEntityDelta(nid, Vec3(x, y, z), yaw, anim, efl))
        if ck_len > 0 and cur + ck_len <= len(data):
            f.checkpoint_lz4.reserve(ck_len)
            for b in range(ck_len):
                f.checkpoint_lz4.append(data[cur + b])
    return f^


# ==============================================================================
# 2. 30-Second O(1) 3D DVR Ring Buffer & "Fork Here" Timeline Snapshot Export
# ==============================================================================

@fieldwise_init
struct TimelineForkSnapshot(Copyable, Movable):
    """Alternate playable timeline minted via 'Fork Here' from any tick inside the 30 s DVR window."""
    var fork_room_code: String
    var fork_session_token: UInt64
    var source_tick: Int
    var keyframe_tick: Int
    var remix_seed: UInt32
    var initiator_spectator_id: Int
    var director_camera: CameraPathKnot
    var checkpoint_lz4: List[UInt8]
    var trailing_delta_count: Int
    var trailing_deltas: List[List[UInt8]]

    def __init__(out self):
        self.fork_room_code = String()
        self.fork_session_token = 0
        self.source_tick = 0
        self.keyframe_tick = 0
        self.remix_seed = 0
        self.initiator_spectator_id = -1
        self.director_camera = CameraPathKnot()
        self.checkpoint_lz4 = List[UInt8]()
        self.trailing_delta_count = 0
        self.trailing_deltas = List[List[UInt8]]()


def pack_timeline_fork(fork: TimelineForkSnapshot) -> List[UInt8]:
    """Serializes and LZ4-compresses a `TimelineForkSnapshot` with 64-bit integrity hash."""
    var w = BlobWriter()
    w.u32(CINEMA_FORK_MAGIC)
    w.text(fork.fork_room_code)
    w.u64(fork.fork_session_token)
    w.integer(fork.source_tick)
    w.integer(fork.keyframe_tick)
    w.u32(fork.remix_seed)
    w.integer(fork.initiator_spectator_id)
    w.vec3(fork.director_camera.eye)
    w.vec3(fork.director_camera.target)
    w.f32(fork.director_camera.fov_y)
    w.integer(len(fork.checkpoint_lz4))
    for i in range(len(fork.checkpoint_lz4)):
        w.u8(fork.checkpoint_lz4[i])
    w.integer(len(fork.trailing_deltas))
    for i in range(len(fork.trailing_deltas)):
        ref td = fork.trailing_deltas[i]
        w.integer(len(td))
        for b in range(len(td)):
            w.u8(td[b])
    return pack_checkpoint_lz4(w)


def unpack_timeline_fork(packed: List[UInt8]) raises -> TimelineForkSnapshot:
    """Verifies LZ4 checksum and unpacks a `TimelineForkSnapshot` for alternate-timeline playback."""
    var r = unpack_checkpoint_lz4(packed)
    var magic = r.u32()
    if magic != CINEMA_FORK_MAGIC:
        raise Error("Invalid FFRK timeline fork magic")
    var out = TimelineForkSnapshot()
    out.fork_room_code = r.text()
    out.fork_session_token = r.u64()
    out.source_tick = r.integer()
    out.keyframe_tick = r.integer()
    out.remix_seed = r.u32()
    out.initiator_spectator_id = r.integer()
    out.director_camera.tick = out.source_tick
    out.director_camera.eye = r.vec3()
    out.director_camera.target = r.vec3()
    out.director_camera.fov_y = r.f32()
    var ck_len = max(0, r.integer())
    out.checkpoint_lz4 = List[UInt8](capacity=ck_len)
    for _ in range(ck_len):
        out.checkpoint_lz4.append(r.u8())
    var td_cnt = max(0, r.integer())
    out.trailing_delta_count = td_cnt
    out.trailing_deltas = List[List[UInt8]](capacity=td_cnt)
    for _ in range(td_cnt):
        var blen = max(0, r.integer())
        var buf = List[UInt8](capacity=blen)
        for _ in range(blen):
            buf.append(r.u8())
        out.trailing_deltas.append(buf^)
    return out^


struct DvrRingBuffer(Movable):
    """O(1) rolling 30-second (600-tick @ 20 Hz) 3D DVR buffer with periodic LZ4 keyframes."""
    var capacity: Int
    var tick_hz: Int
    var keyframe_interval: Int
    var slots: List[CinemaWorldFrame]
    var slot_valid: List[Bool]
    var oldest_tick: Int
    var latest_tick: Int
    var total_recorded: Int

    def __init__(
        out self,
        capacity: Int = DVR_DEFAULT_CAPACITY_TICKS,
        tick_hz: Int = DVR_DEFAULT_HZ,
        keyframe_interval: Int = DVR_KEYFRAME_INTERVAL_TICKS,
    ):
        var cap = max(20, capacity)
        self.capacity = cap
        self.tick_hz = max(1, tick_hz)
        self.keyframe_interval = max(1, keyframe_interval)
        self.slots = List[CinemaWorldFrame](capacity=cap)
        self.slot_valid = List[Bool](length=cap, fill=False)
        for _ in range(cap):
            self.slots.append(CinemaWorldFrame())
        self.oldest_tick = -1
        self.latest_tick = -1
        self.total_recorded = 0

    def record_frame(mut self, var frame: CinemaWorldFrame) -> Int:
        """O(1) ring write; automatically generates an LZ4 keyframe checkpoint on keyframe intervals."""
        var tk = max(0, frame.tick)
        if tk % self.keyframe_interval == 0:
            frame.is_keyframe = True
        if frame.is_keyframe and len(frame.checkpoint_lz4) == 0:
            var cw = BlobWriter()
            cw.integer(tk)
            cw.f32(Float32(frame.time_ms))
            cw.vec3(frame.camera.eye)
            cw.vec3(frame.camera.target)
            cw.f32(frame.camera.fov_y)
            cw.integer(len(frame.entities))
            for i in range(len(frame.entities)):
                var e = frame.entities[i]
                cw.u32(UInt32(e.net_id))
                cw.vec3(e.pos)
                cw.f32(e.yaw)
                cw.u8(e.anim_state)
                cw.u8(e.flags)
            frame.checkpoint_lz4 = pack_checkpoint_lz4(cw)

        if len(frame.ws_frame) == 0:
            frame.encode_wire_once()

        var idx = tk % self.capacity
        self.slots[idx] = frame^
        self.slot_valid[idx] = True
        if self.total_recorded == 0 or tk < self.oldest_tick:
            self.oldest_tick = tk
        if tk > self.latest_tick:
            self.latest_tick = tk
        if self.latest_tick - self.oldest_tick >= self.capacity:
            self.oldest_tick = self.latest_tick - self.capacity + 1
        self.total_recorded += 1
        return idx

    def has_tick(self, tick: Int) -> Bool:
        if self.total_recorded == 0 or tick < self.oldest_tick or tick > self.latest_tick:
            return False
        var idx = tick % self.capacity
        return self.slot_valid[idx] and self.slots[idx].tick == tick

    def clamp_tick(self, requested_tick: Int) -> Int:
        if self.total_recorded == 0:
            return 0
        return max(self.oldest_tick, min(self.latest_tick, requested_tick))

    def window_seconds(self) -> Float32:
        if self.total_recorded == 0:
            return Float32(0.0)
        return Float32(self.latest_tick - self.oldest_tick) / Float32(self.tick_hz)

    def find_nearest_keyframe_at_or_before(self, target_tick: Int) -> Int:
        if self.total_recorded == 0:
            return -1
        var tk = self.clamp_tick(target_tick)
        var cur = tk
        while cur >= self.oldest_tick:
            var idx = cur % self.capacity
            if self.slot_valid[idx] and self.slots[idx].tick == cur and self.slots[idx].is_keyframe:
                return cur
            cur -= 1
        return self.oldest_tick

    def export_ghost_clip(
        self,
        start_tick: Int,
        end_tick: Int,
        max_tracks: Int = 4,
        seed: UInt32 = 1337,
    ) raises -> Tuple[List[UInt8], String]:
        """Exports `[start_tick..end_tick]` of the DVR buffer into `.flrp` V4 bytes + `<16 KB` `#ghost=` hash."""
        if self.total_recorded == 0:
            raise Error("DVR buffer is empty")
        var t0 = self.clamp_tick(start_tick)
        var t1 = self.clamp_tick(end_tick)
        if t1 < t0:
            var tmp = t0
            t0 = t1
            t1 = tmp

        var net_ids = List[UInt16]()
        var tracks = List[GhostTrack]()
        var origin_ms = Float64(-1.0)
        for tk in range(t0, t1 + 1):
            if not self.has_tick(tk):
                continue
            ref fr = self.slots[tk % self.capacity]
            if origin_ms < 0.0:
                origin_ms = fr.time_ms
            var rel_s = Float32(max(0.0, (fr.time_ms - origin_ms) * 0.001))
            for ei in range(len(fr.entities)):
                var ent = fr.entities[ei]
                var found = -1
                for ni in range(len(net_ids)):
                    if net_ids[ni] == ent.net_id:
                        found = ni
                        break
                if found < 0:
                    if len(net_ids) >= max(1, max_tracks):
                        continue
                    found = len(net_ids)
                    net_ids.append(ent.net_id)
                    tracks.append(GhostTrack("entity_" + String(ent.net_id), self.tick_hz, seed))
                tracks[found].record(rel_s, ent.pos, ent.yaw)

        var flrp = encode_flrp_ghost_v4(tracks, quantized=True, max_bytes=MAX_GHOST_URL_BYTES)
        var ghost_hash = encode_ghost_hash(flrp, max_bytes=MAX_GHOST_URL_BYTES)
        return (flrp^, ghost_hash)

    def fork_timeline_at_tick(
        self,
        target_tick: Int,
        remix_seed: UInt32 = 1337,
        initiator_spectator_id: Int = 0,
    ) raises -> TimelineForkSnapshot:
        """Exports 'Fork Here' snapshot at `target_tick` into a new playable `RoomCode` timeline."""
        if self.total_recorded == 0:
            raise Error("Cannot fork empty DVR buffer")
        var tk = self.clamp_tick(target_tick)
        var kf_tk = self.find_nearest_keyframe_at_or_before(tk)
        if kf_tk < 0 or not self.has_tick(kf_tk):
            raise Error("Missing keyframe for timeline fork")

        var fork_seed = mix64(
            (UInt64(remix_seed) << 32)
            ^ UInt64(tk)
            ^ (UInt64(max(0, initiator_spectator_id)) * UInt64(0x9E3779B97F4A7C15))
        )
        var code = RoomCode.from_seed(fork_seed)
        var out = TimelineForkSnapshot()
        out.fork_room_code = code.to_string()
        out.fork_session_token = code.session_token()
        out.source_tick = tk
        out.keyframe_tick = kf_tk
        out.remix_seed = remix_seed
        out.initiator_spectator_id = initiator_spectator_id
        out.director_camera = self.slots[tk % self.capacity].camera
        out.checkpoint_lz4 = self.slots[kf_tk % self.capacity].checkpoint_lz4.copy()

        var trailing = List[List[UInt8]]()
        for dt_tk in range(kf_tk + 1, tk + 1):
            if self.has_tick(dt_tk):
                trailing.append(self.slots[dt_tk % self.capacity].wire_payload.copy())
        out.trailing_delta_count = len(trailing)
        out.trailing_deltas = trailing^
        return out^


# ==============================================================================
# 3. 200-Spectator O(1) Broadcast Fan-Out & `WebBridgeGateway` Integration
# ==============================================================================

@fieldwise_init
struct SpectatorSlot(Copyable, Movable):
    """Per-spectator read-only subscription state with bounded TX backpressure & DVR cursor."""
    var active: Bool
    var spectator_id: Int
    var ws_endpoint: NetEndpoint
    var has_ws_endpoint: Bool
    var room_token: UInt64
    var is_live: Bool
    var dvr_cursor_tick: Int
    var dvr_tick_accum: Float32
    var playback_speed: Float32
    var last_sent_tick: Int
    var tx_queued_bytes: Int
    var tx_budget_bytes: Int
    var frames_sent: Int
    var dropped_deltas: Int
    var bytes_sent: UInt64

    def __init__(out self):
        self.active = False
        self.spectator_id = -1
        self.ws_endpoint = NetEndpoint()
        self.has_ws_endpoint = False
        self.room_token = 0
        self.is_live = True
        self.dvr_cursor_tick = 0
        self.dvr_tick_accum = 0.0
        self.playback_speed = 1.0
        self.last_sent_tick = -1
        self.tx_queued_bytes = 0
        self.tx_budget_bytes = SPECTATOR_DEFAULT_TX_BUDGET_BYTES
        self.frames_sent = 0
        self.dropped_deltas = 0
        self.bytes_sent = 0


struct SpectatorFanoutChannel(Movable):
    """O(1)-encode ring-buffer broadcast channel supporting 200+ concurrent read-only spectators
    with 30 s 3D DVR scrub/rewind, `#ghost=` clipping, and 'Fork Here' timeline exports."""
    var max_spectators: Int
    var spectators: List[SpectatorSlot]
    var active_count: Int
    var next_spectator_id: Int
    var dvr: DvrRingBuffer
    var total_ticks_encoded: Int
    var total_fanout_deliveries: UInt64
    var total_backpressure_drops: UInt64
    var total_forks_minted: Int
    var last_broadcast_wire_bytes: Int
    var last_broadcast_ws_bytes: Int

    def __init__(
        out self,
        max_spectators: Int = SPECTATOR_DEFAULT_MAX,
        dvr_capacity_ticks: Int = DVR_DEFAULT_CAPACITY_TICKS,
        tick_hz: Int = DVR_DEFAULT_HZ,
    ):
        var cap = max(1, min(SPECTATOR_HARD_CAP, max_spectators))
        self.max_spectators = cap
        self.spectators = List[SpectatorSlot](capacity=cap)
        for _ in range(cap):
            self.spectators.append(SpectatorSlot())
        self.active_count = 0
        self.next_spectator_id = 1
        self.dvr = DvrRingBuffer(capacity=dvr_capacity_ticks, tick_hz=tick_hz)
        self.total_ticks_encoded = 0
        self.total_fanout_deliveries = 0
        self.total_backpressure_drops = 0
        self.total_forks_minted = 0
        self.last_broadcast_wire_bytes = 0
        self.last_broadcast_ws_bytes = 0

    def add_spectator(
        mut self,
        room_token: UInt64 = 0,
        ws_endpoint: NetEndpoint = NetEndpoint(),
        has_ws_endpoint: Bool = False,
        tx_budget_bytes: Int = SPECTATOR_DEFAULT_TX_BUDGET_BYTES,
    ) -> Int:
        """Subscribes a read-only spectator (up to `max_spectators` >= 200); returns `spectator_id` or `-1`."""
        for i in range(self.max_spectators):
            if not self.spectators[i].active:
                var sid = self.next_spectator_id
                self.next_spectator_id += 1
                var slot = SpectatorSlot()
                slot.active = True
                slot.spectator_id = sid
                slot.ws_endpoint = ws_endpoint
                slot.has_ws_endpoint = has_ws_endpoint
                slot.room_token = room_token
                slot.is_live = True
                slot.dvr_cursor_tick = max(0, self.dvr.latest_tick)
                slot.tx_budget_bytes = max(1024, tx_budget_bytes)
                self.spectators[i] = slot^
                self.active_count += 1
                return sid
        return -1

    def remove_spectator(mut self, spectator_id: Int) -> Bool:
        for i in range(self.max_spectators):
            if self.spectators[i].active and self.spectators[i].spectator_id == spectator_id:
                self.spectators[i] = SpectatorSlot()
                self.active_count = max(0, self.active_count - 1)
                return True
        return False

    def _find_slot(self, spectator_id: Int) -> Int:
        for i in range(self.max_spectators):
            if self.spectators[i].active and self.spectators[i].spectator_id == spectator_id:
                return i
        return -1

    def drain_spectator_tx(mut self, spectator_id: Int, bytes_flushed: Int):
        """Simulates/reports socket TX drain for a spectator to replenish its backpressure budget."""
        var idx = self._find_slot(spectator_id)
        if idx >= 0:
            self.spectators[idx].tx_queued_bytes = max(
                0, self.spectators[idx].tx_queued_bytes - max(0, bytes_flushed)
            )

    def drain_all_tx(mut self, bytes_flushed: Int = SPECTATOR_DEFAULT_TX_BUDGET_BYTES):
        for i in range(self.max_spectators):
            if self.spectators[i].active:
                self.spectators[i].tx_queued_bytes = max(
                    0, self.spectators[i].tx_queued_bytes - max(0, bytes_flushed)
                )

    def seek_spectator(mut self, spectator_id: Int, target_tick: Int) -> Int:
        """Switches a spectator into 3D DVR playback at `target_tick` (clamped to 30 s DVR window)."""
        var idx = self._find_slot(spectator_id)
        if idx < 0:
            return -1
        var clamped = self.dvr.clamp_tick(target_tick)
        self.spectators[idx].is_live = False
        self.spectators[idx].dvr_cursor_tick = clamped
        self.spectators[idx].dvr_tick_accum = 0.0
        return clamped

    def rewind_spectator(mut self, spectator_id: Int, seconds_back: Float32) -> Int:
        """Rewinds a spectator by `seconds_back` (up to 30.0 s) from the live edge."""
        var sec = max(Float32(0.0), min(Float32(DVR_DEFAULT_WINDOW_SEC), _sf_fin(seconds_back, 0.0)))
        var delta_ticks = Int(sec * Float32(self.dvr.tick_hz))
        var target = max(0, self.dvr.latest_tick - delta_ticks)
        return self.seek_spectator(spectator_id, target)

    def set_spectator_speed(mut self, spectator_id: Int, speed: Float32) -> Bool:
        var idx = self._find_slot(spectator_id)
        if idx < 0:
            return False
        self.spectators[idx].playback_speed = max(Float32(0.0), min(Float32(4.0), _sf_fin(speed, 1.0)))
        return True

    def return_spectator_to_live(mut self, spectator_id: Int) -> Bool:
        var idx = self._find_slot(spectator_id)
        if idx < 0:
            return False
        self.spectators[idx].is_live = True
        self.spectators[idx].dvr_cursor_tick = max(0, self.dvr.latest_tick)
        self.spectators[idx].dvr_tick_accum = 0.0
        self.spectators[idx].playback_speed = 1.0
        return True

    def publish_live_frame(mut self, var frame: CinemaWorldFrame) -> Int:
        """Encodes `frame` ONCE (`O(1)` serialization), records into the 30 s DVR ring,
        and fans out to all 200+ active spectators respecting per-spectator TX backpressure."""
        frame.encode_wire_once()
        self.total_ticks_encoded += 1
        var live_tick = frame.tick
        var live_is_kf = frame.is_keyframe
        var live_ws_len = len(frame.ws_frame)
        self.last_broadcast_wire_bytes = len(frame.wire_payload)
        self.last_broadcast_ws_bytes = live_ws_len
        _ = self.dvr.record_frame(frame^)

        var delivered = 0
        for i in range(self.max_spectators):
            if not self.spectators[i].active:
                continue
            ref sp = self.spectators[i]
            var send_tick = live_tick
            var send_len = live_ws_len
            var is_kf = live_is_kf

            if not sp.is_live:
                # Advance DVR playback cursor by `playback_speed`
                sp.dvr_tick_accum += sp.playback_speed
                var step_ticks = Int(sp.dvr_tick_accum)
                if step_ticks > 0:
                    sp.dvr_tick_accum -= Float32(step_ticks)
                    sp.dvr_cursor_tick = self.dvr.clamp_tick(sp.dvr_cursor_tick + step_ticks)
                    if sp.dvr_cursor_tick >= self.dvr.latest_tick and sp.playback_speed >= Float32(1.0):
                        sp.is_live = True
                send_tick = self.dvr.clamp_tick(sp.dvr_cursor_tick)
                if not self.dvr.has_tick(send_tick):
                    continue
                ref dvr_fr = self.dvr.slots[send_tick % self.dvr.capacity]
                send_len = len(dvr_fr.ws_frame)
                is_kf = dvr_fr.is_keyframe

            # Bounded per-spectator TX backpressure: drop stale non-keyframe deltas for slow clients
            if (not is_kf) and (sp.tx_queued_bytes + send_len > sp.tx_budget_bytes):
                sp.dropped_deltas += 1
                self.total_backpressure_drops += 1
                continue

            sp.tx_queued_bytes += send_len
            sp.last_sent_tick = send_tick
            sp.frames_sent += 1
            sp.bytes_sent += UInt64(send_len)
            delivered += 1
            self.total_fanout_deliveries += 1

        return delivered

    def flush_spectators_to_gateway[U: NetTransport & Deinitable](
        mut self,
        mut gateway: WebBridgeGateway[U],
    ) -> Int:
        """Flushes each WS-bound spectator's pre-encoded RFC 6455 `ws_frame` directly over `gateway.ws`."""
        var flushed = 0
        for i in range(self.max_spectators):
            if not self.spectators[i].active or not self.spectators[i].has_ws_endpoint:
                continue
            var tk = self.spectators[i].last_sent_tick
            if not self.dvr.has_tick(tk):
                continue
            ref ws_frame = self.dvr.slots[tk % self.dvr.capacity].ws_frame
            if len(ws_frame) > 0:
                if gateway.ws.send_preencoded_frame(
                    self.spectators[i].ws_endpoint,
                    ws_frame,
                ):
                    self.spectators[i].tx_queued_bytes = max(
                        0, self.spectators[i].tx_queued_bytes - len(ws_frame)
                    )
                    flushed += 1
        return flushed

    def publish_live_frame_to_gateway[U: NetTransport & Deinitable](
        mut self,
        var frame: CinemaWorldFrame,
        mut gateway: WebBridgeGateway[U],
    ) -> Int:
        """Encodes `frame` ONCE into an RFC 6455 `ws_frame` and transmits it directly over `WebBridgeGateway.ws`."""
        var delivered = self.publish_live_frame(frame^)
        _ = self.flush_spectators_to_gateway(gateway)
        return delivered

    def fork_spectator_here(
        mut self,
        spectator_id: Int,
        remix_seed: UInt32 = 1337,
    ) raises -> TimelineForkSnapshot:
        """Executes 'Fork Here' at a spectator's current DVR (or live) tick into a playable `RoomCode`."""
        var idx = self._find_slot(spectator_id)
        var target_tick = (
            self.spectators[idx].dvr_cursor_tick
            if (idx >= 0 and not self.spectators[idx].is_live)
            else self.dvr.latest_tick
        )
        var fork = self.dvr.fork_timeline_at_tick(target_tick, remix_seed, spectator_id)
        self.total_forks_minted += 1
        return fork^

    def publish_from_rep_graph(
        mut self,
        tick: Int,
        time_ms: Float64,
        mut graph: ReplicationGraph,
        observer_pos: Vec3,
        aoi_radius: Float32,
        camera: CameraPathKnot,
        spectator_client_id: Int = 999999,
        is_keyframe: Bool = False,
        record_when_idle: Bool = False,
    ) -> Int:
        """Unifies `SpectatorFanoutChannel` with `ReplicationGraph`: pulls sparse spatial-AOI updates
        at full world-scale coordinates (>10 km) and broadcasts once into the 3D DVR ring.
        Skips DVR/wire encoding when `active_count == 0` unless `record_when_idle=True`."""
        if self.active_count <= 0 and not record_when_idle:
            return 0
        var upd = graph.collect_client_updates(
            spectator_client_id, observer_pos, aoi_radius, tick
        )
        graph.ack_client_seq(spectator_client_id, upd[0])
        var frame = CinemaWorldFrame(tick, time_ms, is_keyframe)
        frame.camera = camera
        for i in range(len(upd[1])):
            ref u = upd[1][i]
            frame.entities.append(
                CinemaEntityDelta(
                    UInt16(u.net_id & 0xFFFF),
                    u.pos,
                    Float32(0.0),
                    u.tier,
                    UInt8(u.state_flags & UInt32(0xFF)),
                )
            )
        return self.publish_live_frame(frame^)
