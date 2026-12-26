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
from std.collections import Dict, List
from std.math import abs, isfinite, max, min
from flint.assets.checkpoint import pack_checkpoint_lz4, unpack_checkpoint_lz4
from flint.assets.flrp_ghost import (
    GhostTrack,
    MAX_GHOST_URL_BYTES,
    encode_flrp_ghost_v4,
    encode_ghost_hash,
)
from flint.assets.json import parse_json
from flint.assets.replay_stream import CameraPathKnot
from flint.core.detmath import det_atan2, f32_bits, f32_from_bits
from flint.core.detsort import mix64
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.net.rep_graph import ReplicationGraph
from flint.net.room import RoomCode
from flint.net.socket_udp import NetEndpoint, NetTransport
from flint.net.ws_transport import (
    WS_DECODE_ERROR,
    WS_DECODE_OK,
    WS_MAX_TEXT_INBOX,
    WS_OP_BINARY,
    WS_OP_CLOSE,
    WS_OP_PING,
    WS_OP_PONG,
    WS_OP_TEXT,
    WebBridgeGateway,
    ws_build_handshake_response,
    ws_decode_frame,
    ws_encode_frame,
    ws_parse_handshake_request,
)

comptime CINEMA_WIRE_MAGIC: UInt32 = fourcc("FCIN")
comptime CINEMA_WIRE_VERSION_V1: UInt16 = 1
comptime CINEMA_WIRE_VERSION: UInt16 = 2
comptime CINEMA_FORK_MAGIC: UInt32 = fourcc("FFRK")

comptime SPECTATOR_DEFAULT_MAX: Int = 200
comptime SPECTATOR_HARD_CAP: Int = 256
comptime SPECTATOR_DEFAULT_TX_BUDGET_BYTES: Int = 65536
comptime SPECTATOR_MAX_PENDING_FORKS: Int = 32
comptime SPECTATOR_MAX_FORK_BLOBS: Int = 64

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

struct CinemaEntityDelta(Copyable, ImplicitlyCopyable, Movable):
    """Quantized entity pose delta (`FCIN` v2 carries full 32-bit `net_id` via `net_id` + `net_id_hi`)."""
    var net_id: UInt16
    var pos: Vec3
    var yaw: Float32
    var anim_state: UInt8
    var flags: UInt8
    var net_id_hi: UInt16

    def __init__(out self):
        self.net_id = 0
        self.pos = Vec3()
        self.yaw = 0.0
        self.anim_state = 0
        self.flags = 0
        self.net_id_hi = 0

    def __init__(
        out self,
        net_id: UInt16,
        pos: Vec3,
        yaw: Float32,
        anim_state: UInt8,
        flags: UInt8,
        net_id_hi: UInt16 = 0,
    ):
        self.net_id = net_id
        self.pos = pos
        self.yaw = yaw
        self.anim_state = anim_state
        self.flags = flags
        self.net_id_hi = net_id_hi

    @always_inline
    def full_net_id(self) -> UInt32:
        return (UInt32(self.net_id_hi) << 16) | UInt32(self.net_id)

    @always_inline
    def set_full_net_id(mut self, net_id32: UInt32):
        self.net_id = UInt16(net_id32 & UInt32(0xFFFF))
        self.net_id_hi = UInt16((net_id32 >> 16) & UInt32(0xFFFF))

    @staticmethod
    def from_net_id32(
        net_id32: UInt32,
        pos: Vec3,
        yaw: Float32 = 0.0,
        anim_state: UInt8 = 0,
        flags: UInt8 = 0,
    ) -> Self:
        return Self(
            UInt16(net_id32 & UInt32(0xFFFF)),
            pos,
            yaw,
            anim_state,
            flags,
            UInt16((net_id32 >> 16) & UInt32(0xFFFF)),
        )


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
        """Encodes this frame ONCE into `FCIN` v2 full-range binary `wire_payload` (32-bit `net_id`,
        full float32 coordinates >10 km + inline LZ4 checkpoint bytes) + RFC 6455 `ws_frame`."""
        var n_ent = min(65535, len(self.entities))
        var ck_len = min(65535, len(self.checkpoint_lz4))
        var out = List[UInt8](capacity=48 + n_ent * 20 + ck_len)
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

        # v2 full-range 20-byte entity deltas: net_id32(4), x(4), y(4), z(4), qyaw(2), anim(1), flags(1) (#093)
        for i in range(n_ent):
            var e = self.entities[i]
            _sf_put_u32_le(out, e.full_net_id())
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
    """Decodes a binary `FCIN` v1 (16-bit `net_id`) or v2 (32-bit `net_id`, `#093`) cinema wire payload."""
    if len(data) < 48:
        raise Error("Cinema wire frame too short")
    if _sf_get_u32_le(data, 0) != CINEMA_WIRE_MAGIC:
        raise Error("Invalid FCIN cinema frame magic")
    var ver = _sf_get_u16_le(data, 4)
    if ver != CINEMA_WIRE_VERSION_V1 and ver != CINEMA_WIRE_VERSION:
        raise Error("Unsupported FCIN cinema wire version")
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
        if cur + n_ent * 20 > len(data):
            raise Error("Truncated FCIN v2 entity delta payload")
        if cur + n_ent * 20 + ck_len > len(data):
            raise Error("Truncated FCIN v2 checkpoint payload")
        for _ in range(n_ent):
            var nid32 = _sf_get_u32_le(data, cur)
            var x = _sf_get_f32_le(data, cur + 4)
            var y = _sf_get_f32_le(data, cur + 8)
            var z = _sf_get_f32_le(data, cur + 12)
            var yaw = Float32(_sf_get_i16_le(data, cur + 16)) * Float32(1.0 / 4096.0)
            var anim = data[cur + 18]
            var efl = data[cur + 19]
            cur += 20
            f.entities.append(CinemaEntityDelta.from_net_id32(nid32, Vec3(x, y, z), yaw, anim, efl))
        if ck_len > 0:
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
                cw.u32(e.full_net_id())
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

        var net_ids = List[UInt32]()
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
                var fid = ent.full_net_id()
                var found = -1
                for ni in range(len(net_ids)):
                    if net_ids[ni] == fid:
                        found = ni
                        break
                if found < 0:
                    if len(net_ids) >= max(1, max_tracks):
                        continue
                    found = len(net_ids)
                    net_ids.append(fid)
                    tracks.append(GhostTrack("entity_" + String(fid), self.tick_hz, seed))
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


@always_inline
def _sf_quat_to_yaw(q: Quat) -> Float32:
    var siny = Float32(2.0) * (q.w * q.y + q.x * q.z)
    var cosy = Float32(1.0) - Float32(2.0) * (q.y * q.y + q.z * q.z)
    return _sf_fin(det_atan2(siny, cosy), Float32(0.0))


struct SpectatorFanoutChannel(Movable):
    """O(1)-encode ring-buffer broadcast channel supporting 200+ concurrent read-only spectators
    with 30 s 3D DVR scrub/rewind, `#ghost=` clipping, and 'Fork Here' timeline exports."""
    var max_spectators: Int
    var spectators: List[SpectatorSlot]
    var active_count: Int
    var next_spectator_id: Int
    var dvr: DvrRingBuffer
    var required_room_token: UInt64
    var rejected_room_tokens: Int
    var total_ticks_encoded: Int
    var total_fanout_deliveries: UInt64
    var total_backpressure_drops: UInt64
    var total_forks_minted: Int
    var total_forks_provisioned: Int
    var total_clips_exported: Int
    var total_ws_commands_handled: Int
    var last_clip_ghost_hash: String
    var last_fork_room_code: String
    var last_broadcast_wire_bytes: Int
    var last_broadcast_ws_bytes: Int
    var pending_forks: List[TimelineForkSnapshot]
    var fork_blobs: Dict[String, List[UInt8]]
    var fork_blob_keys: List[String]

    def __init__(
        out self,
        max_spectators: Int = SPECTATOR_DEFAULT_MAX,
        dvr_capacity_ticks: Int = DVR_DEFAULT_CAPACITY_TICKS,
        tick_hz: Int = DVR_DEFAULT_HZ,
        required_room_token: UInt64 = 0,
    ):
        var cap = max(1, min(SPECTATOR_HARD_CAP, max_spectators))
        self.max_spectators = cap
        self.spectators = List[SpectatorSlot](capacity=cap)
        for _ in range(cap):
            self.spectators.append(SpectatorSlot())
        self.active_count = 0
        self.next_spectator_id = 1
        self.dvr = DvrRingBuffer(capacity=dvr_capacity_ticks, tick_hz=tick_hz)
        self.required_room_token = required_room_token
        self.rejected_room_tokens = 0
        self.total_ticks_encoded = 0
        self.total_fanout_deliveries = 0
        self.total_backpressure_drops = 0
        self.total_forks_minted = 0
        self.total_forks_provisioned = 0
        self.total_clips_exported = 0
        self.total_ws_commands_handled = 0
        self.last_clip_ghost_hash = String()
        self.last_fork_room_code = String()
        self.last_broadcast_wire_bytes = 0
        self.last_broadcast_ws_bytes = 0
        self.pending_forks = List[TimelineForkSnapshot]()
        self.fork_blobs = Dict[String, List[UInt8]]()
        self.fork_blob_keys = List[String]()

    def _record_fork(mut self, fork: TimelineForkSnapshot):
        """Queues a minted `TimelineForkSnapshot` (bounded) and caches its packed `FFRK` blob for lookup (`#093`)."""
        var code = fork.fork_room_code
        self.last_fork_room_code = code
        if len(self.pending_forks) >= SPECTATOR_MAX_PENDING_FORKS:
            _ = self.pending_forks.pop(0)
        self.pending_forks.append(fork.copy())
        if code.byte_length() > 0:
            var existed = Bool(self.fork_blobs.get(code))
            self.fork_blobs[code] = pack_timeline_fork(fork)
            if not existed:
                if len(self.fork_blob_keys) >= SPECTATOR_MAX_FORK_BLOBS:
                    var old_key = self.fork_blob_keys.pop(0)
                    _ = self.fork_blobs.pop(old_key, List[UInt8]())
                self.fork_blob_keys.append(code)

    def drain_pending_forks(mut self) -> List[TimelineForkSnapshot]:
        """Drains and returns all queued `TimelineForkSnapshot`s awaiting `RoomDirectoryRelay.provision_room`."""
        var out = self.pending_forks.copy()
        self.pending_forks.clear()
        return out^

    def fork_blob(self, room_code: String) -> Tuple[Bool, List[UInt8]]:
        """Returns `(True, packed_ffrk_bytes)` for a previously minted fork `room_code`, or `(False, empty)`."""
        var hit = self.fork_blobs.get(room_code)
        if hit:
            return (True, hit.value().copy())
        return (False, List[UInt8]())

    def set_required_room_token(mut self, token: UInt64):
        """Sets the required `room_token` (`0` disables enforcement; non-zero enforces exact match)."""
        self.required_room_token = token

    def add_spectator(
        mut self,
        room_token: UInt64 = 0,
        ws_endpoint: NetEndpoint = NetEndpoint(),
        has_ws_endpoint: Bool = False,
        tx_budget_bytes: Int = SPECTATOR_DEFAULT_TX_BUDGET_BYTES,
    ) -> Int:
        """Subscribes a read-only spectator (up to `max_spectators` >= 200); returns `spectator_id` or `-1`."""
        if self.required_room_token != UInt64(0) and room_token != self.required_room_token:
            self.rejected_room_tokens += 1
            return -1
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
        self._record_fork(fork)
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
                CinemaEntityDelta.from_net_id32(
                    UInt32(u.net_id & 0xFFFFFFFF),
                    u.pos,
                    _sf_quat_to_yaw(u.rot),
                    u.tier,
                    UInt8(u.state_flags & UInt32(0xFF)),
                )
            )
        return self.publish_live_frame(frame^)

    def find_spectator_by_endpoint(self, ep: NetEndpoint) -> Int:
        """Returns the `spectator_id` bound to WebSocket endpoint `ep`, or `-1` if not subscribed."""
        for i in range(self.max_spectators):
            if self.spectators[i].active and self.spectators[i].has_ws_endpoint and self.spectators[i].ws_endpoint == ep:
                return self.spectators[i].spectator_id
        return -1

    @staticmethod
    def _erase_prefix_bytes(mut buf: List[UInt8], n: Int):
        if n <= 0:
            return
        if n >= len(buf):
            buf.clear()
            return
        var rem = len(buf) - n
        for i in range(rem):
            buf[i] = buf[i + n]
        buf.resize(rem, UInt8(0))

    def poll_web_bridge[U: NetTransport & Deinitable](
        mut self,
        mut gw: WebBridgeGateway[U],
        pump_ws: Bool = True,
    ) -> Int:
        """Polls `gw.ws` for incoming browser spectator join/leave messages and 3D DVR control
        commands (`dvr_seek`, `dvr_rewind`, `dvr_live`, `dvr_speed`, `clip_ghost`, `fork_here`),
        preserving all non-spectator text & binary frames for `gw.poll()` (`#093`)."""
        var handled = 0

        # 1. Optionally pump raw TCP/virtual RFC 6455 frames, decoding WS_OP_TEXT/control frames
        #    while leaving WS_OP_BINARY payloads untouched in `rx_buf` for `gw.poll()`.
        if pump_ws:
            gw.ws._accept_and_read_tcp()
            for slot in range(len(gw.ws.conns)):
                if not gw.ws.conns[slot].active:
                    continue
                if not gw.ws.conns[slot].upgraded:
                    var hs = ws_parse_handshake_request(gw.ws.conns[slot].rx_buf)
                    if hs.header_bytes > 0:
                        Self._erase_prefix_bytes(gw.ws.conns[slot].rx_buf, hs.header_bytes)
                        if hs.valid:
                            gw.ws.conns[slot].upgraded = True
                            gw.ws.conns[slot].room_code = hs.room_code
                            var resp = ws_build_handshake_response(hs.sec_key, hs.subprotocol)
                            if not gw.ws._append_tx(slot, resp):
                                gw.ws._close_conn(slot)
                                continue
                            gw.ws._flush_conn_tx(slot)
                        else:
                            gw.ws.protocol_errors += 1
                            gw.ws._close_conn(slot)
                            continue
                    else:
                        continue
                while len(gw.ws.conns[slot].rx_buf) >= 2:
                    var fr = ws_decode_frame(gw.ws.conns[slot].rx_buf, 0, require_masked=True)
                    if fr.status == WS_DECODE_ERROR:
                        gw.ws.protocol_errors += 1
                        gw.ws._close_conn(slot)
                        break
                    if fr.status != WS_DECODE_OK:
                        break
                    if fr.opcode == WS_OP_TEXT and fr.fin:
                        Self._erase_prefix_bytes(gw.ws.conns[slot].rx_buf, fr.consumed)
                        gw.ws.frames_received += 1
                        if len(gw.ws.conns[slot].text_inbox) < WS_MAX_TEXT_INBOX:
                            gw.ws.conns[slot].text_inbox.append(String(unsafe_from_utf8=fr.payload))
                    elif fr.opcode == WS_OP_PING:
                        Self._erase_prefix_bytes(gw.ws.conns[slot].rx_buf, fr.consumed)
                        var pong = ws_encode_frame(WS_OP_PONG, fr.payload, True, False, 0)
                        if gw.ws._append_tx(slot, pong):
                            gw.ws._flush_conn_tx(slot)
                            gw.ws.pongs_sent += 1
                    elif fr.opcode == WS_OP_CLOSE:
                        Self._erase_prefix_bytes(gw.ws.conns[slot].rx_buf, fr.consumed)
                        var cf = ws_encode_frame(WS_OP_CLOSE, List[UInt8](), True, False, 0)
                        if gw.ws._append_tx(slot, cf):
                            gw.ws._flush_conn_tx(slot)
                        gw.ws._close_conn(slot)
                        break
                    else:
                        # Leave binary / continuation frames untouched for `gw.poll()`
                        break

        # 2. Reclaim spectator slots whose WebSocket connection closed
        for i in range(self.max_spectators):
            if not self.spectators[i].active or not self.spectators[i].has_ws_endpoint:
                continue
            var alive = False
            var ep = self.spectators[i].ws_endpoint
            for slot in range(len(gw.ws.conns)):
                if gw.ws.conns[slot].active and gw.ws.conns[slot].endpoint == ep:
                    alive = True
                    break
            if not alive:
                self.spectators[i] = SpectatorSlot()
                self.active_count = max(0, self.active_count - 1)

        # 3. Parse incoming JSON text messages for spectator join/leave & DVR control commands
        for slot in range(len(gw.ws.conns)):
            if not gw.ws.conns[slot].active or not gw.ws.conns[slot].upgraded:
                continue
            if len(gw.ws.conns[slot].text_inbox) == 0:
                continue
            var ep = gw.ws.conns[slot].endpoint
            var msgs = gw.ws.drain_text_messages(slot)
            var passthrough = List[String]()
            for m in range(len(msgs)):
                var txt = msgs[m]
                var tb = txt.as_bytes()
                var raw = List[UInt8](capacity=len(tb))
                for bi in range(len(tb)):
                    raw.append(tb[bi])
                var doc = parse_json(raw)
                if not doc.valid or doc.root < 0:
                    passthrough.append(txt)
                    continue
                var root = doc.root
                var cmd = doc.text(doc.object_get(root, "type"), "")
                if cmd.byte_length() == 0:
                    cmd = doc.text(doc.object_get(root, "cmd"), "")
                var is_spec_join = cmd == "spectator_join" or (
                    cmd == "join"
                    and (
                        doc.text(doc.object_get(root, "role"), "") == "spectator"
                        or doc.boolean(doc.object_get(root, "spectator"), False)
                    )
                )
                if is_spec_join:
                    var sid = self.find_spectator_by_endpoint(ep)
                    var tok = UInt64(max(0, doc.integer(doc.object_get(root, "room_token"), 0)))
                    var rc_str = doc.text(doc.object_get(root, "room"), "")
                    if rc_str.byte_length() == 0 and gw.ws.conns[slot].room_code.byte_length() >= 6:
                        rc_str = gw.ws.conns[slot].room_code
                    if tok == UInt64(0) and rc_str.byte_length() >= 6:
                        var parsed_rc = RoomCode.parse(rc_str)
                        if parsed_rc[0]:
                            tok = parsed_rc[1].session_token()
                    if sid < 0:
                        sid = self.add_spectator(room_token=tok, ws_endpoint=ep, has_ws_endpoint=True)
                    if sid < 0:
                        var reason = (
                            "invalid_room_token"
                            if (self.required_room_token != UInt64(0) and tok != self.required_room_token)
                            else "room_full"
                        )
                        _ = gw.ws.send_text(
                            ep, '{"type":"spectator_rejected","reason":"' + reason + '"}'
                        )
                        handled += 1
                        continue
                    var resp = (
                        '{"type":"spectator_joined","spectator_id":'
                        + String(sid)
                        + ',"latest_tick":'
                        + String(self.dvr.latest_tick)
                        + ',"oldest_tick":'
                        + String(self.dvr.oldest_tick)
                        + "}"
                    )
                    _ = gw.ws.send_text(ep, resp)
                    handled += 1
                    continue

                if cmd == "spectator_leave" or cmd == "leave":
                    var sid = self.find_spectator_by_endpoint(ep)
                    if sid >= 0:
                        _ = self.remove_spectator(sid)
                        _ = gw.ws.send_text(
                            ep, '{"type":"spectator_left","spectator_id":' + String(sid) + "}"
                        )
                        handled += 1
                        continue
                    if cmd == "spectator_leave":
                        handled += 1
                        continue
                    passthrough.append(txt)
                    continue

                var is_dvr_cmd = (
                    cmd == "dvr_seek"
                    or cmd == "dvr_rewind"
                    or cmd == "dvr_live"
                    or cmd == "dvr_speed"
                    or cmd == "clip_ghost"
                    or cmd == "fork_here"
                )
                if not is_dvr_cmd:
                    passthrough.append(txt)
                    continue

                var sid = self.find_spectator_by_endpoint(ep)
                if sid < 0:
                    var explicit_sid = doc.integer(doc.object_get(root, "spectator_id"), -1)
                    var explicit_idx = self._find_slot(explicit_sid) if explicit_sid >= 0 else -1
                    if explicit_idx >= 0 and (
                        self.required_room_token == UInt64(0)
                        or self.spectators[explicit_idx].room_token == self.required_room_token
                    ):
                        sid = explicit_sid
                    else:
                        var cmd_tok = UInt64(max(0, doc.integer(doc.object_get(root, "room_token"), 0)))
                        var cmd_rc = doc.text(doc.object_get(root, "room"), "")
                        if cmd_rc.byte_length() == 0 and gw.ws.conns[slot].room_code.byte_length() >= 6:
                            cmd_rc = gw.ws.conns[slot].room_code
                        if cmd_tok == UInt64(0) and cmd_rc.byte_length() >= 6:
                            var parsed_cmd_rc = RoomCode.parse(cmd_rc)
                            if parsed_cmd_rc[0]:
                                cmd_tok = parsed_cmd_rc[1].session_token()
                        sid = self.add_spectator(room_token=cmd_tok, ws_endpoint=ep, has_ws_endpoint=True)
                if sid < 0:
                    _ = gw.ws.send_text(
                        ep, '{"type":"spectator_rejected","reason":"invalid_room_token"}'
                    )
                    handled += 1
                    continue

                if cmd == "dvr_seek":
                    var req_tick = doc.integer(doc.object_get(root, "tick"), self.dvr.latest_tick)
                    var clamped = self.seek_spectator(sid, req_tick)
                    _ = gw.ws.send_text(
                        ep,
                        '{"type":"dvr_state","cmd":"dvr_seek","spectator_id":'
                        + String(sid)
                        + ',"tick":'
                        + String(clamped)
                        + ',"is_live":false}',
                    )
                    handled += 1
                elif cmd == "dvr_rewind":
                    var ticks_node = doc.object_get(root, "ticks")
                    var clamped: Int
                    if ticks_node >= 0:
                        var dt_ticks = max(0, doc.integer(ticks_node, 0))
                        var sidx = self._find_slot(sid)
                        var cur_tk = (
                            self.dvr.latest_tick
                            if (sidx < 0 or self.spectators[sidx].is_live)
                            else self.spectators[sidx].dvr_cursor_tick
                        )
                        clamped = self.seek_spectator(sid, cur_tk - dt_ticks)
                    else:
                        var sec_node = doc.object_get(root, "seconds")
                        if sec_node < 0:
                            sec_node = doc.object_get(root, "sec")
                        var sec = Float32(doc.number(sec_node, 5.0))
                        clamped = self.rewind_spectator(sid, sec)
                    _ = gw.ws.send_text(
                        ep,
                        '{"type":"dvr_state","cmd":"dvr_rewind","spectator_id":'
                        + String(sid)
                        + ',"tick":'
                        + String(clamped)
                        + ',"is_live":false}',
                    )
                    handled += 1
                elif cmd == "dvr_live":
                    _ = self.return_spectator_to_live(sid)
                    _ = gw.ws.send_text(
                        ep,
                        '{"type":"dvr_state","cmd":"dvr_live","spectator_id":'
                        + String(sid)
                        + ',"tick":'
                        + String(self.dvr.latest_tick)
                        + ',"is_live":true}',
                    )
                    handled += 1
                elif cmd == "dvr_speed":
                    var spd = Float32(doc.number(doc.object_get(root, "speed"), 1.0))
                    _ = self.set_spectator_speed(sid, spd)
                    _ = gw.ws.send_text(
                        ep,
                        '{"type":"dvr_state","cmd":"dvr_speed","spectator_id":'
                        + String(sid)
                        + ',"speed":'
                        + String(Float64(spd))
                        + "}",
                    )
                    handled += 1
                elif cmd == "clip_ghost":
                    var slot_idx = self._find_slot(sid)
                    var cur_t = (
                        self.spectators[slot_idx].dvr_cursor_tick
                        if (slot_idx >= 0 and not self.spectators[slot_idx].is_live)
                        else self.dvr.latest_tick
                    )
                    var end_t = doc.integer(doc.object_get(root, "end_tick"), cur_t)
                    var start_t = doc.integer(
                        doc.object_get(root, "start_tick"), max(self.dvr.oldest_tick, end_t - 100)
                    )
                    var max_tr = doc.integer(doc.object_get(root, "max_tracks"), 4)
                    var seed_v = UInt32(max(0, doc.integer(doc.object_get(root, "seed"), 1337)))
                    try:
                        var clip = self.dvr.export_ghost_clip(start_t, end_t, max_tr, seed_v)
                        self.total_clips_exported += 1
                        self.last_clip_ghost_hash = clip[1]
                        _ = gw.ws.send_text(
                            ep,
                            '{"type":"clip_ghost","spectator_id":'
                            + String(sid)
                            + ',"bytes":'
                            + String(len(clip[0]))
                            + ',"ghost_hash":"'
                            + clip[1]
                            + '"}',
                        )
                    except:
                        _ = gw.ws.send_text(
                            ep, '{"type":"clip_ghost","spectator_id":' + String(sid) + ',"error":"empty_dvr"}'
                        )
                    handled += 1
                elif cmd == "fork_here":
                    var seed_node = doc.object_get(root, "remix_seed")
                    if seed_node < 0:
                        seed_node = doc.object_get(root, "seed")
                    var seed_v = UInt32(max(0, doc.integer(seed_node, 1337)))
                    var tick_node = doc.object_get(root, "tick")
                    try:
                        var fork: TimelineForkSnapshot
                        if tick_node >= 0:
                            var req_t = doc.integer(tick_node, self.dvr.latest_tick)
                            fork = self.dvr.fork_timeline_at_tick(req_t, seed_v, sid)
                            self.total_forks_minted += 1
                            self._record_fork(fork)
                        else:
                            fork = self.fork_spectator_here(sid, seed_v)
                        self.last_fork_room_code = fork.fork_room_code
                        _ = gw.ws.send_text(
                            ep,
                            '{"type":"fork_here","spectator_id":'
                            + String(sid)
                            + ',"room_code":"'
                            + fork.fork_room_code
                            + '","source_tick":'
                            + String(fork.source_tick)
                            + ',"keyframe_tick":'
                            + String(fork.keyframe_tick)
                            + ',"trailing_deltas":'
                            + String(fork.trailing_delta_count)
                            + "}",
                        )
                    except:
                        _ = gw.ws.send_text(
                            ep, '{"type":"fork_here","spectator_id":' + String(sid) + ',"error":"empty_dvr"}'
                        )
                    handled += 1

            # Restore non-spectator text frames (e.g. player join, WebRTC offer/answer/ICE) for `gw.poll()`
            for pi in range(len(passthrough)):
                if len(gw.ws.conns[slot].text_inbox) < WS_MAX_TEXT_INBOX:
                    gw.ws.conns[slot].text_inbox.append(passthrough[pi])

        self.total_ws_commands_handled += handled
        return handled
