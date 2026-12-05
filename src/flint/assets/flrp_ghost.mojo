"""Unified `.flrp` V4 Ghost & Replay Codec (`flint.assets.flrp_ghost`).

Bridges native `RollbackSession` / `FlintReplayStream` and browser `#ghost=` embeds
using one deterministic binary + JSON-envelope wire format:
  - Binary `.flrp` V1 (`"FLRP"`, v1): single-track quantized (10 B/sample) or float (20 B/sample)
  - Binary `.flrp` V4 (`"FLRP"`, v4): multi-track named ghost poses (1..4+ tracks)
  - JSON envelope (`{"format":"flrp","version":4,"fps":...,"seed":...,"tracks":[...],"samples":[...]}`)
  - URL-safe `#ghost=` hash codec (`r.<b64url>` raw or `z.<b64url>` RFC 1950 zlib deflate)
    honoring the 16 KB (`MAX_GHOST_URL_BYTES`) URL cap
  - Shortest-arc yaw interpolation (`wrap_angle_pi`) and player-vs-ghost split timing
    (`delta_sec = ghost_elapsed - player_elapsed`, `>= 0` ahead, `< 0` behind).
"""
from std.math import isfinite, max, min
from flint.assets.image import inflate_zlib
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote
from flint.core.detmath import det_atan2, det_cos, det_sin, f32_bits, f32_from_bits
from flint.core.math import Vec3

comptime FLRP_GHOST_VERSION_V1: UInt16 = 1
comptime FLRP_GHOST_VERSION_V4: UInt16 = 4
comptime FLRP_FLAG_QUANTIZED: UInt16 = 1
comptime FLRP_FLAG_HAS_TRACK_NAMES: UInt16 = 2
comptime MAX_GHOST_URL_BYTES: Int = 16384


@always_inline
def _sanitize_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def wrap_angle_pi(rad: Float32) -> Float32:
    """Wraps an angle delta in radians into `[-pi, pi]` for shortest-arc yaw interpolation."""
    var r = _sanitize_f32(rad, Float32(0.0))
    return det_atan2(det_sin(r), det_cos(r))


@fieldwise_init
struct GhostPoseSample(Copyable, Movable, ImplicitlyCopyable):
    """Single timestamped 3D pose `(time_sec, x, y, z, yaw_rad)` on a ghost track."""
    var time_sec: Float32
    var x: Float32
    var y: Float32
    var z: Float32
    var yaw: Float32


@fieldwise_init
struct GhostSplitSample(Copyable, Movable, ImplicitlyCopyable):
    """Interpolated ghost pose + player-vs-ghost race split (`delta_sec = ghost_elapsed - player_elapsed`)."""
    var time_sec: Float32
    var duration: Float32
    var x: Float32
    var y: Float32
    var z: Float32
    var yaw: Float32
    var ghost_elapsed: Float32
    var player_elapsed: Float32
    var delta_sec: Float32


struct GhostTrack(Copyable, Movable):
    """Named ghost pose track compatible with `.flrp` V1, `.flrp` V4, and `#ghost=` URLs."""
    var name: String
    var fps: Int
    var seed: UInt32
    var samples: List[GhostPoseSample]

    def __init__(out self, name: String = "ghost", fps: Int = 10, seed: UInt32 = 0):
        self.name = name
        self.fps = max(1, fps)
        self.seed = seed
        self.samples = List[GhostPoseSample]()

    def clear(mut self):
        self.samples.clear()

    def record(mut self, time_sec: Float32, pos: Vec3, yaw: Float32):
        var t = max(Float32(0.0), _sanitize_f32(time_sec, Float32(0.0)))
        self.samples.append(
            GhostPoseSample(
                t,
                _sanitize_f32(pos.x),
                _sanitize_f32(pos.y),
                _sanitize_f32(pos.z),
                _sanitize_f32(yaw),
            )
        )

    def duration(self) -> Float32:
        var n = len(self.samples)
        if n == 0:
            return Float32(0.0)
        return max(Float32(0.001), self.samples[n - 1].time_sec)

    def sample_at(self, time_sec: Float32) -> GhostPoseSample:
        """Evaluates the track at `time_sec` (looping) with shortest-arc yaw interpolation."""
        var n = len(self.samples)
        if n == 0:
            return GhostPoseSample(0.0, 0.0, 0.0, 0.0, 0.0)
        if n == 1:
            return self.samples[0]
        var dur = self.duration()
        var t = _sanitize_f32(time_sec, Float32(0.0))
        while t < Float32(0.0):
            t += dur
        while t >= dur:
            t -= dur
        var lo = 0
        var hi = n - 1
        while lo + 1 < hi:
            var mid = (lo + hi) >> 1
            if self.samples[mid].time_sec <= t:
                lo = mid
            else:
                hi = mid
        var a = self.samples[lo]
        var b = self.samples[min(n - 1, lo + 1)]
        var span = max(Float32(1.0e-5), b.time_sec - a.time_sec)
        var u = max(Float32(0.0), min(Float32(1.0), (t - a.time_sec) / span))
        var dyaw = wrap_angle_pi(b.yaw - a.yaw)
        return GhostPoseSample(
            t,
            a.x + (b.x - a.x) * u,
            a.y + (b.y - a.y) * u,
            a.z + (b.z - a.z) * u,
            a.yaw + dyaw * u,
        )

    def project_elapsed(self, player_pos: Vec3, fallback_time: Float32) -> Float32:
        """Projects `player_pos` onto the nearest ghost polyline segment and returns `ghost_elapsed`."""
        var n = len(self.samples)
        if n < 2:
            return fallback_time
        var px = _sanitize_f32(player_pos.x)
        var py = _sanitize_f32(player_pos.y)
        var pz = _sanitize_f32(player_pos.z)
        var best_d2 = Float32(1.0e30)
        var best_t = fallback_time
        for i in range(n - 1):
            var a = self.samples[i]
            var b = self.samples[i + 1]
            var dx = b.x - a.x
            var dy = b.y - a.y
            var dz = b.z - a.z
            var len2 = dx * dx + dy * dy + dz * dz
            var s = Float32(0.0)
            if len2 > Float32(1.0e-8):
                s = ((px - a.x) * dx + (py - a.y) * dy + (pz - a.z) * dz) / len2
                s = max(Float32(0.0), min(Float32(1.0), s))
            var cx = a.x + dx * s
            var cy = a.y + dy * s
            var cz = a.z + dz * s
            var ex = px - cx
            var ey = py - cy
            var ez = pz - cz
            var d2 = ex * ex + ey * ey + ez * ez
            if d2 < best_d2:
                best_d2 = d2
                best_t = a.time_sec + (b.time_sec - a.time_sec) * s
        return best_t

    def sample_split(
        self,
        time_sec: Float32,
        player_pos: Vec3,
        player_elapsed: Float32,
    ) -> GhostSplitSample:
        """Samples the ghost pose and computes `delta_sec = ghost_elapsed - player_elapsed`."""
        var pose = self.sample_at(time_sec)
        var dur = self.duration()
        var ghost_elapsed = self.project_elapsed(player_pos, pose.time_sec)
        var p_elapsed = _sanitize_f32(player_elapsed, pose.time_sec)
        return GhostSplitSample(
            pose.time_sec,
            dur,
            pose.x,
            pose.y,
            pose.z,
            pose.yaw,
            ghost_elapsed,
            p_elapsed,
            ghost_elapsed - p_elapsed,
        )


# ==============================================================================
# Little-endian binary helpers
# ==============================================================================

@always_inline
def _push_u16_le(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _push_i16_le(mut buf: List[UInt8], v: Int):
    var clamped = max(-32768, min(32767, v))
    var raw = UInt16(clamped & 0xFFFF)
    _push_u16_le(buf, raw)


@always_inline
def _push_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _push_f32_le(mut buf: List[UInt8], v: Float32):
    _push_u32_le(buf, f32_bits(v))


@always_inline
def _read_u16_le(data: List[UInt8], off: Int) -> UInt16:
    return UInt16(data[off]) | (UInt16(data[off + 1]) << 8)


@always_inline
def _read_i16_le(data: List[UInt8], off: Int) -> Int:
    var u = Int(_read_u16_le(data, off))
    return u - 65536 if u >= 32768 else u


@always_inline
def _read_u32_le(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << 8)
        | (UInt32(data[off + 2]) << 16)
        | (UInt32(data[off + 3]) << 24)
    )


@always_inline
def _round_to_int(v: Float64) -> Int:
    if v >= 0.0:
        return Int(v + 0.5)
    return -Int(-v + 0.5)


def _encode_samples_into(mut out: List[UInt8], samples: List[GhostPoseSample], quantized: Bool):
    var n = len(samples)
    if quantized:
        var prev_ms = 0
        for i in range(n):
            var s = samples[i]
            var t_ms = max(0, _round_to_int(Float64(s.time_sec) * 1000.0))
            var dt_ms = t_ms if i == 0 else max(0, min(65535, t_ms - prev_ms))
            prev_ms = t_ms
            _push_u16_le(out, UInt16(dt_ms))
            _push_i16_le(out, _round_to_int(Float64(s.x) * 256.0))
            _push_i16_le(out, _round_to_int(Float64(s.y) * 256.0))
            _push_i16_le(out, _round_to_int(Float64(s.z) * 256.0))
            _push_i16_le(out, _round_to_int(Float64(s.yaw) * 4096.0))
    else:
        for i in range(n):
            var s = samples[i]
            _push_f32_le(out, s.time_sec)
            _push_f32_le(out, s.x)
            _push_f32_le(out, s.y)
            _push_f32_le(out, s.z)
            _push_f32_le(out, s.yaw)


def _decode_samples_from(
    data: List[UInt8],
    mut cursor: Int,
    count: Int,
    quantized: Bool,
) raises -> List[GhostPoseSample]:
    var out = List[GhostPoseSample](capacity=count)
    if quantized:
        if cursor + count * 10 > len(data):
            raise Error("Truncated quantized FLRP payload")
        var cur_ms = 0
        for _ in range(count):
            var dt_ms = Int(_read_u16_le(data, cursor))
            var qx = _read_i16_le(data, cursor + 2)
            var qy = _read_i16_le(data, cursor + 4)
            var qz = _read_i16_le(data, cursor + 6)
            var qyaw = _read_i16_le(data, cursor + 8)
            cursor += 10
            cur_ms += dt_ms
            out.append(
                GhostPoseSample(
                    Float32(Float64(cur_ms) / 1000.0),
                    Float32(Float64(qx) / 256.0),
                    Float32(Float64(qy) / 256.0),
                    Float32(Float64(qz) / 256.0),
                    Float32(Float64(qyaw) / 4096.0),
                )
            )
    else:
        if cursor + count * 20 > len(data):
            raise Error("Truncated float FLRP payload")
        for _ in range(count):
            var t = f32_from_bits(_read_u32_le(data, cursor))
            var x = f32_from_bits(_read_u32_le(data, cursor + 4))
            var y = f32_from_bits(_read_u32_le(data, cursor + 8))
            var z = f32_from_bits(_read_u32_le(data, cursor + 12))
            var yaw = f32_from_bits(_read_u32_le(data, cursor + 16))
            cursor += 20
            out.append(GhostPoseSample(t, x, y, z, yaw))
    return out^


# ==============================================================================
# Binary `.flrp` V1 & V4 Codecs
# ==============================================================================

def encode_flrp_ghost_v1(
    track: GhostTrack,
    quantized: Bool = True,
    max_bytes: Int = MAX_GHOST_URL_BYTES,
) raises -> List[UInt8]:
    """Encodes a single `GhostTrack` into compact binary `.flrp` V1 (wire-compatible with `sketch_hosted.py`)."""
    var n = len(track.samples)
    if n > 65535:
        raise Error("FLRP v1 supports at most 65535 samples")
    var flags = FLRP_FLAG_QUANTIZED if quantized else UInt16(0)
    var stride = 10 if quantized else 20
    var out = List[UInt8](capacity=16 + n * stride)
    out.append(UInt8(0x46))  # 'F'
    out.append(UInt8(0x4C))  # 'L'
    out.append(UInt8(0x52))  # 'R'
    out.append(UInt8(0x50))  # 'P'
    _push_u16_le(out, FLRP_GHOST_VERSION_V1)
    _push_u16_le(out, flags)
    _push_u16_le(out, UInt16(max(1, min(65535, track.fps))))
    _push_u16_le(out, UInt16(n))
    _push_u32_le(out, track.seed)
    _encode_samples_into(out, track.samples, quantized)
    if max_bytes > 0 and len(out) > max_bytes:
        raise Error("FLRP v1 ghost payload exceeds URL cap")
    return out^


def encode_flrp_ghost_v4(
    tracks: List[GhostTrack],
    quantized: Bool = True,
    max_bytes: Int = MAX_GHOST_URL_BYTES,
) raises -> List[UInt8]:
    """Encodes 1..N named `GhostTrack`s into unified binary `.flrp` V4."""
    var track_count = len(tracks)
    if track_count > 65535:
        raise Error("FLRP v4 supports at most 65535 tracks")
    var fps = max(1, tracks[0].fps) if track_count > 0 else 10
    var seed = tracks[0].seed if track_count > 0 else UInt32(0)
    var flags = (FLRP_FLAG_QUANTIZED if quantized else UInt16(0)) | FLRP_FLAG_HAS_TRACK_NAMES
    var out = List[UInt8](capacity=64 + track_count * 128)
    out.append(UInt8(0x46))  # 'F'
    out.append(UInt8(0x4C))  # 'L'
    out.append(UInt8(0x52))  # 'R'
    out.append(UInt8(0x50))  # 'P'
    _push_u16_le(out, FLRP_GHOST_VERSION_V4)
    _push_u16_le(out, flags)
    _push_u16_le(out, UInt16(min(65535, fps)))
    _push_u16_le(out, UInt16(track_count))
    _push_u32_le(out, seed)
    for ti in range(track_count):
        ref tr = tracks[ti]
        var name_bytes = tr.name.as_bytes()
        var name_len = min(255, len(name_bytes))
        var sc = len(tr.samples)
        if sc > 65535:
            raise Error("FLRP v4 track exceeds 65535 samples")
        _push_u16_le(out, UInt16(name_len))
        _push_u16_le(out, UInt16(sc))
        for ni in range(name_len):
            out.append(name_bytes[ni])
        _encode_samples_into(out, tr.samples, quantized)
    if max_bytes > 0 and len(out) > max_bytes:
        raise Error("FLRP v4 ghost payload exceeds URL cap")
    return out^


# ==============================================================================
# JSON-Envelope `.flrp` V4 Codec
# ==============================================================================

def _json_f32(v: Float32) -> String:
    return String(Float64(_sanitize_f32(v)))


def _serialize_samples_json(samples: List[GhostPoseSample]) -> String:
    var out = String("[")
    for i in range(len(samples)):
        if i > 0:
            out += ","
        var s = samples[i]
        out += (
            "["
            + _json_f32(s.time_sec)
            + ","
            + _json_f32(s.x)
            + ","
            + _json_f32(s.y)
            + ","
            + _json_f32(s.z)
            + ","
            + _json_f32(s.yaw)
            + "]"
        )
    out += "]"
    return out^


def encode_flrp_json_envelope(tracks: List[GhostTrack]) -> String:
    """Encodes unified `.flrp` V4 JSON envelope readable by native Mojo, Python, and browser."""
    var fps = max(1, tracks[0].fps) if len(tracks) > 0 else 10
    var seed = tracks[0].seed if len(tracks) > 0 else UInt32(0)
    var out = String('{"format":"flrp","version":4,"fps":')
    out += String(fps)
    out += ',"seed":' + String(seed)
    out += ',"tracks":['
    for ti in range(len(tracks)):
        if ti > 0:
            out += ","
        ref tr = tracks[ti]
        out += '{"name":' + json_quote(tr.name) + ',"samples":'
        out += _serialize_samples_json(tr.samples)
        out += "}"
    out += '],"samples":'
    if len(tracks) > 0:
        out += _serialize_samples_json(tracks[0].samples)
    else:
        out += "[]"
    out += "}"
    return out^


def decode_flrp_json_envelope(data: List[UInt8]) raises -> List[GhostTrack]:
    """Decodes a `.flrp` V4 JSON envelope into `List[GhostTrack]`."""
    var doc = parse_json(data)
    if not doc.valid or doc.root < 0:
        raise Error("Invalid FLRP JSON envelope")
    var fmt = doc.text(doc.object_get(doc.root, "format"), "flrp")
    if fmt != "flrp":
        raise Error("Unexpected FLRP JSON format: " + fmt)
    var fps = max(1, Int(doc.number(doc.object_get(doc.root, "fps"), 10.0)))
    var seed = UInt32(max(0, Int(doc.number(doc.object_get(doc.root, "seed"), 0.0))))

    var tracks_node = doc.object_get(doc.root, "tracks")
    var out = List[GhostTrack]()
    if tracks_node >= 0 and doc.array_size(tracks_node) > 0:
        var tn = doc.array_size(tracks_node)
        for ti in range(tn):
            var entry = doc.at(tracks_node, ti)
            var tname = doc.text(doc.object_get(entry, "name"), "ghost_" + String(ti))
            var samples_node = doc.object_get(entry, "samples")
            var tr = GhostTrack(tname, fps, seed)
            var sn = doc.array_size(samples_node)
            for si in range(sn):
                var row = doc.at(samples_node, si)
                if doc.array_size(row) >= 5:
                    tr.samples.append(
                        GhostPoseSample(
                            Float32(doc.number(doc.at(row, 0), 0.0)),
                            Float32(doc.number(doc.at(row, 1), 0.0)),
                            Float32(doc.number(doc.at(row, 2), 0.0)),
                            Float32(doc.number(doc.at(row, 3), 0.0)),
                            Float32(doc.number(doc.at(row, 4), 0.0)),
                        )
                    )
            out.append(tr^)
        return out^

    var samples_node = doc.object_get(doc.root, "samples")
    var tr = GhostTrack("ghost", fps, seed)
    var sn = doc.array_size(samples_node)
    for si in range(sn):
        var row = doc.at(samples_node, si)
        if doc.array_size(row) >= 5:
            tr.samples.append(
                GhostPoseSample(
                    Float32(doc.number(doc.at(row, 0), 0.0)),
                    Float32(doc.number(doc.at(row, 1), 0.0)),
                    Float32(doc.number(doc.at(row, 2), 0.0)),
                    Float32(doc.number(doc.at(row, 3), 0.0)),
                    Float32(doc.number(doc.at(row, 4), 0.0)),
                )
            )
    out.append(tr^)
    return out^


def decode_flrp_ghost(data: List[UInt8]) raises -> List[GhostTrack]:
    """Decodes binary `.flrp` V1, binary `.flrp` V4, or JSON-envelope `.flrp` payloads."""
    var n = len(data)
    if n == 0:
        raise Error("Empty FLRP payload")
    var first_non_ws = 0
    while first_non_ws < n and (
        data[first_non_ws] == 32
        or data[first_non_ws] == 9
        or data[first_non_ws] == 10
        or data[first_non_ws] == 13
    ):
        first_non_ws += 1
    if first_non_ws < n and data[first_non_ws] == 123:  # '{'
        return decode_flrp_json_envelope(data)

    if n < 16:
        raise Error("FLRP payload too short")
    if data[0] != 0x46 or data[1] != 0x4C or data[2] != 0x52 or data[3] != 0x50:
        raise Error("Invalid FLRP magic header")
    var ver = _read_u16_le(data, 4)
    var flags = _read_u16_le(data, 6)
    var tick_hz = max(1, Int(_read_u16_le(data, 8)))
    var count = Int(_read_u16_le(data, 10))
    var seed = _read_u32_le(data, 12)
    var quantized = (flags & FLRP_FLAG_QUANTIZED) != 0
    var cursor = 16

    if ver == FLRP_GHOST_VERSION_V1:
        var tr = GhostTrack("ghost", tick_hz, seed)
        tr.samples = _decode_samples_from(data, cursor, count, quantized)
        var out = List[GhostTrack](capacity=1)
        out.append(tr^)
        return out^

    if ver == FLRP_GHOST_VERSION_V4:
        var out = List[GhostTrack](capacity=count)
        for ti in range(count):
            if cursor + 4 > n:
                raise Error("Truncated FLRP v4 track header")
            var name_len = Int(_read_u16_le(data, cursor))
            var sample_count = Int(_read_u16_le(data, cursor + 2))
            cursor += 4
            if cursor + name_len > n:
                raise Error("Truncated FLRP v4 track name")
            var name_buf = List[UInt8](capacity=name_len)
            for ni in range(name_len):
                name_buf.append(data[cursor + ni])
            cursor += name_len
            var tname = String(unsafe_from_utf8=name_buf) if name_len > 0 else ("ghost_" + String(ti))
            var tr = GhostTrack(tname, tick_hz, seed)
            tr.samples = _decode_samples_from(data, cursor, sample_count, quantized)
            out.append(tr^)
        return out^

    raise Error("Unsupported FLRP version: " + String(ver))


# ==============================================================================
# Pure-Mojo Base64url + RFC 1950 Zlib `#ghost=` Hash Codec
# ==============================================================================

def _b64url_char(v: Int) -> UInt8:
    if v < 26:
        return UInt8(65 + v)  # A-Z
    if v < 52:
        return UInt8(97 + (v - 26))  # a-z
    if v < 62:
        return UInt8(48 + (v - 52))  # 0-9
    if v == 62:
        return UInt8(45)  # '-'
    return UInt8(95)  # '_'


def _b64url_val(c: UInt8) -> Int:
    if c >= 65 and c <= 90:
        return Int(c - 65)
    if c >= 97 and c <= 122:
        return Int(c - 97) + 26
    if c >= 48 and c <= 57:
        return Int(c - 48) + 52
    if c == 45 or c == 43:  # '-' or '+'
        return 62
    if c == 95 or c == 47:  # '_' or '/'
        return 63
    return -1


def b64url_encode(data: List[UInt8]) -> String:
    """Encodes bytes into unpadded URL-safe Base64 (`RFC 4648 §5`)."""
    var n = len(data)
    if n == 0:
        return String("")
    var out = List[UInt8](capacity=((n * 4) // 3) + 4)
    var i = 0
    while i + 2 < n:
        var triple = (Int(data[i]) << 16) | (Int(data[i + 1]) << 8) | Int(data[i + 2])
        out.append(_b64url_char((triple >> 18) & 63))
        out.append(_b64url_char((triple >> 12) & 63))
        out.append(_b64url_char((triple >> 6) & 63))
        out.append(_b64url_char(triple & 63))
        i += 3
    var rem = n - i
    if rem == 1:
        var v = Int(data[i]) << 16
        out.append(_b64url_char((v >> 18) & 63))
        out.append(_b64url_char((v >> 12) & 63))
    elif rem == 2:
        var v = (Int(data[i]) << 16) | (Int(data[i + 1]) << 8)
        out.append(_b64url_char((v >> 18) & 63))
        out.append(_b64url_char((v >> 12) & 63))
        out.append(_b64url_char((v >> 6) & 63))
    return String(unsafe_from_utf8=out)


def b64url_decode(encoded: String) raises -> List[UInt8]:
    """Decodes URL-safe (or standard) Base64 with or without `=` padding."""
    var raw = encoded.as_bytes()
    var vals = List[Int](capacity=len(raw))
    for i in range(len(raw)):
        var c = raw[i]
        if c == 61 or c == 32 or c == 10 or c == 13 or c == 9:
            continue
        var v = _b64url_val(c)
        if v < 0:
            raise Error("Invalid base64url character")
        vals.append(v)
    var n = len(vals)
    var out = List[UInt8](capacity=(n * 3) // 4 + 2)
    var i = 0
    while i + 3 < n:
        var triple = (vals[i] << 18) | (vals[i + 1] << 12) | (vals[i + 2] << 6) | vals[i + 3]
        out.append(UInt8((triple >> 16) & 0xFF))
        out.append(UInt8((triple >> 8) & 0xFF))
        out.append(UInt8(triple & 0xFF))
        i += 4
    var rem = n - i
    if rem == 2:
        var triple = (vals[i] << 18) | (vals[i + 1] << 12)
        out.append(UInt8((triple >> 16) & 0xFF))
    elif rem == 3:
        var triple = (vals[i] << 18) | (vals[i + 1] << 12) | (vals[i + 2] << 6)
        out.append(UInt8((triple >> 16) & 0xFF))
        out.append(UInt8((triple >> 8) & 0xFF))
    elif rem == 1:
        raise Error("Invalid truncated base64url length")
    return out^


def _extract_hash_ghost_token(hash_str: String) -> String:
    var b = hash_str.as_bytes()
    var s = 0
    var e = len(b)
    while s < e and (b[s] == 32 or b[s] == 9 or b[s] == 10 or b[s] == 13):
        s += 1
    while e > s and (b[e - 1] == 32 or b[e - 1] == 9 or b[e - 1] == 10 or b[e - 1] == 13):
        e -= 1
    if s < e and b[s] == 35:  # '#'
        s += 1
    # Check for `ghost=` key within `&`-delimited hash params.
    var cur = s
    while cur < e:
        var amp = cur
        while amp < e and b[amp] != 38:  # '&'
            amp += 1
        # Match "ghost=" (6 bytes)
        if (
            amp - cur >= 6
            and b[cur] == 103
            and b[cur + 1] == 104
            and b[cur + 2] == 111
            and b[cur + 3] == 115
            and b[cur + 4] == 116
            and b[cur + 5] == 61
        ):
            var tok = List[UInt8](capacity=amp - (cur + 6))
            for k in range(cur + 6, amp):
                tok.append(b[k])
            return String(unsafe_from_utf8=tok)
        cur = amp + 1
    var whole = List[UInt8](capacity=max(0, e - s))
    for k in range(s, e):
        whole.append(b[k])
    return String(unsafe_from_utf8=whole)


def encode_ghost_hash(
    flrp_bytes: List[UInt8],
    max_bytes: Int = MAX_GHOST_URL_BYTES,
) raises -> String:
    """Encodes raw `.flrp` bytes into a URL-safe `#ghost=` token (`r.<b64url>`) honoring the 16 KB cap."""
    if len(flrp_bytes) > max_bytes:
        raise Error("FLRP ghost exceeds 16 KB URL limit")
    return "r." + b64url_encode(flrp_bytes)


def decode_ghost_hash(
    hash_str: String,
    max_bytes: Int = MAX_GHOST_URL_BYTES,
) raises -> List[UInt8]:
    """Decodes a `#ghost=` URL hash (`z.<b64url>` zlib-deflated or `r.<b64url>` raw) to `.flrp` bytes."""
    var token = _extract_hash_ghost_token(hash_str)
    var tb = token.as_bytes()
    if len(tb) == 0:
        raise Error("Empty ghost hash token")
    var out: List[UInt8]
    if len(tb) >= 2 and tb[0] == 122 and tb[1] == 46:  # "z."
        var rest = List[UInt8](capacity=len(tb) - 2)
        for i in range(2, len(tb)):
            rest.append(tb[i])
        var comp = b64url_decode(String(unsafe_from_utf8=rest))
        out = inflate_zlib(comp, 0, max_bytes)
        if len(out) == 0 and len(comp) > 0:
            raise Error("Failed to inflate z.-compressed FLRP ghost token")
    elif len(tb) >= 2 and tb[0] == 114 and tb[1] == 46:  # "r."
        var rest = List[UInt8](capacity=len(tb) - 2)
        for i in range(2, len(tb)):
            rest.append(tb[i])
        out = b64url_decode(String(unsafe_from_utf8=rest))
    else:
        out = b64url_decode(token)
    if len(out) > max_bytes:
        raise Error("Decoded FLRP ghost exceeds 16 KB URL limit")
    return out^
