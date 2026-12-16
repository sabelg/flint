"""Quantized `.flclip` Animation Compression & Runtime Sampling (`flint.anim.clip_compress`).

Compresses raw Float32 `NativeAnimation` tracks into compact `.flclip` (`FLCL`) binary clips:
  - 48-bit Smallest-Three quaternions (`2`-bit dropped axis + `3 x 15`-bit signed values in `[-1/sqrt(2), +1/sqrt(2)]`,
    `< 0.005 deg` angular error, `6 B` vs `16 B`).
  - 48-bit per-track range-quantized `Vec3` (`min + extent * u16/65535`, `6 B` vs `12 B`).
  - 16-bit normalized keyframe timestamps (`2 B` vs `4 B`).
  - Constant-track collapse & linear keyframe decimation within configurable position/rotation tolerances.
"""
from std.collections import List
from std.math import abs, acos, isfinite, max, min, sqrt
from flint.assets.model import (
    INTERP_CUBICSPLINE,
    INTERP_LINEAR,
    INTERP_STEP,
    NativeAnimation,
    NativeChannel,
)
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc

comptime FLCLIP_MAGIC: UInt32 = fourcc("FLCL")
comptime FLCLIP_VERSION: Int = 1
comptime _INV_SQRT2: Float32 = 0.7071067811865476
comptime _Q15_MAX: Float32 = 16383.0

comptime TRACK_KIND_TRANSLATION: UInt8 = 0
comptime TRACK_KIND_ROTATION: UInt8 = 1
comptime TRACK_KIND_SCALE: UInt8 = 2
comptime TRACK_KIND_WEIGHTS: UInt8 = 3


@always_inline
def _bw_u16(mut bw: BlobWriter, v: UInt16):
    bw.u8(UInt8(v & UInt16(0xFF)))
    bw.u8(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


@always_inline
def _br_u16(mut br: BlobReader) -> UInt16:
    var lo = UInt16(br.u8())
    var hi = UInt16(br.u8())
    return lo | (hi << UInt16(8))


@always_inline
def _q_clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


def pack_quat48(q_in: Quat) -> UInt64:
    """Packs unit quaternion into 48 bits: `[drop:2 | a:15 | b:15 | c:15 | pad:1]` (`< 0.005 deg` error)."""
    var q = q_in.normalized()
    var comps: Array[Float32, 4] = [q.x, q.y, q.z, q.w]
    var drop = 3
    var best_abs = abs(comps[3])
    for i in range(3):
        var a = abs(comps[i])
        if a > best_abs:
            best_abs = a
            drop = i
    var sign = Float32(-1.0) if comps[drop] < Float32(0.0) else Float32(1.0)
    var out = UInt64(drop & 3)
    var shift = 2
    for i in range(4):
        if i == drop:
            continue
        var norm = _q_clamp((comps[i] * sign) / _INV_SQRT2, Float32(-1.0), Float32(1.0))
        var q15 = Int((norm * Float32(0.5) + Float32(0.5)) * Float32(32767.0) + Float32(0.5))
        q15 = max(0, min(32767, q15))
        out |= UInt64(q15) << UInt64(shift)
        shift += 15
    return out


def unpack_quat48(bits: UInt64) -> Quat:
    """Unpacks a 48-bit Smallest-Three quaternion back to a unit `Quat`."""
    var drop = Int(bits & UInt64(3))
    var vals: Array[Float32, 4] = [0.0, 0.0, 0.0, 0.0]
    var sum_sq = Float32(0.0)
    var shift = 2
    for i in range(4):
        if i == drop:
            continue
        var q15 = Int((bits >> UInt64(shift)) & UInt64(0x7FFF))
        shift += 15
        var norm = (Float32(q15) / Float32(32767.0)) * Float32(2.0) - Float32(1.0)
        var c = norm * _INV_SQRT2
        vals[i] = c
        sum_sq += c * c
    vals[drop] = sqrt(max(Float32(0.0), Float32(1.0) - sum_sq))
    return Quat(vals[0], vals[1], vals[2], vals[3]).normalized()


def quat_angular_error_deg(a: Quat, b: Quat) -> Float32:
    var na = a.normalized()
    var nb = b.normalized()
    var d = (
        Float64(na.x) * Float64(nb.x)
        + Float64(na.y) * Float64(nb.y)
        + Float64(na.z) * Float64(nb.z)
        + Float64(na.w) * Float64(nb.w)
    )
    var s = -1.0 if d < 0.0 else 1.0
    var dx = Float64(na.x) - s * Float64(nb.x)
    var dy = Float64(na.y) - s * Float64(nb.y)
    var dz = Float64(na.z) - s * Float64(nb.z)
    var dw = Float64(na.w) - s * Float64(nb.w)
    var chord = sqrt(max(0.0, dx * dx + dy * dy + dz * dz + dw * dw))
    var half_rad = acos(max(0.0, min(1.0, abs(d))))
    if chord < 0.1:
        # Avoid acos cancellation near d = 1.0: 2 * asin(chord / 2) ~ chord
        return Float32(chord * 114.59155902616465)
    return Float32(2.0 * half_rad * 57.29577951308232)


struct CompressedTrack(Copyable, Movable):
    """Single compressed animation channel (`Vec3` range-u16, `Quat` 48-bit smallest-three, or morph weights u16)."""
    var node: Int
    var kind: UInt8
    var is_constant: Bool
    var step_interp: Bool
    var min_v: Vec3
    var ext_v: Vec3
    var morph_count: Int
    var weight_min: Float32
    var weight_ext: Float32
    var times_u16: List[UInt16]
    var vec3_u16: List[UInt16]   # 3 * key_count for translation/scale
    var quat_u48: List[UInt64]   # 1 * key_count (lower 48 bits packed) for rotation
    var weights_u16: List[UInt16]  # morph_count * key_count for morph target weights

    def __init__(out self, node: Int = -1, kind: UInt8 = TRACK_KIND_TRANSLATION):
        self.node = node
        self.kind = kind
        self.is_constant = False
        self.step_interp = False
        self.min_v = Vec3()
        self.ext_v = Vec3()
        self.morph_count = 0
        self.weight_min = Float32(0.0)
        self.weight_ext = Float32(0.0)
        self.times_u16 = List[UInt16]()
        self.vec3_u16 = List[UInt16]()
        self.quat_u48 = List[UInt64]()
        self.weights_u16 = List[UInt16]()

    def key_count(self) -> Int:
        if self.kind == TRACK_KIND_ROTATION:
            return len(self.quat_u48)
        if self.kind == TRACK_KIND_WEIGHTS:
            return len(self.weights_u16) // self.morph_count if self.morph_count > 0 else 0
        return len(self.vec3_u16) // 3

    def compressed_byte_size(self) -> Int:
        var hdr = 32
        var keys = self.key_count()
        if self.kind == TRACK_KIND_WEIGHTS:
            if self.is_constant:
                return hdr + self.morph_count * 2
            return hdr + keys * (2 + self.morph_count * 2)
        if self.is_constant:
            return hdr + 6
        return hdr + keys * 8  # 2B time + 6B payload per key

    def decode_vec3(self, key_idx: Int) -> Vec3:
        var n = len(self.vec3_u16) // 3
        if n == 0:
            return self.min_v
        var k = max(0, min(n - 1, key_idx))
        var inv = Float32(1.0 / 65535.0)
        return Vec3(
            self.min_v.x + Float32(self.vec3_u16[k * 3 + 0]) * inv * self.ext_v.x,
            self.min_v.y + Float32(self.vec3_u16[k * 3 + 1]) * inv * self.ext_v.y,
            self.min_v.z + Float32(self.vec3_u16[k * 3 + 2]) * inv * self.ext_v.z,
        )

    def decode_quat(self, key_idx: Int) -> Quat:
        var n = len(self.quat_u48)
        if n == 0:
            return Quat.identity()
        var k = max(0, min(n - 1, key_idx))
        return unpack_quat48(self.quat_u48[k])

    def decode_weights(self, key_idx: Int) -> List[Float32]:
        var mc = self.morph_count
        var out = List[Float32](capacity=max(0, mc))
        if mc <= 0:
            return out^
        var n = len(self.weights_u16) // mc
        if n == 0:
            for _ in range(mc):
                out.append(self.weight_min)
            return out^
        var k = max(0, min(n - 1, key_idx))
        var inv = Float32(1.0 / 65535.0)
        var base = k * mc
        for j in range(mc):
            out.append(self.weight_min + Float32(self.weights_u16[base + j]) * inv * self.weight_ext)
        return out^

    def _find_bracket(self, t_norm: Float32) -> Tuple[Int, Int, Float32]:
        var n = len(self.times_u16)
        if n <= 1:
            return (0, 0, Float32(0.0))
        var tq = _q_clamp(t_norm, Float32(0.0), Float32(1.0)) * Float32(65535.0)
        if tq <= Float32(self.times_u16[0]):
            return (0, 0, Float32(0.0))
        if tq >= Float32(self.times_u16[n - 1]):
            return (n - 1, n - 1, Float32(0.0))
        var lo = 0
        var hi = n - 1
        while lo + 1 < hi:
            var mid = (lo + hi) >> 1
            if Float32(self.times_u16[mid]) <= tq:
                lo = mid
            else:
                hi = mid
        var t0 = Float32(self.times_u16[lo])
        var t1 = Float32(self.times_u16[hi])
        var span = max(Float32(1.0e-5), t1 - t0)
        var alpha = Float32(0.0) if self.step_interp else max(Float32(0.0), min(Float32(1.0), (tq - t0) / span))
        return (lo, hi, alpha)

    def sample_vec3(self, time_sec: Float32, duration: Float32) -> Vec3:
        if self.is_constant or len(self.times_u16) <= 1:
            return self.decode_vec3(0)
        var inv_d = Float32(1.0) / max(Float32(1.0e-5), duration)
        var br = self._find_bracket(time_sec * inv_d)
        var a = self.decode_vec3(br[0])
        if br[0] == br[1] or br[2] <= Float32(0.0):
            return a
        var b = self.decode_vec3(br[1])
        return a + (b - a) * br[2]

    def sample_quat(self, time_sec: Float32, duration: Float32) -> Quat:
        if self.is_constant or len(self.times_u16) <= 1:
            return self.decode_quat(0)
        var inv_d = Float32(1.0) / max(Float32(1.0e-5), duration)
        var br = self._find_bracket(time_sec * inv_d)
        var a = self.decode_quat(br[0])
        if br[0] == br[1] or br[2] <= Float32(0.0):
            return a
        var b = self.decode_quat(br[1])
        return a.slerp(b, br[2])

    def sample_weights(self, time_sec: Float32, duration: Float32) -> List[Float32]:
        if self.is_constant or len(self.times_u16) <= 1:
            return self.decode_weights(0)
        var inv_d = Float32(1.0) / max(Float32(1.0e-5), duration)
        var br = self._find_bracket(time_sec * inv_d)
        var a = self.decode_weights(br[0])
        if br[0] == br[1] or br[2] <= Float32(0.0):
            return a^
        var b = self.decode_weights(br[1])
        var alpha = br[2]
        var n = min(len(a), len(b))
        for j in range(n):
            a[j] = a[j] + (b[j] - a[j]) * alpha
        return a^


struct CompressedAnimClip(Copyable, Movable):
    """Quantized `.flclip` (`FLCL`) animation clip with direct sampling & binary serialization."""
    var name: String
    var duration: Float32
    var loop: Bool
    var ground_speed: Float32
    var tracks: List[CompressedTrack]
    var raw_source_bytes: Int

    def __init__(out self, name: String = "", duration: Float32 = 0.0, loop: Bool = True):
        self.name = name
        self.duration = max(Float32(0.0), duration)
        self.loop = loop
        self.ground_speed = Float32(1.0)
        self.tracks = List[CompressedTrack]()
        self.raw_source_bytes = 0

    def compressed_byte_size(self) -> Int:
        var total = 32 + self.name.byte_length()
        for i in range(len(self.tracks)):
            total += self.tracks[i].compressed_byte_size()
        return total

    def compression_ratio(self) -> Float32:
        var c = max(1, self.compressed_byte_size())
        return Float32(max(1, self.raw_source_bytes)) / Float32(c)

    def encode_bytes(self) -> List[UInt8]:
        """Serializes this compressed clip to canonical `.flclip` (`FLCL`) binary format."""
        var bw = BlobWriter()
        bw.u32(FLCLIP_MAGIC)
        bw.integer(FLCLIP_VERSION)
        bw.text(self.name)
        bw.f32(self.duration)
        bw.boolean(self.loop)
        bw.f32(self.ground_speed)
        bw.integer(len(self.tracks))
        for ti in range(len(self.tracks)):
            ref tr = self.tracks[ti]
            bw.integer(tr.node)
            bw.u8(tr.kind)
            bw.boolean(tr.is_constant)
            bw.boolean(tr.step_interp)
            bw.vec3(tr.min_v)
            bw.vec3(tr.ext_v)
            var nk = tr.key_count()
            bw.integer(nk)
            if not tr.is_constant:
                for k in range(len(tr.times_u16)):
                    _bw_u16(bw, tr.times_u16[k])
            if tr.kind == TRACK_KIND_ROTATION:
                for k in range(len(tr.quat_u48)):
                    var bits = tr.quat_u48[k]
                    _bw_u16(bw, UInt16(bits & UInt64(0xFFFF)))
                    _bw_u16(bw, UInt16((bits >> UInt64(16)) & UInt64(0xFFFF)))
                    _bw_u16(bw, UInt16((bits >> UInt64(32)) & UInt64(0xFFFF)))
            elif tr.kind == TRACK_KIND_WEIGHTS:
                bw.integer(tr.morph_count)
                bw.f32(tr.weight_min)
                bw.f32(tr.weight_ext)
                for k in range(len(tr.weights_u16)):
                    _bw_u16(bw, tr.weights_u16[k])
            else:
                for k in range(len(tr.vec3_u16)):
                    _bw_u16(bw, tr.vec3_u16[k])
        return bw.data.copy()

    @staticmethod
    def decode_bytes(var data: List[UInt8]) raises -> Self:
        var br = BlobReader(data^)
        var magic = br.u32()
        if magic != FLCLIP_MAGIC:
            raise Error("CompressedAnimClip: invalid FLCL magic")
        var ver = br.integer()
        if ver != FLCLIP_VERSION:
            raise Error("CompressedAnimClip: unsupported FLCL version")
        var name = br.text()
        var dur = br.f32()
        var loop = br.boolean()
        var gspd = br.f32()
        var n_tracks = br.integer()
        if br.failed or n_tracks < 0 or n_tracks > 65536:
            raise Error("CompressedAnimClip: invalid header")
        var out = Self(name, dur, loop)
        out.ground_speed = gspd
        for _ in range(n_tracks):
            var node = br.integer()
            var kind = br.u8()
            var is_const = br.boolean()
            var step_i = br.boolean()
            var min_v = br.vec3()
            var ext_v = br.vec3()
            var nk = br.integer()
            if br.failed or nk < 0 or nk > 1000000:
                raise Error("CompressedAnimClip: invalid track key count")
            var tr = CompressedTrack(node, kind)
            tr.is_constant = is_const
            tr.step_interp = step_i
            tr.min_v = min_v
            tr.ext_v = ext_v
            if not is_const:
                tr.times_u16 = List[UInt16](capacity=nk)
                for _ in range(nk):
                    tr.times_u16.append(_br_u16(br))
            if kind == TRACK_KIND_ROTATION:
                tr.quat_u48 = List[UInt64](capacity=nk)
                for _ in range(nk):
                    var w0 = UInt64(_br_u16(br))
                    var w1 = UInt64(_br_u16(br))
                    var w2 = UInt64(_br_u16(br))
                    tr.quat_u48.append(w0 | (w1 << UInt64(16)) | (w2 << UInt64(32)))
            elif kind == TRACK_KIND_WEIGHTS:
                var mc = br.integer()
                var wmin = br.f32()
                var wext = br.f32()
                if br.failed or mc < 0 or mc > 4096 or nk * mc > 4000000:
                    raise Error("CompressedAnimClip: invalid morph weight track")
                tr.morph_count = mc
                tr.weight_min = wmin
                tr.weight_ext = wext
                tr.weights_u16 = List[UInt16](capacity=nk * mc)
                for _ in range(nk * mc):
                    tr.weights_u16.append(_br_u16(br))
            else:
                tr.vec3_u16 = List[UInt16](capacity=nk * 3)
                for _ in range(nk * 3):
                    tr.vec3_u16.append(_br_u16(br))
            if br.failed:
                raise Error("CompressedAnimClip: truncated track payload")
            out.tracks.append(tr^)
        return out^

    def decompress_to_native(self) -> NativeAnimation:
        """Reconstructs a `NativeAnimation` from this quantized `.flclip`."""
        var out = NativeAnimation()
        out.name = self.name
        out.duration = self.duration
        out.loop = self.loop
        out.ground_speed = self.ground_speed
        var inv_t = self.duration / Float32(65535.0)
        for ti in range(len(self.tracks)):
            ref tr = self.tracks[ti]
            var ch = NativeChannel()
            ch.node = tr.node
            ch.path = Int(tr.kind)
            ch.step = tr.step_interp
            ch.interp_mode = INTERP_STEP if tr.step_interp else INTERP_LINEAR
            var nk = tr.key_count()
            for k in range(nk):
                var t = Float32(0.0) if (tr.is_constant or k >= len(tr.times_u16)) else Float32(tr.times_u16[k]) * inv_t
                ch.times.append(t)
                if tr.kind == TRACK_KIND_ROTATION:
                    var q = tr.decode_quat(k)
                    ch.values.append(q.x)
                    ch.values.append(q.y)
                    ch.values.append(q.z)
                    ch.values.append(q.w)
                elif tr.kind == TRACK_KIND_WEIGHTS:
                    var ws = tr.decode_weights(k)
                    for j in range(len(ws)):
                        ch.values.append(ws[j])
                else:
                    var v = tr.decode_vec3(k)
                    ch.values.append(v.x)
                    ch.values.append(v.y)
                    ch.values.append(v.z)
            out.channels.append(ch^)
        return out^


def _quant_time_u16(t: Float32, duration: Float32) -> UInt16:
    if duration <= Float32(1.0e-6) or not isfinite(t):
        return UInt16(0)
    var n = _q_clamp(t / duration, Float32(0.0), Float32(1.0))
    return UInt16(max(0, min(65535, Int(n * Float32(65535.0) + Float32(0.5)))))


def compress_native_animation(
    anim: NativeAnimation,
    pos_tol: Float32 = 0.001,
    rot_tol_deg: Float32 = 0.08,
) -> CompressedAnimClip:
    """Compresses a raw Float32 `NativeAnimation` with constant-track folding, linear keyframe
    decimation, 48-bit Smallest-Three rotations, and 48-bit bounded `Vec3` quantization."""
    var clip = CompressedAnimClip(anim.name, anim.duration, anim.loop)
    clip.ground_speed = anim.ground_speed
    var raw_bytes = 0

    for ci in range(len(anim.channels)):
        ref ch = anim.channels[ci]
        var nk = len(ch.times)
        raw_bytes += nk * 4 + len(ch.values) * 4
        if nk == 0 or (ch.path != 0 and ch.path != 1 and ch.path != 2 and ch.path != 3):
            continue

        var tr = CompressedTrack(ch.node, UInt8(ch.path))
        tr.step_interp = ch.step or ch.interp_mode == INTERP_STEP
        var is_cubic = (not tr.step_interp) and ch.interp_mode == INTERP_CUBICSPLINE

        if ch.path == 1:
            var stride = 12 if is_cubic else 4
            var val_off = 4 if is_cubic else 0
            if len(ch.values) < nk * stride:
                continue
            var qs = List[Quat](capacity=nk)
            for k in range(nk):
                var b = k * stride + val_off
                qs.append(
                    Quat(
                        ch.values[b + 0],
                        ch.values[b + 1],
                        ch.values[b + 2],
                        ch.values[b + 3],
                    ).normalized()
                )
            # Check constant track
            var all_const = True
            for k in range(1, nk):
                if quat_angular_error_deg(qs[0], qs[k]) > rot_tol_deg:
                    all_const = False
                    break
            if all_const or nk == 1:
                tr.is_constant = True
                tr.quat_u48.append(pack_quat48(qs[0]))
            else:
                # Greedy linear decimation: drop keys reconstructible by slerp within `rot_tol_deg`
                var kept = List[Int](capacity=nk)
                kept.append(0)
                var anchor = 0
                while anchor < nk - 1:
                    var best_next = anchor + 1
                    if not tr.step_interp:
                        var try_hi = anchor + 2
                        while try_hi < nk:
                            var ok = True
                            var dt = max(Float32(1.0e-6), ch.times[try_hi] - ch.times[anchor])
                            for m in range(anchor + 1, try_hi):
                                var a = (ch.times[m] - ch.times[anchor]) / dt
                                var pred = qs[anchor].slerp(qs[try_hi], a)
                                if quat_angular_error_deg(pred, qs[m]) > rot_tol_deg:
                                    ok = False
                                    break
                            if ok:
                                best_next = try_hi
                                try_hi += 1
                            else:
                                break
                    kept.append(best_next)
                    anchor = best_next
                for ki in range(len(kept)):
                    var k = kept[ki]
                    tr.times_u16.append(_quant_time_u16(ch.times[k], anim.duration))
                    tr.quat_u48.append(pack_quat48(qs[k]))
            clip.tracks.append(tr^)
        elif ch.path == 3:
            var mc = ch.components()
            if mc <= 0:
                var div = nk * 3 if is_cubic else nk
                mc = len(ch.values) // max(1, div)
            if mc <= 0:
                continue
            var stride = mc * 3 if is_cubic else mc
            var val_off = mc if is_cubic else 0
            if len(ch.values) < nk * stride:
                continue
            tr.morph_count = mc
            var ws = List[Float32](capacity=nk * mc)
            var w_lo = ch.values[val_off]
            var w_hi = w_lo
            for k in range(nk):
                var b = k * stride + val_off
                for j in range(mc):
                    var v = ch.values[b + j]
                    if not isfinite(v):
                        v = Float32(0.0)
                    ws.append(v)
                    if v < w_lo:
                        w_lo = v
                    if v > w_hi:
                        w_hi = v
            tr.weight_min = w_lo
            tr.weight_ext = w_hi - w_lo
            var all_const = (tr.weight_ext <= pos_tol)
            if all_const or nk == 1:
                tr.is_constant = True
                var inv_w = Float32(65535.0) / tr.weight_ext if tr.weight_ext > Float32(1.0e-8) else Float32(0.0)
                for j in range(mc):
                    var q = max(0, min(65535, Int((ws[j] - w_lo) * inv_w + Float32(0.5))))
                    tr.weights_u16.append(UInt16(q))
            else:
                var kept = List[Int](capacity=nk)
                kept.append(0)
                var anchor = 0
                while anchor < nk - 1:
                    var best_next = anchor + 1
                    if not tr.step_interp:
                        var try_hi = anchor + 2
                        while try_hi < nk:
                            var ok = True
                            var dt = max(Float32(1.0e-6), ch.times[try_hi] - ch.times[anchor])
                            for m in range(anchor + 1, try_hi):
                                var a = (ch.times[m] - ch.times[anchor]) / dt
                                for j in range(mc):
                                    var pred = ws[anchor * mc + j] + (ws[try_hi * mc + j] - ws[anchor * mc + j]) * a
                                    if abs(pred - ws[m * mc + j]) > pos_tol:
                                        ok = False
                                        break
                                if not ok:
                                    break
                            if ok:
                                best_next = try_hi
                                try_hi += 1
                            else:
                                break
                    kept.append(best_next)
                    anchor = best_next
                var inv_w = Float32(65535.0) / tr.weight_ext if tr.weight_ext > Float32(1.0e-8) else Float32(0.0)
                for ki in range(len(kept)):
                    var k = kept[ki]
                    tr.times_u16.append(_quant_time_u16(ch.times[k], anim.duration))
                    for j in range(mc):
                        var q = max(0, min(65535, Int((ws[k * mc + j] - w_lo) * inv_w + Float32(0.5))))
                        tr.weights_u16.append(UInt16(q))
            clip.tracks.append(tr^)
        else:
            var stride = 9 if is_cubic else 3
            var val_off = 3 if is_cubic else 0
            if len(ch.values) < nk * stride:
                continue
            var vs = List[Vec3](capacity=nk)
            var lo = Vec3(ch.values[val_off + 0], ch.values[val_off + 1], ch.values[val_off + 2])
            var hi = lo
            for k in range(nk):
                var b = k * stride + val_off
                var v = Vec3(ch.values[b + 0], ch.values[b + 1], ch.values[b + 2])
                vs.append(v)
                if v.x < lo.x: lo.x = v.x
                if v.y < lo.y: lo.y = v.y
                if v.z < lo.z: lo.z = v.z
                if v.x > hi.x: hi.x = v.x
                if v.y > hi.y: hi.y = v.y
                if v.z > hi.z: hi.z = v.z
            tr.min_v = lo
            tr.ext_v = hi - lo
            var all_const = (tr.ext_v.length() <= pos_tol)
            if all_const or nk == 1:
                tr.is_constant = True
                tr.min_v = vs[0]
                tr.ext_v = Vec3()
                tr.vec3_u16.append(UInt16(0))
                tr.vec3_u16.append(UInt16(0))
                tr.vec3_u16.append(UInt16(0))
            else:
                var kept = List[Int](capacity=nk)
                kept.append(0)
                var anchor = 0
                while anchor < nk - 1:
                    var best_next = anchor + 1
                    if not tr.step_interp:
                        var try_hi = anchor + 2
                        while try_hi < nk:
                            var ok = True
                            var dt = max(Float32(1.0e-6), ch.times[try_hi] - ch.times[anchor])
                            for m in range(anchor + 1, try_hi):
                                var a = (ch.times[m] - ch.times[anchor]) / dt
                                var pred = vs[anchor] + (vs[try_hi] - vs[anchor]) * a
                                if (pred - vs[m]).length() > pos_tol:
                                    ok = False
                                    break
                            if ok:
                                best_next = try_hi
                                try_hi += 1
                            else:
                                break
                    kept.append(best_next)
                    anchor = best_next
                var inv_x = Float32(65535.0) / tr.ext_v.x if tr.ext_v.x > Float32(1.0e-8) else Float32(0.0)
                var inv_y = Float32(65535.0) / tr.ext_v.y if tr.ext_v.y > Float32(1.0e-8) else Float32(0.0)
                var inv_z = Float32(65535.0) / tr.ext_v.z if tr.ext_v.z > Float32(1.0e-8) else Float32(0.0)
                for ki in range(len(kept)):
                    var k = kept[ki]
                    tr.times_u16.append(_quant_time_u16(ch.times[k], anim.duration))
                    var qx = max(0, min(65535, Int((vs[k].x - lo.x) * inv_x + Float32(0.5))))
                    var qy = max(0, min(65535, Int((vs[k].y - lo.y) * inv_y + Float32(0.5))))
                    var qz = max(0, min(65535, Int((vs[k].z - lo.z) * inv_z + Float32(0.5))))
                    tr.vec3_u16.append(UInt16(qx))
                    tr.vec3_u16.append(UInt16(qy))
                    tr.vec3_u16.append(UInt16(qz))
            clip.tracks.append(tr^)

    clip.raw_source_bytes = raw_bytes
    return clip^
