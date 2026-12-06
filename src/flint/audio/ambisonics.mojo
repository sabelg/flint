"""First-Order Ambisonics (FOA 4-Channel ACN/SN3D) Spatializer (`flint.audio.ambisonics`).

Pure-Mojo 1.2 spatial soundfield engine:
  - ACN channel order `(0=W, 1=Y, 2=Z, 3=X)` with SN3D normalization:
    `W = 1`, `Y = d_left`, `Z = d_up`, `X = d_front`, so `W^2 + Y^2 + Z^2 + X^2 = 2`
    is strictly invariant under arbitrary 3D rotations.
  - `FoaBus`: 4-channel SIMD4 soundfield accumulator with mono encoding & energy readout.
  - `FoaRotator`: exact orthogonal 3x3 yaw/pitch/roll (and `Quat`) soundfield rotator
    strictly conserving FOA soundfield energy.
  - `FoaDecoder`: virtual-cardioid stereo decoder and tetrahedral binaural decoder
    with Woodworth ITD delay lines, ILD shadow `CytomicSVF`, and elevation shelf.
"""
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from flint.core.math import Quat, Vec3
from flint.platform.dsp import CytomicSVF, DSP_PI, soft_clip_tanh

comptime FOA_CH_W: Int = 0
comptime FOA_CH_Y: Int = 1
comptime FOA_CH_Z: Int = 2
comptime FOA_CH_X: Int = 3
comptime FOA_CHANNELS: Int = 4

comptime _F32x4 = SIMD[DType.float32, 4]


@always_inline
def _fin_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def foa_encode_dir(dir_world: Vec3) -> _F32x4:
    """Computes ACN/SN3D encoding gains `(W, Y, Z, X)` from a world direction vector
    (Flint right-handed Y-up: `+X=right, +Y=up, -Z=forward` -> Ambisonic `X=-z, Y=-x, Z=y`)."""
    var dx = _fin_f32(dir_world.x, 0.0)
    var dy = _fin_f32(dir_world.y, 0.0)
    var dz = _fin_f32(dir_world.z, -1.0)
    var l2 = dx * dx + dy * dy + dz * dz
    if l2 <= Float32(1.0e-10):
        return _F32x4(Float32(1.0), Float32(0.0), Float32(0.0), Float32(1.0))
    var inv_l = Float32(1.0) / sqrt(l2)
    var ux = dx * inv_l
    var uy = dy * inv_l
    var uz = dz * inv_l
    # Ambisonic SN3D: W=1, Y=left(-ux), Z=up(uy), X=front(-uz)
    return _F32x4(Float32(1.0), -ux, uy, -uz)


@always_inline
def foa_encode_az_el(azimuth_rad: Float32, elevation_rad: Float32) -> _F32x4:
    """Computes ACN/SN3D gains `(W, Y, Z, X)` from Ambisonic azimuth (CCW from front, +left) & elevation."""
    var az = _fin_f32(azimuth_rad, 0.0)
    var el = _fin_f32(elevation_rad, 0.0)
    var cel = cos(el)
    var x = cel * cos(az)
    var y = cel * sin(az)
    var z = sin(el)
    return _F32x4(Float32(1.0), y, z, x)


struct FoaBus(Copyable, Movable):
    """4-channel interleaved ACN/SN3D First-Order Ambisonics soundfield buffer."""
    var frames: Int
    var samples: List[Float32]  # length = frames * 4: [W, Y, Z, X, ...]

    def __init__(out self, frames: Int = 256):
        var n = max(1, frames)
        self.frames = n
        self.samples = List[Float32](length=n * FOA_CHANNELS, fill=Float32(0.0))

    def clear(mut self):
        for i in range(len(self.samples)):
            self.samples[i] = Float32(0.0)

    def clear_frames(mut self, frames: Int):
        var n = min(self.frames, max(0, frames)) * FOA_CHANNELS
        for i in range(n):
            self.samples[i] = Float32(0.0)

    def resize(mut self, frames: Int):
        var n = max(1, frames)
        self.frames = n
        self.samples = List[Float32](length=n * FOA_CHANNELS, fill=Float32(0.0))

    @always_inline
    def get_frame(self, i: Int) -> _F32x4:
        var base = i * FOA_CHANNELS
        return _F32x4(
            self.samples[base + 0],
            self.samples[base + 1],
            self.samples[base + 2],
            self.samples[base + 3],
        )

    @always_inline
    def set_frame(mut self, i: Int, v: _F32x4):
        var base = i * FOA_CHANNELS
        self.samples[base + 0] = v[0]
        self.samples[base + 1] = v[1]
        self.samples[base + 2] = v[2]
        self.samples[base + 3] = v[3]

    @always_inline
    def add_frame(mut self, i: Int, v: _F32x4):
        var base = i * FOA_CHANNELS
        self.samples[base + 0] += v[0]
        self.samples[base + 1] += v[1]
        self.samples[base + 2] += v[2]
        self.samples[base + 3] += v[3]

    def encode_mono(mut self, mono: List[Float32], dir_world: Vec3, gain: Float32 = 1.0):
        """Encodes a mono buffer into this 4-channel FOA bus along `dir_world`."""
        self.encode_mono_frames(mono, min(self.frames, len(mono)), dir_world, gain)

    def encode_mono_frames(mut self, mono: List[Float32], frames: Int, dir_world: Vec3, gain: Float32 = 1.0):
        """Encodes `frames` samples of a mono buffer into this 4-channel FOA bus along `dir_world`."""
        var g = _fin_f32(gain, 1.0)
        var coeffs = foa_encode_dir(dir_world) * g
        var n = min(min(self.frames, len(mono)), max(0, frames))
        for i in range(n):
            var s = _fin_f32(mono[i], 0.0)
            self.add_frame(i, coeffs * s)

    def encode_mono_smoothed(
        mut self,
        mono: List[Float32],
        frames: Int,
        start_dir: Vec3,
        end_dir: Vec3,
        start_gain: Float32 = 1.0,
        end_gain: Float32 = 1.0,
    ):
        """Click-free per-block linearly ramped FOA encoding from `(start_dir, start_gain)` to `(end_dir, end_gain)`."""
        var n = min(min(self.frames, len(mono)), max(0, frames))
        if n <= 0:
            return
        var c0 = foa_encode_dir(start_dir) * _fin_f32(start_gain, 1.0)
        var c1 = foa_encode_dir(end_dir) * _fin_f32(end_gain, 1.0)
        var step = (c1 - c0) * (Float32(1.0) / Float32(n))
        var cur = c0
        for i in range(n):
            var s = _fin_f32(mono[i], 0.0)
            self.add_frame(i, cur * s)
            cur += step

    def encode_mono_az_el(mut self, mono: List[Float32], azimuth_rad: Float32, elevation_rad: Float32, gain: Float32 = 1.0):
        var g = _fin_f32(gain, 1.0)
        var coeffs = foa_encode_az_el(azimuth_rad, elevation_rad) * g
        var n = min(self.frames, len(mono))
        for i in range(n):
            var s = _fin_f32(mono[i], 0.0)
            self.add_frame(i, coeffs * s)

    def total_energy(self) -> Float64:
        """Exact `sum(W^2 + Y^2 + Z^2 + X^2)` across all frames (rotationally invariant)."""
        var acc = Float64(0.0)
        for i in range(len(self.samples)):
            var v = Float64(self.samples[i])
            acc += v * v
        return acc


@fieldwise_init
struct FoaRotator(Copyable, ImplicitlyCopyable, Movable):
    """Exact orthogonal 3x3 soundfield rotator on FOA dipoles `(Y, Z, X)` (preserving `W` and energy)."""
    # Matrix rows operating on column vector [Y, Z, X]^T
    var r00: Float32
    var r01: Float32
    var r02: Float32
    var r10: Float32
    var r11: Float32
    var r12: Float32
    var r20: Float32
    var r21: Float32
    var r22: Float32

    def __init__(out self):
        self.r00 = 1.0
        self.r01 = 0.0
        self.r02 = 0.0
        self.r10 = 0.0
        self.r11 = 1.0
        self.r12 = 0.0
        self.r20 = 0.0
        self.r21 = 0.0
        self.r22 = 1.0

    @staticmethod
    def from_euler(yaw_rad: Float32, pitch_rad: Float32, roll_rad: Float32) -> Self:
        """Builds an exact orthogonal 3x3 soundfield rotation matrix for `(yaw, pitch, roll)` in radians.
        In Ambisonic axes `(X=front, Y=left, Z=up)`:
          - yaw rotates around Z (X, Y)
          - pitch rotates around Y (X, Z)
          - roll rotates around X (Y, Z)
        """
        var y = _fin_f32(yaw_rad, 0.0)
        var p = _fin_f32(pitch_rad, 0.0)
        var r = _fin_f32(roll_rad, 0.0)
        var cy = cos(y)
        var sy = sin(y)
        var cp = cos(p)
        var sp = sin(p)
        var cr = cos(r)
        var sr = sin(r)

        # R_xyz = R_roll(X) * R_pitch(Y) * R_yaw(Z) in (X, Y, Z) coordinates:
        # First compute 3x3 in (X, Y, Z) order:
        # Yaw around Z:   [cy, -sy, 0; sy, cy, 0; 0, 0, 1]
        # Pitch around Y: [cp, 0, sp; 0, 1, 0; -sp, 0, cp]
        # Roll around X:  [1, 0, 0; 0, cr, -sr; 0, sr, cr]
        var axx = cp * cy
        var axy = -cp * sy
        var axz = sp

        var ayx = cr * sy + sr * sp * cy
        var ayy = cr * cy - sr * sp * sy
        var ayz = -sr * cp

        var azx = sr * sy - cr * sp * cy
        var azy = sr * cy + cr * sp * sy
        var azz = cr * cp

        # Permute from (X, Y, Z) into ACN dipole order (Y, Z, X):
        return Self(
            ayy, ayz, ayx,  # Y'
            azy, azz, azx,  # Z'
            axy, axz, axx,  # X'
        )

    @staticmethod
    def from_quat(q_in: Quat) -> Self:
        """Builds an orthogonal FOA rotator matching listener orientation quaternion `q`."""
        var q = q_in.normalized()
        var xx = q.x * q.x
        var yy = q.y * q.y
        var zz = q.z * q.z
        var xy = q.x * q.y
        var xz = q.x * q.z
        var yz = q.y * q.z
        var wx = q.w * q.x
        var wy = q.w * q.y
        var wz = q.w * q.z

        # World-to-listener rotation matrix (transpose of q's 3x3) in Flint coords (x, y, z)
        var m00 = Float32(1.0) - Float32(2.0) * (yy + zz)
        var m01 = Float32(2.0) * (xy + wz)
        var m02 = Float32(2.0) * (xz - wy)
        var m10 = Float32(2.0) * (xy - wz)
        var m11 = Float32(1.0) - Float32(2.0) * (xx + zz)
        var m12 = Float32(2.0) * (yz + wx)
        var m20 = Float32(2.0) * (xz + wy)
        var m21 = Float32(2.0) * (yz - wx)
        var m22 = Float32(1.0) - Float32(2.0) * (xx + yy)

        # Map Ambisonic (Y=-x, Z=y, X=-z) through M:
        # [x, y, z] = [-Y, Z, -X]
        # Y' = -(m00*(-Y) + m01*Z + m02*(-X)) =  m00*Y - m01*Z + m02*X
        # Z' =   m10*(-Y) + m11*Z + m12*(-X)  = -m10*Y + m11*Z - m12*X
        # X' = -(m20*(-Y) + m21*Z + m22*(-X)) =  m20*Y - m21*Z + m22*X
        return Self(
            m00, -m01, m02,
            -m10, m11, -m12,
            m20, -m21, m22,
        )

    @staticmethod
    def from_basis(fwd: Vec3, right: Vec3, up: Vec3) -> Self:
        """Builds an orthogonal world-to-listener FOA rotator from listener orthonormal basis
        `(fwd, right, up)` in Flint right-handed Y-up space (`+X=right, +Y=up, -Z=forward`)."""
        var f = fwd.normalized() if fwd.length_squared() > Float32(1.0e-8) else Vec3(0.0, 0.0, -1.0)
        var r = right.normalized() if right.length_squared() > Float32(1.0e-8) else Vec3(1.0, 0.0, 0.0)
        var u = up.normalized() if up.length_squared() > Float32(1.0e-8) else Vec3(0.0, 1.0, 0.0)
        # World vector v_w = (-Y, Z, -X) -> listener ACN (Y' = -v_w.R, Z' = v_w.U, X' = v_w.F)
        return Self(
            r.x, -r.y, r.z,
            -u.x, u.y, -u.z,
            -f.x, f.y, -f.z,
        )

    @always_inline
    def rotate_frame(self, f: _F32x4) -> _F32x4:
        var w = f[0]
        var y = f[1]
        var z = f[2]
        var x = f[3]
        var ny = self.r00 * y + self.r01 * z + self.r02 * x
        var nz = self.r10 * y + self.r11 * z + self.r12 * x
        var nx = self.r20 * y + self.r21 * z + self.r22 * x
        return _F32x4(w, ny, nz, nx)

    def rotate_bus(self, mut bus: FoaBus):
        self.rotate_bus_frames(bus, bus.frames)

    def rotate_bus_frames(self, mut bus: FoaBus, frames: Int):
        var n = min(bus.frames, max(0, frames))
        for i in range(n):
            bus.set_frame(i, self.rotate_frame(bus.get_frame(i)))


struct FoaDecoder(Movable):
    """Stereo virtual-cardioid and binaural tetrahedral FOA decoder with ITD/ILD cues."""
    var sample_rate: Float32
    var shadow_l: CytomicSVF
    var shadow_r: CytomicSVF
    var itd_buf_l: Array[Float32, 64]
    var itd_buf_r: Array[Float32, 64]
    var itd_write: Int
    var itd_delay_samples: Int

    def __init__(out self, sample_rate: Float32 = 48000.0):
        var sr = max(Float32(8000.0), _fin_f32(sample_rate, 48000.0))
        self.sample_rate = sr
        self.shadow_l = CytomicSVF(2800.0, 0.707, sr)
        self.shadow_r = CytomicSVF(2800.0, 0.707, sr)
        self.itd_buf_l = Array[Float32, 64](fill=Float32(0.0))
        self.itd_buf_r = Array[Float32, 64](fill=Float32(0.0))
        self.itd_write = 0
        # Woodworth contralateral ear delay (~0.45 ms -> ~21 samples at 48 kHz)
        self.itd_delay_samples = max(1, min(48, Int(sr * Float32(0.00045))))

    def decode_stereo(self, bus: FoaBus, mut out_lr: List[Float32], additive: Bool = False):
        """Decodes FOA `(W, Y, Z, X)` to stereo using a matched virtual-cardioid stereo pair."""
        self.decode_stereo_frames(bus, out_lr, bus.frames, additive)

    def decode_stereo_frames(self, bus: FoaBus, mut out_lr: List[Float32], frames: Int, additive: Bool = False):
        """RT-safe zero-alloc stereo decode for `frames <= bus.frames` when `len(out_lr) >= frames * 2`."""
        var n = min(bus.frames, max(0, frames))
        var need = n * 2
        if len(out_lr) < need:
            out_lr.resize(need, Float32(0.0))
        # Virtual stereo microphones angled at +-60 deg in horizontal plane
        var c_w = Float32(0.5)
        var c_y = Float32(0.4330127)  # 0.5 * sin(60 deg)
        var c_x = Float32(0.25)       # 0.5 * cos(60 deg)
        for i in range(n):
            var f = bus.get_frame(i)
            var l = c_w * f[0] + c_y * f[1] + c_x * f[3]
            var r = c_w * f[0] - c_y * f[1] + c_x * f[3]
            if additive:
                out_lr[i * 2 + 0] += l
                out_lr[i * 2 + 1] += r
            else:
                out_lr[i * 2 + 0] = l
                out_lr[i * 2 + 1] = r

    def decode_binaural(mut self, bus: FoaBus, mut out_lr: List[Float32], additive: Bool = False):
        """Tetrahedral virtual-speaker binaural decode with contralateral ITD delay,
        head-shadow ILD low-pass, and front/back + elevation pinna weighting."""
        self.decode_binaural_frames(bus, out_lr, bus.frames, additive)

    def decode_binaural_frames(mut self, bus: FoaBus, mut out_lr: List[Float32], frames: Int, additive: Bool = False):
        """RT-safe zero-alloc binaural decode for `frames <= bus.frames` when `len(out_lr) >= frames * 2`."""
        var n = min(bus.frames, max(0, frames))
        var need = n * 2
        if len(out_lr) < need:
            out_lr.resize(need, Float32(0.0))

        # 4 regular tetrahedral speaker directions in Ambisonic (Y, Z, X)
        # FL-up: (+0.577, +0.577, +0.577), FR-down: (-0.577, -0.577, +0.577),
        # BL-down: (+0.577, -0.577, -0.577), BR-up: (-0.577, +0.577, -0.577)
        var k = Float32(0.57735027)
        var d_samp = self.itd_delay_samples

        for i in range(n):
            var f = bus.get_frame(i)
            var w = f[0]
            var y = f[1]
            var z = f[2]
            var x = f[3]

            # Virtual speaker feeds (normalized so omni sums cleanly)
            var sp_fl = Float32(0.25) * (w + k * (y + z + x))
            var sp_fr = Float32(0.25) * (w + k * (-y - z + x))
            var sp_bl = Float32(0.25) * (w + k * (y - z - x))
            var sp_br = Float32(0.25) * (w + k * (-y + z - x))

            # Ipsilateral direct + elevation/front presence vs contralateral shadowed & ITD-delayed
            var ipsi_l = sp_fl * Float32(1.05) + sp_bl * Float32(0.88)
            var ipsi_r = sp_fr * Float32(1.05) + sp_br * Float32(0.88)

            var contra_for_l = self.shadow_l.process(sp_fr + sp_br * Float32(0.85))
            var contra_for_r = self.shadow_r.process(sp_fl + sp_bl * Float32(0.85))

            self.itd_buf_l[self.itd_write] = contra_for_l
            self.itd_buf_r[self.itd_write] = contra_for_r
            var r_idx = (self.itd_write - d_samp) & 63
            self.itd_write = (self.itd_write + 1) & 63

            var l_out = soft_clip_tanh(ipsi_l + self.itd_buf_l[r_idx] * Float32(0.55) + z * Float32(0.04))
            var r_out = soft_clip_tanh(ipsi_r + self.itd_buf_r[r_idx] * Float32(0.55) + z * Float32(0.04))
            if additive:
                out_lr[i * 2 + 0] += l_out
                out_lr[i * 2 + 1] += r_out
            else:
                out_lr[i * 2 + 0] = l_out
                out_lr[i * 2 + 1] = r_out
