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
from std.math import abs, atan2, cos, exp, floor, isfinite, max, min, sin, sqrt
from flint.core.math import Quat, Vec3
from flint.platform.dsp import CytomicSVF, DSP_PI, DSP_TAU, soft_clip_tanh
from flint.audio.convolution import fft_radix2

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


# ---------------------------------------------------------------------------
# 3rd-Order Ambisonics (HOA 16-Channel ACN/SN3D), Wigner-D & Dual-Band Max-rE
# ---------------------------------------------------------------------------

comptime HOA_ORDER: Int = 3
comptime HOA_CHANNELS: Int = 16
comptime HRIR_NUM_AZ: Int = 24     # 15 deg azimuth steps [0..345]
comptime HRIR_NUM_EL: Int = 7      # -45, -30, -15, 0, +15, +30, +45 deg
comptime HRIR_TAPS: Int = 64       # Power-of-two compact HRIR impulse length


@always_inline
def hoa_encode_xyz(x: Float32, y: Float32, z: Float32) -> Array[Float32, HOA_CHANNELS]:
    """Computes exact 3rd-order (16-channel) ACN/SN3D real spherical harmonics for unit
    Ambisonic vector `(x=front, y=left, z=up)`. For every order `l in 0..3`, `sum_m Y_l^m^2 = 1`."""
    var c = Array[Float32, HOA_CHANNELS](fill=Float32(0.0))
    var x2 = x * x
    var y2 = y * y
    var z2 = z * z
    var s3 = Float32(1.7320508075688772)      # sqrt(3)
    var s15 = Float32(3.872983346207417)      # sqrt(15)
    var s5_8 = Float32(0.7905694150420949)    # sqrt(5/8)
    var s3_8 = Float32(0.6123724356957945)    # sqrt(3/8)

    # Order 0 (ACN 0)
    c[0] = Float32(1.0)
    # Order 1 (ACN 1..3)
    c[1] = y
    c[2] = z
    c[3] = x
    # Order 2 (ACN 4..8)
    c[4] = s3 * x * y
    c[5] = s3 * y * z
    c[6] = Float32(0.5) * (Float32(3.0) * z2 - Float32(1.0))
    c[7] = s3 * x * z
    c[8] = Float32(0.5) * s3 * (x2 - y2)
    # Order 3 (ACN 9..15)
    c[9] = s5_8 * y * (Float32(3.0) * x2 - y2)
    c[10] = s15 * x * y * z
    c[11] = s3_8 * y * (Float32(5.0) * z2 - Float32(1.0))
    c[12] = Float32(0.5) * z * (Float32(5.0) * z2 - Float32(3.0))
    c[13] = s3_8 * x * (Float32(5.0) * z2 - Float32(1.0))
    c[14] = Float32(0.5) * s15 * z * (x2 - y2)
    c[15] = s5_8 * x * (x2 - Float32(3.0) * y2)
    return c^


@always_inline
def hoa_encode_dir(dir_world: Vec3) -> Array[Float32, HOA_CHANNELS]:
    """Encodes a Flint world direction (`+X=right, +Y=up, -Z=forward`) into 16 ACN/SN3D channels."""
    var dx = _fin_f32(dir_world.x, 0.0)
    var dy = _fin_f32(dir_world.y, 0.0)
    var dz = _fin_f32(dir_world.z, -1.0)
    var l2 = dx * dx + dy * dy + dz * dz
    if l2 <= Float32(1.0e-10):
        return hoa_encode_xyz(Float32(1.0), Float32(0.0), Float32(0.0))
    var inv = Float32(1.0) / sqrt(l2)
    return hoa_encode_xyz(-dz * inv, -dx * inv, dy * inv)


@always_inline
def hoa_encode_az_el(azimuth_rad: Float32, elevation_rad: Float32) -> Array[Float32, HOA_CHANNELS]:
    """Encodes Ambisonic azimuth (CCW from front, +left) and elevation into 16 ACN/SN3D channels."""
    var az = _fin_f32(azimuth_rad, 0.0)
    var el = _fin_f32(elevation_rad, 0.0)
    var cel = cos(el)
    return hoa_encode_xyz(cel * cos(az), cel * sin(az), sin(el))


struct HoaBus(Copyable, Movable):
    """16-channel interleaved ACN/SN3D 3rd-Order Ambisonics soundfield buffer."""
    var frames: Int
    var samples: List[Float32]  # length = frames * 16

    def __init__(out self, frames: Int = 256):
        var n = max(1, frames)
        self.frames = n
        self.samples = List[Float32](length=n * HOA_CHANNELS, fill=Float32(0.0))

    def clear(mut self):
        for i in range(len(self.samples)):
            self.samples[i] = Float32(0.0)

    def clear_frames(mut self, frames: Int):
        var n = min(self.frames, max(0, frames)) * HOA_CHANNELS
        for i in range(n):
            self.samples[i] = Float32(0.0)

    def encode_mono(mut self, mono: List[Float32], dir_world: Vec3, gain: Float32 = 1.0):
        self.encode_mono_frames(mono, min(self.frames, len(mono)), dir_world, gain)

    def encode_mono_frames(mut self, mono: List[Float32], frames: Int, dir_world: Vec3, gain: Float32 = 1.0):
        var g = _fin_f32(gain, 1.0)
        var coeffs = hoa_encode_dir(dir_world)
        for ch in range(HOA_CHANNELS):
            coeffs[ch] *= g
        var n = min(min(self.frames, len(mono)), max(0, frames))
        for i in range(n):
            var s = _fin_f32(mono[i], 0.0)
            var base = i * HOA_CHANNELS
            for ch in range(HOA_CHANNELS):
                self.samples[base + ch] += coeffs[ch] * s

    def encode_mono_az_el(mut self, mono: List[Float32], azimuth_rad: Float32, elevation_rad: Float32, gain: Float32 = 1.0):
        var g = _fin_f32(gain, 1.0)
        var coeffs = hoa_encode_az_el(azimuth_rad, elevation_rad)
        for ch in range(HOA_CHANNELS):
            coeffs[ch] *= g
        var n = min(self.frames, len(mono))
        for i in range(n):
            var s = _fin_f32(mono[i], 0.0)
            var base = i * HOA_CHANNELS
            for ch in range(HOA_CHANNELS):
                self.samples[base + ch] += coeffs[ch] * s

    def encode_mono_smoothed(
        mut self,
        mono: List[Float32],
        frames: Int,
        start_dir: Vec3,
        end_dir: Vec3,
        start_gain: Float32 = 1.0,
        end_gain: Float32 = 1.0,
    ):
        var n = min(min(self.frames, len(mono)), max(0, frames))
        if n <= 0:
            return
        var c0 = hoa_encode_dir(start_dir)
        var c1 = hoa_encode_dir(end_dir)
        var g0 = _fin_f32(start_gain, 1.0)
        var g1 = _fin_f32(end_gain, 1.0)
        var inv_n = Float32(1.0) / Float32(n)
        var step = Array[Float32, HOA_CHANNELS](fill=Float32(0.0))
        var cur = Array[Float32, HOA_CHANNELS](fill=Float32(0.0))
        for ch in range(HOA_CHANNELS):
            cur[ch] = c0[ch] * g0
            step[ch] = (c1[ch] * g1 - cur[ch]) * inv_n
        for i in range(n):
            var s = _fin_f32(mono[i], 0.0)
            var base = i * HOA_CHANNELS
            for ch in range(HOA_CHANNELS):
                self.samples[base + ch] += cur[ch] * s
                cur[ch] += step[ch]

    def total_energy(self) -> Float64:
        var acc = Float64(0.0)
        for i in range(len(self.samples)):
            var v = Float64(self.samples[i])
            acc += v * v
        return acc

    def order_energy(self, order: Int) -> Float64:
        if order < 0 or order > HOA_ORDER:
            return Float64(0.0)
        var ch_start = order * order
        var ch_end = (order + 1) * (order + 1)
        var acc = Float64(0.0)
        for i in range(self.frames):
            var base = i * HOA_CHANNELS
            for ch in range(ch_start, ch_end):
                var v = Float64(self.samples[base + ch])
                acc += v * v
        return acc


def _lebedev26_points() -> Tuple[Array[Vec3, 26], Array[Float32, 26]]:
    """Exact degree-7 Lebedev spherical quadrature (26 points, integrates all products of
    spherical harmonics up to l=3 exactly to machine precision)."""
    var pts = Array[Vec3, 26](fill=Vec3())
    var wts = Array[Float32, 26](fill=Float32(0.0))
    var w_axis = Float32(1.0 / 21.0)
    var w_edge = Float32(4.0 / 105.0)
    var w_vert = Float32(9.0 / 280.0)
    var s2 = Float32(0.7071067811865476)
    var s3 = Float32(0.5773502691896257)
    # 6 axis points
    pts[0] = Vec3(1.0, 0.0, 0.0);  pts[1] = Vec3(-1.0, 0.0, 0.0)
    pts[2] = Vec3(0.0, 1.0, 0.0);  pts[3] = Vec3(0.0, -1.0, 0.0)
    pts[4] = Vec3(0.0, 0.0, 1.0);  pts[5] = Vec3(0.0, 0.0, -1.0)
    for i in range(6):
        wts[i] = w_axis
    # 12 edge-midpoint points
    pts[6] = Vec3(s2, s2, 0.0);    pts[7] = Vec3(s2, -s2, 0.0)
    pts[8] = Vec3(-s2, s2, 0.0);   pts[9] = Vec3(-s2, -s2, 0.0)
    pts[10] = Vec3(s2, 0.0, s2);   pts[11] = Vec3(s2, 0.0, -s2)
    pts[12] = Vec3(-s2, 0.0, s2);  pts[13] = Vec3(-s2, 0.0, -s2)
    pts[14] = Vec3(0.0, s2, s2);   pts[15] = Vec3(0.0, s2, -s2)
    pts[16] = Vec3(0.0, -s2, s2);  pts[17] = Vec3(0.0, -s2, -s2)
    for i in range(6, 18):
        wts[i] = w_edge
    # 8 cube vertex points
    pts[18] = Vec3(s3, s3, s3);    pts[19] = Vec3(s3, s3, -s3)
    pts[20] = Vec3(s3, -s3, s3);   pts[21] = Vec3(s3, -s3, -s3)
    pts[22] = Vec3(-s3, s3, s3);   pts[23] = Vec3(-s3, s3, -s3)
    pts[24] = Vec3(-s3, -s3, s3);  pts[25] = Vec3(-s3, -s3, -s3)
    for i in range(18, 26):
        wts[i] = w_vert
    return (pts^, wts^)


struct HoaRotator(Copyable, Movable):
    """Exact orthogonal block-diagonal Wigner-D rotator for 3rd-order HOA (`l = 0, 1, 2, 3`).
    Built via exact degree-7 Lebedev spherical projection (`D^(l)_{ab} = (2l+1) sum w_k Y_a(R v_k) Y_b(v_k)`),
    preserving every order's soundfield energy to Float32 precision."""
    var d1: Array[Float32, 9]   # 3x3 for l=1 (ACN 1..3)
    var d2: Array[Float32, 25]  # 5x5 for l=2 (ACN 4..8)
    var d3: Array[Float32, 49]  # 7x7 for l=3 (ACN 9..15)

    def __init__(out self):
        self.d1 = Array[Float32, 9](fill=Float32(0.0))
        self.d2 = Array[Float32, 25](fill=Float32(0.0))
        self.d3 = Array[Float32, 49](fill=Float32(0.0))
        for i in range(3):
            self.d1[i * 3 + i] = Float32(1.0)
        for i in range(5):
            self.d2[i * 5 + i] = Float32(1.0)
        for i in range(7):
            self.d3[i * 7 + i] = Float32(1.0)

    @staticmethod
    def from_ambisonic_3x3(
        axx: Float32, axy: Float32, axz: Float32,
        ayx: Float32, ayy: Float32, ayz: Float32,
        azx: Float32, azy: Float32, azz: Float32,
    ) -> Self:
        """Constructs exact Wigner-D blocks `(l=1, 2, 3)` from a 3x3 orthogonal rotation matrix `R`
        acting on Ambisonic unit vectors `(x=front, y=left, z=up)`."""
        var out = Self()
        for i in range(9):
            out.d1[i] = Float32(0.0)
        for i in range(25):
            out.d2[i] = Float32(0.0)
        for i in range(49):
            out.d3[i] = Float32(0.0)

        var leb = _lebedev26_points()
        ref pts = leb[0]
        ref wts = leb[1]
        for k in range(26):
            var v = pts[k]
            var w = wts[k]
            var rx = axx * v.x + axy * v.y + axz * v.z
            var ry = ayx * v.x + ayy * v.y + ayz * v.z
            var rz = azx * v.x + azy * v.y + azz * v.z
            var y_orig = hoa_encode_xyz(v.x, v.y, v.z)
            var y_rot = hoa_encode_xyz(rx, ry, rz)
            # l=1 (channels 1..3), factor 2l+1 = 3
            var w1 = w * Float32(3.0)
            for a in range(3):
                var ya = y_rot[1 + a] * w1
                for b in range(3):
                    out.d1[a * 3 + b] += ya * y_orig[1 + b]
            # l=2 (channels 4..8), factor 2l+1 = 5
            var w2 = w * Float32(5.0)
            for a in range(5):
                var ya = y_rot[4 + a] * w2
                for b in range(5):
                    out.d2[a * 5 + b] += ya * y_orig[4 + b]
            # l=3 (channels 9..15), factor 2l+1 = 7
            var w3 = w * Float32(7.0)
            for a in range(7):
                var ya = y_rot[9 + a] * w3
                for b in range(7):
                    out.d3[a * 7 + b] += ya * y_orig[9 + b]
        return out^

    @staticmethod
    def from_euler(yaw_rad: Float32, pitch_rad: Float32, roll_rad: Float32) -> Self:
        var y = _fin_f32(yaw_rad, 0.0)
        var p = _fin_f32(pitch_rad, 0.0)
        var r = _fin_f32(roll_rad, 0.0)
        var cy = cos(y); var sy = sin(y)
        var cp = cos(p); var sp = sin(p)
        var cr = cos(r); var sr = sin(r)
        return Self.from_ambisonic_3x3(
            cp * cy, -cp * sy, sp,
            cr * sy + sr * sp * cy, cr * cy - sr * sp * sy, -sr * cp,
            sr * sy - cr * sp * cy, sr * cy + cr * sp * sy, cr * cp,
        )

    @staticmethod
    def from_quat(q_in: Quat) -> Self:
        """Builds an exact 3rd-order Wigner-D rotator for world-to-listener quaternion `q_in`."""
        var foa_r = FoaRotator.from_quat(q_in)
        # FoaRotator operates on (Y, Z, X) rows [r0*, r1*, r2*]. Map back to (X, Y, Z):
        # X' = r22*X + r20*Y + r21*Z
        # Y' = r02*X + r00*Y + r01*Z
        # Z' = r12*X + r10*Y + r11*Z
        return Self.from_ambisonic_3x3(
            foa_r.r22, foa_r.r20, foa_r.r21,
            foa_r.r02, foa_r.r00, foa_r.r01,
            foa_r.r12, foa_r.r10, foa_r.r11,
        )

    @staticmethod
    def from_basis(fwd: Vec3, right: Vec3, up: Vec3) -> Self:
        """Builds an exact 3rd-order Wigner-D rotator from listener `(fwd, right, up)` basis vectors."""
        var foa_r = FoaRotator.from_basis(fwd, right, up)
        return Self.from_ambisonic_3x3(
            foa_r.r22, foa_r.r20, foa_r.r21,
            foa_r.r02, foa_r.r00, foa_r.r01,
            foa_r.r12, foa_r.r10, foa_r.r11,
        )

    def rotate_bus_frames(self, mut bus: HoaBus, frames: Int):
        var n = min(bus.frames, max(0, frames))
        var tmp = Array[Float32, HOA_CHANNELS](fill=Float32(0.0))
        for i in range(n):
            var base = i * HOA_CHANNELS
            for ch in range(HOA_CHANNELS):
                tmp[ch] = bus.samples[base + ch]
            # l=0 invariant
            bus.samples[base + 0] = tmp[0]
            # l=1
            for a in range(3):
                var acc = Float32(0.0)
                for b in range(3):
                    acc += self.d1[a * 3 + b] * tmp[1 + b]
                bus.samples[base + 1 + a] = acc
            # l=2
            for a in range(5):
                var acc = Float32(0.0)
                for b in range(5):
                    acc += self.d2[a * 5 + b] * tmp[4 + b]
                bus.samples[base + 4 + a] = acc
            # l=3
            for a in range(7):
                var acc = Float32(0.0)
                for b in range(7):
                    acc += self.d3[a * 7 + b] * tmp[9 + b]
                bus.samples[base + 9 + a] = acc

    def rotate_bus(self, mut bus: HoaBus):
        self.rotate_bus_frames(bus, bus.frames)


struct HoaDecoder(Movable):
    """Dual-band Max-rE 3rd-order HOA decoder (basic weights <700 Hz, Max-rE weights >700 Hz)."""
    var sample_rate: Float32
    var xover_l: CytomicSVF
    var xover_r: CytomicSVF
    var max_re_w: Array[Float32, HOA_CHANNELS]

    def __init__(out self, sample_rate: Float32 = 48000.0):
        var sr = max(Float32(8000.0), _fin_f32(sample_rate, 48000.0))
        self.sample_rate = sr
        self.xover_l = CytomicSVF(700.0, 0.707, sr)
        self.xover_r = CytomicSVF(700.0, 0.707, sr)
        # 3rd-order Max-rE per-order weights (Daniel / Zotter & Frank):
        # l=0: 1.0, l=1: 0.861136, l=2: 0.612272, l=3: 0.304699
        self.max_re_w = Array[Float32, HOA_CHANNELS](fill=Float32(1.0))
        for ch in range(1, 4):
            self.max_re_w[ch] = Float32(0.8611363)
        for ch in range(4, 9):
            self.max_re_w[ch] = Float32(0.6122720)
        for ch in range(9, 16):
            self.max_re_w[ch] = Float32(0.3046990)

    def decode_dualband_stereo_frames(
        mut self, bus: HoaBus, mut out_lr: List[Float32], frames: Int, additive: Bool = False
    ):
        """Dual-band Max-rE stereo decode over virtual left (+60 deg) and right (-60 deg) beams."""
        var n = min(bus.frames, max(0, frames))
        var need = n * 2
        if len(out_lr) < need:
            out_lr.resize(need, Float32(0.0))
        var beam_l = hoa_encode_az_el(Float32(DSP_PI / 3.0), Float32(0.0))
        var beam_r = hoa_encode_az_el(Float32(-DSP_PI / 3.0), Float32(0.0))
        var norm = Float32(0.25)
        for i in range(n):
            var base = i * HOA_CHANNELS
            var lo_l = Float32(0.0)
            var lo_r = Float32(0.0)
            var hi_l = Float32(0.0)
            var hi_r = Float32(0.0)
            for ch in range(HOA_CHANNELS):
                var s = bus.samples[base + ch]
                var bl = beam_l[ch] * norm
                var br = beam_r[ch] * norm
                lo_l += s * bl
                lo_r += s * br
                var w = self.max_re_w[ch]
                hi_l += s * bl * w
                hi_r += s * br * w
            var l_low = self.xover_l.process(lo_l)
            var l_hi = hi_l - self.xover_l.lp
            var r_low = self.xover_r.process(lo_r)
            var r_hi = hi_r - self.xover_r.lp
            var out_l = soft_clip_tanh(l_low + l_hi)
            var out_r = soft_clip_tanh(r_low + r_hi)
            if additive:
                out_lr[i * 2 + 0] += out_l
                out_lr[i * 2 + 1] += out_r
            else:
                out_lr[i * 2 + 0] = out_l
                out_lr[i * 2 + 1] = out_r


# ---------------------------------------------------------------------------
# Pure-Mojo MagLS SOFA/KEMAR HRIR Binaural Decoder (Point-Source + HOA/FOA SH)
# ---------------------------------------------------------------------------


def _synthesize_kemar_hrir_pair(
    az_rad: Float32,
    el_rad: Float32,
    sample_rate: Float32,
    mut h_l: List[Float32],
    mut h_r: List[Float32],
):
    """Synthesizes a physically modeled KEMAR-compatible 64-tap binaural HRIR pair for
    `(az_rad, el_rad)` with Woodworth spherical-head ITD, frequency-dependent head shadow ILD,
    concha resonance (~4.2 kHz), elevation/front-back pinna spectral notch (~6.5-11 kHz), and
    torso shoulder bounce."""
    var n = HRIR_TAPS
    var re_l = List[Float32](length=n, fill=Float32(0.0))
    var im_l = List[Float32](length=n, fill=Float32(0.0))
    var re_r = List[Float32](length=n, fill=Float32(0.0))
    var im_r = List[Float32](length=n, fill=Float32(0.0))

    var cel = cos(el_rad)
    var x = cel * cos(az_rad)  # +front, -back
    var y = cel * sin(az_rad)  # +left,  -right
    var z = sin(el_rad)        # +up,    -down

    # Angle of incidence relative to left ear (0, +1, 0) and right ear (0, -1, 0)
    var theta_l = max(Float32(-1.0), min(Float32(1.0), y))   # +1 at left ear, -1 at right ear
    var theta_r = -theta_l

    # Woodworth spherical-head ITD (head radius a = 0.0875 m, c = 343 m/s -> a/c = 0.255 ms)
    # Base causal delay = 20 samples so both ears sit comfortably inside [4..44] taps
    var base_delay = Float32(20.0)
    var max_itd_s = Float32(0.00068) * sample_rate
    # Left ear receives earlier when source is on left (y > 0)
    var delay_l = base_delay - Float32(0.5) * max_itd_s * (theta_l * Float32(0.85) + Float32(0.15) * theta_l * abs(theta_l))
    var delay_r = base_delay - Float32(0.5) * max_itd_s * (theta_r * Float32(0.85) + Float32(0.15) * theta_r * abs(theta_r))

    # Pinna notch frequency varies with elevation (elevated -> higher notch) & front/back asymmetry
    var f_notch_base = Float32(7600.0) + z * Float32(2200.0) + x * Float32(850.0)
    var f_concha = Float32(4100.0) + x * Float32(350.0)
    var front_bright = Float32(1.0) + x * Float32(0.16)

    var half_n = n >> 1
    var df = sample_rate / Float32(n)
    for k in range(half_n + 1):
        var freq = Float32(k) * df
        var f_khz = freq / Float32(1000.0)

        # Head-shadow diffraction gain (Brown-Duda pole/zero magnitude model)
        var alpha_l = Float32(1.0) + Float32(0.5) * theta_l
        var alpha_r = Float32(1.0) + Float32(0.5) * theta_r
        var w_head = freq / Float32(1800.0)
        var w2 = w_head * w_head
        var mag_head_l = sqrt((Float32(1.0) + alpha_l * alpha_l * w2) / (Float32(1.0) + w2))
        var mag_head_r = sqrt((Float32(1.0) + alpha_r * alpha_r * w2) / (Float32(1.0) + w2))

        # Pinna concha resonance (+2.5 dB peak around ~4.1 kHz) & elevation notch (-6..-9 dB)
        var d_concha = (freq - f_concha) / Float32(1300.0)
        var concha_boost = Float32(1.0) + Float32(0.28) * exp(-d_concha * d_concha)
        var d_notch = (freq - f_notch_base) / Float32(1150.0)
        var notch_depth = Float32(0.52) - Float32(0.12) * max(Float32(0.0), z)
        var pinna_notch = Float32(1.0) - notch_depth * exp(-d_notch * d_notch)
        var hf_shelf = front_bright if f_khz > Float32(3.0) else (Float32(1.0) + (front_bright - Float32(1.0)) * (f_khz / Float32(3.0)))
        var nyq_taper = cos(Float32(k) * Float32(DSP_PI) / Float32(n))
        var spec_common = concha_boost * pinna_notch * hf_shelf * (Float32(0.35) + Float32(0.65) * nyq_taper)

        var mag_l = mag_head_l * spec_common
        var mag_r = mag_head_r * spec_common

        var ph_l = -Float32(DSP_TAU) * Float32(k) * delay_l / Float32(n)
        var ph_r = -Float32(DSP_TAU) * Float32(k) * delay_r / Float32(n)
        re_l[k] = mag_l * cos(ph_l)
        im_l[k] = mag_l * sin(ph_l)
        re_r[k] = mag_r * cos(ph_r)
        im_r[k] = mag_r * sin(ph_r)

    for k in range(1, half_n):
        re_l[n - k] = re_l[k]
        im_l[n - k] = -im_l[k]
        re_r[n - k] = re_r[k]
        im_r[n - k] = -im_r[k]

    fft_radix2(re_l, im_l, True)
    fft_radix2(re_r, im_r, True)

    if len(h_l) < n:
        h_l.resize(n, Float32(0.0))
    if len(h_r) < n:
        h_r.resize(n, Float32(0.0))
    # Apply gentle Hann edge fade on first/last 4 taps to prevent circular wrap clicks
    for i in range(n):
        var win = Float32(1.0)
        if i < 4:
            win = Float32(0.5) * (Float32(1.0) - cos(Float32(DSP_PI) * Float32(i) / Float32(4.0)))
        elif i >= n - 4:
            win = Float32(0.5) * (Float32(1.0) - cos(Float32(DSP_PI) * Float32(n - 1 - i) / Float32(4.0)))
        h_l[i] = re_l[i] * win
        h_r[i] = re_r[i] * win


struct HrirBinauralDecoder(Copyable, Movable):
    """Pure-Mojo MagLS SOFA/KEMAR HRIR Binaural Decoder.
    Supports:
      1. Direct point-source binaural FIR convolution with bilinear azimuth/elevation HRIR interpolation.
      2. SH-domain MagLS (Magnitude Least-Squares) binaural decoding of 3rd-order `HoaBus` (16 ch)
         and 1st-order `FoaBus` (4 ch) with high-frequency diffuse-field magnitude preservation."""
    var sample_rate: Float32
    var num_az: Int
    var num_el: Int
    var ir_len: Int
    # Compact SOFA/KEMAR grid: [el * num_az + az] * ir_len
    var grid_l: List[Float32]
    var grid_r: List[Float32]
    # Precomputed MagLS SH-domain HRIR filters: [HOA_CHANNELS * ir_len]
    var sh_hrir_l: List[Float32]
    var sh_hrir_r: List[Float32]
    var magls_cutoff_hz: Float32
    # Circular history rings for zero-allocation RT convolution
    var sh_hist: List[Float32]       # [HOA_CHANNELS * ir_len]
    var sh_hist_head: Int
    var mono_hist: List[Float32]     # [ir_len]
    var mono_hist_head: Int
    var scratch_hl: List[Float32]    # [ir_len] preallocated RT scratch
    var scratch_hr: List[Float32]    # [ir_len] preallocated RT scratch

    def __init__(out self, sample_rate: Float32 = 48000.0):
        var sr = max(Float32(8000.0), _fin_f32(sample_rate, 48000.0))
        self.sample_rate = sr
        self.num_az = HRIR_NUM_AZ
        self.num_el = HRIR_NUM_EL
        self.ir_len = HRIR_TAPS
        var total_dirs = self.num_az * self.num_el
        self.grid_l = List[Float32](length=total_dirs * HRIR_TAPS, fill=Float32(0.0))
        self.grid_r = List[Float32](length=total_dirs * HRIR_TAPS, fill=Float32(0.0))
        self.sh_hrir_l = List[Float32](length=HOA_CHANNELS * HRIR_TAPS, fill=Float32(0.0))
        self.sh_hrir_r = List[Float32](length=HOA_CHANNELS * HRIR_TAPS, fill=Float32(0.0))
        # Spatial aliasing frequency for 3rd-order HOA: f_c = (3 + 0.5) * 343 / (2*pi*0.0875) ≈ 2180 Hz
        self.magls_cutoff_hz = Float32(2180.0)
        self.sh_hist = List[Float32](length=HOA_CHANNELS * HRIR_TAPS, fill=Float32(0.0))
        self.sh_hist_head = 0
        self.mono_hist = List[Float32](length=HRIR_TAPS, fill=Float32(0.0))
        self.mono_hist_head = 0
        self.scratch_hl = List[Float32](length=HRIR_TAPS, fill=Float32(0.0))
        self.scratch_hr = List[Float32](length=HRIR_TAPS, fill=Float32(0.0))

        # Populate built-in KEMAR/SOFA spherical HRIR bank
        var tmp_l = List[Float32](length=HRIR_TAPS, fill=Float32(0.0))
        var tmp_r = List[Float32](length=HRIR_TAPS, fill=Float32(0.0))
        for ei in range(self.num_el):
            var el_deg = Float32(-45.0) + Float32(ei) * Float32(15.0)
            var el_rad = el_deg * Float32(DSP_PI / 180.0)
            for ai in range(self.num_az):
                var az_rad = Float32(ai) * Float32(DSP_TAU) / Float32(self.num_az)
                _synthesize_kemar_hrir_pair(az_rad, el_rad, sr, tmp_l, tmp_r)
                var base = (ei * self.num_az + ai) * HRIR_TAPS
                for k in range(HRIR_TAPS):
                    self.grid_l[base + k] = tmp_l[k]
                    self.grid_r[base + k] = tmp_r[k]

        self.rebuild_magls_sh_filters()

    def reset(mut self):
        for i in range(len(self.sh_hist)):
            self.sh_hist[i] = Float32(0.0)
        self.sh_hist_head = 0
        for i in range(len(self.mono_hist)):
            self.mono_hist[i] = Float32(0.0)
        self.mono_hist_head = 0

    def set_hrir_pair(mut self, az_idx: Int, el_idx: Int, taps_l: List[Float32], taps_r: List[Float32]):
        """Installs custom measured SOFA HRIR taps at `(az_idx, el_idx)`."""
        if az_idx < 0 or az_idx >= self.num_az or el_idx < 0 or el_idx >= self.num_el:
            return
        var base = (el_idx * self.num_az + az_idx) * self.ir_len
        var n_l = min(self.ir_len, len(taps_l))
        var n_r = min(self.ir_len, len(taps_r))
        for k in range(self.ir_len):
            self.grid_l[base + k] = taps_l[k] if k < n_l else Float32(0.0)
            self.grid_r[base + k] = taps_r[k] if k < n_r else Float32(0.0)

    def sample_hrir_interpolated(
        self, az_rad: Float32, el_rad: Float32, mut out_l: List[Float32], mut out_r: List[Float32]
    ):
        """Bilinearly interpolates a 64-tap L/R HRIR pair from the spherical grid."""
        var n = self.ir_len
        if len(out_l) < n:
            out_l.resize(n, Float32(0.0))
        if len(out_r) < n:
            out_r.resize(n, Float32(0.0))
        # Wrap azimuth into [0, 2*pi)
        var az = _fin_f32(az_rad, 0.0)
        az = az - floor(az / Float32(DSP_TAU)) * Float32(DSP_TAU)
        var az_f = az / Float32(DSP_TAU) * Float32(self.num_az)
        var a0 = Int(floor(az_f)) % self.num_az
        var a1 = (a0 + 1) % self.num_az
        var wa = az_f - floor(az_f)

        var el_deg = max(Float32(-45.0), min(Float32(45.0), _fin_f32(el_rad, 0.0) * Float32(180.0 / DSP_PI)))
        var el_f = (el_deg + Float32(45.0)) / Float32(15.0)
        var e0 = max(0, min(self.num_el - 1, Int(floor(el_f))))
        var e1 = min(self.num_el - 1, e0 + 1)
        var we = el_f - Float32(e0)

        var b00 = (e0 * self.num_az + a0) * n
        var b10 = (e0 * self.num_az + a1) * n
        var b01 = (e1 * self.num_az + a0) * n
        var b11 = (e1 * self.num_az + a1) * n
        var w00 = (Float32(1.0) - wa) * (Float32(1.0) - we)
        var w10 = wa * (Float32(1.0) - we)
        var w01 = (Float32(1.0) - wa) * we
        var w11 = wa * we
        for k in range(n):
            out_l[k] = (
                self.grid_l[b00 + k] * w00 + self.grid_l[b10 + k] * w10
                + self.grid_l[b01 + k] * w01 + self.grid_l[b11 + k] * w11
            )
            out_r[k] = (
                self.grid_r[b00 + k] * w00 + self.grid_r[b10 + k] * w10
                + self.grid_r[b01 + k] * w01 + self.grid_r[b11 + k] * w11
            )

    def rebuild_magls_sh_filters(mut self):
        """Precomputes 16-channel ACN/SN3D MagLS (Magnitude Least-Squares) SH-domain HRIR filters.
        Below `magls_cutoff_hz`: exact Lebedev-26 least-squares projection.
        Above `magls_cutoff_hz`: preserves diffuse-field magnitude energy per frequency bin so high
        frequencies do not suffer spatial-aliasing roll-off or coloration."""
        var n = self.ir_len
        var half_n = n >> 1
        var df = self.sample_rate / Float32(n)
        var leb = _lebedev26_points()
        ref pts = leb[0]
        ref wts = leb[1]

        # Precompute FFT of HRIR at all 26 Lebedev directions + their SH basis vectors
        var dir_re_l = List[Float32](length=26 * n, fill=Float32(0.0))
        var dir_im_l = List[Float32](length=26 * n, fill=Float32(0.0))
        var dir_re_r = List[Float32](length=26 * n, fill=Float32(0.0))
        var dir_im_r = List[Float32](length=26 * n, fill=Float32(0.0))
        var dir_sh = List[Float32](length=26 * HOA_CHANNELS, fill=Float32(0.0))

        var tmp_l = List[Float32](length=n, fill=Float32(0.0))
        var tmp_r = List[Float32](length=n, fill=Float32(0.0))
        var tmp_im = List[Float32](length=n, fill=Float32(0.0))
        for d in range(26):
            var v = pts[d]
            var az = atan2(v.y, v.x)
            var el = atan2(v.z, sqrt(v.x * v.x + v.y * v.y))
            self.sample_hrir_interpolated(az, el, tmp_l, tmp_r)
            for k in range(n):
                tmp_im[k] = Float32(0.0)
            fft_radix2(tmp_l, tmp_im, False)
            for k in range(n):
                dir_re_l[d * n + k] = tmp_l[k]
                dir_im_l[d * n + k] = tmp_im[k]
                tmp_im[k] = Float32(0.0)
            fft_radix2(tmp_r, tmp_im, False)
            for k in range(n):
                dir_re_r[d * n + k] = tmp_r[k]
                dir_im_r[d * n + k] = tmp_im[k]
            var sh = hoa_encode_xyz(v.x, v.y, v.z)
            for ch in range(HOA_CHANNELS):
                dir_sh[d * HOA_CHANNELS + ch] = sh[ch]

        # Project onto SH channels with MagLS high-frequency diffuse-field magnitude correction
        var sh_spec_re_l = List[Float32](length=HOA_CHANNELS * n, fill=Float32(0.0))
        var sh_spec_im_l = List[Float32](length=HOA_CHANNELS * n, fill=Float32(0.0))
        var sh_spec_re_r = List[Float32](length=HOA_CHANNELS * n, fill=Float32(0.0))
        var sh_spec_im_r = List[Float32](length=HOA_CHANNELS * n, fill=Float32(0.0))

        for k in range(half_n + 1):
            var freq = Float32(k) * df
            var target_e_l = Float32(0.0)
            var target_e_r = Float32(0.0)
            for d in range(26):
                var w = wts[d]
                var rl = dir_re_l[d * n + k]; var il = dir_im_l[d * n + k]
                var rr = dir_re_r[d * n + k]; var ir = dir_im_r[d * n + k]
                target_e_l += w * (rl * rl + il * il)
                target_e_r += w * (rr * rr + ir * ir)

            var sh_e_l = Float32(0.0)
            var sh_e_r = Float32(0.0)
            for ch in range(HOA_CHANNELS):
                var order_scale = Float32(1.0)
                if ch >= 1 and ch <= 3:
                    order_scale = Float32(3.0)
                elif ch >= 4 and ch <= 8:
                    order_scale = Float32(5.0)
                elif ch >= 9:
                    order_scale = Float32(7.0)
                var acc_rl = Float32(0.0); var acc_il = Float32(0.0)
                var acc_rr = Float32(0.0); var acc_ir = Float32(0.0)
                for d in range(26):
                    var wy = wts[d] * dir_sh[d * HOA_CHANNELS + ch] * order_scale
                    acc_rl += wy * dir_re_l[d * n + k]
                    acc_il += wy * dir_im_l[d * n + k]
                    acc_rr += wy * dir_re_r[d * n + k]
                    acc_ir += wy * dir_im_r[d * n + k]
                sh_spec_re_l[ch * n + k] = acc_rl
                sh_spec_im_l[ch * n + k] = acc_il
                sh_spec_re_r[ch * n + k] = acc_rr
                sh_spec_im_r[ch * n + k] = acc_ir
                # Diffuse energy contribution of SN3D channel `ch` is |D_ch|^2 / (2l+1)
                sh_e_l += (acc_rl * acc_rl + acc_il * acc_il) / order_scale
                sh_e_r += (acc_rr * acc_rr + acc_ir * acc_ir) / order_scale

            # MagLS blend above spatial aliasing cutoff to restore diffuse-field magnitude
            if freq > self.magls_cutoff_hz * Float32(0.75):
                var blend = min(Float32(1.0), (freq - self.magls_cutoff_hz * Float32(0.75)) / max(Float32(250.0), self.magls_cutoff_hz * Float32(0.5)))
                var corr_l = sqrt(target_e_l / max(Float32(1.0e-7), sh_e_l))
                var corr_r = sqrt(target_e_r / max(Float32(1.0e-7), sh_e_r))
                var g_l = Float32(1.0) + blend * (min(Float32(3.5), corr_l) - Float32(1.0))
                var g_r = Float32(1.0) + blend * (min(Float32(3.5), corr_r) - Float32(1.0))
                for ch in range(HOA_CHANNELS):
                    sh_spec_re_l[ch * n + k] *= g_l
                    sh_spec_im_l[ch * n + k] *= g_l
                    sh_spec_re_r[ch * n + k] *= g_r
                    sh_spec_im_r[ch * n + k] *= g_r

        # IFFT each SH channel filter into time-domain 64-tap FIR kernels
        var work_re = List[Float32](length=n, fill=Float32(0.0))
        var work_im = List[Float32](length=n, fill=Float32(0.0))
        for ch in range(HOA_CHANNELS):
            for k in range(half_n + 1):
                work_re[k] = sh_spec_re_l[ch * n + k]
                work_im[k] = sh_spec_im_l[ch * n + k]
            for k in range(1, half_n):
                work_re[n - k] = work_re[k]
                work_im[n - k] = -work_im[k]
            fft_radix2(work_re, work_im, True)
            for k in range(n):
                self.sh_hrir_l[ch * n + k] = work_re[k]

            for k in range(half_n + 1):
                work_re[k] = sh_spec_re_r[ch * n + k]
                work_im[k] = sh_spec_im_r[ch * n + k]
            for k in range(1, half_n):
                work_re[n - k] = work_re[k]
                work_im[n - k] = -work_im[k]
            fft_radix2(work_re, work_im, True)
            for k in range(n):
                self.sh_hrir_r[ch * n + k] = work_re[k]

    def render_source_hrir(
        mut self,
        mono: List[Float32],
        azimuth_rad: Float32,
        elevation_rad: Float32,
        mut out_lr: List[Float32],
        frames: Int = -1,
        additive: Bool = False,
    ):
        """Renders a mono point source at `(azimuth_rad, elevation_rad)` through bilinearly
        interpolated 64-tap KEMAR/SOFA HRIR filters into interleaved stereo `out_lr`."""
        var n = len(mono) if frames < 0 else min(len(mono), frames)
        if n <= 0:
            return
        if len(out_lr) < n * 2:
            out_lr.resize(n * 2, Float32(0.0))
        var hl = List[Float32](length=self.ir_len, fill=Float32(0.0))
        var hr = List[Float32](length=self.ir_len, fill=Float32(0.0))
        self.sample_hrir_interpolated(azimuth_rad, elevation_rad, hl, hr)
        var mask = self.ir_len - 1
        for i in range(n):
            self.mono_hist[self.mono_hist_head] = _fin_f32(mono[i], 0.0)
            var acc_l = Float32(0.0)
            var acc_r = Float32(0.0)
            for k in range(self.ir_len):
                var idx = (self.mono_hist_head - k) & mask
                var x = self.mono_hist[idx]
                acc_l += x * hl[k]
                acc_r += x * hr[k]
            self.mono_hist_head = (self.mono_hist_head + 1) & mask
            if additive:
                out_lr[i * 2 + 0] += acc_l
                out_lr[i * 2 + 1] += acc_r
            else:
                out_lr[i * 2 + 0] = acc_l
                out_lr[i * 2 + 1] = acc_r

    def decode_hoa_binaural_frames(
        mut self, bus: HoaBus, mut out_lr: List[Float32], frames: Int, additive: Bool = False
    ):
        """Zero-allocation RT MagLS SH-domain binaural decode of a 16-channel 3rd-order `HoaBus`."""
        var n = min(bus.frames, max(0, frames))
        if n <= 0:
            return
        if len(out_lr) < n * 2:
            out_lr.resize(n * 2, Float32(0.0))
        var tlen = self.ir_len
        var mask = tlen - 1
        for i in range(n):
            var src_base = i * HOA_CHANNELS
            for ch in range(HOA_CHANNELS):
                self.sh_hist[ch * tlen + self.sh_hist_head] = bus.samples[src_base + ch]
            var acc_l = Float32(0.0)
            var acc_r = Float32(0.0)
            for ch in range(HOA_CHANNELS):
                var h_off = ch * tlen
                for k in range(tlen):
                    var idx = (self.sh_hist_head - k) & mask
                    var x = self.sh_hist[h_off + idx]
                    acc_l += x * self.sh_hrir_l[h_off + k]
                    acc_r += x * self.sh_hrir_r[h_off + k]
            self.sh_hist_head = (self.sh_hist_head + 1) & mask
            var l_out = soft_clip_tanh(acc_l * Float32(0.25))
            var r_out = soft_clip_tanh(acc_r * Float32(0.25))
            if additive:
                out_lr[i * 2 + 0] += l_out
                out_lr[i * 2 + 1] += r_out
            else:
                out_lr[i * 2 + 0] = l_out
                out_lr[i * 2 + 1] = r_out

    def decode_foa_binaural_frames(
        mut self, bus: FoaBus, mut out_lr: List[Float32], frames: Int, additive: Bool = False
    ):
        """Zero-allocation RT MagLS SH-domain binaural decode of a 4-channel `FoaBus`."""
        var n = min(bus.frames, max(0, frames))
        if n <= 0:
            return
        if len(out_lr) < n * 2:
            out_lr.resize(n * 2, Float32(0.0))
        var tlen = self.ir_len
        var mask = tlen - 1
        for i in range(n):
            var f = bus.get_frame(i)
            for ch in range(FOA_CHANNELS):
                self.sh_hist[ch * tlen + self.sh_hist_head] = f[ch]
            var acc_l = Float32(0.0)
            var acc_r = Float32(0.0)
            for ch in range(FOA_CHANNELS):
                var h_off = ch * tlen
                for k in range(tlen):
                    var idx = (self.sh_hist_head - k) & mask
                    var x = self.sh_hist[h_off + idx]
                    acc_l += x * self.sh_hrir_l[h_off + k]
                    acc_r += x * self.sh_hrir_r[h_off + k]
            self.sh_hist_head = (self.sh_hist_head + 1) & mask
            var l_out = soft_clip_tanh(acc_l * Float32(0.5))
            var r_out = soft_clip_tanh(acc_r * Float32(0.5))
            if additive:
                out_lr[i * 2 + 0] += l_out
                out_lr[i * 2 + 1] += r_out
            else:
                out_lr[i * 2 + 0] = l_out
                out_lr[i * 2 + 1] = r_out
