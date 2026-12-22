"""Baked FP16 3D SDF Volume, Short-Range Cone AO/GI & 1-SPP REBLUR-Lite Denoiser (`flint.render.sdf_gi_volume`).

100% Pure Mojo 1.2 (MIT-clean algorithms, zero C/C++/Rust dependencies):
  - `bake_sdf_gi_volume(meshes, nx, ny, nz)`: Bakes a scene-wide 3D signed/unsigned distance
    field + surface albedo volume from arbitrary `NativeMesh`es for real-time AO & 1-bounce GI
    (designed for both CPU/Vulkan probes and Flint's WebGL2/WebGPU gallery renderer!).
  - `f32_to_f16_bits` / `f16_bits_to_f32` & `export_fp16_sdf_volume`: Compact IEEE-754 half-float
    (FP16) binary packing (`FLSD` header + bounds + FP16 distance + RGB8 albedo) for direct
    3D texture upload in WebGPU/WebGL2.
  - `trace_sdf_ao_and_gi`: Zero-BVH cone-traced ambient occlusion + 1-bounce indirect sky/albedo GI.
  - `denoise_reblur_lite`: Edge-stopping à-trous spatial + temporal EMA 1-SPP denoiser
    preserving sharp normal and depth discontinuities.
"""
from std.collections import List
from std.math import abs, cos, floor, isfinite, max, min, sin, sqrt
from std.memory import bitcast
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.aaa_visbuffer import (
    AAA_PUSH_WORDS,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_POST_SCRATCH,
    emit_camera_ray,
    emit_vec3_cross,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_sky_atmosphere import emit_oct_decode_normal_spv


# ---------------------------------------------------------------------------
# 1. Pure-Mojo IEEE-754 Float16 (FP16) Codec
# ---------------------------------------------------------------------------


def f32_to_f16_bits(val: Float32) -> UInt16:
    """Encodes IEEE-754 Float32 to IEEE-754 binary16 (`UInt16`) in Pure Mojo."""
    if not isfinite(val):
        return UInt16(0)
    var bits = bitcast[DType.uint32](val)
    var sign = (bits >> UInt32(16)) & UInt32(0x8000)
    var exp = Int((bits >> UInt32(23)) & UInt32(0xFF)) - 127
    var mant = bits & UInt32(0x007FFFFF)

    if exp < -24:
        return UInt16(sign)
    if exp < -14:
        # Subnormal half
        var shift = UInt32(-14 - exp)
        var sub = (mant | UInt32(0x00800000)) >> (shift + UInt32(13))
        return UInt16(sign | (sub & UInt32(0x03FF)))
    if exp > 15:
        # Clamp to max finite half (65504.0)
        return UInt16(sign | UInt32(0x7BFF))
    var h_exp = UInt32(exp + 15) << UInt32(10)
    var h_mant = (mant + UInt32(0x00001000)) >> UInt32(13)
    return UInt16(sign | (h_exp + h_mant))


def f16_bits_to_f32(h: UInt16) -> Float32:
    """Decodes IEEE-754 binary16 (`UInt16`) back to Float32."""
    var bits = UInt32(h)
    var sign = (bits & UInt32(0x8000)) << UInt32(16)
    var exp = Int((bits >> UInt32(10)) & UInt32(0x1F))
    var mant = bits & UInt32(0x03FF)
    if exp == 0:
        if mant == 0:
            return bitcast[DType.float32](sign)
        var m = mant
        var e = -14
        while (m & UInt32(0x0400)) == 0:
            m <<= UInt32(1)
            e -= 1
        m &= UInt32(0x03FF)
        var fbits = sign | (UInt32(e + 127) << UInt32(23)) | (m << UInt32(13))
        return bitcast[DType.float32](fbits)
    if exp == 31:
        return Float32(0.0)
    var fbits = sign | (UInt32(exp - 15 + 127) << UInt32(23)) | (mant << UInt32(13))
    return bitcast[DType.float32](fbits)


# ---------------------------------------------------------------------------
# 2. Baked 3D SDF + Albedo Volume & FP16 Web Export
# ---------------------------------------------------------------------------


struct SdfGiVolume(Copyable, Movable):
    """Scene-wide 3D SDF + surface albedo volume for fast cone-traced AO & 1-bounce GI."""

    var bounds_min: Vec3
    var bounds_max: Vec3
    var nx: Int
    var ny: Int
    var nz: Int
    var dist: List[Float32]
    var albedo_r: List[UInt8]
    var albedo_g: List[UInt8]
    var albedo_b: List[UInt8]

    def __init__(out self, bounds_min: Vec3, bounds_max: Vec3, nx: Int, ny: Int, nz: Int):
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        self.nx = max(2, nx)
        self.ny = max(2, ny)
        self.nz = max(2, nz)
        var n = self.nx * self.ny * self.nz
        self.dist = List[Float32](length=n, fill=Float32(1.0e6))
        self.albedo_r = List[UInt8](length=n, fill=UInt8(128))
        self.albedo_g = List[UInt8](length=n, fill=UInt8(128))
        self.albedo_b = List[UInt8](length=n, fill=UInt8(128))

    @always_inline
    def idx(self, x: Int, y: Int, z: Int) -> Int:
        return (y * self.nz + z) * self.nx + x

    def voxel_size(self) -> Vec3:
        var ext = self.bounds_max - self.bounds_min
        return Vec3(
            ext.x / Float32(self.nx),
            ext.y / Float32(self.ny),
            ext.z / Float32(self.nz),
        )

    def sample_distance(self, p: Vec3) -> Float32:
        """Trilinearly interpolated distance at world position `p`."""
        var ext = self.bounds_max - self.bounds_min
        var fx = (p.x - self.bounds_min.x) / max(Float32(1.0e-5), ext.x) * Float32(self.nx) - Float32(0.5)
        var fy = (p.y - self.bounds_min.y) / max(Float32(1.0e-5), ext.y) * Float32(self.ny) - Float32(0.5)
        var fz = (p.z - self.bounds_min.z) / max(Float32(1.0e-5), ext.z) * Float32(self.nz) - Float32(0.5)
        var x0 = max(0, min(self.nx - 1, Int(floor(fx))))
        var y0 = max(0, min(self.ny - 1, Int(floor(fy))))
        var z0 = max(0, min(self.nz - 1, Int(floor(fz))))
        var x1 = min(self.nx - 1, x0 + 1)
        var y1 = min(self.ny - 1, y0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
        var ty = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
        var tz = max(Float32(0.0), min(Float32(1.0), fz - Float32(z0)))

        var d000 = self.dist[self.idx(x0, y0, z0)]
        var d100 = self.dist[self.idx(x1, y0, z0)]
        var d010 = self.dist[self.idx(x0, y1, z0)]
        var d110 = self.dist[self.idx(x1, y1, z0)]
        var d001 = self.dist[self.idx(x0, y0, z1)]
        var d101 = self.dist[self.idx(x1, y0, z1)]
        var d011 = self.dist[self.idx(x0, y1, z1)]
        var d111 = self.dist[self.idx(x1, y1, z1)]

        var dx00 = d000 + (d100 - d000) * tx
        var dx10 = d010 + (d110 - d010) * tx
        var dx01 = d001 + (d101 - d001) * tx
        var dx11 = d011 + (d111 - d011) * tx
        var dxy0 = dx00 + (dx10 - dx00) * ty
        var dxy1 = dx01 + (dx11 - dx01) * ty
        return dxy0 + (dxy1 - dxy0) * tz

    def sample_albedo(self, p: Vec3) -> Vec3:
        var ext = self.bounds_max - self.bounds_min
        var x = max(0, min(self.nx - 1, Int(floor((p.x - self.bounds_min.x) / max(Float32(1.0e-5), ext.x) * Float32(self.nx)))))
        var y = max(0, min(self.ny - 1, Int(floor((p.y - self.bounds_min.y) / max(Float32(1.0e-5), ext.y) * Float32(self.ny)))))
        var z = max(0, min(self.nz - 1, Int(floor((p.z - self.bounds_min.z) / max(Float32(1.0e-5), ext.z) * Float32(self.nz)))))
        var k = self.idx(x, y, z)
        return Vec3(
            Float32(self.albedo_r[k]) / Float32(255.0),
            Float32(self.albedo_g[k]) / Float32(255.0),
            Float32(self.albedo_b[k]) / Float32(255.0),
        )


@always_inline
def _point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Float32:
    var ab = b - a
    var ac = c - a
    var ap = p - a
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return ap.length_squared()
    var bp = p - b
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return bp.length_squared()
    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / max(Float32(1.0e-8), d1 - d3)
        return (p - (a + ab * v)).length_squared()
    var cp = p - c
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return cp.length_squared()
    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / max(Float32(1.0e-8), d2 - d6)
        return (p - (a + ac * w)).length_squared()
    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var w = (d4 - d3) / max(Float32(1.0e-8), (d4 - d3) + (d5 - d6))
        return (p - (b + (c - b) * w)).length_squared()
    var denom = Float32(1.0) / max(Float32(1.0e-8), va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    return (p - (a + ab * v + ac * w)).length_squared()


def bake_sdf_gi_volume(
    meshes: List[NativeMesh],
    nx: Int = 24,
    ny: Int = 24,
    nz: Int = 24,
    padding_m: Float32 = Float32(0.5),
) -> SdfGiVolume:
    """Bakes a 3D unsigned distance + surface albedo field via narrow-band rasterization + Eikonal fast sweep."""
    var has_any = False
    var lo = Vec3(0, 0, 0)
    var hi = Vec3(1, 1, 1)
    for mi in range(len(meshes)):
        ref m = meshes[mi]
        var vc = m.vertex_count()
        for i in range(vc):
            var p = Vec3(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2])
            if not has_any:
                lo = p; hi = p; has_any = True
            else:
                lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var pad = Vec3(padding_m, padding_m, padding_m)
    var vol = SdfGiVolume(lo - pad, hi + pad, nx, ny, nz)
    if not has_any:
        return vol^

    var vs = vol.voxel_size()
    var max_v = max(vs.x, max(vs.y, vs.z))
    var band_vox = 2

    # 1. Exact point-to-triangle distance in a narrow band around every triangle + albedo splat
    for mi in range(len(meshes)):
        ref m = meshes[mi]
        var vc = m.vertex_count()
        var ic = len(m.indices)
        var has_col = len(m.colors) >= vc * 4
        var def_r = UInt8((m.base_color >> 16) & 255)
        var def_g = UInt8((m.base_color >> 8) & 255)
        var def_b = UInt8(m.base_color & 255)
        for t in range(0, ic - 2, 3):
            var i0 = m.indices[t]
            var i1 = m.indices[t + 1]
            var i2 = m.indices[t + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
                continue
            var p0 = Vec3(m.positions[i0 * 3], m.positions[i0 * 3 + 1], m.positions[i0 * 3 + 2])
            var p1 = Vec3(m.positions[i1 * 3], m.positions[i1 * 3 + 1], m.positions[i1 * 3 + 2])
            var p2 = Vec3(m.positions[i2 * 3], m.positions[i2 * 3 + 1], m.positions[i2 * 3 + 2])
            var cr = UInt8((Int(m.colors[i0 * 4]) + Int(m.colors[i1 * 4]) + Int(m.colors[i2 * 4])) // 3) if has_col else def_r
            var cg = UInt8((Int(m.colors[i0 * 4 + 1]) + Int(m.colors[i1 * 4 + 1]) + Int(m.colors[i2 * 4 + 1])) // 3) if has_col else def_g
            var cb = UInt8((Int(m.colors[i0 * 4 + 2]) + Int(m.colors[i1 * 4 + 2]) + Int(m.colors[i2 * 4 + 2])) // 3) if has_col else def_b

            var tlo = Vec3(min(p0.x, min(p1.x, p2.x)), min(p0.y, min(p1.y, p2.y)), min(p0.z, min(p1.z, p2.z)))
            var thi = Vec3(max(p0.x, max(p1.x, p2.x)), max(p0.y, max(p1.y, p2.y)), max(p0.z, max(p1.z, p2.z)))
            var x0 = max(0, Int(floor((tlo.x - vol.bounds_min.x) / vs.x)) - band_vox)
            var x1 = min(vol.nx - 1, Int(floor((thi.x - vol.bounds_min.x) / vs.x)) + band_vox)
            var y0 = max(0, Int(floor((tlo.y - vol.bounds_min.y) / vs.y)) - band_vox)
            var y1 = min(vol.ny - 1, Int(floor((thi.y - vol.bounds_min.y) / vs.y)) + band_vox)
            var z0 = max(0, Int(floor((tlo.z - vol.bounds_min.z) / vs.z)) - band_vox)
            var z1 = min(vol.nz - 1, Int(floor((thi.z - vol.bounds_min.z) / vs.z)) + band_vox)

            for vy in range(y0, y1 + 1):
                var wy = vol.bounds_min.y + (Float32(vy) + Float32(0.5)) * vs.y
                for vz in range(z0, z1 + 1):
                    var wz = vol.bounds_min.z + (Float32(vz) + Float32(0.5)) * vs.z
                    for vx in range(x0, x1 + 1):
                        var wx = vol.bounds_min.x + (Float32(vx) + Float32(0.5)) * vs.x
                        var d = sqrt(_point_tri_dist_sq(Vec3(wx, wy, wz), p0, p1, p2))
                        var k = vol.idx(vx, vy, vz)
                        if d < vol.dist[k]:
                            vol.dist[k] = d
                            vol.albedo_r[k] = cr
                            vol.albedo_g[k] = cg
                            vol.albedo_b[k] = cb

    # 2. Fast Sweeping (2 forward/backward sweeps along all 3 axes) to propagate distance + albedo everywhere
    var step_x = vs.x
    var step_y = vs.y
    var step_z = vs.z
    var diag_xy = sqrt(vs.x * vs.x + vs.y * vs.y)
    var diag_xz = sqrt(vs.x * vs.x + vs.z * vs.z)
    var diag_yz = sqrt(vs.y * vs.y + vs.z * vs.z)
    var _unused_diag = max_v

    for sweep in range(2):
        var rev = sweep == 1
        for yi in range(vol.ny):
            var y = (vol.ny - 1 - yi) if rev else yi
            for zi in range(vol.nz):
                var z = (vol.nz - 1 - zi) if rev else zi
                for xi in range(vol.nx):
                    var x = (vol.nx - 1 - xi) if rev else xi
                    var k = vol.idx(x, y, z)
                    var cur = vol.dist[k]
                    var best_src = -1

                    # 6 face neighbors + 12 edge diagonals
                    if x > 0:
                        var nk = vol.idx(x - 1, y, z)
                        if vol.dist[nk] + step_x < cur:
                            cur = vol.dist[nk] + step_x; best_src = nk
                    if x + 1 < vol.nx:
                        var nk = vol.idx(x + 1, y, z)
                        if vol.dist[nk] + step_x < cur:
                            cur = vol.dist[nk] + step_x; best_src = nk
                    if y > 0:
                        var nk = vol.idx(x, y - 1, z)
                        if vol.dist[nk] + step_y < cur:
                            cur = vol.dist[nk] + step_y; best_src = nk
                    if y + 1 < vol.ny:
                        var nk = vol.idx(x, y + 1, z)
                        if vol.dist[nk] + step_y < cur:
                            cur = vol.dist[nk] + step_y; best_src = nk
                    if z > 0:
                        var nk = vol.idx(x, y, z - 1)
                        if vol.dist[nk] + step_z < cur:
                            cur = vol.dist[nk] + step_z; best_src = nk
                    if z + 1 < vol.nz:
                        var nk = vol.idx(x, y, z + 1)
                        if vol.dist[nk] + step_z < cur:
                            cur = vol.dist[nk] + step_z; best_src = nk

                    # Key diagonals for isotropic Euclidean accuracy
                    var dx_s = 1 if rev else -1
                    var dy_s = 1 if rev else -1
                    var dz_s = 1 if rev else -1
                    if x + dx_s >= 0 and x + dx_s < vol.nx and y + dy_s >= 0 and y + dy_s < vol.ny:
                        var nk = vol.idx(x + dx_s, y + dy_s, z)
                        if vol.dist[nk] + diag_xy < cur:
                            cur = vol.dist[nk] + diag_xy; best_src = nk
                    if x + dx_s >= 0 and x + dx_s < vol.nx and z + dz_s >= 0 and z + dz_s < vol.nz:
                        var nk = vol.idx(x + dx_s, y, z + dz_s)
                        if vol.dist[nk] + diag_xz < cur:
                            cur = vol.dist[nk] + diag_xz; best_src = nk
                    if y + dy_s >= 0 and y + dy_s < vol.ny and z + dz_s >= 0 and z + dz_s < vol.nz:
                        var nk = vol.idx(x, y + dy_s, z + dz_s)
                        if vol.dist[nk] + diag_yz < cur:
                            cur = vol.dist[nk] + diag_yz; best_src = nk

                    if best_src >= 0:
                        vol.dist[k] = cur
                        vol.albedo_r[k] = vol.albedo_r[best_src]
                        vol.albedo_g[k] = vol.albedo_g[best_src]
                        vol.albedo_b[k] = vol.albedo_b[best_src]
    _ = _unused_diag
    return vol^


def _push_u32(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 255))
    out.append(UInt8((v >> 8) & 255))
    out.append(UInt8((v >> 16) & 255))
    out.append(UInt8((v >> 24) & 255))


def _push_f32(mut out: List[UInt8], v: Float32):
    var u = bitcast[DType.uint32](v)
    _push_u32(out, Int(u))


def export_fp16_sdf_volume(vol: SdfGiVolume) -> List[UInt8]:
    """Exports a compact binary FP16 SDF + RGB8 albedo volume (`FLSD`) for WebGPU/WebGL2 viewers."""
    var n = vol.nx * vol.ny * vol.nz
    var out = List[UInt8](capacity=44 + n * 5)
    # Magic "FLSD", version 1
    out.append(UInt8(0x46)); out.append(UInt8(0x4C)); out.append(UInt8(0x53)); out.append(UInt8(0x44))
    _push_u32(out, 1)
    _push_u32(out, vol.nx)
    _push_u32(out, vol.ny)
    _push_u32(out, vol.nz)
    _push_f32(out, vol.bounds_min.x)
    _push_f32(out, vol.bounds_min.y)
    _push_f32(out, vol.bounds_min.z)
    _push_f32(out, vol.bounds_max.x)
    _push_f32(out, vol.bounds_max.y)
    _push_f32(out, vol.bounds_max.z)
    for i in range(n):
        var h = f32_to_f16_bits(vol.dist[i])
        out.append(UInt8(h & UInt16(255)))
        out.append(UInt8((h >> UInt16(8)) & UInt16(255)))
    for i in range(n):
        out.append(vol.albedo_r[i])
        out.append(vol.albedo_g[i])
        out.append(vol.albedo_b[i])
    return out^


# ---------------------------------------------------------------------------
# 3. Short-Range SDF Cone AO & 1-Bounce Indirect GI
# ---------------------------------------------------------------------------


struct SdfGiSample(Copyable, ImplicitlyCopyable, Movable):
    """Evaluated ambient occlusion `[0, 1]` and 1-bounce indirect RGB irradiance."""

    var ao: Float32
    var indirect_rgb: Vec3

    def __init__(out self, ao: Float32 = Float32(1.0), indirect_rgb: Vec3 = Vec3(0, 0, 0)):
        self.ao = ao
        self.indirect_rgb = indirect_rgb


def trace_sdf_ao_and_gi(
    vol: SdfGiVolume,
    pos: Vec3,
    normal: Vec3,
    sky_color: Vec3 = Vec3(0.45, 0.58, 0.78),
    sun_bounce_color: Vec3 = Vec3(1.0, 0.92, 0.78),
    max_dist: Float32 = Float32(2.5),
    steps: Int = 5,
) -> SdfGiSample:
    """Fast 5-cone SDF AO + 1-bounce indirect albedo GI using only trilinear SDF lookups."""
    var n = normal.normalized()
    var ref_v = Vec3(0, 1, 0) if abs(n.y) < Float32(0.9) else Vec3(1, 0, 0)
    var t1 = ref_v.cross(n).normalized()
    var t2 = n.cross(t1).normalized()

    var cones = List[Vec3]()
    cones.append(n)
    cones.append((n * Float32(0.65) + t1 * Float32(0.76)).normalized())
    cones.append((n * Float32(0.65) - t1 * Float32(0.76)).normalized())
    cones.append((n * Float32(0.65) + t2 * Float32(0.76)).normalized())
    cones.append((n * Float32(0.65) - t2 * Float32(0.76)).normalized())

    var vs = vol.voxel_size()
    var bias = max(vs.x, max(vs.y, vs.z)) * Float32(0.65)
    var n_steps = max(2, steps)
    var ao_sum = Float32(0.0)
    var gi_acc = Vec3(0, 0, 0)

    for ci in range(5):
        var dir = cones[ci]
        var occ = Float32(0.0)
        var weight = Float32(0.5)
        var hit_gi = Vec3(0, 0, 0)
        var hit_found = False

        for s in range(1, n_steps + 1):
            var t = bias + max_dist * (Float32(s * s) / Float32(n_steps * n_steps))
            var sp = pos + dir * t
            var d = vol.sample_distance(sp)
            var expected_r = t * Float32(0.55)
            var ratio = max(Float32(0.0), min(Float32(1.0), d / max(Float32(1.0e-4), expected_r)))
            occ += (Float32(1.0) - ratio) * weight
            if (not hit_found) and d < expected_r * Float32(0.55):
                var alb = vol.sample_albedo(sp)
                hit_gi = Vec3(alb.x * sun_bounce_color.x, alb.y * sun_bounce_color.y, alb.z * sun_bounce_color.z) * Float32(0.65)
                hit_found = True
            weight *= Float32(0.55)

        var vis = max(Float32(0.0), min(Float32(1.0), Float32(1.0) - occ))
        ao_sum += vis
        var cone_col = sky_color * vis + hit_gi * (Float32(1.0) - vis)
        gi_acc = gi_acc + cone_col

    return SdfGiSample(ao_sum * Float32(0.2), gi_acc * Float32(0.2))


# ---------------------------------------------------------------------------
# 4. 1-SPP REBLUR-Lite Edge-Stopping Spatial-Temporal Denoiser
# ---------------------------------------------------------------------------


def denoise_reblur_lite(
    noisy_rgb: List[Vec3],
    prev_rgb: List[Vec3],
    normals: List[Vec3],
    depths: List[Float32],
    width: Int,
    height: Int,
    temporal_alpha: Float32 = Float32(0.2),
    depth_sigma: Float32 = Float32(0.15),
    normal_power: Float32 = Float32(16.0),
    atrous_passes: Int = 2,
) -> List[Vec3]:
    """REBLUR-lite edge-stopping spatial-temporal denoiser for 1-SPP GI buffers."""
    var w = max(1, width)
    var h = max(1, height)
    var n = w * h
    if len(noisy_rgb) < n or len(normals) < n or len(depths) < n:
        return noisy_rgb.copy()

    # Step 1: Temporal EMA blend with history (if supplied)
    var cur = List[Vec3](capacity=n)
    var has_prev = len(prev_rgb) >= n
    var alpha = max(Float32(0.01), min(Float32(1.0), temporal_alpha))
    for i in range(n):
        if has_prev:
            cur.append(prev_rgb[i] * (Float32(1.0) - alpha) + noisy_rgb[i] * alpha)
        else:
            cur.append(noisy_rgb[i])

    # Step 2: Edge-stopping 3x3 à-trous wavelet spatial passes (step = 1, 2, 4...)
    var k_w: List[Float32] = [Float32(0.25), Float32(0.5), Float32(0.25)]
    var inv_ds = Float32(1.0) / max(Float32(1.0e-4), depth_sigma)
    var step = 1

    for _ in range(max(1, atrous_passes)):
        var nxt = List[Vec3](length=n, fill=Vec3(0, 0, 0))
        for y in range(h):
            for x in range(w):
                var cidx = y * w + x
                var cn = normals[cidx].normalized()
                var cd = depths[cidx]
                var acc = Vec3(0, 0, 0)
                var wsum = Float32(0.0)
                for dy in range(-1, 2):
                    var sy = max(0, min(h - 1, y + dy * step))
                    for dx in range(-1, 2):
                        var sx = max(0, min(w - 1, x + dx * step))
                        var sidx = sy * w + sx
                        var kw = k_w[dx + 1] * k_w[dy + 1]
                        var nd = max(Float32(0.0), cn.dot(normals[sidx].normalized()))
                        # Fast integer-like normal edge stop (nd^4 * nd^4 ...)
                        var n2 = nd * nd
                        var n4 = n2 * n2
                        var nw = (n4 * n4) if normal_power >= Float32(8.0) else n4
                        var dd = abs(cd - depths[sidx]) * inv_ds
                        var dw = Float32(1.0) / (Float32(1.0) + dd * dd * Float32(4.0))
                        var wt = kw * nw * dw
                        acc = acc + cur[sidx] * wt
                        wsum += wt
                nxt[cidx] = acc * (Float32(1.0) / wsum) if wsum > Float32(1.0e-6) else cur[cidx]
        cur = nxt^
        step *= 2
    return cur^


# ---------------------------------------------------------------------------
# 5. Live Vulkan GPU Upload & Non-RT SDF Cone-AO + 1-Bounce GI Compute Pass
# ---------------------------------------------------------------------------

comptime SDF_GI_VOL_HEADER_WORDS: Int = 12


@always_inline
def _read_u32_le(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


def parse_fp16_sdf_volume_to_gpu_words(
    flsd_bytes: List[UInt8],
    max_dist: Float32 = Float32(2.5),
    gi_strength: Float32 = Float32(0.55),
) -> List[UInt32]:
    """Parses an `export_fp16_sdf_volume` (`FLSD`) binary payload into GPU SSBO `UInt32` words.

    Layout in `BIND_AAA_HISTORY[vol_word_off ..]`:
      - Header (`SDF_GI_VOL_HEADER_WORDS = 12` words):
        `[0]=nx, [1]=ny, [2]=nz, [3]=flags(1=valid), [4..6]=bounds_min.xyz (f32 bits),
         [7..9]=bounds_max.xyz (f32 bits), [10]=max_dist (f32 bits), [11]=gi_strength (f32 bits)`
      - Voxels (`2 * nx * ny * nz` words):
        For voxel `k = (y * nz + z) * nx + x`:
          - `word0`: `pack_f16x2(dist_f16, albedo_r_f16)`
          - `word1`: `pack_f16x2(albedo_g_f16, albedo_b_f16)`
    Returns an empty list if the `FLSD` header or byte length is invalid.
    """
    var out = List[UInt32]()
    if len(flsd_bytes) < 44:
        return out^
    # Verify magic "FLSD"
    if (
        flsd_bytes[0] != UInt8(0x46)
        or flsd_bytes[1] != UInt8(0x4C)
        or flsd_bytes[2] != UInt8(0x53)
        or flsd_bytes[3] != UInt8(0x44)
    ):
        return out^
    var version = Int(_read_u32_le(flsd_bytes, 4))
    if version != 1:
        return out^
    var nx = Int(_read_u32_le(flsd_bytes, 8))
    var ny = Int(_read_u32_le(flsd_bytes, 12))
    var nz = Int(_read_u32_le(flsd_bytes, 16))
    if nx < 2 or ny < 2 or nz < 2:
        return out^
    var n = nx * ny * nz
    if len(flsd_bytes) < 44 + n * 5:
        return out^

    out.reserve(SDF_GI_VOL_HEADER_WORDS + n * 2)
    out.append(UInt32(nx))
    out.append(UInt32(ny))
    out.append(UInt32(nz))
    out.append(UInt32(1))
    out.append(_read_u32_le(flsd_bytes, 20))  # bounds_min.x
    out.append(_read_u32_le(flsd_bytes, 24))  # bounds_min.y
    out.append(_read_u32_le(flsd_bytes, 28))  # bounds_min.z
    out.append(_read_u32_le(flsd_bytes, 32))  # bounds_max.x
    out.append(_read_u32_le(flsd_bytes, 36))  # bounds_max.y
    out.append(_read_u32_le(flsd_bytes, 40))  # bounds_max.z
    out.append(bitcast[DType.uint32](max(Float32(0.25), max_dist)))
    out.append(bitcast[DType.uint32](max(Float32(0.0), gi_strength)))

    var dist_base = 44
    var alb_base = 44 + n * 2
    var inv255 = Float32(1.0) / Float32(255.0)
    for i in range(n):
        var h_dist = UInt32(flsd_bytes[dist_base + i * 2]) | (UInt32(flsd_bytes[dist_base + i * 2 + 1]) << UInt32(8))
        var h_r = UInt32(f32_to_f16_bits(Float32(flsd_bytes[alb_base + i * 3 + 0]) * inv255))
        var h_g = UInt32(f32_to_f16_bits(Float32(flsd_bytes[alb_base + i * 3 + 1]) * inv255))
        var h_b = UInt32(f32_to_f16_bits(Float32(flsd_bytes[alb_base + i * 3 + 2]) * inv255))
        out.append(h_dist | (h_r << UInt32(16)))
        out.append(h_g | (h_b << UInt32(16)))
    return out^


def sdf_gi_volume_cone_ao_gi_shader() -> List[UInt32]:
    """Live Vulkan non-RT 5-cone SDF AO + 1-bounce indirect GI compute shader.

    Reads the `FLSD`-uploaded FP16 distance + RGB8 albedo 3D volume from `BIND_AAA_HISTORY[push[2]..]`
    and modulates/injects short-range cone AO and 1-bounce albedo GI into `BIND_AAA_HDR_OUT` for
    non-RT frames (zero BVH / zero hardware ray queries required).

    Push constants:
      - `push[0]`: `render_w`
      - `push[1]`: `render_h`
      - `push[2]`: `vol_word_off` in `BIND_AAA_HISTORY`
      - `push[3]`: `ao_weight_bits` (Float32, e.g. `0.55`)
      - `push[4]`: `gi_weight_bits` (Float32, e.g. `0.45`)
      - `push[5]`: `demod_gi_flag` (1 when `BIND_AAA_HDR_OUT[0..2]` holds demodulated GI)
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
    )
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var vol_off = s.push_word(2)
    var ao_w = s.push_float(3)
    var gi_w = s.push_float(4)
    var demod_gi = s.ine(s.push_word(5), s.uint(0))
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    # Validate volume header
    var valid_flag = s.load_word(b_hist, s.iadd(vol_off, s.uint(3)))
    s.return_if(s.ieq(valid_flag, s.uint(0)))

    var pix = s.iadd(s.imul(py, w_u), px)
    var h_base = s.imul(pix, s.uint(8))
    var z_lin = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    s.return_if(s.fgt(z_lin, s.float(50000.0)))

    # Reconstruct exact world position via `emit_camera_ray` + `z_lin / dot(rdir, cam_fwd)` (handles perspective & ortho!)
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var fx0 = s.fsub(s.fadd(s.float_from_uint(px), s.float(0.5)), s.fmul(jit_x, s.fmul(fw, s.float(0.5))))
    var fy0 = s.fadd(s.fadd(s.float_from_uint(py), s.float(0.5)), s.fmul(jit_y, s.fmul(fh, s.float(0.5))))
    var u_ndc = s.fsub(s.fmul(s.fdiv(fx0, fw), s.float(2.0)), s.float(1.0))
    var v_ndc = s.fsub(s.float(1.0), s.fmul(s.fdiv(fy0, fh), s.float(2.0)))
    var cam_ray = emit_camera_ray(s, b_globals, u_ndc, v_ndc)
    var rorg = cam_ray.origin
    var rdir = cam_ray.direction
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(1e-4), emit_vec3_dot(s, rdir[0], rdir[1], rdir[2], fwd_x, fwd_y, fwd_z))
    var t_ray = s.fdiv(z_lin, cos_fwd)
    var wx = s.fma(rdir[0], t_ray, rorg[0])
    var wy = s.fma(rdir[1], t_ray, rorg[1])
    var wz = s.fma(rdir[2], t_ray, rorg[2])

    # Decode octahedral surface normal from `b_hdr[6..7]`
    var oct_x = s.load_float(b_hdr, s.iadd(h_base, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(h_base, s.uint(7)))
    var wn = emit_oct_decode_normal_spv(s, oct_x, oct_y)

    # Load volume header
    var nx_u = s.load_word(b_hist, vol_off)
    var ny_u = s.load_word(b_hist, s.iadd(vol_off, s.uint(1)))
    var nz_u = s.load_word(b_hist, s.iadd(vol_off, s.uint(2)))
    var nx_f = s.float_from_uint(nx_u)
    var ny_f = s.float_from_uint(ny_u)
    var nz_f = s.float_from_uint(nz_u)
    var bmin_x = s.load_float(b_hist, s.iadd(vol_off, s.uint(4)))
    var bmin_y = s.load_float(b_hist, s.iadd(vol_off, s.uint(5)))
    var bmin_z = s.load_float(b_hist, s.iadd(vol_off, s.uint(6)))
    var bmax_x = s.load_float(b_hist, s.iadd(vol_off, s.uint(7)))
    var bmax_y = s.load_float(b_hist, s.iadd(vol_off, s.uint(8)))
    var bmax_z = s.load_float(b_hist, s.iadd(vol_off, s.uint(9)))
    var max_dist = s.load_float(b_hist, s.iadd(vol_off, s.uint(10)))
    var vol_str = s.load_float(b_hist, s.iadd(vol_off, s.uint(11)))
    var vox_base = s.iadd(vol_off, s.uint(UInt32(SDF_GI_VOL_HEADER_WORDS)))

    # Early-out if surface point is outside SDF volume AABB
    var out_box = s.logical_or(
        s.logical_or(s.flt(wx, bmin_x), s.fgt(wx, bmax_x)),
        s.logical_or(
            s.logical_or(s.flt(wy, bmin_y), s.fgt(wy, bmax_y)),
            s.logical_or(s.flt(wz, bmin_z), s.fgt(wz, bmax_z)),
        ),
    )
    s.return_if(out_box)

    var inv_ex = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), s.fsub(bmax_x, bmin_x)))
    var inv_ey = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), s.fsub(bmax_y, bmin_y)))
    var inv_ez = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), s.fsub(bmax_z, bmin_z)))
    var vs_x = s.fdiv(s.fsub(bmax_x, bmin_x), nx_f)
    var vs_y = s.fdiv(s.fsub(bmax_y, bmin_y), ny_f)
    var vs_z = s.fdiv(s.fsub(bmax_z, bmin_z), nz_f)
    var bias = s.fmul(s.nmax(vs_x, s.nmax(vs_y, vs_z)), s.float(0.65))

    # Tangent basis around surface normal for 5-cone fan
    var use_x = s.fge(s.fabs(wn[1]), s.float(0.9))
    var rx = s.select_f(use_x, s.float(1.0), s.float(0.0))
    var ry = s.select_f(use_x, s.float(0.0), s.float(1.0))
    var rz = s.float(0.0)
    var t1_raw = emit_vec3_cross(s, rx, ry, rz, wn[0], wn[1], wn[2])
    var t1 = emit_vec3_normalize(s, t1_raw[0], t1_raw[1], t1_raw[2])
    var t2_raw = emit_vec3_cross(s, wn[0], wn[1], wn[2], t1[0], t1[1], t1[2])
    var t2 = emit_vec3_normalize(s, t2_raw[0], t2_raw[1], t2_raw[2])

    var ao_acc = s.fvar(s.float(0.0))
    var gi_r_acc = s.fvar(s.float(0.0))
    var gi_g_acc = s.fvar(s.float(0.0))
    var gi_b_acc = s.fvar(s.float(0.0))
    var nx_m1 = s.isub(nx_u, s.uint(1))
    var ny_m1 = s.isub(ny_u, s.uint(1))
    var nz_m1 = s.isub(nz_u, s.uint(1))

    # 5 cones: normal + 4 tilted 48-degree hemisphere cones
    var cone_dirs = [
        wn,
        emit_vec3_normalize(s, s.fma(t1[0], s.float(0.76), s.fmul(wn[0], s.float(0.65))), s.fma(t1[1], s.float(0.76), s.fmul(wn[1], s.float(0.65))), s.fma(t1[2], s.float(0.76), s.fmul(wn[2], s.float(0.65)))),
        emit_vec3_normalize(s, s.fma(t1[0], s.float(-0.76), s.fmul(wn[0], s.float(0.65))), s.fma(t1[1], s.float(-0.76), s.fmul(wn[1], s.float(0.65))), s.fma(t1[2], s.float(-0.76), s.fmul(wn[2], s.float(0.65)))),
        emit_vec3_normalize(s, s.fma(t2[0], s.float(0.76), s.fmul(wn[0], s.float(0.65))), s.fma(t2[1], s.float(0.76), s.fmul(wn[1], s.float(0.65))), s.fma(t2[2], s.float(0.76), s.fmul(wn[2], s.float(0.65)))),
        emit_vec3_normalize(s, s.fma(t2[0], s.float(-0.76), s.fmul(wn[0], s.float(0.65))), s.fma(t2[1], s.float(-0.76), s.fmul(wn[1], s.float(0.65))), s.fma(t2[2], s.float(-0.76), s.fmul(wn[2], s.float(0.65)))),
    ]
    for ci in range(5):
        var cd = cone_dirs[ci]
        var occ = s.fvar(s.float(0.0))
        var wt = s.fvar(s.float(0.5))
        var hr = s.fvar(s.float(0.0))
        var hg = s.fvar(s.float(0.0))
        var hb = s.fvar(s.float(0.0))
        var got_hit = s.uvar(s.uint(0))
        for st in range(1, 6):
            var frac = Float32(st * st) / Float32(25.0)
            var t = s.fma(max_dist, s.float(frac), bias)
            var sx = s.fma(cd[0], t, wx)
            var sy = s.fma(cd[1], t, wy)
            var sz = s.fma(cd[2], t, wz)
            # Trilinear `FLSD` volume sampling (voxel centers at `i + 0.5`)
            var gx_f = s.nmax(s.float(0.0), s.nmin(s.fsub(nx_f, s.float(1.0)), s.fsub(s.fmul(s.fmul(s.fsub(sx, bmin_x), inv_ex), nx_f), s.float(0.5))))
            var gy_f = s.nmax(s.float(0.0), s.nmin(s.fsub(ny_f, s.float(1.0)), s.fsub(s.fmul(s.fmul(s.fsub(sy, bmin_y), inv_ey), ny_f), s.float(0.5))))
            var gz_f = s.nmax(s.float(0.0), s.nmin(s.fsub(nz_f, s.float(1.0)), s.fsub(s.fmul(s.fmul(s.fsub(sz, bmin_z), inv_ez), nz_f), s.float(0.5))))
            var gx0 = s.ffloor(gx_f)
            var gy0 = s.ffloor(gy_f)
            var gz0 = s.ffloor(gz_f)
            var fx_t = s.fsub(gx_f, gx0)
            var fy_t = s.fsub(gy_f, gy0)
            var fz_t = s.fsub(gz_f, gz0)
            var ox_t = s.fsub(s.float(1.0), fx_t)
            var oy_t = s.fsub(s.float(1.0), fy_t)
            var oz_t = s.fsub(s.float(1.0), fz_t)
            var vx0 = s.umin(s.uint_from_float(gx0), nx_m1)
            var vy0 = s.umin(s.uint_from_float(gy0), ny_m1)
            var vz0 = s.umin(s.uint_from_float(gz0), nz_m1)
            var vx1 = s.umin(s.iadd(vx0, s.uint(1)), nx_m1)
            var vy1 = s.umin(s.iadd(vy0, s.uint(1)), ny_m1)
            var vz1 = s.umin(s.iadd(vz0, s.uint(1)), nz_m1)

            var tri_d = s.fvar(s.float(0.0))
            var tri_r = s.fvar(s.float(0.0))
            var tri_g = s.fvar(s.float(0.0))
            var tri_b = s.fvar(s.float(0.0))
            for cy_i in range(2):
                var cy_u = vy0 if cy_i == 0 else vy1
                var wy_c = oy_t if cy_i == 0 else fy_t
                var y_row = s.imul(cy_u, nz_u)
                for cz_i in range(2):
                    var cz_u = vz0 if cz_i == 0 else vz1
                    var wyz_c = s.fmul(wy_c, oz_t if cz_i == 0 else fz_t)
                    var yz_row = s.imul(s.iadd(y_row, cz_u), nx_u)
                    for cx_i in range(2):
                        var cx_u = vx0 if cx_i == 0 else vx1
                        var w_c = s.fmul(wyz_c, ox_t if cx_i == 0 else fx_t)
                        var v_off = s.iadd(vox_base, s.imul(s.iadd(yz_row, cx_u), s.uint(2)))
                        var cw0 = s.unpack_f16x2(s.load_word(b_hist, v_off))
                        var cw1 = s.unpack_f16x2(s.load_word(b_hist, s.iadd(v_off, s.uint(1))))
                        s.store(tri_d, s.fma(cw0[0], w_c, s.load_f(tri_d)))
                        s.store(tri_r, s.fma(cw0[1], w_c, s.load_f(tri_r)))
                        s.store(tri_g, s.fma(cw1[0], w_c, s.load_f(tri_g)))
                        s.store(tri_b, s.fma(cw1[1], w_c, s.load_f(tri_b)))

            var d_val = s.load_f(tri_d)
            var exp_r = s.nmax(s.float(1e-4), s.fmul(t, s.float(0.55)))
            var ratio = s.nmax(s.float(0.0), s.nmin(s.float(1.0), s.fdiv(d_val, exp_r)))
            s.store(occ, s.fma(s.fsub(s.float(1.0), ratio), s.load_f(wt), s.load_f(occ)))
            var is_hit = s.logical_and(s.ieq(s.load_u(got_hit), s.uint(0)), s.flt(d_val, s.fmul(exp_r, s.float(0.55))))
            s.begin_if(is_hit)
            s.store(hr, s.fmul(s.load_f(tri_r), s.float(0.65)))
            s.store(hg, s.fmul(s.load_f(tri_g), s.float(0.65)))
            s.store(hb, s.fmul(s.load_f(tri_b), s.float(0.65)))
            s.store(got_hit, s.uint(1))
            s.end_if()
            s.store(wt, s.fmul(s.load_f(wt), s.float(0.55)))
        var vis = s.nmax(s.float(0.0), s.nmin(s.float(1.0), s.fsub(s.float(1.0), s.load_f(occ))))
        var inv_vis = s.fsub(s.float(1.0), vis)
        s.store(ao_acc, s.fadd(s.load_f(ao_acc), vis))
        s.store(gi_r_acc, s.fadd(s.load_f(gi_r_acc), s.fmul(s.load_f(hr), inv_vis)))
        s.store(gi_g_acc, s.fadd(s.load_f(gi_g_acc), s.fmul(s.load_f(hg), inv_vis)))
        s.store(gi_b_acc, s.fadd(s.load_f(gi_b_acc), s.fmul(s.load_f(hb), inv_vis)))

    var ao_final = s.fmul(s.load_f(ao_acc), s.float(0.2))
    var gi_scale = s.fmul(s.fmul(gi_w, vol_str), s.float(0.2))
    var gi_r = s.fmul(s.load_f(gi_r_acc), gi_scale)
    var gi_g = s.fmul(s.load_f(gi_g_acc), gi_scale)
    var gi_b = s.fmul(s.load_f(gi_b_acc), gi_scale)
    var ao_mul = s.fsub(s.float(1.0), s.fmul(ao_w, s.fsub(s.float(1.0), ao_final)))

    var cur_r = s.load_float(b_hdr, h_base)
    var cur_g = s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))
    var cur_b = s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))

    # Honor `demod_gi`: when `b_hdr[0..2]` stores demodulated diffuse GI (later multiplied by
    # surface albedo in SVGF), inject un-albedo-attenuated 1-bounce irradiance directly; when
    # `demod_gi` is False, attenuate by diffuse albedo from `b_post[1024 + pix*8 + 3..5]` (if present)
    # and apply conservative AO so direct sun light is not over-darkened.
    var out_r_v = s.fvar(s.fma(cur_r, ao_mul, gi_r))
    var out_g_v = s.fvar(s.fma(cur_g, ao_mul, gi_g))
    var out_b_v = s.fvar(s.fma(cur_b, ao_mul, gi_b))
    s.begin_if(s.logical_not(demod_gi))
    var p_base = s.iadd(s.uint(1024), h_base)
    var alb_r = s.nclamp(s.load_float(b_post, s.iadd(p_base, s.uint(3))), s.float(0.0), s.float(1.0))
    var alb_g = s.nclamp(s.load_float(b_post, s.iadd(p_base, s.uint(4))), s.float(0.0), s.float(1.0))
    var alb_b = s.nclamp(s.load_float(b_post, s.iadd(p_base, s.uint(5))), s.float(0.0), s.float(1.0))
    var has_alb = s.fgt(s.fadd(alb_r, s.fadd(alb_g, alb_b)), s.float(1e-4))
    var eff_ar = s.select_f(has_alb, alb_r, s.float(1.0))
    var eff_ag = s.select_f(has_alb, alb_g, s.float(1.0))
    var eff_ab = s.select_f(has_alb, alb_b, s.float(1.0))
    var full_ao = s.fsub(s.float(1.0), s.fmul(s.fmul(ao_w, s.float(0.5)), s.fsub(s.float(1.0), ao_final)))
    s.store(out_r_v, s.fma(cur_r, full_ao, s.fmul(gi_r, eff_ar)))
    s.store(out_g_v, s.fma(cur_g, full_ao, s.fmul(gi_g, eff_ag)))
    s.store(out_b_v, s.fma(cur_b, full_ao, s.fmul(gi_b, eff_ab)))
    s.end_if()
    s.store_float(b_hdr, h_base, s.load_f(out_r_v))
    s.store_float(b_hdr, s.iadd(h_base, s.uint(1)), s.load_f(out_g_v))
    s.store_float(b_hdr, s.iadd(h_base, s.uint(2)), s.load_f(out_b_v))
    return s.finish()
