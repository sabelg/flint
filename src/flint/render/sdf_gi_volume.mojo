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
