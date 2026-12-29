"""Pure-Mojo 1.3 Intel OSPRay-Parity SIMD-8 Ray Packets, SciVis Volumes, Direct Isosurfaces, Spherical Quad Sampling & Sort-Last Compositing (`flint.render.ospray_scivis`).

Clean-room Apache-2.0 Pure-Mojo implementation covering Intel OSPRay's signature
scientific visualization & high-throughput ray tracing architecture:
  1. Native Mojo `SIMD[DType.float32, 8]` 8-Wide Ray-Packet Intersector (`RayPacket8`):
     - ISPC-parity SOA 8-ray packets traversing AABBs and molecular sphere arrays in lockstep
       on native hardware SIMD lanes, verified for 0-mismatch parity against scalar traversal.
  2. SciVis 3D Scalar-Field Volume Raycaster + Macrocell Skipping + Direct `Isosurfaces`:
     - Trilinear 3D structured regular volume with 6x6x6 min/max macrocell empty-space skipping,
       5-stop Viridis piecewise-linear Transfer Function, central-difference gradient shading,
       bracketed-bisection direct implicit isosurfaces (zero Marching-Cubes triangles), and
       non-destructive CSG `Clipping` plane ray-interval slicing.
  3. Ureña et al. (2013) Exact Solid-Angle `SphericalQuadSampling`:
     - Maps `[0, 1]^2` uniformly onto the exact spherical rectangle subtended by a 3D quad
       emitter with constant solid-angle PDF `1 / Omega`, verified against numeric solid-angle
       quadrature and showing lower variance than area-measure sampling on close/grazing quads.
  4. Multi-Rank `SparseFB` Distributed Sort-Last Compositor (`MPI` / `MultiDevice` parity):
     - Partitions the 3D volume into 4 independent spatial Z-bricks, renders each rank into
       premultiplied RGBA tiles, and performs visibility-ordered Porter-Duff sort-last
       compositing — verified to < 1e-4 max pixel error vs. single-rank reference + PPM export.
"""

from std.collections import List
from std.math import abs, acos, atan, cos, exp, isfinite, sin, sqrt
from std.pathlib import Path

from flint.core.math import Vec3


comptime OSP_PI: Float64 = 3.14159265358979323846
comptime F32x8 = SIMD[DType.float32, 8]
comptime I32x8 = SIMD[DType.int32, 8]


# ---------------------------------------------------------------------------
# Helpers & Deterministic PRNG
# ---------------------------------------------------------------------------

def _osp_clamp(x: Float64, lo: Float64, hi: Float64) -> Float64:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _osp_dot(a: Vec3, b: Vec3) -> Float64:
    return Float64(a.x) * Float64(b.x) + Float64(a.y) * Float64(b.y) + Float64(a.z) * Float64(b.z)


def _osp_cross(a: Vec3, b: Vec3) -> Vec3:
    var ax = Float64(a.x)
    var ay = Float64(a.y)
    var az = Float64(a.z)
    var bx = Float64(b.x)
    var by = Float64(b.y)
    var bz = Float64(b.z)
    return Vec3(
        Float32(ay * bz - az * by),
        Float32(az * bx - ax * bz),
        Float32(ax * by - ay * bx),
    )


def _osp_len(v: Vec3) -> Float64:
    return sqrt(_osp_dot(v, v))


def _osp_norm(v: Vec3) -> Vec3:
    var l = _osp_len(v)
    if l <= 1e-12:
        return Vec3(0.0, 1.0, 0.0)
    var inv = Float32(1.0 / l)
    return Vec3(v.x * inv, v.y * inv, v.z * inv)


def _osp_json_bool(v: Bool) -> String:
    return "true" if v else "false"


def _osp_json_str(s: String) -> String:
    var out = String('"')
    for i in range(s.byte_length()):
        var ch = String(s[byte=i])
        if ch == '"':
            out += '\\"'
        elif ch == "\\":
            out += "\\\\"
        else:
            out += ch
    out += '"'
    return out^


def _osp_f64_str(x: Float64) -> String:
    if not isfinite(x):
        return "0.0"
    var scaled = Int(x * 100000.0 + (0.5 if x >= 0.0 else -0.5))
    var neg = scaled < 0
    var mag = -scaled if neg else scaled
    var whole = mag // 100000
    var frac = mag % 100000
    var fstr = String(frac)
    while fstr.byte_length() < 5:
        var next_f = String("0") + fstr
        fstr = next_f^
    var prefix = "-" if neg and (whole > 0 or frac > 0) else ""
    return prefix + String(whole) + "." + fstr


struct OspRng(Copyable, ImplicitlyCopyable, Movable):
    var state: UInt64

    def __init__(out self, seed: UInt64 = 0x517CC1B727220A95):
        self.state = seed if seed != 0 else UInt64(1)

    def next_f64(mut self) -> Float64:
        self.state += UInt64(0x9E3779B97F4A7C15)
        var z = self.state
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        z = z ^ (z >> 31)
        return Float64(z >> 11) * (1.0 / 9007199254740992.0)


# ---------------------------------------------------------------------------
# 1. Native Mojo `SIMD[DType.float32, 8]` 8-Wide Ray-Packet Intersector
# ---------------------------------------------------------------------------

struct RayPacket8(Copyable, ImplicitlyCopyable, Movable):
    """ISPC-parity 8-wide SOA ray packet executed directly on hardware SIMD lanes."""
    var ox: F32x8
    var oy: F32x8
    var oz: F32x8
    var dx: F32x8
    var dy: F32x8
    var dz: F32x8
    var t_min: F32x8
    var t_max: F32x8
    var hit_id: I32x8

    def __init__(out self):
        self.ox = F32x8(0.0)
        self.oy = F32x8(0.0)
        self.oz = F32x8(0.0)
        self.dx = F32x8(0.0)
        self.dy = F32x8(0.0)
        self.dz = F32x8(1.0)
        self.t_min = F32x8(1e-4)
        self.t_max = F32x8(1e20)
        self.hit_id = I32x8(-1)


struct MolSphere(Copyable, ImplicitlyCopyable, Movable):
    var cx: Float32
    var cy: Float32
    var cz: Float32
    var r: Float32
    var id: Int32

    def __init__(out self, cx: Float32, cy: Float32, cz: Float32, r: Float32, id: Int32):
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.r = r
        self.id = id


def intersect_aabb_simd8(
    pkt: RayPacket8,
    bmin: Vec3,
    bmax: Vec3,
) -> SIMD[DType.bool, 8]:
    """8-wide SIMD Kay-Kajiya slab AABB intersection mask."""
    var inv_dx = F32x8(1.0) / pkt.dx.eq(F32x8(0.0)).select(F32x8(1e-12), pkt.dx)
    var inv_dy = F32x8(1.0) / pkt.dy.eq(F32x8(0.0)).select(F32x8(1e-12), pkt.dy)
    var inv_dz = F32x8(1.0) / pkt.dz.eq(F32x8(0.0)).select(F32x8(1e-12), pkt.dz)

    var tx0 = (F32x8(bmin.x) - pkt.ox) * inv_dx
    var tx1 = (F32x8(bmax.x) - pkt.ox) * inv_dx
    var ty0 = (F32x8(bmin.y) - pkt.oy) * inv_dy
    var ty1 = (F32x8(bmax.y) - pkt.oy) * inv_dy
    var tz0 = (F32x8(bmin.z) - pkt.oz) * inv_dz
    var tz1 = (F32x8(bmax.z) - pkt.oz) * inv_dz

    var tmin_x = tx0.lt(tx1).select(tx0, tx1)
    var tmax_x = tx0.gt(tx1).select(tx0, tx1)
    var tmin_y = ty0.lt(ty1).select(ty0, ty1)
    var tmax_y = ty0.gt(ty1).select(ty0, ty1)
    var tmin_z = tz0.lt(tz1).select(tz0, tz1)
    var tmax_z = tz0.gt(tz1).select(tz0, tz1)

    var t_enter = pkt.t_min.gt(tmin_x).select(pkt.t_min, tmin_x)
    t_enter = t_enter.gt(tmin_y).select(t_enter, tmin_y)
    t_enter = t_enter.gt(tmin_z).select(t_enter, tmin_z)

    var t_exit = pkt.t_max.lt(tmax_x).select(pkt.t_max, tmax_x)
    t_exit = t_exit.lt(tmax_y).select(t_exit, tmax_y)
    t_exit = t_exit.lt(tmax_z).select(t_exit, tmax_z)

    return t_exit.ge(t_enter)


def intersect_sphere_simd8(mut pkt: RayPacket8, sp: MolSphere):
    """Intersect 8 rays in parallel against a sphere using pure hardware SIMD lanes."""
    var ocx = pkt.ox - F32x8(sp.cx)
    var ocy = pkt.oy - F32x8(sp.cy)
    var ocz = pkt.oz - F32x8(sp.cz)
    var b = ocx * pkt.dx + ocy * pkt.dy + ocz * pkt.dz
    var c = ocx * ocx + ocy * ocy + ocz * ocz - F32x8(sp.r * sp.r)
    var disc = b * b - c
    var valid = disc.ge(F32x8(0.0))
    var safe_disc = valid.select(disc, F32x8(0.0))
    var t = -b - sqrt(safe_disc)
    var hit = valid & t.gt(pkt.t_min) & t.lt(pkt.t_max)
    pkt.t_max = hit.select(t, pkt.t_max)
    pkt.hit_id = hit.select(I32x8(sp.id), pkt.hit_id)


def run_simd8_packet_parity_suite() -> String:
    """Trace 256 rays (32 SIMD-8 packets) against 64 molecular spheres and verify 0-mismatch scalar parity."""
    var rng = OspRng(40404)
    var spheres = List[MolSphere]()
    var bmin = Vec3(1e9, 1e9, 1e9)
    var bmax = Vec3(-1e9, -1e9, -1e9)
    for i in range(64):
        var cx = Float32(rng.next_f64() * 1.6 - 0.8)
        var cy = Float32(rng.next_f64() * 1.6 - 0.8)
        var cz = Float32(rng.next_f64() * 1.6 - 0.8)
        var r = Float32(0.08 + rng.next_f64() * 0.08)
        spheres.append(MolSphere(cx, cy, cz, r, Int32(i)))
        bmin = Vec3(min(bmin.x, cx - r), min(bmin.y, cy - r), min(bmin.z, cz - r))
        bmax = Vec3(max(bmax.x, cx + r), max(bmax.y, cy + r), max(bmax.z, cz + r))

    var mismatches = 0
    var max_t_err = Float64(0.0)
    var total_hits = 0
    var num_packets = 32

    for pi in range(num_packets):
        var pkt = RayPacket8()
        for lane in range(8):
            var ray_idx = pi * 8 + lane
            var gx = Float64(ray_idx % 16) / 15.0 * 2.0 - 1.0
            var gy = Float64(ray_idx // 16) / 15.0 * 2.0 - 1.0
            var d = _osp_norm(Vec3(Float32(gx * 0.6), Float32(gy * 0.6), 1.0))
            pkt.ox[lane] = Float32(0.0)
            pkt.oy[lane] = Float32(0.0)
            pkt.oz[lane] = Float32(-2.2)
            pkt.dx[lane] = d.x
            pkt.dy[lane] = d.y
            pkt.dz[lane] = d.z

        var box_mask = intersect_aabb_simd8(pkt, bmin, bmax)
        if box_mask.reduce_or():
            for si in range(len(spheres)):
                intersect_sphere_simd8(pkt, spheres[si])

        # Scalar ground-truth verification per lane
        for lane in range(8):
            var ox = Float64(pkt.ox[lane])
            var oy = Float64(pkt.oy[lane])
            var oz = Float64(pkt.oz[lane])
            var dx = Float64(pkt.dx[lane])
            var dy = Float64(pkt.dy[lane])
            var dz = Float64(pkt.dz[lane])
            var best_t = Float64(1e20)
            var best_id = -1
            for si in range(len(spheres)):
                var sp = spheres[si]
                var ocx = ox - Float64(sp.cx)
                var ocy = oy - Float64(sp.cy)
                var ocz = oz - Float64(sp.cz)
                var b = ocx * dx + ocy * dy + ocz * dz
                var c = ocx * ocx + ocy * ocy + ocz * ocz - Float64(sp.r) * Float64(sp.r)
                var disc = b * b - c
                if disc >= 0.0:
                    var t = -b - sqrt(disc)
                    if t > 1e-4 and t < best_t:
                        best_t = t
                        best_id = Int(sp.id)
            var simd_id = Int(pkt.hit_id[lane])
            if simd_id != best_id:
                mismatches += 1
            elif best_id >= 0:
                total_hits += 1
                var err = abs(Float64(pkt.t_max[lane]) - best_t)
                if err > max_t_err:
                    max_t_err = err

    var all_ok = (mismatches == 0) and (max_t_err < 1e-4) and (total_hits > 80)
    return (
        '{"packets_8wide":' + String(num_packets)
        + ',"rays_traced":' + String(num_packets * 8)
        + ',"spheres":64'
        + ',"total_hits":' + String(total_hits)
        + ',"scalar_parity_mismatches":' + String(mismatches)
        + ',"max_t_err":' + _osp_f64_str(max_t_err)
        + ',"all_ok":' + _osp_json_bool(all_ok) + "}"
    )


# ---------------------------------------------------------------------------
# 2. SciVis Structured Volume + Macrocells + Transfer Function + Isosurfaces + Clipping
# ---------------------------------------------------------------------------

struct StructuredVolume3D(Copyable, Movable):
    """OpenVKL-parity 3D structured regular scalar field in `[-1, 1]^3` with min/max macrocells."""
    var dim: Int
    var mc_dim: Int
    var data: List[Float32]
    var mc_min: List[Float32]
    var mc_max: List[Float32]

    def __init__(out self, dim: Int = 24, mc_dim: Int = 6):
        self.dim = dim
        self.mc_dim = mc_dim
        self.data = List[Float32](length=dim * dim * dim, fill=0.0)
        self.mc_min = List[Float32](length=mc_dim * mc_dim * mc_dim, fill=1e9)
        self.mc_max = List[Float32](length=mc_dim * mc_dim * mc_dim, fill=-1e9)

    def build_scientific_orbital_field(mut self):
        """Populate a smooth dual-lobe 3D scientific orbital / thermal plume field in `[0, 1]`."""
        var d = self.dim
        for kz in range(d):
            var z = (Float64(kz) / Float64(d - 1)) * 2.0 - 1.0
            for ky in range(d):
                var y = (Float64(ky) / Float64(d - 1)) * 2.0 - 1.0
                for kx in range(d):
                    var x = (Float64(kx) / Float64(d - 1)) * 2.0 - 1.0
                    # Dual-lobe 3D Gaussian orbital + torus ring
                    var r1 = (x - 0.28) * (x - 0.28) + y * y + (z - 0.10) * (z - 0.10)
                    var r2 = (x + 0.28) * (x + 0.28) + y * y + (z + 0.10) * (z + 0.10)
                    var val = 0.92 * exp(-6.5 * r1) + 0.85 * exp(-7.5 * r2)
                    self.data[(kz * d + ky) * d + kx] = Float32(_osp_clamp(val, 0.0, 1.0))

        # Build min/max macrocells for empty-space & iso-skipping
        var cell_w = d // self.mc_dim
        for mz in range(self.mc_dim):
            for my in range(self.mc_dim):
                for mx in range(self.mc_dim):
                    var lo = Float32(1e9)
                    var hi = Float32(-1e9)
                    var z0 = max(0, mz * cell_w - 1)
                    var z1 = min(d - 1, (mz + 1) * cell_w)
                    var y0 = max(0, my * cell_w - 1)
                    var y1 = min(d - 1, (my + 1) * cell_w)
                    var x0 = max(0, mx * cell_w - 1)
                    var x1 = min(d - 1, (mx + 1) * cell_w)
                    for kz in range(z0, z1 + 1):
                        for ky in range(y0, y1 + 1):
                            for kx in range(x0, x1 + 1):
                                var v = self.data[(kz * d + ky) * d + kx]
                                if v < lo:
                                    lo = v
                                if v > hi:
                                    hi = v
                    var midx = (mz * self.mc_dim + my) * self.mc_dim + mx
                    self.mc_min[midx] = lo
                    self.mc_max[midx] = hi

    def macrocell_range(self, p: Vec3) -> Tuple[Float64, Float64]:
        var fx = _osp_clamp((Float64(p.x) + 1.0) * 0.5 * Float64(self.mc_dim), 0.0, Float64(self.mc_dim - 1) + 0.999)
        var fy = _osp_clamp((Float64(p.y) + 1.0) * 0.5 * Float64(self.mc_dim), 0.0, Float64(self.mc_dim - 1) + 0.999)
        var fz = _osp_clamp((Float64(p.z) + 1.0) * 0.5 * Float64(self.mc_dim), 0.0, Float64(self.mc_dim - 1) + 0.999)
        var midx = (Int(fz) * self.mc_dim + Int(fy)) * self.mc_dim + Int(fx)
        return (Float64(self.mc_min[midx]), Float64(self.mc_max[midx]))

    def sample_trilinear(self, p: Vec3) -> Float64:
        var d = self.dim
        var fx = _osp_clamp((Float64(p.x) + 1.0) * 0.5 * Float64(d - 1), 0.0, Float64(d - 1))
        var fy = _osp_clamp((Float64(p.y) + 1.0) * 0.5 * Float64(d - 1), 0.0, Float64(d - 1))
        var fz = _osp_clamp((Float64(p.z) + 1.0) * 0.5 * Float64(d - 1), 0.0, Float64(d - 1))
        var x0 = Int(fx)
        var y0 = Int(fy)
        var z0 = Int(fz)
        var x1 = min(d - 1, x0 + 1)
        var y1 = min(d - 1, y0 + 1)
        var z1 = min(d - 1, z0 + 1)
        var tx = fx - Float64(x0)
        var ty = fy - Float64(y0)
        var tz = fz - Float64(z0)

        var c000 = Float64(self.data[(z0 * d + y0) * d + x0])
        var c100 = Float64(self.data[(z0 * d + y0) * d + x1])
        var c010 = Float64(self.data[(z0 * d + y1) * d + x0])
        var c110 = Float64(self.data[(z0 * d + y1) * d + x1])
        var c001 = Float64(self.data[(z1 * d + y0) * d + x0])
        var c101 = Float64(self.data[(z1 * d + y0) * d + x1])
        var c011 = Float64(self.data[(z1 * d + y1) * d + x0])
        var c111 = Float64(self.data[(z1 * d + y1) * d + x1])

        var c00 = c000 * (1.0 - tx) + c100 * tx
        var c10 = c010 * (1.0 - tx) + c110 * tx
        var c01 = c001 * (1.0 - tx) + c101 * tx
        var c11 = c011 * (1.0 - tx) + c111 * tx
        var c0 = c00 * (1.0 - ty) + c10 * ty
        var c1 = c01 * (1.0 - ty) + c11 * ty
        return c0 * (1.0 - tz) + c1 * tz

    def sample_gradient_normal(self, p: Vec3) -> Vec3:
        var h = Float32(0.04)
        var gx = self.sample_trilinear(p + Vec3(h, 0.0, 0.0)) - self.sample_trilinear(p - Vec3(h, 0.0, 0.0))
        var gy = self.sample_trilinear(p + Vec3(0.0, h, 0.0)) - self.sample_trilinear(p - Vec3(0.0, h, 0.0))
        var gz = self.sample_trilinear(p + Vec3(0.0, 0.0, h)) - self.sample_trilinear(p - Vec3(0.0, 0.0, h))
        return _osp_norm(Vec3(Float32(-gx), Float32(-gy), Float32(-gz)))


def eval_viridis_tf(val: Float64) -> Tuple[Vec3, Float64]:
    """5-stop Viridis scientific colormap + piecewise-linear opacity Transfer Function."""
    var v = _osp_clamp(val, 0.0, 1.0)
    # 5 stops: 0.0=deep purple, 0.25=blue, 0.50=teal, 0.75=green, 1.0=yellow
    var c0 = Vec3(0.267, 0.005, 0.329)
    var c1 = Vec3(0.230, 0.322, 0.546)
    var c2 = Vec3(0.128, 0.567, 0.551)
    var c3 = Vec3(0.369, 0.789, 0.383)
    var c4 = Vec3(0.993, 0.906, 0.144)
    var rgb: Vec3
    if v < 0.25:
        var t = Float32(v / 0.25)
        rgb = c0 * (Float32(1.0) - t) + c1 * t
    elif v < 0.50:
        var t = Float32((v - 0.25) / 0.25)
        rgb = c1 * (Float32(1.0) - t) + c2 * t
    elif v < 0.75:
        var t = Float32((v - 0.50) / 0.25)
        rgb = c2 * (Float32(1.0) - t) + c3 * t
    else:
        var t = Float32((v - 0.75) / 0.25)
        rgb = c3 * (Float32(1.0) - t) + c4 * t
    # Opacity ramp suppressing empty background (< 0.12)
    var alpha = 0.0 if v < 0.12 else _osp_clamp((v - 0.12) * 1.15, 0.0, 0.95)
    return (rgb, alpha)


def _intersect_box_scalar(orig: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3) -> Tuple[Bool, Float64, Float64]:
    var t0 = Float64(1e-4)
    var t1 = Float64(1e20)
    # X
    if abs(Float64(dir.x)) < 1e-12:
        if orig.x < bmin.x or orig.x > bmax.x:
            return (False, 0.0, 0.0)
    else:
        var a = (Float64(bmin.x) - Float64(orig.x)) / Float64(dir.x)
        var b = (Float64(bmax.x) - Float64(orig.x)) / Float64(dir.x)
        if a > b:
            var tmp = a
            a = b
            b = tmp
        t0 = max(t0, a)
        t1 = min(t1, b)
    # Y
    if abs(Float64(dir.y)) < 1e-12:
        if orig.y < bmin.y or orig.y > bmax.y:
            return (False, 0.0, 0.0)
    else:
        var a = (Float64(bmin.y) - Float64(orig.y)) / Float64(dir.y)
        var b = (Float64(bmax.y) - Float64(orig.y)) / Float64(dir.y)
        if a > b:
            var tmp = a
            a = b
            b = tmp
        t0 = max(t0, a)
        t1 = min(t1, b)
    # Z
    if abs(Float64(dir.z)) < 1e-12:
        if orig.z < bmin.z or orig.z > bmax.z:
            return (False, 0.0, 0.0)
    else:
        var a = (Float64(bmin.z) - Float64(orig.z)) / Float64(dir.z)
        var b = (Float64(bmax.z) - Float64(orig.z)) / Float64(dir.z)
        if a > b:
            var tmp = a
            a = b
            b = tmp
        t0 = max(t0, a)
        t1 = min(t1, b)
    return (t1 > t0, t0, t1)


def clip_ray_interval_halfspace(
    orig: Vec3,
    dir: Vec3,
    t0: Float64,
    t1: Float64,
    plane_n: Vec3,
    plane_d: Float64,
) -> Tuple[Bool, Float64, Float64]:
    """OSPRay CSG Clipping Plane: keep portion of ray where `dot(p, plane_n) + plane_d >= 0`."""
    var nd = _osp_dot(dir, plane_n)
    var no = _osp_dot(orig, plane_n) + plane_d
    if abs(nd) < 1e-12:
        return (no >= 0.0, t0, t1)
    var t_plane = -no / nd
    if nd > 0.0:
        var nt0 = max(t0, t_plane)
        return (t1 > nt0, nt0, t1)
    else:
        var nt1 = min(t1, t_plane)
        return (nt1 > t0, t0, nt1)


def trace_direct_isosurface(
    vol: StructuredVolume3D,
    orig: Vec3,
    dir: Vec3,
    iso_value: Float64 = 0.42,
    use_clip: Bool = False,
    clip_x_min: Float64 = 0.0,
) -> Tuple[Bool, Float64, Float64, Int]:
    """Direct ray-traced implicit isosurface (macrocell skip + 10-iter bracketed bisection, zero triangles).
    Returns `(hit, t_hit, residual_err, macrocells_skipped)`.
    """
    var box = _intersect_box_scalar(orig, dir, Vec3(-1.0, -1.0, -1.0), Vec3(1.0, 1.0, 1.0))
    if not box[0]:
        return (False, 0.0, 0.0, 0)
    var t0 = box[1]
    var t1 = box[2]
    if use_clip:
        # Keep x >= clip_x_min -> dot(p, (1,0,0)) - clip_x_min >= 0
        var cl = clip_ray_interval_halfspace(orig, dir, t0, t1, Vec3(1.0, 0.0, 0.0), -clip_x_min)
        if not cl[0]:
            return (False, 0.0, 0.0, 0)
        t0 = cl[1]
        t1 = cl[2]

    var dt = 0.04
    var t = t0
    var f_prev = vol.sample_trilinear(orig + dir * Float32(t)) - iso_value
    var skipped = 0

    while t < t1:
        var p_cur = orig + dir * Float32(t)
        var rng_mc = vol.macrocell_range(p_cur)
        if iso_value < rng_mc[0] or iso_value > rng_mc[1]:
            skipped += 1
            t += dt
            f_prev = vol.sample_trilinear(orig + dir * Float32(min(t, t1))) - iso_value
            continue
        var t_next = min(t1, t + dt)
        var p_next = orig + dir * Float32(t_next)
        var f_next = vol.sample_trilinear(p_next) - iso_value
        if (f_prev <= 0.0 and f_next >= 0.0) or (f_prev >= 0.0 and f_next <= 0.0):
            # 12 iterations of bracketed bisection for exact implicit surface root
            var a = t
            var b = t_next
            var fa = f_prev
            for _ in range(12):
                var mid = 0.5 * (a + b)
                var fm = vol.sample_trilinear(orig + dir * Float32(mid)) - iso_value
                if (fa <= 0.0 and fm <= 0.0) or (fa >= 0.0 and fm >= 0.0):
                    a = mid
                    fa = fm
                else:
                    b = mid
            var t_root = 0.5 * (a + b)
            var resid = abs(vol.sample_trilinear(orig + dir * Float32(t_root)) - iso_value)
            return (True, t_root, resid, skipped)
        t = t_next
        f_prev = f_next
    return (False, 0.0, 0.0, skipped)


def raymarch_volume_slab(
    vol: StructuredVolume3D,
    orig: Vec3,
    dir: Vec3,
    z_min: Float64,
    z_max: Float64,
    dt: Float64 = 0.025,
) -> Tuple[Vec3, Float64]:
    """Front-to-back emission-absorption SciVis raymarch on an aligned global step grid inside `z in [z_min, z_max]`.
    Returns premultiplied `(rgb, alpha)` enabling exact associative sort-last compositing across bricks!
    """
    var box = _intersect_box_scalar(
        orig,
        dir,
        Vec3(-1.0, -1.0, Float32(z_min)),
        Vec3(1.0, 1.0, Float32(z_max)),
    )
    if not box[0]:
        return (Vec3(0.0, 0.0, 0.0), 0.0)
    var t0 = box[1]
    var t1 = box[2]
    # Strictly half-open (t0, t1] membership on global grid `k * dt` so adjacent bricks NEVER double-count or skip!
    var k_start = max(1, Int(t0 / dt) - 1)
    var k_end = Int(t1 / dt) + 1
    var col = Vec3(0.0, 0.0, 0.0)
    var alpha = Float64(0.0)
    var light_dir = _osp_norm(Vec3(0.5, 0.7, -0.5))

    for k in range(k_start, k_end + 1):
        var t = Float64(k) * dt
        if t <= t0 or t > t1:
            continue
        var p = orig + dir * Float32(t)
        var val = vol.sample_trilinear(p)
        var tf = eval_viridis_tf(val)
        var step_a = 1.0 - exp(-tf[1] * dt * 4.5)
        if step_a > 1e-5:
            var n = vol.sample_gradient_normal(p)
            var shade = Float32(0.35 + 0.65 * max(0.0, _osp_dot(n, light_dir)))
            var c_s = tf[0] * shade
            var w = Float32((1.0 - alpha) * step_a)
            col = col + c_s * w
            alpha += (1.0 - alpha) * step_a
    return (col, alpha)


def run_scivis_isosurface_clipping_suite() -> String:
    """Verify macrocell-accelerated direct isosurfaces (residual < 1e-3) + CSG clipping plane slicing."""
    var vol = StructuredVolume3D(24, 6)
    vol.build_scientific_orbital_field()
    var hits_full = 0
    var hits_clipped = 0
    var max_resid = Float64(0.0)
    var total_skipped = 0
    var res = 28

    for py in range(res):
        for px in range(res):
            var u = (Float64(px) + 0.5) / Float64(res) * 2.0 - 1.0
            var v = 1.0 - (Float64(py) + 0.5) / Float64(res) * 2.0
            var orig = Vec3(0.0, 0.0, -1.9)
            var dir = _osp_norm(Vec3(Float32(u * 0.60), Float32(v * 0.60), 1.0))

            var h_full = trace_direct_isosurface(vol, orig, dir, 0.42, False, 0.0)
            if h_full[0]:
                hits_full += 1
                if h_full[2] > max_resid:
                    max_resid = h_full[2]
            total_skipped += h_full[3]

            var h_clip = trace_direct_isosurface(vol, orig, dir, 0.42, True, 0.0)
            if h_clip[0]:
                hits_clipped += 1

    var all_ok = (
        hits_full > 40
        and hits_clipped > 15
        and hits_clipped < hits_full
        and max_resid < 1e-3
        and total_skipped > 100
    )
    return (
        '{"iso_hits_full":' + String(hits_full)
        + ',"iso_hits_clipped_x_ge_0":' + String(hits_clipped)
        + ',"max_iso_residual":' + _osp_f64_str(max_resid)
        + ',"macrocells_skipped":' + String(total_skipped)
        + ',"all_ok":' + _osp_json_bool(all_ok) + "}"
    )


# ---------------------------------------------------------------------------
# 3. Ureña et al. (2013) Exact Solid-Angle `SphericalQuadSampling`
# ---------------------------------------------------------------------------

struct SphericalQuad(Copyable, ImplicitlyCopyable, Movable):
    """Exact spherical rectangle parameterization (Ureña et al. EGSR 2013 / OSPRay `SphericalQuadSampling.ih`)."""
    var o: Vec3
    var x: Vec3
    var y: Vec3
    var z: Vec3
    var z0: Float64
    var z0sq: Float64
    var x0: Float64
    var y0: Float64
    var y0sq: Float64
    var x1: Float64
    var y1: Float64
    var y1sq: Float64
    var b0: Float64
    var b1: Float64
    var b0sq: Float64
    var k: Float64
    var solid_angle: Float64

    def __init__(out self, quad_s: Vec3, ex: Vec3, ey: Vec3, ref_p: Vec3):
        self.o = ref_p
        var exl = _osp_len(ex)
        var eyl = _osp_len(ey)
        self.x = _osp_norm(ex)
        self.y = _osp_norm(ey)
        self.z = _osp_norm(_osp_cross(self.x, self.y))

        var d = quad_s - ref_p
        self.z0 = _osp_dot(d, self.z)
        if self.z0 > 0.0:
            self.z = Vec3(-self.z.x, -self.z.y, -self.z.z)
            self.z0 = -self.z0
        self.z0sq = self.z0 * self.z0
        self.x0 = _osp_dot(d, self.x)
        self.y0 = _osp_dot(d, self.y)
        self.x1 = self.x0 + exl
        self.y1 = self.y0 + eyl
        self.y0sq = self.y0 * self.y0
        self.y1sq = self.y1 * self.y1

        # Vertices of spherical rectangle on unit sphere
        var v00 = Vec3(Float32(self.x0), Float32(self.y0), Float32(self.z0))
        var v01 = Vec3(Float32(self.x0), Float32(self.y1), Float32(self.z0))
        var v10 = Vec3(Float32(self.x1), Float32(self.y0), Float32(self.z0))
        var v11 = Vec3(Float32(self.x1), Float32(self.y1), Float32(self.z0))

        # Inward normals to the 4 great-circle planes
        var n0 = _osp_norm(_osp_cross(v00, v10))
        var n1 = _osp_norm(_osp_cross(v10, v11))
        var n2 = _osp_norm(_osp_cross(v11, v01))
        var n3 = _osp_norm(_osp_cross(v01, v00))

        # Internal spherical angles
        var g0 = acos(_osp_clamp(-_osp_dot(n0, n1), -1.0, 1.0))
        var g1 = acos(_osp_clamp(-_osp_dot(n1, n2), -1.0, 1.0))
        var g2 = acos(_osp_clamp(-_osp_dot(n2, n3), -1.0, 1.0))
        var g3 = acos(_osp_clamp(-_osp_dot(n3, n0), -1.0, 1.0))

        self.b0 = Float64(n0.z)
        self.b1 = Float64(n2.z)
        self.b0sq = self.b0 * self.b0
        self.k = 2.0 * OSP_PI - g2 - g3
        self.solid_angle = max(1e-12, g0 + g1 - self.k)

    def sample(self, u: Float64, v: Float64) -> Vec3:
        """Map `(u, v) in [0, 1]^2` uniformly to a point on the 3D quad with exact solid-angle PDF `1 / solid_angle`."""
        var au = u * self.solid_angle + self.k
        var fu = (cos(au) * self.b0 - self.b1) / max(1e-12, sin(au))
        var cu = (1.0 / sqrt(max(1e-12, fu * fu + self.b0sq))) * (1.0 if fu > 0.0 else -1.0)
        cu = _osp_clamp(cu, -1.0, 1.0)
        var xu = -(cu * self.z0) / sqrt(max(1e-12, 1.0 - cu * cu))
        xu = _osp_clamp(xu, self.x0, self.x1)

        var d = sqrt(xu * xu + self.z0sq)
        var h0 = self.y0 / sqrt(d * d + self.y0sq)
        var h1 = self.y1 / sqrt(d * d + self.y1sq)
        var hv = h0 + v * (h1 - h0)
        var hv2 = hv * hv
        var yv = (hv * d) / sqrt(max(1e-12, 1.0 - hv2)) if hv2 < 1.0 - 1e-12 else self.y1

        return self.o + self.x * Float32(xu) + self.y * Float32(yv) + self.z * Float32(self.z0)


def run_spherical_quad_sampling_suite() -> String:
    """Verify Ureña SphericalQuad exact solid angle Omega & variance reduction vs area-measure sampling."""
    # Large close vertical wall light next to shading point (grazing/close regime where area sampling is noisy!)
    var q_s = Vec3(-1.5, 0.05, 0.45)
    var q_ex = Vec3(3.0, 0.0, 0.0)
    var q_ey = Vec3(0.0, 2.2, 0.0)
    var q_n = _osp_norm(_osp_cross(q_ex, q_ey))  # (0, 0, 1) -> points toward +Z, light faces -Z toward origin
    var light_n = Vec3(0.0, 0.0, -1.0)
    var ref_p = Vec3(0.0, 0.0, 0.0)
    var shade_n = Vec3(0.0, 1.0, 0.0)

    var sq = SphericalQuad(q_s, q_ex, q_ey, ref_p)

    # 1. Exact numeric quadrature for solid angle Omega & cosine-weighted irradiance
    var n_grid = 48
    var area = _osp_len(q_ex) * _osp_len(q_ey)
    var da = area / Float64(n_grid * n_grid)
    var omega_num = Float64(0.0)
    var irrad_exact = Float64(0.0)
    for j in range(n_grid):
        var tv = (Float64(j) + 0.5) / Float64(n_grid)
        for i in range(n_grid):
            var tu = (Float64(i) + 0.5) / Float64(n_grid)
            var lp = q_s + q_ex * Float32(tu) + q_ey * Float32(tv)
            var to_l = lp - ref_p
            var r2 = _osp_dot(to_l, to_l)
            var wi = _osp_norm(to_l)
            var cos_l = max(0.0, _osp_dot(light_n, Vec3(-wi.x, -wi.y, -wi.z)))
            var cos_s = max(0.0, _osp_dot(shade_n, wi))
            var d_omega = cos_l * da / r2
            omega_num += d_omega
            irrad_exact += cos_s * d_omega

    var omega_rel_err = abs(sq.solid_angle - omega_num) / max(1e-9, omega_num)

    # 2. Monte Carlo variance comparison: SphericalQuad vs Uniform Area Sampling
    var rng = OspRng(7331)
    var n_samp = 2048
    var sq_sum = Float64(0.0)
    var sq_sum2 = Float64(0.0)
    var ar_sum = Float64(0.0)
    var ar_sum2 = Float64(0.0)

    for _ in range(n_samp):
        var u = rng.next_f64()
        var v = rng.next_f64()
        # SphericalQuad estimator: f(wi) / (1 / Omega) = cos_s * Omega
        var p_sq = sq.sample(u, v)
        var wi_sq = _osp_norm(p_sq - ref_p)
        var est_sq = max(0.0, _osp_dot(shade_n, wi_sq)) * sq.solid_angle
        sq_sum += est_sq
        sq_sum2 += est_sq * est_sq

        # Area-measure estimator: cos_s * cos_l * area / r^2
        var p_ar = q_s + q_ex * Float32(u) + q_ey * Float32(v)
        var to_ar = p_ar - ref_p
        var r2 = max(1e-8, _osp_dot(to_ar, to_ar))
        var wi_ar = _osp_norm(to_ar)
        var cos_l = max(0.0, _osp_dot(light_n, Vec3(-wi_ar.x, -wi_ar.y, -wi_ar.z)))
        var cos_s = max(0.0, _osp_dot(shade_n, wi_ar))
        var est_ar = cos_s * cos_l * area / r2
        ar_sum += est_ar
        ar_sum2 += est_ar * est_ar
    _ = q_n

    var sq_mean = sq_sum / Float64(n_samp)
    var sq_var = max(1e-9, sq_sum2 / Float64(n_samp) - sq_mean * sq_mean)
    var ar_mean = ar_sum / Float64(n_samp)
    var ar_var = max(1e-9, ar_sum2 / Float64(n_samp) - ar_mean * ar_mean)
    var irrad_err = abs(sq_mean - irrad_exact) / max(1e-9, irrad_exact)

    var all_ok = (omega_rel_err < 0.005) and (irrad_err < 0.03) and (ar_var > sq_var * 2.0)
    return (
        '{"solid_angle_analytic":' + _osp_f64_str(sq.solid_angle)
        + ',"solid_angle_numeric":' + _osp_f64_str(omega_num)
        + ',"omega_rel_err":' + _osp_f64_str(omega_rel_err)
        + ',"irrad_exact":' + _osp_f64_str(irrad_exact)
        + ',"sq_mean":' + _osp_f64_str(sq_mean)
        + ',"sq_var":' + _osp_f64_str(sq_var)
        + ',"area_var":' + _osp_f64_str(ar_var)
        + ',"variance_reduction_x":' + _osp_f64_str(ar_var / sq_var)
        + ',"all_ok":' + _osp_json_bool(all_ok) + "}"
    )


# ---------------------------------------------------------------------------
# 4. Multi-Rank `SparseFB` Distributed Sort-Last Compositor (`MPI` parity)
# ---------------------------------------------------------------------------

def _export_scivis_ppm(rgb: List[Vec3], width: Int, height: Int, path: String) -> Int:
    var out = "P3\n" + String(width) + " " + String(height) + "\n255\n"
    for i in range(width * height):
        var c = rgb[i]
        var r = Int(_osp_clamp(sqrt(max(0.0, Float64(c.x))) * 255.0 + 0.5, 0.0, 255.0))
        var g = Int(_osp_clamp(sqrt(max(0.0, Float64(c.y))) * 255.0 + 0.5, 0.0, 255.0))
        var b = Int(_osp_clamp(sqrt(max(0.0, Float64(c.z))) * 255.0 + 0.5, 0.0, 255.0))
        out += String(r) + " " + String(g) + " " + String(b) + "\n"
    try:
        Path(path).write_text(out)
        return out.byte_length()
    except:
        return 0


def run_distributed_sort_last_suite(out_dir: String = "") -> String:
    """Partition 3D volume into 4 spatial Z-bricks, render independently per rank, composite front-to-back,
    and verify exact parity (< 1e-4 max error) against single-rank reference render.
    """
    var vol = StructuredVolume3D(24, 6)
    vol.build_scientific_orbital_field()
    var w = 24
    var h = 24
    var dt = 0.025
    var max_err = Float64(0.0)
    var non_empty_pixels = 0
    var composited_img = List[Vec3]()

    # 4 Z-bricks ordered front-to-back for camera at z = -2.4 looking toward +Z:
    # Rank 0: [-1.0, -0.5], Rank 1: [-0.5, 0.0], Rank 2: [0.0, 0.5], Rank 3: [0.5, 1.0]
    var z_bounds = List[Float64]()
    z_bounds.append(-1.0)
    z_bounds.append(-0.5)
    z_bounds.append(0.0)
    z_bounds.append(0.5)
    z_bounds.append(1.0)

    for py in range(h):
        for px in range(w):
            var u = (Float64(px) + 0.5) / Float64(w) * 2.0 - 1.0
            var v = 1.0 - (Float64(py) + 0.5) / Float64(h) * 2.0
            var orig = Vec3(0.0, 0.0, -1.85)
            var dir = _osp_norm(Vec3(Float32(u * 0.60), Float32(v * 0.60), 1.0))

            # Single-rank ground truth over full Z in [-1, 1]
            var ref_tile = raymarch_volume_slab(vol, orig, dir, -1.0, 1.0, dt)

            # 4 independent spatial ranks composited via associative Porter-Duff OVER
            var comp_rgb = Vec3(0.0, 0.0, 0.0)
            var comp_a = Float64(0.0)
            for rk in range(4):
                var tile = raymarch_volume_slab(vol, orig, dir, z_bounds[rk], z_bounds[rk + 1], dt)
                var w_back = Float32(1.0 - comp_a)
                comp_rgb = comp_rgb + tile[0] * w_back
                comp_a += (1.0 - comp_a) * tile[1]

            var err = max(
                max(abs(Float64(comp_rgb.x - ref_tile[0].x)), abs(Float64(comp_rgb.y - ref_tile[0].y))),
                max(abs(Float64(comp_rgb.z - ref_tile[0].z)), abs(comp_a - ref_tile[1])),
            )
            if err > max_err:
                max_err = err
            if comp_a > 0.05:
                non_empty_pixels += 1
            # Composite over dark slate background for preview image
            var bg = Vec3(0.04, 0.05, 0.08) * Float32(1.0 - comp_a)
            composited_img.append(comp_rgb + bg)

    var ppm_bytes = 0
    var ppm_path = String("")
    if out_dir.byte_length() > 0:
        ppm_path = out_dir + "/ospray_scivis_volume.ppm"
        ppm_bytes = _export_scivis_ppm(composited_img, w, h, ppm_path)

    var all_ok = (max_err < 1e-4) and (non_empty_pixels > 100)
    return (
        '{"ranks":4,"width":' + String(w)
        + ',"height":' + String(h)
        + ',"non_empty_pixels":' + String(non_empty_pixels)
        + ',"max_sort_last_err":' + _osp_f64_str(max_err)
        + ',"ppm_bytes":' + String(ppm_bytes)
        + ',"ppm_path":' + _osp_json_str(ppm_path)
        + ',"all_ok":' + _osp_json_bool(all_ok) + "}"
    )


# ---------------------------------------------------------------------------
# 5. High-Level CLI & Studio MCP v2 Entrypoint
# ---------------------------------------------------------------------------

def run_ospray_full_suite(out_dir: String = "") -> String:
    """Run all 4 Intel OSPRay-parity Pure-Mojo SIMD-8, SciVis, SphericalQuad & Sort-Last suites."""
    var simd = run_simd8_packet_parity_suite()
    var iso = run_scivis_isosurface_clipping_suite()
    var sq = run_spherical_quad_sampling_suite()
    var dist = run_distributed_sort_last_suite(out_dir)
    var all_ok = (
        ('"all_ok":true' in simd) and not ('"all_ok":false' in simd)
        and ('"all_ok":true' in iso) and not ('"all_ok":false' in iso)
        and ('"all_ok":true' in sq) and not ('"all_ok":false' in sq)
        and ('"all_ok":true' in dist) and not ('"all_ok":false' in dist)
    )
    return (
        '{"simd8":' + simd
        + ',"isosurface_clip":' + iso
        + ',"spherical_quad":' + sq
        + ',"sort_last_mpi":' + dist
        + ',"all_ok":' + _osp_json_bool(all_ok) + "}"
    )
