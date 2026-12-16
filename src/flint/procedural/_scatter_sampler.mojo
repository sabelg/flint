"""Pure deterministic surface scatter sampling kernel (`flint.procedural._scatter_sampler`)."""
from std.collections import Dict, List
from std.math import floor, isfinite, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_cos, det_sin
from flint.core.math import Quat, Vec3
from flint.core.rng import DetRng
from flint.procedural.noise import simplex3d

comptime _DEG_TO_RAD: Float32 = Float32(0.017453292519943295)
comptime _MAX_SCATTER_COUNT: Int = 16384


@fieldwise_init
struct ScatterPlacement(Copyable, Movable):
    """Single deterministic instance placement sampled on a surface mesh."""
    var pos: Vec3
    var rot: Quat
    var scale: Float32
    var normal: Vec3


@always_inline
def _is_finite_v3(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _cell_key(ix: Int, iy: Int, iz: Int) -> UInt64:
    var h = UInt64(ix) * UInt64(0x9E3779B97F4A7C15)
    h ^= UInt64(iy) * UInt64(0xBF58476D1CE4E5B9)
    h ^= UInt64(iz) * UInt64(0x94D049BB133111EB)
    h ^= h >> 30
    return h


@always_inline
def _shortest_arc_from_up(n: Vec3) -> Quat:
    var d = n.y
    if d > Float32(0.9999):
        return Quat.identity()
    if d < Float32(-0.9999):
        return Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), PI)
    # up (0, 1, 0) x n = (n.z, 0, -n.x)
    return Quat(n.z, Float32(0.0), -n.x, Float32(1.0) + d).normalized()


def sample_surface_scatter(
    surface_mesh: NativeMesh,
    count: Int = 64,
    min_dist: Float32 = 1.0,
    seed: Int = 1,
    yaw_jitter: Float32 = 180.0,
    scale_min: Float32 = 0.85,
    scale_max: Float32 = 1.15,
    tilt_max_deg: Float32 = 0.0,
    noise_mask_threshold: Float32 = 0.0,
    align_normal: Bool = True,
) -> List[ScatterPlacement]:
    """Deterministically samples up to `count` surface placements using area-weighted CDF + spatial hash Poisson spacing."""
    var out = List[ScatterPlacement]()
    var vc = surface_mesh.vertex_count()
    var tc = surface_mesh.triangle_count()
    if count <= 0 or vc < 3 or tc <= 0:
        return out^

    var eff_thresh = noise_mask_threshold if isfinite(noise_mask_threshold) else Float32(0.0)
    if eff_thresh > Float32(1.0):
        return out^

    var target_count = min(count, _MAX_SCATTER_COUNT)
    var eff_min_dist = min_dist if (isfinite(min_dist) and min_dist > Float32(0.0)) else Float32(0.0)
    var s_min_raw = scale_min if isfinite(scale_min) else Float32(1.0)
    var s_max_raw = scale_max if isfinite(scale_max) else Float32(1.0)
    var s_lo = max(Float32(0.01), min(s_min_raw, s_max_raw))
    var s_hi = max(s_lo, max(s_min_raw, s_max_raw))
    var eff_yaw = max(Float32(0.0), yaw_jitter) if isfinite(yaw_jitter) else Float32(0.0)
    var eff_tilt = max(Float32(0.0), min(Float32(89.0), tilt_max_deg)) if isfinite(tilt_max_deg) else Float32(0.0)

    var has_idx = len(surface_mesh.indices) >= tc * 3
    var has_nrm = len(surface_mesh.normals) >= vc * 3
    var tri_i0 = List[Int](capacity=tc)
    var tri_i1 = List[Int](capacity=tc)
    var tri_i2 = List[Int](capacity=tc)
    var tri_fn = List[Vec3](capacity=tc)
    var cdf = List[Float64](capacity=tc)
    var total_area = 0.0
    var max_coord = 0.0

    for ti in range(tc):
        var i0 = surface_mesh.indices[ti * 3] if has_idx else ti * 3
        var i1 = surface_mesh.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
        var i2 = surface_mesh.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            continue
        var p0 = Vec3(surface_mesh.positions[i0 * 3], surface_mesh.positions[i0 * 3 + 1], surface_mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(surface_mesh.positions[i1 * 3], surface_mesh.positions[i1 * 3 + 1], surface_mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(surface_mesh.positions[i2 * 3], surface_mesh.positions[i2 * 3 + 1], surface_mesh.positions[i2 * 3 + 2])
        if not (_is_finite_v3(p0) and _is_finite_v3(p1) and _is_finite_v3(p2)):
            continue
        max_coord = max(max_coord, max(abs(Float64(p0.x)), max(abs(Float64(p0.y)), abs(Float64(p0.z)))))
        max_coord = max(max_coord, max(abs(Float64(p1.x)), max(abs(Float64(p1.y)), abs(Float64(p1.z)))))
        max_coord = max(max_coord, max(abs(Float64(p2.x)), max(abs(Float64(p2.y)), abs(Float64(p2.z)))))
        var c = (p1 - p0).cross(p2 - p0)
        var len2 = c.length_squared()
        if not isfinite(len2) or len2 <= Float32(1e-16):
            continue
        var c_len = sqrt(len2)
        var area = 0.5 * Float64(c_len)
        total_area += area
        tri_i0.append(i0)
        tri_i1.append(i1)
        tri_i2.append(i2)
        tri_fn.append(c * (Float32(1.0) / c_len))
        cdf.append(total_area)

    var valid_tris = len(cdf)
    if valid_tris == 0 or total_area <= 1e-10:
        return out^

    var inv_total = 1.0 / total_area
    for i in range(valid_tris):
        cdf[i] *= inv_total
    cdf[valid_tris - 1] = 1.0

    var rng = DetRng(UInt64(seed) ^ UInt64(0x9E3779B97F4A7C15), UInt64(0xBF58476D1CE4E5B9))
    var use_grid = eff_min_dist > Float32(0.0)
    var min_dist_64 = Float64(eff_min_dist)
    var min_dist_sq_64 = min_dist_64 * min_dist_64
    var min_cell_64 = max(1.0e-12, max_coord * 1.0e-12)
    var cell_size_64 = max(min_dist_64, min_cell_64) if use_grid else 1.0
    var inv_cell_64 = (1.0 / cell_size_64) if (use_grid and isfinite(1.0 / cell_size_64)) else 1.0
    var grid = Dict[UInt64, Int]()
    var grid_buckets = List[List[Int]]()

    var max_attempts = min(max(target_count * 32, 256), 262144)
    for _ in range(max_attempts):
        if len(out) >= target_count:
            break

        # Binary-search triangle CDF
        var u = Float64(rng.next_f32())
        var lo = 0
        var hi = valid_tris - 1
        while lo < hi:
            var mid = (lo + hi) >> 1
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        var ti = lo
        var i0 = tri_i0[ti]
        var i1 = tri_i1[ti]
        var i2 = tri_i2[ti]

        # Osada uniform barycentric sampling
        var r1 = sqrt(rng.next_f32())
        var r2 = rng.next_f32()
        var w0 = Float32(1.0) - r1
        var w1 = r1 * (Float32(1.0) - r2)
        var w2 = r1 * r2

        var p0 = Vec3(surface_mesh.positions[i0 * 3], surface_mesh.positions[i0 * 3 + 1], surface_mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(surface_mesh.positions[i1 * 3], surface_mesh.positions[i1 * 3 + 1], surface_mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(surface_mesh.positions[i2 * 3], surface_mesh.positions[i2 * 3 + 1], surface_mesh.positions[i2 * 3 + 2])
        var pos = p0 * w0 + p1 * w1 + p2 * w2
        if not _is_finite_v3(pos):
            continue

        var n = tri_fn[ti]
        if has_nrm:
            var n0 = Vec3(surface_mesh.normals[i0 * 3], surface_mesh.normals[i0 * 3 + 1], surface_mesh.normals[i0 * 3 + 2])
            var n1 = Vec3(surface_mesh.normals[i1 * 3], surface_mesh.normals[i1 * 3 + 1], surface_mesh.normals[i1 * 3 + 2])
            var n2 = Vec3(surface_mesh.normals[i2 * 3], surface_mesh.normals[i2 * 3 + 1], surface_mesh.normals[i2 * 3 + 2])
            var ni = n0 * w0 + n1 * w1 + n2 * w2
            if _is_finite_v3(ni) and ni.length_squared() > Float32(1e-8):
                n = ni.normalized()

        # Noise mask check strictly normalized to [0.0, 1.0]
        if eff_thresh > Float32(0.0):
            var nv = simplex3d(
                pos.x * Float32(0.28) + Float32(13.7),
                pos.y * Float32(0.28) + Float32(5.1),
                pos.z * Float32(0.28) - Float32(9.3),
                seed=seed,
            )
            var mask = max(Float32(0.0), min(Float32(1.0), Float32(0.5) + Float32(0.75) * nv))
            if mask < eff_thresh:
                continue

        # 3D Spatial Hash Grid exact Poisson-disk spacing check
        var ix = 0
        var iy = 0
        var iz = 0
        if use_grid:
            var fx = Float64(pos.x) * inv_cell_64
            var fy = Float64(pos.y) * inv_cell_64
            var fz = Float64(pos.z) * inv_cell_64
            ix = Int(floor(max(-4.0e18, min(4.0e18, fx)))) if isfinite(fx) else 0
            iy = Int(floor(max(-4.0e18, min(4.0e18, fy)))) if isfinite(fy) else 0
            iz = Int(floor(max(-4.0e18, min(4.0e18, fz)))) if isfinite(fz) else 0
            var blocked = False
            for dz in range(-1, 2):
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        var k = _cell_key(ix + dx, iy + dy, iz + dz)
                        var b_opt = grid.get(k)
                        if b_opt:
                            ref bucket = grid_buckets[b_opt.value()]
                            for bi in range(len(bucket)):
                                var other_pos = out[bucket[bi]].pos
                                var ddx = Float64(pos.x) - Float64(other_pos.x)
                                var ddy = Float64(pos.y) - Float64(other_pos.y)
                                var ddz = Float64(pos.z) - Float64(other_pos.z)
                                if ddx * ddx + ddy * ddy + ddz * ddz < min_dist_sq_64:
                                    blocked = True
                                    break
                        if blocked:
                            break
                    if blocked:
                        break
                if blocked:
                    break
            if blocked:
                continue

        # Orientation & scale jitter
        var q_align = _shortest_arc_from_up(n) if align_normal else Quat.identity()
        var yaw_rad = (rng.next_f32() * Float32(2.0) - Float32(1.0)) * eff_yaw * _DEG_TO_RAD
        var q_yaw = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), yaw_rad)
        var q_tilt = Quat.identity()
        if eff_tilt > Float32(0.0):
            var phi = rng.next_f32() * (Float32(2.0) * PI)
            var tilt_rad = rng.next_f32() * eff_tilt * _DEG_TO_RAD
            q_tilt = Quat.from_axis_angle(Vec3(det_cos(phi), Float32(0.0), det_sin(phi)), tilt_rad)
        var rot = (q_align * q_yaw * q_tilt).normalized()
        var sc = s_lo + (s_hi - s_lo) * rng.next_f32()

        var idx = len(out)
        out.append(ScatterPlacement(pos, rot, sc, n))
        if use_grid:
            var k = _cell_key(ix, iy, iz)
            var b_opt = grid.get(k)
            if b_opt:
                grid_buckets[b_opt.value()].append(idx)
            else:
                var bl = len(grid_buckets)
                var nl = List[Int]()
                nl.append(idx)
                grid_buckets.append(nl^)
                grid[k] = bl

    return out^
