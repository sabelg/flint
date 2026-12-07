"""Analytic SDF Surface-Sculpting & Coating Operators (`flint.procedural.sdf_sculpt`).

100% Pure Mojo 1.2 craft-grade surface relief and coating operators adapted from
*gokayfem/glsl-studies* (`sculpt/lib/` & `sculpt/operators/`, MIT License):
  - `sculpt_terrace`: stepped horizontal terracing with smooth bevel transitions
  - `sculpt_hammered`: 3D Voronoi hammered-metal dimples using top-K scalar registers
    (zero local array spills) + exact conservative lower-bound pruning
  - `sculpt_knurl`: diamond grip knurling relief
  - `sculpt_mudcrack`: Voronoi edge-distance ridge/crack network
  - `sculpt_panels`: beveled armor/hull plate grid seams
  - `sculpt_strata`: sedimentary geological rock ledges
  - `sculpt_weave`: interlaced warp/weft basket/textile relief
  - `sculpt_gyroid_infill`: exact minimal-surface gyroid lattice (`sin·cos + sin·cos + sin·cos`)
  - `sculpt_profile_engrave` (`ENGRAVE_V`, `ENGRAVE_BALL`, `ENGRAVE_FLAT`) &
    `sculpt_engrave_cylinder`: exact Euclidean cutter sweep engraving across cylinder seams
  - `sculpt_weldbead`: rippled cylindrical weld seam bead
  - `sculpt_scallop_gouge`: carved flute / chisel scallop relief
  - `sculpt_chipped_coating`: exact multi-layer enamel + bevel + substrate material-ID exposure
"""
from std.math import abs, atan2, cos, floor, max, min, sin, sqrt

from flint.core.math import Vec2, Vec3

comptime ENGRAVE_V: Int = 0
comptime ENGRAVE_BALL: Int = 1
comptime ENGRAVE_FLAT: Int = 2

comptime _TAU: Float32 = 6.28318530718


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var denom = edge1 - edge0
    if abs(denom) < Float32(1e-12):
        return Float32(0.0) if x < edge0 else Float32(1.0)
    var t = _clamp01((x - edge0) / denom)
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _glsl_mod(x: Float32, y: Float32) -> Float32:
    return x - y * floor(x / y)


@always_inline
def _hash3_site(ix: Int, iy: Int, iz: Int, seed: Int) -> Vec3:
    """Fast register-only deterministic 3D cell jitter in `[0.12, 0.88]^3` (zero arrays)."""
    var h = UInt32(ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1597334677)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h ^= h >> UInt32(16)
    var rx = Float32(h & UInt32(0xFF)) / Float32(255.0)
    var ry = Float32((h >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
    var rz = Float32((h >> UInt32(16)) & UInt32(0xFF)) / Float32(255.0)
    return Vec3(
        Float32(0.12) + Float32(0.76) * rx,
        Float32(0.12) + Float32(0.76) * ry,
        Float32(0.12) + Float32(0.76) * rz,
    )


def _voronoi3_f1_f2(p: Vec3, seed: Int) -> Tuple[Float32, Float32]:
    """3x3x3 3D Voronoi returning `(f1, f2)` using scalar registers only + lower-bound pruning."""
    var ix = Int(floor(p.x))
    var iy = Int(floor(p.y))
    var iz = Int(floor(p.z))
    var fx = p.x - Float32(ix)
    var fy = p.y - Float32(iy)
    var fz = p.z - Float32(iz)

    var d1_sq = Float32(1e9)
    var d2_sq = Float32(1e9)

    for dz in range(-1, 2):
        # Exact conservative 1D AABB lower bound on z distance to cell [dz, dz+1]
        var min_dz = Float32(0.0)
        if dz < 0:
            min_dz = fx * Float32(0.0) + max(Float32(0.0), fz - Float32(0.88))
        elif dz > 0:
            min_dz = max(Float32(0.0), Float32(1.12) - fz)
        if min_dz * min_dz > d2_sq:
            continue
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                var site = _hash3_site(ix + dx, iy + dy, iz + dz, seed)
                var vx = Float32(dx) + site.x - fx
                var vy = Float32(dy) + site.y - fy
                var vz = Float32(dz) + site.z - fz
                var dsq = vx * vx + vy * vy + vz * vz
                if dsq < d1_sq:
                    d2_sq = d1_sq
                    d1_sq = dsq
                elif dsq < d2_sq:
                    d2_sq = dsq
    return (sqrt(d1_sq), sqrt(d2_sq))


# ---------------------------------------------------------------------------
# 1. Surface Relief Sculpting Operators (Conservative / Lipschitz-Bounded)
# ---------------------------------------------------------------------------

def sculpt_terrace(
    d: Float32, y: Float32, step_h: Float32 = 0.20, depth: Float32 = 0.04, bevel: Float32 = 0.25
) -> Float32:
    """Stepped horizontal terracing relief with smooth bevel transitions."""
    var h = max(Float32(1e-4), step_h)
    var frac = y / h - floor(y / h)
    var b = max(Float32(0.02), min(Float32(0.49), bevel))
    var step_profile = _smoothstep(Float32(0.0), b, frac) * (Float32(1.0) - _smoothstep(Float32(1.0) - b, Float32(1.0), frac))
    var disp = depth * (step_profile - Float32(0.5))
    # Triangle-inequality Lipschitz bound: |grad(d + disp)| <= 1 + 1.5 * |depth| / (h * b)
    var max_slope = Float32(1.5) * abs(depth) / max(Float32(1e-4), h * b)
    return (d + disp) / (Float32(1.0) + max_slope)


def sculpt_hammered(
    d: Float32, p: Vec3, cell_size: Float32 = 0.18, depth: Float32 = 0.025, seed: Int = 17
) -> Float32:
    """Hammered-metal concave Voronoi dimples with conservative Lipschitz bound."""
    var cs = max(Float32(1e-3), cell_size)
    # Exact conservative pruning: far from surface, dimple cannot change sign
    if abs(d) > abs(depth) * Float32(4.0) + cs:
        return d
    var inv_cs = Float32(1.0) / cs
    var v = _voronoi3_f1_f2(p * inv_cs, seed)
    var f1 = min(Float32(1.0), v[0])
    # Concave bowl per cell: deepest at f1=0, rising cleanly to ridge at f1~0.65
    var dimple = Float32(1.0) - f1 * f1
    var disp = depth * (dimple - Float32(0.5))
    var max_slope = Float32(2.0) * abs(depth) * inv_cs
    return (d + disp) / (Float32(1.0) + max_slope)


def sculpt_knurl(
    d: Float32, p: Vec3, pitch: Float32 = 0.12, depth: Float32 = 0.015
) -> Float32:
    """Diamond-pattern tactile grip knurling relief."""
    var sc = max(Float32(1e-3), pitch)
    var u = (p.x + p.z) / sc
    var v = (p.x - p.z) / sc
    var w = (p.y + p.x) / sc
    var tri_u = abs(Float32(2.0) * (u - floor(u + Float32(0.5))))
    var tri_v = abs(Float32(2.0) * (v - floor(v + Float32(0.5))))
    var tri_w = abs(Float32(2.0) * (w - floor(w + Float32(0.5))))
    var pyramid = min(min(tri_u, tri_v), Float32(0.5) * (tri_u + tri_w))
    var disp = depth * (Float32(0.5) - pyramid)
    var max_slope = Float32(2.83) * abs(depth) / sc
    return (d + disp) / (Float32(1.0) + max_slope)


def sculpt_mudcrack(
    d: Float32,
    p: Vec3,
    cell_size: Float32 = 0.25,
    depth: Float32 = 0.03,
    crack_width: Float32 = 0.12,
    seed: Int = 31,
) -> Float32:
    """Voronoi cell-boundary cracks (f2 - f1) carving beveled crevices into the surface."""
    var cs = max(Float32(1e-3), cell_size)
    if abs(d) > abs(depth) * Float32(4.0) + cs:
        return d
    var inv_cs = Float32(1.0) / cs
    var v = _voronoi3_f1_f2(p * inv_cs, seed)
    var edge_dist = max(Float32(0.0), v[1] - v[0])
    var cw = max(Float32(0.02), crack_width)
    var groove = Float32(1.0) - _smoothstep(Float32(0.0), cw, edge_dist)
    var max_slope = Float32(1.5) * abs(depth) / (cs * cw)
    return (d + depth * groove) / (Float32(1.0) + max_slope)


def sculpt_panels(
    d: Float32,
    p: Vec3,
    panel_size: Float32 = 0.45,
    seam_width: Float32 = 0.025,
    seam_depth: Float32 = 0.02,
) -> Float32:
    """Beveled mechanical/architectural hull panel grid grooves."""
    var ps = max(Float32(1e-3), panel_size)
    var gx = abs(_glsl_mod(p.x + Float32(0.5) * ps, ps) - Float32(0.5) * ps)
    var gy = abs(_glsl_mod(p.y + Float32(0.5) * ps, ps) - Float32(0.5) * ps)
    var gz = abs(_glsl_mod(p.z + Float32(0.5) * ps, ps) - Float32(0.5) * ps)
    var seam_d = min(gx, min(gy, gz))
    var sw = max(Float32(1e-3), seam_width)
    var groove = Float32(1.0) - _smoothstep(Float32(0.0), sw, seam_d)
    var max_slope = Float32(1.5) * abs(seam_depth) / sw
    return (d + seam_depth * groove) / (Float32(1.0) + max_slope)


def sculpt_strata(
    d: Float32, p: Vec3, layer_h: Float32 = 0.14, depth: Float32 = 0.03
) -> Float32:
    """Sedimentary rock strata with subtle lateral dip and overhanging ledges."""
    var lh = max(Float32(1e-3), layer_h)
    var y_warped = p.y + Float32(0.06) * sin(p.x * Float32(2.3) + p.z * Float32(1.7))
    var phase = _TAU * (y_warped / lh)
    var wave = Float32(0.55) * sin(phase) + Float32(0.30) * sin(Float32(2.0) * phase + Float32(0.7)) + Float32(0.15) * cos(Float32(3.0) * phase)
    var max_slope = abs(depth) * (_TAU / lh) * Float32(1.6)
    return (d + depth * wave) / (Float32(1.0) + max_slope)


def sculpt_weave(
    d: Float32, p: Vec3, pitch: Float32 = 0.10, depth: Float32 = 0.014
) -> Float32:
    """Interlaced over-under warp/weft basket-weave relief."""
    var sc = max(Float32(1e-3), pitch)
    var u = p.x / sc
    var v = p.z / sc
    var iu = Int(floor(u))
    var iv = Int(floor(v))
    var fu = u - Float32(iu) - Float32(0.5)
    var fv = v - Float32(iv) - Float32(0.5)
    var parity = (iu + iv) & 1
    var strand_a = cos(fu * Float32(3.14159265)) * cos(fv * Float32(1.5707963))
    var strand_b = cos(fv * Float32(3.14159265)) * cos(fu * Float32(1.5707963))
    var h = strand_a if parity == 0 else strand_b
    var max_slope = abs(depth) * Float32(3.15) / sc
    return (d - depth * (h - Float32(0.35))) / (Float32(1.0) + max_slope)


def sculpt_gyroid_infill(
    d: Float32, p: Vec3, scale: Float32 = 8.0, thickness: Float32 = 0.04
) -> Float32:
    """Intersects `d` with a Schwarz/Schoen minimal-surface gyroid lattice (`|∇g| <= sqrt(3)*scale`)."""
    var sc = max(Float32(0.1), scale)
    var q = p * sc
    var g = sin(q.x) * cos(q.y) + sin(q.y) * cos(q.z) + sin(q.z) * cos(q.x)
    # Exact Lipschitz bound of gyroid is sqrt(3) * sc (max grad magnitude ~1.732*sc)
    var g_dist = (abs(g) / (Float32(1.7320508) * sc)) - max(Float32(1e-4), thickness)
    return max(d, g_dist)


def sculpt_scallop_gouge(
    d: Float32, p: Vec3, spacing: Float32 = 0.22, depth: Float32 = 0.025
) -> Float32:
    """Carved wooden flute / chisel scallop gouges arranged in offset rows."""
    var sp = max(Float32(1e-3), spacing)
    var row = Int(floor(p.y / (sp * Float32(1.5))))
    var x_off = Float32(0.5) * sp if (row & 1) == 1 else Float32(0.0)
    var fx = _glsl_mod(p.x + x_off, sp) / sp - Float32(0.5)
    var fy = _glsl_mod(p.y, sp * Float32(1.5)) / (sp * Float32(1.5)) - Float32(0.5)
    var r2 = fx * fx * Float32(4.0) + fy * fy * Float32(2.2)
    var bowl = max(Float32(0.0), Float32(1.0) - r2)
    var max_slope = Float32(4.0) * abs(depth) / sp
    return (d + depth * bowl) / (Float32(1.0) + max_slope)


def sculpt_weldbead(
    d: Float32,
    p: Vec3,
    a: Vec3,
    b: Vec3,
    radius: Float32 = 0.04,
    ripple_freq: Float32 = 35.0,
    ripple_amp: Float32 = 0.008,
) -> Float32:
    """Smooth-unions a rippled TIG/MIG weld seam bead along segment `[a, b]`."""
    var pa = p - a
    var ba = b - a
    var ba2 = max(Float32(1e-12), ba.dot(ba))
    var h = _clamp01(pa.dot(ba) / ba2)
    var seg_len = sqrt(ba2)
    var ripple = ripple_amp * sin(h * seg_len * ripple_freq)
    var bead_d = (pa - ba * h).length() - max(Float32(1e-4), radius + ripple)
    # Smooth union with k = radius * 0.5
    var k = max(Float32(1e-4), radius * Float32(0.5))
    var u = _clamp01(Float32(0.5) + Float32(0.5) * (bead_d - d) / k)
    return bead_d * (Float32(1.0) - u) + d * u - k * u * (Float32(1.0) - u)


# ---------------------------------------------------------------------------
# 2. Exact Profiled Engraving & Chipped Multi-Layer Coating (geometry.glsl)
# ---------------------------------------------------------------------------

def _chart_segment(q: Vec2, a: Vec2, b: Vec2) -> Float32:
    var ab = b - a
    var denom = max(ab.x * ab.x + ab.y * ab.y, Float32(1e-20))
    var qa = q - a
    var u = _clamp01((qa.x * ab.x + qa.y * ab.y) / denom)
    var d = qa - ab * u
    return sqrt(d.x * d.x + d.y * d.y)


def cylinder_stroke(p: Vec3, radius: Float32, a: Vec2, b: Vec2) -> Float32:
    """Shortest unwrapped arc-length chart distance on a Y-axis cylinder across the +-pi seam."""
    var wrap = _TAU * radius
    var xz2 = p.x * p.x + p.z * p.z
    var arc = radius * atan2(p.x, p.z) if xz2 > Float32(0.0) else Float32(0.0)
    var middle = Float32(0.5) * (a.x + b.x)
    var q = Vec2(middle + _glsl_mod(arc - middle + Float32(0.5) * wrap, wrap) - Float32(0.5) * wrap, p.y)
    var period = Vec2(wrap, Float32(0.0))
    var d0 = _chart_segment(q, a, b)
    var dm = _chart_segment(q - period, a, b)
    var dp = _chart_segment(q + period, a, b)
    return min(d0, min(dm, dp))


def sculpt_profile_engrave(
    stock: Float32,
    radial: Float32,
    z: Float32,
    depth: Float32,
    profile: Int = ENGRAVE_V,
    radius: Float32 = 0.02,
    half_angle: Float32 = 0.78539816,
) -> Float32:
    """Exact conservative Euclidean cutter sweep (`ENGRAVE_V`, `ENGRAVE_BALL`, `ENGRAVE_FLAT`)."""
    if depth <= Float32(0.0):
        return stock
    var r = max(radial, Float32(0.0))
    var h = z + depth
    var cutter: Float32
    if profile == ENGRAVE_V:
        if half_angle <= Float32(0.0) or half_angle >= Float32(1.5707963):
            return stock
        cutter = r * cos(half_angle) - h * sin(half_angle)
    else:
        if radius <= Float32(0.0):
            return stock
        if profile == ENGRAVE_BALL:
            var vy = min(h - radius, Float32(0.0))
            cutter = sqrt(r * r + vy * vy) - radius
        else:
            cutter = max(r - radius, -h)
    return max(stock, -cutter)


def sculpt_engrave_cylinder(
    p: Vec3,
    stock: Float32,
    radius: Float32,
    a: Vec2,
    b: Vec2,
    depth: Float32,
    profile: Int = ENGRAVE_V,
    bit_radius: Float32 = 0.02,
    half_angle: Float32 = 0.78539816,
) -> Float32:
    """Carves a profiled groove across a Y-axis cylinder lateral surface (seam-continuous)."""
    if depth <= Float32(0.0) or depth >= radius:
        return stock
    var h = sqrt(p.x * p.x + p.z * p.z) - radius
    var radial = cylinder_stroke(p, radius, a, b)
    var carved = sculpt_profile_engrave(
        Float32(-1e20), radial, h, depth, profile, bit_radius, half_angle
    )
    return max(stock, carved * ((radius - depth) / radius))


def sculpt_chipped_coating(
    outer: Float32, chip: Float32, thickness: Float32, bevel: Float32
) -> Tuple[Float32, Int]:
    """Multi-layer coated solid returning `(signed_dist, is_substrate)` (`0=enamel`, `1=substrate`)."""
    if thickness <= Float32(0.0):
        return (outer, 1)
    var substrate = outer + thickness
    var slope = max(bevel, Float32(0.0)) / thickness
    var wall = (-chip + slope * substrate) / sqrt(Float32(1.0) + slope * slope)
    var enamel = max(outer, wall)
    if substrate <= enamel:
        return (substrate, 1)
    return (enamel, 0)
