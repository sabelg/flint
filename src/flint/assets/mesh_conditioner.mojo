"""Mesh Conditioner: Exact Polyhedral Inertia, Make-It-Stand, Taubin Fairing & Zebra Lens (`flint.assets.mesh_conditioner`).

100% Pure Mojo 1.2 (MIT/Apache-2.0 clean-room algorithms, zero C/C++/Rust dependencies):
  - `compute_polyhedral_mass_properties(mesh, density)`: Exact Blow & Binstock (2004)
    tetrahedral integration returning volume, mass, center of mass, full 3x3 symmetric
    inertia tensor about CoM, and principal moments via Jacobi eigendecomposition.
  - `stabilize_mesh_to_stand(mesh, ...)`: Make-It-Stand resting auto-stabilizer that
    computes the 2D support base convex hull and either (a) smoothly shears upper geometry
    while pinning the ground footprint so the exact polyhedral CoM projects safely inside
    the base hull, or (b) solves for the exact rigid internal counterweight offset/mass.
  - `taubin_smooth_mesh(mesh, ...)`: Region-locked (`REGION_KEEP`, `REGION_SMOOTH`,
    `REGION_CREASE`) shrinkage-compensated Taubin lambda/mu fairing with automatic
    boundary & sharp-dihedral crease locking.
  - `eval_zebra_vertex_colors` & `render_zebra_diagnostic_rgba`: Class-A Zebra-stripe
    environment reflection curvature diagnostic lens + continuity score.
"""
from std.collections import Dict, List
from std.math import abs, atan2, cos, floor, max, min, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


comptime _PI: Float32 = 3.14159265
comptime REGION_KEEP: Int = 0
comptime REGION_SMOOTH: Int = 1
comptime REGION_CREASE: Int = 2

comptime STABILIZE_SHEAR_BASE: Int = 0
comptime STABILIZE_COUNTERWEIGHT: Int = 1


# ---------------------------------------------------------------------------
# 1. Exact Blow & Binstock Polyhedral Mass & Inertia Tensor
# ---------------------------------------------------------------------------


struct PolyhedralMassProps(Copyable, ImplicitlyCopyable, Movable):
    """Exact mass, volume, center of mass, and 3x3 symmetric inertia tensor about CoM."""

    var signed_volume: Float64
    var volume: Float64
    var mass: Float64
    var center_of_mass: Vec3
    var ixx: Float64
    var iyy: Float64
    var izz: Float64
    var ixy: Float64
    var ixz: Float64
    var iyz: Float64
    var principal_moments: Vec3

    def __init__(out self):
        self.signed_volume = 0.0
        self.volume = 0.0
        self.mass = 0.0
        self.center_of_mass = Vec3(0, 0, 0)
        self.ixx = 0.0
        self.iyy = 0.0
        self.izz = 0.0
        self.ixy = 0.0
        self.ixz = 0.0
        self.iyz = 0.0
        self.principal_moments = Vec3(0, 0, 0)


def _jacobi_eigenvalues_sym3(
    a00: Float64,
    a11: Float64,
    a22: Float64,
    a01: Float64,
    a02: Float64,
    a12: Float64,
) -> Vec3:
    """Computes sorted eigenvalues of a 3x3 symmetric matrix via cyclic Jacobi sweeps."""
    var m00 = a00
    var m11 = a11
    var m22 = a22
    var m01 = a01
    var m02 = a02
    var m12 = a12

    for _ in range(18):
        # Rotate (0, 1)
        if abs(m01) > 1.0e-15:
            var tau = (m11 - m00) / (2.0 * m01)
            var t = (1.0 / (tau + sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + sqrt(1.0 + tau * tau)))
            var c = 1.0 / sqrt(1.0 + t * t)
            var s = t * c
            var n00 = m00 - t * m01
            var n11 = m11 + t * m01
            var n02 = c * m02 - s * m12
            var n12 = s * m02 + c * m12
            m00 = n00
            m11 = n11
            m01 = 0.0
            m02 = n02
            m12 = n12
        # Rotate (0, 2)
        if abs(m02) > 1.0e-15:
            var tau = (m22 - m00) / (2.0 * m02)
            var t = (1.0 / (tau + sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + sqrt(1.0 + tau * tau)))
            var c = 1.0 / sqrt(1.0 + t * t)
            var s = t * c
            var n00 = m00 - t * m02
            var n22 = m22 + t * m02
            var n01 = c * m01 - s * m12
            var n12 = s * m01 + c * m12
            m00 = n00
            m22 = n22
            m02 = 0.0
            m01 = n01
            m12 = n12
        # Rotate (1, 2)
        if abs(m12) > 1.0e-15:
            var tau = (m22 - m11) / (2.0 * m12)
            var t = (1.0 / (tau + sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + sqrt(1.0 + tau * tau)))
            var c = 1.0 / sqrt(1.0 + t * t)
            var s = t * c
            var n11 = m11 - t * m12
            var n22 = m22 + t * m12
            var n01 = c * m01 - s * m02
            var n02 = s * m01 + c * m02
            m11 = n11
            m22 = n22
            m12 = 0.0
            m01 = n01
            m02 = n02
    # Sort ascending
    var e0 = m00
    var e1 = m11
    var e2 = m22
    if e0 > e1:
        var tmp = e0
        e0 = e1
        e1 = tmp
    if e1 > e2:
        var tmp = e1
        e1 = e2
        e2 = tmp
    if e0 > e1:
        var tmp = e0
        e0 = e1
        e1 = tmp
    return Vec3(Float32(e0), Float32(e1), Float32(e2))


def compute_polyhedral_mass_properties(
    mesh: NativeMesh,
    density: Float64 = 1000.0,
) -> PolyhedralMassProps:
    """Computes exact volume, mass, CoM, and 3x3 inertia tensor for an arbitrary closed mesh."""
    var props = PolyhedralMassProps()
    var vcount = mesh.vertex_count()
    var icount = len(mesh.indices)
    if vcount < 4 or icount < 12:
        return props

    # Shift origin to first vertex for numerical precision on far-from-origin meshes
    var rx = Float64(mesh.positions[0])
    var ry = Float64(mesh.positions[1])
    var rz = Float64(mesh.positions[2])

    var vol6 = 0.0
    var cx_acc = 0.0
    var cy_acc = 0.0
    var cz_acc = 0.0
    var cxx = 0.0
    var cyy = 0.0
    var czz = 0.0
    var cxy = 0.0
    var cxz = 0.0
    var cyz = 0.0

    for t in range(0, icount - 2, 3):
        var i0 = mesh.indices[t]
        var i1 = mesh.indices[t + 1]
        var i2 = mesh.indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vcount or i1 >= vcount or i2 >= vcount:
            continue
        var x0 = Float64(mesh.positions[i0 * 3]) - rx
        var y0 = Float64(mesh.positions[i0 * 3 + 1]) - ry
        var z0 = Float64(mesh.positions[i0 * 3 + 2]) - rz
        var x1 = Float64(mesh.positions[i1 * 3]) - rx
        var y1 = Float64(mesh.positions[i1 * 3 + 1]) - ry
        var z1 = Float64(mesh.positions[i1 * 3 + 2]) - rz
        var x2 = Float64(mesh.positions[i2 * 3]) - rx
        var y2 = Float64(mesh.positions[i2 * 3 + 1]) - ry
        var z2 = Float64(mesh.positions[i2 * 3 + 2]) - rz

        # det([v0, v1, v2]) = v0 . (v1 x v2) = 6 * signed_tet_volume
        var det = (
            x0 * (y1 * z2 - z1 * y2)
            - y0 * (x1 * z2 - z1 * x2)
            + z0 * (x1 * y2 - y1 * x2)
        )
        vol6 += det
        cx_acc += det * (x0 + x1 + x2)
        cy_acc += det * (y0 + y1 + y2)
        cz_acc += det * (z0 + z1 + z2)

        # Canonical Blow & Binstock covariance terms (multiplied by 1/120 later)
        cxx += det * (2.0 * (x0 * x0 + x1 * x1 + x2 * x2) + 2.0 * (x0 * x1 + x0 * x2 + x1 * x2))
        cyy += det * (2.0 * (y0 * y0 + y1 * y1 + y2 * y2) + 2.0 * (y0 * y1 + y0 * y2 + y1 * y2))
        czz += det * (2.0 * (z0 * z0 + z1 * z1 + z2 * z2) + 2.0 * (z0 * z1 + z0 * z2 + z1 * z2))
        cxy += det * (
            2.0 * (x0 * y0 + x1 * y1 + x2 * y2)
            + (x0 * y1 + x1 * y0) + (x0 * y2 + x2 * y0) + (x1 * y2 + x2 * y1)
        )
        cxz += det * (
            2.0 * (x0 * z0 + x1 * z1 + x2 * z2)
            + (x0 * z1 + x1 * z0) + (x0 * z2 + x2 * z0) + (x1 * z2 + x2 * z1)
        )
        cyz += det * (
            2.0 * (y0 * z0 + y1 * z1 + y2 * z2)
            + (y0 * z1 + y1 * z0) + (y0 * z2 + y2 * z0) + (y1 * z2 + y2 * z1)
        )

    var signed_vol = vol6 / 6.0
    props.signed_volume = signed_vol
    if abs(signed_vol) < 1.0e-12:
        return props

    var sign = 1.0 if signed_vol >= 0.0 else -1.0
    var vol = abs(signed_vol)
    var inv_24_vol = 1.0 / (4.0 * vol6)
    var com_lx = cx_acc * inv_24_vol
    var com_ly = cy_acc * inv_24_vol
    var com_lz = cz_acc * inv_24_vol

    props.volume = vol
    props.mass = vol * max(0.0, density)
    props.center_of_mass = Vec3(Float32(com_lx + rx), Float32(com_ly + ry), Float32(com_lz + rz))

    # Covariance about shifted origin (flipped positive if mesh had inward winding)
    var cov_xx = (sign * cxx / 120.0) - vol * com_lx * com_lx
    var cov_yy = (sign * cyy / 120.0) - vol * com_ly * com_ly
    var cov_zz = (sign * czz / 120.0) - vol * com_lz * com_lz
    var cov_xy = (sign * cxy / 120.0) - vol * com_lx * com_ly
    var cov_xz = (sign * cxz / 120.0) - vol * com_lx * com_lz
    var cov_yz = (sign * cyz / 120.0) - vol * com_ly * com_lz

    var rho = max(0.0, density)
    props.ixx = rho * (cov_yy + cov_zz)
    props.iyy = rho * (cov_xx + cov_zz)
    props.izz = rho * (cov_xx + cov_yy)
    props.ixy = -rho * cov_xy
    props.ixz = -rho * cov_xz
    props.iyz = -rho * cov_yz
    props.principal_moments = _jacobi_eigenvalues_sym3(
        props.ixx, props.iyy, props.izz, props.ixy, props.ixz, props.iyz
    )
    return props


# ---------------------------------------------------------------------------
# 2. Make-It-Stand Resting Auto-Stabilizer
# ---------------------------------------------------------------------------


def _cross2d(o: Vec2, a: Vec2, b: Vec2) -> Float32:
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)


def _convex_hull_2d(points: List[Vec2]) -> List[Vec2]:
    """Andrew's monotone chain 2D CCW convex hull."""
    var pts = points.copy()
    var n = len(pts)
    if n <= 2:
        return pts^
    # Insertion sort lexicographically (x, then y)
    for i in range(1, n):
        var key = pts[i]
        var j = i - 1
        while j >= 0 and (pts[j].x > key.x or (pts[j].x == key.x and pts[j].y > key.y)):
            pts[j + 1] = pts[j]
            j -= 1
        pts[j + 1] = key

    var lower = List[Vec2]()
    for i in range(n):
        while len(lower) >= 2 and _cross2d(lower[len(lower) - 2], lower[len(lower) - 1], pts[i]) <= Float32(1.0e-7):
            _ = lower.pop()
        lower.append(pts[i])

    var upper = List[Vec2]()
    for i in range(n - 1, -1, -1):
        while len(upper) >= 2 and _cross2d(upper[len(upper) - 2], upper[len(upper) - 1], pts[i]) <= Float32(1.0e-7):
            _ = upper.pop()
        upper.append(pts[i])

    if len(lower) > 0:
        _ = lower.pop()
    if len(upper) > 0:
        _ = upper.pop()
    for i in range(len(upper)):
        lower.append(upper[i])
    return lower^


def _hull_signed_margin(hull: List[Vec2], p: Vec2) -> Tuple[Float32, Vec2]:
    """Returns `(signed_margin, hull_centroid)` where positive margin means strictly inside CCW hull."""
    var nh = len(hull)
    if nh == 0:
        return (Float32(-1.0e6), Vec2(0, 0))
    var cx = Float32(0.0)
    var cy = Float32(0.0)
    for i in range(nh):
        cx += hull[i].x
        cy += hull[i].y
    var centroid = Vec2(cx / Float32(nh), cy / Float32(nh))
    if nh < 3:
        var d = (p - centroid).length()
        return (-d, centroid)

    var min_signed = Float32(1.0e9)
    for i in range(nh):
        var a = hull[i]
        var b = hull[(i + 1) % nh]
        var e = b - a
        var elen = e.length()
        if elen < Float32(1.0e-7):
            continue
        # Inward normal for CCW polygon is (-ey, ex) / elen
        var sd = ((p.x - a.x) * (-e.y) + (p.y - a.y) * e.x) / elen
        if sd < min_signed:
            min_signed = sd
    return (min_signed, centroid)


struct MakeItStandResult(Copyable, Movable):
    """Output of Make-It-Stand resting stabilization."""

    var mesh: NativeMesh
    var initial_margin_m: Float32
    var final_margin_m: Float32
    var base_centroid_xz: Vec2
    var applied_shear_xz: Vec2
    var counterweight_pos: Vec3
    var counterweight_mass_ratio: Float32
    var is_stable: Bool
    var iterations: Int

    def __init__(out self):
        self.mesh = NativeMesh()
        self.initial_margin_m = Float32(0.0)
        self.final_margin_m = Float32(0.0)
        self.base_centroid_xz = Vec2(0, 0)
        self.applied_shear_xz = Vec2(0, 0)
        self.counterweight_pos = Vec3(0, 0, 0)
        self.counterweight_mass_ratio = Float32(0.0)
        self.is_stable = False
        self.iterations = 0


def _recompute_smooth_normals(mut mesh: NativeMesh):
    var vc = mesh.vertex_count()
    var ic = len(mesh.indices)
    var acc_x = List[Float32](length=vc, fill=Float32(0.0))
    var acc_y = List[Float32](length=vc, fill=Float32(0.0))
    var acc_z = List[Float32](length=vc, fill=Float32(0.0))
    for t in range(0, ic - 2, 3):
        var i0 = mesh.indices[t]
        var i1 = mesh.indices[t + 1]
        var i2 = mesh.indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var fn_v = (p1 - p0).cross(p2 - p0)
        acc_x[i0] += fn_v.x; acc_y[i0] += fn_v.y; acc_z[i0] += fn_v.z
        acc_x[i1] += fn_v.x; acc_y[i1] += fn_v.y; acc_z[i1] += fn_v.z
        acc_x[i2] += fn_v.x; acc_y[i2] += fn_v.y; acc_z[i2] += fn_v.z
    mesh.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
    for i in range(vc):
        var n = Vec3(acc_x[i], acc_y[i], acc_z[i]).normalized()
        if n.length_squared() < Float32(0.5):
            n = Vec3(0, 1, 0)
        mesh.normals[i * 3] = n.x
        mesh.normals[i * 3 + 1] = n.y
        mesh.normals[i * 3 + 2] = n.z


def stabilize_mesh_to_stand(
    src: NativeMesh,
    mode: Int = STABILIZE_SHEAR_BASE,
    min_margin_m: Float32 = Float32(0.02),
    contact_band_frac: Float32 = Float32(0.025),
    max_iters: Int = 6,
) -> MakeItStandResult:
    """Auto-stabilizes a Y-up mesh so its exact polyhedral CoM projects safely inside its ground hull.

    - `STABILIZE_SHEAR_BASE`: Pins ground contact vertices and applies a smooth cubic
      height-weighted horizontal shear so the polyhedral CoM moves over the support centroid.
    - `STABILIZE_COUNTERWEIGHT`: Keeps geometry rigid and solves for the minimum internal
      counterweight mass ratio and placement inside the base footprint.
    """
    var res = MakeItStandResult()
    res.mesh = src.copy()
    var vc = res.mesh.vertex_count()
    if vc < 4:
        return res^

    var min_y = res.mesh.positions[1]
    var max_y = min_y
    for i in range(1, vc):
        var y = res.mesh.positions[i * 3 + 1]
        min_y = min(min_y, y)
        max_y = max(max_y, y)
    var height = max(Float32(1.0e-4), max_y - min_y)
    var band = max(Float32(1.0e-3), height * contact_band_frac)

    var base_pts = List[Vec2]()
    for i in range(vc):
        if res.mesh.positions[i * 3 + 1] <= min_y + band:
            base_pts.append(Vec2(res.mesh.positions[i * 3], res.mesh.positions[i * 3 + 2]))
    var hull = _convex_hull_2d(base_pts)

    var props0 = compute_polyhedral_mass_properties(res.mesh)
    var com0_xz = Vec2(props0.center_of_mass.x, props0.center_of_mass.z)
    var m0 = _hull_signed_margin(hull, com0_xz)
    res.initial_margin_m = m0[0]
    res.final_margin_m = m0[0]
    res.base_centroid_xz = m0[1]

    if m0[0] >= min_margin_m:
        res.is_stable = True
        return res^

    if mode == STABILIZE_COUNTERWEIGHT:
        # Place counterweight near opposite side of base hull from CoM overhang
        var dir = m0[1] - com0_xz
        var dlen = dir.length()
        if dlen < Float32(1.0e-5):
            res.is_stable = m0[0] >= Float32(0.0)
            return res^
        var dir_n = dir * (Float32(1.0) / dlen)
        # Find farthest hull vertex along dir_n (shrunk 15% inward for shell clearance)
        var best_proj = Float32(-1.0e9)
        var best_pt = m0[1]
        for i in range(len(hull)):
            var rel = hull[i] - m0[1]
            var pr = rel.x * dir_n.x + rel.y * dir_n.y
            if pr > best_proj:
                best_proj = pr
                best_pt = m0[1] + rel * Float32(0.85)
        res.counterweight_pos = Vec3(best_pt.x, min_y + band, best_pt.y)
        # Want (com0 + r * cw) / (1 + r) = target_centroid => r = |centroid - com0| / |cw - centroid|
        var lever = max(Float32(1.0e-3), (best_pt - m0[1]).length())
        var r = dlen / lever
        res.counterweight_mass_ratio = r
        var new_com = (com0_xz + best_pt * r) * (Float32(1.0) / (Float32(1.0) + r))
        res.final_margin_m = _hull_signed_margin(hull, new_com)[0]
        res.is_stable = res.final_margin_m >= min_margin_m * Float32(0.5)
        res.iterations = 1
        return res^

    # STABILIZE_SHEAR_BASE: iterative smooth cubic shear preserving base contact band
    var total_dx = Float32(0.0)
    var total_dz = Float32(0.0)
    for it in range(max(1, max_iters)):
        var props = compute_polyhedral_mass_properties(res.mesh)
        var com_xz = Vec2(props.center_of_mass.x, props.center_of_mass.z)
        var cur = _hull_signed_margin(hull, com_xz)
        res.iterations = it + 1
        if cur[0] >= min_margin_m:
            break
        var delta = cur[1] - com_xz
        # Compute average cubic weight at current CoM height for accurate Newton step
        var t_com = max(Float32(0.15), min(Float32(1.0), (props.center_of_mass.y - (min_y + band)) / max(Float32(1.0e-4), height - band)))
        var w_com = max(Float32(0.15), t_com * t_com * (Float32(3.0) - Float32(2.0) * t_com))
        var step_x = delta.x / w_com
        var step_z = delta.y / w_com
        total_dx += step_x
        total_dz += step_z
        for i in range(vc):
            var y = res.mesh.positions[i * 3 + 1]
            if y <= min_y + band:
                continue
            var t = max(Float32(0.0), min(Float32(1.0), (y - (min_y + band)) / max(Float32(1.0e-4), height - band)))
            var w = t * t * (Float32(3.0) - Float32(2.0) * t)
            res.mesh.positions[i * 3] += step_x * w
            res.mesh.positions[i * 3 + 2] += step_z * w

    var final_props = compute_polyhedral_mass_properties(res.mesh)
    var final_m = _hull_signed_margin(hull, Vec2(final_props.center_of_mass.x, final_props.center_of_mass.z))
    res.final_margin_m = final_m[0]
    res.is_stable = final_m[0] >= min_margin_m * Float32(0.95)
    res.applied_shear_xz = Vec2(total_dx, total_dz)
    _recompute_smooth_normals(res.mesh)
    return res^


# ---------------------------------------------------------------------------
# 3. Region-Locked Taubin Lambda/Mu Shrinkage-Compensated Fairing
# ---------------------------------------------------------------------------


def _edge_key(a: Int, b: Int) -> Int64:
    var lo = Int64(min(a, b))
    var hi = Int64(max(a, b))
    return (lo << 32) | hi


def taubin_smooth_mesh(
    src: NativeMesh,
    iterations: Int = 6,
    lam: Float32 = Float32(0.5),
    mu: Float32 = Float32(-0.53),
    crease_angle_deg: Float32 = Float32(35.0),
    lock_boundaries: Bool = True,
    region_flags: List[Int] = List[Int](),
) -> NativeMesh:
    """Shrinkage-compensated Taubin fairing with K/R/U region locks and crease/boundary preservation."""
    var out = src.copy()
    var vc = out.vertex_count()
    var ic = len(out.indices)
    if vc < 3 or ic < 3 or iterations <= 0:
        return out^

    # Build vertex-to-vertex adjacency and edge face normals to detect boundaries & creases
    var adj = List[List[Int]](capacity=vc)
    for _ in range(vc):
        adj.append(List[Int]())
    var edge_count = Dict[Int64, Int]()
    var edge_nx = Dict[Int64, Float32]()
    var edge_ny = Dict[Int64, Float32]()
    var edge_nz = Dict[Int64, Float32]()
    var flags = List[Int](length=vc, fill=REGION_SMOOTH)
    if len(region_flags) == vc:
        for i in range(vc):
            flags[i] = region_flags[i]

    var cos_crease = cos(crease_angle_deg * _PI / Float32(180.0))

    for t in range(0, ic - 2, 3):
        var i0 = out.indices[t]
        var i1 = out.indices[t + 1]
        var i2 = out.indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var p0 = Vec3(out.positions[i0 * 3], out.positions[i0 * 3 + 1], out.positions[i0 * 3 + 2])
        var p1 = Vec3(out.positions[i1 * 3], out.positions[i1 * 3 + 1], out.positions[i1 * 3 + 2])
        var p2 = Vec3(out.positions[i2 * 3], out.positions[i2 * 3 + 1], out.positions[i2 * 3 + 2])
        var fn_v = (p1 - p0).cross(p2 - p0).normalized()

        var pairs = List[Tuple[Int, Int]]()
        pairs.append((i0, i1))
        pairs.append((i1, i2))
        pairs.append((i2, i0))
        for k in range(3):
            var a = pairs[k][0]
            var b = pairs[k][1]
            # Add undirected adjacency without duplicates
            var has_b = False
            for nb in adj[a]:
                if nb == b:
                    has_b = True
                    break
            if not has_b:
                adj[a].append(b)
            var has_a = False
            for nb in adj[b]:
                if nb == a:
                    has_a = True
                    break
            if not has_a:
                adj[b].append(a)

            var ek = _edge_key(a, b)
            var prev_c = edge_count.get(ek, 0)
            edge_count[ek] = prev_c + 1
            if prev_c == 0:
                edge_nx[ek] = fn_v.x
                edge_ny[ek] = fn_v.y
                edge_nz[ek] = fn_v.z
            else:
                var prev_n = Vec3(
                    edge_nx.get(ek, fn_v.x),
                    edge_ny.get(ek, fn_v.y),
                    edge_nz.get(ek, fn_v.z),
                )
                if prev_n.dot(fn_v) < cos_crease:
                    if flags[a] == REGION_SMOOTH:
                        flags[a] = REGION_KEEP
                    if flags[b] == REGION_SMOOTH:
                        flags[b] = REGION_KEEP

    if lock_boundaries:
        for t in range(0, ic - 2, 3):
            var i0 = out.indices[t]
            var i1 = out.indices[t + 1]
            var i2 = out.indices[t + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
                continue
            if edge_count.get(_edge_key(i0, i1), 0) == 1:
                flags[i0] = REGION_KEEP
                flags[i1] = REGION_KEEP
            if edge_count.get(_edge_key(i1, i2), 0) == 1:
                flags[i1] = REGION_KEEP
                flags[i2] = REGION_KEEP
            if edge_count.get(_edge_key(i2, i0), 0) == 1:
                flags[i2] = REGION_KEEP
                flags[i0] = REGION_KEEP

    # Alternating +lambda (smooth) and +mu (inflate, mu < 0) Laplacian passes
    var next_pos = List[Float32](length=vc * 3, fill=Float32(0.0))
    for _ in range(iterations):
        for pass_i in range(2):
            var w = lam if pass_i == 0 else mu
            for i in range(vc):
                var px = out.positions[i * 3]
                var py = out.positions[i * 3 + 1]
                var pz = out.positions[i * 3 + 2]
                var deg = len(adj[i])
                if flags[i] == REGION_KEEP or deg == 0:
                    next_pos[i * 3] = px
                    next_pos[i * 3 + 1] = py
                    next_pos[i * 3 + 2] = pz
                    continue
                var sx = Float32(0.0)
                var sy = Float32(0.0)
                var sz = Float32(0.0)
                var cnt = 0
                for k in range(deg):
                    var nb = adj[i][k]
                    if flags[i] == REGION_CREASE and flags[nb] == REGION_SMOOTH:
                        continue
                    sx += out.positions[nb * 3]
                    sy += out.positions[nb * 3 + 1]
                    sz += out.positions[nb * 3 + 2]
                    cnt += 1
                if cnt == 0:
                    next_pos[i * 3] = px
                    next_pos[i * 3 + 1] = py
                    next_pos[i * 3 + 2] = pz
                else:
                    var inv_c = Float32(1.0) / Float32(cnt)
                    next_pos[i * 3] = px + w * (sx * inv_c - px)
                    next_pos[i * 3 + 1] = py + w * (sy * inv_c - py)
                    next_pos[i * 3 + 2] = pz + w * (sz * inv_c - pz)
            for k in range(vc * 3):
                out.positions[k] = next_pos[k]

    _recompute_smooth_normals(out)
    return out^


# ---------------------------------------------------------------------------
# 4. Zebra-Stripe Curvature Diagnostic Lens
# ---------------------------------------------------------------------------


struct ZebraRenderResult(Copyable, Movable):
    """Zero-GPU software-rendered Zebra curvature diagnostic image + smoothness score."""

    var width: Int
    var height: Int
    var pixels: List[UInt32]
    var coverage_pixels: Int
    var mean_stripe_gradient: Float32

    def __init__(out self, width: Int, height: Int):
        self.width = max(1, width)
        self.height = max(1, height)
        self.pixels = List[UInt32](length=self.width * self.height, fill=UInt32(0xFF181B22))
        self.coverage_pixels = 0
        self.mean_stripe_gradient = Float32(0.0)


@always_inline
def _zebra_intensity(normal: Vec3, view_dir: Vec3, stripe_axis: Vec3, stripe_count: Float32) -> Float32:
    var n = normal.normalized()
    var v = view_dir.normalized()
    # Reflection vector R = 2(N.V)N - V
    var ndv = n.dot(v)
    var refl = (n * (Float32(2.0) * ndv) - v).normalized()
    var proj = refl.dot(stripe_axis)
    var wave = sin(proj * _PI * stripe_count)
    # Crisp anti-aliased band transition
    var t = max(Float32(-1.0), min(Float32(1.0), wave * Float32(6.0)))
    return Float32(0.5) + Float32(0.5) * t


def eval_zebra_vertex_colors(
    src: NativeMesh,
    view_dir: Vec3 = Vec3(0.4, 0.3, 0.86),
    stripe_axis: Vec3 = Vec3(0, 1, 0),
    stripe_count: Float32 = Float32(10.0),
) -> NativeMesh:
    """Bakes Class-A Zebra curvature reflection stripes into vertex `colors` for viewport inspection."""
    var out = src.copy()
    var vc = out.vertex_count()
    var ax = stripe_axis.normalized()
    if ax.length_squared() < Float32(0.5):
        ax = Vec3(0, 1, 0)
    out.colors = List[UInt8](length=vc * 4, fill=UInt8(255))
    for i in range(vc):
        var n = Vec3(
            out.normals[i * 3] if i * 3 + 2 < len(out.normals) else Float32(0),
            out.normals[i * 3 + 1] if i * 3 + 2 < len(out.normals) else Float32(1),
            out.normals[i * 3 + 2] if i * 3 + 2 < len(out.normals) else Float32(0),
        )
        var band = _zebra_intensity(n, view_dir, ax, stripe_count)
        var lum = UInt8(max(18, min(245, Int(Float32(24.0) + band * Float32(220.0)))))
        out.colors[i * 4] = lum
        out.colors[i * 4 + 1] = lum
        out.colors[i * 4 + 2] = lum
        out.colors[i * 4 + 3] = UInt8(255)
    return out^


def render_zebra_diagnostic_rgba(
    mesh: NativeMesh,
    width: Int = 256,
    height: Int = 256,
    stripe_count: Float32 = Float32(12.0),
    yaw_rad: Float32 = Float32(0.55),
    pitch_rad: Float32 = Float32(0.35),
) -> ZebraRenderResult:
    """Zero-GPU orthographic software rasterizer evaluating per-pixel Zebra reflection bands."""
    var res = ZebraRenderResult(width, height)
    var vc = mesh.vertex_count()
    var ic = len(mesh.indices)
    if vc < 3 or ic < 3:
        return res^

    # Compute mesh bounding sphere
    var lo = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var hi = lo
    for i in range(1, vc):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var center = (lo + hi) * Float32(0.5)
    var radius = max(Float32(1.0e-3), (hi - lo).length() * Float32(0.55))

    var cy = cos(yaw_rad)
    var sy = sin(yaw_rad)
    var cp = cos(pitch_rad)
    var sp = sin(pitch_rad)
    var cam_fwd = Vec3(sy * cp, sp, cy * cp).normalized()
    var cam_right = Vec3(cy, Float32(0.0), -sy).normalized()
    var cam_up = cam_fwd.cross(cam_right).normalized()
    var stripe_ax = Vec3(0, 1, 0)

    var zbuf = List[Float32](length=res.width * res.height, fill=Float32(-1.0e9))
    var mask = List[UInt8](length=res.width * res.height, fill=UInt8(0))
    var half_w = Float32(res.width) * Float32(0.5)
    var half_h = Float32(res.height) * Float32(0.5)
    var scale = min(half_w, half_h) * Float32(0.88) / radius

    for t in range(0, ic - 2, 3):
        var i0 = mesh.indices[t]
        var i1 = mesh.indices[t + 1]
        var i2 = mesh.indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2]) - center
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2]) - center
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2]) - center
        var n0 = Vec3(mesh.normals[i0 * 3], mesh.normals[i0 * 3 + 1], mesh.normals[i0 * 3 + 2]) if i0 * 3 + 2 < len(mesh.normals) else Vec3(0, 1, 0)
        var n1 = Vec3(mesh.normals[i1 * 3], mesh.normals[i1 * 3 + 1], mesh.normals[i1 * 3 + 2]) if i1 * 3 + 2 < len(mesh.normals) else Vec3(0, 1, 0)
        var n2 = Vec3(mesh.normals[i2 * 3], mesh.normals[i2 * 3 + 1], mesh.normals[i2 * 3 + 2]) if i2 * 3 + 2 < len(mesh.normals) else Vec3(0, 1, 0)

        var sx0 = half_w + p0.dot(cam_right) * scale
        var sy0 = half_h - p0.dot(cam_up) * scale
        var sz0 = p0.dot(cam_fwd)
        var sx1 = half_w + p1.dot(cam_right) * scale
        var sy1 = half_h - p1.dot(cam_up) * scale
        var sz1 = p1.dot(cam_fwd)
        var sx2 = half_w + p2.dot(cam_right) * scale
        var sy2 = half_h - p2.dot(cam_up) * scale
        var sz2 = p2.dot(cam_fwd)

        var area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
        if abs(area) < Float32(1.0e-4):
            continue
        var inv_area = Float32(1.0) / area
        var min_px = max(0, Int(floor(min(sx0, min(sx1, sx2)))))
        var max_px = min(res.width - 1, Int(floor(max(sx0, max(sx1, sx2)))) + 1)
        var min_py = max(0, Int(floor(min(sy0, min(sy1, sy2)))))
        var max_py = min(res.height - 1, Int(floor(max(sy0, max(sy1, sy2)))) + 1)

        for py in range(min_py, max_py + 1):
            var fy = Float32(py) + Float32(0.5)
            for px in range(min_px, max_px + 1):
                var fx = Float32(px) + Float32(0.5)
                var w0 = ((sx1 - fx) * (sy2 - fy) - (sy1 - fy) * (sx2 - fx)) * inv_area
                var w1 = ((sx2 - fx) * (sy0 - fy) - (sy2 - fy) * (sx0 - fx)) * inv_area
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(-1.0e-4) or w1 < Float32(-1.0e-4) or w2 < Float32(-1.0e-4):
                    continue
                var z = w0 * sz0 + w1 * sz1 + w2 * sz2
                var pidx = py * res.width + px
                if z > zbuf[pidx]:
                    zbuf[pidx] = z
                    mask[pidx] = UInt8(1)
                    var n_interp = (n0 * w0 + n1 * w1 + n2 * w2).normalized()
                    var band = _zebra_intensity(n_interp, cam_fwd, stripe_ax, stripe_count)
                    var lum = UInt32(max(18, min(245, Int(Float32(24.0) + band * Float32(220.0)))))
                    res.pixels[pidx] = UInt32(0xFF000000) | (lum << UInt32(16)) | (lum << UInt32(8)) | lum

    # Compute coverage and mean interior stripe gradient (smoothness proxy)
    var grad_sum = Float32(0.0)
    var grad_cnt = 0
    for y in range(res.height):
        for x in range(res.width):
            var pidx = y * res.width + x
            if mask[pidx] != 0:
                res.coverage_pixels += 1
                if x + 1 < res.width and mask[pidx + 1] != 0:
                    var a = Float32(res.pixels[pidx] & UInt32(255)) / Float32(255.0)
                    var b = Float32(res.pixels[pidx + 1] & UInt32(255)) / Float32(255.0)
                    grad_sum += abs(a - b)
                    grad_cnt += 1
    if grad_cnt > 0:
        res.mean_stripe_gradient = grad_sum / Float32(grad_cnt)
    return res^
