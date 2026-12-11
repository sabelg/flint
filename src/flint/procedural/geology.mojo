"""Geological Joint-Set Fracture Networks & Habitat-Driven Moss Colonization (`flint.procedural.geology`).

100% Pure Mojo 1.2 (MIT-clean algorithms, zero C/C++/Rust dependencies):
  - `JointFractureSet` & `generate_fracture_network`: 3-generation finite elliptical
    fracture patches (primary bedding, secondary joints, oblique cracks) where younger
    fractures terminate cleanly against older fracture planes, carving weathered open
    crack mouths, iron-tinged rinds, and healed pale quartz veins.
  - `build_geological_rock`: Watertight geological rock generator across 4 rock families
    (`ROCK_FJORD_BOULDER`, `ROCK_COLUMNAR_BASALT`, `ROCK_BEDDED_SANDSTONE`, `ROCK_SLATE_SLAB`)
    carrying per-vertex bedding/cleavage coordinates and fracture/weathering vertex colors.
  - `grow_moss_colonies`: Biological habitat-scored spore seeding + habitat-weighted
    geodesic Dijkstra colony growth across mesh adjacency, producing raised volumetric
    3D moss cushions with rounded rims and damp contact borders.
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530

comptime ROCK_FJORD_BOULDER: Int = 0
comptime ROCK_COLUMNAR_BASALT: Int = 1
comptime ROCK_BEDDED_SANDSTONE: Int = 2
comptime ROCK_SLATE_SLAB: Int = 3


# ---------------------------------------------------------------------------
# 1. Deterministic 3D Hash & Smooth Value Noise
# ---------------------------------------------------------------------------


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _hash1(n: UInt32) -> Float32:
    var h = (n ^ (n >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777215.0)


@always_inline
def _hash3(ix: Int, iy: Int, iz: Int, seed: UInt32) -> Float32:
    var h = (
        UInt32(ix) * UInt32(374761393)
        + UInt32(iy) * UInt32(668265263)
        + UInt32(iz) * UInt32(2147483647)
        + seed * UInt32(1442695041)
    )
    return _hash1(h)


def _noise3(p: Vec3, seed: UInt32) -> Float32:
    var x0 = Int(floor(p.x))
    var y0 = Int(floor(p.y))
    var z0 = Int(floor(p.z))
    var fx = p.x - Float32(x0)
    var fy = p.y - Float32(y0)
    var fz = p.z - Float32(z0)
    var ux = fx * fx * (Float32(3.0) - Float32(2.0) * fx)
    var uy = fy * fy * (Float32(3.0) - Float32(2.0) * fy)
    var uz = fz * fz * (Float32(3.0) - Float32(2.0) * fz)

    var c000 = _hash3(x0, y0, z0, seed)
    var c100 = _hash3(x0 + 1, y0, z0, seed)
    var c010 = _hash3(x0, y0 + 1, z0, seed)
    var c110 = _hash3(x0 + 1, y0 + 1, z0, seed)
    var c001 = _hash3(x0, y0, z0 + 1, seed)
    var c101 = _hash3(x0 + 1, y0, z0 + 1, seed)
    var c011 = _hash3(x0, y0 + 1, z0 + 1, seed)
    var c111 = _hash3(x0 + 1, y0 + 1, z0 + 1, seed)

    var x00 = c000 + (c100 - c000) * ux
    var x10 = c010 + (c110 - c010) * ux
    var x01 = c001 + (c101 - c001) * ux
    var x11 = c011 + (c111 - c011) * ux
    var y0v = x00 + (x10 - x00) * uy
    var y1v = x01 + (x11 - x01) * uy
    return y0v + (y1v - y0v) * uz


def _fbm3(p: Vec3, octaves: Int, seed: UInt32) -> Float32:
    var freq = Float32(1.0)
    var amp = Float32(1.0)
    var acc = Float32(0.0)
    var norm = Float32(0.0)
    for o in range(max(1, octaves)):
        acc += amp * _noise3(p * freq, seed + UInt32(o * 79))
        norm += amp
        freq *= Float32(2.05)
        amp *= Float32(0.5)
    return acc / max(Float32(1.0e-5), norm)


# ---------------------------------------------------------------------------
# 2. Elliptical Joint-Set Fracture Network (Generation-Ordered Termination)
# ---------------------------------------------------------------------------


struct FracturePatch(Copyable, ImplicitlyCopyable, Movable):
    """Finite elliptical geological fracture plane with aperture & generation rank."""

    var center: Vec3
    var normal: Vec3
    var u_axis: Vec3
    var v_axis: Vec3
    var rx: Float32
    var ry: Float32
    var aperture: Float32
    var depth: Float32
    var generation: Int
    var is_healed_quartz: Bool
    var stop_side_sign: Float32
    var parent_idx: Int

    def __init__(
        out self,
        center: Vec3,
        normal: Vec3,
        rx: Float32,
        ry: Float32,
        aperture: Float32,
        depth: Float32,
        generation: Int,
        is_healed_quartz: Bool = False,
    ):
        var n = normal.normalized()
        if n.length_squared() < Float32(0.5):
            n = Vec3(0, 1, 0)
        var ref_v = Vec3(0, 1, 0) if abs(n.y) < Float32(0.9) else Vec3(1, 0, 0)
        var u = ref_v.cross(n).normalized()
        var v = n.cross(u).normalized()
        self.center = center
        self.normal = n
        self.u_axis = u
        self.v_axis = v
        self.rx = max(Float32(0.05), rx)
        self.ry = max(Float32(0.05), ry)
        self.aperture = max(Float32(0.002), aperture)
        self.depth = max(Float32(0.005), depth)
        self.generation = generation
        self.is_healed_quartz = is_healed_quartz
        self.stop_side_sign = Float32(1.0)
        self.parent_idx = -1


struct JointFractureSet(Copyable, Movable):
    """Multi-generation rock joint-set fracture network with abutment termination."""

    var patches: List[FracturePatch]
    var bedding_normal: Vec3
    var joint_normal: Vec3

    def __init__(out self):
        self.patches = List[FracturePatch]()
        self.bedding_normal = Vec3(0.08, 0.99, 0.06).normalized()
        self.joint_normal = Vec3(0.96, -0.05, 0.27).normalized()


def generate_fracture_network(
    radius: Float32 = Float32(1.0),
    seed: UInt32 = 42,
    joint_opening: Float32 = Float32(1.0),
    bedding_count: Int = 3,
    joint_count: Int = 4,
    oblique_count: Int = 4,
) -> JointFractureSet:
    """Builds a 3-generation elliptical fracture network where younger joints abut older ones."""
    var net = JointFractureSet()
    var r = max(Float32(0.2), radius)
    var s0 = seed * UInt32(1664525) + UInt32(1013904223)

    # Seeded bedding and primary joint orientations
    net.bedding_normal = Vec3(
        (_hash1(s0 + 1) - Float32(0.5)) * Float32(0.35),
        Float32(1.0),
        (_hash1(s0 + 2) - Float32(0.5)) * Float32(0.35),
    ).normalized()
    var j_raw = Vec3(
        (_hash1(s0 + 3) - Float32(0.5)) * Float32(2.0),
        (_hash1(s0 + 4) - Float32(0.5)) * Float32(0.3),
        (_hash1(s0 + 5) - Float32(0.5)) * Float32(2.0),
    )
    if j_raw.length_squared() < Float32(0.05):
        j_raw = Vec3(1, 0, 0)
    net.joint_normal = (j_raw - net.bedding_normal * j_raw.dot(net.bedding_normal)).normalized()

    # Generation 0: primary bedding seams (oldest, span full width)
    for i in range(max(1, bedding_count)):
        var k = s0 + UInt32(100 + i * 17)
        var t = (Float32(i) + Float32(0.5)) / Float32(max(1, bedding_count)) - Float32(0.5)
        var offset = (t * Float32(1.3) + (_hash1(k) - Float32(0.5)) * Float32(0.2)) * r
        var jitter_n = (
            net.bedding_normal
            + Vec3(_hash1(k + 1) - Float32(0.5), _hash1(k + 2) - Float32(0.5), _hash1(k + 3) - Float32(0.5)) * Float32(0.10)
        ).normalized()
        var ctr = jitter_n * offset
        var healed = _hash1(k + 4) < Float32(0.22)
        var ap = (Float32(0.042) if not healed else Float32(0.014)) * r * joint_opening
        var dp = (Float32(0.11) if not healed else Float32(0.02)) * r * joint_opening
        net.patches.append(FracturePatch(ctr, jitter_n, r * Float32(1.35), r * Float32(1.25), ap, dp, 0, healed))

    # Generation 1: secondary joint family (terminates against Gen 0 open planes)
    var gen0_end = len(net.patches)
    for i in range(max(1, joint_count)):
        var k = s0 + UInt32(300 + i * 19)
        var t = (Float32(i) + Float32(0.5)) / Float32(max(1, joint_count)) - Float32(0.5)
        var jitter_n = (
            net.joint_normal
            + Vec3(_hash1(k + 1) - Float32(0.5), _hash1(k + 2) - Float32(0.5), _hash1(k + 3) - Float32(0.5)) * Float32(0.16)
        ).normalized()
        var ctr = (
            jitter_n * (t * Float32(1.25) * r)
            + net.bedding_normal * ((_hash1(k + 4) - Float32(0.5)) * Float32(0.9) * r)
        )
        var healed = _hash1(k + 5) < Float32(0.32)
        var ap = (Float32(0.032) if not healed else Float32(0.012)) * r * joint_opening
        var dp = (Float32(0.085) if not healed else Float32(0.015)) * r * joint_opening
        var fp = FracturePatch(ctr, jitter_n, r * Float32(0.95), r * Float32(0.75), ap, dp, 1, healed)
        # Find nearest older fracture to abut against
        var best_p = -1
        var best_d = Float32(1.0e9)
        for pi in range(gen0_end):
            var sd = (ctr - net.patches[pi].center).dot(net.patches[pi].normal)
            if abs(sd) < best_d:
                best_d = abs(sd)
                best_p = pi
                fp.stop_side_sign = Float32(1.0) if sd >= Float32(0.0) else Float32(-1.0)
        fp.parent_idx = best_p
        net.patches.append(fp)

    # Generation 2: oblique short fractures (abut against nearest Gen 0/1 fracture)
    var gen1_end = len(net.patches)
    for i in range(max(0, oblique_count)):
        var k = s0 + UInt32(600 + i * 23)
        var n_raw = Vec3(
            _hash1(k + 1) - Float32(0.5),
            _hash1(k + 2) - Float32(0.5),
            _hash1(k + 3) - Float32(0.5),
        )
        if n_raw.length_squared() < Float32(0.01):
            n_raw = Vec3(0.6, 0.5, -0.6)
        var fn_v = n_raw.normalized()
        var ctr = Vec3(
            (_hash1(k + 4) - Float32(0.5)) * Float32(1.2) * r,
            (_hash1(k + 5) - Float32(0.5)) * Float32(1.0) * r,
            (_hash1(k + 6) - Float32(0.5)) * Float32(1.2) * r,
        )
        var healed = _hash1(k + 7) < Float32(0.38)
        var ap = (Float32(0.024) if not healed else Float32(0.010)) * r * joint_opening
        var dp = (Float32(0.06) if not healed else Float32(0.012)) * r * joint_opening
        var fp = FracturePatch(ctr, fn_v, r * Float32(0.62), r * Float32(0.48), ap, dp, 2, healed)
        var best_p = -1
        var best_d = Float32(1.0e9)
        for pi in range(gen1_end):
            var sd = (ctr - net.patches[pi].center).dot(net.patches[pi].normal)
            if abs(sd) < best_d:
                best_d = abs(sd)
                best_p = pi
                fp.stop_side_sign = Float32(1.0) if sd >= Float32(0.0) else Float32(-1.0)
        fp.parent_idx = best_p
        net.patches.append(fp)

    return net^


def evaluate_fracture_influence(
    p: Vec3,
    net: JointFractureSet,
    seed: UInt32,
) -> Tuple[Float32, Float32, Float32]:
    """Evaluates `(carve_depth, open_crack_mask, quartz_vein_mask)` at point `p`."""
    var max_carve = Float32(0.0)
    var max_open = Float32(0.0)
    var max_vein = Float32(0.0)
    var warp = (_fbm3(p * Float32(3.2), 2, seed + 503) - Float32(0.5)) * Float32(0.08)

    for i in range(len(net.patches)):
        ref fp = net.patches[i]
        # Termination rule: younger fracture stops cleanly on crossing its parent older plane
        var abut_fade = Float32(1.0)
        if fp.parent_idx >= 0 and fp.parent_idx < len(net.patches):
            ref par = net.patches[fp.parent_idx]
            var sd_par = (p - par.center).dot(par.normal) * fp.stop_side_sign
            if sd_par < Float32(0.0):
                continue
            abut_fade = _clamp01(sd_par / max(Float32(0.02), par.aperture * Float32(1.8)))

        var rel = p - fp.center
        var du = rel.dot(fp.u_axis) / fp.rx
        var dv = rel.dot(fp.v_axis) / fp.ry
        var ell2 = du * du + dv * dv
        if ell2 >= Float32(1.0):
            continue
        # Elliptical taper: widest at patch center, closes sharply to tips at ell2 == 1
        var tip_profile = sqrt(max(Float32(0.0), Float32(1.0) - ell2)) * abut_fade
        var plane_d = abs(rel.dot(fp.normal) + warp * tip_profile)
        var local_ap = fp.aperture * (Float32(0.25) + Float32(0.75) * tip_profile)
        if plane_d < local_ap * Float32(2.2):
            var t = _clamp01(Float32(1.0) - plane_d / max(Float32(1.0e-4), local_ap))
            var profile = t * t * (Float32(3.0) - Float32(2.0) * t)
            if fp.is_healed_quartz:
                max_vein = max(max_vein, profile * tip_profile)
            else:
                var c = fp.depth * profile * tip_profile
                if c > max_carve:
                    max_carve = c
                max_open = max(max_open, profile * tip_profile)
    return (max_carve, max_open, max_vein)


# ---------------------------------------------------------------------------
# 3. Geological Rock Specimen Builder
# ---------------------------------------------------------------------------


struct GeologicalRockResult(Copyable, Movable):
    """Watertight geological rock mesh with per-vertex fracture/bedding metadata."""

    var mesh: NativeMesh
    var fracture_mask: List[Float32]
    var bedding_coord: List[Float32]
    var fracture_count: Int

    def __init__(out self):
        self.mesh = NativeMesh()
        self.fracture_mask = List[Float32]()
        self.bedding_coord = List[Float32]()
        self.fracture_count = 0


def build_geological_rock(
    rock_type: Int = ROCK_FJORD_BOULDER,
    radius: Float32 = Float32(1.0),
    seed: UInt32 = 42,
    rings: Int = 18,
    segments: Int = 28,
    joint_opening: Float32 = Float32(1.0),
    weathering: Float32 = Float32(0.5),
) -> GeologicalRockResult:
    """Generates a watertight rock mesh sculpted by rock-type geology + elliptical joint-set fractures."""
    var res = GeologicalRockResult()
    var net = generate_fracture_network(radius, seed, joint_opening)
    res.fracture_count = len(net.patches)

    var base_col = Vec3(0.42, 0.43, 0.44)
    var rind_col = Vec3(0.56, 0.49, 0.40)
    var quartz_col = Vec3(0.84, 0.82, 0.78)
    var radii = Vec3(radius * Float32(1.15), radius * Float32(0.88), radius * Float32(1.02))
    if rock_type == ROCK_COLUMNAR_BASALT:
        base_col = Vec3(0.24, 0.26, 0.29)
        radii = Vec3(radius * Float32(0.75), radius * Float32(1.45), radius * Float32(0.75))
    elif rock_type == ROCK_BEDDED_SANDSTONE:
        base_col = Vec3(0.66, 0.50, 0.36)
        rind_col = Vec3(0.76, 0.62, 0.46)
        radii = Vec3(radius * Float32(1.25), radius * Float32(0.72), radius * Float32(1.10))
    elif rock_type == ROCK_SLATE_SLAB:
        base_col = Vec3(0.30, 0.34, 0.39)
        radii = Vec3(radius * Float32(1.30), radius * Float32(0.48), radius * Float32(0.95))

    var mb = MeshBuilder(0xFFFFFFFF, Float32(0.82), Float32(0.0))
    mb.add_ellipsoid(Vec3(0, radii.y * Float32(0.75), 0), radii, max(8, rings), max(12, segments))
    var mesh = mb^.finish()
    var vc = mesh.vertex_count()
    res.fracture_mask = List[Float32](length=vc, fill=Float32(0.0))
    res.bedding_coord = List[Float32](length=vc, fill=Float32(0.0))

    var center = Vec3(0, radii.y * Float32(0.75), 0)
    for i in range(vc):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        var rel = p - center
        var dir = rel.normalized()
        var r_len = rel.length()

        # Macro rock-type geological shaping
        var macro = (_fbm3(rel * (Float32(1.6) / max(Float32(0.2), radius)), 4, seed) - Float32(0.5)) * Float32(0.32) * radius
        var bed_c = rel.dot(net.bedding_normal)
        res.bedding_coord[i] = bed_c

        if rock_type == ROCK_COLUMNAR_BASALT:
            # 6-sided prismatic columnar faceting around Y
            var ang = sin(Float32(6.0) * (dir.x * Float32(1.7) + dir.z * Float32(1.7)))
            macro += ang * Float32(0.05) * radius
        elif rock_type == ROCK_BEDDED_SANDSTONE:
            # Stepped sedimentary strata ledges
            var strata = sin(bed_c * Float32(12.0) / max(Float32(0.2), radius))
            macro += strata * Float32(0.045) * radius
        elif rock_type == ROCK_SLATE_SLAB:
            # Sharp cleavage laminations
            var cleav = abs(sin(bed_c * Float32(18.0) / max(Float32(0.2), radius)))
            macro -= cleav * Float32(0.035) * radius

        var sculpted = center + dir * max(radius * Float32(0.22), r_len + macro)
        # Flatten bottom base slightly so rock sits naturally on terrain
        if sculpted.y < Float32(0.02):
            sculpted = Vec3(sculpted.x, sculpted.y * Float32(0.15), sculpted.z)

        # Carve joint-set elliptical fractures & colorize iron rind / quartz veins / damp cracks
        var fi = evaluate_fracture_influence(sculpted - center, net, seed)
        var carve = fi[0] * (Float32(0.75) + Float32(0.5) * _clamp01(weathering))
        var open_m = fi[1]
        var vein_m = fi[2]
        sculpted = sculpted - dir * carve
        res.fracture_mask[i] = open_m

        mesh.positions[i * 3] = sculpted.x
        mesh.positions[i * 3 + 1] = sculpted.y
        mesh.positions[i * 3 + 2] = sculpted.z

        var grain = _fbm3(sculpted * Float32(5.5), 2, seed + 881)
        var col = base_col * (Float32(0.84) + grain * Float32(0.32))
        # Iron-tinged rind around crack mouths, dark interior crack shadow, pale healed quartz veins
        var rind = _clamp01(open_m * Float32(2.2)) * (Float32(1.0) - open_m)
        col = col * (Float32(1.0) - rind * Float32(0.45)) + rind_col * (rind * Float32(0.45))
        col = col * (Float32(1.0) - open_m * Float32(0.55))
        col = col * (Float32(1.0) - vein_m * Float32(0.75)) + quartz_col * (vein_m * Float32(0.75))

        mesh.colors[i * 4] = UInt8(max(0, min(255, Int(_clamp01(col.x) * Float32(255.0)))))
        mesh.colors[i * 4 + 1] = UInt8(max(0, min(255, Int(_clamp01(col.y) * Float32(255.0)))))
        mesh.colors[i * 4 + 2] = UInt8(max(0, min(255, Int(_clamp01(col.z) * Float32(255.0)))))
        mesh.colors[i * 4 + 3] = UInt8(255)

    # Recompute crisp smooth normals
    var acc_x = List[Float32](length=vc, fill=Float32(0.0))
    var acc_y = List[Float32](length=vc, fill=Float32(0.0))
    var acc_z = List[Float32](length=vc, fill=Float32(0.0))
    for t in range(0, len(mesh.indices) - 2, 3):
        var i0 = mesh.indices[t]
        var i1 = mesh.indices[t + 1]
        var i2 = mesh.indices[t + 2]
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var fn_v = (p1 - p0).cross(p2 - p0)
        acc_x[i0] += fn_v.x; acc_y[i0] += fn_v.y; acc_z[i0] += fn_v.z
        acc_x[i1] += fn_v.x; acc_y[i1] += fn_v.y; acc_z[i1] += fn_v.z
        acc_x[i2] += fn_v.x; acc_y[i2] += fn_v.y; acc_z[i2] += fn_v.z
    for i in range(vc):
        var n = Vec3(acc_x[i], acc_y[i], acc_z[i]).normalized()
        if n.length_squared() < Float32(0.5):
            n = Vec3(0, 1, 0)
        mesh.normals[i * 3] = n.x
        mesh.normals[i * 3 + 1] = n.y
        mesh.normals[i * 3 + 2] = n.z

    res.mesh = mesh^
    return res^


# ---------------------------------------------------------------------------
# 4. Habitat-Weighted Spore-Growth Moss Colonization
# ---------------------------------------------------------------------------


struct MossConfig(Copyable, ImplicitlyCopyable, Movable):
    """Biological parameters controlling habitat-driven moss colony growth."""

    var spore_count: Int
    var elapsed_years: Float32
    var max_cushion_thickness: Float32
    var sun_dir: Vec3
    var seed: UInt32
    var extrude_cushions: Bool

    def __init__(
        out self,
        spore_count: Int = 8,
        elapsed_years: Float32 = Float32(18.0),
        max_cushion_thickness: Float32 = Float32(0.035),
        sun_dir: Vec3 = Vec3(0.55, 0.72, 0.42),
        seed: UInt32 = 1337,
        extrude_cushions: Bool = True,
    ):
        self.spore_count = max(1, spore_count)
        self.elapsed_years = max(Float32(0.5), elapsed_years)
        self.max_cushion_thickness = max(Float32(0.0), max_cushion_thickness)
        self.sun_dir = sun_dir.normalized()
        self.seed = seed
        self.extrude_cushions = extrude_cushions


struct MossColonizationResult(Copyable, Movable):
    """Moss-colonized rock mesh with habitat, coverage, and cushion-thickness diagnostics."""

    var mesh: NativeMesh
    var habitat_score: List[Float32]
    var moss_mask: List[Float32]
    var covered_fraction: Float32
    var overhang_moss_fraction: Float32
    var max_displacement: Float32

    def __init__(out self):
        self.mesh = NativeMesh()
        self.habitat_score = List[Float32]()
        self.moss_mask = List[Float32]()
        self.covered_fraction = Float32(0.0)
        self.overhang_moss_fraction = Float32(0.0)
        self.max_displacement = Float32(0.0)


def grow_moss_colonies(
    src: NativeMesh,
    cfg: MossConfig = MossConfig(),
    fracture_mask: List[Float32] = List[Float32](),
) -> MossColonizationResult:
    """Seeds moss spores on prime habitats and grows 3D cushions via habitat-weighted geodesic Dijkstra."""
    var res = MossColonizationResult()
    res.mesh = src.copy()
    var vc = res.mesh.vertex_count()
    var ic = len(res.mesh.indices)
    if vc < 3 or ic < 3:
        return res^

    var min_y = res.mesh.positions[1]
    var max_y = min_y
    for i in range(1, vc):
        var y = res.mesh.positions[i * 3 + 1]
        min_y = min(min_y, y)
        max_y = max(max_y, y)
    var span_y = max(Float32(1.0e-3), max_y - min_y)

    # 1. Per-vertex biological habitat score
    res.habitat_score = List[Float32](length=vc, fill=Float32(0.0))
    for i in range(vc):
        var y = res.mesh.positions[i * 3 + 1]
        var n = Vec3(
            res.mesh.normals[i * 3] if i * 3 + 2 < len(res.mesh.normals) else Float32(0),
            res.mesh.normals[i * 3 + 1] if i * 3 + 2 < len(res.mesh.normals) else Float32(1),
            res.mesh.normals[i * 3 + 2] if i * 3 + 2 < len(res.mesh.normals) else Float32(0),
        ).normalized()
        # Overhangs stay completely bare
        if n.y < Float32(-0.08):
            res.habitat_score[i] = Float32(0.0)
            continue
        var up_ledge = _clamp01((n.y + Float32(0.08)) / Float32(1.08))
        var damp_base = _clamp01(Float32(1.0) - (y - min_y) / (span_y * Float32(0.45)))
        var shade = _clamp01(Float32(0.55) - n.dot(cfg.sun_dir) * Float32(0.45))
        var crack_damp = fracture_mask[i] if i < len(fracture_mask) else Float32(0.0)
        var hab = _clamp01(up_ledge * Float32(0.52) + damp_base * Float32(0.24) + shade * Float32(0.24) + crack_damp * Float32(0.28))
        res.habitat_score[i] = hab

    # 2. Build mesh vertex adjacency with edge lengths
    var adj = List[List[Int]](capacity=vc)
    var adj_len = List[List[Float32]](capacity=vc)
    for _ in range(vc):
        adj.append(List[Int]())
        adj_len.append(List[Float32]())

    for t in range(0, ic - 2, 3):
        var i0 = res.mesh.indices[t]
        var i1 = res.mesh.indices[t + 1]
        var i2 = res.mesh.indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var pairs = List[Tuple[Int, Int]]()
        pairs.append((i0, i1))
        pairs.append((i1, i2))
        pairs.append((i2, i0))
        for k in range(3):
            var a = pairs[k][0]
            var b = pairs[k][1]
            var pa = Vec3(res.mesh.positions[a * 3], res.mesh.positions[a * 3 + 1], res.mesh.positions[a * 3 + 2])
            var pb = Vec3(res.mesh.positions[b * 3], res.mesh.positions[b * 3 + 1], res.mesh.positions[b * 3 + 2])
            var d = (pb - pa).length()
            adj[a].append(b)
            adj_len[a].append(d)
            adj[b].append(a)
            adj_len[b].append(d)

    # 3. Seed spores deterministically on highest-habitat vertices spread across the surface
    var inf_d = Float32(1.0e12)
    var dist = List[Float32](length=vc, fill=inf_d)
    var in_q = List[UInt8](length=vc, fill=UInt8(0))
    var q = List[Int]()
    var seeded_pos = List[Vec3]()

    for s in range(cfg.spore_count):
        var best_v = -1
        var best_score = Float32(-1.0)
        for i in range(vc):
            var h = res.habitat_score[i]
            if h < Float32(0.32):
                continue
            var p = Vec3(res.mesh.positions[i * 3], res.mesh.positions[i * 3 + 1], res.mesh.positions[i * 3 + 2])
            var sep = Float32(1.0)
            for sp_i in range(len(seeded_pos)):
                var d = (p - seeded_pos[sp_i]).length()
                sep = min(sep, d / max(Float32(0.1), span_y * Float32(0.35)))
            var jitter = Float32(0.75) + _hash1(cfg.seed + UInt32(i * 31 + s * 197)) * Float32(0.5)
            var sc = h * (Float32(0.25) + Float32(0.75) * sep) * jitter
            if sc > best_score:
                best_score = sc
                best_v = i
        if best_v >= 0:
            dist[best_v] = Float32(0.0)
            in_q[best_v] = UInt8(1)
            q.append(best_v)
            seeded_pos.append(Vec3(res.mesh.positions[best_v * 3], res.mesh.positions[best_v * 3 + 1], res.mesh.positions[best_v * 3 + 2]))

    # 4. Habitat-weighted geodesic colony propagation (SPFA)
    var max_reach = span_y * Float32(0.045) * cfg.elapsed_years
    var head = 0
    while head < len(q):
        var cur = q[head]
        head += 1
        in_q[cur] = UInt8(0)
        var cd = dist[cur]
        if cd >= max_reach:
            continue
        for k in range(len(adj[cur])):
            var nb = adj[cur][k]
            var nb_hab = res.habitat_score[nb]
            if nb_hab <= Float32(0.05):
                continue
            # Poor habitat multiplies geodesic resistance sharply so moss stops at bare faces
            var step = adj_len[cur][k] / max(Float32(0.06), nb_hab * nb_hab)
            var nd = cd + step
            if nd < dist[nb] and nd <= max_reach:
                dist[nb] = nd
                if in_q[nb] == 0:
                    in_q[nb] = UInt8(1)
                    q.append(nb)

    # 5. Volumetric rounded cushion extrusion + velvet green + dark damp contact ring
    res.moss_mask = List[Float32](length=vc, fill=Float32(0.0))
    if len(res.mesh.colors) < vc * 4:
        res.mesh.colors = List[UInt8](length=vc * 4, fill=UInt8(200))

    var deep_moss = Vec3(0.14, 0.28, 0.10)
    var margin_moss = Vec3(0.28, 0.42, 0.14)
    var covered_cnt = 0
    var overhang_cnt = 0
    var overhang_moss_cnt = 0

    for i in range(vc):
        var n = Vec3(res.mesh.normals[i * 3], res.mesh.normals[i * 3 + 1], res.mesh.normals[i * 3 + 2]).normalized()
        var is_overhang = n.y < Float32(-0.08)
        if is_overhang:
            overhang_cnt += 1
        var d = dist[i]
        var mask = Float32(0.0)
        if d < max_reach and res.habitat_score[i] > Float32(0.05):
            var u = _clamp01(Float32(1.0) - d / max(Float32(1.0e-4), max_reach))
            # Rounded cushion profile: thick center, steep rolled rim
            mask = sqrt(u) * _clamp01(res.habitat_score[i] * Float32(1.25))
        res.moss_mask[i] = mask

        if mask > Float32(0.15):
            covered_cnt += 1
            if is_overhang:
                overhang_moss_cnt += 1

        # Optional 3D cushion displacement along surface normal
        if cfg.extrude_cushions and mask > Float32(0.01):
            var disp = cfg.max_cushion_thickness * mask * mask
            res.mesh.positions[i * 3] += n.x * disp
            res.mesh.positions[i * 3 + 1] += n.y * disp
            res.mesh.positions[i * 3 + 2] += n.z * disp
            if disp > res.max_displacement:
                res.max_displacement = disp

        # Blend moss velvet + lighter margin + dark damp contact ring
        var r0 = Float32(res.mesh.colors[i * 4]) / Float32(255.0)
        var g0 = Float32(res.mesh.colors[i * 4 + 1]) / Float32(255.0)
        var b0 = Float32(res.mesh.colors[i * 4 + 2]) / Float32(255.0)
        var base_c = Vec3(r0, g0, b0)

        var damp_ring = _clamp01((Float32(1.0) - abs(d - max_reach) / max(Float32(0.05), max_reach * Float32(0.18))))
        if d >= max_reach and damp_ring > Float32(0.0):
            base_c = base_c * (Float32(1.0) - damp_ring * Float32(0.28))

        if mask > Float32(0.01):
            var moss_c = margin_moss * (Float32(1.0) - mask) + deep_moss * mask
            var blend = _clamp01(mask * Float32(1.35))
            base_c = base_c * (Float32(1.0) - blend) + moss_c * blend

        res.mesh.colors[i * 4] = UInt8(max(0, min(255, Int(_clamp01(base_c.x) * Float32(255.0)))))
        res.mesh.colors[i * 4 + 1] = UInt8(max(0, min(255, Int(_clamp01(base_c.y) * Float32(255.0)))))
        res.mesh.colors[i * 4 + 2] = UInt8(max(0, min(255, Int(_clamp01(base_c.z) * Float32(255.0)))))

    res.covered_fraction = Float32(covered_cnt) / Float32(max(1, vc))
    res.overhang_moss_fraction = Float32(overhang_moss_cnt) / Float32(max(1, overhang_cnt))
    return res^


# ---------------------------------------------------------------------------
# 5. Geological Bedrock & Sediment Strata Model (Terrain Erosion Integration)
# ---------------------------------------------------------------------------


@fieldwise_init
struct StrataLayer(Copyable, ImplicitlyCopyable, Movable):
    """Single stratigraphic rock layer defining erosion hardness, talus angle, and bedding dip."""

    var rock_family: Int
    var thickness_m: Float32
    var hardness: Float32
    var porosity: Float32
    var talus_angle_deg: Float32
    var dip_x: Float32
    var dip_z: Float32

    def __init__(
        out self,
        rock_family: Int = ROCK_BEDDED_SANDSTONE,
        thickness_m: Float32 = Float32(18.0),
        hardness: Float32 = Float32(0.55),
        porosity: Float32 = Float32(0.25),
        talus_angle_deg: Float32 = Float32(36.0),
    ):
        self.rock_family = rock_family
        self.thickness_m = max(Float32(1.0), thickness_m)
        self.hardness = _clamp01(hardness)
        self.porosity = _clamp01(porosity)
        self.talus_angle_deg = max(Float32(15.0), min(Float32(75.0), talus_angle_deg))
        self.dip_x = Float32(0.015)
        self.dip_z = Float32(-0.010)


struct StrataColumn(Copyable, Movable):
    """Folded multi-layer geological strata stack driving differential terrain erosion."""

    var layers: List[StrataLayer]
    var fold_amp_m: Float32
    var fold_freq: Float32
    var seed: UInt32

    def __init__(out self, fold_amp_m: Float32 = Float32(12.0), fold_freq: Float32 = Float32(0.0025), seed: UInt32 = 42):
        self.layers = List[StrataLayer]()
        self.fold_amp_m = max(Float32(0.0), fold_amp_m)
        self.fold_freq = max(Float32(1.0e-5), fold_freq)
        self.seed = seed

    @staticmethod
    def default_sedimentary(seed: UInt32 = 42) -> Self:
        """Alternating soft shale, resistant sandstone caprock, limestone, and granite basement."""
        var sc = Self(Float32(14.0), Float32(0.0022), seed)
        # Bottom-to-top stratigraphic sequence
        sc.layers.append(StrataLayer(ROCK_FJORD_BOULDER, Float32(40.0), Float32(0.92), Float32(0.05), Float32(52.0)))
        sc.layers.append(StrataLayer(ROCK_SLATE_SLAB, Float32(16.0), Float32(0.32), Float32(0.45), Float32(28.0)))
        sc.layers.append(StrataLayer(ROCK_BEDDED_SANDSTONE, Float32(22.0), Float32(0.78), Float32(0.18), Float32(46.0)))
        sc.layers.append(StrataLayer(ROCK_SLATE_SLAB, Float32(14.0), Float32(0.28), Float32(0.50), Float32(26.0)))
        sc.layers.append(StrataLayer(ROCK_COLUMNAR_BASALT, Float32(20.0), Float32(0.86), Float32(0.10), Float32(55.0)))
        return sc^

    @staticmethod
    def volcanic_basalt(seed: UInt32 = 99) -> Self:
        """Dense columnar basalt flows interleaved with softer volcanic tuff beds."""
        var sc = Self(Float32(9.0), Float32(0.003), seed)
        sc.layers.append(StrataLayer(ROCK_COLUMNAR_BASALT, Float32(35.0), Float32(0.90), Float32(0.08), Float32(58.0)))
        sc.layers.append(StrataLayer(ROCK_BEDDED_SANDSTONE, Float32(12.0), Float32(0.35), Float32(0.42), Float32(30.0)))
        sc.layers.append(StrataLayer(ROCK_COLUMNAR_BASALT, Float32(28.0), Float32(0.88), Float32(0.09), Float32(56.0)))
        return sc^

    def _effective_strata_y(self, wx: Float32, elevation: Float32, wz: Float32) -> Float32:
        var fold = Float32(0.0)
        if self.fold_amp_m > Float32(0.0):
            var n = _fbm3(Vec3(wx * self.fold_freq, Float32(0.0), wz * self.fold_freq), 3, self.seed)
            fold = (n - Float32(0.5)) * Float32(2.0) * self.fold_amp_m
        var dip = Float32(0.0)
        if len(self.layers) > 0:
            dip = wx * self.layers[0].dip_x + wz * self.layers[0].dip_z
        return elevation + fold + dip

    def sample_strata_layer_idx(self, wx: Float32, elevation: Float32, wz: Float32) -> Int:
        """Returns the layer index in `self.layers` exposed at `(wx, elevation, wz)`."""
        var n_layers = len(self.layers)
        if n_layers == 0:
            return 0
        var total_thick = Float32(0.0)
        for i in range(n_layers):
            total_thick += self.layers[i].thickness_m
        if total_thick <= Float32(1.0e-3):
            return 0
        var y = self._effective_strata_y(wx, elevation, wz)
        # Wrap cyclically for elevations outside the base stack so deep canyons/peaks still stratify
        var cycles = floor(y / total_thick)
        var y_mod = y - cycles * total_thick
        var acc = Float32(0.0)
        for i in range(n_layers):
            acc += self.layers[i].thickness_m
            if y_mod <= acc or i == n_layers - 1:
                return i
        return n_layers - 1

    def sample_strata_hardness(self, wx: Float32, elevation: Float32, wz: Float32) -> Float32:
        """Returns local bedrock hardness in `[0.1, 1.0]` combining strata layer and fracture noise."""
        if len(self.layers) == 0:
            return Float32(0.5)
        var li = self.sample_strata_layer_idx(wx, elevation, wz)
        var base_h = self.layers[li].hardness
        var frac_n = _noise3(Vec3(wx * Float32(0.03), elevation * Float32(0.06), wz * Float32(0.03)), self.seed + UInt32(313))
        return max(Float32(0.1), min(Float32(1.0), base_h + (frac_n - Float32(0.5)) * Float32(0.14)))

    def sample_strata_rock_family(self, wx: Float32, elevation: Float32, wz: Float32) -> Int:
        """Returns the `ROCK_*` family constant of the exposed stratum at `(wx, elevation, wz)`."""
        if len(self.layers) == 0:
            return ROCK_BEDDED_SANDSTONE
        return self.layers[self.sample_strata_layer_idx(wx, elevation, wz)].rock_family

    def erodibility_at(self, wx: Float32, elevation: Float32, wz: Float32) -> Float32:
        """Maps strata hardness to an erosion-rate multiplier in `[0.15, 1.0]`."""
        var h = self.sample_strata_hardness(wx, elevation, wz)
        return max(Float32(0.15), min(Float32(1.0), Float32(1.12) - h * Float32(0.95)))

