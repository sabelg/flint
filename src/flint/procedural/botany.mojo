"""Obstacle-Aware 3D Space-Colonization Living Botany & Climbing Ivy (`flint.procedural.botany`).

100% Pure-Mojo 1.2 procedural botany with ZERO `flint.ml` imports (portable to freestanding
CPU / WASM / Studio / Stage3D):
  1. **Obstacle-Aware 3D Space-Colonization Tree (`SpaceColonizationTree`, `generate_living_tree`)**:
     - Implements Runions et al. iterative attractor-point branching with hemisphere
       phototropism, `SdfGraph` obstacle repulsion & clearance enforcement (branches organically
       curve around walls, arches, and bridges without clipping!), and Murray's Law radius
       tapering (`r_parent^2.49 = sum r_child^2.49`).
     - Driven by a single `overgrowth_years` slider (`0.0 .. 100.0`) scaling maturity, trunk
       girth, canopy spread, branch iterations, and foliage anchor density.
     - Emits a clean swept tubular branching `NativeMesh` with Pivot-Painter 2.0 hierarchical
       wind bend weights packed in vertex colors/UVs + oriented `FoliageAnchor`s for sprigs.
  2. **Surface-Adhering Climbing Ivy & Hanging Tendrils (`ClimbingVineSolver`, `generate_climbing_vines`)**:
     - Marches tangent-space walkers clinging to `SdfGraph` surfaces via gradient projection,
       switching to catenary gravity droop beneath overhangs (`normal.y < -0.2`), scaled by
       `overgrowth_years`, emitting clean vine `NativeMesh` + surface-oriented `FoliageAnchor`s.
"""

from std.collections import List
from std.math import abs, cos, exp, isfinite, log, max, min, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.sdf import SdfGraph

# ---------------------------------------------------------------------------
# Botany Data Structures
# ---------------------------------------------------------------------------

comptime _BOTANY_TWO_PI: Float32 = 6.28318530
comptime _MURRAY_EXP: Float32 = 2.49


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _pow_pos(base: Float32, p: Float32) -> Float32:
    var b = max(Float32(1.0e-5), base)
    return exp(log(b) * p)


@always_inline
def _hash_u32(mut state: UInt32) -> Float32:
    state = state * UInt32(1664525) + UInt32(1013904223)
    return Float32((state >> UInt32(8)) & UInt32(0xFFFFFF)) / Float32(16777215.0)


@fieldwise_init
struct FoliageAnchor(Copyable, ImplicitlyCopyable, Movable):
    """Oriented foliage sprig/leaf instancing anchor emitted by living trees & climbing vines."""

    var pos: Vec3
    var normal: Vec3
    var scale: Float32
    var branch_level: Int
    var wind_weight: Float32

    def __init__(out self):
        self.pos = Vec3(0.0, 0.0, 0.0)
        self.normal = Vec3(0.0, 1.0, 0.0)
        self.scale = Float32(0.4)
        self.branch_level = 0
        self.wind_weight = Float32(0.5)


@fieldwise_init
struct BranchNode(Copyable, ImplicitlyCopyable, Movable):
    """Single node in a space-colonization botanical skeleton."""

    var pos: Vec3
    var dir: Vec3
    var parent: Int
    var radius: Float32
    var depth: Int
    var child_count: Int

    def __init__(out self):
        self.pos = Vec3(0.0, 0.0, 0.0)
        self.dir = Vec3(0.0, 1.0, 0.0)
        self.parent = -1
        self.radius = Float32(0.02)
        self.depth = 0
        self.child_count = 0


@fieldwise_init
struct BotanyTreeConfig(Copyable, ImplicitlyCopyable, Movable):
    """Parametric controls for obstacle-aware space-colonization trees."""

    var root_pos: Vec3
    var overgrowth_years: Float32  # 0.0 .. 100.0 master growth slider
    var seed: UInt32
    var trunk_height_m: Float32
    var crown_radius_m: Float32
    var crown_height_m: Float32
    var step_len_m: Float32
    var influence_dist_m: Float32
    var kill_dist_m: Float32
    var obstacle_clearance_m: Float32
    var phototropism: Float32
    var tip_radius_m: Float32
    var radial_segments: Int

    def __init__(out self, overgrowth_years: Float32 = 50.0, seed: UInt32 = 42):
        self.root_pos = Vec3(0.0, 0.0, 0.0)
        self.overgrowth_years = _clamp(overgrowth_years, Float32(0.0), Float32(100.0))
        self.seed = seed
        self.trunk_height_m = Float32(1.8)
        self.crown_radius_m = Float32(2.6)
        self.crown_height_m = Float32(3.4)
        self.step_len_m = Float32(0.32)
        self.influence_dist_m = Float32(2.2)
        self.kill_dist_m = Float32(0.42)
        self.obstacle_clearance_m = Float32(0.18)
        self.phototropism = Float32(0.28)
        self.tip_radius_m = Float32(0.028)
        self.radial_segments = 6


struct BotanyMeshOutput(Copyable, Movable):
    """Combined procedural botany geometry: swept branching `NativeMesh` + oriented `FoliageAnchor`s."""

    var mesh: NativeMesh
    var anchors: List[FoliageAnchor]
    var nodes: List[BranchNode]
    var min_obstacle_clearance: Float32
    var max_branch_depth: Int

    def __init__(out self):
        self.mesh = NativeMesh()
        self.anchors = List[FoliageAnchor]()
        self.nodes = List[BranchNode]()
        self.min_obstacle_clearance = Float32(1000.0)
        self.max_branch_depth = 0


# ---------------------------------------------------------------------------
# Tubular Sweep Mesh Builder (RMF Frames + Pivot-Painter Wind Weights)
# ---------------------------------------------------------------------------

def _orthonormal_perp(d: Vec3) -> Vec3:
    var ref_v = Vec3(1.0, 0.0, 0.0) if abs(d.y) > Float32(0.85) else Vec3(0.0, 1.0, 0.0)
    return d.cross(ref_v).normalized()


def _rmf_transport_u(axis: Vec3, prev_u: Vec3) -> Vec3:
    """Rotation-Minimizing Frame (RMF) parallel transport of `prev_u` onto the plane orthogonal to `axis`."""
    if prev_u.length_squared() > Float32(1.0e-6):
        var proj = prev_u - axis * prev_u.dot(axis)
        var plen2 = proj.length_squared()
        if plen2 > Float32(1.0e-6):
            return proj * (Float32(1.0) / sqrt(plen2))
    return _orthonormal_perp(axis)


def _append_tapered_tube(
    mut mesh: NativeMesh,
    p0: Vec3,
    p1: Vec3,
    r0: Float32,
    r1: Float32,
    segs: Int,
    wind0: Float32,
    wind1: Float32,
    bark_r: UInt8,
    bark_g: UInt8,
    bark_b: UInt8,
    prev_u: Vec3 = Vec3(0.0, 0.0, 0.0),
) -> Vec3:
    """Append one twist-free RMF parallel-transported tapered tubular branch segment with Pivot-Painter wind weight."""
    var dv = p1 - p0
    var seg_len = dv.length()
    if seg_len < Float32(1.0e-4):
        return prev_u
    var axis = dv * (Float32(1.0) / seg_len)
    var t_u = _rmf_transport_u(axis, prev_u)
    var t_v = axis.cross(t_u).normalized()

    var n_seg = max(4, segs)
    var base_v = len(mesh.positions) // 3
    var a0 = UInt8(max(0, min(255, Int(_clamp(wind0, Float32(0.0), Float32(1.0)) * Float32(255.0)))))
    var a1 = UInt8(max(0, min(255, Int(_clamp(wind1, Float32(0.0), Float32(1.0)) * Float32(255.0)))))

    for i in range(n_seg):
        var ang = Float32(i) * _BOTANY_TWO_PI / Float32(n_seg)
        var ca = cos(ang)
        var sa = sin(ang)
        var nrm = (t_u * ca + t_v * sa).normalized()
        var v0 = p0 + nrm * r0
        var v1 = p1 + nrm * r1
        var u = Float32(i) / Float32(n_seg)

        # Ring 0 (parent end)
        mesh.positions.append(v0.x)
        mesh.positions.append(v0.y)
        mesh.positions.append(v0.z)
        mesh.normals.append(nrm.x)
        mesh.normals.append(nrm.y)
        mesh.normals.append(nrm.z)
        mesh.texcoords.append(u)
        mesh.texcoords.append(wind0)
        mesh.colors.append(bark_r)
        mesh.colors.append(bark_g)
        mesh.colors.append(bark_b)
        mesh.colors.append(a0)

        # Ring 1 (child end)
        mesh.positions.append(v1.x)
        mesh.positions.append(v1.y)
        mesh.positions.append(v1.z)
        mesh.normals.append(nrm.x)
        mesh.normals.append(nrm.y)
        mesh.normals.append(nrm.z)
        mesh.texcoords.append(u)
        mesh.texcoords.append(wind1)
        mesh.colors.append(bark_r)
        mesh.colors.append(bark_g)
        mesh.colors.append(bark_b)
        mesh.colors.append(a1)

    for i in range(n_seg):
        var nxt = (i + 1) % n_seg
        var i00 = base_v + i * 2
        var i01 = base_v + i * 2 + 1
        var i10 = base_v + nxt * 2
        var i11 = base_v + nxt * 2 + 1
        mesh.indices.append(i00)
        mesh.indices.append(i10)
        mesh.indices.append(i11)
        mesh.indices.append(i00)
        mesh.indices.append(i11)
        mesh.indices.append(i01)
    return t_u


# ---------------------------------------------------------------------------
# 1. Obstacle-Aware 3D Space-Colonization Living Tree Generator
# ---------------------------------------------------------------------------

def _push_outside_obstacle(
    p: Vec3,
    obstacle: SdfGraph,
    has_obstacle: Bool,
    clearance: Float32,
) -> Vec3:
    """Enforce hard obstacle clearance by projecting points out of `obstacle.eval(p) < clearance`."""
    if not has_obstacle:
        return p
    var cur = p
    for _ in range(4):
        var d = obstacle.eval(cur)
        if d >= clearance:
            return cur
        var n = obstacle.normal(cur, eps=Float32(0.015))
        cur = cur + n * (clearance - d + Float32(0.02))
    return cur


def generate_living_tree(
    cfg: BotanyTreeConfig,
    obstacle: SdfGraph = SdfGraph(),
    sun_dir: Vec3 = Vec3(0.25, 0.94, 0.22),
) -> BotanyMeshOutput:
    """Generate an obstacle-aware 3D space-colonization tree driven by `cfg.overgrowth_years` (`0..100`)."""
    var out = BotanyMeshOutput()
    var has_obs = obstacle.node_count() > 0 and obstacle.root >= 0
    var years = _clamp(cfg.overgrowth_years, Float32(0.0), Float32(100.0))
    var age_t = years / Float32(100.0)
    var growth_scale = Float32(0.22) + Float32(0.78) * sqrt(age_t)

    var crown_r = max(Float32(0.45), cfg.crown_radius_m * growth_scale)
    var crown_h = max(Float32(0.60), cfg.crown_height_m * growth_scale)
    var trunk_h = max(Float32(0.55), cfg.trunk_height_m * (Float32(0.35) + Float32(0.65) * growth_scale))
    var n_attractors = max(18, Int(Float32(28.0) + Float32(150.0) * age_t))
    var max_iters = max(8, Int(Float32(10.0) + Float32(36.0) * age_t))
    var step_len = max(Float32(0.14), cfg.step_len_m)
    var clear_m = max(Float32(0.05), cfg.obstacle_clearance_m)
    var sun_n = sun_dir.normalized()

    # 1. Sample sunlit crown attractor points strictly outside obstacles
    var attractors = List[Vec3](capacity=n_attractors)
    var attr_alive = List[Bool](capacity=n_attractors)
    var rng = cfg.seed ^ UInt32(0x51A7B071)
    var crown_center = Vec3(cfg.root_pos.x, cfg.root_pos.y + trunk_h + crown_h * Float32(0.45), cfg.root_pos.z)
    var tries = 0
    while len(attractors) < n_attractors and tries < n_attractors * 12:
        tries += 1
        var rx = _hash_u32(rng) * Float32(2.0) - Float32(1.0)
        var ry = _hash_u32(rng) * Float32(2.0) - Float32(1.0)
        var rz = _hash_u32(rng) * Float32(2.0) - Float32(1.0)
        if rx * rx + ry * ry + rz * rz > Float32(1.0):
            continue
        var pt = Vec3(
            crown_center.x + rx * crown_r,
            crown_center.y + ry * crown_h * Float32(0.55),
            crown_center.z + rz * crown_r,
        )
        if has_obs and obstacle.eval(pt) < clear_m + Float32(0.12):
            continue
        attractors.append(pt)
        attr_alive.append(True)

    # 2. Grow initial trunk skeleton from `root_pos` up to crown base with obstacle steering
    var nodes = List[BranchNode]()
    var root_p = _push_outside_obstacle(cfg.root_pos, obstacle, has_obs, clear_m)
    nodes.append(BranchNode(root_p, Vec3(0.0, 1.0, 0.0), -1, cfg.tip_radius_m, 0, 0))

    var trunk_steps = max(2, Int(trunk_h / step_len))
    for ts in range(trunk_steps):
        var pid = len(nodes) - 1
        var ppos = nodes[pid].pos
        var gdir = Vec3(0.0, 1.0, 0.0) + sun_n * (cfg.phototropism * Float32(0.3))
        if has_obs:
            var d_obs = obstacle.eval(ppos + gdir.normalized() * step_len)
            if d_obs < clear_m * Float32(2.5):
                var onrm = obstacle.normal(ppos + gdir.normalized() * step_len, eps=Float32(0.02))
                gdir = gdir + onrm * Float32(2.5)
        var ndir = gdir.normalized()
        var npos = _push_outside_obstacle(ppos + ndir * step_len, obstacle, has_obs, clear_m)
        nodes[pid].child_count += 1
        nodes.append(BranchNode(npos, ndir, pid, cfg.tip_radius_m, ts + 1, 0))

    # 3. Runions et al. 3D Space-Colonization loop with obstacle repulsion & phototropism
    var inf_r2 = cfg.influence_dist_m * cfg.influence_dist_m
    var kill_r2 = cfg.kill_dist_m * cfg.kill_dist_m
    var max_nodes = 140 + Int(Float32(280.0) * age_t)

    for _ in range(max_iters):
        if len(nodes) >= max_nodes:
            break
        var n_cur = len(nodes)
        var sum_dir = List[Vec3](length=n_cur, fill=Vec3(0.0, 0.0, 0.0))
        var hit_cnt = List[Int](length=n_cur, fill=0)

        var any_alive = False
        for ai in range(len(attractors)):
            if not attr_alive[ai]:
                continue
            any_alive = True
            var ap = attractors[ai]
            var best_ni = -1
            var best_d2 = inf_r2
            for ni in range(n_cur):
                var dv = ap - nodes[ni].pos
                var d2 = dv.x * dv.x + dv.y * dv.y + dv.z * dv.z
                if d2 < kill_r2:
                    attr_alive[ai] = False
                    best_ni = -1
                    break
                if d2 < best_d2:
                    best_d2 = d2
                    best_ni = ni
            if best_ni >= 0 and attr_alive[ai]:
                var dv = (ap - nodes[best_ni].pos).normalized()
                sum_dir[best_ni] = sum_dir[best_ni] + dv
                hit_cnt[best_ni] += 1

        if not any_alive:
            break

        var spawned = 0
        for ni in range(n_cur):
            if hit_cnt[ni] <= 0 or len(nodes) >= max_nodes:
                continue
            var avg_d = (sum_dir[ni] * (Float32(1.0) / Float32(hit_cnt[ni])) + sun_n * cfg.phototropism).normalized()
            var cand = nodes[ni].pos + avg_d * step_len

            # Obstacle repulsion + tangent slide so branches wrap organically around architecture
            if has_obs:
                var d_obs = obstacle.eval(cand)
                if d_obs < clear_m * Float32(2.2):
                    var onrm = obstacle.normal(cand, eps=Float32(0.02))
                    # Project growth direction onto tangent plane + outward bias
                    var dn = avg_d.dot(onrm)
                    var slide = avg_d - onrm * min(Float32(0.0), dn) + onrm * Float32(0.65)
                    avg_d = slide.normalized()
                    cand = _push_outside_obstacle(nodes[ni].pos + avg_d * step_len, obstacle, has_obs, clear_m)

            # Avoid duplicate stagnant tips
            var too_close = False
            for oi in range(len(nodes)):
                var dd = cand - nodes[oi].pos
                if dd.x * dd.x + dd.y * dd.y + dd.z * dd.z < (step_len * Float32(0.32)) * (step_len * Float32(0.32)):
                    too_close = True
                    break
            if too_close:
                continue

            nodes[ni].child_count += 1
            nodes.append(BranchNode(cand, avg_d, ni, cfg.tip_radius_m, nodes[ni].depth + 1, 0))
            spawned += 1

        if spawned == 0:
            break

    # 4. Bottom-up Murray's Law radius accumulation (`r_parent^2.49 = sum r_child^2.49`)
    var acc_pow = List[Float32](length=len(nodes), fill=Float32(0.0))
    var tip_r = cfg.tip_radius_m * (Float32(0.75) + Float32(0.45) * growth_scale)
    var tip_pow = _pow_pos(tip_r, _MURRAY_EXP)
    var max_depth = 1
    for rev in range(len(nodes)):
        var ni = len(nodes) - 1 - rev
        if nodes[ni].depth > max_depth:
            max_depth = nodes[ni].depth
        var my_pow = max(tip_pow, acc_pow[ni])
        var r = _pow_pos(my_pow, Float32(1.0) / _MURRAY_EXP)
        nodes[ni].radius = r
        var p = nodes[ni].parent
        if p >= 0:
            acc_pow[p] += my_pow

    # 5. Sweep twist-free RMF tapered tubular `NativeMesh`, track obstacle clearance, and emit `FoliageAnchor`s
    var min_clear: Float32 = 1000.0
    var node_u = List[Vec3](length=len(nodes), fill=Vec3(1.0, 0.0, 0.0))
    for ni in range(len(nodes)):
        if has_obs:
            var d_node = obstacle.eval(nodes[ni].pos)
            if d_node < min_clear:
                min_clear = d_node
        var p = nodes[ni].parent
        if p >= 0:
            var w0 = Float32(nodes[p].depth) / Float32(max(1, max_depth))
            var w1 = Float32(nodes[ni].depth) / Float32(max(1, max_depth))
            node_u[ni] = _append_tapered_tube(
                out.mesh,
                nodes[p].pos,
                nodes[ni].pos,
                nodes[p].radius,
                nodes[ni].radius,
                cfg.radial_segments,
                w0 * w0,
                w1 * w1,
                UInt8(92),
                UInt8(68),
                UInt8(48),
                node_u[p],
            )
        # Emit foliage sprig anchors on terminal twigs and high canopy nodes
        if nodes[ni].child_count == 0 or nodes[ni].depth >= max(2, max_depth - 2):
            var w_leaf = Float32(nodes[ni].depth) / Float32(max(1, max_depth))
            var leaf_scale = (Float32(0.28) + Float32(0.42) * growth_scale) * (Float32(0.85) + Float32(0.3) * _hash_u32(rng))
            out.anchors.append(
                FoliageAnchor(
                    nodes[ni].pos,
                    (nodes[ni].dir + sun_n * Float32(0.5)).normalized(),
                    leaf_scale,
                    nodes[ni].depth,
                    w_leaf * w_leaf,
                )
            )

    out.nodes = nodes^
    out.min_obstacle_clearance = min_clear
    out.max_branch_depth = max_depth
    return out^


# ---------------------------------------------------------------------------
# 2. Surface-Adhering Climbing Ivy / Vines & Catenary Overhang Droop
# ---------------------------------------------------------------------------

def generate_climbing_vines(
    start_points: List[Vec3],
    surface: SdfGraph,
    overgrowth_years: Float32 = 60.0,
    seed: UInt32 = 1337,
    step_len_m: Float32 = 0.16,
    vine_radius_m: Float32 = 0.022,
) -> BotanyMeshOutput:
    """Grow surface-adhering climbing ivy/vines over `surface` driven by `overgrowth_years` (`0..100`)."""
    var out = BotanyMeshOutput()
    var has_surf = surface.node_count() > 0 and surface.root >= 0
    var years = _clamp(overgrowth_years, Float32(0.0), Float32(100.0))
    var age_t = years / Float32(100.0)
    var steps_per_vine = max(4, Int(Float32(6.0) + Float32(34.0) * age_t))
    var rng = seed ^ UInt32(0x1F3E7A91)
    var min_clear: Float32 = 1000.0

    for vi in range(len(start_points)):
        var pos = start_points[vi]
        if has_surf:
            pos = _push_outside_obstacle(pos, surface, True, Float32(0.02))
        var climb_dir = Vec3(
            (_hash_u32(rng) - Float32(0.5)) * Float32(0.45),
            Float32(0.92),
            (_hash_u32(rng) - Float32(0.5)) * Float32(0.45),
        ).normalized()
        var drooping = False
        var parent_idx = -1
        var vine_u = Vec3(1.0, 0.0, 0.0)

        for st in range(steps_per_vine):
            var t_frac = Float32(st) / Float32(max(1, steps_per_vine - 1))
            var rad = vine_radius_m * (Float32(1.0) - Float32(0.65) * t_frac) * (Float32(0.6) + Float32(0.5) * age_t)
            var nrm = Vec3(0.0, 1.0, 0.0)
            if has_surf:
                var d = surface.eval(pos)
                if d < min_clear:
                    min_clear = d
                nrm = surface.normal(pos, eps=Float32(0.015))
                if nrm.y < Float32(-0.22):
                    drooping = True

            var cur_idx = len(out.nodes)
            out.nodes.append(BranchNode(pos, climb_dir, parent_idx, rad, st, 0))
            if parent_idx >= 0:
                out.nodes[parent_idx].child_count += 1
                vine_u = _append_tapered_tube(
                    out.mesh,
                    out.nodes[parent_idx].pos,
                    pos,
                    out.nodes[parent_idx].radius,
                    rad,
                    5,
                    t_frac * Float32(0.5),
                    t_frac,
                    UInt8(42),
                    UInt8(96),
                    UInt8(38),
                    vine_u,
                )

            # Emit ivy leaf anchors along stem
            if st > 0 and (st % 2 == 0 or st == steps_per_vine - 1):
                out.anchors.append(
                    FoliageAnchor(
                        pos + nrm * Float32(0.025),
                        (nrm + Vec3(0.0, 0.25, 0.0)).normalized(),
                        Float32(0.14) + Float32(0.12) * age_t,
                        st,
                        t_frac,
                    )
                )

            parent_idx = cur_idx
            if drooping:
                # Catenary gravity droop off overhangs
                climb_dir = (climb_dir * Float32(0.45) + Vec3(0.0, -1.0, 0.0) * Float32(0.85)).normalized()
                pos = pos + climb_dir * step_len_m
            else:
                # Project climb direction onto local surface tangent + subtle organic meander
                var jitter = Vec3(
                    (_hash_u32(rng) - Float32(0.5)) * Float32(0.35),
                    Float32(0.15),
                    (_hash_u32(rng) - Float32(0.5)) * Float32(0.35),
                )
                var raw_d = (climb_dir + jitter).normalized()
                if has_surf:
                    var tang = raw_d - nrm * raw_d.dot(nrm)
                    var tlen = tang.length()
                    climb_dir = (tang * (Float32(1.0) / tlen)) if tlen > Float32(1.0e-4) else Vec3(0.0, 1.0, 0.0)
                    var nxt = pos + climb_dir * step_len_m
                    # Snap back onto surface skin (`offset = +0.02 m` outside surface)
                    var dn = surface.eval(nxt)
                    var nn = surface.normal(nxt, eps=Float32(0.015))
                    pos = nxt - nn * (dn - Float32(0.02))
                else:
                    climb_dir = raw_d
                    pos = pos + climb_dir * step_len_m

    out.min_obstacle_clearance = min_clear
    out.max_branch_depth = steps_per_vine
    return out^


# ---------------------------------------------------------------------------
# 3. Ecological Species Phenotype Profiles (`BotanySpeciesProfile` — 8 Biomes)
# ---------------------------------------------------------------------------

comptime SPECIES_FOLIAGE_BROADLEAF: Int = 0
comptime SPECIES_FOLIAGE_CONIFER: Int = 1
comptime SPECIES_FOLIAGE_PALM: Int = 2
comptime SPECIES_FOLIAGE_SHRUB: Int = 3


struct BotanySpeciesProfile(Copyable, Movable):
    """Data-driven botanical species phenotype linking biome ecology to 3D tree synthesis.

    Encodes physiological shade tolerance, growth rate, mature height/crown geometry,
    bark/leaf coloration, and foliage sprig atlas style across all 8 climate biomes
    and 4 ecological succession roles (`0=climax, 1=riparian, 2=pioneer, 3=understory`).
    """

    var species_id: Int
    var name: String
    var biome: String
    var succession_role: Int
    var foliage_style: Int
    var shade_tolerance: Float32      # [0.05..0.95]: higher survives deeper canopy shade
    var moisture_affinity: Float32    # [0.0..1.0]: preferred soil moisture
    var max_age_years: Float32
    var trunk_height_m: Float32
    var crown_radius_m: Float32
    var crown_height_m: Float32
    var phototropism: Float32
    var tip_radius_m: Float32
    var bark_color: Vec3
    var leaf_inner_color: Vec3
    var leaf_outer_color: Vec3

    def __init__(
        out self,
        species_id: Int = 0,
        name: String = "temperate_oak",
        biome: String = "temperate",
        succession_role: Int = 0,
        foliage_style: Int = SPECIES_FOLIAGE_BROADLEAF,
        shade_tolerance: Float32 = Float32(0.72),
        moisture_affinity: Float32 = Float32(0.55),
        max_age_years: Float32 = Float32(120.0),
        trunk_height_m: Float32 = Float32(2.4),
        crown_radius_m: Float32 = Float32(3.2),
        crown_height_m: Float32 = Float32(4.0),
        phototropism: Float32 = Float32(0.28),
        tip_radius_m: Float32 = Float32(0.028),
        bark_color: Vec3 = Vec3(0.30, 0.22, 0.16),
        leaf_inner_color: Vec3 = Vec3(0.14, 0.30, 0.12),
        leaf_outer_color: Vec3 = Vec3(0.32, 0.56, 0.20),
    ):
        self.species_id = species_id
        self.name = name
        self.biome = biome
        self.succession_role = succession_role
        self.foliage_style = foliage_style
        self.shade_tolerance = _clamp(shade_tolerance, Float32(0.05), Float32(0.95))
        self.moisture_affinity = _clamp(moisture_affinity, Float32(0.0), Float32(1.0))
        self.max_age_years = max(Float32(10.0), max_age_years)
        self.trunk_height_m = max(Float32(0.3), trunk_height_m)
        self.crown_radius_m = max(Float32(0.35), crown_radius_m)
        self.crown_height_m = max(Float32(0.4), crown_height_m)
        self.phototropism = _clamp(phototropism, Float32(0.05), Float32(0.95))
        self.tip_radius_m = max(Float32(0.012), tip_radius_m)
        self.bark_color = bark_color
        self.leaf_inner_color = leaf_inner_color
        self.leaf_outer_color = leaf_outer_color

    def crown_radius_at_age(self, age_years: Float32, light_exposure: Float32 = Float32(1.0)) -> Float32:
        """Allometric crown radius as a function of tree age and canopy light availability."""
        var mat = _clamp(age_years / max(Float32(10.0), self.max_age_years), Float32(0.08), Float32(1.15))
        var light_mod = Float32(0.55) + Float32(0.45) * _clamp(light_exposure, Float32(0.05), Float32(1.0))
        return self.crown_radius_m * sqrt(mat) * light_mod

    def to_tree_config(
        self,
        age_years: Float32,
        root_pos: Vec3 = Vec3(),
        seed: UInt32 = 42,
        light_exposure: Float32 = Float32(1.0),
    ) -> BotanyTreeConfig:
        """Builds a `BotanyTreeConfig` scaled by `age_years` and canopy `light_exposure`."""
        var age_norm = _clamp(age_years / max(Float32(10.0), self.max_age_years), Float32(0.05), Float32(1.0))
        var light = _clamp(light_exposure, Float32(0.1), Float32(1.0))
        var cfg = BotanyTreeConfig(age_norm * Float32(100.0), seed)
        cfg.root_pos = root_pos
        # Shade-stressed trees stretch taller (etiolation) with narrower crowns
        var etiolation = Float32(1.0) + (Float32(1.0) - light) * Float32(0.35)
        cfg.trunk_height_m = self.trunk_height_m * (Float32(0.4) + Float32(0.6) * age_norm) * etiolation
        cfg.crown_radius_m = self.crown_radius_at_age(age_years, light)
        cfg.crown_height_m = self.crown_height_m * (Float32(0.4) + Float32(0.6) * age_norm)
        cfg.phototropism = _clamp(self.phototropism + (Float32(1.0) - light) * Float32(0.25), Float32(0.1), Float32(0.95))
        cfg.tip_radius_m = self.tip_radius_m
        return cfg


def species_profile_for_biome_role(biome_name: String, species_role: Int) -> BotanySpeciesProfile:
    """Maps `(biome_name, species_role)` across all 8 biomes to a tuned `BotanySpeciesProfile`.

    Roles: `0 = climax`, `1 = riparian`, `2 = pioneer`, `3 = understory`.
    """
    var role = max(0, min(3, species_role))
    var biome_idx = 0
    if biome_name == "boreal":
        biome_idx = 1
    elif biome_name == "rainforest":
        biome_idx = 2
    elif biome_name == "savanna":
        biome_idx = 3
    elif biome_name == "desert":
        biome_idx = 4
    elif biome_name == "tundra":
        biome_idx = 5
    elif biome_name == "mediterranean":
        biome_idx = 6
    elif biome_name == "alpine":
        biome_idx = 7
    var sid = biome_idx * 4 + role

    if biome_name == "boreal":
        if role == 0:
            return BotanySpeciesProfile(sid, "boreal_spruce", "boreal", role, SPECIES_FOLIAGE_CONIFER, 0.78, 0.55, 140.0, 2.8, 2.1, 5.4, 0.52, 0.024, Vec3(0.28, 0.20, 0.15), Vec3(0.09, 0.22, 0.12), Vec3(0.18, 0.38, 0.20))
        elif role == 1:
            return BotanySpeciesProfile(sid, "boreal_alder", "boreal", role, SPECIES_FOLIAGE_BROADLEAF, 0.50, 0.88, 70.0, 1.8, 2.2, 3.0, 0.30, 0.022, Vec3(0.35, 0.29, 0.24), Vec3(0.16, 0.34, 0.14), Vec3(0.32, 0.52, 0.22))
        elif role == 2:
            return BotanySpeciesProfile(sid, "boreal_birch", "boreal", role, SPECIES_FOLIAGE_BROADLEAF, 0.22, 0.45, 65.0, 2.6, 1.9, 3.6, 0.40, 0.020, Vec3(0.76, 0.74, 0.70), Vec3(0.24, 0.42, 0.16), Vec3(0.54, 0.68, 0.24))
        return BotanySpeciesProfile(sid, "boreal_bilberry", "boreal", role, SPECIES_FOLIAGE_SHRUB, 0.88, 0.62, 25.0, 0.35, 0.75, 0.65, 0.18, 0.014, Vec3(0.26, 0.20, 0.14), Vec3(0.12, 0.26, 0.14), Vec3(0.26, 0.44, 0.20))

    if biome_name == "rainforest":
        if role == 0:
            return BotanySpeciesProfile(sid, "rainforest_kapok", "rainforest", role, SPECIES_FOLIAGE_BROADLEAF, 0.82, 0.82, 180.0, 4.4, 4.6, 5.2, 0.34, 0.032, Vec3(0.32, 0.26, 0.20), Vec3(0.08, 0.26, 0.10), Vec3(0.20, 0.48, 0.16))
        elif role == 1:
            return BotanySpeciesProfile(sid, "rainforest_palm", "rainforest", role, SPECIES_FOLIAGE_PALM, 0.60, 0.94, 90.0, 3.8, 2.8, 2.4, 0.45, 0.028, Vec3(0.40, 0.32, 0.22), Vec3(0.12, 0.34, 0.12), Vec3(0.28, 0.56, 0.18))
        elif role == 2:
            return BotanySpeciesProfile(sid, "rainforest_cecropia", "rainforest", role, SPECIES_FOLIAGE_BROADLEAF, 0.18, 0.75, 50.0, 3.2, 2.6, 3.4, 0.42, 0.025, Vec3(0.42, 0.36, 0.28), Vec3(0.18, 0.40, 0.14), Vec3(0.38, 0.62, 0.22))
        return BotanySpeciesProfile(sid, "rainforest_treefern", "rainforest", role, SPECIES_FOLIAGE_SHRUB, 0.94, 0.90, 35.0, 0.65, 1.35, 1.1, 0.16, 0.016, Vec3(0.24, 0.18, 0.12), Vec3(0.10, 0.32, 0.11), Vec3(0.24, 0.54, 0.18))

    if biome_name == "savanna":
        if role == 0:
            return BotanySpeciesProfile(sid, "savanna_acacia", "savanna", role, SPECIES_FOLIAGE_BROADLEAF, 0.48, 0.30, 110.0, 2.8, 4.2, 2.1, 0.22, 0.026, Vec3(0.34, 0.26, 0.18), Vec3(0.24, 0.34, 0.14), Vec3(0.46, 0.54, 0.20))
        elif role == 1:
            return BotanySpeciesProfile(sid, "savanna_fig", "savanna", role, SPECIES_FOLIAGE_BROADLEAF, 0.64, 0.78, 130.0, 2.4, 3.8, 3.4, 0.25, 0.028, Vec3(0.38, 0.31, 0.23), Vec3(0.16, 0.34, 0.12), Vec3(0.34, 0.54, 0.18))
        elif role == 2:
            return BotanySpeciesProfile(sid, "savanna_baobab_sapling", "savanna", role, SPECIES_FOLIAGE_BROADLEAF, 0.18, 0.22, 95.0, 2.5, 2.6, 2.6, 0.30, 0.032, Vec3(0.46, 0.38, 0.30), Vec3(0.26, 0.38, 0.16), Vec3(0.48, 0.58, 0.22))
        return BotanySpeciesProfile(sid, "savanna_thornbush", "savanna", role, SPECIES_FOLIAGE_SHRUB, 0.65, 0.25, 30.0, 0.45, 1.15, 0.9, 0.18, 0.015, Vec3(0.38, 0.30, 0.20), Vec3(0.30, 0.36, 0.16), Vec3(0.52, 0.54, 0.22))

    if biome_name == "desert":
        if role == 0:
            return BotanySpeciesProfile(sid, "desert_joshua", "desert", role, SPECIES_FOLIAGE_PALM, 0.35, 0.12, 100.0, 2.0, 1.6, 2.4, 0.38, 0.028, Vec3(0.44, 0.36, 0.26), Vec3(0.24, 0.34, 0.18), Vec3(0.44, 0.52, 0.26))
        elif role == 1:
            return BotanySpeciesProfile(sid, "desert_date_palm", "desert", role, SPECIES_FOLIAGE_PALM, 0.45, 0.85, 95.0, 3.6, 2.5, 2.0, 0.44, 0.026, Vec3(0.46, 0.36, 0.24), Vec3(0.18, 0.36, 0.14), Vec3(0.36, 0.54, 0.20))
        elif role == 2:
            return BotanySpeciesProfile(sid, "desert_mesquite", "desert", role, SPECIES_FOLIAGE_SHRUB, 0.15, 0.18, 60.0, 1.1, 2.0, 1.6, 0.24, 0.020, Vec3(0.40, 0.32, 0.22), Vec3(0.28, 0.38, 0.18), Vec3(0.48, 0.56, 0.24))
        return BotanySpeciesProfile(sid, "desert_creosote", "desert", role, SPECIES_FOLIAGE_SHRUB, 0.55, 0.10, 40.0, 0.35, 0.9, 0.75, 0.20, 0.014, Vec3(0.42, 0.34, 0.24), Vec3(0.26, 0.34, 0.16), Vec3(0.44, 0.50, 0.22))

    if biome_name == "tundra":
        if role == 0:
            return BotanySpeciesProfile(sid, "tundra_larch", "tundra", role, SPECIES_FOLIAGE_CONIFER, 0.58, 0.50, 110.0, 1.4, 1.4, 2.6, 0.40, 0.020, Vec3(0.32, 0.26, 0.20), Vec3(0.22, 0.32, 0.14), Vec3(0.48, 0.52, 0.20))
        elif role == 1:
            return BotanySpeciesProfile(sid, "tundra_dwarf_willow", "tundra", role, SPECIES_FOLIAGE_SHRUB, 0.45, 0.82, 45.0, 0.65, 1.1, 1.0, 0.22, 0.015, Vec3(0.36, 0.30, 0.24), Vec3(0.20, 0.34, 0.18), Vec3(0.38, 0.52, 0.26))
        elif role == 2:
            return BotanySpeciesProfile(sid, "tundra_dwarf_birch", "tundra", role, SPECIES_FOLIAGE_SHRUB, 0.22, 0.42, 40.0, 0.55, 0.95, 0.95, 0.25, 0.014, Vec3(0.48, 0.42, 0.36), Vec3(0.28, 0.38, 0.16), Vec3(0.56, 0.52, 0.20))
        return BotanySpeciesProfile(sid, "tundra_crowberry", "tundra", role, SPECIES_FOLIAGE_SHRUB, 0.80, 0.55, 30.0, 0.25, 0.65, 0.45, 0.15, 0.012, Vec3(0.30, 0.24, 0.18), Vec3(0.18, 0.28, 0.14), Vec3(0.34, 0.42, 0.18))

    if biome_name == "mediterranean":
        if role == 0:
            return BotanySpeciesProfile(sid, "med_holm_oak", "mediterranean", role, SPECIES_FOLIAGE_BROADLEAF, 0.68, 0.38, 135.0, 2.0, 3.2, 3.1, 0.26, 0.026, Vec3(0.34, 0.28, 0.22), Vec3(0.16, 0.28, 0.14), Vec3(0.32, 0.44, 0.22))
        elif role == 1:
            return BotanySpeciesProfile(sid, "med_plane_tree", "mediterranean", role, SPECIES_FOLIAGE_BROADLEAF, 0.55, 0.80, 120.0, 2.6, 3.4, 3.6, 0.30, 0.028, Vec3(0.52, 0.48, 0.40), Vec3(0.18, 0.36, 0.14), Vec3(0.38, 0.58, 0.22))
        elif role == 2:
            return BotanySpeciesProfile(sid, "med_cypress", "mediterranean", role, SPECIES_FOLIAGE_CONIFER, 0.24, 0.30, 90.0, 2.2, 1.2, 4.8, 0.62, 0.022, Vec3(0.36, 0.28, 0.20), Vec3(0.12, 0.26, 0.12), Vec3(0.24, 0.40, 0.18))
        return BotanySpeciesProfile(sid, "med_rosemary_maquis", "mediterranean", role, SPECIES_FOLIAGE_SHRUB, 0.72, 0.32, 30.0, 0.4, 0.95, 0.85, 0.20, 0.014, Vec3(0.36, 0.30, 0.24), Vec3(0.20, 0.32, 0.18), Vec3(0.38, 0.48, 0.28))

    if biome_name == "alpine":
        if role == 0:
            return BotanySpeciesProfile(sid, "alpine_stone_pine", "alpine", role, SPECIES_FOLIAGE_CONIFER, 0.70, 0.45, 160.0, 2.2, 2.0, 4.4, 0.46, 0.024, Vec3(0.30, 0.22, 0.16), Vec3(0.10, 0.24, 0.14), Vec3(0.22, 0.40, 0.22))
        elif role == 1:
            return BotanySpeciesProfile(sid, "alpine_willow", "alpine", role, SPECIES_FOLIAGE_BROADLEAF, 0.48, 0.82, 75.0, 1.5, 2.0, 2.4, 0.28, 0.020, Vec3(0.38, 0.32, 0.24), Vec3(0.18, 0.36, 0.16), Vec3(0.36, 0.54, 0.24))
        elif role == 2:
            return BotanySpeciesProfile(sid, "alpine_larch", "alpine", role, SPECIES_FOLIAGE_CONIFER, 0.20, 0.40, 100.0, 2.4, 1.8, 4.0, 0.48, 0.022, Vec3(0.34, 0.25, 0.18), Vec3(0.24, 0.36, 0.14), Vec3(0.56, 0.62, 0.20))
        return BotanySpeciesProfile(sid, "alpine_rhododendron", "alpine", role, SPECIES_FOLIAGE_SHRUB, 0.82, 0.58, 35.0, 0.4, 0.9, 0.8, 0.18, 0.015, Vec3(0.30, 0.24, 0.18), Vec3(0.14, 0.28, 0.14), Vec3(0.32, 0.46, 0.22))

    # Default: temperate
    if role == 0:
        return BotanySpeciesProfile(sid, "temperate_oak", "temperate", role, SPECIES_FOLIAGE_BROADLEAF, 0.76, 0.58, 150.0, 2.4, 3.4, 4.0, 0.28, 0.028, Vec3(0.28, 0.20, 0.14), Vec3(0.13, 0.30, 0.11), Vec3(0.32, 0.56, 0.19))
    elif role == 1:
        return BotanySpeciesProfile(sid, "temperate_willow", "temperate", role, SPECIES_FOLIAGE_BROADLEAF, 0.55, 0.90, 95.0, 2.1, 3.6, 3.5, 0.22, 0.024, Vec3(0.34, 0.28, 0.20), Vec3(0.18, 0.38, 0.14), Vec3(0.38, 0.62, 0.22))
    elif role == 2:
        return BotanySpeciesProfile(sid, "temperate_aspen", "temperate", role, SPECIES_FOLIAGE_BROADLEAF, 0.18, 0.50, 75.0, 2.9, 2.2, 4.2, 0.42, 0.022, Vec3(0.68, 0.66, 0.60), Vec3(0.22, 0.42, 0.14), Vec3(0.52, 0.70, 0.22))
    return BotanySpeciesProfile(sid, "temperate_fern_hazel", "temperate", role, SPECIES_FOLIAGE_SHRUB, 0.92, 0.68, 30.0, 0.45, 1.1, 1.0, 0.16, 0.015, Vec3(0.26, 0.20, 0.14), Vec3(0.12, 0.32, 0.12), Vec3(0.28, 0.52, 0.18))


def generate_species_tree(
    profile: BotanySpeciesProfile,
    age_years: Float32 = Float32(45.0),
    root_pos: Vec3 = Vec3(),
    seed: UInt32 = 42,
    obstacle: SdfGraph = SdfGraph(),
    sun_dir: Vec3 = Vec3(0.25, 0.94, 0.22),
    light_exposure: Float32 = Float32(1.0),
) -> BotanyMeshOutput:
    """Synthesizes a light-attenuated, age-driven 3D space-colonization tree from a `BotanySpeciesProfile`."""
    var cfg = profile.to_tree_config(age_years, root_pos, seed, light_exposure)
    var res = generate_living_tree(cfg, obstacle, sun_dir)
    # Tint bark vertex colors to match species bark profile
    var br = UInt8(max(0, min(255, Int(_clamp(profile.bark_color.x, Float32(0.0), Float32(1.0)) * Float32(255.0)))))
    var bg = UInt8(max(0, min(255, Int(_clamp(profile.bark_color.y, Float32(0.0), Float32(1.0)) * Float32(255.0)))))
    var bb = UInt8(max(0, min(255, Int(_clamp(profile.bark_color.z, Float32(0.0), Float32(1.0)) * Float32(255.0)))))
    var vc = len(res.mesh.colors) // 4
    for i in range(vc):
        res.mesh.colors[i * 4] = br
        res.mesh.colors[i * 4 + 1] = bg
        res.mesh.colors[i * 4 + 2] = bb
    return res^

