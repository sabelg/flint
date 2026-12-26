"""Flint v5 Bet C (Part 2) Living Worlds Test Suite (`test_flint_v5_living_worlds.mojo`).

Verifies:
  1. `flint.procedural.sdf`: analytic primitives, CSG ops, domain modifiers, central-difference
     normals, sharp-feature-preserving QEF Manifold Dual Contouring (watertight manifold check,
     sharp box corners, sphere radial accuracy, boolean subtraction, smooth union), QEM LOD
     decimation, and bounding-hull helpers.
  2. `flint.procedural.biome_scatter`: deterministic multi-layer biome PCG graph with altitude,
     slope, aspect, curvature, moisture/noise masks, exclusion zones, Poisson spacing, and
     multi-tier parent-child ecological clustering (canopy -> ferns -> moss/pebbles).
  3. `flint.procedural.weathering`: position-welded mean curvature, convex edge wear, concave
     cavity/AO, upward slope & rain streaks, ground dampness, normalized PBR weights, and
     UV-free RGBA mask & vertex-color baking.
  4. `flint.render.aaa_foliage_field`: toroidal GPU grass field indirect draw generation (500K
     capacity), coherent wind + analytic previous-frame motion vectors, dynamic trample stamps,
     `ShaderDsl` SPIR-V compute & VisBuffer vertex shaders, and clustered RNM normal-blended decals.
"""
from std.collections import Dict, List
from std.math import abs, isfinite, max, min, sqrt
from std.testing import assert_equal, assert_true
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_cos, det_sin
from flint.core.math import Quat, Vec2, Vec3
from flint.procedural.biome_scatter import (
    BiomeExclusionZone,
    BiomeLayerRule,
    BiomeScatterGraph,
)
from flint.procedural.model_recipe import parse_model_recipe
from flint.procedural.sdf import (
    SdfDcConfig,
    SdfGraph,
    build_sdf_lod_chain,
    compute_sdf_bounding_hull,
    contour_sdf,
    decimate_sdf_mesh,
    decompose_sdf_convex_hulls,
    mesh_sdf,
)
from flint.procedural.shapes import box as shape_box, grid as shape_grid, heightfield as shape_heightfield
from flint.procedural.weathering import (
    WeatheringConfig,
    WeatheringPalette,
    analyze_mesh_weathering,
    bake_weathering_masks,
    bake_weathering_vertex_colors,
    compute_vertex_mean_curvature,
)
from flint.render.aaa_foliage_field import (
    DECAL_BLEND_EMISSIVE,
    DECAL_NORMAL_BLEND_WORDS,
    FOLIAGE_INDIRECT_CMD_WORDS,
    FOLIAGE_INSTANCE_WORDS,
    FOLIAGE_LOD0_INDICES,
    FOLIAGE_LOD1_INDICES,
    FOLIAGE_MAX_BLADES,
    DecalNormalBlendDesc,
    FoliageFieldConfig,
    FoliageFieldSystem,
    FoliageInstanceGpu,
    TrampleStamp,
    WindFieldState,
    build_decal_cluster_table,
    build_lod0_blade_indices,
    build_lod1_blade_indices,
    eval_blade_motion_vector,
    eval_blade_wind_offset,
    foliage_cull_indirect_compute_shader,
    foliage_forward_fragment_shader,
    foliage_forward_vertex_shader,
    eval_rnm_normal_blend,
)
from flint.render.material_graph import DECAL_BLEND_NORMAL


# ============================================================================
# Helpers
# ============================================================================

def _assert_watertight_manifold(mesh: NativeMesh) raises:
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    assert_true(vc >= 4)
    assert_true(tc >= 4)
    assert_equal(len(mesh.normals), vc * 3)

    for i in range(vc):
        var px = mesh.positions[i * 3]
        var py = mesh.positions[i * 3 + 1]
        var pz = mesh.positions[i * 3 + 2]
        assert_true(isfinite(px) and isfinite(py) and isfinite(pz))
        var nx = mesh.normals[i * 3]
        var ny = mesh.normals[i * 3 + 1]
        var nz = mesh.normals[i * 3 + 2]
        assert_true(isfinite(nx) and isfinite(ny) and isfinite(nz))
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        assert_true(abs(nlen - Float32(1.0)) < Float32(1e-3))

    var undirected = Dict[Int, Int]()
    var directed = Dict[Int, Int]()
    for t in range(tc):
        var a = mesh.indices[t * 3]
        var b = mesh.indices[t * 3 + 1]
        var c = mesh.indices[t * 3 + 2]
        assert_true(a >= 0 and a < vc)
        assert_true(b >= 0 and b < vc)
        assert_true(c >= 0 and c < vc)
        assert_true(a != b and b != c and c != a)

        var e0_a: List[Int] = [a, b, c]
        var e0_b: List[Int] = [b, c, a]
        for k in range(3):
            var u = e0_a[k]
            var v = e0_b[k]
            var ukey = min(u, v) * vc + max(u, v)
            var dkey = u * vc + v
            undirected[ukey] = undirected.get(ukey, 0) + 1
            directed[dkey] = directed.get(dkey, 0) + 1

    # Watertight closed 2-manifold: every undirected edge has exactly 2 incident faces,
    # and every directed half-edge (u->v) appears once and has opposite (v->u) once.
    for ek in undirected.keys():
        assert_equal(undirected[ek], 2)
    for dk in directed.keys():
        assert_equal(directed[dk], 1)
        var u = dk // vc
        var v = dk % vc
        assert_equal(directed.get(v * vc + u, 0), 1)


def _assert_valid_spirv(words: List[UInt32]) raises:
    assert_true(len(words) >= 24)
    assert_equal(words[0], UInt32(0x07230203))  # SPIR-V magic
    var bound = words[3]
    assert_true(bound > UInt32(4))
    assert_equal(words[4], UInt32(0))  # schema == 0
    # Walk instruction stream to verify exact word-count framing
    var pc = 5
    while pc < len(words):
        var w = words[pc]
        var wc = Int(w >> UInt32(16))
        assert_true(wc >= 1)
        assert_true(pc + wc <= len(words))
        pc += wc
    assert_equal(pc, len(words))


# ============================================================================
# 1. SDF Primitives, CSG, Modifiers & QEF Dual Contouring Tests
# ============================================================================

def test_sdf_primitives_csg_and_modifiers() raises:
    var g = SdfGraph()
    var sph = g.sphere(1.0)
    assert_true(abs(g.eval_node(sph, Vec3(0.0, 0.0, 0.0)) + Float32(1.0)) < Float32(1e-5))
    assert_true(abs(g.eval_node(sph, Vec3(1.0, 0.0, 0.0))) < Float32(1e-5))
    assert_true(abs(g.eval_node(sph, Vec3(0.0, 2.5, 0.0)) - Float32(1.5)) < Float32(1e-5))

    var bx = g.box(Vec3(1.0, 2.0, 0.5))
    assert_true(g.eval_node(bx, Vec3(0.0, 0.0, 0.0)) < Float32(0.0))
    assert_true(abs(g.eval_node(bx, Vec3(1.0, 0.0, 0.0))) < Float32(1e-5))
    assert_true(abs(g.eval_node(bx, Vec3(2.0, 0.0, 0.0)) - Float32(1.0)) < Float32(1e-5))

    var rbx = g.round_box(Vec3(1.0, 1.0, 1.0), radius=0.2)
    assert_true(g.eval_node(rbx, Vec3(0.0, 0.0, 0.0)) < Float32(0.0))
    assert_true(g.eval_node(rbx, Vec3(1.0, 1.0, 1.0)) > Float32(0.0))  # rounded corner trims sharp corner

    var cap = g.capsule(Vec3(0.0, -1.0, 0.0), Vec3(0.0, 1.0, 0.0), radius=0.5)
    assert_true(abs(g.eval_node(cap, Vec3(0.5, 0.0, 0.0))) < Float32(1e-5))
    assert_true(abs(g.eval_node(cap, Vec3(0.0, 1.5, 0.0))) < Float32(1e-5))

    var cyl = g.cylinder(radius=0.5, half_height=1.0)
    assert_true(abs(g.eval_node(cyl, Vec3(0.5, 0.0, 0.0))) < Float32(1e-5))
    assert_true(abs(g.eval_node(cyl, Vec3(0.0, 1.0, 0.0))) < Float32(1e-5))

    var tor = g.torus(major_radius=1.0, minor_radius=0.25)
    assert_true(abs(g.eval_node(tor, Vec3(1.0, 0.0, 0.0)) + Float32(0.25)) < Float32(1e-5))
    assert_true(abs(g.eval_node(tor, Vec3(1.25, 0.0, 0.0))) < Float32(1e-5))

    var cn = g.cone(radius=1.0, height=2.0)
    assert_true(g.eval_node(cn, Vec3(0.0, 0.0, 0.0)) < Float32(0.0))
    assert_true(g.eval_node(cn, Vec3(0.0, 1.2, 0.0)) > Float32(0.0))
    assert_true(g.eval_node(cn, Vec3(0.0, -1.2, 0.0)) > Float32(0.0))

    var pl = g.plane(Vec3(0.0, 1.0, 0.0), offset=0.0)
    assert_true(abs(g.eval_node(pl, Vec3(3.0, 2.0, -1.0)) - Float32(2.0)) < Float32(1e-5))

    # CSG ops
    var s_a = g.sphere(1.0, Vec3(-0.5, 0.0, 0.0))
    var s_b = g.sphere(1.0, Vec3(0.5, 0.0, 0.0))
    var u = g.union(s_a, s_b)
    var su = g.smooth_union(s_a, s_b, 0.4)
    var sub = g.subtract(s_a, s_b)
    var inter = g.intersect(s_a, s_b)
    var ssub = g.smooth_subtract(s_a, s_b, 0.2)
    var sinter = g.smooth_intersect(s_a, s_b, 0.2)

    # Smooth union blends below crisp union in seam region
    var seam_pt = Vec3(0.0, 0.9, 0.0)
    assert_true(g.eval_node(su, seam_pt) < g.eval_node(u, seam_pt))
    assert_true(g.eval_node(sub, Vec3(-0.8, 0.0, 0.0)) < Float32(0.0))
    assert_true(g.eval_node(sub, Vec3(0.4, 0.0, 0.0)) > Float32(0.0))
    assert_true(g.eval_node(inter, Vec3(0.0, 0.0, 0.0)) < Float32(0.0))
    assert_true(g.eval_node(inter, Vec3(-0.8, 0.0, 0.0)) > Float32(0.0))
    assert_true(isfinite(g.eval_node(ssub, Vec3(0.0, 0.0, 0.0))))
    assert_true(isfinite(g.eval_node(sinter, Vec3(0.0, 0.0, 0.0))))

    # Domain modifiers
    var tr = g.translate(sph, Vec3(3.0, 0.0, 0.0))
    assert_true(abs(g.eval_node(tr, Vec3(3.0, 0.0, 0.0)) + Float32(1.0)) < Float32(1e-5))

    var rot = g.rotate(bx, Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), PI * Float32(0.5)))
    assert_true(abs(g.eval_node(rot, Vec3(2.0, 0.0, 0.0))) < Float32(1e-4))  # Y=2 rotated onto X=2

    var sc = g.scale(sph, 2.0)
    assert_true(abs(g.eval_node(sc, Vec3(2.0, 0.0, 0.0))) < Float32(1e-5))

    var mir = g.mirror(tr, mirror_x=True)
    assert_true(abs(g.eval_node(mir, Vec3(-3.0, 0.0, 0.0)) + Float32(1.0)) < Float32(1e-5))

    var rep = g.repeat(sph, Vec3(4.0, 0.0, 0.0), Vec3(2.0, -1.0, -1.0))
    assert_true(abs(g.eval_node(rep, Vec3(8.0, 0.0, 0.0)) + Float32(1.0)) < Float32(1e-5))

    var sh = g.shell(sph, 0.1)
    assert_true(g.eval_node(sh, Vec3(0.0, 0.0, 0.0)) > Float32(0.5))   # hollow center
    assert_true(g.eval_node(sh, Vec3(1.0, 0.0, 0.0)) < Float32(0.0))   # inside shell wall

    var tw = g.twist(bx, 0.5)
    var bd = g.bend(bx, 0.25)
    var disp = g.fbm_displace(sph, amplitude=0.15, frequency=2.0, octaves=3, seed=99)
    assert_true(isfinite(g.eval_node(tw, Vec3(0.5, 0.5, 0.5))))
    assert_true(isfinite(g.eval_node(bd, Vec3(0.5, 0.5, 0.5))))
    assert_true(isfinite(g.eval_node(disp, Vec3(1.0, 0.0, 0.0))))

    # Central-difference analytic normals
    g.set_root(sph)
    var n_sph = g.normal(Vec3(0.0, 1.0, 0.0))
    assert_true(abs(n_sph.y - Float32(1.0)) < Float32(1e-3))
    assert_true(abs(n_sph.length() - Float32(1.0)) < Float32(1e-3))


def test_sdf_qef_dual_contouring_watertight_manifold() raises:
    # 1. Sharp Box: watertight manifold + QEF preserves crisp 90-deg edges/corners
    var g_box = SdfGraph()
    _ = g_box.box(Vec3(0.6, 0.6, 0.6))
    var cfg = SdfDcConfig.default(Vec3(-1.0, -1.0, -1.0), Vec3(1.0, 1.0, 1.0), resolution=16)
    var m_box = contour_sdf(g_box, cfg)
    _assert_watertight_manifold(m_box)

    var hull_box = compute_sdf_bounding_hull(m_box)
    # Signed volume of 1.2^3 box is 1.728
    assert_true(hull_box.signed_volume > Float32(1.55) and hull_box.signed_volume < Float32(1.90))
    # Verify QEF sharp corner placement near (+0.6, +0.6, +0.6)
    var min_corner_dist = Float32(1e9)
    var target_corner = Vec3(0.6, 0.6, 0.6)
    for i in range(m_box.vertex_count()):
        var p = Vec3(m_box.positions[i * 3], m_box.positions[i * 3 + 1], m_box.positions[i * 3 + 2])
        min_corner_dist = min(min_corner_dist, (p - target_corner).length())
    assert_true(min_corner_dist < Float32(0.04))

    # 2. Sphere: watertight manifold + radial accuracy
    var g_sph = SdfGraph()
    _ = g_sph.sphere(0.75)
    var m_sph = mesh_sdf(g_sph, Vec3(-1.1, -1.1, -1.1), Vec3(1.1, 1.1, 1.1), resolution=18)
    _assert_watertight_manifold(m_sph)
    var max_rad_err = Float32(0.0)
    for i in range(m_sph.vertex_count()):
        var p = Vec3(m_sph.positions[i * 3], m_sph.positions[i * 3 + 1], m_sph.positions[i * 3 + 2])
        max_rad_err = max(max_rad_err, abs(p.length() - Float32(0.75)))
    assert_true(max_rad_err < Float32(0.03))

    # 3. Sharp CSG Boolean Subtraction (Box - Sphere)
    var g_sub = SdfGraph()
    var b_id = g_sub.box(Vec3(0.65, 0.65, 0.65))
    var c_id = g_sub.sphere(0.55, Vec3(0.45, 0.45, 0.45))
    _ = g_sub.subtract(b_id, c_id)
    var m_sub = mesh_sdf(g_sub, Vec3(-1.0, -1.0, -1.0), Vec3(1.0, 1.0, 1.0), resolution=18)
    _assert_watertight_manifold(m_sub)
    var hull_sub = compute_sdf_bounding_hull(m_sub)
    var full_box_vol = Float32(1.3 * 1.3 * 1.3)
    assert_true(hull_sub.signed_volume > Float32(1.2) and hull_sub.signed_volume < full_box_vol - Float32(0.05))

    # 4. Smooth Union + Bit-Exact Determinism
    var g_su = SdfGraph()
    var sa = g_su.sphere(0.55, Vec3(-0.35, 0.0, 0.0), color=Vec3(0.9, 0.2, 0.2))
    var sb = g_su.sphere(0.55, Vec3(0.35, 0.0, 0.0), color=Vec3(0.2, 0.4, 0.9))
    _ = g_su.smooth_union(sa, sb, 0.22)
    var cfg_su = SdfDcConfig.default(Vec3(-1.2, -1.0, -1.0), Vec3(1.2, 1.0, 1.0), resolution=16)
    cfg_su.bake_node_colors = True
    var m_su1 = contour_sdf(g_su, cfg_su)
    var m_su2 = contour_sdf(g_su, cfg_su)
    _assert_watertight_manifold(m_su1)
    assert_equal(len(m_su1.colors), m_su1.vertex_count() * 4)
    assert_equal(len(m_su1.positions), len(m_su2.positions))
    assert_equal(len(m_su1.indices), len(m_su2.indices))
    for i in range(len(m_su1.positions)):
        assert_equal(m_su1.positions[i], m_su2.positions[i])

    # 5. Torus (genus-1 watertight manifold with hole) + FBM-displaced rock
    var g_tor = SdfGraph()
    _ = g_tor.torus(major_radius=0.65, minor_radius=0.25)
    var m_tor = mesh_sdf(g_tor, Vec3(-1.1, -0.6, -1.1), Vec3(1.1, 0.6, 1.1), resolution=20)
    _assert_watertight_manifold(m_tor)
    var hull_tor = compute_sdf_bounding_hull(m_tor)
    # Exact torus volume = 2 * pi^2 * R * r^2 = 2 * 9.8696 * 0.65 * 0.0625 ~ 0.802
    assert_true(hull_tor.signed_volume > Float32(0.68) and hull_tor.signed_volume < Float32(0.92))

    # 6. Deterministic LOD Decimation & Convex Bounding Hulls
    var lods = build_sdf_lod_chain(m_sph, [Float32(0.5), Float32(0.25)])
    assert_equal(len(lods), 3)
    assert_true(lods[1].triangle_count() < lods[0].triangle_count())
    assert_true(lods[2].triangle_count() <= lods[1].triangle_count())
    var dec = decimate_sdf_mesh(m_box, m_box.triangle_count() // 2)
    assert_true(dec.triangle_count() < m_box.triangle_count())
    assert_true(len(hull_box.support_points) >= 8)
    var vhacd = decompose_sdf_convex_hulls(m_sub, max_hulls=4, voxel_res=10)
    assert_true(len(vhacd.children) >= 1)


# ============================================================================
# 2. Hierarchical Biome Scatter Tests
# ============================================================================

def _terrain_height_fn(x: Float32, z: Float32) -> Float32:
    # Smooth alpine hill centered at (0, 0) peaking near y=9.5m, sloping down to y=0m edges
    var r2 = x * x + z * z
    var hill = Float32(9.5) / (Float32(1.0) + r2 * Float32(0.008))
    var wave = det_sin(x * Float32(0.18)) * det_cos(z * Float32(0.18)) * Float32(0.8)
    return hill + wave


def test_biome_scatter_masks_exclusions_and_hierarchy() raises:
    var terrain = shape_heightfield(Float32(40.0), Float32(40.0), 36, 36, _terrain_height_fn)

    var graph = BiomeScatterGraph(seed=7771)
    # Exclusion corridor (mountain road along X=0 from Z=-20 to Z=+20, half-width 2.5m)
    var road = BiomeExclusionZone.corridor_xz(Vec3(0.0, 0.0, -20.0), Vec3(0.0, 0.0, 20.0), half_width=2.5)
    var plaza = BiomeExclusionZone.disc_xz(Vec3(8.0, 0.0, 8.0), radius=3.0)
    var hut = BiomeExclusionZone.aabb(Vec3(-12.0, -5.0, -12.0), Vec3(-8.0, 20.0, -8.0))
    graph.add_exclusion(road)
    graph.add_exclusion(plaza)
    graph.add_exclusion(hut)

    # Layer 0: Canopy Pines (altitude 1.5..8.0, gentle-moderate slopes <= 32 deg)
    var pines = BiomeLayerRule.make("canopy_pines", species_id=1, target_count=32, exclusion_radius=2.2)
    pines.min_altitude = Float32(1.5)
    pines.max_altitude = Float32(8.0)
    pines.max_slope_deg = Float32(32.0)
    pines.canopy_radius = Float32(3.4)
    pines.blocks_other_layers = True
    var pine_layer = graph.add_layer(pines^)

    # Layer 1: Shaded Ferns (ecological children under Canopy Pines)
    var ferns = BiomeLayerRule.make("shaded_ferns", species_id=2, target_count=96, exclusion_radius=0.55)
    ferns.parent_layer_id = pine_layer
    ferns.require_parent_shade = True
    ferns.cluster_radius_min = Float32(0.8)
    ferns.cluster_radius_max = Float32(3.2)
    ferns.children_per_parent_min = 2
    ferns.children_per_parent_max = 4
    ferns.max_slope_deg = Float32(45.0)
    var fern_layer = graph.add_layer(ferns^)

    # Layer 2: Moss/Pebbles (ecological grandchildren clustering tightly around Ferns)
    var moss = BiomeLayerRule.make("moss_pebbles", species_id=3, target_count=120, exclusion_radius=0.18)
    moss.parent_layer_id = fern_layer
    moss.cluster_radius_min = Float32(0.18)
    moss.cluster_radius_max = Float32(0.85)
    moss.children_per_parent_min = 1
    moss.children_per_parent_max = 3
    var moss_layer = graph.add_layer(moss^)

    # Layer 3: North-facing wet alpine shrubs (aspect + moisture mask)
    var north_shrub = BiomeLayerRule.make("north_shrubs", species_id=4, target_count=24, exclusion_radius=0.8)
    north_shrub.min_altitude = Float32(2.0)
    north_shrub.max_altitude = Float32(9.0)
    north_shrub.min_slope_deg = Float32(6.0)
    north_shrub.max_slope_deg = Float32(40.0)
    north_shrub.use_aspect_mask = True
    north_shrub.preferred_aspect_deg = Float32(0.0)   # +Z facing
    north_shrub.aspect_tolerance_deg = Float32(65.0)
    north_shrub.moisture_min = Float32(0.45)
    var north_layer = graph.add_layer(north_shrub^)

    # Layer 4: Ridge Boulders (convex curvature mask: min_curvature > 0.01)
    var ridge_boulders = BiomeLayerRule.make("ridge_boulders", species_id=5, target_count=16, exclusion_radius=1.0)
    ridge_boulders.min_curvature = Float32(0.01)
    var ridge_layer = graph.add_layer(ridge_boulders^)

    var r1 = graph.evaluate(terrain)
    var r2 = graph.evaluate(terrain)

    # Bit-exact determinism across runs
    assert_equal(r1.total_count(), r2.total_count())
    assert_true(r1.layer_counts[pine_layer] >= 8)
    assert_true(r1.layer_counts[fern_layer] >= 12)
    assert_true(r1.layer_counts[moss_layer] >= 12)
    assert_true(r1.layer_counts[north_layer] >= 3)
    assert_true(r1.layer_counts[ridge_layer] >= 4)

    for i in range(r1.total_count()):
        assert_equal(r1.instances[i].pos.x, r2.instances[i].pos.x)
        assert_equal(r1.instances[i].pos.y, r2.instances[i].pos.y)
        assert_equal(r1.instances[i].pos.z, r2.instances[i].pos.z)
        assert_equal(r1.instances[i].species_id, r2.instances[i].species_id)
        assert_equal(r1.instances[i].parent_index, r2.instances[i].parent_index)

    # Verify Pine mask satisfaction, exclusion zones, and pairwise Poisson spacing
    var pine_insts = r1.instances_for_layer(pine_layer)
    var min_ny_pine = det_cos(Float32(32.0) * Float32(0.0174532925)) - Float32(1e-3)
    for i in range(len(pine_insts)):
        var p = pine_insts[i].pos
        assert_true(p.y >= Float32(1.5) and p.y <= Float32(8.0))
        assert_true(pine_insts[i].normal.y >= min_ny_pine)
        # Road corridor at X=0 half_width=2.5 + half exclusion pad
        assert_true(abs(p.x) >= Float32(2.49))
        # Plaza disc at (8, 8) radius=3.0
        var pdx = p.x - Float32(8.0)
        var pdz = p.z - Float32(8.0)
        assert_true(sqrt(pdx * pdx + pdz * pdz) >= Float32(2.99))
        for j in range(i + 1, len(pine_insts)):
            assert_true((p - pine_insts[j].pos).length() >= Float32(2.19))

    # Verify Parent-Child clustering (Ferns strictly within Pine canopy shade)
    var fern_insts = r1.instances_for_layer(fern_layer)
    for i in range(len(fern_insts)):
        var pidx = fern_insts[i].parent_index
        assert_true(pidx >= 0 and pidx < r1.total_count())
        assert_equal(r1.instances[pidx].layer_id, pine_layer)
        var d_xz = sqrt(
            (fern_insts[i].pos.x - r1.instances[pidx].pos.x) * (fern_insts[i].pos.x - r1.instances[pidx].pos.x)
            + (fern_insts[i].pos.z - r1.instances[pidx].pos.z) * (fern_insts[i].pos.z - r1.instances[pidx].pos.z)
        )
        assert_true(d_xz <= Float32(3.45))
        assert_true(d_xz >= Float32(0.75))

    # Verify Grandchild clustering (Moss strictly linked to Ferns)
    var moss_insts = r1.instances_for_layer(moss_layer)
    for i in range(len(moss_insts)):
        var pidx = moss_insts[i].parent_index
        assert_true(pidx >= 0 and pidx < r1.total_count())
        assert_equal(r1.instances[pidx].layer_id, fern_layer)

    # Verify North-Facing aspect mask (+Z component positive on all north_shrubs)
    var north_insts = r1.instances_for_layer(north_layer)
    for i in range(len(north_insts)):
        assert_true(north_insts[i].normal.z > Float32(0.0))

    # Verify Stage3D / GPU instancing adapters
    var mats = r1.to_instance_matrices(species_id=1)
    var placements = r1.to_scatter_placements(species_id=2)
    assert_equal(len(mats), len(pine_insts))
    assert_equal(len(placements), len(fern_insts))


# ============================================================================
# 3. Geometry-Aware Weathering & Curvature Mask Tests
# ============================================================================

def _build_concave_v_trough() -> NativeMesh:
    """Builds a 3-strip V-trough: center crease at y=0 (concave), raised outer rims at x=+-1, y=1."""
    var m = NativeMesh()
    # 6 vertices: 2 rows along Z (z=-1, z=+1) x 3 columns (left rim, center crease, right rim)
    var coords: List[Vec3] = [
        Vec3(-1.0, 1.0, -1.0),  # 0: left rim
        Vec3(0.0, 0.0, -1.0),   # 1: center concave crease
        Vec3(1.0, 1.0, -1.0),   # 2: right rim
        Vec3(-1.0, 1.0, 1.0),   # 3: left rim
        Vec3(0.0, 0.0, 1.0),    # 4: center concave crease
        Vec3(1.0, 1.0, 1.0),    # 5: right rim
    ]
    for i in range(len(coords)):
        m.positions.append(coords[i].x)
        m.positions.append(coords[i].y)
        m.positions.append(coords[i].z)
    # Upward CCW triangles facing +Y interior of trough
    var idxs: List[Int] = [0, 3, 4, 0, 4, 1, 1, 4, 5, 1, 5, 2]
    for i in range(len(idxs)):
        m.indices.append(idxs[i])
    return m^


def test_weathering_curvature_cavity_and_baking() raises:
    # 1. Flat horizontal plane: zero curvature, zero edge wear, zero cavity, high upward exposure
    var flat = shape_grid(w=Float32(4.0), d=Float32(4.0), nx=8, nz=8)
    var flat_cfg = WeatheringConfig.default(ground_y=-5.0)
    flat_cfg.noise_breakup = Float32(0.0)
    flat_cfg.rain_streak_strength = Float32(0.0)
    var flat_an = analyze_mesh_weathering(flat, flat_cfg)
    for i in range(flat.vertex_count()):
        assert_true(abs(flat_an.mean_curvature[i]) < Float32(1e-3))
        assert_true(flat_an.edge_wear[i] < Float32(0.02))
        assert_true(flat_an.cavity[i] < Float32(0.02))
        assert_true(flat_an.upward_exposure[i] > Float32(0.95))
        assert_true(flat_an.ambient_occlusion[i] > Float32(0.95))
        var w = flat_an.material_weights[i]
        var wsum = w.base_weight + w.edge_wear_weight + w.cavity_dirt_weight + w.moss_snow_weight
        assert_true(abs(wsum - Float32(1.0)) < Float32(1e-4))

    # 2. Split-vertex sharp box: position welding detects strong convex curvature & edge wear!
    var cube = shape_box(w=Float32(2.0), h=Float32(2.0), d=Float32(2.0))  # y in [-1, +1]
    var box_cfg = WeatheringConfig.default(ground_y=-1.0)
    box_cfg.noise_breakup = Float32(0.0)
    box_cfg.rain_streak_strength = Float32(0.0)
    var box_an = bake_weathering_masks(cube, box_cfg)
    assert_equal(len(cube.colors), cube.vertex_count() * 4)
    assert_equal(len(cube.ao), cube.vertex_count())

    var top_up_sum = Float32(0.0)
    var top_cnt = 0
    var bot_up_sum = Float32(0.0)
    var bot_cnt = 0
    var bot_damp_sum = Float32(0.0)
    var top_damp_sum = Float32(0.0)
    for i in range(cube.vertex_count()):
        assert_true(box_an.mean_curvature[i] > Float32(0.3))
        assert_true(box_an.edge_wear[i] > Float32(0.5))
        assert_true(cube.colors[i * 4 + 0] >= UInt8(128))  # R = edge wear
        var ny = cube.normals[i * 3 + 1]
        var py = cube.positions[i * 3 + 1]
        if ny > Float32(0.9):
            top_up_sum += box_an.upward_exposure[i]
            top_cnt += 1
        elif ny < Float32(-0.9):
            bot_up_sum += box_an.upward_exposure[i]
            bot_cnt += 1
        if py < Float32(0.0):
            bot_damp_sum += box_an.ground_damp[i]
        else:
            top_damp_sum += box_an.ground_damp[i]

    assert_true(top_cnt > 0 and bot_cnt > 0)
    assert_true(top_up_sum / Float32(top_cnt) > Float32(0.9))
    assert_true(bot_up_sum / Float32(bot_cnt) < Float32(0.05))
    assert_true(bot_damp_sum > top_damp_sum)

    # 3. Concave V-trough: center crease vertices have negative curvature, high cavity & lower AO!
    var trough = _build_concave_v_trough()
    var trough_curv = compute_vertex_mean_curvature(trough)
    assert_true(trough_curv[1] < Float32(-0.2))
    assert_true(trough_curv[4] < Float32(-0.2))
    var t_cfg = WeatheringConfig.default(ground_y=-5.0)
    t_cfg.noise_breakup = Float32(0.0)
    var t_an = analyze_mesh_weathering(trough, t_cfg)
    assert_true(t_an.cavity[1] > Float32(0.5))
    assert_true(t_an.cavity[1] > t_an.cavity[0])
    assert_true(t_an.ambient_occlusion[1] < t_an.ambient_occlusion[0])

    # 4. End-to-end SDF CSG (Box - Sphere) + Weathering: outer sharp corner has higher wear,
    #    carved concave bowl has higher cavity & lower AO!
    var g_carved = SdfGraph()
    var b_id = g_carved.box(Vec3(0.65, 0.65, 0.65))
    var c_id = g_carved.sphere(0.55, Vec3(0.45, 0.45, 0.45))
    _ = g_carved.subtract(b_id, c_id)
    var m_carved = mesh_sdf(g_carved, Vec3(-1.0, -1.0, -1.0), Vec3(1.0, 1.0, 1.0), resolution=18)
    var carved_cfg = WeatheringConfig.default(ground_y=-0.65)
    carved_cfg.noise_breakup = Float32(0.0)
    var carved_an = bake_weathering_masks(m_carved, carved_cfg)
    var bowl_cav_sum = Float32(0.0)
    var bowl_cnt = 0
    var corner_wear_sum = Float32(0.0)
    var corner_cnt = 0
    for i in range(m_carved.vertex_count()):
        var p = Vec3(m_carved.positions[i * 3], m_carved.positions[i * 3 + 1], m_carved.positions[i * 3 + 2])
        # Interior of carved spherical pocket (exclude sharp convex outer box rim at 0.65)
        if (
            (p - Vec3(0.45, 0.45, 0.45)).length() < Float32(0.60)
            and p.x > Float32(0.0) and p.x < Float32(0.55)
            and p.y > Float32(0.0) and p.y < Float32(0.55)
            and p.z > Float32(0.0) and p.z < Float32(0.55)
        ):
            bowl_cav_sum += carved_an.cavity[i]
            bowl_cnt += 1
        # Sharp outer opposite corner near (-0.65, -0.65, -0.65)
        if (p - Vec3(-0.65, -0.65, -0.65)).length() < Float32(0.20):
            corner_wear_sum += carved_an.edge_wear[i]
            corner_cnt += 1
    assert_true(bowl_cnt > 0 and corner_cnt > 0)
    assert_true(bowl_cav_sum / Float32(bowl_cnt) > Float32(0.25))
    assert_true(corner_wear_sum / Float32(corner_cnt) > Float32(0.45))

    # 5. Vertex-color baking determinism
    var cube2 = shape_box(w=Float32(2.0), h=Float32(2.0), d=Float32(2.0))
    var an2 = analyze_mesh_weathering(cube2, box_cfg)
    bake_weathering_vertex_colors(cube2, an2, WeatheringPalette.weathered_stone())
    assert_equal(len(cube2.colors), cube2.vertex_count() * 4)


# ============================================================================
# 4. GPU Living Landscapes (Foliage Field, Wind/Trampling, SPIR-V & Decals)
# ============================================================================

def test_foliage_field_indirect_wind_trample_and_decals() raises:
    assert_equal(FOLIAGE_MAX_BLADES, 500_000)
    assert_equal(len(build_lod0_blade_indices()), FOLIAGE_LOD0_INDICES)
    assert_equal(len(build_lod1_blade_indices()), FOLIAGE_LOD1_INDICES)

    var cfg = FoliageFieldConfig.default_meadow(max_blades=500_000)
    cfg.field_radius_m = Float32(14.0)
    cfg.cell_size_m = Float32(2.0)
    cfg.blades_per_cell = 24
    cfg.lod0_dist_m = Float32(7.0)
    cfg.lod1_dist_m = Float32(12.0)
    cfg.fade_end_m = Float32(14.0)

    var field = FoliageFieldSystem(cfg)
    var d1 = field.generate_and_cull(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), frustum_cos_limit=0.1)
    var d2 = field.generate_and_cull(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), frustum_cos_limit=0.1)

    # Determinism & indirect draw command integrity
    assert_true(d1.total_visible_blades > 200)
    assert_equal(d1.total_visible_blades, d2.total_visible_blades)
    assert_equal(Int(d1.lod0_cmd.index_count), FOLIAGE_LOD0_INDICES)
    assert_equal(Int(d1.lod1_cmd.index_count), FOLIAGE_LOD1_INDICES)
    assert_equal(Int(d1.lod0_cmd.instance_count), len(d1.lod0_instances))
    assert_equal(Int(d1.lod1_cmd.instance_count), len(d1.lod1_instances))
    assert_equal(Int(d1.lod1_cmd.first_instance), len(d1.lod0_instances))
    assert_equal(len(d1.lod0_instances) + len(d1.lod1_instances), d1.total_visible_blades)

    var inst_words = d1.pack_instance_words()
    var cmd_words = d1.pack_indirect_words()
    assert_equal(len(inst_words), d1.total_visible_blades * FOLIAGE_INSTANCE_WORDS)
    assert_equal(len(cmd_words), FOLIAGE_INDIRECT_CMD_WORDS * 2)

    # Pack/unpack roundtrip on FoliageInstanceGpu
    var sample_in = d1.lod0_instances[0]
    var sample_out = FoliageInstanceGpu.unpack_words(inst_words, 0)
    assert_equal(sample_in.pos.x, sample_out.pos.x)
    assert_equal(sample_in.pos.z, sample_out.pos.z)
    assert_equal(sample_in.height, sample_out.height)
    assert_equal(sample_in.packed_tint_flags, sample_out.packed_tint_flags)

    # Frustum culling excludes behind-camera clusters (comparing narrow forward cone vs full 360)
    var d_full = field.generate_and_cull(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), frustum_cos_limit=-1.0)
    assert_true(d1.total_visible_blades < d_full.total_visible_blades)

    # Toroidal stability: moving camera slightly produces identical blade coordinates in shared cell (0, 1)
    var d_shifted = field.generate_and_cull(Vec3(2.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), frustum_cos_limit=-1.0)
    var found_shared = False
    for ci in range(len(d_full.clusters)):
        if d_full.clusters[ci].cell_x == 1 and d_full.clusters[ci].cell_z == 1 and d_full.clusters[ci].lod_level == 0:
            for cj in range(len(d_shifted.clusters)):
                if d_shifted.clusters[cj].cell_x == 1 and d_shifted.clusters[cj].cell_z == 1 and d_shifted.clusters[cj].lod_level == 0:
                    assert_equal(d_full.clusters[ci].blade_count, d_shifted.clusters[cj].blade_count)
                    var off_a = d_full.clusters[ci].blade_offset
                    var off_b = d_shifted.clusters[cj].blade_offset
                    for k in range(d_full.clusters[ci].blade_count):
                        assert_equal(d_full.lod0_instances[off_a + k].pos.x, d_shifted.lod0_instances[off_b + k].pos.x)
                        assert_equal(d_full.lod0_instances[off_a + k].pos.z, d_shifted.lod0_instances[off_b + k].pos.z)
                    found_shared = True
    assert_true(found_shared)

    # High-density scale check (10K+ blades within 500K budget)
    var dense_cfg = FoliageFieldConfig.default_meadow(max_blades=FOLIAGE_MAX_BLADES)
    dense_cfg.field_radius_m = Float32(28.0)
    dense_cfg.cell_size_m = Float32(2.0)
    dense_cfg.blades_per_cell = 32
    var dense_field = FoliageFieldSystem(dense_cfg)
    var d_dense = dense_field.generate_and_cull(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), frustum_cos_limit=-1.0)
    assert_true(d_dense.total_visible_blades >= 10_000 and d_dense.total_visible_blades <= FOLIAGE_MAX_BLADES)

    # Coherent wind + analytic previous-frame motion vectors
    var blade_pos = Vec3(3.0, 0.0, 4.0)
    var empty_stamps = List[TrampleStamp]()
    var root_off = eval_blade_wind_offset(blade_pos, Float32(0.0), Float32(1.0), field.wind, Float32(1.0), empty_stamps)
    assert_equal(root_off.x, Float32(0.0))
    assert_equal(root_off.y, Float32(0.0))
    assert_equal(root_off.z, Float32(0.0))

    var tip_off_0 = eval_blade_wind_offset(blade_pos, Float32(1.0), Float32(1.0), field.wind, Float32(0.0), empty_stamps)
    assert_true(tip_off_0.length() > Float32(0.01))
    assert_true(tip_off_0.y <= Float32(0.0))  # arc-length depression

    # Stepping wind produces exact non-zero motion vector; zero dt produces exact zero
    field.step_wind(Float32(0.0))
    var mv_zero = field.eval_motion_vector(blade_pos, Float32(1.0), Float32(1.0))
    assert_true(mv_zero.length() < Float32(1e-6))

    field.step_wind(Float32(1.0 / 60.0))
    var mv_step = field.eval_motion_vector(blade_pos, Float32(1.0), Float32(1.0))
    assert_true(isfinite(mv_step.x) and isfinite(mv_step.y) and isfinite(mv_step.z))
    assert_true(mv_step.length() > Float32(1e-5))

    # Dynamic entity trampling stamps
    var trample_center = Vec3(3.0, 0.0, 3.5)
    assert_true(field.push_trample_stamp(TrampleStamp.make(trample_center, radius=1.5, strength=0.95)))
    var tip_trampled = eval_blade_wind_offset(
        blade_pos, Float32(1.0), Float32(1.0), field.wind, field.wind.time_s, field.trample_stamps
    )
    var tip_untrampled = eval_blade_wind_offset(
        blade_pos, Float32(1.0), Float32(1.0), field.wind, field.wind.time_s, empty_stamps
    )
    # Blade pushed in +Z (away from z=3.5 toward z=4.0) and compressed downward in Y
    assert_true(tip_trampled.z > tip_untrampled.z + Float32(0.1))
    assert_true(tip_trampled.y < tip_untrampled.y - Float32(0.1))

    # Distant blade outside stamp radius is completely unaffected
    var far_pos = Vec3(25.0, 0.0, 25.0)
    var far_tr = eval_blade_wind_offset(far_pos, Float32(1.0), Float32(1.0), field.wind, field.wind.time_s, field.trample_stamps)
    var far_un = eval_blade_wind_offset(far_pos, Float32(1.0), Float32(1.0), field.wind, field.wind.time_s, empty_stamps)
    assert_true((far_tr - far_un).length() < Float32(1e-6))

    # Pure-Mojo `ShaderDsl` SPIR-V compute & forward grass vertex/fragment shaders
    var spv_cull = foliage_cull_indirect_compute_shader()
    var spv_vert = foliage_forward_vertex_shader()
    var spv_frag = foliage_forward_fragment_shader()
    _assert_valid_spirv(spv_cull)
    _assert_valid_spirv(spv_vert)
    _assert_valid_spirv(spv_frag)
    var spv_vert_2 = foliage_forward_vertex_shader()
    assert_equal(len(spv_vert), len(spv_vert_2))
    for i in range(len(spv_vert)):
        assert_equal(spv_vert[i], spv_vert_2[i])

    # Clustered Normal-Blended & Emissive Deferred Decal Descriptors
    var dec0 = DecalNormalBlendDesc.make_normal_decal(
        center=Vec3(2.0, 0.0, 3.0),
        half_extents=Vec3(2.0, 1.0, 2.0),
        albedo_slot=UInt16(12),
        normal_slot=UInt16(13),
        orm_slot=UInt16(14),
        normal_strength=Float32(0.85),
    )
    dec0.blend_flags |= DECAL_BLEND_EMISSIVE
    dec0.emissive_slot = UInt16(15)
    dec0.emissive_strength = Float32(2.5)
    var vol0 = dec0.to_gpu_decal_volume()
    assert_equal(vol0.normal_slot, UInt16(13))
    assert_true((vol0.blend_flags & DECAL_BLEND_NORMAL) != UInt16(0))
    assert_equal(len(dec0.pack_words()), DECAL_NORMAL_BLEND_WORDS)

    # RNM normal blending verification
    var base_n = Vec3(0.0, 1.0, 0.0)
    var basis = dec0.obb_basis()
    var rnm_zero = eval_rnm_normal_blend(base_n, Vec3(0.5, 0.0, 0.8660254), basis[0], basis[2], basis[1], Float32(0.0))
    assert_true((rnm_zero - base_n).length() < Float32(1e-4))
    var rnm_full = eval_rnm_normal_blend(base_n, Vec3(0.5, 0.0, 0.8660254), basis[0], basis[2], basis[1], Float32(1.0))
    assert_true(abs(rnm_full.length() - Float32(1.0)) < Float32(1e-3))
    assert_true(rnm_full.x > Float32(0.35))

    var dec1 = DecalNormalBlendDesc.make_normal_decal(
        center=Vec3(-25.0, 0.0, -25.0),
        half_extents=Vec3(2.0, 1.0, 2.0),
        normal_slot=UInt16(20),
    )
    var decals = List[DecalNormalBlendDesc]()
    decals.append(dec0.copy())
    decals.append(dec1.copy())
    var table = build_decal_cluster_table(decals, Vec3(-40.0, -10.0, -40.0), Vec3(40.0, 10.0, 40.0))
    var hits_near = table.query_point_decals(Vec3(2.0, 0.0, 3.0))
    assert_equal(len(hits_near), 1)
    assert_equal(hits_near[0], 0)
    var hits_far = table.query_point_decals(Vec3(-25.0, 0.0, -25.0))
    assert_equal(len(hits_far), 1)
    assert_equal(hits_far[0], 1)
    var hits_empty = table.query_point_decals(Vec3(35.0, 5.0, 35.0))
    assert_equal(len(hits_empty), 0)


def test_model_recipe() raises:
    var recipe = parse_model_recipe(
        "# A round plate with a central bore and one spherical lug.\r\n"
        + "round_box 4 1 2 0.2 at 8 0 0\ncut cylinder 0.4 2 at 8 0 0\n"
        + "add\tsphere 0.5 at 10 0 0  # outside the plate\n"
        + "intersect box 10 4 4 at 8 0 0"
    )
    assert_true(recipe.graph.eval(Vec3(8, 0, 0)) > 0)
    assert_true(recipe.graph.eval(Vec3(9, 0, 0)) < 0)
    assert_true(recipe.graph.eval(Vec3(10.25, 0, 0)) < 0)
    assert_equal(recipe.low.x, Float32(6))
    assert_equal(recipe.high.x, Float32(10.5))
    var ring = parse_model_recipe("torus 1 0.25")
    assert_true(ring.graph.eval(Vec3(1, 0, 0)) < 0)
    assert_true(ring.graph.eval(Vec3()) > 0)
    for invalid in ["cut", "add sphere -1", "cut cube 1", "add box 1 2 3 at 0 0", "cut sphere NaN"]:
        var diagnostic = String("")
        try:
            _ = parse_model_recipe("sphere 1\n" + String(invalid))
        except e:
            diagnostic = String(e)
        assert_true(diagnostic.startswith("line 2:"), String(invalid))


def main() raises:
    test_model_recipe()
    print("[PASS] test_model_recipe")
    test_sdf_primitives_csg_and_modifiers()
    print("[PASS] test_sdf_primitives_csg_and_modifiers")
    test_sdf_qef_dual_contouring_watertight_manifold()
    print("[PASS] test_sdf_qef_dual_contouring_watertight_manifold")
    test_biome_scatter_masks_exclusions_and_hierarchy()
    print("[PASS] test_biome_scatter_masks_exclusions_and_hierarchy")
    test_weathering_curvature_cavity_and_baking()
    print("[PASS] test_weathering_curvature_cavity_and_baking")
    test_foliage_field_indirect_wind_trample_and_decals()
    print("[PASS] test_foliage_field_indirect_wind_trample_and_decals")
    print("ALL LIVING WORLDS TESTS PASSED!")
