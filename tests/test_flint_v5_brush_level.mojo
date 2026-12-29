"""Tests for Pure-Mojo CSG Brush Level Builder & Invariant Auditor (`flint.procedural.brush_level`)."""
from std.collections import List
from std.math import abs
from std.pathlib import Path
from std.testing import assert_equal, assert_false, assert_true
from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    FixedTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
)
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.ecs.world import (
    Component,
    ParallelCommands,
    STORAGE_SPARSE,
    World,
    comp_hash64,
)
from flint.gameplay.inventory_save import InventoryComponent, ItemCatalog, ItemDef
from flint.net.plugin import NetPlugin, RollbackDriverResource
from flint.net.rollback import EcsRollbackArena
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.world import PhysicsWorld
from flint.procedural.foliage import ECO_AGE_BIN_MATURE, SpeciesAssetCache
from flint.procedural.grammar_wfc import (
    SOCK_GROUND,
    SOCK_ROOF_BASE,
    SOCK_STREET,
    SOCK_WALL,
    WFC_ROLE_HOUSE,
    WFC_ROLE_STREET,
    WfcGrid3D,
    WfcPlacement,
    WfcTileDef,
    WfcTileSet,
    _merge_wfc_building_rects,
    build_wfc_settlement_mesh,
    build_wfc_settlement_mesh_on_terrain,
)
from flint.procedural.brush_level import (
    BrushLevel,
    audit_level_leaks,
    audit_navigation_and_flanks,
    audit_sightlines_and_cover,
)
from flint.procedural.layout_solver import (
    ARRANGE_RING_AROUND,
    CONSTRAINT_DROP_TO_SURFACE,
    CONSTRAINT_KEEP_WALKABLE_CORRIDOR,
    CONSTRAINT_LINE_OF_SIGHT,
    LayoutArrangement,
    LayoutConstraint,
    LayoutEntityProxy,
    solve_layout,
)
from flint.procedural.micro_materials import synthesize_micro_material
from flint.procedural.pbr_atlas import (
    export_pbr_bundle,
    make_stage_material_from_pbr,
    synthesize_atlas_material,
    verify_pbr_set,
)
from flint.procedural.pbr_blend import blend_pbr_materials
from flint.procedural.pbr_catalog import synthesize_catalog_material
from flint.procedural.pbr_weather import apply_pbr_weathering, pbr_weather_preset
from flint.procedural.terrain_graph import (
    PagedTerrainAtlas,
    PagedTerrainStreamer,
    TerrainField,
    build_cdlod_geomorph_surface_shader,
)
from flint.procedural.world_recipe import RECIPE_OP_WFC_SETTLEMENT, WorldRecipeGraph
from flint.render.stage_material import TextureUploadTarget


struct _MockTexTarget(TextureUploadTarget):
    var next_slot: Int

    def __init__(out self):
        self.next_slot = 1

    def upload_procedural_texture(
        mut self,
        pixels_argb: List[UInt32],
        w: Int,
        h: Int,
        kind: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        var s = self.next_slot
        self.next_slot += 1
        return s


def test_sealed_vs_leaking_room() raises:
    # 1. Completely sealed hollow room should pass leak audit
    var sealed = BrushLevel()
    sealed.add_hollow_room(Vec3(0, 0, 0), Vec3(8, 4, 8), Float32(0.5))
    sealed.add_entity("info_player_start", Vec3(4.0, 1.0, 4.0), "spawn_a")
    var mesh = sealed.build_mesh()
    assert_true(mesh.vertex_count() >= 144, "6 box brushes = 144 verts")
    assert_true(len(mesh.indices) == 6 * 36, "6 box brushes = 72 tris = 216 indices")

    var ok = audit_level_leaks(sealed, Float32(0.5))
    assert_true(ok.is_sealed, "Sealed room must report zero leaks")
    assert_equal(ok.leaking_seeds, 0)
    assert_equal(len(ok.witness_path), 0)

    # 2. Room with an exterior doorway opening must be caught with a 3D witness path
    var leaky = BrushLevel()
    # Floor, ceiling, 3 solid walls, and 1 wall with a doorway opening to void
    _ = leaky.add_box(Vec3(-0.5, -0.5, -0.5), Vec3(8.5, 0.0, 8.5))
    _ = leaky.add_box(Vec3(-0.5, 4.0, -0.5), Vec3(8.5, 4.5, 8.5))
    _ = leaky.add_box(Vec3(-0.5, 0.0, -0.5), Vec3(0.0, 4.0, 8.5))
    _ = leaky.add_box(Vec3(0.0, 0.0, -0.5), Vec3(8.0, 4.0, 0.0))
    _ = leaky.add_box(Vec3(0.0, 0.0, 8.0), Vec3(8.0, 4.0, 8.5))
    leaky.add_wall_with_opening(
        Vec3(8.0, 0.0, -0.5),
        Vec3(8.5, 4.0, 8.5),
        Vec3(8.0, 0.0, 3.0),
        Vec3(8.5, 2.5, 5.0),
    )
    leaky.add_entity("info_player_start", Vec3(4.0, 1.0, 4.0), "spawn_leaky")
    var leaked = audit_level_leaks(leaky, Float32(0.5))
    assert_true(not leaked.is_sealed, "Unsealed doorway to void must fail leak check")
    assert_equal(leaked.leaking_seeds, 1)
    assert_equal(leaked.leaking_seed_name, "spawn_leaky")
    assert_true(len(leaked.witness_path) >= 4, "Witness polyline must trace interior -> exterior")
    # Witness path should exit past X = 8.0
    assert_true(leaked.witness_path[len(leaked.witness_path) - 1].x > Float32(8.0))


def test_symmetric_arena_flanks_sightlines_and_map() raises:
    # Build half of a competitive arena (X in [-10, 0]) and mirror across X=0!
    var arena = BrushLevel()
    # Floor + ceiling for half-arena
    _ = arena.add_box(Vec3(-10.0, -0.5, -6.0), Vec3(0.0, 0.0, 6.0), "floor_tile")
    _ = arena.add_box(Vec3(-10.0, 4.5, -6.0), Vec3(0.0, 5.0, 6.0), "ceiling")
    # Outer -X, -Z, +Z walls
    _ = arena.add_box(Vec3(-10.5, -0.5, -6.5), Vec3(-10.0, 5.0, 6.5), "wall_stone")
    _ = arena.add_box(Vec3(-10.0, -0.5, -6.5), Vec3(0.0, 5.0, -6.0), "wall_stone")
    _ = arena.add_box(Vec3(-10.0, -0.5, 6.0), Vec3(0.0, 5.0, 6.5), "wall_stone")
    # Central sightline blocker pillar (X in [-2.0, 0.0], Z in [-2.0, 2.0]) -> forces 2 flanks!
    _ = arena.add_box(Vec3(-2.0, 0.0, -2.0), Vec3(0.0, 4.5, 2.0), "pillar")
    # Decorative ramp & arch & stair shaft on the side
    _ = arena.add_ramp(Vec3(-8.5, 0.0, 3.5), Vec3(-6.0, 1.0, 5.5), 0, "ramp_stone")
    arena.add_arch(Vec3(-5.0, 0.0, -5.2), Float32(1.2), Float32(0.4), Float32(0.8), 5, True, "arch")
    arena.add_stair_shaft(Vec3(-8.5, 0.0, -5.5), Float32(1.4), 4, Float32(0.2), Float32(0.4), True, "stairs")
    arena.add_entity("spawn_alpha", Vec3(-7.5, 0.5, 0.0), "alpha")

    # 1-line competitive symmetry across X = 0
    arena.mirror(0, Float32(0.0), "_bravo")
    assert_equal(len(arena.entities), 2)
    assert_true(abs(arena.entities[1].pos.x - Float32(7.5)) < Float32(1.0e-4))

    var mesh = arena.build_mesh()
    assert_true(mesh.vertex_count() > 200, "Mirrored arena compiles arches, ramps, stairs & walls")

    # Verify sealed arena
    var leak = audit_level_leaks(arena, Float32(0.5))
    assert_true(leak.is_sealed, "Mirrored arena must be 100% sealed with zero void leaks")

    # Verify capsule reachability and >= 2 disjoint flank lanes around the central pillar
    var nav = audit_navigation_and_flanks(
        arena,
        Vec3(-7.5, 0.5, 0.0),
        Vec3(7.5, 0.5, 0.0),
        Float32(0.5),
        Float32(0.35),
        Float32(1.75),
        Float32(0.5),
        Float32(1.5),
        4,
    )
    assert_true(nav.reachable, "Alpha must reach Bravo via walkable capsule path")
    assert_true(nav.shortest_path_length_m > Float32(14.0), "Path length around pillar > 14m")
    assert_true(nav.flank_route_count >= 2, "Central pillar creates at least 2 disjoint flank routes")

    # Verify direct spawn-to-spawn LOS is blocked by the central pillar, and hard cover exists
    var sight = audit_sightlines_and_cover(arena, Vec3(-7.5, 0.0, 0.0), Vec3(7.5, 0.0, 0.0))
    assert_true(not sight.direct_los, "Central pillar must block spawn-to-spawn camp LOS")
    assert_true(sight.los_blocked_distance_m > Float32(4.0) and sight.los_blocked_distance_m < Float32(7.0))
    assert_true(sight.cover_ratio > Float32(0.1), "Spawn has nearby brush cover")

    # Verify Valve 220 .map export contains worldspawn & entity entries
    var map_txt = arena.to_valve220_map()
    assert_true(map_txt.find("// Format: Valve").or_else(-1) >= 0)
    assert_true(map_txt.find("worldspawn").or_else(-1) >= 0)
    assert_true(map_txt.find("alpha_bravo").or_else(-1) >= 0)


def test_cdlod_gpu_geomorph_pbr_slots_and_world_recipe_v4() raises:
    # 1. #077 ShaderIR CDLOD geomorphing + zero CPU mesh rebuild on morph deltas + coarse splat_u24 albedo
    var shader = build_cdlod_geomorph_surface_shader(Float32(0.45), Float32(128.0), Float32(4.0))
    var spv = shader.compile_spirv_wpo_vertex()
    assert_true(len(spv) > 20, "CDLOD geomorph ShaderIR must compile to valid SPIR-V WPO vertex shader")
    assert_true(shader.compile_wpo_wgsl().byte_length() > 32)
    assert_true(shader.compile_wpo_glsl_es300().byte_length() > 32)

    var atlas = PagedTerrainAtlas.generate_km_world(4, 4, 8, 2, Float32(4.0), Float32(36.0), Float32(0.01), Float32(0.45), 77)
    var coarse = atlas.build_block_lod_mesh(0, 0, 2, 1, Float32(0.0), Float32(4.0))
    assert_true(coarse.vertex_count() > 20)
    # Verify coarse block samples splat_u24 biome albedo instead of flat (128, 152, 116)
    var varied_colors = 0
    for vi in range(coarse.vertex_count()):
        var r = coarse.colors[vi * 4 + 0]
        var g = coarse.colors[vi * 4 + 1]
        var b = coarse.colors[vi * 4 + 2]
        if r != UInt8(128) or g != UInt8(152) or b != UInt8(116):
            varied_colors += 1
    assert_true(varied_colors > 0, "Coarse CDLOD block must sample splat_u24 biome albedo")

    var streamer = PagedTerrainStreamer(Float32(48.0), Float32(64.0))
    _ = streamer.update(atlas, Vec3(10.0, 20.0, 10.0))
    var builds_after_init = streamer.cpu_mesh_rebuilds
    var relods_after_init = streamer.tiles_re_loded
    # Small camera step that shifts morph_factor without changing LOD should NOT rebuild CPU meshes
    _ = streamer.update(atlas, Vec3(11.5, 20.0, 11.5))
    assert_equal(streamer.cpu_mesh_rebuilds - builds_after_init, streamer.tiles_re_loded - relods_after_init)

    # 2. #080 JobPool-parallelized PBR atlas + extended 4-slot binding (bent_normal, aux, height, weather_mask)
    var pbr = synthesize_atlas_material("asphalt_road_worn", 64, UInt32(101))
    var vrep = verify_pbr_set(pbr)
    assert_true(vrep.passed, "Parallel JobPool HBAO PBR bake must pass physical verifier")
    var mock_t = _MockTexTarget()
    var wmask = List[UInt32](length=16 * 16, fill=UInt32(0xFF4080C0))
    var sm = make_stage_material_from_pbr(pbr, mock_t, weather_mask_px=wmask, weather_mask_w=16, weather_mask_h=16)
    assert_true(sm.asset.bent_normal_slot != UInt16(0xFFFF), "bent_normal_slot must be bound")
    assert_true(sm.asset.aux_slot != UInt16(0xFFFF), "aux_slot must be bound")
    assert_true(sm.asset.height_slot != UInt16(0xFFFF), "height_slot must be bound")
    assert_true(sm.asset.weather_mask_slot != UInt16(0xFFFF), "weather_mask_slot must be bound")

    # 3. #081 WorldRecipeGraph V4 JSON + binary round-trip + hashing + BVH/NavMesh-backed LAYOUT_SOLVE
    var g = WorldRecipeGraph()
    var bl = BrushLevel("v4_arena")
    _ = bl.add_box(Vec3(-12.0, -0.5, -12.0), Vec3(12.0, 0.0, 12.0), "floor")
    bl.add_entity("spawn_point", Vec3(-6.0, 0.5, 0.0), "alpha_spawn", Float32(90.0))
    var bnid = g.add_brush_level_node("arena_csg", bl^)

    var proxies = List[LayoutEntityProxy]()
    proxies.append(LayoutEntityProxy(entity_id=1, name="crate_a", position=Vec3(0.0, 1.0, 0.0), rotation=Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.5)), local_half_extents=Vec3(0.5, 0.5, 0.5), mass=Float32(12.0), movable=True))
    var constraints = List[LayoutConstraint]()
    var lc = LayoutConstraint(CONSTRAINT_KEEP_WALKABLE_CORRIDOR)
    lc.subject_entity_id = 1
    lc.start_pos = Vec3(-8.0, 0.2, 0.0)
    lc.goal_pos = Vec3(8.0, 0.2, 0.0)
    lc.width_m = Float32(2.4)
    lc.align_normal = True
    lc.want_visible = False
    lc.yaw_only = False
    constraints.append(lc^)
    var arr = LayoutArrangement(ARRANGE_RING_AROUND)
    arr.radius_m = Float32(4.5)
    arr.waypoints.append(Vec3(1.0, 0.0, 2.0))
    var lnid = g.add_layout_solve_node("solve_crates", proxies^, constraints^, 17, [bnid])
    g.nodes[lnid].payload.layout_arrangement = arr^
    var cp_nid = g.add_city_program_node("city_prog", '{"program":"tower","stories":4}', 19)

    var h0 = g.nodes[lnid].payload.content_hash()
    var json_v4 = g.to_json()
    assert_true(json_v4.find('"flint_recipe":4').or_else(-1) >= 0)
    var g_json = WorldRecipeGraph.from_json(json_v4)
    assert_equal(g_json.nodes[lnid].payload.content_hash(), h0)
    assert_equal(len(g_json.nodes[bnid].payload.brush_level.entities), 1)
    assert_true(abs(g_json.nodes[lnid].payload.layout_constraints[0].width_m - Float32(2.4)) < Float32(1e-3))
    assert_true(g_json.nodes[lnid].payload.layout_constraints[0].align_normal)
    assert_true(not g_json.nodes[lnid].payload.layout_constraints[0].want_visible)
    assert_equal(g_json.nodes[lnid].payload.layout_arrangement.kind, ARRANGE_RING_AROUND)
    assert_equal(len(g_json.nodes[lnid].payload.layout_arrangement.waypoints), 1)
    assert_equal(g_json.nodes[cp_nid].payload.city_program_json, '{"program":"tower","stories":4}')

    var bw = BlobWriter()
    g.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var g_bin = WorldRecipeGraph.read_bin(br)
    assert_equal(g_bin.nodes[lnid].payload.content_hash(), h0)
    assert_equal(len(g_bin.nodes[bnid].payload.brush_level.entities), 1)
    assert_true(abs(g_bin.nodes[lnid].payload.layout_constraints[0].start_pos.x - Float32(-8.0)) < Float32(1e-3))
    assert_equal(g_bin.nodes[lnid].payload.layout_arrangement.kind, ARRANGE_RING_AROUND)
    assert_equal(g_bin.nodes[cp_nid].payload.city_program_json, '{"program":"tower","stories":4}')

    # Evaluate graph exercising BVH + NavMesh backed RECIPE_OP_LAYOUT_SOLVE
    var eval_out = g_bin.evaluate()
    assert_true(len(eval_out.layout_result.transforms) == 1)


def test_v12f_parallel_pbr_export_bvh8_layout_and_brush_materials() raises:
    # 1. #080 All 4 parallel PBR callers + extended PBR slot metadata preserved in material.json export
    var cat_pbr = synthesize_catalog_material("stone_cobble", 32, UInt32(11))
    assert_true(verify_pbr_set(cat_pbr).passed)
    var w_res = apply_pbr_weathering(cat_pbr, pbr_weather_preset("aged"))
    assert_true(verify_pbr_set(w_res.pbr).passed)
    var cat_b = synthesize_catalog_material("concrete_poured", 32, UInt32(22))
    var b_res = blend_pbr_materials(cat_pbr, cat_b, factor=Float32(0.5))
    assert_true(verify_pbr_set(b_res.pbr).passed)
    var mic_pbr = synthesize_micro_material("brushed_anodized_alu", 32, UInt32(33))
    assert_true(verify_pbr_set(mic_pbr).passed)

    var exp = export_pbr_bundle(w_res.pbr, "/tmp/flint_v12f_pbr_exp", True, w_res.weather_mask)
    assert_true(exp[0] and exp[1] >= 9)
    var meta_txt = Path("/tmp/flint_v12f_pbr_exp/material.json").read_text()
    assert_true(meta_txt.find('"ior":').or_else(-1) >= 0)
    assert_true(meta_txt.find('"projection":').or_else(-1) >= 0)
    assert_true(meta_txt.find('"extended_slots":{"bent_normal":true,"aux":true,"height":true,"weather_mask":true}').or_else(-1) >= 0)

    # 2. #081 PhysicsWorld BVH8-backed drop_to_surface and line_of_sight (with surface_mesh_ptr=0)
    var phys = PhysicsWorld()
    var bvh_v = List[Vec3]()
    var bvh_i = List[Int32]()
    # Floor quad at y=2.0 spanning [-10, 10] x [-10, 10]
    bvh_v.append(Vec3(-10.0, 2.0, -10.0))
    bvh_v.append(Vec3(10.0, 2.0, -10.0))
    bvh_v.append(Vec3(10.0, 2.0, 10.0))
    bvh_v.append(Vec3(-10.0, 2.0, 10.0))
    bvh_i.append(0); bvh_i.append(2); bvh_i.append(1)
    bvh_i.append(0); bvh_i.append(3); bvh_i.append(2)
    # Blocking vertical wall at z=0.0, x in [-1.0, 1.0], y in [2.0, 6.0] (needs |x|>2.0 at z=4.0 -> within 3m ring)
    bvh_v.append(Vec3(-1.0, 2.0, 0.0))
    bvh_v.append(Vec3(1.0, 2.0, 0.0))
    bvh_v.append(Vec3(1.0, 6.0, 0.0))
    bvh_v.append(Vec3(-1.0, 6.0, 0.0))
    bvh_i.append(4); bvh_i.append(5); bvh_i.append(6)
    bvh_i.append(4); bvh_i.append(6); bvh_i.append(7)
    var bvh_col = Bvh8MeshCollider.build(bvh_v, bvh_i)
    _ = phys.add_static_mesh(bvh_col)
    var phys_ptr = Int(Pointer(to=phys))

    var proxies = List[LayoutEntityProxy]()
    proxies.append(LayoutEntityProxy(entity_id=1, name="obs", position=Vec3(0.0, 3.0, -4.0), rotation=Quat.identity(), local_half_extents=Vec3(0.4, 0.4, 0.4), movable=False))
    proxies.append(LayoutEntityProxy(entity_id=2, name="target", position=Vec3(0.0, 5.0, 4.0), rotation=Quat.identity(), local_half_extents=Vec3(0.5, 0.5, 0.5), movable=True))
    var cs = List[LayoutConstraint]()
    var c_drop = LayoutConstraint(CONSTRAINT_DROP_TO_SURFACE)
    c_drop.subject_entity_id = 2
    c_drop.max_m = Float32(10.0)
    cs.append(c_drop^)
    var c_los = LayoutConstraint(CONSTRAINT_LINE_OF_SIGHT)
    c_los.subject_entity_id = 2
    c_los.target_entity_id = 1
    c_los.want_visible = True
    cs.append(c_los^)

    var sol = solve_layout(
        proxies,
        cs,
        ground_plane_y=Float32(-50.0),
        has_ground_plane=False,
        physics_ptr=phys_ptr,
        surface_mesh_ptr=0,
    )
    _ = phys^
    assert_equal(len(sol.transforms), 1)
    assert_true(abs(sol.transforms[0].position.y - Float32(2.5)) < Float32(0.05), "BVH8 drop_to_surface must land on y=2.0 + half_y=0.5")
    assert_true(abs(sol.transforms[0].position.x) > Float32(0.5), "BVH8 LOS must move subject out from behind wall at z=0")

    # 3. #081 Multi-material compile_level_meshes_by_material + BrushLevel.entities propagated via RECIPE_OP_BRUSH_LEVEL
    var lvl = BrushLevel("multi_mat_hall")
    _ = lvl.add_box(Vec3(-6.0, -0.5, -6.0), Vec3(6.0, 0.0, 6.0), "stone")
    _ = lvl.add_box(Vec3(-1.0, 0.0, -1.0), Vec3(1.0, 3.0, 1.0), "metal")
    lvl.add_entity("spawn_point", Vec3(-3.0, 0.5, 0.0), "p1", Float32(0.0))
    lvl.add_entity("pickup", Vec3(3.0, 0.5, 0.0), "medkit", Float32(90.0))
    var rg = WorldRecipeGraph()
    _ = rg.add_brush_level_node("hall_brushes", lvl^)
    var rout = rg.evaluate()
    assert_equal(len(rout.brush_level_material_names), 2)
    assert_equal(len(rout.brush_level_material_meshes), 2)
    assert_equal(len(rout.brush_level_entities), 2)
    var has_stone = rout.brush_level_material_names[0] == "stone" or rout.brush_level_material_names[1] == "stone"
    var has_metal = rout.brush_level_material_names[0] == "metal" or rout.brush_level_material_names[1] == "metal"
    assert_true(has_stone and has_metal, "RECIPE_OP_BRUSH_LEVEL must preserve per-material sub-meshes")
    assert_equal(rout.brush_level_entities[0].kind, "spawn_point")
    assert_equal(rout.brush_level_entities[1].kind, "pickup")


def test_v13f_road_river_splats_halos_wfc_anchors_and_8x8_impostors() raises:
    # 1. #077 Road/River masks folded into PagedTerrainTile.compute_splat_weights_u24 & synced across halos/corners
    var atlas = PagedTerrainAtlas(2, 2, tile_core=8, halo=2, cell_size=Float32(4.0))
    var core = atlas.tile_core
    # Stamp river at tile (0,0)'s east-north interior & corner (core, core) and road at tile (1,0)'s west interior
    var t00 = atlas.tile_index(0, 0)
    var t10 = atlas.tile_index(1, 0)
    var t01 = atlas.tile_index(0, 1)
    var t11 = atlas.tile_index(1, 1)
    var c_corner = atlas.tiles[t00].core_idx(core, core)
    atlas.tiles[t00].river_mask[c_corner] = Float32(0.95)
    atlas.tiles[t00].exclusion_mask[c_corner] = Float32(0.95)
    var c_ew = atlas.tiles[t10].core_idx(1, 4)
    atlas.tiles[t10].road_mask[c_ew] = Float32(0.90)
    atlas.tiles[t10].exclusion_mask[c_ew] = Float32(0.90)
    var c_ns = atlas.tiles[t01].core_idx(4, 1)
    atlas.tiles[t01].river_mask[c_ns] = Float32(0.85)
    atlas.tiles[t01].road_mask[c_ns] = Float32(0.60)
    atlas.tiles[t01].exclusion_mask[c_ns] = Float32(0.85)

    var synced = atlas.sync_tile_halos()
    assert_true(synced > 0)
    # Step 3: 4-way corner synced across all 4 tiles
    assert_true(abs(atlas.tiles[t11].river_mask[atlas.tiles[t11].core_idx(0, 0)] - Float32(0.95)) < Float32(1e-4))
    assert_true(abs(atlas.tiles[t11].exclusion_mask[atlas.tiles[t11].core_idx(0, 0)] - Float32(0.95)) < Float32(1e-4))
    # Step 4: east-west halo copied road_mask & exclusion_mask from t10(1,4) -> t00(core+1,4)
    var l_halo = atlas.tiles[t00].core_idx(core + 1, 4)
    assert_true(abs(atlas.tiles[t00].road_mask[l_halo] - Float32(0.90)) < Float32(1e-4))
    assert_true(abs(atlas.tiles[t00].exclusion_mask[l_halo] - Float32(0.90)) < Float32(1e-4))
    # Step 5: north-south halo copied river_mask, road_mask, exclusion_mask from t01(4,1) -> t00(4, core+1)
    var d_halo = atlas.tiles[t00].core_idx(4, core + 1)
    assert_true(abs(atlas.tiles[t00].river_mask[d_halo] - Float32(0.85)) < Float32(1e-4))
    assert_true(abs(atlas.tiles[t00].road_mask[d_halo] - Float32(0.60)) < Float32(1e-4))
    assert_true(abs(atlas.tiles[t00].exclusion_mask[d_halo] - Float32(0.85)) < Float32(1e-4))

    for ti in range(len(atlas.tiles)):
        atlas.tiles[ti].compute_splat_weights_u24()
    var sp_road = atlas.tiles[t10].splat_u24[c_ew]
    var sp_river = atlas.tiles[t00].splat_u24[c_corner]
    var sp_plain = atlas.tiles[t11].splat_u24[atlas.tiles[t11].core_idx(4, 4)]
    var sed_road = Int((sp_road >> UInt32(8)) & UInt32(0xFF))
    var sed_plain = Int((sp_plain >> UInt32(8)) & UInt32(0xFF))
    var wet_river = Int((sp_river >> UInt32(16)) & UInt32(0xFF))
    var wet_plain = Int((sp_plain >> UInt32(16)) & UInt32(0xFF))
    assert_true(sed_road > sed_plain + 100, "road_mask must fold cleanly into splat_u24 channel 2")
    assert_true(wet_river > wet_plain + 100, "river_mask must fold cleanly into splat_u24 channel 3")

    # 2. #078 WFC Multi-Cell Instance Anchor IDs (trail-recorded, anti-aliasing in _propagate_from/verify_adjacency/_merge_wfc_building_rects)
    var ts_sym = WfcTileSet()
    ts_sym.add_tile(
        WfcTileDef.make(
            0,
            "duplex_2x1",
            SOCK_WALL,
            SOCK_WALL,
            SOCK_ROOF_BASE,
            SOCK_GROUND,
            SOCK_WALL,
            SOCK_WALL,
            weight=Float32(3.0),
            walkable=False,
            role=WFC_ROLE_HOUSE,
            footprint_x=2,
            footprint_z=1,
        )
    )
    ts_sym.rebuild_compatibility()
    var g_sym = WfcGrid3D(4, 1, 1, ts_sym)
    var r_sym = g_sym.solve(seed=7)
    assert_true(r_sym.solved and g_sym.verify_adjacency(r_sym))
    assert_equal(r_sym.anchor_at(0, 0, 0), 0)
    assert_equal(r_sym.anchor_at(1, 0, 0), 0)
    assert_equal(r_sym.anchor_at(2, 0, 0), 2)
    assert_equal(r_sym.anchor_at(3, 0, 0), 2)
    var pl_sym = g_sym.to_placements(r_sym)
    var rects_full = _merge_wfc_building_rects(pl_sym, g_sym)
    assert_equal(len(rects_full), 2)
    assert_equal(rects_full[0][1], 2)
    assert_equal(rects_full[1][1], 2)
    # Drop anchor (0,0,0) as if terrain slope rejected it; follower (1,0,0) must NEVER alias into instance at (2,0,0)!
    var pl_partial = List[WfcPlacement]()
    for pi in range(1, len(pl_sym)):
        pl_partial.append(pl_sym[pi].copy())
    var rects_part = _merge_wfc_building_rects(pl_partial, g_sym)
    assert_equal(len(rects_part), 2)
    assert_equal(rects_part[0][1], 1)
    assert_equal(rects_part[1][1], 2)

    # Asymmetric 2x1 tile: +X is SOCK_WALL, -X is SOCK_STREET -> two identical 2x1 instances CANNOT touch directly!
    var ts_asym = WfcTileSet()
    ts_asym.add_tile(
        WfcTileDef.make(
            0,
            "asym_hall_2x1",
            SOCK_WALL,
            SOCK_STREET,
            SOCK_ROOF_BASE,
            SOCK_GROUND,
            SOCK_WALL,
            SOCK_WALL,
            weight=Float32(2.0),
            walkable=False,
            role=WFC_ROLE_HOUSE,
            footprint_x=2,
            footprint_z=1,
        )
    )
    ts_asym.add_tile(
        WfcTileDef.make(
            1,
            "connector_1x1",
            SOCK_STREET,
            SOCK_WALL,
            SOCK_ROOF_BASE,
            SOCK_GROUND,
            SOCK_WALL,
            SOCK_WALL,
            weight=Float32(1.0),
            walkable=True,
            role=WFC_ROLE_STREET,
            footprint_x=1,
            footprint_z=1,
        )
    )
    ts_asym.rebuild_compatibility()
    var g_asym = WfcGrid3D(5, 1, 1, ts_asym)
    assert_true(g_asym.pin_cell_tile(0, 0, 0, 0))
    var r_asym = g_asym.solve(seed=11)
    assert_true(r_asym.solved and g_asym.verify_adjacency(r_asym))
    # Cell (2,0,0) must be connector_1x1 (tile 1), separating the two asymmetric 2x1 instances at 0..1 and 3..4
    assert_equal(r_asym.at(0, 0, 0), 0)
    assert_equal(r_asym.at(1, 0, 0), 0)
    assert_equal(r_asym.at(2, 0, 0), 1)
    assert_equal(r_asym.at(3, 0, 0), 0)
    assert_equal(r_asym.at(4, 0, 0), 0)
    assert_equal(r_asym.anchor_at(0, 0, 0), 0)
    assert_equal(r_asym.anchor_at(3, 0, 0), 3)
    # Tampering anchor_ids to split an interior seam of an asymmetric 2x1 must fail verify_adjacency
    var r_bad = r_asym.copy()
    r_bad.anchor_ids[1] = 1
    assert_false(g_asym.verify_adjacency(r_bad), "verify_adjacency must reject mismatched anchor_ids across incompatible faces")

    # 3. #079 High-Res 8x8 64px Impostor Atlas Defaults (512x512)
    var scache = SpeciesAssetCache()
    var aidx = scache.get_or_build("temperate", 0, ECO_AGE_BIN_MATURE, 42)
    assert_equal(scache.assets[aidx].impostor_grid_n, 8)
    assert_equal(scache.assets[aidx].impostor_cell_res, 64)
    assert_equal(scache.assets[aidx].impostor_dim, 512)
    assert_equal(len(scache.assets[aidx].impostor_rgba), 512 * 512)


def test_v14f_wfc_cga_interiors_and_inventory_equip_fix() raises:
    # 1. #078 CGA-Interior WFC Settlements (`include_interiors=True` in grammar_wfc & world_recipe)
    var ts = WfcTileSet.settlement_preset()
    var grid = WfcGrid3D(4, 2, 4, ts)
    var res = grid.solve(seed=42, max_backtracks=256)
    assert_true(res.solved)
    var m_solid = build_wfc_settlement_mesh(grid, res, Vec3(), Float32(6.0), Float32(3.6), include_interiors=False)
    var m_int = build_wfc_settlement_mesh(grid, res, Vec3(), Float32(6.0), Float32(3.6), include_interiors=True)
    assert_true(m_solid.triangle_count() > 0)
    assert_true(m_int.triangle_count() > 0)
    assert_true(
        m_int.triangle_count() != m_solid.triangle_count(),
        "include_interiors=True must dispatch stacked WFC buildings to CGA facades + FloorplanSpec interiors",
    )

    # Terrain-conforming WFC settlement with include_interiors=True
    var tf = TerrainField(16, 16, Float32(4.0), Vec3(-32.0, 0.0, -32.0))
    var m_terr_int = build_wfc_settlement_mesh_on_terrain(
        grid, res, tf, Vec3(0.0, 0.0, 0.0), Float32(6.0), Float32(3.6), Float32(0.85), include_interiors=True
    )
    assert_true(m_terr_int.triangle_count() > 0)

    # WorldRecipeGraph RECIPE_OP_WFC_SETTLEMENT forwards `include_interiors` parameter
    var wr_solid = WorldRecipeGraph()
    var wn0 = wr_solid.add_node("village_solid", RECIPE_OP_WFC_SETTLEMENT, 42)
    _ = wr_solid.set_param(wn0, "grid_x", Float32(4.0))
    _ = wr_solid.set_param(wn0, "grid_y", Float32(2.0))
    _ = wr_solid.set_param(wn0, "grid_z", Float32(4.0))
    _ = wr_solid.set_param(wn0, "include_interiors", Float32(0.0))
    var out_solid = wr_solid.evaluate()

    var wr_int = WorldRecipeGraph()
    var wn1 = wr_int.add_node("village_interiors", RECIPE_OP_WFC_SETTLEMENT, 42)
    _ = wr_int.set_param(wn1, "grid_x", Float32(4.0))
    _ = wr_int.set_param(wn1, "grid_y", Float32(2.0))
    _ = wr_int.set_param(wn1, "grid_z", Float32(4.0))
    _ = wr_int.set_param(wn1, "include_interiors", Float32(1.0))
    var out_int = wr_int.evaluate()
    assert_true(out_solid.settlement_mesh.triangle_count() > 0)
    assert_true(out_int.settlement_mesh.triangle_count() > 0)
    assert_true(
        out_int.settlement_mesh.triangle_count() != out_solid.settlement_mesh.triangle_count(),
        "RECIPE_OP_WFC_SETTLEMENT must route include_interiors=1.0 to CGA interior settlement builder",
    )

    # 2. #095 InventoryComponent.remove_item clears stale equipped[slot] when stack drops to 0
    var cat = ItemCatalog()
    cat.register(ItemDef(101, "IronSword", 4, 1, 1, Float32(1.5), 0))
    cat.register(ItemDef(202, "OakShield", 1, 1, 1, Float32(2.0), 1))
    var inv = InventoryComponent(8, 8)
    assert_equal(inv.add_item(cat, 101, 2), 2)
    assert_equal(inv.add_item(cat, 202, 1), 1)
    assert_true(inv.equip_item(cat, 101))
    assert_true(inv.equip_item(cat, 202))
    assert_equal(inv.equipped[0], 101)
    assert_equal(inv.equipped[1], 202)
    # Removing 1 of 2 swords keeps slot 0 equipped
    assert_equal(inv.remove_item(101, 1), 1)
    assert_equal(inv.count_item(101), 1)
    assert_equal(inv.equipped[0], 101)
    # Removing the final sword drops count to 0 -> must clear stale equipped[0] to -1!
    assert_equal(inv.remove_item(101, 1), 1)
    assert_equal(inv.count_item(101), 0)
    assert_equal(inv.equipped[0], -1)
    assert_equal(inv.equipped[1], 202)
    # Removing the shield clears slot 1 to -1
    assert_equal(inv.remove_item(202, 1), 1)
    assert_equal(inv.equipped[1], -1)


@fieldwise_init
struct _V14fSparseBuff(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("test.v14f._V14fSparseBuff")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var stacks: Int32
    var power: Float32


struct _V14fResimProbe(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("test.v14f._V14fResimProbe")
    var observed_resim_ticks: List[Int]
    var spawned_via_cmd: Bool

    def __init__(out self):
        self.observed_resim_ticks = List[Int]()
        self.spawned_via_cmd = False


def _v14f_late_mounted_resim_sys(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var rb_opt = resources.get_ptr[RollbackDriverResource]()
    var fix_opt = resources.get_ptr[FixedTime]()
    var probe_opt = resources.get_ptr_mut[_V14fResimProbe]()
    if not rb_opt or not fix_opt or not probe_opt:
        return
    if rb_opt.value()[unsafe_offset=0].is_resimulating:
        var t = Int(fix_opt.value()[unsafe_offset=0].tick_count)
        probe_opt.value()[unsafe_offset=0].observed_resim_ticks.append(t)
        if t == 2 and not probe_opt.value()[unsafe_offset=0].spawned_via_cmd:
            var pe = cmds_ptr[unsafe_offset=0].spawn_empty(0)
            cmds_ptr[unsafe_offset=0].insert(0, pe, _V14fSparseBuff(Int32(77), Float32(9.5)))
            probe_opt.value()[unsafe_offset=0].spawned_via_cmd = True


def test_v14f_flat_rollback_arena_sparse_sets_and_driver() raises:
    # 1. #092 EcsRollbackArena save_flat_snapshot / load_flat_snapshot:
    #    zero steady-state heap allocs + World.sparse_sets capture & restore!
    var world = World()
    var e0 = world.spawn()
    var e1 = world.spawn()
    var e2 = world.spawn()
    _ = world.insert(e0, _V14fSparseBuff(Int32(3), Float32(1.5)))
    _ = world.insert(e2, _V14fSparseBuff(Int32(8), Float32(4.0)))

    var arena = EcsRollbackArena(ring_capacity=4, max_entities=32, raw_slot_capacity=4096)
    # Warm up all 4 ring slots so per-slot topology buffers are pre-allocated
    for wt in range(4):
        _ = arena.save_flat_snapshot(wt, world)
    # Steady-state capture reusing pre-allocated slot topology buffers must report 0 heap allocs!
    var h_t4 = arena.save_flat_snapshot(4, world)
    assert_true(h_t4 != UInt64(0))
    assert_equal(arena.heap_allocs_per_tick, 0, "steady-state save_flat_snapshot must perform 0 heap allocs")

    # Mutate sparse sets after tick 4: overwrite e0, add e1, remove e2
    world.get_ptr_mut[_V14fSparseBuff](e0).value()[unsafe_offset=0] = _V14fSparseBuff(Int32(99), Float32(42.0))
    _ = world.insert(e1, _V14fSparseBuff(Int32(5), Float32(2.0)))
    _ = world.remove[_V14fSparseBuff](e2)
    assert_equal(world.get_ptr[_V14fSparseBuff](e0).value()[unsafe_offset=0].stacks, Int32(99))
    assert_true(Bool(world.get_ptr[_V14fSparseBuff](e1)))
    assert_false(Bool(world.get_ptr[_V14fSparseBuff](e2)))

    # Restore tick 4 -> e0/e1/e2 sparse components must match tick 4 bit-exactly!
    assert_true(arena.load_flat_snapshot(4, world))
    assert_true(Bool(world.get_ptr[_V14fSparseBuff](e0)))
    assert_equal(world.get_ptr[_V14fSparseBuff](e0).value()[unsafe_offset=0].stacks, Int32(3))
    assert_true(abs(world.get_ptr[_V14fSparseBuff](e0).value()[unsafe_offset=0].power - Float32(1.5)) < Float32(1.0e-5))
    assert_false(Bool(world.get_ptr[_V14fSparseBuff](e1)), "sparse component inserted after tick 4 must be removed on restore")
    assert_true(Bool(world.get_ptr[_V14fSparseBuff](e2)), "sparse component removed after tick 4 must be restored")
    assert_equal(world.get_ptr[_V14fSparseBuff](e2).value()[unsafe_offset=0].stacks, Int32(8))

    # 2. #092 _sys_net_rollback_driver: FixedTime.tick_count restoration, ParallelCommands flush,
    #    and automatic resolution of late-mounted STAGE_FIXED_UPDATE systems!
    var app = EngineApp(AppConfig(title="V14FRollback", headless=True, worker_threads=0))
    app.add_plugin(NetPlugin())
    app.insert_resource[_V14fResimProbe](_V14fResimProbe())
    # Late-mount system AFTER NetPlugin(), then snapshot flat value/handle steps (#092)!
    _ = app.add_system(STAGE_FIXED_UPDATE, "test.v14f.late_resim", _v14f_late_mounted_resim_sys, exclusive=True)
    app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].sync_fixed_systems_from(app)

    for _ in range(4):
        app.step_one_frame(Float32(1.0 / 60.0))

    ref rb = app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0]
    rb.request_restore(1, resim_through_tick=4)
    app.step_one_frame(Float32(1.0 / 60.0))

    ref probe = app.resources.get_ptr[_V14fResimProbe]().value()[unsafe_offset=0]
    assert_equal(len(probe.observed_resim_ticks), 3, "late-mounted resim system must run for ticks 1, 2, 3")
    assert_equal(probe.observed_resim_ticks[0], 1)
    assert_equal(probe.observed_resim_ticks[1], 2)
    assert_equal(probe.observed_resim_ticks[2], 3)
    assert_true(probe.spawned_via_cmd)
    # Verify ParallelCommands flushed the entity spawned during resimulation into world!
    var b_sb = app.world.bit_for[_V14fSparseBuff]()
    var spawned_ents = app.world.query_entities(b_sb)
    assert_equal(len(spawned_ents), 1, "ParallelCommands spawned during resimulation must be flushed into World")
    assert_equal(app.world.get_ptr[_V14fSparseBuff](spawned_ents[0]).value()[unsafe_offset=0].stacks, Int32(77))
    # Verify FixedTime.tick_count was cleanly restored to replay_end (4) before EngineApp's post-stage +1 (-> 5)
    assert_equal(Int(app.resources.get_ptr[FixedTime]().value()[unsafe_offset=0].tick_count), 5)
    app.shutdown()


def main() raises:
    test_sealed_vs_leaking_room()
    test_symmetric_arena_flanks_sightlines_and_map()
    test_cdlod_gpu_geomorph_pbr_slots_and_world_recipe_v4()
    test_v12f_parallel_pbr_export_bvh8_layout_and_brush_materials()
    test_v13f_road_river_splats_halos_wfc_anchors_and_8x8_impostors()
    test_v14f_wfc_cga_interiors_and_inventory_equip_fix()
    test_v14f_flat_rollback_arena_sparse_sets_and_driver()
    print("[PASS] test_flint_v5_brush_level")
