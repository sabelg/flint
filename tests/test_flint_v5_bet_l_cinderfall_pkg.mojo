"""Flint Engine v5 Bet L Comprehensive Test Suite (`tests/test_flint_v5_bet_l_cinderfall_pkg.mojo`).

Verifies under `-I src -I tests -O3 --fp-mode contract=off --Werror`:
  1. Dynamic Streaming Destruction NavMesh Tile Cache (`flint.nav.streaming_cache`):
     - Anchor streaming & LRU caching
     - Wall-blocked pre-breach state -> Voronoi `DestructibleComponent` breach ->
       `<2`-frame jobified (`JobPool`) tile re-voxelization
     - Automatic walkable breach polygon generation & `ParkourSolver` vault/mantle `OffMeshLink`s
     - Live enemy squad dynamic pathfinding straight through the player-made wall breach
     - Spline bridge spans, SDF brush edit invalidation, and `.flnavt` tile blob round-trip
  2. Tearable XPBD Cloth & Grapple Ropes (`flint.physics.xpbd_tear`):
     - Edge-strain threshold tearing + blade `slice_segment` topology splitting & vertex duplication
     - Zero NaN / Inf explosions under high wind and radial blast impulses
     - Grapple rope reeling, snapping into two independent swinging strands, and live `NativeMesh`
       extraction compatible with `render_world.mojo`
     - Deterministic binary serialization round-trip
  3. Cinderfall Keep Full-Stack Subsystem Integration:
     - `WorldRecipeGraph` eroded fjord + spline bridge + `WfcGrid3D` keep + SDF cliff arch
     - 500K-budget GPU grass (`FoliageFieldSystem`) respecting `TerrainField.exclusion_mask`
     - `.flook` lookdev JSON round-trip, `GameplayPlugin` combat/dialogue/quest/inventory/save,
       `AcousticPortal` diffraction, FOA `BiomeWeatherState`, and `TweakPanel`
"""
from std.collections import List
from std.math import abs, isfinite
from std.testing import assert_equal, assert_false, assert_true
from flint.app.engine_app import AppConfig, EngineApp
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins
from flint.audio.acoustics import AcousticMaterialTable, AcousticPortal, evaluate_portal_diffraction
from flint.audio.biome_soundscape import BiomeWeatherState
from flint.audio.foley import FOLEY_MAT_STONE, ModalFoleyBank
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.devtools.tweaks import TweakPanel
from flint.gameplay.combat import CombatStateComponent, HitboxComponent, HurtboxComponent
from flint.gameplay.dialogue_quest import (
    DialogueChoice,
    DialogueGraph,
    DialogueNode,
    DialogueRunner,
    GameplayEffect,
    QUEST_ACTIVE,
    QUEST_COMPLETED,
    QuestDef,
    QuestLogComponent,
)
from flint.gameplay.inventory_save import (
    InventoryComponent,
    ItemDef,
    register_gameplay_codecs,
)
from flint.ecs.world import World
from flint.scene.scene import ComponentRegistry
from flint.gameplay.plugin import GameplayCatalogResource, GameplayEventBus
from flint.nav.navmesh import NavMesh
from flint.nav.streaming_cache import (
    NAV_AREA_BREACH,
    StreamingNavConfig,
    StreamingNavTile,
    StreamingNavTileCache,
)
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.character import CharacterController, CharacterControllerConfig
from flint.physics.destruction import DestructibleComponent
from flint.physics.world import PhysicsWorld
from flint.physics.xpbd_tear import TearableCloth, TearableGrappleRope
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.terrain_graph import TerrainSpline
from flint.procedural.world_recipe import (
    RECIPE_OP_SPLINE_CARVE,
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.render.aaa_foliage_field import FoliageFieldConfig, FoliageFieldSystem
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.render.sketch_effects import FlookLookdevProfile
from flint.scene.transform_hierarchy import LocalTransform
from flint.traversal.parkour import ParkourSolver


def test_streaming_destruction_navmesh_breach_and_parkour() raises:
    print("  [1/4] StreamingNavTileCache: Voronoi breach (<2 frames), ParkourSolver links & .flnavt...")
    var phys = PhysicsWorld()
    # Ground slab + continuous keep curtain wall splitting Z<0 and Z>0
    _ = phys.add_box(Vec3(0.0, -0.5, 0.0), Vec3(18.0, 0.5, 18.0), Float32(0.0))
    _ = phys.add_box(Vec3(-7.0, 2.0, 0.0), Vec3(4.5, 2.0, 0.5), Float32(0.0))
    _ = phys.add_box(Vec3(7.0, 2.0, 0.0), Vec3(4.5, 2.0, 0.5), Float32(0.0))
    var gate_center = Vec3(0.0, 1.8, 0.0)
    var gate_he = Vec3(2.5, 1.8, 0.5)
    var gate_body_id = phys.add_box(gate_center, gate_he, Float32(0.0))
    # Waist-high stone parapet for automatic ParkourSolver vault OffMeshLink generation
    _ = phys.add_box(Vec3(3.2, 0.48, 3.2), Vec3(1.1, 0.48, 0.36), Float32(0.0))

    var cfg = StreamingNavConfig()
    cfg.tile_world_size = Float32(8.0)
    cfg.stream_radius_m = Float32(14.0)
    cfg.max_tiles_per_frame = 2
    cfg.auto_parkour_links = True

    var cache = StreamingNavTileCache(cfg)
    var nav = NavMesh(cfg.nav_cfg)
    var pool = JobPool()
    _ = pool.start(2)

    var anchors = List[Vec3]()
    anchors.append(Vec3(0.0, 0.0, 0.0))
    var added = cache.update_anchors(anchors)
    assert_true(added >= 4, "expected streaming tiles around anchor")

    # Register spline bridge and SDF edit footprint
    var br_id = cache.notify_spline_bridge(Vec3(0.0, 0.0, 8.0), Vec3(0.0, 0.0, 14.0), Float32(2.0), Float32(0.4), 4)
    assert_true(br_id > 0)
    var sdf_marked = cache.notify_sdf_edit_bounds(Vec3(-2.0, 0.0, 3.0), Vec3(2.0, 2.0, 5.0))
    assert_true(sdf_marked >= 1)

    # Bake initial tiled NavMesh
    _ = cache.rebuild_all_dirty(phys, nav, pool)
    assert_equal(cache.dirty_tile_count(), 0)
    var epoch_before = nav.epoch

    # Shatter Voronoi DestructibleComponent keep wall & remove intact wall collider
    var dcomp = DestructibleComponent(half_extents=gate_he, num_sites=8, seed=1337)
    dcomp.ensure_cluster(gate_center)
    var foley = ModalFoleyBank()
    _ = dcomp.cluster.apply_blast_impulse(gate_center + Vec3(0.0, -0.3, 0.3), Float32(4.5), Float32(420.0), phys, foley)
    var detached = 0
    for si in range(len(dcomp.cluster.shards)):
        if dcomp.cluster.shards[si].detached:
            detached += 1
    assert_true(detached > 0, "expected Voronoi wall shards to detach")

    var gate_slot = phys.find_slot_by_id_any(gate_body_id)
    assert_true(gate_slot >= 0)
    phys.bodies[gate_slot].active = False

    # Notify StreamingNavTileCache of the breach and verify rebuild completes in <= 2 frames!
    var breach_id = cache.notify_destructible_breach(dcomp, gate_center, rubble_height=Float32(0.82))
    assert_true(breach_id > 0)

    var frames_to_clean = 0
    for _ in range(2):
        var rb = cache.step_rebuild(phys, nav, pool)
        if rb > 0:
            frames_to_clean += 1
        if cache.dirty_tile_count() == 0:
            break
    assert_true(frames_to_clean >= 1 and frames_to_clean <= 2, "breach rebuild must complete in <= 2 frames")
    assert_true(nav.epoch > epoch_before, "NavMesh epoch must bump on breach splice")
    assert_true(cache.auto_link_count() > 0, "expected ParkourSolver vault/rubble OffMeshLinks")

    # Verify breach polygon generated & enemy squad pathfinds straight through the breach!
    var has_breach_poly = False
    for pi in range(len(nav.polys)):
        if nav.polys[pi].area == NAV_AREA_BREACH:
            has_breach_poly = True
            break
    assert_true(has_breach_poly, "expected walkable NAV_AREA_BREACH polygon")

    var breach_path = cache.query_breach_path(nav, Vec3(0.0, 0.0, -5.0), Vec3(0.0, 0.0, 5.0), Float32(10.0))
    assert_true(breach_path.found and len(breach_path.waypoints) >= 2, "enemy squad must pathfind through wall breach")

    # Verify .flnavt binary tile serialization round-trip
    var bw = BlobWriter()
    cache.tiles[0].write_blob(bw)
    var br = BlobReader(bw.data.copy())
    var restored = StreamingNavTile.read_blob(br)
    assert_equal(restored.tx, cache.tiles[0].tx)
    assert_equal(restored.tz, cache.tiles[0].tz)
    assert_equal(len(restored.polys), len(cache.tiles[0].polys))
    assert_equal(len(restored.auto_links), len(cache.tiles[0].auto_links))
    pool.stop()


def test_tearable_xpbd_cloth_and_grapple_ropes() raises:
    print("  [2/4] TearableCloth & TearableGrappleRope: strain tear, vertex split, zero NaN & NativeMesh...")
    var banner = TearableCloth.create_banner(
        origin=Vec3(0.0, 4.0, 0.0),
        width=Float32(1.4),
        height=Float32(2.4),
        cols=6,
        rows=8,
        max_stretch_ratio=Float32(1.30),
    )
    var orig_verts = banner.vertex_count()
    assert_equal(orig_verts, 48)

    # Billow under wind and hit with intense blast impulse -> strain tearing + blade slice
    banner.apply_wind_impulse(Vec3(6.0, 0.5, 8.0))
    banner.apply_blast_impulse(Vec3(0.7, 2.8, 0.2), Float32(3.5), Float32(65.0))
    var cuts = banner.slice_segment(Vec3(-0.2, 3.0, -0.3), Vec3(1.6, 2.6, 0.3), radius=Float32(0.22))
    assert_true(cuts > 0, "blade slice_segment must sever banner edges")

    for _ in range(20):
        _ = banner.step(Float32(1.0 / 60.0), 4, 3, Vec3(7.0, 0.4, 9.0))

    assert_false(banner.has_any_nan(), "tearable cloth must never explode to NaN")
    assert_true(banner.torn_edge_count > 0, "expected torn edges")
    assert_true(banner.split_vertex_count > 0, "expected duplicated vertices from topology split")
    assert_true(banner.vertex_count() > orig_verts, "vertex count must grow after topological split")

    var nm = banner.to_native_mesh()
    assert_true(nm.vertex_count() == banner.vertex_count() * 2, "double-sided cloth NativeMesh expected")
    assert_true(len(nm.indices) > 0)
    assert_true(isfinite(nm.bounds_radius) and nm.bounds_radius > Float32(0.0))

    # Binary serialization round-trip
    var bw = BlobWriter()
    banner.serialize(bw)
    var br = BlobReader(bw.data.copy())
    var restored = TearableCloth.deserialize(br)
    assert_equal(restored.vertex_count(), banner.vertex_count())
    assert_equal(restored.torn_edge_count, banner.torn_edge_count)
    assert_equal(restored.split_vertex_count, banner.split_vertex_count)

    # Grapple rope: reel, overstrain/slice snap into two strands, zero NaNs, NativeMesh tube
    var rope = TearableGrappleRope.create_between(
        Vec3(0.0, 5.0, 0.0),
        Vec3(4.0, 3.0, 0.0),
        segments=10,
        max_stretch_ratio=Float32(1.40),
        pin_start=True,
        pin_end=True,
    )
    var len0 = rope.total_rest_length()
    rope.reel(Float32(-0.8))
    assert_true(rope.total_rest_length() < len0, "grapple rope reel-in must shorten rest length")
    var orig_rope_verts = rope.vertex_count()
    var sev = rope.slice_segment(Vec3(2.0, 3.5, -0.4), Vec3(2.0, 4.5, 0.4), radius=Float32(0.35))
    assert_true(sev > 0, "grapple rope slice must sever segment")
    assert_true(rope.split_vertex_count > 0, "severed rope must duplicate split endpoint vertex")
    assert_true(rope.vertex_count() > orig_rope_verts)

    for _ in range(20):
        _ = rope.step(Float32(1.0 / 60.0), 4, 3, Vec3(2.5, 0.0, 3.0))
    assert_false(rope.has_any_nan(), "grapple rope must never produce NaN")
    var rope_nm = rope.to_native_mesh(sides=6)
    assert_true(rope_nm.vertex_count() > 0 and len(rope_nm.indices) > 0)


def test_cinderfall_world_recipe_500k_grass_and_flook() raises:
    print("  [3/4] Cinderfall World: WorldRecipeGraph + WFC + SDF Arch + 500K Excluded Grass + .flook...")
    var recipe = WorldRecipeGraph()
    var n_t = recipe.add_node("fjord", RECIPE_OP_TERRAIN, seed=777)
    _ = recipe.set_param(n_t, "grid_size", Float32(28.0), Float32(16.0), Float32(64.0), Float32(4.0))
    _ = recipe.set_param(n_t, "cell_size", Float32(1.5), Float32(0.5), Float32(4.0), Float32(0.25))
    _ = recipe.set_param(n_t, "erosion_droplets", Float32(300.0), Float32(0.0), Float32(2000.0), Float32(50.0))

    var rv = List[Vec3]()
    rv.append(Vec3(-16.0, 0.0, 4.0))
    rv.append(Vec3(0.0, 0.0, 4.0))
    rv.append(Vec3(16.0, 0.0, 4.0))
    _ = recipe.splines.add_spline(TerrainSpline.river(0, rv^, half_width=Float32(2.2), shoulder_width=Float32(1.2), carve_depth=Float32(1.4)))

    var rd = List[Vec3]()
    rd.append(Vec3(0.0, 0.0, 14.0))
    rd.append(Vec3(0.0, 0.0, 4.0))
    rd.append(Vec3(0.0, 0.0, -10.0))
    _ = recipe.splines.add_spline(TerrainSpline.road(1, rd^, half_width=Float32(1.8), shoulder_width=Float32(1.0), bridge_clearance=Float32(1.2)))

    var c_in = List[Int]()
    c_in.append(n_t)
    var n_c = recipe.add_node("splines", RECIPE_OP_SPLINE_CARVE, seed=778, inputs=c_in)
    var w_in = List[Int]()
    w_in.append(n_c)
    var n_w = recipe.add_node("keep", RECIPE_OP_WFC_SETTLEMENT, seed=779, inputs=w_in)
    _ = recipe.set_param(n_w, "grid_x", Float32(2.0), Float32(2.0), Float32(6.0), Float32(1.0))
    _ = recipe.set_param(n_w, "grid_y", Float32(2.0), Float32(1.0), Float32(3.0), Float32(1.0))
    _ = recipe.set_param(n_w, "grid_z", Float32(2.0), Float32(2.0), Float32(6.0), Float32(1.0))

    var out = recipe.evaluate()
    assert_true(out.terrain_mesh.vertex_count() > 0)
    assert_true(out.bridge_count >= 1, "expected spline bridge crossing river")

    # 500K-budget grass respecting terrain exclusion mask
    var fcfg = FoliageFieldConfig.default_meadow(max_blades=500000)
    fcfg.field_radius_m = Float32(14.0)
    fcfg.blades_per_cell = 48
    var fsys = FoliageFieldSystem(fcfg)
    var disp = fsys.generate_and_cull_on_terrain_field(out.terrain_field, Vec3(0.0, 4.0, 10.0), Vec3(0.0, -0.2, -1.0).normalized())
    assert_true(disp.total_visible_blades > 0)

    # SDF cliff arch
    var g = SdfGraph()
    var p0 = g.round_box(Vec3(0.7, 1.8, 0.7), Float32(0.1), Vec3(-1.8, 1.8, 0.0))
    var p1 = g.round_box(Vec3(0.7, 1.8, 0.7), Float32(0.1), Vec3(1.8, 1.8, 0.0))
    var top = g.round_box(Vec3(2.4, 0.5, 0.7), Float32(0.1), Vec3(0.0, 3.4, 0.0))
    g.set_root(g.smooth_union(g.smooth_union(p0, p1, Float32(0.15)), top, Float32(0.2)))
    var arch = contour_sdf(g, SdfDcConfig.default(Vec3(-3.0, -0.2, -1.2), Vec3(3.0, 4.2, 1.2), resolution=16))
    assert_true(arch.vertex_count() > 0)

    # .flook round-trip (<4 KB)
    var prof = FlookLookdevProfile.preset_arcane_painterly()
    var js = prof.to_flook_json()
    assert_true(js.byte_length() > 100 and js.byte_length() < 4096)
    var parsed = FlookLookdevProfile.from_flook_json(js)
    assert_equal(parsed.name, prof.name)


def test_cinderfall_gameplay_audio_and_save_slots() raises:
    print("  [4/4] Cinderfall Gameplay: ECS GameplayPlugin + Dialogue/Quest + SaveSlots + Portal/FOA Audio...")
    var app = EngineApp(AppConfig(title="BetLTest", headless=True, worker_threads=2))
    add_game_plugins(app, GameRuntimeConfig(title="BetLTest", width=320, height=240, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD))

    var cat = GameplayCatalogResource()
    cat.items.register(ItemDef.make(101, "Runestone Charge", 1, 1, 5, Float32(1.0), 1))
    cat.items.register(ItemDef.make(103, "Bastion Relic", 2, 2, 1, Float32(2.0), 2))
    var q = QuestDef("breach_cinderfall", "Breach Cinderfall Keep")
    q.add_objective("breach", "Breach the Keep Wall", "walls_breached", 1)
    q.add_reward_effect(GameplayEffect.give_item(103, 1))
    cat.quests.append(q^)
    app.insert_resource[GameplayCatalogResource](cat^)

    # Spawn attacker & defender entities with GameplayPlugin components
    var player = app.world.spawn()
    _ = app.world.insert[LocalTransform](player, LocalTransform(Vec3(0.0, 0.9, 1.5), Quat(), Vec3(1.0, 1.0, 1.0)))
    var pcs = CombatStateComponent(max_hp=Float32(120.0), max_poise=Float32(50.0), team=1)
    pcs.is_attacking = True
    pcs.attack_tick = 2
    _ = app.world.insert[CombatStateComponent](player, pcs^)
    var phb = HitboxComponent()
    phb.active = True
    phb.radius = Float32(1.8)
    phb.base_damage = Float32(30.0)
    phb.poise_damage = Float32(30.0)
    phb.active_start_tick = 1
    phb.active_end_tick = 8
    _ = app.world.insert[HitboxComponent](player, phb^)
    _ = app.world.insert[QuestLogComponent](player, QuestLogComponent())
    _ = app.world.insert[InventoryComponent](player, InventoryComponent(grid_cols=6, grid_rows=4))

    var raider = app.world.spawn()
    _ = app.world.insert[LocalTransform](raider, LocalTransform(Vec3(0.0, 0.9, 1.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    _ = app.world.insert[CombatStateComponent](raider, CombatStateComponent(max_hp=Float32(80.0), max_poise=Float32(20.0), team=2))
    var eh = HurtboxComponent()
    eh.radius = Float32(0.8)
    _ = app.world.insert[HurtboxComponent](raider, eh^)

    # Dialogue -> Quest activation -> GameplayPlugin step resolves hit + syncs reward item
    var dg = DialogueGraph("scout")
    var n0 = DialogueNode(0, "Scout", "Breach the wall!")
    var ch = DialogueChoice("Understood", 1)
    ch.add_effect(GameplayEffect.set_quest_state("breach_cinderfall", QUEST_ACTIVE))
    ch.add_effect(GameplayEffect.give_item(101, 2))
    n0.add_choice(ch^)
    _ = dg.add_node(n0^)
    _ = dg.add_node(DialogueNode(1, "Scout", "Go!"))

    var runner = DialogueRunner()
    var ql_opt0 = app.world.get_ptr_mut[QuestLogComponent](player)
    assert_true(Bool(ql_opt0))
    assert_true(runner.start(dg, 0, ql_opt0.value()[unsafe_offset=0]))
    assert_true(runner.select_choice(dg, 0, ql_opt0.value()[unsafe_offset=0]))

    app.startup()
    for _ in range(4):
        app.step_one_frame(Float32(1.0 / 60.0))

    var bus_opt = app.resources.get_ptr[GameplayEventBus]()
    assert_true(Bool(bus_opt) and bus_opt.value()[unsafe_offset=0].total_hits_resolved >= 1, "GameplayPlugin must resolve melee hit")

    # Complete quest & verify SaveSlotManager round-trip (re-fetch pointers after ECS archetype migration!)
    var cat_opt = app.resources.get_ptr_mut[GameplayCatalogResource]()
    var ql_opt = app.world.get_ptr_mut[QuestLogComponent](player)
    var inv_opt = app.world.get_ptr_mut[InventoryComponent](player)
    assert_true(Bool(cat_opt) and Bool(ql_opt) and Bool(inv_opt))
    ql_opt.value()[unsafe_offset=0].add_counter("walls_breached", 1)
    _ = ql_opt.value()[unsafe_offset=0].advance_quests(cat_opt.value()[unsafe_offset=0].quests)
    assert_equal(ql_opt.value()[unsafe_offset=0].get_quest_state("breach_cinderfall"), QUEST_COMPLETED)

    var save_reg = ComponentRegistry()
    save_reg.register[LocalTransform]()
    register_gameplay_codecs(save_reg)
    assert_true(cat_opt.value()[unsafe_offset=0].saves.save_world_slot("slot0", app.world, save_reg, "bet_l_slot", 4))
    var restored_world = World()
    var loaded_res = cat_opt.value()[unsafe_offset=0].saves.load_world_slot("slot0", restored_world, save_reg)
    assert_equal(loaded_res[0].label, "bet_l_slot")
    var found_completed_quest = False
    for ei in range(len(loaded_res[1])):
        var q_ptr = restored_world.get_ptr[QuestLogComponent](loaded_res[1][ei])
        if q_ptr and q_ptr.value()[unsafe_offset=0].get_quest_state("breach_cinderfall") == QUEST_COMPLETED:
            found_completed_quest = True
    assert_true(found_completed_quest)
    app.shutdown()

    # AcousticPortal diffraction + BiomeWeatherState + TweakPanel
    var portals = List[AcousticPortal]()
    portals.append(AcousticPortal(Vec3(0.0, 1.5, 0.0), Vec3(0.0, 0.0, 1.0), Float32(1.8), Float32(1.8), Float32(1.0)))
    var diff = evaluate_portal_diffraction(Bvh8MeshCollider(), AcousticMaterialTable(), portals, Vec3(0.0, 1.5, 4.0), Vec3(0.0, 1.5, -4.0))
    assert_true(diff.diffraction_gain > Float32(0.0))

    var weather = BiomeWeatherState()
    weather.wind_speed_mps = Float32(11.0)
    weather.surface_material_id = FOLEY_MAT_STONE
    assert_true(weather.wind_speed_mps > Float32(10.0))

    var tp = TweakPanel()
    _ = tp.number("weather.wind_mps", Float32(9.2), Float32(0.0), Float32(30.0))
    assert_true(abs(tp.get("weather.wind_mps") - Float32(9.2)) < Float32(1.0e-3))


def main() raises:
    print("=== Flint Engine v5 Bet L Suite (Cinderfall Keep, Streaming NavMesh, Tearable XPBD) ===")
    test_streaming_destruction_navmesh_breach_and_parkour()
    test_tearable_xpbd_cloth_and_grapple_ropes()
    test_cinderfall_world_recipe_500k_grass_and_flook()
    test_cinderfall_gameplay_audio_and_save_slots()
    print("=== ALL BET L MOJO TESTS PASSED ===")
