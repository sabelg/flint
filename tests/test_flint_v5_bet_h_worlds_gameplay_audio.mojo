"""Bet H Comprehensive Verification Suite.

Covers Living Worlds PCG (`terrain_graph`, `grammar_wfc`, `world_recipe`),
commercial `flint.gameplay` kit (`combat`, `dialogue_quest`, `inventory_save`),
parkour traversal (`flint.traversal.parkour`), 3D Voronoi structural destruction
(`flint.physics.destruction`), and adaptive spatial audio (`ambisonics`,
`convolution`, `acoustics` portal diffraction, `biome_soundscape`).
"""
from std.collections import List
from std.math import abs, isfinite, sin, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.assets.json import parse_json
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh
from flint.devtools.tweaks import TweakPanel
from flint.ecs.world import Entity, World
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import LocalTransform
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.character import CharacterController
from flint.physics.vehicle import VehicleChassis
from flint.physics.world import PhysicsWorld
from flint.anim.neural_motion import NeuralInbetweenComponent

from flint.procedural.terrain_graph import (
    HydraulicErosionConfig,
    SplineNetworkGraph,
    TerrainField,
    TerrainSpline,
    ThermalErosionConfig,
)
from flint.procedural.grammar_wfc import (
    BuildingStyle,
    FACE_NEG_X,
    FACE_NEG_Y,
    FACE_NEG_Z,
    FACE_POS_X,
    FACE_POS_Y,
    FACE_POS_Z,
    SOCK_GROUND,
    ScopeBox,
    WFC_ROLE_HOUSE,
    WfcGrid3D,
    WfcTileDef,
    WfcTileSet,
    build_wfc_settlement_mesh,
    synthesize_split_grammar_building,
)
from flint.procedural.world_recipe import (
    RECIPE_OP_BIOME_SCATTER,
    RECIPE_OP_SDF_PROP,
    RECIPE_OP_SPLINE_CARVE,
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WEATHERING,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.gameplay import (
    COND_FLAG_TRUE,
    COND_HAS_ITEM,
    CombatStateComponent,
    DMG_FIRE,
    DMG_PHYSICAL,
    DamageEvent,
    DamageEventRing,
    DialogueChoice,
    DialogueGraph,
    DialogueNode,
    DialogueRunner,
    DialogueRunnerComponent,
    EQUIP_SLOT_ARMOR,
    EQUIP_SLOT_WEAPON,
    GameplayCatalogResource,
    GameplayCondition,
    GameplayEffect,
    GameplayEventBus,
    GameplayPlugin,
    HitboxComponent,
    HurtboxComponent,
    InventoryComponent,
    ItemCatalog,
    ItemDef,
    QUEST_ACTIVE,
    QUEST_COMPLETED,
    QUEST_LOCKED,
    QuestDef,
    QuestLogComponent,
    SaveSlotManager,
    WorldSaveSnapshot,
    evaluate_combat_hit,
    register_gameplay_codecs,
    step_combat_tick,
)
from flint.gameplay.plugin import (
    DIALOGUE_START_AT_ENTRY,
    DialogueEntryRegistryResource,
    dialogue_entry_node_id,
    start_dialogue_at_entry,
    use_consumable_item,
)
from flint.app.engine_app import AppConfig, EngineApp
from flint.narrative.kit import (
    ItemDatabase,
    NarrativePlugin,
    compile_dialogue_json_to_catalog,
    compile_items_json_to_catalog,
    compile_items_to_gameplay_catalog,
    narrative_item_id_hash,
)
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, Parent
from flint.traversal import (
    PARKOUR_LEDGE_MANTLE,
    PARKOUR_VAULT,
    PARKOUR_WALL_RUN_RIGHT,
    ParkourSolver,
)
from flint.physics.destruction import fracture_box_voronoi
from flint.audio.foley import FOLEY_MAT_STONE, ModalFoleyBank
from flint.audio.ambisonics import FoaBus, FoaDecoder, FoaRotator
from flint.audio.convolution import (
    PartitionedConvolver,
    StereoPartitionedConvolver,
    synthesize_procedural_room_ir,
)
from flint.audio.acoustics import (
    AcousticMaterialTable,
    AcousticPortal,
    MAT_CONCRETE,
    evaluate_emitter_acoustics,
    evaluate_portal_diffraction,
)
from flint.audio.biome_soundscape import (
    BiomeSoundscapeGenerator,
    BiomeWeatherState,
    VehicleSoundscapeGenerator,
)


def _append_wall_quad(
    mut verts: List[Vec3],
    mut indices: List[Int32],
    mut mats: List[UInt16],
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    mat_id: UInt16,
):
    var base = Int32(len(verts))
    verts.append(a)
    verts.append(b)
    verts.append(c)
    verts.append(d)
    indices.append(base)
    indices.append(base + 1)
    indices.append(base + 2)
    indices.append(base)
    indices.append(base + 2)
    indices.append(base + 3)
    mats.append(mat_id)
    mats.append(mat_id)


def test_terrain_erosion_and_spline_carving() raises:
    var tf = TerrainField.from_procedural_noise(32, 32, 2.0, 14.0, 0.04, 0.35, 42)
    var mass0 = tf.total_mass()

    # 1. Hydraulic erosion mass conservation
    var hcfg = HydraulicErosionConfig()
    hcfg.num_droplets = 1200
    hcfg.max_lifetime = 32
    hcfg.seed = 99
    var hstats = tf.erode_hydraulic(hcfg)
    assert_true(hstats.steps_executed > 0)
    assert_true(hstats.total_eroded > 0.0)
    assert_true(hstats.total_deposited > 0.0)
    assert_true(abs(hstats.mass_delta) < 1.0e-2)
    assert_true(abs(tf.total_mass() - mass0) < 1.0e-2)

    # 2. Thermal talus erosion mass conservation
    var tcfg = ThermalErosionConfig()
    tcfg.iterations = 10
    tcfg.talus_angle_deg = 22.0
    var tstats = tf.erode_thermal(tcfg)
    assert_true(tstats.steps_executed == 10)
    assert_true(abs(tstats.mass_delta) < 1.0e-2)
    assert_true(abs(tf.total_mass() - mass0) < 2.0e-2)

    # 3. Spline river + crossing road carver + auto-bridge + biome exclusion masks
    var net = SplineNetworkGraph()
    var river_pts = List[Vec3]()
    river_pts.append(Vec3(30.0, 0.0, 4.0))
    river_pts.append(Vec3(30.0, 0.0, 22.0))
    river_pts.append(Vec3(32.0, 0.0, 42.0))
    river_pts.append(Vec3(32.0, 0.0, 58.0))
    _ = net.add_spline(TerrainSpline.river(1, river_pts^, 3.0, 2.0, 2.5))

    var road_pts = List[Vec3]()
    road_pts.append(Vec3(6.0, 0.0, 30.0))
    road_pts.append(Vec3(22.0, 0.0, 30.0))
    road_pts.append(Vec3(40.0, 0.0, 32.0))
    road_pts.append(Vec3(56.0, 0.0, 32.0))
    _ = net.add_spline(TerrainSpline.road(2, road_pts^, 2.4, 2.0, 1.4))

    var carved = net.carve(tf)
    assert_true(carved.river_water_mesh.triangle_count() > 0)
    assert_true(carved.road_mesh.triangle_count() > 0)
    assert_true(carved.bridge_count >= 1)
    assert_true(carved.bridge_mesh.triangle_count() > 0)
    assert_true(len(carved.exclusion_zones) > 4)
    assert_true(carved.heightfield.nx == 32 and carved.heightfield.nz == 32)

    # Verify exclusion zones actually block points right on the crossing
    var blocked_crossing = False
    for i in range(len(carved.exclusion_zones)):
        if carved.exclusion_zones[i].contains(Vec3(31.0, 0.0, 31.0)):
            blocked_crossing = True
            break
    assert_true(blocked_crossing)

    var tmesh = tf.to_native_mesh()
    assert_equal(tmesh.vertex_count(), 32 * 32)
    assert_equal(tmesh.triangle_count(), 31 * 31 * 2)
    print("[PASS] test_terrain_erosion_and_spline_carving")


def test_wfc_backtracking_and_split_grammar() raises:
    # 1. Full 3D settlement preset solve + adjacency validity + mesh/proxy/exclusion emission
    var ts = WfcTileSet.settlement_preset()
    var grid = WfcGrid3D(4, 2, 4, ts)
    var res = grid.solve(2026, 512)
    assert_true(res.solved)
    assert_true(grid.verify_adjacency(res))
    var proxies = grid.to_layout_proxies(res, Vec3(), 6.0, 4.0)
    var zones = grid.to_exclusion_zones(res, Vec3(), 6.0, 4.0)
    assert_true(len(proxies) > 0)
    assert_equal(len(proxies), len(zones))
    var smesh = build_wfc_settlement_mesh(grid, res, Vec3(), 6.0, 4.0)
    assert_true(smesh.triangle_count() > 20)

    # 2. Explicit backtracking verification with a 2x2 arc-consistent cycle trap:
    #    Every high-weight tile has local 1-hop support so initial AC-3 leaves all alive,
    #    but collapsing T0 forces T1 at (1,0) and T2 at (0,1), which contradict at (1,1).
    #    The solver MUST backtrack (backtracks >= 1), ban T0, and recover the valid U solution!
    var bt_ts = WfcTileSet()
    # 0: U (low weight universal safe tile)
    bt_ts.add_tile(WfcTileDef.make(0, "U", 0, 0, 0, 0, 0, 0, 0.01, True, False, 0, WFC_ROLE_HOUSE), False)
    # 1: T0 (+X=1, +Z=2, high weight trap)
    bt_ts.add_tile(WfcTileDef.make(1, "T0", 1, 9, 0, 0, 2, 9, 100.0, True, False, 0, WFC_ROLE_HOUSE), False)
    # 2: T1 (-X=1, +Z=3)
    bt_ts.add_tile(WfcTileDef.make(2, "T1", 9, 1, 0, 0, 3, 9, 100.0, True, False, 0, WFC_ROLE_HOUSE), False)
    # 3: T2 (+X=4, -Z=2)
    bt_ts.add_tile(WfcTileDef.make(3, "T2", 4, 9, 0, 0, 9, 2, 100.0, True, False, 0, WFC_ROLE_HOUSE), False)
    # 4: T3a (-X=5, -Z=3) & 5: T3b (-X=4, -Z=6) -> neither matches both T1(+Z=3) and T2(+X=4)!
    bt_ts.add_tile(WfcTileDef.make(4, "T3a", 9, 5, 0, 0, 9, 3, 100.0, True, False, 0, WFC_ROLE_HOUSE), False)
    bt_ts.add_tile(WfcTileDef.make(5, "T3b", 9, 4, 0, 0, 9, 6, 100.0, True, False, 0, WFC_ROLE_HOUSE), False)
    # 6: T1b (-X=7, +Z=6), 7: T2b (+X=5, -Z=8), 8: T0b (+X=7, +Z=8) complete 1-hop AC-3 support
    #    for EVERY tile on all 4 edges, while swapped diagonal parity makes all non-U 2x2 cycles UNSAT!
    bt_ts.add_tile(WfcTileDef.make(6, "T1b", 9, 7, 0, 0, 6, 9, 50.0, True, False, 0, WFC_ROLE_HOUSE), False)
    bt_ts.add_tile(WfcTileDef.make(7, "T2b", 5, 9, 0, 0, 9, 8, 50.0, True, False, 0, WFC_ROLE_HOUSE), False)
    bt_ts.add_tile(WfcTileDef.make(8, "T0b", 7, 9, 0, 0, 8, 9, 50.0, True, False, 0, WFC_ROLE_HOUSE), False)
    var bt_grid = WfcGrid3D(2, 1, 2, bt_ts)
    var bt_res = bt_grid.solve(7, 128)
    assert_true(bt_res.solved)
    assert_true(bt_res.backtracks >= 1)
    assert_true(bt_grid.verify_adjacency(bt_res))

    # 3. Split-grammar architectural synthesizer
    var style = BuildingStyle()
    style.stories = 3
    style.use_arcade_ground = True
    style.use_mullion_facade = True
    style.roof_pitch_height = 2.0
    var b_out = synthesize_split_grammar_building(ScopeBox(Vec3(10.0, 2.0, -5.0), Vec3(8.0, 10.8, 6.0), 0.35), style, 42)
    assert_true(b_out.mesh.triangle_count() > 40)
    assert_equal(len(b_out.weathering_splats), b_out.mesh.vertex_count())
    assert_true(b_out.exclusion_zone.contains(Vec3(10.0, 4.0, -5.0)))
    assert_equal(b_out.layout_proxy.entity_id, 42)
    print("[PASS] test_wfc_backtracking_and_split_grammar")


def test_world_recipe_dag_caching_and_tweak_panel() raises:
    var g = WorldRecipeGraph()
    var n_terrain = g.add_node("terrain", RECIPE_OP_TERRAIN, 101)
    _ = g.set_param(n_terrain, "grid_size", 16.0, 8.0, 64.0, 4.0)
    _ = g.set_param(n_terrain, "height_scale", 8.0, 1.0, 40.0, 0.5)
    _ = g.set_param(n_terrain, "erosion_droplets", 200.0, 0.0, 2000.0, 50.0)
    _ = g.set_param(n_terrain, "thermal_iters", 2.0, 0.0, 16.0, 1.0)

    var r_pts = List[Vec3]()
    r_pts.append(Vec3(14.0, 0.0, 2.0))
    r_pts.append(Vec3(14.0, 0.0, 28.0))
    _ = g.splines.add_spline(TerrainSpline.river(1, r_pts^, 2.2, 1.5, 1.8))

    var in_spline = List[Int]()
    in_spline.append(n_terrain)
    var n_spline = g.add_node("splines", RECIPE_OP_SPLINE_CARVE, 102, in_spline)

    var n_sdf = g.add_node("arch_prop", RECIPE_OP_SDF_PROP, 103)
    _ = g.set_param(n_sdf, "resolution", 10.0, 8.0, 24.0, 2.0)
    _ = g.set_param(n_sdf, "radius", 1.2, 0.5, 4.0, 0.1)

    var n_wfc = g.add_node("village", RECIPE_OP_WFC_SETTLEMENT, 104)
    _ = g.set_param(n_wfc, "grid_x", 3.0, 2.0, 8.0, 1.0)
    _ = g.set_param(n_wfc, "grid_y", 2.0, 1.0, 4.0, 1.0)
    _ = g.set_param(n_wfc, "grid_z", 3.0, 2.0, 8.0, 1.0)

    var in_biome = List[Int]()
    in_biome.append(n_spline)
    in_biome.append(n_wfc)
    var n_biome = g.add_node("forest", RECIPE_OP_BIOME_SCATTER, 105, in_biome)
    _ = g.set_param(n_biome, "density_scale", 1.0, 0.2, 3.0, 0.1)

    var in_weather = List[Int]()
    in_weather.append(n_sdf)
    var n_weather = g.add_node("weathering", RECIPE_OP_WEATHERING, 106, in_weather)
    _ = g.set_param(n_weather, "moss_strength", 0.7, 0.0, 1.0, 0.05)

    # First cook: all 6 nodes recompute
    var out1 = g.evaluate()
    assert_equal(out1.nodes_recomputed, 6)
    assert_equal(out1.nodes_cached, 0)
    assert_true(out1.terrain_mesh.triangle_count() > 0)
    assert_true(out1.sdf_prop_mesh.triangle_count() > 0)
    assert_true(out1.settlement_mesh.triangle_count() > 0)
    assert_true(len(out1.weathering_splats) > 0)

    # Second cook with zero edits: 100% cache hit
    var out2 = g.evaluate()
    assert_equal(out2.nodes_recomputed, 0)
    assert_equal(out2.nodes_cached, 6)

    # F6 TweakPanel binding + editing a downstream leaf parameter only recomputes 1 node!
    var panel = TweakPanel()
    g.bind_to_tweak_panel(panel, "world.")
    assert_true(panel.find("world.weathering.moss_strength") >= 0)
    assert_true(panel.set("world.weathering.moss_strength", Float32(0.25)))
    var changed = g.sync_from_tweak_panel(panel, "world.")
    assert_equal(changed, 1)

    var out3 = g.evaluate()
    assert_equal(out3.nodes_recomputed, 1)
    assert_equal(out3.nodes_cached, 5)

    # JSON & binary round-trip
    var js = g.to_json()
    var g_json = WorldRecipeGraph.from_json(js)
    assert_equal(len(g_json.nodes), 6)
    assert_true(abs(g_json.get_param(n_weather, "moss_strength", 0.0) - Float32(0.25)) < Float32(1.0e-4))

    var bw = BlobWriter()
    g.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var g_bin = WorldRecipeGraph.read_bin(br)
    assert_equal(len(g_bin.nodes), 6)
    assert_true(abs(g_bin.get_param(n_terrain, "height_scale", 0.0) - Float32(8.0)) < Float32(1.0e-4))
    print("[PASS] test_world_recipe_dag_caching_and_tweak_panel")


def test_gameplay_combat_dialogue_quest_inventory_save() raises:
    # 1. ComponentRegistry registration
    var reg = ComponentRegistry.with_builtins()
    register_gameplay_codecs(reg)
    assert_true(reg.find_by_name("CombatStateComponent") >= 0)
    assert_true(reg.find_by_name("HitboxComponent") >= 0)
    assert_true(reg.find_by_name("HurtboxComponent") >= 0)
    assert_true(reg.find_by_name("QuestLogComponent") >= 0)
    assert_true(reg.find_by_name("InventoryComponent") >= 0)

    # 2. Combat determinism: DamageTable, hit-stop, i-frames, poise stagger, duplicate-swing guard
    var attacker = CombatStateComponent(100.0, 60.0, 0)
    attacker.is_attacking = True
    var defender = CombatStateComponent(100.0, 40.0, 1)
    defender.damage_table.set_multiplier(DMG_FIRE, 1.5)

    var hb = HitboxComponent()
    hb.active = True
    hb.attack_id = UInt64(101)
    hb.team = 0
    hb.base_damage = 20.0
    hb.poise_damage = 45.0
    hb.damage_type = DMG_FIRE
    hb.hitstop_ticks = 3
    hb.iframe_grant_ticks = 5

    var hurt = HurtboxComponent()
    var hit1 = evaluate_combat_hit(hb, Vec3(0.0, 1.0, 0.0), attacker, hurt, Vec3(0.2, 1.0, 0.0), defender, 1, 2)
    assert_true(hit1[0])
    assert_true(abs(hit1[1].final_damage - Float32(30.0)) < Float32(1.0e-3))  # 20 * 1.5 fire weakness
    assert_true(hit1[1].caused_stagger)
    assert_true(defender.is_staggered)
    assert_equal(attacker.hitstop_ticks, 3)
    assert_equal(defender.iframe_ticks, 5)

    # Same swing or i-frame active must NOT hit again
    var hit_dup = evaluate_combat_hit(hb, Vec3(0.0, 1.0, 0.0), attacker, hurt, Vec3(0.2, 1.0, 0.0), defender, 1, 2)
    assert_false(hit_dup[0])

    # Hit-stop freezes attack_tick for 3 ticks, then resumes
    var atk_before = attacker.attack_tick
    for _ in range(3):
        step_combat_tick(attacker, Float32(1.0 / 60.0))
    assert_equal(attacker.attack_tick, atk_before)
    step_combat_tick(attacker, Float32(1.0 / 60.0))
    assert_equal(attacker.attack_tick, atk_before + 1)

    # 3. Dialogue + Quest Graph + Inventory coupling
    var catalog = ItemCatalog()
    catalog.register(ItemDef.make(10, "Iron Sword", 1, 1, 3, 4.5, EQUIP_SLOT_WEAPON))
    catalog.register(ItemDef.make(20, "Healing Herb", 5, 1, 1, 0.4))
    catalog.register(ItemDef.make(30, "Ancient Key", 1, 2, 1, 0.5))

    var inv = InventoryComponent(4, 4, 25.0)
    assert_equal(inv.add_item(catalog, 10, 1), 1)
    assert_equal(inv.add_item(catalog, 20, 7), 7)  # 2 stacks (5 + 2)
    assert_true(inv.equip_item(catalog, 10))
    assert_equal(inv.equipped[EQUIP_SLOT_WEAPON], 10)

    var quests = List[QuestDef]()
    var q1 = QuestDef("q_ruins", "Clear the Ruins")
    q1.add_objective("slay_3", "Defeat 3 guardians", "guardians_slain", 3)
    q1.add_reward_effect(GameplayEffect.give_item(30, 1))
    q1.add_reward_effect(GameplayEffect.set_flag("ruins_cleared"))
    quests.append(q1^)

    var dlg = DialogueGraph("elder")
    var n0 = DialogueNode(0, "Elder", "Will you clear the ruins?")
    var c_accept = DialogueChoice("Yes, I accept.", 1)
    c_accept.add_effect(GameplayEffect.set_quest_state("q_ruins", QUEST_ACTIVE))
    n0.add_choice(c_accept^)
    var c_secret = DialogueChoice("Use ancient key.", -1)
    c_secret.add_condition(GameplayCondition.has_item(30, 1))
    n0.add_choice(c_secret^)
    _ = dlg.add_node(n0^)
    _ = dlg.add_node(DialogueNode(1, "Elder", "May fortune guide you."))

    var qlog = QuestLogComponent()
    var runner = DialogueRunner()
    assert_true(runner.start(dlg, 0, qlog))
    var avail = runner.available_choice_indices(dlg, qlog, 30, inv.count_item(30))
    assert_equal(len(avail), 1)  # Secret choice locked until key acquired
    assert_true(runner.select_choice(dlg, 0, qlog))
    assert_equal(qlog.get_quest_state("q_ruins"), QUEST_ACTIVE)

    qlog.add_counter("guardians_slain", 3)
    var done = qlog.advance_quests(quests)
    assert_equal(len(done), 1)
    assert_equal(qlog.get_quest_state("q_ruins"), QUEST_COMPLETED)
    assert_true(qlog.has_flag("ruins_cleared"))
    inv.apply_quest_item_deltas(catalog, qlog)
    assert_equal(inv.count_item(30), 1)

    # 4. Canonical ECS WorldSaveSnapshot (`FSAV` v4) Save-Slot Manager round-trip & tamper detection
    var save_reg = ComponentRegistry()
    save_reg.register[LocalTransform]()
    register_gameplay_codecs(save_reg)
    var save_world = World()
    var pe = save_world.spawn()
    _ = save_world.insert[LocalTransform](pe, LocalTransform(Vec3(12.5, 3.25, -7.5)))
    _ = save_world.insert[CombatStateComponent](pe, defender.copy())
    _ = save_world.insert[QuestLogComponent](pe, qlog.copy())
    _ = save_world.insert[InventoryComponent](pe, inv.copy())

    var mgr = SaveSlotManager()
    assert_true(mgr.save_world_slot("slot_01", save_world, save_reg, "chapter_1", 1234))
    assert_true(mgr.has_slot("slot_01"))
    var load_world = World()
    var loaded_res = mgr.load_world_slot("slot_01", load_world, save_reg)
    assert_equal(loaded_res[0].tick, 1234)
    assert_equal(loaded_res[0].label, "chapter_1")
    assert_equal(len(loaded_res[1]), 1)
    var le = loaded_res[1][0]
    assert_true(abs(load_world.get_ptr[LocalTransform](le).value()[unsafe_offset=0].translation.x - Float32(12.5)) < Float32(1.0e-5))
    assert_true(abs(load_world.get_ptr[CombatStateComponent](le).value()[unsafe_offset=0].hp - defender.hp) < Float32(1.0e-5))
    assert_equal(load_world.get_ptr[QuestLogComponent](le).value()[unsafe_offset=0].get_quest_state("q_ruins"), QUEST_COMPLETED)
    assert_equal(load_world.get_ptr[InventoryComponent](le).value()[unsafe_offset=0].count_item(30), 1)
    assert_equal(load_world.get_ptr[InventoryComponent](le).value()[unsafe_offset=0].equipped[EQUIP_SLOT_WEAPON], 10)

    # Tampered blob must fail checksum verification
    var raw_blob = WorldSaveSnapshot.capture(save_world, save_reg, "chapter_1", 1234).serialize_blob()
    raw_blob[len(raw_blob) - 1] ^= UInt8(0xFF)
    var tampered_failed = False
    try:
        _ = WorldSaveSnapshot.deserialize_blob(raw_blob^)
    except:
        tampered_failed = True
    assert_true(tampered_failed)

    # Bounded DamageEventRing cap & auto-drain (#095)
    var ev_ring = DamageEventRing(max_events=4)
    for k in range(10):
        var dev = DamageEvent()
        dev.attacker_id = k
        dev.final_damage = Float32(k + 1)
        ev_ring.push(dev)
    assert_equal(len(ev_ring.events), 4)
    assert_equal(ev_ring.total_recorded, 10)
    assert_equal(ev_ring.total_evicted, 6)
    assert_equal(ev_ring.events[0].attacker_id, 6)
    var drained_evs = ev_ring.drain()
    assert_equal(len(drained_evs), 4)
    assert_equal(len(ev_ring.events), 0)

    # JSON round-trip on SerializableComponent codecs
    var c_json = defender.write_json()
    var c_bytes = List[UInt8](capacity=c_json.byte_length())
    for b in c_json.as_bytes():
        c_bytes.append(b)
    var c_doc = parse_json(c_bytes)
    var c_rt = CombatStateComponent.read_json(c_doc, c_doc.root)
    assert_true(abs(c_rt.hp - defender.hp) < Float32(1.0e-4))
    assert_equal(c_rt.is_staggered, defender.is_staggered)

    var inv_json = inv.write_json()
    var inv_bytes = List[UInt8](capacity=inv_json.byte_length())
    for b in inv_json.as_bytes():
        inv_bytes.append(b)
    var inv_doc = parse_json(inv_bytes)
    var inv_rt = InventoryComponent.read_json(inv_doc, inv_doc.root)
    assert_equal(inv_rt.count_item(30), 1)
    assert_equal(inv_rt.equipped[EQUIP_SLOT_WEAPON], 10)
    print("[PASS] test_gameplay_combat_dialogue_quest_inventory_save")


def test_parkour_vault_mantle_wallrun_and_neural_blend() raises:
    var phys = PhysicsWorld()
    # Ground plane
    _ = phys.add_box(Vec3(0.0, -0.5, 0.0), Vec3(40.0, 0.5, 40.0), 0.0)
    # 1. Waist-high vault barrier (height 0.9m, depth 0.5m) at z = 1.2
    _ = phys.add_box(Vec3(0.0, 0.45, 1.2), Vec3(2.0, 0.45, 0.25), 0.0)
    # 2. Climbable 1.9m ledge platform at x = 10, z = 2.0 (deep platform so not vaultable)
    _ = phys.add_box(Vec3(10.0, 0.95, 2.5), Vec3(2.5, 0.95, 1.6), 0.0)
    # 3. Vertical wall for airborne right wall-run at x = 21.0
    _ = phys.add_box(Vec3(21.0, 2.5, 0.0), Vec3(0.25, 2.5, 8.0), 0.0)

    var solver = ParkourSolver()
    var neural = NeuralInbetweenComponent()

    # Probe 1: Vault
    var kcc_v = CharacterController(Vec3(0.0, 0.9, 0.2))
    kcc_v.grounded = True
    var p_vault = solver.probe_environment(phys, kcc_v, Vec3(0.0, 0.0, 1.0))
    assert_true(p_vault.detected)
    assert_equal(p_vault.action, PARKOUR_VAULT)
    assert_true(solver.begin_action(p_vault))
    var mid_sample = solver.step(solver.duration_sec * Float32(0.5), kcc_v)
    assert_true(mid_sample.active)
    assert_true(mid_sample.active_pd_blend_weight < Float32(0.6))
    solver.apply_to_neural_inbetween(mid_sample, neural)
    assert_true(abs(neural.ragdoll_blend_weight - mid_sample.active_pd_blend_weight) < Float32(1.0e-5))
    var end_sample = solver.step(solver.duration_sec * Float32(0.6), kcc_v)
    assert_true(end_sample.progress >= Float32(0.99))
    assert_true(kcc_v.pos.z > Float32(1.4))  # Cleared past the barrier

    # Probe 2: Ledge Mantle
    var kcc_m = CharacterController(Vec3(10.0, 0.9, 0.1))
    kcc_m.grounded = True
    var p_mantle = solver.probe_environment(phys, kcc_m, Vec3(0.0, 0.0, 1.0))
    assert_true(p_mantle.detected)
    assert_equal(p_mantle.action, PARKOUR_LEDGE_MANTLE)
    assert_true(solver.begin_action(p_mantle))
    for _ in range(10):
        _ = solver.step(solver.duration_sec * Float32(0.12), kcc_m)
    assert_true(kcc_m.foot_position().y > Float32(1.75))

    # Probe 3: Airborne Right Wall-Run (facing -Z in right-handed Y-up, +X wall at x=21.0 is on RIGHT)
    var kcc_w = CharacterController(Vec3(20.1, 2.2, 0.0))
    kcc_w.grounded = False
    kcc_w.velocity = Vec3(0.0, 0.5, -6.0)
    var p_wr = solver.probe_environment(phys, kcc_w, Vec3(0.0, 0.0, -1.0))
    assert_true(p_wr.detected)
    assert_equal(p_wr.action, PARKOUR_WALL_RUN_RIGHT)
    print("[PASS] test_parkour_vault_mantle_wallrun_and_neural_blend")


def test_voronoi_destruction_volume_collapse_and_foley() raises:
    var density = Float32(2400.0)
    var cluster = fracture_box_voronoi(
        Vec3(-1.0, 0.0, -1.0),
        Vec3(1.0, 4.0, 1.0),
        num_sites=14,
        density=density,
        tensile_strength=80.0,
        seed=555,
        foley_material_id=FOLEY_MAT_STONE,
    )
    assert_true(len(cluster.shards) >= 10)
    assert_true(len(cluster.bonds) > 10)

    # Exact watertight volume & mass conservation
    var expected_vol = Float32(16.0)
    var vol_err = abs(cluster.total_volume - expected_vol) / expected_vol
    assert_true(vol_err < Float32(1.0e-3))
    var expected_mass = expected_vol * density
    var mass_err = abs(cluster.total_mass - expected_mass) / expected_mass
    assert_true(mass_err < Float32(1.0e-3))

    # Verify every shard has positive finite volume, mesh triangles, and ConvexHull vertices
    for i in range(len(cluster.shards)):
        assert_true(cluster.shards[i].volume > Float32(0.0))
        assert_true(cluster.shards[i].mesh.triangle_count() >= 4)
        assert_true(len(cluster.shards[i].hull.vertices) >= 4)

    # Blast the lower base of the pillar -> severs supports -> unsupported upper shards collapse too!
    var phys = PhysicsWorld()
    var foley = ModalFoleyBank(48000.0, UInt64(12345))
    var triggers = cluster.apply_blast_impulse(Vec3(0.0, 0.4, 0.0), 3.0, 900.0, phys, foley)
    assert_true(len(triggers) >= 4)
    assert_equal(cluster.detached_count(), len(triggers))
    assert_equal(len(phys.bodies), len(triggers))

    # Verify modal foley rendered non-zero finite shatter audio
    var audio_lr = List[Float32]()
    foley.render_interleaved(audio_lr, 256, False)
    var peak = Float32(0.0)
    for i in range(len(audio_lr)):
        assert_true(isfinite(audio_lr[i]))
        var a = abs(audio_lr[i])
        if a > peak:
            peak = a
    assert_true(peak > Float32(1.0e-3))
    print("[PASS] test_voronoi_destruction_volume_collapse_and_foley")


def test_foa_ambisonics_energy_and_decoding() raises:
    var n = 256
    var mono = List[Float32](capacity=n)
    for i in range(n):
        mono.append(sin(Float32(i) * Float32(0.11)) * Float32(0.7))

    var bus = FoaBus(n)
    # Encode source directly to the left (-X in Flint coords -> +Y in Ambisonics)
    bus.encode_mono(mono, Vec3(-1.0, 0.15, -0.35), 1.0)
    var e_before = bus.total_energy()
    assert_true(e_before > 1.0)

    # 3D yaw/pitch/roll rotation must strictly conserve FOA soundfield energy
    var rot_euler = FoaRotator.from_euler(0.83, -0.41, 0.62)
    rot_euler.rotate_bus(bus)
    var e_after_euler = bus.total_energy()
    assert_true(abs(e_after_euler - e_before) / e_before < 1.0e-4)

    # Quaternion rotation must also conserve FOA energy
    var q = Quat(0.2, 0.5, -0.1, 0.84).normalized()
    var rot_q = FoaRotator.from_quat(q)
    rot_q.rotate_bus(bus)
    var e_after_q = bus.total_energy()
    assert_true(abs(e_after_q - e_before) / e_before < 1.0e-4)

    # Left-panned source decoded to stereo & binaural should be louder in Left channel than Right
    var left_bus = FoaBus(n)
    left_bus.encode_mono(mono, Vec3(-1.0, 0.0, 0.0), 1.0)
    var dec = FoaDecoder(48000.0)
    var st_lr = List[Float32]()
    dec.decode_stereo(left_bus, st_lr)
    var el_st = Float64(0.0)
    var er_st = Float64(0.0)
    for i in range(n):
        assert_true(isfinite(st_lr[i * 2 + 0]) and isfinite(st_lr[i * 2 + 1]))
        el_st += Float64(st_lr[i * 2 + 0] * st_lr[i * 2 + 0])
        er_st += Float64(st_lr[i * 2 + 1] * st_lr[i * 2 + 1])
    assert_true(el_st > er_st * 2.0)

    var bin_lr = List[Float32]()
    dec.decode_binaural(left_bus, bin_lr)
    var el_bin = Float64(0.0)
    var er_bin = Float64(0.0)
    for i in range(n):
        assert_true(isfinite(bin_lr[i * 2 + 0]) and isfinite(bin_lr[i * 2 + 1]))
        el_bin += Float64(bin_lr[i * 2 + 0] * bin_lr[i * 2 + 0])
        er_bin += Float64(bin_lr[i * 2 + 1] * bin_lr[i * 2 + 1])
    assert_true(el_bin > er_bin)
    print("[PASS] test_foa_ambisonics_energy_and_decoding")


def test_portal_diffraction_and_partitioned_convolution() raises:
    # 1. Portal diffraction around a dividing wall with an open doorway at x = +4.0
    var verts = List[Vec3]()
    var indices = List[Int32]()
    var mats = List[UInt16]()
    # Solid wall segment blocking direct line-of-sight at z = 0, x in [-8, +3]
    _append_wall_quad(
        verts, indices, mats,
        Vec3(-8.0, 0.0, 0.0), Vec3(3.0, 0.0, 0.0), Vec3(3.0, 4.0, 0.0), Vec3(-8.0, 4.0, 0.0),
        MAT_CONCRETE,
    )
    # Wall segment on far side of doorway x in [5, +10]
    _append_wall_quad(
        verts, indices, mats,
        Vec3(5.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0), Vec3(10.0, 4.0, 0.0), Vec3(5.0, 4.0, 0.0),
        MAT_CONCRETE,
    )
    var bvh = Bvh8MeshCollider.build(verts, indices, mats)
    var mat_tbl = AcousticMaterialTable()

    var listener = Vec3(0.0, 1.5, -3.0)
    var emitter = Vec3(0.0, 1.5, 3.0)

    var portals_open = List[AcousticPortal]()
    portals_open.append(AcousticPortal(Vec3(4.0, 1.5, 0.0), Vec3(0.0, 0.0, 1.0), 0.9, 1.2, 1.0))
    var res_open = evaluate_portal_diffraction(bvh, mat_tbl, portals_open, listener, emitter)
    assert_true(res_open.direct_blocked)
    assert_equal(res_open.portal_index, 0)
    assert_true(res_open.virtual_source_pos.x > Float32(2.8))  # Pans from the open doorway!
    assert_true(res_open.bend_angle_rad > Float32(0.5))
    assert_true(res_open.diffracted_path_dist > res_open.direct_dist)

    var portals_closed = List[AcousticPortal]()
    portals_closed.append(AcousticPortal(Vec3(4.0, 1.5, 0.0), Vec3(0.0, 0.0, 1.0), 0.9, 1.2, 0.0))
    var res_closed = evaluate_portal_diffraction(bvh, mat_tbl, portals_closed, listener, emitter)
    assert_true(res_closed.attenuation_db > res_open.attenuation_db + Float32(5.0))
    assert_true(res_open.diffraction_gain > res_closed.diffraction_gain)

    # Also verify backward-compatible evaluate_emitter_acoustics populates virtual_source_pos
    var occ = evaluate_emitter_acoustics(bvh, mat_tbl, listener, emitter)
    assert_true(occ.direct_blocked)
    assert_true(isfinite(occ.virtual_source_pos.x))

    # 2. Uniform Partitioned Overlap-Add FFT Convolution exact impulse & linear convolution accuracy
    var ir = List[Float32]()
    for i in range(180):  # Spans 3 partitions at block_size = 64
        ir.append(Float32(0.8) * (Float32(1.0) - Float32(i) / Float32(180.0)) * sin(Float32(i) * Float32(0.23) + Float32(0.4)))
    ir[0] = Float32(1.0)

    var conv = PartitionedConvolver(64)
    conv.load_ir(ir)
    assert_equal(conv.num_partitions, 3)

    # Impulse test: delta -> exact IR recovery
    var delta = List[Float32](length=192, fill=Float32(0.0))
    delta[0] = Float32(1.0)
    var impulse_out = conv.convolve_signal(delta, 192)
    var max_imp_err = Float32(0.0)
    for i in range(len(ir)):
        var e = abs(impulse_out[i] - ir[i])
        if e > max_imp_err:
            max_imp_err = e
    assert_true(max_imp_err < Float32(1.0e-4))

    # Multi-block signal vs direct O(N*M) time-domain convolution reference
    conv.reset()
    var sig = List[Float32](capacity=200)
    for i in range(200):
        sig.append(sin(Float32(i) * Float32(0.17)) * Float32(0.5) + Float32(0.25) * sin(Float32(i) * Float32(0.53)))
    var fft_out = conv.convolve_signal(sig, 200 + len(ir) - 1)
    var max_lin_err = Float32(0.0)
    for n_i in range(len(fft_out)):
        var ref_y = Float64(0.0)
        var k_min = max(0, n_i - len(ir) + 1)
        var k_max = min(n_i, len(sig) - 1)
        for k in range(k_min, k_max + 1):
            ref_y += Float64(sig[k]) * Float64(ir[n_i - k])
        var err = abs(fft_out[n_i] - Float32(ref_y))
        if err > max_lin_err:
            max_lin_err = err
    assert_true(max_lin_err < Float32(1.0e-3))

    # Procedural room IR + stereo partitioned convolver
    var room_ir = synthesize_procedural_room_ir(0.9, 10.0, 48000.0, 1024, 42)
    var st_conv = StereoPartitionedConvolver(128, 0.5)
    st_conv.load_stereo_ir(room_ir, room_ir)
    var in_lr = List[Float32](length=256, fill=Float32(0.0))
    in_lr[0] = Float32(1.0)
    in_lr[1] = Float32(1.0)
    var out_lr = List[Float32]()
    st_conv.process_interleaved_block(in_lr, out_lr)
    assert_equal(len(out_lr), 256)
    for i in range(len(out_lr)):
        assert_true(isfinite(out_lr[i]))
    print("[PASS] test_portal_diffraction_and_partitioned_convolution")


def test_biome_and_vehicle_soundscapes() raises:
    # 1. Biome weather soundscape (calm vs storm + FOA output + NaN resilience)
    var bgen = BiomeSoundscapeGenerator(48000.0, UInt64(9876))
    var calm = BiomeWeatherState()
    calm.wind_speed_mps = 1.0
    calm.rain_intensity = 0.0
    calm.foliage_density = 0.2

    var calm_lr = List[Float32]()
    bgen.render_stereo(calm, calm_lr, 512)
    var rms_calm = Float64(0.0)
    for i in range(len(calm_lr)):
        assert_true(isfinite(calm_lr[i]))
        rms_calm += Float64(calm_lr[i] * calm_lr[i])
    rms_calm = sqrt(rms_calm / Float64(len(calm_lr)))

    var storm = BiomeWeatherState()
    storm.wind_speed_mps = 22.0
    storm.gustiness = 0.85
    storm.rain_intensity = 0.9
    storm.foliage_density = 0.9
    storm.wetness = 0.8
    var storm_lr = List[Float32]()
    bgen.render_stereo(storm, storm_lr, 512)
    var rms_storm = Float64(0.0)
    for i in range(len(storm_lr)):
        assert_true(isfinite(storm_lr[i]))
        rms_storm += Float64(storm_lr[i] * storm_lr[i])
    rms_storm = sqrt(rms_storm / Float64(len(storm_lr)))
    assert_true(rms_storm > rms_calm)

    var foa_bus = FoaBus(256)
    bgen.render_foa(storm, foa_bus)
    assert_true(foa_bus.total_energy() > 0.0)
    for i in range(len(foa_bus.samples)):
        assert_true(isfinite(foa_bus.samples[i]))

    # 2. VehicleChassis-coupled soundscape (idle vs high RPM + tire slip)
    var chassis = VehicleChassis()
    chassis.setup_four_wheel_car()
    chassis.engine_rpm = 900.0
    chassis.throttle_input = 0.05
    chassis.linear_vel = Vec3(0.0, 0.0, 0.0)

    var vgen = VehicleSoundscapeGenerator(48000.0)
    var idle_lr = List[Float32]()
    vgen.render_from_chassis(chassis, idle_lr, 256)
    var idle_e = Float64(0.0)
    for i in range(len(idle_lr)):
        assert_true(isfinite(idle_lr[i]))
        idle_e += Float64(idle_lr[i] * idle_lr[i])
    assert_true(idle_e > 0.0)

    chassis.engine_rpm = 6200.0
    chassis.throttle_input = 1.0
    chassis.linear_vel = Vec3(0.0, 0.0, 28.0)
    for w in range(len(chassis.wheel_states)):
        chassis.wheel_states[w].grounded = True
        chassis.wheel_states[w].slip_ratio = 0.55
        chassis.wheel_states[w].slip_angle = 0.35
    var drift_lr = List[Float32]()
    vgen.render_from_chassis(chassis, drift_lr, 256)
    var drift_e = Float64(0.0)
    for i in range(len(drift_lr)):
        assert_true(isfinite(drift_lr[i]))
        drift_e += Float64(drift_lr[i] * drift_lr[i])
    assert_true(drift_e > idle_e)

    # NaN / extreme input resilience check
    var nan_val = Float32(0.0) / Float32(0.0)
    var bad_weather = BiomeWeatherState()
    bad_weather.wind_speed_mps = nan_val
    bad_weather.rain_intensity = nan_val
    bad_weather.gustiness = nan_val
    var bad_lr = List[Float32]()
    bgen.render_stereo(bad_weather, bad_lr, 128)
    for i in range(len(bad_lr)):
        assert_true(isfinite(bad_lr[i]))
    print("[PASS] test_biome_and_vehicle_soundscapes")


def test_v18f_bone_socket_combat_damage_ring_inventory_ops_and_fldlg_actions() raises:
    # 1. #095 Bone-socketed HitboxComponent (`owner_entity`), multi-zone HurtboxComponent
    #    (`owner_entity` + `Parent` fallback), and multi-substep DamageEventRing persistence
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    app.add_plugin(GameplayPlugin())

    var attacker = app.world.spawn()
    var att_cs = CombatStateComponent(max_hp=100.0, max_poise=50.0, team=1)
    att_cs.is_attacking = True
    att_cs.attack_tick = 4
    _ = app.world.insert[CombatStateComponent](attacker, att_cs^)
    _ = app.world.insert[GlobalTransform](attacker, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 0.0))))

    # Separate bone-socketed weapon entity holding HitboxComponent bound via `owner_entity`
    var sword = app.world.spawn()
    var hb = HitboxComponent()
    hb.owner_entity = attacker.to_bits()
    hb.team = 1
    hb.attack_id = UInt64(101)
    hb.local_offset = Vec3(0.0, 0.0, 0.0)
    hb.radius = 0.35
    hb.base_damage = 20.0
    hb.poise_damage = 10.0
    hb.hitstop_ticks = 3
    hb.iframe_grant_ticks = 0
    hb.active_start_tick = 4
    hb.active_end_tick = 12
    _ = app.world.insert[HitboxComponent](sword, hb^)
    _ = app.world.insert[GlobalTransform](sword, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 1.65, 1.0))))

    # Self hurtbox owned by attacker overlapping sword -> must NEVER self-hit!
    var self_hurt = app.world.spawn()
    _ = app.world.insert[HurtboxComponent](
        self_hurt,
        HurtboxComponent(
            enabled=True,
            local_offset=Vec3(0.0, 0.0, 0.0),
            radius=0.4,
            damage_multiplier=1.0,
            poise_multiplier=1.0,
            owner_entity=attacker.to_bits(),
        ),
    )
    _ = app.world.insert[GlobalTransform](self_hurt, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 1.65, 1.0))))

    # Defender with two separate bone-socketed hurtboxes: head (explicit owner_entity, 2.0x) and limb (Parent fallback, 0.5x)
    var defender = app.world.spawn()
    _ = app.world.insert[CombatStateComponent](defender, CombatStateComponent(max_hp=100.0, max_poise=80.0, team=2))
    _ = app.world.insert[GlobalTransform](defender, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 1.0))))

    var head_e = app.world.spawn()
    _ = app.world.insert[HurtboxComponent](
        head_e,
        HurtboxComponent(
            enabled=True,
            local_offset=Vec3(0.0, 0.0, 0.0),
            radius=0.35,
            damage_multiplier=2.0,
            poise_multiplier=1.5,
            owner_entity=defender.to_bits(),
        ),
    )
    _ = app.world.insert[GlobalTransform](head_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 1.65, 1.0))))

    var limb_e = app.world.spawn()
    _ = app.world.insert[Parent](limb_e, Parent(defender))
    _ = app.world.insert[HurtboxComponent](
        limb_e,
        HurtboxComponent(
            enabled=True,
            local_offset=Vec3(0.0, 0.0, 0.0),
            radius=0.35,
            damage_multiplier=0.5,
            poise_multiplier=0.5,
            owner_entity=UInt64(0),
        ),
    )
    _ = app.world.insert[GlobalTransform](limb_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.5, 1.0))))

    # Tick 1: sword hits head_e (20 * 2.0 = 40 dmg), attacker gets hitstop, self_hurt ignored!
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(abs(app.world.get_ptr[CombatStateComponent](defender).value()[unsafe_offset=0].hp - Float32(60.0)) < Float32(0.01))
    assert_true(abs(app.world.get_ptr[CombatStateComponent](attacker).value()[unsafe_offset=0].hp - Float32(100.0)) < Float32(0.01))
    assert_true(app.world.get_ptr[CombatStateComponent](attacker).value()[unsafe_offset=0].hitstop_ticks > 0)

    # Tick 2 (WITHOUT draining GameplayEventBus!): move sword to limb_e with new attack_id -> tests Parent fallback + DamageEventRing accumulation!
    app.world.get_ptr_mut[CombatStateComponent](attacker).value()[unsafe_offset=0].hitstop_ticks = 0
    app.world.get_ptr_mut[CombatStateComponent](defender).value()[unsafe_offset=0].hitstop_ticks = 0
    app.world.get_ptr_mut[HitboxComponent](sword).value()[unsafe_offset=0].attack_id = UInt64(102)
    app.world.get_ptr_mut[GlobalTransform](sword).value()[unsafe_offset=0] = GlobalTransform.from_local(
        LocalTransform(Vec3(0.0, 0.5, 1.0))
    )
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(abs(app.world.get_ptr[CombatStateComponent](defender).value()[unsafe_offset=0].hp - Float32(50.0)) < Float32(0.01))

    ref bus = app.resources.get_ptr_mut[GameplayEventBus]().value()[unsafe_offset=0]
    assert_equal(len(bus.damage_ring.events), 2, "DamageEventRing must preserve all hits across multiple substeps until drained")
    assert_equal(bus.pending_damage_count(), 2)
    assert_equal(bus.damage_ring.total_recorded, 2)
    assert_true(abs(bus.damage_ring.events[0].final_damage - Float32(40.0)) < Float32(0.01))
    assert_true(abs(bus.damage_ring.events[1].final_damage - Float32(10.0)) < Float32(0.01))
    var drained = bus.drain_damage_events()
    assert_equal(len(drained), 2)
    assert_equal(len(bus.damage_ring.events), 0)
    assert_equal(bus.pending_damage_count(), 0)

    # 2. #095 InventoryComponent full ops: move_item, rotate_item, split_stack, transfer_item
    var cat = ItemCatalog()
    cat.register(ItemDef.make(1, "Longsword", max_stack=1, grid_w=2, grid_h=1, weight=4.0, equip_slot=EQUIP_SLOT_WEAPON))
    cat.register(ItemDef.make(2, "Potion", max_stack=10, grid_w=1, grid_h=1, weight=1.0))
    var inv_a = InventoryComponent(grid_cols=4, grid_rows=4, max_weight=50.0)
    assert_equal(inv_a.add_item(cat, 1, 1), 1)
    assert_equal(inv_a.add_item(cat, 2, 10), 10)
    # Move sword (entry 0) to (2, 1), then rotate 2x1 -> 1x2
    assert_true(inv_a.move_item(0, 2, 1))
    assert_equal(inv_a.entries[0].grid_x, 2)
    assert_equal(inv_a.entries[0].grid_y, 1)
    assert_false(inv_a.move_item(0, 3, 1), "out-of-bounds move must fail")
    assert_true(inv_a.rotate_item(0))
    assert_equal(inv_a.entries[0].grid_w, 1)
    assert_equal(inv_a.entries[0].grid_h, 2)
    assert_true(inv_a.entries[0].rotated)
    # Split potion stack (entry 1: qty 10 -> 6 + 4)
    var split_idx = inv_a.split_stack(1, 4, dst_x=0, dst_y=3)
    assert_equal(split_idx, 2)
    assert_equal(inv_a.entries[1].quantity, 6)
    assert_equal(inv_a.entries[2].quantity, 4)
    assert_equal(inv_a.count_item(2), 10)
    assert_equal(inv_a.split_stack(1, 0), -1, "zero split must fail")
    assert_equal(inv_a.split_stack(1, 6), -1, "full-stack split must fail")
    # Atomic transfer_item respecting destination weight cap (max_weight=3.0 -> transfers 3 of 5)
    var inv_b = InventoryComponent(grid_cols=4, grid_rows=4, max_weight=3.0)
    var xfer = inv_a.transfer_item(inv_b, cat, 2, 5)
    assert_equal(xfer, 3)
    assert_equal(inv_a.count_item(2), 7)
    assert_equal(inv_b.count_item(2), 3)

    # 3. #095 .fldlg choice actions: give_item, take_item, add_counter, require_quest
    var items_json = '{"items":[{"id":"gold_coin","name":"Gold Coin","max_stack":99,"weight":0.1},{"id":"relic","name":"Ancient Relic","max_stack":5,"weight":1.0}]}'
    var dlg_json = (
        '{"id":"merchant","entry":"greet","nodes":['
        + '{"id":"greet","speaker":"Merchant","text":"Welcome!","choices":['
        + '{"text":"Trade relic","next":"done","require_quest":{"id":"q_intro","state":"completed"},'
        + '"take_item":{"id":"relic","count":1},"give_item":{"id":"gold_coin","count":25},'
        + '"add_counter":{"key":"reputation","delta":5}}'
        + ']},{"id":"done","speaker":"Merchant","text":"Pleasure doing business!","choices":[]}]}'
    )
    ref gcat = app.resources.get_ptr_mut[GameplayCatalogResource]().value()[unsafe_offset=0]
    assert_equal(compile_items_json_to_catalog(items_json, gcat), 2)
    var entry_nid = compile_dialogue_json_to_catalog(dlg_json, gcat)
    assert_equal(entry_nid, 0)

    var player = app.world.spawn()
    var ql = QuestLogComponent()
    var pinv = InventoryComponent(8, 6, 100.0)
    var relic_id = narrative_item_id_hash("relic")
    var gold_id = narrative_item_id_hash("gold_coin")
    assert_equal(pinv.add_item(gcat.items, relic_id, 2), 2)
    var dr = DialogueRunnerComponent("merchant", entry_nid)
    _ = app.world.insert[QuestLogComponent](player, ql^)
    _ = app.world.insert[InventoryComponent](player, pinv^)
    _ = app.world.insert[DialogueRunnerComponent](player, dr^)

    # Step to enter dialogue, then try choice 0 while q_intro is still LOCKED -> must be rejected!
    app.step_one_frame(Float32(1.0 / 60.0))
    app.world.get_ptr_mut[DialogueRunnerComponent](player).value()[unsafe_offset=0].queue_choice(0)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(app.world.get_ptr[DialogueRunnerComponent](player).value()[unsafe_offset=0].choices_executed, 0)
    assert_equal(app.world.get_ptr[QuestLogComponent](player).value()[unsafe_offset=0].get_counter("reputation"), 0)

    # Complete q_intro -> choice 0 succeeds, takes 1 relic, gives 25 gold_coin, adds +5 reputation!
    app.world.get_ptr_mut[QuestLogComponent](player).value()[unsafe_offset=0].set_quest_state("q_intro", QUEST_COMPLETED)
    app.world.get_ptr_mut[DialogueRunnerComponent](player).value()[unsafe_offset=0].queue_choice(0)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(app.world.get_ptr[DialogueRunnerComponent](player).value()[unsafe_offset=0].choices_executed, 1)
    assert_equal(app.world.get_ptr[QuestLogComponent](player).value()[unsafe_offset=0].get_counter("reputation"), 5)
    assert_equal(app.world.get_ptr[InventoryComponent](player).value()[unsafe_offset=0].count_item(relic_id), 1)
    assert_equal(app.world.get_ptr[InventoryComponent](player).value()[unsafe_offset=0].count_item(gold_id), 25)
    print("[PASS] test_v18f_bone_socket_combat_damage_ring_inventory_ops_and_fldlg_actions")


def test_v19f_swept_combat_guard_parry_equipment_and_save_remap() raises:
    # 1. #095 Swept-capsule anti-tunneling & blade-segment combat hit evaluation
    var att_cs = CombatStateComponent(max_hp=100.0, max_poise=50.0, team=1)
    var def_cs = CombatStateComponent(max_hp=100.0, max_poise=60.0, team=2)
    var hb = HitboxComponent()
    hb.active = True
    hb.attack_id = UInt64(901)
    hb.team = 1
    hb.radius = Float32(0.25)
    hb.base_damage = Float32(20.0)
    hb.poise_damage = Float32(20.0)
    var hurt = HurtboxComponent(enabled=True, local_offset=Vec3(0.0, 0.0, 0.0), radius=Float32(0.25))

    # Fast blade swings from z=-2.0 to z=+2.0 past defender at z=0.0: static check tunnels (misses), swept hits!
    var miss_static = evaluate_combat_hit(
        hb, Vec3(0.0, 1.0, 2.0), att_cs, hurt, Vec3(0.0, 1.0, 0.0), def_cs, 1, 2
    )
    assert_false(miss_static[0], "static point check must miss fast tunneling hitbox")
    var hit_swept = evaluate_combat_hit(
        hb,
        Vec3(0.0, 1.0, 2.0),
        att_cs,
        hurt,
        Vec3(0.0, 1.0, 0.0),
        def_cs,
        1,
        2,
        prev_hitbox_world_pos=Vec3(0.0, 1.0, -2.0),
        use_swept_hitbox=True,
    )
    assert_true(hit_swept[0], "swept-capsule anti-tunneling must catch fast swing across hurtbox")
    assert_true(abs(hit_swept[1].final_damage - Float32(20.0)) < Float32(0.01))

    # Blade-segment check: hilt at z=0.0, tip at z=2.2 hits target at z=1.9
    hb.attack_id = UInt64(902)
    def_cs.iframe_ticks = 0
    var hit_blade = evaluate_combat_hit(
        hb,
        Vec3(0.0, 1.0, 0.0),
        att_cs,
        hurt,
        Vec3(0.0, 1.0, 1.9),
        def_cs,
        1,
        2,
        hitbox_world_tip=Vec3(0.0, 1.0, 2.2),
        use_blade_segment=True,
    )
    assert_true(hit_blade[0], "blade-segment check must hit target along hilt->tip capsule")
    assert_true(abs(def_cs.hp - Float32(60.0)) < Float32(0.01))

    # 2. #095 Guard partial block mitigation & perfect parry stun/zero-damage
    def_cs.iframe_ticks = 0
    def_cs.start_guard(parry_window_sec=Float32(0.18))
    hb.attack_id = UInt64(903)
    var parry_res = evaluate_combat_hit(
        hb, Vec3(0.0, 1.0, 0.0), att_cs, hurt, Vec3(0.0, 1.0, 0.1), def_cs, 1, 2
    )
    assert_true(parry_res[0], "parry must emit a DamageEvent")
    assert_true(parry_res[1].was_parried, "hit during parry window must set was_parried=True")
    assert_true(parry_res[1].was_blocked, "perfect parry counts as a blocked hit")
    assert_true(abs(parry_res[1].final_damage) < Float32(1.0e-5), "perfect parry must deal zero damage")
    assert_true(abs(def_cs.hp - Float32(60.0)) < Float32(0.01), "defender HP must be untouched on parry")
    assert_true(att_cs.is_staggered and att_cs.stagger_ticks > 0, "perfect parry must stagger attacker")

    # Expire parry window while continuing to guard -> partial block mitigation (default 0.65 -> 35% dmg = 7.0)
    for _ in range(15):
        step_combat_tick(def_cs, Float32(1.0 / 60.0))
        step_combat_tick(att_cs, Float32(1.0 / 60.0))
    assert_true(def_cs.guarding and def_cs.parry_window_sec <= Float32(0.0))
    att_cs.is_staggered = False
    att_cs.stagger_ticks = 0
    def_cs.iframe_ticks = 0
    hb.attack_id = UInt64(904)
    var block_res = evaluate_combat_hit(
        hb, Vec3(0.0, 1.0, 0.0), att_cs, hurt, Vec3(0.0, 1.0, 0.1), def_cs, 1, 2
    )
    assert_true(block_res[0])
    assert_true(block_res[1].was_blocked and not block_res[1].was_parried)
    assert_true(
        abs(block_res[1].final_damage - Float32(7.0)) < Float32(0.05),
        "guarding with 65% mitigation must reduce 20 dmg to 7 dmg",
    )

    # 3. #095 Live GameplayPlugin equipment linkage (weapon bonus + armor mitigation) & use_consumable_item
    var app = EngineApp(AppConfig(headless=True))
    var gp = GameplayPlugin()
    gp.build(app)

    var cat = ItemCatalog()
    cat.register(
        ItemDef.make(
            10,
            "Greatsword",
            max_stack=1,
            grid_w=2,
            grid_h=1,
            weight=5.0,
            equip_slot=EQUIP_SLOT_WEAPON,
            weapon_damage_bonus=Float32(15.0),
        )
    )
    cat.register(
        ItemDef.make(
            11,
            "PlateMail",
            max_stack=1,
            grid_w=2,
            grid_h=2,
            weight=12.0,
            equip_slot=EQUIP_SLOT_ARMOR,
            armor_mitigation=Float32(0.25),
        )
    )
    cat.register(
        ItemDef.make(
            12,
            "BattleElixir",
            max_stack=5,
            grid_w=1,
            grid_h=1,
            weight=0.5,
            heal_hp=Float32(25.0),
            restore_stamina=Float32(30.0),
            damage_buff_mult=Float32(1.5),
            damage_buff_sec=Float32(1.0),
            consumable=True,
        )
    )
    app.resources.get_ptr_mut[GameplayCatalogResource]().value()[unsafe_offset=0].items = cat.copy()

    var attacker = app.world.spawn()
    var a_cs = CombatStateComponent(max_hp=100.0, max_poise=50.0, team=1)
    a_cs.hp = Float32(60.0)
    a_cs.stamina = Float32(40.0)
    a_cs.is_attacking = True
    a_cs.attack_tick = 5
    var a_inv = InventoryComponent(8, 6, 100.0)
    assert_equal(a_inv.add_item(cat, 10, 1), 1)
    assert_true(a_inv.equip_item(cat, 10))
    assert_equal(a_inv.add_item(cat, 12, 1), 1)
    assert_true(abs(a_inv.equip_weapon_bonus(cat) - Float32(15.0)) < Float32(0.01))
    _ = app.world.insert[CombatStateComponent](attacker, a_cs^)
    _ = app.world.insert[InventoryComponent](attacker, a_inv^)
    _ = app.world.insert[GlobalTransform](attacker, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 0.0))))

    var blade_e = app.world.spawn()
    var blade_hb = HitboxComponent()
    blade_hb.active = True
    blade_hb.owner_entity = attacker.to_bits()
    blade_hb.attack_id = UInt64(950)
    blade_hb.team = 1
    blade_hb.local_offset = Vec3(0.0, 0.0, 0.0)
    blade_hb.tip_offset = Vec3(0.0, 0.0, 1.8)
    blade_hb.radius = Float32(0.25)
    blade_hb.base_damage = Float32(20.0)
    blade_hb.poise_damage = Float32(15.0)
    blade_hb.active_start_tick = 0
    blade_hb.active_end_tick = 20
    _ = app.world.insert[HitboxComponent](blade_e, blade_hb^)
    _ = app.world.insert[GlobalTransform](blade_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 1.0, 0.0))))

    var defender = app.world.spawn()
    var d_cs = CombatStateComponent(max_hp=100.0, max_poise=80.0, team=2)
    var d_inv = InventoryComponent(8, 6, 100.0)
    assert_equal(d_inv.add_item(cat, 11, 1), 1)
    assert_true(d_inv.equip_item(cat, 11))
    assert_true(abs(d_inv.equip_armor_mitigation(cat) - Float32(0.25)) < Float32(0.01))
    _ = app.world.insert[CombatStateComponent](defender, d_cs^)
    _ = app.world.insert[InventoryComponent](defender, d_inv^)
    _ = app.world.insert[GlobalTransform](defender, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 1.5))))

    var hurt_e = app.world.spawn()
    _ = app.world.insert[HurtboxComponent](
        hurt_e,
        HurtboxComponent(
            enabled=True,
            local_offset=Vec3(0.0, 0.0, 0.0),
            radius=Float32(0.3),
            damage_multiplier=Float32(1.0),
            poise_multiplier=Float32(1.0),
            owner_entity=defender.to_bits(),
        ),
    )
    _ = app.world.insert[GlobalTransform](hurt_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 1.0, 1.5))))

    # Consume BattleElixir via GameplayPlugin helper
    assert_true(use_consumable_item(app.world, attacker, cat, 12))
    assert_equal(app.world.get_ptr[InventoryComponent](attacker).value()[unsafe_offset=0].count_item(12), 0)
    assert_true(abs(app.world.get_ptr[CombatStateComponent](attacker).value()[unsafe_offset=0].hp - Float32(85.0)) < Float32(0.01))
    assert_true(abs(app.world.get_ptr[CombatStateComponent](attacker).value()[unsafe_offset=0].stamina - Float32(70.0)) < Float32(0.01))
    assert_true(abs(app.world.get_ptr[CombatStateComponent](attacker).value()[unsafe_offset=0].damage_buff_mult - Float32(1.5)) < Float32(0.01))

    # Step 1 frame: (base 20 + weapon 15) * buff 1.5 * (1 - armor 0.25) = 39.375 damage!
    app.step_one_frame(Float32(1.0 / 60.0))
    var def_hp_after = app.world.get_ptr[CombatStateComponent](defender).value()[unsafe_offset=0].hp
    assert_true(
        abs(def_hp_after - (Float32(100.0) - Float32(39.375))) < Float32(0.05),
        "live combat must combine equip_weapon_bonus + damage_buff_mult + equip_armor_mitigation",
    )

    # 4. #095 HitboxComponent.owner_entity & HurtboxComponent.owner_entity remapped across SaveSlotManager save/load!
    var reg = ComponentRegistry()
    register_gameplay_codecs(reg)
    var sm = SaveSlotManager()
    assert_true(sm.save_world_slot("slot_v19f", app.world, reg, label="v19f_remap", tick=100))

    # Load into a fresh world with 3 pre-spawned dummy entities so EVERY loaded Entity gets shifted bits!
    var w2 = World()
    _ = w2.spawn()
    _ = w2.spawn()
    _ = w2.spawn()
    var old_att_bits = attacker.to_bits()
    var old_def_bits = defender.to_bits()
    var loaded = sm.load_world_slot("slot_v19f", w2, reg, clear_existing=False)
    ref loaded_ents = loaded[1]

    var hb_checked = 0
    var hurt_checked = 0
    for i in range(len(loaded_ents)):
        var e = loaded_ents[i]
        var hb_p = w2.get_ptr[HitboxComponent](e)
        if hb_p:
            var remapped_owner = hb_p.value()[unsafe_offset=0].owner_entity
            assert_true(remapped_owner != UInt64(0), "remapped HitboxComponent.owner_entity must be non-zero")
            assert_true(remapped_owner != old_att_bits, "remapped HitboxComponent.owner_entity must NOT keep stale pre-save bits")
            var oe = Entity.from_bits(remapped_owner)
            assert_true(w2.is_alive(oe) and w2.has[CombatStateComponent](oe), "remapped Hitbox owner must point to live CombatStateComponent")
            assert_equal(w2.get_ptr[CombatStateComponent](oe).value()[unsafe_offset=0].team, 1)
            hb_checked += 1
        var hu_p = w2.get_ptr[HurtboxComponent](e)
        if hu_p:
            var remapped_def = hu_p.value()[unsafe_offset=0].owner_entity
            assert_true(remapped_def != UInt64(0), "remapped HurtboxComponent.owner_entity must be non-zero")
            assert_true(remapped_def != old_def_bits, "remapped HurtboxComponent.owner_entity must NOT keep stale pre-save bits")
            var de = Entity.from_bits(remapped_def)
            assert_true(w2.is_alive(de) and w2.has[CombatStateComponent](de), "remapped Hurtbox owner must point to live CombatStateComponent")
            assert_equal(w2.get_ptr[CombatStateComponent](de).value()[unsafe_offset=0].team, 2)
            hurt_checked += 1
    assert_equal(hb_checked, 1)
    assert_equal(hurt_checked, 1)
    print("[PASS] test_v19f_swept_combat_guard_parry_equipment_and_save_remap")


def test_v20f_flitems_combat_stats_and_fldlg_entry_node_id() raises:
    # #095: End-to-end .flitems JSON combat/consumable stats -> NarrativePlugin -> GameplayPlugin live combat
    var items_json = (
        '{"items":['
        + '{"id":"flame_blade","name":"Flame Blade","max_stack":1,"grid_w":2,"grid_h":1,"weight":4.5,'
        + '"equip_slot":"weapon","weapon_damage_bonus":18.5},'
        + '{"id":"warden_mail","name":"Warden Mail","max_stack":1,"grid_w":2,"grid_h":2,"weight":11.0,'
        + '"equip_slot":"armor","armor_mitigation":0.35},'
        + '{"id":"crimson_draught","name":"Crimson Draught","max_stack":5,"grid_w":1,"grid_h":1,"weight":0.4,'
        + '"heal_hp":40.0,"restore_stamina":25.0,"damage_buff_mult":1.5,"damage_buff_sec":8.0,"consumable":true}'
        + "]}"
    )
    var dlg_json = (
        '{"id":"blacksmith_talk","entry":"forge_greeting","nodes":['
        + '{"id":"farewell","speaker":"Smith","text":"Strike true."},'
        + '{"id":"shop","speaker":"Smith","text":"Fine steel here."},'
        + '{"id":"forge_greeting","speaker":"Smith","text":"Ah, a warrior!","set_flag":"met_smith",'
        + '"choices":[{"text":"Show wares","next":"shop"},{"text":"Leave","next":"farewell"}]}'
        + "]}"
    )

    # 1. Verify direct ItemDatabase + compile_items_to_gameplay_catalog
    var db = ItemDatabase()
    assert_equal(db.load_json(items_json), 3)
    var direct_cat = GameplayCatalogResource()
    assert_equal(compile_items_to_gameplay_catalog(db, direct_cat), 3)
    var blade_id = narrative_item_id_hash("flame_blade")
    var mail_id = narrative_item_id_hash("warden_mail")
    var pot_id = narrative_item_id_hash("crimson_draught")
    ref b_def = direct_cat.items.items[direct_cat.items.find(blade_id)]
    ref m_def = direct_cat.items.items[direct_cat.items.find(mail_id)]
    ref p_def = direct_cat.items.items[direct_cat.items.find(pot_id)]
    assert_true(abs(b_def.weapon_damage_bonus - Float32(18.5)) < Float32(1e-4))
    assert_true(abs(m_def.armor_mitigation - Float32(0.35)) < Float32(1e-4))
    assert_true(abs(p_def.heal_hp - Float32(40.0)) < Float32(1e-4))
    assert_true(abs(p_def.restore_stamina - Float32(25.0)) < Float32(1e-4))
    assert_true(abs(p_def.damage_buff_mult - Float32(1.5)) < Float32(1e-4))
    assert_true(abs(p_def.damage_buff_sec - Float32(8.0)) < Float32(1e-4))
    assert_true(p_def.consumable)

    # 2. Verify live NarrativePlugin.build + GameplayPlugin preserves BOTH item stats AND .fldlg entry_node_id!
    var app = EngineApp(AppConfig(headless=True))
    var gp = GameplayPlugin()
    gp.build(app)
    var np = NarrativePlugin()
    np.add_items_json(items_json)
    np.add_dialogue_json(dlg_json)
    np.build(app)

    var reg_opt = app.resources.get_ptr[DialogueEntryRegistryResource]()
    assert_true(Bool(reg_opt), "NarrativePlugin.build must register DialogueEntryRegistryResource")
    assert_true(reg_opt.value()[unsafe_offset=0].has_entry_node("blacksmith_talk"))
    assert_equal(
        reg_opt.value()[unsafe_offset=0].get_entry_node("blacksmith_talk", -1),
        2,
        "NarrativePlugin.build must preserve non-zero authored .fldlg entry_node_id",
    )
    assert_equal(dialogue_entry_node_id(app.resources, "blacksmith_talk"), 2)

    # Live entity equips authored .flitems weapon+armor, drinks authored potion, and starts dialogue at authored entry!
    var hero = app.world.spawn()
    var cs = CombatStateComponent(max_hp=100.0, max_poise=50.0, team=1)
    cs.hp = Float32(45.0)
    cs.stamina = Float32(30.0)
    var inv = InventoryComponent(8, 6, 100.0)
    var cat_copy = app.resources.get_ptr[GameplayCatalogResource]().value()[unsafe_offset=0].items.copy()
    assert_equal(inv.add_item(cat_copy, blade_id, 1), 1)
    assert_equal(inv.add_item(cat_copy, mail_id, 1), 1)
    assert_equal(inv.add_item(cat_copy, pot_id, 1), 1)
    assert_true(inv.equip_item(cat_copy, blade_id))
    assert_true(inv.equip_item(cat_copy, mail_id))
    _ = app.world.insert[CombatStateComponent](hero, cs^)
    _ = app.world.insert[InventoryComponent](hero, inv^)
    _ = app.world.insert[QuestLogComponent](hero, QuestLogComponent())
    _ = app.world.insert[DialogueRunnerComponent](
        hero, DialogueRunnerComponent("blacksmith_talk", DIALOGUE_START_AT_ENTRY)
    )

    # Step fixed tick: equipment syncs into CombatStateComponent AND DialogueRunner starts at authored node 2!
    app.step_one_frame(Float32(1.0 / 60.0))
    ref cs_after = app.world.get_ptr[CombatStateComponent](hero).value()[unsafe_offset=0]
    assert_true(abs(cs_after.weapon_damage_bonus - Float32(18.5)) < Float32(1e-4))
    assert_true(abs(cs_after.armor_mitigation - Float32(0.35)) < Float32(1e-4))
    ref dr_after = app.world.get_ptr[DialogueRunnerComponent](hero).value()[unsafe_offset=0]
    assert_true(dr_after.runner.active)
    assert_equal(dr_after.runner.current_node_id, 2, "DIALOGUE_START_AT_ENTRY must enter authored entry_node_id=2")
    assert_true(
        app.world.get_ptr[QuestLogComponent](hero).value()[unsafe_offset=0].has_flag("met_smith"),
        "entering authored entry node must fire on_enter_effects",
    )

    # Verify start_dialogue_at_entry helper also queues authored entry_node_id=2
    assert_true(start_dialogue_at_entry(app.world, hero, app.resources, "blacksmith_talk"))
    assert_equal(app.world.get_ptr[DialogueRunnerComponent](hero).value()[unsafe_offset=0].pending_start_node, 2)

    # Verify authored consumable potion applies heal_hp + restore_stamina + damage_buff_mult/sec!
    assert_true(use_consumable_item(app.world, hero, cat_copy, pot_id))
    ref cs_pot = app.world.get_ptr[CombatStateComponent](hero).value()[unsafe_offset=0]
    assert_true(abs(cs_pot.hp - Float32(85.0)) < Float32(1e-2))
    assert_true(cs_pot.stamina >= Float32(54.0))
    assert_true(abs(cs_pot.damage_buff_mult - Float32(1.5)) < Float32(1e-4))
    assert_true(abs(cs_pot.damage_buff_sec - Float32(8.0)) < Float32(1e-4))
    app.shutdown()
    print("[PASS] test_v20f_flitems_combat_stats_and_fldlg_entry_node_id")


def test_v21f_zero_copy_damage_ring_and_directional_stamina_guard() raises:
    # 1. #095 Zero-copy `DamageEventRing` in `GameplayEventBus` (no per-hit O(N) mirror copy)
    var bus = GameplayEventBus(max_damage_events=256)
    for i in range(300):
        var ev = DamageEvent()
        ev.attacker_id = 1
        ev.defender_id = 2
        ev.attack_id = UInt64(i + 1)
        ev.final_damage = Float32(i + 1)
        bus.record_damage_event(ev)
    assert_equal(bus.pending_damage_count(), 256)
    assert_equal(len(bus.damage_ring.events), 256)
    assert_equal(bus.damage_ring.total_recorded, 300)
    assert_equal(bus.damage_ring.total_evicted, 44)
    assert_true(abs(bus.damage_ring.events[0].final_damage - Float32(45.0)) < Float32(1e-4))
    assert_true(abs(bus.damage_ring.events[255].final_damage - Float32(300.0)) < Float32(1e-4))
    var drained = bus.drain_damage_events()
    assert_equal(len(drained), 256)
    assert_equal(bus.pending_damage_count(), 0)
    assert_equal(len(bus.damage_ring.events), 0)

    # 2. #095 Directional guard-arc check (`defender_forward` + `guard_arc_cos`)
    var att = CombatStateComponent(max_hp=100.0, max_poise=50.0, team=1)
    var defn = CombatStateComponent(max_hp=200.0, max_poise=200.0, team=2)
    defn.stamina = Float32(100.0)
    defn.max_stamina = Float32(100.0)
    defn.stamina_regen_per_sec = Float32(30.0)
    var hb = HitboxComponent()
    hb.active = True
    hb.team = 1
    hb.radius = Float32(0.4)
    hb.base_damage = Float32(20.0)
    hb.poise_damage = Float32(10.0)
    var hurt = HurtboxComponent(enabled=True, local_offset=Vec3(0.0, 0.0, 0.0), radius=Float32(0.4))
    var fwd_z = Vec3(0.0, 0.0, 1.0)

    # Backstab from behind (z=-0.3 while facing +Z) must bypass BOTH parry and guard!
    defn.start_guard(parry_window_sec=Float32(0.20))
    hb.attack_id = UInt64(2101)
    var backstab = evaluate_combat_hit(
        hb,
        Vec3(0.0, 1.0, -0.3),
        att,
        hurt,
        Vec3(0.0, 1.0, 0.0),
        defn,
        1,
        2,
        defender_forward=fwd_z,
        guard_arc_cos=Float32(0.0),
    )
    assert_true(backstab[0])
    assert_false(backstab[1].was_parried, "backstab outside guard arc must NOT be parried (#095)")
    assert_false(backstab[1].was_blocked, "backstab outside guard arc must NOT be blocked (#095)")
    assert_true(abs(backstab[1].final_damage - Float32(20.0)) < Float32(1e-3))

    # Tight 90-degree shield cone (`guard_arc_cos = 0.707`): 60-degree flank bypasses guard
    defn.iframe_ticks = 0
    defn.parry_window_sec = Float32(0.0)
    hb.attack_id = UInt64(2102)
    var flank = evaluate_combat_hit(
        hb,
        Vec3(0.26, 1.0, 0.15),  # ~60 deg off +Z (cos ~= 0.5 < 0.707)
        att,
        hurt,
        Vec3(0.0, 1.0, 0.0),
        defn,
        1,
        2,
        defender_forward=fwd_z,
        guard_arc_cos=Float32(0.707),
    )
    assert_true(flank[0])
    assert_false(flank[1].was_blocked, "flank hit outside tight guard_arc_cos must bypass guard (#095)")
    assert_true(abs(flank[1].final_damage - Float32(20.0)) < Float32(1e-3))

    # Frontal hit within cone (`z=+0.3`, cos=1.0 >= 0.5) triggers perfect parry!
    defn.iframe_ticks = 0
    defn.start_guard(parry_window_sec=Float32(0.20))
    hb.attack_id = UInt64(2103)
    var front_parry = evaluate_combat_hit(
        hb,
        Vec3(0.0, 1.0, 0.3),
        att,
        hurt,
        Vec3(0.0, 1.0, 0.0),
        defn,
        1,
        2,
        defender_forward=fwd_z,
        guard_arc_cos=Float32(0.5),
    )
    assert_true(front_parry[0] and front_parry[1].was_parried and front_parry[1].was_blocked)
    assert_true(abs(front_parry[1].final_damage) < Float32(1e-5))
    assert_true(att.is_staggered)

    # 3. #095 Stamina guard cost, guard-break stagger (`stamina <= 0`), and `stamina_regen_per_sec`
    att.is_staggered = False
    att.stagger_ticks = 0
    defn.iframe_ticks = 0
    defn.hitstop_ticks = 0
    defn.parry_window_sec = Float32(0.0)
    defn.guarding = True
    defn.stamina = Float32(40.0)
    defn.poise = Float32(200.0)

    # Hit 1 drains 25 stamina (40 -> 15): guard holds, no stagger
    hb.attack_id = UInt64(2104)
    var blk1 = evaluate_combat_hit(
        hb,
        Vec3(0.0, 1.0, 0.3),
        att,
        hurt,
        Vec3(0.0, 1.0, 0.0),
        defn,
        1,
        2,
        defender_forward=fwd_z,
        guard_arc_cos=Float32(0.0),
        guard_stamina_cost=Float32(25.0),
    )
    assert_true(blk1[0] and blk1[1].was_blocked and not blk1[1].caused_guard_break and not blk1[1].caused_stagger)
    assert_true(defn.guarding)
    assert_true(abs(defn.stamina - Float32(15.0)) < Float32(1e-3))

    # Hit 2 drains 25 stamina (15 -> 0): GUARD BREAK triggers stagger and drops guard!
    defn.iframe_ticks = 0
    defn.hitstop_ticks = 0
    hb.attack_id = UInt64(2105)
    var blk2 = evaluate_combat_hit(
        hb,
        Vec3(0.0, 1.0, 0.3),
        att,
        hurt,
        Vec3(0.0, 1.0, 0.0),
        defn,
        1,
        2,
        stagger_duration_ticks=20,
        defender_forward=fwd_z,
        guard_arc_cos=Float32(0.0),
        guard_stamina_cost=Float32(25.0),
    )
    assert_true(blk2[0] and blk2[1].was_blocked)
    assert_true(blk2[1].caused_guard_break, "draining stamina to 0 while blocking must set caused_guard_break=True (#095)")
    assert_true(blk2[1].caused_stagger, "guard break must stagger defender (#095)")
    assert_false(defn.guarding, "guard break must drop guard stance")
    assert_true(defn.is_staggered and defn.stagger_ticks >= 20)
    assert_true(abs(defn.stamina) < Float32(1e-5))

    # Advance `step_combat_tick`: after stagger & regen delay expire, stamina regenerates via `stamina_regen_per_sec`
    for _ in range(90):
        step_combat_tick(defn, Float32(1.0 / 60.0))
    assert_false(defn.is_staggered)
    assert_true(defn.stamina > Float32(15.0), "stamina must regenerate via stamina_regen_per_sec in step_combat_tick (#095)")

    # CombatStateComponent v4 binary + JSON codec round-trip for new stamina fields
    defn.stamina_regen_per_sec = Float32(37.5)
    defn.stamina_regen_delay_ticks = 14
    defn.guard_stamina_cost_scale = Float32(1.25)
    var bw = BlobWriter()
    defn.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var rt_bin = CombatStateComponent.read_bin(br, CombatStateComponent.SCHEMA_VERSION)
    assert_true(abs(rt_bin.stamina_regen_per_sec - Float32(37.5)) < Float32(1e-4))
    assert_equal(rt_bin.stamina_regen_delay_ticks, 14)
    assert_true(abs(rt_bin.guard_stamina_cost_scale - Float32(1.25)) < Float32(1e-4))
    var js = defn.write_json()
    var js_bytes = List[UInt8](capacity=js.byte_length())
    for b in js.as_bytes():
        js_bytes.append(b)
    var jdoc = parse_json(js_bytes)
    var rt_js = CombatStateComponent.read_json(jdoc, jdoc.root)
    assert_true(abs(rt_js.stamina_regen_per_sec - Float32(37.5)) < Float32(1e-4))
    assert_equal(rt_js.stamina_regen_delay_ticks, 14)
    assert_true(abs(rt_js.guard_stamina_cost_scale - Float32(1.25)) < Float32(1e-4))
    print("[PASS] test_v21f_zero_copy_damage_ring_and_directional_stamina_guard")


def main() raises:
    test_terrain_erosion_and_spline_carving()
    test_wfc_backtracking_and_split_grammar()
    test_world_recipe_dag_caching_and_tweak_panel()
    test_gameplay_combat_dialogue_quest_inventory_save()
    test_parkour_vault_mantle_wallrun_and_neural_blend()
    test_voronoi_destruction_volume_collapse_and_foley()
    test_foa_ambisonics_energy_and_decoding()
    test_portal_diffraction_and_partitioned_convolution()
    test_biome_and_vehicle_soundscapes()
    test_v18f_bone_socket_combat_damage_ring_inventory_ops_and_fldlg_actions()
    test_v19f_swept_combat_guard_parry_equipment_and_save_remap()
    test_v20f_flitems_combat_stats_and_fldlg_entry_node_id()
    test_v21f_zero_copy_damage_ring_and_directional_stamina_guard()
    print("ALL BET H WORLDS, GAMEPLAY, PARKOUR, DESTRUCTION & SPATIAL AUDIO TESTS PASSED!")
