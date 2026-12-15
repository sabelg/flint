"""Wave 3 (Tracks W3-1 & W3-2) verification suite.

Covers:
  - Track W3-1:
    * `NavPlugin` non-exclusive scheduling (`exclusive=False`), `StreamingNavTileCache`,
      `OffMeshLinkComponent`, and `NavPathFollowerComponent`
    * `TacticalAiPlugin` (`TacticalAiResource` EQS + `TacticalAgentComponent` BT tasks)
    * `WorldStreamingPlugin` (`WorldStreamingAnchorComponent` + `WorldStreamingResource`)
    * `GameFlow` additive scenes (`load_additive_scene`, `unload_additive_scene`) and
      `PersistentEntityComponent` (`transition_to_scene_preserving_persistent`)
  - Track W3-2:
    * Physics multi-hit CCD bounce & `PhysicsWorld.sweep_multi_hit`
    * `ParkourSolver.apply_to_neural_inbetween` propagating hand/foot IK targets & weights
    * `MotionBricksWorker.auto_load` graceful fallback
    * Data-driven `.fldlg` / `.flquest` / `.flitems` `NarrativePlugin` -> `GameplayCatalogResource`
      + cooker extension registration
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_true

from flint.ai.behavior_tree import BehaviorTree, BtNode
from flint.ai.eqs import EnvQuery
from flint.ai.tactical_plugin import (
    TacticalAgentComponent,
    TacticalAiPlugin,
    TacticalAiResource,
)
from flint.ai.tasks import BtTaskLibrary
from flint.anim.neural_motion import NeuralInbetweenComponent
from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    STAGE_FIXED_UPDATE,
    STAGE_POST_UPDATE,
    STAGE_UPDATE,
)
from flint.app.flow import (
    AdditiveSceneTagComponent,
    GameFlow,
    PersistentEntityComponent,
)
from flint.assets.cooker_v2 import _classify_asset_ext
from flint.core.math import Quat, Vec3
from flint.ml.neural_motion_bridge import MotionBricksWorker, make_default_soma_skeleton
from flint.gameplay.combat import (
    CombatStateComponent,
    HitboxComponent,
    HurtboxComponent,
    evaluate_combat_hit,
)
from flint.gameplay.dialogue_quest import (
    DialogueRunner,
    QUEST_ACTIVE as GP_QUEST_ACTIVE,
    QUEST_COMPLETED as GP_QUEST_COMPLETED,
    QuestLogComponent,
)
from flint.gameplay.inventory_save import (
    EQUIP_SLOT_ARMOR,
    EQUIP_SLOT_WEAPON,
    GameplayCatalogResource,
    InventoryComponent,
    ItemCatalog,
)
from flint.gameplay.plugin import (
    DIALOGUE_START_AT_ENTRY,
    GameplayPlugin,
    dialogue_entry_node_id,
)
from flint.narrative.kit import (
    ItemDatabase,
    NarrativePlugin,
    compile_items_to_gameplay,
    compile_items_to_gameplay_catalog,
    narrative_item_id_hash,
)
from flint.nav.navmesh import NavMeshConfig
from flint.nav.plugin import (
    NavPathFollowerComponent,
    NavPlugin,
    NavPluginStateResource,
    OffMeshLinkComponent,
)
from flint.nav.streaming_cache import StreamingNavTileCache
from flint.physics.world import PhysicsWorld
from flint.platform.os import make_dirs, remove_file
from flint.scene.scene import ComponentRegistry, Scene
from flint.scene.transform_hierarchy import LocalTransform, TransformPlugin
from flint.scene.world_stream import (
    WorldStreamingAnchorComponent,
    WorldStreamingPlugin,
    WorldStreamingResource,
)
from flint.traversal.parkour import PARKOUR_LEDGE_MANTLE, ParkourSolver, ParkourTrajectorySample


def test_nav_tactical_ai_and_streaming_plugins() raises:
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    TransformPlugin().build(app)
    NavPlugin(draw_debug=False).build(app)
    TacticalAiPlugin().build(app)
    WorldStreamingPlugin().build(app)

    assert_true(app.resources.has[NavPluginStateResource]())
    assert_true(app.resources.has[StreamingNavTileCache]())
    assert_true(app.resources.has[TacticalAiResource]())
    assert_true(app.resources.has[WorldStreamingResource]())

    # Verify NavPlugin and TacticalAiPlugin systems are non-exclusive (`exclusive=False`)
    var found_nav = False
    ref fixed_sys = app.schedule.stages[STAGE_FIXED_UPDATE].systems
    for i in range(len(fixed_sys)):
        if fixed_sys[i].name == "flint.nav.crowd_step":
            found_nav = True
            assert_true(not fixed_sys[i].exclusive)
    assert_true(found_nav)

    var found_nav_dbg = False
    ref post_sys = app.schedule.stages[STAGE_POST_UPDATE].systems
    for i in range(len(post_sys)):
        if post_sys[i].name == "flint.nav.debug_extract":
            found_nav_dbg = True
            assert_true(not post_sys[i].exclusive)
    assert_true(found_nav_dbg)

    var found_tac = False
    ref upd_sys = app.schedule.stages[STAGE_UPDATE].systems
    for i in range(len(upd_sys)):
        if upd_sys[i].name == "flint.ai.tactical" or upd_sys[i].name == "flint.ai.behavior_tree_tick":
            found_tac = True
            assert_true(not upd_sys[i].exclusive)
    assert_true(found_tac)

    # Bake a simple flat floor PhysicsWorld -> NavMesh
    var pw = PhysicsWorld(gravity=0.0)
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(12.0, 0.5, 12.0), Float32(0.0))
    var nav_st = app.resources.get_ptr_mut[NavPluginStateResource]().value()
    var polys = nav_st[unsafe_offset=0].bake_from_physics(pw, NavMeshConfig())
    assert_true(polys > 0)

    # Spawn OffMeshLinkComponent + NavPathFollowerComponent + TacticalAgentComponent + StreamingAnchor
    var link_e = app.world.spawn_empty()
    _ = app.world.insert[LocalTransform](link_e, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app.world.insert[OffMeshLinkComponent](
        link_e, OffMeshLinkComponent(Vec3(-1.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0))
    )

    var walker = app.world.spawn_empty()
    _ = app.world.insert[LocalTransform](walker, LocalTransform(Vec3(-4.0, 0.0, 0.0)))
    _ = app.world.insert[NavPathFollowerComponent](
        walker, NavPathFollowerComponent(max_speed=Float32(4.0), goal=Vec3(4.0, 0.0, 0.0), has_goal=True)
    )
    _ = app.world.insert[WorldStreamingAnchorComponent](walker, WorldStreamingAnchorComponent(True, 10))

    var bt = BehaviorTree()
    _ = bt.add_action(1)
    var lib = BtTaskLibrary()
    _ = lib.add_wait(1, Float32(0.05))
    var tac_e = app.world.spawn_empty()
    _ = app.world.insert[LocalTransform](tac_e, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app.world.insert[TacticalAgentComponent](tac_e, TacticalAgentComponent(bt^, lib^))

    # Run EQS query via TacticalAiResource
    var eqs = EnvQuery.grid(Vec3(0.0, 0.0, 0.0), Float32(4.0), Float32(2.0))
    _ = eqs.add_distance_test(Vec3(3.0, 0.0, 0.0), Float32(1.0), prefer_far=False)
    var tac_res = app.resources.get_ptr_mut[TacticalAiResource]().value()
    var eqs_res = tac_res[unsafe_offset=0].run_eqs(eqs, nav_st[unsafe_offset=0].navmesh, pw)
    assert_true(eqs_res.found())
    assert_equal(tac_res[unsafe_offset=0].eqs_queries_run, 1)

    for _ in range(15):
        app.step_one_frame(Float32(1.0 / 60.0))

    assert_equal(len(app.resources.get_ptr[NavPluginStateResource]().value()[unsafe_offset=0].navmesh.off_mesh_links), 1)
    assert_true(app.world.get_ptr[LocalTransform](walker).value()[unsafe_offset=0].translation.x > Float32(-3.5))
    assert_true(app.resources.get_ptr[TacticalAiResource]().value()[unsafe_offset=0].agent_ticks >= 15)
    print("[PASS] test_nav_tactical_ai_and_streaming_plugins")


def test_game_flow_additive_and_persistent_scenes() raises:
    _ = make_dirs("build/tmp_wave3")
    var reg = ComponentRegistry.with_builtins()

    # Save two tiny `.flscn` files
    var w_a = EngineApp(AppConfig(headless=True, worker_threads=0))
    var e_a = w_a.world.spawn_empty()
    _ = w_a.world.insert[LocalTransform](e_a, LocalTransform(Vec3(1.0, 0.0, 0.0)))
    var sc_a = Scene("level_a")
    var path_a = String("build/tmp_wave3/level_a.flscn")
    assert_true(sc_a.save_flscn_file(path_a, w_a.world, reg))

    var w_b = EngineApp(AppConfig(headless=True, worker_threads=0))
    var e_b = w_b.world.spawn_empty()
    _ = w_b.world.insert[LocalTransform](e_b, LocalTransform(Vec3(9.0, 0.0, 0.0)))
    var sc_b = Scene("level_b")
    var path_b = String("build/tmp_wave3/level_b.flscn")
    assert_true(sc_b.save_flscn_file(path_b, w_b.world, reg))

    # Build live world with 1 persistent player + 1 transient prop
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    var player = app.world.spawn_empty()
    _ = app.world.insert[LocalTransform](player, LocalTransform(Vec3(42.0, 0.0, 0.0)))
    _ = app.world.insert[PersistentEntityComponent](player, PersistentEntityComponent(1))
    var transient = app.world.spawn_empty()
    _ = app.world.insert[LocalTransform](transient, LocalTransform(Vec3(-5.0, 0.0, 0.0)))

    var flow = GameFlow("build/tmp_wave3/saves")
    # 1. Additive load + unload
    var added = flow.load_additive_scene(app.world, reg, path_a, "dlc_chunk")
    assert_equal(added, 1)
    assert_equal(len(flow.additive_scenes), 1)
    assert_equal(app.world.entity_count(), 3)
    var removed = flow.unload_additive_scene(app.world, "dlc_chunk")
    assert_equal(removed, 1)
    assert_equal(app.world.entity_count(), 2)
    assert_true(app.world.is_alive(player))

    # 2. Persistent-preserving scene transition: transient despawns, player stays, level_b spawns!
    assert_true(flow.transition_to_scene_preserving_persistent(app.world, reg, path_b))
    assert_true(app.world.is_alive(player))
    assert_true(not app.world.is_alive(transient))
    assert_equal(app.world.entity_count(), 2)
    assert_true(abs(app.world.get_ptr[LocalTransform](player).value()[unsafe_offset=0].translation.x - Float32(42.0)) < Float32(1e-4))

    _ = remove_file(path_a)
    _ = remove_file(path_b)
    print("[PASS] test_game_flow_additive_and_persistent_scenes")


def test_physics_multi_hit_ccd_and_parkour_ik_and_motionbricks() raises:
    # 1. PhysicsWorld.sweep_multi_hit against a 90-degree corner (2 sequential static boxes)
    var pw = PhysicsWorld(gravity=0.0)
    var mover = pw.add_sphere(Vec3(0.0, 1.0, 0.0), Float32(0.25), Float32(1.0))
    pw.bodies[mover].enable_ccd = True
    # Angled/perpendicular walls forming a funnel corner
    _ = pw.add_box(Vec3(2.0, 1.0, 0.0), Vec3(0.25, 2.0, 4.0), Float32(0.0))  # Wall at x=1.75
    _ = pw.add_box(Vec3(0.0, 1.0, 2.0), Vec3(4.0, 2.0, 0.25), Float32(0.0))  # Wall at z=1.75
    pw.end_body_batch()

    var multi = pw.sweep_multi_hit(mover, Vec3(4.0, 0.0, 4.0), max_hits=4)
    assert_true(len(multi) >= 2)

    # Dynamic multi-hit CCD step: fast diagonal velocity should bounce/slide without tunneling past either wall
    pw.bodies[mover].linear_vel = Vec3(180.0, 0.0, 180.0)
    pw.step(Float32(1.0 / 60.0))
    assert_true(pw.bodies[mover].pos.x < Float32(2.0))
    assert_true(pw.bodies[mover].pos.z < Float32(2.0))

    # 2. ParkourSolver.apply_to_neural_inbetween propagates hand/foot IK targets + weights
    var parkour = ParkourSolver()
    parkour.action = PARKOUR_LEDGE_MANTLE
    parkour.hand_target_l = Vec3(-0.3, 1.8, 1.0)
    parkour.hand_target_r = Vec3(0.3, 1.8, 1.0)
    parkour.foot_target = Vec3(0.0, 1.0, 0.9)
    var sample = ParkourTrajectorySample()
    sample.active_pd_blend_weight = Float32(0.6)
    sample.active_pd_motor_scale = Float32(0.8)
    sample.hand_ik_weight = Float32(0.95)
    sample.foot_ik_weight = Float32(0.40)

    var neural = NeuralInbetweenComponent()
    parkour.apply_to_neural_inbetween(sample, neural)
    assert_true((neural.hand_ik_target_l - parkour.hand_target_l).length() < Float32(1e-5))
    assert_true((neural.hand_ik_target_r - parkour.hand_target_r).length() < Float32(1e-5))
    assert_true((neural.foot_ik_target - parkour.foot_target).length() < Float32(1e-5))
    assert_true(abs(neural.hand_ik_weight - Float32(0.95)) < Float32(1e-5))
    assert_true(abs(neural.foot_ik_weight - Float32(0.40)) < Float32(1e-5))

    # 3. MotionBricksWorker.auto_load works cleanly whether weights exist or fall back
    var worker = MotionBricksWorker.auto_load(make_default_soma_skeleton())
    assert_true(len(worker.skeleton.names) > 0)
    print("[PASS] test_physics_multi_hit_ccd_and_parkour_ik_and_motionbricks")


def test_narrative_fldlg_flquest_flitems_kit() raises:
    var items_json = '{"items":[{"id":"gold_coin","name":"Gold Coin","max_stack":50,"value":1,"tags":["currency"]},{"id":"iron_key","name":"Iron Key","max_stack":1,"value":10,"tags":["key","quest"]}]}'
    var quest_json = '{"quests":[{"id":"q_gate","title":"Unlock the Gate","reward_item":"gold_coin","reward_count":75,"reward_flag":"gate_done","objectives":[{"id":"find_key","desc":"Find the iron key","count":2}]}]}'
    var dlg_json = '{"id":"guard_intro","entry":"n0","nodes":[{"id":"n0","speaker":"Guard","text":"Halt!","choices":[{"text":"Secret passphrase","next":"n_vip","require_flag":"has_badge"},{"text":"I will find the key","next":"n_accept","set_flag":"met_guard","start_quest":"q_gate"}]}]}'

    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    var nplug = NarrativePlugin(inventory_capacity=8)
    nplug.add_items_json(items_json)
    nplug.add_quests_json(quest_json)
    nplug.add_dialogue_json(dlg_json)
    nplug.build(app)

    assert_true(app.resources.has[GameplayCatalogResource]())
    ref cat = app.resources.get_ptr[GameplayCatalogResource]().value()[unsafe_offset=0]
    assert_true(not cat.has_parse_errors())
    assert_true(cat.find_dialogue("guard_intro") >= 0)
    assert_true(cat.find_quest("q_gate") >= 0)

    # Canonical ECS DialogueRunner + QuestLogComponent + InventoryComponent flow
    ref dg = cat.dialogues[cat.find_dialogue("guard_intro")]
    var qlog = QuestLogComponent()
    var runner = DialogueRunner()
    assert_true(runner.start(dg, 0, qlog, cat.quests))

    # Before `has_badge` is set, only choice 1 is available
    var avail = runner.available_choice_indices(dg, qlog)
    assert_equal(len(avail), 1)
    assert_equal(avail[0], 1)

    # Selecting choice 1 sets `met_guard` and starts `q_gate`
    assert_true(runner.select_choice(dg, 1, qlog, quests=cat.quests))
    assert_true(qlog.has_flag("met_guard"))
    assert_equal(qlog.get_quest_state("q_gate"), GP_QUEST_ACTIVE)

    # Advancing objective to completion grants 75 gold_coins + reward_flag into InventoryComponent!
    qlog.add_counter("q_gate:find_key", 1)
    _ = qlog.advance_quests(cat.quests)
    assert_equal(qlog.get_quest_state("q_gate"), GP_QUEST_ACTIVE)
    qlog.add_counter("q_gate:find_key", 1)
    var done_q = qlog.advance_quests(cat.quests)
    assert_equal(len(done_q), 1)
    assert_equal(qlog.get_quest_state("q_gate"), GP_QUEST_COMPLETED)
    assert_true(qlog.has_flag("gate_done"))
    var inv_comp = InventoryComponent(8, 4)
    inv_comp.apply_quest_item_deltas(cat.items, qlog)
    var gold_id = narrative_item_id_hash("gold_coin")
    assert_equal(inv_comp.count_item(gold_id), 75)

    # Verify canonical ItemDatabase -> compile_items_to_gameplay -> InventoryComponent stack splitting + grid/weight/equip (#095)
    var rich_items_json = (
        '{"items":['
        + '{"id":"gold_coin","name":"Gold Coin","max_stack":50,"value":1,"weight":0.05},'
        + '{"id":"great_blade","name":"Great Blade","max_stack":1,"value":250,"grid_w":2,"grid_h":3,"weight":6.5,"equip_slot":"weapon"},'
        + '{"id":"plate_mail","name":"Plate Mail","max_stack":1,"value":400,"grid_w":2,"grid_h":2,"weight":14.0,"equip_slot":"armor"}'
        + "]}"
    )
    var idb = ItemDatabase()
    assert_equal(idb.load_json(rich_items_json), 3)
    var gp_cat = ItemCatalog()
    assert_equal(compile_items_to_gameplay(idb, gp_cat), 3)
    var blade_id = narrative_item_id_hash("great_blade")
    var plate_id = narrative_item_id_hash("plate_mail")
    var blade_idx = gp_cat.find(blade_id)
    assert_true(blade_idx >= 0)
    assert_equal(gp_cat.items[blade_idx].grid_w, 2)
    assert_equal(gp_cat.items[blade_idx].grid_h, 3)
    assert_true(abs(gp_cat.items[blade_idx].weight - Float32(6.5)) < Float32(1e-4))
    assert_equal(gp_cat.items[blade_idx].equip_slot, EQUIP_SLOT_WEAPON)
    var plate_idx = gp_cat.find(plate_id)
    assert_true(plate_idx >= 0)
    assert_equal(gp_cat.items[plate_idx].grid_w, 2)
    assert_equal(gp_cat.items[plate_idx].grid_h, 2)
    assert_true(abs(gp_cat.items[plate_idx].weight - Float32(14.0)) < Float32(1e-4))
    assert_equal(gp_cat.items[plate_idx].equip_slot, EQUIP_SLOT_ARMOR)

    var inv = InventoryComponent(8, 4)
    assert_equal(inv.add_item(gp_cat, gold_id, 75), 75)
    assert_equal(inv.count_item(gold_id), 75)
    assert_equal(len(inv.entries), 2)
    assert_equal(inv.remove_item(gold_id, 30), 30)
    assert_equal(inv.count_item(gold_id), 45)
    assert_equal(inv.add_item(gp_cat, blade_id, 1), 1)
    assert_true(inv.equip_item(gp_cat, blade_id))

    # Verify #095 multi-attacker interleaved hit dedup ring + staggered/dead _collect_hitboxes guard
    var att1 = CombatStateComponent(100.0, 50.0, team=1)
    var att2 = CombatStateComponent(100.0, 50.0, team=1)
    var defn = CombatStateComponent(500.0, 500.0, team=2)
    var hb1 = HitboxComponent()
    hb1.active = True
    hb1.attack_id = UInt64(101)
    hb1.team = 1
    hb1.radius = Float32(2.0)
    hb1.base_damage = Float32(10.0)
    hb1.poise_damage = Float32(1.0)
    hb1.iframe_grant_ticks = 0
    hb1.active_start_tick = 0
    hb1.active_end_tick = 10
    var hb2 = HitboxComponent()
    hb2.active = True
    hb2.attack_id = UInt64(202)
    hb2.team = 1
    hb2.radius = Float32(2.0)
    hb2.base_damage = Float32(15.0)
    hb2.poise_damage = Float32(1.0)
    hb2.iframe_grant_ticks = 0
    hb2.active_start_tick = 0
    hb2.active_end_tick = 10
    var hurt = HurtboxComponent()
    hurt.radius = Float32(2.0)
    var r1 = evaluate_combat_hit(hb1, Vec3(0.0, 0.0, 0.0), att1, hurt, Vec3(0.5, 0.0, 0.0), defn, 11, 99)
    assert_true(r1[0], "attacker 1 first swing must connect")
    var r2 = evaluate_combat_hit(hb2, Vec3(0.0, 0.0, 0.0), att2, hurt, Vec3(0.5, 0.0, 0.0), defn, 22, 99)
    assert_true(r2[0], "attacker 2 interleaved swing must connect")
    var r1_dup = evaluate_combat_hit(hb1, Vec3(0.0, 0.0, 0.0), att1, hurt, Vec3(0.5, 0.0, 0.0), defn, 11, 99)
    assert_true(not r1_dup[0], "attacker 1 same swing must NOT re-hit after attacker 2 interleaved")
    var r2_dup = evaluate_combat_hit(hb2, Vec3(0.0, 0.0, 0.0), att2, hurt, Vec3(0.5, 0.0, 0.0), defn, 22, 99)
    assert_true(not r2_dup[0], "attacker 2 same swing must NOT re-hit")
    assert_true(abs(defn.hp - Float32(475.0)) < Float32(1e-3))

    # Staggered & dead attackers must have their hitboxes deactivated by _collect_hitboxes in GameplayPlugin
    var c_app = EngineApp(AppConfig(worker_threads=0))
    c_app.add_plugin(TransformPlugin())
    c_app.add_plugin(GameplayPlugin())
    var e_stag = c_app.world.spawn()
    var cs_stag = CombatStateComponent(100.0, 50.0, team=1)
    cs_stag.is_attacking = True
    cs_stag.is_staggered = True
    cs_stag.stagger_ticks = 10
    cs_stag.attack_tick = 2
    var hb_stag = HitboxComponent()
    hb_stag.active = True
    hb_stag.attack_id = UInt64(501)
    hb_stag.team = 1
    hb_stag.radius = Float32(3.0)
    hb_stag.base_damage = Float32(20.0)
    hb_stag.poise_damage = Float32(5.0)
    hb_stag.active_start_tick = 0
    hb_stag.active_end_tick = 10
    _ = c_app.world.insert[LocalTransform](e_stag, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = c_app.world.insert[CombatStateComponent](e_stag, cs_stag^)
    _ = c_app.world.insert[HitboxComponent](e_stag, hb_stag^)

    var e_dead = c_app.world.spawn()
    var cs_dead = CombatStateComponent(100.0, 50.0, team=1)
    cs_dead.hp = Float32(0.0)
    cs_dead.is_attacking = True
    cs_dead.is_dead = True
    cs_dead.attack_tick = 2
    var hb_dead = HitboxComponent()
    hb_dead.active = True
    hb_dead.attack_id = UInt64(502)
    hb_dead.team = 1
    hb_dead.radius = Float32(3.0)
    hb_dead.base_damage = Float32(20.0)
    hb_dead.poise_damage = Float32(5.0)
    hb_dead.active_start_tick = 0
    hb_dead.active_end_tick = 10
    _ = c_app.world.insert[LocalTransform](e_dead, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = c_app.world.insert[CombatStateComponent](e_dead, cs_dead^)
    _ = c_app.world.insert[HitboxComponent](e_dead, hb_dead^)

    var e_tgt = c_app.world.spawn()
    _ = c_app.world.insert[LocalTransform](e_tgt, LocalTransform(Vec3(0.5, 0.0, 0.0)))
    _ = c_app.world.insert[CombatStateComponent](e_tgt, CombatStateComponent(100.0, 50.0, team=2))
    _ = c_app.world.insert[HurtboxComponent](e_tgt, HurtboxComponent())
    c_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(not c_app.world.get_ptr[HitboxComponent](e_stag).value()[unsafe_offset=0].active, "staggered attacker hitbox must be deactivated")
    assert_true(not c_app.world.get_ptr[HitboxComponent](e_dead).value()[unsafe_offset=0].active, "dead attacker hitbox must be deactivated")
    assert_true(abs(c_app.world.get_ptr[CombatStateComponent](e_tgt).value()[unsafe_offset=0].hp - Float32(100.0)) < Float32(1e-3), "staggered/dead attackers must deal zero damage")
    c_app.shutdown()

    # Verify asset cooker recognizes .fldlg, .flquest, .flitems, and .ogg
    assert_true(_classify_asset_ext("story/guard.fldlg")[0])
    assert_true(_classify_asset_ext("quests/main.flquest")[0])
    assert_true(_classify_asset_ext("db/loot.flitems")[0])
    assert_true(_classify_asset_ext("audio/theme.ogg")[0])

    # #095 v20-F: .flitems combat/consumable stats forwarding & .fldlg authored entry_node_id preservation
    var v20_items_json = (
        '{"items":['
        + '{"id":"rune_axe","name":"Rune Axe","max_stack":1,"equip_slot":"weapon","weapon_damage_bonus":22.5},'
        + '{"id":"aegis_plate","name":"Aegis Plate","max_stack":1,"equip_slot":"armor","armor_mitigation":0.40},'
        + '{"id":"vital_tonic","name":"Vital Tonic","max_stack":10,"heal_hp":35.0,"restore_stamina":20.0,'
        + '"damage_buff_mult":1.35,"damage_buff_sec":6.0,"consumable":true}'
        + "]}"
    )
    var v20_db = ItemDatabase()
    assert_equal(v20_db.load_json(v20_items_json), 3)
    var v20_cat = GameplayCatalogResource()
    assert_equal(compile_items_to_gameplay_catalog(v20_db, v20_cat), 3)
    var axe_idx = v20_cat.items.find(narrative_item_id_hash("rune_axe"))
    var aegis_idx = v20_cat.items.find(narrative_item_id_hash("aegis_plate"))
    var tonic_idx = v20_cat.items.find(narrative_item_id_hash("vital_tonic"))
    assert_true(axe_idx >= 0 and aegis_idx >= 0 and tonic_idx >= 0)
    assert_true(abs(v20_cat.items.items[axe_idx].weapon_damage_bonus - Float32(22.5)) < Float32(1e-4))
    assert_true(abs(v20_cat.items.items[aegis_idx].armor_mitigation - Float32(0.40)) < Float32(1e-4))
    assert_true(abs(v20_cat.items.items[tonic_idx].heal_hp - Float32(35.0)) < Float32(1e-4))
    assert_true(abs(v20_cat.items.items[tonic_idx].restore_stamina - Float32(20.0)) < Float32(1e-4))
    assert_true(abs(v20_cat.items.items[tonic_idx].damage_buff_mult - Float32(1.35)) < Float32(1e-4))
    assert_true(abs(v20_cat.items.items[tonic_idx].damage_buff_sec - Float32(6.0)) < Float32(1e-4))
    assert_true(v20_cat.items.items[tonic_idx].consumable)

    var v20_dlg_json = (
        '{"id":"elder_intro","entry":"greeting","nodes":['
        + '{"id":"bye","speaker":"Elder","text":"Safe travels."},'
        + '{"id":"middle","speaker":"Elder","text":"Hear my tale."},'
        + '{"id":"greeting","speaker":"Elder","text":"Welcome back!","set_flag":"elder_greeted",'
        + '"choices":[{"text":"Continue","next":"middle"}]}'
        + "]}"
    )
    var v20_app = EngineApp(AppConfig(headless=True))
    var v20_gp = GameplayPlugin()
    v20_gp.build(v20_app)
    var v20_np = NarrativePlugin()
    v20_np.add_items_json(v20_items_json)
    v20_np.add_dialogue_json(v20_dlg_json)
    v20_np.build(v20_app)
    var v20_cat_opt = v20_app.resources.get_ptr[GameplayCatalogResource]()
    assert_true(Bool(v20_cat_opt))
    ref v20_cat_res = v20_cat_opt.value()[unsafe_offset=0]
    var v20_gidx = v20_cat_res.find_dialogue("elder_intro")
    assert_true(v20_gidx >= 0)
    assert_equal(v20_cat_res.dialogues[v20_gidx].entry_node_id, 2)
    assert_equal(dialogue_entry_node_id(v20_app.resources, "elder_intro"), 2)
    _ = DIALOGUE_START_AT_ENTRY
    v20_app.shutdown()

    print("[PASS] test_narrative_fldlg_flquest_flitems_kit")


def main() raises:
    test_nav_tactical_ai_and_streaming_plugins()
    test_game_flow_additive_and_persistent_scenes()
    test_physics_multi_hit_ccd_and_parkour_ik_and_motionbricks()
    test_narrative_fldlg_flquest_flitems_kit()
    print("=== ALL WAVE 3 TRACKS 1 & 2 TESTS PASSED ===")
