"""Standalone Regression Suite for Lane W3 — Studio Supertools, Bet A Hardening & Runtime Spine.

Verifies under `-O3 --fp-mode contract=off --Werror`:
  1. Runtime Spine (`CameraPlugin` + `VirtualCameraComponent` codec/pose sync + `NavObstacleComponent`
     codec/dynamic `NavMesh` obstacle carving + `game_runtime.mojo` & `FlintStudioState` registration).
  2. Bet A Hardening:
     - `scene.solve_layout dry_run=True` preview ghosts (`preview_ghosts`, `AgentTheatre3D`, Approve applies
       BOTH `target_pos` AND `target_rot` cleanly without empty-payload `queue_mcp_replay` corruption).
     - `scene.inspect_semantic` skips `is_trigger` volumes and detects overlapping solid bodies.
     - `pie.run_playtest` restores `ScalableRenderer` dimensions after failure capture and routes `InputMap`
       `"move"` / `"jump"` actions to `CharacterControllerComponent` without a `.so` plugin.
     - `AgentMissionControlPanel` workspace `flint.toml` `[agent] command` trust banner (`Trust` / `Dismiss`),
       `StudioAgentRuntime` role switching (`switch_role` + `_briefed` re-briefing), and full telemetry
       mappings across all 16 Bet A + Bet B/C/D MCP tools.
  3. All 8 Bet B/C/D MCP v2 Supertools (`tools/list`, allowlists, and end-to-end execution):
     - `shader.compile_and_hotswap`
     - `render.set_stylized_post` (preset + `.cube` LUT file)
     - `render.capture_turntable_gif` (GIF89a bytes + atomic camera restore)
     - `studio.publish_web` (`<flint-stage>` embed + `#remix=` + manifest)
     - `procedural.eval_sdf` (CSG contour + weathering + undoable spawn)
     - `procedural.biome_scatter` (Poisson/exclusion scatter + single undoable tx)
     - `studio.fit_material_from_image` (swatch PBR fit + tweaks + entity assignment)
     - `studio.preview_neural_transition` (`NeuralInbetweenComponent` attachment + clip frames)
  4. Studio UI/HUD/Palette quick-action wiring (`StudioHeaderBar` `[Share]` pill `HDR_ACT_SHARE`,
     `populate_studio_palette` new `PAL_CMD_*` entries, and `execute_palette_command` execution).
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.neural_motion import NeuralInbetweenComponent
from flint.app.engine_app import AppConfig, EngineApp
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins, register_game_codecs
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.render.plugin import MeshRendererComponent
from flint.assets.server import AssetServer
from flint.camera.plugin import (
    CameraBrainResource,
    VirtualCameraComponent,
    register_camera_codecs,
)
from flint.camera.vcam import VCAM_FIXED, VCAM_FOLLOW
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.devtools.mcp_transport import mcp_tool_allowed_in_batch, mcp_tool_is_mutating
from flint.nav.navmesh import OBSTACLE_BOX, OBSTACLE_CYLINDER, NavMeshConfig
from flint.nav.plugin import (
    NavObstacleComponent,
    NavPlugin,
    NavPluginStateResource,
    register_nav_codecs,
)
from flint.physics.plugin import CharacterControllerComponent, ColliderComponent
from flint.physics.world import PhysicsWorld
from flint.platform.input import InputState
from flint.platform.os import get_time, make_dirs, read_bytes, write_bytes
from flint.render.font import SdfFont
from flint.render.render_world import DebugLineBatch, RenderWorld, ScalableRenderer
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import LocalTransform
from flint.studio.agent_bridge import _ghost_kind_for_mcp_tool, _summarize_mcp_event
from flint.studio.agent_bus import (
    ACT_ASSET_PROCEDURAL,
    ACT_ENTITY_TRANSFORM,
    ACT_LIGHT_ENV,
    ACT_MATERIAL_STYLE,
    ACT_PIE_CONTROL,
    ACT_VIEWPORT_CAPTURE,
    GHOST_MATERIAL,
    GHOST_SPAWN,
    GHOST_TRANSFORM,
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
    action_kind_from_mcp_tool,
)
from flint.studio.agent_panel import (
    PANEL_ACT_APPROVE,
    PANEL_ACT_DISMISS_UNTRUSTED_AGENT,
    PANEL_ACT_TRUST_PROJECT_AGENT,
    AgentMissionControlPanel,
    AgentPanelAction,
)
from flint.studio.agent_theatre_3d import emit_agent_viewport_3d_overlays
from flint.studio.palette import StudioCommandPalette
from flint.studio.palette_registry import (
    PAL_CMD_AGENT_TRUST_WORKSPACE,
    PAL_CMD_BIOME_SCATTER,
    PAL_CMD_CAPTURE_TURNTABLE_GIF,
    PAL_CMD_FIT_MATERIAL_PHOTO,
    PAL_CMD_LOOKDEV_STYLIZED_PRESET,
    PAL_CMD_PUBLISH_WEB,
    PAL_CMD_SCENE_SEMANTIC_AUDIT,
    PAL_CMD_SHARE_HUB,
    PAL_CMD_SPAWN_SDF_SCULPT,
    populate_studio_palette,
)
from flint.studio.studio_app import COLLIDER_NONE, FlintStudioState, McpToolEvent
from flint.studio.studio_mcp_handlers import McpServerV2
from flint.studio.model_inspector_actions import dispatch_model_inspector
from flint.studio.model_source import StudioModelSource
from flint.studio.viewport_hud import HDR_ACT_SHARE, StudioHeaderBar
from flint.ui.animator import UiAnimator
from flint.ui.context import UiContext
from flint.ui.draw_list import UiDrawList
from flint.ui.theme import StudioTheme


def _make_tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var ns = Int(get_time() * 1000000.0)
    var path = "/tmp/flint_w3_" + tag + "_" + String(pid) + "_" + String(ns)
    _ = make_dirs(path)
    return path


def _str_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _mcp_init(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
) raises:
    var resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test_w3","version":"1.0"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(resp.find('"protocolVersion":"2025-06-18"').or_else(-1) >= 0, "initialize failed: " + resp)


def _mcp_call(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
    req_id: Int,
    tool_name: String,
    args_json: String,
) -> String:
    var req = (
        '{"jsonrpc":"2.0","id":'
        + String(req_id)
        + ',"method":"tools/call","params":{"name":"'
        + tool_name
        + '","arguments":'
        + args_json
        + "}}"
    )
    return mcp.handle_jsonrpc(req, studio, assets, pool)


# ============================================================================
# 1. Runtime Spine: CameraPlugin + VirtualCameraComponent + NavObstacleComponent
# ============================================================================

def test_camera_spine_codecs_and_render_sync() raises:
    # Binary & JSON codec roundtrip for VirtualCameraComponent
    var vc = VirtualCameraComponent(VCAM_FOLLOW, priority=7, follow_entity=UInt64(42))
    vc.lock_entity = UInt64(99)
    vc.blend_in_time = Float32(0.75)
    vc.fov_deg = Float32(52.5)
    vc.distance = Float32(6.25)
    vc.pitch_deg = Float32(22.0)
    vc.yaw_deg = Float32(-35.0)
    vc.look_offset = Vec3(0.2, 1.8, -0.4)
    vc.follow_yaw_from_target = False

    var bw = BlobWriter()
    vc.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var vc_bin = VirtualCameraComponent.read_bin(br, 1)
    assert_equal(vc_bin.priority, 7)
    assert_equal(Int(vc_bin.mode), Int(VCAM_FOLLOW))
    assert_equal(vc_bin.follow_entity, UInt64(42))
    assert_equal(vc_bin.lock_entity, UInt64(99))
    assert_true(abs(vc_bin.fov_deg - Float32(52.5)) < Float32(1e-4))
    assert_true(abs(vc_bin.distance - Float32(6.25)) < Float32(1e-4))
    assert_true(abs(vc_bin.look_offset.y - Float32(1.8)) < Float32(1e-4))
    assert_false(vc_bin.follow_yaw_from_target)

    var jdoc = parse_json(_str_bytes(vc.write_json()))
    var vc_json = VirtualCameraComponent.read_json(jdoc, jdoc.root)
    assert_equal(vc_json.priority, 7)
    assert_equal(vc_json.follow_entity, UInt64(42))
    assert_true(abs(vc_json.fov_deg - Float32(52.5)) < Float32(1e-3))
    assert_false(vc_json.follow_yaw_from_target)

    # Registration in game_runtime & Studio
    var reg = ComponentRegistry()
    register_game_codecs(reg)
    assert_true(reg.find_by_name("VirtualCameraComponent") >= 0)
    assert_true(reg.find_by_name("NavObstacleComponent") >= 0)

    var reg2 = ComponentRegistry()
    register_camera_codecs(reg2)
    assert_true(reg2.find_by_name("VirtualCameraComponent") >= 0)

    # CameraPlugin live RenderWorld.camera sync via game_runtime
    var app = EngineApp(AppConfig(worker_threads=0))
    var gcfg = GameRuntimeConfig(headless=True)
    add_game_plugins(app, gcfg)
    assert_true(Bool(app.resources.get_ptr[CameraBrainResource]()))

    var cam_ent = app.world.spawn()
    _ = app.world.insert(cam_ent, LocalTransform(Vec3(3.0, 2.5, -6.0)))
    var fixed_vcam = VirtualCameraComponent(VCAM_FIXED, priority=10)
    fixed_vcam.fov_deg = Float32(48.0)
    _ = app.world.insert(cam_ent, fixed_vcam)

    app.startup()
    app.step_one_frame(Float32(1.0 / 60.0))

    var rw_after = app.resources.get_ptr[RenderWorld]()
    assert_true(Bool(rw_after))
    ref cam_pkt = rw_after.value()[unsafe_offset=0].camera
    assert_true(abs(cam_pkt.eye.x - Float32(3.0)) < Float32(0.05), "eye.x synced from CameraBrain")
    assert_true(abs(cam_pkt.eye.y - Float32(2.5)) < Float32(0.05), "eye.y synced from CameraBrain")
    assert_true(abs(cam_pkt.eye.z - Float32(-6.0)) < Float32(0.05), "eye.z synced from CameraBrain")
    assert_true(abs(cam_pkt.fov_y_deg - Float32(48.0)) < Float32(0.05), "fov_y_deg synced from CameraBrain")

    # Studio also registers CameraPlugin + codec
    var studio = FlintStudioState()
    assert_true(Bool(studio.app.resources.get_ptr[CameraBrainResource]()))
    assert_true(studio.registry.find_by_name("VirtualCameraComponent") >= 0)
    assert_true(studio.registry.find_by_name("NavObstacleComponent") >= 0)
    print("[PASS] test_camera_spine_codecs_and_render_sync")


def test_nav_obstacle_spine_codecs_and_live_carving() raises:
    # Binary & JSON codec roundtrip for box and cylinder NavObstacleComponent
    var ob = NavObstacleComponent.box(Vec3(1.2, 0.8, 2.4))
    var bw = BlobWriter()
    ob.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var ob_bin = NavObstacleComponent.read_bin(br, 1)
    assert_equal(Int(ob_bin.shape), Int(OBSTACLE_BOX))
    assert_true(abs(ob_bin.half_extents.x - Float32(1.2)) < Float32(1e-4))
    assert_true(abs(ob_bin.half_extents.z - Float32(2.4)) < Float32(1e-4))
    assert_true(ob_bin.active)

    var oc = NavObstacleComponent.cylinder(Float32(0.9), Float32(1.5), active=False)
    var jdoc = parse_json(_str_bytes(oc.write_json()))
    var oc_json = NavObstacleComponent.read_json(jdoc, jdoc.root)
    assert_equal(Int(oc_json.shape), Int(OBSTACLE_CYLINDER))
    assert_true(abs(oc_json.radius - Float32(0.9)) < Float32(1e-3))
    assert_true(abs(oc_json.half_height - Float32(1.5)) < Float32(1e-3))
    assert_false(oc_json.active)

    var reg = ComponentRegistry()
    register_nav_codecs(reg)
    assert_true(reg.find_by_name("NavObstacleComponent") >= 0)

    # Live transform-synced dynamic NavMesh obstacle carving
    var app = EngineApp(AppConfig(worker_threads=0))
    app.add_plugin(NavPlugin(draw_debug=False))
    _ = app.world.register_component[LocalTransform]()

    # Bake a clean floor NavMesh directly onto NavPluginStateResource
    var pw = PhysicsWorld(gravity=Float32(0.0))
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
    var cfg = NavMeshConfig()
    cfg.cell_size = Float32(0.5)
    var st_mut = app.resources.get_ptr_mut[NavPluginStateResource]()
    assert_true(Bool(st_mut))
    var polys = st_mut.value()[unsafe_offset=0].bake_from_physics(pw, cfg)
    assert_true(polys > 0, "floor navmesh should bake polygons")

    # Spawn a dynamic NavObstacleComponent entity
    var obs_ent = app.world.spawn()
    _ = app.world.insert(obs_ent, LocalTransform(Vec3(0.0, 0.5, 2.0)))
    _ = app.world.insert(obs_ent, NavObstacleComponent.box(Vec3(1.0, 1.0, 1.0)))

    app.startup()
    app.step_one_frame(Float32(1.0 / 60.0))
    var st_ptr = app.resources.get_ptr[NavPluginStateResource]()
    assert_true(Bool(st_ptr))
    assert_equal(len(st_ptr.value()[unsafe_offset=0].entity_to_obstacle), 1)
    assert_equal(len(st_ptr.value()[unsafe_offset=0].navmesh.obstacles), 1)
    assert_true(abs(st_ptr.value()[unsafe_offset=0].navmesh.obstacles[0].pos.z - Float32(2.0)) < Float32(1e-3))

    # Move obstacle entity -> NavMesh obstacle updates in place
    var lt_ptr = app.world.get_ptr_mut[LocalTransform](obs_ent)
    lt_ptr.value()[unsafe_offset=0].translation = Vec3(3.5, 0.5, -1.5)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(len(st_ptr.value()[unsafe_offset=0].navmesh.obstacles), 1)
    assert_true(abs(st_ptr.value()[unsafe_offset=0].navmesh.obstacles[0].pos.x - Float32(3.5)) < Float32(1e-3))

    # Deactivate obstacle -> carved obstacle removed
    var oc_ptr = app.world.get_ptr_mut[NavObstacleComponent](obs_ent)
    oc_ptr.value()[unsafe_offset=0].active = False
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(len(st_ptr.value()[unsafe_offset=0].entity_to_obstacle), 0)
    assert_equal(len(st_ptr.value()[unsafe_offset=0].navmesh.obstacles), 0)
    print("[PASS] test_nav_obstacle_spine_codecs_and_live_carving")


# ============================================================================
# 2. Bet A Hardening: Dry-Run Ghosts, Trigger Skip, Playtest Restore & Trust UI
# ============================================================================

def test_bet_a_hardening_ghosts_triggers_playtest_and_trust() raises:
    var tmp = _make_tmp_dir("bet_a_hardening")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(tmp)
    mcp.suppress_stdio_on_gpu_init = True
    _mcp_init(mcp, studio, assets, pool)

    # A) scene.solve_layout dry_run=True preview ghosts + Approve applies BOTH target_pos AND target_rot
    var plinth_id = studio.spawn_entity("Plinth", position=Vec3(0.0, 0.5, 0.0), collider_half_extents=Vec3(1.5, 0.5, 1.5))
    var box_id = studio.spawn_entity("Statue", position=Vec3(0.0, 2.0, 0.0), collider_half_extents=Vec3(0.4, 0.5, 0.4))
    var ed_plinth = studio.editor_id_of(plinth_id)
    var ed_box = studio.editor_id_of(box_id)
    var solve_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        10,
        "scene.solve_layout",
        '{"seed":7,"dry_run":true,"editor_ids":['
        + String(ed_box)
        + '],"arrangement":{"kind":"ring_around","target_editor_id":'
        + String(ed_plinth)
        + ',"radius_m":1.2,"face_inward":true},"constraints":[{"kind":"on_top_of","target_editor_id":'
        + String(ed_plinth)
        + '}]}',
    )
    assert_true(solve_resp.find('\\"ok\\":true').or_else(-1) >= 0, "solve_layout dry_run failed: " + solve_resp)
    assert_true(len(studio.agent_bus.preview_ghosts) >= 1, "preview_ghosts should mirror dry_run")
    assert_true(len(studio.agent_bus.pending_approvals) >= 1, "pending_approvals should host theatre preview")
    var pa = studio.agent_bus.pending_approvals[0].copy()
    assert_equal(pa.tool_name, "")
    assert_equal(pa.raw_payload_json, "")
    var dlines = DebugLineBatch()
    assert_true(emit_agent_viewport_3d_overlays(studio.agent_bus, dlines, Float32(0.5)) > 0)

    # Approve via panel action -> must apply BOTH target_pos AND non-identity target_rot without corrupting replay queue
    var expected_pos = pa.ghost.target_pos
    var expected_rot = pa.ghost.target_rot
    var app_act = AgentPanelAction(PANEL_ACT_APPROVE)
    app_act.approval_id = pa.approval_id
    studio.apply_agent_panel_action(app_act)
    assert_equal(len(studio.agent_bus.pending_approvals), 0)
    assert_equal(len(studio.mcp_replay_queue), 0)
    var box_ent = studio.resolve_entity(box_id)
    var lt_after = studio.app.world.get_ptr[LocalTransform](box_ent)
    assert_true(Bool(lt_after))
    assert_true((lt_after.value()[unsafe_offset=0].translation - expected_pos).length() < Float32(0.02))
    assert_true(
        abs(lt_after.value()[unsafe_offset=0].rotation.x - expected_rot.x) < Float32(0.02)
        and abs(lt_after.value()[unsafe_offset=0].rotation.y - expected_rot.y) < Float32(0.02)
        and abs(lt_after.value()[unsafe_offset=0].rotation.z - expected_rot.z) < Float32(0.02)
        and abs(lt_after.value()[unsafe_offset=0].rotation.w - expected_rot.w) < Float32(0.02),
        "Approve must apply target_rot too",
    )
    assert_true(abs(lt_after.value()[unsafe_offset=0].rotation.y) > Float32(0.1), "face_inward target_rot should be non-identity")

    # B) scene.inspect_semantic skips is_trigger volumes, catches solid overlaps
    var solid_a = studio.spawn_entity("SolidA", position=Vec3(-5.0, 0.5, 0.0), collider_half_extents=Vec3(0.5, 0.5, 0.5))
    var trig_b = studio.spawn_entity("TriggerZone", position=Vec3(-5.0, 0.5, 0.0), collider_half_extents=Vec3(0.5, 0.5, 0.5))
    var trig_ent = studio.resolve_entity(trig_b)
    var tc_ptr = studio.app.world.get_ptr_mut[ColliderComponent](trig_ent)
    assert_true(Bool(tc_ptr))
    tc_ptr.value()[unsafe_offset=0].is_trigger = True

    var sem_trig = _mcp_call(mcp, studio, assets, pool, 11, "scene.inspect_semantic", "{}")
    assert_true(sem_trig.find('\\"penetration_count\\":0').or_else(-1) >= 0, "trigger must not count as penetration: " + sem_trig)

    tc_ptr.value()[unsafe_offset=0].is_trigger = False
    var sem_solid = _mcp_call(mcp, studio, assets, pool, 12, "scene.inspect_semantic", "{}")
    assert_true(sem_solid.find('\\"penetration_count\\":1').or_else(-1) >= 0, "overlapping solids must report penetration: " + sem_solid)
    _ = solid_a

    # C) pie.run_playtest restores ScalableRenderer dimensions after failure capture & drives CharacterControllerComponent
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt:
        _ = rend_opt.value()[unsafe_offset=0].resize(512, 288)
    else:
        studio.app.resources.insert(ScalableRenderer(512, 288))

    var floor_id = studio.spawn_entity("PlayFloor", position=Vec3(0.0, -0.5, 0.0), collider_half_extents=Vec3(12.0, 0.5, 12.0))
    var hero_id = studio.spawn_entity("Hero", position=Vec3(0.0, 1.0, 0.0), collider_kind=COLLIDER_NONE)
    var goal_id = studio.spawn_entity("KccGoalTrigger", position=Vec3(1.4, 1.0, 0.0), collider_half_extents=Vec3(0.8, 1.2, 0.8))
    var goal_view = studio.entities[goal_id].copy()
    goal_view.is_trigger = True
    _ = studio.commit_node_edit(goal_id, goal_view^, "Mark KCC Goal Trigger")
    var hero_ent = studio.resolve_entity(hero_id)
    var ed_hero = studio.editor_id_of(hero_id)
    var ed_goal = studio.editor_id_of(goal_id)
    _ = studio.app.world.register_component[CharacterControllerComponent]()
    _ = studio.app.world.insert(hero_ent, CharacterControllerComponent())

    var fail_pt = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        13,
        "pie.run_playtest",
        '{"mode":"scripted","player_editor_id":'
        + String(ed_hero)
        + ',"max_ticks":15,"dt":0.0166667,"capture_on_failure":true,"replay_path":"replays/fail_test.flrp",'
        + '"script":[{"start_tick":0,"hold_ticks":15,"action":"move","axis_2d":[1.0,0.0]}],'
        + '"invariants":{"no_fall_below_y":50.0}}',
    )
    assert_true(fail_pt.find('\\"passed\\":false').or_else(-1) >= 0, "expected failing invariant: " + fail_pt)
    var rend_chk = studio.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(rend_chk))
    assert_equal(rend_chk.value()[unsafe_offset=0].width, 512)
    assert_equal(rend_chk.value()[unsafe_offset=0].height, 288)
    _ = floor_id

    # Verify CharacterControllerComponent walks right into KccGoalTrigger when InputMap "move" is injected (no .so plugin)
    var move_pt = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        14,
        "pie.run_playtest",
        '{"mode":"scripted","player_editor_id":'
        + String(ed_hero)
        + ',"max_ticks":60,"dt":0.0166667,"capture_on_failure":false,'
        + '"script":[{"start_tick":0,"hold_ticks":60,"action":"move","axis_2d":[1.0,0.0]}],'
        + '"invariants":{"trigger_reached":{"editor_id":'
        + String(ed_goal)
        + ',"within_ticks":60}}}',
    )
    assert_true(move_pt.find('\\"trigger_reached\\":true').or_else(-1) >= 0, "CharacterController should walk into trigger via InputMap move: " + move_pt)
    assert_true(move_pt.find('\\"passed\\":true').or_else(-1) >= 0, "KCC scripted playtest should pass: " + move_pt)

    # D) AgentMissionControlPanel trust UI banner & StudioAgentRuntime role re-briefing + 16-tool telemetry
    studio.agent_runtime.workspace_root = tmp
    studio.agent_runtime.trust_config_path = tmp + "/trusted_agents.conf"
    studio.agent_runtime.pending_untrusted_command = "echo fake-workspace-agent"
    studio.agent_runtime.pending_untrusted_label = "WorkspaceBot"
    studio.agent_runtime.acp_command = String("")

    var panel = AgentMissionControlPanel()
    var dl = UiDrawList()
    var theme = StudioTheme()
    var font = SdfFont()
    var inp = InputState()
    _ = panel.render_and_update(
        dl,
        studio.agent_bus,
        theme,
        -1,
        font,
        Float32(0.0),
        Float32(0.0),
        Float32(360.0),
        Float32(720.0),
        inp,
        Float32(0.016),
        Float32(1.0),
        untrusted_command=studio.agent_runtime.pending_untrusted_command,
        untrusted_label=studio.agent_runtime.pending_untrusted_label,
    )
    assert_true(panel.trust_banner_visible, "trust banner must be visible when untrusted command pending")
    assert_true(panel.trust_btn_w > Float32(10.0))

    # Click Trust button -> emits PANEL_ACT_TRUST_PROJECT_AGENT -> activates trusted command
    var click_inp = InputState()
    click_inp.last_mouse_x = panel.trust_btn_x + panel.trust_btn_w * Float32(0.5)
    click_inp.last_mouse_y = panel.trust_btn_y + panel.trust_btn_h * Float32(0.5)
    click_inp.mouse_pressed_state[0] = True
    var acts = panel.render_and_update(
        dl,
        studio.agent_bus,
        theme,
        -1,
        font,
        Float32(0.0),
        Float32(0.0),
        Float32(360.0),
        Float32(720.0),
        click_inp,
        Float32(0.016),
        Float32(1.016),
        untrusted_command=studio.agent_runtime.pending_untrusted_command,
        untrusted_label=studio.agent_runtime.pending_untrusted_label,
    )
    var saw_trust = False
    for i in range(len(acts)):
        if acts[i].kind == PANEL_ACT_TRUST_PROJECT_AGENT:
            saw_trust = True
            studio.apply_agent_panel_action(acts[i])
    assert_true(saw_trust, "clicking Trust button must emit PANEL_ACT_TRUST_PROJECT_AGENT")
    assert_false(studio.agent_runtime.has_untrusted_project_agent())
    assert_equal(studio.agent_runtime.acp_command, "echo fake-workspace-agent")

    # Dismiss action clears pending untrusted command without trusting
    studio.agent_runtime.pending_untrusted_command = "echo ignored-agent"
    studio.agent_runtime.acp_command = String("")
    studio.apply_agent_panel_action(AgentPanelAction(PANEL_ACT_DISMISS_UNTRUSTED_AGENT))
    assert_false(studio.agent_runtime.has_untrusted_project_agent())
    assert_equal(studio.agent_runtime.acp_command, "")

    # Role switching & re-briefing
    _ = studio.agent_runtime._ensure_interactive_slot()
    studio.agent_runtime.acp_pool[0].client.session_id = "acp-test-session-1"
    var p1 = studio.agent_runtime._briefed(ROLE_SCENE_BUILDER, "build room")
    assert_true(p1.byte_length() > String("build room").byte_length())
    assert_equal(Int(studio.agent_runtime.current_briefed_role()), Int(ROLE_SCENE_BUILDER))
    var p2 = studio.agent_runtime._briefed(ROLE_SCENE_BUILDER, "second msg")
    assert_equal(p2, "second msg")
    studio.agent_runtime.switch_role(ROLE_LOOKDEV_ARTIST)
    var p3 = studio.agent_runtime._briefed(ROLE_LOOKDEV_ARTIST, "tune lighting")
    assert_true(p3.byte_length() > String("tune lighting").byte_length(), "role switch must re-brief")
    assert_equal(Int(studio.agent_runtime.current_briefed_role()), Int(ROLE_LOOKDEV_ARTIST))

    # Full telemetry mappings across Bet A + Bet B/C/D tools
    assert_equal(Int(action_kind_from_mcp_tool("render.capture_multiview")), Int(ACT_VIEWPORT_CAPTURE))
    assert_equal(Int(action_kind_from_mcp_tool("scene.solve_layout")), Int(ACT_ENTITY_TRANSFORM))
    assert_equal(Int(action_kind_from_mcp_tool("pie.run_playtest")), Int(ACT_PIE_CONTROL))
    assert_equal(Int(action_kind_from_mcp_tool("shader.compile_and_hotswap")), Int(ACT_MATERIAL_STYLE))
    assert_equal(Int(action_kind_from_mcp_tool("render.set_stylized_post")), Int(ACT_LIGHT_ENV))
    assert_equal(Int(action_kind_from_mcp_tool("render.capture_turntable_gif")), Int(ACT_VIEWPORT_CAPTURE))
    assert_equal(Int(action_kind_from_mcp_tool("procedural.eval_sdf")), Int(ACT_ASSET_PROCEDURAL))
    assert_equal(Int(action_kind_from_mcp_tool("procedural.biome_scatter")), Int(ACT_ASSET_PROCEDURAL))
    assert_equal(Int(action_kind_from_mcp_tool("studio.fit_material_from_image")), Int(ACT_MATERIAL_STYLE))
    assert_equal(Int(action_kind_from_mcp_tool("studio.preview_neural_transition")), Int(ACT_PIE_CONTROL))
    assert_equal(Int(_ghost_kind_for_mcp_tool("procedural.eval_sdf")), Int(GHOST_SPAWN))
    assert_equal(Int(_ghost_kind_for_mcp_tool("shader.compile_and_hotswap")), Int(GHOST_MATERIAL))
    assert_equal(Int(_ghost_kind_for_mcp_tool("scene.solve_layout")), Int(GHOST_TRANSFORM))
    var empty_doc = JsonDocument()
    assert_true(_summarize_mcp_event(McpToolEvent(tool_name="procedural.eval_sdf"), empty_doc, empty_doc).byte_length() > 0)
    assert_true(_summarize_mcp_event(McpToolEvent(tool_name="studio.publish_web"), empty_doc, empty_doc).byte_length() > 0)
    assert_true(_summarize_mcp_event(McpToolEvent(tool_name="studio.preview_neural_transition"), empty_doc, empty_doc).byte_length() > 0)
    _ = ROLE_GAMEPLAY_CODER
    _ = ROLE_QA_PLAYTESTER
    print("[PASS] test_bet_a_hardening_ghosts_triggers_playtest_and_trust")


# ============================================================================
# 3. All 8 Bet B/C/D MCP v2 Supertools
# ============================================================================

def _model_request(
    mut mcp: McpServerV2, mut studio: FlintStudioState, mut assets: AssetServer,
    mut pool: JobPool, args: String, expect_ok: Bool = True,
) raises -> JsonDocument:
    var raw = _mcp_call(mcp, studio, assets, pool, 333, "procedural.eval_sdf", args)
    var outer = parse_json(_str_bytes(raw))
    var result = outer.object_get(outer.root, "result")
    var content = outer.at(outer.object_get(result, "content"), 0)
    var body = parse_json(_str_bytes(outer.text(outer.object_get(content, "text"))))
    assert_true(body.valid, raw)
    assert_equal(body.boolean(body.object_get(body.root, "ok")), expect_ok, raw)
    return body^


def test_model_asset_browser() raises:
    var tmp = _make_tmp_dir("browser_model")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    studio.project_root = tmp
    studio.asset_browser_dir = tmp
    var asset = String("knob.flmodel")
    var source = _str_bytes("assembly 1\npart knob\nsphere 0.3\nend\nplace handle knob")
    assert_true(write_bytes(tmp + "/" + asset, source))
    assert_equal(studio.scan_asset_browser(tmp), 1)
    var tab = studio.activate_asset_entry(asset)
    assert_true(tab >= 0)
    assert_equal(studio.code_drawer.tabs[tab].disk_path, tmp + "/" + asset)
    var root = studio.activate_asset_entry(asset, drop_pos=Vec3(1, 2, 3), from_drop=True)
    assert_true(root >= 0)
    var handle = studio.children_of(root)[0]
    var key = studio.editor_id_of(handle)
    var mesh = studio.app.world.get_ptr[MeshRendererComponent](studio.resolve_entity(handle)).value()[].mesh_id
    var count = len(studio.undo_stack)
    var replacement = _str_bytes("assembly 1\npart knob\nsphere 0.5\nend\nplace handle knob")
    assert_true(write_bytes(tmp + "/" + asset, replacement))
    assert_equal(studio.activate_asset_entry(asset, target_entity_id=handle, from_drop=True), root)
    assert_equal(len(studio.undo_stack), count + 1)
    assert_equal(studio.editor_id_of(handle), key)
    assert_true(studio.app.world.get_ptr[MeshRendererComponent](studio.resolve_entity(handle)).value()[].mesh_id != mesh)
    assert_true(studio.undo())
    assert_equal(studio.app.world.get_ptr[MeshRendererComponent](studio.resolve_entity(handle)).value()[].mesh_id, mesh)
    print("[PASS] test_model_asset_browser")


def _click_model_inspector(mut studio: FlintStudioState, target: UInt64, widget: String) raises:
    var ui = UiContext()
    var inp = InputState()
    var id = UInt64(0)
    for _ in range(2):
        inp.begin_frame()
        ui.begin_frame(inp, 512, 720)
        id = ui.widget_id(widget)
        studio.model_inspector.draw(ui, target, 300)
        ui.end_frame()
    assert_true(id in ui.cached_rects, widget)
    var rect = ui.cached_rects[id]
    for down in [True, False]:
        inp.begin_frame()
        inp.move_mouse(rect.center_x(), rect.center_y())
        inp.set_mouse(0, down)
        ui.begin_frame(inp, 512, 720)
        studio.model_inspector.draw(ui, target, 300)
        ui.end_frame()


def test_model_inspector_orrery() raises:
    var tmp = _make_tmp_dir("model_inspector")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    studio.project_root = tmp
    studio.asset_browser_dir = tmp
    var source = read_bytes("examples/model/orrery.flmodel")
    assert_true(len(source) > 0)
    assert_true(write_bytes(tmp + "/orrery.flmodel", source))
    var root = studio.activate_asset_entry("orrery.flmodel", from_drop=True)
    assert_true(root >= 0)
    var pick = -1
    for slot in studio.entity_ids():
        var mark = studio.app.world.get_ptr[StudioModelSource](studio.resolve_entity(slot))
        if mark and mark.value()[].key == "screw_5":
            pick = slot
            break
    assert_true(pick >= 0)
    var target = studio.editor_id_of(pick)
    studio.select_entity(pick)
    var server = McpServerV2(tmp)
    _click_model_inspector(studio, target, "model_inspector_open")
    dispatch_model_inspector(server, studio)
    assert_equal(studio.model_inspector.picked, "screw_5", studio.model_inspector.status)
    assert_equal(studio.model_inspector.pattern, "screw")
    assert_equal(studio.model_inspector.fields[0].scope, "Pattern screw (24 instances)")
    assert_equal(studio.model_inspector.fields[4].scope, "Part slotted_screw (24 instances)")
    assert_equal(studio.model_inspector.fields[5].scope, "Material gilt (5 shared parts)")
    assert_equal(studio.model_inspector.value, "24")
    var levels = len(studio.undo_stack)
    var initial = studio.state_hash()
    studio.model_inspector.value = "0"
    studio.model_inspector.request = "preview_patch"
    dispatch_model_inspector(server, studio)
    assert_false(Bool(studio.model_inspector.token))
    assert_true(Bool(studio.model_inspector.status))
    assert_equal(studio.state_hash(), initial)
    studio.model_inspector.value = "12"
    _click_model_inspector(studio, target, "model_inspector_preview")
    dispatch_model_inspector(server, studio)
    assert_true(Bool(studio.model_inspector.token), studio.model_inspector.status)
    assert_true(len(studio.model_inspector.before) > 0)
    assert_true(studio.model_inspector.before != studio.model_inspector.after)
    assert_equal(studio.state_hash(), initial)
    assert_equal(len(studio.undo_stack), levels)
    # A competing edit of a different field must invalidate an old review receipt.
    var current = String(from_utf8=source.copy())
    var other = current.replace("place base plinth", "place base plinth at 0 1 0")
    var other_bytes = _str_bytes(other)
    assert_true(write_bytes(tmp + "/orrery.flmodel", other_bytes))
    assert_equal(studio.activate_asset_entry("orrery.flmodel", target_entity_id=pick, from_drop=True), root)
    studio.select_entity(pick)
    var competing = studio.state_hash()
    studio.model_inspector.request = "apply_patch"
    dispatch_model_inspector(server, studio)
    assert_true(studio.model_inspector.status.find("stale").or_else(-1) >= 0, studio.model_inspector.status)
    assert_equal(studio.state_hash(), competing)
    assert_equal(len(studio.undo_stack), levels + 1)
    studio.model_inspector.open(target)
    dispatch_model_inspector(server, studio)
    studio.model_inspector.value = "12"
    studio.model_inspector.request = "preview_patch"
    dispatch_model_inspector(server, studio)
    _click_model_inspector(studio, target, "model_inspector_apply")
    dispatch_model_inspector(server, studio)
    assert_equal(len(studio.undo_stack), levels + 2, studio.model_inspector.status)
    assert_equal(studio.slot_for_editor_id(target), pick)
    dispatch_model_inspector(server, studio)
    assert_equal(studio.model_inspector.value, "12")
    assert_true(studio.undo())
    assert_equal(studio.state_hash(), competing)
    assert_true(studio.redo())
    var path = tmp + "/orrery.flscnb"
    assert_true(studio.save_scene_file(path))
    var reopened = FlintStudioState()
    reopened.allow_lazy_headless_vulkan = False
    assert_true(reopened.load_scene_file(path))
    reopened.select_entity(reopened.slot_for_editor_id(target))
    reopened.selected_entity_ids.clear()  # Older scenes may retain only the primary selection.
    reopened.model_inspector.open(target)
    dispatch_model_inspector(server, reopened)
    assert_equal(reopened.model_inspector.picked, "screw_5")
    assert_equal(reopened.model_inspector.value, "12", reopened.model_inspector.status)
    print("[PASS] model Inspector orrery preview, conflict, undo and reopen")


def test_model_edit_lifecycle() raises:
    var tmp = _make_tmp_dir("model_source")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(tmp)
    _mcp_init(mcp, studio, assets, pool)
    var levels = len(studio.undo_stack)
    var count = len(studio.entity_ids())
    var hash_before = studio.state_hash()
    var ren = studio.app.resources.get_ptr[ScalableRenderer]().value()
    var materials = len(ren[].materials)
    var meshes = len(ren[].cpu_meshes)
    var source = "assembly 1\npart ball\nsphere 0.3\nend\nplace axle ball\nplace planet ball parent axle at 1 0 0\nlabel axle Axle A\nlabel planet Moon A"
    var inspect_args = '{"mode":"inspect","resolution":8,"recipe":' + json_quote(source) + "}"
    for _ in range(100):
        _ = _model_request(mcp, studio, assets, pool, inspect_args)
    assert_equal(len(studio.undo_stack), levels)
    assert_equal(len(studio.entity_ids()), count)
    assert_equal(len(ren[].materials), materials)
    assert_equal(len(ren[].cpu_meshes), meshes)
    assert_equal(studio.state_hash(), hash_before)
    var create = _model_request(mcp, studio, assets, pool, '{"mode":"apply","resolution":8,"position":[4,5,6],"recipe":' + json_quote(source) + "}")
    var root = create.integer(create.object_get(create.root, "entity_id"))
    var root_key = studio.editor_id_of(root)
    var rev = create.text(create.object_get(create.root, "revision"))
    var axle = studio.children_of(root)[0]
    var planet = studio.children_of(axle)[0]
    var planet_key = studio.editor_id_of(planet)
    studio.select_entity(planet)
    var r = studio.app.world.get_ptr[MeshRendererComponent](studio.resolve_entity(planet)).value()[].mesh_id
    assert_equal(r, studio.app.world.get_ptr[MeshRendererComponent](studio.resolve_entity(axle)).value()[].mesh_id)
    assert_equal(len(ren[].cpu_meshes), meshes + 1)
    var target = ',"target_editor_id":' + String(planet_key)
    var args = '{"mode":"apply"' + target + ',"expected_revision":' + json_quote(rev) + ',"recipe":'
    var original = studio.state_hash()
    _ = _model_request(mcp, studio, assets, pool, '{"mode":"apply"' + target + ',"expected_revision":"outdated","recipe":"sphere 0.1"}', False)
    _ = _model_request(mcp, studio, assets, pool, args + '"no shape"}', False)
    assert_equal(studio.state_hash(), original)
    assert_equal(len(studio.undo_stack), levels + 1)
    assert_equal(len(ren[].cpu_meshes), meshes + 1)
    var changed = source.replace("at 1 0 0", "at 2 0 0")
    _ = _model_request(mcp, studio, assets, pool, args + json_quote(changed) + "}")
    assert_equal(studio.editor_id_of(planet), planet_key)
    assert_equal(studio.selected_entity_id, planet)
    assert_equal(studio.parent_of(planet), axle)
    assert_equal(studio.app.world.get_ptr[LocalTransform](studio.resolve_entity(planet)).value()[].translation.x, Float32(2))
    assert_equal(len(ren[].cpu_meshes), meshes + 1, "placement changes must reuse renderer resources")
    assert_equal(len(studio.undo_stack), levels + 2)
    assert_true(studio.undo())
    assert_equal(studio.state_hash(), original)
    assert_equal(studio.selected_entity_id, planet)
    assert_true(studio.redo())
    var path = tmp + "/model.flscn"
    assert_true(studio.save_scene_file(path))
    var reopened = FlintStudioState()
    reopened.allow_lazy_headless_vulkan = False
    var other = McpServerV2(tmp)
    _mcp_init(other, reopened, assets, pool)
    _ = _model_request(other, reopened, assets, pool, '{"mode":"apply","resolution":8,"recipe":"box 1 1 1"}')
    assert_true(reopened.load_scene_file(path))
    var loaded = _model_request(other, reopened, assets, pool, '{"mode":"source"' + target + "}")
    assert_equal(loaded.text(loaded.object_get(loaded.root, "recipe")), changed)
    var loaded_root = reopened.slot_for_editor_id(root_key)
    var loaded_planet = reopened.slot_for_editor_id(planet_key)
    assert_equal(reopened.model_root(loaded_planet), loaded_root)
    var restored = reopened.app.world.get_ptr[MeshRendererComponent](reopened.resolve_entity(loaded_planet)).value()[].mesh_id
    assert_true(restored != r, "persisted runtime mesh IDs must be rebound")
    var fresh = reopened.app.resources.get_ptr[ScalableRenderer]().value()
    assert_equal(fresh[].cpu_meshes[restored].positions, ren[].cpu_meshes[r].positions)
    var revision = loaded.text(loaded.object_get(loaded.root, "revision"))
    _ = _model_request(other, reopened, assets, pool, '{"mode":"apply"' + target + ',"expected_revision":' + json_quote(revision) + ',"recipe":' + json_quote(source) + "}")
    assert_true(reopened.undo())
    var undone = _model_request(other, reopened, assets, pool, '{"mode":"source"' + target + "}")
    assert_equal(undone.text(undone.object_get(undone.root, "recipe")), changed)
    var second = _model_request(other, reopened, assets, pool, '{"mode":"apply","resolution":8,"recipe":"box 2 1 1"}')
    var second_root = second.integer(second.object_get(second.root, "entity_id"))
    assert_true(reopened.reparent_entity(loaded_planet, second_root))
    assert_equal(reopened.model_root(loaded_planet), loaded_root)
    var edit = '{"mode":"apply"' + target + ',"expected_revision":' + json_quote(revision) + ',"recipe":'
    var larger = changed.replace("sphere 0.3", "sphere 0.4")
    var moved = _model_request(other, reopened, assets, pool, edit + json_quote(larger) + "}")
    assert_equal(reopened.parent_of(loaded_planet), second_root)
    assert_equal(reopened.model_root(loaded_planet), loaded_root)
    reopened.select_entity(loaded_planet)
    var without_planet = "assembly 1\npart ball\nsphere 0.4\nend\nplace axle ball"
    var next_rev = moved.text(moved.object_get(moved.root, "revision"))
    _ = _model_request(other, reopened, assets, pool, '{"mode":"apply"' + target + ',"expected_revision":' + json_quote(next_rev) + ',"recipe":' + json_quote(without_planet) + "}")
    assert_false(reopened.is_alive_id(loaded_planet))
    assert_true(reopened.selected_entity_id != loaded_planet)
    assert_true(reopened.undo())
    assert_equal(reopened.selected_entity_id, loaded_planet)
    var copy = reopened.duplicate_entity(loaded_root)
    assert_true(copy >= 0)
    assert_equal(reopened.model_root(reopened.children_of(copy)[0]), copy)
    var linked = reopened.duplicate_entity(loaded_planet)
    assert_true(linked >= 0)
    assert_equal(reopened.model_root(linked), loaded_root)
    var rename = _mcp_call(other, reopened, assets, pool, 334, "ecs.patch_components", '{"editor_id":' + String(planet_key) + ',"name":"Artist Moon"}')
    assert_true(rename.find("Artist Moon").or_else(-1) >= 0 or reopened.entities[loaded_planet].name == "Artist Moon", rename)
    var relabeled = changed.replace("label axle Axle A", "label axle Axle B").replace("label planet Moon A", "label planet Moon B")
    _ = _model_request(other, reopened, assets, pool, '{"mode":"apply"' + target + ',"expected_revision":' + json_quote(next_rev) + ',"recipe":' + json_quote(relabeled) + "}")
    assert_equal(reopened.entities[reopened.children_of(loaded_root)[0]].name, "Axle B")
    assert_equal(reopened.entities[loaded_planet].name, "Artist Moon")
    var original_mesh = reopened.app.world.get_ptr[MeshRendererComponent](reopened.resolve_entity(loaded_planet)).value()[].mesh_id
    assert_equal(reopened.app.world.get_ptr[MeshRendererComponent](reopened.resolve_entity(linked)).value()[].mesh_id, original_mesh)
    print("[PASS] test_model_edit_lifecycle")


def test_all_8_bet_bcd_mcp_supertools() raises:
    var tmp = _make_tmp_dir("bet_bcd_mcp")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(tmp)
    mcp.suppress_stdio_on_gpu_init = True
    _mcp_init(mcp, studio, assets, pool)

    # Verify tools/list advertises all 8 new supertools and allowlists/mutating flags are configured
    var tlist = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}',
        studio,
        assets,
        pool,
    )
    var expected_tools = [
        String("shader.compile_and_hotswap"),
        String("render.set_stylized_post"),
        String("render.capture_turntable_gif"),
        String("studio.publish_web"),
        String("procedural.eval_sdf"),
        String("procedural.biome_scatter"),
        String("studio.fit_material_from_image"),
        String("studio.preview_neural_transition"),
    ]
    for i in range(len(expected_tools)):
        assert_true(tlist.find(expected_tools[i]).or_else(-1) >= 0, "tools/list missing: " + expected_tools[i])

    assert_true(mcp_tool_allowed_in_batch("shader.compile_and_hotswap"))
    assert_true(mcp_tool_allowed_in_batch("render.set_stylized_post"))
    assert_true(mcp_tool_allowed_in_batch("procedural.eval_sdf"))
    assert_true(mcp_tool_allowed_in_batch("procedural.biome_scatter"))
    assert_true(mcp_tool_allowed_in_batch("studio.fit_material_from_image"))
    assert_false(mcp_tool_is_mutating("render.capture_turntable_gif"))

    var target_id = studio.spawn_entity("HeroProp", position=Vec3(0.0, 0.5, 0.0))

    # 1) shader.compile_and_hotswap
    var sh_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        20,
        "shader.compile_and_hotswap",
        '{"name":"cel_rim_hero","entity_id":'
        + String(target_id)
        + ',"preset":"stylized_rim","base_color":[0.2,0.55,0.85],"roughness":0.35,"metallic":0.1,"rim_strength":0.65}',
    )
    assert_true(sh_resp.find('\\"ok\\":true').or_else(-1) >= 0, "shader.compile_and_hotswap failed: " + sh_resp)
    assert_true(sh_resp.find('\\"spirv_words\\":').or_else(-1) >= 0)
    assert_true(sh_resp.find('\\"wgsl_bytes\\":').or_else(-1) >= 0)
    assert_true(sh_resp.find('\\"glsl_es300_bytes\\":').or_else(-1) >= 0)
    assert_equal(studio.active_shader_name, "cel_rim_hero")
    assert_true(studio.active_shader_wgsl_bytes > 0)
    assert_true(studio.active_shader_glsl_bytes > 0)

    # 2) render.set_stylized_post (preset + custom .cube LUT file)
    var post_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        21,
        "render.set_stylized_post",
        '{"preset":"ghibli","lut_intensity":0.9}',
    )
    assert_true(post_resp.find('\\"ok\\":true').or_else(-1) >= 0, "render.set_stylized_post preset failed: " + post_resp)
    assert_true(post_resp.find('\\"lut_valid\\":true').or_else(-1) >= 0)
    assert_true(studio.stylized_lookdev.is_active())

    var cube_txt = (
        'TITLE "WarmTest"\n'
        + "LUT_3D_SIZE 2\n"
        + "0.0 0.0 0.0\n"
        + "1.0 0.1 0.0\n"
        + "0.0 1.0 0.0\n"
        + "1.0 1.0 0.0\n"
        + "0.0 0.0 1.0\n"
        + "1.0 0.0 1.0\n"
        + "0.0 1.0 1.0\n"
        + "1.0 1.0 1.0\n"
    )
    var cube_bytes = _str_bytes(cube_txt)
    assert_true(write_bytes(tmp + "/warm.cube", cube_bytes))
    var cube_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        22,
        "render.set_stylized_post",
        '{"lut_cube_path":"warm.cube","crease_ink":true}',
    )
    assert_true(cube_resp.find('\\"ok\\":true').or_else(-1) >= 0, "render.set_stylized_post .cube failed: " + cube_resp)
    assert_true(cube_resp.find("WarmTest").or_else(-1) >= 0)

    # 3) render.capture_turntable_gif (GIF89a header + atomic camera restore)
    var gif_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        23,
        "render.capture_turntable_gif",
        '{"output_path":"captures/turn.gif","frames":4,"width":96,"height":64,"fps":12}',
    )
    assert_true(gif_resp.find('\\"ok\\":true').or_else(-1) >= 0, "render.capture_turntable_gif failed: " + gif_resp)
    assert_true(gif_resp.find('\\"camera_restored\\":true').or_else(-1) >= 0)
    var gif_bytes = read_bytes(tmp + "/captures/turn.gif")
    assert_true(len(gif_bytes) > 64, "GIF output should be non-empty")
    assert_equal(Int(gif_bytes[0]), 71)
    assert_equal(Int(gif_bytes[1]), 73)
    assert_equal(Int(gif_bytes[2]), 70)
    assert_equal(Int(gif_bytes[3]), 56)
    assert_equal(Int(gif_bytes[4]), 57)
    assert_equal(Int(gif_bytes[5]), 97)

    # 4) studio.publish_web
    var pub_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        24,
        "studio.publish_web",
        '{"target":"web","title":"W3 Demo Stage","execute":false}',
    )
    assert_true(pub_resp.find('\\"ok\\":true').or_else(-1) >= 0, "studio.publish_web failed: " + pub_resp)
    assert_true(pub_resp.find("<flint-stage").or_else(-1) >= 0)
    assert_true(pub_resp.find("#remix=").or_else(-1) >= 0)
    var man_bytes = read_bytes(tmp + "/dist/web/publish_manifest.json")
    assert_true(len(man_bytes) > 10, "publish_manifest.json should be written")

    # 5) procedural.eval_sdf
    var sdf_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        25,
        "procedural.eval_sdf",
        '{"name":"CrystalBoulder","resolution":12,"bounds_half":1.5,"weathering":true,"spawn":true,'
        + '"primitives":[{"kind":"sphere","op":"union","radius":0.85,"center":[0.0,0.0,0.0]},'
        + '{"kind":"box","op":"smooth_union","smooth_k":0.2,"half_extents":[0.45,0.65,0.45],"center":[0.35,0.2,0.0]}]}',
    )
    assert_true(sdf_resp.find('\\"ok\\":true').or_else(-1) >= 0, "procedural.eval_sdf failed: " + sdf_resp)
    assert_true(sdf_resp.find('\\"weathered\\":true').or_else(-1) >= 0)
    assert_true(sdf_resp.find('\\"vertex_count\\":0,').or_else(-1) < 0, "SDF should produce non-empty mesh")
    assert_true(sdf_resp.find('\\"triangle_count\\":0,').or_else(-1) < 0)

    var recipe_resp = _mcp_call(
        mcp, studio, assets, pool, 251, "procedural.eval_sdf",
        '{"recipe":"box 2 1 2 at 12 0 0\\ncut cylinder 0.5 2 at 12 0 0","resolution":12,"spawn":false}',
    )
    assert_true(recipe_resp.find('\\"node_count\\":3').or_else(-1) >= 0, "translated recipe: " + recipe_resp)
    var invalid_resp = _mcp_call(
        mcp, studio, assets, pool, 252, "procedural.eval_sdf",
        '{"recipe":"box 2 1 2\\ncut cylinder 0.5"}',
    )
    assert_true(invalid_resp.find("line 2").or_else(-1) >= 0, "missing recipe diagnostic: " + invalid_resp)

    # 6) procedural.biome_scatter
    var bio_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        26,
        "procedural.biome_scatter",
        '{"seed":77,"area_min":[-6.0,-6.0],"area_max":[6.0,6.0],"spawn":true,"max_spawn":12,'
        + '"layers":[{"name":"Pine","species_id":0,"target_count":6,"exclusion_radius":1.2},'
        + '{"name":"MossRock","species_id":1,"target_count":4,"exclusion_radius":1.0}]}',
    )
    assert_true(bio_resp.find('\\"ok\\":true').or_else(-1) >= 0, "procedural.biome_scatter failed: " + bio_resp)
    assert_true(bio_resp.find('\\"spawned_count\\":0,').or_else(-1) < 0, "biome_scatter should spawn > 0 instances")

    # 7) studio.fit_material_from_image (swatch mode -> recipe < 2KB + tweaks + entity assignment)
    var fit_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        27,
        "studio.fit_material_from_image",
        '{"name":"TerracottaClay","entity_id":'
        + String(target_id)
        + ',"target_color":[0.72,0.34,0.22],"steps":16,"register_tweaks":true}',
    )
    assert_true(fit_resp.find('\\"ok\\":true').or_else(-1) >= 0, "studio.fit_material_from_image failed: " + fit_resp)
    assert_true(fit_resp.find('\\"recipe_bytes\\":').or_else(-1) >= 0)
    assert_true(fit_resp.find('\\"tweaks_registered\\":0').or_else(-1) < 0, "expected >0 tweaks registered: " + fit_resp)

    # 8) studio.preview_neural_transition
    var neu_resp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        28,
        "studio.preview_neural_transition",
        '{"entity_id":'
        + String(target_id)
        + ',"duration_sec":0.5,"fps":30.0,"joint_count":8,"attach_component":true}',
    )
    assert_true(neu_resp.find('\\"ok\\":true').or_else(-1) >= 0, "studio.preview_neural_transition failed: " + neu_resp)
    assert_true(neu_resp.find('\\"used_neural\\":true').or_else(-1) >= 0)
    assert_true(neu_resp.find('\\"component_attached\\":true').or_else(-1) >= 0)
    var hero_ent = studio.resolve_entity(target_id)
    assert_true(studio.app.world.has[NeuralInbetweenComponent](hero_ent))
    print("[PASS] test_all_8_bet_bcd_mcp_supertools")


# ============================================================================
# 4. Studio UI/HUD/Palette Quick-Action Wiring
# ============================================================================

def test_studio_header_share_and_palette_supertools() raises:
    # A) StudioHeaderBar [Share] pill emits HDR_ACT_SHARE when clicked
    var hdr = StudioHeaderBar()
    var dl = UiDrawList()
    var font = SdfFont()
    var theme = StudioTheme()
    var anim = UiAnimator()
    var hit_share = False
    var probe_x = Float32(1060.0)
    while probe_x <= Float32(1240.0):
        var act = hdr.draw(
            dl,
            -1,
            font,
            theme,
            anim,
            Float32(1280.0),
            "w3_scene.flsc",
            False,
            0,
            0,
            0,
            0,
            probe_x,
            Float32(20.0),
            True,
            True,
        )
        if act.kind == HDR_ACT_SHARE:
            hit_share = True
            break
        probe_x += Float32(8.0)
    assert_true(hit_share, "StudioHeaderBar [Share] pill must emit HDR_ACT_SHARE")

    # B) Command Palette registers all 9 new PAL_CMD_* entries
    var pal = StudioCommandPalette()
    populate_studio_palette(pal, List[String](), List[Int](), List[String](), False)
    var want_cmds = [
        PAL_CMD_AGENT_TRUST_WORKSPACE,
        PAL_CMD_SHARE_HUB,
        PAL_CMD_CAPTURE_TURNTABLE_GIF,
        PAL_CMD_PUBLISH_WEB,
        PAL_CMD_LOOKDEV_STYLIZED_PRESET,
        PAL_CMD_SPAWN_SDF_SCULPT,
        PAL_CMD_BIOME_SCATTER,
        PAL_CMD_FIT_MATERIAL_PHOTO,
        PAL_CMD_SCENE_SEMANTIC_AUDIT,
    ]
    for wi in range(len(want_cmds)):
        var found = False
        for pi in range(len(pal.items)):
            if pal.items[pi].action_id == want_cmds[wi]:
                found = True
                break
        assert_true(found, "palette missing PAL_CMD id=" + String(want_cmds[wi]))

    # C) execute_palette_command executes the new Studio supertool commands cleanly
    var studio = FlintStudioState()
    var ent_id = studio.spawn_entity("LookdevBall", position=Vec3(0.0, 0.5, 0.0))
    studio.select_entity(ent_id, False)

    assert_true(studio.execute_palette_command(PAL_CMD_SHARE_HUB))
    assert_true(studio.share_modal_open)

    assert_true(studio.execute_palette_command(PAL_CMD_LOOKDEV_STYLIZED_PRESET))
    assert_true(studio.stylized_lookdev.is_active())

    assert_true(studio.execute_palette_command(PAL_CMD_PUBLISH_WEB))
    assert_true(studio.last_share_embed_html.find("<flint-stage").or_else(-1) >= 0)

    var before_cnt = len(studio.entity_ids())
    assert_true(studio.execute_palette_command(PAL_CMD_SPAWN_SDF_SCULPT))
    assert_true(len(studio.entity_ids()) > before_cnt)

    var before_bio = len(studio.entity_ids())
    assert_true(studio.execute_palette_command(PAL_CMD_BIOME_SCATTER))
    assert_true(len(studio.entity_ids()) > before_bio)

    assert_true(studio.execute_palette_command(PAL_CMD_FIT_MATERIAL_PHOTO))
    assert_true(studio.execute_palette_command(PAL_CMD_SCENE_SEMANTIC_AUDIT))
    print("[PASS] test_studio_header_share_and_palette_supertools")


def main() raises:
    test_camera_spine_codecs_and_render_sync()
    test_nav_obstacle_spine_codecs_and_live_carving()
    test_bet_a_hardening_ghosts_triggers_playtest_and_trust()
    test_model_edit_lifecycle()
    test_model_asset_browser()
    test_model_inspector_orrery()
    test_all_8_bet_bcd_mcp_supertools()
    test_studio_header_share_and_palette_supertools()
    print("[PASS] test_flint_v5_bet_w3_wiring: all W3 checks passed")
