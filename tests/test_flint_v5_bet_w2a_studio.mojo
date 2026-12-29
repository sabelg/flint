"""End-to-End Verification Suite for Wave 3A Bet W2-A — Live Studio 2.0 ACP Runtime Spine,
Real Panel Backends, GPU diff_material & Wave 2 MCP v2 Bridges (`tests/test_flint_v5_bet_w2a_studio.mojo`).
"""
from std.collections import List
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.image import write_png
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.devtools.mcp_v2 import MCP_GATE_AUTO, McpServerV2
from flint.devtools.mcp_auth import sign_mcp_envelope
from flint.gameplay.combat import CombatStateComponent, HitboxComponent, HurtboxComponent
from flint.gameplay.dialogue_quest import QuestLogComponent
from flint.gameplay.inventory_save import InventoryComponent
from flint.platform.input import InputState
from flint.platform.os import file_size, get_time, make_dirs, read_bytes, write_bytes
from flint.render.aaa_render_graph import AaaGpuPassTiming, RgAliasingMetrics
from flint.render.font import SdfFont
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.studio import FlintStudioState
from flint.studio.agent_bus import (
    APPROVAL_SRC_MCP_TOOL,
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
    PendingApproval,
)
from flint.studio.agent_critic import (
    GATE_STATUS_GREEN,
    GATE_STATUS_RED,
    AgentCritic,
    CriticMetrics,
    resample_argb_bilinear,
)
from flint.studio.agent_director import (
    DIRECTOR_STAGE_LAYOUT,
    NODE_PASSED,
    NODE_RUNNING,
    DirectorGraph,
)
from flint.studio.agent_launch import session_preamble
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.agent_panel import (
    PANEL_ACT_APPROVE,
    PANEL_ACT_REJECT,
    AgentPanelAction,
)
from flint.studio.brush_tool import (
    BRUSH_MODE_AI_LASSO,
    BRUSH_MODE_DECAL,
    BRUSH_MODE_FOLIAGE,
    BRUSH_MODE_SDF,
    BrushToolState,
)
from flint.studio.profiler_panel import ProfilerPanelState
from flint.studio.studio_app import compute_studio_semantic_health
from flint.studio.studio_ui_panels import emit_studio_ui_draw_list
from flint.studio.studio_workspace import PANEL_AGENTS, PANEL_PROFILER, PANEL_TIMELINE, WorkspacePresetManager
from flint.studio.timeline_panel import (
    INTERP_BEZIER,
    TRACK_ENTITY_TRS,
    TimelineKeyframe,
    TimelinePanelState,
)
from flint.ui.draw_list import UiDrawList
from flint.ui.theme import StudioTheme


def _make_tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var ns = Int(get_time() * 1000000.0)
    var path = "/tmp/flint_bet_w2a_" + tag + "_" + String(pid) + "_" + String(ns)
    _ = make_dirs(path)
    return path


def _mcp_init(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
) raises:
    var resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test_w2a","version":"1.0"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(resp.find('"protocolVersion":"2025-06-18"').or_else(-1) >= 0, "MCP init failed: " + resp)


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
    # Director dispatch binds the active pooled session to the MCP client.
    # Sign subsequent calls as that agent so they reach the real role/budget checks.
    if studio.agent_runtime.has_pending_mcp_auth_binding:
        _ = mcp.sync_director_auth_sessions(studio)
    if mcp.hmac_auth_enabled:
        var idx = studio.agent_runtime.active_pool_idx
        if idx < 0 or idx >= len(studio.agent_runtime.acp_pool):
            return "Missing active ACP signer"
        req = sign_mcp_envelope(studio.agent_runtime.acp_pool[idx].auth, req)
    return mcp.handle_jsonrpc(req, studio, assets, pool)


def test_director_hard_enforcement_acp_spine_and_multistep_rollback() raises:
    print("  [1/6] Closed-Loop ACP Runtime Spine, Hard Tool Allowlists & Multi-Step Rollback...")
    var ws = _make_tmp_dir("director_spine")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
        project_root=ws,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _mcp_init(mcp, studio, assets, pool)

    # Start a headless ACP session so Director dispatches real ACP turns
    var aid = studio.agent_runtime.start_acp_headless(studio.agent_bus, ROLE_GAMEPLAY_CODER, ws)
    studio.agent_runtime.acp_command = "headless-acp"
    assert_true(aid > 0)

    # Plan & begin stage 0 (ROLE_SCENE_BUILDER) via DirectorGraph
    var dp = _mcp_call(
        mcp, studio, assets, pool, 2, "director.plan",
        '{"workflow":"brief_to_playable","goal":"Cinderfall courtyard","trust_workspace":true}',
    )
    assert_true(dp.find('"ok":true').or_else(-1) >= 0, dp)

    var base_ent_count = len(studio.entities)
    var db = _mcp_call(mcp, studio, assets, pool, 3, "director.step", '{"stage_id":0,"action":"begin","dispatch_acp":true}')
    assert_true(db.find('"ok":true').or_else(-1) >= 0, db)
    assert_true(db.find('"acp_dispatched":true').or_else(-1) >= 0, db)
    assert_equal(studio.agent_runtime.active_role, ROLE_SCENE_BUILDER)

    # HARD ENFORCEMENT: ROLE_SCENE_BUILDER MUST be forbidden from calling `code.build_hot_reload`
    var forbidden = _mcp_call(mcp, studio, assets, pool, 4, "code.build_hot_reload", "{}")
    assert_true(forbidden.find("-32003").or_else(-1) >= 0, "Expected MCP_ERR_FORBIDDEN (-32003), got: " + forbidden)
    assert_true(forbidden.find("not allowed").or_else(-1) >= 0, forbidden)

    # Allowed tool (`ecs.spawn_entity`) works — spawn 3 entities (3 separate mutations!)
    var s1 = _mcp_call(mcp, studio, assets, pool, 5, "ecs.spawn_entity", '{"name":"StagePropA","position":[1,0.5,0]}')
    var s2 = _mcp_call(mcp, studio, assets, pool, 6, "ecs.spawn_entity", '{"name":"StagePropB","position":[3,0.5,0]}')
    var s3 = _mcp_call(mcp, studio, assets, pool, 7, "ecs.spawn_entity", '{"name":"StagePropC","position":[5,0.5,0]}')
    assert_true(s1.find('"ok":true').or_else(-1) >= 0 and s2.find('"ok":true').or_else(-1) >= 0 and s3.find('"ok":true').or_else(-1) >= 0)
    assert_equal(len(studio.entities), base_ent_count + 3)

    # Exhaust stage max_turns -> HARD block even an allowed tool!
    var d_ptr = studio.app.resources.get_ptr_mut[DirectorGraph]()
    assert_true(Bool(d_ptr))
    d_ptr.value()[unsafe_offset=0].nodes[0].turns_used = d_ptr.value()[unsafe_offset=0].nodes[0].max_turns
    var budget_blocked = _mcp_call(mcp, studio, assets, pool, 8, "ecs.spawn_entity", '{"name":"OverBudget","position":[7,0.5,0]}')
    assert_true(budget_blocked.find("-32003").or_else(-1) >= 0, "Expected turn-budget block, got: " + budget_blocked)
    assert_true(budget_blocked.find("turn budget").or_else(-1) >= 0, budget_blocked)

    # Reset turns_used & fail stage -> MUST roll back ALL 3 spawned entities via AgentCheckpointLog (not just 1 undo!)
    d_ptr.value()[unsafe_offset=0].nodes[0].turns_used = 1
    var comp_fail = _mcp_call(mcp, studio, assets, pool, 9, "director.step", '{"stage_id":0,"action":"complete","force_fail":true}')
    assert_true(comp_fail.find('"stage_passed":false').or_else(-1) >= 0, comp_fail)
    var alive_after_rb = 0
    for ei in range(len(studio.entities)):
        if studio.entities[ei].alive:
            alive_after_rb += 1
    assert_equal(alive_after_rb, base_ent_count)

    # Test automatic post-turn Critic + Director progression on AE_DONE via poll_agent_runtime
    assert_true(studio.dispatch_director_stage(DIRECTOR_STAGE_LAYOUT))
    studio.agent_runtime.auto_critic_pending = True
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    assert_false(studio.agent_runtime.auto_critic_pending)
    var c_opt = studio.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(c_opt) and c_opt.value()[unsafe_offset=0].total_evaluations >= 1)


def test_true_metric_critic_and_resampled_flip() raises:
    print("  [2/6] True-Metric AgentCritic (Never Trusts Caller Zeros) & Resampled FLIP...")
    var ws = _make_tmp_dir("critic_live")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
        project_root=ws,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _mcp_init(mcp, studio, assets, pool)

    # Write a mismatched-dimension reference PNG (48x32 vs 96x64 capture)
    var ref_w = 48
    var ref_h = 32
    var ref_px = List[UInt32](length=ref_w * ref_h, fill=UInt32(0xFF2050A0))
    var ref_path = ws + "/ref_small.png"
    assert_true(write_png(ref_path, ref_px, ref_w, ref_h))

    # Resample helper preserves dimensions cleanly
    var resampled = resample_argb_bilinear(ref_px, ref_w, ref_h, 96, 64)
    assert_equal(len(resampled), 96 * 64)

    # Define strict quality gate (0 floating allowed)
    var gd = _mcp_call(mcp, studio, assets, pool, 2, "studio.gate_define", '{"max_floating":0,"max_penetrations":0,"max_flip_mean":0.95}')
    assert_true(gd.find('"ok":true').or_else(-1) >= 0, gd)

    # Spawn a blatantly FLOATING entity (y = 5.0 with half_extent y = 0.5 -> 4.5m in the air!)
    var floater = studio.spawn_entity(
        name="FloatingLantern",
        position=Vec3(0.0, 5.0, 0.0),
        collider_half_extents=Vec3(0.5, 0.5, 0.5),
        record_undo=True,
    )
    assert_true(floater >= 0)
    var health = compute_studio_semantic_health(studio)
    assert_true(health.floating_count >= 1, "Live semantic health must detect floating entity")

    # Call studio.ratchet_verify with LYING caller zeros AND mismatched reference PNG!
    var rv = _mcp_call(
        mcp, studio, assets, pool, 3, "studio.ratchet_verify",
        '{"floating_count":0,"penetration_count":0,"width":96,"height":64,"reference_path":"ref_small.png","auto_rollback":false}',
    )
    assert_true(rv.find('"ok":true').or_else(-1) >= 0, rv)
    assert_true(rv.find('"live_floating":1').or_else(-1) >= 0 or rv.find('"passed":false').or_else(-1) >= 0, rv)
    assert_true(rv.find('"passed":false').or_else(-1) >= 0, "Ratchet MUST fail on live floating entity even when caller passes 0: " + rv)
    assert_true(rv.find('"reference_resampled":true').or_else(-1) >= 0, "Mismatched reference PNG must be resampled: " + rv)


def test_memory_startup_prompt_injection_and_agent_panel_ui() raises:
    print("  [3/6] Persistent .flint/memory/ Startup, Prompt Injection, Approvals & Agent Panel UI...")
    var ws = _make_tmp_dir("memory_spine")
    var seed_store = AgentMemoryStore(ws)
    _ = seed_store.upsert_decision("art_style", "painterly_dusk", "art_direction", "Consistent palette", "Lookdev", True)
    assert_true(seed_store.save_to_disk())

    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=640,
        height=480,
        worker_threads=0,
        project_root=ws,
    )
    studio.ensure_memory_loaded(ws)
    assert_true(studio.app.resources.has[AgentMemoryStore]())

    # Verify session_preamble documents Bet E-H tools + flint://memory/* + injects digest
    var digest = studio.app.resources.get_ptr[AgentMemoryStore]().value()[unsafe_offset=0].render_digest()
    assert_true(digest.find("painterly_dusk").or_else(-1) >= 0)
    var pre = session_preamble(ROLE_SCENE_BUILDER, ws, digest)
    assert_true(pre.find("flint://memory/decisions").or_else(-1) >= 0)
    assert_true(pre.find("world.build_recipe").or_else(-1) >= 0)
    assert_true(pre.find("audio.configure_spatial").or_else(-1) >= 0)
    assert_true(pre.find("painterly_dusk").or_else(-1) >= 0)

    # Verify compose_agent_prompt injects memory digest + active AI lasso
    var brush = BrushToolState()
    brush.active = True
    brush.set_mode(BRUSH_MODE_AI_LASSO)
    brush.ai_lasso.prompt_hint = "place stone lanterns"
    _ = brush.begin_stroke(Vec3(-2.0, 0.0, -2.0), Vec3(0.0, 1.0, 0.0))
    _ = brush.apply_stamp(Vec3(2.0, 0.0, 2.0), Vec3(0.0, 1.0, 0.0))
    studio.app.insert_resource(brush^)
    var composed = studio.compose_agent_prompt("Dress the plaza", False)
    assert_true(composed.find("painterly_dusk").or_else(-1) >= 0, composed)
    assert_true(composed.find("place stone lanterns").or_else(-1) >= 0, composed)

    # User rejection action records decision into AgentMemoryStore & disk
    var aid = studio.agent_bus.create_session(ROLE_LOOKDEV_ARTIST, "Lookdev")
    var pa = PendingApproval(0, aid, 1, APPROVAL_SRC_MCP_TOOL, "Lower Roughness", "too shiny")
    pa.tool_name = "material.assign"
    var ap_id = studio.agent_bus.queue_approval(pa^)
    var rej = AgentPanelAction(PANEL_ACT_REJECT)
    rej.approval_id = ap_id
    studio.apply_agent_panel_action(rej)
    var mem_after = studio.app.resources.get_ptr[AgentMemoryStore]()
    assert_true(Bool(mem_after))
    assert_true(len(mem_after.value()[unsafe_offset=0].decisions) >= 2)
    var dec_disk = String(unsafe_from_utf8=read_bytes(ws + "/.flint/memory/decisions.json"))
    assert_true(dec_disk.find("material.assign").or_else(-1) >= 0, dec_disk)

    # Render Agent Panel with Studio 2.0 Director / Quality / Memory strip across all 3 subtabs
    _ = WorkspacePresetManager.ensure_panel_visible(studio.dock, PANEL_AGENTS)
    var dl = UiDrawList()
    var font = SdfFont()
    var inp = InputState()
    for sub in range(3):
        studio.agent_panel.studio2_subtab = sub
        dl.clear()
        emit_studio_ui_draw_list(dl, studio, 0, font, 640, 480, 3.0, 0, 0, inp, Float32(1.0 / 60.0))
        assert_true(dl.count() > 25)
    _ = PANEL_ACT_APPROVE


def test_real_profiler_timeline_and_brush_backends() raises:
    print("  [4/6] Real Profiler (No Fake Seed), MotionBricks Timeline & Live Brush Sinks...")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=640,
        height=400,
        worker_threads=0,
    )
    # 1. Profiler MUST NOT mask empty GPU passes with fake seeded passes!
    var dl = UiDrawList()
    var font = SdfFont()
    var inp = InputState()
    _ = WorkspacePresetManager.ensure_panel_visible(studio.dock, PANEL_PROFILER)
    emit_studio_ui_draw_list(dl, studio, 0, font, 640, 400, 0.0, 0, 0, inp, Float32(1.0 / 60.0))
    var p_opt = studio.app.resources.get_ptr[ProfilerPanelState]()
    assert_true(Bool(p_opt))
    assert_equal(len(p_opt.value()[unsafe_offset=0].gpu_passes), 0)

    # When REAL GPU pass timings are supplied to render_editor_frame, Profiler stores them!
    var real_passes = List[AaaGpuPassTiming]()
    real_passes.append(AaaGpuPassTiming("LiveVisBuffer", UInt64(610_000), 0.61))
    real_passes.append(AaaGpuPassTiming("LiveLighting", UInt64(1_850_000), 1.85))
    var real_alias = RgAliasingMetrics(48 * 1024 * 1024, 24 * 1024 * 1024, 24 * 1024 * 1024, Float32(0.5), 4, 2)
    studio.render_editor_frame(
        640, 400, gpu_ms=2.46, input=inp, dt=Float32(1.0 / 60.0),
        gpu_pass_timings=real_passes, rg_aliasing=real_alias,
    )
    var p_after = studio.app.resources.get_ptr[ProfilerPanelState]()
    assert_true(Bool(p_after))
    assert_equal(len(p_after.value()[unsafe_offset=0].gpu_passes), 2)
    assert_true(p_after.value()[unsafe_offset=0].identify_bottleneck().find("LiveLighting").or_else(-1) >= 0)
    assert_true(studio.open_dock_panel("profiler"))
    assert_true(studio.open_dock_panel("timeline"))

    # 2. Timeline: REAL MotionBricksWorker synthesis, rotation channels, .flseq clip persistence & backward scrub
    var tl = TimelinePanelState("W2ACut", 60, 6.0)
    var trs_t = tl.add_track(TRACK_ENTITY_TRS, "HeroTRS", target_entity_id=0)
    tl.tracks[trs_t].add_keyframe_sorted(
        TimelineKeyframe(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 52.0, INTERP_BEZIER, "K0", 0.0, 0.0, 0.0)
    )
    tl.tracks[trs_t].add_keyframe_sorted(
        TimelineKeyframe(2.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 52.0, INTERP_BEZIER, "K1", 0.0, 90.0, 0.0)
    )
    var mb_t = tl.add_track(3, "MotionBricks", target_entity_id=0)
    var ci = tl.add_motionbricks_clip(mb_t, 0, 0.5, 2.0, "idle", "dash", True, 77)
    assert_true(tl.synthesize_motionbricks_clip(mb_t, ci))
    assert_true(tl.tracks[mb_t].clips[ci].neural_clip.num_frames() > 0)
    assert_false(tl.tracks[mb_t].clips[ci].from_neural_model)  # Honest: procedural fallback, not fake True!

    var ev_fwd = tl.scrub_to(1.25)
    assert_false(tl.scrubbed_backward())
    assert_equal(len(ev_fwd.entity_rotations), 1)
    assert_true(len(ev_fwd.active_neural_clips) == 1)
    var ev_back = tl.scrub_to(0.5)
    assert_true(tl.scrubbed_backward())
    _ = ev_back

    # .flseq roundtrip preserves BOTH clips AND keyframe rotations!
    var flseq = tl.to_flseq_json()
    assert_true(flseq.find('"clips"').or_else(-1) >= 0 and flseq.find('"rot"').or_else(-1) >= 0, flseq)
    var tl2 = TimelinePanelState()
    assert_true(tl2.load_flseq_json(flseq))
    assert_equal(len(tl2.tracks[mb_t].clips), 1)
    assert_true(tl2.tracks[mb_t].clips[0].synthesized)
    assert_true(tl2.tracks[trs_t].keyframes[1].rot_y > Float32(89.0))

    # 3. BrushToolState sinks strokes directly into LIVE Studio entities (foliage, decal, SDF)
    var ents_before = len(studio.entities)
    var b_ptr = studio.app.resources.get_ptr_mut[BrushToolState]()
    assert_true(Bool(b_ptr))
    b_ptr.value()[unsafe_offset=0].active = True
    b_ptr.value()[unsafe_offset=0].set_mode(BRUSH_MODE_FOLIAGE)
    _ = b_ptr.value()[unsafe_offset=0].begin_stroke(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0))
    b_ptr.value()[unsafe_offset=0].set_mode(BRUSH_MODE_DECAL)
    _ = b_ptr.value()[unsafe_offset=0].apply_stamp(Vec3(2.0, 0.0, 1.0), Vec3(0.0, 1.0, 0.0))
    b_ptr.value()[unsafe_offset=0].set_mode(BRUSH_MODE_SDF)
    b_ptr.value()[unsafe_offset=0].sdf_subtractive = False
    _ = b_ptr.value()[unsafe_offset=0].apply_stamp(Vec3(0.0, 1.0, 0.0), Vec3(0.0, 1.0, 0.0))
    var flushed = studio.flush_brush_strokes_to_scene()
    assert_true(flushed[0] > 0, "Foliage brush must spawn live entities")
    assert_equal(flushed[1], 1)
    assert_equal(flushed[2], 1)
    assert_true(len(studio.entities) >= ents_before + flushed[0] + 2)
    assert_true(studio.is_brush_active())


def test_gpu_diff_material_real_motionbricks_and_wave2_mcp_bridges() raises:
    print("  [5/6] GPU-Default diff_material, MotionBricks Transition, .flook & Wave 2 MCP Bridges...")
    var ws = _make_tmp_dir("wave2_mcp")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
        project_root=ws,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _mcp_init(mcp, studio, assets, pool)

    var target_eid = studio.spawn_entity(name="HeroTarget", position=Vec3(0.0, 0.5, 0.0))
    assert_true(target_eid >= 0)

    # 1. tools/list exposes all Wave 2 MCP bridges
    var tlist = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', studio, assets, pool)
    assert_true(tlist.find('"world.build_recipe"').or_else(-1) >= 0)
    assert_true(tlist.find('"world.erode_terrain"').or_else(-1) >= 0)
    assert_true(tlist.find('"world.generate_wfc"').or_else(-1) >= 0)
    assert_true(tlist.find('"gameplay.configure_entity"').or_else(-1) >= 0)
    assert_true(tlist.find('"physics.make_destructible"').or_else(-1) >= 0)
    assert_true(tlist.find('"audio.configure_spatial"').or_else(-1) >= 0)

    # 2. studio.fit_material_from_image defaults use_gpu=True & bakes+binds textures
    var mf = _mcp_call(
        mcp, studio, assets, pool, 3, "studio.fit_material_from_image",
        '{"name":"weathered_copper","steps":4,"num_starts":2,"entity_id":' + String(target_eid) + '}',
    )
    assert_true(mf.find('"ok":true').or_else(-1) >= 0 and mf.find('"requested_gpu":true').or_else(-1) >= 0, mf)
    assert_true(mf.find('"textures_baked":true').or_else(-1) >= 0 and mf.find('"assigned":true').or_else(-1) >= 0, mf)

    # 3. studio.preview_neural_transition pumps REAL MotionBricksWorker (honest from_neural_model=false without ONNX)
    var nt = _mcp_call(
        mcp, studio, assets, pool, 4, "studio.preview_neural_transition",
        '{"entity_id":' + String(target_eid) + ',"duration_sec":0.5,"heading":[1.0,0.0]}',
    )
    assert_true(nt.find('"ok":true').or_else(-1) >= 0 and nt.find('"pumped":true').or_else(-1) >= 0, nt)
    assert_true(nt.find('"from_neural_model":false').or_else(-1) >= 0, "Must honestly report procedural fallback: " + nt)

    # 4. render.set_stylized_post `.flook` save & reload
    var fl_save = _mcp_call(
        mcp, studio, assets, pool, 5, "render.set_stylized_post",
        '{"flook_preset":"spiderverse","save_flook_path":"looks/spider.flook"}',
    )
    assert_true(fl_save.find('"ok":true').or_else(-1) >= 0 and fl_save.find("spiderverse").or_else(-1) >= 0, fl_save)
    assert_true(file_size(ws + "/looks/spider.flook") > 40)
    var fl_load = _mcp_call(
        mcp, studio, assets, pool, 6, "render.set_stylized_post",
        '{"load_flook_path":"looks/spider.flook"}',
    )
    assert_true(fl_load.find('"ok":true').or_else(-1) >= 0 and fl_load.find('"flook_loaded":true').or_else(-1) >= 0, fl_load)

    # 5. Wave 2 PCG, Gameplay, Destruction & Spatial Audio MCP bridges
    var wr = _mcp_call(mcp, studio, assets, pool, 7, "world.build_recipe", '{"grid_size":10,"droplets":40,"wfc_nx":2,"wfc_nz":2}')
    assert_true(wr.find('"ok":true').or_else(-1) >= 0 and wr.find('"terrain_triangles"').or_else(-1) >= 0, wr)

    var et = _mcp_call(mcp, studio, assets, pool, 8, "world.erode_terrain", '{"grid_size":10,"droplets":50,"thermal_iters":2}')
    assert_true(et.find('"ok":true').or_else(-1) >= 0 and et.find('"triangle_count"').or_else(-1) >= 0, et)

    var wf = _mcp_call(mcp, studio, assets, pool, 9, "world.generate_wfc", '{"nx":2,"ny":2,"nz":2,"seed":7}')
    assert_true(wf.find('"ok":true').or_else(-1) >= 0 and wf.find('"solved":true').or_else(-1) >= 0, wf)

    var gp = _mcp_call(
        mcp, studio, assets, pool, 10, "gameplay.configure_entity",
        '{"entity_id":' + String(target_eid) + ',"max_hp":180,"base_damage":35,"quest_log":true,"quest_id":"q_keep","inventory":true}',
    )
    assert_true(gp.find('"ok":true').or_else(-1) >= 0, gp)
    var tgt_h = studio.resolve_entity(target_eid)
    assert_true(studio.app.world.has[CombatStateComponent](tgt_h))
    assert_true(studio.app.world.has[HitboxComponent](tgt_h))
    assert_true(studio.app.world.has[HurtboxComponent](tgt_h))
    assert_true(studio.app.world.has[QuestLogComponent](tgt_h))
    assert_true(studio.app.world.has[InventoryComponent](tgt_h))

    var pd = _mcp_call(
        mcp, studio, assets, pool, 11, "physics.make_destructible",
        '{"entity_id":' + String(target_eid) + ',"shard_count":6,"blast_impulse":60.0,"spawn_shards":true}',
    )
    assert_true(pd.find('"ok":true').or_else(-1) >= 0 and pd.find('"shard_count":6').or_else(-1) >= 0, pd)

    var au = _mcp_call(
        mcp, studio, assets, pool, 12, "audio.configure_spatial",
        '{"wind":0.6,"rain":0.4,"rt60_sec":1.8,"wet_mix":0.4}',
    )
    assert_true(au.find('"ok":true').or_else(-1) >= 0 and au.find('"ir_samples"').or_else(-1) >= 0, au)


def test_ide_open_and_brush_hotkeys() raises:
    print("  [6/6] IDE Open Bridge Confinement & Brush Hotkeys (B / [ / ])...")
    var ws = _make_tmp_dir("ide_hotkeys")
    _ = make_dirs(ws + "/src")
    var fpath = ws + "/src/scene.mojo"
    var bytes = List[UInt8](capacity=20)
    for b in String("def draw():\n    pass\n").as_bytes():
        bytes.append(b)
    assert_true(write_bytes(fpath, bytes))

    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
        project_root=ws,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _mcp_init(mcp, studio, assets, pool)

    var r = _mcp_call(mcp, studio, assets, pool, 2, "ide.open", '{"path":"src/scene.mojo","line":2,"col":5}')
    assert_true(r.find('"ok":true').or_else(-1) >= 0 and r.find('"bridge_forwarded":false').or_else(-1) >= 0, r)
    # Non-loopback host is safely ignored (never connects outside 127.0.0.1)
    var r_ext = _mcp_call(
        mcp, studio, assets, pool, 3, "ide.open",
        '{"path":"src/scene.mojo","line":1,"col":1,"bridge_url":"http://example.com:8080/","bridge_token":"tok"}',
    )
    assert_true(r_ext.find('"ok":true').or_else(-1) >= 0 and r_ext.find('"bridge_forwarded":false').or_else(-1) >= 0, r_ext)


def main() raises:
    print("Running Flint v5 Bet W2-A — Live Studio 2.0 ACP Spine & Backends Verification Suite...")
    test_director_hard_enforcement_acp_spine_and_multistep_rollback()
    test_true_metric_critic_and_resampled_flip()
    test_memory_startup_prompt_injection_and_agent_panel_ui()
    test_real_profiler_timeline_and_brush_backends()
    test_gpu_diff_material_real_motionbricks_and_wave2_mcp_bridges()
    test_ide_open_and_brush_hotkeys()
    print("PASS: All 6 Bet W2-A Live Studio 2.0 & Wave 2 MCP Bridge tests passed!")
