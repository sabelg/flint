"""End-to-End Deterministic Visual Agent Theatre & Gallery Suite (`tests/test_studio_agent_theatre.mojo`).

Tests the fully wired `FlintStudioState` Phase 3 cutover end-to-end (pure Mojo 1.2, Tier-0 headless):
  1. Headless ACP (`start_acp_headless()` + `feed_bytes()`) + `ingest_mcp_events()` populating
     `agent_bus` + `agent_panel`, 3D Theatre non-zero `DebugLineBatch` & `UiDrawList` overlays
     when active and exact `0` overlays when idle.
  2. Approval gate (`APPROVAL_EDITS` / `APPROVAL_STEP`): mutating MCP call queues `PendingApproval`
     + 3D ghost; panel Reject resolves cleanly and in-viewport `TheatrePillHit` (`HIT_KIND_APPROVE`)
     click commits the transform and clears the queue.
  3. Follow-Agent Camera smooth convergence + automatic yield on user camera orbit + resume.
  4. Non-destructive Time-Travel scrub (`step 0` -> exact `post_hash`, `[Live]` -> live hash)
     AND 1-click Revert Step & Revert Turn restoring exact `studio.state_hash()`.
  5. Agent file proposal in `CodeDrawer` -> Accept hunk patches source + mock compiler output
     populates `code_drawer.problems` (`ProblemStore`).
  6. All 6 `configure_gallery_shot(0..5)` render deterministically under `UI_ANIM_INSTANT`
     (two renders produce identical prim counts and bit-identical pixel hashes).
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import fnv64
from flint.devtools.acp_client import ACP_READY
from flint.devtools.job_runner import JOB_KIND_BUILD_SO
from flint.devtools.mcp_v2 import MCP_GATE_AUTO, McpServerV2
from flint.devtools.problems import DIAG_SRC_BUILD
from flint.platform.input import InputState
from flint.render.font import SdfFont
from flint.render.render_world import (
    DebugLineBatch,
    RENDER_TIER_0_HEADLESS_SIMD,
    ScalableRenderer,
)
from flint.studio import (
    AGENT_SOURCE_ENV,
    AGENT_SOURCE_NONE,
    AGENT_SOURCE_OFF,
    AGENT_SOURCE_PATH,
    AGENT_SOURCE_TOML,
    AgentChoice,
    agent_command_from_toml,
    find_on_path,
    is_executable,
    known_agents,
    resolve_agent,
    resolve_agent_from_env,
    role_brief,
    session_preamble,
)
from flint.studio.agent_bridge import BridgedMcpEvent
from flint.studio.agent_bus import (
    APPROVAL_EDITS,
    APPROVAL_SRC_MCP_TOOL,
    APPROVAL_STEP,
    AgentGhostPreview,
    GHOST_TRANSFORM,
    PendingApproval,
    ROLE_GAMEPLAY_CODER,
    ROLE_SCENE_BUILDER,
    STEP_REVERTED,
)
from flint.studio.agent_panel import (
    AgentPanelAction,
    PANEL_ACT_CANCEL_TURN,
    PANEL_ACT_CLEAR_QUEUED_PROMPTS,
    PANEL_ACT_QUEUE_PROMPT,
    PANEL_ACT_REJECT,
    PANEL_ACT_REMOVE_QUEUED_PROMPT,
    PANEL_ACT_REVERT_STEP,
    PANEL_ACT_REVERT_TURN,
    PANEL_ACT_RUN_PROMPT,
    PANEL_ACT_STEER,
    PANEL_ACT_TIME_TRAVEL_EXIT,
    PANEL_ACT_TIME_TRAVEL_SCRUB,
    PANEL_ACT_TOGGLE_FOLLOW_CAMERA,
)
from flint.studio.agent_theatre_3d import (
    HIT_KIND_APPROVE,
    emit_agent_viewport_3d_overlays,
)
from flint.studio.code_drawer import CODE_MODE_DIFF_UNIFIED
from flint.studio.studio_app import (
    FlintStudioState,
    MAX_UNDO_STACK,
    populate_default_studio_scene,
)
from flint.studio.viewport_hud import WORKSPACE_AGENT_STUDIO
from flint.ui.animator import UI_ANIM_INSTANT
from flint.ui.draw_list import (
    PRIM_ARC,
    UI_FLAG_DASHED_FLOW,
    UI_FLAG_GLASS_SCRIM,
    UiDrawList,
)


def _str_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def _hash_pixels(pixels: List[UInt32]) -> UInt64:
    var raw = List[UInt8](capacity=len(pixels) * 4)
    for i in range(len(pixels)):
        var p = pixels[i]
        raw.append(UInt8(p & UInt32(0xFF)))
        raw.append(UInt8((p >> 8) & UInt32(0xFF)))
        raw.append(UInt8((p >> 16) & UInt32(0xFF)))
        raw.append(UInt8((p >> 24) & UInt32(0xFF)))
    return fnv64(raw)


def _make_headless_studio(w: Int = 1280, h: Int = 720) -> FlintStudioState:
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=w,
        height=h,
        worker_threads=0,
    )
    populate_default_studio_scene(studio)
    studio.set_anim_mode(UI_ANIM_INSTANT)
    return studio^


# ---------------------------------------------------------------------------
# 1. Headless ACP + ingest_mcp_events + Idle/Active 3D & HUD Overlays
# ---------------------------------------------------------------------------

def test_e2e_acp_mcp_ingest_and_overlays() raises:
    print("  [1/6] Headless ACP + ingest_mcp_events + 3D/HUD Theatre overlays...")
    var studio = _make_headless_studio(1280, 720)
    _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, 1280.0, 720.0)

    # Idle invariant: zero active visuals -> zero 3D overlay segments & zero theatre hit rects
    assert_false(studio.agent_bus.has_active_visuals())
    var idle_lines = DebugLineBatch()
    _ = emit_agent_viewport_3d_overlays(studio.agent_bus, idle_lines, Float32(0.0))
    assert_equal(idle_lines.segment_count(), 0)
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))
    assert_equal(len(studio._last_theatre_hits), 0)

    # Start headless ACP session, complete initialize + session/new, stream thought/plan/tool
    var aid = studio.agent_runtime.start_acp_headless(
        studio.agent_bus, ROLE_GAMEPLAY_CODER, ".", 0.0
    )
    assert_true(aid > 0)
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"studio-e2e-1"}}\n')
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    assert_equal(studio.agent_runtime.acp_pool[0].client.state, ACP_READY)

    assert_true(
        studio.agent_runtime.send_prompt(
            studio.agent_bus, aid, "Add torch and inspect hero orb", now_sec=0.5
        )
    )
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes(
            '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"studio-e2e-1","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"Inspecting hero orb placement"}}}}\n'
            + '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"studio-e2e-1","update":{"sessionUpdate":"plan","entries":[{"content":"Spawn key light","status":"in_progress"},{"content":"Tune material","status":"pending"}]}}}\n'
        )
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))

    # Ingest a live MCP tool event targeting a real Studio entity
    var target_eid = studio.spawn_entity("AgentLamp", position=Vec3(0.0, 1.2, 0.0), record_undo=False)
    var evs = List[BridgedMcpEvent]()
    var ev = BridgedMcpEvent(
        seq=1,
        tool_name="entity.set_transform",
        params_json='{"entity_id":' + String(target_eid) + ',"translation":[0.0,1.2,0.0]}',
        result_json='{"ok":true}',
        elapsed_ms=4.5,
        ok=True,
        is_mutating=True,
        blocked_by_gate=False,
        agent_id=aid,
    )
    ev.affected_entities.append(target_eid)
    evs.append(ev^)
    var ingested = studio.ingest_mcp_events(evs^)
    assert_equal(ingested, 1)

    var si = studio.agent_bus.find_session_index(aid)
    assert_true(si >= 0)
    assert_true(len(studio.agent_bus.sessions[si].steps) >= 2)
    assert_true(len(studio.agent_bus.sessions[si].plan_entries) == 2)
    assert_true(studio.agent_bus.has_active_visuals())

    # Active 3D overlay batch + rendered Studio frame must emit non-zero 3D lines & GPU SDF Theatre prims
    var act_lines = DebugLineBatch()
    _ = emit_agent_viewport_3d_overlays(studio.agent_bus, act_lines, Float32(0.5))
    assert_true(act_lines.segment_count() > 0)

    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))
    assert_true(len(studio._last_theatre_hits) > 0)
    var saw_arc = False
    var saw_flow = False
    var saw_glass = False
    for pi in range(studio.ui_ctx.draw_list.count()):
        var hdr = studio.ui_ctx.draw_list.prims[pi].header
        var kind = hdr & UInt32(0xF)
        var flags = hdr >> 16
        if kind == PRIM_ARC:
            saw_arc = True
        if (flags & UI_FLAG_DASHED_FLOW) != 0:
            saw_flow = True
        if (flags & UI_FLAG_GLASS_SCRIM) != 0:
            saw_glass = True
    assert_true(saw_arc and saw_flow and saw_glass)

    studio.agent_runtime.acp_pool[0].client.stop()
    studio.shutdown()


# ---------------------------------------------------------------------------
# 2. Approval Gate (APPROVAL_EDITS / APPROVAL_STEP) + Panel & Viewport Clicks
# ---------------------------------------------------------------------------

def test_e2e_approval_gate_and_viewport_hit() raises:
    print("  [2/6] Approval gate (APPROVAL_STEP/EDITS) + Panel Reject & Viewport Approve...")
    var studio = _make_headless_studio(1280, 720)
    _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, 1280.0, 720.0)

    var eid = studio.spawn_entity("TargetPedestal", position=Vec3(0.0, 1.0, 0.0), record_undo=False)
    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene Builder", APPROVAL_STEP)
    assert_true(studio.agent_bus.should_gate_mcp_tool(aid, "entity.set_transform"))
    studio.agent_bus.set_session_policy(aid, APPROVAL_EDITS)
    assert_true(studio.agent_bus.should_gate_mcp_tool(aid, "ecs.despawn_entity"))
    assert_false(studio.agent_bus.should_gate_mcp_tool(aid, "entity.set_transform"))
    assert_false(studio.agent_bus.should_gate_mcp_tool(aid, "scene.inspect"))
    studio.agent_bus.set_session_policy(aid, APPROVAL_STEP)

    # A. Gated MCP event queues PendingApproval + ghost -> Reject via panel action
    var blocked_evs = List[BridgedMcpEvent]()
    var bev = BridgedMcpEvent(
        seq=10,
        tool_name="entity.set_transform",
        params_json='{"entity_id":' + String(eid) + ',"translation":[2.0,1.5,0.0]}',
        result_json='{"blocked":true}',
        elapsed_ms=1.0,
        ok=False,
        is_mutating=True,
        blocked_by_gate=True,
        agent_id=aid,
    )
    bev.affected_entities.append(eid)
    blocked_evs.append(bev^)
    _ = studio.ingest_mcp_events(blocked_evs^)
    assert_equal(studio.agent_bus.pending_approval_count(), 1)
    var rej_id = studio.agent_bus.pending_approvals[0].approval_id

    var rej_act = AgentPanelAction(PANEL_ACT_REJECT)
    rej_act.agent_id = aid
    rej_act.approval_id = rej_id
    studio.apply_agent_panel_action(rej_act)
    assert_equal(studio.agent_bus.pending_approval_count(), 0)
    # Rejected move must NOT have altered entity translation
    assert_true(abs(studio.entities[eid].translation.x - Float32(0.0)) < Float32(1.0e-4))

    # B. Queue transform approval with 3D ghost -> Approve by clicking in-viewport HIT_KIND_APPROVE
    var new_pos = Vec3(0.8, 1.4, 0.2)
    var sid = studio.agent_bus.begin_mcp_tool_step(
        aid,
        "entity.set_transform",
        "Move TargetPedestal",
        '{"entity_id":' + String(eid) + '}',
        entity_id=eid,
        world_pos=new_pos,
        has_world_pos=True,
        awaiting_approval=True,
        now_sec=1.0,
    )
    var pa = PendingApproval(0, aid, sid, APPROVAL_SRC_MCP_TOOL, "Move TargetPedestal", "Shift pedestal")
    pa.ghost = AgentGhostPreview(
        GHOST_TRANSFORM, aid, sid, eid, "TargetPedestal", new_pos, Quat.identity(), Vec3(0.5, 0.5, 0.5)
    )
    _ = studio.agent_bus.queue_approval(pa^)
    assert_equal(studio.agent_bus.pending_approval_count(), 1)

    # Frame 1: render to populate studio._last_theatre_hits and locate HIT_KIND_APPROVE
    studio.look_at(Vec3(-4.5, 2.8, -5.5), new_pos)
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))
    var found_hit = False
    var hx = Float32(0.0)
    var hy = Float32(0.0)
    for hi in range(len(studio._last_theatre_hits)):
        if studio._last_theatre_hits[hi].kind == HIT_KIND_APPROVE:
            ref h = studio._last_theatre_hits[hi]
            hx = h.x + h.w * Float32(0.5)
            hy = h.y + h.h * Float32(0.5)
            found_hit = True
            break
    assert_true(found_hit)

    # Frame 2: click the exact in-viewport [✓] pill button -> resolves & applies transform!
    var clk = InputState()
    clk.begin_frame()
    clk.move_mouse(hx, hy)
    clk.set_mouse(0, True)
    studio.render_editor_frame(1280, 720, input=clk, dt=Float32(1.0 / 60.0))
    assert_equal(studio.agent_bus.pending_approval_count(), 0)
    assert_true(abs(studio.entities[eid].translation.x - new_pos.x) < Float32(1.0e-3))
    assert_true(abs(studio.entities[eid].translation.y - new_pos.y) < Float32(1.0e-3))

    studio.shutdown()


# ---------------------------------------------------------------------------
# 3. Follow-Agent Camera + Auto-Yield on User Input + Resume
# ---------------------------------------------------------------------------

def test_e2e_follow_agent_camera_and_yield() raises:
    print("  [3/6] Follow-Agent Camera smooth converge + user orbit yield + resume...")
    var studio = _make_headless_studio(640, 360)
    studio.set_anim_mode(0)  # UI_ANIM_NORMAL to verify smooth convergence
    studio.look_at(Vec3(0.0, 3.0, -8.0), Vec3(0.0, 0.5, 0.0))

    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene Builder", APPROVAL_EDITS)
    studio.agent_bus.follow_agent_camera = True
    var far_target = Vec3(10.0, 2.5, -6.0)
    _ = studio.agent_bus.begin_mcp_tool_step(
        aid,
        "ecs.spawn_entity",
        "Spawn Distant Pillar",
        "{}",
        entity_id=99,
        world_pos=far_target,
        has_world_pos=True,
        now_sec=1.0,
    )
    assert_true(studio.agent_bus.should_follow_camera())

    var dist_before = (studio.cam_target - far_target).length()
    for _ in range(30):
        studio.poll_agent_runtime(Float32(1.0 / 60.0))
    var dist_after = (studio.cam_target - far_target).length()
    assert_true(dist_after < dist_before * Float32(0.35))

    # User camera orbit input MUST automatically yield Follow-Agent Camera!
    studio.update_camera(Float32(1.0 / 60.0), orbit_delta_yaw_deg=Float32(18.0))
    assert_false(studio.agent_bus.should_follow_camera())
    var yielded_target = studio.cam_target
    var new_far = Vec3(-14.0, 4.0, 9.0)
    _ = studio.agent_bus.begin_mcp_tool_step(
        aid,
        "ecs.spawn_entity",
        "Spawn Another Pillar",
        "{}",
        entity_id=100,
        world_pos=new_far,
        has_world_pos=True,
        now_sec=2.0,
    )
    for _ in range(10):
        studio.poll_agent_runtime(Float32(1.0 / 60.0))
    # Camera must NOT have been hijacked toward new_far while yielded
    assert_true((studio.cam_target - yielded_target).length() < Float32(1.0e-3))

    # Resume follow camera -> converges toward new_far
    studio.agent_bus.resume_follow_camera()
    assert_true(studio.agent_bus.should_follow_camera())
    var d0 = (studio.cam_target - new_far).length()
    for _ in range(35):
        studio.poll_agent_runtime(Float32(1.0 / 60.0))
    var d1 = (studio.cam_target - new_far).length()
    assert_true(d1 < d0 * Float32(0.35))

    # Toggle off via PANEL_ACT_TOGGLE_FOLLOW_CAMERA
    var tog = AgentPanelAction(PANEL_ACT_TOGGLE_FOLLOW_CAMERA)
    studio.apply_agent_panel_action(tog)
    assert_false(studio.agent_bus.follow_agent_camera)

    studio.shutdown()


# ---------------------------------------------------------------------------
# 4. Non-Destructive Time-Travel Scrub + 1-Click Revert Step & Revert Turn
# ---------------------------------------------------------------------------

def test_e2e_time_travel_and_step_turn_revert() raises:
    print("  [4/6] Non-destructive Time-Travel scrub + 1-click Revert Step & Revert Turn...")
    var studio = _make_headless_studio(640, 360)
    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene Builder", APPROVAL_EDITS)

    var h0 = studio.state_hash()
    var b0 = studio._capture_world_blob()
    var turn_id = studio.agent_bus.begin_turn(aid, "Spawn and elevate statue", b0, h0, now_sec=1.0)

    # Step 1: spawn Statue at (1, 1, 1) -> h1
    var s1 = studio.agent_bus.begin_mcp_tool_step(
        aid, "ecs.spawn_entity", "Spawn Statue", "{}",
        pre_world_lz4=b0, pre_hash=h0, now_sec=1.1,
    )
    var statue_id = studio.spawn_entity("AgentStatue", position=Vec3(1.0, 1.0, 1.0), record_undo=True)
    var h1 = studio.state_hash()
    var b1 = studio._capture_world_blob()
    assert_true(h1 != h0)
    var tx1 = studio.undo_stack[len(studio.undo_stack) - 1].tx_id if len(studio.undo_stack) > 0 else UInt64(1)
    _ = studio.record_agent_step_checkpoint(tx1, Int(aid), Int(turn_id), Int(s1), b0, b1, "Spawn Statue")
    assert_true(studio.agent_bus.complete_mcp_tool_step(
        aid, s1, True, '{"ok":true}', 3.0, tx1,
        entity_id=statue_id, world_pos=Vec3(1.0, 1.0, 1.0), has_world_pos=True,
        post_world_lz4=b1, post_hash=h1,
    ))

    # Step 2: elevate Statue to (1, 5, 1) -> h2
    var s2 = studio.agent_bus.begin_mcp_tool_step(
        aid, "entity.set_transform", "Elevate Statue", "{}",
        entity_id=statue_id, world_pos=Vec3(1.0, 5.0, 1.0), has_world_pos=True,
        pre_world_lz4=b1, pre_hash=h1, now_sec=1.2,
    )
    var upd = studio.entities[statue_id].copy()
    upd.translation = Vec3(1.0, 5.0, 1.0)
    assert_true(studio.commit_node_edit(statue_id, upd^, "Elevate Statue"))
    var h2 = studio.state_hash()
    var b2 = studio._capture_world_blob()
    assert_true(h2 != h1)
    var tx2 = studio.undo_stack[len(studio.undo_stack) - 1].tx_id if len(studio.undo_stack) > 0 else UInt64(2)
    _ = studio.record_agent_step_checkpoint(tx2, Int(aid), Int(turn_id), Int(s2), b1, b2, "Elevate Statue")
    assert_true(studio.agent_bus.complete_mcp_tool_step(
        aid, s2, True, '{"ok":true}', 2.0, tx2,
        entity_id=statue_id, world_pos=Vec3(1.0, 5.0, 1.0), has_world_pos=True,
        post_world_lz4=b2, post_hash=h2,
    ))

    # A. Non-destructive Time-Travel scrub to step index 0 -> exact h1
    var scrub_act = AgentPanelAction(PANEL_ACT_TIME_TRAVEL_SCRUB)
    scrub_act.agent_id = aid
    scrub_act.step_index = 0
    studio.apply_agent_panel_action(scrub_act)
    assert_true(studio.agent_bus.time_travel_active)
    assert_equal(studio.state_hash(), h1)

    # Exit Time-Travel [Live] -> exact h2 restored!
    var exit_act = AgentPanelAction(PANEL_ACT_TIME_TRAVEL_EXIT)
    studio.apply_agent_panel_action(exit_act)
    assert_false(studio.agent_bus.time_travel_active)
    assert_equal(studio.state_hash(), h2)

    # B. 1-click Revert Step (s2) -> exact h1 restored!
    var rev_s2 = AgentPanelAction(PANEL_ACT_REVERT_STEP)
    rev_s2.agent_id = aid
    rev_s2.step_id = s2
    studio.apply_agent_panel_action(rev_s2)
    assert_equal(studio.state_hash(), h1)
    var si = studio.agent_bus.find_session_index(aid)
    assert_equal(studio.agent_bus.sessions[si].steps[1].status, STEP_REVERTED)

    # C. 1-click Revert Turn -> exact pre-turn h0 restored!
    var rev_turn = AgentPanelAction(PANEL_ACT_REVERT_TURN)
    rev_turn.agent_id = aid
    rev_turn.turn_id = turn_id
    studio.apply_agent_panel_action(rev_turn)
    assert_equal(studio.state_hash(), h0)
    assert_equal(studio.agent_bus.sessions[si].steps[0].status, STEP_REVERTED)

    studio.shutdown()


# ---------------------------------------------------------------------------
# 5. Agent File Proposal in CodeDrawer + Compiler Diagnostics -> ProblemStore
# ---------------------------------------------------------------------------

def test_e2e_code_drawer_proposal_and_problems() raises:
    print("  [5/6] Agent file proposal in CodeDrawer + compiler diagnostics -> ProblemStore...")
    var studio = _make_headless_studio(1280, 720)
    var old_code = String("def dash_speed() -> Float32:\n    return 6.0\n\ndef gravity() -> Float32:\n    return -9.8\n")
    var new_code = String("def dash_speed() -> Float32:\n    return 11.5\n\ndef gravity() -> Float32:\n    return -14.0\n")

    var tab_idx = studio.code_drawer.show_agent_proposal(
        "src/hero_controller.mojo", old_code, new_code, "Boost dash & crisp gravity"
    )
    assert_true(tab_idx >= 0)
    studio.code_drawer.view_mode = CODE_MODE_DIFF_UNIFIED
    assert_equal(studio.code_drawer.tabs[tab_idx].diff_doc.hunk_count(), 2)

    # Accept hunk 0 & reject hunk 1 -> CodeDrawer commits patched source into tab.text
    assert_true(studio.code_drawer.apply_hunk_decision(0, True))
    assert_true(studio.code_drawer.apply_hunk_decision(1, False))
    assert_true(studio.code_drawer.tabs[tab_idx].dirty)
    assert_false(studio.code_drawer.tabs[tab_idx].has_proposal)
    var patched = studio.code_drawer.tabs[tab_idx].text
    assert_true(patched.find("11.5").or_else(-1) >= 0)
    assert_true(patched.find("-9.8").or_else(-1) >= 0)
    assert_true(patched.find("-14.0").or_else(-1) < 0)

    # Mock compiler build output -> ProblemStore populated inside Studio's CodeDrawer
    var jid = studio.agent_runtime.jobs.add_mock_job(JOB_KIND_BUILD_SO, "Build gameplay.so", ".")
    var jidx = studio.agent_runtime.jobs.find_index(jid)
    assert_true(jidx >= 0)
    var mock_err = String(
        "src/hero_controller.mojo:12:5: error: cannot implicitly convert 'Float64' to 'Float32'\n"
        + "src/hero_controller.mojo:19:9: warning: unused local variable 'prev_y'\n"
    )
    studio.agent_runtime.jobs.jobs[jidx].feed_mock_output(mock_err, finish_exit_code=1, now_sec=1.0)
    var parsed = studio.agent_runtime.jobs.jobs[jidx].diagnostics.copy()
    assert_equal(len(parsed), 2)
    studio.code_drawer.problems.replace_source(DIAG_SRC_BUILD, parsed)
    assert_equal(studio.code_drawer.problems.error_count(), 1)
    assert_equal(studio.code_drawer.problems.warning_count(), 1)

    studio.shutdown()


# ---------------------------------------------------------------------------
# 6. All 6 configure_gallery_shot(0..5) Deterministic Under UI_ANIM_INSTANT
# ---------------------------------------------------------------------------

def test_e2e_all_6_gallery_shots_deterministic() raises:
    print("  [6/6] All 6 configure_gallery_shot(0..5) deterministic under UI_ANIM_INSTANT...")
    var studio = _make_headless_studio(640, 360)
    var shot_hashes = List[UInt64](capacity=6)

    for shot_idx in range(6):
        # Pass A: configure + 1 warm-up frame (populates retain-cached FlexTree & glyph atlas) + steady-state capture
        studio.configure_gallery_shot(shot_idx, 640, 360)
        studio.render_editor_frame(640, 360, dt=Float32(1.0 / 60.0))
        studio.render_editor_frame(640, 360, dt=Float32(1.0 / 60.0))
        var cnt_a = studio.ui_ctx.draw_list.count()
        var ren_a = studio.app.resources.get_ptr[ScalableRenderer]()
        assert_true(Bool(ren_a))
        var px_a = ren_a.value()[unsafe_offset=0].readback_pixels()
        var hash_a = _hash_pixels(px_a)

        # Pass B: re-configure + identical 2 frames -> MUST match exact prim count & pixel hash!
        studio.configure_gallery_shot(shot_idx, 640, 360)
        studio.render_editor_frame(640, 360, dt=Float32(1.0 / 60.0))
        studio.render_editor_frame(640, 360, dt=Float32(1.0 / 60.0))
        var cnt_b = studio.ui_ctx.draw_list.count()
        var px_b = studio.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0].readback_pixels()
        var hash_b = _hash_pixels(px_b)

        assert_true(cnt_a > 20)
        assert_equal(cnt_a, cnt_b)
        assert_equal(hash_a, hash_b)
        shot_hashes.append(hash_a)

    # Verify shots are genuinely distinct (Edit vs Palette vs AgentTheatre vs CodeSplit vs PIE vs PlayHUD)
    assert_true(shot_hashes[0] != shot_hashes[1])
    assert_true(shot_hashes[0] != shot_hashes[2])
    assert_true(shot_hashes[0] != shot_hashes[3])
    assert_true(shot_hashes[0] != shot_hashes[4])
    assert_true(shot_hashes[0] != shot_hashes[5])
    assert_true(shot_hashes[2] != shot_hashes[3])

    studio.shutdown()


def _joined_log(lines: List[String]) -> String:
    var out = String()
    for i in range(len(lines)):
        out += lines[i] + "\n"
    return out^


def _bring_studio_acp_ready(mut studio: FlintStudioState, role: UInt8 = ROLE_SCENE_BUILDER) -> UInt32:
    studio.agent_runtime.configure_agent(
        AgentChoice("mock-acp", "MockAgent", AGENT_SOURCE_ENV),
        ".",
        "",
        "flint-studio",
    )
    var aid = studio.agent_runtime.start_acp_headless(studio.agent_bus, role, ".", 0.0)
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"sess-m2-e2e"}}\n')
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    _ = studio.agent_runtime.acp_pool[0].client.take_outbound_log()
    return aid


# ---------------------------------------------------------------------------
# 7. flint.studio Re-exports of flint.studio.agent_launch (F9)
# ---------------------------------------------------------------------------

def test_e2e_studio_reexports_agent_launch() raises:
    print("  [7/10] flint.studio re-exports all 14 agent_launch symbols...")
    assert_equal(AGENT_SOURCE_NONE, 0)
    assert_equal(AGENT_SOURCE_ENV, 1)
    assert_equal(AGENT_SOURCE_TOML, 2)
    assert_equal(AGENT_SOURCE_PATH, 3)
    assert_equal(AGENT_SOURCE_OFF, 4)

    var c = AgentChoice("mock-acp", "Mock", AGENT_SOURCE_ENV)
    assert_true(c.found())
    assert_true(c.describe().find("Mock").or_else(-1) >= 0)
    assert_equal(agent_command_from_toml('[agent]\ncommand = "codex-acp"\n'), "codex-acp")
    assert_true(len(known_agents()) >= 3)
    assert_equal(find_on_path("definitely-missing-agent-xyz", "/nonexistent"), "")
    assert_false(is_executable("/nonexistent/definitely-missing-agent-xyz"))

    var off_c = resolve_agent("/nonexistent/project", "off", "/nonexistent")
    assert_equal(off_c.source, AGENT_SOURCE_OFF)
    assert_false(off_c.found())
    var env_c = resolve_agent_from_env("/nonexistent/project")
    assert_true(env_c.source >= AGENT_SOURCE_NONE and env_c.source <= AGENT_SOURCE_OFF)
    var none_c = resolve_agent("/nonexistent/project", "", "/nonexistent")
    assert_equal(none_c.source, AGENT_SOURCE_NONE)

    assert_true(role_brief(ROLE_SCENE_BUILDER) != role_brief(ROLE_GAMEPLAY_CODER))
    assert_true(session_preamble(ROLE_GAMEPLAY_CODER, ".").find("TweakPanel").or_else(-1) >= 0)


# ---------------------------------------------------------------------------
# 8. user_edits_since (incl. user undo/redo of agent edits) & compose_agent_prompt (F8)
# ---------------------------------------------------------------------------

def test_e2e_user_edits_since_and_compose_prompt() raises:
    print("  [8/10] user_edits_since (user undo/redo of agent edits) & compose_agent_prompt...")
    var studio = _make_headless_studio(1280, 720)
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)

    assert_equal(len(studio.user_edits_since(UInt64(0))), 0)
    assert_equal(studio.compose_agent_prompt("Base", False), "Base")

    # User spawns UserLamp with mark before the edit
    var mark_user = studio._next_tx_id
    _ = studio.spawn_entity("UserLamp", position=Vec3(1.0, 0.5, 0.0), record_undo=True)
    var user_edits = studio.user_edits_since(mark_user)
    assert_equal(len(user_edits), 1)
    assert_true(user_edits[0].find("UserLamp").or_else(-1) >= 0, user_edits[0])

    # Agent performs spawn + transform + despawn via MCP -> NOT reported as user edits
    var mark_after_user = studio._next_tx_id
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ecs.spawn_entity","arguments":{"name":"AgentPillar","position":[2,0,0]}}}',
        studio, assets, pool,
    )
    var pillar_id = -1
    for i in range(len(studio.entities)):
        if studio.entities[i].alive and studio.entities[i].name == "AgentPillar":
            pillar_id = i
            break
    assert_true(pillar_id >= 0)
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"entity.set_transform","arguments":{"entity_id":' + String(pillar_id) + ',"position":[2,3,0]}}}',
        studio, assets, pool,
    )
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ecs.despawn_entity","arguments":{"entity_id":' + String(pillar_id) + '}}}',
        studio, assets, pool,
    )
    assert_equal(len(studio.user_edits_since(mark_after_user)), 0)

    # Agent MCP undo_redo must NOT be reported in user_edits_since
    studio._agent_turn_tx_mark = studio._next_tx_id
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"studio.undo_redo","arguments":{"action":"undo","steps":1}}}',
        studio, assets, pool,
    )
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"studio.undo_redo","arguments":{"action":"redo","steps":1}}}',
        studio, assets, pool,
    )
    assert_equal(len(studio.user_edits_since(studio._agent_turn_tx_mark)), 0)

    # User undoes all 3 agent edits -> _next_tx_id untouched, 3 notes reported with entity name
    var tx_id_before = studio._next_tx_id
    assert_true(studio.undo())
    assert_true(studio.undo())
    assert_true(studio.undo())
    assert_equal(studio._next_tx_id, tx_id_before)
    var after_undos = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_equal(len(after_undos), 3)
    assert_true(after_undos[0].find("Undid").or_else(-1) >= 0 and after_undos[0].find("AgentPillar").or_else(-1) >= 0, after_undos[0])
    assert_true(after_undos[1].find("Undid").or_else(-1) >= 0 and after_undos[1].find("AgentPillar").or_else(-1) >= 0, after_undos[1])
    assert_true(after_undos[2].find("Undid").or_else(-1) >= 0 and after_undos[2].find("AgentPillar").or_else(-1) >= 0, after_undos[2])

    # User redoes once -> _next_tx_id still untouched, agent_id preserved, 4th note recorded
    assert_true(studio.redo())
    assert_equal(studio._next_tx_id, tx_id_before)
    assert_true(studio.undo_stack[len(studio.undo_stack) - 1].agent_id != 0)
    var after_redo = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_equal(len(after_redo), 4)
    assert_true(after_redo[3].find("Redid").or_else(-1) >= 0 and after_redo[3].find("AgentPillar").or_else(-1) >= 0, after_redo[3])

    var composed = studio.compose_agent_prompt("Redirect", True)
    assert_true(composed.find("[Steering]").or_else(-1) >= 0, composed)
    assert_true(composed.find("[User edits]").or_else(-1) >= 0, composed)
    assert_true(composed.find("AgentPillar").or_else(-1) >= 0, composed)
    assert_true(composed.find("Redirect").or_else(-1) >= 0, composed)

    # Submitting a prompt advances _agent_turn_history_mark so prior undo/redo notes are cleared
    var aid = _bring_studio_acp_ready(studio, ROLE_SCENE_BUILDER)
    var run_act = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run_act.agent_id = aid
    run_act.role = ROLE_SCENE_BUILDER
    run_act.text = "Follow up"
    studio.apply_agent_panel_action(run_act)
    assert_equal(len(studio.user_edits_since(studio._agent_turn_tx_mark)), 0)

    # A subsequent user redo with no new undo_stack push still surfaces as 1 new note
    assert_true(studio.redo())
    var post_prompt_redo = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_equal(len(post_prompt_redo), 1)
    assert_true(post_prompt_redo[0].find("Redid").or_else(-1) >= 0, post_prompt_redo[0])

    assets.close()
    studio.agent_runtime.acp_pool[0].client.stop()
    studio.shutdown()


# ---------------------------------------------------------------------------
# 9. PANEL_ACT_STEER No-Agent Fix & _agent_turn_tx_mark Preservation (F6, F7)
# ---------------------------------------------------------------------------

def test_e2e_steer_no_agent_and_tx_mark_preservation() raises:
    print("  [9/10] PANEL_ACT_STEER no-agent toast fix & _agent_turn_tx_mark preservation...")
    # Part A: No AI agent connected -> panel Enter while busy emits Steer, no "Steering " toast
    var studio_no = _make_headless_studio(1280, 720)
    _ = studio_no.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, 1280.0, 720.0)
    var aid_no = studio_no.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene Builder", APPROVAL_EDITS)
    _ = studio_no.agent_bus.begin_turn(aid_no, "Initial", List[UInt8](), UInt64(0), 0.0)
    studio_no.agent_panel.prompt_focused = True
    studio_no.agent_panel.set_prompt_text("Steer unconfigured")
    var inp_enter = InputState()
    inp_enter.begin_frame()
    inp_enter.set_key(257, True)
    var dl_no = UiDrawList()
    var acts_no = studio_no.agent_panel.render_and_update(
        dl_no, studio_no.agent_bus, studio_no.studio_theme, 0, SdfFont(),
        0.0, 0.0, 360.0, 680.0, inp_enter, Float32(1.0 / 60.0), Float32(1.0),
    )
    assert_equal(len(acts_no), 1)
    assert_equal(acts_no[0].kind, PANEL_ACT_STEER)
    studio_no.apply_agent_panel_action(acts_no[0])
    assert_equal(studio_no._agent_turn_tx_mark, UInt64(0))
    var saw_no_agent = False
    var saw_steering = False
    for ti in range(len(studio_no.toast_mgr.items)):
        if studio_no.toast_mgr.items[ti].title.find("No AI agent connected").or_else(-1) >= 0:
            saw_no_agent = True
        if studio_no.toast_mgr.items[ti].title.find("Steering").or_else(-1) >= 0:
            saw_steering = True
    assert_true(saw_no_agent)
    assert_false(saw_steering)
    studio_no.shutdown()

    # Part B: Connected headless ACP + tx_mark preservation on -1 + valid steer
    var studio = _make_headless_studio(1280, 720)
    _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, 1280.0, 720.0)
    var aid = _bring_studio_acp_ready(studio, ROLE_SCENE_BUILDER)

    var run1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run1.agent_id = aid
    run1.role = ROLE_SCENE_BUILDER
    run1.text = "Build courtyard"
    studio.apply_agent_panel_action(run1)
    var m1 = studio._agent_turn_tx_mark
    assert_equal(m1, studio._next_tx_id)
    assert_true(studio.agent_runtime.primary_acp_busy())
    _ = studio.agent_runtime.acp_pool[0].client.take_outbound_log()

    # User makes an edit while turn 1 runs
    _ = studio.spawn_entity("UserWall", position=Vec3(0.0, 1.0, 3.0), record_undo=True)
    assert_equal(len(studio.user_edits_since(m1)), 1)

    # Non-steering prompt while busy -> submit_prompt returns -1, m1 must NOT advance!
    var run_busy = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run_busy.agent_id = aid
    run_busy.role = ROLE_SCENE_BUILDER
    run_busy.text = "Rejected while busy"
    studio.apply_agent_panel_action(run_busy)
    assert_equal(studio._agent_turn_tx_mark, m1)
    assert_equal(len(studio.user_edits_since(m1)), 1)

    # Valid Steer -> cancels old turn, advances tx_mark, pushes "Steering MockAgent", queues prompt
    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Steer with edits"
    studio.apply_agent_panel_action(steer)
    var saw_steer_toast = False
    for ti in range(len(studio.toast_mgr.items)):
        if studio.toast_mgr.items[ti].title == "Steering MockAgent":
            saw_steer_toast = True
    assert_true(saw_steer_toast)
    assert_true(studio.agent_runtime.swallow_done >= 1)
    assert_true(studio.agent_runtime.pending_prompt.find("[Steering]").or_else(-1) >= 0)
    assert_true(studio.agent_runtime.pending_prompt.find("[User edits]").or_else(-1) >= 0)
    assert_true(studio.agent_runtime.pending_prompt.find("UserWall").or_else(-1) >= 0)
    assert_true(studio.agent_runtime.pending_prompt.find("Steer with edits").or_else(-1) >= 0)
    assert_true(studio._agent_turn_tx_mark > m1)

    # Feed cancelled response for id=3 -> steered turn stays busy and goes out
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    var si = studio.agent_bus.find_session_index(aid)
    assert_true(studio.agent_bus.sessions[si].is_busy())
    var sent = _joined_log(studio.agent_runtime.acp_pool[0].client.take_outbound_log())
    assert_true(sent.find("Steer with edits").or_else(-1) >= 0, sent)
    assert_true(sent.find("UserWall").or_else(-1) >= 0, sent)

    studio.agent_runtime.acp_pool[0].client.stop()
    studio.shutdown()


# ---------------------------------------------------------------------------
# 10. Queued Prompts E2E: Shift+Enter -> UI Card -> Remove/Clear -> Poll -> Cancel
# ---------------------------------------------------------------------------

def test_e2e_queued_prompts_ui_poll_and_cancel() raises:
    print("  [10/10] Queued prompts E2E (Shift+Enter, UI Remove/Clear, poll, Cancel)...")
    var studio = _make_headless_studio(1280, 720)
    _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, 1280.0, 720.0)
    var aid = _bring_studio_acp_ready(studio, ROLE_SCENE_BUILDER)

    # Start Turn 1 via AgentMissionControlPanel Enter
    studio.agent_panel.prompt_focused = True
    studio.agent_panel.set_prompt_text("Turn one")
    var inp_enter = InputState()
    inp_enter.begin_frame()
    inp_enter.set_key(257, True)
    studio.render_editor_frame(1280, 720, input=inp_enter, dt=Float32(1.0 / 60.0))
    assert_true(studio.agent_runtime.primary_acp_busy())

    # Baseline frame with 0 queued prompts
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))
    var empty_q_prims = studio.ui_ctx.draw_list.count()

    # Queue 3 prompts via Shift+Enter (Shift=340, Enter=257)
    studio.agent_panel.prompt_focused = True
    studio.agent_panel.set_prompt_text("Queued first")
    var inp_q = InputState()
    inp_q.begin_frame()
    inp_q.set_key(340, True)
    inp_q.set_key(257, True)
    studio.render_editor_frame(1280, 720, input=inp_q, dt=Float32(1.0 / 60.0))
    assert_equal(studio.agent_runtime.followup_count(), 1)

    var q2 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q2.agent_id = aid
    q2.role = ROLE_SCENE_BUILDER
    q2.text = "Queued second"
    studio.apply_agent_panel_action(q2)
    var q3 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q3.agent_id = aid
    q3.role = ROLE_SCENE_BUILDER
    q3.text = "Queued third"
    studio.apply_agent_panel_action(q3)
    assert_equal(studio.agent_runtime.followup_count(), 3)

    # Full render frame draws more prims for the queued prompts card
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))
    assert_true(studio.ui_ctx.draw_list.count() > empty_q_prims)

    # Click Remove [x] on first queued prompt through AgentMissionControlPanel -> FlintStudioState
    var ag_r = studio.dock.find_panel("Agents")[3]
    var removed = False
    for py in range(Int(ag_r.y) + 174, Int(ag_r.y) + 236, 6):
        for px in range(Int(ag_r.x + ag_r.w) - 64, Int(ag_r.x + ag_r.w) - 2, 6):
            var dl_p = UiDrawList()
            var cin = InputState()
            cin.begin_frame()
            cin.move_mouse(Float32(px), Float32(py))
            cin.set_mouse(0, True)
            var acts = studio.agent_panel.render_and_update(
                dl_p, studio.agent_bus, studio.studio_theme, 0, SdfFont(),
                ag_r.x, ag_r.y, ag_r.w, ag_r.h, cin,
                Float32(1.0 / 60.0), Float32(1.0),
                queued_prompts=studio.agent_runtime.followup_texts,
            )
            for ai in range(len(acts)):
                if acts[ai].kind == PANEL_ACT_REMOVE_QUEUED_PROMPT and acts[ai].step_index == 0:
                    studio.apply_agent_panel_action(acts[ai])
                    removed = True
                    break
            if removed:
                break
        if removed:
            break
    assert_true(removed)
    assert_equal(studio.agent_runtime.followup_count(), 2)
    assert_equal(studio.agent_runtime.followup_texts[0], "Queued second")

    # Click Clear button -> empties queue
    var cleared = False
    for py in range(Int(ag_r.y) + 150, Int(ag_r.y) + 184, 6):
        for px in range(Int(ag_r.x + ag_r.w) - 64, Int(ag_r.x + ag_r.w) - 2, 6):
            var dl_p = UiDrawList()
            var cin = InputState()
            cin.begin_frame()
            cin.move_mouse(Float32(px), Float32(py))
            cin.set_mouse(0, True)
            var acts = studio.agent_panel.render_and_update(
                dl_p, studio.agent_bus, studio.studio_theme, 0, SdfFont(),
                ag_r.x, ag_r.y, ag_r.w, ag_r.h, cin,
                Float32(1.0 / 60.0), Float32(1.0),
                queued_prompts=studio.agent_runtime.followup_texts,
            )
            for ai in range(len(acts)):
                if acts[ai].kind == PANEL_ACT_CLEAR_QUEUED_PROMPTS:
                    studio.apply_agent_panel_action(acts[ai])
                    cleared = True
                    break
            if cleared:
                break
        if cleared:
            break
    assert_true(cleared)
    assert_equal(studio.agent_runtime.followup_count(), 0)

    # Queue "Auto followup", finish Turn 1 -> poll_agent_runtime automatically dispatches it
    var q4 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q4.agent_id = aid
    q4.role = ROLE_SCENE_BUILDER
    q4.text = "Auto followup"
    studio.apply_agent_panel_action(q4)
    _ = studio.agent_runtime.acp_pool[0].client.take_outbound_log()
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    assert_equal(studio.agent_runtime.followup_count(), 0)
    assert_true(_joined_log(studio.agent_runtime.acp_pool[0].client.take_outbound_log()).find("Auto followup").or_else(-1) >= 0)

    # Queue "Cancelled followup" while Turn 2 (id=4) runs, then Cancel -> cleared and never sent
    var q5 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q5.agent_id = aid
    q5.role = ROLE_SCENE_BUILDER
    q5.text = "Cancelled followup"
    studio.apply_agent_panel_action(q5)
    var can = AgentPanelAction(PANEL_ACT_CANCEL_TURN)
    can.agent_id = aid
    studio.apply_agent_panel_action(can)
    assert_equal(studio.agent_runtime.pending_prompt, "")
    assert_equal(studio.agent_runtime.followup_count(), 0)
    assert_true(studio.agent_runtime.swallow_done >= 1)
    assert_equal(studio.agent_runtime.take_ready_followup(studio.agent_bus)[2], "")

    _ = studio.agent_runtime.acp_pool[0].client.take_outbound_log()
    studio.agent_runtime.acp_pool[0].client.feed_bytes(
        _str_bytes('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled"}}\n')
    )
    studio.poll_agent_runtime(Float32(1.0 / 60.0))
    var si = studio.agent_bus.find_session_index(aid)
    assert_false(studio.agent_bus.sessions[si].is_busy())
    assert_true(_joined_log(studio.agent_runtime.acp_pool[0].client.take_outbound_log()).find("Cancelled followup").or_else(-1) < 0)

    studio.agent_runtime.acp_pool[0].client.stop()
    studio.shutdown()


# ---------------------------------------------------------------------------
# 11. Tier 5 Hardening: Empty Run Prompt, Branch/Max-Undo Eviction, Queued OOB/Zero Pixel Invariance
# ---------------------------------------------------------------------------

def test_e2e_empty_run_prompt_with_user_edits_rejected() raises:
    print("  [11/13] Empty PANEL_ACT_RUN_PROMPT rejected even with pending user_edits_since...")
    var studio = _make_headless_studio(1280, 720)
    _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, 1280.0, 720.0)
    var aid = _bring_studio_acp_ready(studio, ROLE_SCENE_BUILDER)

    studio._agent_turn_tx_mark = studio._next_tx_id
    var mark_before = studio._agent_turn_tx_mark
    _ = studio.spawn_entity("UserEditBeforeEmpty", position=Vec3(1.0, 0.0, 0.0), record_undo=True)
    assert_true(len(studio.user_edits_since(mark_before)) > 0)
    _ = studio.agent_runtime.acp_pool[0].client.take_outbound_log()

    var empty_act = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    empty_act.agent_id = aid
    empty_act.role = ROLE_SCENE_BUILDER
    empty_act.text = ""
    studio.apply_agent_panel_action(empty_act)
    assert_false(studio.agent_runtime.primary_acp_busy())
    assert_equal(len(studio.agent_runtime.acp_pool[0].client.take_outbound_log()), 0)
    assert_equal(studio._agent_turn_tx_mark, mark_before)

    studio.agent_runtime.acp_pool[0].client.stop()
    studio.shutdown()


def test_e2e_user_edits_since_branch_overwrite_and_max_undo_eviction() raises:
    print("  [12/13] user_edits_since branch overwrite & MAX_UNDO_STACK eviction + limit clamp...")
    var studio = _make_headless_studio(1280, 720)
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)

    studio._agent_turn_tx_mark = studio._next_tx_id
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ecs.spawn_entity","arguments":{"name":"AgentE1","position":[1,0,0]}}}',
        studio, assets, pool,
    )
    _ = studio.spawn_entity("UserE1", position=Vec3(2.0, 0.0, 0.0), record_undo=True)
    assert_true(studio.undo())
    assert_true(studio.undo())
    _ = studio.spawn_entity("UserBranch", position=Vec3(3.0, 0.0, 0.0), record_undo=True)
    assert_equal(len(studio.redo_stack), 0)

    var branch_edits = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_equal(len(branch_edits), 2)
    assert_true(branch_edits[0].find("Undid").or_else(-1) >= 0 and branch_edits[0].find("AgentE1").or_else(-1) >= 0, branch_edits[0])
    assert_true(branch_edits[1].find("UserBranch").or_else(-1) >= 0, branch_edits[1])

    for i in range(MAX_UNDO_STACK + 10):
        _ = studio.spawn_entity("Flood_" + String(i), position=Vec3(0.0, 0.0, 0.0), record_undo=True)

    var ed_def = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_equal(len(ed_def), 13)
    assert_true(ed_def[0].find("earlier edits").or_else(-1) >= 0, ed_def[0])

    var ed_zero = studio.user_edits_since(studio._agent_turn_tx_mark, limit=0)
    assert_equal(len(ed_zero), 1)
    assert_true(ed_zero[0].find("earlier edits").or_else(-1) >= 0, ed_zero[0])

    var ed_neg = studio.user_edits_since(studio._agent_turn_tx_mark, limit=-1)
    assert_equal(len(ed_neg), 1)
    assert_equal(ed_neg[0], ed_zero[0])

    assets.close()
    studio.shutdown()


def test_e2e_queued_prompts_oob_remove_and_zero_queued_pixel_invariance() raises:
    print("  [13/13] Queued prompts OOB remove safety & 0-queued pixel-hash invariance...")
    var studio = _make_headless_studio(640, 360)
    _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, 640.0, 360.0)
    var aid = _bring_studio_acp_ready(studio, ROLE_SCENE_BUILDER)

    # Warm up and capture clean 0-queued baseline frame
    studio.toast_mgr.items.clear()
    studio.render_editor_frame(640, 360, dt=Float32(0.0))
    studio.render_editor_frame(640, 360, dt=Float32(0.0))
    var cnt0 = studio.ui_ctx.draw_list.count()
    var ren = studio.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(ren))
    var hash0 = _hash_pixels(ren.value()[unsafe_offset=0].readback_pixels())

    # Queue 1 prompt, attempt OOB removes (-1 and 999), then clear back to 0
    var q1 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q1.agent_id = aid
    q1.role = ROLE_SCENE_BUILDER
    q1.text = "Queued OOB Check"
    studio.apply_agent_panel_action(q1)
    assert_equal(studio.agent_runtime.followup_count(), 1)

    var rm_neg = AgentPanelAction(PANEL_ACT_REMOVE_QUEUED_PROMPT)
    rm_neg.agent_id = aid
    rm_neg.step_index = -1
    studio.apply_agent_panel_action(rm_neg)
    assert_equal(studio.agent_runtime.followup_count(), 1)

    var rm_oob = AgentPanelAction(PANEL_ACT_REMOVE_QUEUED_PROMPT)
    rm_oob.agent_id = aid
    rm_oob.step_index = 999
    studio.apply_agent_panel_action(rm_oob)
    assert_equal(studio.agent_runtime.followup_count(), 1)

    var clr = AgentPanelAction(PANEL_ACT_CLEAR_QUEUED_PROMPTS)
    clr.agent_id = aid
    studio.apply_agent_panel_action(clr)
    assert_equal(studio.agent_runtime.followup_count(), 0)
    studio.toast_mgr.items.clear()

    studio.render_editor_frame(640, 360, dt=Float32(0.0))
    var cnt1 = studio.ui_ctx.draw_list.count()
    var hash1 = _hash_pixels(studio.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0].readback_pixels())
    assert_equal(cnt1, cnt0)
    assert_equal(hash1, hash0)

    studio.agent_runtime.acp_pool[0].client.stop()
    studio.shutdown()


def main() raises:
    print("============================================================")
    print(" FLINT STUDIO E2E VISUAL AGENT THEATRE & GALLERY SUITE")
    print("============================================================")
    test_e2e_acp_mcp_ingest_and_overlays()
    test_e2e_approval_gate_and_viewport_hit()
    test_e2e_follow_agent_camera_and_yield()
    test_e2e_time_travel_and_step_turn_revert()
    test_e2e_code_drawer_proposal_and_problems()
    test_e2e_all_6_gallery_shots_deterministic()
    test_e2e_studio_reexports_agent_launch()
    test_e2e_user_edits_since_and_compose_prompt()
    test_e2e_steer_no_agent_and_tx_mark_preservation()
    test_e2e_queued_prompts_ui_poll_and_cancel()
    test_e2e_empty_run_prompt_with_user_edits_rejected()
    test_e2e_user_edits_since_branch_overwrite_and_max_undo_eviction()
    test_e2e_queued_prompts_oob_remove_and_zero_queued_pixel_invariance()
    print("[PASS] All 13 E2E Visual Agent Theatre & Gallery suites PASSED!")
