"""Unified Studio PIE + Agent Copilot 4-Tier Opaque-Box E2E Harness.

Covers 81 cases across F3, F4-F10, Tier 3 pairwise, and Tier 4 multi-turn workflows:
  - Tier 1 (36): F3 (6), F4 (2), F5 (1), F6 (5), F7 (5), F8 (6), F9 (5), F10 (6)
  - Tier 2 (30): F3 (6), F6 (5), F7 (5), F8 (6), F9 (6), F10 (2)
  - Tier 3 (10): F1+F3, F2+F3, T3-02..T3-09
  - Tier 4 (5):  Studio PIE designer workflow + T4-01..T4-04
"""
from std.collections import List
from std.ffi import external_call
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import fnv64
from flint.devtools.acp_client import ACP_READY, ACP_STARTING
from flint.devtools.mcp_v2 import MCP_GATE_AUTO, McpServerV2
from flint.devtools.tweaks import TWEAK_KEY_TOGGLE
from flint.platform.input import InputState
from flint.platform.os import env_value, make_dirs, remove_file, write_bytes
from flint.render.font import SdfFont
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.studio import (
    AGENT_SOURCE_ENV,
    AGENT_SOURCE_NONE,
    AGENT_SOURCE_OFF,
    AGENT_SOURCE_PATH,
    AGENT_SOURCE_TOML,
    AgentChoice,
    FlintStudioState,
    agent_command_from_toml,
    find_on_path,
    is_executable,
    known_agents,
    resolve_agent,
    resolve_agent_from_env,
    role_brief,
    session_preamble,
)
from flint.studio.agent_bus import (
    APPROVAL_EDITS,
    APPROVAL_SRC_MCP_TOOL,
    APPROVAL_STEP,
    AgentGhostPreview,
    GHOST_TRANSFORM,
    PendingApproval,
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
)
from flint.studio.agent_panel import (
    AgentPanelAction,
    PANEL_ACT_APPROVE,
    PANEL_ACT_CANCEL_TURN,
    PANEL_ACT_CLEAR_QUEUED_PROMPTS,
    PANEL_ACT_QUEUE_PROMPT,
    PANEL_ACT_REMOVE_QUEUED_PROMPT,
    PANEL_ACT_REVERT_STEP,
    PANEL_ACT_RUN_PROMPT,
    PANEL_ACT_SELECT_OR_SPAWN_ROLE,
    PANEL_ACT_SET_POLICY,
    PANEL_ACT_STEER,
)
from flint.studio.code_drawer import CODE_MODE_DIFF_UNIFIED
from flint.studio.palette_registry import PAL_CMD_PIE_PAUSE
from flint.studio.scene_menu import PAUSE as MENU_PAUSE_CMD
from flint.studio.studio_app import (
    PIE_PAUSED,
    PIE_PLAYING,
    PIE_STOPPED,
    emit_studio_ui_draw_list,
    populate_default_studio_scene,
)
from flint.studio.viewport_hud import WORKSPACE_AGENT_STUDIO
from flint.text.sdf_bake import bake_font, dsf_bytes
from flint.text.ttf import TrueTypeFont
from flint.ui.animator import UI_ANIM_INSTANT
from flint.ui.draw_list import PRIM_GLYPH, UiDrawList

comptime SYSTEM_TTF_PATH: String = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _parse_args() -> Tuple[String, String]:
    var tier = String("all")
    var flt = String("")
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--tier" and i + 1 < len(args):
            tier = String(args[i + 1])
            i += 2
            continue
        elif a == "--filter" and i + 1 < len(args):
            flt = String(args[i + 1])
            i += 2
            continue
        i += 1
    return (tier^, flt^)


def _should_run(id: String, flt: String) -> Bool:
    if flt.byte_length() == 0:
        return True
    return id.find(flt).or_else(-1) >= 0


def _make_studio(w: Int = 1280, h: Int = 720, agent_ws: Bool = False) -> FlintStudioState:
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=w,
        height=h,
        worker_threads=0,
    )
    populate_default_studio_scene(studio)
    studio.set_anim_mode(UI_ANIM_INSTANT)
    if agent_ws:
        _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, Float32(w), Float32(h))
    return studio^


def _joined(lines: List[String]) -> String:
    var out = String()
    for i in range(len(lines)):
        out += lines[i] + "\n"
    return out^


def _write_text(path: String, text: String) raises:
    var b = List[UInt8](text.as_bytes())
    assert_true(write_bytes(path, b), "write_bytes failed: " + path)


def _chmod_x(path: String):
    var owned = path
    _ = external_call["chmod", Int32](owned.as_c_string_span(), UInt32(0o755))


def _setenv(name: String, val: String):
    var k = name
    var v = val
    _ = external_call["setenv", Int32](k.as_c_string_span(), v.as_c_string_span(), Int32(1))


def _unsetenv(name: String):
    var k = name
    _ = external_call["unsetenv", Int32](k.as_c_string_span())


def _temp_root() -> String:
    var base = env_value("TMPDIR")
    if base.byte_length() == 0:
        base = "/tmp"
    return base + "/flint_e2e_studio_" + String(Int(external_call["getpid", Int32]()))


def _rmdir(path: String):
    var owned = path
    _ = external_call["rmdir", Int32](owned.as_c_string_span())


def _has_toast_title(studio: FlintStudioState, substr: String) -> Bool:
    for i in range(len(studio.toast_mgr.items)):
        if studio.toast_mgr.items[i].title.find(substr).or_else(-1) >= 0:
            return True
    return False


def _setup_ready_headless_acp(mut studio: FlintStudioState, label: String = "MockAgent") raises -> UInt32:
    studio.agent_runtime.configure_agent(
        AgentChoice("mock-acp", label, AGENT_SOURCE_ENV),
        ".",
        "",
        "flint-studio",
    )
    var aid = studio.agent_runtime.start_acp_headless(studio.agent_bus, ROLE_SCENE_BUILDER, ".", 0.0)
    var init_id = studio.agent_runtime.acp.init_id
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":' + String(init_id) + ',"result":{"protocolVersion":1}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    var new_id = studio.agent_runtime.acp.new_id
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":' + String(new_id) + ',"result":{"sessionId":"s-studio"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    assert_equal(studio.agent_runtime.acp.state, ACP_READY)
    _ = studio.agent_runtime.acp.take_outbound_log()
    return aid


def _mcp_init_and_call(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
    tool: String,
    args_json: String,
    client_name: String = "agent-e2e",
) -> String:
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"'
        + client_name + '"}}}',
        studio,
        assets,
        pool,
    )
    return mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"' + tool + '","arguments":' + args_json + "}}",
        studio,
        assets,
        pool,
    )


def _hash_pixels(pixels: List[UInt32]) -> UInt64:
    var raw = List[UInt8](capacity=len(pixels) * 4)
    for i in range(len(pixels)):
        var p = pixels[i]
        raw.append(UInt8(p & UInt32(0xFF)))
        raw.append(UInt8((p >> 8) & UInt32(0xFF)))
        raw.append(UInt8((p >> 16) & UInt32(0xFF)))
        raw.append(UInt8((p >> 24) & UInt32(0xFF)))
    return fnv64(raw)


def _send_key(mut studio: FlintStudioState, key: Int, shift: Bool = False):
    var inp = InputState()
    inp.begin_frame()
    if shift:
        inp.set_key(340, True)
    inp.set_key(key, True)
    _ = studio.process_editor_input(inp, Float32(1.0 / 60.0))

    var rel = InputState()
    rel.begin_frame()
    _ = studio.process_editor_input(rel, Float32(1.0 / 60.0))


def _send_mouse_click(mut studio: FlintStudioState, phys_x: Float32, phys_y: Float32) -> Bool:
    var press = InputState()
    press.begin_frame()
    press.move_mouse(phys_x, phys_y)
    press.set_mouse(0, True)
    var used = studio.process_editor_input(press, Float32(1.0 / 60.0))

    var rel = InputState()
    rel.begin_frame()
    rel.move_mouse(phys_x, phys_y)
    rel.set_mouse(0, False)
    _ = studio.process_editor_input(rel, Float32(1.0 / 60.0))
    return used


def _load_sdf_font() raises -> SdfFont:
    var paths = List[String]()
    paths.append(SYSTEM_TTF_PATH)
    paths.append("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    paths.append("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf")
    paths.append("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf")
    var sdf = SdfFont()
    for i in range(len(paths)):
        if sdf.load_ttf(paths[i], 32, 4):
            return sdf^
    var ttf = TrueTypeFont()
    var loaded = False
    for i in range(len(paths)):
        if ttf.load(paths[i]):
            loaded = True
            break
    assert_true(loaded, "failed to load any fallback system TTF")
    var codes = List[Int]()
    for c in range(32, 127):
        codes.append(c)
    var atlas = bake_font(ttf, codes, 32, 4, atlas_width=512)
    assert_true(sdf.load_bytes(dsf_bytes(atlas)))
    return sdf^


# ============================================================================
# TIER 1: F3 (6 cases)
# ============================================================================

def t1_f3_edit_mode_f6_does_not_open_pie_tweaks() raises:
    var studio = _make_studio()
    assert_equal(studio.pie.mode, PIE_STOPPED)
    assert_false(studio.pie_tweaks.visible)
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_false(studio.pie_tweaks.visible)
    assert_equal(studio.pie.mode, PIE_STOPPED)
    studio.shutdown()


def t1_f3_pie_playing_f6_toggles_tweaks_without_pausing() raises:
    var studio = _make_studio()
    assert_true(studio.pie_play())
    assert_equal(studio.pie.mode, PIE_PLAYING)
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_true(studio.pie_tweaks.visible)
    assert_equal(studio.pie.mode, PIE_PLAYING)
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_false(studio.pie_tweaks.visible)
    assert_equal(studio.pie.mode, PIE_PLAYING)
    _ = studio.pie_stop()
    studio.shutdown()


def t1_f3_pie_shift_f6_pauses_and_resumes_without_toggling_tweaks() raises:
    var studio = _make_studio()
    assert_true(studio.pie_play())
    _send_key(studio, TWEAK_KEY_TOGGLE, shift=True)
    assert_equal(studio.pie.mode, PIE_PAUSED)
    assert_false(studio.pie_tweaks.visible)
    _send_key(studio, TWEAK_KEY_TOGGLE, shift=True)
    assert_equal(studio.pie.mode, PIE_PLAYING)
    assert_false(studio.pie_tweaks.visible)
    _ = studio.pie_stop()
    studio.shutdown()


def t1_f3_emit_studio_ui_draw_list_renders_pie_tweaks_in_pie() raises:
    var studio = _make_studio(1280, 720)
    _ = studio.pie_tweaks.number("pie.speed", 5.0, 1.0, 20.0, 0.5)
    assert_true(studio.pie_play())

    studio.pie_tweaks.visible = False
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))
    var base_cnt = studio.ui_ctx.draw_list.count()
    var px_off = studio.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0].readback_pixels()

    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_true(studio.pie_tweaks.visible)
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))
    var on_cnt = studio.ui_ctx.draw_list.count()
    var px_on = studio.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0].readback_pixels()
    assert_true(on_cnt > base_cnt)
    assert_true(_hash_pixels(px_on) != _hash_pixels(px_off))
    _ = studio.pie_stop()
    studio.shutdown()


def t1_f3_wants_mouse_at_respects_pie_tweaks_bounds() raises:
    var studio = _make_studio(1280, 720)
    _ = studio.pie_tweaks.number("pie.gravity", 9.8, 0.0, 30.0, 0.2)
    assert_true(studio.pie_play())
    _send_key(studio, TWEAK_KEY_TOGGLE)
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))

    var cx = Float32(studio.pie_tweaks.panel_x() + studio.pie_tweaks.panel_width() // 2)
    var cy = Float32(studio.pie_tweaks.panel_y() + studio.pie_tweaks.panel_height() // 2)
    assert_true(studio.wants_mouse_at(cx, cy))

    # Empty viewport center outside pie_tweaks and HUD
    var vp = studio.dock.find_panel("Viewport")[3]
    var out_x = vp.x + Float32(40.0)
    var out_y = vp.y + vp.h * Float32(0.5)
    if not studio.pie_tweaks.contains(Int(out_x), Int(out_y)):
        assert_false(studio.wants_mouse_at(out_x, out_y))
    _ = studio.pie_stop()
    studio.shutdown()


def t1_f3_palette_and_menu_shortcut_consistency() raises:
    var studio = _make_studio()
    studio.refresh_command_palette()

    var found_pal = False
    for i in range(len(studio.command_palette.items)):
        if studio.command_palette.items[i].action_id == PAL_CMD_PIE_PAUSE:
            found_pal = True
            assert_true(studio.command_palette.items[i].shortcut != "F6")
    assert_true(found_pal)

    var found_menu = False
    for gi in range(len(studio.menu.bar.groups)):
        for ii in range(len(studio.menu.bar.groups[gi].items)):
            if studio.menu.bar.groups[gi].items[ii].command == MENU_PAUSE_CMD:
                found_menu = True
                assert_true(studio.menu.bar.groups[gi].items[ii].shortcut != "F6")
    assert_true(found_menu)

    assert_true(studio.pie_play())
    _ = studio.execute_palette_command(PAL_CMD_PIE_PAUSE)
    assert_equal(studio.pie.mode, PIE_PAUSED)
    _ = studio.execute_palette_command(PAL_CMD_PIE_PAUSE)
    assert_equal(studio.pie.mode, PIE_PLAYING)
    _ = studio.pie_stop()
    studio.shutdown()


# ============================================================================
# TIER 1: F4 (2 cases in Studio) & F5 (1 case in Studio)
# ============================================================================

def t1_f4_04_studio_panel_act_cancel_turn_stops_followups() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Build bridge"
    studio.apply_agent_panel_action(run)

    var q = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q.agent_id = aid
    q.role = ROLE_SCENE_BUILDER
    q.text = "Followup bridge"
    studio.apply_agent_panel_action(q)
    assert_equal(studio.agent_runtime.followup_count(), 1)

    var cancel_act = AgentPanelAction(PANEL_ACT_CANCEL_TURN)
    cancel_act.agent_id = aid
    studio.apply_agent_panel_action(cancel_act)
    assert_true(studio.agent_runtime.swallow_done >= 1)
    assert_equal(studio.agent_runtime.take_ready_followup(studio.agent_bus)[2], "")
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    for _ in range(5):
        studio.poll_agent_runtime(Float32(0.016))
        studio.render_editor_frame(1280, 720, dt=Float32(0.016))

    assert_equal(studio.agent_runtime.take_ready_followup(studio.agent_bus)[2], "")
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("Followup bridge").or_else(-1) < 0)
    studio.shutdown()


def t1_f4_05_panel_stop_and_esc_cancel_via_studio() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Working"
    studio.apply_agent_panel_action(run)
    assert_true(studio.agent_runtime.acp.busy())

    studio.agent_runtime.queue_followup(aid, ROLE_SCENE_BUILDER, "Should cancel")
    studio.agent_panel.prompt_focused = True
    studio.agent_panel.prompt_text = ""

    var ag_r = studio.dock.find_panel("Agents")[3]
    var dl = UiDrawList()
    var inp = InputState()
    inp.begin_frame()
    inp.set_logical_key(256, True)  # Esc while prompt_focused & active_busy
    var acts = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h,
        inp, Float32(0.016), Float32(0.5),
        queued_prompts=studio.agent_runtime.followup_texts,
    )
    var saw_cancel = False
    for i in range(len(acts)):
        if acts[i].kind == PANEL_ACT_CANCEL_TURN:
            saw_cancel = True
            studio.apply_agent_panel_action(acts[i])
    assert_true(saw_cancel)
    assert_equal(studio.agent_runtime.take_ready_followup(studio.agent_bus)[2], "")
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    for _ in range(3):
        studio.poll_agent_runtime(Float32(0.016))
    assert_equal(studio.agent_runtime.take_ready_followup(studio.agent_bus)[2], "")
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("Should cancel").or_else(-1) < 0)
    studio.shutdown()


def t1_f5_06_studio_render_editor_frame_queued_ui_and_clear() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Base task"
    studio.apply_agent_panel_action(run)

    studio.render_editor_frame(1280, 720, dt=Float32(0.016))
    var base_cnt = studio.ui_ctx.draw_list.count()

    var q1 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q1.agent_id = aid
    q1.role = ROLE_SCENE_BUILDER
    q1.text = "Queued A"
    studio.apply_agent_panel_action(q1)
    var q2 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q2.agent_id = aid
    q2.role = ROLE_SCENE_BUILDER
    q2.text = "Queued B"
    studio.apply_agent_panel_action(q2)

    studio.render_editor_frame(1280, 720, dt=Float32(0.016))
    assert_true(studio.ui_ctx.draw_list.count() > base_cnt)

    # Clear via PANEL_ACT_CLEAR_QUEUED_PROMPTS
    studio.apply_agent_panel_action(AgentPanelAction(PANEL_ACT_CLEAR_QUEUED_PROMPTS))
    assert_equal(studio.agent_runtime.followup_count(), 0)
    studio.shutdown()


# ============================================================================
# TIER 1: F6 (5 cases)
# ============================================================================

def t1_f6_01_steer_no_agent_pushes_warning_and_no_steering_toast() raises:
    var studio = _make_studio(agent_ws=True)
    assert_false(studio.agent_runtime.agent_configured())
    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Build arch"
    studio.apply_agent_panel_action(steer)
    assert_true(_has_toast_title(studio, "No AI agent connected"))
    assert_false(_has_toast_title(studio, "Steering"), "must never push Steering toast when no agent connected")
    studio.shutdown()


def t1_f6_02_steer_busy_headless_agent_cancels_and_steers() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio, "MockAgent")

    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Old plan"
    studio.apply_agent_panel_action(run)
    assert_true(studio.agent_runtime.acp.busy())
    _ = studio.agent_runtime.acp.take_outbound_log()

    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "New direction"
    studio.apply_agent_panel_action(steer)
    assert_true(_has_toast_title(studio, "Steering MockAgent"))
    assert_true(studio.agent_runtime.pending_prompt.find("[Steering]").or_else(-1) >= 0)
    assert_true(studio.agent_runtime.pending_prompt.find("New direction").or_else(-1) >= 0)
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    studio.shutdown()


def t1_f6_03_steer_idle_ready_agent_sends_immediately() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio, "MockAgent")
    assert_false(studio.agent_runtime.acp.busy())

    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Immediate steer"
    studio.apply_agent_panel_action(steer)
    assert_true(_has_toast_title(studio, "Steering MockAgent"))
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("[Steering]").or_else(-1) >= 0)
    assert_true(sent.find("Immediate steer").or_else(-1) >= 0)
    studio.shutdown()


def t1_f6_04_steer_swallows_cancelled_done_keeps_new_turn_open() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio, "MockAgent")

    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Task 1"
    studio.apply_agent_panel_action(run)
    _ = studio.agent_runtime.acp.take_outbound_log()

    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Task 2"
    studio.apply_agent_panel_action(steer)

    # Cancelled AE_DONE for Task 1 arrives
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    studio.poll_agent_runtime(Float32(0.016))
    var si = studio.agent_bus.find_session_index(aid)
    assert_true(studio.agent_bus.sessions[si].is_busy(), "steered turn must remain busy")
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("Task 2").or_else(-1) >= 0)

    # Second AE_DONE closes Task 2 cleanly
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    assert_false(studio.agent_bus.sessions[si].is_busy())
    studio.shutdown()


def t1_f6_05_ui_steer_no_agent_and_configured_agent_e2e() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    _ = studio.agent_bus.begin_turn(aid, "Busy", List[UInt8](), 0, 0.0)
    studio.agent_panel.prompt_focused = True
    studio.agent_panel.prompt_text = "Redirect no agent"

    var ag_r = studio.dock.find_panel("Agents")[3]
    var dl = UiDrawList()
    var inp = InputState()
    inp.begin_frame()
    inp.set_logical_key(257, True)  # Enter while busy -> PANEL_ACT_STEER
    var acts = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp, Float32(0.016), Float32(0.1),
    )
    assert_equal(len(acts), 1)
    assert_equal(acts[0].kind, PANEL_ACT_STEER)
    studio.apply_agent_panel_action(acts[0])
    assert_false(_has_toast_title(studio, "Steering"))
    assert_true(_has_toast_title(studio, "No AI agent connected"))

    # Now configure real headless ACP and steer via UI
    var aid2 = _setup_ready_headless_acp(studio, "MockAgent")
    _ = studio.agent_bus.begin_turn(aid2, "Turn A", List[UInt8](), 0, 0.2)
    studio.agent_panel.prompt_focused = True
    studio.agent_panel.prompt_text = "Redirect configured"
    var inp2 = InputState()
    inp2.begin_frame()
    inp2.set_logical_key(257, True)
    var acts2 = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp2, Float32(0.016), Float32(0.3),
    )
    assert_equal(len(acts2), 1)
    studio.apply_agent_panel_action(acts2[0])
    assert_true(_has_toast_title(studio, "Steering MockAgent"))
    studio.shutdown()


# ============================================================================
# TIER 1: F7 (5 cases)
# ============================================================================

def t1_f7_01_mark_stays_zero_when_no_agent_fails() raises:
    var studio = _make_studio(agent_ws=True)
    assert_equal(studio._agent_turn_tx_mark, UInt64(0))
    _ = studio.spawn_entity("UserBox", record_undo=True)
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.role = ROLE_SCENE_BUILDER
    run.text = "Try prompt"
    studio.apply_agent_panel_action(run)
    assert_equal(studio._agent_turn_tx_mark, UInt64(0))
    studio.shutdown()


def t1_f7_02_mark_preserved_when_busy_returns_minus_1() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)

    var run1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run1.agent_id = aid
    run1.role = ROLE_SCENE_BUILDER
    run1.text = "Turn 1"
    studio.apply_agent_panel_action(run1)
    var m1 = studio._agent_turn_tx_mark
    assert_equal(m1, studio._next_tx_id)

    _ = studio.spawn_entity("UserProp", record_undo=True)
    assert_true(studio._next_tx_id > m1)

    # Turn 1 is still busy -> submit_prompt returns -1; mark MUST remain m1
    var run2 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run2.agent_id = aid
    run2.role = ROLE_SCENE_BUILDER
    run2.text = "While busy"
    studio.apply_agent_panel_action(run2)
    assert_equal(studio._agent_turn_tx_mark, m1)
    studio.shutdown()


def t1_f7_03_preserved_mark_delivers_user_edits_on_next_turn() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)

    var run1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run1.agent_id = aid
    run1.role = ROLE_SCENE_BUILDER
    run1.text = "Turn 1"
    studio.apply_agent_panel_action(run1)

    _ = studio.spawn_entity("HandWall", record_undo=True)

    # Rejected while busy
    var rej = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    rej.agent_id = aid
    rej.role = ROLE_SCENE_BUILDER
    rej.text = "Too early"
    studio.apply_agent_panel_action(rej)

    # Finish Turn 1
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    _ = studio.agent_runtime.acp.take_outbound_log()

    # Turn 2 must include HandWall in [User edits]
    var run2 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run2.agent_id = aid
    run2.role = ROLE_SCENE_BUILDER
    run2.text = "Turn 2"
    studio.apply_agent_panel_action(run2)
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("[User edits]").or_else(-1) >= 0)
    assert_true(sent.find("HandWall").or_else(-1) >= 0)
    studio.shutdown()


def t1_f7_04_mark_preserved_when_acp_start_fails() raises:
    var studio = _make_studio(agent_ws=True)
    # 1. Synchronous -1 (unconfigured agent) preserves mark
    _ = studio.spawn_entity("UserBeforeSyncFail", record_undo=True)
    studio._agent_turn_tx_mark = studio._next_tx_id - UInt64(1)
    var prior_mark = studio._agent_turn_tx_mark
    var run_unconf = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run_unconf.role = ROLE_SCENE_BUILDER
    run_unconf.text = "No agent"
    studio.apply_agent_panel_action(run_unconf)
    assert_equal(studio._agent_turn_tx_mark, prior_mark)

    # 2. Dead/nonexistent binary: AcpClient.start forks /bin/sh -c (submit_prompt == 0),
    # fails asynchronously during poll_agent_runtime -> "did not start" toast & clean recovery
    studio.agent_runtime.configure_agent(
        AgentChoice("/nonexistent_dir_xyz/ghost-acp", "Ghost", AGENT_SOURCE_ENV),
        ".",
        "",
        "flint-studio",
    )
    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Run ghost"
    studio.apply_agent_panel_action(run)
    for _ in range(200):
        studio.poll_agent_runtime(Float32(0.016))
        if studio.agent_runtime.pending_prompt.byte_length() == 0:
            break
        _ = external_call["usleep", Int32](UInt32(10000))
    assert_equal(studio.agent_runtime.pending_prompt, "")
    assert_true(_has_toast_title(studio, "did not start"))
    var si = studio.agent_bus.find_session_index(aid)
    assert_false(studio.agent_bus.sessions[si].is_busy())
    assert_false(studio.agent_runtime.acp.active())
    studio.shutdown()


def t1_f7_05_mark_advances_when_submit_returns_zero_connecting() raises:
    var studio = _make_studio(agent_ws=True)
    studio.agent_runtime.configure_agent(AgentChoice("mock-acp", "Mock", AGENT_SOURCE_ENV), ".", "", "flint-studio")
    var aid = studio.agent_runtime.start_acp_headless(studio.agent_bus, ROLE_SCENE_BUILDER, ".", 0.0)
    assert_equal(studio.agent_runtime.acp.state, ACP_STARTING)

    _ = studio.spawn_entity("BeforeConnect", record_undo=True)
    var expected_mark = studio._next_tx_id
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Queued connecting prompt"
    studio.apply_agent_panel_action(run)
    assert_equal(studio.agent_runtime.pending_prompt, "Queued connecting prompt")
    assert_equal(studio._agent_turn_tx_mark, expected_mark)
    studio.shutdown()


# ============================================================================
# TIER 1: F8 (6 cases)
# ============================================================================

def t1_f8_01_agent_mcp_edit_not_reported_as_user_edit() raises:
    var studio = _make_studio(agent_ws=True)
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentPillar"}')
    mcp.select_client(0)
    var mark = studio._next_tx_id - UInt64(1)
    assert_equal(len(studio.user_edits_since(mark)), 0)
    studio.shutdown()


def t1_f8_02_user_undo_of_agent_edit_reported_and_in_prompt() raises:
    var studio = _make_studio(agent_ws=True)
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentColumn"}')
    mcp.select_client(0)

    studio._agent_turn_tx_mark = studio._next_tx_id
    assert_true(studio.undo())

    var edits = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_true(len(edits) >= 1, "user undo of agent edit must be reported by user_edits_since")
    var prompt = studio.compose_agent_prompt("continue", False)
    assert_true(prompt.find("[User edits]").or_else(-1) >= 0)
    studio.shutdown()


def t1_f8_03_user_redo_of_agent_edit_reported_and_keeps_agent_id() raises:
    var studio = _make_studio(agent_ws=True)
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentArch"}')
    mcp.select_client(0)
    var aid = studio.undo_stack[len(studio.undo_stack) - 1].agent_id
    assert_true(aid != 0)

    assert_true(studio.undo())
    studio._agent_turn_tx_mark = studio._next_tx_id
    assert_true(studio.redo())

    var edits = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_true(len(edits) >= 1, "user redo of agent edit must be reported by user_edits_since")
    assert_equal(studio.undo_stack[len(studio.undo_stack) - 1].agent_id, aid)
    studio.shutdown()


def t1_f8_04_user_direct_edit_reported_with_entity_name() raises:
    var studio = _make_studio()
    var mark = studio._next_tx_id
    _ = studio.spawn_entity("UserLamp", record_undo=True)
    var edits = studio.user_edits_since(mark)
    assert_equal(len(edits), 1)
    assert_true(edits[0].find("UserLamp").or_else(-1) >= 0)
    studio.shutdown()


def t1_f8_05_next_prompt_advances_mark_and_clears_reported_edits() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentCrate"}')
    mcp.select_client(0)

    studio._agent_turn_tx_mark = studio._next_tx_id
    assert_true(studio.undo())
    assert_true(len(studio.user_edits_since(studio._agent_turn_tx_mark)) >= 1)

    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Next prompt"
    studio.apply_agent_panel_action(run)
    assert_equal(len(studio.user_edits_since(studio._agent_turn_tx_mark)), 0)
    studio.shutdown()


def t1_f8_06_next_tx_id_strictly_monotonic_across_undo_redo() raises:
    var studio = _make_studio()
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"MonoA"}')
    mcp.select_client(0)
    var id_after_spawn = studio._next_tx_id
    assert_true(studio.undo())
    assert_true(studio.redo())
    var id_after_redo = studio._next_tx_id
    _ = studio.spawn_entity("MonoB", record_undo=True)
    assert_true(studio._next_tx_id > id_after_redo)
    assert_true(id_after_redo >= id_after_spawn)
    studio.shutdown()


# ============================================================================
# TIER 1: F9 (5 cases)
# ============================================================================

def t1_f9_01_reexport_agent_source_constants() raises:
    assert_equal(AGENT_SOURCE_NONE, 0)
    assert_equal(AGENT_SOURCE_ENV, 1)
    assert_equal(AGENT_SOURCE_TOML, 2)
    assert_equal(AGENT_SOURCE_PATH, 3)
    assert_equal(AGENT_SOURCE_OFF, 4)


def t1_f9_02_reexport_agent_choice_resolve_and_toml() raises:
    var root = _temp_root()
    var base = root + "/f9_t1_02"
    var proj = base + "/proj"
    var toml_path = proj + "/flint.toml"
    _ = make_dirs(proj)
    try:
        _write_text(toml_path, '[agent]\ncommand = "codex-acp --fast"\n')
        assert_equal(agent_command_from_toml('[agent]\ncommand = "codex-acp --fast"\n'), "codex-acp --fast")
        var c_toml = resolve_agent(proj, "", "/nonexistent_xyz")
        assert_equal(c_toml.source, AGENT_SOURCE_TOML)
        assert_true(c_toml.found())
        assert_true(c_toml.describe().byte_length() > 0)
        var c_off = resolve_agent(proj, "off", "/nonexistent_xyz")
        assert_equal(c_off.source, AGENT_SOURCE_OFF)
        assert_false(c_off.found())
    finally:
        _ = remove_file(toml_path)
        _rmdir(proj)
        _rmdir(base)
        _rmdir(root)


def t1_f9_03_reexport_find_on_path_is_executable_known_agents() raises:
    var root = _temp_root()
    var base = root + "/f9_t1_03"
    var bin_dir = base + "/bin"
    var exe = bin_dir + "/claude-agent-acp"
    _ = make_dirs(bin_dir)
    try:
        _write_text(exe, "#!/bin/sh\nexit 0\n")
        _chmod_x(exe)
        assert_true(is_executable(exe))
        assert_equal(find_on_path("claude-agent-acp", bin_dir), exe)
        var ka = known_agents()
        assert_true(len(ka) >= 4)
    finally:
        _ = remove_file(exe)
        _rmdir(bin_dir)
        _rmdir(base)
        _rmdir(root)


def t1_f9_04_reexport_resolve_agent_from_env() raises:
    var old_env = env_value("FLINT_AGENT")
    var root = _temp_root()
    var base = root + "/f9_env"
    var proj = base + "/proj"
    var toml_path = proj + "/flint.toml"
    _ = make_dirs(proj)
    try:
        _write_text(toml_path, '[agent]\ncommand = "toml-agent"\n')
        _setenv("FLINT_AGENT", "env-override-agent")
        var c = resolve_agent_from_env(proj)
        assert_equal(c.source, AGENT_SOURCE_ENV)
        assert_equal(c.command, "env-override-agent")
    finally:
        if old_env.byte_length() > 0:
            _setenv("FLINT_AGENT", old_env)
        else:
            _unsetenv("FLINT_AGENT")
        _ = remove_file(toml_path)
        _rmdir(proj)
        _rmdir(base)
        _rmdir(root)


def t1_f9_05_reexport_role_brief_and_session_preamble() raises:
    var b0 = role_brief(ROLE_SCENE_BUILDER)
    var b1 = role_brief(ROLE_GAMEPLAY_CODER)
    var b2 = role_brief(ROLE_LOOKDEV_ARTIST)
    var b3 = role_brief(ROLE_QA_PLAYTESTER)
    assert_true(b0 != b1 and b1 != b2 and b2 != b3)
    var pre = session_preamble(ROLE_GAMEPLAY_CODER, "/tmp/ws")
    assert_true(pre.find("TweakPanel").or_else(-1) >= 0)
    assert_true(pre.find("/tmp/ws").or_else(-1) >= 0)


# ============================================================================
# TIER 1: F10 (6 cases)
# ============================================================================

def t1_f10_01_compose_agent_prompt_verbatim_without_edits() raises:
    var studio = _make_studio()
    assert_equal(studio._agent_turn_tx_mark, UInt64(0))
    assert_equal(studio.compose_agent_prompt("Add fog", False), "Add fog")
    studio.shutdown()


def t1_f10_02_compose_agent_prompt_steering_and_user_edits() raises:
    var studio = _make_studio()
    studio._agent_turn_tx_mark = studio._next_tx_id
    _ = studio.spawn_entity("TorchPost", record_undo=True)
    var composed = studio.compose_agent_prompt("Fix it", True)
    assert_true(composed.find("[Steering]").or_else(-1) >= 0)
    assert_true(composed.find("[User edits]").or_else(-1) >= 0)
    assert_true(composed.find("TorchPost").or_else(-1) >= 0)
    assert_true(composed.find("Fix it").or_else(-1) >= 0)
    studio.shutdown()


def t1_f10_03_queue_prompt_action_and_auto_dispatch_on_done() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "First"
    studio.apply_agent_panel_action(run)

    var q = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q.agent_id = aid
    q.role = ROLE_SCENE_BUILDER
    q.text = "Queued second"
    studio.apply_agent_panel_action(q)
    assert_equal(studio.agent_runtime.followup_count(), 1)
    assert_true(_has_toast_title(studio, "Queued (1)"))

    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    assert_equal(studio.agent_runtime.followup_count(), 0)
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("Queued second").or_else(-1) >= 0)
    studio.shutdown()


def t1_f10_04_panel_keyboard_enter_and_shift_enter_flow() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var ag_r = studio.dock.find_panel("Agents")[3]
    var dl = UiDrawList()

    studio.agent_panel.prompt_focused = True
    var inp = InputState()
    inp.begin_frame()
    inp.text_input_utf8 = "Spawn lamp"
    inp.set_logical_key(257, True)
    var acts = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp, Float32(0.016), Float32(0.1),
    )
    assert_equal(len(acts), 1)
    assert_equal(acts[0].kind, PANEL_ACT_RUN_PROMPT)
    assert_equal(studio.agent_panel.prompt_text, "")
    studio.apply_agent_panel_action(acts[0])
    assert_true(studio.agent_runtime.acp.busy())

    studio.agent_panel.prompt_focused = True
    var inp2 = InputState()
    inp2.begin_frame()
    inp2.text_input_utf8 = "Then bake lighting"
    inp2.set_logical_key(340, True)
    inp2.set_logical_key(257, True)
    var acts2 = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp2, Float32(0.016), Float32(0.2),
    )
    assert_equal(len(acts2), 1)
    assert_equal(acts2[0].kind, PANEL_ACT_QUEUE_PROMPT)
    studio.apply_agent_panel_action(acts2[0])
    assert_equal(studio.agent_runtime.followup_count(), 1)
    _ = aid
    studio.shutdown()


def t1_f10_05_role_card_and_policy_switch_flow() raises:
    var studio = _make_studio(agent_ws=True)
    var sel = AgentPanelAction(PANEL_ACT_SELECT_OR_SPAWN_ROLE)
    sel.role = ROLE_GAMEPLAY_CODER
    studio.apply_agent_panel_action(sel)
    var sid = studio.agent_bus.selected_agent_id
    assert_true(sid != 0)
    var sidx = studio.agent_bus.find_session_index(sid)
    assert_equal(studio.agent_bus.sessions[sidx].role, ROLE_GAMEPLAY_CODER)

    var pol = AgentPanelAction(PANEL_ACT_SET_POLICY)
    pol.agent_id = sid
    pol.policy = APPROVAL_STEP
    studio.apply_agent_panel_action(pol)
    assert_equal(studio.agent_bus.sessions[sidx].approval_policy, APPROVAL_STEP)
    studio.shutdown()


def t1_f10_06_real_subprocess_mock_acp_spawn_and_turn() raises:
    var root = _temp_root()
    var sub_dir = root + "/mock_acp_sub"
    var script = sub_dir + "/mock_acp.sh"
    var stderr_log = sub_dir + "/stderr.log"
    _ = make_dirs(sub_dir)
    var studio = _make_studio(agent_ws=True)
    try:
        _write_text(
            script,
            '#!/bin/sh\n'
            + 'while IFS= read -r line; do\n'
            + '  case "$line" in\n'
            + '    *\\"initialize\\"*) printf \'{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\\n\' ;;\n'
            + '    *\\"session/new\\"*) printf \'{"jsonrpc":"2.0","id":2,"result":{"sessionId":"sub-1"}}\\n\' ;;\n'
            + '    *\\"session/prompt\\"*) printf \'{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\\n\' ;;\n'
            + '  esac\n'
            + 'done\n',
        )
        _chmod_x(script)

        var choice = AgentChoice(script, "SubMock", AGENT_SOURCE_ENV)
        studio.agent_runtime.configure_agent(choice, ".", "", "flint-studio", stderr_log)
        var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)

        var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
        run.agent_id = aid
        run.role = ROLE_SCENE_BUILDER
        run.text = "Hello subprocess"
        studio.apply_agent_panel_action(run)

        var si = studio.agent_bus.find_session_index(aid)
        var completed = False
        for _ in range(300):
            studio.poll_agent_runtime(Float32(0.016))
            if not studio.agent_bus.sessions[si].is_busy() and studio.agent_runtime.acp.state == ACP_READY:
                completed = True
                break
            _ = external_call["usleep", Int32](UInt32(10000))
        assert_true(completed, "mock ACP subprocess must complete initialize -> session/new -> session/prompt -> end_turn")
    finally:
        studio.agent_runtime.acp.stop()
        studio.shutdown()
        _ = remove_file(stderr_log)
        _ = remove_file(script)
        _rmdir(sub_dir)
        _rmdir(root)


# ============================================================================
# TIER 2: F3, F6, F7, F8, F9, F10 BOUNDARY CASES (30 cases)
# ============================================================================

def t2_f3_pie_stop_resets_tweaks_and_preserves_lz4_hash() raises:
    var studio = _make_studio()
    _ = studio.pie_tweaks.number("pie.fov", 60.0, 30.0, 110.0)
    assert_true(studio.pie_play())
    _send_key(studio, TWEAK_KEY_TOGGLE)
    studio.pie_tweaks.dragging = 0
    assert_true(studio.pie_tweaks.set("pie.fov", 85.0))
    assert_true(studio.pie_stop())
    assert_true(studio.pie.last_restore_verified)
    assert_false(studio.pie_tweaks.visible)
    assert_equal(studio.pie_tweaks.dragging, -1)
    assert_equal(studio.state_hash(), studio.pie.pre_play_hash)
    studio.shutdown()


def t2_f3_abort_pie_session_resets_tweaks() raises:
    var studio = _make_studio()
    _ = studio.pie_tweaks.number("pie.fov", 60.0, 30.0, 110.0)
    assert_true(studio.pie_play())
    studio.pie_tweaks.visible = True
    studio.pie_tweaks.dragging = 0
    studio._abort_pie_session()
    assert_equal(studio.pie.mode, PIE_STOPPED)
    assert_false(studio.pie_tweaks.visible)
    assert_equal(studio.pie_tweaks.dragging, -1)
    studio.shutdown()


def t2_f3_kbd_captured_blocks_f6_in_pie() raises:
    var studio = _make_studio()
    assert_true(studio.pie_play())
    studio.open_command_palette()
    assert_true(studio.command_palette.is_open)
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_false(studio.pie_tweaks.visible, "open command palette must block F6 pie_tweaks toggle")
    studio.command_palette.close()
    _ = studio.pie_stop()
    studio.shutdown()


def t2_f3_pie_tweaks_bounded_below_viewport_hud_reserved_top() raises:
    var dims = List[Tuple[Int, Int]]()
    dims.append((1280, 720))
    dims.append((640, 480))
    for i in range(len(dims)):
        var w = dims[i][0]
        var h = dims[i][1]
        var studio = _make_studio(w, h)
        for k in range(6):
            _ = studio.pie_tweaks.number("grp.k" + String(k), Float32(k), 0.0, 10.0)
        assert_true(studio.pie_play())
        studio.pie_tweaks.visible = True
        studio.render_editor_frame(w, h, dt=Float32(1.0 / 60.0))

        var vp = studio.dock.find_panel("Viewport")[3]
        var top_limit = Int(vp.y + studio.viewport_hud.reserved_top_px) - 2
        assert_true(studio.pie_tweaks.panel_y() >= top_limit, "pie_tweaks must sit below ViewportHud reserved_top_px")
        assert_true(studio.pie_tweaks.panel_x() >= Int(vp.x) - 2)
        assert_true(studio.pie_tweaks.panel_x() + studio.pie_tweaks.panel_width() <= Int(vp.x + vp.w) + 2)
        assert_true(studio.pie_tweaks.panel_y() + studio.pie_tweaks.panel_height() <= Int(vp.y + vp.h) + 2)
        _ = studio.pie_stop()
        studio.shutdown()


def t2_f3_hidpi_ui_scale_200_wants_mouse_at_and_input() raises:
    var studio = _make_studio(1280, 720)
    studio.set_ui_scale(Float32(2.0))
    _ = studio.pie_tweaks.toggle("pie.flag", False)
    _ = studio.pie_tweaks.toggle("pie.flag_lower", False)
    _ = studio.pie_tweaks.number("pie.gain", 1.0, 0.0, 10.0, 0.5)
    assert_true(studio.pie_play())
    _send_key(studio, TWEAK_KEY_TOGGLE)
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))

    var sc = studio.effective_ui_scale()
    assert_true(sc > Float32(1.5), "expected 2x effective_ui_scale")
    var px = studio.pie_tweaks.panel_x()
    var py = studio.pie_tweaks.panel_y()
    var pw = studio.pie_tweaks.panel_width()
    var ph = studio.pie_tweaks.panel_height()
    var phys_cx = Float32(px + pw // 2) * sc
    var phys_cy = Float32(py + ph // 2) * sc
    assert_true(studio.wants_mouse_at(phys_cx, phys_cy))
    assert_false(studio.wants_mouse_at(Float32(40.0), Float32(360.0)))

    # Exercise real mouse clicks/drags through process_editor_input across pie_tweaks rows
    # (including lower-half right-hand controls overlapping ViewportHud's giz_box at 1280x720 @ 2x).
    var ctrl_x_phys = Float32(px + pw - 24) * sc
    var rh = studio.pie_tweaks.row_height()
    var pad = 8 * studio.pie_tweaks.text_scale()
    var row_base = py + 2 * rh + pad
    var y_flag1_phys = Float32(row_base + rh + rh // 2) * sc
    var y_flag2_phys = Float32(row_base + 2 * rh + rh // 2) * sc
    assert_true(_send_mouse_click(studio, ctrl_x_phys, y_flag1_phys))
    assert_true(studio.pie_tweaks.on("pie.flag"), "2x HiDPI click via process_editor_input must toggle pie.flag")
    assert_true(_send_mouse_click(studio, ctrl_x_phys, y_flag2_phys))
    assert_true(
        studio.pie_tweaks.on("pie.flag_lower"),
        "2x HiDPI lower-half click via process_editor_input must toggle pie.flag_lower over ViewportHud giz_box",
    )

    var slider_y_phys = Float32(row_base + 3 * rh + rh // 2) * sc
    var slider_start_x = Float32(px + (pw * 3) // 5) * sc
    var slider_end_x = Float32(px + pw - 48) * sc
    var p_down = InputState()
    p_down.begin_frame()
    p_down.move_mouse(slider_start_x, slider_y_phys)
    p_down.set_mouse(0, True)
    assert_true(studio.process_editor_input(p_down, Float32(1.0 / 60.0)))
    var p_drag = InputState()
    p_drag.begin_frame()
    p_drag.move_mouse(slider_end_x, slider_y_phys)
    p_drag.set_mouse(0, True)
    assert_true(studio.process_editor_input(p_drag, Float32(1.0 / 60.0)))
    var p_up = InputState()
    p_up.begin_frame()
    p_up.move_mouse(slider_end_x, slider_y_phys)
    p_up.set_mouse(0, False)
    _ = studio.process_editor_input(p_up, Float32(1.0 / 60.0))
    assert_true(
        studio.pie_tweaks.get("pie.gain") > Float32(5.0),
        "2x HiDPI slider drag via process_editor_input must advance pie.gain",
    )

    _ = studio.pie_stop()
    studio.shutdown()


def t2_f3_pie_paused_allows_f6_tweak_toggle() raises:
    var studio = _make_studio()
    assert_true(studio.pie_play())
    assert_true(studio.pie_pause())
    assert_equal(studio.pie.mode, PIE_PAUSED)
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_true(studio.pie_tweaks.visible)
    assert_equal(studio.pie.mode, PIE_PAUSED)
    _ = studio.pie_stop()
    studio.shutdown()


def t2_f6_01_steer_no_agent_no_session_auto_creates_without_steering_toast() raises:
    var studio = _make_studio(agent_ws=True)
    assert_equal(len(studio.agent_bus.sessions), 0)
    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = 0
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Build"
    studio.apply_agent_panel_action(steer)
    assert_true(len(studio.agent_bus.sessions) >= 1)
    assert_true(_has_toast_title(studio, "No AI agent connected"))
    assert_false(_has_toast_title(studio, "Steering"))
    studio.shutdown()


def t2_f6_02_steer_configured_empty_text_no_steering_toast() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio, "MockAgent")

    # 1. Direct submit_prompt("", ...) returns -1 with no "Steering" toast, and
    #    PANEL_ACT_RUN_PROMPT with 0 edits + empty text (compose_agent_prompt("", False) == "")
    #    leaves ACP idle with no "Steering" toast.
    assert_equal(studio.compose_agent_prompt("", False), "")
    var rc_direct = studio.agent_runtime.submit_prompt(
        studio.agent_bus, aid, ROLE_SCENE_BUILDER, "", studio.toast_mgr, 0.0
    )
    assert_equal(rc_direct, -1)
    assert_false(_has_toast_title(studio, "Steering"))

    var run_empty = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run_empty.agent_id = aid
    run_empty.role = ROLE_SCENE_BUILDER
    run_empty.text = ""
    studio.apply_agent_panel_action(run_empty)
    assert_false(studio.agent_runtime.acp.busy())
    assert_equal(studio.agent_runtime.pending_prompt, "")
    assert_false(_has_toast_title(studio, "Steering"))
    studio.agent_bus.end_turn(aid, "empty", 0.0)

    # 2. While busy with empty prompt_text = "", AgentMissionControlPanel.render_and_update
    #    does NOT emit PANEL_ACT_STEER or PANEL_ACT_RUN_PROMPT on Enter or button click.
    var run_busy = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run_busy.agent_id = aid
    run_busy.role = ROLE_SCENE_BUILDER
    run_busy.text = "Active turn"
    studio.apply_agent_panel_action(run_busy)
    assert_true(studio.agent_runtime.acp.busy())

    var ag_r = studio.dock.find_panel("Agents")[3]
    var dl = UiDrawList()
    studio.agent_panel.prompt_focused = True
    studio.agent_panel.prompt_text = ""

    var inp_enter = InputState()
    inp_enter.begin_frame()
    inp_enter.set_logical_key(257, True)
    var acts_enter = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp_enter, Float32(0.016), Float32(0.1),
    )
    for ai in range(len(acts_enter)):
        assert_true(acts_enter[ai].kind != PANEL_ACT_STEER)
        assert_true(acts_enter[ai].kind != PANEL_ACT_RUN_PROMPT)
    assert_equal(len(acts_enter), 0)

    var inner_w = max(Float32(96.0), ag_r.w - Float32(16.0))
    var prompt_w = max(Float32(60.0), inner_w - Float32(64.0) - Float32(6.0))
    var run_btn_cx = ag_r.x + Float32(8.0) + prompt_w + Float32(6.0) + Float32(32.0)
    var run_btn_cy = ag_r.y + Float32(8.0) + Float32(81.0) + Float32(30.0) + Float32(14.0)
    var inp_click = InputState()
    inp_click.begin_frame()
    inp_click.move_mouse(run_btn_cx, run_btn_cy)
    inp_click.set_mouse(0, True)
    var acts_click = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp_click, Float32(0.016), Float32(0.2),
    )
    assert_equal(len(acts_click), 1)
    assert_equal(acts_click[0].kind, PANEL_ACT_CANCEL_TURN)
    for ai in range(len(acts_click)):
        assert_true(acts_click[ai].kind != PANEL_ACT_STEER)
        assert_true(acts_click[ai].kind != PANEL_ACT_RUN_PROMPT)
    assert_false(_has_toast_title(studio, "Steering"))
    studio.shutdown()


def t2_f6_03_steer_bad_binary_no_steering_toast() raises:
    # 1. Synchronous -1 causes (unconfigured agent / empty prompt) produce no Steering toast
    var s_sync = _make_studio(agent_ws=True)
    var steer_unconf = AgentPanelAction(PANEL_ACT_STEER)
    steer_unconf.role = ROLE_SCENE_BUILDER
    steer_unconf.text = "Steer unconfigured"
    s_sync.apply_agent_panel_action(steer_unconf)
    assert_false(_has_toast_title(s_sync, "Steering"))
    s_sync.shutdown()

    # 2. Dead/nonexistent binary fails asynchronously via poll_agent_runtime ("did not start"),
    # clears pending_prompt, ends busy turn, and allows clean recovery
    var studio = _make_studio(agent_ws=True)
    studio.agent_runtime.configure_agent(
        AgentChoice("/nonexistent_dir_xyz/bad-acp", "Ghost", AGENT_SOURCE_ENV),
        ".",
        "",
        "flint-studio",
    )
    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Steer fail"
    studio.apply_agent_panel_action(steer)
    for _ in range(200):
        studio.poll_agent_runtime(Float32(0.016))
        if studio.agent_runtime.pending_prompt.byte_length() == 0:
            break
        _ = external_call["usleep", Int32](UInt32(10000))
    assert_equal(studio.agent_runtime.pending_prompt, "")
    assert_true(_has_toast_title(studio, "did not start"))
    var si = studio.agent_bus.find_session_index(aid)
    assert_false(studio.agent_bus.sessions[si].is_busy())
    assert_false(studio.agent_runtime.acp.active())

    # Clean recovery with valid headless ACP
    var aid2 = _setup_ready_headless_acp(studio, "RecoverAgent")
    var ok_steer = AgentPanelAction(PANEL_ACT_STEER)
    ok_steer.agent_id = aid2
    ok_steer.role = ROLE_SCENE_BUILDER
    ok_steer.text = "Recovered steer"
    studio.apply_agent_panel_action(ok_steer)
    assert_true(_has_toast_title(studio, "Steering RecoverAgent"))
    studio.shutdown()


def t2_f6_04_double_steer_rapid_succession_tracks_swallow_done() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio, "MockAgent")
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Base"
    studio.apply_agent_panel_action(run)

    var s1 = AgentPanelAction(PANEL_ACT_STEER)
    s1.agent_id = aid
    s1.role = ROLE_SCENE_BUILDER
    s1.text = "Steer A"
    studio.apply_agent_panel_action(s1)

    var s2 = AgentPanelAction(PANEL_ACT_STEER)
    s2.agent_id = aid
    s2.role = ROLE_SCENE_BUILDER
    s2.text = "Steer B"
    studio.apply_agent_panel_action(s2)

    assert_true(studio.agent_runtime.pending_prompt.find("Steer B").or_else(-1) >= 0)
    assert_equal(studio.agent_runtime.swallow_done, 1)

    _ = studio.agent_runtime.acp.take_outbound_log()
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    studio.poll_agent_runtime(Float32(0.016))
    assert_equal(studio.agent_runtime.swallow_done, 0)
    assert_equal(studio.agent_runtime.pending_prompt, "")
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("Steer B").or_else(-1) >= 0)
    assert_true(sent.find("Steer A").or_else(-1) < 0)
    var si = studio.agent_bus.find_session_index(aid)
    assert_true(studio.agent_bus.sessions[si].is_busy())

    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    assert_false(studio.agent_bus.sessions[si].is_busy())
    studio.shutdown()


def t2_f6_05_steer_while_starting_queues_pending_prompt() raises:
    var studio = _make_studio(agent_ws=True)
    studio.agent_runtime.configure_agent(AgentChoice("mock-acp", "MockAgent", AGENT_SOURCE_ENV), ".", "", "flint-studio")
    var aid = studio.agent_runtime.start_acp_headless(studio.agent_bus, ROLE_SCENE_BUILDER, ".", 0.0)
    assert_equal(studio.agent_runtime.acp.state, ACP_STARTING)

    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Early steer"
    studio.apply_agent_panel_action(steer)
    assert_true(studio.agent_runtime.pending_prompt.find("[Steering]").or_else(-1) >= 0)
    assert_true(studio.agent_runtime.pending_prompt.find("Early steer").or_else(-1) >= 0)

    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-early"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    studio.poll_agent_runtime(Float32(0.016))
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("Early steer").or_else(-1) >= 0)
    studio.shutdown()


def t2_f7_01_empty_prompt_preserves_mark() raises:
    # 1. With "KeepEdit" in undo_stack, empty prompt_text = "" in AgentMissionControlPanel
    #    does not emit PANEL_ACT_RUN_PROMPT (Enter or Run click), and direct submit_prompt
    #    with "" returns -1 while preserving _agent_turn_tx_mark == 1.
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    _ = studio.spawn_entity("KeepEdit", record_undo=True)
    studio._agent_turn_tx_mark = UInt64(1)

    var ag_r = studio.dock.find_panel("Agents")[3]
    var dl = UiDrawList()
    studio.agent_panel.prompt_focused = True
    studio.agent_panel.prompt_text = ""

    var inp_enter = InputState()
    inp_enter.begin_frame()
    inp_enter.set_logical_key(257, True)
    var acts_enter = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp_enter, Float32(0.016), Float32(0.1),
    )
    assert_equal(len(acts_enter), 0)

    var inner_w = max(Float32(96.0), ag_r.w - Float32(16.0))
    var prompt_w = max(Float32(60.0), inner_w - Float32(64.0) - Float32(6.0))
    var run_btn_cx = ag_r.x + Float32(8.0) + prompt_w + Float32(6.0) + Float32(32.0)
    var run_btn_cy = ag_r.y + Float32(8.0) + Float32(81.0) + Float32(30.0) + Float32(14.0)
    var inp_click = InputState()
    inp_click.begin_frame()
    inp_click.move_mouse(run_btn_cx, run_btn_cy)
    inp_click.set_mouse(0, True)
    var acts_click = studio.agent_panel.render_and_update(
        dl, studio.agent_bus, studio.studio_theme, -1, SdfFont(),
        ag_r.x, ag_r.y, ag_r.w, ag_r.h, inp_click, Float32(0.016), Float32(0.2),
    )
    assert_equal(len(acts_click), 0)

    var rc_empty = studio.agent_runtime.submit_prompt(
        studio.agent_bus, aid, ROLE_SCENE_BUILDER, "", studio.toast_mgr, 0.0
    )
    assert_equal(rc_empty, -1)
    assert_equal(studio._agent_turn_tx_mark, UInt64(1))
    assert_equal(len(studio.user_edits_since(studio._agent_turn_tx_mark)), 1)
    studio.shutdown()

    # 2. Through apply_agent_panel_action(PANEL_ACT_RUN_PROMPT) with 0 edits + empty text
    #    (compose_agent_prompt("", False) == "" -> submit_prompt returns -1), non-zero mark is preserved.
    var s2 = _make_studio(agent_ws=True)
    var aid2 = _setup_ready_headless_acp(s2)
    s2._agent_turn_tx_mark = UInt64(5)
    assert_equal(s2.compose_agent_prompt("", False), "")
    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid2
    run.role = ROLE_SCENE_BUILDER
    run.text = ""
    s2.apply_agent_panel_action(run)
    assert_equal(s2._agent_turn_tx_mark, UInt64(5))
    s2.shutdown()


def t2_f7_02_busy_reject_preserves_mark_across_3_edits() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Busy turn"
    studio.apply_agent_panel_action(r1)
    var mark = studio._agent_turn_tx_mark

    _ = studio.spawn_entity("E1", record_undo=True)
    _ = studio.spawn_entity("E2", record_undo=True)
    _ = studio.spawn_entity("E3", record_undo=True)

    var r2 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r2.agent_id = aid
    r2.role = ROLE_SCENE_BUILDER
    r2.text = "Rejected while busy"
    studio.apply_agent_panel_action(r2)
    assert_equal(studio._agent_turn_tx_mark, mark)
    assert_equal(len(studio.user_edits_since(studio._agent_turn_tx_mark)), 3)
    studio.shutdown()


def t2_f7_03_failed_acp_start_preserves_mark() raises:
    # 1. Synchronous -1 (busy ACP non-steering prompt) preserves non-zero mark & user edit
    var s_sync = _make_studio(agent_ws=True)
    var aid_sync = _setup_ready_headless_acp(s_sync)
    var r_busy = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r_busy.agent_id = aid_sync
    r_busy.role = ROLE_SCENE_BUILDER
    r_busy.text = "Active turn"
    s_sync.apply_agent_panel_action(r_busy)
    var kept_mark = s_sync._agent_turn_tx_mark
    _ = s_sync.spawn_entity("EditSurvives", record_undo=True)
    var r_rej = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r_rej.agent_id = aid_sync
    r_rej.role = ROLE_SCENE_BUILDER
    r_rej.text = "Sync -1 while busy"
    s_sync.apply_agent_panel_action(r_rej)
    assert_equal(s_sync._agent_turn_tx_mark, kept_mark)
    assert_equal(len(s_sync.user_edits_since(s_sync._agent_turn_tx_mark)), 1)
    s_sync.shutdown()

    # 2. Asynchronous dead/nonexistent binary failure via poll_agent_runtime ("did not start")
    var studio = _make_studio(agent_ws=True)
    studio.agent_runtime.configure_agent(
        AgentChoice("/nonexistent_xyz/acp", "Bad", AGENT_SOURCE_ENV), ".", "", "flint-studio"
    )
    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var r = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r.agent_id = aid
    r.role = ROLE_SCENE_BUILDER
    r.text = "Fail start"
    studio.apply_agent_panel_action(r)
    for _ in range(200):
        studio.poll_agent_runtime(Float32(0.016))
        if studio.agent_runtime.pending_prompt.byte_length() == 0:
            break
        _ = external_call["usleep", Int32](UInt32(10000))
    assert_equal(studio.agent_runtime.pending_prompt, "")
    assert_true(_has_toast_title(studio, "did not start"))
    var si = studio.agent_bus.find_session_index(aid)
    assert_false(studio.agent_bus.sessions[si].is_busy())

    # Clean recovery
    _ = studio.spawn_entity("EditAfterAsyncFail", record_undo=True)
    var aid2 = _setup_ready_headless_acp(studio, "Recovered")
    var r_ok = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r_ok.agent_id = aid2
    r_ok.role = ROLE_SCENE_BUILDER
    r_ok.text = "Recover turn"
    studio.apply_agent_panel_action(r_ok)
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("EditAfterAsyncFail").or_else(-1) >= 0)
    studio.shutdown()


def t2_f7_04_unconfigured_agent_preserves_nonzero_mark() raises:
    var studio = _make_studio(agent_ws=True)
    _ = studio.spawn_entity("Earlier", record_undo=True)
    studio._agent_turn_tx_mark = studio._next_tx_id
    var mark = studio._agent_turn_tx_mark
    _ = studio.spawn_entity("Later", record_undo=True)

    var r = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r.role = ROLE_SCENE_BUILDER
    r.text = "No agent"
    studio.apply_agent_panel_action(r)
    assert_equal(studio._agent_turn_tx_mark, mark)
    assert_equal(len(studio.user_edits_since(mark)), 1)
    studio.shutdown()


def t2_f7_05_starting_then_failed_flush_keeps_later_edits() raises:
    var studio = _make_studio(agent_ws=True)
    studio.agent_runtime.configure_agent(
        AgentChoice("/nonexistent_dir_xyz/exit-acp", "ExitMock", AGENT_SOURCE_ENV),
        ".", "", "flint-studio",
    )
    var aid = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Start and fail"
    studio.apply_agent_panel_action(r1)
    for _ in range(200):
        studio.poll_agent_runtime(Float32(0.016))
        if studio.agent_runtime.pending_prompt.byte_length() == 0:
            break
        _ = external_call["usleep", Int32](UInt32(10000))

    var mark_after_fail = studio._agent_turn_tx_mark
    _ = studio.spawn_entity("PostFailEdit", record_undo=True)
    assert_equal(len(studio.user_edits_since(mark_after_fail)), 1)
    studio.shutdown()


def t2_f8_01_zero_mark_always_returns_empty() raises:
    var studio = _make_studio()
    _ = studio.spawn_entity("ZeroMarkTest", record_undo=True)
    assert_equal(len(studio.user_edits_since(UInt64(0))), 0)
    studio.shutdown()


def t2_f8_02_limit_zero_and_truncation_header() raises:
    var studio = _make_studio()
    var mark = studio._next_tx_id
    for i in range(3):
        _ = studio.spawn_entity("E" + String(i), record_undo=True)
    var lim0 = studio.user_edits_since(mark, limit=0)
    assert_equal(len(lim0), 1)
    assert_equal(lim0[0], "3 earlier edits")

    for i in range(12):
        _ = studio.spawn_entity("Extra" + String(i), record_undo=True)
    var lim12 = studio.user_edits_since(mark, limit=12)
    assert_equal(len(lim12), 13)
    assert_equal(lim12[0], "3 earlier edits")
    studio.shutdown()


def t2_f8_03_user_undo_redo_all_3_tx_types_spawn_despawn_patch() raises:
    var studio = _make_studio()
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    var r_spawn = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentTri"}')
    assert_true(r_spawn.find('"ok":true').or_else(-1) >= 0, "ecs.spawn_entity failed: " + r_spawn)
    var eid = len(studio.entities) - 1
    var r_xform = _mcp_init_and_call(mcp, studio, assets, pool, "entity.set_transform", '{"entity_id":' + String(eid) + ',"position":[3.0,1.0,0.0]}')
    assert_true(r_xform.find('"ok":true').or_else(-1) >= 0, "entity.set_transform failed: " + r_xform)
    var r_despawn = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.despawn_entity", '{"entity_id":' + String(eid) + "}")
    assert_true(r_despawn.find('"ok":true').or_else(-1) >= 0, "ecs.despawn_entity failed: " + r_despawn)
    mcp.select_client(0)

    # User undoes all 3 agent edits (despawn, patch, spawn)
    var mark = studio._next_tx_id
    assert_true(studio.undo())
    assert_true(studio.undo())
    assert_true(studio.undo())
    var edits_undo = studio.user_edits_since(mark)
    assert_true(len(edits_undo) >= 3)

    # User redoes all 3
    var mark2 = studio._next_tx_id
    assert_true(studio.redo())
    assert_true(studio.redo())
    assert_true(studio.redo())
    var edits_redo = studio.user_edits_since(mark2)
    assert_true(len(edits_redo) >= 3)
    studio.shutdown()


def t2_f8_04_user_undo_of_own_edit_not_reported_redo_restores() raises:
    var studio = _make_studio()
    var mark = studio._next_tx_id
    _ = studio.spawn_entity("UserOnly", record_undo=True)
    assert_equal(len(studio.user_edits_since(mark)), 1)
    assert_true(studio.undo())
    assert_equal(len(studio.user_edits_since(mark)), 0)
    assert_true(studio.redo())
    assert_equal(len(studio.user_edits_since(mark)), 1)
    studio.shutdown()


def t2_f8_05_mcp_agent_undo_redo_never_reported_as_user_edit() raises:
    var studio = _make_studio()
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentUndoSelf"}')
    var mark = studio._next_tx_id
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "studio.undo_redo", '{"action":"undo"}')
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "studio.undo_redo", '{"action":"redo"}')
    mcp.select_client(0)
    assert_equal(len(studio.user_edits_since(mark)), 0)
    studio.shutdown()


def t2_f8_06_despawned_entity_formats_cleanly_without_crash() raises:
    var studio = _make_studio()
    var mark = studio._next_tx_id
    var eid = studio.spawn_entity("TempProp", record_undo=True)
    assert_true(studio.despawn_entity(eid, record_undo=True))
    var edits = studio.user_edits_since(mark)
    assert_equal(len(edits), 2)
    assert_true(edits[1].find("Despawn").or_else(-1) >= 0)
    studio.shutdown()


def t2_f9_01_resolve_agent_full_priority_chain() raises:
    var root = _temp_root()
    var base = root + "/f9_prio"
    var bin_dir = base + "/bin"
    var proj_dir = base + "/proj"
    var toml_path = proj_dir + "/flint.toml"
    var gemini = bin_dir + "/gemini"
    var claude = bin_dir + "/claude-agent-acp"
    _ = make_dirs(bin_dir)
    _ = make_dirs(proj_dir)
    _ = remove_file(toml_path)
    try:
        _write_text(gemini, "#!/bin/sh\nexit 0\n")
        _write_text(claude, "#!/bin/sh\nexit 0\n")
        _chmod_x(gemini)
        _chmod_x(claude)

        var c1 = resolve_agent(proj_dir, "", bin_dir)
        assert_equal(c1.source, AGENT_SOURCE_PATH)
        assert_equal(c1.command, claude)

        _write_text(toml_path, '[agent]\ncommand = "toml-cmd"\n')
        var c2 = resolve_agent(proj_dir, "", bin_dir)
        assert_equal(c2.source, AGENT_SOURCE_TOML)
        assert_equal(c2.command, "toml-cmd")

        var c3 = resolve_agent(proj_dir, "env-cmd", bin_dir)
        assert_equal(c3.source, AGENT_SOURCE_ENV)
        assert_equal(c3.command, "env-cmd")
    finally:
        _ = remove_file(toml_path)
        _ = remove_file(gemini)
        _ = remove_file(claude)
        _rmdir(bin_dir)
        _rmdir(proj_dir)
        _rmdir(base)
        _rmdir(root)


def t2_f9_02_flint_agent_disable_values_whitespace() raises:
    var root = _temp_root()
    var base = root + "/f9_off"
    var proj_dir = base + "/proj"
    var toml_path = proj_dir + "/flint.toml"
    _ = make_dirs(proj_dir)
    try:
        _write_text(toml_path, '[agent]\ncommand = "toml-cmd"\n')
        var offs = List[String]()
        offs.append("off")
        offs.append("0")
        offs.append("none")
        offs.append(" off ")
        for i in range(len(offs)):
            var c = resolve_agent(proj_dir, offs[i], "")
            assert_equal(c.source, AGENT_SOURCE_OFF)
            assert_false(c.found())
    finally:
        _ = remove_file(toml_path)
        _rmdir(proj_dir)
        _rmdir(base)
        _rmdir(root)


def t2_f9_03_whitespace_flint_agent_falls_through() raises:
    var root = _temp_root()
    var base = root + "/f9_ws"
    var proj_dir = base + "/proj"
    var toml_path = proj_dir + "/flint.toml"
    _ = make_dirs(proj_dir)
    try:
        _write_text(toml_path, '[agent]\ncommand = "toml-fallthrough"\n')
        var c = resolve_agent(proj_dir, "   ", "")
        assert_equal(c.source, AGENT_SOURCE_TOML)
        assert_equal(c.command, "toml-fallthrough")
    finally:
        _ = remove_file(toml_path)
        _rmdir(proj_dir)
        _rmdir(base)
        _rmdir(root)


def t2_f9_04_agent_command_from_toml_comments_and_sections() raises:
    assert_equal(agent_command_from_toml('[other]\ncommand = "wrong"\n[agent] # sec\ncommand = \'ok-cmd\' # cmt\n'), "ok-cmd")
    assert_equal(agent_command_from_toml('[agent]\n# command = "commented"\n'), "")
    assert_equal(agent_command_from_toml(""), "")


def t2_f9_05_find_on_path_nonexec_and_empty_segments() raises:
    var root = _temp_root()
    var base = root + "/f9_path"
    var d1 = base + "/d1"
    var d2 = base + "/d2"
    var nonexec = d1 + "/my-tool"
    var exec_file = d2 + "/my-tool"
    _ = make_dirs(d1)
    _ = make_dirs(d2)
    try:
        _write_text(nonexec, "#!/bin/sh\n")
        _write_text(exec_file, "#!/bin/sh\n")
        var owned = nonexec
        _ = external_call["chmod", Int32](owned.as_c_string_span(), UInt32(0o644))
        _chmod_x(exec_file)

        assert_equal(find_on_path("", d2), "")
        assert_equal(find_on_path("my-tool", "::" + d1 + "::" + d2 + ":"), exec_file)
        assert_equal(find_on_path(exec_file, ""), exec_file)
    finally:
        _ = remove_file(nonexec)
        _ = remove_file(exec_file)
        _rmdir(d1)
        _rmdir(d2)
        _rmdir(base)
        _rmdir(root)


def t2_f9_06_role_brief_unknown_and_session_preamble_empty_root() raises:
    var rb = role_brief(255)
    assert_true(rb.byte_length() > 0)
    var sp = session_preamble(ROLE_SCENE_BUILDER, "")
    assert_true(sp.find(".").or_else(-1) >= 0)


def t2_f10_04_compose_prompt_empty_and_dead_entities_safe() raises:
    var studio = _make_studio()
    studio._agent_turn_tx_mark = studio._next_tx_id
    var eid = studio.spawn_entity("DeadSoon", record_undo=True)
    _ = studio.despawn_entity(eid, record_undo=True)
    var p = studio.compose_agent_prompt("", True)
    assert_true(p.find("[Steering]").or_else(-1) >= 0)
    assert_true(p.find("[User edits]").or_else(-1) >= 0)
    studio.shutdown()


def t2_f10_05_studio_render_determinism_with_queued_and_active_agent() raises:
    var s1 = _make_studio(640, 360, agent_ws=True)
    var aid1 = _setup_ready_headless_acp(s1)
    var q1 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q1.agent_id = aid1
    q1.role = ROLE_SCENE_BUILDER
    q1.text = "Queued item"
    s1.apply_agent_panel_action(q1)
    s1.render_editor_frame(640, 360, dt=Float32(0.0))
    s1.render_editor_frame(640, 360, dt=Float32(0.0))
    var cnt1 = s1.ui_ctx.draw_list.count()
    var h1 = _hash_pixels(s1.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0].readback_pixels())
    s1.shutdown()

    var s2 = _make_studio(640, 360, agent_ws=True)
    var aid2 = _setup_ready_headless_acp(s2)
    var q2 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q2.agent_id = aid2
    q2.role = ROLE_SCENE_BUILDER
    q2.text = "Queued item"
    s2.apply_agent_panel_action(q2)
    s2.render_editor_frame(640, 360, dt=Float32(0.0))
    s2.render_editor_frame(640, 360, dt=Float32(0.0))
    var cnt2 = s2.ui_ctx.draw_list.count()
    var h2 = _hash_pixels(s2.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0].readback_pixels())
    s2.shutdown()

    assert_equal(cnt1, cnt2)
    assert_equal(h1, h2)


# ============================================================================
# TIER 3: CROSS-FEATURE PAIRWISE INTERACTIONS (10 cases)
# ============================================================================

def t3_f1_f3_studio_pie_tweaks_sdf_and_bitmap_render() raises:
    var studio = _make_studio(1280, 720)
    _ = studio.pie_tweaks.number("pie.zoom", 1.0, 0.2, 4.0, 0.1)
    _ = studio.pie_tweaks.toggle("pie.debug", False)
    assert_true(studio.pie_play())
    _send_key(studio, TWEAK_KEY_TOGGLE)

    var ui_bmp = UiDrawList()
    emit_studio_ui_draw_list(ui_bmp, studio, -1, SdfFont(), 1280, 720)
    assert_equal(len(ui_bmp.clip_stack), 0)

    var sdf = _load_sdf_font()
    var ui_sdf = UiDrawList()
    emit_studio_ui_draw_list(ui_sdf, studio, 0, sdf, 1280, 720)
    assert_equal(len(ui_sdf.clip_stack), 0)
    var glyphs = 0
    for i in range(ui_sdf.count()):
        if (ui_sdf.prims[i].header & UInt32(0xF)) == PRIM_GLYPH:
            glyphs += 1
    assert_true(glyphs > 0)
    _ = studio.pie_stop()
    studio.shutdown()


def t3_f2_f3_scaffold_project_loaded_in_studio_pie() raises:
    var studio = _make_studio(1280, 720)
    var pre_e = studio.spawn_entity("ScaffoldHero", position=Vec3(0.0, 2.0, 0.0), mass=1.0, record_undo=False)
    assert_true(pre_e >= 0)
    _ = studio.pie_tweaks.number("camera.dist", 8.0, 2.0, 25.0)
    assert_true(studio.pie_play())
    var pre_hash = studio.pie.pre_play_hash
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_true(studio.pie_tweaks.visible)
    _send_key(studio, TWEAK_KEY_TOGGLE, shift=True)
    assert_equal(studio.pie.mode, PIE_PAUSED)
    _ = studio.pie_step(3, Float32(1.0 / 60.0))
    assert_true(studio.pie_stop())
    assert_equal(studio.state_hash(), pre_hash)
    assert_false(studio.pie_tweaks.visible)
    studio.shutdown()


def t3_02_f4_f7_cancel_and_reprompt_preserves_user_edits_mark() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Turn 1"
    studio.apply_agent_panel_action(r1)
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    _ = studio.agent_runtime.acp.take_outbound_log()

    _ = studio.spawn_entity("UserBridge", record_undo=True)
    var r2 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r2.agent_id = aid
    r2.role = ROLE_SCENE_BUILDER
    r2.text = "Turn 2"
    studio.apply_agent_panel_action(r2)
    var cancel_act = AgentPanelAction(PANEL_ACT_CANCEL_TURN)
    cancel_act.agent_id = aid
    studio.apply_agent_panel_action(cancel_act)

    _ = studio.spawn_entity("AfterCancelUser", record_undo=True)
    var r3 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r3.agent_id = aid
    r3.role = ROLE_SCENE_BUILDER
    r3.text = "Turn 3"
    studio.apply_agent_panel_action(r3)
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    studio.poll_agent_runtime(Float32(0.016))

    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("AfterCancelUser").or_else(-1) >= 0)
    assert_true(sent.find("Turn 3").or_else(-1) >= 0)
    var si = studio.agent_bus.find_session_index(aid)
    assert_true(studio.agent_bus.sessions[si].is_busy())
    studio.shutdown()


def t3_03_f5_f10_queue_two_remove_one_auto_dispatch_with_edits() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Turn 1"
    studio.apply_agent_panel_action(r1)

    var q0 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q0.agent_id = aid
    q0.role = ROLE_SCENE_BUILDER
    q0.text = "Drop me"
    studio.apply_agent_panel_action(q0)

    var q1 = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q1.agent_id = aid
    q1.role = ROLE_SCENE_BUILDER
    q1.text = "Keep me"
    studio.apply_agent_panel_action(q1)

    var rem = AgentPanelAction(PANEL_ACT_REMOVE_QUEUED_PROMPT)
    rem.step_index = 0
    studio.apply_agent_panel_action(rem)
    assert_equal(studio.agent_runtime.followup_count(), 1)

    _ = studio.spawn_entity("UserFence", record_undo=True)
    _ = studio.agent_runtime.acp.take_outbound_log()
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("Keep me").or_else(-1) >= 0)
    assert_true(sent.find("Drop me").or_else(-1) < 0)
    assert_true(sent.find("UserFence").or_else(-1) >= 0)
    studio.shutdown()


def t3_04_f6_f7_failed_steer_preserves_mark_then_valid_steer_delivers() raises:
    var studio = _make_studio(agent_ws=True)
    var aid0 = studio.agent_bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    _ = studio.spawn_entity("MovedStatue", record_undo=True)
    var m1 = UInt64(1)
    studio._agent_turn_tx_mark = m1

    # 1. Synchronous failure while agent is unconfigured (not agent_configured()):
    #    preserves _agent_turn_tx_mark == m1 and emits no "Steering" toast.
    var bad_steer = AgentPanelAction(PANEL_ACT_STEER)
    bad_steer.agent_id = aid0
    bad_steer.role = ROLE_SCENE_BUILDER
    bad_steer.text = "Steer without agent"
    studio.apply_agent_panel_action(bad_steer)
    assert_equal(studio._agent_turn_tx_mark, m1)
    assert_false(_has_toast_title(studio, "Steering"))
    assert_true(_has_toast_title(studio, "No AI agent connected"))

    # 2. Configure MockAgent and execute valid PANEL_ACT_STEER:
    #    pushes "Steering MockAgent" toast and carries [Steering] + [User edits] for MovedStatue.
    var aid = _setup_ready_headless_acp(studio, "MockAgent")
    var good_steer = AgentPanelAction(PANEL_ACT_STEER)
    good_steer.agent_id = aid
    good_steer.role = ROLE_SCENE_BUILDER
    good_steer.text = "Valid redirect"
    studio.apply_agent_panel_action(good_steer)
    assert_true(_has_toast_title(studio, "Steering MockAgent"))
    var delivered = studio.agent_runtime.pending_prompt + _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(delivered.find("[Steering]").or_else(-1) >= 0)
    assert_true(delivered.find("[User edits]").or_else(-1) >= 0)
    assert_true(delivered.find("MovedStatue").or_else(-1) >= 0)
    assert_true(delivered.find("Valid redirect").or_else(-1) >= 0)
    assert_true(studio._agent_turn_tx_mark > m1)
    studio.shutdown()


def t3_05_f6_f8_steer_carries_undone_agent_spawn_in_user_edits() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio, "MockAgent")
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentColumn"}')
    mcp.select_client(0)

    studio._agent_turn_tx_mark = studio._next_tx_id
    assert_true(studio.undo())

    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Use lighter arches"
    studio.apply_agent_panel_action(steer)
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("[Steering]").or_else(-1) >= 0)
    assert_true(sent.find("[User edits]").or_else(-1) >= 0)
    studio.shutdown()


def t3_06_f7_f8_failed_run_preserves_undone_agent_edit_for_next_turn() raises:
    var studio = _make_studio(agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"AgentGate"}')
    mcp.select_client(0)

    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Working turn"
    studio.apply_agent_panel_action(r1)

    assert_true(studio.undo())  # Wait: undo while not PIE_STOPPED works; agent turn doesn't enter PIE
    var rej = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    rej.agent_id = aid
    rej.role = ROLE_SCENE_BUILDER
    rej.text = "Busy fail"
    studio.apply_agent_panel_action(rej)

    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    _ = studio.agent_runtime.acp.take_outbound_log()

    var r2 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r2.agent_id = aid
    r2.role = ROLE_SCENE_BUILDER
    r2.text = "Followup"
    studio.apply_agent_panel_action(r2)
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("[User edits]").or_else(-1) >= 0)
    studio.shutdown()


def t3_07_f8_f10_multi_agent_interleaved_undo_redo_compose() raises:
    var studio = _make_studio(agent_ws=True)
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"Agent1Box"}')
    mcp.select_client(0)
    var eid = len(studio.entities) - 1

    studio._agent_turn_tx_mark = studio._next_tx_id
    var cur = studio.entities[eid].copy()
    cur.translation = Vec3(4.0, 0.0, 0.0)
    assert_true(studio.commit_node_edit(eid, cur^, "User Move"))
    assert_true(studio.undo())  # undoes User Move
    assert_true(studio.undo())  # undoes Agent1Box spawn
    assert_true(studio.redo())  # redoes Agent1Box spawn

    var edits = studio.user_edits_since(studio._agent_turn_tx_mark)
    assert_true(len(edits) >= 1)
    var composed = studio.compose_agent_prompt("Agent 2 inspect", False)
    assert_true(composed.find("[User edits]").or_else(-1) >= 0)
    studio.shutdown()


def t3_08_f9_f6_resolve_agent_off_vs_toml_steer_toast_behavior() raises:
    var root = _temp_root()
    var base = root + "/t3_f9_f6"
    var bin_dir = base + "/bin"
    var proj_dir = base + "/proj"
    var mock = bin_dir + "/mock-steer-acp"
    var toml_path = proj_dir + "/flint.toml"
    _ = make_dirs(bin_dir)
    _ = make_dirs(proj_dir)
    var s1 = _make_studio(agent_ws=True)
    var s2 = _make_studio(agent_ws=True)
    try:
        _write_text(mock, "#!/bin/sh\nsleep 2\n")
        _chmod_x(mock)
        _write_text(toml_path, '[agent]\ncommand = "../bin/mock-steer-acp"\n')

        var c_off = resolve_agent(proj_dir, "off", "")
        assert_false(c_off.found())
        var steer1 = AgentPanelAction(PANEL_ACT_STEER)
        steer1.text = "Try off"
        s1.apply_agent_panel_action(steer1)
        assert_true(_has_toast_title(s1, "No AI agent connected"))
        assert_false(_has_toast_title(s1, "Steering"))

        var c_on = resolve_agent(proj_dir, "", "")
        assert_true(c_on.found())
        s2.agent_runtime.configure_agent(c_on, proj_dir, "", "flint-studio")
        var steer2 = AgentPanelAction(PANEL_ACT_STEER)
        steer2.text = "Try on"
        s2.apply_agent_panel_action(steer2)
        assert_true(_has_toast_title(s2, "Steering"))
        for _ in range(5):
            s2.poll_agent_runtime(Float32(0.016))
            _ = external_call["usleep", Int32](UInt32(5000))
        assert_true(s2.agent_runtime.acp.active(), "PipeProcess chdir(cwd) must execute ../bin/mock-steer-acp cleanly")
        assert_false(_has_toast_title(s2, "did not start"))
    finally:
        s2.agent_runtime.acp.stop()
        s2.shutdown()
        s1.shutdown()
        _ = remove_file(toml_path)
        _ = remove_file(mock)
        _rmdir(bin_dir)
        _rmdir(proj_dir)
        _rmdir(base)
        _rmdir(root)


def t3_09_f3_f10_pie_tweak_and_copilot_interleaved_clean() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    _ = studio.pie_tweaks.number("pie.exposure", 1.0, 0.1, 5.0)
    var mark = studio._next_tx_id
    var undo_len_before = len(studio.undo_stack)

    assert_true(studio.pie_play())
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_true(studio.pie_tweaks.visible)
    studio.render_editor_frame(1280, 720, dt=Float32(0.016))
    assert_true(studio.pie_stop())

    assert_equal(len(studio.undo_stack), undo_len_before)
    assert_equal(len(studio.user_edits_since(mark)), 0)

    var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    run.agent_id = aid
    run.role = ROLE_SCENE_BUILDER
    run.text = "Post-PIE prompt"
    studio.apply_agent_panel_action(run)
    assert_true(_joined(studio.agent_runtime.acp.take_outbound_log()).find("Post-PIE prompt").or_else(-1) >= 0)
    studio.shutdown()


# ============================================================================
# TIER 4: REALISTIC STUDIO WORKFLOWS (5 scenarios)
# ============================================================================

def t4_wf_studio_designer_pie_playtest_tweak_and_stop_restore() raises:
    var studio = _make_studio(1280, 720)
    var hero = studio.spawn_entity("DesignerHero", position=Vec3(0.0, 3.0, 0.0), mass=1.0, record_undo=False)
    assert_true(hero >= 0)
    _ = studio.pie_tweaks.number("camera.arm", 6.0, 2.0, 20.0, 0.5)
    _ = studio.pie_tweaks.toggle("debug.grid", True)

    assert_true(studio.pie_play())
    var pre_hash = studio.pie.pre_play_hash
    _send_key(studio, TWEAK_KEY_TOGGLE)
    assert_true(studio.pie_tweaks.visible)
    studio.render_editor_frame(1280, 720, dt=Float32(1.0 / 60.0))

    var sc = studio.effective_ui_scale()
    var px = studio.pie_tweaks.panel_x()
    var py = studio.pie_tweaks.panel_y()
    var pw = studio.pie_tweaks.panel_width()
    var ph = studio.pie_tweaks.panel_height()
    var cx = Float32(px + pw // 2) * sc
    var cy = Float32(py + ph // 2) * sc
    assert_true(studio.wants_mouse_at(cx, cy))

    # Exercise real 1.0x mouse interaction through process_editor_input on pie_tweaks controls.
    # Note: pie_play() seeds camera.fov into group "camera", so rows are:
    # +0*rh group "camera", +1*rh "camera.arm", +2*rh "camera.fov", +3*rh group "debug", +4*rh "debug.grid".
    var rh = studio.pie_tweaks.row_height()
    var pad = 8 * studio.pie_tweaks.text_scale()
    var row_base = py + 2 * rh + pad
    var toggle_x = Float32(px + pw - 24) * sc
    var toggle_y = Float32(row_base + 4 * rh + rh // 2) * sc
    assert_true(_send_mouse_click(studio, toggle_x, toggle_y))
    assert_false(studio.pie_tweaks.on("debug.grid"), "1x click via process_editor_input must toggle debug.grid off")

    var slider_y = Float32(row_base + rh + rh // 2) * sc
    var s_down = InputState()
    s_down.begin_frame()
    s_down.move_mouse(Float32(px + (pw * 3) // 5) * sc, slider_y)
    s_down.set_mouse(0, True)
    assert_true(studio.process_editor_input(s_down, Float32(1.0 / 60.0)))
    var s_drag = InputState()
    s_drag.begin_frame()
    s_drag.move_mouse(Float32(px + pw - 48) * sc, slider_y)
    s_drag.set_mouse(0, True)
    assert_true(studio.process_editor_input(s_drag, Float32(1.0 / 60.0)))
    var s_up = InputState()
    s_up.begin_frame()
    s_up.move_mouse(Float32(px + pw - 48) * sc, slider_y)
    s_up.set_mouse(0, False)
    _ = studio.process_editor_input(s_up, Float32(1.0 / 60.0))
    assert_true(studio.pie_tweaks.get("camera.arm") > Float32(10.0), "1x drag via process_editor_input must raise camera.arm")
    assert_true(studio.pie_tweaks.set("camera.arm", 14.5))

    _send_key(studio, TWEAK_KEY_TOGGLE, shift=True)
    assert_equal(studio.pie.mode, PIE_PAUSED)
    assert_equal(studio.pie_step(4, Float32(1.0 / 60.0)), 4)

    assert_true(studio.pie_stop())
    assert_false(studio.pie_tweaks.visible)
    assert_equal(studio.state_hash(), pre_hash)
    studio.shutdown()


def t4_01_multi_turn_copilot_hand_edit_undo_redo_and_steer() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio, "MockCopilot")
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.set_gate_mode(MCP_GATE_AUTO)

    # Turn 1
    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Spawn HeroTorch"
    studio.apply_agent_panel_action(r1)
    mcp.select_client(1)
    _ = _mcp_init_and_call(mcp, studio, assets, pool, "ecs.spawn_entity", '{"name":"HeroTorch"}')
    mcp.select_client(0)
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))

    # User hand edit + undo/redo of agent spawn
    _ = studio.spawn_entity("HandRock", record_undo=True)
    var eid_torch = len(studio.entities) - 2
    var cur = studio.entities[eid_torch].copy()
    cur.translation = Vec3(2.0, 1.0, 0.0)
    assert_true(studio.commit_node_edit(eid_torch, cur^, "Move HeroTorch"))
    assert_true(studio.undo())
    assert_true(studio.redo())

    # Turn 2 + mid-turn Steer
    _ = studio.agent_runtime.acp.take_outbound_log()
    var r2 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r2.agent_id = aid
    r2.role = ROLE_SCENE_BUILDER
    r2.text = "Polish lighting"
    studio.apply_agent_panel_action(r2)

    var steer = AgentPanelAction(PANEL_ACT_STEER)
    steer.agent_id = aid
    steer.role = ROLE_SCENE_BUILDER
    steer.text = "Make it warm amber"
    studio.apply_agent_panel_action(steer)

    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    studio.poll_agent_runtime(Float32(0.016))
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("[Steering]").or_else(-1) >= 0)
    assert_true(sent.find("Make it warm amber").or_else(-1) >= 0)
    var si = studio.agent_bus.find_session_index(aid)
    assert_true(studio.agent_bus.sessions[si].is_busy())
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":5,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    assert_false(studio.agent_bus.sessions[si].is_busy())
    studio.shutdown()


def t4_02_busy_queue_ui_remove_stop_and_immediate_recovery() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)

    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Long turn"
    studio.apply_agent_panel_action(r1)

    for i in range(3):
        var q = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
        q.agent_id = aid
        q.role = ROLE_SCENE_BUILDER
        q.text = "Queued " + String(i)
        studio.apply_agent_panel_action(q)
    assert_equal(studio.agent_runtime.followup_count(), 3)
    studio.render_editor_frame(1280, 720, dt=Float32(0.016))

    var rem = AgentPanelAction(PANEL_ACT_REMOVE_QUEUED_PROMPT)
    rem.step_index = 1
    studio.apply_agent_panel_action(rem)
    assert_equal(studio.agent_runtime.followup_count(), 2)

    var cancel_act = AgentPanelAction(PANEL_ACT_CANCEL_TURN)
    cancel_act.agent_id = aid
    studio.apply_agent_panel_action(cancel_act)
    assert_equal(studio.agent_runtime.take_ready_followup(studio.agent_bus)[2], "")
    assert_true(studio.agent_runtime.swallow_done >= 1)

    # Immediate recovery before stale AE_DONE arrives
    var rec = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    rec.agent_id = aid
    rec.role = ROLE_SCENE_BUILDER
    rec.text = "Recovery prompt"
    studio.apply_agent_panel_action(rec)
    assert_equal(studio.agent_runtime.pending_prompt, "Recovery prompt")

    _ = studio.agent_runtime.acp.take_outbound_log()
    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    studio.poll_agent_runtime(Float32(0.016))
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("Recovery prompt").or_else(-1) >= 0)
    assert_true(sent.find("Queued").or_else(-1) < 0)

    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    assert_equal(studio.agent_runtime.take_ready_followup(studio.agent_bus)[2], "")
    var si = studio.agent_bus.find_session_index(aid)
    assert_false(studio.agent_bus.sessions[si].is_busy())
    studio.shutdown()


def t4_03_no_agent_fallback_mark_preservation_and_hot_swap() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var c_off = resolve_agent(".", "off", "")
    assert_equal(c_off.source, AGENT_SOURCE_OFF)
    assert_false(c_off.found())

    _ = studio.spawn_entity("PreEdit1", record_undo=True)
    _ = studio.spawn_entity("PreEdit2", record_undo=True)
    var steer_off = AgentPanelAction(PANEL_ACT_STEER)
    steer_off.text = "Attempt steer"
    studio.apply_agent_panel_action(steer_off)
    assert_true(_has_toast_title(studio, "No AI agent connected"))
    assert_false(_has_toast_title(studio, "Steering"))
    assert_equal(studio._agent_turn_tx_mark, UInt64(0))

    # Hot-swap to configured headless ACP
    var aid = _setup_ready_headless_acp(studio, "HotSwapAgent")
    var r1 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r1.agent_id = aid
    r1.role = ROLE_SCENE_BUILDER
    r1.text = "Turn 1"
    studio.apply_agent_panel_action(r1)
    var m1 = studio._agent_turn_tx_mark

    _ = studio.spawn_entity("BetweenEdit", record_undo=True)
    var fail_busy = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    fail_busy.agent_id = aid
    fail_busy.role = ROLE_SCENE_BUILDER
    fail_busy.text = "Busy fail"
    studio.apply_agent_panel_action(fail_busy)
    assert_equal(studio._agent_turn_tx_mark, m1)

    studio.agent_runtime.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    studio.poll_agent_runtime(Float32(0.016))
    _ = studio.agent_runtime.acp.take_outbound_log()

    var r2 = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
    r2.agent_id = aid
    r2.role = ROLE_SCENE_BUILDER
    r2.text = "Turn 2"
    studio.apply_agent_panel_action(r2)
    var sent = _joined(studio.agent_runtime.acp.take_outbound_log())
    assert_true(sent.find("BetweenEdit").or_else(-1) >= 0)
    studio.shutdown()


def t4_04_full_studio_session_copilot_approval_codedrawer_pie() raises:
    var studio = _make_studio(1280, 720, agent_ws=True)
    var aid = _setup_ready_headless_acp(studio)
    studio.agent_bus.set_session_policy(aid, APPROVAL_STEP)

    var target = studio.spawn_entity("GateOrb", position=Vec3(0.0, 1.0, 0.0), record_undo=False)
    var pre_blob = studio._capture_world_blob()
    var pre_hash = studio.state_hash()
    var tid = studio.agent_bus.begin_turn(aid, "Move orb", pre_blob, pre_hash, 0.1)
    var sid = studio.agent_bus.begin_mcp_tool_step(
        aid, "entity.set_transform", "Move GateOrb", "{}",
        entity_id=target, world_pos=Vec3(2.0, 1.5, 0.0), has_world_pos=True,
        pre_world_lz4=pre_blob, pre_hash=pre_hash, now_sec=0.1,
    )
    var pa = PendingApproval(0, aid, sid, APPROVAL_SRC_MCP_TOOL, "Move GateOrb", "Transform")
    pa.ghost = AgentGhostPreview(GHOST_TRANSFORM, aid, sid, target, "GateOrb", Vec3(2.0, 1.5, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    var aid_appr = studio.agent_bus.queue_approval(pa^)
    assert_equal(studio.agent_bus.pending_approval_count(), 1)

    var appr = AgentPanelAction(PANEL_ACT_APPROVE)
    appr.agent_id = aid
    appr.approval_id = aid_appr
    studio.apply_agent_panel_action(appr)
    assert_equal(studio.agent_bus.pending_approval_count(), 0)

    # CodeDrawer proposal
    var tab_i = studio.code_drawer.show_agent_proposal("src/hero.mojo", "def spd() -> Int:\n    return 5\n", "def spd() -> Int:\n    return 9\n", "Speedup")
    studio.code_drawer.view_mode = CODE_MODE_DIFF_UNIFIED
    assert_true(studio.code_drawer.apply_hunk_decision(0, True))
    assert_true(studio.code_drawer.tabs[tab_i].text.find("9").or_else(-1) >= 0)

    # Queue + Clear
    var q = AgentPanelAction(PANEL_ACT_QUEUE_PROMPT)
    q.agent_id = aid
    q.role = ROLE_SCENE_BUILDER
    q.text = "Queued extra"
    studio.apply_agent_panel_action(q)
    studio.apply_agent_panel_action(AgentPanelAction(PANEL_ACT_CLEAR_QUEUED_PROMPTS))
    assert_equal(studio.agent_runtime.followup_count(), 0)

    # PIE + TweakPanel + Stop
    _ = studio.pie_tweaks.number("pie.spd", 9.0, 1.0, 20.0)
    assert_true(studio.pie_play())
    _send_key(studio, TWEAK_KEY_TOGGLE)
    studio.render_editor_frame(1280, 720, dt=Float32(0.016))
    assert_true(studio.pie_stop())

    # Revert step + user undo check
    _ = studio.record_agent_step_checkpoint(UInt64(0), Int(aid), Int(tid), Int(sid), pre_blob, studio._capture_world_blob(), "Move GateOrb")
    var rev = AgentPanelAction(PANEL_ACT_REVERT_STEP)
    rev.agent_id = aid
    rev.step_id = sid
    studio.apply_agent_panel_action(rev)
    assert_equal(studio.state_hash(), pre_hash)
    studio.shutdown()


def main() raises:
    var parsed = _parse_args()
    var tier = parsed[0]
    var flt = parsed[1]
    var passed = 0
    var failed = 0

    if tier == "1" or tier == "all":
        if _should_run("t1_f3_edit_mode_f6_does_not_open_pie_tweaks", flt):
            try: t1_f3_edit_mode_f6_does_not_open_pie_tweaks(); print("[PASS] t1_f3_edit_mode_f6_does_not_open_pie_tweaks"); passed += 1
            except e: print("[FAIL] t1_f3_edit_mode_f6_does_not_open_pie_tweaks: " + String(e)); failed += 1
        if _should_run("t1_f3_pie_playing_f6_toggles_tweaks_without_pausing", flt):
            try: t1_f3_pie_playing_f6_toggles_tweaks_without_pausing(); print("[PASS] t1_f3_pie_playing_f6_toggles_tweaks_without_pausing"); passed += 1
            except e: print("[FAIL] t1_f3_pie_playing_f6_toggles_tweaks_without_pausing: " + String(e)); failed += 1
        if _should_run("t1_f3_pie_shift_f6_pauses_and_resumes_without_toggling_tweaks", flt):
            try: t1_f3_pie_shift_f6_pauses_and_resumes_without_toggling_tweaks(); print("[PASS] t1_f3_pie_shift_f6_pauses_and_resumes_without_toggling_tweaks"); passed += 1
            except e: print("[FAIL] t1_f3_pie_shift_f6_pauses_and_resumes_without_toggling_tweaks: " + String(e)); failed += 1
        if _should_run("t1_f3_emit_studio_ui_draw_list_renders_pie_tweaks_in_pie", flt):
            try: t1_f3_emit_studio_ui_draw_list_renders_pie_tweaks_in_pie(); print("[PASS] t1_f3_emit_studio_ui_draw_list_renders_pie_tweaks_in_pie"); passed += 1
            except e: print("[FAIL] t1_f3_emit_studio_ui_draw_list_renders_pie_tweaks_in_pie: " + String(e)); failed += 1
        if _should_run("t1_f3_wants_mouse_at_respects_pie_tweaks_bounds", flt):
            try: t1_f3_wants_mouse_at_respects_pie_tweaks_bounds(); print("[PASS] t1_f3_wants_mouse_at_respects_pie_tweaks_bounds"); passed += 1
            except e: print("[FAIL] t1_f3_wants_mouse_at_respects_pie_tweaks_bounds: " + String(e)); failed += 1
        if _should_run("t1_f3_palette_and_menu_shortcut_consistency", flt):
            try: t1_f3_palette_and_menu_shortcut_consistency(); print("[PASS] t1_f3_palette_and_menu_shortcut_consistency"); passed += 1
            except e: print("[FAIL] t1_f3_palette_and_menu_shortcut_consistency: " + String(e)); failed += 1
        if _should_run("t1_f4_04_studio_panel_act_cancel_turn_stops_followups", flt):
            try: t1_f4_04_studio_panel_act_cancel_turn_stops_followups(); print("[PASS] t1_f4_04_studio_panel_act_cancel_turn_stops_followups"); passed += 1
            except e: print("[FAIL] t1_f4_04_studio_panel_act_cancel_turn_stops_followups: " + String(e)); failed += 1
        if _should_run("t1_f4_05_panel_stop_and_esc_cancel_via_studio", flt):
            try: t1_f4_05_panel_stop_and_esc_cancel_via_studio(); print("[PASS] t1_f4_05_panel_stop_and_esc_cancel_via_studio"); passed += 1
            except e: print("[FAIL] t1_f4_05_panel_stop_and_esc_cancel_via_studio: " + String(e)); failed += 1
        if _should_run("t1_f5_06_studio_render_editor_frame_queued_ui_and_clear", flt):
            try: t1_f5_06_studio_render_editor_frame_queued_ui_and_clear(); print("[PASS] t1_f5_06_studio_render_editor_frame_queued_ui_and_clear"); passed += 1
            except e: print("[FAIL] t1_f5_06_studio_render_editor_frame_queued_ui_and_clear: " + String(e)); failed += 1
        if _should_run("t1_f6_01_steer_no_agent_pushes_warning_and_no_steering_toast", flt):
            try: t1_f6_01_steer_no_agent_pushes_warning_and_no_steering_toast(); print("[PASS] t1_f6_01_steer_no_agent_pushes_warning_and_no_steering_toast"); passed += 1
            except e: print("[FAIL] t1_f6_01_steer_no_agent_pushes_warning_and_no_steering_toast: " + String(e)); failed += 1
        if _should_run("t1_f6_02_steer_busy_headless_agent_cancels_and_steers", flt):
            try: t1_f6_02_steer_busy_headless_agent_cancels_and_steers(); print("[PASS] t1_f6_02_steer_busy_headless_agent_cancels_and_steers"); passed += 1
            except e: print("[FAIL] t1_f6_02_steer_busy_headless_agent_cancels_and_steers: " + String(e)); failed += 1
        if _should_run("t1_f6_03_steer_idle_ready_agent_sends_immediately", flt):
            try: t1_f6_03_steer_idle_ready_agent_sends_immediately(); print("[PASS] t1_f6_03_steer_idle_ready_agent_sends_immediately"); passed += 1
            except e: print("[FAIL] t1_f6_03_steer_idle_ready_agent_sends_immediately: " + String(e)); failed += 1
        if _should_run("t1_f6_04_steer_swallows_cancelled_done_keeps_new_turn_open", flt):
            try: t1_f6_04_steer_swallows_cancelled_done_keeps_new_turn_open(); print("[PASS] t1_f6_04_steer_swallows_cancelled_done_keeps_new_turn_open"); passed += 1
            except e: print("[FAIL] t1_f6_04_steer_swallows_cancelled_done_keeps_new_turn_open: " + String(e)); failed += 1
        if _should_run("t1_f6_05_ui_steer_no_agent_and_configured_agent_e2e", flt):
            try: t1_f6_05_ui_steer_no_agent_and_configured_agent_e2e(); print("[PASS] t1_f6_05_ui_steer_no_agent_and_configured_agent_e2e"); passed += 1
            except e: print("[FAIL] t1_f6_05_ui_steer_no_agent_and_configured_agent_e2e: " + String(e)); failed += 1
        if _should_run("t1_f7_01_mark_stays_zero_when_no_agent_fails", flt):
            try: t1_f7_01_mark_stays_zero_when_no_agent_fails(); print("[PASS] t1_f7_01_mark_stays_zero_when_no_agent_fails"); passed += 1
            except e: print("[FAIL] t1_f7_01_mark_stays_zero_when_no_agent_fails: " + String(e)); failed += 1
        if _should_run("t1_f7_02_mark_preserved_when_busy_returns_minus_1", flt):
            try: t1_f7_02_mark_preserved_when_busy_returns_minus_1(); print("[PASS] t1_f7_02_mark_preserved_when_busy_returns_minus_1"); passed += 1
            except e: print("[FAIL] t1_f7_02_mark_preserved_when_busy_returns_minus_1: " + String(e)); failed += 1
        if _should_run("t1_f7_03_preserved_mark_delivers_user_edits_on_next_turn", flt):
            try: t1_f7_03_preserved_mark_delivers_user_edits_on_next_turn(); print("[PASS] t1_f7_03_preserved_mark_delivers_user_edits_on_next_turn"); passed += 1
            except e: print("[FAIL] t1_f7_03_preserved_mark_delivers_user_edits_on_next_turn: " + String(e)); failed += 1
        if _should_run("t1_f7_04_mark_preserved_when_acp_start_fails", flt):
            try: t1_f7_04_mark_preserved_when_acp_start_fails(); print("[PASS] t1_f7_04_mark_preserved_when_acp_start_fails"); passed += 1
            except e: print("[FAIL] t1_f7_04_mark_preserved_when_acp_start_fails: " + String(e)); failed += 1
        if _should_run("t1_f7_05_mark_advances_when_submit_returns_zero_connecting", flt):
            try: t1_f7_05_mark_advances_when_submit_returns_zero_connecting(); print("[PASS] t1_f7_05_mark_advances_when_submit_returns_zero_connecting"); passed += 1
            except e: print("[FAIL] t1_f7_05_mark_advances_when_submit_returns_zero_connecting: " + String(e)); failed += 1
        if _should_run("t1_f8_01_agent_mcp_edit_not_reported_as_user_edit", flt):
            try: t1_f8_01_agent_mcp_edit_not_reported_as_user_edit(); print("[PASS] t1_f8_01_agent_mcp_edit_not_reported_as_user_edit"); passed += 1
            except e: print("[FAIL] t1_f8_01_agent_mcp_edit_not_reported_as_user_edit: " + String(e)); failed += 1
        if _should_run("t1_f8_02_user_undo_of_agent_edit_reported_and_in_prompt", flt):
            try: t1_f8_02_user_undo_of_agent_edit_reported_and_in_prompt(); print("[PASS] t1_f8_02_user_undo_of_agent_edit_reported_and_in_prompt"); passed += 1
            except e: print("[FAIL] t1_f8_02_user_undo_of_agent_edit_reported_and_in_prompt: " + String(e)); failed += 1
        if _should_run("t1_f8_03_user_redo_of_agent_edit_reported_and_keeps_agent_id", flt):
            try: t1_f8_03_user_redo_of_agent_edit_reported_and_keeps_agent_id(); print("[PASS] t1_f8_03_user_redo_of_agent_edit_reported_and_keeps_agent_id"); passed += 1
            except e: print("[FAIL] t1_f8_03_user_redo_of_agent_edit_reported_and_keeps_agent_id: " + String(e)); failed += 1
        if _should_run("t1_f8_04_user_direct_edit_reported_with_entity_name", flt):
            try: t1_f8_04_user_direct_edit_reported_with_entity_name(); print("[PASS] t1_f8_04_user_direct_edit_reported_with_entity_name"); passed += 1
            except e: print("[FAIL] t1_f8_04_user_direct_edit_reported_with_entity_name: " + String(e)); failed += 1
        if _should_run("t1_f8_05_next_prompt_advances_mark_and_clears_reported_edits", flt):
            try: t1_f8_05_next_prompt_advances_mark_and_clears_reported_edits(); print("[PASS] t1_f8_05_next_prompt_advances_mark_and_clears_reported_edits"); passed += 1
            except e: print("[FAIL] t1_f8_05_next_prompt_advances_mark_and_clears_reported_edits: " + String(e)); failed += 1
        if _should_run("t1_f8_06_next_tx_id_strictly_monotonic_across_undo_redo", flt):
            try: t1_f8_06_next_tx_id_strictly_monotonic_across_undo_redo(); print("[PASS] t1_f8_06_next_tx_id_strictly_monotonic_across_undo_redo"); passed += 1
            except e: print("[FAIL] t1_f8_06_next_tx_id_strictly_monotonic_across_undo_redo: " + String(e)); failed += 1
        if _should_run("t1_f9_01_reexport_agent_source_constants", flt):
            try: t1_f9_01_reexport_agent_source_constants(); print("[PASS] t1_f9_01_reexport_agent_source_constants"); passed += 1
            except e: print("[FAIL] t1_f9_01_reexport_agent_source_constants: " + String(e)); failed += 1
        if _should_run("t1_f9_02_reexport_agent_choice_resolve_and_toml", flt):
            try: t1_f9_02_reexport_agent_choice_resolve_and_toml(); print("[PASS] t1_f9_02_reexport_agent_choice_resolve_and_toml"); passed += 1
            except e: print("[FAIL] t1_f9_02_reexport_agent_choice_resolve_and_toml: " + String(e)); failed += 1
        if _should_run("t1_f9_03_reexport_find_on_path_is_executable_known_agents", flt):
            try: t1_f9_03_reexport_find_on_path_is_executable_known_agents(); print("[PASS] t1_f9_03_reexport_find_on_path_is_executable_known_agents"); passed += 1
            except e: print("[FAIL] t1_f9_03_reexport_find_on_path_is_executable_known_agents: " + String(e)); failed += 1
        if _should_run("t1_f9_04_reexport_resolve_agent_from_env", flt):
            try: t1_f9_04_reexport_resolve_agent_from_env(); print("[PASS] t1_f9_04_reexport_resolve_agent_from_env"); passed += 1
            except e: print("[FAIL] t1_f9_04_reexport_resolve_agent_from_env: " + String(e)); failed += 1
        if _should_run("t1_f9_05_reexport_role_brief_and_session_preamble", flt):
            try: t1_f9_05_reexport_role_brief_and_session_preamble(); print("[PASS] t1_f9_05_reexport_role_brief_and_session_preamble"); passed += 1
            except e: print("[FAIL] t1_f9_05_reexport_role_brief_and_session_preamble: " + String(e)); failed += 1
        if _should_run("t1_f10_01_compose_agent_prompt_verbatim_without_edits", flt):
            try: t1_f10_01_compose_agent_prompt_verbatim_without_edits(); print("[PASS] t1_f10_01_compose_agent_prompt_verbatim_without_edits"); passed += 1
            except e: print("[FAIL] t1_f10_01_compose_agent_prompt_verbatim_without_edits: " + String(e)); failed += 1
        if _should_run("t1_f10_02_compose_agent_prompt_steering_and_user_edits", flt):
            try: t1_f10_02_compose_agent_prompt_steering_and_user_edits(); print("[PASS] t1_f10_02_compose_agent_prompt_steering_and_user_edits"); passed += 1
            except e: print("[FAIL] t1_f10_02_compose_agent_prompt_steering_and_user_edits: " + String(e)); failed += 1
        if _should_run("t1_f10_03_queue_prompt_action_and_auto_dispatch_on_done", flt):
            try: t1_f10_03_queue_prompt_action_and_auto_dispatch_on_done(); print("[PASS] t1_f10_03_queue_prompt_action_and_auto_dispatch_on_done"); passed += 1
            except e: print("[FAIL] t1_f10_03_queue_prompt_action_and_auto_dispatch_on_done: " + String(e)); failed += 1
        if _should_run("t1_f10_04_panel_keyboard_enter_and_shift_enter_flow", flt):
            try: t1_f10_04_panel_keyboard_enter_and_shift_enter_flow(); print("[PASS] t1_f10_04_panel_keyboard_enter_and_shift_enter_flow"); passed += 1
            except e: print("[FAIL] t1_f10_04_panel_keyboard_enter_and_shift_enter_flow: " + String(e)); failed += 1
        if _should_run("t1_f10_05_role_card_and_policy_switch_flow", flt):
            try: t1_f10_05_role_card_and_policy_switch_flow(); print("[PASS] t1_f10_05_role_card_and_policy_switch_flow"); passed += 1
            except e: print("[FAIL] t1_f10_05_role_card_and_policy_switch_flow: " + String(e)); failed += 1
        if _should_run("t1_f10_06_real_subprocess_mock_acp_spawn_and_turn", flt):
            try: t1_f10_06_real_subprocess_mock_acp_spawn_and_turn(); print("[PASS] t1_f10_06_real_subprocess_mock_acp_spawn_and_turn"); passed += 1
            except e: print("[FAIL] t1_f10_06_real_subprocess_mock_acp_spawn_and_turn: " + String(e)); failed += 1

    if tier == "2" or tier == "all":
        if _should_run("t2_f3_pie_stop_resets_tweaks_and_preserves_lz4_hash", flt):
            try: t2_f3_pie_stop_resets_tweaks_and_preserves_lz4_hash(); print("[PASS] t2_f3_pie_stop_resets_tweaks_and_preserves_lz4_hash"); passed += 1
            except e: print("[FAIL] t2_f3_pie_stop_resets_tweaks_and_preserves_lz4_hash: " + String(e)); failed += 1
        if _should_run("t2_f3_abort_pie_session_resets_tweaks", flt):
            try: t2_f3_abort_pie_session_resets_tweaks(); print("[PASS] t2_f3_abort_pie_session_resets_tweaks"); passed += 1
            except e: print("[FAIL] t2_f3_abort_pie_session_resets_tweaks: " + String(e)); failed += 1
        if _should_run("t2_f3_kbd_captured_blocks_f6_in_pie", flt):
            try: t2_f3_kbd_captured_blocks_f6_in_pie(); print("[PASS] t2_f3_kbd_captured_blocks_f6_in_pie"); passed += 1
            except e: print("[FAIL] t2_f3_kbd_captured_blocks_f6_in_pie: " + String(e)); failed += 1
        if _should_run("t2_f3_pie_tweaks_bounded_below_viewport_hud_reserved_top", flt):
            try: t2_f3_pie_tweaks_bounded_below_viewport_hud_reserved_top(); print("[PASS] t2_f3_pie_tweaks_bounded_below_viewport_hud_reserved_top"); passed += 1
            except e: print("[FAIL] t2_f3_pie_tweaks_bounded_below_viewport_hud_reserved_top: " + String(e)); failed += 1
        if _should_run("t2_f3_hidpi_ui_scale_200_wants_mouse_at_and_input", flt):
            try: t2_f3_hidpi_ui_scale_200_wants_mouse_at_and_input(); print("[PASS] t2_f3_hidpi_ui_scale_200_wants_mouse_at_and_input"); passed += 1
            except e: print("[FAIL] t2_f3_hidpi_ui_scale_200_wants_mouse_at_and_input: " + String(e)); failed += 1
        if _should_run("t2_f3_pie_paused_allows_f6_tweak_toggle", flt):
            try: t2_f3_pie_paused_allows_f6_tweak_toggle(); print("[PASS] t2_f3_pie_paused_allows_f6_tweak_toggle"); passed += 1
            except e: print("[FAIL] t2_f3_pie_paused_allows_f6_tweak_toggle: " + String(e)); failed += 1
        if _should_run("t2_f6_01_steer_no_agent_no_session_auto_creates_without_steering_toast", flt):
            try: t2_f6_01_steer_no_agent_no_session_auto_creates_without_steering_toast(); print("[PASS] t2_f6_01_steer_no_agent_no_session_auto_creates_without_steering_toast"); passed += 1
            except e: print("[FAIL] t2_f6_01_steer_no_agent_no_session_auto_creates_without_steering_toast: " + String(e)); failed += 1
        if _should_run("t2_f6_02_steer_configured_empty_text_no_steering_toast", flt):
            try: t2_f6_02_steer_configured_empty_text_no_steering_toast(); print("[PASS] t2_f6_02_steer_configured_empty_text_no_steering_toast"); passed += 1
            except e: print("[FAIL] t2_f6_02_steer_configured_empty_text_no_steering_toast: " + String(e)); failed += 1
        if _should_run("t2_f6_03_steer_bad_binary_no_steering_toast", flt):
            try: t2_f6_03_steer_bad_binary_no_steering_toast(); print("[PASS] t2_f6_03_steer_bad_binary_no_steering_toast"); passed += 1
            except e: print("[FAIL] t2_f6_03_steer_bad_binary_no_steering_toast: " + String(e)); failed += 1
        if _should_run("t2_f6_04_double_steer_rapid_succession_tracks_swallow_done", flt):
            try: t2_f6_04_double_steer_rapid_succession_tracks_swallow_done(); print("[PASS] t2_f6_04_double_steer_rapid_succession_tracks_swallow_done"); passed += 1
            except e: print("[FAIL] t2_f6_04_double_steer_rapid_succession_tracks_swallow_done: " + String(e)); failed += 1
        if _should_run("t2_f6_05_steer_while_starting_queues_pending_prompt", flt):
            try: t2_f6_05_steer_while_starting_queues_pending_prompt(); print("[PASS] t2_f6_05_steer_while_starting_queues_pending_prompt"); passed += 1
            except e: print("[FAIL] t2_f6_05_steer_while_starting_queues_pending_prompt: " + String(e)); failed += 1
        if _should_run("t2_f7_01_empty_prompt_preserves_mark", flt):
            try: t2_f7_01_empty_prompt_preserves_mark(); print("[PASS] t2_f7_01_empty_prompt_preserves_mark"); passed += 1
            except e: print("[FAIL] t2_f7_01_empty_prompt_preserves_mark: " + String(e)); failed += 1
        if _should_run("t2_f7_02_busy_reject_preserves_mark_across_3_edits", flt):
            try: t2_f7_02_busy_reject_preserves_mark_across_3_edits(); print("[PASS] t2_f7_02_busy_reject_preserves_mark_across_3_edits"); passed += 1
            except e: print("[FAIL] t2_f7_02_busy_reject_preserves_mark_across_3_edits: " + String(e)); failed += 1
        if _should_run("t2_f7_03_failed_acp_start_preserves_mark", flt):
            try: t2_f7_03_failed_acp_start_preserves_mark(); print("[PASS] t2_f7_03_failed_acp_start_preserves_mark"); passed += 1
            except e: print("[FAIL] t2_f7_03_failed_acp_start_preserves_mark: " + String(e)); failed += 1
        if _should_run("t2_f7_04_unconfigured_agent_preserves_nonzero_mark", flt):
            try: t2_f7_04_unconfigured_agent_preserves_nonzero_mark(); print("[PASS] t2_f7_04_unconfigured_agent_preserves_nonzero_mark"); passed += 1
            except e: print("[FAIL] t2_f7_04_unconfigured_agent_preserves_nonzero_mark: " + String(e)); failed += 1
        if _should_run("t2_f7_05_starting_then_failed_flush_keeps_later_edits", flt):
            try: t2_f7_05_starting_then_failed_flush_keeps_later_edits(); print("[PASS] t2_f7_05_starting_then_failed_flush_keeps_later_edits"); passed += 1
            except e: print("[FAIL] t2_f7_05_starting_then_failed_flush_keeps_later_edits: " + String(e)); failed += 1
        if _should_run("t2_f8_01_zero_mark_always_returns_empty", flt):
            try: t2_f8_01_zero_mark_always_returns_empty(); print("[PASS] t2_f8_01_zero_mark_always_returns_empty"); passed += 1
            except e: print("[FAIL] t2_f8_01_zero_mark_always_returns_empty: " + String(e)); failed += 1
        if _should_run("t2_f8_02_limit_zero_and_truncation_header", flt):
            try: t2_f8_02_limit_zero_and_truncation_header(); print("[PASS] t2_f8_02_limit_zero_and_truncation_header"); passed += 1
            except e: print("[FAIL] t2_f8_02_limit_zero_and_truncation_header: " + String(e)); failed += 1
        if _should_run("t2_f8_03_user_undo_redo_all_3_tx_types_spawn_despawn_patch", flt):
            try: t2_f8_03_user_undo_redo_all_3_tx_types_spawn_despawn_patch(); print("[PASS] t2_f8_03_user_undo_redo_all_3_tx_types_spawn_despawn_patch"); passed += 1
            except e: print("[FAIL] t2_f8_03_user_undo_redo_all_3_tx_types_spawn_despawn_patch: " + String(e)); failed += 1
        if _should_run("t2_f8_04_user_undo_of_own_edit_not_reported_redo_restores", flt):
            try: t2_f8_04_user_undo_of_own_edit_not_reported_redo_restores(); print("[PASS] t2_f8_04_user_undo_of_own_edit_not_reported_redo_restores"); passed += 1
            except e: print("[FAIL] t2_f8_04_user_undo_of_own_edit_not_reported_redo_restores: " + String(e)); failed += 1
        if _should_run("t2_f8_05_mcp_agent_undo_redo_never_reported_as_user_edit", flt):
            try: t2_f8_05_mcp_agent_undo_redo_never_reported_as_user_edit(); print("[PASS] t2_f8_05_mcp_agent_undo_redo_never_reported_as_user_edit"); passed += 1
            except e: print("[FAIL] t2_f8_05_mcp_agent_undo_redo_never_reported_as_user_edit: " + String(e)); failed += 1
        if _should_run("t2_f8_06_despawned_entity_formats_cleanly_without_crash", flt):
            try: t2_f8_06_despawned_entity_formats_cleanly_without_crash(); print("[PASS] t2_f8_06_despawned_entity_formats_cleanly_without_crash"); passed += 1
            except e: print("[FAIL] t2_f8_06_despawned_entity_formats_cleanly_without_crash: " + String(e)); failed += 1
        if _should_run("t2_f9_01_resolve_agent_full_priority_chain", flt):
            try: t2_f9_01_resolve_agent_full_priority_chain(); print("[PASS] t2_f9_01_resolve_agent_full_priority_chain"); passed += 1
            except e: print("[FAIL] t2_f9_01_resolve_agent_full_priority_chain: " + String(e)); failed += 1
        if _should_run("t2_f9_02_flint_agent_disable_values_whitespace", flt):
            try: t2_f9_02_flint_agent_disable_values_whitespace(); print("[PASS] t2_f9_02_flint_agent_disable_values_whitespace"); passed += 1
            except e: print("[FAIL] t2_f9_02_flint_agent_disable_values_whitespace: " + String(e)); failed += 1
        if _should_run("t2_f9_03_whitespace_flint_agent_falls_through", flt):
            try: t2_f9_03_whitespace_flint_agent_falls_through(); print("[PASS] t2_f9_03_whitespace_flint_agent_falls_through"); passed += 1
            except e: print("[FAIL] t2_f9_03_whitespace_flint_agent_falls_through: " + String(e)); failed += 1
        if _should_run("t2_f9_04_agent_command_from_toml_comments_and_sections", flt):
            try: t2_f9_04_agent_command_from_toml_comments_and_sections(); print("[PASS] t2_f9_04_agent_command_from_toml_comments_and_sections"); passed += 1
            except e: print("[FAIL] t2_f9_04_agent_command_from_toml_comments_and_sections: " + String(e)); failed += 1
        if _should_run("t2_f9_05_find_on_path_nonexec_and_empty_segments", flt):
            try: t2_f9_05_find_on_path_nonexec_and_empty_segments(); print("[PASS] t2_f9_05_find_on_path_nonexec_and_empty_segments"); passed += 1
            except e: print("[FAIL] t2_f9_05_find_on_path_nonexec_and_empty_segments: " + String(e)); failed += 1
        if _should_run("t2_f9_06_role_brief_unknown_and_session_preamble_empty_root", flt):
            try: t2_f9_06_role_brief_unknown_and_session_preamble_empty_root(); print("[PASS] t2_f9_06_role_brief_unknown_and_session_preamble_empty_root"); passed += 1
            except e: print("[FAIL] t2_f9_06_role_brief_unknown_and_session_preamble_empty_root: " + String(e)); failed += 1
        if _should_run("t2_f10_04_compose_prompt_empty_and_dead_entities_safe", flt):
            try: t2_f10_04_compose_prompt_empty_and_dead_entities_safe(); print("[PASS] t2_f10_04_compose_prompt_empty_and_dead_entities_safe"); passed += 1
            except e: print("[FAIL] t2_f10_04_compose_prompt_empty_and_dead_entities_safe: " + String(e)); failed += 1
        if _should_run("t2_f10_05_studio_render_determinism_with_queued_and_active_agent", flt):
            try: t2_f10_05_studio_render_determinism_with_queued_and_active_agent(); print("[PASS] t2_f10_05_studio_render_determinism_with_queued_and_active_agent"); passed += 1
            except e: print("[FAIL] t2_f10_05_studio_render_determinism_with_queued_and_active_agent: " + String(e)); failed += 1

    if tier == "3" or tier == "all":
        if _should_run("t3_f1_f3_studio_pie_tweaks_sdf_and_bitmap_render", flt):
            try: t3_f1_f3_studio_pie_tweaks_sdf_and_bitmap_render(); print("[PASS] t3_f1_f3_studio_pie_tweaks_sdf_and_bitmap_render"); passed += 1
            except e: print("[FAIL] t3_f1_f3_studio_pie_tweaks_sdf_and_bitmap_render: " + String(e)); failed += 1
        if _should_run("t3_f2_f3_scaffold_project_loaded_in_studio_pie", flt):
            try: t3_f2_f3_scaffold_project_loaded_in_studio_pie(); print("[PASS] t3_f2_f3_scaffold_project_loaded_in_studio_pie"); passed += 1
            except e: print("[FAIL] t3_f2_f3_scaffold_project_loaded_in_studio_pie: " + String(e)); failed += 1
        if _should_run("t3_02_f4_f7_cancel_and_reprompt_preserves_user_edits_mark", flt):
            try: t3_02_f4_f7_cancel_and_reprompt_preserves_user_edits_mark(); print("[PASS] t3_02_f4_f7_cancel_and_reprompt_preserves_user_edits_mark"); passed += 1
            except e: print("[FAIL] t3_02_f4_f7_cancel_and_reprompt_preserves_user_edits_mark: " + String(e)); failed += 1
        if _should_run("t3_03_f5_f10_queue_two_remove_one_auto_dispatch_with_edits", flt):
            try: t3_03_f5_f10_queue_two_remove_one_auto_dispatch_with_edits(); print("[PASS] t3_03_f5_f10_queue_two_remove_one_auto_dispatch_with_edits"); passed += 1
            except e: print("[FAIL] t3_03_f5_f10_queue_two_remove_one_auto_dispatch_with_edits: " + String(e)); failed += 1
        if _should_run("t3_04_f6_f7_failed_steer_preserves_mark_then_valid_steer_delivers", flt):
            try: t3_04_f6_f7_failed_steer_preserves_mark_then_valid_steer_delivers(); print("[PASS] t3_04_f6_f7_failed_steer_preserves_mark_then_valid_steer_delivers"); passed += 1
            except e: print("[FAIL] t3_04_f6_f7_failed_steer_preserves_mark_then_valid_steer_delivers: " + String(e)); failed += 1
        if _should_run("t3_05_f6_f8_steer_carries_undone_agent_spawn_in_user_edits", flt):
            try: t3_05_f6_f8_steer_carries_undone_agent_spawn_in_user_edits(); print("[PASS] t3_05_f6_f8_steer_carries_undone_agent_spawn_in_user_edits"); passed += 1
            except e: print("[FAIL] t3_05_f6_f8_steer_carries_undone_agent_spawn_in_user_edits: " + String(e)); failed += 1
        if _should_run("t3_06_f7_f8_failed_run_preserves_undone_agent_edit_for_next_turn", flt):
            try: t3_06_f7_f8_failed_run_preserves_undone_agent_edit_for_next_turn(); print("[PASS] t3_06_f7_f8_failed_run_preserves_undone_agent_edit_for_next_turn"); passed += 1
            except e: print("[FAIL] t3_06_f7_f8_failed_run_preserves_undone_agent_edit_for_next_turn: " + String(e)); failed += 1
        if _should_run("t3_07_f8_f10_multi_agent_interleaved_undo_redo_compose", flt):
            try: t3_07_f8_f10_multi_agent_interleaved_undo_redo_compose(); print("[PASS] t3_07_f8_f10_multi_agent_interleaved_undo_redo_compose"); passed += 1
            except e: print("[FAIL] t3_07_f8_f10_multi_agent_interleaved_undo_redo_compose: " + String(e)); failed += 1
        if _should_run("t3_08_f9_f6_resolve_agent_off_vs_toml_steer_toast_behavior", flt):
            try: t3_08_f9_f6_resolve_agent_off_vs_toml_steer_toast_behavior(); print("[PASS] t3_08_f9_f6_resolve_agent_off_vs_toml_steer_toast_behavior"); passed += 1
            except e: print("[FAIL] t3_08_f9_f6_resolve_agent_off_vs_toml_steer_toast_behavior: " + String(e)); failed += 1
        if _should_run("t3_09_f3_f10_pie_tweak_and_copilot_interleaved_clean", flt):
            try: t3_09_f3_f10_pie_tweak_and_copilot_interleaved_clean(); print("[PASS] t3_09_f3_f10_pie_tweak_and_copilot_interleaved_clean"); passed += 1
            except e: print("[FAIL] t3_09_f3_f10_pie_tweak_and_copilot_interleaved_clean: " + String(e)); failed += 1

    if tier == "4" or tier == "all":
        if _should_run("t4_wf_studio_designer_pie_playtest_tweak_and_stop_restore", flt):
            try: t4_wf_studio_designer_pie_playtest_tweak_and_stop_restore(); print("[PASS] t4_wf_studio_designer_pie_playtest_tweak_and_stop_restore"); passed += 1
            except e: print("[FAIL] t4_wf_studio_designer_pie_playtest_tweak_and_stop_restore: " + String(e)); failed += 1
        if _should_run("t4_01_multi_turn_copilot_hand_edit_undo_redo_and_steer", flt):
            try: t4_01_multi_turn_copilot_hand_edit_undo_redo_and_steer(); print("[PASS] t4_01_multi_turn_copilot_hand_edit_undo_redo_and_steer"); passed += 1
            except e: print("[FAIL] t4_01_multi_turn_copilot_hand_edit_undo_redo_and_steer: " + String(e)); failed += 1
        if _should_run("t4_02_busy_queue_ui_remove_stop_and_immediate_recovery", flt):
            try: t4_02_busy_queue_ui_remove_stop_and_immediate_recovery(); print("[PASS] t4_02_busy_queue_ui_remove_stop_and_immediate_recovery"); passed += 1
            except e: print("[FAIL] t4_02_busy_queue_ui_remove_stop_and_immediate_recovery: " + String(e)); failed += 1
        if _should_run("t4_03_no_agent_fallback_mark_preservation_and_hot_swap", flt):
            try: t4_03_no_agent_fallback_mark_preservation_and_hot_swap(); print("[PASS] t4_03_no_agent_fallback_mark_preservation_and_hot_swap"); passed += 1
            except e: print("[FAIL] t4_03_no_agent_fallback_mark_preservation_and_hot_swap: " + String(e)); failed += 1
        if _should_run("t4_04_full_studio_session_copilot_approval_codedrawer_pie", flt):
            try: t4_04_full_studio_session_copilot_approval_codedrawer_pie(); print("[PASS] t4_04_full_studio_session_copilot_approval_codedrawer_pie"); passed += 1
            except e: print("[FAIL] t4_04_full_studio_session_copilot_approval_codedrawer_pie: " + String(e)); failed += 1

    print("[SUMMARY] " + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error("harness_studio_pie_copilot failed")
