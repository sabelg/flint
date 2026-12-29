"""F4, F5 & F10 Non-Studio Copilot Runtime/Panel 4-Tier Opaque-Box E2E Harness.

Covers 24 cases:
  - Tier 1 (8): F4 (T1-F4-01..03) + F5 (T1-F5-01..05)
  - Tier 2 (15): F4 (T2-F4-01..06) + F5 (T2-F5-01..06) + F10 panel boundaries (T2-F10-01..03)
  - Tier 3 (1): T3-01 (F4 + F5)
Compiles rapidly without importing `flint.studio.studio_app`.
"""
from std.collections import List
from std.math import isfinite
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.devtools.acp_client import ACP_READY, ACP_STARTING, ACP_STOPPED
from flint.platform.input import InputState
from flint.render.font import SdfFont
from flint.studio.agent_bridge import StudioAgentRuntime
from flint.studio.agent_bus import (
    APPROVAL_EDITS,
    AgentTelemetryBus,
    ROLE_GAMEPLAY_CODER,
    ROLE_SCENE_BUILDER,
)
from flint.studio.agent_launch import AGENT_SOURCE_ENV, AgentChoice
from flint.studio.agent_panel import (
    AgentMissionControlPanel,
    PANEL_ACT_CANCEL_TURN,
    PANEL_ACT_CLEAR_QUEUED_PROMPTS,
    PANEL_ACT_QUEUE_PROMPT,
    PANEL_ACT_REMOVE_QUEUED_PROMPT,
    PANEL_ACT_RUN_PROMPT,
    PANEL_ACT_STEER,
)
from flint.studio.code_drawer import CodeDrawer
from flint.studio.notifications import ToastManager
from flint.ui.animator import UI_ANIM_INSTANT
from flint.ui.draw_list import UiDrawList
from flint.ui.theme import StudioTheme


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


def _joined(lines: List[String]) -> String:
    var out = String()
    for i in range(len(lines)):
        out += lines[i] + "\n"
    return out^


def _ready_runtime(
    mut rt: StudioAgentRuntime,
    mut bus: AgentTelemetryBus,
    mut drawer: CodeDrawer,
    mut toasts: ToastManager,
) raises -> UInt32:
    rt.configure_agent(AgentChoice("fake-acp", "Fake", AGENT_SOURCE_ENV), ".", "", "flint-studio")
    var aid = rt.start_acp_headless(bus, ROLE_SCENE_BUILDER, ".", 0.0)
    rt.acp.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.1, Float32(0.016))
    rt.acp.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-rt"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.2, Float32(0.016))
    assert_equal(rt.acp.state, ACP_READY)
    _ = rt.acp.take_outbound_log()
    return aid


def _find_panel_click_action(
    mut bus: AgentTelemetryBus,
    queued: List[String],
    target_kind: UInt8,
    panel_w: Float32 = 360.0,
    panel_h: Float32 = 680.0,
) -> Tuple[Bool, Int]:
    var theme = StudioTheme.flint_obsidian()
    var font = SdfFont()
    var y = 12
    while y < Int(panel_h) - 8:
        var x = 12
        while x < Int(panel_w) - 8:
            var probe = AgentMissionControlPanel()
            probe.anim_mode = UI_ANIM_INSTANT
            var dl = UiDrawList()
            var inp = InputState()
            inp.begin_frame()
            inp.move_mouse(Float32(x), Float32(y))
            inp.set_mouse(0, True)
            var acts = probe.render_and_update(
                dl, bus, theme, -1, font,
                0.0, 0.0, panel_w, panel_h,
                inp, Float32(0.016), Float32(1.0),
                queued_prompts=queued,
            )
            for ai in range(len(acts)):
                if acts[ai].kind == target_kind:
                    return (True, acts[ai].step_index)
            x += 6
        y += 6
    return (False, -1)


# ============================================================================
# TIER 1: F4 & F5 HAPPY PATH (8 cases)
# ============================================================================

def t1_f4_01_cancel_while_connecting_clears_pending_prompt() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    rt.configure_agent(AgentChoice("fake-acp", "Fake", AGENT_SOURCE_ENV), ".", "", "flint-studio")
    var aid = rt.start_acp_headless(bus, ROLE_GAMEPLAY_CODER, ".", 0.0)
    assert_equal(rt.acp.state, ACP_STARTING)
    _ = rt.acp.take_outbound_log()

    _ = bus.begin_turn(aid, "Spawn pillar", List[UInt8](), 0, 0.1)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_GAMEPLAY_CODER, "Spawn pillar", toasts, 0.1), 0)
    assert_equal(rt.pending_prompt, "Spawn pillar")

    rt.cancel_active_turn(bus, aid, 0.2)
    assert_equal(rt.pending_prompt, "")
    var si = bus.find_session_index(aid)
    assert_false(bus.sessions[si].is_busy())

    # Complete handshake afterwards: cancelled pending_prompt MUST NOT go out
    rt.acp.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.3, Float32(0.016))
    rt.acp.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-conn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.4, Float32(0.016))
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    var sent = _joined(rt.acp.take_outbound_log())
    assert_true(sent.find("session/prompt").or_else(-1) < 0, "cancelled pending_prompt must never send: " + sent)


def t1_f4_02_cancel_while_running_gates_followups_and_swallows_done() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid = _ready_runtime(rt, bus, drawer, toasts)

    _ = bus.begin_turn(aid, "First task", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "First task", toasts, 0.3), 1)
    assert_true(rt.acp.busy())
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Queued one")
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Queued two")
    _ = rt.acp.take_outbound_log()

    rt.cancel_active_turn(bus, aid, 0.4)
    assert_true(_joined(rt.acp.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    assert_true(rt.swallow_done >= 1)
    var si = bus.find_session_index(aid)
    assert_false(bus.sessions[si].is_busy())
    assert_equal(rt.take_ready_followup(bus)[2], "")

    # Stale AE_DONE arrives -> swallowed, follow-ups still do not fire
    rt.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.take_ready_followup(bus)[2], "")
    assert_true(_joined(rt.acp.take_outbound_log()).find("Queued").or_else(-1) < 0)


def t1_f4_03_cancel_then_immediate_reprompt_while_busy_queues_via_swallow_done() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid = _ready_runtime(rt, bus, drawer, toasts)

    _ = bus.begin_turn(aid, "Old task", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Old task", toasts, 0.3), 1)
    rt.cancel_active_turn(bus, aid, 0.4)
    assert_true(rt.acp.busy())
    assert_true(rt.swallow_done >= 1)
    _ = rt.acp.take_outbound_log()

    # Immediate re-prompt with queue_if_busy=False must queue into pending_prompt (return 0)
    _ = bus.begin_turn(aid, "Fresh task", List[UInt8](), 0, 0.45)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Fresh task", toasts, 0.45, queue_if_busy=False), 0)
    assert_equal(rt.pending_prompt, "Fresh task")

    # Stale AE_DONE from Old task decrements swallow_done and flushes Fresh task
    rt.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    rt.poll_runtime(bus, drawer, toasts, 0.6, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.pending_prompt, "")
    assert_true(_joined(rt.acp.take_outbound_log()).find("Fresh task").or_else(-1) >= 0)
    var si = bus.find_session_index(aid)
    assert_true(bus.sessions[si].is_busy(), "new turn must remain open after stale cancel AE_DONE")


def t1_f5_01_remove_followup_middle_preserves_order() raises:
    var rt = StudioAgentRuntime()
    rt.queue_followup(UInt32(1), ROLE_SCENE_BUILDER, "First")
    rt.queue_followup(UInt32(2), ROLE_GAMEPLAY_CODER, "Middle")
    rt.queue_followup(UInt32(3), ROLE_SCENE_BUILDER, "Third")
    assert_equal(rt.followup_count(), 3)

    assert_true(rt.remove_followup(1))
    assert_equal(rt.followup_count(), 2)
    assert_equal(rt.followup_texts[0], "First")
    assert_equal(rt.followup_texts[1], "Third")
    assert_equal(rt.followup_agents[0], UInt32(1))
    assert_equal(rt.followup_agents[1], UInt32(3))
    assert_equal(rt.followup_roles[0], ROLE_SCENE_BUILDER)
    assert_equal(rt.followup_roles[1], ROLE_SCENE_BUILDER)


def t1_f5_02_clear_followups_empties_all_parallel_lists() raises:
    var rt = StudioAgentRuntime()
    rt.queue_followup(UInt32(1), ROLE_SCENE_BUILDER, "One")
    rt.queue_followup(UInt32(1), ROLE_GAMEPLAY_CODER, "Two")
    assert_equal(rt.followup_count(), 2)
    rt.clear_followups()
    assert_equal(rt.followup_count(), 0)
    assert_equal(len(rt.followup_texts), 0)
    assert_equal(len(rt.followup_agents), 0)
    assert_equal(len(rt.followup_roles), 0)


def t1_f5_03_panel_renders_queued_prompts_ui_with_extra_prims() raises:
    var panel = AgentMissionControlPanel()
    panel.anim_mode = UI_ANIM_INSTANT
    var bus = AgentTelemetryBus()
    _ = bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var theme = StudioTheme.flint_obsidian()
    var font = SdfFont()
    var inp = InputState()
    inp.begin_frame()

    var dl_empty = UiDrawList()
    _ = panel.render_and_update(
        dl_empty, bus, theme, -1, font,
        0.0, 0.0, 360.0, 680.0,
        inp, Float32(0.016), Float32(1.0),
        queued_prompts=List[String](),
    )

    var q = List[String]()
    q.append("Add fog")
    q.append("Tune key light")
    var dl_q = UiDrawList()
    _ = panel.render_and_update(
        dl_q, bus, theme, -1, font,
        0.0, 0.0, 360.0, 680.0,
        inp, Float32(0.016), Float32(1.0),
        queued_prompts=q,
    )
    assert_true(dl_q.count() > dl_empty.count() + 4)


def t1_f5_04_panel_click_remove_emits_action_18() raises:
    var bus = AgentTelemetryBus()
    _ = bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var q = List[String]()
    q.append("First prompt")
    q.append("Second prompt")
    var hit = _find_panel_click_action(bus, q, PANEL_ACT_REMOVE_QUEUED_PROMPT)
    assert_true(hit[0], "clicking [x] on queued row must emit PANEL_ACT_REMOVE_QUEUED_PROMPT")
    assert_true(hit[1] >= 0 and hit[1] < 2)


def t1_f5_05_panel_click_clear_emits_action_19() raises:
    var bus = AgentTelemetryBus()
    _ = bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var q = List[String]()
    q.append("First prompt")
    q.append("Second prompt")
    var hit = _find_panel_click_action(bus, q, PANEL_ACT_CLEAR_QUEUED_PROMPTS)
    assert_true(hit[0], "clicking Clear must emit PANEL_ACT_CLEAR_QUEUED_PROMPTS")


# ============================================================================
# TIER 2: F4, F5 & F10 PANEL BOUNDARIES (15 cases)
# ============================================================================

def t2_f4_01_consecutive_cancels_respect_single_prompt_swallow_done() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid = _ready_runtime(rt, bus, drawer, toasts)
    var si = bus.find_session_index(aid)

    _ = bus.begin_turn(aid, "T1", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "T1", toasts, 0.3), 1)
    assert_equal(rt.acp.prompt_id, 3)
    _ = rt.acp.take_outbound_log()
    rt.cancel_active_turn(bus, aid, 0.35)
    assert_equal(rt.swallow_done, 1)
    assert_false(bus.sessions[si].is_busy())
    assert_true(_joined(rt.acp.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)

    _ = bus.begin_turn(aid, "T2", List[UInt8](), 0, 0.4)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "T2", toasts, 0.4), 0)
    assert_equal(rt.pending_prompt, "T2")

    # Second cancel on same in-flight prompt_id (3) must keep swallow_done == 1
    rt.cancel_active_turn(bus, aid, 0.45)
    assert_equal(rt.swallow_done, 1)
    assert_equal(rt.pending_prompt, "")
    assert_false(bus.sessions[si].is_busy())
    assert_true(_joined(rt.acp.take_outbound_log()).find("session/cancel").or_else(-1) < 0)

    # Stale AE_DONE for id=3 swallowed -> idle, T2 never sends
    rt.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_false(rt.acp.busy())
    assert_true(_joined(rt.acp.take_outbound_log()).find("T2").or_else(-1) < 0)

    # T3 sends immediately once id=3 finishes (rc == 1, prompt_id == 4)
    _ = bus.begin_turn(aid, "T3", List[UInt8](), 0, 0.55)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "T3", toasts, 0.55), 1)
    assert_equal(rt.acp.prompt_id, 4)
    assert_true(rt.acp.busy())
    assert_true(bus.sessions[si].is_busy())

    # Second distinct prompt_id (4) cancelled -> swallow_done == 1, T4 queues then flushes as id=5
    rt.cancel_active_turn(bus, aid, 0.6)
    assert_equal(rt.swallow_done, 1)
    assert_false(bus.sessions[si].is_busy())
    _ = bus.begin_turn(aid, "T4", List[UInt8](), 0, 0.65)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "T4", toasts, 0.65), 0)
    assert_equal(rt.pending_prompt, "T4")

    rt.acp.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.7, Float32(0.016))
    rt.poll_runtime(bus, drawer, toasts, 0.75, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.pending_prompt, "")
    assert_equal(rt.acp.prompt_id, 5)
    assert_true(_joined(rt.acp.take_outbound_log()).find("T4").or_else(-1) >= 0)
    assert_true(bus.sessions[si].is_busy())

    rt.acp.feed_text('{"jsonrpc":"2.0","id":5,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.8, Float32(0.016))
    assert_false(rt.acp.busy())
    assert_false(bus.sessions[si].is_busy())


def t2_f4_02_cancel_when_stopped_or_idle_does_not_increment_swallow_done() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    rt.pending_prompt = "stale"
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "q1")
    rt.cancel_active_turn(bus, aid, 0.1)
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.pending_prompt, "")
    assert_equal(rt.take_ready_followup(bus)[2], "")

    # Also when ACP is ACP_READY but idle (not busy)
    var aid2 = _ready_runtime(rt, bus, drawer, toasts)
    assert_false(rt.acp.busy())
    rt.pending_prompt = "stale2"
    rt.queue_followup(aid2, ROLE_SCENE_BUILDER, "q2")
    rt.cancel_active_turn(bus, aid2, 0.3)
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.pending_prompt, "")
    assert_equal(rt.take_ready_followup(bus)[2], "")


def t2_f4_03_cancel_mismatched_agent_id_leaves_other_acp_intact() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid1 = _ready_runtime(rt, bus, drawer, toasts)
    var aid2 = bus.create_session(ROLE_GAMEPLAY_CODER, "", 0)

    _ = bus.begin_turn(aid1, "Build bridge", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid1, ROLE_SCENE_BUILDER, "Build bridge", toasts, 0.3), 1)
    _ = rt.acp.take_outbound_log()

    rt.cancel_active_turn(bus, aid2, 0.4)
    assert_equal(rt.swallow_done, 0)
    assert_true(rt.acp.busy())
    assert_true(_joined(rt.acp.take_outbound_log()).find("session/cancel").or_else(-1) < 0)


def t2_f4_04_cancel_clears_open_acp_permissions_and_services() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid = _ready_runtime(rt, bus, drawer, toasts)

    _ = bus.begin_turn(aid, "Edit file", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Edit file", toasts, 0.3), 1)
    rt.acp.feed_text(
        '{"jsonrpc":"2.0","id":70,"method":"session/request_permission","params":{"sessionId":"s-rt","toolCall":{"toolCallId":"tc-1","title":"Write config","kind":"edit"},"options":[{"optionId":"allow_once","name":"Allow","kind":"allow_once"},{"optionId":"reject_once","name":"Reject","kind":"reject_once"}]}}\n'
        + '{"jsonrpc":"2.0","id":71,"method":"fs/write_text_file","params":{"path":"src/foo.mojo","content":"fn x(): pass"}}\n'
    )
    rt.poll_runtime(bus, drawer, toasts, 0.4, Float32(0.016))
    assert_true(len(rt.acp.open_permissions) == 1)
    assert_true(len(rt.acp.open_services) == 1)
    assert_true(bus.pending_approval_count() >= 1)

    rt.cancel_active_turn(bus, aid, 0.5)
    assert_equal(len(rt.acp.open_permissions), 0)
    assert_equal(len(rt.acp.open_services), 0)
    assert_equal(bus.pending_approval_count(), 0)


def t2_f4_05_cancel_stops_scripted_demo_state() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    rt.demo.active = True
    rt.demo.scene_agent_id = aid
    rt.cancel_active_turn(bus, aid, 0.1)
    assert_false(rt.demo.active)
    assert_equal(rt.acp.state, ACP_STOPPED)


def t2_f4_06_cancel_followed_by_ae_error_suppresses_queued_prompts() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid = _ready_runtime(rt, bus, drawer, toasts)

    _ = bus.begin_turn(aid, "Task", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Task", toasts, 0.3), 1)
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Should stay suppressed")
    rt.cancel_active_turn(bus, aid, 0.4)

    rt.acp.feed_text('{"jsonrpc":"2.0","id":3,"error":{"code":-32000,"message":"aborted"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    var si = bus.find_session_index(aid)
    assert_false(bus.sessions[si].is_busy())
    assert_equal(rt.take_ready_followup(bus)[2], "")


def t2_f5_01_empty_queued_prompts_zero_extra_prims() raises:
    var p1 = AgentMissionControlPanel()
    var p2 = AgentMissionControlPanel()
    p1.anim_mode = UI_ANIM_INSTANT
    p2.anim_mode = UI_ANIM_INSTANT
    var bus1 = AgentTelemetryBus()
    var bus2 = AgentTelemetryBus()
    _ = bus1.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    _ = bus2.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var theme = StudioTheme.flint_obsidian()
    var font = SdfFont()
    var inp = InputState()
    inp.begin_frame()

    var dl1 = UiDrawList()
    _ = p1.render_and_update(dl1, bus1, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp, Float32(0.016), Float32(1.0))
    var dl2 = UiDrawList()
    _ = p2.render_and_update(
        dl2, bus2, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp, Float32(0.016), Float32(1.0),
        queued_prompts=List[String](),
    )
    assert_equal(dl1.count(), dl2.count())


def t2_f5_02_remove_followup_out_of_range_returns_false() raises:
    var rt = StudioAgentRuntime()
    rt.queue_followup(UInt32(1), ROLE_SCENE_BUILDER, "Only")
    assert_false(rt.remove_followup(-1))
    assert_false(rt.remove_followup(1))
    assert_false(rt.remove_followup(999))
    assert_equal(rt.followup_count(), 1)
    assert_equal(rt.followup_texts[0], "Only")


def t2_f5_03_many_long_utf8_queued_prompts_clamped_safely() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    _ = bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    for i in range(8):
        rt.queue_followup(UInt32(1), ROLE_SCENE_BUILDER, "Build 🔥 courtyard lighting #" + String(i) + " with volumetric lanterns and shadow cascades")
    assert_equal(rt.followup_count(), 8)

    var panel = AgentMissionControlPanel()
    panel.anim_mode = UI_ANIM_INSTANT
    var dl = UiDrawList()
    var inp = InputState()
    inp.begin_frame()
    _ = panel.render_and_update(
        dl, bus, StudioTheme.flint_obsidian(), -1, SdfFont(),
        0.0, 0.0, 360.0, 680.0,
        inp, Float32(0.016), Float32(1.0),
        queued_prompts=rt.followup_texts,
    )
    assert_equal(len(dl.clip_stack), 0)
    assert_true(dl.count() > 20)
    for i in range(dl.count()):
        ref pr = dl.prims[i]
        assert_true(isfinite(pr.x0) and isfinite(pr.y0) and isfinite(pr.x1) and isfinite(pr.y1))


def t2_f5_04_clear_followups_when_empty_is_idempotent() raises:
    var rt = StudioAgentRuntime()
    assert_equal(rt.followup_count(), 0)
    rt.clear_followups()
    rt.clear_followups()
    assert_equal(rt.followup_count(), 0)


def t2_f5_05_queue_followup_empty_text_ignored() raises:
    var rt = StudioAgentRuntime()
    rt.queue_followup(UInt32(1), ROLE_SCENE_BUILDER, "")
    assert_equal(rt.followup_count(), 0)
    rt.queue_followup(UInt32(1), ROLE_SCENE_BUILDER, "NonEmpty")
    rt.queue_followup(UInt32(1), ROLE_SCENE_BUILDER, "")
    assert_equal(rt.followup_count(), 1)


def t2_f5_06_remove_followup_head_and_tail_keep_lists_synced() raises:
    var rt = StudioAgentRuntime()
    for i in range(5):
        rt.queue_followup(UInt32(10 + i), ROLE_GAMEPLAY_CODER, "Item " + String(i))
    assert_true(rt.remove_followup(4))
    assert_true(rt.remove_followup(0))
    assert_equal(rt.followup_count(), 3)
    assert_equal(rt.followup_texts[0], "Item 1")
    assert_equal(rt.followup_texts[2], "Item 3")
    while rt.followup_count() > 0:
        assert_true(rt.remove_followup(0))
    assert_equal(len(rt.followup_agents), 0)
    assert_equal(len(rt.followup_roles), 0)
    assert_equal(len(rt.followup_texts), 0)


def t2_f10_01_panel_tiny_bounds_safe() raises:
    var panel = AgentMissionControlPanel()
    var bus = AgentTelemetryBus()
    var dl = UiDrawList()
    var inp = InputState()
    inp.begin_frame()
    var acts1 = panel.render_and_update(
        dl, bus, StudioTheme.flint_obsidian(), -1, SdfFont(),
        0.0, 0.0, 100.0, 600.0,
        inp, Float32(0.016), Float32(0.0),
    )
    assert_equal(len(acts1), 0)
    var acts2 = panel.render_and_update(
        dl, bus, StudioTheme.flint_obsidian(), -1, SdfFont(),
        0.0, 0.0, 360.0, 100.0,
        inp, Float32(0.016), Float32(0.0),
    )
    assert_equal(len(acts2), 0)


def t2_f10_02_panel_empty_prompt_enter_no_action_stop_works() raises:
    var panel = AgentMissionControlPanel()
    panel.anim_mode = UI_ANIM_INSTANT
    panel.prompt_focused = True
    var bus = AgentTelemetryBus()
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var theme = StudioTheme.flint_obsidian()
    var font = SdfFont()

    # Empty prompt + Enter when idle -> no action
    var dl = UiDrawList()
    var inp = InputState()
    inp.begin_frame()
    inp.set_logical_key(257, True)
    var acts = panel.render_and_update(dl, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp, Float32(0.016), Float32(0.1))
    assert_equal(len(acts), 0)

    # Make busy -> Enter or Shift+Enter with empty prompt -> no RUN/STEER/QUEUE
    _ = bus.begin_turn(aid, "Active", List[UInt8](), 0, 0.2)
    var inp_sh = InputState()
    inp_sh.begin_frame()
    inp_sh.set_logical_key(340, True)
    inp_sh.set_logical_key(257, True)
    var acts2 = panel.render_and_update(dl, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp_sh, Float32(0.016), Float32(0.2))
    for i in range(len(acts2)):
        assert_true(acts2[i].kind != PANEL_ACT_RUN_PROMPT and acts2[i].kind != PANEL_ACT_STEER and acts2[i].kind != PANEL_ACT_QUEUE_PROMPT)

    # Clicking [Stop] while busy with empty prompt -> PANEL_ACT_CANCEL_TURN
    var saw_stop = False
    for py in range(105, 160, 6):
        for px in range(280, 355, 8):
            var dl_s = UiDrawList()
            var inp_s = InputState()
            inp_s.begin_frame()
            inp_s.move_mouse(Float32(px), Float32(py))
            inp_s.set_mouse(0, True)
            var s_acts = panel.render_and_update(dl_s, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp_s, Float32(0.016), Float32(0.3))
            for k in range(len(s_acts)):
                if s_acts[k].kind == PANEL_ACT_CANCEL_TURN:
                    saw_stop = True
    assert_true(saw_stop, "clicking [Stop] while busy with empty prompt must emit PANEL_ACT_CANCEL_TURN")


def t2_f10_03_panel_multibyte_utf8_backspace_and_scroll() raises:
    var panel = AgentMissionControlPanel()
    panel.anim_mode = UI_ANIM_INSTANT
    panel.prompt_focused = True
    var bus = AgentTelemetryBus()
    _ = bus.create_session(ROLE_SCENE_BUILDER, "Scene", APPROVAL_EDITS)
    var theme = StudioTheme.flint_obsidian()
    var font = SdfFont()

    # Input multi-byte UTF-8 + backspace removes one whole scalar
    var dl = UiDrawList()
    var inp = InputState()
    inp.begin_frame()
    inp.text_input_utf8 = "Build 🧱"
    _ = panel.render_and_update(dl, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp, Float32(0.016), Float32(0.1))
    assert_equal(panel.prompt_text, "Build 🧱")

    var inp_bs = InputState()
    inp_bs.begin_frame()
    inp_bs.set_logical_key(259, True)
    _ = panel.render_and_update(dl, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp_bs, Float32(0.016), Float32(0.2))
    assert_equal(panel.prompt_text, "Build ")

    # Long prompt with multi-byte chars renders without crashing or invalid UTF-8
    var long_p = String("")
    for _ in range(25):
        long_p += "é🧱"
    panel.set_prompt_text(long_p)
    var dl2 = UiDrawList()
    var inp2 = InputState()
    inp2.begin_frame()
    _ = panel.render_and_update(dl2, bus, theme, -1, font, 0.0, 0.0, 260.0, 680.0, inp2, Float32(0.016), Float32(0.3))
    assert_equal(len(dl2.clip_stack), 0)


# ============================================================================
# TIER 3: PAIRWISE F4 + F5 (1 case)
# ============================================================================

def t3_01_f4_f5_queue_remove_then_cancel_suppresses_remaining() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    var aid = _ready_runtime(rt, bus, drawer, toasts)

    _ = bus.begin_turn(aid, "Primary", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Primary", toasts, 0.3), 1)
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Q0")
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Q1")
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Q2")
    assert_equal(rt.followup_count(), 3)

    assert_true(rt.remove_followup(1))
    assert_equal(rt.followup_count(), 2)

    rt.cancel_active_turn(bus, aid, 0.4)
    rt.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    assert_equal(rt.take_ready_followup(bus)[2], "")
    assert_true(_joined(rt.acp.take_outbound_log()).find("Q0").or_else(-1) < 0)
    assert_true(_joined(rt.acp.take_outbound_log()).find("Q2").or_else(-1) < 0)


def main() raises:
    var parsed = _parse_args()
    var tier = parsed[0]
    var flt = parsed[1]
    var passed = 0
    var failed = 0

    if tier == "1" or tier == "all":
        if _should_run("t1_f4_01_cancel_while_connecting_clears_pending_prompt", flt):
            try: t1_f4_01_cancel_while_connecting_clears_pending_prompt(); print("[PASS] t1_f4_01_cancel_while_connecting_clears_pending_prompt"); passed += 1
            except e: print("[FAIL] t1_f4_01_cancel_while_connecting_clears_pending_prompt: " + String(e)); failed += 1
        if _should_run("t1_f4_02_cancel_while_running_gates_followups_and_swallows_done", flt):
            try: t1_f4_02_cancel_while_running_gates_followups_and_swallows_done(); print("[PASS] t1_f4_02_cancel_while_running_gates_followups_and_swallows_done"); passed += 1
            except e: print("[FAIL] t1_f4_02_cancel_while_running_gates_followups_and_swallows_done: " + String(e)); failed += 1
        if _should_run("t1_f4_03_cancel_then_immediate_reprompt_while_busy_queues_via_swallow_done", flt):
            try: t1_f4_03_cancel_then_immediate_reprompt_while_busy_queues_via_swallow_done(); print("[PASS] t1_f4_03_cancel_then_immediate_reprompt_while_busy_queues_via_swallow_done"); passed += 1
            except e: print("[FAIL] t1_f4_03_cancel_then_immediate_reprompt_while_busy_queues_via_swallow_done: " + String(e)); failed += 1
        if _should_run("t1_f5_01_remove_followup_middle_preserves_order", flt):
            try: t1_f5_01_remove_followup_middle_preserves_order(); print("[PASS] t1_f5_01_remove_followup_middle_preserves_order"); passed += 1
            except e: print("[FAIL] t1_f5_01_remove_followup_middle_preserves_order: " + String(e)); failed += 1
        if _should_run("t1_f5_02_clear_followups_empties_all_parallel_lists", flt):
            try: t1_f5_02_clear_followups_empties_all_parallel_lists(); print("[PASS] t1_f5_02_clear_followups_empties_all_parallel_lists"); passed += 1
            except e: print("[FAIL] t1_f5_02_clear_followups_empties_all_parallel_lists: " + String(e)); failed += 1
        if _should_run("t1_f5_03_panel_renders_queued_prompts_ui_with_extra_prims", flt):
            try: t1_f5_03_panel_renders_queued_prompts_ui_with_extra_prims(); print("[PASS] t1_f5_03_panel_renders_queued_prompts_ui_with_extra_prims"); passed += 1
            except e: print("[FAIL] t1_f5_03_panel_renders_queued_prompts_ui_with_extra_prims: " + String(e)); failed += 1
        if _should_run("t1_f5_04_panel_click_remove_emits_action_18", flt):
            try: t1_f5_04_panel_click_remove_emits_action_18(); print("[PASS] t1_f5_04_panel_click_remove_emits_action_18"); passed += 1
            except e: print("[FAIL] t1_f5_04_panel_click_remove_emits_action_18: " + String(e)); failed += 1
        if _should_run("t1_f5_05_panel_click_clear_emits_action_19", flt):
            try: t1_f5_05_panel_click_clear_emits_action_19(); print("[PASS] t1_f5_05_panel_click_clear_emits_action_19"); passed += 1
            except e: print("[FAIL] t1_f5_05_panel_click_clear_emits_action_19: " + String(e)); failed += 1

    if tier == "2" or tier == "all":
        if _should_run("t2_f4_01_consecutive_cancels_respect_single_prompt_swallow_done", flt):
            try: t2_f4_01_consecutive_cancels_respect_single_prompt_swallow_done(); print("[PASS] t2_f4_01_consecutive_cancels_respect_single_prompt_swallow_done"); passed += 1
            except e: print("[FAIL] t2_f4_01_consecutive_cancels_respect_single_prompt_swallow_done: " + String(e)); failed += 1
        if _should_run("t2_f4_02_cancel_when_stopped_or_idle_does_not_increment_swallow_done", flt):
            try: t2_f4_02_cancel_when_stopped_or_idle_does_not_increment_swallow_done(); print("[PASS] t2_f4_02_cancel_when_stopped_or_idle_does_not_increment_swallow_done"); passed += 1
            except e: print("[FAIL] t2_f4_02_cancel_when_stopped_or_idle_does_not_increment_swallow_done: " + String(e)); failed += 1
        if _should_run("t2_f4_03_cancel_mismatched_agent_id_leaves_other_acp_intact", flt):
            try: t2_f4_03_cancel_mismatched_agent_id_leaves_other_acp_intact(); print("[PASS] t2_f4_03_cancel_mismatched_agent_id_leaves_other_acp_intact"); passed += 1
            except e: print("[FAIL] t2_f4_03_cancel_mismatched_agent_id_leaves_other_acp_intact: " + String(e)); failed += 1
        if _should_run("t2_f4_04_cancel_clears_open_acp_permissions_and_services", flt):
            try: t2_f4_04_cancel_clears_open_acp_permissions_and_services(); print("[PASS] t2_f4_04_cancel_clears_open_acp_permissions_and_services"); passed += 1
            except e: print("[FAIL] t2_f4_04_cancel_clears_open_acp_permissions_and_services: " + String(e)); failed += 1
        if _should_run("t2_f4_05_cancel_stops_scripted_demo_state", flt):
            try: t2_f4_05_cancel_stops_scripted_demo_state(); print("[PASS] t2_f4_05_cancel_stops_scripted_demo_state"); passed += 1
            except e: print("[FAIL] t2_f4_05_cancel_stops_scripted_demo_state: " + String(e)); failed += 1
        if _should_run("t2_f4_06_cancel_followed_by_ae_error_suppresses_queued_prompts", flt):
            try: t2_f4_06_cancel_followed_by_ae_error_suppresses_queued_prompts(); print("[PASS] t2_f4_06_cancel_followed_by_ae_error_suppresses_queued_prompts"); passed += 1
            except e: print("[FAIL] t2_f4_06_cancel_followed_by_ae_error_suppresses_queued_prompts: " + String(e)); failed += 1
        if _should_run("t2_f5_01_empty_queued_prompts_zero_extra_prims", flt):
            try: t2_f5_01_empty_queued_prompts_zero_extra_prims(); print("[PASS] t2_f5_01_empty_queued_prompts_zero_extra_prims"); passed += 1
            except e: print("[FAIL] t2_f5_01_empty_queued_prompts_zero_extra_prims: " + String(e)); failed += 1
        if _should_run("t2_f5_02_remove_followup_out_of_range_returns_false", flt):
            try: t2_f5_02_remove_followup_out_of_range_returns_false(); print("[PASS] t2_f5_02_remove_followup_out_of_range_returns_false"); passed += 1
            except e: print("[FAIL] t2_f5_02_remove_followup_out_of_range_returns_false: " + String(e)); failed += 1
        if _should_run("t2_f5_03_many_long_utf8_queued_prompts_clamped_safely", flt):
            try: t2_f5_03_many_long_utf8_queued_prompts_clamped_safely(); print("[PASS] t2_f5_03_many_long_utf8_queued_prompts_clamped_safely"); passed += 1
            except e: print("[FAIL] t2_f5_03_many_long_utf8_queued_prompts_clamped_safely: " + String(e)); failed += 1
        if _should_run("t2_f5_04_clear_followups_when_empty_is_idempotent", flt):
            try: t2_f5_04_clear_followups_when_empty_is_idempotent(); print("[PASS] t2_f5_04_clear_followups_when_empty_is_idempotent"); passed += 1
            except e: print("[FAIL] t2_f5_04_clear_followups_when_empty_is_idempotent: " + String(e)); failed += 1
        if _should_run("t2_f5_05_queue_followup_empty_text_ignored", flt):
            try: t2_f5_05_queue_followup_empty_text_ignored(); print("[PASS] t2_f5_05_queue_followup_empty_text_ignored"); passed += 1
            except e: print("[FAIL] t2_f5_05_queue_followup_empty_text_ignored: " + String(e)); failed += 1
        if _should_run("t2_f5_06_remove_followup_head_and_tail_keep_lists_synced", flt):
            try: t2_f5_06_remove_followup_head_and_tail_keep_lists_synced(); print("[PASS] t2_f5_06_remove_followup_head_and_tail_keep_lists_synced"); passed += 1
            except e: print("[FAIL] t2_f5_06_remove_followup_head_and_tail_keep_lists_synced: " + String(e)); failed += 1
        if _should_run("t2_f10_01_panel_tiny_bounds_safe", flt):
            try: t2_f10_01_panel_tiny_bounds_safe(); print("[PASS] t2_f10_01_panel_tiny_bounds_safe"); passed += 1
            except e: print("[FAIL] t2_f10_01_panel_tiny_bounds_safe: " + String(e)); failed += 1
        if _should_run("t2_f10_02_panel_empty_prompt_enter_no_action_stop_works", flt):
            try: t2_f10_02_panel_empty_prompt_enter_no_action_stop_works(); print("[PASS] t2_f10_02_panel_empty_prompt_enter_no_action_stop_works"); passed += 1
            except e: print("[FAIL] t2_f10_02_panel_empty_prompt_enter_no_action_stop_works: " + String(e)); failed += 1
        if _should_run("t2_f10_03_panel_multibyte_utf8_backspace_and_scroll", flt):
            try: t2_f10_03_panel_multibyte_utf8_backspace_and_scroll(); print("[PASS] t2_f10_03_panel_multibyte_utf8_backspace_and_scroll"); passed += 1
            except e: print("[FAIL] t2_f10_03_panel_multibyte_utf8_backspace_and_scroll: " + String(e)); failed += 1

    if tier == "3" or tier == "all":
        if _should_run("t3_01_f4_f5_queue_remove_then_cancel_suppresses_remaining", flt):
            try: t3_01_f4_f5_queue_remove_then_cancel_suppresses_remaining(); print("[PASS] t3_01_f4_f5_queue_remove_then_cancel_suppresses_remaining"); passed += 1
            except e: print("[FAIL] t3_01_f4_f5_queue_remove_then_cancel_suppresses_remaining: " + String(e)); failed += 1

    print("[SUMMARY] " + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error("harness_copilot_runtime failed")
