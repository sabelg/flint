"""The Agents panel's real agent: which one Studio picks, and how a prompt reaches it.

Headless: a fake executable stands in for an ACP agent on PATH, and the ACP session is
driven with `start_headless` + `feed_text`, so no agent runs and no account is used.
"""
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true
from flint.devtools.acp_client import ACP_READY, ACP_STARTING, AcpClient
from flint.platform.input import InputState
from flint.platform.os import make_dirs, remove_file, write_bytes
from flint.render.font import SdfFont
from flint.studio.agent_bridge import StudioAgentRuntime
from flint.studio.agent_bus import (
    AGENT_STATUS_WAITING_APPROVAL,
    APPROVAL_EDITS,
    AgentTelemetryBus,
    ROLE_GAMEPLAY_CODER,
    ROLE_SCENE_BUILDER,
    STEP_REJECTED,
)
from flint.studio.agent_launch import (
    AGENT_SOURCE_ENV,
    AGENT_SOURCE_NONE,
    AGENT_SOURCE_OFF,
    AGENT_SOURCE_PATH,
    AGENT_SOURCE_TOML,
    AgentChoice,
    agent_command_from_toml,
    find_on_path,
    resolve_agent,
    session_preamble,
    trust_project_agent_command,
)
from flint.studio.agent_panel import (
    AgentMissionControlPanel,
    PANEL_ACT_CLEAR_QUEUED_PROMPTS,
    PANEL_ACT_REMOVE_QUEUED_PROMPT,
)
from flint.studio.code_drawer import CodeDrawer
from flint.studio.notifications import ToastManager
from flint.ui.animator import UI_ANIM_INSTANT
from flint.ui.draw_list import UiDrawList
from flint.ui.theme import StudioTheme


def _write(path: String, text: String) raises:
    var bytes = List[UInt8](text.as_bytes())
    assert_true(write_bytes(path, bytes), path)


def _chmod_x(path: String):
    var owned = path
    _ = external_call["chmod", Int32](owned.as_c_string_span(), UInt32(0o755))


def _joined(lines: List[String]) -> String:
    var out = String()
    for i in range(len(lines)):
        out += lines[i] + "\n"
    return out^


def test_toml_command() raises:
    assert_equal(agent_command_from_toml("[agent]\ncommand = \"claude-agent-acp\"\n"), "claude-agent-acp")
    assert_equal(
        agent_command_from_toml("[app]\ncommand = \"nope\"\n\n[agent] # who helps\ncommand = 'gemini --experimental-acp'  # Gemini\n[build]\n"),
        "gemini --experimental-acp",
    )
    assert_equal(agent_command_from_toml("[agent]\n# command = \"x\"\n"), "")
    assert_equal(agent_command_from_toml("[app]\nname = \"x\"\n"), "")


def test_resolve_order() raises:
    var root = String("build/test_agent_copilot")
    _ = make_dirs(root + "/bin")
    _ = make_dirs(root + "/proj")
    _ = remove_file(root + "/proj/flint.toml")
    var fake = root + "/bin/claude-agent-acp"
    _write(fake, "#!/bin/sh\nexit 0\n")
    _chmod_x(fake)
    var path_env = "/nonexistent:" + root + "/bin"

    # PATH: the first known agent found.
    assert_equal(find_on_path("claude-agent-acp", path_env), fake)
    assert_equal(find_on_path("no-such-agent", path_env), "")
    var c = resolve_agent(root + "/proj", "", path_env)
    assert_equal(c.source, AGENT_SOURCE_PATH)
    assert_equal(c.command, fake)
    assert_equal(c.label, "Claude Code")

    # Untrusted flint.toml is blocked (falls back to PATH, surfaces untrusted_toml_command);
    # once explicitly trusted, flint.toml beats PATH.
    var trust_file = root + "/trusted_agents.cfg"
    _ = remove_file(trust_file)
    _write(root + "/proj/flint.toml", "[agent]\ncommand = \"codex-acp --model x\"\n")
    c = resolve_agent(root + "/proj", "", path_env, trust_file)
    assert_equal(c.source, AGENT_SOURCE_PATH)
    assert_equal(c.command, fake)
    assert_equal(c.untrusted_toml_command, "codex-acp --model x")
    assert_true(trust_project_agent_command(root + "/proj", "codex-acp --model x", trust_file))
    c = resolve_agent(root + "/proj", "", path_env, trust_file)
    assert_equal(c.source, AGENT_SOURCE_TOML)
    assert_equal(c.command, "codex-acp --model x")
    assert_equal(c.label, "Codex")

    # FLINT_AGENT beats both, and "off" turns agents off.
    c = resolve_agent(root + "/proj", "my-agent --acp", path_env)
    assert_equal(c.source, AGENT_SOURCE_ENV)
    assert_equal(c.command, "my-agent --acp")
    c = resolve_agent(root + "/proj", "off", path_env)
    assert_equal(c.source, AGENT_SOURCE_OFF)
    assert_false(c.found())

    # Nothing anywhere.
    _ = remove_file(root + "/proj/flint.toml")
    c = resolve_agent(root + "/proj", "", "/nonexistent")
    assert_equal(c.source, AGENT_SOURCE_NONE)
    assert_true(c.describe().find("claude-agent-acp").or_else(-1) >= 0)


def test_prompt_waits_for_the_agent_then_carries_the_brief() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()

    # No agent configured: the prompt is refused, so Studio can say how to set one up.
    var aid = bus.create_session(ROLE_GAMEPLAY_CODER, "", 0)
    _ = bus.begin_turn(aid, "x", List[UInt8](), 0, 0.0)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_GAMEPLAY_CODER, "x", toasts, 0.0), -1)

    rt.configure_agent(AgentChoice("fake-acp", "Fake", AGENT_SOURCE_ENV), "/tmp/proj", "", "flint-studio")
    assert_true(rt.agent_configured())
    # The agent is still connecting (as just after Studio starts it): the prompt waits.
    _ = rt._ensure_interactive_slot()
    rt.acp_pool[0].client.start_headless("/tmp/proj", 0.0)
    _ = rt.acp_pool[0].client.take_outbound_log()
    _ = bus.begin_turn(aid, "Add a jump", List[UInt8](), 0, 0.1)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_GAMEPLAY_CODER, "Add a jump", toasts, 0.1), 0)
    assert_equal(rt.pending_prompt, "Add a jump")
    rt.poll_runtime(bus, drawer, toasts, 0.2, Float32(0.016))
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/prompt").or_else(-1) < 0)

    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.3, Float32(0.016))
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.4, Float32(0.016))
    assert_equal(rt.acp_pool[0].client.state, ACP_READY)
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    var sent = _joined(rt.acp_pool[0].client.take_outbound_log())
    assert_true(sent.find("session/prompt").or_else(-1) >= 0, sent)
    assert_true(sent.find("Add a jump").or_else(-1) >= 0, sent)
    assert_true(sent.find("Gameplay Coder").or_else(-1) >= 0, "the first prompt carries the role brief: " + sent)
    assert_true(sent.find("TweakPanel").or_else(-1) >= 0, sent)
    assert_equal(rt.pending_prompt, "")

    # The turn ends; the next prompt in the same session goes straight out, without the brief.
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.6, Float32(0.016))
    assert_false(rt.primary_acp_busy())
    _ = bus.begin_turn(aid, "Make it higher", List[UInt8](), 0, 0.7)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_GAMEPLAY_CODER, "Make it higher", toasts, 0.7), 1)
    sent = _joined(rt.acp_pool[0].client.take_outbound_log())
    assert_true(sent.find("Make it higher").or_else(-1) >= 0, sent)
    assert_true(sent.find("Gameplay Coder").or_else(-1) < 0, sent)

    # While a turn runs, another prompt is turned away rather than lost.
    _ = bus.begin_turn(aid, "Also add fog", List[UInt8](), 0, 0.8)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_GAMEPLAY_CODER, "Also add fog", toasts, 0.8), -1)


def test_failed_start_ends_the_turn() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ = make_dirs("build/test_agent_copilot")
    rt.configure_agent(
        AgentChoice("/nonexistent/agent-acp", "Ghost", AGENT_SOURCE_ENV),
        ".",
        "",
        "flint-studio",
        "build/test_agent_copilot/agent.log",
    )
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    _ = bus.begin_turn(aid, "Build a house", List[UInt8](), 0, 0.0)
    var r = rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Build a house", toasts, 0.0)
    # The shell starts, then the missing program makes it exit: the prompt is dropped with a notice.
    var t = 0.1
    for _ in range(200):
        rt.poll_runtime(bus, drawer, toasts, t, Float32(0.016))
        if rt.pending_prompt.byte_length() == 0:
            break
        _ = external_call["usleep", Int32](UInt32(10000))
        t += 0.01
    assert_true(r <= 0)
    assert_equal(rt.pending_prompt, "")
    var said = False
    for i in range(len(toasts.items)):
        if toasts.items[i].title.find("Ghost").or_else(-1) >= 0:
            said = True
    assert_true(said, "a failed start is reported")


def test_preamble_names_the_tools() raises:
    var p = session_preamble(ROLE_SCENE_BUILDER, "/games/sunspire")
    assert_true(p.find("/games/sunspire").or_else(-1) >= 0)
    assert_true(p.find("render.capture_viewport").or_else(-1) >= 0)
    assert_true(p.find("Scene Builder").or_else(-1) >= 0)


def _ready_runtime(mut rt: StudioAgentRuntime, mut bus: AgentTelemetryBus, mut drawer: CodeDrawer, mut toasts: ToastManager) raises:
    rt.configure_agent(AgentChoice("fake-acp", "Fake", AGENT_SOURCE_ENV), "/tmp/proj", "", "flint-studio")
    _ = rt._ensure_interactive_slot()
    rt.acp_pool[0].client.start_headless("/tmp/proj", 0.0)
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.1, Float32(0.016))
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-steer"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.2, Float32(0.016))
    assert_equal(rt.acp_pool[0].client.state, ACP_READY)
    _ = rt.acp_pool[0].client.take_outbound_log()


def test_steer_redirects_a_running_turn() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    _ = bus.begin_turn(aid, "Build a castle", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Build a castle", toasts, 0.3), 1)
    assert_true(rt.primary_acp_busy())
    _ = rt.acp_pool[0].client.take_outbound_log()

    # Steer: the turn is cancelled and closed; the new prompt waits for the agent to wind down.
    rt.steer_cancel(bus, aid, 0.4)
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    _ = bus.begin_turn(aid, "Make it a tower", List[UInt8](), 0, 0.4)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Make it a tower", toasts, 0.4, queue_if_busy=True), 0)
    assert_equal(rt.pending_prompt, "Make it a tower")

    # The agent answers the cancelled prompt: that end is swallowed (it must not close the new
    # turn), and the steer goes out.
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    rt.poll_runtime(bus, drawer, toasts, 0.6, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.pending_prompt, "")
    var sent = _joined(rt.acp_pool[0].client.take_outbound_log())
    assert_true(sent.find("Make it a tower").or_else(-1) >= 0, sent)
    var si = bus.find_session_index(aid)
    assert_true(bus.sessions[si].is_busy(), "the steered turn stays open")


def test_queued_followups_run_after_the_turn() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid = bus.create_session(ROLE_GAMEPLAY_CODER, "", 0)
    _ = bus.begin_turn(aid, "Add a jump", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_GAMEPLAY_CODER, "Add a jump", toasts, 0.3), 1)
    rt.queue_followup(aid, ROLE_GAMEPLAY_CODER, "Then add a double jump")
    rt.queue_followup(aid, ROLE_GAMEPLAY_CODER, "And a dash")
    assert_equal(rt.followup_count(), 2)
    # Nothing comes out while the turn runs.
    assert_equal(rt.take_ready_followup(bus)[2], "")
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.4, Float32(0.016))
    var next = rt.take_ready_followup(bus)
    assert_equal(next[2], "Then add a double jump")
    assert_equal(next[0], aid)
    assert_equal(rt.followup_count(), 1)


def test_cancel_while_connecting_clears_pending_prompt() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    rt.configure_agent(AgentChoice("fake-acp", "Fake", AGENT_SOURCE_ENV), "/tmp/proj", "", "flint-studio")
    var aid = rt.start_acp_headless(bus, ROLE_SCENE_BUILDER, "/tmp/proj", 0.0)
    _ = rt.acp_pool[0].client.take_outbound_log()
    _ = bus.begin_turn(aid, "Build a tower", List[UInt8](), 0, 0.1)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Build a tower", toasts, 0.1), 0)
    assert_equal(rt.pending_prompt, "Build a tower")

    rt.cancel_active_turn(bus, aid, 0.2)
    assert_equal(rt.pending_prompt, "")
    assert_equal(rt.swallow_done, 0)
    var si = bus.find_session_index(aid)
    assert_false(bus.sessions[si].is_busy())

    # Complete handshake -> cancelled pending_prompt must never be sent.
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.3, Float32(0.016))
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-conn-cancel"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.4, Float32(0.016))
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/prompt").or_else(-1) < 0)


def test_cancel_clears_followups_and_swallows_stale_done() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    _ = bus.begin_turn(aid, "First", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "First", toasts, 0.3), 1)
    _ = rt.acp_pool[0].client.take_outbound_log()

    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Followup A")
    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Followup B")
    assert_equal(rt.followup_count(), 2)

    rt.cancel_active_turn(bus, aid, 0.4)
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    assert_equal(rt.swallow_done, 1)
    assert_equal(rt.followup_count(), 0)
    assert_equal(rt.take_ready_followup(bus)[2], "")
    var si = bus.find_session_index(aid)
    assert_false(bus.sessions[si].is_busy())

    # Stale cancelled response arrives -> swallowed cleanly, nothing queued runs.
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.take_ready_followup(bus)[2], "")
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("Followup").or_else(-1) < 0)


def test_cancel_then_immediate_reprompt_while_busy() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    _ = bus.begin_turn(aid, "Old", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Old", toasts, 0.3), 1)
    _ = rt.acp_pool[0].client.take_outbound_log()

    rt.cancel_active_turn(bus, aid, 0.4)
    assert_equal(rt.swallow_done, 1)
    assert_true(rt.primary_acp_busy())

    # Immediate re-prompt with queue_if_busy=False while cancelled turn is still winding down.
    _ = bus.begin_turn(aid, "Fresh", List[UInt8](), 0, 0.45)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Fresh", toasts, 0.45, queue_if_busy=False), 0)
    assert_equal(rt.pending_prompt, "Fresh")

    # Stale cancelled result for id=3 arrives -> swallow_done drops to 0 and "Fresh" sends as id=4.
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    rt.poll_runtime(bus, drawer, toasts, 0.6, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.pending_prompt, "")
    var sent = _joined(rt.acp_pool[0].client.take_outbound_log())
    assert_true(sent.find("Fresh").or_else(-1) >= 0, sent)
    var si = bus.find_session_index(aid)
    assert_true(bus.sessions[si].is_busy(), "fresh turn stays busy after stale cancel")

    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.7, Float32(0.016))
    assert_false(bus.sessions[si].is_busy())


def test_cancel_followed_by_ae_error_clears_swallow_done() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    _ = bus.begin_turn(aid, "T1", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "T1", toasts, 0.3), 1)
    rt.cancel_active_turn(bus, aid, 0.4)
    assert_equal(rt.swallow_done, 1)

    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"error":{"code":-32000,"message":"aborted"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    var si = bus.find_session_index(aid)
    assert_false(bus.sessions[si].is_busy())

    _ = bus.begin_turn(aid, "T2", List[UInt8](), 0, 0.6)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "T2", toasts, 0.6), 1)
    assert_true(bus.sessions[si].is_busy())
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.7, Float32(0.016))
    assert_false(bus.sessions[si].is_busy())


def test_cancel_mismatched_agent_preserves_other_agent() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid1 = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    var aid2 = bus.create_session(ROLE_GAMEPLAY_CODER, "", 0)
    _ = bus.begin_turn(aid1, "Active work", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid1, ROLE_SCENE_BUILDER, "Active work", toasts, 0.3), 1)
    rt.queue_followup(aid1, ROLE_SCENE_BUILDER, "Keep aid1")
    rt.queue_followup(aid2, ROLE_GAMEPLAY_CODER, "Drop aid2")

    rt.cancel_active_turn(bus, aid2, 0.4)
    assert_true(rt.primary_acp_busy())
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.followup_count(), 1)
    assert_equal(rt.followup_agents[0], aid1)
    assert_equal(rt.followup_texts[0], "Keep aid1")


def test_remove_followup_and_clear_followups() raises:
    var rt = StudioAgentRuntime()
    rt.queue_followup(UInt32(10), ROLE_SCENE_BUILDER, "First")
    rt.queue_followup(UInt32(20), ROLE_GAMEPLAY_CODER, "Second")
    rt.queue_followup(UInt32(30), ROLE_SCENE_BUILDER, "Third")
    assert_equal(rt.followup_count(), 3)
    assert_false(rt.remove_followup(-1))
    assert_false(rt.remove_followup(3))
    assert_true(rt.remove_followup(1))
    assert_equal(rt.followup_count(), 2)
    assert_equal(rt.followup_agents[0], UInt32(10))
    assert_equal(rt.followup_roles[0], ROLE_SCENE_BUILDER)
    assert_equal(rt.followup_texts[0], "First")
    assert_equal(rt.followup_agents[1], UInt32(30))
    assert_equal(rt.followup_roles[1], ROLE_SCENE_BUILDER)
    assert_equal(rt.followup_texts[1], "Third")

    rt.clear_followups()
    assert_equal(rt.followup_count(), 0)
    assert_equal(len(rt.followup_agents), 0)
    assert_equal(len(rt.followup_roles), 0)
    rt.clear_followups()
    assert_equal(rt.followup_count(), 0)


def test_panel_queued_prompts_ui_and_actions() raises:
    var panel = AgentMissionControlPanel()
    panel.anim_mode = UI_ANIM_INSTANT
    var bus = AgentTelemetryBus()
    _ = bus.create_session(ROLE_SCENE_BUILDER, "", APPROVAL_EDITS)
    var theme = StudioTheme.flint_obsidian()
    var font = SdfFont()

    var dl_empty = UiDrawList()
    var inp_idle = InputState()
    _ = panel.render_and_update(
        dl_empty, bus, theme, 0, font,
        0.0, 0.0, 360.0, 680.0, inp_idle,
        Float32(1.0 / 60.0), Float32(1.0),
    )

    var q = List[String]()
    q.append("Add fog")
    q.append("Tune key light")
    var dl_q = UiDrawList()
    _ = panel.render_and_update(
        dl_q, bus, theme, 0, font,
        0.0, 0.0, 360.0, 680.0, inp_idle,
        Float32(1.0 / 60.0), Float32(1.0),
        queued_prompts=q,
    )
    assert_true(dl_q.count() > dl_empty.count() + 4)
    assert_equal(len(dl_q.clip_stack), 0)

    var saw_rm0 = False
    var saw_rm1 = False
    var saw_clear = False
    for py in range(150, 236, 6):
        for px in range(290, 354, 6):
            var dl_c = UiDrawList()
            var cin = InputState()
            cin.begin_frame()
            cin.move_mouse(Float32(px), Float32(py))
            cin.set_mouse(0, True)
            var acts = panel.render_and_update(
                dl_c, bus, theme, 0, font,
                0.0, 0.0, 360.0, 680.0, cin,
                Float32(1.0 / 60.0), Float32(1.0),
                queued_prompts=q,
            )
            for ai in range(len(acts)):
                if acts[ai].kind == PANEL_ACT_REMOVE_QUEUED_PROMPT:
                    if acts[ai].step_index == 0:
                        saw_rm0 = True
                    elif acts[ai].step_index == 1:
                        saw_rm1 = True
                elif acts[ai].kind == PANEL_ACT_CLEAR_QUEUED_PROMPTS:
                    saw_clear = True
    assert_true(saw_rm0 and saw_rm1 and saw_clear)


def test_steer_then_cancel_then_fresh_turn_closes_cleanly() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    var si = bus.find_session_index(aid)

    _ = bus.begin_turn(aid, "Turn 1", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Turn 1", toasts, 0.3), 1)
    assert_true(rt.primary_acp_busy())
    _ = rt.acp_pool[0].client.take_outbound_log()

    # Steer while id=3 is active -> swallow_done becomes 1, Steer1 waits in pending_prompt.
    rt.steer_cancel(bus, aid, 0.4)
    assert_equal(rt.swallow_done, 1)
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    _ = bus.begin_turn(aid, "Steer 1", List[UInt8](), 0, 0.4)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Steer 1", toasts, 0.4, queue_if_busy=True), 0)
    assert_equal(rt.pending_prompt, "Steer 1")

    # Cancel (Stop/Esc) before id=3 finishes winding down -> swallow_done MUST stay 1 (never 2).
    rt.cancel_active_turn(bus, aid, 0.45)
    assert_equal(rt.swallow_done, 1)
    assert_equal(rt.pending_prompt, "")
    assert_false(bus.sessions[si].is_busy())
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/cancel").or_else(-1) < 0)

    # Cancelled response for id=3 arrives -> swallow_done drops to 0.
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_false(rt.primary_acp_busy())
    assert_false(bus.sessions[si].is_busy())

    # Fresh turn id=4 runs and closes cleanly on end_turn.
    _ = bus.begin_turn(aid, "Fresh Turn", List[UInt8](), 0, 0.6)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Fresh Turn", toasts, 0.6), 1)
    assert_true(rt.primary_acp_busy())
    assert_true(bus.sessions[si].is_busy())
    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.7, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_false(rt.primary_acp_busy())
    assert_false(bus.sessions[si].is_busy())


def test_repeated_steer_and_cancel_reprompt_cancel_keep_swallow_done_at_one() raises:
    # Part A: Steer -> Steer -> cancelled -> end_turn
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    var si = bus.find_session_index(aid)

    _ = bus.begin_turn(aid, "Base", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Base", toasts, 0.3), 1)
    _ = rt.acp_pool[0].client.take_outbound_log()

    rt.steer_cancel(bus, aid, 0.4)
    assert_equal(rt.swallow_done, 1)
    _ = bus.begin_turn(aid, "Steer A", List[UInt8](), 0, 0.4)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Steer A", toasts, 0.4, queue_if_busy=True), 0)
    _ = rt.acp_pool[0].client.take_outbound_log()

    rt.steer_cancel(bus, aid, 0.45)
    assert_equal(rt.swallow_done, 1)
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/cancel").or_else(-1) < 0)
    _ = bus.begin_turn(aid, "Steer B", List[UInt8](), 0, 0.45)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Steer B", toasts, 0.45, queue_if_busy=True), 0)
    assert_equal(rt.pending_prompt, "Steer B")

    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.5, Float32(0.016))
    rt.poll_runtime(bus, drawer, toasts, 0.6, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_equal(rt.pending_prompt, "")
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("Steer B").or_else(-1) >= 0)
    assert_true(bus.sessions[si].is_busy())

    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.7, Float32(0.016))
    assert_false(bus.sessions[si].is_busy())

    # Part B: Cancel -> Reprompt -> Cancel -> cancelled -> fresh Turn
    var rt2 = StudioAgentRuntime()
    var bus2 = AgentTelemetryBus()
    var drawer2 = CodeDrawer()
    var toasts2 = ToastManager()
    _ready_runtime(rt2, bus2, drawer2, toasts2)
    var aid2 = bus2.create_session(ROLE_SCENE_BUILDER, "", 0)
    var si2 = bus2.find_session_index(aid2)

    _ = bus2.begin_turn(aid2, "T1", List[UInt8](), 0, 0.3)
    assert_equal(rt2.submit_prompt(bus2, aid2, ROLE_SCENE_BUILDER, "T1", toasts2, 0.3), 1)
    rt2.cancel_active_turn(bus2, aid2, 0.4)
    assert_equal(rt2.swallow_done, 1)

    _ = bus2.begin_turn(aid2, "T2", List[UInt8](), 0, 0.42)
    assert_equal(rt2.submit_prompt(bus2, aid2, ROLE_SCENE_BUILDER, "T2", toasts2, 0.42, queue_if_busy=False), 0)
    assert_equal(rt2.pending_prompt, "T2")

    rt2.cancel_active_turn(bus2, aid2, 0.45)
    assert_equal(rt2.swallow_done, 1)
    assert_equal(rt2.pending_prompt, "")
    assert_false(bus2.sessions[si2].is_busy())

    rt2.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt2.poll_runtime(bus2, drawer2, toasts2, 0.5, Float32(0.016))
    assert_equal(rt2.swallow_done, 0)
    assert_false(rt2.primary_acp_busy())

    _ = bus2.begin_turn(aid2, "T3", List[UInt8](), 0, 0.6)
    assert_equal(rt2.submit_prompt(bus2, aid2, ROLE_SCENE_BUILDER, "T3", toasts2, 0.6), 1)
    assert_true(bus2.sessions[si2].is_busy())
    rt2.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}\n')
    rt2.poll_runtime(bus2, drawer2, toasts2, 0.7, Float32(0.016))
    assert_false(bus2.sessions[si2].is_busy())


def test_cancel_wildcard_zero_cancels_acp_demo_queues_and_all_busy_sessions() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid1 = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    var aid2 = bus.create_session(ROLE_GAMEPLAY_CODER, "", 0)
    var s1 = bus.find_session_index(aid1)
    var s2 = bus.find_session_index(aid2)

    _ = bus.begin_turn(aid1, "Active A1", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid1, ROLE_SCENE_BUILDER, "Active A1", toasts, 0.3), 1)
    _ = bus.begin_turn(aid2, "Active A2", List[UInt8](), 0, 0.35)
    rt.pending_prompt = String("Pending steer")
    rt.queue_followup(aid1, ROLE_SCENE_BUILDER, "Followup 1")
    rt.queue_followup(aid2, ROLE_GAMEPLAY_CODER, "Followup 2")
    rt.demo.active = True
    rt.demo.scene_agent_id = aid1
    rt.demo.coder_agent_id = aid2
    _ = rt.acp_pool[0].client.take_outbound_log()

    rt.cancel_active_turn(bus, UInt32(0), 0.5)
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    assert_equal(rt.swallow_done, 1)
    assert_equal(rt.pending_prompt, "")
    assert_equal(rt.followup_count(), 0)
    assert_false(rt.demo.active)
    assert_false(bus.sessions[s1].is_busy())
    assert_false(bus.sessions[s2].is_busy())

    rt.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.6, Float32(0.016))
    assert_equal(rt.swallow_done, 0)
    assert_false(rt.primary_acp_busy())


def test_busy_rejected_submit_preserves_acp_agent_id_and_pending_prompt() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()
    _ready_runtime(rt, bus, drawer, toasts)
    var aid1 = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    var aid2 = bus.create_session(ROLE_GAMEPLAY_CODER, "", 0)
    var s1 = bus.find_session_index(aid1)
    var s2 = bus.find_session_index(aid2)

    _ = bus.begin_turn(aid1, "A1 active", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid1, ROLE_SCENE_BUILDER, "A1 active", toasts, 0.3), 1)
    assert_equal(rt.acp_agent_id, aid1)
    _ = rt.acp_pool[0].client.take_outbound_log()

    # Busy-rejected prompt from aid2 must NOT clobber acp_agent_id.
    _ = bus.begin_turn(aid2, "A2 rejected", List[UInt8](), 0, 0.35)
    assert_equal(rt.submit_prompt(bus, aid2, ROLE_GAMEPLAY_CODER, "A2 rejected", toasts, 0.35, queue_if_busy=False), -1)
    assert_equal(rt.acp_agent_id, aid1)
    assert_equal(rt.acp_pool[0].agent_id, aid1)
    assert_false(bus.sessions[s2].is_busy())
    assert_true(bus.sessions[s1].is_busy())

    # Because acp_agent_id stayed aid1, cancelling aid1 cancels ACP cleanly.
    rt.cancel_active_turn(bus, aid1, 0.4)
    assert_true(_joined(rt.acp_pool[0].client.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    assert_equal(rt.swallow_done, 1)

    # First non-steering reprompt while swallow_done > 0 fills pending_prompt; second returns -1 without overwriting.
    _ = bus.begin_turn(aid1, "First reprompt", List[UInt8](), 0, 0.45)
    assert_equal(rt.submit_prompt(bus, aid1, ROLE_SCENE_BUILDER, "First reprompt", toasts, 0.45, queue_if_busy=False), 0)
    assert_equal(rt.pending_prompt, "First reprompt")
    assert_equal(rt.acp_agent_id, aid1)

    _ = bus.begin_turn(aid2, "Second reprompt", List[UInt8](), 0, 0.5)
    assert_equal(rt.submit_prompt(bus, aid2, ROLE_GAMEPLAY_CODER, "Second reprompt", toasts, 0.5, queue_if_busy=False), -1)
    assert_equal(rt.pending_prompt, "First reprompt")
    assert_equal(rt.acp_agent_id, aid1)
    assert_equal(rt.acp_pool[0].agent_id, aid1)
    assert_false(bus.sessions[s2].is_busy())


def test_swallowed_done_and_error_drop_answered_acp_approvals() raises:
    # Subtest A: swallowed AE_DONE drops answered ACP approvals on bus.
    var rt1 = StudioAgentRuntime()
    var bus1 = AgentTelemetryBus()
    var drawer1 = CodeDrawer()
    var toasts1 = ToastManager()
    _ready_runtime(rt1, bus1, drawer1, toasts1)
    var aid1 = bus1.create_session(ROLE_SCENE_BUILDER, "", 0)
    var s1 = bus1.find_session_index(aid1)

    _ = bus1.begin_turn(aid1, "T1", List[UInt8](), 0, 0.3)
    assert_equal(rt1.submit_prompt(bus1, aid1, ROLE_SCENE_BUILDER, "T1", toasts1, 0.3), 1)
    rt1.cancel_active_turn(bus1, aid1, 0.4)
    assert_equal(rt1.swallow_done, 1)

    rt1.acp_pool[0].client.feed_text(
        '{"jsonrpc":"2.0","id":901,"method":"session/request_permission","params":{"sessionId":"s-steer","toolCall":{"toolCallId":"tc-1","title":"Edit file","kind":"edit"},"options":[{"optionId":"allow","name":"Allow","kind":"allow_once"},{"optionId":"deny","name":"Deny","kind":"reject_once"}]}}\n'
        '{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n'
    )
    rt1.poll_runtime(bus1, drawer1, toasts1, 0.5, Float32(0.016))
    assert_equal(rt1.swallow_done, 0)
    assert_equal(len(bus1.pending_approvals), 0)
    assert_equal(len(bus1.sessions[s1].steps), 1)
    assert_equal(bus1.sessions[s1].steps[0].status, STEP_REJECTED)
    assert_false(bus1.sessions[s1].is_busy())

    # Subtest B: swallowed AE_ERROR drops answered ACP approvals on bus.
    var rt2 = StudioAgentRuntime()
    var bus2 = AgentTelemetryBus()
    var drawer2 = CodeDrawer()
    var toasts2 = ToastManager()
    _ready_runtime(rt2, bus2, drawer2, toasts2)
    var aid2 = bus2.create_session(ROLE_SCENE_BUILDER, "", 0)
    var s2 = bus2.find_session_index(aid2)

    _ = bus2.begin_turn(aid2, "T2", List[UInt8](), 0, 0.3)
    assert_equal(rt2.submit_prompt(bus2, aid2, ROLE_SCENE_BUILDER, "T2", toasts2, 0.3), 1)
    rt2.cancel_active_turn(bus2, aid2, 0.4)
    assert_equal(rt2.swallow_done, 1)

    rt2.acp_pool[0].client.feed_text(
        '{"jsonrpc":"2.0","id":902,"method":"session/request_permission","params":{"sessionId":"s-steer","toolCall":{"toolCallId":"tc-2","title":"Edit file 2","kind":"edit"},"options":[{"optionId":"allow","name":"Allow","kind":"allow_once"},{"optionId":"deny","name":"Deny","kind":"reject_once"}]}}\n'
        '{"jsonrpc":"2.0","id":3,"error":{"code":-32000,"message":"aborted"}}\n'
    )
    rt2.poll_runtime(bus2, drawer2, toasts2, 0.5, Float32(0.016))
    assert_equal(rt2.swallow_done, 0)
    assert_equal(len(bus2.pending_approvals), 0)
    assert_equal(len(bus2.sessions[s2].steps), 1)
    assert_equal(bus2.sessions[s2].steps[0].status, STEP_REJECTED)
    assert_false(bus2.sessions[s2].is_busy())


def test_two_normal_submits_while_connecting_preserves_first_prompt() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var toasts = ToastManager()
    rt.agent_label = String("MockAgent")
    rt.acp_command = String("mock-acp")
    var aid1 = rt.start_acp_headless(bus, ROLE_SCENE_BUILDER, ".", 0.0)
    assert_equal(rt.acp_pool[0].client.state, ACP_STARTING)
    assert_true(rt.primary_acp_active())
    assert_false(rt.primary_acp_busy())
    var s1 = bus.find_session_index(aid1)

    _ = bus.begin_turn(aid1, "First connecting", List[UInt8](), 0, 0.1)
    assert_equal(rt.submit_prompt(bus, aid1, ROLE_SCENE_BUILDER, "First connecting", toasts, 0.1, queue_if_busy=False), 0)
    assert_equal(rt.pending_prompt, "First connecting")
    assert_equal(rt.acp_agent_id, aid1)
    assert_true(bus.sessions[s1].is_busy())

    var aid2 = bus.create_session(ROLE_GAMEPLAY_CODER, "", 0)
    var s2 = bus.find_session_index(aid2)
    _ = bus.begin_turn(aid2, "Second connecting", List[UInt8](), 0, 0.2)
    assert_equal(rt.submit_prompt(bus, aid2, ROLE_GAMEPLAY_CODER, "Second connecting", toasts, 0.2, queue_if_busy=False), -1)
    assert_equal(rt.pending_prompt, "First connecting")
    assert_equal(rt.acp_agent_id, aid1)
    assert_true(bus.sessions[s1].is_busy())
    assert_false(bus.sessions[s2].is_busy())


def test_interim_permission_and_proposal_during_swallow_done() raises:
    # Subcase A: steer_cancel + submit_prompt("Steer1") -> Poll 1 AE_PERMISSION -> Poll 2 AE_DONE(cancelled)
    var rt1 = StudioAgentRuntime()
    var bus1 = AgentTelemetryBus()
    var drawer1 = CodeDrawer()
    var toasts1 = ToastManager()
    _ready_runtime(rt1, bus1, drawer1, toasts1)
    var aid1 = bus1.create_session(ROLE_SCENE_BUILDER, "", 0)
    var s1 = bus1.find_session_index(aid1)
    _ = bus1.begin_turn(aid1, "Turn 1", List[UInt8](), 0, 0.2)
    assert_equal(rt1.submit_prompt(bus1, aid1, ROLE_SCENE_BUILDER, "Turn 1", toasts1, 0.2), 1)
    rt1.steer_cancel(bus1, aid1, 0.3)
    assert_equal(rt1.swallow_done, 1)
    _ = bus1.begin_turn(aid1, "Steer1", List[UInt8](), 0, 0.3)
    assert_equal(rt1.submit_prompt(bus1, aid1, ROLE_SCENE_BUILDER, "Steer1", toasts1, 0.3, queue_if_busy=True), 0)

    rt1.acp_pool[0].client.feed_text(
        '{"jsonrpc":"2.0","id":901,"method":"session/request_permission","params":{"sessionId":"s-steer","toolCall":{"toolCallId":"tc-1","title":"Edit file","kind":"edit"},"options":[{"optionId":"allow","name":"Allow","kind":"allow_once"},{"optionId":"deny","name":"Deny","kind":"reject_once"}]}}\n'
    )
    rt1.poll_runtime(bus1, drawer1, toasts1, 0.4, Float32(0.016))
    assert_true(bus1.sessions[s1].status != AGENT_STATUS_WAITING_APPROVAL)
    assert_false(bus1.sessions[s1].active_callout.startswith("Approve: "))
    assert_equal(bus1.pending_approval_count(), 0)

    rt1.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt1.poll_runtime(bus1, drawer1, toasts1, 0.5, Float32(0.016))
    assert_equal(rt1.swallow_done, 0)
    assert_equal(bus1.pending_approval_count(), 0)
    assert_true(rt1.primary_acp_busy())
    assert_false(bus1.sessions[s1].active_callout.startswith("Approve: "))

    # Subcase B: cancel_active_turn -> Poll 1 AE_FILE_PROPOSAL -> Poll 2 AE_DONE(cancelled)
    var rt2 = StudioAgentRuntime()
    var bus2 = AgentTelemetryBus()
    var drawer2 = CodeDrawer()
    var toasts2 = ToastManager()
    _ready_runtime(rt2, bus2, drawer2, toasts2)
    var aid2 = bus2.create_session(ROLE_SCENE_BUILDER, "", 0)
    _ = bus2.begin_turn(aid2, "Turn 1", List[UInt8](), 0, 0.2)
    assert_equal(rt2.submit_prompt(bus2, aid2, ROLE_SCENE_BUILDER, "Turn 1", toasts2, 0.2), 1)
    rt2.cancel_active_turn(bus2, aid2, 0.3)
    assert_equal(rt2.swallow_done, 1)

    rt2.acp_pool[0].client.feed_text(
        '{"jsonrpc":"2.0","id":902,"method":"fs/write_text_file","params":{"sessionId":"s-steer","path":"src/main.mojo","content":"print(1)\\n"}}\n'
    )
    rt2.poll_runtime(bus2, drawer2, toasts2, 0.4, Float32(0.016))
    for ti in range(len(drawer2.tabs)):
        assert_false(drawer2.tabs[ti].has_proposal)
    assert_equal(bus2.pending_approval_count(), 0)

    rt2.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt2.poll_runtime(bus2, drawer2, toasts2, 0.5, Float32(0.016))
    assert_equal(rt2.swallow_done, 0)
    assert_equal(bus2.pending_approval_count(), 0)

    # Subcase C: cross-agent reprompt while swallow_done > 0 drops any stale approvals on bus
    var rt3 = StudioAgentRuntime()
    var bus3 = AgentTelemetryBus()
    var drawer3 = CodeDrawer()
    var toasts3 = ToastManager()
    _ready_runtime(rt3, bus3, drawer3, toasts3)
    var ca1 = bus3.create_session(ROLE_SCENE_BUILDER, "", 0)
    var ca2 = bus3.create_session(ROLE_GAMEPLAY_CODER, "", 0)
    _ = bus3.begin_turn(ca1, "CA1", List[UInt8](), 0, 0.2)
    assert_equal(rt3.submit_prompt(bus3, ca1, ROLE_SCENE_BUILDER, "CA1", toasts3, 0.2), 1)
    rt3.cancel_active_turn(bus3, ca1, 0.3)
    rt3.acp_pool[0].client.feed_text(
        '{"jsonrpc":"2.0","id":903,"method":"session/request_permission","params":{"sessionId":"s-steer","toolCall":{"toolCallId":"tc-3","title":"Edit file 3","kind":"edit"},"options":[{"optionId":"allow","name":"Allow","kind":"allow_once"},{"optionId":"deny","name":"Deny","kind":"reject_once"}]}}\n'
    )
    rt3.poll_runtime(bus3, drawer3, toasts3, 0.35, Float32(0.016))
    assert_equal(bus3.pending_approval_count(), 0)

    _ = bus3.begin_turn(ca2, "CA2 reprompt", List[UInt8](), 0, 0.4)
    assert_equal(rt3.submit_prompt(bus3, ca2, ROLE_GAMEPLAY_CODER, "CA2 reprompt", toasts3, 0.4), 0)
    assert_equal(rt3.acp_agent_id, ca2)

    rt3.acp_pool[0].client.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}\n')
    rt3.poll_runtime(bus3, drawer3, toasts3, 0.5, Float32(0.016))
    assert_equal(bus3.pending_approval_count(), 0)
    assert_equal(rt3.swallow_done, 0)


def test_panel_short_height_queued_prompts_no_collision() raises:
    var panel = AgentMissionControlPanel()
    panel.anim_mode = UI_ANIM_INSTANT
    var bus = AgentTelemetryBus()
    var theme = StudioTheme()
    var font = SdfFont()
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "", 0)
    _ = bus.begin_turn(aid, "Active task", List[UInt8](), 0, 0.0)
    bus.time_travel_active = True
    var q = List[String]()
    q.append("Queued short 1")
    q.append("Queued short 2")

    var py = 0
    while py < 240:
        var px = 0
        while px < 360:
            var dl = UiDrawList()
            var cin = InputState()
            cin.begin_frame()
            cin.move_mouse(Float32(px), Float32(py))
            cin.set_mouse(0, True)
            var acts = panel.render_and_update(
                dl, bus, theme, 0, font,
                0.0, 0.0, 360.0, 240.0, cin,
                Float32(1.0 / 60.0), Float32(1.0),
                queued_prompts=q,
            )
            assert_equal(len(dl.clip_stack), 0)
            assert_true(len(acts) <= 1)
            px += 4
        py += 4


def main() raises:
    test_toml_command()
    test_resolve_order()
    test_prompt_waits_for_the_agent_then_carries_the_brief()
    test_failed_start_ends_the_turn()
    test_preamble_names_the_tools()
    test_steer_redirects_a_running_turn()
    test_queued_followups_run_after_the_turn()
    test_cancel_while_connecting_clears_pending_prompt()
    test_cancel_clears_followups_and_swallows_stale_done()
    test_cancel_then_immediate_reprompt_while_busy()
    test_cancel_followed_by_ae_error_clears_swallow_done()
    test_cancel_mismatched_agent_preserves_other_agent()
    test_remove_followup_and_clear_followups()
    test_panel_queued_prompts_ui_and_actions()
    test_steer_then_cancel_then_fresh_turn_closes_cleanly()
    test_repeated_steer_and_cancel_reprompt_cancel_keep_swallow_done_at_one()
    test_cancel_wildcard_zero_cancels_acp_demo_queues_and_all_busy_sessions()
    test_busy_rejected_submit_preserves_acp_agent_id_and_pending_prompt()
    test_swallowed_done_and_error_drop_answered_acp_approvals()
    test_two_normal_submits_while_connecting_preserves_first_prompt()
    test_interim_permission_and_proposal_during_swallow_done()
    test_panel_short_height_queued_prompts_no_collision()
    print("[PASS] test_flint_v5_agent_copilot")
