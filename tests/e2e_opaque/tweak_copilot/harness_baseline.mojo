"""Pre-M1/M2/M3 Baseline Sanity Harness (`tests/e2e_opaque/tweak_copilot/harness_baseline.mojo`).

Uses ONLY symbols currently present on the `tweak-panel` branch so `--baseline-only`
compiles strictly with `-I src -I tests -O3 --fp-mode contract=off --Werror` and passes
before M1/M2/M3 land.
"""
from std.collections import List
from std.ffi import external_call
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.devtools.acp_client import ACP_READY
from flint.devtools.tweaks import TWEAK_KEY_TOGGLE, TweakPanel
from flint.platform.input import InputState
from flint.platform.os import env_value, make_dirs, remove_file, write_bytes
from flint.render.font import SdfFont
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RenderWorld,
    ScalableRenderer,
)
from flint.render.simd_canvas import SimdCanvas
from flint.render.ui_cpu_raster import rasterize_ui_draw_list_cpu
from flint.studio.agent_bridge import StudioAgentRuntime
from flint.studio.agent_bus import (
    AgentTelemetryBus,
    ROLE_GAMEPLAY_CODER,
    ROLE_SCENE_BUILDER,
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
)
from flint.studio.agent_panel import (
    AgentMissionControlPanel,
    PANEL_ACT_QUEUE_PROMPT,
    PANEL_ACT_RUN_PROMPT,
)
from flint.studio.code_drawer import CodeDrawer
from flint.studio.notifications import ToastManager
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


def _write_text(path: String, text: String) raises:
    var b = List[UInt8](text.as_bytes())
    assert_true(write_bytes(path, b), "write_bytes failed: " + path)


def _temp_root() -> String:
    var base = env_value("TMPDIR")
    if base.byte_length() == 0:
        base = "/tmp"
    return base + "/flint_e2e_base_" + String(Int(external_call["getpid", Int32]()))


def _rmdir(path: String):
    var owned = path
    _ = external_call["rmdir", Int32](owned.as_c_string_span())


def base_tweak_panel_cpu_render_and_input() raises:
    var p = TweakPanel(path="tweaks_cpu.cfg", visible=False)
    _ = p.number("camera.distance", 10.0, 2.0, 40.0, 0.5)
    _ = p.toggle("lighting.shadows", True)
    var opts = List[String]()
    opts.append("fast")
    opts.append("quality")
    _ = p.choice("render.mode", opts^)

    var canvas = SimdCanvas(640, 360)
    p.render(canvas)
    var blank = canvas.pixels[50 * 640 + 500]

    var inp = InputState()
    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, True)
    assert_true(p.handle_input(inp))
    assert_true(p.visible)

    p.render(canvas)
    var cx = p.panel_x() + p.panel_width() // 2
    var cy = p.panel_y() + p.panel_height() // 2
    assert_true(canvas.pixels[cy * 640 + cx] != blank)


def base_tweak_panel_save_load_ab() raises:
    var root_dir = _temp_root()
    var cfg_dir = root_dir + "/base_cfg"
    _ = make_dirs(cfg_dir)
    var cfg_path = cfg_dir + "/tweaks.cfg"
    _ = remove_file(cfg_path)
    try:
        var p = TweakPanel(path=cfg_path, visible=True)
        _ = p.number("camera.fov", 60.0, 30.0, 110.0, 1.0)
        _ = p.toggle("fx.bloom", False)
        assert_true(p.set("camera.fov", 82.0))
        assert_true(p.set("fx.bloom", 1.0))
        assert_true(p.save())

        var q = TweakPanel(path=cfg_path, visible=False)
        _ = q.number("camera.fov", 60.0, 30.0, 110.0, 1.0)
        _ = q.toggle("fx.bloom", False)
        assert_equal(q.load(), 2)
        assert_equal(q.get("camera.fov"), Float32(82.0))
        assert_true(q.on("fx.bloom"))

        q.ab_step()
        _ = q.set("camera.fov", 95.0)
        q.ab_step()
        assert_equal(q.ab_label(), "A")
        assert_equal(q.get("camera.fov"), Float32(82.0))
        q.ab_step()
        assert_equal(q.ab_label(), "B")
        assert_equal(q.get("camera.fov"), Float32(95.0))
        q.ab_end()
        assert_equal(q.ab_label(), "")
    finally:
        _ = remove_file(cfg_path)
        _rmdir(cfg_dir)
        _rmdir(root_dir)


def base_ui_draw_list_and_scalable_renderer_tier0() raises:
    var ui = UiDrawList()
    ui.push_clip(0, 0, 160, 120)
    ui.add_rect(10.0, 10.0, 32.0, 20.0, 0xFFFF6600)
    ui.pop_clip()
    assert_equal(len(ui.clip_stack), 0)
    assert_equal(ui.count(), 1)

    var canvas = SimdCanvas(160, 120)
    var fonts = List[SdfFont]()
    rasterize_ui_draw_list_cpu(canvas, ui, fonts)
    assert_equal(canvas.pixels[18 * 160 + 20], UInt32(0xFFFF6600))

    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=160, height=120)
    var rw = RenderWorld()
    assert_true(ren.render_world(rw, ui, capture_readback=True))
    var px = ren.readback_pixels()
    assert_equal(len(px), 160 * 120)
    assert_equal(px[18 * 160 + 20], UInt32(0xFFFF6600))
    ren.shutdown()


def base_agent_launch_resolution_and_preamble() raises:
    var root_dir = _temp_root()
    var lt_dir = root_dir + "/launch_test"
    var bin_dir = lt_dir + "/bin"
    var proj_dir = lt_dir + "/proj"
    _ = make_dirs(bin_dir)
    _ = make_dirs(proj_dir)
    var fake_bin = bin_dir + "/claude-agent-acp"
    var toml_path = proj_dir + "/flint.toml"
    try:
        _write_text(fake_bin, "#!/bin/sh\nexit 0\n")
        var owned = fake_bin
        _ = external_call["chmod", Int32](owned.as_c_string_span(), UInt32(0o755))

        var path_env = bin_dir
        assert_equal(find_on_path("claude-agent-acp", path_env), fake_bin)
        assert_equal(agent_command_from_toml('[agent]\ncommand = "codex-acp"\n'), "codex-acp")

        var c_path = resolve_agent(proj_dir, "", path_env)
        assert_equal(c_path.source, AGENT_SOURCE_PATH)
        assert_true(c_path.found())

        _write_text(toml_path, '[agent]\ncommand = "gemini --experimental-acp"\n')
        var c_toml = resolve_agent(proj_dir, "", path_env)
        assert_equal(c_toml.source, AGENT_SOURCE_TOML)

        var c_env = resolve_agent(proj_dir, "custom-acp", path_env)
        assert_equal(c_env.source, AGENT_SOURCE_ENV)

        var c_off = resolve_agent(proj_dir, "off", path_env)
        assert_equal(c_off.source, AGENT_SOURCE_OFF)
        assert_false(c_off.found())

        _ = remove_file(toml_path)
        var c_none = resolve_agent(proj_dir, "", "/nonexistent_e2e_bin")
        assert_equal(c_none.source, AGENT_SOURCE_NONE)

        var pre = session_preamble(ROLE_GAMEPLAY_CODER, "/tmp/demo")
        assert_true(pre.find("Gameplay Coder").or_else(-1) >= 0)
        assert_true(pre.find("TweakPanel").or_else(-1) >= 0)
    finally:
        _ = remove_file(toml_path)
        _ = remove_file(fake_bin)
        _rmdir(bin_dir)
        _rmdir(proj_dir)
        _rmdir(lt_dir)
        _rmdir(root_dir)


def base_agent_runtime_headless_prompt_steer_and_queue() raises:
    var rt = StudioAgentRuntime()
    var bus = AgentTelemetryBus()
    var drawer = CodeDrawer()
    var toasts = ToastManager()

    rt.configure_agent(AgentChoice("fake-acp", "Fake", AGENT_SOURCE_ENV), ".", "", "flint-studio")
    var aid = rt.start_acp_headless(bus, ROLE_SCENE_BUILDER, ".", 0.0)
    rt.acp.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.1, Float32(0.016))
    rt.acp.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"base-1"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.2, Float32(0.016))
    assert_equal(rt.acp.state, ACP_READY)
    _ = rt.acp.take_outbound_log()

    _ = bus.begin_turn(aid, "Spawn orb", List[UInt8](), 0, 0.3)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Spawn orb", toasts, 0.3), 1)
    assert_true(rt.acp.busy())

    rt.queue_followup(aid, ROLE_SCENE_BUILDER, "Add light")
    assert_equal(rt.followup_count(), 1)
    assert_equal(rt.take_ready_followup(bus)[2], "")

    rt.acp.feed_text('{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}\n')
    rt.poll_runtime(bus, drawer, toasts, 0.4, Float32(0.016))
    var next = rt.take_ready_followup(bus)
    assert_equal(next[2], "Add light")
    assert_equal(rt.followup_count(), 0)

    _ = bus.begin_turn(aid, "Build wall", List[UInt8](), 0, 0.5)
    assert_equal(rt.submit_prompt(bus, aid, ROLE_SCENE_BUILDER, "Build wall", toasts, 0.5), 1)
    _ = rt.acp.take_outbound_log()
    rt.steer_cancel(bus, aid, 0.6)
    assert_true(_joined(rt.acp.take_outbound_log()).find("session/cancel").or_else(-1) >= 0)
    assert_equal(rt.swallow_done, 1)


def base_agent_panel_render_and_prompt_enter() raises:
    var panel = AgentMissionControlPanel()
    var bus = AgentTelemetryBus()
    var theme = StudioTheme.flint_obsidian()
    var font = SdfFont()
    var aid = bus.create_session(ROLE_SCENE_BUILDER, "Scene Builder", 1)

    # Click prompt well (around y=126 inside 0..360 x 0..680)
    var dl = UiDrawList()
    var inp = InputState()
    inp.begin_frame()
    inp.move_mouse(Float32(100.0), Float32(126.0))
    inp.set_mouse(0, True)
    _ = panel.render_and_update(dl, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp, Float32(0.016), Float32(0.1))
    assert_true(panel.prompt_focused)

    # Type text + Enter while idle -> PANEL_ACT_RUN_PROMPT
    var dl2 = UiDrawList()
    var inp2 = InputState()
    inp2.begin_frame()
    inp2.text_input_utf8 = "Spawn beacon"
    inp2.set_logical_key(257, True)
    var acts = panel.render_and_update(dl2, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp2, Float32(0.016), Float32(0.2))
    assert_equal(len(acts), 1)
    assert_equal(acts[0].kind, PANEL_ACT_RUN_PROMPT)
    assert_equal(acts[0].text, "Spawn beacon")

    # Make session busy, type + Shift+Enter -> PANEL_ACT_QUEUE_PROMPT
    _ = bus.begin_turn(aid, "Spawn beacon", List[UInt8](), 0, 0.2)
    var dl3 = UiDrawList()
    var inp3 = InputState()
    inp3.begin_frame()
    inp3.move_mouse(Float32(100.0), Float32(126.0))
    inp3.set_mouse(0, True)
    _ = panel.render_and_update(dl3, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp3, Float32(0.016), Float32(0.3))
    var dl4 = UiDrawList()
    var inp4 = InputState()
    inp4.begin_frame()
    inp4.text_input_utf8 = "Add shadow"
    inp4.set_logical_key(340, True)
    inp4.set_logical_key(257, True)
    var acts2 = panel.render_and_update(dl4, bus, theme, -1, font, 0.0, 0.0, 360.0, 680.0, inp4, Float32(0.016), Float32(0.4))
    assert_equal(len(acts2), 1)
    assert_equal(acts2[0].kind, PANEL_ACT_QUEUE_PROMPT)
    assert_equal(acts2[0].text, "Add shadow")


def main() raises:
    var parsed = _parse_args()
    var tier = parsed[0]
    var flt = parsed[1]
    var passed = 0
    var failed = 0

    if tier == "1" or tier == "all":
        if _should_run("base_tweak_panel_cpu_render_and_input", flt):
            try:
                base_tweak_panel_cpu_render_and_input()
                print("[PASS] base_tweak_panel_cpu_render_and_input")
                passed += 1
            except e:
                print("[FAIL] base_tweak_panel_cpu_render_and_input: " + String(e))
                failed += 1
        if _should_run("base_tweak_panel_save_load_ab", flt):
            try:
                base_tweak_panel_save_load_ab()
                print("[PASS] base_tweak_panel_save_load_ab")
                passed += 1
            except e:
                print("[FAIL] base_tweak_panel_save_load_ab: " + String(e))
                failed += 1
        if _should_run("base_ui_draw_list_and_scalable_renderer_tier0", flt):
            try:
                base_ui_draw_list_and_scalable_renderer_tier0()
                print("[PASS] base_ui_draw_list_and_scalable_renderer_tier0")
                passed += 1
            except e:
                print("[FAIL] base_ui_draw_list_and_scalable_renderer_tier0: " + String(e))
                failed += 1
        if _should_run("base_agent_launch_resolution_and_preamble", flt):
            try:
                base_agent_launch_resolution_and_preamble()
                print("[PASS] base_agent_launch_resolution_and_preamble")
                passed += 1
            except e:
                print("[FAIL] base_agent_launch_resolution_and_preamble: " + String(e))
                failed += 1
        if _should_run("base_agent_runtime_headless_prompt_steer_and_queue", flt):
            try:
                base_agent_runtime_headless_prompt_steer_and_queue()
                print("[PASS] base_agent_runtime_headless_prompt_steer_and_queue")
                passed += 1
            except e:
                print("[FAIL] base_agent_runtime_headless_prompt_steer_and_queue: " + String(e))
                failed += 1
        if _should_run("base_agent_panel_render_and_prompt_enter", flt):
            try:
                base_agent_panel_render_and_prompt_enter()
                print("[PASS] base_agent_panel_render_and_prompt_enter")
                passed += 1
            except e:
                print("[FAIL] base_agent_panel_render_and_prompt_enter: " + String(e))
                failed += 1

    print("[SUMMARY] " + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error("harness_baseline failed")
