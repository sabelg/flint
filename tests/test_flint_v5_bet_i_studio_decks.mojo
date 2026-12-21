"""End-to-End Verification Suite for Wave 3B Bet I — Studio Creative & Debug Decks,
Audio Copilot MCP, `.flook` A/B Wipe Curtain, Live 64-Arena `PANEL_FLINTGYM`,
and Autonomous RL-Policy Playtesting (`tests/test_flint_v5_bet_i_studio_decks.mojo`).
"""
from std.collections import List
from std.ffi import external_call
from std.math import isfinite, sin
from std.testing import assert_equal, assert_true

from flint.ai import BehaviorTreeComponent
from flint.ai.behavior_tree import BT_SUCCESS, BehaviorTree
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.devtools.mcp_v2 import MCP_GATE_AUTO, McpServerV2
from flint.ml.flintgym import NeuralPolicyComponent
from flint.platform.input import InputState
from flint.platform.os import file_size, get_time, make_dirs
from flint.render.font import SdfFont
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.studio import FlintStudioState
from flint.studio.audio_deck_panel import (
    AudioDeckPanelState,
    analyze_pcm_spectrum_lufs,
)
from flint.studio.flintgym_panel import FlintGymPanelState
from flint.studio.flook_drawer import FlookDrawerState
from flint.studio.graph_inspector_panel import (
    GRAPH_MODE_WORLD_RECIPE,
    GraphInspectorState,
)
from flint.studio.studio_ui_panels import emit_studio_ui_draw_list
from flint.studio.studio_workspace import (
    PANEL_AUDIO_DECK,
    PANEL_FLINTGYM,
    PANEL_FLOOK_DRAWER,
    PANEL_GRAPH_INSPECTOR,
    WorkspacePresetManager,
    build_workspace_dockspace,
)
from flint.studio.viewport_hud import (
    WORKSPACE_AGENT_STUDIO,
    WORKSPACE_CODE_SCENE,
    WORKSPACE_EDIT,
    WORKSPACE_LOOKDEV,
    WORKSPACE_PLAY,
)
from flint.ui.draw_list import UiDrawList


def _make_tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var ns = Int(get_time() * 1000000.0)
    var path = "/tmp/flint_bet_i_" + tag + "_" + String(pid) + "_" + String(ns)
    _ = make_dirs(path)
    return path


def _mcp_init(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
) raises:
    var resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test_bet_i","version":"1.0"}}}',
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
    return mcp.handle_jsonrpc(req, studio, assets, pool)


def test_workspace_docking_and_live_ui_draw_all_decks() raises:
    print("  [1/6] Workspace Docking & Live UI Draw for AudioDeck, GraphInspector, Lookdev & FlintGym...")
    var presets = [
        WORKSPACE_EDIT,
        WORKSPACE_LOOKDEV,
        WORKSPACE_AGENT_STUDIO,
        WORKSPACE_CODE_SCENE,
        WORKSPACE_PLAY,
    ]
    for pi in range(len(presets)):
        var dock = build_workspace_dockspace(presets[pi], dock_style_v2=True)
        assert_true(dock.find_panel(PANEL_AUDIO_DECK)[0] >= 0, "Missing PANEL_AUDIO_DECK in preset " + String(presets[pi]))
        assert_true(dock.find_panel(PANEL_GRAPH_INSPECTOR)[0] >= 0, "Missing PANEL_GRAPH_INSPECTOR in preset " + String(presets[pi]))
        assert_true(dock.find_panel(PANEL_FLOOK_DRAWER)[0] >= 0, "Missing PANEL_FLOOK_DRAWER in preset " + String(presets[pi]))
        assert_true(dock.find_panel(PANEL_FLINTGYM)[0] >= 0, "Missing PANEL_FLINTGYM in preset " + String(presets[pi]))

    var ws = _make_tmp_dir("ui_decks")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=640,
        height=400,
        worker_threads=0,
        project_root=ws,
    )
    var font = SdfFont()
    var inp = InputState()
    var panels = [PANEL_AUDIO_DECK, PANEL_GRAPH_INSPECTOR, PANEL_FLOOK_DRAWER, PANEL_FLINTGYM]
    for i in range(len(panels)):
        assert_true(WorkspacePresetManager.ensure_panel_visible(studio.dock, panels[i]))
        var dl = UiDrawList()
        emit_studio_ui_draw_list(dl, studio, 0, font, 640, 400, 0.0, 0, 0, inp, Float32(1.0 / 60.0))
        assert_true(len(dl.prims) > 20, "Panel " + panels[i] + " must emit live UiDrawList primitives")

    assert_true(studio.app.resources.has[AudioDeckPanelState]())
    assert_true(studio.app.resources.has[GraphInspectorState]())
    assert_true(studio.app.resources.has[FlookDrawerState]())
    assert_true(studio.app.resources.has[FlintGymPanelState]())


def test_audio_deck_and_audio_copilot_mcp() raises:
    print("  [2/6] PANEL_AUDIO_DECK & Audio Copilot MCP (Cycles + Real FFT Spectrum + BS.1770 LUFS)...")
    var ws = _make_tmp_dir("audio_copilot")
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

    # tools/list exposes all new Bet I MCP tools
    var tlist = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', studio, assets, pool)
    assert_true(tlist.find('"audio.eval_cycles_pattern"').or_else(-1) >= 0, "Missing audio.eval_cycles_pattern")
    assert_true(tlist.find('"audio.inspect_spectrum_lufs"').or_else(-1) >= 0, "Missing audio.inspect_spectrum_lufs")
    assert_true(tlist.find('"studio.inspect_graph"').or_else(-1) >= 0, "Missing studio.inspect_graph")
    assert_true(tlist.find('"flook.set_wipe"').or_else(-1) >= 0, "Missing flook.set_wipe")
    assert_true(tlist.find('"gym.control"').or_else(-1) >= 0, "Missing gym.control")

    # Evaluate a real Cycles pattern via Audio Copilot MCP
    var ev = _mcp_call(
        mcp, studio, assets, pool, 3, "audio.eval_cycles_pattern",
        '{"code":"d1 $ s \\"bd sn hh*4\\" # gain 0.85","bpm":124.0,"duration_sec":0.35}',
    )
    assert_true(ev.find('"ok":true').or_else(-1) >= 0, ev)
    assert_true(ev.find('"band_energies":[').or_else(-1) >= 0, ev)
    assert_true(ev.find('"integrated_lufs":').or_else(-1) >= 0, ev)

    var ad_opt = studio.app.resources.get_ptr[AudioDeckPanelState]()
    assert_true(Bool(ad_opt))
    ref ad = ad_opt.value()[unsafe_offset=0]
    assert_true(ad.last_parse_ok)
    assert_equal(ad.eval_count, 1)
    assert_true(ad.last_report.frames_analyzed >= 4096)
    assert_true(ad.last_report.integrated_lufs > Float32(-60.0), "Cycles synth must produce audible LUFS energy")
    assert_equal(ad.last_report.nan_samples, 0)
    var band_sum = Float32(0.0)
    for bi in range(len(ad.last_report.band_energies)):
        band_sum += ad.last_report.band_energies[bi]
    assert_true(band_sum > Float32(0.05), "Real FFT 8-band energy must be non-zero")

    # Inspect combined Cycles + FOA soundscape spectrum & LUFS via MCP
    var insp = _mcp_call(
        mcp, studio, assets, pool, 4, "audio.inspect_spectrum_lufs",
        '{"duration_sec":0.3,"include_biome":true,"target_lufs":-16.0}',
    )
    assert_true(insp.find('"ok":true').or_else(-1) >= 0, insp)
    assert_true(insp.find('"spectral_centroid_hz":').or_else(-1) >= 0, insp)
    assert_true(insp.find('"clipping_samples":').or_else(-1) >= 0, insp)

    # Syntax errors must fail cleanly without crashing
    var bad = _mcp_call(mcp, studio, assets, pool, 5, "audio.eval_cycles_pattern", '{"code":"((("}')
    assert_true(bad.find('"ok":false').or_else(-1) >= 0, bad)

    # Clipping detector catches overdriven PCM accurately
    var hot_pcm = List[Float32](capacity=4096)
    for f in range(2048):
        var s = Float32(1.4) * sin(Float32(f) * Float32(0.12))
        hot_pcm.append(s)
        hot_pcm.append(s)
    var hot_rep = analyze_pcm_spectrum_lufs(hot_pcm, 48000, 1024)
    assert_true(hot_rep.has_clipping(), "Overdriven PCM must trigger clipping diagnostic")
    assert_true(hot_rep.clipping_samples > 100)


def test_graph_inspector_read_debug_and_eject_to_mojo() raises:
    print("  [3/6] Read/Debug-First PANEL_GRAPH_INSPECTOR (Shader IR, BehaviorTree, WorldRecipe + Eject to Mojo)...")
    var ws = _make_tmp_dir("graph_insp")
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

    # 1. SurfaceShader SSA IR inspection + 1-click Eject to Mojo
    var sh_r = _mcp_call(mcp, studio, assets, pool, 2, "studio.inspect_graph", '{"mode":"shader_ir","eject_mojo":true}')
    assert_true(sh_r.find('"ok":true').or_else(-1) >= 0, sh_r)
    assert_true(sh_r.find('"read_only_debug":true').or_else(-1) >= 0, sh_r)
    assert_true(sh_r.find("def eval_ejected_surface").or_else(-1) >= 0, "Must emit valid Mojo SurfaceShader source: " + sh_r)

    # 2. Live BehaviorTree entity inspection + state badges
    var npc_eid = studio.spawn_entity(name="GuardNPC", position=Vec3(2.0, 0.5, 0.0), record_undo=True)
    assert_true(npc_eid >= 0)
    var npc_ent = studio.resolve_entity(npc_eid)
    var bt = BehaviorTree()
    _ = bt.begin_sequence()
    var act_i = bt.add_action(0)
    _ = bt.add_action(1)
    bt.end_composite()
    var btc = BehaviorTreeComponent(bt^)
    btc.state.set_action_status(0, BT_SUCCESS)
    btc.state.set_node_running(act_i, True)
    _ = studio.app.world.insert[BehaviorTreeComponent](npc_ent, btc^)

    var bt_r = _mcp_call(
        mcp, studio, assets, pool, 3, "studio.inspect_graph",
        '{"mode":"behavior_tree","entity_id":' + String(npc_eid) + ',"eject_mojo":true}',
    )
    assert_true(bt_r.find('"ok":true').or_else(-1) >= 0, bt_r)
    assert_true(bt_r.find('"RUNNING"').or_else(-1) >= 0, "Must surface live BT_RUNNING state badge: " + bt_r)
    assert_true(bt_r.find("def build_ejected_behavior_tree").or_else(-1) >= 0, bt_r)

    # 3. WorldRecipeGraph live sync + cache badges + safe F6 param tweak + Eject to Mojo
    var wr_b = _mcp_call(mcp, studio, assets, pool, 4, "world.build_recipe", '{"grid_size":12,"amplitude_m":8.0,"spawn":false}')
    assert_true(wr_b.find('"ok":true').or_else(-1) >= 0, wr_b)
    var wr_r = _mcp_call(
        mcp, studio, assets, pool, 5, "studio.inspect_graph",
        '{"mode":"world_recipe","param_name":"Terrain.amplitude_m","param_value":14.5,"eject_mojo":true}',
    )
    assert_true(wr_r.find('"ok":true').or_else(-1) >= 0, wr_r)
    assert_true(wr_r.find('"mode":"world_recipe"').or_else(-1) >= 0, wr_r)
    assert_true(wr_r.find("def build_ejected_world_recipe").or_else(-1) >= 0, wr_r)
    var gi_opt = studio.app.resources.get_ptr[GraphInspectorState]()
    assert_true(Bool(gi_opt) and gi_opt.value()[unsafe_offset=0].mode == GRAPH_MODE_WORLD_RECIPE)
    assert_true(gi_opt.value()[unsafe_offset=0].eject_count >= 3)
    assert_true(len(gi_opt.value()[unsafe_offset=0].nodes) >= 2)


def test_flook_drawer_and_ab_wipe_curtain() raises:
    print("  [4/6] .flook A/B Wipe Drawer (Presets, Split-Wipe Curtain 0..1 & .flook Save/Load)...")
    var ws = _make_tmp_dir("flook_wipe")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=320,
        height=200,
        worker_threads=0,
        project_root=ws,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _mcp_init(mcp, studio, assets, pool)

    # Apply spiderverse preset + set split wipe to 0.42 + save .flook
    var w1 = _mcp_call(
        mcp, studio, assets, pool, 2, "flook.set_wipe",
        '{"enabled":true,"wipe_x_norm":0.42,"preset":"spiderverse","save_path":"build/hero_look.flook"}',
    )
    assert_true(w1.find('"ok":true').or_else(-1) >= 0, w1)
    assert_true(w1.find('"saved":true').or_else(-1) >= 0, w1)
    assert_true(w1.find('"wipe_enabled":true').or_else(-1) >= 0, w1)
    assert_equal(studio.flook_profile.name, "spiderverse_halftone")
    assert_true(file_size(ws + "/build/hero_look.flook") > 100)

    # Render frame with wipe curtain enabled to exercise draw_flook_viewport_wipe_overlay live
    var dl = UiDrawList()
    var font = SdfFont()
    var inp = InputState()
    emit_studio_ui_draw_list(dl, studio, 0, font, 320, 200, 0.0, 0, 0, inp, Float32(1.0 / 60.0))
    assert_true(len(dl.prims) > 20)

    # Switch to arcane, then reload saved spiderverse .flook file to verify lossless roundtrip
    var w2 = _mcp_call(mcp, studio, assets, pool, 3, "flook.set_wipe", '{"preset":"arcane","wipe_x_norm":0.75}')
    assert_true(w2.find('"ok":true').or_else(-1) >= 0, w2)
    assert_equal(studio.flook_profile.name, "arcane_painterly")

    var w3 = _mcp_call(mcp, studio, assets, pool, 4, "flook.set_wipe", '{"load_path":"build/hero_look.flook"}')
    assert_true(w3.find('"ok":true').or_else(-1) >= 0, w3)
    assert_equal(studio.flook_profile.name, "spiderverse_halftone")


def test_flintgym_64_arena_panel_and_safetensors_export() raises:
    print("  [5/6] Live 64-Arena PANEL_FLINTGYM (Reward/AMP/SPS Telemetry, Sliders & .safetensors Export)...")
    var ws = _make_tmp_dir("flintgym_deck")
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

    var g1 = _mcp_call(
        mcp, studio, assets, pool, 2, "gym.control",
        '{"action":"step","num_arenas":64,"iterations":2,"pose_track":1.4,"amp_style":0.75}',
    )
    assert_true(g1.find('"ok":true').or_else(-1) >= 0, g1)
    assert_true(g1.find('"num_arenas":64').or_else(-1) >= 0, g1)
    assert_true(g1.find('"iteration":2').or_else(-1) >= 0, g1)

    var fg_opt = studio.app.resources.get_ptr[FlintGymPanelState]()
    assert_true(Bool(fg_opt))
    ref fg = fg_opt.value()[unsafe_offset=0]
    assert_equal(fg.num_arenas, 64)
    assert_equal(fg.iteration, 2)
    assert_true(fg.total_env_steps >= 1024, "64 arenas x 8 horizon x 2 iters = 1024 steps")
    assert_true(fg.steps_per_sec > Float32(0.0) and isfinite(fg.steps_per_sec))
    assert_equal(len(fg.arena_rewards), 64)
    assert_true(len(fg.reward_history) >= 1)

    # Pause/resume state transitions
    var g_res = _mcp_call(mcp, studio, assets, pool, 3, "gym.control", '{"action":"resume"}')
    assert_true(g_res.find('"running":true').or_else(-1) >= 0, g_res)
    var g_pau = _mcp_call(mcp, studio, assets, pool, 4, "gym.control", '{"action":"pause"}')
    assert_true(g_pau.find('"running":false').or_else(-1) >= 0, g_pau)

    # 1-click `.safetensors` policy export & round-trip load verification
    var g_exp = _mcp_call(
        mcp, studio, assets, pool, 5, "gym.control",
        '{"action":"export_policy","export_path":"build/trained_64arena.safetensors"}',
    )
    assert_true(g_exp.find('"ok":true').or_else(-1) >= 0, g_exp)
    var pol_path = ws + "/build/trained_64arena.safetensors"
    assert_true(file_size(pol_path) > 1000, "Exported .safetensors policy must be non-empty")
    var loaded = NeuralPolicyComponent.load_safetensors(pol_path)
    assert_equal(loaded.obs_dim, fg.policy.obs_dim)
    assert_equal(loaded.act_dim, fg.policy.act_dim)


def test_rl_policy_playtesting_explorer_and_adversarial() raises:
    print("  [6/6] Autonomous RL-Policy Playtesting (`rl_explorer` & `rl_adversarial` + .flrp V4 Repros)...")
    var ws = _make_tmp_dir("rl_playtest")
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

    # Export a real FlintGym policy so pie.run_playtest loads it directly
    _ = _mcp_call(mcp, studio, assets, pool, 2, "gym.control", '{"action":"export_policy","export_path":"build/qa_policy.safetensors"}')

    # Spawn a grounded player on a clean arena
    _ = studio.spawn_entity(
        name="Player",
        position=Vec3(0.0, 0.5, 0.0),
        collider_half_extents=Vec3(0.35, 0.5, 0.35),
        record_undo=True,
    )

    # 1. rl_explorer on clean arena -> high coverage, 0 violations, .flrp V4 repro written
    var r_exp = _mcp_call(
        mcp, studio, assets, pool, 3, "pie.run_playtest",
        '{"mode":"rl_explorer","rl_arenas":32,"max_ticks":24,"seed":7,"policy_path":"build/qa_policy.safetensors","replay_path":"build/rl_explore.flrp","capture_on_failure":false}',
    )
    assert_true(r_exp.find('"ok":true').or_else(-1) >= 0, r_exp)
    assert_true(r_exp.find('"mode":"rl_explorer"').or_else(-1) >= 0, r_exp)
    assert_true(r_exp.find('"rl_arenas":32').or_else(-1) >= 0, r_exp)
    assert_true(r_exp.find('"policy_loaded":true').or_else(-1) >= 0, r_exp)
    assert_true(r_exp.find('"replay_written":true').or_else(-1) >= 0, r_exp)
    assert_true(r_exp.find('"passed":true').or_else(-1) >= 0, "Clean arena rl_explorer should pass: " + r_exp)
    assert_true(file_size(ws + "/build/rl_explore.flrp") > 64)

    # 2. Spawn an unreachable high ledge (y=5.5m) -> rl_adversarial must discover it & emit .flrp V4 repro!
    _ = studio.spawn_entity(
        name="UnreachableBalcony",
        position=Vec3(3.0, 5.5, 0.0),
        collider_half_extents=Vec3(1.5, 0.25, 1.5),
        record_undo=True,
    )
    var r_adv = _mcp_call(
        mcp, studio, assets, pool, 4, "pie.run_playtest",
        '{"mode":"rl_adversarial","rl_arenas":32,"max_ticks":24,"seed":9,"max_reach_ledge_height_m":2.0,"replay_path":"build/rl_adv_repro.flrp","capture_on_failure":false}',
    )
    assert_true(r_adv.find('"ok":true').or_else(-1) >= 0, r_adv)
    assert_true(r_adv.find('"mode":"rl_adversarial"').or_else(-1) >= 0, r_adv)
    assert_true(r_adv.find('"passed":false').or_else(-1) >= 0, "Adversarial RL must flag unreachable ledge: " + r_adv)
    assert_true(r_adv.find('"unreachable_ledges":1').or_else(-1) >= 0, r_adv)
    assert_true(r_adv.find("rl_unreachable_ledge").or_else(-1) >= 0, r_adv)
    assert_true(r_adv.find('"replay_written":true').or_else(-1) >= 0, r_adv)
    assert_true(file_size(ws + "/build/rl_adv_repro.flrp") > 64)


def main() raises:
    print("Running Wave 3B Bet I — Studio Creative & Debug Decks, Audio Copilot MCP & RL Playtester Suite...")
    test_workspace_docking_and_live_ui_draw_all_decks()
    test_audio_deck_and_audio_copilot_mcp()
    test_graph_inspector_read_debug_and_eject_to_mojo()
    test_flook_drawer_and_ab_wipe_curtain()
    test_flintgym_64_arena_panel_and_safetensors_export()
    test_rl_policy_playtesting_explorer_and_adversarial()
    print("ALL 6 Bet I Studio Decks, Audio Copilot, Graph Inspector, .flook Wipe, 64-Arena FlintGym & RL Playtest TESTS PASSED!")
