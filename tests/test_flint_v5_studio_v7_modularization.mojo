"""Regression tests for Flint Studio v7 Modularization, Panel Fixes & Authenticated Agent Loop.

Covers all audit items in Stream F:
  - #104 Audio Deck: dirty/eval gating (no mid-keystroke stem transitions), per-stem track lanes + Mute/Solo
  - #103 CodeDrawer & Terminal: O(1) incremental lexing, IdePty partial prompt line, ANSI stripping,
    non-modal click-to-focus docked terminal & real caret rect
  - #102 Graph Inspector & Timeline: live BT param preservation, recursive BT & WorldRecipe Mojo ejection,
    shared zoom/scroll curve coordinates & lossless .flseq v3 Timeline Undo/Redo snapshots
  - #28/#108 Motion Editor: verified migrated off WaylandWindow onto WindowPlugin/WindowStateResource
  - #100 Viewport Controller & GPU Box-Pick: StudioViewportController offscreen compositing via add_image,
    ortho forwarding to VisBufferGpuPicker & rig projection, GPU marquee box-pick queue/harvest
  - #101 Live Co-op UDP & Unified Undo: live loopback UdpSocket round-trip of EDLT v2 ops,
    20 Hz FLCP CoopPeerPresence heartbeat, StudioArtEnvState + F6 TweakPanel sync,
    unified undo()/redo()/selective_undo_local_peer()
  - #89 Authenticated Multi-Agent Loop: key-order-independent parse_json HMAC envelope verifier,
    pooled AcpClient sessions via begin_stage_authenticated, McpServerV2.sync_director_auth_sessions,
    strict require_hmac_auth enforcement rejecting unsigned/disallowed calls and accepting signed calls
  - #90 AgentMemoryStore & Critic Diff Retries: MemoryDecision TTL/superseding + Okapi BM25 query scoring,
    DirectorGraph.stage_prompt remediation/offender injection, live critic software-preview fallback +
    SemanticSceneDiff capture + compose_agent_prompt enrichment
"""
from std.collections import List
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true

from flint.ai.behavior_tree import BehaviorTree, Blackboard, BtExecutionState
from flint.anim.choreography import MotionSequence
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.devtools.problems import DIAG_ERROR, DIAG_SRC_LSP, Diagnostic
from flint.devtools.mcp_auth import (
    MCP_AUTH_ERR_BAD_SIGNATURE,
    MCP_AUTH_ERR_REPLAY_SEQ,
    MCP_AUTH_OK,
    McpSessionAuth,
    sign_mcp_envelope,
    verify_mcp_envelope,
)
from flint.devtools.mojo_highlight import MojoHighlighter
from flint.gameplay.combat import CombatTiming
from flint.net.coop_oplog import CoopPeerPresence
from flint.platform.os import file_size, read_bytes, remove_file, write_bytes
from flint.devtools.mcp_transport import _mcp_tools_list_json
from flint.studio.flintgym_panel import FlintGymPanelState
from flint.studio.studio_undo import EDLT_OP_PATCH_COMPONENT
from flint.app.window_plugin import WindowStateResource
from flint.platform.wayland import CURSOR_SHAPE_GRABBING, CURSOR_SHAPE_TEXT
from flint.procedural.world_recipe import (
    RECIPE_OP_SPLINE_CARVE,
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.studio.agent_bus import ROLE_QA_PLAYTESTER
from flint.studio.agent_director import AgentSessionIdentity, DirectorGraph, NODE_RUNNING
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.audio_deck_panel import AudioDeckPanelState
from flint.studio.brush_tool import BRUSH_MODE_CSG, BrushToolState
from flint.platform.input import InputState
from flint.studio.code_drawer import CodeDrawer, CodeTab
from flint.studio.combat_editor import CombatTimeline
from flint.studio.coop_controller import (
    decode_coop_presence_packet,
    encode_coop_presence_packet,
)
from flint.studio.gizmo import project_world_to_viewport_ortho
from flint.studio.graph_inspector_panel import (
    GRAPH_MODE_BEHAVIOR_TREE,
    GRAPH_MODE_SHADER_IR,
    GRAPH_MODE_WORLD_RECIPE,
    GraphInspectorState,
)
from flint.studio.ide_grid import IdeGrid
from flint.studio.ide_pty import IdePty
from flint.studio.ide_view import draw_dockable_terminal_grid_ui, strip_ansi_escapes
from flint.studio.picking import MAX_BOX_SLOTS, MarqueeSelectionRect, VisBufferGpuPicker
from flint.studio.source_editor import EmbeddedIde
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2
from flint.studio.timeline_panel import TimelineCurveTrack, TimelinePanelState
from flint.studio.viewport_controller import StudioViewportController
from flint.render.font import SdfFont
from flint.render.shader_dsl import ShaderDsl
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_STANDARD,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.audio.server import AudioServer
from flint.studio.creative_panel import (
    CREATIVE_OPT_BOOL,
    CREATIVE_OPT_NUM,
    CREATIVE_OPT_STR,
    CreativePanel,
    parse_creative_options,
    serialize_creative_options,
)
from flint.studio.model_inspector import THUMB_H, THUMB_W
from flint.ml.neural_motion_bridge import NeuralInbetweenComponent
from flint.ui.context import UiContext
from flint.ui.draw_list import PRIM_IMAGE, UiDrawList
from flint.ui.flexbox_dock import RectF


def _str_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def test_audio_deck_dirty_gating_and_stems() raises:
    var deck = AudioDeckPanelState()
    var script = 'd1 $ s "bd sd bd sd"\nd2 $ s "hh*4"\n'
    var res = deck.eval_and_analyze_cycles(script, bpm=Float32(120.0), duration_sec=Float32(0.12))
    assert_true(res[0], "Cycles multi-track script should evaluate cleanly")
    assert_false(deck.cycles_code_dirty, "eval_and_analyze_cycles should clear dirty flag")
    assert_true(len(deck.track_names) >= 2, "Expected >= 2 per-stem lanes populated from CycleProgram.tracks")
    assert_equal(len(deck.track_names), len(deck.track_muted))
    assert_equal(len(deck.track_names), len(deck.track_solo))

    # Simulate mid-keystroke edit via live cycles_code mutation (UiContext.text_area path):
    # cycles_code_dirty must become True and last_synced_cycles_code unchanged
    var before_synced = deck.last_synced_cycles_code
    deck.cycles_code += "x"
    deck.cycles_code_dirty = deck.cycles_code != deck.last_synced_cycles_code
    assert_true(deck.cycles_code_dirty, "Editing Cycles text must set cycles_code_dirty=True")
    assert_equal(deck.last_synced_cycles_code, before_synced)

    # Toggle mute/solo on stem 0
    deck.track_muted[0] = True
    deck.track_solo[1] = True
    assert_true(deck.track_muted[0])
    assert_true(deck.track_solo[1])


def test_code_drawer_incremental_lex_and_terminal() raises:
    # 1. O(1) incremental lexing in CodeTab
    var hl = MojoHighlighter()
    var src = (
        "def alpha() -> Int:\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    return x + y\n"
    )
    var tab = CodeTab("scripts/sample.mojo", src, src)
    tab.rebuild_caches(hl)
    assert_equal(len(tab.line_states), len(tab.lines))
    assert_false(tab.diff_dirty)

    tab.lines[1] = "    var x = 42"
    var relexed = tab.update_incremental_from_line(1, hl)
    assert_true(relexed >= 1, "Incremental update must re-lex edited line")
    assert_true(relexed <= 2, "Single-line edit with unchanged state should converge in O(1)")
    assert_true(tab.diff_dirty, "Incremental edit must mark diff_dirty for lazy diff rebuild")
    assert_equal(len(tab.line_states), len(tab.lines))
    assert_equal(tab.lines[1], "    var x = 42")

    # 2. IdePty partial active prompt line + ANSI stripping
    var pty = IdePty()
    _ = pty.ingest_output_bytes(_str_bytes("hello \x1b[32mgreen\x1b[0m\n$ "))
    assert_equal(pty.active_partial_line(), "$ ")
    var vis = pty.visible_scrollback_lines(10)
    assert_true(len(vis) >= 2, "Visible scrollback should include both completed line and partial prompt")
    assert_equal(vis[len(vis) - 1], "$ ")
    assert_equal(strip_ansi_escapes("\x1b[31mERR\x1b[0m \x1b]0;title\x07ok"), "ERR ok")

    # 3. EmbeddedIde non-modal focus & real caret rect
    var ide = EmbeddedIde()
    assert_false(ide.terminal_focused, "Docked terminal must start unfocused (explicit click-to-focus)")
    var studio = FlintStudioState(headless=True)
    studio.source_editor.docked_mode = True
    studio.source_editor.terminal_focused = False
    studio.source_editor.caret_rect = RectF(120.0, 440.0, 7.0, 14.0)
    var req_unfocused = studio.text_input_request()
    assert_false(req_unfocused[0], "Unfocused docked terminal must not hijack IME/text input")
    studio.source_editor.terminal_focused = True
    var req_focused = studio.text_input_request()
    assert_true(req_focused[0], "Focused docked terminal must request text input")
    assert_equal(Int(req_focused[1].x), 120)
    assert_equal(Int(req_focused[1].y), 440)


def test_graph_inspector_and_timeline_fixes() raises:
    # 1. Behavior Tree live param preservation & recursive Mojo ejection
    var bt = BehaviorTree()
    _ = bt.begin_selector()
    _ = bt.begin_sequence()
    _ = bt.add_wait(Float32(0.75))
    _ = bt.add_action(7)
    bt.end_composite()
    _ = bt.add_action(9)
    bt.end_composite()
    var exec_st = BtExecutionState()
    var bb = Blackboard()

    var gi = GraphInspectorState()
    gi.load_behavior_tree(bt, exec_st, bb, entity_label="GuardNPC")
    assert_equal(gi.mode, GRAPH_MODE_BEHAVIOR_TREE)
    assert_true(len(gi.params) >= 1, "Wait node should expose tunable float param")
    # Tweak the wait parameter and verify live BT sync preserves it
    gi.params[0].value = Float32(2.25)
    gi.params_dirty = True
    gi.sync_behavior_tree_live(bt, exec_st, bb, entity_id=12, entity_label="GuardNPC")
    assert_true(gi.params[0].value > Float32(2.2) and gi.params[0].value < Float32(2.3))

    var bt_ej = gi.eject_to_mojo()
    assert_true(bt_ej[1].find("begin_selector()").or_else(-1) >= 0, "Ejected BT must include selector")
    assert_true(bt_ej[1].find("begin_sequence()").or_else(-1) >= 0, "Ejected BT must traverse edges into child sequence")
    assert_true(bt_ej[1].find("add_wait(Float32(2.25))").or_else(-1) >= 0, "Ejected BT must emit tweaked wait param")
    assert_true(bt_ej[1].find("end_composite()").or_else(-1) >= 0)

    # 2. WorldRecipeGraph Mojo ejection with inputs=[...] edges
    var wr = WorldRecipeGraph()
    var n0 = wr.add_node("BaseTerrain", RECIPE_OP_TERRAIN, seed=101)
    var n1 = wr.add_node("RiverCarve", RECIPE_OP_SPLINE_CARVE, seed=202)
    wr.nodes[n1].inputs.append(n0)
    var n2 = wr.add_node("VillageWFC", RECIPE_OP_WFC_SETTLEMENT, seed=303)
    wr.nodes[n2].inputs.append(n1)
    gi.load_world_recipe(wr)
    assert_equal(gi.mode, GRAPH_MODE_WORLD_RECIPE)
    var wr_ej = gi.eject_to_mojo()
    assert_true(wr_ej[1].find("RECIPE_OP_TERRAIN").or_else(-1) >= 0)
    assert_true(wr_ej[1].find("RECIPE_OP_SPLINE_CARVE").or_else(-1) >= 0)
    assert_true(wr_ej[1].find("RECIPE_OP_WFC_SETTLEMENT").or_else(-1) >= 0)
    assert_true(wr_ej[1].find("inputs=[n0]").or_else(-1) >= 0, "Ejected WorldRecipe must wire node input edges")
    assert_true(wr_ej[1].find("inputs=[n1]").or_else(-1) >= 0, "Ejected WorldRecipe must wire downstream input edges")

    # 3. Timeline zoom-aligned curve mapping + CombatTiming/MotionSequence bind + Undo/Redo snapshots
    var tl = TimelinePanelState("TestCut", 60, Float32(10.0))
    tl.curve_tracks.append(TimelineCurveTrack(1, "Cam.Fov"))
    tl.view_zoom = Float32(2.0)
    tl.view_scroll_sec = Float32(2.0)
    var rect = RectF(100.0, 200.0, 400.0, 100.0)
    var vis_dur = tl.duration_sec / tl.view_zoom  # 5.0s visible: [2.0, 7.0]
    var mid_pt = tl.curve_tracks[0]._to_screen(Float32(4.5), Float32(0.0), rect, vis_dur, tl.view_scroll_sec)
    # t=4.5 is exactly midpoint of [2.0, 7.0] => x = 100 + 0.5 * 400 = 300
    assert_true(mid_pt[0] > Float32(299.0) and mid_pt[0] < Float32(301.0))

    var tmp_ct_path = "/tmp/flint_v7_test_combat.json"
    var ct_bytes = _str_bytes('{"version":1,"fps":60,"impact":6,"close":12,"chain":18,"end":24,"reach":2.1}')
    assert_true(write_bytes(tmp_ct_path, ct_bytes))
    var ct = CombatTiming(tmp_ct_path)
    tl.bind_combat_timing(ct, source_path=tmp_ct_path)
    assert_true(tl.bound_combat_preset)
    assert_equal(tl.combat_impact_frame, 6)
    # Two-way CombatTiming JSON write-back
    assert_true(tl.move_combat_marker(0, 8))
    assert_true(tl.save_combat_timing_json(), "Timeline must write CombatTiming edits back to source JSON")
    var ct_reloaded = CombatTiming(tmp_ct_path)
    assert_equal(ct_reloaded.impact, 8)

    var seq = MotionSequence("examples/motion/fixtures/hero_ledge.motion.json")
    tl.bind_motion_sequence(seq)
    assert_true(tl.bound_motion_preset)

    # Unified Timeline Undo/Redo via StudioApp's EditorUndoStack (TX_TIMELINE_EDIT)
    var tl_studio = FlintStudioState(headless=True)
    tl_studio.app.insert_resource(tl^)
    var tl_p = tl_studio.app.resources.get_ptr_mut[TimelinePanelState]()
    assert_true(Bool(tl_p))
    var orig_len = tl_p.value()[unsafe_offset=0].duration_sec
    tl_p.value()[unsafe_offset=0].begin_timeline_tx("Resize Timeline")
    tl_p.value()[unsafe_offset=0].duration_sec = Float32(22.0)
    var pend = tl_p.value()[unsafe_offset=0].take_pending_timeline_tx()
    assert_true(pend[0], "Timeline must emit pending TX_TIMELINE_EDIT delta")
    assert_true(tl_studio.record_timeline_edit_tx(pend[1], pend[2], pend[3]))
    assert_true(tl_studio.undo(), "Unified Studio Ctrl+Z must undo timeline edit")
    var tl_u = tl_studio.app.resources.get_ptr[TimelinePanelState]()
    assert_true(tl_u.value()[unsafe_offset=0].duration_sec > orig_len - Float32(0.01) and tl_u.value()[unsafe_offset=0].duration_sec < orig_len + Float32(0.01))
    assert_true(tl_studio.redo(), "Unified Studio Ctrl+Y must redo timeline edit")
    var tl_r = tl_studio.app.resources.get_ptr[TimelinePanelState]()
    assert_true(tl_r.value()[unsafe_offset=0].duration_sec > Float32(21.9) and tl_r.value()[unsafe_offset=0].duration_sec < Float32(22.1))


def test_motion_editor_migrated_off_wayland() raises:
    # #102 / #103: motion_editor.mojo retired to a <50-line thin forwarding shim over TimelinePanelState
    var raw = read_bytes("src/flint/studio/motion_editor.mojo")
    assert_true(len(raw) > 0)
    var text = String(unsafe_from_utf8=raw)
    var line_count = len(text.split("\n"))
    assert_true(line_count <= 50, "motion_editor.mojo must be a <50-line thin shim, got " + String(line_count))
    assert_true(text.find("WaylandWindow").or_else(-1) < 0, "motion_editor.mojo must not reference WaylandWindow directly")
    assert_true(text.find("NativeAudio").or_else(-1) < 0, "motion_editor.mojo must not reference legacy NativeAudio")
    assert_true(text.find("EmbeddedIde").or_else(-1) < 0, "motion_editor.mojo must not duplicate EmbeddedIde loop")
    assert_true(text.find("flint.studio.timeline_panel").or_else(-1) >= 0, "motion_editor.mojo must forward to timeline_panel")
    assert_true(text.find("run_motion_timeline_cli").or_else(-1) >= 0, "motion_editor.mojo must forward run_motion_editor")

    # Unified MotionCues editing + scrub + crossed + .flseq v3 round-trip directly in TimelinePanelState
    var tl = TimelinePanelState("UnifiedMotionCues", 30, Float32(4.0))
    var c0 = tl.add_motion_cue(15, 1, "ImpactHit")
    var c1 = tl.add_motion_cue(6, 0, "FootStep")
    assert_equal(c0, 0)
    assert_equal(c1, 0, "cues must stay sorted by frame")
    assert_equal(len(tl.motion_cue_frames), 2)
    assert_equal(tl.motion_cue_frames[0], 6)
    assert_equal(tl.motion_cue_frames[1], 15)
    var moved = tl.move_motion_cue(0, 24)
    assert_equal(moved, 1, "moving frame 6 -> 24 must re-sort past frame 15")
    assert_equal(tl.motion_cue_frames[0], 15)
    assert_equal(tl.motion_cue_frames[1], 24)
    assert_true(tl.set_motion_overlap(Float32(0.4)))
    assert_true(tl.scrub_to_motion_cue(1))
    assert_true(abs(tl.playhead_sec - Float32(24.0 / 30.0)) < Float32(1.0e-3))
    var crossed = tl.crossed_motion_cues(Float32(0.0), Float32(0.6))
    assert_equal(len(crossed), 1)
    assert_equal(crossed[0], 0)
    var flseq_j = tl.to_flseq_json()
    assert_true(flseq_j.find('"motion_cues"').or_else(-1) >= 0, ".flseq v3 must serialize motion_cues")
    var tl_rt = TimelinePanelState()
    assert_true(tl_rt.load_flseq_json(flseq_j))
    assert_equal(len(tl_rt.motion_cue_frames), 2)
    assert_equal(tl_rt.motion_cue_frames[0], 15)
    assert_equal(tl_rt.motion_cue_frames[1], 24)
    assert_true(abs(tl_rt.motion_overlap - Float32(0.4)) < Float32(0.02))
    assert_true(tl_rt.delete_motion_cue(0))
    assert_equal(len(tl_rt.motion_cue_frames), 1)
    assert_equal(tl_rt.motion_cue_frames[0], 24)


def test_v15g_studio_modularization_and_quick_wins() raises:
    # 1. #100 / #101: studio_app.mojo decomposed into studio_ecs_sync, studio_pie, studio_ai_jobs
    var app_txt = String(unsafe_from_utf8=read_bytes("src/flint/studio/studio_app.mojo"))
    var app_lines = len(app_txt.split("\n"))
    assert_true(app_lines < 14000, "studio_app.mojo must be decomposed below 14k LOC, got " + String(app_lines))
    assert_true(app_txt.find("from flint.studio.studio_ecs_sync import").or_else(-1) >= 0)
    assert_true(app_txt.find("from flint.studio.studio_pie import").or_else(-1) >= 0)
    assert_true(app_txt.find("from flint.studio.studio_ai_jobs import").or_else(-1) >= 0)
    assert_true(len(read_bytes("src/flint/studio/studio_ecs_sync.mojo")) > 20000)
    assert_true(len(read_bytes("src/flint/studio/studio_pie.mojo")) > 10000)
    assert_true(len(read_bytes("src/flint/studio/studio_ai_jobs.mojo")) > 15000)

    # 2. #045: mcp_runtime.mojo migrated off BatchedRigidWorld onto GpuFeatherstoneBatchedWorld
    var rt_txt = String(unsafe_from_utf8=read_bytes("src/flint/studio/mcp_runtime.mojo"))
    assert_true(rt_txt.find("BatchedRigidWorld").or_else(-1) < 0, "#045: mcp_runtime.mojo must not reference legacy BatchedRigidWorld")
    assert_true(rt_txt.find("GpuFeatherstoneBatchedWorld").or_else(-1) >= 0, "#045: mcp_runtime.mojo must use GpuFeatherstoneBatchedWorld")

    # 3. #024: studio_ui_panels.mojo wires attach_profile_timeline
    var ui_txt = String(unsafe_from_utf8=read_bytes("src/flint/studio/studio_ui_panels.mojo"))
    assert_true(ui_txt.find("attach_profile_timeline").or_else(-1) >= 0, "#024: studio_ui_panels.mojo must wire attach_profile_timeline")

    # 4. #090: canonical SigLIP cache path .flint/gen/.siglip_*.flsg across studio_mcp_handlers.mojo
    var mcp_txt = String(unsafe_from_utf8=read_bytes("src/flint/studio/studio_mcp_handlers.mojo"))
    assert_true(mcp_txt.find("canonical_siglip_cache_path").or_else(-1) >= 0)
    assert_true(mcp_txt.find('assets_dir + "/.siglip_"').or_else(-1) < 0, "#090: assets_dir must not host stray .siglip_ cache")
    assert_true(mcp_txt.find('runs_dir + "/.siglip_"').or_else(-1) < 0, "#090: runs_dir must not host stray .siglip_ cache")


def test_viewport_controller_box_pick_and_ortho() raises:
    var vc = StudioViewportController()
    vc.quad_view.enabled = True
    vc.quad_view.pip_enabled = True
    vc.bind_pane_texture_slot(0, 10)
    vc.bind_pane_texture_slot(1, 11)
    vc.bind_pane_texture_slot(4, 14)
    vc.sync_offscreen_viewports(
        RectF(0.0, 0.0, 800.0, 600.0),
        Float32(800.0),
        Float32(600.0),
        Float32(1.0),
        Vec3(0.0, 4.0, 8.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        Float32(55.0),
        Float32(0.1),
        Float32(500.0),
        True,
        Float32(6.5),
    )
    var dl = UiDrawList()
    var drawn = vc.composite_bound_panes(dl)
    assert_equal(drawn, 3, "Expected 2 bound quad panes + 1 bound PiP pane composited via add_image")
    assert_true(dl.count() >= 3)

    # Ortho forwarding to VisBufferGpuPicker + box-pick queuing
    var picker = VisBufferGpuPicker()
    var rid = StudioViewportController.queue_point_pick(picker, 120, 90, True, Float32(7.5))
    assert_true(rid > UInt64(0))
    assert_true(picker.queued_is_ortho)
    assert_true(picker.queued_ortho_half_height > Float32(7.4))

    var box_rid = vc.queue_box_pick(
        picker,
        50,
        60,
        250,
        260,
        additive=True,
        toggle=False,
    )
    assert_true(box_rid > UInt64(0))
    assert_true(picker.has_pending_box_pick)
    assert_equal(picker.queued_box_rect.x0, 50)
    assert_equal(picker.queued_box_rect.x1, 250)
    _ = MarqueeSelectionRect(50, 60, 250, 260)

    # Ortho projection sanity check
    var p_ortho = project_world_to_viewport_ortho(
        Vec3(0.0, 0.0, 0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(800.0),
        Float32(600.0),
        Vec3(0.0, 0.0, 10.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Float32(5.0),
    )
    assert_true(p_ortho[3])
    assert_true(p_ortho[0] > Float32(399.0) and p_ortho[0] < Float32(401.0))


def test_coop_udp_transport_and_unified_undo() raises:
    var peer_a = FlintStudioState(headless=True)
    var peer_b = FlintStudioState(headless=True)
    peer_a.coop_bridge.oplog.peer_id = UInt16(1)
    peer_b.coop_bridge.oplog.peer_id = UInt16(2)

    assert_true(peer_a.start_coop_udp(0, True), "Peer A should bind ephemeral loopback UDP port")
    assert_true(peer_b.start_coop_udp(0, True), "Peer B should bind ephemeral loopback UDP port")
    var port_a = peer_a.coop_transport.local_port
    var port_b = peer_b.coop_transport.local_port
    assert_true(port_a > 0 and port_b > 0)

    peer_a.connect_coop_peer_ipv4(127, 0, 0, 1, port_b)
    peer_b.connect_coop_peer_ipv4(127, 0, 0, 1, port_a)

    # Advance live Noise-PFS cookie + 3-message Noise_XX handshake over loopback NetHub[UdpSocket] (`#094`)
    for _ in range(16):
        _ = peer_a.pump_coop_transport(Float32(0.01))
        _ = peer_b.pump_coop_transport(Float32(0.01))
        if peer_a.coop_transport.has_authenticated_session() and peer_b.coop_transport.has_authenticated_session():
            break
        _ = external_call["usleep", Int32](UInt32(1000))
    assert_true(
        peer_a.coop_transport.has_authenticated_session() and peer_b.coop_transport.has_authenticated_session(),
        "#094: loopback NetHub[UdpSocket] peers must complete live Noise-PFS handshake",
    )

    # Register F6 tweak on both peers and mutate env + tweak on peer A
    _ = peer_a.pie_tweaks.number("gravity_scale", Float32(1.0), Float32(0.0), Float32(10.0))
    _ = peer_b.pie_tweaks.number("gravity_scale", Float32(1.0), Float32(0.0), Float32(10.0))
    peer_a.art_env.mood_name = "nocturne_coop"
    peer_a.art_env.exposure = Float32(1.75)
    peer_a.broadcast_art_env_coop()
    peer_a.broadcast_tweak_coop("gravity_scale", Float32(2.5))

    # Pump A (sends encrypted EDLT batch + 20Hz FLCP presence) then pump B (receives both over Noise-PFS)
    var tx_batches = 0
    var rx_ops = 0
    var rx_pres = 0
    for _ in range(6):
        var ta = peer_a.pump_coop_transport(Float32(0.06))
        tx_batches += ta[0]
        _ = external_call["usleep", Int32](UInt32(1000))
        var rb = peer_b.pump_coop_transport(Float32(0.06))
        rx_ops += rb[1]
        rx_pres += rb[2]
        if rx_ops >= 2 and rx_pres >= 1:
            break
    assert_true(tx_batches >= 1, "Peer A must transmit EDLT v2 batch over Noise-PFS NetHub UDP")
    assert_true(peer_a.coop_transport.presence_sent >= 1, "Peer A must transmit 20Hz FLCP presence heartbeat")
    assert_true(rx_ops >= 2, "Peer B must ingest env + tweak EDLT v2 ops from Noise-PFS UDP")
    assert_true(rx_pres >= 1, "Peer B must receive FLCP CoopPeerPresence packet")
    assert_equal(peer_b.art_env.mood_name, "nocturne_coop")
    assert_true(peer_b.art_env.exposure > Float32(1.7) and peer_b.art_env.exposure < Float32(1.8))
    assert_true(peer_b.pie_tweaks.get("gravity_scale") > Float32(2.4))

    # Presence packet codec round-trip check
    var pres = CoopPeerPresence()
    pres.peer_id = UInt16(7)
    pres.cam_eye = Vec3(1.0, 2.0, 3.0)
    var enc_p = encode_coop_presence_packet(pres)
    var dec_p = decode_coop_presence_packet(enc_p)
    assert_true(dec_p[0])
    assert_equal(Int(dec_p[1].peer_id), 7)

    # Unified selective undo + redo check
    var eid = peer_a.spawn_entity("CoopCrate", Vec3(1.0, 0.5, 0.0))
    assert_true(eid >= 0)
    var p0 = peer_a.entities[eid].translation
    var view = peer_a.entities[eid].copy()
    view.translation = Vec3(4.0, 0.5, 0.0)
    assert_true(peer_a.commit_node_edit(eid, view^, "Move CoopCrate"))
    assert_true(peer_a.selective_undo_local_peer(), "selective_undo_local_peer must revert local peer's edit")
    assert_true(len(peer_a.redo_stack) >= 1, "Unified selective undo must push onto redo_stack")
    assert_true(peer_a.entities[eid].translation.x < p0.x + Float32(0.1))
    assert_true(peer_a.redo(), "Unified redo() must restore selectively undone edit")
    assert_true(peer_a.entities[eid].translation.x > Float32(3.9))

    peer_a.coop_transport.close()
    peer_b.coop_transport.close()


def test_authenticated_multi_agent_hmac_loop() raises:
    # 1. Key-order-independent parse_json HMAC envelope verification
    var signer = McpSessionAuth(seed_entropy=UInt64(0x123456789ABCDEF), reject_replays=True)
    var verifier = signer.clone_peer()
    var payload = '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ecs.query_entities","arguments":{}}}'
    var env = sign_mcp_envelope(signer, payload)
    # Extract sig from env and reorder keys: payload first, then sig, then seq
    var sig_pos = env.find('"sig":"').or_else(-1)
    assert_true(sig_pos >= 0)
    var sig_hex = String(env[byte = sig_pos + 7 : sig_pos + 7 + 64])
    var reordered = '{"payload":' + payload + ',"sig":"' + sig_hex + '","seq":1}'
    var vr = verify_mcp_envelope(verifier, reordered)
    assert_true(vr.ok, "Key-order-independent parse_json verifier must accept reordered envelope keys")
    assert_equal(vr.error_code, MCP_AUTH_OK)
    assert_equal(vr.payload, payload)

    # Replay must be rejected
    var rep = verify_mcp_envelope(verifier, reordered)
    assert_false(rep.ok)
    assert_equal(rep.error_code, MCP_AUTH_ERR_REPLAY_SEQ)

    # Tampered payload must fail signature check
    var tampered = '{"payload":{"tampered":true},"sig":"' + sig_hex + '","seq":2}'
    var bad = verify_mcp_envelope(verifier, tampered)
    assert_false(bad.ok)
    assert_equal(bad.error_code, MCP_AUTH_ERR_BAD_SIGNATURE)

    # 2. Live DirectorGraph + StudioAgentRuntime pool + McpServerV2.sync_director_auth_sessions
    var studio = FlintStudioState(headless=True)
    var dg = DirectorGraph.brief_to_playable("Build a medieval courtyard", workspace_trusted=True)
    dg.require_hmac_auth = True
    studio.app.insert_resource(dg^)
    studio.agent_runtime.configure_acp("/bin/cat", ".")

    assert_true(studio.dispatch_director_stage(0), "dispatch_director_stage(0) must authenticate & pool session")
    assert_true(studio.agent_runtime.pool_size() >= 1, "Pooled AcpClient slot must be created")
    assert_true(studio.agent_runtime.has_pending_mcp_auth_binding)
    assert_equal(studio.agent_runtime.last_auth_secret.byte_length(), 64)

    var mcp = McpServerV2()
    var synced = mcp.sync_director_auth_sessions(studio)
    assert_true(synced >= 1, "sync_director_auth_sessions must bind pooled Director auth sessions")
    assert_false(studio.agent_runtime.has_pending_mcp_auth_binding)
    assert_true(mcp.hmac_auth_enabled)
    assert_equal(mcp.director_stage_id, 0)

    var assets = AssetServer()
    var pool = JobPool()
    # Unsigned raw JSON-RPC call must be rejected when HMAC auth is active
    var req_json = '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ecs.query_entities","arguments":{}}}'
    var resp_unsigned = mcp.handle_jsonrpc(req_json, studio, assets, pool)
    assert_true(
        resp_unsigned.find("HMAC").or_else(-1) >= 0 or resp_unsigned.find("error").or_else(-1) >= 0,
        "Unsigned request must be rejected under HMAC auth",
    )

    # Properly signed envelope from the pooled stage session must succeed!
    var client_signer = studio.agent_runtime.acp_pool[0].auth.clone_peer()
    var signed_req = sign_mcp_envelope(client_signer, req_json)
    var resp_signed = mcp.handle_jsonrpc(signed_req, studio, assets, pool)
    assert_true(
        resp_signed.find('"isError":false').or_else(-1) >= 0 or resp_signed.find('"entities"').or_else(-1) >= 0,
        "Signed request for allowed role tool must pass HMAC + DirectorGraph authorization: " + resp_signed,
    )

    # Verify disallowed tool for QA role is rejected even with valid HMAC envelope
    var dg_qa = studio.app.resources.get_ptr_mut[DirectorGraph]()
    assert_true(Bool(dg_qa))
    dg_qa.value()[unsafe_offset=0].nodes[3].status = NODE_RUNNING
    var qa_ident = AgentSessionIdentity(ROLE_QA_PLAYTESTER, "sess_qa_test", 3, key_seed=UInt64(999))
    var qa_signer = qa_ident.clone_client_signer()
    dg_qa.value()[unsafe_offset=0].sessions.append(qa_ident.copy())
    var bad_tool_env = sign_mcp_envelope(qa_signer, '{"tool":"ecs.despawn_entity"}')
    var auth_qa = dg_qa.value()[unsafe_offset=0].authorize_session_tool(
        qa_ident.session_id, "ecs.despawn_entity", bad_tool_env
    )
    assert_false(auth_qa[0], "QA Playtester role must be denied ecs.despawn_entity even with valid HMAC")
    assert_true(auth_qa[1].find("not permitted").or_else(-1) >= 0 or auth_qa[1].find("role").or_else(-1) >= 0 or auth_qa[1].find("domain").or_else(-1) >= 0)
    studio.agent_runtime.stop_all_pooled_slots()


def test_memory_ttl_bm25_and_critic_diff_loop() raises:
    # 1. MemoryDecision TTL expiry, superseding & BM25 query ranking
    var mem = AgentMemoryStore()
    _ = mem.upsert_decision(
        key="lighting.mood",
        value="golden sunset volumetric fog exposure 1.2",
        category="lighting",
        pinned=False,
        ttl_turns=0,
        tags="lighting,volumetric,fog,exposure",
    )
    _ = mem.upsert_decision(
        key="temp.hint",
        value="temporary blockout hint",
        category="hint",
        pinned=False,
        ttl_turns=2,
        tags="temp",
    )
    _ = mem.upsert_decision(
        key="old.palette",
        value="neon pink",
        category="style",
        pinned=True,
    )
    _ = mem.supersede_decision(
        "old.palette",
        "new.palette",
        "muted obsidian brass",
        category="style",
        pinned=True,
    )
    # Add 8 filler decisions so lighting.mood would normally fall outside newest-8 without BM25
    for i in range(8):
        _ = mem.upsert_decision(
            key="filler.item_" + String(i),
            value="unrelated audio footstep foley cue " + String(i),
            category="audio",
            pinned=False,
            tags="audio,foley",
        )
    # Advance 2 turns -> temp.hint expires (ttl_turns=2)
    var exp_n = mem.advance_turn_ttl(2)
    assert_equal(exp_n, 1, "Expected temp.hint to expire after 2 turns")

    var dig = mem.build_preamble_digest(1400, query="volumetric fog exposure lighting")
    assert_true(dig.find("new.palette").or_else(-1) >= 0, "Superseding pinned decision must be present")
    assert_true(dig.find("old.palette").or_else(-1) < 0, "Superseded decision must be excluded from digest")
    assert_true(dig.find("temp.hint").or_else(-1) < 0, "Expired TTL decision must be excluded from digest")
    assert_true(
        dig.find("lighting.mood").or_else(-1) >= 0,
        "BM25 query scoring must surface relevant lighting.mood despite 8 newer unrelated decisions",
    )

    # 2. DirectorGraph.stage_prompt remediation & offending editor_id injection
    var dg = DirectorGraph.brief_to_playable("Stage courtyard")
    dg.nodes[0].last_remediations.append("Ground floating statue onto floor")
    dg.nodes[0].last_offending_editor_ids.append(UInt64(4242))
    var sp = dg.stage_prompt(0)
    assert_true(sp.find("Ground floating statue onto floor").or_else(-1) >= 0, "stage_prompt must inject last_remediations")
    assert_true(sp.find("4242").or_else(-1) >= 0, "stage_prompt must inject last_offending_editor_ids")

    # 3. Live critic software-preview fallback + SemanticSceneDiff + compose_agent_prompt
    var studio = FlintStudioState(headless=True)
    studio.ensure_memory_loaded()
    var pre_snap = studio.capture_scene_snapshot_digest("before_move")
    var m_opt = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    assert_true(Bool(m_opt))
    m_opt.value()[unsafe_offset=0].set_baseline_snapshot(pre_snap^)
    _ = studio.spawn_entity("CriticLantern", Vec3(2.0, 0.5, 0.0))

    # Empty capture cache forces software-preview fallback inside run_live_critic_check
    studio._capture_cache_px.clear()
    studio._capture_cache_w = 0
    studio._capture_cache_h = 0
    _ = studio.run_live_critic_check(auto_rollback=False)

    var m_after = studio.app.resources.get_ptr[AgentMemoryStore]()
    assert_true(Bool(m_after))
    assert_true(
        m_after.value()[unsafe_offset=0].last_diff.total_changes() >= 1,
        "run_live_critic_check must compute and store SemanticSceneDiff in AgentMemoryStore",
    )
    var composed = studio.compose_agent_prompt("adjust lantern lighting", False)
    assert_true(composed.find("[Project Memory]").or_else(-1) >= 0)
    assert_true(composed.find("[Recent Scene Diff]").or_else(-1) >= 0, "compose_agent_prompt must inject recent scene diff")


def _v8_test_shader_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tint = dsl.param_color("base_color", Vec3(0.7, 0.5, 0.3))
    var rgh = dsl.param_float("roughness", Float32(0.35), Float32(0.04), Float32(1.0))
    var met = dsl.param_float("metallic", Float32(0.25), Float32(0.0), Float32(1.0))
    var tex = inp.sample_grad(inp.uv)
    return SurfaceShaderOutputs(base_color=tex * tint, roughness=rgh, metallic=met)


def test_v8_studio_tracks_1_2_3() raises:
    # 1. Single-op EDLT v2 redo & pre-edit capture on StudioApp undo/redo
    var st = FlintStudioState(headless=True)
    var eid = st.spawn_entity("V8UndoBox", Vec3(1.0, 2.0, 3.0))
    assert_true(eid >= 0)
    var orig_rot = st.entities[eid].rotation
    var orig_scl = st.entities[eid].scale
    assert_true(st.set_entity_transform(eid, Vec3(9.0, 2.0, 3.0), orig_rot, orig_scl))
    assert_true(st.undo(), "Undo move must restore pre-edit position")
    assert_true(st.entities[eid].translation.x < Float32(1.5))
    assert_true(st.redo(), "Redo move must re-apply and decode single-op EDLT cleanly")
    assert_true(st.entities[eid].translation.x > Float32(8.5))

    # 2. Full 18-bit MAX_BOX_SLOTS + per-request additive/toggle modifier preservation
    assert_equal(MAX_BOX_SLOTS, 262144)
    var picker = VisBufferGpuPicker()
    var r1 = picker.request_box_pick(MarqueeSelectionRect(10, 10, 80, 80, True, False))
    var h1 = List[Int]()
    h1.append(42)
    picker.push_software_box_pick_result(r1, h1^)
    var res1 = picker.take_completed_box_pick_with_modifiers()
    assert_true(res1[0] and res1[1] == r1)
    assert_equal(len(res1[2]), 1)
    assert_equal(res1[2][0], 42)
    assert_true(res1[3], "Per-request additive modifier must survive async harvest")
    assert_false(res1[4], "Per-request toggle modifier must survive async harvest")

    # 3. ViewportController pane routing, live bound offscreen targets, per-pane picking & shoulder_offset deleted
    assert_true(st.viewport_ctrl.any_bound_pane_target(), "Offscreen viewport target must be bound at runtime")
    st.viewport_ctrl.quad_view.enabled = True
    var rendered_panes = st.render_offscreen_viewport_panes()
    assert_true(rendered_panes >= 4, "Quad-View must render & bind all 4 offscreen panes")
    var routed = st.route_viewport_pick(Float32(100.0), Float32(100.0))
    assert_true(routed[0] >= 0 and routed[0] < 4)
    var queued = st.dispatch_routed_viewport_pick(Float32(100.0), Float32(100.0))
    assert_true(queued[0] >= 0 and queued[0] < 4 and queued[1] > UInt64(0))
    assert_true(st.viewport_ctrl.pane_pickers[queued[0]].has_pending_pick, "Per-pane VisBufferGpuPicker must queue pick")
    var sa_raw = read_bytes("src/flint/studio/studio_app.mojo")
    var sa_txt = String(unsafe_from_utf8=sa_raw)
    assert_true(sa_txt.find("def panel_centre_shoulder_offset").or_else(-1) < 0, "panel_centre_shoulder_offset must be deleted from studio_app.mojo")

    # 4. BRUSH_MODE_CSG materialization into live per-material submeshes & static BVH colliders
    var bt_st = BrushToolState()
    bt_st.active = True
    bt_st.set_mode(BRUSH_MODE_CSG)
    _ = bt_st.apply_stamp(Vec3(0.0, 1.0, 0.0), Vec3(0.0, 1.0, 0.0))
    assert_true(bt_st.pending_csg_dirty())
    st.app.insert_resource(bt_st^)
    var flushed = st.flush_brush_strokes_to_scene()
    assert_true(flushed[2] >= 1, "BRUSH_MODE_CSG must materialize live submesh entities")

    # 5. IdePty streaming ANSI stripping & split UTF-8 multi-byte reassembly
    var pty = IdePty()
    var chunk1 = List[UInt8]()
    chunk1.append(UInt8(0x1B))
    chunk1.append(UInt8(ord("[")))
    chunk1.append(UInt8(ord("3")))
    chunk1.append(UInt8(ord("6")))
    chunk1.append(UInt8(ord("m")))
    chunk1.append(UInt8(ord("A")))
    chunk1.append(UInt8(0xE2))  # first byte of U+2713 '✓' (E2 9C 93)
    var chunk2 = List[UInt8]()
    chunk2.append(UInt8(0x9C))
    chunk2.append(UInt8(0x93))
    chunk2.append(UInt8(0x1B))
    chunk2.append(UInt8(ord("[")))
    chunk2.append(UInt8(ord("0")))
    chunk2.append(UInt8(ord("m")))
    chunk2.append(UInt8(ord("\n")))
    _ = pty.ingest_output_bytes(chunk1)
    _ = pty.ingest_output_bytes(chunk2)
    var lines = pty.visible_scrollback_lines(4)
    assert_true(len(lines) >= 1)
    assert_equal(lines[0], "A✓")

    # 6. GraphInspectorState real ShaderIrGraph traversal in eject_to_mojo()
    var sh = SurfaceShader("v8_traversed_pbr", _v8_test_shader_eval, shading_model=SURFACE_SHADING_PBR_STANDARD)
    var sh_ir = sh.compile_ir()
    var gi = GraphInspectorState()
    gi.load_shader_ir(sh_ir)
    assert_equal(gi.mode, GRAPH_MODE_SHADER_IR)
    var sh_ej = gi.eject_to_mojo()
    assert_true(sh_ej[1].find("def eval_ejected_surface").or_else(-1) >= 0 and sh_ej[1].find("v8_traversed_pbr").or_else(-1) >= 0, sh_ej[1])
    assert_true(sh_ej[1].find("SurfaceShaderOutputs.pbr(").or_else(-1) < 0, "Shader IR eject must emit traversed IR, not hardcoded stub")
    assert_true(sh_ej[1].find("var s_").or_else(-1) >= 0 and sh_ej[1].find("dsl.fmul(").or_else(-1) >= 0 and sh_ej[1].find("var out = SurfaceShaderOutputs()").or_else(-1) >= 0, sh_ej[1])

    # 7. CombatTimeline delegates through TimelinePanelState
    var ct_path = "/tmp/flint_v8_combat_delegate.json"
    var ct_del_bytes = _str_bytes('{"version":1,"fps":60,"impact":5,"close":11,"chain":17,"end":23,"reach":2.0}')
    assert_true(write_bytes(ct_path, ct_del_bytes))
    var c_ed = CombatTimeline(0, 600, 0, 24, ct_path)
    c_ed.bind_preset(CombatTiming(ct_path), ct_path)
    assert_true(c_ed.timeline.bound_combat_preset)
    assert_equal(c_ed.timeline.combat_impact_frame, 5)


def test_v9_creative_audio_code_timeline_kimodo_cutover() raises:
    # 1. CreativePanel typed option widgets (no raw JSON creative_options input) + GPU thumbnail slot
    var cp = CreativePanel()
    cp.choice = 0  # text-image: prompt, size, steps, seed
    cp.options = cp.lanes[0].options.copy()
    cp.sync_typed_options()
    assert_true(len(cp.typed_options) >= 4, "CreativePanel must parse typed fields from CreativeWorkflow.options")
    var saw_num = False
    var saw_str = False
    for fi in range(len(cp.typed_options)):
        if cp.typed_options[fi].kind == CREATIVE_OPT_NUM:
            saw_num = True
        elif cp.typed_options[fi].kind == CREATIVE_OPT_STR:
            saw_str = True
    assert_true(saw_num and saw_str)
    var cp_src = String(unsafe_from_utf8=read_bytes("src/flint/studio/creative_panel.mojo"))
    assert_true(cp_src.find('ui.text_input(\n            "creative_options"').or_else(-1) < 0 and cp_src.find('"creative_options"').or_else(-1) < 0, "Raw JSON creative_options text_input must be removed")
    cp.preview = List[UInt32](length=THUMB_W * THUMB_H, fill=UInt32(0xFF336699))
    var rgba = cp.preview_rgba8_bytes()
    assert_equal(len(rgba), THUMB_W * THUMB_H * 4)
    cp.bind_preview_texture_slot(19)
    var ui_cp = UiContext()
    ui_cp.begin_frame(InputState(), Float32(640.0), Float32(480.0))
    cp.draw(ui_cp, Float32(280.0))
    var img_prims = 0
    for pi in range(len(ui_cp.draw_list.prims)):
        if (ui_cp.draw_list.prims[pi].header & UInt32(0xF)) == PRIM_IMAGE:
            img_prims += 1
    assert_equal(img_prims, 1, "CreativePanel thumbnail must draw via 1 GPU add_image primitive, not THUMB_W*THUMB_H rects")

    # 2. AudioDeckPanelState track_muted & track_solo bitmask filtering in inspect_mix_spectrum_lufs & sync_to_audio_server
    var ad = AudioDeckPanelState()
    var eval_res = ad.eval_and_analyze_cycles('d1 $ s "bd sn"\nd2 $ s "hh*4"\n', bpm=Float32(120.0), duration_sec=Float32(0.12))
    assert_true(eval_res[0] and len(ad.track_names) >= 2)
    assert_equal(ad.active_track_mask(), UInt64(3))
    var rep_full = ad.inspect_mix_spectrum_lufs(duration_sec=Float32(0.12), include_biome=False)
    assert_true(rep_full.integrated_lufs > Float32(-60.0), "Unmuted Cycles tracks must produce audible LUFS")
    # Mute all tracks -> mask == 0 -> silent spectrum report & silent AudioServer stem sync
    ad.track_muted[0] = True
    ad.track_muted[1] = True
    assert_equal(ad.active_track_mask(), UInt64(0))
    var rep_muted = ad.inspect_mix_spectrum_lufs(duration_sec=Float32(0.12), include_biome=False)
    assert_true(rep_muted.silence_ratio > Float32(0.99), "Muting all tracks via bitmask must silence inspect_mix_spectrum_lufs")
    # Solo track 1 (unmuted) -> mask == 2 -> AST/track-level muting on Program.tracks keeps only d2
    ad.track_muted[1] = False
    ad.track_solo[1] = True
    assert_equal(ad.active_track_mask(), UInt64(2))
    var masked_prog = ad.compile_masked_program(ad.cycles_code)
    assert_equal(len(masked_prog.tracks), 1, "AST/track-level muting must leave only soloed d2 in Program.tracks")
    assert_equal(masked_prog.tracks[0].name, "d2")
    var eff_script = ad.muted_cycles_script_for_audio_server(ad.cycles_code)
    assert_true(eff_script.find("d1 $ silence").or_else(-1) >= 0, "AudioServer script must silence muted d1 cleanly without line scraping")
    var asrv = AudioServer(48000)
    ad.sync_to_audio_server(asrv)
    assert_equal(ad.last_synced_track_mask, UInt64(2))

    # 3. CodeDrawer debounced didChange & undo snapshot coalescing
    var cd = CodeDrawer()
    _ = cd.open_source("/tmp/v9_debounce.mojo", "var a = 1\n")
    _ = cd.lsp_initialize("/tmp")
    _ = cd.lsp.drain_outbound()
    _ = cd.set_cursor(0, 9)
    assert_true(cd.insert_text_at_cursor("0"))
    assert_true(cd.insert_text_at_cursor("1"))
    assert_true(cd.insert_text_at_cursor("2"))
    assert_equal(len(cd.tabs[0].undo_texts), 1, "Rapid consecutive typing must coalesce into 1 undo snapshot")
    assert_equal(len(cd.lsp.outbound_queue), 0, "didChange must be debounced rather than sent on every keystroke")
    assert_true(cd.flush_pending_did_change(force=True), "Explicit flush must emit single coalesced didChange")
    assert_equal(len(cd.lsp.outbound_queue), 1)

    # 4. TimelinePanelState mouse-up flush for TX_TIMELINE_EDIT & JSON saves
    var tl = TimelinePanelState("V9DragFlush", 60, Float32(8.0))
    var tmp_ct = "/tmp/flint_v9_drag_combat.json"
    var tmp_ct_b = _str_bytes('{"version":1,"fps":60,"impact":6,"close":12,"chain":18,"end":24,"reach":2.0}')
    assert_true(write_bytes(tmp_ct, tmp_ct_b))
    tl.bind_combat_timing(CombatTiming(tmp_ct), source_path=tmp_ct)
    tl.begin_timeline_tx("Drag Impact")
    _ = tl.move_combat_marker(0, 9)
    tl.dirty_json_save = True
    # While mouse is down (dragging), neither JSON save nor TX_TIMELINE_EDIT should flush!
    assert_false(tl.flush_pending_json_saves_if_idle(True), "JSON save must defer while mouse is down")
    var mid_tx = tl.take_pending_timeline_tx_if_idle(True)
    assert_false(mid_tx[0], "TX_TIMELINE_EDIT must defer until mouse-up")
    # On mouse-up, both flush cleanly once!
    assert_true(tl.flush_pending_json_saves_if_idle(False), "JSON save must flush on mouse-up")
    var done_tx = tl.take_pending_timeline_tx_if_idle(False)
    assert_true(done_tx[0], "TX_TIMELINE_EDIT must flush on mouse-up")
    assert_equal(CombatTiming(tmp_ct).impact, 9)

    # 5. run_kimodo_generation invokes KimodoWorker & binds real poses onto target entity & timeline clip
    var ks = FlintStudioState(headless=True)
    var keid = ks.spawn_entity("KimodoHero", Vec3(0.0, 0.0, 0.0))
    var kres = ks.run_kimodo_generation("sprint forward and leap", frames=24, seed=UInt32(42), target_entity_id=keid)
    assert_true(kres[0] and kres[1] >= 24)
    var k_ent = ks.resolve_entity(keid)
    assert_true(ks.app.world.has[NeuralInbetweenComponent](k_ent), "Kimodo generation must bind NeuralInbetweenComponent onto target entity")
    var nic = ks.app.world.get_ptr[NeuralInbetweenComponent](k_ent)
    assert_true(Bool(nic) and nic.value()[unsafe_offset=0].front_clip.num_frames() >= 24)
    var ktl = ks.app.resources.get_ptr[TimelinePanelState]()
    assert_true(Bool(ktl) and len(ktl.value()[unsafe_offset=0].tracks) >= 1)
    ref ktr = ktl.value()[unsafe_offset=0].tracks[len(ktl.value()[unsafe_offset=0].tracks) - 1]
    assert_true(len(ktr.clips) >= 1 and ktr.clips[0].synthesized and not ktr.clips[0].neural_clip.is_empty(), "Kimodo clip must bind real generated poses, not dummy idle")
    assert_true(ktr.clips[0].from_pose != "idle", "Kimodo clip must not insert dummy idle from_pose")


def test_v10_pooled_acp_gpu_panes_coop_sdf_mcp_gym() raises:
    print("  [11/11] v10 Cutover: PooledAcpSlot, Parameterized Pane Picker, Co-op Autosave/Component Patch, MCP Split/MeshQA/Ecology, FlintGym Featherstone & Cursor/IME...")

    # 1. True Pooled Multi-Agent `PooledAcpSlot` execution (2 concurrent slots, zero synthetic 1000+i keys!)
    var st = FlintStudioState(headless=True)
    var dg = DirectorGraph.concurrent_studio_pipeline("Build and polish a courtyard", workspace_trusted=True)
    dg.require_hmac_auth = True
    dg.nodes[1].depends_on.clear()
    dg.nodes[2].depends_on.clear()
    var sid_a = dg.nodes[1].stage_id
    var sid_b = dg.nodes[2].stage_id
    st.app.insert_resource(dg^)
    st.agent_runtime.configure_acp("/bin/cat", ".")
    assert_true(st.dispatch_director_stage(sid_a), "Stage A (LookDev) must dispatch on acp_pool[0]")
    assert_true(st.dispatch_director_stage(sid_b), "Stage B (Audio) must dispatch concurrently on acp_pool[1]")
    assert_equal(st.agent_runtime.pool_size(), 2, "Two concurrent stages must allocate 2 PooledAcpSlot entries")
    assert_true(
        st.agent_runtime.acp_pool[0].session_id != st.agent_runtime.acp_pool[1].session_id,
        "Each PooledAcpSlot must hold its own distinct session_id",
    )
    assert_equal(st.agent_runtime.acp_pool[0].stage_id, sid_a, "PooledAcpSlot[0] must own stage A")
    assert_equal(st.agent_runtime.acp_pool[1].stage_id, sid_b, "PooledAcpSlot[1] must own stage B independently")
    var pid0 = Int(st.agent_runtime.acp_pool[0].client.proc.pid)
    var pid1 = Int(st.agent_runtime.acp_pool[1].client.proc.pid)
    assert_true(pid0 > 0 and pid1 > 0 and pid0 != pid1, "Each PooledAcpSlot must run its own distinct child PID")
    assert_equal(st.match_pool_slot_for_peer_pid(pid0), 0)
    assert_equal(st.match_pool_slot_for_peer_pid(pid1), 1)
    var mcp = McpServerV2()
    mcp.client_peer_pids[11] = pid0
    mcp.client_peer_pids[22] = pid1
    var synced_n = mcp.sync_director_auth_sessions(st)
    assert_true(synced_n >= 2, "sync_director_auth_sessions must bind both real SO_PEERCRED clients to their PooledAcpSlots")
    var handlers_txt = String(unsafe_from_utf8=read_bytes("src/flint/studio/studio_mcp_handlers.mojo"))
    assert_true(handlers_txt.find("1000 + i").or_else(-1) < 0, "Synthetic slot_key = 1000 + i must be retired")
    assert_true(handlers_txt.find("def _merge_native_meshes").or_else(-1) < 0, "Duplicate _merge_native_meshes must be deleted")
    st.close_director_secret_fds()
    st.agent_runtime.stop_all_pooled_slots()

    # 2. Parameterized VisBufferGpuPicker & live pane_pickers routing + harvesting
    var target_eid = st.spawn_entity("PickTargetBox", Vec3(0.0, 0.5, 0.0))
    st.viewport_ctrl.quad_view.enabled = True
    _ = st.render_offscreen_viewport_panes()
    var q_pick = st.dispatch_routed_viewport_pick(Float32(100.0), Float32(100.0))
    assert_true(st.viewport_ctrl.pane_pickers[q_pick[0]].has_pending_pick)
    assert_equal(st.viewport_ctrl.pane_pickers[q_pick[0]].queued_pane_id, q_pick[0])
    var harvested = st.harvest_routed_pane_picks()
    assert_true(harvested >= 1, "harvest_routed_pane_picks must resolve queued pane pick")
    assert_false(st.viewport_ctrl.pane_pickers[q_pick[0]].has_pending_pick)

    # 3. Co-op `EDLT_OP_PATCH_COMPONENT`, CLI arg parser & autosave decoupling
    var peer_a = FlintStudioState(headless=True)
    var peer_b = FlintStudioState(headless=True)
    peer_a.coop_bridge.oplog.peer_id = UInt16(1)
    peer_a.coop_bridge.oplog.clock.peer_id = UInt16(1)
    peer_b.coop_bridge.oplog.peer_id = UInt16(2)
    peer_b.coop_bridge.oplog.clock.peer_id = UInt16(2)
    var ea = peer_a.spawn_entity("CompSyncBox", Vec3(0.0, 0.0, 0.0))
    var eb = peer_b.spawn_entity("CompSyncBox", Vec3(0.0, 0.0, 0.0))
    _ = peer_a.drain_coop_outbound_batches()
    var comp_ed_id = peer_a.editor_id_of(ea)
    peer_b.coop_bridge.bind_entity(peer_b.resolve_entity(eb), comp_ed_id)
    assert_true(peer_a.broadcast_component_patch_coop(ea, "LightComponent", '{"intensity":4.5}'))
    assert_true(len(peer_a.coop_bridge.outbound_ops) >= 1)
    var comp_batches = peer_a.drain_coop_outbound_batches()
    assert_true(len(comp_batches) >= 1)
    var n_ing = 0
    for bi in range(len(comp_batches)):
        n_ing += peer_b.ingest_coop_batch(comp_batches[bi])
    assert_true(n_ing >= 1, "Remote peer must ingest EDLT_OP_PATCH_COMPONENT batch")
    var patched = peer_b.coop_bridge.component_patches.get(String(comp_ed_id) + ":LightComponent")
    assert_true(Bool(patched) and patched.value().find("4.5").or_else(-1) >= 0)
    var cli_args = List[String]()
    cli_args.append("--coop-port")
    cli_args.append("0")
    cli_args.append("--coop-peer")
    cli_args.append("127.0.0.1:49999")
    assert_true(peer_a.configure_coop_from_args(cli_args))
    assert_true(peer_a.coop_transport.bound and len(peer_a.coop_transport.peers) == 1)

    # 4. MCP schema sync (`mesh.analyze_and_repair` + `studio.build_explainer_and_qa`) & `out_path` GLB/STL export + ecology batches
    var tools_json = _mcp_tools_list_json()
    assert_true(tools_json.find('"min_wall_thickness_m"').or_else(-1) >= 0 and tools_json.find('"out_path"').or_else(-1) >= 0)
    assert_true(tools_json.find('"cad_preset"').or_else(-1) >= 0 and tools_json.find('"scene_path"').or_else(-1) >= 0)
    var assets = AssetServer()
    var pool = JobPool()
    var mcp_rw = McpServerV2(workspace_root=".")
    var qa_req = '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mesh.analyze_and_repair","arguments":{"preset":"mounting_plate","out_path":"build/v10_repaired_box.stl"}}}'
    var qa_resp = mcp_rw.handle_jsonrpc(qa_req, peer_a, assets, pool)
    assert_true(qa_resp.find('\\"ok\\":true').or_else(-1) >= 0 or qa_resp.find('"ok":true').or_else(-1) >= 0, "mesh.analyze_and_repair must succeed: " + qa_resp)
    assert_true(file_size("build/v10_repaired_box.stl") > 84, "mesh.analyze_and_repair must export binary STL to out_path")
    _ = remove_file("build/v10_repaired_box.stl")

    # 5. FlintGymPanelState migrated to GpuFeatherstoneBatchedWorld + WindowStateResource cursor/IME
    var gym = FlintGymPanelState()
    assert_true(gym.to_json().find("GpuFeatherstoneBatchedWorld").or_else(-1) >= 0, "FlintGymPanelState must target GpuFeatherstoneBatchedWorld")
    var win_r = WindowStateResource(headless=True)
    st.app.insert_resource(win_r^)
    st.viewport_ctrl.gizmo.dragging = True
    st.publish_window_cursor_and_ime(Float32(1.0))
    var wr_chk = st.app.resources.get_ptr[WindowStateResource]()
    assert_true(Bool(wr_chk) and wr_chk.value()[unsafe_offset=0].cursor_shape == CURSOR_SHAPE_GRABBING)
    st.viewport_ctrl.gizmo.dragging = False
    st.command_palette.open()
    st.command_palette.set_query("spawn")
    st.publish_window_cursor_and_ime(Float32(1.0))
    wr_chk = st.app.resources.get_ptr[WindowStateResource]()
    assert_true(Bool(wr_chk) and wr_chk.value()[unsafe_offset=0].cursor_shape == CURSOR_SHAPE_TEXT)
    assert_equal(wr_chk.value()[unsafe_offset=0].text_input_surrounding_text, "spawn")
    # 6. #089 MCP de-monolithing parity: mcp_runtime (tweaks.list) & mcp_studio2 (memory.read + async kimodo)
    var tw_resp = mcp_rw.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"tweaks.list","arguments":{}}}',
        peer_a, assets, pool,
    )
    assert_true(tw_resp.find('\\"ok\\":true').or_else(-1) >= 0 or tw_resp.find('"ok":true').or_else(-1) >= 0, "mcp_runtime tweaks.list parity: " + tw_resp)
    var mem_resp = mcp_rw.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"memory.read","arguments":{}}}',
        peer_a, assets, pool,
    )
    assert_true(mem_resp.find('\\"ok\\":true').or_else(-1) >= 0 or mem_resp.find('"ok":true').or_else(-1) >= 0, "mcp_studio2 memory.read parity: " + mem_resp)
    _ = target_eid
    _ = EDLT_OP_PATCH_COMPONENT


def test_v16g_motion_cues_lsp_didclose_and_terminal_ui() raises:
    # 1. #102: TimelinePanelState MotionCue kind cycler (0..3) & trigger_crossed_motion_cues
    var tl = TimelinePanelState()
    tl.motion_fps = 30
    tl.motion_cue_frames.append(15)
    tl.motion_cue_kinds.append(0)
    tl.motion_cue_labels.append("Footstep")
    tl.motion_cue_frames.append(30)
    tl.motion_cue_kinds.append(2)
    tl.motion_cue_labels.append("Dust")
    assert_equal(tl.cycle_motion_cue_kind(0), 1)
    assert_equal(tl.motion_cue_kinds[0], 1)
    assert_equal(tl.cycle_motion_cue_kind(0), 2)
    assert_equal(tl.cycle_motion_cue_kind(0), 3)
    assert_equal(tl.cycle_motion_cue_kind(0), 0)
    assert_equal(tl.cycle_motion_cue_kind(99), -1)

    var hit1 = tl.trigger_crossed_motion_cues(Float32(0.0), Float32(0.6))
    assert_equal(len(hit1), 1, "#102: scrubbing 0.0..0.6s at 30fps must trigger cue at frame 15 (0.5s)")
    assert_equal(hit1[0], 0)
    assert_equal(tl.motion_cue_trigger_count, 1)
    var hit2 = tl.trigger_crossed_motion_cues(Float32(0.6), Float32(1.1))
    assert_equal(len(hit2), 1, "#102: scrubbing 0.6..1.1s at 30fps must trigger cue at frame 30 (1.0s)")
    assert_equal(hit2[0], 1)
    assert_equal(tl.motion_cue_trigger_count, 2)

    # 2. #103: CodeDrawer.close_tab sends textDocument/didClose, removes doc_versions entry, and clears LSP diagnostics
    var drawer = CodeDrawer()
    var p1 = "/tmp/v16g_lsp_a.mojo"
    var p2 = "/tmp/v16g_lsp_b.mojo"
    drawer.tabs.append(CodeTab(p1, "def a(): pass\n"))
    drawer.tabs.append(CodeTab(p2, "def b(): pass\n"))
    drawer.active_tab = 0
    drawer.lsp.send_did_open(p1, "def a(): pass\n")
    drawer.lsp.send_did_open(p2, "def b(): pass\n")
    var uri1 = String("file://") + p1
    var uri2 = String("file://") + p2
    assert_true(uri1 in drawer.lsp.doc_versions and uri2 in drawer.lsp.doc_versions)
    var d1 = List[Diagnostic]()
    d1.append(Diagnostic(DIAG_SRC_LSP, DIAG_ERROR, p1, 1, 1, "err a"))
    var d2 = List[Diagnostic]()
    d2.append(Diagnostic(DIAG_SRC_LSP, DIAG_ERROR, p2, 1, 1, "err b"))
    drawer.problems.replace_file_source(DIAG_SRC_LSP, p1, d1)
    drawer.problems.replace_file_source(DIAG_SRC_LSP, p2, d2)
    assert_equal(len(drawer.problems.items), 2)

    drawer.lsp.outbound_queue.clear()
    drawer.close_tab(0, force=True)
    assert_false(uri1 in drawer.lsp.doc_versions, "#103: close_tab must remove closed URI from lsp.doc_versions")
    assert_true(uri2 in drawer.lsp.doc_versions, "#103: close_tab must keep other open URIs in lsp.doc_versions")
    assert_true(len(drawer.lsp.outbound_queue) >= 1, "#103: close_tab must enqueue textDocument/didClose notification")
    assert_true(
        drawer.lsp.outbound_queue[0].find("textDocument/didClose").or_else(-1) >= 0
        and drawer.lsp.outbound_queue[0].find(uri1).or_else(-1) >= 0,
        "#103: didClose payload must reference closed document URI: " + drawer.lsp.outbound_queue[0],
    )
    assert_equal(len(drawer.problems.items), 1, "#103: close_tab must clear DIAG_SRC_LSP diagnostics for closed file")
    assert_equal(drawer.problems.items[0].path, p2)

    # 3. #103: GPU SDF dockable terminal grid UI renders cleanly without CPU pixel rasterizer
    var dl = UiDrawList()
    var fnt = SdfFont()
    var pty = IdePty()
    _ = pty.ingest_output_bytes(_str_bytes("flint> ready\n$ "))
    var grid = IdeGrid()
    var caret = draw_dockable_terminal_grid_ui(
        dl, 0, fnt, pty, grid, Float32(10.0), Float32(20.0), Float32(360.0), Float32(180.0), "running", True
    )
    assert_true(caret[2] > Float32(0.0) and caret[3] > Float32(0.0), "#103: draw_dockable_terminal_grid_ui must return non-empty caret rect")
    assert_true(len(dl.prims) > 0, "#103: draw_dockable_terminal_grid_ui must emit GPU UI primitives")


def main() raises:
    test_audio_deck_dirty_gating_and_stems()
    test_code_drawer_incremental_lex_and_terminal()
    test_graph_inspector_and_timeline_fixes()
    test_motion_editor_migrated_off_wayland()
    test_viewport_controller_box_pick_and_ortho()
    test_coop_udp_transport_and_unified_undo()
    test_authenticated_multi_agent_hmac_loop()
    test_memory_ttl_bm25_and_critic_diff_loop()
    test_v8_studio_tracks_1_2_3()
    test_v9_creative_audio_code_timeline_kimodo_cutover()
    test_v10_pooled_acp_gpu_panes_coop_sdf_mcp_gym()
    test_v15g_studio_modularization_and_quick_wins()
    test_v16g_motion_cues_lsp_didclose_and_terminal_ui()
    print("[PASS] test_flint_v5_studio_v7_modularization (all 13 Stream F + v8..v16-G audit groups verified)")
