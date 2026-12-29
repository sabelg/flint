"""End-to-End Verification Suite for Wave 2 Bet E — Autonomous Studio 2.0 (`tests/test_flint_v5_bet_e_studio2.mojo`).

Verifies every Bet E module and its live Studio UI / MCP v2 wiring:
  1. Multi-Role ACP Director DAG (`agent_director.mojo`): 4-stage DAG dependencies, workspace trust,
     per-role MCP tool allowlists, turn budgets, `EditorTransaction` boundaries, and retry/rollback.
  2. Deterministic Self-Healing Critic (`agent_critic.mojo`): real FLIP error diff, spatial/visual/PIE
     invariants, monotonic ratchet advance, automatic rollback + remediation, and A/B split PNG proof.
  3. Persistent Git-Committable Memory (`agent_memory.mojo`): `.flint/memory/` disk roundtrip,
     semantic scene diff, `<1.5 KB` digest, live `flint://memory/*` MCP resources, and `memory.read`/`write`.
  4. Docked `PANEL_PROFILER`, `PANEL_TIMELINE` & `VHUD_TOOL_BRUSH`: workspace presets, flamegraph +
     `AaaRenderGraph` VRAM aliasing inspector, deterministic multi-track + MotionBricks timeline,
     tactile viewport brushes (foliage, decal, SDF CSG, AI-region lasso), and live `ViewportHud` +
     `emit_studio_ui_draw_list` rendering.
  5. Live MCP v2 Studio 2.0 tools (`director.*`, `studio.gate_define`, `studio.ratchet_verify`,
     `profiler.capture_frame_breakdown`, `brush.*`, `ide.open` with workspace path confinement).
"""
from std.collections import List
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.image import decode_png
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.devtools.mcp_v2 import MCP_GATE_AUTO, McpServerV2
from flint.platform.input import InputState
from flint.platform.os import file_size, get_time, make_dirs, read_bytes, write_bytes
from flint.procedural.sdf import SdfGraph
from flint.render.aaa_render_graph import AaaGpuPassTiming, RgAliasingMetrics
from flint.render.font import SdfFont
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.studio import FlintStudioState
from flint.studio.agent_bus import (
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
)
from flint.studio.agent_critic import (
    GATE_STATUS_GREEN,
    GATE_STATUS_RED,
    AgentCritic,
    CriticMetrics,
)
from flint.studio.agent_director import (
    ARTIFACT_FLRP_REPRO,
    ARTIFACT_SCENE_DIGEST,
    DIRECTOR_STAGE_GAMEPLAY,
    DIRECTOR_STAGE_LAYOUT,
    DIRECTOR_STAGE_LOOKDEV,
    DIRECTOR_STAGE_QA_PLAYTEST,
    NODE_PASSED,
    NODE_PENDING,
    DirectorArtifact,
    DirectorGraph,
    role_allows_mcp_tool,
)
from flint.studio.agent_memory import (
    MEMORY_URI_DECISIONS,
    MEMORY_URI_DIGEST,
    MEMORY_URI_MATERIAL_LIBRARY,
    MEMORY_URI_REGRESSIONS,
    MEMORY_URI_SCENE_DIFF,
    MEMORY_URI_STYLE_BIBLE,
    AgentMemoryStore,
    SceneEntitySnap,
    SceneSnapshotDigest,
    diff_scene_snapshots,
)
from flint.studio.brush_tool import (
    BRUSH_MODE_AI_LASSO,
    BRUSH_MODE_DECAL,
    BRUSH_MODE_FOLIAGE,
    BRUSH_MODE_SDF,
    BrushToolState,
    draw_brush_viewport_overlay,
)
from flint.studio.profiler_panel import (
    PROF_TAB_BARRIERS,
    PROF_TAB_FLAMEGRAPH,
    PROF_TAB_VRAM_ALIASING,
    ProfilerPanelState,
    draw_profiler_panel,
)
from flint.studio.studio_ui_panels import emit_studio_ui_draw_list
from flint.studio.studio_workspace import (
    PANEL_PROFILER,
    PANEL_TIMELINE,
    WorkspacePresetManager,
    build_workspace_dockspace,
)
from flint.studio.timeline_panel import (
    TimelinePanelState,
    draw_timeline_panel,
)
from flint.studio.viewport_hud import (
    VHUD_ACT_OPEN_PROFILER,
    VHUD_ACT_TOOL_BRUSH,
    VHUD_PIE_STOPPED,
    VHUD_TOOL_BRUSH,
    VHUD_TOOL_MOVE,
    WORKSPACE_COUNT,
    ViewportHud,
)
from flint.ui.animator import UI_ANIM_INSTANT, UiAnimator
from flint.ui.context import UiContext
from flint.ui.draw_list import UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme


def _make_tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var ns = Int(get_time() * 1000000.0)
    var path = "/tmp/flint_bet_e_" + tag + "_" + String(pid) + "_" + String(ns)
    _ = make_dirs(path)
    return path


def _mcp_init(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
) raises:
    var resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test_bet_e","version":"1.0"}}}',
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


def test_director_dag_allowlists_and_rollback() raises:
    print("  [1/6] Multi-Role ACP Director DAG (allowlists, trust, turn budgets, rollback)...")
    # Per-role MCP tool allowlists
    assert_true(role_allows_mcp_tool(ROLE_SCENE_BUILDER, "procedural.eval_sdf"))
    assert_false(role_allows_mcp_tool(ROLE_SCENE_BUILDER, "code.build_hot_reload"))
    assert_true(role_allows_mcp_tool(ROLE_LOOKDEV_ARTIST, "render.set_stylized_post"))
    assert_false(role_allows_mcp_tool(ROLE_LOOKDEV_ARTIST, "ecs.despawn_entity"))
    assert_true(role_allows_mcp_tool(ROLE_GAMEPLAY_CODER, "code.build_hot_reload"))
    assert_true(role_allows_mcp_tool(ROLE_GAMEPLAY_CODER, "ide.open"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "pie.run_playtest"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "render.capture_multiview"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "procedural.eval_sdf", "read"))
    assert_true(role_allows_mcp_tool(ROLE_LOOKDEV_ARTIST, "procedural.eval_sdf", "apply_patch", "material", "roughness"))
    assert_false(role_allows_mcp_tool(ROLE_LOOKDEV_ARTIST, "procedural.eval_sdf", "apply_patch", "part", "geometry"))
    assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "procedural.eval_sdf", "apply_patch", "material", "roughness"))
    assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "ecs.spawn_entity"))
    assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "code.build_hot_reload"))

    # Untrusted workspace MUST block autonomous DAG execution (no ungated YOLO!)
    var dag = DirectorGraph.brief_to_playable("Build coastal lantern plaza", workspace_trusted=False)
    assert_equal(len(dag.nodes), 4)
    var blocked_trust = dag.begin_stage(DIRECTOR_STAGE_LAYOUT, UInt64(101), 0)
    assert_false(blocked_trust[0])
    assert_true(blocked_trust[1].find("trust").or_else(-1) >= 0)

    # Grant trust -> still enforces zero checkpoint_tx_id rejection & DAG dependencies
    dag.workspace_trusted = True
    var blocked_tx = dag.begin_stage(DIRECTOR_STAGE_LAYOUT, UInt64(0), 0)
    assert_false(blocked_tx[0])
    var blocked_dep = dag.begin_stage(DIRECTOR_STAGE_LOOKDEV, UInt64(102), 1)
    assert_false(blocked_dep[0])

    # Run Layout -> LookDev -> Gameplay -> QA Playtest with QA failure routing back to Gameplay
    var s0 = dag.begin_stage(DIRECTOR_STAGE_LAYOUT, UInt64(101), 0)
    assert_true(s0[0])
    assert_true(dag.check_tool_allowed(DIRECTOR_STAGE_LAYOUT, "scene.solve_layout")[0])
    assert_false(dag.check_tool_allowed(DIRECTOR_STAGE_LAYOUT, "code.build_hot_reload")[0])
    assert_true(dag.record_turn(DIRECTOR_STAGE_LAYOUT)[0])

    var critic = AgentCritic()
    var pass_v = critic.evaluate(CriticMetrics())
    assert_true(pass_v.passed)
    var c0 = dag.complete_stage(
        DIRECTOR_STAGE_LAYOUT,
        pass_v,
        DirectorArtifact(ARTIFACT_SCENE_DIGEST, DIRECTOR_STAGE_LAYOUT, DIRECTOR_STAGE_LOOKDEV, "Layout grounded"),
    )
    assert_true(c0[0])
    assert_equal(c0[1], DIRECTOR_STAGE_LOOKDEV)
    assert_equal(dag.nodes[0].status, NODE_PASSED)

    assert_true(dag.begin_stage(DIRECTOR_STAGE_LOOKDEV, UInt64(102), 1)[0])
    var c1 = dag.complete_stage(
        DIRECTOR_STAGE_LOOKDEV,
        pass_v,
        DirectorArtifact(ARTIFACT_SCENE_DIGEST, DIRECTOR_STAGE_LOOKDEV, DIRECTOR_STAGE_GAMEPLAY, "LookDev green"),
    )
    assert_true(c1[0])
    assert_equal(c1[1], DIRECTOR_STAGE_GAMEPLAY)

    assert_true(dag.begin_stage(DIRECTOR_STAGE_GAMEPLAY, UInt64(103), 2)[0])
    var c2 = dag.complete_stage(
        DIRECTOR_STAGE_GAMEPLAY,
        pass_v,
        DirectorArtifact(ARTIFACT_SCENE_DIGEST, DIRECTOR_STAGE_GAMEPLAY, DIRECTOR_STAGE_QA_PLAYTEST, "Gameplay built"),
    )
    assert_true(c2[0])
    assert_equal(c2[1], DIRECTOR_STAGE_QA_PLAYTEST)

    # QA Playtest fails -> routes rollback back to Gameplay!
    assert_true(dag.begin_stage(DIRECTOR_STAGE_QA_PLAYTEST, UInt64(104), 3)[0])
    var fail_m = CriticMetrics()
    fail_m.playtest_violations = 2
    fail_m.add_offender(UInt64(42), "fell through floor at tick 120")
    var fail_v = critic.evaluate(fail_m)
    assert_false(fail_v.passed)
    var c3_fail = dag.complete_stage(
        DIRECTOR_STAGE_QA_PLAYTEST,
        fail_v,
        DirectorArtifact(ARTIFACT_FLRP_REPRO, DIRECTOR_STAGE_QA_PLAYTEST, DIRECTOR_STAGE_GAMEPLAY, "repro.flrp"),
    )
    assert_false(c3_fail[0])
    assert_equal(c3_fail[1], DIRECTOR_STAGE_GAMEPLAY)
    assert_equal(dag.nodes[2].status, NODE_PENDING)

    # Re-run Gameplay + QA Playtest -> all stages pass
    assert_true(dag.begin_stage(DIRECTOR_STAGE_GAMEPLAY, UInt64(105), 4)[0])
    assert_true(
        dag.complete_stage(
            DIRECTOR_STAGE_GAMEPLAY,
            pass_v,
            DirectorArtifact(ARTIFACT_SCENE_DIGEST, DIRECTOR_STAGE_GAMEPLAY, DIRECTOR_STAGE_QA_PLAYTEST, "Fixed floor"),
        )[0]
    )
    assert_true(dag.begin_stage(DIRECTOR_STAGE_QA_PLAYTEST, UInt64(106), 5)[0])
    assert_true(
        dag.complete_stage(
            DIRECTOR_STAGE_QA_PLAYTEST,
            pass_v,
            DirectorArtifact(ARTIFACT_SCENE_DIGEST, DIRECTOR_STAGE_QA_PLAYTEST, -1, "QA 100% green"),
        )[0]
    )
    assert_true(dag.all_passed())

    # Turn budget exhaustion halts cleanly (no runaway loop)
    var tiny = DirectorGraph.brief_to_playable("Budget test", workspace_trusted=True)
    tiny.nodes[0].max_turns = 1
    assert_true(tiny.begin_stage(DIRECTOR_STAGE_LAYOUT, UInt64(200), 0)[0])
    assert_true(tiny.record_turn(DIRECTOR_STAGE_LAYOUT)[0])
    assert_false(tiny.record_turn(DIRECTOR_STAGE_LAYOUT)[0])
    assert_true(tiny.halted)


def test_agent_critic_flip_ratchet_and_ab_png() raises:
    print("  [2/6] Deterministic Self-Healing Critic (FLIP diff, ratchet, rollback, A/B PNG)...")
    var tmp = _make_tmp_dir("critic")
    var w = 32
    var h = 24
    var base_px = List[UInt32](length=w * h, fill=UInt32(0xFF406080))
    var good_px = List[UInt32](length=w * h, fill=UInt32(0xFF446484))
    var bad_px = List[UInt32](length=w * h, fill=UInt32(0xFFFDFDFD))

    var critic = AgentCritic()
    critic.set_baseline_pixels(base_px, w, h, UInt64(111))

    # Good frame passes and advances ratchet
    var m_ok = CriticMetrics()
    m_ok.state_hash = UInt64(222)
    var v_ok = critic.evaluate(m_ok, good_px, w, h, base_px, w, h)
    assert_true(v_ok.passed)
    assert_true(v_ok.ratchet_advanced)
    assert_false(v_ok.should_rollback)
    assert_equal(v_ok.spatial_status, GATE_STATUS_GREEN)
    assert_equal(critic.ratchet_step, 1)

    # Write A/B split PNG proof and decode-verify it
    var ab_path = tmp + "/ratchet_ab.png"
    assert_true(critic.write_ab_proof(base_px, good_px, w, h, ab_path))
    var dec = decode_png(read_bytes(ab_path))
    assert_true(dec.valid)
    assert_equal(dec.width, w)
    assert_equal(dec.height, h)

    # Regression (floating + penetration + blown-out FLIP) triggers rollback + remediation
    var m_bad = CriticMetrics()
    m_bad.floating_count = 2
    m_bad.penetration_count = 1
    m_bad.clipped_white_ratio = Float32(0.95)
    m_bad.add_offender(UInt64(99), "lantern floating 0.42m above stone quay")
    var v_bad = critic.evaluate(m_bad, bad_px, w, h, base_px, w, h)
    assert_false(v_bad.passed)
    assert_true(v_bad.should_rollback)
    assert_equal(v_bad.spatial_status, GATE_STATUS_RED)
    assert_equal(v_bad.visual_status, GATE_STATUS_RED)
    assert_true(len(v_bad.remediation) >= 3)
    assert_true(v_bad.flip_mean > 0.2)
    assert_equal(critic.total_rollbacks, 1)


def test_persistent_memory_disk_and_scene_diff() raises:
    print("  [3/6] Persistent .flint/memory/ Store & Semantic Scene Diff...")
    var tmp = _make_tmp_dir("mem")
    var store = AgentMemoryStore(tmp)
    _ = store.upsert_decision("lighting_palette", "warm_amber_moonlight", "art_direction", "Hero readability", "Lookdev", True)
    _ = store.record_approval_decision(False, "material.roughness", "keep stone roughness >= 0.65", ROLE_LOOKDEV_ARTIST)
    store.save_material_recipe("oxidized_bronze", '{"roughness":0.42,"metallic":0.88}', "ref_bronze.png", "metal,coastal")
    store.pin_regression("reg_quay", "Quay Floor Invariant", "repros/quay.flrp", "player.y >= -0.5", "987654321", True)
    store.style_bible += "\n- Always preserve silhouette contrast against dusk sky.\n"
    assert_true(store.save_to_disk())

    # Reload into a brand-new AgentMemoryStore instance from `.flint/memory/`
    var reloaded = AgentMemoryStore(tmp)
    assert_true(reloaded.load_from_disk())
    assert_equal(len(reloaded.decisions), 2)
    assert_equal(len(reloaded.materials), 1)
    assert_equal(len(reloaded.regressions), 1)
    assert_true(reloaded.style_bible.find("silhouette contrast").or_else(-1) >= 0)

    # Compact preamble digest must stay <= 1500 bytes
    var digest = reloaded.build_preamble_digest(1400)
    assert_true(digest.byte_length() > 40 and digest.byte_length() <= 1400)

    # Verify all `flint://memory/*` resource URIs
    assert_true(reloaded.render_resource(MEMORY_URI_DECISIONS)[0])
    assert_true(reloaded.render_resource(MEMORY_URI_STYLE_BIBLE)[0])
    assert_true(reloaded.render_resource(MEMORY_URI_MATERIAL_LIBRARY)[0])
    assert_true(reloaded.render_resource(MEMORY_URI_REGRESSIONS)[0])
    assert_true(reloaded.render_resource(MEMORY_URI_DIGEST)[0])
    assert_true(reloaded.render_resource(MEMORY_URI_SCENE_DIFF)[0])

    # Semantic Scene Diff between two checkpoints
    var snap_a = SceneSnapshotDigest("before")
    snap_a.mood_name = "overcast_studio"
    snap_a.exposure = Float32(1.0)
    snap_a.entities.append(SceneEntitySnap(UInt64(1), "Ground", Vec3(0.0, 0.0, 0.0), Vec3(10.0, 1.0, 10.0), 0))
    snap_a.entities.append(SceneEntitySnap(UInt64(2), "Lantern", Vec3(1.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), 1))

    var snap_b = SceneSnapshotDigest("after")
    snap_b.mood_name = "golden_hour"
    snap_b.exposure = Float32(1.25)
    snap_b.entities.append(SceneEntitySnap(UInt64(1), "Ground", Vec3(0.0, 0.0, 0.0), Vec3(10.0, 1.0, 10.0), 0))
    snap_b.entities.append(SceneEntitySnap(UInt64(2), "Lantern", Vec3(2.5, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), 3))
    snap_b.entities.append(SceneEntitySnap(UInt64(3), "Archway", Vec3(0.0, 0.0, -4.0), Vec3(2.0, 3.0, 1.0), 2))

    var diff = diff_scene_snapshots(snap_a, snap_b, flip_delta=-0.04)
    assert_equal(len(diff.added_ids), 1)
    assert_equal(len(diff.moved_ids), 1)
    assert_equal(len(diff.material_changed_ids), 1)
    assert_true(diff.mood_changed)
    assert_true(diff.to_json().find("Archway").or_else(-1) >= 0)


def test_docked_profiler_timeline_and_brushes() raises:
    print("  [4/6] Docked PANEL_PROFILER, PANEL_TIMELINE & VHUD_TOOL_BRUSH...")
    # All 5 workspace presets dock PANEL_PROFILER and PANEL_TIMELINE cleanly
    for preset in range(WORKSPACE_COUNT):
        var d = build_workspace_dockspace(preset, dock_style_v2=True)
        d.solve_layout(RectF(0.0, 0.0, 1280.0, 720.0))
        assert_true(d.find_panel(PANEL_PROFILER)[0] >= 0, "missing PANEL_PROFILER in preset " + String(preset))
        assert_true(d.find_panel(PANEL_TIMELINE)[0] >= 0, "missing PANEL_TIMELINE in preset " + String(preset))

    # ProfilerPanelState ingests AaaGpuPassTiming + RgAliasingMetrics & renders all 3 tabs
    var prof = ProfilerPanelState()
    prof.seed_canonical_if_empty(Float32(5.2))
    var custom_passes = List[AaaGpuPassTiming]()
    custom_passes.append(AaaGpuPassTiming("VisBufferCull", UInt64(400_000), 0.40))
    custom_passes.append(AaaGpuPassTiming("DeferredLighting", UInt64(2_100_000), 2.10))
    var alias = RgAliasingMetrics(64 * 1024 * 1024, 32 * 1024 * 1024, 32 * 1024 * 1024, Float32(0.5), 4, 3)
    prof.push_frame(Float32(1.4), Float32(4.8), custom_passes, alias)
    assert_true(prof.identify_bottleneck().find("DeferredLighting").or_else(-1) >= 0)
    assert_true(prof.to_breakdown_json().find("33554432").or_else(-1) >= 0)

    var ui = UiContext()
    var theme = StudioTheme()
    var pr = RectF(0.0, 0.0, 620.0, 220.0)
    for tab in range(3):
        prof.active_tab = tab
        ui.draw_list.clear()
        _ = draw_profiler_panel(ui, prof, pr, theme)
        assert_true(ui.draw_list.count() > 8, "profiler tab " + String(tab) + " emitted too few prims")

    # TimelinePanelState deterministic evaluation, .flseq JSON roundtrip & drawing
    var tl = TimelinePanelState("BossIntro", 60, 8.0)
    tl.seed_default_sequence_if_empty()
    var ev1 = tl.evaluate_at(Float32(2.0))
    var ev2 = tl.evaluate_at(Float32(2.0))
    assert_equal(ev1.eval_hash, ev2.eval_hash)
    assert_true(ev1.has_camera)
    assert_true(len(ev1.active_neural_clips) == 1)
    var flseq = tl.to_flseq_json()
    var tl_reloaded = TimelinePanelState()
    assert_true(tl_reloaded.load_flseq_json(flseq))
    assert_equal(len(tl_reloaded.tracks), len(tl.tracks))
    ui.draw_list.clear()
    _ = draw_timeline_panel(ui, tl, pr, theme)
    assert_true(ui.draw_list.count() > 12)

    # BrushToolState: foliage scatter, decal stamp, SDF carve/add -> SdfGraph, AI-region lasso
    var brush = BrushToolState()
    brush.active = True
    brush.set_mode(BRUSH_MODE_FOLIAGE)
    var r_fol = brush.begin_stroke(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0))
    assert_true(r_fol.foliage_added > 0)
    assert_equal(len(brush.foliage_instances), r_fol.foliage_added)

    brush.set_mode(BRUSH_MODE_DECAL)
    var r_dec = brush.apply_stamp(Vec3(1.0, 0.0, 1.0), Vec3(0.0, 1.0, 0.0))
    assert_equal(r_dec.decals_placed, 1)

    brush.set_mode(BRUSH_MODE_SDF)
    brush.sdf_subtractive = False
    _ = brush.apply_stamp(Vec3(0.0, 1.0, 0.0), Vec3(0.0, 1.0, 0.0))
    brush.sdf_subtractive = True
    _ = brush.apply_stamp(Vec3(0.4, 1.0, 0.0), Vec3(0.0, 1.0, 0.0))
    var sdf_g = SdfGraph()
    assert_equal(brush.apply_sdf_ops_to_graph(sdf_g), 2)
    assert_true(sdf_g.node_count() >= 3)

    brush.set_mode(BRUSH_MODE_AI_LASSO)
    _ = brush.begin_stroke(Vec3(-2.0, 0.0, -2.0), Vec3(0.0, 1.0, 0.0))
    _ = brush.apply_stamp(Vec3(2.0, 0.0, -2.0), Vec3(0.0, 1.0, 0.0))
    _ = brush.apply_stamp(Vec3(2.0, 0.0, 2.0), Vec3(0.0, 1.0, 0.0))
    var epos = List[Vec3]()
    epos.append(Vec3(0.5, 0.0, 0.5))
    epos.append(Vec3(10.0, 0.0, 10.0))
    var eids = List[UInt64]()
    eids.append(UInt64(77))
    eids.append(UInt64(88))
    brush.end_stroke(epos, eids)
    assert_true(brush.ai_lasso.active)
    assert_equal(len(brush.ai_lasso.contained_editor_ids), 1)
    assert_equal(brush.ai_lasso.contained_editor_ids[0], UInt64(77))
    assert_true(brush.ai_lasso.to_mcp_json().find("77").or_else(-1) >= 0)

    # ViewportHud VHUD_TOOL_BRUSH + brush overlay rendering
    var vhud = ViewportHud()
    var dl = UiDrawList()
    var font = SdfFont()
    var anim = UiAnimator()
    anim.mode = UI_ANIM_INSTANT
    var vp = RectF(200.0, 40.0, 760.0, 500.0)
    _ = vhud.draw(
        dl, 0, font, theme, anim, vp,
        VHUD_TOOL_BRUSH, False, True, Float32(0.5),
        VHUD_PIE_STOPPED, False, False, False,
        False, False, True,
        Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, -1.0),
        1, "", 0.0, 0.0, False, False,
        brush_mode=BRUSH_MODE_AI_LASSO,
        quality_gate_status=GATE_STATUS_GREEN,
    )
    assert_true(dl.count() > 25)
    draw_brush_viewport_overlay(
        dl, 0, font, theme, vp, brush,
        Vec3(0.0, 3.0, 7.0), Vec3(0.0, -0.3, -0.95).normalized(),
        Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.95, -0.3).normalized(), Float32(52.0),
    )
    assert_true(dl.count() > 35)
    _ = VHUD_ACT_OPEN_PROFILER
    _ = VHUD_ACT_TOOL_BRUSH
    _ = VHUD_TOOL_MOVE
    _ = PROF_TAB_FLAMEGRAPH
    _ = PROF_TAB_VRAM_ALIASING
    _ = PROF_TAB_BARRIERS


def test_live_studio_ui_panels_wiring() raises:
    print("  [5/6] Live Studio UI Panels Wiring (`emit_studio_ui_draw_list`)...")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=640,
        height=400,
        worker_threads=0,
    )
    var ui_dl = UiDrawList()
    var ui_font = SdfFont()
    var inp = InputState()
    _ = WorkspacePresetManager.ensure_panel_visible(studio.dock, PANEL_PROFILER)
    emit_studio_ui_draw_list(ui_dl, studio, 0, ui_font, 640, 400, 4.2, 0, 0, inp, Float32(1.0 / 60.0))
    assert_true(studio.app.resources.has[ProfilerPanelState]())
    assert_true(studio.app.resources.has[TimelinePanelState]())
    assert_true(studio.app.resources.has[BrushToolState]())

    ui_dl.clear()
    _ = WorkspacePresetManager.ensure_panel_visible(studio.dock, PANEL_TIMELINE)
    emit_studio_ui_draw_list(ui_dl, studio, 0, ui_font, 640, 400, 4.5, 0, 0, inp, Float32(1.0 / 60.0))
    assert_true(ui_dl.count() > 40)


def test_live_mcp_v2_studio2_endpoints() raises:
    print("  [6/6] Live MCP v2 Endpoints (`flint://memory/*`, `director.*`, `ratchet`, `profiler`, `brush`, `ide.open`)...")
    var ws = _make_tmp_dir("mcp")
    var sample_mojo = ws + "/src/demo_scene.mojo"
    _ = make_dirs(ws + "/src")
    var content = String("def main():\n    print('hello flint')\n")
    var cbytes = List[UInt8](capacity=content.byte_length())
    for b in content.as_bytes():
        cbytes.append(b)
    assert_true(write_bytes(sample_mojo, cbytes))

    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _mcp_init(mcp, studio, assets, pool)

    # 1. tools/list & resources/list include all Studio 2.0 surfaces
    var tlist = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', studio, assets, pool)
    assert_true(tlist.find('"memory.read"').or_else(-1) >= 0)
    assert_true(tlist.find('"memory.write"').or_else(-1) >= 0)
    assert_true(tlist.find('"director.plan"').or_else(-1) >= 0)
    assert_true(tlist.find('"director.step"').or_else(-1) >= 0)
    assert_true(tlist.find('"director.scrub_and_capture"').or_else(-1) >= 0)
    assert_true(tlist.find('"studio.ratchet_verify"').or_else(-1) >= 0)
    assert_true(tlist.find('"profiler.capture_frame_breakdown"').or_else(-1) >= 0)
    assert_true(tlist.find('"brush.configure_and_stroke"').or_else(-1) >= 0)
    assert_true(tlist.find('"ide.open"').or_else(-1) >= 0)

    var rlist = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":3,"method":"resources/list","params":{}}', studio, assets, pool)
    assert_true(rlist.find('"flint://memory/decisions"').or_else(-1) >= 0)
    assert_true(rlist.find('"flint://memory/style_bible"').or_else(-1) >= 0)
    assert_true(rlist.find('"flint://memory/digest"').or_else(-1) >= 0)

    # 2. memory.write -> persisted `.flint/memory/` -> memory.read + flint://memory/decisions
    var mw = _mcp_call(
        mcp, studio, assets, pool, 4, "memory.write",
        '{"scope":"decisions","key":"hero_mood","value":"golden_hour","category":"art_direction","pinned":true}',
    )
    assert_true(mw.find('"ok":true').or_else(-1) >= 0 and mw.find('"persisted":true').or_else(-1) >= 0, mw)
    assert_true(file_size(ws + "/.flint/memory/decisions.json") > 10)

    var mr = _mcp_call(mcp, studio, assets, pool, 5, "memory.read", '{"scope":"decisions","key":"hero_mood"}')
    assert_true(mr.find("golden_hour").or_else(-1) >= 0, mr)

    var rread = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"resources/read","params":{"uri":"flint://memory/decisions"}}',
        studio, assets, pool,
    )
    assert_true(rread.find("golden_hour").or_else(-1) >= 0, rread)

    # 3. director.plan + director.step (allowlist check + stage completion)
    var dp = _mcp_call(mcp, studio, assets, pool, 7, "director.plan", '{"workflow":"brief_to_playable","goal":"Harbor demo","trust_workspace":true}')
    assert_true(dp.find('"ok":true').or_else(-1) >= 0 and dp.find('"Layout"').or_else(-1) >= 0, dp)
    var db = _mcp_call(mcp, studio, assets, pool, 8, "director.step", '{"stage_id":0,"action":"begin"}')
    assert_true(db.find('"ok":true').or_else(-1) >= 0 and db.find('"checkpoint_tx_id"').or_else(-1) >= 0, db)
    var dc = _mcp_call(mcp, studio, assets, pool, 9, "director.step", '{"stage_id":3,"action":"check_tool","tool_name":"ecs.spawn_entity"}')
    assert_true(dc.find('"allowed":false').or_else(-1) >= 0, dc)

    # 4. studio.gate_define + studio.ratchet_verify
    var gd = _mcp_call(mcp, studio, assets, pool, 10, "studio.gate_define", '{"max_floating":0,"max_flip_mean":0.25}')
    assert_true(gd.find('"ok":true').or_else(-1) >= 0, gd)
    var rv = _mcp_call(mcp, studio, assets, pool, 11, "studio.ratchet_verify", '{"width":96,"height":64}')
    assert_true(rv.find('"ok":true').or_else(-1) >= 0 and rv.find('"verdict"').or_else(-1) >= 0, rv)

    # 5. director.scrub_and_capture -> writes real PNG and returns deterministic eval_hash
    var sc = _mcp_call(
        mcp, studio, assets, pool, 12, "director.scrub_and_capture",
        '{"time_sec":2.0,"width":128,"height":96,"output_path":"shots/timeline_2s.png"}',
    )
    assert_true(sc.find('"ok":true').or_else(-1) >= 0 and sc.find('"eval_hash"').or_else(-1) >= 0, sc)
    var dec = decode_png(read_bytes(ws + "/shots/timeline_2s.png"))
    assert_true(dec.valid and dec.width == 128 and dec.height == 96)

    # 6. profiler.capture_frame_breakdown
    var pr = _mcp_call(mcp, studio, assets, pool, 13, "profiler.capture_frame_breakdown", "{}")
    assert_true(pr.find('"ok":true').or_else(-1) >= 0 and pr.find('"aliasing"').or_else(-1) >= 0 and pr.find('"gpu_passes"').or_else(-1) >= 0, pr)

    # 7. brush.configure_and_stroke (ai_lasso) + brush.get_ai_region
    var br = _mcp_call(
        mcp, studio, assets, pool, 14, "brush.configure_and_stroke",
        '{"mode":"ai_lasso","radius_m":2.0,"prompt_hint":"lanterns around courtyard","points":[[-3,0,-3],[3,0,-3],[3,0,3],[-3,0,3]]}',
    )
    assert_true(br.find('"ok":true').or_else(-1) >= 0 and br.find("lanterns around courtyard").or_else(-1) >= 0, br)
    var rg = _mcp_call(mcp, studio, assets, pool, 15, "brush.get_ai_region", "{}")
    assert_true(rg.find('"active":true').or_else(-1) >= 0 and rg.find('"bounds_min"').or_else(-1) >= 0, rg)

    # 8. ide.open (valid workspace file succeeds; traversal outside workspace is rejected!)
    var io_ok = _mcp_call(mcp, studio, assets, pool, 16, "ide.open", '{"path":"src/demo_scene.mojo","line":2,"col":5}')
    assert_true(io_ok.find('"ok":true').or_else(-1) >= 0 and io_ok.find('vscode://file/').or_else(-1) >= 0, io_ok)
    var io_bad = _mcp_call(mcp, studio, assets, pool, 17, "ide.open", '{"path":"../../etc/passwd","line":1,"col":1}')
    assert_true(io_bad.find('"ok":false').or_else(-1) >= 0, io_bad)


def main() raises:
    print("Running Flint v5 Bet E — Autonomous Studio 2.0 Verification Suite...")
    test_director_dag_allowlists_and_rollback()
    test_agent_critic_flip_ratchet_and_ab_png()
    test_persistent_memory_disk_and_scene_diff()
    test_docked_profiler_timeline_and_brushes()
    test_live_studio_ui_panels_wiring()
    test_live_mcp_v2_studio2_endpoints()
    print("PASS: All 6 Bet E Autonomous Studio 2.0 test suites passed!")
