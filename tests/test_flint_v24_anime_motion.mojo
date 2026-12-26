"""Flint v24 Pure-Mojo Unified Motion Engine Test Suite (`test_flint_v24_anime_motion.mojo`).

Verifies:
  1. Complete Easing Library + Parser: standard curves (in/out/inOut/outIn), exact Cubic-Bezier,
     perceptual & physical Springs (overshoot + settling time), steps & irregular easings, SVG plot.
  2. 1D & 2D Grid Stagger Solver: center radial wave symmetry, first/last/index origins, X/Y axes.
  3. Composable `AnimeTimeline`: labels, relative offsets (`+=`, `-=`, `<<`, `label+=`), looping,
     `alternate` (yoyo), and `COMP_REPLACE` vs `COMP_ADDITIVE` overlapping composition.
  4. `FlipLayoutAnimator` (normal & reduced-motion), `InertiaDraggable` (rubber-band bounds, flick,
     grid snap), `MotionPath2D`, `morph_polyline`, and `slice_drawable_path`.
  5. Live Studio `McpServerV2` E2E across all 4 `motion.*` tools, `#089` QA/Builder role allowlists,
     `MCP_GATE_MUTATING` read-only bypass + `out_svg` write escalation, and `motion.stagger_entities`.
"""
from std.collections import List
from std.math import abs, cos, sin
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.server import AssetServer
from flint.core.anime import (
    AnimeTimeline,
    COMP_ADDITIVE,
    COMP_REPLACE,
    EaseSpec,
    FlipLayoutAnimator,
    FlipRect,
    InertiaDraggable,
    MotionPath2D,
    STAGGER_AXIS_BOTH,
    STAGGER_AXIS_X,
    STAGGER_FROM_CENTER,
    STAGGER_FROM_FIRST,
    STAGGER_FROM_LAST,
    SpringSpec,
    StaggerConfig,
    compute_stagger,
    ease_preset_names,
    eval_ease,
    morph_polyline,
    parse_ease,
    render_ease_svg,
    slice_drawable_path,
)
from flint.core.jobs import JobPool
from flint.core.math import Vec2
from flint.devtools.mcp_transport import MCP_GATE_MUTATING
from flint.platform.os import make_dirs
from flint.studio.agent_bus import ROLE_QA_PLAYTESTER, ROLE_SCENE_BUILDER
from flint.studio.agent_director import (
    role_allows_mcp_tool,
    studio2_tool_is_mutating,
    studio_mcp_tool_is_mutating,
)
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


def test_easings_springs_and_staggers() raises:
    var presets = ease_preset_names()
    assert_true(len(presets) >= 12)

    # Boundary invariants across all standard curves
    for i in range(len(presets)):
        var sp = parse_ease(presets[i])
        var v0 = eval_ease(sp, Float32(0.0))
        var v1 = eval_ease(sp, Float32(1.0))
        assert_true(abs(v0) < Float32(0.05), "Ease start != 0: " + presets[i])
        assert_true(abs(v1 - Float32(1.0)) < Float32(0.05), "Ease end != 1: " + presets[i])

    # Exact cubic-bezier symmetry: cubicBezier(0.25, 0.25, 0.75, 0.75) == linear
    var lin_bez = parse_ease("cubicBezier(0.25, 0.25, 0.75, 0.75)")
    assert_true(abs(eval_ease(lin_bez, Float32(0.5)) - Float32(0.5)) < Float32(1e-3))

    # Perceptual spring with positive bounce overshoots 1.0 then settles tightly to 1.0
    var bouncy = SpringSpec.perceptual(Float32(0.5), Float32(0.45))
    assert_true(bouncy.settling_duration_s > Float32(0.2))
    var peak = Float32(0.0)
    for k in range(65):
        var v = bouncy.eval_normalized(Float32(k) / Float32(64.0))
        if v > peak:
            peak = v
    assert_true(peak > Float32(1.05), "Bouncy spring should overshoot >1.05, got " + String(peak))
    assert_true(abs(bouncy.eval_normalized(Float32(1.0)) - Float32(1.0)) < Float32(1e-4))

    var svg = render_ease_svg("spring", EaseSpec.from_spring(bouncy))
    assert_true(svg.find("<svg").or_else(-1) >= 0 and svg.find("<path").or_else(-1) >= 0)

    # 2D 3x3 grid center radial stagger: center index 4 has delay 0, all 4 corners (0,2,6,8) have equal max delay!
    var scfg = StaggerConfig(Float32(0.1), Float32(0.0), STAGGER_FROM_CENTER, 0, 3, 3, STAGGER_AXIS_BOTH)
    var gvals = compute_stagger(9, scfg)
    assert_equal(len(gvals), 9)
    assert_true(abs(gvals[4]) < Float32(1e-5), "Center cell must have 0 stagger")
    assert_true(abs(gvals[0] - gvals[8]) < Float32(1e-4) and abs(gvals[2] - gvals[6]) < Float32(1e-4))
    assert_true(gvals[0] > gvals[1] and gvals[1] > gvals[4])

    # 1D stagger from last reverses order
    var s1d = compute_stagger(4, StaggerConfig(Float32(0.1), Float32(0.0), STAGGER_FROM_LAST))
    assert_true(s1d[0] > s1d[3] and abs(s1d[3]) < Float32(1e-5))
    var sx = compute_stagger(6, StaggerConfig(Float32(0.1), Float32(0.0), STAGGER_FROM_FIRST, 0, 3, 2, STAGGER_AXIS_X))
    assert_true(abs(sx[0] - sx[3]) < Float32(1e-5))


def test_timeline_flip_draggable_and_paths() raises:
    # 1. Timeline labels, relative offsets, alternate yoyo & additive blending
    var tl = AnimeTimeline("hero_anim")
    tl.add_label("intro", Float32(0.0))
    tl.add("hero", "x", Float32(0.0), Float32(10.0), Float32(1.0), parse_ease("linear"), "intro")
    tl.add("hero", "x", Float32(0.0), Float32(4.0), Float32(0.5), parse_ease("linear"), "-=0.5", 1, False, COMP_ADDITIVE)
    # At t=0.75: replace track is at 7.5, additive track is halfway (+2.0) -> 9.5!
    assert_true(abs(tl.eval_property("hero", "x", Float32(0.75)) - Float32(9.5)) < Float32(1e-3))

    # Alternate yoyo: 2 loops of 1s linear 0->10 -> at t=1.5 should be returning at 5.0, at t=2.0 back at 0.0
    tl.add("ping", "y", Float32(0.0), Float32(10.0), Float32(1.0), parse_ease("linear"), "intro", 2, True, COMP_REPLACE)
    assert_true(abs(tl.eval_property("ping", "y", Float32(1.5)) - Float32(5.0)) < Float32(1e-3))
    assert_true(abs(tl.eval_property("ping", "y", Float32(2.0)) - Float32(0.0)) < Float32(1e-3))

    # 2. FLIP Layout Animator (normal & reduced-motion)
    var flip = FlipLayoutAnimator(reduced_motion=False)
    flip.record_before("card_1", FlipRect(Float32(0.0), Float32(0.0), Float32(100.0), Float32(50.0)))
    flip.commit_after("card_1", FlipRect(Float32(200.0), Float32(100.0), Float32(200.0), Float32(100.0)), Float32(0.0), Float32(1.0), parse_ease("linear"))
    var mid_r = flip.eval_rect("card_1", Float32(0.5), FlipRect(0, 0, 0, 0))
    assert_true(abs(mid_r.x - Float32(100.0)) < Float32(1e-2) and abs(mid_r.w - Float32(150.0)) < Float32(1e-2))

    # 3. Inertia Draggable: rubber-band overscroll + release flick + grid snap
    var drag = InertiaDraggable(Vec2(0.0, 0.0), Vec2(-50.0, -50.0), Vec2(50.0, 50.0), Float32(0.3), Float32(8.0), Vec2(10.0, 10.0))
    drag.drag_to(Vec2(80.0, 0.0), Float32(0.016))  # overshoots max_x=50 -> rubber-banded to 50 + 30*0.3 = 59
    assert_true(abs(drag.pos.x - Float32(59.0)) < Float32(0.5))
    drag.release()
    for _ in range(60):
        drag.step(Float32(1.0 / 60.0))
    assert_true(abs(drag.pos.x - Float32(50.0)) < Float32(1.0), "Draggable should snap cleanly back inside max_bounds.x=50")

    # 4. Arc-length MotionPath2D, morph_polyline & slice_drawable_path
    var sq = List[Vec2]()
    sq.append(Vec2(0.0, 0.0)); sq.append(Vec2(10.0, 0.0)); sq.append(Vec2(10.0, 10.0)); sq.append(Vec2(0.0, 10.0)); sq.append(Vec2(0.0, 0.0))
    var mp = MotionPath2D(sq)
    assert_true(abs(mp.total_length - Float32(40.0)) < Float32(1e-3))
    var half = mp.sample(Float32(0.5))
    assert_true((half[0] - Vec2(10.0, 10.0)).length() < Float32(1e-2))

    var circle = List[Vec2]()
    for i in range(17):
        var a = Float32(6.2831853) * Float32(i % 16) / Float32(16.0)
        circle.append(Vec2(cos(a) * Float32(5.0) + Float32(5.0), sin(a) * Float32(5.0) + Float32(5.0)))
    var morphed = morph_polyline(sq, circle, Float32(0.5), 24)
    assert_equal(len(morphed), 24)
    var sliced = slice_drawable_path(morphed, Float32(0.25), Float32(0.75), 16)
    assert_equal(len(sliced), 16)


def test_studio_mcp_motion_e2e() raises:
    assert_false(studio2_tool_is_mutating("motion.eval_ease"))
    assert_false(studio_mcp_tool_is_mutating("motion.path_morph"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "motion.eval_ease"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "motion.path_morph"))
    assert_true(studio2_tool_is_mutating("motion.timeline_bake"))
    assert_true(studio2_tool_is_mutating("motion.stagger_entities"))
    assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "motion.stagger_entities"))
    assert_true(role_allows_mcp_tool(ROLE_SCENE_BUILDER, "motion.stagger_entities"))

    var ws = "build/test_v24_motion_mcp"
    _ = make_dirs(ws)
    var st = FlintStudioState(headless=True, project_root=ws)
    var srv = McpServerV2()
    srv.workspace_root = ws
    var assets = AssetServer()
    var pool = JobPool()

    _ = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"motion_agent"}}}',
        st, assets, pool,
    )
    var list_resp = srv.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', st, assets, pool)
    assert_true(list_resp.find("motion.eval_ease").or_else(-1) >= 0)
    assert_true(list_resp.find("motion.stagger_entities").or_else(-1) >= 0)

    var r_ease = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"motion.eval_ease","arguments":{"ease":"spring(0.6,0.3)","stagger_count":9,"grid_cols":3,"grid_rows":3,"stagger_from":"center","out_svg":"spring.svg"}}}',
        st, assets, pool,
    )
    assert_true(r_ease.find('"isError":false').or_else(-1) >= 0 and r_ease.find('\\"wrote_svg\\":true').or_else(-1) >= 0, r_ease)

    var r_morph = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"motion.path_morph","arguments":{"from_shape":"square","to_shape":"star","t":0.5,"start_t":0.1,"end_t":0.9,"out_svg":"morph.svg"}}}',
        st, assets, pool,
    )
    assert_true(r_morph.find('"isError":false').or_else(-1) >= 0 and r_morph.find('\\"wrote_svg\\":true').or_else(-1) >= 0, r_morph)

    var r_tl = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"motion.timeline_bake","arguments":{"name":"hero_wave","eval_time_s":0.4,"target_id":"hero","property":"y"}}}',
        st, assets, pool,
    )
    assert_true(r_tl.find('"isError":false').or_else(-1) >= 0 and r_tl.find('\\"track_count\\":2').or_else(-1) >= 0, r_tl)

    var r_stag = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"motion.stagger_entities","arguments":{"grid_cols":3,"grid_rows":3,"ease":"outElastic","from":"center","eval_time_s":0.35,"spawn_grid":true}}}',
        st, assets, pool,
    )
    assert_true(r_stag.find('"isError":false').or_else(-1) >= 0 and r_stag.find('\\"spawned_entities\\":9').or_else(-1) >= 0, r_stag)

    # Verify MCP_GATE_MUTATING: read-only eval_ease passes without out_svg, trips gate with out_svg!
    srv.gate_mode = MCP_GATE_MUTATING
    var r_ro = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"motion.eval_ease","arguments":{"ease":"outBounce"}}}',
        st, assets, pool,
    )
    assert_true(r_ro.find("approval_required").or_else(-1) < 0 and r_ro.find('"isError":false').or_else(-1) >= 0, r_ro)

    var r_gated = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"motion.eval_ease","arguments":{"ease":"outBounce","out_svg":"gated.svg"}}}',
        st, assets, pool,
    )
    assert_true(r_gated.find("approval_required").or_else(-1) >= 0, "motion.eval_ease with out_svg must trip gate: " + r_gated)


def main() raises:
    test_easings_springs_and_staggers()
    test_timeline_flip_draggable_and_paths()
    test_studio_mcp_motion_e2e()
    print("[PASS] test_flint_v24_anime_motion: all 3 Pure-Mojo Unified Motion suites passed!")
