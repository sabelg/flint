"""Flint Engine v5 Interactive CAD Cutaway & Explainer Verification Suite (`test_flint_v5_visualize.mojo`).

Verifies all 5 capabilities adapted from Aaryan1524/Visualize (MIT License):
  1. All 11 parametric mechanical CAD primitives (`cad_kit`) + hard crease edge extraction + Color Lock
  2. Deterministic Engine A / Engine C topic router + Dim & Illuminate focus shading
  3. Automated Explainer QA Gate (`explainer_qa`) across all 3 built-in decks (`turbofan`, `v6_engine`,
     `flint_pipeline`) plus negative tests rejecting Color Lock violations and dangling focus IDs
  4. Zero-dependency standalone offline HTML5 exporter (`explainer_html`) for both Engine A & Engine C
"""
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Vec3
from flint.procedural.cad_kit import (
    cad_base_mount,
    cad_blade_ring,
    cad_box_plate,
    cad_combustor_ring,
    cad_cutaway_cylinder,
    cad_flow_ribbon,
    cad_helical_spring,
    cad_is_accent_token,
    cad_is_structural_token,
    cad_pipe_elbow,
    cad_piston_plunger,
    cad_shaft,
    cad_spur_gear,
    cad_token_rgb,
)
from flint.studio.explainer import (
    EXPLAINER_ENGINE_CAD_3D,
    EXPLAINER_ENGINE_TACTILE_2D,
    evaluate_explainer_sim,
    explainer_preset_by_name,
    explainer_preset_names,
    resolve_dim_and_illuminate,
    route_explainer_topic,
)
from flint.studio.explainer_html import export_explainer_html
from flint.studio.explainer_qa import run_explainer_qa


def test_cad_kit_primitives_color_lock_and_hard_edges() raises:
    assert_true(cad_is_structural_token("clayLight"))
    assert_true(cad_is_structural_token("graphite"))
    assert_false(cad_is_structural_token("orange"))
    assert_true(cad_is_accent_token("orange"))
    assert_true(cad_is_accent_token("cobalt"))
    assert_false(cad_is_accent_token("clayMid"))
    assert_true(cad_token_rgb("clayLight", False).x > cad_token_rgb("clayLight", True).x)

    var p1 = cad_cutaway_cylinder("c1", "Cyl", Float32(0.8), Float32(0.7), Float32(1.5))
    var p2 = cad_blade_ring("b1", "Fan", Float32(0.2), Float32(0.7))
    var p3 = cad_combustor_ring("cm1", "Comb", Float32(0.2), Float32(0.35), Float32(0.4))
    var p4 = cad_shaft("s1", "Shaft", Float32(0.1), Float32(1.8))
    var p5 = cad_pipe_elbow("e1", "Pipe", Float32(0.08), Float32(0.35))
    var p6 = cad_helical_spring("sp1", "Spring", Float32(0.15), Float32(0.025), Float32(0.7))
    var p7 = cad_spur_gear("g1", "Gear", Float32(0.4), Float32(0.12))
    var p8 = cad_piston_plunger("pi1", "Piston", Float32(0.2), Float32(0.22), Float32(0.5))
    var p9 = cad_flow_ribbon("f1", "Flow", Vec3(-1.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0))
    var p10 = cad_box_plate("bx1", "Box", Vec3(0.5, 0.3, 0.4))
    var p11 = cad_base_mount("bm1", "Base", Float32(2.0), Float32(0.1), Float32(1.0))

    assert_true(len(p1.mesh.indices) >= 30 and len(p1.edges) > 10)
    assert_true(len(p2.mesh.indices) >= 30 and len(p2.edges) > 10)
    assert_true(len(p3.mesh.indices) >= 30 and len(p3.edges) > 10)
    assert_true(len(p4.mesh.indices) >= 30 and len(p4.edges) > 10)
    assert_true(len(p5.mesh.indices) >= 30 and len(p5.edges) > 10)
    assert_true(len(p6.mesh.indices) >= 30 and len(p6.edges) > 10)
    assert_true(len(p7.mesh.indices) >= 30 and len(p7.edges) > 10)
    assert_true(len(p8.mesh.indices) >= 30 and len(p8.edges) > 10)
    assert_true(len(p9.mesh.indices) >= 30 and len(p9.edges) > 4)
    assert_true(len(p10.mesh.indices) == 36 and len(p10.edges) == 12)
    assert_true(len(p11.mesh.indices) == 36 and len(p11.edges) == 12)


def test_topic_router_and_dim_illuminate() raises:
    var r_cad = route_explainer_topic("explain how a turbofan jet engine works")
    assert_equal(r_cad[0], EXPLAINER_ENGINE_CAD_3D)
    assert_true(r_cad[1] > Float32(0.75))

    var r_tac = route_explainer_topic("explain how an LRU cache and VisBuffer ECS pipeline work")
    assert_equal(r_tac[0], EXPLAINER_ENGINE_TACTILE_2D)
    assert_true(r_tac[1] > Float32(0.75))

    var tf = explainer_preset_by_name("turbofan")
    var styles = resolve_dim_and_illuminate(tf, 0, False)
    assert_equal(len(styles), len(tf.parts))
    var n_focused = 0
    var n_dimmed = 0
    for i in range(len(styles)):
        if styles[i].focused:
            n_focused += 1
            assert_true(styles[i].opacity > Float32(0.95))
        else:
            n_dimmed += 1
            assert_true(styles[i].opacity < Float32(0.35))
    assert_equal(n_focused, 2)
    assert_true(n_dimmed >= 6)


def test_all_3_decks_pass_qa_and_reject_violations() raises:
    var names = explainer_preset_names()
    assert_equal(len(names), 3)
    for i in range(len(names)):
        var d = explainer_preset_by_name(names[i])
        var rep = run_explainer_qa(d)
        assert_true(rep.passed)
        assert_true(rep.color_lock_ok)
        assert_true(rep.focus_ids_ok)
        assert_true(rep.sim_finite_ok)
        assert_true(rep.variant_separation_ok)
        assert_true(rep.max_variant_rel_diff > Float32(0.05))
        assert_true(rep.challenge_solvable)
        assert_true(rep.layout_non_overlap_ok)
        # Verify single-source SimModel produces live telemetry
        var sim = evaluate_explainer_sim(d, d.default_params())
        assert_true(len(sim.telemetry) >= 4)

    # Negative QA test: break Color Lock & add a dangling focus ID
    var bad = explainer_preset_by_name("turbofan")
    bad.parts[0].color_token = "orange"  # Structural nacelle violates monochrome clay lock!
    bad.steps[0].focus_part_ids.append("nonexistent_part_id")
    var bad_rep = run_explainer_qa(bad)
    assert_false(bad_rep.passed)
    assert_false(bad_rep.color_lock_ok)
    assert_false(bad_rep.focus_ids_ok)


def test_offline_html5_export_engine_a_and_c() raises:
    var html_a = export_explainer_html(explainer_preset_by_name("turbofan"))
    assert_true(html_a.startswith("<!DOCTYPE html>"))
    assert_true(html_a.find("http://") < 0 and html_a.find("https://") < 0)
    assert_true(html_a.find("window.__studio") >= 0)
    assert_true(html_a.find("simModel") >= 0)
    assert_true(html_a.find("#version 300 es") >= 0)
    assert_true(html_a.byte_length() > 40000)

    var html_c = export_explainer_html(explainer_preset_by_name("flint_pipeline"))
    assert_true(html_c.startswith("<!DOCTYPE html>"))
    assert_true(html_c.find("http://") < 0 and html_c.find("https://") < 0)
    assert_true(html_c.find("DECK.engine==='C'") >= 0)
    assert_true(html_c.find("Flint Engine v5 Parallel ECS") >= 0)


def main() raises:
    test_cad_kit_primitives_color_lock_and_hard_edges()
    print("  [PASS] test_cad_kit_primitives_color_lock_and_hard_edges")
    test_topic_router_and_dim_illuminate()
    print("  [PASS] test_topic_router_and_dim_illuminate")
    test_all_3_decks_pass_qa_and_reject_violations()
    print("  [PASS] test_all_3_decks_pass_qa_and_reject_violations")
    test_offline_html5_export_engine_a_and_c()
    print("  [PASS] test_offline_html5_export_engine_a_and_c")
    print("ALL 4 VISUALIZE CAD & EXPLAINER TESTS PASSED")
