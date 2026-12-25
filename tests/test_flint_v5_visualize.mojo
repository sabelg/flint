"""Flint Engine v5 Interactive CAD Cutaway & Explainer Verification Suite (`test_flint_v5_visualize.mojo`).

Verifies all 5 capabilities adapted from Aaryan1524/Visualize (MIT License):
  1. All 11 parametric mechanical CAD primitives (`cad_kit`) + hard crease edge extraction + Color Lock
  2. Deterministic Engine A / Engine C topic router + Dim & Illuminate focus shading
  3. Automated Explainer QA Gate (`explainer_qa`) across all 3 built-in decks (`turbofan`, `v6_engine`,
     `flint_pipeline`) plus negative tests rejecting Color Lock violations and dangling focus IDs
  4. Zero-dependency standalone offline HTML5 exporter (`explainer_html`) for both Engine A & Engine C
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.glb_writer import write_native_glb
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec3
from flint.procedural.brep import BRepSolid, brep_box, brep_cylinder, brep_to_mesh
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
from flint.platform.os import read_bytes, remove_file, write_bytes
from flint.studio.exploded_view import (
    ExplodedRenderConfig,
    brep_to_exploded_assembly,
    build_electric_motor_assembly,
    exploded_assembly_to_deck,
    export_exploded_view_html,
    flscn_scene_to_exploded_assembly,
    render_exploded_view,
    scene_or_glb_to_explainer_deck,
)
from flint.studio.explainer import (
    EXPLAINER_ENGINE_CAD_3D,
    EXPLAINER_ENGINE_TACTILE_2D,
    SimExpr,
    SimModelGraph,
    evaluate_explainer_sim,
    explainer_preset_by_name,
    explainer_preset_names,
    resolve_deck_sim_graph,
    resolve_dim_and_illuminate,
    route_explainer_topic,
)
from flint.studio.explainer_html import export_explainer_html
from flint.studio.explainer_qa import run_explainer_qa
from flint.studio.interaction_export import (
    export_assembly_explainer,
    export_brep_explainer,
    export_explainer_bundle,
    export_glb_explainer,
    export_scene_explainer,
)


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
    assert_true(html_a.find("http://").or_else(-1) < 0 and html_a.find("https://").or_else(-1) < 0)
    assert_true(html_a.find("window.__studio").or_else(-1) >= 0)
    assert_true(html_a.find("simModel").or_else(-1) >= 0)
    assert_true(html_a.find("#version 300 es").or_else(-1) >= 0)
    assert_true(html_a.byte_length() > 40000)

    var html_c = export_explainer_html(explainer_preset_by_name("flint_pipeline"))
    assert_true(html_c.startswith("<!DOCTYPE html>"))
    assert_true(html_c.find("http://").or_else(-1) < 0 and html_c.find("https://").or_else(-1) < 0)
    assert_true(html_c.find("DECK.engine==='C'").or_else(-1) >= 0)
    assert_true(html_c.find("Flint Engine v5 Parallel ECS").or_else(-1) >= 0)


def test_sim_expr_ast_live_kinematics_and_3d_exploded_view() raises:
    # 1. Verify SimExpr AST dual Mojo evaluation and JS compilation
    var e = SimExpr()
    var p0 = e.param(0)
    var c2 = e.const_f(Float32(2.5))
    var prod = e.mul(p0, c2)
    var c1 = e.const_f(Float32(10.0))
    _ = e.add(prod, c1)
    var params = List[Float32]()
    params.append(Float32(4.0))
    var empty_vars = List[Float32]()
    var val = e.eval(params, empty_vars)
    assert_true(val > Float32(19.99) and val < Float32(20.01))
    var js = e.compile_js(List[String]())
    assert_true(js.find("p[0]").or_else(-1) >= 0 and js.find("2.5").or_else(-1) >= 0 and js.find("10").or_else(-1) >= 0)

    # 2. Verify all 3 decks use SimModelGraph (zero hand-coded JS if(DECK.id===...) branches)
    var tf = explainer_preset_by_name("turbofan")
    var sg = resolve_deck_sim_graph(tf)
    assert_true(not sg.is_empty())
    assert_true(len(tf.kinematics) >= 3)
    var html_tf = export_explainer_html(tf)
    assert_true(html_tf.find("uPartModel").or_else(-1) >= 0)
    assert_true(html_tf.find("uExplodeOffset").or_else(-1) >= 0)
    assert_true(html_tf.find("uExplodeFactor").or_else(-1) >= 0)
    assert_true(html_tf.find("uSectionPlane").or_else(-1) >= 0)
    assert_true(html_tf.find("uSectionEnabled").or_else(-1) >= 0)
    assert_true(html_tf.find("KIN_EVAL").or_else(-1) >= 0)
    assert_true(html_tf.find("DECK.id==='turbofan'").or_else(-1) < 0, "simModel must be compiled from SimExpr AST, not duplicated JS branches")

    # 3. Verify exploded_assembly_to_deck + export_exploded_view_html emit live WebGL2 3D (no 2D <svg> rects)
    var motor = build_electric_motor_assembly()
    var deck = exploded_assembly_to_deck(motor)
    assert_equal(len(deck.parts), len(motor.parts))
    assert_true(len(deck.kinematics) >= 1)
    var html_exp = export_exploded_view_html(motor)
    assert_true(html_exp.find("#version 300 es").or_else(-1) >= 0)
    assert_true(html_exp.find("uExplodeOffset").or_else(-1) >= 0)
    assert_true(html_exp.find("uSectionPlane").or_else(-1) >= 0)
    assert_true(html_exp.find("<svg").or_else(-1) < 0, "export_exploded_view_html must render WebGL2 3D, not 2D <svg> rectangles")

    # 4. Verify interaction_export bundle helpers
    var out_html1 = "build/test_vis_bundle_tf.html"
    var bytes1 = export_explainer_bundle(out_html1, tf)
    assert_true(bytes1 > 40000)
    var out_html2 = "build/test_vis_bundle_motor.html"
    var bytes2 = export_assembly_explainer(out_html2, motor)
    assert_true(bytes2 > 10000)
    _ = remove_file(out_html1)
    _ = remove_file(out_html2)


def test_v7_scene_glb_brep_importer_callouts_and_multiaxis_cut() raises:
    # 1. Exact CAD B-Rep solids -> brep_to_exploded_assembly() with centroid-derived offsets
    var solids = List[BRepSolid]()
    solids.append(brep_box(Float32(2.4), Float32(1.4), Float32(1.4), Vec3(0.0, 0.0, 0.0), "Outer_Housing"))
    solids.append(brep_cylinder(Float32(0.45), Float32(1.8), 16, Vec3(0.0, 0.0, 0.0), "Core_Rotor"))
    solids.append(brep_box(Float32(0.4), Float32(1.1), Float32(1.1), Vec3(1.5, 0.0, 0.0), "End_Cap_Front"))
    solids.append(brep_box(Float32(0.4), Float32(1.1), Float32(1.1), Vec3(-1.5, 0.0, 0.0), "End_Cap_Rear"))

    var brep_asm = brep_to_exploded_assembly("BRep Actuator", solids)
    assert_equal(len(brep_asm.parts), 4)
    var has_nonzero_explode = False
    for i in range(len(brep_asm.parts)):
        var o = brep_asm.parts[i].explode_offset
        if o.x * o.x + o.y * o.y + o.z * o.z > Float32(0.01):
            has_nonzero_explode = True
    assert_true(has_nonzero_explode, "brep_to_exploded_assembly must compute non-zero explode vectors")

    var out_brep_html = "build/test_v7_brep_explainer.html"
    var brep_bytes = export_brep_explainer(out_brep_html, "BRep Actuator", solids)
    assert_true(brep_bytes > 10000, "export_brep_explainer must emit full HTML5 WebGL2 explainer")
    var brep_html = String(unsafe_from_utf8=read_bytes(out_brep_html))
    assert_true(brep_html.find("#version 300 es").or_else(-1) >= 0)
    assert_true(brep_html.find("callout-cv").or_else(-1) >= 0, "must include Canvas2D leader-line callout overlay")
    assert_true(brep_html.find("solveNonOverlappingCallouts").or_else(-1) >= 0)
    assert_true(brep_html.find("ctl-cut-axis").or_else(-1) >= 0, "must include X/Y/Z multi-axis section plane selector")
    assert_true(brep_html.find("<svg").or_else(-1) < 0, "3D explainer HTML must remain SVG-free")
    _ = remove_file(out_brep_html)

    # 2. Arbitrary multi-mesh Studio scene -> scene_or_glb_to_explainer_deck(meshes)
    var scene_meshes = List[NativeMesh]()
    var scene_names = List[String]()
    for i in range(len(solids)):
        scene_meshes.append(brep_to_mesh(solids[i]))
        scene_names.append(solids[i].name)
    var scene_deck = scene_or_glb_to_explainer_deck("Studio Actuator Scene", scene_meshes, scene_names, axial_mode=True)
    assert_equal(len(scene_deck.parts), 4)
    assert_true(len(scene_deck.steps) >= 2)
    var out_scene_html = "build/test_v7_scene_explainer.html"
    var scene_bytes = export_scene_explainer(out_scene_html, "Studio Actuator Scene", scene_meshes, scene_names)
    assert_true(scene_bytes > 10000)
    _ = remove_file(out_scene_html)

    # 3. Real GLB file round-trip -> write_native_glb -> scene_or_glb_to_explainer_deck(glb_path) -> export_glb_explainer
    var model = NativeModel()
    for i in range(len(scene_meshes)):
        var m = scene_meshes[i].copy()
        m.name = scene_names[i]
        model.meshes.append(m^)
    var tmp_glb = "build/test_v7_actuator.glb"
    assert_true(write_native_glb(tmp_glb, model), "write_native_glb must succeed")
    var glb_deck = scene_or_glb_to_explainer_deck(tmp_glb, "Imported GLB Actuator")
    assert_equal(len(glb_deck.parts), 4)
    var out_glb_html = "build/test_v7_glb_explainer.html"
    var glb_bytes = export_glb_explainer(out_glb_html, tmp_glb, "Imported GLB Actuator")
    assert_true(glb_bytes > 10000)
    var glb_html = String(unsafe_from_utf8=read_bytes(out_glb_html))
    assert_true(glb_html.find("Imported GLB Actuator").or_else(-1) >= 0)
    assert_true(glb_html.find("uExplodeOffset").or_else(-1) >= 0)
    assert_true(glb_html.find("renderCalloutOverlay").or_else(-1) >= 0)
    # 4. v9: Verify two-pass WebGL2 stencil cross-section caps (no hollow discard shells)
    assert_true(glb_html.find("stencil:true").or_else(-1) >= 0, "WebGL2 context must request stencil:true")
    assert_true(glb_html.find("STENCIL_TEST").or_else(-1) >= 0 and glb_html.find("INCR_WRAP").or_else(-1) >= 0 and glb_html.find("DECR_WRAP").or_else(-1) >= 0, "Explainer HTML must render two-pass stencil cross-section caps")
    assert_true(glb_html.find("updateSectionCapQuad").or_else(-1) >= 0)
    # 5. v9: Verify geometry-derived BOM metrics (no hardcoded drive_rpm/load_torque motor metrics)
    assert_true(glb_html.find("drive_rpm").or_else(-1) < 0 and glb_html.find("load_torque").or_else(-1) < 0, "Imported assemblies must not emit hardcoded motor metrics")
    var glb_sim = evaluate_explainer_sim(glb_deck, glb_deck.default_params())
    var saw_parts = False
    var saw_vol = False
    var saw_area = False
    var saw_aabb = False
    for mi in range(len(glb_sim.telemetry)):
        var tid = glb_sim.telemetry[mi].id
        if tid == "part_count" and glb_sim.telemetry[mi].numeric_value > Float32(3.5):
            saw_parts = True
        elif tid == "bom_volume" and glb_sim.telemetry[mi].numeric_value > Float32(0.0):
            saw_vol = True
        elif tid == "bom_area" and glb_sim.telemetry[mi].numeric_value > Float32(0.0):
            saw_area = True
        elif tid == "aabb_width" and glb_sim.telemetry[mi].numeric_value > Float32(0.0):
            saw_aabb = True
    assert_true(saw_parts and saw_vol and saw_area and saw_aabb, "Geometry BOM telemetry must expose part_count, aabb_width, bom_volume, and bom_area")
    var glb_qa = run_explainer_qa(glb_deck)
    assert_true(glb_qa.passed, "Imported GLB explainer deck must pass automated run_explainer_qa gate")
    # 6. v10: Verify dynamic geometry-derived section bounds (no hardcoded min='-1.5' max='1.5')
    assert_true(glb_html.find('"sectionBounds":').or_else(-1) >= 0, "Explainer HTML must emit geometry-derived sectionBounds")
    assert_true(glb_html.find("syncSectionBounds").or_else(-1) >= 0, "Explainer HTML must dynamically sync slider bounds on axis switch")
    assert_true(glb_html.find("min='-1.5' max='1.5'").or_else(-1) < 0, "Explainer HTML must not hardcode [-1.5, 1.5] section slider bounds")
    _ = remove_file(tmp_glb)
    _ = remove_file(out_glb_html)


def test_v12g_exploded_bitmap_font_and_flscn_rotation() raises:
    # 1. #105: CPU render_exploded_view stamps real 5x7 glyph strokes inside callout badges
    var motor = build_electric_motor_assembly()
    var cfg = ExplodedRenderConfig(
        480, 320, Float32(0.8), Float32(0.25), Float32(999.0), Float32(28.0), Float32(-18.0), True
    )
    var rendered = render_exploded_view(motor, cfg)
    var pixels = rendered[0].copy()
    var callouts = rendered[1].copy()
    assert_true(len(callouts) >= 2, "must emit callout badges")
    # Check inside callout[0]'s text region (right of the colored swatch) for dark text ink pixels
    var c0 = callouts[0].copy()
    var ink_px = 0
    for py in range(max(0, c0.label_y + 2), min(cfg.height, c0.label_y + c0.label_h - 2)):
        for px in range(max(0, c0.label_x + 12), min(cfg.width, c0.label_x + c0.label_w - 2)):
            var argb = pixels[py * cfg.width + px]
            var r = Int((argb >> 16) & 255)
            var g = Int((argb >> 8) & 255)
            var b = Int(argb & 255)
            if r < 90 and g < 90 and b < 90:
                ink_px += 1
    assert_true(ink_px >= 12, "callout badge must contain stamped 5x7 glyph text ink pixels")

    # 2. #105: flscn_scene_to_exploded_assembly must apply entity rotation quaternion (90 deg around Z)
    var flscn_path = "build/test_v12g_rot.flscn"
    var rot_json = (
        '{"entities":['
        + '{"name":"BarNoRot","position":[0,0,0],"rotation":[0,0,0,1],"scale":[4,1,1]},'
        + '{"name":"BarRotZ90","position":[0,0,0],"rotation":[0,0,0.70710678,0.70710678],"scale":[4,1,1]}'
        + "]}"
    )
    var rb = List[UInt8](rot_json.as_bytes())
    assert_true(write_bytes(flscn_path, rb))
    var asm = flscn_scene_to_exploded_assembly(flscn_path, "RotTest")
    _ = remove_file(flscn_path)
    assert_equal(len(asm.parts), 2)
    # BarNoRot has extent along X (~4) and Y (~1); BarRotZ90 has extent along X (~1) and Y (~4)!
    var p0 = asm.parts[0].mesh.copy()
    var p1 = asm.parts[1].mesh.copy()
    var p0_min_x = Float32(1.0e9)
    var p0_max_x = Float32(-1.0e9)
    var p0_min_y = Float32(1.0e9)
    var p0_max_y = Float32(-1.0e9)
    for i in range(0, len(p0.positions), 3):
        p0_min_x = min(p0_min_x, p0.positions[i])
        p0_max_x = max(p0_max_x, p0.positions[i])
        p0_min_y = min(p0_min_y, p0.positions[i + 1])
        p0_max_y = max(p0_max_y, p0.positions[i + 1])
    var p1_min_x = Float32(1.0e9)
    var p1_max_x = Float32(-1.0e9)
    var p1_min_y = Float32(1.0e9)
    var p1_max_y = Float32(-1.0e9)
    for i in range(0, len(p1.positions), 3):
        p1_min_x = min(p1_min_x, p1.positions[i])
        p1_max_x = max(p1_max_x, p1.positions[i])
        p1_min_y = min(p1_min_y, p1.positions[i + 1])
        p1_max_y = max(p1_max_y, p1.positions[i + 1])
    assert_true((p0_max_x - p0_min_x) > Float32(3.0) and (p0_max_y - p0_min_y) < Float32(1.5))
    assert_true((p1_max_y - p1_min_y) > Float32(3.0) and (p1_max_x - p1_min_x) < Float32(1.5))


def test_v20g_sim_telemetry_xss_escaping() raises:
    """#105: SimModelGraph.compile_js_function must escape id/label/unit via script_safe_json(json_quote(...))."""
    var g = SimModelGraph()
    var expr = SimExpr()
    _ = expr.const_f(Float32(42.0))
    g.add_metric(
        "rpm'</script><script>alert(1)</script>",
        "Peak \"Temp\" & 'Thrust'\n</script>",
        "°C'\\<!--",
        "accent_orange",
        expr^,
    )
    var js = g.compile_js_function()
    assert_true(js.find("</script>").or_else(-1) < 0, "#105: compile_js_function must never emit raw </script>")
    assert_true(js.find("<script>").or_else(-1) < 0, "#105: compile_js_function must never emit raw <script>")
    assert_true(js.find("<!--").or_else(-1) < 0, "#105: compile_js_function must never emit raw <!--")
    assert_true(js.find("\\u003c/script\\u003e").or_else(-1) >= 0, "#105: must escape </script> as \\u003c/script\\u003e: " + js)
    assert_true(js.find("\\u0026").or_else(-1) >= 0, "#105: must escape & as \\u0026: " + js)
    assert_true(js.find('id:"').or_else(-1) >= 0 and js.find('label:"').or_else(-1) >= 0 and js.find('unit:"').or_else(-1) >= 0)

    # Full HTML5 export with adversarial SimTelemetryRule strings must remain XSS-safe
    var deck = explainer_preset_by_name("turbofan")
    deck.sim_graph = g^
    var html = export_explainer_html(deck)
    assert_true(html.byte_length() > 5000)
    assert_true(html.find("alert(1)</script>").or_else(-1) < 0, "#105: exported HTML must not contain raw injected </script>")
    assert_true(html.find("\\u003c/script\\u003e").or_else(-1) >= 0)


def main() raises:
    test_cad_kit_primitives_color_lock_and_hard_edges()
    print("  [PASS] test_cad_kit_primitives_color_lock_and_hard_edges")
    test_topic_router_and_dim_illuminate()
    print("  [PASS] test_topic_router_and_dim_illuminate")
    test_all_3_decks_pass_qa_and_reject_violations()
    print("  [PASS] test_all_3_decks_pass_qa_and_reject_violations")
    test_offline_html5_export_engine_a_and_c()
    print("  [PASS] test_offline_html5_export_engine_a_and_c")
    test_sim_expr_ast_live_kinematics_and_3d_exploded_view()
    print("  [PASS] test_sim_expr_ast_live_kinematics_and_3d_exploded_view")
    test_v7_scene_glb_brep_importer_callouts_and_multiaxis_cut()
    print("  [PASS] test_v7_scene_glb_brep_importer_callouts_and_multiaxis_cut")
    test_v12g_exploded_bitmap_font_and_flscn_rotation()
    print("  [PASS] test_v12g_exploded_bitmap_font_and_flscn_rotation")
    test_v20g_sim_telemetry_xss_escaping()
    print("  [PASS] test_v20g_sim_telemetry_xss_escaping")
    print("ALL 8 VISUALIZE CAD & EXPLAINER TESTS PASSED")
