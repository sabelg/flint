"""Flint Engine v5 Procedural Graphics Studies Verification Suite (`test_flint_v5_glsl_studies.mojo`).

Verifies all 5 capabilities adapted from gokayfem/glsl-studies (MIT License):
  1. Exact-Jacobian wind deformation, flow field, GLSL/WGSL emitters & 4-channel geometry checks
  2. Analytic SDF sculpting, engraving, chipped coating operators & `contour_sdf` meshing
  3. SDF Lipschitz & sphere-trace stability QA across all 7 built-in sculpted study presets
  4. All 8 exact-periodic microstructure PBR materials (thin-film interference, Damascus steel,
     woven brocade, end-grain oak, pebbled leather, honeycomb, dendritic frost, precious opal)
     with seamless wrap verification (`seam.passed == True`) & Toksvig Specular AA
"""
from std.math import abs, isfinite
from std.testing import assert_equal, assert_true

from flint.core.math import Vec2, Vec3
from flint.procedural.micro_materials import (
    get_extended_pbr_catalog,
    micro_material_ids,
    synthesize_micro_material,
    thinfilm_interference_rgb,
)
from flint.procedural.sdf import SdfDcConfig, contour_sdf
from flint.procedural.sdf_qa import (
    build_sculpt_study_graph,
    run_geometry_check_suite,
    run_sdf_stability_qa,
    sculpt_study_names,
)
from flint.procedural.sdf_sculpt import (
    ENGRAVE_BALL,
    ENGRAVE_FLAT,
    ENGRAVE_V,
    sculpt_gyroid_infill,
    sculpt_hammered,
    sculpt_knurl,
    sculpt_mudcrack,
    sculpt_panels,
    sculpt_profile_engrave,
    sculpt_scallop_gouge,
    sculpt_strata,
    sculpt_terrace,
    sculpt_weave,
    sculpt_weldbead,
)
from flint.procedural.wind_deform import (
    WindField,
    emit_wind_glsl_es300,
    emit_wind_wgsl,
    wind_advect,
    wind_frame,
    wind_instance_sample,
    wind_padding_radius,
    wind_sample,
    wind_transverse_load,
    wind_velocity,
)


def test_wind_deform_and_geometry_check_suite() raises:
    # 1. Wind response & coherent world velocity field
    var ws = wind_sample(Float32(1.25), Float32(5.0), Float32(0.8))
    assert_true(isfinite(ws.x) and isfinite(ws.y) and isfinite(ws.z))
    var wi = wind_instance_sample(
        Float32(1.25), Float32(5.0), Float32(0.8),
        Vec3(2.0, 0.0, -3.0), Vec3(0.08, 0.0, 0.02), UInt32(42),
    )
    assert_true(isfinite(wi.x) and isfinite(wi.y) and isfinite(wi.z))

    var wf = WindField.default()
    var v0 = wind_velocity(wf, Vec3(1.0, 2.0, 3.0), Float32(2.0))
    assert_true(v0.length() > Float32(0.5))
    var adv = wind_advect(wf, Vec3(1.0, 2.0, 3.0), Float32(2.0), Float32(0.05))
    assert_true((adv - Vec3(1.0, 2.0, 3.0)).length() > Float32(0.05))

    var basis = wind_frame(Vec3(0.0, 1.0, 0.0), Vec3(1.0, 0.0, 0.0))
    assert_true(abs(wind_transverse_load(basis, Vec3(1.0, 0.0, 0.0)) - Float32(1.0)) < Float32(1e-5))
    assert_true(wind_transverse_load(basis, Vec3(0.0, 1.0, 0.0)) < Float32(1e-5))
    assert_true(wind_padding_radius(Float32(0.5), Vec2(Float32(0.3), Float32(0.4))) > Float32(0.49))

    # 2. All 4 channels of common/checks/geometry.glsl
    var geom = run_geometry_check_suite()
    assert_true(geom.passed)
    assert_true(geom.wind_anchor_fixed)
    assert_true(geom.wind_max_inv_error < Float32(2e-6))
    assert_true(geom.wind_normal_max_err < Float32(5e-3))
    assert_true(geom.engrave_pass)
    assert_true(geom.coating_chip_pass)

    # 3. GLSL ES 3.00 & WGSL emitters
    var glsl = emit_wind_glsl_es300()
    var wgsl = emit_wind_wgsl()
    assert_true(glsl.find("windDeformNormal").or_else(-1) >= 0 and glsl.find("windRestPoint").or_else(-1) >= 0)
    assert_true(wgsl.find("fn windDeformNormal").or_else(-1) >= 0 and wgsl.find("fn windRestPoint").or_else(-1) >= 0)


def test_sdf_sculpt_operators_and_dual_contouring() raises:
    var p = Vec3(0.35, 0.22, -0.41)
    var base_d = p.length() - Float32(0.6)
    assert_true(isfinite(sculpt_terrace(base_d, p.y)))
    assert_true(isfinite(sculpt_hammered(base_d, p)))
    assert_true(isfinite(sculpt_knurl(base_d, p)))
    assert_true(isfinite(sculpt_mudcrack(base_d, p)))
    assert_true(isfinite(sculpt_panels(base_d, p)))
    assert_true(isfinite(sculpt_strata(base_d, p)))
    assert_true(isfinite(sculpt_weave(base_d, p)))
    assert_true(isfinite(sculpt_gyroid_infill(base_d, p)))
    assert_true(isfinite(sculpt_scallop_gouge(base_d, p)))
    assert_true(isfinite(sculpt_weldbead(base_d, p, Vec3(-0.5, 0.0, 0.0), Vec3(0.5, 0.0, 0.0))))

    # Profiled engraving: V, Ball, Flat all carve positive clearance inside the groove
    var dv = sculpt_profile_engrave(Float32(-0.02), Float32(0.0), Float32(-0.02), Float32(0.05), ENGRAVE_V)
    var db = sculpt_profile_engrave(Float32(-0.02), Float32(0.0), Float32(-0.02), Float32(0.05), ENGRAVE_BALL, Float32(0.03))
    var df = sculpt_profile_engrave(Float32(-0.02), Float32(0.0), Float32(-0.02), Float32(0.05), ENGRAVE_FLAT, Float32(0.03))
    assert_true(dv > Float32(0.0) and db > Float32(0.0) and df > Float32(0.0))

    # Chipped coating material ID switch inside SdfGraph
    var g_coat = build_sculpt_study_graph("coated_vessel")
    var s_enamel = g_coat.eval_sample(Vec3(-0.70, 0.0, 0.0))
    var s_sub = g_coat.eval_sample(Vec3(0.55, 0.25, 0.35))
    assert_equal(s_enamel.material_id, 0)
    assert_equal(s_sub.material_id, 1)

    # Dual Contouring meshing of a hammered sculpted sphere
    var g_ham = build_sculpt_study_graph("hammered_sphere")
    var cfg = SdfDcConfig.default(Vec3(-1.0, -1.0, -1.0), Vec3(1.0, 1.0, 1.0), 20)
    var mesh = contour_sdf(g_ham, cfg)
    assert_true(len(mesh.positions) > 100)
    assert_true(len(mesh.indices) > 200)


def test_all_7_sculpt_studies_pass_stability_qa() raises:
    var names = sculpt_study_names()
    assert_equal(len(names), 7)
    for i in range(len(names)):
        var g = build_sculpt_study_graph(names[i])
        var rep = run_sdf_stability_qa(g, Vec3(-1.2, -1.2, -1.2), Vec3(1.2, 1.2, 1.2), grid_res=7)
        assert_true(rep.passed)
        assert_equal(rep.non_finite_dist, 0)
        assert_equal(rep.lipschitz_overshoots, 0)
        assert_equal(rep.exhausted_hole, 0)
        assert_true(rep.hits > 0)


def test_all_8_micro_materials_periodic_and_seam_clean() raises:
    # Spectral thin-film interference varies dramatically with film thickness and neutralizes at thick films
    var c1 = thinfilm_interference_rgb(Float32(220.0))
    var c2 = thinfilm_interference_rgb(Float32(370.0))
    assert_true((c1 - c2).length() > Float32(0.25))
    var c_thick = thinfilm_interference_rgb(Float32(8000.0))
    assert_true(abs(c_thick.x - Float32(0.5)) < Float32(0.15))

    # Extended catalog has 26 materials (18 base + 8 microstructure)
    var full_cat = get_extended_pbr_catalog()
    assert_equal(len(full_cat), 26)

    # Synthesize all 8 specialized microstructure materials and verify seamless periodicity + Toksvig AA
    var ids = micro_material_ids()
    assert_equal(len(ids), 8)
    for i in range(len(ids)):
        var pbr = synthesize_micro_material(ids[i], resolution=64, seed=UInt32(101 + i))
        assert_equal(pbr.albedo.width, 64)
        assert_equal(pbr.normal.width, 64)
        assert_equal(pbr.orm.width, 64)
        assert_true(pbr.seam.passed)
        assert_true(pbr.mean_ao > Float32(0.1) and pbr.mean_ao <= Float32(1.01))
        assert_true(pbr.mean_roughness_after_aa >= pbr.mean_roughness_before_aa - Float32(1e-4))


def main() raises:
    test_wind_deform_and_geometry_check_suite()
    print("  [PASS] test_wind_deform_and_geometry_check_suite")
    test_sdf_sculpt_operators_and_dual_contouring()
    print("  [PASS] test_sdf_sculpt_operators_and_dual_contouring")
    test_all_7_sculpt_studies_pass_stability_qa()
    print("  [PASS] test_all_7_sculpt_studies_pass_stability_qa")
    test_all_8_micro_materials_periodic_and_seam_clean()
    print("  [PASS] test_all_8_micro_materials_periodic_and_seam_clean")
    print("ALL 4 GLSL-STUDIES PROCEDURAL TESTS PASSED")
