"""Flint v6 Native CAD CLI Dispatcher & Unified Verification Library (`flint.procedural.cad_v6_cli`).

Pure-Mojo 1.3 & MAX 26.8 GPU unified CLI library tying together the full 14-module v6 B-Rep CAD stack:
  - `brep_predicates`: Exact Shewchuk adaptive floating-point expansions & SoS (`orient3d_exact`)
  - `brep_topo`: Radial-Edge half-edge topology & Euler-Poincaré verification (`TopoBRep`)
  - `geom_kernel`: Analytic surfaces, rational NURBS curves/surfaces & trimmed faces (`AnalyticSurf3D`)
  - `ssi_solver`: Closed-form analytic & 4D-Newton NURBS Surface-Surface Intersection (`intersect_analytic_surfaces`)
  - `fillet_rolling_ball`: Class-A G1/G2 variable-radius rolling-ball fillets (`march_rolling_ball_fillet`)
  - `gregory_blend`: 20-pt Bicubic Gregory vertex blends & 3-corner spherical blends (`solve_spherical_three_corner`)
  - `gcs_solver`: 2D sketch & 3D FrameSE3 Geometric Constraint Solver with QR-DOF (`GcsSystem`)
  - `step_ap242`: ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + Semantic PMI (`export_ap242_step`, `import_ap242_step`)
  - `cad_nurbs_gpu`: 4 MAX 26.8 GPU CAD kernels (NURBS eval, 30-bit Morton LBVH, rolling-ball, Shewchuk orient3d)
  - `cad_dsl_gpu`: Forma-Pipe + build123d algebraic CAD DSL & craftsmanship lint (`preset_steel_flange`, `lint_part`)
  - `brep_boolean_v6`: Unified curved B-Rep booleans & watertight CDT mesher (`brep_boolean_curved`)
  - `feature_tree`: Parametric FeatureTree, persistent T-Naming, rollback bar & draft taper (`FeatureTree`, `apply_draft_taper`)
  - `hlr_shapefix`: Exact analytical HLR SVG blueprints, ShapeFix healing & commercial STEP v6 (`compute_hlr_projection`, `shapefix_heal_solid`, `import_commercial_step_v6`)
  - `step_import`: ISO 10303-21 Part-21 B-Rep tokenizer & solid importer (`import_brep_step`)
"""

from std.collections import List
from std.math import abs, cos, isfinite, max, sin, sqrt

from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.platform.os import parent_directory, read_bytes, remove_file, write_bytes
from flint.procedural.brep import BRepFace, NurbsSurface, Vec3d, brep_box
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    TrimmedBRepSolid,
    analyze_trimmed_solid_shells,
    brep_boolean_curved,
    brep_cells_builder_v6,
    cells_select_intersection,
    cells_select_xor,
    make_trimmed_box,
    make_trimmed_cylinder,
    make_trimmed_pipe_helix,
    make_trimmed_sphere,
    make_trimmed_sweep_pipe,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.brep_predicates import orient3d_exact
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.brep_topo import TopoBRep
from flint.procedural.polybrush_gpu import (
    MIRROR_X,
    MIRROR_Z,
    PolybrushSettings,
    export_polybrush_glb,
    make_polybrush_terrain,
    polybrush_paint_stroke,
    polybrush_scatter_stroke,
    polybrush_sculpt_stroke,
    polybrush_taubin_smooth_stroke,
)
from flint.procedural.mesh2hair_gpu import (
    GROOM_MASK_ALL,
    GROOM_MASK_SCALP_ONLY,
    GroomExportOptions,
    HAIR_BRUSH_COMB,
    HairPhysicsConfig,
    HairSculptSettings,
    export_groom_alembic_ogawa,
    generate_joe_higan_groom,
    generate_metahuman_5zone_groom,
    hair_sculpt_stroke,
    step_hair_physics,
)
from flint.procedural.oxysculpt_gpu import (
    OXY_ALPHA_SCALES,
    OXY_BRUSH_CLAY_BUILDUP,
    OXY_BRUSH_DAM_STANDARD,
    OXY_MIRROR_X,
    OxyBrushSettings,
    OxySphereNode,
    export_oxy_stl_binary,
    make_oxy_clay_icosphere,
    oxy_brush_stroke,
    oxy_check_wall_thickness,
    oxy_hollow_with_drain_holes,
    oxy_measure_print_stats,
    oxy_split_with_pins,
    oxy_subdivide_loop,
    oxy_vdb_from_oxyspheres,
)
from flint.procedural.taper_dsl import (
    taper_deliver,
    taper_eval_source,
    taper_example_synth,
    taper_inspect,
)
from flint.procedural.saturn_drafting import (
    export_saturn_dxf,
    export_saturn_pdf,
    make_saturn_bossed_flange,
    make_saturn_mixed_unit_chain_fixture,
    make_saturn_stepped_shaft,
    saturn_layout_dimensions,
    saturn_oqa_verify_bytes,
)
from flint.procedural.orbitscan_metrology import (
    MAT_MACRO,
    MAT_STANDARD,
    MAT_XL_450,
    Vec3m,
    _rot_axis_angle,
    export_aruco_mat_3mf,
    export_aruco_mat_pdf,
    export_print_kit_3mf,
    get_orbitscan_printer_profiles,
    make_aruco_mat_layout,
    make_autorig_compact_kit_parts,
    make_dual_pass_test_part,
    make_noisy_bracket_scan_fixture,
    make_photometric_stereo_coin_fixture,
    orbitscan_cad_cleanup,
    orbitscan_flip_stitch,
    orbitscan_pack_print_kit,
    solve_photometric_stereo_4led,
    umeyama_similarity_solve,
)
from flint.assets.immersive_map import (
    LabelCandidate,
    PmTileRecord,
    TileLoadScheduler,
    decode_relief_grid,
    encode_terrarium_rgb,
    make_sample_city_mvt_layers,
    mercator_from_latlon,
    mvt_decode_tile,
    mvt_encode_tile,
    plan_map_frame_tiles,
    pmtiles_id_to_zxy,
    pmtiles_lookup_tile,
    pmtiles_parse_header,
    pmtiles_write_archive,
    pmtiles_zxy_to_id,
    project_globe_unroll,
    solve_label_collisions,
)
from flint.render.mojo_host_bindings import (
    generate_mojo_host_bindings,
    generate_ts_host_bindings,
    write_host_binding_files,
)
from flint.render.mojo_shader_bundle import (
    compile_wgsl_body_to_spirv,
    format_bundle_parity_json,
    verify_wgsl_spirv_cross_target_parity,
    write_shader_bundle_files,
    write_spirv_binary_file,
)
from flint.render.mojo_shader_linker import (
    compile_shader_bundle_incremental,
    format_watch_report_json,
    link_mojo_shader_modules,
    watch_shader_directory_inotify,
)
from flint.render.mojo_ssa_ir import analyze_wgsl_with_ssa_ir
from flint.render.mojo_to_wgsl import (
    compile_mojo_shader_to_wgsl,
    sample_mojo_compute_particle_shader,
    sample_mojo_pbr_raymarch_shader,
    sample_mojo_texture_pbr_shader,
    sample_mojo_workgroup_reduce_shader,
)
from flint.render.mojo_vulkan_exec import (
    format_vulkan_exec_json,
    format_vulkan_gfx_json,
    run_vulkan_compute_spv_and_verify,
    run_vulkan_graphics_spv_and_verify,
    verify_spirv_module_on_vulkan,
)
from flint.render.threert_hybrid_bridge import (
    format_threert_bench_json,
    run_threert_hybrid_benchmark,
)
from flint.procedural.cad_agent_session import (
    CadAgentSession,
    run_cadio_agent_demo,
    run_e1_e4_evidence_suite,
    run_motor_plate_fit_suite,
)
from flint.anim.neko_animator import (
    run_neko_anim_agent_demo,
    run_neko_anim_demo,
    run_neko_anim_presets_suite,
)
from flint.ml.uspace_stream import (
    run_uspace_mask_streamlink_suite,
    run_uspace_qa_benchmark,
    run_uspace_stream_demo,
)
from flint.procedural.vibe_model_qa import (
    run_vibe_model_full_suite,
    run_vibe_pose_audit_demo,
    run_vibe_quad_audit_demo,
    run_vibe_rear_profile_demo,
    run_vibe_studio_lock_demo,
)
from flint.render.luxcore_transport import (
    run_luxcore_bidir_photongi_suite,
    run_luxcore_full_suite,
    run_luxcore_pipeline_suite,
    run_luxcore_spectral_suite,
    run_luxcore_volumes_suite,
)
from flint.render.mitsuba_diff import (
    run_mitsuba_full_suite,
    run_mitsuba_largesteps_suite,
    run_mitsuba_prb_suite,
    run_mitsuba_projective_suite,
    run_mitsuba_spectral_volprim_suite,
    run_polarized_mueller_suite,
)
from flint.render.appleseed_vfx import (
    run_adaptive_tile_and_cryptomatte_demo,
    run_appleseed_bssrdf_suite,
    run_appleseed_full_suite,
    run_appleseed_ggx_hair_suite,
    run_appleseed_lighttree_suite,
    run_multilens_optics_suite,
)
from flint.render.ospray_scivis import (
    run_distributed_sort_last_suite,
    run_ospray_full_suite,
    run_scivis_isosurface_clipping_suite,
    run_simd8_packet_parity_suite,
    run_spherical_quad_sampling_suite,
)
from flint.ml.depth_stream_pro import (
    run_depthpro2_fov_suite,
    run_depthpro2_full_suite,
    run_depthpro2_quant16_suite,
    run_depthpro2_streaming_suite,
)
from flint.procedural.open3d_geom import (
    run_open3d_filters_suite,
    run_open3d_fpfh_icp_suite,
    run_open3d_full_suite,
    run_open3d_posegraph_suite,
    run_open3d_tsdf_suite,
)
from flint.procedural.sections_sdf import (
    SEC_OBJ_BASEBALL,
    SEC_OBJ_BEARING,
    SEC_OBJ_FILTER,
    run_sections_full_suite,
    run_sections_object_suite,
)
from flint.procedural.joe_higan_bust import run_joe_higan_suite
from flint.anim.character_studio import run_character_studio_mode
from flint.anim.merita_rig_cleanup import run_merita_mode
from flint.anim.shared_base_body import run_sotai_mode
from flint.render.cv_visual_qa import run_cv_qa_mode
from flint.anim.character_foundry import run_character_foundry_mode
from flint.anim.anime_pilot import run_anime_pilot_mode
from flint.assets.gis_terrain import run_gis_terrain_mode
from flint.procedural.step_three_view import run_step_three_view_mode
from flint.procedural.cad_dsl_gpu import lint_part, preset_steel_flange
from flint.procedural.cad_nurbs_gpu import (
    ROLLING_BALL_OUT_STRIDE,
    ROLLING_BALL_STATIONS,
    broadphase_aabb_pairs_gpu,
    eval_nurbs_grid_gpu,
    march_rolling_ball_gpu,
    orient3d_exact_batch_gpu,
    pack_rolling_ball_plane_cylinder,
    pack_rolling_ball_plane_plane,
)
from flint.procedural.feature_tree import FeatureTree, apply_draft_taper
from flint.procedural.fillet_rolling_ball import (
    FilletSurface,
    RadiusLaw,
    SpineCurve,
    build_fillet_g2_nurbs,
    draft_trimmed_solid_v6,
    fillet_trimmed_edge_v6,
    fillet_trimmed_edge_variable_v6,
    march_rolling_ball_fillet,
    measure_continuity_g0_g1_g2,
)
from flint.procedural.gcs_solver import (
    GCS_STATUS_FULLY_CONSTRAINED,
    GcsSystem,
    Vec3f64,
)
from flint.procedural.geom_kernel import (
    AnalyticSurf3D,
    NurbsCurve3D,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    make_clamped_uniform_knots,
)
from flint.procedural.gregory_blend import (
    fill_n_sided_plate_energy_v6,
    shell_trimmed_solid_v6,
    solve_spherical_three_corner,
)
from flint.procedural.hlr_shapefix import (
    compute_curved_hlr_v6,
    compute_hlr_projection,
    export_hlr_svg,
    hlr_curved_export_svg_bezier,
    iges_import_v6,
    import_commercial_step_assembly_v6,
    import_commercial_step_v6,
    make_hlr_hollow_plate,
    shapefix_heal_solid,
    step_import_pmi_v6,
)
from flint.procedural.cad_joints import (
    build_double_wishbone_suspension_v6,
    suspension_camber_deg,
)
from flint.procedural.drawing_pdf import export_drawing_pdf_v6
from flint.procedural.format_3mf import (
    ThreeMfBuildItem,
    ThreeMfModel,
    export_3mf_v6,
    import_3mf_v6,
    sheet_metal_to_3mf_mesh,
    trimmed_solid_to_3mf_mesh,
)
from flint.procedural.sheet_metal import (
    EDGE_NEG_X,
    EDGE_NEG_Y,
    EDGE_POS_X,
    EDGE_POS_Y,
    SheetMetalPart,
    SheetMetalSpec,
    build_sheet_metal_3d_v6,
    export_flat_pattern_dxf,
    unfold_sheet_metal_flat_v6,
)
from flint.procedural.ssi_solver import intersect_analytic_surfaces
from flint.procedural.step_ap242 import (
    AP242_PMI_DATUM,
    AP242_PMI_DIMENSIONAL_SIZE,
    AP242_PMI_FLATNESS,
    AP242_PMI_POSITION,
    AP242_SURF_NURBS,
    AP242_SURF_PLANE,
    Ap242Color,
    Ap242Edge,
    Ap242Face,
    Ap242Loop,
    Ap242Model,
    Ap242PCurve,
    Ap242Pmi,
    ap242_to_trimmed_brep,
    export_ap242_step,
    import_ap242_step,
    trimmed_brep_to_ap242,
)

comptime _CLI_PI: Float64 = 3.14159265358979323846


def _json_bool(v: Bool) -> String:
    return "true" if v else "false"


def _json_f64(v: Float64) -> String:
    if not isfinite(v):
        return "0.0"
    return String(v)


def _cmd_info() -> String:
    """Emit compact JSON capability summary with live self-probes across core v6 CAD modules."""
    # 1. Live probe: Shewchuk exact orient3d on a non-degenerate unit tetrahedron
    var o3 = orient3d_exact(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 0.0,
    )
    var pred_ok = o3 < 0.0 or o3 > 0.0

    # 2. Live probe: Radial-Edge TopoBRep MVFS + Euler-Poincaré check (V=1, E=0, F=1, S=1, G=0)
    var topo = TopoBRep()
    _ = topo.mvfs(Vec3d(0.0, 0.0, 0.0))
    var ep = topo.verify_euler_poincare()
    var topo_ok = ep[0]

    # 3. Live probe: Analytic plane-sphere SSI intersection -> exact circle curve
    var plane = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var sphere = AnalyticSurf3D.make_sphere(Vec3d(0.0, 0.0, 0.0), 2.0)
    var ssi = intersect_analytic_surfaces(plane, sphere)
    var ssi_curves = len(ssi.curves)
    var ssi_ok = ssi_curves >= 1

    # 4. Live probe: Forma-Pipe + build123d algebraic DSL & deterministic craftsmanship lint
    var flange = preset_steel_flange()
    var lint = lint_part(flange)
    var dsl_ok = lint.watertight and lint.clean

    var errors = 0
    if not pred_ok:
        errors += 1
    if not topo_ok:
        errors += 1
    if not ssi_ok:
        errors += 1
    if not dsl_ok:
        errors += 1
    var ok = errors == 0

    return (
        '{"command": "info", "version": "flint-v6-cad-max268", '
        + '"modules": ["brep_predicates", "brep_topo", "geom_kernel", "ssi_solver", '
        + '"fillet_rolling_ball", "gregory_blend", "gcs_solver", "step_ap242", '
        + '"cad_nurbs_gpu", "cad_dsl_gpu", "brep_boolean_v6", "feature_tree", '
        + '"hlr_shapefix", "step_import"], '
        + '"module_count": 14, '
        + '"probes": {"predicates_exact": '
        + _json_bool(pred_ok)
        + ', "topo_euler_ok": '
        + _json_bool(topo_ok)
        + ', "ssi_curves": '
        + String(ssi_curves)
        + ', "dsl_watertight": '
        + _json_bool(dsl_ok)
        + ', "dsl_tris": '
        + String(lint.tri_count)
        + '}, "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_gcs_demo() raises -> String:
    """Run a real 2D sketch + 3D FrameSE3 assembly mate GCS solve and return compact JSON."""
    # 2D fully-constrained 3-4-5 right triangle from perturbed initial guess
    var sys2d = GcsSystem()
    var p0 = sys2d.add_point2d(0.0, 0.0, is_fixed=True)
    var p1 = sys2d.add_point2d(2.6, 0.6)
    var p2 = sys2d.add_point2d(0.3, 3.3)
    _ = sys2d.add_horizontal(p0, p1)
    _ = sys2d.add_perpendicular(p0, p1, p0, p2)
    _ = sys2d.add_distance_pp(p0, p1, 3.0)
    _ = sys2d.add_distance_pp(p0, p2, 4.0)
    var rep2d = sys2d.solve()

    # 3D FrameSE3 CoaxialAxis3D + CoincidentPlane3D assembly mate (1 spin DOF around Z)
    var sys3d = GcsSystem()
    var housing = sys3d.add_frame_se3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, is_fixed=True)
    var shaft = sys3d.add_frame_se3(2.8, -1.7, 14.5, 0.96, 0.16, -0.14, 0.12, is_fixed=False)
    _ = sys3d.add_coaxial_axis_3d(
        housing,
        Vec3f64(0.0, 0.0, 0.0),
        Vec3f64(0.0, 0.0, 1.0),
        shaft,
        Vec3f64(0.0, 0.0, 0.0),
        Vec3f64(0.0, 0.0, 1.0),
    )
    _ = sys3d.add_coincident_plane_3d(
        housing,
        Vec3f64(0.0, 0.0, 10.0),
        Vec3f64(0.0, 0.0, 1.0),
        shaft,
        Vec3f64(0.0, 0.0, 2.0),
        Vec3f64(0.0, 0.0, 1.0),
        offset=0.0,
    )
    var rep3d = sys3d.solve()

    var max_res = max(rep2d.max_residual, rep3d.max_residual)
    var total_iters = rep2d.iterations + rep3d.iterations
    var hyp = sqrt(
        (sys2d.params[p1.x] - sys2d.params[p2.x]) ** 2
        + (sys2d.params[p1.y] - sys2d.params[p2.y]) ** 2
    )
    var ok_2d = (
        rep2d.converged
        and rep2d.max_residual < 1.0e-10
        and rep2d.dof == 0
        and rep2d.status == GCS_STATUS_FULLY_CONSTRAINED
        and abs(hyp - 5.0) < 1.0e-10
    )
    var ok_3d = (
        rep3d.converged
        and rep3d.max_residual < 1.0e-10
        and rep3d.dof == 1
        and abs(sys3d.params[shaft.tz] - 8.0) < 1.0e-10
    )
    var ok = ok_2d and ok_3d
    var errors = 0 if ok else 1

    return (
        '{"command": "gcs-demo", "dof": '
        + String(rep2d.dof)
        + ', "dof_2d": '
        + String(rep2d.dof)
        + ', "dof_3d": '
        + String(rep3d.dof)
        + ', "residual": '
        + _json_f64(max_res)
        + ', "iters": '
        + String(total_iters)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_fillet_demo() -> String:
    """Run Class-A G2 rolling-ball fillet + continuity check + 3-corner spherical blend."""
    var plane_z0 = FilletSurface.plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var cyl = FilletSurface.cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0, True)
    var spine_arc = SpineCurve.circle_arc(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0, 0.0, _CLI_PI * 0.5
    )

    var law = RadiusLaw.scurve_hermite(0.2, 0.45)
    var rb = march_rolling_ball_fillet(plane_z0, cyl, spine_arc, law, 1.0, 1.0, 41)
    var g2_surf = build_fillet_g2_nurbs(rb)
    var cont = measure_continuity_g0_g1_g2(g2_surf, plane_z0, cyl, rb, 41)

    # Also verify exact 3-way equal-radius spherical corner blend from gregory_blend
    var corner = solve_spherical_three_corner(
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 0.0, 1.0),
        Vec3d(0.0, 0.0, 1.0),
        0.3,
    )

    var ok = (
        rb.converged
        and not rb.has_self_intersection
        and not rb.has_retrograde_rail
        and g2_surf.is_valid()
        and cont.max_g0_gap < 1.0e-9
        and cont.max_g1_angle_deg < 0.01
        and cont.max_g2_rel_pct < 0.1
        and corner.valid
        and corner.max_plane_residual < 1.0e-12
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "fillet-demo", "g0": '
        + _json_f64(cont.max_g0_gap)
        + ', "g1_deg": '
        + _json_f64(cont.max_g1_angle_deg)
        + ', "g2_pct": '
        + _json_f64(cont.max_g2_rel_pct)
        + ', "corner_residual": '
        + _json_f64(corner.max_plane_residual)
        + ', "stations": '
        + String(len(rb.stations))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_ap242_demo() raises -> String:
    """Run ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + PMI + curved TrimmedBRepSolid round-trip."""
    var model = Ap242Model("FlintV6_AP242_Demo")

    var nurbs_face = Ap242Face("freeform_skin", AP242_SURF_NURBS)
    var cps = List[Vec3d]()
    var wts = List[Float64]()
    for i in range(4):
        for j in range(4):
            var x = Float64(i) * 10.0
            var y = Float64(j) * 8.5
            var z = 2.0 * sin(Float64(i) * 0.6) * cos(Float64(j) * 0.5)
            cps.append(Vec3d(x, y, z))
            wts.append(1.0 + 0.1 * Float64((i + j) % 3))
    nurbs_face.nurbs = NurbsSurface.uniform_clamped(3, 3, 4, 4, cps, wts)
    nurbs_face.color = Ap242Color(0.20, 0.55, 0.88, True)

    var outer_lp = Ap242Loop(is_outer=True, orientation=True)
    var p00 = cps[0]
    var p10 = cps[12]
    var p11 = cps[15]
    var p01 = cps[3]
    var e0 = Ap242Edge.line(p00, p10)
    e0.pcurves.append(Ap242PCurve.line(0.0, 0.0, 1.0, 0.0))
    var e1 = Ap242Edge.line(p10, p11)
    e1.pcurves.append(Ap242PCurve.line(1.0, 0.0, 1.0, 1.0))
    var e2 = Ap242Edge.line(p11, p01)
    e2.pcurves.append(Ap242PCurve.line(1.0, 1.0, 0.0, 1.0))
    var e3 = Ap242Edge.line(p01, p00)
    e3.pcurves.append(Ap242PCurve.line(0.0, 1.0, 0.0, 0.0))
    outer_lp.edges.append(e0^)
    outer_lp.edges.append(e1^)
    outer_lp.edges.append(e2^)
    outer_lp.edges.append(e3^)
    nurbs_face.loops.append(outer_lp^)
    model.faces.append(nurbs_face^)

    var cap_face = Ap242Face("datum_cap", AP242_SURF_PLANE)
    cap_face.origin = Vec3d(0.0, 0.0, 20.0)
    cap_face.axis = Vec3d(0.0, 0.0, 1.0)
    cap_face.ref_dir = Vec3d(1.0, 0.0, 0.0)
    cap_face.color = Ap242Color(0.90, 0.40, 0.15, True)
    var cap_lp = Ap242Loop(is_outer=True, orientation=True)
    var circ_e = Ap242Edge.closed_circle(
        Vec3d(0.0, 0.0, 20.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 10.0
    )
    cap_lp.edges.append(circ_e^)
    cap_face.loops.append(cap_lp^)
    model.faces.append(cap_face^)

    model.pmis.append(Ap242Pmi(AP242_PMI_DATUM, "A", "datum_cap", 0.0, "A"))
    model.pmis.append(Ap242Pmi(AP242_PMI_DIMENSIONAL_SIZE, "cap_dia", "datum_cap", 20.0, ""))
    model.pmis.append(Ap242Pmi(AP242_PMI_FLATNESS, "cap_flatness", "datum_cap", 0.02, ""))

    var step_text = export_ap242_step(model, include_comments=True)
    var rt = import_ap242_step(step_text)

    var max_err: Float64 = 0.0
    var ok = (
        rt.product_name == "FlintV6_AP242_Demo"
        and len(rt.faces) == 2
        and len(rt.pmis) == 3
        and len(rt.faces[0].nurbs.control_points) == 16
        and len(rt.faces[0].nurbs.weights) == 16
    )
    if ok:
        for i in range(16):
            var cp_d = (
                rt.faces[0].nurbs.control_points[i]
                - model.faces[0].nurbs.control_points[i]
            ).length()
            var wt_d = abs(
                rt.faces[0].nurbs.weights[i] - model.faces[0].nurbs.weights[i]
            )
            max_err = max(max_err, max(cp_d, wt_d))
        ok = ok and max_err < 1.0e-9 and rt.faces[0].color.valid

    # Curved TrimmedBRepSolid lossless AP242 round-trip: Box - Cylinder
    var rt_box = make_trimmed_box(Vec3d(-2.0, -1.5, 0.0), Vec3d(2.0, 1.5, 2.0))
    var rt_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.5), Vec3d(0.0, 0.0, 1.0), 0.75, 3.0)
    var rt_bool = brep_boolean_curved(rt_box, rt_cyl, BOOL_SUBTRACT)
    var drilled = rt_bool[0].copy()
    var drilled_mesh_orig = tessellate_trimmed_brep_watertight(drilled, 0.02)
    var drilled_ap = trimmed_brep_to_ap242(drilled, "DrilledBlockAP242")
    var drilled_step = export_ap242_step(drilled_ap, include_comments=True)
    var drilled_rt_ap = import_ap242_step(drilled_step)
    var drilled_rt = ap242_to_trimmed_brep(drilled_rt_ap)
    var drilled_mesh_rt = tessellate_trimmed_brep_watertight(drilled_rt, 0.02)
    var roundtrip_vol_err = abs(drilled_mesh_rt.volume - drilled_mesh_orig.volume)
    var roundtrip_open_edges = drilled_mesh_rt.open_edges

    var rt_ok = (
        drilled_ap.is_closed_shell
        and drilled_rt_ap.is_closed_shell
        and len(drilled_rt_ap.faces) == len(drilled.faces)
        and drilled_mesh_rt.is_watertight
        and roundtrip_open_edges == 0
        and drilled_mesh_rt.non_manifold_edges == 0
        and roundtrip_vol_err < 1.0e-5
    )
    ok = ok and rt_ok

    var errors = 0 if ok else 1
    return (
        '{"command": "ap242-demo", "bytes": '
        + String(step_text.byte_length())
        + ', "max_err": '
        + _json_f64(max_err)
        + ', "faces": '
        + String(len(rt.faces))
        + ', "pmis": '
        + String(len(rt.pmis))
        + ', "roundtrip_vol_err": '
        + _json_f64(roundtrip_vol_err)
        + ', "roundtrip_open_edges": '
        + String(roundtrip_open_edges)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_gpu_bench() raises -> String:
    """Run all 4 MAX 26.8 GPU CAD kernels in `cad_nurbs_gpu` with CPU<->GPU parity verification."""
    var total_mismatches = 0

    # Kernel 1: Rational cubic B-spline D0 + normal + curvature (4 patches x 16x16)
    var n_patches = 4
    var grid_k = 16
    var patches = List[Float32]()
    for p in range(n_patches):
        for i in range(4):
            var u = Float32(i) / Float32(3.0)
            var x = Float32(2.0) * u - Float32(1.0)
            for j in range(4):
                var v = Float32(j) / Float32(3.0)
                var y = Float32(2.0) * v - Float32(1.0)
                var z = Float32(0.35) * sin(Float32(p) + x) * cos(y)
                var w = Float32(1.0) + Float32(0.15) * Float32((i + j + p) % 3)
                patches.append(x + Float32(p) * Float32(3.0))
                patches.append(y)
                patches.append(z)
                patches.append(w)

    var k1_gpu = eval_nurbs_grid_gpu(patches, n_patches, grid_k, force_cpu=False)
    var k1_cpu = eval_nurbs_grid_gpu(patches, n_patches, grid_k, force_cpu=True)
    if len(k1_gpu[1]) != len(k1_cpu[1]):
        total_mismatches += 1
    else:
        for i in range(len(k1_gpu[1])):
            if abs(k1_gpu[1][i] - k1_cpu[1][i]) > Float32(1.0e-5):
                total_mismatches += 1

    # Kernel 2: 30-bit Morton LBVH AABB broadphase (128 sub-patches)
    var n_boxes = 128
    var aabbs = List[Float32]()
    for i in range(n_boxes):
        var gx = Float32(i % 8)
        var gy = Float32((i // 8) % 4)
        var gz = Float32(i // 32)
        var h = Float32(0.62)
        aabbs.append(gx - h)
        aabbs.append(gy - h)
        aabbs.append(gz - h)
        aabbs.append(gx + h)
        aabbs.append(gy + h)
        aabbs.append(gz + h)

    var k2_gpu = broadphase_aabb_pairs_gpu(aabbs, n_boxes, 64, force_cpu=False)
    var k2_cpu = broadphase_aabb_pairs_gpu(aabbs, n_boxes, 64, force_cpu=True)
    var pairs = len(k2_gpu[2]) // 2
    if len(k2_gpu[1]) != len(k2_cpu[1]) or len(k2_gpu[2]) != len(k2_cpu[2]):
        total_mismatches += 1
    else:
        for i in range(len(k2_gpu[1])):
            if k2_gpu[1][i] != k2_cpu[1][i]:
                total_mismatches += 1
        for i in range(len(k2_gpu[2])):
            if k2_gpu[2][i] != k2_cpu[2][i]:
                total_mismatches += 1

    # Kernel 3: Batched Rolling-Ball Fillet solver (8 chains x 64 stations)
    var chains = List[Float32]()
    var n_chains = 8
    for i in range(4):
        var ang = Float32(0.35) + Float32(i) * Float32(0.18)
        pack_rolling_ball_plane_plane(
            chains,
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(0.0), Float32(0.0), Float32(0.0),
            sin(ang), Float32(0.0), cos(ang),
            Float32(1.5), Float32(3.0), Float32(0.4),
            Float32(0.0), Float32(20.0),
        )
    for i in range(4):
        var sgn = Float32(1.0) if (i % 2 == 0) else Float32(-1.0)
        pack_rolling_ball_plane_cylinder(
            chains,
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(1.0), Float32(2.2), Float32(0.25),
            Float32(0.0), Float32(6.2831853),
            Float32(10.0), sgn,
        )

    var k3_gpu = march_rolling_ball_gpu(chains, n_chains, force_cpu=False)
    var k3_cpu = march_rolling_ball_gpu(chains, n_chains, force_cpu=True)
    var expected_k3_len = n_chains * ROLLING_BALL_STATIONS * ROLLING_BALL_OUT_STRIDE
    if len(k3_gpu[1]) != expected_k3_len or len(k3_gpu[1]) != len(k3_cpu[1]):
        total_mismatches += 1
    else:
        for i in range(len(k3_gpu[1])):
            if abs(k3_gpu[1][i] - k3_cpu[1][i]) > Float32(1.0e-5):
                total_mismatches += 1

    # Kernel 4: Float64 Shewchuk exact orient3d across 256 near-coplanar / large-offset tets
    var n_tets = 256
    var tets = List[Float64]()
    var expected_signs = List[Int32]()
    for i in range(n_tets):
        var mode = i % 4
        var off_x = 1.0e5 + Float64(i) * 13.0
        var off_y = -2.0e5 + Float64(i) * 7.0
        var off_z = 3.0e5 - Float64(i) * 11.0
        var ax = off_x + 1.0
        var ay = off_y
        var az = off_z
        var bx = off_x
        var by = off_y + 1.0
        var bz = off_z
        var cx = off_x + 1.0
        var cy = off_y + 1.0
        var cz = off_z
        var dx = off_x
        var dy = off_y
        var dz = off_z

        if mode == 0:
            expected_signs.append(Int32(0))
        elif mode == 1:
            cz += 9.313225746154785e-10
            expected_signs.append(Int32(1))
        elif mode == 2:
            cz -= 9.313225746154785e-10
            expected_signs.append(Int32(-1))
        else:
            var s20 = 9.5367431640625e-07
            var s28 = 3.725290298461914e-09
            ax = off_x + 1.0
            ay = off_y + s20
            az = off_z
            bx = off_x + 2.0
            by = off_y + 2.0 * s20
            bz = off_z + s20
            cx = off_x + 3.0
            cy = off_y + 3.0 * s20 + s28
            cz = off_z + 2.0 * s20
            expected_signs.append(Int32(-1))

        tets.append(ax)
        tets.append(ay)
        tets.append(az)
        tets.append(bx)
        tets.append(by)
        tets.append(bz)
        tets.append(cx)
        tets.append(cy)
        tets.append(cz)
        tets.append(dx)
        tets.append(dy)
        tets.append(dz)

    var k4_gpu = orient3d_exact_batch_gpu(tets, n_tets, force_cpu=False)
    var k4_cpu = orient3d_exact_batch_gpu(tets, n_tets, force_cpu=True)
    var exact_signs = 0
    if len(k4_gpu[1]) != n_tets or len(k4_cpu[1]) != n_tets:
        total_mismatches += 1
    else:
        for i in range(n_tets):
            if k4_gpu[1][i] != k4_cpu[1][i]:
                total_mismatches += 1
            if k4_gpu[1][i] == expected_signs[i]:
                exact_signs += 1
            else:
                total_mismatches += 1

    var used_gpu = k1_gpu[0] and k2_gpu[0] and k3_gpu[0] and k4_gpu[0]
    var ok = total_mismatches == 0 and pairs > 0 and exact_signs == n_tets
    var errors = 0 if ok else 1

    return (
        '{"command": "gpu-bench", "used_gpu": '
        + _json_bool(used_gpu)
        + ', "mismatches": '
        + String(total_mismatches)
        + ', "pairs": '
        + String(pairs)
        + ', "exact_signs": '
        + String(exact_signs)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _reverse_int_list(mut lst: List[Int]):
    var n = len(lst)
    for i in range(n // 2):
        var tmp = lst[i]
        lst[i] = lst[n - 1 - i]
        lst[n - 1 - i] = tmp


def _cmd_boolean_demo() raises -> String:
    """Run unified curved B-Rep boolean (`brep_boolean_curved` Box - Cylinder) + watertight CDT."""
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.4, 3.0)
    var res = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.01)

    var v_exact = 8.0 - _CLI_PI * 0.4 * 0.4 * 2.0
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    var ok = (
        rep.output_faces > 0
        and rep.ssi_curves_found >= 4
        and mesh.open_edges == 0
        and mesh.non_manifold_edges == 0
        and mesh.is_watertight
        and rel_err < 0.02
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "boolean-demo", "used_gpu": '
        + _json_bool(rep.used_gpu)
        + ', "faces": '
        + String(rep.output_faces)
        + ', "open_edges": '
        + String(mesh.open_edges)
        + ', "non_manifold": '
        + String(mesh.non_manifold_edges)
        + ', "volume": '
        + _json_f64(mesh.volume)
        + ', "ssi_curves": '
        + String(rep.ssi_curves_found)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_feature_tree_demo() raises -> String:
    """Run 5-feature parametric FeatureTree build + rollback + edit + draft taper."""
    var tree = FeatureTree()
    var n_sketch = tree.add_gcs_sketch("sketch", 4.0, 2.5)
    _ = tree.add_extrude("extrude", 2.0, 0.0)
    _ = tree.add_cut_bore("cut_bore", 0.4, 0.0, 0.0, 0.0, 20)
    _ = tree.add_fillet_g2("fillet", "vertical", 0.30, -1.0, True, 6)
    _ = tree.add_shell_thick("shell", 0.12, "extrude:top_face", False)

    var ok_init = tree.rebuild()
    var val_init = brep_validate(tree.solid).valid
    var vol_init = brep_measure(tree.solid).volume

    # Rollback to step 2 (before fillet & shell)
    var ok_rb = tree.rollback_to(2)
    var val_rb = brep_validate(tree.solid).valid
    var vol_rb = brep_measure(tree.solid).volume

    # Edit upstream sketch dimensions & roll forward to full 5-feature chain
    tree.set_param(n_sketch, "width", 6.0)
    tree.set_param(n_sketch, "height", 3.5)
    var ok_fwd = tree.roll_forward()
    var val_edit = brep_validate(tree.solid).valid
    var vol_edit = brep_measure(tree.solid).volume

    # Injection-molding draft taper demo
    var draft_base = brep_box(Float32(4.0), Float32(2.0), Float32(3.0), Vec3(0.0, 1.0, 0.0), "MoldPart")
    var drafted = apply_draft_taper(draft_base, Vec3d(0.0, 1.0, 0.0), 5.0, "DraftedMold")
    var draft_valid = brep_validate(drafted).valid
    var vol_draft = brep_measure(drafted).volume

    var ok = (
        ok_init
        and val_init
        and ok_rb
        and val_rb
        and ok_fwd
        and val_edit
        and draft_valid
        and vol_edit > vol_init
        and vol_rb > vol_init
        and vol_draft > 0.0
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "feature-tree-demo", "features": 5, "vol_init": '
        + _json_f64(vol_init)
        + ', "vol_rollback": '
        + _json_f64(vol_rb)
        + ', "vol_edited": '
        + _json_f64(vol_edit)
        + ', "vol_draft": '
        + _json_f64(vol_draft)
        + ', "g2_pct": '
        + _json_f64(tree.last_fillet_report.max_g2_pct)
        + ', "draft_valid": '
        + _json_bool(draft_valid)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_hlr_demo() -> String:
    """Run exact analytical HLR projection + ISO Third-Angle SVG export on a hollow plate."""
    var plate = make_hlr_hollow_plate()
    var iso = compute_hlr_projection(plate, Vec3d(1.0, 0.85, 1.0), Vec3d(0.0, 1.0, 0.0))
    var svg = export_hlr_svg(plate, "FLINT V6 HLR DEMO")
    var svg_bytes = svg.byte_length()
    var ok = (
        iso.visible_segs > 0
        and iso.hidden_segs > 0
        and svg_bytes > 1000
        and svg.find("stroke-dasharray=\"6 4\"").or_else(-1) >= 0
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "hlr-demo", "visible": '
        + String(iso.visible_segs)
        + ', "hidden": '
        + String(iso.hidden_segs)
        + ', "svg_bytes": '
        + String(svg_bytes)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_shapefix_demo() -> String:
    """Run ShapeFix solid healing on a deliberately corrupted B-Rep box."""
    var clean_box = brep_box(Float32(0.20), Float32(0.10), Float32(0.15), Vec3(0.0, 0.0, 0.0), "DirtyBox")
    var orig_vol = brep_measure(clean_box).volume
    var dirty = clean_box.copy()

    # Corrupt 2 seam vertices by jittering 5e-5 m
    var v0_idx = dirty.faces[0].outer[0]
    var v1_idx = dirty.faces[0].outer[1]
    var p0 = dirty.vertex_f64(v0_idx)
    var p1 = dirty.vertex_f64(v1_idx)
    var dup0 = dirty.add_vertex_f64(Vec3d(p0.x + 5.0e-5, p0.y, p0.z))
    var dup1 = dirty.add_vertex_f64(Vec3d(p1.x, p1.y - 5.0e-5, p1.z))
    dirty.faces[0].outer[0] = dup0
    dirty.faces[0].outer[1] = dup1

    # Flip 2 faces inward
    _reverse_int_list(dirty.faces[1].outer)
    dirty.faces[1].normal = dirty.faces[1].normal * Float32(-1.0)
    _reverse_int_list(dirty.faces[4].outer)
    dirty.faces[4].normal = dirty.faces[4].normal * Float32(-1.0)

    # Append 1 degenerate 2-vertex sliver face
    var sliver = BRepFace(len(dirty.faces), Vec3(0.0, 1.0, 0.0), "sliver")
    sliver.outer.append(0)
    sliver.outer.append(1)
    dirty.faces.append(sliver^)

    var res = shapefix_heal_solid(dirty, 1.0e-4)
    var healed = res[0].copy()
    var rep = res[1]
    var healed_meas = brep_measure(healed)

    var ok = (
        not rep.before_valid
        and rep.after_valid
        and brep_validate(healed).valid
        and rep.welded_verts >= 2
        and rep.removed_slivers == 1
        and rep.flipped_faces >= 2
        and abs(healed_meas.volume - orig_vol) < 1.0e-6
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "shapefix-demo", "welded": '
        + String(rep.welded_verts)
        + ', "slivers": '
        + String(rep.removed_slivers)
        + ', "flipped": '
        + String(rep.flipped_faces)
        + ', "volume": '
        + _json_f64(healed_meas.volume)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _builtin_commercial_step_sample() -> String:
    """Built-in NIST CAx-IF / SolidWorks imperial AP242 sample with NURBS, PCURVE, STYLED_ITEM & NAUO."""
    return String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('NIST CAx-IF / SolidWorks Imperial Assembly Sample'),'2;1');\n"
        "FILE_NAME('flint_v6_sample.step','2026-12-24T00:00:00',('Flint'),('Flint CAD v6'),\n"
        "  'Open CASCADE STEP processor 7.7','SOLIDWORKS 2025','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#14 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#15 = ( NAMED_UNIT(*) SI_UNIT($, .STERADIAN.) SOLID_ANGLE_UNIT() );\n"
        "#16 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05), #13, 'distance_accuracy_value', '');\n"
        "#17 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#16))\n"
        "        GLOBAL_UNIT_ASSIGNED_CONTEXT((#13, #14, #15)) REPRESENTATION_CONTEXT('3D', 'Inch') );\n"
        "#100 = APPLICATION_CONTEXT('managed model based 3d engineering');\n"
        "#101 = PRODUCT_CONTEXT('', #100, 'mechanical');\n"
        "#102 = PRODUCT('ASM-001', 'Gearbox_Top_Assy', '', (#101));\n"
        "#103 = PRODUCT_DEFINITION_FORMATION('1', '', #102);\n"
        "#104 = PRODUCT_DEFINITION_CONTEXT('part definition', #100, 'design');\n"
        "#105 = PRODUCT_DEFINITION('design', '', #103, #104);\n"
        "#110 = PRODUCT('PRT-101', 'Housing_Block', '', (#101));\n"
        "#111 = PRODUCT_DEFINITION_FORMATION('1', '', #110);\n"
        "#112 = PRODUCT_DEFINITION('design', '', #111, #104);\n"
        "#200 = CARTESIAN_POINT('Origin', (0., 0., 0.));\n"
        "#201 = DIRECTION('Z', (0., 0., 1.));\n"
        "#202 = DIRECTION('X', (1., 0., 0.));\n"
        "#204 = AXIS2_PLACEMENT_3D('RootFrame', #200, #201, #202);\n"
        "#205 = CARTESIAN_POINT('HousingPos', (4., 0., 0.));\n"
        "#206 = AXIS2_PLACEMENT_3D('HousingPlace', #205, #201, #202);\n"
        "#220 = CARTESIAN_POINT('', (0., 0., 0.));\n"
        "#221 = CARTESIAN_POINT('', (0., 2., 0.));\n"
        "#222 = CARTESIAN_POINT('', (2., 0., 0.5));\n"
        "#223 = CARTESIAN_POINT('', (2., 2., 0.5));\n"
        "#224 = ( BOUNDED_SURFACE()\n"
        "         B_SPLINE_SURFACE(1, 1, ((#220, #221), (#222, #223)), .UNSPECIFIED., .F., .F., .F.)\n"
        "         B_SPLINE_SURFACE_WITH_KNOTS((2, 2), (2, 2), (0., 1.), (0., 1.), .UNSPECIFIED.)\n"
        "         GEOMETRIC_REPRESENTATION_ITEM()\n"
        "         RATIONAL_B_SPLINE_SURFACE(((1., 1.), (1., 1.)))\n"
        "         REPRESENTATION_ITEM('CAxIF_Rational_Patch')\n"
        "         SURFACE() );\n"
        "#230 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2) PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D', '') );\n"
        "#231 = CARTESIAN_POINT('', (0., 0.));\n"
        "#232 = DIRECTION('', (0., 1.));\n"
        "#233 = VECTOR('', #232, 1.);\n"
        "#234 = LINE('PCurveLine', #231, #233);\n"
        "#235 = DEFINITIONAL_REPRESENTATION('', (#234), #230);\n"
        "#236 = PCURVE('PC1', #224, #235);\n"
        "#250 = ADVANCED_FACE('HousingFace1', (), #224, .T.);\n"
        "#252 = CLOSED_SHELL('HousingOuter', (#250));\n"
        "#255 = MANIFOLD_SOLID_BREP('HousingBody', #252);\n"
        "#257 = ADVANCED_BREP_SHAPE_REPRESENTATION('Housing_Rep', (#255, #204), #17);\n"
        "#259 = SHAPE_REPRESENTATION('TopAssy_Rep', (#204, #206), #17);\n"
        "#270 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1', 'Housing_Block-1', '', #105, #112, $);\n"
        "#271 = PRODUCT_DEFINITION_SHAPE('', '', #270);\n"
        "#272 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #206);\n"
        "#273 = ( REPRESENTATION_RELATIONSHIP('', '', #257, #259)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#272)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#274 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#273, #271);\n"
        "#300 = COLOUR_RGB('AnodizedBlue', 0.20, 0.55, 0.88);\n"
        "#301 = FILL_AREA_STYLE_COLOUR('', #300);\n"
        "#302 = FILL_AREA_STYLE('', (#301));\n"
        "#303 = SURFACE_STYLE_FILL_AREA(#302);\n"
        "#304 = SURFACE_SIDE_STYLE('', (#303));\n"
        "#305 = SURFACE_STYLE_USAGE(.BOTH., #304);\n"
        "#306 = PRESENTATION_STYLE_ASSIGNMENT((#305));\n"
        "#307 = STYLED_ITEM('HousingStyle', (#306), #255);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )


def _cmd_step_import(file_path: String = "") -> String:
    """Run `import_commercial_step_v6` on a STEP file path or the built-in NIST CAx-IF/SolidWorks sample."""
    var step_text: String
    var source_label = String("builtin")
    if file_path.byte_length() > 0:
        source_label = file_path
        var raw = read_bytes(file_path)
        if len(raw) == 0:
            return (
                '{"command": "step-import", "source": '
                + json_quote(file_path)
                + ', "error": "file_read_failed", "errors": 1, "ok": false}'
            )
        step_text = String(unsafe_from_utf8=raw)
    else:
        step_text = _builtin_commercial_step_sample()

    var rep = import_commercial_step_v6(step_text)
    var ok = rep.ok and rep.total_entities > 0
    var errors = 0 if ok else 1

    return (
        '{"command": "step-import", "source": '
        + json_quote(source_label)
        + ', "unit": '
        + json_quote(rep.unit_name)
        + ', "scale_m": '
        + _json_f64(rep.unit_scale_to_meters)
        + ', "total_entities": '
        + String(rep.total_entities)
        + ', "complex_rational_surfaces": '
        + String(rep.complex_rational_surfaces)
        + ', "pcurves": '
        + String(rep.pcurves)
        + ', "styled_items": '
        + String(rep.styled_items)
        + ', "nauo_links": '
        + String(rep.nauo_links)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _builtin_commercial_step_assembly_sample() -> String:
    """Built-in SolidWorks Imperial 2-body NAUO assembly (Machined_Flange_Block + Locating_Pin_Collar)."""
    return String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('SolidWorks Imperial Multi-Part Assembly'),'2;1');\n"
        "FILE_NAME('flange_pin_assy.STEP','2026-12-24T06:55:00',('Flint'),('SolidWorks'),\n"
        "  'SolidWorks 2025 SP4','SOLIDWORKS 2025','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#14 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#15 = ( NAMED_UNIT(*) SI_UNIT($, .STERADIAN.) SOLID_ANGLE_UNIT() );\n"
        "#16 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05), #13, 'distance_accuracy_value', '');\n"
        "#17 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#16))\n"
        "        GLOBAL_UNIT_ASSIGNED_CONTEXT((#13, #14, #15)) REPRESENTATION_CONTEXT('3D', 'Imperial Inch Context') );\n"
        "#18 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2) PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D', '') );\n"
        "#100 = APPLICATION_CONTEXT('automotive design');\n"
        "#101 = PRODUCT_CONTEXT('', #100, 'mechanical');\n"
        "#102 = PRODUCT('ASM-100', 'Flange_Pin_Assy', '', (#101));\n"
        "#103 = PRODUCT_DEFINITION_FORMATION('1', '', #102);\n"
        "#104 = PRODUCT_DEFINITION_CONTEXT('part definition', #100, 'design');\n"
        "#105 = PRODUCT_DEFINITION('design', '', #103, #104);\n"
        "#110 = PRODUCT('PRT-201', 'Machined_Flange_Block', '', (#101));\n"
        "#111 = PRODUCT_DEFINITION_FORMATION('1', '', #110);\n"
        "#112 = PRODUCT_DEFINITION('design', '', #111, #104);\n"
        "#113 = PRODUCT_DEFINITION_SHAPE('', '', #112);\n"
        "#120 = PRODUCT('PRT-202', 'Locating_Pin_Collar', '', (#101));\n"
        "#121 = PRODUCT_DEFINITION_FORMATION('1', '', #120);\n"
        "#122 = PRODUCT_DEFINITION('design', '', #121, #104);\n"
        "#123 = PRODUCT_DEFINITION_SHAPE('', '', #122);\n"
        "#200 = CARTESIAN_POINT('Origin', (0., 0., 0.));\n"
        "#201 = DIRECTION('PosZ', (0., 0., 1.));\n"
        "#202 = DIRECTION('PosX', (1., 0., 0.));\n"
        "#203 = DIRECTION('PosY', (0., 1., 0.));\n"
        "#204 = AXIS2_PLACEMENT_3D('RootFrame', #200, #201, #202);\n"
        "#205 = CARTESIAN_POINT('FlangeOrigin', (2., 1., 0.5));\n"
        "#206 = AXIS2_PLACEMENT_3D('FlangePlace', #205, #201, #203);\n"
        "#207 = CARTESIAN_POINT('PinOrigin', (8., 2., 0.));\n"
        "#208 = AXIS2_PLACEMENT_3D('PinPlace', #207, #201, #202);\n"
        "#209 = DIRECTION('NegZ', (0., 0., -1.));\n"
        "#210 = DIRECTION('NegX', (-1., 0., 0.));\n"
        "#211 = DIRECTION('NegY', (0., -1., 0.));\n"
        "#300 = CARTESIAN_POINT('B000', (0., 0., 0.));\n"
        "#301 = CARTESIAN_POINT('B100', (4., 0., 0.));\n"
        "#302 = CARTESIAN_POINT('B110', (4., 3., 0.));\n"
        "#303 = CARTESIAN_POINT('B010', (0., 3., 0.));\n"
        "#304 = CARTESIAN_POINT('T001', (0., 0., 2.));\n"
        "#305 = CARTESIAN_POINT('T101', (4., 0., 2.));\n"
        "#306 = CARTESIAN_POINT('T111', (4., 3., 2.));\n"
        "#307 = CARTESIAN_POINT('T011', (0., 3., 2.));\n"
        "#310 = VERTEX_POINT('V0', #300); #311 = VERTEX_POINT('V1', #301);\n"
        "#312 = VERTEX_POINT('V2', #302); #313 = VERTEX_POINT('V3', #303);\n"
        "#314 = VERTEX_POINT('V4', #304); #315 = VERTEX_POINT('V5', #305);\n"
        "#316 = VERTEX_POINT('V6', #306); #317 = VERTEX_POINT('V7', #307);\n"
        "#320 = CARTESIAN_POINT('', (0., 1.5, 2.));\n"
        "#321 = CARTESIAN_POINT('', (2., 0., 2.));\n"
        "#322 = CARTESIAN_POINT('', (2., 1.5, 2.));\n"
        "#323 = CARTESIAN_POINT('', (2., 3., 2.));\n"
        "#324 = CARTESIAN_POINT('', (4., 1.5, 2.));\n"
        "#325 = ( BOUNDED_SURFACE()\n"
        "         B_SPLINE_SURFACE(2, 2, ((#304, #320, #307), (#321, #322, #323), (#305, #324, #306)), .PLANE_SURF., .F., .F., .F.)\n"
        "         B_SPLINE_SURFACE_WITH_KNOTS((3, 3), (3, 3), (0., 1.), (0., 1.), .PIECEWISE_BEZIER_KNOTS.)\n"
        "         GEOMETRIC_REPRESENTATION_ITEM()\n"
        "         RATIONAL_B_SPLINE_SURFACE(((1., 0.707106781186548, 1.), (0.707106781186548, 0.5, 0.707106781186548), (1., 0.707106781186548, 1.)))\n"
        "         REPRESENTATION_ITEM('Top_Rational_NURBS_Deck') SURFACE() );\n"
        "#330 = AXIS2_PLACEMENT_3D('PlBot', #300, #209, #203); #331 = PLANE('BotPlane', #330);\n"
        "#332 = AXIS2_PLACEMENT_3D('PlFront', #300, #211, #202); #333 = PLANE('FrontPlane', #332);\n"
        "#334 = AXIS2_PLACEMENT_3D('PlRight', #301, #202, #203); #335 = PLANE('RightPlane', #334);\n"
        "#336 = AXIS2_PLACEMENT_3D('PlBack', #303, #203, #201); #337 = PLANE('BackPlane', #336);\n"
        "#338 = AXIS2_PLACEMENT_3D('PlLeft', #300, #210, #201); #339 = PLANE('LeftPlane', #338);\n"
        "#340 = VECTOR('', #202, 4.); #341 = VECTOR('', #203, 3.);\n"
        "#342 = VECTOR('', #210, 4.); #343 = VECTOR('', #211, 3.); #344 = VECTOR('', #201, 2.);\n"
        "#350 = LINE('LB0', #300, #340); #351 = LINE('LB1', #301, #341);\n"
        "#352 = LINE('LB2', #302, #342); #353 = LINE('LB3', #303, #343);\n"
        "#354 = LINE('LT0', #304, #340); #355 = LINE('LT1', #305, #341);\n"
        "#356 = LINE('LT2', #306, #342); #357 = LINE('LT3', #307, #343);\n"
        "#358 = LINE('LV0', #300, #344); #359 = LINE('LV1', #301, #344);\n"
        "#360 = LINE('LV2', #302, #344); #361 = LINE('LV3', #303, #344);\n"
        "#370 = CARTESIAN_POINT('', (0., 0.)); #371 = CARTESIAN_POINT('', (1., 0.));\n"
        "#372 = CARTESIAN_POINT('', (1., 1.)); #373 = CARTESIAN_POINT('', (0., 1.));\n"
        "#374 = DIRECTION('', (1., 0.)); #375 = DIRECTION('', (0., 1.));\n"
        "#376 = DIRECTION('', (-1., 0.)); #377 = DIRECTION('', (0., -1.));\n"
        "#378 = VECTOR('', #374, 1.); #379 = VECTOR('', #375, 1.);\n"
        "#380 = VECTOR('', #376, 1.); #381 = VECTOR('', #377, 1.);\n"
        "#382 = LINE('PC2D_T0', #370, #378); #383 = DEFINITIONAL_REPRESENTATION('', (#382), #18);\n"
        "#384 = PCURVE('PC_T0', #325, #383); #385 = SURFACE_CURVE('SC_T0', #354, (#384), .PCURVE_S1.);\n"
        "#386 = LINE('PC2D_T1', #371, #379); #387 = DEFINITIONAL_REPRESENTATION('', (#386), #18);\n"
        "#388 = PCURVE('PC_T1', #325, #387); #389 = SURFACE_CURVE('SC_T1', #355, (#388), .PCURVE_S1.);\n"
        "#390 = LINE('PC2D_T2', #372, #380); #391 = DEFINITIONAL_REPRESENTATION('', (#390), #18);\n"
        "#392 = PCURVE('PC_T2', #325, #391); #393 = SURFACE_CURVE('SC_T2', #356, (#392), .PCURVE_S1.);\n"
        "#394 = LINE('PC2D_T3', #373, #381); #395 = DEFINITIONAL_REPRESENTATION('', (#394), #18);\n"
        "#396 = PCURVE('PC_T3', #325, #395); #397 = SURFACE_CURVE('SC_T3', #357, (#396), .PCURVE_S1.);\n"
        "#400 = EDGE_CURVE('EB0', #310, #311, #350, .T.); #401 = EDGE_CURVE('EB1', #311, #312, #351, .T.);\n"
        "#402 = EDGE_CURVE('EB2', #312, #313, #352, .T.); #403 = EDGE_CURVE('EB3', #313, #310, #353, .T.);\n"
        "#404 = EDGE_CURVE('ET0', #314, #315, #385, .T.); #405 = EDGE_CURVE('ET1', #315, #316, #389, .T.);\n"
        "#406 = EDGE_CURVE('ET2', #316, #317, #393, .T.); #407 = EDGE_CURVE('ET3', #317, #314, #397, .T.);\n"
        "#408 = EDGE_CURVE('EV0', #310, #314, #358, .T.); #409 = EDGE_CURVE('EV1', #311, #315, #359, .T.);\n"
        "#410 = EDGE_CURVE('EV2', #312, #316, #360, .T.); #411 = EDGE_CURVE('EV3', #313, #317, #361, .T.);\n"
        "#420 = ORIENTED_EDGE('', *, *, #403, .F.); #421 = ORIENTED_EDGE('', *, *, #402, .F.);\n"
        "#422 = ORIENTED_EDGE('', *, *, #401, .F.); #423 = ORIENTED_EDGE('', *, *, #400, .F.);\n"
        "#424 = EDGE_LOOP('', (#420, #421, #422, #423)); #425 = FACE_OUTER_BOUND('', #424, .T.);\n"
        "#426 = ADVANCED_FACE('FlangeBot', (#425), #331, .T.);\n"
        "#430 = ORIENTED_EDGE('', *, *, #404, .T.); #431 = ORIENTED_EDGE('', *, *, #405, .T.);\n"
        "#432 = ORIENTED_EDGE('', *, *, #406, .T.); #433 = ORIENTED_EDGE('', *, *, #407, .T.);\n"
        "#434 = EDGE_LOOP('', (#430, #431, #432, #433)); #435 = FACE_OUTER_BOUND('', #434, .T.);\n"
        "#436 = ADVANCED_FACE('FlangeTopNURBS', (#435), #325, .T.);\n"
        "#440 = ORIENTED_EDGE('', *, *, #400, .T.); #441 = ORIENTED_EDGE('', *, *, #409, .T.);\n"
        "#442 = ORIENTED_EDGE('', *, *, #404, .F.); #443 = ORIENTED_EDGE('', *, *, #408, .F.);\n"
        "#444 = EDGE_LOOP('', (#440, #441, #442, #443)); #445 = FACE_OUTER_BOUND('', #444, .T.);\n"
        "#446 = ADVANCED_FACE('FlangeFront', (#445), #333, .T.);\n"
        "#450 = ORIENTED_EDGE('', *, *, #401, .T.); #451 = ORIENTED_EDGE('', *, *, #410, .T.);\n"
        "#452 = ORIENTED_EDGE('', *, *, #405, .F.); #453 = ORIENTED_EDGE('', *, *, #409, .F.);\n"
        "#454 = EDGE_LOOP('', (#450, #451, #452, #453)); #455 = FACE_OUTER_BOUND('', #454, .T.);\n"
        "#456 = ADVANCED_FACE('FlangeRight', (#455), #335, .T.);\n"
        "#460 = ORIENTED_EDGE('', *, *, #402, .T.); #461 = ORIENTED_EDGE('', *, *, #411, .T.);\n"
        "#462 = ORIENTED_EDGE('', *, *, #406, .F.); #463 = ORIENTED_EDGE('', *, *, #410, .F.);\n"
        "#464 = EDGE_LOOP('', (#460, #461, #462, #463)); #465 = FACE_OUTER_BOUND('', #464, .T.);\n"
        "#466 = ADVANCED_FACE('FlangeBack', (#465), #337, .T.);\n"
        "#470 = ORIENTED_EDGE('', *, *, #403, .T.); #471 = ORIENTED_EDGE('', *, *, #408, .T.);\n"
        "#472 = ORIENTED_EDGE('', *, *, #407, .F.); #473 = ORIENTED_EDGE('', *, *, #411, .F.);\n"
        "#474 = EDGE_LOOP('', (#470, #471, #472, #473)); #475 = FACE_OUTER_BOUND('', #474, .T.);\n"
        "#476 = ADVANCED_FACE('FlangeLeft', (#475), #339, .T.);\n"
        "#489 = CLOSED_SHELL('FlangeShell', (#426, #436, #446, #456, #466, #476));\n"
        "#490 = MANIFOLD_SOLID_BREP('Machined_Flange_Solid', #489);\n"
        "#491 = ADVANCED_BREP_SHAPE_REPRESENTATION('Flange_Rep', (#490, #204), #17);\n"
        "#492 = SHAPE_DEFINITION_REPRESENTATION(#113, #491);\n"
        "#600 = CARTESIAN_POINT('PinBotC', (0., 0., 0.)); #601 = CARTESIAN_POINT('PinTopC', (0., 0., 3.));\n"
        "#602 = CARTESIAN_POINT('PinBotSeam', (0.75, 0., 0.)); #603 = CARTESIAN_POINT('PinTopSeam', (0.75, 0., 3.));\n"
        "#604 = VERTEX_POINT('PV0', #602); #605 = VERTEX_POINT('PV1', #603);\n"
        "#606 = AXIS2_PLACEMENT_3D('PinCylAx', #600, #201, #202);\n"
        "#607 = AXIS2_PLACEMENT_3D('PinTopAx', #601, #201, #202);\n"
        "#608 = AXIS2_PLACEMENT_3D('PinBotOutAx', #600, #209, #202);\n"
        "#609 = CYLINDRICAL_SURFACE('PinWallSurf', #606, 0.75);\n"
        "#610 = PLANE('PinTopPlane', #607); #611 = PLANE('PinBotPlane', #608);\n"
        "#612 = CIRCLE('PinBotCirc', #606, 0.75); #613 = CIRCLE('PinTopCirc', #607, 0.75);\n"
        "#614 = EDGE_CURVE('PinBotEdge', #604, #604, #612, .T.);\n"
        "#615 = EDGE_CURVE('PinTopEdge', #605, #605, #613, .T.);\n"
        "#616 = ORIENTED_EDGE('', *, *, #614, .T.); #617 = ORIENTED_EDGE('', *, *, #615, .T.);\n"
        "#618 = ORIENTED_EDGE('', *, *, #614, .F.);\n"
        "#619 = EDGE_LOOP('', (#616)); #620 = FACE_OUTER_BOUND('', #619, .T.);\n"
        "#621 = EDGE_LOOP('', (#617)); #622 = FACE_BOUND('', #621, .T.);\n"
        "#623 = ADVANCED_FACE('PinWall', (#620, #622), #609, .T.);\n"
        "#624 = EDGE_LOOP('', (#617)); #625 = FACE_OUTER_BOUND('', #624, .T.);\n"
        "#626 = ADVANCED_FACE('PinTopCap', (#625), #610, .T.);\n"
        "#627 = EDGE_LOOP('', (#618)); #628 = FACE_OUTER_BOUND('', #627, .T.);\n"
        "#629 = ADVANCED_FACE('PinBotCap', (#628), #611, .T.);\n"
        "#689 = CLOSED_SHELL('PinShell', (#623, #626, #629));\n"
        "#690 = MANIFOLD_SOLID_BREP('Locating_Pin_Solid', #689);\n"
        "#691 = ADVANCED_BREP_SHAPE_REPRESENTATION('Pin_Rep', (#690, #204), #17);\n"
        "#692 = SHAPE_DEFINITION_REPRESENTATION(#123, #691);\n"
        "#699 = SHAPE_REPRESENTATION('TopAssy_Rep', (#204, #206, #208), #17);\n"
        "#700 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1', 'Machined_Flange_Block-1', '', #105, #112, $);\n"
        "#701 = PRODUCT_DEFINITION_SHAPE('', '', #700);\n"
        "#702 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #206);\n"
        "#703 = ( REPRESENTATION_RELATIONSHIP('', '', #491, #699)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#702) SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#704 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#703, #701);\n"
        "#710 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('2', 'Locating_Pin_Collar-1', '', #105, #122, $);\n"
        "#711 = PRODUCT_DEFINITION_SHAPE('', '', #710);\n"
        "#712 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #208);\n"
        "#713 = ( REPRESENTATION_RELATIONSHIP('', '', #691, #699)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#712) SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#714 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#713, #711);\n"
        "#800 = COLOUR_RGB('MachinedSteelBlue', 0.20, 0.45, 0.78);\n"
        "#801 = FILL_AREA_STYLE_COLOUR('', #800); #802 = FILL_AREA_STYLE('', (#801));\n"
        "#803 = SURFACE_STYLE_FILL_AREA(#802); #804 = SURFACE_SIDE_STYLE('', (#803));\n"
        "#805 = SURFACE_STYLE_USAGE(.BOTH., #804); #806 = PRESENTATION_STYLE_ASSIGNMENT((#805));\n"
        "#807 = STYLED_ITEM('FlangeStyle', (#806), #490);\n"
        "#810 = COLOUR_RGB('BrassGold', 0.85, 0.68, 0.22);\n"
        "#811 = FILL_AREA_STYLE_COLOUR('', #810); #812 = FILL_AREA_STYLE('', (#811));\n"
        "#813 = SURFACE_STYLE_FILL_AREA(#812); #814 = SURFACE_SIDE_STYLE('', (#813));\n"
        "#815 = SURFACE_STYLE_USAGE(.BOTH., #814); #816 = PRESENTATION_STYLE_ASSIGNMENT((#815));\n"
        "#817 = STYLED_ITEM('PinStyle', (#816), #690);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )


def _cmd_sweep_demo() -> String:
    """Run Bishop RMF S-bend sweep pipe (`make_trimmed_sweep_pipe`) + 3D helix (`make_trimmed_pipe_helix`)."""
    var ctrl = List[Vec3d]()
    ctrl.append(Vec3d(0.0, 0.0, -2.0))
    ctrl.append(Vec3d(0.55, 0.35, -0.7))
    ctrl.append(Vec3d(-0.55, -0.35, 0.7))
    ctrl.append(Vec3d(0.0, 0.0, 2.0))
    var knots = make_clamped_uniform_knots(4, 3)
    var s_spine = NurbsCurve3D.from_points(3, knots, ctrl)

    var s_pipe = make_trimmed_sweep_pipe(s_spine, 0.30, 24)
    var m_pipe = tessellate_trimmed_brep_watertight(s_pipe, 0.008)

    var helix = make_trimmed_pipe_helix(1.0, 0.9, 1.5, 0.18)
    var m_helix = tessellate_trimmed_brep_watertight(helix, 0.008)

    var open_edges = m_pipe.open_edges + m_helix.open_edges
    var non_manifold = m_pipe.non_manifold_edges + m_helix.non_manifold_edges
    var ok = (
        m_pipe.is_watertight
        and m_helix.is_watertight
        and open_edges == 0
        and non_manifold == 0
        and m_pipe.volume > 1.0
        and m_helix.volume > 0.5
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "sweep-demo", "open_edges": '
        + String(open_edges)
        + ', "non_manifold": '
        + String(non_manifold)
        + ', "pipe_vol": '
        + _json_f64(m_pipe.volume)
        + ', "helix_vol": '
        + _json_f64(m_helix.volume)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_fillet_solid_demo() raises -> String:
    """Run curved-edge G2 rolling-ball fillet (`fillet_trimmed_edge_v6`) on Plane-Cylinder bore rim."""
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var bore_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.4, 3.0)
    var bool_bore = brep_boolean_curved(box, bore_cyl, BOOL_SUBTRACT)
    var flange = bool_bore[0].copy()

    var top_plane_idx = -1
    var bore_face_idx = -1
    for fi in range(len(flange.faces)):
        ref f = flange.faces[fi]
        if f.use_nurbs:
            continue
        if f.analytic_surf.kind == SURFACE_PLANE and abs(f.analytic_surf.frame.origin.z - 1.0) < 1.0e-4:
            if f.eval_d2(0.0, 0.0).normal.z > 0.9:
                top_plane_idx = fi
        elif f.analytic_surf.kind == SURFACE_CYLINDER and bore_face_idx < 0:
            bore_face_idx = fi

    var rep = fillet_trimmed_edge_v6(flange, top_plane_idx, bore_face_idx, 0.15, 49, 9)
    var ok = (
        top_plane_idx >= 0
        and bore_face_idx >= 0
        and rep.open_edges == 0
        and rep.non_manifold == 0
        and rep.max_g0 < 1.0e-9
        and rep.max_g1_deg < 1.0e-4
        and rep.max_g2_pct < 0.01
        and rep.volume > 0.0
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "fillet-solid-demo", "used_gpu": '
        + _json_bool(rep.used_gpu)
        + ', "max_g2_pct": '
        + _json_f64(rep.max_g2_pct)
        + ', "open_edges": '
        + String(rep.open_edges)
        + ', "non_manifold": '
        + String(rep.non_manifold)
        + ', "volume": '
        + _json_f64(rep.volume)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_shell_solid_demo() raises -> String:
    """Run curved thick-shell (`shell_trimmed_solid_v6`) on open-top Cylinder cup."""
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 2.0)
    var rep = shell_trimmed_solid_v6(cyl, 0.2, 2)
    var expected_vol = _CLI_PI * (1.0 * 1.0 * 2.0 - 0.8 * 0.8 * 1.8)
    var rel_err = abs(rep.volume - expected_vol) / expected_vol
    var ok = (
        rep.open_edges == 0
        and rep.non_manifold == 0
        and rep.clamped_self_intersections == 0
        and rel_err < 0.015
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "shell-solid-demo", "used_gpu": '
        + _json_bool(rep.used_gpu)
        + ', "open_edges": '
        + String(rep.open_edges)
        + ', "non_manifold": '
        + String(rep.non_manifold)
        + ', "volume": '
        + _json_f64(rep.volume)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_shells_demo() raises -> String:
    """Run multi-shell void/cavity topology analysis (`analyze_trimmed_solid_shells`) on Box - InnerSphere."""
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var inner_sph = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), 0.5)
    var res_sub = brep_boolean_curved(box, inner_sph, BOOL_SUBTRACT)
    var solid_sub = res_sub[0].copy()
    var mesh_sub = tessellate_trimmed_brep_watertight(solid_sub, 0.008)
    var shells_sub = analyze_trimmed_solid_shells(solid_sub, 0.008)

    var n_outer = 0
    var n_voids = 0
    for si in range(len(shells_sub)):
        if shells_sub[si].is_void:
            n_voids += 1
        else:
            n_outer += 1

    var v_exact = 8.0 - (4.0 / 3.0) * _CLI_PI * 0.5 * 0.5 * 0.5
    var rel_err = abs(mesh_sub.volume - v_exact) / v_exact
    var ok = (
        len(shells_sub) == 2
        and n_outer == 1
        and n_voids == 1
        and mesh_sub.is_watertight
        and mesh_sub.open_edges == 0
        and mesh_sub.non_manifold_edges == 0
        and rel_err < 0.015
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "shells-demo", "shells": '
        + String(len(shells_sub))
        + ', "outer": '
        + String(n_outer)
        + ', "voids": '
        + String(n_voids)
        + ', "open_edges": '
        + String(mesh_sub.open_edges)
        + ', "volume": '
        + _json_f64(mesh_sub.volume)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_step_assembly(file_path: String = "") -> String:
    """Run `import_commercial_step_assembly_v6` on file path or built-in SolidWorks Imperial NAUO assembly."""
    var step_text: String
    var source_label = String("builtin")
    if file_path.byte_length() > 0:
        source_label = file_path
        var raw = read_bytes(file_path)
        if len(raw) == 0:
            return (
                '{"command": "step-assembly", "source": '
                + json_quote(file_path)
                + ', "error": "file_read_failed", "errors": 1, "ok": false}'
            )
        step_text = String(unsafe_from_utf8=raw)
    else:
        step_text = _builtin_commercial_step_assembly_sample()

    var assy = import_commercial_step_assembly_v6(step_text)
    var n_bodies = len(assy.bodies)
    var watertight_bodies = 0
    var total_volume: Float64 = 0.0
    for bi in range(n_bodies):
        if assy.bodies[bi].is_watertight and assy.bodies[bi].open_edges == 0:
            watertight_bodies += 1
        total_volume += assy.bodies[bi].volume

    var ok = (
        n_bodies > 0
        and assy.total_faces > 0
        and watertight_bodies == n_bodies
        and total_volume > 0.0
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "step-assembly", "source": '
        + json_quote(source_label)
        + ', "bodies": '
        + String(n_bodies)
        + ', "unit": '
        + json_quote(assy.unit_name)
        + ', "scale_m": '
        + _json_f64(assy.unit_scale_m)
        + ', "total_faces": '
        + String(assy.total_faces)
        + ', "watertight_bodies": '
        + String(watertight_bodies)
        + ', "total_volume": '
        + _json_f64(total_volume)
        + ', "nauo_links": '
        + String(assy.nauo_links)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_curved_hlr() raises -> String:
    """Run exact analytic `N(u,v) . V = 0` curved HLR (`compute_curved_hlr_v6`) on Box - Cylinder."""
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -0.5), Vec3d(1.0, 1.0, 0.5))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.0), Vec3d(0.0, 0.0, 1.0), 0.45, 2.0)
    var bool_res = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)
    var bored = bool_res[0].copy()

    var hlr = compute_curved_hlr_v6(bored, Vec3(1.0, 0.85, 1.0), "FLINT V6 CURVED HLR DEMO")
    var svg_bytes = hlr.svg.byte_length()
    var ok = (
        hlr.analytic_silhouette_curves >= 2
        and hlr.hlr.visible_edges > 0
        and hlr.hlr.hidden_edges > 0
        and svg_bytes > 1000
        and hlr.svg.find("stroke-dasharray=\"6 4\"").or_else(-1) >= 0
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "curved-hlr", "analytic_silhouettes": '
        + String(hlr.analytic_silhouette_curves)
        + ', "visible": '
        + String(hlr.hlr.visible_edges)
        + ', "hidden": '
        + String(hlr.hlr.hidden_edges)
        + ', "used_gpu": '
        + _json_bool(hlr.used_gpu_broadphase)
        + ', "svg_bytes": '
        + String(svg_bytes)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _pad80_iges(content: String, sec: String, seq: Int) -> String:
    var out = content
    while out.byte_length() < 72:
        out += " "
    var s_num = String(seq)
    var pad = String("")
    while pad.byte_length() + s_num.byte_length() < 7:
        pad += " "
    return out + sec + pad + s_num + "\n"


def _cmd_cells_demo() raises -> String:
    """N-solid single-pass CellsBuilder (3 mutually overlapping planar+curved solids -> 7 watertight cells)."""
    var solids = List[TrimmedBRepSolid]()
    solids.append(make_trimmed_box(Vec3d(0.0, 0.0, 0.0), Vec3d(2.0, 2.0, 1.0)))
    solids.append(make_trimmed_box(Vec3d(1.0, 0.5, 0.0), Vec3d(3.0, 2.5, 1.0)))
    solids.append(make_trimmed_cylinder(Vec3d(1.5, 2.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.75, 1.0))
    var res = brep_cells_builder_v6(solids, use_gpu=True)
    var inter = cells_select_intersection(res)
    var xor_cells = cells_select_xor(res)
    var max_open = 0
    var max_nm = 0
    for i in range(len(res.cells)):
        if res.cells[i].open_edges > max_open:
            max_open = res.cells[i].open_edges
        if res.cells[i].non_manifold_edges > max_nm:
            max_nm = res.cells[i].non_manifold_edges
    var ok = (
        res.ok
        and len(res.cells) == 7
        and len(inter) == 1
        and len(xor_cells) == 4
        and max_open == 0
        and max_nm == 0
        and res.total_volume > 5.0
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "cells-demo", "n_inputs": '
        + String(res.n_inputs)
        + ', "cells": '
        + String(len(res.cells))
        + ', "inter_cells": '
        + String(len(inter))
        + ', "xor_cells": '
        + String(len(xor_cells))
        + ', "used_gpu": '
        + _json_bool(res.used_gpu)
        + ', "open_edges": '
        + String(max_open)
        + ', "non_manifold": '
        + String(max_nm)
        + ', "total_volume": '
        + _json_f64(res.total_volume)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_var_fillet_demo() raises -> String:
    """Variable-radius rolling-ball fillet (r: 0.15->0.35) + 5 deg parting-line B-Rep draft on Cylinder->Cone."""
    var box = make_trimmed_box(Vec3d(0.0, 0.0, 0.0), Vec3d(2.0, 2.0, 2.0))
    var vf = fillet_trimmed_edge_variable_v6(box, 1, 3, 0.15, 0.35, use_gpu=True)
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 2.0)
    var dr = draft_trimmed_solid_v6(cyl, Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 0.0), 5.0)
    var ok = (
        vf.success
        and vf.open_edges == 0
        and vf.non_manifold == 0
        and dr.success
        and dr.open_edges == 0
        and dr.non_manifold_edges == 0
        and dr.drafted_faces >= 1
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "var-fillet-demo", "used_gpu": '
        + _json_bool(vf.used_gpu)
        + ', "fillet_vol": '
        + _json_f64(vf.volume)
        + ', "fillet_open": '
        + String(vf.open_edges)
        + ', "draft_faces": '
        + String(dr.drafted_faces)
        + ', "draft_vol": '
        + _json_f64(dr.volume)
        + ', "draft_open": '
        + String(dr.open_edges)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_plate_fill_demo() raises -> String:
    """Variational biharmonic thin-plate energy 5-sided Class-A hole fill (BRepFill_Filling parity)."""
    var b_pts = List[List[Vec3]]()
    var b_nrms = List[List[Vec3]]()
    var n_sides = 5
    var seg_samples = 6
    for s in range(n_sides):
        var a0 = 2.0 * _CLI_PI * Float64(s) / Float64(n_sides)
        var a1 = 2.0 * _CLI_PI * Float64(s + 1) / Float64(n_sides)
        var p0x = cos(a0); var p0y = sin(a0)
        var p1x = cos(a1); var p1y = sin(a1)
        var edge_pts = List[Vec3]()
        var edge_nrm = List[Vec3]()
        for k in range(seg_samples):
            var t = Float64(k) / Float64(seg_samples - 1)
            var x = p0x + (p1x - p0x) * t
            var y = p0y + (p1y - p0y) * t
            var z = 0.12 * (x * x - y * y)
            var nx = -0.24 * x
            var ny = 0.24 * y
            var nz = 1.0
            var nl = sqrt(nx * nx + ny * ny + nz * nz)
            edge_pts.append(Vec3(Float32(x), Float32(y), Float32(z)))
            edge_nrm.append(Vec3(Float32(nx / nl), Float32(ny / nl), Float32(nz / nl)))
        b_pts.append(edge_pts^)
        b_nrms.append(edge_nrm^)
    var inter = List[Vec3]()
    inter.append(Vec3(0.0, 0.0, 0.18))
    inter.append(Vec3(0.25, -0.15, 0.14))
    var pf = fill_n_sided_plate_energy_v6(b_pts, b_nrms, inter)
    var ok = (
        pf.converged
        and pf.n_sides == 5
        and pf.max_g0_err < 1.0e-5
        and pf.max_point_err < 1.0e-5
        and pf.bending_energy < pf.baseline_energy
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "plate-fill-demo", "n_sides": '
        + String(pf.n_sides)
        + ', "max_g0": '
        + _json_f64(pf.max_g0_err)
        + ', "max_g1_deg": '
        + _json_f64(pf.max_g1_deg)
        + ', "max_pt_err": '
        + _json_f64(pf.max_point_err)
        + ', "e_plate": '
        + _json_f64(pf.bending_energy)
        + ', "e_base": '
        + _json_f64(pf.baseline_energy)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_iges_pmi_demo(extra_arg: String = "") raises -> String:
    """Legacy 80-col IGES 5.3 import + semantic STEP AP242 GD&T PMI round-trip + SVG Cubic Bezier curved HLR."""
    var iges_src = String("builtin")
    var iges_txt = String("")
    if extra_arg.byte_length() > 0:
        iges_src = extra_arg
        var raw_b = read_bytes(extra_arg)
        if len(raw_b) == 0:
            return (
                '{"command": "iges-pmi-demo", "source": '
                + json_quote(extra_arg)
                + ', "error": "file_read_failed", "errors": 1, "ok": false}'
            )
        var s_buf = String("")
        for i in range(len(raw_b)):
            s_buf += chr(Int(raw_b[i]))
        iges_txt = s_buf
    else:
        iges_txt += _pad80_iges("FLINT V6 IGES 5.3 DEMO (INCH UNIT + LINE + ARC)", "S", 1)
        iges_txt += _pad80_iges("1H,,1H;,6HFLINT6,8Hdemo.igs,5HFLINT,5H1.3.0,32,38,6,308,15,", "G", 1)
        iges_txt += _pad80_iges("6HFLINT6,1.0,1,2HIN,1,0.01,15H20261224.084000,1.0E-7,100.0,", "G", 2)
        iges_txt += _pad80_iges("5HFLINT,5HFLINT,11,0,15H20261224.084000;", "G", 3)
        iges_txt += _pad80_iges("     110       1       0       0       0       0       0       000000000", "D", 1)
        iges_txt += _pad80_iges("     110       0       0       1       0                         LINE01", "D", 2)
        iges_txt += _pad80_iges("     100       2       0       0       0       0       0       000000000", "D", 3)
        iges_txt += _pad80_iges("     100       0       0       1       0                          ARC01", "D", 4)
        iges_txt += _pad80_iges("110,0.0,0.0,0.0,2.0,0.0,0.0;                                           1", "P", 1)
        iges_txt += _pad80_iges("100,0.0,0.0,0.0,1.0,0.0,0.0,1.0;                                       3", "P", 2)
        iges_txt += _pad80_iges("S      1G      3D      4P      2", "T", 1)
    var iges = iges_import_v6(iges_txt)

    # Round-trip semantic AP242 GD&T PMI
    var rt_box = make_trimmed_box(Vec3d(0.0, 0.0, 0.0), Vec3d(0.08, 0.05, 0.03))
    var ap_m = trimmed_brep_to_ap242(rt_box, "FlintPmiDemo")
    ap_m.pmis.append(Ap242Pmi(AP242_PMI_DATUM, "A", "Face0", 0.0, "A"))
    ap_m.pmis.append(Ap242Pmi(AP242_PMI_DIMENSIONAL_SIZE, "BlockLen", "Face0", 80.0, ""))
    ap_m.pmis.append(Ap242Pmi(AP242_PMI_FLATNESS, "FaceFlat", "Face0", 0.05, ""))
    ap_m.pmis.append(Ap242Pmi(AP242_PMI_POSITION, "PinPos", "Face1", 0.12, "A"))
    var pmi = step_import_pmi_v6(export_ap242_step(ap_m))

    # Exact SVG Cubic Bezier Curved HLR on Box - Cylinder
    var b_box = make_trimmed_box(Vec3d(-1.0, -1.0, -0.5), Vec3d(1.0, 1.0, 0.5))
    var b_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.7), Vec3d(0.0, 0.0, 1.0), 0.45, 1.4)
    var bored_tup = brep_boolean_curved(b_box, b_cyl, BOOL_SUBTRACT)
    var hlr = compute_curved_hlr_v6(bored_tup[0], Vec3(1.0, 0.85, 1.0), "FLINT BEZIER HLR")
    var bez = hlr_curved_export_svg_bezier(hlr, "FLINT BEZIER HLR")

    var ok = (
        iges.ok
        and iges.entity_count >= 1
        and pmi.ok
        and len(pmi.datums) >= 1
        and len(pmi.dimensions) >= 1
        and len(pmi.tolerances) >= 2
        and bez.visible_cubics > 0
        and bez.hidden_cubics > 0
        and bez.max_fit_error < 1.0e-3
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "iges-pmi-demo", "source": '
        + json_quote(iges_src)
        + ', "iges_unit": '
        + json_quote(iges.unit_name)
        + ', "iges_entities": '
        + String(iges.entity_count)
        + ', "pmi_datums": '
        + String(len(pmi.datums))
        + ', "pmi_dims": '
        + String(len(pmi.dimensions))
        + ', "pmi_tols": '
        + String(len(pmi.tolerances))
        + ', "bezier_vis": '
        + String(bez.visible_cubics)
        + ', "bezier_hid": '
        + String(bez.hidden_cubics)
        + ', "bezier_err": '
        + _json_f64(bez.max_fit_error)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_sheet_metal_demo() raises -> String:
    """Parametric K-factor sheet-metal U-enclosure (0->90 deg continuous unfold + CNC flat-pattern DXF)."""
    var spec = SheetMetalSpec(thickness_mm=2.0, bend_radius_mm=3.0, k_factor=0.42)
    var part = SheetMetalPart(spec)
    var base_idx = part.add_base_flange(120.0, 80.0)
    var f_py = part.add_edge_flange(EDGE_POS_Y, 35.0, 90.0)
    var _f_ny = part.add_edge_flange(EDGE_NEG_Y, 35.0, 90.0)
    var _f_px = part.add_edge_flange(EDGE_POS_X, 35.0, 60.0)
    var _f_nx = part.add_edge_flange(EDGE_NEG_X, 35.0, -45.0)
    part.add_hole(base_idx, -30.0, 0.0, 4.0)
    part.add_hole(base_idx, 30.0, 0.0, 4.0)
    part.add_hole(f_py, 0.0, 15.0, 5.0)
    var sm = build_sheet_metal_3d_v6(part, fold_t=1.0, bend_segs=8)
    var flat = unfold_sheet_metal_flat_v6(part)
    var dxf = export_flat_pattern_dxf(flat)
    var ok = (
        sm.is_watertight
        and sm.open_edges == 0
        and sm.non_manifold == 0
        and len(flat.bend_lines) == 4
        and len(flat.holes) == 3
        and dxf.byte_length() > 500
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "sheet-metal-demo", "open_edges": '
        + String(sm.open_edges)
        + ', "non_manifold": '
        + String(sm.non_manifold)
        + ', "bends": '
        + String(len(flat.bend_lines))
        + ', "holes": '
        + String(len(flat.holes))
        + ', "flat_w_mm": '
        + _json_f64(flat.flat_width_mm)
        + ', "flat_h_mm": '
        + _json_f64(flat.flat_height_mm)
        + ', "dxf_bytes": '
        + String(dxf.byte_length())
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_export_3mf_demo() raises -> String:
    """Multi-part / multi-color / instanced OPC .3mf export + lossless Pure-Mojo fflate round-trip."""
    var spec = SheetMetalSpec(thickness_mm=2.0, bend_radius_mm=3.0, k_factor=0.42)
    var part = SheetMetalPart(spec)
    var _b = part.add_base_flange(100.0, 70.0)
    var _f = part.add_edge_flange(EDGE_POS_Y, 30.0, 90.0)
    var sm = build_sheet_metal_3d_v6(part, fold_t=1.0, bend_segs=6)
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 8.0, 14.0)
    var model = ThreeMfModel("millimeter")
    var m0 = model.add_material("FlintBlue", "#2563EB")
    var m1 = model.add_material("FlintRed", "#DC2626")
    var id0 = model.add_mesh(sheet_metal_to_3mf_mesh(2, "Enclosure", sm, m0))
    var id1 = model.add_mesh(trimmed_solid_to_3mf_mesh(3, "BossPin", cyl, m1, 0.25))
    model.add_item(ThreeMfBuildItem.identity(id0))
    model.add_item(ThreeMfBuildItem.translated(id1, -25.0, 0.0, 2.0))
    model.add_item(ThreeMfBuildItem.translated(id1, 25.0, 0.0, 2.0))
    var zbytes = export_3mf_v6(model)
    var imp = import_3mf_v6(zbytes)
    var ok = (
        len(zbytes) > 256
        and imp.unit == "millimeter"
        and len(imp.materials) == 2
        and len(imp.meshes) == 2
        and len(imp.items) == 3
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "export-3mf-demo", "bytes": '
        + String(len(zbytes))
        + ', "materials": '
        + String(len(imp.materials))
        + ', "meshes": '
        + String(len(imp.meshes))
        + ', "items": '
        + String(len(imp.items))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_joints_pdf_demo() raises -> String:
    """Closed-loop double-wishbone suspension kinematic sweep + Pure-Mojo vector PDF 1.4 engineering drawing."""
    var susp = build_double_wishbone_suspension_v6()
    var sweep = susp.check_sweep_collisions(1, -0.25, 0.25, 11, True)
    susp.set_joint(1, 0.25)
    var _rep = susp.solve_kinematics(48, 1.0e-12)
    var camber_bump = suspension_camber_deg(susp)

    var box = make_trimmed_box(Vec3d(0.0, 0.0, 0.0), Vec3d(0.10, 0.06, 0.016))
    var cyl1 = make_trimmed_cylinder(Vec3d(0.032, 0.030, -0.004), Vec3d(0.0, 0.0, 1.0), 0.012, 0.024)
    var cyl2 = make_trimmed_cylinder(Vec3d(0.074, 0.030, -0.004), Vec3d(0.0, 0.0, 1.0), 0.007, 0.024)
    var sub1 = brep_boolean_curved(box, cyl1, BOOL_SUBTRACT)
    var sub2 = brep_boolean_curved(sub1[0], cyl2, BOOL_SUBTRACT)
    var pdf = export_drawing_pdf_v6(sub2[0], "FLINT FLANGE V6", "FLINT-FLG-2414")
    var ok = (
        sweep.all_converged
        and sweep.max_loop_residual < 1.0e-9
        and sweep.collision_pairs == 0
        and camber_bump < -1.0
        and pdf.ok
        and pdf.holes_detected == 2
        and len(pdf.pdf_bytes) > 2000
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "joints-pdf-demo", "max_loop_res": '
        + _json_f64(sweep.max_loop_residual)
        + ', "collisions": '
        + String(sweep.collision_pairs)
        + ', "camber_bump_deg": '
        + _json_f64(camber_bump)
        + ', "pdf_bytes": '
        + String(len(pdf.pdf_bytes))
        + ', "pdf_holes": '
        + String(pdf.holes_detected)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_polybrush_demo() raises -> String:
    """Run Flint Polybrush GPU sculpt + Taubin smooth + 4-ch splat + Poisson scatter + GLB export."""
    var m = make_polybrush_terrain(32, Float32(8.0), True)
    var cfg = PolybrushSettings.defaults()
    cfg.radius = Float32(1.5)
    cfg.strength = Float32(0.55)
    cfg.mirror_mask = MIRROR_X | MIRROR_Z
    var rs = polybrush_sculpt_stroke(m, Vec3(1.5, 0.0, 1.2), Vec3(0.0, 1.0, 0.0), cfg, use_gpu=True)
    var rsm = polybrush_taubin_smooth_stroke(m, Vec3(1.5, 0.0, 1.2), cfg, use_gpu=True)
    cfg.splat_channel = Int32(2)
    var rp = polybrush_paint_stroke(m, Vec3(1.5, 0.0, 1.2), cfg, is_splat=True, use_gpu=True)
    var rsc = polybrush_scatter_stroke(m, Vec3(1.5, 0.0, 1.2), cfg)
    var glb = export_polybrush_glb(m, "FlintPolybrushDemo")
    var ok = rs.ok and rsm.ok and rp.ok and rsc.ok and len(glb) > 20000
    var errors = 0 if ok else 1
    return (
        '{"command": "polybrush-demo", "used_gpu": '
        + _json_bool(rs.used_gpu and rsm.used_gpu and rp.used_gpu)
        + ', "verts_modified": '
        + String(rs.verts_modified)
        + ', "scattered": '
        + String(rsc.instances_added)
        + ', "glb_bytes": '
        + String(len(glb))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_hair_groom_demo() raises -> String:
    """Run Flint Mesh2Hair 5-zone MetaHuman + Joe Higan groom, Hair Curves Comb, GPU FTL-XPBD & UE5 Ogawa .abc export."""
    var mh = generate_metahuman_5zone_groom(seed=42)
    var joe = generate_joe_higan_groom(seed=77)
    var sc_cfg = HairSculptSettings.defaults()
    sc_cfg.brush = HAIR_BRUSH_COMB
    var r_sc = hair_sculpt_stroke(joe, Vec3(0.45, 1.85, 0.35), Vec3(0.20, -0.10, 0.12), sc_cfg)
    var ph_cfg = HairPhysicsConfig.defaults()
    var r_ph = step_hair_physics(mh, ph_cfg, use_gpu=True)
    var abc_all = export_groom_alembic_ogawa(mh, GroomExportOptions.ue5_metahuman(GROOM_MASK_ALL))
    var abc_scalp = export_groom_alembic_ogawa(mh, GroomExportOptions.ue5_metahuman(GROOM_MASK_SCALP_ONLY))
    var ok = (
        r_sc.ok
        and r_ph.ok
        and r_ph.max_len_err < Float32(1.0e-4)
        and len(abc_all) > 40000
        and len(abc_scalp) < len(abc_all)
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "hair-groom-demo", "used_gpu": '
        + _json_bool(r_ph.used_gpu)
        + ', "metahuman_strands": '
        + String(mh.alive_count())
        + ', "joe_strands": '
        + String(joe.alive_count())
        + ', "sculpted_strands": '
        + String(r_sc.strands_modified)
        + ', "abc_all_bytes": '
        + String(len(abc_all))
        + ', "abc_scalp_bytes": '
        + String(len(abc_scalp))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_sculpt_clay_demo() raises -> String:
    """Run OxySculpt GPU digital clay brushes, Loop subdiv & OxySpheres VDB remesh."""
    var clay = make_oxy_clay_icosphere(2, Float32(1.5))
    var cfg = OxyBrushSettings.defaults()
    cfg.brush = OXY_BRUSH_CLAY_BUILDUP
    cfg.alpha_stamp = OXY_ALPHA_SCALES
    cfg.mirror_mask = OXY_MIRROR_X
    var r1 = oxy_brush_stroke(clay, Vec3(0.6, 0.3, 1.3), Vec3(0.4, 0.2, 0.88), Vec3(0.15, 0.1, 0.1), cfg, use_gpu=True)
    cfg.brush = OXY_BRUSH_DAM_STANDARD
    var r2 = oxy_brush_stroke(clay, Vec3(0.4, 0.2, 1.4), Vec3(0.3, 0.15, 0.94), Vec3(0.1, -0.1, 0.05), cfg, use_gpu=True)
    oxy_subdivide_loop(clay)
    var st = oxy_measure_print_stats(clay)
    var nodes = List[OxySphereNode]()
    nodes.append(OxySphereNode(0.0, -0.9, 0.0, 0.75, 0.0, 0.8, 0.0, 0.65, 0.22))
    var vdb = oxy_vdb_from_oxyspheres(nodes, res=22, symmetrize_x=True, use_gpu=True)
    var vst = oxy_measure_print_stats(vdb[0])
    var ok = r1.ok and r2.ok and st.watertight and vst.watertight and st.tri_count == 1280
    var errors = 0 if ok else 1
    return (
        '{"command": "sculpt-clay-demo", "used_gpu": '
        + _json_bool(r1.used_gpu and r2.used_gpu and vdb[1])
        + ', "clay_tris": '
        + String(st.tri_count)
        + ', "vdb_tris": '
        + String(vst.tri_count)
        + ', "watertight": '
        + _json_bool(st.watertight and vst.watertight)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_print_prep_demo() raises -> String:
    """Run OxySculpt 3D-Printing Prep Suite: GPU wall-thickness, SLA hollow + drain, split+pins & binary .STL."""
    var m = make_oxy_clay_icosphere(3, Float32(1.5))
    var solid = oxy_measure_print_stats(m, unit_scale_mm=Float32(25.0))
    var wt = oxy_check_wall_thickness(m, unit_scale_mm=Float32(25.0), min_wall_mm=Float32(2.0), use_gpu=True)
    var hol = oxy_hollow_with_drain_holes(m, wall_thickness_units=Float32(0.16))
    var hst = oxy_measure_print_stats(hol, unit_scale_mm=Float32(25.0))
    var nodes = List[OxySphereNode]()
    nodes.append(OxySphereNode(0.0, -0.8, 0.0, 0.9, 0.0, 0.8, 0.0, 0.9, 0.20))
    var sp = oxy_split_with_pins(nodes, split_y=Float32(0.0), res=22, use_gpu=True)
    var stl = export_oxy_stl_binary(sp.upper)
    var ok = (
        wt.ok
        and hst.watertight
        and hst.volume_cm3 < solid.volume_cm3 * Float32(0.50)
        and sp.ok
        and len(stl) > 10000
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "print-prep-demo", "used_gpu": '
        + _json_bool(wt.used_gpu)
        + ', "solid_cm3": '
        + _json_f64(Float64(solid.volume_cm3))
        + ', "hollow_cm3": '
        + _json_f64(Float64(hst.volume_cm3))
        + ', "pins": '
        + String(sp.pin_count)
        + ', "stl_bytes": '
        + String(len(stl))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_taper_inspect(extra_arg: String = "") -> String:
    """Inspect a .taper design (file path in extra_arg or built-in 2-octave Synth Keyboard)."""
    var src = taper_example_synth()
    var source_lbl = String("builtin:synth.taper")
    if extra_arg.byte_length() > 0:
        var rb = read_bytes(extra_arg)
        if not rb[0]:
            return '{"command": "taper-inspect", "source": ' + json_quote(extra_arg) + ', "error": "file_read_failed", "errors": 1, "ok": false}'
        var s = String("")
        for i in range(len(rb[1])):
            s += chr(Int(rb[1][i]))
        src = s
        source_lbl = extra_arg
    var sc = taper_eval_source(src)
    var rep = taper_inspect(sc)
    var errors = 0 if rep.ok else 1
    return (
        '{"command": "taper-inspect", "source": '
        + json_quote(source_lbl)
        + ', "design": '
        + json_quote(rep.design_name)
        + ', "params": '
        + String(rep.param_count)
        + ', "parts": '
        + String(rep.part_count)
        + ', "tris": '
        + String(rep.total_tris)
        + ', "open_edges": '
        + String(rep.open_edges)
        + ', "watertight": '
        + _json_bool(rep.watertight)
        + ', "volume_cm3": '
        + _json_f64(Float64(rep.volume_cm3))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(rep.ok)
        + "}"
    )


def _cmd_taper_deliver(extra_arg: String = "") -> String:
    """Run atomic .taper multi-artifact deliver (view.glb + solid.step + print.stl + preview.ppm)."""
    var src = taper_example_synth()
    if extra_arg.byte_length() > 0:
        var rb = read_bytes(extra_arg)
        if not rb[0]:
            return '{"command": "taper-deliver", "source": ' + json_quote(extra_arg) + ', "error": "file_read_failed", "errors": 1, "ok": false}'
        var s = String("")
        for i in range(len(rb[1])):
            s += chr(Int(rb[1][i]))
        src = s
    var sc = taper_eval_source(src)
    var b = taper_deliver(sc)
    var errors = 0 if b.ok else 1
    return (
        '{"command": "taper-deliver", "design": '
        + json_quote(sc.design_name)
        + ', "parts": '
        + String(len(sc.parts))
        + ', "glb_bytes": '
        + String(len(b.view_glb))
        + ', "step_bytes": '
        + String(b.solid_step.byte_length())
        + ', "stl_bytes": '
        + String(len(b.print_stl))
        + ', "ppm_bytes": '
        + String(len(b.preview_ppm))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(b.ok)
        + "}"
    )


def _cmd_saturn_draft(extra_arg: String = "") -> String:
    """Run evidence-driven 2D CAD drafting (.DXF + vector .PDF) with constrained dimension layout & OQA."""
    var preset = extra_arg if extra_arg.byte_length() > 0 else String("shaft")
    var sheet = make_saturn_stepped_shaft()
    if preset == "flange":
        sheet = make_saturn_bossed_flange()
    elif preset == "plate":
        sheet = make_saturn_mixed_unit_chain_fixture()
    else:
        preset = String("shaft")

    var lay = saturn_layout_dimensions(sheet)
    var dxf = export_saturn_dxf(sheet)
    var pdf = export_saturn_pdf(sheet)
    var oqa = saturn_oqa_verify_bytes(dxf, pdf)
    var ok = oqa.ok and lay.ok and lay.tier_jumps_after == 0 and lay.overlaps_after == 0 and oqa.verdict == "PASS"
    var errors = 0 if ok else 1
    return (
        '{"command": "saturn-draft", "preset": '
        + json_quote(preset)
        + ', "title": '
        + json_quote(sheet.title)
        + ', "jumps_before": '
        + String(lay.tier_jumps_before)
        + ', "jumps_after": '
        + String(lay.tier_jumps_after)
        + ', "overlaps_after": '
        + String(lay.overlaps_after)
        + ', "dxf_bytes": '
        + String(dxf.byte_length())
        + ', "pdf_bytes": '
        + String(len(pdf))
        + ', "dxf_dims": '
        + String(oqa.dxf_dims)
        + ', "verdict": '
        + json_quote(oqa.verdict)
        + ', "dxf_sha256": '
        + json_quote(oqa.dxf_sha256)
        + ', "pdf_sha256": '
        + json_quote(oqa.pdf_sha256)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_saturn_oqa(extra_arg: String = "") -> String:
    """Run zero-trust independent readback OQA on SaturnCAD .DXF/.PDF deliverables + tamper gate."""
    if extra_arg.byte_length() > 0 and extra_arg != "all" and extra_arg != "shaft" and extra_arg != "flange" and extra_arg != "plate":
        var rb = read_bytes(extra_arg)
        if not rb[0]:
            return '{"command": "saturn-oqa", "source": ' + json_quote(extra_arg) + ', "error": "file_read_failed", "errors": 1, "ok": false}'
        var dxf_s = String("")
        for i in range(len(rb[1])):
            dxf_s += chr(Int(rb[1][i]))
        var empty_pdf = List[UInt8]()
        var oqa = saturn_oqa_verify_bytes(dxf_s, empty_pdf)
        var dxf_only_errs = oqa.dim_reading_mismatches + oqa.chain_tier_jumps + oqa.text_hatch_overlaps + oqa.ink_out_of_bounds
        var ok_file = dxf_only_errs == 0 and (oqa.dxf_lines + oqa.dxf_circles > 0) and oqa.dxf_dims > 0
        var errs_file = 0 if ok_file else (dxf_only_errs if dxf_only_errs > 0 else 1)
        return (
            '{"command": "saturn-oqa", "source": '
            + json_quote(extra_arg)
            + ', "verdict": '
            + json_quote(String("PASS") if ok_file else String("FAIL"))
            + ', "dxf_dims": '
            + String(oqa.dxf_dims)
            + ', "dim_mismatches": '
            + String(oqa.dim_reading_mismatches)
            + ', "chain_tier_jumps": '
            + String(oqa.chain_tier_jumps)
            + ', "text_hatch_overlaps": '
            + String(oqa.text_hatch_overlaps)
            + ', "dxf_sha256": '
            + json_quote(oqa.dxf_sha256)
            + ', "errors": '
            + String(errs_file)
            + ', "ok": '
            + _json_bool(ok_file)
            + "}"
        )

    var s1 = make_saturn_stepped_shaft()
    _ = saturn_layout_dimensions(s1)
    var r1 = saturn_oqa_verify_bytes(export_saturn_dxf(s1), export_saturn_pdf(s1))

    var s2 = make_saturn_bossed_flange()
    _ = saturn_layout_dimensions(s2)
    var r2 = saturn_oqa_verify_bytes(export_saturn_dxf(s2), export_saturn_pdf(s2))

    var s3 = make_saturn_mixed_unit_chain_fixture()
    var lay3 = saturn_layout_dimensions(s3)
    var dxf3 = export_saturn_dxf(s3)
    var pdf3 = export_saturn_pdf(s3)
    var r3 = saturn_oqa_verify_bytes(dxf3, pdf3)

    # Adversarial tamper test: corrupt "200.00" -> "185.00" in raw DXF string
    var tampered = dxf3.replace("\n1\n200.00\n", "\n1\n185.00\n")
    var r_tamper = saturn_oqa_verify_bytes(tampered, pdf3)
    var tamper_caught = (not r_tamper.ok) and r_tamper.verdict == "FAIL" and r_tamper.dim_reading_mismatches == 1

    var ok = r1.ok and r2.ok and r3.ok and lay3.tier_jumps_before == 15 and lay3.tier_jumps_after == 0 and tamper_caught
    var errors = 0 if ok else 1
    return (
        '{"command": "saturn-oqa", "fixtures_passed": '
        + String((1 if r1.ok else 0) + (1 if r2.ok else 0) + (1 if r3.ok else 0))
        + ', "chain_jumps_before": '
        + String(lay3.tier_jumps_before)
        + ', "chain_jumps_after": '
        + String(lay3.tier_jumps_after)
        + ', "tamper_caught": '
        + _json_bool(tamper_caught)
        + ', "verdict": '
        + json_quote(String("PASS") if ok else String("FAIL"))
        + ', "shaft_sha256": '
        + json_quote(r1.dxf_sha256)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_orbitscan_metrology(extra_arg: String = "") -> String:
    """Run Umeyama SVD true-mm calibration, 2-pass flip ICP, 4-LED photometric stereo & M2-M8 CAD cleanup."""
    var mat_preset = MAT_STANDARD
    var mat_name = String("standard")
    if extra_arg == "macro":
        mat_preset = MAT_MACRO
        mat_name = String("macro")
    elif extra_arg == "xl_450":
        mat_preset = MAT_XL_450
        mat_name = String("xl_450")

    var mat = make_aruco_mat_layout(mat_preset)
    var true_rot = _rot_axis_angle(Vec3m(0.3, -0.5, 0.8), 0.72)
    var inv_rot = true_rot.transpose()
    var true_t = Vec3m(14.2, -23.7, 8.5)
    var dst_mm = List[Vec3m]()
    var src_sfm = List[Vec3m]()
    for i in range(len(mat.markers)):
        var mk = mat.markers[i]
        var q = Vec3m(mk.cx_mm, mk.cy_mm, 0.0 if (i % 3 != 0) else 6.0)
        dst_mm.append(q)
        src_sfm.append(inv_rot.mul_vec(q - true_t) * (1.0 / 37.5))
    var um = umeyama_similarity_solve(src_sfm, dst_mm, True)

    var pdf = export_aruco_mat_pdf(mat)
    var tmf = export_aruco_mat_3mf(mat)

    var pair = make_dual_pass_test_part()
    var stitch = orbitscan_flip_stitch(pair[0], pair[1])
    var srep = stitch[1]

    var fx = make_photometric_stereo_coin_fixture(32, 32, 0.5, 1.8)
    var ps = solve_photometric_stereo_4led(32, 32, 0.5, fx[0], fx[1], fx[2], fx[3], fx[4], fx[5])

    var scan = make_noisy_bracket_scan_fixture()
    var clean = orbitscan_cad_cleanup(scan)

    var ok = (
        um.ok
        and um.rmse_mm < 1.0e-5
        and len(pdf) > 4000
        and len(tmf) > 8000
        and srep.ok
        and ps.ok
        and clean.ok
        and len(clean.holes_rebored) == 2
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "orbitscan-metrology", "mat": '
        + json_quote(mat_name)
        + ', "umeyama_scale": '
        + _json_f64(um.scale)
        + ', "umeyama_rmse_mm": '
        + _json_f64(um.rmse_mm)
        + ', "flip_init_rmse_mm": '
        + _json_f64(srep.initial_rmse_mm)
        + ', "flip_final_rmse_mm": '
        + _json_f64(srep.final_rmse_mm)
        + ', "photometric_err_deg": '
        + _json_f64(ps.mean_normal_err_deg)
        + ', "relief_peak_mm": '
        + _json_f64(ps.peak_height_mm)
        + ', "rough_before_mm": '
        + _json_f64(clean.roughness_before_mm)
        + ', "rough_after_mm": '
        + _json_f64(clean.roughness_after_mm)
        + ', "holes_rebored": '
        + String(len(clean.holes_rebored))
        + ', "mat_pdf_bytes": '
        + String(len(pdf))
        + ', "mat_3mf_bytes": '
        + String(len(tmf))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_orbitscan_printkit(extra_arg: String = "") -> String:
    """Run 14-printer 0/45-deg diagonal bed-fit & multi-plate .3mf AutoRig kit packer."""
    var printers = get_orbitscan_printer_profiles()
    var chosen_idx = 2  # Creality Ender-3 V3 (220x220x250) demonstrates 45-deg diagonal arm fit
    if extra_arg.byte_length() > 0:
        for i in range(len(printers)):
            if printers[i].id == extra_arg:
                chosen_idx = i
                break
    var kit = make_autorig_compact_kit_parts()
    var pack = orbitscan_pack_print_kit(printers[chosen_idx], kit)
    var plate0 = export_print_kit_3mf(pack, 0)
    var ok = pack.ok and len(printers) == 14 and len(plate0) > 1000
    var errors = 0 if ok else 1
    return (
        '{"command": "orbitscan-printkit", "printer_count": '
        + String(len(printers))
        + ', "printer": '
        + json_quote(pack.printer_id)
        + ', "bed_mm": "'
        + String(Int(pack.bed_x_mm)) + "x" + String(Int(pack.bed_y_mm)) + "x" + String(Int(pack.bed_z_mm))
        + '", "plates_used": '
        + String(pack.plates_used)
        + ', "diagonal_45_used": '
        + String(pack.diagonal_45_used)
        + ', "unplaceable": '
        + String(pack.unplaceable_parts)
        + ', "utilization_pct": '
        + _json_f64(pack.bed_utilization_pct)
        + ', "plate0_3mf_bytes": '
        + String(len(plate0))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_map_pmtiles_demo() -> String:
    """Run PMTiles v3 Hilbert codec + MVT v2.1 protobuf round-trip + Terrarium elevation decode."""
    var mvt_bytes = mvt_encode_tile(make_sample_city_mvt_layers())
    var recs = List[PmTileRecord]()
    recs.append(PmTileRecord(14, 14547, 6451, mvt_bytes.copy()))
    recs.append(PmTileRecord(12, 3636, 1612, mvt_bytes.copy()))
    recs.append(PmTileRecord(0, 0, 0, mvt_bytes.copy()))

    var archive = pmtiles_write_archive(recs)
    var hdr = pmtiles_parse_header(archive)
    var hit = pmtiles_lookup_tile(archive, 14, 14547, 6451)
    var decoded = mvt_decode_tile(hit[0])
    var tid = pmtiles_zxy_to_id(14, 14547, 6451)
    var inv = pmtiles_id_to_zxy(tid)

    # Terrarium 8x8 relief decode
    var rgb = List[UInt8](capacity=8 * 8 * 3)
    for y in range(8):
        for x in range(8):
            var c = encode_terrarium_rgb(1200.0 - Float64((x - 4) * (x - 4) + (y - 4) * (y - 4)) * 35.0)
            rgb.append(c[0]); rgb.append(c[1]); rgb.append(c[2])
    var grid = decode_relief_grid(rgb, 8, 8, 30.0, False)

    var hole_ok = (
        len(decoded) == 2
        and len(decoded[0].features) == 3
        and len(decoded[0].features[1].rings) == 2
        and decoded[0].features[1].rings[1].is_hole
    )
    var ok = (
        hdr.ok
        and hit[1]
        and inv[0] == 14 and inv[1] == 14547 and inv[2] == 6451
        and hole_ok
        and grid.max_elev_m > 1100.0
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "map-pmtiles-demo", "spec_version": '
        + String(Int(hdr.spec_version))
        + ', "hilbert_id": '
        + String(tid)
        + ', "archive_bytes": '
        + String(len(archive))
        + ', "mvt_bytes": '
        + String(len(mvt_bytes))
        + ', "mvt_layers": '
        + String(len(decoded))
        + ', "courtyard_hole": '
        + _json_bool(hole_ok)
        + ', "relief_max_m": '
        + _json_f64(grid.max_elev_m)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_map_frame_plan() -> String:
    """Run Globe-to-Flat Unroll + viewport tile planner + pyramid fallback + priority label collision solver."""
    var mc = mercator_from_latlon(35.4540, 139.6380)
    var cx = Int(mc[0] * Float64(1 << 14))
    var cy = Int(mc[1] * Float64(1 << 14))
    var loaded = List[UInt64]()
    loaded.append(pmtiles_zxy_to_id(14, cx, cy))
    loaded.append(pmtiles_zxy_to_id(12, cx >> 2, cy >> 2))
    loaded.append(pmtiles_zxy_to_id(0, 0, 0))

    var plan = plan_map_frame_tiles(35.4540, 139.6380, 14, 1, loaded)
    var p_globe = project_globe_unroll(35.4540, 149.6380, 35.4540, 139.6380, 2.0, 0.0)
    var p_flat = project_globe_unroll(35.4540, 149.6380, 35.4540, 139.6380, 14.0, 0.0)

    var sched = TileLoadScheduler(1000, 16000)
    var d1 = sched.record_failure(pmtiles_zxy_to_id(14, cx + 1, cy), 1000)
    var d2 = sched.record_failure(pmtiles_zxy_to_id(14, cx + 1, cy), 2000)
    var freed = sched.network_returned(2500)

    var cands = List[LabelCandidate]()
    cands.append(LabelCandidate("Minor Alley", 305.0, 202.0, 90.0, 18.0, 10))
    cands.append(LabelCandidate("Minato Mirai", 300.0, 200.0, 110.0, 20.0, 100))
    cands.append(LabelCandidate("Bayfront Ave", 520.0, 240.0, 100.0, 18.0, 60))
    cands.append(LabelCandidate("Harbor Park", 525.0, 244.0, 95.0, 18.0, 30))
    cands.append(LabelCandidate("Ferry Pier", 180.0, 420.0, 86.0, 18.0, 50, True))
    var col = solve_label_collisions(cands, 4.0)

    var ok = (
        len(plan.tiles) == 9
        and plan.missing == 0
        and plan.direct_hits == 1
        and plan.fallback_hits == 8
        and p_globe.unroll_t == 0.0
        and p_flat.unroll_t == 1.0
        and d1 == 1000 and d2 == 2000 and freed == 1
        and col.ok and col.overlaps_verified == 0 and col.placed_count == 3
    )
    var errors = 0 if ok else 1
    return (
        '{"command": "map-frame-plan", "planned_tiles": '
        + String(len(plan.tiles))
        + ', "direct_hits": '
        + String(plan.direct_hits)
        + ', "fallback_hits": '
        + String(plan.fallback_hits)
        + ', "missing_tiles": '
        + String(plan.missing)
        + ', "labels_placed": '
        + String(col.placed_count)
        + ', "labels_culled": '
        + String(col.culled_count)
        + ', "label_overlaps": '
        + String(col.overlaps_verified)
        + ', "backoff_ms": ['
        + String(d1) + ", " + String(d2)
        + '], "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _split_ws_tokens(s: String) -> List[String]:
    var toks = List[String]()
    var cur = String("")
    var n = s.byte_length()
    for i in range(n):
        var ch = s[byte=i]
        if ch == " " or ch == "\t" or ch == "\n" or ch == "\r":
            if cur.byte_length() > 0:
                toks.append(cur)
                cur = String("")
        else:
            cur += ch
    if cur.byte_length() > 0:
        toks.append(cur)
    return toks^


def _parse_nonneg_int(s: String, default_val: Int) -> Int:
    var b = s.as_bytes()
    if len(b) == 0:
        return default_val
    var val = 0
    for i in range(len(b)):
        var c = b[i]
        if c < UInt8(48) or c > UInt8(57):
            return default_val
        val = val * 10 + Int(c - UInt8(48))
    return val


def _cmd_mojo_wgsl(extra_arg: String = "") -> String:
    """Compile Pure-Mojo 1.3 GPU shader source into validated WebGPU WGSL + SPIR-V parity + optional bundle/report files."""
    var src: String
    var preset: String
    var opt_level: Int = 3
    var out_wgsl_path = String("")
    var out_layout_path = String("")
    var out_spirv_path = String("")
    var out_report_path = String("")
    var out_ts_path = String("")
    var out_mojo_bind_path = String("")
    var incremental_dir = String("")
    var watch_dir = String("")
    var watch_out_dir = String("")
    var watch_max_events: Int = 1
    var watch_timeout_ms: Int = 250
    var verify_vulkan = False
    var verify_vulkan_dispatch = False
    var verify_vulkan_gfx = False
    var ssa_analyze = False
    var src_arg = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--list-presets":
            return '{"command": "mojo-wgsl", "presets": ["raymarch", "compute", "texture_pbr", "workgroup_reduce"], "count": 4, "errors": 0, "ok": true}'
        elif tok == "--opt" and ti + 1 < len(toks):
            var ov = toks[ti + 1]
            if ov == "0":
                opt_level = 0
            elif ov == "1":
                opt_level = 1
            elif ov == "2":
                opt_level = 2
            else:
                opt_level = 3
            ti += 2
        elif tok == "--out" and ti + 1 < len(toks):
            out_wgsl_path = toks[ti + 1]
            ti += 2
        elif tok == "--emit-layout" and ti + 1 < len(toks):
            out_layout_path = toks[ti + 1]
            ti += 2
        elif tok == "--emit-spirv" and ti + 1 < len(toks):
            out_spirv_path = toks[ti + 1]
            ti += 2
        elif tok == "--emit-report" and ti + 1 < len(toks):
            out_report_path = toks[ti + 1]
            ti += 2
        elif tok == "--emit-ts" and ti + 1 < len(toks):
            out_ts_path = toks[ti + 1]
            ti += 2
        elif tok == "--emit-mojo-bindings" and ti + 1 < len(toks):
            out_mojo_bind_path = toks[ti + 1]
            ti += 2
        elif tok == "--incremental" and ti + 1 < len(toks):
            incremental_dir = toks[ti + 1]
            ti += 2
        elif tok == "--watch" and ti + 1 < len(toks):
            watch_dir = toks[ti + 1]
            ti += 2
        elif tok == "--out-dir" and ti + 1 < len(toks):
            watch_out_dir = toks[ti + 1]
            ti += 2
        elif tok == "--max-events" and ti + 1 < len(toks):
            watch_max_events = _parse_nonneg_int(toks[ti + 1], 1)
            ti += 2
        elif tok == "--timeout-ms" and ti + 1 < len(toks):
            watch_timeout_ms = _parse_nonneg_int(toks[ti + 1], 250)
            ti += 2
        elif tok == "--verify-vulkan":
            verify_vulkan = True
            ti += 1
        elif tok == "--verify-vulkan-compute":
            verify_vulkan = True
            verify_vulkan_dispatch = True
            ti += 1
        elif tok == "--verify-vulkan-gfx":
            verify_vulkan_gfx = True
            ti += 1
        elif tok == "--ssa-analyze":
            ssa_analyze = True
            ti += 1
        elif tok == "--check-spirv":
            ti += 1
        elif tok == "--preset" and ti + 1 < len(toks):
            src_arg = toks[ti + 1]
            ti += 2
        else:
            src_arg = tok
            ti += 1

    if watch_dir.byte_length() > 0:
        var eff_out_dir = watch_out_dir if watch_out_dir.byte_length() > 0 else watch_dir
        var wr = watch_shader_directory_inotify(
            watch_dir, eff_out_dir, opt_level, watch_max_events, watch_timeout_ms
        )
        return (
            '{"command": "mojo-wgsl", "mode": "watch", '
            + format_watch_report_json(wr)
            + "}"
        )

    if incremental_dir.byte_length() > 0:
        if (
            src_arg.byte_length() == 0
            or src_arg == "raymarch"
            or src_arg == "compute"
            or src_arg == "texture_pbr"
            or src_arg == "workgroup_reduce"
        ):
            return '{"command": "mojo-wgsl", "error": "incremental_requires_file_path", "errors": 1, "ok": false}'
        var inc = compile_shader_bundle_incremental(src_arg, incremental_dir, opt_level)
        var inc_errs = 0 if inc.ok else 1
        return (
            '{"command": "mojo-wgsl", "source": '
            + json_quote(src_arg)
            + ', "out_dir": '
            + json_quote(incremental_dir)
            + ', "cache_hit": '
            + _json_bool(inc.cache_hit)
            + ', "content_hash": '
            + json_quote(inc.content_hash)
            + ', "wgsl_bytes": '
            + String(inc.wgsl_bytes)
            + ', "spv_bytes": '
            + String(inc.spv_bytes)
            + ', "ts_bytes": '
            + String(inc.ts_bytes)
            + ', "error": '
            + json_quote(inc.error)
            + ', "errors": '
            + String(inc_errs)
            + ', "ok": '
            + _json_bool(inc.ok)
            + "}"
        )

    var is_file_src = False
    if src_arg == "compute":
        src = sample_mojo_compute_particle_shader()
        preset = String("compute")
    elif src_arg == "texture_pbr":
        src = sample_mojo_texture_pbr_shader()
        preset = String("texture_pbr")
    elif src_arg == "workgroup_reduce":
        src = sample_mojo_workgroup_reduce_shader()
        preset = String("workgroup_reduce")
    elif src_arg == "raymarch" or src_arg.byte_length() == 0:
        src = sample_mojo_pbr_raymarch_shader()
        preset = String("raymarch")
    else:
        var raw = read_bytes(src_arg)
        if len(raw) == 0:
            return '{"command": "mojo-wgsl", "source": ' + json_quote(src_arg) + ', "error": "file_read_failed", "errors": 1, "ok": false}'
        src = String(unsafe_from_utf8=raw)
        preset = src_arg
        is_file_src = True

    if ("from " in src) and (" import " in src):
        var search_dir = parent_directory(src_arg) if is_file_src else String("")
        var linked = link_mojo_shader_modules(src, search_dir)
        if not linked.ok:
            var lerr = linked.errors[0] if len(linked.errors) > 0 else String("shader_link_failed")
            return (
                '{"command": "mojo-wgsl", "preset": '
                + json_quote(preset)
                + ', "error": '
                + json_quote(lerr)
                + ', "errors": '
                + String(max(1, len(linked.errors)))
                + ', "ok": false}'
            )
        src = linked.linked_mojo

    var r = compile_mojo_shader_to_wgsl(src, opt_level)
    var r_comp = compile_mojo_shader_to_wgsl(sample_mojo_compute_particle_shader(), opt_level)
    var parity = verify_wgsl_spirv_cross_target_parity(
        r.entry_points,
        r.uniforms_emitted,
        r.ok,
        r.primary_uniform_bytes,
        r.uses_texture_sampler,
        r.uses_workgroup_mem,
        r.wgsl,
    )
    var write_res = write_shader_bundle_files(out_wgsl_path, out_layout_path, r.wgsl, r.bind_group_json)
    var wgsl_written = write_res[0]
    var layout_written = write_res[1]
    var spv_written = False
    if out_spirv_path.byte_length() > 0:
        spv_written = write_spirv_binary_file(out_spirv_path, parity.primary_spirv_words)
    var ts_written = False
    var mojo_bindings_written = False
    if out_ts_path.byte_length() > 0 or out_mojo_bind_path.byte_length() > 0:
        var ts_code = generate_ts_host_bindings(r.bind_group_json, preset) if out_ts_path.byte_length() > 0 else String("")
        var mojo_bind_code = generate_mojo_host_bindings(r.bind_group_json, preset) if out_mojo_bind_path.byte_length() > 0 else String("")
        var bind_res = write_host_binding_files(out_ts_path, out_mojo_bind_path, ts_code, mojo_bind_code)
        ts_written = bind_res[0]
        mojo_bindings_written = bind_res[1]
    var write_ok = True
    if out_wgsl_path.byte_length() > 0 and not wgsl_written:
        write_ok = False
    if out_layout_path.byte_length() > 0 and not layout_written:
        write_ok = False
    if out_spirv_path.byte_length() > 0 and not spv_written:
        write_ok = False
    if out_ts_path.byte_length() > 0 and not ts_written:
        write_ok = False
    if out_mojo_bind_path.byte_length() > 0 and not mojo_bindings_written:
        write_ok = False

    var report_prefix = (
        '{"command": "mojo-wgsl", "preset": '
        + json_quote(preset)
        + ', "opt_level": '
        + String(r.opt_level)
        + ', "lines_in": '
        + String(r.lines_in)
        + ', "lines_out": '
        + String(r.lines_out)
        + ', "entry_points": '
        + String(len(r.entry_points))
        + ', "structs": '
        + String(r.structs_emitted)
        + ', "uniforms": '
        + String(r.uniforms_emitted)
        + ', "licm_hoisted": '
        + String(r.licm_hoisted)
        + ', "inlined": '
        + String(r.inlined_calls)
        + ', "unrolled": '
        + String(r.unrolled_loops)
        + ', "dead_fns_pruned": '
        + String(r.dead_fns_pruned)
        + ', "dead_consts_pruned": '
        + String(r.dead_consts_pruned)
        + ', "fma_fused": '
        + String(r.fma_fused)
        + ', "saturate_opts": '
        + String(r.saturate_opts)
        + ', "pruned": '
        + String(r.dead_branches_pruned)
        + ', "strength_opts": '
        + String(r.strength_reductions)
        + ', "layout_warnings": '
        + String(len(r.layout_warnings))
        + ', "alu_savings_pct": '
        + _json_f64(r.est_alu_savings_pct)
        + ', "est_vgprs": '
        + String(r.est_vgprs)
        + ', "workgroup_bytes": '
        + String(r.workgroup_bytes)
        + ', "est_occupancy_pct": '
        + _json_f64(r.est_occupancy_pct)
        + ', "methods_lowered": '
        + String(r.methods_lowered)
        + ', "generics_monomorphized": '
        + String(r.generics_monomorphized)
        + ', "ssa_gvn_rewritten": '
        + String(r.ssa_gvn_rewritten)
        + ', "ssa_dce_removed": '
        + String(r.ssa_dce_removed)
        + ', "ssa_multi_inlined": '
        + String(r.ssa_multi_inlined)
        + ', "wgsl_bytes": '
        + String(r.wgsl.byte_length())
        + ', "compute_ok": '
        + _json_bool(r_comp.ok)
        + ", "
        + format_bundle_parity_json(parity)
        + ', "wgsl_written": '
        + _json_bool(wgsl_written)
        + ', "layout_written": '
        + _json_bool(layout_written)
        + ', "spv_written": '
        + _json_bool(spv_written)
        + ', "ts_written": '
        + _json_bool(ts_written)
        + ', "mojo_bindings_written": '
        + _json_bool(mojo_bindings_written)
    )

    var vk_ok = True
    if verify_vulkan:
        var primary_stage = String("compute")
        var primary_entry = String("main")
        for ei in range(len(r.entry_points)):
            var ep = r.entry_points[ei]
            var col = ep.find(":").or_else(-1)
            var st = String(ep[byte=0:col]) if col > 0 else ep
            var en = String(ep[byte=col + 1:]) if col > 0 else String("main")
            if st == "fragment" or st == "compute" or ei == 0:
                primary_stage = st
                primary_entry = en
        if verify_vulkan_dispatch and primary_stage == "compute":
            var vk_rep = run_vulkan_compute_spv_and_verify(
                parity.primary_spirv_words,
                List[Float32](),
                List[Float32](),
                primary_entry,
            )
            report_prefix += ", " + format_vulkan_exec_json(vk_rep)
            if vk_rep.vulkan_available and not vk_rep.parity_ok:
                vk_ok = False
        else:
            var vk_rep = verify_spirv_module_on_vulkan(
                parity.primary_spirv_words, primary_stage, primary_entry
            )
            report_prefix += ", " + format_vulkan_exec_json(vk_rep)
            if vk_rep.vulkan_available and not vk_rep.parity_ok:
                vk_ok = False

    var vk_gfx_ok = True
    if verify_vulkan_gfx:
        var v_spv = compile_wgsl_body_to_spirv(
            "vertex",
            r.wgsl,
            r.uniforms_emitted,
            r.primary_uniform_bytes,
            r.uses_texture_sampler,
            r.uses_workgroup_mem,
        )
        var f_spv = compile_wgsl_body_to_spirv(
            "fragment",
            r.wgsl,
            r.uniforms_emitted,
            r.primary_uniform_bytes,
            r.uses_texture_sampler,
            r.uses_workgroup_mem,
        )
        var gfx_ubo = List[Float32]()
        gfx_ubo.append(Float32(1.0))
        gfx_ubo.append(Float32(1.0))
        gfx_ubo.append(Float32(0.5))
        gfx_ubo.append(Float32(0.5))
        var gfx_rep = run_vulkan_graphics_spv_and_verify(
            v_spv[0], f_spv[0], gfx_ubo, 64, 64
        )
        report_prefix += ", " + format_vulkan_gfx_json(gfx_rep)
        if not gfx_rep.parity_ok:
            vk_gfx_ok = False

    var ssa_ok = True
    if ssa_analyze:
        var ssa_rep = analyze_wgsl_with_ssa_ir(r.wgsl)
        var ssa_uniformity_ok = len(ssa_rep.uniformity_violations) == 0
        report_prefix += (
            ', "ssa_gvn": '
            + String(ssa_rep.gvn_eliminated)
            + ', "ssa_dce": '
            + String(ssa_rep.cfg_dce_eliminated)
            + ', "ssa_uniformity_ok": '
            + _json_bool(ssa_uniformity_ok)
        )
        if not ssa_uniformity_ok:
            ssa_ok = False

    var base_ok = r.ok and r_comp.ok and parity.parity_ok and write_ok and vk_ok and vk_gfx_ok and ssa_ok
    var report_written = False
    if out_report_path.byte_length() > 0:
        var base_errors = 0 if base_ok else max(1, len(r.errors))
        var candidate_report = (
            report_prefix
            + ', "report_written": true, "errors": '
            + String(base_errors)
            + ', "ok": '
            + _json_bool(base_ok)
            + "}"
        )
        var raw_rep = candidate_report.as_bytes()
        var rep_bytes = List[UInt8](capacity=len(raw_rep))
        for ri in range(len(raw_rep)):
            rep_bytes.append(raw_rep[ri])
        report_written = write_bytes(out_report_path, rep_bytes)
        if report_written:
            return candidate_report
        var fail_errors = max(1, len(r.errors))
        return (
            report_prefix
            + ', "report_written": false, "errors": '
            + String(fail_errors)
            + ', "ok": false}'
        )

    var errors = 0 if base_ok else max(1, len(r.errors))
    return (
        report_prefix
        + ', "report_written": '
        + _json_bool(report_written)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(base_ok)
        + "}"
    )


def _cmd_threert_hybrid(extra_arg: String = "") -> String:
    """Run ThreeRT-parity Flat Scene-Packet Bridge, CIELAB dE76 & Hybrid RT vs Raster benchmark."""
    var scene_name = String("porcelain_gallery")
    var merge_by_mat = False
    var ray_scale = String("full")
    var sampling = String("sobol")
    var verify_vk = False

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--merged":
            merge_by_mat = True
            ti += 1
        elif tok == "--verify-vulkan":
            verify_vk = True
            ti += 1
        elif tok == "--ray-scale" and ti + 1 < len(toks):
            ray_scale = toks[ti + 1]
            ti += 2
        elif tok == "--sampling" and ti + 1 < len(toks):
            sampling = toks[ti + 1]
            ti += 2
        else:
            scene_name = tok
            ti += 1

    if scene_name == "all":
        var scenes = List[String]()
        scenes.append("porcelain_gallery")
        scenes.append("solar_orrery")
        scenes.append("neon_circuit")
        scenes.append("kaleido_orbs")
        var items = String("[")
        var all_ok = True
        for si in range(len(scenes)):
            if si > 0:
                items += ", "
            var do_merge = merge_by_mat or (scenes[si] == "kaleido_orbs")
            var rep = run_threert_hybrid_benchmark(
                scenes[si], 32, 24, do_merge, ray_scale, sampling, verify_vk and (si == 0)
            )
            if not rep.ok:
                all_ok = False
            items += format_threert_bench_json(rep)
        items += "]"
        var errs = 0 if all_ok else 1
        return (
            '{"command": "threert-hybrid", "mode": "all", "scenes": '
            + items
            + ', "count": 4, "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(all_ok)
            + "}"
        )

    var rep = run_threert_hybrid_benchmark(
        scene_name, 32, 24, merge_by_mat, ray_scale, sampling, verify_vk
    )
    var errs = 0 if rep.ok else 1
    var body = format_threert_bench_json(rep)
    # Inject command & errors wrapper cleanly by stripping outer braces of body
    var inner = body
    if body.byte_length() >= 2 and body[byte=0] == "{" and body[byte=body.byte_length() - 1] == "}":
        inner = String(body[byte=1 : body.byte_length() - 1])
    return (
        '{"command": "threert-hybrid", '
        + inner
        + ', "errors": '
        + String(errs)
        + "}"
    )


def _cmd_cad_agent(extra_arg: String = "") -> String:
    """Run CADIO-parity Pure-Mojo Co-Edit CAD Agent Session, Motor-Plate Fit Test & E1-E4 Evidence Suite."""
    var mode = String("all")
    var work_dir = String("/tmp/flint_cad_agent_cli_demo")
    var custom_dir = False

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            work_dir = toks[ti + 1]
            custom_dir = True
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "demo":
        var demo_json = run_cadio_agent_demo(work_dir)
        if not custom_dir:
            _ = remove_file(work_dir + "/cadio_demo_plate.stl")
            _ = remove_file(work_dir + "/cadio_demo_plate.cadio")
        var ok = '"all_ok":true' in demo_json
        var errs = 0 if ok else 1
        return (
            '{"command": "cad-agent", "mode": "demo", "report": '
            + demo_json
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "fit-test":
        var fit_json = run_motor_plate_fit_suite()
        var ok = '"all_ok":true' in fit_json
        var errs = 0 if ok else 1
        return (
            '{"command": "cad-agent", "mode": "fit-test", "report": '
            + fit_json
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "e1-e4":
        var ev_json = run_e1_e4_evidence_suite()
        var ok = '"all_ok":true' in ev_json
        var errs = 0 if ok else 1
        return (
            '{"command": "cad-agent", "mode": "e1-e4", "report": '
            + ev_json
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "tools":
        var sess = CadAgentSession()
        var resp = sess.call("tools.list", "{}")
        var ok = resp.ok and ('"verbs"' in resp.result_json)
        var errs = 0 if ok else 1
        return (
            '{"command": "cad-agent", "mode": "tools", "result": '
            + resp.result_json
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var demo_json = run_cadio_agent_demo(work_dir)
        if not custom_dir:
            _ = remove_file(work_dir + "/cadio_demo_plate.stl")
            _ = remove_file(work_dir + "/cadio_demo_plate.cadio")
        var fit_json = run_motor_plate_fit_suite()
        var ev_json = run_e1_e4_evidence_suite()
        var sess = CadAgentSession()
        var tools_resp = sess.call("tools.list", "{}")
        var demo_ok = '"all_ok":true' in demo_json
        var fit_ok = '"all_ok":true' in fit_json
        var ev_ok = '"all_ok":true' in ev_json
        var tools_ok = tools_resp.ok and ('"verbs"' in tools_resp.result_json)
        var ok = demo_ok and fit_ok and ev_ok and tools_ok
        var errs = 0 if ok else 1
        return (
            '{"command": "cad-agent", "mode": "all", "demo": '
            + demo_json
            + ', "fit_test": '
            + fit_json
            + ', "e1_e4": '
            + ev_json
            + ', "tools_ok": '
            + _json_bool(tools_ok)
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "cad-agent", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_neko_anim(extra_arg: String = "") -> String:
    """Run Neko-Animator-parity Pure-Mojo 2-Bone IK, Timeline Pinning, 8 Ninja Presets, GLB Baker & MCP Suite."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "demo":
        var rep = run_neko_anim_demo(out_dir)
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "neko-anim", "mode": "demo", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "presets":
        var rep = run_neko_anim_presets_suite()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "neko-anim", "mode": "presets", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "agent":
        var rep = run_neko_anim_agent_demo()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "neko-anim", "mode": "agent", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var demo_json = run_neko_anim_demo(out_dir)
        var presets_json = run_neko_anim_presets_suite()
        var agent_json = run_neko_anim_agent_demo()
        var ok = (
            ('"all_ok":true' in demo_json)
            and ('"all_ok":true' in presets_json)
            and ('"all_ok":true' in agent_json)
        )
        var errs = 0 if ok else 1
        return (
            '{"command": "neko-anim", "mode": "all", "demo": '
            + demo_json
            + ', "presets": '
            + presets_json
            + ', "agent": '
            + agent_json
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "neko-anim", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_uspace_stream(extra_arg: String = "") -> String:
    """Run clean-room Uspace-parity Pure-Mojo StreamLink, Dual-Stream Mask, Causal Voxel Fusion & 3-State Spatial QA."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "demo":
        var rep = run_uspace_stream_demo(out_dir)
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "uspace-stream", "mode": "demo", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "streamlink":
        var rep = run_uspace_mask_streamlink_suite()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "uspace-stream", "mode": "streamlink", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "qa":
        var rep = run_uspace_qa_benchmark()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "uspace-stream", "mode": "qa", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var demo_json = run_uspace_stream_demo(out_dir)
        var sl_json = run_uspace_mask_streamlink_suite()
        var qa_json = run_uspace_qa_benchmark()
        var ok = (
            ('"all_ok":true' in demo_json)
            and ('"all_ok":true' in sl_json)
            and ('"all_ok":true' in qa_json)
        )
        var errs = 0 if ok else 1
        return (
            '{"command": "uspace-stream", "mode": "all", "demo": '
            + demo_json
            + ', "streamlink": '
            + sl_json
            + ', "qa": '
            + qa_json
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "uspace-stream", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_vibe_qa(extra_arg: String = "") -> String:
    """Run OpenVibeModel-parity Pure-Mojo quad-mesh tri-state QA, rear-profile, pose rigidity & studio lock."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "quad":
        var rep = run_vibe_quad_audit_demo()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "vibe-qa", "mode": "quad", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "rear":
        var rep = run_vibe_rear_profile_demo()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "vibe-qa", "mode": "rear", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "pose":
        var rep = run_vibe_pose_audit_demo()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "vibe-qa", "mode": "pose", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "studio":
        var rep = run_vibe_studio_lock_demo(out_dir)
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "vibe-qa", "mode": "studio", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_vibe_model_full_suite(out_dir)
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "vibe-qa", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "vibe-qa", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_luxcore_pt(extra_arg: String = "") -> String:
    """Run clean-room Apache-2.0 Pure-Mojo LuxCore spectral, BIDIRVM/PhotonGI, Woodcock volume & Light-Group pipeline suites."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "spectral":
        var rep = run_luxcore_spectral_suite()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "luxcore-pt", "mode": "spectral", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "bidir" or mode == "photongi":
        var rep = run_luxcore_bidir_photongi_suite()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "luxcore-pt", "mode": "bidir", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "volumes":
        var rep = run_luxcore_volumes_suite()
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "luxcore-pt", "mode": "volumes", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "pipeline":
        var rep = run_luxcore_pipeline_suite(out_dir)
        var ok = '"all_ok":true' in rep
        var errs = 0 if ok else 1
        return (
            '{"command": "luxcore-pt", "mode": "pipeline", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_luxcore_full_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "luxcore-pt", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "luxcore-pt", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_mitsuba_diff(extra_arg: String = "") -> String:
    """Run clean-room Pure-Mojo Mitsuba 3 PRB, Projective silhouettes, LargeSteps, Mueller polarized & Jakob-Hanika suites."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "prb":
        var rep = run_mitsuba_prb_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "mitsuba-diff", "mode": "prb", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "projective":
        var rep = run_mitsuba_projective_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "mitsuba-diff", "mode": "projective", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "largesteps":
        var rep = run_mitsuba_largesteps_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "mitsuba-diff", "mode": "largesteps", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "polarized":
        var rep = run_polarized_mueller_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "mitsuba-diff", "mode": "polarized", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "spectral":
        var rep = run_mitsuba_spectral_volprim_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "mitsuba-diff", "mode": "spectral", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_mitsuba_full_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "mitsuba-diff", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "mitsuba-diff", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_appleseed_vfx(extra_arg: String = "") -> String:
    """Run clean-room MIT Pure-Mojo Appleseed LightTree, Kulla-Conty GGX/Hair, BSSRDF, Adaptive/Cryptomatte & MultiLens suites."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "lighttree":
        var rep = run_appleseed_lighttree_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "appleseed-vfx", "mode": "lighttree", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "ggx" or mode == "hair":
        var rep = run_appleseed_ggx_hair_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "appleseed-vfx", "mode": "ggx", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "bssrdf":
        var rep = run_appleseed_bssrdf_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "appleseed-vfx", "mode": "bssrdf", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "adaptive" or mode == "cryptomatte":
        var rep = run_adaptive_tile_and_cryptomatte_demo(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "appleseed-vfx", "mode": "adaptive", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "lens":
        var rep = run_multilens_optics_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "appleseed-vfx", "mode": "lens", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_appleseed_full_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "appleseed-vfx", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "appleseed-vfx", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_ospray_scivis(extra_arg: String = "") -> String:
    """Run clean-room Apache-2.0 Pure-Mojo Intel OSPRay SIMD-8, SciVis isosurfaces, SphericalQuad & Sort-Last suites."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "simd8":
        var rep = run_simd8_packet_parity_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "ospray-scivis", "mode": "simd8", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "isosurface" or mode == "clip":
        var rep = run_scivis_isosurface_clipping_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "ospray-scivis", "mode": "isosurface", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "squad" or mode == "quad":
        var rep = run_spherical_quad_sampling_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "ospray-scivis", "mode": "squad", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "sortlast" or mode == "mpi":
        var rep = run_distributed_sort_last_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "ospray-scivis", "mode": "sortlast", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_ospray_full_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "ospray-scivis", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "ospray-scivis", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_depth_pro2(extra_arg: String = "") -> String:
    """Run clean-room Pure-Mojo Depth Pro 2-parity FOV lock, buffered/causal-KV streaming & 16-bit/PLY export suites."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "fov":
        var rep = run_depthpro2_fov_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "depth-pro2", "mode": "fov", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "streaming" or mode == "buffered" or mode == "unbuffered":
        var rep = run_depthpro2_streaming_suite(mode)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "depth-pro2", "mode": "streaming", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "quant16":
        var rep = run_depthpro2_quant16_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "depth-pro2", "mode": "quant16", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_depthpro2_full_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "depth-pro2", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "depth-pro2", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_open3d_geom(extra_arg: String = "") -> String:
    """Run clean-room MIT Pure-Mojo Open3D FPFH/Symmetric-ICP, PoseGraph, TSDF & point-cloud/mesh filter suites."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "icp" or mode == "fpfh":
        var rep = run_open3d_fpfh_icp_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "open3d-geom", "mode": "icp", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "posegraph":
        var rep = run_open3d_posegraph_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "open3d-geom", "mode": "posegraph", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "tsdf":
        var rep = run_open3d_tsdf_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "open3d-geom", "mode": "tsdf", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "filters":
        var rep = run_open3d_filters_suite()
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "open3d-geom", "mode": "filters", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_open3d_full_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "open3d-geom", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "open3d-geom", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_sections_sdf(extra_arg: String = "") -> String:
    """Run clean-room MIT-0 Pure-Mojo Sections dual-distance SDF cutaway, metrology & NRRD0005 suites."""
    var mode = String("all")
    var out_dir = String("")

    var toks = _split_ws_tokens(extra_arg)
    var ti = 0
    while ti < len(toks):
        var tok = toks[ti]
        if tok == "--dir" and ti + 1 < len(toks):
            out_dir = toks[ti + 1]
            ti += 2
        else:
            mode = tok
            ti += 1

    if mode == "bearing":
        var rep = run_sections_object_suite(SEC_OBJ_BEARING, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "sections-sdf", "mode": "bearing", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "filter":
        var rep = run_sections_object_suite(SEC_OBJ_FILTER, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "sections-sdf", "mode": "filter", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "baseball":
        var rep = run_sections_object_suite(SEC_OBJ_BASEBALL, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "sections-sdf", "mode": "baseball", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    if mode == "all":
        var rep = run_sections_full_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "sections-sdf", "mode": "all", "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "sections-sdf", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_joe_higan(extra_arg: String = "") -> String:
    """Run Pure-Mojo Joe Higan 7-part stylized 3D bust builder, QA & .glb/.obj/.ppm exporter."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "bust" or mode == "export" or mode == "qa" or mode == "all":
        var rep = run_joe_higan_suite(out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "joe-higan", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "joe-higan", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_char_studio(extra_arg: String = "") -> String:
    """Run Flint 7-Pillar Character Studio (ECON, Gaussian Haircut, DECA, HaMeR, WHAM, Keemap & Vesper GLB)."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if (
        mode == "econ"
        or mode == "haircut"
        or mode == "deca"
        or mode == "hamer"
        or mode == "wham"
        or mode == "keemap"
        or mode == "export"
        or mode == "all"
    ):
        var rep = run_character_studio_mode("all" if mode == "export" else mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "char-studio", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "char-studio", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_merita_cleanup(extra_arg: String = "") -> String:
    """Run clean-room Pure-Mojo MeRiTA-parity rig-cleanup, monocular motion repair & living-head synthesis."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "garment" or mode == "motion" or mode == "head" or mode == "all":
        var rep = run_merita_mode(mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "merita-cleanup", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "merita-cleanup", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_sotai_body(extra_arg: String = "") -> String:
    """Run Flint Dual-LOD (16,704 PC / 3,500 Mobile) 93-Morph Shared Base Body & glTF 2.0 exporter."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "pc" or mode == "mobile" or mode == "qa" or mode == "all":
        var rep = run_sotai_mode("all" if mode == "qa" else mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "sotai-body", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "sotai-body", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_cv_qa(extra_arg: String = "") -> String:
    """Run Pure-Mojo OpenCV-parity 4-view autonomous visual QA, anomaly localization & rollback loop."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "checkup" or mode == "repair" or mode == "holdout" or mode == "peek" or mode == "sheet" or mode == "all":
        var rep = run_cv_qa_mode(mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "cv-qa", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "cv-qa", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_char_foundry(extra_arg: String) raises -> String:
    """Run Pure-Mojo Unified Character Foundry (GarmentCode 10-panel + Handcraft-64 + Kimodo + Mira GLB)."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "garment" or mode == "handcraft" or mode == "kimodo" or mode == "mira" or mode == "all":
        var rep = run_character_foundry_mode(mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "char-foundry", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "char-foundry", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_anime_pilot(extra_arg: String) raises -> String:
    """Run Pure-Mojo Anime Pilot (Curve Face + Tinted Toon + 6-Pace Gait + Knees + Coupled Springs + GLB)."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "face" or mode == "gait" or mode == "knees" or mode == "springs" or mode == "all":
        var rep = run_anime_pilot_mode(mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "anime-pilot", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "anime-pilot", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_gis_terrain(extra_arg: String) raises -> String:
    """Run Clean-Room Pure-Mojo GIS Terrain (SRTM/GeoTIFF DEM, SHP/OSM Drop-to-Terrain, Delaunay, Georender, GLB)."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "crs" or mode == "dem" or mode == "osm" or mode == "delaunay" or mode == "georender" or mode == "all":
        var rep = run_gis_terrain_mode(mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "gis-terrain", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "gis-terrain", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def _cmd_step_three_view(extra_arg: String) raises -> String:
    """Run Pure-Mojo STEP-to-Three-View GB/T 4458.4 First-Angle & Quote engineering drafting engine."""
    var mode = String("all")
    var out_dir = String("")
    var trimmed = extra_arg.strip()
    if trimmed.byte_length() > 0:
        var toks = trimmed.split(" ")
        var ti = 0
        while ti < len(toks):
            var tk = String(toks[ti].strip())
            if tk == "--dir" and ti + 1 < len(toks):
                out_dir = String(toks[ti + 1].strip())
                ti += 2
                continue
            if tk.byte_length() > 0 and not tk.startswith("--"):
                mode = tk
            ti += 1

    if mode == "quote" or mode == "professional" or mode == "all":
        var rep = run_step_three_view_mode(mode, out_dir)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        var errs = 0 if ok else 1
        return (
            '{"command": "step-three-view", "mode": '
            + json_quote(mode)
            + ', "report": '
            + rep
            + ', "errors": '
            + String(errs)
            + ', "ok": '
            + _json_bool(ok)
            + "}"
        )

    return (
        '{"command": "step-three-view", "mode": '
        + json_quote(mode)
        + ', "error": "unknown_mode", "errors": 1, "ok": false}'
    )


def cad_v6_supported_commands() -> List[String]:
    """Return the canonical list of 57 supported Flint v6 CAD CLI subcommands."""
    var cmds = List[String]()
    cmds.append("info")
    cmds.append("gcs-demo")
    cmds.append("fillet-demo")
    cmds.append("ap242-demo")
    cmds.append("gpu-bench")
    cmds.append("boolean-demo")
    cmds.append("feature-tree-demo")
    cmds.append("hlr-demo")
    cmds.append("shapefix-demo")
    cmds.append("step-import")
    cmds.append("sweep-demo")
    cmds.append("fillet-solid-demo")
    cmds.append("shell-solid-demo")
    cmds.append("shells-demo")
    cmds.append("step-assembly")
    cmds.append("curved-hlr")
    cmds.append("cells-demo")
    cmds.append("var-fillet-demo")
    cmds.append("plate-fill-demo")
    cmds.append("iges-pmi-demo")
    cmds.append("sheet-metal-demo")
    cmds.append("export-3mf-demo")
    cmds.append("joints-pdf-demo")
    cmds.append("polybrush-demo")
    cmds.append("hair-groom-demo")
    cmds.append("sculpt-clay-demo")
    cmds.append("print-prep-demo")
    cmds.append("taper-inspect")
    cmds.append("taper-deliver")
    cmds.append("saturn-draft")
    cmds.append("saturn-oqa")
    cmds.append("orbitscan-metrology")
    cmds.append("orbitscan-printkit")
    cmds.append("map-pmtiles-demo")
    cmds.append("map-frame-plan")
    cmds.append("mojo-wgsl")
    cmds.append("threert-hybrid")
    cmds.append("cad-agent")
    cmds.append("neko-anim")
    cmds.append("uspace-stream")
    cmds.append("vibe-qa")
    cmds.append("luxcore-pt")
    cmds.append("mitsuba-diff")
    cmds.append("appleseed-vfx")
    cmds.append("ospray-scivis")
    cmds.append("depth-pro2")
    cmds.append("open3d-geom")
    cmds.append("sections-sdf")
    cmds.append("joe-higan")
    cmds.append("char-studio")
    cmds.append("merita-cleanup")
    cmds.append("sotai-body")
    cmds.append("cv-qa")
    cmds.append("char-foundry")
    cmds.append("anime-pilot")
    cmds.append("gis-terrain")
    cmds.append("step-three-view")
    return cmds^


def run_cad_v6_command(cmd: String, extra_arg: String = "") raises -> String:
    """Dispatch a Flint v6 CAD CLI subcommand and return compact JSON output."""
    if cmd == "info":
        return _cmd_info()
    if cmd == "gcs-demo":
        return _cmd_gcs_demo()
    if cmd == "fillet-demo":
        return _cmd_fillet_demo()
    if cmd == "ap242-demo":
        return _cmd_ap242_demo()
    if cmd == "gpu-bench":
        return _cmd_gpu_bench()
    if cmd == "boolean-demo":
        return _cmd_boolean_demo()
    if cmd == "feature-tree-demo":
        return _cmd_feature_tree_demo()
    if cmd == "hlr-demo":
        return _cmd_hlr_demo()
    if cmd == "shapefix-demo":
        return _cmd_shapefix_demo()
    if cmd == "step-import":
        return _cmd_step_import(extra_arg)
    if cmd == "sweep-demo":
        return _cmd_sweep_demo()
    if cmd == "fillet-solid-demo":
        return _cmd_fillet_solid_demo()
    if cmd == "shell-solid-demo":
        return _cmd_shell_solid_demo()
    if cmd == "shells-demo":
        return _cmd_shells_demo()
    if cmd == "step-assembly":
        return _cmd_step_assembly(extra_arg)
    if cmd == "curved-hlr":
        return _cmd_curved_hlr()
    if cmd == "cells-demo":
        return _cmd_cells_demo()
    if cmd == "var-fillet-demo":
        return _cmd_var_fillet_demo()
    if cmd == "plate-fill-demo":
        return _cmd_plate_fill_demo()
    if cmd == "iges-pmi-demo":
        return _cmd_iges_pmi_demo(extra_arg)
    if cmd == "sheet-metal-demo":
        return _cmd_sheet_metal_demo()
    if cmd == "export-3mf-demo":
        return _cmd_export_3mf_demo()
    if cmd == "joints-pdf-demo":
        return _cmd_joints_pdf_demo()
    if cmd == "polybrush-demo":
        return _cmd_polybrush_demo()
    if cmd == "hair-groom-demo":
        return _cmd_hair_groom_demo()
    if cmd == "sculpt-clay-demo":
        return _cmd_sculpt_clay_demo()
    if cmd == "print-prep-demo":
        return _cmd_print_prep_demo()
    if cmd == "taper-inspect":
        return _cmd_taper_inspect(extra_arg)
    if cmd == "taper-deliver":
        return _cmd_taper_deliver(extra_arg)
    if cmd == "saturn-draft":
        return _cmd_saturn_draft(extra_arg)
    if cmd == "saturn-oqa":
        return _cmd_saturn_oqa(extra_arg)
    if cmd == "orbitscan-metrology":
        return _cmd_orbitscan_metrology(extra_arg)
    if cmd == "orbitscan-printkit":
        return _cmd_orbitscan_printkit(extra_arg)
    if cmd == "map-pmtiles-demo":
        return _cmd_map_pmtiles_demo()
    if cmd == "map-frame-plan":
        return _cmd_map_frame_plan()
    if cmd == "mojo-wgsl":
        return _cmd_mojo_wgsl(extra_arg)
    if cmd == "threert-hybrid":
        return _cmd_threert_hybrid(extra_arg)
    if cmd == "cad-agent":
        return _cmd_cad_agent(extra_arg)
    if cmd == "neko-anim":
        return _cmd_neko_anim(extra_arg)
    if cmd == "uspace-stream":
        return _cmd_uspace_stream(extra_arg)
    if cmd == "vibe-qa":
        return _cmd_vibe_qa(extra_arg)
    if cmd == "luxcore-pt":
        return _cmd_luxcore_pt(extra_arg)
    if cmd == "mitsuba-diff":
        return _cmd_mitsuba_diff(extra_arg)
    if cmd == "appleseed-vfx":
        return _cmd_appleseed_vfx(extra_arg)
    if cmd == "ospray-scivis":
        return _cmd_ospray_scivis(extra_arg)
    if cmd == "depth-pro2":
        return _cmd_depth_pro2(extra_arg)
    if cmd == "open3d-geom":
        return _cmd_open3d_geom(extra_arg)
    if cmd == "sections-sdf":
        return _cmd_sections_sdf(extra_arg)
    if cmd == "joe-higan":
        return _cmd_joe_higan(extra_arg)
    if cmd == "char-studio":
        return _cmd_char_studio(extra_arg)
    if cmd == "merita-cleanup":
        return _cmd_merita_cleanup(extra_arg)
    if cmd == "sotai-body":
        return _cmd_sotai_body(extra_arg)
    if cmd == "cv-qa":
        return _cmd_cv_qa(extra_arg)
    if cmd == "char-foundry":
        return _cmd_char_foundry(extra_arg)
    if cmd == "anime-pilot":
        return _cmd_anime_pilot(extra_arg)
    if cmd == "gis-terrain":
        return _cmd_gis_terrain(extra_arg)
    if cmd == "step-three-view":
        return _cmd_step_three_view(extra_arg)
    return (
        '{"command": '
        + json_quote(cmd)
        + ', "error": "unknown_command", "errors": 1, "ok": false}'
    )


def run_cad_v6_cli(args: List[String]) raises -> Int:
    """Executable-ready CLI helper: runs command from args (default: info), forwards optional arg, prints JSON."""
    var cmd = String("info")
    var extra_arg = String("")
    if len(args) > 1:
        cmd = args[1]
    if len(args) > 2:
        if cmd == "mojo-wgsl" or cmd == "threert-hybrid" or cmd == "cad-agent" or cmd == "neko-anim" or cmd == "uspace-stream" or cmd == "vibe-qa" or cmd == "luxcore-pt" or cmd == "mitsuba-diff" or cmd == "appleseed-vfx" or cmd == "ospray-scivis" or cmd == "depth-pro2" or cmd == "open3d-geom" or cmd == "sections-sdf" or cmd == "joe-higan" or cmd == "char-studio" or cmd == "merita-cleanup" or cmd == "sotai-body" or cmd == "cv-qa" or cmd == "char-foundry" or cmd == "anime-pilot" or cmd == "gis-terrain" or cmd == "step-three-view":
            var joined = args[2]
            for ai in range(3, len(args)):
                joined += " " + args[ai]
            extra_arg = joined
        else:
            extra_arg = args[2]
    var json_res = run_cad_v6_command(cmd, extra_arg)
    print(json_res)
    if '"ok": true' in json_res:
        return 0
    return 1
