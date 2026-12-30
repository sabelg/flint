"""Verification Suite for Flint v6 CAD CLI Dispatcher (`flint.procedural.cad_v6_cli`).

Tests all 16 unified v6 CAD subcommands + `run_cad_v6_cli` exit codes:
  1.  `info`: capability summary across all 14 v6 CAD modules + live probes
  2.  `gcs-demo`: real 2D sketch + 3D FrameSE3 assembly mate GCS solve
  3.  `fillet-demo`: Class-A G2 variable-radius rolling-ball fillet + 3-corner blend
  4.  `ap242-demo`: ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + PMI + TrimmedBRepSolid round-trip
  5.  `gpu-bench`: all 4 MAX 26.8 GPU CAD kernels with 0 CPU<->GPU mismatches
  6.  `boolean-demo`: unified curved B-Rep boolean (Box - Cylinder) + watertight CDT
  7.  `feature-tree-demo`: 5-feature FeatureTree build + rollback + edit + draft taper
  8.  `hlr-demo`: analytical HLR projection + ISO Third-Angle SVG blueprint
  9.  `shapefix-demo`: ShapeFix solid healing on corrupted B-Rep box
  10. `step-import`: commercial STEP AP242 importer on built-in sample & error path
  11. `sweep-demo`: Bishop RMF S-bend sweep pipe + 3D helical pipe
  12. `fillet-solid-demo`: curved-edge G2 rolling-ball fillet on Plane-Cylinder bore rim
  13. `shell-solid-demo`: curved thick-shell on open-top Cylinder
  14. `shells-demo`: multi-shell void/cavity analysis on Box - InnerSphere
  15. `step-assembly`: live SolidWorks Imperial NAUO multi-body STEP assembly importer
  16. `curved-hlr`: exact analytic N(u,v).V=0 curved HLR on Box - Cylinder
"""

from std.collections import List
from std.testing import assert_equal, assert_true

from flint.procedural.cad_v6_cli import (
    cad_v6_supported_commands,
    run_cad_v6_cli,
    run_cad_v6_command,
)


def _assert_cmd_ok(cmd: String, json_out: String) raises:
    assert_true('"ok": true' in json_out)
    assert_true('"errors": 0' in json_out)
    print("[PASS]", cmd, "->", json_out)


def test_cad_v6_cli_all_subcommands() raises:
    var cmds = cad_v6_supported_commands()
    assert_equal(len(cmds), 53)

    # 1. info (all 14 v6 CAD modules)
    var info_json = run_cad_v6_command("info")
    _assert_cmd_ok("info", info_json)
    assert_true('"module_count": 14' in info_json)
    assert_true('"brep_boolean_v6"' in info_json)
    assert_true('"feature_tree"' in info_json)
    assert_true('"hlr_shapefix"' in info_json)
    assert_true('"step_import"' in info_json)
    assert_true('"predicates_exact": true' in info_json)
    assert_true('"topo_euler_ok": true' in info_json)
    assert_true('"dsl_watertight": true' in info_json)

    # 2. gcs-demo
    var gcs_json = run_cad_v6_command("gcs-demo")
    _assert_cmd_ok("gcs-demo", gcs_json)
    assert_true('"dof": 0' in gcs_json)
    assert_true('"dof_3d": 1' in gcs_json)
    assert_true('"residual":' in gcs_json)
    assert_true('"iters":' in gcs_json)

    # 3. fillet-demo
    var fillet_json = run_cad_v6_command("fillet-demo")
    _assert_cmd_ok("fillet-demo", fillet_json)
    assert_true('"g0":' in fillet_json)
    assert_true('"g1_deg":' in fillet_json)
    assert_true('"g2_pct":' in fillet_json)

    # 4. ap242-demo (NURBS + STYLED_ITEM + PMI + curved TrimmedBRepSolid lossless round-trip)
    var ap242_json = run_cad_v6_command("ap242-demo")
    _assert_cmd_ok("ap242-demo", ap242_json)
    assert_true('"bytes":' in ap242_json)
    assert_true('"max_err":' in ap242_json)
    assert_true('"faces": 2' in ap242_json)
    assert_true('"pmis": 3' in ap242_json)
    assert_true('"roundtrip_vol_err":' in ap242_json)
    assert_true('"roundtrip_open_edges": 0' in ap242_json)

    # 5. gpu-bench
    var gpu_json = run_cad_v6_command("gpu-bench")
    _assert_cmd_ok("gpu-bench", gpu_json)
    assert_true('"used_gpu":' in gpu_json)
    assert_true('"mismatches": 0' in gpu_json)
    assert_true('"pairs":' in gpu_json)
    assert_true('"exact_signs": 256' in gpu_json)

    # 6. boolean-demo
    var bool_json = run_cad_v6_command("boolean-demo")
    _assert_cmd_ok("boolean-demo", bool_json)
    assert_true('"used_gpu":' in bool_json)
    assert_true('"faces":' in bool_json)
    assert_true('"open_edges": 0' in bool_json)
    assert_true('"non_manifold": 0' in bool_json)
    assert_true('"volume":' in bool_json)

    # 7. feature-tree-demo
    var ft_json = run_cad_v6_command("feature-tree-demo")
    _assert_cmd_ok("feature-tree-demo", ft_json)
    assert_true('"features": 5' in ft_json)
    assert_true('"vol_init":' in ft_json)
    assert_true('"vol_rollback":' in ft_json)
    assert_true('"vol_edited":' in ft_json)
    assert_true('"vol_draft":' in ft_json)
    assert_true('"draft_valid": true' in ft_json)

    # 8. hlr-demo
    var hlr_json = run_cad_v6_command("hlr-demo")
    _assert_cmd_ok("hlr-demo", hlr_json)
    assert_true('"visible":' in hlr_json)
    assert_true('"hidden":' in hlr_json)
    assert_true('"svg_bytes":' in hlr_json)

    # 9. shapefix-demo
    var sf_json = run_cad_v6_command("shapefix-demo")
    _assert_cmd_ok("shapefix-demo", sf_json)
    assert_true('"welded":' in sf_json)
    assert_true('"slivers": 1' in sf_json)
    assert_true('"flipped":' in sf_json)
    assert_true('"volume":' in sf_json)

    # 10. step-import (built-in sample + missing file clean error)
    var step_json = run_cad_v6_command("step-import")
    _assert_cmd_ok("step-import", step_json)
    assert_true('"unit": "INCH"' in step_json)
    assert_true('"scale_m": 0.0254' in step_json)
    assert_true('"complex_rational_surfaces": 1' in step_json)
    assert_true('"pcurves": 1' in step_json)
    assert_true('"styled_items": 1' in step_json)
    assert_true('"nauo_links": 1' in step_json)

    var step_missing = run_cad_v6_command("step-import", "/nonexistent/flint_missing_v6.step")
    assert_true('"ok": false' in step_missing)
    assert_true('"errors": 1' in step_missing)
    print("[PASS] step-import (missing file) ->", step_missing)

    # 11. sweep-demo (Bishop RMF S-bend pipe + 3D helix pipe)
    var sweep_json = run_cad_v6_command("sweep-demo")
    _assert_cmd_ok("sweep-demo", sweep_json)
    assert_true('"open_edges": 0' in sweep_json)
    assert_true('"non_manifold": 0' in sweep_json)
    assert_true('"pipe_vol":' in sweep_json)
    assert_true('"helix_vol":' in sweep_json)

    # 12. fillet-solid-demo (curved-edge G2 rolling-ball fillet on Plane-Cylinder bore rim)
    var fil_solid_json = run_cad_v6_command("fillet-solid-demo")
    _assert_cmd_ok("fillet-solid-demo", fil_solid_json)
    assert_true('"used_gpu":' in fil_solid_json)
    assert_true('"max_g2_pct":' in fil_solid_json)
    assert_true('"open_edges": 0' in fil_solid_json)
    assert_true('"volume":' in fil_solid_json)

    # 13. shell-solid-demo (curved thick-shell on open-top Cylinder)
    var shell_solid_json = run_cad_v6_command("shell-solid-demo")
    _assert_cmd_ok("shell-solid-demo", shell_solid_json)
    assert_true('"used_gpu":' in shell_solid_json)
    assert_true('"open_edges": 0' in shell_solid_json)
    assert_true('"volume":' in shell_solid_json)

    # 14. shells-demo (multi-shell Box - InnerSphere outer + void cavity)
    var shells_json = run_cad_v6_command("shells-demo")
    _assert_cmd_ok("shells-demo", shells_json)
    assert_true('"shells": 2' in shells_json)
    assert_true('"outer": 1' in shells_json)
    assert_true('"voids": 1' in shells_json)
    assert_true('"volume":' in shells_json)

    # 15. step-assembly (built-in SolidWorks Imperial NAUO assembly + missing file error)
    var assy_json = run_cad_v6_command("step-assembly")
    _assert_cmd_ok("step-assembly", assy_json)
    assert_true('"bodies": 2' in assy_json)
    assert_true('"unit": "INCH"' in assy_json)
    assert_true('"scale_m": 0.0254' in assy_json)
    assert_true('"total_faces": 10' in assy_json)
    assert_true('"watertight_bodies": 2' in assy_json)
    assert_true('"total_volume":' in assy_json)

    var assy_missing = run_cad_v6_command("step-assembly", "/nonexistent/flint_missing_assy.step")
    assert_true('"ok": false' in assy_missing)
    assert_true('"errors": 1' in assy_missing)
    print("[PASS] step-assembly (missing file) ->", assy_missing)

    # 16. curved-hlr (exact analytic curved HLR on Box - Cylinder)
    var chlr_json = run_cad_v6_command("curved-hlr")
    _assert_cmd_ok("curved-hlr", chlr_json)
    assert_true('"analytic_silhouettes":' in chlr_json)
    assert_true('"visible":' in chlr_json)
    assert_true('"hidden":' in chlr_json)
    assert_true('"used_gpu":' in chlr_json)
    assert_true('"svg_bytes":' in chlr_json)

    # 17. cells-demo (N-solid CellsBuilder 3-solid 7-cell Venn partition)
    var cells_json = run_cad_v6_command("cells-demo")
    _assert_cmd_ok("cells-demo", cells_json)
    assert_true('"cells": 7' in cells_json)
    assert_true('"inter_cells": 1' in cells_json)
    assert_true('"xor_cells": 4' in cells_json)
    assert_true('"open_edges": 0' in cells_json)

    # 18. var-fillet-demo (variable-radius fillet + 5 deg Cylinder->Cone parting-line draft)
    var vf_json = run_cad_v6_command("var-fillet-demo")
    _assert_cmd_ok("var-fillet-demo", vf_json)
    assert_true('"fillet_open": 0' in vf_json)
    assert_true('"draft_open": 0' in vf_json)
    assert_true('"draft_faces":' in vf_json)

    # 19. plate-fill-demo (biharmonic plate-energy 5-sided Class-A hole fill)
    var pf_json = run_cad_v6_command("plate-fill-demo")
    _assert_cmd_ok("plate-fill-demo", pf_json)
    assert_true('"n_sides": 5' in pf_json)
    assert_true('"e_plate":' in pf_json)

    # 20. iges-pmi-demo (IGES 5.3 + AP242 GD&T PMI round-trip + Bezier SVG HLR)
    var ip_json = run_cad_v6_command("iges-pmi-demo")
    _assert_cmd_ok("iges-pmi-demo", ip_json)
    assert_true('"iges_unit": "INCH"' in ip_json)
    assert_true('"pmi_tols": 2' in ip_json)
    assert_true('"bezier_vis":' in ip_json)
    assert_true('"bezier_hid":' in ip_json)

    var ip_missing = run_cad_v6_command("iges-pmi-demo", "/nonexistent/flint_missing_v6.igs")
    assert_true('"ok": false' in ip_missing)
    assert_true('"errors": 1' in ip_missing)
    print("[PASS] iges-pmi-demo (missing file) ->", ip_missing)

    # 21. sheet-metal-demo (K-factor 4-wall U-enclosure + flat-pattern DXF)
    var sm_json = run_cad_v6_command("sheet-metal-demo")
    _assert_cmd_ok("sheet-metal-demo", sm_json)
    assert_true('"open_edges": 0' in sm_json)
    assert_true('"bends": 4' in sm_json)
    assert_true('"holes": 3' in sm_json)

    # 22. export-3mf-demo (multi-part/multi-color/instanced .3mf PKZIP round-trip)
    var mf_json = run_cad_v6_command("export-3mf-demo")
    _assert_cmd_ok("export-3mf-demo", mf_json)
    assert_true('"materials": 2' in mf_json)
    assert_true('"items": 3' in mf_json)

    # 23. joints-pdf-demo (double-wishbone kinematic sweep + vector PDF 1.4 drawing)
    var jp_json = run_cad_v6_command("joints-pdf-demo")
    _assert_cmd_ok("joints-pdf-demo", jp_json)
    assert_true('"collisions": 0' in jp_json)
    assert_true('"pdf_holes": 2' in jp_json)

    # 24. polybrush-demo (GPU sculpt + Taubin smooth + splat + Poisson scatter + GLB)
    var pb_json = run_cad_v6_command("polybrush-demo")
    _assert_cmd_ok("polybrush-demo", pb_json)
    assert_true('"glb_bytes":' in pb_json)

    # 25. hair-groom-demo (5-zone MetaHuman + Joe Higan groom + GPU FTL-XPBD + UE5 Ogawa .abc)
    var hg_json = run_cad_v6_command("hair-groom-demo")
    _assert_cmd_ok("hair-groom-demo", hg_json)
    assert_true('"abc_all_bytes":' in hg_json)

    # 26. sculpt-clay-demo (OxySculpt GPU digital clay + Loop subdiv + OxySpheres VDB)
    var sc_json = run_cad_v6_command("sculpt-clay-demo")
    _assert_cmd_ok("sculpt-clay-demo", sc_json)
    assert_true('"watertight": true' in sc_json)

    # 27. print-prep-demo (GPU wall-thickness + SLA hollow + split-with-pins + binary .STL)
    var pp_json = run_cad_v6_command("print-prep-demo")
    _assert_cmd_ok("print-prep-demo", pp_json)
    assert_true('"pins": 2' in pp_json)

    # 28. taper-inspect (75-part 2-octave Synth Keyboard .taper audit)
    var ti_json = run_cad_v6_command("taper-inspect")
    _assert_cmd_ok("taper-inspect", ti_json)
    assert_true('"parts": 75' in ti_json)
    assert_true('"watertight": true' in ti_json)

    # 29. taper-deliver (atomic view.glb + solid.step + print.stl + preview.ppm)
    var td_json = run_cad_v6_command("taper-deliver")
    _assert_cmd_ok("taper-deliver", td_json)
    assert_true('"glb_bytes":' in td_json and '"step_bytes":' in td_json)

    # 30. saturn-draft (evidence-driven 2D drafting .DXF + vector .PDF + OQA)
    var sd_json = run_cad_v6_command("saturn-draft")
    _assert_cmd_ok("saturn-draft", sd_json)
    assert_true('"verdict": "PASS"' in sd_json)
    assert_true('"jumps_after": 0' in sd_json)

    # 31. saturn-oqa (3-fixture zero-trust independent readback OQA + tamper gate)
    var so_json = run_cad_v6_command("saturn-oqa")
    _assert_cmd_ok("saturn-oqa", so_json)
    assert_true('"fixtures_passed": 3' in so_json)
    assert_true('"tamper_caught": true' in so_json)

    # 32. orbitscan-metrology (Umeyama SVD + 2-pass flip ICP + 4-LED photometric stereo + M3/M5 re-bore)
    var om_json = run_cad_v6_command("orbitscan-metrology")
    _assert_cmd_ok("orbitscan-metrology", om_json)
    assert_true('"holes_rebored": 2' in om_json)
    assert_true('"mat_pdf_bytes":' in om_json)

    # 33. orbitscan-printkit (14-printer 0/45-deg diagonal bed fit + multi-plate .3mf packer)
    var op_json = run_cad_v6_command("orbitscan-printkit")
    _assert_cmd_ok("orbitscan-printkit", op_json)
    assert_true('"printer_count": 14' in op_json)
    assert_true('"diagonal_45_used": 1' in op_json)

    # 34. map-pmtiles-demo (PMTiles v3 Hilbert codec + MVT v2.1 protobuf + Terrarium relief)
    var mp_json = run_cad_v6_command("map-pmtiles-demo")
    _assert_cmd_ok("map-pmtiles-demo", mp_json)
    assert_true('"spec_version": 3' in mp_json)
    assert_true('"courtyard_hole": true' in mp_json)

    # 35. map-frame-plan (Globe-to-Flat unroll + pyramid fallback + priority label collision solver)
    var mfp_json = run_cad_v6_command("map-frame-plan")
    _assert_cmd_ok("map-frame-plan", mfp_json)
    assert_true('"missing_tiles": 0' in mfp_json)
    assert_true('"label_overlaps": 0' in mfp_json)

    # 36. mojo-wgsl (Pure-Mojo 1.3 GPU shader source -> validated WebGPU WGSL + full-body SPIR-V .spv binary + host bindings + bundle/report emission + 4 presets)
    var mw_json = run_cad_v6_command(
        "mojo-wgsl",
        "--opt 3 --check-spirv --out /tmp/flint_v6_cli_test.wgsl --emit-layout /tmp/flint_v6_cli_layout.json --emit-spirv /tmp/flint_v6_cli_test.spv --emit-report /tmp/flint_v6_cli_report.json --emit-ts /tmp/flint_v6_cli_bind.ts --emit-mojo-bindings /tmp/flint_v6_cli_bind.mojo",
    )
    _assert_cmd_ok("mojo-wgsl", mw_json)
    assert_true('"entry_points": 2' in mw_json)
    assert_true('"compute_ok": true' in mw_json)
    assert_true('"spirv_valid": true' in mw_json)
    assert_true('"spirv_full_body": true' in mw_json)
    assert_true('"parity_ok": true' in mw_json)
    assert_true('"wgsl_written": true' in mw_json)
    assert_true('"layout_written": true' in mw_json)
    assert_true('"spv_written": true' in mw_json)
    assert_true('"ts_written": true' in mw_json)
    assert_true('"mojo_bindings_written": true' in mw_json)
    assert_true('"report_written": true' in mw_json)
    assert_true('"fma_fused": 3' in mw_json)
    assert_true('"dead_consts_pruned": 1' in mw_json)
    assert_true('"saturate_opts":' in mw_json)
    assert_true('"est_vgprs":' in mw_json)
    assert_true('"workgroup_bytes":' in mw_json)
    assert_true('"est_occupancy_pct":' in mw_json)

    var mw_tex_json = run_cad_v6_command("mojo-wgsl", "texture_pbr")
    _assert_cmd_ok("mojo-wgsl texture_pbr", mw_tex_json)
    assert_true('"preset": "texture_pbr"' in mw_tex_json)
    assert_true('"spirv_has_image_sampler": true' in mw_tex_json)
    assert_true('"spirv_full_body": true' in mw_tex_json)
    assert_true('"spirv_valid": true' in mw_tex_json)
    assert_true('"parity_ok": true' in mw_tex_json)

    var mw_wg_json = run_cad_v6_command("mojo-wgsl", "workgroup_reduce")
    _assert_cmd_ok("mojo-wgsl workgroup_reduce", mw_wg_json)
    assert_true('"preset": "workgroup_reduce"' in mw_wg_json)
    assert_true('"spirv_has_workgroup_mem": true' in mw_wg_json)
    assert_true('"spirv_full_body": true' in mw_wg_json)
    assert_true('"workgroup_bytes": 256' in mw_wg_json)
    assert_true('"spirv_valid": true' in mw_wg_json)
    assert_true('"parity_ok": true' in mw_wg_json)

    var mw_list_json = run_cad_v6_command("mojo-wgsl", "--list-presets")
    _assert_cmd_ok("mojo-wgsl --list-presets", mw_list_json)
    assert_true('"count": 4' in mw_list_json)
    assert_true('"raymarch"' in mw_list_json)
    assert_true('"compute"' in mw_list_json)
    assert_true('"texture_pbr"' in mw_list_json)
    assert_true('"workgroup_reduce"' in mw_list_json)

    var mw_vk_ssa_json = run_cad_v6_command(
        "mojo-wgsl", "--opt 3 --verify-vulkan --verify-vulkan-gfx --ssa-analyze"
    )
    _assert_cmd_ok("mojo-wgsl --verify-vulkan --verify-vulkan-gfx --ssa-analyze", mw_vk_ssa_json)
    assert_true('"vk_module_ok": true' in mw_vk_ssa_json)
    assert_true('"vk_parity_ok": true' in mw_vk_ssa_json)
    assert_true('"vk_gfx_pipeline_ok": true' in mw_vk_ssa_json)
    assert_true('"vk_gfx_rendered": true' in mw_vk_ssa_json)
    assert_true('"vk_gfx_parity_ok": true' in mw_vk_ssa_json)
    assert_true('"ssa_gvn_rewritten":' in mw_vk_ssa_json)
    assert_true('"ssa_dce_removed":' in mw_vk_ssa_json)
    assert_true('"ssa_multi_inlined":' in mw_vk_ssa_json)
    assert_true('"ssa_uniformity_ok": true' in mw_vk_ssa_json)

    # 37. threert-hybrid (ThreeRT-parity Flat Scene-Packet Bridge + CIELAB dE76 + Hybrid RT vs Raster + NVIDIA GB10 Vulkan)
    var trt_json = run_cad_v6_command(
        "threert-hybrid", "kaleido_orbs --merged --ray-scale full --sampling sobol --verify-vulkan"
    )
    _assert_cmd_ok("threert-hybrid", trt_json)
    assert_true('"scene_name": "kaleido_orbs"' in trt_json)
    assert_true('"merged": true' in trt_json)
    assert_true('"draw_groups_before": 19' in trt_json)
    assert_true('"draw_groups_after": 5' in trt_json)
    assert_true('"wgsl_ok": true' in trt_json)
    assert_true('"spirv_valid": true' in trt_json)
    assert_true('"vk_verified": true' in trt_json)
    assert_true('"vk_parity_ok": true' in trt_json)

    var trt_all_json = run_cad_v6_command("threert-hybrid", "all")
    _assert_cmd_ok("threert-hybrid all", trt_all_json)
    assert_true('"count": 4' in trt_all_json)
    assert_true('"porcelain_gallery"' in trt_all_json)
    assert_true('"solar_orrery"' in trt_all_json)
    assert_true('"neon_circuit"' in trt_all_json)
    assert_true('"kaleido_orbs"' in trt_all_json)

    # 38. cad-agent (CADIO-parity Co-Edit Agent Session, Motor-Plate Fit Test & E1-E4 Evidence Suite)
    var ca_all_json = run_cad_v6_command("cad-agent")
    _assert_cmd_ok("cad-agent", ca_all_json)
    assert_true('"mode": "all"' in ca_all_json)
    assert_true('"tools_ok": true' in ca_all_json)
    assert_true('"escape_refused_kind":"path_refused"' in ca_all_json)
    assert_true('"false_acceptances":0' in ca_all_json)

    var ca_fit_json = run_cad_v6_command("cad-agent", "fit-test")
    _assert_cmd_ok("cad-agent fit-test", ca_fit_json)
    assert_true('"applied_bore_mm":22.4' in ca_fit_json)
    assert_true('"radial_clearance_before_mm":-0.5' in ca_fit_json)
    assert_true(
        ('"radial_clearance_after_mm":0.2' in ca_fit_json)
        or ('"radial_clearance_after_mm":0.199999999999999' in ca_fit_json)
    )
    assert_true('"delta_volume_mm3":-286.3247' in ca_fit_json)

    var ca_e14_json = run_cad_v6_command("cad-agent", "e1-e4")
    _assert_cmd_ok("cad-agent e1-e4", ca_e14_json)
    assert_true('"infeasible_refused":10' in ca_e14_json)
    assert_true('"false_acceptances":0' in ca_e14_json)
    assert_true('"protected_z0_ok":true' in ca_e14_json)

    var ca_tools_json = run_cad_v6_command("cad-agent", "tools")
    _assert_cmd_ok("cad-agent tools", ca_tools_json)
    assert_true('"plan.run"' in ca_tools_json)
    assert_true('"agent.journal"' in ca_tools_json)

    # 39. neko-anim (Neko-Animator-parity 6-ecosystem Auto-Rig, 2-Bone IK, Timeline Pins, 8 Ninja Moves, GLB & MCP)
    var na_all_json = run_cad_v6_command("neko-anim")
    _assert_cmd_ok("neko-anim", na_all_json)
    assert_true('"mode": "all"' in na_all_json)
    assert_true('"preset_count":8' in na_all_json)
    assert_true('"total_nans":0' in na_all_json)
    assert_true('"dirty_guard_ok":true' in na_all_json)
    assert_true('"overwrite_guard_ok":true' in na_all_json)

    var na_presets_json = run_cad_v6_command("neko-anim", "presets")
    _assert_cmd_ok("neko-anim presets", na_presets_json)
    assert_true('"preset_count":8' in na_presets_json)
    assert_true('"total_nans":0' in na_presets_json)

    var na_agent_json = run_cad_v6_command("neko-anim", "agent")
    _assert_cmd_ok("neko-anim agent", na_agent_json)
    assert_true('"dirty_guard_ok":true' in na_agent_json)
    assert_true('"overwrite_guard_ok":true' in na_agent_json)

    # 40. uspace-stream (Uspace-parity StreamLink bounded memory, Dual-Stream Mask, Causal Voxel Fusion & 3-State Spatial QA)
    var us_all_json = run_cad_v6_command("uspace-stream")
    _assert_cmd_ok("uspace-stream", us_all_json)
    assert_true('"mode": "all"' in us_all_json)
    assert_true('"future_leaks":0' in us_all_json)
    assert_true('"cam_blind_count":0' in us_all_json)
    assert_true('"forced_ok":true' in us_all_json)

    var us_sl_json = run_cad_v6_command("uspace-stream", "streamlink")
    _assert_cmd_ok("uspace-stream streamlink", us_sl_json)
    assert_true('"future_leaks":0' in us_sl_json)

    var us_qa_json = run_cad_v6_command("uspace-stream", "qa")
    _assert_cmd_ok("uspace-stream qa", us_qa_json)
    assert_true('"forced_ok":true' in us_qa_json)

    # 41. vibe-qa (OpenVibeModel-parity tri-state quad-mesh QA, rear-profile, pose rigidity & studio NDC lock)
    var vq_all_json = run_cad_v6_command("vibe-qa")
    _assert_cmd_ok("vibe-qa", vq_all_json)
    assert_true('"mode": "all"' in vq_all_json)
    assert_true('"internal_cavity_shells":1' in vq_all_json)
    assert_true('"bvh_budget_exceeded":true' in vq_all_json)

    var vq_quad_json = run_cad_v6_command("vibe-qa", "quad")
    _assert_cmd_ok("vibe-qa quad", vq_quad_json)
    assert_true('"verdict":"pass"' in vq_quad_json)
    assert_true('"verdict":"degraded"' in vq_quad_json)

    var vq_pose_json = run_cad_v6_command("vibe-qa", "pose")
    _assert_cmd_ok("vibe-qa pose", vq_pose_json)
    assert_true('"dep_cycles":3' in vq_pose_json)

    var vq_studio_json = run_cad_v6_command("vibe-qa", "studio")
    _assert_cmd_ok("vibe-qa studio", vq_studio_json)
    assert_true('"clipped_verts":0' in vq_studio_json)

    # 42. luxcore-pt (LuxCore-parity spectral dispersion, thin-film, PSSMLT, BIDIRVM/PhotonGI, Woodcock volumes & Light Groups)
    var lx_all_json = run_cad_v6_command("luxcore-pt")
    _assert_cmd_ok("luxcore-pt", lx_all_json)
    assert_true('"mode": "all"' in lx_all_json)
    assert_true('"furnace_ok":true' in lx_all_json)
    assert_true('"kdtree_parity_mismatches":0' in lx_all_json)
    assert_true('"priority_stack_ok":true' in lx_all_json)
    assert_true('"relight_zero_ray_ok":true' in lx_all_json)

    var lx_spec_json = run_cad_v6_command("luxcore-pt", "spectral")
    _assert_cmd_ok("luxcore-pt spectral", lx_spec_json)
    assert_true('"furnace_ok":true' in lx_spec_json)

    var lx_bidir_json = run_cad_v6_command("luxcore-pt", "bidir")
    _assert_cmd_ok("luxcore-pt bidir", lx_bidir_json)
    assert_true('"kdtree_parity_mismatches":0' in lx_bidir_json)

    # 43. mitsuba-diff (Mitsuba 3-parity PRB, Projective silhouettes, LargeSteps, Mueller polarized & Jakob-Hanika upsampling)
    var mi_all_json = run_cad_v6_command("mitsuba-diff")
    _assert_cmd_ok("mitsuba-diff", mi_all_json)
    assert_true('"mode": "all"' in mi_all_json)
    assert_true('"all_physical":true' in mi_all_json)
    assert_true('"spectral_bounded_0_1":true' in mi_all_json)
    assert_true(not ('"all_ok":false' in mi_all_json))

    var mi_prb_json = run_cad_v6_command("mitsuba-diff", "prb")
    _assert_cmd_ok("mitsuba-diff prb", mi_prb_json)
    assert_true('"albedo_mae":' in mi_prb_json)

    var mi_pol_json = run_cad_v6_command("mitsuba-diff", "polarized")
    _assert_cmd_ok("mitsuba-diff polarized", mi_pol_json)
    assert_true('"brewster_dop":1.00000' in mi_pol_json)

    # 44. appleseed-vfx (Appleseed-parity LightTree, Kulla-Conty GGX/Hair, Burley/RW BSSRDF, Adaptive/Cryptomatte & MultiLens)
    var as_all_json = run_cad_v6_command("appleseed-vfx")
    _assert_cmd_ok("appleseed-vfx", as_all_json)
    assert_true('"mode": "all"' in as_all_json)
    assert_true('"cats_eye_vignetting_ok":true' in as_all_json)
    assert_true('"cryptomatte_ids_distinct":true' in as_all_json)
    assert_true(not ('"all_ok":false' in as_all_json))

    var as_lt_json = run_cad_v6_command("appleseed-vfx", "lighttree")
    _assert_cmd_ok("appleseed-vfx lighttree", as_lt_json)
    assert_true('"num_lights":512' in as_lt_json)

    var as_lens_json = run_cad_v6_command("appleseed-vfx", "lens")
    _assert_cmd_ok("appleseed-vfx lens", as_lens_json)
    assert_true('"cats_eye_vignetting_ok":true' in as_lens_json)

    # 45. ospray-scivis (OSPRay-parity SIMD-8 ray packets, SciVis volumes/isosurfaces/clipping, SphericalQuad & 4-rank sort-last)
    var os_all_json = run_cad_v6_command("ospray-scivis")
    _assert_cmd_ok("ospray-scivis", os_all_json)
    assert_true('"mode": "all"' in os_all_json)
    assert_true('"scalar_parity_mismatches":0' in os_all_json)
    assert_true('"max_sort_last_err":0.00000' in os_all_json)
    assert_true(not ('"all_ok":false' in os_all_json))

    var os_simd_json = run_cad_v6_command("ospray-scivis", "simd8")
    _assert_cmd_ok("ospray-scivis simd8", os_simd_json)
    assert_true('"scalar_parity_mismatches":0' in os_simd_json)

    var os_sl_json = run_cad_v6_command("ospray-scivis", "sortlast")
    _assert_cmd_ok("ospray-scivis sortlast", os_sl_json)
    assert_true('"max_sort_last_err":0.00000' in os_sl_json)

    # 46. depth-pro2 (Depth Pro 2-parity FOV lock, buffered/causal-KV streaming & 16-bit/PLY export)
    var dp_all_json = run_cad_v6_command("depth-pro2")
    _assert_cmd_ok("depth-pro2", dp_all_json)
    assert_true('"mode": "all"' in dp_all_json)
    assert_true('"buffered_order_ok":true' in dp_all_json)
    assert_true('"kv_future_leaks":0' in dp_all_json)
    assert_true(not ('"all_ok":false' in dp_all_json))

    var dp_fov_json = run_cad_v6_command("depth-pro2", "fov")
    _assert_cmd_ok("depth-pro2 fov", dp_fov_json)
    assert_true('"crop_2560x1080_w":1920' in dp_fov_json)

    var dp_st_json = run_cad_v6_command("depth-pro2", "streaming")
    _assert_cmd_ok("depth-pro2 streaming", dp_st_json)
    assert_true('"buffered_emitted":34' in dp_st_json)

    # 47. open3d-geom (Open3D-parity FPFH/Symmetric-ICP, PoseGraph line-process, TSDF mesh extraction & filters)
    var o3_all_json = run_cad_v6_command("open3d-geom")
    _assert_cmd_ok("open3d-geom", o3_all_json)
    assert_true('"mode": "all"' in o3_all_json)
    assert_true('"fpfh_so3_cosine":1.00000' in o3_all_json)
    assert_true('"false_loop_pruned":true' in o3_all_json)
    assert_true('"dbscan_clusters":3' in o3_all_json)
    assert_true(not ('"all_ok":false' in o3_all_json))

    var o3_icp_json = run_cad_v6_command("open3d-geom", "icp")
    _assert_cmd_ok("open3d-geom icp", o3_icp_json)
    assert_true('"fpfh_so3_cosine":1.00000' in o3_icp_json)

    var o3_tsdf_json = run_cad_v6_command("open3d-geom", "tsdf")
    _assert_cmd_ok("open3d-geom tsdf", o3_tsdf_json)
    assert_true('"views_fused":8' in o3_tsdf_json)

    # 48. sections-sdf (Sections-parity dual-distance SDF cutaways, metrology, slice map & NRRD0005)
    var sc_all_json = run_cad_v6_command("sections-sdf")
    _assert_cmd_ok("sections-sdf", sc_all_json)
    assert_true('"mode": "all"' in sc_all_json)
    assert_true('"overlaps":0' in sc_all_json)
    assert_true('"polar_count":9' in sc_all_json)
    assert_true('"polar_count":18' in sc_all_json)
    assert_true(not ('"all_ok":false' in sc_all_json))

    var sc_brg_json = run_cad_v6_command("sections-sdf", "bearing")
    _assert_cmd_ok("sections-sdf bearing", sc_brg_json)
    assert_true('"polar_count":9' in sc_brg_json)

    var sc_flt_json = run_cad_v6_command("sections-sdf", "filter")
    _assert_cmd_ok("sections-sdf filter", sc_flt_json)
    assert_true('"polar_count":18' in sc_flt_json)

    # 49. joe-higan (7-part stylized 3D Joe Higan bust, 80 hair blades, QA & GLB/OBJ/PPM)
    var jh_json = run_cad_v6_command("joe-higan")
    _assert_cmd_ok("joe-higan", jh_json)
    assert_true('"part_count":7' in jh_json)
    assert_true('"hair_spikes":84' in jh_json)
    assert_true(not ('"all_ok":false' in jh_json))

    # 50. char-studio (7-pillar Character Studio: ECON, Haircut, DECA, HaMeR, WHAM, Keemap & Vesper GLB)
    var cs_json = run_cad_v6_command("char-studio")
    _assert_cmd_ok("char-studio", cs_json)
    assert_true('"chapters":6' in cs_json)
    assert_true('"bones":28' in cs_json)
    assert_true('"locked_foot_slide_mm":0.00000' in cs_json)
    assert_true(not ('"all_ok":false' in cs_json))

    # 51. merita-cleanup (clean-room MeRiTA crotch/hem/arm-clearance, level-pose/unseen-legs/toe-roll, living head)
    var mr_json = run_cad_v6_command("merita-cleanup")
    _assert_cmd_ok("merita-cleanup", mr_json)
    assert_true('"hem_flap_after_mm":0.00000' in mr_json)
    assert_true('"bighair_shrink_err_after_mm":0.00000' in mr_json)
    assert_true(not ('"all_ok":false' in mr_json))

    # 52. sotai-body (Dual-LOD 16,704 PC / 3,500 Mobile Universal Shared Base Body + 93 sparse glTF morphs)
    var sb_json = run_cad_v6_command("sotai-body", "mobile")
    _assert_cmd_ok("sotai-body", sb_json)
    assert_true('"pc_tris":16704' in sb_json)
    assert_true('"mobile_tris":3500' in sb_json)
    assert_true('"total_morphs":93' in sb_json)
    assert_true('"outfit_pokes_after":0' in sb_json)
    assert_true(not ('"all_ok":false' in sb_json))

    # 53. cv-qa (Pure-Mojo OpenCV-parity 4-view visual QA, Chamfer DT, Hu moments & non-regression rollback)
    var cv_json = run_cad_v6_command("cv-qa")
    _assert_cmd_ok("cv-qa", cv_json)
    assert_true('"single_view_regression_caught":true' in cv_json)
    assert_true('"final_mean_iou":1.00000' in cv_json)
    assert_true(not ('"all_ok":false' in cv_json))

    # 54. Unknown command fails cleanly
    var bad_json = run_cad_v6_command("nonexistent-subcmd")
    assert_true('"ok": false' in bad_json)
    assert_true('"errors": 1' in bad_json)
    print("[PASS] unknown-cmd ->", bad_json)


def test_run_cad_v6_cli_exit_codes() raises:
    var ok_args = List[String]()
    ok_args.append("flint-cad-v6")
    ok_args.append("info")
    assert_equal(run_cad_v6_cli(ok_args), 0)

    var step_args = List[String]()
    step_args.append("flint-cad-v6")
    step_args.append("step-import")
    assert_equal(run_cad_v6_cli(step_args), 0)

    var bad_args = List[String]()
    bad_args.append("flint-cad-v6")
    bad_args.append("unknown-xyz")
    assert_equal(run_cad_v6_cli(bad_args), 1)

    var bad_file_args = List[String]()
    bad_file_args.append("flint-cad-v6")
    bad_file_args.append("step-import")
    bad_file_args.append("/nonexistent/missing_v6.step")
    assert_equal(run_cad_v6_cli(bad_file_args), 1)
    print("[PASS] run_cad_v6_cli exit codes (0 on success, 1 on failure)")


def main() raises:
    print("=== Flint v6 CAD CLI & MCP Native Dispatcher Verification ===")
    test_cad_v6_cli_all_subcommands()
    test_run_cad_v6_cli_exit_codes()
    print("=== ALL V6 CAD CLI TESTS PASSED WITH ZERO ERRORS ===")
