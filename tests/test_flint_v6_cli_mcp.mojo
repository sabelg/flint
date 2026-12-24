"""Verification Suite for Flint v6 CAD CLI Dispatcher (`flint.procedural.cad_v6_cli`).

Tests all 10 unified v6 CAD subcommands + `run_cad_v6_cli` exit codes:
  1. `info`: capability summary across all 14 v6 CAD modules + live probes
  2. `gcs-demo`: real 2D sketch + 3D FrameSE3 assembly mate GCS solve
  3. `fillet-demo`: Class-A G2 variable-radius rolling-ball fillet + 3-corner blend
  4. `ap242-demo`: ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + PMI round-trip
  5. `gpu-bench`: all 4 MAX 26.8 GPU CAD kernels with 0 CPU<->GPU mismatches
  6. `boolean-demo`: unified curved B-Rep boolean (Box - Cylinder) + watertight CDT
  7. `feature-tree-demo`: 5-feature FeatureTree build + rollback + edit + draft taper
  8. `hlr-demo`: analytical HLR projection + ISO Third-Angle SVG blueprint
  9. `shapefix-demo`: ShapeFix solid healing on corrupted B-Rep box
  10. `step-import`: commercial STEP AP242 importer on built-in sample & error path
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
    assert_equal(len(cmds), 10)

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

    # 4. ap242-demo
    var ap242_json = run_cad_v6_command("ap242-demo")
    _assert_cmd_ok("ap242-demo", ap242_json)
    assert_true('"bytes":' in ap242_json)
    assert_true('"max_err":' in ap242_json)
    assert_true('"faces": 2' in ap242_json)
    assert_true('"pmis": 3' in ap242_json)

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

    # 11. Unknown command fails cleanly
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
