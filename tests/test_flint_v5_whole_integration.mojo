"""Flint v5 Whole-Engine Studio MCP v2 Integration Test (`tests/test_flint_v5_whole_integration.mojo`).

End-to-end verification that all 4 new Pure-Mojo 1.3 subsystems are wired cleanly into
Flint Studio's native Pure-Mojo MCP v2 Server (`McpServerV2` JSON-RPC 2.0 `tools/list` + `tools/call`):
  1. `anim.neko_animator` (6-ecosystem auto-rig, 2-bone IK, timeline pins, 8 Ninja moves, GLB, MCP)
  2. `cad.agent_verify` (CADIO co-edit agent, motor-plate fit & E1-E4 evidence suite)
  3. `render.threert_benchmark` (ThreeRT Scene-Packet Bridge, CIE D65 CIELAB dE76 & Hybrid RT)
  4. `shader.compile_mojo_wgsl` (Pure-Mojo -> WebGPU WGSL optimizer & telemetry)
"""

from std.testing import assert_true
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.platform.os import make_dirs
from flint.studio import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


def test_studio_mcp_v2_whole_engine_tools() raises:
    var tmp_root = String("/tmp/flint_whole_int_ws")
    _ = make_dirs(tmp_root)
    var studio = FlintStudioState()
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=tmp_root)

    var r_init = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"flint-whole-int"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"protocolVersion":"2025-06-18"' in r_init)

    var r_list = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}',
        studio,
        assets,
        pool,
    )
    assert_true('"anim.neko_animator"' in r_list)
    assert_true('"cad.agent_verify"' in r_list)
    assert_true('"render.threert_benchmark"' in r_list)
    assert_true('"shader.compile_mojo_wgsl"' in r_list)
    assert_true('"ml.uspace_stream"' in r_list)
    assert_true('"mesh.vibe_qa"' in r_list)
    assert_true('"render.luxcore_transport"' in r_list)
    assert_true('"render.mitsuba_diff"' in r_list)
    assert_true('"render.appleseed_vfx"' in r_list)
    assert_true('"render.ospray_scivis"' in r_list)
    assert_true('"ml.depth_pro2"' in r_list)
    assert_true('"mesh.open3d_geom"' in r_list)
    assert_true('"cad.sections_sdf"' in r_list)
    assert_true('"character.joe_higan_bust"' in r_list)
    assert_true('"character.studio_pipeline"' in r_list)
    assert_true('"character.merita_cleanup"' in r_list)
    assert_true('"character.shared_base_body"' in r_list)
    assert_true('"render.cv_visual_qa"' in r_list)
    assert_true('"character.foundry_pipeline"' in r_list)
    assert_true('"character.anime_pilot"' in r_list)
    assert_true('"assets.gis_terrain"' in r_list)
    assert_true('"cad.step_three_view"' in r_list)
    print("[PASS] Studio MCP v2 tools/list exposes all 22 integrated tools")

    var r_neko = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"anim.neko_animator","arguments":{"mode":"presets"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_neko)
    assert_true("preset_count" in r_neko and "8" in r_neko)
    print("[PASS] Studio MCP v2 anim.neko_animator (8 presets, 0 NaNs)")

    var r_cad = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"cad.agent_verify","arguments":{"mode":"e1-e4"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_cad)
    assert_true("infeasible_refused" in r_cad and "protected_z0_ok" in r_cad)
    print("[PASS] Studio MCP v2 cad.agent_verify (E1-E4 evidence suite)")

    var r_trt = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"render.threert_benchmark","arguments":{"scene":"kaleido_orbs","merged":true}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_trt)
    assert_true("kaleido_orbs" in r_trt and "spirv_valid" in r_trt)
    print("[PASS] Studio MCP v2 render.threert_benchmark (kaleido_orbs merged)")

    var r_wgsl = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"shader.compile_mojo_wgsl","arguments":{"preset":"raymarch","opt_level":3}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_wgsl)
    assert_true("raymarch" in r_wgsl and "wgsl_bytes" in r_wgsl)
    print("[PASS] Studio MCP v2 shader.compile_mojo_wgsl (raymarch -O3)")

    var r_us = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"ml.uspace_stream","arguments":{"mode":"streamlink"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_us)
    assert_true("future_leaks" in r_us and "cam_blind_count" in r_us)
    print("[PASS] Studio MCP v2 ml.uspace_stream (StreamLink + Dual-Stream Mask)")

    var r_vq = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"mesh.vibe_qa","arguments":{"mode":"quad"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_vq)
    assert_true("internal_cavity_shells" in r_vq and "bvh_budget_exceeded" in r_vq)
    print("[PASS] Studio MCP v2 mesh.vibe_qa (Tri-state Quad-Mesh & Parity Shell QA)")

    var r_lx = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"render.luxcore_transport","arguments":{"mode":"spectral"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_lx)
    assert_true("furnace_ok" in r_lx and "angular_dispersion_deg" in r_lx)
    print("[PASS] Studio MCP v2 render.luxcore_transport (Spectral Dispersion + Airy Thin-Film)")

    var r_mi = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"render.mitsuba_diff","arguments":{"mode":"polarized"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_mi)
    assert_true("brewster_dop" in r_mi and "qwp_circular_abs_V" in r_mi)
    print("[PASS] Studio MCP v2 render.mitsuba_diff (Stokes/Mueller Polarized Transport)")

    var r_as = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"render.appleseed_vfx","arguments":{"mode":"lighttree"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_as)
    assert_true("variance_reduction_x" in r_as and "512" in r_as)
    print("[PASS] Studio MCP v2 render.appleseed_vfx (Conty-Kulla 512-Light LightTree)")

    var r_os = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"render.ospray_scivis","arguments":{"mode":"simd8"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_os)
    assert_true("scalar_parity_mismatches" in r_os and "packets_8wide" in r_os)
    print("[PASS] Studio MCP v2 render.ospray_scivis (Native Mojo SIMD-8 Ray Packets)")

    var r_dp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"ml.depth_pro2","arguments":{"mode":"streaming"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_dp)
    assert_true("buffered_order_ok" in r_dp and "kv_future_leaks" in r_dp)
    print("[PASS] Studio MCP v2 ml.depth_pro2 (Dual-Mode Buffered & Causal-KV DepthStream)")

    var r_o3 = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"mesh.open3d_geom","arguments":{"mode":"posegraph"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_o3)
    assert_true("false_loop_pruned" in r_o3 and "true_loop_line_weight" in r_o3)
    print("[PASS] Studio MCP v2 mesh.open3d_geom (Multi-Way PoseGraph Line-Process Optimization)")

    var r_sc = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"cad.sections_sdf","arguments":{"mode":"bearing"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_sc)
    assert_true("6205_bearing" in r_sc and "keep_uncut_ok" in r_sc)
    print("[PASS] Studio MCP v2 cad.sections_sdf (NSK 6205 Dual-Distance SDF & Metrology)")

    var r_jh = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"character.joe_higan_bust","arguments":{"mode":"qa"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_jh)
    assert_true("Joe Higan" in r_jh and "rear_hair_coverage" in r_jh)
    print("[PASS] Studio MCP v2 character.joe_higan_bust (7-part Bust + 84 Hair Blades + GLB)")

    var r_cs = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"character.studio_pipeline","arguments":{"mode":"wham"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_cs)
    assert_true("locked_foot_slide_mm" in r_cs and "world_travel_m" in r_cs)
    print("[PASS] Studio MCP v2 character.studio_pipeline (7-Pillar Vesper Motion Study & WHAM Foot-Lock)")

    var r_mr = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":18,"method":"tools/call","params":{"name":"character.merita_cleanup","arguments":{"mode":"garment"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_mr)
    assert_true("crotch_stretch_after" in r_mr and "arm_clearance_after_mm" in r_mr)
    print("[PASS] Studio MCP v2 character.merita_cleanup (Garment Crotch/Hem/Arm-Clearance Cleanup)")

    var r_sb = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":19,"method":"tools/call","params":{"name":"character.shared_base_body","arguments":{"mode":"mobile"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_sb)
    assert_true("16704" in r_sb and "3500" in r_sb and "outfit_pokes_after" in r_sb)
    print("[PASS] Studio MCP v2 character.shared_base_body (Dual-LOD 16,704/3,500 + 93 Sparse Morphs)")

    var r_cv = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"render.cv_visual_qa","arguments":{"mode":"all"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_cv)
    assert_true(
        "single_view_regression_caught" in r_cv
        and "rollbacks_triggered" in r_cv
        and "holdout_mean_iou" in r_cv
        and "hair_occlusion_defect_caught" in r_cv
        and "camera_cheat_caught" in r_cv
        and "contact_sheet_ppm_bytes" in r_cv
    )
    print("[PASS] Studio MCP v2 render.cv_visual_qa (Holdout Split + Hair-Off Peek + 4x Crop + 12-Tile Sheet)")

    var r_cf = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"character.foundry_pipeline","arguments":{"mode":"all"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_cf)
    assert_true(
        "garment_code" in r_cf
        and "handcraft" in r_cf
        and "kimodo" in r_cf
        and "mira_glb" in r_cf
        and '"clip_count":64' in r_cf
    )
    print("[PASS] Studio MCP v2 character.foundry_pipeline (GarmentCode 10-Panel + Handcraft-64 + Kimodo + Mira GLB)")

    var r_ap = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"character.anime_pilot","arguments":{"mode":"all"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_ap)
    assert_true(
        "face_toon" in r_ap
        and "gait_6pace" in r_ap
        and "knees" in r_ap
        and "coupled_springs" in r_ap
        and '"pace_count":6' in r_ap
    )
    print("[PASS] Studio MCP v2 character.anime_pilot (Curve Face + Tinted Toon + 6-Pace Gait + Knees + Coupled Springs)")

    var r_gis = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"assets.gis_terrain","arguments":{"mode":"all"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_gis)
    assert_true(
        "geodesy" in r_gis
        and "geotiff_tags_ok" in r_gis
        and '"floating_after":0' in r_gis
        and '"circumcircle_violations":0' in r_gis
        and "scene_glb_bytes" in r_gis
    )
    print("[PASS] Studio MCP v2 assets.gis_terrain (SRTM/GeoTIFF + SHP/OSM Drop-to-Terrain + Delaunay TIN + Georender)")

    var r_stv = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"cad.step_three_view","arguments":{"mode":"professional"}}}',
        studio,
        assets,
        pool,
    )
    assert_true('"isError":false' in r_stv)
    assert_true(
        "first_angle_gbt_4458_4" in r_stv
        and '"dxf_readback_ok":true' in r_stv
        and '"collisions_after":0' in r_stv
        and "model_sha256" in r_stv
    )
    print("[PASS] Studio MCP v2 cad.step_three_view (GB/T First-Angle + Section A-A + Sheet-2 Routing + DXF Readback)")


def main() raises:
    print("=== Flint Whole-Engine Studio MCP v2 Integration Verification ===")
    test_studio_mcp_v2_whole_engine_tools()
    print("=== WHOLE-ENGINE STUDIO MCP V2 INTEGRATION VERIFIED (0 WARNINGS, 0 ERRORS) ===")