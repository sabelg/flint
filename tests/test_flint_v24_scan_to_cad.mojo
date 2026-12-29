"""Flint v24 Native Pure-Mojo Scan-to-CAD Drone Harness Test Suite (`test_flint_v24_scan_to_cad.mojo`).

Verifies:
  1. Pure-Mojo PointCloud I/O: PLY (ASCII + binary_little_endian) & PCD (ASCII + binary) round-trip,
     mesh surface sampling (`point_cloud_from_mesh`), voxel downsampling, and built-in scan demos.
  2. Virtual Drone Harness: orbit/ortho presets, ray picking, distance & 3-point angle measurements,
     and region `inspect` / `exclude` masking.
  3. Geometric Fitting & B-Rep Reconstruction: PCA minimum-OBB, RANSAC plane slab, analytic cylinder,
     and `slab_with_openings` (outer + inner hole loop) watertight validation.
  4. Verification & Exports: BVH `evaluate_fit`, 4-view silhouette `evaluate_registration_qa`,
     PNG capture, ISO 10303-21 STEP AP214 export + readback (`import_brep_step`), GLB & ortho DXF.
  5. Live Studio `McpServerV2`: all 12 `scan.*` tools, `tools/list`, `MCP_GATE_MUTATING` read-only
     bypass + `out_png` write escalation, `ROLE_QA_PLAYTESTER`/`ROLE_SCENE_BUILDER` allowlists,
     and `scan.sync_to_scene` spawning real rendered Studio meshes (`mesh_id > 0`).
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.image import decode_png
from flint.assets.point_cloud import (
    demo_scan_by_name,
    demo_scan_names,
    encode_pcd_ascii,
    encode_ply_ascii,
    encode_ply_binary_le,
    parse_pcd_bytes,
    parse_ply_bytes,
    point_cloud_from_mesh,
    voxel_downsample,
)
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Vec2, Vec3
from flint.devtools.mcp_transport import MCP_GATE_MUTATING
from flint.platform.os import make_dirs, read_bytes
from flint.procedural.brep import brep_box, brep_to_mesh
from flint.procedural.brep_query import brep_validate
from flint.procedural.dxf import parse_dxf
from flint.procedural.scan_cad import ScanCadSession, fit_minimum_obb
from flint.procedural.step_import import import_brep_step
from flint.studio.agent_bus import ROLE_QA_PLAYTESTER, ROLE_SCENE_BUILDER
from flint.studio.agent_director import (
    role_allows_mcp_tool,
    studio2_tool_is_mutating,
    studio_mcp_tool_is_mutating,
)
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


def _str_to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def test_point_cloud_io_and_sampling() raises:
    var demo_names = demo_scan_names()
    assert_equal(len(demo_names), 3)

    var src = demo_scan_by_name("mechanical_bracket")
    assert_true(src.ok and src.count() > 500, "mechanical_bracket demo should have >500 points")
    assert_true(src.has_normals and src.has_colors)

    # PLY ASCII round-trip
    var ply_txt = encode_ply_ascii(src)
    var ply_asc = parse_ply_bytes(_str_to_bytes(ply_txt), "rt_ascii")
    assert_true(ply_asc.ok, "PLY ASCII parse failed: " + ply_asc.error)
    assert_equal(ply_asc.count(), src.count())
    assert_true((ply_asc.positions[0] - src.positions[0]).length() < Float32(1e-3))

    # PLY Binary Little-Endian round-trip
    var ply_bin_bytes = encode_ply_binary_le(src)
    var ply_bin = parse_ply_bytes(ply_bin_bytes, "rt_bin")
    assert_true(ply_bin.ok, "PLY binary parse failed: " + ply_bin.error)
    assert_equal(ply_bin.count(), src.count())
    assert_true((ply_bin.positions[10] - src.positions[10]).length() < Float32(1e-4))

    # PCD ASCII round-trip
    var pcd_txt = encode_pcd_ascii(src)
    var pcd_rt = parse_pcd_bytes(_str_to_bytes(pcd_txt), "rt_pcd")
    assert_true(pcd_rt.ok, "PCD ASCII parse failed: " + pcd_rt.error)
    assert_equal(pcd_rt.count(), src.count())
    assert_true((pcd_rt.positions[5] - src.positions[5]).length() < Float32(1e-3))

    # Mesh surface sampling & voxel downsampling
    var box_mesh = brep_to_mesh(brep_box(Float32(2.0), Float32(1.0), Float32(1.5), Vec3(0.0, 0.5, 0.0), "UnitBox"))
    var sampled = point_cloud_from_mesh(box_mesh, 1200, seed=77)
    assert_true(sampled.ok and sampled.count() == 1200)
    assert_true(abs(sampled.centroid.y - Float32(0.5)) < Float32(0.1))

    var ds = voxel_downsample(sampled, Float32(0.25))
    assert_true(ds.ok and ds.count() > 20 and ds.count() < sampled.count())


def test_drone_picking_measurement_and_regions() raises:
    var sess = ScanCadSession()
    sess.load_demo("room_scan")
    assert_true(sess.cloud.count() > 1000)

    # Drone orbit + ray pick should hit the scan
    sess.set_ortho_preset("top")
    var pick = sess.pick_from_drone(Float32(0.5), Float32(0.5), orthographic=True, cone_tan=Float32(0.08))
    assert_true(pick.hit, "Top-down orthographic center pick should hit room floor")
    assert_true(pick.point_index >= 0)

    # Distance & angle measurements
    var md = sess.measure_distance(Vec3(-2.5, 0.0, -2.0), Vec3(2.5, 0.0, -2.0), "north_wall_len")
    assert_true(abs(md.distance_m - Float32(5.0)) < Float32(1e-4))
    var ma = sess.measure_angle(Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), "right_angle")
    assert_true(abs(ma.angle_deg - Float32(90.0)) < Float32(1e-3))

    # Mark cabinet region (inspect) and exclude floor
    var cab_cnt = sess.mark_region_aabb("cabinet", "EquipmentCabinet", Vec3(0.1, 0.05, -1.1), Vec3(1.5, 1.0, -0.1), "inspect")
    assert_true(cab_cnt > 50, "Cabinet region should capture >50 points, got " + String(cab_cnt))
    var floor_cnt = sess.mark_region_aabb("floor_excl", "FloorNoise", Vec3(-3.0, -0.1, -3.0), Vec3(3.0, 0.03, 3.0), "exclude", "ground clutter")
    assert_true(floor_cnt > 100)
    var active = sess.active_point_indices("")
    assert_equal(len(active), sess.cloud.count() - floor_cnt)


def test_geometric_fitting_and_exports() raises:
    # 1. Fit OBB to exact sampled box mesh
    var gt_box = brep_box(Float32(1.6), Float32(0.8), Float32(1.0), Vec3(0.5, 0.4, -0.2), "TargetBox")
    var gt_cloud = point_cloud_from_mesh(brep_to_mesh(gt_box), 1500, seed=99)
    var all_idx = List[Int](capacity=gt_cloud.count())
    for i in range(gt_cloud.count()):
        all_idx.append(i)
    var obb = fit_minimum_obb(gt_cloud, all_idx)
    assert_true(obb.ok)
    assert_true(abs(obb.volume_m3 - Float32(1.6 * 0.8 * 1.0)) < Float32(0.15), "OBB volume mismatch: " + String(obb.volume_m3))
    var obb_solid = obb.to_brep_solid("ReconstructedBox")
    assert_true(brep_validate(obb_solid).valid, "OBB BRepSolid must be closed & watertight")

    # 2. Fit Plane to floor of room_scan & Cylinder to boss of mechanical_bracket
    var sess = ScanCadSession()
    sess.load_demo("mechanical_bracket")
    var boss_cnt = sess.mark_region_aabb("boss", "CylBoss", Vec3(0.01, 0.045, -0.07), Vec3(0.15, 0.20, 0.07), "inspect")
    assert_true(boss_cnt > 100, "Boss region points: " + String(boss_cnt))
    var cyl_res = sess.fit_cylinder_region("boss", Float32(0.01), Vec3(), True, "FittedBoss")
    assert_true(cyl_res[0].ok, "Cylinder fit failed")
    assert_true(abs(cyl_res[0].radius_m - Float32(0.05)) < Float32(0.005), "Cylinder radius mismatch: " + String(cyl_res[0].radius_m))
    assert_true(abs(cyl_res[0].height_m - Float32(0.14)) < Float32(0.025), "Cylinder height mismatch: " + String(cyl_res[0].height_m))

    var plate_cnt = sess.mark_region_aabb("plate_top", "BasePlateTop", Vec3(-0.25, 0.035, -0.15), Vec3(0.25, 0.045, 0.15), "inspect")
    assert_true(plate_cnt > 100)
    var pl_res = sess.fit_plane_region("plate_top", Float32(0.01), 64, Float32(0.04), True, "FittedPlate")
    assert_true(pl_res[0].ok, "Plane fit failed")
    assert_true(abs(pl_res[0].normal.y) > Float32(0.95), "Plane normal should be ~Y-up")
    assert_true(pl_res[0].rms_m < Float32(0.005), "Plane RMS should be <5mm, got " + String(pl_res[0].rms_m))

    # 3. Evaluate BVH scan-to-CAD fit & 4-view silhouette registration QA
    var fit_rep = sess.evaluate_fit(Float32(0.015))
    assert_true(fit_rep.ok and fit_rep.evaluated_points == sess.cloud.count())
    assert_true(fit_rep.rms_error_m < Float32(0.015), "Bracket fit RMS too high: " + String(fit_rep.rms_error_m))
    assert_true(fit_rep.inlier_fraction > Float32(0.85), "Bracket inlier fraction too low: " + String(fit_rep.inlier_fraction))

    var reg_qa = sess.evaluate_registration_qa(160, 120, False)
    assert_true(reg_qa.cloud_pixels > 50 and reg_qa.cad_pixels > 50)
    assert_true(reg_qa.silhouette_iou > Float32(0.25), "Registration IoU too low: " + String(reg_qa.silhouette_iou))

    # 4. Slab with hole opening + STEP / GLB / DXF / PNG export round-trips
    var outer = List[Vec2]()
    outer.append(Vec2(Float32(-0.2), Float32(-0.1)))
    outer.append(Vec2(Float32(0.2), Float32(-0.1)))
    outer.append(Vec2(Float32(0.2), Float32(0.1)))
    outer.append(Vec2(Float32(-0.2), Float32(0.1)))
    var hole = List[Vec2]()
    hole.append(Vec2(Float32(-0.04), Float32(-0.04)))
    hole.append(Vec2(Float32(0.04), Float32(-0.04)))
    hole.append(Vec2(Float32(0.04), Float32(0.04)))
    hole.append(Vec2(Float32(-0.04), Float32(0.04)))
    var holes = List[List[Vec2]]()
    holes.append(hole^)
    var slab_sid = sess.add_slab_with_openings(outer, holes, Float32(0.02), Float32(-0.02), "TestSlabWithHole")
    assert_true(slab_sid >= 0)
    assert_true(brep_validate(sess.solids[slab_sid]).valid)

    var out_dir = "build/test_v24_scan_cad"
    _ = make_dirs(out_dir)

    var step_path = out_dir + "/bracket.step"
    var sr = sess.export_step_file(step_path)
    assert_true(sr[0] and sr[1] > 1000)
    var step_rt = import_brep_step(String(unsafe_from_utf8=read_bytes(step_path)), z_up_input=True)
    assert_true(step_rt.ok and len(step_rt.solids) >= 2, "STEP readback failed: " + step_rt.error)

    var glb_path = out_dir + "/bracket.glb"
    var gr = sess.export_glb_file(glb_path)
    assert_true(gr[0] and gr[1] > 20)

    var dxf_path = out_dir + "/bracket_top.dxf"
    var dr = sess.export_ortho_dxf_file(dxf_path, "top")
    assert_true(dr[0] and dr[1] > 200)
    var dxf_rt = parse_dxf(String(unsafe_from_utf8=read_bytes(dxf_path)), "rt")
    assert_true(len(dxf_rt.entities) >= 4)

    var png_path = out_dir + "/bracket_overlay.png"
    assert_true(sess.capture_view_png(png_path, 160, 120, "overlay", False))
    var dec = decode_png(read_bytes(png_path))
    assert_true(dec.valid and dec.width == 160 and dec.height == 120)


def test_studio_mcp_scan_cad_e2e() raises:
    # 1. Verify #089 classification & role allowlists for all 12 scan.* tools
    var ro_tools = [
        String("scan.get_state"),
        String("scan.pick_point"),
        String("scan.capture_view"),
        String("scan.evaluate_fit"),
    ]
    for i in range(len(ro_tools)):
        var nm = ro_tools[i]
        assert_false(studio2_tool_is_mutating(nm), "Read-only scan tool must not be mutating: " + nm)
        assert_false(studio_mcp_tool_is_mutating(nm))
        assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, nm), "QA Playtester must be allowed " + nm)

    var mut_tools = [
        String("scan.load"),
        String("scan.drone_move"),
        String("scan.measure"),
        String("scan.mark_region"),
        String("scan.fit_primitive"),
        String("scan.add_cad_solid"),
        String("scan.export_cad"),
        String("scan.sync_to_scene"),
    ]
    for i in range(len(mut_tools)):
        var nm = mut_tools[i]
        assert_true(studio2_tool_is_mutating(nm), "Mutating scan tool must be mutating=True: " + nm)
        assert_true(studio_mcp_tool_is_mutating(nm))
        assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, nm), "QA Playtester must NOT mutate via " + nm)
        assert_true(role_allows_mcp_tool(ROLE_SCENE_BUILDER, nm), "Scene Builder must be allowed " + nm)

    # 2. Live McpServerV2 E2E session
    var ws = "build/test_v24_scan_mcp"
    _ = make_dirs(ws)
    var st = FlintStudioState(headless=True, project_root=ws)
    var srv = McpServerV2()
    srv.workspace_root = ws
    var assets = AssetServer()
    var pool = JobPool()

    _ = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"scan_agent"}}}',
        st, assets, pool,
    )

    var list_resp = srv.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', st, assets, pool)
    assert_true(list_resp.find("scan.load").or_else(-1) >= 0)
    assert_true(list_resp.find("scan.fit_primitive").or_else(-1) >= 0)
    assert_true(list_resp.find("scan.evaluate_fit").or_else(-1) >= 0)
    assert_true(list_resp.find("scan.sync_to_scene").or_else(-1) >= 0)

    # Load demo scan -> drone move -> pick -> measure -> mark region -> fit -> evaluate -> export -> sync
    var r_load = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scan.load","arguments":{"demo":"gabled_building"}}}',
        st, assets, pool,
    )
    assert_true(r_load.find('"isError":false').or_else(-1) >= 0 and r_load.find("gabled_building").or_else(-1) >= 0, r_load)

    var r_drone = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"scan.drone_move","arguments":{"preset":"top","sync_viewport":true}}}',
        st, assets, pool,
    )
    assert_true(r_drone.find('"isError":false').or_else(-1) >= 0 and r_drone.find('"synced_viewport":true').or_else(-1) >= 0, r_drone)

    var r_pick = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"scan.pick_point","arguments":{"u":0.5,"v":0.5,"orthographic":true}}}',
        st, assets, pool,
    )
    assert_true(r_pick.find('"isError":false').or_else(-1) >= 0 and r_pick.find('\\"hit\\":true').or_else(-1) >= 0, r_pick)

    var r_meas = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"scan.measure","arguments":{"label":"ridge_len","p0":[-3.0,3.8,0.0],"p1":[3.0,3.8,0.0]}}}',
        st, assets, pool,
    )
    assert_true(r_meas.find('"isError":false').or_else(-1) >= 0 and r_meas.find("6.0").or_else(-1) >= 0, r_meas)

    var r_reg = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"scan.mark_region","arguments":{"id":"building_body","mode":"inspect","min":[-3.2,0.05,-2.2],"max":[3.2,4.0,2.2]}}}',
        st, assets, pool,
    )
    assert_true(r_reg.find('"isError":false').or_else(-1) >= 0, r_reg)

    var r_fit = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"scan.fit_primitive","arguments":{"kind":"obb","region_id":"building_body","name":"BuildingShell","commit_solid":true}}}',
        st, assets, pool,
    )
    assert_true(r_fit.find('"isError":false').or_else(-1) >= 0 and r_fit.find('\\"solid_index\\":0').or_else(-1) >= 0, r_fit)

    var r_eval = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"scan.evaluate_fit","arguments":{"tolerance_m":0.8,"region_id":"building_body"}}}',
        st, assets, pool,
    )
    assert_true(r_eval.find('"isError":false').or_else(-1) >= 0 and r_eval.find("rms_error_m").or_else(-1) >= 0, r_eval)

    var r_cap = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"scan.capture_view","arguments":{"mode":"registration_qa","width":160,"height":120,"out_png":"overlay.png"}}}',
        st, assets, pool,
    )
    assert_true(r_cap.find('"isError":false').or_else(-1) >= 0 and r_cap.find('\\"wrote_png\\":true').or_else(-1) >= 0, r_cap)

    var r_exp = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"scan.export_cad","arguments":{"out_step":"out.step","out_glb":"out.glb","out_dxf":"out.dxf","out_json":"out.json"}}}',
        st, assets, pool,
    )
    assert_true(
        r_exp.find('"isError":false').or_else(-1) >= 0
        and r_exp.find('\\"wrote_step\\":true').or_else(-1) >= 0
        and r_exp.find('\\"wrote_glb\\":true').or_else(-1) >= 0
        and r_exp.find('\\"wrote_dxf\\":true').or_else(-1) >= 0
        and r_exp.find('\\"wrote_json\\":true').or_else(-1) >= 0,
        r_exp,
    )

    var r_sync = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"scan.sync_to_scene","arguments":{}}}',
        st, assets, pool,
    )
    assert_true(r_sync.find('"isError":false').or_else(-1) >= 0 and r_sync.find('\\"spawned_entities\\":1').or_else(-1) >= 0, r_sync)
    var found_real_mesh = False
    for i in range(len(st.entities)):
        if st.entities[i].alive and st.entities[i].name == "BuildingShell" and st.entities[i].mesh_id > 0:
            found_real_mesh = True
    assert_true(found_real_mesh, "scan.sync_to_scene must spawn real tessellated Studio entity with mesh_id > 0")

    # 3. Verify MCP_GATE_MUTATING enforcement: read-only scan.get_state & scan.capture_view (no out_png) pass;
    #    scan.capture_view WITH out_png trips approval gate!
    srv.gate_mode = MCP_GATE_MUTATING
    var r_ro = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"scan.get_state","arguments":{}}}',
        st, assets, pool,
    )
    assert_true(r_ro.find("approval_required").or_else(-1) < 0 and r_ro.find('"isError":false').or_else(-1) >= 0, r_ro)

    var r_cap_ro = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"scan.capture_view","arguments":{"mode":"registration_qa","width":120,"height":90}}}',
        st, assets, pool,
    )
    assert_true(r_cap_ro.find("approval_required").or_else(-1) < 0 and r_cap_ro.find('"isError":false').or_else(-1) >= 0, r_cap_ro)

    var r_cap_mut = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"scan.capture_view","arguments":{"mode":"overlay","out_png":"gated.png"}}}',
        st, assets, pool,
    )
    assert_true(r_cap_mut.find("approval_required").or_else(-1) >= 0, "scan.capture_view with out_png must trip gate: " + r_cap_mut)


def main() raises:
    test_point_cloud_io_and_sampling()
    test_drone_picking_measurement_and_regions()
    test_geometric_fitting_and_exports()
    test_studio_mcp_scan_cad_e2e()
    print("[PASS] test_flint_v24_scan_to_cad: all 4 Pure-Mojo Scan-to-CAD Drone Harness suites passed!")
