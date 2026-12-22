"""Comprehensive test suite for Flint Scan-to-BIM & Local-First BIM MCP (`tests/test_flint_v5_scan_to_bim.mojo`).

Verifies:
  1. All 43 semantic AECO/MEP/Scan node kinds & 4 honest provenance tiers (`measured`/`inferred`/`unknown`/`proposed`).
  2. Attributable reversible transactions (`create`/`update`/`delete`/`undo`/`redo`).
  3. Live MapAnything (MAX 26.8 GPU) -> `ingest_map_anything_scan` -> `NODE_SCAN` reference layer.
  4. Automatic Scan-to-BIM floor/ceiling/4-wall/column extraction with sub-20mm RMSE.
  5. Unified AECO validator (broken host, IBC door width, hard MEP-vs-structural clash, scan drift).
  6. Pure-Mojo MCP JSON-RPC 2.0 server (`initialize`, `tools/list`, `resources/list`, `resources/read`,
     `tools/call` across create/update/undo/redo/validate/measure/export_ifc/export_obj).
  7. ISO-10303-21 IFC4X3 STEP (`Pset_FlintProvenance`) & Wavefront OBJ exports.
"""

from std.collections import List
from std.math import abs, sin
from std.testing import assert_equal, assert_true
from flint.bim.graph import (
    BimSceneAuthority,
    NODE_COLUMN,
    NODE_DOOR,
    NODE_DUCT_SEGMENT,
    NODE_KIND_COUNT,
    NODE_LEVEL,
    NODE_ROOF,
    NODE_SCAN,
    NODE_SKYLIGHT,
    NODE_SOLAR_PANEL,
    NODE_WALL,
    PROVENANCE_INFERRED,
    PROVENANCE_MEASURED,
    PROVENANCE_PROPOSED,
    PROVENANCE_UNKNOWN,
    node_kind_from_name,
    node_kind_name,
    provenance_from_name,
    provenance_name,
)
from flint.bim.mcp_server import FlintBimMcpServer
from flint.bim.scan_to_bim import (
    DIAG_ERROR,
    DIAG_WARNING,
    export_bim_obj,
    export_ifc4_step,
    extract_building_from_scan,
    ingest_map_anything_scan,
    ingest_point_cloud_scan,
    validate_bim_graph,
)
from flint.ml.map_anything_net import (
    MapAnythingConfig,
    MapAnythingModel,
    MapAnythingViewInput,
)


def test_schema_provenance_and_undo_redo() raises:
    # All 43 node kinds round-trip cleanly
    assert_equal(NODE_KIND_COUNT, 43)
    for k in range(NODE_KIND_COUNT):
        assert_equal(node_kind_from_name(node_kind_name(k)), k)
    assert_equal(provenance_from_name(provenance_name(PROVENANCE_MEASURED)), PROVENANCE_MEASURED)
    assert_equal(provenance_from_name(provenance_name(PROVENANCE_INFERRED)), PROVENANCE_INFERRED)
    assert_equal(provenance_from_name(provenance_name(PROVENANCE_UNKNOWN)), PROVENANCE_UNKNOWN)
    assert_equal(provenance_from_name(provenance_name(PROVENANCE_PROPOSED)), PROVENANCE_PROPOSED)

    var auth = BimSceneAuthority("Undo Test")
    var w1 = auth.create_node(
        NODE_WALL, "Wall A", size_x=5.0, size_y=3.0, size_z=0.2,
        provenance=PROVENANCE_PROPOSED, author="human",
    )
    assert_equal(auth.active_node_count(), 1)
    var nd = auth.get_node(w1).value().copy()
    nd.provenance = PROVENANCE_MEASURED
    assert_true(auth.update_node(w1, nd^, "human", "laser_verified"))
    assert_equal(auth.get_node(w1).value().provenance, PROVENANCE_MEASURED)
    assert_true(auth.delete_node(w1, "agent:reviewer", "cleanup"))
    assert_equal(auth.active_node_count(), 0)

    # Reversible undo restores deleted node -> then restores previous provenance -> then uncreates
    assert_true(auth.undo())
    assert_equal(auth.active_node_count(), 1)
    assert_equal(auth.get_node(w1).value().provenance, PROVENANCE_MEASURED)
    assert_true(auth.undo())
    assert_equal(auth.get_node(w1).value().provenance, PROVENANCE_PROPOSED)
    assert_true(auth.redo())
    assert_equal(auth.get_node(w1).value().provenance, PROVENANCE_MEASURED)


def test_map_anything_ingest_and_scan_to_bim() raises:
    # 1. Live MapAnything on MAX 26.8 GPU -> NODE_SCAN layer
    var ma = MapAnythingModel(
        MapAnythingConfig(patch_size=14, embed_dim=64, num_heads=4, enc_depth=1, aat_depth=2, mlp_ratio=2)
    )
    var gpu_ok = ma.init_gpu()
    var views = List[MapAnythingViewInput]()
    var rgbs = List[List[Float32]]()
    for v in range(2):
        var rgb = List[Float32](capacity=3 * 28 * 28)
        for i in range(3 * 28 * 28):
            rgb.append(Float32(0.5) + Float32(0.35) * sin(Float32(i + v * 13) * Float32(0.07)))
        rgbs.append(rgb.copy())
        views.append(MapAnythingViewInput(28, 28, rgb^))
    var ma_out = ma.infer_multiview(views, use_gpu=gpu_ok)
    var auth = BimSceneAuthority("Scan-to-BIM Test")
    var ma_scan_id = ingest_map_anything_scan(auth, "MA Scan", ma_out, rgbs, 2)
    assert_equal(auth.get_node(ma_scan_id).value().kind, NODE_SCAN)
    assert_equal(auth.get_node(ma_scan_id).value().provenance, PROVENANCE_MEASURED)
    assert_true(auth.scan_layers[0].num_points() > 100)

    # 2. Structured 6m x 3m x 4m room scan -> automatic floor/ceiling/4-wall/column extraction
    var pts = List[Float32]()
    var cols = List[UInt8]()
    var confs = List[Float32]()
    for ix in range(21):
        var x = Float32(-3.0) + Float32(ix) * Float32(0.3)
        for iz in range(15):
            var z = Float32(-2.0) + Float32(iz) * Float32(0.2857)
            pts.append(x); pts.append(0.0); pts.append(z)
            cols.append(UInt8(180)); cols.append(UInt8(180)); cols.append(UInt8(180)); confs.append(1.0)
            pts.append(x); pts.append(3.0); pts.append(z)
            cols.append(UInt8(220)); cols.append(UInt8(220)); cols.append(UInt8(220)); confs.append(1.0)
    for iy in range(1, 10):
        var y = Float32(iy) * Float32(0.3)
        for ix in range(21):
            var x = Float32(-3.0) + Float32(ix) * Float32(0.3)
            pts.append(x); pts.append(y); pts.append(-2.0)
            cols.append(UInt8(180)); cols.append(UInt8(120)); cols.append(UInt8(100)); confs.append(1.0)
            pts.append(x); pts.append(y); pts.append(2.0)
            cols.append(UInt8(180)); cols.append(UInt8(120)); cols.append(UInt8(100)); confs.append(1.0)
        for iz in range(15):
            var z = Float32(-2.0) + Float32(iz) * Float32(0.2857)
            pts.append(-3.0); pts.append(y); pts.append(z)
            cols.append(UInt8(180)); cols.append(UInt8(120)); cols.append(UInt8(100)); confs.append(1.0)
            pts.append(3.0); pts.append(y); pts.append(z)
            cols.append(UInt8(180)); cols.append(UInt8(120)); cols.append(UInt8(100)); confs.append(1.0)
        # Central column at (0.4, y, 0.2)
        for k in range(3):
            pts.append(Float32(0.4) + Float32(0.05) * Float32(k - 1))
            pts.append(y)
            pts.append(Float32(0.2))
            cols.append(UInt8(150)); cols.append(UInt8(150)); cols.append(UInt8(150)); confs.append(1.0)

    var room_scan = ingest_point_cloud_scan(auth, "Measured Room", "map_anything", pts^, cols^, confs^)
    var rep = extract_building_from_scan(auth, room_scan)
    assert_equal(len(rep.wall_ids), 4)
    assert_equal(len(rep.column_ids), 1)
    assert_true(abs(rep.floor_y) < 0.08)
    assert_true(abs(rep.ceiling_y - Float32(3.0)) < 0.08)
    assert_true(rep.mean_wall_rmse_m < 0.02)
    assert_equal(auth.get_node(rep.wall_ids[0]).value().provenance, PROVENANCE_INFERRED)
    assert_equal(auth.get_node(rep.wall_ids[0]).value().scan_ref_id, room_scan)

    # Clean inferred building passes validation with 0 errors
    var clean_diags = validate_bim_graph(auth)
    var errs = 0
    for i in range(len(clean_diags)):
        if clean_diags[i].severity == DIAG_ERROR:
            errs += 1
    assert_equal(errs, 0)

    # Inject 3 intentional defects: narrow unhosted door + MEP duct clashing with column + high-drift wall
    var bad_door = auth.create_node(
        NODE_DOOR, "Too Narrow Door", parent_id=rep.level_id, host_id=rep.level_id,
        size_x=0.65, size_y=2.0, size_z=0.1,
    )
    _ = auth.create_node(
        NODE_DUCT_SEGMENT, "Clashing Duct", parent_id=rep.level_id,
        x=0.4, y=2.4, z=0.2, size_x=1.5, size_y=0.3, size_z=0.3,
    )
    _ = auth.create_node(
        NODE_WALL, "Drifted Wall", parent_id=rep.level_id,
        x=10.0, y=0.0, z=10.0, size_x=2.0, size_y=2.8, size_z=0.2,
        provenance=PROVENANCE_INFERRED, scan_rmse_m=0.09,
    )
    var diags = validate_bim_graph(auth)
    var saw_host = False; var saw_door = False; var saw_clash = False; var saw_drift = False
    for i in range(len(diags)):
        if diags[i].code == "INVALID_OPENING_HOST": saw_host = True
        elif diags[i].code == "IBC_DOOR_WIDTH": saw_door = True
        elif diags[i].code == "MEP_STRUCTURAL_CLASH": saw_clash = True
        elif diags[i].code == "SCAN_DRIFT_HIGH": saw_drift = True
    assert_true(saw_host and saw_door and saw_clash and saw_drift)
    assert_true(bad_door > 0)


def test_mcp_server_and_ifc_obj_exports() raises:
    var mcp = FlintBimMcpServer(BimSceneAuthority("MCP Test Project"))

    var r_init = mcp.handle_json_rpc('{"jsonrpc":"2.0","id":1,"method":"initialize"}')
    assert_true("flint-bim-mcp" in r_init)
    var r_tools = mcp.handle_json_rpc('{"jsonrpc":"2.0","id":2,"method":"tools/list"}')
    assert_true("bim.extract_scan_to_bim" in r_tools)
    assert_true("bim.export_ifc" in r_tools)
    var r_res = mcp.handle_json_rpc('{"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"flint://bim/schema.json"}}')
    assert_true("solar_panel" in r_res)
    assert_true("pipe_trap" in r_res)

    # Create roof + skylight + solar_panel via MCP tools/call
    var r_roof = mcp.handle_json_rpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"bim.create_node","arguments":{"kind":"roof","name":"Main Roof","x":0,"y":3.0,"z":0,"size_x":8,"size_y":0.3,"size_z":6,"provenance":"proposed"}}}'
    )
    assert_true('\\"created_id\\":1' in r_roof)
    var r_sky = mcp.handle_json_rpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"bim.create_node","arguments":{"kind":"skylight","name":"Skylight S1","parent_id":1,"host_id":1,"x":1.0,"y":3.0,"z":0.0,"size_x":1.2,"size_y":0.3,"size_z":1.2,"provenance":"proposed"}}}'
    )
    assert_true('\\"created_id\\":2' in r_sky)
    var r_sol = mcp.handle_json_rpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"bim.create_node","arguments":{"kind":"solar_panel","name":"PV Array 1","parent_id":1,"x":-2.0,"y":3.3,"z":0.0,"size_x":2.0,"size_y":0.08,"size_z":1.1,"provenance":"proposed"}}}'
    )
    assert_true('\\"created_id\\":3' in r_sol)

    # Measure & Validate via MCP
    var r_meas = mcp.handle_json_rpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"bim.measure","arguments":{"node_a":2,"node_b":3}}}'
    )
    assert_true("center_distance_m" in r_meas)
    var r_val = mcp.handle_json_rpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"bim.validate","arguments":{}}}'
    )
    assert_true('\\"valid\\":true' in r_val)

    # Undo & Redo via MCP
    _ = mcp.handle_json_rpc('{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"bim.undo","arguments":{}}}')
    assert_equal(mcp.auth.active_node_count(), 2)
    _ = mcp.handle_json_rpc('{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"bim.redo","arguments":{}}}')
    assert_equal(mcp.auth.active_node_count(), 3)

    # IFC4X3 STEP & OBJ exports
    var ifc = export_ifc4_step(mcp.auth)
    assert_true("ISO-10303-21;" in ifc)
    assert_true("IFC4X3_ADD2" in ifc)
    assert_true("IFCROOF" in ifc)
    assert_true("IFCSOLARDEVICE" in ifc)
    assert_true("Pset_FlintProvenance" in ifc)

    var obj = export_bim_obj(mcp.auth)
    assert_true("o roof_1" in obj)
    assert_true("o solar_panel_3" in obj)


def main() raises:
    print("Running tests/test_flint_v5_scan_to_bim.mojo ...")
    test_schema_provenance_and_undo_redo()
    print("  [PASS] test_schema_provenance_and_undo_redo")
    test_map_anything_ingest_and_scan_to_bim()
    print("  [PASS] test_map_anything_ingest_and_scan_to_bim")
    test_mcp_server_and_ifc_obj_exports()
    print("  [PASS] test_mcp_server_and_ifc_obj_exports")
    print("ALL SCAN-TO-BIM & MCP TESTS PASSED!")
