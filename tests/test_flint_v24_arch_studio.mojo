"""Flint v24 Pure-Mojo Architectural Studio Test Suite (`test_flint_v24_arch_studio.mojo`).

Verifies:
  1. 3D Zoning Envelope Massing: watertight base + upper sky-exposure stepback tiers, lot coverage cap,
     FAR/ZFA metrics, compliant vs violating massing detection, and STEP AP214 readback + GLB export.
  2. Workplace Space Programmer & IBC-Style Occupancy/Egress Calculator: compiles headcount brief into
     validated 100%-connected FloorplanSpec, verifies requirements contract, exports DXF/SVG/GLB.
  3. Hidden-Line-Removed Axonometric Thinline Vector Sheet: projects B-Rep solids + horizontal cut plane
     into A-CUT / A-OUTLINE / A-CREASE / A-HIDDEN layers in both SVG and parsed ASCII DXF.
  4. 1:1 Architectural BOM & DXF Quantity Takeoff: exact 1:1 accounting, CSI divisions, CSV export,
     and DXF INSERT block count extraction with position evidence.
  5. Live Studio `McpServerV2` E2E: all 6 `arch.*` tools, cross-tool integration with `scan.*`,
     `#089` QA/Builder role allowlists, `MCP_GATE_MUTATING` read-only bypass + file-write escalation,
     and `arch.sync_to_scene` spawning real rendered Studio meshes (`mesh_id > 0`).
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.devtools.mcp_transport import MCP_GATE_MUTATING
from flint.platform.os import make_dirs, read_bytes
from flint.procedural.arch_studio import (
    AxonSheetConfig,
    WorkplaceProgramSpec,
    ZoningEnvelopeSpec,
    build_zoning_envelope,
    check_massing_against_zoning,
    compile_workplace_program,
    compute_solids_bom,
    export_program_deliverables,
    export_zoning_step_and_glb,
    extract_dxf_quantities,
    project_axon_sheet,
    verify_floorplan_requirements,
)
from flint.procedural.brep import BRepSolid, brep_box, cad_preset_by_name
from flint.procedural.brep_query import brep_validate
from flint.procedural.dxf import DxfBlock, DxfDocument, parse_dxf
from flint.procedural.step_import import import_brep_step
from flint.studio.agent_bus import ROLE_QA_PLAYTESTER, ROLE_SCENE_BUILDER
from flint.studio.agent_director import (
    role_allows_mcp_tool,
    studio2_tool_is_mutating,
    studio_mcp_tool_is_mutating,
)
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


def test_zoning_envelope_and_compliance() raises:
    var spec = ZoningEnvelopeSpec(
        district_code="R7A-Contextual",
        lot_width_m=Float32(24.0),
        lot_depth_m=Float32(30.0),
        front_setback_m=Float32(3.0),
        rear_setback_m=Float32(6.0),
        side_left_setback_m=Float32(2.4),
        side_right_setback_m=Float32(2.4),
        base_height_m=Float32(15.0),
        max_height_m=Float32(24.0),
        upper_stepback_front_m=Float32(3.0),
        upper_stepback_rear_m=Float32(2.0),
        max_far=Float32(4.0),
        max_lot_coverage=Float32(0.65),
    )
    var z = build_zoning_envelope(spec)
    assert_true(z.ok, "Zoning envelope failed: " + z.error)
    assert_true(z.has_upper_tier)
    assert_true(brep_validate(z.base_solid).valid, "Base zoning solid must be watertight")
    assert_true(brep_validate(z.upper_solid).valid, "Upper zoning solid must be watertight")
    assert_true(abs(z.lot_area_m2 - Float32(720.0)) < Float32(0.1))
    assert_true(abs(z.max_zfa_m2 - Float32(2880.0)) < Float32(0.1))
    assert_true(z.effective_coverage <= Float32(0.651))

    # Compliant massing inside base envelope
    var ok_solids = List[BRepSolid]()
    ok_solids.append(brep_box(Float32(14.0), Float32(12.0), Float32(16.0), Vec3(0.0, 6.0, 0.0), "CompliantTower"))
    var c_ok = check_massing_against_zoning(z, spec, ok_solids)
    assert_true(c_ok.compliant and c_ok.height_ok and c_ok.setback_ok and c_ok.far_ok)

    # Violating massing: exceeds max_height_m (30m > 24m) and breaches front setback
    var bad_solids = List[BRepSolid]()
    bad_solids.append(brep_box(Float32(22.0), Float32(30.0), Float32(28.0), Vec3(0.0, 15.0, 0.0), "OverheightTower"))
    var c_bad = check_massing_against_zoning(z, spec, bad_solids)
    assert_false(c_bad.compliant)
    assert_false(c_bad.height_ok)
    assert_false(c_bad.setback_ok)
    assert_true(len(c_bad.violations) >= 2)

    # Export STEP AP214 & GLB and verify STEP readback
    var out_dir = "build/test_v24_arch"
    _ = make_dirs(out_dir)
    var step_p = out_dir + "/zoning.step"
    var glb_p = out_dir + "/zoning.glb"
    var exp = export_zoning_step_and_glb(z, step_p, glb_p)
    assert_true(exp[0] and exp[1] > 1000)
    assert_true(exp[2] and exp[3] >= 24)
    var rt = import_brep_step(String(unsafe_from_utf8=read_bytes(step_p)), z_up_input=True)
    assert_true(rt.ok and len(rt.solids) == 2, "Zoning STEP readback failed: " + rt.error)


def test_workplace_program_and_requirements() raises:
    var spec = WorkplaceProgramSpec("FlintDesignHQ", headcount=44, seat_sharing_ratio=Float32(1.1))
    var pres = compile_workplace_program(spec)
    assert_true(pres.ok, "Compiled workplace floorplan should pass validation")
    assert_equal(pres.planned_seats, 40)
    assert_true(pres.total_occupant_load > 20)
    assert_true(pres.required_door_egress_width_m >= Float32(0.914))
    assert_true(pres.validation.reachable_rooms == pres.validation.total_rooms)

    var vrep = verify_floorplan_requirements(pres.floorplan)
    assert_true(vrep.ok and vrep.total_checks == 5 and vrep.failed_checks == 0)

    var out_dir = "build/test_v24_arch"
    _ = make_dirs(out_dir)
    var exp = export_program_deliverables(pres, out_dir + "/program.dxf", out_dir + "/program.svg", out_dir + "/program.glb")
    assert_true(exp[0] and exp[1] and exp[2] and exp[3] > 20)


def test_axon_thinline_and_bom_takeoff() raises:
    # Axonometric thinline sheet with horizontal cutaway plane
    var solids = List[BRepSolid]()
    solids.append(cad_preset_by_name("polysolid_room"))
    solids.append(brep_box(Float32(0.8), Float32(0.75), Float32(0.5), Vec3(0.0, 0.375, 0.0), "WorkDesk"))
    var cfg = AxonSheetConfig("Studio Cutaway Axon", Float32(45.0), Float32(35.264), True, True, Float32(1.1))
    var ax = project_axon_sheet(solids, cfg)
    assert_true(ax.ok)
    assert_true(ax.total_segments >= 12)
    assert_true(ax.cut_segments >= 4, "Expected horizontal cut segments, got " + String(ax.cut_segments))
    assert_true(ax.silhouette_segments >= 4, "Expected silhouette segments, got " + String(ax.silhouette_segments))
    assert_true(ax.svg_text.find('id="A-CUT"').or_else(-1) >= 0 and ax.svg_text.find('id="A-OUTLINE"').or_else(-1) >= 0)
    var dxf_rt = parse_dxf(ax.dxf_text, "axon_rt")
    assert_true(len(dxf_rt.entities) >= ax.total_segments)

    # 1:1 Architectural BOM takeoff
    solids.append(brep_box(Float32(0.8), Float32(0.75), Float32(0.5), Vec3(1.2, 0.375, 0.0), "WorkDesk"))
    var bom = compute_solids_bom(solids, "StudioFitout", "Flint B-Rep")
    assert_true(bom.ok and bom.one_to_one_verified)
    assert_equal(bom.total_instances, 3)
    assert_equal(bom.accounted_instances, 3)
    assert_equal(len(bom.lines), 2)  # polysolid_room (1) + WorkDesk (2)
    assert_true(bom.to_csv().find("12 00 00 Furnishings").or_else(-1) >= 0)

    # DXF INSERT block quantity extraction with position evidence
    var dxf = DxfDocument("ffe_plan", "mm")
    var blk = DxfBlock("CHAIR_TASK")
    dxf.add_block(blk^)
    dxf.add_insert("CHAIR_TASK", Float32(1000.0), Float32(2000.0), Float32(1.0), Float32(1.0), Float32(0.0), "A-FURN")
    dxf.add_insert("CHAIR_TASK", Float32(2500.0), Float32(2000.0), Float32(1.0), Float32(1.0), Float32(0.0), "A-FURN")
    dxf.add_insert("CHAIR_TASK", Float32(4000.0), Float32(2000.0), Float32(1.0), Float32(1.0), Float32(0.0), "A-FURN")
    var qrows = extract_dxf_quantities(dxf)
    var found_chairs = 0
    for i in range(len(qrows)):
        if qrows[i].symbol_or_layer == "CHAIR_TASK":
            found_chairs = qrows[i].count
            assert_equal(len(qrows[i].sample_positions), 3)
    assert_equal(found_chairs, 3)


def test_studio_mcp_arch_e2e() raises:
    # 1. Verify #089 classification & role allowlists for all 6 arch.* tools
    var ro_tools = [
        String("arch.verify_requirements"),
        String("arch.bom_takeoff"),
        String("arch.axon_sheet"),
    ]
    for i in range(len(ro_tools)):
        var nm = ro_tools[i]
        assert_false(studio2_tool_is_mutating(nm), "Read-only arch tool must not be mutating: " + nm)
        assert_false(studio_mcp_tool_is_mutating(nm))
        assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, nm))

    var mut_tools = [
        String("arch.zoning_envelope"),
        String("arch.space_program"),
        String("arch.sync_to_scene"),
    ]
    for i in range(len(mut_tools)):
        var nm = mut_tools[i]
        assert_true(studio2_tool_is_mutating(nm), "Mutating arch tool must be mutating=True: " + nm)
        assert_true(studio_mcp_tool_is_mutating(nm))
        assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, nm))
        assert_true(role_allows_mcp_tool(ROLE_SCENE_BUILDER, nm))

    # 2. Live McpServerV2 E2E integrating scan.* + arch.*
    var ws = "build/test_v24_arch_mcp"
    _ = make_dirs(ws)
    var st = FlintStudioState(headless=True, project_root=ws)
    var srv = McpServerV2()
    srv.workspace_root = ws
    var assets = AssetServer()
    var pool = JobPool()

    _ = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"arch_agent"}}}',
        st, assets, pool,
    )

    var list_resp = srv.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', st, assets, pool)
    assert_true(list_resp.find("arch.zoning_envelope").or_else(-1) >= 0)
    assert_true(list_resp.find("arch.space_program").or_else(-1) >= 0)
    assert_true(list_resp.find("arch.axon_sheet").or_else(-1) >= 0)
    assert_true(list_resp.find("arch.bom_takeoff").or_else(-1) >= 0)

    # Load a scan + fit an OBB, then verify it against a 3D zoning envelope!
    _ = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scan.load","arguments":{"demo":"gabled_building"}}}',
        st, assets, pool,
    )
    _ = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"scan.fit_primitive","arguments":{"kind":"obb","name":"ScannedBuilding","commit_solid":true}}}',
        st, assets, pool,
    )

    var r_zon = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"arch.zoning_envelope","arguments":{"district_code":"R7A","lot_width_m":24,"lot_depth_m":30,"check_source":"scan","out_step":"zoning.step","out_glb":"zoning.glb"}}}',
        st, assets, pool,
    )
    assert_true(
        r_zon.find('"isError":false').or_else(-1) >= 0
        and r_zon.find('\\"compliant\\":true').or_else(-1) >= 0
        and r_zon.find('\\"wrote_step\\":true').or_else(-1) >= 0
        and r_zon.find('\\"wrote_glb\\":true').or_else(-1) >= 0,
        r_zon,
    )

    var r_prog = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"arch.space_program","arguments":{"project_name":"StudioHQ","headcount":36,"out_dxf":"plan.dxf","out_svg":"plan.svg","out_glb":"greybox.glb"}}}',
        st, assets, pool,
    )
    assert_true(
        r_prog.find('"isError":false').or_else(-1) >= 0
        and r_prog.find('\\"wrote_dxf\\":true').or_else(-1) >= 0
        and r_prog.find('\\"wrote_svg\\":true').or_else(-1) >= 0
        and r_prog.find('\\"wrote_glb\\":true').or_else(-1) >= 0,
        r_prog,
    )

    var r_ver = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"arch.verify_requirements","arguments":{}}}',
        st, assets, pool,
    )
    assert_true(r_ver.find('"isError":false').or_else(-1) >= 0 and r_ver.find('\\"failed_checks\\":0').or_else(-1) >= 0, r_ver)

    var r_axon = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"arch.axon_sheet","arguments":{"source":"zoning","has_cut_plane":true,"cut_y_m":10.0,"out_svg":"axon.svg","out_dxf":"axon.dxf"}}}',
        st, assets, pool,
    )
    assert_true(
        r_axon.find('"isError":false').or_else(-1) >= 0
        and r_axon.find('\\"wrote_svg\\":true').or_else(-1) >= 0
        and r_axon.find('\\"wrote_dxf\\":true').or_else(-1) >= 0,
        r_axon,
    )

    var r_bom = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"arch.bom_takeoff","arguments":{"source":"zoning","out_csv":"bom.csv","out_json":"bom.json"}}}',
        st, assets, pool,
    )
    assert_true(
        r_bom.find('"isError":false').or_else(-1) >= 0
        and r_bom.find('\\"one_to_one_verified\\":true').or_else(-1) >= 0
        and r_bom.find('\\"wrote_csv\\":true').or_else(-1) >= 0,
        r_bom,
    )

    var r_dxf_q = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"arch.bom_takeoff","arguments":{"dxf_path":"plan.dxf"}}}',
        st, assets, pool,
    )
    assert_true(r_dxf_q.find('"isError":false').or_else(-1) >= 0 and r_dxf_q.find("dxf_quantity_extract").or_else(-1) >= 0, r_dxf_q)

    var r_sync = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"arch.sync_to_scene","arguments":{"include_zoning":true,"include_program":true}}}',
        st, assets, pool,
    )
    assert_true(r_sync.find('"isError":false').or_else(-1) >= 0 and r_sync.find('\\"spawned_entities\\":3').or_else(-1) >= 0, r_sync)
    var spawned_real = 0
    for i in range(len(st.entities)):
        if st.entities[i].alive and st.entities[i].mesh_id > 0:
            spawned_real += 1
    assert_true(spawned_real >= 3, "arch.sync_to_scene must spawn real tessellated Studio meshes")

    # 3. Verify MCP_GATE_MUTATING: read-only arch.axon_sheet/arch.bom_takeoff pass without out_*; trip gate with out_*!
    srv.gate_mode = MCP_GATE_MUTATING
    var r_ro_ax = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"arch.axon_sheet","arguments":{"source":"zoning"}}}',
        st, assets, pool,
    )
    assert_true(r_ro_ax.find("approval_required").or_else(-1) < 0 and r_ro_ax.find('"isError":false').or_else(-1) >= 0, r_ro_ax)

    var r_mut_ax = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"arch.axon_sheet","arguments":{"source":"zoning","out_svg":"gated.svg"}}}',
        st, assets, pool,
    )
    assert_true(r_mut_ax.find("approval_required").or_else(-1) >= 0, "arch.axon_sheet with out_svg must trip gate: " + r_mut_ax)

    var r_mut_bom = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"arch.bom_takeoff","arguments":{"source":"zoning","out_csv":"gated.csv"}}}',
        st, assets, pool,
    )
    assert_true(r_mut_bom.find("approval_required").or_else(-1) >= 0, "arch.bom_takeoff with out_csv must trip gate: " + r_mut_bom)


def main() raises:
    test_zoning_envelope_and_compliance()
    test_workplace_program_and_requirements()
    test_axon_thinline_and_bom_takeoff()
    test_studio_mcp_arch_e2e()
    print("[PASS] test_flint_v24_arch_studio: all 4 Pure-Mojo Architectural Studio suites passed!")
