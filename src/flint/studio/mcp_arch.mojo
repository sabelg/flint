"""Flint Studio MCP v2 Pure-Mojo Architectural Practice Handlers (`flint.studio.mcp_arch`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room engine; workflows adapted from MIT-licensed
AlpacaLabsLLC/skills-for-architects "Arch Studio" — zero Rhino/Node/Python deps):
  Exposes 6 composable `arch.*` MCP tools backed by `ArchStudioSession` (and able to inspect
  live `ScanCadSession` solids, CAD presets, or workspace DXF drawings):
    Read-only inspection (`mutating=False, shared_readonly=True`, escalating to `mutating=True`
    when `out_*` file paths are supplied):
      1. `arch.verify_requirements` — code/brief requirements-before-modeling verification
      2. `arch.bom_takeoff`         — 1:1 CSI-tagged BOM & DXF block quantity takeoff
      3. `arch.axon_sheet`          — HLR axonometric thinline SVG + layered DXF vector sheet
    Mutating authoring (`mutating=True`, allowed for `ROLE_SCENE_BUILDER`):
      4. `arch.zoning_envelope`     — 3D buildable zoning envelope B-Rep + massing compliance check
      5. `arch.space_program`       — workplace headcount + IBC occupancy/egress -> FloorplanSpec
      6. `arch.sync_to_scene`       — materialize active zoning envelope / programmed 3D greybox into Studio ECS
"""
from std.collections import List
from std.math import max, min

from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.devtools.mcp_transport import (
    _sanitize_workspace_path,
    sanitize_output_path,
)
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.arch_studio import (
    ARCH_DISCLAIMER,
    ArchStudioSession,
    AxonSheetConfig,
    WorkplaceProgramSpec,
    ZoningEnvelopeSpec,
    bom_report_json,
    build_zoning_envelope,
    check_massing_against_zoning,
    compile_workplace_program,
    compute_solids_bom,
    export_program_deliverables,
    export_zoning_step_and_glb,
    extract_dxf_quantities,
    project_axon_sheet,
    verification_report_json,
    verify_floorplan_requirements,
    zoning_result_json,
)
from flint.procedural.brep import BRepSolid, brep_to_mesh, cad_preset_by_name
from flint.procedural.dxf import parse_dxf
from flint.procedural.floorplan import floorplan_preset_by_name, floorplan_to_3d_mesh
from flint.procedural.scan_cad import ScanCadSession
from flint.render.material_graph import MaterialAsset
from flint.render.render_world import ScalableRenderer
from flint.studio.studio_app import FlintStudioState


def _ensure_arch_session(mut studio: FlintStudioState):
    if not studio.app.resources.has[ArchStudioSession]():
        studio.app.insert_resource(ArchStudioSession())


def _write_arch_text(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_file_durable(path, buf)


def _mesh_half_extents_arch(m: NativeMesh) -> Vec3:
    var n = len(m.positions) // 3
    if n <= 0:
        return Vec3(0.5, 0.5, 0.5)
    var lo = Vec3(m.positions[0], m.positions[1], m.positions[2])
    var hi = lo
    for i in range(1, n):
        var p = Vec3(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var he = (hi - lo) * Float32(0.5)
    return Vec3(max(Float32(0.05), he.x), max(Float32(0.05), he.y), max(Float32(0.05), he.z))


def _spawn_mesh_in_studio(
    mut studio: FlintStudioState,
    var mesh: NativeMesh,
    name: String,
    base_color: Vec3,
) -> Tuple[Int, Int, Int]:
    mesh.name = name
    var he = _mesh_half_extents_arch(mesh)
    var mid = 0
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt and mesh.triangle_count() > 0:
        ref ren = rend_opt.value()[unsafe_offset=0]
        var mat_id = ren.register_material(
            MaterialAsset(base_color=base_color, roughness=Float32(0.55), metallic=Float32(0.08))
        )
        mid = ren.register_mesh(mesh, mat_id, build_lods=False)
    var eid = studio.spawn_entity(
        name=name,
        position=Vec3(),
        collider_half_extents=he,
        base_color=base_color,
        roughness=Float32(0.55),
        metallic=Float32(0.08),
        mesh_id=mid,
        record_undo=True,
    )
    return (eid, mid, mesh.triangle_count())


def _collect_source_solids(
    studio: FlintStudioState,
    source: String,
    preset: String,
) -> Tuple[List[BRepSolid], String]:
    var solids = List[BRepSolid]()
    var label = String("BRepModel")
    if source == "scan":
        var sc_opt = studio.app.resources.get_ptr[ScanCadSession]()
        if sc_opt:
            ref sc = sc_opt.value()[unsafe_offset=0]
            for i in range(len(sc.solids)):
                solids.append(sc.solids[i].copy())
            label = "ScanCad:" + sc.cloud.name
    elif source == "zoning":
        var ar_opt = studio.app.resources.get_ptr[ArchStudioSession]()
        if ar_opt and ar_opt.value()[unsafe_offset=0].has_zoning:
            solids = ar_opt.value()[unsafe_offset=0].active_solids()
            label = "Zoning:" + ar_opt.value()[unsafe_offset=0].zoning_result.district_code
    elif preset.byte_length() > 0:
        var s = cad_preset_by_name(preset)
        label = "Preset:" + s.name
        solids.append(s^)
    else:
        # Auto-select active zoning -> active scan -> default polysolid_room preset
        var ar_opt = studio.app.resources.get_ptr[ArchStudioSession]()
        if ar_opt and ar_opt.value()[unsafe_offset=0].has_zoning:
            solids = ar_opt.value()[unsafe_offset=0].active_solids()
            label = "Zoning:" + ar_opt.value()[unsafe_offset=0].zoning_result.district_code
        else:
            var sc_opt = studio.app.resources.get_ptr[ScanCadSession]()
            if sc_opt and len(sc_opt.value()[unsafe_offset=0].solids) > 0:
                ref sc = sc_opt.value()[unsafe_offset=0]
                for i in range(len(sc.solids)):
                    solids.append(sc.solids[i].copy())
                label = "ScanCad:" + sc.cloud.name
            else:
                var s = cad_preset_by_name("polysolid_room")
                label = "Preset:" + s.name
                solids.append(s^)
    return (solids^, label)


@no_inline
def arch_tools_list_json() -> String:
    var s = String("")
    s += ',{"name":"arch.zoning_envelope","description":"Builds a watertight 3D buildable zoning envelope B-Rep (front/rear/side setbacks, sky-exposure stepback, max height, coverage, FAR), optionally checks active scan/preset massing compliance, exports STEP/GLB, and spawns in Studio.","inputSchema":{"type":"object","properties":{"district_code":{"type":"string"},"lot_width_m":{"type":"number"},"lot_depth_m":{"type":"number"},"front_setback_m":{"type":"number"},"rear_setback_m":{"type":"number"},"side_left_setback_m":{"type":"number"},"side_right_setback_m":{"type":"number"},"base_height_m":{"type":"number"},"max_height_m":{"type":"number"},"upper_stepback_front_m":{"type":"number"},"upper_stepback_rear_m":{"type":"number"},"max_far":{"type":"number"},"max_lot_coverage":{"type":"number"},"floor_to_floor_m":{"type":"number"},"check_source":{"type":"string"},"out_step":{"type":"string"},"out_glb":{"type":"string"},"spawn":{"type":"boolean"}}}}'
    s += ',{"name":"arch.space_program","description":"Compiles a workplace headcount & room-mix brief with IBC Table 1004.5-style occupant loads and egress widths directly into a validated FloorplanSpec, optionally exporting DXF, SVG, and 3D greybox GLB.","inputSchema":{"type":"object","properties":{"project_name":{"type":"string"},"headcount":{"type":"integer"},"seat_sharing_ratio":{"type":"number"},"area_per_workstation_m2":{"type":"number"},"conference_ratio":{"type":"number"},"private_office_ratio":{"type":"number"},"circulation_factor":{"type":"number"},"floor_height_m":{"type":"number"},"seed":{"type":"integer"},"out_dxf":{"type":"string"},"out_svg":{"type":"string"},"out_glb":{"type":"string"},"spawn":{"type":"boolean"}}}}'
    s += ',{"name":"arch.verify_requirements","description":"Read-only architectural requirements-before-modeling verification (min ceiling height, ADA clear door width, 100% BFS connectivity, circulation efficiency, Tier-1 geometry audit, and zoning compliance) with code citations and disclaimer.","inputSchema":{"type":"object","properties":{"floorplan_preset":{"type":"string"},"min_ceiling_m":{"type":"number"},"min_door_width_m":{"type":"number"},"max_circulation_ratio":{"type":"number"}}}}'
    s += ',{"name":"arch.axon_sheet","description":"Read-only Pure-Mojo hidden-line-removed axonometric thinline projection (A-CUT 0.50mm, A-OUTLINE 0.35mm, A-CREASE 0.18mm, A-HIDDEN 0.12mm dashed) generating architectural SVG and layered ASCII DXF (escalates to mutating if out_svg/out_dxf are supplied).","inputSchema":{"type":"object","properties":{"source":{"type":"string"},"preset":{"type":"string"},"title":{"type":"string"},"azimuth_deg":{"type":"number"},"elevation_deg":{"type":"number"},"include_hidden":{"type":"boolean"},"has_cut_plane":{"type":"boolean"},"cut_y_m":{"type":"number"},"out_svg":{"type":"string"},"out_dxf":{"type":"string"}}}}'
    s += ',{"name":"arch.bom_takeoff","description":"Read-only 1:1 CSI MasterFormat architectural Bill of Quantities over B-Rep solids (zoning/scan/preset) or DXF INSERT block quantity extraction with position evidence (escalates to mutating if out_csv/out_json are supplied).","inputSchema":{"type":"object","properties":{"source":{"type":"string"},"preset":{"type":"string"},"dxf_path":{"type":"string"},"out_csv":{"type":"string"},"out_json":{"type":"string"}}}}'
    s += ',{"name":"arch.sync_to_scene","description":"Materializes the active ArchStudioSession 3D zoning envelope and/or programmed 3D architectural greybox into live Flint Studio entities and ScalableRenderer meshes with Undo/Redo.","inputSchema":{"type":"object","properties":{"include_zoning":{"type":"boolean"},"include_program":{"type":"boolean"}}}}'
    return s^


@no_inline
def dispatch_mcp_arch_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut studio: FlintStudioState,
) -> Tuple[Bool, Bool, String]:
    """Dispatches `arch.*` MCP tools; returns `(handled, is_error, result_json)`."""
    if not tool_name.startswith("arch."):
        return (False, False, "")

    _ensure_arch_session(studio)
    var aopt = studio.app.resources.get_ptr_mut[ArchStudioSession]()
    if not aopt:
        return (True, True, '{"ok":false,"error":"ArchStudioSession resource unavailable"}')

    if tool_name == "arch.zoning_envelope":
        var spec = ZoningEnvelopeSpec(
            district_code=doc.text(doc.object_get(args_node, "district_code"), "R7A-Contextual") if args_node >= 0 else String("R7A-Contextual"),
            lot_width_m=Float32(doc.number(doc.object_get(args_node, "lot_width_m"), 24.0) if args_node >= 0 else 24.0),
            lot_depth_m=Float32(doc.number(doc.object_get(args_node, "lot_depth_m"), 30.0) if args_node >= 0 else 30.0),
            front_setback_m=Float32(doc.number(doc.object_get(args_node, "front_setback_m"), 3.0) if args_node >= 0 else 3.0),
            rear_setback_m=Float32(doc.number(doc.object_get(args_node, "rear_setback_m"), 6.0) if args_node >= 0 else 6.0),
            side_left_setback_m=Float32(doc.number(doc.object_get(args_node, "side_left_setback_m"), 2.4) if args_node >= 0 else 2.4),
            side_right_setback_m=Float32(doc.number(doc.object_get(args_node, "side_right_setback_m"), 2.4) if args_node >= 0 else 2.4),
            base_height_m=Float32(doc.number(doc.object_get(args_node, "base_height_m"), 15.0) if args_node >= 0 else 15.0),
            max_height_m=Float32(doc.number(doc.object_get(args_node, "max_height_m"), 24.0) if args_node >= 0 else 24.0),
            upper_stepback_front_m=Float32(doc.number(doc.object_get(args_node, "upper_stepback_front_m"), 3.0) if args_node >= 0 else 3.0),
            upper_stepback_rear_m=Float32(doc.number(doc.object_get(args_node, "upper_stepback_rear_m"), 2.0) if args_node >= 0 else 2.0),
            max_far=Float32(doc.number(doc.object_get(args_node, "max_far"), 4.0) if args_node >= 0 else 4.0),
            max_lot_coverage=Float32(doc.number(doc.object_get(args_node, "max_lot_coverage"), 0.65) if args_node >= 0 else 0.65),
            floor_to_floor_m=Float32(doc.number(doc.object_get(args_node, "floor_to_floor_m"), 3.4) if args_node >= 0 else 3.4),
        )
        var zres = build_zoning_envelope(spec)
        if zres.ok:
            ref sess = aopt.value()[unsafe_offset=0]
            sess.has_zoning = True
            sess.zoning_spec = spec.copy()
            sess.zoning_result = zres.copy()
            sess.revision += 1

        var raw_step = doc.text(doc.object_get(args_node, "out_step"), "") if args_node >= 0 else String("")
        var raw_glb = doc.text(doc.object_get(args_node, "out_glb"), "") if args_node >= 0 else String("")
        var safe_step = String("")
        var safe_glb = String("")
        if raw_step.byte_length() > 0:
            try:
                safe_step = sanitize_output_path(workspace_root, raw_step)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_glb.byte_length() > 0:
            try:
                safe_glb = sanitize_output_path(workspace_root, raw_glb)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var exp = export_zoning_step_and_glb(zres, safe_step, safe_glb)

        var check_src = doc.text(doc.object_get(args_node, "check_source"), "") if args_node >= 0 else String("")
        var comp_json = String("null")
        if zres.ok and check_src.byte_length() > 0:
            var col = _collect_source_solids(studio, check_src, "")
            var comp = check_massing_against_zoning(zres, spec, col[0])
            comp_json = (
                '{"compliant":' + ("true" if comp.compliant else "false")
                + ',"height_ok":' + ("true" if comp.height_ok else "false")
                + ',"setback_ok":' + ("true" if comp.setback_ok else "false")
                + ',"far_ok":' + ("true" if comp.far_ok else "false")
                + ',"max_observed_height_m":' + String(Float64(comp.max_observed_height_m))
                + ',"estimated_far":' + String(Float64(comp.estimated_far)) + "}"
            )

        var spawn = doc.boolean(doc.object_get(args_node, "spawn"), False) if args_node >= 0 else False
        var spawned_n = 0
        if spawn and zres.ok:
            var sp0 = _spawn_mesh_in_studio(studio, brep_to_mesh(zres.base_solid), "ZoningBase_" + zres.district_code, Vec3(0.30, 0.72, 0.92))
            if sp0[0] >= 0:
                spawned_n += 1
            if zres.has_upper_tier:
                var sp1 = _spawn_mesh_in_studio(studio, brep_to_mesh(zres.upper_solid), "ZoningUpper_" + zres.district_code, Vec3(0.42, 0.80, 0.96))
                if sp1[0] >= 0:
                    spawned_n += 1

        var out = (
            '{"ok":' + ("true" if zres.ok else "false")
            + ',"envelope":' + zoning_result_json(zres)
            + ',"compliance":' + comp_json
            + ',"wrote_step":' + ("true" if exp[0] else "false")
            + ',"step_bytes":' + String(exp[1])
            + ',"wrote_glb":' + ("true" if exp[2] else "false")
            + ',"glb_triangles":' + String(exp[3])
            + ',"spawned_entities":' + String(spawned_n) + "}"
        )
        return (True, not zres.ok, out^)

    if tool_name == "arch.space_program":
        var spec = WorkplaceProgramSpec(
            project_name=doc.text(doc.object_get(args_node, "project_name"), "FlintWorkplace") if args_node >= 0 else String("FlintWorkplace"),
            headcount=Int(doc.number(doc.object_get(args_node, "headcount"), 32.0) if args_node >= 0 else 32.0),
            seat_sharing_ratio=Float32(doc.number(doc.object_get(args_node, "seat_sharing_ratio"), 1.0) if args_node >= 0 else 1.0),
            area_per_workstation_m2=Float32(doc.number(doc.object_get(args_node, "area_per_workstation_m2"), 6.5) if args_node >= 0 else 6.5),
            conference_ratio=Float32(doc.number(doc.object_get(args_node, "conference_ratio"), 0.22) if args_node >= 0 else 0.22),
            private_office_ratio=Float32(doc.number(doc.object_get(args_node, "private_office_ratio"), 0.15) if args_node >= 0 else 0.15),
            circulation_factor=Float32(doc.number(doc.object_get(args_node, "circulation_factor"), 0.28) if args_node >= 0 else 0.28),
            floor_height_m=Float32(doc.number(doc.object_get(args_node, "floor_height_m"), 3.2) if args_node >= 0 else 3.2),
            seed=Int(doc.number(doc.object_get(args_node, "seed"), 42.0) if args_node >= 0 else 42.0),
        )
        var pres = compile_workplace_program(spec)
        ref sess = aopt.value()[unsafe_offset=0]
        sess.has_program = True
        sess.program_spec = spec.copy()
        sess.program_result = pres.copy()
        sess.revision += 1

        var raw_dxf = doc.text(doc.object_get(args_node, "out_dxf"), "") if args_node >= 0 else String("")
        var raw_svg = doc.text(doc.object_get(args_node, "out_svg"), "") if args_node >= 0 else String("")
        var raw_glb = doc.text(doc.object_get(args_node, "out_glb"), "") if args_node >= 0 else String("")
        var safe_dxf = String("")
        var safe_svg = String("")
        var safe_glb = String("")
        if raw_dxf.byte_length() > 0:
            try:
                safe_dxf = sanitize_output_path(workspace_root, raw_dxf)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_svg.byte_length() > 0:
            try:
                safe_svg = sanitize_output_path(workspace_root, raw_svg)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_glb.byte_length() > 0:
            try:
                safe_glb = sanitize_output_path(workspace_root, raw_glb)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var exp = export_program_deliverables(pres, safe_dxf, safe_svg, safe_glb)

        var spawn = doc.boolean(doc.object_get(args_node, "spawn"), False) if args_node >= 0 else False
        var spawned_eid = -1
        var spawned_mid = 0
        if spawn:
            var mesh = floorplan_to_3d_mesh(pres.floorplan)
            var sp = _spawn_mesh_in_studio(studio, mesh^, spec.project_name + "_Greybox", Vec3(0.84, 0.80, 0.72))
            spawned_eid = sp[0]
            spawned_mid = sp[1]

        var out = (
            '{"ok":' + ("true" if pres.ok else "false")
            + ',"project_name":' + json_quote(spec.project_name)
            + ',"planned_seats":' + String(pres.planned_seats)
            + ',"target_net_area_m2":' + String(Float64(pres.target_net_area_m2))
            + ',"target_gross_area_m2":' + String(Float64(pres.target_gross_area_m2))
            + ',"rooms":' + String(len(pres.floorplan.rooms))
            + ',"doors":' + String(len(pres.floorplan.doors))
            + ',"total_occupant_load":' + String(pres.total_occupant_load)
            + ',"required_exits":' + String(pres.required_exits)
            + ',"required_door_egress_width_m":' + String(Float64(pres.required_door_egress_width_m))
            + ',"required_stair_egress_width_m":' + String(Float64(pres.required_stair_egress_width_m))
            + ',"circulation_ratio":' + String(Float64(pres.validation.circulation_ratio))
            + ',"reachable_rooms":' + String(pres.validation.reachable_rooms)
            + ',"wrote_dxf":' + ("true" if exp[0] else "false")
            + ',"wrote_svg":' + ("true" if exp[1] else "false")
            + ',"wrote_glb":' + ("true" if exp[2] else "false")
            + ',"glb_triangles":' + String(exp[3])
            + ',"spawned_entity_id":' + String(spawned_eid)
            + ',"spawned_mesh_id":' + String(spawned_mid)
            + ',"disclaimer":' + json_quote(ARCH_DISCLAIMER) + "}"
        )
        return (True, False, out^)

    if tool_name == "arch.verify_requirements":
        var fp_preset = doc.text(doc.object_get(args_node, "floorplan_preset"), "") if args_node >= 0 else String("")
        var min_ceil = Float32(doc.number(doc.object_get(args_node, "min_ceiling_m"), 2.7) if args_node >= 0 else 2.7)
        var min_door = Float32(doc.number(doc.object_get(args_node, "min_door_width_m"), 0.813) if args_node >= 0 else 0.813)
        var max_circ = Float32(doc.number(doc.object_get(args_node, "max_circulation_ratio"), 0.38) if args_node >= 0 else 0.38)

        ref sess = aopt.value()[unsafe_offset=0]
        var fp = (
            floorplan_preset_by_name(fp_preset)
            if fp_preset.byte_length() > 0
            else (sess.program_result.floorplan.copy() if sess.has_program else floorplan_preset_by_name("workshop_floor"))
        )
        var rep = verify_floorplan_requirements(fp, min_ceil, min_door, max_circ)
        return (True, False, verification_report_json(rep))

    if tool_name == "arch.axon_sheet":
        var source = doc.text(doc.object_get(args_node, "source"), "") if args_node >= 0 else String("")
        var preset = doc.text(doc.object_get(args_node, "preset"), "") if args_node >= 0 else String("")
        var title = doc.text(doc.object_get(args_node, "title"), "Flint Architectural Axonometric") if args_node >= 0 else String("Flint Architectural Axonometric")
        var az = Float32(doc.number(doc.object_get(args_node, "azimuth_deg"), 45.0) if args_node >= 0 else 45.0)
        var el = Float32(doc.number(doc.object_get(args_node, "elevation_deg"), 35.264) if args_node >= 0 else 35.264)
        var inc_hid = doc.boolean(doc.object_get(args_node, "include_hidden"), True) if args_node >= 0 else True
        var has_cut = doc.boolean(doc.object_get(args_node, "has_cut_plane"), False) if args_node >= 0 else False
        var cut_y = Float32(doc.number(doc.object_get(args_node, "cut_y_m"), 1.2) if args_node >= 0 else 1.2)
        var raw_svg = doc.text(doc.object_get(args_node, "out_svg"), "") if args_node >= 0 else String("")
        var raw_dxf = doc.text(doc.object_get(args_node, "out_dxf"), "") if args_node >= 0 else String("")

        var collected = _collect_source_solids(studio, source, preset)
        var cfg = AxonSheetConfig(title, az, el, inc_hid, has_cut, cut_y)
        var ax = project_axon_sheet(collected[0], cfg)
        if not ax.ok:
            return (True, True, '{"ok":false,"error":"No projectable B-Rep solids found for axon_sheet"}')

        var wrote_svg = False
        var wrote_dxf = False
        if raw_svg.byte_length() > 0:
            try:
                var safe_svg = sanitize_output_path(workspace_root, raw_svg)
                wrote_svg = _write_arch_text(safe_svg, ax.svg_text)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_dxf.byte_length() > 0:
            try:
                var safe_dxf = sanitize_output_path(workspace_root, raw_dxf)
                wrote_dxf = _write_arch_text(safe_dxf, ax.dxf_text)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var out = (
            '{"ok":true,"source":' + json_quote(collected[1])
            + ',"total_segments":' + String(ax.total_segments)
            + ',"cut_segments":' + String(ax.cut_segments)
            + ',"silhouette_segments":' + String(ax.silhouette_segments)
            + ',"crease_segments":' + String(ax.crease_segments)
            + ',"hidden_segments":' + String(ax.hidden_segments)
            + ',"svg_bytes":' + String(ax.svg_text.byte_length())
            + ',"dxf_bytes":' + String(ax.dxf_text.byte_length())
            + ',"wrote_svg":' + ("true" if wrote_svg else "false")
            + ',"wrote_dxf":' + ("true" if wrote_dxf else "false") + "}"
        )
        return (True, False, out^)

    if tool_name == "arch.bom_takeoff":
        var source = doc.text(doc.object_get(args_node, "source"), "") if args_node >= 0 else String("")
        var preset = doc.text(doc.object_get(args_node, "preset"), "") if args_node >= 0 else String("")
        var raw_dxf = doc.text(doc.object_get(args_node, "dxf_path"), "") if args_node >= 0 else String("")
        var raw_csv = doc.text(doc.object_get(args_node, "out_csv"), "") if args_node >= 0 else String("")
        var raw_json = doc.text(doc.object_get(args_node, "out_json"), "") if args_node >= 0 else String("")

        if raw_dxf.byte_length() > 0:
            var safe_in: String
            try:
                safe_in = _sanitize_workspace_path(workspace_root, raw_dxf, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            var dxf_txt = String(unsafe_from_utf8=read_bytes(safe_in))
            var dxf_doc = parse_dxf(dxf_txt, raw_dxf)
            var qrows = extract_dxf_quantities(dxf_doc)
            var arr = String("[")
            var total_ent = 0
            for i in range(len(qrows)):
                if i > 0:
                    arr += ","
                total_ent += qrows[i].count
                arr += (
                    '{"symbol_or_layer":' + json_quote(qrows[i].symbol_or_layer)
                    + ',"kind":' + json_quote(qrows[i].kind)
                    + ',"layer":' + json_quote(qrows[i].layer)
                    + ',"count":' + String(qrows[i].count) + "}"
                )
            arr += "]"
            var out_dxf_q = (
                '{"ok":true,"mode":"dxf_quantity_extract","dxf_path":' + json_quote(raw_dxf)
                + ',"total_entities":' + String(total_ent)
                + ',"rows":' + arr
                + ',"disclaimer":' + json_quote(ARCH_DISCLAIMER) + "}"
            )
            if raw_json.byte_length() > 0:
                try:
                    var safe_j = sanitize_output_path(workspace_root, raw_json)
                    _ = _write_arch_text(safe_j, out_dxf_q)
                except e:
                    return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            return (True, False, out_dxf_q^)

        var collected = _collect_source_solids(studio, source, preset)
        var rep = compute_solids_bom(collected[0], collected[1], "Flint Pure-Mojo B-Rep")
        var rep_json = bom_report_json(rep)
        var wrote_csv = False
        var wrote_json = False
        if raw_csv.byte_length() > 0:
            try:
                var safe_c = sanitize_output_path(workspace_root, raw_csv)
                wrote_csv = _write_arch_text(safe_c, rep.to_csv())
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_json.byte_length() > 0:
            try:
                var safe_j = sanitize_output_path(workspace_root, raw_json)
                wrote_json = _write_arch_text(safe_j, rep_json)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        var out = (
            '{"ok":' + ("true" if rep.ok else "false")
            + ',"wrote_csv":' + ("true" if wrote_csv else "false")
            + ',"wrote_json":' + ("true" if wrote_json else "false")
            + ',"bom":' + rep_json + "}"
        )
        return (True, not rep.ok, out^)

    if tool_name == "arch.sync_to_scene":
        var inc_z = doc.boolean(doc.object_get(args_node, "include_zoning"), True) if args_node >= 0 else True
        var inc_p = doc.boolean(doc.object_get(args_node, "include_program"), True) if args_node >= 0 else True
        var sess_snap = aopt.value()[unsafe_offset=0].copy()
        var spawned = 0
        var total_tris = 0
        if inc_z and sess_snap.has_zoning and sess_snap.zoning_result.ok:
            var sp0 = _spawn_mesh_in_studio(
                studio,
                brep_to_mesh(sess_snap.zoning_result.base_solid),
                "ZoningBase_" + sess_snap.zoning_result.district_code,
                Vec3(0.30, 0.72, 0.92),
            )
            if sp0[0] >= 0:
                spawned += 1
                total_tris += sp0[2]
            if sess_snap.zoning_result.has_upper_tier:
                var sp1 = _spawn_mesh_in_studio(
                    studio,
                    brep_to_mesh(sess_snap.zoning_result.upper_solid),
                    "ZoningUpper_" + sess_snap.zoning_result.district_code,
                    Vec3(0.42, 0.80, 0.96),
                )
                if sp1[0] >= 0:
                    spawned += 1
                    total_tris += sp1[2]
        if inc_p and sess_snap.has_program:
            var mesh = floorplan_to_3d_mesh(sess_snap.program_result.floorplan)
            var sp2 = _spawn_mesh_in_studio(
                studio,
                mesh^,
                sess_snap.program_spec.project_name + "_Greybox",
                Vec3(0.84, 0.80, 0.72),
            )
            if sp2[0] >= 0:
                spawned += 1
                total_tris += sp2[2]
        var out = (
            '{"ok":true,"spawned_entities":' + String(spawned)
            + ',"total_triangles":' + String(total_tris) + "}"
        )
        return (True, False, out^)

    return (False, False, "")
