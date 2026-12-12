"""Clean-Room ISO 10303-21 STEP (`AP214`) CAD Importer (`flint.procedural.step_import`).

100% Pure Mojo 1.2 reader reconstructing `BRepSolid` entities from `.step` files:
  - Parses `CARTESIAN_POINT` (Float64), `DIRECTION`, `AXIS2_PLACEMENT_3D`, `VERTEX_POINT`,
    `LINE`, `CIRCLE`, `EDGE_CURVE`, `ORIENTED_EDGE`, `EDGE_LOOP`, `FACE_OUTER_BOUND`,
    `FACE_BOUND`, `PLANE`, `CYLINDRICAL_SURFACE`, `SPHERICAL_SURFACE`, `CONICAL_SURFACE`,
    `ADVANCED_FACE`, `CLOSED_SHELL`, `MANIFOLD_SOLID_BREP`, and `NEXT_ASSEMBLY_USAGE_OCCURRENCE`.
  - Automatically detects millimeter (`.MILLI.,.METRE.`) vs metre units and converts back to
    Flint Y-up metres (when `z_up_input=True`).
"""
from std.collections import Dict, List
from std.math import abs, max, sqrt
from flint.core.math import Vec3
from flint.procedural.brep import (
    AnalyticSurface,
    BRepFace,
    BRepSolid,
    EDGE_CIRCLE,
    EdgeCurve,
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    Vec3d,
)


struct StepImportResult(Copyable, Movable):
    var ok: Bool
    var solids: List[BRepSolid]
    var assembly_occurrences: Int
    var analytic_surface_count: Int
    var analytic_circle_count: Int
    var units_mm: Bool
    var error: String

    def __init__(out self):
        self.ok = False
        self.solids = List[BRepSolid]()
        self.assembly_occurrences = 0
        self.analytic_surface_count = 0
        self.analytic_circle_count = 0
        self.units_mm = False
        self.error = ""


def _split_step_lines(text: String) -> List[String]:
    var out = List[String]()
    var b = text.as_bytes()
    var start = 0
    for i in range(len(b)):
        if b[i] == 10:
            var end = i
            if end > start and b[end - 1] == 13:
                end -= 1
            out.append(String(text[byte=start:end]))
            start = i + 1
    if start < len(b):
        out.append(String(text[byte=start:len(b)]))
    return out^


def _extract_step_refs(text: String) -> List[Int]:
    """Extract all `#<id>` entity references from a STEP entity body."""
    var out = List[Int]()
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        if b[i] == 35:  # '#'
            i += 1
            var s = i
            while i < n and b[i] >= 48 and b[i] <= 57:
                i += 1
            if i > s:
                try:
                    out.append(Int(String(text[byte=s:i])))
                except:
                    pass
        else:
            i += 1
    return out^


def _extract_step_floats(text: String) -> List[Float64]:
    var out = List[Float64]()
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    var in_str = False
    while i < n:
        if b[i] == 39:  # '\''
            in_str = not in_str
            i += 1
            continue
        if in_str:
            i += 1
            continue
        if b[i] == 35:  # skip #ref digits
            i += 1
            while i < n and b[i] >= 48 and b[i] <= 57:
                i += 1
            continue
        var c = b[i]
        if (c >= 48 and c <= 57) or c == 45 or c == 43 or c == 46:
            var s = i
            i += 1
            while i < n:
                var ch = b[i]
                if (ch >= 48 and ch <= 57) or ch == 46 or ch == 101 or ch == 69 or ch == 45 or ch == 43:
                    i += 1
                else:
                    break
            try:
                out.append(Float64(String(text[byte=s:i])))
            except:
                pass
        else:
            i += 1
    return out^


def _extract_step_first_quote(text: String) -> String:
    var q0 = text.find("'")
    if q0 < 0:
        return String()
    var rest = String(text[byte=q0 + 1:text.byte_length()])
    var q1 = rest.find("'")
    if q1 < 0:
        return String()
    return String(rest[byte=0:q1])


def _from_step_pt(x: Float64, y: Float64, z: Float64, inv_scale: Float64, z_up_input: Bool) -> Vec3d:
    var sx = x * inv_scale
    var sy = y * inv_scale
    var sz = z * inv_scale
    if z_up_input:
        # Inverse of (x, -z, y): x' = sx, y' = sz, z' = -sy
        return Vec3d(sx, sz, -sy)
    return Vec3d(sx, sy, sz)


def _from_step_dir(x: Float64, y: Float64, z: Float64, z_up_input: Bool) -> Vec3d:
    if z_up_input:
        return Vec3d(x, z, -y)
    return Vec3d(x, y, z)


def import_brep_step(step_text: String, z_up_input: Bool = True) -> StepImportResult:
    """Parse an ISO 10303-21 STEP AP214 string into Float64 analytic `BRepSolid` bodies."""
    try:
        return _import_brep_step_inner(step_text, z_up_input)
    except e:
        var err = StepImportResult()
        err.error = String(e)
        return err^


def _import_brep_step_inner(step_text: String, z_up_input: Bool = True) raises -> StepImportResult:
    var res = StepImportResult()
    if step_text.find("ISO-10303-21") < 0:
        res.error = "missing ISO-10303-21 header"
        return res^

    var units_mm = step_text.find(".MILLI.") >= 0
    res.units_mm = units_mm
    var inv_scale = 0.001 if units_mm else 1.0

    var raw_entities = Dict[Int, String]()
    var entity_ids = List[Int]()
    var lines = _split_step_lines(step_text)
    for li in range(len(lines)):
        var line = String(lines[li].strip())
        if not line.startswith("#"):
            continue
        var eq = line.find("=")
        if eq <= 1:
            continue
        var id_str = String(line[byte=1:eq]).strip()
        try:
            var eid = Int(id_str)
            var body = String(String(line[byte=eq + 1:line.byte_length()]).strip())
            raw_entities[eid] = body
            entity_ids.append(eid)
        except:
            pass

    # Pass 1: Geometry primitives (CARTESIAN_POINT, DIRECTION, AXIS2_PLACEMENT_3D, VERTEX_POINT)
    var pts = Dict[Int, Vec3d]()
    var dirs = Dict[Int, Vec3d]()
    var placements_pt = Dict[Int, Int]()
    var placements_ax = Dict[Int, Int]()
    var vtx_to_pt = Dict[Int, Int]()
    var edge_v0 = Dict[Int, Int]()
    var edge_v1 = Dict[Int, Int]()
    var edge_geom = Dict[Int, Int]()
    var oe_edge = Dict[Int, Int]()
    var oe_sense = Dict[Int, Bool]()
    var loops = Dict[Int, List[Int]]()
    var bound_loop = Dict[Int, Int]()
    var bound_is_outer = Dict[Int, Bool]()
    var surfaces = Dict[Int, AnalyticSurface]()
    var face_bounds = Dict[Int, List[Int]]()
    var face_surf = Dict[Int, Int]()
    var face_tags = Dict[Int, String]()
    var shell_faces = Dict[Int, List[Int]]()
    var msb_shell = List[Tuple[String, Int]]()
    var circles = List[EdgeCurve]()
    var circle_by_eid = Dict[Int, EdgeCurve]()

    for idx in range(len(entity_ids)):
        var eid = entity_ids[idx]
        ref body = raw_entities[eid]
        if body.startswith("CARTESIAN_POINT"):
            var fs = _extract_step_floats(body)
            if len(fs) >= 3:
                pts[eid] = _from_step_pt(fs[0], fs[1], fs[2], inv_scale, z_up_input)
        elif body.startswith("DIRECTION"):
            var fs = _extract_step_floats(body)
            if len(fs) >= 3:
                dirs[eid] = _from_step_dir(fs[0], fs[1], fs[2], z_up_input)
        elif body.startswith("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
            res.assembly_occurrences += 1

    # Pass 2: Placements, vertices, edges, loops, bounds, surfaces, faces, shells
    for idx in range(len(entity_ids)):
        var eid = entity_ids[idx]
        ref body = raw_entities[eid]
        if body.startswith("AXIS2_PLACEMENT_3D"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 2:
                placements_pt[eid] = refs[0]
                placements_ax[eid] = refs[1]
        elif body.startswith("VERTEX_POINT"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 1:
                vtx_to_pt[eid] = refs[0]
        elif body.startswith("EDGE_CURVE"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 2:
                edge_v0[eid] = refs[0]
                edge_v1[eid] = refs[1]
                if len(refs) >= 3:
                    edge_geom[eid] = refs[2]
        elif body.startswith("ORIENTED_EDGE"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 1:
                oe_edge[eid] = refs[0]
                oe_sense[eid] = body.find(".F.") < 0
        elif body.startswith("EDGE_LOOP"):
            loops[eid] = _extract_step_refs(body)
        elif body.startswith("FACE_OUTER_BOUND"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 1:
                bound_loop[eid] = refs[0]
                bound_is_outer[eid] = True
        elif body.startswith("FACE_BOUND"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 1:
                bound_loop[eid] = refs[0]
                bound_is_outer[eid] = False
        elif body.startswith("CLOSED_SHELL"):
            shell_faces[eid] = _extract_step_refs(body)
        elif body.startswith("MANIFOLD_SOLID_BREP"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 1:
                msb_shell.append((_extract_step_first_quote(body), refs[0]))

    # Pass 3: Analytic surfaces & CIRCLE curves (depend on placements)
    for idx in range(len(entity_ids)):
        var eid = entity_ids[idx]
        ref body = raw_entities[eid]
        if body.startswith("PLANE"):
            var refs = _extract_step_refs(body)
            var orig = Vec3d(0.0, 0.0, 0.0)
            var ax = Vec3d(0.0, 1.0, 0.0)
            if len(refs) >= 1:
                var pid = placements_pt.get(refs[0], -1)
                var aid = placements_ax.get(refs[0], -1)
                if pid >= 0 and pid in pts:
                    orig = pts[pid]
                if aid >= 0 and aid in dirs:
                    ax = dirs[aid]
            surfaces[eid] = AnalyticSurface(SURFACE_PLANE, orig, ax, 0.0, 0.0)
        elif body.startswith("CYLINDRICAL_SURFACE"):
            var refs = _extract_step_refs(body)
            var fs = _extract_step_floats(body)
            var orig = Vec3d(0.0, 0.0, 0.0); var ax = Vec3d(0.0, 1.0, 0.0)
            if len(refs) >= 1:
                var pid = placements_pt.get(refs[0], -1); var aid = placements_ax.get(refs[0], -1)
                if pid >= 0 and pid in pts: orig = pts[pid]
                if aid >= 0 and aid in dirs: ax = dirs[aid]
            var rad = fs[len(fs) - 1] * inv_scale if len(fs) >= 1 else 0.0
            surfaces[eid] = AnalyticSurface(SURFACE_CYLINDER, orig, ax, rad, 0.0)
            res.analytic_surface_count += 1
        elif body.startswith("SPHERICAL_SURFACE"):
            var refs = _extract_step_refs(body)
            var fs = _extract_step_floats(body)
            var orig = Vec3d(0.0, 0.0, 0.0); var ax = Vec3d(0.0, 1.0, 0.0)
            if len(refs) >= 1:
                var pid = placements_pt.get(refs[0], -1); var aid = placements_ax.get(refs[0], -1)
                if pid >= 0 and pid in pts: orig = pts[pid]
                if aid >= 0 and aid in dirs: ax = dirs[aid]
            var rad = fs[len(fs) - 1] * inv_scale if len(fs) >= 1 else 0.0
            surfaces[eid] = AnalyticSurface(SURFACE_SPHERE, orig, ax, rad, 0.0)
            res.analytic_surface_count += 1
        elif body.startswith("CONICAL_SURFACE"):
            var refs = _extract_step_refs(body)
            var fs = _extract_step_floats(body)
            var orig = Vec3d(0.0, 0.0, 0.0); var ax = Vec3d(0.0, 1.0, 0.0)
            if len(refs) >= 1:
                var pid = placements_pt.get(refs[0], -1); var aid = placements_ax.get(refs[0], -1)
                if pid >= 0 and pid in pts: orig = pts[pid]
                if aid >= 0 and aid in dirs: ax = dirs[aid]
            var rad = fs[len(fs) - 2] * inv_scale if len(fs) >= 2 else 0.0
            var hang = fs[len(fs) - 1] if len(fs) >= 2 else 0.0
            surfaces[eid] = AnalyticSurface(SURFACE_CONE, orig, ax, rad, hang)
            res.analytic_surface_count += 1
        elif body.startswith("TOROIDAL_SURFACE"):
            var refs = _extract_step_refs(body)
            var fs = _extract_step_floats(body)
            var orig = Vec3d(0.0, 0.0, 0.0); var ax = Vec3d(0.0, 1.0, 0.0)
            if len(refs) >= 1:
                var pid = placements_pt.get(refs[0], -1); var aid = placements_ax.get(refs[0], -1)
                if pid >= 0 and pid in pts: orig = pts[pid]
                if aid >= 0 and aid in dirs: ax = dirs[aid]
            var maj_r = fs[len(fs) - 2] * inv_scale if len(fs) >= 2 else 0.0
            var min_r = fs[len(fs) - 1] * inv_scale if len(fs) >= 2 else 0.0
            surfaces[eid] = AnalyticSurface(SURFACE_TORUS, orig, ax, maj_r, 0.0, min_r)
            res.analytic_surface_count += 1
        elif body.startswith("CIRCLE"):
            var refs = _extract_step_refs(body)
            var fs = _extract_step_floats(body)
            var orig = Vec3d(0.0, 0.0, 0.0); var ax = Vec3d(0.0, 1.0, 0.0)
            if len(refs) >= 1:
                var pid = placements_pt.get(refs[0], -1); var aid = placements_ax.get(refs[0], -1)
                if pid >= 0 and pid in pts: orig = pts[pid]
                if aid >= 0 and aid in dirs: ax = dirs[aid]
            var rad = fs[len(fs) - 1] * inv_scale if len(fs) >= 1 else 0.0
            var c_ec = EdgeCurve(EDGE_CIRCLE, 0, 0, orig, ax, rad)
            circles.append(c_ec)
            circle_by_eid[eid] = c_ec
            res.analytic_circle_count += 1
        elif body.startswith("ADVANCED_FACE"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 2:
                var bs = List[Int](capacity=len(refs) - 1)
                for i in range(len(refs) - 1):
                    bs.append(refs[i])
                face_bounds[eid] = bs^
                face_surf[eid] = refs[len(refs) - 1]
                face_tags[eid] = _extract_step_first_quote(body)

    # Pass 4: Assemble each MANIFOLD_SOLID_BREP into a `BRepSolid` (attaching analytic circles to ALL matching faces/solids)
    for mi in range(len(msb_shell)):
        var sname = msb_shell[mi][0]
        var sh_id = msb_shell[mi][1]
        if sh_id not in shell_faces:
            continue
        var solid = BRepSolid(sname if sname.byte_length() > 0 else "StepSolid_" + String(mi))
        var step_v_to_local = Dict[Int, Int]()
        var solid_circle_eid_to_idx = Dict[Int, Int]()
        ref af_list = shell_faces[sh_id]
        for fi in range(len(af_list)):
            var af_id = af_list[fi]
            if af_id not in face_bounds:
                continue
            ref b_list = face_bounds[af_id]
            var outer_loop = List[Int]()
            var hole_loops = List[List[Int]]()
            for bi in range(len(b_list)):
                var bid = b_list[bi]
                var lid = bound_loop.get(bid, -1)
                if lid < 0 or lid not in loops:
                    continue
                ref oes = loops[lid]
                var v_loop = List[Int](capacity=len(oes))
                for oi in range(len(oes)):
                    var oe_id = oes[oi]
                    var ec_id = oe_edge.get(oe_id, -1)
                    if ec_id < 0 or ec_id not in edge_v0:
                        continue
                    var same = oe_sense.get(oe_id, True)
                    var sv = edge_v0[ec_id] if same else edge_v1[ec_id]
                    var lv: Int
                    if sv in step_v_to_local:
                        lv = step_v_to_local[sv]
                    else:
                        var pt_id = vtx_to_pt.get(sv, -1)
                        var p64 = pts[pt_id] if (pt_id >= 0 and pt_id in pts) else Vec3d(0.0, 0.0, 0.0)
                        lv = solid.add_vertex_f64(p64)
                        step_v_to_local[sv] = lv
                    v_loop.append(lv)
                    # Attach any CIRCLE curve referenced by this EDGE_CURVE directly to this solid
                    var g_id = edge_geom.get(ec_id, -1)
                    if g_id >= 0 and g_id in circle_by_eid and g_id not in solid_circle_eid_to_idx:
                        var c_idx = solid.add_edge_curve_indexed(circle_by_eid[g_id])
                        solid_circle_eid_to_idx[g_id] = c_idx
                if len(v_loop) >= 3:
                    if bound_is_outer.get(bid, True) and len(outer_loop) == 0:
                        outer_loop = v_loop^
                    else:
                        hole_loops.append(v_loop^)
            if len(outer_loop) >= 3:
                var fid = solid.add_face_indices(outer_loop, face_tags.get(af_id, ""))
                if fid >= 0:
                    solid.faces[fid].holes = hole_loops^
                    var sid = face_surf.get(af_id, -1)
                    if sid >= 0 and sid in surfaces:
                        solid.faces[fid].surface = surfaces[sid]
        # Fallback for unreferenced CIRCLEs: attach any circle whose geometry matches vertices of this solid (for all mi >= 0)
        if len(solid_circle_eid_to_idx) == 0 and len(circles) > 0:
            for ci in range(len(circles)):
                ref cir = circles[ci]
                var hits = 0
                for vi in range(len(solid.vertices_f64)):
                    var p = solid.vertices_f64[vi]
                    var dx = p.x - cir.center.x
                    var dy = p.y - cir.center.y
                    var dz = p.z - cir.center.z
                    var a = dx * cir.axis.x + dy * cir.axis.y + dz * cir.axis.z
                    if abs(a) <= 1.0e-3:
                        var r = sqrt(max(0.0, dx * dx + dy * dy + dz * dz - a * a))
                        if abs(r - cir.radius) <= max(1.0e-3, cir.radius * 0.02):
                            hits += 1
                            if hits >= 2:
                                break
                if hits >= 2:
                    solid.add_edge_curve(cir)
        solid.bind_face_edge_curves()
        res.solids.append(solid^)

    res.ok = len(res.solids) > 0
    return res^
