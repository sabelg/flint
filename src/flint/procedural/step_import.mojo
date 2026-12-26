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
from flint.core.math import Quat, Vec3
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
from flint.procedural.brep_assembly import BRepAssembly


struct StepImportResult(Copyable, Movable):
    var ok: Bool
    var solids: List[BRepSolid]
    var prototype_solids: List[BRepSolid]
    var instance_prototype_indices: List[Int]
    var instance_translations: List[Vec3]
    var instance_rotations: List[Quat]
    var instance_names: List[String]
    var assembly_occurrences: Int
    var analytic_surface_count: Int
    var analytic_circle_count: Int
    var units_mm: Bool
    var error: String

    def __init__(out self):
        self.ok = False
        self.solids = List[BRepSolid]()
        self.prototype_solids = List[BRepSolid]()
        self.instance_prototype_indices = List[Int]()
        self.instance_translations = List[Vec3]()
        self.instance_rotations = List[Quat]()
        self.instance_names = List[String]()
        self.assembly_occurrences = 0
        self.analytic_surface_count = 0
        self.analytic_circle_count = 0
        self.units_mm = False
        self.error = ""

    def to_brep_assembly(self, name: String = "ImportedStepAssembly") -> BRepAssembly:
        """Reconstructs an instanced `BRepAssembly` preserving shared prototypes and per-instance SE(3) transforms."""
        var asm = BRepAssembly(name)
        for pi in range(len(self.prototype_solids)):
            _ = asm.add_solid(self.prototype_solids[pi].copy())
        for ii in range(len(self.instance_prototype_indices)):
            var p_idx = self.instance_prototype_indices[ii]
            if p_idx < 0 or p_idx >= len(asm.solids):
                continue
            var iname = self.instance_names[ii] if ii < len(self.instance_names) else ("inst_" + String(ii))
            var t = self.instance_translations[ii] if ii < len(self.instance_translations) else Vec3()
            var q = self.instance_rotations[ii] if ii < len(self.instance_rotations) else Quat.identity()
            _ = asm.place_instance(iname, p_idx, t, q)
        return asm^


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
    var q0 = text.find("'").or_else(-1)
    if q0 < 0:
        return String()
    var rest = String(text[byte=q0 + 1:text.byte_length()])
    var q1 = rest.find("'").or_else(-1)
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


def _v3d_dot(a: Vec3d, b: Vec3d) -> Float64:
    return a.x * b.x + a.y * b.y + a.z * b.z


def _v3d_cross(a: Vec3d, b: Vec3d) -> Vec3d:
    return Vec3d(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


def _v3d_norm(v: Vec3d, fallback: Vec3d) -> Vec3d:
    var l2 = _v3d_dot(v, v)
    if l2 <= 1.0e-20:
        return fallback
    var inv = 1.0 / sqrt(l2)
    return Vec3d(v.x * inv, v.y * inv, v.z * inv)


def _resolve_axis2_basis(
    ax_eid: Int,
    pts: Dict[Int, Vec3d],
    dirs: Dict[Int, Vec3d],
    placements_pt: Dict[Int, Int],
    placements_ax: Dict[Int, Int],
    placements_ref: Dict[Int, Int],
) -> Tuple[Vec3d, Vec3d, Vec3d, Vec3d]:
    """Resolves an `AXIS2_PLACEMENT_3D` into orthonormal `(origin, U, V, W)` in Flint Y-up space."""
    var orig = Vec3d(0.0, 0.0, 0.0)
    var pid = placements_pt.get(ax_eid, -1)
    if pid >= 0:
        orig = pts.get(pid, orig)
    var w = Vec3d(0.0, 1.0, 0.0)
    var aid = placements_ax.get(ax_eid, -1)
    if aid >= 0:
        w = _v3d_norm(dirs.get(aid, w), w)
    var u_raw = Vec3d(1.0, 0.0, 0.0) if abs(w.x) < 0.9 else Vec3d(0.0, 0.0, 1.0)
    var rid = placements_ref.get(ax_eid, -1)
    if rid >= 0:
        u_raw = dirs.get(rid, u_raw)
    var proj = _v3d_dot(u_raw, w)
    var u_orth = Vec3d(u_raw.x - w.x * proj, u_raw.y - w.y * proj, u_raw.z - w.z * proj)
    var u = _v3d_norm(u_orth, Vec3d(1.0, 0.0, 0.0))
    var v = _v3d_norm(_v3d_cross(w, u), Vec3d(0.0, 0.0, -1.0))
    return (orig, u, v, w)


def _xform_pt_ax(
    p: Vec3d,
    f_o: Vec3d,
    f_u: Vec3d,
    f_v: Vec3d,
    f_w: Vec3d,
    t_o: Vec3d,
    t_u: Vec3d,
    t_v: Vec3d,
    t_w: Vec3d,
) -> Vec3d:
    var d = Vec3d(p.x - f_o.x, p.y - f_o.y, p.z - f_o.z)
    var lx = _v3d_dot(d, f_u)
    var ly = _v3d_dot(d, f_v)
    var lz = _v3d_dot(d, f_w)
    return Vec3d(
        t_o.x + t_u.x * lx + t_v.x * ly + t_w.x * lz,
        t_o.y + t_u.y * lx + t_v.y * ly + t_w.y * lz,
        t_o.z + t_u.z * lx + t_v.z * ly + t_w.z * lz,
    )


def _xform_dir_ax(
    d: Vec3d,
    f_u: Vec3d,
    f_v: Vec3d,
    f_w: Vec3d,
    t_u: Vec3d,
    t_v: Vec3d,
    t_w: Vec3d,
) -> Vec3d:
    var lx = _v3d_dot(d, f_u)
    var ly = _v3d_dot(d, f_v)
    var lz = _v3d_dot(d, f_w)
    return Vec3d(
        t_u.x * lx + t_v.x * ly + t_w.x * lz,
        t_u.y * lx + t_v.y * ly + t_w.y * lz,
        t_u.z * lx + t_v.z * ly + t_w.z * lz,
    )


def _quat_from_basis_pair(
    f_u: Vec3d,
    f_v: Vec3d,
    f_w: Vec3d,
    t_u: Vec3d,
    t_v: Vec3d,
    t_w: Vec3d,
) -> Quat:
    """Computes the exact unit `Quat` for orthogonal rotation `R = [t_u t_v t_w] * [f_u f_v f_w]^T`."""
    var m00 = t_u.x * f_u.x + t_v.x * f_v.x + t_w.x * f_w.x
    var m01 = t_u.x * f_u.y + t_v.x * f_v.y + t_w.x * f_w.y
    var m02 = t_u.x * f_u.z + t_v.x * f_v.z + t_w.x * f_w.z
    var m10 = t_u.y * f_u.x + t_v.y * f_v.x + t_w.y * f_w.x
    var m11 = t_u.y * f_u.y + t_v.y * f_v.y + t_w.y * f_w.y
    var m12 = t_u.y * f_u.z + t_v.y * f_v.z + t_w.y * f_w.z
    var m20 = t_u.z * f_u.x + t_v.z * f_v.x + t_w.z * f_w.x
    var m21 = t_u.z * f_u.y + t_v.z * f_v.y + t_w.z * f_w.y
    var m22 = t_u.z * f_u.z + t_v.z * f_v.z + t_w.z * f_w.z
    var tr = m00 + m11 + m22
    var qx: Float64
    var qy: Float64
    var qz: Float64
    var qw: Float64
    if tr > 0.0:
        var s = sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        var s = sqrt(max(1.0e-12, 1.0 + m00 - m11 - m22)) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        var s = sqrt(max(1.0e-12, 1.0 + m11 - m00 - m22)) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        var s = sqrt(max(1.0e-12, 1.0 + m22 - m00 - m11)) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    var inv_l = 1.0 / max(1.0e-12, sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    return Quat(Float32(qx * inv_l), Float32(qy * inv_l), Float32(qz * inv_l), Float32(qw * inv_l))


def _apply_step_idt_to_solid(
    mut solid: BRepSolid,
    from_ax: Int,
    to_ax: Int,
    pts: Dict[Int, Vec3d],
    dirs: Dict[Int, Vec3d],
    placements_pt: Dict[Int, Int],
    placements_ax: Dict[Int, Int],
    placements_ref: Dict[Int, Int],
) -> Tuple[Vec3, Quat]:
    var fb = _resolve_axis2_basis(from_ax, pts, dirs, placements_pt, placements_ax, placements_ref)
    var tb = _resolve_axis2_basis(to_ax, pts, dirs, placements_pt, placements_ax, placements_ref)
    var f_o = fb[0]; var f_u = fb[1]; var f_v = fb[2]; var f_w = fb[3]
    var t_o = tb[0]; var t_u = tb[1]; var t_v = tb[2]; var t_w = tb[3]
    for vi in range(len(solid.vertices)):
        var p = solid.vertex_f64(vi)
        var tp = _xform_pt_ax(p, f_o, f_u, f_v, f_w, t_o, t_u, t_v, t_w)
        solid.vertices[vi] = tp.to_vec3()
        if vi < len(solid.vertices_f64):
            solid.vertices_f64[vi] = tp
    for fi in range(len(solid.faces)):
        var n64 = Vec3d(Float64(solid.faces[fi].normal.x), Float64(solid.faces[fi].normal.y), Float64(solid.faces[fi].normal.z))
        solid.faces[fi].normal = _xform_dir_ax(n64, f_u, f_v, f_w, t_u, t_v, t_w).to_vec3()
        solid.faces[fi].surface.origin = _xform_pt_ax(
            solid.faces[fi].surface.origin, f_o, f_u, f_v, f_w, t_o, t_u, t_v, t_w
        )
        solid.faces[fi].surface.axis = _xform_dir_ax(
            solid.faces[fi].surface.axis, f_u, f_v, f_w, t_u, t_v, t_w
        )
    for ci in range(len(solid.edge_curves)):
        solid.edge_curves[ci].center = _xform_pt_ax(
            solid.edge_curves[ci].center, f_o, f_u, f_v, f_w, t_o, t_u, t_v, t_w
        )
        solid.edge_curves[ci].axis = _xform_dir_ax(
            solid.edge_curves[ci].axis, f_u, f_v, f_w, t_u, t_v, t_w
        )
    var rot_q = _quat_from_basis_pair(f_u, f_v, f_w, t_u, t_v, t_w)
    var origin_img = _xform_pt_ax(Vec3d(0.0, 0.0, 0.0), f_o, f_u, f_v, f_w, t_o, t_u, t_v, t_w)
    return (origin_img.to_vec3(), rot_q)


def import_brep_assembly_step(step_text: String, z_up_input: Bool = True) -> Tuple[Bool, BRepAssembly, StepImportResult]:
    """Parses an ISO 10303-21 STEP AP214 assembly into a deduplicated instanced `BRepAssembly`."""
    var res = import_brep_step(step_text, z_up_input)
    var asm = res.to_brep_assembly("ImportedStepAssembly")
    return (res.ok, asm^, res^)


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
    if step_text.find("ISO-10303-21").or_else(-1) < 0:
        res.error = "missing ISO-10303-21 header"
        return res^

    var units_mm = step_text.find(".MILLI.").or_else(-1) >= 0
    res.units_mm = units_mm
    var inv_scale = 0.001 if units_mm else 1.0

    var raw_entities = Dict[Int, String]()
    var entity_ids = List[Int]()
    # Multi-line ISO 10303-21 Part-21 statement splitter (strips /* ... */ comments & joins wrapped lines)
    var stmts = List[String]()
    var cur_stmt = String("")
    var in_quote = False
    var in_comment = False
    var n_bytes = step_text.byte_length()
    var bi = 0
    while bi < n_bytes:
        var ch = step_text[byte=bi]
        if in_comment:
            if ch == "*" and bi + 1 < n_bytes and step_text[byte=bi + 1] == "/":
                in_comment = False
                bi += 2
                continue
            bi += 1
            continue
        if not in_quote and ch == "/" and bi + 1 < n_bytes and step_text[byte=bi + 1] == "*":
            in_comment = True
            bi += 2
            continue
        if ch == "'":
            in_quote = not in_quote
            cur_stmt += ch
            bi += 1
            continue
        if not in_quote and (ch == "\n" or ch == "\r"):
            cur_stmt += " "
            bi += 1
            continue
        if not in_quote and ch == ";":
            var trimmed = String(cur_stmt.strip())
            if trimmed.byte_length() > 0:
                stmts.append(trimmed)
            cur_stmt = String("")
            bi += 1
            continue
        cur_stmt += ch
        bi += 1
    if String(cur_stmt.strip()).byte_length() > 0:
        stmts.append(String(cur_stmt.strip()))

    for li in range(len(stmts)):
        var line = stmts[li]
        if not line.startswith("#"):
            continue
        var eq = line.find("=").or_else(-1)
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
    var placements_ref = Dict[Int, Int]()
    var idt_from = Dict[Int, Int]()
    var idt_to = Dict[Int, Int]()
    var idt_name = Dict[Int, String]()
    var rep_to_idts = Dict[Int, List[Int]]()
    var rep_parent = Dict[Int, Int]()
    var msb_to_rep = Dict[Int, Int]()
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
    var msb_shell = List[Tuple[String, Int, Int]]()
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
                if len(refs) >= 3:
                    placements_ref[eid] = refs[2]
        elif body.startswith("ITEM_DEFINED_TRANSFORMATION"):
            var refs = _extract_step_refs(body)
            if len(refs) >= 2:
                idt_from[eid] = refs[0]
                idt_to[eid] = refs[1]
                idt_name[eid] = _extract_step_first_quote(body)
        elif body.find("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION").or_else(-1) >= 0:
            var rr_pos = body.find("REPRESENTATION_RELATIONSHIP(").or_else(-1)
            var rrwt_pos = body.find("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(").or_else(-1)
            if rr_pos >= 0 and rrwt_pos >= 0:
                var rr_refs = _extract_step_refs(String(body[byte=rr_pos:rrwt_pos]))
                var tr_refs = _extract_step_refs(String(body[byte=rrwt_pos:body.byte_length()]))
                if len(rr_refs) >= 2 and len(tr_refs) >= 1:
                    var child_rep = rr_refs[0]
                    var par_rep = rr_refs[1]
                    var idt_id = tr_refs[0]
                    if child_rep not in rep_to_idts:
                        rep_to_idts[child_rep] = List[Int]()
                    rep_to_idts[child_rep].append(idt_id)
                    rep_parent[child_rep] = par_rep
        elif body.startswith("ADVANCED_BREP_SHAPE_REPRESENTATION"):
            var refs = _extract_step_refs(body)
            # All item refs except the trailing context ref
            if len(refs) >= 2:
                for ri in range(len(refs) - 1):
                    msb_to_rep[refs[ri]] = eid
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
                var clean_b = String(body.strip())
                oe_sense[eid] = not (clean_b.endswith(",.F.)") or clean_b.endswith(", .F.)"))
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
                msb_shell.append((_extract_step_first_quote(body), refs[0], eid))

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

    # Pass 4: Assemble each MANIFOLD_SOLID_BREP into a `BRepSolid` and apply any STEP assembly placement transforms
    for mi in range(len(msb_shell)):
        var sname = msb_shell[mi][0]
        var sh_id = msb_shell[mi][1]
        var msb_id = msb_shell[mi][2]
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
        var proto_idx = len(res.prototype_solids)
        res.prototype_solids.append(solid.copy())
        var rep_id = msb_to_rep.get(msb_id, -1)
        if rep_id >= 0 and rep_id in rep_to_idts and len(rep_to_idts[rep_id]) > 0:
            ref idts = rep_to_idts[rep_id]
            for oi in range(len(idts)):
                var inst_solid = solid.copy()
                var cur_idt = idts[oi]
                var total_t = Vec3(0.0, 0.0, 0.0)
                var total_q = Quat.identity()
                if cur_idt in idt_from and cur_idt in idt_to:
                    var xf = _apply_step_idt_to_solid(
                        inst_solid,
                        idt_from[cur_idt],
                        idt_to[cur_idt],
                        pts,
                        dirs,
                        placements_pt,
                        placements_ax,
                        placements_ref,
                    )
                    total_t = xf[0]
                    total_q = xf[1]
                # Walk any ancestor assembly representation transforms (nested sub-assemblies)
                var cur_rep = rep_parent.get(rep_id, -1)
                var depth_guard = 0
                while cur_rep >= 0 and cur_rep in rep_to_idts and depth_guard < 32:
                    depth_guard += 1
                    ref p_idts = rep_to_idts[cur_rep]
                    if len(p_idts) > 0:
                        var pidt = p_idts[0]
                        if pidt in idt_from and pidt in idt_to:
                            var pxf = _apply_step_idt_to_solid(
                                inst_solid,
                                idt_from[pidt],
                                idt_to[pidt],
                                pts,
                                dirs,
                                placements_pt,
                                placements_ax,
                                placements_ref,
                            )
                            total_t = pxf[0] + pxf[1].rotate(total_t)
                            total_q = (pxf[1] * total_q).normalized()
                    cur_rep = rep_parent.get(cur_rep, -1)
                var raw_iname = idt_name.get(cur_idt, "")
                var eff_iname = raw_iname if raw_iname.byte_length() > 0 else (solid.name + "_" + String(oi))
                res.solids.append(inst_solid^)
                res.instance_prototype_indices.append(proto_idx)
                res.instance_translations.append(total_t)
                res.instance_rotations.append(total_q)
                res.instance_names.append(eff_iname)
        else:
            var eff_iname = solid.name
            res.solids.append(solid^)
            res.instance_prototype_indices.append(proto_idx)
            res.instance_translations.append(Vec3(0.0, 0.0, 0.0))
            res.instance_rotations.append(Quat.identity())
            res.instance_names.append(eff_iname)

    res.ok = len(res.solids) > 0
    return res^
