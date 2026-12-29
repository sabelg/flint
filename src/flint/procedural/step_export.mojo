"""Clean-Room ISO 10303-21 STEP (`AP214`) CAD Exporter (`flint.procedural.step_export`).

100% Pure Mojo 1.2 writer emitting standards-compliant `.step` B-Rep files (`MANIFOLD_SOLID_BREP`,
`CLOSED_SHELL`, `ADVANCED_FACE`, `FACE_OUTER_BOUND`, `FACE_BOUND`, `EDGE_LOOP`, `ORIENTED_EDGE`,
`EDGE_CURVE`, `VERTEX_POINT`, `CARTESIAN_POINT`, `PLANE`, `AXIS2_PLACEMENT_3D`, `LINE`) in
millimetres or metres and Y-up or Z-up, together with a structured `StepExportReport`.
"""
from std.collections import Dict, List
from std.math import abs, round, sqrt

from flint.core.math import Quat, Vec3
from flint.procedural.brep import (
    BRepSolid,
    EDGE_ARC,
    EDGE_CIRCLE,
    NurbsCurve,
    NurbsSurface,
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    Vec3d,
    brep_mirrored,
    brep_transformed,
)
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.brep_query import brep_validate

comptime STEP_UNIT_MM: Int = 0
comptime STEP_UNIT_M: Int = 1
comptime STEP_UP_Y: Int = 0
comptime STEP_UP_Z: Int = 1


struct StepExportConfig(Copyable, Movable):
    var units: Int
    var up_axis: Int
    var product_name: String

    def __init__(
        out self,
        units: Int = STEP_UNIT_MM,
        up_axis: Int = STEP_UP_Z,
        product_name: String = "FlintPart",
    ):
        self.units = units
        self.up_axis = up_axis
        self.product_name = product_name

    def __init__(out self, *, copy: Self):
        self.units = copy.units
        self.up_axis = copy.up_axis
        self.product_name = copy.product_name


struct StepExportReport(Copyable, Movable):
    var ok: Bool
    var entity_count: Int
    var vertex_count: Int
    var edge_count: Int
    var face_count: Int
    var hole_bound_count: Int
    var watertight: Bool
    var units_name: String
    var up_axis_name: String
    var warnings: List[String]

    def __init__(out self):
        self.ok = True
        self.entity_count = 0
        self.vertex_count = 0
        self.edge_count = 0
        self.face_count = 0
        self.hole_bound_count = 0
        self.watertight = False
        self.units_name = "mm"
        self.up_axis_name = "Z"
        self.warnings = List[String]()

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.entity_count = copy.entity_count
        self.vertex_count = copy.vertex_count
        self.edge_count = copy.edge_count
        self.face_count = copy.face_count
        self.hole_bound_count = copy.hole_bound_count
        self.watertight = copy.watertight
        self.units_name = copy.units_name
        self.up_axis_name = copy.up_axis_name
        self.warnings = copy.warnings.copy()


def _step_f6(v: Float64) -> String:
    var scaled = Int(round(v * 1000000.0))
    var neg = scaled < 0
    var a = -scaled if neg else scaled
    var whole = a // 1000000
    var frac = a % 1000000
    var fs = String(frac)
    while fs.byte_length() < 6:
        var updated_fs = "0" + fs
        fs = updated_fs^
    return ("-" if neg else "") + String(whole) + "." + fs


def _convert_pt_f64(p: Vec3d, scale: Float64, z_up: Bool) -> Tuple[Float64, Float64, Float64]:
    var x = p.x * scale
    var y = p.y * scale
    var z = p.z * scale
    if z_up:
        return (x, -z, y)
    return (x, y, z)


def _convert_pt(p: Vec3, scale: Float64, z_up: Bool) -> Tuple[Float64, Float64, Float64]:
    return _convert_pt_f64(Vec3d.from_vec3(p), scale, z_up)


def _convert_dir(d: Vec3, z_up: Bool) -> Tuple[Float64, Float64, Float64]:
    var n = d.normalized()
    if n.length_squared() < Float32(1e-8):
        n = Vec3(0.0, 1.0, 0.0)
    if z_up:
        return (Float64(n.x), Float64(-n.z), Float64(n.y))
    return (Float64(n.x), Float64(n.y), Float64(n.z))


def _edge_key(a: Int, b: Int) -> UInt64:
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (UInt64(lo) << 32) | UInt64(hi)


def _step_escape(s: String) -> String:
    var out = List[UInt8]()
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == 39:  # single quote -> ''
            out.append(39)
        out.append(c)
    return String(unsafe_from_utf8=out)


@fieldwise_init
struct _EmittedSolidResult(Copyable, ImplicitlyCopyable, Movable):
    var msb_id: Int
    var vertex_count: Int
    var edge_count: Int
    var face_count: Int
    var hole_bound_count: Int


def _emit_solid_brep_entities(
    solid: BRepSolid,
    pname: String,
    scale: Float64,
    z_up: Bool,
    mut lines: List[String],
    mut next_id: Int,
) -> _EmittedSolidResult:
    """Single-path ISO 10303-21 entity emitter for one `BRepSolid` (vertices, deduplicated analytic/linear
    `EDGE_CURVE`s, `ADVANCED_FACE`s with analytic surfaces or `PLANE`s, `CLOSED_SHELL`, `MANIFOLD_SOLID_BREP`)."""
    # 1. Vertices -> CARTESIAN_POINT (precision Float64) + VERTEX_POINT
    var vert_cp_id = List[Int](capacity=len(solid.vertices))
    var vert_vp_id = List[Int](capacity=len(solid.vertices))
    for vi in range(len(solid.vertices)):
        var cp = _convert_pt_f64(solid.vertex_f64(vi), scale, z_up)
        var cid = next_id; next_id += 1
        lines.append("#" + String(cid) + "=CARTESIAN_POINT('',(" + _step_f6(cp[0]) + "," + _step_f6(cp[1]) + "," + _step_f6(cp[2]) + "));")
        var vid = next_id; next_id += 1
        lines.append("#" + String(vid) + "=VERTEX_POINT('',#" + String(cid) + ");")
        vert_cp_id.append(cid)
        vert_vp_id.append(vid)

    # 1b. Lazy table of analytic CIRCLE / ARC entity IDs (only emitted when linked to an EDGE_CURVE -> zero orphans!)
    var circle_step_ids = List[Int](length=len(solid.edge_curves), fill=-1)

    # 2. Unique undirected edges -> linked analytic CIRCLE EDGE_CURVE or LINE EDGE_CURVE
    var edge_curve_id = Dict[UInt64, Int]()
    var edge_lo_v = Dict[UInt64, Int]()
    var edge_count = 0

    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var loops = List[List[Int]]()
        loops.append(f.outer.copy())
        for hi in range(len(f.holes)):
            loops.append(f.holes[hi].copy())
        for li in range(len(loops)):
            ref lp = loops[li]
            var m = len(lp)
            for k in range(m):
                var a = lp[k]
                var b = lp[(k + 1) % m]
                if a == b:
                    continue
                var ek = _edge_key(a, b)
                if not edge_curve_id.get(ek):
                    var lo = a if a < b else b
                    var hi = b if a < b else a
                    # Prefer explicit `BRepFace.outer_edges`/`hole_edges` binding, then geometric match
                    var matched_ec = -1
                    if li == 0 and k < len(f.outer_edges):
                        var cand = f.outer_edges[k]
                        if cand >= 0 and cand < len(solid.edge_curves):
                            var ck = solid.edge_curves[cand].kind
                            if (ck == EDGE_CIRCLE or ck == EDGE_ARC) and solid.edge_curves[cand].radius > 1.0e-7:
                                matched_ec = cand
                    elif li > 0 and (li - 1) < len(f.hole_edges) and k < len(f.hole_edges[li - 1]):
                        var cand = f.hole_edges[li - 1][k]
                        if cand >= 0 and cand < len(solid.edge_curves):
                            var ck = solid.edge_curves[cand].kind
                            if (ck == EDGE_CIRCLE or ck == EDGE_ARC) and solid.edge_curves[cand].radius > 1.0e-7:
                                matched_ec = cand
                    if matched_ec < 0:
                        var plo = solid.vertex_f64(lo)
                        var phi = solid.vertex_f64(hi)
                        for eci in range(len(solid.edge_curves)):
                            ref ec = solid.edge_curves[eci]
                            if (ec.kind == EDGE_CIRCLE or ec.kind == EDGE_ARC) and ec.radius > 1.0e-7:
                                var dlo = Vec3d(plo.x - ec.center.x, plo.y - ec.center.y, plo.z - ec.center.z)
                                var dhi = Vec3d(phi.x - ec.center.x, phi.y - ec.center.y, phi.z - ec.center.z)
                                var alo = dlo.x * ec.axis.x + dlo.y * ec.axis.y + dlo.z * ec.axis.z
                                var ahi = dhi.x * ec.axis.x + dhi.y * ec.axis.y + dhi.z * ec.axis.z
                                if abs(alo) <= 1.0e-3 and abs(ahi) <= 1.0e-3:
                                    var rlo = sqrt(max(0.0, dlo.x * dlo.x + dlo.y * dlo.y + dlo.z * dlo.z - alo * alo))
                                    var rhi = sqrt(max(0.0, dhi.x * dhi.x + dhi.y * dhi.y + dhi.z * dhi.z - ahi * ahi))
                                    var tol = max(1.0e-3, ec.radius * 0.02)
                                    if abs(rlo - ec.radius) <= tol and abs(rhi - ec.radius) <= tol:
                                        matched_ec = eci
                                        break
                    if matched_ec >= 0:
                        var cir_id = circle_step_ids[matched_ec]
                        if cir_id < 0:
                            ref ec = solid.edge_curves[matched_ec]
                            var cc = _convert_pt_f64(ec.center, scale, z_up)
                            var ca = _convert_dir(ec.axis.to_vec3(), z_up)
                            var rx = _convert_dir(Vec3(1.0, 0.0, 0.0) if abs(ec.axis.x) < 0.9 else Vec3(0.0, 0.0, 1.0), z_up)
                            var c_pt = next_id; next_id += 1
                            lines.append("#" + String(c_pt) + "=CARTESIAN_POINT('',(" + _step_f6(cc[0]) + "," + _step_f6(cc[1]) + "," + _step_f6(cc[2]) + "));")
                            var c_ax = next_id; next_id += 1
                            lines.append("#" + String(c_ax) + "=DIRECTION('',(" + _step_f6(ca[0]) + "," + _step_f6(ca[1]) + "," + _step_f6(ca[2]) + "));")
                            var c_rx = next_id; next_id += 1
                            lines.append("#" + String(c_rx) + "=DIRECTION('',(" + _step_f6(rx[0]) + "," + _step_f6(rx[1]) + "," + _step_f6(rx[2]) + "));")
                            var c_pl = next_id; next_id += 1
                            lines.append("#" + String(c_pl) + "=AXIS2_PLACEMENT_3D('',#" + String(c_pt) + ",#" + String(c_ax) + ",#" + String(c_rx) + ");")
                            cir_id = next_id; next_id += 1
                            lines.append("#" + String(cir_id) + "=CIRCLE('',#" + String(c_pl) + "," + _step_f6(ec.radius * scale) + ");")
                            circle_step_ids[matched_ec] = cir_id
                        var ec_id = next_id; next_id += 1
                        lines.append("#" + String(ec_id) + "=EDGE_CURVE('',#" + String(vert_vp_id[lo]) + ",#" + String(vert_vp_id[hi]) + ",#" + String(cir_id) + ",.T.);")
                        edge_curve_id[ek] = ec_id
                        edge_lo_v[ek] = lo
                        edge_count += 1
                    else:
                        var dvec = solid.vertices[hi] - solid.vertices[lo]
                        var dd = _convert_dir(dvec, z_up)
                        var dir_id = next_id; next_id += 1
                        lines.append("#" + String(dir_id) + "=DIRECTION('',(" + _step_f6(dd[0]) + "," + _step_f6(dd[1]) + "," + _step_f6(dd[2]) + "));")
                        var vec_id = next_id; next_id += 1
                        lines.append("#" + String(vec_id) + "=VECTOR('',#" + String(dir_id) + ",1.0);")
                        var line_id = next_id; next_id += 1
                        lines.append("#" + String(line_id) + "=LINE('',#" + String(vert_cp_id[lo]) + ",#" + String(vec_id) + ");")
                        var ec_id = next_id; next_id += 1
                        lines.append("#" + String(ec_id) + "=EDGE_CURVE('',#" + String(vert_vp_id[lo]) + ",#" + String(vert_vp_id[hi]) + ",#" + String(line_id) + ",.T.);")
                        edge_curve_id[ek] = ec_id
                        edge_lo_v[ek] = lo
                        edge_count += 1

    # 3. Faces -> ORIENTED_EDGE + EDGE_LOOP + FACE_OUTER_BOUND / FACE_BOUND + analytic surface or PLANE + ADVANCED_FACE
    var adv_face_ids = List[Int]()
    var face_count = 0
    var hole_bound_count = 0
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        if len(f.outer) < 3:
            continue
        var bound_ids = List[Int]()
        var loops = List[List[Int]]()
        loops.append(f.outer.copy())
        for hi in range(len(f.holes)):
            loops.append(f.holes[hi].copy())

        for li in range(len(loops)):
            ref lp = loops[li]
            var m = len(lp)
            if m < 3:
                continue
            var oe_refs = String("")
            var oe_cnt = 0
            for k in range(m):
                var a = lp[k]
                var b = lp[(k + 1) % m]
                if a == b:
                    continue
                var ek = _edge_key(a, b)
                var ec_opt = edge_curve_id.get(ek)
                var lo_opt = edge_lo_v.get(ek)
                if not ec_opt or not lo_opt:
                    continue
                var same_sense = ".T." if a == lo_opt.value() else ".F."
                var oe_id = next_id; next_id += 1
                lines.append("#" + String(oe_id) + "=ORIENTED_EDGE('',*,*,#" + String(ec_opt.value()) + "," + same_sense + ");")
                if oe_cnt > 0:
                    oe_refs += ","
                oe_refs += "#" + String(oe_id)
                oe_cnt += 1
            if oe_cnt < 3:
                continue
            var el_id = next_id; next_id += 1
            lines.append("#" + String(el_id) + "=EDGE_LOOP('',(" + oe_refs + "));")
            var fb_id = next_id; next_id += 1
            if li == 0:
                lines.append("#" + String(fb_id) + "=FACE_OUTER_BOUND('',#" + String(el_id) + ",.T.);")
            else:
                lines.append("#" + String(fb_id) + "=FACE_BOUND('',#" + String(el_id) + ",.T.);")
                hole_bound_count += 1
            bound_ids.append(fb_id)

        if len(bound_ids) == 0:
            continue

        # Face surface placement: analytic CYLINDRICAL/SPHERICAL/TOROIDAL/CONICAL_SURFACE or PLANE
        var surf_id: Int
        if f.surface.kind != SURFACE_PLANE and f.surface.radius > 1.0e-7:
            var sp = _convert_pt_f64(f.surface.origin, scale, z_up)
            var sa = _convert_dir(f.surface.axis.to_vec3(), z_up)
            var sr = _convert_dir(Vec3(1.0, 0.0, 0.0) if abs(f.surface.axis.x) < 0.9 else Vec3(0.0, 0.0, 1.0), z_up)
            var sp_id = next_id; next_id += 1
            lines.append("#" + String(sp_id) + "=CARTESIAN_POINT('',(" + _step_f6(sp[0]) + "," + _step_f6(sp[1]) + "," + _step_f6(sp[2]) + "));")
            var sa_id = next_id; next_id += 1
            lines.append("#" + String(sa_id) + "=DIRECTION('',(" + _step_f6(sa[0]) + "," + _step_f6(sa[1]) + "," + _step_f6(sa[2]) + "));")
            var sr_id = next_id; next_id += 1
            lines.append("#" + String(sr_id) + "=DIRECTION('',(" + _step_f6(sr[0]) + "," + _step_f6(sr[1]) + "," + _step_f6(sr[2]) + "));")
            var sax_id = next_id; next_id += 1
            lines.append("#" + String(sax_id) + "=AXIS2_PLACEMENT_3D('',#" + String(sp_id) + ",#" + String(sa_id) + ",#" + String(sr_id) + ");")
            surf_id = next_id; next_id += 1
            if f.surface.kind == SURFACE_CYLINDER:
                lines.append("#" + String(surf_id) + "=CYLINDRICAL_SURFACE('',#" + String(sax_id) + "," + _step_f6(f.surface.radius * scale) + ");")
            elif f.surface.kind == SURFACE_SPHERE:
                lines.append("#" + String(surf_id) + "=SPHERICAL_SURFACE('',#" + String(sax_id) + "," + _step_f6(f.surface.radius * scale) + ");")
            elif f.surface.kind == SURFACE_TORUS:
                lines.append("#" + String(surf_id) + "=TOROIDAL_SURFACE('',#" + String(sax_id) + "," + _step_f6(f.surface.radius * scale) + "," + _step_f6(f.surface.minor_radius * scale) + ");")
            else:
                lines.append("#" + String(surf_id) + "=CONICAL_SURFACE('',#" + String(sax_id) + "," + _step_f6(f.surface.radius * scale) + "," + _step_f6(f.surface.half_angle_rad) + ");")
        else:
            var nd = _convert_dir(f.normal, z_up)
            var ref_e = solid.vertices[f.outer[1]] - solid.vertices[f.outer[0]]
            var rd = _convert_dir(ref_e, z_up)
            var n_id = next_id; next_id += 1
            lines.append("#" + String(n_id) + "=DIRECTION('',(" + _step_f6(nd[0]) + "," + _step_f6(nd[1]) + "," + _step_f6(nd[2]) + "));")
            var r_id = next_id; next_id += 1
            lines.append("#" + String(r_id) + "=DIRECTION('',(" + _step_f6(rd[0]) + "," + _step_f6(rd[1]) + "," + _step_f6(rd[2]) + "));")
            var ax_id = next_id; next_id += 1
            lines.append("#" + String(ax_id) + "=AXIS2_PLACEMENT_3D('',#" + String(vert_cp_id[f.outer[0]]) + ",#" + String(n_id) + ",#" + String(r_id) + ");")
            surf_id = next_id; next_id += 1
            lines.append("#" + String(surf_id) + "=PLANE('',#" + String(ax_id) + ");")

        var b_refs = String("")
        for bi in range(len(bound_ids)):
            if bi > 0:
                b_refs += ","
            b_refs += "#" + String(bound_ids[bi])
        var af_id = next_id; next_id += 1
        lines.append("#" + String(af_id) + "=ADVANCED_FACE('" + _step_escape(f.tag) + "',(" + b_refs + "),#" + String(surf_id) + ",.T.);")
        adv_face_ids.append(af_id)
        face_count += 1

    # 4. Closed Shell -> Manifold Solid B-Rep
    var f_refs = String("")
    for i in range(len(adv_face_ids)):
        if i > 0:
            f_refs += ","
        f_refs += "#" + String(adv_face_ids[i])
    var sh_id = next_id; next_id += 1
    lines.append("#" + String(sh_id) + "=CLOSED_SHELL('',(" + f_refs + "));")
    var msb_id = next_id; next_id += 1
    lines.append("#" + String(msb_id) + "=MANIFOLD_SOLID_BREP('" + pname + "',#" + String(sh_id) + ");")
    return _EmittedSolidResult(msb_id, len(solid.vertices), edge_count, face_count, hole_bound_count)


def export_brep_step(
    solid: BRepSolid, cfg: StepExportConfig = StepExportConfig()
) -> Tuple[String, StepExportReport]:
    """Exports `solid` to an ISO 10303-21 STEP AP214 string and returns `(step_text, report)`."""
    var rep = StepExportReport()
    rep.units_name = "mm" if cfg.units == STEP_UNIT_MM else "m"
    rep.up_axis_name = "Z" if cfg.up_axis == STEP_UP_Z else "Y"
    var scale = 1000.0 if cfg.units == STEP_UNIT_MM else 1.0
    var z_up = cfg.up_axis == STEP_UP_Z

    var val = brep_validate(solid)
    rep.watertight = val.valid and val.is_closed
    if not rep.watertight:
        rep.warnings.append("solid_not_strictly_watertight")

    var pname = _step_escape(cfg.product_name if cfg.product_name.byte_length() > 0 else solid.name)
    var lines = List[String]()

    # Boilerplate AP214 context & product header (#1..#17)
    lines.append("#1=APPLICATION_CONTEXT('automotive design');")
    lines.append("#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);")
    lines.append("#3=PRODUCT_CONTEXT('',#1,'mechanical');")
    lines.append("#4=PRODUCT('" + pname + "','" + pname + "','',(#3));")
    lines.append("#5=PRODUCT_DEFINITION_FORMATION('','',#4);")
    lines.append("#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');")
    lines.append("#7=PRODUCT_DEFINITION('design','',#5,#6);")
    lines.append("#8=PRODUCT_DEFINITION_SHAPE('','',#7);")
    if cfg.units == STEP_UNIT_MM:
        lines.append("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));")
    else:
        lines.append("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));")
    lines.append("#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));")
    lines.append("#11=(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.));")
    lines.append("#12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#9,'distance_accuracy_value','Flint B-Rep');")
    lines.append("#13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));")
    lines.append("#14=CARTESIAN_POINT('',(0.0,0.0,0.0));")
    lines.append("#15=DIRECTION('',(0.0,0.0,1.0));")
    lines.append("#16=DIRECTION('',(1.0,0.0,0.0));")
    lines.append("#17=AXIS2_PLACEMENT_3D('',#14,#15,#16);")
    var next_id = 18

    var emitted = _emit_solid_brep_entities(solid, pname, scale, z_up, lines, next_id)
    rep.vertex_count = emitted.vertex_count
    rep.edge_count = emitted.edge_count
    rep.face_count = emitted.face_count
    rep.hole_bound_count = emitted.hole_bound_count

    var rep_id = next_id; next_id += 1
    lines.append("#" + String(rep_id) + "=ADVANCED_BREP_SHAPE_REPRESENTATION('" + pname + "',(#" + String(emitted.msb_id) + ",#17),#13);")
    var sdr_id = next_id; next_id += 1
    lines.append("#" + String(sdr_id) + "=SHAPE_DEFINITION_REPRESENTATION(#8,#" + String(rep_id) + ");")

    rep.entity_count = next_id - 1
    rep.ok = rep.face_count >= 4

    var out = String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('Flint Engine v5 Clean-Room B-Rep STEP Export'),'2;1');\n"
        "FILE_NAME('" + pname + ".step','2026-01-01T00:00:00',('Flint'),('Flint Engine v5'),'Pure Mojo 1.2','Flint','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
        "ENDSEC;\n"
        "DATA;\n"
    )
    for i in range(len(lines)):
        out += lines[i] + "\n"
    out += "ENDSEC;\nEND-ISO-10303-21;\n"
    return (out^, rep^)


def export_brep_assembly_step(
    solids: List[BRepSolid],
    assembly_name: String = "FlintAssembly",
    cfg: StepExportConfig = StepExportConfig(),
) -> String:
    """Deprecated forwarding wrapper delegating to canonical instanced `export_brep_assembly_tree_step`."""
    var asm = BRepAssembly(assembly_name)
    for si in range(len(solids)):
        var sidx = asm.add_solid(solids[si].copy())
        var pname = solids[si].name if solids[si].name.byte_length() > 0 else "Body_" + String(si)
        _ = asm.place_instance(pname, sidx)
    return export_brep_assembly_tree_step(asm, assembly_name, cfg)


def export_brep_assembly_tree_step(
    assembly: BRepAssembly,
    assembly_name: String = "FlintBRepAssembly",
    cfg: StepExportConfig = StepExportConfig(),
) -> String:
    """Exports a full instanced `BRepAssembly` to ISO 10303-21 STEP AP214 with shared prototype
    `MANIFOLD_SOLID_BREP`/`ADVANCED_BREP_SHAPE_REPRESENTATION` entities and per-instance
    `NEXT_ASSEMBLY_USAGE_OCCURRENCE` + `ITEM_DEFINED_TRANSFORMATION` placements (honoring
    `BRepInstance.mirrored` via `brep_mirrored` and scaling `AnalyticSurface`/`EdgeCurve` in lockstep)."""
    var aname = _step_escape(assembly_name)
    var scale = 1000.0 if cfg.units == STEP_UNIT_MM else 1.0
    var z_up = cfg.up_axis == STEP_UP_Z
    var lines = List[String]()
    lines.append("#1=APPLICATION_CONTEXT('automotive design');")
    lines.append("#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);")
    lines.append("#3=PRODUCT_CONTEXT('',#1,'mechanical');")
    lines.append("#4=PRODUCT('" + aname + "','" + aname + "','',(#3));")
    lines.append("#5=PRODUCT_DEFINITION_FORMATION('','',#4);")
    lines.append("#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');")
    lines.append("#7=PRODUCT_DEFINITION('assembly','',#5,#6);")
    lines.append("#8=PRODUCT_DEFINITION_SHAPE('','',#7);")
    if cfg.units == STEP_UNIT_MM:
        lines.append("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));")
    else:
        lines.append("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));")
    lines.append("#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));")
    lines.append("#11=(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.));")
    lines.append("#12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#9,'distance_accuracy_value','Flint B-Rep Assembly');")
    lines.append("#13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));")
    lines.append("#14=CARTESIAN_POINT('',(0.0,0.0,0.0));")
    lines.append("#15=DIRECTION('',(0.0,0.0,1.0));")
    lines.append("#16=DIRECTION('',(1.0,0.0,0.0));")
    lines.append("#17=AXIS2_PLACEMENT_3D('world_origin',#14,#15,#16);")
    lines.append("#18=SHAPE_REPRESENTATION('" + aname + "',(#17),#13);")
    lines.append("#19=SHAPE_DEFINITION_REPRESENTATION(#8,#18);")
    var next_id = 20

    # Cache emitted prototype solids by `(solid_index, quantized_scale)` for non-mirrored instances
    # so shared instances reuse one `MANIFOLD_SOLID_BREP` & `ADVANCED_BREP_SHAPE_REPRESENTATION` via NAUO + IDT.
    var proto_pd_ids = Dict[String, Int]()
    var proto_rep_ids = Dict[String, Int]()

    for ii in range(len(assembly.instances)):
        ref inst = assembly.instances[ii]
        if not inst.visible or inst.solid_index < 0 or inst.solid_index >= len(assembly.solids):
            continue
        var sx_q = Int(round(Float64(inst.scale.x) * 10000.0))
        var sy_q = Int(round(Float64(inst.scale.y) * 10000.0))
        var sz_q = Int(round(Float64(inst.scale.z) * 10000.0))
        var proto_key = String(inst.solid_index) + ":" + String(sx_q) + ":" + String(sy_q) + ":" + String(sz_q)
        if inst.mirrored:
            # Reflection across an arbitrary world plane cannot be represented by a proper rigid
            # `AXIS2_PLACEMENT_3D`; evaluate `brep_transformed` + `brep_mirrored` matching `world_solid`.
            proto_key += ":mirror:" + String(ii)
        var iname = _step_escape(inst.id if inst.id.byte_length() > 0 else "Inst_" + String(ii))

        var pd_id: Int
        var part_rep_id: Int
        var cached_pd = proto_pd_ids.get(proto_key)
        var cached_rep = proto_rep_ids.get(proto_key)
        if (not inst.mirrored) and cached_pd and cached_rep:
            pd_id = cached_pd.value()
            part_rep_id = cached_rep.value()
        else:
            var s = assembly.solids[inst.solid_index].copy()
            var has_scale = (
                abs(inst.scale.x - Float32(1.0)) > Float32(1.0e-6)
                or abs(inst.scale.y - Float32(1.0)) > Float32(1.0e-6)
                or abs(inst.scale.z - Float32(1.0)) > Float32(1.0e-6)
            )
            if inst.mirrored:
                # Match `BRepAssembly.world_solid`: apply TRS then mirror across `(mirror_plane_point, mirror_plane_normal)`
                s = brep_transformed(s, inst.translation, inst.rotation, inst.scale)
                s = brep_mirrored(s, inst.mirror_plane_point, inst.mirror_plane_normal)
            elif has_scale:
                # Scale vertices, `AnalyticSurface` (`origin`/`axis`/`radius`/`minor_radius`), and `EdgeCurve` in lockstep
                s = brep_transformed(s, Vec3(), Quat.identity(), inst.scale)

            var pname = _step_escape(s.name if s.name.byte_length() > 0 else "Solid_" + String(inst.solid_index))
            var prod_id = next_id; next_id += 1
            lines.append("#" + String(prod_id) + "=PRODUCT('" + pname + "','" + pname + "','',(#3));")
            var pdf_id = next_id; next_id += 1
            lines.append("#" + String(pdf_id) + "=PRODUCT_DEFINITION_FORMATION('','',#" + String(prod_id) + ");")
            pd_id = next_id; next_id += 1
            lines.append("#" + String(pd_id) + "=PRODUCT_DEFINITION('design','',#" + String(pdf_id) + ",#6);")
            var pds_id = next_id; next_id += 1
            lines.append("#" + String(pds_id) + "=PRODUCT_DEFINITION_SHAPE('','',#" + String(pd_id) + ");")

            var emitted = _emit_solid_brep_entities(s, pname, scale, z_up, lines, next_id)

            part_rep_id = next_id; next_id += 1
            lines.append("#" + String(part_rep_id) + "=ADVANCED_BREP_SHAPE_REPRESENTATION('" + pname + "',(#" + String(emitted.msb_id) + ",#17),#13);")
            var part_sdr_id = next_id; next_id += 1
            lines.append("#" + String(part_sdr_id) + "=SHAPE_DEFINITION_REPRESENTATION(#" + String(pds_id) + ",#" + String(part_rep_id) + ");")
            if not inst.mirrored:
                proto_pd_ids[proto_key] = pd_id
                proto_rep_ids[proto_key] = part_rep_id

        # Per-instance NAUO + AXIS2_PLACEMENT_3D + ITEM_DEFINED_TRANSFORMATION referencing shared prototype
        var nauo_id = next_id; next_id += 1
        lines.append("#" + String(nauo_id) + "=NEXT_ASSEMBLY_USAGE_OCCURRENCE('occ_" + String(ii) + "','" + iname + "','',#7,#" + String(pd_id) + ",$);")
        var nauo_pds_id = next_id; next_id += 1
        lines.append("#" + String(nauo_pds_id) + "=PRODUCT_DEFINITION_SHAPE('','',#" + String(nauo_id) + ");")

        var eff_t = Vec3() if inst.mirrored else inst.translation
        var eff_r = Quat.identity() if inst.mirrored else inst.rotation
        var t_pt = _convert_pt_f64(Vec3d(Float64(eff_t.x), Float64(eff_t.y), Float64(eff_t.z)), scale, z_up)
        var local_up = Vec3(0.0, 1.0, 0.0) if z_up else Vec3(0.0, 0.0, 1.0)
        var z_dir = _convert_dir(eff_r.rotate(local_up), z_up)
        var x_dir = _convert_dir(eff_r.rotate(Vec3(1.0, 0.0, 0.0)), z_up)
        var ip_id = next_id; next_id += 1
        lines.append("#" + String(ip_id) + "=CARTESIAN_POINT('',(" + _step_f6(t_pt[0]) + "," + _step_f6(t_pt[1]) + "," + _step_f6(t_pt[2]) + "));")
        var iz_id = next_id; next_id += 1
        lines.append("#" + String(iz_id) + "=DIRECTION('',(" + _step_f6(z_dir[0]) + "," + _step_f6(z_dir[1]) + "," + _step_f6(z_dir[2]) + "));")
        var ix_id = next_id; next_id += 1
        lines.append("#" + String(ix_id) + "=DIRECTION('',(" + _step_f6(x_dir[0]) + "," + _step_f6(x_dir[1]) + "," + _step_f6(x_dir[2]) + "));")
        var pl_id = next_id; next_id += 1
        lines.append("#" + String(pl_id) + "=AXIS2_PLACEMENT_3D('" + iname + "_xform',#" + String(ip_id) + ",#" + String(iz_id) + ",#" + String(ix_id) + ");")
        var idt_id = next_id; next_id += 1
        lines.append("#" + String(idt_id) + "=ITEM_DEFINED_TRANSFORMATION('" + iname + "','',#17,#" + String(pl_id) + ");")
        var rrwt_id = next_id; next_id += 1
        lines.append(
            "#" + String(rrwt_id)
            + "=(REPRESENTATION_RELATIONSHIP('','',#" + String(part_rep_id) + ",#18)"
            + "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#" + String(idt_id) + ")"
            + "SHAPE_REPRESENTATION_RELATIONSHIP());"
        )
        var cdsr_id = next_id; next_id += 1
        lines.append("#" + String(cdsr_id) + "=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#" + String(rrwt_id) + ",#" + String(nauo_pds_id) + ");")

    var out = String(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Flint Engine v11 Instanced BRepAssembly STEP Export'),'2;1');\n"
        "FILE_NAME('" + aname + ".step','2026-01-01T00:00:00',('Flint'),('Flint Engine v11'),'Pure Mojo 1.2','Flint','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
    )
    for i in range(len(lines)):
        out += lines[i] + "\n"
    out += "ENDSEC;\nEND-ISO-10303-21;\n"
    return out^


# ============================================================================
# ISO 10303-21 STEP AP214 NURBS Export (`B_SPLINE_CURVE_WITH_KNOTS` & `B_SPLINE_SURFACE_WITH_KNOTS`)
# ============================================================================


def _step_compress_knots(knots: List[Float64]) -> Tuple[List[Int], List[Float64]]:
    """Compresses a raw knot vector into STEP `(knot_multiplicities, unique_knots)`."""
    var mults = List[Int]()
    var uniq = List[Float64]()
    for i in range(len(knots)):
        var kv = knots[i]
        if len(uniq) > 0 and abs(kv - uniq[len(uniq) - 1]) <= 1.0e-12:
            mults[len(mults) - 1] += 1
        else:
            uniq.append(kv)
            mults.append(1)
    return (mults^, uniq^)


def _is_rational_weights(weights: List[Float64]) -> Bool:
    if len(weights) == 0:
        return False
    var w0 = weights[0]
    for i in range(1, len(weights)):
        if abs(weights[i] - w0) > 1.0e-9:
            return True
    return abs(w0 - 1.0) > 1.0e-9


def emit_step_nurbs_curve(
    curve: NurbsCurve,
    mut lines: List[String],
    mut next_id: Int,
    scale: Float64 = 1000.0,
    z_up: Bool = False,
    name: String = "",
) -> Int:
    """Emits ISO 10303-21 `B_SPLINE_CURVE_WITH_KNOTS` (plus `RATIONAL_B_SPLINE_CURVE` when rational)."""
    if not curve.is_valid():
        return -1
    var n = len(curve.control_points)
    var cp_refs = String()
    for i in range(n):
        var p = _convert_pt_f64(curve.control_points[i], scale, z_up)
        var pid = next_id; next_id += 1
        lines.append("#" + String(pid) + "=CARTESIAN_POINT('',(" + _step_f6(p[0]) + "," + _step_f6(p[1]) + "," + _step_f6(p[2]) + "));")
        if i > 0:
            cp_refs += ","
        cp_refs += "#" + String(pid)
    var km = _step_compress_knots(curve.knots)
    var mult_s = String()
    var knot_s = String()
    for i in range(len(km[0])):
        if i > 0:
            mult_s += ","
            knot_s += ","
        mult_s += String(km[0][i])
        knot_s += _step_f6(km[1][i])
    var cid = next_id; next_id += 1
    var esc_name = _step_escape(name)
    if _is_rational_weights(curve.weights):
        var w_s = String()
        for i in range(n):
            if i > 0:
                w_s += ","
            w_s += _step_f6(curve.weights[i])
        lines.append(
            "#" + String(cid) + "=(BOUNDED_CURVE()B_SPLINE_CURVE(" + String(curve.degree)
            + ",(" + cp_refs + "),.UNSPECIFIED.,.F.,.F.)B_SPLINE_CURVE_WITH_KNOTS(("
            + mult_s + "),(" + knot_s + "),.UNSPECIFIED.)CURVE()GEOMETRIC_REPRESENTATION_ITEM()"
            + "RATIONAL_B_SPLINE_CURVE((" + w_s + "))REPRESENTATION_ITEM('" + esc_name + "'));"
        )
    else:
        lines.append(
            "#" + String(cid) + "=B_SPLINE_CURVE_WITH_KNOTS('" + esc_name + "'," + String(curve.degree)
            + ",(" + cp_refs + "),.UNSPECIFIED.,.F.,.F.,(" + mult_s + "),(" + knot_s + "),.UNSPECIFIED.);"
        )
    return cid


def emit_step_nurbs_surface(
    surf: NurbsSurface,
    mut lines: List[String],
    mut next_id: Int,
    scale: Float64 = 1000.0,
    z_up: Bool = False,
    name: String = "",
) -> Int:
    """Emits ISO 10303-21 `B_SPLINE_SURFACE_WITH_KNOTS` (plus `RATIONAL_B_SPLINE_SURFACE` when rational)."""
    if not surf.is_valid():
        return -1
    var net_refs = String()
    for i in range(surf.num_u):
        if i > 0:
            net_refs += ","
        net_refs += "("
        for j in range(surf.num_v):
            var p = _convert_pt_f64(surf.control_points[i * surf.num_v + j], scale, z_up)
            var pid = next_id; next_id += 1
            lines.append("#" + String(pid) + "=CARTESIAN_POINT('',(" + _step_f6(p[0]) + "," + _step_f6(p[1]) + "," + _step_f6(p[2]) + "));")
            if j > 0:
                net_refs += ","
            net_refs += "#" + String(pid)
        net_refs += ")"

    var ku = _step_compress_knots(surf.knots_u)
    var kv = _step_compress_knots(surf.knots_v)
    var mu_s = String(); var ku_s = String()
    for i in range(len(ku[0])):
        if i > 0:
            mu_s += ","; ku_s += ","
        mu_s += String(ku[0][i]); ku_s += _step_f6(ku[1][i])
    var mv_s = String(); var kv_s = String()
    for i in range(len(kv[0])):
        if i > 0:
            mv_s += ","; kv_s += ","
        mv_s += String(kv[0][i]); kv_s += _step_f6(kv[1][i])

    var sid = next_id; next_id += 1
    var esc_name = _step_escape(name)
    if _is_rational_weights(surf.weights):
        var w_rows = String()
        for i in range(surf.num_u):
            if i > 0:
                w_rows += ","
            w_rows += "("
            for j in range(surf.num_v):
                if j > 0:
                    w_rows += ","
                w_rows += _step_f6(surf.weights[i * surf.num_v + j])
            w_rows += ")"
        lines.append(
            "#" + String(sid) + "=(BOUNDED_SURFACE()B_SPLINE_SURFACE(" + String(surf.degree_u) + "," + String(surf.degree_v)
            + ",(" + net_refs + "),.UNSPECIFIED.,.F.,.F.,.F.)B_SPLINE_SURFACE_WITH_KNOTS(("
            + mu_s + "),(" + mv_s + "),(" + ku_s + "),(" + kv_s + "),.UNSPECIFIED.)GEOMETRIC_REPRESENTATION_ITEM()"
            + "RATIONAL_B_SPLINE_SURFACE((" + w_rows + "))REPRESENTATION_ITEM('" + esc_name + "')SURFACE());"
        )
    else:
        lines.append(
            "#" + String(sid) + "=B_SPLINE_SURFACE_WITH_KNOTS('" + esc_name + "',"
            + String(surf.degree_u) + "," + String(surf.degree_v)
            + ",(" + net_refs + "),.UNSPECIFIED.,.F.,.F.,.F.,("
            + mu_s + "),(" + mv_s + "),(" + ku_s + "),(" + kv_s + "),.UNSPECIFIED.);"
        )
    return sid


def export_nurbs_step(
    curves: List[NurbsCurve],
    surfaces: List[NurbsSurface],
    cfg: StepExportConfig = StepExportConfig(),
) -> String:
    """Exports a collection of `NurbsCurve` and `NurbsSurface` entities as an ISO 10303-21 STEP AP214 file."""
    var scale = 1000.0 if cfg.units == STEP_UNIT_MM else 1.0
    var z_up = cfg.up_axis == STEP_UP_Z
    var pname = _step_escape(cfg.product_name if cfg.product_name.byte_length() > 0 else String("FlintNurbs"))
    var lines = List[String]()
    lines.append("#1=APPLICATION_CONTEXT('automotive design');")
    lines.append("#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);")
    lines.append("#3=PRODUCT_CONTEXT('',#1,'mechanical');")
    lines.append("#4=PRODUCT('" + pname + "','" + pname + "','',(#3));")
    lines.append("#5=PRODUCT_DEFINITION_FORMATION('','',#4);")
    lines.append("#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');")
    lines.append("#7=PRODUCT_DEFINITION('design','',#5,#6);")
    lines.append("#8=PRODUCT_DEFINITION_SHAPE('','',#7);")
    if cfg.units == STEP_UNIT_MM:
        lines.append("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));")
    else:
        lines.append("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));")
    lines.append("#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));")
    lines.append("#11=(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.));")
    lines.append("#12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#9,'distance_accuracy_value','Flint NURBS');")
    lines.append("#13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));")
    lines.append("#14=CARTESIAN_POINT('',(0.0,0.0,0.0));")
    lines.append("#15=DIRECTION('',(0.0,0.0,1.0));")
    lines.append("#16=DIRECTION('',(1.0,0.0,0.0));")
    lines.append("#17=AXIS2_PLACEMENT_3D('',#14,#15,#16);")
    var next_id = 18

    var item_refs = String("#17")
    for ci in range(len(curves)):
        var cid = emit_step_nurbs_curve(curves[ci], lines, next_id, scale, z_up, "curve_" + String(ci))
        if cid > 0:
            item_refs += ",#" + String(cid)
    for si in range(len(surfaces)):
        var sid = emit_step_nurbs_surface(surfaces[si], lines, next_id, scale, z_up, "surface_" + String(si))
        if sid > 0:
            item_refs += ",#" + String(sid)

    var rep_id = next_id; next_id += 1
    lines.append("#" + String(rep_id) + "=GEOMETRICALLY_BOUNDED_SURFACE_SHAPE_REPRESENTATION('" + pname + "',(" + item_refs + "),#13);")
    var sdr_id = next_id; next_id += 1
    lines.append("#" + String(sdr_id) + "=SHAPE_DEFINITION_REPRESENTATION(#8,#" + String(rep_id) + ");")

    var out = String(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Flint Engine v6 Clean-Room NURBS STEP Export'),'2;1');\n"
        "FILE_NAME('" + pname + ".step','2026-01-01T00:00:00',('Flint'),('Flint Engine v6'),'Pure Mojo 1.2','Flint','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
    )
    for i in range(len(lines)):
        out += lines[i] + "\n"
    out += "ENDSEC;\nEND-ISO-10303-21;\n"
    return out^
