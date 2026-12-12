"""Clean-Room ISO 10303-21 STEP (`AP214`) CAD Exporter (`flint.procedural.step_export`).

100% Pure Mojo 1.2 writer emitting standards-compliant `.step` B-Rep files (`MANIFOLD_SOLID_BREP`,
`CLOSED_SHELL`, `ADVANCED_FACE`, `FACE_OUTER_BOUND`, `FACE_BOUND`, `EDGE_LOOP`, `ORIENTED_EDGE`,
`EDGE_CURVE`, `VERTEX_POINT`, `CARTESIAN_POINT`, `PLANE`, `AXIS2_PLACEMENT_3D`, `LINE`) in
millimetres or metres and Y-up or Z-up, together with a structured `StepExportReport`.
"""
from std.collections import Dict, List
from std.math import abs, round, sqrt

from flint.core.math import Vec3
from flint.procedural.brep import (
    BRepSolid,
    EDGE_ARC,
    EDGE_CIRCLE,
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    Vec3d,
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
        fs = "0" + fs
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

    # 1. Vertices -> CARTESIAN_POINT (precision Float64) + VERTEX_POINT
    var vert_cp_id = List[Int]()
    var vert_vp_id = List[Int]()
    for vi in range(len(solid.vertices)):
        var cp = _convert_pt_f64(solid.vertex_f64(vi), scale, z_up)
        var cid = next_id; next_id += 1
        lines.append("#" + String(cid) + "=CARTESIAN_POINT('',(" + _step_f6(cp[0]) + "," + _step_f6(cp[1]) + "," + _step_f6(cp[2]) + "));")
        var vid = next_id; next_id += 1
        lines.append("#" + String(vid) + "=VERTEX_POINT('',#" + String(cid) + ");")
        vert_cp_id.append(cid)
        vert_vp_id.append(vid)
    rep.vertex_count = len(solid.vertices)

    # 1b. Lazy table of analytic CIRCLE / ARC entity IDs (only emitted when linked to an EDGE_CURVE -> zero orphans!)
    var circle_step_ids = List[Int](length=len(solid.edge_curves), fill=-1)

    # 2. Unique undirected edges -> linked analytic CIRCLE EDGE_CURVE or LINE EDGE_CURVE
    var edge_curve_id = Dict[UInt64, Int]()
    var edge_lo_v = Dict[UInt64, Int]()

    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        # Register outer + hole loop edges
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
                                    if abs(rlo - ec.radius) <= max(1.0e-3, ec.radius * 0.02) and abs(rhi - ec.radius) <= max(1.0e-3, ec.radius * 0.02):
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
                        rep.edge_count += 1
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
                        rep.edge_count += 1

    # 3. Faces -> ORIENTED_EDGE + EDGE_LOOP + FACE_OUTER_BOUND / FACE_BOUND + PLANE + ADVANCED_FACE
    var adv_face_ids = List[Int]()
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        if len(f.outer) < 3:
            continue
        var bound_ids = List[Int]()

        # Build outer loop + hole loops
        var loops = List[List[Int]]()
        loops.append(f.outer.copy())
        for hi in range(len(f.holes)):
            loops.append(f.holes[hi].copy())

        for li in range(len(loops)):
            ref lp = loops[li]
            var m = len(lp)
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
                rep.hole_bound_count += 1
            bound_ids.append(fb_id)

        if len(bound_ids) == 0:
            continue

        # Face surface placement: analytic CYLINDRICAL/SPHERICAL/CONICAL_SURFACE or PLANE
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
        rep.face_count += 1

    # 4. Closed Shell -> Manifold Solid B-Rep -> Advanced B-Rep Shape Representation
    var f_refs = String("")
    for i in range(len(adv_face_ids)):
        if i > 0:
            f_refs += ","
        f_refs += "#" + String(adv_face_ids[i])
    var sh_id = next_id; next_id += 1
    lines.append("#" + String(sh_id) + "=CLOSED_SHELL('',(" + f_refs + "));")
    var msb_id = next_id; next_id += 1
    lines.append("#" + String(msb_id) + "=MANIFOLD_SOLID_BREP('" + pname + "',#" + String(sh_id) + ");")
    var rep_id = next_id; next_id += 1
    lines.append("#" + String(rep_id) + "=ADVANCED_BREP_SHAPE_REPRESENTATION('" + pname + "',(#" + String(msb_id) + ",#17),#13);")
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
    """Export a multi-body STEP AP214 assembly using `NEXT_ASSEMBLY_USAGE_OCCURRENCE`."""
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
    if cfg.units == STEP_UNIT_MM:
        lines.append("#8=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));")
    else:
        lines.append("#8=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));")
    var next_id = 9

    for si in range(len(solids)):
        ref s = solids[si]
        var pname = _step_escape(s.name if s.name.byte_length() > 0 else "Body_" + String(si))
        var prod_id = next_id; next_id += 1
        lines.append("#" + String(prod_id) + "=PRODUCT('" + pname + "','" + pname + "','',(#3));")
        var pdf_id = next_id; next_id += 1
        lines.append("#" + String(pdf_id) + "=PRODUCT_DEFINITION_FORMATION('','',#" + String(prod_id) + ");")
        var pd_id = next_id; next_id += 1
        lines.append("#" + String(pd_id) + "=PRODUCT_DEFINITION('design','',#" + String(pdf_id) + ",#6);")
        var nauo_id = next_id; next_id += 1
        lines.append("#" + String(nauo_id) + "=NEXT_ASSEMBLY_USAGE_OCCURRENCE('occ_" + String(si) + "','" + pname + "','',#7,#" + String(pd_id) + ",$);")

        # Emit each solid's vertices & faces inline
        var vcp = List[Int]()
        var vvp = List[Int]()
        for vi in range(len(s.vertices)):
            var cp = _convert_pt_f64(s.vertex_f64(vi), scale, z_up)
            var cid = next_id; next_id += 1
            lines.append("#" + String(cid) + "=CARTESIAN_POINT('',(" + _step_f6(cp[0]) + "," + _step_f6(cp[1]) + "," + _step_f6(cp[2]) + "));")
            var vid = next_id; next_id += 1
            lines.append("#" + String(vid) + "=VERTEX_POINT('',#" + String(cid) + ");")
            vcp.append(cid); vvp.append(vid)
        var afs = List[Int]()
        for fi in range(len(s.faces)):
            ref f = s.faces[fi]
            if len(f.outer) < 3:
                continue
            var oe_refs = String("")
            var m = len(f.outer)
            for k in range(m):
                var a = f.outer[k]; var b = f.outer[(k + 1) % m]
                var dd = _convert_dir(s.vertices[b] - s.vertices[a], z_up)
                var d_id = next_id; next_id += 1
                lines.append("#" + String(d_id) + "=DIRECTION('',(" + _step_f6(dd[0]) + "," + _step_f6(dd[1]) + "," + _step_f6(dd[2]) + "));")
                var vc_id = next_id; next_id += 1
                lines.append("#" + String(vc_id) + "=VECTOR('',#" + String(d_id) + ",1.0);")
                var ln_id = next_id; next_id += 1
                lines.append("#" + String(ln_id) + "=LINE('',#" + String(vcp[a]) + ",#" + String(vc_id) + ");")
                var ec_id = next_id; next_id += 1
                lines.append("#" + String(ec_id) + "=EDGE_CURVE('',#" + String(vvp[a]) + ",#" + String(vvp[b]) + ",#" + String(ln_id) + ",.T.);")
                var oe_id = next_id; next_id += 1
                lines.append("#" + String(oe_id) + "=ORIENTED_EDGE('',*,*,#" + String(ec_id) + ",.T.);")
                if k > 0:
                    oe_refs += ","
                oe_refs += "#" + String(oe_id)
            var el_id = next_id; next_id += 1
            lines.append("#" + String(el_id) + "=EDGE_LOOP('',(" + oe_refs + "));")
            var fb_id = next_id; next_id += 1
            lines.append("#" + String(fb_id) + "=FACE_OUTER_BOUND('',#" + String(el_id) + ",.T.);")
            var nd = _convert_dir(f.normal, z_up)
            var n_id = next_id; next_id += 1
            lines.append("#" + String(n_id) + "=DIRECTION('',(" + _step_f6(nd[0]) + "," + _step_f6(nd[1]) + "," + _step_f6(nd[2]) + "));")
            var rd = _convert_dir(s.vertices[f.outer[1]] - s.vertices[f.outer[0]], z_up)
            var r_id = next_id; next_id += 1
            lines.append("#" + String(r_id) + "=DIRECTION('',(" + _step_f6(rd[0]) + "," + _step_f6(rd[1]) + "," + _step_f6(rd[2]) + "));")
            var ax_id = next_id; next_id += 1
            lines.append("#" + String(ax_id) + "=AXIS2_PLACEMENT_3D('',#" + String(vcp[f.outer[0]]) + ",#" + String(n_id) + ",#" + String(r_id) + ");")
            var surf_id = next_id; next_id += 1
            if f.surface.kind == SURFACE_CYLINDER and f.surface.radius > 1.0e-7:
                lines.append("#" + String(surf_id) + "=CYLINDRICAL_SURFACE('',#" + String(ax_id) + "," + _step_f6(f.surface.radius * scale) + ");")
            else:
                lines.append("#" + String(surf_id) + "=PLANE('',#" + String(ax_id) + ");")
            var af_id = next_id; next_id += 1
            lines.append("#" + String(af_id) + "=ADVANCED_FACE('" + _step_escape(f.tag) + "',(#" + String(fb_id) + "),#" + String(surf_id) + ",.T.);")
            afs.append(af_id)
        var f_refs = String("")
        for i in range(len(afs)):
            if i > 0:
                f_refs += ","
            f_refs += "#" + String(afs[i])
        var sh_id = next_id; next_id += 1
        lines.append("#" + String(sh_id) + "=CLOSED_SHELL('',(" + f_refs + "));")
        var msb_id = next_id; next_id += 1
        lines.append("#" + String(msb_id) + "=MANIFOLD_SOLID_BREP('" + pname + "',#" + String(sh_id) + ");")

    var out = String(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Flint Engine v6 Assembly STEP Export'),'2;1');\n"
        "FILE_NAME('" + aname + ".step','2026-01-01T00:00:00',('Flint'),('Flint Engine v6'),'Pure Mojo 1.2','Flint','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
    )
    for i in range(len(lines)):
        out += lines[i] + "\n"
    out += "ENDSEC;\nEND-ISO-10303-21;\n"
    return out^


def export_brep_assembly_tree_step(
    assembly: BRepAssembly,
    assembly_name: String = "FlintBRepAssembly",
    cfg: StepExportConfig = StepExportConfig(),
) -> String:
    """Exports a full `BRepAssembly` to ISO 10303-21 STEP AP214 with `NEXT_ASSEMBLY_USAGE_OCCURRENCE`,
    `REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION`, deduplicated `EDGE_CURVE`s, `FACE_BOUND` holes,
    and analytic `CYLINDRICAL_SURFACE`/`SPHERICAL_SURFACE`/`CONICAL_SURFACE`/`TOROIDAL_SURFACE` entities."""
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

    for ii in range(len(assembly.instances)):
        ref inst = assembly.instances[ii]
        if not inst.visible or inst.solid_index < 0 or inst.solid_index >= len(assembly.solids):
            continue
        # Export the solid in its LOCAL part frame so `ITEM_DEFINED_TRANSFORMATION`
        # applies `inst.rotation` and `inst.translation` exactly once (no double-transform!).
        var s = assembly.solids[inst.solid_index].copy()
        if (
            abs(inst.scale.x - Float32(1.0)) > Float32(1.0e-6)
            or abs(inst.scale.y - Float32(1.0)) > Float32(1.0e-6)
            or abs(inst.scale.z - Float32(1.0)) > Float32(1.0e-6)
        ):
            for vi in range(len(s.vertices)):
                var p = s.vertex_f64(vi)
                var sp = Vec3d(
                    p.x * Float64(inst.scale.x),
                    p.y * Float64(inst.scale.y),
                    p.z * Float64(inst.scale.z),
                )
                s.vertices[vi] = sp.to_vec3()
                if vi < len(s.vertices_f64):
                    s.vertices_f64[vi] = sp
        var pname = _step_escape(inst.id if inst.id.byte_length() > 0 else "Inst_" + String(ii))
        var prod_id = next_id; next_id += 1
        lines.append("#" + String(prod_id) + "=PRODUCT('" + pname + "','" + pname + "','',(#3));")
        var pdf_id = next_id; next_id += 1
        lines.append("#" + String(pdf_id) + "=PRODUCT_DEFINITION_FORMATION('','',#" + String(prod_id) + ");")
        var pd_id = next_id; next_id += 1
        lines.append("#" + String(pd_id) + "=PRODUCT_DEFINITION('design','',#" + String(pdf_id) + ",#6);")
        var pds_id = next_id; next_id += 1
        lines.append("#" + String(pds_id) + "=PRODUCT_DEFINITION_SHAPE('','',#" + String(pd_id) + ");")
        var nauo_id = next_id; next_id += 1
        lines.append("#" + String(nauo_id) + "=NEXT_ASSEMBLY_USAGE_OCCURRENCE('occ_" + String(ii) + "','" + pname + "','',#7,#" + String(pd_id) + ",$);")
        var nauo_pds_id = next_id; next_id += 1
        lines.append("#" + String(nauo_pds_id) + "=PRODUCT_DEFINITION_SHAPE('','',#" + String(nauo_id) + ");")

        # Instance placement AXIS2_PLACEMENT_3D + ITEM_DEFINED_TRANSFORMATION.
        # In Z-up STEP space (`z_up=True`), `#17`'s Z axis `(0,0,1)` maps from Flint +Y `(0,1,0)`,
        # and `#17`'s X ref_direction `(1,0,0)` maps from Flint +X `(1,0,0)`.
        var t_pt = _convert_pt_f64(Vec3d(Float64(inst.translation.x), Float64(inst.translation.y), Float64(inst.translation.z)), scale, z_up)
        var local_up = Vec3(0.0, 1.0, 0.0) if z_up else Vec3(0.0, 0.0, 1.0)
        var z_dir = _convert_dir(inst.rotation.rotate(local_up), z_up)
        var x_dir = _convert_dir(inst.rotation.rotate(Vec3(1.0, 0.0, 0.0)), z_up)
        var ip_id = next_id; next_id += 1
        lines.append("#" + String(ip_id) + "=CARTESIAN_POINT('',(" + _step_f6(t_pt[0]) + "," + _step_f6(t_pt[1]) + "," + _step_f6(t_pt[2]) + "));")
        var iz_id = next_id; next_id += 1
        lines.append("#" + String(iz_id) + "=DIRECTION('',(" + _step_f6(z_dir[0]) + "," + _step_f6(z_dir[1]) + "," + _step_f6(z_dir[2]) + "));")
        var ix_id = next_id; next_id += 1
        lines.append("#" + String(ix_id) + "=DIRECTION('',(" + _step_f6(x_dir[0]) + "," + _step_f6(x_dir[1]) + "," + _step_f6(x_dir[2]) + "));")
        var pl_id = next_id; next_id += 1
        lines.append("#" + String(pl_id) + "=AXIS2_PLACEMENT_3D('" + pname + "_xform',#" + String(ip_id) + ",#" + String(iz_id) + ",#" + String(ix_id) + ");")
        var idt_id = next_id; next_id += 1
        lines.append("#" + String(idt_id) + "=ITEM_DEFINED_TRANSFORMATION('" + pname + "_tr','',#17,#" + String(pl_id) + ");")

        # Vertices
        var vcp = List[Int]()
        var vvp = List[Int]()
        for vi in range(len(s.vertices)):
            var cp = _convert_pt_f64(s.vertex_f64(vi), scale, z_up)
            var cid = next_id; next_id += 1
            lines.append("#" + String(cid) + "=CARTESIAN_POINT('',(" + _step_f6(cp[0]) + "," + _step_f6(cp[1]) + "," + _step_f6(cp[2]) + "));")
            var vid = next_id; next_id += 1
            lines.append("#" + String(vid) + "=VERTEX_POINT('',#" + String(cid) + ");")
            vcp.append(cid); vvp.append(vid)

        # Deduplicated EDGE_CURVE table per solid (analytic CIRCLE/ARC + LINE)
        var circle_step_ids = List[Int](length=len(s.edge_curves), fill=-1)
        var edge_curve_id = Dict[UInt64, Int]()
        var edge_lo_v = Dict[UInt64, Int]()
        for fi in range(len(s.faces)):
            ref f = s.faces[fi]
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
                        var matched_ec = -1
                        if li == 0 and k < len(f.outer_edges):
                            var cand = f.outer_edges[k]
                            if cand >= 0 and cand < len(s.edge_curves):
                                var ck = s.edge_curves[cand].kind
                                if (ck == EDGE_CIRCLE or ck == EDGE_ARC) and s.edge_curves[cand].radius > 1.0e-7:
                                    matched_ec = cand
                        elif li > 0 and (li - 1) < len(f.hole_edges) and k < len(f.hole_edges[li - 1]):
                            var cand = f.hole_edges[li - 1][k]
                            if cand >= 0 and cand < len(s.edge_curves):
                                var ck = s.edge_curves[cand].kind
                                if (ck == EDGE_CIRCLE or ck == EDGE_ARC) and s.edge_curves[cand].radius > 1.0e-7:
                                    matched_ec = cand
                        if matched_ec < 0:
                            var plo = s.vertex_f64(lo)
                            var phi = s.vertex_f64(hi)
                            for eci in range(len(s.edge_curves)):
                                ref ec = s.edge_curves[eci]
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
                                ref ec = s.edge_curves[matched_ec]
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
                            lines.append("#" + String(ec_id) + "=EDGE_CURVE('',#" + String(vvp[lo]) + ",#" + String(vvp[hi]) + ",#" + String(cir_id) + ",.T.);")
                            edge_curve_id[ek] = ec_id
                            edge_lo_v[ek] = lo
                        else:
                            var dd = _convert_dir(s.vertices[hi] - s.vertices[lo], z_up)
                            var d_id = next_id; next_id += 1
                            lines.append("#" + String(d_id) + "=DIRECTION('',(" + _step_f6(dd[0]) + "," + _step_f6(dd[1]) + "," + _step_f6(dd[2]) + "));")
                            var vc_id = next_id; next_id += 1
                            lines.append("#" + String(vc_id) + "=VECTOR('',#" + String(d_id) + ",1.0);")
                            var ln_id = next_id; next_id += 1
                            lines.append("#" + String(ln_id) + "=LINE('',#" + String(vcp[lo]) + ",#" + String(vc_id) + ");")
                            var ec_id = next_id; next_id += 1
                            lines.append("#" + String(ec_id) + "=EDGE_CURVE('',#" + String(vvp[lo]) + ",#" + String(vvp[hi]) + ",#" + String(ln_id) + ",.T.);")
                            edge_curve_id[ek] = ec_id
                            edge_lo_v[ek] = lo

        var afs = List[Int]()
        for fi in range(len(s.faces)):
            ref f = s.faces[fi]
            if len(f.outer) < 3:
                continue
            var loops = List[List[Int]]()
            loops.append(f.outer.copy())
            for hi in range(len(f.holes)):
                loops.append(f.holes[hi].copy())
            var bnd_refs = String("")
            for li in range(len(loops)):
                ref lp = loops[li]
                var m = len(lp)
                if m < 3:
                    continue
                var oe_refs = String("")
                var oe_cnt = 0
                for k in range(m):
                    var a = lp[k]; var b = lp[(k + 1) % m]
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
                if bnd_refs.byte_length() > 0:
                    bnd_refs += ","
                bnd_refs += "#" + String(fb_id)
            if bnd_refs.byte_length() == 0:
                continue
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
                var n_id = next_id; next_id += 1
                lines.append("#" + String(n_id) + "=DIRECTION('',(" + _step_f6(nd[0]) + "," + _step_f6(nd[1]) + "," + _step_f6(nd[2]) + "));")
                var rd = _convert_dir(s.vertices[f.outer[1]] - s.vertices[f.outer[0]], z_up)
                var r_id = next_id; next_id += 1
                lines.append("#" + String(r_id) + "=DIRECTION('',(" + _step_f6(rd[0]) + "," + _step_f6(rd[1]) + "," + _step_f6(rd[2]) + "));")
                var ax_id = next_id; next_id += 1
                lines.append("#" + String(ax_id) + "=AXIS2_PLACEMENT_3D('',#" + String(vcp[f.outer[0]]) + ",#" + String(n_id) + ",#" + String(r_id) + ");")
                surf_id = next_id; next_id += 1
                lines.append("#" + String(surf_id) + "=PLANE('',#" + String(ax_id) + ");")
            var af_id = next_id; next_id += 1
            lines.append("#" + String(af_id) + "=ADVANCED_FACE('" + _step_escape(f.tag) + "',(" + bnd_refs + "),#" + String(surf_id) + ",.T.);")
            afs.append(af_id)
        var f_refs = String("")
        for i in range(len(afs)):
            if i > 0:
                f_refs += ","
            f_refs += "#" + String(afs[i])
        var sh_id = next_id; next_id += 1
        lines.append("#" + String(sh_id) + "=CLOSED_SHELL('',(" + f_refs + "));")
        var msb_id = next_id; next_id += 1
        lines.append("#" + String(msb_id) + "=MANIFOLD_SOLID_BREP('" + pname + "',#" + String(sh_id) + ");")
        var part_rep_id = next_id; next_id += 1
        lines.append("#" + String(part_rep_id) + "=ADVANCED_BREP_SHAPE_REPRESENTATION('" + pname + "',(#" + String(msb_id) + ",#17),#13);")
        var part_sdr_id = next_id; next_id += 1
        lines.append("#" + String(part_sdr_id) + "=SHAPE_DEFINITION_REPRESENTATION(#" + String(pds_id) + ",#" + String(part_rep_id) + ");")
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
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Flint Engine v8 BRepAssembly STEP Export'),'2;1');\n"
        "FILE_NAME('" + aname + ".step','2026-01-01T00:00:00',('Flint'),('Flint Engine v8'),'Pure Mojo 1.2','Flint','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
    )
    for i in range(len(lines)):
        out += lines[i] + "\n"
    out += "ENDSEC;\nEND-ISO-10303-21;\n"
    return out^
