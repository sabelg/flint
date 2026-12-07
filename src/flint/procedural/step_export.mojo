"""Clean-Room ISO 10303-21 STEP (`AP214`) CAD Exporter (`flint.procedural.step_export`).

100% Pure Mojo 1.2 writer emitting standards-compliant `.step` B-Rep files (`MANIFOLD_SOLID_BREP`,
`CLOSED_SHELL`, `ADVANCED_FACE`, `FACE_OUTER_BOUND`, `FACE_BOUND`, `EDGE_LOOP`, `ORIENTED_EDGE`,
`EDGE_CURVE`, `VERTEX_POINT`, `CARTESIAN_POINT`, `PLANE`, `AXIS2_PLACEMENT_3D`, `LINE`) in
millimetres or metres and Y-up or Z-up, together with a structured `StepExportReport`.
"""
from std.collections import Dict, List
from std.math import abs, round

from flint.core.math import Vec3
from flint.procedural.brep import BRepSolid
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


def _convert_pt(p: Vec3, scale: Float64, z_up: Bool) -> Tuple[Float64, Float64, Float64]:
    var x = Float64(p.x) * scale
    var y = Float64(p.y) * scale
    var z = Float64(p.z) * scale
    if z_up:
        # Flint Y-up (X right, Y up, Z forward) -> CAD Z-up (X right, Y=-Z, Z=Y)
        return (x, -z, y)
    return (x, y, z)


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

    # 1. Vertices -> CARTESIAN_POINT + VERTEX_POINT
    var vert_cp_id = List[Int]()
    var vert_vp_id = List[Int]()
    for vi in range(len(solid.vertices)):
        var cp = _convert_pt(solid.vertices[vi], scale, z_up)
        var cid = next_id; next_id += 1
        lines.append("#" + String(cid) + "=CARTESIAN_POINT('',(" + _step_f6(cp[0]) + "," + _step_f6(cp[1]) + "," + _step_f6(cp[2]) + "));")
        var vid = next_id; next_id += 1
        lines.append("#" + String(vid) + "=VERTEX_POINT('',#" + String(cid) + ");")
        vert_cp_id.append(cid)
        vert_vp_id.append(vid)
    rep.vertex_count = len(solid.vertices)

    # 2. Unique undirected edges -> DIRECTION + VECTOR + LINE + EDGE_CURVE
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

        # Face plane placement from first outer vertex + face normal + first edge tangent
        var nd = _convert_dir(f.normal, z_up)
        var ref_e = solid.vertices[f.outer[1]] - solid.vertices[f.outer[0]]
        var rd = _convert_dir(ref_e, z_up)
        var n_id = next_id; next_id += 1
        lines.append("#" + String(n_id) + "=DIRECTION('',(" + _step_f6(nd[0]) + "," + _step_f6(nd[1]) + "," + _step_f6(nd[2]) + "));")
        var r_id = next_id; next_id += 1
        lines.append("#" + String(r_id) + "=DIRECTION('',(" + _step_f6(rd[0]) + "," + _step_f6(rd[1]) + "," + _step_f6(rd[2]) + "));")
        var ax_id = next_id; next_id += 1
        lines.append("#" + String(ax_id) + "=AXIS2_PLACEMENT_3D('',#" + String(vert_cp_id[f.outer[0]]) + ",#" + String(n_id) + ",#" + String(r_id) + ");")
        var pl_id = next_id; next_id += 1
        lines.append("#" + String(pl_id) + "=PLANE('',#" + String(ax_id) + ");")

        var b_refs = String("")
        for bi in range(len(bound_ids)):
            if bi > 0:
                b_refs += ","
            b_refs += "#" + String(bound_ids[bi])
        var af_id = next_id; next_id += 1
        lines.append("#" + String(af_id) + "=ADVANCED_FACE('" + _step_escape(f.tag) + "',(" + b_refs + "),#" + String(pl_id) + ",.T.);")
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
