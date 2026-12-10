"""Pure-Mojo ASCII DXF Parser, Writer & DXF-to-BRep 3D Extruder (`flint.procedural.dxf`).

100% Pure Mojo 1.2 (MIT-clean, zero external C/C++/JS dependencies):
  - Layered `DxfDocument` supporting `LINE`, `LWPOLYLINE` (open/closed + arc bulge),
    `CIRCLE`, `ARC`, and `TEXT`/`MTEXT`.
  - Round-trip `parse_dxf` / `export_dxf` (AutoCAD R2000 / AC1015 ASCII DXF).
  - `dxf_to_brep_solids`: converts closed DXF contours + inner hole cutouts directly
    into watertight Flint `BRepSolid` geometry via `brep_extrude`.
  - Built-in mechanical bracket & architectural floorplan v1/v2 presets.
"""
from std.collections import List
from std.math import abs, atan2, cos, max, min, sin, sqrt
from flint.core.math import Vec2
from flint.procedural.brep import BRepSolid, Wire2D, brep_extrude


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530
comptime _DEG2RAD: Float32 = 0.0174532925

comptime DXF_LINE: Int = 0
comptime DXF_LWPOLYLINE: Int = 1
comptime DXF_CIRCLE: Int = 2
comptime DXF_ARC: Int = 3
comptime DXF_TEXT: Int = 4


@fieldwise_init
struct DxfLayer(Copyable, Movable):
    var name: String
    var aci_color: Int
    var visible: Bool


struct DxfEntity(Copyable, Movable):
    var kind: Int
    var layer: String
    var aci_color: Int  # 0 = BYLAYER
    var x0: Float32
    var y0: Float32
    var x1: Float32
    var y1: Float32
    var radius: Float32
    var start_deg: Float32
    var end_deg: Float32
    var closed: Bool
    var points: List[Vec2]
    var bulges: List[Float32]
    var text: String
    var text_height: Float32

    def __init__(out self, kind: Int = DXF_LINE, layer: String = "0"):
        self.kind = kind
        self.layer = layer
        self.aci_color = 0
        self.x0 = Float32(0.0)
        self.y0 = Float32(0.0)
        self.x1 = Float32(0.0)
        self.y1 = Float32(0.0)
        self.radius = Float32(0.0)
        self.start_deg = Float32(0.0)
        self.end_deg = Float32(360.0)
        self.closed = False
        self.points = List[Vec2]()
        self.bulges = List[Float32]()
        self.text = ""
        self.text_height = Float32(2.5)


def aci_to_hex(aci: Int) -> String:
    """Maps standard AutoCAD Color Index (ACI) values to crisp dark-theme CAD hex colors."""
    if aci == 1:
        return "#ef4444"
    if aci == 2:
        return "#facc15"
    if aci == 3:
        return "#22c55e"
    if aci == 4:
        return "#22d3ee"
    if aci == 5:
        return "#3b82f6"
    if aci == 6:
        return "#e879f9"
    if aci == 8:
        return "#94a3b8"
    if aci == 9:
        return "#cbd5e1"
    if aci == 30:
        return "#fb923c"
    return "#e2e8f0"


def entity_kind_name(kind: Int) -> String:
    if kind == DXF_LINE:
        return "LINE"
    if kind == DXF_LWPOLYLINE:
        return "LWPOLYLINE"
    if kind == DXF_CIRCLE:
        return "CIRCLE"
    if kind == DXF_ARC:
        return "ARC"
    return "TEXT"


def _angle_in_sweep(cand: Float32, a0: Float32, theta: Float32) -> Bool:
    var diff = cand - a0
    if theta >= Float32(0.0):
        while diff < Float32(0.0):
            diff += _TAU
        while diff >= _TAU:
            diff -= _TAU
        return diff <= theta + Float32(1e-4)
    else:
        while diff > Float32(0.0):
            diff -= _TAU
        while diff <= -_TAU:
            diff += _TAU
        return diff >= theta - Float32(1e-4)


def _expand_bulge_arc_bounds(
    p0: Vec2,
    p1: Vec2,
    bulge: Float32,
    mut mn: Vec2,
    mut mx: Vec2,
):
    if abs(bulge) <= Float32(1e-4):
        return
    var chord = p1 - p0
    var d = sqrt(chord.x * chord.x + chord.y * chord.y)
    if d <= Float32(1e-5):
        return
    var theta = Float32(4.0) * atan2(bulge, Float32(1.0))
    var half_s = sin(theta * Float32(0.5))
    if abs(half_s) <= Float32(1e-6):
        return
    var r = abs(d / (Float32(2.0) * half_s))
    var mid = Vec2((p0.x + p1.x) * Float32(0.5), (p0.y + p1.y) * Float32(0.5))
    var nx = -chord.y / d
    var ny = chord.x / d
    var h_off = r * cos(theta * Float32(0.5))
    if bulge < Float32(0.0):
        h_off = -h_off
    var center = Vec2(mid.x + nx * h_off, mid.y + ny * h_off)
    var a0 = atan2(p0.y - center.y, p0.x - center.x)
    # Include arc midpoint
    var a_mid = a0 + theta * Float32(0.5)
    var pm = Vec2(center.x + cos(a_mid) * r, center.y + sin(a_mid) * r)
    mn = Vec2(min(mn.x, pm.x), min(mn.y, pm.y))
    mx = Vec2(max(mx.x, pm.x), max(mx.y, pm.y))
    # Include exact axis-aligned cardinal extrema inside the arc sweep
    var cardinals: Array[Float32, 4] = [
        Float32(0.0),
        _PI * Float32(0.5),
        _PI,
        -_PI * Float32(0.5),
    ]
    for ci in range(4):
        var ca = cardinals[ci]
        if _angle_in_sweep(ca, a0, theta):
            var cp = Vec2(center.x + cos(ca) * r, center.y + sin(ca) * r)
            mn = Vec2(min(mn.x, cp.x), min(mn.y, cp.y))
            mx = Vec2(max(mx.x, cp.x), max(mx.y, cp.y))


def entity_bounds(e: DxfEntity) -> Tuple[Vec2, Vec2]:
    """Returns `(min_pt, max_pt)` 2D bounding box of a single DXF entity (preserving `LWPOLYLINE.bulges`)."""
    if e.kind == DXF_LINE:
        return (
            Vec2(min(e.x0, e.x1), min(e.y0, e.y1)),
            Vec2(max(e.x0, e.x1), max(e.y0, e.y1)),
        )
    if e.kind == DXF_CIRCLE or e.kind == DXF_ARC:
        return (
            Vec2(e.x0 - e.radius, e.y0 - e.radius),
            Vec2(e.x0 + e.radius, e.y0 + e.radius),
        )
    if e.kind == DXF_LWPOLYLINE and len(e.points) > 0:
        var mn = e.points[0]
        var mx = mn
        var n = len(e.points)
        for i in range(1, n):
            var p = e.points[i]
            mn = Vec2(min(mn.x, p.x), min(mn.y, p.y))
            mx = Vec2(max(mx.x, p.x), max(mx.y, p.y))
        if len(e.bulges) > 0 and n >= 2:
            var seg_count = n if e.closed else (n - 1)
            for i in range(seg_count):
                var bulge = e.bulges[i] if i < len(e.bulges) else Float32(0.0)
                if abs(bulge) > Float32(1e-4):
                    var p0 = e.points[i]
                    var p1 = e.points[(i + 1) % n]
                    _expand_bulge_arc_bounds(p0, p1, bulge, mn, mx)
        return (mn, mx)
    var w = max(Float32(1.0), Float32(e.text.byte_length()) * e.text_height * Float32(0.6))
    return (Vec2(e.x0, e.y0), Vec2(e.x0 + w, e.y0 + e.text_height))


struct DxfDocument(Copyable, Movable):
    var name: String
    var units: String
    var layers: List[DxfLayer]
    var entities: List[DxfEntity]

    def __init__(out self, name: String = "drawing", units: String = "mm"):
        self.name = name
        self.units = units
        self.layers = List[DxfLayer]()
        self.entities = List[DxfEntity]()
        self.layers.append(DxfLayer("0", 7, True))

    def ensure_layer(mut self, name: String, aci_color: Int = 7):
        for i in range(len(self.layers)):
            if self.layers[i].name == name:
                return
        self.layers.append(DxfLayer(name, aci_color, True))

    def add_line(mut self, x0: Float32, y0: Float32, x1: Float32, y1: Float32, layer: String = "0", aci: Int = 0):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_LINE, layer)
        e.aci_color = aci
        e.x0 = x0; e.y0 = y0; e.x1 = x1; e.y1 = y1
        self.entities.append(e^)

    def add_circle(mut self, cx: Float32, cy: Float32, radius: Float32, layer: String = "0", aci: Int = 0):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_CIRCLE, layer)
        e.aci_color = aci
        e.x0 = cx; e.y0 = cy; e.radius = max(Float32(1e-4), radius)
        self.entities.append(e^)

    def add_arc(
        mut self,
        cx: Float32,
        cy: Float32,
        radius: Float32,
        start_deg: Float32,
        end_deg: Float32,
        layer: String = "0",
        aci: Int = 0,
    ):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_ARC, layer)
        e.aci_color = aci
        e.x0 = cx; e.y0 = cy; e.radius = max(Float32(1e-4), radius)
        e.start_deg = start_deg; e.end_deg = end_deg
        self.entities.append(e^)

    def add_polyline(
        mut self,
        var pts: List[Vec2],
        closed: Bool = True,
        layer: String = "0",
        aci: Int = 0,
    ):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_LWPOLYLINE, layer)
        e.aci_color = aci
        e.closed = closed
        var n = len(pts)
        e.points = pts^
        e.bulges = List[Float32](length=n, fill=Float32(0.0))
        self.entities.append(e^)

    def add_rect(
        mut self,
        x0: Float32,
        y0: Float32,
        w: Float32,
        h: Float32,
        layer: String = "0",
        aci: Int = 0,
    ):
        var pts = List[Vec2]()
        pts.append(Vec2(x0, y0))
        pts.append(Vec2(x0 + w, y0))
        pts.append(Vec2(x0 + w, y0 + h))
        pts.append(Vec2(x0, y0 + h))
        self.add_polyline(pts^, True, layer, aci)

    def add_text(
        mut self,
        x: Float32,
        y: Float32,
        text: String,
        height: Float32 = Float32(3.0),
        layer: String = "0",
        aci: Int = 0,
    ):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_TEXT, layer)
        e.aci_color = aci
        e.x0 = x; e.y0 = y; e.text = text; e.text_height = height
        self.entities.append(e^)

    def compute_bounds(self) -> Tuple[Vec2, Vec2]:
        if len(self.entities) == 0:
            return (Vec2(0.0, 0.0), Vec2(1.0, 1.0))
        var first = entity_bounds(self.entities[0])
        var mn = first[0]
        var mx = first[1]
        for i in range(1, len(self.entities)):
            var b = entity_bounds(self.entities[i])
            mn = Vec2(min(mn.x, b[0].x), min(mn.y, b[0].y))
            mx = Vec2(max(mx.x, b[1].x), max(mx.y, b[1].y))
        return (mn, mx)


# ---------------------------------------------------------------------------
# ASCII DXF Parser & Writer (R2000 / AC1015)
# ---------------------------------------------------------------------------


def _trim_ws(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == 32 or b[lo] == 9 or b[lo] == 13 or b[lo] == 10):
        lo += 1
    while hi > lo and (b[hi - 1] == 32 or b[hi - 1] == 9 or b[hi - 1] == 13 or b[hi - 1] == 10):
        hi -= 1
    var out = List[UInt8](capacity=max(0, hi - lo))
    for i in range(lo, hi):
        out.append(b[i])
    return String(unsafe_from_utf8=out)


def _split_lines(text: String) -> List[String]:
    var lines = List[String]()
    var b = text.as_bytes()
    var n = len(b)
    var start = 0
    for i in range(n):
        if b[i] == 10:  # '\n'
            var end = i
            if end > start and b[end - 1] == 13:
                end -= 1
            var buf = List[UInt8](capacity=max(0, end - start))
            for k in range(start, end):
                buf.append(b[k])
            lines.append(String(unsafe_from_utf8=buf))
            start = i + 1
    if start < n:
        var end = n
        if end > start and b[end - 1] == 13:
            end -= 1
        var buf = List[UInt8](capacity=max(0, end - start))
        for k in range(start, end):
            buf.append(b[k])
        lines.append(String(unsafe_from_utf8=buf))
    return lines^


def _to_int(s: String, fallback: Int = 0) -> Int:
    try:
        return Int(_trim_ws(s))
    except:
        return fallback


def _to_f32(s: String, fallback: Float32 = Float32(0.0)) -> Float32:
    try:
        return Float32(Float64(_trim_ws(s)))
    except:
        return fallback


def parse_dxf(text: String, name: String = "drawing") -> DxfDocument:
    """Parses standard ASCII DXF (`HEADER/$INSUNITS`, `TABLES/LAYER` + `ENTITIES`: LINE, LWPOLYLINE, CIRCLE, ARC, TEXT/MTEXT)."""
    var doc = DxfDocument(name, "mm")
    var lines = _split_lines(text)
    var n_lines = len(lines)

    var section = String("")
    var header_var = String("")
    var in_layer = False
    var cur_layer_name = String("")
    var cur_layer_color = 7

    var has_entity = False
    var ent = DxfEntity()
    var pending_x = Float32(0.0)
    var have_pending_x = False

    var i = 0
    while i + 1 < n_lines:
        var code = _to_int(lines[i], -999)
        var val = _trim_ws(lines[i + 1])
        i += 2

        if code == 0 and val == "SECTION":
            section = ""
            header_var = ""
            continue
        if code == 2 and section == "":
            section = val
            header_var = ""
            continue
        if code == 0 and val == "ENDSEC":
            if in_layer and cur_layer_name.byte_length() > 0:
                doc.ensure_layer(cur_layer_name, abs(cur_layer_color))
                in_layer = False
            if has_entity:
                doc.entities.append(ent.copy())
                has_entity = False
            section = ""
            header_var = ""
            continue
        if code == 0 and val == "EOF":
            break

        if section == "HEADER":
            if code == 9:
                header_var = val
            elif header_var == "$INSUNITS" and code == 70:
                var insunits = _to_int(val, 4)
                if insunits == 6:
                    doc.units = "m"
                elif insunits == 4:
                    doc.units = "mm"
                elif insunits == 5:
                    doc.units = "cm"

        elif section == "TABLES":
            if code == 0:
                if in_layer and cur_layer_name.byte_length() > 0:
                    doc.ensure_layer(cur_layer_name, abs(cur_layer_color))
                in_layer = val == "LAYER"
                cur_layer_name = ""
                cur_layer_color = 7
            elif in_layer:
                if code == 2:
                    cur_layer_name = val
                elif code == 62:
                    cur_layer_color = _to_int(val, 7)

        elif section == "ENTITIES":
            if code == 0:
                if has_entity:
                    doc.entities.append(ent.copy())
                    has_entity = False
                have_pending_x = False
                if val == "LINE":
                    ent = DxfEntity(DXF_LINE, "0")
                    has_entity = True
                elif val == "LWPOLYLINE":
                    ent = DxfEntity(DXF_LWPOLYLINE, "0")
                    has_entity = True
                elif val == "CIRCLE":
                    ent = DxfEntity(DXF_CIRCLE, "0")
                    has_entity = True
                elif val == "ARC":
                    ent = DxfEntity(DXF_ARC, "0")
                    has_entity = True
                elif val == "TEXT" or val == "MTEXT":
                    ent = DxfEntity(DXF_TEXT, "0")
                    has_entity = True
            elif has_entity:
                if code == 8:
                    ent.layer = val
                    doc.ensure_layer(val)
                elif code == 62:
                    ent.aci_color = _to_int(val, 0)
                elif ent.kind == DXF_LWPOLYLINE:
                    if code == 70:
                        ent.closed = (_to_int(val, 0) & 1) != 0
                    elif code == 10:
                        pending_x = _to_f32(val)
                        have_pending_x = True
                    elif code == 20:
                        var py = _to_f32(val)
                        if have_pending_x:
                            ent.points.append(Vec2(pending_x, py))
                            ent.bulges.append(Float32(0.0))
                            have_pending_x = False
                    elif code == 42 and len(ent.bulges) > 0:
                        ent.bulges[len(ent.bulges) - 1] = _to_f32(val)
                else:
                    if code == 10:
                        ent.x0 = _to_f32(val)
                    elif code == 20:
                        ent.y0 = _to_f32(val)
                    elif code == 11:
                        ent.x1 = _to_f32(val)
                    elif code == 21:
                        ent.y1 = _to_f32(val)
                    elif code == 40:
                        if ent.kind == DXF_TEXT:
                            ent.text_height = max(Float32(0.1), _to_f32(val, Float32(2.5)))
                        else:
                            ent.radius = max(Float32(1e-4), _to_f32(val))
                    elif code == 50:
                        ent.start_deg = _to_f32(val)
                    elif code == 51:
                        ent.end_deg = _to_f32(val)
                    elif code == 1:
                        ent.text = val

    if has_entity:
        doc.entities.append(ent.copy())
    return doc^


def _pair(code: Int, val: String) -> String:
    return String(code) + "\n" + val + "\n"


def export_dxf(doc: DxfDocument) -> String:
    """Exports a `DxfDocument` to valid AutoCAD R2000 (AC1015) ASCII DXF text."""
    var out = String("")
    out += _pair(0, "SECTION")
    out += _pair(2, "HEADER")
    out += _pair(9, "$ACADVER")
    out += _pair(1, "AC1015")
    var insunits_code = String("4")
    if doc.units == "m":
        insunits_code = "6"
    elif doc.units == "cm":
        insunits_code = "5"
    out += _pair(9, "$INSUNITS")
    out += _pair(70, insunits_code)
    out += _pair(0, "ENDSEC")

    out += _pair(0, "SECTION")
    out += _pair(2, "TABLES")
    out += _pair(0, "TABLE")
    out += _pair(2, "LAYER")
    out += _pair(70, String(len(doc.layers)))
    for i in range(len(doc.layers)):
        ref ly = doc.layers[i]
        out += _pair(0, "LAYER")
        out += _pair(2, ly.name)
        out += _pair(70, "0")
        out += _pair(62, String(ly.aci_color if ly.visible else -abs(ly.aci_color)))
        out += _pair(6, "CONTINUOUS")
    out += _pair(0, "ENDTAB")
    out += _pair(0, "ENDSEC")

    out += _pair(0, "SECTION")
    out += _pair(2, "ENTITIES")
    for i in range(len(doc.entities)):
        ref e = doc.entities[i]
        if e.kind == DXF_LINE:
            out += _pair(0, "LINE")
            out += _pair(8, e.layer)
            if e.aci_color > 0:
                out += _pair(62, String(e.aci_color))
            out += _pair(10, String(Float64(e.x0)))
            out += _pair(20, String(Float64(e.y0)))
            out += _pair(11, String(Float64(e.x1)))
            out += _pair(21, String(Float64(e.y1)))
        elif e.kind == DXF_CIRCLE:
            out += _pair(0, "CIRCLE")
            out += _pair(8, e.layer)
            if e.aci_color > 0:
                out += _pair(62, String(e.aci_color))
            out += _pair(10, String(Float64(e.x0)))
            out += _pair(20, String(Float64(e.y0)))
            out += _pair(40, String(Float64(e.radius)))
        elif e.kind == DXF_ARC:
            out += _pair(0, "ARC")
            out += _pair(8, e.layer)
            if e.aci_color > 0:
                out += _pair(62, String(e.aci_color))
            out += _pair(10, String(Float64(e.x0)))
            out += _pair(20, String(Float64(e.y0)))
            out += _pair(40, String(Float64(e.radius)))
            out += _pair(50, String(Float64(e.start_deg)))
            out += _pair(51, String(Float64(e.end_deg)))
        elif e.kind == DXF_LWPOLYLINE:
            out += _pair(0, "LWPOLYLINE")
            out += _pair(8, e.layer)
            if e.aci_color > 0:
                out += _pair(62, String(e.aci_color))
            out += _pair(90, String(len(e.points)))
            out += _pair(70, "1" if e.closed else "0")
            for pi in range(len(e.points)):
                out += _pair(10, String(Float64(e.points[pi].x)))
                out += _pair(20, String(Float64(e.points[pi].y)))
                if pi < len(e.bulges) and abs(e.bulges[pi]) > Float32(1e-6):
                    out += _pair(42, String(Float64(e.bulges[pi])))
        else:
            out += _pair(0, "TEXT")
            out += _pair(8, e.layer)
            if e.aci_color > 0:
                out += _pair(62, String(e.aci_color))
            out += _pair(10, String(Float64(e.x0)))
            out += _pair(20, String(Float64(e.y0)))
            out += _pair(40, String(Float64(e.text_height)))
            out += _pair(1, e.text)
    out += _pair(0, "ENDSEC")
    out += _pair(0, "EOF")
    return out


# ---------------------------------------------------------------------------
# DXF Closed Contours -> Watertight 3D B-Rep Solid Extrusion (with Holes!)
# ---------------------------------------------------------------------------


def _tessellate_polyline_to_wire(e: DxfEntity, arc_segs: Int = 8) -> Wire2D:
    var w = Wire2D()
    var n = len(e.points)
    for i in range(n):
        var p0 = e.points[i]
        var p1 = e.points[(i + 1) % n]
        w.points.append(p0)
        var bulge = e.bulges[i] if i < len(e.bulges) else Float32(0.0)
        if abs(bulge) > Float32(1e-4) and (i + 1 < n or e.closed):
            # DXF bulge = tan(theta / 4)
            var theta = Float32(4.0) * atan2(bulge, Float32(1.0))
            var chord = p1 - p0
            var d = sqrt(chord.x * chord.x + chord.y * chord.y)
            if d > Float32(1e-5):
                var r = abs(d / (Float32(2.0) * sin(theta * Float32(0.5))))
                var mid = Vec2((p0.x + p1.x) * Float32(0.5), (p0.y + p1.y) * Float32(0.5))
                var nx = -chord.y / d
                var ny = chord.x / d
                var h_off = r * cos(theta * Float32(0.5))
                if bulge < Float32(0.0):
                    h_off = -h_off
                var center = Vec2(mid.x + nx * h_off, mid.y + ny * h_off)
                var a0 = atan2(p0.y - center.y, p0.x - center.x)
                for s in range(1, arc_segs):
                    var ang = a0 + theta * (Float32(s) / Float32(arc_segs))
                    w.points.append(Vec2(center.x + cos(ang) * r, center.y + sin(ang) * r))
    return w^


def _point_in_wire(pt: Vec2, w: Wire2D) -> Bool:
    var inside = False
    var n = len(w.points)
    for i in range(n):
        var a = w.points[i]
        var b = w.points[(i + 1) % n]
        var cond = (a.y > pt.y) != (b.y > pt.y)
        if cond:
            var x_int = (b.x - a.x) * (pt.y - a.y) / ((b.y - a.y) + Float32(1e-12)) + a.x
            if pt.x < x_int:
                inside = not inside
    return inside


def dxf_to_brep_solids(
    doc: DxfDocument,
    extrude_height: Float32 = Float32(10.0),
    layer_filter: String = "",
    scale_to_m: Float32 = Float32(0.001),
) -> List[BRepSolid]:
    """Extrudes closed DXF polylines & circles (grouping interior cutouts as holes) into watertight `BRepSolid`s."""
    var wires = List[Wire2D]()
    var areas = List[Float32]()
    var sc = Float32(1.0)
    if doc.units == "mm":
        sc = scale_to_m
    elif doc.units == "cm":
        sc = Float32(0.01)

    for i in range(len(doc.entities)):
        ref e = doc.entities[i]
        if layer_filter.byte_length() > 0 and e.layer != layer_filter:
            continue
        if e.kind == DXF_LWPOLYLINE and e.closed and len(e.points) >= 3:
            var raw_w = _tessellate_polyline_to_wire(e)
            var w = Wire2D()
            for pi in range(len(raw_w.points)):
                w.points.append(Vec2(raw_w.points[pi].x * sc, raw_w.points[pi].y * sc))
            w.ensure_ccw()
            var a = abs(w.signed_area())
            if a > Float32(1e-8):
                wires.append(w^)
                areas.append(a)
        elif e.kind == DXF_CIRCLE and e.radius > Float32(1e-4):
            var w = Wire2D()
            var segs = 20
            var r = e.radius * sc
            var cx = e.x0 * sc
            var cy = e.y0 * sc
            for k in range(segs):
                var ang = _TAU * (Float32(k) / Float32(segs))
                w.points.append(Vec2(cx + cos(ang) * r, cy + sin(ang) * r))
            w.ensure_ccw()
            var a = abs(w.signed_area())
            wires.append(w^)
            areas.append(a)

    # Classify each wire: if strictly contained in a larger wire, attach it as a hole of its smallest enclosing parent.
    var nw = len(wires)
    var parent = List[Int](length=nw, fill=-1)
    for ci in range(nw):
        var probe = wires[ci].points[0]
        var best_p = -1
        var best_a = Float32(1e30)
        for pi in range(nw):
            if pi == ci or areas[pi] <= areas[ci]:
                continue
            if _point_in_wire(probe, wires[pi]) and areas[pi] < best_a:
                best_a = areas[pi]
                best_p = pi
        parent[ci] = best_p

    var solids = List[BRepSolid]()
    var h_m = max(Float32(1e-4), extrude_height * sc)
    for wi in range(nw):
        if parent[wi] != -1:
            continue
        var holes = List[Wire2D]()
        for hi in range(nw):
            if parent[hi] == wi:
                holes.append(wires[hi].copy())
        solids.append(brep_extrude(wires[wi], holes, h_m, Float32(0.0), doc.name + "_solid_" + String(len(solids))))
    return solids^


# ---------------------------------------------------------------------------
# Built-In CAD Blueprint Presets (v1 & v2 for Diff / Revision Clouds / 3D)
# ---------------------------------------------------------------------------


def dxf_preset_bracket_v1() -> DxfDocument:
    """Mechanical mounting bracket Rev A (120 x 80 mm with 4 corner M6 holes + center bore)."""
    var d = DxfDocument("bracket_rev_a", "mm")
    d.ensure_layer("OUTLINE", 7)
    d.ensure_layer("HOLES", 4)
    d.ensure_layer("CENTERLINES", 1)
    d.ensure_layer("ANNOTATIONS", 2)

    d.add_rect(0.0, 0.0, 120.0, 80.0, "OUTLINE")
    d.add_circle(15.0, 15.0, 3.2, "HOLES")
    d.add_circle(105.0, 15.0, 3.2, "HOLES")
    d.add_circle(15.0, 65.0, 3.2, "HOLES")
    d.add_circle(105.0, 65.0, 3.2, "HOLES")
    d.add_circle(60.0, 40.0, 14.0, "HOLES")

    d.add_line(-5.0, 40.0, 125.0, 40.0, "CENTERLINES")
    d.add_line(60.0, -5.0, 60.0, 85.0, "CENTERLINES")
    d.add_text(4.0, 84.0, "BRACKET REV A - 120x80mm THK 10mm", 3.5, "ANNOTATIONS")
    d.add_text(78.0, 36.0, "LEGACY BORE R14", 2.5, "ANNOTATIONS")
    return d^


def dxf_preset_bracket_v2() -> DxfDocument:
    """Mechanical mounting bracket Rev B (widened center bore, added alignment pin holes, updated note)."""
    var d = DxfDocument("bracket_rev_b", "mm")
    d.ensure_layer("OUTLINE", 7)
    d.ensure_layer("HOLES", 4)
    d.ensure_layer("CENTERLINES", 1)
    d.ensure_layer("ANNOTATIONS", 2)

    d.add_rect(0.0, 0.0, 120.0, 80.0, "OUTLINE")
    d.add_circle(15.0, 15.0, 3.2, "HOLES")
    d.add_circle(105.0, 15.0, 3.2, "HOLES")
    d.add_circle(15.0, 65.0, 3.2, "HOLES")
    d.add_circle(105.0, 65.0, 3.2, "HOLES")
    # Modified center bore (R14 -> R18) + two new alignment dowel holes
    d.add_circle(60.0, 40.0, 18.0, "HOLES")
    d.add_circle(35.0, 40.0, 2.5, "HOLES")
    d.add_circle(85.0, 40.0, 2.5, "HOLES")

    d.add_line(-5.0, 40.0, 125.0, 40.0, "CENTERLINES")
    d.add_line(60.0, -5.0, 60.0, 85.0, "CENTERLINES")
    d.add_text(4.0, 84.0, "BRACKET REV B - 120x80mm THK 10mm", 3.5, "ANNOTATIONS")
    return d^


def dxf_preset_floorplan_v1() -> DxfDocument:
    """Architectural studio floorplan Rev A (8 x 6 m)."""
    var d = DxfDocument("studio_plan_a", "m")
    d.ensure_layer("WALLS", 7)
    d.ensure_layer("DOORS", 3)
    d.ensure_layer("FURNITURE", 5)
    d.ensure_layer("LABELS", 2)

    d.add_rect(0.0, 0.0, 8.0, 6.0, "WALLS")
    d.add_line(4.5, 0.0, 4.5, 4.2, "WALLS")
    # Door swing arc (0.90 m)
    d.add_line(4.5, 4.2, 5.4, 4.2, "DOORS")
    d.add_arc(4.5, 4.2, 0.9, 0.0, 90.0, "DOORS")
    # Studio desk
    d.add_rect(0.8, 4.2, 1.8, 0.8, "FURNITURE")
    d.add_text(1.2, 2.6, "MAIN STUDIO", 0.35, "LABELS")
    d.add_text(5.4, 2.6, "WORKSHOP", 0.35, "LABELS")
    return d^


def dxf_preset_floorplan_v2() -> DxfDocument:
    """Architectural studio floorplan Rev B (added conference table & moved partition)."""
    var d = DxfDocument("studio_plan_b", "m")
    d.ensure_layer("WALLS", 7)
    d.ensure_layer("DOORS", 3)
    d.ensure_layer("FURNITURE", 5)
    d.ensure_layer("LABELS", 2)

    d.add_rect(0.0, 0.0, 8.0, 6.0, "WALLS")
    d.add_line(4.5, 0.0, 4.5, 4.2, "WALLS")
    d.add_line(4.5, 4.2, 5.4, 4.2, "DOORS")
    d.add_arc(4.5, 4.2, 0.9, 0.0, 90.0, "DOORS")
    d.add_rect(0.8, 4.2, 1.8, 0.8, "FURNITURE")
    # Added conference table & pillar
    d.add_rect(5.4, 1.0, 1.8, 1.0, "FURNITURE")
    d.add_circle(2.2, 1.6, 0.35, "WALLS")
    d.add_text(1.2, 2.6, "MAIN STUDIO", 0.35, "LABELS")
    d.add_text(5.4, 2.6, "MEETING ROOM", 0.35, "LABELS")
    return d^


def dxf_preset_by_name(name: String) -> DxfDocument:
    if name == "bracket_v2" or name == "bracket_rev_b":
        return dxf_preset_bracket_v2()
    if name == "floorplan" or name == "floorplan_v1":
        return dxf_preset_floorplan_v1()
    if name == "floorplan_v2":
        return dxf_preset_floorplan_v2()
    return dxf_preset_bracket_v1()
