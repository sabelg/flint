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
comptime DXF_ELLIPSE: Int = 5
comptime DXF_SPLINE: Int = 6
comptime DXF_DIMENSION: Int = 7
comptime DXF_INSERT: Int = 8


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
    var ratio: Float32        # ELLIPSE minor/major ratio
    var block_name: String    # INSERT referenced block name
    var scale_x: Float32      # INSERT X scale
    var scale_y: Float32      # INSERT Y scale
    var rotation_deg: Float32 # INSERT / TEXT rotation in degrees
    var spline_degree: Int    # SPLINE degree (code 71)
    var knots: List[Float32]  # SPLINE knot vector (code 40)
    var weights: List[Float32] # SPLINE rational weights (code 41)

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
        self.ratio = Float32(1.0)
        self.block_name = ""
        self.scale_x = Float32(1.0)
        self.scale_y = Float32(1.0)
        self.rotation_deg = Float32(0.0)
        self.spline_degree = 3
        self.knots = List[Float32]()
        self.weights = List[Float32]()


struct DxfBlock(Copyable, Movable):
    """Named DXF `BLOCK` definition instantiated via `INSERT`."""
    var name: String
    var base_x: Float32
    var base_y: Float32
    var entities: List[DxfEntity]

    def __init__(out self, name: String = ""):
        self.name = name
        self.base_x = Float32(0.0)
        self.base_y = Float32(0.0)
        self.entities = List[DxfEntity]()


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
    if kind == DXF_ELLIPSE:
        return "ELLIPSE"
    if kind == DXF_SPLINE:
        return "SPLINE"
    if kind == DXF_DIMENSION:
        return "DIMENSION"
    if kind == DXF_INSERT:
        return "INSERT"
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
    if e.kind == DXF_ELLIPSE:
        var maj = sqrt(e.x1 * e.x1 + e.y1 * e.y1)
        var r_max = max(maj, maj * abs(e.ratio))
        return (Vec2(e.x0 - r_max, e.y0 - r_max), Vec2(e.x0 + r_max, e.y0 + r_max))
    if e.kind == DXF_SPLINE and len(e.points) > 0:
        var mn = e.points[0]
        var mx = mn
        for i in range(1, len(e.points)):
            var p = e.points[i]
            mn = Vec2(min(mn.x, p.x), min(mn.y, p.y))
            mx = Vec2(max(mx.x, p.x), max(mx.y, p.y))
        return (mn, mx)
    if e.kind == DXF_DIMENSION:
        return (
            Vec2(min(e.x0, e.x1), min(e.y0, e.y1)),
            Vec2(max(e.x0, e.x1), max(e.y0, e.y1)),
        )
    if e.kind == DXF_INSERT:
        return (Vec2(e.x0, e.y0), Vec2(e.x0, e.y0))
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
    var blocks: List[DxfBlock]

    def __init__(out self, name: String = "drawing", units: String = "mm"):
        self.name = name
        self.units = units
        self.layers = List[DxfLayer]()
        self.entities = List[DxfEntity]()
        self.blocks = List[DxfBlock]()
        self.layers.append(DxfLayer("0", 7, True))

    def add_block(mut self, var block: DxfBlock):
        self.blocks.append(block^)

    def add_insert(
        mut self,
        block_name: String,
        x: Float32,
        y: Float32,
        scale_x: Float32 = Float32(1.0),
        scale_y: Float32 = Float32(1.0),
        rotation_deg: Float32 = Float32(0.0),
        layer: String = "0",
    ):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_INSERT, layer)
        e.block_name = block_name
        e.x0 = x; e.y0 = y
        e.scale_x = scale_x; e.scale_y = scale_y
        e.rotation_deg = rotation_deg
        self.entities.append(e^)

    def add_ellipse(
        mut self,
        cx: Float32,
        cy: Float32,
        major_dx: Float32,
        major_dy: Float32,
        ratio: Float32 = Float32(0.5),
        layer: String = "0",
    ):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_ELLIPSE, layer)
        e.x0 = cx; e.y0 = cy; e.x1 = major_dx; e.y1 = major_dy
        e.ratio = max(Float32(1e-4), ratio)
        e.start_deg = Float32(0.0); e.end_deg = _TAU
        self.entities.append(e^)

    def add_spline(
        mut self,
        var control_points: List[Vec2],
        closed: Bool = False,
        layer: String = "0",
    ):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_SPLINE, layer)
        e.points = control_points^
        e.closed = closed
        self.entities.append(e^)

    def add_dimension(
        mut self,
        x0: Float32,
        y0: Float32,
        x1: Float32,
        y1: Float32,
        label: String = "",
        layer: String = "DIM",
    ):
        self.ensure_layer(layer)
        var e = DxfEntity(DXF_DIMENSION, layer)
        e.x0 = x0; e.y0 = y0; e.x1 = x1; e.y1 = y1
        e.text = label
        self.entities.append(e^)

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
    var in_block = False
    var cur_block = DxfBlock()
    var block_has_ent = False
    var block_ent = DxfEntity()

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
            if in_block:
                if block_has_ent:
                    cur_block.entities.append(block_ent.copy())
                    block_has_ent = False
                if cur_block.name.byte_length() > 0:
                    doc.blocks.append(cur_block.copy())
                in_block = False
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

        elif section == "BLOCKS":
            if code == 0:
                if block_has_ent:
                    cur_block.entities.append(block_ent.copy())
                    block_has_ent = False
                have_pending_x = False
                if val == "BLOCK":
                    cur_block = DxfBlock()
                    in_block = True
                elif val == "ENDBLK":
                    if in_block and cur_block.name.byte_length() > 0:
                        doc.blocks.append(cur_block.copy())
                    in_block = False
                elif in_block:
                    if val == "LINE":
                        block_ent = DxfEntity(DXF_LINE, "0"); block_has_ent = True
                    elif val == "LWPOLYLINE":
                        block_ent = DxfEntity(DXF_LWPOLYLINE, "0"); block_has_ent = True
                    elif val == "CIRCLE":
                        block_ent = DxfEntity(DXF_CIRCLE, "0"); block_has_ent = True
                    elif val == "ARC":
                        block_ent = DxfEntity(DXF_ARC, "0"); block_has_ent = True
                    elif val == "ELLIPSE":
                        block_ent = DxfEntity(DXF_ELLIPSE, "0"); block_has_ent = True
                    elif val == "SPLINE":
                        block_ent = DxfEntity(DXF_SPLINE, "0"); block_has_ent = True
                    elif val == "DIMENSION":
                        block_ent = DxfEntity(DXF_DIMENSION, "0"); block_has_ent = True
                    elif val == "INSERT":
                        block_ent = DxfEntity(DXF_INSERT, "0"); block_has_ent = True
                    elif val == "TEXT" or val == "MTEXT":
                        block_ent = DxfEntity(DXF_TEXT, "0"); block_has_ent = True
            elif in_block and not block_has_ent:
                if code == 2:
                    cur_block.name = val
                elif code == 10:
                    cur_block.base_x = _to_f32(val)
                elif code == 20:
                    cur_block.base_y = _to_f32(val)
            elif in_block and block_has_ent:
                if code == 8:
                    block_ent.layer = val
                    doc.ensure_layer(val)
                elif code == 62:
                    block_ent.aci_color = _to_int(val, 0)
                elif block_ent.kind == DXF_LWPOLYLINE:
                    if code == 70:
                        block_ent.closed = (_to_int(val, 0) & 1) != 0
                    elif code == 10:
                        pending_x = _to_f32(val); have_pending_x = True
                    elif code == 20:
                        if have_pending_x:
                            block_ent.points.append(Vec2(pending_x, _to_f32(val)))
                            block_ent.bulges.append(Float32(0.0))
                            have_pending_x = False
                    elif code == 42 and len(block_ent.bulges) > 0:
                        block_ent.bulges[len(block_ent.bulges) - 1] = _to_f32(val)
                elif block_ent.kind == DXF_SPLINE:
                    if code == 70:
                        block_ent.closed = (_to_int(val, 0) & 1) != 0
                    elif code == 71:
                        block_ent.spline_degree = max(1, _to_int(val, 3))
                    elif code == 40:
                        block_ent.knots.append(_to_f32(val))
                    elif code == 41:
                        block_ent.weights.append(_to_f32(val, Float32(1.0)))
                    elif code == 10:
                        pending_x = _to_f32(val); have_pending_x = True
                    elif code == 20:
                        if have_pending_x:
                            block_ent.points.append(Vec2(pending_x, _to_f32(val)))
                            have_pending_x = False
                elif block_ent.kind == DXF_INSERT:
                    if code == 2:
                        block_ent.block_name = val
                    elif code == 10:
                        block_ent.x0 = _to_f32(val)
                    elif code == 20:
                        block_ent.y0 = _to_f32(val)
                    elif code == 41:
                        block_ent.scale_x = _to_f32(val, Float32(1.0))
                    elif code == 42:
                        block_ent.scale_y = _to_f32(val, Float32(1.0))
                    elif code == 50:
                        block_ent.rotation_deg = _to_f32(val, Float32(0.0))
                elif block_ent.kind == DXF_ELLIPSE:
                    if code == 10:
                        block_ent.x0 = _to_f32(val)
                    elif code == 20:
                        block_ent.y0 = _to_f32(val)
                    elif code == 11:
                        block_ent.x1 = _to_f32(val)
                    elif code == 21:
                        block_ent.y1 = _to_f32(val)
                    elif code == 40:
                        block_ent.ratio = max(Float32(1e-4), _to_f32(val, Float32(1.0)))
                    elif code == 41:
                        block_ent.start_deg = _to_f32(val, Float32(0.0))
                    elif code == 42:
                        block_ent.end_deg = _to_f32(val, _TAU)
                elif block_ent.kind == DXF_DIMENSION:
                    if code == 10 or code == 13:
                        block_ent.x0 = _to_f32(val)
                    elif code == 20 or code == 23:
                        block_ent.y0 = _to_f32(val)
                    elif code == 14 or code == 11:
                        block_ent.x1 = _to_f32(val)
                    elif code == 24 or code == 21:
                        block_ent.y1 = _to_f32(val)
                    elif code == 1:
                        block_ent.text = val
                else:
                    if code == 10:
                        block_ent.x0 = _to_f32(val)
                    elif code == 20:
                        block_ent.y0 = _to_f32(val)
                    elif code == 11:
                        block_ent.x1 = _to_f32(val)
                    elif code == 21:
                        block_ent.y1 = _to_f32(val)
                    elif code == 40:
                        if block_ent.kind == DXF_TEXT:
                            block_ent.text_height = max(Float32(0.1), _to_f32(val, Float32(2.5)))
                        else:
                            block_ent.radius = max(Float32(1e-4), _to_f32(val))
                    elif code == 50:
                        if block_ent.kind == DXF_TEXT:
                            block_ent.rotation_deg = _to_f32(val)
                        else:
                            block_ent.start_deg = _to_f32(val)
                    elif code == 51:
                        block_ent.end_deg = _to_f32(val)
                    elif code == 1:
                        block_ent.text = val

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
                elif val == "ELLIPSE":
                    ent = DxfEntity(DXF_ELLIPSE, "0")
                    has_entity = True
                elif val == "SPLINE":
                    ent = DxfEntity(DXF_SPLINE, "0")
                    has_entity = True
                elif val == "DIMENSION":
                    ent = DxfEntity(DXF_DIMENSION, "0")
                    has_entity = True
                elif val == "INSERT":
                    ent = DxfEntity(DXF_INSERT, "0")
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
                elif ent.kind == DXF_SPLINE:
                    if code == 70:
                        ent.closed = (_to_int(val, 0) & 1) != 0
                    elif code == 71:
                        ent.spline_degree = max(1, _to_int(val, 3))
                    elif code == 40:
                        ent.knots.append(_to_f32(val))
                    elif code == 41:
                        ent.weights.append(_to_f32(val, Float32(1.0)))
                    elif code == 10:
                        pending_x = _to_f32(val)
                        have_pending_x = True
                    elif code == 20:
                        var py = _to_f32(val)
                        if have_pending_x:
                            ent.points.append(Vec2(pending_x, py))
                            have_pending_x = False
                elif ent.kind == DXF_INSERT:
                    if code == 2:
                        ent.block_name = val
                    elif code == 10:
                        ent.x0 = _to_f32(val)
                    elif code == 20:
                        ent.y0 = _to_f32(val)
                    elif code == 41:
                        ent.scale_x = _to_f32(val, Float32(1.0))
                    elif code == 42:
                        ent.scale_y = _to_f32(val, Float32(1.0))
                    elif code == 50:
                        ent.rotation_deg = _to_f32(val, Float32(0.0))
                elif ent.kind == DXF_ELLIPSE:
                    if code == 10:
                        ent.x0 = _to_f32(val)
                    elif code == 20:
                        ent.y0 = _to_f32(val)
                    elif code == 11:
                        ent.x1 = _to_f32(val)
                    elif code == 21:
                        ent.y1 = _to_f32(val)
                    elif code == 40:
                        ent.ratio = max(Float32(1e-4), _to_f32(val, Float32(1.0)))
                    elif code == 41:
                        ent.start_deg = _to_f32(val, Float32(0.0))
                    elif code == 42:
                        ent.end_deg = _to_f32(val, _TAU)
                elif ent.kind == DXF_DIMENSION:
                    if code == 10 or code == 13:
                        ent.x0 = _to_f32(val)
                    elif code == 20 or code == 23:
                        ent.y0 = _to_f32(val)
                    elif code == 14 or code == 11:
                        ent.x1 = _to_f32(val)
                    elif code == 24 or code == 21:
                        ent.y1 = _to_f32(val)
                    elif code == 1:
                        ent.text = val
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
                        if ent.kind == DXF_TEXT:
                            ent.rotation_deg = _to_f32(val)
                        else:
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


def _export_dxf_entity(e: DxfEntity) -> String:
    var out = String("")
    if e.kind == DXF_LINE:
        out += _pair(0, "LINE") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        out += _pair(10, String(Float64(e.x0))) + _pair(20, String(Float64(e.y0)))
        out += _pair(11, String(Float64(e.x1))) + _pair(21, String(Float64(e.y1)))
    elif e.kind == DXF_CIRCLE:
        out += _pair(0, "CIRCLE") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        out += _pair(10, String(Float64(e.x0))) + _pair(20, String(Float64(e.y0))) + _pair(40, String(Float64(e.radius)))
    elif e.kind == DXF_ARC:
        out += _pair(0, "ARC") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        out += _pair(10, String(Float64(e.x0))) + _pair(20, String(Float64(e.y0))) + _pair(40, String(Float64(e.radius)))
        out += _pair(50, String(Float64(e.start_deg))) + _pair(51, String(Float64(e.end_deg)))
    elif e.kind == DXF_ELLIPSE:
        out += _pair(0, "ELLIPSE") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        out += _pair(10, String(Float64(e.x0))) + _pair(20, String(Float64(e.y0)))
        out += _pair(11, String(Float64(e.x1))) + _pair(21, String(Float64(e.y1)))
        out += _pair(40, String(Float64(e.ratio)))
        out += _pair(41, String(Float64(e.start_deg))) + _pair(42, String(Float64(e.end_deg)))
    elif e.kind == DXF_SPLINE:
        out += _pair(0, "SPLINE") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        var deg = max(1, e.spline_degree)
        out += _pair(70, "1" if e.closed else "0")
        out += _pair(71, String(deg))
        if len(e.knots) > 0:
            out += _pair(72, String(len(e.knots)))
        out += _pair(73, String(len(e.points)))
        for ki in range(len(e.knots)):
            out += _pair(40, String(Float64(e.knots[ki])))
        for pi in range(len(e.points)):
            out += _pair(10, String(Float64(e.points[pi].x))) + _pair(20, String(Float64(e.points[pi].y)))
            if pi < len(e.weights):
                out += _pair(41, String(Float64(e.weights[pi])))
    elif e.kind == DXF_DIMENSION:
        out += _pair(0, "DIMENSION") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        out += _pair(10, String(Float64(e.x0))) + _pair(20, String(Float64(e.y0)))
        out += _pair(14, String(Float64(e.x1))) + _pair(24, String(Float64(e.y1)))
        if e.text.byte_length() > 0:
            out += _pair(1, e.text)
    elif e.kind == DXF_INSERT:
        out += _pair(0, "INSERT") + _pair(8, e.layer)
        out += _pair(2, e.block_name)
        out += _pair(10, String(Float64(e.x0))) + _pair(20, String(Float64(e.y0)))
        out += _pair(41, String(Float64(e.scale_x))) + _pair(42, String(Float64(e.scale_y)))
        out += _pair(50, String(Float64(e.rotation_deg)))
    elif e.kind == DXF_LWPOLYLINE:
        out += _pair(0, "LWPOLYLINE") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        out += _pair(90, String(len(e.points))) + _pair(70, "1" if e.closed else "0")
        for pi in range(len(e.points)):
            out += _pair(10, String(Float64(e.points[pi].x))) + _pair(20, String(Float64(e.points[pi].y)))
            if pi < len(e.bulges) and abs(e.bulges[pi]) > Float32(1e-6):
                out += _pair(42, String(Float64(e.bulges[pi])))
    else:
        out += _pair(0, "TEXT") + _pair(8, e.layer)
        if e.aci_color > 0:
            out += _pair(62, String(e.aci_color))
        out += _pair(10, String(Float64(e.x0))) + _pair(20, String(Float64(e.y0)))
        out += _pair(40, String(Float64(e.text_height)))
        if abs(e.rotation_deg) > Float32(1e-5):
            out += _pair(50, String(Float64(e.rotation_deg)))
        out += _pair(1, e.text)
    return out^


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
        out += _pair(6, "DASHED" if ly.name == "HIDDEN" else "CONTINUOUS")
    out += _pair(0, "ENDTAB")
    out += _pair(0, "ENDSEC")

    if len(doc.blocks) > 0:
        out += _pair(0, "SECTION")
        out += _pair(2, "BLOCKS")
        for bi in range(len(doc.blocks)):
            ref blk = doc.blocks[bi]
            out += _pair(0, "BLOCK")
            out += _pair(8, "0")
            out += _pair(2, blk.name)
            out += _pair(70, "0")
            out += _pair(10, String(Float64(blk.base_x)))
            out += _pair(20, String(Float64(blk.base_y)))
            for ei in range(len(blk.entities)):
                out += _export_dxf_entity(blk.entities[ei])
            out += _pair(0, "ENDBLK")
        out += _pair(0, "ENDSEC")

    out += _pair(0, "SECTION")
    out += _pair(2, "ENTITIES")
    for i in range(len(doc.entities)):
        out += _export_dxf_entity(doc.entities[i])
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


def _xform_pt_2d(
    p: Vec2, bx: Float32, by: Float32, sx: Float32, sy: Float32, c: Float32, s: Float32, tx: Float32, ty: Float32
) -> Vec2:
    var lx = (p.x - bx) * sx
    var ly = (p.y - by) * sy
    return Vec2(lx * c - ly * s + tx, lx * s + ly * c + ty)


def _xform_vec_2d(v: Vec2, sx: Float32, sy: Float32, c: Float32, s: Float32) -> Vec2:
    var lx = v.x * sx
    var ly = v.y * sy
    return Vec2(lx * c - ly * s, lx * s + ly * c)


def _transform_dxf_entity(
    src: DxfEntity,
    bx: Float32,
    by: Float32,
    sx: Float32,
    sy: Float32,
    ca: Float32,
    sa: Float32,
    tx: Float32,
    ty: Float32,
    rot_deg: Float32,
    parent_layer: String,
) -> DxfEntity:
    var inst = src.copy()
    if inst.layer == "0" and parent_layer.byte_length() > 0:
        inst.layer = parent_layer
    var reflected = (sx * sy) < Float32(0.0)
    if inst.kind == DXF_LINE or inst.kind == DXF_DIMENSION:
        var p0 = _xform_pt_2d(Vec2(inst.x0, inst.y0), bx, by, sx, sy, ca, sa, tx, ty)
        var p1 = _xform_pt_2d(Vec2(inst.x1, inst.y1), bx, by, sx, sy, ca, sa, tx, ty)
        inst.x0 = p0.x; inst.y0 = p0.y; inst.x1 = p1.x; inst.y1 = p1.y
    elif inst.kind == DXF_CIRCLE or inst.kind == DXF_ARC:
        var p0 = _xform_pt_2d(Vec2(inst.x0, inst.y0), bx, by, sx, sy, ca, sa, tx, ty)
        inst.x0 = p0.x; inst.y0 = p0.y
        var asx = abs(sx)
        var asy = abs(sy)
        if abs(asx - asy) > Float32(1e-4) and max(asx, asy) > Float32(1e-6):
            # Non-uniform scaling distorts circles/arcs into true ellipses -> promote to DXF_ELLIPSE
            var was_arc = inst.kind == DXF_ARC
            var orig_r = inst.radius
            var vx = _xform_vec_2d(Vec2(orig_r, Float32(0.0)), sx, sy, ca, sa)
            var vy = _xform_vec_2d(Vec2(Float32(0.0), orig_r), sx, sy, ca, sa)
            inst.kind = DXF_ELLIPSE
            inst.radius = Float32(0.0)
            var t0 = Float32(0.0)
            var t1 = _TAU
            if asx >= asy:
                inst.x1 = vx.x; inst.y1 = vx.y
                inst.ratio = max(Float32(1e-4), asy / asx)
                if was_arc:
                    var r0 = inst.start_deg * _DEG2RAD
                    var r1 = inst.end_deg * _DEG2RAD
                    while r1 <= r0:
                        r1 += _TAU
                    if reflected:
                        t0 = _TAU - r1
                        t1 = _TAU - r0
                    else:
                        t0 = r0
                        t1 = r1
            else:
                inst.x1 = vy.x; inst.y1 = vy.y
                inst.ratio = max(Float32(1e-4), asx / asy)
                if was_arc:
                    var r0 = inst.start_deg * _DEG2RAD
                    var r1 = inst.end_deg * _DEG2RAD
                    while r1 <= r0:
                        r1 += _TAU
                    var half_pi = _PI * Float32(0.5)
                    if reflected:
                        t0 = half_pi - r1
                        t1 = half_pi - r0
                    else:
                        t0 = r0 - half_pi
                        t1 = r1 - half_pi
            if was_arc:
                while t0 < Float32(0.0):
                    t0 += _TAU
                    t1 += _TAU
                while t0 >= _TAU:
                    t0 -= _TAU
                    t1 -= _TAU
            inst.start_deg = t0
            inst.end_deg = t1
        else:
            inst.radius *= max(asx, asy)
            if inst.kind == DXF_ARC:
                var r0 = inst.start_deg * _DEG2RAD
                var r1 = inst.end_deg * _DEG2RAD
                var d0 = _xform_vec_2d(Vec2(cos(r0), sin(r0)), sx, sy, ca, sa)
                var d1 = _xform_vec_2d(Vec2(cos(r1), sin(r1)), sx, sy, ca, sa)
                var na0 = atan2(d0.y, d0.x) / _DEG2RAD
                var na1 = atan2(d1.y, d1.x) / _DEG2RAD
                if reflected:
                    inst.start_deg = na1
                    inst.end_deg = na0
                else:
                    inst.start_deg = na0
                    inst.end_deg = na1
    elif inst.kind == DXF_ELLIPSE:
        var c_pt = _xform_pt_2d(Vec2(inst.x0, inst.y0), bx, by, sx, sy, ca, sa, tx, ty)
        var maj = Vec2(inst.x1, inst.y1)
        var min_v = Vec2(-maj.y * inst.ratio, maj.x * inst.ratio)
        var t_maj = _xform_vec_2d(maj, sx, sy, ca, sa)
        var t_min = _xform_vec_2d(min_v, sx, sy, ca, sa)
        var len_maj = sqrt(t_maj.x * t_maj.x + t_maj.y * t_maj.y)
        var len_min = sqrt(t_min.x * t_min.x + t_min.y * t_min.y)
        inst.x0 = c_pt.x; inst.y0 = c_pt.y
        if len_min > len_maj and len_min > Float32(1e-5):
            inst.x1 = t_min.x; inst.y1 = t_min.y
            inst.ratio = max(Float32(1e-4), len_maj / len_min)
        else:
            inst.x1 = t_maj.x; inst.y1 = t_maj.y
            inst.ratio = max(Float32(1e-4), len_min / max(Float32(1e-5), len_maj))
        if reflected:
            var s0 = inst.start_deg
            inst.start_deg = _TAU - inst.end_deg
            inst.end_deg = _TAU - s0
    elif inst.kind == DXF_TEXT:
        var p0 = _xform_pt_2d(Vec2(inst.x0, inst.y0), bx, by, sx, sy, ca, sa, tx, ty)
        inst.x0 = p0.x; inst.y0 = p0.y
        inst.text_height *= max(abs(sx), abs(sy))
        inst.rotation_deg = (-inst.rotation_deg if reflected else inst.rotation_deg) + rot_deg
    elif inst.kind == DXF_LWPOLYLINE or inst.kind == DXF_SPLINE:
        for pi in range(len(inst.points)):
            inst.points[pi] = _xform_pt_2d(inst.points[pi], bx, by, sx, sy, ca, sa, tx, ty)
        if inst.kind == DXF_LWPOLYLINE and reflected:
            for bi in range(len(inst.bulges)):
                inst.bulges[bi] = -inst.bulges[bi]
    return inst^


struct _InsertFrame(Copyable, Movable):
    var bx: Float32
    var by: Float32
    var sx: Float32
    var sy: Float32
    var ca: Float32
    var sa: Float32
    var tx: Float32
    var ty: Float32
    var rot_deg: Float32
    var layer: String

    def __init__(
        out self,
        bx: Float32,
        by: Float32,
        sx: Float32,
        sy: Float32,
        ca: Float32,
        sa: Float32,
        tx: Float32,
        ty: Float32,
        rot_deg: Float32,
        layer: String,
    ):
        self.bx = bx; self.by = by
        self.sx = sx; self.sy = sy
        self.ca = ca; self.sa = sa
        self.tx = tx; self.ty = ty
        self.rot_deg = rot_deg
        self.layer = layer


def expand_dxf_inserts(doc: DxfDocument, max_depth: Int = 8) -> List[DxfEntity]:
    """Recursively (stack-iteratively) flatten nested `INSERT` block references into
    reflection-aware transformed concrete entities."""
    var out = List[DxfEntity]()
    var stack_ents = List[List[DxfEntity]]()
    var stack_idx = List[Int]()
    var stack_xform = List[_InsertFrame]()
    stack_ents.append(doc.entities.copy())
    stack_idx.append(0)

    while len(stack_ents) > 0:
        var top = len(stack_ents) - 1
        var ei = stack_idx[top]
        if ei >= len(stack_ents[top]):
            _ = stack_ents.pop()
            _ = stack_idx.pop()
            if len(stack_xform) > 0:
                _ = stack_xform.pop()
            continue
        stack_idx[top] = ei + 1
        var e = stack_ents[top][ei].copy()
        if e.kind == DXF_INSERT:
            if len(stack_xform) >= max_depth:
                continue
            var b_idx = -1
            for bi in range(len(doc.blocks)):
                if doc.blocks[bi].name == e.block_name:
                    b_idx = bi
                    break
            if b_idx < 0:
                continue
            ref blk = doc.blocks[b_idx]
            var ang = e.rotation_deg * _DEG2RAD
            stack_xform.append(
                _InsertFrame(
                    blk.base_x, blk.base_y,
                    e.scale_x, e.scale_y,
                    cos(ang), sin(ang),
                    e.x0, e.y0, e.rotation_deg, e.layer,
                )
            )
            stack_ents.append(blk.entities.copy())
            stack_idx.append(0)
        else:
            var cur = e^
            var xf_n = len(stack_xform)
            for k in range(xf_n - 1, -1, -1):
                ref xf = stack_xform[k]
                cur = _transform_dxf_entity(
                    cur, xf.bx, xf.by, xf.sx, xf.sy, xf.ca, xf.sa, xf.tx, xf.ty, xf.rot_deg, xf.layer
                )
            out.append(cur^)
    return out^


def tessellate_dxf_ellipse(e: DxfEntity, segs: Int = 24) -> List[Vec2]:
    """Tessellate a `DXF_ELLIPSE` into 2D points."""
    var pts = List[Vec2]()
    var n = max(8, segs)
    var maj = Vec2(e.x1, e.y1)
    var min_v = Vec2(-maj.y * e.ratio, maj.x * e.ratio)
    var t0 = e.start_deg
    var t1 = e.end_deg if e.end_deg > t0 + Float32(1e-4) else (t0 + _TAU)
    var is_full = abs((t1 - t0) - _TAU) < Float32(1e-2)
    var cnt = n if is_full else (n + 1)
    for k in range(cnt):
        var t = t0 + (t1 - t0) * (Float32(k) / Float32(n))
        var c = cos(t); var s = sin(t)
        pts.append(Vec2(e.x0 + maj.x * c + min_v.x * s, e.y0 + maj.y * c + min_v.y * s))
    return pts^


def _bspline_basis(i: Int, p: Int, u: Float64, knots: List[Float64]) -> Float64:
    """Iterative Cox-de Boor B-spline basis N_{i,p}(u) evaluation."""
    if p == 0:
        var k0 = knots[i]
        var k1 = knots[i + 1]
        if (u >= k0 and u < k1) or (u == knots[len(knots) - 1] and u >= k0 and u <= k1 and k0 < k1):
            return 1.0
        return 0.0
    var n = List[Float64](length=p + 1, fill=0.0)
    var u_max = knots[len(knots) - 1]
    for j in range(p + 1):
        var k0 = knots[i + j]
        var k1 = knots[i + j + 1]
        if (u >= k0 and u < k1) or (abs(u - u_max) <= 1.0e-12 and u >= k0 and u <= k1 and k0 < k1):
            n[j] = 1.0
    for d in range(1, p + 1):
        for j in range(p + 1 - d):
            var denom1 = knots[i + j + d] - knots[i + j]
            var denom2 = knots[i + j + d + 1] - knots[i + j + 1]
            var left = ((u - knots[i + j]) / denom1) * n[j] if abs(denom1) > 1.0e-12 else 0.0
            var right = ((knots[i + j + d + 1] - u) / denom2) * n[j + 1] if abs(denom2) > 1.0e-12 else 0.0
            n[j] = left + right
    return n[0]


def tessellate_dxf_spline(e: DxfEntity, samples_per_seg: Int = 8) -> List[Vec2]:
    """Evaluate a `DXF_SPLINE` via exact Cox-de Boor NURBS / B-spline basis (knots, weights, degree)."""
    var n_orig = len(e.points)
    if n_orig < 2:
        return e.points.copy()
    var deg = max(1, min(e.spline_degree if e.spline_degree > 0 else 3, n_orig - 1))
    var ctrl = List[Vec2]()
    var wts = List[Float64]()
    for i in range(n_orig):
        ctrl.append(e.points[i])
        var w = Float64(e.weights[i]) if i < len(e.weights) and e.weights[i] > Float32(1e-6) else 1.0
        wts.append(w)
    var use_given_knots = len(e.knots) == n_orig + deg + 1
    if e.closed and not use_given_knots:
        for i in range(deg):
            ctrl.append(e.points[i % n_orig])
            var w = Float64(e.weights[i % n_orig]) if (i % n_orig) < len(e.weights) and e.weights[i % n_orig] > Float32(1e-6) else 1.0
            wts.append(w)
    var n = len(ctrl)
    var knots = List[Float64]()
    if use_given_knots:
        for i in range(len(e.knots)):
            knots.append(Float64(e.knots[i]))
    elif e.closed:
        var m = n + deg + 1
        for i in range(m):
            knots.append(Float64(i))
    else:
        # Clamped uniform knot vector of length n + deg + 1
        var n_internal = n - deg - 1
        for _ in range(deg + 1):
            knots.append(0.0)
        for i in range(1, n_internal + 1):
            knots.append(Float64(i) / Float64(n_internal + 1))
        for _ in range(deg + 1):
            knots.append(1.0)

    var u0 = knots[deg]
    var u1 = knots[n]
    if u1 <= u0 + 1.0e-12:
        return e.points.copy()
    var n_spans = max(1, n - deg)
    var total_steps = max(4, n_spans * max(2, samples_per_seg))
    var out = List[Vec2](capacity=total_steps + 1)
    var end_cnt = total_steps if e.closed else (total_steps + 1)
    for step in range(end_cnt):
        var t = Float64(step) / Float64(total_steps)
        var u = u0 + (u1 - u0) * t
        if step == total_steps:
            u = u1
        var sx = 0.0
        var sy = 0.0
        var sw = 0.0
        for i in range(n):
            var bi = _bspline_basis(i, deg, u, knots)
            if bi > 0.0:
                var wb = bi * wts[i]
                sx += Float64(ctrl[i].x) * wb
                sy += Float64(ctrl[i].y) * wb
                sw += wb
        if sw > 1.0e-12:
            out.append(Vec2(Float32(sx / sw), Float32(sy / sw)))
        else:
            out.append(ctrl[min(n - 1, (step * n) // max(1, total_steps))])
    return out^


def chain_open_contours(
    entities: List[DxfEntity], tol: Float32 = Float32(1.0e-2), arc_segs: Int = 8
) -> List[Wire2D]:
    """Stitch open `LINE` + `ARC` entities by endpoint tolerance into closed `Wire2D` contours."""
    var chains = List[List[Vec2]]()
    for i in range(len(entities)):
        ref e = entities[i]
        if e.kind == DXF_LINE:
            var seg = List[Vec2](capacity=2)
            seg.append(Vec2(e.x0, e.y0))
            seg.append(Vec2(e.x1, e.y1))
            chains.append(seg^)
        elif e.kind == DXF_ARC and e.radius > Float32(1e-4):
            var a0 = e.start_deg * _DEG2RAD
            var a1 = e.end_deg * _DEG2RAD
            while a1 <= a0:
                a1 += _TAU
            var n = max(3, arc_segs)
            var seg = List[Vec2](capacity=n + 1)
            for k in range(n + 1):
                var ang = a0 + (a1 - a0) * (Float32(k) / Float32(n))
                seg.append(Vec2(e.x0 + cos(ang) * e.radius, e.y0 + sin(ang) * e.radius))
            chains.append(seg^)

    var used = List[Bool](length=len(chains), fill=False)
    var closed_wires = List[Wire2D]()
    var tol2 = tol * tol

    for s_idx in range(len(chains)):
        if used[s_idx]:
            continue
        used[s_idx] = True
        var poly = chains[s_idx].copy()
        var progress = True
        while progress:
            progress = False
            var tail = poly[len(poly) - 1]
            var head = poly[0]
            if len(poly) >= 3 and (tail - head).length_squared() <= tol2:
                break
            for c_idx in range(len(chains)):
                if used[c_idx]:
                    continue
                ref cand = chains[c_idx]
                var c0 = cand[0]
                var c1 = cand[len(cand) - 1]
                if (c0 - tail).length_squared() <= tol2:
                    for k in range(1, len(cand)):
                        poly.append(cand[k])
                    used[c_idx] = True
                    progress = True
                    break
                elif (c1 - tail).length_squared() <= tol2:
                    var k = len(cand) - 2
                    while k >= 0:
                        poly.append(cand[k])
                        k -= 1
                    used[c_idx] = True
                    progress = True
                    break
        if len(poly) >= 4 and (poly[len(poly) - 1] - poly[0]).length_squared() <= tol2:
            var w = Wire2D()
            for k in range(len(poly) - 1):
                w.points.append(poly[k])
            if len(w.points) >= 3:
                w.ensure_ccw()
                closed_wires.append(w^)
    return closed_wires^


def dxf_to_brep_solids(
    doc: DxfDocument,
    extrude_height: Float32 = Float32(10.0),
    layer_filter: String = "",
    scale_to_m: Float32 = Float32(0.001),
) -> List[BRepSolid]:
    """Extrudes closed DXF polylines, circles, ellipses, splines, INSERT blocks & chained LINE+ARC contours."""
    var wires = List[Wire2D]()
    var areas = List[Float32]()
    var sc = Float32(1.0)
    if doc.units == "mm":
        sc = scale_to_m
    elif doc.units == "cm":
        sc = Float32(0.01)

    var flat = expand_dxf_inserts(doc)
    var filtered = List[DxfEntity]()
    for i in range(len(flat)):
        if layer_filter.byte_length() > 0 and flat[i].layer != layer_filter:
            continue
        filtered.append(flat[i].copy())

    for i in range(len(filtered)):
        ref e = filtered[i]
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
        elif e.kind == DXF_ELLIPSE:
            var pts = tessellate_dxf_ellipse(e, 24)
            if len(pts) >= 3:
                var w = Wire2D()
                for pi in range(len(pts)):
                    w.points.append(Vec2(pts[pi].x * sc, pts[pi].y * sc))
                w.ensure_ccw()
                var a = abs(w.signed_area())
                if a > Float32(1e-8):
                    wires.append(w^)
                    areas.append(a)
        elif e.kind == DXF_SPLINE and e.closed and len(e.points) >= 3:
            var pts = tessellate_dxf_spline(e, 6)
            if len(pts) >= 3:
                var w = Wire2D()
                for pi in range(len(pts)):
                    w.points.append(Vec2(pts[pi].x * sc, pts[pi].y * sc))
                w.ensure_ccw()
                var a = abs(w.signed_area())
                if a > Float32(1e-8):
                    wires.append(w^)
                    areas.append(a)

    # Also stitch open LINE + ARC segments into closed contours automatically!
    var chained = chain_open_contours(filtered, Float32(1.0e-2), 8)
    for ci in range(len(chained)):
        var w = Wire2D()
        for pi in range(len(chained[ci].points)):
            w.points.append(Vec2(chained[ci].points[pi].x * sc, chained[ci].points[pi].y * sc))
        w.ensure_ccw()
        var a = abs(w.signed_area())
        if a > Float32(1e-8):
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
