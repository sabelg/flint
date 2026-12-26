"""SVG 2D Sketch Importer & Pure-Mojo Vector PDF 1.4 Engineering Drawing Pack (`flint.procedural.drawing_pdf`).

100% Pure Mojo 1.3 zero-dependency 2D/3D CAD exchange & technical drawing engine:
  1. `.svg` 2D Sketch Importer & Watertight Extruder (`svg_import_sketch_v6`, `svg_extrude_solid_v6`):
     - Parses `<path d="...">` (`M/m`, `L/l`, `H/h`, `V/v`, `C/c` cubic Bezier, `Q/q` quadratic Bezier,
       `Z/z` multi-subpath outer + holes), `<rect>`, `<circle>`, and `<polygon>`.
     - Classifies closed 2D loops into outer boundaries (CCW) vs inner holes (CW) by signed area
       and exact point-in-polygon nesting depth.
     - Extrudes islands + `FACE_BOUND` inner holes into a verified watertight `TrimmedBRepSolid`
       audited with `tessellate_trimmed_brep_watertight` (`open_edges == 0, non_manifold == 0`).
  2. Pure-Mojo Vector PDF 1.4 Engineering Drawing Pack (`export_drawing_pdf_v6`):
     - Emits a 100% spec-compliant PDF 1.4 A3 landscape sheet (`/MediaBox [0 0 1190 842]`) with
       `/Type /Catalog`, `/Pages`, Type1 `/Helvetica` & `/Helvetica-Bold` fonts, exact vector lines
       (`m l S`), exact cubic Bezier curves (`c`), dashed hidden lines (`[4 3] 0 d`), exact 20-byte
       `xref` entries (`0000000000 00000 n \\n`), `trailer`, `startxref`, and `%%EOF`.
     - Projects 3 orthographic views (Front, Top, Right) + 1 Isometric view via
       `compute_curved_hlr_v6` + `hlr_curved_export_svg_bezier`.
     - Automatically detects cylindrical bores (`SURFACE_CYLINDER`) to populate a bordered
       `HOLE TABLE` `(ID, X_mm, Y_mm, Dia_mm, Depth_mm)`.
     - Renders an ISO Third-Angle Title Block with Part Title, Part Number, Units `MM`,
       BBox `(W x H x D mm)`, Volume (`cm^3`), and vector Third-Angle Projection symbol.
"""

from std.collections import List
from std.math import abs, cos, floor, isfinite, max, min, round, sin, sqrt

from flint.core.math import Vec3
from flint.procedural.brep import SURFACE_CYLINDER, SURFACE_PLANE, Vec3d
from flint.procedural.brep_boolean_v6 import (
    TrimmedBRepSolid,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.geom_kernel import (
    GEOM_TAU,
    AnalyticSurf3D,
    CoEdge,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    PCurve2D,
    TrimmedFace,
    UVLoop,
    Vec2d,
    vec3d_normalize,
)
from flint.procedural.hlr_shapefix import (
    compute_curved_hlr_v6,
    hlr_curved_export_svg_bezier,
)


# ============================================================================
# 1. String, Formatting & Low-Level ASCII Byte Parsing Helpers
# ============================================================================


@always_inline
def _is_ws(b: Int) -> Bool:
    return b == 32 or b == 9 or b == 10 or b == 13


@always_inline
def _is_digit(b: Int) -> Bool:
    return b >= 48 and b <= 57


@always_inline
def _is_alpha(b: Int) -> Bool:
    return (b >= 65 and b <= 90) or (b >= 97 and b <= 122)


@always_inline
def _to_lower(b: Int) -> Int:
    if b >= 65 and b <= 90:
        return b + 32
    return b


def _slice_ascii(bs: Span[UInt8, _], start: Int, end: Int) -> String:
    var res = String("")
    var a = max(0, start)
    var b = min(len(bs), end)
    for i in range(a, b):
        res += chr(Int(bs[i]))
    return res^


def _fmt_int_padded(val: Int, width: Int) -> String:
    var s = String(val)
    var pad = width - s.byte_length()
    var prefix = String("")
    for _ in range(max(0, pad)):
        prefix += "0"
    return prefix + s


def _fmt_f64_fixed(val: Float64, decimals: Int) -> String:
    """Format finite Float64 in fixed-point decimal notation (no scientific notation, PDF-safe)."""
    var v = val if isfinite(val) else 0.0
    var neg = v < 0.0
    var av = -v if neg else v

    var mult = 1.0
    for _ in range(decimals):
        mult *= 10.0

    var scaled = Int(round(av * mult))
    if scaled == 0:
        neg = False

    var int_mult = 1
    for _ in range(decimals):
        int_mult *= 10

    var whole = scaled // int_mult
    var frac = scaled - whole * int_mult
    var res = String("-") if neg else String("")
    res += String(whole)
    if decimals > 0:
        res += "."
        res += _fmt_int_padded(frac, decimals)
    return res^


def _pdf_escape(s: String) -> String:
    """Escape `(`, `)`, and `\\` inside a PDF literal string."""
    var bs = s.as_bytes()
    var res = String("")
    for i in range(len(bs)):
        var c = Int(bs[i])
        if c == 40 or c == 41 or c == 92:
            res += "\\"
            res += chr(c)
        elif c >= 32 and c <= 126:
            res += chr(c)
        else:
            res += " "
    return res^


def _string_to_bytes(s: String) -> List[UInt8]:
    var bs = s.as_bytes()
    var res = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        res.append(bs[i])
    return res^


def _skip_svg_sep(bs: Span[UInt8, _], start: Int, end: Int) -> Int:
    var i = start
    while i < end:
        var c = Int(bs[i])
        if _is_ws(c) or c == 44:  # whitespace or ','
            i += 1
        else:
            break
    return i


def _parse_svg_number(
    bs: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Bool, Float64, Int]:
    """Parse one SVG float number starting at `start` (handling implicit `-`, `.5`, exponents)."""
    var i = _skip_svg_sep(bs, start, end)
    if i >= end:
        return (False, 0.0, i)

    var sign = 1.0
    var c0 = Int(bs[i])
    if c0 == 45:  # '-'
        sign = -1.0
        i += 1
    elif c0 == 43:  # '+'
        i += 1

    var has_digits = False
    var int_part = 0.0
    while i < end and _is_digit(Int(bs[i])):
        has_digits = True
        int_part = int_part * 10.0 + Float64(Int(bs[i]) - 48)
        i += 1

    var frac_part = 0.0
    var frac_scale = 0.1
    if i < end and Int(bs[i]) == 46:  # '.'
        i += 1
        while i < end and _is_digit(Int(bs[i])):
            has_digits = True
            frac_part += Float64(Int(bs[i]) - 48) * frac_scale
            frac_scale *= 0.1
            i += 1

    if not has_digits:
        return (False, 0.0, start)

    var val = sign * (int_part + frac_part)

    # Optional exponent e/E
    if i < end and (Int(bs[i]) == 101 or Int(bs[i]) == 69):
        var saved = i
        i += 1
        var exp_sign = 1
        if i < end and Int(bs[i]) == 45:
            exp_sign = -1
            i += 1
        elif i < end and Int(bs[i]) == 43:
            i += 1
        var exp_val = 0
        var has_exp = False
        while i < end and _is_digit(Int(bs[i])):
            has_exp = True
            exp_val = exp_val * 10 + (Int(bs[i]) - 48)
            i += 1
        if has_exp:
            var p = 1.0
            for _ in range(min(exp_val, 300)):
                p *= 10.0
            if exp_sign < 0:
                val /= p
            else:
                val *= p
        else:
            i = saved

    return (True, val, i)


def _extract_xml_attr(
    bs: Span[UInt8, _], tag_start: Int, tag_end: Int, attr_name: String
) -> Tuple[Bool, Int, Int]:
    """Locate `attr_name="..."` or `attr_name='...'` inside `[tag_start, tag_end)`."""
    var target = attr_name.as_bytes()
    var tlen = len(target)
    var i = tag_start
    while i < tag_end:
        # Skip until whitespace or attribute start
        while i < tag_end and not _is_ws(Int(bs[i])):
            i += 1
        while i < tag_end and _is_ws(Int(bs[i])):
            i += 1
        if i >= tag_end:
            break
        var name_start = i
        while i < tag_end:
            var c = Int(bs[i])
            if _is_ws(c) or c == 61 or c == 47 or c == 62:  # ws, '=', '/', '>'
                break
            i += 1
        var name_end = i
        while i < tag_end and _is_ws(Int(bs[i])):
            i += 1
        if i >= tag_end or Int(bs[i]) != 61:  # '='
            continue
        i += 1
        while i < tag_end and _is_ws(Int(bs[i])):
            i += 1
        if i >= tag_end:
            break
        var quote = Int(bs[i])
        if quote != 34 and quote != 39:  # '"' or "'"
            continue
        i += 1
        var val_start = i
        while i < tag_end and Int(bs[i]) != quote:
            i += 1
        var val_end = i
        if i < tag_end:
            i += 1

        if name_end - name_start == tlen:
            var matched = True
            for k in range(tlen):
                if _to_lower(Int(bs[name_start + k])) != _to_lower(
                    Int(target[k])
                ):
                    matched = False
                    break
            if matched:
                return (True, val_start, val_end)
    return (False, 0, 0)


def _extract_attr_f64(
    bs: Span[UInt8, _],
    tag_start: Int,
    tag_end: Int,
    attr_name: String,
    default_val: Float64,
) -> Float64:
    var found = _extract_xml_attr(bs, tag_start, tag_end, attr_name)
    if not found[0]:
        return default_val
    var parsed = _parse_svg_number(bs, found[1], found[2])
    if not parsed[0]:
        return default_val
    return parsed[1]


# ============================================================================
# 2. SVG 2D Sketch Importer (`svg_import_sketch_v6`, `svg_extrude_solid_v6`)
# ============================================================================


struct SvgIsland2D(Copyable, Movable):
    """One closed 2D outer boundary (CCW) paired with its enclosed inner hole loops (CW)."""

    var outer: List[Vec2d]
    var holes: List[List[Vec2d]]

    def __init__(out self):
        self.outer = List[Vec2d]()
        self.holes = List[List[Vec2d]]()

    def __init__(out self, *, copy: Self):
        self.outer = copy.outer.copy()
        self.holes = copy.holes.copy()


struct SvgSketch2D(Copyable, Movable):
    """Parsed and nested 2D SVG sketch loops."""

    var outer_loops: List[List[Vec2d]]
    var hole_loops: List[List[Vec2d]]
    var islands: List[SvgIsland2D]
    var outer_count: Int
    var hole_count: Int
    var total_area: Float64
    var ok: Bool

    def __init__(out self):
        self.outer_loops = List[List[Vec2d]]()
        self.hole_loops = List[List[Vec2d]]()
        self.islands = List[SvgIsland2D]()
        self.outer_count = 0
        self.hole_count = 0
        self.total_area = 0.0
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.outer_loops = copy.outer_loops.copy()
        self.hole_loops = copy.hole_loops.copy()
        self.islands = copy.islands.copy()
        self.outer_count = copy.outer_count
        self.hole_count = copy.hole_count
        self.total_area = copy.total_area
        self.ok = copy.ok


struct SvgExtrudeResult(Copyable, Movable):
    """Watertight extruded 3D `TrimmedBRepSolid` generated from a 2D SVG sketch."""

    var solid: TrimmedBRepSolid
    var outer_loops: Int
    var hole_loops: Int
    var open_edges: Int
    var non_manifold: Int
    var volume: Float64
    var expected_volume: Float64
    var ok: Bool

    def __init__(out self):
        self.solid = TrimmedBRepSolid()
        self.outer_loops = 0
        self.hole_loops = 0
        self.open_edges = 0
        self.non_manifold = 0
        self.volume = 0.0
        self.expected_volume = 0.0
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.solid = copy.solid.copy()
        self.outer_loops = copy.outer_loops
        self.hole_loops = copy.hole_loops
        self.open_edges = copy.open_edges
        self.non_manifold = copy.non_manifold
        self.volume = copy.volume
        self.expected_volume = copy.expected_volume
        self.ok = copy.ok


def _poly_signed_area_2d(pts: List[Vec2d]) -> Float64:
    var n = len(pts)
    if n < 3:
        return 0.0
    var s = 0.0
    for i in range(n):
        var j = (i + 1) % n
        s += pts[i].u * pts[j].v - pts[j].u * pts[i].v
    return 0.5 * s


def _reverse_loop_2d(pts: List[Vec2d]) -> List[Vec2d]:
    var n = len(pts)
    var res = List[Vec2d](capacity=n)
    var i = n - 1
    while i >= 0:
        res.append(pts[i])
        i -= 1
    return res^


def _clean_loop_2d(raw: List[Vec2d], tol: Float64 = 1.0e-7) -> List[Vec2d]:
    var out_pts = List[Vec2d](capacity=len(raw))
    var tol2 = tol * tol
    for i in range(len(raw)):
        var p = raw[i]
        if len(out_pts) == 0:
            out_pts.append(p)
        else:
            var prev = out_pts[len(out_pts) - 1]
            if (p - prev).length_sq() > tol2:
                out_pts.append(p)
    while (
        len(out_pts) > 1
        and (out_pts[len(out_pts) - 1] - out_pts[0]).length_sq() <= tol2
    ):
        _ = out_pts.pop()
    return out_pts^


def _point_in_poly_2d(pt: Vec2d, poly: List[Vec2d]) -> Bool:
    """Even-odd horizontal ray-casting test for 2D polygon containment."""
    var n = len(poly)
    if n < 3:
        return False
    var inside = False
    var j = n - 1
    for i in range(n):
        var yi = poly[i].v
        var yj = poly[j].v
        if (yi > pt.v) != (yj > pt.v):
            var xi = poly[i].u
            var xj = poly[j].u
            var x_int = xi + (pt.v - yi) * (xj - xi) / (yj - yi)
            if pt.u < x_int:
                inside = not inside
        j = i
    return inside


def _append_cubic_samples(
    mut pts: List[Vec2d],
    p0: Vec2d,
    p1: Vec2d,
    p2: Vec2d,
    p3: Vec2d,
    steps: Int,
):
    var n = max(2, steps)
    for s in range(1, n + 1):
        var t = Float64(s) / Float64(n)
        var omt = 1.0 - t
        var b0 = omt * omt * omt
        var b1 = 3.0 * omt * omt * t
        var b2 = 3.0 * omt * t * t
        var b3 = t * t * t
        pts.append(
            Vec2d(
                b0 * p0.u + b1 * p1.u + b2 * p2.u + b3 * p3.u,
                b0 * p0.v + b1 * p1.v + b2 * p2.v + b3 * p3.v,
            )
        )


def _append_quad_samples(
    mut pts: List[Vec2d],
    p0: Vec2d,
    p1: Vec2d,
    p2: Vec2d,
    steps: Int,
):
    var n = max(2, steps)
    for s in range(1, n + 1):
        var t = Float64(s) / Float64(n)
        var omt = 1.0 - t
        var b0 = omt * omt
        var b1 = 2.0 * omt * t
        var b2 = t * t
        pts.append(
            Vec2d(
                b0 * p0.u + b1 * p1.u + b2 * p2.u,
                b0 * p0.v + b1 * p1.v + b2 * p2.v,
            )
        )


def _parse_svg_path_d(
    bs: Span[UInt8, _],
    d_start: Int,
    d_end: Int,
    curve_steps: Int,
    mut raw_loops: List[List[Vec2d]],
):
    """Parse SVG `<path d="...">` supporting M/m, L/l, H/h, V/v, C/c, Q/q, Z/z (multi-subpath)."""
    var cur_pts = List[Vec2d]()
    var cur = Vec2d(0.0, 0.0)
    var sub_start = Vec2d(0.0, 0.0)
    var cmd = 0
    var i = d_start

    while i < d_end:
        i = _skip_svg_sep(bs, i, d_end)
        if i >= d_end:
            break

        var c = Int(bs[i])
        if _is_alpha(c):
            cmd = c
            i += 1
            if cmd == 90 or cmd == 122:  # 'Z' or 'z'
                if len(cur_pts) >= 3:
                    raw_loops.append(cur_pts.copy())
                cur_pts = List[Vec2d]()
                cur = sub_start
                cmd = 0
                continue

        if cmd == 0:
            break

        if cmd == 77 or cmd == 109:  # 'M' or 'm'
            var rx = _parse_svg_number(bs, i, d_end)
            if not rx[0]:
                break
            var ry = _parse_svg_number(bs, rx[2], d_end)
            if not ry[0]:
                break
            i = ry[2]
            if len(cur_pts) >= 3:
                raw_loops.append(cur_pts.copy())
            cur_pts = List[Vec2d]()
            if cmd == 109:
                cur = Vec2d(cur.u + rx[1], cur.v + ry[1])
                cmd = 108  # subsequent pairs are implicit 'l'
            else:
                cur = Vec2d(rx[1], ry[1])
                cmd = 76  # subsequent pairs are implicit 'L'
            sub_start = cur
            cur_pts.append(cur)

        elif cmd == 76 or cmd == 108:  # 'L' or 'l'
            var rx = _parse_svg_number(bs, i, d_end)
            if not rx[0]:
                break
            var ry = _parse_svg_number(bs, rx[2], d_end)
            if not ry[0]:
                break
            i = ry[2]
            if cmd == 108:
                cur = Vec2d(cur.u + rx[1], cur.v + ry[1])
            else:
                cur = Vec2d(rx[1], ry[1])
            cur_pts.append(cur)

        elif cmd == 72 or cmd == 104:  # 'H' or 'h'
            var rx = _parse_svg_number(bs, i, d_end)
            if not rx[0]:
                break
            i = rx[2]
            if cmd == 104:
                cur = Vec2d(cur.u + rx[1], cur.v)
            else:
                cur = Vec2d(rx[1], cur.v)
            cur_pts.append(cur)

        elif cmd == 86 or cmd == 118:  # 'V' or 'v'
            var ry = _parse_svg_number(bs, i, d_end)
            if not ry[0]:
                break
            i = ry[2]
            if cmd == 118:
                cur = Vec2d(cur.u, cur.v + ry[1])
            else:
                cur = Vec2d(cur.u, ry[1])
            cur_pts.append(cur)

        elif cmd == 67 or cmd == 99:  # 'C' or 'c' (cubic Bezier)
            var r1 = _parse_svg_number(bs, i, d_end)
            if not r1[0]:
                break
            var r2 = _parse_svg_number(bs, r1[2], d_end)
            var r3 = _parse_svg_number(bs, r2[2], d_end)
            var r4 = _parse_svg_number(bs, r3[2], d_end)
            var r5 = _parse_svg_number(bs, r4[2], d_end)
            var r6 = _parse_svg_number(bs, r5[2], d_end)
            if not r6[0]:
                break
            i = r6[2]
            var p0 = cur
            var p1: Vec2d
            var p2: Vec2d
            var p3: Vec2d
            if cmd == 99:
                p1 = Vec2d(cur.u + r1[1], cur.v + r2[1])
                p2 = Vec2d(cur.u + r3[1], cur.v + r4[1])
                p3 = Vec2d(cur.u + r5[1], cur.v + r6[1])
            else:
                p1 = Vec2d(r1[1], r2[1])
                p2 = Vec2d(r3[1], r4[1])
                p3 = Vec2d(r5[1], r6[1])
            _append_cubic_samples(cur_pts, p0, p1, p2, p3, curve_steps)
            cur = p3

        elif cmd == 81 or cmd == 113:  # 'Q' or 'q' (quadratic Bezier)
            var r1 = _parse_svg_number(bs, i, d_end)
            if not r1[0]:
                break
            var r2 = _parse_svg_number(bs, r1[2], d_end)
            var r3 = _parse_svg_number(bs, r2[2], d_end)
            var r4 = _parse_svg_number(bs, r3[2], d_end)
            if not r4[0]:
                break
            i = r4[2]
            var p0 = cur
            var p1: Vec2d
            var p2: Vec2d
            if cmd == 113:
                p1 = Vec2d(cur.u + r1[1], cur.v + r2[1])
                p2 = Vec2d(cur.u + r3[1], cur.v + r4[1])
            else:
                p1 = Vec2d(r1[1], r2[1])
                p2 = Vec2d(r3[1], r4[1])
            _append_quad_samples(cur_pts, p0, p1, p2, curve_steps)
            cur = p2

        else:
            # Skip unsupported command token gracefully
            var skip = _parse_svg_number(bs, i, d_end)
            if skip[0]:
                i = skip[2]
            else:
                i += 1

    if len(cur_pts) >= 3:
        raw_loops.append(cur_pts.copy())


def _sample_rect_loop(
    x: Float64,
    y: Float64,
    w: Float64,
    h: Float64,
    rx_in: Float64,
    ry_in: Float64,
    curve_steps: Int,
) -> List[Vec2d]:
    var pts = List[Vec2d]()
    if w <= 0.0 or h <= 0.0:
        return pts^
    var rx = min(max(0.0, rx_in), 0.5 * w)
    var ry = min(max(0.0, ry_in), 0.5 * h)
    if rx > 0.0 and ry <= 0.0:
        ry = min(rx, 0.5 * h)
    elif ry > 0.0 and rx <= 0.0:
        rx = min(ry, 0.5 * w)

    if rx <= 1.0e-9 or ry <= 1.0e-9:
        pts.append(Vec2d(x, y))
        pts.append(Vec2d(x + w, y))
        pts.append(Vec2d(x + w, y + h))
        pts.append(Vec2d(x, y + h))
        return pts^

    var segs = max(4, curve_steps // 2)
    var half_pi = GEOM_TAU * 0.25
    # 4 quarter-ellipse corners in CCW order
    for s in range(segs + 1):
        var a = -half_pi + half_pi * Float64(s) / Float64(segs)
        pts.append(Vec2d(x + w - rx + rx * cos(a), y + ry + ry * sin(a)))
    for s in range(segs + 1):
        var a = half_pi * Float64(s) / Float64(segs)
        pts.append(Vec2d(x + w - rx + rx * cos(a), y + h - ry + ry * sin(a)))
    for s in range(segs + 1):
        var a = half_pi + half_pi * Float64(s) / Float64(segs)
        pts.append(Vec2d(x + rx + rx * cos(a), y + h - ry + ry * sin(a)))
    for s in range(segs + 1):
        var a = 2.0 * half_pi + half_pi * Float64(s) / Float64(segs)
        pts.append(Vec2d(x + rx + rx * cos(a), y + ry + ry * sin(a)))
    return pts^


def svg_import_sketch_v6(
    svg_text: String,
    curve_steps: Int = 16,
    circle_segments: Int = 64,
) -> SvgSketch2D:
    """Parse SVG `<path>`, `<rect>`, `<circle>`, `<polygon>` into classified outer + hole 2D loops."""
    var sk = SvgSketch2D()
    var bs = svg_text.as_bytes()
    var n = len(bs)
    var raw_loops = List[List[Vec2d]]()

    var i = 0
    while i < n:
        if Int(bs[i]) != 60:  # '<'
            i += 1
            continue
        # Skip XML comments <!-- ... -->
        if (
            i + 3 < n
            and Int(bs[i + 1]) == 33
            and Int(bs[i + 2]) == 45
            and Int(bs[i + 3]) == 45
        ):
            i += 4
            while i + 2 < n:
                if (
                    Int(bs[i]) == 45
                    and Int(bs[i + 1]) == 45
                    and Int(bs[i + 2]) == 62
                ):
                    i += 3
                    break
                i += 1
            continue

        var tag_open = i
        i += 1
        while i < n and _is_ws(Int(bs[i])):
            i += 1
        var name_start = i
        while i < n:
            var c = Int(bs[i])
            if _is_ws(c) or c == 47 or c == 62:
                break
            i += 1
        var name_end = i

        # Find closing '>' respecting quoted attribute values
        var in_quote = 0
        while i < n:
            var c = Int(bs[i])
            if in_quote != 0:
                if c == in_quote:
                    in_quote = 0
            else:
                if c == 34 or c == 39:
                    in_quote = c
                elif c == 62:  # '>'
                    break
            i += 1
        var tag_close = i
        if i < n:
            i += 1

        var tag_name = String("")
        for k in range(name_start, name_end):
            tag_name += chr(_to_lower(Int(bs[k])))

        if tag_name == "path":
            var d_attr = _extract_xml_attr(bs, tag_open, tag_close, "d")
            if d_attr[0]:
                _parse_svg_path_d(
                    bs, d_attr[1], d_attr[2], curve_steps, raw_loops
                )

        elif tag_name == "rect":
            var rx_pos = _extract_attr_f64(bs, tag_open, tag_close, "x", 0.0)
            var ry_pos = _extract_attr_f64(bs, tag_open, tag_close, "y", 0.0)
            var rw = _extract_attr_f64(bs, tag_open, tag_close, "width", 0.0)
            var rh = _extract_attr_f64(bs, tag_open, tag_close, "height", 0.0)
            var rx_r = _extract_attr_f64(bs, tag_open, tag_close, "rx", 0.0)
            var ry_r = _extract_attr_f64(bs, tag_open, tag_close, "ry", 0.0)
            var lp = _sample_rect_loop(
                rx_pos, ry_pos, rw, rh, rx_r, ry_r, curve_steps
            )
            if len(lp) >= 3:
                raw_loops.append(lp^)

        elif tag_name == "circle":
            var cx = _extract_attr_f64(bs, tag_open, tag_close, "cx", 0.0)
            var cy = _extract_attr_f64(bs, tag_open, tag_close, "cy", 0.0)
            var r = _extract_attr_f64(bs, tag_open, tag_close, "r", 0.0)
            if r > 1.0e-9:
                var segs = max(12, circle_segments)
                var lp = List[Vec2d](capacity=segs)
                for s in range(segs):
                    var a = GEOM_TAU * Float64(s) / Float64(segs)
                    lp.append(Vec2d(cx + r * cos(a), cy + r * sin(a)))
                raw_loops.append(lp^)

        elif tag_name == "polygon":
            var p_attr = _extract_xml_attr(bs, tag_open, tag_close, "points")
            if p_attr[0]:
                var lp = List[Vec2d]()
                var pcur = p_attr[1]
                while pcur < p_attr[2]:
                    var rx = _parse_svg_number(bs, pcur, p_attr[2])
                    if not rx[0]:
                        break
                    var ry = _parse_svg_number(bs, rx[2], p_attr[2])
                    if not ry[0]:
                        break
                    lp.append(Vec2d(rx[1], ry[1]))
                    pcur = ry[2]
                if len(lp) >= 3:
                    raw_loops.append(lp^)

    # Clean loops & compute absolute areas
    var loops = List[List[Vec2d]]()
    var areas = List[Float64]()
    for k in range(len(raw_loops)):
        var cl = _clean_loop_2d(raw_loops[k])
        if len(cl) < 3:
            continue
        var a = abs(_poly_signed_area_2d(cl))
        if a <= 1.0e-12:
            continue
        loops.append(cl^)
        areas.append(a)

    var nl = len(loops)
    if nl == 0:
        return sk^

    # Classify outer boundaries vs inner holes by point-in-polygon nesting depth
    var depths = List[Int](length=nl, fill=0)
    var parent_outer = List[Int](length=nl, fill=-1)
    for k in range(nl):
        # Test centroid of first edge (slightly shifted or vertex 0) against strictly larger loops
        var test_pt = loops[k][0]
        var best_parent = -1
        var best_area = 1.0e300
        var d = 0
        for m in range(nl):
            if m == k or areas[m] <= areas[k] + 1.0e-12:
                continue
            if _point_in_poly_2d(test_pt, loops[m]):
                d += 1
                if areas[m] < best_area:
                    best_area = areas[m]
                    best_parent = m
        depths[k] = d
        parent_outer[k] = best_parent

    var outer_map = List[Int](length=nl, fill=-1)
    var net_area = 0.0
    for k in range(nl):
        if depths[k] % 2 == 0:
            var lp = loops[k].copy()
            if _poly_signed_area_2d(lp) < 0.0:
                lp = _reverse_loop_2d(lp)
            var isl = SvgIsland2D()
            isl.outer = lp.copy()
            var isl_idx = len(sk.islands)
            sk.islands.append(isl^)
            sk.outer_loops.append(lp^)
            outer_map[k] = isl_idx
            net_area += areas[k]

    for k in range(nl):
        if depths[k] % 2 == 1:
            var lp = loops[k].copy()
            if _poly_signed_area_2d(lp) > 0.0:
                lp = _reverse_loop_2d(lp)
            var p_idx = parent_outer[k]
            if p_idx >= 0 and outer_map[p_idx] >= 0:
                sk.islands[outer_map[p_idx]].holes.append(lp.copy())
            sk.hole_loops.append(lp^)
            net_area -= areas[k]

    sk.outer_count = len(sk.outer_loops)
    sk.hole_count = len(sk.hole_loops)
    sk.total_area = max(0.0, net_area)
    sk.ok = sk.outer_count > 0
    return sk^


def _make_svg_quad_wall(
    solid: TrimmedBRepSolid,
    fr: Frame3d,
    e0: Int,
    s0: Bool,
    e1: Int,
    s1: Bool,
    e2: Int,
    s2: Bool,
    e3: Int,
    s3: Bool,
) -> TrimmedFace:
    var surf = AnalyticSurf3D.make_plane_frame(fr)
    var face = TrimmedFace(surf, True)
    var loop = UVLoop(True)

    var eids = Array[Int, 4](fill=0)
    eids[0] = e0
    eids[1] = e1
    eids[2] = e2
    eids[3] = e3
    var senses = Array[Bool, 4](fill=True)
    senses[0] = s0
    senses[1] = s1
    senses[2] = s2
    senses[3] = s3

    for k in range(4):
        var eid = eids[k]
        var e = solid.edges[eid].copy()
        var uv0 = surf.project(solid.vertices[e.v0])
        var uv1 = surf.project(solid.vertices[e.v1])
        loop.add_coedge(
            CoEdge(
                eid,
                e.curve_3d,
                PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0),
                senses[k],
            )
        )
    face.set_outer_loop(loop)
    return face^


def _append_svg_extruded_island(
    mut solid: TrimmedBRepSolid,
    isl: SvgIsland2D,
    scale_to_m: Float64,
    extrude_height_m: Float64,
    island_id: Int,
):
    var n_out = len(isl.outer)
    var vb_out = List[Int](capacity=n_out)
    var vt_out = List[Int](capacity=n_out)
    var out_m = List[Vec2d](capacity=n_out)
    for i in range(n_out):
        var p = Vec2d(isl.outer[i].u * scale_to_m, isl.outer[i].v * scale_to_m)
        out_m.append(p)
        var ib = len(solid.vertices)
        solid.vertices.append(Vec3d(p.u, p.v, 0.0))
        vb_out.append(ib)
        var it = len(solid.vertices)
        solid.vertices.append(Vec3d(p.u, p.v, extrude_height_m))
        vt_out.append(it)

    var eb_out = List[Int](capacity=n_out)
    var et_out = List[Int](capacity=n_out)
    var ev_out = List[Int](capacity=n_out)
    for i in range(n_out):
        var j = (i + 1) % n_out
        eb_out.append(
            solid.add_edge(
                vb_out[i],
                vb_out[j],
                NurbsCurve3D.make_line(
                    solid.vertices[vb_out[i]], solid.vertices[vb_out[j]]
                ),
            )
        )
        et_out.append(
            solid.add_edge(
                vt_out[i],
                vt_out[j],
                NurbsCurve3D.make_line(
                    solid.vertices[vt_out[i]], solid.vertices[vt_out[j]]
                ),
            )
        )
        ev_out.append(
            solid.add_edge(
                vb_out[i],
                vt_out[i],
                NurbsCurve3D.make_line(
                    solid.vertices[vb_out[i]], solid.vertices[vt_out[i]]
                ),
            )
        )

    var n_holes = len(isl.holes)
    var holes_m = List[List[Vec2d]](capacity=n_holes)
    var h_vb = List[List[Int]](capacity=n_holes)
    var h_vt = List[List[Int]](capacity=n_holes)
    var h_eb = List[List[Int]](capacity=n_holes)
    var h_et = List[List[Int]](capacity=n_holes)
    var h_ev = List[List[Int]](capacity=n_holes)

    for hi in range(n_holes):
        ref h = isl.holes[hi]
        var nh = len(h)
        var hm = List[Vec2d](capacity=nh)
        var vb = List[Int](capacity=nh)
        var vt = List[Int](capacity=nh)
        for i in range(nh):
            var p = Vec2d(h[i].u * scale_to_m, h[i].v * scale_to_m)
            hm.append(p)
            var ib = len(solid.vertices)
            solid.vertices.append(Vec3d(p.u, p.v, 0.0))
            vb.append(ib)
            var it = len(solid.vertices)
            solid.vertices.append(Vec3d(p.u, p.v, extrude_height_m))
            vt.append(it)
        var eb = List[Int](capacity=nh)
        var et = List[Int](capacity=nh)
        var ev = List[Int](capacity=nh)
        for i in range(nh):
            var j = (i + 1) % nh
            eb.append(
                solid.add_edge(
                    vb[i],
                    vb[j],
                    NurbsCurve3D.make_line(
                        solid.vertices[vb[i]], solid.vertices[vb[j]]
                    ),
                )
            )
            et.append(
                solid.add_edge(
                    vt[i],
                    vt[j],
                    NurbsCurve3D.make_line(
                        solid.vertices[vt[i]], solid.vertices[vt[j]]
                    ),
                )
            )
            ev.append(
                solid.add_edge(
                    vb[i],
                    vt[i],
                    NurbsCurve3D.make_line(
                        solid.vertices[vb[i]], solid.vertices[vt[i]]
                    ),
                )
            )
        holes_m.append(hm^)
        h_vb.append(vb^)
        h_vt.append(vt^)
        h_eb.append(eb^)
        h_et.append(et^)
        h_ev.append(ev^)

    # Bottom cap (-Z outward normal)
    var fr_bot = Frame3d(
        Vec3d(0.0, 0.0, 0.0),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, -1.0, 0.0),
        Vec3d(0.0, 0.0, -1.0),
    )
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot)
    var f_bot = TrimmedFace(s_bot, True)
    var l_bot_out = UVLoop(True)
    var kb = n_out - 1
    while kb >= 0:
        var eid = eb_out[kb]
        var e = solid.edges[eid].copy()
        var uv0 = s_bot.project(solid.vertices[e.v0])
        var uv1 = s_bot.project(solid.vertices[e.v1])
        l_bot_out.add_coedge(
            CoEdge(
                eid,
                e.curve_3d,
                PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0),
                False,
            )
        )
        kb -= 1
    f_bot.set_outer_loop(l_bot_out)
    for hi in range(n_holes):
        var l_h = UVLoop(False)
        var kh = len(h_eb[hi]) - 1
        while kh >= 0:
            var eid = h_eb[hi][kh]
            var e = solid.edges[eid].copy()
            var uv0 = s_bot.project(solid.vertices[e.v0])
            var uv1 = s_bot.project(solid.vertices[e.v1])
            l_h.add_coedge(
                CoEdge(
                    eid,
                    e.curve_3d,
                    PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0),
                    False,
                )
            )
            kh -= 1
        f_bot.add_inner_loop(l_h)
    solid.faces.append(f_bot^)
    solid.face_tags.append(Int32(len(solid.faces) - 1))
    solid.face_origins.append("svg_extrude:bottom:" + String(island_id))

    # Top cap (+Z outward normal)
    var fr_top = Frame3d(
        Vec3d(0.0, 0.0, extrude_height_m),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 0.0, 1.0),
    )
    var s_top = AnalyticSurf3D.make_plane_frame(fr_top)
    var f_top = TrimmedFace(s_top, True)
    var l_top_out = UVLoop(True)
    for i in range(n_out):
        var eid = et_out[i]
        var e = solid.edges[eid].copy()
        var uv0 = s_top.project(solid.vertices[e.v0])
        var uv1 = s_top.project(solid.vertices[e.v1])
        l_top_out.add_coedge(
            CoEdge(
                eid,
                e.curve_3d,
                PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0),
                True,
            )
        )
    f_top.set_outer_loop(l_top_out)
    for hi in range(n_holes):
        var l_h = UVLoop(False)
        for i in range(len(h_et[hi])):
            var eid = h_et[hi][i]
            var e = solid.edges[eid].copy()
            var uv0 = s_top.project(solid.vertices[e.v0])
            var uv1 = s_top.project(solid.vertices[e.v1])
            l_h.add_coedge(
                CoEdge(
                    eid,
                    e.curve_3d,
                    PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0),
                    True,
                )
            )
        f_top.add_inner_loop(l_h)
    solid.faces.append(f_top^)
    solid.face_tags.append(Int32(len(solid.faces) - 1))
    solid.face_origins.append("svg_extrude:top:" + String(island_id))

    # Outer ruled side walls
    var z_dir = Vec3d(0.0, 0.0, 1.0)
    for i in range(n_out):
        var j = (i + 1) % n_out
        var d2 = (out_m[j] - out_m[i]).normalized()
        var x_w = Vec3d(d2.u, d2.v, 0.0)
        var z_w = vec3d_normalize(x_w.cross(z_dir))
        var fr_w = Frame3d(solid.vertices[vb_out[i]], x_w, z_dir, z_w)
        var fw = _make_svg_quad_wall(
            solid,
            fr_w,
            eb_out[i],
            True,
            ev_out[j],
            True,
            et_out[i],
            False,
            ev_out[i],
            False,
        )
        solid.faces.append(fw^)
        solid.face_tags.append(Int32(len(solid.faces) - 1))
        solid.face_origins.append("svg_extrude:outer_wall:" + String(island_id))

    # Inner hole ruled side walls (CW loop -> x_w x z_dir points into hole = outward from solid)
    for hi in range(n_holes):
        ref h = holes_m[hi]
        var nh = len(h)
        for i in range(nh):
            var j = (i + 1) % nh
            var d2 = (h[j] - h[i]).normalized()
            var x_w = Vec3d(d2.u, d2.v, 0.0)
            var z_w = vec3d_normalize(x_w.cross(z_dir))
            var fr_w = Frame3d(solid.vertices[h_vb[hi][i]], x_w, z_dir, z_w)
            var fw = _make_svg_quad_wall(
                solid,
                fr_w,
                h_eb[hi][i],
                True,
                h_ev[hi][j],
                True,
                h_et[hi][i],
                False,
                h_ev[hi][i],
                False,
            )
            solid.faces.append(fw^)
            solid.face_tags.append(Int32(len(solid.faces) - 1))
            solid.face_origins.append(
                "svg_extrude:hole_wall:" + String(island_id)
            )


def svg_extrude_solid_v6(
    svg_text: String,
    scale_to_m: Float64 = 0.001,
    extrude_height_m: Float64 = 0.01,
    curve_steps: Int = 16,
    circle_segments: Int = 64,
) -> SvgExtrudeResult:
    """Import a 2D SVG sketch and extrude it into a verified watertight 3D `TrimmedBRepSolid`."""
    var res = SvgExtrudeResult()
    if (
        not isfinite(scale_to_m)
        or scale_to_m <= 0.0
        or not isfinite(extrude_height_m)
        or extrude_height_m <= 1.0e-7
    ):
        return res^

    var sk = svg_import_sketch_v6(svg_text, curve_steps, circle_segments)
    res.outer_loops = sk.outer_count
    res.hole_loops = sk.hole_count
    if not sk.ok:
        return res^

    var solid = TrimmedBRepSolid()
    for ii in range(len(sk.islands)):
        _append_svg_extruded_island(
            solid, sk.islands[ii], scale_to_m, extrude_height_m, ii
        )

    solid.ensure_face_metadata("svg_extrude")
    solid.recompute_aabbs()
    var diag = (solid.aabb_max - solid.aabb_min).length()
    var chord_tol = max(1.0e-4, min(0.005, diag * 0.01))
    var mesh = tessellate_trimmed_brep_watertight(solid, chord_tol)

    res.solid = solid^
    res.open_edges = mesh.open_edges
    res.non_manifold = mesh.non_manifold_edges
    res.volume = mesh.volume
    res.expected_volume = (
        sk.total_area * scale_to_m * scale_to_m * extrude_height_m
    )
    res.ok = (
        mesh.open_edges == 0
        and mesh.non_manifold_edges == 0
        and mesh.volume > 0.0
    )
    return res^


# ============================================================================
# 3. Automatic Cylindrical Bore / Hole Callout Extractor
# ============================================================================


struct HoleCallout(Copyable, Movable):
    """Detected cylindrical bore metadata for the engineering drawing Hole Table."""

    var id: String
    var x_mm: Float64
    var y_mm: Float64
    var dia_mm: Float64
    var depth_mm: Float64

    def __init__(
        out self,
        id: String,
        x_mm: Float64,
        y_mm: Float64,
        dia_mm: Float64,
        depth_mm: Float64,
    ):
        self.id = id
        self.x_mm = x_mm
        self.y_mm = y_mm
        self.dia_mm = dia_mm
        self.depth_mm = depth_mm

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.x_mm = copy.x_mm
        self.y_mm = copy.y_mm
        self.dia_mm = copy.dia_mm
        self.depth_mm = copy.depth_mm


struct _CylBoreGroup(Copyable, Movable):
    var origin: Vec3d
    var axis: Vec3d
    var radius: Float64
    var v_min: Float64
    var v_max: Float64

    def __init__(
        out self,
        origin: Vec3d,
        axis: Vec3d,
        radius: Float64,
        v_min: Float64,
        v_max: Float64,
    ):
        self.origin = origin
        self.axis = axis
        self.radius = radius
        self.v_min = v_min
        self.v_max = v_max

    def __init__(out self, *, copy: Self):
        self.origin = copy.origin
        self.axis = copy.axis
        self.radius = copy.radius
        self.v_min = copy.v_min
        self.v_max = copy.v_max


def _detect_solid_holes(solid: TrimmedBRepSolid) -> List[HoleCallout]:
    """Automatically detect cylindrical bores (`SURFACE_CYLINDER` inward faces) & circular holes."""
    var groups = List[_CylBoreGroup]()

    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        if f.use_nurbs or f.analytic_surf.kind != SURFACE_CYLINDER:
            continue

        var fr = f.analytic_surf.frame
        var radius = f.analytic_surf.radius
        if radius <= 1.0e-7:
            continue

        # Sample boundary points to get axial extent and test inward vs outward normal
        var uv_poly = f.outer_loop.sample_polygon(16)
        if len(uv_poly) < 3:
            continue

        var u_avg = 0.0
        var v_avg = 0.0
        var vmin_local = 1.0e300
        var vmax_local = -1.0e300
        for pi in range(len(uv_poly)):
            var uv = uv_poly[pi]
            u_avg += uv.u
            v_avg += uv.v
            var pt3 = f.eval_point(uv.u, uv.v)
            var ax_t = (pt3 - fr.origin).dot(fr.z_dir)
            if ax_t < vmin_local:
                vmin_local = ax_t
            if ax_t > vmax_local:
                vmax_local = ax_t
        u_avg /= Float64(len(uv_poly))
        v_avg /= Float64(len(uv_poly))

        var ev = f.eval_d2(u_avg, v_avg)
        var ax_p = fr.origin + fr.z_dir * (ev.p - fr.origin).dot(fr.z_dir)
        var rad_out = ev.p - ax_p
        # Bore faces have surface normal pointing INWARD toward the cylinder axis
        if ev.normal.dot(rad_out) >= 0.0:
            continue

        # Merge coaxial half-cylinder faces belonging to the same bore
        var merged = False
        for gi in range(len(groups)):
            var dot_ax = groups[gi].axis.dot(fr.z_dir)
            if abs(dot_ax) < 0.998:
                continue
            if abs(groups[gi].radius - radius) > max(1.0e-4, radius * 1.0e-3):
                continue
            var diff_o = fr.origin - groups[gi].origin
            var perp = diff_o - groups[gi].axis * diff_o.dot(groups[gi].axis)
            if perp.length() > max(2.0e-4, radius * 2.0e-3):
                continue

            # Project sampled 3D points onto group's canonical axis
            for pi in range(len(uv_poly)):
                var pt3 = f.eval_point(uv_poly[pi].u, uv_poly[pi].v)
                var t_g = (pt3 - groups[gi].origin).dot(groups[gi].axis)
                if t_g < groups[gi].v_min:
                    groups[gi].v_min = t_g
                if t_g > groups[gi].v_max:
                    groups[gi].v_max = t_g
            merged = True
            break

        if not merged:
            groups.append(
                _CylBoreGroup(fr.origin, fr.z_dir, radius, vmin_local, vmax_local)
            )

    # Fallback: if no analytic cylinder bores exist, detect circular inner hole loops on top planar faces
    if len(groups) == 0:
        var z_depth = max(0.0, solid.aabb_max.z - solid.aabb_min.z)
        for fi in range(len(solid.faces)):
            ref f = solid.faces[fi]
            if f.use_nurbs or f.analytic_surf.kind != SURFACE_PLANE:
                continue
            if len(f.inner_loops) == 0:
                continue
            var ev0 = f.eval_d2(0.0, 0.0)
            if ev0.normal.z <= 0.5:
                continue
            for hi in range(len(f.inner_loops)):
                var uv_poly = f.inner_loops[hi].sample_polygon(8)
                var np = len(uv_poly)
                if np < 8:
                    continue
                var cx = 0.0
                var cy = 0.0
                var pts3 = List[Vec3d](capacity=np)
                for pi in range(np):
                    var p3 = f.eval_point(uv_poly[pi].u, uv_poly[pi].v)
                    pts3.append(p3)
                    cx += p3.x
                    cy += p3.y
                cx /= Float64(np)
                cy /= Float64(np)
                var r_sum = 0.0
                var r_min = 1.0e300
                var r_max = 0.0
                for pi in range(np):
                    var dx = pts3[pi].x - cx
                    var dy = pts3[pi].y - cy
                    var r = sqrt(dx * dx + dy * dy)
                    r_sum += r
                    if r < r_min:
                        r_min = r
                    if r > r_max:
                        r_max = r
                var r_avg = r_sum / Float64(np)
                if r_avg > 1.0e-5 and (r_max - r_min) <= r_avg * 0.04:
                    groups.append(
                        _CylBoreGroup(
                            Vec3d(cx, cy, solid.aabb_min.z),
                            Vec3d(0.0, 0.0, 1.0),
                            r_avg,
                            0.0,
                            z_depth,
                        )
                    )

    var holes = List[HoleCallout](capacity=len(groups))
    for gi in range(len(groups)):
        ref g = groups[gi]
        var mid_t = 0.5 * (g.v_min + g.v_max)
        var center = g.origin + g.axis * mid_t
        var depth_mm = max(0.0, (g.v_max - g.v_min) * 1000.0)
        holes.append(
            HoleCallout(
                "",
                center.x * 1000.0,
                center.y * 1000.0,
                g.radius * 2000.0,
                depth_mm,
            )
        )

    # Deterministic insertion sort by (x_mm, y_mm, -dia_mm)
    for i in range(1, len(holes)):
        var key = holes[i].copy()
        var j = i - 1
        while j >= 0:
            var swap = False
            if holes[j].x_mm > key.x_mm + 0.01:
                swap = True
            elif abs(holes[j].x_mm - key.x_mm) <= 0.01:
                if holes[j].y_mm > key.y_mm + 0.01:
                    swap = True
                elif (
                    abs(holes[j].y_mm - key.y_mm) <= 0.01
                    and holes[j].dia_mm < key.dia_mm
                ):
                    swap = True
            if not swap:
                break
            holes[j + 1] = holes[j].copy()
            j -= 1
        holes[j + 1] = key^

    for i in range(len(holes)):
        holes[i].id = "H" + String(i + 1)

    return holes^


# ============================================================================
# 4. Vector SVG-Bezier -> PDF Stream Translator & Pure-Mojo PDF 1.4 Pack
# ============================================================================


@fieldwise_init
struct _SvgLine2D(Copyable, ImplicitlyCopyable, Movable):
    var x0: Float64
    var y0: Float64
    var x1: Float64
    var y1: Float64
    var is_hidden: Bool


@fieldwise_init
struct _SvgCubicSeg(Copyable, ImplicitlyCopyable, Movable):
    var c1x: Float64
    var c1y: Float64
    var c2x: Float64
    var c2y: Float64
    var ex: Float64
    var ey: Float64


struct _SvgBezierPath(Copyable, Movable):
    var x0: Float64
    var y0: Float64
    var segs: List[_SvgCubicSeg]
    var closed: Bool
    var is_hidden: Bool

    def __init__(out self, x0: Float64, y0: Float64, is_hidden: Bool):
        self.x0 = x0
        self.y0 = y0
        self.segs = List[_SvgCubicSeg]()
        self.closed = False
        self.is_hidden = is_hidden

    def __init__(out self, *, copy: Self):
        self.x0 = copy.x0
        self.y0 = copy.y0
        self.segs = copy.segs.copy()
        self.closed = copy.closed
        self.is_hidden = copy.is_hidden


struct _ViewVectorGeom(Copyable, Movable):
    var lines: List[_SvgLine2D]
    var paths: List[_SvgBezierPath]
    var min_x: Float64
    var min_y: Float64
    var max_x: Float64
    var max_y: Float64

    def __init__(out self):
        self.lines = List[_SvgLine2D]()
        self.paths = List[_SvgBezierPath]()
        self.min_x = 1.0e300
        self.min_y = 1.0e300
        self.max_x = -1.0e300
        self.max_y = -1.0e300

    def __init__(out self, *, copy: Self):
        self.lines = copy.lines.copy()
        self.paths = copy.paths.copy()
        self.min_x = copy.min_x
        self.min_y = copy.min_y
        self.max_x = copy.max_x
        self.max_y = copy.max_y

    def expand(mut self, x: Float64, y: Float64):
        if x < self.min_x:
            self.min_x = x
        if x > self.max_x:
            self.max_x = x
        if y < self.min_y:
            self.min_y = y
        if y > self.max_y:
            self.max_y = y


def _extract_hlr_svg_vectors(svg: String) -> _ViewVectorGeom:
    """Parse `<line>` and `<path d="M ... C ...">` elements from `hlr_curved_export_svg_bezier` SVG."""
    var geom = _ViewVectorGeom()
    var bs = svg.as_bytes()
    var n = len(bs)
    var cur_layer = 0  # 0 = outside HLR groups, 1 = hidden, 2 = visible

    var i = 0
    while i < n:
        if Int(bs[i]) != 60:
            i += 1
            continue
        var tag_open = i
        i += 1
        var is_close = False
        if i < n and Int(bs[i]) == 47:  # '/'
            is_close = True
            i += 1
        var name_start = i
        while i < n:
            var c = Int(bs[i])
            if _is_ws(c) or c == 47 or c == 62:
                break
            i += 1
        var name_end = i
        var in_quote = 0
        while i < n:
            var c = Int(bs[i])
            if in_quote != 0:
                if c == in_quote:
                    in_quote = 0
            else:
                if c == 34 or c == 39:
                    in_quote = c
                elif c == 62:
                    break
            i += 1
        var tag_close = i
        if i < n:
            i += 1

        var tag_name = _slice_ascii(bs, name_start, name_end)
        if is_close:
            if tag_name == "g":
                cur_layer = 0
            continue

        if tag_name == "g":
            var id_a = _extract_xml_attr(bs, tag_open, tag_close, "id")
            if id_a[0]:
                var id_str = _slice_ascii(bs, id_a[1], id_a[2])
                if id_str == "hlr_hidden_bezier":
                    cur_layer = 1
                elif id_str == "hlr_visible_bezier":
                    cur_layer = 2
                else:
                    cur_layer = 0
            continue

        if cur_layer == 0:
            continue

        var is_hid = cur_layer == 1

        if tag_name == "line":
            var x0 = _extract_attr_f64(bs, tag_open, tag_close, "x1", 0.0)
            var y0 = _extract_attr_f64(bs, tag_open, tag_close, "y1", 0.0)
            var x1 = _extract_attr_f64(bs, tag_open, tag_close, "x2", 0.0)
            var y1 = _extract_attr_f64(bs, tag_open, tag_close, "y2", 0.0)
            geom.lines.append(_SvgLine2D(x0, y0, x1, y1, is_hid))
            geom.expand(x0, y0)
            geom.expand(x1, y1)

        elif tag_name == "path":
            var d_attr = _extract_xml_attr(bs, tag_open, tag_close, "d")
            if not d_attr[0]:
                continue
            var pcur = d_attr[1]
            var pend = d_attr[2]
            var has_path = False
            var bpath = _SvgBezierPath(0.0, 0.0, is_hid)
            while pcur < pend:
                pcur = _skip_svg_sep(bs, pcur, pend)
                if pcur >= pend:
                    break
                var ch = Int(bs[pcur])
                if ch == 77:  # 'M'
                    pcur += 1
                    var rx = _parse_svg_number(bs, pcur, pend)
                    var ry = _parse_svg_number(bs, rx[2], pend)
                    if not ry[0]:
                        break
                    pcur = ry[2]
                    bpath = _SvgBezierPath(rx[1], ry[1], is_hid)
                    geom.expand(rx[1], ry[1])
                    has_path = True
                elif ch == 67 and has_path:  # 'C'
                    pcur += 1
                    var r1 = _parse_svg_number(bs, pcur, pend)
                    var r2 = _parse_svg_number(bs, r1[2], pend)
                    var r3 = _parse_svg_number(bs, r2[2], pend)
                    var r4 = _parse_svg_number(bs, r3[2], pend)
                    var r5 = _parse_svg_number(bs, r4[2], pend)
                    var r6 = _parse_svg_number(bs, r5[2], pend)
                    if not r6[0]:
                        break
                    pcur = r6[2]
                    bpath.segs.append(
                        _SvgCubicSeg(r1[1], r2[1], r3[1], r4[1], r5[1], r6[1])
                    )
                    geom.expand(r1[1], r2[1])
                    geom.expand(r3[1], r4[1])
                    geom.expand(r5[1], r6[1])
                elif ch == 90 and has_path:  # 'Z'
                    pcur += 1
                    bpath.closed = True
                else:
                    pcur += 1
            if has_path and len(bpath.segs) > 0:
                geom.paths.append(bpath^)

    return geom^


def _pdf_text(
    mut s: String,
    font_key: String,
    size_pt: Float64,
    x: Float64,
    y: Float64,
    text: String,
    r: Float64 = 0.07,
    g: Float64 = 0.09,
    b: Float64 = 0.15,
):
    s += "BT\n"
    s += (
        _fmt_f64_fixed(r, 2)
        + " "
        + _fmt_f64_fixed(g, 2)
        + " "
        + _fmt_f64_fixed(b, 2)
        + " rg\n"
    )
    s += "/" + font_key + " " + _fmt_f64_fixed(size_pt, 1) + " Tf\n"
    s += (
        "1 0 0 1 "
        + _fmt_f64_fixed(x, 2)
        + " "
        + _fmt_f64_fixed(y, 2)
        + " Tm\n"
    )
    s += "(" + _pdf_escape(text) + ") Tj\n"
    s += "ET\n"


def _pdf_line(
    mut s: String, x0: Float64, y0: Float64, x1: Float64, y1: Float64
):
    s += (
        _fmt_f64_fixed(x0, 2)
        + " "
        + _fmt_f64_fixed(y0, 2)
        + " m "
        + _fmt_f64_fixed(x1, 2)
        + " "
        + _fmt_f64_fixed(y1, 2)
        + " l S\n"
    )


def _pdf_rect(
    mut s: String, x: Float64, y: Float64, w: Float64, h: Float64, fill: Bool
):
    s += (
        _fmt_f64_fixed(x, 2)
        + " "
        + _fmt_f64_fixed(y, 2)
        + " "
        + _fmt_f64_fixed(w, 2)
        + " "
        + _fmt_f64_fixed(h, 2)
        + (" re B\n" if fill else " re S\n")
    )


def _pdf_circle_bezier(mut s: String, cx: Float64, cy: Float64, r: Float64):
    """Emit an exact 4-segment cubic Bezier circle using `c` PDF operators."""
    var k = 0.5522847498 * r
    s += _fmt_f64_fixed(cx + r, 2) + " " + _fmt_f64_fixed(cy, 2) + " m\n"
    s += (
        _fmt_f64_fixed(cx + r, 2)
        + " "
        + _fmt_f64_fixed(cy + k, 2)
        + " "
        + _fmt_f64_fixed(cx + k, 2)
        + " "
        + _fmt_f64_fixed(cy + r, 2)
        + " "
        + _fmt_f64_fixed(cx, 2)
        + " "
        + _fmt_f64_fixed(cy + r, 2)
        + " c\n"
    )
    s += (
        _fmt_f64_fixed(cx - k, 2)
        + " "
        + _fmt_f64_fixed(cy + r, 2)
        + " "
        + _fmt_f64_fixed(cx - r, 2)
        + " "
        + _fmt_f64_fixed(cy + k, 2)
        + " "
        + _fmt_f64_fixed(cx - r, 2)
        + " "
        + _fmt_f64_fixed(cy, 2)
        + " c\n"
    )
    s += (
        _fmt_f64_fixed(cx - r, 2)
        + " "
        + _fmt_f64_fixed(cy - k, 2)
        + " "
        + _fmt_f64_fixed(cx - k, 2)
        + " "
        + _fmt_f64_fixed(cy - r, 2)
        + " "
        + _fmt_f64_fixed(cx, 2)
        + " "
        + _fmt_f64_fixed(cy - r, 2)
        + " c\n"
    )
    s += (
        _fmt_f64_fixed(cx + k, 2)
        + " "
        + _fmt_f64_fixed(cy - r, 2)
        + " "
        + _fmt_f64_fixed(cx + r, 2)
        + " "
        + _fmt_f64_fixed(cy - k, 2)
        + " "
        + _fmt_f64_fixed(cx + r, 2)
        + " "
        + _fmt_f64_fixed(cy, 2)
        + " c\n"
    )
    s += "s\n"


def _render_hlr_view_into_pdf(
    mut stream: String,
    geom: _ViewVectorGeom,
    vx0: Float64,
    vy0: Float64,
    vx1: Float64,
    vy1: Float64,
    label: String,
):
    """Map one curved-HLR Bezier view into a PDF viewport `[vx0, vx1] x [vy0, vy1]`."""
    # Subtle viewport frame + title caption
    stream += "q\n"
    stream += "0.84 0.86 0.90 RG\n0.50 w\n[] 0 d\n"
    _pdf_rect(stream, vx0, vy0, vx1 - vx0, vy1 - vy0, False)
    stream += "Q\n"
    _pdf_text(stream, "F2", 9.0, vx0 + 8.0, vy0 + 8.0, label, 0.22, 0.26, 0.34)

    if len(geom.lines) == 0 and len(geom.paths) == 0:
        return

    var span_x = max(1.0e-4, geom.max_x - geom.min_x)
    var span_y = max(1.0e-4, geom.max_y - geom.min_y)
    var pad = 26.0
    var avail_w = max(20.0, (vx1 - vx0) - 2.0 * pad)
    var avail_h = max(20.0, (vy1 - vy0) - 2.0 * pad - 14.0)
    var scale = min(avail_w / span_x, avail_h / span_y)

    var svg_cx = 0.5 * (geom.min_x + geom.max_x)
    var svg_cy = 0.5 * (geom.min_y + geom.max_y)
    var pdf_cx = 0.5 * (vx0 + vx1)
    var pdf_cy = 0.5 * (vy0 + 14.0 + vy1)

    # Pass 0: dashed hidden edges (`[4 3] 0 d`), Pass 1: crisp solid visible edges (`[] 0 d`)
    for pass_idx in range(2):
        var want_hid = pass_idx == 0
        stream += "q\n"
        if want_hid:
            stream += "0.42 0.46 0.53 RG\n0.75 w\n1 J\n1 j\n[4 3] 0 d\n"
        else:
            stream += "0.07 0.09 0.15 RG\n1.35 w\n1 J\n1 j\n[] 0 d\n"

        for li in range(len(geom.lines)):
            ref ln = geom.lines[li]
            if ln.is_hidden != want_hid:
                continue
            var x0 = pdf_cx + (ln.x0 - svg_cx) * scale
            var y0 = pdf_cy - (ln.y0 - svg_cy) * scale
            var x1 = pdf_cx + (ln.x1 - svg_cx) * scale
            var y1 = pdf_cy - (ln.y1 - svg_cy) * scale
            _pdf_line(stream, x0, y0, x1, y1)

        for pi in range(len(geom.paths)):
            ref bp = geom.paths[pi]
            if bp.is_hidden != want_hid:
                continue
            var sx0 = pdf_cx + (bp.x0 - svg_cx) * scale
            var sy0 = pdf_cy - (bp.y0 - svg_cy) * scale
            stream += (
                _fmt_f64_fixed(sx0, 2) + " " + _fmt_f64_fixed(sy0, 2) + " m\n"
            )
            for si in range(len(bp.segs)):
                ref sg = bp.segs[si]
                var c1x = pdf_cx + (sg.c1x - svg_cx) * scale
                var c1y = pdf_cy - (sg.c1y - svg_cy) * scale
                var c2x = pdf_cx + (sg.c2x - svg_cx) * scale
                var c2y = pdf_cy - (sg.c2y - svg_cy) * scale
                var ex = pdf_cx + (sg.ex - svg_cx) * scale
                var ey = pdf_cy - (sg.ey - svg_cy) * scale
                stream += (
                    _fmt_f64_fixed(c1x, 2)
                    + " "
                    + _fmt_f64_fixed(c1y, 2)
                    + " "
                    + _fmt_f64_fixed(c2x, 2)
                    + " "
                    + _fmt_f64_fixed(c2y, 2)
                    + " "
                    + _fmt_f64_fixed(ex, 2)
                    + " "
                    + _fmt_f64_fixed(ey, 2)
                    + " c\n"
                )
            stream += "s\n" if bp.closed else "S\n"

        stream += "Q\n"


def _render_hole_table_into_pdf(
    mut stream: String,
    holes: List[HoleCallout],
    tx: Float64,
    ty_top: Float64,
    tw: Float64,
):
    """Render a crisp bordered `HOLE TABLE` on the right side of the A3 drawing sheet."""
    var row_h = 20.0
    var hdr_h = 24.0
    var n_rows = max(1, len(holes))
    var total_h = hdr_h + row_h + Float64(n_rows) * row_h
    var ty_bot = ty_top - total_h

    # Header bar
    stream += "q\n"
    stream += "0.93 0.95 0.97 rg\n0.07 0.09 0.15 RG\n1.20 w\n"
    _pdf_rect(stream, tx, ty_top - hdr_h, tw, hdr_h, True)
    stream += "1.00 1.00 1.00 rg\n0.07 0.09 0.15 RG\n1.00 w\n"
    _pdf_rect(stream, tx, ty_bot, tw, total_h - hdr_h, True)

    # Column divider x positions: ID | X (mm) | Y (mm) | DIA (mm) | DEPTH (mm)
    var c1 = tx + 46.0
    var c2 = tx + 114.0
    var c3 = tx + 182.0
    var c4 = tx + 250.0
    stream += "0.55 0.59 0.66 RG\n0.65 w\n"
    var col_top = ty_top - hdr_h
    _pdf_line(stream, c1, ty_bot, c1, col_top)
    _pdf_line(stream, c2, ty_bot, c2, col_top)
    _pdf_line(stream, c3, ty_bot, c3, col_top)
    _pdf_line(stream, c4, ty_bot, c4, col_top)
    _pdf_line(stream, tx, col_top - row_h, tx + tw, col_top - row_h)

    for r in range(1, n_rows):
        var ry = col_top - row_h - Float64(r) * row_h
        _pdf_line(stream, tx, ry, tx + tw, ry)
    stream += "Q\n"

    _pdf_text(stream, "F2", 10.5, tx + 8.0, ty_top - 16.0, "HOLE TABLE")
    var hdr_y = col_top - 14.0
    _pdf_text(stream, "F2", 8.5, tx + 8.0, hdr_y, "ID")
    _pdf_text(stream, "F2", 8.5, c1 + 6.0, hdr_y, "X (mm)")
    _pdf_text(stream, "F2", 8.5, c2 + 6.0, hdr_y, "Y (mm)")
    _pdf_text(stream, "F2", 8.5, c3 + 6.0, hdr_y, "DIA (mm)")
    _pdf_text(stream, "F2", 8.5, c4 + 6.0, hdr_y, "DEPTH (mm)")

    if len(holes) == 0:
        _pdf_text(
            stream,
            "F1",
            8.5,
            tx + 8.0,
            col_top - row_h - 14.0,
            "NO CYLINDRICAL BORES DETECTED",
        )
        return

    for hi in range(len(holes)):
        ref h = holes[hi]
        var ry = col_top - row_h - Float64(hi) * row_h - 14.0
        _pdf_text(stream, "F2", 8.5, tx + 8.0, ry, h.id)
        _pdf_text(stream, "F1", 8.5, c1 + 6.0, ry, _fmt_f64_fixed(h.x_mm, 1))
        _pdf_text(stream, "F1", 8.5, c2 + 6.0, ry, _fmt_f64_fixed(h.y_mm, 1))
        _pdf_text(
            stream, "F1", 8.5, c3 + 6.0, ry, "DIA " + _fmt_f64_fixed(h.dia_mm, 1)
        )
        _pdf_text(
            stream, "F1", 8.5, c4 + 6.0, ry, _fmt_f64_fixed(h.depth_mm, 1)
        )


def _render_title_block_into_pdf(
    mut stream: String,
    title: String,
    part_number: String,
    dx_mm: Float64,
    dy_mm: Float64,
    dz_mm: Float64,
    volume_cm3: Float64,
    holes_detected: Int,
    bx: Float64,
    by: Float64,
    bw: Float64,
    bh: Float64,
):
    """Render an ISO Third-Angle Title Block with vector Third-Angle Projection symbol."""
    stream += "q\n"
    stream += "0.97 0.98 0.99 rg\n0.07 0.09 0.15 RG\n1.40 w\n"
    _pdf_rect(stream, bx, by, bw, bh, True)

    # Horizontal partitions
    stream += "0.07 0.09 0.15 RG\n0.85 w\n"
    var y1 = by + bh - 38.0
    var y2 = by + bh - 74.0
    var y3 = by + bh - 110.0
    var y4 = by + bh - 146.0
    _pdf_line(stream, bx, y1, bx + bw, y1)
    _pdf_line(stream, bx, y2, bx + bw, y2)
    _pdf_line(stream, bx, y3, bx + bw, y3)
    _pdf_line(stream, bx, y4, bx + bw, y4)
    # Vertical partition for units/holes and third-angle symbol
    var vx_mid = bx + bw * 0.56
    _pdf_line(stream, vx_mid, y2, vx_mid, y1)
    _pdf_line(stream, vx_mid, by, vx_mid, y4)
    stream += "Q\n"

    _pdf_text(stream, "F2", 12.5, bx + 10.0, y1 + 14.0, title)
    _pdf_text(
        stream, "F1", 8.5, bx + 10.0, y2 + 22.0, "PART NO:", 0.35, 0.40, 0.48
    )
    _pdf_text(stream, "F2", 9.5, bx + 10.0, y2 + 9.0, part_number)
    _pdf_text(
        stream,
        "F1",
        8.5,
        vx_mid + 8.0,
        y2 + 22.0,
        "UNITS / BORES:",
        0.35,
        0.40,
        0.48,
    )
    _pdf_text(
        stream,
        "F2",
        9.5,
        vx_mid + 8.0,
        y2 + 9.0,
        "MM  |  " + String(holes_detected) + " HOLES",
    )

    _pdf_text(
        stream,
        "F1",
        8.5,
        bx + 10.0,
        y3 + 22.0,
        "BOUNDING BOX (W x H x D):",
        0.35,
        0.40,
        0.48,
    )
    _pdf_text(
        stream,
        "F2",
        9.5,
        bx + 10.0,
        y3 + 9.0,
        _fmt_f64_fixed(dx_mm, 1)
        + " x "
        + _fmt_f64_fixed(dy_mm, 1)
        + " x "
        + _fmt_f64_fixed(dz_mm, 1)
        + " mm",
    )

    _pdf_text(
        stream, "F1", 8.5, bx + 10.0, y4 + 22.0, "VOLUME:", 0.35, 0.40, 0.48
    )
    _pdf_text(
        stream,
        "F2",
        9.5,
        bx + 10.0,
        y4 + 9.0,
        _fmt_f64_fixed(volume_cm3, 2) + " cm^3",
    )

    _pdf_text(
        stream,
        "F1",
        8.0,
        bx + 10.0,
        by + 30.0,
        "PROJECTION STANDARD:",
        0.35,
        0.40,
        0.48,
    )
    _pdf_text(stream, "F2", 9.0, bx + 10.0, by + 16.0, "ISO THIRD-ANGLE")
    _pdf_text(
        stream,
        "F1",
        7.5,
        bx + 10.0,
        by + 5.0,
        "FLINT CAD V6 VECTOR PDF",
        0.35,
        0.40,
        0.48,
    )

    # ISO Third-Angle Projection symbol: concentric circles on LEFT, truncated cone on RIGHT
    var sym_cy = by + 25.0
    var circ_cx = vx_mid + 34.0
    var cone_x0 = vx_mid + 68.0
    var cone_x1 = vx_mid + 112.0
    stream += "q\n"
    stream += "0.07 0.09 0.15 RG\n1.00 w\n[] 0 d\n"
    _pdf_circle_bezier(stream, circ_cx, sym_cy, 13.0)
    _pdf_circle_bezier(stream, circ_cx, sym_cy, 6.5)
    # Truncated cone trapezoid (small diameter left, large diameter right)
    stream += (
        _fmt_f64_fixed(cone_x0, 2)
        + " "
        + _fmt_f64_fixed(sym_cy - 6.5, 2)
        + " m "
        + _fmt_f64_fixed(cone_x1, 2)
        + " "
        + _fmt_f64_fixed(sym_cy - 13.0, 2)
        + " l "
        + _fmt_f64_fixed(cone_x1, 2)
        + " "
        + _fmt_f64_fixed(sym_cy + 13.0, 2)
        + " l "
        + _fmt_f64_fixed(cone_x0, 2)
        + " "
        + _fmt_f64_fixed(sym_cy + 6.5, 2)
        + " l s\n"
    )
    # Centerlines
    stream += "0.45 0.49 0.56 RG\n0.50 w\n[4 2] 0 d\n"
    _pdf_line(stream, circ_cx - 18.0, sym_cy, cone_x1 + 8.0, sym_cy)
    _pdf_line(stream, circ_cx, sym_cy - 18.0, circ_cx, sym_cy + 18.0)
    stream += "Q\n"


struct DrawingPdfResult(Copyable, Movable):
    """Pure-Mojo PDF 1.4 engineering drawing pack result with detected hole table & Bezier counts."""

    var pdf_bytes: List[UInt8]
    var pdf_text: String
    var holes: List[HoleCallout]
    var holes_detected: Int
    var visible_cubics: Int
    var hidden_cubics: Int
    var visible_lines: Int
    var hidden_lines: Int
    var volume_cm3: Float64
    var ok: Bool

    def __init__(out self):
        self.pdf_bytes = List[UInt8]()
        self.pdf_text = ""
        self.holes = List[HoleCallout]()
        self.holes_detected = 0
        self.visible_cubics = 0
        self.hidden_cubics = 0
        self.visible_lines = 0
        self.hidden_lines = 0
        self.volume_cm3 = 0.0
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.pdf_bytes = copy.pdf_bytes.copy()
        self.pdf_text = copy.pdf_text
        self.holes = copy.holes.copy()
        self.holes_detected = copy.holes_detected
        self.visible_cubics = copy.visible_cubics
        self.hidden_cubics = copy.hidden_cubics
        self.visible_lines = copy.visible_lines
        self.hidden_lines = copy.hidden_lines
        self.volume_cm3 = copy.volume_cm3
        self.ok = copy.ok


def export_drawing_pdf_v6(
    solid: TrimmedBRepSolid,
    title: String = "FLINT MECHANICAL PART",
    part_number: String = "FLINT-V6-001",
) -> DrawingPdfResult:
    """Generate a 100% spec-compliant PDF 1.4 A3 landscape 4-view vector drawing with Hole Table."""
    var res = DrawingPdfResult()

    var dx_mm = max(0.0, (solid.aabb_max.x - solid.aabb_min.x) * 1000.0)
    var dy_mm = max(0.0, (solid.aabb_max.y - solid.aabb_min.y) * 1000.0)
    var dz_mm = max(0.0, (solid.aabb_max.z - solid.aabb_min.z) * 1000.0)
    var diag = (solid.aabb_max - solid.aabb_min).length()
    var chord_tol = max(1.0e-4, min(0.004, diag * 0.005))
    var mesh = tessellate_trimmed_brep_watertight(solid, chord_tol)
    res.volume_cm3 = max(0.0, mesh.volume * 1.0e6)

    # 1. Detect cylindrical bores / holes for automatic Hole Callout Table
    var holes = _detect_solid_holes(solid)
    res.holes_detected = len(holes)

    # 2. Compute 3 orthographic views + 1 ISO view using Curved HLR + C1 cubic Bezier export
    var v_top_hlr = compute_curved_hlr_v6(
        solid, Vec3(0.0, 0.0, 1.0), "TOP VIEW", Vec3(0.0, 1.0, 0.0)
    )
    var v_front_hlr = compute_curved_hlr_v6(
        solid, Vec3(0.0, -1.0, 0.0), "FRONT VIEW", Vec3(0.0, 0.0, 1.0)
    )
    var v_right_hlr = compute_curved_hlr_v6(
        solid, Vec3(1.0, 0.0, 0.0), "RIGHT VIEW", Vec3(0.0, 0.0, 1.0)
    )
    var v_iso_hlr = compute_curved_hlr_v6(
        solid, Vec3(1.0, -1.0, 0.85), "ISOMETRIC VIEW", Vec3(0.0, 0.0, 1.0)
    )

    var b_top = hlr_curved_export_svg_bezier(v_top_hlr, "TOP VIEW")
    var b_front = hlr_curved_export_svg_bezier(v_front_hlr, "FRONT VIEW")
    var b_right = hlr_curved_export_svg_bezier(v_right_hlr, "RIGHT VIEW")
    var b_iso = hlr_curved_export_svg_bezier(v_iso_hlr, "ISOMETRIC VIEW")

    res.visible_cubics = (
        b_top.visible_cubics
        + b_front.visible_cubics
        + b_right.visible_cubics
        + b_iso.visible_cubics
    )
    res.hidden_cubics = (
        b_top.hidden_cubics
        + b_front.hidden_cubics
        + b_right.hidden_cubics
        + b_iso.hidden_cubics
    )
    res.visible_lines = (
        b_top.visible_lines
        + b_front.visible_lines
        + b_right.visible_lines
        + b_iso.visible_lines
    )
    res.hidden_lines = (
        b_top.hidden_lines
        + b_front.hidden_lines
        + b_right.hidden_lines
        + b_iso.hidden_lines
    )

    var g_top = _extract_hlr_svg_vectors(b_top.svg)
    var g_front = _extract_hlr_svg_vectors(b_front.svg)
    var g_right = _extract_hlr_svg_vectors(b_right.svg)
    var g_iso = _extract_hlr_svg_vectors(b_iso.svg)

    # 3. Build PDF content stream (A3 Landscape: 1190 x 842 pt)
    var stream = String("")
    # White sheet background + double engineering border
    stream += "q\n"
    stream += "1.00 1.00 1.00 rg\n0 0 1190 842 re f\n"
    stream += "0.07 0.09 0.15 RG\n1.80 w\n"
    _pdf_rect(stream, 20.0, 20.0, 1150.0, 802.0, False)
    stream += "0.30 0.35 0.42 RG\n0.75 w\n"
    _pdf_rect(stream, 28.0, 28.0, 1134.0, 786.0, False)
    stream += "Q\n"

    # 4 Views arranged in ISO Third-Angle layout (Top above Front, Right beside Front, ISO top-mid)
    _render_hlr_view_into_pdf(
        stream, g_top, 42.0, 435.0, 422.0, 798.0, "TOP VIEW (PLAN)"
    )
    _render_hlr_view_into_pdf(
        stream, g_front, 42.0, 44.0, 422.0, 415.0, "FRONT VIEW"
    )
    _render_hlr_view_into_pdf(
        stream, g_right, 442.0, 44.0, 812.0, 415.0, "RIGHT SIDE VIEW"
    )
    _render_hlr_view_into_pdf(
        stream, g_iso, 442.0, 435.0, 812.0, 798.0, "ISOMETRIC VIEW"
    )

    # Automatic Hole Callout Table (top-right)
    _render_hole_table_into_pdf(stream, holes, 830.0, 798.0, 318.0)

    # ISO Third-Angle Title Block (bottom-right)
    _render_title_block_into_pdf(
        stream,
        title,
        part_number,
        dx_mm,
        dy_mm,
        dz_mm,
        res.volume_cm3,
        res.holes_detected,
        830.0,
        44.0,
        318.0,
        196.0,
    )

    # 4. Assemble exact PDF 1.4 file with verified byte-offset xref table
    var pdf = String("%PDF-1.4\n")
    var offsets = Array[Int, 7](fill=0)

    offsets[1] = pdf.byte_length()
    pdf += "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"

    offsets[2] = pdf.byte_length()
    pdf += "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"

    offsets[3] = pdf.byte_length()
    pdf += "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1190 842] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n"

    offsets[4] = pdf.byte_length()
    pdf += "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"

    offsets[5] = pdf.byte_length()
    pdf += "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n"

    offsets[6] = pdf.byte_length()
    pdf += (
        "6 0 obj\n<< /Length "
        + String(stream.byte_length())
        + " >>\nstream\n"
        + stream
        + "\nendstream\nendobj\n"
    )

    var xref_offset = pdf.byte_length()
    pdf += "xref\n0 7\n"
    pdf += "0000000000 65535 f \n"
    for obj_id in range(1, 7):
        pdf += _fmt_int_padded(offsets[obj_id], 10) + " 00000 n \n"

    pdf += (
        "trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n"
        + String(xref_offset)
        + "\n%%EOF\n"
    )

    res.pdf_bytes = _string_to_bytes(pdf)
    res.pdf_text = pdf^
    res.holes = holes^
    res.ok = True
    return res^
