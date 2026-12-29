"""Arbitrary TrueType/OpenType (`.ttf`/`.otf`) Curved-Surface 3D B-Rep Lettering & Badges (`flint.procedural.cad_text_brep`).

100% Pure Mojo 1.3 zero-FreeType CAD text-to-B-Rep engine:
  - Reuses `flint.text.ttf.TrueTypeFont` (supporting `.ttf` `glyf` quadratic Beziers,
    `.otf` CFF cubic charstrings, `GPOS`/`kern` kerning, and variable `fvar`/`gvar`
    weight instances).
  - Cleanly samples quadratic & cubic Bezier contours into non-self-intersecting 2D
    polygons, classifies outer loops vs inner holes (`O`, `A`, `B`, `R`, `8`, `P`, `D`)
    via exact ray-casting nesting depth (independent of `.ttf` CW vs `.otf` CCW winding).
  - `ttf_text_to_brep_flat_v6`: Exact watertight planar extruded `TrimmedBRepSolid`
    glyphs with `FACE_BOUND` inner holes on front & back caps + ruled side walls.
  - `emboss_ttf_text_on_nurbs_v6`: Maps arbitrary `.ttf`/`.otf` glyphs & holes onto
    curved `NurbsSurface3D` body panels `(u, v) -> S(u, v) + h * N(u, v)` supporting
    both raised embossing (`h > 0`) and recessed engraving (`h < 0`), watertight.
  - `emboss_ttf_text_on_cylinder_v6`: Wraps arbitrary `.ttf`/`.otf` lettering directly
    around cylindrical brake calipers / hubs with exact outward radial normals.
  - `find_system_ttf_fonts`: Discovers real Latin-capable `.ttf`/`.otf` fonts on Linux
    and repository asset paths with zero hardcoded single-font assumptions.
"""

from std.collections import Dict, List
from std.math import abs, atan2, isfinite, max, min, sqrt

from flint.platform.os import file_size, list_directory, read_bytes
from flint.procedural.brep import SURFACE_CYLINDER, Vec3d
from flint.procedural.brep_boolean_v6 import (
    TrimmedBRepSolid,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.brep_predicates import orient2d_exact
from flint.procedural.geom_kernel import (
    AnalyticSurf3D,
    CoEdge,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    NurbsSurface3D,
    PCurve2D,
    TrimmedFace,
    UVLoop,
    Vec2d,
    vec3d_neg,
    vec3d_normalize,
)
from flint.text.ttf import GlyphOutline, TrueTypeFont


# ---------------------------------------------------------------------------
# Public Result Struct
# ---------------------------------------------------------------------------


struct TextBRepResult(Copyable, Movable):
    """Watertight 3D B-Rep text generation report with topology & volume audit."""

    var solid: TrimmedBRepSolid
    var glyph_count: Int
    var contour_count: Int
    var hole_count: Int
    var open_edges: Int
    var non_manifold: Int
    var volume: Float64
    var width_m: Float64
    var font_name: String
    var ok: Bool
    var error_msg: String

    def __init__(out self):
        self.solid = TrimmedBRepSolid()
        self.glyph_count = 0
        self.contour_count = 0
        self.hole_count = 0
        self.open_edges = 0
        self.non_manifold = 0
        self.volume = 0.0
        self.width_m = 0.0
        self.font_name = ""
        self.ok = False
        self.error_msg = ""

    def __init__(out self, *, copy: Self):
        self.solid = copy.solid.copy()
        self.glyph_count = copy.glyph_count
        self.contour_count = copy.contour_count
        self.hole_count = copy.hole_count
        self.open_edges = copy.open_edges
        self.non_manifold = copy.non_manifold
        self.volume = copy.volume
        self.width_m = copy.width_m
        self.font_name = copy.font_name
        self.ok = copy.ok
        self.error_msg = copy.error_msg


def _make_failed_text_result(msg: String) -> TextBRepResult:
    var r = TextBRepResult()
    r.ok = False
    r.error_msg = msg
    return r^


# ---------------------------------------------------------------------------
# OpenType `name` Table & UTF-8 Decoding Helpers
# ---------------------------------------------------------------------------


def _extract_font_name(font: TrueTypeFont) -> String:
    """Extracts the human-readable font name from the OpenType `name` table (nameID 4 or 1)."""
    var off = font.table("name")
    var nlen = font.table_length("name")
    if off < 0 or nlen < 6 or off + nlen > len(font.data):
        return "TrueTypeFont"

    var count = font.u16(off + 2)
    var str_rel = font.u16(off + 4)
    if str_rel < 6 or str_rel > nlen:
        return "TrueTypeFont"
    var str_base = off + str_rel
    var max_recs = min(count, (nlen - 6) // 12)

    var best_score = 0
    var best_name = String("TrueTypeFont")

    for i in range(max_recs):
        var rec = off + 6 + i * 12
        var plat = font.u16(rec)
        var name_id = font.u16(rec + 6)
        var slen = font.u16(rec + 8)
        var soff = font.u16(rec + 10)
        if name_id != 4 and name_id != 1:
            continue
        if slen <= 0 or str_base + soff + slen > off + nlen:
            continue

        var score = 0
        if name_id == 4:
            score += 10
        else:
            score += 5
        if plat == 3:
            score += 3
        elif plat == 1:
            score += 2
        elif plat == 0:
            score += 1
        else:
            continue

        if score <= best_score:
            continue

        var decoded = String("")
        if plat == 3 or plat == 0:
            # UTF-16BE
            var pairs = slen // 2
            for k in range(pairs):
                var code = font.u16(str_base + soff + k * 2)
                if code >= 32 and code <= 126:
                    decoded += chr(code)
        else:
            # Mac Roman / ASCII
            for k in range(slen):
                var code = font.u8(str_base + soff + k)
                if code >= 32 and code <= 126:
                    decoded += chr(code)

        if decoded.byte_length() > 0:
            best_score = score
            best_name = decoded^

    return best_name^


def _decode_utf8_codepoints(text: String) -> List[Int]:
    """Decodes a UTF-8 `String` into Unicode scalar codepoints."""
    var cps = List[Int]()
    var bs = text.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        var b0 = Int(bs[i])
        if b0 < 0x80:
            cps.append(b0)
            i += 1
        elif (b0 & 0xE0) == 0xC0 and i + 1 < n:
            var b1 = Int(bs[i + 1]) & 0x3F
            cps.append(((b0 & 0x1F) << 6) | b1)
            i += 2
        elif (b0 & 0xF0) == 0xE0 and i + 2 < n:
            var b1 = Int(bs[i + 1]) & 0x3F
            var b2 = Int(bs[i + 2]) & 0x3F
            cps.append(((b0 & 0x0F) << 12) | (b1 << 6) | b2)
            i += 3
        elif (b0 & 0xF8) == 0xF0 and i + 3 < n:
            var b1 = Int(bs[i + 1]) & 0x3F
            var b2 = Int(bs[i + 2]) & 0x3F
            var b3 = Int(bs[i + 3]) & 0x3F
            cps.append(((b0 & 0x07) << 18) | (b1 << 12) | (b2 << 6) | b3)
            i += 4
        else:
            i += 1
    return cps^


# ---------------------------------------------------------------------------
# 2D Glyph Outline Flattening, Polygon Cleaning & Outer/Hole Classification
# ---------------------------------------------------------------------------


struct _GlyphIsland(Copyable, Movable):
    """One outer CCW polygon contour and its CW inner hole polygons (all in 2D meters)."""

    var outer: List[Vec2d]
    var holes: List[List[Vec2d]]

    def __init__(out self):
        self.outer = List[Vec2d]()
        self.holes = List[List[Vec2d]]()

    def __init__(out self, *, copy: Self):
        self.outer = copy.outer.copy()
        self.holes = List[List[Vec2d]](capacity=len(copy.holes))
        for i in range(len(copy.holes)):
            self.holes.append(copy.holes[i].copy())


struct _TextLayout2D(Copyable, Movable):
    var islands: List[_GlyphIsland]
    var glyph_count: Int
    var contour_count: Int
    var hole_count: Int
    var width_m: Float64
    var y_min: Float64
    var y_max: Float64
    var font_name: String
    var ok: Bool
    var error_msg: String

    def __init__(out self):
        self.islands = List[_GlyphIsland]()
        self.glyph_count = 0
        self.contour_count = 0
        self.hole_count = 0
        self.width_m = 0.0
        self.y_min = 0.0
        self.y_max = 0.0
        self.font_name = ""
        self.ok = False
        self.error_msg = ""

    def __init__(out self, *, copy: Self):
        self.islands = List[_GlyphIsland](capacity=len(copy.islands))
        for i in range(len(copy.islands)):
            self.islands.append(copy.islands[i].copy())
        self.glyph_count = copy.glyph_count
        self.contour_count = copy.contour_count
        self.hole_count = copy.hole_count
        self.width_m = copy.width_m
        self.y_min = copy.y_min
        self.y_max = copy.y_max
        self.font_name = copy.font_name
        self.ok = copy.ok
        self.error_msg = copy.error_msg


@always_inline
def _signed_area_poly_2d(pts: List[Vec2d]) -> Float64:
    var n = len(pts)
    if n < 3:
        return 0.0
    var acc = 0.0
    for i in range(n):
        var j = (i + 1) % n
        acc += pts[i].u * pts[j].v - pts[j].u * pts[i].v
    return 0.5 * acc


def _reverse_poly_2d(pts: List[Vec2d]) -> List[Vec2d]:
    var n = len(pts)
    var res = List[Vec2d](capacity=n)
    var k = n - 1
    while k >= 0:
        res.append(pts[k])
        k -= 1
    return res^


def _point_in_polygon_2d(pt: Vec2d, poly: List[Vec2d]) -> Bool:
    """Exact ray-casting point-in-polygon test in 2D."""
    var n = len(poly)
    if n < 3:
        return False
    var inside = False
    var j = n - 1
    for i in range(n):
        var pi = poly[i]
        var pj = poly[j]
        if (pi.v > pt.v) != (pj.v > pt.v):
            var x_int = pi.u + (pt.v - pi.v) * (pj.u - pi.u) / (pj.v - pi.v)
            if pt.u < x_int:
                inside = not inside
        j = i
    return inside


def _append_quad_pts(
    mut dst: List[Vec2d],
    ax: Float64,
    ay: Float64,
    cx: Float64,
    cy: Float64,
    bx: Float64,
    by: Float64,
    steps: Int,
):
    var n = max(2, steps)
    for step in range(1, n + 1):
        var t = Float64(step) / Float64(n)
        var u = 1.0 - t
        var x = u * u * ax + 2.0 * u * t * cx + t * t * bx
        var y = u * u * ay + 2.0 * u * t * cy + t * t * by
        dst.append(Vec2d(x, y))


def _append_cubic_pts(
    mut dst: List[Vec2d],
    ax: Float64,
    ay: Float64,
    c1x: Float64,
    c1y: Float64,
    c2x: Float64,
    c2y: Float64,
    bx: Float64,
    by: Float64,
    steps: Int,
):
    var n = max(2, steps)
    for step in range(1, n + 1):
        var t = Float64(step) / Float64(n)
        var u = 1.0 - t
        var u2 = u * u
        var t2 = t * t
        var w0 = u2 * u
        var w1 = 3.0 * u2 * t
        var w2 = 3.0 * u * t2
        var w3 = t2 * t
        var x = w0 * ax + w1 * c1x + w2 * c2x + w3 * bx
        var y = w0 * ay + w1 * c1y + w2 * c2y + w3 * by
        dst.append(Vec2d(x, y))


def _clean_polygon_2d(pts_in: List[Vec2d], min_edge: Float64) -> List[Vec2d]:
    """Removes consecutive duplicate vertices, wrap duplicates, and collinear/hairpin spikes."""
    var min_sq = min_edge * min_edge
    var pts = List[Vec2d](capacity=len(pts_in))
    for i in range(len(pts_in)):
        var p = pts_in[i]
        if not (isfinite(p.u) and isfinite(p.v)):
            continue
        if len(pts) == 0 or (p - pts[len(pts) - 1]).length_sq() > min_sq:
            pts.append(p)
    while len(pts) >= 2 and (pts[0] - pts[len(pts) - 1]).length_sq() <= min_sq:
        _ = pts.pop()
    if len(pts) < 3:
        return List[Vec2d]()

    # Iteratively prune collinear vertices and zero-area hairpins
    var changed = True
    var passes = 0
    while changed and len(pts) >= 3 and passes < 8:
        changed = False
        passes += 1
        var next_pts = List[Vec2d](capacity=len(pts))
        var n = len(pts)
        for i in range(n):
            var a = pts[(i + n - 1) % n]
            var b = pts[i]
            var c = pts[(i + 1) % n]
            var ab = b - a
            var bc = c - b
            var lab = ab.length()
            var lbc = bc.length()
            if lab <= min_edge or lbc <= min_edge:
                changed = True
                continue
            var cross_v = abs(ab.u * bc.v - ab.v * bc.u)
            if cross_v <= 1.0e-7 * lab * lbc:
                # Collinear point or 180-degree spike backtrack -> drop middle vertex
                changed = True
                continue
            next_pts.append(b)
        pts = next_pts^

    if len(pts) < 3 or abs(_signed_area_poly_2d(pts)) <= min_sq * 0.25:
        return List[Vec2d]()
    return pts^


def _extract_glyph_contours_2d(
    outline: GlyphOutline,
    scale: Float64,
    x_off: Float64,
    y_off: Float64,
    curve_steps: Int,
    min_edge: Float64,
) -> List[List[Vec2d]]:
    """Samples TrueType quadratic or OpenType CFF cubic contours into clean 2D polygons."""
    var contours = List[List[Vec2d]]()
    var n_pts = min(len(outline.xs), min(len(outline.ys), len(outline.on)))
    var start = 0
    var steps = max(2, curve_steps)

    for ci in range(len(outline.ends)):
        var end = outline.ends[ci]
        if start < 0 or end < start or start >= n_pts or end >= n_pts:
            if end >= start:
                start = end + 1
            continue
        var count = end - start + 1
        if count < 2:
            start = end + 1
            continue

        var xs = List[Float64](capacity=count)
        var ys = List[Float64](capacity=count)
        var on = List[Bool](capacity=count)
        var ok_c = True
        for p in range(start, end + 1):
            var px = x_off + Float64(outline.xs[p]) * scale
            var py = y_off + Float64(outline.ys[p]) * scale
            if not (isfinite(px) and isfinite(py)):
                ok_c = False
                break
            xs.append(px)
            ys.append(py)
            on.append(outline.on[p])
        if not ok_c:
            start = end + 1
            continue

        var raw = List[Vec2d](capacity=count * steps)
        if outline.is_cubic:
            var first = -1
            for p in range(count):
                if on[p]:
                    first = p
                    break
            if first >= 0:
                raw.append(Vec2d(xs[first], ys[first]))
                var k = 0
                while k < count:
                    var i = (first + k) % count
                    var p1 = (first + k + 1) % count
                    if on[p1]:
                        raw.append(Vec2d(xs[p1], ys[p1]))
                        k += 1
                    elif k + 3 <= count:
                        var c1 = p1
                        var c2 = (first + k + 2) % count
                        var ep = (first + k + 3) % count
                        if not on[c2] and on[ep]:
                            _append_cubic_pts(
                                raw, xs[i], ys[i], xs[c1], ys[c1], xs[c2], ys[c2], xs[ep], ys[ep], steps
                            )
                            k += 3
                        elif on[c2]:
                            _append_quad_pts(raw, xs[i], ys[i], xs[c1], ys[c1], xs[c2], ys[c2], steps)
                            k += 2
                        else:
                            k += 1
                    elif k + 2 <= count:
                        var c1 = p1
                        var ep = (first + k + 2) % count
                        if on[ep]:
                            _append_quad_pts(raw, xs[i], ys[i], xs[c1], ys[c1], xs[ep], ys[ep], steps)
                            k += 2
                        else:
                            k += 1
                    else:
                        k += 1
        else:
            # Quadratic TrueType contour (handles explicit and implicit on-curve points)
            var first = -1
            for p in range(count):
                if on[p]:
                    first = p
                    break
            if first < 0:
                var sx = 0.5 * (xs[0] + xs[count - 1])
                var sy = 0.5 * (ys[0] + ys[count - 1])
                raw.append(Vec2d(sx, sy))
                var cur_x = sx
                var cur_y = sy
                for k in range(count):
                    var nxt = (k + 1) % count
                    var mx = 0.5 * (xs[k] + xs[nxt])
                    var my = 0.5 * (ys[k] + ys[nxt])
                    _append_quad_pts(raw, cur_x, cur_y, xs[k], ys[k], mx, my, steps)
                    cur_x = mx
                    cur_y = my
            else:
                var sx = xs[first]
                var sy = ys[first]
                raw.append(Vec2d(sx, sy))
                var cur_x = sx
                var cur_y = sy
                var has_ctrl = False
                var cx = 0.0
                var cy = 0.0
                for k in range(1, count + 1):
                    var p = (first + k) % count
                    var x = xs[p]
                    var y = ys[p]
                    if on[p]:
                        if has_ctrl:
                            _append_quad_pts(raw, cur_x, cur_y, cx, cy, x, y, steps)
                        else:
                            raw.append(Vec2d(x, y))
                        cur_x = x
                        cur_y = y
                        has_ctrl = False
                    else:
                        if has_ctrl:
                            var mx = 0.5 * (cx + x)
                            var my = 0.5 * (cy + y)
                            _append_quad_pts(raw, cur_x, cur_y, cx, cy, mx, my, steps)
                            cur_x = mx
                            cur_y = my
                        cx = x
                        cy = y
                        has_ctrl = True
                if has_ctrl:
                    _append_quad_pts(raw, cur_x, cur_y, cx, cy, sx, sy, steps)

        var cleaned = _clean_polygon_2d(raw, min_edge)
        if len(cleaned) >= 3:
            contours.append(cleaned^)
        start = end + 1

    return contours^


def _classify_glyph_islands(contours: List[List[Vec2d]]) -> Tuple[List[_GlyphIsland], Int]:
    """Classifies glyph contours into CCW outer loops + CW holes via point-in-polygon nesting depth."""
    var m = len(contours)
    var islands = List[_GlyphIsland]()
    if m == 0:
        return (islands^, 0)

    var areas = List[Float64](capacity=m)
    for i in range(m):
        areas.append(abs(_signed_area_poly_2d(contours[i])))

    var depths = List[Int](length=m, fill=0)
    var parent = List[Int](length=m, fill=-1)

    for i in range(m):
        # Sample up to 3 vertices of contour `i` and pick majority vote for robust containment
        var n_i = len(contours[i])
        var p_a = contours[i][0]
        var p_b = contours[i][n_i // 3]
        var p_c = contours[i][(2 * n_i) // 3]
        var depth_i = 0
        var best_parent = -1
        var best_parent_area = 1.0e300
        for j in range(m):
            if i == j or areas[j] <= areas[i] * (1.0 + 1.0e-6):
                continue
            var hits = 0
            if _point_in_polygon_2d(p_a, contours[j]):
                hits += 1
            if _point_in_polygon_2d(p_b, contours[j]):
                hits += 1
            if _point_in_polygon_2d(p_c, contours[j]):
                hits += 1
            if hits >= 2:
                depth_i += 1
                if areas[j] < best_parent_area:
                    best_parent_area = areas[j]
                    best_parent = j
        depths[i] = depth_i
        parent[i] = best_parent

    var contour_to_island = List[Int](length=m, fill=-1)
    for i in range(m):
        if (depths[i] & 1) == 0:
            var isl = _GlyphIsland()
            var poly = contours[i].copy()
            if _signed_area_poly_2d(poly) < 0.0:
                poly = _reverse_poly_2d(poly)
            isl.outer = poly^
            contour_to_island[i] = len(islands)
            islands.append(isl^)

    var hole_count = 0
    for i in range(m):
        if (depths[i] & 1) == 1:
            var par = parent[i]
            if par >= 0 and contour_to_island[par] >= 0:
                var hpoly = contours[i].copy()
                if _signed_area_poly_2d(hpoly) > 0.0:
                    hpoly = _reverse_poly_2d(hpoly)
                islands[contour_to_island[par]].holes.append(hpoly^)
                hole_count += 1

    return (islands^, hole_count)


def _layout_ttf_text_2d(
    font_bytes: List[UInt8],
    text: String,
    cap_height: Float64,
    weight_axis: Float64,
    curve_steps: Int,
) -> _TextLayout2D:
    """Parses `.ttf`/`.otf` bytes, applies variable weight + kerning, and extracts 2D glyph islands."""
    var lay = _TextLayout2D()
    if len(font_bytes) < 12:
        lay.error_msg = "Empty or truncated font byte buffer"
        return lay^
    if not isfinite(cap_height) or cap_height <= 1.0e-6:
        lay.error_msg = "cap_height must be finite and > 1e-6"
        return lay^
    if text.byte_length() == 0:
        lay.error_msg = "Input text string must be non-empty"
        return lay^

    var font = TrueTypeFont()
    if not font.load_bytes(font_bytes.copy()):
        lay.error_msg = "Failed to parse TrueType/OpenType font: " + font.error
        return lay^

    if font.is_variable():
        _ = font.set_variation("wght", Float32(weight_axis))

    lay.font_name = _extract_font_name(font)
    var cap_fu = Float64(font.cap_height) if font.cap_height > 0 else Float64(font.units_per_em) * 0.7
    var scale = cap_height / max(1.0, cap_fu)
    var min_edge = max(1.0e-7, cap_height * 5.0e-4)

    var cps = _decode_utf8_codepoints(text)
    var pen_x = 0.0
    var prev_gid = -1
    var x_min = 1.0e300
    var x_max = -1.0e300
    var y_min = 1.0e300
    var y_max = -1.0e300

    for ci in range(len(cps)):
        var cp = cps[ci]
        var gid = font.glyph_id(cp)
        if prev_gid >= 0:
            pen_x += Float64(font.kerning(prev_gid, gid)) * scale

        var outline = font.outline(gid)
        var adv_fu = Float64(font.advance(gid))
        if adv_fu <= 0.0:
            adv_fu = Float64(outline.advance)
        if adv_fu <= 0.0:
            adv_fu = Float64(font.units_per_em) * 0.5

        if len(outline.ends) > 0 and outline.point_count() > 0:
            var contours = _extract_glyph_contours_2d(
                outline, scale, pen_x, 0.0, curve_steps, min_edge
            )
            if len(contours) > 0:
                lay.glyph_count += 1
                lay.contour_count += len(contours)
                var cls = _classify_glyph_islands(contours)
                lay.hole_count += cls[1]
                for ii in range(len(cls[0])):
                    ref isl = cls[0][ii]
                    for pi in range(len(isl.outer)):
                        var pt = isl.outer[pi]
                        x_min = min(x_min, pt.u)
                        x_max = max(x_max, pt.u)
                        y_min = min(y_min, pt.v)
                        y_max = max(y_max, pt.v)
                    lay.islands.append(isl.copy())

        pen_x += adv_fu * scale
        prev_gid = gid

    if len(lay.islands) == 0:
        lay.error_msg = "No drawable glyph contours extracted for text"
        return lay^

    # Shift x origin to 0 if leading left-side-bearing was negative so x sits in [0, width_m]
    if x_min < 0.0:
        var shift_x = -x_min
        for ii in range(len(lay.islands)):
            for pi in range(len(lay.islands[ii].outer)):
                lay.islands[ii].outer[pi] = Vec2d(
                    lay.islands[ii].outer[pi].u + shift_x, lay.islands[ii].outer[pi].v
                )
            for hi in range(len(lay.islands[ii].holes)):
                for pi in range(len(lay.islands[ii].holes[hi])):
                    lay.islands[ii].holes[hi][pi] = Vec2d(
                        lay.islands[ii].holes[hi][pi].u + shift_x, lay.islands[ii].holes[hi][pi].v
                    )
        x_max += shift_x
        pen_x += shift_x

    lay.width_m = max(pen_x, x_max)
    lay.y_min = y_min
    lay.y_max = y_max
    lay.ok = True
    return lay^


# ---------------------------------------------------------------------------
# 1. Flat Extruded Planar `TrimmedBRepSolid` Text (`ttf_text_to_brep_flat_v6`)
# ---------------------------------------------------------------------------


def _make_planar_quad_wall(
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
    """Builds a planar rectangular side wall face from 4 canonical edge IDs."""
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
            CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0), senses[k])
        )
    face.set_outer_loop(loop)
    return face^


@always_inline
def _append_unique_vertex(mut solid: TrimmedBRepSolid, p: Vec3d) -> Int:
    """Appends a fresh topological vertex in O(1) without welding distinct glyph islands."""
    var idx = len(solid.vertices)
    solid.vertices.append(p)
    return idx


def _add_flat_extruded_island(
    mut solid: TrimmedBRepSolid,
    isl: _GlyphIsland,
    extrude_depth: Float64,
    island_id: Int,
):
    """Appends one watertight planar extruded glyph island (front/back caps with inner holes + ruled walls)."""
    var n_out = len(isl.outer)
    var vb_out = List[Int](capacity=n_out)
    var vt_out = List[Int](capacity=n_out)
    for i in range(n_out):
        var p = isl.outer[i]
        vb_out.append(_append_unique_vertex(solid, Vec3d(p.u, p.v, 0.0)))
        vt_out.append(_append_unique_vertex(solid, Vec3d(p.u, p.v, extrude_depth)))

    var eb_out = List[Int](capacity=n_out)
    var et_out = List[Int](capacity=n_out)
    var ev_out = List[Int](capacity=n_out)
    for i in range(n_out):
        var j = (i + 1) % n_out
        eb_out.append(
            solid.add_edge(
                vb_out[i], vb_out[j], NurbsCurve3D.make_line(solid.vertices[vb_out[i]], solid.vertices[vb_out[j]])
            )
        )
        et_out.append(
            solid.add_edge(
                vt_out[i], vt_out[j], NurbsCurve3D.make_line(solid.vertices[vt_out[i]], solid.vertices[vt_out[j]])
            )
        )
        ev_out.append(
            solid.add_edge(
                vb_out[i], vt_out[i], NurbsCurve3D.make_line(solid.vertices[vb_out[i]], solid.vertices[vt_out[i]])
            )
        )

    var n_holes = len(isl.holes)
    var h_vb = List[List[Int]](capacity=n_holes)
    var h_vt = List[List[Int]](capacity=n_holes)
    var h_eb = List[List[Int]](capacity=n_holes)
    var h_et = List[List[Int]](capacity=n_holes)
    var h_ev = List[List[Int]](capacity=n_holes)

    for hi in range(n_holes):
        ref h = isl.holes[hi]
        var nh = len(h)
        var vb = List[Int](capacity=nh)
        var vt = List[Int](capacity=nh)
        for i in range(nh):
            var p = h[i]
            vb.append(_append_unique_vertex(solid, Vec3d(p.u, p.v, 0.0)))
            vt.append(_append_unique_vertex(solid, Vec3d(p.u, p.v, extrude_depth)))
        var eb = List[Int](capacity=nh)
        var et = List[Int](capacity=nh)
        var ev = List[Int](capacity=nh)
        for i in range(nh):
            var j = (i + 1) % nh
            eb.append(solid.add_edge(vb[i], vb[j], NurbsCurve3D.make_line(solid.vertices[vb[i]], solid.vertices[vb[j]])))
            et.append(solid.add_edge(vt[i], vt[j], NurbsCurve3D.make_line(solid.vertices[vt[i]], solid.vertices[vt[j]])))
            ev.append(solid.add_edge(vb[i], vt[i], NurbsCurve3D.make_line(solid.vertices[vb[i]], solid.vertices[vt[i]])))
        h_vb.append(vb^)
        h_vt.append(vt^)
        h_eb.append(eb^)
        h_et.append(et^)
        h_ev.append(ev^)

    # Back cap (-Z outward normal; frame x=+X, y=-Y, z=-Z so reversed outer is CCW and reversed holes are CW)
    var fr_back = Frame3d(
        Vec3d(0.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, -1.0, 0.0), Vec3d(0.0, 0.0, -1.0)
    )
    var s_back = AnalyticSurf3D.make_plane_frame(fr_back)
    var f_back = TrimmedFace(s_back, True)
    var l_back_out = UVLoop(True)
    var kb = n_out - 1
    while kb >= 0:
        var eid = eb_out[kb]
        var e = solid.edges[eid].copy()
        var uv0 = s_back.project(solid.vertices[e.v0])
        var uv1 = s_back.project(solid.vertices[e.v1])
        l_back_out.add_coedge(
            CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0), False)
        )
        kb -= 1
    f_back.set_outer_loop(l_back_out)
    for hi in range(n_holes):
        var l_h = UVLoop(False)
        var kh = len(h_eb[hi]) - 1
        while kh >= 0:
            var eid = h_eb[hi][kh]
            var e = solid.edges[eid].copy()
            var uv0 = s_back.project(solid.vertices[e.v0])
            var uv1 = s_back.project(solid.vertices[e.v1])
            l_h.add_coedge(
                CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0), False)
            )
            kh -= 1
        f_back.add_inner_loop(l_h)
    solid.faces.append(f_back^)
    solid.face_tags.append(Int32(len(solid.faces) - 1))
    solid.face_origins.append("ttf_flat:back:" + String(island_id))

    # Front cap (+Z outward normal; frame x=+X, y=+Y, z=+Z so forward outer is CCW and forward holes are CW)
    var fr_front = Frame3d(
        Vec3d(0.0, 0.0, extrude_depth),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 0.0, 1.0),
    )
    var s_front = AnalyticSurf3D.make_plane_frame(fr_front)
    var f_front = TrimmedFace(s_front, True)
    var l_front_out = UVLoop(True)
    for i in range(n_out):
        var eid = et_out[i]
        var e = solid.edges[eid].copy()
        var uv0 = s_front.project(solid.vertices[e.v0])
        var uv1 = s_front.project(solid.vertices[e.v1])
        l_front_out.add_coedge(
            CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0), True)
        )
    f_front.set_outer_loop(l_front_out)
    for hi in range(n_holes):
        var l_h = UVLoop(False)
        for i in range(len(h_et[hi])):
            var eid = h_et[hi][i]
            var e = solid.edges[eid].copy()
            var uv0 = s_front.project(solid.vertices[e.v0])
            var uv1 = s_front.project(solid.vertices[e.v1])
            l_h.add_coedge(
                CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0), True)
            )
        f_front.add_inner_loop(l_h)
    solid.faces.append(f_front^)
    solid.face_tags.append(Int32(len(solid.faces) - 1))
    solid.face_origins.append("ttf_flat:front:" + String(island_id))

    # Outer side walls
    var z_dir = Vec3d(0.0, 0.0, 1.0)
    for i in range(n_out):
        var j = (i + 1) % n_out
        var d2 = (isl.outer[j] - isl.outer[i]).normalized()
        var x_w = Vec3d(d2.u, d2.v, 0.0)
        var z_w = vec3d_normalize(x_w.cross(z_dir))
        var fr_w = Frame3d(solid.vertices[vb_out[i]], x_w, z_dir, z_w)
        var fw = _make_planar_quad_wall(
            solid, fr_w, eb_out[i], True, ev_out[j], True, et_out[i], False, ev_out[i], False
        )
        solid.faces.append(fw^)
        solid.face_tags.append(Int32(len(solid.faces) - 1))
        solid.face_origins.append("ttf_flat:wall:" + String(island_id))

    # Inner hole side walls (CW hole -> `x_w x z_dir` points INTO the hole = outward from solid!)
    for hi in range(n_holes):
        ref h = isl.holes[hi]
        var nh = len(h)
        for i in range(nh):
            var j = (i + 1) % nh
            var d2 = (h[j] - h[i]).normalized()
            var x_w = Vec3d(d2.u, d2.v, 0.0)
            var z_w = vec3d_normalize(x_w.cross(z_dir))
            var fr_w = Frame3d(solid.vertices[h_vb[hi][i]], x_w, z_dir, z_w)
            var fw = _make_planar_quad_wall(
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
            solid.face_origins.append("ttf_flat:hole_wall:" + String(island_id))


def ttf_text_to_brep_flat_v6(
    font_bytes: List[UInt8],
    text: String,
    cap_height: Float64,
    extrude_depth: Float64,
    weight_axis: Float64 = 400.0,
    curve_steps: Int = 6,
) raises -> TextBRepResult:
    """Extrudes arbitrary `.ttf`/`.otf` text into a watertight planar `TrimmedBRepSolid` with exact inner holes."""
    if not isfinite(extrude_depth) or extrude_depth <= 1.0e-7:
        return _make_failed_text_result("extrude_depth must be finite and > 1e-7")

    var lay = _layout_ttf_text_2d(font_bytes, text, cap_height, weight_axis, curve_steps)
    if not lay.ok:
        return _make_failed_text_result(lay.error_msg)

    var solid = TrimmedBRepSolid()
    for ii in range(len(lay.islands)):
        _add_flat_extruded_island(solid, lay.islands[ii], extrude_depth, ii)

    solid.ensure_face_metadata("ttf_flat")
    solid.recompute_aabbs()
    var chord_tol = min(0.01, max(1.0e-4, cap_height * 0.05))
    var mesh = tessellate_trimmed_brep_watertight(solid, chord_tol)

    var res = TextBRepResult()
    res.solid = solid^
    res.glyph_count = lay.glyph_count
    res.contour_count = lay.contour_count
    res.hole_count = lay.hole_count
    res.open_edges = mesh.open_edges
    res.non_manifold = mesh.non_manifold_edges
    res.volume = mesh.volume
    res.width_m = lay.width_m
    res.font_name = lay.font_name
    res.ok = (mesh.open_edges == 0 and mesh.non_manifold_edges == 0 and mesh.volume > 0.0)
    if not res.ok:
        res.error_msg = "Flat extruded text B-Rep failed watertight or positive-volume audit"
    return res^


# ---------------------------------------------------------------------------
# 2. Shared Curved-Surface Earcut + Conformal Subdivision Watertight Builder
# ---------------------------------------------------------------------------


def _get_or_create_edge(
    mut solid: TrimmedBRepSolid,
    mut edge_map: Dict[Int, Int],
    stride: Int,
    va: Int,
    vb: Int,
) -> Tuple[Int, Bool]:
    """Returns `(edge_id, same_sense)` for undirected canonical edge `(min(va,vb), max(va,vb))`."""
    var lo = va if va < vb else vb
    var hi = vb if va < vb else va
    var key = lo * stride + hi
    var found = edge_map.get(key)
    if found:
        return (found.value(), va == lo)
    var eid = solid.add_edge(lo, hi, NurbsCurve3D.make_line(solid.vertices[lo], solid.vertices[hi]))
    edge_map[key] = eid
    return (eid, va == lo)


def _add_planar_tri_face(
    mut solid: TrimmedBRepSolid,
    mut edge_map: Dict[Int, Int],
    stride: Int,
    va: Int,
    vb: Int,
    vc: Int,
    fallback_n: Vec3d,
    origin_tag: String,
):
    """Appends one exact planar triangular `TrimmedFace` sharing canonical edges `(va, vb, vc)`."""
    if va == vb or vb == vc or vc == va:
        return
    var pa = solid.vertices[va]
    var pb = solid.vertices[vb]
    var pc = solid.vertices[vc]
    var e1 = pb - pa
    var e2 = pc - pa
    var cr = e1.cross(e2)
    var clen = cr.length()
    var z_dir = cr * (1.0 / clen) if clen > 1.0e-18 else vec3d_normalize(fallback_n)
    if z_dir.length() <= 1.0e-12:
        z_dir = Vec3d(0.0, 0.0, 1.0)
    var x_raw = e1 - z_dir * e1.dot(z_dir)
    var x_len = x_raw.length()
    var x_dir: Vec3d
    if x_len > 1.0e-15:
        x_dir = x_raw * (1.0 / x_len)
    else:
        var ref_v = Vec3d(1.0, 0.0, 0.0) if abs(z_dir.x) < 0.9 else Vec3d(0.0, 1.0, 0.0)
        x_dir = vec3d_normalize(ref_v - z_dir * ref_v.dot(z_dir))
    var y_dir = vec3d_normalize(z_dir.cross(x_dir))

    var fr = Frame3d(pa, x_dir, y_dir, z_dir)
    var surf = AnalyticSurf3D.make_plane_frame(fr)
    var face = TrimmedFace(surf, True)
    var loop = UVLoop(True)

    var verts = Array[Int, 3](fill=0)
    verts[0] = va
    verts[1] = vb
    verts[2] = vc
    for k in range(3):
        var u0 = verts[k]
        var u1 = verts[(k + 1) % 3]
        var ec = _get_or_create_edge(solid, edge_map, stride, u0, u1)
        var eid = ec[0]
        var ss = ec[1]
        var e = solid.edges[eid].copy()
        var p0_uv = surf.project(solid.vertices[e.v0])
        var p1_uv = surf.project(solid.vertices[e.v1])
        loop.add_coedge(
            CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(p0_uv, p1_uv), 0.0, 1.0), ss)
        )

    face.set_outer_loop(loop)
    solid.faces.append(face^)
    solid.face_tags.append(Int32(len(solid.faces) - 1))
    solid.face_origins.append(origin_tag)


@always_inline
def _pt2_eq(a: Vec2d, b: Vec2d) -> Bool:
    return (a - b).length_sq() <= 1.0e-22


@always_inline
def _point_in_tri_2d(p: Vec2d, a: Vec2d, b: Vec2d, c: Vec2d) -> Bool:
    var o1 = orient2d_exact(a.u, a.v, b.u, b.v, p.u, p.v)
    var o2 = orient2d_exact(b.u, b.v, c.u, c.v, p.u, p.v)
    var o3 = orient2d_exact(c.u, c.v, a.u, a.v, p.u, p.v)
    return o1 >= -1.0e-18 and o2 >= -1.0e-18 and o3 >= -1.0e-18


def _bridge_holes_eberly_2d(
    outer_in: List[Int],
    holes_in: List[List[Int]],
    verts: List[Vec2d],
) -> List[Int]:
    """Splice CW inner holes into CCW outer loop via Eberly's visible rightmost-vertex bridge."""
    var poly = outer_in.copy()
    var n_holes = len(holes_in)
    if n_holes == 0:
        return poly^

    var hole_order = List[Int](capacity=n_holes)
    var hole_rm_idx = List[Int](capacity=n_holes)
    var hole_max_u = List[Float64](capacity=n_holes)
    for hi in range(n_holes):
        ref h = holes_in[hi]
        var best_k = 0
        var best_u = verts[h[0]].u
        for k in range(1, len(h)):
            var u = verts[h[k]].u
            if u > best_u or (u == best_u and verts[h[k]].v > verts[h[best_k]].v):
                best_u = u
                best_k = k
        hole_order.append(hi)
        hole_rm_idx.append(best_k)
        hole_max_u.append(best_u)

    # Insertion sort descending by hole_max_u
    for i in range(1, n_holes):
        var ko = hole_order[i]
        var kr = hole_rm_idx[i]
        var ku = hole_max_u[i]
        var j = i - 1
        while j >= 0 and hole_max_u[j] < ku:
            hole_order[j + 1] = hole_order[j]
            hole_rm_idx[j + 1] = hole_rm_idx[j]
            hole_max_u[j + 1] = hole_max_u[j]
            j -= 1
        hole_order[j + 1] = ko
        hole_rm_idx[j + 1] = kr
        hole_max_u[j + 1] = ku

    for ord_i in range(n_holes):
        var hi = hole_order[ord_i]
        ref h = holes_in[hi]
        var m_idx = hole_rm_idx[ord_i]
        var m_pt = verts[h[m_idx]]

        var best_x = 1.0e300
        var best_edge_a = -1
        var best_edge_b = -1
        var hit_exact_v = -1
        var np = len(poly)
        for i in range(np):
            var a_idx = i
            var b_idx = (i + 1) % np
            var pa = verts[poly[a_idx]]
            var pb = verts[poly[b_idx]]
            if abs(pa.v - m_pt.v) <= 1.0e-12 and pa.u >= m_pt.u - 1.0e-12:
                if pa.u < best_x:
                    best_x = pa.u
                    hit_exact_v = a_idx
                    best_edge_a = a_idx
                    best_edge_b = b_idx
            elif (pa.v <= m_pt.v and pb.v > m_pt.v) or (pb.v <= m_pt.v and pa.v > m_pt.v):
                var frac = (m_pt.v - pa.v) / (pb.v - pa.v)
                var xi = pa.u + frac * (pb.u - pa.u)
                if xi >= m_pt.u - 1.0e-12 and xi < best_x:
                    best_x = xi
                    hit_exact_v = -1
                    best_edge_a = a_idx
                    best_edge_b = b_idx

        var bridge_idx = 0
        if hit_exact_v >= 0:
            bridge_idx = hit_exact_v
        elif best_edge_a >= 0:
            var pa = verts[poly[best_edge_a]]
            var pb = verts[poly[best_edge_b]]
            var p_idx = best_edge_a if pa.u >= pb.u else best_edge_b
            var p_pt = verts[poly[p_idx]]
            var i_pt = Vec2d(best_x, m_pt.v)

            var chosen = p_idx
            var best_ang = 1.0e300
            var best_d2 = (p_pt - m_pt).length_sq()
            var tri_ccw = orient2d_exact(m_pt.u, m_pt.v, i_pt.u, i_pt.v, p_pt.u, p_pt.v)
            if abs(tri_ccw) > 1.0e-18:
                var ta = m_pt
                var tb = i_pt if tri_ccw > 0.0 else p_pt
                var tc = p_pt if tri_ccw > 0.0 else i_pt
                for k in range(np):
                    if k == p_idx:
                        continue
                    var r_pt = verts[poly[k]]
                    if _pt2_eq(r_pt, m_pt) or _pt2_eq(r_pt, p_pt):
                        continue
                    var prev_pt = verts[poly[(k + np - 1) % np]]
                    var next_pt = verts[poly[(k + 1) % np]]
                    if orient2d_exact(prev_pt.u, prev_pt.v, r_pt.u, r_pt.v, next_pt.u, next_pt.v) < 0.0:
                        if _point_in_tri_2d(r_pt, ta, tb, tc):
                            var ang = abs(atan2(r_pt.v - m_pt.v, r_pt.u - m_pt.u))
                            var d2 = (r_pt - m_pt).length_sq()
                            if ang < best_ang - 1.0e-12 or (abs(ang - best_ang) <= 1.0e-12 and d2 < best_d2):
                                best_ang = ang
                                best_d2 = d2
                                chosen = k
            bridge_idx = chosen
        else:
            var best_d2 = 1.0e300
            for i in range(np):
                var d2 = (verts[poly[i]] - m_pt).length_sq()
                if d2 < best_d2:
                    best_d2 = d2
                    bridge_idx = i

        var next_poly = List[Int](capacity=np + len(h) + 2)
        for i in range(bridge_idx + 1):
            next_poly.append(poly[i])
        var nh = len(h)
        for k in range(nh):
            next_poly.append(h[(m_idx + k) % nh])
        next_poly.append(h[m_idx])
        next_poly.append(poly[bridge_idx])
        for i in range(bridge_idx + 1, np):
            next_poly.append(poly[i])
        poly = next_poly^

    return poly^


def _ear_clip_ring_exact_2d(poly_in: List[Int], verts: List[Vec2d]) -> List[Int]:
    """Exact `orient2d_exact` induction-preserving ear-clipping triangulation (zero non-manifold edges)."""
    var tris = List[Int](capacity=max(3, len(poly_in) * 3))
    var ring = List[Int](capacity=len(poly_in))
    for i in range(len(poly_in)):
        if len(ring) == 0 or ring[len(ring) - 1] != poly_in[i]:
            ring.append(poly_in[i])
    if len(ring) >= 2 and ring[0] == ring[len(ring) - 1]:
        _ = ring.pop()

    var max_iters = len(ring) * 3 + 32
    var iters = 0
    while len(ring) > 3 and iters < max_iters:
        iters += 1
        # Collapse any consecutive duplicate `A, A` or zero-area bridge spur `A, B, A` cleanly
        var collapsed = True
        while collapsed and len(ring) >= 3:
            collapsed = False
            var nr = len(ring)
            for i in range(nr):
                var nxt = (i + 1) % nr
                if ring[i] == ring[nxt]:
                    var trimmed = List[Int](capacity=nr - 1)
                    for k in range(nr):
                        if k != nxt:
                            trimmed.append(ring[k])
                    ring = trimmed^
                    collapsed = True
                    break
            if collapsed or len(ring) < 3:
                continue
            nr = len(ring)
            for i in range(nr):
                var prev_i = (i + nr - 1) % nr
                var next_i = (i + 1) % nr
                if ring[prev_i] == ring[next_i]:
                    # Zero-area bridge spur `A -> B -> A`: remove `B` (at i) and second `A` (at next_i)
                    var trimmed = List[Int](capacity=max(0, nr - 2))
                    for k in range(nr):
                        if k != i and k != next_i:
                            trimmed.append(ring[k])
                    ring = trimmed^
                    collapsed = True
                    break
        if len(ring) <= 3:
            break

        var n = len(ring)
        var best_ear = -1
        var best_score = -1.0e300

        # Pass 1: strictly valid CCW ear with no other vertex inside
        for i in range(n):
            var ia = ring[(i + n - 1) % n]
            var ib = ring[i]
            var ic = ring[(i + 1) % n]
            if ia == ib or ib == ic or ic == ia:
                continue
            var pa = verts[ia]
            var pb = verts[ib]
            var pc = verts[ic]
            var area2 = orient2d_exact(pa.u, pa.v, pb.u, pb.v, pc.u, pc.v)
            if area2 <= 1.0e-18:
                continue

            var valid = True
            for j in range(n):
                var iv = ring[j]
                if iv == ia or iv == ib or iv == ic:
                    continue
                var pv = verts[iv]
                if _pt2_eq(pv, pa) or _pt2_eq(pv, pb) or _pt2_eq(pv, pc):
                    continue
                if _point_in_tri_2d(pv, pa, pb, pc):
                    valid = False
                    break
            if not valid:
                continue

            var l2 = (pb - pa).length_sq() + (pc - pb).length_sq() + (pa - pc).length_sq()
            var score = area2 / max(1.0e-24, l2)
            if score > best_score:
                best_score = score
                best_ear = i

        # Pass 2: fallback to best positive CCW ear (handles near-degenerate bridge corners cleanly)
        if best_ear < 0:
            for i in range(n):
                var ia = ring[(i + n - 1) % n]
                var ib = ring[i]
                var ic = ring[(i + 1) % n]
                if ia == ib or ib == ic or ic == ia:
                    continue
                var pa = verts[ia]
                var pb = verts[ib]
                var pc = verts[ic]
                var area2 = orient2d_exact(pa.u, pa.v, pb.u, pb.v, pc.u, pc.v)
                if area2 > best_score:
                    best_score = area2
                    best_ear = i

        if best_ear < 0:
            best_ear = 0

        var ia = ring[(best_ear + n - 1) % n]
        var ib = ring[best_ear]
        var ic = ring[(best_ear + 1) % n]
        if ia != ib and ib != ic and ic != ia:
            tris.append(ia)
            tris.append(ib)
            tris.append(ic)
        var next_ring = List[Int](capacity=n - 1)
        for i in range(n):
            if i != best_ear:
                next_ring.append(ring[i])
        ring = next_ring^

    if len(ring) == 3:
        if ring[0] != ring[1] and ring[1] != ring[2] and ring[2] != ring[0]:
            tris.append(ring[0])
            tris.append(ring[1])
            tris.append(ring[2])
    return tris^


def _triangulate_and_refine_island_2d(
    isl: _GlyphIsland, max_seg_len: Float64
) -> Tuple[List[Vec2d], List[Int], List[Int]]:
    """Ear-clips a 2D glyph island with Eberly hole bridging + `orient2d_exact`, applies conformal
    1-to-4 subdivision for curved surfaces, and returns `(verts_2d, ccw_tris, directed_boundary_edges)`."""
    var verts = List[Vec2d]()
    var outer_ring = List[Int](capacity=len(isl.outer))
    for i in range(len(isl.outer)):
        outer_ring.append(len(verts))
        verts.append(isl.outer[i])

    var hole_rings = List[List[Int]](capacity=len(isl.holes))
    for hi in range(len(isl.holes)):
        ref h = isl.holes[hi]
        var hr = List[Int](capacity=len(h))
        for i in range(len(h)):
            hr.append(len(verts))
            verts.append(h[i])
        hole_rings.append(hr^)

    var bridged = _bridge_holes_eberly_2d(outer_ring, hole_rings, verts)
    var tris = _ear_clip_ring_exact_2d(bridged, verts)

    # One conformal 1-to-4 midpoint subdivision pass if any triangle edge exceeds `max_seg_len`
    var max_edge_sq = 0.0
    var max_seg_sq = max_seg_len * max_seg_len
    var k = 0
    while k + 2 < len(tris):
        var a = verts[tris[k]]
        var b = verts[tris[k + 1]]
        var c = verts[tris[k + 2]]
        max_edge_sq = max(max_edge_sq, (b - a).length_sq())
        max_edge_sq = max(max_edge_sq, (c - b).length_sq())
        max_edge_sq = max(max_edge_sq, (a - c).length_sq())
        k += 3

    if max_edge_sq > max_seg_sq and len(tris) >= 3:
        var mid_map = Dict[Int, Int]()
        var v_stride = max(1, len(verts) * 4 + 16)
        var ref_tris = List[Int](capacity=len(tris) * 4)
        var idx = 0
        while idx + 2 < len(tris):
            var a = tris[idx]
            var b = tris[idx + 1]
            var c = tris[idx + 2]
            idx += 3

            # Helper inline lookup/create for 3 edge midpoints
            var lo0 = a if a < b else b
            var hi0 = b if a < b else a
            var k0 = lo0 * v_stride + hi0
            var mab: Int
            var f0 = mid_map.get(k0)
            if f0:
                mab = f0.value()
            else:
                mab = len(verts)
                verts.append((verts[a] + verts[b]) * 0.5)
                mid_map[k0] = mab

            var lo1 = b if b < c else c
            var hi1 = c if b < c else b
            var k1 = lo1 * v_stride + hi1
            var mbc: Int
            var f1 = mid_map.get(k1)
            if f1:
                mbc = f1.value()
            else:
                mbc = len(verts)
                verts.append((verts[b] + verts[c]) * 0.5)
                mid_map[k1] = mbc

            var lo2 = c if c < a else a
            var hi2 = a if c < a else c
            var k2 = lo2 * v_stride + hi2
            var mca: Int
            var f2 = mid_map.get(k2)
            if f2:
                mca = f2.value()
            else:
                mca = len(verts)
                verts.append((verts[c] + verts[a]) * 0.5)
                mid_map[k2] = mca

            ref_tris.append(a); ref_tris.append(mab); ref_tris.append(mca)
            ref_tris.append(mab); ref_tris.append(b); ref_tris.append(mbc)
            ref_tris.append(mca); ref_tris.append(mbc); ref_tris.append(c)
            ref_tris.append(mab); ref_tris.append(mbc); ref_tris.append(mca)
        tris = ref_tris^

    # Extract exact directed boundary half-edges `(a -> b)` whose twin `(b -> a)` does not exist in `tris`
    var nv = len(verts)
    var he_stride = nv + 1
    var he_counts = Dict[Int, Int]()
    var tk = 0
    while tk + 2 < len(tris):
        var a = tris[tk]
        var b = tris[tk + 1]
        var c = tris[tk + 2]
        tk += 3
        var e0 = a * he_stride + b
        var e1 = b * he_stride + c
        var e2 = c * he_stride + a
        var c0 = he_counts.get(e0)
        he_counts[e0] = (c0.value() + 1) if c0 else 1
        var c1 = he_counts.get(e1)
        he_counts[e1] = (c1.value() + 1) if c1 else 1
        var c2 = he_counts.get(e2)
        he_counts[e2] = (c2.value() + 1) if c2 else 1

    var boundary_edges = List[Int]()
    tk = 0
    while tk + 2 < len(tris):
        var tri_v = Array[Int, 3](fill=0)
        tri_v[0] = tris[tk]
        tri_v[1] = tris[tk + 1]
        tri_v[2] = tris[tk + 2]
        tk += 3
        for e in range(3):
            var u = tri_v[e]
            var v = tri_v[(e + 1) % 3]
            var twin_key = v * he_stride + u
            var twin_hit = he_counts.get(twin_key)
            if not twin_hit:
                boundary_edges.append(u)
                boundary_edges.append(v)

    return (verts^, tris^, boundary_edges^)


def _emit_lifted_curved_island(
    mut solid: TrimmedBRepSolid,
    lo_pts: List[Vec3d],
    hi_pts: List[Vec3d],
    surf_norms: List[Vec3d],
    tris: List[Int],
    boundary_edges: List[Int],
    tag_prefix: String,
):
    """Emits watertight top cap (`hi`), bottom cap (`lo`), and 2-tri side walls sharing canonical edges."""
    var nv = len(lo_pts)
    if nv < 3 or len(tris) < 3 or len(boundary_edges) < 6:
        return

    var v_lo = List[Int](capacity=nv)
    var v_hi = List[Int](capacity=nv)
    for k in range(nv):
        v_lo.append(_append_unique_vertex(solid, lo_pts[k]))
        v_hi.append(_append_unique_vertex(solid, hi_pts[k]))

    var stride = len(solid.vertices) + 16
    var edge_map = Dict[Int, Int]()

    # Top (`hi`, +N) and Bottom (`lo`, -N) caps
    var tk = 0
    while tk + 2 < len(tris):
        var a = tris[tk]
        var b = tris[tk + 1]
        var c = tris[tk + 2]
        tk += 3
        var n_avg = vec3d_normalize(surf_norms[a] + surf_norms[b] + surf_norms[c])
        _add_planar_tri_face(
            solid, edge_map, stride, v_hi[a], v_hi[b], v_hi[c], n_avg, tag_prefix + ":top"
        )
        _add_planar_tri_face(
            solid, edge_map, stride, v_lo[a], v_lo[c], v_lo[b], vec3d_neg(n_avg), tag_prefix + ":bot"
        )

    # Watertight 2-triangle side walls along every exact outer & hole boundary edge `(a -> b)`
    var bk = 0
    while bk + 1 < len(boundary_edges):
        var a = boundary_edges[bk]
        var b = boundary_edges[bk + 1]
        bk += 2
        var n_side = vec3d_normalize((lo_pts[b] - lo_pts[a]).cross(hi_pts[b] - lo_pts[a]))
        _add_planar_tri_face(
            solid, edge_map, stride, v_lo[a], v_lo[b], v_hi[b], n_side, tag_prefix + ":side"
        )
        _add_planar_tri_face(
            solid, edge_map, stride, v_lo[a], v_hi[b], v_hi[a], n_side, tag_prefix + ":side"
        )


# ---------------------------------------------------------------------------
# 3. Curved NURBS Body-Panel Emboss / Engrave (`emboss_ttf_text_on_nurbs_v6`)
# ---------------------------------------------------------------------------


def emboss_ttf_text_on_nurbs_v6(
    font_bytes: List[UInt8],
    text: String,
    panel: NurbsSurface3D,
    u0: Float64,
    v0: Float64,
    u_span: Float64,
    cap_height: Float64,
    emboss_height: Float64,
    weight_axis: Float64 = 400.0,
) raises -> TextBRepResult:
    """Maps `.ttf`/`.otf` lettering onto a curved `NurbsSurface3D` body panel (`+h` raised, `-h` engraved)."""
    if not isfinite(emboss_height) or abs(emboss_height) <= 1.0e-7:
        return _make_failed_text_result("emboss_height must be finite and non-zero")
    if not isfinite(u_span) or u_span <= 1.0e-7:
        return _make_failed_text_result("u_span must be finite and > 1e-7")
    if panel.num_u < 2 or panel.num_v < 2 or len(panel.ctrl_pts) != panel.num_u * panel.num_v:
        return _make_failed_text_result("Invalid NurbsSurface3D panel")

    var lay = _layout_ttf_text_2d(font_bytes, text, cap_height, weight_axis, 6)
    if not lay.ok:
        return _make_failed_text_result(lay.error_msg)

    var du = panel.domain_u()
    var dv = panel.domain_v()
    var u_start = max(du.u, min(du.v, u0))
    var v_start = max(dv.u, min(dv.v, v0))
    var ev_ref = panel.eval_d2(u_start, v_start)
    var sv_len = max(1.0e-6, ev_ref.dv.length())
    var inv_w = 1.0 / max(1.0e-9, lay.width_m)

    var solid = TrimmedBRepSolid()
    var max_seg = cap_height * 0.35
    var is_raised = emboss_height > 0.0

    for ii in range(len(lay.islands)):
        var mesh2d = _triangulate_and_refine_island_2d(lay.islands[ii], max_seg)
        var verts = mesh2d[0].copy()
        var tris = mesh2d[1].copy()
        var b_edges = mesh2d[2].copy()
        var nv = len(verts)

        var lo_pts = List[Vec3d](capacity=nv)
        var hi_pts = List[Vec3d](capacity=nv)
        var norms = List[Vec3d](capacity=nv)

        for k in range(nv):
            var p2 = verts[k]
            var u = max(du.u, min(du.v, u_start + (p2.u * inv_w) * u_span))
            var v = max(dv.u, min(dv.v, v_start + p2.v / sv_len))
            var ev = panel.eval_d2(u, v)
            var p_base = ev.p
            var p_off = ev.p + ev.normal * emboss_height
            if is_raised:
                lo_pts.append(p_base)
                hi_pts.append(p_off)
            else:
                lo_pts.append(p_off)
                hi_pts.append(p_base)
            norms.append(ev.normal)

        _emit_lifted_curved_island(
            solid, lo_pts, hi_pts, norms, tris, b_edges, "ttf_nurbs:" + String(ii)
        )

    solid.ensure_face_metadata("ttf_nurbs")
    solid.recompute_aabbs()
    var chord_tol = min(0.01, max(1.0e-4, cap_height * 0.05))
    var mesh = tessellate_trimmed_brep_watertight(solid, chord_tol)

    var res = TextBRepResult()
    res.solid = solid^
    res.glyph_count = lay.glyph_count
    res.contour_count = lay.contour_count
    res.hole_count = lay.hole_count
    res.open_edges = mesh.open_edges
    res.non_manifold = mesh.non_manifold_edges
    res.volume = mesh.volume
    res.width_m = lay.width_m
    res.font_name = lay.font_name
    res.ok = (mesh.open_edges == 0 and mesh.non_manifold_edges == 0 and mesh.volume > 0.0)
    if not res.ok:
        res.error_msg = "NURBS embossed text B-Rep failed watertight or positive-volume audit"
    return res^


# ---------------------------------------------------------------------------
# 4. Cylindrical Caliper / Hub Wrapping (`emboss_ttf_text_on_cylinder_v6`)
# ---------------------------------------------------------------------------


def emboss_ttf_text_on_cylinder_v6(
    font_bytes: List[UInt8],
    text: String,
    cyl: AnalyticSurf3D,
    theta0: Float64,
    z0: Float64,
    cap_height: Float64,
    emboss_height: Float64,
) raises -> TextBRepResult:
    """Wraps `.ttf`/`.otf` lettering directly around a cylindrical surface with exact radial normals."""
    if cyl.kind != SURFACE_CYLINDER or not isfinite(cyl.radius) or cyl.radius <= 1.0e-6:
        return _make_failed_text_result("emboss_ttf_text_on_cylinder_v6 requires a valid cylinder surface")
    if not isfinite(emboss_height) or abs(emboss_height) <= 1.0e-7:
        return _make_failed_text_result("emboss_height must be finite and non-zero")
    if cyl.radius + emboss_height <= 1.0e-6:
        return _make_failed_text_result("Engraving depth exceeds cylinder radius")

    var lay = _layout_ttf_text_2d(font_bytes, text, cap_height, 400.0, 6)
    if not lay.ok:
        return _make_failed_text_result(lay.error_msg)

    var inv_r = 1.0 / cyl.radius
    var solid = TrimmedBRepSolid()
    var max_seg = cap_height * 0.35
    var is_raised = emboss_height > 0.0

    for ii in range(len(lay.islands)):
        var mesh2d = _triangulate_and_refine_island_2d(lay.islands[ii], max_seg)
        var verts = mesh2d[0].copy()
        var tris = mesh2d[1].copy()
        var b_edges = mesh2d[2].copy()
        var nv = len(verts)

        var lo_pts = List[Vec3d](capacity=nv)
        var hi_pts = List[Vec3d](capacity=nv)
        var norms = List[Vec3d](capacity=nv)

        for k in range(nv):
            var p2 = verts[k]
            var theta = theta0 + p2.u * inv_r
            var z = z0 + p2.v
            var ev = cyl.eval_d2(theta, z)
            var p_base = ev.p
            var p_off = ev.p + ev.normal * emboss_height
            if is_raised:
                lo_pts.append(p_base)
                hi_pts.append(p_off)
            else:
                lo_pts.append(p_off)
                hi_pts.append(p_base)
            norms.append(ev.normal)

        _emit_lifted_curved_island(
            solid, lo_pts, hi_pts, norms, tris, b_edges, "ttf_cyl:" + String(ii)
        )

    solid.ensure_face_metadata("ttf_cyl")
    solid.recompute_aabbs()
    var chord_tol = min(0.01, max(1.0e-4, cap_height * 0.05))
    var mesh = tessellate_trimmed_brep_watertight(solid, chord_tol)

    var res = TextBRepResult()
    res.solid = solid^
    res.glyph_count = lay.glyph_count
    res.contour_count = lay.contour_count
    res.hole_count = lay.hole_count
    res.open_edges = mesh.open_edges
    res.non_manifold = mesh.non_manifold_edges
    res.volume = mesh.volume
    res.width_m = lay.width_m
    res.font_name = lay.font_name
    res.ok = (mesh.open_edges == 0 and mesh.non_manifold_edges == 0 and mesh.volume > 0.0)
    if not res.ok:
        res.error_msg = "Cylindrical embossed text B-Rep failed watertight or positive-volume audit"
    return res^


# ---------------------------------------------------------------------------
# 5. Dynamic Linux & Repo Font Discovery (`find_system_ttf_fonts`)
# ---------------------------------------------------------------------------


def _str_ends_with_ci(s: String, suffix: String) -> Bool:
    var sb = s.as_bytes()
    var xb = suffix.as_bytes()
    var ns = len(sb)
    var nx = len(xb)
    if ns < nx:
        return False
    for i in range(nx):
        var a = Int(sb[ns - nx + i])
        var b = Int(xb[i])
        if a >= 65 and a <= 90:
            a += 32
        if b >= 65 and b <= 90:
            b += 32
        if a != b:
            return False
    return True


def _str_contains_ci(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var nh = len(hb)
    var nn = len(nb)
    if nn == 0:
        return True
    if nh < nn:
        return False
    for i in range(nh - nn + 1):
        var matched = True
        for j in range(nn):
            var a = Int(hb[i + j])
            var b = Int(nb[j])
            if a >= 65 and a <= 90:
                a += 32
            if b >= 65 and b <= 90:
                b += 32
            if a != b:
                matched = False
                break
        if matched:
            return True
    return False


def _is_usable_latin_font(path: String) -> Bool:
    """Verifies a discovered `.ttf`/`.otf` file parses via `TrueTypeFont` and contains Latin outlines."""
    if file_size(path) < 4096:
        return False
    var data = read_bytes(path)
    if len(data) < 4096:
        return False
    var font = TrueTypeFont()
    if not font.load_bytes(data^):
        return False
    # Verify basic uppercase Latin glyphs including holed glyphs 'A', 'B', 'O', 'R'
    var req_cps = Array[Int, 4](fill=65)
    req_cps[0] = 65  # 'A'
    req_cps[1] = 66  # 'B'
    req_cps[2] = 79  # 'O'
    req_cps[3] = 82  # 'R'
    for k in range(4):
        var gid = font.glyph_id(req_cps[k])
        if gid <= 0:
            return False
        var ol = font.outline(gid)
        if len(ol.ends) < 2 or ol.point_count() < 6:
            return False
    return True


def _collect_font_candidates_in_dir(
    dir_path: String, depth: Int, mut dst: List[String], max_total: Int
):
    if depth > 3 or len(dst) >= max_total:
        return
    var entries = list_directory(dir_path)
    if len(entries) == 0:
        return
    for i in range(len(entries)):
        if len(dst) >= max_total:
            return
        var name = entries[i]
        var full = dir_path + "/" + name
        if _str_ends_with_ci(name, ".ttf") or _str_ends_with_ci(name, ".otf"):
            if (
                _str_contains_ci(name, "emoji")
                or _str_contains_ci(name, "symbol")
                or _str_contains_ci(name, "dingbat")
                or _str_contains_ci(name, "d050000l")
            ):
                continue
            dst.append(full)
        else:
            # Recurse into subdirectories (returns empty if `full` is a regular file)
            _collect_font_candidates_in_dir(full, depth + 1, dst, max_total)


def find_system_ttf_fonts() -> List[String]:
    """Discovers real, distinct, Latin-capable `.ttf`/`.otf` fonts installed on Linux or in repo assets."""
    var search_roots = List[String]()
    search_roots.append("examples/character_course/assets/fonts")
    search_roots.append("/usr/share/fonts/opentype/urw-base35")
    search_roots.append("/usr/share/fonts/truetype/dejavu")
    search_roots.append("/usr/share/fonts/truetype/liberation")
    search_roots.append("/usr/share/fonts/truetype/noto")
    search_roots.append("/usr/share/fonts/truetype")
    search_roots.append("/usr/share/fonts/opentype")
    search_roots.append("/usr/share/fonts/TTF")
    search_roots.append("/usr/share/fonts/OTF")
    search_roots.append("/usr/local/share/fonts")

    var verified = List[String]()
    var seen_paths = Dict[String, Bool]()
    var seen_names = Dict[String, Bool]()

    for ri in range(len(search_roots)):
        if len(verified) >= 12:
            break
        var cands = List[String]()
        _collect_font_candidates_in_dir(search_roots[ri], 0, cands, 32)
        var added_from_root = 0
        for ci in range(len(cands)):
            if len(verified) >= 12 or added_from_root >= 3:
                break
            var p = cands[ci]
            if seen_paths.get(p):
                continue
            seen_paths[p] = True
            if not _is_usable_latin_font(p):
                continue
            # Also avoid duplicate font family names so early entries are genuinely distinct styles
            var fbytes = read_bytes(p)
            var f = TrueTypeFont()
            if not f.load_bytes(fbytes^):
                continue
            var fname = _extract_font_name(f)
            if seen_names.get(fname):
                continue
            seen_names[fname] = True
            verified.append(p)
            added_from_root += 1

    return verified^
