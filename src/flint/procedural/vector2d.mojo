"""2D Vector CAD, SVG Path / Rational NURBS, Mask Tracer, Contour Repair & Perforated 3D Extrusion
(`flint.procedural.vector2d`).

100% Pure Mojo 1.2 (MIT/Apache-2.0 clean, zero external dependencies):
  1. `trace_mask_to_contours`: Marching-Squares contour extraction + Ramer-Douglas-Peucker
     simplification tracing outer boundaries (CCW) and inner holes (CW) directly from raster masks.
  2. `parse_svg_path` & `eval_nurbs_2d`: Standard SVG `d` path parser (`M/m/L/l/H/h/V/v/C/c/Q/q/Z/z`)
     with adaptive flatness Bezier subdivision + Cox-de Boor Rational NURBS evaluator.
  3. `triangulate_polygon_with_holes`, `offset_polygon_2d` & `extrude_profile_with_holes`:
     Bridge-cut hole triangulation + mitered 2D offset + watertight perforated 3D extrusion.
  4. `audit_and_repair_contour`: Duplicate/spike pruning, winding normalization & self-intersection lint.
"""
from std.collections import Dict, List
from std.math import abs, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


# ---------------------------------------------------------------------------
# 1. 2D Contour Helpers, Winding, Audit & Auto-Repair
# ---------------------------------------------------------------------------


def signed_area_2d(poly: List[Vec2]) -> Float32:
    var n = len(poly)
    if n < 3:
        return Float32(0.0)
    var acc = Float64(0.0)
    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        acc += Float64(a.x) * Float64(b.y) - Float64(b.x) * Float64(a.y)
    return Float32(acc * 0.5)


def reverse_poly(poly: List[Vec2]) -> List[Vec2]:
    var n = len(poly)
    var out = List[Vec2](capacity=n)
    for i in range(n):
        out.append(poly[n - 1 - i])
    return out^


def _seg_strict_cross(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Bool:
    var abx = b.x - a.x; var aby = b.y - a.y
    var o1 = abx * (c.y - a.y) - aby * (c.x - a.x)
    var o2 = abx * (d.y - a.y) - aby * (d.x - a.x)
    if (o1 >= Float32(-1.0e-6) and o2 >= Float32(-1.0e-6)) or (o1 <= Float32(1.0e-6) and o2 <= Float32(1.0e-6)):
        return False
    var cdx = d.x - c.x; var cdy = d.y - c.y
    var o3 = cdx * (a.y - c.y) - cdy * (a.x - c.x)
    var o4 = cdx * (b.y - c.y) - cdy * (b.x - c.x)
    if (o3 >= Float32(-1.0e-6) and o4 >= Float32(-1.0e-6)) or (o3 <= Float32(1.0e-6) and o4 <= Float32(1.0e-6)):
        return False
    return True


def count_self_intersections(poly: List[Vec2]) -> Int:
    var n = len(poly)
    if n < 4:
        return 0
    var hits = 0
    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _seg_strict_cross(a, b, poly[j], poly[(j + 1) % n]):
                hits += 1
    return hits


struct ContourAuditReport(Copyable, ImplicitlyCopyable, Movable):
    var valid: Bool
    var original_verts: Int
    var repaired_verts: Int
    var removed_duplicates: Int
    var removed_collinear: Int
    var flipped_winding: Bool
    var self_intersections: Int
    var area: Float32

    def __init__(out self):
        self.valid = False
        self.original_verts = 0
        self.repaired_verts = 0
        self.removed_duplicates = 0
        self.removed_collinear = 0
        self.flipped_winding = False
        self.self_intersections = 0
        self.area = 0.0

    def to_json(self) -> String:
        return (
            "{\"valid\":"
            + ("true" if self.valid else "false")
            + ",\"verts\":"
            + String(self.repaired_verts)
            + ",\"dups_removed\":"
            + String(self.removed_duplicates)
            + ",\"self_intersections\":"
            + String(self.self_intersections)
            + ",\"area\":"
            + String(self.area)
            + "}"
        )


def audit_and_repair_contour(
    poly_in: List[Vec2], expect_ccw: Bool = True, eps: Float32 = 1.0e-5
) -> Tuple[List[Vec2], ContourAuditReport]:
    """Removes duplicate/zero-length edges & collinear spikes, fixes winding, untangles simple
    2-opt bow-tie edge crossings, and reports contour validity."""
    var rep = ContourAuditReport()
    rep.original_verts = len(poly_in)
    var eps2 = eps * eps

    # 1. Deduplicate consecutive identical points (including wrap-around)
    var dedup = List[Vec2](capacity=len(poly_in))
    for i in range(len(poly_in)):
        var p = poly_in[i]
        if len(dedup) > 0 and (p - dedup[len(dedup) - 1]).length_squared() <= eps2:
            rep.removed_duplicates += 1
            continue
        dedup.append(p)
    while len(dedup) > 1 and (dedup[len(dedup) - 1] - dedup[0]).length_squared() <= eps2:
        _ = dedup.pop()
        rep.removed_duplicates += 1

    # 2. Remove strictly collinear vertices
    var clean = List[Vec2](capacity=len(dedup))
    var dn = len(dedup)
    if dn >= 3:
        for i in range(dn):
            var prev = dedup[(i + dn - 1) % dn]
            var cur = dedup[i]
            var nxt = dedup[(i + 1) % dn]
            var e1 = (cur - prev).length()
            var e2 = (nxt - cur).length()
            var cross_v = abs((cur.x - prev.x) * (nxt.y - cur.y) - (cur.y - prev.y) * (nxt.x - cur.x))
            if cross_v <= eps * max(Float32(1.0e-4), e1 * e2):
                rep.removed_collinear += 1
                continue
            clean.append(cur)
    else:
        clean = dedup.copy()

    # 3. 2-opt untangle simple bow-tie self-intersections (up to 8 passes)
    for _ in range(8):
        var cn = len(clean)
        var fixed_any = False
        for i in range(cn):
            for j in range(i + 2, cn):
                if i == 0 and j == cn - 1:
                    continue
                if _seg_strict_cross(clean[i], clean[(i + 1) % cn], clean[j], clean[(j + 1) % cn]):
                    # Reverse sub-segment [i+1 .. j]
                    var lo = i + 1
                    var hi = j
                    while lo < hi:
                        var tmp = clean[lo]
                        clean[lo] = clean[hi]
                        clean[hi] = tmp
                        lo += 1
                        hi -= 1
                    fixed_any = True
                    break
            if fixed_any:
                break
        if not fixed_any:
            break

    # 4. Enforce requested winding (CCW for outer boundary, CW for hole)
    var area = signed_area_2d(clean)
    if (expect_ccw and area < Float32(0.0)) or (not expect_ccw and area > Float32(0.0)):
        clean = reverse_poly(clean)
        area = -area
        rep.flipped_winding = True

    rep.repaired_verts = len(clean)
    rep.area = area
    rep.self_intersections = count_self_intersections(clean)
    rep.valid = rep.repaired_verts >= 3 and abs(area) > Float32(1.0e-6) and rep.self_intersections == 0
    return (clean^, rep)


# ---------------------------------------------------------------------------
# 2. Ramer-Douglas-Peucker & Marching-Squares Raster Mask Tracer
# ---------------------------------------------------------------------------


def _pt_seg_dist2(p: Vec2, a: Vec2, b: Vec2) -> Float32:
    var ab = b - a
    var l2 = ab.length_squared()
    if l2 <= Float32(1.0e-10):
        return (p - a).length_squared()
    var t = max(Float32(0.0), min(Float32(1.0), ((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / l2))
    var q = a + ab * t
    return (p - q).length_squared()


def simplify_rdp(pts: List[Vec2], tolerance: Float32) -> List[Vec2]:
    """Iterative Ramer-Douglas-Peucker simplification for closed or open 2D contours."""
    var n = len(pts)
    if n <= 3 or tolerance <= Float32(0.0):
        return pts.copy()
    var keep = List[Bool](length=n, fill=False)
    keep[0] = True
    keep[n - 1] = True
    var stack_lo = List[Int]()
    var stack_hi = List[Int]()
    stack_lo.append(0)
    stack_hi.append(n - 1)
    var tol2 = tolerance * tolerance

    while len(stack_lo) > 0:
        var lo = stack_lo.pop()
        var hi = stack_hi.pop()
        var best_i = -1
        var best_d2 = Float32(-1.0)
        for i in range(lo + 1, hi):
            var d2 = _pt_seg_dist2(pts[i], pts[lo], pts[hi])
            if d2 > best_d2:
                best_d2 = d2
                best_i = i
        if best_i > lo and best_d2 > tol2:
            keep[best_i] = True
            stack_lo.append(lo); stack_hi.append(best_i)
            stack_lo.append(best_i); stack_hi.append(hi)

    var out = List[Vec2](capacity=n)
    for i in range(n):
        if keep[i]:
            out.append(pts[i])
    return out^


struct TracedContours(Copyable, Movable):
    var outers: List[List[Vec2]]
    var holes: List[List[Vec2]]

    def __init__(out self):
        self.outers = List[List[Vec2]]()
        self.holes = List[List[Vec2]]()


def trace_mask_to_contours(
    mask: List[UInt8],
    w: Int,
    h: Int,
    threshold: UInt8 = 128,
    simplify_eps: Float32 = 0.75,
) -> TracedContours:
    """Extracts vector boundary loops from a raster mask via pixel-grid directed-edge tracing
    + RDP simplification, separating CCW outer contours from CW inner holes!"""
    var out = TracedContours()
    if w <= 0 or h <= 0 or len(mask) < w * h:
        return out^

    # Collect directed boundary unit edges around foreground pixels in Y-up coordinate space.
    # Foreground pixel (x, y) occupies [x, x+1] x [h-1-y, h-y]: CCW boundary around foreground!
    var stride = w + 1
    var next_edges = Dict[Int, List[Int]]()
    var starts = List[Int]()

    for py in range(h):
        for px in range(w):
            if mask[py * w + px] < threshold:
                continue
            var y_bot = h - 1 - py
            var y_top = h - py
            # Bottom edge (left->right) if pixel below (py+1) is empty
            if py + 1 >= h or mask[(py + 1) * w + px] < threshold:
                var a = y_bot * stride + px
                var b = y_bot * stride + (px + 1)
                if a not in next_edges:
                    next_edges[a] = List[Int]()
                var lst = next_edges.get(a, List[Int]())
                lst.append(b)
                next_edges[a] = lst^
                starts.append(a)
            # Right edge (bot->top) if pixel right (px+1) is empty
            if px + 1 >= w or mask[py * w + (px + 1)] < threshold:
                var a = y_bot * stride + (px + 1)
                var b = y_top * stride + (px + 1)
                if a not in next_edges:
                    next_edges[a] = List[Int]()
                var lst = next_edges.get(a, List[Int]())
                lst.append(b)
                next_edges[a] = lst^
                starts.append(a)
            # Top edge (right->left) if pixel above (py-1) is empty
            if py == 0 or mask[(py - 1) * w + px] < threshold:
                var a = y_top * stride + (px + 1)
                var b = y_top * stride + px
                if a not in next_edges:
                    next_edges[a] = List[Int]()
                var lst = next_edges.get(a, List[Int]())
                lst.append(b)
                next_edges[a] = lst^
                starts.append(a)
            # Left edge (top->bot) if pixel left (px-1) is empty
            if px == 0 or mask[py * w + (px - 1)] < threshold:
                var a = y_top * stride + px
                var b = y_bot * stride + px
                if a not in next_edges:
                    next_edges[a] = List[Int]()
                var lst = next_edges.get(a, List[Int]())
                lst.append(b)
                next_edges[a] = lst^
                starts.append(a)

    var used = Dict[UInt64, Bool]()
    for si in range(len(starts)):
        var start_v = starts[si]
        if start_v not in next_edges:
            continue
        var cands = next_edges.get(start_v, List[Int]())
        for ci in range(len(cands)):
            var first_nxt = cands[ci]
            var ek0 = (UInt64(start_v) << UInt64(32)) | UInt64(first_nxt)
            if ek0 in used:
                continue
            var loop = List[Vec2]()
            var cur = start_v
            var nxt = first_nxt
            var iteration_guard = 0
            while iteration_guard < w * h * 4:
                iteration_guard += 1
                var ek = (UInt64(cur) << UInt64(32)) | UInt64(nxt)
                used[ek] = True
                loop.append(Vec2(Float32(cur % stride), Float32(cur // stride)))
                cur = nxt
                if cur == start_v:
                    break
                var nl = next_edges.get(cur, List[Int]())
                var picked = -1
                for ni in range(len(nl)):
                    var ek2 = (UInt64(cur) << UInt64(32)) | UInt64(nl[ni])
                    if ek2 not in used:
                        picked = nl[ni]
                        break
                if picked < 0:
                    break
                nxt = picked

            if len(loop) >= 3:
                var area0 = signed_area_2d(loop)
                var simp = simplify_rdp(loop, simplify_eps)
                if len(simp) >= 3:
                    var is_outer = area0 > Float32(0.0)
                    var rep = audit_and_repair_contour(simp, expect_ccw=is_outer)
                    if rep[1].valid:
                        if is_outer:
                            out.outers.append(rep[0].copy())
                        else:
                            out.holes.append(rep[0].copy())
    return out^


# ---------------------------------------------------------------------------
# 3. SVG Path Parser & Cox-de Boor Rational NURBS 2D Evaluator
# ---------------------------------------------------------------------------


def _subdiv_cubic(
    p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, tol: Float32, depth: Int, mut out: List[Vec2]
):
    var d1 = _pt_seg_dist2(p1, p0, p3)
    var d2 = _pt_seg_dist2(p2, p0, p3)
    if depth >= 8 or (d1 <= tol * tol and d2 <= tol * tol):
        out.append(p3)
        return
    var p01 = (p0 + p1) * Float32(0.5)
    var p12 = (p1 + p2) * Float32(0.5)
    var p23 = (p2 + p3) * Float32(0.5)
    var p012 = (p01 + p12) * Float32(0.5)
    var p123 = (p12 + p23) * Float32(0.5)
    var mid = (p012 + p123) * Float32(0.5)
    _subdiv_cubic(p0, p01, p012, mid, tol, depth + 1, out)
    _subdiv_cubic(mid, p123, p23, p3, tol, depth + 1, out)


def _subdiv_quad(p0: Vec2, p1: Vec2, p2: Vec2, tol: Float32, depth: Int, mut out: List[Vec2]):
    var d1 = _pt_seg_dist2(p1, p0, p2)
    if depth >= 8 or d1 <= tol * tol:
        out.append(p2)
        return
    var p01 = (p0 + p1) * Float32(0.5)
    var p12 = (p1 + p2) * Float32(0.5)
    var mid = (p01 + p12) * Float32(0.5)
    _subdiv_quad(p0, p01, mid, tol, depth + 1, out)
    _subdiv_quad(mid, p12, p2, tol, depth + 1, out)


def _is_num_start(b: UInt8) -> Bool:
    return (b >= UInt8(48) and b <= UInt8(57)) or b == UInt8(45) or b == UInt8(43) or b == UInt8(46)


def _skip_sep(bytes: Span[UInt8, ...], mut pos: Int):
    var n = len(bytes)
    while pos < n and (bytes[pos] == UInt8(32) or bytes[pos] == UInt8(44) or bytes[pos] == UInt8(9) or bytes[pos] == UInt8(10) or bytes[pos] == UInt8(13)):
        pos += 1


def _read_f32(bytes: Span[UInt8, ...], mut pos: Int) -> Tuple[Bool, Float32]:
    _skip_sep(bytes, pos)
    var n = len(bytes)
    if pos >= n or not _is_num_start(bytes[pos]):
        return (False, Float32(0.0))
    var start = pos
    if bytes[pos] == UInt8(45) or bytes[pos] == UInt8(43):
        pos += 1
    var saw_dot = False
    while pos < n:
        var b = bytes[pos]
        if b >= UInt8(48) and b <= UInt8(57):
            pos += 1
        elif b == UInt8(46) and not saw_dot:
            saw_dot = True
            pos += 1
        else:
            break
    var buf = List[UInt8](capacity=pos - start)
    for i in range(start, pos):
        buf.append(bytes[i])
    var s = String(unsafe_from_utf8=buf)
    try:
        return (True, Float32(Float64(s)))
    except:
        return (False, Float32(0.0))


def parse_svg_path(d: String, flatness_tol: Float32 = 0.02) -> List[List[Vec2]]:
    """Parses standard SVG `d` path strings (`M/m/L/l/H/h/V/v/C/c/Q/q/Z/z`) with adaptive
    De Casteljau Bezier subdivision into 2D polygon subpaths."""
    var subpaths = List[List[Vec2]]()
    var cur_path = List[Vec2]()
    var bytes = d.as_bytes()
    var n = len(bytes)
    var pos = 0
    var cmd = UInt8(0)
    var cur = Vec2(0.0, 0.0)
    var sub_start = Vec2(0.0, 0.0)

    while pos < n:
        _skip_sep(bytes, pos)
        if pos >= n:
            break
        var b = bytes[pos]
        var is_alpha = (b >= UInt8(65) and b <= UInt8(90)) or (b >= UInt8(97) and b <= UInt8(122))
        if is_alpha:
            cmd = b
            pos += 1
        elif cmd == UInt8(0):
            break

        if cmd == UInt8(90) or cmd == UInt8(122):  # Z / z
            if len(cur_path) >= 3:
                subpaths.append(cur_path.copy())
            cur_path = List[Vec2]()
            cur = sub_start
            cmd = UInt8(0)
            continue

        var rel = cmd >= UInt8(97)
        var ucmd = cmd - UInt8(32) if rel else cmd

        if ucmd == UInt8(77):  # M / m
            var rx = _read_f32(bytes, pos)
            var ry = _read_f32(bytes, pos)
            if not rx[0] or not ry[0]:
                break
            if len(cur_path) >= 3:
                subpaths.append(cur_path.copy())
            cur_path = List[Vec2]()
            cur = Vec2(cur.x + rx[1], cur.y + ry[1]) if rel else Vec2(rx[1], ry[1])
            sub_start = cur
            cur_path.append(cur)
            cmd = UInt8(108) if rel else UInt8(76)  # Subsequent coords are implicit L/l
        elif ucmd == UInt8(76):  # L / l
            var rx = _read_f32(bytes, pos)
            var ry = _read_f32(bytes, pos)
            if not rx[0] or not ry[0]:
                break
            cur = Vec2(cur.x + rx[1], cur.y + ry[1]) if rel else Vec2(rx[1], ry[1])
            cur_path.append(cur)
        elif ucmd == UInt8(72):  # H / h
            var rx = _read_f32(bytes, pos)
            if not rx[0]:
                break
            cur = Vec2(cur.x + rx[1], cur.y) if rel else Vec2(rx[1], cur.y)
            cur_path.append(cur)
        elif ucmd == UInt8(86):  # V / v
            var ry = _read_f32(bytes, pos)
            if not ry[0]:
                break
            cur = Vec2(cur.x, cur.y + ry[1]) if rel else Vec2(cur.x, ry[1])
            cur_path.append(cur)
        elif ucmd == UInt8(67):  # C / c (cubic Bezier)
            var x1 = _read_f32(bytes, pos); var y1 = _read_f32(bytes, pos)
            var x2 = _read_f32(bytes, pos); var y2 = _read_f32(bytes, pos)
            var x3 = _read_f32(bytes, pos); var y3 = _read_f32(bytes, pos)
            if not x3[0] or not y3[0]:
                break
            var p1 = Vec2(cur.x + x1[1], cur.y + y1[1]) if rel else Vec2(x1[1], y1[1])
            var p2 = Vec2(cur.x + x2[1], cur.y + y2[1]) if rel else Vec2(x2[1], y2[1])
            var p3 = Vec2(cur.x + x3[1], cur.y + y3[1]) if rel else Vec2(x3[1], y3[1])
            _subdiv_cubic(cur, p1, p2, p3, flatness_tol, 0, cur_path)
            cur = p3
        elif ucmd == UInt8(81):  # Q / q (quadratic Bezier)
            var x1 = _read_f32(bytes, pos); var y1 = _read_f32(bytes, pos)
            var x2 = _read_f32(bytes, pos); var y2 = _read_f32(bytes, pos)
            if not x2[0] or not y2[0]:
                break
            var p1 = Vec2(cur.x + x1[1], cur.y + y1[1]) if rel else Vec2(x1[1], y1[1])
            var p2 = Vec2(cur.x + x2[1], cur.y + y2[1]) if rel else Vec2(x2[1], y2[1])
            _subdiv_quad(cur, p1, p2, flatness_tol, 0, cur_path)
            cur = p2
        else:
            pos += 1

    if len(cur_path) >= 3:
        subpaths.append(cur_path^)
    return subpaths^


def _nurbs_basis(i: Int, p: Int, u: Float32, knots: List[Float32]) -> Float32:
    if p == 0:
        if u >= knots[i] and u < knots[i + 1]:
            return Float32(1.0)
        return Float32(0.0)
    var left = Float32(0.0)
    var d1 = knots[i + p] - knots[i]
    if abs(d1) > Float32(1.0e-7):
        left = ((u - knots[i]) / d1) * _nurbs_basis(i, p - 1, u, knots)
    var right = Float32(0.0)
    var d2 = knots[i + p + 1] - knots[i + 1]
    if abs(d2) > Float32(1.0e-7):
        right = ((knots[i + p + 1] - u) / d2) * _nurbs_basis(i + 1, p - 1, u, knots)
    return left + right


def eval_nurbs_2d(
    ctrl_pts: List[Vec2],
    weights: List[Float32],
    knots: List[Float32],
    degree: Int,
    samples: Int = 32,
) -> List[Vec2]:
    """Exact Cox-de Boor Rational NURBS 2D curve evaluator (supports exact circular arcs,
    ellipses, conics & CAD splines)."""
    var n = len(ctrl_pts)
    var out = List[Vec2]()
    if n == 0 or degree < 1 or len(knots) < n + degree + 1 or samples < 2:
        return out^

    var u_min = knots[degree]
    var u_max = knots[n]
    for s in range(samples):
        var t = Float32(s) / Float32(samples - 1)
        var u = u_min + (u_max - u_min) * t
        if s == samples - 1:
            u = u_max - Float32(1.0e-5)
        var num = Vec2(0.0, 0.0)
        var den = Float32(0.0)
        for i in range(n):
            var b = _nurbs_basis(i, degree, u, knots)
            var w = weights[i] if i < len(weights) else Float32(1.0)
            var bw = b * w
            num = num + ctrl_pts[i] * bw
            den += bw
        if abs(den) > Float32(1.0e-7):
            out.append(num * (Float32(1.0) / den))
        else:
            out.append(ctrl_pts[n - 1])
    return out^


# ---------------------------------------------------------------------------
# 4. 2D Polygon Offset, Hole-Bridge Triangulation & Watertight Perforated 3D Extrusion
# ---------------------------------------------------------------------------


def offset_polygon_2d(
    poly: List[Vec2], delta: Float32, miter_limit: Float32 = 3.0
) -> List[Vec2]:
    """Computes an outward (`delta > 0`) or inward (`delta < 0`) miter-clamped 2D offset of a CCW polygon."""
    var n = len(poly)
    if n < 3:
        return poly.copy()
    var out = List[Vec2](capacity=n)
    for i in range(n):
        var prev = poly[(i + n - 1) % n]
        var cur = poly[i]
        var nxt = poly[(i + 1) % n]
        var e1 = cur - prev
        var e2 = nxt - cur
        var l1 = max(Float32(1.0e-6), e1.length())
        var l2 = max(Float32(1.0e-6), e2.length())
        # Rightward outward normal for CCW edges: (dy, -dx)
        var n1 = Vec2(e1.y / l1, -e1.x / l1)
        var n2 = Vec2(e2.y / l2, -e2.x / l2)
        var bis = n1 + n2
        var bl = bis.length()
        if bl < Float32(1.0e-5):
            out.append(cur + n1 * delta)
        else:
            bis = bis * (Float32(1.0) / bl)
            var cos_half = max(Float32(1.0) / miter_limit, bis.x * n1.x + bis.y * n1.y)
            out.append(cur + bis * (delta / cos_half))
    return out^


def _merge_hole_into_outer(outer: List[Vec2], hole_in: List[Vec2]) -> List[Vec2]:
    """Merges a CW inner hole into a CCW outer contour via a valid visibility bridge cut."""
    var hole = hole_in.copy()
    if signed_area_2d(hole) > Float32(0.0):
        hole = reverse_poly(hole)
    var hn = len(hole)
    var on = len(outer)
    if hn < 3 or on < 3:
        return outer.copy()

    # Find rightmost vertex of the hole (`m_idx`)
    var m_idx = 0
    for i in range(1, hn):
        if hole[i].x > hole[m_idx].x:
            m_idx = i
    var m_pt = hole[m_idx]

    # Pick closest visible outer vertex to `m_pt` with `outer[i].x >= m_pt.x - eps` (fallback: closest overall)
    var best_o = -1
    var best_d2 = Float32(1.0e30)
    for pass_i in range(2):
        for oi in range(on):
            var op = outer[oi]
            if pass_i == 0 and op.x < m_pt.x - Float32(1.0e-4):
                continue
            # Check bridge segment `m_pt -> op` does not cross any outer or hole edge
            var blocked = False
            for k in range(on):
                var k2 = (k + 1) % on
                if k == oi or k2 == oi:
                    continue
                if _seg_strict_cross(m_pt, op, outer[k], outer[k2]):
                    blocked = True
                    break
            if not blocked:
                for k in range(hn):
                    var k2 = (k + 1) % hn
                    if k == m_idx or k2 == m_idx:
                        continue
                    if _seg_strict_cross(m_pt, op, hole[k], hole[k2]):
                        blocked = True
                        break
            if not blocked:
                var d2 = (op - m_pt).length_squared()
                if d2 < best_d2:
                    best_d2 = d2
                    best_o = oi
        if best_o >= 0:
            break

    if best_o < 0:
        best_o = 0

    # Splice: outer[0..best_o] -> hole[m_idx..m_idx] -> outer[best_o..end]
    var merged = List[Vec2](capacity=on + hn + 2)
    for i in range(best_o + 1):
        merged.append(outer[i])
    for k in range(hn + 1):
        merged.append(hole[(m_idx + k) % hn])
    for i in range(best_o, on):
        merged.append(outer[i])
    return merged^


def _orient2d_f64(a: Vec2, b: Vec2, c: Vec2) -> Float64:
    return Float64(b.x - a.x) * Float64(c.y - a.y) - Float64(b.y - a.y) * Float64(c.x - a.x)


def _pt_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> Bool:
    var o1 = _orient2d_f64(a, b, p)
    var o2 = _orient2d_f64(b, c, p)
    var o3 = _orient2d_f64(c, a, p)
    return o1 >= -1.0e-9 and o2 >= -1.0e-9 and o3 >= -1.0e-9


def _ear_clip_bridge_ccw(pts: List[Vec2]) -> List[Int]:
    """Bridge-cut-safe 2D ear-clipper (ignores coincident duplicate bridge vertices at a/b/c)."""
    var n = len(pts)
    var out = List[Int]()
    if n < 3:
        return out^
    var avail = List[Int](capacity=n)
    for i in range(n):
        avail.append(i)

    var iteration_guard = 0
    while len(avail) > 3 and iteration_guard < n * n + 16:
        var m = len(avail)
        var clipped = False
        for pass_i in range(2):
            var min_cr = 1.0e-9 if pass_i == 0 else -1.0e-12
            for k in range(m):
                var ip = avail[(k + m - 1) % m]
                var ic = avail[k]
                var inx = avail[(k + 1) % m]
                var a = pts[ip]; var b = pts[ic]; var c = pts[inx]
                if _orient2d_f64(a, b, c) <= min_cr:
                    continue
                var blocked = False
                for j in range(m):
                    var vj = avail[j]
                    if vj == ip or vj == ic or vj == inx:
                        continue
                    var pv = pts[vj]
                    # Skip duplicate bridge-cut copies sitting on triangle corners a, b, or c
                    if (
                        (pv - a).length_squared() < Float32(1.0e-9)
                        or (pv - b).length_squared() < Float32(1.0e-9)
                        or (pv - c).length_squared() < Float32(1.0e-9)
                    ):
                        continue
                    if _pt_in_tri_2d(pv, a, b, c):
                        blocked = True
                        break
                if not blocked:
                    out.append(ip); out.append(ic); out.append(inx)
                    var nxt = List[Int](capacity=m - 1)
                    for j in range(m):
                        if j != k:
                            nxt.append(avail[j])
                    avail = nxt^
                    clipped = True
                    break
            if clipped:
                break
        if not clipped:
            break
        iteration_guard += 1

    if len(avail) == 3:
        out.append(avail[0]); out.append(avail[1]); out.append(avail[2])
    return out^


def triangulate_polygon_with_holes(
    outer_in: List[Vec2], holes_in: List[List[Vec2]]
) -> Tuple[List[Vec2], List[Int]]:
    """Bridge-cuts all CW holes into the CCW outer polygon (ordered rightmost-hole first) and
    triangulates via bridge-safe ear clipping."""
    var poly = outer_in.copy()
    if signed_area_2d(poly) < Float32(0.0):
        poly = reverse_poly(poly)

    var nh = len(holes_in)
    if nh > 0:
        # Sort holes descending by their maximum X coordinate (guarantees visibility to outer!)
        var h_order = List[Int](capacity=nh)
        var h_max_x = List[Float32](capacity=nh)
        for hi in range(nh):
            h_order.append(hi)
            var mx = Float32(-1.0e30)
            for vi in range(len(holes_in[hi])):
                if holes_in[hi][vi].x > mx:
                    mx = holes_in[hi][vi].x
            h_max_x.append(mx)
        for i in range(1, nh):
            var key = h_order[i]
            var kv = h_max_x[key]
            var j = i - 1
            while j >= 0 and h_max_x[h_order[j]] < kv:
                h_order[j + 1] = h_order[j]
                j -= 1
            h_order[j + 1] = key
        for i in range(nh):
            poly = _merge_hole_into_outer(poly, holes_in[h_order[i]])

    var tris = _ear_clip_bridge_ccw(poly)
    return (poly^, tris^)


def extrude_profile_with_holes(
    outer_in: List[Vec2],
    holes_in: List[List[Vec2]],
    depth: Float32 = 0.2,
) -> NativeMesh:
    """Extrudes a 2D outer contour + arbitrary inner holes along Z in `[0, depth]` into a
    watertight, welded, outward-normal 3D `NativeMesh` (ideal for Gothic tracery, grates,
    faceplates, brackets & 3D emblems)."""
    var mesh = NativeMesh()
    var outer = outer_in.copy()
    if signed_area_2d(outer) < Float32(0.0):
        outer = reverse_poly(outer)
    var holes = List[List[Vec2]](capacity=len(holes_in))
    for hi in range(len(holes_in)):
        var h = holes_in[hi].copy()
        if signed_area_2d(h) > Float32(0.0):
            h = reverse_poly(h)
        if len(h) >= 3:
            holes.append(h^)

    var tri_res = triangulate_polygon_with_holes(outer, holes)
    var merged_pts = tri_res[0].copy()
    var cap_tris = tri_res[1].copy()
    if len(cap_tris) < 3:
        return mesh^

    # Build deduplicated welded 2D vertex ring table: outer + all holes, then map merged_pts -> welded ids
    var base_pts = List[Vec2]()
    var outer_start = 0
    var on = len(outer)
    for i in range(on):
        base_pts.append(outer[i])
    var hole_starts = List[Int]()
    var hole_lens = List[Int]()
    for hi in range(len(holes)):
        hole_starts.append(len(base_pts))
        hole_lens.append(len(holes[hi]))
        for i in range(len(holes[hi])):
            base_pts.append(holes[hi][i])

    var nb = len(base_pts)
    # Front (z = depth) = [0..nb-1], Back (z = 0) = [nb..2*nb-1]
    for side in range(2):
        var z = depth if side == 0 else Float32(0.0)
        for i in range(nb):
            mesh.positions.append(base_pts[i].x)
            mesh.positions.append(base_pts[i].y)
            mesh.positions.append(z)
            mesh.texcoords.append(base_pts[i].x)
            mesh.texcoords.append(base_pts[i].y)

    # Map merged_pts indices -> welded base_pts indices
    var m_to_b = List[Int](capacity=len(merged_pts))
    for mi in range(len(merged_pts)):
        var p = merged_pts[mi]
        var best_i = 0
        var best_d2 = Float32(1.0e30)
        for bi in range(nb):
            var d2 = (base_pts[bi] - p).length_squared()
            if d2 < best_d2:
                best_d2 = d2
                best_i = bi
        m_to_b.append(best_i)

    # Emit front cap (+Z, CCW) and back cap (-Z, CW)
    var n_ct = len(cap_tris) // 3
    for t in range(n_ct):
        var i0 = m_to_b[cap_tris[t * 3]]
        var i1 = m_to_b[cap_tris[t * 3 + 1]]
        var i2 = m_to_b[cap_tris[t * 3 + 2]]
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        mesh.indices.append(i0); mesh.indices.append(i1); mesh.indices.append(i2)
        mesh.indices.append(nb + i0); mesh.indices.append(nb + i2); mesh.indices.append(nb + i1)

    # Emit outer wall loop (CCW outer -> outward normal)
    for i in range(on):
        var a = outer_start + i
        var b = outer_start + ((i + 1) % on)
        mesh.indices.append(a); mesh.indices.append(nb + a); mesh.indices.append(nb + b)
        mesh.indices.append(a); mesh.indices.append(nb + b); mesh.indices.append(b)

    # Emit every inner hole wall loop (CW hole -> inward-facing hole wall normal!)
    for hi in range(len(hole_starts)):
        var hs = hole_starts[hi]
        var hl = hole_lens[hi]
        for i in range(hl):
            var a = hs + i
            var b = hs + ((i + 1) % hl)
            mesh.indices.append(a); mesh.indices.append(nb + a); mesh.indices.append(nb + b)
            mesh.indices.append(a); mesh.indices.append(nb + b); mesh.indices.append(b)

    # Recompute smooth outward vertex normals
    var vc = nb * 2
    mesh.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
    for f in range(len(mesh.indices) // 3):
        var i0 = mesh.indices[f * 3]; var i1 = mesh.indices[f * 3 + 1]; var i2 = mesh.indices[f * 3 + 2]
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var fn_vec = (p1 - p0).cross(p2 - p0)
        for k in range(3):
            var vi = i0 if k == 0 else (i1 if k == 1 else i2)
            mesh.normals[vi * 3] += fn_vec.x
            mesh.normals[vi * 3 + 1] += fn_vec.y
            mesh.normals[vi * 3 + 2] += fn_vec.z
    for v in range(vc):
        var n = Vec3(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2])
        var l = n.length()
        if l > Float32(1.0e-6):
            mesh.normals[v * 3] = n.x / l; mesh.normals[v * 3 + 1] = n.y / l; mesh.normals[v * 3 + 2] = n.z / l
        else:
            mesh.normals[v * 3 + 2] = Float32(1.0)
    return mesh^
