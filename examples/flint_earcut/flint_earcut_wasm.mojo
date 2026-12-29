"""Flint Earcut — 100% Pure Mojo 1.3 Freestanding WASM32 Polygon Triangulator & 3D Extruder.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 port of `mapbox/earcut`:
  - Full Ear-Clipping + 30-bit 2D Z-Order (Morton) Spatial Index + Eberly Multi-Hole Bridge
    Elimination + Local Intersection Curing + exact `deviation()` area verification.
  - 5 Multi-Hole Presets (BIM Floorplate, 24-Tooth Gear, Island + Twin Lakes, City Block,
    Vector Glyph "B") + Live Click-to-Punch Hole + Custom GeoJSON/Polygon Ring Import.
  - Progressive Ear-Clip Step Scrubber & Live 3D WebGPU Extruded Solid Generator.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_PTS: Int = 512
comptime MAX_HOLES: Int = 24
comptime MAX_NODES: Int = 768
comptime MAX_TRIS: Int = 1024
comptime MAX_GPU_V: Int = 16384
comptime PI_F: Float32 = 3.141592653589793


struct EarcutWasmState:
    # Controls
    var preset_id: Int32         # 0..4 presets, 5=custom
    var step_pct: Float32        # 0.05 .. 1.00 ear-clip progress scrubber
    var extrude_h: Float32       # 0.10 .. 2.40 3D extrusion height
    var color_mode: Int32        # 0=Ear-Order Gradient, 1=Architectural Slate/Teal, 2=Z-Order Heatmap

    # Input 2D Polygon (outer + holes)
    var n_pts: Int32
    var n_holes: Int32
    var coords: Array[Float32, MAX_PTS * 2]    # [x0, y0, x1, y1, ...]
    var holes: Array[Int32, MAX_HOLES]         # vertex start index of each hole

    # Arena doubly linked list (SoA for tiny zero-heap WASM!)
    var n_nodes: Int32
    var nd_i: Array[Int32, MAX_NODES]
    var nd_x: Array[Float32, MAX_NODES]
    var nd_y: Array[Float32, MAX_NODES]
    var nd_prev: Array[Int32, MAX_NODES]
    var nd_next: Array[Int32, MAX_NODES]
    var nd_z: Array[Int32, MAX_NODES]
    var nd_pz: Array[Int32, MAX_NODES]
    var nd_nz: Array[Int32, MAX_NODES]
    var nd_st: Array[UInt8, MAX_NODES]
    var hole_q: Array[Int32, MAX_HOLES]

    # Triangulation & Diagnostic Outputs
    var n_tris: Int32
    var shown_tris: Int32
    var tris: Array[Int32, MAX_TRIS * 3]
    var n_bridges: Int32
    var bridges: Array[Float32, MAX_HOLES * 4]  # [hx, hy, bx, by, ...]
    var n_zorder: Int32
    var zorder_xy: Array[Float32, MAX_PTS * 2]  # vertices sorted along 2D Morton Z-curve!
    var z_keys: Array[Int32, MAX_PTS]
    var z_ord: Array[Int32, MAX_PTS]

    var poly_area: Float32
    var tri_area: Float32
    var deviation: Float32

    # 3D Extruded Solid GPU Buffer (10 floats/vert: px,py,pz, nx,ny,nz, r,g,b, kind)
    var gpu_vcount: Int32
    var gpu_verts: Array[Float32, MAX_GPU_V * 10]


@always_inline
def _st(ptr: Int) -> Pointer[EarcutWasmState, MutAnyOrigin]:
    return Pointer[EarcutWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _z_order(x_in: Float32, y_in: Float32, min_x: Float32, min_y: Float32, inv_sz: Float32) -> Int32:
    var x = Int32(max(Float32(0.0), min(Float32(32767.0), (x_in - min_x) * inv_sz)))
    var y = Int32(max(Float32(0.0), min(Float32(32767.0), (y_in - min_y) * inv_sz)))
    x = (x | (x << Int32(8))) & Int32(0x00FF00FF)
    x = (x | (x << Int32(4))) & Int32(0x0F0F0F0F)
    x = (x | (x << Int32(2))) & Int32(0x33333333)
    x = (x | (x << Int32(1))) & Int32(0x55555555)
    y = (y | (y << Int32(8))) & Int32(0x00FF00FF)
    y = (y | (y << Int32(4))) & Int32(0x0F0F0F0F)
    y = (y | (y << Int32(2))) & Int32(0x33333333)
    y = (y | (y << Int32(1))) & Int32(0x55555555)
    return x | (y << Int32(1))


@always_inline
def _area(ax: Float32, ay: Float32, bx: Float32, by: Float32, cx: Float32, cy: Float32) -> Float32:
    return (by - ay) * (cx - bx) - (bx - ax) * (cy - by)


@always_inline
def _in_tri(
    ax: Float32, ay: Float32, bx: Float32, by: Float32, cx: Float32, cy: Float32, px: Float32, py: Float32
) -> Bool:
    return (
        (cx - px) * (ay - py) >= (ax - px) * (cy - py)
        and (ax - px) * (by - py) >= (bx - px) * (ay - py)
        and (bx - px) * (cy - py) >= (cx - px) * (by - py)
    )


@always_inline
def _in_tri_ef(
    ax: Float32, ay: Float32, bx: Float32, by: Float32, cx: Float32, cy: Float32, px: Float32, py: Float32
) -> Bool:
    return (not (ax == px and ay == py)) and _in_tri(ax, ay, bx, by, cx, cy, px, py)


@always_inline
def _sgn(v: Float32) -> Int:
    if v > Float32(0.0): return 1
    elif v < Float32(0.0): return -1
    else: return 0


@always_inline
def _on_seg(px: Float32, py: Float32, qx: Float32, qy: Float32, rx: Float32, ry: Float32) -> Bool:
    return qx <= max(px, rx) and qx >= min(px, rx) and qy <= max(py, ry) and qy >= min(py, ry)


@always_inline
def _seg_x(
    p1x: Float32, p1y: Float32, q1x: Float32, q1y: Float32,
    p2x: Float32, p2y: Float32, q2x: Float32, q2y: Float32,
) -> Bool:
    var o1 = _sgn(_area(p1x, p1y, q1x, q1y, p2x, p2y))
    var o2 = _sgn(_area(p1x, p1y, q1x, q1y, q2x, q2y))
    var o3 = _sgn(_area(p2x, p2y, q2x, q2y, p1x, p1y))
    var o4 = _sgn(_area(p2x, p2y, q2x, q2y, q1x, q1y))
    if o1 != o2 and o3 != o4: return True
    if o1 == 0 and _on_seg(p1x, p1y, p2x, p2y, q1x, q1y): return True
    if o2 == 0 and _on_seg(p1x, p1y, q2x, q2y, q1x, q1y): return True
    if o3 == 0 and _on_seg(p2x, p2y, p1x, p1y, q2x, q2y): return True
    if o4 == 0 and _on_seg(p2x, p2y, q1x, q1y, q2x, q2y): return True
    return False


def _ring_area(s: Pointer[EarcutWasmState, MutAnyOrigin], start_v: Int, end_v: Int) -> Float32:
    var sum: Float32 = 0.0
    var j = end_v - 1
    for i in range(start_v, end_v):
        sum += (s[].coords[j * 2] - s[].coords[i * 2]) * (s[].coords[i * 2 + 1] + s[].coords[j * 2 + 1])
        j = i
    return sum


def _ins_node(s: Pointer[EarcutWasmState, MutAnyOrigin], orig_i: Int32, x: Float32, y: Float32, last: Int32) -> Int32:
    var id = s[].n_nodes
    if Int(id) >= MAX_NODES:
        return last
    s[].n_nodes = id + 1
    var ii = Int(id)
    s[].nd_i[ii] = orig_i; s[].nd_x[ii] = x; s[].nd_y[ii] = y
    s[].nd_prev[ii] = id; s[].nd_next[ii] = id
    s[].nd_z[ii] = 0; s[].nd_pz[ii] = -1; s[].nd_nz[ii] = -1
    s[].nd_st[ii] = 0
    if last >= 0:
        var ln = s[].nd_next[Int(last)]
        s[].nd_next[ii] = ln; s[].nd_prev[ii] = last
        s[].nd_prev[Int(ln)] = id; s[].nd_next[Int(last)] = id
    return id


def _rem_node(s: Pointer[EarcutWasmState, MutAnyOrigin], p: Int32):
    var pi = Int(p)
    var pr = s[].nd_prev[pi]; var nx = s[].nd_next[pi]
    s[].nd_prev[Int(nx)] = pr; s[].nd_next[Int(pr)] = nx
    var pz = s[].nd_pz[pi]; var nz = s[].nd_nz[pi]
    if pz >= 0: s[].nd_nz[Int(pz)] = nz
    if nz >= 0: s[].nd_pz[Int(nz)] = pz


def _linked_list(s: Pointer[EarcutWasmState, MutAnyOrigin], start_v: Int, end_v: Int, cw: Bool) -> Int32:
    var last: Int32 = -1
    var is_cw = _ring_area(s, start_v, end_v) > Float32(0.0)
    if cw == is_cw:
        for i in range(start_v, end_v):
            last = _ins_node(s, Int32(i), s[].coords[i * 2], s[].coords[i * 2 + 1], last)
    else:
        for i in range(end_v - 1, start_v - 1, -1):
            last = _ins_node(s, Int32(i), s[].coords[i * 2], s[].coords[i * 2 + 1], last)
    if last >= 0:
        var nx = s[].nd_next[Int(last)]
        if last != nx and s[].nd_x[Int(last)] == s[].nd_x[Int(nx)] and s[].nd_y[Int(last)] == s[].nd_y[Int(nx)]:
            _rem_node(s, last)
            last = s[].nd_prev[Int(nx)]
    return last


def _filter_pts(s: Pointer[EarcutWasmState, MutAnyOrigin], start_in: Int32, end_in: Int32 = -1) -> Int32:
    if start_in < 0: return start_in
    var end = start_in if end_in < 0 else end_in
    var p = start_in
    var again = True
    var steps = 0
    while again or p != end:
        again = False
        steps += 1
        if steps > Int(s[].n_nodes) * 4 + 16: break
        var pr = s[].nd_prev[Int(p)]; var nx = s[].nd_next[Int(p)]
        var eq = s[].nd_x[Int(p)] == s[].nd_x[Int(nx)] and s[].nd_y[Int(p)] == s[].nd_y[Int(nx)]
        var col = _area(s[].nd_x[Int(pr)], s[].nd_y[Int(pr)], s[].nd_x[Int(p)], s[].nd_y[Int(p)], s[].nd_x[Int(nx)], s[].nd_y[Int(nx)]) == Float32(0.0)
        if s[].nd_st[Int(p)] == 0 and (eq or col):
            _rem_node(s, p)
            p = pr; end = pr
            if p == s[].nd_next[Int(p)]: break
            again = True
        else:
            p = nx
    return end


def _locally_inside(s: Pointer[EarcutWasmState, MutAnyOrigin], a: Int32, b: Int32) -> Bool:
    var ap = s[].nd_prev[Int(a)]; var an = s[].nd_next[Int(a)]
    var ax = s[].nd_x[Int(a)]; var ay = s[].nd_y[Int(a)]
    var bx = s[].nd_x[Int(b)]; var by = s[].nd_y[Int(b)]
    if _area(s[].nd_x[Int(ap)], s[].nd_y[Int(ap)], ax, ay, s[].nd_x[Int(an)], s[].nd_y[Int(an)]) < Float32(0.0):
        return _area(ax, ay, bx, by, s[].nd_x[Int(an)], s[].nd_y[Int(an)]) >= Float32(0.0) and _area(ax, ay, s[].nd_x[Int(ap)], s[].nd_y[Int(ap)], bx, by) >= Float32(0.0)
    else:
        return _area(ax, ay, bx, by, s[].nd_x[Int(ap)], s[].nd_y[Int(ap)]) < Float32(0.0) or _area(ax, ay, s[].nd_x[Int(an)], s[].nd_y[Int(an)], bx, by) < Float32(0.0)


def _sector_contains(s: Pointer[EarcutWasmState, MutAnyOrigin], m: Int32, p: Int32) -> Bool:
    var mp = s[].nd_prev[Int(m)]; var mn = s[].nd_next[Int(m)]
    var pp = s[].nd_prev[Int(p)]; var pn = s[].nd_next[Int(p)]
    return (
        _area(s[].nd_x[Int(mp)], s[].nd_y[Int(mp)], s[].nd_x[Int(m)], s[].nd_y[Int(m)], s[].nd_x[Int(pp)], s[].nd_y[Int(pp)]) < Float32(0.0)
        and _area(s[].nd_x[Int(pn)], s[].nd_y[Int(pn)], s[].nd_x[Int(m)], s[].nd_y[Int(m)], s[].nd_x[Int(mn)], s[].nd_y[Int(mn)]) < Float32(0.0)
    )


def _split_poly(s: Pointer[EarcutWasmState, MutAnyOrigin], a: Int32, b: Int32) -> Int32:
    var a2 = _ins_node(s, s[].nd_i[Int(a)], s[].nd_x[Int(a)], s[].nd_y[Int(a)], -1)
    var b2 = _ins_node(s, s[].nd_i[Int(b)], s[].nd_x[Int(b)], s[].nd_y[Int(b)], -1)
    var an = s[].nd_next[Int(a)]; var bp = s[].nd_prev[Int(b)]
    s[].nd_next[Int(a)] = b; s[].nd_prev[Int(b)] = a
    s[].nd_next[Int(a2)] = an; s[].nd_prev[Int(an)] = a2
    s[].nd_next[Int(b2)] = a2; s[].nd_prev[Int(a2)] = b2
    s[].nd_next[Int(bp)] = b2; s[].nd_prev[Int(b2)] = bp
    return b2


def _find_bridge(s: Pointer[EarcutWasmState, MutAnyOrigin], hole: Int32, outer: Int32) -> Int32:
    var p = outer
    var hx = s[].nd_x[Int(hole)]; var hy = s[].nd_y[Int(hole)]
    var qx = Float32(-1e20); var m: Int32 = -1
    var steps = 0
    while True:
        steps += 1
        if steps > MAX_NODES: break
        var pn = s[].nd_next[Int(p)]
        var px = s[].nd_x[Int(p)]; var py = s[].nd_y[Int(p)]
        var pnx = s[].nd_x[Int(pn)]; var pny = s[].nd_y[Int(pn)]
        if hy <= py and hy >= pny and pny != py:
            var x = px + (hy - py) * (pnx - px) / (pny - py)
            if x <= hx and x > qx:
                qx = x
                m = p if px < pnx else pn
                if x == hx: return m
        p = pn
        if p == outer: break
    if m < 0: return -1

    var stop = m; var mx = s[].nd_x[Int(m)]; var my = s[].nd_y[Int(m)]
    var tan_min = Float32(1e20)
    p = m; steps = 0
    while True:
        steps += 1
        if steps > MAX_NODES: break
        var px = s[].nd_x[Int(p)]; var py = s[].nd_y[Int(p)]
        if hx >= px and px >= mx and hx != px:
            if _in_tri(hx if hy < my else qx, hy, mx, my, qx if hy < my else hx, hy, px, py):
                var tv = abs(hy - py) / (hx - px)
                if _locally_inside(s, p, hole) and (
                    tv < tan_min or (tv == tan_min and (px > s[].nd_x[Int(m)] or (px == s[].nd_x[Int(m)] and _sector_contains(s, m, p))))
                ):
                    m = p; tan_min = tv
        p = s[].nd_next[Int(p)]
        if p == stop: break
    return m


def _elim_holes(s: Pointer[EarcutWasmState, MutAnyOrigin], outer_in: Int32) -> Int32:
    var nh = Int(s[].n_holes)
    var qn = 0
    for i in range(nh):
        var sv = Int(s[].holes[i])
        var ev = Int(s[].holes[i + 1]) if (i + 1 < nh) else Int(s[].n_pts)
        var lst = _linked_list(s, sv, ev, False)
        if lst >= 0:
            if lst == s[].nd_next[Int(lst)]: s[].nd_st[Int(lst)] = 1
            var p = lst; var left = lst
            var steps = 0
            while True:
                steps += 1
                if steps > MAX_NODES: break
                if s[].nd_x[Int(p)] < s[].nd_x[Int(left)] or (s[].nd_x[Int(p)] == s[].nd_x[Int(left)] and s[].nd_y[Int(p)] < s[].nd_y[Int(left)]):
                    left = p
                p = s[].nd_next[Int(p)]
                if p == lst: break
            s[].hole_q[qn] = left; qn += 1

    # Insertion sort holes by leftmost X
    for i in range(1, qn):
        var key = s[].hole_q[i]
        var kx = s[].nd_x[Int(key)]; var ky = s[].nd_y[Int(key)]
        var j = i - 1
        while j >= 0:
            var jx = s[].nd_x[Int(s[].hole_q[j])]; var jy = s[].nd_y[Int(s[].hole_q[j])]
            if jx > kx or (jx == kx and jy > ky):
                s[].hole_q[j + 1] = s[].hole_q[j]; j -= 1
            else:
                break
        s[].hole_q[j + 1] = key

    var outer = outer_in
    s[].n_bridges = 0
    for i in range(qn):
        var h = s[].hole_q[i]
        var b = _find_bridge(s, h, outer)
        if b >= 0:
            var bi = Int(s[].n_bridges)
            if bi < MAX_HOLES:
                s[].bridges[bi * 4 + 0] = s[].nd_x[Int(h)]
                s[].bridges[bi * 4 + 1] = s[].nd_y[Int(h)]
                s[].bridges[bi * 4 + 2] = s[].nd_x[Int(b)]
                s[].bridges[bi * 4 + 3] = s[].nd_y[Int(b)]
                s[].n_bridges = Int32(bi + 1)
            var rev = _split_poly(s, b, h)
            _ = _filter_pts(s, rev, s[].nd_next[Int(rev)])
            outer = _filter_pts(s, b, s[].nd_next[Int(b)])
    return outer


def _sort_z(s: Pointer[EarcutWasmState, MutAnyOrigin], head_in: Int32) -> Int32:
    var lst = head_in
    var in_sz = 1
    while True:
        var p = lst; lst = -1; var tail: Int32 = -1; var nm = 0
        while p >= 0:
            nm += 1
            var q = p; var ps = 0
            for _ in range(in_sz):
                ps += 1; q = s[].nd_nz[Int(q)]
                if q < 0: break
            var qs = in_sz
            while ps > 0 or (qs > 0 and q >= 0):
                var e: Int32
                if ps != 0 and (qs == 0 or q < 0 or s[].nd_z[Int(p)] <= s[].nd_z[Int(q)]):
                    e = p; p = s[].nd_nz[Int(p)]; ps -= 1
                else:
                    e = q; q = s[].nd_nz[Int(q)]; qs -= 1
                if tail >= 0: s[].nd_nz[Int(tail)] = e
                else: lst = e
                s[].nd_pz[Int(e)] = tail; tail = e
            p = q
        if tail >= 0: s[].nd_nz[Int(tail)] = -1
        if nm <= 1: return lst
        in_sz *= 2


def _index_z(s: Pointer[EarcutWasmState, MutAnyOrigin], start: Int32, min_x: Float32, min_y: Float32, inv_sz: Float32):
    var p = start
    var steps = 0
    while True:
        steps += 1
        if steps > MAX_NODES: break
        if s[].nd_z[Int(p)] == 0:
            s[].nd_z[Int(p)] = _z_order(s[].nd_x[Int(p)], s[].nd_y[Int(p)], min_x, min_y, inv_sz)
        s[].nd_pz[Int(p)] = s[].nd_prev[Int(p)]
        s[].nd_nz[Int(p)] = s[].nd_next[Int(p)]
        p = s[].nd_next[Int(p)]
        if p == start: break
    var pz = s[].nd_pz[Int(p)]
    s[].nd_nz[Int(pz)] = -1; s[].nd_pz[Int(p)] = -1
    _ = _sort_z(s, p)


def _is_ear_h(s: Pointer[EarcutWasmState, MutAnyOrigin], ear: Int32, min_x: Float32, min_y: Float32, inv_sz: Float32) -> Bool:
    var a = s[].nd_prev[Int(ear)]; var b = ear; var c = s[].nd_next[Int(ear)]
    var ax = s[].nd_x[Int(a)]; var ay = s[].nd_y[Int(a)]
    var bx = s[].nd_x[Int(b)]; var by = s[].nd_y[Int(b)]
    var cx = s[].nd_x[Int(c)]; var cy = s[].nd_y[Int(c)]
    if _area(ax, ay, bx, by, cx, cy) >= Float32(0.0): return False
    var x0 = min(ax, min(bx, cx)); var y0 = min(ay, min(by, cy))
    var x1 = max(ax, max(bx, cx)); var y1 = max(ay, max(by, cy))

    if inv_sz <= Float32(0.0):
        var p = s[].nd_next[Int(c)]
        while p != a:
            var px = s[].nd_x[Int(p)]; var py = s[].nd_y[Int(p)]
            if px >= x0 and px <= x1 and py >= y0 and py <= y1 and _in_tri_ef(ax, ay, bx, by, cx, cy, px, py):
                var pp = s[].nd_prev[Int(p)]; var pn = s[].nd_next[Int(p)]
                if _area(s[].nd_x[Int(pp)], s[].nd_y[Int(pp)], px, py, s[].nd_x[Int(pn)], s[].nd_y[Int(pn)]) >= Float32(0.0):
                    return False
            p = s[].nd_next[Int(p)]
        return True

    var min_z = _z_order(x0, y0, min_x, min_y, inv_sz)
    var max_z = _z_order(x1, y1, min_x, min_y, inv_sz)
    var p = s[].nd_pz[Int(ear)]; var n = s[].nd_nz[Int(ear)]
    while p >= 0 and s[].nd_z[Int(p)] >= min_z and n >= 0 and s[].nd_z[Int(n)] <= max_z:
        var px = s[].nd_x[Int(p)]; var py = s[].nd_y[Int(p)]
        if px >= x0 and px <= x1 and py >= y0 and py <= y1 and p != a and p != c and _in_tri_ef(ax, ay, bx, by, cx, cy, px, py):
            var pp = s[].nd_prev[Int(p)]; var pn = s[].nd_next[Int(p)]
            if _area(s[].nd_x[Int(pp)], s[].nd_y[Int(pp)], px, py, s[].nd_x[Int(pn)], s[].nd_y[Int(pn)]) >= Float32(0.0):
                return False
        p = s[].nd_pz[Int(p)]
        var nx = s[].nd_x[Int(n)]; var ny = s[].nd_y[Int(n)]
        if nx >= x0 and nx <= x1 and ny >= y0 and ny <= y1 and n != a and n != c and _in_tri_ef(ax, ay, bx, by, cx, cy, nx, ny):
            var np = s[].nd_prev[Int(n)]; var nn = s[].nd_next[Int(n)]
            if _area(s[].nd_x[Int(np)], s[].nd_y[Int(np)], nx, ny, s[].nd_x[Int(nn)], s[].nd_y[Int(nn)]) >= Float32(0.0):
                return False
        n = s[].nd_nz[Int(n)]
    while p >= 0 and s[].nd_z[Int(p)] >= min_z:
        var px = s[].nd_x[Int(p)]; var py = s[].nd_y[Int(p)]
        if px >= x0 and px <= x1 and py >= y0 and py <= y1 and p != a and p != c and _in_tri_ef(ax, ay, bx, by, cx, cy, px, py):
            var pp = s[].nd_prev[Int(p)]; var pn = s[].nd_next[Int(p)]
            if _area(s[].nd_x[Int(pp)], s[].nd_y[Int(pp)], px, py, s[].nd_x[Int(pn)], s[].nd_y[Int(pn)]) >= Float32(0.0):
                return False
        p = s[].nd_pz[Int(p)]
    while n >= 0 and s[].nd_z[Int(n)] <= max_z:
        var nx = s[].nd_x[Int(n)]; var ny = s[].nd_y[Int(n)]
        if nx >= x0 and nx <= x1 and ny >= y0 and ny <= y1 and n != a and n != c and _in_tri_ef(ax, ay, bx, by, cx, cy, nx, ny):
            var np = s[].nd_prev[Int(n)]; var nn = s[].nd_next[Int(n)]
            if _area(s[].nd_x[Int(np)], s[].nd_y[Int(np)], nx, ny, s[].nd_x[Int(nn)], s[].nd_y[Int(nn)]) >= Float32(0.0):
                return False
        n = s[].nd_nz[Int(n)]
    return True


def _cure_intersections(s: Pointer[EarcutWasmState, MutAnyOrigin], start_in: Int32) -> Int32:
    var start = start_in; var p = start; var steps = 0
    while True:
        steps += 1
        if steps > MAX_NODES: break
        var a = s[].nd_prev[Int(p)]; var pn = s[].nd_next[Int(p)]; var b = s[].nd_next[Int(pn)]
        var eq = s[].nd_x[Int(a)] == s[].nd_x[Int(b)] and s[].nd_y[Int(a)] == s[].nd_y[Int(b)]
        if (
            (not eq)
            and _seg_x(s[].nd_x[Int(a)], s[].nd_y[Int(a)], s[].nd_x[Int(p)], s[].nd_y[Int(p)], s[].nd_x[Int(pn)], s[].nd_y[Int(pn)], s[].nd_x[Int(b)], s[].nd_y[Int(b)])
            and _locally_inside(s, a, b) and _locally_inside(s, b, a)
        ):
            var ti = Int(s[].n_tris)
            if ti < MAX_TRIS:
                s[].tris[ti * 3 + 0] = s[].nd_i[Int(a)]; s[].tris[ti * 3 + 1] = s[].nd_i[Int(p)]; s[].tris[ti * 3 + 2] = s[].nd_i[Int(b)]
                s[].n_tris = Int32(ti + 1)
            _rem_node(s, p); _rem_node(s, pn)
            p = b; start = b
        p = s[].nd_next[Int(p)]
        if p == start: break
    return _filter_pts(s, p)


def _earcut_linked(
    s: Pointer[EarcutWasmState, MutAnyOrigin], ear_in: Int32, min_x: Float32, min_y: Float32, inv_sz: Float32, pass_n: Int
):
    if ear_in < 0: return
    if pass_n == 0 and inv_sz > Float32(0.0):
        _index_z(s, ear_in, min_x, min_y, inv_sz)
    var ear = ear_in; var stop = ear; var steps = 0
    while s[].nd_prev[Int(ear)] != s[].nd_next[Int(ear)]:
        steps += 1
        if steps > MAX_NODES * 6: break
        var pr = s[].nd_prev[Int(ear)]; var nx = s[].nd_next[Int(ear)]
        if _is_ear_h(s, ear, min_x, min_y, inv_sz):
            var ti = Int(s[].n_tris)
            if ti < MAX_TRIS:
                s[].tris[ti * 3 + 0] = s[].nd_i[Int(pr)]
                s[].tris[ti * 3 + 1] = s[].nd_i[Int(ear)]
                s[].tris[ti * 3 + 2] = s[].nd_i[Int(nx)]
                s[].n_tris = Int32(ti + 1)
            _rem_node(s, ear)
            ear = s[].nd_next[Int(nx)]; stop = ear
            continue
        ear = nx
        if ear == stop:
            if pass_n == 0:
                _earcut_linked(s, _filter_pts(s, ear), min_x, min_y, inv_sz, 1)
            elif pass_n == 1:
                _earcut_linked(s, _cure_intersections(s, _filter_pts(s, ear)), min_x, min_y, inv_sz, 2)
            break


@always_inline
def _push_v(
    s: Pointer[EarcutWasmState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, kind: Float32,
):
    var vi = Int(s[].gpu_vcount)
    if vi >= MAX_GPU_V: return
    var o = vi * 10
    s[].gpu_verts[o + 0] = px; s[].gpu_verts[o + 1] = py; s[].gpu_verts[o + 2] = pz
    s[].gpu_verts[o + 3] = nx; s[].gpu_verts[o + 4] = ny; s[].gpu_verts[o + 5] = nz
    s[].gpu_verts[o + 6] = r; s[].gpu_verts[o + 7] = g; s[].gpu_verts[o + 8] = b
    s[].gpu_verts[o + 9] = kind
    s[].gpu_vcount = Int32(vi + 1)


def _palette(t_norm: Float32, mode: Int32) -> Tuple[Float32, Float32, Float32]:
    if mode == 1:
        # Architectural Teal/Slate gradient
        return (Float32(0.16) + t_norm * Float32(0.18), Float32(0.62) + t_norm * Float32(0.24), Float32(0.76) + t_norm * Float32(0.18))
    elif mode == 2:
        # Z-Order Morton Heatmap (indigo -> cyan -> amber)
        var r = min(Float32(1.0), Float32(0.14) + t_norm * Float32(0.95))
        var g = min(Float32(1.0), Float32(0.32) + sin(t_norm * PI_F) * Float32(0.62))
        var b = max(Float32(0.15), Float32(0.92) - t_norm * Float32(0.75))
        return (r, g, b)
    else:
        # Crisp Jewel Ear-Order progression
        var h6 = t_norm * Float32(5.2)
        var r0 = max(Float32(0.0), min(Float32(1.0), abs(h6 - Float32(3.0)) - Float32(1.0)))
        var g0 = max(Float32(0.0), min(Float32(1.0), Float32(2.0) - abs(h6 - Float32(2.0))))
        var b0 = max(Float32(0.0), min(Float32(1.0), Float32(2.0) - abs(h6 - Float32(4.0))))
        return (Float32(0.24) + r0 * Float32(0.68), Float32(0.28) + g0 * Float32(0.64), Float32(0.32) + b0 * Float32(0.64))


def _rebuild_extrusion(s: Pointer[EarcutWasmState, MutAnyOrigin]):
    """Build 3D extruded solid (top cap + bottom cap + outer/inner wall quads) for the first `shown_tris` ears."""
    var nt = Int(s[].n_tris)
    var shown = max(1, min(nt, Int(Float32(nt) * s[].step_pct + Float32(0.5))))
    if nt == 0: shown = 0
    s[].shown_tris = Int32(shown)
    s[].gpu_vcount = 0

    var h = s[].extrude_h
    var y0 = -h * Float32(0.5)
    var y1 = h * Float32(0.5)

    # 1. Top & Bottom Caps for active clipped triangles
    for t in range(shown):
        var a = Int(s[].tris[t * 3 + 0])
        var b = Int(s[].tris[t * 3 + 1])
        var c = Int(s[].tris[t * 3 + 2])
        var ax = s[].coords[a * 2]; var az = s[].coords[a * 2 + 1]
        var bx = s[].coords[b * 2]; var bz = s[].coords[b * 2 + 1]
        var cx = s[].coords[c * 2]; var cz = s[].coords[c * 2 + 1]
        var frac = Float32(t) / Float32(max(1, nt - 1))
        var col = _palette(frac, s[].color_mode)

        # Top face (+Y)
        _push_v(s, ax, y1, az, 0.0, 1.0, 0.0, col[0], col[1], col[2], 0.0)
        _push_v(s, bx, y1, bz, 0.0, 1.0, 0.0, col[0], col[1], col[2], 0.0)
        _push_v(s, cx, y1, cz, 0.0, 1.0, 0.0, col[0], col[1], col[2], 0.0)
        # Bottom face (-Y)
        _push_v(s, ax, y0, az, 0.0, -1.0, 0.0, col[0] * 0.55, col[1] * 0.55, col[2] * 0.55, 0.0)
        _push_v(s, cx, y0, cz, 0.0, -1.0, 0.0, col[0] * 0.55, col[1] * 0.55, col[2] * 0.55, 0.0)
        _push_v(s, bx, y0, bz, 0.0, -1.0, 0.0, col[0] * 0.55, col[1] * 0.55, col[2] * 0.55, 0.0)

    # 2. Outer + Inner Hole Wall Quads (always show clean crisp architectural walls!)
    var n_rings = Int(s[].n_holes) + 1
    for r_i in range(n_rings):
        var sv = 0 if r_i == 0 else Int(s[].holes[r_i - 1])
        var ev = (Int(s[].holes[0]) if s[].n_holes > 0 else Int(s[].n_pts)) if r_i == 0 else (Int(s[].holes[r_i]) if r_i < Int(s[].n_holes) else Int(s[].n_pts))
        var is_hole = (r_i > 0)
        var wr: Float32 = 0.22 if is_hole else 0.72
        var wg: Float32 = 0.74 if is_hole else 0.79
        var wb: Float32 = 0.88 if is_hole else 0.87
        for i in range(sv, ev):
            var j = i + 1 if (i + 1 < ev) else sv
            var x0 = s[].coords[i * 2]; var z0 = s[].coords[i * 2 + 1]
            var x1 = s[].coords[j * 2]; var z1 = s[].coords[j * 2 + 1]
            var dx = x1 - x0; var dz = z1 - z0
            var dl = max(sqrt(dx * dx + dz * dz), Float32(1e-5))
            var nx = dz / dl; var nz = -dx / dl
            if is_hole:
                nx = -nx; nz = -nz
            _push_v(s, x0, y0, z0, nx, 0.0, nz, wr, wg, wb, 1.0)
            _push_v(s, x1, y0, z1, nx, 0.0, nz, wr, wg, wb, 1.0)
            _push_v(s, x1, y1, z1, nx, 0.0, nz, wr, wg, wb, 1.0)
            _push_v(s, x0, y0, z0, nx, 0.0, nz, wr, wg, wb, 1.0)
            _push_v(s, x1, y1, z1, nx, 0.0, nz, wr, wg, wb, 1.0)
            _push_v(s, x0, y1, z0, nx, 0.0, nz, wr, wg, wb, 1.0)


def _run_earcut(s: Pointer[EarcutWasmState, MutAnyOrigin]):
    """Run full Z-order Earcut triangulation, compute Z-order curve & exact deviation, and extrude 3D."""
    s[].n_nodes = 0
    s[].n_tris = 0
    s[].n_bridges = 0

    var np = Int(s[].n_pts)
    var nh = Int(s[].n_holes)
    var outer_end = Int(s[].holes[0]) if nh > 0 else np
    if outer_end < 3:
        s[].gpu_vcount = 0
        return

    # Bounding box for Z-order curve (always compute for live Z-order overlay!)
    var min_x = s[].coords[0]; var max_x = s[].coords[0]
    var min_y = s[].coords[1]; var max_y = s[].coords[1]
    for i in range(1, np):
        min_x = min(min_x, s[].coords[i * 2]); max_x = max(max_x, s[].coords[i * 2])
        min_y = min(min_y, s[].coords[i * 2 + 1]); max_y = max(max_y, s[].coords[i * 2 + 1])
    var span = max(max_x - min_x, max_y - min_y)
    var inv_sz = Float32(32767.0) / span if span > Float32(1e-5) else Float32(0.0)

    # Sort all polygon vertices along 2D Morton Z-order curve for the 2D Blueprint visualizer!
    s[].n_zorder = Int32(np)
    for i in range(np):
        s[].z_keys[i] = _z_order(s[].coords[i * 2], s[].coords[i * 2 + 1], min_x, min_y, inv_sz)
        s[].z_ord[i] = Int32(i)
    for i in range(1, np):
        var kk = s[].z_keys[i]; var ko = s[].z_ord[i]
        var j = i - 1
        while j >= 0 and s[].z_keys[j] > kk:
            s[].z_keys[j + 1] = s[].z_keys[j]; s[].z_ord[j + 1] = s[].z_ord[j]; j -= 1
        s[].z_keys[j + 1] = kk; s[].z_ord[j + 1] = ko
    for i in range(np):
        var vi = Int(s[].z_ord[i])
        s[].zorder_xy[i * 2 + 0] = s[].coords[vi * 2 + 0]
        s[].zorder_xy[i * 2 + 1] = s[].coords[vi * 2 + 1]

    var outer = _linked_list(s, 0, outer_end, True)
    if outer < 0: return
    if nh > 0:
        outer = _elim_holes(s, outer)

    # Always engage Z-order spatial indexing when > 24 vertices!
    var use_inv = inv_sz if np > 24 else Float32(0.0)
    _earcut_linked(s, outer, min_x, min_y, use_inv, 0)

    # Exact area deviation check
    var pa = abs(_ring_area(s, 0, outer_end)) * Float32(0.5)
    for h in range(nh):
        var sv = Int(s[].holes[h])
        var ev = Int(s[].holes[h + 1]) if (h + 1 < nh) else np
        pa -= abs(_ring_area(s, sv, ev)) * Float32(0.5)
    var ta: Float32 = 0.0
    for t in range(Int(s[].n_tris)):
        var a = Int(s[].tris[t * 3 + 0]) * 2; var b = Int(s[].tris[t * 3 + 1]) * 2; var c = Int(s[].tris[t * 3 + 2]) * 2
        ta += abs((s[].coords[a] - s[].coords[c]) * (s[].coords[b + 1] - s[].coords[a + 1]) - (s[].coords[a] - s[].coords[b]) * (s[].coords[c + 1] - s[].coords[a + 1])) * Float32(0.5)
    s[].poly_area = pa
    s[].tri_area = ta
    s[].deviation = abs(ta - pa) / pa if pa > Float32(1e-6) else Float32(0.0)

    _rebuild_extrusion(s)


@always_inline
def _add_pt(s: Pointer[EarcutWasmState, MutAnyOrigin], x: Float32, y: Float32):
    var i = Int(s[].n_pts)
    if i >= MAX_PTS: return
    s[].coords[i * 2 + 0] = x; s[].coords[i * 2 + 1] = y
    s[].n_pts = Int32(i + 1)


def _add_rect_hole(s: Pointer[EarcutWasmState, MutAnyOrigin], x0: Float32, y0: Float32, x1: Float32, y1: Float32):
    if Int(s[].n_holes) >= MAX_HOLES or Int(s[].n_pts) + 4 > MAX_PTS: return
    s[].holes[Int(s[].n_holes)] = s[].n_pts
    s[].n_holes += 1
    _add_pt(s, x0, y0); _add_pt(s, x0, y1); _add_pt(s, x1, y1); _add_pt(s, x1, y0)


def _add_circ_hole(s: Pointer[EarcutWasmState, MutAnyOrigin], cx: Float32, cy: Float32, r: Float32, segs: Int):
    if Int(s[].n_holes) >= MAX_HOLES or Int(s[].n_pts) + segs > MAX_PTS: return
    s[].holes[Int(s[].n_holes)] = s[].n_pts
    s[].n_holes += 1
    for i in range(segs):
        var a = -Float32(i) * Float32(6.2831853) / Float32(segs)
        _add_pt(s, cx + cos(a) * r, cy + sin(a) * r)


def _load_preset(s: Pointer[EarcutWasmState, MutAnyOrigin], id: Int32):
    s[].preset_id = id
    s[].n_pts = 0
    s[].n_holes = 0

    if id == 0:
        # 0: BIM L-Shaped Architectural Floorplate + 3 Atriums
        _add_pt(s, -1.65, -1.35); _add_pt(s, 1.65, -1.35); _add_pt(s, 1.65, 0.25)
        _add_pt(s, 0.35, 0.25); _add_pt(s, 0.35, 1.45); _add_pt(s, -1.65, 1.45)
        _add_rect_hole(s, -1.30, -0.95, -0.45, -0.15)
        _add_rect_hole(s, 0.10, -1.00, 1.25, -0.20)
        _add_circ_hole(s, -0.68, 0.72, 0.42, 16)

    elif id == 1:
        # 1: 24-Tooth Precision Gear + Central Bore & 2 Lightening Holes
        var nt = 24
        for i in range(nt * 2):
            var a = Float32(i) * Float32(6.2831853) / Float32(nt * 2)
            var rad = Float32(1.62) if (i & 1) == 0 else Float32(1.28)
            _add_pt(s, cos(a) * rad, sin(a) * rad)
        _add_circ_hole(s, 0.0, 0.0, 0.52, 20)
        _add_circ_hole(s, 0.88, 0.0, 0.20, 12)
        _add_circ_hole(s, -0.88, 0.0, 0.20, 12)

    elif id == 2:
        # 2: Coastal Archipelago Island + Twin Lakes (64-vert coastline!)
        for i in range(64):
            var a = Float32(i) * Float32(6.2831853) / Float32(64)
            var rad = Float32(1.42) + sin(a * Float32(3.0)) * Float32(0.28) + cos(a * Float32(7.0)) * Float32(0.14)
            _add_pt(s, cos(a) * rad, sin(a) * rad)
        _add_circ_hole(s, -0.52, 0.28, 0.36, 16)
        _add_circ_hole(s, 0.56, -0.24, 0.40, 16)

    elif id == 3:
        # 3: Stepped Perimeter City Block + 4 Staggered Courtyards
        _add_pt(s, -1.65, -1.55); _add_pt(s, 0.40, -1.55); _add_pt(s, 0.40, -1.20)
        _add_pt(s, 1.65, -1.20); _add_pt(s, 1.65, 1.55); _add_pt(s, -0.55, 1.55)
        _add_pt(s, -0.55, 1.15); _add_pt(s, -1.65, 1.15)
        _add_rect_hole(s, -1.25, -1.15, -0.25, -0.25)
        _add_rect_hole(s, 0.20, -0.85, 1.25, -0.15)
        _add_rect_hole(s, -1.20, 0.15, -0.30, 0.80)
        _add_rect_hole(s, 0.15, 0.25, 1.20, 1.15)

    else:
        # 4: Vector Typography Glyph "B" with 2 Counters
        _add_pt(s, -1.05, -1.48); _add_pt(s, 0.42, -1.48); _add_pt(s, 0.92, -1.24)
        _add_pt(s, 1.12, -0.78); _add_pt(s, 0.96, -0.24); _add_pt(s, 0.56, -0.02)
        _add_pt(s, 0.92, 0.24); _add_pt(s, 1.02, 0.76); _add_pt(s, 0.80, 1.24)
        _add_pt(s, 0.34, 1.48); _add_pt(s, -1.05, 1.48)
        _add_rect_hole(s, -0.52, -1.05, 0.46, -0.26)
        _add_rect_hole(s, -0.52, 0.24, 0.38, 1.05)

    _run_earcut(s)


# ============================================================================
# Public C-ABI Exports
# ============================================================================

@export("ec_state_size")
def ec_state_size() abi("C") -> Int32:
    return Int32(size_of[EarcutWasmState]())


@export("ec_init")
def ec_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].step_pct = 1.0
    s[].extrude_h = 0.85
    s[].color_mode = 0
    _load_preset(s, 0)


@export("ec_set_preset")
def ec_set_preset(ptr: Int, id: Int32) abi("C"):
    _load_preset(_st(ptr), max(Int32(0), min(Int32(4), id)))


@export("ec_set_view")
def ec_set_view(ptr: Int, step_pct: Float32, extrude_h: Float32, color_mode: Int32) abi("C"):
    var s = _st(ptr)
    s[].step_pct = max(Float32(0.04), min(Float32(1.0), step_pct))
    s[].extrude_h = max(Float32(0.10), min(Float32(2.40), extrude_h))
    s[].color_mode = max(Int32(0), min(Int32(2), color_mode))
    _rebuild_extrusion(s)


@export("ec_punch_hole")
def ec_punch_hole(ptr: Int, cx: Float32, cy: Float32, rad: Float32) abi("C"):
    """Punch a live circular hole inside the active polygon and re-triangulate immediately."""
    var s = _st(ptr)
    _add_circ_hole(s, cx, cy, max(Float32(0.12), min(Float32(0.45), rad)), 12)
    _run_earcut(s)


@export("ec_commit_custom")
def ec_commit_custom(ptr: Int, n_pts: Int32, n_holes: Int32) abi("C"):
    var s = _st(ptr)
    s[].preset_id = 5
    s[].n_pts = max(Int32(3), min(Int32(MAX_PTS), n_pts))
    s[].n_holes = max(Int32(0), min(Int32(MAX_HOLES), n_holes))
    _run_earcut(s)


@export("ec_coords_ptr")
def ec_coords_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].coords[0]))

@export("ec_holes_ptr")
def ec_holes_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].holes[0]))

@export("ec_tris_ptr")
def ec_tris_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].tris[0]))

@export("ec_bridges_ptr")
def ec_bridges_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].bridges[0]))

@export("ec_zorder_ptr")
def ec_zorder_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].zorder_xy[0]))

@export("ec_gpu_verts_ptr")
def ec_gpu_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("ec_get_n_pts")
def ec_get_n_pts(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_pts

@export("ec_get_n_holes")
def ec_get_n_holes(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_holes

@export("ec_get_n_tris")
def ec_get_n_tris(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_tris

@export("ec_get_shown_tris")
def ec_get_shown_tris(ptr: Int) abi("C") -> Int32: return _st(ptr)[].shown_tris

@export("ec_get_n_bridges")
def ec_get_n_bridges(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_bridges

@export("ec_get_n_zorder")
def ec_get_n_zorder(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_zorder

@export("ec_get_gpu_vcount")
def ec_get_gpu_vcount(ptr: Int) abi("C") -> Int32: return _st(ptr)[].gpu_vcount

@export("ec_get_poly_area")
def ec_get_poly_area(ptr: Int) abi("C") -> Float32: return _st(ptr)[].poly_area

@export("ec_get_tri_area")
def ec_get_tri_area(ptr: Int) abi("C") -> Float32: return _st(ptr)[].tri_area

@export("ec_get_deviation")
def ec_get_deviation(ptr: Int) abi("C") -> Float32: return _st(ptr)[].deviation
