"""Flint BIM Studio — Pure-Mojo 1.2 Freestanding WASM32 Geometry & Precision Kernel.

Zero-heap, freestanding `wasm32-unknown-unknown` geometry algorithms designed to compile
with `-O3 --fp-mode contract=off --Werror` and be imported directly by `flint_bim_wasm.mojo`:
  - R3: Ear-Clipping Polygon Triangulator (`triangulate_poly_2d`, `geom_build_extruded_profile_2d`)
        for `IfcArbitraryClosedProfileDef` & `IfcFacetedBrep` faces (CCW/CW, convex & concave)
  - R3: Rotation-Minimizing Bishop-Frame Swept Disk Solid (`geom_build_swept_pipe`)
        for `IfcSweptDiskSolid` curved MEP pipes/rebar with analytical elbow mitering & zero twist
  - R4: Analytical Wall-Opening Boolean Subtractor (`geom_build_wall_with_void`)
        for `IfcRelVoidsElement` / `IfcOpeningElement` (watertight sill/header/jambs/piers + reveals)
        and Exact Float64 Planar Half-Space BSP Clipping (`bsp_clip_poly_plane_f64`, `geom_clip_aabb_plane`)
  - R6: True Double-Precision RTE Coordinate Split (`rte_split_f64`, `rte_ds_sub_f32`,
        `rte_world_to_local_hi_lo`) for sub-0.1 mm accuracy at UTM Easting/Northing scales
"""

from std.math import abs, cos, max, min, sin, sqrt

comptime GEOM_PI: Float32 = 3.14159265
comptime GEOM_TWO_PI: Float32 = 6.28318531
comptime POLY_MAX_VERTS: Int = 64
comptime POLY_MAX_TRIS: Int = 60
comptime BSP_POLY_MAX: Int = 32
comptime WALL_MAX_OPENINGS: Int = 4


# ----------------------------------------------------------------------
# Value Vector & RTE Types (Zero Heap, Implicitly Copyable)
# ----------------------------------------------------------------------
@fieldwise_init
struct GeomV3(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32

    @always_inline
    def __add__(self, o: GeomV3) -> GeomV3:
        return GeomV3(self.x + o.x, self.y + o.y, self.z + o.z)

    @always_inline
    def __sub__(self, o: GeomV3) -> GeomV3:
        return GeomV3(self.x - o.x, self.y - o.y, self.z - o.z)

    @always_inline
    def __mul__(self, s: Float32) -> GeomV3:
        return GeomV3(self.x * s, self.y * s, self.z * s)

    @always_inline
    def length(self) -> Float32:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @always_inline
    def normalized(self) -> GeomV3:
        var l = self.length()
        if l < Float32(1e-6):
            return GeomV3(0.0, 1.0, 0.0)
        var inv = Float32(1.0) / l
        return GeomV3(self.x * inv, self.y * inv, self.z * inv)


@always_inline
def _v3_dot(a: GeomV3, b: GeomV3) -> Float32:
    return a.x * b.x + a.y * b.y + a.z * b.z


@always_inline
def _v3_cross(a: GeomV3, b: GeomV3) -> GeomV3:
    return GeomV3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@fieldwise_init
struct RteSplit(Copyable, ImplicitlyCopyable, Movable):
    """High/low Float32 pair preserving 48 bits of Float64 mantissa."""
    var hi: Float32
    var lo: Float32


@fieldwise_init
struct RteHiLo3(Copyable, ImplicitlyCopyable, Movable):
    """Camera-relative 3D coordinate split `(hi_xyz, lo_xyz)` in Flint Y-up space."""
    var hi_x: Float32
    var hi_y: Float32
    var hi_z: Float32
    var lo_x: Float32
    var lo_y: Float32
    var lo_z: Float32


# ----------------------------------------------------------------------
# Staging Buffer Primitives (Match `flint_bim_wasm.mojo` Layout)
# ----------------------------------------------------------------------
@always_inline
def _push_vert[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
](
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    mut vert_count: Int32,
    max_verts: Int32,
    x: Float32, y: Float32, z: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    u: Float32, v: Float32,
) -> Int32:
    var base = Int(vert_count)
    if base + 1 > Int(max_verts):
        return Int32(-1)
    var p0 = base * 3
    pos[unsafe_offset=p0] = x
    pos[unsafe_offset=p0 + 1] = y
    pos[unsafe_offset=p0 + 2] = z
    norm[unsafe_offset=p0] = nx
    norm[unsafe_offset=p0 + 1] = ny
    norm[unsafe_offset=p0 + 2] = nz
    var u0 = base * 2
    uv[unsafe_offset=u0] = u
    uv[unsafe_offset=u0 + 1] = v
    vert_count = Int32(base + 1)
    return Int32(base)


@always_inline
def _push_tri_idx[
    oi: MutOrigin,
](
    idx: Pointer[UInt32, oi],
    mut idx_count: Int32,
    max_idx: Int32,
    a: Int32, b: Int32, c: Int32,
):
    var ic = Int(idx_count)
    if ic + 3 > Int(max_idx):
        return
    idx[unsafe_offset=ic] = UInt32(a)
    idx[unsafe_offset=ic + 1] = UInt32(b)
    idx[unsafe_offset=ic + 2] = UInt32(c)
    idx_count = Int32(ic + 3)


@always_inline
def _push_quad[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vert_count: Int32,
    mut idx_count: Int32,
    max_verts: Int32,
    max_idx: Int32,
    a: GeomV3, b: GeomV3, c: GeomV3, d: GeomV3,
    ua: Float32, va: Float32, ub: Float32, vb: Float32,
    uc: Float32, vc: Float32, ud: Float32, vd: Float32,
    nx: Float32, ny: Float32, nz: Float32,
):
    var base = Int(vert_count)
    var ic = Int(idx_count)
    if base + 4 > Int(max_verts) or ic + 6 > Int(max_idx):
        return
    var p0 = base * 3
    pos[unsafe_offset=p0 + 0] = a.x; pos[unsafe_offset=p0 + 1] = a.y; pos[unsafe_offset=p0 + 2] = a.z
    pos[unsafe_offset=p0 + 3] = b.x; pos[unsafe_offset=p0 + 4] = b.y; pos[unsafe_offset=p0 + 5] = b.z
    pos[unsafe_offset=p0 + 6] = c.x; pos[unsafe_offset=p0 + 7] = c.y; pos[unsafe_offset=p0 + 8] = c.z
    pos[unsafe_offset=p0 + 9] = d.x; pos[unsafe_offset=p0 + 10] = d.y; pos[unsafe_offset=p0 + 11] = d.z
    for k in range(4):
        var nk = p0 + k * 3
        norm[unsafe_offset=nk] = nx
        norm[unsafe_offset=nk + 1] = ny
        norm[unsafe_offset=nk + 2] = nz
    var u0 = base * 2
    uv[unsafe_offset=u0 + 0] = ua; uv[unsafe_offset=u0 + 1] = va
    uv[unsafe_offset=u0 + 2] = ub; uv[unsafe_offset=u0 + 3] = vb
    uv[unsafe_offset=u0 + 4] = uc; uv[unsafe_offset=u0 + 5] = vc
    uv[unsafe_offset=u0 + 6] = ud; uv[unsafe_offset=u0 + 7] = vd
    idx[unsafe_offset=ic + 0] = UInt32(base)
    idx[unsafe_offset=ic + 1] = UInt32(base + 1)
    idx[unsafe_offset=ic + 2] = UInt32(base + 2)
    idx[unsafe_offset=ic + 3] = UInt32(base)
    idx[unsafe_offset=ic + 4] = UInt32(base + 2)
    idx[unsafe_offset=ic + 5] = UInt32(base + 3)
    vert_count = Int32(base + 4)
    idx_count = Int32(ic + 6)


# ----------------------------------------------------------------------
# R3 — Ear-Clipping 2D Polygon Triangulator (`IfcArbitraryClosedProfileDef`)
# ----------------------------------------------------------------------
@always_inline
def _cross2d(
    ax: Float32, ay: Float32,
    bx: Float32, by: Float32,
    cx: Float32, cy: Float32,
) -> Float32:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def triangulate_poly_2d(
    px: Array[Float32, 64],
    py: Array[Float32, 64],
    n: Int,
    mut out_tris: Array[Int32, 180],
) -> Int32:
    """Ear-clipping triangulator for simple convex or concave 2D polygons (<= 64 verts).

    Normalizes CW input automatically to CCW so all emitted triangles have positive
    CCW winding. Deduplicates consecutive identical points and closing vertices
    (common in IFC `IfcPolyline`). Writes `3 * tri_count` vertex indices into
    `out_tris` and returns `tri_count` (max 60).
    """
    var cnt = min(n, POLY_MAX_VERTS)
    if cnt < 3:
        return Int32(0)

    var ring = Array[Int32, POLY_MAX_VERTS](fill=0)
    var m = 0
    for i in range(cnt):
        if m > 0:
            var prev_idx = Int(ring[m - 1])
            var dx = px[i] - px[prev_idx]
            var dy = py[i] - py[prev_idx]
            if dx * dx + dy * dy < Float32(1e-10):
                continue
        ring[m] = Int32(i)
        m += 1

    # Strip duplicated closing point equal to first point
    while m > 2:
        var f_idx = Int(ring[0])
        var l_idx = Int(ring[m - 1])
        var dx = px[l_idx] - px[f_idx]
        var dy = py[l_idx] - py[f_idx]
        if dx * dx + dy * dy < Float32(1e-10):
            m -= 1
        else:
            break

    if m < 3:
        return Int32(0)

    # Compute signed 2x area to detect CW vs CCW winding
    var area2 = Float32(0.0)
    for i in range(m):
        var ia = Int(ring[i])
        var ib = Int(ring[(i + 1) % m])
        area2 += px[ia] * py[ib] - px[ib] * py[ia]

    if abs(area2) < Float32(1e-10):
        return Int32(0)

    # Normalize to CCW winding
    if area2 < Float32(0.0):
        var lo = 0
        var hi = m - 1
        while lo < hi:
            var tmp = ring[lo]
            ring[lo] = ring[hi]
            ring[hi] = tmp
            lo += 1
            hi -= 1

    var tri_count = 0
    var eps = Float32(1e-7)

    while m > 3 and tri_count < POLY_MAX_TRIS:
        var best_i = -1
        var best_score = Float32(-1.0)

        for i in range(m):
            var pi = (i + m - 1) % m
            var ni = (i + 1) % m
            var ia = Int(ring[pi])
            var ib = Int(ring[i])
            var ic = Int(ring[ni])
            var ax = px[ia]; var ay = py[ia]
            var bx = px[ib]; var by = py[ib]
            var cx = px[ic]; var cy = py[ic]
            var cr = _cross2d(ax, ay, bx, by, cx, cy)
            if cr <= eps:
                continue

            var is_ear = True
            for k in range(m):
                if k == pi or k == i or k == ni:
                    continue
                var iq = Int(ring[k])
                var qx = px[iq]; var qy = py[iq]
                # Skip vertices coincident with triangle corners
                var da2 = (qx - ax) * (qx - ax) + (qy - ay) * (qy - ay)
                var db2 = (qx - bx) * (qx - bx) + (qy - by) * (qy - by)
                var dc2 = (qx - cx) * (qx - cx) + (qy - cy) * (qy - cy)
                if da2 < Float32(1e-10) or db2 < Float32(1e-10) or dc2 < Float32(1e-10):
                    continue
                var c1 = _cross2d(ax, ay, bx, by, qx, qy)
                var c2 = _cross2d(bx, by, cx, cy, qx, qy)
                var c3 = _cross2d(cx, cy, ax, ay, qx, qy)
                if c1 >= -eps and c2 >= -eps and c3 >= -eps:
                    is_ear = False
                    break

            if is_ear:
                var e1 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
                var e2 = (cx - bx) * (cx - bx) + (cy - by) * (cy - by)
                var e3 = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy)
                var score = cr / max(Float32(1e-7), e1 + e2 + e3)
                if score > best_score:
                    best_score = score
                    best_i = i

        # Degenerate-geometry fallback: clip most convex remaining vertex to guarantee termination
        if best_i < 0:
            var max_cr = Float32(-1e30)
            for i in range(m):
                var pi = (i + m - 1) % m
                var ni = (i + 1) % m
                var ia = Int(ring[pi]); var ib = Int(ring[i]); var ic = Int(ring[ni])
                var cr = _cross2d(px[ia], py[ia], px[ib], py[ib], px[ic], py[ic])
                if cr > max_cr:
                    max_cr = cr
                    best_i = i

        var pi_best = (best_i + m - 1) % m
        var ni_best = (best_i + 1) % m
        var o = tri_count * 3
        out_tris[o + 0] = ring[pi_best]
        out_tris[o + 1] = ring[best_i]
        out_tris[o + 2] = ring[ni_best]
        tri_count += 1

        for j in range(best_i, m - 1):
            ring[j] = ring[j + 1]
        m -= 1

    if m == 3 and tri_count < POLY_MAX_TRIS:
        var o = tri_count * 3
        out_tris[o + 0] = ring[0]
        out_tris[o + 1] = ring[1]
        out_tris[o + 2] = ring[2]
        tri_count += 1

    return Int32(tri_count)


def geom_build_extruded_profile_2d[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    px: Array[Float32, 64],
    pz: Array[Float32, 64],
    n: Int,
    y0: Float32,
    y1: Float32,
    tile: Float32,
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vert_count: Int32,
    mut idx_count: Int32,
    max_verts: Int32,
    max_idx: Int32,
) -> Int32:
    """Extrude an arbitrary 2D `(X, Z)` IFC profile vertically over `[y0, y1]` into a
    watertight 3D solid (top cap, bottom cap, and perimeter walls) using `triangulate_poly_2d`.
    """
    var start_verts = vert_count
    var tris = Array[Int32, 180](fill=0)
    var tri_n = Int(triangulate_poly_2d(px, pz, n, tris))
    if tri_n <= 0:
        return Int32(0)

    var ay0 = min(y0, y1)
    var ay1 = max(y0, y1)
    var inv_t = Float32(1.0) / max(Float32(0.1), tile)
    var cnt = min(n, POLY_MAX_VERTS)

    # Top cap (+Y): in XZ with Y-up, (a, c, b) gives +Y normal when (a, b, c) is CCW in (X, Z)
    var top_base = vert_count
    for i in range(cnt):
        if _push_vert(pos, norm, uv, vert_count, max_verts, px[i], ay1, pz[i], 0.0, 1.0, 0.0, px[i] * inv_t, pz[i] * inv_t) < 0:
            return vert_count - start_verts
    for t in range(tri_n):
        var a = top_base + tris[t * 3 + 0]
        var b = top_base + tris[t * 3 + 1]
        var c = top_base + tris[t * 3 + 2]
        _push_tri_idx(idx, idx_count, max_idx, a, c, b)

    # Bottom cap (-Y)
    var bot_base = vert_count
    for i in range(cnt):
        if _push_vert(pos, norm, uv, vert_count, max_verts, px[i], ay0, pz[i], 0.0, -1.0, 0.0, px[i] * inv_t, pz[i] * inv_t) < 0:
            return vert_count - start_verts
    for t in range(tri_n):
        var a = bot_base + tris[t * 3 + 0]
        var b = bot_base + tris[t * 3 + 1]
        var c = bot_base + tris[t * 3 + 2]
        _push_tri_idx(idx, idx_count, max_idx, a, b, c)

    # Perimeter side quads (normalize orientation from signed XZ area)
    var area2 = Float32(0.0)
    for i in range(cnt):
        var j = (i + 1) % cnt
        area2 += px[i] * pz[j] - px[j] * pz[i]
    var ccw_xz = area2 >= Float32(0.0)
    var uy = (ay1 - ay0) * inv_t
    var acc_u = Float32(0.0)

    for i in range(cnt):
        var j = (i + 1) % cnt
        var x_a = px[i]; var z_a = pz[i]
        var x_b = px[j]; var z_b = pz[j]
        var ex = x_b - x_a
        var ez = z_b - z_a
        var elen = sqrt(ex * ex + ez * ez)
        if elen < Float32(1e-5):
            continue
        var inv_l = Float32(1.0) / elen
        # Outward normal in XZ: right-hand of CCW edge (ex, ez) is (ez, -ex)
        var nx = (ez * inv_l) if ccw_xz else (-ez * inv_l)
        var nz = (-ex * inv_l) if ccw_xz else (ex * inv_l)
        var u0 = acc_u * inv_t
        var u1 = (acc_u + elen) * inv_t
        acc_u += elen
        if ccw_xz:
            _push_quad(
                pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                GeomV3(x_a, ay0, z_a), GeomV3(x_a, ay1, z_a),
                GeomV3(x_b, ay1, z_b), GeomV3(x_b, ay0, z_b),
                u0, 0.0, u0, uy, u1, uy, u1, 0.0,
                nx, 0.0, nz,
            )
        else:
            _push_quad(
                pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                GeomV3(x_a, ay0, z_a), GeomV3(x_b, ay0, z_b),
                GeomV3(x_b, ay1, z_b), GeomV3(x_a, ay1, z_a),
                u0, 0.0, u1, 0.0, u1, uy, u0, uy,
                nx, 0.0, nz,
            )

    return vert_count - start_verts


# ----------------------------------------------------------------------
# R3 — Bishop-Frame Swept Disk Solid (`IfcSweptDiskSolid`)
# ----------------------------------------------------------------------
@always_inline
def _load_spine_v3[os: Origin](spine_xyz: Pointer[Float32, os], k: Int) -> GeomV3:
    var o = k * 3
    return GeomV3(
        spine_xyz[unsafe_offset=o + 0],
        spine_xyz[unsafe_offset=o + 1],
        spine_xyz[unsafe_offset=o + 2],
    )


def geom_build_swept_pipe[
    os: Origin,
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    spine_xyz: Pointer[Float32, os],
    num_pts: Int,
    radius: Float32,
    segs: Int,
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vert_count: Int32,
    mut idx_count: Int32,
    max_verts: Int32,
    max_idx: Int32,
) -> Int32:
    """Build a watertight `IfcSweptDiskSolid` curved MEP pipe or rebar along a 3D spine.

    Uses Wang (2008) double-reflection rotation-minimizing parallel transport (Bishop frames)
    plus analytical miter compensation at 45°/90° bends so swept tubes have zero Frenet
    twist artifacts and constant pipe diameter across elbows. Writes directly into the
    caller's mesh staging pointers and returns the number of vertices emitted.
    """
    if num_pts < 2 or radius <= Float32(1e-5):
        return Int32(0)

    var start_verts = vert_count
    var s_cnt = max(3, min(32, segs))
    var ring_stride = s_cnt + 1
    var inv_circ = Float32(1.0) / max(Float32(0.05), GEOM_TWO_PI * radius)

    # Locate first non-degenerate tangent along spine
    var p0 = _load_spine_v3(spine_xyz, 0)
    var t_init = GeomV3(0.0, 0.0, 0.0)
    var found_tan = False
    for k in range(1, num_pts):
        var d = _load_spine_v3(spine_xyz, k) - p0
        if d.length() > Float32(1e-5):
            t_init = d.normalized()
            found_tan = True
            break
    if not found_tan:
        return Int32(0)

    # Initial orthonormal Bishop frame (R, S, T) with R x S == T
    var ref_up = GeomV3(1.0, 0.0, 0.0) if abs(t_init.x) < Float32(0.9) else GeomV3(0.0, 1.0, 0.0)
    var frame_r = _v3_cross(t_init, ref_up).normalized()
    var frame_s = _v3_cross(t_init, frame_r).normalized()
    var frame_t = t_init

    var start_r = frame_r
    var start_s = frame_s
    var start_t = frame_t

    var p_prev = p0
    var arc_len = Float32(0.0)
    var prev_ring_base: Int32 = -1
    var last_valid_p = p0

    for k in range(num_pts):
        var pk = _load_spine_v3(spine_xyz, k)
        var d_in = frame_t
        var t_k: GeomV3
        var has_bend = False

        if k == 0:
            d_in = t_init
            t_k = t_init
        elif k == num_pts - 1:
            var seg_in = pk - p_prev
            if seg_in.length() > Float32(1e-5):
                d_in = seg_in.normalized()
            t_k = d_in
        else:
            var seg_in = pk - p_prev
            if seg_in.length() > Float32(1e-5):
                d_in = seg_in.normalized()
            t_k = d_in
            var p_next = _load_spine_v3(spine_xyz, k + 1)
            var seg_out = p_next - pk
            if seg_out.length() > Float32(1e-5):
                var d_out = seg_out.normalized()
                var t_sum = d_in + d_out
                if t_sum.length() > Float32(1e-5):
                    t_k = t_sum.normalized()
                    has_bend = True

        if k > 0:
            var v1 = pk - p_prev
            var seg_len = v1.length()
            if seg_len < Float32(1e-5):
                continue
            arc_len += seg_len

            # Wang (2008) double-reflection parallel transport (Bishop frame)
            var c1 = _v3_dot(v1, v1)
            var inv_c1 = Float32(2.0) / c1
            var r_l = frame_r - v1 * (inv_c1 * _v3_dot(v1, frame_r))
            var t_l = frame_t - v1 * (inv_c1 * _v3_dot(v1, frame_t))
            var v2 = t_k - t_l
            var c2 = _v3_dot(v2, v2)
            if c2 > Float32(1e-10):
                frame_r = r_l - v2 * ((Float32(2.0) / c2) * _v3_dot(v2, r_l))
            else:
                frame_r = r_l
            # Re-orthogonalize against t_k
            frame_r = (frame_r - t_k * _v3_dot(frame_r, t_k)).normalized()
            frame_s = _v3_cross(t_k, frame_r).normalized()
            frame_t = t_k

        # Analytical miter ellipse scale in bend plane so elbows never pinch
        var miter_axis = GeomV3(0.0, 0.0, 0.0)
        var miter_extra = Float32(0.0)
        if has_bend:
            var cos_half = _v3_dot(d_in, frame_t)
            if cos_half < Float32(0.9999) and cos_half > Float32(0.25):
                var m_raw = d_in - frame_t * cos_half
                var m_len = m_raw.length()
                if m_len > Float32(1e-5):
                    miter_axis = m_raw * (Float32(1.0) / m_len)
                    var m_scale = min(Float32(1.85), Float32(1.0) / max(Float32(0.54), cos_half))
                    miter_extra = m_scale - Float32(1.0)

        if Int(vert_count) + ring_stride > Int(max_verts):
            break

        var curr_ring_base = vert_count
        var v_coord = arc_len * inv_circ
        for s in range(ring_stride):
            var ang = Float32(s) / Float32(s_cnt) * GEOM_TWO_PI
            var ca = cos(ang)
            var sa = sin(ang)
            var radial = frame_r * ca + frame_s * sa
            var off = radial * radius
            if miter_extra > Float32(0.0):
                var proj = _v3_dot(radial, miter_axis)
                off = (radial + miter_axis * (proj * miter_extra)) * radius
            var vp = pk + off
            var u_coord = Float32(s) / Float32(s_cnt)
            _ = _push_vert(
                pos, norm, uv, vert_count, max_verts,
                vp.x, vp.y, vp.z,
                radial.x, radial.y, radial.z,
                u_coord, v_coord,
            )

        if prev_ring_base >= 0:
            for s in range(s_cnt):
                var v00 = prev_ring_base + Int32(s)
                var v01 = prev_ring_base + Int32(s + 1)
                var v10 = curr_ring_base + Int32(s)
                var v11 = curr_ring_base + Int32(s + 1)
                _push_tri_idx(idx, idx_count, max_idx, v00, v01, v11)
                _push_tri_idx(idx, idx_count, max_idx, v00, v11, v10)

        prev_ring_base = curr_ring_base
        p_prev = pk
        last_valid_p = pk

    if prev_ring_base < 0:
        return vert_count - start_verts

    # Start Cap (normal = -start_t) for watertight solid
    var sc_center = _push_vert(
        pos, norm, uv, vert_count, max_verts,
        p0.x, p0.y, p0.z,
        -start_t.x, -start_t.y, -start_t.z,
        0.5, 0.5,
    )
    if sc_center >= 0 and Int(vert_count) + s_cnt <= Int(max_verts):
        var sc_ring = vert_count
        for s in range(s_cnt):
            var ang = Float32(s) / Float32(s_cnt) * GEOM_TWO_PI
            var ca = cos(ang); var sa = sin(ang)
            var vp = p0 + (start_r * ca + start_s * sa) * radius
            _ = _push_vert(
                pos, norm, uv, vert_count, max_verts,
                vp.x, vp.y, vp.z,
                -start_t.x, -start_t.y, -start_t.z,
                Float32(0.5) + Float32(0.5) * ca, Float32(0.5) + Float32(0.5) * sa,
            )
        for s in range(s_cnt):
            var sn = (s + 1) % s_cnt
            _push_tri_idx(idx, idx_count, max_idx, sc_center, sc_ring + Int32(sn), sc_ring + Int32(s))

    # End Cap (normal = +frame_t) for watertight solid
    var ec_center = _push_vert(
        pos, norm, uv, vert_count, max_verts,
        last_valid_p.x, last_valid_p.y, last_valid_p.z,
        frame_t.x, frame_t.y, frame_t.z,
        0.5, 0.5,
    )
    if ec_center >= 0 and Int(vert_count) + s_cnt <= Int(max_verts):
        var ec_ring = vert_count
        for s in range(s_cnt):
            var ang = Float32(s) / Float32(s_cnt) * GEOM_TWO_PI
            var ca = cos(ang); var sa = sin(ang)
            var vp = last_valid_p + (frame_r * ca + frame_s * sa) * radius
            _ = _push_vert(
                pos, norm, uv, vert_count, max_verts,
                vp.x, vp.y, vp.z,
                frame_t.x, frame_t.y, frame_t.z,
                Float32(0.5) + Float32(0.5) * ca, Float32(0.5) + Float32(0.5) * sa,
            )
        for s in range(s_cnt):
            var sn = (s + 1) % s_cnt
            _push_tri_idx(idx, idx_count, max_idx, ec_center, ec_ring + Int32(s), ec_ring + Int32(sn))

    return vert_count - start_verts


# ----------------------------------------------------------------------
# R4 — Analytical Wall-Opening Boolean Subtractor (`IfcRelVoidsElement`)
# ----------------------------------------------------------------------
@always_inline
def _sort_dedup_10(mut arr: Array[Float32, 10], count: Int) -> Int:
    """Insertion-sort + epsilon-deduplicate up to 10 coordinate cuts in place."""
    for i in range(1, count):
        var key = arr[i]
        var j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key

    var out_n = 0
    for i in range(count):
        if out_n == 0 or (arr[i] - arr[out_n - 1]) > Float32(1e-4):
            arr[out_n] = arr[i]
            out_n += 1
    return out_n


def geom_build_wall_with_void[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    x0: Float32, y0: Float32, z0: Float32,
    x1: Float32, y1: Float32, z1: Float32,
    open_u0: Array[Float32, 4],
    open_v0: Array[Float32, 4],
    open_u1: Array[Float32, 4],
    open_v1: Array[Float32, 4],
    num_openings: Int,
    tile: Float32,
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vert_count: Int32,
    mut idx_count: Int32,
    max_verts: Int32,
    max_idx: Int32,
) -> Int32:
    """Analytically subtract up to 4 rectangular openings (`IfcOpeningElement`) from a wall AABB.

    Auto-detects the wall's thin axis:
      - If `dz <= dx`: wall runs along X (`U = world X`, `V = world Y`, thickness `W = world Z`).
      - Else:          wall runs along Z (`U = world Z`, `V = world Y`, thickness `W = world X`).
    Opening bounds `(open_u0[k], open_v0[k]) - (open_u1[k], open_v1[k])` are in world `(U, V)`
    coordinates and clamped to the wall face. Partitions the wall into exact boundary-only
    watertight panels (sill, header, left/right jambs, piers) PLUS interior jamb/sill/head
    reveal faces with proper outward/inward normals and continuous world-space UVs.
    Zero internal coplanar faces, zero z-fighting, 100% watertight solid!
    """
    var start_verts = vert_count
    var ax0 = min(x0, x1); var ax1 = max(x0, x1)
    var ay0 = min(y0, y1); var ay1 = max(y0, y1)
    var az0 = min(z0, z1); var az1 = max(z0, z1)
    var dx = ax1 - ax0
    var dy = ay1 - ay0
    var dz = az1 - az0
    if dx < Float32(1e-4) or dy < Float32(1e-4) or dz < Float32(1e-4):
        return Int32(0)

    var along_x = dz <= dx
    var wu0 = ax0 if along_x else az0
    var wu1 = ax1 if along_x else az1
    var wv0 = ay0
    var wv1 = ay1
    var ww0 = az0 if along_x else ax0
    var ww1 = az1 if along_x else ax1
    var inv_t = Float32(1.0) / max(Float32(0.1), tile)

    # Clamp valid openings into wall face bounds
    var n_req = max(0, min(WALL_MAX_OPENINGS, num_openings))
    var vu0 = Array[Float32, 4](fill=0.0)
    var vv0 = Array[Float32, 4](fill=0.0)
    var vu1 = Array[Float32, 4](fill=0.0)
    var vv1 = Array[Float32, 4](fill=0.0)
    var valid_n = 0

    var us = Array[Float32, 10](fill=0.0)
    var vs = Array[Float32, 10](fill=0.0)
    us[0] = wu0; us[1] = wu1
    vs[0] = wv0; vs[1] = wv1
    var u_cnt = 2
    var v_cnt = 2

    for k in range(n_req):
        var cu0 = max(wu0, min(open_u0[k], open_u1[k]))
        var cu1 = min(wu1, max(open_u0[k], open_u1[k]))
        var cv0 = max(wv0, min(open_v0[k], open_v1[k]))
        var cv1 = min(wv1, max(open_v0[k], open_v1[k]))
        if cu1 - cu0 > Float32(1e-3) and cv1 - cv0 > Float32(1e-3):
            vu0[valid_n] = cu0; vu1[valid_n] = cu1
            vv0[valid_n] = cv0; vv1[valid_n] = cv1
            valid_n += 1
            us[u_cnt] = cu0; us[u_cnt + 1] = cu1; u_cnt += 2
            vs[v_cnt] = cv0; vs[v_cnt + 1] = cv1; v_cnt += 2

    var nu = _sort_dedup_10(us, u_cnt)
    var nv = _sort_dedup_10(vs, v_cnt)
    var cols = nu - 1
    var rows = nv - 1
    if cols <= 0 or rows <= 0:
        return Int32(0)

    # Build 9x9 solid occupancy grid (1 = solid masonry/drywall, 0 = opening void)
    var solid = Array[Int32, 81](fill=1)
    for r in range(rows):
        var vm = (vs[r] + vs[r + 1]) * Float32(0.5)
        for c in range(cols):
            var um = (us[c] + us[c + 1]) * Float32(0.5)
            var is_void = False
            for k in range(valid_n):
                if um > vu0[k] and um < vu1[k] and vm > vv0[k] and vm < vv1[k]:
                    is_void = True
                    break
            solid[r * 9 + c] = Int32(0) if is_void else Int32(1)

    var uw = (ww1 - ww0) * inv_t

    # 1. Front (+W) & Back (-W) main wall faces (horizontally merged contiguous strips)
    for r in range(rows):
        var fa_v0 = vs[r]
        var fa_v1 = vs[r + 1]
        var tv0 = (fa_v0 - wv0) * inv_t
        var tv1 = (fa_v1 - wv0) * inv_t
        var c = 0
        while c < cols:
            if solid[r * 9 + c] == 0:
                c += 1
                continue
            var c_end = c + 1
            while c_end < cols and solid[r * 9 + c_end] == 1:
                c_end += 1
            var fa_u0 = us[c]
            var fa_u1 = us[c_end]
            var tu0 = (fa_u0 - wu0) * inv_t
            var tu1 = (fa_u1 - wu0) * inv_t

            if along_x:
                # +Z front
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(fa_u0, fa_v0, ww1), GeomV3(fa_u1, fa_v0, ww1),
                    GeomV3(fa_u1, fa_v1, ww1), GeomV3(fa_u0, fa_v1, ww1),
                    tu0, tv0, tu1, tv0, tu1, tv1, tu0, tv1,
                    0.0, 0.0, 1.0,
                )
                # -Z back
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(fa_u1, fa_v0, ww0), GeomV3(fa_u0, fa_v0, ww0),
                    GeomV3(fa_u0, fa_v1, ww0), GeomV3(fa_u1, fa_v1, ww0),
                    tu0, tv0, tu1, tv0, tu1, tv1, tu0, tv1,
                    0.0, 0.0, -1.0,
                )
            else:
                # +X front
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(ww1, fa_v0, fa_u1), GeomV3(ww1, fa_v0, fa_u0),
                    GeomV3(ww1, fa_v1, fa_u0), GeomV3(ww1, fa_v1, fa_u1),
                    tu0, tv0, tu1, tv0, tu1, tv1, tu0, tv1,
                    1.0, 0.0, 0.0,
                )
                # -X back
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(ww0, fa_v0, fa_u0), GeomV3(ww0, fa_v0, fa_u1),
                    GeomV3(ww0, fa_v1, fa_u1), GeomV3(ww0, fa_v1, fa_u0),
                    tu0, tv0, tu1, tv0, tu1, tv1, tu0, tv1,
                    -1.0, 0.0, 0.0,
                )
            c = c_end

    # 2. Vertical U-boundary faces: wall endcaps AND opening left/right jamb reveals
    for c in range(cols):
        # -U face (left wall endcap when c==0, or right-jamb opening reveal facing -U)
        var r = 0
        while r < rows:
            var need_neg_u = solid[r * 9 + c] == 1 and (c == 0 or solid[r * 9 + (c - 1)] == 0)
            if not need_neg_u:
                r += 1
                continue
            var r_end = r + 1
            while r_end < rows and solid[r_end * 9 + c] == 1 and (c == 0 or solid[r_end * 9 + (c - 1)] == 0):
                r_end += 1
            var fu = us[c]
            var fv0 = vs[r]; var fv1 = vs[r_end]
            var tv0 = (fv0 - wv0) * inv_t; var tv1 = (fv1 - wv0) * inv_t
            if along_x:
                # -X normal
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(fu, fv0, ww0), GeomV3(fu, fv0, ww1),
                    GeomV3(fu, fv1, ww1), GeomV3(fu, fv1, ww0),
                    0.0, tv0, uw, tv0, uw, tv1, 0.0, tv1,
                    -1.0, 0.0, 0.0,
                )
            else:
                # -Z normal
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(ww1, fv0, fu), GeomV3(ww0, fv0, fu),
                    GeomV3(ww0, fv1, fu), GeomV3(ww1, fv1, fu),
                    0.0, tv0, uw, tv0, uw, tv1, 0.0, tv1,
                    0.0, 0.0, -1.0,
                )
            r = r_end

        # +U face (right wall endcap when c==cols-1, or left-jamb opening reveal facing +U)
        r = 0
        while r < rows:
            var need_pos_u = solid[r * 9 + c] == 1 and (c == cols - 1 or solid[r * 9 + (c + 1)] == 0)
            if not need_pos_u:
                r += 1
                continue
            var r_end = r + 1
            while r_end < rows and solid[r_end * 9 + c] == 1 and (c == cols - 1 or solid[r_end * 9 + (c + 1)] == 0):
                r_end += 1
            var fu = us[c + 1]
            var fv0 = vs[r]; var fv1 = vs[r_end]
            var tv0 = (fv0 - wv0) * inv_t; var tv1 = (fv1 - wv0) * inv_t
            if along_x:
                # +X normal
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(fu, fv0, ww1), GeomV3(fu, fv0, ww0),
                    GeomV3(fu, fv1, ww0), GeomV3(fu, fv1, ww1),
                    0.0, tv0, uw, tv0, uw, tv1, 0.0, tv1,
                    1.0, 0.0, 0.0,
                )
            else:
                # +Z normal
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(ww0, fv0, fu), GeomV3(ww1, fv0, fu),
                    GeomV3(ww1, fv1, fu), GeomV3(ww0, fv1, fu),
                    0.0, tv0, uw, tv0, uw, tv1, 0.0, tv1,
                    0.0, 0.0, 1.0,
                )
            r = r_end

    # 3. Horizontal V-boundary faces: wall top/bottom AND opening sill/head reveals
    for r in range(rows):
        # -Y face (wall bottom when r==0, or opening head/lintel reveal facing -Y)
        var c = 0
        while c < cols:
            var need_neg_v = solid[r * 9 + c] == 1 and (r == 0 or solid[(r - 1) * 9 + c] == 0)
            if not need_neg_v:
                c += 1
                continue
            var c_end = c + 1
            while c_end < cols and solid[r * 9 + c_end] == 1 and (r == 0 or solid[(r - 1) * 9 + c_end] == 0):
                c_end += 1
            var fv = vs[r]
            var fu0 = us[c]; var fu1 = us[c_end]
            var tu0 = (fu0 - wu0) * inv_t; var tu1 = (fu1 - wu0) * inv_t
            if along_x:
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(fu0, fv, ww0), GeomV3(fu1, fv, ww0),
                    GeomV3(fu1, fv, ww1), GeomV3(fu0, fv, ww1),
                    tu0, 0.0, tu1, 0.0, tu1, uw, tu0, uw,
                    0.0, -1.0, 0.0,
                )
            else:
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(ww0, fv, fu0), GeomV3(ww1, fv, fu0),
                    GeomV3(ww1, fv, fu1), GeomV3(ww0, fv, fu1),
                    0.0, tu0, uw, tu0, uw, tu1, 0.0, tu1,
                    0.0, -1.0, 0.0,
                )
            c = c_end

        # +Y face (wall top when r==rows-1, or opening sill reveal facing +Y)
        c = 0
        while c < cols:
            var need_pos_v = solid[r * 9 + c] == 1 and (r == rows - 1 or solid[(r + 1) * 9 + c] == 0)
            if not need_pos_v:
                c += 1
                continue
            var c_end = c + 1
            while c_end < cols and solid[r * 9 + c_end] == 1 and (r == rows - 1 or solid[(r + 1) * 9 + c_end] == 0):
                c_end += 1
            var fv = vs[r + 1]
            var fu0 = us[c]; var fu1 = us[c_end]
            var tu0 = (fu0 - wu0) * inv_t; var tu1 = (fu1 - wu0) * inv_t
            if along_x:
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(fu0, fv, ww1), GeomV3(fu1, fv, ww1),
                    GeomV3(fu1, fv, ww0), GeomV3(fu0, fv, ww0),
                    tu0, 0.0, tu1, 0.0, tu1, uw, tu0, uw,
                    0.0, 1.0, 0.0,
                )
            else:
                _push_quad(
                    pos, norm, uv, idx, vert_count, idx_count, max_verts, max_idx,
                    GeomV3(ww0, fv, fu1), GeomV3(ww1, fv, fu1),
                    GeomV3(ww1, fv, fu0), GeomV3(ww0, fv, fu0),
                    0.0, tu1, uw, tu1, uw, tu0, 0.0, tu0,
                    0.0, 1.0, 0.0,
                )
            c = c_end

    return vert_count - start_verts


# ----------------------------------------------------------------------
# R4 — Exact Float64 Planar Half-Space BSP Clipping & Section Cutter
# ----------------------------------------------------------------------
@always_inline
def _append_bsp_pt(
    mut ox: Array[Float64, BSP_POLY_MAX],
    mut oy: Array[Float64, BSP_POLY_MAX],
    mut oz: Array[Float64, BSP_POLY_MAX],
    mut out_n: Int,
    px: Float64, py: Float64, pz: Float64,
):
    if out_n >= BSP_POLY_MAX:
        return
    if out_n > 0:
        var dx = px - ox[out_n - 1]
        var dy = py - oy[out_n - 1]
        var dz = pz - oz[out_n - 1]
        if dx * dx + dy * dy + dz * dz < Float64(1e-16):
            return
    ox[out_n] = px
    oy[out_n] = py
    oz[out_n] = pz
    out_n += 1


def bsp_clip_poly_plane_f64(
    in_x: Array[Float64, 32],
    in_y: Array[Float64, 32],
    in_z: Array[Float64, 32],
    in_n: Int,
    nx: Float64,
    ny: Float64,
    nz: Float64,
    d: Float64,
    mut out_x: Array[Float64, 32],
    mut out_y: Array[Float64, 32],
    mut out_z: Array[Float64, 32],
) -> Int32:
    """Exact Float64 Sutherland-Hodgman polygon clip against half-space `dot(N, P) + d >= 0`.

    Writes surviving vertices into `(out_x, out_y, out_z)` and returns the output vertex count
    (0 if completely clipped away, or >= 3 for a valid polygon).
    """
    var cnt = min(in_n, BSP_POLY_MAX)
    if cnt < 3:
        return Int32(0)

    var eps = Float64(1e-9)
    var out_n = 0

    for i in range(cnt):
        var j = (i + 1) % cnt
        var ax = in_x[i]; var ay = in_y[i]; var az = in_z[i]
        var bx = in_x[j]; var by = in_y[j]; var bz = in_z[j]
        var da = nx * ax + ny * ay + nz * az + d
        var db = nx * bx + ny * by + nz * bz + d
        var a_in = da >= -eps
        var b_in = db >= -eps

        if a_in:
            _append_bsp_pt(out_x, out_y, out_z, out_n, ax, ay, az)
            if not b_in:
                var denom = da - db
                if abs(denom) > Float64(1e-15):
                    var t = da / denom
                    _append_bsp_pt(
                        out_x, out_y, out_z, out_n,
                        ax + (bx - ax) * t,
                        ay + (by - ay) * t,
                        az + (bz - az) * t,
                    )
        elif b_in:
            var denom = da - db
            if abs(denom) > Float64(1e-15):
                var t = da / denom
                _append_bsp_pt(
                    out_x, out_y, out_z, out_n,
                    ax + (bx - ax) * t,
                    ay + (by - ay) * t,
                    az + (bz - az) * t,
                )

    # Deduplicate closing vertex if identical to first
    while out_n > 2:
        var dx = out_x[out_n - 1] - out_x[0]
        var dy = out_y[out_n - 1] - out_y[0]
        var dz = out_z[out_n - 1] - out_z[0]
        if dx * dx + dy * dy + dz * dz < Float64(1e-16):
            out_n -= 1
        else:
            break

    if out_n < 3:
        return Int32(0)
    return Int32(out_n)


def geom_clip_aabb_plane(
    x0: Float64, y0: Float64, z0: Float64,
    x1: Float64, y1: Float64, z1: Float64,
    nx: Float64, ny: Float64, nz: Float64, d: Float64,
    mut out_x: Array[Float64, 16],
    mut out_y: Array[Float64, 16],
    mut out_z: Array[Float64, 16],
    mut out_count: Int32,
) -> Float64:
    """Compute exact planar cross-section polygon of AABB `(x0,y0,z0)-(x1,y1,z1)` cut by
    plane `nx*x + ny*y + nz*z + d = 0` using Float64 BSP clipping against all 6 box faces.

    Writes CCW-ordered intersection polygon vertices (3..6 vertices, or 0 if disjoint) into
    `(out_x, out_y, out_z)`, sets `out_count`, and returns exact cross-section area in m².
    """
    out_count = Int32(0)
    var nlen = sqrt(nx * nx + ny * ny + nz * nz)
    if nlen < Float64(1e-12):
        return Float64(0.0)

    var inv_n = Float64(1.0) / nlen
    var ux = nx * inv_n
    var uy = ny * inv_n
    var uz = nz * inv_n
    var ud = d * inv_n

    var ax0 = min(x0, x1); var ax1 = max(x0, x1)
    var ay0 = min(y0, y1); var ay1 = max(y0, y1)
    var az0 = min(z0, z1); var az1 = max(z0, z1)

    # Project AABB center onto the cutting plane and build an orthonormal basis (T, B)
    var cx = (ax0 + ax1) * Float64(0.5)
    var cy = (ay0 + ay1) * Float64(0.5)
    var cz = (az0 + az1) * Float64(0.5)
    var dist_c = ux * cx + uy * cy + uz * cz + ud
    var px0 = cx - ux * dist_c
    var py0 = cy - uy * dist_c
    var pz0 = cz - uz * dist_c

    # Reference vector least aligned with N
    var rx = Float64(1.0) if abs(ux) < Float64(0.9) else Float64(0.0)
    var ry = Float64(0.0) if abs(ux) < Float64(0.9) else Float64(1.0)
    var rz = Float64(0.0)

    # T = normalize(N x ref), B = N x T -> (T, B, N) right-handed (CCW around +N)
    var tx = uy * rz - uz * ry
    var ty = uz * rx - ux * rz
    var tz = ux * ry - uy * rx
    var tlen = sqrt(tx * tx + ty * ty + tz * tz)
    if tlen < Float64(1e-12):
        return Float64(0.0)
    var inv_t = Float64(1.0) / tlen
    tx *= inv_t; ty *= inv_t; tz *= inv_t

    var bx = uy * tz - uz * ty
    var by = uz * tx - ux * tz
    var bz = ux * ty - uy * tx

    var span = Float64(2.0) * ((ax1 - ax0) + (ay1 - ay0) + (az1 - az0) + Float64(1.0))

    var cur_x = Array[Float64, BSP_POLY_MAX](fill=0.0)
    var cur_y = Array[Float64, BSP_POLY_MAX](fill=0.0)
    var cur_z = Array[Float64, BSP_POLY_MAX](fill=0.0)
    var nxt_x = Array[Float64, BSP_POLY_MAX](fill=0.0)
    var nxt_y = Array[Float64, BSP_POLY_MAX](fill=0.0)
    var nxt_z = Array[Float64, BSP_POLY_MAX](fill=0.0)

    # Seed huge CCW square on the section plane
    cur_x[0] = px0 + (-tx - bx) * span; cur_y[0] = py0 + (-ty - by) * span; cur_z[0] = pz0 + (-tz - bz) * span
    cur_x[1] = px0 + ( tx - bx) * span; cur_y[1] = py0 + ( ty - by) * span; cur_z[1] = pz0 + ( tz - bz) * span
    cur_x[2] = px0 + ( tx + bx) * span; cur_y[2] = py0 + ( ty + by) * span; cur_z[2] = pz0 + ( tz + bz) * span
    cur_x[3] = px0 + (-tx + bx) * span; cur_y[3] = py0 + (-ty + by) * span; cur_z[3] = pz0 + (-tz + bz) * span
    var cur_n: Int32 = 4

    # Clip sequentially against all 6 AABB half-spaces
    cur_n = bsp_clip_poly_plane_f64(cur_x, cur_y, cur_z, Int(cur_n),  1.0,  0.0,  0.0, -ax0, nxt_x, nxt_y, nxt_z)
    if cur_n < 3:
        return Float64(0.0)
    cur_n = bsp_clip_poly_plane_f64(nxt_x, nxt_y, nxt_z, Int(cur_n), -1.0,  0.0,  0.0,  ax1, cur_x, cur_y, cur_z)
    if cur_n < 3:
        return Float64(0.0)
    cur_n = bsp_clip_poly_plane_f64(cur_x, cur_y, cur_z, Int(cur_n),  0.0,  1.0,  0.0, -ay0, nxt_x, nxt_y, nxt_z)
    if cur_n < 3:
        return Float64(0.0)
    cur_n = bsp_clip_poly_plane_f64(nxt_x, nxt_y, nxt_z, Int(cur_n),  0.0, -1.0,  0.0,  ay1, cur_x, cur_y, cur_z)
    if cur_n < 3:
        return Float64(0.0)
    cur_n = bsp_clip_poly_plane_f64(cur_x, cur_y, cur_z, Int(cur_n),  0.0,  0.0,  1.0, -az0, nxt_x, nxt_y, nxt_z)
    if cur_n < 3:
        return Float64(0.0)
    cur_n = bsp_clip_poly_plane_f64(nxt_x, nxt_y, nxt_z, Int(cur_n),  0.0,  0.0, -1.0,  az1, cur_x, cur_y, cur_z)
    if cur_n < 3:
        return Float64(0.0)

    var final_n = min(Int(cur_n), 16)
    for i in range(final_n):
        out_x[i] = cur_x[i]
        out_y[i] = cur_y[i]
        out_z[i] = cur_z[i]
    out_count = Int32(final_n)

    # Exact cross-section area in m² via fan cross product projected onto plane normal
    var area2 = Float64(0.0)
    var x_ref = cur_x[0]; var y_ref = cur_y[0]; var z_ref = cur_z[0]
    for i in range(1, final_n - 1):
        var e1x = cur_x[i] - x_ref; var e1y = cur_y[i] - y_ref; var e1z = cur_z[i] - z_ref
        var e2x = cur_x[i + 1] - x_ref; var e2y = cur_y[i + 1] - y_ref; var e2z = cur_z[i + 1] - z_ref
        var cx_p = e1y * e2z - e1z * e2y
        var cy_p = e1z * e2x - e1x * e2z
        var cz_p = e1x * e2y - e1y * e2x
        area2 += ux * cx_p + uy * cy_p + uz * cz_p

    return abs(area2) * Float64(0.5)


# ----------------------------------------------------------------------
# R6 — True Double-Precision Dekker/Veltkamp RTE Coordinate Split
# ----------------------------------------------------------------------
@always_inline
def rte_split_f64(v: Float64) -> RteSplit:
    """Split a Float64 world coordinate into an exact IEEE-754 `(hi, lo)` Float32 pair.

    With `--fp-mode contract=off`, `Float64(hi)` preserves the rounded 24-bit Float32 value
    and `v - Float64(hi)` captures the exact residual into `lo` (48-bit total precision:
    ~3.5e-15 relative error, i.e., < 0.00001 mm at UTM 4,182,400 m Northing).
    """
    var hi = Float32(v)
    var lo = Float32(v - Float64(hi))
    return RteSplit(hi, lo)


@always_inline
def rte_ds_sub_f32(a_hi: Float32, a_lo: Float32, b_hi: Float32, b_lo: Float32) -> RteSplit:
    """Knuth TwoSum / DSFUN90 emulated double-single subtraction `(a_hi + a_lo) - (b_hi + b_lo)`
    matching WebGPU WGSL RTE shaders for verifying GPU-side sub-millimeter precision.
    """
    var t1 = a_hi - b_hi
    var e = t1 - a_hi
    var t2 = ((-b_hi - e) + (a_hi - (t1 - e))) + a_lo - b_lo
    var hi = t1 + t2
    var lo = t2 - (hi - t1)
    return RteSplit(hi, lo)


@always_inline
def rte_world_to_local_hi_lo(
    world_e: Float64,
    world_n: Float64,
    world_h: Float64,
    cam_e: Float64,
    cam_n: Float64,
    cam_h: Float64,
) -> RteHiLo3:
    """Convert Float64 UTM `(Easting, Northing, Elevation)` relative to camera Float64 eye
    `(cam_e, cam_n, cam_h)` into Flint Y-up `(X=+dE, Y=+dH, Z=-dN)` high/low Float32 pairs.

    Subtracts in true IEEE-754 Float64 before splitting into `(hi, lo)` Float32 pairs so
    sub-0.1 mm accuracy is guaranteed even at `E = 542,100.1234 m, N = 4,182,400.5678 m`.
    """
    var dx = rte_split_f64(world_e - cam_e)
    var dy = rte_split_f64(world_h - cam_h)
    var dz = rte_split_f64(-(world_n - cam_n))
    return RteHiLo3(dx.hi, dy.hi, dz.hi, dx.lo, dy.lo, dz.lo)


@always_inline
def rte_world_to_local_hi_lo_into[
    o: MutOrigin,
](
    world_e: Float64,
    world_n: Float64,
    world_h: Float64,
    cam_e: Float64,
    cam_n: Float64,
    cam_h: Float64,
    out6: Pointer[Float32, o],
):
    """Write `(rel_hi_x, rel_hi_y, rel_hi_z, rel_lo_x, rel_lo_y, rel_lo_z)` into a 6-float buffer."""
    var r = rte_world_to_local_hi_lo(world_e, world_n, world_h, cam_e, cam_n, cam_h)
    out6[unsafe_offset=0] = r.hi_x
    out6[unsafe_offset=1] = r.hi_y
    out6[unsafe_offset=2] = r.hi_z
    out6[unsafe_offset=3] = r.lo_x
    out6[unsafe_offset=4] = r.lo_y
    out6[unsafe_offset=5] = r.lo_z
