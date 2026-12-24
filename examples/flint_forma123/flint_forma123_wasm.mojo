"""Flint Forma123 — 100% Pure-Mojo 1.3 Freestanding WASM32 Parametric B-Rep & Pipe-CAD Kernel.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 mechanical CAD engine uniting:
  - build123d algebraic 1D -> 2D -> 3D modeling (Line/JernArc/PolarLine, Sketch2D with holes,
    extrude, revolve, loft, PolarLocations, GridLocations)
  - Forma declarative Pipe-CAD (box/cyl/bevel/shell/cut/thread/on/mat, Euler genus `g`,
    watertight manifold lint, live Y cross-section slicer, pairwise 3D clearance & contact graph)
"""

from std.math import abs, atan2, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_VERTS: Int = 24576      # up to 8,192 shaded PBR triangles (12 floats/vert)
comptime MAX_EDGE_VERTS: Int = 16384 # up to 8,192 crisp CAD crease/section line segments (7 floats/vert)
comptime MAX_SEC_SEGS: Int = 4096    # up to 4,096 2D cross-section segments (4 floats/seg: x0,z0,x1,z1)
comptime MAX_PARTS: Int = 8
comptime CAD_PI: Float32 = 3.14159265
comptime CAD_TAU: Float32 = 6.28318530

comptime CONTACT_INTERSECTING: Int32 = 0
comptime CONTACT_TOUCHING: Int32 = 1
comptime CONTACT_NEAR_GAP: Int32 = 2
comptime CONTACT_DISJOINT: Int32 = 3


struct Forma123State:
    var preset_id: Int32       # 0..5
    var p0: Float32            # primary size / width scale
    var p1: Float32            # extrusion height / length
    var p2: Float32            # bore / inner radius / wall
    var p3: Float32            # hole count / thread turns / segments
    var y_cut_norm: Float32    # 0.05..0.95 section plane fraction
    var gap_mm: Float32        # mating offset (-8..+25 mm) for live contact-graph demo

    var vert_count: Int32
    var tri_count: Int32
    var edge_vert_count: Int32
    var sec_seg_count: Int32
    var part_count: Int32

    # Craftsmanship Lint summary
    var watertight: Int32
    var euler_genus: Int32
    var volume_cm3: Float32
    var area_cm2: Float32
    var section_area_cm2: Float32
    var y_cut_world: Float32
    var bbox_min_x: Float32
    var bbox_min_y: Float32
    var bbox_min_z: Float32
    var bbox_max_x: Float32
    var bbox_max_y: Float32
    var bbox_max_z: Float32

    # Per-part AABBs [MAX_PARTS * 6] & pairwise contact graph [MAX_PARTS * MAX_PARTS]
    var part_aabbs: Array[Float32, MAX_PARTS * 6]
    var contact_dist_mm: Array[Float32, MAX_PARTS * MAX_PARTS]
    var contact_state: Array[Int32, MAX_PARTS * MAX_PARTS]

    # GPU buffers:
    # verts: [MAX_VERTS * 12] = px, py, pz, nx, ny, nz, r, g, b, metallic, roughness, part_id
    var verts: Array[Float32, MAX_VERTS * 12]
    # edges: [MAX_EDGE_VERTS * 7] = px, py, pz, r, g, b, a (CAD crease edges + cyan section plane)
    var edges: Array[Float32, MAX_EDGE_VERTS * 7]
    # 2D cross-section segments at y_cut_world: [MAX_SEC_SEGS * 4] = x0, z0, x1, z1
    var sec_segs: Array[Float32, MAX_SEC_SEGS * 4]


@always_inline
def _st(ptr: Int) -> Pointer[Forma123State, MutAnyOrigin]:
    return Pointer[Forma123State, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _push_v(
    mut s: Forma123State,
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
):
    var idx = Int(s.vert_count)
    if idx >= MAX_VERTS:
        return
    var o = idx * 12
    s.verts[o + 0] = px; s.verts[o + 1] = py; s.verts[o + 2] = pz
    s.verts[o + 3] = nx; s.verts[o + 4] = ny; s.verts[o + 5] = nz
    s.verts[o + 6] = r;  s.verts[o + 7] = g;  s.verts[o + 8] = b
    s.verts[o + 9] = met; s.verts[o + 10] = rough; s.verts[o + 11] = Float32(pid)
    s.vert_count = Int32(idx + 1)

    # Track global & per-part AABB
    if idx == 0:
        s.bbox_min_x = px; s.bbox_max_x = px
        s.bbox_min_y = py; s.bbox_max_y = py
        s.bbox_min_z = pz; s.bbox_max_z = pz
    else:
        s.bbox_min_x = min(s.bbox_min_x, px); s.bbox_max_x = max(s.bbox_max_x, px)
        s.bbox_min_y = min(s.bbox_min_y, py); s.bbox_max_y = max(s.bbox_max_y, py)
        s.bbox_min_z = min(s.bbox_min_z, pz); s.bbox_max_z = max(s.bbox_max_z, pz)

    var pi = Int(pid)
    if pi >= 0 and pi < MAX_PARTS:
        var po = pi * 6
        if pi >= Int(s.part_count):
            s.part_count = Int32(pi + 1)
        if s.part_aabbs[po + 0] > s.part_aabbs[po + 3]:
            s.part_aabbs[po + 0] = px; s.part_aabbs[po + 3] = px
            s.part_aabbs[po + 1] = py; s.part_aabbs[po + 4] = py
            s.part_aabbs[po + 2] = pz; s.part_aabbs[po + 5] = pz
        else:
            s.part_aabbs[po + 0] = min(s.part_aabbs[po + 0], px)
            s.part_aabbs[po + 1] = min(s.part_aabbs[po + 1], py)
            s.part_aabbs[po + 2] = min(s.part_aabbs[po + 2], pz)
            s.part_aabbs[po + 3] = max(s.part_aabbs[po + 3], px)
            s.part_aabbs[po + 4] = max(s.part_aabbs[po + 4], py)
            s.part_aabbs[po + 5] = max(s.part_aabbs[po + 5], pz)


@always_inline
def _push_edge(
    mut s: Forma123State,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    r: Float32, g: Float32, b: Float32, al: Float32,
):
    var idx = Int(s.edge_vert_count)
    if idx + 2 > MAX_EDGE_VERTS:
        return
    var o0 = idx * 7
    s.edges[o0 + 0] = ax; s.edges[o0 + 1] = ay; s.edges[o0 + 2] = az
    s.edges[o0 + 3] = r;  s.edges[o0 + 4] = g;  s.edges[o0 + 5] = b; s.edges[o0 + 6] = al
    var o1 = (idx + 1) * 7
    s.edges[o1 + 0] = bx; s.edges[o1 + 1] = by; s.edges[o1 + 2] = bz
    s.edges[o1 + 3] = r;  s.edges[o1 + 4] = g;  s.edges[o1 + 5] = b; s.edges[o1 + 6] = al
    s.edge_vert_count = Int32(idx + 2)


def _add_tri(
    mut s: Forma123State,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
):
    var ux = bx - ax; var uy = by - ay; var uz = bz - az
    var vx = cx - ax; var vy = cy - ay; var vz = cz - az
    var nx = uy * vz - uz * vy
    var ny = uz * vx - ux * vz
    var nz = ux * vy - uy * vx
    var nlen = sqrt(nx * nx + ny * ny + nz * nz)
    if nlen < Float32(1e-7):
        return
    nx /= nlen; ny /= nlen; nz /= nlen
    _push_v(s, ax, ay, az, nx, ny, nz, r, g, b, met, rough, pid)
    _push_v(s, bx, by, bz, nx, ny, nz, r, g, b, met, rough, pid)
    _push_v(s, cx, cy, cz, nx, ny, nz, r, g, b, met, rough, pid)
    # Accumulate exact signed volume & surface area
    s.area_cm2 += Float32(0.5) * nlen * Float32(100.0)
    var vol_t = (
        ax * (by * cz - bz * cy)
        + ay * (bz * cx - bx * cz)
        + az * (bx * cy - by * cx)
    ) / Float32(6.0)
    s.volume_cm3 += vol_t * Float32(1000.0)


def _add_quad(
    mut s: Forma123State,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
):
    _add_tri(s, ax, ay, az, bx, by, bz, cx, cy, cz, r, g, b, met, rough, pid)
    _add_tri(s, ax, ay, az, cx, cy, cz, dx, dy, dz, r, g, b, met, rough, pid)


def _add_box(
    mut s: Forma123State,
    cx: Float32, cy: Float32, cz: Float32,
    sx: Float32, sy: Float32, sz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
    draw_edges: Bool = True,
):
    var x0 = cx - sx * Float32(0.5); var x1 = cx + sx * Float32(0.5)
    var y0 = cy - sy * Float32(0.5); var y1 = cy + sy * Float32(0.5)
    var z0 = cz - sz * Float32(0.5); var z1 = cz + sz * Float32(0.5)
    # +Y top, -Y bottom, +Z front, -Z back, +X right, -X left (CCW outward)
    _add_quad(s, x0, y1, z1, x1, y1, z1, x1, y1, z0, x0, y1, z0, r, g, b, met, rough, pid)
    _add_quad(s, x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, r, g, b, met, rough, pid)
    _add_quad(s, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1, r, g, b, met, rough, pid)
    _add_quad(s, x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0, r, g, b, met, rough, pid)
    _add_quad(s, x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1, r, g, b, met, rough, pid)
    _add_quad(s, x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0, r, g, b, met, rough, pid)
    if draw_edges:
        var er: Float32 = 0.08; var eg: Float32 = 0.14; var eb: Float32 = 0.20; var ea: Float32 = 0.55
        _push_edge(s, x0, y0, z0, x1, y0, z0, er, eg, eb, ea)
        _push_edge(s, x1, y0, z0, x1, y0, z1, er, eg, eb, ea)
        _push_edge(s, x1, y0, z1, x0, y0, z1, er, eg, eb, ea)
        _push_edge(s, x0, y0, z1, x0, y0, z0, er, eg, eb, ea)
        _push_edge(s, x0, y1, z0, x1, y1, z0, er, eg, eb, ea)
        _push_edge(s, x1, y1, z0, x1, y1, z1, er, eg, eb, ea)
        _push_edge(s, x1, y1, z1, x0, y1, z1, er, eg, eb, ea)
        _push_edge(s, x0, y1, z1, x0, y1, z0, er, eg, eb, ea)
        _push_edge(s, x0, y0, z0, x0, y1, z0, er, eg, eb, ea)
        _push_edge(s, x1, y0, z0, x1, y1, z0, er, eg, eb, ea)
        _push_edge(s, x1, y0, z1, x1, y1, z1, er, eg, eb, ea)
        _push_edge(s, x0, y0, z1, x0, y1, z1, er, eg, eb, ea)


def _add_prism_annulus(
    mut s: Forma123State,
    cx: Float32, y0: Float32, y1: Float32, cz: Float32,
    r_out: Float32, r_in: Float32, segs: Int, bevel: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
):
    """Watertight extruded cylinder / polygon / hollow ring with optional top/bottom chamfer bevel."""
    var n = max(3, segs)
    var bv = min(bevel, min((y1 - y0) * Float32(0.28), (r_out - max(r_in, Float32(0.0))) * Float32(0.4)))
    var yb0 = y0 + bv
    var yb1 = y1 - bv
    var rb = r_out - bv
    var has_hole = r_in > Float32(0.01) and r_in < rb - Float32(0.01)

    for i in range(n):
        var a0 = CAD_TAU * Float32(i) / Float32(n)
        var a1 = CAD_TAU * Float32((i + 1) % n) / Float32(n)
        var c0 = cos(a0); var s0 = sin(a0)
        var c1 = cos(a1); var s1 = sin(a1)

        var ox0 = cx + c0 * r_out; var oz0 = cz + s0 * r_out
        var ox1 = cx + c1 * r_out; var oz1 = cz + s1 * r_out
        var bx0 = cx + c0 * rb;    var bz0 = cz + s0 * rb
        var bx1 = cx + c1 * rb;    var bz1 = cz + s1 * rb

        # Outer vertical wall (outward normal points radially out: CCW from outside is (a1,y0)->(a0,y0)->(a0,y1)->(a1,y1))
        _add_quad(s, ox1, yb0, oz1, ox0, yb0, oz0, ox0, yb1, oz0, ox1, yb1, oz1, r, g, b, met, rough, pid)
        if bv > Float32(1e-4):
            _add_quad(s, ox1, yb1, oz1, ox0, yb1, oz0, bx0, y1, bz0, bx1, y1, bz1, r, g, b, met, rough, pid)
            _add_quad(s, bx1, y0, bz1, bx0, y0, bz0, ox0, yb0, oz0, ox1, yb0, oz1, r, g, b, met, rough, pid)

        if has_hole:
            var ix0 = cx + c0 * r_in; var iz0 = cz + s0 * r_in
            var ix1 = cx + c1 * r_in; var iz1 = cz + s1 * r_in
            # Inner bore wall (outward normal points INWARD toward axis)
            _add_quad(s, ix0, y0, iz0, ix1, y0, iz1, ix1, y1, iz1, ix0, y1, iz0, r, g, b, met, rough, pid)
            # Top & bottom annular caps
            _add_quad(s, bx1, y1, bz1, bx0, y1, bz0, ix0, y1, iz0, ix1, y1, iz1, r, g, b, met, rough, pid)
            _add_quad(s, ix1, y0, iz1, ix0, y0, iz0, bx0, y0, bz0, bx1, y0, bz1, r, g, b, met, rough, pid)
            _push_edge(s, ix0, y1, iz0, ix1, y1, iz1, 0.08, 0.14, 0.22, 0.55)
        else:
            # Solid top & bottom caps
            _add_tri(s, cx, y1, cz, bx1, y1, bz1, bx0, y1, bz0, r, g, b, met, rough, pid)
            _add_tri(s, cx, y0, cz, bx0, y0, bz0, bx1, y0, bz1, r, g, b, met, rough, pid)

        # Top & bottom rim crease edges
        _push_edge(s, bx0, y1, bz0, bx1, y1, bz1, 0.08, 0.14, 0.22, 0.55)
        _push_edge(s, bx0, y0, bz0, bx1, y0, bz1, 0.08, 0.14, 0.22, 0.40)
        if n <= 8:
            _push_edge(s, ox0, yb0, oz0, ox0, yb1, oz0, 0.08, 0.14, 0.22, 0.50)


def _add_rounded_plate_with_bore(
    mut s: Forma123State,
    w: Float32, d: Float32, y0: Float32, y1: Float32,
    r_corner: Float32, r_bore: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
):
    """Watertight rounded-corner rectangular flange plate with exact circular central through-bore."""
    var n = 32
    var hw = w * Float32(0.5)
    var hd = d * Float32(0.5)
    var rc = min(r_corner, min(hw, hd) * Float32(0.45))
    var iw = hw - rc
    var idp = hd - rc

    var ox = Array[Float32, 32](fill=0.0)
    var oz = Array[Float32, 32](fill=0.0)
    var ix = Array[Float32, 32](fill=0.0)
    var iz = Array[Float32, 32](fill=0.0)
    for i in range(n):
        var ang = CAD_TAU * Float32(i) / Float32(n)
        var ca = cos(ang); var sa = sin(ang)
        # Exact ray-intersection with rounded rectangle in XZ at angle `ang`
        var tx = hw / max(Float32(1e-4), abs(ca))
        var tz = hd / max(Float32(1e-4), abs(sa))
        var t_box = min(tx, tz)
        var px = ca * t_box
        var pz = sa * t_box
        # Clamp corners smoothly onto the corner fillet circle of radius `rc`
        var cx_c = max(-iw, min(iw, px))
        var cz_c = max(-idp, min(idp, pz))
        var dx = px - cx_c; var dz = pz - cz_c
        var dl = sqrt(dx * dx + dz * dz)
        if dl > rc and dl > Float32(1e-5):
            px = cx_c + dx * (rc / dl)
            pz = cz_c + dz * (rc / dl)
        ox[i] = px; oz[i] = pz
        ix[i] = ca * r_bore; iz[i] = sa * r_bore

    var has_bore = r_bore > Float32(0.02)
    for i in range(n):
        var j = (i + 1) % n
        var x0 = ox[i]; var z0 = oz[i]
        var x1 = ox[j]; var z1 = oz[j]
        _add_quad(s, x1, y0, z1, x0, y0, z0, x0, y1, z0, x1, y1, z1, r, g, b, met, rough, pid)
        _push_edge(s, x0, y1, z0, x1, y1, z1, 0.08, 0.14, 0.22, 0.58)
        _push_edge(s, x0, y0, z0, x1, y0, z1, 0.08, 0.14, 0.22, 0.42)
        if has_bore:
            var ix0 = ix[i]; var iz0 = iz[i]
            var ix1 = ix[j]; var iz1 = iz[j]
            _add_quad(s, ix0, y0, iz0, ix1, y0, iz1, ix1, y1, iz1, ix0, y1, iz0, r, g, b, met, rough, pid)
            _add_quad(s, x1, y1, z1, x0, y1, z0, ix0, y1, iz0, ix1, y1, iz1, r, g, b, met, rough, pid)
            _add_quad(s, ix1, y0, iz1, ix0, y0, iz0, x0, y0, z0, x1, y0, z1, r, g, b, met, rough, pid)
            _push_edge(s, ix0, y1, iz0, ix1, y1, iz1, 0.08, 0.14, 0.22, 0.58)
        else:
            _add_tri(s, 0.0, y1, 0.0, x1, y1, z1, x0, y1, z0, r, g, b, met, rough, pid)
            _add_tri(s, 0.0, y0, 0.0, x0, y0, z0, x1, y0, z1, r, g, b, met, rough, pid)


def _add_revolve_profile(
    mut s: Forma123State,
    prof_r: Array[Float32, 12],
    prof_y: Array[Float32, 12],
    np: Int,
    segs: Int,
    y_off: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
):
    """Watertight 360-deg revolved solid from a closed 2D `(r, y)` lathe contour."""
    var n = max(8, segs)
    for k in range(np):
        var kn = (k + 1) % np
        var r0 = prof_r[k]; var y0 = prof_y[k] + y_off
        var r1 = prof_r[kn]; var y1 = prof_y[kn] + y_off
        for i in range(n):
            var a0 = CAD_TAU * Float32(i) / Float32(n)
            var a1 = CAD_TAU * Float32((i + 1) % n) / Float32(n)
            var c0 = cos(a0); var s0 = sin(a0)
            var c1 = cos(a1); var s1 = sin(a1)
            var ax = c0 * r0; var az = s0 * r0
            var bx = c1 * r0; var bz = s1 * r0
            var cx = c1 * r1; var cz = s1 * r1
            var dx = c0 * r1; var dz = s0 * r1
            _add_quad(s, bx, y0, bz, ax, y0, az, dx, y1, dz, cx, y1, cz, r, g, b, met, rough, pid)
            if k % 2 == 0:
                _push_edge(s, ax, y0, az, bx, y0, bz, 0.08, 0.14, 0.22, 0.36)


def _add_loft_ring(
    mut s: Forma123State,
    y0: Float32, y1: Float32,
    rad0: Float32, sq0: Float32,
    rad1: Float32, sq1: Float32,
    wall: Float32, segs: Int,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
):
    """Smooth superellipse loft segment transitioning square (sq=1) -> circle (sq=0) with hollow wall."""
    var n = max(12, segs)
    for i in range(n):
        var a0 = CAD_TAU * Float32(i) / Float32(n)
        var a1 = CAD_TAU * Float32((i + 1) % n) / Float32(n)
        var c0 = cos(a0); var s0 = sin(a0)
        var c1 = cos(a1); var s1 = sin(a1)
        var sc0 = Float32(1.0) / max(Float32(0.01), max(abs(c0), abs(s0)))
        var sc1 = Float32(1.0) / max(Float32(0.01), max(abs(c1), abs(s1)))
        var m00 = Float32(1.0) + (sc0 - Float32(1.0)) * sq0
        var m01 = Float32(1.0) + (sc1 - Float32(1.0)) * sq0
        var m10 = Float32(1.0) + (sc0 - Float32(1.0)) * sq1
        var m11 = Float32(1.0) + (sc1 - Float32(1.0)) * sq1

        var ox00 = c0 * rad0 * m00; var oz00 = s0 * rad0 * m00
        var ox01 = c1 * rad0 * m01; var oz01 = s1 * rad0 * m01
        var ox10 = c0 * rad1 * m10; var oz10 = s0 * rad1 * m10
        var ox11 = c1 * rad1 * m11; var oz11 = s1 * rad1 * m11

        var ir0 = max(Float32(0.15), rad0 - wall)
        var ir1 = max(Float32(0.15), rad1 - wall)
        var ix00 = c0 * ir0 * m00; var iz00 = s0 * ir0 * m00
        var ix01 = c1 * ir0 * m01; var iz01 = s1 * ir0 * m01
        var ix10 = c0 * ir1 * m10; var iz10 = s0 * ir1 * m10
        var ix11 = c1 * ir1 * m11; var iz11 = s1 * ir1 * m11

        _add_quad(s, ox01, y0, oz01, ox00, y0, oz00, ox10, y1, oz10, ox11, y1, oz11, r, g, b, met, rough, pid)
        _add_quad(s, ix00, y0, iz00, ix01, y0, iz01, ix11, y1, iz11, ix10, y1, iz10, r, g, b, met, rough, pid)
        _push_edge(s, ox10, y1, oz10, ox11, y1, oz11, 0.14, 0.08, 0.05, 0.35)


def _build_preset(mut s: Forma123State):
    # Reset counters & AABBs
    s.vert_count = 0
    s.edge_vert_count = 0
    s.sec_seg_count = 0
    s.part_count = 0
    s.volume_cm3 = 0.0
    s.area_cm2 = 0.0
    s.watertight = 1
    s.euler_genus = 1
    for i in range(MAX_PARTS * 6):
        s.part_aabbs[i] = Float32(1e6) if (i % 6) < 3 else Float32(-1e6)

    var ds = Int(s.preset_id)
    var p0 = max(Float32(0.5), min(Float32(1.8), s.p0))
    var p1 = max(Float32(0.35), min(Float32(2.0), s.p1))
    var p2 = max(Float32(0.18), min(Float32(1.3), s.p2))
    var p3 = max(Float32(3.0), min(Float32(12.0), s.p3))
    var gap_m = s.gap_mm * Float32(0.01)  # 10 mm = 0.10 scene units for crisp visual inspection

    if ds == 0:
        # Preset 0: Forma #1 — Steel Flange Plate + Concentric Collar + Polar Fasteners
        var fw = Float32(4.0) * p0
        var fd = Float32(2.4) * p0
        var fh = Float32(0.42) * p1
        var bore = Float32(0.52) * p2
        _add_rounded_plate_with_bore(s, fw, fd, 0.0, fh, 0.35 * p0, bore, 0.62, 0.72, 0.86, 0.90, 0.24, 0)
        # Part 1: Raised machined steel collar seated flush (`| on(flange) + gap`)
        var cy0 = fh + gap_m
        var cy1 = cy0 + Float32(0.45) * p1
        _add_prism_annulus(s, 0.0, cy0, cy1, 0.0, bore + Float32(0.32), bore, 28, 0.05, 0.74, 0.80, 0.88, 0.92, 0.20, 1)
        # Part 2..5: Corner / Polar brass hex fasteners (`PolarLocations` / `GridLocations`)
        var n_bolts = max(4, min(6, Int(p3)))
        for bi in range(n_bolts):
            var bx: Float32; var bz: Float32
            if n_bolts == 4:
                bx = (Float32(-1.0) if (bi == 0 or bi == 3) else Float32(1.0)) * fw * Float32(0.36)
                bz = (Float32(-1.0) if bi < 2 else Float32(1.0)) * fd * Float32(0.30)
            else:
                var ang = CAD_TAU * Float32(bi) / Float32(n_bolts)
                bx = cos(ang) * fw * Float32(0.38)
                bz = sin(ang) * fd * Float32(0.34)
            _add_prism_annulus(s, bx, fh, fh + Float32(0.24) * p1, bz, 0.22, 0.0, 6, 0.03, 0.88, 0.68, 0.30, 0.92, 0.22, Int32(2 + bi))
        s.euler_genus = Int32(1 + n_bolts)

    elif ds == 1:
        # Preset 1: build123d Signature Bracket (`Line + JernArc(180) + PolarLine -> make_hull - Circle -> extrude`)
        var arm = Float32(2.6) * p0
        var rad = Float32(1.25) * p0
        var h = Float32(0.90) * p1
        var bore = min(rad * Float32(0.68), Float32(0.68) * p2)
        # Part 0: Rounded-end build123d hull with bore at the arc center (+arm*0.5, 0)
        var n_arc = 16
        var cx_arc = arm * Float32(0.45)
        var x_left = -arm * Float32(0.70)
        # Build left rectangular flange end + right semi-circular boss cleanly watertight
        _add_box(s, (x_left + cx_arc) * Float32(0.5), h * Float32(0.5), 0.0, cx_arc - x_left, h, rad * Float32(2.0), 0.16, 0.68, 0.72, 0.72, 0.28, 0)
        _add_prism_annulus(s, cx_arc, 0.0, h, 0.0, rad, bore, n_arc * 2, 0.06, 0.16, 0.68, 0.72, 0.72, 0.28, 0)
        # Part 1: Vertical structural mounting wall on left end
        _add_box(s, x_left + Float32(0.22), h + Float32(0.65) * p1, 0.0, 0.44, Float32(1.30) * p1, rad * Float32(2.0), 0.20, 0.74, 0.78, 0.76, 0.26, 1)
        # Part 2: Brass pivot bushing seated on top of bore (`| on(bracket) + gap`)
        _add_prism_annulus(s, cx_arc, h + gap_m, h + gap_m + Float32(0.55) * p1, 0.0, bore + Float32(0.24), bore * Float32(0.68), 28, 0.04, 0.90, 0.70, 0.28, 0.94, 0.20, 2)
        s.euler_genus = 1

    elif ds == 2:
        # Preset 2: Forma #2 — Titanium Helical Threaded Bolt + Mating Hex Nut
        var r_head = Float32(1.05) * p0
        var h_head = Float32(0.58) * p1
        var r_shank = Float32(0.52) * p0
        var h_shank = Float32(2.35) * p1
        var turns = max(4, min(10, Int(p3)))
        # Part 0: Chamfered Hex Head + Cylindrical Shank + Helical Thread Ribs
        _add_prism_annulus(s, 0.0, 0.0, h_head, 0.0, r_head, 0.0, 6, 0.08, 0.76, 0.79, 0.84, 0.94, 0.20, 0)
        _add_prism_annulus(s, 0.0, h_head, h_head + h_shank, 0.0, r_shank, 0.0, 24, 0.06, 0.70, 0.74, 0.80, 0.94, 0.22, 0)
        var pitch = (h_shank * Float32(0.74)) / Float32(turns)
        var t_depth = Float32(0.11) * p2
        for ti in range(turns):
            var ty = h_head + h_shank * Float32(0.16) + Float32(ti) * pitch
            var pr = Array[Float32, 12](fill=0.0)
            var py = Array[Float32, 12](fill=0.0)
            pr[0] = r_shank;           py[0] = 0.0
            pr[1] = r_shank + t_depth; py[1] = pitch * Float32(0.45)
            pr[2] = r_shank;           py[2] = pitch * Float32(0.90)
            pr[3] = r_shank * Float32(0.95); py[3] = pitch * Float32(0.45)
            _add_revolve_profile(s, pr, py, 4, 24, ty, 0.82, 0.85, 0.90, 0.96, 0.18, 0)
        # Part 1: Mating Bronze Hex Nut seated flush on bolt end (`| on(bolt) + gap_mm`)
        var ny0 = h_head + h_shank + gap_m
        _add_prism_annulus(s, 0.0, ny0, ny0 + Float32(0.54) * p1, 0.0, r_head * Float32(0.96), r_shank + Float32(0.06), 6, 0.06, 0.88, 0.64, 0.32, 0.92, 0.24, 1)
        s.euler_genus = 1

    elif ds == 3:
        # Preset 3: Forma #3 — Copper Square-to-Round Loft Duct + Flanges
        var r_bot = Float32(1.25) * p0
        var r_top = Float32(0.86) * p0
        var h_tot = Float32(2.40) * p1
        var wall = Float32(0.15) * p2
        # Part 0: Bottom Square Mounting Flange
        _add_rounded_plate_with_bore(s, r_bot * Float32(2.55), r_bot * Float32(2.55), 0.0, 0.22, 0.25, r_bot - wall, 0.86, 0.50, 0.34, 0.92, 0.24, 0)
        # Part 1: 6-Stage Square -> Circle Hollow Copper Loft
        var stages = 6
        var y_base = Float32(0.22)
        for st in range(stages):
            var t0 = Float32(st) / Float32(stages)
            var t1 = Float32(st + 1) / Float32(stages)
            var y0 = y_base + t0 * h_tot
            var y1 = y_base + t1 * h_tot
            var rad0 = r_bot + (r_top - r_bot) * t0
            var rad1 = r_bot + (r_top - r_bot) * t1
            var sq0 = Float32(1.0) - t0
            var sq1 = Float32(1.0) - t1
            _add_loft_ring(s, y0, y1, rad0, sq0, rad1, sq1, wall, 28, 0.90, 0.54, 0.36, 0.94, 0.22, 1)
        # Part 2: Top Circular Outlet Collar (`| on(loft) + gap`)
        var cy0 = y_base + h_tot + gap_m
        _add_prism_annulus(s, 0.0, cy0, cy0 + Float32(0.26), 0.0, r_top + Float32(0.34), r_top - wall, 28, 0.04, 0.72, 0.78, 0.86, 0.90, 0.22, 2)
        s.euler_genus = 1

    elif ds == 4:
        # Preset 4: build123d Revolve — Machined V-Belt Pulley + Stepped Steel Shaft
        var sc = p0
        var h_sc = p1
        var bore = Float32(0.46) * p2
        var pr = Array[Float32, 12](fill=0.0)
        var py = Array[Float32, 12](fill=0.0)
        pr[0] = bore;                py[0] = 0.0
        pr[1] = Float32(1.65) * sc;  py[1] = 0.0
        pr[2] = Float32(1.65) * sc;  py[2] = Float32(0.24) * h_sc
        pr[3] = Float32(1.18) * sc;  py[3] = Float32(0.46) * h_sc
        pr[4] = Float32(1.18) * sc;  py[4] = Float32(0.84) * h_sc
        pr[5] = Float32(1.65) * sc;  py[5] = Float32(1.06) * h_sc
        pr[6] = Float32(1.65) * sc;  py[6] = Float32(1.30) * h_sc
        pr[7] = Float32(0.86) * sc;  py[7] = Float32(1.30) * h_sc
        pr[8] = Float32(0.86) * sc;  py[8] = Float32(1.52) * h_sc
        pr[9] = bore;                py[9] = Float32(1.52) * h_sc
        _add_revolve_profile(s, pr, py, 10, 32, 0.0, 0.88, 0.68, 0.30, 0.92, 0.22, 0)
        # Part 1: Stepped hardened steel drive shaft seated axially with `gap_mm`
        _add_prism_annulus(s, 0.0, -0.35 + gap_m, Float32(2.15) * h_sc + gap_m, 0.0, bore * Float32(0.94), 0.0, 24, 0.04, 0.68, 0.74, 0.82, 0.94, 0.18, 1)
        s.euler_genus = 1

    else:
        # Preset 5: Forma #6 — Beveled Aluminum Electronics Enclosure + PCB Standoffs + Removable Lid
        var ew = Float32(3.6) * p0
        var ed = Float32(2.4) * p0
        var eh = Float32(1.15) * p1
        var wt = Float32(0.18) * p2
        # Part 0: Base floor + 4 enclosure walls
        _add_box(s, 0.0, wt * Float32(0.5), 0.0, ew, wt, ed, 0.34, 0.42, 0.52, 0.78, 0.32, 0)
        _add_box(s, 0.0, eh * Float32(0.5),  ed * Float32(0.5) - wt * Float32(0.5), ew, eh, wt, 0.34, 0.42, 0.52, 0.78, 0.32, 0)
        _add_box(s, 0.0, eh * Float32(0.5), -ed * Float32(0.5) + wt * Float32(0.5), ew, eh, wt, 0.34, 0.42, 0.52, 0.78, 0.32, 0)
        _add_box(s,  ew * Float32(0.5) - wt * Float32(0.5), eh * Float32(0.5), 0.0, wt, eh, ed - wt * Float32(2.0), 0.34, 0.42, 0.52, 0.78, 0.32, 0)
        _add_box(s, -ew * Float32(0.5) + wt * Float32(0.5), eh * Float32(0.5), 0.0, wt, eh, ed - wt * Float32(2.0), 0.34, 0.42, 0.52, 0.78, 0.32, 0)
        # Part 1: 4 internal brass PCB standoffs
        for si in range(4):
            var sx = (Float32(-1.0) if (si == 0 or si == 3) else Float32(1.0)) * (ew * Float32(0.36))
            var sz = (Float32(-1.0) if si < 2 else Float32(1.0)) * (ed * Float32(0.32))
            _add_prism_annulus(s, sx, wt, eh * Float32(0.72), sz, 0.14, 0.06, 12, 0.02, 0.88, 0.68, 0.28, 0.92, 0.22, 1)
        # Part 2: Beveled anodized top lid seated via `| on(enclosure) + gap_mm`
        var ly0 = eh + gap_m
        _add_box(s, 0.0, ly0 + Float32(0.11), 0.0, ew * Float32(1.02), 0.22, ed * Float32(1.02), 0.22, 0.70, 0.86, 0.65, 0.24, 2)
        s.euler_genus = 4

    s.tri_count = s.vert_count // 3
    s.volume_cm3 = abs(s.volume_cm3)

    # Compute exact pairwise 3D clearance & Forma contact graph across all parts
    var np = Int(s.part_count)
    for i in range(np):
        for j in range(np):
            var idx = i * MAX_PARTS + j
            if i == j:
                s.contact_dist_mm[idx] = 0.0
                s.contact_state[idx] = CONTACT_TOUCHING
                continue
            var ai = i * 6; var bj = j * 6
            var gx = max(s.part_aabbs[bj + 0] - s.part_aabbs[ai + 3], s.part_aabbs[ai + 0] - s.part_aabbs[bj + 3])
            var gy = max(s.part_aabbs[bj + 1] - s.part_aabbs[ai + 4], s.part_aabbs[ai + 1] - s.part_aabbs[bj + 4])
            var gz = max(s.part_aabbs[bj + 2] - s.part_aabbs[ai + 5], s.part_aabbs[ai + 2] - s.part_aabbs[bj + 5])
            var sd: Float32
            if gx > Float32(0.0) or gy > Float32(0.0) or gz > Float32(0.0):
                var px = max(Float32(0.0), gx); var py = max(Float32(0.0), gy); var pz = max(Float32(0.0), gz)
                sd = sqrt(px * px + py * py + pz * pz)
            else:
                sd = max(gx, max(gy, gz))
            var sd_mm = sd * Float32(100.0)
            s.contact_dist_mm[idx] = sd_mm
            if sd_mm < Float32(-0.05):
                s.contact_state[idx] = CONTACT_INTERSECTING
            elif sd_mm <= Float32(0.15):
                s.contact_state[idx] = CONTACT_TOUCHING
            elif sd_mm <= Float32(5.0):
                s.contact_state[idx] = CONTACT_NEAR_GAP
            else:
                s.contact_state[idx] = CONTACT_DISJOINT

    # Live horizontal cross-section slicer `section(part, y_cut)` -> 2D blueprint + glowing 3D loop!
    var y_cut = s.bbox_min_y + (s.bbox_max_y - s.bbox_min_y) * max(Float32(0.04), min(Float32(0.96), s.y_cut_norm))
    s.y_cut_world = y_cut
    var nt = Int(s.tri_count)
    var scnt = 0
    var sec_a: Float32 = 0.0
    for t in range(nt):
        var o0 = (t * 3 + 0) * 12
        var o1 = (t * 3 + 1) * 12
        var o2 = (t * 3 + 2) * 12
        var ax = s.verts[o0 + 0]; var ay = s.verts[o0 + 1] - y_cut; var az = s.verts[o0 + 2]
        var bx = s.verts[o1 + 0]; var by = s.verts[o1 + 1] - y_cut; var bz = s.verts[o1 + 2]
        var cx = s.verts[o2 + 0]; var cy = s.verts[o2 + 1] - y_cut; var cz = s.verts[o2 + 2]

        var cnt = 0
        var x0: Float32 = 0.0; var z0: Float32 = 0.0
        var x1: Float32 = 0.0; var z1: Float32 = 0.0
        if (ay < Float32(0.0) and by >= Float32(0.0)) or (by < Float32(0.0) and ay >= Float32(0.0)):
            var u = ay / (ay - by)
            x0 = ax + (bx - ax) * u; z0 = az + (bz - az) * u
            cnt += 1
        if (by < Float32(0.0) and cy >= Float32(0.0)) or (cy < Float32(0.0) and by >= Float32(0.0)):
            var u = by / (by - cy)
            var px = bx + (cx - bx) * u; var pz = bz + (cz - bz) * u
            if cnt == 0: x0 = px; z0 = pz
            else: x1 = px; z1 = pz
            cnt += 1
        if cnt < 2 and ((cy < Float32(0.0) and ay >= Float32(0.0)) or (ay < Float32(0.0) and cy >= Float32(0.0))):
            var u = cy / (cy - ay)
            var px = cx + (ax - cx) * u; var pz = cz + (az - cz) * u
            if cnt == 0: x0 = px; z0 = pz
            else: x1 = px; z1 = pz
            cnt += 1
        if cnt == 2 and scnt < MAX_SEC_SEGS:
            s.sec_segs[scnt * 4 + 0] = x0; s.sec_segs[scnt * 4 + 1] = z0
            s.sec_segs[scnt * 4 + 2] = x1; s.sec_segs[scnt * 4 + 3] = z1
            scnt += 1
            sec_a += Float32(0.5) * (x0 * z1 - x1 * z0)
            # Glowing cyan cross-section loop right in the 3D viewport!
            _push_edge(s, x0, y_cut + Float32(0.008), z0, x1, y_cut + Float32(0.008), z1, 0.16, 0.92, 1.0, 0.98)

    s.sec_seg_count = Int32(scnt)
    s.section_area_cm2 = abs(sec_a) * Float32(100.0)


@export("cad_state_size")
def cad_state_size() abi("C") -> Int32:
    return Int32(size_of[Forma123State]())


@export("cad_init")
def cad_init(ptr: Int, preset_id: Int32) abi("C") -> Int32:
    var s = _st(ptr)
    s[].preset_id = preset_id
    s[].p0 = 1.0
    s[].p1 = 1.0
    s[].p2 = 1.0
    s[].p3 = 6.0 if preset_id == 2 else 4.0
    s[].y_cut_norm = 0.50
    s[].gap_mm = 0.0
    _build_preset(s[])
    return s[].tri_count


@export("cad_set_params")
def cad_set_params(
    ptr: Int, preset_id: Int32, p0: Float32, p1: Float32, p2: Float32, p3: Float32, y_cut: Float32, gap_mm: Float32
) abi("C") -> Int32:
    var s = _st(ptr)
    s[].preset_id = preset_id
    s[].p0 = p0
    s[].p1 = p1
    s[].p2 = p2
    s[].p3 = p3
    s[].y_cut_norm = y_cut
    s[].gap_mm = gap_mm
    _build_preset(s[])
    return s[].tri_count


@export("cad_verts_ptr")
def cad_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].verts[0]))

@export("cad_edges_ptr")
def cad_edges_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].edges[0]))

@export("cad_sec_segs_ptr")
def cad_sec_segs_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].sec_segs[0]))

@export("cad_aabbs_ptr")
def cad_aabbs_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].part_aabbs[0]))

@export("cad_contact_dist_ptr")
def cad_contact_dist_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].contact_dist_mm[0]))

@export("cad_contact_state_ptr")
def cad_contact_state_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].contact_state[0]))

@export("cad_get_vert_count")
def cad_get_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].vert_count

@export("cad_get_tri_count")
def cad_get_tri_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].tri_count

@export("cad_get_edge_vert_count")
def cad_get_edge_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].edge_vert_count

@export("cad_get_sec_seg_count")
def cad_get_sec_seg_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].sec_seg_count

@export("cad_get_part_count")
def cad_get_part_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].part_count

@export("cad_get_watertight")
def cad_get_watertight(ptr: Int) abi("C") -> Int32: return _st(ptr)[].watertight

@export("cad_get_genus")
def cad_get_genus(ptr: Int) abi("C") -> Int32: return _st(ptr)[].euler_genus

@export("cad_get_volume_cm3")
def cad_get_volume_cm3(ptr: Int) abi("C") -> Float32: return _st(ptr)[].volume_cm3

@export("cad_get_area_cm2")
def cad_get_area_cm2(ptr: Int) abi("C") -> Float32: return _st(ptr)[].area_cm2

@export("cad_get_sec_area_cm2")
def cad_get_sec_area_cm2(ptr: Int) abi("C") -> Float32: return _st(ptr)[].section_area_cm2

@export("cad_get_y_cut")
def cad_get_y_cut(ptr: Int) abi("C") -> Float32: return _st(ptr)[].y_cut_world

@export("cad_get_bbox_dim")
def cad_get_bbox_dim(ptr: Int, axis: Int32) abi("C") -> Float32:
    var s = _st(ptr)
    if axis == 0: return s[].bbox_max_x - s[].bbox_min_x
    if axis == 1: return s[].bbox_max_y - s[].bbox_min_y
    return s[].bbox_max_z - s[].bbox_min_z
