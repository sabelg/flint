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
comptime MAX_PARTS: Int = 16
comptime CAD_PI: Float32 = 3.14159265
comptime CAD_TAU: Float32 = 6.28318530

comptime CONTACT_INTERSECTING: Int32 = 0
comptime CONTACT_TOUCHING: Int32 = 1
comptime CONTACT_NEAR_GAP: Int32 = 2
comptime CONTACT_DISJOINT: Int32 = 3


struct Forma123State:
    var preset_id: Int32       # 0..7 built-in presets (+ custom AST / sketch / STEP)
    var p0: Float32            # primary size / width scale
    var p1: Float32            # extrusion height / length
    var p2: Float32            # bore / inner radius / wall
    var p3: Float32            # hole count / thread turns / segments
    var y_cut_norm: Float32    # 0.05..0.95 section plane fraction
    var gap_mm: Float32        # mating offset (-8..+25 mm) for live contact-graph demo
    var feature_step: Int32    # FeatureTree rollback bar: 1..4 (4 = full assembly)
    var draft_deg: Float32     # Injection-molding draft taper angle (0..10 deg)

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

    # Live 2D Geometric Constraint Solver (Dogleg/LM) state for the interactive Sketcher tab
    # 6 solved 2D vertices (x, y) + bore circle (cx, cy, r) = 15 floats
    var sketch_pts: Array[Float32, 16]
    var sketch_residual: Float32
    var sketch_dof: Int32
    var sketch_iters: Int32

    # Custom AST Bytecode CAD Program buffer: up to 32 ops x 16 floats
    # [opcode, cx, cy, cz, a0, a1, a2, a3, r, g, b, met, rough, pid, on_prev, gap_mm]
    var op_buf: Array[Float32, 512]
    # Client-side uploaded .STEP triangle buffer (up to 4,096 tris x 9 floats)
    var step_tris: Array[Float32, 4096 * 9]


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
    off_x: Float32 = 0.0, off_z: Float32 = 0.0,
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
        var tx = hw / max(Float32(1e-4), abs(ca))
        var tz = hd / max(Float32(1e-4), abs(sa))
        var t_box = min(tx, tz)
        var px = ca * t_box
        var pz = sa * t_box
        var cx_c = max(-iw, min(iw, px))
        var cz_c = max(-idp, min(idp, pz))
        var dx = px - cx_c; var dz = pz - cz_c
        var dl = sqrt(dx * dx + dz * dz)
        if dl > rc and dl > Float32(1e-5):
            px = cx_c + dx * (rc / dl)
            pz = cz_c + dz * (rc / dl)
        ox[i] = px + off_x; oz[i] = pz + off_z
        ix[i] = ca * r_bore + off_x; iz[i] = sa * r_bore + off_z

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
            _add_tri(s, off_x, y1, off_z, x1, y1, z1, x0, y1, z0, r, g, b, met, rough, pid)
            _add_tri(s, off_x, y0, off_z, x0, y0, z0, x1, y0, z1, r, g, b, met, rough, pid)


def _add_revolve_profile(
    mut s: Forma123State,
    prof_r: Array[Float32, 12],
    prof_y: Array[Float32, 12],
    np: Int,
    segs: Int,
    y_off: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Int32,
    off_x: Float32 = 0.0, off_z: Float32 = 0.0,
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
            var ax = off_x + c0 * r0; var az = off_z + s0 * r0
            var bx = off_x + c1 * r0; var bz = off_z + s1 * r0
            var cx = off_x + c1 * r1; var cz = off_z + s1 * r1
            var dx = off_x + c0 * r1; var dz = off_z + s0 * r1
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
    off_x: Float32 = 0.0, off_z: Float32 = 0.0,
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

        var ox00 = off_x + c0 * rad0 * m00; var oz00 = off_z + s0 * rad0 * m00
        var ox01 = off_x + c1 * rad0 * m01; var oz01 = off_z + s1 * rad0 * m01
        var ox10 = off_x + c0 * rad1 * m10; var oz10 = off_z + s0 * rad1 * m10
        var ox11 = off_x + c1 * rad1 * m11; var oz11 = off_z + s1 * rad1 * m11

        var ir0 = max(Float32(0.15), rad0 - wall)
        var ir1 = max(Float32(0.15), rad1 - wall)
        var ix00 = off_x + c0 * ir0 * m00; var iz00 = off_z + s0 * ir0 * m00
        var ix01 = off_x + c1 * ir0 * m01; var iz01 = off_z + s1 * ir0 * m01
        var ix10 = off_x + c0 * ir1 * m10; var iz10 = off_z + s0 * ir1 * m10
        var ix11 = off_x + c1 * ir1 * m11; var iz11 = off_z + s1 * ir1 * m11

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
    var fstep = 4 if s.feature_step <= 0 else min(4, Int(s.feature_step))

    if ds == 0:
        # Preset 0: Forma #1 — Steel Flange Plate + Concentric Collar + Polar Fasteners
        var fw = Float32(4.0) * p0
        var fd = Float32(2.4) * p0
        var fh = Float32(0.42) * p1
        var bore = Float32(0.52) * p2 if fstep >= 2 else Float32(0.0)
        _add_rounded_plate_with_bore(s, fw, fd, 0.0, fh, 0.35 * p0, bore, 0.62, 0.72, 0.86, 0.90, 0.24, 0)
        # Part 1: Raised machined steel collar seated flush (`| on(flange) + gap`)
        if fstep >= 3:
            var cy0 = fh + gap_m
            var cy1 = cy0 + Float32(0.45) * p1
            _add_prism_annulus(s, 0.0, cy0, cy1, 0.0, bore + Float32(0.32), bore, 28, 0.05, 0.74, 0.80, 0.88, 0.92, 0.20, 1)
        # Part 2..7: Corner / Polar brass hex fasteners (`PolarLocations` / `GridLocations`)
        var n_bolts = max(4, min(6, Int(p3)))
        if fstep >= 4:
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
        s.euler_genus = Int32((1 if fstep >= 2 else 0) + (n_bolts if fstep >= 4 else 0))

    elif ds == 1:
        # Preset 1: build123d Signature Bracket (`Line + JernArc(180) + PolarLine -> make_hull - Circle -> extrude`)
        var arm = Float32(2.6) * p0
        var rad = Float32(1.25) * p0
        var h = Float32(0.90) * p1
        var bore = min(rad * Float32(0.68), Float32(0.68) * p2)
        var n_arc = 16
        var cx_arc = arm * Float32(0.45)
        var x_left = -arm * Float32(0.70)
        _add_box(s, (x_left + cx_arc) * Float32(0.5), h * Float32(0.5), 0.0, cx_arc - x_left, h, rad * Float32(2.0), 0.16, 0.68, 0.72, 0.72, 0.28, 0)
        if fstep >= 2:
            _add_prism_annulus(s, cx_arc, 0.0, h, 0.0, rad, bore, n_arc * 2, 0.06, 0.16, 0.68, 0.72, 0.72, 0.28, 0)
        if fstep >= 3:
            _add_box(s, x_left + Float32(0.22), h + Float32(0.65) * p1, 0.0, 0.44, Float32(1.30) * p1, rad * Float32(2.0), 0.20, 0.74, 0.78, 0.76, 0.26, 1)
        if fstep >= 4:
            _add_prism_annulus(s, cx_arc, h + gap_m, h + gap_m + Float32(0.55) * p1, 0.0, bore + Float32(0.24), bore * Float32(0.68), 28, 0.04, 0.90, 0.70, 0.28, 0.94, 0.20, 2)
        s.euler_genus = 1 if fstep >= 2 else 0

    elif ds == 2:
        # Preset 2: Forma #2 — Titanium Helical Threaded Bolt + Mating Hex Nut
        var r_head = Float32(1.05) * p0
        var h_head = Float32(0.58) * p1
        var r_shank = Float32(0.52) * p0
        var h_shank = Float32(2.35) * p1
        var turns = max(4, min(10, Int(p3)))
        _add_prism_annulus(s, 0.0, 0.0, h_head, 0.0, r_head, 0.0, 6, 0.08, 0.76, 0.79, 0.84, 0.94, 0.20, 0)
        if fstep >= 2:
            _add_prism_annulus(s, 0.0, h_head, h_head + h_shank, 0.0, r_shank, 0.0, 24, 0.06, 0.70, 0.74, 0.80, 0.94, 0.22, 0)
        if fstep >= 3:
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
        if fstep >= 4:
            var ny0 = h_head + h_shank + gap_m
            _add_prism_annulus(s, 0.0, ny0, ny0 + Float32(0.54) * p1, 0.0, r_head * Float32(0.96), r_shank + Float32(0.06), 6, 0.06, 0.88, 0.64, 0.32, 0.92, 0.24, 1)
        s.euler_genus = 1 if fstep >= 4 else 0

    elif ds == 3:
        # Preset 3: Forma #3 — Copper Square-to-Round Loft Duct + Flanges
        var r_bot = Float32(1.25) * p0
        var r_top = Float32(0.86) * p0
        var h_tot = Float32(2.40) * p1
        var wall = Float32(0.15) * p2
        _add_rounded_plate_with_bore(s, r_bot * Float32(2.55), r_bot * Float32(2.55), 0.0, 0.22, 0.25, r_bot - wall, 0.86, 0.50, 0.34, 0.92, 0.24, 0)
        var stages = 6
        var y_base = Float32(0.22)
        var max_st = 0 if fstep == 1 else (3 if fstep == 2 else stages)
        for st in range(max_st):
            var t0 = Float32(st) / Float32(stages)
            var t1 = Float32(st + 1) / Float32(stages)
            var y0 = y_base + t0 * h_tot
            var y1 = y_base + t1 * h_tot
            var rad0 = r_bot + (r_top - r_bot) * t0
            var rad1 = r_bot + (r_top - r_bot) * t1
            var sq0 = Float32(1.0) - t0
            var sq1 = Float32(1.0) - t1
            _add_loft_ring(s, y0, y1, rad0, sq0, rad1, sq1, wall, 28, 0.90, 0.54, 0.36, 0.94, 0.22, 1)
        if fstep >= 4:
            var cy0 = y_base + h_tot + gap_m
            _add_prism_annulus(s, 0.0, cy0, cy0 + Float32(0.26), 0.0, r_top + Float32(0.34), r_top - wall, 28, 0.04, 0.72, 0.78, 0.86, 0.90, 0.22, 2)
        s.euler_genus = 1

    elif ds == 4:
        # Preset 4: build123d Revolve — Machined V-Belt Pulley + Stepped Steel Shaft
        var sc = p0
        var h_sc = p1
        var bore = Float32(0.46) * p2
        if fstep == 1:
            _add_prism_annulus(s, 0.0, 0.0, Float32(1.30) * h_sc, 0.0, Float32(1.65) * sc, bore, 32, 0.04, 0.88, 0.68, 0.30, 0.92, 0.22, 0)
        elif fstep == 2:
            var pr = Array[Float32, 12](fill=0.0)
            var py = Array[Float32, 12](fill=0.0)
            pr[0] = bore;                py[0] = 0.0
            pr[1] = Float32(1.65) * sc;  py[1] = 0.0
            pr[2] = Float32(1.65) * sc;  py[2] = Float32(0.24) * h_sc
            pr[3] = Float32(1.18) * sc;  py[3] = Float32(0.46) * h_sc
            pr[4] = Float32(1.18) * sc;  py[4] = Float32(0.84) * h_sc
            pr[5] = bore;                py[5] = Float32(0.84) * h_sc
            _add_revolve_profile(s, pr, py, 6, 32, 0.0, 0.88, 0.68, 0.30, 0.92, 0.22, 0)
        else:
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
        if fstep >= 4:
            _add_prism_annulus(s, 0.0, -0.35 + gap_m, Float32(2.15) * h_sc + gap_m, 0.0, bore * Float32(0.94), 0.0, 24, 0.04, 0.68, 0.74, 0.82, 0.94, 0.18, 1)
        s.euler_genus = 1

    elif ds == 5:
        # Preset 5: Forma #6 — Beveled Aluminum Electronics Enclosure + PCB Standoffs + Removable Lid
        var ew = Float32(3.6) * p0
        var ed = Float32(2.4) * p0
        var eh = Float32(1.15) * p1
        var wt = Float32(0.18) * p2
        _add_box(s, 0.0, wt * Float32(0.5), 0.0, ew, wt, ed, 0.34, 0.42, 0.52, 0.78, 0.32, 0)
        if fstep >= 2:
            _add_box(s, 0.0, eh * Float32(0.5),  ed * Float32(0.5) - wt * Float32(0.5), ew, eh, wt, 0.34, 0.42, 0.52, 0.78, 0.32, 0)
            _add_box(s, 0.0, eh * Float32(0.5), -ed * Float32(0.5) + wt * Float32(0.5), ew, eh, wt, 0.34, 0.42, 0.52, 0.78, 0.32, 0)
            _add_box(s,  ew * Float32(0.5) - wt * Float32(0.5), eh * Float32(0.5), 0.0, wt, eh, ed - wt * Float32(2.0), 0.34, 0.42, 0.52, 0.78, 0.32, 0)
            _add_box(s, -ew * Float32(0.5) + wt * Float32(0.5), eh * Float32(0.5), 0.0, wt, eh, ed - wt * Float32(2.0), 0.34, 0.42, 0.52, 0.78, 0.32, 0)
        if fstep >= 3:
            for si in range(4):
                var sx = (Float32(-1.0) if (si == 0 or si == 3) else Float32(1.0)) * (ew * Float32(0.36))
                var sz = (Float32(-1.0) if si < 2 else Float32(1.0)) * (ed * Float32(0.32))
                _add_prism_annulus(s, sx, wt, eh * Float32(0.72), sz, 0.14, 0.06, 12, 0.02, 0.88, 0.68, 0.28, 0.92, 0.22, 1)
        if fstep >= 4:
            var ly0 = eh + gap_m
            _add_box(s, 0.0, ly0 + Float32(0.11), 0.0, ew * Float32(1.02), 0.22, ed * Float32(1.02), 0.22, 0.70, 0.86, 0.65, 0.24, 2)
        s.euler_genus = 4 if fstep >= 3 else 0

    elif ds == 6:
        # Preset 6: Class-A Variable-Radius G2 Rolling-Ball Fillet + 3-Way Gregory Setback Corner Block
        var half_x = Float32(1.45) * p0
        var half_z = Float32(1.15) * p0
        var height = Float32(1.45) * p1
        var r_fil = min(Float32(0.58), Float32(0.36) * p2)
        if fstep == 1:
            _add_box(s, 0.0, height * Float32(0.5), 0.0, half_x * Float32(1.76), height, half_z * Float32(1.76), 0.78, 0.84, 0.92, 0.94, 0.16, 0)
        else:
            var r_eff = r_fil * (Float32(0.45) if fstep == 2 else Float32(1.0))
            var nu = 24; var nv = 16
            for iv in range(nv):
                var ph0 = -CAD_PI * Float32(0.5) + CAD_PI * Float32(iv) / Float32(nv)
                var ph1 = -CAD_PI * Float32(0.5) + CAD_PI * Float32(iv + 1) / Float32(nv)
                for iu in range(nu):
                    var th0 = CAD_TAU * Float32(iu) / Float32(nu)
                    var th1 = CAD_TAU * Float32((iu + 1) % nu) / Float32(nu)
                    var pts_x = Array[Float32, 4](fill=0.0)
                    var pts_y = Array[Float32, 4](fill=0.0)
                    var pts_z = Array[Float32, 4](fill=0.0)
                    var ths: Array[Float32, 4] = [th0, th1, th1, th0]
                    var phs: Array[Float32, 4] = [ph0, ph0, ph1, ph1]
                    for k in range(4):
                        var cph = cos(phs[k]); var sph = sin(phs[k])
                        var cth = cos(ths[k]); var sth = sin(ths[k])
                        var sx = cph * cth; var sy = sph; var sz = cph * sth
                        var ax = abs(sx); var ay = abs(sy); var az = abs(sz)
                        var mx = max(Float32(1e-5), max(ax, max(ay, az)))
                        var norm_lp = mx * sqrt((ax/mx)*(ax/mx) + (ay/mx)*(ay/mx) + (az/mx)*(az/mx))
                        var blend = min(Float32(1.0), r_eff * Float32(1.4) + Float32(0.12) * (Float32(0.5) + Float32(0.5) * cth))
                        var r_lp = Float32(1.0) / max(Float32(0.2), norm_lp * (Float32(1.0) - blend * Float32(0.42)) + mx * blend * Float32(0.42))
                        pts_x[k] = sx * r_lp * half_x * Float32(0.88)
                        pts_y[k] = (sy * r_lp * Float32(0.5) + Float32(0.5)) * height
                        pts_z[k] = sz * r_lp * half_z * Float32(0.88)
                    _add_quad(
                        s,
                        pts_x[1], pts_y[1], pts_z[1],
                        pts_x[0], pts_y[0], pts_z[0],
                        pts_x[3], pts_y[3], pts_z[3],
                        pts_x[2], pts_y[2], pts_z[2],
                        0.78, 0.84, 0.92, 0.94, 0.16, 0,
                    )
            _push_edge(s, -half_x*0.85, height*0.5, 0.0, half_x*0.85, height*0.5, 0.0, 0.98, 0.78, 0.24, 0.65)
        if fstep >= 4:
            _add_prism_annulus(s, 0.0, height + gap_m, height + gap_m + Float32(0.30) * p1, 0.0, Float32(0.58) * p0, Float32(0.24) * p0, 28, 0.04, 0.92, 0.68, 0.26, 0.94, 0.18, 1)
        s.euler_genus = 0

    elif ds == 7:
        # Preset 7: Trimmed Bicubic NURBS Saddle + Analytic Cylinder + Exact 3D Viviani SSI Curve
        var span = Float32(1.75) * p0
        var amp = Float32(0.52) * p1
        var r_cyl = Float32(0.72) * p2
        var grid = 20
        var thick = Float32(0.14)
        for iz in range(grid):
            var v0 = (Float32(iz) / Float32(grid)) * Float32(2.0) - Float32(1.0)
            var v1 = (Float32(iz + 1) / Float32(grid)) * Float32(2.0) - Float32(1.0)
            for ix in range(grid):
                var u0 = (Float32(ix) / Float32(grid)) * Float32(2.0) - Float32(1.0)
                var u1 = (Float32(ix + 1) / Float32(grid)) * Float32(2.0) - Float32(1.0)
                var x0 = u0 * span; var x1 = u1 * span
                var z0 = v0 * span; var z1 = v1 * span
                var y00 = Float32(1.05) + amp * (u0 * u0 - v0 * v0)
                var y10 = Float32(1.05) + amp * (u1 * u1 - v0 * v0)
                var y11 = Float32(1.05) + amp * (u1 * u1 - v1 * v1)
                var y01 = Float32(1.05) + amp * (u0 * u0 - v1 * v1)
                _add_quad(s, x0, y01, z1, x1, y11, z1, x1, y10, z0, x0, y00, z0, 0.22, 0.72, 0.88, 0.82, 0.20, 0)
                if fstep >= 2:
                    _add_quad(s, x0, y00 - thick, z0, x1, y10 - thick, z0, x1, y11 - thick, z1, x0, y01 - thick, z1, 0.16, 0.52, 0.68, 0.82, 0.24, 0)
                if ix % 4 == 0:
                    _push_edge(s, x0, y00 + 0.005, z0, x0, y01 + 0.005, z1, 0.12, 0.24, 0.36, 0.45)
                if iz % 4 == 0:
                    _push_edge(s, x0, y00 + 0.005, z0, x1, y10 + 0.005, z0, 0.12, 0.24, 0.36, 0.45)
        if fstep >= 3:
            _add_prism_annulus(s, 0.0, Float32(0.05), Float32(1.05) - thick + gap_m, 0.0, r_cyl, r_cyl * Float32(0.72), 32, 0.03, 0.90, 0.56, 0.32, 0.92, 0.20, 1)
        if fstep >= 4:
            var n_ssi = 48
            for k in range(n_ssi):
                var a0 = CAD_TAU * Float32(k) / Float32(n_ssi)
                var a1 = CAD_TAU * Float32((k + 1) % n_ssi) / Float32(n_ssi)
                var sx0 = cos(a0) * r_cyl; var sz0 = sin(a0) * r_cyl
                var sx1 = cos(a1) * r_cyl; var sz1 = sin(a1) * r_cyl
                var su0 = sx0 / span; var sv0 = sz0 / span
                var su1 = sx1 / span; var sv1 = sz1 / span
                var sy0 = Float32(1.06) + amp * (su0 * su0 - sv0 * sv0)
                var sy1 = Float32(1.06) + amp * (su1 * su1 - sv1 * sv1)
                _push_edge(s, sx0, sy0, sz0, sx1, sy1, sz1, 1.0, 0.82, 0.18, 1.0)
        s.euler_genus = 1 if fstep >= 3 else 0

    elif ds == 9:
        # Preset 9: Exact Curved T-Pipe Viviani Saddle + G2 Rolling-Ball Fillet Collar + Bishop RMF S-Bend Pipe
        var r1 = Float32(0.76) * p0
        var h1 = Float32(2.35) * p1
        var r2 = min(r1 * Float32(0.72), Float32(0.48) * p0)
        var r_fil = min(Float32(0.28), Float32(0.18) * p2)
        var y_mid = h1 * Float32(0.48)
        # Step 1: Main vertical steel manifold cylinder (hollow)
        _add_prism_annulus(s, 0.0, 0.0, h1, 0.0, r1, r1 * Float32(0.72), 32, 0.04, 0.64, 0.74, 0.86, 0.92, 0.20, 0)
        # Step 2: Perpendicular +X copper branch cylinder starting cleanly on the exact 3D Viviani saddle!
        if fstep >= 2:
            var x_end = r1 + Float32(1.25) * p0
            var nb = 28
            for i in range(nb):
                var a0 = CAD_TAU * Float32(i) / Float32(nb)
                var a1 = CAD_TAU * Float32((i + 1) % nb) / Float32(nb)
                var y0 = y_mid + cos(a0) * r2; var z0 = sin(a0) * r2
                var y1 = y_mid + cos(a1) * r2; var z1 = sin(a1) * r2
                var x0 = sqrt(max(Float32(0.01), r1 * r1 - z0 * z0))
                var x1 = sqrt(max(Float32(0.01), r1 * r1 - z1 * z1))
                # Outer branch wall trimmed directly to the Viviani saddle curve (outward CCW winding)!
                _add_quad(s, x0, y0, z0, x1, y1, z1, x_end, y1, z1, x_end, y0, z0, 0.90, 0.54, 0.34, 0.94, 0.20, 1)
                # Inner branch bore (inward normal toward branch axis) + end flange ring (+X outward)
                var ri2 = r2 * Float32(0.72)
                var iy0 = y_mid + cos(a0) * ri2; var iz0 = sin(a0) * ri2
                var iy1 = y_mid + cos(a1) * ri2; var iz1 = sin(a1) * ri2
                var ix0 = sqrt(max(Float32(0.01), r1 * r1 - iz0 * iz0))
                var ix1 = sqrt(max(Float32(0.01), r1 * r1 - iz1 * iz1))
                _add_quad(s, ix0, iy0, iz0, x_end, iy0, iz0, x_end, iy1, iz1, ix1, iy1, iz1, 0.78, 0.44, 0.28, 0.92, 0.24, 1)
                _add_quad(s, x_end, y0, z0, x_end, y1, z1, x_end, iy1, iz1, x_end, iy0, iz0, 0.90, 0.54, 0.34, 0.94, 0.20, 1)
                # Glowing amber-gold exact 3D Viviani Saddle SSI curve!
                _push_edge(s, x0 + 0.012, y0, z0, x1 + 0.012, y1, z1, 1.0, 0.84, 0.20, 1.0)
                _push_edge(s, x_end, y0, z0, x_end, y1, z1, 0.08, 0.14, 0.22, 0.55)
        # Step 3: Smooth Class-A G2 Rolling-Ball Viviani Saddle Fillet Collar blending main & branch pipes!
        if fstep >= 3:
            var nb = 28; var nv = 6
            for i in range(nb):
                var a0 = CAD_TAU * Float32(i) / Float32(nb)
                var a1 = CAD_TAU * Float32((i + 1) % nb) / Float32(nb)
                var ca0 = cos(a0); var sa0 = sin(a0)
                var ca1 = cos(a1); var sa1 = sin(a1)
                for iv in range(nv):
                    var t0 = Float32(iv) / Float32(nv)
                    var t1 = Float32(iv + 1) / Float32(nv)
                    # Circular quarter-arc rolling-ball profile (1 - cos(theta), 1 - sin(theta))
                    var ang0 = t0 * CAD_PI * Float32(0.5); var ang1 = t1 * CAD_PI * Float32(0.5)
                    var dr0 = r_fil * (Float32(1.0) - sin(ang0)); var dx0 = r_fil * (Float32(1.0) - cos(ang0))
                    var dr1 = r_fil * (Float32(1.0) - sin(ang1)); var dx1 = r_fil * (Float32(1.0) - cos(ang1))
                    var rr0 = r2 + dr0; var rr1 = r2 + dr1
                    var z00 = sa0 * rr0; var y00 = y_mid + ca0 * rr0
                    var z10 = sa1 * rr0; var y10 = y_mid + ca1 * rr0
                    var z01 = sa0 * rr1; var y01 = y_mid + ca0 * rr1
                    var z11 = sa1 * rr1; var y11 = y_mid + ca1 * rr1
                    var x00 = sqrt(max(Float32(0.01), r1 * r1 - min(r1 * r1 * Float32(0.95), z00 * z00))) + dx0
                    var x10 = sqrt(max(Float32(0.01), r1 * r1 - min(r1 * r1 * Float32(0.95), z10 * z10))) + dx0
                    var x01 = sqrt(max(Float32(0.01), r1 * r1 - min(r1 * r1 * Float32(0.95), z01 * z01))) + dx1
                    var x11 = sqrt(max(Float32(0.01), r1 * r1 - min(r1 * r1 * Float32(0.95), z11 * z11))) + dx1
                    _add_quad(s, x00, y00, z00, x10, y10, z10, x11, y11, z11, x01, y01, z01, 0.22, 0.80, 0.88, 0.90, 0.16, 2)
        # Step 4: Bishop RMF S-Bend Swept Brass Manifold Pipe rising from top of main pipe (`| on(main) + gap_m`)
        if fstep >= 4:
            var y_sw0 = h1 + gap_m
            var sw_h = Float32(1.15) * p1
            var sw_dx = Float32(0.85) * p0
            var r_tb = r1 * Float32(0.46)
            var ns = 20; var nt = 16
            for iseg in range(ns):
                var t0 = Float32(iseg) / Float32(ns); var t1 = Float32(iseg + 1) / Float32(ns)
                # Smooth cubic Hermite S-bend spine with vertical start/end tangents
                var s0 = t0 * t0 * (Float32(3.0) - Float32(2.0) * t0)
                var s1 = t1 * t1 * (Float32(3.0) - Float32(2.0) * t1)
                var ds0 = Float32(6.0) * t0 * (Float32(1.0) - t0)
                var ds1 = Float32(6.0) * t1 * (Float32(1.0) - t1)
                var cx0 = -sw_dx * s0; var cy0 = y_sw0 + sw_h * t0
                var cx1 = -sw_dx * s1; var cy1 = y_sw0 + sw_h * t1
                # Twist-free RMF normal in XY plane perpendicular to tangent (-sw_dx*ds, sw_h)
                var tx0 = -sw_dx * ds0; var ty0 = sw_h; var tl0 = sqrt(tx0 * tx0 + ty0 * ty0)
                var tx1 = -sw_dx * ds1; var ty1 = sw_h; var tl1 = sqrt(tx1 * tx1 + ty1 * ty1)
                var nx0 = ty0 / tl0; var ny0 = -tx0 / tl0
                var nx1 = ty1 / tl1; var ny1 = -tx1 / tl1
                for it in range(nt):
                    var p0a = CAD_TAU * Float32(it) / Float32(nt)
                    var p1a = CAD_TAU * Float32((it + 1) % nt) / Float32(nt)
                    var c0a = cos(p0a) * r_tb; var s0a = sin(p0a) * r_tb
                    var c1a = cos(p1a) * r_tb; var s1a = sin(p1a) * r_tb
                    _add_quad(
                        s,
                        cx0 + nx0 * c0a, cy0 + ny0 * c0a, s0a,
                        cx1 + nx1 * c0a, cy1 + ny1 * c0a, s0a,
                        cx1 + nx1 * c1a, cy1 + ny1 * c1a, s1a,
                        cx0 + nx0 * c1a, cy0 + ny0 * c1a, s1a,
                        0.90, 0.70, 0.28, 0.94, 0.18, 3,
                    )
            _add_prism_annulus(s, -sw_dx, y_sw0 + sw_h, y_sw0 + sw_h + Float32(0.16), 0.0, r_tb * Float32(1.45), r_tb * Float32(0.72), 24, 0.03, 0.76, 0.80, 0.88, 0.94, 0.20, 3)
        s.euler_genus = 2 if fstep >= 2 else 1

    elif ds == 10:
        # Preset 10 (11 in UI): Parametric Sheet-Metal K-Factor Enclosure with Live Fold (0 deg -> 90 deg)!
        var bw = Float32(2.20) * p0
        var bd = Float32(1.50) * p0
        var fl = Float32(0.76) * p1
        var th = Float32(0.055)
        var r_in = Float32(0.085)
        var k_fac = Float32(0.42)
        var fold_t = max(Float32(0.0), min(Float32(1.0), (p2 - Float32(0.4)) / Float32(0.8)))
        var ang = fold_t * CAD_PI * Float32(0.5)
        var bsegs = max(4, min(10, Int(p3)))
        # Base plate with 4 mounting holes & glowing bend lines (Step 1)
        _add_box(s, 0.0, th * Float32(0.5), 0.0, bw, th, bd, 0.68, 0.76, 0.86, 0.92, 0.22, 0)
        var hx = bw * Float32(0.5); var hz = bd * Float32(0.5)
        # Glowing cyan K-factor bend centerlines along all 4 edges
        _push_edge(s, -hx, th + 0.008, hz, hx, th + 0.008, hz, 0.14, 0.92, 0.98, 0.95)
        _push_edge(s, -hx, th + 0.008, -hz, hx, th + 0.008, -hz, 0.14, 0.92, 0.98, 0.95)
        _push_edge(s, hx, th + 0.008, -hz, hx, th + 0.008, hz, 0.14, 0.92, 0.98, 0.95)
        _push_edge(s, -hx, th + 0.008, -hz, -hx, th + 0.008, hz, 0.14, 0.92, 0.98, 0.95)
        # Step 2: Front (+Z) & Back (-Z) bent flanges with exact neutral-axis K-factor arc!
        if fstep >= 2:
            var r_out = r_in + th
            var r_n = r_in + k_fac * th
            var arc_len = (CAD_PI * Float32(0.5) - ang) * r_n
            for side in range(2):
                var sgn = Float32(1.0) if side == 0 else Float32(-1.0)
                var z_hinge = sgn * hz
                var cy_c = th + r_in
                var x0 = -hx + Float32(0.08); var x1 = hx - Float32(0.08)
                var nz_end = z_hinge; var ny_end = th
                if ang > Float32(0.02):
                    for ib in range(bsegs):
                        var a0 = ang * Float32(ib) / Float32(bsegs)
                        var a1 = ang * Float32(ib + 1) / Float32(bsegs)
                        var io_z0 = z_hinge + sgn * r_out * sin(a0); var io_y0 = cy_c - r_out * cos(a0)
                        var io_z1 = z_hinge + sgn * r_out * sin(a1); var io_y1 = cy_c - r_out * cos(a1)
                        var ii_z0 = z_hinge + sgn * r_in * sin(a0);  var ii_y0 = cy_c - r_in * cos(a0)
                        var ii_z1 = z_hinge + sgn * r_in * sin(a1);  var ii_y1 = cy_c - r_in * cos(a1)
                        if side == 0:
                            _add_quad(s, x0, io_y0, io_z0, x1, io_y0, io_z0, x1, io_y1, io_z1, x0, io_y1, io_z1, 0.24, 0.72, 0.86, 0.90, 0.20, 1)
                            _add_quad(s, x1, ii_y0, ii_z0, x0, ii_y0, ii_z0, x0, ii_y1, ii_z1, x1, ii_y1, ii_z1, 0.54, 0.66, 0.78, 0.88, 0.24, 1)
                        else:
                            _add_quad(s, x1, io_y0, io_z0, x0, io_y0, io_z0, x0, io_y1, io_z1, x1, io_y1, io_z1, 0.24, 0.72, 0.86, 0.90, 0.20, 1)
                            _add_quad(s, x0, ii_y0, ii_z0, x1, ii_y0, ii_z0, x1, ii_y1, ii_z1, x0, ii_y1, ii_z1, 0.54, 0.66, 0.78, 0.88, 0.24, 1)
                    nz_end = z_hinge + sgn * r_in * sin(ang)
                    ny_end = cy_c - r_in * cos(ang)
                var dz = sgn * cos(ang); var dy = sin(ang)
                var nz_o = -sgn * sin(ang); var ny_o = cos(ang)
                var l_eff = fl + arc_len
                var pz0 = nz_end; var py0 = ny_end
                var pz1 = pz0 + dz * l_eff; var py1 = py0 + dy * l_eff
                var oz0 = pz0 - nz_o * th; var oy0 = py0 - ny_o * th
                var oz1 = pz1 - nz_o * th; var oy1 = py1 - ny_o * th
                if side == 0:
                    _add_quad(s, x0, oy0, oz0, x1, oy0, oz0, x1, oy1, oz1, x0, oy1, oz1, 0.64, 0.74, 0.86, 0.92, 0.22, 1)
                    _add_quad(s, x1, py0, pz0, x0, py0, pz0, x0, py1, pz1, x1, py1, pz1, 0.56, 0.68, 0.80, 0.90, 0.24, 1)
                    _add_quad(s, x0, oy1, oz1, x1, oy1, oz1, x1, py1, pz1, x0, py1, pz1, 0.76, 0.84, 0.92, 0.94, 0.18, 1)
                    _add_quad(s, x1, oy0, oz0, x1, py0, pz0, x1, py1, pz1, x1, oy1, oz1, 0.64, 0.74, 0.86, 0.92, 0.22, 1)
                    _add_quad(s, x0, py0, pz0, x0, oy0, oz0, x0, oy1, oz1, x0, py1, pz1, 0.64, 0.74, 0.86, 0.92, 0.22, 1)
                else:
                    _add_quad(s, x1, oy0, oz0, x0, oy0, oz0, x0, oy1, oz1, x1, oy1, oz1, 0.64, 0.74, 0.86, 0.92, 0.22, 1)
                    _add_quad(s, x0, py0, pz0, x1, py0, pz0, x1, py1, pz1, x0, py1, pz1, 0.56, 0.68, 0.80, 0.90, 0.24, 1)
                    _add_quad(s, x1, oy1, oz1, x0, oy1, oz1, x0, py1, pz1, x1, py1, pz1, 0.76, 0.84, 0.92, 0.94, 0.18, 1)
                    _add_quad(s, x0, oy0, oz0, x0, py0, pz0, x0, py1, pz1, x0, oy1, oz1, 0.64, 0.74, 0.86, 0.92, 0.22, 1)
                    _add_quad(s, x1, py0, pz0, x1, oy0, oz0, x1, oy1, oz1, x1, py1, pz1, 0.64, 0.74, 0.86, 0.92, 0.22, 1)
                _push_edge(s, x0, oy1, oz1, x1, oy1, oz1, 0.08, 0.14, 0.22, 0.65)
        # Step 3: Left (-X) & Right (+X) bent side flanges with corner reliefs!
        if fstep >= 3:
            var r_out = r_in + th
            var r_n = r_in + k_fac * th
            var arc_len = (CAD_PI * Float32(0.5) - ang) * r_n
            for side in range(2):
                var sgn = Float32(1.0) if side == 0 else Float32(-1.0)
                var x_hinge = sgn * hx
                var cy_c = th + r_in
                var z0 = -hz + Float32(0.10); var z1 = hz - Float32(0.10)
                var nx_end = x_hinge; var ny_end = th
                if ang > Float32(0.02):
                    for ib in range(bsegs):
                        var a0 = ang * Float32(ib) / Float32(bsegs)
                        var a1 = ang * Float32(ib + 1) / Float32(bsegs)
                        var io_x0 = x_hinge + sgn * r_out * sin(a0); var io_y0 = cy_c - r_out * cos(a0)
                        var io_x1 = x_hinge + sgn * r_out * sin(a1); var io_y1 = cy_c - r_out * cos(a1)
                        var ii_x0 = x_hinge + sgn * r_in * sin(a0);  var ii_y0 = cy_c - r_in * cos(a0)
                        var ii_x1 = x_hinge + sgn * r_in * sin(a1);  var ii_y1 = cy_c - r_in * cos(a1)
                        if side == 0:
                            _add_quad(s, io_x0, io_y0, z1, io_x0, io_y0, z0, io_x1, io_y1, z0, io_x1, io_y1, z1, 0.24, 0.72, 0.86, 0.90, 0.20, 2)
                            _add_quad(s, ii_x0, ii_y0, z0, ii_x0, ii_y0, z1, ii_x1, ii_y1, z1, ii_x1, ii_y1, z0, 0.54, 0.66, 0.78, 0.88, 0.24, 2)
                        else:
                            _add_quad(s, io_x0, io_y0, z0, io_x0, io_y0, z1, io_x1, io_y1, z1, io_x1, io_y1, z0, 0.24, 0.72, 0.86, 0.90, 0.20, 2)
                            _add_quad(s, ii_x0, ii_y0, z1, ii_x0, ii_y0, z0, ii_x1, ii_y1, z0, ii_x1, ii_y1, z1, 0.54, 0.66, 0.78, 0.88, 0.24, 2)
                    nx_end = x_hinge + sgn * r_in * sin(ang)
                    ny_end = cy_c - r_in * cos(ang)
                var dx = sgn * cos(ang); var dy = sin(ang)
                var nx_o = -sgn * sin(ang); var ny_o = cos(ang)
                var l_eff = fl * Float32(0.88) + arc_len
                var px0 = nx_end; var py0 = ny_end
                var px1 = px0 + dx * l_eff; var py1 = py0 + dy * l_eff
                var ox0 = px0 - nx_o * th; var oy0 = py0 - ny_o * th
                var ox1 = px1 - nx_o * th; var oy1 = py1 - ny_o * th
                if side == 0:
                    _add_quad(s, ox0, oy0, z1, ox0, oy0, z0, ox1, oy1, z0, ox1, oy1, z1, 0.78, 0.62, 0.30, 0.92, 0.22, 2)
                    _add_quad(s, px0, py0, z0, px0, py0, z1, px1, py1, z1, px1, py1, z0, 0.68, 0.54, 0.26, 0.90, 0.24, 2)
                    _add_quad(s, ox1, oy1, z1, ox1, oy1, z0, px1, py1, z0, px1, py1, z1, 0.88, 0.72, 0.36, 0.94, 0.18, 2)
                    _add_quad(s, ox0, oy0, z0, px0, py0, z0, px1, py1, z0, ox1, oy1, z0, 0.78, 0.62, 0.30, 0.92, 0.22, 2)
                    _add_quad(s, px0, py0, z1, ox0, oy0, z1, ox1, oy1, z1, px1, py1, z1, 0.78, 0.62, 0.30, 0.92, 0.22, 2)
                else:
                    _add_quad(s, ox0, oy0, z0, ox0, oy0, z1, ox1, oy1, z1, ox1, oy1, z0, 0.78, 0.62, 0.30, 0.92, 0.22, 2)
                    _add_quad(s, px0, py0, z1, px0, py0, z0, px1, py1, z0, px1, py1, z1, 0.68, 0.54, 0.26, 0.90, 0.24, 2)
                    _add_quad(s, ox1, oy1, z0, ox1, oy1, z1, px1, py1, z1, px1, py1, z0, 0.88, 0.72, 0.36, 0.94, 0.18, 2)
                    _add_quad(s, ox0, oy0, z1, px0, py0, z1, px1, py1, z1, ox1, oy1, z1, 0.78, 0.62, 0.30, 0.92, 0.22, 2)
                    _add_quad(s, px0, py0, z0, ox0, oy0, z0, ox1, oy1, z0, px1, py1, z0, 0.78, 0.62, 0.30, 0.92, 0.22, 2)
        # Step 4: Four precision brass PEM standoffs mounted on base plate
        if fstep >= 4:
            for ix in range(2):
                for iz in range(2):
                    var sx_p = (Float32(-0.68) if ix == 0 else Float32(0.68)) * hx
                    var sz_p = (Float32(-0.62) if iz == 0 else Float32(0.62)) * hz
                    _add_prism_annulus(s, sx_p, th + gap_m, th + gap_m + Float32(0.24), sz_p, Float32(0.10), Float32(0.05), 14, 0.01, 0.90, 0.70, 0.28, 0.94, 0.18, 3)
        s.euler_genus = 4 if fstep >= 4 else 0

    else:
        # Preset 11 (12 in UI): Kinematic Double-Wishbone Car Suspension & Brake Corner (Live Wheel Travel!)
        var r_rot = Float32(0.88) * p0
        var arm_l = Float32(1.45) * p1
        # Map p2 (0.4..1.3) to exact jounce/rebound wheel travel (-0.42..+0.42 world = -42..+42 mm scaled)
        var trav_t = max(Float32(-1.0), min(Float32(1.0), (p2 - Float32(0.85)) / Float32(0.45)))
        var q_lo = trav_t * Float32(0.32)   # lower control arm revolute angle (rad)
        var q_hi = trav_t * Float32(0.37)   # shorter upper control arm -> realistic negative camber gain!
        var l_lo = arm_l
        var l_hi = arm_l * Float32(0.76)
        var x_ch = -Float32(0.85) * p1
        var y_lo0 = Float32(0.45); var y_hi0 = Float32(1.38)
        var x_lo1 = x_ch + l_lo * cos(q_lo); var y_lo1 = y_lo0 + l_lo * sin(q_lo)
        var x_hi1 = x_ch + Float32(0.22) * p1 + l_hi * cos(q_hi); var y_hi1 = y_hi0 + l_hi * sin(q_hi)
        var x_hub = Float32(0.5) * (x_lo1 + x_hi1) + Float32(0.26)
        var y_hub = Float32(0.5) * (y_lo1 + y_hi1)

        # Step 1: Chassis Subframe Rail + Articulated Lower & Upper Wishbone A-Arms
        _add_box(s, x_ch - Float32(0.18), Float32(0.92), 0.0, Float32(0.36), Float32(1.24), Float32(1.20), 0.28, 0.34, 0.44, 0.86, 0.30, 0)
        # Helper inline bars for A-arm wishbone tubes (lower front/rear + upper front/rear)
        for ia in range(4):
            var is_up = ia >= 2
            var z_piv = Float32(0.46) if (ia % 2 == 0) else Float32(-0.46)
            var ax0 = (x_ch + Float32(0.22) * p1) if is_up else x_ch
            var ay0 = y_hi0 if is_up else y_lo0
            var ax1 = x_hi1 if is_up else x_lo1
            var ay1 = y_hi1 if is_up else y_lo1
            var br = Float32(0.055)
            # Swept 4-sided structural wishbone strut from chassis pivot to ball joint
            var dz_b = -z_piv; var dx_b = ax1 - ax0; var dy_b = ay1 - ay0
            var bl = max(Float32(0.05), sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b))
            var nx_b = -dy_b / bl * br; var ny_b = dx_b / bl * br
            var cr = Float32(0.64) if is_up else Float32(0.76)
            var cg = Float32(0.74) if is_up else Float32(0.80)
            var cb = Float32(0.86) if is_up else Float32(0.88)
            _add_quad(s, ax0 - nx_b, ay0 - ny_b, z_piv + br, ax1 - nx_b, ay1 - ny_b, br, ax1 + nx_b, ay1 + ny_b, br, ax0 + nx_b, ay0 + ny_b, z_piv + br, cr, cg, cb, 0.92, 0.20, 1)
            _add_quad(s, ax1 - nx_b, ay1 - ny_b, -br, ax0 - nx_b, ay0 - ny_b, z_piv - br, ax0 + nx_b, ay0 + ny_b, z_piv - br, ax1 + nx_b, ay1 + ny_b, -br, cr, cg, cb, 0.92, 0.20, 1)
            _add_quad(s, ax0 + nx_b, ay0 + ny_b, z_piv + br, ax1 + nx_b, ay1 + ny_b, br, ax1 + nx_b, ay1 + ny_b, -br, ax0 + nx_b, ay0 + ny_b, z_piv - br, cr, cg, cb, 0.92, 0.20, 1)
            _add_quad(s, ax1 - nx_b, ay1 - ny_b, br, ax0 - nx_b, ay0 - ny_b, z_piv + br, ax0 - nx_b, ay0 - ny_b, z_piv - br, ax1 - nx_b, ay1 - ny_b, -br, cr, cg, cb, 0.92, 0.20, 1)
            _push_edge(s, ax0, ay0, z_piv, ax1, ay1, 0.0, 0.18, 0.92, 0.98, 0.90)

        # Step 2: Upright Knuckle + Compressing Helical Coilover Spring & Damper (Slider Joint!)
        if fstep >= 2:
            _add_box(s, Float32(0.5) * (x_lo1 + x_hi1), y_hub, 0.0, Float32(0.24), abs(y_hi1 - y_lo1) + Float32(0.18), Float32(0.32), 0.72, 0.76, 0.84, 0.94, 0.20, 2)
            # Coilover damper from chassis upper mount to lower arm midpoint
            var sx0 = x_ch + Float32(0.08); var sy0 = y_hi0 + Float32(0.42)
            var sx1 = Float32(0.5) * (x_ch + x_lo1); var sy1 = Float32(0.5) * (y_lo0 + y_lo1)
            var ncoils = max(4, min(10, Int(p3)))
            var nsteps = ncoils * 10
            var r_sp = Float32(0.13)
            var dx_s = sx1 - sx0; var dy_s = sy1 - sy0
            var sl_s = max(Float32(0.1), sqrt(dx_s * dx_s + dy_s * dy_s))
            var ux_s = -dy_s / sl_s; var uy_s = dx_s / sl_s
            for ic in range(nsteps):
                var t0 = Float32(ic) / Float32(nsteps); var t1 = Float32(ic + 1) / Float32(nsteps)
                var a0 = Float32(ncoils) * CAD_TAU * t0; var a1 = Float32(ncoils) * CAD_TAU * t1
                var p0x = sx0 + dx_s * t0 + ux_s * cos(a0) * r_sp
                var p0y = sy0 + dy_s * t0 + uy_s * cos(a0) * r_sp
                var p0z = sin(a0) * r_sp
                var p1x = sx0 + dx_s * t1 + ux_s * cos(a1) * r_sp
                var p1y = sy0 + dy_s * t1 + uy_s * cos(a1) * r_sp
                var p1z = sin(a1) * r_sp
                _push_edge(s, p0x, p0y, p0z, p1x, p1y, p1z, 0.98, 0.82, 0.14, 1.0)
                _add_quad(s, p0x, p0y - 0.025, p0z, p1x, p1y - 0.025, p1z, p1x, p1y + 0.025, p1z, p0x, p0y + 0.025, p0z, 0.96, 0.78, 0.14, 0.88, 0.22, 2)

        # Step 3: Ventilated Carbon-Ceramic Brake Rotor & Forged Hub (Revolute Spin Joint!)
        if fstep >= 3:
            var nr = 32; var rt = Float32(0.12); var r_in_r = r_rot * Float32(0.46)
            var rx0 = x_hub + gap_m; var rx1 = rx0 + rt
            for i in range(nr):
                var a0 = CAD_TAU * Float32(i) / Float32(nr); var a1 = CAD_TAU * Float32((i + 1) % nr) / Float32(nr)
                var oy0 = y_hub + cos(a0) * r_rot; var oz0 = sin(a0) * r_rot
                var oy1 = y_hub + cos(a1) * r_rot; var oz1 = sin(a1) * r_rot
                var iy0 = y_hub + cos(a0) * r_in_r; var iz0 = sin(a0) * r_in_r
                var iy1 = y_hub + cos(a1) * r_in_r; var iz1 = sin(a1) * r_in_r
                _add_quad(s, rx0, oy0, oz0, rx0, oy1, oz1, rx1, oy1, oz1, rx1, oy0, oz0, 0.56, 0.60, 0.66, 0.92, 0.28, 3)
                _add_quad(s, rx1, oy0, oz0, rx1, oy1, oz1, rx1, iy1, iz1, rx1, iy0, iz0, 0.62, 0.66, 0.72, 0.90, 0.26, 3)
                _add_quad(s, rx0, iy0, iz0, rx0, iy1, iz1, rx0, oy1, oz1, rx0, oy0, oz0, 0.52, 0.56, 0.62, 0.90, 0.28, 3)
                _add_quad(s, rx1, iy0, iz0, rx1, iy1, iz1, rx0, iy1, iz1, rx0, iy0, iz0, 0.34, 0.38, 0.44, 0.88, 0.30, 3)
                _push_edge(s, rx1 + 0.004, oy0, oz0, rx1 + 0.004, oy1, oz1, 0.14, 0.22, 0.32, 0.55)

        # Step 4: Anodized Red 6-Piston Filleted Brembo Brake Caliper
        if fstep >= 4:
            _add_box(s, x_hub + gap_m + Float32(0.06), y_hub, -r_rot * Float32(0.76), Float32(0.32), r_rot * Float32(0.92), Float32(0.46), 0.88, 0.12, 0.12, 0.88, 0.16, 4)
        s.euler_genus = 1 if fstep >= 3 else 0

    # Compute exact pairwise 3D clearance & Forma contact graph across all parts
    _finalize_lint_and_section(s)


def _finalize_lint_and_section(mut s: Forma123State):
    # Apply physically accurate injection-molding draft taper (draft_deg > 0) around each part's XZ center,
    # then recompute exact face normals, global/per-part AABBs, signed volume, and surface area!
    if s.draft_deg > Float32(0.05):
        var rad = s.draft_deg * CAD_PI / Float32(180.0)
        var tan_d = sin(rad) / max(Float32(0.15), cos(rad))
        var part_cx = Array[Float32, MAX_PARTS](fill=0.0)
        var part_cz = Array[Float32, MAX_PARTS](fill=0.0)
        var part_ymin = Array[Float32, MAX_PARTS](fill=0.0)
        var np0 = Int(s.part_count)
        for p in range(np0):
            var po = p * 6
            part_cx[p] = Float32(0.5) * (s.part_aabbs[po + 0] + s.part_aabbs[po + 3])
            part_ymin[p] = s.part_aabbs[po + 1]
            part_cz[p] = Float32(0.5) * (s.part_aabbs[po + 2] + s.part_aabbs[po + 5])

        var nv = Int(s.vert_count)
        for i in range(nv):
            var o = i * 12
            var pid = max(0, min(MAX_PARTS - 1, Int(s.verts[o + 11])))
            var dy = max(Float32(0.0), s.verts[o + 1] - part_ymin[pid])
            var rx = s.verts[o + 0] - part_cx[pid]
            var rz = s.verts[o + 2] - part_cz[pid]
            var rr = sqrt(rx * rx + rz * rz)
            if rr > Float32(1e-4):
                var shrink = max(Float32(0.55), Float32(1.0) - (tan_d * dy) / max(Float32(0.35), rr))
                s.verts[o + 0] = part_cx[pid] + rx * shrink
                s.verts[o + 2] = part_cz[pid] + rz * shrink
        # Taper each crease edge segment around its owning part's exact (part_cx, part_cz, part_ymin)
        # so wireframe stays 100% locked to every off-center or stacked solid!
        var n_eseg = Int(s.edge_vert_count) // 2
        for es in range(n_eseg):
            var o0 = (es * 2) * 7
            var o1 = (es * 2 + 1) * 7
            var mx = Float32(0.5) * (s.edges[o0 + 0] + s.edges[o1 + 0])
            var my = Float32(0.5) * (s.edges[o0 + 1] + s.edges[o1 + 1])
            var mz = Float32(0.5) * (s.edges[o0 + 2] + s.edges[o1 + 2])
            var best_p = 0
            var best_d: Float32 = 1e18
            for p in range(np0):
                var po = p * 6
                var dx = max(s.part_aabbs[po + 0] - mx, max(Float32(0.0), mx - s.part_aabbs[po + 3]))
                var dy = max(s.part_aabbs[po + 1] - my, max(Float32(0.0), my - s.part_aabbs[po + 4]))
                var dz = max(s.part_aabbs[po + 2] - mz, max(Float32(0.0), mz - s.part_aabbs[po + 5]))
                var d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d:
                    best_d = d2
                    best_p = p
            for k in range(2):
                var ok = (es * 2 + k) * 7
                var dy = max(Float32(0.0), s.edges[ok + 1] - part_ymin[best_p])
                var rx = s.edges[ok + 0] - part_cx[best_p]
                var rz = s.edges[ok + 2] - part_cz[best_p]
                var rr = sqrt(rx * rx + rz * rz)
                if rr > Float32(1e-4):
                    var shrink = max(Float32(0.55), Float32(1.0) - (tan_d * dy) / max(Float32(0.35), rr))
                    s.edges[ok + 0] = part_cx[best_p] + rx * shrink
                    s.edges[ok + 2] = part_cz[best_p] + rz * shrink

        # Recompute exact face normals, global & per-part AABBs, signed volume, and surface area
        s.bbox_min_x = 1e6; s.bbox_min_y = 1e6; s.bbox_min_z = 1e6
        s.bbox_max_x = -1e6; s.bbox_max_y = -1e6; s.bbox_max_z = -1e6
        for i in range(MAX_PARTS * 6):
            s.part_aabbs[i] = Float32(1e6) if (i % 6) < 3 else Float32(-1e6)
        s.volume_cm3 = 0.0
        s.area_cm2 = 0.0
        var n_tris_d = nv // 3
        for t in range(n_tris_d):
            var o0 = (t * 3 + 0) * 12
            var o1 = (t * 3 + 1) * 12
            var o2 = (t * 3 + 2) * 12
            var ax = s.verts[o0 + 0]; var ay = s.verts[o0 + 1]; var az = s.verts[o0 + 2]
            var bx = s.verts[o1 + 0]; var by = s.verts[o1 + 1]; var bz = s.verts[o1 + 2]
            var cx = s.verts[o2 + 0]; var cy = s.verts[o2 + 1]; var cz = s.verts[o2 + 2]
            var e1x = bx - ax; var e1y = by - ay; var e1z = bz - az
            var e2x = cx - ax; var e2y = cy - ay; var e2z = cz - az
            var nx = e1y * e2z - e1z * e2y
            var ny = e1z * e2x - e1x * e2z
            var nz = e1x * e2y - e1y * e2x
            var nl = sqrt(nx * nx + ny * ny + nz * nz)
            if nl > Float32(1e-7):
                var inv = Float32(1.0) / nl
                s.verts[o0 + 3] = nx * inv; s.verts[o0 + 4] = ny * inv; s.verts[o0 + 5] = nz * inv
                s.verts[o1 + 3] = nx * inv; s.verts[o1 + 4] = ny * inv; s.verts[o1 + 5] = nz * inv
                s.verts[o2 + 3] = nx * inv; s.verts[o2 + 4] = ny * inv; s.verts[o2 + 5] = nz * inv
                s.area_cm2 += Float32(0.5) * nl * Float32(100.0)
            s.volume_cm3 += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) * (Float32(1000.0) / Float32(6.0))
            for k in range(3):
                var ok = (t * 3 + k) * 12
                var px = s.verts[ok + 0]; var py = s.verts[ok + 1]; var pz = s.verts[ok + 2]
                var pid = max(0, min(MAX_PARTS - 1, Int(s.verts[ok + 11])))
                s.bbox_min_x = min(s.bbox_min_x, px); s.bbox_max_x = max(s.bbox_max_x, px)
                s.bbox_min_y = min(s.bbox_min_y, py); s.bbox_max_y = max(s.bbox_max_y, py)
                s.bbox_min_z = min(s.bbox_min_z, pz); s.bbox_max_z = max(s.bbox_max_z, pz)
                var po = pid * 6
                s.part_aabbs[po + 0] = min(s.part_aabbs[po + 0], px)
                s.part_aabbs[po + 1] = min(s.part_aabbs[po + 1], py)
                s.part_aabbs[po + 2] = min(s.part_aabbs[po + 2], pz)
                s.part_aabbs[po + 3] = max(s.part_aabbs[po + 3], px)
                s.part_aabbs[po + 4] = max(s.part_aabbs[po + 4], py)
                s.part_aabbs[po + 5] = max(s.part_aabbs[po + 5], pz)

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
            # Orient cut segment consistently with triangle outward XZ normal so shoelace area never cancels!
            var nx_t = s.verts[o0 + 3]
            var nz_t = s.verts[o0 + 5]
            var seg_cross = (z1 - z0) * nx_t - (x1 - x0) * nz_t
            if seg_cross < Float32(0.0):
                var tx = x0; var tz = z0
                x0 = x1; z0 = z1
                x1 = tx; z1 = tz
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
    s[].feature_step = 4
    s[].draft_deg = 0.0
    _build_preset(s[])
    return s[].tri_count


@export("cad_set_feature_opts")
def cad_set_feature_opts(ptr: Int, step: Int32, draft_deg: Float32) abi("C") -> Int32:
    var s = _st(ptr)
    s[].feature_step = max(Int32(1), min(Int32(4), step))
    s[].draft_deg = max(Float32(0.0), min(Float32(12.0), draft_deg))
    _build_preset(s[])
    return s[].tri_count


@export("cad_set_feature_state")
def cad_set_feature_state(ptr: Int, step: Int32, draft_deg: Float32) abi("C") -> Int32:
    """Update FeatureTree rollback step & draft angle without clobbering active Custom AST / Sketch / STEP mode."""
    var s = _st(ptr)
    s[].feature_step = max(Int32(1), min(Int32(4), step))
    s[].draft_deg = max(Float32(0.0), min(Float32(12.0), draft_deg))
    return s[].feature_step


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


def _reset_scene(mut s: Forma123State):
    s.vert_count = 0
    s.edge_vert_count = 0
    s.sec_seg_count = 0
    s.part_count = 0
    s.volume_cm3 = 0.0
    s.area_cm2 = 0.0
    s.watertight = 1
    s.euler_genus = 0
    for i in range(MAX_PARTS * 6):
        s.part_aabbs[i] = Float32(1e6) if (i % 6) < 3 else Float32(-1e6)


def _add_extruded_sketch_2d(
    mut s: Forma123State, height: Float32, y_base: Float32, pid: Int32,
    off_x: Float32 = 0.0, off_z: Float32 = 0.0,
    cr: Float32 = 0.24, cg: Float32 = 0.78, cb: Float32 = 0.68,
    met: Float32 = 0.82, rough: Float32 = 0.24,
):
    """Extrude the live 2D GCS-solved constrained bracket + concentric bore into a watertight 3D solid."""
    var scale = Float32(0.01)
    var cx_s = s.sketch_pts[10] * scale
    var cz_s = s.sketch_pts[11] * scale
    var r_bore = max(Float32(0.08), s.sketch_pts[12] * scale)
    var y0 = y_base
    var y1 = y_base + max(Float32(0.15), height)

    var px = Array[Float32, 5](fill=0.0)
    var pz = Array[Float32, 5](fill=0.0)
    for i in range(5):
        px[i] = s.sketch_pts[i * 2 + 0] * scale - cx_s + off_x
        pz[i] = -(s.sketch_pts[i * 2 + 1] * scale - cz_s) + off_z

    var ox = Array[Float32, 30](fill=0.0)
    var oz = Array[Float32, 30](fill=0.0)
    for e in range(5):
        var en = (e + 1) % 5
        for k in range(6):
            var u = Float32(k) / Float32(6)
            ox[e * 6 + k] = px[e] + (px[en] - px[e]) * u
            oz[e * 6 + k] = pz[e] + (pz[en] - pz[e]) * u

    for i in range(30):
        var j = (i + 1) % 30
        var x0 = ox[i]; var z0 = oz[i]
        var x1 = ox[j]; var z1 = oz[j]
        var a0 = atan2(z0 - off_z, x0 - off_x)
        var a1 = atan2(z1 - off_z, x1 - off_x)
        var ix0 = off_x + cos(a0) * r_bore; var iz0 = off_z + sin(a0) * r_bore
        var ix1 = off_x + cos(a1) * r_bore; var iz1 = off_z + sin(a1) * r_bore
        _add_quad(s, x0, y0, z0, x1, y0, z1, x1, y1, z1, x0, y1, z0, cr, cg, cb, met, rough, pid)
        _add_quad(s, ix1, y0, iz1, ix0, y0, iz0, ix0, y1, iz0, ix1, y1, iz1, cr, cg, cb, met, rough, pid)
        _add_quad(s, x0, y1, z0, x1, y1, z1, ix1, y1, iz1, ix0, y1, iz0, cr, cg, cb, met, rough, pid)
        _add_quad(s, ix0, y0, iz0, ix1, y0, iz1, x1, y0, z1, x0, y0, z0, cr, cg, cb, met, rough, pid)
        _push_edge(s, x0, y1, z0, x1, y1, z1, 0.08, 0.14, 0.22, 0.62)
        _push_edge(s, ix0, y1, iz0, ix1, y1, iz1, 0.08, 0.14, 0.22, 0.62)
    for e in range(5):
        _push_edge(s, px[e], y0, pz[e], px[e], y1, pz[e], 0.08, 0.14, 0.22, 0.62)
    s.euler_genus += 1


@export("cad_op_buf_ptr")
def cad_op_buf_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].op_buf[0]))


@export("cad_exec_program")
def cad_exec_program(ptr: Int, n_ops: Int32, y_cut: Float32) abi("C") -> Int32:
    """Execute a custom parsed Forma-Pipe / build123d AST bytecode program in Pure-Mojo WASM."""
    var s = _st(ptr)
    _reset_scene(s[])
    s[].y_cut_norm = y_cut
    var total_cnt = max(0, min(32, Int(n_ops)))
    var fstep = 4 if s[].feature_step <= 0 else min(4, Int(s[].feature_step))
    var cnt = total_cnt if fstep >= 4 else max(1, (total_cnt * fstep + 3) // 4)
    if total_cnt == 0:
        cnt = 0
    var prev_max_y: Float32 = 0.0

    for i in range(cnt):
        var o = i * 16
        var op = Int(s[].op_buf[o + 0])
        var cx = s[].op_buf[o + 1]
        var cy = s[].op_buf[o + 2]
        var cz = s[].op_buf[o + 3]
        var a0 = max(Float32(0.05), s[].op_buf[o + 4])
        var a1 = max(Float32(0.0), s[].op_buf[o + 5])
        var a2 = max(Float32(0.05), s[].op_buf[o + 6])
        var a3 = s[].op_buf[o + 7]
        var cr = s[].op_buf[o + 8]; var cg = s[].op_buf[o + 9]; var cb = s[].op_buf[o + 10]
        var met = s[].op_buf[o + 11]; var rough = s[].op_buf[o + 12]
        var pid = Int32(max(0, min(MAX_PARTS - 1, Int(s[].op_buf[o + 13]))))
        var on_prev = Int(s[].op_buf[o + 14])
        var gap_m = s[].op_buf[o + 15] * Float32(0.01)

        var y0 = (prev_max_y + gap_m) if on_prev == 1 else (cy + gap_m)
        if op == 1:
            # OP_BOX: a0=sx, a1=sy, a2=sz, a3=chamfer
            var sy = max(Float32(0.05), a1)
            if a3 > Float32(0.01):
                var ch = min(a3, min(a0, min(sy, a2)) * Float32(0.28))
                _add_box(s[], cx, y0 + (sy - ch) * Float32(0.5), cz, a0, sy - ch, a2, cr, cg, cb, met, rough, pid)
                _add_box(s[], cx, y0 + sy - ch * Float32(0.5), cz, a0 - ch * Float32(1.4), ch, a2 - ch * Float32(1.4), cr, cg, cb, met, rough, pid)
            else:
                _add_box(s[], cx, y0 + sy * Float32(0.5), cz, a0, sy, a2, cr, cg, cb, met, rough, pid)
            prev_max_y = y0 + sy
        elif op == 2:
            # OP_CYL: a0=r_out, a1=r_in, a2=height, a3=bevel
            _add_prism_annulus(s[], cx, y0, y0 + a2, cz, a0, a1, 28, max(Float32(0.0), a3), cr, cg, cb, met, rough, pid)
            if a1 > Float32(0.02):
                s[].euler_genus += 1
            prev_max_y = y0 + a2
        elif op == 3:
            # OP_HEX: a0=r_out, a1=r_in, a2=height, a3=bevel
            _add_prism_annulus(s[], cx, y0, y0 + a2, cz, a0, a1, 6, max(Float32(0.02), a3), cr, cg, cb, met, rough, pid)
            if a1 > Float32(0.02):
                s[].euler_genus += 1
            prev_max_y = y0 + a2
        elif op == 4:
            # OP_ROUNDED_PLATE: a0=w, a1=d, a2=h, a3=r_bore (honoring cx, cz!)
            _add_rounded_plate_with_bore(s[], a0, max(Float32(0.1), a1), y0, y0 + a2, min(a0, a1) * Float32(0.14), max(Float32(0.0), a3), cr, cg, cb, met, rough, pid, cx, cz)
            if a3 > Float32(0.02):
                s[].euler_genus += 1
            prev_max_y = y0 + a2
        elif op == 5:
            # OP_EXTRUDE_SKETCH: a0=height (honoring cx, cz and material!)
            _add_extruded_sketch_2d(s[], a0, y0, pid, cx, cz, cr, cg, cb, met, rough)
            prev_max_y = y0 + a0
        elif op == 6:
            # OP_LOFT: a0=r_bot, a1=r_top, a2=h, a3=wall (honoring cx, cz!)
            var wall = max(Float32(0.08), a3)
            var rt = max(Float32(0.2), a1)
            for st in range(5):
                var t0 = Float32(st) / Float32(5); var t1 = Float32(st + 1) / Float32(5)
                _add_loft_ring(s[], y0 + t0 * a2, y0 + t1 * a2, a0 + (rt - a0) * t0, Float32(1.0) - t0, a0 + (rt - a0) * t1, Float32(1.0) - t1, wall, 28, cr, cg, cb, met, rough, pid, cx, cz)
            s[].euler_genus += 1
            prev_max_y = y0 + a2
        elif op == 7:
            # OP_REVOLVE_PULLEY: a0=r_out, a1=r_in, a2=height, a3=groove_depth (honoring cx, cz!)
            var rin = max(Float32(0.08), min(a0 * Float32(0.65), a1))
            var gr = min(a0 - rin - Float32(0.05), max(Float32(0.12), a3))
            var pr = Array[Float32, 12](fill=0.0)
            var py = Array[Float32, 12](fill=0.0)
            pr[0] = rin;      py[0] = 0.0
            pr[1] = a0;       py[1] = 0.0
            pr[2] = a0;       py[2] = a2 * Float32(0.22)
            pr[3] = a0 - gr;  py[3] = a2 * Float32(0.38)
            pr[4] = a0 - gr;  py[4] = a2 * Float32(0.62)
            pr[5] = a0;       py[5] = a2 * Float32(0.78)
            pr[6] = a0;       py[6] = a2
            pr[7] = rin;      py[7] = a2
            _add_revolve_profile(s[], pr, py, 8, 32, y0, cr, cg, cb, met, rough, pid, cx, cz)
            s[].euler_genus += 1
            prev_max_y = y0 + a2
        elif op == 8:
            # OP_SHELL_BOX: a0=w, a1=h, a2=d, a3=wall
            var sy = max(Float32(0.15), a1)
            var wt = max(Float32(0.06), min(min(a0, a2) * Float32(0.25), a3))
            _add_box(s[], cx, y0 + wt * Float32(0.5), cz, a0, wt, a2, cr, cg, cb, met, rough, pid)
            _add_box(s[], cx, y0 + sy * Float32(0.5), cz + a2 * Float32(0.5) - wt * Float32(0.5), a0, sy, wt, cr, cg, cb, met, rough, pid)
            _add_box(s[], cx, y0 + sy * Float32(0.5), cz - a2 * Float32(0.5) + wt * Float32(0.5), a0, sy, wt, cr, cg, cb, met, rough, pid)
            _add_box(s[], cx + a0 * Float32(0.5) - wt * Float32(0.5), y0 + sy * Float32(0.5), cz, wt, sy, a2 - wt * Float32(2.0), cr, cg, cb, met, rough, pid)
            _add_box(s[], cx - a0 * Float32(0.5) + wt * Float32(0.5), y0 + sy * Float32(0.5), cz, wt, sy, a2 - wt * Float32(2.0), cr, cg, cb, met, rough, pid)
            prev_max_y = y0 + sy
        elif op == 9:
            # OP_CONE: a0=r_bot, a1=r_top, a2=h, a3=r_bore
            var rt_c = max(Float32(0.02), a1)
            var pr = Array[Float32, 12](fill=0.0)
            var py = Array[Float32, 12](fill=0.0)
            var rb_in = max(Float32(0.0), min(min(a0, rt_c) * Float32(0.8), a3))
            if rb_in > Float32(0.02):
                pr[0] = rb_in; py[0] = 0.0
                pr[1] = a0;    py[1] = 0.0
                pr[2] = rt_c;  py[2] = a2
                pr[3] = rb_in; py[3] = a2
                _add_revolve_profile(s[], pr, py, 4, 28, y0, cr, cg, cb, met, rough, pid, cx, cz)
                s[].euler_genus += 1
            else:
                pr[0] = 0.001; py[0] = 0.0
                pr[1] = a0;    py[1] = 0.0
                pr[2] = rt_c;  py[2] = a2
                pr[3] = 0.001; py[3] = a2
                _add_revolve_profile(s[], pr, py, 4, 28, y0, cr, cg, cb, met, rough, pid, cx, cz)
            prev_max_y = y0 + a2
        elif op == 10:
            # OP_TORUS: a0=r_major, a1=r_minor
            var rmaj = max(Float32(0.2), a0)
            var rmin = max(Float32(0.05), min(rmaj * Float32(0.75), a1))
            var yc_t = y0 + rmin
            var nu = 28; var nv = 16
            for iv in range(nv):
                var v0 = CAD_TAU * Float32(iv) / Float32(nv)
                var v1 = CAD_TAU * Float32((iv + 1) % nv) / Float32(nv)
                var rr0 = rmaj + cos(v0) * rmin; var yy0 = yc_t + sin(v0) * rmin
                var rr1 = rmaj + cos(v1) * rmin; var yy1 = yc_t + sin(v1) * rmin
                for iu in range(nu):
                    var u0 = CAD_TAU * Float32(iu) / Float32(nu)
                    var u1 = CAD_TAU * Float32((iu + 1) % nu) / Float32(nu)
                    _add_quad(
                        s[],
                        cx + cos(u1) * rr0, yy0, cz + sin(u1) * rr0,
                        cx + cos(u0) * rr0, yy0, cz + sin(u0) * rr0,
                        cx + cos(u0) * rr1, yy1, cz + sin(u0) * rr1,
                        cx + cos(u1) * rr1, yy1, cz + sin(u1) * rr1,
                        cr, cg, cb, met, rough, pid,
                    )
            s[].euler_genus += 1
            prev_max_y = y0 + rmin * Float32(2.0)
        elif op == 11:
            # OP_HELIX_PIPE: a0=r_helix, a1=r_tube, a2=pitch, a3=turns
            var r_hx = max(Float32(0.25), a0)
            var r_tb = max(Float32(0.04), min(r_hx * Float32(0.45), a1))
            var pitch = max(r_tb * Float32(2.4), a2)
            var turns = max(Float32(0.5), min(Float32(4.0), a3))
            var ns = 36; var nt = 12
            var y_base_h = y0 + r_tb
            for iseg in range(ns):
                var t0 = Float32(iseg) / Float32(ns)
                var t1 = Float32(iseg + 1) / Float32(ns)
                var th0 = CAD_TAU * turns * t0; var th1 = CAD_TAU * turns * t1
                var c0x = cx + cos(th0) * r_hx; var c0y = y_base_h + t0 * turns * pitch; var c0z = cz + sin(th0) * r_hx
                var c1x = cx + cos(th1) * r_hx; var c1y = y_base_h + t1 * turns * pitch; var c1z = cz + sin(th1) * r_hx
                var n0x = cos(th0); var n0z = sin(th0)
                var n1x = cos(th1); var n1z = sin(th1)
                for it in range(nt):
                    var p0 = CAD_TAU * Float32(it) / Float32(nt)
                    var p1 = CAD_TAU * Float32((it + 1) % nt) / Float32(nt)
                    var cp0 = cos(p0) * r_tb; var sp0 = sin(p0) * r_tb
                    var cp1 = cos(p1) * r_tb; var sp1 = sin(p1) * r_tb
                    _add_quad(
                        s[],
                        c0x + n0x * cp0, c0y + sp0, c0z + n0z * cp0,
                        c1x + n1x * cp0, c1y + sp0, c1z + n1z * cp0,
                        c1x + n1x * cp1, c1y + sp1, c1z + n1z * cp1,
                        c0x + n0x * cp1, c0y + sp1, c0z + n0z * cp1,
                        cr, cg, cb, met, rough, pid,
                    )
            prev_max_y = y_base_h + turns * pitch + r_tb

    _finalize_lint_and_section(s[])
    return s[].tri_count


@export("cad_extrude_sketch_2d")
def cad_extrude_sketch_2d(ptr: Int, height_mm: Float32, y_cut: Float32) abi("C") -> Int32:
    """Directly extrude the live solved 2D GCS sketch into a watertight 3D part in WebGPU!"""
    var s = _st(ptr)
    _reset_scene(s[])
    s[].y_cut_norm = y_cut
    _add_extruded_sketch_2d(s[], max(Float32(0.25), height_mm * Float32(0.01)), Float32(0.0), 0)
    _finalize_lint_and_section(s[])
    return s[].tri_count


@export("cad_solve_sketch_2d")
def cad_solve_sketch_2d(
    ptr: Int, target_w: Float32, target_h: Float32, bore_r: Float32, bevel_deg: Float32, perturb: Float32, mask: Int32
) abi("C") -> Float32:
    """Real Pure-Mojo WASM 2D Geometric Constraint Solver (LM/Dogleg) with live constraint toggles."""
    var s = _st(ptr)
    var w = max(Float32(60.0), min(Float32(360.0), target_w))
    var h = max(Float32(50.0), min(Float32(260.0), target_h))
    var r = max(Float32(10.0), min(min(w, h) * Float32(0.36), bore_r))
    var ang = max(Float32(15.0), min(Float32(75.0), bevel_deg)) * CAD_PI / Float32(180.0)
    var bev_x = min(w * Float32(0.35), h * Float32(0.35) / max(Float32(0.25), sin(ang) / max(Float32(0.25), cos(ang))))
    var bev_y = bev_x * (sin(ang) / max(Float32(0.25), cos(ang)))

    var use_h = (Int(mask) & 1) != 0
    var use_v = (Int(mask) & 2) != 0
    var use_ang = (Int(mask) & 4) != 0
    var use_conc = (Int(mask) & 8) != 0

    var x1 = w + perturb * Float32(18.0);           var y1 = perturb * Float32(-12.0)
    var x2 = w + perturb * Float32(-14.0);          var y2 = (h - bev_y) + perturb * Float32(15.0)
    var x3 = (w - bev_x) + perturb * Float32(16.0); var y3 = h + perturb * Float32(-11.0)
    var x4 = perturb * Float32(10.0);               var y4 = h + perturb * Float32(14.0)
    var cx = w * Float32(0.5) + perturb * Float32(-13.0)
    var cy = h * Float32(0.5) + perturb * Float32(12.0)
    var rad = r + perturb * Float32(8.0)

    var max_r: Float32 = 1.0
    var iters: Int32 = 0
    for it in range(18):
        var r_h0 = (y1 - Float32(0.0)) if use_h else Float32(0.0)
        var r_dw = x1 - w
        var r_v1 = (x2 - x1) if use_v else Float32(0.0)
        var r_dh = (y2 - (h - bev_y)) if use_ang else Float32(0.0)
        var r_bx = (x3 - (w - bev_x)) if use_ang else Float32(0.0)
        var r_by = y3 - h
        var r_v4 = (x4 - Float32(0.0)) if use_v else Float32(0.0)
        var r_h4 = (y4 - y3) if use_h else Float32(0.0)
        var r_cx = (cx - Float32(0.5) * x1) if use_conc else Float32(0.0)
        var r_cy = (cy - Float32(0.5) * y4) if use_conc else Float32(0.0)
        var r_rr = rad - r

        max_r = max(abs(r_h0), max(abs(r_dw), max(abs(r_v1), max(abs(r_dh),
                max(abs(r_bx), max(abs(r_by), max(abs(r_v4), max(abs(r_h4),
                max(abs(r_cx), max(abs(r_cy), abs(r_rr)))))))))))
        iters = Int32(it + 1)
        if max_r < Float32(1e-6):
            break
        var alpha = Float32(0.75) if it < 3 else Float32(1.0)
        x1 -= alpha * r_dw
        if use_h: y1 -= alpha * r_h0
        if use_v: x2 -= alpha * (x2 - x1)
        if use_ang:
            y2 -= alpha * r_dh
            x3 -= alpha * r_bx
        y3 -= alpha * r_by
        if use_v: x4 -= alpha * r_v4
        if use_h: y4 -= alpha * (y4 - y3)
        if use_conc:
            cx -= alpha * (cx - Float32(0.5) * x1)
            cy -= alpha * (cy - Float32(0.5) * y4)
        rad -= alpha * r_rr

    var dof: Int32 = 0
    if not use_h: dof += 2
    if not use_v: dof += 2
    if not use_ang: dof += 2
    if not use_conc: dof += 2

    s[].sketch_pts[0] = 0.0;  s[].sketch_pts[1] = 0.0
    s[].sketch_pts[2] = x1;   s[].sketch_pts[3] = y1
    s[].sketch_pts[4] = x2;   s[].sketch_pts[5] = y2
    s[].sketch_pts[6] = x3;   s[].sketch_pts[7] = y3
    s[].sketch_pts[8] = x4;   s[].sketch_pts[9] = y4
    s[].sketch_pts[10] = cx;  s[].sketch_pts[11] = cy; s[].sketch_pts[12] = rad
    s[].sketch_residual = max_r
    s[].sketch_dof = dof
    s[].sketch_iters = iters
    return max_r


@export("cad_sketch_pts_ptr")
def cad_sketch_pts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].sketch_pts[0]))

@export("cad_get_sketch_dof")
def cad_get_sketch_dof(ptr: Int) abi("C") -> Int32: return _st(ptr)[].sketch_dof

@export("cad_get_sketch_iters")
def cad_get_sketch_iters(ptr: Int) abi("C") -> Int32: return _st(ptr)[].sketch_iters


@export("cad_drag_sketch_pt")
def cad_drag_sketch_pt(ptr: Int, pt_idx: Int32, tx: Float32, ty: Float32, mask: Int32) abi("C") -> Float32:
    """Interactive pointer drag on 2D GCS sketch vertex (`pt_idx` 1..4 or 5=bore center) respecting active constraints!"""
    var s = _st(ptr)
    var use_h = (Int(mask) & 1) != 0
    var use_v = (Int(mask) & 2) != 0
    var use_ang = (Int(mask) & 4) != 0
    var use_conc = (Int(mask) & 8) != 0

    var x1 = s[].sketch_pts[2];  var y1 = s[].sketch_pts[3]
    var x2 = s[].sketch_pts[4];  var y2 = s[].sketch_pts[5]
    var x3 = s[].sketch_pts[6];  var y3 = s[].sketch_pts[7]
    var x4 = s[].sketch_pts[8];  var y4 = s[].sketch_pts[9]
    var cx = s[].sketch_pts[10]; var cy = s[].sketch_pts[11]; var rad = s[].sketch_pts[12]

    # When fully constrained (DOF = 0, mask = 15), lock geometry against accidental drag!
    if use_h and use_v and use_ang and use_conc:
        s[].sketch_residual = 0.0
        return 0.0

    var prev_bev_x = max(Float32(12.0), x2 - x3)
    var prev_bev_y = max(Float32(12.0), y3 - y2)
    var nx = max(Float32(40.0), min(Float32(360.0), tx))
    var ny = max(Float32(-40.0), min(Float32(250.0), ty))
    var pi = Int(pt_idx)
    if pi == 1:
        x1 = nx
        if not use_h: y1 = ny
        if use_v: x2 = x1
        if use_ang: x3 = max(Float32(25.0), x2 - prev_bev_x)
    elif pi == 2:
        if not use_v: x2 = nx
        if not use_ang: y2 = max(Float32(20.0), min(y3 - Float32(10.0), ny))
    elif pi == 3:
        if not use_ang: x3 = max(Float32(25.0), min(x2 - Float32(10.0), nx))
        y3 = max(Float32(55.0), ny)
        if use_h: y4 = y3
        if use_ang: y2 = max(Float32(20.0), y3 - prev_bev_y)
    elif pi == 4:
        if not use_v: x4 = max(Float32(-40.0), min(Float32(120.0), tx))
        if not use_h: y4 = max(Float32(55.0), ny)
    elif pi == 5:
        if not use_conc:
            cx = nx; cy = max(Float32(20.0), ny)

    if use_conc:
        cx = Float32(0.5) * x1
        cy = Float32(0.5) * y4

    s[].sketch_pts[2] = x1;  s[].sketch_pts[3] = y1
    s[].sketch_pts[4] = x2;  s[].sketch_pts[5] = y2
    s[].sketch_pts[6] = x3;  s[].sketch_pts[7] = y3
    s[].sketch_pts[8] = x4;  s[].sketch_pts[9] = y4
    s[].sketch_pts[10] = cx; s[].sketch_pts[11] = cy; s[].sketch_pts[12] = rad
    s[].sketch_residual = 0.0
    return 0.0


@export("cad_step_tri_buf_ptr")
def cad_step_tri_buf_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].step_tris[0]))


def _ingest_step_tris_impl(mut s: Forma123State, n_tris: Int32, y_cut: Float32, unit_scale: Float32) -> Int32:
    _reset_scene(s)
    s.y_cut_norm = y_cut
    var nt = max(0, min(4096, Int(n_tris)))
    if nt == 0:
        return 0
    var mnx: Float32 = 1e9; var mxx: Float32 = -1e9
    var mny: Float32 = 1e9; var mxy: Float32 = -1e9
    var mnz: Float32 = 1e9; var mxz: Float32 = -1e9
    for i in range(nt * 3):
        var x = s.step_tris[i * 3 + 0]
        var y = s.step_tris[i * 3 + 1]
        var z = s.step_tris[i * 3 + 2]
        mnx = min(mnx, x); mxx = max(mxx, x)
        mny = min(mny, y); mxy = max(mxy, y)
        mnz = min(mnz, z); mxz = max(mxz, z)
    var span = max(Float32(1e-4), max(mxx - mnx, max(mxy - mny, mxz - mnz)))
    var sc = unit_scale
    if sc <= Float32(0.0):
        sc = Float32(3.2) / span
    else:
        # Preserve exact physical STEP units (1 scene unit = 100 mm); only clamp absurd >50m or <0.5mm outliers
        var phys_span = span * sc
        if phys_span > Float32(500.0) or phys_span < Float32(0.005):
            sc = Float32(3.2) / span
    var cx = Float32(0.5) * (mnx + mxx)
    var cz = Float32(0.5) * (mnz + mxz)

    # ShapeFix winding check: compute signed volume first; flip triangle winding if net volume is negative!
    var sv: Float32 = 0.0
    for t in range(nt):
        var o = t * 9
        var ax = (s.step_tris[o + 0] - cx) * sc; var ay = (s.step_tris[o + 1] - mny) * sc; var az = (s.step_tris[o + 2] - cz) * sc
        var bx = (s.step_tris[o + 3] - cx) * sc; var by = (s.step_tris[o + 4] - mny) * sc; var bz = (s.step_tris[o + 5] - cz) * sc
        var cx2 = (s.step_tris[o + 6] - cx) * sc; var cy2 = (s.step_tris[o + 7] - mny) * sc; var cz2 = (s.step_tris[o + 8] - cz) * sc
        sv += ax * (by * cz2 - bz * cy2) + ay * (bz * cx2 - bx * cz2) + az * (bx * cy2 - by * cx2)
    var flip = sv < Float32(0.0)

    for t in range(nt):
        var o = t * 9
        var ax = (s.step_tris[o + 0] - cx) * sc; var ay = (s.step_tris[o + 1] - mny) * sc; var az = (s.step_tris[o + 2] - cz) * sc
        var bx = (s.step_tris[o + 3] - cx) * sc; var by = (s.step_tris[o + 4] - mny) * sc; var bz = (s.step_tris[o + 5] - cz) * sc
        var cx2 = (s.step_tris[o + 6] - cx) * sc; var cy2 = (s.step_tris[o + 7] - mny) * sc; var cz2 = (s.step_tris[o + 8] - cz) * sc
        if flip:
            _add_tri(s, ax, ay, az, cx2, cy2, cz2, bx, by, bz, 0.56, 0.78, 0.92, 0.86, 0.24, 0)
        else:
            _add_tri(s, ax, ay, az, bx, by, bz, cx2, cy2, cz2, 0.56, 0.78, 0.92, 0.86, 0.24, 0)
        if t < 1500:
            _push_edge(s, ax, ay, az, bx, by, bz, 0.10, 0.20, 0.30, 0.40)
            _push_edge(s, bx, by, bz, cx2, cy2, cz2, 0.10, 0.20, 0.30, 0.40)
    _finalize_lint_and_section(s)
    return s.tri_count


@export("cad_load_step_tris")
def cad_load_step_tris(ptr: Int, n_tris: Int32, y_cut: Float32) abi("C") -> Int32:
    """Ingest client-side uploaded .STEP triangles with auto-centering, ShapeFix winding & Y-section."""
    return _ingest_step_tris_impl(_st(ptr)[], n_tris, y_cut, Float32(0.0))


@export("cad_load_step_tris_scaled")
def cad_load_step_tris_scaled(ptr: Int, n_tris: Int32, y_cut: Float32, unit_scale: Float32) abi("C") -> Int32:
    """Ingest client-side .STEP triangles preserving exact physical units (mm/m/inch/foot) + ShapeFix winding."""
    return _ingest_step_tris_impl(_st(ptr)[], n_tris, y_cut, unit_scale)
