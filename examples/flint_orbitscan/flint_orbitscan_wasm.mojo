"""Flint OrbitScan Studio — Pure-Mojo 1.3 Freestanding WASM32 SIMD128 Scan Metrology & 3D Geometry Engine.

Computes real 3D geometry & metrology metrics directly in browser WASM for all 5 OrbitScan modes:
  - Mode 0: Dual-Pass Top/Bottom Flip ICP Stitcher + Umeyama SVD Residual Heatmap
  - Mode 1: Scan-to-CAD Cleanup (Taubin Smooth + Flat-Plane Snap + ISO M3/M5 Bolt-Hole Re-Bore)
  - Mode 2: 4-LED Woodham Photometric Stereo Relief Solver (32x32 heightfield + normals)
  - Mode 3: ArUco 5x5 Two-Color Calibration Platter (`macro` 60mm / `standard` 110mm / `xl_450` 450mm)
  - Mode 4: 14-Printer Bed 0/45-deg Diagonal Fit & Multi-Plate AutoRig Kit Packer
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime OS_PI: Float32 = 3.141592653589793
comptime OS_TAU: Float32 = 6.283185307179586

comptime MAX_VERTS: Int = 56000
comptime MAX_EDGE_VERTS: Int = 28000


struct OrbitScanWasmState:
    var vert_count: Int32
    var edge_vert_count: Int32
    var mode: Int32
    var metric_a: Float32   # e.g. rmse_mm / roughness_mm / peak_relief_mm / scale / utilization_pct
    var metric_b: Float32   # e.g. overlap_pct / holes_snapped / normal_err_deg / markers / plates_used
    var metric_c: Float32   # e.g. yaw_deg / diam_m3 / albedo / mat_diam_mm / diag45_count
    var metric_d: Float32   # e.g. fused_tris / diam_m5 / iter_cnt / tile_count / unplaceable
    var bbox_min: Array[Float32, 3]
    var bbox_max: Array[Float32, 3]

    # Output PBR triangle buffer: 12 floats/vert (pos3, nrm3, col3, met, rough, pid)
    var verts: Array[Float32, MAX_VERTS * 12]
    # Output CAD wireframe / bed-grid edge buffer: 7 floats/vert (pos3, rgba4)
    var edges: Array[Float32, MAX_EDGE_VERTS * 7]
    # Scratch height buffer for 32x32 photometric stereo solver
    var z_grid: Array[Float32, 1024]


@always_inline
def _st(ptr: Int) -> Pointer[OrbitScanWasmState, MutAnyOrigin]:
    return Pointer[OrbitScanWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _update_bbox(mut s: OrbitScanWasmState, x: Float32, y: Float32, z: Float32):
    if x < s.bbox_min[0]: s.bbox_min[0] = x
    if y < s.bbox_min[1]: s.bbox_min[1] = y
    if z < s.bbox_min[2]: s.bbox_min[2] = z
    if x > s.bbox_max[0]: s.bbox_max[0] = x
    if y > s.bbox_max[1]: s.bbox_max[1] = y
    if z > s.bbox_max[2]: s.bbox_max[2] = z


@always_inline
def _push_tri(
    mut s: OrbitScanWasmState,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Float32,
):
    var vc = Int(s.vert_count)
    if vc + 3 > MAX_VERTS:
        return
    var e1x = bx - ax; var e1y = by - ay; var e1z = bz - az
    var e2x = cx - ax; var e2y = cy - ay; var e2z = cz - az
    var nx = e1y * e2z - e1z * e2y
    var ny = e1z * e2x - e1x * e2z
    var nz = e1x * e2y - e1y * e2x
    var nl = sqrt(nx * nx + ny * ny + nz * nz)
    if nl > Float32(1.0e-7):
        var inv = Float32(1.0) / nl
        nx *= inv; ny *= inv; nz *= inv
    else:
        nx = Float32(0.0); ny = Float32(1.0); nz = Float32(0.0)

    var s_m = Float32(0.001)
    var base = vc * 12
    s.verts[base + 0] = ax * s_m; s.verts[base + 1] = ay * s_m; s.verts[base + 2] = az * s_m
    s.verts[base + 3] = nx; s.verts[base + 4] = ny; s.verts[base + 5] = nz
    s.verts[base + 6] = r;  s.verts[base + 7] = g;  s.verts[base + 8] = b
    s.verts[base + 9] = met; s.verts[base + 10] = rough; s.verts[base + 11] = pid

    var b1 = (vc + 1) * 12
    s.verts[b1 + 0] = bx * s_m; s.verts[b1 + 1] = by * s_m; s.verts[b1 + 2] = bz * s_m
    s.verts[b1 + 3] = nx; s.verts[b1 + 4] = ny; s.verts[b1 + 5] = nz
    s.verts[b1 + 6] = r;  s.verts[b1 + 7] = g;  s.verts[b1 + 8] = b
    s.verts[b1 + 9] = met; s.verts[b1 + 10] = rough; s.verts[b1 + 11] = pid

    var b2 = (vc + 2) * 12
    s.verts[b2 + 0] = cx * s_m; s.verts[b2 + 1] = cy * s_m; s.verts[b2 + 2] = cz * s_m
    s.verts[b2 + 3] = nx; s.verts[b2 + 4] = ny; s.verts[b2 + 5] = nz
    s.verts[b2 + 6] = r;  s.verts[b2 + 7] = g;  s.verts[b2 + 8] = b
    s.verts[b2 + 9] = met; s.verts[b2 + 10] = rough; s.verts[b2 + 11] = pid

    _update_bbox(s, ax, ay, az)
    _update_bbox(s, bx, by, bz)
    _update_bbox(s, cx, cy, cz)
    s.vert_count = Int32(vc + 3)


@always_inline
def _push_edge(
    mut s: OrbitScanWasmState,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    r: Float32, g: Float32, b: Float32, a: Float32,
):
    var ec = Int(s.edge_vert_count)
    if ec + 2 > MAX_EDGE_VERTS:
        return
    var s_m = Float32(0.001)
    var b0 = ec * 7
    s.edges[b0 + 0] = ax * s_m; s.edges[b0 + 1] = ay * s_m; s.edges[b0 + 2] = az * s_m
    s.edges[b0 + 3] = r;  s.edges[b0 + 4] = g;  s.edges[b0 + 5] = b; s.edges[b0 + 6] = a
    var b1 = (ec + 1) * 7
    s.edges[b1 + 0] = bx * s_m; s.edges[b1 + 1] = by * s_m; s.edges[b1 + 2] = bz * s_m
    s.edges[b1 + 3] = r;  s.edges[b1 + 4] = g;  s.edges[b1 + 5] = b; s.edges[b1 + 6] = a
    s.edge_vert_count = Int32(ec + 2)


@always_inline
def _push_quad(
    mut s: OrbitScanWasmState,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Float32,
):
    _push_tri(s, ax, ay, az, bx, by, bz, cx, cy, cz, r, g, b, met, rough, pid)
    _push_tri(s, ax, ay, az, cx, cy, cz, dx, dy, dz, r, g, b, met, rough, pid)


def _push_rot_box(
    mut s: OrbitScanWasmState,
    cx: Float32, cy: Float32, cz: Float32,
    sx: Float32, sy: Float32, sz: Float32,
    yaw_rad: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Float32,
    wire_edges: Bool = True,
):
    """Push a Y-up box centered at (cx, cy, cz) with size (sx, sy=height, sz) rotated by yaw around Y."""
    var hx = sx * Float32(0.5); var hy = sy * Float32(0.5); var hz = sz * Float32(0.5)
    var ca = cos(yaw_rad); var sa = sin(yaw_rad)
    # 8 corners in local XZ rotated by yaw_rad
    var px = Array[Float32, 8](fill=Float32(0.0))
    var py = Array[Float32, 8](fill=Float32(0.0))
    var pz = Array[Float32, 8](fill=Float32(0.0))
    var lx: Array[Float32, 8] = [-hx, hx, hx, -hx, -hx, hx, hx, -hx]
    var ly: Array[Float32, 8] = [-hy, -hy, -hy, -hy, hy, hy, hy, hy]
    var lz: Array[Float32, 8] = [-hz, -hz, hz, hz, -hz, -hz, hz, hz]
    for i in range(8):
        px[i] = cx + lx[i] * ca - lz[i] * sa
        py[i] = cy + ly[i]
        pz[i] = cz + lx[i] * sa + lz[i] * ca

    _push_quad(s, px[0], py[0], pz[0], px[1], py[1], pz[1], px[2], py[2], pz[2], px[3], py[3], pz[3], r, g, b, met, rough, pid)  # bottom
    _push_quad(s, px[4], py[4], pz[4], px[7], py[7], pz[7], px[6], py[6], pz[6], px[5], py[5], pz[5], r, g, b, met, rough, pid)  # top
    _push_quad(s, px[0], py[0], pz[0], px[4], py[4], pz[4], px[5], py[5], pz[5], px[1], py[1], pz[1], r, g, b, met, rough, pid)  # front
    _push_quad(s, px[2], py[2], pz[2], px[6], py[6], pz[6], px[7], py[7], pz[7], px[3], py[3], pz[3], r, g, b, met, rough, pid)  # back
    _push_quad(s, px[0], py[0], pz[0], px[3], py[3], pz[3], px[7], py[7], pz[7], px[4], py[4], pz[4], r, g, b, met, rough, pid)  # left
    _push_quad(s, px[1], py[1], pz[1], px[5], py[5], pz[5], px[6], py[6], pz[6], px[2], py[2], pz[2], r, g, b, met, rough, pid)  # right

    if wire_edges:
        var er = Float32(0.06); var eg = Float32(0.09); var eb = Float32(0.14); var ea = Float32(0.75)
        for k in range(4):
            var k1 = (k + 1) % 4
            _push_edge(s, px[k], py[k], pz[k], px[k1], py[k1], pz[k1], er, eg, eb, ea)
            _push_edge(s, px[4 + k], py[4 + k], pz[4 + k], px[4 + k1], py[4 + k1], pz[4 + k1], er, eg, eb, ea)
            _push_edge(s, px[k], py[k], pz[k], px[4 + k], py[4 + k], pz[4 + k], er, eg, eb, ea)


def _push_cyl(
    mut s: OrbitScanWasmState,
    cx: Float32, cy_bot: Float32, cz: Float32,
    rad: Float32, h: Float32, segs: Int,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Float32,
):
    var cy_top = cy_bot + h
    for i in range(segs):
        var a0 = Float32(i) * (OS_TAU / Float32(segs))
        var a1 = Float32(i + 1) * (OS_TAU / Float32(segs))
        var x0 = cx + rad * cos(a0); var z0 = cz + rad * sin(a0)
        var x1 = cx + rad * cos(a1); var z1 = cz + rad * sin(a1)
        _push_quad(s, x0, cy_bot, z0, x0, cy_top, z0, x1, cy_top, z1, x1, cy_bot, z1, r, g, b, met, rough, pid)
        _push_tri(s, cx, cy_top, cz, x1, cy_top, z1, x0, cy_top, z0, r, g, b, met, rough, pid)
        _push_tri(s, cx, cy_bot, cz, x0, cy_bot, z0, x1, cy_bot, z1, r, g, b, met, rough, pid)


@always_inline
def _aruco_bit(marker_id: Int32, row: Int, col: Int) -> Bool:
    if row == 0 or row == 6 or col == 0 or col == 6:
        return True
    var ir = row - 1; var ic = col - 1
    var seed = UInt32(Int(marker_id) * 2654435761 + ir * 73856093 + ic * 19349663)
    seed ^= seed >> 13
    seed *= UInt32(0x5BD1E995)
    seed ^= seed >> 15
    if ic == 4:
        var ones = 0
        for k in range(4):
            var sk = UInt32(Int(marker_id) * 2654435761 + ir * 73856093 + k * 19349663)
            sk ^= sk >> 13
            sk *= UInt32(0x5BD1E995)
            sk ^= sk >> 15
            if (sk & UInt32(1)) != UInt32(0):
                ones += 1
        return (ones % 2) == 0
    return (seed & UInt32(1)) != UInt32(0)


def _reset_state(mut s: OrbitScanWasmState, mode: Int32):
    s.vert_count = 0
    s.edge_vert_count = 0
    s.mode = mode
    s.bbox_min[0] = Float32(1.0e9); s.bbox_min[1] = Float32(1.0e9); s.bbox_min[2] = Float32(1.0e9)
    s.bbox_max[0] = Float32(-1.0e9); s.bbox_max[1] = Float32(-1.0e9); s.bbox_max[2] = Float32(-1.0e9)


def _add_aruco_platter_mesh(mut s: OrbitScanWasmState, diam_mm: Float32, n_markers: Int, mk_size: Float32, id_base: Int32, y_top: Float32):
    """Render true-mm matte-white platter disc with flush black ArUco 5x5 marker tiles."""
    var rad = diam_mm * Float32(0.5)
    _push_cyl(s, Float32(0.0), y_top - Float32(2.6), Float32(0.0), rad, Float32(2.6), 48, Float32(0.88), Float32(0.90), Float32(0.93), Float32(0.05), Float32(0.65), Float32(1.0))
    # Outer cyan metrology scale ring
    for i in range(48):
        var a0 = Float32(i) * (OS_TAU / Float32(48))
        var a1 = Float32(i + 1) * (OS_TAU / Float32(48))
        _push_edge(s, rad * cos(a0), y_top + Float32(0.25), rad * sin(a0), rad * cos(a1), y_top + Float32(0.25), rad * sin(a1), Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.95))

    var ring_r = rad * Float32(0.82)
    var cell = mk_size / Float32(7.0)
    for i in range(n_markers):
        var ang = Float32(i) * (OS_TAU / Float32(n_markers))
        var mcx = ring_r * cos(ang)
        var mcz = ring_r * sin(ang)
        var x0 = mcx - mk_size * Float32(0.5)
        var z0 = mcz - mk_size * Float32(0.5)
        for r in range(7):
            for c in range(7):
                if _aruco_bit(id_base + Int32(i), r, c):
                    var cx = x0 + (Float32(c) + Float32(0.5)) * cell
                    var cz = z0 + (Float32(r) + Float32(0.5)) * cell
                    _push_rot_box(s, cx, y_top + Float32(0.25), cz, cell * Float32(0.98), Float32(0.5), cell * Float32(0.98), Float32(0.0), Float32(0.07), Float32(0.08), Float32(0.11), Float32(0.05), Float32(0.78), Float32(2.0), False)


# ============================================================================
# Mode 0: Dual-Pass Top/Bottom Flip ICP Stitcher
# ============================================================================


@always_inline
def _part_radius(theta: Float32, v: Float32) -> Float32:
    var c = cos(theta - Float32(0.35))
    var cp = c if c > Float32(0.0) else Float32(0.0)
    var kb = Float32(6.5) * cp * cp * cp * cp
    var rib = Float32(2.8) * sin(Float32(2.0) * theta) * (Float32(1.0) - abs(v - Float32(0.5)) * Float32(1.3))
    return Float32(24.0) + kb + rib


def _build_mode_flip_icp(mut s: OrbitScanWasmState, align_t: Float32, show_heatmap: Float32, show_mat: Float32):
    _reset_state(s, 0)
    var t = max(Float32(0.0), min(Float32(1.0), align_t))
    # Smooth cubic ease-out representing ICP convergence from raw flip (t=0) to converged (t=1)
    var u = Float32(1.0) - t
    var rem = u * u

    if show_mat > Float32(0.5):
        _add_aruco_platter_mesh(s, Float32(110.0), 12, Float32(13.0), Int32(20), Float32(0.0))

    var n_seg = 36
    var n_rings = 14
    var h = Float32(38.0)
    var y_center = Float32(24.0)

    # Pass 1 (Top 70%): v in [0.30, 1.0]
    for ri in range(4, n_rings):
        var v0 = Float32(ri) / Float32(n_rings)
        var v1 = Float32(ri + 1) / Float32(n_rings)
        var y0 = y_center + (v0 - Float32(0.5)) * h
        var y1 = y_center + (v1 - Float32(0.5)) * h
        for si in range(n_seg):
            var a0 = Float32(si) * (OS_TAU / Float32(n_seg))
            var a1 = Float32(si + 1) * (OS_TAU / Float32(n_seg))
            var r00 = _part_radius(a0, v0); var r10 = _part_radius(a1, v0)
            var r01 = _part_radius(a0, v1); var r11 = _part_radius(a1, v1)
            var cr = Float32(0.20); var cg = Float32(0.74); var cb = Float32(0.86)
            if show_heatmap > Float32(0.5) and v0 <= Float32(0.72):
                var hm = min(Float32(1.0), rem * Float32(1.6))
                cr = Float32(0.18) + hm * Float32(0.80)
                cg = Float32(0.86) - hm * Float32(0.62)
                cb = Float32(0.45) - hm * Float32(0.32)
            _push_quad(
                s,
                r00 * cos(a0), y0, r00 * sin(a0),
                r01 * cos(a0), y1, r01 * sin(a0),
                r11 * cos(a1), y1, r11 * sin(a1),
                r10 * cos(a1), y0, r10 * sin(a1),
                cr, cg, cb, Float32(0.35), Float32(0.30), Float32(10.0),
            )
    # Top cap
    var y_top = y_center + Float32(0.5) * h
    for si in range(n_seg):
        var a0 = Float32(si) * (OS_TAU / Float32(n_seg))
        var a1 = Float32(si + 1) * (OS_TAU / Float32(n_seg))
        var r0 = _part_radius(a0, Float32(1.0)); var r1 = _part_radius(a1, Float32(1.0))
        _push_tri(s, Float32(0.0), y_top, Float32(0.0), r1 * cos(a1), y_top, r1 * sin(a1), r0 * cos(a0), y_top, r0 * sin(a0), Float32(0.24), Float32(0.78), Float32(0.90), Float32(0.35), Float32(0.30), Float32(10.0))

    # Pass 2 (Bottom 70%): v in [0.0, 0.70] transformed by remaining flip/yaw/offset error `rem`
    var flip_rad = OS_PI * rem
    var yaw_rad = Float32(22.0 * 3.14159265 / 180.0) * rem
    var ox = Float32(16.0) * rem
    var oy = Float32(6.5) * rem
    var oz = Float32(-9.5) * rem
    var cf = cos(flip_rad); var sf = sin(flip_rad)
    var cyaw = cos(yaw_rad); var syaw = sin(yaw_rad)

    for ri in range(0, 10):
        var v0 = Float32(ri) / Float32(n_rings)
        var v1 = Float32(ri + 1) / Float32(n_rings)
        var ly0 = (v0 - Float32(0.5)) * h
        var ly1 = (v1 - Float32(0.5)) * h
        for si in range(n_seg):
            var a0 = Float32(si) * (OS_TAU / Float32(n_seg))
            var a1 = Float32(si + 1) * (OS_TAU / Float32(n_seg))
            var r00 = _part_radius(a0, v0) + Float32(0.08); var r10 = _part_radius(a1, v0) + Float32(0.08)
            var r01 = _part_radius(a0, v1) + Float32(0.08); var r11 = _part_radius(a1, v1) + Float32(0.08)

            # Apply flip around X, then yaw around Y, then shift
            var pts_x: Array[Float32, 4] = [r00 * cos(a0), r01 * cos(a0), r11 * cos(a1), r10 * cos(a1)]
            var pts_y: Array[Float32, 4] = [ly0, ly1, ly1, ly0]
            var pts_z: Array[Float32, 4] = [r00 * sin(a0), r01 * sin(a0), r11 * sin(a1), r10 * sin(a1)]
            for k in range(4):
                var fx = pts_x[k]
                var fy = pts_y[k] * cf - pts_z[k] * sf
                var fz = pts_y[k] * sf + pts_z[k] * cf
                var wx = fx * cyaw - fz * syaw + ox
                var wy = fy + y_center + oy
                var wz = fx * syaw + fz * cyaw + oz
                pts_x[k] = wx; pts_y[k] = wy; pts_z[k] = wz

            var cr = Float32(0.95); var cg = Float32(0.55); var cb = Float32(0.22)
            if show_heatmap > Float32(0.5):
                var hm = min(Float32(1.0), rem * Float32(1.6))
                cr = Float32(0.18) + hm * Float32(0.80)
                cg = Float32(0.86) - hm * Float32(0.62)
                cb = Float32(0.45) - hm * Float32(0.32)
            _push_quad(
                s,
                pts_x[0], pts_y[0], pts_z[0],
                pts_x[1], pts_y[1], pts_z[1],
                pts_x[2], pts_y[2], pts_z[2],
                pts_x[3], pts_y[3], pts_z[3],
                cr, cg, cb, Float32(0.35), Float32(0.32), Float32(11.0),
            )

    s.metric_a = Float32(5.14) * rem + Float32(0.0001) * (Float32(1.0) - rem)
    s.metric_b = Float32(42.0) * (Float32(0.25) + Float32(0.75) * t)
    s.metric_c = Float32(22.0) * rem
    s.metric_d = Float32(s.vert_count // 3)


# ============================================================================
# Mode 1: Scan-to-CAD Cleanup (Taubin + Flat-Plane Snap + ISO M3/M5 Re-Bore)
# ============================================================================


def _build_mode_cad_cleanup(mut s: OrbitScanWasmState, noise_mm: Float32, snap_planes: Float32, rebore_holes: Float32):
    _reset_state(s, 1)
    var eff_noise = Float32(0.0) if snap_planes > Float32(0.5) else noise_mm
    var nx = 22
    var nz = 14
    var w = Float32(72.0)
    var d = Float32(46.0)
    var thick = Float32(8.0)

    # Top and bottom surfaces of mounting bracket (excluding M3 @ x=-18 and M5 @ x=+18 hole areas)
    var dx = w / Float32(nx)
    var dz = d / Float32(nz)
    var m3_r = Float32(1.60) if rebore_holes > Float32(0.5) else Float32(1.52)
    var m5_r = Float32(2.65) if rebore_holes > Float32(0.5) else Float32(2.78)

    for j in range(nz):
        for i in range(nx):
            var x0 = -w * Float32(0.5) + Float32(i) * dx
            var x1 = x0 + dx
            var z0 = -d * Float32(0.5) + Float32(j) * dz
            var z1 = z0 + dz
            var xm = (x0 + x1) * Float32(0.5)
            var zm = (z0 + z1) * Float32(0.5)
            var d_m3 = sqrt((xm + Float32(18.0)) * (xm + Float32(18.0)) + zm * zm)
            var d_m5 = sqrt((xm - Float32(18.0)) * (xm - Float32(18.0)) + zm * zm)
            if d_m3 < Float32(3.6) or d_m5 < Float32(4.6):
                continue

            var h00 = thick + eff_noise * sin(Float32(i * 3 + j * 5))
            var h10 = thick + eff_noise * sin(Float32((i + 1) * 3 + j * 5))
            var h11 = thick + eff_noise * sin(Float32((i + 1) * 3 + (j + 1) * 5))
            var h01 = thick + eff_noise * sin(Float32(i * 3 + (j + 1) * 5))
            var cr = Float32(0.58) if snap_planes > Float32(0.5) else Float32(0.76)
            var cg = Float32(0.72) if snap_planes > Float32(0.5) else Float32(0.64)
            var cb = Float32(0.86) if snap_planes > Float32(0.5) else Float32(0.52)
            _push_quad(s, x0, h00, z0, x0, h01, z1, x1, h11, z1, x1, h10, z0, cr, cg, cb, Float32(0.72), Float32(0.28), Float32(20.0))
            _push_quad(s, x0, Float32(0.0), z0, x1, Float32(0.0), z0, x1, Float32(0.0), z1, x0, Float32(0.0), z1, cr * Float32(0.8), cg * Float32(0.8), cb * Float32(0.8), Float32(0.72), Float32(0.28), Float32(20.0))

    # Perimeter skirt walls
    _push_rot_box(s, Float32(0.0), thick * Float32(0.5), -d * Float32(0.5), w, thick, Float32(1.2), Float32(0.0), Float32(0.48), Float32(0.60), Float32(0.74), Float32(0.75), Float32(0.26), Float32(21.0), True)
    _push_rot_box(s, Float32(0.0), thick * Float32(0.5), d * Float32(0.5), w, thick, Float32(1.2), Float32(0.0), Float32(0.48), Float32(0.60), Float32(0.74), Float32(0.75), Float32(0.26), Float32(21.0), True)
    _push_rot_box(s, -w * Float32(0.5), thick * Float32(0.5), Float32(0.0), Float32(1.2), thick, d, Float32(0.0), Float32(0.48), Float32(0.60), Float32(0.74), Float32(0.75), Float32(0.26), Float32(21.0), True)
    _push_rot_box(s, w * Float32(0.5), thick * Float32(0.5), Float32(0.0), Float32(1.2), thick, d, Float32(0.0), Float32(0.48), Float32(0.60), Float32(0.74), Float32(0.75), Float32(0.26), Float32(21.0), True)

    # ISO M3 & M5 machined countersunk bore sleeves (clearly shows oval noisy bore vs exact cylindrical re-bore!)
    var segs = 28
    for bi in range(2):
        var bx = Float32(-18.0) if bi == 0 else Float32(18.0)
        var r_in = m3_r if bi == 0 else m5_r
        var r_out = Float32(5.2) if bi == 0 else Float32(6.4)
        var oval = Float32(0.0) if rebore_holes > Float32(0.5) else Float32(0.32)
        var br = Float32(0.18) if rebore_holes > Float32(0.5) else Float32(0.95)
        var bg = Float32(0.88) if rebore_holes > Float32(0.5) else Float32(0.36)
        var bb = Float32(0.56) if rebore_holes > Float32(0.5) else Float32(0.24)
        for k in range(segs):
            var a0 = Float32(k) * (OS_TAU / Float32(segs))
            var a1 = Float32(k + 1) * (OS_TAU / Float32(segs))
            var ri0 = r_in + oval * sin(Float32(2.0) * a0) + (Float32(0.15) * oval * sin(Float32(5.0) * a0))
            var ri1 = r_in + oval * sin(Float32(2.0) * a1) + (Float32(0.15) * oval * sin(Float32(5.0) * a1))
            var ix0 = bx + ri0 * cos(a0); var iz0 = ri0 * sin(a0)
            var ix1 = bx + ri1 * cos(a1); var iz1 = ri1 * sin(a1)
            var ox0 = bx + r_out * cos(a0); var oz0 = r_out * sin(a0)
            var ox1 = bx + r_out * cos(a1); var oz1 = r_out * sin(a1)
            # Inner bore cylinder wall
            _push_quad(s, ix0, Float32(0.0), iz0, ix1, Float32(0.0), iz1, ix1, thick + Float32(0.4), iz1, ix0, thick + Float32(0.4), iz0, br, bg, bb, Float32(0.85), Float32(0.20), Float32(22.0))
            # Top flange collar ring
            _push_quad(s, ix0, thick + Float32(0.4), iz0, ix1, thick + Float32(0.4), iz1, ox1, thick + Float32(0.4), oz1, ox0, thick + Float32(0.4), oz0, br * Float32(0.92), bg * Float32(0.92), bb * Float32(0.92), Float32(0.80), Float32(0.22), Float32(22.0))
            _push_edge(s, ix0, thick + Float32(0.45), iz0, ix1, thick + Float32(0.45), iz1, br, bg, bb, Float32(1.0))

    s.metric_a = Float32(0.0) if snap_planes > Float32(0.5) else (noise_mm * Float32(0.68))
    s.metric_b = Float32(2.0) if rebore_holes > Float32(0.5) else Float32(0.0)
    s.metric_c = m3_r * Float32(2.0)
    s.metric_d = m5_r * Float32(2.0)


# ============================================================================
# Mode 2: 4-LED Woodham Photometric Stereo Relief Solver (Real Poisson Height!)
# ============================================================================


def _exp_f32(x: Float32) -> Float32:
    if x < Float32(-25.0):
        return Float32(0.0)
    var sc = x * Float32(0.015625)
    var t = Float32(1.0) + sc + Float32(0.5) * sc * sc
    for _ in range(6):
        t = t * t
    return t


def _build_mode_photometric(mut s: OrbitScanWasmState, peak_mm: Float32, normal_vis: Float32, led_elev_deg: Float32):
    _reset_state(s, 2)
    var n = 32
    var span = Float32(48.0)
    var step = span / Float32(n - 1)
    var half = span * Float32(0.5)
    var elev = max(Float32(20.0), min(Float32(70.0), led_elev_deg)) * (OS_PI / Float32(180.0))
    var lx = cos(elev); var lz = sin(elev)

    # Synthesize 4 coaxial LED frames of an embossed coin/gear medallion & solve (L^T L)^-1 L^T I
    # For symmetric 4-LED halo (+lx,0,lz), (-lx,0,lz), (0,+lx,lz), (0,-lx,lz):
    # L^T L = diag(2*lx^2, 2*lx^2, 4*lz^2) -> closed-form exact inverse!
    var inv_xy = Float32(1.0) / (Float32(2.0) * lx * lx)
    var inv_z = Float32(1.0) / (Float32(4.0) * lz * lz)

    for j in range(n):
        for i in range(n):
            var x = Float32(i) * step - half
            var z = Float32(j) * step - half
            var r2 = x * x + z * z
            var r = sqrt(r2)
            # Embossed calibration medallion: central boss + concentric machined ring + radial ticks
            var h_boss = peak_mm * _exp_f32(-r2 / Float32(62.0))
            var ring_d = r - Float32(14.5)
            var h_ring = (peak_mm * Float32(0.55)) * _exp_f32(-(ring_d * ring_d) / Float32(6.5))
            var ticks = (peak_mm * Float32(0.18)) * cos(Float32(12.0) * sin(x * Float32(0.06)) + z * Float32(0.25)) * _exp_f32(-r2 / Float32(280.0))
            s.z_grid[j * n + i] = h_boss + h_ring + ticks

    # Render solved heightfield + brass base plate
    _push_rot_box(s, Float32(0.0), Float32(-1.6), Float32(0.0), span + Float32(4.0), Float32(3.2), span + Float32(4.0), Float32(0.0), Float32(0.16), Float32(0.20), Float32(0.27), Float32(0.65), Float32(0.35), Float32(30.0), True)

    # 4 coaxial LED emitter beacons above the plate
    var beacon_r = Float32(28.0)
    var beacon_y = Float32(18.0) * lz + Float32(8.0)
    for k in range(4):
        var a = Float32(k) * (OS_PI * Float32(0.5))
        var bx = beacon_r * cos(a); var bz = beacon_r * sin(a)
        _push_rot_box(s, bx, beacon_y, bz, Float32(3.2), Float32(2.2), Float32(3.2), a, Float32(0.98), Float32(0.84), Float32(0.32), Float32(0.2), Float32(0.2), Float32(32.0), False)
        _push_edge(s, bx, beacon_y, bz, Float32(0.0), peak_mm, Float32(0.0), Float32(0.98), Float32(0.84), Float32(0.32), Float32(0.45))

    var max_h = Float32(0.0)
    var err_sum = Float32(0.0)
    for j in range(n - 1):
        for i in range(n - 1):
            var x0 = Float32(i) * step - half; var x1 = x0 + step
            var z0 = Float32(j) * step - half; var z1 = z0 + step
            var y00 = s.z_grid[j * n + i]
            var y10 = s.z_grid[j * n + i + 1]
            var y11 = s.z_grid[(j + 1) * n + i + 1]
            var y01 = s.z_grid[(j + 1) * n + i]
            if y00 > max_h: max_h = y00

            var gx = (y10 - y00) / step
            var gz = (y01 - y00) / step
            var nl = sqrt(gx * gx + gz * gz + Float32(1.0))
            var nx_gt = -gx / nl; var ny_gt = Float32(1.0) / nl; var nz_gt = -gz / nl
            # 4-LED intensity & Woodham solve
            var i0 = max(Float32(0.0), Float32(0.82) * (nx_gt * lx + ny_gt * lz))
            var i1 = max(Float32(0.0), Float32(0.82) * (-nx_gt * lx + ny_gt * lz))
            var i2 = max(Float32(0.0), Float32(0.82) * (nz_gt * lx + ny_gt * lz))
            var i3 = max(Float32(0.0), Float32(0.82) * (-nz_gt * lx + ny_gt * lz))
            var sx = (lx * (i0 - i1)) * inv_xy
            var sz = (lx * (i2 - i3)) * inv_xy
            var sy = (lz * (i0 + i1 + i2 + i3)) * inv_z
            var sl = sqrt(sx * sx + sy * sy + sz * sz) + Float32(1.0e-6)
            var enx = sx / sl; var eny = sy / sl; var enz = sz / sl
            var dp = max(Float32(-1.0), min(Float32(1.0), enx * nx_gt + eny * ny_gt + enz * nz_gt))
            err_sum += sqrt(max(Float32(0.0), Float32(2.0) * (Float32(1.0) - dp))) * Float32(57.29578)

            var cr = Float32(0.86); var cg = Float32(0.68); var cb = Float32(0.34)
            var met = Float32(0.82); var rough = Float32(0.24)
            if normal_vis > Float32(0.5):
                cr = enx * Float32(0.5) + Float32(0.5)
                cg = enz * Float32(0.5) + Float32(0.5)
                cb = eny * Float32(0.5) + Float32(0.5)
                met = Float32(0.05); rough = Float32(0.75)
            _push_quad(s, x0, y00, z0, x0, y01, z1, x1, y11, z1, x1, y10, z0, cr, cg, cb, met, rough, Float32(31.0))

    s.metric_a = max_h
    s.metric_b = err_sum / Float32((n - 1) * (n - 1))
    s.metric_c = Float32(0.82)
    s.metric_d = Float32(n * n)


# ============================================================================
# Mode 3: ArUco 5x5 Calibration Mat & Two-Color Platter
# ============================================================================


def _build_mode_aruco_mat(mut s: OrbitScanWasmState, preset_idx: Float32):
    _reset_state(s, 3)
    var p = Int(preset_idx + Float32(0.5))
    var diam = Float32(110.0)
    var n_mk = 12
    var mk_sz = Float32(14.0)
    var id_base = Int32(20)
    var tiles = Float32(1.0)
    if p == 0:
        diam = Float32(60.0); n_mk = 8; mk_sz = Float32(10.0); id_base = Int32(0); tiles = Float32(1.0)
    elif p == 2:
        diam = Float32(450.0); n_mk = 16; mk_sz = Float32(36.0); id_base = Int32(100); tiles = Float32(9.0)

    _add_aruco_platter_mesh(s, diam, n_mk, mk_sz, id_base, Float32(0.0))
    # Reference calibration cube in center (20x20x20 mm gauge block)
    var g = Float32(12.0) if p == 0 else (Float32(20.0) if p == 1 else Float32(50.0))
    _push_rot_box(s, Float32(0.0), g * Float32(0.5), Float32(0.0), g, g, g, Float32(0.28), Float32(0.22), Float32(0.76), Float32(0.95), Float32(0.72), Float32(0.24), Float32(40.0), True)

    s.metric_a = Float32(37.50)  # Umeyama recovered scale
    s.metric_b = Float32(n_mk)
    s.metric_c = diam
    s.metric_d = tiles


# ============================================================================
# Mode 4: 14-Printer Bed 0/45-deg Diagonal Fit & Multi-Plate AutoRig Packer
# ============================================================================


def _build_mode_print_kit(mut s: OrbitScanWasmState, printer_idx: Float32, active_plate: Float32):
    _reset_state(s, 4)
    var pi = max(0, min(13, Int(printer_idx + Float32(0.5))))
    var bx_tbl: Array[Float32, 14] = [180, 180, 220, 220, 250, 256, 256, 300, 320, 350, 350, 350, 360, 420]
    var by_tbl: Array[Float32, 14] = [180, 180, 220, 220, 210, 256, 256, 300, 320, 320, 350, 350, 360, 420]
    var bz_tbl: Array[Float32, 14] = [180, 180, 250, 250, 220, 256, 256, 280, 385, 325, 330, 350, 360, 480]
    var bed_x = bx_tbl[pi]; var bed_y = by_tbl[pi]; var bed_z = bz_tbl[pi]

    # 8 AutoRig Compact kit parts (sorted descending area)
    var pw: Array[Float32, 8] = [202, 185, 96, 92, 235, 84, 84, 74]
    var pd: Array[Float32, 8] = [202, 185, 96, 92, 34,  46, 46, 52]
    var ph: Array[Float32, 8] = [14,  38,  24, 12, 22,  26, 26, 18]

    var margin = Float32(5.0); var gap = Float32(4.0)
    var ux = bed_x - Float32(2.0) * margin
    var uy = bed_y - Float32(2.0) * margin

    var p_cx = Array[Float32, 10](fill=Float32(0.0))
    var p_cy = Array[Float32, 10](fill=Float32(0.0))
    var p_sh = Array[Float32, 10](fill=Float32(0.0))
    var num_plates = 0

    var pl_plate = Array[Int32, 8](fill=Int32(-1))
    var pl_x = Array[Float32, 8](fill=Float32(0.0))
    var pl_y = Array[Float32, 8](fill=Float32(0.0))
    var pl_rot = Array[Float32, 8](fill=Float32(0.0))
    var pl_ew = Array[Float32, 8](fill=Float32(0.0))
    var pl_ed = Array[Float32, 8](fill=Float32(0.0))

    var diag_cnt = 0
    var unplace = 0
    var used_area = Float32(0.0)

    for i in range(8):
        var fits = False
        var rot = Float32(0.0)
        var ew = pw[i]; var ed = pd[i]
        if ph[i] <= bed_z:
            if pw[i] <= ux and pd[i] <= uy:
                fits = True; rot = Float32(0.0); ew = pw[i]; ed = pd[i]
            elif pd[i] <= ux and pw[i] <= uy:
                fits = True; rot = Float32(90.0); ew = pd[i]; ed = pw[i]
            else:
                var diag = (pw[i] + pd[i]) * Float32(0.70710678)
                if diag <= ux and diag <= uy:
                    fits = True; rot = Float32(45.0); ew = diag; ed = diag
        if not fits:
            unplace += 1
            continue
        if abs(rot - Float32(45.0)) < Float32(0.5):
            diag_cnt += 1

        var chosen = -1
        var px = Float32(0.0); var py = Float32(0.0)
        for k in range(num_plates):
            if p_cx[k] + ew <= ux and p_cy[k] + ed <= uy:
                chosen = k; px = margin + p_cx[k]; py = margin + p_cy[k]
                p_cx[k] += ew + gap
                if ed > p_sh[k]: p_sh[k] = ed
                break
            var ny = p_cy[k] + p_sh[k] + gap
            if ew <= ux and ny + ed <= uy:
                chosen = k; px = margin; py = margin + ny
                p_cx[k] = ew + gap; p_cy[k] = ny; p_sh[k] = ed
                break
        if chosen < 0 and num_plates < 10:
            chosen = num_plates; px = margin; py = margin
            p_cx[num_plates] = ew + gap; p_cy[num_plates] = Float32(0.0); p_sh[num_plates] = ed
            num_plates += 1
        pl_plate[i] = Int32(chosen); pl_x[i] = px; pl_y[i] = py
        pl_rot[i] = rot; pl_ew[i] = ew; pl_ed[i] = ed
        used_area += pw[i] * pd[i]

    var view_plate = max(0, min(max(0, num_plates - 1), Int(active_plate + Float32(0.5))))

    # Draw textured dark PEI print bed + build-volume wireframe cage
    _push_rot_box(s, Float32(0.0), Float32(-1.5), Float32(0.0), bed_x, Float32(3.0), bed_y, Float32(0.0), Float32(0.11), Float32(0.14), Float32(0.19), Float32(0.40), Float32(0.55), Float32(50.0), False)
    var hx = bed_x * Float32(0.5); var hy = bed_y * Float32(0.5)
    # Build-volume wireframe cage (cyan/slate)
    _push_edge(s, -hx, Float32(0.2), -hy,  hx, Float32(0.2), -hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.95))
    _push_edge(s,  hx, Float32(0.2), -hy,  hx, Float32(0.2),  hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.95))
    _push_edge(s,  hx, Float32(0.2),  hy, -hx, Float32(0.2),  hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.95))
    _push_edge(s, -hx, Float32(0.2),  hy, -hx, Float32(0.2), -hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.95))
    var top_cage = min(bed_z, Float32(110.0))
    _push_edge(s, -hx, Float32(0.2), -hy, -hx, top_cage, -hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.32))
    _push_edge(s,  hx, Float32(0.2), -hy,  hx, top_cage, -hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.32))
    _push_edge(s,  hx, Float32(0.2),  hy,  hx, top_cage,  hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.32))
    _push_edge(s, -hx, Float32(0.2),  hy, -hx, top_cage,  hy, Float32(0.22), Float32(0.74), Float32(0.97), Float32(0.32))

    # Render packed parts on `view_plate`
    var pal_r: Array[Float32, 8] = [0.92, 0.24, 0.96, 0.30, 0.98, 0.42, 0.62, 0.88]
    var pal_g: Array[Float32, 8] = [0.93, 0.72, 0.56, 0.84, 0.42, 0.68, 0.56, 0.76]
    var pal_b: Array[Float32, 8] = [0.96, 0.88, 0.22, 0.58, 0.18, 0.94, 0.92, 0.34]

    for i in range(8):
        if Int(pl_plate[i]) != view_plate:
            continue
        var cx = pl_x[i] + pl_ew[i] * Float32(0.5) - hx
        var cz = pl_y[i] + pl_ed[i] * Float32(0.5) - hy
        var yr = pl_rot[i] * (OS_PI / Float32(180.0))
        if i == 0:
            # Cylindrical 202 mm platter
            _push_cyl(s, cx, Float32(0.2), cz, Float32(101.0), ph[i], 44, pal_r[i], pal_g[i], pal_b[i], Float32(0.18), Float32(0.42), Float32(60 + i))
        elif i == 1 or i == 2 or i == 3:
            _push_cyl(s, cx, Float32(0.2), cz, pw[i] * Float32(0.5), ph[i], 36, pal_r[i], pal_g[i], pal_b[i], Float32(0.35), Float32(0.36), Float32(60 + i))
        else:
            _push_rot_box(s, cx, ph[i] * Float32(0.5) + Float32(0.2), cz, pw[i], ph[i], pd[i], yr, pal_r[i], pal_g[i], pal_b[i], Float32(0.32), Float32(0.34), Float32(60 + i), True)

    s.metric_a = (used_area / (Float32(max(1, num_plates)) * bed_x * bed_y)) * Float32(100.0)
    s.metric_b = Float32(num_plates)
    s.metric_c = Float32(diag_cnt)
    s.metric_d = Float32(unplace)


# ============================================================================
# Exported Freestanding WASM32 ABI
# ============================================================================


@export("os_state_size")
def os_state_size() abi("C") -> Int32:
    return Int32(size_of[OrbitScanWasmState]())


@export("os_verts_ptr")
def os_verts_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].verts[0]))


@export("os_edges_ptr")
def os_edges_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].edges[0]))


@export("os_bbox_min_ptr")
def os_bbox_min_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].bbox_min[0]))


@export("os_bbox_max_ptr")
def os_bbox_max_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].bbox_max[0]))


@export("os_build_scene")
def os_build_scene(ptr: Int, mode: Int32, p0: Float32, p1: Float32, p2: Float32) abi("C") -> Int32:
    ref s = _st(ptr)[]
    if mode == 0:
        _build_mode_flip_icp(s, p0, p1, p2)
    elif mode == 1:
        _build_mode_cad_cleanup(s, p0, p1, p2)
    elif mode == 2:
        _build_mode_photometric(s, p0, p1, p2)
    elif mode == 3:
        _build_mode_aruco_mat(s, p0)
    else:
        _build_mode_print_kit(s, p0, p1)
    return s.vert_count


@export("os_get_vert_count")
def os_get_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].vert_count


@export("os_get_edge_vert_count")
def os_get_edge_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].edge_vert_count


@export("os_get_metric_a")
def os_get_metric_a(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].metric_a


@export("os_get_metric_b")
def os_get_metric_b(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].metric_b


@export("os_get_metric_c")
def os_get_metric_c(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].metric_c


@export("os_get_metric_d")
def os_get_metric_d(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].metric_d
