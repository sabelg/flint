"""Flint Taper — Pure-Mojo 1.3 Freestanding WASM32 SIMD128 Parametric Solid Geometry Engine.

Receives compiled `.taper` solid operation records (`ops[MAX_OPS * 16]`) from the browser IDE
and tessellates watertight beveled/rounded boxes, cylinders, spheres, and cones with crisp
CAD silhouette edges, exact signed volume (`cm^3`), and bounding box (`mm`) at 60 FPS.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime TP_PI: Float32 = 3.141592653589793
comptime TP_TAU: Float32 = 6.283185307179586

comptime MAX_OPS: Int = 256
comptime OP_STRIDE: Int = 16
comptime MAX_VERTS: Int = 48000     # non-indexed crisp-normal PBR triangles
comptime MAX_EDGE_VERTS: Int = 24000

comptime PRIM_BOX: Int32 = 0
comptime PRIM_CYL: Int32 = 1
comptime PRIM_SPHERE: Int32 = 2
comptime PRIM_CONE: Int32 = 3


struct TaperWasmState:
    var op_count: Int32
    var vert_count: Int32
    var edge_vert_count: Int32
    var total_volume_cm3: Float32
    var bbox_min: Array[Float32, 3]
    var bbox_max: Array[Float32, 3]

    # Input op table: 16 floats per part:
    # [0]=kind, [1]=p0, [2]=p1, [3]=p2, [4]=round_mm,
    # [5]=x_mm, [6]=y_mm, [7]=z_mm, [8]=rx_deg, [9]=ry_deg, [10]=rz_deg,
    # [11]=r, [12]=g, [13]=b, [14]=metallic, [15]=roughness
    var ops: Array[Float32, MAX_OPS * OP_STRIDE]

    # Output PBR triangle vertex buffer: 12 floats/vert (pos3, nrm3, col3, met, rough, pid)
    var verts: Array[Float32, MAX_VERTS * 12]
    # Output CAD edge overlay buffer: 7 floats/vert (pos3, rgba4)
    var edges: Array[Float32, MAX_EDGE_VERTS * 7]


@always_inline
def _st(ptr: Int) -> Pointer[TaperWasmState, MutAnyOrigin]:
    return Pointer[TaperWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _xform(
    lx: Float32, ly: Float32, lz: Float32,
    ox: Float32, oy: Float32, oz: Float32,
    rx: Float32, ry: Float32, rz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    var x = lx; var y = ly; var z = lz
    if abs(rx) > Float32(1.0e-5):
        var c = cos(rx); var s = sin(rx)
        var ny = y * c - z * s; var nz = y * s + z * c
        y = ny; z = nz
    if abs(ry) > Float32(1.0e-5):
        var c = cos(ry); var s = sin(ry)
        var nx = x * c + z * s; var nz = -x * s + z * c
        x = nx; z = nz
    if abs(rz) > Float32(1.0e-5):
        var c = cos(rz); var s = sin(rz)
        var nx = x * c - y * s; var ny = x * s + y * c
        x = nx; y = ny
    return (x + ox, y + oy, z + oz)


@always_inline
def _push_tri(
    mut s: TaperWasmState,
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
        nx /= nl; ny /= nl; nz /= nl
    else:
        nx = 0; ny = 1; nz = 0

    # Signed volume accumulation (in m^3 -> cm^3 * 1e6)
    var crx = by * cz - bz * cy
    var cry = bz * cx - bx * cz
    var crz = bx * cy - by * cx
    s.total_volume_cm3 += (ax * crx + ay * cry + az * crz) * Float32(166666.67)

    # Update scene bounding box (meters)
    s.bbox_min[0] = min(s.bbox_min[0], min(ax, min(bx, cx)))
    s.bbox_min[1] = min(s.bbox_min[1], min(ay, min(by, cy)))
    s.bbox_min[2] = min(s.bbox_min[2], min(az, min(bz, cz)))
    s.bbox_max[0] = max(s.bbox_max[0], max(ax, max(bx, cx)))
    s.bbox_max[1] = max(s.bbox_max[1], max(ay, max(by, cy)))
    s.bbox_max[2] = max(s.bbox_max[2], max(az, max(bz, cz)))

    var o0 = vc * 12
    s.verts[o0 + 0] = ax; s.verts[o0 + 1] = ay; s.verts[o0 + 2] = az
    s.verts[o0 + 3] = nx; s.verts[o0 + 4] = ny; s.verts[o0 + 5] = nz
    s.verts[o0 + 6] = r;  s.verts[o0 + 7] = g;  s.verts[o0 + 8] = b
    s.verts[o0 + 9] = met; s.verts[o0 + 10] = rough; s.verts[o0 + 11] = pid

    var o1 = (vc + 1) * 12
    s.verts[o1 + 0] = bx; s.verts[o1 + 1] = by; s.verts[o1 + 2] = bz
    s.verts[o1 + 3] = nx; s.verts[o1 + 4] = ny; s.verts[o1 + 5] = nz
    s.verts[o1 + 6] = r;  s.verts[o1 + 7] = g;  s.verts[o1 + 8] = b
    s.verts[o1 + 9] = met; s.verts[o1 + 10] = rough; s.verts[o1 + 11] = pid

    var o2 = (vc + 2) * 12
    s.verts[o2 + 0] = cx; s.verts[o2 + 1] = cy; s.verts[o2 + 2] = cz
    s.verts[o2 + 3] = nx; s.verts[o2 + 4] = ny; s.verts[o2 + 5] = nz
    s.verts[o2 + 6] = r;  s.verts[o2 + 7] = g;  s.verts[o2 + 8] = b
    s.verts[o2 + 9] = met; s.verts[o2 + 10] = rough; s.verts[o2 + 11] = pid

    s.vert_count = Int32(vc + 3)


@always_inline
def _push_edge(
    mut s: TaperWasmState,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    r: Float32, g: Float32, b: Float32, a: Float32,
):
    var ec = Int(s.edge_vert_count)
    if ec + 2 > MAX_EDGE_VERTS:
        return
    var o0 = ec * 7
    s.edges[o0 + 0] = ax; s.edges[o0 + 1] = ay; s.edges[o0 + 2] = az
    s.edges[o0 + 3] = r;  s.edges[o0 + 4] = g;  s.edges[o0 + 5] = b; s.edges[o0 + 6] = a
    var o1 = (ec + 1) * 7
    s.edges[o1 + 0] = bx; s.edges[o1 + 1] = by; s.edges[o1 + 2] = bz
    s.edges[o1 + 3] = r;  s.edges[o1 + 4] = g;  s.edges[o1 + 5] = b; s.edges[o1 + 6] = a
    s.edge_vert_count = Int32(ec + 2)


def _emit_beveled_box(
    mut s: TaperWasmState,
    w_m: Float32, d_m: Float32, h_m: Float32, bev_m: Float32,
    ox: Float32, oy: Float32, oz: Float32,
    rx: Float32, ry: Float32, rz: Float32,
    cr: Float32, cg: Float32, cb: Float32, met: Float32, rough: Float32, pid: Float32,
):
    var hx = max(Float32(0.0003), w_m * Float32(0.5))
    var hz = max(Float32(0.0003), d_m * Float32(0.5))
    var h = max(Float32(0.0003), h_m)
    var b = min(bev_m * Float32(0.55), min(hx * Float32(0.32), min(hz * Float32(0.32), h * Float32(0.32))))

    var rxs: Array[Float32, 4] = [hx - b, hx, hx, hx - b]
    var rzs: Array[Float32, 4] = [hz - b, hz, hz, hz - b]
    var rys: Array[Float32, 4] = [Float32(0.0), b, h - b, h]
    var csx: Array[Float32, 8] = [-1, 1, 1, 1, 1, -1, -1, -1]
    var csz: Array[Float32, 8] = [1, 1, 1, -1, -1, -1, -1, 1]
    var cbx: Array[Float32, 8] = [1, -1, 0, 0, -1, 1, 0, 0]
    var cbz: Array[Float32, 8] = [0, 0, -1, 1, 0, 0, 1, -1]

    var px_arr = Array[Float32, 32](fill=Float32(0.0))
    var py_arr = Array[Float32, 32](fill=Float32(0.0))
    var pz_arr = Array[Float32, 32](fill=Float32(0.0))
    for r in range(4):
        var bx_r = b * (Float32(0.70) if (r == 1 or r == 2) else Float32(1.0))
        for k in range(8):
            var lx = csx[k] * rxs[r] + cbx[k] * bx_r
            var ly = rys[r]
            var lz = csz[k] * rzs[r] + cbz[k] * bx_r
            var wp = _xform(lx, ly, lz, ox, oy, oz, rx, ry, rz)
            px_arr[r * 8 + k] = wp[0]; py_arr[r * 8 + k] = wp[1]; pz_arr[r * 8 + k] = wp[2]

    var bc = _xform(0, 0, 0, ox, oy, oz, rx, ry, rz)
    var tc = _xform(0, h, 0, ox, oy, oz, rx, ry, rz)

    for r in range(3):
        var r0 = r * 8; var r1 = (r + 1) * 8
        for k in range(8):
            var k1 = (k + 1) % 8
            _push_tri(s, px_arr[r0 + k], py_arr[r0 + k], pz_arr[r0 + k],
                      px_arr[r0 + k1], py_arr[r0 + k1], pz_arr[r0 + k1],
                      px_arr[r1 + k1], py_arr[r1 + k1], pz_arr[r1 + k1], cr, cg, cb, met, rough, pid)
            _push_tri(s, px_arr[r0 + k], py_arr[r0 + k], pz_arr[r0 + k],
                      px_arr[r1 + k1], py_arr[r1 + k1], pz_arr[r1 + k1],
                      px_arr[r1 + k], py_arr[r1 + k], pz_arr[r1 + k], cr, cg, cb, met, rough, pid)

    for k in range(8):
        var k1 = (k + 1) % 8
        _push_tri(s, bc[0], bc[1], bc[2], px_arr[k1], py_arr[k1], pz_arr[k1], px_arr[k], py_arr[k], pz_arr[k], cr, cg, cb, met, rough, pid)
        _push_tri(s, tc[0], tc[1], tc[2], px_arr[24 + k], py_arr[24 + k], pz_arr[24 + k], px_arr[24 + k1], py_arr[24 + k1], pz_arr[24 + k1], cr, cg, cb, met, rough, pid)
        # Crisp top CAD silhouette edge
        _push_edge(s, px_arr[24 + k], py_arr[24 + k], pz_arr[24 + k],
                   px_arr[24 + k1], py_arr[24 + k1], pz_arr[24 + k1],
                   Float32(0.06), Float32(0.08), Float32(0.11), Float32(0.45))


def _emit_cyl_or_cone(
    mut s: TaperWasmState,
    d0_m: Float32, d1_m: Float32, h_m: Float32, bev_m: Float32,
    ox: Float32, oy: Float32, oz: Float32,
    rx: Float32, ry: Float32, rz: Float32,
    cr: Float32, cg: Float32, cb: Float32, met: Float32, rough: Float32, pid: Float32,
):
    var segs = 24
    var r0 = max(Float32(0.0003), d0_m * Float32(0.5))
    var r1 = max(Float32(0.0003), d1_m * Float32(0.5))
    var h = max(Float32(0.0003), h_m)
    var b = min(bev_m * Float32(0.6), min(r0 * Float32(0.25), h * Float32(0.25)))
    var rr: Array[Float32, 4] = [r0 - b, r0, r1, r1 - b]
    var ry_a: Array[Float32, 4] = [Float32(0.0), b, h - b, h]
    var bc = _xform(0, 0, 0, ox, oy, oz, rx, ry, rz)
    var tc = _xform(0, h, 0, ox, oy, oz, rx, ry, rz)

    for k in range(segs):
        var a0 = TP_TAU * Float32(k) / Float32(segs)
        var a1 = TP_TAU * Float32((k + 1) % segs) / Float32(segs)
        var c0 = cos(a0); var s0 = -sin(a0)
        var c1 = cos(a1); var s1 = -sin(a1)
        for ri in range(3):
            var p00 = _xform(c0 * rr[ri], ry_a[ri], s0 * rr[ri], ox, oy, oz, rx, ry, rz)
            var p10 = _xform(c1 * rr[ri], ry_a[ri], s1 * rr[ri], ox, oy, oz, rx, ry, rz)
            var p11 = _xform(c1 * rr[ri + 1], ry_a[ri + 1], s1 * rr[ri + 1], ox, oy, oz, rx, ry, rz)
            var p01 = _xform(c0 * rr[ri + 1], ry_a[ri + 1], s0 * rr[ri + 1], ox, oy, oz, rx, ry, rz)
            _push_tri(s, p00[0], p00[1], p00[2], p10[0], p10[1], p10[2], p11[0], p11[1], p11[2], cr, cg, cb, met, rough, pid)
            _push_tri(s, p00[0], p00[1], p00[2], p11[0], p11[1], p11[2], p01[0], p01[1], p01[2], cr, cg, cb, met, rough, pid)
        var b0 = _xform(c0 * rr[0], ry_a[0], s0 * rr[0], ox, oy, oz, rx, ry, rz)
        var b1 = _xform(c1 * rr[0], ry_a[0], s1 * rr[0], ox, oy, oz, rx, ry, rz)
        var t0 = _xform(c0 * rr[3], ry_a[3], s0 * rr[3], ox, oy, oz, rx, ry, rz)
        var t1 = _xform(c1 * rr[3], ry_a[3], s1 * rr[3], ox, oy, oz, rx, ry, rz)
        _push_tri(s, bc[0], bc[1], bc[2], b1[0], b1[1], b1[2], b0[0], b0[1], b0[2], cr, cg, cb, met, rough, pid)
        _push_tri(s, tc[0], tc[1], tc[2], t0[0], t0[1], t0[2], t1[0], t1[1], t1[2], cr, cg, cb, met, rough, pid)
        _push_edge(s, t0[0], t0[1], t0[2], t1[0], t1[1], t1[2], Float32(0.06), Float32(0.08), Float32(0.11), Float32(0.45))


def _emit_sphere(
    mut s: TaperWasmState,
    d_m: Float32,
    ox: Float32, oy: Float32, oz: Float32,
    cr: Float32, cg: Float32, cb: Float32, met: Float32, rough: Float32, pid: Float32,
):
    var nu = 20; var nv = 12
    var rad = max(Float32(0.0005), d_m * Float32(0.5))
    for iv in range(nv):
        var p0 = TP_PI * Float32(iv) / Float32(nv)
        var p1 = TP_PI * Float32(iv + 1) / Float32(nv)
        var sp0 = sin(p0); var cp0 = cos(p0); var sp1 = sin(p1); var cp1 = cos(p1)
        for iu in range(nu):
            var t0 = TP_TAU * Float32(iu) / Float32(nu)
            var t1 = TP_TAU * Float32((iu + 1) % nu) / Float32(nu)
            var ax = ox + sp0 * sin(t0) * rad; var ay = oy + cp0 * rad; var az = oz + sp0 * cos(t0) * rad
            var bx = ox + sp1 * sin(t0) * rad; var by = oy + cp1 * rad; var bz = oz + sp1 * cos(t0) * rad
            var cx = ox + sp1 * sin(t1) * rad; var cy = oy + cp1 * rad; var cz = oz + sp1 * cos(t1) * rad
            var dx = ox + sp0 * sin(t1) * rad; var dy = oy + cp0 * rad; var dz = oz + sp0 * cos(t1) * rad
            if iv > 0:
                _push_tri(s, ax, ay, az, bx, by, bz, dx, dy, dz, cr, cg, cb, met, rough, pid)
            if iv + 1 < nv:
                _push_tri(s, bx, by, bz, cx, cy, cz, dx, dy, dz, cr, cg, cb, met, rough, pid)


# ============================================================================
# Exported C-ABI WASM Entry Points
# ============================================================================


@export("tp_state_size")
def tp_state_size() abi("C") -> Int32:
    return Int32(size_of[TaperWasmState]())


@export("tp_ops_ptr")
def tp_ops_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].ops[0]))


@export("tp_verts_ptr")
def tp_verts_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].verts[0]))


@export("tp_edges_ptr")
def tp_edges_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].edges[0]))


@export("tp_bbox_min_ptr")
def tp_bbox_min_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].bbox_min[0]))


@export("tp_bbox_max_ptr")
def tp_bbox_max_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].bbox_max[0]))


@export("tp_exec_ops")
def tp_exec_ops(ptr: Int, n_ops: Int32) abi("C") -> Int32:
    var s = _st(ptr)
    var n = max(0, min(MAX_OPS, Int(n_ops)))
    s[].op_count = Int32(n)
    s[].vert_count = 0
    s[].edge_vert_count = 0
    s[].total_volume_cm3 = Float32(0.0)
    s[].bbox_min[0] = Float32(1e9); s[].bbox_min[1] = Float32(1e9); s[].bbox_min[2] = Float32(1e9)
    s[].bbox_max[0] = Float32(-1e9); s[].bbox_max[1] = Float32(-1e9); s[].bbox_max[2] = Float32(-1e9)

    var mm2m = Float32(0.001)
    var deg2rad = TP_PI / Float32(180.0)
    for i in range(n):
        var o = i * OP_STRIDE
        var kind = Int32(s[].ops[o + 0] + Float32(0.5))
        var p0 = s[].ops[o + 1] * mm2m
        var p1 = s[].ops[o + 2] * mm2m
        var p2 = s[].ops[o + 3] * mm2m
        var rnd = s[].ops[o + 4] * mm2m
        # Taper Z-up (mm) -> Flint Y-up (meters)
        var ox = s[].ops[o + 5] * mm2m
        var oy = s[].ops[o + 7] * mm2m
        var oz = -s[].ops[o + 6] * mm2m
        var rx = s[].ops[o + 8] * deg2rad
        var ry = s[].ops[o + 9] * deg2rad
        var rz = s[].ops[o + 10] * deg2rad
        var cr = s[].ops[o + 11]; var cg = s[].ops[o + 12]; var cb = s[].ops[o + 13]
        var met = s[].ops[o + 14]; var rough = s[].ops[o + 15]
        var pid = Float32(i)

        if kind == PRIM_BOX:
            _emit_beveled_box(s[], p0, p1, p2, rnd, ox, oy, oz, rx, ry, rz, cr, cg, cb, met, rough, pid)
        elif kind == PRIM_CYL:
            _emit_cyl_or_cone(s[], p0, p0, p1, rnd, ox, oy, oz, rx, ry, rz, cr, cg, cb, met, rough, pid)
        elif kind == PRIM_CONE:
            _emit_cyl_or_cone(s[], p0, p1, p2, rnd, ox, oy, oz, rx, ry, rz, cr, cg, cb, met, rough, pid)
        else:
            _emit_sphere(s[], p0, ox, oy, oz, cr, cg, cb, met, rough, pid)

    s[].total_volume_cm3 = abs(s[].total_volume_cm3)
    return s[].vert_count


@export("tp_get_vert_count")
def tp_get_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].vert_count


@export("tp_get_edge_vert_count")
def tp_get_edge_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].edge_vert_count


@export("tp_get_volume_cm3")
def tp_get_volume_cm3(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].total_volume_cm3
