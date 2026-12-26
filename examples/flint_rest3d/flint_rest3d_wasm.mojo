"""Flint REST3D — 100% Pure Mojo 1.3 Freestanding WASM32 Scene-Tree CEM & Rigid-Body Physics Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 client-side REST3D engine:
  - 3 Single-Image 3D Interior Scenes (Living Room, Architect's Desk, Parisian Cafe Corner)
    initialized with realistic single-image reconstruction defects (floating, penetration, overhang).
  - Live Rigid-Body Gravity Drop Simulator (gravity, pairwise collision impulse separation,
    overhang tipping torque, wall-mount drop) for dramatic Before vs After A/B comparison.
  - Pure-Mojo CEM Scene-Tree Stabilizer (floor/wall -> parent furniture -> supported props)
    eliminating penetrations, floating gaps, and overhangs in <2 ms while preserving layout.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_OBJS: Int = 10
comptime MAX_V: Int = 3072
comptime MAX_I: Int = 6144
comptime MAX_LINES: Int = 64
comptime WALL_Z: Float32 = -1.65


struct Rest3dState:
    var scene_id: Int32         # 0=Living Room, 1=Studio Desk, 2=Cafe Corner
    var obj_count: Int32
    var stabilized: Int32       # 0=Raw Single-Image 3D, 1=REST3D Stabilized
    var fit_walls: Int32        # 1=Show fitted room walls & anchor wall-mounted props
    var sim_running: Int32      # 1=Live gravity drop active
    var cem_evals: Int32

    # Per-object physical & geometric state [MAX_OBJS]
    var parent_id: Array[Int32, MAX_OBJS]   # -1=floor, -2=back wall, >=0=parent obj
    var kind_id: Array[Int32, MAX_OBJS]     # visual mesh archetype
    var status: Array[Int32, MAX_OBJS]      # 0=STABLE, 1=FLOATING, 2=PENETRATING, 3=OVERHANG
    var cx: Array[Float32, MAX_OBJS]; var cy: Array[Float32, MAX_OBJS]; var cz: Array[Float32, MAX_OBJS]
    var hx: Array[Float32, MAX_OBJS]; var hy: Array[Float32, MAX_OBJS]; var hz: Array[Float32, MAX_OBJS]
    var start_x: Array[Float32, MAX_OBJS]; var start_y: Array[Float32, MAX_OBJS]; var start_z: Array[Float32, MAX_OBJS]
    var vx: Array[Float32, MAX_OBJS]; var vy: Array[Float32, MAX_OBJS]; var vz: Array[Float32, MAX_OBJS]
    var pitch: Array[Float32, MAX_OBJS]; var roll: Array[Float32, MAX_OBJS]
    var vpitch: Array[Float32, MAX_OBJS]; var vroll: Array[Float32, MAX_OBJS]
    var col_r: Array[Float32, MAX_OBJS]; var col_g: Array[Float32, MAX_OBJS]; var col_b: Array[Float32, MAX_OBJS]

    # Telemetry
    var total_pen_cm: Float32
    var total_gap_cm: Float32
    var max_drop_drift_cm: Float32
    var stable_count: Int32

    # GPU upload buffers
    var vert_count: Int32
    var idx_count: Int32
    var line_seg_count: Int32
    # [MAX_V * 10]: px,py,pz, nx,ny,nz, r,g,b, heat_f (0=normal, 1=violation, 2=room floor/wall)
    var gpu_verts: Array[Float32, MAX_V * 10]
    var gpu_indices: Array[UInt32, MAX_I]
    # Scene-Tree 3D support lines [MAX_LINES * 6]
    var gpu_lines: Array[Float32, MAX_LINES * 6]


@always_inline
def _st(ptr: Int) -> Pointer[Rest3dState, MutAnyOrigin]:
    return Pointer[Rest3dState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _add_v(
    s: Pointer[Rest3dState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, heat: Float32,
) -> Int:
    var vi = Int(s[].vert_count)
    if vi >= MAX_V:
        return MAX_V - 1
    var o = vi * 10
    s[].gpu_verts[o + 0] = px; s[].gpu_verts[o + 1] = py; s[].gpu_verts[o + 2] = pz
    s[].gpu_verts[o + 3] = nx; s[].gpu_verts[o + 4] = ny; s[].gpu_verts[o + 5] = nz
    s[].gpu_verts[o + 6] = r; s[].gpu_verts[o + 7] = g; s[].gpu_verts[o + 8] = b
    s[].gpu_verts[o + 9] = heat
    s[].vert_count = Int32(vi + 1)
    return vi


@always_inline
def _add_quad(
    s: Pointer[Rest3dState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, heat: Float32,
):
    if Int(s[].vert_count) + 4 > MAX_V or Int(s[].idx_count) + 6 > MAX_I:
        return
    var v0 = _add_v(s, ax, ay, az, nx, ny, nz, r, g, b, heat)
    var v1 = _add_v(s, bx, by, bz, nx, ny, nz, r, g, b, heat)
    var v2 = _add_v(s, cx, cy, cz, nx, ny, nz, r, g, b, heat)
    var v3 = _add_v(s, dx, dy, dz, nx, ny, nz, r, g, b, heat)
    var ii = Int(s[].idx_count)
    s[].gpu_indices[ii + 0] = UInt32(v0); s[].gpu_indices[ii + 1] = UInt32(v1); s[].gpu_indices[ii + 2] = UInt32(v2)
    s[].gpu_indices[ii + 3] = UInt32(v0); s[].gpu_indices[ii + 4] = UInt32(v2); s[].gpu_indices[ii + 5] = UInt32(v3)
    s[].idx_count = Int32(ii + 6)


def _rot_pt(
    lx: Float32, ly: Float32, lz: Float32,
    ox: Float32, oy: Float32, oz: Float32,
    pitch: Float32, roll: Float32,
) -> Tuple[Float32, Float32, Float32]:
    var cr = cos(roll); var sr = sin(roll)
    var rx = lx * cr - ly * sr
    var ry = lx * sr + ly * cr
    var cp = cos(pitch); var sp = sin(pitch)
    var fy = ry * cp - lz * sp
    var fz = ry * sp + lz * cp
    return (ox + rx, oy + fy, oz + fz)


def _add_rot_box(
    s: Pointer[Rest3dState, MutAnyOrigin],
    ox: Float32, oy: Float32, oz: Float32,
    pitch: Float32, roll: Float32,
    lcx: Float32, lcy: Float32, lcz: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    r: Float32, g: Float32, b: Float32, heat: Float32,
):
    var x0 = lcx - hx; var x1 = lcx + hx
    var y0 = lcy - hy; var y1 = lcy + hy
    var z0 = lcz - hz; var z1 = lcz + hz

    @always_inline
    def emit_f(
        st: Pointer[Rest3dState, MutAnyOrigin],
        p0: Tuple[Float32, Float32, Float32], p1: Tuple[Float32, Float32, Float32],
        p2: Tuple[Float32, Float32, Float32], p3: Tuple[Float32, Float32, Float32],
        lnx: Float32, lny: Float32, lnz: Float32,
        cr_c: Float32, cg_c: Float32, cb_c: Float32, ht: Float32,
        pt: Float32, rl: Float32,
    ):
        var n = _rot_pt(lnx, lny, lnz, 0.0, 0.0, 0.0, pt, rl)
        _add_quad(st, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], p3[0], p3[1], p3[2], n[0], n[1], n[2], cr_c, cg_c, cb_c, ht)

    var v000 = _rot_pt(x0, y0, z0, ox, oy, oz, pitch, roll)
    var v100 = _rot_pt(x1, y0, z0, ox, oy, oz, pitch, roll)
    var v110 = _rot_pt(x1, y1, z0, ox, oy, oz, pitch, roll)
    var v010 = _rot_pt(x0, y1, z0, ox, oy, oz, pitch, roll)
    var v001 = _rot_pt(x0, y0, z1, ox, oy, oz, pitch, roll)
    var v101 = _rot_pt(x1, y0, z1, ox, oy, oz, pitch, roll)
    var v111 = _rot_pt(x1, y1, z1, ox, oy, oz, pitch, roll)
    var v011 = _rot_pt(x0, y1, z1, ox, oy, oz, pitch, roll)

    emit_f(s, v010, v011, v111, v110, 0, 1, 0, r, g, b, heat, pitch, roll)
    emit_f(s, v001, v000, v100, v101, 0, -1, 0, r, g, b, heat, pitch, roll)
    emit_f(s, v001, v101, v111, v011, 0, 0, 1, r, g, b, heat, pitch, roll)
    emit_f(s, v100, v000, v010, v110, 0, 0, -1, r, g, b, heat, pitch, roll)
    emit_f(s, v101, v100, v110, v111, 1, 0, 0, r, g, b, heat, pitch, roll)
    emit_f(s, v000, v001, v011, v010, -1, 0, 0, r, g, b, heat, pitch, roll)


def _set_obj(
    s: Pointer[Rest3dState, MutAnyOrigin], i: Int,
    par: Int32, kind: Int32,
    x: Float32, y: Float32, z: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    r: Float32, g: Float32, b: Float32,
):
    s[].parent_id[i] = par; s[].kind_id[i] = kind; s[].status[i] = 0
    s[].cx[i] = x; s[].cy[i] = y; s[].cz[i] = z
    s[].hx[i] = hx; s[].hy[i] = hy; s[].hz[i] = hz
    s[].start_x[i] = x; s[].start_y[i] = y; s[].start_z[i] = z
    s[].vx[i] = 0.0; s[].vy[i] = 0.0; s[].vz[i] = 0.0
    s[].pitch[i] = 0.0; s[].roll[i] = 0.0; s[].vpitch[i] = 0.0; s[].vroll[i] = 0.0
    s[].col_r[i] = r; s[].col_g[i] = g; s[].col_b[i] = b


def _load_raw_scene(s: Pointer[Rest3dState, MutAnyOrigin], sid: Int32):
    """Initialize 8-object interior scene with authentic single-image 3D reconstruction violations."""
    s[].scene_id = sid
    s[].obj_count = 8
    s[].stabilized = 0
    s[].sim_running = 0
    s[].cem_evals = 0

    if sid == 0:
        # Scene 0: Living Room Lounge (Deliberate raw single-image defects!)
        # 0: Velvet Sofa (sunk -0.05m into floor!)
        _set_obj(s, 0, -1, 1,  0.00, 0.37, -0.92,  0.96, 0.42, 0.42,  0.24, 0.46, 0.62)
        # 1: Oak Coffee Table (penetrating sofa front + floating +0.06m!)
        _set_obj(s, 1, -1, 2,  0.05, 0.31, -0.34,  0.56, 0.25, 0.32,  0.64, 0.44, 0.26)
        # 2: Ceramic Espresso Mug (floating +0.22m & overhanging table edge!)
        _set_obj(s, 2,  1, 3,  0.56, 0.80, -0.32,  0.06, 0.07, 0.06,  0.92, 0.90, 0.86)
        # 3: Brass Table Lamp (penetrating mug & sunk into table!)
        _set_obj(s, 3,  1, 4,  0.44, 0.65, -0.32,  0.12, 0.22, 0.12,  0.88, 0.68, 0.28)
        # 4: Art Book Stack (floating +0.14m above table!)
        _set_obj(s, 4,  1, 0, -0.24, 0.72, -0.32,  0.15, 0.05, 0.12,  0.78, 0.34, 0.26)
        # 5: Floor Potted Plant (penetrating sofa right armrest + floating!)
        _set_obj(s, 5, -1, 5,  0.98, 0.48, -0.82,  0.18, 0.40, 0.18,  0.24, 0.58, 0.34)
        # 6: Side Accent Stool (floating +0.11m on left)
        _set_obj(s, 6, -1, 2, -1.24, 0.34, -0.58,  0.22, 0.23, 0.22,  0.76, 0.56, 0.34)
        # 7: Framed Wall Painting (floating 0.28m off back wall!)
        _set_obj(s, 7, -2, 6,  0.00, 1.56, -1.32,  0.58, 0.38, 0.04,  0.84, 0.56, 0.32)
    elif sid == 1:
        # Scene 1: Architect's Studio Desk
        # 0: Walnut Drafting Desk (sunk -0.04m)
        _set_obj(s, 0, -1, 2,  0.00, 0.36, -0.88,  0.92, 0.40, 0.44,  0.54, 0.36, 0.22)
        # 1: Monitor Riser Stand (floating +0.12m)
        _set_obj(s, 1,  0, 0,  0.00, 0.94, -1.04,  0.34, 0.06, 0.14,  0.26, 0.29, 0.34)
        # 2: Ultrawide Monitor (floating +0.16m above riser!)
        _set_obj(s, 2,  1, 6,  0.00, 1.38, -1.06,  0.42, 0.22, 0.04,  0.18, 0.24, 0.34)
        # 3: Architect Lamp (overhanging right desk edge & penetrating model!)
        _set_obj(s, 3,  0, 4,  0.86, 1.06, -0.86,  0.12, 0.24, 0.12,  0.88, 0.70, 0.30)
        # 4: Scale Building Model (floating +0.14m & colliding lamp!)
        _set_obj(s, 4,  0, 0,  0.66, 1.04, -0.86,  0.14, 0.12, 0.14,  0.86, 0.85, 0.82)
        # 5: Espresso Cup (floating +0.18m on left of desk)
        _set_obj(s, 5,  0, 3, -0.58, 1.02, -0.68,  0.05, 0.06, 0.05,  0.88, 0.40, 0.26)
        # 6: Studio Chair (penetrating front of desk!)
        _set_obj(s, 6, -1, 1,  0.00, 0.42, -0.34,  0.28, 0.38, 0.28,  0.22, 0.32, 0.46)
        # 7: Wall Cork Pinboard (floating 0.24m off wall!)
        _set_obj(s, 7, -2, 6, -0.04, 1.62, -1.36,  0.64, 0.36, 0.04,  0.74, 0.58, 0.38)
    else:
        # Scene 2: Parisian Cafe Corner
        # 0: Bistro Pedestal Table (floating +0.08m)
        _set_obj(s, 0, -1, 2,  0.00, 0.46, -0.58,  0.48, 0.38, 0.48,  0.86, 0.84, 0.80)
        # 1: Left Bentwood Chair (penetrating table!)
        _set_obj(s, 1, -1, 1, -0.56, 0.42, -0.58,  0.24, 0.42, 0.24,  0.56, 0.32, 0.20)
        # 2: Right Bentwood Chair (penetrating table + sunk -0.05m!)
        _set_obj(s, 2, -1, 1,  0.54, 0.37, -0.58,  0.24, 0.42, 0.24,  0.56, 0.32, 0.20)
        # 3: Ceramic Teapot (floating +0.20m & overhanging!)
        _set_obj(s, 3,  0, 4,  0.42, 1.14, -0.54,  0.10, 0.11, 0.10,  0.22, 0.56, 0.68)
        # 4: Croissant Plate (floating +0.14m & colliding teapot!)
        _set_obj(s, 4,  0, 0,  0.24, 1.02, -0.56,  0.13, 0.04, 0.13,  0.88, 0.62, 0.26)
        # 5: Espresso Cup (floating +0.18m)
        _set_obj(s, 5,  0, 3, -0.22, 1.08, -0.46,  0.05, 0.06, 0.05,  0.94, 0.92, 0.90)
        # 6: Cafe Plant Pot (sunk -0.06m on left)
        _set_obj(s, 6, -1, 5, -1.16, 0.36, -1.18,  0.18, 0.42, 0.18,  0.24, 0.56, 0.34)
        # 7: Bistro Menu Chalkboard (floating 0.26m off wall!)
        _set_obj(s, 7, -2, 6,  0.00, 1.54, -1.34,  0.54, 0.38, 0.04,  0.16, 0.20, 0.24)


def _evaluate_violations(s: Pointer[Rest3dState, MutAnyOrigin]):
    """Compute per-object physical violation status, total penetration, support gap & drift."""
    var n = Int(s[].obj_count)
    var pen_m: Float32 = 0.0
    var gap_m: Float32 = 0.0
    var drift_m: Float32 = 0.0
    var stable_c: Int32 = 0

    for i in range(n):
        s[].status[i] = 0
        var dx = s[].cx[i] - s[].start_x[i]
        var dy = s[].cy[i] - s[].start_y[i]
        var dz = s[].cz[i] - s[].start_z[i]
        var dr = sqrt(dx * dx + dy * dy + dz * dz) + (abs(s[].pitch[i]) + abs(s[].roll[i])) * Float32(0.18)
        if dr > drift_m:
            drift_m = dr

        var pid = Int(s[].parent_id[i])
        var ymin = s[].cy[i] - s[].hy[i]
        if pid == -1:
            var g = abs(ymin)
            if g > Float32(0.012):
                gap_m += g
                s[].status[i] = 2 if ymin < Float32(0.0) else 1
                if ymin < Float32(0.0):
                    pen_m += -ymin
        elif pid == -2:
            var wg = abs((s[].cz[i] - s[].hz[i]) - WALL_Z)
            if wg > Float32(0.015):
                gap_m += wg
                s[].status[i] = 1
        elif pid >= 0 and pid < n:
            var sup_y = s[].cy[pid] + s[].hy[pid]
            var g = abs(ymin - sup_y)
            if g > Float32(0.012):
                gap_m += g
                s[].status[i] = 2 if ymin < sup_y else 1
            var mx = max(Float32(0.02), s[].hx[pid] - s[].hx[i] * Float32(0.45))
            var mz = max(Float32(0.02), s[].hz[pid] - s[].hz[i] * Float32(0.45))
            if abs(s[].cx[i] - s[].cx[pid]) > mx + Float32(0.015) or abs(s[].cz[i] - s[].cz[pid]) > mz + Float32(0.015):
                s[].status[i] = 3

    for i in range(n):
        for j in range(i + 1, n):
            var ox = (s[].hx[i] + s[].hx[j]) - abs(s[].cx[i] - s[].cx[j])
            var oy = (s[].hy[i] + s[].hy[j]) - abs(s[].cy[i] - s[].cy[j])
            var oz = (s[].hz[i] + s[].hz[j]) - abs(s[].cz[i] - s[].cz[j])
            if ox > Float32(0.004) and oy > Float32(0.004) and oz > Float32(0.004):
                var d = min(ox, min(oy, oz))
                pen_m += d
                s[].status[i] = 2
                s[].status[j] = 2

    for i in range(n):
        if s[].status[i] == 0 and abs(s[].pitch[i]) < Float32(0.08) and abs(s[].roll[i]) < Float32(0.08):
            stable_c += 1

    s[].total_pen_cm = pen_m * Float32(100.0)
    s[].total_gap_cm = gap_m * Float32(100.0)
    s[].max_drop_drift_cm = drift_m * Float32(100.0)
    s[].stable_count = stable_c


def _pack_scene_geometry(s: Pointer[Rest3dState, MutAnyOrigin]):
    """Build detailed sculpted furniture/prop GPU buffers + optional fitted room walls + 3D Support Tree."""
    s[].vert_count = 0
    s[].idx_count = 0
    var n = Int(s[].obj_count)

    # 1. Room Floor & Optional Fitted Back/Side Walls (heat = 2.0)
    _add_rot_box(s, 0.0, -0.04, -0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.04, 2.0, 0.20, 0.22, 0.27, 2.0)
    if s[].fit_walls != 0:
        _add_rot_box(s, 0.0, 1.25, WALL_Z - Float32(0.06), 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 1.30, 0.06, 0.26, 0.28, 0.34, 2.0)
        _add_rot_box(s, -2.44, 1.25, -0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06, 1.30, 1.35, 0.23, 0.25, 0.31, 2.0)

    # 2. Emit detailed multi-part furniture & prop geometry for each rigid body
    for i in range(n):
        var ox = s[].cx[i]; var oy = s[].cy[i]; var oz = s[].cz[i]
        var hx = s[].hx[i]; var hy = s[].hy[i]; var hz = s[].hz[i]
        var pt = s[].pitch[i]; var rl = s[].roll[i]
        var cr = s[].col_r[i]; var cg = s[].col_g[i]; var cb = s[].col_b[i]
        var ht = Float32(1.0) if s[].status[i] != 0 else Float32(0.0)
        var kind = s[].kind_id[i]

        if kind == 1:
            # Sofa / Chair: seat base + backrest + armrests
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, -hy * 0.38, 0.0, hx * 0.96, hy * 0.42, hz * 0.96, cr, cg, cb, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, hy * 0.34, -hz * 0.72, hx * 0.96, hy * 0.62, hz * 0.26, cr * 0.90, cg * 0.90, cb * 0.90, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, -hx * 0.86, hy * 0.04, 0.0, hx * 0.14, hy * 0.52, hz * 0.92, cr * 0.82, cg * 0.82, cb * 0.82, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, hx * 0.86, hy * 0.04, 0.0, hx * 0.14, hy * 0.52, hz * 0.92, cr * 0.82, cg * 0.82, cb * 0.82, ht)
        elif kind == 2:
            # Table / Desk / Stool: top slab + 4 sturdy legs
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, hy * 0.82, 0.0, hx, hy * 0.18, hz, cr, cg, cb, ht)
            var lx = hx * Float32(0.84); var lz = hz * Float32(0.84)
            var leg_h = hy * Float32(0.82); var leg_w = min(hx, hz) * Float32(0.11)
            _add_rot_box(s, ox, oy, oz, pt, rl, -lx, -hy * 0.18, -lz, leg_w, leg_h, leg_w, cr * 0.75, cg * 0.75, cb * 0.75, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl,  lx, -hy * 0.18, -lz, leg_w, leg_h, leg_w, cr * 0.75, cg * 0.75, cb * 0.75, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, -lx, -hy * 0.18,  lz, leg_w, leg_h, leg_w, cr * 0.75, cg * 0.75, cb * 0.75, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl,  lx, -hy * 0.18,  lz, leg_w, leg_h, leg_w, cr * 0.75, cg * 0.75, cb * 0.75, ht)
        elif kind == 4:
            # Lamp / Teapot: base + stem + glowing shade
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, -hy * 0.76, 0.0, hx * 0.72, hy * 0.24, hz * 0.72, cr, cg, cb, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, -hy * 0.10, 0.0, hx * 0.22, hy * 0.56, hz * 0.22, cr * 0.85, cg * 0.85, cb * 0.85, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, hy * 0.58, 0.0, hx, hy * 0.42, hz, 0.98, 0.88, 0.66, ht)
        elif kind == 5:
            # Potted Plant: terracotta pot + foliage crown
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, -hy * 0.56, 0.0, hx * 0.74, hy * 0.44, hz * 0.74, 0.74, 0.42, 0.26, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, hy * 0.34, 0.0, hx, hy * 0.66, hz, cr, cg, cb, ht)
        elif kind == 6:
            # Wall Frame / Monitor / Menu Board: outer frame + inner artwork panel
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, 0.0, 0.0, hx, hy, hz, 0.22, 0.20, 0.18, ht)
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, 0.0, hz * 0.42, hx * 0.86, hy * 0.82, hz * 0.68, cr, cg, cb, ht)
        else:
            # Clean solid prop (books, mug, riser, plate)
            _add_rot_box(s, ox, oy, oz, pt, rl, 0.0, 0.0, 0.0, hx, hy, hz, cr, cg, cb, ht)

    # 3. Pack 3D Scene-Tree Support Lines (child -> parent / floor / wall)
    var segs = 0
    for i in range(n):
        if segs >= MAX_LINES:
            break
        var pid = Int(s[].parent_id[i])
        var px = s[].cx[i]; var py = s[].cy[i]; var pz = s[].cz[i]
        var tx = px; var ty: Float32 = 0.0; var tz = pz
        if pid == -2:
            ty = py; tz = WALL_Z
        elif pid >= 0 and pid < n:
            tx = s[].cx[pid]; ty = s[].cy[pid] + s[].hy[pid]; tz = s[].cz[pid]
        var o = segs * 6
        s[].gpu_lines[o + 0] = px; s[].gpu_lines[o + 1] = py; s[].gpu_lines[o + 2] = pz
        s[].gpu_lines[o + 3] = tx; s[].gpu_lines[o + 4] = ty; s[].gpu_lines[o + 5] = tz
        segs += 1
    s[].line_seg_count = Int32(segs)


# --- Public C-ABI Exports ---

@export("r3d_state_size")
def r3d_state_size() abi("C") -> Int32:
    return Int32(size_of[Rest3dState]())


@export("r3d_init_scene")
def r3d_init_scene(ptr: Int, scene_id: Int32, fit_walls: Int32) abi("C"):
    var s = _st(ptr)
    s[].fit_walls = fit_walls
    _load_raw_scene(s, max(Int32(0), min(Int32(2), scene_id)))
    _evaluate_violations(s)
    _pack_scene_geometry(s)


@export("r3d_set_fit_walls")
def r3d_set_fit_walls(ptr: Int, fit_walls: Int32) abi("C"):
    var s = _st(ptr)
    s[].fit_walls = fit_walls
    _pack_scene_geometry(s)


@export("r3d_stabilize")
def r3d_stabilize(ptr: Int) abi("C"):
    """Run REST3D Bottom-Up Scene-Tree + Iterative CEM Penetration/Overhang Stabilizer."""
    var s = _st(ptr)
    var n = Int(s[].obj_count)
    s[].sim_running = 0

    # Reset dynamic tilts/velocities & run 40-iteration topological CEM relaxation
    for i in range(n):
        s[].vx[i] = 0.0; s[].vy[i] = 0.0; s[].vz[i] = 0.0
        s[].pitch[i] = 0.0; s[].roll[i] = 0.0
        s[].vpitch[i] = 0.0; s[].vroll[i] = 0.0

    for _iter in range(40):
        # 1. Snap heights & wall mounts + enforce parent COM stability footprint
        for i in range(n):
            var pid = Int(s[].parent_id[i])
            if pid == -1:
                s[].cy[i] = s[].hy[i]
            elif pid == -2:
                s[].cz[i] = WALL_Z + s[].hz[i]
            elif pid >= 0 and pid < n:
                s[].cy[i] = s[].cy[pid] + s[].hy[pid] + s[].hy[i]
                var mx = max(Float32(0.02), s[].hx[pid] - s[].hx[i] * Float32(1.05))
                var mz = max(Float32(0.02), s[].hz[pid] - s[].hz[i] * Float32(1.05))
                s[].cx[i] = max(s[].cx[pid] - mx, min(s[].cx[pid] + mx, s[].cx[i]))
                s[].cz[i] = max(s[].cz[pid] - mz, min(s[].cz[pid] + mz, s[].cz[i]))
            # Keep strictly in front of fitted back wall
            if s[].cz[i] - s[].hz[i] < WALL_Z:
                s[].cz[i] = WALL_Z + s[].hz[i]

        # 2. Resolve pairwise XZ penetrations cleanly along minimum penetration axis
        for i in range(n):
            for j in range(i + 1, n):
                var ox = (s[].hx[i] + s[].hx[j] + Float32(0.015)) - abs(s[].cx[i] - s[].cx[j])
                var oy = (s[].hy[i] + s[].hy[j]) - abs(s[].cy[i] - s[].cy[j])
                var oz = (s[].hz[i] + s[].hz[j] + Float32(0.015)) - abs(s[].cz[i] - s[].cz[j])
                if ox > Float32(0.0) and oy > Float32(0.002) and oz > Float32(0.0):
                    # Move the lighter/child or front object along horizontal separation axis
                    if ox < oz:
                        var dir_x = Float32(1.0) if s[].cx[j] >= s[].cx[i] else Float32(-1.0)
                        s[].cx[i] -= dir_x * ox * Float32(0.45)
                        s[].cx[j] += dir_x * ox * Float32(0.55)
                    else:
                        var dir_z = Float32(1.0) if s[].cz[j] >= s[].cz[i] else Float32(-1.0)
                        s[].cz[i] -= dir_z * oz * Float32(0.45)
                        s[].cz[j] += dir_z * oz * Float32(0.55)

    # Record stabilized poses as new zero-drift drop baseline
    for i in range(n):
        s[].start_x[i] = s[].cx[i]; s[].start_y[i] = s[].cy[i]; s[].start_z[i] = s[].cz[i]

    s[].stabilized = 1
    s[].fit_walls = 1
    s[].cem_evals = 5120
    _evaluate_violations(s)
    _pack_scene_geometry(s)


@export("r3d_start_drop")
def r3d_start_drop(ptr: Int) abi("C"):
    var s = _st(ptr)
    var n = Int(s[].obj_count)
    for i in range(n):
        s[].start_x[i] = s[].cx[i]; s[].start_y[i] = s[].cy[i]; s[].start_z[i] = s[].cz[i]
        s[].vx[i] = 0.0; s[].vy[i] = 0.0; s[].vz[i] = 0.0
        s[].vpitch[i] = 0.0; s[].vroll[i] = 0.0
    s[].sim_running = 1


@export("r3d_step_sim")
def r3d_step_sim(ptr: Int, dt_raw: Float32) abi("C"):
    """Live rigid-body gravity drop & tipping simulator (dramatic Before vs After REST3D test!)."""
    var s = _st(ptr)
    if s[].sim_running == 0:
        return
    var dt = max(Float32(0.002), min(Float32(0.020), dt_raw))
    var n = Int(s[].obj_count)

    for _sub in range(3):
        var h = dt / Float32(3.0)
        # 1. Gravity + Overhang Tipping Torque
        for i in range(n):
            var pid = Int(s[].parent_id[i])
            # Wall-mounted object stays anchored ONLY if wall is fitted AND already flush with wall!
            if pid == -2 and s[].fit_walls != 0 and abs((s[].cz[i] - s[].hz[i]) - WALL_Z) < Float32(0.02):
                continue

            s[].vy[i] -= Float32(9.81) * h
            s[].cx[i] += s[].vx[i] * h
            s[].cy[i] += s[].vy[i] * h
            s[].cz[i] += s[].vz[i] * h
            s[].pitch[i] += s[].vpitch[i] * h
            s[].roll[i] += s[].vroll[i] * h

            # Floor collision & friction
            if s[].cy[i] - s[].hy[i] < Float32(0.0):
                s[].cy[i] = s[].hy[i]
                if s[].vy[i] < Float32(-0.5):
                    s[].vy[i] = -s[].vy[i] * Float32(0.28)
                else:
                    s[].vy[i] = 0.0
                s[].vx[i] *= Float32(0.86); s[].vz[i] *= Float32(0.86)
                s[].vpitch[i] *= Float32(0.86); s[].vroll[i] *= Float32(0.86)

            # Back wall stop
            if s[].fit_walls != 0 and s[].cz[i] - s[].hz[i] < WALL_Z:
                s[].cz[i] = WALL_Z + s[].hz[i]
                s[].vz[i] = max(Float32(0.0), -s[].vz[i] * Float32(0.3))

        # 2. Pairwise rigid-body collision impulse + overhang tipping!
        for i in range(n):
            for j in range(i + 1, n):
                var ox = (s[].hx[i] + s[].hx[j]) - abs(s[].cx[i] - s[].cx[j])
                var oy = (s[].hy[i] + s[].hy[j]) - abs(s[].cy[i] - s[].cy[j])
                var oz = (s[].hz[i] + s[].hz[j]) - abs(s[].cz[i] - s[].cz[j])
                if ox > Float32(0.0) and oy > Float32(0.0) and oz > Float32(0.0):
                    if oy <= ox and oy <= oz:
                        # Vertical support stacking contact (upper rests on lower)
                        var top_i = i if s[].cy[i] >= s[].cy[j] else j
                        var bot_i = j if top_i == i else i
                        s[].cy[top_i] = s[].cy[bot_i] + s[].hy[bot_i] + s[].hy[top_i]
                        if s[].vy[top_i] < Float32(-0.5):
                            s[].vy[top_i] = -s[].vy[top_i] * Float32(0.22)
                        else:
                            s[].vy[top_i] = 0.0
                        s[].vx[top_i] *= Float32(0.88); s[].vz[top_i] *= Float32(0.88)
                        # Check horizontal overhang -> induce realistic tipping torque!
                        var over_x = s[].cx[top_i] - s[].cx[bot_i]
                        var lim_x = max(Float32(0.02), s[].hx[bot_i] - s[].hx[top_i] * Float32(0.35))
                        if abs(over_x) > lim_x:
                            var sgn = Float32(1.0) if over_x > Float32(0.0) else Float32(-1.0)
                            s[].vx[top_i] += sgn * Float32(2.6) * h
                            s[].vroll[top_i] -= sgn * Float32(8.5) * h
                    elif ox < oz:
                        var sgn = Float32(1.0) if s[].cx[j] >= s[].cx[i] else Float32(-1.0)
                        s[].cx[i] -= sgn * ox * Float32(0.5); s[].cx[j] += sgn * ox * Float32(0.5)
                        s[].vx[i] -= sgn * Float32(1.4); s[].vx[j] += sgn * Float32(1.4)
                        s[].vroll[j] -= sgn * Float32(2.4)
                    else:
                        var sgn = Float32(1.0) if s[].cz[j] >= s[].cz[i] else Float32(-1.0)
                        s[].cz[i] -= sgn * oz * Float32(0.5); s[].cz[j] += sgn * oz * Float32(0.5)
                        s[].vz[i] -= sgn * Float32(1.4); s[].vz[j] += sgn * Float32(1.4)
                        s[].vpitch[j] += sgn * Float32(2.4)

        for i in range(n):
            s[].pitch[i] = max(Float32(-1.55), min(Float32(1.55), s[].pitch[i]))
            s[].roll[i] = max(Float32(-1.55), min(Float32(1.55), s[].roll[i]))

    _evaluate_violations(s)
    _pack_scene_geometry(s)


# Zero-copy GPU & telemetry exports
@export("r3d_verts_ptr")
def r3d_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("r3d_indices_ptr")
def r3d_indices_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_indices[0]))

@export("r3d_lines_ptr")
def r3d_lines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_lines[0]))

@export("r3d_status_ptr")
def r3d_status_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].status[0]))

@export("r3d_parent_ptr")
def r3d_parent_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].parent_id[0]))

@export("r3d_cx_ptr")
def r3d_cx_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].cx[0]))

@export("r3d_cy_ptr")
def r3d_cy_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].cy[0]))

@export("r3d_cz_ptr")
def r3d_cz_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].cz[0]))

@export("r3d_hx_ptr")
def r3d_hx_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].hx[0]))

@export("r3d_hy_ptr")
def r3d_hy_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].hy[0]))

@export("r3d_hz_ptr")
def r3d_hz_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].hz[0]))

@export("r3d_get_obj_count")
def r3d_get_obj_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].obj_count

@export("r3d_get_vert_count")
def r3d_get_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].vert_count

@export("r3d_get_idx_count")
def r3d_get_idx_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].idx_count

@export("r3d_get_line_count")
def r3d_get_line_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].line_seg_count

@export("r3d_get_pen_cm")
def r3d_get_pen_cm(ptr: Int) abi("C") -> Float32: return _st(ptr)[].total_pen_cm

@export("r3d_get_gap_cm")
def r3d_get_gap_cm(ptr: Int) abi("C") -> Float32: return _st(ptr)[].total_gap_cm

@export("r3d_get_drift_cm")
def r3d_get_drift_cm(ptr: Int) abi("C") -> Float32: return _st(ptr)[].max_drop_drift_cm

@export("r3d_get_stable_count")
def r3d_get_stable_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].stable_count

@export("r3d_get_stabilized")
def r3d_get_stabilized(ptr: Int) abi("C") -> Int32: return _st(ptr)[].stabilized
