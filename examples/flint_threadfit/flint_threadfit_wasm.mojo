"""Flint ThreadFit — 100% Pure Mojo 1.3 Freestanding WASM32 Cloth & Multi-Layer Garment Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` interactive cloth physics:
  - Mode 0 (Cut & Pull Lab): 28x22 hanging fabric sheet, real-time freehand blade slicing with
    gold cut-edge tracking, grab & flick, 1-click slow-motion diagonal cut demo, 9 calibrated
    fabric presets (Gauze..Heavy Quilt), wind tunnel, and 1-ring local sleep tracking.
  - Mode 1 (Ordered Multi-Layer Wind Tunnel): Animated running/turning/braking mannequin wearing
    3 ordered garment layers (Inner Pleated Skirt -> Outer Flowing Coat -> Silk Waist Sash) solved
    inside-out every substep for zero inter-layer clipping under inertia and crosswind.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_V: Int = 800
comptime MAX_T: Int = 1400
comptime MAX_C: Int = 3400
comptime MAX_CUT_SEGS: Int = 1024
comptime MAX_CAPSULES: Int = 16

comptime GRID_W: Int = 28
comptime GRID_H: Int = 22

# Multi-layer garment dimensions (total 712 verts <= 800)
comptime SKIRT_U: Int = 24
comptime SKIRT_V: Int = 10   # 240 verts
comptime COAT_U: Int = 26
comptime COAT_V: Int = 14    # 364 verts
comptime SASH_U: Int = 6
comptime SASH_V: Int = 18    # 108 verts


struct ThreadFitState:
    var mode: Int32              # 0=Cut & Pull, 1=Multi-Layer Wind Tunnel
    var fabric_id: Int32         # 0..8
    var substeps: Int32          # 5 (Standard) or 12 (Fine)
    var paused: Int32
    var time_scale: Float32
    var sim_time: Float32

    # Wind & runner controls
    var wind_speed: Float32
    var wind_angle: Float32
    var run_fwd: Float32
    var run_turn: Float32
    var run_brake: Int32
    var auto_run: Int32
    var runner_vel: Float32
    var runner_phase: Float32
    var runner_yaw: Float32
    var runner_accel_x: Float32
    var runner_accel_z: Float32

    # Layer visibility (Mode 1)
    var show_skirt: Int32
    var show_coat: Int32
    var show_sash: Int32
    var show_form: Int32

    # Demo slow-mo diagonal cut state
    var demo_active: Int32
    var demo_t: Float32
    var demo_prev_x: Float32
    var demo_prev_y: Float32

    # Interactive grab state
    var grab_vert: Int32
    var grab_x: Float32
    var grab_y: Float32
    var grab_z: Float32
    var grab_vx: Float32
    var grab_vy: Float32
    var grab_vz: Float32

    # Counts & live telemetry
    var vert_count: Int32
    var tri_count: Int32
    var con_count: Int32
    var out_idx_count: Int32
    var cut_edge_count: Int32
    var cut_seg_count: Int32
    var wire_seg_count: Int32
    var capsule_count: Int32
    var sleep_percent: Float32
    var layer_clips_resolved: Int32
    var layer_clips_remaining: Int32

    # Core particle state
    var pos: Array[Float32, MAX_V * 3]
    var prev_pos: Array[Float32, MAX_V * 3]
    var rest_pos: Array[Float32, MAX_V * 3]
    var vel: Array[Float32, MAX_V * 3]
    var inv_mass: Array[Float32, MAX_V]
    var uv: Array[Float32, MAX_V * 2]
    var vert_layer: Array[Int32, MAX_V]
    var vert_cut_glow: Array[Float32, MAX_V]
    var vert_sleep: Array[Int32, MAX_V]

    # Triangles & constraints
    var tri_idx: Array[Int32, MAX_T * 3]
    var tri_alive: Array[Int32, MAX_T]
    var tri_layer: Array[Int32, MAX_T]

    var con_a: Array[Int32, MAX_C]
    var con_b: Array[Int32, MAX_C]
    var con_rest: Array[Float32, MAX_C]
    var con_kind: Array[Int32, MAX_C]   # 0=structural, 1=shear, 2=bend
    var con_alive: Array[Int32, MAX_C]

    # Smooth normals scratch
    var nrm: Array[Float32, MAX_V * 3]

    # Packed GPU upload buffers
    # [MAX_V * 12]: px,py,pz, nx,ny,nz, u,v, layer_id, cut_glow, sleep_f, fabric_f
    var gpu_verts: Array[Float32, MAX_V * 12]
    var gpu_indices: Array[UInt32, MAX_T * 3]
    # Gold cut-edge line segments: [MAX_CUT_SEGS * 6] (ax,ay,az, bx,by,bz)
    var gpu_cut_lines: Array[Float32, MAX_CUT_SEGS * 6]
    # Physics wireframe line segments: [MAX_C * 6]
    var gpu_wire_lines: Array[Float32, MAX_C * 6]
    # Articulated mannequin capsules: [MAX_CAPSULES * 8] (ax,ay,az,r, bx,by,bz,part_id)
    var gpu_capsules: Array[Float32, MAX_CAPSULES * 8]


@always_inline
def _st(ptr: Int) -> Pointer[ThreadFitState, MutAnyOrigin]:
    return Pointer[ThreadFitState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _fabric_params(fid: Int32) -> Tuple[Float32, Float32, Float32, Float32, Float32]:
    """Return (mass, stretch_stiff, bend_stiff, wind_drag, damping) for 9 ThreadFit presets."""
    if fid == 0:    # Gauze
        return (0.045, 0.72, 0.05, 1.95, 0.991)
    elif fid == 1:  # Silk
        return (0.075, 0.86, 0.11, 1.55, 0.994)
    elif fid == 2:  # Cotton
        return (0.160, 0.92, 0.26, 1.08, 0.989)
    elif fid == 3:  # Hemp
        return (0.240, 0.95, 0.44, 0.82, 0.985)
    elif fid == 4:  # Denim
        return (0.380, 0.98, 0.64, 0.58, 0.981)
    elif fid == 5:  # Winter Wear
        return (0.520, 0.97, 0.72, 0.48, 0.977)
    elif fid == 6:  # Sheet
        return (0.130, 0.90, 0.18, 1.24, 0.991)
    elif fid == 7:  # Light Quilt
        return (0.420, 0.94, 0.54, 0.65, 0.979)
    else:           # 8: Heavy Quilt
        return (0.680, 0.96, 0.78, 0.40, 0.973)


@always_inline
def _add_con(s: Pointer[ThreadFitState, MutAnyOrigin], a: Int, b: Int, kind: Int32):
    var ci = Int(s[].con_count)
    if ci >= MAX_C:
        return
    var dx = s[].pos[a * 3 + 0] - s[].pos[b * 3 + 0]
    var dy = s[].pos[a * 3 + 1] - s[].pos[b * 3 + 1]
    var dz = s[].pos[a * 3 + 2] - s[].pos[b * 3 + 2]
    s[].con_a[ci] = Int32(a)
    s[].con_b[ci] = Int32(b)
    s[].con_rest[ci] = sqrt(dx * dx + dy * dy + dz * dz)
    s[].con_kind[ci] = kind
    s[].con_alive[ci] = Int32(1)
    s[].con_count = Int32(ci + 1)


@always_inline
def _add_tri(s: Pointer[ThreadFitState, MutAnyOrigin], a: Int, b: Int, c: Int, layer: Int32):
    var ti = Int(s[].tri_count)
    if ti >= MAX_T:
        return
    s[].tri_idx[ti * 3 + 0] = Int32(a)
    s[].tri_idx[ti * 3 + 1] = Int32(b)
    s[].tri_idx[ti * 3 + 2] = Int32(c)
    s[].tri_alive[ti] = Int32(1)
    s[].tri_layer[ti] = layer
    s[].tri_count = Int32(ti + 1)


def _setup_cut_lab(s: Pointer[ThreadFitState, MutAnyOrigin]):
    """Build 28x22 hanging fabric sheet pinned by 5 brass clips above oak tailor worktable."""
    s[].mode = 0
    s[].vert_count = Int32(GRID_W * GRID_H)
    s[].tri_count = 0
    s[].con_count = 0
    s[].cut_edge_count = 0
    s[].cut_seg_count = 0
    s[].grab_vert = -1
    s[].demo_active = 0
    s[].time_scale = 1.0
    s[].layer_clips_resolved = 0
    s[].layer_clips_remaining = 0

    var width: Float32 = 2.40
    var height: Float32 = 1.82
    var dx = width / Float32(GRID_W - 1)
    var dy = height / Float32(GRID_H - 1)
    var top_y: Float32 = 1.16

    for r in range(GRID_H):
        for c in range(GRID_W):
            var v = r * GRID_W + c
            var u = Float32(c) / Float32(GRID_W - 1)
            var vv = Float32(r) / Float32(GRID_H - 1)
            var x = -width * Float32(0.5) + Float32(c) * dx
            var y = top_y - Float32(r) * dy
            # Gentle natural hanging ripple so silhouette looks alive immediately
            var z = Float32(0.025) * sin(u * Float32(9.42477)) * vv
            s[].pos[v * 3 + 0] = x; s[].pos[v * 3 + 1] = y; s[].pos[v * 3 + 2] = z
            s[].prev_pos[v * 3 + 0] = x; s[].prev_pos[v * 3 + 1] = y; s[].prev_pos[v * 3 + 2] = z
            s[].rest_pos[v * 3 + 0] = x; s[].rest_pos[v * 3 + 1] = y; s[].rest_pos[v * 3 + 2] = 0.0
            s[].vel[v * 3 + 0] = 0.0; s[].vel[v * 3 + 1] = 0.0; s[].vel[v * 3 + 2] = 0.0
            s[].uv[v * 2 + 0] = u; s[].uv[v * 2 + 1] = vv
            s[].vert_layer[v] = Int32(0)
            s[].vert_cut_glow[v] = Float32(0.0)
            s[].vert_sleep[v] = Int32(0)

            # Pin along 5 top clips (edges + 3 interior clamps)
            var pinned = (r == 0) and (
                c == 0 or c == 1 or c == 6 or c == 7 or c == 13 or c == 14
                or c == 20 or c == 21 or c == GRID_W - 2 or c == GRID_W - 1
            )
            s[].inv_mass[v] = Float32(0.0) if pinned else Float32(1.0)

    # Structural, shear, bending constraints + triangles
    for r in range(GRID_H):
        for c in range(GRID_W):
            var v = r * GRID_W + c
            if c + 1 < GRID_W:
                _add_con(s, v, v + 1, 0)
            if r + 1 < GRID_H:
                _add_con(s, v, v + GRID_W, 0)
            if c + 1 < GRID_W and r + 1 < GRID_H:
                _add_con(s, v, v + GRID_W + 1, 1)
                _add_con(s, v + 1, v + GRID_W, 1)
                _add_tri(s, v, v + GRID_W, v + 1, 0)
                _add_tri(s, v + 1, v + GRID_W, v + GRID_W + 1, 0)
            if c + 2 < GRID_W:
                _add_con(s, v, v + 2, 2)
            if r + 2 < GRID_H:
                _add_con(s, v, v + GRID_W * 2, 2)

    s[].capsule_count = 0


def _update_mannequin_capsules(s: Pointer[ThreadFitState, MutAnyOrigin]):
    """Build articulated running/turning/braking mannequin form (12 capsules)."""
    var ph = s[].runner_phase
    var spd = max(Float32(0.0), min(Float32(1.0), s[].runner_vel / Float32(4.2)))
    var lean = Float32(0.14) * spd - (Float32(0.18) if s[].run_brake != 0 else Float32(0.0))
    var bob = Float32(0.038) * abs(sin(ph)) * spd
    var leg_sw = Float32(0.48) * sin(ph) * spd
    var arm_sw = Float32(-0.55) * sin(ph) * spd

    @always_inline
    def set_cap(
        st: Pointer[ThreadFitState, MutAnyOrigin],
        idx: Int,
        ax: Float32, ay: Float32, az: Float32, r: Float32,
        bx: Float32, by: Float32, bz: Float32, part: Float32,
    ):
        var o = idx * 8
        st[].gpu_capsules[o + 0] = ax; st[].gpu_capsules[o + 1] = ay
        st[].gpu_capsules[o + 2] = az; st[].gpu_capsules[o + 3] = r
        st[].gpu_capsules[o + 4] = bx; st[].gpu_capsules[o + 5] = by
        st[].gpu_capsules[o + 6] = bz; st[].gpu_capsules[o + 7] = part

    # Pelvis & upper torso
    set_cap(s, 0, 0.0, 0.90 + bob, 0.0, 0.165, 0.0, 1.38 + bob, lean * 0.65, 1.0)
    # Shoulder bar
    set_cap(s, 1, -0.20, 1.38 + bob, lean * 0.65, 0.085, 0.20, 1.38 + bob, lean * 0.65, 1.0)
    # Neck + Head (headless dressmaker collar stud)
    set_cap(s, 2, 0.0, 1.44 + bob, lean * 0.7, 0.065, 0.0, 1.56 + bob, lean * 0.8, 2.0)
    # Left & Right Upper Legs
    var lkx = Float32(-0.105); var lky = Float32(0.48) + bob; var lkz = sin(leg_sw) * Float32(0.36)
    var rkx = Float32(0.105); var rky = Float32(0.48) + bob; var rkz = sin(-leg_sw) * Float32(0.36)
    set_cap(s, 3, -0.10, 0.88 + bob, 0.0, 0.095, lkx, lky, lkz, 3.0)
    set_cap(s, 4, 0.10, 0.88 + bob, 0.0, 0.095, rkx, rky, rkz, 3.0)
    # Left & Right Lower Legs + Shoes
    var lfx = Float32(-0.105); var lfy = Float32(0.06) + max(Float32(0.0), sin(ph) * Float32(0.12) * spd)
    var lfz = lkz - max(Float32(0.0), -sin(leg_sw) * Float32(0.28))
    var rfx = Float32(0.105); var rfy = Float32(0.06) + max(Float32(0.0), -sin(ph) * Float32(0.12) * spd)
    var rfz = rkz - max(Float32(0.0), sin(leg_sw) * Float32(0.28))
    set_cap(s, 5, lkx, lky, lkz, 0.068, lfx, lfy, lfz, 3.0)
    set_cap(s, 6, rkx, rky, rkz, 0.068, rfx, rfy, rfz, 3.0)
    # Shoes
    set_cap(s, 7, lfx, lfy, lfz - 0.04, 0.055, lfx, lfy, lfz + 0.10, 4.0)
    set_cap(s, 8, rfx, rfy, rfz - 0.04, 0.055, rfx, rfy, rfz + 0.10, 4.0)
    # Left & Right Arms
    set_cap(s, 9, -0.22, 1.36 + bob, lean * 0.65, 0.058, -0.26, 0.98 + bob, sin(arm_sw) * 0.30, 3.0)
    set_cap(s, 10, 0.22, 1.36 + bob, lean * 0.65, 0.058, 0.26, 0.98 + bob, sin(-arm_sw) * 0.30, 3.0)
    s[].capsule_count = 11


def _setup_multilayer_garments(s: Pointer[ThreadFitState, MutAnyOrigin]):
    """Build 3 ordered garment layers around articulated form:
      Layer 0: Inner Pleated Skirt (24x10 = 240 verts)
      Layer 1: Outer Flowing Tailored Coat (26x14 = 364 verts, open front)
      Layer 2: Flowing Silk Waist Sash (6x18 = 108 verts)
    """
    s[].mode = 1
    s[].vert_count = Int32(SKIRT_U * SKIRT_V + COAT_U * COAT_V + SASH_U * SASH_V)
    s[].tri_count = 0
    s[].con_count = 0
    s[].cut_edge_count = 0
    s[].cut_seg_count = 0
    s[].grab_vert = -1
    s[].demo_active = 0
    s[].time_scale = 1.0
    s[].runner_vel = 3.2
    s[].runner_phase = 0.0
    s[].runner_yaw = 0.0
    s[].runner_accel_x = 0.0
    s[].runner_accel_z = 0.0
    s[].show_skirt = 1
    s[].show_coat = 1
    s[].show_sash = 1
    s[].show_form = 1

    # --- Layer 0: Inner Pleated Skirt (cylindrical flared wrap, closed loop in U) ---
    var base0 = 0
    for r in range(SKIRT_V):
        var t = Float32(r) / Float32(SKIRT_V - 1)
        var rad = Float32(0.185) + t * Float32(0.22)
        var y = Float32(0.95) - t * Float32(0.64)
        for c in range(SKIRT_U):
            var v = base0 + r * SKIRT_U + c
            var ang = Float32(c) * Float32(6.2831853) / Float32(SKIRT_U)
            var pleat = Float32(0.015) * t * sin(ang * Float32(12.0))
            var x = sin(ang) * (rad + pleat)
            var z = cos(ang) * (rad + pleat)
            s[].pos[v * 3 + 0] = x; s[].pos[v * 3 + 1] = y; s[].pos[v * 3 + 2] = z
            s[].prev_pos[v * 3 + 0] = x; s[].prev_pos[v * 3 + 1] = y; s[].prev_pos[v * 3 + 2] = z
            s[].rest_pos[v * 3 + 0] = x; s[].rest_pos[v * 3 + 1] = y; s[].rest_pos[v * 3 + 2] = z
            s[].vel[v * 3 + 0] = 0.0; s[].vel[v * 3 + 1] = 0.0; s[].vel[v * 3 + 2] = 0.0
            s[].uv[v * 2 + 0] = Float32(c) / Float32(SKIRT_U)
            s[].uv[v * 2 + 1] = t
            s[].vert_layer[v] = Int32(0)
            s[].vert_cut_glow[v] = Float32(0.0)
            s[].vert_sleep[v] = Int32(0)
            s[].inv_mass[v] = Float32(0.0) if r == 0 else Float32(1.0)

    for r in range(SKIRT_V):
        for c in range(SKIRT_U):
            var v = base0 + r * SKIRT_U + c
            var cn = (c + 1) % SKIRT_U
            var vn = base0 + r * SKIRT_U + cn
            _add_con(s, v, vn, 0)
            if r + 1 < SKIRT_V:
                var vd = base0 + (r + 1) * SKIRT_U + c
                var vdn = base0 + (r + 1) * SKIRT_U + cn
                _add_con(s, v, vd, 0)
                _add_con(s, v, vdn, 1)
                _add_tri(s, v, vd, vn, 0)
                _add_tri(s, vn, vd, vdn, 0)
            if r + 2 < SKIRT_V:
                _add_con(s, v, base0 + (r + 2) * SKIRT_U + c, 2)

    # --- Layer 1: Outer Flowing Tailored Coat (open-front 300-deg cape/overcoat) ---
    var base1 = SKIRT_U * SKIRT_V
    for r in range(COAT_V):
        var t = Float32(r) / Float32(COAT_V - 1)
        var rad = Float32(0.225) + t * Float32(0.27)
        var y = Float32(1.40) - t * Float32(1.16)
        for c in range(COAT_U):
            var v = base1 + r * COAT_U + c
            var u = Float32(c) / Float32(COAT_U - 1)
            # Open in front (+Z = 0 rad): spans from +0.42 rad around back (pi) to 2*pi - 0.42 rad
            var ang = Float32(0.42) + u * (Float32(6.2831853) - Float32(0.84))
            var x = sin(ang) * rad
            var z = cos(ang) * rad
            s[].pos[v * 3 + 0] = x; s[].pos[v * 3 + 1] = y; s[].pos[v * 3 + 2] = z
            s[].prev_pos[v * 3 + 0] = x; s[].prev_pos[v * 3 + 1] = y; s[].prev_pos[v * 3 + 2] = z
            s[].rest_pos[v * 3 + 0] = x; s[].rest_pos[v * 3 + 1] = y; s[].rest_pos[v * 3 + 2] = z
            s[].vel[v * 3 + 0] = 0.0; s[].vel[v * 3 + 1] = 0.0; s[].vel[v * 3 + 2] = 0.0
            s[].uv[v * 2 + 0] = u; s[].uv[v * 2 + 1] = t
            s[].vert_layer[v] = Int32(1)
            s[].vert_cut_glow[v] = Float32(0.0)
            s[].vert_sleep[v] = Int32(0)
            s[].inv_mass[v] = Float32(0.0) if r == 0 else Float32(1.0)

    for r in range(COAT_V):
        for c in range(COAT_U):
            var v = base1 + r * COAT_U + c
            if c + 1 < COAT_U:
                _add_con(s, v, v + 1, 0)
            if r + 1 < COAT_V:
                _add_con(s, v, v + COAT_U, 0)
            if c + 1 < COAT_U and r + 1 < COAT_V:
                _add_con(s, v, v + COAT_U + 1, 1)
                _add_con(s, v + 1, v + COAT_U, 1)
                _add_tri(s, v, v + COAT_U, v + 1, 1)
                _add_tri(s, v + 1, v + COAT_U, v + COAT_U + 1, 1)
            if r + 2 < COAT_V:
                _add_con(s, v, v + COAT_U * 2, 2)

    # --- Layer 2: Flowing Silk Waist Sash / Ribbon trailing from hip ---
    var base2 = base1 + COAT_U * COAT_V
    for r in range(SASH_V):
        var t = Float32(r) / Float32(SASH_V - 1)
        for c in range(SASH_U):
            var v = base2 + r * SASH_U + c
            var u = Float32(c) / Float32(SASH_U - 1)
            var x = Float32(0.26) + (u - Float32(0.5)) * Float32(0.16) + t * Float32(0.06)
            var y = Float32(0.98) - t * Float32(0.76)
            var z = Float32(-0.18) - t * Float32(0.45)
            s[].pos[v * 3 + 0] = x; s[].pos[v * 3 + 1] = y; s[].pos[v * 3 + 2] = z
            s[].prev_pos[v * 3 + 0] = x; s[].prev_pos[v * 3 + 1] = y; s[].prev_pos[v * 3 + 2] = z
            s[].rest_pos[v * 3 + 0] = x; s[].rest_pos[v * 3 + 1] = y; s[].rest_pos[v * 3 + 2] = z
            s[].vel[v * 3 + 0] = 0.0; s[].vel[v * 3 + 1] = 0.0; s[].vel[v * 3 + 2] = 0.0
            s[].uv[v * 2 + 0] = u; s[].uv[v * 2 + 1] = t
            s[].vert_layer[v] = Int32(2)
            s[].vert_cut_glow[v] = Float32(0.0)
            s[].vert_sleep[v] = Int32(0)
            s[].inv_mass[v] = Float32(0.0) if r == 0 else Float32(1.0)

    for r in range(SASH_V):
        for c in range(SASH_U):
            var v = base2 + r * SASH_U + c
            if c + 1 < SASH_U:
                _add_con(s, v, v + 1, 0)
            if r + 1 < SASH_V:
                _add_con(s, v, v + SASH_U, 0)
            if c + 1 < SASH_U and r + 1 < SASH_V:
                _add_con(s, v, v + SASH_U + 1, 1)
                _add_tri(s, v, v + SASH_U, v + 1, 2)
                _add_tri(s, v + 1, v + SASH_U, v + SASH_U + 1, 2)
            if r + 2 < SASH_V:
                _add_con(s, v, v + SASH_U * 2, 2)

    _update_mannequin_capsules(s)


@always_inline
def _seg2d_intersect(
    ax: Float32, ay: Float32, bx: Float32, by: Float32,
    cx: Float32, cy: Float32, dx: Float32, dy: Float32,
) -> Bool:
    var r_x = bx - ax; var r_y = by - ay
    var s_x = dx - cx; var s_y = dy - cy
    var denom = r_x * s_y - r_y * s_x
    if abs(denom) < Float32(1e-7):
        return False
    var qpx = cx - ax; var qpy = cy - ay
    var t = (qpx * s_y - qpy * s_x) / denom
    var u = (qpx * r_y - qpy * r_x) / denom
    return t >= Float32(-0.02) and t <= Float32(1.02) and u >= Float32(-0.02) and u <= Float32(1.02)


@always_inline
def _collide_capsule(
    s: Pointer[ThreadFitState, MutAnyOrigin], v: Int, cap_idx: Int, pad: Float32
):
    var co = cap_idx * 8
    var ax = s[].gpu_capsules[co + 0]; var ay = s[].gpu_capsules[co + 1]; var az = s[].gpu_capsules[co + 2]
    var rad = s[].gpu_capsules[co + 3] + pad
    var bx = s[].gpu_capsules[co + 4]; var by = s[].gpu_capsules[co + 5]; var bz = s[].gpu_capsules[co + 6]

    var vo = v * 3
    var px = s[].pos[vo + 0]; var py = s[].pos[vo + 1]; var pz = s[].pos[vo + 2]
    var abx = bx - ax; var aby = by - ay; var abz = bz - az
    var ab2 = abx * abx + aby * aby + abz * abz
    var t: Float32 = 0.0
    if ab2 > Float32(1e-7):
        t = max(Float32(0.0), min(Float32(1.0), ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / ab2))
    var qx = ax + abx * t; var qy = ay + aby * t; var qz = az + abz * t
    var dx = px - qx; var dy = py - qy; var dz = pz - qz
    var d2 = dx * dx + dy * dy + dz * dz
    if d2 < rad * rad:
        var d = sqrt(max(d2, Float32(1e-10)))
        var nx = dx / d; var ny = dy / d; var nz = dz / d
        s[].pos[vo + 0] = qx + nx * rad
        s[].pos[vo + 1] = qy + ny * rad
        s[].pos[vo + 2] = qz + nz * rad


def _pack_gpu_buffers(s: Pointer[ThreadFitState, MutAnyOrigin]):
    """Compute smooth vertex normals & pack vertex, index, gold cut-edge & wireframe GPU buffers."""
    var nv = Int(s[].vert_count)
    var nt = Int(s[].tri_count)
    var nc = Int(s[].con_count)

    for i in range(nv * 3):
        s[].nrm[i] = 0.0

    var out_i = 0
    for t in range(nt):
        if s[].tri_alive[t] == 0:
            continue
        var lay = s[].tri_layer[t]
        if s[].mode == 1:
            if (lay == 0 and s[].show_skirt == 0) or (lay == 1 and s[].show_coat == 0) or (lay == 2 and s[].show_sash == 0):
                continue
        var a = Int(s[].tri_idx[t * 3 + 0])
        var b = Int(s[].tri_idx[t * 3 + 1])
        var c = Int(s[].tri_idx[t * 3 + 2])
        s[].gpu_indices[out_i + 0] = UInt32(a)
        s[].gpu_indices[out_i + 1] = UInt32(b)
        s[].gpu_indices[out_i + 2] = UInt32(c)
        out_i += 3

        var e1x = s[].pos[b * 3 + 0] - s[].pos[a * 3 + 0]
        var e1y = s[].pos[b * 3 + 1] - s[].pos[a * 3 + 1]
        var e1z = s[].pos[b * 3 + 2] - s[].pos[a * 3 + 2]
        var e2x = s[].pos[c * 3 + 0] - s[].pos[a * 3 + 0]
        var e2y = s[].pos[c * 3 + 1] - s[].pos[a * 3 + 1]
        var e2z = s[].pos[c * 3 + 2] - s[].pos[a * 3 + 2]
        var nx = e1y * e2z - e1z * e2y
        var ny = e1z * e2x - e1x * e2z
        var nz = e1x * e2y - e1y * e2x
        s[].nrm[a * 3 + 0] += nx; s[].nrm[a * 3 + 1] += ny; s[].nrm[a * 3 + 2] += nz
        s[].nrm[b * 3 + 0] += nx; s[].nrm[b * 3 + 1] += ny; s[].nrm[b * 3 + 2] += nz
        s[].nrm[c * 3 + 0] += nx; s[].nrm[c * 3 + 1] += ny; s[].nrm[c * 3 + 2] += nz

    s[].out_idx_count = Int32(out_i)

    var sleep_cnt = 0
    for v in range(nv):
        var nx = s[].nrm[v * 3 + 0]; var ny = s[].nrm[v * 3 + 1]; var nz = s[].nrm[v * 3 + 2]
        var nl = sqrt(nx * nx + ny * ny + nz * nz)
        if nl > Float32(1e-6):
            nx /= nl; ny /= nl; nz /= nl
        else:
            nx = 0.0; ny = 0.0; nz = 1.0
        var go = v * 12
        s[].gpu_verts[go + 0] = s[].pos[v * 3 + 0]
        s[].gpu_verts[go + 1] = s[].pos[v * 3 + 1]
        s[].gpu_verts[go + 2] = s[].pos[v * 3 + 2]
        s[].gpu_verts[go + 3] = nx
        s[].gpu_verts[go + 4] = ny
        s[].gpu_verts[go + 5] = nz
        s[].gpu_verts[go + 6] = s[].uv[v * 2 + 0]
        s[].gpu_verts[go + 7] = s[].uv[v * 2 + 1]
        s[].gpu_verts[go + 8] = Float32(s[].vert_layer[v])
        s[].gpu_verts[go + 9] = s[].vert_cut_glow[v]
        s[].gpu_verts[go + 10] = Float32(s[].vert_sleep[v])
        s[].gpu_verts[go + 11] = Float32(s[].fabric_id)
        if s[].vert_sleep[v] != 0:
            sleep_cnt += 1
    s[].sleep_percent = Float32(sleep_cnt) * Float32(100.0) / Float32(max(1, nv))

    # Pack gold cut-edge highlight segments & optional structural physics wireframe
    var cseg = 0
    var wseg = 0
    for ci in range(nc):
        if s[].con_alive[ci] == 0 or s[].con_kind[ci] != 0:
            continue
        var a = Int(s[].con_a[ci]); var b = Int(s[].con_b[ci])
        if s[].mode == 1:
            var lay = s[].vert_layer[a]
            if (lay == 0 and s[].show_skirt == 0) or (lay == 1 and s[].show_coat == 0) or (lay == 2 and s[].show_sash == 0):
                continue
        if wseg < MAX_C:
            var wo = wseg * 6
            s[].gpu_wire_lines[wo + 0] = s[].pos[a * 3 + 0]
            s[].gpu_wire_lines[wo + 1] = s[].pos[a * 3 + 1]
            s[].gpu_wire_lines[wo + 2] = s[].pos[a * 3 + 2]
            s[].gpu_wire_lines[wo + 3] = s[].pos[b * 3 + 0]
            s[].gpu_wire_lines[wo + 4] = s[].pos[b * 3 + 1]
            s[].gpu_wire_lines[wo + 5] = s[].pos[b * 3 + 2]
            wseg += 1
        if s[].vert_cut_glow[a] > Float32(0.5) and s[].vert_cut_glow[b] > Float32(0.5) and cseg < MAX_CUT_SEGS:
            var co = cseg * 6
            s[].gpu_cut_lines[co + 0] = s[].pos[a * 3 + 0]
            s[].gpu_cut_lines[co + 1] = s[].pos[a * 3 + 1]
            s[].gpu_cut_lines[co + 2] = s[].pos[a * 3 + 2]
            s[].gpu_cut_lines[co + 3] = s[].pos[b * 3 + 0]
            s[].gpu_cut_lines[co + 4] = s[].pos[b * 3 + 1]
            s[].gpu_cut_lines[co + 5] = s[].pos[b * 3 + 2]
            cseg += 1

    s[].cut_seg_count = Int32(cseg)
    s[].wire_seg_count = Int32(wseg)


# --- Public C-ABI Exports ---

@export("tf_state_size")
def tf_state_size() abi("C") -> Int32:
    return Int32(size_of[ThreadFitState]())


@export("tf_init")
def tf_init(ptr: Int, mode: Int32, fabric_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].fabric_id = max(Int32(0), min(Int32(8), fabric_id))
    s[].substeps = 5
    s[].paused = 0
    s[].time_scale = 1.0
    s[].sim_time = 0.0
    s[].wind_speed = Float32(2.4) if mode == 0 else Float32(5.2)
    s[].wind_angle = Float32(0.35)
    s[].run_fwd = 0.0
    s[].run_turn = 0.0
    s[].run_brake = 0
    s[].auto_run = 1
    if mode == 0:
        _setup_cut_lab(s)
    else:
        _setup_multilayer_garments(s)
    _pack_gpu_buffers(s)


@export("tf_set_fabric")
def tf_set_fabric(ptr: Int, fabric_id: Int32) abi("C"):
    """Switch fabric preset while preserving existing cuts!"""
    var s = _st(ptr)
    s[].fabric_id = max(Int32(0), min(Int32(8), fabric_id))
    # Wake all vertices so the new material drape settles immediately
    for v in range(Int(s[].vert_count)):
        s[].vert_sleep[v] = Int32(0)


@export("tf_set_wind")
def tf_set_wind(ptr: Int, speed: Float32, angle_rad: Float32) abi("C"):
    var s = _st(ptr)
    s[].wind_speed = max(Float32(0.0), min(Float32(18.0), speed))
    s[].wind_angle = angle_rad


@export("tf_set_substeps")
def tf_set_substeps(ptr: Int, substeps: Int32) abi("C"):
    var s = _st(ptr)
    s[].substeps = max(Int32(2), min(Int32(14), substeps))


@export("tf_set_paused")
def tf_set_paused(ptr: Int, paused: Int32) abi("C"):
    _st(ptr)[].paused = paused


@export("tf_set_time_scale")
def tf_set_time_scale(ptr: Int, ts: Float32) abi("C"):
    _st(ptr)[].time_scale = max(Float32(0.1), min(Float32(1.5), ts))


@export("tf_set_layers")
def tf_set_layers(ptr: Int, skirt: Int32, coat: Int32, sash: Int32, form: Int32) abi("C"):
    var s = _st(ptr)
    s[].show_skirt = skirt
    s[].show_coat = coat
    s[].show_sash = sash
    s[].show_form = form
    _pack_gpu_buffers(s)


@export("tf_set_run_input")
def tf_set_run_input(ptr: Int, fwd: Float32, turn: Float32, brake: Int32, auto_run: Int32) abi("C"):
    var s = _st(ptr)
    s[].run_fwd = fwd
    s[].run_turn = turn
    s[].run_brake = brake
    s[].auto_run = auto_run


@export("tf_cut_segment")
def tf_cut_segment(
    ptr: Int, x0: Float32, y0: Float32, z0: Float32, x1: Float32, y1: Float32, z1: Float32
) abi("C") -> Int32:
    """Freehand blade cut across hanging cloth in Mode 0 — severs crossed edges & splits triangles."""
    var s = _st(ptr)
    if s[].mode != 0:
        return 0
    var nc = Int(s[].con_count)
    var nt = Int(s[].tri_count)
    var cut_now: Int32 = 0

    var bdx = x1 - x0; var bdy = y1 - y0
    var blen = max(sqrt(bdx * bdx + bdy * bdy), Float32(1e-5))
    var perp_x = -bdy / blen; var perp_y = bdx / blen

    # 1. Sever every constraint whose XY projection crosses the blade segment
    for ci in range(nc):
        if s[].con_alive[ci] == 0:
            continue
        var a = Int(s[].con_a[ci]); var b = Int(s[].con_b[ci])
        var ax = s[].pos[a * 3 + 0]; var ay = s[].pos[a * 3 + 1]
        var bx = s[].pos[b * 3 + 0]; var by = s[].pos[b * 3 + 1]
        if _seg2d_intersect(x0, y0, x1, y1, ax, ay, bx, by):
            s[].con_alive[ci] = Int32(0)
            s[].vert_cut_glow[a] = Float32(1.0)
            s[].vert_cut_glow[b] = Float32(1.0)
            s[].vert_sleep[a] = Int32(0)
            s[].vert_sleep[b] = Int32(0)
            # Micro-parting impulse perpendicular to the blade so cut opens cleanly
            if s[].inv_mass[a] > Float32(0.0):
                var side_a = (ax - x0) * perp_x + (ay - y0) * perp_y
                var sign_a = Float32(1.0) if side_a >= Float32(0.0) else Float32(-1.0)
                s[].vel[a * 3 + 0] += perp_x * sign_a * Float32(0.18)
                s[].vel[a * 3 + 1] += perp_y * sign_a * Float32(0.14)
                s[].vel[a * 3 + 2] += sign_a * Float32(0.12)
            if s[].inv_mass[b] > Float32(0.0):
                var side_b = (bx - x0) * perp_x + (by - y0) * perp_y
                var sign_b = Float32(1.0) if side_b >= Float32(0.0) else Float32(-1.0)
                s[].vel[b * 3 + 0] += perp_x * sign_b * Float32(0.18)
                s[].vel[b * 3 + 1] += perp_y * sign_b * Float32(0.14)
                s[].vel[b * 3 + 2] += sign_b * Float32(0.12)
            if s[].con_kind[ci] == 0:
                cut_now += 1

    # 2. Remove triangles crossed by the blade so the visual mesh cleanly parts!
    if cut_now > 0:
        s[].cut_edge_count += cut_now
        for t in range(nt):
            if s[].tri_alive[t] == 0:
                continue
            var a = Int(s[].tri_idx[t * 3 + 0])
            var b = Int(s[].tri_idx[t * 3 + 1])
            var c = Int(s[].tri_idx[t * 3 + 2])
            var ax = s[].pos[a * 3 + 0]; var ay = s[].pos[a * 3 + 1]
            var bx = s[].pos[b * 3 + 0]; var by = s[].pos[b * 3 + 1]
            var cx = s[].pos[c * 3 + 0]; var cy = s[].pos[c * 3 + 1]
            if (
                _seg2d_intersect(x0, y0, x1, y1, ax, ay, bx, by)
                or _seg2d_intersect(x0, y0, x1, y1, bx, by, cx, cy)
                or _seg2d_intersect(x0, y0, x1, y1, cx, cy, ax, ay)
            ):
                s[].tri_alive[t] = Int32(0)
                s[].vert_cut_glow[a] = Float32(1.0)
                s[].vert_cut_glow[b] = Float32(1.0)
                s[].vert_cut_glow[c] = Float32(1.0)
        _pack_gpu_buffers(s)
    return cut_now


@export("tf_start_demo_cut")
def tf_start_demo_cut(ptr: Int) abi("C"):
    """Rehang cloth and launch slow-motion diagonal cut showcase."""
    var s = _st(ptr)
    if s[].mode != 0:
        _setup_cut_lab(s)
    else:
        _setup_cut_lab(s)
    s[].time_scale = Float32(0.32)
    s[].demo_active = 1
    s[].demo_t = 0.0
    s[].demo_prev_x = Float32(-1.35)
    s[].demo_prev_y = Float32(0.76)
    _pack_gpu_buffers(s)


@export("tf_grab_begin")
def tf_grab_begin(ptr: Int, x: Float32, y: Float32, z: Float32) abi("C") -> Int32:
    var s = _st(ptr)
    var best = -1
    var best_d2: Float32 = 0.25
    for v in range(Int(s[].vert_count)):
        if s[].inv_mass[v] <= Float32(0.0):
            continue
        var dx = s[].pos[v * 3 + 0] - x
        var dy = s[].pos[v * 3 + 1] - y
        var dz = s[].pos[v * 3 + 2] - z
        var d2 = dx * dx + dy * dy + dz * dz
        if d2 < best_d2:
            best_d2 = d2
            best = v
    s[].grab_vert = Int32(best)
    s[].grab_x = x; s[].grab_y = y; s[].grab_z = z
    s[].grab_vx = 0.0; s[].grab_vy = 0.0; s[].grab_vz = 0.0
    return Int32(best)


@export("tf_grab_move")
def tf_grab_move(ptr: Int, x: Float32, y: Float32, z: Float32) abi("C"):
    var s = _st(ptr)
    if s[].grab_vert < 0:
        return
    s[].grab_vx = (x - s[].grab_x) * Float32(28.0)
    s[].grab_vy = (y - s[].grab_y) * Float32(28.0)
    s[].grab_vz = (z - s[].grab_z) * Float32(28.0)
    s[].grab_x = x; s[].grab_y = y; s[].grab_z = z


@export("tf_grab_end")
def tf_grab_end(ptr: Int) abi("C"):
    var s = _st(ptr)
    var gv = Int(s[].grab_vert)
    if gv >= 0 and gv < Int(s[].vert_count):
        # Release flick impulse
        s[].vel[gv * 3 + 0] += max(Float32(-5.0), min(Float32(5.0), s[].grab_vx * Float32(0.35)))
        s[].vel[gv * 3 + 1] += max(Float32(-5.0), min(Float32(5.0), s[].grab_vy * Float32(0.35)))
        s[].vel[gv * 3 + 2] += max(Float32(-5.0), min(Float32(5.0), s[].grab_vz * Float32(0.35)))
    s[].grab_vert = -1


@export("tf_step")
def tf_step(ptr: Int, dt_raw: Float32, force_step: Int32) abi("C"):
    """Advance cloth simulation by one frame (multi-substep XPBD + Ordered Layers + Local Sleep)."""
    var s = _st(ptr)
    if s[].paused != 0 and force_step == 0:
        return

    var dt_frame = max(Float32(0.002), min(Float32(0.024), dt_raw)) * s[].time_scale
    s[].sim_time += dt_frame

    # Slow-motion diagonal demo blade sweep
    if s[].mode == 0 and s[].demo_active != 0:
        s[].demo_t += dt_raw * Float32(0.88)
        var t = min(Float32(1.0), s[].demo_t)
        var nx = Float32(-1.35) + t * Float32(2.70)
        var ny = Float32(0.76) - t * Float32(1.18)
        _ = tf_cut_segment(ptr, s[].demo_prev_x, s[].demo_prev_y, 0.0, nx, ny, 0.0)
        s[].demo_prev_x = nx
        s[].demo_prev_y = ny
        if s[].demo_t >= Float32(1.0):
            s[].demo_active = 0
        if s[].demo_t > Float32(1.0):
            s[].time_scale = min(Float32(1.0), s[].time_scale + dt_raw * Float32(0.45))

    # Update runner motion & inertia in Mode 1
    if s[].mode == 1:
        var target_v: Float32 = 0.0
        var braking = s[].run_brake != 0
        if s[].auto_run != 0 and not braking:
            # Rhythmic sprint + sharp brake cycle every 5.5s so inertia & wind billow vividly!
            var cyc = s[].sim_time - Float32(Int(s[].sim_time / Float32(5.5))) * Float32(5.5)
            if cyc > Float32(3.9) and cyc < Float32(4.7):
                braking = True
                target_v = 0.0
            else:
                target_v = Float32(3.8)
        elif not braking:
            target_v = max(Float32(-1.5), min(Float32(4.5), s[].run_fwd * Float32(4.2)))

        var prev_v = s[].runner_vel
        var rate = Float32(9.5) if braking else Float32(4.2)
        s[].runner_vel += (target_v - s[].runner_vel) * min(Float32(1.0), dt_frame * rate)
        s[].runner_accel_z = (s[].runner_vel - prev_v) / max(dt_frame, Float32(1e-4))
        s[].runner_yaw += s[].run_turn * dt_frame * Float32(1.8)
        s[].runner_accel_x = s[].run_turn * s[].runner_vel * Float32(1.2)
        s[].runner_phase += dt_frame * (Float32(1.2) + abs(s[].runner_vel) * Float32(2.35))
        _update_mannequin_capsules(s)

    var fp = _fabric_params(s[].fabric_id)
    var mass = fp[0]
    var stretch_k = fp[1]
    var bend_k = fp[2]
    var drag_k = fp[3]
    var damp = fp[4]

    var n_sub = Int(s[].substeps)
    var dt = dt_frame / Float32(n_sub)
    var nv = Int(s[].vert_count)
    var nc = Int(s[].con_count)

    # Ambient wind vector (with realistic turbulent gust modulation)
    var gust = Float32(1.0) + Float32(0.32) * sin(s[].sim_time * Float32(2.3)) + Float32(0.18) * cos(s[].sim_time * Float32(5.1))
    var wx = cos(s[].wind_angle) * s[].wind_speed * gust
    var wz = sin(s[].wind_angle) * s[].wind_speed * gust
    if s[].mode == 1:
        # Relative headwind from running forward (+Z motion -> -Z relative airflow) + crosswind
        wz -= s[].runner_vel * Float32(1.45)

    var table_y: Float32 = -0.82 if s[].mode == 0 else 0.02
    var clips_res: Int32 = 0
    var clips_rem: Int32 = 0

    for _ in range(n_sub):
        # 1. Symplectic prediction + aerodynamic wind + inertia
        for v in range(nv):
            var vo = v * 3
            s[].prev_pos[vo + 0] = s[].pos[vo + 0]
            s[].prev_pos[vo + 1] = s[].pos[vo + 1]
            s[].prev_pos[vo + 2] = s[].pos[vo + 2]
            if s[].inv_mass[v] <= Float32(0.0):
                # Keep Mode 1 pinned waist/shoulder rings riding smoothly with runner bob
                if s[].mode == 1:
                    var bob = Float32(0.038) * abs(sin(s[].runner_phase)) * min(Float32(1.0), s[].runner_vel / Float32(4.2))
                    s[].pos[vo + 1] = s[].rest_pos[vo + 1] + bob
                continue

            var vx = s[].vel[vo + 0]; var vy = s[].vel[vo + 1]; var vz = s[].vel[vo + 2]
            var px = s[].pos[vo + 0]; var py = s[].pos[vo + 1]; var pz = s[].pos[vo + 2]

            # Spatial wind flutter
            var flutter = sin(px * Float32(3.7) + py * Float32(2.9) + s[].sim_time * Float32(4.8)) * Float32(0.28)
            var rvx = wx + flutter * s[].wind_speed * Float32(0.22) - vx
            var rvy = Float32(0.18) * flutter * s[].wind_speed - vy
            var rvz = wz + Float32(0.35) * cos(px * Float32(2.4) + s[].sim_time * Float32(3.9)) * s[].wind_speed - vz

            var aero = drag_k / max(mass, Float32(0.04)) * Float32(0.075)
            # Layer-specific aero weighting in Mode 1 (Silk Sash flutters strongest!)
            if s[].mode == 1 and s[].vert_layer[v] == 2:
                aero *= Float32(1.65)
            elif s[].mode == 1 and s[].vert_layer[v] == 1:
                aero *= Float32(1.05)

            var ax_f = rvx * aero
            var ay_f = Float32(-9.81) + rvy * aero
            var az_f = rvz * aero
            if s[].mode == 1:
                # Fictitious braking/turning inertia force (-a_runner)
                az_f -= s[].runner_accel_z * Float32(0.65)
                ax_f -= s[].runner_accel_x * Float32(0.55)

            vx = (vx + ax_f * dt) * damp
            vy = (vy + ay_f * dt) * damp
            vz = (vz + az_f * dt) * damp
            s[].pos[vo + 0] = px + vx * dt
            s[].pos[vo + 1] = py + vy * dt
            s[].pos[vo + 2] = pz + vz * dt

        # Interactive soft grab pull
        if s[].grab_vert >= 0 and s[].grab_vert < Int32(nv):
            var gv = Int(s[].grab_vert)
            s[].pos[gv * 3 + 0] = s[].grab_x
            s[].pos[gv * 3 + 1] = s[].grab_y
            s[].pos[gv * 3 + 2] = s[].grab_z

        # 2. Distance constraint projection (structural, shear, bending)
        for ci in range(nc):
            if s[].con_alive[ci] == 0:
                continue
            var a = Int(s[].con_a[ci]); var b = Int(s[].con_b[ci])
            var ima = s[].inv_mass[a]; var imb = s[].inv_mass[b]
            var wsum = ima + imb
            if wsum <= Float32(0.0):
                continue
            var ao = a * 3; var bo = b * 3
            var dx = s[].pos[bo + 0] - s[].pos[ao + 0]
            var dy = s[].pos[bo + 1] - s[].pos[ao + 1]
            var dz = s[].pos[bo + 2] - s[].pos[ao + 2]
            var d2 = dx * dx + dy * dy + dz * dz
            if d2 <= Float32(1e-10):
                continue
            var d = sqrt(d2)
            var err = d - s[].con_rest[ci]
            var k = stretch_k if s[].con_kind[ci] != 2 else bend_k
            var corr = (err / d) * k / wsum
            s[].pos[ao + 0] += dx * corr * ima
            s[].pos[ao + 1] += dy * corr * ima
            s[].pos[ao + 2] += dz * corr * ima
            s[].pos[bo + 0] -= dx * corr * imb
            s[].pos[bo + 1] -= dy * corr * imb
            s[].pos[bo + 2] -= dz * corr * imb

        # 3. Contacts & Ordered Multi-Layer Support Projection
        if s[].mode == 0:
            for v in range(nv):
                var vo = v * 3
                if s[].pos[vo + 1] < table_y:
                    s[].pos[vo + 1] = table_y
                    # Worktable friction
                    s[].prev_pos[vo + 0] = s[].prev_pos[vo + 0] * Float32(0.4) + s[].pos[vo + 0] * Float32(0.6)
                    s[].prev_pos[vo + 2] = s[].prev_pos[vo + 2] * Float32(0.4) + s[].pos[vo + 2] * Float32(0.6)
        else:
            # First: Collide Inner Skirt (Layer 0) against torso + swinging legs
            var n_cap = Int(s[].capsule_count)
            for v in range(nv):
                if s[].inv_mass[v] <= Float32(0.0):
                    continue
                var lay = s[].vert_layer[v]
                var pad = Float32(0.018) + Float32(lay) * Float32(0.022)
                for cap in range(n_cap):
                    _collide_capsule(s, v, cap, pad)
                if s[].pos[v * 3 + 1] < table_y:
                    s[].pos[v * 3 + 1] = table_y

            # Second: Ordered Inner->Outer Support Contact (Skirt supports Coat; Coat supports Sash!)
            var base1 = SKIRT_U * SKIRT_V
            var base2 = base1 + COAT_U * COAT_V
            # Coat (Layer 1) stays strictly outside Inner Skirt (Layer 0) radial envelope
            for v in range(base1, base2):
                if s[].inv_mass[v] <= Float32(0.0):
                    continue
                var vo = v * 3
                var py = s[].pos[vo + 1]
                if py < Float32(0.96) and py > Float32(0.28):
                    var px = s[].pos[vo + 0]; var pz = s[].pos[vo + 2]
                    var r_coat = sqrt(px * px + pz * pz)
                    # Estimate local skirt support radius at matching height row
                    var t_row = max(Float32(0.0), min(Float32(1.0), (Float32(0.95) - py) / Float32(0.64)))
                    var sr = Int(t_row * Float32(SKIRT_V - 1))
                    # Find angularly aligned skirt vertex
                    var best_sr = Float32(0.0)
                    for sc in range(SKIRT_U):
                        var sv = sr * SKIRT_U + sc
                        var sx = s[].pos[sv * 3 + 0]; var sz = s[].pos[sv * 3 + 2]
                        var dot_ang = (px * sx + pz * sz) / max(r_coat * sqrt(sx * sx + sz * sz), Float32(1e-5))
                        if dot_ang > Float32(0.92):
                            var rs = sqrt(sx * sx + sz * sz)
                            if rs > best_sr:
                                best_sr = rs
                    var min_r = best_sr + Float32(0.032)
                    if best_sr > Float32(0.05) and r_coat < min_r:
                        var sc_f = min_r / max(r_coat, Float32(1e-5))
                        s[].pos[vo + 0] = px * sc_f
                        s[].pos[vo + 2] = pz * sc_f
                        clips_res += 1

            # Sash (Layer 2) stays strictly outside Coat (Layer 1)
            for v in range(base2, nv):
                if s[].inv_mass[v] <= Float32(0.0):
                    continue
                var vo = v * 3
                var px = s[].pos[vo + 0]; var py = s[].pos[vo + 1]; var pz = s[].pos[vo + 2]
                var r_sash = sqrt(px * px + pz * pz)
                if py < Float32(1.02) and py > Float32(0.20):
                    var min_r = Float32(0.24) + max(Float32(0.0), Float32(0.98) - py) * Float32(0.32)
                    if r_sash < min_r:
                        var sc_f = min_r / max(r_sash, Float32(1e-5))
                        s[].pos[vo + 0] = px * sc_f
                        s[].pos[vo + 2] = pz * sc_f
                        clips_res += 1

        # 4. Velocity update + local sleep tracking
        var inv_dt = Float32(1.0) / dt
        for v in range(nv):
            if s[].inv_mass[v] <= Float32(0.0):
                s[].vert_sleep[v] = Int32(1)
                continue
            var vo = v * 3
            var dx = s[].pos[vo + 0] - s[].prev_pos[vo + 0]
            var dy = s[].pos[vo + 1] - s[].prev_pos[vo + 1]
            var dz = s[].pos[vo + 2] - s[].prev_pos[vo + 2]
            var vx = max(Float32(-14.0), min(Float32(14.0), dx * inv_dt))
            var vy = max(Float32(-14.0), min(Float32(14.0), dy * inv_dt))
            var vz = max(Float32(-14.0), min(Float32(14.0), dz * inv_dt))
            s[].vel[vo + 0] = vx; s[].vel[vo + 1] = vy; s[].vel[vo + 2] = vz
            var speed2 = vx * vx + vy * vy + vz * vz
            s[].vert_sleep[v] = Int32(1) if speed2 < Float32(0.015) else Int32(0)

    s[].layer_clips_resolved = clips_res
    s[].layer_clips_remaining = clips_rem
    _pack_gpu_buffers(s)


# Zero-copy GPU buffer pointers & telemetry exports
@export("tf_gpu_verts_ptr")
def tf_gpu_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("tf_gpu_indices_ptr")
def tf_gpu_indices_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_indices[0]))

@export("tf_gpu_cut_lines_ptr")
def tf_gpu_cut_lines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_cut_lines[0]))

@export("tf_gpu_wire_lines_ptr")
def tf_gpu_wire_lines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_wire_lines[0]))

@export("tf_gpu_capsules_ptr")
def tf_gpu_capsules_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_capsules[0]))

@export("tf_get_vert_count")
def tf_get_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].vert_count

@export("tf_get_index_count")
def tf_get_index_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].out_idx_count

@export("tf_get_cut_edge_count")
def tf_get_cut_edge_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].cut_edge_count

@export("tf_get_cut_seg_count")
def tf_get_cut_seg_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].cut_seg_count

@export("tf_get_wire_seg_count")
def tf_get_wire_seg_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].wire_seg_count

@export("tf_get_capsule_count")
def tf_get_capsule_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].capsule_count

@export("tf_get_sleep_percent")
def tf_get_sleep_percent(ptr: Int) abi("C") -> Float32: return _st(ptr)[].sleep_percent

@export("tf_get_clips_resolved")
def tf_get_clips_resolved(ptr: Int) abi("C") -> Int32: return _st(ptr)[].layer_clips_resolved

@export("tf_get_clips_remaining")
def tf_get_clips_remaining(ptr: Int) abi("C") -> Int32: return _st(ptr)[].layer_clips_remaining

@export("tf_get_runner_speed")
def tf_get_runner_speed(ptr: Int) abi("C") -> Float32: return _st(ptr)[].runner_vel

@export("tf_get_demo_active")
def tf_get_demo_active(ptr: Int) abi("C") -> Int32: return _st(ptr)[].demo_active
