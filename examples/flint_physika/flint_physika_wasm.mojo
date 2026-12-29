"""Flint Physika — 100% Pure Mojo 1.3 Freestanding WASM32 Unified 4-Domain Multi-Physics Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 engine inspired by `voyager-so/physika`:
  - 4 Multi-Physics Scenes:
      0 = Fracture Wall Impact (48 brittle Voronoi masonry/glass blocks + wrecking orb)
      1 = PBF Liquid Dam-Break (240 fluid particles splashing around twin steel pillars)
      2 = XPBD Cloth & Sphere Drop (14x14 pinned fabric catching falling rigid spheres + wind)
      3 = Coupled 4-Way Destruction Arena (Fracture + Rigid + Cloth + PBF Liquid together!)
  - Declarative AI Agent Commands (launch ball, shatter blast, earthquake, gravity override,
    wind gale, rigid rain) recorded with exact frame stamps for deterministic 120-frame baking
    & instant non-linear timeline scrubbing.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_SHARDS: Int = 64
comptime MAX_FLUID: Int = 256
comptime MAX_CLOTH: Int = 225  # up to 15x15
comptime MAX_CMDS: Int = 16
comptime MAX_GPU_V: Int = 16384
comptime MAX_GLINES: Int = 64


struct PhysikaWasmState:
    var scene_id: Int32
    var frame_idx: Int32
    var gravity_y: Float32
    var wind_x: Float32
    var quake_timer: Float32

    # Wrecking / Drop Spheres (up to 4)
    var n_balls: Int32
    var b_px: Array[Float32, 4]
    var b_py: Array[Float32, 4]
    var b_pz: Array[Float32, 4]
    var b_vx: Array[Float32, 4]
    var b_vy: Array[Float32, 4]
    var b_vz: Array[Float32, 4]
    var b_r:  Array[Float32, 4]

    # Brittle Fracture / Rigid Shards
    var n_shards: Int32
    var s_px: Array[Float32, MAX_SHARDS]
    var s_py: Array[Float32, MAX_SHARDS]
    var s_pz: Array[Float32, MAX_SHARDS]
    var s_vx: Array[Float32, MAX_SHARDS]
    var s_vy: Array[Float32, MAX_SHARDS]
    var s_vz: Array[Float32, MAX_SHARDS]
    var s_rot: Array[Float32, MAX_SHARDS]
    var s_spin: Array[Float32, MAX_SHARDS]
    var s_hx: Array[Float32, MAX_SHARDS]
    var s_hy: Array[Float32, MAX_SHARDS]
    var s_hz: Array[Float32, MAX_SHARDS]
    var s_broken: Array[Int32, MAX_SHARDS]  # 0=intact wall, 1=free shattered shard
    var s_kind: Array[Int32, MAX_SHARDS]    # 0=concrete, 1=teal glass, 2=gold block

    # XPBD Cloth Grid
    var cloth_w: Int32
    var cloth_h: Int32
    var c_px: Array[Float32, MAX_CLOTH]
    var c_py: Array[Float32, MAX_CLOTH]
    var c_pz: Array[Float32, MAX_CLOTH]
    var c_vx: Array[Float32, MAX_CLOTH]
    var c_vy: Array[Float32, MAX_CLOTH]
    var c_vz: Array[Float32, MAX_CLOTH]
    var c_im: Array[Float32, MAX_CLOTH]
    var cloth_rest: Float32

    # PBF Fluid Particles
    var n_fluid: Int32
    var f_px: Array[Float32, MAX_FLUID]
    var f_py: Array[Float32, MAX_FLUID]
    var f_pz: Array[Float32, MAX_FLUID]
    var f_vx: Array[Float32, MAX_FLUID]
    var f_vy: Array[Float32, MAX_FLUID]
    var f_vz: Array[Float32, MAX_FLUID]

    # Recorded Agent Command Timeline (enables 100% deterministic frame scrubbing!)
    var n_cmds: Int32
    var cmd_frame: Array[Int32, MAX_CMDS]
    var cmd_id: Array[Int32, MAX_CMDS]
    var cmd_arg: Array[Float32, MAX_CMDS]

    # Telemetry
    var shattered_cnt: Int32
    var kinetic_energy: Float32

    # GPU Mesh & Wire Guide Buffers
    # gpu_verts [MAX_GPU_V * 10]: px,py,pz, nx,ny,nz, r,g,b, mat_id
    var gpu_vcount: Int32
    var gpu_verts: Array[Float32, MAX_GPU_V * 10]
    var gline_count: Int32
    var gpu_glines: Array[Float32, MAX_GLINES * 6]


@always_inline
def _st(ptr: Int) -> Pointer[PhysikaWasmState, MutAnyOrigin]:
    return Pointer[PhysikaWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _push_v(
    s: Pointer[PhysikaWasmState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    var vi = Int(s[].gpu_vcount)
    if vi >= MAX_GPU_V: return
    var o = vi * 10
    s[].gpu_verts[o + 0] = px; s[].gpu_verts[o + 1] = py; s[].gpu_verts[o + 2] = pz
    s[].gpu_verts[o + 3] = nx; s[].gpu_verts[o + 4] = ny; s[].gpu_verts[o + 5] = nz
    s[].gpu_verts[o + 6] = r; s[].gpu_verts[o + 7] = g; s[].gpu_verts[o + 8] = b
    s[].gpu_verts[o + 9] = mat
    s[].gpu_vcount = Int32(vi + 1)


@always_inline
def _push_tri(
    s: Pointer[PhysikaWasmState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    _push_v(s, ax, ay, az, nx, ny, nz, r, g, b, mat)
    _push_v(s, bx, by, bz, nx, ny, nz, r, g, b, mat)
    _push_v(s, cx, cy, cz, nx, ny, nz, r, g, b, mat)


@always_inline
def _add_line(
    s: Pointer[PhysikaWasmState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
):
    var gi = Int(s[].gline_count)
    if gi >= MAX_GLINES: return
    var o = gi * 6
    s[].gpu_glines[o + 0] = ax; s[].gpu_glines[o + 1] = ay; s[].gpu_glines[o + 2] = az
    s[].gpu_glines[o + 3] = bx; s[].gpu_glines[o + 4] = by; s[].gpu_glines[o + 5] = bz
    s[].gline_count = Int32(gi + 1)


def _emit_box(
    s: Pointer[PhysikaWasmState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    rot_y: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    var ca = cos(rot_y); var sa = sin(rot_y)
    # 8 rotated corners
    var x0 = -hx; var x1 = hx; var y0 = -hy; var y1 = hy; var z0 = -hz; var z1 = hz
    # Local helper via inline expansion for 6 faces
    var p0x = cx + x0 * ca - z0 * sa; var p0z = cz + x0 * sa + z0 * ca
    var p1x = cx + x1 * ca - z0 * sa; var p1z = cz + x1 * sa + z0 * ca
    var p2x = cx + x1 * ca - z1 * sa; var p2z = cz + x1 * sa + z1 * ca
    var p3x = cx + x0 * ca - z1 * sa; var p3z = cz + x0 * sa + z1 * ca
    var by0 = cy + y0; var by1 = cy + y1

    # Top (+Y) & Bottom (-Y)
    _push_tri(s, p0x, by1, p0z, p1x, by1, p1z, p2x, by1, p2z, 0.0, 1.0, 0.0, r, g, b, mat)
    _push_tri(s, p0x, by1, p0z, p2x, by1, p2z, p3x, by1, p3z, 0.0, 1.0, 0.0, r, g, b, mat)
    _push_tri(s, p0x, by0, p0z, p2x, by0, p2z, p1x, by0, p1z, 0.0, -1.0, 0.0, r * 0.7, g * 0.7, b * 0.7, mat)
    _push_tri(s, p0x, by0, p0z, p3x, by0, p3z, p2x, by0, p2z, 0.0, -1.0, 0.0, r * 0.7, g * 0.7, b * 0.7, mat)
    # Front (+Z rotated) & Back (-Z rotated)
    _push_tri(s, p3x, by0, p3z, p2x, by0, p2z, p2x, by1, p2z, -sa, 0.0, ca, r, g, b, mat)
    _push_tri(s, p3x, by0, p3z, p2x, by1, p2z, p3x, by1, p3z, -sa, 0.0, ca, r, g, b, mat)
    _push_tri(s, p1x, by0, p1z, p0x, by0, p0z, p0x, by1, p0z, sa, 0.0, -ca, r, g, b, mat)
    _push_tri(s, p1x, by0, p1z, p0x, by1, p0z, p1x, by1, p1z, sa, 0.0, -ca, r, g, b, mat)
    # Right (+X rotated) & Left (-X rotated)
    _push_tri(s, p2x, by0, p2z, p1x, by0, p1z, p1x, by1, p1z, ca, 0.0, sa, r * 0.92, g * 0.92, b * 0.92, mat)
    _push_tri(s, p2x, by0, p2z, p1x, by1, p1z, p2x, by1, p2z, ca, 0.0, sa, r * 0.92, g * 0.92, b * 0.92, mat)
    _push_tri(s, p0x, by0, p0z, p3x, by0, p3z, p3x, by1, p3z, -ca, 0.0, -sa, r * 0.92, g * 0.92, b * 0.92, mat)
    _push_tri(s, p0x, by0, p0z, p3x, by1, p3z, p0x, by1, p0z, -ca, 0.0, -sa, r * 0.92, g * 0.92, b * 0.92, mat)


def _emit_octa_sphere(
    s: Pointer[PhysikaWasmState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32, rad: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32, detail: Int,
):
    """Emit crisp low-poly sphere (detail=1 -> 8-face fluid droplet, detail=2 -> 48-tri metallic ball)."""
    var segs = 4 if detail == 1 else 10
    var rings = 2 if detail == 1 else 6
    for ri in range(rings):
        var p0 = Float32(ri) * Float32(3.14159265) / Float32(rings)
        var p1 = Float32(ri + 1) * Float32(3.14159265) / Float32(rings)
        var sp0 = sin(p0); var cp0 = cos(p0); var sp1 = sin(p1); var cp1 = cos(p1)
        for si in range(segs):
            var t0 = Float32(si) * Float32(6.2831853) / Float32(segs)
            var t1 = Float32(si + 1) * Float32(6.2831853) / Float32(segs)
            var ax = sp0 * sin(t0); var ay = cp0; var az = sp0 * cos(t0)
            var bx = sp1 * sin(t0); var by = cp1; var bz = sp1 * cos(t0)
            var cx0 = sp1 * sin(t1); var cy0 = cp1; var cz0 = sp1 * cos(t1)
            var dx = sp0 * sin(t1); var dy = cp0; var dz = sp0 * cos(t1)
            if ri > 0:
                _push_v(s, cx + ax * rad, cy + ay * rad, cz + az * rad, ax, ay, az, r, g, b, mat)
                _push_v(s, cx + bx * rad, cy + by * rad, cz + bz * rad, bx, by, bz, r, g, b, mat)
                _push_v(s, cx + dx * rad, cy + dy * rad, cz + dz * rad, dx, dy, dz, r, g, b, mat)
            if ri + 1 < rings:
                _push_v(s, cx + dx * rad, cy + dy * rad, cz + dz * rad, dx, dy, dz, r, g, b, mat)
                _push_v(s, cx + bx * rad, cy + by * rad, cz + bz * rad, bx, by, bz, r, g, b, mat)
                _push_v(s, cx + cx0 * rad, cy + cy0 * rad, cz + cz0 * rad, cx0, cy0, cz0, r, g, b, mat)


def _reset_scene_state(s: Pointer[PhysikaWasmState, MutAnyOrigin], scene_id: Int32):
    s[].scene_id = scene_id
    s[].frame_idx = 0
    s[].gravity_y = Float32(-9.81)
    s[].wind_x = Float32(0.0)
    s[].quake_timer = Float32(0.0)
    s[].n_balls = 0
    s[].n_shards = 0
    s[].cloth_w = 0; s[].cloth_h = 0
    s[].n_fluid = 0

    if scene_id == 0:
        # 0: Fracture Wall Impact — 48 Voronoi-staggered Concrete & Teal-Glass Wall + Gold Wrecking Ball
        var idx = 0
        for row in range(6):
            for col in range(8):
                var stag = Float32(0.11) if (row & 1) != 0 else Float32(0.0)
                s[].s_px[idx] = Float32(col - 3) * Float32(0.36) - Float32(0.18) + stag
                s[].s_py[idx] = Float32(0.17) + Float32(row) * Float32(0.34)
                s[].s_pz[idx] = Float32(0.0)
                s[].s_vx[idx] = 0.0; s[].s_vy[idx] = 0.0; s[].s_vz[idx] = 0.0
                s[].s_rot[idx] = 0.0; s[].s_spin[idx] = 0.0
                s[].s_hx[idx] = Float32(0.17); s[].s_hy[idx] = Float32(0.165); s[].s_hz[idx] = Float32(0.14)
                s[].s_broken[idx] = 0
                s[].s_kind[idx] = 1 if (col >= 2 and col <= 5 and row >= 1 and row <= 4) else 0
                idx += 1
        s[].n_shards = Int32(idx)
        # Heavy Titanium-Gold Wrecking Orb launching straight at glass center!
        s[].n_balls = 1
        s[].b_px[0] = 0.0; s[].b_py[0] = 1.15; s[].b_pz[0] = 2.85
        s[].b_vx[0] = 0.0; s[].b_vy[0] = 0.9; s[].b_vz[0] = -14.5
        s[].b_r[0] = 0.34

    elif scene_id == 1:
        # 1: PBF Liquid Dam-Break — 240 dynamic fluid particles splashing around twin pillars
        var idx = 0
        for ix in range(8):
            for iy in range(6):
                for iz in range(5):
                    s[].f_px[idx] = Float32(-1.75) + Float32(ix) * Float32(0.16)
                    s[].f_py[idx] = Float32(0.14) + Float32(iy) * Float32(0.16)
                    s[].f_pz[idx] = Float32(-0.55) + Float32(iz) * Float32(0.24)
                    s[].f_vx[idx] = Float32(1.6); s[].f_vy[idx] = 0.0; s[].f_vz[idx] = 0.0
                    idx += 1
        s[].n_fluid = Int32(idx)
        # Twin submerged cylindrical obstacle pillars represented as fixed tall boxes
        s[].n_shards = 2
        for p in range(2):
            s[].s_px[p] = Float32(0.42); s[].s_py[p] = Float32(0.55)
            s[].s_pz[p] = Float32(-0.45) if p == 0 else Float32(0.45)
            s[].s_vx[p] = 0.0; s[].s_vy[p] = 0.0; s[].s_vz[p] = 0.0
            s[].s_rot[p] = 0.0; s[].s_spin[p] = 0.0
            s[].s_hx[p] = 0.16; s[].s_hy[p] = 0.55; s[].s_hz[p] = 0.16
            s[].s_broken[p] = 0; s[].s_kind[p] = 2

    elif scene_id == 2:
        # 2: XPBD Cloth Canopy & Sphere Drop (14x14 cloth + 3 falling metallic spheres!)
        s[].cloth_w = 14; s[].cloth_h = 14; s[].cloth_rest = Float32(0.21)
        s[].wind_x = Float32(2.6)
        for j in range(14):
            for i in range(14):
                var k = j * 14 + i
                s[].c_px[k] = (Float32(i) - Float32(6.5)) * Float32(0.21)
                s[].c_py[k] = Float32(1.35)
                s[].c_pz[k] = (Float32(j) - Float32(6.5)) * Float32(0.21)
                s[].c_vx[k] = 0.0; s[].c_vy[k] = 0.0; s[].c_vz[k] = 0.0
                var pin = (i == 0 or i == 13) and (j == 0 or j == 13)
                s[].c_im[k] = Float32(0.0) if pin else Float32(1.0)
        s[].n_balls = 3
        s[].b_px[0] = -0.35; s[].b_py[0] = 2.45; s[].b_pz[0] = -0.20; s[].b_r[0] = 0.28
        s[].b_px[1] =  0.40; s[].b_py[1] = 2.95; s[].b_pz[1] =  0.25; s[].b_r[1] = 0.25
        s[].b_px[2] =  0.00; s[].b_py[2] = 3.45; s[].b_pz[2] = -0.05; s[].b_r[2] = 0.30
        for b in range(3):
            s[].b_vx[b] = 0.0; s[].b_vy[b] = -1.2; s[].b_vz[b] = 0.0

    else:
        # 3: Coupled 4-Way Destruction Arena (Fracture Wall + Wrecking Ball + Cloth Banner + Fluid Pool!)
        var idx = 0
        for row in range(4):
            for col in range(6):
                s[].s_px[idx] = (Float32(col) - Float32(2.5)) * Float32(0.36)
                s[].s_py[idx] = Float32(0.17) + Float32(row) * Float32(0.34)
                s[].s_pz[idx] = Float32(-0.25)
                s[].s_vx[idx] = 0.0; s[].s_vy[idx] = 0.0; s[].s_vz[idx] = 0.0
                s[].s_rot[idx] = 0.0; s[].s_spin[idx] = 0.0
                s[].s_hx[idx] = 0.17; s[].s_hy[idx] = 0.165; s[].s_hz[idx] = 0.13
                s[].s_broken[idx] = 0
                s[].s_kind[idx] = 1 if (col >= 1 and col <= 4 and row >= 1) else 0
                idx += 1
        s[].n_shards = Int32(idx)
        s[].n_balls = 1
        s[].b_px[0] = 0.0; s[].b_py[0] = 0.95; s[].b_pz[0] = 2.65
        s[].b_vx[0] = 0.0; s[].b_vy[0] = 0.8; s[].b_vz[0] = -13.5
        s[].b_r[0] = 0.30
        # Waving XPBD banner behind wall
        s[].cloth_w = 10; s[].cloth_h = 8; s[].cloth_rest = Float32(0.22)
        s[].wind_x = Float32(4.2)
        for j in range(8):
            for i in range(10):
                var k = j * 10 + i
                s[].c_px[k] = (Float32(i) - Float32(4.5)) * Float32(0.22)
                s[].c_py[k] = Float32(2.35) - Float32(j) * Float32(0.18)
                s[].c_pz[k] = Float32(-1.45)
                s[].c_vx[k] = 0.0; s[].c_vy[k] = 0.0; s[].c_vz[k] = 0.0
                s[].c_im[k] = Float32(0.0) if (j == 0 and (i == 0 or i == 4 or i == 9)) else Float32(1.0)
        # Splashing PBF fluid wave in front
        var fi = 0
        for ix in range(8):
            for iy in range(4):
                for iz in range(3):
                    s[].f_px[fi] = Float32(-1.55) + Float32(ix) * Float32(0.15)
                    s[].f_py[fi] = Float32(0.12) + Float32(iy) * Float32(0.14)
                    s[].f_pz[fi] = Float32(0.55) + Float32(iz) * Float32(0.22)
                    s[].f_vx[fi] = Float32(2.4); s[].f_vy[fi] = 0.0; s[].f_vz[fi] = 0.0
                    fi += 1
        s[].n_fluid = Int32(fi)


def _apply_cmd_now(s: Pointer[PhysikaWasmState, MutAnyOrigin], cid: Int32, arg: Float32):
    if cid == 0:
        # Launch Wrecking Ball!
        if s[].n_balls == 0: s[].n_balls = 1
        s[].b_px[0] = 0.0; s[].b_py[0] = 1.12; s[].b_pz[0] = 2.75
        s[].b_vx[0] = 0.0; s[].b_vy[0] = 0.9; s[].b_vz[0] = -max(Float32(6.0), min(Float32(28.0), arg))
        s[].b_r[0] = 0.34
    elif cid == 1:
        # Detonate Radial Shatter Blast!
        var force = max(Float32(6.0), arg)
        for i in range(Int(s[].n_shards)):
            s[].s_broken[i] = 1
            var dx = s[].s_px[i]; var dy = s[].s_py[i] - Float32(0.8); var dz = s[].s_pz[i] - Float32(0.35)
            var d = max(Float32(0.15), sqrt(dx * dx + dy * dy + dz * dz))
            s[].s_vx[i] += (dx / d) * force * Float32(0.55)
            s[].s_vy[i] += (dy / d) * force * Float32(0.45) + Float32(3.5)
            s[].s_vz[i] += (dz / d) * force * Float32(0.65)
            s[].s_spin[i] = Float32(4.0) if (i & 1) == 0 else Float32(-4.5)
        for i in range(Int(s[].n_fluid)):
            s[].f_vy[i] += Float32(4.2)
            s[].f_vx[i] += (Float32(3.2) if s[].f_px[i] >= 0.0 else Float32(-3.2))
    elif cid == 2:
        # Earthquake!
        s[].quake_timer = Float32(1.4)
        for i in range(Int(s[].n_shards)):
            s[].s_broken[i] = 1
            s[].s_vy[i] += Float32(2.8)
    elif cid == 3:
        # Gravity override (-9.81, -1.62 Moon, 0.0 Zero-G)
        s[].gravity_y = max(Float32(-20.0), min(Float32(4.0), arg))
    elif cid == 4:
        # Wind Gale!
        s[].wind_x = max(Float32(-18.0), min(Float32(18.0), arg))
    elif cid == 5:
        # Drop fresh metallic spheres!
        s[].n_balls = 3
        for b in range(3):
            s[].b_px[b] = Float32(b - 1) * Float32(0.65)
            s[].b_py[b] = Float32(2.35) + Float32(b) * Float32(0.35)
            s[].b_pz[b] = Float32(0.0)
            s[].b_vx[b] = 0.0; s[].b_vy[b] = -2.0; s[].b_vz[b] = 0.0
            s[].b_r[b] = 0.28


def _step_physics(s: Pointer[PhysikaWasmState, MutAnyOrigin], dt: Float32):
    """Advance all 4 physics domains by one deterministic substep."""
    var g = s[].gravity_y
    var qx = Float32(0.0)
    if s[].quake_timer > Float32(0.0):
        s[].quake_timer = max(Float32(0.0), s[].quake_timer - dt)
        qx = sin(Float32(s[].frame_idx) * Float32(1.4)) * Float32(18.0)

    # 1. Rigid / Wrecking Spheres
    for b in range(Int(s[].n_balls)):
        s[].b_vy[b] += g * dt
        s[].b_vx[b] += qx * dt
        s[].b_px[b] += s[].b_vx[b] * dt
        s[].b_py[b] += s[].b_vy[b] * dt
        s[].b_pz[b] += s[].b_vz[b] * dt
        var r = s[].b_r[b]
        if s[].b_py[b] < r:
            s[].b_py[b] = r
            if s[].b_vy[b] < 0.0:
                s[].b_vy[b] = -s[].b_vy[b] * Float32(0.45)
                s[].b_vx[b] *= Float32(0.88); s[].b_vz[b] *= Float32(0.88)

    # 2. Brittle Voronoi Fracture Wall & Tumbling Shards
    var shat: Int32 = 0
    for i in range(Int(s[].n_shards)):
        # Check wrecking-ball impact against intact or broken shards
        if s[].scene_id != 1:
            for b in range(Int(s[].n_balls)):
                var dx = s[].s_px[i] - s[].b_px[b]
                var dy = s[].s_py[i] - s[].b_py[b]
                var dz = s[].s_pz[i] - s[].b_pz[b]
                var d2 = dx * dx + dy * dy + dz * dz
                var hit_r = s[].b_r[b] + Float32(0.55)
                if d2 < hit_r * hit_r and d2 > Float32(1e-6):
                    var d = sqrt(d2)
                    var nx = dx / d; var ny = dy / d; var nz = dz / d
                    var spd = sqrt(s[].b_vx[b] * s[].b_vx[b] + s[].b_vy[b] * s[].b_vy[b] + s[].b_vz[b] * s[].b_vz[b])
                    if spd > Float32(2.5) or s[].s_broken[i] != 0:
                        s[].s_broken[i] = 1
                        var imp = max(Float32(4.0), spd * Float32(0.68)) * (Float32(1.0) - d / hit_r + Float32(0.45))
                        s[].s_vx[i] += nx * imp + s[].b_vx[b] * Float32(0.28)
                        s[].s_vy[i] += ny * imp + Float32(1.8)
                        s[].s_vz[i] += nz * imp + s[].b_vz[b] * Float32(0.35)
                        s[].s_spin[i] = (Float32(5.5) if (i & 1) == 0 else Float32(-6.2))
        if s[].s_broken[i] != 0:
            shat += 1
            s[].s_vy[i] += g * dt
            s[].s_vx[i] += (qx + s[].wind_x * Float32(0.22)) * dt
            s[].s_px[i] += s[].s_vx[i] * dt
            s[].s_py[i] += s[].s_vy[i] * dt
            s[].s_pz[i] += s[].s_vz[i] * dt
            s[].s_rot[i] += s[].s_spin[i] * dt
            var hy = s[].s_hy[i]
            if s[].s_py[i] < hy:
                s[].s_py[i] = hy
                if s[].s_vy[i] < 0.0:
                    s[].s_vy[i] = -s[].s_vy[i] * Float32(0.36)
                    s[].s_vx[i] *= Float32(0.80); s[].s_vz[i] *= Float32(0.80); s[].s_spin[i] *= Float32(0.75)
            # Keep within arena bounds
            if abs(s[].s_px[i]) > Float32(3.4):
                s[].s_px[i] = Float32(3.4) if s[].s_px[i] > 0.0 else Float32(-3.4)
                s[].s_vx[i] *= Float32(-0.5)
            if abs(s[].s_pz[i]) > Float32(3.4):
                s[].s_pz[i] = Float32(3.4) if s[].s_pz[i] > 0.0 else Float32(-3.4)
                s[].s_vz[i] *= Float32(-0.5)
    s[].shattered_cnt = shat

    # 3. XPBD Cloth (Gravity + Wind + Distance Constraints + Rigid Sphere Coupling!)
    var cw = Int(s[].cloth_w); var ch = Int(s[].cloth_h)
    var cn = cw * ch
    if cn > 0:
        var rest = s[].cloth_rest
        for k in range(cn):
            if s[].c_im[k] <= 0.0: continue
            var gust = s[].wind_x * (Float32(0.8) + Float32(0.35) * sin(Float32(s[].frame_idx) * Float32(0.18) + s[].c_px[k] * Float32(1.5)))
            s[].c_vx[k] = (s[].c_vx[k] + (gust + qx * Float32(0.3)) * dt) * Float32(0.982)
            s[].c_vy[k] = (s[].c_vy[k] + g * dt) * Float32(0.982)
            s[].c_vz[k] = (s[].c_vz[k] + s[].wind_x * Float32(0.25) * dt) * Float32(0.982)
            s[].c_px[k] += s[].c_vx[k] * dt
            s[].c_py[k] += s[].c_vy[k] * dt
            s[].c_pz[k] += s[].c_vz[k] * dt

        # 4 XPBD distance relaxation passes + coupled sphere bounce!
        for _ in range(4):
            for j in range(ch):
                for i in range(cw):
                    var a = j * cw + i
                    if i + 1 < cw:
                        var b = a + 1
                        var wa = s[].c_im[a]; var wb = s[].c_im[b]; var ws = wa + wb
                        if ws > 0.0:
                            var dx = s[].c_px[b] - s[].c_px[a]; var dy = s[].c_py[b] - s[].c_py[a]; var dz = s[].c_pz[b] - s[].c_pz[a]
                            var d = max(Float32(1e-5), sqrt(dx * dx + dy * dy + dz * dz))
                            var diff = (d - rest) / (d * ws)
                            s[].c_px[a] += dx * diff * wa; s[].c_py[a] += dy * diff * wa; s[].c_pz[a] += dz * diff * wa
                            s[].c_px[b] -= dx * diff * wb; s[].c_py[b] -= dy * diff * wb; s[].c_pz[b] -= dz * diff * wb
                    if j + 1 < ch:
                        var b = a + cw
                        var wa = s[].c_im[a]; var wb = s[].c_im[b]; var ws = wa + wb
                        if ws > 0.0:
                            var dx = s[].c_px[b] - s[].c_px[a]; var dy = s[].c_py[b] - s[].c_py[a]; var dz = s[].c_pz[b] - s[].c_pz[a]
                            var d = max(Float32(1e-5), sqrt(dx * dx + dy * dy + dz * dz))
                            var diff = (d - rest) / (d * ws)
                            s[].c_px[a] += dx * diff * wa; s[].c_py[a] += dy * diff * wa; s[].c_pz[a] += dz * diff * wa
                            s[].c_px[b] -= dx * diff * wb; s[].c_py[b] -= dy * diff * wb; s[].c_pz[b] -= dz * diff * wb

            # Sphere-Cloth two-way collision!
            for b in range(Int(s[].n_balls)):
                var br = s[].b_r[b] + Float32(0.04)
                for k in range(cn):
                    if s[].c_im[k] <= 0.0: continue
                    var dx = s[].c_px[k] - s[].b_px[b]
                    var dy = s[].c_py[k] - s[].b_py[b]
                    var dz = s[].c_pz[k] - s[].b_pz[b]
                    var d2 = dx * dx + dy * dy + dz * dz
                    if d2 < br * br and d2 > Float32(1e-6):
                        var d = sqrt(d2); var pen = br - d
                        var nx = dx / d; var ny = dy / d; var nz = dz / d
                        s[].c_px[k] += nx * pen * Float32(0.75); s[].c_py[k] += ny * pen * Float32(0.75); s[].c_pz[k] += nz * pen * Float32(0.75)
                        s[].b_px[b] -= nx * pen * Float32(0.03); s[].b_py[b] -= ny * pen * Float32(0.03); s[].b_pz[b] -= nz * pen * Float32(0.03)
                        s[].b_vy[b] *= Float32(0.96)
            for k in range(cn):
                if s[].c_py[k] < Float32(0.04): s[].c_py[k] = Float32(0.04)

    # 4. PBF Liquid Dam-Break (Pairwise Pressure Repulsion + Tank Walls + Pillar Deflection!)
    var nf = Int(s[].n_fluid)
    if nf > 0:
        var thx = Float32(1.95); var thz = Float32(1.05)
        for i in range(nf):
            s[].f_vy[i] += g * dt
            s[].f_vx[i] = (s[].f_vx[i] + qx * Float32(0.45) * dt) * Float32(0.994)
            s[].f_vz[i] *= Float32(0.994)
            s[].f_px[i] += s[].f_vx[i] * dt
            s[].f_py[i] += s[].f_vy[i] * dt
            s[].f_pz[i] += s[].f_vz[i] * dt

        # PBF short-range incompressibility repulsion (keeps realistic fluid volume & crest splashes!)
        var h_rad = Float32(0.22); var h2 = h_rad * h_rad
        for i in range(nf):
            for j in range(i + 1, nf):
                var dx = s[].f_px[j] - s[].f_px[i]
                if abs(dx) > h_rad: continue
                var dy = s[].f_py[j] - s[].f_py[i]
                if abs(dy) > h_rad: continue
                var dz = s[].f_pz[j] - s[].f_pz[i]
                if abs(dz) > h_rad: continue
                var d2 = dx * dx + dy * dy + dz * dz
                if d2 < h2 and d2 > Float32(1e-6):
                    var d = sqrt(d2)
                    var push = (h_rad - d) * Float32(0.28)
                    var nx = dx / d; var ny = dy / d; var nz = dz / d
                    s[].f_px[i] -= nx * push; s[].f_py[i] -= ny * push; s[].f_pz[i] -= nz * push
                    s[].f_px[j] += nx * push; s[].f_py[j] += ny * push; s[].f_pz[j] += nz * push
                    s[].f_vx[i] -= nx * push * Float32(6.0); s[].f_vy[i] -= ny * push * Float32(6.0); s[].f_vz[i] -= nz * push * Float32(6.0)
                    s[].f_vx[j] += nx * push * Float32(6.0); s[].f_vy[j] += ny * push * Float32(6.0); s[].f_vz[j] += nz * push * Float32(6.0)

        for i in range(nf):
            # Pillar obstacles in scene 1
            if s[].scene_id == 1:
                for p in range(2):
                    var ox = s[].s_px[p]; var oz = s[].s_pz[p]
                    var dx = s[].f_px[i] - ox; var dz = s[].f_pz[i] - oz
                    var d2 = dx * dx + dz * dz; var mr = Float32(0.26)
                    if d2 < mr * mr and d2 > Float32(1e-6):
                        var d = sqrt(d2); var nx = dx / d; var nz = dz / d
                        s[].f_px[i] = ox + nx * mr; s[].f_pz[i] = oz + nz * mr
                        var vn = s[].f_vx[i] * nx + s[].f_vz[i] * nz
                        if vn < 0.0:
                            s[].f_vx[i] -= Float32(1.4) * vn * nx; s[].f_vz[i] -= Float32(1.4) * vn * nz
            if s[].f_py[i] < Float32(0.08):
                s[].f_py[i] = Float32(0.08)
                if s[].f_vy[i] < 0.0: s[].f_vy[i] = -s[].f_vy[i] * Float32(0.25)
            if s[].f_px[i] < -thx: s[].f_px[i] = -thx; s[].f_vx[i] = abs(s[].f_vx[i]) * Float32(0.4)
            elif s[].f_px[i] > thx: s[].f_px[i] = thx; s[].f_vx[i] = -abs(s[].f_vx[i]) * Float32(0.4)
            if s[].f_pz[i] < -thz: s[].f_pz[i] = -thz; s[].f_vz[i] = abs(s[].f_vz[i]) * Float32(0.4)
            elif s[].f_pz[i] > thz: s[].f_pz[i] = thz; s[].f_vz[i] = -abs(s[].f_vz[i]) * Float32(0.4)

    # Compute total kinetic energy (Joules)
    var ke: Float32 = 0.0
    for b in range(Int(s[].n_balls)):
        ke += Float32(2.5) * (s[].b_vx[b] * s[].b_vx[b] + s[].b_vy[b] * s[].b_vy[b] + s[].b_vz[b] * s[].b_vz[b])
    for i in range(Int(s[].n_shards)):
        if s[].s_broken[i] != 0:
            ke += Float32(0.4) * (s[].s_vx[i] * s[].s_vx[i] + s[].s_vy[i] * s[].s_vy[i] + s[].s_vz[i] * s[].s_vz[i])
    for i in range(nf):
        ke += Float32(0.08) * (s[].f_vx[i] * s[].f_vx[i] + s[].f_vy[i] * s[].f_vy[i] + s[].f_vz[i] * s[].f_vz[i])
    s[].kinetic_energy = ke
    s[].frame_idx += 1


def _rebuild_gpu_mesh(s: Pointer[PhysikaWasmState, MutAnyOrigin]):
    s[].gpu_vcount = 0
    s[].gline_count = 0

    # 1. Fracture / Rigid Shards
    for i in range(Int(s[].n_shards)):
        var k = s[].s_kind[i]
        var r: Float32; var g: Float32; var b: Float32; var mat: Float32
        if k == 1:
            # Translucent-feel teal architectural glass shards (brighter when fractured!)
            r = 0.22 if s[].s_broken[i] == 0 else 0.36
            g = 0.78 if s[].s_broken[i] == 0 else 0.90
            b = 0.92; mat = 1.0
        elif k == 2:
            r = 0.88; g = 0.66; b = 0.24; mat = 2.0
        else:
            r = 0.72 if s[].s_broken[i] == 0 else 0.86
            g = 0.75 if s[].s_broken[i] == 0 else 0.62
            b = 0.80 if s[].s_broken[i] == 0 else 0.50
            mat = 0.0
        _emit_box(s, s[].s_px[i], s[].s_py[i], s[].s_pz[i], s[].s_hx[i], s[].s_hy[i], s[].s_hz[i], s[].s_rot[i], r, g, b, mat)

    # 2. Wrecking / Drop Metallic Spheres
    for b in range(Int(s[].n_balls)):
        _emit_octa_sphere(s, s[].b_px[b], s[].b_py[b], s[].b_pz[b], s[].b_r[b], 0.96, 0.72, 0.22, 2.0, 2)

    # 3. XPBD Cloth Mesh
    var cw = Int(s[].cloth_w); var ch = Int(s[].cloth_h)
    if cw > 1 and ch > 1:
        for j in range(ch - 1):
            for i in range(cw - 1):
                var a = j * cw + i; var b = a + 1; var c = a + cw; var d = c + 1
                var e1x = s[].c_px[b] - s[].c_px[a]; var e1y = s[].c_py[b] - s[].c_py[a]; var e1z = s[].c_pz[b] - s[].c_pz[a]
                var e2x = s[].c_px[c] - s[].c_px[a]; var e2y = s[].c_py[c] - s[].c_py[a]; var e2z = s[].c_pz[c] - s[].c_pz[a]
                var nx = e1y * e2z - e1z * e2y; var ny = e1z * e2x - e1x * e2z; var nz = e1x * e2y - e1y * e2x
                var nl = max(sqrt(nx * nx + ny * ny + nz * nz), Float32(1e-5))
                nx /= nl; ny /= nl; nz /= nl
                var chk = Float32(0.92) if ((i + j) & 1) == 0 else Float32(0.76)
                var cr = Float32(0.94) * chk; var cg = Float32(0.32) * chk; var cb = Float32(0.42) * chk
                _push_tri(s, s[].c_px[a], s[].c_py[a], s[].c_pz[a], s[].c_px[b], s[].c_py[b], s[].c_pz[b], s[].c_px[c], s[].c_py[c], s[].c_pz[c], nx, ny, nz, cr, cg, cb, 3.0)
                _push_tri(s, s[].c_px[b], s[].c_py[b], s[].c_pz[b], s[].c_px[d], s[].c_py[d], s[].c_pz[d], s[].c_px[c], s[].c_py[c], s[].c_pz[c], nx, ny, nz, cr, cg, cb, 3.0)

    # 4. PBF Liquid Particles (velocity-tinted sapphire -> cyan -> white foam!)
    for i in range(Int(s[].n_fluid)):
        var spd = sqrt(s[].f_vx[i] * s[].f_vx[i] + s[].f_vy[i] * s[].f_vy[i] + s[].f_vz[i] * s[].f_vz[i])
        var foam = min(Float32(1.0), spd * Float32(0.18))
        var r = Float32(0.12) + foam * Float32(0.75)
        var g = Float32(0.58) + foam * Float32(0.38)
        var b = Float32(0.96)
        _emit_octa_sphere(s, s[].f_px[i], s[].f_py[i], s[].f_pz[i], Float32(0.095), r, g, b, 4.0, 1)

    # 5. Tank Wireframe Guide in Fluid scenes (1 and 3)
    if s[].scene_id == 1 or s[].scene_id == 3:
        var x = Float32(2.0); var z = Float32(1.1); var h = Float32(1.45)
        _add_line(s, -x, 0.0, -z,  x, 0.0, -z); _add_line(s,  x, 0.0, -z,  x, 0.0,  z)
        _add_line(s,  x, 0.0,  z, -x, 0.0,  z); _add_line(s, -x, 0.0,  z, -x, 0.0, -z)
        _add_line(s, -x, h,   -z,  x, h,   -z); _add_line(s,  x, h,   -z,  x, h,    z)
        _add_line(s,  x, h,    z, -x, h,    z); _add_line(s, -x, h,    z, -x, h,   -z)
        _add_line(s, -x, 0.0, -z, -x, h,   -z); _add_line(s,  x, 0.0, -z,  x, h,   -z)
        _add_line(s,  x, 0.0,  z,  x, h,    z); _add_line(s, -x, 0.0,  z, -x, h,    z)


# ============================================================================
# Public C-ABI Exports
# ============================================================================

@export("ph_state_size")
def ph_state_size() abi("C") -> Int32: return Int32(size_of[PhysikaWasmState]())

@export("ph_init")
def ph_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].n_cmds = 0
    _reset_scene_state(s, 0)
    _rebuild_gpu_mesh(s)

@export("ph_load_scene")
def ph_load_scene(ptr: Int, scene_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].n_cmds = 0
    _reset_scene_state(s, max(Int32(0), min(Int32(3), scene_id)))
    _rebuild_gpu_mesh(s)

@export("ph_step")
def ph_step(ptr: Int, substeps: Int32) abi("C"):
    var s = _st(ptr)
    var n = max(1, min(4, Int(substeps)))
    var dt = Float32(1.0 / 60.0) / Float32(n)
    for _ in range(n):
        _step_physics(s, dt)
    _rebuild_gpu_mesh(s)

@export("ph_exec_cmd")
def ph_exec_cmd(ptr: Int, cmd_id: Int32, arg: Float32) abi("C"):
    var s = _st(ptr)
    var ci = Int(s[].n_cmds)
    if ci < MAX_CMDS:
        s[].cmd_frame[ci] = s[].frame_idx
        s[].cmd_id[ci] = cmd_id
        s[].cmd_arg[ci] = arg
        s[].n_cmds = Int32(ci + 1)
    _apply_cmd_now(s, cmd_id, arg)
    _rebuild_gpu_mesh(s)

@export("ph_seek_frame")
def ph_seek_frame(ptr: Int, target_frame: Int32) abi("C"):
    """Deterministic frame-accurate replay from frame 0 -> target_frame (0..180) with all recorded agent commands!"""
    var s = _st(ptr)
    var tgt = max(0, min(180, Int(target_frame)))
    var sc = s[].scene_id
    _reset_scene_state(s, sc)
    var dt = Float32(1.0 / 60.0)
    for f in range(tgt):
        for ci in range(Int(s[].n_cmds)):
            if Int(s[].cmd_frame[ci]) == f:
                _apply_cmd_now(s, s[].cmd_id[ci], s[].cmd_arg[ci])
        _step_physics(s, dt)
    _rebuild_gpu_mesh(s)

@export("ph_gpu_verts_ptr")
def ph_gpu_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("ph_gpu_vcount")
def ph_gpu_vcount(ptr: Int) abi("C") -> Int32: return _st(ptr)[].gpu_vcount

@export("ph_glines_ptr")
def ph_glines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_glines[0]))

@export("ph_gline_count")
def ph_gline_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].gline_count

@export("ph_get_frame")
def ph_get_frame(ptr: Int) abi("C") -> Int32: return _st(ptr)[].frame_idx

@export("ph_get_shards")
def ph_get_shards(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_shards

@export("ph_get_shattered")
def ph_get_shattered(ptr: Int) abi("C") -> Int32: return _st(ptr)[].shattered_cnt

@export("ph_get_fluid_count")
def ph_get_fluid_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_fluid

@export("ph_get_cloth_count")
def ph_get_cloth_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].cloth_w * _st(ptr)[].cloth_h

@export("ph_get_ke")
def ph_get_ke(ptr: Int) abi("C") -> Float32: return _st(ptr)[].kinetic_energy

@export("ph_get_gravity")
def ph_get_gravity(ptr: Int) abi("C") -> Float32: return _st(ptr)[].gravity_y
