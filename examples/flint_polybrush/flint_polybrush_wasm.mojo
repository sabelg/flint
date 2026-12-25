"""Flint Polybrush — Pure-Mojo 1.3 Freestanding WASM32 SIMD128 Interactive Mesh Sculpting, Painting & Scattering Kernel.

Implements all 5 Unity Polybrush workflows directly in zero-dependency browser WASM32:
  1. Sculpt (`PUSH_PULL`, `FLATTEN`, `INFLATE`, `PINCH`, `NOISE`) with 4 falloff curves
     (`SMOOTH`, `LINEAR`, `SHARP`, `FLAT`), pinned boundaries, and commutative X/Y/Z symmetry.
  2. Volume-preserving Taubin Smooth (`lambda = +0.50`, `mu = -0.53`) via CSR 1-ring adjacency.
  3. Vertex Color Painting (RGBA + channel mask + flood fill).
  4. 4-Channel Normalized Texture Splat Painting (`R + G + B + A == 1.0` strictly enforced).
  5. Möller-Trumbore surface raycast + brush-radius Poisson-disk Prefab Scattering with
     slope filter, symmetry mirroring, brush erase, and automatic surface re-snapping
     whenever the mesh is sculpted or smoothed underneath scattered prefabs.
  6. 12-level Undo / Redo ring stack and 3 built-in showcase presets (`Alpine Terrain`,
     `Clay Sculpt Sphere`, `Volcanic Crater Island`).
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime PB_PI: Float32 = 3.141592653589793
comptime PB_TAU: Float32 = 6.283185307179586

comptime MAX_VERTS: Int = 4225    # 65x65 terrain grid or 48x32 sphere
comptime MAX_TRIS: Int = 8192     # 64x64*2 = 8192 tris
comptime MAX_ADJ: Int = 26000     # ~6 neighbors per vertex
comptime MAX_INST: Int = 512      # scattered prefab instances
comptime MAX_UNDO: Int = 12       # undo/redo levels

# Sculpt Ops
comptime SCULPT_PUSH_PULL: Int32 = 0
comptime SCULPT_FLATTEN: Int32 = 1
comptime SCULPT_INFLATE: Int32 = 2
comptime SCULPT_PINCH: Int32 = 3
comptime SCULPT_NOISE: Int32 = 4

# Falloff Curves
comptime FALLOFF_SMOOTH: Int32 = 0
comptime FALLOFF_LINEAR: Int32 = 1
comptime FALLOFF_SHARP: Int32 = 2
comptime FALLOFF_FLAT: Int32 = 3

# Symmetry Masks
comptime MIRROR_X: Int32 = 1
comptime MIRROR_Y: Int32 = 2
comptime MIRROR_Z: Int32 = 4


struct PolybrushWasmState:
    var preset_id: Int32
    var vert_count: Int32
    var tri_count: Int32
    var inst_count: Int32
    var undo_count: Int32
    var redo_count: Int32

    # Interleaved render / physics mesh buffers (zero-copy to JS/WebGPU)
    var pos: Array[Float32, MAX_VERTS * 3]
    var nrm: Array[Float32, MAX_VERTS * 3]
    var uv: Array[Float32, MAX_VERTS * 2]
    var col: Array[Float32, MAX_VERTS * 4]
    var splat: Array[Float32, MAX_VERTS * 4]
    var pinned: Array[Int32, MAX_VERTS]
    var indices: Array[UInt32, MAX_TRIS * 3]

    # Scratch buffer for commutative symmetry & Taubin ping-pong
    var tmp_pos: Array[Float32, MAX_VERTS * 3]

    # CSR 1-ring adjacency for Taubin smooth
    var adj_off: Array[Int32, MAX_VERTS + 1]
    var adj_nbr: Array[Int32, MAX_ADJ]

    # Scattered prefab instances: 12 floats each:
    # [0]=prefab_id, [1]=tri_idx, [2]=bary_u, [3]=bary_v,
    # [4..6]=pos.xyz, [7..9]=nrm.xyz, [10]=rot_y, [11]=scale
    var inst: Array[Float32, MAX_INST * 12]

    # Raycast result buffer: [0]=hit, [1]=t, [2]=tri, [3..5]=pos.xyz, [6..8]=nrm.xyz, [9]=u, [10]=v
    var hit: Array[Float32, 12]

    # Undo/Redo snapshots (stack index 0..undo_count-1, redo stored from MAX_UNDO-1 downward)
    var undo_pos: Array[Float32, MAX_UNDO * MAX_VERTS * 3]
    var undo_col: Array[Float32, MAX_UNDO * MAX_VERTS * 4]
    var undo_splat: Array[Float32, MAX_UNDO * MAX_VERTS * 4]
    var undo_inst_n: Array[Int32, MAX_UNDO]


@always_inline
def _st(ptr: Int) -> Pointer[PolybrushWasmState, MutAnyOrigin]:
    return Pointer[PolybrushWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _hash01(seed: Int32) -> Float32:
    var x = UInt32(seed) * UInt32(747796405) + UInt32(2891336453)
    x = ((x >> ((x >> UInt32(28)) + UInt32(4))) ^ x) * UInt32(277803737)
    x = (x >> UInt32(22)) ^ x
    return Float32(x & UInt32(0xFFFF)) / Float32(65535.0)


@always_inline
def _hash_signed(seed: Int32) -> Float32:
    return _hash01(seed) * Float32(2.0) - Float32(1.0)


@always_inline
def _eval_falloff(dist: Float32, radius: Float32, curve: Int32) -> Float32:
    if radius <= Float32(1.0e-6) or dist >= radius:
        return Float32(0.0)
    var t = _clamp01(dist / radius)
    if curve == FALLOFF_FLAT:
        return Float32(1.0)
    if curve == FALLOFF_LINEAR:
        return Float32(1.0) - t
    if curve == FALLOFF_SHARP:
        var u = Float32(1.0) - t
        return u * u * u
    var s = t * t * (Float32(3.0) - Float32(2.0) * t)
    return Float32(1.0) - s


@always_inline
def _sculpt_vertex(
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    pin: Int32,
    cx: Float32, cy: Float32, cz: Float32,
    bnx: Float32, bny: Float32, bnz: Float32,
    radius: Float32, strength: Float32,
    op: Int32, falloff: Int32,
    seed: Int32, v_idx: Int32,
) -> Tuple[Float32, Float32, Float32]:
    if pin != Int32(0):
        return (px, py, pz)
    var dx = px - cx
    var dy = py - cy
    var dz = pz - cz
    var dist = sqrt(dx * dx + dy * dy + dz * dz)
    var fw = _eval_falloff(dist, radius, falloff)
    if fw <= Float32(0.0):
        return (px, py, pz)
    var amt = strength * fw
    if op == SCULPT_PUSH_PULL:
        return (px + bnx * amt, py + bny * amt, pz + bnz * amt)
    if op == SCULPT_INFLATE:
        return (px + nx * amt, py + ny * amt, pz + nz * amt)
    if op == SCULPT_FLATTEN:
        var signed_d = dx * bnx + dy * bny + dz * bnz
        var k = _clamp01(abs(amt))
        return (px - bnx * (signed_d * k), py - bny * (signed_d * k), pz - bnz * (signed_d * k))
    if op == SCULPT_PINCH:
        var k = max(Float32(-0.85), min(Float32(0.85), amt))
        return (px - dx * k, py - dy * k, pz - dz * k)
    var h = _hash_signed(v_idx * Int32(1973) + seed * Int32(9277) + Int32(17))
    return (px + bnx * (amt * h), py + bny * (amt * h), pz + bnz * (amt * h))


def _recompute_normals(mut s: PolybrushWasmState):
    var nv = Int(s.vert_count)
    var nt = Int(s.tri_count)
    for i in range(nv * 3):
        s.nrm[i] = Float32(0.0)
    for t in range(nt):
        var i0 = Int(s.indices[t * 3 + 0])
        var i1 = Int(s.indices[t * 3 + 1])
        var i2 = Int(s.indices[t * 3 + 2])
        var p0x = s.pos[i0 * 3 + 0]; var p0y = s.pos[i0 * 3 + 1]; var p0z = s.pos[i0 * 3 + 2]
        var e1x = s.pos[i1 * 3 + 0] - p0x; var e1y = s.pos[i1 * 3 + 1] - p0y; var e1z = s.pos[i1 * 3 + 2] - p0z
        var e2x = s.pos[i2 * 3 + 0] - p0x; var e2y = s.pos[i2 * 3 + 1] - p0y; var e2z = s.pos[i2 * 3 + 2] - p0z
        var fx = e1y * e2z - e1z * e2y
        var fy = e1z * e2x - e1x * e2z
        var fz = e1x * e2y - e1y * e2x
        s.nrm[i0 * 3 + 0] += fx; s.nrm[i0 * 3 + 1] += fy; s.nrm[i0 * 3 + 2] += fz
        s.nrm[i1 * 3 + 0] += fx; s.nrm[i1 * 3 + 1] += fy; s.nrm[i1 * 3 + 2] += fz
        s.nrm[i2 * 3 + 0] += fx; s.nrm[i2 * 3 + 1] += fy; s.nrm[i2 * 3 + 2] += fz
    for v in range(nv):
        var nx = s.nrm[v * 3 + 0]; var ny = s.nrm[v * 3 + 1]; var nz = s.nrm[v * 3 + 2]
        var l = sqrt(nx * nx + ny * ny + nz * nz)
        if l > Float32(1.0e-7):
            s.nrm[v * 3 + 0] = nx / l
            s.nrm[v * 3 + 1] = ny / l
            s.nrm[v * 3 + 2] = nz / l
        else:
            s.nrm[v * 3 + 0] = Float32(0.0)
            s.nrm[v * 3 + 1] = Float32(1.0)
            s.nrm[v * 3 + 2] = Float32(0.0)


def _resnap_scatter(mut s: PolybrushWasmState):
    var nt = Int(s.tri_count)
    var ni = Int(s.inst_count)
    for k in range(ni):
        var o = k * 12
        var ti = Int(s.inst[o + 1] + Float32(0.5))
        if ti < 0 or ti >= nt:
            continue
        var u = s.inst[o + 2]
        var v = s.inst[o + 3]
        var w = Float32(1.0) - u - v
        var i0 = Int(s.indices[ti * 3 + 0])
        var i1 = Int(s.indices[ti * 3 + 1])
        var i2 = Int(s.indices[ti * 3 + 2])
        s.inst[o + 4] = s.pos[i0 * 3 + 0] * w + s.pos[i1 * 3 + 0] * u + s.pos[i2 * 3 + 0] * v
        s.inst[o + 5] = s.pos[i0 * 3 + 1] * w + s.pos[i1 * 3 + 1] * u + s.pos[i2 * 3 + 1] * v
        s.inst[o + 6] = s.pos[i0 * 3 + 2] * w + s.pos[i1 * 3 + 2] * u + s.pos[i2 * 3 + 2] * v
        var nx = s.nrm[i0 * 3 + 0] * w + s.nrm[i1 * 3 + 0] * u + s.nrm[i2 * 3 + 0] * v
        var ny = s.nrm[i0 * 3 + 1] * w + s.nrm[i1 * 3 + 1] * u + s.nrm[i2 * 3 + 1] * v
        var nz = s.nrm[i0 * 3 + 2] * w + s.nrm[i1 * 3 + 2] * u + s.nrm[i2 * 3 + 2] * v
        var nl = sqrt(nx * nx + ny * ny + nz * nz)
        if nl > Float32(1.0e-7):
            s.inst[o + 7] = nx / nl; s.inst[o + 8] = ny / nl; s.inst[o + 9] = nz / nl


def _build_grid_adjacency(mut s: PolybrushWasmState, grid_n: Int):
    var off: Int = 0
    for iz in range(grid_n):
        for ix in range(grid_n):
            var v = iz * grid_n + ix
            s.adj_off[v] = Int32(off)
            if ix > 0:
                s.adj_nbr[off] = Int32(v - 1); off += 1
            if ix + 1 < grid_n:
                s.adj_nbr[off] = Int32(v + 1); off += 1
            if iz > 0:
                s.adj_nbr[off] = Int32(v - grid_n); off += 1
            if iz + 1 < grid_n:
                s.adj_nbr[off] = Int32(v + grid_n); off += 1
            if ix > 0 and iz > 0:
                s.adj_nbr[off] = Int32(v - grid_n - 1); off += 1
            if ix + 1 < grid_n and iz + 1 < grid_n:
                s.adj_nbr[off] = Int32(v + grid_n + 1); off += 1
    s.adj_off[grid_n * grid_n] = Int32(off)


def _build_sphere_adjacency(mut s: PolybrushWasmState, nu: Int, nv: Int):
    var off: Int = 0
    var bot_idx = 1 + (nv - 1) * nu
    # Top pole (0)
    s.adj_off[0] = Int32(off)
    for iu in range(nu):
        s.adj_nbr[off] = Int32(1 + iu); off += 1
    # Interior rings
    for iv in range(1, nv):
        for iu in range(nu):
            var v = 1 + (iv - 1) * nu + iu
            s.adj_off[v] = Int32(off)
            var prev_u = (iu + nu - 1) % nu
            var next_u = (iu + 1) % nu
            s.adj_nbr[off] = Int32(1 + (iv - 1) * nu + prev_u); off += 1
            s.adj_nbr[off] = Int32(1 + (iv - 1) * nu + next_u); off += 1
            if iv == 1:
                s.adj_nbr[off] = Int32(0); off += 1
            else:
                s.adj_nbr[off] = Int32(1 + (iv - 2) * nu + iu); off += 1
            if iv == nv - 1:
                s.adj_nbr[off] = Int32(bot_idx); off += 1
            else:
                s.adj_nbr[off] = Int32(1 + iv * nu + iu); off += 1
    # Bottom pole
    s.adj_off[bot_idx] = Int32(off)
    var last_ring = 1 + (nv - 2) * nu
    for iu in range(nu):
        s.adj_nbr[off] = Int32(last_ring + iu); off += 1
    s.adj_off[bot_idx + 1] = Int32(off)


def _copy_snapshot_save(mut s: PolybrushWasmState, slot: Int):
    var nv = Int(s.vert_count)
    var p_base = slot * MAX_VERTS * 3
    var c_base = slot * MAX_VERTS * 4
    for i in range(nv * 3):
        s.undo_pos[p_base + i] = s.pos[i]
    for i in range(nv * 4):
        s.undo_col[c_base + i] = s.col[i]
        s.undo_splat[c_base + i] = s.splat[i]
    s.undo_inst_n[slot] = s.inst_count


def _copy_snapshot_load(mut s: PolybrushWasmState, slot: Int):
    var nv = Int(s.vert_count)
    var p_base = slot * MAX_VERTS * 3
    var c_base = slot * MAX_VERTS * 4
    for i in range(nv * 3):
        s.pos[i] = s.undo_pos[p_base + i]
    for i in range(nv * 4):
        s.col[i] = s.undo_col[c_base + i]
        s.splat[i] = s.undo_splat[c_base + i]
    s.inst_count = min(s.inst_count, s.undo_inst_n[slot]) if s.undo_inst_n[slot] <= Int32(MAX_INST) else s.inst_count
    s.inst_count = s.undo_inst_n[slot]
    _recompute_normals(s)
    _resnap_scatter(s)


def _push_undo_internal(mut s: PolybrushWasmState):
    # Clear redo tail
    s.redo_count = 0
    if Int(s.undo_count) >= MAX_UNDO - 1:
        # Shift down by 1 slot to keep most recent history
        for k in range(MAX_UNDO - 2):
            var dp = k * MAX_VERTS * 3
            var sp = (k + 1) * MAX_VERTS * 3
            var dc = k * MAX_VERTS * 4
            var sc = (k + 1) * MAX_VERTS * 4
            var nv = Int(s.vert_count)
            for i in range(nv * 3):
                s.undo_pos[dp + i] = s.undo_pos[sp + i]
            for i in range(nv * 4):
                s.undo_col[dc + i] = s.undo_col[sc + i]
                s.undo_splat[dc + i] = s.undo_splat[sc + i]
            s.undo_inst_n[k] = s.undo_inst_n[k + 1]
        s.undo_count = Int32(MAX_UNDO - 2)
    _copy_snapshot_save(s, Int(s.undo_count))
    s.undo_count += 1


def _raycast_internal(
    mut s: PolybrushWasmState,
    ox: Float32, oy: Float32, oz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
) -> Int32:
    var dl = sqrt(dx * dx + dy * dy + dz * dz)
    if dl <= Float32(1.0e-7):
        s.hit[0] = Float32(0.0)
        return Int32(0)
    var rdx = dx / dl; var rdy = dy / dl; var rdz = dz / dl
    var best_t: Float32 = Float32(1.0e30)
    var best_tri: Int = -1
    var best_u: Float32 = Float32(0.0)
    var best_v: Float32 = Float32(0.0)
    var nt = Int(s.tri_count)

    for t in range(nt):
        var i0 = Int(s.indices[t * 3 + 0])
        var i1 = Int(s.indices[t * 3 + 1])
        var i2 = Int(s.indices[t * 3 + 2])
        var v0x = s.pos[i0 * 3 + 0]; var v0y = s.pos[i0 * 3 + 1]; var v0z = s.pos[i0 * 3 + 2]
        var e1x = s.pos[i1 * 3 + 0] - v0x; var e1y = s.pos[i1 * 3 + 1] - v0y; var e1z = s.pos[i1 * 3 + 2] - v0z
        var e2x = s.pos[i2 * 3 + 0] - v0x; var e2y = s.pos[i2 * 3 + 1] - v0y; var e2z = s.pos[i2 * 3 + 2] - v0z
        var hx = rdy * e2z - rdz * e2y
        var hy = rdz * e2x - rdx * e2z
        var hz = rdx * e2y - rdy * e2x
        var a = e1x * hx + e1y * hy + e1z * hz
        if abs(a) < Float32(1.0e-7):
            continue
        var inv_a = Float32(1.0) / a
        var sx = ox - v0x; var sy = oy - v0y; var sz = oz - v0z
        var u = inv_a * (sx * hx + sy * hy + sz * hz)
        if u < Float32(0.0) or u > Float32(1.0):
            continue
        var qx = sy * e1z - sz * e1y
        var qy = sz * e1x - sx * e1z
        var qz = sx * e1y - sy * e1x
        var v = inv_a * (rdx * qx + rdy * qy + rdz * qz)
        if v < Float32(0.0) or (u + v) > Float32(1.0):
            continue
        var dist_t = inv_a * (e2x * qx + e2y * qy + e2z * qz)
        if dist_t > Float32(1.0e-5) and dist_t < best_t:
            best_t = dist_t
            best_tri = t
            best_u = u
            best_v = v

    if best_tri < 0:
        s.hit[0] = Float32(0.0)
        return Int32(0)

    var w = Float32(1.0) - best_u - best_v
    var j0 = Int(s.indices[best_tri * 3 + 0])
    var j1 = Int(s.indices[best_tri * 3 + 1])
    var j2 = Int(s.indices[best_tri * 3 + 2])
    var nx = s.nrm[j0 * 3 + 0] * w + s.nrm[j1 * 3 + 0] * best_u + s.nrm[j2 * 3 + 0] * best_v
    var ny = s.nrm[j0 * 3 + 1] * w + s.nrm[j1 * 3 + 1] * best_u + s.nrm[j2 * 3 + 1] * best_v
    var nz = s.nrm[j0 * 3 + 2] * w + s.nrm[j1 * 3 + 2] * best_u + s.nrm[j2 * 3 + 2] * best_v
    var nl = sqrt(nx * nx + ny * ny + nz * nz)
    if nl > Float32(1.0e-7):
        nx /= nl; ny /= nl; nz /= nl
    s.hit[0] = Float32(1.0)
    s.hit[1] = best_t
    s.hit[2] = Float32(best_tri)
    s.hit[3] = ox + rdx * best_t
    s.hit[4] = oy + rdy * best_t
    s.hit[5] = oz + rdz * best_t
    s.hit[6] = nx; s.hit[7] = ny; s.hit[8] = nz
    s.hit[9] = best_u; s.hit[10] = best_v
    return Int32(1)


def _scatter_internal(
    mut s: PolybrushWasmState,
    cx: Float32, cy: Float32, cz: Float32,
    radius: Float32, prefab_id: Int32, min_spacing: Float32,
    max_slope_deg: Float32, count: Int32, mirror_mask: Int32, seed: Int32,
) -> Int32:
    var sx_n = 2 if (mirror_mask & MIRROR_X) != 0 else 1
    var sz_n = 2 if (mirror_mask & MIRROR_Z) != 0 else 1
    var min_ny = cos(max_slope_deg * (PB_PI / Float32(180.0)))
    var sp2 = min_spacing * min_spacing
    var added: Int32 = 0
    var attempts = max(4, Int(count) * 4)

    for ix in range(sx_n):
        var mx: Float32 = Float32(1.0) if ix == 0 else Float32(-1.0)
        for iz in range(sz_n):
            var mz: Float32 = Float32(1.0) if iz == 0 else Float32(-1.0)
            var scx = cx * mx
            var scz = cz * mz
            var placed_here: Int32 = 0
            for k in range(attempts):
                if placed_here >= count or Int(s.inst_count) >= MAX_INST:
                    break
                var st_seed = seed + Int32(k * 73 + ix * 997 + iz * 1993)
                var rr = radius * sqrt(_hash01(st_seed))
                var ang = PB_TAU * _hash01(st_seed + Int32(31))
                var px = scx + cos(ang) * rr
                var pz = scz + sin(ang) * rr
                if _raycast_internal(s, px, cy + Float32(20.0), pz, Float32(0.0), Float32(-1.0), Float32(0.0)) == Int32(0):
                    continue
                if s.hit[7] < min_ny:
                    continue
                var hx = s.hit[3]; var hy = s.hit[4]; var hz = s.hit[5]
                var too_close = False
                for m in range(Int(s.inst_count)):
                    var mo = m * 12
                    var ddx = s.inst[mo + 4] - hx
                    var ddy = s.inst[mo + 5] - hy
                    var ddz = s.inst[mo + 6] - hz
                    if ddx * ddx + ddy * ddy + ddz * ddz < sp2:
                        too_close = True
                        break
                if too_close:
                    continue
                var o = Int(s.inst_count) * 12
                var rot_y = PB_TAU * _hash01(st_seed + Int32(71))
                var sc = Float32(0.75) + Float32(0.55) * _hash01(st_seed + Int32(113))
                s.inst[o + 0] = Float32(prefab_id)
                s.inst[o + 1] = s.hit[2]
                s.inst[o + 2] = s.hit[9]
                s.inst[o + 3] = s.hit[10]
                s.inst[o + 4] = hx; s.inst[o + 5] = hy; s.inst[o + 6] = hz
                s.inst[o + 7] = s.hit[6]; s.inst[o + 8] = s.hit[7]; s.inst[o + 9] = s.hit[8]
                s.inst[o + 10] = rot_y
                s.inst[o + 11] = sc
                s.inst_count += 1
                placed_here += 1
                added += 1
    return added


def _init_terrain(mut s: PolybrushWasmState, grid_n: Int, span_m: Float32, volcano: Bool):
    var n = grid_n
    s.vert_count = Int32(n * n)
    s.tri_count = Int32((n - 1) * (n - 1) * 2)
    s.inst_count = 0
    s.undo_count = 0
    s.redo_count = 0
    var half = span_m * Float32(0.5)
    var inv = Float32(1.0) / Float32(n - 1)

    for iz in range(n):
        var v = Float32(iz) * inv
        var z = -half + v * span_m
        for ix in range(n):
            var u = Float32(ix) * inv
            var x = -half + u * span_m
            var idx = iz * n + ix
            var y: Float32
            var r0: Float32; var r1: Float32
            var r2: Float32; var r3: Float32
            var is_b = (ix == 0 or ix == n - 1 or iz == 0 or iz == n - 1)

            if volcano:
                var rad = sqrt(x * x + z * z)
                var rim = max(Float32(0.0), Float32(1.0) - abs(rad - Float32(2.05)) / Float32(1.75))
                var dome = max(Float32(0.0), Float32(1.0) - rad / Float32(4.4))
                var ridge = sin(x * Float32(0.85)) * cos(z * Float32(0.85)) * Float32(0.28)
                y = (dome * Float32(1.1) + rim * rim * Float32(1.35) + ridge) * (Float32(0.0) if is_b else Float32(1.0))
                if rad < Float32(1.25) and not is_b:
                    y -= (Float32(1.0) - rad / Float32(1.25)) * Float32(0.95)
                # Natural HeightLerp splat distribution: grass lowlands, rock slopes, terracotta crater, snow peaks
                var w_snow = _clamp01((y - Float32(1.45)) * Float32(1.2))
                var w_clay = _clamp01((Float32(1.35) - rad) * Float32(0.85))
                var w_rock = _clamp01((y - Float32(0.55)) * Float32(0.75)) * (Float32(1.0) - w_snow)
                var w_grass = max(Float32(0.08), Float32(1.0) - w_snow - w_clay - w_rock)
                var sm = w_grass + w_rock + w_clay + w_snow
                r0 = w_grass / sm; r1 = w_rock / sm; r2 = w_clay / sm; r3 = w_snow / sm
            else:
                var rad = sqrt(x * x + z * z)
                var hills = (
                    sin(x * Float32(0.55) + Float32(0.4)) * cos(z * Float32(0.52)) * Float32(0.62)
                    + sin((x + z) * Float32(0.95)) * Float32(0.22)
                ) * max(Float32(0.0), Float32(1.0) - rad / Float32(5.6))
                y = Float32(0.0) if is_b else (hills + Float32(0.30) * max(Float32(0.0), Float32(1.0) - rad / Float32(3.8)))
                var w_snow = _clamp01((y - Float32(0.65)) * Float32(1.4))
                var w_rock = _clamp01((y - Float32(0.20)) * Float32(1.1)) * (Float32(1.0) - w_snow)
                var w_grass = max(Float32(0.15), Float32(1.0) - w_snow - w_rock)
                var sm = w_grass + w_rock + w_snow
                r0 = w_grass / sm; r1 = w_rock / sm; r2 = Float32(0.0); r3 = w_snow / sm

            s.pos[idx * 3 + 0] = x; s.pos[idx * 3 + 1] = y; s.pos[idx * 3 + 2] = z
            s.uv[idx * 2 + 0] = u; s.uv[idx * 2 + 1] = v
            s.col[idx * 4 + 0] = Float32(1.0); s.col[idx * 4 + 1] = Float32(1.0)
            s.col[idx * 4 + 2] = Float32(1.0); s.col[idx * 4 + 3] = Float32(1.0)
            s.splat[idx * 4 + 0] = r0; s.splat[idx * 4 + 1] = r1
            s.splat[idx * 4 + 2] = r2; s.splat[idx * 4 + 3] = r3
            s.pinned[idx] = Int32(1) if is_b else Int32(0)

    var t_idx = 0
    for iz in range(n - 1):
        for ix in range(n - 1):
            var i00 = UInt32(iz * n + ix)
            var i10 = UInt32(iz * n + ix + 1)
            var i01 = UInt32((iz + 1) * n + ix)
            var i11 = UInt32((iz + 1) * n + ix + 1)
            s.indices[t_idx * 3 + 0] = i00; s.indices[t_idx * 3 + 1] = i01; s.indices[t_idx * 3 + 2] = i11
            t_idx += 1
            s.indices[t_idx * 3 + 0] = i00; s.indices[t_idx * 3 + 1] = i11; s.indices[t_idx * 3 + 2] = i10
            t_idx += 1

    _build_grid_adjacency(s, n)
    _recompute_normals(s)

    if volcano:
        # Pre-scatter pines, boulders, and crystals around the showcase island
        _ = _scatter_internal(s, Float32(2.6), Float32(0.0), Float32(2.4), Float32(1.9), Int32(0), Float32(0.42), Float32(42.0), Int32(14), MIRROR_X | MIRROR_Z, Int32(101))
        _ = _scatter_internal(s, Float32(1.8), Float32(0.0), Float32(-1.6), Float32(1.5), Int32(1), Float32(0.55), Float32(48.0), Int32(8), MIRROR_X, Int32(207))
        _ = _scatter_internal(s, Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.1), Int32(2), Float32(0.45), Float32(55.0), Int32(7), Int32(0), Int32(319))


def _init_sphere(mut s: PolybrushWasmState, nu: Int, nv: Int, rad: Float32):
    s.vert_count = Int32(2 + (nv - 1) * nu)
    s.tri_count = Int32(nu * 2 + (nv - 2) * nu * 2)
    s.inst_count = 0
    s.undo_count = 0
    s.redo_count = 0

    # Top pole
    s.pos[0] = Float32(0.0); s.pos[1] = rad; s.pos[2] = Float32(0.0)
    s.uv[0] = Float32(0.5); s.uv[1] = Float32(0.0)
    s.col[0] = Float32(0.84); s.col[1] = Float32(0.76); s.col[2] = Float32(0.70); s.col[3] = Float32(1.0)
    s.splat[0] = Float32(0.0); s.splat[1] = Float32(0.2); s.splat[2] = Float32(0.8); s.splat[3] = Float32(0.0)
    s.pinned[0] = Int32(0)

    for iv in range(1, nv):
        var phi = PB_PI * Float32(iv) / Float32(nv)
        var sp = sin(phi); var cp = cos(phi)
        for iu in range(nu):
            var idx = 1 + (iv - 1) * nu + iu
            var theta = PB_TAU * Float32(iu) / Float32(nu)
            var nx = sp * cos(theta); var ny = cp; var nz = sp * sin(theta)
            s.pos[idx * 3 + 0] = nx * rad; s.pos[idx * 3 + 1] = ny * rad; s.pos[idx * 3 + 2] = nz * rad
            s.uv[idx * 2 + 0] = Float32(iu) / Float32(nu); s.uv[idx * 2 + 1] = Float32(iv) / Float32(nv)
            s.col[idx * 4 + 0] = Float32(0.84); s.col[idx * 4 + 1] = Float32(0.76)
            s.col[idx * 4 + 2] = Float32(0.70); s.col[idx * 4 + 3] = Float32(1.0)
            s.splat[idx * 4 + 0] = Float32(0.0); s.splat[idx * 4 + 1] = Float32(0.2)
            s.splat[idx * 4 + 2] = Float32(0.8); s.splat[idx * 4 + 3] = Float32(0.0)
            s.pinned[idx] = Int32(0)

    var bot = 1 + (nv - 1) * nu
    s.pos[bot * 3 + 0] = Float32(0.0); s.pos[bot * 3 + 1] = -rad; s.pos[bot * 3 + 2] = Float32(0.0)
    s.uv[bot * 2 + 0] = Float32(0.5); s.uv[bot * 2 + 1] = Float32(1.0)
    s.col[bot * 4 + 0] = Float32(0.84); s.col[bot * 4 + 1] = Float32(0.76)
    s.col[bot * 4 + 2] = Float32(0.70); s.col[bot * 4 + 3] = Float32(1.0)
    s.splat[bot * 4 + 0] = Float32(0.0); s.splat[bot * 4 + 1] = Float32(0.2)
    s.splat[bot * 4 + 2] = Float32(0.8); s.splat[bot * 4 + 3] = Float32(0.0)
    s.pinned[bot] = Int32(0)

    var t = 0
    for iu in range(nu):
        var i1 = UInt32(1 + iu)
        var i2 = UInt32(1 + ((iu + 1) % nu))
        s.indices[t * 3 + 0] = UInt32(0); s.indices[t * 3 + 1] = i2; s.indices[t * 3 + 2] = i1
        t += 1
    for iv in range(nv - 2):
        var r0 = 1 + iv * nu
        var r1 = 1 + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            var a = UInt32(r0 + iu); var b = UInt32(r0 + iu1)
            var c = UInt32(r1 + iu); var d = UInt32(r1 + iu1)
            s.indices[t * 3 + 0] = a; s.indices[t * 3 + 1] = b; s.indices[t * 3 + 2] = d
            t += 1
            s.indices[t * 3 + 0] = a; s.indices[t * 3 + 1] = d; s.indices[t * 3 + 2] = c
            t += 1
    var lr = 1 + (nv - 2) * nu
    for iu in range(nu):
        var i1 = UInt32(lr + iu)
        var i2 = UInt32(lr + ((iu + 1) % nu))
        s.indices[t * 3 + 0] = UInt32(bot); s.indices[t * 3 + 1] = i1; s.indices[t * 3 + 2] = i2
        t += 1

    _build_sphere_adjacency(s, nu, nv)
    _recompute_normals(s)


# ============================================================================
# Exported C-ABI WASM Entry Points
# ============================================================================


@export("pb_state_size")
def pb_state_size() abi("C") -> Int32:
    return Int32(size_of[PolybrushWasmState]())


@export("pb_init_preset")
def pb_init_preset(ptr: Int, preset_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].preset_id = preset_id
    if preset_id == Int32(1):
        _init_sphere(s[], 48, 32, Float32(2.35))
    elif preset_id == Int32(2):
        _init_terrain(s[], 64, Float32(10.0), True)
    else:
        _init_terrain(s[], 64, Float32(10.0), False)


@export("pb_begin_stroke")
def pb_begin_stroke(ptr: Int) abi("C"):
    _push_undo_internal(_st(ptr)[])


@export("pb_raycast")
def pb_raycast(
    ptr: Int,
    ox: Float32, oy: Float32, oz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
) abi("C") -> Int32:
    return _raycast_internal(_st(ptr)[], ox, oy, oz, dx, dy, dz)


@export("pb_apply_sculpt")
def pb_apply_sculpt(
    ptr: Int,
    cx: Float32, cy: Float32, cz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    radius: Float32, strength: Float32,
    sculpt_op: Int32, falloff: Int32,
    mirror_mask: Int32, seed: Int32,
) abi("C"):
    var s = _st(ptr)
    var nv = Int(s[].vert_count)
    var nl = sqrt(nx * nx + ny * ny + nz * nz)
    var unx = nx / nl if nl > Float32(1.0e-7) else Float32(0.0)
    var uny = ny / nl if nl > Float32(1.0e-7) else Float32(1.0)
    var unz = nz / nl if nl > Float32(1.0e-7) else Float32(0.0)

    # Snapshot initial pos for order-independent commutative symmetry
    for i in range(nv * 3):
        s[].tmp_pos[i] = s[].pos[i]

    var sx_n = 2 if (mirror_mask & MIRROR_X) != 0 else 1
    var sy_n = 2 if (mirror_mask & MIRROR_Y) != 0 else 1
    var sz_n = 2 if (mirror_mask & MIRROR_Z) != 0 else 1
    var pass_i: Int32 = 0

    for ix in range(sx_n):
        var mx: Float32 = Float32(1.0) if ix == 0 else Float32(-1.0)
        for iy in range(sy_n):
            var my: Float32 = Float32(1.0) if iy == 0 else Float32(-1.0)
            for iz in range(sz_n):
                var mz: Float32 = Float32(1.0) if iz == 0 else Float32(-1.0)
                var scx = cx * mx; var scy = cy * my; var scz = cz * mz
                var snx = unx * mx; var sny = uny * my; var snz = unz * mz
                for v in range(nv):
                    var o = v * 3
                    var p0x = s[].tmp_pos[o + 0]; var p0y = s[].tmp_pos[o + 1]; var p0z = s[].tmp_pos[o + 2]
                    var res = _sculpt_vertex(
                        p0x, p0y, p0z,
                        s[].nrm[o + 0], s[].nrm[o + 1], s[].nrm[o + 2],
                        s[].pinned[v],
                        scx, scy, scz, snx, sny, snz,
                        radius, strength, sculpt_op, falloff,
                        seed + pass_i * Int32(97), Int32(v),
                    )
                    s[].pos[o + 0] += res[0] - p0x
                    s[].pos[o + 1] += res[1] - p0y
                    s[].pos[o + 2] += res[2] - p0z
                pass_i += 1

    _recompute_normals(s[])
    _resnap_scatter(s[])


@export("pb_apply_smooth")
def pb_apply_smooth(
    ptr: Int,
    cx: Float32, cy: Float32, cz: Float32,
    radius: Float32, strength: Float32,
    iters: Int32, falloff: Int32, mirror_mask: Int32,
) abi("C"):
    var s = _st(ptr)
    var nv = Int(s[].vert_count)
    var n_it = max(1, min(12, Int(iters)))
    var lam = Float32(0.50) * _clamp01(abs(strength))
    var mu = Float32(-0.53) * _clamp01(abs(strength))

    var sx_n = 2 if (mirror_mask & MIRROR_X) != 0 else 1
    var sy_n = 2 if (mirror_mask & MIRROR_Y) != 0 else 1
    var sz_n = 2 if (mirror_mask & MIRROR_Z) != 0 else 1

    for ix in range(sx_n):
        var mx: Float32 = Float32(1.0) if ix == 0 else Float32(-1.0)
        for iy in range(sy_n):
            var my: Float32 = Float32(1.0) if iy == 0 else Float32(-1.0)
            for iz in range(sz_n):
                var mz: Float32 = Float32(1.0) if iz == 0 else Float32(-1.0)
                var scx = cx * mx; var scy = cy * my; var scz = cz * mz
                for _ in range(n_it):
                    for pass_k in range(2):
                        var step_w = lam if pass_k == 0 else mu
                        for v in range(nv):
                            var o = v * 3
                            var px = s[].pos[o + 0]; var py = s[].pos[o + 1]; var pz = s[].pos[o + 2]
                            if s[].pinned[v] != Int32(0):
                                s[].tmp_pos[o + 0] = px; s[].tmp_pos[o + 1] = py; s[].tmp_pos[o + 2] = pz
                                continue
                            var dx = px - scx; var dy = py - scy; var dz = pz - scz
                            var fw = _eval_falloff(sqrt(dx * dx + dy * dy + dz * dz), radius, falloff)
                            var b0 = Int(s[].adj_off[v])
                            var b1 = Int(s[].adj_off[v + 1])
                            var deg = b1 - b0
                            if fw <= Float32(0.0) or deg <= 0:
                                s[].tmp_pos[o + 0] = px; s[].tmp_pos[o + 1] = py; s[].tmp_pos[o + 2] = pz
                                continue
                            var ax: Float32 = Float32(0.0); var ay: Float32 = Float32(0.0); var az: Float32 = Float32(0.0)
                            for k in range(b0, b1):
                                var ni = Int(s[].adj_nbr[k]) * 3
                                ax += s[].pos[ni + 0]; ay += s[].pos[ni + 1]; az += s[].pos[ni + 2]
                            var inv_d = Float32(1.0) / Float32(deg)
                            var fac = step_w * fw
                            s[].tmp_pos[o + 0] = px + (ax * inv_d - px) * fac
                            s[].tmp_pos[o + 1] = py + (ay * inv_d - py) * fac
                            s[].tmp_pos[o + 2] = pz + (az * inv_d - pz) * fac
                        for i in range(nv * 3):
                            s[].pos[i] = s[].tmp_pos[i]

    _recompute_normals(s[])
    _resnap_scatter(s[])


@export("pb_apply_paint")
def pb_apply_paint(
    ptr: Int,
    cx: Float32, cy: Float32, cz: Float32,
    radius: Float32, strength: Float32,
    falloff: Int32, mirror_mask: Int32,
    is_splat: Int32,
    tr: Float32, tg: Float32, tb: Float32, ta: Float32,
    ch_mask: Int32, splat_ch: Int32,
) abi("C"):
    var s = _st(ptr)
    var nv = Int(s[].vert_count)
    var sx_n = 2 if (mirror_mask & MIRROR_X) != 0 else 1
    var sy_n = 2 if (mirror_mask & MIRROR_Y) != 0 else 1
    var sz_n = 2 if (mirror_mask & MIRROR_Z) != 0 else 1

    for ix in range(sx_n):
        var mx: Float32 = Float32(1.0) if ix == 0 else Float32(-1.0)
        for iy in range(sy_n):
            var my: Float32 = Float32(1.0) if iy == 0 else Float32(-1.0)
            for iz in range(sz_n):
                var mz: Float32 = Float32(1.0) if iz == 0 else Float32(-1.0)
                var scx = cx * mx; var scy = cy * my; var scz = cz * mz
                for v in range(nv):
                    var po = v * 3
                    var dx = s[].pos[po + 0] - scx
                    var dy = s[].pos[po + 1] - scy
                    var dz = s[].pos[po + 2] - scz
                    var fw = _eval_falloff(sqrt(dx * dx + dy * dy + dz * dz), radius, falloff)
                    if fw <= Float32(0.0):
                        continue
                    var w = _clamp01(abs(strength) * fw)
                    var ao = v * 4
                    if is_splat == Int32(0):
                        if (ch_mask & Int32(1)) != 0:
                            s[].col[ao + 0] = _clamp01(s[].col[ao + 0] + (tr - s[].col[ao + 0]) * w)
                        if (ch_mask & Int32(2)) != 0:
                            s[].col[ao + 1] = _clamp01(s[].col[ao + 1] + (tg - s[].col[ao + 1]) * w)
                        if (ch_mask & Int32(4)) != 0:
                            s[].col[ao + 2] = _clamp01(s[].col[ao + 2] + (tb - s[].col[ao + 2]) * w)
                        if (ch_mask & Int32(8)) != 0:
                            s[].col[ao + 3] = _clamp01(s[].col[ao + 3] + (ta - s[].col[ao + 3]) * w)
                    else:
                        var r = s[].splat[ao + 0]; var g = s[].splat[ao + 1]
                        var b = s[].splat[ao + 2]; var a = s[].splat[ao + 3]
                        var t0 = Float32(1.0) if splat_ch == Int32(0) else Float32(0.0)
                        var t1 = Float32(1.0) if splat_ch == Int32(1) else Float32(0.0)
                        var t2 = Float32(1.0) if splat_ch == Int32(2) else Float32(0.0)
                        var t3 = Float32(1.0) if splat_ch == Int32(3) else Float32(0.0)
                        r = max(Float32(0.0), r + (t0 - r) * w)
                        g = max(Float32(0.0), g + (t1 - g) * w)
                        b = max(Float32(0.0), b + (t2 - b) * w)
                        a = max(Float32(0.0), a + (t3 - a) * w)
                        var sm = r + g + b + a
                        if sm > Float32(1.0e-6):
                            var inv = Float32(1.0) / sm
                            r *= inv; g *= inv; b *= inv; a *= inv
                        else:
                            r = Float32(1.0); g = Float32(0.0); b = Float32(0.0); a = Float32(0.0)
                        s[].splat[ao + 0] = r; s[].splat[ao + 1] = g
                        s[].splat[ao + 2] = b; s[].splat[ao + 3] = a


@export("pb_flood_color")
def pb_flood_color(ptr: Int, r: Float32, g: Float32, b: Float32, a: Float32, ch_mask: Int32) abi("C"):
    var s = _st(ptr)
    _push_undo_internal(s[])
    var nv = Int(s[].vert_count)
    for v in range(nv):
        var ao = v * 4
        if (ch_mask & Int32(1)) != 0:
            s[].col[ao + 0] = _clamp01(r)
        if (ch_mask & Int32(2)) != 0:
            s[].col[ao + 1] = _clamp01(g)
        if (ch_mask & Int32(4)) != 0:
            s[].col[ao + 2] = _clamp01(b)
        if (ch_mask & Int32(8)) != 0:
            s[].col[ao + 3] = _clamp01(a)


@export("pb_apply_scatter")
def pb_apply_scatter(
    ptr: Int,
    cx: Float32, cy: Float32, cz: Float32,
    radius: Float32, prefab_id: Int32,
    min_spacing: Float32, max_slope_deg: Float32,
    count: Int32, mirror_mask: Int32, seed: Int32,
) abi("C") -> Int32:
    return _scatter_internal(_st(ptr)[], cx, cy, cz, radius, prefab_id, min_spacing, max_slope_deg, count, mirror_mask, seed)


@export("pb_erase_scatter")
def pb_erase_scatter(
    ptr: Int,
    cx: Float32, cy: Float32, cz: Float32,
    radius: Float32, mirror_mask: Int32,
) abi("C") -> Int32:
    var s = _st(ptr)
    var r2 = radius * radius
    var sx_n = 2 if (mirror_mask & MIRROR_X) != 0 else 1
    var sz_n = 2 if (mirror_mask & MIRROR_Z) != 0 else 1
    var write_i = 0
    var removed: Int32 = 0
    for k in range(Int(s[].inst_count)):
        var o = k * 12
        var px = s[].inst[o + 4]; var py = s[].inst[o + 5]; var pz = s[].inst[o + 6]
        var kill = False
        for ix in range(sx_n):
            var mx: Float32 = Float32(1.0) if ix == 0 else Float32(-1.0)
            for iz in range(sz_n):
                var mz: Float32 = Float32(1.0) if iz == 0 else Float32(-1.0)
                var dx = px - cx * mx; var dy = py - cy; var dz = pz - cz * mz
                if dx * dx + dy * dy + dz * dz <= r2:
                    kill = True
        if kill:
            removed += 1
        else:
            if write_i != k:
                var dst = write_i * 12
                for j in range(12):
                    s[].inst[dst + j] = s[].inst[o + j]
            write_i += 1
    s[].inst_count = Int32(write_i)
    return removed


@export("pb_undo")
def pb_undo(ptr: Int) abi("C") -> Int32:
    var s = _st(ptr)
    if s[].undo_count <= 0:
        return Int32(0)
    # Save current state into redo slot at top of ring if space allows
    var redo_slot = MAX_UNDO - 1 - Int(s[].redo_count)
    if redo_slot >= Int(s[].undo_count):
        _copy_snapshot_save(s[], redo_slot)
        s[].redo_count += 1
    s[].undo_count -= 1
    _copy_snapshot_load(s[], Int(s[].undo_count))
    return Int32(1)


@export("pb_redo")
def pb_redo(ptr: Int) abi("C") -> Int32:
    var s = _st(ptr)
    if s[].redo_count <= 0:
        return Int32(0)
    var redo_slot = MAX_UNDO - Int(s[].redo_count)
    if Int(s[].undo_count) < redo_slot:
        _copy_snapshot_save(s[], Int(s[].undo_count))
        s[].undo_count += 1
    _copy_snapshot_load(s[], redo_slot)
    s[].redo_count -= 1
    return Int32(1)


# Zero-copy pointers & counters
@export("pb_pos_ptr")
def pb_pos_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].pos[0]))


@export("pb_nrm_ptr")
def pb_nrm_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].nrm[0]))


@export("pb_uv_ptr")
def pb_uv_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].uv[0]))


@export("pb_col_ptr")
def pb_col_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].col[0]))


@export("pb_splat_ptr")
def pb_splat_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].splat[0]))


@export("pb_idx_ptr")
def pb_idx_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].indices[0]))


@export("pb_inst_ptr")
def pb_inst_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].inst[0]))


@export("pb_hit_ptr")
def pb_hit_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].hit[0]))


@export("pb_vert_count")
def pb_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].vert_count


@export("pb_tri_count")
def pb_tri_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].tri_count


@export("pb_inst_count")
def pb_inst_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].inst_count


@export("pb_undo_depth")
def pb_undo_depth(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].undo_count


@export("pb_redo_depth")
def pb_redo_depth(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].redo_count
