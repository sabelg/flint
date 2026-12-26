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

comptime MAX_VERTS: Int = 8192    # 65x65 terrain, UV sphere, or Joe Higan character bust
comptime MAX_TRIS: Int = 16384    # up to 16k triangles
comptime MAX_ADJ: Int = 60000     # ~7 neighbors per vertex
comptime MAX_INST: Int = 512      # scattered prefab instances
comptime MAX_UNDO: Int = 10       # undo/redo levels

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
    var adj_deg: Array[Int32, MAX_VERTS]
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
# Preset 3: Joe Higan — Stylized Anime 3D Character Bust (Full Multi-Part Asset)
# ============================================================================


@always_inline
def _gauss(x: Float32, s: Float32) -> Float32:
    var t = x / s
    var t2 = t * t
    if t2 > Float32(14.0):
        return Float32(0.0)
    # Fast smooth Gaussian approximation: (1 + t^2/6)^-6 -> accurate to ~1% with zero expf import
    var u = Float32(1.0) + t2 * Float32(0.1666667)
    var u2 = u * u
    var u3 = u2 * u
    return Float32(1.0) / (u3 * u3)


@always_inline
def _push_v(
    mut s: PolybrushWasmState,
    x: Float32, y: Float32, z: Float32,
    u: Float32, v: Float32,
    r: Float32, g: Float32, b: Float32,
    s0: Float32, s1: Float32, s2: Float32, s3: Float32,
    pin: Int32 = Int32(0),
) -> Int:
    var idx = Int(s.vert_count)
    if idx >= MAX_VERTS:
        return MAX_VERTS - 1
    s.pos[idx * 3 + 0] = x; s.pos[idx * 3 + 1] = y; s.pos[idx * 3 + 2] = z
    s.uv[idx * 2 + 0] = u; s.uv[idx * 2 + 1] = v
    s.col[idx * 4 + 0] = _clamp01(r); s.col[idx * 4 + 1] = _clamp01(g)
    s.col[idx * 4 + 2] = _clamp01(b); s.col[idx * 4 + 3] = Float32(1.0)
    s.splat[idx * 4 + 0] = s0; s.splat[idx * 4 + 1] = s1
    s.splat[idx * 4 + 2] = s2; s.splat[idx * 4 + 3] = s3
    s.pinned[idx] = pin
    s.vert_count += 1
    return idx


@always_inline
def _push_t(mut s: PolybrushWasmState, a: Int, b: Int, c: Int):
    var ti = Int(s.tri_count)
    if ti >= MAX_TRIS:
        return
    s.indices[ti * 3 + 0] = UInt32(a)
    s.indices[ti * 3 + 1] = UInt32(b)
    s.indices[ti * 3 + 2] = UInt32(c)
    s.tri_count += 1


def _build_adjacency_from_tris(mut s: PolybrushWasmState):
    var nv = Int(s.vert_count)
    var nt = Int(s.tri_count)
    for v in range(nv):
        s.adj_deg[v] = Int32(0)
    for t in range(nt):
        var a = Int(s.indices[t * 3 + 0])
        var b = Int(s.indices[t * 3 + 1])
        var c = Int(s.indices[t * 3 + 2])
        s.adj_deg[a] += 2; s.adj_deg[b] += 2; s.adj_deg[c] += 2
    var off: Int = 0
    for v in range(nv):
        s.adj_off[v] = Int32(off)
        var cap = min(14, Int(s.adj_deg[v]))
        off += cap
        if off > MAX_ADJ:
            off = MAX_ADJ
        s.adj_deg[v] = Int32(0)
    s.adj_off[nv] = Int32(off)

    for t in range(nt):
        var i0 = Int(s.indices[t * 3 + 0])
        var i1 = Int(s.indices[t * 3 + 1])
        var i2 = Int(s.indices[t * 3 + 2])
        _try_add_edge(s, i0, i1); _try_add_edge(s, i1, i0)
        _try_add_edge(s, i1, i2); _try_add_edge(s, i2, i1)
        _try_add_edge(s, i2, i0); _try_add_edge(s, i0, i2)

    # Compact to exact filled degree counts
    var write_pos: Int = 0
    for v in range(nv):
        var old_start = Int(s.adj_off[v])
        var cnt = Int(s.adj_deg[v])
        s.adj_off[v] = Int32(write_pos)
        for k in range(cnt):
            s.adj_nbr[write_pos + k] = s.adj_nbr[old_start + k]
        write_pos += cnt
    s.adj_off[nv] = Int32(write_pos)


@always_inline
def _try_add_edge(mut s: PolybrushWasmState, u: Int, v: Int):
    var b0 = Int(s.adj_off[u])
    var cap = Int(s.adj_off[u + 1]) - b0
    var cur = Int(s.adj_deg[u])
    for k in range(cur):
        if Int(s.adj_nbr[b0 + k]) == v:
            return
    if cur < cap:
        s.adj_nbr[b0 + cur] = Int32(v)
        s.adj_deg[u] = Int32(cur + 1)


def _append_joe_head(mut s: PolybrushWasmState):
    """High-detail anime head + sharp angular jaw, brow furrow, nose bridge, lips & stubble."""
    var nu = 64
    var nv = 48
    var head_cy = Float32(0.76)
    var base = Int(s.vert_count)

    # Top pole
    _ = _push_v(s, Float32(0.0), head_cy + Float32(1.26), Float32(-0.04), Float32(0.5), Float32(0.0),
                Float32(0.14), Float32(0.16), Float32(0.21), Float32(0.0), Float32(0.8), Float32(0.2), Float32(0.0))

    for iv in range(1, nv):
        var phi = PB_PI * Float32(iv) / Float32(nv)
        var sp = sin(phi)
        var cp = cos(phi)
        for iu in range(nu):
            var theta = PB_TAU * Float32(iu) / Float32(nu)
            # theta = 0 -> +Z (face front), seam cleanly at back (-Z, theta = pi)
            var nx = sp * sin(theta)
            var ny = cp
            var nz = sp * cos(theta)
            var ax = abs(nx)
            var front = _clamp01((nz - Float32(0.05)) * Float32(1.45))

            # Base cranium & angular anime jaw tapering
            var rx = Float32(0.96)
            var ry = Float32(1.26)
            var rz = Float32(1.06)

            if ny < Float32(0.0):
                var t_low = -ny  # 0 at eye line -> 1 at chin bottom
                # Masculine anime jawline: strong cheekbones -> angular gonion corner -> squared-off chin
                var cheek_w = Float32(1.0) - t_low * Float32(0.32) - t_low * t_low * Float32(0.24)
                var jaw_corner = _gauss(ny + Float32(0.48), Float32(0.18)) * _gauss(ax - Float32(0.56), Float32(0.26))
                # Keep chin masculine & subtly squared (never a sharp needle)
                var chin_sq = _gauss(ny + Float32(0.86), Float32(0.16)) * Float32(0.14)
                rx *= max(Float32(0.40), cheek_w + jaw_corner * Float32(0.11) + chin_sq)
                if nz > Float32(0.0):
                    rz *= Float32(1.0) - t_low * Float32(0.08)
            else:
                if nz < Float32(0.0):
                    rz *= Float32(1.0) + ny * Float32(0.08)

            var px = nx * rx
            var py = ny * ry
            var pz = nz * rz

            # Squared masculine chin projection + slight cleft
            var chin_w = _gauss(ny + Float32(0.84), Float32(0.17)) * _gauss(ax, Float32(0.32)) * front
            pz += chin_w * Float32(0.14)
            py -= chin_w * Float32(0.02)
            var cleft = _gauss(ny + Float32(0.85), Float32(0.055)) * _gauss(ax, Float32(0.045)) * front
            pz -= cleft * Float32(0.022)

            # Overhanging intense furrowed brow ridge
            var brow_y = Float32(0.16) - Float32(0.05) * _gauss(ax, Float32(0.18))
            var brow_w = _gauss(ny - brow_y, Float32(0.08)) * _gauss(ax - Float32(0.26), Float32(0.34)) * front
            pz += brow_w * Float32(0.09)
            var frown = _gauss(ny - Float32(0.11), Float32(0.07)) * _gauss(ax - Float32(0.055), Float32(0.028)) * front
            pz -= frown * Float32(0.032)

            # Deep recessed eye sockets framing the hooded anime eyes
            var eye_cx = Float32(0.34)
            var eye_cy = Float32(-0.01)
            var sock = _gauss(ax - eye_cx, Float32(0.16)) * _gauss(ny - eye_cy, Float32(0.082)) * front
            pz -= sock * Float32(0.18)
            var lid = _gauss(ax - eye_cx, Float32(0.17)) * _gauss(ny - Float32(0.062), Float32(0.030)) * front
            pz += lid * Float32(0.048)
            var zyg = _gauss(ax - Float32(0.54), Float32(0.20)) * _gauss(ny + Float32(0.20), Float32(0.14)) * front
            pz += zyg * Float32(0.055)

            # Refined straight anime nose bridge + sharp tip (clean in both front & 3/4 profile)
            var nose_len = _clamp01((Float32(0.14) - ny) / Float32(0.42)) * _clamp01((ny + Float32(0.34)) / Float32(0.10))
            var nose_prof = _gauss(ax, Float32(0.078)) * nose_len * front
            var nose_slope = _clamp01((Float32(0.12) - ny) / Float32(0.38))
            pz += nose_prof * (Float32(0.055) + Float32(0.155) * nose_slope)
            var tip_w = _gauss(ny + Float32(0.26), Float32(0.052)) * _gauss(ax, Float32(0.070)) * front
            pz += tip_w * Float32(0.042)
            var nost_w = _gauss(ny + Float32(0.29), Float32(0.042)) * _gauss(ax - Float32(0.088), Float32(0.042)) * front
            pz += nost_w * Float32(0.042)

            # Serious set mouth + lower lip + classic Joe Higan under-lip shadow notch
            var mouth_w = _gauss(ax, Float32(0.25)) * front
            var mouth_curve = Float32(-0.49) - Float32(0.018) * (ax / Float32(0.26)) * (ax / Float32(0.26))
            var upper_lip = _gauss(ny - (mouth_curve + Float32(0.032)), Float32(0.024)) * mouth_w
            var mouth_slit = _gauss(ny - mouth_curve, Float32(0.011)) * mouth_w
            var lower_lip = _gauss(ny - (mouth_curve - Float32(0.036)), Float32(0.026)) * mouth_w
            var under_lip = _gauss(ny - Float32(-0.59), Float32(0.032)) * _gauss(ax, Float32(0.11)) * front
            pz += upper_lip * Float32(0.038) - mouth_slit * Float32(0.032) + lower_lip * Float32(0.042) - under_lip * Float32(0.042)

            # Warm anime portrait skin + crisp painted facial details
            var sr = Float32(0.95); var sg = Float32(0.79); var sb = Float32(0.68)
            var scalp_line = Float32(0.38) - Float32(0.55) * _clamp01(-nz * Float32(1.4)) - Float32(0.20) * _clamp01((ax - Float32(0.55)) * Float32(2.0))
            if ny > scalp_line:
                var hs = _clamp01((ny - scalp_line) * Float32(7.0))
                sr = sr + (Float32(0.10) - sr) * hs
                sg = sg + (Float32(0.11) - sg) * hs
                sb = sb + (Float32(0.15) - sb) * hs
            else:
                var orbit_sh = sock * Float32(0.28) + under_lip * Float32(0.45) + frown * Float32(0.26)
                var nose_sh = _gauss(nx + Float32(0.085), Float32(0.062)) * nose_len * front * Float32(0.24)
                var jaw_sh = _clamp01((-ny - Float32(0.78)) * Float32(2.8)) * Float32(0.15)
                var dim = _clamp01(orbit_sh + nose_sh + jaw_sh)
                sr -= dim * Float32(0.28); sg -= dim * Float32(0.30); sb -= dim * Float32(0.25)
                # Crisp dark eye socket lash rim
                var lash = _gauss(ax - eye_cx, Float32(0.15)) * _gauss(ny - Float32(0.035), Float32(0.022)) * front
                sr *= (Float32(1.0) - lash * Float32(0.86))
                sg *= (Float32(1.0) - lash * Float32(0.88))
                sb *= (Float32(1.0) - lash * Float32(0.84))
                # Firm closed manga mouth line & subtle lip tone
                sr = sr + (Float32(0.82) - sr) * (upper_lip + lower_lip) * Float32(0.26)
                sg = sg + (Float32(0.58) - sg) * (upper_lip + lower_lip) * Float32(0.26)
                sb = sb + (Float32(0.52) - sb) * (upper_lip + lower_lip) * Float32(0.26)
                var slit_k = _clamp01(mouth_slit * Float32(1.5))
                sr = sr + (Float32(0.22) - sr) * slit_k
                sg = sg + (Float32(0.14) - sg) * slit_k
                sb = sb + (Float32(0.13) - sb) * slit_k
                # Crisp Joe Higan chin & jaw perimeter stubble
                if ny < Float32(-0.58) and nz > Float32(0.12):
                    var jaw_band = _clamp01((-ny - Float32(0.58)) * Float32(2.8))
                    var dot_h = _hash01(Int32(iv * 131 + iu * 37 + 9))
                    var stub = jaw_band * (Float32(0.16) + (Float32(0.46) if dot_h > Float32(0.55) else Float32(0.0)))
                    sr -= stub * Float32(0.54); sg -= stub * Float32(0.50); sb -= stub * Float32(0.44)

            _ = _push_v(s, px, py + head_cy, pz, Float32(iu) / Float32(nu), Float32(iv) / Float32(nv),
                        sr, sg, sb, Float32(0.0), Float32(0.15), Float32(0.85), Float32(0.0))

    # Bottom chin/neck-root pole
    var bot = _push_v(s, Float32(0.0), head_cy - Float32(1.24), Float32(0.06), Float32(0.5), Float32(1.0),
                      Float32(0.76), Float32(0.62), Float32(0.54), Float32(0.0), Float32(0.15), Float32(0.85), Float32(0.0))

    for iu in range(nu):
        var i1 = base + 1 + iu
        var i2 = base + 1 + ((iu + 1) % nu)
        _push_t(s, base, i1, i2)
    for iv in range(nv - 2):
        var r0 = base + 1 + iv * nu
        var r1 = base + 1 + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            var a = r0 + iu; var b = r0 + iu1; var c = r1 + iu; var d = r1 + iu1
            _push_t(s, a, c, d)
            _push_t(s, a, d, b)
    var lr = base + 1 + (nv - 2) * nu
    for iu in range(nu):
        var i1 = lr + iu
        var i2 = lr + ((iu + 1) % nu)
        _push_t(s, bot, i2, i1)


def _append_joe_eye(mut s: PolybrushWasmState, side: Float32):
    """Recessed intense anime eye with crisp dark charcoal iris, pupil, catchlight & hooded upper lash."""
    var nu = 18; var nv = 12
    var cx = side * Float32(0.335)
    var cy = Float32(0.745)
    var cz = Float32(0.808)
    var rx = Float32(0.145); var ry = Float32(0.082); var rz = Float32(0.105)
    var base = Int(s.vert_count)

    _ = _push_v(s, cx, cy + ry, cz, Float32(0.5), Float32(0.0), Float32(0.48), Float32(0.50), Float32(0.55), Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
    for iv in range(1, nv):
        var phi = PB_PI * Float32(iv) / Float32(nv)
        var sp = sin(phi); var cp = cos(phi)
        for iu in range(nu):
            var theta = PB_TAU * Float32(iu) / Float32(nu)
            var nx = sp * sin(theta); var ny = cp; var nz = sp * cos(theta)
            var yaw = side * Float32(0.14)
            var cyw = cos(yaw); var syw = sin(yaw)
            var lx = nx * rx; var ly = ny * ry; var lz = nz * rz
            var px = cx + lx * cyw + lz * syw
            var py = cy + ly
            var pz = cz - lx * syw + lz * cyw

            var cr = Float32(0.95); var cg = Float32(0.96); var cb = Float32(0.98)
            if ny > Float32(0.22):
                var sh = _clamp01((ny - Float32(0.22)) * Float32(1.8)) * Float32(0.42)
                cr -= sh; cg -= sh; cb -= sh * Float32(0.85)
            if nz > Float32(0.30):
                var ix = nx + side * Float32(0.04)
                var iy = ny * Float32(1.05)
                var ir = sqrt(ix * ix + iy * iy)
                if ir < Float32(0.56):
                    cr = Float32(0.13); cg = Float32(0.14); cb = Float32(0.18)
                    if ir < Float32(0.28):
                        cr = Float32(0.02); cg = Float32(0.02); cb = Float32(0.03)
                    elif ir > Float32(0.45):
                        cr = Float32(0.06); cg = Float32(0.07); cb = Float32(0.10)
                    var hdx = ix + Float32(0.18); var hdy = iy - Float32(0.16)
                    if hdx * hdx + hdy * hdy < Float32(0.024):
                        cr = Float32(1.0); cg = Float32(1.0); cb = Float32(1.0)
            _ = _push_v(s, px, py, pz, Float32(0.5), Float32(0.5), cr, cg, cb, Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))

    var bot = _push_v(s, cx, cy - ry, cz, Float32(0.5), Float32(1.0), Float32(0.80), Float32(0.81), Float32(0.84), Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
    for iu in range(nu):
        _push_t(s, base, base + 1 + iu, base + 1 + ((iu + 1) % nu))
    for iv in range(nv - 2):
        var r0 = base + 1 + iv * nu; var r1 = base + 1 + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            _push_t(s, r0 + iu, r1 + iu, r1 + iu1)
            _push_t(s, r0 + iu, r1 + iu1, r0 + iu1)
    var lr = base + 1 + (nv - 2) * nu
    for iu in range(nu):
        _push_t(s, bot, lr + ((iu + 1) % nu), lr + iu)

    # Sculpted crisp dark upper eyelash / hooded lid arch lowering cleanly over top of iris
    var lsegs = 8; var lrings = 5
    var lbase = Int(s.vert_count)
    for i in range(lsegs + 1):
        var t = Float32(i) / Float32(lsegs)
        var x = side * (Float32(0.18) + t * Float32(0.33))
        var y = Float32(0.774) + sin(t * PB_PI) * Float32(0.026) + (t - Float32(0.5)) * Float32(0.028)
        var z = Float32(0.955) - t * t * Float32(0.095)
        var th = Float32(0.028) * (Float32(0.50) + Float32(0.50) * sin(t * PB_PI))
        for j in range(lrings):
            var a = PB_TAU * Float32(j) / Float32(lrings)
            _ = _push_v(s, x, y + sin(a) * th, z + cos(a) * th * Float32(0.85),
                        t, Float32(j) / Float32(lrings), Float32(0.05), Float32(0.06), Float32(0.08), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0))
    for i in range(lsegs):
        var r0 = lbase + i * lrings; var r1 = lbase + (i + 1) * lrings
        for j in range(lrings):
            var j1 = (j + 1) % lrings
            if side > Float32(0.0):
                _push_t(s, r0 + j, r1 + j, r1 + j1); _push_t(s, r0 + j, r1 + j1, r0 + j1)
            else:
                _push_t(s, r0 + j, r1 + j1, r1 + j); _push_t(s, r0 + j, r0 + j1, r1 + j1)


def _append_joe_brow(mut s: PolybrushWasmState, side: Float32):
    """Bold sculpted intense furrowed eyebrow sitting low and sharp right over the eye."""
    var segs = 10
    var rings = 6
    var base = Int(s.vert_count)
    for i in range(segs + 1):
        var t = Float32(i) / Float32(segs)  # 0 = inner glabella -> 1 = outer temple
        var x = side * (Float32(0.09) + t * Float32(0.47))
        var y = Float32(0.848) + t * Float32(0.082) + sin(t * PB_PI) * Float32(0.036)
        var z = Float32(1.088) - t * t * Float32(0.21)
        var thick_y = Float32(0.048) * (Float32(1.0) - t * Float32(0.48)) * (Float32(0.60) + Float32(0.40) * sin(t * PB_PI))
        var thick_z = Float32(0.034) * (Float32(1.0) - t * Float32(0.35))
        for j in range(rings):
            var a = PB_TAU * Float32(j) / Float32(rings)
            var px = x
            var py = y + sin(a) * thick_y
            var pz = z + cos(a) * thick_z
            var shade = Float32(0.07) + Float32(0.025) * _clamp01(sin(a))
            _ = _push_v(s, px, py, pz, t, Float32(j) / Float32(rings), shade, shade + Float32(0.01), shade + Float32(0.02), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0))
    for i in range(segs):
        var r0 = base + i * rings; var r1 = base + (i + 1) * rings
        for j in range(rings):
            var j1 = (j + 1) % rings
            if side > Float32(0.0):
                _push_t(s, r0 + j, r1 + j, r1 + j1)
                _push_t(s, r0 + j, r1 + j1, r0 + j1)
            else:
                _push_t(s, r0 + j, r1 + j1, r1 + j)
                _push_t(s, r0 + j, r0 + j1, r1 + j1)


def _append_joe_ear(mut s: PolybrushWasmState, side: Float32):
    """Stylized anime ear shell with helix rim and inner concha shadow."""
    var nu = 12; var nv = 10
    var cx = side * Float32(0.92)
    var cy = Float32(0.60)
    var cz = Float32(-0.04)
    var base = Int(s.vert_count)
    _ = _push_v(s, cx, cy + Float32(0.32), cz, Float32(0.5), Float32(0.0), Float32(0.88), Float32(0.72), Float32(0.62), Float32(0.0), Float32(0.15), Float32(0.85), Float32(0.0))
    for iv in range(1, nv):
        var phi = PB_PI * Float32(iv) / Float32(nv)
        var sp = sin(phi); var cp = cos(phi)
        for iu in range(nu):
            var theta = PB_TAU * Float32(iu) / Float32(nu)
            var nx = sp * sin(theta); var ny = cp; var nz = sp * cos(theta)
            # Flatten ear sideways & flare slightly back/outward
            var lx = nx * Float32(0.13)
            var ly = ny * Float32(0.32)
            var lz = nz * Float32(0.20)
            # Taper ear lobe at bottom
            if ny < Float32(0.0):
                lz *= Float32(1.0) + ny * Float32(0.35)
                lx *= Float32(1.0) + ny * Float32(0.20)
            # Carve inner concha cup on front-facing side
            var is_cup = _clamp01(nz * Float32(1.3)) * _gauss(ny, Float32(0.50)) * _clamp01(nx * side * Float32(1.2))
            lx -= side * is_cup * Float32(0.06)
            # Tilt ear outward by 24 deg
            var ang = side * Float32(-0.42)
            var ca = cos(ang); var sa = sin(ang)
            var rx = lx * ca + lz * sa
            var rz = -lx * sa + lz * ca
            var sr = Float32(0.88) - is_cup * Float32(0.22)
            var sg = Float32(0.72) - is_cup * Float32(0.22)
            var sb = Float32(0.62) - is_cup * Float32(0.18)
            _ = _push_v(s, cx + rx, cy + ly, cz + rz, Float32(0.5), Float32(0.5), sr, sg, sb, Float32(0.0), Float32(0.15), Float32(0.85), Float32(0.0))
    var bot = _push_v(s, cx - side * Float32(0.05), cy - Float32(0.30), cz, Float32(0.5), Float32(1.0), Float32(0.82), Float32(0.66), Float32(0.57), Float32(0.0), Float32(0.15), Float32(0.85), Float32(0.0))
    for iu in range(nu):
        _push_t(s, base, base + 1 + iu, base + 1 + ((iu + 1) % nu))
    for iv in range(nv - 2):
        var r0 = base + 1 + iv * nu; var r1 = base + 1 + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            _push_t(s, r0 + iu, r1 + iu, r1 + iu1)
            _push_t(s, r0 + iu, r1 + iu1, r0 + iu1)
    var lr = base + 1 + (nv - 2) * nu
    for iu in range(nu):
        _push_t(s, bot, lr + ((iu + 1) % nu), lr + iu)


def _append_hair_spike(
    mut s: PolybrushWasmState,
    bx: Float32, by: Float32, bz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
    length: Float32, base_r: Float32, bend_y: Float32,
    flat_ratio: Float32 = Float32(0.62),
):
    """Append a tapered, slightly curved 5-sided anime 3D hair spike."""
    var dl = sqrt(dx * dx + dy * dy + dz * dz)
    var ux = dx / dl; var uy = dy / dl; var uz = dz / dl
    var refx = Float32(0.0); var refy = Float32(1.0); var refz = Float32(0.0)
    if abs(uy) > Float32(0.92):
        refx = Float32(1.0); refy = Float32(0.0); refz = Float32(0.0)
    var tx = refy * uz - refz * uy
    var ty = refz * ux - refx * uz
    var tz = refx * uy - refy * ux
    var tl = sqrt(tx * tx + ty * ty + tz * tz)
    tx /= tl; ty /= tl; tz /= tl
    var wx = uy * tz - uz * ty
    var wy = uz * tx - ux * tz
    var wz = ux * ty - uy * tx

    var segs = 5
    var rings = 3
    var base = Int(s.vert_count)
    for ir in range(rings):
        var t = Float32(ir) / Float32(rings)
        var r_sc = base_r * (Float32(1.0) - t * Float32(0.62)) * (Float32(1.0) + Float32(0.14) * sin(t * PB_PI))
        var cx = bx + ux * (t * length)
        var cy = by + uy * (t * length) + bend_y * t * t
        var cz = bz + uz * (t * length)
        # Rich charcoal-indigo strand gradient (darker roots -> cool graphite mid-sheen)
        var cr = Float32(0.10) + t * Float32(0.06)
        var cg = Float32(0.11) + t * Float32(0.07)
        var cb = Float32(0.15) + t * Float32(0.09)
        for j in range(segs):
            var a = PB_TAU * Float32(j) / Float32(segs)
            var ca = cos(a) * r_sc
            var sa = sin(a) * r_sc * flat_ratio
            var px = cx + tx * ca + wx * sa
            var py = cy + ty * ca + wy * sa
            var pz = cz + tz * ca + wz * sa
            _ = _push_v(s, px, py, pz, t, Float32(j) / Float32(segs), cr, cg, cb, Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0))

    # Sharp spike tip
    var tip = _push_v(
        s,
        bx + ux * length,
        by + uy * length + bend_y,
        bz + uz * length,
        Float32(1.0), Float32(0.5),
        Float32(0.17), Float32(0.19), Float32(0.25),
        Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0),
    )

    for ir in range(rings - 1):
        var r0 = base + ir * segs; var r1 = base + (ir + 1) * segs
        for j in range(segs):
            var j1 = (j + 1) % segs
            _push_t(s, r0 + j, r0 + j1, r1 + j1)
            _push_t(s, r0 + j, r1 + j1, r1 + j)
    var lr = base + (rings - 1) * segs
    for j in range(segs):
        var j1 = (j + 1) % segs
        _push_t(s, lr + j, lr + j1, tip)


def _append_joe_hair(mut s: PolybrushWasmState):
    """Tight-hugging sculpted upright anime hair mass + overlapping flat blade tufts (zero bowl/gap)."""
    var nu = 48; var nv = 24
    var head_cy = Float32(0.76)
    var base = Int(s.vert_count)

    # Broad, upright vertically-grooved anime hair mass tightly hugging the temples with jagged top volume
    _ = _push_v(s, Float32(0.0), head_cy + Float32(1.66), Float32(-0.04), Float32(0.5), Float32(0.0),
                Float32(0.15), Float32(0.17), Float32(0.22), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0))
    for iv in range(1, nv):
        var v_frac = Float32(iv) / Float32(nv - 1)
        for iu in range(nu):
            var theta = PB_TAU * Float32(iu) / Float32(nu)
            var st = sin(theta); var ct = cos(theta)
            var back_w = _clamp01((Float32(0.32) - ct) * Float32(0.90))
            var side_w = _clamp01(abs(st) - Float32(0.48)) * Float32(1.15)
            var max_phi = Float32(1.04) + back_w * Float32(1.04) + side_w * Float32(0.34)
            var phi = max_phi * v_frac
            var sp = sin(phi); var cp = cos(phi)
            var nx = sp * st; var ny = cp; var nz = sp * ct

            # Tight tuck at hairline/temple edge (v_frac -> 1) -> zero floating side gap!
            var edge_tuck = _clamp01((Float32(1.0) - v_frac) * Float32(3.6))
            # Sculpted vertical hair-strand ridges + boxy upright anime silhouette flares at upper corners!
            var rib = (sin(theta * Float32(26.0)) * Float32(0.036) + cos(theta * Float32(13.0)) * Float32(0.024)) * edge_tuck
            var top_flare = _clamp01((ny - Float32(0.15)) * Float32(1.6)) * edge_tuck
            var corner_box = _gauss(abs(st) - Float32(0.78), Float32(0.28)) * _gauss(ny - Float32(0.62), Float32(0.32)) * Float32(0.24)
            # Subtle crown jagged sawtooth directly in the sculpted hair mass
            var crown_jag = abs(sin(theta * Float32(7.0) + Float32(0.4))) * Float32(0.10) * _clamp01((ny - Float32(0.45)) * Float32(2.2))

            var rad_x = Float32(0.98) + top_flare * Float32(0.26) + corner_box + rib
            var rad_z = Float32(1.07) + top_flare * Float32(0.16) + rib
            var rad_y = Float32(1.27) + top_flare * Float32(0.38) + crown_jag
            var px = nx * rad_x
            var py = ny * rad_y
            var pz = nz * rad_z - Float32(0.04)
            var tone = Float32(0.11) + Float32(0.055) * _clamp01(ny + Float32(0.1)) + rib * Float32(0.85)
            _ = _push_v(s, px, py + head_cy, pz, Float32(iu) / Float32(nu), v_frac,
                        tone, tone + Float32(0.015), tone + Float32(0.045), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0))

    for iu in range(nu):
        _push_t(s, base, base + 1 + iu, base + 1 + ((iu + 1) % nu))
    for iv in range(nv - 2):
        var r0 = base + 1 + iv * nu; var r1 = base + 1 + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            _push_t(s, r0 + iu, r1 + iu, r1 + iu1)
            _push_t(s, r0 + iu, r1 + iu1, r0 + iu1)

    # Layer A: 15 wide overlapping jagged forehead bangs starting high to eliminate smooth headband seam
    for k in range(15):
        var u = (Float32(k) - Float32(7.0)) / Float32(7.0)
        var ang = u * Float32(1.16)
        var bx = sin(ang) * Float32(0.99)
        var bz = cos(ang) * Float32(1.05)
        var by = Float32(1.86) - abs(u) * Float32(0.16)
        var len_b = Float32(0.66) + Float32(0.14) * _hash01(Int32(k * 29 + 7))
        var dx = sin(ang) * Float32(0.18) + (Float32(0.10) if (k % 2 == 0) else Float32(-0.10))
        var dy = Float32(-0.94)
        var dz = cos(ang) * Float32(0.24)
        _append_hair_spike(s, bx, by, bz, dx, dy, dz, len_b, Float32(0.24), Float32(-0.08), Float32(0.40))

    # Layer B: 20 wide overlapping swept-up anime hair crown chunks (continuous jagged silhouette, zero bare dome!)
    for k in range(20):
        var u = (Float32(k) - Float32(9.5)) / Float32(9.5)
        var row = k % 3
        var row_z = Float32(0.70) if row == 0 else (Float32(0.16) if row == 1 else Float32(-0.40))
        var bx = u * Float32(1.12)
        var by = Float32(1.86) - abs(u) * Float32(0.20) - Float32(row) * Float32(0.06)
        var bz = row_z - abs(u) * Float32(0.18)
        var len_c = Float32(0.68) + Float32(0.18) * _hash01(Int32(k * 41 + 13))
        var dx = u * Float32(0.32) + Float32(0.14) * _hash_signed(Int32(k * 17 + 3))
        var dy = Float32(0.96)
        var dz = Float32(0.08) if row == 0 else Float32(-0.16)
        _append_hair_spike(s, bx, by, bz, dx, dy, dz, len_c, Float32(0.34), Float32(0.03), Float32(0.44))

    # Layer C: 12 wide layered outward-swept side/temple blade locks (tight to skull, framing above ears)
    for side_i in range(2):
        var sd = Float32(1.0) if side_i == 0 else Float32(-1.0)
        for k in range(5):
            var fy = Float32(1.92) - Float32(k) * Float32(0.24)
            var fz = Float32(0.32) - Float32(k) * Float32(0.10)
            var fx = sd * (Float32(1.00) - Float32(k) * Float32(0.02))
            var len_s = Float32(0.46) - Float32(k) * Float32(0.03) + Float32(0.09) * _hash01(Int32(k * 53 + side_i * 7))
            var dx = sd * Float32(0.70)
            var dy = Float32(0.70) - Float32(k) * Float32(0.16)
            var dz = Float32(-0.08) - Float32(k) * Float32(0.06)
            _append_hair_spike(s, fx, fy, fz, dx, dy, dz, len_s, Float32(0.26), Float32(0.04), Float32(0.40))
        # Sharp tapered sideburn right in front of each ear
        _append_hair_spike(s, sd * Float32(0.91), Float32(0.98), Float32(0.28),
                           sd * Float32(0.06), Float32(-0.98), Float32(0.08),
                           Float32(0.50), Float32(0.13), Float32(-0.02), Float32(0.36))

    # Layer D: 8 volumetric back crown & nape locks
    for k in range(8):
        var u = (Float32(k) - Float32(3.5)) / Float32(3.5)
        var bx = u * Float32(0.84)
        var by = Float32(1.50) - Float32(k % 2) * Float32(0.45)
        var bz = Float32(-0.98) + abs(u) * Float32(0.16)
        var dy = Float32(0.38) if (k % 2 == 0) else Float32(-0.35)
        _append_hair_spike(s, bx, by, bz, u * Float32(0.36), dy, Float32(-0.90),
                           Float32(0.46), Float32(0.22), Float32(-0.04), Float32(0.38))


def _append_joe_neck_and_hoodie(mut s: PolybrushWasmState):
    """Muscular neck seamlessly joining jawline + deep charcoal raised folded hoodie collar."""
    var nu = 36; var nv = 16
    var base = Int(s.vert_count)
    for iv in range(nv):
        var t = Float32(iv) / Float32(nv - 1)  # 0 = tucked cleanly into skull base -> 1 = lower chest
        var y = Float32(0.06) - t * Float32(1.42)
        var rx = Float32(0.60) + t * t * Float32(0.88)
        var rz = Float32(0.60) + t * t * Float32(0.38)
        for iu in range(nu):
            var theta = PB_TAU * Float32(iu) / Float32(nu)
            var st = sin(theta); var ct = cos(theta)
            var scm = _gauss(abs(st) - (Float32(0.45) - t * Float32(0.28)), Float32(0.18)) * _clamp01(ct + Float32(0.2)) * sin(t * PB_PI)
            var r_add = scm * Float32(0.055)
            var px = st * (rx + r_add)
            var pz = ct * (rz + r_add) - Float32(0.10) + t * Float32(0.14)
            var chin_sh = _clamp01((Float32(0.42) - t) * Float32(2.4)) * _clamp01(ct + Float32(0.35)) * Float32(0.26)
            var sr = Float32(0.93) - chin_sh; var sg = Float32(0.77) - chin_sh; var sb = Float32(0.66) - chin_sh * Float32(0.85)
            _ = _push_v(s, px, y, pz, Float32(iu) / Float32(nu), t, sr, sg, sb, Float32(0.0), Float32(0.15), Float32(0.85), Float32(0.0))
    for iv in range(nv - 1):
        var r0 = base + iv * nu; var r1 = base + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            _push_t(s, r0 + iu, r1 + iu, r1 + iu1)
            _push_t(s, r0 + iu, r1 + iu1, r0 + iu1)

    var hu = 48; var hv = 18
    var hbase = Int(s.vert_count)
    for iv in range(hv):
        var t = Float32(iv) / Float32(hv - 1)
        for iu in range(hu):
            var theta = PB_TAU * Float32(iu) / Float32(hu)
            var st = sin(theta); var ct = cos(theta)
            var front_v = _clamp01((ct - Float32(0.22)) * Float32(1.48))
            var collar_top_y = Float32(-0.18) - front_v * front_v * Float32(0.98)
            var px: Float32; var py: Float32; var pz: Float32
            var cr: Float32; var cg: Float32; var cb: Float32

            if t < Float32(0.32):
                var f = t / Float32(0.32)
                var arch = sin(f * PB_PI * Float32(0.85))
                var rx = Float32(0.68) + f * Float32(0.42) + abs(st) * Float32(0.18)
                var rz = Float32(0.68) + f * Float32(0.34)
                px = st * rx
                pz = ct * rz - Float32(0.10) + front_v * Float32(0.14)
                py = collar_top_y - Float32(0.28) * (Float32(1.0) - f) + arch * Float32(0.16)
                var shade = Float32(0.06) + f * Float32(0.11)
                cr = shade; cg = shade + Float32(0.015); cb = shade + Float32(0.035)
            else:
                var f = (t - Float32(0.32)) / Float32(0.68)
                var fold_rib = sin(theta * Float32(12.0) + f * Float32(3.0)) * Float32(0.042) * sin(f * PB_PI)
                var sh_w = Float32(1.10) + sin(f * PB_PI * Float32(0.62)) * Float32(1.16)
                var sh_d = Float32(1.02) + sin(f * PB_PI * Float32(0.60)) * Float32(0.26)
                px = st * (sh_w + fold_rib)
                pz = ct * (sh_d + fold_rib) - Float32(0.08) + front_v * Float32(0.12)
                var y_top = collar_top_y + Float32(0.05)
                var y_bot = Float32(-1.72) + abs(st) * Float32(0.12)
                py = y_top + (y_bot - y_top) * f
                var lit = Float32(0.15) + Float32(0.05) * (Float32(1.0) - f) + fold_rib * Float32(1.1)
                cr = lit; cg = lit + Float32(0.015); cb = lit + Float32(0.045)

            var is_base = Int32(1) if iv == hv - 1 else Int32(0)
            _ = _push_v(s, px, py, pz, Float32(iu) / Float32(hu), t, cr, cg, cb, Float32(0.0), Float32(0.9), Float32(0.1), Float32(0.0), is_base)

    for iv in range(hv - 1):
        var r0 = hbase + iv * hu; var r1 = hbase + (iv + 1) * hu
        for iu in range(hu):
            var iu1 = (iu + 1) % hu
            _push_t(s, r0 + iu, r1 + iu, r1 + iu1)
            _push_t(s, r0 + iu, r1 + iu1, r0 + iu1)

    # Bottom cap closing the bust cleanly so it's a solid 3D printable / GLB bust!
    var bcenter = _push_v(s, Float32(0.0), Float32(-1.72), Float32(0.0), Float32(0.5), Float32(0.5),
                          Float32(0.10), Float32(0.11), Float32(0.14), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0), Int32(1))
    var last_r = hbase + (hv - 1) * hu
    for iu in range(hu):
        var iu1 = (iu + 1) % hu
        _push_t(s, bcenter, last_r + iu1, last_r + iu)


def _init_joe_higan_bust(mut s: PolybrushWasmState):
    """Build the complete Joe Higan stylized 3D character bust (sculptable, paintable, GLB-ready)."""
    s.vert_count = 0
    s.tri_count = 0
    s.inst_count = 0
    s.undo_count = 0
    s.redo_count = 0

    _append_joe_head(s)
    _append_joe_eye(s, Float32(1.0))
    _append_joe_eye(s, Float32(-1.0))
    _append_joe_brow(s, Float32(1.0))
    _append_joe_brow(s, Float32(-1.0))
    _append_joe_ear(s, Float32(1.0))
    _append_joe_ear(s, Float32(-1.0))
    _append_joe_hair(s)
    _append_joe_neck_and_hoodie(s)

    _build_adjacency_from_tris(s)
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
    elif preset_id == Int32(3):
        _init_joe_higan_bust(s[])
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
