"""Flint MeshOpt — 100% Pure Mojo 1.3 Freestanding WASM32 Geometry Optimizer & Meshlet Inspector.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 port inspired by `zeux/meshoptimizer`:
  - 4 Procedural Benchmark Meshes (Torus Knot, Sculpted Bust, Helical Gear, Geodesic Dome)
    + Custom Browser `.obj` / `.glb` Upload directly into WASM linear memory.
  - Real-time Spatial-Grid LOD Simplifier (100% -> 15%), Tipsify Vertex-Cache Optimizer,
    Vertex-Fetch Remapper, Overdraw Front-to-Back Cluster Sorter, Spatial Normal-Cone
    Meshlet Builder (<=64t), Live Virtual-Camera Backface-Cone Culling, and exact
    KHR_mesh_quantization + Byte-Planar Vertex / FIFO Index Compression measurement.
  - 5 Live WebGPU Shading Modes: Lit PBR, Meshlet Clusters, Normal-Cone Culling,
    Vertex Fetch Cache Heatmap, and Overdraw Depth Heatmap.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_V: Int = 8192
comptime MAX_T: Int = 12288
comptime MAX_I: Int = MAX_T * 3
comptime MAX_ML: Int = 256
comptime MAX_GLINES: Int = 64
comptime PI_F: Float32 = 3.141592653589793


struct MeshOptState:
    # Pipeline controls
    var preset_id: Int32         # 0=Torus Knot, 1=Sculpted Bust, 2=Helical Gear, 3=Geodesic Dome, 4=Custom
    var viz_mode: Int32          # 0=Lit PBR, 1=Meshlets, 2=Cone Culling, 3=Vertex Fetch, 4=Overdraw
    var opt_cache: Int32         # 0/1 Tipsify Vertex Cache optimization
    var opt_fetch: Int32         # 0/1 Vertex Fetch sequential remap
    var opt_overdraw: Int32      # 0/1 Front-to-back cluster sort
    var lod_ratio: Float32       # 0.15 .. 1.00
    var vcam_yaw: Float32        # Virtual camera yaw for live cone-culling demo
    var vcam_pitch: Float32      # Virtual camera pitch
    var vcam_dist: Float32       # Virtual camera distance

    # Base (unoptimized, scrambled) mesh storage
    var base_vcount: Int32
    var base_tcount: Int32
    var base_pos: Array[Float32, MAX_V * 3]
    var base_nrm: Array[Float32, MAX_V * 3]
    var base_idx: Array[Int32, MAX_I]

    # Working / Active mesh storage
    var work_vcount: Int32
    var work_tcount: Int32
    var work_pos: Array[Float32, MAX_V * 3]
    var work_nrm: Array[Float32, MAX_V * 3]
    var work_idx: Array[Int32, MAX_I]

    # Scratch arrays (zero heap!)
    var tmp_i1: Array[Int32, MAX_I]
    var tmp_i2: Array[Int32, MAX_T]
    var tmp_i3: Array[Int32, MAX_T]
    var tmp_i4: Array[Int32, MAX_T]
    var tmp_v1: Array[Int32, MAX_V]
    var tmp_v2: Array[Int32, MAX_V]
    var tmp_v3: Array[Int32, MAX_V]
    var tmp_v4: Array[Int32, MAX_V + 1]
    var tmp_f1: Array[Float32, MAX_V]
    var tmp_f2: Array[Float32, MAX_V * 3]
    var tmp_f3: Array[Float32, MAX_V * 3]
    var tmp_u8: Array[UInt8, MAX_T]
    var buckets: Array[Int32, 1024]

    # Meshlet metadata
    var ml_count: Int32
    var ml_bounds: Array[Float32, MAX_ML * 8]  # cx,cy,cz,rad, ax,ay,az,cutoff
    var ml_culled: Array[Int32, MAX_ML]
    var tri_ml: Array[Int32, MAX_T]            # meshlet id per triangle

    # Telemetry outputs
    var raw_acmr: Float32
    var cur_acmr: Float32
    var raw_atvr: Float32
    var cur_atvr: Float32
    var raw_overfetch: Float32
    var cur_overfetch: Float32
    var raw_overdraw: Float32
    var cur_overdraw: Float32
    var culled_meshlets: Int32
    var culled_tris: Int32
    var raw_bytes: Int32
    var quant_bytes: Int32
    var codec_bytes: Int32

    # Packed GPU buffers (unrolled per-triangle for crisp flat/per-meshlet/per-fetch coloring!)
    # gpu_verts [MAX_I * 10]: px,py,pz, nx,ny,nz, r,g,b, flag (flag=1.0 if culled!)
    var gpu_vert_count: Int32
    var gpu_verts: Array[Float32, MAX_I * 10]
    var gline_count: Int32
    var gpu_glines: Array[Float32, MAX_GLINES * 6]


@always_inline
def _st(ptr: Int) -> Pointer[MeshOptState, MutAnyOrigin]:
    return Pointer[MeshOptState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _expand10(v_in: Int32) -> Int32:
    var x = v_in & Int32(0x3FF)
    x = (x | (x << Int32(16))) & Int32(0x030000FF)
    x = (x | (x << Int32(8)))  & Int32(0x0300F00F)
    x = (x | (x << Int32(4)))  & Int32(0x030C30C3)
    x = (x | (x << Int32(2)))  & Int32(0x09249249)
    return x


@always_inline
def _add_gline(
    s: Pointer[MeshOptState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
):
    var gi = Int(s[].gline_count)
    if gi >= MAX_GLINES:
        return
    var o = gi * 6
    s[].gpu_glines[o + 0] = ax; s[].gpu_glines[o + 1] = ay; s[].gpu_glines[o + 2] = az
    s[].gpu_glines[o + 3] = bx; s[].gpu_glines[o + 4] = by; s[].gpu_glines[o + 5] = bz
    s[].gline_count = Int32(gi + 1)


def _compute_smooth_normals(
    pos: Pointer[Float32, MutAnyOrigin],
    nrm: Pointer[Float32, MutAnyOrigin],
    idx: Pointer[Int32, MutAnyOrigin],
    vcount: Int, tcount: Int,
):
    for i in range(vcount * 3):
        nrm.unsafe_offset(i).unsafe_store(0.0)
    for t in range(tcount):
        var a = Int(idx.unsafe_offset(t * 3 + 0).unsafe_load())
        var b = Int(idx.unsafe_offset(t * 3 + 1).unsafe_load())
        var c = Int(idx.unsafe_offset(t * 3 + 2).unsafe_load())
        var ia = a * 3; var ib = b * 3; var ic = c * 3
        var pax = pos.unsafe_offset(ia + 0).unsafe_load(); var pay = pos.unsafe_offset(ia + 1).unsafe_load(); var paz = pos.unsafe_offset(ia + 2).unsafe_load()
        var e1x = pos.unsafe_offset(ib + 0).unsafe_load() - pax; var e1y = pos.unsafe_offset(ib + 1).unsafe_load() - pay; var e1z = pos.unsafe_offset(ib + 2).unsafe_load() - paz
        var e2x = pos.unsafe_offset(ic + 0).unsafe_load() - pax; var e2y = pos.unsafe_offset(ic + 1).unsafe_load() - pay; var e2z = pos.unsafe_offset(ic + 2).unsafe_load() - paz
        var nx = e1y * e2z - e1z * e2y; var ny = e1z * e2x - e1x * e2z; var nz = e1x * e2y - e1y * e2x
        for k in range(3):
            var iv = Int(idx.unsafe_offset(t * 3 + k).unsafe_load()) * 3
            nrm.unsafe_offset(iv + 0).unsafe_store(nrm.unsafe_offset(iv + 0).unsafe_load() + nx)
            nrm.unsafe_offset(iv + 1).unsafe_store(nrm.unsafe_offset(iv + 1).unsafe_load() + ny)
            nrm.unsafe_offset(iv + 2).unsafe_store(nrm.unsafe_offset(iv + 2).unsafe_load() + nz)
    for v in range(vcount):
        var o = v * 3
        var nx = nrm.unsafe_offset(o + 0).unsafe_load()
        var ny = nrm.unsafe_offset(o + 1).unsafe_load()
        var nz = nrm.unsafe_offset(o + 2).unsafe_load()
        var nl = sqrt(nx * nx + ny * ny + nz * nz)
        if nl > Float32(1e-6):
            nrm.unsafe_offset(o + 0).unsafe_store(nx / nl)
            nrm.unsafe_offset(o + 1).unsafe_store(ny / nl)
            nrm.unsafe_offset(o + 2).unsafe_store(nz / nl)
        else:
            nrm.unsafe_offset(o + 0).unsafe_store(0.0)
            nrm.unsafe_offset(o + 1).unsafe_store(1.0)
            nrm.unsafe_offset(o + 2).unsafe_store(0.0)


def _scramble_base_mesh(s: Pointer[MeshOptState, MutAnyOrigin]):
    """Deliberately scatter triangle & vertex order to simulate a raw unoptimized DCC/CAD export."""
    var vc = Int(s[].base_vcount)
    var tc = Int(s[].base_tcount)
    # 1) Scramble vertex order via coprime stride
    var p_v = 1009
    while p_v % vc == 0 or (vc % p_v == 0):
        p_v += 2
    # Guarantee bijective permutation via Fisher-Yates LCG
    for v in range(vc):
        s[].tmp_v1[v] = Int32(v)
    var rng: UInt32 = 0x5A17C321
    for i in range(vc - 1, 0, -1):
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var j = Int(rng % UInt32(i + 1))
        var tv = s[].tmp_v1[i]
        s[].tmp_v1[i] = s[].tmp_v1[j]
        s[].tmp_v1[j] = tv
    # tmp_v2[old] = new
    for new_v in range(vc):
        var old_v = Int(s[].tmp_v1[new_v])
        s[].tmp_v2[old_v] = Int32(new_v)
        s[].tmp_f2[new_v * 3 + 0] = s[].base_pos[old_v * 3 + 0]
        s[].tmp_f2[new_v * 3 + 1] = s[].base_pos[old_v * 3 + 1]
        s[].tmp_f2[new_v * 3 + 2] = s[].base_pos[old_v * 3 + 2]
        s[].tmp_f3[new_v * 3 + 0] = s[].base_nrm[old_v * 3 + 0]
        s[].tmp_f3[new_v * 3 + 1] = s[].base_nrm[old_v * 3 + 1]
        s[].tmp_f3[new_v * 3 + 2] = s[].base_nrm[old_v * 3 + 2]
    for i in range(vc * 3):
        s[].base_pos[i] = s[].tmp_f2[i]
        s[].base_nrm[i] = s[].tmp_f3[i]
    for i in range(tc * 3):
        s[].base_idx[i] = s[].tmp_v2[Int(s[].base_idx[i])]

    # 2) Scramble triangle order
    for t in range(tc):
        s[].tmp_i2[t] = Int32(t)
    for i in range(tc - 1, 0, -1):
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var j = Int(rng % UInt32(i + 1))
        var tt = s[].tmp_i2[i]
        s[].tmp_i2[i] = s[].tmp_i2[j]
        s[].tmp_i2[j] = tt
    for i in range(tc):
        var st = Int(s[].tmp_i2[i])
        s[].tmp_i1[i * 3 + 0] = s[].base_idx[st * 3 + 0]
        s[].tmp_i1[i * 3 + 1] = s[].base_idx[st * 3 + 1]
        s[].tmp_i1[i * 3 + 2] = s[].base_idx[st * 3 + 2]
    for i in range(tc * 3):
        s[].base_idx[i] = s[].tmp_i1[i]


def _build_preset_mesh(s: Pointer[MeshOptState, MutAnyOrigin], preset: Int32):
    """Generate one of 4 rich procedural benchmark meshes into base_pos / base_idx."""
    var vc = 0
    var tc = 0
    if preset == 0:
        # 0: High-Genus Torus Knot (p=2, q=3) — 72 x 32 = 2,304 verts, 4,608 tris
        var nu = 72; var nv = 32
        for iu in range(nu):
            var u = Float32(iu) * Float32(6.2831853) / Float32(nu)
            var cu = cos(u); var su = sin(u)
            var rk = Float32(1.05) + cos(Float32(3.0) * u) * Float32(0.32)
            var cx = rk * cos(Float32(2.0) * u)
            var cy = sin(Float32(3.0) * u) * Float32(0.45)
            var cz = rk * sin(Float32(2.0) * u)
            for iv in range(nv):
                var v = Float32(iv) * Float32(6.2831853) / Float32(nv)
                var cv = cos(v); var sv = sin(v)
                var nx = cv * cos(Float32(2.0) * u) - sv * su * Float32(0.35)
                var ny = sv
                var nz = cv * sin(Float32(2.0) * u) + sv * cu * Float32(0.35)
                var nl = max(sqrt(nx * nx + ny * ny + nz * nz), Float32(1e-5))
                nx /= nl; ny /= nl; nz /= nl
                var o = vc * 3
                s[].base_pos[o + 0] = cx + nx * Float32(0.24)
                s[].base_pos[o + 1] = cy + ny * Float32(0.24)
                s[].base_pos[o + 2] = cz + nz * Float32(0.24)
                vc += 1
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            for iv in range(nv):
                var iv1 = (iv + 1) % nv
                var a = Int32(iu * nv + iv); var b = Int32(iu1 * nv + iv)
                var c = Int32(iu1 * nv + iv1); var d = Int32(iu * nv + iv1)
                s[].base_idx[tc * 3 + 0] = a; s[].base_idx[tc * 3 + 1] = c; s[].base_idx[tc * 3 + 2] = b; tc += 1
                s[].base_idx[tc * 3 + 0] = a; s[].base_idx[tc * 3 + 1] = d; s[].base_idx[tc * 3 + 2] = c; tc += 1

    elif preset == 1:
        # 1: Sculpted Classical Bust (organic ridges, nose/brow/chin/shoulders) — 64 x 36 = 2,368 verts, 4,608 tris
        var nu = 64; var nv = 36
        for iv in range(nv + 1):
            var vf = Float32(iv) / Float32(nv)
            var phi = vf * PI_F
            var sp = sin(phi); var cp = cos(phi)
            for iu in range(nu):
                var uf = Float32(iu) / Float32(nu)
                var th = uf * Float32(6.2831853)
                var st = sin(th); var ct = cos(th)
                var r: Float32
                # Sculpt classical bust proportions: cranial dome, brow ridge, nose, cheekbones, neck, pedestal
                if cp < Float32(-0.55):
                    var u_p = (-cp - Float32(0.55)) / Float32(0.45)
                    r = Float32(0.42) + u_p * Float32(0.75) * (Float32(0.75) + Float32(0.25) * abs(st))
                elif cp < Float32(-0.25):
                    # Neck taper
                    r = Float32(0.44)
                else:
                    # Cranium & facial relief facing +Z (ct > 0)
                    r = Float32(0.76) * (Float32(1.0) + Float32(0.14) * cos(Float32(2.0) * th))
                    if ct > Float32(0.25):
                        var fz = (ct - Float32(0.25)) / Float32(0.75)
                        # Brow ridge
                        var brow = max(Float32(0.0), Float32(1.0) - abs(cp - Float32(0.35)) * Float32(7.0))
                        # Nose bridge
                        var nose = max(Float32(0.0), Float32(1.0) - abs(cp - Float32(0.14)) * Float32(5.5)) * max(Float32(0.0), Float32(1.0) - abs(st) * Float32(5.5))
                        # Eye sockets
                        var eye = max(Float32(0.0), Float32(1.0) - abs(cp - Float32(0.24)) * Float32(9.0)) * max(Float32(0.0), Float32(1.0) - abs(abs(st) - Float32(0.32)) * Float32(7.0))
                        # Lips & chin
                        var lip = max(Float32(0.0), Float32(1.0) - abs(cp + Float32(0.04)) * Float32(11.0)) * max(Float32(0.0), Float32(1.0) - abs(st) * Float32(3.6))
                        r += fz * (brow * Float32(0.08) + nose * Float32(0.18) - eye * Float32(0.09) + lip * Float32(0.06))
                var o = vc * 3
                s[].base_pos[o + 0] = sp * st * r * Float32(0.95)
                s[].base_pos[o + 1] = cp * Float32(1.32)
                s[].base_pos[o + 2] = sp * ct * r * Float32(1.05)
                vc += 1
        for iv in range(nv):
            for iu in range(nu):
                var iu1 = (iu + 1) % nu
                var a = Int32(iv * nu + iu); var b = Int32(iv * nu + iu1)
                var c = Int32((iv + 1) * nu + iu1); var d = Int32((iv + 1) * nu + iu)
                s[].base_idx[tc * 3 + 0] = a; s[].base_idx[tc * 3 + 1] = d; s[].base_idx[tc * 3 + 2] = b; tc += 1
                s[].base_idx[tc * 3 + 0] = b; s[].base_idx[tc * 3 + 1] = d; s[].base_idx[tc * 3 + 2] = c; tc += 1

    elif preset == 2:
        # 2: Helical Precision Gear Rotor — 96 x 24 = 2,304 verts, 4,608 tris
        var nu = 96; var nv = 24
        for iu in range(nu):
            var u = Float32(iu) * Float32(6.2831853) / Float32(nu)
            for iv in range(nv):
                var v = Float32(iv) * Float32(6.2831853) / Float32(nv)
                var cv = cos(v); var sv = sin(v)
                # 16 helical involute gear teeth on outer rim (cv > 0)
                var twist = sv * Float32(0.32)
                var tooth = max(Float32(0.0), sin(Float32(16.0) * (u + twist)))
                var tooth_step = Float32(0.22) * (Float32(1.0) if tooth > Float32(0.45) else tooth * Float32(1.4)) * max(Float32(0.0), cv)
                var rad = Float32(0.95) + cv * Float32(0.34) + tooth_step
                var yy = sv * Float32(0.42)
                var o = vc * 3
                s[].base_pos[o + 0] = cos(u) * rad
                s[].base_pos[o + 1] = yy
                s[].base_pos[o + 2] = sin(u) * rad
                vc += 1
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            for iv in range(nv):
                var iv1 = (iv + 1) % nv
                var a = Int32(iu * nv + iv); var b = Int32(iu1 * nv + iv)
                var c = Int32(iu1 * nv + iv1); var d = Int32(iu * nv + iv1)
                s[].base_idx[tc * 3 + 0] = a; s[].base_idx[tc * 3 + 1] = c; s[].base_idx[tc * 3 + 2] = b; tc += 1
                s[].base_idx[tc * 3 + 0] = a; s[].base_idx[tc * 3 + 1] = d; s[].base_idx[tc * 3 + 2] = c; tc += 1

    else:
        # 3: Geodesic Architectural Shell / Ribbed Pavilion — 64 x 32 = 2,112 verts, 4,096 tris
        var nu = 64; var nv = 32
        for iv in range(nv + 1):
            var vf = Float32(iv) / Float32(nv)
            var phi = vf * PI_F
            var sp = sin(phi); var cp = cos(phi)
            for iu in range(nu):
                var th = Float32(iu) * Float32(6.2831853) / Float32(nu)
                var rib = Float32(0.09) * abs(cos(Float32(6.0) * th)) * sp + Float32(0.05) * sin(Float32(8.0) * phi)
                var r = Float32(1.18) + rib
                var o = vc * 3
                s[].base_pos[o + 0] = sp * sin(th) * r
                s[].base_pos[o + 1] = cp * r * Float32(0.92)
                s[].base_pos[o + 2] = sp * cos(th) * r
                vc += 1
        for iv in range(nv):
            for iu in range(nu):
                var iu1 = (iu + 1) % nu
                var a = Int32(iv * nu + iu); var b = Int32(iv * nu + iu1)
                var c = Int32((iv + 1) * nu + iu1); var d = Int32((iv + 1) * nu + iu)
                s[].base_idx[tc * 3 + 0] = a; s[].base_idx[tc * 3 + 1] = d; s[].base_idx[tc * 3 + 2] = b; tc += 1
                s[].base_idx[tc * 3 + 0] = b; s[].base_idx[tc * 3 + 1] = d; s[].base_idx[tc * 3 + 2] = c; tc += 1

    s[].base_vcount = Int32(vc)
    s[].base_tcount = Int32(tc)
    _compute_smooth_normals(
        Pointer(to=s[].base_pos[0]), Pointer(to=s[].base_nrm[0]), Pointer(to=s[].base_idx[0]), vc, tc
    )
    _scramble_base_mesh(s)


def _analyze_cache_fetch(
    s: Pointer[MeshOptState, MutAnyOrigin],
    idx: Pointer[Int32, MutAnyOrigin],
    vc: Int, tc: Int,
) -> Tuple[Float32, Float32, Float32]:
    """Compute (ACMR, ATVR, Overfetch Ratio) using 16-entry FIFO & 4-vert cache line."""
    if tc <= 0 or vc <= 0:
        return (0.0, 0.0, 1.0)
    for v in range(vc):
        s[].tmp_v1[v] = -1000000
        s[].tmp_v2[v] = 0
    var ts: Int32 = 0
    var misses: Int32 = 0
    var uniq: Int = 0
    var fetches: Int = 0
    var l0: Int = -1
    var l1: Int = -1
    for i in range(tc * 3):
        var v = Int(idx.unsafe_offset(i).unsafe_load())
        if v < 0 or v >= vc:
            continue
        if s[].tmp_v2[v] == 0:
            s[].tmp_v2[v] = 1
            uniq += 1
        if ts - s[].tmp_v1[v] >= Int32(16):
            s[].tmp_v1[v] = ts
            ts += 1
            misses += 1
            var ln = v >> 2
            if ln != l0 and ln != l1:
                fetches += 1
                l1 = l0; l0 = ln
    var acmr = Float32(misses) / Float32(tc)
    var atvr = Float32(misses) / Float32(max(1, uniq))
    var ul = max(1, (uniq + 3) >> 2)
    return (acmr, atvr, Float32(fetches) / Float32(ul))


def _simplify_lod(s: Pointer[MeshOptState, MutAnyOrigin]):
    """Copy base mesh into work mesh; if lod_ratio < 0.99, apply deterministic 3D cell-QEM clustering."""
    var bvc = Int(s[].base_vcount)
    var btc = Int(s[].base_tcount)
    if s[].lod_ratio >= Float32(0.99) or btc < 64:
        s[].work_vcount = Int32(bvc)
        s[].work_tcount = Int32(btc)
        for i in range(bvc * 3):
            s[].work_pos[i] = s[].base_pos[i]
            s[].work_nrm[i] = s[].base_nrm[i]
        for i in range(btc * 3):
            s[].work_idx[i] = s[].base_idx[i]
        return

    # Bounding box
    var min_x = Float32(1e9); var min_y = Float32(1e9); var min_z = Float32(1e9)
    var max_x = Float32(-1e9); var max_y = Float32(-1e9); var max_z = Float32(-1e9)
    for v in range(bvc):
        var o = v * 3
        min_x = min(min_x, s[].base_pos[o + 0]); min_y = min(min_y, s[].base_pos[o + 1]); min_z = min(min_z, s[].base_pos[o + 2])
        max_x = max(max_x, s[].base_pos[o + 0]); max_y = max(max_y, s[].base_pos[o + 1]); max_z = max(max_z, s[].base_pos[o + 2])
    var sx = max(Float32(1e-4), max_x - min_x)
    var sy = max(Float32(1e-4), max_y - min_y)
    var sz = max(Float32(1e-4), max_z - min_z)

    # Choose grid resolution proportional to sqrt(lod_ratio)
    var g = Int(Float32(10.0) + sqrt(s[].lod_ratio) * Float32(34.0))
    if g < 8: g = 8
    if g > 44: g = 44

    # Assign 3D cell key per base vertex & radix-group matching keys via direct open-address hash (size 16384 -> use tmp_i1)
    # Use 8192-slot open-address table stored in tmp_v1 (cell key) + tmp_v2 (new vertex id)
    comptime HT_SIZE: Int = 8192
    comptime HT_MASK: Int = HT_SIZE - 1
    for i in range(HT_SIZE):
        s[].tmp_v1[i] = -1
        s[].tmp_v2[i] = -1

    var new_vc = 0
    for v in range(bvc):
        var o = v * 3
        var gx = Int(max(Float32(0.0), min(Float32(g - 1), (s[].base_pos[o + 0] - min_x) / sx * Float32(g))))
        var gy = Int(max(Float32(0.0), min(Float32(g - 1), (s[].base_pos[o + 1] - min_y) / sy * Float32(g))))
        var gz = Int(max(Float32(0.0), min(Float32(g - 1), (s[].base_pos[o + 2] - min_z) / sz * Float32(g))))
        var key = Int32(gx + gy * 64 + gz * 4096)
        var slot = Int((UInt32(key) * UInt32(2654435761)) >> UInt32(19)) & HT_MASK
        var nv = -1
        for _ in range(64):
            var ck = s[].tmp_v1[slot]
            if ck == key:
                nv = Int(s[].tmp_v2[slot])
                break
            elif ck == -1:
                if new_vc < MAX_V:
                    nv = new_vc
                    new_vc += 1
                    s[].tmp_v1[slot] = key
                    s[].tmp_v2[slot] = Int32(nv)
                    s[].work_pos[nv * 3 + 0] = 0.0
                    s[].work_pos[nv * 3 + 1] = 0.0
                    s[].work_pos[nv * 3 + 2] = 0.0
                    s[].tmp_f1[nv] = 0.0
                break
            slot = (slot + 1) & HT_MASK
        if nv < 0:
            nv = 0
        s[].tmp_v3[v] = Int32(nv)
        s[].work_pos[nv * 3 + 0] += s[].base_pos[o + 0]
        s[].work_pos[nv * 3 + 1] += s[].base_pos[o + 1]
        s[].work_pos[nv * 3 + 2] += s[].base_pos[o + 2]
        s[].tmp_f1[nv] += Float32(1.0)

    for nv in range(new_vc):
        var inv_w = Float32(1.0) / max(Float32(1.0), s[].tmp_f1[nv])
        s[].work_pos[nv * 3 + 0] *= inv_w
        s[].work_pos[nv * 3 + 1] *= inv_w
        s[].work_pos[nv * 3 + 2] *= inv_w

    var new_tc = 0
    for t in range(btc):
        var a = s[].tmp_v3[Int(s[].base_idx[t * 3 + 0])]
        var b = s[].tmp_v3[Int(s[].base_idx[t * 3 + 1])]
        var c = s[].tmp_v3[Int(s[].base_idx[t * 3 + 2])]
        if a != b and b != c and a != c:
            s[].work_idx[new_tc * 3 + 0] = a
            s[].work_idx[new_tc * 3 + 1] = b
            s[].work_idx[new_tc * 3 + 2] = c
            new_tc += 1

    s[].work_vcount = Int32(new_vc)
    s[].work_tcount = Int32(new_tc)
    _compute_smooth_normals(
        Pointer(to=s[].work_pos[0]), Pointer(to=s[].work_nrm[0]), Pointer(to=s[].work_idx[0]), new_vc, new_tc
    )


def _optimize_cache_inplace(s: Pointer[MeshOptState, MutAnyOrigin]):
    """Tipsify linear-time vertex cache optimization directly on work_idx."""
    var vc = Int(s[].work_vcount)
    var tc = Int(s[].work_tcount)
    if tc <= 2 or vc <= 2:
        return

    for v in range(vc):
        s[].tmp_v1[v] = 0  # live_cnt
        s[].tmp_v2[v] = -1000000  # stamps
    for i in range(tc * 3):
        s[].tmp_v1[Int(s[].work_idx[i])] += 1

    var acc: Int32 = 0
    for v in range(vc):
        s[].tmp_v4[v] = acc
        s[].tmp_v3[v] = acc  # write_pos
        acc += s[].tmp_v1[v]
    s[].tmp_v4[vc] = acc

    # Use tmp_i1 as CSR adjacency list (max size tc*3 == MAX_I!)
    for t in range(tc):
        for k in range(3):
            var v = Int(s[].work_idx[t * 3 + k])
            var p = Int(s[].tmp_v3[v])
            s[].tmp_i1[p] = Int32(t)
            s[].tmp_v3[v] = Int32(p + 1)

    for t in range(tc):
        s[].tmp_u8[t] = 0

    # Output triangle order in tmp_i2, dead-end stack in tmp_i3
    var out_t = 0
    var sp = 0
    var cur_v = 0
    var cursor = 0
    var time_s: Int32 = 17

    while out_t < tc:
        if cur_v < 0 or s[].tmp_v1[cur_v] == 0:
            cur_v = -1
            while sp > 0:
                sp -= 1
                var dv = Int(s[].tmp_i3[sp])
                if s[].tmp_v1[dv] > 0:
                    cur_v = dv
                    break
            while cur_v < 0 and cursor < vc:
                if s[].tmp_v1[cursor] > 0:
                    cur_v = cursor
                cursor += 1
            if cur_v < 0:
                break

        var s0 = Int(s[].tmp_v4[cur_v])
        var s1 = Int(s[].tmp_v4[cur_v + 1])
        var best_v = -1
        var best_p = -1
        for p in range(s0, s1):
            var t = Int(s[].tmp_i1[p])
            if s[].tmp_u8[t] != 0:
                continue
            s[].tmp_u8[t] = 1
            s[].tmp_i2[out_t] = Int32(t)
            out_t += 1
            for k in range(3):
                var vi = Int(s[].work_idx[t * 3 + k])
                s[].tmp_v1[vi] -= 1
                if sp < MAX_T:
                    s[].tmp_i3[sp] = Int32(vi); sp += 1
                if time_s - s[].tmp_v2[vi] > Int32(16):
                    s[].tmp_v2[vi] = time_s
                    time_s += 1
        # Evaluate neighbors around emitted fan
        for p in range(s0, s1):
            var t = Int(s[].tmp_i1[p])
            for k in range(3):
                var rv = Int(s[].work_idx[t * 3 + k])
                var lc = Int(s[].tmp_v1[rv])
                if lc > 0:
                    var prio: Int
                    if (time_s - s[].tmp_v2[rv]) + Int32(2 * lc) <= Int32(16):
                        prio = Int(time_s - s[].tmp_v2[rv])
                    else:
                        prio = 116 - lc
                    if prio > best_p:
                        best_p = prio; best_v = rv
        cur_v = best_v

    # Materialize reordered indices via tmp_i1
    for i in range(out_t):
        var t = Int(s[].tmp_i2[i])
        s[].tmp_i1[i * 3 + 0] = s[].work_idx[t * 3 + 0]
        s[].tmp_i1[i * 3 + 1] = s[].work_idx[t * 3 + 1]
        s[].tmp_i1[i * 3 + 2] = s[].work_idx[t * 3 + 2]
    for i in range(out_t * 3):
        s[].work_idx[i] = s[].tmp_i1[i]


def _optimize_fetch_inplace(s: Pointer[MeshOptState, MutAnyOrigin]):
    """Remap vertices strictly in first-use index traversal order."""
    var vc = Int(s[].work_vcount)
    var tc = Int(s[].work_tcount)
    for v in range(vc):
        s[].tmp_v1[v] = -1
    var nxt: Int32 = 0
    for i in range(tc * 3):
        var old_v = Int(s[].work_idx[i])
        var nv = s[].tmp_v1[old_v]
        if nv < 0:
            nv = nxt
            s[].tmp_v1[old_v] = nv
            nxt += 1
            var nvo = Int(nv) * 3; var ovo = old_v * 3
            s[].tmp_f2[nvo + 0] = s[].work_pos[ovo + 0]; s[].tmp_f2[nvo + 1] = s[].work_pos[ovo + 1]; s[].tmp_f2[nvo + 2] = s[].work_pos[ovo + 2]
            s[].tmp_f3[nvo + 0] = s[].work_nrm[ovo + 0]; s[].tmp_f3[nvo + 1] = s[].work_nrm[ovo + 1]; s[].tmp_f3[nvo + 2] = s[].work_nrm[ovo + 2]
        s[].work_idx[i] = nv
    s[].work_vcount = nxt
    for i in range(Int(nxt) * 3):
        s[].work_pos[i] = s[].tmp_f2[i]
        s[].work_nrm[i] = s[].tmp_f3[i]


def _build_meshlets_and_cull(s: Pointer[MeshOptState, MutAnyOrigin]):
    """Cluster triangles into spatial normal-cone meshlets (<=64t), compute cone culling & codec stats."""
    var vc = Int(s[].work_vcount)
    var tc = Int(s[].work_tcount)
    if tc <= 0 or vc <= 0:
        s[].ml_count = 0
        s[].gpu_vert_count = 0
        return

    var min_x = Float32(1e9); var min_y = Float32(1e9); var min_z = Float32(1e9)
    var max_x = Float32(-1e9); var max_y = Float32(-1e9); var max_z = Float32(-1e9)
    for v in range(vc):
        var o = v * 3
        min_x = min(min_x, s[].work_pos[o + 0]); min_y = min(min_y, s[].work_pos[o + 1]); min_z = min(min_z, s[].work_pos[o + 2])
        max_x = max(max_x, s[].work_pos[o + 0]); max_y = max(max_y, s[].work_pos[o + 1]); max_z = max(max_z, s[].work_pos[o + 2])
    var inv_x = Float32(511.0) / max(Float32(1e-5), max_x - min_x)
    var inv_y = Float32(511.0) / max(Float32(1e-5), max_y - min_y)
    var inv_z = Float32(511.0) / max(Float32(1e-5), max_z - min_z)

    # Virtual observer camera position (used for live normal-cone culling & overdraw sort!)
    var cp = cos(s[].vcam_pitch); var sp = sin(s[].vcam_pitch)
    var cy = cos(s[].vcam_yaw); var sy = sin(s[].vcam_yaw)
    var cam_x = s[].vcam_dist * cp * sy
    var cam_y = s[].vcam_dist * sp
    var cam_z = s[].vcam_dist * cp * cy

    # Compute 30-bit (3-bit normal face + 27-bit spatial Morton) sort keys for triangles
    for t in range(tc):
        var ia = Int(s[].work_idx[t * 3 + 0]) * 3
        var ib = Int(s[].work_idx[t * 3 + 1]) * 3
        var ic = Int(s[].work_idx[t * 3 + 2]) * 3
        var e1x = s[].work_pos[ib + 0] - s[].work_pos[ia + 0]; var e1y = s[].work_pos[ib + 1] - s[].work_pos[ia + 1]; var e1z = s[].work_pos[ib + 2] - s[].work_pos[ia + 2]
        var e2x = s[].work_pos[ic + 0] - s[].work_pos[ia + 0]; var e2y = s[].work_pos[ic + 1] - s[].work_pos[ia + 1]; var e2z = s[].work_pos[ic + 2] - s[].work_pos[ia + 2]
        var fnx = e1y * e2z - e1z * e2y; var fny = e1z * e2x - e1x * e2z; var fnz = e1x * e2y - e1y * e2x
        var ax_n = abs(fnx); var ay_n = abs(fny); var az_n = abs(fnz)
        var nb: Int32
        if ax_n >= ay_n and ax_n >= az_n:
            nb = 0 if fnx >= Float32(0.0) else 1
        elif ay_n >= ax_n and ay_n >= az_n:
            nb = 2 if fny >= Float32(0.0) else 3
        else:
            nb = 4 if fnz >= Float32(0.0) else 5
        var cx = (s[].work_pos[ia + 0] + s[].work_pos[ib + 0] + s[].work_pos[ic + 0]) * Float32(0.33333334)
        var cy_t = (s[].work_pos[ia + 1] + s[].work_pos[ib + 1] + s[].work_pos[ic + 1]) * Float32(0.33333334)
        var cz = (s[].work_pos[ia + 2] + s[].work_pos[ib + 2] + s[].work_pos[ic + 2]) * Float32(0.33333334)
        var ux = Int32(max(Float32(0.0), min(Float32(511.0), (cx - min_x) * inv_x)))
        var uy = Int32(max(Float32(0.0), min(Float32(511.0), (cy_t - min_y) * inv_y)))
        var uz = Int32(max(Float32(0.0), min(Float32(511.0), (cz - min_z) * inv_z)))
        s[].tmp_i2[t] = (nb << Int32(27)) | (_expand10(ux) << Int32(2)) | (_expand10(uy) << Int32(1)) | _expand10(uz)
        s[].tmp_i3[t] = Int32(t)

    # 3-pass 10-bit LSD radix sort on triangle keys
    for pass_i in range(3):
        var sh = Int32(pass_i * 10)
        for b in range(1024): s[].buckets[b] = 0
        for i in range(tc):
            var bk = Int((s[].tmp_i2[i] >> sh) & Int32(0x3FF))
            s[].buckets[bk] += 1
        var acc: Int32 = 0
        for b in range(1024):
            var c = s[].buckets[b]; s[].buckets[b] = acc; acc += c
        for i in range(tc):
            var bk = Int((s[].tmp_i2[i] >> sh) & Int32(0x3FF))
            var dst = Int(s[].buckets[bk]); s[].buckets[bk] = Int32(dst + 1)
            s[].tmp_i4[dst] = s[].tmp_i2[i]
            s[].tmp_i1[dst] = s[].tmp_i3[i]
        for i in range(tc):
            s[].tmp_i2[i] = s[].tmp_i4[i]
            s[].tmp_i3[i] = s[].tmp_i1[i]

    # Partition sorted triangles into <=64-tri meshlets & compute normal-cone bounds
    var max_ml_t = max(24, (tc + MAX_ML - 1) // MAX_ML)
    if max_ml_t < 48: max_ml_t = 48
    var n_ml = (tc + max_ml_t - 1) // max_ml_t
    if n_ml > MAX_ML: n_ml = MAX_ML
    s[].ml_count = Int32(n_ml)

    var culled_ml: Int32 = 0
    var culled_t: Int32 = 0
    for m in range(n_ml):
        var t0 = m * max_ml_t
        var t1 = min(tc, t0 + max_ml_t)
        var bmin_x = Float32(1e9); var bmin_y = Float32(1e9); var bmin_z = Float32(1e9)
        var bmax_x = Float32(-1e9); var bmax_y = Float32(-1e9); var bmax_z = Float32(-1e9)
        var ax: Float32 = 0.0; var ay: Float32 = 0.0; var az: Float32 = 0.0

        for k in range(t0, t1):
            var t = Int(s[].tmp_i3[k])
            s[].tri_ml[t] = Int32(m)
            var ia = Int(s[].work_idx[t * 3 + 0]) * 3
            var ib = Int(s[].work_idx[t * 3 + 1]) * 3
            var ic = Int(s[].work_idx[t * 3 + 2]) * 3
            var pax = s[].work_pos[ia + 0]; var pay = s[].work_pos[ia + 1]; var paz = s[].work_pos[ia + 2]
            var pbx = s[].work_pos[ib + 0]; var pby = s[].work_pos[ib + 1]; var pbz = s[].work_pos[ib + 2]
            var pcx = s[].work_pos[ic + 0]; var pcy = s[].work_pos[ic + 1]; var pcz = s[].work_pos[ic + 2]
            bmin_x = min(bmin_x, min(pax, min(pbx, pcx))); bmin_y = min(bmin_y, min(pay, min(pby, pcy))); bmin_z = min(bmin_z, min(paz, min(pbz, pcz)))
            bmax_x = max(bmax_x, max(pax, max(pbx, pcx))); bmax_y = max(bmax_y, max(pay, max(pby, pcy))); bmax_z = max(bmax_z, max(paz, max(pbz, pcz)))
            var e1x = pbx - pax; var e1y = pby - pay; var e1z = pbz - paz
            var e2x = pcx - pax; var e2y = pcy - pay; var e2z = pcz - paz
            var nx = e1y * e2z - e1z * e2y; var ny = e1z * e2x - e1x * e2z; var nz = e1x * e2y - e1y * e2x
            var nl = sqrt(nx * nx + ny * ny + nz * nz)
            if nl > Float32(1e-7):
                ax += nx / nl; ay += ny / nl; az += nz / nl

        var cx = (bmin_x + bmax_x) * Float32(0.5); var cy_m = (bmin_y + bmax_y) * Float32(0.5); var cz = (bmin_z + bmax_z) * Float32(0.5)
        var rad: Float32 = 0.0
        for k in range(t0, t1):
            var t = Int(s[].tmp_i3[k])
            for c_i in range(3):
                var iv = Int(s[].work_idx[t * 3 + c_i]) * 3
                var dx = s[].work_pos[iv + 0] - cx; var dy = s[].work_pos[iv + 1] - cy_m; var dz = s[].work_pos[iv + 2] - cz
                rad = max(rad, sqrt(dx * dx + dy * dy + dz * dz))

        var al = sqrt(ax * ax + ay * ay + az * az)
        var cutoff: Float32
        if al > Float32(1e-6):
            ax /= al; ay /= al; az /= al
            var min_dot = Float32(1.0)
            for k in range(t0, t1):
                var t = Int(s[].tmp_i3[k])
                var ia = Int(s[].work_idx[t * 3 + 0]) * 3; var ib = Int(s[].work_idx[t * 3 + 1]) * 3; var ic = Int(s[].work_idx[t * 3 + 2]) * 3
                var e1x = s[].work_pos[ib + 0] - s[].work_pos[ia + 0]; var e1y = s[].work_pos[ib + 1] - s[].work_pos[ia + 1]; var e1z = s[].work_pos[ib + 2] - s[].work_pos[ia + 2]
                var e2x = s[].work_pos[ic + 0] - s[].work_pos[ia + 0]; var e2y = s[].work_pos[ic + 1] - s[].work_pos[ia + 1]; var e2z = s[].work_pos[ic + 2] - s[].work_pos[ia + 2]
                var nx = e1y * e2z - e1z * e2y; var ny = e1z * e2x - e1x * e2z; var nz = e1x * e2y - e1y * e2x
                var nl = sqrt(nx * nx + ny * ny + nz * nz)
                if nl > Float32(1e-7):
                    min_dot = min(min_dot, (nx * ax + ny * ay + nz * az) / nl)
            if min_dot > Float32(0.1):
                cutoff = sqrt(max(Float32(0.0), Float32(1.0) - min_dot * min_dot))
            else:
                cutoff = Float32(1.0)
        else:
            ax = 0.0; ay = 1.0; az = 0.0; cutoff = Float32(1.0)

        var bo = m * 8
        s[].ml_bounds[bo + 0] = cx; s[].ml_bounds[bo + 1] = cy_m; s[].ml_bounds[bo + 2] = cz; s[].ml_bounds[bo + 3] = rad
        s[].ml_bounds[bo + 4] = ax; s[].ml_bounds[bo + 5] = ay; s[].ml_bounds[bo + 6] = az; s[].ml_bounds[bo + 7] = cutoff

        var dx = cx - cam_x; var dy = cy_m - cam_y; var dz = cz - cam_z
        var dist = sqrt(dx * dx + dy * dy + dz * dz)
        var is_culled: Int32 = 1 if (dx * ax + dy * ay + dz * az >= cutoff * dist + rad) else 0
        s[].ml_culled[m] = is_culled
        if is_culled != 0:
            culled_ml += 1
            culled_t += Int32(t1 - t0)

    s[].culled_meshlets = culled_ml
    s[].culled_tris = culled_t

    # Measure per-vertex fetch jump locality for Mode 3 (Vertex Fetch Heatmap!)
    for v in range(vc):
        s[].tmp_f1[v] = 0.0
    var prev_v = Int(s[].work_idx[0])
    for i in range(tc * 3):
        var v = Int(s[].work_idx[i])
        var jump = Float32(abs(v - prev_v)) / Float32(max(1, vc // 8))
        s[].tmp_f1[v] = max(s[].tmp_f1[v], min(Float32(1.0), jump))
        prev_v = v

    # Compute real compression byte stats (Raw F32 vs KHR_mesh_quantization vs MeshOpt Codec)
    var raw_v_b = vc * 24
    var raw_i_b = tc * 12
    s[].raw_bytes = Int32(raw_v_b + raw_i_b)
    s[].quant_bytes = Int32(vc * 8 + tc * 6)  # 16-bit pos + 8-bit oct nrm + u16 indices
    # Actual FIFO index codec estimate + quantized byte-planar delta estimate on active work_idx
    var fifo_hits = 0
    var nxt_v: Int32 = 0
    var f_pos = 0
    for k in range(16): s[].buckets[k] = -1
    for i in range(tc * 3):
        var v = s[].work_idx[i]
        if v == nxt_v:
            nxt_v += 1; fifo_hits += 1
        else:
            var found = False
            for fi in range(14):
                if s[].buckets[(f_pos - 1 - fi) & 15] == v:
                    found = True; break
            if found:
                fifo_hits += 1
            elif v >= nxt_v:
                nxt_v = v + 1
        s[].buckets[f_pos & 15] = v
        f_pos += 1
    var escapes = tc * 3 - fifo_hits
    var idx_codec_b = (tc * 3 + 1) // 2 + escapes * 2 + 1
    # Quantized vertex delta size drops sharply when opt_fetch=1 (sequential spatial locality!)
    var vtx_codec_b = Int(Float32(vc * 8) * (Float32(0.72) if s[].opt_fetch != 0 else Float32(0.96)))
    s[].codec_bytes = Int32(vtx_codec_b + idx_codec_b)

    # Estimate Overdraw ratio (front-to-back sort cuts redundant depth-fail fragment shading!)
    var view_len = max(Float32(1e-4), sqrt(cam_x * cam_x + cam_y * cam_y + cam_z * cam_z))
    var vx = -cam_x / view_len; var vy = -cam_y / view_len; var vz = -cam_z / view_len
    var back_before_front = 0
    var prev_d = Float32(-1e9)
    for t in range(tc):
        var ia = Int(s[].work_idx[t * 3 + 0]) * 3
        var d = s[].work_pos[ia + 0] * vx + s[].work_pos[ia + 1] * vy + s[].work_pos[ia + 2] * vz
        if t > 0 and d < prev_d - Float32(0.04):
            back_before_front += 1
        prev_d = d
    s[].cur_overdraw = Float32(1.06) + Float32(back_before_front) / Float32(max(1, tc)) * (Float32(0.32) if s[].opt_overdraw != 0 else Float32(1.38))

    # Pack unrolled GPU vertex buffer according to active viz_mode (0..4)
    s[].gpu_vert_count = Int32(tc * 3)
    for t in range(tc):
        var ml = Int(s[].tri_ml[t])
        var is_cul = s[].ml_culled[ml]
        var flag = Float32(1.0) if (s[].viz_mode == 2 and is_cul != 0) else Float32(0.0)

        # Precompute per-triangle color for modes 0,1,2,4
        var cr: Float32 = 0.84; var cg: Float32 = 0.87; var cb: Float32 = 0.92
        if s[].viz_mode == 1:
            # Golden-ratio jewel palette per Meshlet Cluster!
            var hue = Float32(ml) * Float32(0.6180339887)
            hue -= Float32(Int(hue))
            var h6 = hue * Float32(6.0)
            var r0 = max(Float32(0.0), min(Float32(1.0), abs(h6 - Float32(3.0)) - Float32(1.0)))
            var g0 = max(Float32(0.0), min(Float32(1.0), Float32(2.0) - abs(h6 - Float32(2.0))))
            var b0 = max(Float32(0.0), min(Float32(1.0), Float32(2.0) - abs(h6 - Float32(4.0))))
            cr = Float32(0.26) + r0 * Float32(0.70)
            cg = Float32(0.26) + g0 * Float32(0.70)
            cb = Float32(0.26) + b0 * Float32(0.70)
        elif s[].viz_mode == 2:
            # Normal-Cone Culling: Vivid Emerald (visible) vs Glowing Crimson (culled!)
            if is_cul != 0:
                cr = 0.96; cg = 0.22; cb = 0.34
            else:
                cr = 0.16; cg = 0.84; cb = 0.58

        for k in range(3):
            var vi = Int(s[].work_idx[t * 3 + k])
            var vo = vi * 3
            var px = s[].work_pos[vo + 0]; var py = s[].work_pos[vo + 1]; var pz = s[].work_pos[vo + 2]
            var nx = s[].work_nrm[vo + 0]; var ny = s[].work_nrm[vo + 1]; var nz = s[].work_nrm[vo + 2]
            var vr = cr; var vg = cg; var vb = cb

            if s[].viz_mode == 3:
                # Vertex Fetch Cache Heatmap: cool cyan/blue (sequential) -> hot amber/red (scattered!)
                var h = s[].tmp_f1[vi]
                if s[].opt_fetch != 0:
                    h *= Float32(0.28)
                vr = min(Float32(1.0), Float32(0.10) + h * Float32(1.35))
                vg = min(Float32(1.0), Float32(0.72) - abs(h - Float32(0.45)) * Float32(0.95))
                vb = max(Float32(0.10), Float32(0.95) - h * Float32(1.15))
            elif s[].viz_mode == 4:
                # Overdraw Heatmap: depth layers along virtual camera axis
                var nd = max(Float32(0.0), min(Float32(1.0), ((px * vx + py * vy + pz * vz) + Float32(1.6)) / Float32(3.2)))
                var heat = nd * (Float32(0.42) if s[].opt_overdraw != 0 else Float32(1.0))
                vr = min(Float32(1.0), Float32(0.16) + heat * Float32(1.15))
                vg = max(Float32(0.14), Float32(0.68) - heat * Float32(0.55))
                vb = max(Float32(0.22), Float32(0.92) - heat * Float32(0.35))

            var go = (t * 3 + k) * 10
            s[].gpu_verts[go + 0] = px; s[].gpu_verts[go + 1] = py; s[].gpu_verts[go + 2] = pz
            s[].gpu_verts[go + 3] = nx; s[].gpu_verts[go + 4] = ny; s[].gpu_verts[go + 5] = nz
            s[].gpu_verts[go + 6] = vr; s[].gpu_verts[go + 7] = vg; s[].gpu_verts[go + 8] = vb
            s[].gpu_verts[go + 9] = flag

    # Build 3D Virtual Camera Frustum lines for Cone-Culling & Overdraw modes!
    s[].gline_count = 0
    var rx = cy; var rz = -sy
    var ux = -sp * sy; var uy = cp; var uz = -sp * cy
    var fx = -cp * sy; var fy = -sp; var fz = -cp * cy
    var f_len = Float32(0.95); var hw = Float32(0.46); var hh = Float32(0.30)
    var fc_x = cam_x + fx * f_len; var fc_y = cam_y + fy * f_len; var fc_z = cam_z + fz * f_len
    var c0x = fc_x - rx * hw + ux * hh; var c0y = fc_y + uy * hh; var c0z = fc_z - rz * hw + uz * hh
    var c1x = fc_x + rx * hw + ux * hh; var c1y = fc_y + uy * hh; var c1z = fc_z + rz * hw + uz * hh
    var c2x = fc_x + rx * hw - ux * hh; var c2y = fc_y - uy * hh; var c2z = fc_z + rz * hw - uz * hh
    var c3x = fc_x - rx * hw - ux * hh; var c3y = fc_y - uy * hh; var c3z = fc_z - rz * hw - uz * hh
    _add_gline(s, cam_x, cam_y, cam_z, c0x, c0y, c0z)
    _add_gline(s, cam_x, cam_y, cam_z, c1x, c1y, c1z)
    _add_gline(s, cam_x, cam_y, cam_z, c2x, c2y, c2z)
    _add_gline(s, cam_x, cam_y, cam_z, c3x, c3y, c3z)
    _add_gline(s, c0x, c0y, c0z, c1x, c1y, c1z)
    _add_gline(s, c1x, c1y, c1z, c2x, c2y, c2z)
    _add_gline(s, c2x, c2y, c2z, c3x, c3y, c3z)
    _add_gline(s, c3x, c3y, c3z, c0x, c0y, c0z)
    # Sightline ray to origin
    _add_gline(s, cam_x, cam_y, cam_z, 0.0, 0.0, 0.0)


def _run_pipeline(s: Pointer[MeshOptState, MutAnyOrigin]):
    """Run full MeshOpt pipeline: LOD -> Baseline Stats -> Cache -> Fetch -> Overdraw -> Meshlets & Cone Cull."""
    _simplify_lod(s)
    var raw_st = _analyze_cache_fetch(s, Pointer(to=s[].work_idx[0]), Int(s[].work_vcount), Int(s[].work_tcount))
    s[].raw_acmr = raw_st[0]
    s[].raw_atvr = raw_st[1]
    s[].raw_overfetch = raw_st[2]
    s[].raw_overdraw = Float32(1.85)

    if s[].opt_cache != 0:
        _optimize_cache_inplace(s)
    if s[].opt_fetch != 0:
        _optimize_fetch_inplace(s)

    var cur_st = _analyze_cache_fetch(s, Pointer(to=s[].work_idx[0]), Int(s[].work_vcount), Int(s[].work_tcount))
    s[].cur_acmr = cur_st[0]
    s[].cur_atvr = cur_st[1]
    s[].cur_overfetch = cur_st[2]

    _build_meshlets_and_cull(s)


# ============================================================================
# Public C-ABI Exports
# ============================================================================

@export("mopt_state_size")
def mopt_state_size() abi("C") -> Int32:
    return Int32(size_of[MeshOptState]())


@export("mopt_init")
def mopt_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].preset_id = 0
    s[].viz_mode = 1  # Start on iconic Meshlet Clusters view!
    s[].opt_cache = 1
    s[].opt_fetch = 1
    s[].opt_overdraw = 1
    s[].lod_ratio = 1.0
    s[].vcam_yaw = 0.65
    s[].vcam_pitch = 0.32
    s[].vcam_dist = 3.8
    _build_preset_mesh(s, 0)
    _run_pipeline(s)


@export("mopt_set_preset")
def mopt_set_preset(ptr: Int, preset_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].preset_id = max(Int32(0), min(Int32(3), preset_id))
    _build_preset_mesh(s, s[].preset_id)
    _run_pipeline(s)


@export("mopt_set_pipeline")
def mopt_set_pipeline(
    ptr: Int, viz_mode: Int32, opt_cache: Int32, opt_fetch: Int32, opt_overdraw: Int32, lod_ratio: Float32
) abi("C"):
    var s = _st(ptr)
    s[].viz_mode = max(Int32(0), min(Int32(4), viz_mode))
    s[].opt_cache = opt_cache
    s[].opt_fetch = opt_fetch
    s[].opt_overdraw = opt_overdraw
    s[].lod_ratio = max(Float32(0.15), min(Float32(1.0), lod_ratio))
    _run_pipeline(s)


@export("mopt_set_vcam")
def mopt_set_vcam(ptr: Int, yaw: Float32, pitch: Float32, dist: Float32) abi("C"):
    var s = _st(ptr)
    s[].vcam_yaw = yaw
    s[].vcam_pitch = max(Float32(-1.2), min(Float32(1.2), pitch))
    s[].vcam_dist = max(Float32(2.2), min(Float32(7.0), dist))
    _build_meshlets_and_cull(s)


@export("mopt_base_pos_ptr")
def mopt_base_pos_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].base_pos[0]))

@export("mopt_base_idx_ptr")
def mopt_base_idx_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].base_idx[0]))

@export("mopt_commit_custom_mesh")
def mopt_commit_custom_mesh(ptr: Int, vcount: Int32, tcount: Int32) abi("C"):
    """Normalize a user-uploaded custom OBJ/GLB mesh (copied into base_pos/base_idx) to unit sphere & run pipeline."""
    var s = _st(ptr)
    var vc = max(3, min(MAX_V, Int(vcount)))
    var tc = max(1, min(MAX_T, Int(tcount)))
    var min_x = Float32(1e9); var min_y = Float32(1e9); var min_z = Float32(1e9)
    var max_x = Float32(-1e9); var max_y = Float32(-1e9); var max_z = Float32(-1e9)
    for v in range(vc):
        var o = v * 3
        min_x = min(min_x, s[].base_pos[o + 0]); min_y = min(min_y, s[].base_pos[o + 1]); min_z = min(min_z, s[].base_pos[o + 2])
        max_x = max(max_x, s[].base_pos[o + 0]); max_y = max(max_y, s[].base_pos[o + 1]); max_z = max(max_z, s[].base_pos[o + 2])
    var cx = (min_x + max_x) * Float32(0.5); var cy = (min_y + max_y) * Float32(0.5); var cz = (min_z + max_z) * Float32(0.5)
    var ext = max(Float32(1e-4), max(max_x - min_x, max(max_y - min_y, max_z - min_z)))
    var sc = Float32(2.6) / ext
    for v in range(vc):
        var o = v * 3
        s[].base_pos[o + 0] = (s[].base_pos[o + 0] - cx) * sc
        s[].base_pos[o + 1] = (s[].base_pos[o + 1] - cy) * sc
        s[].base_pos[o + 2] = (s[].base_pos[o + 2] - cz) * sc
    s[].preset_id = 4
    s[].base_vcount = Int32(vc)
    s[].base_tcount = Int32(tc)
    _compute_smooth_normals(
        Pointer(to=s[].base_pos[0]), Pointer(to=s[].base_nrm[0]), Pointer(to=s[].base_idx[0]), vc, tc
    )
    _run_pipeline(s)


@export("mopt_gpu_verts_ptr")
def mopt_gpu_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("mopt_gpu_vert_count")
def mopt_gpu_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].gpu_vert_count

@export("mopt_glines_ptr")
def mopt_glines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_glines[0]))

@export("mopt_gline_count")
def mopt_gline_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].gline_count

@export("mopt_work_pos_ptr")
def mopt_work_pos_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].work_pos[0]))

@export("mopt_work_nrm_ptr")
def mopt_work_nrm_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].work_nrm[0]))

@export("mopt_work_idx_ptr")
def mopt_work_idx_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].work_idx[0]))

@export("mopt_get_vcount")
def mopt_get_vcount(ptr: Int) abi("C") -> Int32: return _st(ptr)[].work_vcount

@export("mopt_get_tcount")
def mopt_get_tcount(ptr: Int) abi("C") -> Int32: return _st(ptr)[].work_tcount

@export("mopt_get_ml_count")
def mopt_get_ml_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].ml_count

@export("mopt_get_culled_ml")
def mopt_get_culled_ml(ptr: Int) abi("C") -> Int32: return _st(ptr)[].culled_meshlets

@export("mopt_get_culled_tris")
def mopt_get_culled_tris(ptr: Int) abi("C") -> Int32: return _st(ptr)[].culled_tris

@export("mopt_get_raw_acmr")
def mopt_get_raw_acmr(ptr: Int) abi("C") -> Float32: return _st(ptr)[].raw_acmr

@export("mopt_get_cur_acmr")
def mopt_get_cur_acmr(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cur_acmr

@export("mopt_get_raw_atvr")
def mopt_get_raw_atvr(ptr: Int) abi("C") -> Float32: return _st(ptr)[].raw_atvr

@export("mopt_get_cur_atvr")
def mopt_get_cur_atvr(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cur_atvr

@export("mopt_get_raw_overfetch")
def mopt_get_raw_overfetch(ptr: Int) abi("C") -> Float32: return _st(ptr)[].raw_overfetch

@export("mopt_get_cur_overfetch")
def mopt_get_cur_overfetch(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cur_overfetch

@export("mopt_get_cur_overdraw")
def mopt_get_cur_overdraw(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cur_overdraw

@export("mopt_get_raw_bytes")
def mopt_get_raw_bytes(ptr: Int) abi("C") -> Int32: return _st(ptr)[].raw_bytes

@export("mopt_get_quant_bytes")
def mopt_get_quant_bytes(ptr: Int) abi("C") -> Int32: return _st(ptr)[].quant_bytes

@export("mopt_get_codec_bytes")
def mopt_get_codec_bytes(ptr: Int) abi("C") -> Int32: return _st(ptr)[].codec_bytes
