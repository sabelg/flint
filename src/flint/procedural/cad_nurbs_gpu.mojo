"""MAX 26.8 GPU CAD Accelerator (`flint.procedural.cad_nurbs_gpu`).

Pure-Mojo 1.3 + MAX 26.8 GPU kernels (with exact CPU fallback for bit-exact parity testing):
  1. `_gpu_nurbs_eval_tess_kernel` / `eval_nurbs_grid_gpu`:
     Parallel GPU rational cubic B-spline surface `D0 + analytic normal + Gaussian/Mean curvature`
     evaluation across `M` patches x `K x K` grid.
  2. `_gpu_lbvh_morton_codes_kernel` + `_gpu_lbvh_morton_pairs_kernel` / `broadphase_aabb_pairs_gpu`:
     Parallel 30-bit Morton code computation + Karras/Morton LBVH spatial-pruned AABB overlap pair
     emission across `N` surface sub-patches.
  3. `_gpu_rolling_ball_batch_kernel` / `march_rolling_ball_gpu`:
     Parallel GPU batched rolling-ball fillet contact solver (`grid_dim = n_chains`, `block_dim = 64`)
     solving Plane-Plane & Plane-Cylinder variable-R rolling-ball stations in parallel.
  4. `_gpu_orient3d_exact_kernel` / `orient3d_exact_batch_gpu`:
     Parallel MAX 26.8 GPU Float64 Shewchuk exact `orient3d` (`two_sum`/`two_prod` expansion
     arithmetic in GPU registers) across `N` near-coplanar tetrahedra.
"""

from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, HostBuffer
from flint.platform.max_context import try_create_max_context

comptime FP32 = Pointer[Float32, MutAnyOrigin]
comptime FP64 = Pointer[Float64, MutAnyOrigin]
comptime IP32 = Pointer[Int32, MutAnyOrigin]

comptime CAD_NURBS_BLK: Int = 128
comptime ROLLING_BALL_STATIONS: Int = 64
comptime ROLLING_BALL_STRIDE: Int = 20
comptime ROLLING_BALL_OUT_STRIDE: Int = 10

comptime ROLLING_BALL_PLANE_PLANE: Float32 = 0.0
comptime ROLLING_BALL_PLANE_CYLINDER: Float32 = 1.0


@always_inline
def _f32_dptr(buf: DeviceBuffer[DType.float32]) -> FP32:
    return FP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _f32_hptr(buf: HostBuffer[DType.float32]) -> FP32:
    return FP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _f64_dptr(buf: DeviceBuffer[DType.float64]) -> FP64:
    return FP64(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _f64_hptr(buf: HostBuffer[DType.float64]) -> FP64:
    return FP64(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i32_dptr(buf: DeviceBuffer[DType.int32]) -> IP32:
    return IP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i32_hptr(buf: HostBuffer[DType.int32]) -> IP32:
    return IP32(unsafe_from_address=Int(buf.unsafe_ptr()))


# ============================================================================
# Kernel 1: Rational Cubic B-Spline Surface D0 + Normal + Curvature Evaluation
# ============================================================================


@always_inline
def _cubic_basis_d0_d1_d2(
    t: Float32,
    mut b: Array[Float32, 4],
    mut db: Array[Float32, 4],
    mut ddb: Array[Float32, 4],
):
    """Exact clamped cubic B-spline / Bernstein basis and 1st/2nd derivatives on `[0, 1]`."""
    var s = Float32(1.0) - t
    var s2 = s * s
    var t2 = t * t
    b[0] = s2 * s
    b[1] = Float32(3.0) * t * s2
    b[2] = Float32(3.0) * t2 * s
    b[3] = t2 * t

    db[0] = Float32(-3.0) * s2
    db[1] = Float32(3.0) * s * (Float32(1.0) - Float32(3.0) * t)
    db[2] = Float32(3.0) * t * (Float32(2.0) - Float32(3.0) * t)
    db[3] = Float32(3.0) * t2

    ddb[0] = Float32(6.0) * s
    ddb[1] = Float32(6.0) * (Float32(3.0) * t - Float32(2.0))
    ddb[2] = Float32(6.0) * (Float32(1.0) - Float32(3.0) * t)
    ddb[3] = Float32(6.0) * t


@always_inline
def _eval_rational_cubic_patch(
    patches: FP32,
    patch_idx: Int,
    u: Float32,
    v: Float32,
    out_ptr: FP32,
    out_base: Int,
):
    """Evaluate rational bicubic patch `D0`, unit normal, Gaussian curvature `K`, and Mean curvature `H`."""
    var bu = Array[Float32, 4](fill=Float32(0.0))
    var dbu = Array[Float32, 4](fill=Float32(0.0))
    var ddbu = Array[Float32, 4](fill=Float32(0.0))
    var bv = Array[Float32, 4](fill=Float32(0.0))
    var dbv = Array[Float32, 4](fill=Float32(0.0))
    var ddbv = Array[Float32, 4](fill=Float32(0.0))
    _cubic_basis_d0_d1_d2(u, bu, dbu, ddbu)
    _cubic_basis_d0_d1_d2(v, bv, dbv, ddbv)

    var ax: Float32 = 0.0; var ay: Float32 = 0.0; var az: Float32 = 0.0; var aw: Float32 = 0.0
    var aux: Float32 = 0.0; var auy: Float32 = 0.0; var auz: Float32 = 0.0; var auw: Float32 = 0.0
    var avx: Float32 = 0.0; var avy: Float32 = 0.0; var avz: Float32 = 0.0; var avw: Float32 = 0.0
    var auux: Float32 = 0.0; var auuy: Float32 = 0.0; var auuz: Float32 = 0.0; var auuw: Float32 = 0.0
    var auvx: Float32 = 0.0; var auvy: Float32 = 0.0; var auvz: Float32 = 0.0; var auvw: Float32 = 0.0
    var avvx: Float32 = 0.0; var avvy: Float32 = 0.0; var avvz: Float32 = 0.0; var avvw: Float32 = 0.0

    var p_base = patch_idx * 64
    for i in range(4):
        var bi = bu[i]; var dbi = dbu[i]; var ddbi = ddbu[i]
        for j in range(4):
            var bj = bv[j]; var dbj = dbv[j]; var ddbj = ddbv[j]
            var off = p_base + (i * 4 + j) * 4
            var px = patches.unsafe_offset(off + 0).unsafe_load()
            var py = patches.unsafe_offset(off + 1).unsafe_load()
            var pz = patches.unsafe_offset(off + 2).unsafe_load()
            var w = patches.unsafe_offset(off + 3).unsafe_load()
            var wx = px * w; var wy = py * w; var wz = pz * w

            var b00 = bi * bj
            var b10 = dbi * bj
            var b01 = bi * dbj
            var b20 = ddbi * bj
            var b11 = dbi * dbj
            var b02 = bi * ddbj

            ax += b00 * wx; ay += b00 * wy; az += b00 * wz; aw += b00 * w
            aux += b10 * wx; auy += b10 * wy; auz += b10 * wz; auw += b10 * w
            avx += b01 * wx; avy += b01 * wy; avz += b01 * wz; avw += b01 * w
            auux += b20 * wx; auuy += b20 * wy; auuz += b20 * wz; auuw += b20 * w
            auvx += b11 * wx; auvy += b11 * wy; auvz += b11 * wz; auvw += b11 * w
            avvx += b02 * wx; avvy += b02 * wy; avvz += b02 * wz; avvw += b02 * w

    var inv_w = Float32(1.0) / max(aw, Float32(1.0e-12))
    var sx = ax * inv_w; var sy = ay * inv_w; var sz = az * inv_w

    var sux = (aux - auw * sx) * inv_w
    var suy = (auy - auw * sy) * inv_w
    var suz = (auz - auw * sz) * inv_w

    var svx = (avx - avw * sx) * inv_w
    var svy = (avy - avw * sy) * inv_w
    var svz = (avz - avw * sz) * inv_w

    var suux = (auux - Float32(2.0) * auw * sux - auuw * sx) * inv_w
    var suuy = (auuy - Float32(2.0) * auw * suy - auuw * sy) * inv_w
    var suuz = (auuz - Float32(2.0) * auw * suz - auuw * sz) * inv_w

    var suvx = (auvx - auw * svx - avw * sux - auvw * sx) * inv_w
    var suvy = (auvy - auw * svy - avw * suy - auvw * sy) * inv_w
    var suvz = (auvz - auw * svz - avw * suz - auvw * sz) * inv_w

    var svvx = (avvx - Float32(2.0) * avw * svx - avvw * sx) * inv_w
    var svvy = (avvy - Float32(2.0) * avw * svy - avvw * sy) * inv_w
    var svvz = (avvz - Float32(2.0) * avw * svz - avvw * sz) * inv_w

    # Unit normal n = normalize(Su x Sv)
    var nx = suy * svz - suz * svy
    var ny = suz * svx - sux * svz
    var nz = sux * svy - suy * svx
    var n_len = sqrt(nx * nx + ny * ny + nz * nz)
    if n_len > Float32(1.0e-12):
        var inv_n = Float32(1.0) / n_len
        nx *= inv_n; ny *= inv_n; nz *= inv_n
    else:
        nx = Float32(0.0); ny = Float32(0.0); nz = Float32(1.0)

    # First & second fundamental forms -> Gaussian K & Mean H curvature
    var e_ff = sux * sux + suy * suy + suz * suz
    var f_ff = sux * svx + suy * svy + suz * svz
    var g_ff = svx * svx + svy * svy + svz * svz
    var denom = e_ff * g_ff - f_ff * f_ff

    var l_sf = suux * nx + suuy * ny + suuz * nz
    var m_sf = suvx * nx + suvy * ny + suvz * nz
    var n_sf = svvx * nx + svvy * ny + svvz * nz

    var k_gauss: Float32 = 0.0
    var h_mean: Float32 = 0.0
    if denom > Float32(1.0e-12):
        k_gauss = (l_sf * n_sf - m_sf * m_sf) / denom
        h_mean = (e_ff * n_sf - Float32(2.0) * f_ff * m_sf + g_ff * l_sf) / (Float32(2.0) * denom)

    out_ptr.unsafe_offset(out_base + 0).unsafe_store(sx)
    out_ptr.unsafe_offset(out_base + 1).unsafe_store(sy)
    out_ptr.unsafe_offset(out_base + 2).unsafe_store(sz)
    out_ptr.unsafe_offset(out_base + 3).unsafe_store(nx)
    out_ptr.unsafe_offset(out_base + 4).unsafe_store(ny)
    out_ptr.unsafe_offset(out_base + 5).unsafe_store(nz)
    out_ptr.unsafe_offset(out_base + 6).unsafe_store(k_gauss)
    out_ptr.unsafe_offset(out_base + 7).unsafe_store(h_mean)


def _gpu_nurbs_eval_tess_kernel(
    patches: FP32,
    out_samples: FP32,
    n_patches: Int32,
    grid_k: Int32,
):
    """MAX 26.8 GPU kernel: parallel rational bicubic surface D0 + normal + curvature."""
    var tid = Int(global_idx.x)
    var k = Int(grid_k)
    var kk = k * k
    var total = Int(n_patches) * kk
    if tid >= total:
        return
    var p = tid // kk
    var rem = tid - p * kk
    var iu = rem // k
    var iv = rem - iu * k
    var denom = Float32(k - 1) if k > 1 else Float32(1.0)
    var u = Float32(iu) / denom
    var v = Float32(iv) / denom
    _eval_rational_cubic_patch(patches, p, u, v, out_samples, tid * 8)


def eval_nurbs_grid_gpu(
    patches: List[Float32],
    n_patches: Int,
    grid_k: Int,
    force_cpu: Bool = False,
) raises -> Tuple[Bool, List[Float32]]:
    """Evaluate `n_patches` rational cubic B-spline patches on a `grid_k x grid_k` grid.

    Returns `(used_gpu, samples)` with 8 floats per sample: `(px, py, pz, nx, ny, nz, K, H)`.
    """
    var total = n_patches * grid_k * grid_k
    var out_len = total * 8
    if total == 0:
        return (False, List[Float32]())

    if not force_cpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var n_in = n_patches * 64
            var hp = c.enqueue_create_host_buffer[DType.float32](n_in)
            var pp = _f32_hptr(hp)
            for i in range(n_in):
                pp.unsafe_offset(i).unsafe_store(patches[i])
            var dp = c.enqueue_create_buffer[DType.float32](n_in)
            var dout = c.enqueue_create_buffer[DType.float32](out_len)
            var hout = c.enqueue_create_host_buffer[DType.float32](out_len)
            c.enqueue_copy(dp, hp)
            c.enqueue_function[_gpu_nurbs_eval_tess_kernel](
                _f32_dptr(dp),
                _f32_dptr(dout),
                Int32(n_patches),
                Int32(grid_k),
                grid_dim=(total + CAD_NURBS_BLK - 1) // CAD_NURBS_BLK,
                block_dim=CAD_NURBS_BLK,
            )
            c.enqueue_copy(hout, dout)
            c.synchronize()
            var res = List[Float32](length=out_len, fill=0.0)
            var pout = _f32_hptr(hout)
            for i in range(out_len):
                res[i] = pout.unsafe_offset(i).unsafe_load()
            return (True, res^)

    # Exact CPU fallback
    var res = List[Float32](length=out_len, fill=0.0)
    var p_ptr = FP32(unsafe_from_address=Int(patches.unsafe_ptr()))
    var o_ptr = FP32(unsafe_from_address=Int(res.unsafe_ptr()))
    var denom = Float32(grid_k - 1) if grid_k > 1 else Float32(1.0)
    for p in range(n_patches):
        for iu in range(grid_k):
            var u = Float32(iu) / denom
            for iv in range(grid_k):
                var v = Float32(iv) / denom
                var tid = (p * grid_k + iu) * grid_k + iv
                _eval_rational_cubic_patch(p_ptr, p, u, v, o_ptr, tid * 8)
    return (False, res^)


# ============================================================================
# Kernel 2: Parallel 30-bit Morton LBVH Broadphase AABB Pair Emission
# ============================================================================


@always_inline
def _expand_bits_10(v_in: UInt32) -> UInt32:
    var v = (v_in * UInt32(0x00010001)) & UInt32(0xFF0000FF)
    v = (v * UInt32(0x00000101)) & UInt32(0x0F00F00F)
    v = (v * UInt32(0x00000011)) & UInt32(0xC30C30C3)
    v = (v * UInt32(0x00000005)) & UInt32(0x49249249)
    return v


@always_inline
def _compute_morton_30(
    cx: Float32,
    cy: Float32,
    cz: Float32,
    sx0: Float32,
    sy0: Float32,
    sz0: Float32,
    inv_sx: Float32,
    inv_sy: Float32,
    inv_sz: Float32,
) -> Int32:
    var nx = max(Float32(0.0), min(Float32(1.0), (cx - sx0) * inv_sx))
    var ny = max(Float32(0.0), min(Float32(1.0), (cy - sy0) * inv_sy))
    var nz = max(Float32(0.0), min(Float32(1.0), (cz - sz0) * inv_sz))
    var qx = UInt32(min(Float32(1023.0), nx * Float32(1023.0)))
    var qy = UInt32(min(Float32(1023.0), ny * Float32(1023.0)))
    var qz = UInt32(min(Float32(1023.0), nz * Float32(1023.0)))
    var code = (_expand_bits_10(qx) << UInt32(2)) | (_expand_bits_10(qy) << UInt32(1)) | _expand_bits_10(qz)
    return Int32(code)


def _gpu_lbvh_morton_codes_kernel(
    aabbs: FP32,
    out_morton: IP32,
    n_boxes: Int32,
    sx0: Float32,
    sy0: Float32,
    sz0: Float32,
    inv_sx: Float32,
    inv_sy: Float32,
    inv_sz: Float32,
):
    """MAX 26.8 GPU kernel: compute 30-bit Morton codes for `n_boxes` AABB centroids."""
    var i = Int(global_idx.x)
    if i >= Int(n_boxes):
        return
    var o = i * 6
    var cx = Float32(0.5) * (aabbs.unsafe_offset(o + 0).unsafe_load() + aabbs.unsafe_offset(o + 3).unsafe_load())
    var cy = Float32(0.5) * (aabbs.unsafe_offset(o + 1).unsafe_load() + aabbs.unsafe_offset(o + 4).unsafe_load())
    var cz = Float32(0.5) * (aabbs.unsafe_offset(o + 2).unsafe_load() + aabbs.unsafe_offset(o + 5).unsafe_load())
    var code = _compute_morton_30(cx, cy, cz, sx0, sy0, sz0, inv_sx, inv_sy, inv_sz)
    out_morton.unsafe_offset(i).unsafe_store(code)


@always_inline
def _aabb_overlap(
    ax0: Float32, ay0: Float32, az0: Float32, ax1: Float32, ay1: Float32, az1: Float32,
    bx0: Float32, by0: Float32, bz0: Float32, bx1: Float32, by1: Float32, bz1: Float32,
) -> Bool:
    return (
        ax0 <= bx1 and ax1 >= bx0
        and ay0 <= by1 and ay1 >= by0
        and az0 <= bz1 and az1 >= bz0
    )


@always_inline
def _lbvh_traverse_one(
    leaf_i: Int,
    n_boxes: Int,
    leaf_orig: IP32,
    leaf_aabbs: FP32,
    node_left: IP32,
    node_right: IP32,
    node_aabbs: FP32,
    max_per_box: Int,
    out_pairs: IP32,
    out_counts: IP32,
):
    """Stack-based LBVH traversal emitting all overlapping upper-triangular pairs `(orig_i < orig_j)`."""
    var orig_i = Int(leaf_orig.unsafe_offset(leaf_i).unsafe_load())
    var lo = leaf_i * 6
    var ax0 = leaf_aabbs.unsafe_offset(lo + 0).unsafe_load()
    var ay0 = leaf_aabbs.unsafe_offset(lo + 1).unsafe_load()
    var az0 = leaf_aabbs.unsafe_offset(lo + 2).unsafe_load()
    var ax1 = leaf_aabbs.unsafe_offset(lo + 3).unsafe_load()
    var ay1 = leaf_aabbs.unsafe_offset(lo + 4).unsafe_load()
    var az1 = leaf_aabbs.unsafe_offset(lo + 5).unsafe_load()

    var cnt: Int32 = 0
    if n_boxes <= 1:
        out_counts.unsafe_offset(orig_i).unsafe_store(Int32(0))
        return

    var stack = Array[Int32, 64](fill=Int32(0))
    var sp = 1
    stack[0] = Int32(0)  # root internal node 0
    var base_out = orig_i * max_per_box

    while sp > 0:
        sp -= 1
        var nd = Int(stack[sp])
        var lc = Int(node_left.unsafe_offset(nd).unsafe_load())
        var rc = Int(node_right.unsafe_offset(nd).unsafe_load())

        # Check left child (`>= 0` internal node, `< 0` leaf `-(idx + 1)`)
        if lc < 0:
            var lj = -(lc + 1)
            var orig_j = Int(leaf_orig.unsafe_offset(lj).unsafe_load())
            if orig_i < orig_j:
                var jo = lj * 6
                if _aabb_overlap(
                    ax0, ay0, az0, ax1, ay1, az1,
                    leaf_aabbs.unsafe_offset(jo + 0).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 1).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 2).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 3).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 4).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 5).unsafe_load(),
                ):
                    if Int(cnt) < max_per_box:
                        out_pairs.unsafe_offset(base_out + Int(cnt)).unsafe_store(Int32(orig_j))
                        cnt += 1
        else:
            var no = lc * 6
            if _aabb_overlap(
                ax0, ay0, az0, ax1, ay1, az1,
                node_aabbs.unsafe_offset(no + 0).unsafe_load(),
                node_aabbs.unsafe_offset(no + 1).unsafe_load(),
                node_aabbs.unsafe_offset(no + 2).unsafe_load(),
                node_aabbs.unsafe_offset(no + 3).unsafe_load(),
                node_aabbs.unsafe_offset(no + 4).unsafe_load(),
                node_aabbs.unsafe_offset(no + 5).unsafe_load(),
            ):
                if sp < 64:
                    stack[sp] = Int32(lc)
                    sp += 1

        # Check right child
        if rc < 0:
            var lj = -(rc + 1)
            var orig_j = Int(leaf_orig.unsafe_offset(lj).unsafe_load())
            if orig_i < orig_j:
                var jo = lj * 6
                if _aabb_overlap(
                    ax0, ay0, az0, ax1, ay1, az1,
                    leaf_aabbs.unsafe_offset(jo + 0).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 1).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 2).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 3).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 4).unsafe_load(),
                    leaf_aabbs.unsafe_offset(jo + 5).unsafe_load(),
                ):
                    if Int(cnt) < max_per_box:
                        out_pairs.unsafe_offset(base_out + Int(cnt)).unsafe_store(Int32(orig_j))
                        cnt += 1
        else:
            var no = rc * 6
            if _aabb_overlap(
                ax0, ay0, az0, ax1, ay1, az1,
                node_aabbs.unsafe_offset(no + 0).unsafe_load(),
                node_aabbs.unsafe_offset(no + 1).unsafe_load(),
                node_aabbs.unsafe_offset(no + 2).unsafe_load(),
                node_aabbs.unsafe_offset(no + 3).unsafe_load(),
                node_aabbs.unsafe_offset(no + 4).unsafe_load(),
                node_aabbs.unsafe_offset(no + 5).unsafe_load(),
            ):
                if sp < 64:
                    stack[sp] = Int32(rc)
                    sp += 1

    out_counts.unsafe_offset(orig_i).unsafe_store(cnt)


def _gpu_lbvh_morton_pairs_kernel(
    leaf_orig: IP32,
    leaf_aabbs: FP32,
    node_left: IP32,
    node_right: IP32,
    node_aabbs: FP32,
    out_pairs: IP32,
    out_counts: IP32,
    n_boxes: Int32,
    max_per_box: Int32,
):
    """MAX 26.8 GPU kernel: spatial-pruned LBVH AABB overlap pair emission."""
    var leaf_i = Int(global_idx.x)
    if leaf_i >= Int(n_boxes):
        return
    _lbvh_traverse_one(
        leaf_i, Int(n_boxes), leaf_orig, leaf_aabbs,
        node_left, node_right, node_aabbs, Int(max_per_box),
        out_pairs, out_counts,
    )


def _sort_morton_indices(mortons: List[Int32], n: Int) -> List[Int32]:
    """Deterministic mergesort returning leaf permutation sorted by `(morton[i], i)`."""
    var idx = List[Int32]()
    for i in range(n):
        idx.append(Int32(i))
    var tmp = List[Int32](length=n, fill=Int32(0))
    var width = 1
    while width < n:
        var start = 0
        while start < n:
            var mid = min(start + width, n)
            var end = min(start + 2 * width, n)
            var i = start
            var j = mid
            var k = start
            while i < mid and j < end:
                var ia = Int(idx[i])
                var ib = Int(idx[j])
                if mortons[ia] < mortons[ib] or (mortons[ia] == mortons[ib] and ia < ib):
                    tmp[k] = idx[i]
                    i += 1
                else:
                    tmp[k] = idx[j]
                    j += 1
                k += 1
            while i < mid:
                tmp[k] = idx[i]; i += 1; k += 1
            while j < end:
                tmp[k] = idx[j]; j += 1; k += 1
            for t in range(start, end):
                idx[t] = tmp[t]
            start += 2 * width
        width *= 2
    return idx^


def _build_morton_lbvh_recursive(
    sorted_morton: List[Int32],
    leaf_aabbs: List[Float32],
    first: Int,
    last: Int,
    mut node_left: List[Int32],
    mut node_right: List[Int32],
    mut node_aabbs: List[Float32],
) -> Int32:
    """Build Morton-ordered binary LBVH internal node; returns node idx (>=0) or `-(leaf+1)`."""
    if first == last:
        return Int32(-(first + 1))

    var nd = len(node_left)
    node_left.append(Int32(0))
    node_right.append(Int32(0))
    for _ in range(6):
        node_aabbs.append(Float32(0.0))

    # Split at highest differing bit between sorted_morton[first] and sorted_morton[last]
    var c_first = sorted_morton[first]
    var c_last = sorted_morton[last]
    var split = (first + last) // 2
    if c_first != c_last:
        var diff = UInt32(c_first) ^ UInt32(c_last)
        var highest_bit: UInt32 = UInt32(1) << UInt32(29)
        while highest_bit > UInt32(1) and (diff & highest_bit) == UInt32(0):
            highest_bit >>= UInt32(1)
        var lo = first
        var hi = last
        while lo + 1 < hi:
            var mid = (lo + hi) // 2
            if (UInt32(sorted_morton[mid]) & highest_bit) == (UInt32(c_first) & highest_bit):
                lo = mid
            else:
                hi = mid
        split = lo

    var lc = _build_morton_lbvh_recursive(sorted_morton, leaf_aabbs, first, split, node_left, node_right, node_aabbs)
    var rc = _build_morton_lbvh_recursive(sorted_morton, leaf_aabbs, split + 1, last, node_left, node_right, node_aabbs)
    node_left[nd] = lc
    node_right[nd] = rc

    var ax0: Float32; var ay0: Float32; var az0: Float32
    var ax1: Float32; var ay1: Float32; var az1: Float32
    if lc < 0:
        var o = (-(Int(lc) + 1)) * 6
        ax0 = leaf_aabbs[o + 0]; ay0 = leaf_aabbs[o + 1]; az0 = leaf_aabbs[o + 2]
        ax1 = leaf_aabbs[o + 3]; ay1 = leaf_aabbs[o + 4]; az1 = leaf_aabbs[o + 5]
    else:
        var o = Int(lc) * 6
        ax0 = node_aabbs[o + 0]; ay0 = node_aabbs[o + 1]; az0 = node_aabbs[o + 2]
        ax1 = node_aabbs[o + 3]; ay1 = node_aabbs[o + 4]; az1 = node_aabbs[o + 5]

    var bx0: Float32; var by0: Float32; var bz0: Float32
    var bx1: Float32; var by1: Float32; var bz1: Float32
    if rc < 0:
        var o = (-(Int(rc) + 1)) * 6
        bx0 = leaf_aabbs[o + 0]; by0 = leaf_aabbs[o + 1]; bz0 = leaf_aabbs[o + 2]
        bx1 = leaf_aabbs[o + 3]; by1 = leaf_aabbs[o + 4]; bz1 = leaf_aabbs[o + 5]
    else:
        var o = Int(rc) * 6
        bx0 = node_aabbs[o + 0]; by0 = node_aabbs[o + 1]; bz0 = node_aabbs[o + 2]
        bx1 = node_aabbs[o + 3]; by1 = node_aabbs[o + 4]; bz1 = node_aabbs[o + 5]

    var no = nd * 6
    node_aabbs[no + 0] = min(ax0, bx0)
    node_aabbs[no + 1] = min(ay0, by0)
    node_aabbs[no + 2] = min(az0, bz0)
    node_aabbs[no + 3] = max(ax1, bx1)
    node_aabbs[no + 4] = max(ay1, by1)
    node_aabbs[no + 5] = max(az1, bz1)
    return Int32(nd)


def _sort_small_int32(mut arr: List[Int32], start: Int, count: Int):
    for i in range(1, count):
        var key = arr[start + i]
        var j = i - 1
        while j >= 0 and arr[start + j] > key:
            arr[start + j + 1] = arr[start + j]
            j -= 1
        arr[start + j + 1] = key


def broadphase_aabb_pairs_gpu(
    aabbs: List[Float32],
    n_boxes: Int,
    max_pairs_per_box: Int = 64,
    force_cpu: Bool = False,
) raises -> Tuple[Bool, List[Int32], List[Int32]]:
    """Compute 30-bit Morton codes + LBVH spatial-pruned AABB overlap pairs on MAX 26.8 GPU.

    Returns `(used_gpu, morton_codes, flat_pairs)` where `flat_pairs = [a0, b0, a1, b1, ...]` with `a < b`.
    """
    if n_boxes <= 0:
        return (False, List[Int32](), List[Int32]())

    # Compute scene bounds for 30-bit Morton quantization
    var sx0 = aabbs[0]; var sy0 = aabbs[1]; var sz0 = aabbs[2]
    var sx1 = aabbs[3]; var sy1 = aabbs[4]; var sz1 = aabbs[5]
    for i in range(1, n_boxes):
        var o = i * 6
        sx0 = min(sx0, aabbs[o + 0]); sy0 = min(sy0, aabbs[o + 1]); sz0 = min(sz0, aabbs[o + 2])
        sx1 = max(sx1, aabbs[o + 3]); sy1 = max(sy1, aabbs[o + 4]); sz1 = max(sz1, aabbs[o + 5])
    var inv_sx = Float32(1.0) / max(sx1 - sx0, Float32(1.0e-6))
    var inv_sy = Float32(1.0) / max(sy1 - sy0, Float32(1.0e-6))
    var inv_sz = Float32(1.0) / max(sz1 - sz0, Float32(1.0e-6))

    var used_gpu = False
    var mortons = List[Int32](length=n_boxes, fill=Int32(0))
    var opt = try_create_max_context() if not force_cpu else None

    if opt:
        var c = opt.take()
        used_gpu = True
        # Stage 1: GPU 30-bit Morton codes
        var ha = c.enqueue_create_host_buffer[DType.float32](n_boxes * 6)
        var pa = _f32_hptr(ha)
        for i in range(n_boxes * 6):
            pa.unsafe_offset(i).unsafe_store(aabbs[i])
        var da = c.enqueue_create_buffer[DType.float32](n_boxes * 6)
        var dm = c.enqueue_create_buffer[DType.int32](n_boxes)
        var hm = c.enqueue_create_host_buffer[DType.int32](n_boxes)
        c.enqueue_copy(da, ha)
        c.enqueue_function[_gpu_lbvh_morton_codes_kernel](
            _f32_dptr(da), _i32_dptr(dm), Int32(n_boxes),
            sx0, sy0, sz0, inv_sx, inv_sy, inv_sz,
            grid_dim=(n_boxes + CAD_NURBS_BLK - 1) // CAD_NURBS_BLK,
            block_dim=CAD_NURBS_BLK,
        )
        c.enqueue_copy(hm, dm)
        c.synchronize()
        var pm = _i32_hptr(hm)
        for i in range(n_boxes):
            mortons[i] = pm.unsafe_offset(i).unsafe_load()

        if n_boxes <= 1:
            return (True, mortons^, List[Int32]())

        # Sort by GPU-computed Morton codes & build compact LBVH
        var perm = _sort_morton_indices(mortons, n_boxes)
        var sorted_morton = List[Int32](length=n_boxes, fill=Int32(0))
        var leaf_aabbs = List[Float32](length=n_boxes * 6, fill=Float32(0.0))
        for i in range(n_boxes):
            var oi = Int(perm[i])
            sorted_morton[i] = mortons[oi]
            for k in range(6):
                leaf_aabbs[i * 6 + k] = aabbs[oi * 6 + k]

        var node_left = List[Int32]()
        var node_right = List[Int32]()
        var node_aabbs = List[Float32]()
        _ = _build_morton_lbvh_recursive(sorted_morton, leaf_aabbs, 0, n_boxes - 1, node_left, node_right, node_aabbs)
        var n_nodes = len(node_left)

        # Stage 2: GPU LBVH spatial-pruned traversal & pair emission
        var h_orig = c.enqueue_create_host_buffer[DType.int32](n_boxes)
        var h_laabb = c.enqueue_create_host_buffer[DType.float32](n_boxes * 6)
        var h_nl = c.enqueue_create_host_buffer[DType.int32](n_nodes)
        var h_nr = c.enqueue_create_host_buffer[DType.int32](n_nodes)
        var h_naabb = c.enqueue_create_host_buffer[DType.float32](n_nodes * 6)
        var p_orig = _i32_hptr(h_orig); var p_la = _f32_hptr(h_laabb)
        var p_nl = _i32_hptr(h_nl); var p_nr = _i32_hptr(h_nr); var p_na = _f32_hptr(h_naabb)
        for i in range(n_boxes): p_orig.unsafe_offset(i).unsafe_store(perm[i])
        for i in range(n_boxes * 6): p_la.unsafe_offset(i).unsafe_store(leaf_aabbs[i])
        for i in range(n_nodes):
            p_nl.unsafe_offset(i).unsafe_store(node_left[i])
            p_nr.unsafe_offset(i).unsafe_store(node_right[i])
        for i in range(n_nodes * 6): p_na.unsafe_offset(i).unsafe_store(node_aabbs[i])

        var d_orig = c.enqueue_create_buffer[DType.int32](n_boxes)
        var d_laabb = c.enqueue_create_buffer[DType.float32](n_boxes * 6)
        var d_nl = c.enqueue_create_buffer[DType.int32](n_nodes)
        var d_nr = c.enqueue_create_buffer[DType.int32](n_nodes)
        var d_naabb = c.enqueue_create_buffer[DType.float32](n_nodes * 6)
        var d_pairs = c.enqueue_create_buffer[DType.int32](n_boxes * max_pairs_per_box)
        var d_counts = c.enqueue_create_buffer[DType.int32](n_boxes)
        var h_pairs = c.enqueue_create_host_buffer[DType.int32](n_boxes * max_pairs_per_box)
        var h_counts = c.enqueue_create_host_buffer[DType.int32](n_boxes)

        c.enqueue_copy(d_orig, h_orig)
        c.enqueue_copy(d_laabb, h_laabb)
        c.enqueue_copy(d_nl, h_nl)
        c.enqueue_copy(d_nr, h_nr)
        c.enqueue_copy(d_naabb, h_naabb)
        c.enqueue_function[_gpu_lbvh_morton_pairs_kernel](
            _i32_dptr(d_orig), _f32_dptr(d_laabb),
            _i32_dptr(d_nl), _i32_dptr(d_nr), _f32_dptr(d_naabb),
            _i32_dptr(d_pairs), _i32_dptr(d_counts),
            Int32(n_boxes), Int32(max_pairs_per_box),
            grid_dim=(n_boxes + CAD_NURBS_BLK - 1) // CAD_NURBS_BLK,
            block_dim=CAD_NURBS_BLK,
        )
        c.enqueue_copy(h_pairs, d_pairs)
        c.enqueue_copy(h_counts, d_counts)
        c.synchronize()

        var raw_pairs = List[Int32](length=n_boxes * max_pairs_per_box, fill=Int32(0))
        var raw_counts = List[Int32](length=n_boxes, fill=Int32(0))
        var pp_out = _i32_hptr(h_pairs); var pc_out = _i32_hptr(h_counts)
        for i in range(n_boxes):
            raw_counts[i] = pc_out.unsafe_offset(i).unsafe_load()
            var cnt = Int(raw_counts[i])
            var base = i * max_pairs_per_box
            for k in range(cnt):
                raw_pairs[base + k] = pp_out.unsafe_offset(base + k).unsafe_load()

        var flat_pairs = List[Int32]()
        for i in range(n_boxes):
            var cnt = Int(raw_counts[i])
            if cnt > 0:
                _sort_small_int32(raw_pairs, i * max_pairs_per_box, cnt)
                for k in range(cnt):
                    flat_pairs.append(Int32(i))
                    flat_pairs.append(raw_pairs[i * max_pairs_per_box + k])
        return (True, mortons^, flat_pairs^)

    # Exact CPU fallback
    for i in range(n_boxes):
        var o = i * 6
        var cx = Float32(0.5) * (aabbs[o + 0] + aabbs[o + 3])
        var cy = Float32(0.5) * (aabbs[o + 1] + aabbs[o + 4])
        var cz = Float32(0.5) * (aabbs[o + 2] + aabbs[o + 5])
        mortons[i] = _compute_morton_30(cx, cy, cz, sx0, sy0, sz0, inv_sx, inv_sy, inv_sz)

    if n_boxes <= 1:
        return (False, mortons^, List[Int32]())

    var perm = _sort_morton_indices(mortons, n_boxes)
    var sorted_morton = List[Int32](length=n_boxes, fill=Int32(0))
    var leaf_aabbs = List[Float32](length=n_boxes * 6, fill=Float32(0.0))
    for i in range(n_boxes):
        var oi = Int(perm[i])
        sorted_morton[i] = mortons[oi]
        for k in range(6):
            leaf_aabbs[i * 6 + k] = aabbs[oi * 6 + k]

    var node_left = List[Int32]()
    var node_right = List[Int32]()
    var node_aabbs = List[Float32]()
    _ = _build_morton_lbvh_recursive(sorted_morton, leaf_aabbs, 0, n_boxes - 1, node_left, node_right, node_aabbs)

    var raw_pairs = List[Int32](length=n_boxes * max_pairs_per_box, fill=Int32(0))
    var raw_counts = List[Int32](length=n_boxes, fill=Int32(0))
    var p_orig = IP32(unsafe_from_address=Int(perm.unsafe_ptr()))
    var p_la = FP32(unsafe_from_address=Int(leaf_aabbs.unsafe_ptr()))
    var p_nl = IP32(unsafe_from_address=Int(node_left.unsafe_ptr()))
    var p_nr = IP32(unsafe_from_address=Int(node_right.unsafe_ptr()))
    var p_na = FP32(unsafe_from_address=Int(node_aabbs.unsafe_ptr()))
    var p_pairs = IP32(unsafe_from_address=Int(raw_pairs.unsafe_ptr()))
    var p_counts = IP32(unsafe_from_address=Int(raw_counts.unsafe_ptr()))

    for li in range(n_boxes):
        _lbvh_traverse_one(li, n_boxes, p_orig, p_la, p_nl, p_nr, p_na, max_pairs_per_box, p_pairs, p_counts)

    var flat_pairs = List[Int32]()
    for i in range(n_boxes):
        var cnt = Int(raw_counts[i])
        if cnt > 0:
            _sort_small_int32(raw_pairs, i * max_pairs_per_box, cnt)
            for k in range(cnt):
                flat_pairs.append(Int32(i))
                flat_pairs.append(raw_pairs[i * max_pairs_per_box + k])
    return (used_gpu, mortons^, flat_pairs^)


# ============================================================================
# Kernel 3: Batched Rolling-Ball Fillet Contact Solver (Plane-Plane & Plane-Cylinder)
# ============================================================================


def pack_rolling_ball_plane_plane(
    mut dst: List[Float32],
    p1x: Float32, p1y: Float32, p1z: Float32,
    n1x: Float32, n1y: Float32, n1z: Float32,
    p2x: Float32, p2y: Float32, p2z: Float32,
    n2x: Float32, n2y: Float32, n2z: Float32,
    r0: Float32, r1: Float32, r_bulge: Float32,
    s0: Float32, s1: Float32,
):
    """Append a 20-float Plane-Plane variable-R rolling-ball chain descriptor."""
    dst.append(ROLLING_BALL_PLANE_PLANE)
    dst.append(p1x); dst.append(p1y); dst.append(p1z)
    dst.append(n1x); dst.append(n1y); dst.append(n1z)
    dst.append(p2x); dst.append(p2y); dst.append(p2z)
    dst.append(n2x); dst.append(n2y); dst.append(n2z)
    dst.append(r0); dst.append(r1); dst.append(r_bulge)
    dst.append(s0); dst.append(s1)
    dst.append(Float32(0.0)); dst.append(Float32(1.0))


def pack_rolling_ball_plane_cylinder(
    mut dst: List[Float32],
    p1x: Float32, p1y: Float32, p1z: Float32,
    n1x: Float32, n1y: Float32, n1z: Float32,
    c0x: Float32, c0y: Float32, c0z: Float32,
    ax: Float32, ay: Float32, az: Float32,
    r0: Float32, r1: Float32, r_bulge: Float32,
    theta0: Float32, theta1: Float32,
    cyl_radius: Float32,
    cyl_sign: Float32 = Float32(1.0),
):
    """Append a 20-float Plane-Cylinder variable-R rolling-ball chain descriptor."""
    dst.append(ROLLING_BALL_PLANE_CYLINDER)
    dst.append(p1x); dst.append(p1y); dst.append(p1z)
    dst.append(n1x); dst.append(n1y); dst.append(n1z)
    dst.append(c0x); dst.append(c0y); dst.append(c0z)
    dst.append(ax); dst.append(ay); dst.append(az)
    dst.append(r0); dst.append(r1); dst.append(r_bulge)
    dst.append(theta0); dst.append(theta1)
    dst.append(cyl_radius); dst.append(cyl_sign)


@always_inline
def _solve_rolling_ball_station(
    chains: FP32,
    chain_idx: Int,
    station_idx: Int,
    out_stations: FP32,
):
    """Solve exact rolling-ball center `C`, contacts `Q1, Q2`, and variable radius `R(t)`."""
    var co = chain_idx * ROLLING_BALL_STRIDE
    var kind = chains.unsafe_offset(co + 0).unsafe_load()
    var p1x = chains.unsafe_offset(co + 1).unsafe_load()
    var p1y = chains.unsafe_offset(co + 2).unsafe_load()
    var p1z = chains.unsafe_offset(co + 3).unsafe_load()
    var n1x = chains.unsafe_offset(co + 4).unsafe_load()
    var n1y = chains.unsafe_offset(co + 5).unsafe_load()
    var n1z = chains.unsafe_offset(co + 6).unsafe_load()
    var p2x = chains.unsafe_offset(co + 7).unsafe_load()
    var p2y = chains.unsafe_offset(co + 8).unsafe_load()
    var p2z = chains.unsafe_offset(co + 9).unsafe_load()
    var n2x = chains.unsafe_offset(co + 10).unsafe_load()
    var n2y = chains.unsafe_offset(co + 11).unsafe_load()
    var n2z = chains.unsafe_offset(co + 12).unsafe_load()
    var r0 = chains.unsafe_offset(co + 13).unsafe_load()
    var r1 = chains.unsafe_offset(co + 14).unsafe_load()
    var r_bulge = chains.unsafe_offset(co + 15).unsafe_load()
    var s0 = chains.unsafe_offset(co + 16).unsafe_load()
    var s1 = chains.unsafe_offset(co + 17).unsafe_load()
    var cyl_r = chains.unsafe_offset(co + 18).unsafe_load()
    var cyl_sign = chains.unsafe_offset(co + 19).unsafe_load()

    # Normalize n1 and n2
    var l1 = sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
    if l1 > Float32(1.0e-12):
        n1x /= l1; n1y /= l1; n1z /= l1
    var l2 = sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
    if l2 > Float32(1.0e-12):
        n2x /= l2; n2y /= l2; n2z /= l2

    var t = Float32(station_idx) / Float32(ROLLING_BALL_STATIONS - 1)
    var r_val = r0 + (r1 - r0) * t + r_bulge * Float32(4.0) * t * (Float32(1.0) - t)

    var cx: Float32; var cy: Float32; var cz: Float32
    var q1x: Float32; var q1y: Float32; var q1z: Float32
    var q2x: Float32; var q2y: Float32; var q2z: Float32

    if kind < Float32(0.5):
        # Plane-Plane variable-R rolling ball
        var d1 = p1x * n1x + p1y * n1y + p1z * n1z + r_val
        var d2 = p2x * n2x + p2y * n2y + p2z * n2z + r_val
        var cos_a = n1x * n2x + n1y * n2y + n1z * n2z
        var denom = max(Float32(1.0) - cos_a * cos_a, Float32(1.0e-10))
        var a_c = (d1 - d2 * cos_a) / denom
        var b_c = (d2 - d1 * cos_a) / denom

        # Intersection spine direction = normalize(n1 x n2)
        var dx = n1y * n2z - n1z * n2y
        var dy = n1z * n2x - n1x * n2z
        var dz = n1x * n2y - n1y * n2x
        var dl = max(sqrt(dx * dx + dy * dy + dz * dz), Float32(1.0e-10))
        dx /= dl; dy /= dl; dz /= dl

        var s_pos = s0 + (s1 - s0) * t
        cx = a_c * n1x + b_c * n2x + s_pos * dx
        cy = a_c * n1y + b_c * n2y + s_pos * dy
        cz = a_c * n1z + b_c * n2z + s_pos * dz

        q1x = cx - r_val * n1x; q1y = cy - r_val * n1y; q1z = cz - r_val * n1z
        q2x = cx - r_val * n2x; q2y = cy - r_val * n2y; q2z = cz - r_val * n2z
    else:
        # Plane-Cylinder variable-R rolling ball (`p2 = cyl_origin`, `n2 = cyl_axis`)
        var rx: Float32 = 1.0; var ry: Float32 = 0.0; var rz: Float32 = 0.0
        if abs(n2x) >= Float32(0.8):
            rx = Float32(0.0); ry = Float32(1.0); rz = Float32(0.0)
        # u = normalize(n2 x r), v = n2 x u
        var ux = n2y * rz - n2z * ry
        var uy = n2z * rx - n2x * rz
        var uz = n2x * ry - n2y * rx
        var ul = max(sqrt(ux * ux + uy * uy + uz * uz), Float32(1.0e-10))
        ux /= ul; uy /= ul; uz /= ul
        var vx = n2y * uz - n2z * uy
        var vy = n2z * ux - n2x * uz
        var vz = n2x * uy - n2y * ux

        var theta = s0 + (s1 - s0) * t
        var ct = cos(theta)
        var st = sin(theta)
        var radx = ct * ux + st * vx
        var rady = ct * uy + st * vy
        var radz = ct * uz + st * vz

        var r_off = cyl_r + cyl_sign * r_val
        var bx = p2x + r_off * radx
        var by = p2y + r_off * rady
        var bz = p2z + r_off * radz

        var axis_dot_n1 = n2x * n1x + n2y * n1y + n2z * n1z
        var safe_den = axis_dot_n1
        if abs(safe_den) < Float32(1.0e-6):
            safe_den = Float32(1.0e-6) if safe_den >= Float32(0.0) else Float32(-1.0e-6)

        var plane_err = (bx - p1x) * n1x + (by - p1y) * n1y + (bz - p1z) * n1z
        var z_ax = (r_val - plane_err) / safe_den

        cx = bx + z_ax * n2x
        cy = by + z_ax * n2y
        cz = bz + z_ax * n2z

        q1x = cx - r_val * n1x; q1y = cy - r_val * n1y; q1z = cz - r_val * n1z
        q2x = p2x + cyl_r * radx + z_ax * n2x
        q2y = p2y + cyl_r * rady + z_ax * n2y
        q2z = p2z + cyl_r * radz + z_ax * n2z

    var oo = (chain_idx * ROLLING_BALL_STATIONS + station_idx) * ROLLING_BALL_OUT_STRIDE
    out_stations.unsafe_offset(oo + 0).unsafe_store(cx)
    out_stations.unsafe_offset(oo + 1).unsafe_store(cy)
    out_stations.unsafe_offset(oo + 2).unsafe_store(cz)
    out_stations.unsafe_offset(oo + 3).unsafe_store(q1x)
    out_stations.unsafe_offset(oo + 4).unsafe_store(q1y)
    out_stations.unsafe_offset(oo + 5).unsafe_store(q1z)
    out_stations.unsafe_offset(oo + 6).unsafe_store(q2x)
    out_stations.unsafe_offset(oo + 7).unsafe_store(q2y)
    out_stations.unsafe_offset(oo + 8).unsafe_store(q2z)
    out_stations.unsafe_offset(oo + 9).unsafe_store(r_val)


def _gpu_rolling_ball_batch_kernel(
    chains: FP32,
    out_stations: FP32,
    n_chains: Int32,
):
    """MAX 26.8 GPU kernel (`grid_dim = n_chains`, `block_dim = 64`): batched rolling-ball stations."""
    var gid = Int(global_idx.x)
    var chain_idx = gid // ROLLING_BALL_STATIONS
    var station_idx = gid - chain_idx * ROLLING_BALL_STATIONS
    if chain_idx >= Int(n_chains):
        return
    _solve_rolling_ball_station(chains, chain_idx, station_idx, out_stations)


def march_rolling_ball_gpu(
    chains: List[Float32],
    n_chains: Int,
    force_cpu: Bool = False,
) raises -> Tuple[Bool, List[Float32]]:
    """Solve `n_chains x 64` rolling-ball fillet stations (`grid = n_chains, block = 64`) on MAX 26.8 GPU.

    Returns `(used_gpu, stations)` with 10 floats per station: `(cx, cy, cz, q1x, q1y, q1z, q2x, q2y, q2z, R)`.
    """
    var out_len = n_chains * ROLLING_BALL_STATIONS * ROLLING_BALL_OUT_STRIDE
    if n_chains <= 0:
        return (False, List[Float32]())

    if not force_cpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var in_len = n_chains * ROLLING_BALL_STRIDE
            var hc = c.enqueue_create_host_buffer[DType.float32](in_len)
            var pc = _f32_hptr(hc)
            for i in range(in_len):
                pc.unsafe_offset(i).unsafe_store(chains[i])
            var dc = c.enqueue_create_buffer[DType.float32](in_len)
            var dout = c.enqueue_create_buffer[DType.float32](out_len)
            var hout = c.enqueue_create_host_buffer[DType.float32](out_len)
            c.enqueue_copy(dc, hc)
            c.enqueue_function[_gpu_rolling_ball_batch_kernel](
                _f32_dptr(dc),
                _f32_dptr(dout),
                Int32(n_chains),
                grid_dim=n_chains,
                block_dim=ROLLING_BALL_STATIONS,
            )
            c.enqueue_copy(hout, dout)
            c.synchronize()
            var res = List[Float32](length=out_len, fill=0.0)
            var po = _f32_hptr(hout)
            for i in range(out_len):
                res[i] = po.unsafe_offset(i).unsafe_load()
            return (True, res^)

    # Exact CPU fallback
    var res = List[Float32](length=out_len, fill=0.0)
    var c_ptr = FP32(unsafe_from_address=Int(chains.unsafe_ptr()))
    var o_ptr = FP32(unsafe_from_address=Int(res.unsafe_ptr()))
    for ch in range(n_chains):
        for st in range(ROLLING_BALL_STATIONS):
            _solve_rolling_ball_station(c_ptr, ch, st, o_ptr)
    return (False, res^)


# ============================================================================
# Kernel 4: Exact Float64 Shewchuk `orient3d` Expansion Arithmetic in GPU Registers
# ============================================================================

comptime SHEWCHUK_SPLITTER: Float64 = 134217729.0  # 2^27 + 1


@always_inline
def _two_sum(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var x = a + b
    var bvirt = x - a
    var avirt = x - bvirt
    var bround = b - bvirt
    var around = a - avirt
    return (x, around + bround)


@always_inline
def _two_diff(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var x = a - b
    var bvirt = a - x
    var avirt = x + bvirt
    var bround = bvirt - b
    var around = a - avirt
    return (x, around + bround)


@always_inline
def _split_f64(a: Float64) -> Tuple[Float64, Float64]:
    var c = SHEWCHUK_SPLITTER * a
    var abig = c - a
    var ahi = c - abig
    var alo = a - ahi
    return (ahi, alo)


@always_inline
def _two_prod(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var x = a * b
    var sa = _split_f64(a)
    var sb = _split_f64(b)
    var err1 = x - (sa[0] * sb[0])
    var err2 = err1 - (sa[1] * sb[0])
    var err3 = err2 - (sa[0] * sb[1])
    return (x, (sa[1] * sb[1]) - err3)


@always_inline
def _two_prod_presplit(
    a: Float64, b: Float64, bhi: Float64, blo: Float64
) -> Tuple[Float64, Float64]:
    var x = a * b
    var sa = _split_f64(a)
    var err1 = x - (sa[0] * bhi)
    var err2 = err1 - (sa[1] * bhi)
    var err3 = err2 - (sa[0] * blo)
    return (x, (sa[1] * blo) - err3)


@always_inline
def _two_one_diff(a1: Float64, a0: Float64, b: Float64) -> Tuple[Float64, Float64, Float64]:
    var d0 = _two_diff(a0, b)
    var s1 = _two_sum(a1, d0[0])
    return (s1[0], s1[1], d0[1])


@always_inline
def _two_two_diff_arr(
    a1: Float64, a0: Float64, b1: Float64, b0: Float64
) -> Array[Float64, 4]:
    var t1 = _two_one_diff(a1, a0, b0)
    var t2 = _two_one_diff(t1[0], t1[1], b1)
    var res = Array[Float64, 4](fill=0.0)
    res[0] = t1[2]
    res[1] = t2[2]
    res[2] = t2[1]
    res[3] = t2[0]
    return res^


@always_inline
def _exact_det2(a: Float64, b: Float64, c: Float64, d: Float64) -> Array[Float64, 4]:
    """Exact 4-component expansion of `a * b - c * d`."""
    var p1 = _two_prod(a, b)
    var p2 = _two_prod(c, d)
    return _two_two_diff_arr(p1[0], p1[1], p2[0], p2[1])


@always_inline
def _exp_sum_zeroelim[N1: Int, N2: Int, NOUT: Int](
    e: Array[Float64, N1],
    elen: Int,
    f: Array[Float64, N2],
    flen: Int,
    mut h: Array[Float64, NOUT],
) -> Int:
    """Shewchuk `fast_expansion_sum_zeroelim` in fixed register arrays."""
    if elen == 0:
        var k = 0
        for i in range(flen):
            if f[i] != 0.0:
                h[k] = f[i]; k += 1
        if k == 0:
            h[0] = 0.0; return 1
        return k
    if flen == 0:
        var k = 0
        for i in range(elen):
            if e[i] != 0.0:
                h[k] = e[i]; k += 1
        if k == 0:
            h[0] = 0.0; return 1
        return k

    var ei = 0
    var fi = 0
    var q_val: Float64
    var enow = e[0]
    var fnow = f[0]
    if abs(fnow) < abs(enow):
        q_val = fnow
        fi = 1
    else:
        q_val = enow
        ei = 1

    var h_idx = 0
    while ei < elen or fi < flen:
        var nxt: Float64
        if ei < elen and fi < flen:
            if abs(f[fi]) < abs(e[ei]):
                nxt = f[fi]; fi += 1
            else:
                nxt = e[ei]; ei += 1
        elif ei < elen:
            nxt = e[ei]; ei += 1
        else:
            nxt = f[fi]; fi += 1

        var ts = _two_sum(q_val, nxt)
        q_val = ts[0]
        if ts[1] != 0.0:
            h[h_idx] = ts[1]
            h_idx += 1

    if q_val != 0.0 or h_idx == 0:
        h[h_idx] = q_val
        h_idx += 1
    return h_idx


@always_inline
def _exp_scale_zeroelim[NIN: Int, NOUT: Int](
    e: Array[Float64, NIN],
    elen: Int,
    b: Float64,
    mut h: Array[Float64, NOUT],
) -> Int:
    """Shewchuk `scale_expansion_zeroelim` in fixed register arrays."""
    if elen == 0 or b == 0.0:
        h[0] = 0.0
        return 1
    var sb = _split_f64(b)
    var bhi = sb[0]
    var blo = sb[1]
    var h_idx = 0
    var p0 = _two_prod_presplit(e[0], b, bhi, blo)
    var q_val = p0[0]
    if p0[1] != 0.0:
        h[h_idx] = p0[1]; h_idx += 1

    for i in range(1, elen):
        var pi = _two_prod_presplit(e[i], b, bhi, blo)
        var s1 = _two_sum(q_val, pi[1])
        if s1[1] != 0.0:
            h[h_idx] = s1[1]; h_idx += 1
        var s2 = _two_sum(pi[0], s1[0])
        if s2[1] != 0.0:
            h[h_idx] = s2[1]; h_idx += 1
        q_val = s2[0]

    if q_val != 0.0 or h_idx == 0:
        h[h_idx] = q_val; h_idx += 1
    return h_idx


@always_inline
def _neg_arr[N: Int](a: Array[Float64, N]) -> Array[Float64, N]:
    var r = Array[Float64, N](fill=0.0)
    for i in range(N):
        r[i] = -a[i]
    return r^


@always_inline
def orient3d_exact_f64(
    ax: Float64, ay: Float64, az: Float64,
    bx: Float64, by: Float64, bz: Float64,
    cx: Float64, cy: Float64, cz: Float64,
    dx: Float64, dy: Float64, dz: Float64,
) -> Tuple[Int32, Float64]:
    """Exact Float64 Shewchuk `orient3d(a, b, c, d)` returning `(sign, exact_sum)`.

    Computes `det([[a-d], [b-d], [c-d]])` with zero coordinate-subtraction roundoff using
    exact 2x2 minors and Shewchuk expansion arithmetic entirely in registers.
    """
    # Exact 2x2 minors (each 4-component non-overlapping expansion)
    var ab = _exact_det2(ax, by, bx, ay)
    var bc = _exact_det2(bx, cy, cx, by)
    var cd = _exact_det2(cx, dy, dx, cy)
    var da = _exact_det2(dx, ay, ax, dy)
    var ac = _exact_det2(ax, cy, cx, ay)
    var bd = _exact_det2(bx, dy, dx, by)

    # bcd = bc + cd - bd (coeff of +az)
    var tmp1 = Array[Float64, 8](fill=0.0)
    var l_tmp1 = _exp_sum_zeroelim(bc, 4, cd, 4, tmp1)
    var nb = _neg_arr(bd)
    var bcd = Array[Float64, 12](fill=0.0)
    var l_bcd = _exp_sum_zeroelim(tmp1, l_tmp1, nb, 4, bcd)

    # cda = cd + da + ac (coeff of -bz)
    var tmp2 = Array[Float64, 8](fill=0.0)
    var l_tmp2 = _exp_sum_zeroelim(cd, 4, da, 4, tmp2)
    var cda = Array[Float64, 12](fill=0.0)
    var l_cda = _exp_sum_zeroelim(tmp2, l_tmp2, ac, 4, cda)

    # dab = da + ab + bd (coeff of +cz)
    var tmp3 = Array[Float64, 8](fill=0.0)
    var l_tmp3 = _exp_sum_zeroelim(da, 4, ab, 4, tmp3)
    var dab = Array[Float64, 12](fill=0.0)
    var l_dab = _exp_sum_zeroelim(tmp3, l_tmp3, bd, 4, dab)

    # abc = ab + bc - ac (coeff of -dz)
    var tmp4 = Array[Float64, 8](fill=0.0)
    var l_tmp4 = _exp_sum_zeroelim(ab, 4, bc, 4, tmp4)
    var nac = _neg_arr(ac)
    var abc = Array[Float64, 12](fill=0.0)
    var l_abc = _exp_sum_zeroelim(tmp4, l_tmp4, nac, 4, abc)

    # Scale by az, -bz, cz, -dz
    var adet = Array[Float64, 24](fill=0.0)
    var l_adet = _exp_scale_zeroelim(bcd, l_bcd, az, adet)
    var bdet = Array[Float64, 24](fill=0.0)
    var l_bdet = _exp_scale_zeroelim(cda, l_cda, -bz, bdet)
    var cdet = Array[Float64, 24](fill=0.0)
    var l_cdet = _exp_scale_zeroelim(dab, l_dab, cz, cdet)
    var ddet = Array[Float64, 24](fill=0.0)
    var l_ddet = _exp_scale_zeroelim(abc, l_abc, -dz, ddet)

    # Sum (adet + bdet) + (cdet + ddet)
    var abdet = Array[Float64, 48](fill=0.0)
    var l_abdet = _exp_sum_zeroelim(adet, l_adet, bdet, l_bdet, abdet)
    var cddet = Array[Float64, 48](fill=0.0)
    var l_cddet = _exp_sum_zeroelim(cdet, l_cdet, ddet, l_ddet, cddet)

    var total = Array[Float64, 96](fill=0.0)
    var l_tot = _exp_sum_zeroelim(abdet, l_abdet, cddet, l_cddet, total)

    # Leading component determines exact sign; sum gives Float64 approximation
    var lead = total[l_tot - 1]
    var det_sum = 0.0
    for i in range(l_tot):
        det_sum += total[i]

    var sgn: Int32 = 0
    if lead > 0.0:
        sgn = Int32(1)
    elif lead < 0.0:
        sgn = Int32(-1)
    return (sgn, det_sum)


def _gpu_orient3d_exact_kernel(
    tets: FP64,
    out_signs: IP32,
    out_dets: FP64,
    n_tets: Int32,
):
    """MAX 26.8 GPU kernel: exact Float64 Shewchuk `orient3d` across `n_tets` tetrahedra."""
    var i = Int(global_idx.x)
    if i >= Int(n_tets):
        return
    var o = i * 12
    var res = orient3d_exact_f64(
        tets.unsafe_offset(o + 0).unsafe_load(),
        tets.unsafe_offset(o + 1).unsafe_load(),
        tets.unsafe_offset(o + 2).unsafe_load(),
        tets.unsafe_offset(o + 3).unsafe_load(),
        tets.unsafe_offset(o + 4).unsafe_load(),
        tets.unsafe_offset(o + 5).unsafe_load(),
        tets.unsafe_offset(o + 6).unsafe_load(),
        tets.unsafe_offset(o + 7).unsafe_load(),
        tets.unsafe_offset(o + 8).unsafe_load(),
        tets.unsafe_offset(o + 9).unsafe_load(),
        tets.unsafe_offset(o + 10).unsafe_load(),
        tets.unsafe_offset(o + 11).unsafe_load(),
    )
    out_signs.unsafe_offset(i).unsafe_store(res[0])
    out_dets.unsafe_offset(i).unsafe_store(res[1])


def orient3d_exact_batch_gpu(
    tets: List[Float64],
    n_tets: Int,
    force_cpu: Bool = False,
) raises -> Tuple[Bool, List[Int32], List[Float64]]:
    """Run exact Float64 Shewchuk `orient3d` across `n_tets` tetrahedra on MAX 26.8 GPU.

    `tets` layout: `[n_tets * 12]` (`ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz`).
    Returns `(used_gpu, exact_signs, det_estimates)`.
    """
    if n_tets <= 0:
        return (False, List[Int32](), List[Float64]())

    if not force_cpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var in_len = n_tets * 12
            var ht = c.enqueue_create_host_buffer[DType.float64](in_len)
            var pt = _f64_hptr(ht)
            for i in range(in_len):
                pt.unsafe_offset(i).unsafe_store(tets[i])
            var dt = c.enqueue_create_buffer[DType.float64](in_len)
            var ds = c.enqueue_create_buffer[DType.int32](n_tets)
            var dd = c.enqueue_create_buffer[DType.float64](n_tets)
            var hs = c.enqueue_create_host_buffer[DType.int32](n_tets)
            var hd = c.enqueue_create_host_buffer[DType.float64](n_tets)
            c.enqueue_copy(dt, ht)
            c.enqueue_function[_gpu_orient3d_exact_kernel](
                _f64_dptr(dt), _i32_dptr(ds), _f64_dptr(dd), Int32(n_tets),
                grid_dim=(n_tets + CAD_NURBS_BLK - 1) // CAD_NURBS_BLK,
                block_dim=CAD_NURBS_BLK,
            )
            c.enqueue_copy(hs, ds)
            c.enqueue_copy(hd, dd)
            c.synchronize()

            var signs = List[Int32](length=n_tets, fill=Int32(0))
            var dets = List[Float64](length=n_tets, fill=0.0)
            var ps = _i32_hptr(hs); var pd = _f64_hptr(hd)
            for i in range(n_tets):
                signs[i] = ps.unsafe_offset(i).unsafe_load()
                dets[i] = pd.unsafe_offset(i).unsafe_load()
            return (True, signs^, dets^)

    # Exact CPU fallback
    var signs = List[Int32](length=n_tets, fill=Int32(0))
    var dets = List[Float64](length=n_tets, fill=0.0)
    for i in range(n_tets):
        var o = i * 12
        var r = orient3d_exact_f64(
            tets[o + 0], tets[o + 1], tets[o + 2],
            tets[o + 3], tets[o + 4], tets[o + 5],
            tets[o + 6], tets[o + 7], tets[o + 8],
            tets[o + 9], tets[o + 10], tets[o + 11],
        )
        signs[i] = r[0]
        dets[i] = r[1]
    return (False, signs^, dets^)
