"""Consolidated Gen-3D GPU Kernel & `DeviceActHandle` Extension Module (`flint.ml.gen3d_gpu`).

Unifies device-resident sparse submanifold 3D convolution, variable-length segmented
multi-head attention, FP16/BF16 Tensor-Core dense projections, LoRA adapter merge, and
device-resident `DeviceActHandle` CFG + Euler diffusion updates atop `Gen3dGpuRuntime`
so `TrellisGpu`, `UltraTexGpu`, Direct3D-V3, and TripoSG share a single GPU kernel set
with zero duplicate kernel boilerplate and deterministic CPU fallbacks.
"""

from std.collections import List
from std.ffi import external_call
from std.math import exp, max, min, sqrt
from std.memory import stack_allocation, unsafe_stack_allocation
from std.sys import is_nvidia_gpu
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.compute.mma import ld_matrix, mma
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from flint.ml.gen3d_gpu_runtime import (
    DeviceActHandle,
    Gen3dGpuRuntime,
    _g3d_concat_cols_kernel,
    _g3d_cross_attn_kernel,
)
from flint.ml.gpu import FP, TC_ACT_NONE, launch_tc_matmul_dev
from flint.ml.tensor import DT_BF16, DT_F16, DT_F32

comptime G3D_IP = Pointer[Int32, MutAnyOrigin]
comptime G3D_HP = Pointer[Float16, MutAnyOrigin]
comptime G3D_BP = Pointer[BFloat16, MutAnyOrigin]
comptime _G3D_SEG_ROWS: Int = 64
comptime _G3D_SEG_KEYS: Int = 32
comptime _G3D_EW: Int = 256
comptime _G3D_BM: Int = 64
comptime _G3D_BN: Int = 64
comptime _G3D_BK: Int = 32
comptime _G3D_LDS: Int = _G3D_BK + 8


@always_inline
def _g3d_half(x: Float32) -> Float32:
    return Float32(Float16(x))


# ---------------------------------------------------------------------------
# Consolidated Shared GPU Kernels (shared by Gen3dGpuRuntime, TrellisGpu, UltraTexGpu)
# ---------------------------------------------------------------------------


def _g3d_to_half_kernel(src: FP, dst: G3D_HP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, Float16(src.unsafe_load(i)))


def _g3d_bias_half_kernel(y: FP, b: FP, n: Int32, cols: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        y.unsafe_store(i, _g3d_half(y.unsafe_load(i) + b.unsafe_load(i % Int(cols))))


def _g3d_segment_attention_kernel[
    DP: Int,
](
    qsrc: FP,
    kvsrc: FP,
    dst: FP,
    seg: G3D_IP,
    rows: Int32,
    heads: Int32,
    dim: Int32,
    q_stride: Int32,
    q_off: Int32,
    kv_stride: Int32,
    k_off: Int32,
    v_off: Int32,
    scale: Float32,
    row_blocks: Int32,
    half_round: Int32,
):
    """Variable-length segmented multi-head attention `softmax(scale q k^T) v`.

    One query row per thread; keys restricted to `[seg[2r], seg[2r+1])` with shared-memory
    tiled K/V staging and online softmax. Output shape `[rows, heads * dim]`, optionally
    rounded to FP16 precision when `half_round != 0`."""
    var Ks = stack_allocation[_G3D_SEG_KEYS * DP, Float32, address_space=AddressSpace.shared]()
    var Vs = stack_allocation[_G3D_SEG_KEYS * DP, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var rb = blk % Int(row_blocks)
    var h = blk // Int(row_blocks)
    var dd = Int(dim)
    var first = rb * _G3D_SEG_ROWS
    var last = min(Int(rows), first + _G3D_SEG_ROWS) - 1
    var r = first + t
    var live = r < Int(rows)
    var lo = Int(seg.unsafe_load(2 * first))
    var hi = Int(seg.unsafe_load(2 * last + 1))
    var mine_lo = lo
    var mine_hi = lo
    var qv = SIMD[DType.float32, DP](0)
    if live:
        mine_lo = Int(seg.unsafe_load(2 * r))
        mine_hi = Int(seg.unsafe_load(2 * r + 1))
        var qb = r * Int(q_stride) + Int(q_off) + h * dd
        for d in range(dd):
            qv[d] = qsrc.unsafe_load(qb + d) * scale
    var acc = SIMD[DType.float32, DP](0)
    var mx: Float32 = -3.0e38
    var den: Float32 = 0
    var s0 = lo
    while s0 < hi:
        var e = t
        while e < _G3D_SEG_KEYS * DP:
            var j = e // DP
            var d = e % DP
            var kv: Float32 = 0
            var vv: Float32 = 0
            if s0 + j < hi and d < dd:
                var base = (s0 + j) * Int(kv_stride) + h * dd + d
                kv = kvsrc.unsafe_load(base + Int(k_off))
                vv = kvsrc.unsafe_load(base + Int(v_off))
            Ks[unsafe_offset=e] = kv
            Vs[unsafe_offset=e] = vv
            e += _G3D_SEG_ROWS
        barrier()
        if live:
            var a = max(mine_lo, s0)
            var b = min(mine_hi, s0 + _G3D_SEG_KEYS)
            for key in range(a, b):
                var j = key - s0
                var kr = SIMD[DType.float32, DP](0)
                var vr = SIMD[DType.float32, DP](0)
                comptime for d in range(DP):
                    kr[d] = Ks[unsafe_offset=j * DP + d]
                    vr[d] = Vs[unsafe_offset=j * DP + d]
                var sc = (qv * kr).reduce_add()
                if sc > mx:
                    var corr = exp(mx - sc)
                    acc = acc * corr
                    den = den * corr
                    mx = sc
                var p = exp(sc - mx)
                den += p
                acc += vr * p
        barrier()
        s0 += _G3D_SEG_KEYS
    if live:
        var ob = (r * Int(heads) + h) * dd
        var inv = Float32(1.0) / den if den > Float32(0.0) else Float32(0.0)
        for d in range(dd):
            var v = acc[d] * inv
            dst.unsafe_store(ob + d, _g3d_half(v) if half_round != 0 else v)


def _g3d_sparse_subm_conv3d_f32_kernel(
    x: FP,
    w: FP,
    bias: FP,
    nbr_map: G3D_IP,
    dst: FP,
    out_rows_i: Int32,
    ci_i: Int32,
    co_i: Int32,
    taps_i: Int32,
    has_bias: Int32,
    half_round: Int32,
):
    """Device-resident sparse submanifold 3D convolution over `[out_rows, taps]` neighbor table.

    Layout: `x [in_rows, ci]`, `w [co, taps, ci]`, `nbr_map [out_rows, taps]` (`-1` for empty),
    `dst [out_rows, co]`. One output element `(r, oc)` per thread."""
    var idx = Int(global_idx.x)
    var out_rows = Int(out_rows_i)
    var co = Int(co_i)
    if idx >= out_rows * co:
        return
    var r = idx // co
    var oc = idx % co
    var ci = Int(ci_i)
    var taps = Int(taps_i)
    var acc = bias.unsafe_offset(oc).unsafe_load() if has_bias != 0 else Float32(0.0)
    var map_base = r * taps
    var w_oc_base = oc * taps * ci
    for tp in range(taps):
        var src_r = Int(nbr_map.unsafe_offset(map_base + tp).unsafe_load())
        if src_r < 0:
            continue
        var x_base = src_r * ci
        var w_base = w_oc_base + tp * ci
        for ic in range(ci):
            acc += x.unsafe_offset(x_base + ic).unsafe_load() * w.unsafe_offset(w_base + ic).unsafe_load()
    dst.unsafe_offset(idx).unsafe_store(_g3d_half(acc) if half_round != 0 else acc)


def _g3d_dense_mma_f16_kernel(
    x: G3D_HP, w: G3D_HP, y: FP, rows: Int32, ci: Int32, co: Int32, col_blocks: Int32
):
    """FP16 Tensor-Core `y = x @ w^T` (`64x64` output tile per 4-warp block, `32`-channel shared staging)."""
    var As = stack_allocation[_G3D_BM * _G3D_LDS, Float16, address_space=AddressSpace.shared]()
    var Bs = stack_allocation[_G3D_BN * _G3D_LDS, Float16, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var lane = t % 32
    var warp = t // 32
    var group = lane // 4
    var pair = (lane % 4) * 2
    var r0 = (Int(block_idx.x) // Int(col_blocks)) * _G3D_BM
    var c0 = (Int(block_idx.x) % Int(col_blocks)) * _G3D_BN
    var wm = (warp // 2) * 32
    var wn = (warp % 2) * 32
    var acc = StaticTuple[SIMD[DType.float32, 4], 8](fill=0)
    var k0 = 0
    while k0 < Int(ci):
        comptime for part in range(2):
            var v = t + 128 * part
            var r = v // 4
            var k = (v % 4) * 8
            var av = SIMD[DType.float16, 8](0)
            var bv = SIMD[DType.float16, 8](0)
            if r0 + r < Int(rows) and k0 + k < Int(ci):
                av = x.unsafe_load[width=8, alignment=16]((r0 + r) * Int(ci) + k0 + k)
            if c0 + r < Int(co) and k0 + k < Int(ci):
                bv = w.unsafe_load[width=8, alignment=16]((c0 + r) * Int(ci) + k0 + k)
            comptime for j in range(8):
                As[unsafe_offset=r * _G3D_LDS + k + j] = av[j]
                Bs[unsafe_offset=r * _G3D_LDS + k + j] = bv[j]
        barrier()
        comptime for kk in range(0, _G3D_BK, 16):
            if k0 + kk < Int(ci):
                var a = StaticTuple[SIMD[DType.float16, 8], 2](fill=0)
                comptime for mt in range(2):
                    comptime for j in range(8):
                        a[mt][j] = As[
                            unsafe_offset=(wm + mt * 16 + group + 8 * ((j // 2) % 2)) * _G3D_LDS
                            + kk + pair + j % 2 + 8 * (j // 4)
                        ]
                comptime for nt in range(4):
                    var b = SIMD[DType.float16, 4](0)
                    comptime for j in range(4):
                        b[j] = Bs[
                            unsafe_offset=(wn + nt * 8 + group) * _G3D_LDS
                            + kk + pair + j % 2 + 8 * (j // 2)
                        ]
                    comptime for mt in range(2):
                        var prev = acc[mt * 4 + nt]
                        mma(acc[mt * 4 + nt], a[mt], b, prev)
        barrier()
        k0 += _G3D_BK
    comptime for mt in range(2):
        comptime for nt in range(4):
            comptime for j in range(4):
                var r = r0 + wm + mt * 16 + group + 8 * (j // 2)
                var c = c0 + wn + nt * 8 + pair + j % 2
                if r < Int(rows) and c < Int(co):
                    y.unsafe_store(r * Int(co) + c, acc[mt * 4 + nt][j])


def _g3d_euler_cfg_step_f32_kernel(
    target: FP,
    vel_uncond: FP,
    vel_pos: FP,
    total: Int32,
    guidance: Float32,
    dt: Float32,
    has_cfg: Int32,
):
    """Device-resident F32 Euler + Classifier-Free Guidance latent update."""
    var i = Int(global_idx.x)
    if i >= Int(total):
        return
    var vu = vel_uncond.unsafe_load(i)
    var v = vu
    if has_cfg != 0:
        var vp = vel_pos.unsafe_load(i)
        v = vu + guidance * (vp - vu)
    target.unsafe_store(i, target.unsafe_load(i) + dt * v)


def _g3d_euler_cfg_step_bf16_kernel(
    target: G3D_BP,
    vel_uncond: G3D_BP,
    vel_pos: G3D_BP,
    total: Int32,
    guidance: Float32,
    dt: Float32,
    has_cfg: Int32,
):
    """Device-resident BF16 Euler + optional Classifier-Free Guidance latent update."""
    var i = Int(global_idx.x)
    if i >= Int(total):
        return
    var vu = Float32(vel_uncond.unsafe_load(i))
    var v = vu
    if has_cfg != 0:
        var vp = Float32(vel_pos.unsafe_load(i))
        var delta = Float32(BFloat16(vp - vu))
        v = Float32(BFloat16(vu + Float32(BFloat16(guidance * delta))))
    var cur = Float32(target.unsafe_load(i))
    target.unsafe_store(i, BFloat16(cur + Float32(BFloat16(dt * v))))


def _project_tiled[
    dtype: DType = DType.float32
](
    a: G3D_BP,
    w: G3D_BP,
    result: Pointer[Scalar[dtype], MutAnyOrigin],
    num_rows: Int32,
    inner: Int32,
    num_cols: Int32,
):
    """Shared 64x64 tiled BF16 Tensor-Core projection (`ld_matrix` + `mma`) for UltraTex / DiT blocks."""
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var group = lane // 4
    var pair = lane % 4 * 2
    var k = Int(inner)
    var n = Int(num_cols)
    var base_row = Int(block_idx.y) * 64
    var base_col = Int(block_idx.x) * 64
    var wr = (tid // 64) * 32
    var wc = ((tid // 32) % 2) * 32
    var sm = unsafe_stack_allocation[128 * 40, BFloat16, address_space=.shared]()
    var sums = StaticTuple[SIMD[DType.float32, 4], 8](fill=0)
    for first in range(0, k, 32):
        comptime for chunk in range(2):
            var r = tid // 4 + 32 * chunk
            var off = tid % 4 * 8
            var v = SIMD[DType.bfloat16, 8](0)
            if base_row + r < Int(num_rows):
                v = a.unsafe_load[width=8]((base_row + r) * k + first + off)
            sm.unsafe_store(r * 40 + off, v)
            var weight = SIMD[DType.bfloat16, 8](0)
            if base_col + r < n:
                weight = w.unsafe_load[width=8]((base_col + r) * k + first + off)
            sm.unsafe_store((64 + r) * 40 + off, weight)
        barrier()
        comptime for part in range(2):
            var bs = StaticTuple[SIMD[DType.bfloat16, 4], 4](fill=0)
            comptime for target in range(4):
                var wp = (
                    (64 + wc + 8 * target + lane % 8) * 40
                    + 16 * part
                    + 8 * ((lane // 8) % 2)
                )
                bs[target] = ld_matrix[4](sm.unsafe_offset(wp))
            comptime for m in range(2):
                var ap = (
                    (wr + m * 16 + lane % 16) * 40
                    + 16 * part
                    + 8 * (lane // 16)
                )
                var af = ld_matrix[8](sm.unsafe_offset(ap))
                comptime for target in range(4):
                    var prev = sums[m * 4 + target]
                    mma(sums[m * 4 + target], af, bs[target], prev)
        barrier()
    comptime for m in range(2):
        comptime for target in range(4):
            comptime for j in range(4):
                var r = base_row + wr + 16 * m + group + 8 * (j // 2)
                var c = base_col + wc + target * 8 + pair + j % 2
                if r < Int(num_rows) and c < n:
                    result.unsafe_store(r * n + c, sums[m * 4 + target][j].cast[dtype]())


def _g3d_adapter_merge_bf16_kernel(
    down: FP,
    up: FP,
    weight: G3D_BP,
    rows: Int32,
    cols: Int32,
    rank: Int32,
):
    """TF32 Tensor-Core LoRA adapter merge `weight += BF16(up @ down)` in-place on device."""
    var thread = Int(global_idx.x)
    var lane = thread % 32
    var warp = thread // 32
    var tiles = (Int(cols) + 7) // 8
    var row = (warp // tiles) * 16
    var col = (warp % tiles) * 8
    if row >= Int(rows):
        return
    var group = lane // 4
    var sub = lane % 4
    var acc = SIMD[DType.float32, 4](0)
    comptime if is_nvidia_gpu():
        for first in range(0, Int(rank), 8):
            var a = SIMD[DType.float32, 4](0)
            var b = SIMD[DType.float32, 2](0)
            comptime for j in range(4):
                var r = row + group + 8 * (j % 2)
                var k = first + sub + 4 * (j // 2)
                if r < Int(rows) and k < Int(rank):
                    a[j] = up.unsafe_load(r * Int(rank) + k)
            comptime for j in range(2):
                var k = first + sub + 4 * j
                if col + group < Int(cols) and k < Int(rank):
                    b[j] = down.unsafe_load(k * Int(cols) + col + group)
            var prev = acc
            mma(acc, a, b, prev)
        comptime for j in range(4):
            var r = row + group + 8 * (j // 2)
            var c = col + 2 * sub + j % 2
            if r < Int(rows) and c < Int(cols):
                var i = r * Int(cols) + c
                var delta = BFloat16(acc[j])
                weight.unsafe_store(i, BFloat16(Float32(weight.unsafe_load(i)) + Float32(delta)))
    else:
        for j in range(lane, 128, 32):
            var r = row + j // 8
            var c = col + j % 8
            if r < Int(rows) and c < Int(cols):
                var s = Float32(0.0)
                for k in range(Int(rank)):
                    s += up.unsafe_load(r * Int(rank) + k) * down.unsafe_load(k * Int(cols) + c)
                var i = r * Int(cols) + c
                weight.unsafe_store(i, BFloat16(Float32(weight.unsafe_load(i)) + Float32(BFloat16(s))))


# ---------------------------------------------------------------------------
# High-Level Device-Resident `DeviceActHandle` Operations on `Gen3dGpuRuntime`
# ---------------------------------------------------------------------------


def gen3d_sparse_subm_conv3d_dev(
    mut rt: Gen3dGpuRuntime,
    x: DeviceActHandle,
    w_ptr: Int,
    b_ptr: Int,
    has_bias: Bool,
    neighbor_map: List[Int32],
    out_rows: Int,
    co: Int,
    taps: Int,
    weight_key: Int,
    half_round: Bool = False,
    map_key: Int = 0,
) -> DeviceActHandle:
    """Device-resident sparse submanifold 3D convolution on `Gen3dGpuRuntime`.

    Operates directly on `DeviceActHandle` `x [in_rows, ci]` using resident weights
    `[co, taps, ci]` and integer-key-cached neighbor table `[out_rows, taps]` (`-1` for empty voxel slots),
    falling back deterministically on CPU when no MAX GPU hardware context is present."""
    var out = DeviceActHandle()
    out.rows = out_rows
    out.cols = co
    out.dtype = DT_F32
    var ci = x.cols
    var total = out_rows * co
    if x.on_device and rt.gpu and total > 0 and ci > 0 and taps > 0 and len(neighbor_map) >= out_rows * taps:
        try:
            var map_slot = -1
            var map_addr = 0
            if map_key != 0:
                map_addr = rt.cache_int32_table(map_key, neighbor_map)
            ref gm = rt.gpu.value()
            var widx = gm.weight(weight_key * 4 + 1, w_ptr, co, taps * ci, False)
            var pw = gm.wptr(widx)
            var pb = pw
            if has_bias and b_ptr != 0:
                pb = gm.wptr(gm.weight(weight_key * 4 + 2, b_ptr, 1, co, False))
            if map_addr == 0:
                var map_bytes = len(neighbor_map) * 4
                map_slot = gm.alloc_bytes(map_bytes)
                gm.upload_bytes(map_slot, Int(neighbor_map.unsafe_ptr()), map_bytes)
                map_addr = Int(gm.ptr_bytes(map_slot))
            var pmap = G3D_IP(unsafe_from_address=map_addr)
            var s_out = gm.alloc_bytes(total * 4)
            gm.ctx.enqueue_function[_g3d_sparse_subm_conv3d_f32_kernel](
                gm.ptr_as_fp_bytes(x.slot),
                pw,
                pb,
                pmap,
                gm.ptr_as_fp_bytes(s_out),
                Int32(out_rows),
                Int32(ci),
                Int32(co),
                Int32(taps),
                Int32(1 if (has_bias and b_ptr != 0) else 0),
                Int32(1 if half_round else 0),
                grid_dim=(total + _G3D_EW - 1) // _G3D_EW,
                block_dim=_G3D_EW,
            )
            if map_slot >= 0:
                gm.release_bytes(map_slot)
            out.slot = s_out
            out.on_device = True
            rt.gpu_products += 1
            rt.gpu_ops += 1
            return out^
        except:
            pass
    # Deterministic CPU fallback
    rt.cpu_fallbacks += 1
    var y = List[Float32](length=max(0, total), fill=Float32(0.0))
    var wp = FP(unsafe_from_address=w_ptr)
    var bp = FP(unsafe_from_address=b_ptr)
    for r in range(out_rows):
        var map_base = r * taps
        for oc in range(co):
            var acc = bp.unsafe_offset(oc).unsafe_load() if (has_bias and b_ptr != 0) else Float32(0.0)
            var w_oc_base = oc * taps * ci
            for tp in range(taps):
                var src_r = Int(neighbor_map[map_base + tp])
                if src_r < 0 or src_r >= x.rows:
                    continue
                var x_base = src_r * ci
                var w_base = w_oc_base + tp * ci
                for ic in range(ci):
                    acc += x.host[x_base + ic] * wp.unsafe_offset(w_base + ic).unsafe_load()
            y[r * co + oc] = _g3d_half(acc) if half_round else acc
    out.host = y^
    out.on_device = False
    return out^


def gen3d_segmented_attention_dev(
    mut rt: Gen3dGpuRuntime,
    q: DeviceActHandle,
    q_off: Int,
    kv: DeviceActHandle,
    k_off: Int,
    v_off: Int,
    heads: Int,
    dim: Int,
    segments: List[Int32],
    half_round: Bool = False,
    seg_key: Int = 0,
) -> DeviceActHandle:
    """Device-resident variable-length segmented multi-head attention on `Gen3dGpuRuntime`.

    Each query row `r` attends exclusively to keys in `[segments[2*r], segments[2*r + 1])`
    with integer-key-cached segment tables (`seg_key != 0`, #084).
    Supports `dim <= 128` on GPU and arbitrary `dim` on CPU fallback."""
    var out = DeviceActHandle()
    out.rows = q.rows
    out.cols = heads * dim
    out.dtype = DT_F32
    var total = q.rows * heads * dim
    var scale = Float32(1.0) / sqrt(Float32(max(1, dim)))
    if (
        q.on_device
        and kv.on_device
        and rt.gpu
        and total > 0
        and dim <= 128
        and len(segments) >= 2 * q.rows
    ):
        try:
            var seg_slot = -1
            var seg_addr = 0
            if seg_key != 0:
                seg_addr = rt.cache_int32_table(seg_key, segments)
            ref gm = rt.gpu.value()
            if seg_addr == 0:
                var seg_bytes = len(segments) * 4
                seg_slot = gm.alloc_bytes(seg_bytes)
                gm.upload_bytes(seg_slot, Int(segments.unsafe_ptr()), seg_bytes)
                seg_addr = Int(gm.ptr_bytes(seg_slot))
            var pseg = G3D_IP(unsafe_from_address=seg_addr)
            var s_out = gm.alloc_bytes(total * 4)
            var row_blocks = (q.rows + _G3D_SEG_ROWS - 1) // _G3D_SEG_ROWS
            var hr = Int32(1 if half_round else 0)
            if dim <= 64:
                gm.ctx.enqueue_function[_g3d_segment_attention_kernel[64]](
                    gm.ptr_as_fp_bytes(q.slot), gm.ptr_as_fp_bytes(kv.slot), gm.ptr_as_fp_bytes(s_out), pseg,
                    Int32(q.rows), Int32(heads), Int32(dim),
                    Int32(q.cols), Int32(q_off), Int32(kv.cols), Int32(k_off), Int32(v_off),
                    scale, Int32(row_blocks), hr,
                    grid_dim=row_blocks * heads, block_dim=_G3D_SEG_ROWS,
                )
            else:
                gm.ctx.enqueue_function[_g3d_segment_attention_kernel[128]](
                    gm.ptr_as_fp_bytes(q.slot), gm.ptr_as_fp_bytes(kv.slot), gm.ptr_as_fp_bytes(s_out), pseg,
                    Int32(q.rows), Int32(heads), Int32(dim),
                    Int32(q.cols), Int32(q_off), Int32(kv.cols), Int32(k_off), Int32(v_off),
                    scale, Int32(row_blocks), hr,
                    grid_dim=row_blocks * heads, block_dim=_G3D_SEG_ROWS,
                )
            if seg_slot >= 0:
                gm.release_bytes(seg_slot)
            out.slot = s_out
            out.on_device = True
            rt.gpu_ops += 1
            return out^
        except:
            pass
    # Deterministic CPU fallback
    rt.cpu_fallbacks += 1
    var y = List[Float32](length=max(0, total), fill=Float32(0.0))
    for r in range(q.rows):
        var lo = max(0, Int(segments[2 * r]))
        var hi = min(kv.rows, Int(segments[2 * r + 1]))
        for h in range(heads):
            var qb = r * q.cols + q_off + h * dim
            var ob = (r * heads + h) * dim
            var mx = Float32(-3.0e38)
            var den = Float32(0.0)
            var acc = List[Float32](length=dim, fill=Float32(0.0))
            for key in range(lo, hi):
                var kb = key * kv.cols + k_off + h * dim
                var vb = key * kv.cols + v_off + h * dim
                var sc = Float32(0.0)
                for d in range(dim):
                    sc += q.host[qb + d] * kv.host[kb + d]
                sc *= scale
                if sc > mx:
                    var corr = exp(mx - sc)
                    for d in range(dim):
                        acc[d] *= corr
                    den *= corr
                    mx = sc
                var p = exp(sc - mx)
                den += p
                for d in range(dim):
                    acc[d] += kv.host[vb + d] * p
            var inv = Float32(1.0) / den if den > Float32(0.0) else Float32(0.0)
            for d in range(dim):
                var v = acc[d] * inv
                y[ob + d] = _g3d_half(v) if half_round else v
    out.host = y^
    out.on_device = False
    return out^


def gen3d_cfg_euler_step_dev(
    mut rt: Gen3dGpuRuntime,
    mut target: DeviceActHandle,
    vel_uncond: DeviceActHandle,
    vel_pos: DeviceActHandle,
    guidance: Float32,
    dt: Float32,
    has_cfg: Bool = True,
):
    """In-place device-resident `DeviceActHandle` Classifier-Free Guidance + Euler latent update:
    `target += dt * (vel_uncond + guidance * (vel_pos - vel_uncond))` (zero host roundtrips)."""
    var n = target.numel()
    if n <= 0:
        return
    if target.on_device and vel_uncond.on_device and (not has_cfg or vel_pos.on_device) and rt.gpu:
        try:
            ref gm = rt.gpu.value()
            var vp_ptr = gm.ptr(vel_pos.slot) if has_cfg else gm.ptr(vel_uncond.slot)
            gm.ctx.enqueue_function[_g3d_euler_cfg_step_f32_kernel](
                gm.ptr(target.slot),
                gm.ptr(vel_uncond.slot),
                vp_ptr,
                Int32(n),
                guidance,
                dt,
                Int32(1 if has_cfg else 0),
                grid_dim=(n + _G3D_EW - 1) // _G3D_EW,
                block_dim=_G3D_EW,
            )
            rt.gpu_ops += 1
            return
        except:
            pass
    # Deterministic CPU fallback
    rt.cpu_fallbacks += 1
    for i in range(n):
        var vu = vel_uncond.host[i]
        var v = vu + guidance * (vel_pos.host[i] - vu) if has_cfg else vu
        target.host[i] += dt * v
