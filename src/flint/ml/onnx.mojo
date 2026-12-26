"""Load and run ONNX models in pure Mojo.

`OnnxModel.load(path)` memory-maps the file, parses the protobuf graph and keeps every float
initializer as a zero-copy view into the mapping. `run()` interprets the nodes in their
(topological) file order on the CPU, freeing each intermediate after its last use.

Supported: opset 13-17 graphs without control flow, using float32/int32/int64/bool tensors and
the operators listed in `op_code`. Unsupported operators fail at load time, not mid-run.
"""

from std.collections import Dict
from std.math import cos, exp, floor, isfinite, max, min, pow, sin, sqrt
from std.memory import stack_allocation
from std.time import perf_counter_ns
from std.ffi import external_call
from max.gpu import block_idx, global_idx, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from flint.core.jobs import JobPool, default_worker_count, run_parallel_ctx
from flint.core.safe_fs import SAFE_FS_OK, _O_RDONLY, open_beneath, resolve_confined_path
from flint.platform.os import _fstat_regular_size, open_read, close_fd, write_bytes
from flint.platform.vulkan import VulkanGpu
from std.collections import Optional
from flint.ml.protobuf import PbReader, WIRE_LEN
from flint.ml.vk_interop import SharedGpuBuffer, SharedGpuImage
from flint.ml.ops_more import (
    instance_norm, reduce_max, gru, softplus, ceil_op, conv_rows_in, conv_rows_out, conv1d_gpu_batched,
    chan_binary_applies, par_chan_binary, par_instance_norm, is_last_axis, par_reduce_sum_last,
)
from flint.ml.ops_ext import (
    reduce_mean, lstm, conv1d_ext, conv_transpose1d, pad, round_even, stft, nonzero, resize_linear,
    conv1d_par, conv1d_gpu, row_binary_applies, par_row_binary, par_sin_cos_square, PAR_MIN,
    gather_nd, reduce_min_max,
)
from flint.ml.ops_conv2d import conv2d_nchw, conv2d_nchw_gpu
from flint.ml.ops_image import par_leaky_relu, par_clip, resize2d, pad2d_constant
from flint.ml.gpu import GpuMatmul, FP, dtype_byte_size, gpu_binary_supported, gpu_unary_supported, GU_BF16
from flint.ml.tensor import (
    Tensor,
    DT_F32,
    DT_F16,
    DT_I8,
    DT_U8,
    DT_I32,
    DT_I64,
    DT_BOOL,
    DT_BF16,
    dtype_bytes,
    dequantize_matmul_cpu,
    numel_of,
    shape_str,
    norm_axis,
)
from flint.ml.ops import (
    MAX_RANGE_ELEMS,
    unary, binary, where, clip, cast, transpose, concat, gather, gather_elements, scatter_elements,
    scatter_nd, slice, expand, tile, range_op, onehot, resize_nearest, reduce, argmax, topk, cumsum,
    softmax, softmax_rows, layer_norm, batch_norm, matmul, gemm, conv1d, einsum, fused_attention,
    U_SQRT, U_RELU, U_ATAN, U_COS, U_SIN, U_ABS, U_NEG, U_NOT, U_LEAKY,
    U_ERF, U_EXP, U_TANH, U_SIGMOID, U_RECIP, U_FLOOR,
    B_ADD, B_SUB, B_MUL, B_DIV, B_MOD, B_MAX, B_EQ, B_LT, B_GT, B_AND, B_POW, B_MIN, B_OR,
)

@always_inline
def _raw_quant_int(t: Tensor, idx: Int) -> Int:
    """Reads the raw unscaled quantized integer (`UInt8`/`Int8`) without double-applying `t.scale`/`t.zero_point`."""
    if t.dtype == DT_U8 or t.dtype == DT_I8:
        var raw_b = (
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=t.ext).unsafe_load(idx)
            if t.ext != 0
            else t.raw[idx]
        )
        return (Int(raw_b) - 256 if Int(raw_b) >= 128 else Int(raw_b)) if t.dtype == DT_I8 else Int(raw_b)
    return t.int_at(idx)


@always_inline
def _read_compact_elem(addr: Int, dtype: Int, scale: Float32, zp: Int, idx: Int) -> Float32:
    if dtype == DT_F32:
        return Pointer[Float32, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[alignment=1]()
    if dtype == DT_F16:
        return Float32(
            Pointer[Float16, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[alignment=1]()
        )
    if dtype == DT_BF16:
        return Float32(
            Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[alignment=1]()
        )
    if dtype == DT_I8:
        var q = Int(Pointer[Int8, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load())
        return Float32(q - zp) * scale
    if dtype == DT_U8:
        var q = Int(Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load())
        return Float32(q - zp) * scale
    return Float32(0.0)


@always_inline
def _read_compact_simd8(addr: Int, dtype: Int, scale: Float32, zp: Int, idx: Int) -> SIMD[DType.float32, 8]:
    """Loads 8 contiguous elements from a compact F32/F16/BF16/INT8/UINT8 tensor into SIMD8 float32 (`#082`)."""
    if dtype == DT_F32:
        return Pointer[Float32, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[width=8, alignment=1]()
    if dtype == DT_F16:
        var v = Pointer[Float16, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[width=8, alignment=1]()
        return v.cast[DType.float32]()
    if dtype == DT_BF16:
        var v = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[width=8, alignment=1]()
        return v.cast[DType.float32]()
    if dtype == DT_I8:
        var v = Pointer[Int8, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[width=8, alignment=1]()
        return (v.cast[DType.float32]() - SIMD[DType.float32, 8](Float32(zp))) * SIMD[DType.float32, 8](scale)
    if dtype == DT_U8:
        var v = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr).unsafe_offset(idx).unsafe_load[width=8, alignment=1]()
        return (v.cast[DType.float32]() - SIMD[DType.float32, 8](Float32(zp))) * SIMD[DType.float32, 8](scale)
    return SIMD[DType.float32, 8](0.0)


@fieldwise_init
struct _DequantMatCtx(Copyable, Movable):
    var a_addr: Int
    var a_dt: Int
    var a_scale: Float32
    var a_zp: Int
    var b_addr: Int
    var b_dt: Int
    var b_scale: Float32
    var b_zp: Int
    var c_addr: Int
    var m: Int
    var k: Int
    var n: Int
    var trans_b: Bool
    var rows_per_job: Int


def _dequant_mat_worker(ctx_addr: Int, job_id: Int):
    """SIMD8-vectorized JobPool worker for on-the-fly dequantizing 2D matmul (`#082`)."""
    var ctx = Pointer[_DequantMatCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var r0 = job_id * ctx[].rows_per_job
    var r1 = min(ctx[].m, r0 + ctx[].rows_per_job)
    if r0 >= r1:
        return
    var k = ctx[].k
    var n = ctx[].n
    var a_addr = ctx[].a_addr
    var a_dt = ctx[].a_dt
    var a_sc = ctx[].a_scale
    var a_zp = ctx[].a_zp
    var b_addr = ctx[].b_addr
    var b_dt = ctx[].b_dt
    var b_sc = ctx[].b_scale
    var b_zp = ctx[].b_zp
    var c_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].c_addr)
    var tb = ctx[].trans_b
    for r in range(r0, r1):
        var a_base = r * k
        var c_base = r * n
        if tb:
            for col in range(n):
                var b_base = col * k
                var acc_v = SIMD[DType.float32, 8](0.0)
                var kk = 0
                while kk + 8 <= k:
                    var av = _read_compact_simd8(a_addr, a_dt, a_sc, a_zp, a_base + kk)
                    var bv = _read_compact_simd8(b_addr, b_dt, b_sc, b_zp, b_base + kk)
                    acc_v = av.fma(bv, acc_v)
                    kk += 8
                var acc = acc_v.reduce_add()
                while kk < k:
                    acc += _read_compact_elem(a_addr, a_dt, a_sc, a_zp, a_base + kk) * _read_compact_elem(
                        b_addr, b_dt, b_sc, b_zp, b_base + kk
                    )
                    kk += 1
                c_ptr.unsafe_offset(c_base + col).unsafe_store(acc)
        else:
            var col = 0
            while col + 8 <= n:
                var acc_v = SIMD[DType.float32, 8](0.0)
                for kk in range(k):
                    var av = SIMD[DType.float32, 8](_read_compact_elem(a_addr, a_dt, a_sc, a_zp, a_base + kk))
                    var bv = _read_compact_simd8(b_addr, b_dt, b_sc, b_zp, kk * n + col)
                    acc_v = av.fma(bv, acc_v)
                c_ptr.unsafe_offset(c_base + col).unsafe_store[width=8, alignment=1](acc_v)
                col += 8
            while col < n:
                var acc = Float32(0.0)
                for kk in range(k):
                    acc += _read_compact_elem(a_addr, a_dt, a_sc, a_zp, a_base + kk) * _read_compact_elem(
                        b_addr, b_dt, b_sc, b_zp, kk * n + col
                    )
                c_ptr.unsafe_offset(c_base + col).unsafe_store(acc)
                col += 1


comptime _CONV1D_GPU_BLOCK: Int = 256


def _conv1d_im2col_gpu_kernel[
    ELEM_DTYPE: DType,
](
    x: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    col: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    batch: Int32,
    cin: Int32,
    cin_g: Int32,
    group: Int32,
    t_in: Int32,
    t_out: Int32,
    kw: Int32,
    stride: Int32,
    pad0: Int32,
    dil: Int32,
):
    """Pure-Mojo `max.gpu` 1D im2col kernel: packs `x[batch, cin, t_in]` into
    `col[group, batch * t_out, cin_g * kw]` with arbitrary stride, dilation, and group
    (including depthwise `group == cin`) for FP16/BF16/FP32 Conv1d GEMM (`#083`)."""
    var idx = Int(global_idx.x)
    var j_g = Int(cin_g) * Int(kw)
    var m_total = Int(batch) * Int(t_out)
    var per_grp = m_total * j_g
    var total = Int(group) * per_grp
    if idx >= total:
        return
    var g = idx // per_grp
    var rem = idx - g * per_grp
    var bt = rem // j_g
    var ck = rem - bt * j_g
    var b = bt // Int(t_out)
    var t = bt - b * Int(t_out)
    var ci_local = ck // Int(kw)
    var q = ck - ci_local * Int(kw)
    var ci = g * Int(cin_g) + ci_local
    var src = t * Int(stride) + q * Int(dil) - Int(pad0)
    if src >= 0 and src < Int(t_in):
        col.unsafe_offset(idx).unsafe_store(
            x.unsafe_offset((b * Int(cin) + ci) * Int(t_in) + src).unsafe_load()
        )
    else:
        col.unsafe_offset(idx).unsafe_store(Scalar[ELEM_DTYPE](0))


def _conv1d_transpose_gpu_kernel[
    ELEM_DTYPE: DType,
](
    tmp: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    dst: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    batch: Int32,
    cout: Int32,
    cout_g: Int32,
    t_out: Int32,
):
    """Pure-Mojo `max.gpu` Conv1d epilogue transpose:
    `[group, batch * t_out, cout_g]` -> `[batch, cout, t_out]` (`#083`)."""
    var idx = Int(global_idx.x)
    var total = Int(batch) * Int(cout) * Int(t_out)
    if idx >= total:
        return
    var t = idx % Int(t_out)
    var bco = idx // Int(t_out)
    var b = bco // Int(cout)
    var co = bco - b * Int(cout)
    var g = co // Int(cout_g)
    var co_local = co - g * Int(cout_g)
    var m_total = Int(batch) * Int(t_out)
    var src_idx = (g * m_total + (b * Int(t_out) + t)) * Int(cout_g) + co_local
    dst.unsafe_offset(idx).unsafe_store(tmp.unsafe_offset(src_idx).unsafe_load())


def _conv2d_im2col_gpu_kernel[
    ELEM_DTYPE: DType,
](
    x: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    col: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    batch: Int32,
    cin: Int32,
    cin_g: Int32,
    group: Int32,
    h_in: Int32,
    w_in: Int32,
    h_out: Int32,
    w_out: Int32,
    kh: Int32,
    kw: Int32,
    sh: Int32,
    sw: Int32,
    pt: Int32,
    pl: Int32,
    dh: Int32,
    dw: Int32,
):
    """Pure-Mojo `max.gpu` 2D im2col kernel: packs `x[batch, cin, h_in, w_in]` into
    `col[group, batch * h_out * w_out, cin_g * kh * kw]` with arbitrary kernel, stride,
    padding, dilation, and group (including depthwise `group == cin`) (`#083`)."""
    var idx = Int(global_idx.x)
    var khw = Int(kh) * Int(kw)
    var j_g = Int(cin_g) * khw
    var hw_out = Int(h_out) * Int(w_out)
    var m_total = Int(batch) * hw_out
    var per_grp = m_total * j_g
    var total = Int(group) * per_grp
    if idx >= total:
        return
    var g = idx // per_grp
    var rem = idx - g * per_grp
    var m = rem // j_g
    var ck = rem - m * j_g
    var b = m // hw_out
    var hw = m - b * hw_out
    var oy = hw // Int(w_out)
    var ox = hw - oy * Int(w_out)
    var ci_local = ck // khw
    var k_rem = ck - ci_local * khw
    var ky = k_rem // Int(kw)
    var kx = k_rem - ky * Int(kw)
    var ci = g * Int(cin_g) + ci_local
    var iy = oy * Int(sh) + ky * Int(dh) - Int(pt)
    var ix = ox * Int(sw) + kx * Int(dw) - Int(pl)
    if iy >= 0 and iy < Int(h_in) and ix >= 0 and ix < Int(w_in):
        col.unsafe_offset(idx).unsafe_store(
            x.unsafe_offset(((b * Int(cin) + ci) * Int(h_in) + iy) * Int(w_in) + ix).unsafe_load()
        )
    else:
        col.unsafe_offset(idx).unsafe_store(Scalar[ELEM_DTYPE](0))


def _conv2d_transpose_gpu_kernel[
    ELEM_DTYPE: DType,
](
    tmp: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    dst: Pointer[Scalar[ELEM_DTYPE], MutAnyOrigin],
    batch: Int32,
    cout: Int32,
    cout_g: Int32,
    h_out: Int32,
    w_out: Int32,
):
    """Pure-Mojo `max.gpu` Conv2d epilogue transpose:
    `[group, batch * h_out * w_out, cout_g]` -> `[batch, cout, h_out, w_out]` (`#083`)."""
    var idx = Int(global_idx.x)
    var hw_out = Int(h_out) * Int(w_out)
    var total = Int(batch) * Int(cout) * hw_out
    if idx >= total:
        return
    var hw = idx % hw_out
    var bco = idx // hw_out
    var b = bco // Int(cout)
    var co = bco - b * Int(cout)
    var g = co // Int(cout_g)
    var co_local = co - g * Int(cout_g)
    var m_total = Int(batch) * hw_out
    var src_idx = (g * m_total + (b * hw_out + hw)) * Int(cout_g) + co_local
    dst.unsafe_offset(idx).unsafe_store(tmp.unsafe_offset(src_idx).unsafe_load())


comptime _QTILE: Int = 16


def _matmul_nbits_i4_tiled_kernel(
    a: FP,
    bp: Pointer[UInt8, MutAnyOrigin],
    scales: FP,
    zp: Pointer[UInt8, MutAnyOrigin],
    c: FP,
    m: Int32,
    kk: Int32,
    n_out: Int32,
    block_size: Int32,
    n_blocks: Int32,
    blob_bytes: Int32,
    has_zp: Int32,
    tiles_n: Int32,
):
    """Shared-memory 16x16 tiled GPU INT4 block-quantized MatMulNBits kernel (`#082`).
    Cooperatively stages A[16,16] and dequantized B_i4[16,16] tiles in shared memory,
    cutting global VRAM reads and nibble dequantization by 16x."""
    var As = stack_allocation[_QTILE * _QTILE, Float32, address_space=AddressSpace.SHARED]()
    var Bs = stack_allocation[_QTILE * _QTILE, Float32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var tx = tid & 15
    var ty = tid >> 4
    var bid = Int(block_idx.x)
    var tn = Int(tiles_n)
    var bm = (bid // tn) * _QTILE
    var bn = (bid % tn) * _QTILE
    var row = bm + ty
    var col = bn + tx
    var M = Int(m)
    var K = Int(kk)
    var N = Int(n_out)
    var bs = Int(block_size)
    var nb = Int(n_blocks)
    var bb = Int(blob_bytes)
    var acc = Float32(0.0)
    var k0 = 0
    while k0 < K:
        var ak = k0 + tx
        var av = Float32(0.0)
        if row < M and ak < K:
            av = a.unsafe_offset(row * K + ak).unsafe_load()
        As.unsafe_offset(ty * _QTILE + tx).unsafe_store(av)

        var bk = k0 + ty
        var bv = Float32(0.0)
        if col < N and bk < K:
            var bi = bk // bs
            var lk = bk - bi * bs
            var sc_idx = col * nb + bi
            var sc_v = scales.unsafe_offset(sc_idx).unsafe_load()
            var zp_v = Float32(8.0)
            if has_zp != 0:
                var zb = Int(zp.unsafe_offset(sc_idx >> 1).unsafe_load())
                zp_v = Float32((zb & 0xF) if (sc_idx & 1) == 0 else ((zb >> 4) & 0xF))
            var bval = Int(bp.unsafe_offset(sc_idx * bb + (lk >> 1)).unsafe_load())
            var qv = Float32((bval & 0xF) if (lk & 1) == 0 else ((bval >> 4) & 0xF))
            bv = (qv - zp_v) * sc_v
        Bs.unsafe_offset(ty * _QTILE + tx).unsafe_store(bv)

        barrier()
        comptime for i in range(_QTILE):
            acc += As.unsafe_offset(ty * _QTILE + i).unsafe_load() * Bs.unsafe_offset(i * _QTILE + tx).unsafe_load()
        barrier()
        k0 += _QTILE
    if row < M and col < N:
        c.unsafe_offset(row * N + col).unsafe_store(acc)


def _matmul_qlinear_i8_tiled_kernel(
    a: Pointer[UInt8, MutAnyOrigin],
    b: Pointer[UInt8, MutAnyOrigin],
    y: Pointer[UInt8, MutAnyOrigin],
    m: Int32,
    kk: Int32,
    n: Int32,
    asc: Float32,
    azp: Int32,
    bsc: Float32,
    bzp: Int32,
    inv_ysc: Float32,
    yzp: Int32,
    a_signed: Int32,
    b_signed: Int32,
    y_signed: Int32,
    tiles_n: Int32,
):
    """Shared-memory 16x16 tiled GPU INT8/UINT8 QLinearMatMul kernel (`#082`).
    Cooperatively stages zero-point-shifted Int32 A[16,16] and B[16,16] tiles in shared memory."""
    var As = stack_allocation[_QTILE * _QTILE, Int32, address_space=AddressSpace.SHARED]()
    var Bs = stack_allocation[_QTILE * _QTILE, Int32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var tx = tid & 15
    var ty = tid >> 4
    var bid = Int(block_idx.x)
    var tn = Int(tiles_n)
    var bm = (bid // tn) * _QTILE
    var bn = (bid % tn) * _QTILE
    var row = bm + ty
    var col = bn + tx
    var M = Int(m)
    var K = Int(kk)
    var N = Int(n)
    var acc_i = Int32(0)
    var k0 = 0
    while k0 < K:
        var ak = k0 + tx
        var av_s = Int32(0)
        if row < M and ak < K:
            var av_u = Int32(Int(a.unsafe_offset(row * K + ak).unsafe_load()))
            var av = (av_u - Int32(256)) if (a_signed != 0 and av_u >= Int32(128)) else av_u
            av_s = av - azp
        As.unsafe_offset(ty * _QTILE + tx).unsafe_store(av_s)

        var bk = k0 + ty
        var bv_s = Int32(0)
        if col < N and bk < K:
            var bv_u = Int32(Int(b.unsafe_offset(bk * N + col).unsafe_load()))
            var bv = (bv_u - Int32(256)) if (b_signed != 0 and bv_u >= Int32(128)) else bv_u
            bv_s = bv - bzp
        Bs.unsafe_offset(ty * _QTILE + tx).unsafe_store(bv_s)

        barrier()
        comptime for i in range(_QTILE):
            acc_i += As.unsafe_offset(ty * _QTILE + i).unsafe_load() * Bs.unsafe_offset(i * _QTILE + tx).unsafe_load()
        barrier()
        k0 += _QTILE
    if row < M and col < N:
        var qf = Float32(acc_i) * (asc * bsc * inv_ysc) + Float32(yzp)
        var qi = Int32(qf + Float32(0.5)) if qf >= Float32(0.0) else Int32(qf - Float32(0.5))
        if y_signed != 0:
            qi = max(Int32(-128), min(Int32(127), qi))
        else:
            qi = max(Int32(0), min(Int32(255), qi))
        y.unsafe_offset(row * N + col).unsafe_store(UInt8(Int(qi) & 0xFF))


@fieldwise_init
struct _MatMulNBitsCtx(Copyable, Movable):
    var x_addr: Int
    var x_t_addr: Int
    var bp_addr: Int
    var bp_len: Int
    var bsc_addr: Int
    var bsc_len: Int
    var zp_addr: Int
    var zp_len: Int
    var zp_t_addr: Int
    var has_zp: Bool
    var dst_addr: Int
    var m: Int
    var kk: Int
    var n_out: Int
    var bits: Int
    var block_size: Int
    var n_blocks: Int
    var blob_bytes: Int
    var rows_per_job: Int


def _matmul_nbits_worker(ctx_addr: Int, job_id: Int):
    """JobPool-parallel SIMD8 INT4/INT8 block-quantized MatMulNBits row worker (`#082`)."""
    var ctx = Pointer[_MatMulNBitsCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var r0 = job_id * ctx[].rows_per_job
    var r1 = min(ctx[].m, r0 + ctx[].rows_per_job)
    if r0 >= r1:
        return
    var kk = ctx[].kk
    var n_out = ctx[].n_out
    var bits = ctx[].bits
    var block_size = ctx[].block_size
    var n_blocks = ctx[].n_blocks
    var blob_bytes = ctx[].blob_bytes
    var bp_addr = ctx[].bp_addr
    var bp_len = ctx[].bp_len
    var x_addr = ctx[].x_addr
    var xp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=x_addr)
    var x_ref = Pointer[Tensor, ImmutAnyOrigin](unsafe_from_address=ctx[].x_t_addr)
    var bpp = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=bp_addr)
    var bscp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx[].bsc_addr)
    var bsc_len = ctx[].bsc_len
    var dstp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].dst_addr)
    var zp_addr = ctx[].zp_addr
    var zp_len = ctx[].zp_len
    var has_zp = ctx[].has_zp
    for r in range(r0, r1):
        var row_base = r * kk
        for col in range(n_out):
            var acc_v = SIMD[DType.float32, 8](0.0)
            var acc = Float32(0.0)
            for bi in range(n_blocks):
                var sc_idx = col * n_blocks + bi
                var sc_v = bscp.unsafe_offset(sc_idx).unsafe_load() if (ctx[].bsc_addr != 0 and sc_idx < bsc_len) else Float32(1.0)
                var zp_v = Float32(8.0) if bits == 4 else Float32(128.0)
                if has_zp:
                    if bits == 4:
                        var zbyte_i = sc_idx // 2
                        var zb = Int(Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=zp_addr).unsafe_offset(zbyte_i).unsafe_load()) if (zp_addr != 0 and zbyte_i < zp_len) else 0x88
                        zp_v = Float32((zb & 0xF) if (sc_idx & 1) == 0 else ((zb >> 4) & 0xF))
                    elif ctx[].zp_t_addr != 0:
                        ref zt = Pointer[Tensor, ImmutAnyOrigin](unsafe_from_address=ctx[].zp_t_addr)[unsafe_offset=0]
                        if sc_idx < zt.numel():
                            zp_v = Float32(zt.int_at(sc_idx))
                var b_base = (col * n_blocks + bi) * blob_bytes
                var k_start = bi * block_size
                var k_end = min(kk, k_start + block_size)
                var ki = k_start
                if bits == 4 and bp_addr != 0 and x_addr != 0:
                    var zp_vec = SIMD[DType.float32, 8](zp_v)
                    var sc_vec = SIMD[DType.float32, 8](sc_v)
                    while ki + 8 <= k_end and (b_base + ((ki - k_start) >> 1) + 4) <= bp_len:
                        var bo = b_base + ((ki - k_start) >> 1)
                        var b0 = Int(bpp.unsafe_offset(bo + 0).unsafe_load())
                        var b1 = Int(bpp.unsafe_offset(bo + 1).unsafe_load())
                        var b2 = Int(bpp.unsafe_offset(bo + 2).unsafe_load())
                        var b3 = Int(bpp.unsafe_offset(bo + 3).unsafe_load())
                        var qv = SIMD[DType.float32, 8](
                            Float32(b0 & 0xF), Float32((b0 >> 4) & 0xF),
                            Float32(b1 & 0xF), Float32((b1 >> 4) & 0xF),
                            Float32(b2 & 0xF), Float32((b2 >> 4) & 0xF),
                            Float32(b3 & 0xF), Float32((b3 >> 4) & 0xF),
                        )
                        var xv = xp.unsafe_offset(row_base + ki).unsafe_load[width=8, alignment=1]()
                        acc_v = xv.fma((qv - zp_vec) * sc_vec, acc_v)
                        ki += 8
                elif bits == 8 and bp_addr != 0 and x_addr != 0:
                    var zp_vec = SIMD[DType.float32, 8](zp_v)
                    var sc_vec = SIMD[DType.float32, 8](sc_v)
                    while ki + 8 <= k_end and (b_base + (ki - k_start) + 8) <= bp_len:
                        var bo = b_base + (ki - k_start)
                        var qv = bpp.unsafe_offset(bo).unsafe_load[width=8, alignment=1]().cast[DType.float32]()
                        var xv = xp.unsafe_offset(row_base + ki).unsafe_load[width=8, alignment=1]()
                        acc_v = xv.fma((qv - zp_vec) * sc_vec, acc_v)
                        ki += 8
                while ki < k_end:
                    var local_k = ki - k_start
                    var qv_s: Float32
                    if bits == 4:
                        var byte_idx = b_base + (local_k >> 1)
                        var bval = Int(bpp.unsafe_offset(byte_idx).unsafe_load()) if (bp_addr != 0 and byte_idx < bp_len) else 0
                        qv_s = Float32((bval & 0xF) if (local_k & 1) == 0 else ((bval >> 4) & 0xF))
                    else:
                        var byte_idx = b_base + local_k
                        var bval = Int(bpp.unsafe_offset(byte_idx).unsafe_load()) if (bp_addr != 0 and byte_idx < bp_len) else 0
                        qv_s = Float32(bval)
                    var xv_s = xp.unsafe_offset(row_base + ki).unsafe_load() if x_addr != 0 else x_ref[].fget(row_base + ki)
                    acc += xv_s * ((qv_s - zp_v) * sc_v)
                    ki += 1
            dstp.unsafe_offset(r * n_out + col).unsafe_store(acc + acc_v.reduce_add())


@fieldwise_init
struct _QLinearMatMulCtx(Copyable, Movable):
    var a_addr: Int
    var bt_addr: Int
    var out_addr: Int
    var m: Int
    var kk: Int
    var n: Int
    var comb_scale: Float32
    var yzp: Int
    var is_signed: Bool
    var rows_per_job: Int


def _qlinear_matmul_worker(ctx_addr: Int, job_id: Int):
    """JobPool-parallel SIMD8 QLinearMatMul row worker (`#082`)."""
    var ctx = Pointer[_QLinearMatMulCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var r0 = job_id * ctx[].rows_per_job
    var r1 = min(ctx[].m, r0 + ctx[].rows_per_job)
    if r0 >= r1:
        return
    var kk = ctx[].kk
    var n = ctx[].n
    var comb_scale = ctx[].comb_scale
    var yzp = ctx[].yzp
    var is_signed = ctx[].is_signed
    var ap = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx[].a_addr)
    var bp_f = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx[].bt_addr)
    var outp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=ctx[].out_addr)
    for r in range(r0, r1):
        var ar = r * kk
        for c in range(n):
            var br = c * kk
            var acc_v = SIMD[DType.float32, 8](0.0)
            var q = 0
            while q + 8 <= kk:
                acc_v = ap.unsafe_offset(ar + q).unsafe_load[width=8, alignment=1]().fma(
                    bp_f.unsafe_offset(br + q).unsafe_load[width=8, alignment=1](), acc_v
                )
                q += 8
            var acc = acc_v.reduce_add()
            while q < kk:
                acc += ap.unsafe_offset(ar + q).unsafe_load() * bp_f.unsafe_offset(br + q).unsafe_load()
                q += 1
            var qf = acc * comb_scale + Float32(yzp)
            var qi = Int(qf + Float32(0.5)) if qf >= Float32(0.0) else Int(qf - Float32(0.5))
            if is_signed:
                qi = max(-128, min(127, qi))
            else:
                qi = max(0, min(255, qi))
            outp.unsafe_offset(r * n + c).unsafe_store(UInt8(qi & 0xFF))


@fieldwise_init
struct _MatMulIntegerCtx(Copyable, Movable):
    var a_addr: Int
    var bt_addr: Int
    var dst_addr: Int
    var m: Int
    var kk: Int
    var n: Int
    var rows_per_job: Int


def _matmul_integer_worker(ctx_addr: Int, job_id: Int):
    """JobPool-parallel SIMD8 INT32 MatMulInteger row worker (`#082`)."""
    var ctx = Pointer[_MatMulIntegerCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var r0 = job_id * ctx[].rows_per_job
    var r1 = min(ctx[].m, r0 + ctx[].rows_per_job)
    if r0 >= r1:
        return
    var kk = ctx[].kk
    var n = ctx[].n
    var ap = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=ctx[].a_addr)
    var bp_i = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=ctx[].bt_addr)
    var dstp = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx[].dst_addr)
    for r in range(r0, r1):
        var ar = r * kk
        for c in range(n):
            var br = c * kk
            var acc_v = SIMD[DType.int32, 8](0)
            var q = 0
            while q + 8 <= kk:
                acc_v += ap.unsafe_offset(ar + q).unsafe_load[width=8, alignment=1]() * bp_i.unsafe_offset(br + q).unsafe_load[width=8, alignment=1]()
                q += 8
            var acc = Int(acc_v.reduce_add())
            while q < kk:
                acc += Int(ap.unsafe_offset(ar + q).unsafe_load()) * Int(bp_i.unsafe_offset(br + q).unsafe_load())
                q += 1
            dstp.unsafe_offset(r * n + c).unsafe_store(acc)


def dequantize_matmul_parallel(
    mut pool: JobPool,
    a: Tensor,
    b: Tensor,
    trans_b: Bool = False,
) raises -> Tensor:
    """JobPool-parallel on-the-fly dequantizing 2D matmul for compact F16/BF16/INT8/UINT8 tensors."""
    if a.rank() != 2 or b.rank() != 2:
        raise Error("dequantize_matmul_parallel: expected 2D tensors")
    var m = a.shape[0]
    var k = a.shape[1]
    var kb = b.shape[1] if trans_b else b.shape[0]
    var n = b.shape[0] if trans_b else b.shape[1]
    if k != kb:
        raise Error("dequantize_matmul_parallel: inner dimension mismatch")
    var a_addr = a.raw_ptr()
    var b_addr = b.raw_ptr()
    if m * k * n < (1 << 14) or m < 2 or not pool.ready() or a_addr == 0 or b_addr == 0:
        return dequantize_matmul_cpu(a, b, trans_b)
    var out = Tensor.zeros([m, n])
    var n_jobs = min(m, max(2, default_worker_count() * 2))
    var rows_per_job = (m + n_jobs - 1) // n_jobs
    var total_jobs = (m + rows_per_job - 1) // rows_per_job
    var ctx = _DequantMatCtx(
        a_addr, a.dtype, a.scale, a.zero_point,
        b_addr, b.dtype, b.scale, b.zero_point,
        out.fptr(), m, k, n, trans_b, rows_per_job,
    )
    run_parallel_ctx(pool, total_jobs, ctx, _dequant_mat_worker)
    _ = a.raw_ptr() + b.raw_ptr() + out.fptr()
    return out^


comptime OP_CONSTANT: Int = 0
comptime OP_SHAPE: Int = 1
comptime OP_UNSQUEEZE: Int = 2
comptime OP_SQUEEZE: Int = 3
comptime OP_RESHAPE: Int = 4
comptime OP_FLATTEN: Int = 5
comptime OP_CONCAT: Int = 6
comptime OP_GATHER: Int = 7
comptime OP_GATHER_ELEMENTS: Int = 8
comptime OP_SCATTER_ELEMENTS: Int = 9
comptime OP_SCATTER_ND: Int = 10
comptime OP_TRANSPOSE: Int = 11
comptime OP_SLICE: Int = 12
comptime OP_CAST: Int = 13
comptime OP_CONSTANT_OF_SHAPE: Int = 14
comptime OP_WHERE: Int = 15
comptime OP_EXPAND: Int = 16
comptime OP_TILE: Int = 17
comptime OP_RANGE: Int = 18
comptime OP_MATMUL: Int = 19
comptime OP_GEMM: Int = 20
comptime OP_CONV: Int = 21
comptime OP_LAYER_NORM: Int = 22
comptime OP_SOFTMAX: Int = 23
comptime OP_REDUCE_L2: Int = 24
comptime OP_REDUCE_SUM: Int = 25
comptime OP_ARGMAX: Int = 26
comptime OP_TOPK: Int = 27
comptime OP_CUMSUM: Int = 28
comptime OP_ONEHOT: Int = 29
comptime OP_RESIZE: Int = 30
comptime OP_CLIP: Int = 31
comptime OP_SPLIT: Int = 32
comptime OP_IDENTITY: Int = 33
comptime OP_EINSUM: Int = 34
comptime OP_BATCH_NORM: Int = 35
comptime OP_QUANTIZE_LINEAR: Int = 36
comptime OP_DEQUANTIZE_LINEAR: Int = 37
comptime OP_QLINEAR_MATMUL: Int = 38
comptime OP_MATMUL_INTEGER: Int = 39
comptime OP_MATMUL_NBITS: Int = 40
comptime OP_REDUCE_MEAN: Int = 60
comptime OP_LSTM: Int = 61
comptime OP_CONV_TRANSPOSE: Int = 62
comptime OP_PAD: Int = 63
comptime OP_ROUND: Int = 64
comptime OP_GREATER_EQ: Int = 65
comptime OP_LESS_EQ: Int = 66
comptime OP_STFT: Int = 67
comptime OP_NONZERO: Int = 68
comptime OP_GATHER_ND: Int = 69
comptime OP_REDUCE_MIN: Int = 70
comptime OP_INSTANCE_NORM: Int = 80
comptime OP_REDUCE_MAX: Int = 81
comptime OP_GRU: Int = 82
comptime OP_SOFTPLUS: Int = 83
comptime OP_CEIL: Int = 84
comptime OP_MAX_POOL: Int = 85
comptime OP_AVERAGE_POOL: Int = 86
comptime OP_GLOBAL_AVERAGE_POOL: Int = 87
comptime OP_GROUP_NORM: Int = 88
comptime OP_RMS_NORM: Int = 89
comptime OP_CONV2D: Int = 90
comptime OP_PAR_LEAKY: Int = 91
comptime OP_PAR_CLIP: Int = 92
comptime OP_RESIZE2D: Int = 93
comptime OP_PAD2D: Int = 94
comptime OP_MULTI_HEAD_ATTENTION: Int = 95
comptime OP_ROTARY_EMBEDDING: Int = 96
comptime OP_UNARY: Int = 100   # + U_* code
comptime OP_BINARY: Int = 200  # + B_* code
comptime MAX_TENSOR_BYTES: Int = 1 << 34  # 16 GiB overflow ceiling for tensor byte-size math


def op_code(name: String) -> Int:
    """The interpreter's code for an ONNX op type, or -1 when it is not supported."""
    if name == "Split": return OP_SPLIT
    if name == "Identity": return OP_IDENTITY
    if name == "Einsum": return OP_EINSUM
    if name == "BatchNormalization": return OP_BATCH_NORM
    if name == "QuantizeLinear": return OP_QUANTIZE_LINEAR
    if name == "DequantizeLinear": return OP_DEQUANTIZE_LINEAR
    if name == "QLinearMatMul": return OP_QLINEAR_MATMUL
    if name == "MatMulInteger": return OP_MATMUL_INTEGER
    if name == "MatMulNBits": return OP_MATMUL_NBITS
    if name == "ReduceMean": return OP_REDUCE_MEAN
    if name == "LSTM": return OP_LSTM
    if name == "ConvTranspose": return OP_CONV_TRANSPOSE
    if name == "Pad": return OP_PAD
    if name == "Round": return OP_ROUND
    if name == "GreaterOrEqual": return OP_GREATER_EQ
    if name == "LessOrEqual": return OP_LESS_EQ
    if name == "STFT": return OP_STFT
    if name == "NonZero": return OP_NONZERO
    if name == "InstanceNormalization": return OP_INSTANCE_NORM
    if name == "ReduceMax": return OP_REDUCE_MAX
    if name == "GRU": return OP_GRU
    if name == "Softplus": return OP_SOFTPLUS
    if name == "Ceil": return OP_CEIL
    if name == "MaxPool": return OP_MAX_POOL
    if name == "AveragePool": return OP_AVERAGE_POOL
    if name == "GlobalAveragePool": return OP_GLOBAL_AVERAGE_POOL
    if name == "GroupNormalization": return OP_GROUP_NORM
    if name == "RMSNormalization" or name == "SimplifiedLayerNormalization": return OP_RMS_NORM
    if name == "MultiHeadAttention" or name == "Attention": return OP_MULTI_HEAD_ATTENTION
    if name == "RotaryEmbedding" or name == "RoPE": return OP_ROTARY_EMBEDDING
    if name == "GatherND": return OP_GATHER_ND
    if name == "ReduceMin": return OP_REDUCE_MIN
    if name == "Erf": return OP_UNARY + U_ERF
    if name == "Exp": return OP_UNARY + U_EXP
    if name == "Tanh": return OP_UNARY + U_TANH
    if name == "Sigmoid": return OP_UNARY + U_SIGMOID
    if name == "Reciprocal": return OP_UNARY + U_RECIP
    if name == "Floor": return OP_UNARY + U_FLOOR
    if name == "Pow": return OP_BINARY + B_POW
    if name == "Min": return OP_BINARY + B_MIN
    if name == "Or": return OP_BINARY + B_OR
    if name == "Constant": return OP_CONSTANT
    if name == "Shape": return OP_SHAPE
    if name == "Unsqueeze": return OP_UNSQUEEZE
    if name == "Squeeze": return OP_SQUEEZE
    if name == "Reshape": return OP_RESHAPE
    if name == "Flatten": return OP_FLATTEN
    if name == "Concat": return OP_CONCAT
    if name == "Gather": return OP_GATHER
    if name == "GatherElements": return OP_GATHER_ELEMENTS
    if name == "ScatterElements": return OP_SCATTER_ELEMENTS
    if name == "ScatterND": return OP_SCATTER_ND
    if name == "Transpose": return OP_TRANSPOSE
    if name == "Slice": return OP_SLICE
    if name == "Cast": return OP_CAST
    if name == "ConstantOfShape": return OP_CONSTANT_OF_SHAPE
    if name == "Where": return OP_WHERE
    if name == "Expand": return OP_EXPAND
    if name == "Tile": return OP_TILE
    if name == "Range": return OP_RANGE
    if name == "MatMul": return OP_MATMUL
    if name == "Gemm": return OP_GEMM
    if name == "Conv": return OP_CONV
    if name == "LayerNormalization": return OP_LAYER_NORM
    if name == "Softmax": return OP_SOFTMAX
    if name == "ReduceL2": return OP_REDUCE_L2
    if name == "ReduceSum": return OP_REDUCE_SUM
    if name == "ArgMax": return OP_ARGMAX
    if name == "TopK": return OP_TOPK
    if name == "CumSum": return OP_CUMSUM
    if name == "OneHot": return OP_ONEHOT
    if name == "Resize": return OP_RESIZE
    if name == "Clip": return OP_CLIP
    if name == "Sqrt": return OP_UNARY + U_SQRT
    if name == "Relu": return OP_UNARY + U_RELU
    if name == "Atan": return OP_UNARY + U_ATAN
    if name == "Cos": return OP_UNARY + U_COS
    if name == "Sin": return OP_UNARY + U_SIN
    if name == "Abs": return OP_UNARY + U_ABS
    if name == "Neg": return OP_UNARY + U_NEG
    if name == "Not": return OP_UNARY + U_NOT
    if name == "LeakyRelu": return OP_UNARY + U_LEAKY
    if name == "Add": return OP_BINARY + B_ADD
    if name == "Sub": return OP_BINARY + B_SUB
    if name == "Mul": return OP_BINARY + B_MUL
    if name == "Div": return OP_BINARY + B_DIV
    if name == "Mod": return OP_BINARY + B_MOD
    if name == "Max": return OP_BINARY + B_MAX
    if name == "Equal": return OP_BINARY + B_EQ
    if name == "Less": return OP_BINARY + B_LT
    if name == "Greater": return OP_BINARY + B_GT
    if name == "And": return OP_BINARY + B_AND
    return -1


struct Attr(Copyable, Movable):
    var name: String
    var i: Int
    var f: Float32
    var s: String
    var ints: List[Int]
    var floats: List[Float32]
    var t: Tensor
    var has_t: Bool

    def __init__(out self):
        self.name = String()
        self.i = 0
        self.f = 0
        self.s = String()
        self.ints = List[Int]()
        self.floats = List[Float32]()
        self.t = Tensor()
        self.has_t = False


struct Node(Copyable, Movable):
    var op: Int
    var op_type: String
    var name: String
    var inputs: List[Int]
    var outputs: List[Int]
    var attrs: List[Attr]

    def __init__(out self):
        self.op = -1
        self.op_type = String()
        self.name = String()
        self.inputs = List[Int]()
        self.outputs = List[Int]()
        self.attrs = List[Attr]()

    def find(self, name: String) -> Int:
        for k in range(len(self.attrs)):
            if self.attrs[k].name == name:
                return k
        return -1

    def attr_i(self, name: String, default: Int) -> Int:
        var k = self.find(name)
        return self.attrs[k].i if k >= 0 else default

    def attr_f(self, name: String, default: Float32) -> Float32:
        var k = self.find(name)
        return self.attrs[k].f if k >= 0 else default

    def attr_ints(self, name: String) -> List[Int]:
        var k = self.find(name)
        return self.attrs[k].ints.copy() if k >= 0 else List[Int]()

    def attr_s(self, name: String) -> String:
        var k = self.find(name)
        return self.attrs[k].s if k >= 0 else String()


struct ExternalData(Movable):
    """The side files (`<model>.onnx.data`) of a graph saved with external tensor data, each
    memory-mapped once; tensors borrow their bytes from the mapping like raw_data."""
    var dir: String
    var names: List[String]
    var addrs: List[Int]
    var sizes: List[Int]

    def __init__(out self, dir: String):
        self.dir = dir
        self.names = List[String]()
        self.addrs = List[Int]()
        self.sizes = List[Int]()

    def __deinit__(deinit self):
        for k in range(len(self.addrs)):
            _ = external_call["munmap", Int32](self.addrs[k], Int64(self.sizes[k]))

    def span(mut self, location: String, offset: Int, length: Int) raises -> Int:
        """The address of `length` bytes at `offset` in the side file `location`."""
        if location.find("..") >= 0 or location.startswith("/"):
            raise Error("ONNX: external data must sit beside the model (" + location + ")")
        var f = -1
        for k in range(len(self.names)):
            if self.names[k] == location:
                f = k
        if f < 0:
            var cp = resolve_confined_path(self.dir, location, allow_hidden=True)
            var opened = open_beneath(cp, _O_RDONLY)
            var fd = opened[0]
            if opened[1] != SAFE_FS_OK or fd < 0:
                raise Error("ONNX: cannot open external data " + location)
            var size = _fstat_regular_size(fd)
            if size <= 0:
                close_fd(fd)
                raise Error("ONNX: empty or non-regular external data " + location)
            var addr = external_call["mmap", Int](Int(0), Int64(size), Int32(1), Int32(2), Int32(fd), Int64(0))
            close_fd(fd)
            if addr == 0 or addr == -1:
                raise Error("ONNX: cannot map " + location)
            self.names.append(location)
            self.addrs.append(addr)
            self.sizes.append(size)
            f = len(self.names) - 1
        if offset < 0 or length < 0 or length > self.sizes[f] or offset > self.sizes[f] - length:
            raise Error("ONNX: external data range outside " + location)
        return self.addrs[f] + offset


def _parse_tensor(mut r: PbReader) raises -> Tuple[String, Tensor]:
    """A TensorProto with inline data (attributes); see `_parse_tensor_ext`."""
    var none = ExternalData(String())
    return _parse_tensor_ext(r, none)


def _parse_tensor_ext(mut r: PbReader, mut ext: ExternalData) raises -> Tuple[String, Tensor]:
    """A TensorProto. Float raw data stays in the mapping (borrowed), as does external data (a side
    file named by `external_data`, mapped through `ext`); the rest is copied."""
    var name = String()
    var dims = List[Int]()
    var dtype = DT_F32
    var raw_start = -1
    var raw_end = -1
    var floats = List[Float32]()
    var ints = List[Int]()
    var external = False
    var location = String()
    var ext_offset = 0
    var ext_length = -1
    while r.more():
        r.key()
        if r.field == 1:
            r.append_ints(dims)
        elif r.field == 2:
            dtype = r.varint()
        elif r.field == 4:
            r.append_floats(floats)
        elif r.field == 5 or r.field == 7:
            r.append_ints(ints)
        elif r.field == 8:
            name = r.string()
        elif r.field == 9:
            var span = r.length_delimited()
            raw_start = span[0]
            raw_end = span[1]
        elif r.field == 13:
            # StringStringEntryProto {key = 1, value = 2}
            var er = r.sub()
            var key = String()
            var value = String()
            while er.more():
                er.key()
                if er.field == 1:
                    key = er.string()
                elif er.field == 2:
                    value = er.string()
                else:
                    er.skip()
            if key == "location":
                location = value
            elif key == "offset":
                ext_offset = atol(value)
            elif key == "length":
                ext_length = atol(value)
        elif r.field == 14:
            external = r.varint() == 1
        else:
            r.skip()
    var n = numel_of(dims)
    if n < 0:
        raise Error("ONNX: tensor shape overflow for " + name)
    var elem_width = dtype_bytes(dtype)
    if n > MAX_TENSOR_BYTES // elem_width:
        raise Error("ONNX: tensor byte size overflow for " + name)
    if external:
        if ext.dir.byte_length() == 0 or location.byte_length() == 0:
            raise Error("ONNX: external tensor data is not supported here (" + name + ")")
        var nbytes = n * elem_width
        if ext_length >= 0 and ext_length != nbytes:
            raise Error("ONNX: external size mismatch for " + name)
        raw_start = ext.span(location, ext_offset, nbytes)
        raw_end = raw_start + nbytes
    if dtype == DT_F32:
        if raw_start >= 0:
            var raw_bytes = raw_end - raw_start
            if raw_bytes // 4 != n or raw_bytes % 4 != 0:
                raise Error("ONNX: raw size mismatch for " + name)
            return (name, Tensor.borrowed(dims^, raw_start))
        if len(floats) < n:
            raise Error("ONNX: float data size mismatch for " + name)
        return (name, Tensor.floats(dims^, floats^))
    if dtype == DT_F16 or dtype == DT_BF16:
        if raw_start >= 0:
            var raw_bytes = raw_end - raw_start
            if raw_bytes // 2 != n or raw_bytes % 2 != 0:
                raise Error("ONNX: raw size mismatch for " + name)
            return (name, Tensor.borrowed_typed(dtype, dims^, raw_start))
        if len(ints) < n:
            raise Error("ONNX: half-float data size mismatch for " + name)
        var raw = List[UInt8](length=n * 2, fill=0)
        for k in range(n):
            var bits = UInt16(ints[k] & 0xFFFF)
            raw[k * 2] = UInt8(bits & UInt16(0xFF))
            raw[k * 2 + 1] = UInt8((bits >> 8) & UInt16(0xFF))
        if dtype == DT_F16:
            return (name, Tensor.f16(dims^, raw^))
        return (name, Tensor.bf16(dims^, raw^))
    if dtype == DT_I8 or dtype == DT_U8:
        if raw_start >= 0:
            var raw_bytes = raw_end - raw_start
            if raw_bytes != n:
                raise Error("ONNX: raw size mismatch for " + name)
            return (name, Tensor.borrowed_typed(dtype, dims^, raw_start))
        if len(ints) < n:
            raise Error("ONNX: int8/uint8 data size mismatch for " + name)
        var raw = List[UInt8](length=n, fill=0)
        for k in range(n):
            raw[k] = UInt8(ints[k] & 0xFF)
        if dtype == DT_I8:
            return (name, Tensor.int8(dims^, raw^))
        return (name, Tensor.uint8(dims^, raw^))
    if dtype != DT_I32 and dtype != DT_I64 and dtype != DT_BOOL:
        raise Error("ONNX: tensor " + name + " has unsupported type " + String(dtype))
    if raw_start >= 0:
        var width = 8 if dtype == DT_I64 else (4 if dtype == DT_I32 else 1)
        var raw_bytes = raw_end - raw_start
        if raw_bytes // width != n or raw_bytes % width != 0:
            raise Error("ONNX: raw size mismatch for " + name)
        ints = List[Int](length=n, fill=0)
        for k in range(n):
            var at = raw_start + k * width
            if width == 8:
                ints[k] = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=at).unsafe_load[alignment=1]())
            elif width == 4:
                ints[k] = Int(Pointer[Int32, MutAnyOrigin](unsafe_from_address=at).unsafe_load[alignment=1]())
            else:
                ints[k] = Int(Pointer[UInt8, MutAnyOrigin](unsafe_from_address=at).unsafe_load())
    elif len(ints) < n:
        raise Error("ONNX: int data size mismatch for " + name)
    return (name, Tensor.ints(dtype, dims^, ints^))


def _value_name(mut r: PbReader) raises -> String:
    """The name of a ValueInfoProto."""
    var name = String()
    while r.more():
        r.key()
        if r.field == 1:
            name = r.string()
        else:
            r.skip()
    return name


struct OnnxModel(Movable):
    var path: String
    var map_addr: Int
    var map_size: Int
    var nodes: List[Node]
    var names: List[String]
    var ids: Dict[String, Int]
    var values: List[Tensor]
    var static_value: List[Bool]
    var last_use: List[Int]
    var input_ids: List[Int]
    var output_ids: List[Int]
    var pool: JobPool
    var trace_path: String
    var gpu: Optional[GpuMatmul]
    var profile: Dict[String, Int]
    var profiling: Bool
    var fuse: List[Int]          # 0 normal, 1 skipped (part of a fused chain), 2 fused attention,
                                 # 3 gather-matmul (GPU), 4 skipped on the GPU only (gather / reshape feeding 3)
    var fuse_q: List[Int]
    var fuse_k: List[Int]
    var fuse_scale: List[Float32]
    var fuse_w: List[Int]        # gather-matmul GPU weight-cache key
    # GPU residency: with a GPU, products / attention / element-wise / LayerNorm results stay in
    # pooled device buffers (`dslot`); the host copy is filled only when a CPU op reads it.
    var keep_on_gpu: Bool
    var use_tensor_cores: Bool
    # Models with precision-sensitive outputs can prohibit narrowing F32
    # MatMul/Gemm operands on GPU. Native half inputs are unaffected.
    var allow_f32_matmul_downcast: Bool
    var resident: Bool
    var dslot: List[Int]
    var dslot_dtype: List[Int]
    var host_ok: List[Bool]
    var pend_slot: List[Int]
    var pend_dtype: List[Int]
    var pend_host: List[Bool]
    var split_outs: List[Tensor]
    var ext: ExternalData        # mapped `.onnx.data` side files (graphs saved with external data)
    # Cached VRAM byte-slots for static quantized INT4/INT8 weights (`#082`)
    var q_weight_slots: Dict[Int, Int]
    var q_weight_uploads: Int
    var q_gpu_dispatches: Int
    # Telemetry counters for GPU-native Conv1d/Conv2d im2col + transpose dispatches (`#083`)
    var gpu_conv1d_im2col_dispatches: Int
    var gpu_conv2d_im2col_dispatches: Int

    def __init__(out self):
        self.path = String()
        self.map_addr = 0
        self.map_size = 0
        self.nodes = List[Node]()
        self.names = List[String]()
        self.ids = Dict[String, Int]()
        self.values = List[Tensor]()
        self.static_value = List[Bool]()
        self.last_use = List[Int]()
        self.input_ids = List[Int]()
        self.output_ids = List[Int]()
        self.pool = JobPool()
        self.trace_path = String()
        self.gpu = None
        self.profile = Dict[String, Int]()
        self.profiling = False
        self.fuse = List[Int]()
        self.fuse_q = List[Int]()
        self.fuse_k = List[Int]()
        self.fuse_scale = List[Float32]()
        self.fuse_w = List[Int]()
        self.keep_on_gpu = True
        self.use_tensor_cores = False
        self.allow_f32_matmul_downcast = True
        self.resident = False
        self.dslot = List[Int]()
        self.dslot_dtype = List[Int]()
        self.host_ok = List[Bool]()
        self.pend_slot = List[Int]()
        self.pend_dtype = List[Int]()
        self.pend_host = List[Bool]()
        self.split_outs = List[Tensor]()
        self.ext = ExternalData(String())
        self.q_weight_slots = Dict[Int, Int]()
        self.q_weight_uploads = 0
        self.q_gpu_dispatches = 0
        self.gpu_conv1d_im2col_dispatches = 0
        self.gpu_conv2d_im2col_dispatches = 0

    def __deinit__(deinit self):
        if self.map_addr != 0:
            _ = external_call["munmap", Int32](self.map_addr, Int64(self.map_size))
        self.pool.stop()

    def _id(mut self, name: String) -> Int:
        if name.byte_length() == 0:
            return -1
        var found = self.ids.get(name)
        if found:
            return found.value()
        var k = len(self.names)
        self.ids[name] = k
        self.names.append(name)
        self.values.append(Tensor())
        self.static_value.append(False)
        self.last_use.append(-1)
        return k

    @staticmethod
    def load(path: String, workers: Int = -1) raises -> OnnxModel:
        var m = OnnxModel()
        m.path = path
        var slash = path.rfind("/")
        m.ext = ExternalData(String(path[byte=0:slash + 1]) if slash >= 0 else String("./"))
        var fd = open_read(path)
        if fd < 0:
            raise Error("ONNX: cannot open " + path)
        var size = _fstat_regular_size(fd)
        if size <= 0:
            close_fd(fd)
            raise Error("ONNX: empty or non-regular model " + path)
        # PROT_READ = 1, MAP_PRIVATE = 2
        var addr = external_call["mmap", Int](Int(0), Int64(size), Int32(1), Int32(2), Int32(fd), Int64(0))
        close_fd(fd)
        if addr == 0 or addr == -1:
            raise Error("ONNX: cannot map " + path)
        m.map_addr = addr
        m.map_size = size
        var top = PbReader(addr, addr + size)
        var graph_found = False
        while top.more():
            top.key()
            if top.field == 7 and top.wire == WIRE_LEN:
                var g = top.sub()
                m._parse_graph(g)
                graph_found = True
            else:
                top.skip()
        if not graph_found:
            raise Error("ONNX: no graph in " + path)
        m._axes_attr_to_input()
        for k in range(len(m.nodes)):
            for v in m.nodes[k].inputs:
                if v >= 0:
                    m.last_use[v] = k
        for v in m.output_ids:
            if v < 0 or v >= len(m.last_use):
                raise Error("ONNX: invalid graph output id")
            m.last_use[v] = len(m.nodes)
        m._plan_fusions()
        _ = m.pool.start(default_worker_count() if workers < 0 else workers)
        return m^

    def _gpu_attention(mut self, k: Int) raises -> Tensor:
        """Runs a fused attention chain on the GPU (head dim <= 64); empty tensor on fallback."""
        var qi = self.fuse_q[k]
        var ki = self.fuse_k[k]
        var vi = self.nodes[k].inputs[1]
        if qi < 0 or ki < 0 or vi < 0:
            return Tensor()
        ref q = self.values[qi]
        ref kk = self.values[ki]
        ref v = self.values[vi]
        var r = q.rank()
        if r < 3 or kk.rank() != r or v.rank() != r or not q.is_float() or not kk.is_float() or not v.is_float():
            return Tensor()
        var D = q.shape[r - 1]
        var H = q.shape[r - 2]
        var L = q.shape[r - 3]
        var S = kk.shape[r - 3]
        if kk.shape[r - 1] != D or kk.shape[r - 2] != H or v.shape[r - 1] != D or v.shape[r - 2] != H or v.shape[r - 3] != S:
            return Tensor()
        var X = 1
        for d in range(r - 3):
            if kk.shape[d] != q.shape[d] or v.shape[d] != q.shape[d]:
                return Tensor()
            X *= q.shape[d]
        if D > 512 or D <= 0 or H <= 0 or L <= 0 or S <= 0 or X <= 0:
            return Tensor()
        var qshape = q.shape.copy()
        if self.resident:
            var dt = self._slot_dtype(qi)
            if dt == self._slot_dtype(ki) and dt == self._slot_dtype(vi):
                var sq = self._dev_slot(qi)
                var sk = self._dev_slot(ki)
                var sv = self._dev_slot(vi)
                var outd = self._dev_out(qshape^, dt)
                if self.gpu.value().attention_typed_dev(dt, sq, sk, sv, self._pend_slot(), X, L, S, H, D, self.fuse_scale[k]):
                    return outd^
                self.gpu.value().release_bytes(self.pend_slot.pop())
                _ = self.pend_dtype.pop()
                _ = self.pend_host.pop()
                return Tensor()
            if dt != DT_F32 or self._slot_dtype(ki) != DT_F32 or self._slot_dtype(vi) != DT_F32:
                return Tensor()
            var pq = self._dev(qi)
            var pk = self._dev(ki)
            var pv = self._dev(vi)
            var outd = self._dev_out(qshape^)
            _ = self.gpu.value().attention_dev(pq, pk, pv, self._pend_ptr(), X, L, S, H, D, self.fuse_scale[k])
            return outd^
        var out = Tensor.zeros(qshape^)
        if not self.gpu.value().attention(self.values[qi].fptr(), self.values[ki].fptr(),
                                          self.values[vi].fptr(), out.fptr(), X, L, S, H, D,
                                          self.fuse_scale[k]):
            return Tensor()
        return out^

    def _gpu_gather_matmul(mut self, k: Int) raises -> Tensor:
        var qi = self.fuse_q[k]
        var ki = self.fuse_k[k]
        var wi = self.nodes[k].inputs[1]
        self._ensure_host(ki)
        self._ensure_host(wi)
        ref x = self.values[qi]
        ref ix = self.values[ki]
        ref w = self.values[wi]
        var rows = x.shape[0]
        var cin = x.shape[1]
        var m = ix.shape[0]
        var slots = ix.shape[1]
        if w.rank() != 2 or x.rank() != 2 or ix.rank() != 2 or w.shape[0] != slots * cin or not w.is_float():
            raise Error("gather-matmul: shape mismatch")
        var n = w.shape[1]
        var idx = List[Float32](length=m * slots, fill=0.0)
        for e in range(m * slots):
            var r = ix.int_at(e)
            if r < 0:
                r += rows
            if r < 0 or r >= rows:
                raise Error("gather-matmul: index out of range")
            idx[e] = Float32(r)
        var widx = self.gpu.value().weight(self.fuse_w[k], w.fptr(), w.shape[0], n, False)
        if self.resident and self._slot_dtype(qi) == DT_F32:
            var px = self._dev(qi)
            var outd = self._dev_out([m, n])
            self.gpu.value().gather_matmul_dev(px, cin, idx, m, slots, widx, self._pend_ptr(), n)
            return outd^
        self._ensure_host(qi)
        var out = Tensor.zeros([m, n])
        self.gpu.value().gather_matmul(self.values[qi].fptr(), rows, cin, idx, m, slots, widx, out.fptr(), n)
        return out^

    def _plan_gather_matmul(mut self, uses: List[Int], producer: List[Int]):
        """Gather(X [R, C], idx [N, K], axis 0) -> Reshape [N, K*C] -> MatMul(., static W [K*C, n]):
        the GPU runs it as one gather-GEMM (the gathered [N, K*C] matrix is never built)."""
        for c in range(len(self.nodes)):
            if self.nodes[c].op != OP_MATMUL or len(self.nodes[c].inputs) != 2 or self.fuse[c] != 0:
                continue
            var wid = self.nodes[c].inputs[1]
            if wid < 0 or wid >= len(self.values):
                continue
            var key = wid * 4
            if not self.static_value[wid]:
                var t = producer[wid]
                if t < 0 or self.nodes[t].op != OP_TRANSPOSE or len(self.nodes[t].inputs) < 1:
                    continue
                var src = self.nodes[t].inputs[0]
                if src < 0 or src >= len(self.values):
                    continue
                if not self.static_value[src]:
                    var rs = producer[src]
                    if rs < 0 or self.nodes[rs].op != OP_RESHAPE or len(self.nodes[rs].inputs) < 1:
                        continue
                    var rsrc = self.nodes[rs].inputs[0]
                    if rsrc < 0 or rsrc >= len(self.values) or not self.static_value[rsrc]:
                        continue
                    src = rsrc
                key = (1 << 40) + src * 4
            elif self.values[wid].rank() != 2 or not self.values[wid].is_float():
                continue
            var rv = self.nodes[c].inputs[0]
            if rv < 0 or rv >= len(uses):
                continue
            var r = producer[rv]
            if r < 0 or self.nodes[r].op != OP_RESHAPE or uses[rv] != 1 or len(self.nodes[r].inputs) < 1:
                continue
            var gv = self.nodes[r].inputs[0]
            if gv < 0 or gv >= len(uses):
                continue
            var gn = producer[gv]
            if gn < 0 or self.nodes[gn].op != OP_GATHER or uses[gv] != 1 or self.nodes[gn].attr_i("axis", 0) != 0 \
                    or len(self.nodes[gn].inputs) < 2:
                continue
            self.fuse[r] = 4
            self.fuse[gn] = 4
            self.fuse_w[c] = key
            self.fuse[c] = 3
            self.fuse_q[c] = self.nodes[gn].inputs[0]
            self.fuse_k[c] = self.nodes[gn].inputs[1]
            for v in self.nodes[gn].inputs:
                if v >= 0 and self.last_use[v] < c:
                    self.last_use[v] = c

    def _plan_fusions(mut self) raises:
        """Finds Einsum(q, k) -> [Mul|Div by a constant scalar] -> Softmax(last axis) -> Einsum(., v)
        chains in multi-head-attention layout and runs each as one fused kernel at the last Einsum."""
        var nn = len(self.nodes)
        self.fuse = List[Int](length=nn, fill=0)
        self.fuse_q = List[Int](length=nn, fill=-1)
        self.fuse_k = List[Int](length=nn, fill=-1)
        self.fuse_scale = List[Float32](length=nn, fill=1.0)
        self.fuse_w = List[Int](length=nn, fill=-1)
        var uses = List[Int](length=len(self.values), fill=0)
        var producer = List[Int](length=len(self.values), fill=-1)
        for k in range(nn):
            for v in self.nodes[k].inputs:
                if v >= 0 and v < len(uses):
                    uses[v] += 1
            for v in self.nodes[k].outputs:
                if v >= 0 and v < len(producer):
                    producer[v] = k
        for v in self.output_ids:
            if v >= 0 and v < len(uses):
                uses[v] += 1
        for c in range(nn):
            if self.nodes[c].op != OP_EINSUM or len(self.nodes[c].inputs) != 2:
                continue
            var pv = self.nodes[c].inputs[0]
            if pv < 0 or pv >= len(uses):
                continue
            var sm = producer[pv]
            if sm < 0 or self.nodes[sm].op != OP_SOFTMAX or uses[pv] != 1 or len(self.nodes[sm].inputs) < 1:
                continue
            var sv = self.nodes[sm].inputs[0]
            if sv < 0 or sv >= len(uses):
                continue
            var mid = producer[sv]
            if mid < 0 or uses[sv] != 1:
                continue
            var scale: Float32 = 1.0
            var a = mid
            var scale_node = -1
            var mop = self.nodes[mid].op
            if mop == OP_BINARY + B_MUL or mop == OP_BINARY + B_DIV:
                if len(self.nodes[mid].inputs) != 2:
                    continue
                var i0 = self.nodes[mid].inputs[0]
                var i1 = self.nodes[mid].inputs[1]
                if i0 < 0 or i1 < 0 or not self.static_value[i1] or self.values[i1].numel() != 1 \
                        or not self.values[i1].is_float():
                    continue
                var f = self.values[i1].fget(0)
                scale = f if mop == OP_BINARY + B_MUL else 1.0 / f
                a = producer[i0]
                if a < 0 or uses[i0] != 1:
                    continue
                scale_node = mid
            if self.nodes[a].op != OP_EINSUM or len(self.nodes[a].inputs) != 2:
                continue
            if not _attention_equations(self.nodes[a].attr_s("equation"), self.nodes[c].attr_s("equation")):
                continue
            var rank = self.nodes[sm].attr_i("axis", -1)
            if rank != -1 and rank != 3 and rank != 2:
                continue
            self.fuse[a] = 1
            if scale_node >= 0:
                self.fuse[scale_node] = 1
            self.fuse[sm] = 1
            self.fuse[c] = 2
            self.fuse_q[c] = self.nodes[a].inputs[0]
            self.fuse_k[c] = self.nodes[a].inputs[1]
            self.fuse_scale[c] = scale
            for v in self.nodes[a].inputs:
                if v >= 0 and self.last_use[v] < c:
                    self.last_use[v] = c
        self._plan_gather_matmul(uses, producer)

    def _parse_graph(mut self, mut g: PbReader) raises:
        var graph_inputs = List[String]()
        while g.more():
            g.key()
            if g.field == 1:
                var nr = g.sub()
                self._parse_node(nr)
            elif g.field == 5:
                var tr = g.sub()
                var nt = _parse_tensor_ext(tr, self.ext)
                var k = self._id(nt[0])
                if k < 0:
                    raise Error("ONNX: initializer has empty name")
                self.values[k] = nt[1].copy()
                self.static_value[k] = True
            elif g.field == 11:
                var vr = g.sub()
                graph_inputs.append(_value_name(vr))
            elif g.field == 12:
                var vr = g.sub()
                var nm = _value_name(vr)
                var vid = self._id(nm)
                if vid < 0:
                    raise Error("ONNX: graph output has empty name")
                self.output_ids.append(vid)
            else:
                g.skip()
        for nm in graph_inputs:
            var k = self._id(nm)
            if k < 0:
                raise Error("ONNX: graph input has empty name")
            if not self.static_value[k]:
                self.input_ids.append(k)

    def _parse_node(mut self, mut r: PbReader) raises:
        var node = Node()
        var ins = List[String]()
        var outs = List[String]()
        while r.more():
            r.key()
            if r.field == 1:
                ins.append(r.string())
            elif r.field == 2:
                outs.append(r.string())
            elif r.field == 3:
                node.name = r.string()
            elif r.field == 4:
                node.op_type = r.string()
            elif r.field == 5:
                var ar = r.sub()
                node.attrs.append(self._parse_attr(ar))
            elif r.field == 7:
                var domain = r.string()
                if domain.byte_length() > 0 and domain != "ai.onnx":
                    raise Error("ONNX: custom domain " + domain + " is not supported")
            else:
                r.skip()
        node.op = op_code(node.op_type)
        if node.op < 0:
            raise Error("ONNX: operator " + node.op_type + " is not supported (" + node.name + ")")
        for nm in ins:
            node.inputs.append(self._id(nm))
        for nm in outs:
            node.outputs.append(self._id(nm))
        if node.op == OP_CONSTANT:
            # fold constants into static values now
            var k = node.find("value")
            if k < 0 or not node.attrs[k].has_t:
                raise Error("ONNX: Constant " + node.name + " needs a tensor 'value'")
            if len(node.outputs) == 0 or node.outputs[0] < 0 or node.outputs[0] >= len(self.values):
                raise Error("ONNX: Constant " + node.name + " needs a named output")
            self.values[node.outputs[0]] = node.attrs[k].t.copy()
            self.static_value[node.outputs[0]] = True
            return
        self.nodes.append(node^)

    def _parse_attr(mut self, mut r: PbReader) raises -> Attr:
        var a = Attr()
        while r.more():
            r.key()
            if r.field == 1:
                a.name = r.string()
            elif r.field == 2:
                var fl = List[Float32]()
                r.append_floats(fl)
                if len(fl) == 0:
                    raise Error("ONNX: truncated float attribute")
                a.f = fl[0]
            elif r.field == 3:
                a.i = r.varint()
            elif r.field == 4:
                a.s = r.string()
            elif r.field == 5:
                var tr = r.sub()
                var nt = _parse_tensor(tr)
                a.t = nt[1].copy()
                a.has_t = True
            elif r.field == 7:
                r.append_floats(a.floats)
            elif r.field == 8:
                r.append_ints(a.ints)
            else:
                r.skip()
        return a^

    # ------------------------------------------------------------------------------ running

    def use_gpu(mut self) -> Bool:
        """Run the matrix products on the first MAX GPU device; False (CPU only) if there is none."""
        try:
            self.gpu = GpuMatmul()
            return True
        except:
            self.gpu = None
            return False

    def gpu_name(self) raises -> String:
        if self.gpu:
            return self.gpu.value().name()
        return String("cpu")

    # ------------------------------------------------------------------ device residency (byte-typed VRAM pool)

    def _grow_slots(mut self):
        while len(self.dslot) < len(self.values):
            self.dslot.append(-1)
            self.dslot_dtype.append(DT_F32)
            self.host_ok.append(True)

    def _on_gpu(self, v: Int) -> Bool:
        return v >= 0 and v < len(self.dslot) and self.dslot[v] >= 0

    def _slot_dtype(self, v: Int) -> Int:
        if self._on_gpu(v) and v < len(self.dslot_dtype):
            return self.dslot_dtype[v]
        if v >= 0 and v < len(self.values):
            var dt = self.values[v].dtype
            if dt == DT_F16 or dt == DT_BF16:
                return dt
        return DT_F32

    def _drop_slot(mut self, v: Int):
        if self._on_gpu(v):
            self.gpu.value().release_bytes(self.dslot[v])
            self.dslot[v] = -1
            self.dslot_dtype[v] = DT_F32
            self.host_ok[v] = True

    def _ensure_host(mut self, v: Int) raises:
        """Fills the host copy of a device-resident byte-pooled value (F32 / F16 / BF16 / I8 / U8) once."""
        if not self._on_gpu(v) or self.host_ok[v]:
            return
        var n = self.values[v].numel()
        var dt = self.dslot_dtype[v] if v < len(self.dslot_dtype) else DT_F32
        var bpe = dtype_byte_size(dt)
        self.values[v].ext = 0
        if dt == DT_I8 or dt == DT_U8:
            self.values[v].dtype = dt
            self.values[v].raw = List[UInt8](length=n, fill=0)
            self.gpu.value().download_bytes(self.dslot[v], Int(self.values[v].raw.unsafe_ptr()), n)
        elif dt == DT_F16 or dt == DT_BF16:
            self.values[v].dtype = dt
            self.values[v].raw = List[UInt8](length=n * bpe, fill=0)
            self.gpu.value().download_bytes(self.dslot[v], Int(self.values[v].raw.unsafe_ptr()), n * bpe)
            self.values[v].f = List[Float32](length=n, fill=0.0)
            var raw_addr = Int(self.values[v].raw.unsafe_ptr())
            for i in range(n):
                self.values[v].f[i] = _read_compact_elem(raw_addr, dt, Float32(1.0), 0, i)
        else:
            self.values[v].dtype = DT_F32
            self.values[v].f = List[Float32](length=n, fill=0.0)
            self.gpu.value().download_bytes(self.dslot[v], Int(self.values[v].f.unsafe_ptr()), n * 4)
        self.host_ok[v] = True

    def _q_cached_weight_slot(mut self, key: Int, host_addr: Int, n_bytes: Int) raises -> Int:
        """Returns a persistent VRAM byte-slot for a static quantized weight/scale/zp tensor,
        uploading once and reusing across all inferences (`#082`)."""
        var found = self.q_weight_slots.get(key)
        if found:
            return found.value()
        var slot = self.gpu.value().alloc_bytes(max(1, n_bytes))
        if host_addr != 0 and n_bytes > 0:
            self.gpu.value().upload_bytes(slot, host_addr, n_bytes)
        self.q_weight_slots[key] = slot
        self.q_weight_uploads += 1
        return slot

    def _gpu_quantized_matmul(mut self, k: Int) raises -> Tensor:
        """Shared-memory tiled GPU dispatch + VRAM weight caching + `dslot`-resident execution
        for `MatMulNBits` (INT4) and `QLinearMatMul` (INT8/UINT8), eliminating host roundtrips (`#082`)."""
        var op = self.nodes[k].op
        if op == OP_MATMUL_NBITS:
            var vi_a = self._req_in(k, 0)
            var vi_b = self._req_in(k, 1)
            var vi_s = self._req_in(k, 2)
            var zpi = self._in(k, 3)
            var bits = self.nodes[k].attr_i("bits", 4)
            if bits != 4:
                return Tensor()
            var a_dt = self._slot_dtype(vi_a) if self._on_gpu(vi_a) else self.values[vi_a].dtype
            var s_dt = self._slot_dtype(vi_s) if self._on_gpu(vi_s) else self.values[vi_s].dtype
            if a_dt != DT_F32 or s_dt != DT_F32:
                return Tensor()
            var block_size = max(1, self.nodes[k].attr_i("block_size", 32))
            var a_rank = self.values[vi_a].rank()
            var b_rank = self.values[vi_b].rank()
            var kk = self.nodes[k].attr_i("K", self.values[vi_a].shape[a_rank - 1] if a_rank >= 1 else 0)
            var n_out = self.nodes[k].attr_i("N", self.values[vi_b].shape[0] if b_rank >= 1 else 0)
            var m = self.values[vi_a].numel() // max(1, kk)
            if m <= 0 or kk <= 0 or n_out <= 0 or m * n_out < 32:
                return Tensor()
            var n_blocks = (kk + block_size - 1) // block_size
            var blob_bytes = (block_size * bits + 7) // 8
            var bp_addr = self.values[vi_b].ext if self.values[vi_b].ext != 0 else (
                Int(self.values[vi_b].raw.unsafe_ptr()) if len(self.values[vi_b].raw) > 0 else 0
            )
            var bp_len = self.values[vi_b].numel() if self.values[vi_b].ext != 0 else len(self.values[vi_b].raw)
            if bp_addr == 0 and not self._on_gpu(vi_b):
                return Tensor()
            var bsc_len = self.values[vi_s].numel()
            var bsc_addr = self.values[vi_s].fptr() if not self._on_gpu(vi_s) else 0
            var zp_addr = 0
            var zp_len = 0
            var has_zp = Int32(0)
            if zpi >= 0:
                zp_addr = self.values[zpi].ext if self.values[zpi].ext != 0 else (
                    Int(self.values[zpi].raw.unsafe_ptr()) if len(self.values[zpi].raw) > 0 else 0
                )
                zp_len = self.values[zpi].numel() if self.values[zpi].ext != 0 else len(self.values[zpi].raw)
                if (zp_addr != 0 and zp_len > 0) or self._on_gpu(zpi):
                    has_zp = Int32(1)

            var sa: Int
            var sa_tmp = False
            if self._on_gpu(vi_a):
                sa = self.dslot[vi_a]
            elif self.static_value[vi_a]:
                sa = self._q_cached_weight_slot((10 << 40) + vi_a, self.values[vi_a].fptr(), m * kk * 4)
            elif self.resident:
                sa = self._dev_slot(vi_a)
            else:
                sa = self.gpu.value().alloc_bytes(m * kk * 4)
                self.gpu.value().upload_bytes(sa, self.values[vi_a].fptr(), m * kk * 4)
                sa_tmp = True

            var sb: Int
            var sb_tmp = False
            if self.static_value[vi_b]:
                sb = self._q_cached_weight_slot((11 << 40) + vi_b, bp_addr, bp_len)
            elif self._on_gpu(vi_b):
                sb = self.dslot[vi_b]
            else:
                sb = self.gpu.value().alloc_bytes(bp_len)
                self.gpu.value().upload_bytes(sb, bp_addr, bp_len)
                sb_tmp = True

            var ss: Int
            var ss_tmp = False
            if self.static_value[vi_s]:
                ss = self._q_cached_weight_slot((12 << 40) + vi_s, bsc_addr, bsc_len * 4)
            elif self._on_gpu(vi_s):
                ss = self.dslot[vi_s]
            else:
                ss = self.gpu.value().alloc_bytes(max(1, bsc_len) * 4)
                self.gpu.value().upload_bytes(ss, bsc_addr, bsc_len * 4)
                ss_tmp = True

            var sz: Int
            var sz_tmp = False
            if has_zp != 0:
                if self.static_value[zpi]:
                    sz = self._q_cached_weight_slot((13 << 40) + zpi, zp_addr, zp_len)
                elif self._on_gpu(zpi):
                    sz = self.dslot[zpi]
                else:
                    sz = self.gpu.value().alloc_bytes(max(1, zp_len))
                    self.gpu.value().upload_bytes(sz, zp_addr, zp_len)
                    sz_tmp = True
            else:
                sz = self._q_cached_weight_slot(15 << 40, 0, 1)

            var tiles_m = (m + _QTILE - 1) // _QTILE
            var tiles_n = (n_out + _QTILE - 1) // _QTILE
            if self.resident:
                var t = self._dev_out([m, n_out], DT_F32)
                var sc = self._pend_slot()
                self.gpu.value().ctx.enqueue_function[_matmul_nbits_i4_tiled_kernel](
                    self.gpu.value().ptr_as_fp_bytes(sa),
                    self.gpu.value().ptr_bytes(sb),
                    self.gpu.value().ptr_as_fp_bytes(ss),
                    self.gpu.value().ptr_bytes(sz),
                    self.gpu.value().ptr_as_fp_bytes(sc),
                    Int32(m),
                    Int32(kk),
                    Int32(n_out),
                    Int32(block_size),
                    Int32(n_blocks),
                    Int32(blob_bytes),
                    has_zp,
                    Int32(tiles_n),
                    grid_dim=tiles_m * tiles_n,
                    block_dim=_QTILE * _QTILE,
                )
                if sa_tmp or sb_tmp or ss_tmp or sz_tmp:
                    self.gpu.value().sync()
                    if sz_tmp: self.gpu.value().release_bytes(sz)
                    if ss_tmp: self.gpu.value().release_bytes(ss)
                    if sb_tmp: self.gpu.value().release_bytes(sb)
                    if sa_tmp: self.gpu.value().release_bytes(sa)
                self.gpu.value().products += 1
                self.q_gpu_dispatches += 1
                return t^

            var dst = Tensor.zeros([m, n_out])
            var sc = self.gpu.value().alloc_bytes(m * n_out * 4)
            self.gpu.value().ctx.enqueue_function[_matmul_nbits_i4_tiled_kernel](
                self.gpu.value().ptr_as_fp_bytes(sa),
                self.gpu.value().ptr_bytes(sb),
                self.gpu.value().ptr_as_fp_bytes(ss),
                self.gpu.value().ptr_bytes(sz),
                self.gpu.value().ptr_as_fp_bytes(sc),
                Int32(m),
                Int32(kk),
                Int32(n_out),
                Int32(block_size),
                Int32(n_blocks),
                Int32(blob_bytes),
                has_zp,
                Int32(tiles_n),
                grid_dim=tiles_m * tiles_n,
                block_dim=_QTILE * _QTILE,
            )
            self.gpu.value().download_bytes(sc, dst.fptr(), m * n_out * 4)
            self.gpu.value().release_bytes(sc)
            if sz_tmp: self.gpu.value().release_bytes(sz)
            if ss_tmp: self.gpu.value().release_bytes(ss)
            if sb_tmp: self.gpu.value().release_bytes(sb)
            if sa_tmp: self.gpu.value().release_bytes(sa)
            self.gpu.value().products += 1
            self.q_gpu_dispatches += 1
            return dst^

        if op == OP_QLINEAR_MATMUL:
            var vi_a = self._req_in(k, 0)
            var vi_asc = self._req_in(k, 1)
            var vi_azp = self._req_in(k, 2)
            var vi_b = self._req_in(k, 3)
            var vi_bsc = self._req_in(k, 4)
            var vi_bzp = self._req_in(k, 5)
            var vi_ysc = self._req_in(k, 6)
            var vi_yzp = self._req_in(k, 7)
            var a_dt = self._slot_dtype(vi_a) if self._on_gpu(vi_a) else self.values[vi_a].dtype
            var b_dt = self._slot_dtype(vi_b) if self._on_gpu(vi_b) else self.values[vi_b].dtype
            if (a_dt != DT_I8 and a_dt != DT_U8) or (b_dt != DT_I8 and b_dt != DT_U8):
                return Tensor()
            if self.values[vi_a].rank() < 2 or self.values[vi_b].rank() < 2:
                return Tensor()
            var m = self.values[vi_a].shape[0]
            var kk = self.values[vi_a].shape[1]
            var n = self.values[vi_b].shape[1]
            if m <= 0 or kk <= 0 or n <= 0 or m * n < 32:
                return Tensor()
            # Ensure small scalar scale/zero-point inputs are host-readable
            self._ensure_host(vi_asc)
            self._ensure_host(vi_azp)
            self._ensure_host(vi_bsc)
            self._ensure_host(vi_bzp)
            self._ensure_host(vi_ysc)
            self._ensure_host(vi_yzp)
            var asc = self.values[vi_asc].fget(0)
            var azp = self.values[vi_azp].int_at(0)
            var bsc = self.values[vi_bsc].fget(0)
            var bzp = self.values[vi_bzp].int_at(0)
            var ysc = self.values[vi_ysc].fget(0)
            if ysc == Float32(0.0):
                ysc = Float32(1.0)
            var yzp = self.values[vi_yzp].int_at(0)
            var is_signed = self.values[vi_yzp].dtype == DT_I8
            var a_raw_addr = self.values[vi_a].ext if self.values[vi_a].ext != 0 else (
                Int(self.values[vi_a].raw.unsafe_ptr()) if len(self.values[vi_a].raw) >= m * kk else 0
            )
            var b_raw_addr = self.values[vi_b].ext if self.values[vi_b].ext != 0 else (
                Int(self.values[vi_b].raw.unsafe_ptr()) if len(self.values[vi_b].raw) >= kk * n else 0
            )
            if (a_raw_addr == 0 and not self._on_gpu(vi_a)) or (b_raw_addr == 0 and not self._on_gpu(vi_b)):
                return Tensor()

            var sa: Int
            var sa_tmp = False
            if self._on_gpu(vi_a):
                sa = self.dslot[vi_a]
            elif self.static_value[vi_a]:
                sa = self._q_cached_weight_slot((14 << 40) + vi_a, a_raw_addr, m * kk)
            elif self.resident:
                sa = self.gpu.value().alloc_bytes(m * kk)
                self.gpu.value().upload_bytes(sa, a_raw_addr, m * kk)
                self._grow_slots()
                self.dslot[vi_a] = sa
                self.dslot_dtype[vi_a] = a_dt
                self.host_ok[vi_a] = True
            else:
                sa = self.gpu.value().alloc_bytes(m * kk)
                self.gpu.value().upload_bytes(sa, a_raw_addr, m * kk)
                sa_tmp = True

            var sb: Int
            var sb_tmp = False
            if self.static_value[vi_b]:
                sb = self._q_cached_weight_slot((14 << 40) + vi_b, b_raw_addr, kk * n)
            elif self._on_gpu(vi_b):
                sb = self.dslot[vi_b]
            else:
                sb = self.gpu.value().alloc_bytes(kk * n)
                self.gpu.value().upload_bytes(sb, b_raw_addr, kk * n)
                sb_tmp = True

            var inv_ysc = Float32(1.0) / ysc
            var tiles_m = (m + _QTILE - 1) // _QTILE
            var tiles_n = (n + _QTILE - 1) // _QTILE
            var out_dt = DT_I8 if is_signed else DT_U8
            if self.resident:
                var t = self._dev_out([m, n], out_dt)
                t.scale = ysc
                t.zero_point = yzp
                var sy = self._pend_slot()
                self.gpu.value().ctx.enqueue_function[_matmul_qlinear_i8_tiled_kernel](
                    self.gpu.value().ptr_bytes(sa),
                    self.gpu.value().ptr_bytes(sb),
                    self.gpu.value().ptr_bytes(sy),
                    Int32(m),
                    Int32(kk),
                    Int32(n),
                    asc,
                    Int32(azp),
                    bsc,
                    Int32(bzp),
                    inv_ysc,
                    Int32(yzp),
                    Int32(1 if a_dt == DT_I8 else 0),
                    Int32(1 if b_dt == DT_I8 else 0),
                    Int32(1 if is_signed else 0),
                    Int32(tiles_n),
                    grid_dim=tiles_m * tiles_n,
                    block_dim=_QTILE * _QTILE,
                )
                if sa_tmp or sb_tmp:
                    self.gpu.value().sync()
                    if sb_tmp: self.gpu.value().release_bytes(sb)
                    if sa_tmp: self.gpu.value().release_bytes(sa)
                self.gpu.value().products += 1
                self.q_gpu_dispatches += 1
                return t^

            var raw = List[UInt8](length=m * n, fill=0)
            var sy = self.gpu.value().alloc_bytes(m * n)
            self.gpu.value().ctx.enqueue_function[_matmul_qlinear_i8_tiled_kernel](
                self.gpu.value().ptr_bytes(sa),
                self.gpu.value().ptr_bytes(sb),
                self.gpu.value().ptr_bytes(sy),
                Int32(m),
                Int32(kk),
                Int32(n),
                asc,
                Int32(azp),
                bsc,
                Int32(bzp),
                inv_ysc,
                Int32(yzp),
                Int32(1 if a_dt == DT_I8 else 0),
                Int32(1 if b_dt == DT_I8 else 0),
                Int32(1 if is_signed else 0),
                Int32(tiles_n),
                grid_dim=tiles_m * tiles_n,
                block_dim=_QTILE * _QTILE,
            )
            self.gpu.value().download_bytes(sy, Int(raw.unsafe_ptr()), m * n)
            self.gpu.value().release_bytes(sy)
            if sb_tmp: self.gpu.value().release_bytes(sb)
            if sa_tmp: self.gpu.value().release_bytes(sa)
            self.gpu.value().products += 1
            self.q_gpu_dispatches += 1
            if is_signed:
                return Tensor.int8([m, n], raw^, ysc, yzp)
            return Tensor.uint8([m, n], raw^, ysc, yzp)

        return Tensor()

    def _dev_slot(mut self, v: Int) raises -> Int:
        """Byte-pooled VRAM slot (`GpuMatmul.alloc_bytes`) for value `v`, uploading in native F32/F16/BF16 if needed."""
        if self._on_gpu(v):
            return self.dslot[v]
        var n = self.values[v].numel()
        var dt = self.values[v].dtype
        var use_dt = dt if (dt == DT_F16 or dt == DT_BF16) else DT_F32
        var bpe = dtype_byte_size(use_dt)
        var src = self.values[v].raw_ptr() if (use_dt == DT_F16 or use_dt == DT_BF16) else self.values[v].fptr()
        var slot = self.gpu.value().alloc_bytes(n * bpe)
        self.gpu.value().upload_bytes(slot, src, n * bpe)
        self._grow_slots()
        self.dslot[v] = slot
        self.dslot_dtype[v] = use_dt
        self.host_ok[v] = True
        return slot

    def _dev(mut self, v: Int) raises -> FP:
        """Device FP32 pointer of a float value: its resident byte-pooled buffer, the weight cache
        for initializers, else an upload via `alloc_bytes`."""
        if self._on_gpu(v):
            return self.gpu.value().ptr_as_fp_bytes(self.dslot[v])
        var n = self.values[v].numel()
        var src = self.values[v].fptr()
        if self.static_value[v]:
            return self.gpu.value().wptr(self.gpu.value().weight((3 << 40) + v * 4, src, 1, n, False))
        var slot = self.gpu.value().alloc_bytes(n * 4)
        self.gpu.value().upload_bytes(slot, src, n * 4)
        self._grow_slots()
        self.dslot[v] = slot
        self.dslot_dtype[v] = DT_F32
        self.host_ok[v] = True
        return self.gpu.value().ptr_as_fp_bytes(slot)

    def _dev_out(mut self, var shape: List[Int], dtype: Int = DT_F32) raises -> Tensor:
        """A typed (`DT_F32`/`DT_F16`/`DT_BF16`) result allocated in `GpuMatmul.alloc_bytes`."""
        var bpe = dtype_byte_size(dtype)
        var slot = self.gpu.value().alloc_bytes(numel_of(shape) * bpe)
        self.pend_slot.append(slot)
        self.pend_dtype.append(dtype)
        self.pend_host.append(False)
        var t = Tensor()
        t.dtype = dtype
        t.shape = shape^
        return t^

    def _pend_slot(self) -> Int:
        return self.pend_slot[len(self.pend_slot) - 1]

    def _pend_ptr(self) -> FP:
        return self.gpu.value().ptr_as_fp_bytes(self._pend_slot())

    def _gpu_elementwise(mut self, k: Int) raises -> Tensor:
        """Binary / unary / Cast->BF16 / Gather / Concat / Split / LayerNorm on the GPU when an
        input already lives there; an empty tensor when the node does not qualify (CPU runs)."""
        var op = self.nodes[k].op
        var nin = len(self.nodes[k].inputs)
        if nin == 0:
            return Tensor()
        var a = self.nodes[k].inputs[0]
        if a < 0 or a >= len(self.values):
            return Tensor()
        if op >= OP_BINARY and nin == 2:
            var code = op - OP_BINARY
            var b = self.nodes[k].inputs[1]
            if b < 0 or b >= len(self.values):
                return Tensor()
            if not gpu_binary_supported(code) or (not self._on_gpu(a) and not self._on_gpu(b)):
                return Tensor()
            if not self.values[a].is_float() or not self.values[b].is_float():
                return Tensor()
            var na = self.values[a].numel()
            var nb = self.values[b].numel()
            if na <= 0 or nb <= 0:
                return Tensor()
            var big = a
            var small = b
            var swap = False
            if nb > na:
                big = b
                small = a
                swap = True
            var nbig = max(na, nb)
            var nsmall = min(na, nb)
            var mode: Int
            if na == nb:
                if self.values[a].shape != self.values[b].shape:
                    return Tensor()
                mode = 0
                big = a
                small = b
                swap = False
            elif nsmall == 1:
                mode = 1
            else:
                # the small operand must be the trailing dims of the big one
                var ok = self.values[small].rank() <= self.values[big].rank()
                var i = self.values[small].rank() - 1
                var j = self.values[big].rank() - 1
                while ok and i >= 0:
                    if self.values[small].shape[i] != self.values[big].shape[j]:
                        ok = False
                    i -= 1
                    j -= 1
                if not ok or nbig % nsmall != 0:
                    return Tensor()
                mode = 2
            var scalar: Float32 = 0
            var dt_a = self._slot_dtype(big)
            var dt_b = self._slot_dtype(small) if mode != 1 else dt_a
            if dt_a == dt_b and (dt_a == DT_F16 or dt_a == DT_BF16 or dt_a == DT_F32):
                var sb: Int
                if mode == 1:
                    self._ensure_host(small)
                    scalar = self.values[small].fget(0)
                    sb = self._dev_slot(big)
                else:
                    sb = self._dev_slot(small)
                var sa = self._dev_slot(big)
                var out = self._dev_out(self.values[big].shape.copy(), dt_a)
                self.gpu.value().ew_binary_typed_dev(dt_a, code, sa, sb, self._pend_slot(), nbig, nsmall, mode, scalar, swap)
                return out^
            if dt_a != DT_F32 or dt_b != DT_F32:
                return Tensor()
            var pb: FP
            if mode == 1:
                self._ensure_host(small)
                scalar = self.values[small].fget(0)
                pb = self._dev(big)
            else:
                pb = self._dev(small)
            var pa = self._dev(big)
            var out = self._dev_out(self.values[big].shape.copy())
            self.gpu.value().binary_dev(code, pa, pb, self._pend_ptr(), nbig, nsmall, mode, scalar, swap)
            return out^
        if op == OP_CAST and self._on_gpu(a) and self.values[a].is_float() and self.values[a].numel() > 0:
            var to_dt = self.nodes[k].attr_i("to", DT_F32)
            var dt_a = self._slot_dtype(a)
            if (dt_a == DT_F32 or dt_a == DT_F16 or dt_a == DT_BF16) and (
                to_dt == DT_F32 or to_dt == DT_F16 or to_dt == DT_BF16
            ):
                var sa = self._dev_slot(a)
                var outc = self._dev_out(self.values[a].shape.copy(), to_dt)
                self.gpu.value().cast_bytes_dev(dt_a, to_dt, sa, self._pend_slot(), self.values[a].numel())
                return outc^
            return Tensor()
        if op >= OP_UNARY and op < OP_BINARY:
            var code = op - OP_UNARY
            if not gpu_unary_supported(code) or not self._on_gpu(a) or not self.values[a].is_float() \
                    or self.values[a].numel() <= 0:
                return Tensor()
            var dt_a = self._slot_dtype(a)
            var sa = self._dev_slot(a)
            var out = self._dev_out(self.values[a].shape.copy(), dt_a)
            self.gpu.value().ew_unary_typed_dev(dt_a, code, sa, self._pend_slot(), self.values[a].numel())
            return out^
        if op == OP_GATHER and self._on_gpu(a) and self.values[a].is_float() and nin == 2:
            var r = self.values[a].rank()
            if r < 1 or norm_axis(self.nodes[k].attr_i("axis", 0), r) != 0:
                return Tensor()
            var dt_a = self._slot_dtype(a)
            if dt_a != DT_F32 and dt_a != DT_F16 and dt_a != DT_BF16:
                return Tensor()
            var ii = self.nodes[k].inputs[1]
            if ii < 0 or ii >= len(self.values):
                return Tensor()
            self._ensure_host(ii)
            var rows = self.values[a].shape[0]
            var row = self.values[a].numel() // rows if rows > 0 else 0
            var ni = self.values[ii].numel()
            if row <= 0 or ni <= 0:
                return Tensor()
            var idx = List[Float32](length=ni, fill=0.0)
            for e in range(ni):
                var q = self.values[ii].int_at(e)
                if q < 0:
                    q += rows
                if q < 0 or q >= rows:
                    raise Error("Gather: index out of range")
                idx[e] = Float32(q)
            var shape = self.values[ii].shape.copy()
            for d in range(1, r):
                shape.append(self.values[a].shape[d])
            var sa = self._dev_slot(a)
            var out = self._dev_out(shape^, dt_a)
            self.gpu.value().gather_rows_typed_dev(dt_a, sa, idx, self._pend_slot(), row)
            return out^
        if op == OP_CONCAT:
            var any_dev = False
            var r = -1
            var dt_out = -1
            for j in range(nin):
                var v = self.nodes[k].inputs[j]
                if v < 0 or v >= len(self.values):
                    return Tensor()
                if self._on_gpu(v):
                    any_dev = True
                if not self.values[v].is_float():
                    return Tensor()
                var dtv = self._slot_dtype(v)
                if dtv != DT_F32 and dtv != DT_F16 and dtv != DT_BF16:
                    return Tensor()
                if dt_out < 0:
                    dt_out = dtv
                elif dtv != dt_out:
                    return Tensor()
                if self.values[v].numel() > 0:
                    r = self.values[v].rank()
            if not any_dev or r < 1 or dt_out < 0:
                return Tensor()
            var axis = norm_axis(self.nodes[k].attr_i("axis", 0), r)
            if axis < 0 or axis >= r:
                return Tensor()
            var shape = List[Int]()
            var total_a = 0
            for j in range(nin):
                var v = self.nodes[k].inputs[j]
                if self.values[v].numel() == 0:
                    continue
                if self.values[v].rank() != r:
                    return Tensor()
                if len(shape) == 0:
                    shape = self.values[v].shape.copy()
                for d in range(r):
                    if d != axis and self.values[v].shape[d] != shape[d]:
                        return Tensor()
                total_a += self.values[v].shape[axis]
            shape[axis] = total_a
            var outer = 1
            for d in range(axis):
                outer *= shape[d]
            var inner = 1
            for d in range(axis + 1, r):
                inner *= shape[d]
            var out = self._dev_out(shape^, dt_out)
            var po_slot = self._pend_slot()
            var off = 0
            for j in range(nin):
                var v = self.nodes[k].inputs[j]
                if self.values[v].numel() == 0:
                    continue
                var ca = self.values[v].shape[axis]
                var sv = self._dev_slot(v)
                self.gpu.value().copy_typed_dev(
                    dt_out, sv, po_slot, outer, ca * inner, ca * inner, 0, total_a * inner, off * inner
                )
                off += ca
            return out^
        if op == OP_SPLIT and self._on_gpu(a) and self.values[a].is_float():
            var r = self.values[a].rank()
            if r < 1:
                return Tensor()
            var dt_a = self._slot_dtype(a)
            if dt_a != DT_F32 and dt_a != DT_F16 and dt_a != DT_BF16:
                return Tensor()
            var axis = norm_axis(self.nodes[k].attr_i("axis", 0), r)
            var parts = len(self.nodes[k].outputs)
            if axis < 0 or axis >= r or parts < 1:
                return Tensor()
            var sizes = self.nodes[k].attr_ints("split")
            var si = self._in(k, 1)
            if si >= 0:
                self._ensure_host(si)
                sizes = self.values[si].int_list()
            var dim = self.values[a].shape[axis]
            if len(sizes) == 0:
                if self.nodes[k].attr_i("num_outputs", 0) != 0:
                    if self.nodes[k].attr_i("num_outputs", 0) != parts:
                        return Tensor()
                    var base = dim // parts
                    var rem = dim % parts
                    sizes = List[Int](capacity=parts)
                    for sq in range(parts):
                        sizes.append(base + 1 if sq < rem else base)
                elif dim % parts != 0:
                    return Tensor()
                else:
                    sizes = List[Int](length=parts, fill=dim // parts)
            if len(sizes) != parts:
                return Tensor()
            var sum_sz = 0
            for sz in sizes:
                if sz < 0 or sz > dim - sum_sz:
                    return Tensor()
                sum_sz += sz
            if sum_sz != dim:
                return Tensor()
            var outer = 1
            for d in range(axis):
                outer *= self.values[a].shape[d]
            var inner = 1
            for d in range(axis + 1, r):
                inner *= self.values[a].shape[d]
            var sa = self._dev_slot(a)
            var start = 0
            # several outputs: the caller takes them from `split_outs`
            self.split_outs = List[Tensor]()
            for sz in sizes:
                var shape = self.values[a].shape.copy()
                shape[axis] = sz
                var t = self._dev_out(shape^, dt_a)
                self.gpu.value().copy_typed_dev(
                    dt_a, sa, self._pend_slot(), outer, sz * inner, dim * inner, start * inner, sz * inner, 0
                )
                self.split_outs.append(t^)
                start += sz
            var marker = Tensor()
            marker.shape = [len(sizes)]
            return marker^
        if op == OP_LAYER_NORM and self._on_gpu(a) and self.values[a].is_float():
            var r = self.values[a].rank()
            if r < 1 or norm_axis(self.nodes[k].attr_i("axis", -1), r) != r - 1:
                return Tensor()
            var eps = self.nodes[k].attr_f("epsilon", 1e-5)
            if not isfinite(eps) or eps < Float32(0.0):
                return Tensor()
            var n = self.values[a].shape[r - 1]
            if n <= 0 or self.values[a].numel() <= 0:
                return Tensor()
            if nin < 2:
                return Tensor()
            var gi = self.nodes[k].inputs[1]
            var bi = self._in(k, 2)
            if gi < 0 or gi >= len(self.values) or not self.static_value[gi] or self.values[gi].numel() != n \
                    or (bi >= 0 and (bi >= len(self.values) or not self.static_value[bi] or self.values[bi].numel() != n)):
                return Tensor()
            var dt_a = self._slot_dtype(a)
            if (dt_a == DT_F16 or dt_a == DT_BF16) and self.values[gi].dtype == dt_a and (bi < 0 or self.values[bi].dtype == dt_a):
                var sx = self._dev_slot(a)
                var sg = self._dev_slot(gi)
                var sb = self._dev_slot(bi) if bi >= 0 else sg
                var out = self._dev_out(self.values[a].shape.copy(), dt_a)
                self.gpu.value().layer_norm_typed_dev(
                    dt_a, sx, sg, sb, self._pend_slot(), self.values[a].numel() // n, n, eps, bi >= 0
                )
                return out^
            if dt_a != DT_F32 or self._slot_dtype(gi) != DT_F32 or (bi >= 0 and self._slot_dtype(bi) != DT_F32):
                return Tensor()
            var pg = self._dev(gi)
            var pbb = pg
            if bi >= 0:
                pbb = self._dev(bi)
            var px = self._dev(a)
            var out = self._dev_out(self.values[a].shape.copy())
            self.gpu.value().layer_norm_dev(px, pg, pbb, self._pend_ptr(), self.values[a].numel() // n, n,
                                            eps, bi >= 0)
            return out^
        return Tensor()

    def _gpu_product(mut self, k: Int) raises -> Tensor:
        """MatMul / Gemm / Conv of node k on the GPU (static weights only); an empty tensor
        (rank 0, no data) when the node does not qualify."""
        ref node = self.nodes[k]
        if len(node.inputs) < 2 or node.inputs[0] < 0 or node.inputs[1] < 0:
            return Tensor()
        if node.inputs[0] >= len(self.values) or node.inputs[1] >= len(self.values):
            return Tensor()
        var xi = node.inputs[0]
        var wid = node.inputs[1]
        if not self.static_value[wid] or not self.values[wid].has_valid_storage():
            return Tensor()
        var w_dt = self.values[wid].dtype
        var w_compact = (w_dt == DT_F16 or w_dt == DT_BF16 or w_dt == DT_I8)
        if w_dt != DT_F32 and not w_compact:
            return Tensor()
        ref x = self.values[xi]
        ref w = self.values[wid]
        if not x.is_float():
            return Tensor()
        var x_dt = self._slot_dtype(xi)
        var x_half = (x_dt == DT_F16 or x_dt == DT_BF16)
        if (x_dt != DT_F32 and not x_half) or (not self._on_gpu(xi) and not x.has_valid_storage()):
            return Tensor()
        if node.op == OP_MATMUL:
            if w.rank() != 2 or x.rank() < 2:
                return Tensor()
            var kk = w.shape[0]
            var n = w.shape[1]
            if x.shape[x.rank() - 1] != kk or kk <= 0 or n <= 0:
                return Tensor()
            var m = 1
            for d in range(x.rank() - 1):
                var dim = x.shape[d]
                if dim <= 0 or m > 0x7FFFFFFF // dim:
                    return Tensor()
                m *= dim
            if m > 0x7FFFFFFF // max(kk, n) or m > MAX_RANGE_ELEMS // max(1, n):
                return Tensor()
            var s = x.shape.copy()
            s[len(s) - 1] = n
            if numel_of(s) < 0:
                return Tensor()
            if x_half:
                if w_dt != x_dt:
                    return Tensor()
                var wb_slot = self.gpu.value().weight_typed_slot(wid * 4, w_dt, w.raw_ptr(), kk, n)
                if self.resident:
                    var sa_slot = self._dev_slot(xi)
                    var outd = self._dev_out(s^, x_dt)
                    self.gpu.value().matmul_tc_typed_dev[False](
                        x_dt, sa_slot, wb_slot, self._pend_slot(), self._pend_ptr(), False, m, kk, n
                    )
                    return outd^
                var bpe = dtype_byte_size(x_dt)
                var sa = self.gpu.value().alloc_bytes(m * kk * bpe)
                var sc = self.gpu.value().alloc_bytes(m * n * bpe)
                self.gpu.value().upload_bytes(sa, x.raw_ptr(), m * kk * bpe)
                self.gpu.value().matmul_tc_typed_dev[False](
                    x_dt, sa, wb_slot, sc, self.gpu.value().ptr_as_fp_bytes(sc), False, m, kk, n
                )
                var out = Tensor()
                out.dtype = x_dt
                out.shape = s^
                out.raw = List[UInt8](length=m * n * bpe, fill=0)
                self.gpu.value().download_bytes(sc, Int(out.raw.unsafe_ptr()), m * n * bpe)
                self.gpu.value().release_bytes(sc)
                self.gpu.value().release_bytes(sa)
                out.f = List[Float32](length=m * n, fill=0.0)
                var raddr = Int(out.raw.unsafe_ptr())
                for ii in range(m * n):
                    out.f[ii] = _read_compact_elem(raddr, x_dt, Float32(1.0), 0, ii)
                return out^
            if w_compact:
                var widx: Int
                if w_dt == DT_F16:
                    widx = self.gpu.value().weight_f16(wid * 4, w.raw_ptr(), kk, n)
                elif w_dt == DT_BF16:
                    widx = self.gpu.value().weight_bf16(wid * 4, w.raw_ptr(), kk, n)
                else:
                    widx = self.gpu.value().weight_i8(wid * 4, w.raw_ptr(), kk, n, w.scale, w.zero_point)
                var use_tc_c = self.use_tensor_cores or (m >= 16 and kk >= 16 and n >= 16)
                if self.resident:
                    var pa = self._dev(xi)
                    var outd = self._dev_out(s^)
                    self.gpu.value().matmul_compact_dev(w_dt, pa, widx, self._pend_ptr(), m, kk, n, False, 0, 0, use_tc_c)
                    return outd^
                var out = Tensor.zeros(s^)
                self.gpu.value().matmul_compact(w_dt, x.fptr(), widx, out.fptr(), m, kk, n, False, 0, 0, use_tc_c)
                return out^
            var widx = self.gpu.value().weight(wid * 4, w.fptr(), kk, n, False)
            var use_tc = self.allow_f32_matmul_downcast and (self.use_tensor_cores or (m >= 16 and kk >= 16 and n >= 16))
            if self.resident:
                var pa = self._dev(xi)
                var outd = self._dev_out(s^)
                if use_tc:
                    self.gpu.value().matmul_tc_dev[False](pa, self.gpu.value().wptr(widx), self._pend_ptr(), self._pend_ptr(), False, m, kk, n)
                else:
                    self.gpu.value().matmul_dev(pa, widx, self._pend_ptr(), 0, 0, m, kk, n)
                return outd^
            var out = Tensor.zeros(s^)
            if use_tc:
                var sa = self.gpu.value().alloc(m * kk)
                var sc = self.gpu.value().alloc(m * n)
                self.gpu.value().upload(sa, x.fptr(), m * kk)
                self.gpu.value().matmul_tc_dev[False](self.gpu.value().ptr(sa), self.gpu.value().wptr(widx), self.gpu.value().ptr(sc), self.gpu.value().ptr(sc), False, m, kk, n)
                self.gpu.value().download(sc, out.fptr(), m * n)
                self.gpu.value().release(sc)
                self.gpu.value().release(sa)
            else:
                self.gpu.value().matmul(x.fptr(), widx, out.fptr(), 0, 0, m, kk, n)
            return out^
        if node.op == OP_GEMM:
            if x.rank() != 2 or w.rank() != 2:
                return Tensor()
            if node.attr_i("transA", 0) != 0 or node.attr_f("alpha", 1.0) != 1 or node.attr_f("beta", 1.0) != 1:
                return Tensor()
            var tb = node.attr_i("transB", 0) != 0
            var m = x.shape[0]
            var kk = x.shape[1]
            var bk = w.shape[1] if tb else w.shape[0]
            var n = w.shape[0] if tb else w.shape[1]
            if bk != kk or m <= 0 or kk <= 0 or n <= 0:
                return Tensor()
            if m > 0x7FFFFFFF // max(kk, n) or m > MAX_RANGE_ELEMS // max(1, n):
                return Tensor()
            var ci = self._in(k, 2)
            var bias = 0
            var bias_key = 0
            var bias_tmp = List[Float32]()
            if ci >= 0:
                if ci >= len(self.values) or not self.static_value[ci]:
                    return Tensor()
                ref c = self.values[ci]
                if (c.dtype != DT_F32 and c.dtype != DT_F16 and c.dtype != DT_BF16) or not c.has_valid_storage():
                    return Tensor()
                var is_row_bias = (c.rank() == 1 and c.shape[0] == n) or (c.rank() == 2 and c.shape[0] == 1 and c.shape[1] == n)
                if not is_row_bias:
                    return Tensor()
                if c.dtype == DT_F32:
                    bias = c.fptr()
                else:
                    bias_tmp = List[Float32](length=n, fill=0.0)
                    var caddr = c.raw_ptr()
                    for bi_i in range(n):
                        bias_tmp[bi_i] = _read_compact_elem(caddr, c.dtype, Float32(1.0), 0, bi_i)
                    bias = Int(bias_tmp.unsafe_ptr())
                bias_key = ci * 4 + 2
            if x_half:
                if w_dt != x_dt:
                    return Tensor()
                var wkey = wid * 4 + (1 if tb else 0)
                var wb_slot = self.gpu.value().weight_typed_slot(wkey, w_dt, w.raw_ptr(), w.shape[0], w.shape[1])
                var has_b = bias != 0
                var pb = self.gpu.value().wptr(self.gpu.value().weight(bias_key, bias, 1, n, False)) if has_b else self.gpu.value().ptr_as_fp_bytes(wb_slot)
                var _ka_bt = Int(Pointer(to=bias_tmp))
                _ = _ka_bt
                if self.resident:
                    var sa_slot = self._dev_slot(xi)
                    var outd = self._dev_out([m, n], x_dt)
                    if tb:
                        self.gpu.value().matmul_tc_typed_dev[True](
                            x_dt, sa_slot, wb_slot, self._pend_slot(), pb, has_b, m, kk, n
                        )
                    else:
                        self.gpu.value().matmul_tc_typed_dev[False](
                            x_dt, sa_slot, wb_slot, self._pend_slot(), pb, has_b, m, kk, n
                        )
                    return outd^
                var bpe = dtype_byte_size(x_dt)
                var sa = self.gpu.value().alloc_bytes(m * kk * bpe)
                var sc = self.gpu.value().alloc_bytes(m * n * bpe)
                self.gpu.value().upload_bytes(sa, x.raw_ptr(), m * kk * bpe)
                if tb:
                    self.gpu.value().matmul_tc_typed_dev[True](x_dt, sa, wb_slot, sc, pb, has_b, m, kk, n)
                else:
                    self.gpu.value().matmul_tc_typed_dev[False](x_dt, sa, wb_slot, sc, pb, has_b, m, kk, n)
                var out = Tensor()
                out.dtype = x_dt
                out.shape = [m, n]
                out.raw = List[UInt8](length=m * n * bpe, fill=0)
                self.gpu.value().download_bytes(sc, Int(out.raw.unsafe_ptr()), m * n * bpe)
                self.gpu.value().release_bytes(sc)
                self.gpu.value().release_bytes(sa)
                out.f = List[Float32](length=m * n, fill=0.0)
                var raddr = Int(out.raw.unsafe_ptr())
                for ii in range(m * n):
                    out.f[ii] = _read_compact_elem(raddr, x_dt, Float32(1.0), 0, ii)
                return out^
            var _ka_bt2 = Int(Pointer(to=bias_tmp))
            _ = _ka_bt2
            if w_compact:
                var widx: Int
                var wkey = wid * 4 + (1 if tb else 0)
                if w_dt == DT_F16:
                    widx = self.gpu.value().weight_f16(wkey, w.raw_ptr(), w.shape[0], w.shape[1])
                elif w_dt == DT_BF16:
                    widx = self.gpu.value().weight_bf16(wkey, w.raw_ptr(), w.shape[0], w.shape[1])
                else:
                    widx = self.gpu.value().weight_i8(wkey, w.raw_ptr(), w.shape[0], w.shape[1], w.scale, w.zero_point)
                var use_tc_c = self.use_tensor_cores or (m >= 16 and kk >= 16 and n >= 16)
                if self.resident:
                    var pa = self._dev(xi)
                    var outd = self._dev_out([m, n])
                    self.gpu.value().matmul_compact_dev(w_dt, pa, widx, self._pend_ptr(), m, kk, n, tb, bias, bias_key, use_tc_c)
                    return outd^
                var out = Tensor.zeros([m, n])
                self.gpu.value().matmul_compact(w_dt, x.fptr(), widx, out.fptr(), m, kk, n, tb, bias, bias_key, use_tc_c)
                return out^
            var widx = self.gpu.value().weight(wid * 4 + (1 if tb else 0), w.fptr(), w.shape[0], w.shape[1], tb)
            var use_tc = self.allow_f32_matmul_downcast and (self.use_tensor_cores or (m >= 16 and kk >= 16 and n >= 16))
            if self.resident:
                var pa = self._dev(xi)
                var outd = self._dev_out([m, n])
                if use_tc:
                    self.gpu.value().matmul_tc_dev_w(pa, widx, self._pend_ptr(), bias, bias_key, m, kk, n)
                else:
                    self.gpu.value().matmul_dev(pa, widx, self._pend_ptr(), bias, bias_key, m, kk, n)
                return outd^
            var out = Tensor.zeros([m, n])
            if use_tc:
                var sa = self.gpu.value().alloc(m * kk)
                var sc = self.gpu.value().alloc(m * n)
                self.gpu.value().upload(sa, x.fptr(), m * kk)
                self.gpu.value().matmul_tc_dev_w(self.gpu.value().ptr(sa), widx, self.gpu.value().ptr(sc), bias, bias_key, m, kk, n)
                self.gpu.value().download(sc, out.fptr(), m * n)
                self.gpu.value().release(sc)
                self.gpu.value().release(sa)
            else:
                self.gpu.value().matmul(x.fptr(), widx, out.fptr(), bias, bias_key, m, kk, n)
            return out^
        # Conv1d (rank 3) & Conv2d (rank 4): GPU-native im2col + grouped GEMM + transpose epilogue (#083)
        # Supports arbitrary stride >= 1, dilation >= 1, padding, and group >= 1 (including depthwise)
        # across DT_F16 / DT_BF16 / DT_F32 activations via `matmul_tc_typed_dev` and compact weights!
        if x_half and w_dt != x_dt:
            return Tensor()
        var is_conv1d = (x.rank() == 3 and w.rank() == 3)
        var is_conv2d = (x.rank() == 4 and w.rank() == 4)
        if not is_conv1d and not is_conv2d:
            return Tensor()
        if node.attr_s("auto_pad").byte_length() > 0 and node.attr_s("auto_pad") != "NOTSET":
            return Tensor()
        var group = node.attr_i("group", 1)
        if group < 1:
            return Tensor()
        var batch = x.shape[0]
        var cin = x.shape[1]
        var cout = w.shape[0]
        var cin_g = w.shape[1]
        if batch <= 0 or cin <= 0 or cout <= 0 or cin_g <= 0:
            return Tensor()
        if cin_g * group != cin or cout % group != 0:
            return Tensor()
        var cout_g = cout // group

        var strides = node.attr_ints("strides")
        var pads = node.attr_ints("pads")
        var dils = node.attr_ints("dilations")

        var bi = self._in(k, 2)
        var bias = 0
        var bias_key = 0
        var bias_tmp = List[Float32]()
        if bi >= 0:
            if bi >= len(self.values) or not self.static_value[bi]:
                return Tensor()
            ref bv = self.values[bi]
            if (bv.dtype != DT_F32 and bv.dtype != DT_F16 and bv.dtype != DT_BF16) or not bv.has_valid_storage() or bv.rank() != 1 or bv.shape[0] != cout:
                return Tensor()
            if bv.dtype == DT_F32:
                bias = bv.fptr()
            else:
                bias_tmp = List[Float32](length=cout, fill=0.0)
                var baddr = bv.raw_ptr()
                for bi_i in range(cout):
                    bias_tmp[bi_i] = _read_compact_elem(baddr, bv.dtype, Float32(1.0), 0, bi_i)
                bias = Int(bias_tmp.unsafe_ptr())
            bias_key = bi * 4 + 2

        var w_raw = w.raw_ptr()
        var w_fp = w.fptr()
        var w_sc = w.scale
        var w_zp = w.zero_point
        var x_src_host = x.raw_ptr() if x_half else x.fptr()
        var bpe = dtype_byte_size(x_dt)

        if is_conv1d:
            var stride = strides[0] if len(strides) > 0 else 1
            var pad0 = pads[0] if len(pads) > 0 else 0
            var pad1 = pads[1] if len(pads) > 1 else 0
            var dil = dils[0] if len(dils) > 0 else 1
            var t_in = x.shape[2]
            var kw = w.shape[2]
            if stride < 1 or pad0 < 0 or pad1 < 0 or dil < 1 or kw < 1 or t_in < 0:
                return Tensor()
            if kw - 1 > 0 and dil > 0x7FFFFFFF // (kw - 1):
                return Tensor()
            if t_in > 0x3FFFFFFF or pad0 > 0x3FFFFFFF or pad1 > 0x3FFFFFFF:
                return Tensor()
            var eff_kw = dil * (kw - 1) + 1
            var num_t = t_in + pad0 + pad1 - eff_kw
            if num_t < 0:
                return Tensor()
            var t_out = num_t // stride + 1
            if cin_g > 0x7FFFFFFF // kw or batch > 0x7FFFFFFF // t_out:
                return Tensor()
            var j_g = cin_g * kw
            var m_total = batch * t_out
            if numel_of([batch, cout, t_out]) < 0 or numel_of([group, m_total, j_g]) < 0 or numel_of([group, m_total, cout_g]) < 0:
                return Tensor()
            if m_total > MAX_RANGE_ELEMS // max(cin * kw, cout) or batch > MAX_RANGE_ELEMS // max(1, cout * t_out):
                return Tensor()

            var n_x = batch * cin * t_in
            var n_col = group * m_total * j_g
            var n_tmp = group * m_total * cout_g
            var n_out = batch * cout * t_out
            var sx_slot: Int
            var sx_temp = False
            if self.resident:
                sx_slot = self._dev_slot(xi)
            else:
                sx_slot = self.gpu.value().alloc_bytes(max(1, n_x * bpe))
                if n_x > 0:
                    self.gpu.value().upload_bytes(sx_slot, x_src_host, n_x * bpe)
                sx_temp = True
            var s_col = self.gpu.value().alloc_bytes(n_col * bpe)
            var s_tmp = self.gpu.value().alloc_bytes(n_tmp * bpe)

            # 1. Pure-Mojo `max.gpu` 1D im2col: `x[batch, cin, t_in] -> col[group, batch * t_out, cin_g * kw]`
            var im2col_grid = (n_col + _CONV1D_GPU_BLOCK - 1) // _CONV1D_GPU_BLOCK
            var sx_addr = Int(self.gpu.value().ptr_bytes(sx_slot))
            var scol_addr = Int(self.gpu.value().ptr_bytes(s_col))
            if x_dt == DT_F16:
                self.gpu.value().ctx.enqueue_function[_conv1d_im2col_gpu_kernel[DType.float16]](
                    Pointer[Float16, MutAnyOrigin](unsafe_from_address=sx_addr),
                    Pointer[Float16, MutAnyOrigin](unsafe_from_address=scol_addr),
                    Int32(batch), Int32(cin), Int32(cin_g), Int32(group),
                    Int32(t_in), Int32(t_out), Int32(kw), Int32(stride), Int32(pad0), Int32(dil),
                    grid_dim=im2col_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            elif x_dt == DT_BF16:
                self.gpu.value().ctx.enqueue_function[_conv1d_im2col_gpu_kernel[DType.bfloat16]](
                    Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sx_addr),
                    Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=scol_addr),
                    Int32(batch), Int32(cin), Int32(cin_g), Int32(group),
                    Int32(t_in), Int32(t_out), Int32(kw), Int32(stride), Int32(pad0), Int32(dil),
                    grid_dim=im2col_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            else:
                self.gpu.value().ctx.enqueue_function[_conv1d_im2col_gpu_kernel[DType.float32]](
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=sx_addr),
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=scol_addr),
                    Int32(batch), Int32(cin), Int32(cin_g), Int32(group),
                    Int32(t_in), Int32(t_out), Int32(kw), Int32(stride), Int32(pad0), Int32(dil),
                    grid_dim=im2col_grid, block_dim=_CONV1D_GPU_BLOCK,
                )

            # 2. Grouped GPU GEMM + fused bias epilogue
            self._gpu_conv_gemm_groups(
                wid, bi, x_dt, x_half, w_dt, w_compact, w_raw, w_fp, w_sc, w_zp,
                bias, bias_key, s_col, s_tmp, group, m_total, j_g, cout, cout_g,
            )
            var _ka_bt_conv = Int(Pointer(to=bias_tmp))
            _ = _ka_bt_conv

            # 3. GPU transpose epilogue: `tmp[group, batch * t_out, cout_g] -> out[batch, cout, t_out]`
            var tr_grid = (n_out + _CONV1D_GPU_BLOCK - 1) // _CONV1D_GPU_BLOCK
            var stmp_addr = Int(self.gpu.value().ptr_bytes(s_tmp))
            if self.resident:
                var outd = self._dev_out([batch, cout, t_out], x_dt)
                var sout_addr = Int(self.gpu.value().ptr_bytes(self._pend_slot()))
                if x_dt == DT_F16:
                    self.gpu.value().ctx.enqueue_function[_conv1d_transpose_gpu_kernel[DType.float16]](
                        Pointer[Float16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                        Pointer[Float16, MutAnyOrigin](unsafe_from_address=sout_addr),
                        Int32(batch), Int32(cout), Int32(cout_g), Int32(t_out),
                        grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                    )
                elif x_dt == DT_BF16:
                    self.gpu.value().ctx.enqueue_function[_conv1d_transpose_gpu_kernel[DType.bfloat16]](
                        Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                        Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sout_addr),
                        Int32(batch), Int32(cout), Int32(cout_g), Int32(t_out),
                        grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                    )
                else:
                    self.gpu.value().ctx.enqueue_function[_conv1d_transpose_gpu_kernel[DType.float32]](
                        Pointer[Float32, MutAnyOrigin](unsafe_from_address=stmp_addr),
                        Pointer[Float32, MutAnyOrigin](unsafe_from_address=sout_addr),
                        Int32(batch), Int32(cout), Int32(cout_g), Int32(t_out),
                        grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                    )
                self.gpu.value().release_bytes(s_tmp)
                self.gpu.value().release_bytes(s_col)
                if sx_temp:
                    self.gpu.value().release_bytes(sx_slot)
                self.gpu_conv1d_im2col_dispatches += 1
                return outd^

            var s_out = self.gpu.value().alloc_bytes(n_out * bpe)
            var sout_addr = Int(self.gpu.value().ptr_bytes(s_out))
            if x_dt == DT_F16:
                self.gpu.value().ctx.enqueue_function[_conv1d_transpose_gpu_kernel[DType.float16]](
                    Pointer[Float16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                    Pointer[Float16, MutAnyOrigin](unsafe_from_address=sout_addr),
                    Int32(batch), Int32(cout), Int32(cout_g), Int32(t_out),
                    grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            elif x_dt == DT_BF16:
                self.gpu.value().ctx.enqueue_function[_conv1d_transpose_gpu_kernel[DType.bfloat16]](
                    Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                    Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sout_addr),
                    Int32(batch), Int32(cout), Int32(cout_g), Int32(t_out),
                    grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            else:
                self.gpu.value().ctx.enqueue_function[_conv1d_transpose_gpu_kernel[DType.float32]](
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=stmp_addr),
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=sout_addr),
                    Int32(batch), Int32(cout), Int32(cout_g), Int32(t_out),
                    grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            self.gpu_conv1d_im2col_dispatches += 1
            if x_half:
                var out = Tensor()
                out.dtype = x_dt
                out.shape = [batch, cout, t_out]
                out.raw = List[UInt8](length=n_out * bpe, fill=0)
                self.gpu.value().download_bytes(s_out, Int(out.raw.unsafe_ptr()), n_out * bpe)
                self.gpu.value().release_bytes(s_out)
                self.gpu.value().release_bytes(s_tmp)
                self.gpu.value().release_bytes(s_col)
                if sx_temp:
                    self.gpu.value().release_bytes(sx_slot)
                out.f = List[Float32](length=n_out, fill=0.0)
                var raddr = Int(out.raw.unsafe_ptr())
                for ii in range(n_out):
                    out.f[ii] = _read_compact_elem(raddr, x_dt, Float32(1.0), 0, ii)
                return out^
            var out = Tensor.zeros([batch, cout, t_out])
            self.gpu.value().download_bytes(s_out, out.fptr(), n_out * 4)
            self.gpu.value().release_bytes(s_out)
            self.gpu.value().release_bytes(s_tmp)
            self.gpu.value().release_bytes(s_col)
            if sx_temp:
                self.gpu.value().release_bytes(sx_slot)
            return out^

        # Conv2d (rank 4): `[batch, cin, h_in, w_in]` with `(kH, kW)`, `(sH, sW)`, pads, dilations, `group >= 1`
        var h_in = x.shape[2]
        var w_in = x.shape[3]
        var kh = w.shape[2]
        var kw = w.shape[3]
        var sh = strides[0] if len(strides) >= 2 else 1
        var sw = strides[1] if len(strides) >= 2 else 1
        var pt = pads[0] if len(pads) >= 4 else 0
        var pl = pads[1] if len(pads) >= 4 else 0
        var pb = pads[2] if len(pads) >= 4 else 0
        var pr = pads[3] if len(pads) >= 4 else 0
        var dh = dils[0] if len(dils) >= 2 else 1
        var dw = dils[1] if len(dils) >= 2 else 1
        if sh < 1 or sw < 1 or pt < 0 or pl < 0 or pb < 0 or pr < 0 or dh < 1 or dw < 1 or kh < 1 or kw < 1 or h_in < 0 or w_in < 0:
            return Tensor()
        if (kh - 1 > 0 and dh > 0x7FFFFFFF // (kh - 1)) or (kw - 1 > 0 and dw > 0x7FFFFFFF // (kw - 1)):
            return Tensor()
        if h_in > 0x3FFFFFFF or w_in > 0x3FFFFFFF or pt > 0x3FFFFFFF or pb > 0x3FFFFFFF or pl > 0x3FFFFFFF or pr > 0x3FFFFFFF:
            return Tensor()
        var eff_kh = dh * (kh - 1) + 1
        var eff_kw = dw * (kw - 1) + 1
        var num_h = h_in + pt + pb - eff_kh
        var num_w = w_in + pl + pr - eff_kw
        if num_h < 0 or num_w < 0:
            return Tensor()
        var h_out = num_h // sh + 1
        var w_out = num_w // sw + 1
        if kh > 0x7FFFFFFF // kw or cin_g > 0x7FFFFFFF // (kh * kw):
            return Tensor()
        if h_out > 0x7FFFFFFF // w_out or batch > 0x7FFFFFFF // (h_out * w_out):
            return Tensor()
        var j_g = cin_g * kh * kw
        var hw_out = h_out * w_out
        var m_total = batch * hw_out
        if numel_of([batch, cout, h_out, w_out]) < 0 or numel_of([group, m_total, j_g]) < 0 or numel_of([group, m_total, cout_g]) < 0:
            return Tensor()
        if m_total > MAX_RANGE_ELEMS // max(cin * kh * kw, cout) or batch > MAX_RANGE_ELEMS // max(1, cout * hw_out):
            return Tensor()

        var n_x = batch * cin * h_in * w_in
        var n_col = group * m_total * j_g
        var n_tmp = group * m_total * cout_g
        var n_out = batch * cout * hw_out
        var sx_slot: Int
        var sx_temp = False
        if self.resident:
            sx_slot = self._dev_slot(xi)
        else:
            sx_slot = self.gpu.value().alloc_bytes(max(1, n_x * bpe))
            if n_x > 0:
                self.gpu.value().upload_bytes(sx_slot, x_src_host, n_x * bpe)
            sx_temp = True
        var s_col = self.gpu.value().alloc_bytes(n_col * bpe)
        var s_tmp = self.gpu.value().alloc_bytes(n_tmp * bpe)

        # 1. Pure-Mojo `max.gpu` 2D im2col: `x[batch, cin, h_in, w_in] -> col[group, batch * h_out * w_out, cin_g * kh * kw]`
        var im2col_grid = (n_col + _CONV1D_GPU_BLOCK - 1) // _CONV1D_GPU_BLOCK
        var sx_addr = Int(self.gpu.value().ptr_bytes(sx_slot))
        var scol_addr = Int(self.gpu.value().ptr_bytes(s_col))
        if x_dt == DT_F16:
            self.gpu.value().ctx.enqueue_function[_conv2d_im2col_gpu_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=sx_addr),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=scol_addr),
                Int32(batch), Int32(cin), Int32(cin_g), Int32(group),
                Int32(h_in), Int32(w_in), Int32(h_out), Int32(w_out),
                Int32(kh), Int32(kw), Int32(sh), Int32(sw), Int32(pt), Int32(pl), Int32(dh), Int32(dw),
                grid_dim=im2col_grid, block_dim=_CONV1D_GPU_BLOCK,
            )
        elif x_dt == DT_BF16:
            self.gpu.value().ctx.enqueue_function[_conv2d_im2col_gpu_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sx_addr),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=scol_addr),
                Int32(batch), Int32(cin), Int32(cin_g), Int32(group),
                Int32(h_in), Int32(w_in), Int32(h_out), Int32(w_out),
                Int32(kh), Int32(kw), Int32(sh), Int32(sw), Int32(pt), Int32(pl), Int32(dh), Int32(dw),
                grid_dim=im2col_grid, block_dim=_CONV1D_GPU_BLOCK,
            )
        else:
            self.gpu.value().ctx.enqueue_function[_conv2d_im2col_gpu_kernel[DType.float32]](
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=sx_addr),
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=scol_addr),
                Int32(batch), Int32(cin), Int32(cin_g), Int32(group),
                Int32(h_in), Int32(w_in), Int32(h_out), Int32(w_out),
                Int32(kh), Int32(kw), Int32(sh), Int32(sw), Int32(pt), Int32(pl), Int32(dh), Int32(dw),
                grid_dim=im2col_grid, block_dim=_CONV1D_GPU_BLOCK,
            )

        # 2. Grouped GPU GEMM + fused bias epilogue
        self._gpu_conv_gemm_groups(
            wid, bi, x_dt, x_half, w_dt, w_compact, w_raw, w_fp, w_sc, w_zp,
            bias, bias_key, s_col, s_tmp, group, m_total, j_g, cout, cout_g,
        )
        var _ka_bt_conv2d = Int(Pointer(to=bias_tmp))
        _ = _ka_bt_conv2d

        # 3. GPU transpose epilogue: `tmp[group, batch * h_out * w_out, cout_g] -> out[batch, cout, h_out, w_out]`
        var tr_grid = (n_out + _CONV1D_GPU_BLOCK - 1) // _CONV1D_GPU_BLOCK
        var stmp_addr = Int(self.gpu.value().ptr_bytes(s_tmp))
        if self.resident:
            var outd = self._dev_out([batch, cout, h_out, w_out], x_dt)
            var sout_addr = Int(self.gpu.value().ptr_bytes(self._pend_slot()))
            if x_dt == DT_F16:
                self.gpu.value().ctx.enqueue_function[_conv2d_transpose_gpu_kernel[DType.float16]](
                    Pointer[Float16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                    Pointer[Float16, MutAnyOrigin](unsafe_from_address=sout_addr),
                    Int32(batch), Int32(cout), Int32(cout_g), Int32(h_out), Int32(w_out),
                    grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            elif x_dt == DT_BF16:
                self.gpu.value().ctx.enqueue_function[_conv2d_transpose_gpu_kernel[DType.bfloat16]](
                    Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                    Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sout_addr),
                    Int32(batch), Int32(cout), Int32(cout_g), Int32(h_out), Int32(w_out),
                    grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            else:
                self.gpu.value().ctx.enqueue_function[_conv2d_transpose_gpu_kernel[DType.float32]](
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=stmp_addr),
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=sout_addr),
                    Int32(batch), Int32(cout), Int32(cout_g), Int32(h_out), Int32(w_out),
                    grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
                )
            self.gpu.value().release_bytes(s_tmp)
            self.gpu.value().release_bytes(s_col)
            if sx_temp:
                self.gpu.value().release_bytes(sx_slot)
            self.gpu_conv2d_im2col_dispatches += 1
            return outd^

        var s_out = self.gpu.value().alloc_bytes(n_out * bpe)
        var sout_addr = Int(self.gpu.value().ptr_bytes(s_out))
        if x_dt == DT_F16:
            self.gpu.value().ctx.enqueue_function[_conv2d_transpose_gpu_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=sout_addr),
                Int32(batch), Int32(cout), Int32(cout_g), Int32(h_out), Int32(w_out),
                grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
            )
        elif x_dt == DT_BF16:
            self.gpu.value().ctx.enqueue_function[_conv2d_transpose_gpu_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=stmp_addr),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sout_addr),
                Int32(batch), Int32(cout), Int32(cout_g), Int32(h_out), Int32(w_out),
                grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
            )
        else:
            self.gpu.value().ctx.enqueue_function[_conv2d_transpose_gpu_kernel[DType.float32]](
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=stmp_addr),
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=sout_addr),
                Int32(batch), Int32(cout), Int32(cout_g), Int32(h_out), Int32(w_out),
                grid_dim=tr_grid, block_dim=_CONV1D_GPU_BLOCK,
            )
        self.gpu_conv2d_im2col_dispatches += 1
        if x_half:
            var out = Tensor()
            out.dtype = x_dt
            out.shape = [batch, cout, h_out, w_out]
            out.raw = List[UInt8](length=n_out * bpe, fill=0)
            self.gpu.value().download_bytes(s_out, Int(out.raw.unsafe_ptr()), n_out * bpe)
            self.gpu.value().release_bytes(s_out)
            self.gpu.value().release_bytes(s_tmp)
            self.gpu.value().release_bytes(s_col)
            if sx_temp:
                self.gpu.value().release_bytes(sx_slot)
            out.f = List[Float32](length=n_out, fill=0.0)
            var raddr = Int(out.raw.unsafe_ptr())
            for ii in range(n_out):
                out.f[ii] = _read_compact_elem(raddr, x_dt, Float32(1.0), 0, ii)
            return out^
        var out = Tensor.zeros([batch, cout, h_out, w_out])
        self.gpu.value().download_bytes(s_out, out.fptr(), n_out * 4)
        self.gpu.value().release_bytes(s_out)
        self.gpu.value().release_bytes(s_tmp)
        self.gpu.value().release_bytes(s_col)
        if sx_temp:
            self.gpu.value().release_bytes(sx_slot)
        return out^

    def _gpu_conv_gemm_groups(
        mut self,
        wid: Int,
        bi: Int,
        x_dt: Int,
        x_half: Bool,
        w_dt: Int,
        w_compact: Bool,
        w_raw: Int,
        w_fp: Int,
        w_sc: Float32,
        w_zp: Int,
        bias: Int,
        bias_key: Int,
        s_col: Int,
        s_tmp: Int,
        group: Int,
        m_total: Int,
        j_g: Int,
        cout: Int,
        cout_g: Int,
    ) raises:
        """Dispatches grouped im2col GEMM `s_col[group, m_total, j_g] @ W[group, cout_g, j_g]^T + bias`
        into `s_tmp[group, m_total, cout_g]` across `DT_F16`/`DT_BF16`/`DT_F32` and compact weights (`#083`)."""
        var has_b = bias != 0
        var use_tc_conv = self.use_tensor_cores or (m_total >= 16 and j_g >= 16 and cout_g >= 16)
        var bpe = dtype_byte_size(x_dt)
        var scol_addr = Int(self.gpu.value().ptr_bytes(s_col))
        var stmp_addr = Int(self.gpu.value().ptr_bytes(s_tmp))

        if x_half or (not w_compact and use_tc_conv):
            var wkey = wid * 4 + (1 if x_half else 3)
            var w_src = w_raw if x_half else w_fp
            var wb_slot = self.gpu.value().weight_typed_slot(wkey, x_dt, w_src, cout, j_g)
            var pb = self.gpu.value().wptr(self.gpu.value().weight(bias_key, bias, 1, cout, False)) if has_b else self.gpu.value().ptr_as_fp_bytes(wb_slot)
            if group == 1:
                self.gpu.value().matmul_tc_typed_dev[True](
                    x_dt, s_col, wb_slot, s_tmp, pb, has_b, m_total, j_g, cout_g
                )
            else:
                var wb_base = Int(self.gpu.value().ptr_bytes(wb_slot))
                for g in range(group):
                    var col_g = self.gpu.value().alloc_external_typed_slot(
                        scol_addr + g * m_total * j_g * bpe, m_total * j_g, x_dt
                    )
                    var wb_g = self.gpu.value().alloc_external_typed_slot(
                        wb_base + g * cout_g * j_g * bpe, cout_g * j_g, x_dt
                    )
                    var tmp_g = self.gpu.value().alloc_external_typed_slot(
                        stmp_addr + g * m_total * cout_g * bpe, m_total * cout_g, x_dt
                    )
                    var pb_g = pb.unsafe_offset(g * cout_g) if has_b else pb
                    self.gpu.value().matmul_tc_typed_dev[True](
                        x_dt, col_g, wb_g, tmp_g, pb_g, has_b, m_total, j_g, cout_g
                    )
                    self.gpu.value().unbind_external(tmp_g)
                    self.gpu.value().unbind_external(wb_g)
                    self.gpu.value().unbind_external(col_g)
        elif w_compact:
            var w_bpe = dtype_byte_size(w_dt)
            if group == 1:
                var wkey = wid * 4 + 1
                var widx: Int
                if w_dt == DT_F16:
                    widx = self.gpu.value().weight_f16(wkey, w_raw, cout, j_g)
                elif w_dt == DT_BF16:
                    widx = self.gpu.value().weight_bf16(wkey, w_raw, cout, j_g)
                else:
                    widx = self.gpu.value().weight_i8(wkey, w_raw, cout, j_g, w_sc, w_zp)
                self.gpu.value().matmul_compact_dev(
                    w_dt,
                    self.gpu.value().ptr_as_fp_bytes(s_col),
                    widx,
                    self.gpu.value().ptr_as_fp_bytes(s_tmp),
                    m_total,
                    j_g,
                    cout_g,
                    True,
                    bias,
                    bias_key,
                    use_tc_conv,
                )
            else:
                for g in range(group):
                    var wkey_g = (5 << 40) + wid * 65536 + g
                    var wsrc_g = w_raw + g * cout_g * j_g * w_bpe
                    var widx_g: Int
                    if w_dt == DT_F16:
                        widx_g = self.gpu.value().weight_f16(wkey_g, wsrc_g, cout_g, j_g)
                    elif w_dt == DT_BF16:
                        widx_g = self.gpu.value().weight_bf16(wkey_g, wsrc_g, cout_g, j_g)
                    else:
                        widx_g = self.gpu.value().weight_i8(wkey_g, wsrc_g, cout_g, j_g, w_sc, w_zp)
                    var b_g = (bias + g * cout_g * 4) if has_b else 0
                    var bkey_g = ((6 << 40) + bi * 65536 + g) if has_b else 0
                    self.gpu.value().matmul_compact_dev(
                        w_dt,
                        FP(unsafe_from_address=scol_addr + g * m_total * j_g * 4),
                        widx_g,
                        FP(unsafe_from_address=stmp_addr + g * m_total * cout_g * 4),
                        m_total,
                        j_g,
                        cout_g,
                        True,
                        b_g,
                        bkey_g,
                        use_tc_conv,
                    )
        else:
            if group == 1:
                var widx = self.gpu.value().weight(wid * 4 + 1, w_fp, cout, j_g, True)
                self.gpu.value().matmul_dev(
                    self.gpu.value().ptr_as_fp_bytes(s_col),
                    widx,
                    self.gpu.value().ptr_as_fp_bytes(s_tmp),
                    bias,
                    bias_key,
                    m_total,
                    j_g,
                    cout_g,
                )
            else:
                for g in range(group):
                    var wkey_g = (4 << 40) + wid * 65536 + g
                    var widx_g = self.gpu.value().weight(wkey_g, w_fp + g * cout_g * j_g * 4, cout_g, j_g, True)
                    var b_g = (bias + g * cout_g * 4) if has_b else 0
                    var bkey_g = ((6 << 40) + bi * 65536 + g) if has_b else 0
                    self.gpu.value().matmul_dev(
                        FP(unsafe_from_address=scol_addr + g * m_total * j_g * 4),
                        widx_g,
                        FP(unsafe_from_address=stmp_addr + g * m_total * cout_g * 4),
                        b_g,
                        bkey_g,
                        m_total,
                        j_g,
                        cout_g,
                    )

    def enable_tensor_cores(mut self, enable: Bool = True):
        """Force mixed-precision Tensor-Core `mma` routing for all GPU MatMul/Gemm/Conv1d nodes (F32/F16/BF16/I8)."""
        self.use_tensor_cores = enable

    def bind_shared_buffer(mut self, buf: SharedGpuBuffer) raises -> Int:
        """Bind a zero-copy or typed `SharedGpuBuffer` (e.g., from `SharedGpuBuffer.from_vulkan_typed`)
        into this model's `GpuMatmul` external slot table and return the allocated slot ID."""
        if not self.gpu:
            raise Error("OnnxModel.bind_shared_buffer: GPU backend is not active")
        return buf.alloc_matmul_slot(self.gpu.value())

    def alloc_vulkan_shared_typed_buffer(
        mut self,
        mut vk: VulkanGpu,
        num_elements: Int,
        dtype: Int,
        try_zero_copy: Bool = True,
        require_zero_copy: Bool = False,
    ) raises -> Tuple[SharedGpuBuffer, Int]:
        """Allocate a Vulkan<->MAX typed (`DT_F16`/`DT_BF16`/`DT_F32`/`DT_U32`) buffer via
        `SharedGpuBuffer.from_vulkan_typed` sharing this model's MAX `DeviceContext`, and bind it
        into `GpuMatmul`'s external slot table (`#083`)."""
        if not self.gpu:
            raise Error("OnnxModel.alloc_vulkan_shared_typed_buffer: GPU backend is not active")
        var buf = SharedGpuBuffer.from_vulkan_typed(
            vk,
            num_elements,
            dtype,
            try_zero_copy=try_zero_copy,
            try_max_gpu=True,
            shared_ctx=Optional[DeviceContext](self.gpu.value().ctx),
            require_zero_copy=require_zero_copy,
        )
        var slot = self.bind_shared_buffer(buf)
        return (buf^, slot)

    def import_shared_image_fd(
        mut self,
        fd: Int,
        alloc_bytes: Int,
        width: Int,
        height: Int,
        channels: Int = 4,
        dtype: Int = DT_F16,
        num_levels: Int = 1,
        dedicated: Bool = True,
    ) -> Tuple[SharedGpuImage, Int]:
        """Import an exported Vulkan `VkImage` opaque FD via `SharedGpuImage.from_external_fd`
        and bind its CUDA/HIP mipmapped array handle into `GpuMatmul` when GPU is active."""
        var img = SharedGpuImage.from_external_fd(
            fd, alloc_bytes, width, height, channels, dtype, num_levels, dedicated
        )
        var slot = -1
        if self.gpu:
            slot = self.gpu.value().alloc_external_image_slot(
                img.ext_mem_handle,
                img.mipmapped_array_handle,
                img.level0_array_handle,
                img.width,
                img.height,
                img.dtype,
                img.surface_object_handle,
            )
        return (img^, slot)

    def input_names(self) -> List[String]:
        var out = List[String]()
        for k in self.input_ids:
            out.append(self.names[k])
        return out^

    def output_names(self) -> List[String]:
        var out = List[String]()
        for k in self.output_ids:
            out.append(self.names[k])
        return out^

    def set_input(mut self, name: String, var t: Tensor) raises:
        var found = self.ids.get(name)
        if not found:
            raise Error("ONNX: no input named " + name)
        if self.gpu:
            self._drop_slot(found.value())
        self.values[found.value()] = t^

    def output(self, name: String) raises -> Tensor:
        var found = self.ids.get(name)
        if not found:
            raise Error("ONNX: no output named " + name)
        return self.values[found.value()].copy()

    def has(self, name: String) -> Bool:
        return name in self.ids

    def weight(self, name: String) raises -> Tensor:
        """A named initializer or value without copying a mapped one (a weights-only model's
        tensors are borrowed from the file mapping)."""
        var found = self.ids.get(name)
        if not found:
            raise Error("ONNX: no tensor named " + name + " in " + self.path)
        ref t = self.values[found.value()]
        if t.ext != 0:
            return t.reshaped(t.shape.copy())
        return t.copy()

    def run(mut self) raises:
        var trace = self.trace_path.byte_length() > 0
        var lines = String()
        self.resident = Bool(self.gpu) and self.keep_on_gpu and not trace
        if self.gpu:
            self._grow_slots()
        for k in range(len(self.nodes)):
            if len(self.fuse) == len(self.nodes) and (self.fuse[k] == 1 or (self.fuse[k] == 4 and self.gpu)):
                continue
            var outs: List[Tensor]
            self.pend_slot.clear()
            self.pend_dtype.clear()
            self.pend_host.clear()
            var t0 = perf_counter_ns() if self.profiling else 0
            try:
                outs = self._exec(k)
            except e:
                raise Error("ONNX: node " + self.nodes[k].name + " (" + self.nodes[k].op_type + "): " + String(e))
            if self.profiling:
                if self.gpu:
                    self.gpu.value().sync()
                var key = self.nodes[k].op_type
                if len(self.fuse) == len(self.nodes):
                    if self.fuse[k] == 2:
                        key = "Attention(fused)"
                    elif self.fuse[k] == 3 and self.gpu:
                        key = "GatherMatMul(fused)"
                if (key == "Add" or key == "Mul" or key == "MatMul" or key == "Gather") \
                        and len(self.nodes[k].inputs) >= 2 and self.nodes[k].inputs[0] >= 0 and self.nodes[k].inputs[1] >= 0:
                    key += " " + shape_str(self.values[self.nodes[k].inputs[0]].shape) + shape_str(self.values[self.nodes[k].inputs[1]].shape)
                var dt = Int(perf_counter_ns() - t0)
                self.profile[key] = self.profile.get(key).or_else(0) + dt
            var j = len(outs) - 1
            while j >= 0:
                var t = outs.pop()
                var ps = self.pend_slot[j] if j < len(self.pend_slot) else -1
                var pdt = self.pend_dtype[j] if j < len(self.pend_dtype) else DT_F32
                if j < len(self.nodes[k].outputs) and self.nodes[k].outputs[j] >= 0:
                    var v = self.nodes[k].outputs[j]
                    if trace:
                        lines += _trace_line(self.names[v], t)
                    if self.gpu:
                        self._drop_slot(v)
                    self.values[v] = t^
                    if ps >= 0:
                        self.dslot[v] = ps
                        self.dslot_dtype[v] = pdt
                        self.host_ok[v] = self.pend_host[j]
                elif ps >= 0:
                    self.gpu.value().release_bytes(ps)
                j -= 1
            for ii in range(len(self.nodes[k].inputs)):
                var v = self.nodes[k].inputs[ii]
                if v >= 0 and self.last_use[v] == k and not self.static_value[v]:
                    self.values[v].clear()
                    if self.gpu:
                        self._drop_slot(v)
        if self.gpu:
            for v in self.output_ids:
                self._ensure_host(v)
        if trace:
            var bytes = List[UInt8](lines.as_bytes())
            _ = write_bytes(self.trace_path, bytes)

    def _shape_only(self, k: Int) raises -> List[Int]:
        """Output shape of a Reshape / Unsqueeze / Squeeze / Flatten / Identity / Cast node."""
        ref node = self.nodes[k]
        ref x = self.values[node.inputs[0]]
        var op = node.op
        var s = List[Int]()
        if op == OP_RESHAPE:
            var want = self.values[self._req_in(k, 1)].int_list()
            var allowzero = node.attr_i("allowzero", 0) != 0
            var infer = -1
            var known = 1
            for d in range(len(want)):
                var v = want[d]
                if v == 0 and not allowzero:
                    if d >= x.rank():
                        raise Error("Reshape: 0 dim at index " + String(d) + " exceeds input rank " + String(x.rank()))
                    v = x.shape[d]
                if v == -1:
                    if infer >= 0:
                        raise Error("Reshape: multiple -1 dimensions")
                    infer = d
                    s.append(1)
                elif v < -1:
                    raise Error("Reshape: invalid negative dimension " + String(v))
                else:
                    s.append(v)
                    if v > 0 and known > 0x7FFFFFFFFFFFFFFF // v:
                        raise Error("Reshape: shape overflow")
                    known *= v
            if infer >= 0:
                if known == 0 or x.numel() % known != 0:
                    raise Error("Reshape " + shape_str(x.shape) + " -> " + shape_str(want))
                s[infer] = x.numel() // known
            if numel_of(s) != x.numel():
                raise Error("Reshape " + shape_str(x.shape) + " -> " + shape_str(s))
        elif op == OP_UNSQUEEZE:
            var axes = node.attr_ints("axes")
            if self._in(k, 1) >= 0:
                axes = self.values[self._in(k, 1)].int_list()
            elif not axes:
                raise Error("Unsqueeze needs axes")
            var r = x.rank() + len(axes)
            var ins = List[Bool](length=r, fill=False)
            for a in axes:
                var na = norm_axis(a, r)
                if na < 0 or na >= r:
                    raise Error("Unsqueeze: axis " + String(a) + " out of range for rank " + String(r))
                if ins[na]:
                    raise Error("Unsqueeze: duplicate axis " + String(a))
                ins[na] = True
            var src = 0
            for d in range(r):
                if ins[d]:
                    s.append(1)
                else:
                    s.append(x.shape[src])
                    src += 1
        elif op == OP_SQUEEZE:
            var axes = node.attr_ints("axes")
            var ai = self._in(k, 1)
            if ai >= 0:
                axes = self.values[ai].int_list()
            var seen = List[Bool](length=x.rank(), fill=False)
            for a in axes:
                var na = norm_axis(a, x.rank())
                if na < 0 or na >= x.rank():
                    raise Error("Squeeze: axis " + String(a) + " out of range for rank " + String(x.rank()))
                if seen[na]:
                    raise Error("Squeeze: duplicate axis " + String(a))
                if x.shape[na] != 1:
                    raise Error("Squeeze: axis " + String(a) + " has size " + String(x.shape[na]) + " != 1")
                seen[na] = True
            for d in range(x.rank()):
                var drop = (x.shape[d] == 1) if len(axes) == 0 else seen[d]
                if not drop:
                    s.append(x.shape[d])
        elif op == OP_FLATTEN:
            var axis = norm_axis(node.attr_i("axis", 1), x.rank())
            if axis < 0 or axis > x.rank():
                raise Error("Flatten: axis out of range")
            var a = 1
            for d in range(axis):
                a *= x.shape[d]
            s.append(a)
            s.append(x.numel() // a if a > 0 else 0)
        else:
            s = x.shape.copy()
        return s^

    def _in(self, k: Int, j: Int) -> Int:
        """Value id of input j of node k, or -1 if it is absent."""
        if j < 0 or j >= len(self.nodes[k].inputs):
            return -1
        return self.nodes[k].inputs[j]

    def _req_in(self, k: Int, j: Int) raises -> Int:
        """Value id of required input j of node k, raising if absent or out of range."""
        var idx = self._in(k, j)
        if idx < 0 or idx >= len(self.values):
            raise Error("ONNX: missing required input " + String(j))
        return idx

    def _exec(mut self, k: Int) raises -> List[Tensor]:
        var out = List[Tensor]()
        var op0 = self.nodes[k].op
        var has_fuse = len(self.fuse) == len(self.nodes)
        if self.gpu and op0 == OP_MATMUL and has_fuse and self.fuse[k] == 3:
            out.append(self._gpu_gather_matmul(k))
            return out^
        if self.gpu and (op0 == OP_MATMUL or op0 == OP_GEMM or op0 == OP_CONV or op0 == OP_CONV2D):
            var g = self._gpu_product(k)
            if len(g.shape) > 0:
                out.append(g^)
                return out^
        if self.gpu and (op0 == OP_MATMUL_NBITS or op0 == OP_QLINEAR_MATMUL):
            var gq = self._gpu_quantized_matmul(k)
            if len(gq.shape) > 0:
                out.append(gq^)
                return out^
        var in0_opt = self.nodes[k].inputs[0] if len(self.nodes[k].inputs) > 0 else -1
        var cast_noop = (
            op0 == OP_CAST
            and in0_opt >= 0
            and in0_opt < len(self.values)
            and self.values[in0_opt].dtype == self.nodes[k].attr_i("to", DT_F32)
            and (not self._on_gpu(in0_opt) or self._slot_dtype(in0_opt) == self.nodes[k].attr_i("to", DT_F32))
        )
        if in0_opt >= 0 and in0_opt < len(self.values) and self.last_use[in0_opt] == k \
                and not self.static_value[in0_opt] and self.values[in0_opt].ext == 0 \
                and (op0 == OP_RESHAPE or op0 == OP_UNSQUEEZE or op0 == OP_SQUEEZE or op0 == OP_FLATTEN
                     or op0 == OP_IDENTITY or cast_noop):
            if self.resident and len(self.nodes[k].inputs) > 1 and self.nodes[k].inputs[1] >= 0:
                self._ensure_host(self.nodes[k].inputs[1])
            var shape = self._shape_only(k)
            if self._on_gpu(in0_opt):
                # the device buffer moves with the value
                self.pend_slot.append(self.dslot[in0_opt])
                self.pend_dtype.append(self.dslot_dtype[in0_opt])
                self.pend_host.append(self.host_ok[in0_opt])
                self.dslot[in0_opt] = -1
                self.dslot_dtype[in0_opt] = DT_F32
                self.host_ok[in0_opt] = True
            self.values.append(Tensor())
            self.values.swap_elements(in0_opt, len(self.values) - 1)
            var t = self.values.pop()
            t.shape = shape^
            out.append(t^)
            return out^
        if op0 == OP_EINSUM and has_fuse and self.fuse[k] == 2 and self.gpu:
            var g = self._gpu_attention(k)
            if g.rank() > 0:
                out.append(g^)
                return out^
        if self.resident:
            var ge = self._gpu_elementwise(k)
            if ge.rank() > 0:
                if op0 == OP_SPLIT:
                    for j in range(len(self.split_outs)):
                        out.append(self.split_outs[j].copy())
                    self.split_outs = List[Tensor]()
                    return out^
                out.append(ge^)
                return out^
            # CPU op: bring its device-resident inputs back first (Shape reads only the shape)
            if op0 != OP_SHAPE:
                for j in range(len(self.nodes[k].inputs)):
                    self._ensure_host(self.nodes[k].inputs[j])
            if has_fuse and self.fuse[k] == 2:
                self._ensure_host(self.fuse_q[k])
                self._ensure_host(self.fuse_k[k])
        if self._is_ext(k):
            return self._exec_ext(k)
        ref node = self.nodes[k]
        var op = node.op
        if op == OP_EINSUM and has_fuse and self.fuse[k] == 2:
            var att = fused_attention(self.pool, self.values[self.fuse_q[k]], self.values[self.fuse_k[k]],
                                      self.values[self._req_in(k, 1)], self.fuse_scale[k])
            if att.rank() == 0:
                raise Error("fused attention: unsupported operand shapes")
            out.append(att^)
            return out^
        if op == OP_CONCAT:
            var xs = List[Tensor]()
            for v in node.inputs:
                if v >= 0 and v < len(self.values) and (self.values[v].numel() > 0 or len(node.inputs) == 1):
                    xs.append(self.values[v].copy())
            if len(xs) == 0:
                raise Error("ONNX: Concat missing valid inputs")
            out.append(concat(xs, node.attr_i("axis", 0)))
            return out^
        var in0 = self._req_in(k, 0)
        ref x = self.values[in0]
        if op >= OP_BINARY:
            var code = op - OP_BINARY
            var acc = binary(code, x, self.values[self._req_in(k, 1)])
            for j in range(2, len(node.inputs)):
                acc = binary(code, acc, self.values[self._req_in(k, j)])
            out.append(acc^)
        elif op >= OP_UNARY:
            out.append(unary(op - OP_UNARY, x, node.attr_f("alpha", 0.01)))
        elif op == OP_SPLIT:
            var axis = norm_axis(node.attr_i("axis", 0), x.rank())
            var count = len(node.outputs)
            if axis < 0 or axis >= x.rank() or count < 1:
                raise Error("Split: invalid axis or output count")
            var sizes = node.attr_ints("split")
            if len(node.inputs) > 1 and node.inputs[1] >= 0:
                sizes = self.values[node.inputs[1]].int_list()
            if len(sizes) == 0:
                if node.attr_i("num_outputs", 0) != 0:
                    if node.attr_i("num_outputs", 0) != count:
                        raise Error("Split: num_outputs mismatches graph outputs")
                    var dim = x.shape[axis]
                    var base = dim // count
                    var rem = dim % count
                    sizes = List[Int](capacity=count)
                    for si in range(count):
                        sizes.append(base + 1 if si < rem else base)
                elif x.shape[axis] % count != 0:
                    raise Error("Split: uneven chunks require explicit sizes")
                else:
                    sizes = List[Int](length=count, fill=x.shape[axis] // count)
            if len(sizes) != count:
                raise Error("Split: incorrect number of sizes")
            var start = 0
            for size in sizes:
                if size < 0 or size > x.shape[axis] - start:
                    raise Error("Split: size out of bounds")
                out.append(slice(x, [start], [start + size], [axis], [1]))
                start += size
            if start != x.shape[axis]:
                raise Error("Split: sizes do not cover the input")
        elif op == OP_SHAPE:
            var s = List[Int]()
            for d in x.shape:
                s.append(d)
            out.append(Tensor.ints(DT_I64, [len(s)], s^))
        elif op == OP_UNSQUEEZE:
            var axes = node.attr_ints("axes")
            if self._in(k, 1) >= 0:
                axes = self.values[self._in(k, 1)].int_list()
            elif not axes:
                raise Error("Unsqueeze needs axes")
            var r = x.rank() + len(axes)
            var ins = List[Bool](length=r, fill=False)
            for a in axes:
                var na = norm_axis(a, r)
                if na < 0 or na >= r:
                    raise Error("Unsqueeze: axis " + String(a) + " out of range for rank " + String(r))
                if ins[na]:
                    raise Error("Unsqueeze: duplicate axis " + String(a))
                ins[na] = True
            var s = List[Int]()
            var src = 0
            for d in range(r):
                if ins[d]:
                    s.append(1)
                else:
                    s.append(x.shape[src])
                    src += 1
            out.append(x.reshaped(s^))
        elif op == OP_SQUEEZE:
            var axes = node.attr_ints("axes")
            var ai = self._in(k, 1)
            if ai >= 0:
                axes = self.values[ai].int_list()
            var seen = List[Bool](length=x.rank(), fill=False)
            for a in axes:
                var na = norm_axis(a, x.rank())
                if na < 0 or na >= x.rank():
                    raise Error("Squeeze: axis " + String(a) + " out of range for rank " + String(x.rank()))
                if seen[na]:
                    raise Error("Squeeze: duplicate axis " + String(a))
                if x.shape[na] != 1:
                    raise Error("Squeeze: axis " + String(a) + " has size " + String(x.shape[na]) + " != 1")
                seen[na] = True
            var s = List[Int]()
            for d in range(x.rank()):
                var drop = (x.shape[d] == 1) if len(axes) == 0 else seen[d]
                if not drop:
                    s.append(x.shape[d])
            out.append(x.reshaped(s^))
        elif op == OP_RESHAPE:
            var want = self.values[self._req_in(k, 1)].int_list()
            var allowzero = node.attr_i("allowzero", 0) != 0
            var s = List[Int]()
            var infer = -1
            var known = 1
            for d in range(len(want)):
                var v = want[d]
                if v == 0 and not allowzero:
                    if d >= x.rank():
                        raise Error("Reshape: 0 dim at index " + String(d) + " exceeds input rank " + String(x.rank()))
                    v = x.shape[d]
                if v == -1:
                    if infer >= 0:
                        raise Error("Reshape: multiple -1 dimensions")
                    infer = d
                    s.append(1)
                elif v < -1:
                    raise Error("Reshape: invalid negative dimension " + String(v))
                else:
                    s.append(v)
                    if v > 0 and known > 0x7FFFFFFFFFFFFFFF // v:
                        raise Error("Reshape: shape overflow")
                    known *= v
            if infer >= 0:
                if known == 0 or x.numel() % known != 0:
                    raise Error("Reshape " + shape_str(x.shape) + " -> " + shape_str(want))
                s[infer] = x.numel() // known
            if numel_of(s) != x.numel():
                raise Error("Reshape " + shape_str(x.shape) + " -> " + shape_str(s))
            out.append(x.reshaped(s^))
        elif op == OP_FLATTEN:
            var axis = norm_axis(node.attr_i("axis", 1), x.rank())
            if axis < 0 or axis > x.rank():
                raise Error("Flatten: axis out of range")
            var a = 1
            for d in range(axis):
                a *= x.shape[d]
            out.append(x.reshaped([a, x.numel() // a if a > 0 else 0]))
        elif op == OP_GATHER:
            out.append(gather(x, self.values[self._req_in(k, 1)], node.attr_i("axis", 0)))
        elif op == OP_GATHER_ELEMENTS:
            out.append(gather_elements(x, self.values[self._req_in(k, 1)], node.attr_i("axis", 0)))
        elif op == OP_SCATTER_ELEMENTS:
            if node.attr_s("reduction").byte_length() > 0 and node.attr_s("reduction") != "none":
                raise Error("ScatterElements reduction is not supported")
            out.append(scatter_elements(x, self.values[self._req_in(k, 1)], self.values[self._req_in(k, 2)],
                                        node.attr_i("axis", 0)))
        elif op == OP_SCATTER_ND:
            out.append(scatter_nd(x, self.values[self._req_in(k, 1)], self.values[self._req_in(k, 2)]))
        elif op == OP_TRANSPOSE:
            var perm = node.attr_ints("perm")
            if len(perm) == 0:
                for d in range(x.rank()):
                    perm.append(x.rank() - 1 - d)
            out.append(transpose(x, perm))
        elif op == OP_SLICE:
            var axes = List[Int]()
            var steps = List[Int]()
            var ai = self._in(k, 3)
            if ai >= 0:
                axes = self.values[ai].int_list()
            var si = self._in(k, 4)
            if si >= 0:
                steps = self.values[si].int_list()
            out.append(slice(x, self.values[self._req_in(k, 1)].int_list(), self.values[self._req_in(k, 2)].int_list(),
                             axes, steps))
        elif op == OP_CAST:
            var to_dt = node.attr_i("to", DT_F32)
            if to_dt == DT_BF16:
                if x.dtype == DT_BF16:
                    out.append(x.copy())
                else:
                    var xf = x.to_f32() if x.is_float() else cast(x, DT_F32)
                    out.append(Tensor.from_f32_as_bf16(xf.shape.copy(), xf.owned_floats()))
            else:
                out.append(cast(x, to_dt))
        elif op == OP_CONSTANT_OF_SHAPE:
            if not x.has_valid_storage():
                raise Error("ConstantOfShape: invalid shape tensor storage")
            var s = x.int_list()
            for dim in s:
                if dim < 0:
                    raise Error("ConstantOfShape: negative dimension " + String(dim))
            var vk = node.find("value")
            var n = numel_of(s)
            if n < 0 or n > MAX_RANGE_ELEMS:
                raise Error("ConstantOfShape: shape overflow or exceeds maximum element count")
            if vk >= 0 and node.attrs[vk].has_t:
                ref vt = node.attrs[vk].t
                if vt.numel() != 1:
                    raise Error("ConstantOfShape: value tensor must have 1 element")
                if not vt.is_float():
                    if len(vt.i) == 0:
                        raise Error("ConstantOfShape: empty integer value tensor")
                    out.append(Tensor.ints(vt.dtype, s^, List[Int](length=n, fill=vt.i[0])))
                else:
                    if vt.ext == 0 and len(vt.f) == 0:
                        raise Error("ConstantOfShape: empty float value tensor")
                    out.append(Tensor.floats(s^, List[Float32](length=n, fill=vt.fget(0))))
            else:
                out.append(Tensor.floats(s^, List[Float32](length=n, fill=0.0)))
        elif op == OP_WHERE:
            out.append(where(x, self.values[self._req_in(k, 1)], self.values[self._req_in(k, 2)]))
        elif op == OP_EXPAND:
            out.append(expand(x, self.values[self._req_in(k, 1)].int_list()))
        elif op == OP_TILE:
            out.append(tile(x, self.values[self._req_in(k, 1)].int_list()))
        elif op == OP_RANGE:
            out.append(range_op(x, self.values[self._req_in(k, 1)], self.values[self._req_in(k, 2)]))
        elif op == OP_MATMUL:
            ref b_mat = self.values[self._req_in(k, 1)]
            if (x.is_compact_storage() or b_mat.is_compact_storage()) and x.rank() == 2 and b_mat.rank() == 2:
                out.append(dequantize_matmul_parallel(self.pool, x, b_mat, False))
            else:
                out.append(matmul(self.pool, x, b_mat))
        elif op == OP_GEMM:
            var ci = self._in(k, 2)
            ref b_mat = self.values[self._req_in(k, 1)]
            var trans_a = node.attr_i("transA", 0) != 0
            var trans_b = node.attr_i("transB", 0) != 0
            if (x.is_compact_storage() or b_mat.is_compact_storage()) and not trans_a and x.rank() == 2 and b_mat.rank() == 2:
                var prod = dequantize_matmul_parallel(self.pool, x, b_mat, trans_b)
                var alpha = node.attr_f("alpha", 1.0)
                var beta = node.attr_f("beta", 1.0)
                var n = prod.shape[1]
                for idx in range(len(prod.f)):
                    var val = prod.f[idx] * alpha
                    if ci >= 0:
                        ref c_bias = self.values[ci]
                        var bi = idx % c_bias.numel() if c_bias.numel() > 0 else 0
                        if c_bias.numel() == n:
                            bi = idx % n
                        val += beta * c_bias.fget(bi)
                    prod.f[idx] = val
                out.append(prod^)
            else:
                out.append(gemm(self.pool, x, b_mat, self.values[ci if ci >= 0 else in0],
                                ci >= 0, node.attr_f("alpha", 1.0), node.attr_f("beta", 1.0),
                                trans_a, trans_b))
        elif op == OP_CONV:
            var pads = node.attr_ints("pads")
            var dil = node.attr_ints("dilations")
            var strides = node.attr_ints("strides")
            var bi = self._in(k, 2)
            out.append(conv1d(self.pool, x, self.values[self._req_in(k, 1)], self.values[bi if bi >= 0 else in0],
                              bi >= 0, pads[0] if len(pads) > 0 else 0, pads[1] if len(pads) > 1 else 0,
                              dil[0] if len(dil) > 0 else 1, strides[0] if len(strides) > 0 else 1,
                              node.attr_i("group", 1)))
        elif op == OP_LAYER_NORM:
            if x.rank() == 0 or norm_axis(node.attr_i("axis", -1), x.rank()) != x.rank() - 1:
                raise Error("LayerNormalization: only the last axis is supported")
            var bi = self._in(k, 2)
            out.append(layer_norm(x, self.values[self._req_in(k, 1)], self.values[bi if bi >= 0 else in0],
                                  bi >= 0, node.attr_f("epsilon", 1e-5)))
        elif op == OP_SOFTMAX:
            if x.rank() > 0 and norm_axis(node.attr_i("axis", -1), x.rank()) == x.rank() - 1 \
                    and x.is_float() and x.numel() >= 1024:
                out.append(softmax_rows(self.pool, x))
            else:
                out.append(softmax(x, node.attr_i("axis", -1)))
        elif op == OP_REDUCE_L2:
            out.append(reduce(x, node.attr_ints("axes"), node.attr_i("keepdims", 1) != 0, True))
        elif op == OP_REDUCE_SUM:
            var axes = node.attr_ints("axes")  # opsets before 13 use the attribute
            var ai = self._in(k, 1)
            if ai >= 0:
                axes = self.values[ai].int_list()
            if len(axes) == 0 and node.attr_i("noop_with_empty_axes", 0) != 0:
                out.append(x.reshaped(x.shape.copy()))
            else:
                out.append(reduce(x, axes, node.attr_i("keepdims", 1) != 0, False))
        elif op == OP_ARGMAX:
            if node.attr_i("select_last_index", 0) != 0:
                raise Error("ArgMax select_last_index is not supported")
            out.append(argmax(x, node.attr_i("axis", 0), node.attr_i("keepdims", 1) != 0))
        elif op == OP_TOPK:
            ref kt = self.values[self._req_in(k, 1)]
            if not kt.has_valid_storage() or kt.numel() == 0:
                raise Error("TopK: empty or invalid k tensor")
            var kk = kt.int_at(0)
            var res = topk(x, kk, node.attr_i("axis", -1), node.attr_i("largest", 1) != 0)
            for t in res:
                out.append(t.copy())
        elif op == OP_CUMSUM:
            ref at = self.values[self._req_in(k, 1)]
            if not at.has_valid_storage() or at.numel() == 0:
                raise Error("CumSum: empty or invalid axis tensor")
            out.append(cumsum(x, at.int_at(0), node.attr_i("exclusive", 0) != 0,
                              node.attr_i("reverse", 0) != 0))
        elif op == OP_ONEHOT:
            if norm_axis(node.attr_i("axis", -1), x.rank() + 1) != x.rank():
                raise Error("OneHot: only axis=-1 is supported")
            ref dt = self.values[self._req_in(k, 1)]
            if not dt.has_valid_storage() or dt.numel() == 0:
                raise Error("OneHot: empty or invalid depth tensor")
            out.append(onehot(x, dt.int_at(0), self.values[self._req_in(k, 2)]))
        elif op == OP_RESIZE:
            if node.attr_s("mode") != "nearest" or node.attr_s("coordinate_transformation_mode") != "asymmetric" \
                    or node.attr_s("nearest_mode") != "floor":
                raise Error("Resize: only nearest/floor/asymmetric is supported")
            var s = List[Int]()
            var zi = self._in(k, 3)
            var si = self._in(k, 2)
            if zi >= 0 and self.values[zi].numel() > 0:
                if not self.values[zi].has_valid_storage():
                    raise Error("Resize: sizes tensor has invalid storage")
                if self.values[zi].numel() != x.rank():
                    raise Error("Resize: sizes length must match input rank")
                if self.values[zi].is_float():
                    for d in range(x.rank()):
                        var sz_f = self.values[zi].get(d)
                        if not isfinite(sz_f) or sz_f < 0.0 or sz_f > Float64(MAX_RANGE_ELEMS):
                            raise Error("Resize: invalid output size")
                        s.append(Int(sz_f))
                else:
                    s = self.values[zi].int_list()
                    for d in range(len(s)):
                        if s[d] < 0 or s[d] > MAX_RANGE_ELEMS:
                            raise Error("Resize: invalid output size")
            elif si >= 0 and self.values[si].numel() >= x.rank():
                if not self.values[si].has_valid_storage():
                    raise Error("Resize: scales tensor has invalid storage")
                if not self.values[si].is_float():
                    raise Error("Resize: scales must be float")
                for d in range(x.rank()):
                    var sc = self.values[si].get(d)
                    if not isfinite(sc) or sc <= 0.0:
                        raise Error("Resize: scales must be finite and positive")
                    var dim_f = Float64(x.shape[d]) * sc
                    if not isfinite(dim_f) or dim_f < 0.0 or dim_f > Float64(MAX_RANGE_ELEMS):
                        raise Error("Resize: invalid scaled output dimension")
                    s.append(Int(dim_f))
            else:
                raise Error("Resize needs scales or sizes")
            var out_n = numel_of(s)
            if out_n < 0 or out_n > MAX_RANGE_ELEMS:
                raise Error("Resize: output element count overflow or exceeds maximum limit")
            out.append(resize_nearest(x, s))
        elif op == OP_CLIP:
            var lo = -3.4e38
            var hi = 3.4e38
            var a = self._in(k, 1)
            if a >= 0 and self.values[a].numel() > 0:
                if not self.values[a].has_valid_storage():
                    raise Error("Clip: min tensor has invalid storage")
                lo = self.values[a].get(0)
            var b = self._in(k, 2)
            if b >= 0 and self.values[b].numel() > 0:
                if not self.values[b].has_valid_storage():
                    raise Error("Clip: max tensor has invalid storage")
                hi = self.values[b].get(0)
            out.append(clip(x, lo, hi))
        elif op == OP_IDENTITY:
            out.append(x.reshaped(x.shape.copy()) if x.ext != 0 else x.copy())
        elif op == OP_EINSUM:
            out.append(einsum(self.pool, node.attr_s("equation"), x, self.values[self._req_in(k, 1)]))
        elif op == OP_BATCH_NORM:
            out.append(batch_norm(x, self.values[self._req_in(k, 1)], self.values[self._req_in(k, 2)],
                                  self.values[self._req_in(k, 3)], self.values[self._req_in(k, 4)],
                                  node.attr_f("epsilon", 1e-5)))
        elif op == OP_QUANTIZE_LINEAR:
            ref sc = self.values[self._req_in(k, 1)]
            var zpi = self._in(k, 2)
            var is_signed = False
            var per_axis = sc.numel() > 1 and x.rank() > 0
            var axis = norm_axis(node.attr_i("axis", 1), max(1, x.rank())) if per_axis else 0
            var inner = 1
            if per_axis:
                for d in range(axis + 1, x.rank()):
                    inner *= x.shape[d]
            var axis_dim = x.shape[axis] if per_axis else 1
            var zp0 = 0
            if zpi >= 0:
                is_signed = self.values[zpi].dtype == DT_I8
                zp0 = self.values[zpi].int_at(0)
            var sc0 = sc.fget(0) if sc.numel() > 0 else Float32(1.0)
            if sc0 == Float32(0.0):
                sc0 = Float32(1.0)
            var n = x.numel()
            var raw = List[UInt8](length=n, fill=0)
            for idx in range(n):
                var c = ((idx // inner) % axis_dim) if per_axis else 0
                var scale = sc.fget(c) if (per_axis and c < sc.numel()) else sc0
                if scale == Float32(0.0):
                    scale = Float32(1.0)
                var zp = self.values[zpi].int_at(c) if (per_axis and zpi >= 0 and c < self.values[zpi].numel()) else zp0
                var qf = x.fget(idx) / scale + Float32(zp)
                var qi = Int(qf + Float32(0.5)) if qf >= Float32(0.0) else Int(qf - Float32(0.5))
                if is_signed:
                    qi = max(-128, min(127, qi))
                else:
                    qi = max(0, min(255, qi))
                raw[idx] = UInt8(qi & 0xFF)
            if is_signed:
                out.append(Tensor.int8(x.shape.copy(), raw^, sc0, zp0))
            else:
                out.append(Tensor.uint8(x.shape.copy(), raw^, sc0, zp0))
        elif op == OP_DEQUANTIZE_LINEAR:
            ref sc = self.values[self._req_in(k, 1)]
            var zpi = self._in(k, 2)
            var per_axis = sc.numel() > 1 and x.rank() > 0
            var axis = norm_axis(node.attr_i("axis", 1), max(1, x.rank())) if per_axis else 0
            var inner = 1
            if per_axis:
                for d in range(axis + 1, x.rank()):
                    inner *= x.shape[d]
            var axis_dim = x.shape[axis] if per_axis else 1
            var zp0 = self.values[zpi].int_at(0) if zpi >= 0 else x.zero_point
            var sc0 = sc.fget(0) if sc.numel() > 0 else x.scale
            var n = x.numel()
            var dst = Tensor.zeros(x.shape.copy())
            for idx in range(n):
                var c = ((idx // inner) % axis_dim) if per_axis else 0
                var scale = sc.fget(c) if (per_axis and c < sc.numel()) else sc0
                var zp = self.values[zpi].int_at(c) if (per_axis and zpi >= 0 and c < self.values[zpi].numel()) else zp0
                if x.dtype == DT_I8 or x.dtype == DT_U8:
                    var raw_b = x.raw[idx] if x.ext == 0 else Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=x.ext).unsafe_load(idx)
                    var iv = (Int(raw_b) - 256 if Int(raw_b) >= 128 else Int(raw_b)) if x.dtype == DT_I8 else Int(raw_b)
                    dst.f[idx] = Float32(iv - zp) * scale
                else:
                    dst.f[idx] = (x.fget(idx) - Float32(zp)) * scale
            out.append(dst^)
        elif op == OP_MATMUL_NBITS:
            # ONNX contrib MatMulNBits: A[M, K], B_packed[N, n_blocks, blob_bytes], scales[N * n_blocks], optional zp
            ref bp = self.values[self._req_in(k, 1)]
            ref bsc = self.values[self._req_in(k, 2)]
            var zpi = self._in(k, 3)
            var bits = node.attr_i("bits", 4)
            var block_size = max(1, node.attr_i("block_size", 32))
            var kk = node.attr_i("K", x.shape[x.rank() - 1] if x.rank() >= 1 else 0)
            var n_out = node.attr_i("N", bp.shape[0] if bp.rank() >= 1 else 0)
            var m = x.numel() // max(1, kk)
            var n_blocks = (kk + block_size - 1) // block_size
            var blob_bytes = (block_size * bits + 7) // 8
            var bp_addr = bp.ext if bp.ext != 0 else (Int(bp.raw.unsafe_ptr()) if len(bp.raw) > 0 else 0)
            var bp_len = bp.numel() if bp.ext != 0 else len(bp.raw)
            var dst = Tensor.zeros([m, n_out])
            # GPU INT4 MatMulNBits kernel when GPU is active and weights are 4-bit
            if self.gpu and bits == 4 and m * n_out >= 32 and bp_addr != 0 and x.dtype == DT_F32 and bsc.dtype == DT_F32:
                var zp_addr = 0
                var zp_len = 0
                if zpi >= 0:
                    ref zt = self.values[zpi]
                    zp_addr = zt.ext if zt.ext != 0 else (Int(zt.raw.unsafe_ptr()) if len(zt.raw) > 0 else 0)
                    zp_len = zt.numel() if zt.ext != 0 else len(zt.raw)
                self.gpu.value().matmul_nbits_i4(
                    x.fptr(), bp_addr, bp_len, bsc.fptr(), bsc.numel(), zp_addr, zp_len,
                    dst.fptr(), m, kk, n_out, block_size, n_blocks, blob_bytes,
                )
                out.append(dst^)
                return out^
            # SIMD8 vectorized + JobPool-parallel CPU INT4/INT8 block-quantized MatMulNBits (`#082`)
            var x_addr = x.fptr() if x.dtype == DT_F32 else 0
            var zp_addr_cpu = 0
            var zp_len_cpu = 0
            var zp_t_addr = 0
            if zpi >= 0:
                ref zt_c = self.values[zpi]
                zp_addr_cpu = zt_c.ext if zt_c.ext != 0 else (Int(zt_c.raw.unsafe_ptr()) if len(zt_c.raw) > 0 else 0)
                zp_len_cpu = zt_c.numel() if zt_c.ext != 0 else len(zt_c.raw)
                zp_t_addr = Int(Pointer(to=zt_c))
            var bsc_addr = bsc.fptr() if bsc.dtype == DT_F32 else 0
            var n_jobs = min(m, max(2, default_worker_count() * 2))
            var rows_per_job = (m + n_jobs - 1) // n_jobs
            var total_jobs = (m + rows_per_job - 1) // rows_per_job
            var nb_ctx = _MatMulNBitsCtx(
                x_addr, Int(Pointer(to=x)), bp_addr, bp_len, bsc_addr, bsc.numel(),
                zp_addr_cpu, zp_len_cpu, zp_t_addr, zpi >= 0, dst.fptr(),
                m, kk, n_out, bits, block_size, n_blocks, blob_bytes, rows_per_job,
            )
            if m >= 2 and m * n_out * n_blocks >= 64 and self.pool.ready():
                run_parallel_ctx(self.pool, total_jobs, nb_ctx, _matmul_nbits_worker)
            else:
                for jid in range(total_jobs):
                    _matmul_nbits_worker(Int(Pointer(to=nb_ctx)), jid)
            _ = x_addr + bp_addr + bsc_addr + dst.fptr()
            out.append(dst^)
        elif op == OP_QLINEAR_MATMUL:
            # Inputs: a, a_scale, a_zp, b, b_scale, b_zp, y_scale, y_zp
            ref a_sc = self.values[self._req_in(k, 1)]
            ref a_zp = self.values[self._req_in(k, 2)]
            ref b_t = self.values[self._req_in(k, 3)]
            ref b_sc = self.values[self._req_in(k, 4)]
            ref b_zp = self.values[self._req_in(k, 5)]
            ref y_sc = self.values[self._req_in(k, 6)]
            ref y_zp = self.values[self._req_in(k, 7)]
            var m = x.shape[0]
            var kk = x.shape[1]
            var n = b_t.shape[1]
            var asc = a_sc.fget(0)
            var azp = a_zp.int_at(0)
            var bsc = b_sc.fget(0)
            var bzp = b_zp.int_at(0)
            var ysc = y_sc.fget(0)
            if ysc == Float32(0.0):
                ysc = Float32(1.0)
            var yzp = y_zp.int_at(0)
            var is_signed = y_zp.dtype == DT_I8
            var raw = List[UInt8](length=m * n, fill=0)
            var a_raw_addr = x.ext if x.ext != 0 else (Int(x.raw.unsafe_ptr()) if len(x.raw) >= m * kk else 0)
            var b_raw_addr = b_t.ext if b_t.ext != 0 else (Int(b_t.raw.unsafe_ptr()) if len(b_t.raw) >= kk * n else 0)
            if self.gpu and m * n >= 64 and a_raw_addr != 0 and b_raw_addr != 0 and (x.dtype == DT_I8 or x.dtype == DT_U8) and (b_t.dtype == DT_I8 or b_t.dtype == DT_U8):
                self.gpu.value().qlinear_matmul_i8(
                    a_raw_addr, b_raw_addr, Int(raw.unsafe_ptr()), m, kk, n,
                    asc, azp, bsc, bzp, ysc, yzp, x.dtype == DT_I8, b_t.dtype == DT_I8, is_signed,
                )
            else:
                # SIMD8 vectorized + JobPool-parallel CPU QLinearMatMul with transposed B packing (`#082`)
                var a_f = List[Float32](length=m * kk, fill=Float32(0.0))
                var bt_f = List[Float32](length=n * kk, fill=Float32(0.0))
                var comb_scale = (asc * bsc) / ysc
                for r in range(m):
                    for q in range(kk):
                        a_f[r * kk + q] = Float32(_raw_quant_int(x, r * kk + q) - azp)
                for q in range(kk):
                    for c in range(n):
                        bt_f[c * kk + q] = Float32(_raw_quant_int(b_t, q * n + c) - bzp)
                var n_jobs = min(m, max(2, default_worker_count() * 2))
                var rows_per_job = (m + n_jobs - 1) // n_jobs
                var total_jobs = (m + rows_per_job - 1) // rows_per_job
                var ql_ctx = _QLinearMatMulCtx(
                    Int(a_f.unsafe_ptr()), Int(bt_f.unsafe_ptr()), Int(raw.unsafe_ptr()),
                    m, kk, n, comb_scale, yzp, is_signed, rows_per_job,
                )
                if m >= 2 and m * n * kk >= (1 << 12) and self.pool.ready():
                    run_parallel_ctx(self.pool, total_jobs, ql_ctx, _qlinear_matmul_worker)
                else:
                    for jid in range(total_jobs):
                        _qlinear_matmul_worker(Int(Pointer(to=ql_ctx)), jid)
                _ = len(a_f); _ = len(bt_f); _ = len(raw)
            if is_signed:
                out.append(Tensor.int8([m, n], raw^, ysc, yzp))
            else:
                out.append(Tensor.uint8([m, n], raw^, ysc, yzp))
        elif op == OP_MATMUL_INTEGER:
            ref b_t = self.values[self._req_in(k, 1)]
            var azi = self._in(k, 2)
            var bzi = self._in(k, 3)
            var azp = self.values[azi].int_at(0) if azi >= 0 else 0
            var bzp = self.values[bzi].int_at(0) if bzi >= 0 else 0
            var m = x.shape[0]
            var kk = x.shape[1]
            var n = b_t.shape[1]
            var dst = List[Int](length=m * n, fill=0)
            # SIMD8 vectorized + JobPool-parallel INT32 MatMulInteger with transposed B packing (`#082`)
            var a_i = List[Int32](length=m * kk, fill=Int32(0))
            var bt_i = List[Int32](length=n * kk, fill=Int32(0))
            for r in range(m):
                for q in range(kk):
                    a_i[r * kk + q] = Int32(_raw_quant_int(x, r * kk + q) - azp)
            for q in range(kk):
                for c in range(n):
                    bt_i[c * kk + q] = Int32(_raw_quant_int(b_t, q * n + c) - bzp)
            var n_jobs = min(m, max(2, default_worker_count() * 2))
            var rows_per_job = (m + n_jobs - 1) // n_jobs
            var total_jobs = (m + rows_per_job - 1) // rows_per_job
            var mi_ctx = _MatMulIntegerCtx(
                Int(a_i.unsafe_ptr()), Int(bt_i.unsafe_ptr()), Int(dst.unsafe_ptr()),
                m, kk, n, rows_per_job,
            )
            if m >= 2 and m * n * kk >= (1 << 12) and self.pool.ready():
                run_parallel_ctx(self.pool, total_jobs, mi_ctx, _matmul_integer_worker)
            else:
                for jid in range(total_jobs):
                    _matmul_integer_worker(Int(Pointer(to=mi_ctx)), jid)
            _ = len(a_i); _ = len(bt_i); _ = len(dst)
            out.append(Tensor.ints(DT_I32, [m, n], dst^))
        else:
            raise Error("operator not implemented")
        return out^



    def _is_ext(self, k: Int) -> Bool:
        """Whether node k runs through `_exec_ext`: ops 60..79, strided / grouped Conv, linear Resize."""
        ref node = self.nodes[k]
        var op = node.op
        if op >= 60 and op < 90:
            return True
        if op >= OP_CONV2D and op < 100:
            return True
        if op == OP_CONV:
            ref xx = self.values[node.inputs[0]]
            ref ww = self.values[node.inputs[1]]
            # rank 4 with a 1 x k or k x 1 kernel: lowered to 1-D (`ops_more.conv_rows_in`)
            return xx.rank() == 3 or (xx.rank() == 4 and ww.rank() == 4 and (ww.shape[2] == 1 or ww.shape[3] == 1))
        if op == OP_RESIZE:
            return node.attr_s("mode") == "linear"
        if len(node.inputs) == 2 and op >= OP_BINARY:
            ref a = self.values[node.inputs[0]]
            ref b = self.values[node.inputs[1]]
            if op - OP_BINARY == B_POW:
                return a.is_float() and a.numel() >= PAR_MIN and b.numel() == 1 and b.is_float() and b.fget(0) == 2.0
            return row_binary_applies(op - OP_BINARY, a, b) or chan_binary_applies(op - OP_BINARY, a, b)
        if (op == OP_UNARY + U_SIN or op == OP_UNARY + U_COS) and len(node.inputs) > 0:
            ref a = self.values[node.inputs[0]]
            return a.is_float() and a.numel() >= PAR_MIN
        return False

    def _exec_ext(mut self, k: Int) raises -> List[Tensor]:
        var out = List[Tensor]()
        ref node = self.nodes[k]
        var op = node.op
        ref x = self.values[node.inputs[0]]
        if op == OP_REDUCE_MEAN:
            var axes = node.attr_ints("axes")
            var ai = self._in(k, 1)
            if ai >= 0:
                axes = self.values[ai].int_list()
            if len(axes) == 0 and node.attr_i("noop_with_empty_axes", 0) != 0:
                out.append(x.reshaped(x.shape.copy()))
            else:
                out.append(reduce_mean(x, axes, node.attr_i("keepdims", 1) != 0))
        elif op == OP_LSTM:
            if self._in(k, 4) >= 0 or self._in(k, 7) >= 0:
                raise Error("LSTM: sequence_lens and peepholes are not supported")
            if node.attr_i("input_forget", 0) != 0 or node.find("activations") >= 0 or node.find("clip") >= 0:
                raise Error("LSTM: only the default activations are supported")
            var bi = self._in(k, 3)
            var hi = self._in(k, 5)
            var ci = self._in(k, 6)
            var dirn = node.attr_s("direction")
            var res = lstm(self.pool, x, self.values[node.inputs[1]], self.values[node.inputs[2]],
                           self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0,
                           self.values[hi if hi >= 0 else node.inputs[0]], hi >= 0,
                           self.values[ci if ci >= 0 else node.inputs[0]], ci >= 0,
                           node.attr_i("hidden_size", 0), dirn if dirn.byte_length() > 0 else "forward",
                           node.attr_i("layout", 0))
            for t in res:
                out.append(t.copy())
        elif op == OP_CONV or op == OP_CONV_TRANSPOSE:
            var pads = node.attr_ints("pads")
            var dil = node.attr_ints("dilations")
            var strides = node.attr_ints("strides")
            var bi = self._in(k, 2)
            if node.attr_s("auto_pad").byte_length() > 0 and node.attr_s("auto_pad") != "NOTSET":
                raise Error("Conv: auto_pad is not supported")
            var p0 = pads[0] if len(pads) > 0 else 0
            var p1 = pads[1] if len(pads) > 1 else 0
            var d0 = dil[0] if len(dil) > 0 else 1
            var s0 = strides[0] if len(strides) > 0 else 1
            if op == OP_CONV and x.rank() == 4:
                # [N, C, H, W] with a 1 x k (along W) or k x 1 (along H) kernel as a 1-D Conv
                ref w4 = self.values[node.inputs[1]]
                var along_w = w4.shape[2] == 1
                var ax = 1 if along_w else 0
                var q0 = pads[ax] if len(pads) == 4 else 0
                var q1 = pads[ax + 2] if len(pads) == 4 else 0
                var dq = dil[ax] if len(dil) == 2 else 1
                var sq = strides[ax] if len(strides) == 2 else 1
                var other_pad = (pads[1 - ax] + pads[3 - ax]) if len(pads) == 4 else 0
                var other_stride = strides[1 - ax] if len(strides) == 2 else 1
                if other_pad != 0 or other_stride != 1:
                    raise Error("Conv: 2-D kernels with a unit axis need stride 1 and no padding on that axis")
                var w3 = w4.reshaped([w4.shape[0], w4.shape[1], w4.shape[3] if along_w else w4.shape[2]])
                var rows = conv_rows_in(x, along_w)
                var y: Tensor
                if self.gpu and self.static_value[node.inputs[1]] and rows.numel() >= PAR_MIN:
                    y = conv1d_gpu_batched(self.gpu.value(), self.pool, rows, w3, self.values[bi if bi >= 0 else node.inputs[0]],
                                   bi >= 0, q0, q1, dq, sq, node.attr_i("group", 1), node.inputs[1])
                else:
                    y = conv1d_par(self.pool, rows, w3, self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0,
                                   q0, q1, dq, sq, node.attr_i("group", 1))
                out.append(conv_rows_out(y, x.shape[0], along_w))
            elif op == OP_CONV and self.gpu and self.static_value[node.inputs[1]] and x.numel() >= PAR_MIN and x.shape[0] > 1:
                # batched input: one device product for the whole batch (`ops_more`)
                out.append(conv1d_gpu_batched(self.gpu.value(), self.pool, x, self.values[node.inputs[1]],
                                              self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0, p0, p1, d0, s0,
                                              node.attr_i("group", 1), node.inputs[1]))
            elif op == OP_CONV and self.gpu and self.static_value[node.inputs[1]] and x.numel() >= PAR_MIN:
                out.append(conv1d_gpu(self.gpu.value(), self.pool, x, self.values[node.inputs[1]],
                                      self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0, p0, p1, d0, s0,
                                      node.attr_i("group", 1), node.inputs[1]))
            elif op == OP_CONV:
                out.append(conv1d_par(self.pool, x, self.values[node.inputs[1]], self.values[bi if bi >= 0 else node.inputs[0]],
                                      bi >= 0, p0, p1, d0, s0, node.attr_i("group", 1)))
            else:
                if len(node.attr_ints("output_shape")) > 0:
                    raise Error("ConvTranspose: output_shape is not supported")
                var opd = node.attr_ints("output_padding")
                out.append(conv_transpose1d(self.pool, x, self.values[node.inputs[1]],
                                            self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0, p0, p1, d0, s0,
                                            opd[0] if len(opd) > 0 else 0, node.attr_i("group", 1)))
        elif op == OP_CONV2D:
            var bi = self._in(k, 2)
            if self.gpu and self.static_value[node.inputs[1]] and x.numel() >= PAR_MIN:
                out.append(conv2d_nchw_gpu(self.gpu.value(), self.pool, x, self.values[node.inputs[1]],
                                           self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0,
                                           node.attr_ints("pads"), node.attr_ints("strides"),
                                           node.attr_ints("dilations"), node.attr_i("group", 1), node.inputs[1]))
            else:
                out.append(conv2d_nchw(self.pool, x, self.values[node.inputs[1]],
                                       self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0,
                                       node.attr_ints("pads"), node.attr_ints("strides"),
                                       node.attr_ints("dilations"), node.attr_i("group", 1)))
        elif op >= OP_PAR_LEAKY and op <= OP_PAD2D:
            out.append(self._exec_image_op(k))
        elif op == OP_PAD:
            var vi = self._in(k, 2)
            var ai = self._in(k, 3)
            var axes = List[Int]()
            if ai >= 0:
                axes = self.values[ai].int_list()
            var value = 0.0
            if vi >= 0 and self.values[vi].numel() > 0:
                value = self.values[vi].get(0)
            out.append(pad(x, self.values[node.inputs[1]].int_list(), axes, node.attr_s("mode"), value))
        elif op == OP_ROUND:
            out.append(round_even(x))
        elif op == OP_GREATER_EQ:
            out.append(unary(U_NOT, binary(B_LT, x, self.values[node.inputs[1]])))
        elif op == OP_LESS_EQ:
            out.append(unary(U_NOT, binary(B_GT, x, self.values[node.inputs[1]])))
        elif op == OP_STFT:
            var wi = self._in(k, 2)
            var li = self._in(k, 3)
            out.append(stft(x, self.values[node.inputs[1]].int_at(0), self.values[wi if wi >= 0 else node.inputs[0]],
                            wi >= 0, self.values[li].int_at(0) if li >= 0 else 0, node.attr_i("onesided", 1) != 0))
        elif op == OP_NONZERO:
            out.append(nonzero(x))
        elif op == OP_GATHER_ND:
            out.append(gather_nd(x, self.values[node.inputs[1]], node.attr_i("batch_dims", 0)))
        elif op == OP_INSTANCE_NORM:
            out.append(par_instance_norm(self.pool, x, self.values[node.inputs[1]], self.values[node.inputs[2]], node.attr_f("epsilon", 1e-5)))
        elif op == OP_REDUCE_MIN or op == OP_REDUCE_MAX:
            var axes = node.attr_ints("axes")
            var ai = self._in(k, 1)
            if ai >= 0:
                axes = self.values[ai].int_list()
            if len(axes) == 0 and node.attr_i("noop_with_empty_axes", 0) != 0:
                out.append(x.reshaped(x.shape.copy()))
            else:
                out.append(reduce_min_max(x, axes, node.attr_i("keepdims", 1) != 0, op == OP_REDUCE_MAX))
        elif op == OP_GRU:
            if self._in(k, 4) >= 0:
                raise Error("GRU: sequence_lens is not supported")
            if node.find("activations") >= 0 or node.find("clip") >= 0:
                raise Error("GRU: only the default activations are supported")
            var bi = self._in(k, 3)
            var hi = self._in(k, 5)
            var dirn = node.attr_s("direction")
            var res = gru(self.pool, x, self.values[node.inputs[1]], self.values[node.inputs[2]],
                          self.values[bi if bi >= 0 else node.inputs[0]], bi >= 0,
                          self.values[hi if hi >= 0 else node.inputs[0]], hi >= 0,
                          node.attr_i("hidden_size", 0), dirn if dirn.byte_length() > 0 else "forward",
                          node.attr_i("linear_before_reset", 0) != 0, node.attr_i("layout", 0))
            for t in res:
                out.append(t.copy())
        elif op == OP_SOFTPLUS:
            out.append(softplus(x))
        elif op == OP_CEIL:
            out.append(ceil_op(x))
        elif op == OP_MAX_POOL:
            out.append(
                onnx_max_pool(
                    x,
                    node.attr_ints("kernel_shape"),
                    node.attr_ints("strides"),
                    node.attr_ints("pads"),
                    node.attr_ints("dilations"),
                    node.attr_i("ceil_mode", 0) != 0,
                    node.attr_s("auto_pad"),
                )
            )
        elif op == OP_AVERAGE_POOL:
            out.append(
                onnx_average_pool(
                    x,
                    node.attr_ints("kernel_shape"),
                    node.attr_ints("strides"),
                    node.attr_ints("pads"),
                    node.attr_i("count_include_pad", 0) != 0,
                    node.attr_i("ceil_mode", 0) != 0,
                    node.attr_s("auto_pad"),
                )
            )
        elif op == OP_GLOBAL_AVERAGE_POOL:
            out.append(onnx_global_average_pool(x))
        elif op == OP_GROUP_NORM:
            var si = self._in(k, 1)
            var bi = self._in(k, 2)
            out.append(
                onnx_group_norm(
                    x,
                    self.values[si].copy() if si >= 0 else Tensor(),
                    self.values[bi].copy() if bi >= 0 else Tensor(),
                    node.attr_i("num_groups", 1),
                    node.attr_f("epsilon", 1e-5),
                )
            )
        elif op == OP_RMS_NORM:
            var si = self._in(k, 1)
            out.append(
                onnx_rms_norm(
                    x,
                    self.values[si].copy() if si >= 0 else Tensor(),
                    node.attr_i("axis", -1),
                    node.attr_f("epsilon", 1e-5),
                )
            )
        elif op == OP_MULTI_HEAD_ATTENTION:
            var ki = self._in(k, 1)
            var vi = self._in(k, 2)
            var mi = self._in(k, 3)
            var k_t = self.values[ki].copy() if ki >= 0 else x.copy()
            var v_t = self.values[vi].copy() if vi >= 0 else k_t.copy()
            var has_m = mi >= 0
            var m_t = self.values[mi].copy() if has_m else Tensor()
            out.append(
                onnx_multi_head_attention(
                    x,
                    k_t,
                    v_t,
                    node.attr_i("num_heads", 1),
                    node.attr_f("scale", 0.0),
                    has_m,
                    m_t,
                )
            )
        elif op == OP_ROTARY_EMBEDDING:
            var pi = self._in(k, 1)
            var ci = self._in(k, 2)
            var si = self._in(k, 3)
            var has_cache = ci >= 0 and si >= 0
            var rdim = node.attr_i("rotary_embedding_dim", 0)
            if rdim <= 0:
                rdim = Int(node.attr_f("rotary_embedding_dim", 0.0))
            out.append(
                onnx_rotary_embedding(
                    x,
                    self.values[pi].copy() if pi >= 0 else Tensor(),
                    self.values[ci].copy() if ci >= 0 else Tensor(),
                    self.values[si].copy() if si >= 0 else Tensor(),
                    has_cache,
                    node.attr_i("interleaved", 0) != 0,
                    rdim,
                    node.attr_f("theta", 10000.0),
                    node.attr_i("num_heads", 0),
                )
            )
        elif op == OP_BINARY + B_POW:
            out.append(par_sin_cos_square(self.pool, -1, x))
        elif op >= OP_BINARY and not row_binary_applies(op - OP_BINARY, x, self.values[node.inputs[1]]):
            out.append(par_chan_binary(self.pool, op - OP_BINARY, x, self.values[node.inputs[1]]))
        elif op >= OP_BINARY:
            out.append(par_row_binary(self.pool, op - OP_BINARY, x, self.values[node.inputs[1]]))
        elif op == OP_UNARY + U_SIN or op == OP_UNARY + U_COS:
            out.append(par_sin_cos_square(self.pool, op - OP_UNARY, x))
        elif op == OP_RESIZE:
            var cm = node.attr_s("coordinate_transformation_mode")
            if cm == "tf_crop_and_resize":
                raise Error("Resize: tf_crop_and_resize is not supported")
            var s = List[Int]()
            var sc = List[Float64]()
            var zi = self._in(k, 3)
            var si = self._in(k, 2)
            if zi >= 0 and self.values[zi].numel() > 0:
                s = self.values[zi].int_list()
                for _ in range(x.rank()):
                    sc.append(0.0)
            elif si >= 0 and self.values[si].numel() > 0:
                for d in range(x.rank()):
                    var f = self.values[si].get(d)
                    sc.append(f)
                    s.append(Int(floor(Float64(x.shape[d]) * f)))
            else:
                raise Error("Resize needs scales or sizes")
            out.append(resize_linear(x, s, sc, cm if cm.byte_length() > 0 else "half_pixel"))
        else:
            raise Error("operator not implemented")
        return out^

    def _axes_attr_to_input(mut self):
        """Opset <= 12 Unsqueeze / Squeeze carry `axes` as an attribute: move it to the opset-13
        second input (a static int64 value) so one code path runs both."""
        for k in range(len(self.nodes)):
            var op = self.nodes[k].op
            if (op != OP_UNSQUEEZE and op != OP_SQUEEZE) or len(self.nodes[k].inputs) != 1:
                continue
            if self.nodes[k].find("axes") < 0:
                continue
            var axes = self.nodes[k].attr_ints("axes")
            var v = self._id("__axes_" + String(k) + "_" + self.nodes[k].name)
            var n = len(axes)
            self.values[v] = Tensor.ints(DT_I64, [n], axes^)
            self.static_value[v] = True
            self.nodes[k].inputs.append(v)

    def lower_conv2d(mut self, all_kernels: Bool):
        """Run rank-4 `Conv` nodes with a static 4-D weight through `ops_conv2d` (`OP_CONV2D`):
        k x k kernels always (load does this), 1 x 1 and 1 x k ones too when `all_kernels`."""
        for k in range(len(self.nodes)):
            if self.nodes[k].op != OP_CONV or len(self.nodes[k].inputs) < 2:
                continue
            var wi = self.nodes[k].inputs[1]
            if wi < 0 or not self.static_value[wi] or self.values[wi].rank() != 4:
                continue
            if self.nodes[k].attr_s("auto_pad").byte_length() > 0 and self.nodes[k].attr_s("auto_pad") != "NOTSET":
                continue
            ref ws = self.values[wi].shape
            if all_kernels or (ws[2] > 1 and ws[3] > 1):
                self.nodes[k].op = OP_CONV2D

    def lower_image_ops(mut self):
        """Route LeakyRelu / Clip / Resize / Pad through the parallel `ops_image` kernels (same
        results; nodes they do not cover fall back to the generic operators at run time)."""
        for k in range(len(self.nodes)):
            var op = self.nodes[k].op
            if op == OP_UNARY + U_LEAKY:
                self.nodes[k].op = OP_PAR_LEAKY
            elif op == OP_CLIP:
                self.nodes[k].op = OP_PAR_CLIP
            elif op == OP_RESIZE:
                self.nodes[k].op = OP_RESIZE2D
            elif op == OP_PAD:
                self.nodes[k].op = OP_PAD2D

    def _exec_image_op(mut self, k: Int) raises -> Tensor:
        ref node = self.nodes[k]
        var op = node.op
        ref x = self.values[node.inputs[0]]
        if op == OP_PAR_LEAKY:
            if x.is_float() and x.numel() >= PAR_MIN:
                return par_leaky_relu(self.pool, x, node.attr_f("alpha", 0.01))
            return unary(U_LEAKY, x, node.attr_f("alpha", 0.01))
        if op == OP_PAR_CLIP:
            var lo = -3.4e38
            var hi = 3.4e38
            var a = self._in(k, 1)
            if a >= 0:
                lo = self.values[a].get(0)
            var b = self._in(k, 2)
            if b >= 0:
                hi = self.values[b].get(0)
            if x.is_float() and x.numel() >= PAR_MIN:
                return par_clip(self.pool, x, Float32(lo), Float32(hi))
            return clip(x, lo, hi)
        if op == OP_PAD2D:
            var vi = self._in(k, 2)
            var ai = self._in(k, 3)
            var axes = List[Int]()
            if ai >= 0:
                axes = self.values[ai].int_list()
            var value = 0.0
            if vi >= 0 and self.values[vi].numel() > 0:
                value = self.values[vi].get(0)
            var pads = self.values[node.inputs[1]].int_list()
            var mode = node.attr_s("mode")
            var plain = (mode.byte_length() == 0 or mode == "constant") and x.rank() == 4 and x.is_float() \
                and len(axes) == 0 and len(pads) == 8 and pads[0] == 0 and pads[1] == 0 and pads[4] == 0 \
                and pads[5] == 0
            if plain:
                return pad2d_constant(self.pool, x, pads[2], pads[3], pads[6], pads[7], Float32(value))
            return pad(x, pads, axes, mode, value)
        # Resize
        var mode = node.attr_s("mode")
        var cm = node.attr_s("coordinate_transformation_mode")
        var linear = mode == "linear"
        var nearest = mode.byte_length() == 0 or mode == "nearest"
        var s = List[Int]()
        var sc = List[Float64]()
        var zi = self._in(k, 3)
        var si = self._in(k, 2)
        if zi >= 0 and self.values[zi].numel() > 0:
            s = self.values[zi].int_list()
            for _ in range(x.rank()):
                sc.append(0.0)
        elif si >= 0 and self.values[si].numel() > 0:
            for d in range(x.rank()):
                var f = self.values[si].get(d)
                sc.append(f)
                s.append(Int(floor(Float64(x.shape[d]) * f)))
        else:
            raise Error("Resize needs scales or sizes")
        var fast = x.rank() == 4 and x.is_float() and len(s) == 4 and s[0] == x.shape[0] and s[1] == x.shape[1]
        if nearest:
            if node.attr_s("coordinate_transformation_mode") != "asymmetric" or node.attr_s("nearest_mode") != "floor":
                raise Error("Resize: only nearest/floor/asymmetric is supported")
            if fast:
                return resize2d(self.pool, x, s[2], s[3], False, "asymmetric", 0.0, 0.0)
            return resize_nearest(x, s)
        if not linear:
            raise Error("Resize: mode " + mode + " is not supported")
        if cm == "tf_crop_and_resize":
            raise Error("Resize: tf_crop_and_resize is not supported")
        var cmode = cm if cm.byte_length() > 0 else String("half_pixel")
        if fast and sc[0] <= 1.0 and sc[1] <= 1.0:
            return resize2d(self.pool, x, s[2], s[3], True, cmode, sc[2], sc[3])
        return resize_linear(x, s, sc, cmode)

    def keep_value(mut self, name: String) raises:
        """Keep an intermediate value alive after `run()` so `output(name)` can read it."""
        var found = self.ids.get(name)
        if not found:
            raise Error("ONNX: no value named " + name)
        var v = found.value()
        self.last_use[v] = len(self.nodes)
        self.output_ids.append(v)


def _attention_equations(e1: String, e2: String) -> Bool:
    """e1 = "X L H D, X S H D -> X H L S" and e2 = "X H L S, X S H D -> X L H D" (X: optional batch
    labels), each with its own letters."""
    var p1 = e1.replace(" ", "").split("->")
    var p2 = e2.replace(" ", "").split("->")
    if len(p1) != 2 or len(p2) != 2:
        return False
    var i1 = p1[0].split(",")
    var i2 = p2[0].split(",")
    if len(i1) != 2 or len(i2) != 2:
        return False
    var q = String(i1[0])
    var kk = String(i1[1])
    var o1 = String(p1[1])
    var a = String(i2[0])
    var v = String(i2[1])
    var o2 = String(p2[1])
    var r = q.byte_length()
    if r < 3 or kk.byte_length() != r or o1.byte_length() != r or a.byte_length() != r or v.byte_length() != r \
            or o2.byte_length() != r:
        return False
    var nb = r - 3
    var X = String(q[byte=0:nb])
    if String(kk[byte=0:nb]) != X or String(o1[byte=0:nb]) != X:
        return False
    var L = String(q[byte=nb])
    var H = String(q[byte=nb + 1])
    var D = String(q[byte=nb + 2])
    var S = String(kk[byte=nb])
    if String(kk[byte=nb + 1]) != H or String(kk[byte=nb + 2]) != D or L == S or L == H or L == D or S == H or S == D or H == D:
        return False
    if o1 != X + H + L + S:
        return False
    var X2 = String(a[byte=0:nb])
    if String(v[byte=0:nb]) != X2 or String(o2[byte=0:nb]) != X2:
        return False
    var H2 = String(a[byte=nb])
    var L2 = String(a[byte=nb + 1])
    var S2 = String(a[byte=nb + 2])
    if String(v[byte=nb]) != S2 or String(v[byte=nb + 1]) != H2:
        return False
    var D2 = String(v[byte=nb + 2])
    return o2 == X2 + L2 + H2 + D2 and L2 != S2 and H2 != D2 and L2 != H2 and S2 != D2


def _trace_line(name: String, t: Tensor) -> String:
    var s = 0.0
    var a = 0.0
    for e in range(t.numel()):
        var v = t.get(e)
        s += v
        a += v if v >= 0 else -v
    return name + "\t" + String(t.dtype) + "\t" + shape_str(t.shape) + "\t" + String(s) + "\t" + String(a) + "\n"


# ============================================================================
# Extended ONNX Opset Kernels: Pooling, GroupNorm, RMSNorm, Attention & RoPE
# ============================================================================


def _pool_out_dim(in_d: Int, k: Int, stride: Int, pad_b: Int, pad_e: Int, dil: Int, ceil_mode: Bool) -> Int:
    var safe_s = max(1, stride)
    var eff_k = (max(1, k) - 1) * max(1, dil) + 1
    var num = in_d + pad_b + pad_e - eff_k
    if num < 0:
        return 0
    if ceil_mode:
        return (num + safe_s - 1) // safe_s + 1
    return num // safe_s + 1


def _pool_resolve_pad_and_out(
    in_d: Int,
    k: Int,
    stride: Int,
    dil: Int,
    pad_b: Int,
    pad_e: Int,
    ceil_mode: Bool,
    auto_pad: String,
) -> Tuple[Int, Int, Int]:
    var safe_s = max(1, stride)
    var eff_k = (max(1, k) - 1) * max(1, dil) + 1
    if auto_pad == "SAME_UPPER" or auto_pad == "SAME_LOWER":
        var out_d = max(1, (in_d + safe_s - 1) // safe_s)
        var pad_tot = max(0, (out_d - 1) * safe_s + eff_k - in_d)
        var pb = pad_tot // 2 if auto_pad == "SAME_UPPER" else (pad_tot - pad_tot // 2)
        var pe = pad_tot - pb
        return (out_d, pb, pe)
    if auto_pad == "VALID":
        var out_d = max(1, _pool_out_dim(in_d, k, safe_s, 0, 0, dil, ceil_mode))
        return (out_d, 0, 0)
    var out_d = max(1, _pool_out_dim(in_d, k, safe_s, pad_b, pad_e, dil, ceil_mode))
    return (out_d, pad_b, pad_e)


def onnx_max_pool(
    x: Tensor,
    kernel_shape: List[Int],
    strides: List[Int] = List[Int](),
    pads: List[Int] = List[Int](),
    dilations: List[Int] = List[Int](),
    ceil_mode: Bool = False,
    auto_pad: String = "NOTSET",
) -> Tensor:
    """ONNX `MaxPool` supporting 1D `(N, C, L)` and 2D `(N, C, H, W)` float tensors,
    `auto_pad` (`SAME_UPPER`, `SAME_LOWER`, `VALID`, `NOTSET`), and `stride > 0` guards."""
    var r = x.rank()
    if r != 3 and r != 4:
        return x.copy()
    var N = x.shape[0]
    var C = x.shape[1]
    if r == 3:
        var L = x.shape[2]
        var k = max(1, kernel_shape[0] if len(kernel_shape) > 0 else 2)
        var st = max(1, strides[0] if len(strides) > 0 else 1)
        var p0_in = pads[0] if len(pads) > 0 else 0
        var p1_in = pads[1] if len(pads) > 1 else p0_in
        var dil = max(1, dilations[0] if len(dilations) > 0 else 1)
        var rp = _pool_resolve_pad_and_out(L, k, st, dil, p0_in, p1_in, ceil_mode, auto_pad)
        var out_l = rp[0]
        var p0 = rp[1]
        var out = List[Float32](length=N * C * out_l, fill=Float32(0.0))
        for n in range(N):
            for c in range(C):
                var in_base = (n * C + c) * L
                var out_base = (n * C + c) * out_l
                for ol in range(out_l):
                    var best = Float32(-3.4e38)
                    var any_v = False
                    for ki in range(k):
                        var il = ol * st - p0 + ki * dil
                        if il >= 0 and il < L:
                            var v = Float32(x.get(in_base + il))
                            if (not any_v) or v > best:
                                best = v
                                any_v = True
                    out[out_base + ol] = best if any_v else Float32(0.0)
        return Tensor.floats([N, C, out_l], out^)

    var H = x.shape[2]; var W = x.shape[3]
    var kh = max(1, kernel_shape[0] if len(kernel_shape) > 0 else 2)
    var kw = max(1, kernel_shape[1] if len(kernel_shape) > 1 else kh)
    var sh = max(1, strides[0] if len(strides) > 0 else 1)
    var sw = max(1, strides[1] if len(strides) > 1 else sh)
    var ph0_in = pads[0] if len(pads) > 0 else 0
    var pw0_in = pads[1] if len(pads) > 1 else ph0_in
    var ph1_in = pads[2] if len(pads) > 2 else ph0_in
    var pw1_in = pads[3] if len(pads) > 3 else pw0_in
    var dh = max(1, dilations[0] if len(dilations) > 0 else 1)
    var dw = max(1, dilations[1] if len(dilations) > 1 else dh)
    var rph = _pool_resolve_pad_and_out(H, kh, sh, dh, ph0_in, ph1_in, ceil_mode, auto_pad)
    var rpw = _pool_resolve_pad_and_out(W, kw, sw, dw, pw0_in, pw1_in, ceil_mode, auto_pad)
    var out_h = rph[0]; var ph0 = rph[1]
    var out_w = rpw[0]; var pw0 = rpw[1]
    var out = List[Float32](length=N * C * out_h * out_w, fill=Float32(0.0))
    for n in range(N):
        for c in range(C):
            var in_base = (n * C + c) * H * W
            var out_base = (n * C + c) * out_h * out_w
            for oh in range(out_h):
                for ow in range(out_w):
                    var best = Float32(-3.4e38)
                    var any_v = False
                    for ky in range(kh):
                        var iy = oh * sh - ph0 + ky * dh
                        if iy < 0 or iy >= H:
                            continue
                        for kx in range(kw):
                            var ix = ow * sw - pw0 + kx * dw
                            if ix >= 0 and ix < W:
                                var v = Float32(x.get(in_base + iy * W + ix))
                                if (not any_v) or v > best:
                                    best = v
                                    any_v = True
                    out[out_base + oh * out_w + ow] = best if any_v else Float32(0.0)
    return Tensor.floats([N, C, out_h, out_w], out^)


def onnx_average_pool(
    x: Tensor,
    kernel_shape: List[Int],
    strides: List[Int] = List[Int](),
    pads: List[Int] = List[Int](),
    count_include_pad: Bool = False,
    ceil_mode: Bool = False,
    auto_pad: String = "NOTSET",
) -> Tensor:
    """ONNX `AveragePool` supporting 1D `(N, C, L)` and 2D `(N, C, H, W)` float tensors,
    `auto_pad` (`SAME_UPPER`, `SAME_LOWER`, `VALID`, `NOTSET`), and `stride > 0` guards."""
    var r = x.rank()
    if r != 3 and r != 4:
        return x.copy()
    var N = x.shape[0]
    var C = x.shape[1]
    if r == 3:
        var L = x.shape[2]
        var k = max(1, kernel_shape[0] if len(kernel_shape) > 0 else 2)
        var st = max(1, strides[0] if len(strides) > 0 else 1)
        var p0_in = pads[0] if len(pads) > 0 else 0
        var p1_in = pads[1] if len(pads) > 1 else p0_in
        var rp = _pool_resolve_pad_and_out(L, k, st, 1, p0_in, p1_in, ceil_mode, auto_pad)
        var out_l = rp[0]; var p0 = rp[1]
        var out = List[Float32](length=N * C * out_l, fill=Float32(0.0))
        for n in range(N):
            for c in range(C):
                var in_base = (n * C + c) * L
                var out_base = (n * C + c) * out_l
                for ol in range(out_l):
                    var acc = Float64(0.0)
                    var cnt = 0
                    for ki in range(k):
                        var il = ol * st - p0 + ki
                        if il >= 0 and il < L:
                            acc += x.get(in_base + il)
                            cnt += 1
                        elif count_include_pad:
                            cnt += 1
                    out[out_base + ol] = Float32(acc / Float64(max(1, cnt)))
        return Tensor.floats([N, C, out_l], out^)

    var H = x.shape[2]; var W = x.shape[3]
    var kh = max(1, kernel_shape[0] if len(kernel_shape) > 0 else 2)
    var kw = max(1, kernel_shape[1] if len(kernel_shape) > 1 else kh)
    var sh = max(1, strides[0] if len(strides) > 0 else 1)
    var sw = max(1, strides[1] if len(strides) > 1 else sh)
    var ph0_in = pads[0] if len(pads) > 0 else 0
    var pw0_in = pads[1] if len(pads) > 1 else ph0_in
    var ph1_in = pads[2] if len(pads) > 2 else ph0_in
    var pw1_in = pads[3] if len(pads) > 3 else pw0_in
    var rph = _pool_resolve_pad_and_out(H, kh, sh, 1, ph0_in, ph1_in, ceil_mode, auto_pad)
    var rpw = _pool_resolve_pad_and_out(W, kw, sw, 1, pw0_in, pw1_in, ceil_mode, auto_pad)
    var out_h = rph[0]; var ph0 = rph[1]
    var out_w = rpw[0]; var pw0 = rpw[1]
    var out = List[Float32](length=N * C * out_h * out_w, fill=Float32(0.0))
    for n in range(N):
        for c in range(C):
            var in_base = (n * C + c) * H * W
            var out_base = (n * C + c) * out_h * out_w
            for oh in range(out_h):
                for ow in range(out_w):
                    var acc = Float64(0.0)
                    var cnt = 0
                    for ky in range(kh):
                        var iy = oh * sh - ph0 + ky
                        for kx in range(kw):
                            var ix = ow * sw - pw0 + kx
                            if iy >= 0 and iy < H and ix >= 0 and ix < W:
                                acc += x.get(in_base + iy * W + ix)
                                cnt += 1
                            elif count_include_pad:
                                cnt += 1
                    out[out_base + oh * out_w + ow] = Float32(acc / Float64(max(1, cnt)))
    return Tensor.floats([N, C, out_h, out_w], out^)


def onnx_global_average_pool(x: Tensor) -> Tensor:
    """ONNX `GlobalAveragePool`: reduces all spatial dimensions `(N, C, D1, ...) -> (N, C, 1, ...)`."""
    var r = x.rank()
    if r < 3:
        return x.copy()
    var N = x.shape[0]
    var C = x.shape[1]
    var spatial = 1
    var out_shape = List[Int](capacity=r)
    out_shape.append(N)
    out_shape.append(C)
    for d in range(2, r):
        spatial *= x.shape[d]
        out_shape.append(1)
    var out = List[Float32](length=N * C, fill=Float32(0.0))
    var inv_s = 1.0 / Float64(max(1, spatial))
    for n in range(N):
        for c in range(C):
            var base = (n * C + c) * spatial
            var acc = Float64(0.0)
            for s in range(spatial):
                acc += x.get(base + s)
            out[n * C + c] = Float32(acc * inv_s)
    return Tensor.floats(out_shape^, out^)


def onnx_group_norm(
    x: Tensor,
    scale: Tensor,
    bias: Tensor,
    num_groups: Int,
    epsilon: Float32 = Float32(1e-5),
) -> Tensor:
    """ONNX `GroupNormalization` (opset 18/21): normalizes `(N, C, spatial...)` across `num_groups` channel groups."""
    var r = x.rank()
    if r < 2:
        return x.copy()
    var N = x.shape[0]
    var C = x.shape[1]
    var G = max(1, min(num_groups, C))
    var spatial = 1
    for d in range(2, r):
        spatial *= x.shape[d]
    var out = List[Float32](length=x.numel(), fill=Float32(0.0))
    var s_len = scale.numel()
    var b_len = bias.numel()

    for n in range(N):
        for g in range(G):
            var c0 = (g * C) // G
            var c1 = ((g + 1) * C) // G
            var cnt = (c1 - c0) * spatial
            if cnt <= 0:
                continue
            var mean = Float64(0.0)
            for c in range(c0, c1):
                var base = (n * C + c) * spatial
                for s in range(spatial):
                    mean += x.get(base + s)
            mean /= Float64(cnt)
            var var_acc = Float64(0.0)
            for c in range(c0, c1):
                var base = (n * C + c) * spatial
                for s in range(spatial):
                    var d = x.get(base + s) - mean
                    var_acc += d * d
            var inv_std = 1.0 / sqrt(var_acc / Float64(cnt) + Float64(epsilon))
            for c in range(c0, c1):
                var sc = scale.get(c) if s_len == C else (scale.get(g) if s_len == G else 1.0)
                var bi = bias.get(c) if b_len == C else (bias.get(g) if b_len == G else 0.0)
                var base = (n * C + c) * spatial
                for s in range(spatial):
                    var norm_v = (x.get(base + s) - mean) * inv_std
                    out[base + s] = Float32(norm_v * sc + bi)
    return Tensor.floats(x.shape.copy(), out^)


def onnx_rms_norm(
    x: Tensor,
    scale: Tensor,
    axis: Int = -1,
    epsilon: Float32 = Float32(1e-5),
) -> Tensor:
    """ONNX `RMSNormalization` / `SimplifiedLayerNormalization`: `y = x / sqrt(mean(x^2) + eps) * scale`."""
    var r = x.rank()
    if r == 0 or x.numel() == 0:
        return x.copy()
    var ax = norm_axis(axis, r)
    var outer = 1
    for d in range(ax):
        outer *= x.shape[d]
    var inner = 1
    for d in range(ax, r):
        inner *= x.shape[d]
    var out = List[Float32](length=x.numel(), fill=Float32(0.0))
    var s_len = scale.numel()
    for o in range(outer):
        var base = o * inner
        var sq = Float64(0.0)
        for i in range(inner):
            var v = x.get(base + i)
            sq += v * v
        var inv_rms = 1.0 / sqrt(sq / Float64(max(1, inner)) + Float64(epsilon))
        for i in range(inner):
            var sc = scale.get(i % s_len) if s_len > 0 else 1.0
            out[base + i] = Float32(x.get(base + i) * inv_rms * sc)
    return Tensor.floats(x.shape.copy(), out^)


def _mha_mask_at(
    mask: Tensor,
    b: Int,
    h: Int,
    sq: Int,
    sk: Int,
    B: Int,
    S_q: Int,
    S_k: Int,
) -> Float64:
    var mr = mask.rank()
    if mr == 4:
        var d0 = mask.shape[0]; var d1 = mask.shape[1]; var d2 = mask.shape[2]; var d3 = mask.shape[3]
        var i0 = 0 if d0 == 1 else min(d0 - 1, b)
        var i1 = 0 if d1 == 1 else min(d1 - 1, h)
        var i2 = 0 if d2 == 1 else min(d2 - 1, sq)
        var i3 = 0 if d3 == 1 else min(d3 - 1, sk)
        return mask.get(((i0 * d1 + i1) * d2 + i2) * d3 + i3)
    if mr == 3:
        var d0 = mask.shape[0]; var d1 = mask.shape[1]; var d2 = mask.shape[2]
        var i0 = 0 if d0 == 1 else min(d0 - 1, b)
        var i1 = 0 if d1 == 1 else min(d1 - 1, sq)
        var i2 = 0 if d2 == 1 else min(d2 - 1, sk)
        return mask.get((i0 * d1 + i1) * d2 + i2)
    if mr == 2:
        var d0 = mask.shape[0]; var d1 = mask.shape[1]
        var i1 = 0 if d1 == 1 else min(d1 - 1, sk)
        var i0: Int
        if d0 == 1:
            i0 = 0
        elif d0 == B and d0 != S_q:
            i0 = min(d0 - 1, b)
        else:
            i0 = min(d0 - 1, sq)
        return mask.get(i0 * d1 + i1)
    if mr == 1:
        var d0 = mask.shape[0]
        return mask.get(0 if d0 == 1 else min(d0 - 1, sk))
    return mask.get(0)


def onnx_multi_head_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    num_heads: Int = 1,
    scale_override: Float32 = Float32(0.0),
    has_mask: Bool = False,
    mask: Tensor = Tensor(),
) -> Tensor:
    """ONNX `MultiHeadAttention` / `Attention` supporting 3D `(B, S, H*D)` and 4D `(B, H, S, D)` Q/K/V,
    GQA/MQA (`H_kv <= H_q`, `k_head = h // (H_q // H_kv)`), proper mask broadcasting, and dynamic `max_s`."""
    var qr = q.rank()
    if qr != 3 and qr != 4:
        return q.copy()
    var is_4d = qr == 4
    var B = q.shape[0]
    var H_q = q.shape[1] if is_4d else max(1, num_heads)
    var S_q = q.shape[2] if is_4d else q.shape[1]
    var S_k = k.shape[2] if is_4d else k.shape[1]
    var D = q.shape[3] if is_4d else (q.shape[2] // H_q)
    if D <= 0 or S_q <= 0 or S_k <= 0:
        return q.copy()
    var H_k = k.shape[1] if is_4d else max(1, k.shape[2] // D)
    var H_v = v.shape[1] if is_4d else H_k
    var D_v = v.shape[3] if is_4d else (v.shape[2] // max(1, H_v))
    if D_v <= 0 or H_k <= 0 or H_v <= 0:
        return q.copy()
    var kv_group_k = max(1, H_q // H_k)
    var kv_group_v = max(1, H_q // H_v)
    var sc = Float64(scale_override) if scale_override > Float32(0.0) else (1.0 / sqrt(Float64(D)))
    var out_shape = List[Int]()
    if is_4d:
        out_shape.append(B); out_shape.append(H_q); out_shape.append(S_q); out_shape.append(D_v)
    else:
        out_shape.append(B); out_shape.append(S_q); out_shape.append(H_q * D_v)
    var out = List[Float32](length=B * H_q * S_q * D_v, fill=Float32(0.0))
    var scores = List[Float64](length=S_k, fill=0.0)
    var mask_n = mask.numel() if has_mask else 0

    for b in range(B):
        for h in range(H_q):
            var k_head = min(H_k - 1, h // kv_group_k)
            var v_head = min(H_v - 1, h // kv_group_v)
            for sq in range(S_q):
                for sk in range(S_k):
                    var dot = Float64(0.0)
                    for d in range(D):
                        var qi = (((b * H_q + h) * S_q + sq) * D + d) if is_4d else ((b * S_q + sq) * (H_q * D) + h * D + d)
                        var ki = (((b * H_k + k_head) * S_k + sk) * D + d) if is_4d else ((b * S_k + sk) * (H_k * D) + k_head * D + d)
                        dot += q.get(qi) * k.get(ki)
                    var val = dot * sc
                    if mask_n > 0:
                        val += _mha_mask_at(mask, b, h, sq, sk, B, S_q, S_k)
                    scores[sk] = val
                var max_s = scores[0]
                for sk in range(1, S_k):
                    if scores[sk] > max_s:
                        max_s = scores[sk]
                var sum_e = Float64(0.0)
                for sk in range(S_k):
                    var e = exp(scores[sk] - max_s)
                    scores[sk] = e
                    sum_e += e
                var inv_e = 1.0 / max(1.0e-30, sum_e)
                for dv in range(D_v):
                    var acc = Float64(0.0)
                    for sk in range(S_k):
                        var vi = (((b * H_v + v_head) * S_k + sk) * D_v + dv) if is_4d else ((b * S_k + sk) * (H_v * D_v) + v_head * D_v + dv)
                        acc += (scores[sk] * inv_e) * v.get(vi)
                    var oi = (((b * H_q + h) * S_q + sq) * D_v + dv) if is_4d else ((b * S_q + sq) * (H_q * D_v) + h * D_v + dv)
                    out[oi] = Float32(acc)
    return Tensor.floats(out_shape^, out^)


def onnx_rotary_embedding(
    x: Tensor,
    position_ids: Tensor = Tensor(),
    cos_cache: Tensor = Tensor(),
    sin_cache: Tensor = Tensor(),
    has_cache: Bool = False,
    interleaved: Bool = False,
    rotary_embedding_dim: Int = 0,
    theta: Float32 = Float32(10000.0),
    num_heads: Int = 0,
) -> Tensor:
    """ONNX `RotaryEmbedding` (`RoPE`) supporting `(B, H, S, D)` and 3D `(B, S, H*D)` tensors with
    explicit `(cos_cache, sin_cache)` or analytic `theta` frequencies, `INT` `rotary_embedding_dim`,
    3D `num_heads` reshaping, and non-negative `pos` clamping."""
    var r = x.rank()
    if r != 3 and r != 4:
        return x.copy()
    var is_4d = r == 4
    var B = x.shape[0]
    var H: Int
    var S: Int
    var D: Int
    if is_4d:
        H = x.shape[1]
        S = x.shape[2]
        D = x.shape[3]
    else:
        S = x.shape[1]
        if num_heads > 0 and x.shape[2] % num_heads == 0:
            H = num_heads
            D = x.shape[2] // num_heads
        else:
            H = 1
            D = x.shape[2]
    var rot_dim = rotary_embedding_dim if rotary_embedding_dim > 0 else D
    rot_dim = min(D, (rot_dim // 2) * 2)
    var half = rot_dim // 2
    var out = List[Float32](length=x.numel(), fill=Float32(0.0))
    for i in range(x.numel()):
        out[i] = Float32(x.get(i))

    var has_pos = position_ids.numel() > 0
    var cache_cols = cos_cache.shape[cos_cache.rank() - 1] if (has_cache and cos_cache.rank() >= 1) else half
    var th = Float64(theta) if theta > Float32(0.0) else 10000.0

    for b in range(B):
        for s in range(S):
            var pos = s
            if has_pos:
                var pidx = (b * S + s) % position_ids.numel()
                pos = max(0, position_ids.int_at(pidx))
            for h in range(H):
                var base = (((b * H + h) * S + s) * D) if is_4d else ((b * S + s) * (H * D) + h * D)
                for k in range(half):
                    var c_val: Float64
                    var s_val: Float64
                    if has_cache and cos_cache.numel() > 0 and sin_cache.numel() > 0:
                        var ci = (pos * cache_cols + k) % cos_cache.numel()
                        c_val = cos_cache.get(ci)
                        s_val = sin_cache.get(ci % sin_cache.numel())
                    else:
                        var freq = 1.0 / pow(th, Float64(2 * k) / Float64(max(2, rot_dim)))
                        var ang = Float64(pos) * freq
                        c_val = cos(ang)
                        s_val = sin(ang)
                    var i0 = base + (2 * k if interleaved else k)
                    var i1 = base + (2 * k + 1 if interleaved else (k + half))
                    var x0 = x.get(i0)
                    var x1 = x.get(i1)
                    out[i0] = Float32(x0 * c_val - x1 * s_val)
                    out[i1] = Float32(x0 * s_val + x1 * c_val)
    return Tensor.floats(x.shape.copy(), out^)
