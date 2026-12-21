"""MAX GPU backend for the ONNX interpreter.

Weights upload once, as [k, n] row-major device buffers (Gemm's transB and Conv weights are
transposed on upload), and stay resident. Matrix products use a 128 x 128 tiled SGEMM (split-K
for a handful of rows); a sparse-conv gather-GEMM, fused attention, element-wise, LayerNorm,
row-gather and strided-copy (Split / Concat) kernels complete the set. Activations live in a
pool of device buffers (`alloc` / `release`), so a chain of GPU ops never touches the host:
`OnnxModel` downloads a value only when a CPU op reads it (`download`, one synchronisation).
"""

from std.atomic import Atomic
from std.collections import Dict
from std.ffi import external_call
from std.math import exp, erf, tanh, sqrt
from std.sys import is_nvidia_gpu
from std.sys._assembly import inlined_assembly
from std.utils import StaticTuple
from max.gpu import global_idx, thread_idx, block_idx, barrier
from max.gpu.compute.mma import mma
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_down
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from max._driver.max_license.device_context_dispatch.device_context import use_legacy_backend
from max.gpu.host._legacy._nvidia_cuda import CUDA
from max.gpu.host._legacy._amdgpu_hip import HIP
from std.memory import bitcast, stack_allocation
from flint.ml.tensor import fptr_at, bf16_round, DT_F16, DT_BF16, DT_I8, DT_F32


def max_stream_handle(ctx: DeviceContext[]) -> Int:
    """Return the underlying raw CUDA (`CUstream`) or HIP (`hipStream_t`) stream handle for `ctx`, or 0."""
    try:
        var api = ctx.api()
        var st = ctx.stream()
        if api == "cuda" or api == "hip":
            comptime if use_legacy_backend():
                var legacy = st.unwrap_legacy()
                if api == "cuda":
                    var stream = CUDA(legacy)
                    return Int(stream.value()) if stream else 0
                var stream = HIP(legacy)
                return Int(stream.value()) if stream else 0
            else:
                return Int(st._native_stream())
    except:
        pass
    return 0


def try_create_max_context() -> Optional[DeviceContext[]]:
    """Attempt to initialize a persistent MAX GPU `DeviceContext` (returns `None` when no GPU is present)."""
    try:
        return DeviceContext()
    except:
        return None

comptime BLOCK: Int = 128
comptime ROWS: Int = 8
comptime SLICE_K: Int = 64


def _mm_partial(a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin],
                part: Pointer[Float32, MutAnyOrigin], m: Int32, k: Int32, n: Int32, slices: Int32):
    """part[s, i, j] = sum over k in slice s of A[i, k] * B[k, j]."""
    var tid = Int(global_idx.x)
    var nn = Int(n)
    var j = tid % nn
    var s = tid // nn
    if s >= Int(slices):
        return
    var mm = Int(m)
    var kn = Int(k)
    var k0 = s * SLICE_K
    var k1 = min(kn, k0 + SLICE_K)
    var i0 = 0
    while i0 < mm:
        var acc = SIMD[DType.float32, ROWS](0)
        var rows = min(ROWS, mm - i0)
        for kk in range(k0, k1):
            var w = b.unsafe_offset(kk * nn + j).unsafe_load()
            var x = SIMD[DType.float32, ROWS](0)
            comptime for r in range(ROWS):
                if r < rows:
                    x[r] = a.unsafe_offset((i0 + r) * kn + kk).unsafe_load()
            acc += x * w
        comptime for r in range(ROWS):
            if r < rows:
                part.unsafe_offset((s * mm + i0 + r) * nn + j).unsafe_store(acc[r])
        i0 += ROWS


def _mm_reduce(part: Pointer[Float32, MutAnyOrigin], c: Pointer[Float32, MutAnyOrigin],
               bias: Pointer[Float32, MutAnyOrigin], m: Int32, n: Int32, slices: Int32, has_bias: Int32):
    var e = Int(global_idx.x)
    var total = Int(m) * Int(n)
    if e >= total:
        return
    var acc: Float32 = 0
    if has_bias != 0:
        acc = bias.unsafe_offset(e % Int(n)).unsafe_load()
    for s in range(Int(slices)):
        acc += part.unsafe_offset(s * total + e).unsafe_load()
    c.unsafe_offset(e).unsafe_store(acc)


comptime TBM: Int = 128
comptime TBN: Int = 128
comptime TBK: Int = 8
comptime TT: Int = 8          # outputs per thread along each axis (16 x 16 threads)
comptime V8G = SIMD[DType.float32, 8]


def _mm_tiled[GATHER: Bool](a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin],
              c: Pointer[Float32, MutAnyOrigin], bias: Pointer[Float32, MutAnyOrigin],
              m: Int32, k: Int32, n: Int32, has_bias: Int32, tiles_n: Int32,
              idx: Pointer[Float32, MutAnyOrigin], cin: Int32, slots: Int32):
    """C = A[m,k] @ B[k,n] (+ bias): 128 x 128 output tile per block, 8 x 8 per thread, K in
    steps of 8 through shared memory (A stored transposed so both operands read as rows).
    GATHER: A is implicit, A[r, j * cin + ch] = x[idx[r, j], ch] with x = `a` ([rows, cin]) and
    idx [m, slots] row numbers stored as floats (sparse-conv neighbour gather)."""
    var As = stack_allocation[TBK * TBM, Float32, address_space=AddressSpace.shared]()
    var Bs = stack_allocation[TBK * TBN, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var tx = t % 16
    var ty = t // 16
    var blk = Int(block_idx.x)
    var bn = blk % Int(tiles_n)
    var bm = blk // Int(tiles_n)
    var mm = Int(m)
    var kn = Int(k)
    var nn = Int(n)
    var row0 = bm * TBM
    var col0 = bn * TBN
    var acc0 = V8G(0)
    var acc1 = V8G(0)
    var acc2 = V8G(0)
    var acc3 = V8G(0)
    var acc4 = V8G(0)
    var acc5 = V8G(0)
    var acc6 = V8G(0)
    var acc7 = V8G(0)
    var k0 = 0
    while k0 < kn:
        # A tile [128 rows, 8 k] -> As[unsafe_offset=k][row]; 4 elements per thread
        comptime for q in range(4):
            var e = t * 4 + q
            var r = e // TBK
            var kk = e % TBK
            var gr = row0 + r
            var gk = k0 + kk
            var v: Float32 = 0
            if gr < mm and gk < kn:
                comptime if GATHER:
                    var ci = Int(cin)
                    var row = Int(idx.unsafe_offset(gr * Int(slots) + gk // ci).unsafe_load())
                    v = a.unsafe_offset(row * ci + gk % ci).unsafe_load()
                else:
                    v = a.unsafe_offset(gr * kn + gk).unsafe_load()
            As[unsafe_offset=kk * TBM + r] = v
        # B tile [8 k, 128 cols] -> Bs[unsafe_offset=k][col]
        comptime for q in range(4):
            var e = t * 4 + q
            var kk = e // TBN
            var cc = e % TBN
            var gk = k0 + kk
            var gc = col0 + cc
            var v: Float32 = 0
            if gk < kn and gc < nn:
                v = b.unsafe_offset(gk * nn + gc).unsafe_load()
            Bs[unsafe_offset=kk * TBN + cc] = v
        barrier()
        comptime for kk in range(TBK):
            var bv = V8G(0)
            comptime for j in range(8):
                bv[j] = Bs[unsafe_offset=kk * TBN + tx * TT + j]
            acc0 += As[unsafe_offset=kk * TBM + ty * TT + 0] * bv
            acc1 += As[unsafe_offset=kk * TBM + ty * TT + 1] * bv
            acc2 += As[unsafe_offset=kk * TBM + ty * TT + 2] * bv
            acc3 += As[unsafe_offset=kk * TBM + ty * TT + 3] * bv
            acc4 += As[unsafe_offset=kk * TBM + ty * TT + 4] * bv
            acc5 += As[unsafe_offset=kk * TBM + ty * TT + 5] * bv
            acc6 += As[unsafe_offset=kk * TBM + ty * TT + 6] * bv
            acc7 += As[unsafe_offset=kk * TBM + ty * TT + 7] * bv
        barrier()
        k0 += TBK
    var bvec = V8G(0)
    if has_bias != 0:
        comptime for j in range(8):
            var gc = col0 + tx * TT + j
            if gc < nn:
                bvec[j] = bias.unsafe_offset(gc).unsafe_load()
    comptime for i in range(8):
        var gr = row0 + ty * TT + i
        if gr < mm:
            var accv: V8G
            comptime if i == 0:
                accv = acc0
            elif i == 1:
                accv = acc1
            elif i == 2:
                accv = acc2
            elif i == 3:
                accv = acc3
            elif i == 4:
                accv = acc4
            elif i == 5:
                accv = acc5
            elif i == 6:
                accv = acc6
            else:
                accv = acc7
            accv += bvec
            comptime for j in range(8):
                var gc = col0 + tx * TT + j
                if gc < nn:
                    c.unsafe_offset(gr * nn + gc).unsafe_store(accv[j])


comptime AT_ROWS: Int = 128     # query rows (threads) per block
comptime AT_KEYS: Int = 32      # keys per shared-memory tile


def _attn_kernel[
    DP: Int,
    DT: DType = DType.float32,
](
    q: Pointer[Scalar[DT], MutAnyOrigin],
    k: Pointer[Scalar[DT], MutAnyOrigin],
    v: Pointer[Scalar[DT], MutAnyOrigin],
    o: Pointer[Scalar[DT], MutAnyOrigin],
    L: Int32,
    S: Int32,
    H: Int32,
    D: Int32,
    scale: Float32,
    row_blocks: Int32,
):
    """softmax(scale q k^T) v for one query row per thread (online softmax), K / V tiles of 32
    keys staged in shared memory as FP16/BF16 tiles; layouts Q [X, L, H, D], K / V [X, S, H, D]; head dim D <= DP.
    Supports native `DType.float32`, `DType.float16`, and `DType.bfloat16` activations."""
    comptime SH_DT = DType.float16 if DT == DType.float32 else DT
    var Ks = stack_allocation[AT_KEYS * DP, Scalar[SH_DT], address_space=AddressSpace.shared]()
    var Vs = stack_allocation[AT_KEYS * DP, Scalar[SH_DT], address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var rb = blk % Int(row_blocks)
    var xh = blk // Int(row_blocks)
    var hh = Int(H)
    var x = xh // hh
    var h = xh % hh
    var ll = Int(L)
    var ss = Int(S)
    var dd = Int(D)
    var l = rb * AT_ROWS + t
    var live = l < ll
    var qv = SIMD[DType.float32, DP](0)
    if live:
        var qb = ((x * ll + l) * hh + h) * dd
        for d in range(dd):
            qv[d] = Float32(q.unsafe_offset(qb + d).unsafe_load()) * scale
    var acc = SIMD[DType.float32, DP](0)
    var mx: Float32 = -3.0e38
    var den: Float32 = 0
    var s0 = 0
    while s0 < ss:
        var e = t
        while e < AT_KEYS * DP:
            var j = e // DP
            var d = e % DP
            var kv = Scalar[SH_DT](0)
            var vv = Scalar[SH_DT](0)
            if s0 + j < ss and d < dd:
                var kb = ((x * ss + s0 + j) * hh + h) * dd + d
                kv = k.unsafe_offset(kb).unsafe_load().cast[SH_DT]()
                vv = v.unsafe_offset(kb).unsafe_load().cast[SH_DT]()
            Ks[unsafe_offset=e] = kv
            Vs[unsafe_offset=e] = vv
            e += AT_ROWS
        barrier()
        if live:
            var nk = min(AT_KEYS, ss - s0)
            for j in range(nk):
                var kr = SIMD[DType.float32, DP](0)
                var vr = SIMD[DType.float32, DP](0)
                comptime for d in range(DP):
                    kr[d] = Float32(Ks[unsafe_offset=j * DP + d])
                    vr[d] = Float32(Vs[unsafe_offset=j * DP + d])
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
        s0 += AT_KEYS
    if live:
        var ob = ((x * ll + l) * hh + h) * dd
        var inv = 1.0 / den
        for d in range(dd):
            o.unsafe_offset(ob + d).unsafe_store(Scalar[DT](acc[d] * inv))


comptime AW_THREADS: Int = 128
comptime AW_ROWS: Int = 8
comptime AW_MAXD: Int = 512
comptime AW_PER: Int = AW_MAXD // AW_THREADS


def _attn_wide_kernel[
    T: DType = DType.float32
](
    q: Pointer[Scalar[T], MutAnyOrigin],
    k: Pointer[Scalar[T], MutAnyOrigin],
    v: Pointer[Scalar[T], MutAnyOrigin],
    o: Pointer[Scalar[T], MutAnyOrigin],
    L: Int32,
    S: Int32,
    H: Int32,
    D: Int32,
    scale: Float32,
    row_blocks: Int32,
):
    """Native FP16/BF16/FP32 online-softmax(scale q k^T) v for head dims up to 512 (#083)."""
    var Qs = stack_allocation[AW_ROWS * AW_MAXD, Float32, address_space=AddressSpace.shared]()
    var Ps = stack_allocation[AW_ROWS * AW_THREADS, Float32, address_space=AddressSpace.shared]()
    var Red = stack_allocation[AW_ROWS * AW_THREADS, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var rb = blk % Int(row_blocks)
    var xh = blk // Int(row_blocks)
    var hh = Int(H)
    var x = xh // hh
    var h = xh % hh
    var ll = Int(L)
    var ss = Int(S)
    var dd = Int(D)
    var l0 = rb * AW_ROWS
    for r in range(AW_ROWS):
        var l = l0 + r
        var d = t
        while d < AW_MAXD:
            var qv: Float32 = 0
            if l < ll and d < dd:
                qv = Float32(q.unsafe_offset(((x * ll + l) * hh + h) * dd + d).unsafe_load()) * scale
            Qs[unsafe_offset=r * AW_MAXD + d] = qv
            d += AW_THREADS
    barrier()
    var acc = SIMD[DType.float32, AW_ROWS * AW_PER](0)
    var mx = SIMD[DType.float32, AW_ROWS](-3.0e38)
    var den = SIMD[DType.float32, AW_ROWS](0)
    var s0 = 0
    while s0 < ss:
        var j = s0 + t
        var sc = SIMD[DType.float32, AW_ROWS](-3.0e38)
        if j < ss:
            sc = SIMD[DType.float32, AW_ROWS](0)
            var kb = ((x * ss + j) * hh + h) * dd
            for d in range(dd):
                var kv = Float32(k.unsafe_offset(kb + d).unsafe_load())
                comptime for r in range(AW_ROWS):
                    sc[r] += Qs[unsafe_offset=r * AW_MAXD + d] * kv
        comptime for r in range(AW_ROWS):
            Red[unsafe_offset=r * AW_THREADS + t] = sc[r]
        barrier()
        var w = AW_THREADS // 2
        while w > 0:
            if t < w:
                comptime for r in range(AW_ROWS):
                    var a = Red[unsafe_offset=r * AW_THREADS + t]
                    var b = Red[unsafe_offset=r * AW_THREADS + t + w]
                    Red[unsafe_offset=r * AW_THREADS + t] = a if a > b else b
            barrier()
            w //= 2
        var nmx = SIMD[DType.float32, AW_ROWS](0)
        comptime for r in range(AW_ROWS):
            var m = Red[unsafe_offset=r * AW_THREADS]
            nmx[r] = m if m > mx[r] else mx[r]
        barrier()
        comptime for r in range(AW_ROWS):
            var p: Float32 = 0
            if j < ss:
                p = exp(sc[r] - nmx[r])
            Ps[unsafe_offset=r * AW_THREADS + t] = p
            Red[unsafe_offset=r * AW_THREADS + t] = p
        barrier()
        w = AW_THREADS // 2
        while w > 0:
            if t < w:
                comptime for r in range(AW_ROWS):
                    Red[unsafe_offset=r * AW_THREADS + t] = Red[unsafe_offset=r * AW_THREADS + t] + Red[unsafe_offset=r * AW_THREADS + t + w]
            barrier()
            w //= 2
        comptime for r in range(AW_ROWS):
            var corr = exp(mx[r] - nmx[r])
            den[r] = den[r] * corr + Red[unsafe_offset=r * AW_THREADS]
            comptime for i in range(AW_PER):
                acc[r * AW_PER + i] = acc[r * AW_PER + i] * corr
            mx[r] = nmx[r]
        var nk = min(AW_THREADS, ss - s0)
        for jj in range(nk):
            var vb = ((x * ss + s0 + jj) * hh + h) * dd
            comptime for i in range(AW_PER):
                var d = t + i * AW_THREADS
                if d < dd:
                    var vv = Float32(v.unsafe_offset(vb + d).unsafe_load())
                    comptime for r in range(AW_ROWS):
                        acc[r * AW_PER + i] += Ps[unsafe_offset=r * AW_THREADS + jj] * vv
        barrier()
        s0 += AW_THREADS
    comptime for r in range(AW_ROWS):
        var l = l0 + r
        if l < ll:
            var ob = ((x * ll + l) * hh + h) * dd
            var inv = 1.0 / den[r]
            comptime for i in range(AW_PER):
                var d = t + i * AW_THREADS
                if d < dd:
                    o.unsafe_offset(ob + d).unsafe_store(Scalar[T](acc[r * AW_PER + i] * inv))


comptime FP = Pointer[Float32, MutAnyOrigin]
comptime EW_BLOCK: Int = 256
comptime LN_THREADS: Int = 256

# element-wise codes (match flint.ml.ops B_* / U_*)
comptime GB_ADD: Int = 0
comptime GB_SUB: Int = 1
comptime GB_MUL: Int = 2
comptime GB_DIV: Int = 3
comptime GB_MAX: Int = 5
comptime GB_MIN: Int = 11
comptime GU_SQRT: Int = 0
comptime GU_RELU: Int = 1
comptime GU_ABS: Int = 5
comptime GU_NEG: Int = 6
comptime GU_ERF: Int = 9
comptime GU_EXP: Int = 10
comptime GU_TANH: Int = 11
comptime GU_SIGMOID: Int = 12
comptime GU_RECIP: Int = 13
comptime GU_BF16: Int = 64  # Cast -> BFLOAT16 (rounding kept in float32); not an ONNX unary op code


def gpu_binary_supported(code: Int) -> Bool:
    return code == GB_ADD or code == GB_SUB or code == GB_MUL or code == GB_DIV or code == GB_MAX or code == GB_MIN


def gpu_unary_supported(code: Int) -> Bool:
    return code == GU_SQRT or code == GU_RELU or code == GU_ABS or code == GU_NEG or code == GU_ERF \
        or code == GU_EXP or code == GU_TANH or code == GU_SIGMOID or code == GU_RECIP


def _ew_binary_kernel[
    DT: DType = DType.float32,
](
    a: Pointer[Scalar[DT], MutAnyOrigin],
    b: Pointer[Scalar[DT], MutAnyOrigin],
    o: Pointer[Scalar[DT], MutAnyOrigin],
    n: Int32,
    period: Int32,
    mode: Int32,
    code: Int32,
    scalar: Float32,
    swap: Int32,
):
    """o[i] = a[i] op b[...]: mode 0 b[i], 1 the scalar, 2 b[i % period]; swap: b op a.
    Supports native `DType.float32`, `DType.float16`, and `DType.bfloat16` buffers."""
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    var x = Float32(a.unsafe_offset(i).unsafe_load())
    var y = scalar
    if mode == 0:
        y = Float32(b.unsafe_offset(i).unsafe_load())
    elif mode == 2:
        y = Float32(b.unsafe_offset(i % Int(period)).unsafe_load())
    if swap != 0:
        var t = x
        x = y
        y = t
    var r: Float32
    var c = Int(code)
    if c == GB_ADD:
        r = x + y
    elif c == GB_SUB:
        r = x - y
    elif c == GB_MUL:
        r = x * y
    elif c == GB_DIV:
        r = x / y
    elif c == GB_MAX:
        r = max(x, y)
    else:
        r = min(x, y)
    o.unsafe_offset(i).unsafe_store(Scalar[DT](r))


def _ew_unary_kernel[
    DT: DType = DType.float32,
](
    a: Pointer[Scalar[DT], MutAnyOrigin],
    o: Pointer[Scalar[DT], MutAnyOrigin],
    n: Int32,
    code: Int32,
):
    """Element-wise unary op supporting native `DType.float32`, `DType.float16`, and `DType.bfloat16`."""
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    var x = Float32(a.unsafe_offset(i).unsafe_load())
    var r: Float32
    var c = Int(code)
    if c == GU_ERF:
        r = erf(x)
    elif c == GU_RELU:
        r = max(x, Float32(0))
    elif c == GU_SIGMOID:
        r = 1.0 / (1.0 + exp(-x))
    elif c == GU_TANH:
        r = tanh(x)
    elif c == GU_EXP:
        r = exp(x)
    elif c == GU_SQRT:
        r = sqrt(x)
    elif c == GU_NEG:
        r = -x
    elif c == GU_ABS:
        r = abs(x)
    elif c == GU_BF16:
        r = bf16_round(x)
    else:
        r = 1.0 / x
    o.unsafe_offset(i).unsafe_store(Scalar[DT](r))


def _layer_norm_kernel[
    DT: DType = DType.float32,
](
    x: Pointer[Scalar[DT], MutAnyOrigin],
    g: Pointer[Scalar[DT], MutAnyOrigin],
    b: Pointer[Scalar[DT], MutAnyOrigin],
    o: Pointer[Scalar[DT], MutAnyOrigin],
    n: Int32,
    eps: Float32,
    has_b: Int32,
):
    """One block per row: (x - mean) / sqrt(var + eps) * g (+ b) over the last axis.
    Accumulates statistics in FP32 and supports native `DType.float32`, `DType.float16`, and `DType.bfloat16`."""
    var sh = stack_allocation[LN_THREADS, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var nn = Int(n)
    var base = Int(block_idx.x) * nn
    var s: Float32 = 0
    var i = t
    while i < nn:
        s += Float32(x.unsafe_offset(base + i).unsafe_load())
        i += LN_THREADS
    sh[unsafe_offset=t] = s
    barrier()
    var w = LN_THREADS // 2
    while w > 0:
        if t < w:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + w]
        barrier()
        w //= 2
    var mean = sh[unsafe_offset=0] / Float32(nn)
    barrier()
    var q: Float32 = 0
    i = t
    while i < nn:
        var d = Float32(x.unsafe_offset(base + i).unsafe_load()) - mean
        q += d * d
        i += LN_THREADS
    sh[unsafe_offset=t] = q
    barrier()
    w = LN_THREADS // 2
    while w > 0:
        if t < w:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + w]
        barrier()
        w //= 2
    var inv = 1.0 / sqrt(sh[unsafe_offset=0] / Float32(nn) + eps)
    i = t
    while i < nn:
        var y = (Float32(x.unsafe_offset(base + i).unsafe_load()) - mean) * inv * Float32(g.unsafe_offset(i).unsafe_load())
        if has_b != 0:
            y += Float32(b.unsafe_offset(i).unsafe_load())
        o.unsafe_offset(base + i).unsafe_store(Scalar[DT](y))
        i += LN_THREADS


def _copy_kernel(src: FP, dst: FP, total: Int32, chunk: Int32, s_stride: Int32, s_off: Int32, d_stride: Int32,
                 d_off: Int32):
    """Strided block copy: element (o, c) of `total` = outer x chunk goes from src[o * s_stride +
    s_off + c] to dst[o * d_stride + d_off + c] (Split / Concat / Slice along one axis)."""
    var e = Int(global_idx.x)
    if e >= Int(total):
        return
    var ch = Int(chunk)
    var o = e // ch
    var c = e % ch
    dst.unsafe_offset(o * Int(d_stride) + Int(d_off) + c).unsafe_store(
        src.unsafe_offset(o * Int(s_stride) + Int(s_off) + c).unsafe_load())


def _gather_rows_kernel(src: FP, idx: FP, dst: FP, total: Int32, row: Int32):
    var e = Int(global_idx.x)
    if e >= Int(total):
        return
    var rw = Int(row)
    var r = e // rw
    var src_row = Int(idx.unsafe_offset(r).unsafe_load())
    dst.unsafe_offset(e).unsafe_store(src.unsafe_offset(src_row * rw + e % rw).unsafe_load())


def _copy_u16_kernel(
    src: Pointer[UInt16, MutAnyOrigin],
    dst: Pointer[UInt16, MutAnyOrigin],
    total: Int32,
    chunk: Int32,
    s_stride: Int32,
    s_off: Int32,
    d_stride: Int32,
    d_off: Int32,
):
    """Strided 16-bit element block copy for native FP16 / BF16 Split / Concat (`#082`)."""
    var e = Int(global_idx.x)
    if e >= Int(total):
        return
    var ch = Int(chunk)
    var o = e // ch
    var c = e % ch
    dst[unsafe_offset=o * Int(d_stride) + Int(d_off) + c] = src[unsafe_offset=o * Int(s_stride) + Int(s_off) + c]


def _gather_rows_u16_kernel(
    src: Pointer[UInt16, MutAnyOrigin],
    idx: FP,
    dst: Pointer[UInt16, MutAnyOrigin],
    total: Int32,
    row: Int32,
):
    """Native 16-bit row gather for FP16 / BF16 embedding tables (`#082`)."""
    var e = Int(global_idx.x)
    if e >= Int(total):
        return
    var rw = Int(row)
    var r = e // rw
    var src_row = Int(idx.unsafe_offset(r).unsafe_load())
    dst[unsafe_offset=e] = src[unsafe_offset=src_row * rw + e % rw]


def _cast_half_to_half_kernel[SRC_T: DType, DST_T: DType](
    src: Pointer[Scalar[SRC_T], MutAnyOrigin],
    dst: Pointer[Scalar[DST_T], MutAnyOrigin],
    n: Int32,
):
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    dst[unsafe_offset=i] = Float32(src[unsafe_offset=i]).cast[DST_T]()


comptime DA_THREADS: Int = 128
comptime DA_HD: Int = 64          # OPT head dim
comptime DA_MAXT: Int = 2048      # positions (prefix + generated) a query may see


def _dec_attn_kernel(q: FP, o: FP, pk: FP, pv: FP, gk: FP, gv: FP, anc: FP, prefix_len: Int32, causal: Int32,
                     steps: Int32, beams_cap: Int32, hid: Int32, heads: Int32, scale: Float32, anc_stride: Int32):
    """OPT decoder attention, one block per (row, head): the query attends to the shared prefix
    (causally in the prefix pass) and to its beam's generated history, read through the ancestry
    table anc[row, g] (slot beam of generated step g, stored as floats)."""
    var qs = stack_allocation[DA_HD, Float32, address_space=AddressSpace.shared]()
    var sc = stack_allocation[DA_MAXT, Float32, address_space=AddressSpace.shared]()
    var red = stack_allocation[DA_THREADS, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var hh = Int(heads)
    var row = Int(block_idx.x) // hh
    var h = Int(block_idx.x) % hh
    var hd = Int(hid)
    var col = h * DA_HD
    if t < DA_HD:
        qs[unsafe_offset=t] = q.unsafe_offset(row * hd + col + t).unsafe_load() * scale
    barrier()
    var npre = Int(prefix_len)
    if causal != 0:
        npre = row + 1
    var total = npre + Int(steps)
    var bc = Int(beams_cap)
    var ast = Int(anc_stride)
    var mx: Float32 = -3.4e38
    var i = t
    while i < total:
        var kp: FP
        if i < npre:
            kp = pk.unsafe_offset(i * hd + col)
        else:
            var g = i - npre
            var b = Int(anc.unsafe_offset(row * ast + g).unsafe_load())
            kp = gk.unsafe_offset((g * bc + b) * hd + col)
        var acc = SIMD[DType.float32, 8](0)
        comptime for d8 in range(DA_HD // 8):
            var kv = kp.unsafe_offset(d8 * 8).unsafe_load[width=8]()
            var qv = SIMD[DType.float32, 8](0)
            comptime for e in range(8):
                qv[e] = qs[unsafe_offset=d8 * 8 + e]
            acc += kv * qv
        var s = acc.reduce_add()
        sc[unsafe_offset=i] = s
        mx = max(mx, s)
        i += DA_THREADS
    red[unsafe_offset=t] = mx
    barrier()
    var w = DA_THREADS // 2
    while w > 0:
        if t < w:
            red[unsafe_offset=t] = max(red[unsafe_offset=t], red[unsafe_offset=t + w])
        barrier()
        w //= 2
    var m = red[unsafe_offset=0]
    barrier()
    var sum: Float32 = 0
    i = t
    while i < total:
        var e = exp(sc[unsafe_offset=i] - m)
        sc[unsafe_offset=i] = e
        sum += e
        i += DA_THREADS
    red[unsafe_offset=t] = sum
    barrier()
    w = DA_THREADS // 2
    while w > 0:
        if t < w:
            red[unsafe_offset=t] = red[unsafe_offset=t] + red[unsafe_offset=t + w]
        barrier()
        w //= 2
    var inv = 1.0 / red[unsafe_offset=0]
    barrier()
    # output: thread (half, d) sums every other position for dim d
    var d = t % DA_HD
    var half = t // DA_HD
    var acc_o: Float32 = 0
    i = half
    while i < total:
        var vp: FP
        if i < npre:
            vp = pv.unsafe_offset(i * hd + col)
        else:
            var g = i - npre
            var b = Int(anc.unsafe_offset(row * ast + g).unsafe_load())
            vp = gv.unsafe_offset((g * bc + b) * hd + col)
        acc_o += sc[unsafe_offset=i] * vp.unsafe_offset(d).unsafe_load()
        i += DA_THREADS // DA_HD
    red[unsafe_offset=t] = acc_o
    barrier()
    if t < DA_HD:
        var r = red[unsafe_offset=t]
        comptime for k in range(1, DA_THREADS // DA_HD):
            r += red[unsafe_offset=t + k * DA_HD]
        o.unsafe_offset(row * hd + col + t).unsafe_store(r * inv)


@always_inline
def _dptr(buf: DeviceBuffer[DType.float32]) -> Pointer[Float32, MutAnyOrigin]:
    return Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _dptr_bf16(buf: DeviceBuffer[DType.bfloat16]) -> Pointer[BFloat16, MutAnyOrigin]:
    return Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))


comptime TC_ACT_NONE: Int32 = 0
comptime TC_ACT_RELU: Int32 = 1
comptime TC_ACT_TANH: Int32 = 2
comptime TC_ACT_GELU: Int32 = 3
comptime TC_ACT_SILU: Int32 = 4


@always_inline
def _apply_tc_act(v: Float32, act_mode: Int32) -> Float32:
    if act_mode == TC_ACT_RELU:
        return max(Float32(0.0), v)
    if act_mode == TC_ACT_TANH:
        return tanh(v)
    if act_mode == TC_ACT_GELU:
        return Float32(0.5) * v * (Float32(1.0) + erf(v * Float32(0.7071067811865476)))
    if act_mode == TC_ACT_SILU:
        return v / (Float32(1.0) + exp(-v))
    return v


def _mm_tc_mma_kernel[
    TRANS_B: Bool,
    ACT_DTYPE: DType = DType.float32,
    W_DTYPE: DType = DType.float32,
    OUT_DTYPE: DType = DType.float32,
    MMA_DTYPE: DType = DType.bfloat16,
](
    a: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    b: Pointer[Scalar[W_DTYPE], MutAnyOrigin],
    c: Pointer[Scalar[OUT_DTYPE], MutAnyOrigin],
    bias: FP,
    m_i: Int32,
    k_i: Int32,
    n_i: Int32,
    has_bias: Int32,
    act_mode: Int32,
):
    """Unified mixed-precision warp-cooperative Tensor-Core `mma` GEMM (`16x8x16` per warp)
    parameterized over `(ACT_DTYPE, W_DTYPE, OUT_DTYPE, MMA_DTYPE)` with shared-memory
    tile staging (`As_sh`/`Bs_sh`) and optional fused bias & activation.

    Computes `C[m, n] = act(A[m, k] @ B[k, n] + bias[n])` when `TRANS_B == False`,
    or `C[m, n] = act(A[m, k] @ B[n, k]^T + bias[n])` when `TRANS_B == True`.
    Executes hardware `max.gpu.compute.mma` (FP16 or BF16) on NVIDIA GPUs and falls back cleanly on non-NVIDIA targets.
    """
    var m = Int(m_i)
    var k = Int(k_i)
    var n = Int(n_i)
    var thread = Int(global_idx.x)
    var local_tid = Int(thread_idx.x)
    var warp_in_blk = local_tid // 32
    var lane = thread % 32
    var tile = thread // 32
    var tiles_n = (n + 7) // 8
    var row = 16 * (tile // tiles_n)
    var col = 8 * (tile % tiles_n)

    # Shared-memory MMA tile staging per 4-warp (128-thread) block:
    # 4 warps * (16x16 A tile + 8x16 B tile) = 3 KiB shared memory.
    var As_sh = stack_allocation[4 * 16 * 16, Scalar[MMA_DTYPE], address_space=AddressSpace.shared]()
    var Bs_sh = stack_allocation[4 * 8 * 16, Scalar[MMA_DTYPE], address_space=AddressSpace.shared]()
    var a_base = warp_in_blk * 256
    var b_base = warp_in_blk * 128

    comptime if is_nvidia_gpu():
        var acc = SIMD[DType.float32, 4](0)
        var group = lane // 4
        var pair = 2 * (lane % 4)
        for first in range(0, k, 16):
            # Cooperative warp load of 16x16 A tile (256 elems = 8 per lane) into shared MMA tile
            comptime for q in range(8):
                var e = lane + q * 32
                var lr = e // 16
                var lk = e % 16
                var gr = row + lr
                var gk = first + lk
                var av = Scalar[MMA_DTYPE](0)
                if gr < m and gk < k:
                    av = a.unsafe_offset(gr * k + gk).unsafe_load().cast[MMA_DTYPE]()
                As_sh[unsafe_offset=a_base + e] = av
            # Cooperative warp load of 8x16 B tile (128 elems = 4 per lane) into shared MMA tile
            comptime for q in range(4):
                var e = lane + q * 32
                var lc = e // 16
                var lk = e % 16
                var gc = col + lc
                var gk = first + lk
                var bv = Scalar[MMA_DTYPE](0)
                if gc < n and gk < k:
                    comptime if TRANS_B:
                        bv = b.unsafe_offset(gc * k + gk).unsafe_load().cast[MMA_DTYPE]()
                    else:
                        bv = b.unsafe_offset(gk * n + gc).unsafe_load().cast[MMA_DTYPE]()
                Bs_sh[unsafe_offset=b_base + e] = bv
            barrier()
            if row < m:
                var af = SIMD[MMA_DTYPE, 8](0)
                var bf = SIMD[MMA_DTYPE, 4](0)
                comptime for j in range(8):
                    var lr = group + 8 * ((j // 2) % 2)
                    var lk = pair + (j % 2) + 8 * (j // 4)
                    af[j] = As_sh[unsafe_offset=a_base + lr * 16 + lk]
                comptime for j in range(4):
                    var lk = pair + (j % 2) + 8 * (j // 2)
                    var lc = group
                    bf[j] = Bs_sh[unsafe_offset=b_base + lc * 16 + lk]
                var prev = acc
                mma(acc, af, bf, prev)
            barrier()
        if row >= m:
            return
        comptime for j in range(4):
            var r = row + group + 8 * (j // 2)
            var cc = col + pair + (j % 2)
            if r < m and cc < n:
                var v = acc[j]
                if has_bias != 0:
                    v += bias.unsafe_offset(cc).unsafe_load()
                c.unsafe_offset(r * n + cc).unsafe_store(Scalar[OUT_DTYPE](_apply_tc_act(v, act_mode)))
    else:
        if row >= m:
            return
        for j in range(lane, 128, 32):
            var r = row + j // 8
            var cc = col + j % 8
            if r < m and cc < n:
                var acc_s: Float32 = 0.0
                for kk in range(k):
                    var av = Float32(a.unsafe_offset(r * k + kk).unsafe_load())
                    var bv: Float32
                    comptime if TRANS_B:
                        bv = Float32(b.unsafe_offset(cc * k + kk).unsafe_load())
                    else:
                        bv = Float32(b.unsafe_offset(kk * n + cc).unsafe_load())
                    acc_s += av * bv
                if has_bias != 0:
                    acc_s += bias.unsafe_offset(cc).unsafe_load()
                c.unsafe_offset(r * n + cc).unsafe_store(Scalar[OUT_DTYPE](_apply_tc_act(acc_s, act_mode)))


def _mm_tc_mma_i8_kernel[
    TRANS_B: Bool,
    ACT_DTYPE: DType = DType.float32,
    OUT_DTYPE: DType = DType.float32,
](
    a: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    b_i8: Pointer[Int8, MutAnyOrigin],
    c: Pointer[Scalar[OUT_DTYPE], MutAnyOrigin],
    bias: FP,
    m_i: Int32,
    k_i: Int32,
    n_i: Int32,
    scale: Float32,
    zero_point: Int32,
    has_bias: Int32,
    act_mode: Int32,
):
    """INT8-weight Tensor-Core `mma` GEMM (`16x8x16` per warp) dequantizing INT8 weights on the fly
    into shared BF16 tiles (`Bs_sh`) and accumulating in FP32 with optional fused bias & activation."""
    var m = Int(m_i)
    var k = Int(k_i)
    var n = Int(n_i)
    var zp = Float32(Int(zero_point))
    var thread = Int(global_idx.x)
    var local_tid = Int(thread_idx.x)
    var warp_in_blk = local_tid // 32
    var lane = thread % 32
    var tile = thread // 32
    var tiles_n = (n + 7) // 8
    var row = 16 * (tile // tiles_n)
    var col = 8 * (tile % tiles_n)

    var As_sh = stack_allocation[4 * 16 * 16, BFloat16, address_space=AddressSpace.shared]()
    var Bs_sh = stack_allocation[4 * 8 * 16, BFloat16, address_space=AddressSpace.shared]()
    var a_base = warp_in_blk * 256
    var b_base = warp_in_blk * 128

    comptime if is_nvidia_gpu():
        var acc = SIMD[DType.float32, 4](0)
        var group = lane // 4
        var pair = 2 * (lane % 4)
        for first in range(0, k, 16):
            comptime for q in range(8):
                var e = lane + q * 32
                var lr = e // 16
                var lk = e % 16
                var gr = row + lr
                var gk = first + lk
                var av = BFloat16(0)
                if gr < m and gk < k:
                    av = BFloat16(Float32(a.unsafe_offset(gr * k + gk).unsafe_load()))
                As_sh[unsafe_offset=a_base + e] = av
            comptime for q in range(4):
                var e = lane + q * 32
                var lc = e // 16
                var lk = e % 16
                var gc = col + lc
                var gk = first + lk
                var bv = BFloat16(0)
                if gc < n and gk < k:
                    var qi: Int32
                    comptime if TRANS_B:
                        qi = Int32(b_i8.unsafe_offset(gc * k + gk).unsafe_load())
                    else:
                        qi = Int32(b_i8.unsafe_offset(gk * n + gc).unsafe_load())
                    bv = BFloat16((Float32(qi) - zp) * scale)
                Bs_sh[unsafe_offset=b_base + e] = bv
            barrier()
            if row < m:
                var af = SIMD[DType.bfloat16, 8](0)
                var bf = SIMD[DType.bfloat16, 4](0)
                comptime for j in range(8):
                    var lr = group + 8 * ((j // 2) % 2)
                    var lk = pair + (j % 2) + 8 * (j // 4)
                    af[j] = As_sh[unsafe_offset=a_base + lr * 16 + lk]
                comptime for j in range(4):
                    var lk = pair + (j % 2) + 8 * (j // 2)
                    var lc = group
                    bf[j] = Bs_sh[unsafe_offset=b_base + lc * 16 + lk]
                var prev = acc
                mma(acc, af, bf, prev)
            barrier()
        if row >= m:
            return
        comptime for j in range(4):
            var r = row + group + 8 * (j // 2)
            var cc = col + pair + (j % 2)
            if r < m and cc < n:
                var v = acc[j]
                if has_bias != 0:
                    v += bias.unsafe_offset(cc).unsafe_load()
                c.unsafe_offset(r * n + cc).unsafe_store(Scalar[OUT_DTYPE](_apply_tc_act(v, act_mode)))
    else:
        if row >= m:
            return
        for j in range(lane, 128, 32):
            var r = row + j // 8
            var cc = col + j % 8
            if r < m and cc < n:
                var acc_s: Float32 = 0.0
                for kk in range(k):
                    var av = Float32(a.unsafe_offset(r * k + kk).unsafe_load())
                    var qi: Int32
                    comptime if TRANS_B:
                        qi = Int32(b_i8.unsafe_offset(cc * k + kk).unsafe_load())
                    else:
                        qi = Int32(b_i8.unsafe_offset(kk * n + cc).unsafe_load())
                    acc_s += av * (Float32(qi) - zp) * scale
                if has_bias != 0:
                    acc_s += bias.unsafe_offset(cc).unsafe_load()
                c.unsafe_offset(r * n + cc).unsafe_store(Scalar[OUT_DTYPE](_apply_tc_act(acc_s, act_mode)))


def _mm_tc_mma_typed_kernel[
    ACT_DTYPE: DType,
    TRANS_B: Bool,
](
    a: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    b: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    c: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    bias: FP,
    m_i: Int32,
    k_i: Int32,
    n_i: Int32,
    has_bias: Int32,
    act_mode: Int32,
):
    """Thin alias delegating native FP16 / BF16 Tensor-Core GEMM to the unified `_mm_tc_mma_kernel`."""
    _mm_tc_mma_kernel[TRANS_B, ACT_DTYPE, ACT_DTYPE, ACT_DTYPE, ACT_DTYPE](
        a, b, c, bias, m_i, k_i, n_i, has_bias, act_mode
    )


def _act_typed_kernel[
    ACT_DTYPE: DType,
](
    x: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    res: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    n_i: Int32,
    act_mode: Int32,
    has_res: Int32,
):
    """Native FP16/BF16 in-place fused activation + optional residual add on byte-pooled VRAM."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var v = _apply_tc_act(Float32(x.unsafe_offset(i).unsafe_load()), act_mode)
    if has_res != 0:
        v += Float32(res.unsafe_offset(i).unsafe_load())
    x.unsafe_offset(i).unsafe_store(Scalar[ACT_DTYPE](v))


def _cast_f32_to_typed_kernel[
    ACT_DTYPE: DType,
](
    src: FP,
    dst: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    n_i: Int32,
):
    var i = Int(global_idx.x)
    if i < Int(n_i):
        dst.unsafe_offset(i).unsafe_store(Scalar[ACT_DTYPE](src.unsafe_offset(i).unsafe_load()))


def _cast_typed_to_f32_kernel[
    ACT_DTYPE: DType,
](
    src: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
    dst: FP,
    n_i: Int32,
):
    var i = Int(global_idx.x)
    if i < Int(n_i):
        dst.unsafe_offset(i).unsafe_store(Float32(src.unsafe_offset(i).unsafe_load()))


def launch_tc_matmul_dev[
    TRANS_B: Bool = False,
](
    ctx: DeviceContext[],
    pa: FP,
    pb: FP,
    pc: FP,
    pbias: FP,
    has_bias: Bool,
    m: Int,
    k: Int,
    n: Int,
    act_mode: Int32 = TC_ACT_NONE,
) raises:
    """Launch BF16 Tensor-Core `mma` GEMM on `ctx` with zero host round-trips."""
    if m <= 0 or k <= 0 or n <= 0:
        return
    var warps = ((m + 15) // 16) * ((n + 7) // 8)
    var threads = warps * 32
    ctx.enqueue_function[_mm_tc_mma_kernel[TRANS_B]](
        pa,
        pb,
        pc,
        pbias,
        Int32(m),
        Int32(k),
        Int32(n),
        Int32(1 if has_bias else 0),
        act_mode,
        grid_dim=(threads + 127) // 128,
        block_dim=128,
    )


comptime REDUCE_BLOCK: Int = 128
comptime REDUCE_WARPS: Int = REDUCE_BLOCK // 32  # 4


@always_inline
def _atomic_add_f32(dst: FP, val: Float32):
    """Atomic float32 addition on GPU device memory."""
    _ = Pointer[Atomic[Float32], MutAnyOrigin](
        unsafe_from_address=Int(dst)
    )[unsafe_offset=0].fetch_add(val)


@always_inline
def _block_reduce_sum_128(tid: Int, var val: Float32) -> Float32:
    """Warp-shuffle (`shuffle_down`) + shared-memory tree sum across 128 threads."""
    comptime if is_nvidia_gpu():
        var sh = stack_allocation[REDUCE_WARPS, Float32, address_space=AddressSpace.shared]()
        var lane = tid & 31
        var warp_id = tid >> 5
        comptime for step in range(5):
            val += shuffle_down(val, UInt32(16 >> step))
        if lane == 0:
            sh[unsafe_offset=warp_id] = val
        barrier()
        var block_sum: Float32 = 0.0
        if warp_id == 0:
            block_sum = sh[unsafe_offset=lane] if lane < REDUCE_WARPS else Float32(0.0)
            comptime for step in range(3, 5):  # offsets 2, 1 for 4 warps
                block_sum += shuffle_down(block_sum, UInt32(16 >> step))
        return block_sum
    else:
        var sh = stack_allocation[REDUCE_BLOCK, Float32, address_space=AddressSpace.shared]()
        sh[unsafe_offset=tid] = val
        barrier()
        var stride = REDUCE_BLOCK // 2
        while stride > 0:
            if tid < stride:
                sh[unsafe_offset=tid] = sh[unsafe_offset=tid] + sh[unsafe_offset=tid + stride]
            barrier()
            stride //= 2
        return sh[unsafe_offset=0]


def _gpu_zero_f32_kernel(buf: FP, n_i: Int32):
    var i = Int(global_idx.x)
    if i < Int(n_i):
        buf.unsafe_offset(i).unsafe_store(Float32(0.0))


def launch_zero_f32_dev(ctx: DeviceContext[], buf: FP, n: Int) raises:
    """Zero `n` float32 elements on GPU."""
    if n <= 0:
        return
    var blk = 32 if n <= 32 else 128
    ctx.enqueue_function[_gpu_zero_f32_kernel](
        buf,
        Int32(n),
        grid_dim=(n + blk - 1) // blk,
        block_dim=blk,
    )


def _gpu_reduce_sum_parallel_kernel(
    vec: FP,
    out_slot: FP,
    slot_idx: Int32,
    n_i: Int32,
    scale: Float32,
    grid_blocks: Int32,
):
    """Multi-block warp-shuffle + shared-memory parallel vector sum reduction."""
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var n = Int(n_i)
    var stride = Int(grid_blocks) * REDUCE_BLOCK
    var acc: Float32 = 0.0
    var i = bid * REDUCE_BLOCK + tid
    while i < n:
        acc += vec.unsafe_offset(i).unsafe_load()
        i += stride
    var bsum = _block_reduce_sum_128(tid, acc)
    if tid == 0:
        if Int(grid_blocks) == 1:
            out_slot.unsafe_offset(Int(slot_idx)).unsafe_store(bsum * scale)
        else:
            _atomic_add_f32(out_slot.unsafe_offset(Int(slot_idx)), bsum * scale)


def launch_reduce_sum_dev(
    ctx: DeviceContext[],
    vec: FP,
    out_slot: FP,
    slot_idx: Int,
    n: Int,
    scale: Float32 = Float32(1.0),
    zero_first: Bool = True,
) raises:
    """Parallel multi-block warp-shuffle reduction `out_slot[slot_idx] = sum(vec[0..n-1]) * scale`."""
    if n <= 0:
        if zero_first:
            launch_zero_f32_dev(ctx, out_slot.unsafe_offset(slot_idx), 1)
        return
    var blocks = max(1, min(64, (n + REDUCE_BLOCK - 1) // REDUCE_BLOCK))
    if blocks > 1 and zero_first:
        launch_zero_f32_dev(ctx, out_slot.unsafe_offset(slot_idx), 1)
    ctx.enqueue_function[_gpu_reduce_sum_parallel_kernel](
        vec,
        out_slot,
        Int32(slot_idx),
        Int32(n),
        scale,
        Int32(blocks),
        grid_dim=blocks,
        block_dim=REDUCE_BLOCK,
    )


def _gpu_reduce_bias_parallel_kernel(
    dz: FP,
    db_out: FP,
    b_i: Int32,
    cols_i: Int32,
    slices_i: Int32,
):
    """Multi-block warp-shuffle + shared-memory parallel 2D column/bias reduction `dB[cols] = sum_r dZ[r, cols]`."""
    var bid = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var b = Int(b_i)
    var cols = Int(cols_i)
    var slices = Int(slices_i)
    var col = bid // slices
    var sl = bid % slices
    if col >= cols:
        return
    var rows_per_slice = (b + slices - 1) // slices
    var r_start = sl * rows_per_slice
    var r_end = min(b, r_start + rows_per_slice)
    var acc: Float32 = 0.0
    var r = r_start + tid
    while r < r_end:
        acc += dz.unsafe_offset(r * cols + col).unsafe_load()
        r += REDUCE_BLOCK
    var bsum = _block_reduce_sum_128(tid, acc)
    if tid == 0:
        if slices == 1:
            db_out.unsafe_offset(col).unsafe_store(bsum)
        else:
            _atomic_add_f32(db_out.unsafe_offset(col), bsum)


def launch_reduce_bias_dev(
    ctx: DeviceContext[],
    dz: FP,
    db_out: FP,
    b: Int,
    cols: Int,
    zero_first: Bool = True,
) raises:
    """Parallel multi-block warp-shuffle 2D column reduction `db_out[0..cols-1] = sum_{r=0..b-1} dz[r, c]`."""
    if cols <= 0:
        return
    if b <= 0:
        if zero_first:
            launch_zero_f32_dev(ctx, db_out, cols)
        return
    var max_slices_for_cols = max(1, 2048 // max(1, cols))
    var slices = max(1, min(64, min(max_slices_for_cols, (b + REDUCE_BLOCK - 1) // REDUCE_BLOCK)))
    if slices > 1 and zero_first:
        launch_zero_f32_dev(ctx, db_out, cols)
    ctx.enqueue_function[_gpu_reduce_bias_parallel_kernel](
        dz,
        db_out,
        Int32(b),
        Int32(cols),
        Int32(slices),
        grid_dim=cols * slices,
        block_dim=REDUCE_BLOCK,
    )


def _tc_grad_w_splitk_kernel(
    dz: FP,      # [B, M]
    a_in: FP,    # [B, N]
    dw_out: FP,  # [M, N]
    b_i: Int32,
    m_i: Int32,
    n_i: Int32,
    split_k_i: Int32,
):
    """Split-K warp-cooperative BF16 Tensor-Core `mma` weight gradient `dW[M, N] = dZ[B, M]^T @ A[B, N]`."""
    var b = Int(b_i)
    var m = Int(m_i)
    var n = Int(n_i)
    var split_k = Int(split_k_i)
    var thread = Int(global_idx.x)
    var lane = thread & 31
    var warp_id = thread >> 5
    var tiles_m = (m + 15) // 16
    var tiles_n = (n + 7) // 8
    var out_warps = tiles_m * tiles_n
    if warp_id >= out_warps * split_k:
        return
    var ks = warp_id // out_warps
    var tile = warp_id % out_warps
    var row = 16 * (tile // tiles_n)
    var col = 8 * (tile % tiles_n)
    if row >= m:
        return

    var k_tiles = (b + 15) // 16
    var tiles_per_split = (k_tiles + split_k - 1) // split_k
    var k_start = ks * tiles_per_split * 16
    var k_end = min(b, (ks + 1) * tiles_per_split * 16)
    if k_start >= b:
        return

    comptime if is_nvidia_gpu():
        var acc = SIMD[DType.float32, 4](0)
        var group = lane // 4
        var pair = 2 * (lane % 4)
        for first in range(k_start, k_end, 16):
            var af = SIMD[DType.bfloat16, 8](0)
            var bf = SIMD[DType.bfloat16, 4](0)
            comptime for j in range(8):
                var r = row + group + 8 * ((j // 2) % 2)
                var inner = first + pair + (j % 2) + 8 * (j // 4)
                if r < m and inner < k_end:
                    af[j] = BFloat16(dz.unsafe_offset(inner * m + r).unsafe_load())
            comptime for j in range(4):
                var inner = first + pair + (j % 2) + 8 * (j // 2)
                var cc = col + group
                if cc < n and inner < k_end:
                    bf[j] = BFloat16(a_in.unsafe_offset(inner * n + cc).unsafe_load())
            var prev = acc
            mma(acc, af, bf, prev)
        comptime for j in range(4):
            var r = row + group + 8 * (j // 2)
            var cc = col + pair + (j % 2)
            if r < m and cc < n:
                if split_k == 1:
                    dw_out.unsafe_offset(r * n + cc).unsafe_store(acc[j])
                else:
                    _atomic_add_f32(dw_out.unsafe_offset(r * n + cc), acc[j])
    else:
        for j in range(lane, 128, 32):
            var r = row + j // 8
            var cc = col + j % 8
            if r < m and cc < n:
                var s: Float32 = 0.0
                for kk in range(k_start, k_end):
                    s += dz.unsafe_offset(kk * m + r).unsafe_load() * a_in.unsafe_offset(kk * n + cc).unsafe_load()
                if split_k == 1:
                    dw_out.unsafe_offset(r * n + cc).unsafe_store(s)
                else:
                    _atomic_add_f32(dw_out.unsafe_offset(r * n + cc), s)


def launch_tc_grad_w_dev(
    ctx: DeviceContext[],
    dz: FP,
    a_in: FP,
    dw_out: FP,
    b: Int,
    m: Int,
    n: Int,
    zero_first: Bool = True,
) raises:
    """Launch Split-K BF16 Tensor-Core `mma` weight gradient `dW[m, n] = dZ[b, m]^T @ A[b, n]`."""
    if m <= 0 or n <= 0:
        return
    if b <= 0:
        if zero_first:
            launch_zero_f32_dev(ctx, dw_out, m * n)
        return
    var out_warps = ((m + 15) // 16) * ((n + 7) // 8)
    var min_k_per_split = 32 if out_warps <= 8 else 64
    var max_splits_by_b = max(1, b // min_k_per_split)
    var target_warps = 256
    var desired_splits = max(1, (target_warps + out_warps - 1) // out_warps)
    var split_k = max(1, min(32, min(max_splits_by_b, desired_splits)))
    if split_k > 1 and zero_first:
        launch_zero_f32_dev(ctx, dw_out, m * n)
    var total_threads = out_warps * split_k * 32
    ctx.enqueue_function[_tc_grad_w_splitk_kernel](
        dz,
        a_in,
        dw_out,
        Int32(b),
        Int32(m),
        Int32(n),
        Int32(split_k),
        grid_dim=(total_threads + 127) // 128,
        block_dim=128,
    )


comptime _CTILE: Int = 16


def _mm_compact_f16_kernel(
    a: FP,
    w_f16: Pointer[Float16, MutAnyOrigin],
    c: FP,
    bias: FP,
    m: Int32,
    k: Int32,
    n: Int32,
    has_bias: Int32,
    trans_b: Int32,
    tiles_n: Int32,
):
    """Tiled 16x16 shared-memory FP16 weight dequantizing GEMM: C[m,n] = A[m,k] @ W_f16 (+ bias)."""
    var As = stack_allocation[_CTILE * _CTILE, Float32, address_space=AddressSpace.shared]()
    var Bs = stack_allocation[_CTILE * _CTILE, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var tx = t % _CTILE
    var ty = t // _CTILE
    var blk = Int(block_idx.x)
    var bn = blk % Int(tiles_n)
    var bm = blk // Int(tiles_n)
    var gr = bm * _CTILE + ty
    var gc = bn * _CTILE + tx
    var mm = Int(m)
    var ki = Int(k)
    var ni = Int(n)
    var acc = Float32(0.0)
    var k0 = 0
    while k0 < ki:
        var ak = k0 + tx
        var av = a.unsafe_offset(gr * ki + ak).unsafe_load() if (gr < mm and ak < ki) else Float32(0.0)
        As[unsafe_offset=ty * _CTILE + tx] = av
        var bk = k0 + ty
        var bv = Float32(0.0)
        if bk < ki and gc < ni:
            if trans_b != 0:
                bv = Float32(w_f16.unsafe_offset(gc * ki + bk).unsafe_load())
            else:
                bv = Float32(w_f16.unsafe_offset(bk * ni + gc).unsafe_load())
        Bs[unsafe_offset=ty * _CTILE + tx] = bv
        barrier()
        comptime for kk in range(_CTILE):
            acc += As[unsafe_offset=ty * _CTILE + kk] * Bs[unsafe_offset=kk * _CTILE + tx]
        barrier()
        k0 += _CTILE
    if gr < mm and gc < ni:
        if has_bias != 0:
            acc += bias.unsafe_offset(gc).unsafe_load()
        c.unsafe_offset(gr * ni + gc).unsafe_store(acc)


def _mm_compact_bf16_kernel(
    a: FP,
    w_bf16: Pointer[BFloat16, MutAnyOrigin],
    c: FP,
    bias: FP,
    m: Int32,
    k: Int32,
    n: Int32,
    has_bias: Int32,
    trans_b: Int32,
    tiles_n: Int32,
):
    """Tiled 16x16 shared-memory BF16 weight dequantizing GEMM: C[m,n] = A[m,k] @ W_bf16 (+ bias)."""
    var As = stack_allocation[_CTILE * _CTILE, Float32, address_space=AddressSpace.shared]()
    var Bs = stack_allocation[_CTILE * _CTILE, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var tx = t % _CTILE
    var ty = t // _CTILE
    var blk = Int(block_idx.x)
    var bn = blk % Int(tiles_n)
    var bm = blk // Int(tiles_n)
    var gr = bm * _CTILE + ty
    var gc = bn * _CTILE + tx
    var mm = Int(m)
    var ki = Int(k)
    var ni = Int(n)
    var acc = Float32(0.0)
    var k0 = 0
    while k0 < ki:
        var ak = k0 + tx
        var av = a.unsafe_offset(gr * ki + ak).unsafe_load() if (gr < mm and ak < ki) else Float32(0.0)
        As[unsafe_offset=ty * _CTILE + tx] = av
        var bk = k0 + ty
        var bv = Float32(0.0)
        if bk < ki and gc < ni:
            if trans_b != 0:
                bv = Float32(w_bf16.unsafe_offset(gc * ki + bk).unsafe_load())
            else:
                bv = Float32(w_bf16.unsafe_offset(bk * ni + gc).unsafe_load())
        Bs[unsafe_offset=ty * _CTILE + tx] = bv
        barrier()
        comptime for kk in range(_CTILE):
            acc += As[unsafe_offset=ty * _CTILE + kk] * Bs[unsafe_offset=kk * _CTILE + tx]
        barrier()
        k0 += _CTILE
    if gr < mm and gc < ni:
        if has_bias != 0:
            acc += bias.unsafe_offset(gc).unsafe_load()
        c.unsafe_offset(gr * ni + gc).unsafe_store(acc)


def _mm_compact_i8_kernel(
    a: FP,
    w_i8: Pointer[Int8, MutAnyOrigin],
    c: FP,
    bias: FP,
    m: Int32,
    k: Int32,
    n: Int32,
    scale: Float32,
    zero_point: Int32,
    has_bias: Int32,
    trans_b: Int32,
    tiles_n: Int32,
):
    """Tiled 16x16 shared-memory INT8 quantized weight dequantizing GEMM: C = A @ dequant(W_i8) (+ bias)."""
    var As = stack_allocation[_CTILE * _CTILE, Float32, address_space=AddressSpace.shared]()
    var Bs = stack_allocation[_CTILE * _CTILE, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var tx = t % _CTILE
    var ty = t // _CTILE
    var blk = Int(block_idx.x)
    var bn = blk % Int(tiles_n)
    var bm = blk // Int(tiles_n)
    var gr = bm * _CTILE + ty
    var gc = bn * _CTILE + tx
    var mm = Int(m)
    var ki = Int(k)
    var ni = Int(n)
    var zp = Float32(Int(zero_point))
    var acc = Float32(0.0)
    var k0 = 0
    while k0 < ki:
        var ak = k0 + tx
        var av = a.unsafe_offset(gr * ki + ak).unsafe_load() if (gr < mm and ak < ki) else Float32(0.0)
        As[unsafe_offset=ty * _CTILE + tx] = av
        var bk = k0 + ty
        var bv = Float32(0.0)
        if bk < ki and gc < ni:
            if trans_b != 0:
                bv = (Float32(Int(w_i8.unsafe_offset(gc * ki + bk).unsafe_load())) - zp) * scale
            else:
                bv = (Float32(Int(w_i8.unsafe_offset(bk * ni + gc).unsafe_load())) - zp) * scale
        Bs[unsafe_offset=ty * _CTILE + tx] = bv
        barrier()
        comptime for kk in range(_CTILE):
            acc += As[unsafe_offset=ty * _CTILE + kk] * Bs[unsafe_offset=kk * _CTILE + tx]
        barrier()
        k0 += _CTILE
    if gr < mm and gc < ni:
        if has_bias != 0:
            acc += bias.unsafe_offset(gc).unsafe_load()
        c.unsafe_offset(gr * ni + gc).unsafe_store(acc)


def _dequant_f16_to_f32_kernel(
    src: Pointer[Float16, MutAnyOrigin], dst: FP, n: Int32
):
    var i = Int(global_idx.x)
    if i < Int(n):
        dst.unsafe_offset(i).unsafe_store(Float32(src.unsafe_offset(i).unsafe_load()))


def _dequant_bf16_to_f32_kernel(
    src: Pointer[BFloat16, MutAnyOrigin], dst: FP, n: Int32
):
    var i = Int(global_idx.x)
    if i < Int(n):
        dst.unsafe_offset(i).unsafe_store(Float32(src.unsafe_offset(i).unsafe_load()))


def _dequant_i8_to_f32_kernel(
    src: Pointer[Int8, MutAnyOrigin],
    dst: FP,
    n: Int32,
    scale: Float32,
    zero_point: Int32,
):
    var i = Int(global_idx.x)
    if i < Int(n):
        var q = Float32(Int(src.unsafe_offset(i).unsafe_load()) - Int(zero_point))
        dst.unsafe_offset(i).unsafe_store(q * scale)


def _copy_bytes_kernel(
    src: Pointer[UInt8, MutAnyOrigin],
    dst: Pointer[UInt8, MutAnyOrigin],
    n_bytes: Int32,
):
    var i = Int(global_idx.x)
    if i < Int(n_bytes):
        dst.unsafe_offset(i).unsafe_store(src.unsafe_offset(i).unsafe_load())


def _matmul_nbits_i4_kernel(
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
):
    """GPU INT4 block-quantized MatMulNBits kernel (`A[M,K] @ dequant(B_i4[N,n_blocks,blob])^T`)."""
    var idx = Int(global_idx.x)
    var total = Int(m) * Int(n_out)
    if idx >= total:
        return
    var r = idx // Int(n_out)
    var col = idx % Int(n_out)
    var K = Int(kk)
    var bs = Int(block_size)
    var nb = Int(n_blocks)
    var bb = Int(blob_bytes)
    var acc = Float32(0.0)
    var a_row = r * K
    for bi in range(nb):
        var sc_idx = col * nb + bi
        var sc_v = scales.unsafe_offset(sc_idx).unsafe_load()
        var zp_v = Float32(8.0)
        if has_zp != 0:
            var zb = Int(zp.unsafe_offset(sc_idx >> 1).unsafe_load())
            zp_v = Float32((zb & 0xF) if (sc_idx & 1) == 0 else ((zb >> 4) & 0xF))
        var b_base = sc_idx * bb
        var k_start = bi * bs
        var k_end = min(K, k_start + bs)
        var ki = k_start
        while ki + 1 < k_end:
            var lk = ki - k_start
            var bval = Int(bp.unsafe_offset(b_base + (lk >> 1)).unsafe_load())
            var q0 = Float32(bval & 0xF)
            var q1 = Float32((bval >> 4) & 0xF)
            acc += a.unsafe_offset(a_row + ki).unsafe_load() * ((q0 - zp_v) * sc_v)
            acc += a.unsafe_offset(a_row + ki + 1).unsafe_load() * ((q1 - zp_v) * sc_v)
            ki += 2
        if ki < k_end:
            var lk = ki - k_start
            var bval = Int(bp.unsafe_offset(b_base + (lk >> 1)).unsafe_load())
            var q0 = Float32((bval & 0xF) if (lk & 1) == 0 else ((bval >> 4) & 0xF))
            acc += a.unsafe_offset(a_row + ki).unsafe_load() * ((q0 - zp_v) * sc_v)
    c.unsafe_offset(idx).unsafe_store(acc)


def _matmul_qlinear_i8_kernel(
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
):
    """GPU INT8/UINT8 QLinearMatMul kernel (`Y = quant((A - azp)*asc @ (B - bzp)*bsc)`)."""
    var idx = Int(global_idx.x)
    var total = Int(m) * Int(n)
    if idx >= total:
        return
    var r = idx // Int(n)
    var col = idx % Int(n)
    var K = Int(kk)
    var N = Int(n)
    var acc_i = Int32(0)
    var a_row = r * K
    for q in range(K):
        var av_u = Int32(Int(a.unsafe_offset(a_row + q).unsafe_load()))
        var bv_u = Int32(Int(b.unsafe_offset(q * N + col).unsafe_load()))
        var av = (av_u - Int32(256)) if (a_signed != 0 and av_u >= Int32(128)) else av_u
        var bv = (bv_u - Int32(256)) if (b_signed != 0 and bv_u >= Int32(128)) else bv_u
        acc_i += (av - azp) * (bv - bzp)
    var qf = Float32(acc_i) * (asc * bsc * inv_ysc) + Float32(yzp)
    var qi = Int32(qf + Float32(0.5)) if qf >= Float32(0.0) else Int32(qf - Float32(0.5))
    if y_signed != 0:
        qi = max(Int32(-128), min(Int32(127), qi))
    else:
        qi = max(Int32(0), min(Int32(255), qi))
    y.unsafe_offset(idx).unsafe_store(UInt8(Int(qi) & 0xFF))


@always_inline
def dtype_byte_size(dtype: Int) -> Int:
    """Byte width per element for ONNX/Gen3D dtypes (`DT_F32`=4, `DT_F16`/`DT_BF16`=2, else 1)."""
    if dtype == DT_F32:
        return 4
    if dtype == DT_F16 or dtype == DT_BF16:
        return 2
    return 1


comptime SHARED_IMG_FILTER_BILATERAL_DENOISE: Int = 0
comptime SHARED_IMG_FILTER_ACES_TONEMAP: Int = 1
comptime SHARED_IMG_FILTER_SHARPEN: Int = 2


@always_inline
def _surf2d_read_u32(surf: UInt64, byte_x: Int32, y: Int32) -> UInt32:
    comptime if is_nvidia_gpu():
        return inlined_assembly[
            "suld.b.2d.b32.clamp $0, [$1, {$2, $3}];",
            UInt32,
            constraints="=r,l,r,r",
            has_side_effect=False,
        ](surf, byte_x, y)
    return UInt32(0)


@always_inline
def _surf2d_write_u32(surf: UInt64, byte_x: Int32, y: Int32, val: UInt32):
    comptime if is_nvidia_gpu():
        inlined_assembly[
            "sust.b.2d.b32.clamp [$0, {$1, $2}], $3;",
            NoneType,
            constraints="l,r,r,r",
            has_side_effect=True,
        ](surf, byte_x, y, val)


@always_inline
def _surf2d_read_u64(surf: UInt64, byte_x: Int32, y: Int32) -> UInt64:
    comptime if is_nvidia_gpu():
        return inlined_assembly[
            "suld.b.2d.b64.clamp $0, [$1, {$2, $3}];",
            UInt64,
            constraints="=l,l,r,r",
            has_side_effect=False,
        ](surf, byte_x, y)
    return UInt64(0)


@always_inline
def _surf2d_write_u64(surf: UInt64, byte_x: Int32, y: Int32, val: UInt64):
    comptime if is_nvidia_gpu():
        inlined_assembly[
            "sust.b.2d.b64.clamp [$0, {$1, $2}], $3;",
            NoneType,
            constraints="l,r,r,l",
            has_side_effect=True,
        ](surf, byte_x, y, val)


@always_inline
def _surf2d_read_v4_u32(surf: UInt64, byte_x: Int32, y: Int32) -> SIMD[DType.uint32, 4]:
    var tmp = stack_allocation[4, UInt32]()
    tmp[unsafe_offset=0] = UInt32(0)
    tmp[unsafe_offset=1] = UInt32(0)
    tmp[unsafe_offset=2] = UInt32(0)
    tmp[unsafe_offset=3] = UInt32(0)
    comptime if is_nvidia_gpu():
        inlined_assembly[
            "{ .reg .b32 r0, r1, r2, r3; suld.b.2d.v4.b32.clamp {r0, r1, r2, r3}, [$0, {$1, $2}]; st.v4.b32 [$3], {r0, r1, r2, r3}; }",
            NoneType,
            constraints="l,r,r,l",
            has_side_effect=True,
        ](surf, byte_x, y, UInt64(Int(tmp)))
    return SIMD[DType.uint32, 4](
        tmp[unsafe_offset=0], tmp[unsafe_offset=1], tmp[unsafe_offset=2], tmp[unsafe_offset=3]
    )


@always_inline
def _surf2d_write_v4_u32(
    surf: UInt64, byte_x: Int32, y: Int32, v0: UInt32, v1: UInt32, v2: UInt32, v3: UInt32
):
    comptime if is_nvidia_gpu():
        inlined_assembly[
            "sust.b.2d.v4.b32.clamp [$0, {$1, $2}], {$3, $4, $5, $6};",
            NoneType,
            constraints="l,r,r,r,r,r,r",
            has_side_effect=True,
        ](surf, byte_x, y, v0, v1, v2, v3)


@always_inline
def _surf2d_load_rgba(surf: UInt64, x: Int32, y: Int32, dtype: Int32) -> SIMD[DType.float32, 4]:
    if dtype == Int32(DT_F32):
        var v = _surf2d_read_v4_u32(surf, x * Int32(16), y)
        return SIMD[DType.float32, 4](
            bitcast[DType.float32](v[0]),
            bitcast[DType.float32](v[1]),
            bitcast[DType.float32](v[2]),
            bitcast[DType.float32](v[3]),
        )
    elif dtype == Int32(DT_F16):
        var pk64 = _surf2d_read_u64(surf, x * Int32(8), y)
        var rg = UInt32(pk64 & UInt64(0xFFFFFFFF))
        var ba = UInt32((pk64 >> UInt64(32)) & UInt64(0xFFFFFFFF))
        var r = Float32(bitcast[DType.float16](UInt16(rg & UInt32(0xFFFF))))
        var g = Float32(bitcast[DType.float16](UInt16((rg >> UInt32(16)) & UInt32(0xFFFF))))
        var b = Float32(bitcast[DType.float16](UInt16(ba & UInt32(0xFFFF))))
        var a = Float32(bitcast[DType.float16](UInt16((ba >> UInt32(16)) & UInt32(0xFFFF))))
        return SIMD[DType.float32, 4](r, g, b, a)
    elif dtype == Int32(DT_BF16):
        var pk64 = _surf2d_read_u64(surf, x * Int32(8), y)
        var rg = UInt32(pk64 & UInt64(0xFFFFFFFF))
        var ba = UInt32((pk64 >> UInt64(32)) & UInt64(0xFFFFFFFF))
        var r = bitcast[DType.float32]((rg & UInt32(0xFFFF)) << UInt32(16))
        var g = bitcast[DType.float32](rg & UInt32(0xFFFF0000))
        var b = bitcast[DType.float32]((ba & UInt32(0xFFFF)) << UInt32(16))
        var a = bitcast[DType.float32](ba & UInt32(0xFFFF0000))
        return SIMD[DType.float32, 4](r, g, b, a)
    else:
        var pk = _surf2d_read_u32(surf, x * Int32(4), y)
        var inv255 = Float32(1.0 / 255.0)
        return SIMD[DType.float32, 4](
            Float32(pk & UInt32(0xFF)) * inv255,
            Float32((pk >> UInt32(8)) & UInt32(0xFF)) * inv255,
            Float32((pk >> UInt32(16)) & UInt32(0xFF)) * inv255,
            Float32((pk >> UInt32(24)) & UInt32(0xFF)) * inv255,
        )


@always_inline
def _surf2d_store_rgba(surf: UInt64, x: Int32, y: Int32, dtype: Int32, px: SIMD[DType.float32, 4]):
    if dtype == Int32(DT_F32):
        _surf2d_write_v4_u32(
            surf,
            x * Int32(16),
            y,
            bitcast[DType.uint32](px[0]),
            bitcast[DType.uint32](px[1]),
            bitcast[DType.uint32](px[2]),
            bitcast[DType.uint32](px[3]),
        )
    elif dtype == Int32(DT_F16):
        var r16 = UInt32(bitcast[DType.uint16](Float16(px[0])))
        var g16 = UInt32(bitcast[DType.uint16](Float16(px[1])))
        var b16 = UInt32(bitcast[DType.uint16](Float16(px[2])))
        var a16 = UInt32(bitcast[DType.uint16](Float16(px[3])))
        var rg = UInt64(r16 | (g16 << UInt32(16)))
        var ba = UInt64(b16 | (a16 << UInt32(16)))
        _surf2d_write_u64(surf, x * Int32(8), y, rg | (ba << UInt64(32)))
    elif dtype == Int32(DT_BF16):
        var r16 = (bitcast[DType.uint32](px[0]) >> UInt32(16)) & UInt32(0xFFFF)
        var g16 = (bitcast[DType.uint32](px[1]) >> UInt32(16)) & UInt32(0xFFFF)
        var b16 = (bitcast[DType.uint32](px[2]) >> UInt32(16)) & UInt32(0xFFFF)
        var a16 = (bitcast[DType.uint32](px[3]) >> UInt32(16)) & UInt32(0xFFFF)
        var rg = UInt64(r16 | (g16 << UInt32(16)))
        var ba = UInt64(b16 | (a16 << UInt32(16)))
        _surf2d_write_u64(surf, x * Int32(8), y, rg | (ba << UInt64(32)))
    else:
        var r8 = UInt32(Int(max(Float32(0.0), min(Float32(255.0), px[0] * Float32(255.0) + Float32(0.5)))))
        var g8 = UInt32(Int(max(Float32(0.0), min(Float32(255.0), px[1] * Float32(255.0) + Float32(0.5)))))
        var b8 = UInt32(Int(max(Float32(0.0), min(Float32(255.0), px[2] * Float32(255.0) + Float32(0.5)))))
        var a8 = UInt32(Int(max(Float32(0.0), min(Float32(255.0), px[3] * Float32(255.0) + Float32(0.5)))))
        _surf2d_write_u32(
            surf, x * Int32(4), y, r8 | (g8 << UInt32(8)) | (b8 << UInt32(16)) | (a8 << UInt32(24))
        )


@always_inline
def _aces_filmic_ch(v: Float32) -> Float32:
    var x = max(Float32(0.0), v)
    return (x * (Float32(2.51) * x + Float32(0.03))) / (
        x * (Float32(2.43) * x + Float32(0.59)) + Float32(0.14)
    )


def _shared_image_surf_filter_gpu_kernel(
    src_surf: UInt64,
    dst_surf: UInt64,
    width: Int32,
    height: Int32,
    src_dtype: Int32,
    dst_dtype: Int32,
    mode: Int32,
    strength: Float32,
):
    """Zero-copy MAX GPU `CUsurfObject` 2D image filter (`suld.b.2d` / `sust.b.2d`) for
    edge-preserving bilateral denoising, ACES filmic tonemapping, or unsharp sharpening (#083)."""
    var x = Int32(global_idx.x)
    var y = Int32(global_idx.y)
    if x >= width or y >= height:
        return
    var center = _surf2d_load_rgba(src_surf, x, y, src_dtype)
    var out_px = center
    if mode == Int32(SHARED_IMG_FILTER_ACES_TONEMAP):
        var exp_s = max(Float32(0.05), strength)
        out_px = SIMD[DType.float32, 4](
            _aces_filmic_ch(center[0] * exp_s),
            _aces_filmic_ch(center[1] * exp_s),
            _aces_filmic_ch(center[2] * exp_s),
            center[3],
        )
    elif mode == Int32(SHARED_IMG_FILTER_SHARPEN):
        var up = _surf2d_load_rgba(src_surf, x, max(Int32(0), y - Int32(1)), src_dtype)
        var dn = _surf2d_load_rgba(src_surf, x, min(height - Int32(1), y + Int32(1)), src_dtype)
        var lf = _surf2d_load_rgba(src_surf, max(Int32(0), x - Int32(1)), y, src_dtype)
        var rt = _surf2d_load_rgba(src_surf, min(width - Int32(1), x + Int32(1)), y, src_dtype)
        var blur = (up + dn + lf + rt) * Float32(0.25)
        var amt = max(Float32(0.0), strength)
        var sharp = center + (center - blur) * amt
        out_px = SIMD[DType.float32, 4](
            max(Float32(0.0), sharp[0]),
            max(Float32(0.0), sharp[1]),
            max(Float32(0.0), sharp[2]),
            center[3],
        )
    else:
        # 3x3 edge-preserving bilateral denoise
        var inv_r2 = Float32(1.0) / max(Float32(1.0e-4), Float32(2.0) * strength * strength * Float32(0.09))
        var acc = SIMD[DType.float32, 4](0.0)
        var w_sum = Float32(0.0)
        for dy in range(-1, 2):
            var ny = max(Int32(0), min(height - Int32(1), y + Int32(dy)))
            for dx in range(-1, 2):
                var nx = max(Int32(0), min(width - Int32(1), x + Int32(dx)))
                var nb = _surf2d_load_rgba(src_surf, nx, ny, src_dtype)
                var d_rgb = nb - center
                var r2 = d_rgb[0] * d_rgb[0] + d_rgb[1] * d_rgb[1] + d_rgb[2] * d_rgb[2]
                var sp = Float32(1.0) if (dx == 0 and dy == 0) else (
                    Float32(0.60653066) if (dx == 0 or dy == 0) else Float32(0.36787944)
                )
                var w = sp * exp(-r2 * inv_r2)
                acc += nb * w
                w_sum += w
        if w_sum > Float32(1.0e-7):
            var inv_w = Float32(1.0) / w_sum
            out_px = SIMD[DType.float32, 4](acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w, center[3])
    _surf2d_store_rgba(dst_surf, x, y, dst_dtype, out_px)


def _shared_image_linear_filter_gpu_kernel(
    src_ptr: FP,
    dst_ptr: FP,
    width: Int32,
    height: Int32,
    mode: Int32,
    strength: Float32,
):
    """Linear RGBA32F fallback mirror of `_shared_image_surf_filter_gpu_kernel` (#083)."""
    var x = Int32(global_idx.x)
    var y = Int32(global_idx.y)
    if x >= width or y >= height:
        return
    var w_i = Int(width)
    var base = (Int(y) * w_i + Int(x)) * 4
    var c0 = src_ptr.unsafe_offset(base + 0).unsafe_load()
    var c1 = src_ptr.unsafe_offset(base + 1).unsafe_load()
    var c2 = src_ptr.unsafe_offset(base + 2).unsafe_load()
    var c3 = src_ptr.unsafe_offset(base + 3).unsafe_load()
    var r_out = c0
    var g_out = c1
    var b_out = c2
    if mode == Int32(SHARED_IMG_FILTER_ACES_TONEMAP):
        var exp_s = max(Float32(0.05), strength)
        r_out = _aces_filmic_ch(c0 * exp_s)
        g_out = _aces_filmic_ch(c1 * exp_s)
        b_out = _aces_filmic_ch(c2 * exp_s)
    elif mode == Int32(SHARED_IMG_FILTER_SHARPEN):
        var y_u = Int(max(Int32(0), y - Int32(1)))
        var y_d = Int(min(height - Int32(1), y + Int32(1)))
        var x_l = Int(max(Int32(0), x - Int32(1)))
        var x_r = Int(min(width - Int32(1), x + Int32(1)))
        var b0 = (
            src_ptr.unsafe_offset((y_u * w_i + Int(x)) * 4 + 0).unsafe_load()
            + src_ptr.unsafe_offset((y_d * w_i + Int(x)) * 4 + 0).unsafe_load()
            + src_ptr.unsafe_offset((Int(y) * w_i + x_l) * 4 + 0).unsafe_load()
            + src_ptr.unsafe_offset((Int(y) * w_i + x_r) * 4 + 0).unsafe_load()
        ) * Float32(0.25)
        var b1 = (
            src_ptr.unsafe_offset((y_u * w_i + Int(x)) * 4 + 1).unsafe_load()
            + src_ptr.unsafe_offset((y_d * w_i + Int(x)) * 4 + 1).unsafe_load()
            + src_ptr.unsafe_offset((Int(y) * w_i + x_l) * 4 + 1).unsafe_load()
            + src_ptr.unsafe_offset((Int(y) * w_i + x_r) * 4 + 1).unsafe_load()
        ) * Float32(0.25)
        var b2 = (
            src_ptr.unsafe_offset((y_u * w_i + Int(x)) * 4 + 2).unsafe_load()
            + src_ptr.unsafe_offset((y_d * w_i + Int(x)) * 4 + 2).unsafe_load()
            + src_ptr.unsafe_offset((Int(y) * w_i + x_l) * 4 + 2).unsafe_load()
            + src_ptr.unsafe_offset((Int(y) * w_i + x_r) * 4 + 2).unsafe_load()
        ) * Float32(0.25)
        var amt = max(Float32(0.0), strength)
        r_out = max(Float32(0.0), c0 + (c0 - b0) * amt)
        g_out = max(Float32(0.0), c1 + (c1 - b1) * amt)
        b_out = max(Float32(0.0), c2 + (c2 - b2) * amt)
    else:
        var inv_r2 = Float32(1.0) / max(Float32(1.0e-4), Float32(2.0) * strength * strength * Float32(0.09))
        var a0 = Float32(0.0); var a1 = Float32(0.0); var a2 = Float32(0.0); var ws = Float32(0.0)
        for dy in range(-1, 2):
            var ny = Int(max(Int32(0), min(height - Int32(1), y + Int32(dy))))
            for dx in range(-1, 2):
                var nx = Int(max(Int32(0), min(width - Int32(1), x + Int32(dx))))
                var nb = (ny * w_i + nx) * 4
                var n0 = src_ptr.unsafe_offset(nb + 0).unsafe_load()
                var n1 = src_ptr.unsafe_offset(nb + 1).unsafe_load()
                var n2 = src_ptr.unsafe_offset(nb + 2).unsafe_load()
                var d0 = n0 - c0; var d1 = n1 - c1; var d2 = n2 - c2
                var sp = Float32(1.0) if (dx == 0 and dy == 0) else (
                    Float32(0.60653066) if (dx == 0 or dy == 0) else Float32(0.36787944)
                )
                var w = sp * exp(-(d0 * d0 + d1 * d1 + d2 * d2) * inv_r2)
                a0 += n0 * w; a1 += n1 * w; a2 += n2 * w; ws += w
        if ws > Float32(1.0e-7):
            var iw = Float32(1.0) / ws
            r_out = a0 * iw; g_out = a1 * iw; b_out = a2 * iw
    dst_ptr.unsafe_offset(base + 0).unsafe_store(r_out)
    dst_ptr.unsafe_offset(base + 1).unsafe_store(g_out)
    dst_ptr.unsafe_offset(base + 2).unsafe_store(b_out)
    dst_ptr.unsafe_offset(base + 3).unsafe_store(c3)


struct GpuMatmul(Movable):
    """Resident weights on one MAX `DeviceContext`, keyed by (value id, transposed)."""
    var ctx: DeviceContext[]
    var weights: Dict[Int, Int]
    var buffers: List[DeviceBuffer[DType.float32]]
    var weights_f16: Dict[Int, Int]
    var buffers_f16: List[DeviceBuffer[DType.float16]]
    var weights_bf16: Dict[Int, Int]
    var buffers_bf16: List[DeviceBuffer[DType.bfloat16]]
    var weights_i8: Dict[Int, Int]
    var buffers_i8: List[DeviceBuffer[DType.int8]]
    var scales_i8: List[Float32]
    var zps_i8: List[Int]
    var uploaded_bytes: Int
    var cap_a: Int
    var cap_c: Int
    var cap_p: Int
    var host_a: HostBuffer[DType.float32]
    var host_c: HostBuffer[DType.float32]
    var dev_a: DeviceBuffer[DType.float32]
    var dev_c: DeviceBuffer[DType.float32]
    var dev_p: DeviceBuffer[DType.float32]
    var products: Int
    var tc_products: Int
    var att_cap: Int
    var cap_i: Int
    var host_i: HostBuffer[DType.float32]
    var dev_i: DeviceBuffer[DType.float32]
    var att_dev: List[DeviceBuffer[DType.float32]]
    var att_host: List[HostBuffer[DType.float32]]
    var pool: List[DeviceBuffer[DType.float32]]   # device-resident activations (`alloc` / `release`)
    var pool_cap: List[Int]
    var pool_used: List[Bool]
    var pool_bytes: List[DeviceBuffer[DType.uint8]]  # byte-typed VRAM pool (`alloc_bytes` / `release_bytes`)
    var pool_bytes_cap: List[Int]
    var pool_bytes_used: List[Bool]
    var host_bytes_cap: Int
    var host_bytes: HostBuffer[DType.uint8]
    var ext_ptrs: Dict[Int, Int]                  # externally bound GPU pointers (`bind_external`)
    var ext_caps: Dict[Int, Int]
    var ext_dtypes: Dict[Int, Int]                # dtype tag per external slot (DT_F32/DT_F16/DT_BF16/DT_I8)
    var ext_bytes: Dict[Int, Int]                 # raw byte capacity per external slot
    var ext_images: Dict[Int, StaticTuple[Int, 7]] # externally bound VkImage->CUDA/HIP mipmapped arrays + CUsurfObject (#083)
    var typed_weight_slots: Dict[Int, Int]         # cached external typed slots for compact FP16/BF16 static weights (#083)
    var next_ext_slot: Int
    var downloads: Int
    var uploads: Int

    def __init__(out self) raises:
        self = Self(DeviceContext())

    def __init__(out self, ctx: DeviceContext[]) raises:
        self.ctx = ctx
        self.weights = Dict[Int, Int]()
        self.buffers = List[DeviceBuffer[DType.float32]]()
        self.weights_f16 = Dict[Int, Int]()
        self.buffers_f16 = List[DeviceBuffer[DType.float16]]()
        self.weights_bf16 = Dict[Int, Int]()
        self.buffers_bf16 = List[DeviceBuffer[DType.bfloat16]]()
        self.weights_i8 = Dict[Int, Int]()
        self.buffers_i8 = List[DeviceBuffer[DType.int8]]()
        self.scales_i8 = List[Float32]()
        self.zps_i8 = List[Int]()
        self.uploaded_bytes = 0
        self.cap_a = 1 << 16
        self.cap_c = 1 << 16
        self.cap_p = 1 << 20
        self.host_a = self.ctx.enqueue_create_host_buffer[DType.float32](self.cap_a)
        self.host_c = self.ctx.enqueue_create_host_buffer[DType.float32](self.cap_c)
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](self.cap_a)
        self.dev_c = self.ctx.enqueue_create_buffer[DType.float32](self.cap_c)
        self.dev_p = self.ctx.enqueue_create_buffer[DType.float32](self.cap_p)
        self.products = 0
        self.tc_products = 0
        self.att_cap = 0
        self.cap_i = 1 << 16
        self.host_i = self.ctx.enqueue_create_host_buffer[DType.float32](self.cap_i)
        self.dev_i = self.ctx.enqueue_create_buffer[DType.float32](self.cap_i)
        self.att_dev = List[DeviceBuffer[DType.float32]]()
        self.att_host = List[HostBuffer[DType.float32]]()
        self.pool = List[DeviceBuffer[DType.float32]]()
        self.pool_cap = List[Int]()
        self.pool_used = List[Bool]()
        self.pool_bytes = List[DeviceBuffer[DType.uint8]]()
        self.pool_bytes_cap = List[Int]()
        self.pool_bytes_used = List[Bool]()
        self.host_bytes_cap = 1 << 16
        self.host_bytes = self.ctx.enqueue_create_host_buffer[DType.uint8](self.host_bytes_cap)
        self.ext_ptrs = Dict[Int, Int]()
        self.ext_caps = Dict[Int, Int]()
        self.ext_dtypes = Dict[Int, Int]()
        self.ext_bytes = Dict[Int, Int]()
        self.ext_images = Dict[Int, StaticTuple[Int, 7]]()
        self.typed_weight_slots = Dict[Int, Int]()
        self.next_ext_slot = -1
        self.downloads = 0
        self.uploads = 0

    @staticmethod
    def from_context(ctx: DeviceContext[]) raises -> GpuMatmul:
        """Create a `GpuMatmul` sharing an existing persistent MAX `DeviceContext` and stream."""
        return GpuMatmul(ctx)

    def context(self) -> DeviceContext[]:
        """Return a shared handle to this `GpuMatmul`'s persistent MAX `DeviceContext`."""
        return self.ctx

    def stream_handle(self) -> Int:
        """Return the underlying raw CUDA/HIP stream pointer for cross-API semaphore sync."""
        return max_stream_handle(self.ctx)

    def attention(mut self, q: Int, k: Int, v: Int, o: Int, X: Int, L: Int, S: Int, H: Int, D: Int,
                  scale: Float32) raises -> Bool:
        """Fused softmax(scale Q K^T) V on the GPU (host addresses in and out); False when the
        head dim is over AW_MAXD (512)."""
        if D > AW_MAXD:
            return False
        var nq = X * L * H * D
        var nk = X * S * H * D
        var need = max(nq, nk)
        if need > self.att_cap:
            self.ctx.synchronize()
            self.att_cap = need
            self.att_dev = List[DeviceBuffer[DType.float32]]()
            self.att_host = List[HostBuffer[DType.float32]]()
            for _ in range(4):
                self.att_dev.append(self.ctx.enqueue_create_buffer[DType.float32](need))
                self.att_host.append(self.ctx.enqueue_create_host_buffer[DType.float32](need))
            self.ctx.synchronize()
        _ = external_call["memcpy", Int](Int(self.att_host[0].unsafe_ptr()), q, nq * 4)
        _ = external_call["memcpy", Int](Int(self.att_host[1].unsafe_ptr()), k, nk * 4)
        _ = external_call["memcpy", Int](Int(self.att_host[2].unsafe_ptr()), v, nk * 4)
        self.ctx.enqueue_copy(self.att_dev[0].create_sub_buffer[DType.float32](0, nq), self.att_host[0].create_sub_buffer[DType.float32](0, nq))
        self.ctx.enqueue_copy(self.att_dev[1].create_sub_buffer[DType.float32](0, nk), self.att_host[1].create_sub_buffer[DType.float32](0, nk))
        self.ctx.enqueue_copy(self.att_dev[2].create_sub_buffer[DType.float32](0, nk), self.att_host[2].create_sub_buffer[DType.float32](0, nk))
        var rbk = (L + AT_ROWS - 1) // AT_ROWS
        var grid = X * H * rbk
        if D > 128:
            var wbk = (L + AW_ROWS - 1) // AW_ROWS
            self.ctx.enqueue_function[_attn_wide_kernel[DType.float32]](
                _dptr(self.att_dev[0]), _dptr(self.att_dev[1]), _dptr(self.att_dev[2]), _dptr(self.att_dev[3]),
                Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(wbk), grid_dim=X * H * wbk, block_dim=AW_THREADS)
        elif D <= 16:
            self.ctx.enqueue_function[_attn_kernel[16]](
                _dptr(self.att_dev[0]), _dptr(self.att_dev[1]), _dptr(self.att_dev[2]), _dptr(self.att_dev[3]),
                Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        elif D <= 32:
            self.ctx.enqueue_function[_attn_kernel[32]](
                _dptr(self.att_dev[0]), _dptr(self.att_dev[1]), _dptr(self.att_dev[2]), _dptr(self.att_dev[3]),
                Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        elif D <= 64:
            self.ctx.enqueue_function[_attn_kernel[64]](
                _dptr(self.att_dev[0]), _dptr(self.att_dev[1]), _dptr(self.att_dev[2]), _dptr(self.att_dev[3]),
                Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        else:
            self.ctx.enqueue_function[_attn_kernel[128]](
                _dptr(self.att_dev[0]), _dptr(self.att_dev[1]), _dptr(self.att_dev[2]), _dptr(self.att_dev[3]),
                Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        self.ctx.enqueue_copy(self.att_host[3].create_sub_buffer[DType.float32](0, nq), self.att_dev[3].create_sub_buffer[DType.float32](0, nq))
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](o, Int(self.att_host[3].unsafe_ptr()), nq * 4)
        return True

    def name(self) raises -> String:
        return self.ctx.device().get_name()

    def weight(mut self, key: Int, src: Int, rows: Int, cols: Int, transpose: Bool) raises -> Int:
        """Index of the device buffer holding the float32 matrix at `src` ([rows, cols]), uploaded
        as [cols, rows] when `transpose`."""
        var found = self.weights.get(key)
        if found:
            return found.value()
        if rows <= 0 or cols <= 0 or src == 0:
            raise Error("GpuMatmul.weight: invalid dimensions or null pointer")
        if rows > 0x7FFFFFFF // cols or rows * cols > 0x7FFFFFFF // 4:
            raise Error("GpuMatmul.weight: buffer size overflow")
        var n = rows * cols
        var buf = self.ctx.enqueue_create_buffer[DType.float32](n)
        with buf.map_to_host() as h:
            var p = fptr_at(src)
            if transpose:
                for r in range(rows):
                    for c in range(cols):
                        h[c * rows + r] = p.unsafe_offset(r * cols + c).unsafe_load[alignment=1]()
            else:
                var dst = Int(h.unsafe_ptr())
                _ = external_call["memcpy", Int](dst, src, n * 4)
        var idx = len(self.buffers)
        self.buffers.append(buf^)
        self.weights[key] = idx
        self.uploaded_bytes += n * 4
        return idx

    def _reserve(mut self, a: Int, c: Int, p: Int) raises:
        if a > self.cap_a:
            self.ctx.synchronize()
            self.cap_a = a
            self.host_a = self.ctx.enqueue_create_host_buffer[DType.float32](a)
            self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](a)
        if c > self.cap_c:
            self.ctx.synchronize()
            self.cap_c = c
            self.host_c = self.ctx.enqueue_create_host_buffer[DType.float32](c)
            self.dev_c = self.ctx.enqueue_create_buffer[DType.float32](c)
        if p > self.cap_p:
            self.ctx.synchronize()
            self.cap_p = p
            self.dev_p = self.ctx.enqueue_create_buffer[DType.float32](p)

    def gather_matmul(mut self, x: Int, rows: Int, cin: Int, idx: List[Float32], m: Int, slots: Int,
                      w: Int, c: Int, n: Int) raises:
        """C[m,n] = G @ W[slots * cin, n] with G[r, j * cin + ch] = X[idx[r, j], ch]: the neighbour
        gather of a submanifold sparse conv done inside the tiled GEMM (X [rows, cin] host)."""
        self._reserve(rows * cin, m * n, 1)
        if m * slots > self.cap_i:
            self.ctx.synchronize()
            self.cap_i = m * slots
            self.host_i = self.ctx.enqueue_create_host_buffer[DType.float32](self.cap_i)
            self.dev_i = self.ctx.enqueue_create_buffer[DType.float32](self.cap_i)
        _ = external_call["memcpy", Int](Int(self.host_a.unsafe_ptr()), x, rows * cin * 4)
        _ = external_call["memcpy", Int](Int(self.host_i.unsafe_ptr()), Int(idx.unsafe_ptr()), m * slots * 4)
        self.ctx.enqueue_copy(self.dev_a.create_sub_buffer[DType.float32](0, rows * cin),
                              self.host_a.create_sub_buffer[DType.float32](0, rows * cin))
        self.ctx.enqueue_copy(self.dev_i.create_sub_buffer[DType.float32](0, m * slots),
                              self.host_i.create_sub_buffer[DType.float32](0, m * slots))
        var tn = (n + TBN - 1) // TBN
        var tm = (m + TBM - 1) // TBM
        var k = slots * cin
        self.ctx.enqueue_function[_mm_tiled[True]](
            _dptr(self.dev_a), _dptr(self.buffers[w]), _dptr(self.dev_c), _dptr(self.dev_c), Int32(m), Int32(k),
            Int32(n), Int32(0), Int32(tn), _dptr(self.dev_i), Int32(cin), Int32(slots),
            grid_dim=tn * tm, block_dim=256)
        self.ctx.enqueue_copy(self.host_c.create_sub_buffer[DType.float32](0, m * n),
                              self.dev_c.create_sub_buffer[DType.float32](0, m * n))
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](c, Int(self.host_c.unsafe_ptr()), m * n * 4)
        self.products += 1

    def matmul(mut self, a: Int, w: Int, c: Int, bias: Int, bias_key: Int, m: Int, k: Int, n: Int) raises:
        """C[m,n] = A[m,k] @ W[k,n] (+ bias[n]); A and C are host addresses, W a resident buffer."""
        if m <= 0 or k <= 0 or n <= 0:
            raise Error("GpuMatmul.matmul: dimensions must be positive")
        if a == 0 or c == 0 or w < 0 or w >= len(self.buffers):
            raise Error("GpuMatmul.matmul: invalid buffer or pointer")
        var slices = (k + SLICE_K - 1) // SLICE_K
        if m > 0x7FFFFFFF // max(k, n) or (m * n) > 0x7FFFFFFF // 4 or (m * k) > 0x7FFFFFFF // 4:
            raise Error("GpuMatmul.matmul: tensor size overflow")
        if m < 64:
            if (m * n) > 0x7FFFFFFF // max(4, slices):
                raise Error("GpuMatmul.matmul: tensor size overflow")
            if slices <= 0 or n > 0x7FFFFFFF // slices:
                raise Error("GpuMatmul.matmul: grid size overflow")
        self._reserve(m * k, m * n, slices * m * n if m < 64 else 1)
        var bidx = -1
        if bias != 0:
            bidx = self.weight(bias_key, bias, 1, n, False)
        _ = external_call["memcpy", Int](Int(self.host_a.unsafe_ptr()), a, m * k * 4)
        self.ctx.enqueue_copy(self.dev_a.create_sub_buffer[DType.float32](0, m * k),
                              self.host_a.create_sub_buffer[DType.float32](0, m * k))
        var pw = _dptr(self.buffers[w])
        var pb = _dptr(self.dev_c)
        if bidx >= 0:
            pb = _dptr(self.buffers[bidx])
        if m >= 64:
            var tn = (n + TBN - 1) // TBN
            var tm = (m + TBM - 1) // TBM
            self.ctx.enqueue_function[_mm_tiled[False]](
                _dptr(self.dev_a), pw, _dptr(self.dev_c), pb, Int32(m), Int32(k), Int32(n),
                Int32(1 if bidx >= 0 else 0), Int32(tn), _dptr(self.dev_a), Int32(1), Int32(1),
                grid_dim=tn * tm, block_dim=256)
            self.ctx.enqueue_copy(self.host_c.create_sub_buffer[DType.float32](0, m * n),
                                  self.dev_c.create_sub_buffer[DType.float32](0, m * n))
            self.ctx.synchronize()
            _ = external_call["memcpy", Int](c, Int(self.host_c.unsafe_ptr()), m * n * 4)
            self.products += 1
            return
        var threads = slices * n
        self.ctx.enqueue_function[_mm_partial](
            _dptr(self.dev_a), pw, _dptr(self.dev_p), Int32(m), Int32(k), Int32(n), Int32(slices),
            grid_dim=(threads + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        self.ctx.enqueue_function[_mm_reduce](
            _dptr(self.dev_p), _dptr(self.dev_c), pb, Int32(m), Int32(n), Int32(slices),
            Int32(1 if bidx >= 0 else 0),
            grid_dim=(m * n + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        self.ctx.enqueue_copy(self.host_c.create_sub_buffer[DType.float32](0, m * n),
                              self.dev_c.create_sub_buffer[DType.float32](0, m * n))
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](c, Int(self.host_c.unsafe_ptr()), m * n * 4)
        self.products += 1

    # ------------------------------------------------------------------ device-resident values

    def alloc(mut self, n: Int) raises -> Int:
        """A free pooled device buffer of at least `n` floats, unified on `pool_bytes` (`alloc_bytes`)."""
        return self.alloc_bytes(max(1, n) * 4)

    def alloc_bytes(mut self, n_bytes: Int) raises -> Int:
        """Allocate a free pooled byte-typed (`UInt8`) VRAM buffer of at least `n_bytes` bytes (4-byte aligned)."""
        var req = max(4, (n_bytes + 3) & ~3)
        var best = -1
        for s in range(len(self.pool_bytes)):
            if (
                not self.pool_bytes_used[s]
                and self.pool_bytes_cap[s] >= req
                and (best < 0 or self.pool_bytes_cap[s] < self.pool_bytes_cap[best])
            ):
                best = s
        if best < 0:
            best = len(self.pool_bytes)
            self.pool_bytes.append(self.ctx.enqueue_create_buffer[DType.uint8](req))
            self.pool_bytes_cap.append(req)
            self.pool_bytes_used.append(False)
            self.pool_cap.append(req // 4)
            self.pool_used.append(False)
        self.pool_bytes_used[best] = True
        self.pool_used[best] = True
        return best

    def ptr_bytes(self, slot: Int) -> Pointer[UInt8, MutAnyOrigin]:
        """Raw `Pointer[UInt8, MutAnyOrigin]` for a byte-typed VRAM pool or external typed slot."""
        var ext = self.ext_ptrs.get(slot)
        if ext:
            return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=ext.value())
        return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(self.pool_bytes[slot].unsafe_ptr()))

    def ptr_as_fp_bytes(self, slot: Int) -> FP:
        """Typed `FP` view over a `pool_bytes` (or external typed) slot holding F32 data."""
        return FP(unsafe_from_address=Int(self.ptr_bytes(slot)))

    def copy_bytes_dev(mut self, src_slot: Int, dst_slot: Int, n_bytes: Int) raises:
        """Device-to-device byte copy between two `pool_bytes` / external slots (zero host sync)."""
        if n_bytes <= 0:
            return
        self.ctx.enqueue_function[_copy_bytes_kernel](
            self.ptr_bytes(src_slot),
            self.ptr_bytes(dst_slot),
            Int32(n_bytes),
            grid_dim=(n_bytes + EW_BLOCK - 1) // EW_BLOCK,
            block_dim=EW_BLOCK,
        )

    def _reserve_host_bytes(mut self, n_bytes: Int) raises:
        if n_bytes > self.host_bytes_cap:
            self.ctx.synchronize()
            self.host_bytes_cap = n_bytes
            self.host_bytes = self.ctx.enqueue_create_host_buffer[DType.uint8](n_bytes)

    def upload_bytes(mut self, slot: Int, src_addr: Int, n_bytes: Int) raises:
        if n_bytes <= 0:
            return
        self._reserve_host_bytes(n_bytes)
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](Int(self.host_bytes.unsafe_ptr()), src_addr, n_bytes)
        self.ctx.enqueue_copy(
            self.pool_bytes[slot].create_sub_buffer[DType.uint8](0, n_bytes),
            self.host_bytes.create_sub_buffer[DType.uint8](0, n_bytes),
        )
        self.ctx.synchronize()
        self.uploads += 1

    def download_bytes(mut self, slot: Int, dst_addr: Int, n_bytes: Int) raises:
        if n_bytes <= 0:
            return
        self._reserve_host_bytes(n_bytes)
        self.ctx.enqueue_copy(
            self.host_bytes.create_sub_buffer[DType.uint8](0, n_bytes),
            self.pool_bytes[slot].create_sub_buffer[DType.uint8](0, n_bytes),
        )
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](dst_addr, Int(self.host_bytes.unsafe_ptr()), n_bytes)
        self.downloads += 1

    def release_bytes(mut self, slot: Int):
        if slot in self.ext_ptrs:
            self.unbind_external(slot)
            return
        if slot >= 0 and slot < len(self.pool_bytes_used):
            self.pool_bytes_used[slot] = False
        if slot >= 0 and slot < len(self.pool_used):
            self.pool_used[slot] = False

    def bind_external(mut self, slot: Int, dev_ptr: FP, n: Int) raises:
        """Bind an external GPU buffer (`SharedGpuBuffer` / zero-copy Vulkan interop) at `slot`."""
        var addr = Int(dev_ptr)
        if addr == 0 or n <= 0:
            raise Error("GpuMatmul.bind_external: invalid device pointer or element count")
        self.ext_ptrs[slot] = addr
        self.ext_caps[slot] = n
        self.ext_dtypes[slot] = DT_F32
        self.ext_bytes[slot] = n * 4

    def bind_external_typed(mut self, slot: Int, dev_addr: Int, num_elements: Int, dtype: Int) raises:
        """Bind a dtype-tagged external GPU VRAM byte buffer (`DT_F32`/`DT_F16`/`DT_BF16`/`DT_I8`)."""
        if dev_addr == 0 or num_elements <= 0:
            raise Error("GpuMatmul.bind_external_typed: invalid device pointer or element count")
        var bpe = 4 if dtype == DT_F32 else (2 if (dtype == DT_F16 or dtype == DT_BF16) else 1)
        self.ext_ptrs[slot] = dev_addr
        self.ext_caps[slot] = num_elements
        self.ext_dtypes[slot] = dtype
        self.ext_bytes[slot] = num_elements * bpe

    def alloc_external_slot(mut self, dev_ptr: FP, n: Int) raises -> Int:
        """Allocate a fresh non-colliding negative slot ID and bind `dev_ptr` (`n` floats)."""
        var slot = self.next_ext_slot
        self.next_ext_slot -= 1
        self.bind_external(slot, dev_ptr, n)
        return slot

    def alloc_external_typed_slot(mut self, dev_addr: Int, num_elements: Int, dtype: Int) raises -> Int:
        """Allocate a fresh negative slot ID and bind a dtype-tagged external GPU VRAM buffer."""
        var slot = self.next_ext_slot
        self.next_ext_slot -= 1
        self.bind_external_typed(slot, dev_addr, num_elements, dtype)
        return slot

    def unbind_external(mut self, slot: Int):
        """Detach an externally bound buffer slot without freeing the underlying memory."""
        if slot in self.ext_ptrs:
            _ = self.ext_ptrs.pop(slot, 0)
        if slot in self.ext_caps:
            _ = self.ext_caps.pop(slot, 0)
        if slot in self.ext_dtypes:
            _ = self.ext_dtypes.pop(slot, DT_F32)
        if slot in self.ext_bytes:
            _ = self.ext_bytes.pop(slot, 0)

    def is_external(self, slot: Int) -> Bool:
        return slot in self.ext_ptrs

    def external_capacity(self, slot: Int) -> Int:
        var cap = self.ext_caps.get(slot)
        return cap.value() if cap else 0

    def external_dtype(self, slot: Int) -> Int:
        var dt = self.ext_dtypes.get(slot)
        return dt.value() if dt else DT_F32

    def external_byte_size(self, slot: Int) -> Int:
        var nb = self.ext_bytes.get(slot)
        return nb.value() if nb else 0

    def bind_external_image(
        mut self,
        slot: Int,
        ext_mem_handle: Int,
        mipmapped_array_handle: Int,
        level0_array_handle: Int,
        width: Int,
        height: Int,
        dtype: Int,
        surface_object_handle: Int = 0,
    ):
        """Bind an imported `SharedGpuImage` (`VkImage` opaque FD -> CUDA/HIP mipmapped array + `CUsurfObject`) at `slot`."""
        self.ext_images[slot] = StaticTuple[Int, 7](
            ext_mem_handle, mipmapped_array_handle, level0_array_handle, width, height, dtype, surface_object_handle
        )

    def alloc_external_image_slot(
        mut self,
        ext_mem_handle: Int,
        mipmapped_array_handle: Int,
        level0_array_handle: Int,
        width: Int,
        height: Int,
        dtype: Int,
        surface_object_handle: Int = 0,
    ) -> Int:
        """Allocate a fresh non-colliding negative slot ID bound to a `SharedGpuImage` handle + `CUsurfObject`."""
        var slot = self.next_ext_slot
        self.next_ext_slot -= 1
        self.bind_external_image(
            slot, ext_mem_handle, mipmapped_array_handle, level0_array_handle, width, height, dtype, surface_object_handle
        )
        return slot

    def unbind_external_image(mut self, slot: Int):
        if slot in self.ext_images:
            _ = self.ext_images.pop(slot, StaticTuple[Int, 7](0, 0, 0, 0, 0, DT_F16, 0))

    def is_external_image(self, slot: Int) -> Bool:
        return slot in self.ext_images

    def external_image_dims(self, slot: Int) -> Tuple[Int, Int, Int]:
        """Return `(width, height, dtype)` for a bound `SharedGpuImage` slot."""
        var info = self.ext_images.get(slot)
        if info:
            var t = info.value()
            return (t[3], t[4], t[5])
        return (0, 0, DT_F16)

    def external_image_array_handle(self, slot: Int) -> Int:
        """Return the CUDA/HIP level-0 array handle (or mipmapped array handle) for a bound image slot."""
        var info = self.ext_images.get(slot)
        if info:
            var t = info.value()
            return t[2] if t[2] != 0 else t[1]
        return 0

    def external_image_surface_handle(self, slot: Int) -> Int:
        """Return the CUDA `CUsurfObject` handle for a bound `SharedGpuImage` slot (#083)."""
        var info = self.ext_images.get(slot)
        if info:
            return info.value()[6]
        return 0

    def run_shared_image_filter_dev(
        mut self,
        src_slot: Int,
        dst_slot: Int,
        mode: Int = SHARED_IMG_FILTER_BILATERAL_DENOISE,
        strength: Float32 = Float32(1.0),
        sync: Bool = False,
    ) raises -> Bool:
        """Zero-copy MAX GPU `CUsurfObject` surface-read/write post-processing / denoising kernel
        operating directly on bound `SharedGpuImage` slots (`suld.b.2d` / `sust.b.2d`, #083)."""
        var s_info = self.ext_images.get(src_slot)
        var d_info = self.ext_images.get(dst_slot)
        if not s_info or not d_info:
            return False
        var ts = s_info.value()
        var td = d_info.value()
        var w = min(ts[3], td[3])
        var h = min(ts[4], td[4])
        if w <= 0 or h <= 0:
            return False
        var src_surf = ts[6]
        var dst_surf = td[6]
        if src_surf != 0 and dst_surf != 0:
            self.ctx.enqueue_function[_shared_image_surf_filter_gpu_kernel](
                UInt64(src_surf),
                UInt64(dst_surf),
                Int32(w),
                Int32(h),
                Int32(ts[5]),
                Int32(td[5]),
                Int32(mode),
                strength,
                grid_dim=((w + 15) // 16, (h + 15) // 16),
                block_dim=(16, 16),
            )
            if sync:
                self.ctx.synchronize()
            return True
        # Linear RGBA32F fallback when bound via external device buffer pointers
        var sp = self.ext_ptrs.get(src_slot)
        var dp = self.ext_ptrs.get(dst_slot)
        if sp and dp and sp.value() != 0 and dp.value() != 0:
            self.run_shared_image_filter_linear_dev(
                FP(unsafe_from_address=sp.value()),
                FP(unsafe_from_address=dp.value()),
                w,
                h,
                mode,
                strength,
                sync,
            )
            return True
        return False

    def run_shared_image_filter_linear_dev(
        mut self,
        src_ptr: FP,
        dst_ptr: FP,
        width: Int,
        height: Int,
        mode: Int = SHARED_IMG_FILTER_BILATERAL_DENOISE,
        strength: Float32 = Float32(1.0),
        sync: Bool = False,
    ) raises:
        """Runs the shared-image bilateral denoise / ACES tonemap / sharpen kernel on linear RGBA32F device memory."""
        if width <= 0 or height <= 0:
            return
        self.ctx.enqueue_function[_shared_image_linear_filter_gpu_kernel](
            src_ptr,
            dst_ptr,
            Int32(width),
            Int32(height),
            Int32(mode),
            strength,
            grid_dim=((width + 15) // 16, (height + 15) // 16),
            block_dim=(16, 16),
        )
        if sync:
            self.ctx.synchronize()

    def release(mut self, slot: Int):
        """Returns a pooled buffer to the unified `pool_bytes` allocator; safe for in-order reuse."""
        self.release_bytes(slot)

    def sync(mut self) raises:
        self.ctx.synchronize()

    def ptr(self, slot: Int) -> FP:
        return self.ptr_as_fp_bytes(slot)

    def wptr(self, w: Int) -> FP:
        return _dptr(self.buffers[w])

    def upload(mut self, slot: Int, src: Int, n: Int) raises:
        self.upload_bytes(slot, src, n * 4)

    def download(mut self, slot: Int, dst: Int, n: Int) raises:
        self.download_bytes(slot, dst, n * 4)

    def _launch_mm(mut self, pa: FP, pw: FP, pc: FP, pb: FP, has_bias: Bool, m: Int, k: Int, n: Int) raises:
        if m >= 64:
            var tn = (n + TBN - 1) // TBN
            var tm = (m + TBM - 1) // TBM
            self.ctx.enqueue_function[_mm_tiled[False]](
                pa, pw, pc, pb, Int32(m), Int32(k), Int32(n), Int32(1 if has_bias else 0), Int32(tn), pa,
                Int32(1), Int32(1), grid_dim=tn * tm, block_dim=256)
            return
        var slices = (k + SLICE_K - 1) // SLICE_K
        self._reserve(1, 1, slices * m * n)
        var threads = slices * n
        self.ctx.enqueue_function[_mm_partial](
            pa, pw, _dptr(self.dev_p), Int32(m), Int32(k), Int32(n), Int32(slices),
            grid_dim=(threads + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        self.ctx.enqueue_function[_mm_reduce](
            _dptr(self.dev_p), pc, pb, Int32(m), Int32(n), Int32(slices), Int32(1 if has_bias else 0),
            grid_dim=(m * n + BLOCK - 1) // BLOCK, block_dim=BLOCK)

    def matmul_dev(mut self, pa: FP, w: Int, pc: FP, bias: Int, bias_key: Int, m: Int, k: Int, n: Int) raises:
        """C[m,n] = A[m,k] @ W (+ bias) with A and C device buffers; no synchronisation."""
        var pb = pc
        var hb = False
        if bias != 0:
            pb = _dptr(self.buffers[self.weight(bias_key, bias, 1, n, False)])
            hb = True
        self._launch_mm(pa, _dptr(self.buffers[w]), pc, pb, hb, m, k, n)
        self.products += 1

    def matmul_tc_dev[
        TRANS_B: Bool = False,
    ](
        mut self,
        pa: FP,
        pb: FP,
        pc: FP,
        pbias: FP,
        has_bias: Bool,
        m: Int,
        k: Int,
        n: Int,
        act_mode: Int32 = TC_ACT_NONE,
    ) raises:
        """Tensor-Core `mma` device-resident GEMM `C[m, n] = act(A @ B + bias)` on `self.ctx`."""
        launch_tc_matmul_dev[TRANS_B](self.ctx, pa, pb, pc, pbias, has_bias, m, k, n, act_mode)
        self.products += 1
        self.tc_products += 1

    def matmul_tc_dev_w(
        mut self,
        pa: FP,
        w: Int,
        pc: FP,
        bias: Int,
        bias_key: Int,
        m: Int,
        k: Int,
        n: Int,
        act_mode: Int32 = TC_ACT_NONE,
    ) raises:
        """Tensor-Core `mma` device-resident GEMM against cached weight slot `w` (+ optional bias)."""
        var pb = pc
        var hb = False
        if bias != 0:
            pb = _dptr(self.buffers[self.weight(bias_key, bias, 1, n, False)])
            hb = True
        self.matmul_tc_dev[False](pa, _dptr(self.buffers[w]), pc, pb, hb, m, k, n, act_mode)

    def matmul_tc_typed_dev[
        TRANS_B: Bool = False,
    ](
        mut self,
        dtype: Int,
        slot_a_bytes: Int,
        slot_b_bytes: Int,
        slot_c_bytes: Int,
        pbias: FP,
        has_bias: Bool,
        m: Int,
        k: Int,
        n: Int,
        act_mode: Int32 = TC_ACT_NONE,
    ) raises:
        """Native FP16/BF16 Tensor-Core `mma` GEMM directly over `pool_bytes` or `SharedGpuBuffer.from_vulkan_typed` slots."""
        if m <= 0 or k <= 0 or n <= 0:
            return
        var warps = ((m + 15) // 16) * ((n + 7) // 8)
        var threads = warps * 32
        var addr_a = Int(self.ptr_bytes(slot_a_bytes))
        var addr_b = Int(self.ptr_bytes(slot_b_bytes))
        var addr_c = Int(self.ptr_bytes(slot_c_bytes))
        if dtype == DT_F16:
            self.ctx.enqueue_function[_mm_tc_mma_typed_kernel[DType.float16, TRANS_B]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=addr_a),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=addr_b),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=addr_c),
                pbias,
                Int32(m),
                Int32(k),
                Int32(n),
                Int32(1 if has_bias else 0),
                act_mode,
                grid_dim=(threads + 127) // 128,
                block_dim=128,
            )
        elif dtype == DT_BF16:
            self.ctx.enqueue_function[_mm_tc_mma_typed_kernel[DType.bfloat16, TRANS_B]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=addr_a),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=addr_b),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=addr_c),
                pbias,
                Int32(m),
                Int32(k),
                Int32(n),
                Int32(1 if has_bias else 0),
                act_mode,
                grid_dim=(threads + 127) // 128,
                block_dim=128,
            )
        else:
            self.matmul_tc_dev[TRANS_B](
                FP(unsafe_from_address=addr_a),
                FP(unsafe_from_address=addr_b),
                FP(unsafe_from_address=addr_c),
                pbias,
                has_bias,
                m,
                k,
                n,
                act_mode,
            )
            return
        self.products += 1
        self.tc_products += 1

    def activate_typed_dev(
        mut self,
        dtype: Int,
        slot_x_bytes: Int,
        slot_res_bytes: Int,
        n: Int,
        act_mode: Int32,
        has_res: Bool = False,
    ) raises:
        """Native FP16/BF16 in-place activation (+ optional residual add) on byte-typed VRAM slots."""
        if n <= 0:
            return
        var addr_x = Int(self.ptr_bytes(slot_x_bytes))
        var addr_r = Int(self.ptr_bytes(slot_res_bytes)) if has_res else addr_x
        var hr = Int32(1 if has_res else 0)
        if dtype == DT_F16:
            self.ctx.enqueue_function[_act_typed_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=addr_x),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=addr_r),
                Int32(n),
                act_mode,
                hr,
                grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK,
                block_dim=EW_BLOCK,
            )
        elif dtype == DT_BF16:
            self.ctx.enqueue_function[_act_typed_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=addr_x),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=addr_r),
                Int32(n),
                act_mode,
                hr,
                grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK,
                block_dim=EW_BLOCK,
            )

    def cast_f32_to_bytes_dev(mut self, dtype: Int, src_f32_slot: Int, dst_bytes_slot: Int, n: Int) raises:
        """Cast device F32 slot directly into a native FP16/BF16 `pool_bytes` or external typed slot."""
        if n <= 0:
            return
        var ps = self.ptr(src_f32_slot)
        var pd = Int(self.ptr_bytes(dst_bytes_slot))
        if dtype == DT_F16:
            self.ctx.enqueue_function[_cast_f32_to_typed_kernel[DType.float16]](
                ps,
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=pd),
                Int32(n),
                grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK,
                block_dim=EW_BLOCK,
            )
        elif dtype == DT_BF16:
            self.ctx.enqueue_function[_cast_f32_to_typed_kernel[DType.bfloat16]](
                ps,
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=pd),
                Int32(n),
                grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK,
                block_dim=EW_BLOCK,
            )

    def cast_bytes_to_f32_dev(mut self, dtype: Int, src_bytes_slot: Int, dst_f32_slot: Int, n: Int) raises:
        """Cast native FP16/BF16 `pool_bytes` or external typed slot directly into a device F32 slot."""
        if n <= 0:
            return
        var ps = Int(self.ptr_bytes(src_bytes_slot))
        var pd = self.ptr(dst_f32_slot)
        if dtype == DT_F16:
            self.ctx.enqueue_function[_cast_typed_to_f32_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ps),
                pd,
                Int32(n),
                grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK,
                block_dim=EW_BLOCK,
            )
        elif dtype == DT_BF16:
            self.ctx.enqueue_function[_cast_typed_to_f32_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ps),
                pd,
                Int32(n),
                grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK,
                block_dim=EW_BLOCK,
            )

    def gather_matmul_dev(mut self, px: FP, cin: Int, idx: List[Float32], m: Int, slots: Int, w: Int,
                          pc: FP, n: Int) raises:
        """`gather_matmul` with X and C on the device (the index table is uploaded)."""
        if m * slots > self.cap_i:
            self.ctx.synchronize()
            self.cap_i = m * slots
            self.host_i = self.ctx.enqueue_create_host_buffer[DType.float32](self.cap_i)
            self.dev_i = self.ctx.enqueue_create_buffer[DType.float32](self.cap_i)
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](Int(self.host_i.unsafe_ptr()), Int(idx.unsafe_ptr()), m * slots * 4)
        self.ctx.enqueue_copy(self.dev_i.create_sub_buffer[DType.float32](0, m * slots),
                              self.host_i.create_sub_buffer[DType.float32](0, m * slots))
        var tn = (n + TBN - 1) // TBN
        var tm = (m + TBM - 1) // TBM
        self.ctx.enqueue_function[_mm_tiled[True]](
            px, _dptr(self.buffers[w]), pc, pc, Int32(m), Int32(slots * cin), Int32(n), Int32(0), Int32(tn),
            _dptr(self.dev_i), Int32(cin), Int32(slots), grid_dim=tn * tm, block_dim=256)
        self.products += 1

    def attention_dev(mut self, pq: FP, pk: FP, pv: FP, po: FP, X: Int, L: Int, S: Int, H: Int, D: Int,
                      scale: Float32) raises -> Bool:
        if D > AW_MAXD:
            return False
        var rbk = (L + AT_ROWS - 1) // AT_ROWS
        var grid = X * H * rbk
        if D > 128:
            var wbk = (L + AW_ROWS - 1) // AW_ROWS
            self.ctx.enqueue_function[_attn_wide_kernel[DType.float32]](pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale,
                                                         Int32(wbk), grid_dim=X * H * wbk, block_dim=AW_THREADS)
        elif D <= 16:
            self.ctx.enqueue_function[_attn_kernel[16]](pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale,
                                                        Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        elif D <= 32:
            self.ctx.enqueue_function[_attn_kernel[32]](pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale,
                                                        Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        elif D <= 64:
            self.ctx.enqueue_function[_attn_kernel[64]](pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale,
                                                        Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        else:
            self.ctx.enqueue_function[_attn_kernel[128]](pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale,
                                                         Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
        return True

    def binary_dev(mut self, code: Int, pa: FP, pb: FP, po: FP, n: Int, period: Int, mode: Int, scalar: Float32,
                   swap: Bool) raises:
        self.ctx.enqueue_function[_ew_binary_kernel[DType.float32]](
            pa, pb, po, Int32(n), Int32(max(period, 1)), Int32(mode), Int32(code), scalar, Int32(1 if swap else 0),
            grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK, block_dim=EW_BLOCK)

    def unary_dev(mut self, code: Int, pa: FP, po: FP, n: Int) raises:
        self.ctx.enqueue_function[_ew_unary_kernel[DType.float32]](pa, po, Int32(n), Int32(code),
                                                    grid_dim=(n + EW_BLOCK - 1) // EW_BLOCK, block_dim=EW_BLOCK)

    def layer_norm_dev(mut self, px: FP, pg: FP, pb: FP, po: FP, rows: Int, n: Int, eps: Float32, has_b: Bool) raises:
        self.ctx.enqueue_function[_layer_norm_kernel[DType.float32]](px, pg, pb, po, Int32(n), eps, Int32(1 if has_b else 0),
                                                      grid_dim=rows, block_dim=LN_THREADS)

    def attention_typed_dev(
        mut self,
        dtype: Int,
        slot_q: Int,
        slot_k: Int,
        slot_v: Int,
        slot_o: Int,
        X: Int,
        L: Int,
        S: Int,
        H: Int,
        D: Int,
        scale: Float32,
    ) raises -> Bool:
        """Native `DT_F16` / `DT_BF16` / `DT_F32` online-softmax multi-head attention over byte-pooled or external typed slots (up to `D <= 512`, #083)."""
        if D > AW_MAXD or D <= 0:
            return False
        var rbk = (L + AT_ROWS - 1) // AT_ROWS
        var grid = X * H * rbk
        var aq = Int(self.ptr_bytes(slot_q))
        var ak = Int(self.ptr_bytes(slot_k))
        var av = Int(self.ptr_bytes(slot_v))
        var ao = Int(self.ptr_bytes(slot_o))
        if dtype == DT_F16:
            var pq = Pointer[Float16, MutAnyOrigin](unsafe_from_address=aq)
            var pk = Pointer[Float16, MutAnyOrigin](unsafe_from_address=ak)
            var pv = Pointer[Float16, MutAnyOrigin](unsafe_from_address=av)
            var po = Pointer[Float16, MutAnyOrigin](unsafe_from_address=ao)
            if D > 128:
                var wbk = (L + AW_ROWS - 1) // AW_ROWS
                self.ctx.enqueue_function[_attn_wide_kernel[DType.float16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(wbk), grid_dim=X * H * wbk, block_dim=AW_THREADS)
            elif D <= 16:
                self.ctx.enqueue_function[_attn_kernel[16, DType.float16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            elif D <= 32:
                self.ctx.enqueue_function[_attn_kernel[32, DType.float16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            elif D <= 64:
                self.ctx.enqueue_function[_attn_kernel[64, DType.float16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            else:
                self.ctx.enqueue_function[_attn_kernel[128, DType.float16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            return True
        if dtype == DT_BF16:
            var pq = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=aq)
            var pk = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ak)
            var pv = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=av)
            var po = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ao)
            if D > 128:
                var wbk = (L + AW_ROWS - 1) // AW_ROWS
                self.ctx.enqueue_function[_attn_wide_kernel[DType.bfloat16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(wbk), grid_dim=X * H * wbk, block_dim=AW_THREADS)
            elif D <= 16:
                self.ctx.enqueue_function[_attn_kernel[16, DType.bfloat16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            elif D <= 32:
                self.ctx.enqueue_function[_attn_kernel[32, DType.bfloat16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            elif D <= 64:
                self.ctx.enqueue_function[_attn_kernel[64, DType.bfloat16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            else:
                self.ctx.enqueue_function[_attn_kernel[128, DType.bfloat16]](
                    pq, pk, pv, po, Int32(L), Int32(S), Int32(H), Int32(D), scale, Int32(rbk), grid_dim=grid, block_dim=AT_ROWS)
            return True
        return self.attention_dev(
            FP(unsafe_from_address=aq), FP(unsafe_from_address=ak),
            FP(unsafe_from_address=av), FP(unsafe_from_address=ao),
            X, L, S, H, D, scale,
        )

    def binary_typed_dev(
        mut self,
        dtype: Int,
        code: Int,
        slot_a: Int,
        slot_b: Int,
        slot_o: Int,
        n: Int,
        period: Int,
        mode: Int,
        scalar: Float32,
        swap: Bool,
    ) raises:
        """Native `DT_F16` / `DT_BF16` / `DT_F32` element-wise binary op on byte-pooled or external typed slots."""
        if n <= 0:
            return
        var aa = Int(self.ptr_bytes(slot_a))
        var ab = Int(self.ptr_bytes(slot_b)) if mode != 1 else aa
        var ao = Int(self.ptr_bytes(slot_o))
        var per = Int32(max(period, 1))
        var sw = Int32(1 if swap else 0)
        var grid = (n + EW_BLOCK - 1) // EW_BLOCK
        if dtype == DT_F16:
            self.ctx.enqueue_function[_ew_binary_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=aa),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ab),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ao),
                Int32(n), per, Int32(mode), Int32(code), scalar, sw,
                grid_dim=grid, block_dim=EW_BLOCK,
            )
        elif dtype == DT_BF16:
            self.ctx.enqueue_function[_ew_binary_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=aa),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ab),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ao),
                Int32(n), per, Int32(mode), Int32(code), scalar, sw,
                grid_dim=grid, block_dim=EW_BLOCK,
            )
        else:
            self.binary_dev(
                code, FP(unsafe_from_address=aa), FP(unsafe_from_address=ab), FP(unsafe_from_address=ao),
                n, period, mode, scalar, swap,
            )

    def unary_typed_dev(
        mut self,
        dtype: Int,
        code: Int,
        slot_a: Int,
        slot_o: Int,
        n: Int,
    ) raises:
        """Native `DT_F16` / `DT_BF16` / `DT_F32` element-wise unary op on byte-pooled or external typed slots."""
        if n <= 0:
            return
        var aa = Int(self.ptr_bytes(slot_a))
        var ao = Int(self.ptr_bytes(slot_o))
        var grid = (n + EW_BLOCK - 1) // EW_BLOCK
        if dtype == DT_F16:
            self.ctx.enqueue_function[_ew_unary_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=aa),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ao),
                Int32(n), Int32(code), grid_dim=grid, block_dim=EW_BLOCK,
            )
        elif dtype == DT_BF16:
            self.ctx.enqueue_function[_ew_unary_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=aa),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ao),
                Int32(n), Int32(code), grid_dim=grid, block_dim=EW_BLOCK,
            )
        else:
            self.unary_dev(code, FP(unsafe_from_address=aa), FP(unsafe_from_address=ao), n)

    def layer_norm_typed_dev(
        mut self,
        dtype: Int,
        slot_x: Int,
        slot_g: Int,
        slot_b: Int,
        slot_o: Int,
        rows: Int,
        n: Int,
        eps: Float32,
        has_b: Bool,
    ) raises:
        """Native `DT_F16` / `DT_BF16` / `DT_F32` LayerNorm (FP32 stats) on byte-pooled or external typed slots."""
        if rows <= 0 or n <= 0:
            return
        var ax = Int(self.ptr_bytes(slot_x))
        var ag = Int(self.ptr_bytes(slot_g))
        var ab = Int(self.ptr_bytes(slot_b)) if has_b else ag
        var ao = Int(self.ptr_bytes(slot_o))
        var hb = Int32(1 if has_b else 0)
        if dtype == DT_F16:
            self.ctx.enqueue_function[_layer_norm_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ax),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ag),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ab),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=ao),
                Int32(n), eps, hb, grid_dim=rows, block_dim=LN_THREADS,
            )
        elif dtype == DT_BF16:
            self.ctx.enqueue_function[_layer_norm_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ax),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ag),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ab),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=ao),
                Int32(n), eps, hb, grid_dim=rows, block_dim=LN_THREADS,
            )
        else:
            self.layer_norm_dev(
                FP(unsafe_from_address=ax), FP(unsafe_from_address=ag),
                FP(unsafe_from_address=ab), FP(unsafe_from_address=ao),
                rows, n, eps, has_b,
            )

    def copy_dev(mut self, src: FP, dst: FP, outer: Int, chunk: Int, s_stride: Int, s_off: Int, d_stride: Int,
                 d_off: Int) raises:
        var total = outer * chunk
        if total == 0:
            return
        self.ctx.enqueue_function[_copy_kernel](src, dst, Int32(total), Int32(chunk), Int32(s_stride), Int32(s_off),
                                                Int32(d_stride), Int32(d_off),
                                                grid_dim=(total + EW_BLOCK - 1) // EW_BLOCK, block_dim=EW_BLOCK)

    def gather_rows_dev(mut self, src: FP, idx: List[Float32], dst: FP, row: Int) raises:
        """`dst`[i, :] = src[idx[i], :] (row length `row`); the index list is uploaded."""
        var n = len(idx)
        if n == 0:
            return
        var slot = self.alloc(n)
        self.upload(slot, Int(idx.unsafe_ptr()), n)
        var total = n * row
        self.ctx.enqueue_function[_gather_rows_kernel](src, self.ptr(slot), dst, Int32(total), Int32(row),
                                                       grid_dim=(total + EW_BLOCK - 1) // EW_BLOCK, block_dim=EW_BLOCK)
        self.release(slot)

    def cast_bytes_dev(mut self, src_dtype: Int, dst_dtype: Int, src_slot: Int, dst_slot: Int, n: Int) raises:
        """Casts `n` elements between `DT_F32`/`DT_F16`/`DT_BF16` strictly across `pool_bytes` slots (`#082`)."""
        if n <= 0:
            return
        if src_dtype == dst_dtype:
            self.copy_bytes_dev(src_slot, dst_slot, n * dtype_byte_size(src_dtype))
            return
        var sa = Int(self.ptr_bytes(src_slot))
        var da = Int(self.ptr_bytes(dst_slot))
        var g = (n + EW_BLOCK - 1) // EW_BLOCK
        if src_dtype == DT_F32 and dst_dtype == DT_F16:
            self.ctx.enqueue_function[_cast_f32_to_typed_kernel[DType.float16]](
                FP(unsafe_from_address=sa), Pointer[Float16, MutAnyOrigin](unsafe_from_address=da), Int32(n),
                grid_dim=g, block_dim=EW_BLOCK,
            )
        elif src_dtype == DT_F32 and dst_dtype == DT_BF16:
            self.ctx.enqueue_function[_cast_f32_to_typed_kernel[DType.bfloat16]](
                FP(unsafe_from_address=sa), Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=da), Int32(n),
                grid_dim=g, block_dim=EW_BLOCK,
            )
        elif src_dtype == DT_F16 and dst_dtype == DT_F32:
            self.ctx.enqueue_function[_cast_typed_to_f32_kernel[DType.float16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=sa), FP(unsafe_from_address=da), Int32(n),
                grid_dim=g, block_dim=EW_BLOCK,
            )
        elif src_dtype == DT_BF16 and dst_dtype == DT_F32:
            self.ctx.enqueue_function[_cast_typed_to_f32_kernel[DType.bfloat16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sa), FP(unsafe_from_address=da), Int32(n),
                grid_dim=g, block_dim=EW_BLOCK,
            )
        elif src_dtype == DT_F16 and dst_dtype == DT_BF16:
            self.ctx.enqueue_function[_cast_half_to_half_kernel[DType.float16, DType.bfloat16]](
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=sa),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=da),
                Int32(n),
                grid_dim=g, block_dim=EW_BLOCK,
            )
        elif src_dtype == DT_BF16 and dst_dtype == DT_F16:
            self.ctx.enqueue_function[_cast_half_to_half_kernel[DType.bfloat16, DType.float16]](
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=sa),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=da),
                Int32(n),
                grid_dim=g, block_dim=EW_BLOCK,
            )

    def copy_typed_dev(
        mut self, dtype: Int, src_slot: Int, dst_slot: Int,
        outer: Int, chunk: Int, s_stride: Int, s_off: Int, d_stride: Int, d_off: Int,
    ) raises:
        """Strided element copy on `pool_bytes` slots preserving exact `DT_F32`/`DT_F16`/`DT_BF16` width (`#082`)."""
        var total = outer * chunk
        if total <= 0:
            return
        if dtype == DT_F16 or dtype == DT_BF16:
            var ps = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=Int(self.ptr_bytes(src_slot)))
            var pd = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=Int(self.ptr_bytes(dst_slot)))
            self.ctx.enqueue_function[_copy_u16_kernel](
                ps, pd, Int32(total), Int32(chunk), Int32(s_stride), Int32(s_off), Int32(d_stride), Int32(d_off),
                grid_dim=(total + EW_BLOCK - 1) // EW_BLOCK, block_dim=EW_BLOCK,
            )
        else:
            self.copy_dev(
                self.ptr_as_fp_bytes(src_slot), self.ptr_as_fp_bytes(dst_slot),
                outer, chunk, s_stride, s_off, d_stride, d_off,
            )

    def gather_rows_typed_dev(mut self, dtype: Int, src_slot: Int, idx: List[Float32], dst_slot: Int, row: Int) raises:
        """Native typed row gather on `pool_bytes` slots for `DT_F32`/`DT_F16`/`DT_BF16` (`#082`)."""
        var n = len(idx)
        if n == 0 or row <= 0:
            return
        if dtype == DT_F16 or dtype == DT_BF16:
            var islot = self.alloc(n)
            self.upload(islot, Int(idx.unsafe_ptr()), n)
            var total = n * row
            var ps = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=Int(self.ptr_bytes(src_slot)))
            var pd = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=Int(self.ptr_bytes(dst_slot)))
            self.ctx.enqueue_function[_gather_rows_u16_kernel](
                ps, self.ptr(islot), pd, Int32(total), Int32(row),
                grid_dim=(total + EW_BLOCK - 1) // EW_BLOCK, block_dim=EW_BLOCK,
            )
            self.release(islot)
        else:
            self.gather_rows_dev(self.ptr_as_fp_bytes(src_slot), idx, self.ptr_as_fp_bytes(dst_slot), row)

    def decoder_attention(mut self, q: FP, o: FP, pk: FP, pv: FP, gk: FP, gv: FP, anc: FP, rows: Int,
                          prefix_len: Int, causal: Bool, steps: Int, beams_cap: Int, hid: Int, heads: Int,
                          scale: Float32, anc_stride: Int) raises -> Bool:
        """`_dec_attn_kernel` launch; False when the head dim is not 64 or the context is too long."""
        if hid // heads != DA_HD or (prefix_len if not causal else rows) + steps > DA_MAXT:
            return False
        self.ctx.enqueue_function[_dec_attn_kernel](
            q, o, pk, pv, gk, gv, anc, Int32(prefix_len), Int32(1 if causal else 0), Int32(steps), Int32(beams_cap),
            Int32(hid), Int32(heads), scale, Int32(max(anc_stride, 1)), grid_dim=rows * heads, block_dim=DA_THREADS)
        return True

    def weight_f16(mut self, key: Int, src_raw: Int, rows: Int, cols: Int) raises -> Int:
        """Upload a compact FP16 weight matrix directly in 2 B/elem without FP32 expansion."""
        var found = self.weights_f16.get(key)
        if found:
            return found.value()
        var n = rows * cols
        var buf = self.ctx.enqueue_create_buffer[DType.float16](n)
        with buf.map_to_host() as h:
            _ = external_call["memcpy", Int](Int(h.unsafe_ptr()), src_raw, n * 2)
        var idx = len(self.buffers_f16)
        self.buffers_f16.append(buf^)
        self.weights_f16[key] = idx
        self.uploaded_bytes += n * 2
        return idx

    def weight_bf16(mut self, key: Int, src_raw: Int, rows: Int, cols: Int) raises -> Int:
        """Upload a compact BF16 weight matrix directly in 2 B/elem without FP32 expansion."""
        var found = self.weights_bf16.get(key)
        if found:
            return found.value()
        var n = rows * cols
        var buf = self.ctx.enqueue_create_buffer[DType.bfloat16](n)
        with buf.map_to_host() as h:
            _ = external_call["memcpy", Int](Int(h.unsafe_ptr()), src_raw, n * 2)
        var idx = len(self.buffers_bf16)
        self.buffers_bf16.append(buf^)
        self.weights_bf16[key] = idx
        self.uploaded_bytes += n * 2
        return idx

    def weight_typed_slot(mut self, key: Int, dtype: Int, src_raw: Int, rows: Int, cols: Int) raises -> Int:
        """Upload/cache a compact `DT_F16` / `DT_BF16` weight matrix and return a persistent typed VRAM slot for `matmul_tc_typed_dev` (#083)."""
        var skey = (key << 3) | (dtype & 7)
        var found = self.typed_weight_slots.get(skey)
        if found:
            return found.value()
        var n = rows * cols
        var dev_addr: Int
        if dtype == DT_F16:
            var widx = self.weight_f16(key, src_raw, rows, cols)
            dev_addr = Int(self.buffers_f16[widx].unsafe_ptr())
        elif dtype == DT_BF16:
            var widx = self.weight_bf16(key, src_raw, rows, cols)
            dev_addr = Int(self.buffers_bf16[widx].unsafe_ptr())
        else:
            var widx = self.weight(key, src_raw, rows, cols, False)
            dev_addr = Int(self.buffers[widx].unsafe_ptr())
        var slot = self.alloc_external_typed_slot(dev_addr, n, dtype)
        self.typed_weight_slots[skey] = slot
        return slot

    def weight_i8(
        mut self, key: Int, src_raw: Int, rows: Int, cols: Int, scale: Float32, zero_point: Int = 0
    ) raises -> Int:
        """Upload a compact INT8 quantized weight matrix directly in 1 B/elem."""
        var found = self.weights_i8.get(key)
        if found:
            return found.value()
        var n = rows * cols
        var buf = self.ctx.enqueue_create_buffer[DType.int8](n)
        with buf.map_to_host() as h:
            _ = external_call["memcpy", Int](Int(h.unsafe_ptr()), src_raw, n)
        var idx = len(self.buffers_i8)
        self.buffers_i8.append(buf^)
        self.scales_i8.append(scale)
        self.zps_i8.append(zero_point)
        self.weights_i8[key] = idx
        self.uploaded_bytes += n
        return idx

    def matmul_mixed_tc_dev[
        ACT_DTYPE: DType,
        W_DTYPE: DType,
        OUT_DTYPE: DType = DType.float32,
        TRANS_B: Bool = False,
    ](
        mut self,
        pa: Pointer[Scalar[ACT_DTYPE], MutAnyOrigin],
        pb: Pointer[Scalar[W_DTYPE], MutAnyOrigin],
        pc: Pointer[Scalar[OUT_DTYPE], MutAnyOrigin],
        pbias: FP,
        has_bias: Bool,
        m: Int,
        k: Int,
        n: Int,
        act_mode: Int32 = TC_ACT_NONE,
    ) raises:
        """Mixed-precision Tensor-Core `mma` GEMM parameterized over activation, weight, and output dtypes."""
        if m <= 0 or k <= 0 or n <= 0:
            return
        comptime MMA_DT = DType.float16 if (W_DTYPE == DType.float16 or ACT_DTYPE == DType.float16) else DType.bfloat16
        var warps = ((m + 15) // 16) * ((n + 7) // 8)
        var threads = warps * 32
        self.ctx.enqueue_function[_mm_tc_mma_kernel[TRANS_B, ACT_DTYPE, W_DTYPE, OUT_DTYPE, MMA_DT]](
            pa,
            pb,
            pc,
            pbias,
            Int32(m),
            Int32(k),
            Int32(n),
            Int32(1 if has_bias else 0),
            act_mode,
            grid_dim=(threads + 127) // 128,
            block_dim=128,
        )
        self.products += 1
        self.tc_products += 1

    def matmul_compact_tc_dev(
        mut self,
        dtype: Int,
        pa: FP,
        w_idx: Int,
        pc: FP,
        m: Int,
        k: Int,
        n: Int,
        trans_b: Bool = False,
        bias: Int = 0,
        bias_key: Int = 0,
        act_mode: Int32 = TC_ACT_NONE,
    ) raises:
        """Route compact F16 / BF16 / INT8 resident weights directly to hardware Tensor-Core `mma` GEMM."""
        if m <= 0 or k <= 0 or n <= 0:
            return
        var pb = pc
        var hb = False
        if bias != 0:
            var bi = self.weight(bias_key, bias, 1, n, False)
            pb = _dptr(self.buffers[bi])
            hb = True
        var warps = ((m + 15) // 16) * ((n + 7) // 8)
        var threads = warps * 32
        var grid = (threads + 127) // 128
        var hb_i = Int32(1 if hb else 0)
        if dtype == DT_F16:
            var pw = Pointer[Float16, MutAnyOrigin](unsafe_from_address=Int(self.buffers_f16[w_idx].unsafe_ptr()))
            if trans_b:
                self.matmul_mixed_tc_dev[DType.float32, DType.float16, DType.float32, True](
                    pa, pw, pc, pb, hb, m, k, n, act_mode
                )
            else:
                self.matmul_mixed_tc_dev[DType.float32, DType.float16, DType.float32, False](
                    pa, pw, pc, pb, hb, m, k, n, act_mode
                )
            return
        if dtype == DT_BF16:
            var pw = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(self.buffers_bf16[w_idx].unsafe_ptr()))
            if trans_b:
                self.matmul_mixed_tc_dev[DType.float32, DType.bfloat16, DType.float32, True](
                    pa, pw, pc, pb, hb, m, k, n, act_mode
                )
            else:
                self.matmul_mixed_tc_dev[DType.float32, DType.bfloat16, DType.float32, False](
                    pa, pw, pc, pb, hb, m, k, n, act_mode
                )
            return
        if dtype == DT_I8:
            var pw = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(self.buffers_i8[w_idx].unsafe_ptr()))
            if trans_b:
                self.ctx.enqueue_function[_mm_tc_mma_i8_kernel[True, DType.float32, DType.float32]](
                    pa, pw, pc, pb, Int32(m), Int32(k), Int32(n),
                    self.scales_i8[w_idx], Int32(self.zps_i8[w_idx]), hb_i, act_mode,
                    grid_dim=grid, block_dim=128,
                )
            else:
                self.ctx.enqueue_function[_mm_tc_mma_i8_kernel[False, DType.float32, DType.float32]](
                    pa, pw, pc, pb, Int32(m), Int32(k), Int32(n),
                    self.scales_i8[w_idx], Int32(self.zps_i8[w_idx]), hb_i, act_mode,
                    grid_dim=grid, block_dim=128,
                )
            self.products += 1
            self.tc_products += 1
            return
        if trans_b:
            self.matmul_tc_dev[True](pa, _dptr(self.buffers[w_idx]), pc, pb, hb, m, k, n, act_mode)
        else:
            self.matmul_tc_dev[False](pa, _dptr(self.buffers[w_idx]), pc, pb, hb, m, k, n, act_mode)

    def matmul_compact_dev(
        mut self,
        dtype: Int,
        pa: FP,
        w_idx: Int,
        pc: FP,
        m: Int,
        k: Int,
        n: Int,
        trans_b: Bool = False,
        bias: Int = 0,
        bias_key: Int = 0,
        use_tc: Bool = False,
    ) raises:
        """Device-resident compact F16/BF16/INT8 GEMM (+ optional row bias).
        Routes to hardware Tensor-Core `mma` when `use_tc` is True, else tiled 16x16 shared-memory GEMM."""
        if use_tc:
            self.matmul_compact_tc_dev(dtype, pa, w_idx, pc, m, k, n, trans_b, bias, bias_key)
            return
        var tiles_m = (m + _CTILE - 1) // _CTILE
        var tiles_n = (n + _CTILE - 1) // _CTILE
        var grid = tiles_m * tiles_n
        var tb = Int32(1 if trans_b else 0)
        var pb = pc
        var has_b = Int32(0)
        if bias != 0:
            var bi = self.weight(bias_key, bias, 1, n, False)
            pb = _dptr(self.buffers[bi])
            has_b = Int32(1)
        if dtype == DT_F16:
            var pw = Pointer[Float16, MutAnyOrigin](unsafe_from_address=Int(self.buffers_f16[w_idx].unsafe_ptr()))
            self.ctx.enqueue_function[_mm_compact_f16_kernel](
                pa, pw, pc, pb, Int32(m), Int32(k), Int32(n), has_b, tb, Int32(tiles_n),
                grid_dim=grid, block_dim=_CTILE * _CTILE
            )
        elif dtype == DT_BF16:
            var pw = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(self.buffers_bf16[w_idx].unsafe_ptr()))
            self.ctx.enqueue_function[_mm_compact_bf16_kernel](
                pa, pw, pc, pb, Int32(m), Int32(k), Int32(n), has_b, tb, Int32(tiles_n),
                grid_dim=grid, block_dim=_CTILE * _CTILE
            )
        elif dtype == DT_I8:
            var pw = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(self.buffers_i8[w_idx].unsafe_ptr()))
            self.ctx.enqueue_function[_mm_compact_i8_kernel](
                pa,
                pw,
                pc,
                pb,
                Int32(m),
                Int32(k),
                Int32(n),
                self.scales_i8[w_idx],
                Int32(self.zps_i8[w_idx]),
                has_b,
                tb,
                Int32(tiles_n),
                grid_dim=grid,
                block_dim=_CTILE * _CTILE,
            )
        else:
            self._launch_mm(pa, _dptr(self.buffers[w_idx]), pc, pb, has_b != 0, m, k, n)
        self.products += 1

    def matmul_compact(
        mut self,
        dtype: Int,
        pa_host: Int,
        w_idx: Int,
        pc_host: Int,
        m: Int,
        k: Int,
        n: Int,
        trans_b: Bool = False,
        bias: Int = 0,
        bias_key: Int = 0,
        use_tc: Bool = False,
    ) raises:
        """Host-backed convenience wrapper for compact F16/BF16/INT8 weight GEMM (+ bias, optional Tensor Cores)."""
        var sa = self.alloc(m * k)
        var sc = self.alloc(m * n)
        self.upload(sa, pa_host, m * k)
        self.matmul_compact_dev(
            dtype, self.ptr(sa), w_idx, self.ptr(sc), m, k, n, trans_b, bias, bias_key, use_tc
        )
        self.download(sc, pc_host, m * n)
        self.release(sc)
        self.release(sa)

    def ew_binary_typed_dev(
        mut self,
        dtype: Int,
        code: Int,
        slot_a: Int,
        slot_b: Int,
        slot_o: Int,
        n: Int,
        period: Int,
        mode: Int,
        scalar: Float32,
        swap: Bool,
    ) raises:
        """Alias forwarding to `binary_typed_dev` for typed F16/BF16/F32 elementwise binary ops."""
        self.binary_typed_dev(dtype, code, slot_a, slot_b, slot_o, n, period, mode, scalar, swap)

    def ew_unary_typed_dev(
        mut self,
        dtype: Int,
        code: Int,
        slot_a: Int,
        slot_o: Int,
        n: Int,
    ) raises:
        """Alias forwarding to `unary_typed_dev` for typed F16/BF16/F32 elementwise unary ops."""
        self.unary_typed_dev(dtype, code, slot_a, slot_o, n)

    def matmul_nbits_i4(
        mut self,
        a_host: Int,
        bp_host: Int,
        bp_bytes: Int,
        scales_host: Int,
        scales_len: Int,
        zp_host: Int,
        zp_bytes: Int,
        c_host: Int,
        m: Int,
        kk: Int,
        n_out: Int,
        block_size: Int,
        n_blocks: Int,
        blob_bytes: Int,
    ) raises:
        """GPU INT4 block-quantized `MatMulNBits` over byte-pooled VRAM buffers."""
        var total = m * n_out
        if total <= 0 or kk <= 0 or bp_bytes <= 0:
            return
        var sa = self.alloc_bytes(m * kk * 4)
        var sb = self.alloc_bytes(bp_bytes)
        var ss = self.alloc_bytes(max(1, scales_len) * 4)
        var sz = self.alloc_bytes(max(1, zp_bytes))
        var sc = self.alloc_bytes(total * 4)
        self.upload_bytes(sa, a_host, m * kk * 4)
        self.upload_bytes(sb, bp_host, bp_bytes)
        self.upload_bytes(ss, scales_host, scales_len * 4)
        var has_zp = Int32(1 if (zp_host != 0 and zp_bytes > 0) else 0)
        if has_zp != 0:
            self.upload_bytes(sz, zp_host, zp_bytes)
        self.ctx.enqueue_function[_matmul_nbits_i4_kernel](
            self.ptr_as_fp_bytes(sa),
            self.ptr_bytes(sb),
            self.ptr_as_fp_bytes(ss),
            self.ptr_bytes(sz),
            self.ptr_as_fp_bytes(sc),
            Int32(m),
            Int32(kk),
            Int32(n_out),
            Int32(block_size),
            Int32(n_blocks),
            Int32(blob_bytes),
            has_zp,
            grid_dim=(total + EW_BLOCK - 1) // EW_BLOCK,
            block_dim=EW_BLOCK,
        )
        self.download_bytes(sc, c_host, total * 4)
        self.release_bytes(sc)
        self.release_bytes(sz)
        self.release_bytes(ss)
        self.release_bytes(sb)
        self.release_bytes(sa)
        self.products += 1

    def qlinear_matmul_i8(
        mut self,
        a_host: Int,
        b_host: Int,
        y_host: Int,
        m: Int,
        kk: Int,
        n: Int,
        asc: Float32,
        azp: Int,
        bsc: Float32,
        bzp: Int,
        ysc: Float32,
        yzp: Int,
        a_signed: Bool,
        b_signed: Bool,
        y_signed: Bool,
    ) raises:
        """GPU INT8/UINT8 `QLinearMatMul` over byte-pooled VRAM buffers."""
        var total = m * n
        if total <= 0 or kk <= 0:
            return
        var sa = self.alloc_bytes(m * kk)
        var sb = self.alloc_bytes(kk * n)
        var sy = self.alloc_bytes(total)
        self.upload_bytes(sa, a_host, m * kk)
        self.upload_bytes(sb, b_host, kk * n)
        var inv_ysc = Float32(1.0) / (ysc if ysc != Float32(0.0) else Float32(1.0))
        self.ctx.enqueue_function[_matmul_qlinear_i8_kernel](
            self.ptr_bytes(sa),
            self.ptr_bytes(sb),
            self.ptr_bytes(sy),
            Int32(m),
            Int32(kk),
            Int32(n),
            asc,
            Int32(azp),
            bsc,
            Int32(bzp),
            inv_ysc,
            Int32(yzp),
            Int32(1 if a_signed else 0),
            Int32(1 if b_signed else 0),
            Int32(1 if y_signed else 0),
            grid_dim=(total + EW_BLOCK - 1) // EW_BLOCK,
            block_dim=EW_BLOCK,
        )
        self.download_bytes(sy, y_host, total)
        self.release_bytes(sy)
        self.release_bytes(sb)
        self.release_bytes(sa)
        self.products += 1
