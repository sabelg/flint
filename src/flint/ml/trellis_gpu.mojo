"""GPU building blocks for the TRELLIS Text XL port.

TRELLIS runs its transformer and convolution torsos in float16. Activations stay on
the device as float32 `Rows` holding fp16-rounded values. Linears and submanifold
sparse convolutions use fp16 tensor cores with float32 accumulation, on resident
weights in the checkpoint's [out, taps, in] layout; dense products stage 64 x 64 tiles
through shared memory (`_dense_mma`) and stay bit-identical to the one-warp-per-tile
kernel. Norms, modulation, gating, activations, attention and sparse up/downsampling
are small fused kernels; `full_attention` can run on tensor cores instead (opt-in).
"""
from std.ffi import external_call
from std.math import exp, sqrt, tanh
from std.memory import stack_allocation
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.compute.mma import mma
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.utils import StaticTuple
from flint.ml.gen3d_gpu_runtime import (
    _g3d_concat_cols_kernel,
    _g3d_cross_attn_kernel,
)
from flint.ml.gpu import TC_ACT_NONE, launch_tc_matmul_dev
from flint.ml.pixal3d_decoder import _sparse_product
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime HP = Pointer[Float16, MutAnyOrigin]
comptime _ROWS: Int = 64  # query rows (threads) per attention block
comptime _KEYS: Int = 32  # keys per shared-memory tile
comptime _EW: Int = 256
comptime _LN: Int = 256

comptime ACT_NONE: Int = 0
comptime ACT_SILU: Int = 1
comptime ACT_GELU: Int = 2


@always_inline
def half(x: Float32) -> Float32:
    return Float32(Float16(x))


@always_inline
def _fp(address: Int) -> FP:
    return FP(unsafe_from_address=address)


@always_inline
def _act(v: Float32, act: Int32) -> Float32:
    if act == 1:
        return half(v / (1 + exp(-v)))
    if act == 2:
        return half(v * 0.5 * (1 + tanh(Float32(0.7978845608) * (v + Float32(0.044715) * v * v * v))))
    return v


# ---------------------------------------------------------------- kernels


def _to_half(src: FP, dst: HP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, Float16(src.unsafe_load(i)))


def _bias_half(y: FP, b: FP, n: Int32, cols: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        y.unsafe_store(i, half(y.unsafe_load(i) + b.unsafe_load(i % Int(cols))))


def _unary(x: FP, n: Int32, act: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        x.unsafe_store(i, _act(x.unsafe_load(i), act))


def _gate(x: FP, h: FP, mod: FP, n: Int32, cols: Int32, gate: Int32):
    """x = half(x + half(h * mod[gate]))  (gate < 0: x = half(x + h))."""
    var i = Int(global_idx.x)
    if i < Int(n):
        var v = h.unsafe_load(i)
        if gate >= 0:
            v = half(v * mod.unsafe_load(Int(gate) * Int(cols) + i % Int(cols)))
        x.unsafe_store(i, half(x.unsafe_load(i) + v))


def _norm(
    x: FP, o: FP, g: FP, b: FP, cols: Int32, eps: Float32, affine: Int32,
    mod: FP, shift: Int32, scale: Int32, act: Int32,
):
    """Row LayerNorm (float32 statistics, fp16 output), optional affine, optional
    `h * (1 + mod[scale]) + mod[shift]` modulation, then an optional activation."""
    var sh = stack_allocation[_LN, Float32, address_space=AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var nn = Int(cols)
    var base = Int(block_idx.x) * nn
    var s: Float32 = 0
    var i = t
    while i < nn:
        s += x.unsafe_load(base + i)
        i += _LN
    sh[unsafe_offset=t] = s
    barrier()
    var w = _LN // 2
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
        var d = x.unsafe_load(base + i) - mean
        q += d * d
        i += _LN
    sh[unsafe_offset=t] = q
    barrier()
    w = _LN // 2
    while w > 0:
        if t < w:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + w]
        barrier()
        w //= 2
    var inv = 1.0 / sqrt(sh[unsafe_offset=0] / Float32(nn) + eps)
    i = t
    while i < nn:
        var y = (x.unsafe_load(base + i) - mean) * inv
        if affine != 0:
            y = y * g.unsafe_load(i) + b.unsafe_load(i)
        y = half(y)
        if shift >= 0:
            var sc = half(1 + mod.unsafe_load(Int(scale) * nn + i))
            y = half(half(y * sc) + mod.unsafe_load(Int(shift) * nn + i))
        o.unsafe_store(base + i, _act(y, act))
        i += _LN


def _rms_heads(x: FP, gamma: FP, rows: Int32, stride: Int32, offset: Int32, heads: Int32, dim: Int32):
    """MultiHeadRMSNorm: normalize each head vector, times gamma * sqrt(dim)."""
    var t = Int(global_idx.x)
    if t >= Int(rows) * Int(heads):
        return
    var r = t // Int(heads)
    var h = t % Int(heads)
    var dd = Int(dim)
    var start = r * Int(stride) + Int(offset) + h * dd
    var ss: Float32 = 0
    for j in range(dd):
        var v = x.unsafe_load(start + j)
        ss += v * v
    var inv = 1 / max(sqrt(ss), Float32(1e-12))
    var scale = sqrt(Float32(dd))
    for j in range(dd):
        x.unsafe_store(start + j, half(x.unsafe_load(start + j) * inv * gamma.unsafe_load(h * dd + j) * scale))


def _gather(src: FP, idx: IP, dst: FP, rows: Int32, cols: Int32):
    var i = Int(global_idx.x)
    if i < Int(rows) * Int(cols):
        var r = i // Int(cols)
        dst.unsafe_store(i, src.unsafe_load(Int(idx.unsafe_load(r)) * Int(cols) + i % Int(cols)))


def _mean_children(src: FP, first: IP, child: IP, dst: FP, rows: Int32, cols: Int32):
    var i = Int(global_idx.x)
    if i < Int(rows) * Int(cols):
        var r = i // Int(cols)
        var c = i % Int(cols)
        var a = Int(first.unsafe_load(r))
        var b = Int(first.unsafe_load(r + 1))
        var s: Float32 = 0
        for k in range(a, b):
            s += src.unsafe_load(Int(child.unsafe_load(k)) * Int(cols) + c)
        # torch.scatter_reduce(zeros, reduce="mean") keeps include_self=True, so the zero
        # it starts from counts as one more element.
        dst.unsafe_store(i, half(s / Float32(b - a + 1)))


def _concat(a: FP, b: FP, dst: FP, rows: Int32, ca: Int32, cb: Int32):
    var i = Int(global_idx.x)
    var w = Int(ca) + Int(cb)
    if i < Int(rows) * w:
        var r = i // w
        var c = i % w
        if c < Int(ca):
            dst.unsafe_store(i, a.unsafe_load(r * Int(ca) + c))
        else:
            dst.unsafe_store(i, b.unsafe_load(r * Int(cb) + c - Int(ca)))



comptime _GN_CHUNKS: Int = 256


def _group_partials(x: FP, part: FP, rows: Int32, cols: Int32, groups: Int32):
    """Block (group, chunk): float32 sum and sum of squares of one group over a row chunk."""
    var sh = stack_allocation[2 * _LN, Float32, address_space=AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var g = Int(block_idx.x) // _GN_CHUNKS
    var chunk = Int(block_idx.x) % _GN_CHUNKS
    var cpg = Int(cols) // Int(groups)
    var per = (Int(rows) + _GN_CHUNKS - 1) // _GN_CHUNKS
    var r0 = chunk * per
    var r1 = min(Int(rows), r0 + per)
    var count = max(0, r1 - r0) * cpg
    var s: Float32 = 0
    var q: Float32 = 0
    var e = t
    while e < count:
        var v = x.unsafe_load((r0 + e // cpg) * Int(cols) + g * cpg + e % cpg)
        s += v
        q += v * v
        e += _LN
    sh[unsafe_offset=t] = s
    sh[unsafe_offset=_LN + t] = q
    barrier()
    var w = _LN // 2
    while w > 0:
        if t < w:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + w]
            sh[unsafe_offset=_LN + t] = sh[unsafe_offset=_LN + t] + sh[unsafe_offset=_LN + t + w]
        barrier()
        w //= 2
    if t == 0:
        part.unsafe_store(2 * Int(block_idx.x), sh[unsafe_offset=0])
        part.unsafe_store(2 * Int(block_idx.x) + 1, sh[unsafe_offset=_LN])


def _group_stats(part: FP, stats: FP, rows: Int32, cols: Int32, groups: Int32, eps: Float32):
    """One thread per group: mean and 1/std from the chunk partials, combined in float64."""
    var g = Int(global_idx.x)
    if g >= Int(groups):
        return
    var s: Float64 = 0
    var q: Float64 = 0
    for c in range(_GN_CHUNKS):
        s += Float64(part.unsafe_load(2 * (g * _GN_CHUNKS + c)))
        q += Float64(part.unsafe_load(2 * (g * _GN_CHUNKS + c) + 1))
    var n = Float64(Int(rows) * (Int(cols) // Int(groups)))
    var mean = s / n
    var var_ = max(q / n - mean * mean, 0)
    stats.unsafe_store(2 * g, Float32(mean))
    stats.unsafe_store(2 * g + 1, Float32(1 / (var_ + Float64(eps)) ** 0.5))


def _group_apply(x: FP, o: FP, stats: FP, gain: FP, bias: FP, n: Int32, cols: Int32, groups: Int32, act: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        var c = i % Int(cols)
        var g = c // (Int(cols) // Int(groups))
        var y = (x.unsafe_load(i) - stats.unsafe_load(2 * g)) * stats.unsafe_load(2 * g + 1)
        o.unsafe_store(i, _act(half(y * gain.unsafe_load(c) + bias.unsafe_load(c)), act))


def _dense32(x: FP, w: FP, b: FP, y: FP, rows: Int32, ci: Int32, co: Int32):
    """float32 y = x @ w^T + b, one output element per thread."""
    var i = Int(global_idx.x)
    if i < Int(rows) * Int(co):
        var r = i // Int(co)
        var c = i % Int(co)
        var acc = b.unsafe_load(c)
        for k in range(Int(ci)):
            acc += x.unsafe_load(r * Int(ci) + k) * w.unsafe_load(c * Int(ci) + k)
        y.unsafe_store(i, acc)


def _segment_attention[DP: Int](
    qsrc: FP, kvsrc: FP, dst: FP, seg: IP,
    rows: Int32, heads: Int32, dim: Int32, q_stride: Int32, q_off: Int32,
    kv_stride: Int32, k_off: Int32, v_off: Int32, scale: Float32, row_blocks: Int32,
):
    """softmax(scale q k^T) v, one query row per thread, keys limited to [seg[2r], seg[2r+1]);
    output fp16-rounded, [rows, heads * dim]."""
    var Ks = stack_allocation[_KEYS * DP, Float32, address_space=AddressSpace.SHARED]()
    var Vs = stack_allocation[_KEYS * DP, Float32, address_space=AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var rb = blk % Int(row_blocks)
    var h = blk // Int(row_blocks)
    var dd = Int(dim)
    var first = rb * _ROWS
    var last = min(Int(rows), first + _ROWS) - 1
    var r = first + t
    var live = r < Int(rows)
    # Every row of a block shares the staged tiles, so stage the union of their segments.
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
        while e < _KEYS * DP:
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
            e += _ROWS
        barrier()
        if live:
            var a = max(mine_lo, s0)
            var b = min(mine_hi, s0 + _KEYS)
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
        s0 += _KEYS
    if live:
        var ob = (r * Int(heads) + h) * dd
        var inv = 1.0 / den if den > 0 else Float32(0)
        for d in range(dd):
            dst.unsafe_store(ob + d, half(acc[d] * inv))


comptime _BM: Int = 64  # dense product tile rows
comptime _BN: Int = 64  # dense product tile outputs
comptime _BK: Int = 32  # inputs staged per step
comptime _LDS: Int = _BK + 8  # padded shared row, in halves


def _dense_mma(x: HP, w: HP, y: FP, rows: Int32, ci: Int32, co: Int32, col_blocks: Int32):
    """float32 y = x @ w^T for fp16 x [rows, ci] and w [co, ci]: a 64 x 64 tile per block of
    four warps (32 x 32 each), staged through shared memory 32 inputs at a time. Every output
    accumulates the same m16n8k16 products in the same input order as `_sparse_product` with
    one tap, so the results are bit-identical; only the memory traffic changes."""
    var As = stack_allocation[_BM * _LDS, Float16, address_space=AddressSpace.SHARED]()
    var Bs = stack_allocation[_BN * _LDS, Float16, address_space=AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var lane = t % 32
    var warp = t // 32
    var group = lane // 4
    var pair = (lane % 4) * 2
    var r0 = (Int(block_idx.x) // Int(col_blocks)) * _BM
    var c0 = (Int(block_idx.x) % Int(col_blocks)) * _BN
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
                As[unsafe_offset=r * _LDS + k + j] = av[j]
                Bs[unsafe_offset=r * _LDS + k + j] = bv[j]
        barrier()
        comptime for kk in range(0, _BK, 16):
            if k0 + kk < Int(ci):
                var a = StaticTuple[SIMD[DType.float16, 8], 2](fill=0)
                comptime for mt in range(2):
                    comptime for j in range(8):
                        a[mt][j] = As[unsafe_offset=(wm + mt * 16 + group + 8 * ((j // 2) % 2)) * _LDS + kk + pair + j % 2 + 8 * (j // 4)]
                comptime for nt in range(4):
                    var b = SIMD[DType.float16, 4](0)
                    comptime for j in range(4):
                        b[j] = Bs[unsafe_offset=(wn + nt * 8 + group) * _LDS + kk + pair + j % 2 + 8 * (j // 2)]
                    comptime for mt in range(2):
                        var prev = acc[mt * 4 + nt]
                        mma(acc[mt * 4 + nt], a[mt], b, prev)
        barrier()
        k0 += _BK
    comptime for mt in range(2):
        comptime for nt in range(4):
            comptime for j in range(4):
                var r = r0 + wm + mt * 16 + group + 8 * (j // 2)
                var c = c0 + wn + nt * 8 + pair + j % 2
                if r < Int(rows) and c < Int(co):
                    y.unsafe_store(r * Int(co) + c, acc[mt * 4 + nt][j])


def _mma_attention[D: Int](
    qsrc: FP, kvsrc: FP, dst: FP,
    rows: Int32, keys: Int32, heads: Int32, q_stride: Int32, q_off: Int32,
    kv_stride: Int32, k_off: Int32, v_off: Int32, scale: Float32,
):
    """softmax(scale q k^T) v over all `keys` on fp16 tensor cores (m16n8k16, float32
    accumulation), one warp per 16 query rows of one head, 64 keys per step. Q, K and V
    hold fp16-rounded values, so their fp16 copies are exact; the probabilities enter the
    P.V product as an fp16 high part plus an fp16 remainder, which keeps it at about
    float32 precision. Output fp16-rounded, [rows, heads * D]."""
    comptime KC = D // 16
    comptime NT = D // 8
    var thread = Int(global_idx.x)
    var lane = thread % 32
    var group = lane // 4
    var pair = (lane % 4) * 2
    var h = thread // 32 % Int(heads)
    var row = (thread // 32 // Int(heads)) * 16
    if row >= Int(rows):
        return
    var qa = StaticTuple[SIMD[DType.float16, 8], KC](fill=0)
    comptime for inner in range(KC):
        comptime for j in range(8):
            var r = row + group + 8 * ((j // 2) % 2)
            if r < Int(rows):
                qa[inner][j] = Float16(
                    qsrc.unsafe_load(r * Int(q_stride) + Int(q_off) + h * D + inner * 16 + pair + j % 2 + 8 * (j // 4))
                )
    var sums = StaticTuple[SIMD[DType.float32, 4], NT](fill=0)
    var peak = SIMD[DType.float32, 2](-Float32.MAX)
    var mass = SIMD[DType.float32, 2](0)
    var first = 0
    while first < Int(keys):
        var prob = StaticTuple[SIMD[DType.float32, 4], 8](fill=0)
        var next_peak = peak
        comptime for col in range(8):
            var kr = first + col * 8 + group
            comptime for inner in range(KC):
                var kb = SIMD[DType.float16, 4](0)
                if kr < Int(keys):
                    comptime for j in range(4):
                        kb[j] = Float16(
                            kvsrc.unsafe_load(
                                kr * Int(kv_stride) + Int(k_off) + h * D + inner * 16 + pair + j % 2 + 8 * (j // 2)
                            )
                        )
                var prev = prob[col]
                mma(prob[col], qa[inner], kb, prev)
            comptime for j in range(4):
                var score = prob[col][j] * scale
                if first + col * 8 + pair + j % 2 >= Int(keys):
                    score = -Float32.MAX
                prob[col][j] = score
                next_peak[j // 2] = max(next_peak[j // 2], score)
        comptime for hf in range(2):
            var v = next_peak[hf]
            v = max(v, shuffle_xor(v, UInt32(1)))
            next_peak[hf] = max(v, shuffle_xor(v, UInt32(2)))
        var alpha = SIMD[DType.float32, 2](0)
        comptime for hf in range(2):
            alpha[hf] = exp(peak[hf] - next_peak[hf])
        peak = next_peak
        var local_mass = SIMD[DType.float32, 2](0)
        comptime for col in range(8):
            comptime for j in range(4):
                var p = exp(prob[col][j] - peak[j // 2])
                prob[col][j] = p
                local_mass[j // 2] += p
        comptime for hf in range(2):
            var v = local_mass[hf]
            v += shuffle_xor(v, UInt32(1))
            v += shuffle_xor(v, UInt32(2))
            mass[hf] = mass[hf] * alpha[hf] + v
        comptime for col in range(NT):
            var tile = SIMD[DType.float32, 4](0)
            comptime for inner in range(4):
                var hi = SIMD[DType.float16, 8](0)
                var lo = SIMD[DType.float16, 8](0)
                var vb = SIMD[DType.float16, 4](0)
                comptime for j in range(8):
                    var p = prob[inner * 2 + j // 4][j % 4]
                    hi[j] = Float16(p)
                    lo[j] = Float16(p - Float32(hi[j]))
                comptime for j in range(4):
                    var r = first + inner * 16 + pair + j % 2 + 8 * (j // 2)
                    if r < Int(keys):
                        vb[j] = Float16(kvsrc.unsafe_load(r * Int(kv_stride) + Int(v_off) + h * D + col * 8 + group))
                var prev = tile
                mma(tile, hi, vb, prev)
                prev = tile
                mma(tile, lo, vb, prev)
            comptime for j in range(4):
                sums[col][j] = sums[col][j] * alpha[j // 2] + tile[j]
        first += 64
    comptime for col in range(NT):
        comptime for j in range(4):
            var r = row + group + 8 * (j // 2)
            if r < Int(rows):
                dst.unsafe_store((r * Int(heads) + h) * D + col * 8 + pair + j % 2, half(sums[col][j] / mass[j // 2]))


# ---------------------------------------------------------------- host side


struct Rows(Movable):
    """A [rows, cols] float32 matrix in device memory."""

    var data: DeviceBuffer[DType.float32]
    var rows: Int
    var cols: Int

    def __init__(out self, var data: DeviceBuffer[DType.float32], rows: Int, cols: Int):
        self.data = data^
        self.rows = rows
        self.cols = cols

    def address(self) -> Int:
        return Int(self.data.unsafe_ptr())

    def count(self) -> Int:
        return self.rows * self.cols


struct TrellisGpu(Movable):
    """Resident fp16 weights, float32 vectors and index tables on one MAX device."""

    var ctx: DeviceContext
    var names: Dict[String, Int]
    var kernels: List[DeviceBuffer[DType.float16]]
    var kernel_bias: List[Int]
    var vectors: List[DeviceBuffer[DType.float32]]
    var vector_names: Dict[String, Int]
    var tables: List[DeviceBuffer[DType.int32]]
    var dummy: DeviceBuffer[DType.int32]
    var scratch: DeviceBuffer[DType.float16]
    var scratch_size: Int
    var keep: List[DeviceBuffer[DType.float32]]
    var tensor_core_attention: Bool  # `full_attention` on fp16 tensor cores (head size 80)
    var tiled_products: Bool  # dense products through `_dense_mma` (bit-identical, faster)

    def __init__(out self) raises:
        self.ctx = DeviceContext()
        self.names = Dict[String, Int]()
        self.kernels = List[DeviceBuffer[DType.float16]]()
        self.kernel_bias = List[Int]()
        self.vectors = List[DeviceBuffer[DType.float32]]()
        self.vector_names = Dict[String, Int]()
        self.tables = List[DeviceBuffer[DType.int32]]()
        self.dummy = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.scratch = self.ctx.enqueue_create_buffer[DType.float16](1)
        self.scratch_size = 1
        self.keep = List[DeviceBuffer[DType.float32]]()
        # Off by default: the tensor-core kernel is about 8x faster, but its fp16 roundings
        # differ from the float32 kernel's in a few output elements, and 25 guided steps
        # amplify that into a visibly different sample for the same seed.
        self.tensor_core_attention = False
        self.tiled_products = True

    def clear(mut self) raises:
        """Drop every resident weight, vector and table. Weights are cached by checkpoint key,
        and the TRELLIS models share key names, so clear between models."""
        self.ctx.synchronize()
        self.names = Dict[String, Int]()
        self.kernels = List[DeviceBuffer[DType.float16]]()
        self.kernel_bias = List[Int]()
        self.vectors = List[DeviceBuffer[DType.float32]]()
        self.vector_names = Dict[String, Int]()
        self.tables = List[DeviceBuffer[DType.int32]]()
        self.keep = List[DeviceBuffer[DType.float32]]()
        self.scratch = self.ctx.enqueue_create_buffer[DType.float16](1)
        self.scratch_size = 1

    def flush(mut self) raises:
        """Wait for queued kernels, then release the buffers `empty` handed out since the last flush.
        A `Rows` dying early never frees memory a queued kernel still reads."""
        self.ctx.synchronize()
        self.keep = List[DeviceBuffer[DType.float32]]()

    # -------------------------------------------------- transfers

    def empty(mut self, rows: Int, cols: Int) raises -> Rows:
        var buffer = self.ctx.enqueue_create_buffer[DType.float32](max(1, rows * cols))
        self.keep.append(buffer)
        return Rows(buffer^, rows, cols)

    def upload(mut self, x: Tensor) raises -> Rows:
        var rows = x.shape[0]
        var cols = x.numel() // max(1, rows)
        var out = self.empty(rows, cols)
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](max(1, x.numel()))
        _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), x.fptr(), 4 * x.numel())
        self.ctx.enqueue_copy(out.data, host)
        self.ctx.synchronize()
        _ = x.fptr()
        return out^

    def download(mut self, x: Rows) raises -> Tensor:
        var out = Tensor.zeros([x.rows, x.cols])
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](max(1, x.count()))
        self.ctx.enqueue_copy(host, x.data)
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](out.fptr(), Int(host.unsafe_ptr()), 4 * x.count())
        return out^

    def table(mut self, values: List[Int32]) raises -> Int:
        """Upload an int32 table (neighbours, segments, gather indices) and return its handle."""
        var n = max(1, len(values))
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.int32](n)
        if len(values):
            _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), Int(values.unsafe_ptr()), 4 * len(values))
        var buffer = self.ctx.enqueue_create_buffer[DType.int32](n)
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        self.tables.append(buffer^)
        return len(self.tables) - 1

    def release_tables(mut self, mark: Int) raises:
        """Free the tables made after the first `mark` (their handles become invalid)."""
        self.ctx.synchronize()
        while len(self.tables) > mark:
            _ = self.tables.pop()

    def _tp(self, handle: Int) -> IP:
        return IP(unsafe_from_address=Int(self.tables[handle].unsafe_ptr()))

    def vector(mut self, weights: SafeTensorWeights, key: String, shape: List[Int]) raises -> Int:
        """A float32 checkpoint tensor resident on the device."""
        var id = self.vector_names.get(key, -1)
        if id >= 0:
            return id
        var t = weights.tensor(key, shape.copy())
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](t.numel())
        _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), t.fptr(), 4 * t.numel())
        _ = t.fptr()  # ASAP destruction would free `t` before memcpy reads it
        var buffer = self.ctx.enqueue_create_buffer[DType.float32](t.numel())
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        id = len(self.vectors)
        self.vectors.append(buffer^)
        self.vector_names[key] = id
        return id

    def vector_from(mut self, t: Tensor) raises -> Int:
        """A float32 host tensor made resident as a vector."""
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](max(1, t.numel()))
        _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), t.fptr(), 4 * t.numel())
        var buffer = self.ctx.enqueue_create_buffer[DType.float32](max(1, t.numel()))
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        self.vectors.append(buffer^)
        return len(self.vectors) - 1

    def _vp(self, id: Int) -> FP:
        return _fp(Int(self.vectors[id].unsafe_ptr()))

    # -------------------------------------------------- products

    def _kernel(
        mut self, weights: SafeTensorWeights, key: String, co: Int, taps: Int, ci: Int, pointwise: Bool
    ) raises -> Int:
        var id = self.names.get(key, -1)
        if id >= 0:
            return id
        var shape: List[Int] = [co, ci]
        if taps == 27:
            shape = [co, 3, 3, 3, ci]
        elif pointwise:
            shape = [co, 1, 1, 1, ci]
        var offset, dtype = weights.storage(key + ".weight", shape)
        var n = co * taps * ci
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float16](n)
        if dtype == "F16":
            _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), weights.address() + offset, 2 * n)
        else:
            var w = weights.tensor(key + ".weight", shape^)
            for i in range(n):
                host[i] = Float16(w.f[i])
        var buffer = self.ctx.enqueue_create_buffer[DType.float16](n)
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        var bias = weights.tensor(key + ".bias", [co])
        for i in range(co):
            bias.f[i] = half(bias.f[i])
        var hb = self.ctx.enqueue_create_host_buffer[DType.float32](co)
        _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), bias.fptr(), 4 * co)
        _ = bias.fptr()  # keep `bias` alive through the memcpy
        var db = self.ctx.enqueue_create_buffer[DType.float32](co)
        self.ctx.enqueue_copy(db, hb)
        self.ctx.synchronize()
        self.vectors.append(db^)
        id = len(self.kernels)
        self.kernels.append(buffer^)
        self.kernel_bias.append(len(self.vectors) - 1)
        self.names[key] = id
        return id

    def _product(
        mut self,
        weights: SafeTensorWeights,
        x: Rows,
        key: String,
        co: Int,
        taps: Int,
        map: Int,
        pointwise: Bool,
        out_rows: Int = -1,
    ) raises -> Rows:
        var rows = x.rows
        var ci = x.cols
        if co % 8 != 0 or ci % 16 != 0:
            raise Error("TRELLIS GPU product needs outputs % 8 == 0 and inputs % 16 == 0: " + key)
        var outs = rows if out_rows < 0 else out_rows
        if outs != rows and taps != 27:
            raise Error("Only a convolution's neighbour table can change the row count")
        var id = self._kernel(weights, key, co, taps, ci, pointwise)
        if rows * ci > self.scratch_size:
            self.ctx.synchronize()
            self.scratch_size = rows * ci
            self.scratch = self.ctx.enqueue_create_buffer[DType.float16](self.scratch_size)
        var n = rows * ci
        var sp = HP(unsafe_from_address=Int(self.scratch.unsafe_ptr()))
        self.ctx.enqueue_function[_to_half](_fp(x.address()), sp, Int32(n), grid_dim=(n + _EW - 1) // _EW, block_dim=_EW)
        var y = self.empty(outs, co)
        if taps == 1 and self.tiled_products:
            var col_blocks = (co + _BN - 1) // _BN
            self.ctx.enqueue_function[_dense_mma](
                sp,
                HP(unsafe_from_address=Int(self.kernels[id].unsafe_ptr())),
                _fp(y.address()),
                Int32(outs),
                Int32(ci),
                Int32(co),
                Int32(col_blocks),
                grid_dim=((outs + _BM - 1) // _BM) * col_blocks,
                block_dim=128,
            )
        else:
            var warps = ((outs + 15) // 16) * (co // 8)
            var address = Int(self.dummy.unsafe_ptr())
            if taps == 27:
                address = Int(self.tables[map].unsafe_ptr())
            self.ctx.enqueue_function[_sparse_product](
                sp,
                HP(unsafe_from_address=Int(self.kernels[id].unsafe_ptr())),
                IP(unsafe_from_address=address),
                _fp(y.address()),
                Int32(outs),
                Int32(ci),
                Int32(co),
                Int32(taps),
                grid_dim=(warps + 3) // 4,
                block_dim=128,
            )
        var m = outs * co
        self.ctx.enqueue_function[_bias_half](
            _fp(y.address()), self._vp(self.kernel_bias[id]), Int32(m), Int32(co),
            grid_dim=(m + _EW - 1) // _EW, block_dim=_EW,
        )
        return y^

    def linear(
        mut self, weights: SafeTensorWeights, x: Rows, key: String, co: Int, pointwise: Bool = False
    ) raises -> Rows:
        """fp16 `x @ W^T + b` for a [co, ci] weight, or a [co,1,1,1,ci] one when `pointwise`."""
        return self._product(weights, x, key, co, 1, -1, pointwise)

    def conv(
        mut self, weights: SafeTensorWeights, x: Rows, key: String, co: Int, map: Int, out_rows: Int = -1
    ) raises -> Rows:
        """fp16 3x3x3 submanifold convolution over the neighbour table `map` ([out_rows, 27]
        rows of `x`, -1 when empty; `out_rows` defaults to the rows of `x`)."""
        return self._product(weights, x, key, co, 27, map, False, out_rows)

    # -------------------------------------------------- element-wise

    def norm(
        mut self,
        x: Rows,
        eps: Float32,
        gain: Int = -1,
        bias: Int = -1,
        mod: Int = 0,
        shift: Int = -1,
        scale: Int = -1,
        act: Int = ACT_NONE,
    ) raises -> Rows:
        """LayerNorm rows; `gain`/`bias` are vector ids, `mod` the address of a modulation row."""
        var out = self.empty(x.rows, x.cols)
        var g = self._vp(gain) if gain >= 0 else _fp(x.address())
        var b = self._vp(bias) if bias >= 0 else _fp(x.address())
        var m = _fp(mod) if mod != 0 else _fp(x.address())
        self.ctx.enqueue_function[_norm](
            _fp(x.address()), _fp(out.address()), g, b, Int32(x.cols), eps, Int32(1 if gain >= 0 else 0),
            m, Int32(shift), Int32(scale), Int32(act),
            grid_dim=x.rows, block_dim=_LN,
        )
        return out^

    def activate(mut self, mut x: Rows, act: Int) raises:
        var n = x.count()
        self.ctx.enqueue_function[_unary](_fp(x.address()), Int32(n), Int32(act), grid_dim=(n + _EW - 1) // _EW, block_dim=_EW)

    def add(mut self, mut x: Rows, h: Rows, mod: Int = 0, gate: Int = -1) raises:
        """x = half(x + h), or half(x + half(h * mod[gate])) with a modulation row."""
        var n = x.count()
        var m = _fp(mod) if mod != 0 else _fp(x.address())
        self.ctx.enqueue_function[_gate](
            _fp(x.address()), _fp(h.address()), m, Int32(n), Int32(x.cols), Int32(gate),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )

    def rms_heads(mut self, mut x: Rows, offset: Int, gamma: Int, heads: Int, dim: Int) raises:
        var n = x.rows * heads
        self.ctx.enqueue_function[_rms_heads](
            _fp(x.address()), self._vp(gamma), Int32(x.rows), Int32(x.cols), Int32(offset), Int32(heads), Int32(dim),
            grid_dim=(n + 127) // 128, block_dim=128,
        )

    def gather(mut self, x: Rows, idx: Int, rows: Int) raises -> Rows:
        var out = self.empty(rows, x.cols)
        var n = rows * x.cols
        self.ctx.enqueue_function[_gather](
            _fp(x.address()), self._tp(idx), _fp(out.address()), Int32(rows), Int32(x.cols),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        return out^

    def mean_children(mut self, x: Rows, first: Int, child: Int, rows: Int) raises -> Rows:
        var out = self.empty(rows, x.cols)
        var n = rows * x.cols
        self.ctx.enqueue_function[_mean_children](
            _fp(x.address()), self._tp(first), self._tp(child), _fp(out.address()), Int32(rows), Int32(x.cols),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        return out^

    def concat(mut self, a: Rows, b: Rows) raises -> Rows:
        var out = self.empty(a.rows, a.cols + b.cols)
        var n = out.count()
        self.ctx.enqueue_function[_g3d_concat_cols_kernel](
            _fp(a.address()), _fp(b.address()), _fp(out.address()), Int32(a.rows), Int32(a.cols), Int32(b.cols),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        return out^

    def group_norm(
        mut self, x: Rows, groups: Int, eps: Float32, gain: Int, bias: Int, act: Int = ACT_NONE
    ) raises -> Rows:
        """GroupNorm over all rows (float32 statistics, fp16 output) and an optional activation."""
        if x.cols % groups != 0:
            raise Error("GroupNorm channels must divide into groups")
        var part = self.empty(groups * _GN_CHUNKS, 2)
        var stats = self.empty(groups, 2)
        self.ctx.enqueue_function[_group_partials](
            _fp(x.address()), _fp(part.address()), Int32(x.rows), Int32(x.cols), Int32(groups),
            grid_dim=groups * _GN_CHUNKS, block_dim=_LN,
        )
        self.ctx.enqueue_function[_group_stats](
            _fp(part.address()), _fp(stats.address()), Int32(x.rows), Int32(x.cols), Int32(groups), eps,
            grid_dim=1, block_dim=max(32, groups),
        )
        var out = self.empty(x.rows, x.cols)
        var n = x.count()
        self.ctx.enqueue_function[_group_apply](
            _fp(x.address()), _fp(out.address()), _fp(stats.address()), self._vp(gain), self._vp(bias),
            Int32(n), Int32(x.cols), Int32(groups), Int32(act),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        _ = part.count() + stats.count()
        return out^

    def dense32(mut self, x: Rows, weight: Int, bias: Int, co: Int) raises -> Rows:
        """float32 linear on resident vectors `weight` [co, x.cols] and `bias` [co], delegating
        large GEMMs to `Gen3dGpuRuntime`'s shared Tensor-Core `launch_tc_matmul_dev[True]`."""
        var out = self.empty(x.rows, co)
        if x.rows >= 16 and x.cols >= 16 and co >= 16:
            launch_tc_matmul_dev[True](
                self.ctx,
                _fp(x.address()),
                self._vp(weight),
                _fp(out.address()),
                self._vp(bias),
                True,
                x.rows,
                x.cols,
                co,
                TC_ACT_NONE,
            )
            return out^
        var n = x.rows * co
        self.ctx.enqueue_function[_dense32](
            _fp(x.address()), self._vp(weight), self._vp(bias), _fp(out.address()),
            Int32(x.rows), Int32(x.cols), Int32(co),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        return out^

    def shared_cross_attention(
        mut self, q: Rows, kv: Rows, heads: Int, dim: Int
    ) raises -> Rows:
        """Delegate unsegmented multi-head cross-attention to `Gen3dGpuRuntime`'s shared kernel."""
        var out = self.empty(q.rows, heads * dim)
        var total = q.rows * heads
        var scale = Float32(1.0) / sqrt(Float32(max(1, dim)))
        self.ctx.enqueue_function[_g3d_cross_attn_kernel](
            _fp(q.address()),
            _fp(kv.address()),
            _fp(out.address()),
            Int32(q.rows),
            Int32(kv.rows),
            Int32(heads * dim),
            Int32(heads),
            Int32(dim),
            scale,
            grid_dim=(total + 127) // 128,
            block_dim=128,
        )
        return out^

    def attention(
        mut self,
        q: Rows,
        q_off: Int,
        kv: Rows,
        k_off: Int,
        v_off: Int,
        heads: Int,
        dim: Int,
        segments: Int,
    ) raises -> Rows:
        """Multi-head attention. Each row of `q` holds a query at column `q_off`; rows of `kv` hold
        keys and values at `k_off` and `v_off`. `segments` is a table of [start, end) key ranges,
        one per query row."""
        if dim > 128:
            raise Error("Head size over 128")
        var out = self.empty(q.rows, heads * dim)
        var row_blocks = (q.rows + _ROWS - 1) // _ROWS
        var scale = Float32(1) / sqrt(Float32(dim))
        if dim <= 64:
            self.ctx.enqueue_function[_segment_attention[64]](
                _fp(q.address()), _fp(kv.address()), _fp(out.address()), self._tp(segments),
                Int32(q.rows), Int32(heads), Int32(dim), Int32(q.cols), Int32(q_off),
                Int32(kv.cols), Int32(k_off), Int32(v_off), scale, Int32(row_blocks),
                grid_dim=row_blocks * heads, block_dim=_ROWS,
            )
        else:
            self.ctx.enqueue_function[_segment_attention[128]](
                _fp(q.address()), _fp(kv.address()), _fp(out.address()), self._tp(segments),
                Int32(q.rows), Int32(heads), Int32(dim), Int32(q.cols), Int32(q_off),
                Int32(kv.cols), Int32(k_off), Int32(v_off), scale, Int32(row_blocks),
                grid_dim=row_blocks * heads, block_dim=_ROWS,
            )
        return out^

    def full_attention(
        mut self, q: Rows, q_off: Int, kv: Rows, k_off: Int, v_off: Int, heads: Int, dim: Int
    ) raises -> Rows:
        """`attention` with every query row seeing all rows of `kv`. Head size 80 runs on fp16
        tensor cores (`_mma_attention`) unless `tensor_core_attention` is off; other sizes use
        the float32 segment kernel."""
        if dim != 80 or not self.tensor_core_attention:
            var seg = self.full_segments(q.rows, kv.rows)
            var out = self.attention(q, q_off, kv, k_off, v_off, heads, dim, seg)
            self.flush()
            self.release_tables(seg)
            return out^
        var out = self.empty(q.rows, heads * dim)
        var warps = ((q.rows + 15) // 16) * heads
        self.ctx.enqueue_function[_mma_attention[80]](
            _fp(q.address()), _fp(kv.address()), _fp(out.address()),
            Int32(q.rows), Int32(kv.rows), Int32(heads), Int32(q.cols), Int32(q_off),
            Int32(kv.cols), Int32(k_off), Int32(v_off), Float32(1) / sqrt(Float32(dim)),
            grid_dim=(warps + 3) // 4, block_dim=128,
        )
        return out^

    def full_segments(mut self, rows: Int, keys: Int) raises -> Int:
        var seg = List[Int32](capacity=2 * rows)
        for _ in range(rows):
            seg.append(0)
            seg.append(Int32(keys))
        return self.table(seg)
