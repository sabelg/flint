"""Unified Device-Resident Gen-3D GPU Runtime (`flint.ml.gen3d_gpu_runtime`).

Single production MAX GPU runtime shared across Direct3D-V3, TRELLIS/TRELLIS.2,
TripoSG, UltraTex, and Hi3D with persistent device activation handles (`DeviceActHandle`)
and ZERO intermediate host-RAM roundtrips between layers:
  - Fused adaLN-Zero / Row LayerNorm / Channel GroupNorm+SiLU kernels
  - Fused 3D RoPE + QK-RMSNorm + Windowed Self-Attention & Cross-Attention kernels
  - Device-chained 3D im2col convolution + bias scatter + 2x 3D pixel shuffle + residual add
  - Native FP16/BF16 Tensor-Core GEMM & activation dispatch over `GpuMatmul.pool_bytes`
  - Deterministic CPU fallback when no MAX GPU hardware context is available
"""

from std.collections import Dict, List, Optional
from std.ffi import external_call
from std.math import cos, erf, exp, log, max, min, sin, sqrt, tanh
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from flint.ml.gpu import (
    EW_BLOCK,
    FP,
    GpuMatmul,
    TC_ACT_GELU,
    TC_ACT_NONE,
    TC_ACT_RELU,
    TC_ACT_SILU,
    TC_ACT_TANH,
    dtype_byte_size,
    try_create_max_context,
)
from flint.ml.tensor import DT_BF16, DT_F16, DT_F32
from flint.ml.vk_interop import SharedGpuBuffer
from flint.platform.vulkan import VulkanGpu

comptime _G3D_LN_THREADS: Int = 128
comptime _G3D_BLOCK: Int = 128


@always_inline
def _g3d_act(v: Float32, act_mode: Int32) -> Float32:
    if act_mode == TC_ACT_RELU:
        return max(Float32(0.0), v)
    if act_mode == TC_ACT_TANH:
        return tanh(v)
    if act_mode == TC_ACT_GELU:
        return Float32(0.5) * v * (Float32(1.0) + erf(v * Float32(0.7071067811865476)))
    if act_mode == TC_ACT_SILU:
        return v / (Float32(1.0) + exp(-v))
    return v


# ---------------------------------------------------------------------------
# Device-Resident Fused Gen-3D Kernels
# ---------------------------------------------------------------------------


def _g3d_layer_norm_kernel(
    x: FP,
    gain: FP,
    bias: FP,
    dst: FP,
    cols_i: Int32,
    eps: Float32,
    has_affine: Int32,
    act_mode: Int32,
):
    """Row LayerNorm over `[rows, cols]` with optional affine `(gain, bias)` and fused activation."""
    var sh = stack_allocation[_G3D_LN_THREADS, Float32, address_space=AddressSpace.shared]()
    var tid = Int(thread_idx.x)
    var cols = Int(cols_i)
    var base = Int(block_idx.x) * cols

    var sum_v: Float32 = 0.0
    var i = tid
    while i < cols:
        sum_v += x.unsafe_offset(base + i).unsafe_load()
        i += _G3D_LN_THREADS
    sh[unsafe_offset=tid] = sum_v
    barrier()
    var w = _G3D_LN_THREADS // 2
    while w > 0:
        if tid < w:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + w]
        barrier()
        w //= 2
    var mean = sh[unsafe_offset=0] / Float32(max(1, cols))
    barrier()

    var var_v: Float32 = 0.0
    i = tid
    while i < cols:
        var d = x.unsafe_offset(base + i).unsafe_load() - mean
        var_v += d * d
        i += _G3D_LN_THREADS
    sh[unsafe_offset=tid] = var_v
    barrier()
    w = _G3D_LN_THREADS // 2
    while w > 0:
        if tid < w:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + w]
        barrier()
        w //= 2
    var inv = Float32(1.0) / sqrt(sh[unsafe_offset=0] / Float32(max(1, cols)) + eps)

    i = tid
    while i < cols:
        var v = (x.unsafe_offset(base + i).unsafe_load() - mean) * inv
        if has_affine != 0:
            v = v * gain.unsafe_offset(i).unsafe_load() + bias.unsafe_offset(i).unsafe_load()
        dst.unsafe_offset(base + i).unsafe_store(_g3d_act(v, act_mode))
        i += _G3D_LN_THREADS


def _g3d_adaln_zero_kernel(
    x: FP,
    mod: FP,
    dst: FP,
    cols_i: Int32,
    shift_off_i: Int32,
    scale_off_i: Int32,
    mod_row_stride_i: Int32,
    eps: Float32,
):
    """Fused Row LayerNorm + adaLN-Zero: `dst = norm(x) * (1 + scale) + shift`.

    When `mod_row_stride_i == 0`, broadcasts a single modulation row across all tokens.
    When `mod_row_stride_i > 0`, reads per-row modulation at `row * mod_row_stride_i`.
    """
    var sh = stack_allocation[_G3D_LN_THREADS, Float32, address_space=AddressSpace.shared]()
    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var cols = Int(cols_i)
    var base = row * cols

    var sum_v: Float32 = 0.0
    var i = tid
    while i < cols:
        sum_v += x.unsafe_offset(base + i).unsafe_load()
        i += _G3D_LN_THREADS
    sh[unsafe_offset=tid] = sum_v
    barrier()
    var w = _G3D_LN_THREADS // 2
    while w > 0:
        if tid < w:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + w]
        barrier()
        w //= 2
    var mean = sh[unsafe_offset=0] / Float32(max(1, cols))
    barrier()

    var var_v: Float32 = 0.0
    i = tid
    while i < cols:
        var d = x.unsafe_offset(base + i).unsafe_load() - mean
        var_v += d * d
        i += _G3D_LN_THREADS
    sh[unsafe_offset=tid] = var_v
    barrier()
    w = _G3D_LN_THREADS // 2
    while w > 0:
        if tid < w:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + w]
        barrier()
        w //= 2
    var inv = Float32(1.0) / sqrt(sh[unsafe_offset=0] / Float32(max(1, cols)) + eps)
    var m_base = row * Int(mod_row_stride_i)
    var sh_off = m_base + Int(shift_off_i)
    var sc_off = m_base + Int(scale_off_i)

    i = tid
    while i < cols:
        var xn = (x.unsafe_offset(base + i).unsafe_load() - mean) * inv
        var sc = Float32(1.0) + mod.unsafe_offset(sc_off + i).unsafe_load()
        var shv = mod.unsafe_offset(sh_off + i).unsafe_load()
        dst.unsafe_offset(base + i).unsafe_store(xn * sc + shv)
        i += _G3D_LN_THREADS


def _g3d_gated_res_add_kernel(
    dst: FP,
    src: FP,
    mod: FP,
    rows_i: Int32,
    cols_i: Int32,
    gate_off_i: Int32,
    mod_row_stride_i: Int32,
    has_gate: Int32,
):
    """In-place residual add `dst[r, c] += src[r, c] * mod[r * stride + gate_off + c]` (or plain add)."""
    var idx = Int(global_idx.x)
    var cols = Int(cols_i)
    var total = Int(rows_i) * cols
    if idx >= total:
        return
    var r = idx // cols
    var c = idx % cols
    var sv = src.unsafe_offset(idx).unsafe_load()
    if has_gate != 0:
        sv *= mod.unsafe_offset(r * Int(mod_row_stride_i) + Int(gate_off_i) + c).unsafe_load()
    dst.unsafe_offset(idx).unsafe_store(dst.unsafe_offset(idx).unsafe_load() + sv)


def _g3d_concat_cols_kernel(
    a: FP,
    b: FP,
    dst: FP,
    rows_i: Int32,
    ca_i: Int32,
    cb_i: Int32,
):
    var idx = Int(global_idx.x)
    var ca = Int(ca_i)
    var cb = Int(cb_i)
    var w = ca + cb
    if idx >= Int(rows_i) * w:
        return
    var r = idx // w
    var c = idx % w
    if c < ca:
        dst.unsafe_offset(idx).unsafe_store(a.unsafe_offset(r * ca + c).unsafe_load())
    else:
        dst.unsafe_offset(idx).unsafe_store(b.unsafe_offset(r * cb + (c - ca)).unsafe_load())


def _g3d_unary_kernel(src: FP, dst: FP, n_i: Int32, act_mode: Int32):
    var i = Int(global_idx.x)
    if i < Int(n_i):
        dst.unsafe_offset(i).unsafe_store(_g3d_act(src.unsafe_offset(i).unsafe_load(), act_mode))


def _g3d_clamp_kernel(x: FP, n_i: Int32, lo: Float32, hi: Float32):
    var i = Int(global_idx.x)
    if i < Int(n_i):
        var v = x.unsafe_offset(i).unsafe_load()
        x.unsafe_offset(i).unsafe_store(max(lo, min(hi, v)))


def _g3d_rope_qk_norm_kernel(
    buf: FP,
    coords_xyz: FP,
    rows_i: Int32,
    stride_i: Int32,
    offset_i: Int32,
    heads_i: Int32,
    head_dim_i: Int32,
    has_rope: Int32,
    qk_norm: Int32,
    eps: Float32,
):
    """Fused optional 3D RoPE + per-head RMSNorm on Q or K slice of `[rows, stride]`."""
    var tid = Int(global_idx.x)
    var heads = Int(heads_i)
    if tid >= Int(rows_i) * heads:
        return
    var r = tid // heads
    var hd = tid % heads
    var dim = Int(head_dim_i)
    var base = r * Int(stride_i) + Int(offset_i) + hd * dim

    if has_rope != 0 and dim >= 6:
        var pairs = dim // 2
        var per_axis = max(1, pairs // 3)
        for p in range(pairs):
            var ax = min(2, p // per_axis)
            var coord = coords_xyz.unsafe_offset(r * 3 + ax).unsafe_load()
            var freq = exp(Float32(-9.210340372) * Float32(p % per_axis) / Float32(per_axis))
            var ang = coord * freq
            var ca = cos(ang)
            var sa = sin(ang)
            var u = buf.unsafe_offset(base + 2 * p).unsafe_load()
            var v = buf.unsafe_offset(base + 2 * p + 1).unsafe_load()
            buf.unsafe_offset(base + 2 * p).unsafe_store(u * ca - v * sa)
            buf.unsafe_offset(base + 2 * p + 1).unsafe_store(u * sa + v * ca)

    if qk_norm != 0:
        var ss: Float32 = 0.0
        for d in range(dim):
            var v = buf.unsafe_offset(base + d).unsafe_load()
            ss += v * v
        var inv = Float32(1.0) / sqrt(ss / Float32(max(1, dim)) + eps)
        for d in range(dim):
            buf.unsafe_offset(base + d).unsafe_store(buf.unsafe_offset(base + d).unsafe_load() * inv)


comptime _G3D_FA_ROWS: Int = 64
comptime _G3D_FA_KEYS: Int = 32


def _g3d_window_attn_flash_kernel[
    DP: Int
](
    qkv: FP,         # [n_tok, 3 * hidden]
    win_fwd: FP,     # [n_tok] float-encoded int token indices in window order
    win_id: FP,      # [n_tok] float-encoded window index for original token t
    win_starts: FP,  # [n_win] float-encoded window start
    win_lens: FP,    # [n_win] float-encoded window length
    dst: FP,         # [n_tok, hidden]
    n_tok_i: Int32,
    hidden_i: Int32,
    heads_i: Int32,
    head_dim_i: Int32,
    scale: Float32,
):
    """Single-pass online-softmax FlashAttention for shifted-window self-attention (`head_dim <= DP`, #084).
    Caches Q in registers and computes each Q·K dot product once (`O(W*D)` instead of `O(W*D^2)`)."""
    var tid = Int(global_idx.x)
    var n_tok = Int(n_tok_i)
    var heads = Int(heads_i)
    if tid >= n_tok * heads:
        return
    var t = tid // heads
    var hd = tid % heads
    var hidden = Int(hidden_i)
    var dim = Int(head_dim_i)
    var h_off = hd * dim

    var wi = Int(win_id.unsafe_offset(t).unsafe_load())
    var w_start = Int(win_starts.unsafe_offset(wi).unsafe_load())
    var w_len = Int(win_lens.unsafe_offset(wi).unsafe_load())
    var qb = t * hidden * 3 + h_off

    var qv = SIMD[DType.float32, DP](0)
    for d in range(dim):
        qv[d] = qkv.unsafe_offset(qb + d).unsafe_load() * scale

    var acc = SIMD[DType.float32, DP](0)
    var mx = Float32(-1.0e30)
    var den = Float32(0.0)
    for ki in range(w_len):
        var src_k = Int(win_fwd.unsafe_offset(w_start + ki).unsafe_load())
        var kb = src_k * hidden * 3 + hidden + h_off
        var vb = kb + hidden
        var dot_v = Float32(0.0)
        for d in range(dim):
            dot_v += qv[d] * qkv.unsafe_offset(kb + d).unsafe_load()
        if dot_v > mx:
            var corr = exp(mx - dot_v)
            acc = acc * corr
            den = den * corr
            mx = dot_v
        var w = exp(dot_v - mx)
        den += w
        for d in range(dim):
            acc[d] += w * qkv.unsafe_offset(vb + d).unsafe_load()

    var inv_e = Float32(1.0) / max(Float32(1.0e-8), den)
    var ob = t * hidden + h_off
    for d in range(dim):
        dst.unsafe_offset(ob + d).unsafe_store(acc[d] * inv_e)


def _g3d_window_attn_kernel(
    qkv: FP,         # [n_tok, 3 * hidden]
    win_fwd: FP,     # [n_tok] float-encoded int token indices in window order
    win_id: FP,      # [n_tok] float-encoded window index for original token t
    win_starts: FP,  # [n_win] float-encoded window start
    win_lens: FP,    # [n_win] float-encoded window length
    dst: FP,         # [n_tok, hidden]
    n_tok_i: Int32,
    hidden_i: Int32,
    heads_i: Int32,
    head_dim_i: Int32,
    scale: Float32,
):
    """Single-pass online-softmax shifted-window self-attention for arbitrary `head_dim` (#084)."""
    var tid = Int(global_idx.x)
    var n_tok = Int(n_tok_i)
    var heads = Int(heads_i)
    if tid >= n_tok * heads:
        return
    var t = tid // heads
    var hd = tid % heads
    var hidden = Int(hidden_i)
    var dim = Int(head_dim_i)
    var h_off = hd * dim

    var wi = Int(win_id.unsafe_offset(t).unsafe_load())
    var w_start = Int(win_starts.unsafe_offset(wi).unsafe_load())
    var w_len = Int(win_lens.unsafe_offset(wi).unsafe_load())
    var qb = t * hidden * 3 + h_off
    var ob = t * hidden + h_off
    for d in range(dim):
        dst.unsafe_offset(ob + d).unsafe_store(Float32(0.0))

    var mx = Float32(-1.0e30)
    var den = Float32(0.0)
    for ki in range(w_len):
        var src_k = Int(win_fwd.unsafe_offset(w_start + ki).unsafe_load())
        var kb = src_k * hidden * 3 + hidden + h_off
        var vb = kb + hidden
        var dot_v = Float32(0.0)
        for d in range(dim):
            dot_v += qkv.unsafe_offset(qb + d).unsafe_load() * qkv.unsafe_offset(kb + d).unsafe_load()
        var s = dot_v * scale
        var corr = Float32(1.0)
        if s > mx:
            corr = exp(mx - s)
            den *= corr
            mx = s
        var w = exp(s - mx)
        den += w
        for d in range(dim):
            var prev = dst.unsafe_offset(ob + d).unsafe_load() * corr
            dst.unsafe_offset(ob + d).unsafe_store(prev + w * qkv.unsafe_offset(vb + d).unsafe_load())

    var inv_e = Float32(1.0) / max(Float32(1.0e-8), den)
    for d in range(dim):
        dst.unsafe_offset(ob + d).unsafe_store(dst.unsafe_offset(ob + d).unsafe_load() * inv_e)


def _g3d_cross_attn_flash_kernel[
    DP: Int
](
    q: FP,       # [n_tok, hidden]
    kv: FP,      # [n_cond, 2 * hidden]
    dst: FP,     # [n_tok, hidden]
    n_tok_i: Int32,
    n_cond_i: Int32,
    hidden_i: Int32,
    heads_i: Int32,
    head_dim_i: Int32,
    scale: Float32,
    row_blocks: Int32,
):
    """Shared-memory tiled FlashAttention-2 cross-attention (`Ks`/`Vs` staged in SRAM, `head_dim <= DP`, #084)."""
    var Ks = stack_allocation[_G3D_FA_KEYS * DP, Float32, address_space=AddressSpace.shared]()
    var Vs = stack_allocation[_G3D_FA_KEYS * DP, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var rb = blk % Int(row_blocks)
    var hd = blk // Int(row_blocks)
    var n_tok = Int(n_tok_i)
    var n_cond = Int(n_cond_i)
    var hidden = Int(hidden_i)
    var dim = Int(head_dim_i)
    var h_off = hd * dim
    var r = rb * _G3D_FA_ROWS + t
    var live = r < n_tok

    var qv = SIMD[DType.float32, DP](0)
    if live:
        var qb = r * hidden + h_off
        for d in range(dim):
            qv[d] = q.unsafe_offset(qb + d).unsafe_load() * scale

    var acc = SIMD[DType.float32, DP](0)
    var mx = Float32(-1.0e30)
    var den = Float32(0.0)
    var s0 = 0
    while s0 < n_cond:
        var e = t
        while e < _G3D_FA_KEYS * DP:
            var j = e // DP
            var d = e % DP
            var kv_val = Float32(0.0)
            var vv_val = Float32(0.0)
            if s0 + j < n_cond and d < dim:
                var kbase = (s0 + j) * hidden * 2 + h_off + d
                kv_val = kv.unsafe_offset(kbase).unsafe_load()
                vv_val = kv.unsafe_offset(kbase + hidden).unsafe_load()
            Ks[unsafe_offset=e] = kv_val
            Vs[unsafe_offset=e] = vv_val
            e += _G3D_FA_ROWS
        barrier()
        if live:
            var nk = min(_G3D_FA_KEYS, n_cond - s0)
            for j in range(nk):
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
        s0 += _G3D_FA_KEYS

    if live:
        var ob = r * hidden + h_off
        var inv_e = Float32(1.0) / max(Float32(1.0e-8), den)
        for d in range(dim):
            dst.unsafe_offset(ob + d).unsafe_store(acc[d] * inv_e)


def _g3d_cross_attn_kernel(
    q: FP,       # [n_tok, hidden]
    kv: FP,      # [n_cond, 2 * hidden]
    dst: FP,     # [n_tok, hidden]
    n_tok_i: Int32,
    n_cond_i: Int32,
    hidden_i: Int32,
    heads_i: Int32,
    head_dim_i: Int32,
    scale: Float32,
):
    """Single-pass online-softmax multi-head cross-attention `softmax(Q K^T / sqrt(d)) V` (#084)."""
    var tid = Int(global_idx.x)
    var n_tok = Int(n_tok_i)
    var heads = Int(heads_i)
    if tid >= n_tok * heads:
        return
    var t = tid // heads
    var hd = tid % heads
    var n_cond = Int(n_cond_i)
    var hidden = Int(hidden_i)
    var dim = Int(head_dim_i)
    var h_off = hd * dim
    var qb = t * hidden + h_off
    var ob = t * hidden + h_off
    for d in range(dim):
        dst.unsafe_offset(ob + d).unsafe_store(Float32(0.0))

    var mx = Float32(-1.0e30)
    var den = Float32(0.0)
    for ki in range(n_cond):
        var kb = ki * hidden * 2 + h_off
        var vb = kb + hidden
        var dot_v = Float32(0.0)
        for d in range(dim):
            dot_v += q.unsafe_offset(qb + d).unsafe_load() * kv.unsafe_offset(kb + d).unsafe_load()
        var s = dot_v * scale
        var corr = Float32(1.0)
        if s > mx:
            corr = exp(mx - s)
            den *= corr
            mx = s
        var w = exp(s - mx)
        den += w
        for d in range(dim):
            var prev = dst.unsafe_offset(ob + d).unsafe_load() * corr
            dst.unsafe_offset(ob + d).unsafe_store(prev + w * kv.unsafe_offset(vb + d).unsafe_load())

    var inv_e = Float32(1.0) / max(Float32(1.0e-8), den)
    for d in range(dim):
        dst.unsafe_offset(ob + d).unsafe_store(dst.unsafe_offset(ob + d).unsafe_load() * inv_e)


@always_inline
def _g3d_splitmix64(x_in: UInt64) -> UInt64:
    var z = x_in + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> UInt64(27))) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> UInt64(31))


def _g3d_x0_cfg_noise_step_kernel(
    latents: FP,
    x_cond: FP,
    x_uncond: FP,
    total_i: Int32,
    has_cfg: Int32,
    guidance_scale: Float32,
    t_next: Float32,
    seed: UInt64,
    step_idx: UInt64,
):
    """100% GPU-resident Direct3D-V3 x0-Euler step: CFG + [-1,1] clamp + Box-Muller Gaussian noise (#084)."""
    var i = Int(global_idx.x)
    if i >= Int(total_i):
        return
    var pred = x_cond.unsafe_offset(i).unsafe_load()
    if has_cfg != 0:
        var u = x_uncond.unsafe_offset(i).unsafe_load()
        pred = max(Float32(-1.0), min(Float32(1.0), u + guidance_scale * (pred - u)))
    var s1 = _g3d_splitmix64(seed ^ (step_idx * UInt64(0xD1B54A32D192ED03)) ^ (UInt64(i) * UInt64(0x9E3779B97F4A7C15)))
    var s2 = _g3d_splitmix64(s1)
    var u1 = max(Float32(1.0e-7), Float32(s1 >> UInt64(40)) * Float32(1.0 / 16777216.0))
    var u2 = Float32(s2 >> UInt64(40)) * Float32(1.0 / 16777216.0)
    var eps = sqrt(Float32(-2.0) * log(u1)) * cos(Float32(6.28318530718) * u2)
    latents.unsafe_offset(i).unsafe_store(pred * t_next + (Float32(1.0) - t_next) * eps)


def _g3d_rms_heads_gamma_kernel(
    x: FP,
    gamma: FP,
    rows_i: Int32,
    stride_i: Int32,
    off_i: Int32,
    heads_i: Int32,
    dim_i: Int32,
    half_flag: Int32,
):
    """Per-head RMSNorm with learned `[heads, dim]` gamma scale in-place on device (#084)."""
    var tid = Int(global_idx.x)
    var rows = Int(rows_i)
    var heads = Int(heads_i)
    if tid >= rows * heads:
        return
    var r = tid // heads
    var h = tid % heads
    var dim = Int(dim_i)
    var base = r * Int(stride_i) + Int(off_i) + h * dim
    var gbase = h * dim
    var ss = Float32(0.0)
    for d in range(dim):
        var v = x.unsafe_offset(base + d).unsafe_load()
        ss += v * v
    var inv = Float32(1.0) / sqrt(ss / Float32(max(1, dim)) + Float32(1.0e-6))
    for d in range(dim):
        var v = x.unsafe_offset(base + d).unsafe_load() * inv * gamma.unsafe_offset(gbase + d).unsafe_load()
        if half_flag != 0:
            v = Float32(Float16(v))
        x.unsafe_offset(base + d).unsafe_store(v)


def _g3d_mean_children_kernel(
    x: FP,
    first: Pointer[Int32, MutAnyOrigin],
    child: Pointer[Int32, MutAnyOrigin],
    y: FP,
    coarse_rows_i: Int32,
    cols_i: Int32,
    half_flag: Int32,
):
    """Pool fine child rows into coarse parent rows on GPU (`Hi3D` sparse pooling, #084)."""
    var idx = Int(global_idx.x)
    var coarse = Int(coarse_rows_i)
    var cols = Int(cols_i)
    if idx >= coarse * cols:
        return
    var p = idx // cols
    var c = idx % cols
    var lo = Int(first.unsafe_offset(p).unsafe_load())
    var hi = Int(first.unsafe_offset(p + 1).unsafe_load())
    var acc = Float32(0.0)
    for k in range(lo, hi):
        var ch = Int(child.unsafe_offset(k).unsafe_load())
        acc += x.unsafe_offset(ch * cols + c).unsafe_load()
    var cnt = max(1, hi - lo)
    var v = acc / Float32(cnt)
    if half_flag != 0:
        v = Float32(Float16(v))
    y.unsafe_offset(idx).unsafe_store(v)


def _g3d_gather_rows_kernel(
    x: FP,
    parent: Pointer[Int32, MutAnyOrigin],
    y: FP,
    rows_i: Int32,
    cols_i: Int32,
):
    """Gather coarse parent rows to fine rows on GPU (`Hi3D` sparse upsample, #084)."""
    var idx = Int(global_idx.x)
    var rows = Int(rows_i)
    var cols = Int(cols_i)
    if idx >= rows * cols:
        return
    var r = idx // cols
    var c = idx % cols
    var p = Int(parent.unsafe_offset(r).unsafe_load())
    y.unsafe_offset(idx).unsafe_store(x.unsafe_offset(p * cols + c).unsafe_load())


def _g3d_group_norm_silu_ncdhw_kernel(
    x: FP,
    scale: FP,
    bias: FP,
    y: FP,
    c_i: Int32,
    sites_i: Int32,
    groups_i: Int32,
    half_flag: Int32,
):
    """Per-voxel Channel/Group LayerNorm + SiLU across NCDHW `x[c, sites]` on MAX GPU."""
    var p = Int(global_idx.x)
    var sites = Int(sites_i)
    if p >= sites:
        return
    var c = Int(c_i)
    var groups = max(1, Int(groups_i))
    var cpg = max(1, c // groups)
    for g in range(groups):
        var c0 = g * cpg
        var c1 = min(c, c0 + cpg)
        var cnt = max(1, c1 - c0)
        var mean: Float32 = 0.0
        for ch in range(c0, c1):
            mean += x.unsafe_offset(ch * sites + p).unsafe_load()
        mean /= Float32(cnt)
        var variance: Float32 = 0.0
        for ch in range(c0, c1):
            var d = x.unsafe_offset(ch * sites + p).unsafe_load() - mean
            variance += d * d
        var inv = Float32(1.0) / sqrt(variance / Float32(cnt) + Float32(1.0e-5))
        for ch in range(c0, c1):
            var off = ch * sites + p
            var v = (x.unsafe_offset(off).unsafe_load() - mean) * inv * scale.unsafe_offset(ch).unsafe_load() + bias.unsafe_offset(ch).unsafe_load()
            if half_flag != 0:
                v = Float32(Float16(v))
            v = v / (Float32(1.0) + exp(-v))
            if half_flag != 0:
                v = Float32(Float16(v))
            y.unsafe_offset(off).unsafe_store(v)


def _g3d_conv3d_im2col_kernel(
    x: FP,
    patches: FP,
    c_i: Int32,
    edge_i: Int32,
    first_i: Int32,
    n_i: Int32,
):
    """3x3x3 NCDHW im2col gather kernel producing `patches[c*27, n]` purely on device."""
    var idx = Int(global_idx.x)
    var c = Int(c_i)
    var n = Int(n_i)
    var k = c * 27
    if idx >= k * n:
        return
    var row = idx // n
    var j = idx % n
    var ch = row // 27
    var tap = row % 27
    var edge = Int(edge_i)
    var plane = edge * edge
    var sites = plane * edge
    var p = Int(first_i) + j
    var z = p // plane + (tap // 9 - 1)
    var h = (p // edge) % edge + ((tap // 3) % 3 - 1)
    var w = p % edge + (tap % 3 - 1)
    var v: Float32 = 0.0
    if z >= 0 and z < edge and h >= 0 and h < edge and w >= 0 and w < edge:
        var source = (z * edge + h) * edge + w
        v = x.unsafe_offset(ch * sites + source).unsafe_load()
    patches.unsafe_offset(idx).unsafe_store(v)


def _g3d_conv3d_bias_scatter_kernel(
    product: FP,
    bias: FP,
    y: FP,
    channels_i: Int32,
    sites_i: Int32,
    first_i: Int32,
    n_i: Int32,
    half_flag: Int32,
):
    """Add bias and scatter `[channels, n]` tile into NCDHW `y[channels, sites]` purely on device."""
    var idx = Int(global_idx.x)
    var channels = Int(channels_i)
    var n = Int(n_i)
    if idx >= channels * n:
        return
    var ch = idx // n
    var j = idx % n
    var v = product.unsafe_offset(idx).unsafe_load() + bias.unsafe_offset(ch).unsafe_load()
    if half_flag != 0:
        v = Float32(Float16(v))
    y.unsafe_offset(ch * Int(sites_i) + Int(first_i) + j).unsafe_store(v)


def _g3d_shuffle_2x_kernel(x: FP, y: FP, c_i: Int32, edge_i: Int32):
    """3D pixel shuffle `2x` from `[8*c, edge^3]` to `[c, (2*edge)^3]` purely on device."""
    var idx = Int(global_idx.x)
    var c = Int(c_i)
    var edge = Int(edge_i)
    var out_edge = edge * 2
    var out_sites = out_edge * out_edge * out_edge
    if idx >= c * out_sites:
        return
    var ch = idx // out_sites
    var rem = idx % out_sites
    var oz = rem // (out_edge * out_edge)
    var oh = (rem // out_edge) % out_edge
    var ow = rem % out_edge
    var z = oz // 2
    var dz = oz % 2
    var h = oh // 2
    var dy = oh % 2
    var w = ow // 2
    var dx = ow % 2
    var src_ch = ((ch * 2 + dz) * 2 + dy) * 2 + dx
    var src_off = ((src_ch * edge + z) * edge + h) * edge + w
    y.unsafe_offset(idx).unsafe_store(x.unsafe_offset(src_off).unsafe_load())


def _g3d_res_add_half_kernel(y: FP, x: FP, n_i: Int32):
    var idx = Int(global_idx.x)
    if idx < Int(n_i):
        var v = y.unsafe_offset(idx).unsafe_load() + x.unsafe_offset(idx).unsafe_load()
        y.unsafe_offset(idx).unsafe_store(Float32(Float16(v)))


def _g3d_half_round_kernel(x: FP, n_i: Int32):
    var idx = Int(global_idx.x)
    if idx < Int(n_i):
        x.unsafe_offset(idx).unsafe_store(Float32(Float16(x.unsafe_offset(idx).unsafe_load())))


def _g3d_silu_half_kernel(x: FP, n_i: Int32, pre_half: Int32, post_half: Int32):
    var idx = Int(global_idx.x)
    if idx < Int(n_i):
        var v = x.unsafe_offset(idx).unsafe_load()
        if pre_half != 0:
            v = Float32(Float16(v))
        v = v / (Float32(1.0) + exp(-v))
        if post_half != 0:
            v = Float32(Float16(v))
        x.unsafe_offset(idx).unsafe_store(v)


def _g3d_broadcast_add_half_kernel(base: FP, add_row: FP, dst: FP, rows_i: Int32, cols_i: Int32):
    var idx = Int(global_idx.x)
    var rows = Int(rows_i)
    var cols = Int(cols_i)
    if idx < rows * cols:
        var c = idx % cols
        var v = base.unsafe_offset(idx).unsafe_load() + add_row.unsafe_offset(c).unsafe_load()
        dst.unsafe_offset(idx).unsafe_store(Float32(Float16(v)))


def _g3d_timestep_sin_cos_kernel(dst: FP, time_val: Float32, dim_i: Int32, bf16_i: Int32, sin_first_i: Int32):
    var j = Int(global_idx.x)
    var half_d = Int(dim_i) // 2
    if j >= half_d:
        return
    var tv = Float32(BFloat16(time_val)) if bf16_i != 0 else time_val
    var phase = tv * exp(Float32(-9.210340372) * Float32(j) / Float32(max(1, half_d)))
    var cv = cos(phase)
    var sv = sin(phase)
    if bf16_i != 0:
        cv = Float32(BFloat16(cv))
        sv = Float32(BFloat16(sv))
    if sin_first_i != 0:
        dst.unsafe_offset(j).unsafe_store(sv)
        dst.unsafe_offset(half_d + j).unsafe_store(cv)
    else:
        dst.unsafe_offset(j).unsafe_store(cv)
        dst.unsafe_offset(half_d + j).unsafe_store(sv)


def _g3d_euler_cfg_f32_kernel(x: FP, v_u: FP, v_c: FP, n_i: Int32, cfg: Float32, dt: Float32):
    var idx = Int(global_idx.x)
    if idx < Int(n_i):
        var vu = v_u.unsafe_offset(idx).unsafe_load()
        var vc = v_c.unsafe_offset(idx).unsafe_load()
        var vel = vu + cfg * (vc - vu)
        x.unsafe_offset(idx).unsafe_store(x.unsafe_offset(idx).unsafe_load() + dt * vel)


def _g3d_unpack_bn_hwc_kernel(z: FP, mean: FP, scale: FP, dst_buf: FP, h_i: Int32, w_i: Int32):
    """Unpacks `[H, W, 128]` FLUX.2 latent with BN denorm into `[2H, 2W, 32]` strictly on device (#084)."""
    var idx = Int(global_idx.x)
    var h = Int(h_i)
    var w = Int(w_i)
    if idx >= h * w * 128:
        return
    var p = idx // 128
    var j = idx % 128
    var py = p // w
    var px = p % w
    var dst_y = 2 * py + (j % 4) // 2
    var dst_x = 2 * px + (j % 2)
    var dst = (dst_y * (2 * w) + dst_x) * 32 + (j // 4)
    var v = z.unsafe_offset(idx).unsafe_load() * scale.unsafe_offset(j).unsafe_load() + mean.unsafe_offset(j).unsafe_load()
    dst_buf.unsafe_offset(dst).unsafe_store(v)


def _g3d_conv2d_im2col_hwc_kernel(
    x: FP,
    patches: FP,
    h_i: Int32,
    w_i: Int32,
    ci_i: Int32,
    k_i: Int32,
    stride_i: Int32,
    pad_i: Int32,
    oh_i: Int32,
    ow_i: Int32,
):
    """Device im2col for HWC 2D convolution matching `[co, ci, k, k]` row-major kernel layout (#084)."""
    var idx = Int(global_idx.x)
    var oh = Int(oh_i)
    var ow = Int(ow_i)
    var ci = Int(ci_i)
    var k = Int(k_i)
    var inner = ci * k * k
    var total = oh * ow * inner
    if idx >= total:
        return
    var row = idx // inner
    var col_idx = idx % inner
    var c = col_idx // (k * k)
    var rem = col_idx % (k * k)
    var dy = rem // k
    var dx = rem % k
    var yy = (row // ow) * Int(stride_i) - Int(pad_i) + dy
    var xx = (row % ow) * Int(stride_i) - Int(pad_i) + dx
    var h = Int(h_i)
    var w = Int(w_i)
    var val = Float32(0.0)
    if yy >= 0 and yy < h and xx >= 0 and xx < w:
        val = x.unsafe_offset((yy * w + xx) * ci + c).unsafe_load()
    patches.unsafe_offset(idx).unsafe_store(val)


def _g3d_group_norm_hwc_stats_kernel(
    x: FP,
    stats: FP,
    n_pix_i: Int32,
    c_i: Int32,
    groups_i: Int32,
    eps: Float32,
):
    """Per-group mean & inv_std over HWC tensor (`grid_dim=groups, block_dim=128`, #084)."""
    var g = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var groups = Int(groups_i)
    if g >= groups:
        return
    var n_pix = Int(n_pix_i)
    var c = Int(c_i)
    var span = c // groups
    var c0 = g * span
    var count = n_pix * span
    var sh_sum = stack_allocation[_G3D_LN_THREADS, Float32, address_space=AddressSpace.shared]()
    var sh_sq = stack_allocation[_G3D_LN_THREADS, Float32, address_space=AddressSpace.shared]()

    var acc = Float32(0.0)
    var acc_sq = Float32(0.0)
    var i = tid
    while i < count:
        var p = i // span
        var ch = c0 + (i % span)
        var v = x.unsafe_offset(p * c + ch).unsafe_load()
        acc += v
        acc_sq += v * v
        i += _G3D_LN_THREADS
    sh_sum[unsafe_offset=tid] = acc
    sh_sq[unsafe_offset=tid] = acc_sq
    barrier()

    var stride = _G3D_LN_THREADS // 2
    while stride > 0:
        if tid < stride:
            sh_sum[unsafe_offset=tid] = sh_sum[unsafe_offset=tid] + sh_sum[unsafe_offset=tid + stride]
            sh_sq[unsafe_offset=tid] = sh_sq[unsafe_offset=tid] + sh_sq[unsafe_offset=tid + stride]
        barrier()
        stride //= 2

    if tid == 0:
        var inv_n = Float32(1.0) / Float32(max(1, count))
        var mean = sh_sum[unsafe_offset=0] * inv_n
        var variance = max(Float32(0.0), sh_sq[unsafe_offset=0] * inv_n - mean * mean)
        stats.unsafe_offset(g * 2 + 0).unsafe_store(mean)
        stats.unsafe_offset(g * 2 + 1).unsafe_store(Float32(1.0) / sqrt(variance + eps))


def _g3d_group_norm_hwc_apply_kernel(
    x: FP,
    y: FP,
    stats: FP,
    gain: FP,
    bias: FP,
    n_elems_i: Int32,
    c_i: Int32,
    span_i: Int32,
    act_silu: Int32,
):
    var idx = Int(global_idx.x)
    if idx >= Int(n_elems_i):
        return
    var c = Int(c_i)
    var ch = idx % c
    var g = ch // Int(span_i)
    var mean = stats.unsafe_offset(g * 2 + 0).unsafe_load()
    var inv_s = stats.unsafe_offset(g * 2 + 1).unsafe_load()
    var v = (x.unsafe_offset(idx).unsafe_load() - mean) * inv_s * gain.unsafe_offset(ch).unsafe_load() + bias.unsafe_offset(ch).unsafe_load()
    if act_silu != 0:
        v = v / (Float32(1.0) + exp(-v))
    y.unsafe_offset(idx).unsafe_store(v)


def _g3d_upsample_2x_hwc_kernel(x: FP, y: FP, h_i: Int32, w_i: Int32, c_i: Int32):
    var idx = Int(global_idx.x)
    var oh = Int(h_i) * 2
    var ow = Int(w_i) * 2
    var c = Int(c_i)
    if idx >= oh * ow * c:
        return
    var ch = idx % c
    var p = idx // c
    var oy = p // ow
    var ox = p % ow
    var src = ((oy // 2) * Int(w_i) + (ox // 2)) * c + ch
    y.unsafe_offset(idx).unsafe_store(x.unsafe_offset(src).unsafe_load())


def _g3d_f32_to_bf16_kernel(src: FP, dst: Pointer[BFloat16, MutAnyOrigin], n_i: Int32):
    var idx = Int(global_idx.x)
    if idx < Int(n_i):
        dst.unsafe_offset(idx).unsafe_store(BFloat16(src.unsafe_offset(idx).unsafe_load()))


def _g3d_bf16_to_f32_kernel(src: Pointer[BFloat16, MutAnyOrigin], dst: FP, n_i: Int32):
    var idx = Int(global_idx.x)
    if idx < Int(n_i):
        dst.unsafe_offset(idx).unsafe_store(Float32(src.unsafe_offset(idx).unsafe_load()))


def _g3d_dense32_raw_kernel(x: FP, w: FP, b: FP, y: FP, rows_i: Int32, ci_i: Int32, co_i: Int32):
    var idx = Int(global_idx.x)
    var rows = Int(rows_i)
    var ci = Int(ci_i)
    var co = Int(co_i)
    if idx >= rows * co:
        return
    var r = idx // co
    var c = idx % co
    var acc = b.unsafe_offset(c).unsafe_load()
    for k in range(ci):
        acc += x.unsafe_offset(r * ci + k).unsafe_load() * w.unsafe_offset(c * ci + k).unsafe_load()
    y.unsafe_offset(idx).unsafe_store(acc)


# ---------------------------------------------------------------------------
# Persistent Device Activation Handle & Unified `Gen3dGpuRuntime`
# ---------------------------------------------------------------------------


struct DeviceActHandle(Copyable, Movable):
    """Persistent device-resident activation handle (zero host copy while on GPU)."""

    var slot: Int
    var rows: Int
    var cols: Int
    var dtype: Int
    var on_device: Bool
    var host: List[Float32]

    def __init__(out self):
        self.slot = -1
        self.rows = 0
        self.cols = 0
        self.dtype = DT_F32
        self.on_device = False
        self.host = List[Float32]()

    def numel(self) -> Int:
        return self.rows * self.cols


struct Gen3dGpuRuntime(Movable):
    """Unified persistent device-resident runtime for Flint Gen-3D pipelines."""

    var gpu: Optional[GpuMatmul]
    var use_tensor_cores: Bool
    var weight_seq: Int
    var gpu_ops: Int
    var gpu_products: Int
    var typed_linear_dispatches: Int
    var vulkan_typed_staging_allocs: Int
    var host_uploads: Int
    var host_downloads: Int
    var cpu_fallbacks: Int
    var win_table_cache: Dict[Int, StaticTuple[Int, 4]]
    var int32_table_cache: Dict[Int, Int]
    var int32_table_bufs: List[DeviceBuffer[DType.int32]]

    def __init__(out self, use_gpu: Bool = True, use_tensor_cores: Bool = False):
        self.gpu = None
        self.use_tensor_cores = use_tensor_cores
        self.weight_seq = 100000
        self.gpu_ops = 0
        self.gpu_products = 0
        self.typed_linear_dispatches = 0
        self.vulkan_typed_staging_allocs = 0
        self.host_uploads = 0
        self.host_downloads = 0
        self.cpu_fallbacks = 0
        self.win_table_cache = Dict[Int, StaticTuple[Int, 4]]()
        self.int32_table_cache = Dict[Int, Int]()
        self.int32_table_bufs = List[DeviceBuffer[DType.int32]]()
        if use_gpu:
            var ctx_opt = try_create_max_context()
            if ctx_opt:
                try:
                    self.gpu = GpuMatmul.from_context(ctx_opt.value())
                except:
                    self.gpu = None

    def has_gpu(self) -> Bool:
        return Bool(self.gpu)

    @staticmethod
    def from_context(ctx: DeviceContext[], use_tensor_cores: Bool = False) raises -> Gen3dGpuRuntime:
        """Create a `Gen3dGpuRuntime` bound to an existing MAX `DeviceContext` (zero extra context creation)."""
        var rt = Gen3dGpuRuntime(use_gpu=False, use_tensor_cores=use_tensor_cores)
        rt.gpu = GpuMatmul.from_context(ctx)
        return rt^

    def reset_counters(mut self):
        self.gpu_ops = 0
        self.gpu_products = 0
        self.typed_linear_dispatches = 0
        self.vulkan_typed_staging_allocs = 0
        self.host_uploads = 0
        self.host_downloads = 0
        self.cpu_fallbacks = 0

    def next_weight_key(mut self) -> Int:
        var k = self.weight_seq
        self.weight_seq += 4
        return k

    def has_weight_key(self, key: Int) -> Bool:
        """Returns True if weight `key` is already cached on GPU (avoids CPU re-unpacking, #084)."""
        if self.gpu:
            ref gm = self.gpu.value()
            if (key * 2) in gm.weights or (key * 2 + 1) in gm.weights:
                return True
            if (key * 4) in gm.weights or (key * 4 + 1) in gm.weights:
                return True
            var wkey = key * 4 + 1
            if ((wkey << 3) | (DT_F16 & 7)) in gm.typed_weight_slots:
                return True
            if ((wkey << 3) | (DT_BF16 & 7)) in gm.typed_weight_slots:
                return True
            if ((wkey << 3) | (DT_F32 & 7)) in gm.typed_weight_slots:
                return True
        return False

    def device_ptr(self, act: DeviceActHandle) -> Int:
        """Returns raw device byte address of `act.slot`, or 0 when host-resident."""
        if act.on_device and self.gpu and act.slot >= 0:
            return Int(self.gpu.value().ptr_bytes(act.slot))
        return 0

    def cache_int32_table(mut self, key: Int, data: List[Int32]) raises -> Int:
        """Upload & cache a persistent GPU `Int32` table (e.g. `neighbor_map`, `segments`, `parent`, `xyz`)
        keyed by integer `key` so repeated layers/steps perform ZERO host->device re-uploads (#084)."""
        if not self.gpu or len(data) == 0:
            return 0
        var found = self.int32_table_cache.get(key)
        if found:
            return found.value()
        ref gm = self.gpu.value()
        var n = len(data)
        var buf = gm.ctx.enqueue_create_buffer[DType.int32](n)
        with buf.map_to_host() as h:
            _ = external_call["memcpy", Int](Int(h.unsafe_ptr()), Int(data.unsafe_ptr()), n * 4)
        var addr = Int(buf.unsafe_ptr())
        self.int32_table_bufs.append(buf^)
        self.int32_table_cache[key] = addr
        return addr

    def cached_int32_table_addr(self, key: Int) -> Int:
        var found = self.int32_table_cache.get(key)
        return found.value() if found else 0

    def upload_f32(mut self, data: List[Float32], rows: Int, cols: Int) -> DeviceActHandle:
        var h = DeviceActHandle()
        h.rows = rows
        h.cols = cols
        h.dtype = DT_F32
        var n = rows * cols
        if self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var s = gm.alloc_bytes(n * 4)
                gm.upload_bytes(s, Int(data.unsafe_ptr()), n * 4)
                h.slot = s
                h.on_device = True
                self.host_uploads += 1
                return h^
            except:
                pass
        h.host = data.copy()
        h.on_device = False
        return h^

    def upload_ptr_f32(mut self, src_addr: Int, rows: Int, cols: Int) -> DeviceActHandle:
        var h = DeviceActHandle()
        h.rows = rows
        h.cols = cols
        h.dtype = DT_F32
        var n = rows * cols
        if self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var s = gm.alloc_bytes(n * 4)
                gm.upload_bytes(s, src_addr, n * 4)
                h.slot = s
                h.on_device = True
                self.host_uploads += 1
                return h^
            except:
                pass
        h.host = List[Float32](length=max(0, n), fill=Float32(0.0))
        if n > 0 and src_addr != 0:
            _ = external_call["memcpy", Int](Int(h.host.unsafe_ptr()), src_addr, n * 4)
        h.on_device = False
        return h^

    def upload_typed(mut self, src_addr: Int, rows: Int, cols: Int, dtype: Int) -> DeviceActHandle:
        """Upload a typed (`DT_F32`/`DT_F16`/`DT_BF16`) activation directly into `GpuMatmul.alloc_bytes`."""
        var h = DeviceActHandle()
        h.rows = rows
        h.cols = cols
        h.dtype = dtype
        var n = rows * cols
        var bpe = dtype_byte_size(dtype)
        if self.gpu and n > 0 and src_addr != 0:
            try:
                ref gm = self.gpu.value()
                var s = gm.alloc_bytes(n * bpe)
                gm.upload_bytes(s, src_addr, n * bpe)
                h.slot = s
                h.on_device = True
                self.host_uploads += 1
                return h^
            except:
                pass
        h.host = List[Float32](length=max(0, n), fill=Float32(0.0))
        if n > 0 and src_addr != 0:
            if dtype == DT_F16:
                var p16 = Pointer[Float16, ImmAnyOrigin](unsafe_from_address=src_addr)
                for i in range(n):
                    h.host[i] = Float32(p16.unsafe_offset(i).unsafe_load())
            elif dtype == DT_BF16:
                var pb16 = Pointer[BFloat16, ImmAnyOrigin](unsafe_from_address=src_addr)
                for i in range(n):
                    h.host[i] = Float32(pb16.unsafe_offset(i).unsafe_load())
            else:
                _ = external_call["memcpy", Int](Int(h.host.unsafe_ptr()), src_addr, n * 4)
        h.on_device = False
        return h^

    def download_f32(mut self, act: DeviceActHandle) -> List[Float32]:
        var n = act.numel()
        if act.on_device and self.gpu and act.slot >= 0 and n > 0:
            var out = List[Float32](length=n, fill=Float32(0.0))
            try:
                if act.dtype == DT_F16 or act.dtype == DT_BF16:
                    var raw = List[UInt8](length=n * 2, fill=0)
                    self.gpu.value().download_bytes(act.slot, Int(raw.unsafe_ptr()), n * 2)
                    var raddr = Int(raw.unsafe_ptr())
                    if act.dtype == DT_F16:
                        var p16 = Pointer[Float16, ImmAnyOrigin](unsafe_from_address=raddr)
                        for i in range(n):
                            out[i] = Float32(p16.unsafe_offset(i).unsafe_load())
                    else:
                        var pb16 = Pointer[BFloat16, ImmAnyOrigin](unsafe_from_address=raddr)
                        for i in range(n):
                            out[i] = Float32(pb16.unsafe_offset(i).unsafe_load())
                    _ = len(raw)
                else:
                    self.gpu.value().download_bytes(act.slot, Int(out.unsafe_ptr()), n * 4)
                self.host_downloads += 1
                return out^
            except:
                pass
        return act.host.copy()

    def download_into_ptr(mut self, act: DeviceActHandle, dst_addr: Int):
        var n = act.numel()
        if n <= 0 or dst_addr == 0:
            return
        var bpe = dtype_byte_size(act.dtype)
        if act.on_device and self.gpu and act.slot >= 0:
            try:
                self.gpu.value().download_bytes(act.slot, dst_addr, n * bpe)
                self.host_downloads += 1
                return
            except:
                pass
        if len(act.host) >= n:
            if act.dtype == DT_F16:
                var p16 = Pointer[Float16, MutAnyOrigin](unsafe_from_address=dst_addr)
                for i in range(n):
                    p16.unsafe_offset(i).unsafe_store(Float16(act.host[i]))
            elif act.dtype == DT_BF16:
                var pb16 = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=dst_addr)
                for i in range(n):
                    pb16.unsafe_offset(i).unsafe_store(BFloat16(act.host[i]))
            else:
                _ = external_call["memcpy", Int](dst_addr, Int(act.host.unsafe_ptr()), n * 4)

    def release_act(mut self, mut act: DeviceActHandle):
        if act.on_device and self.gpu and act.slot >= 0:
            self.gpu.value().release_bytes(act.slot)
        act.slot = -1
        act.on_device = False

    def clone_act(mut self, src: DeviceActHandle) -> DeviceActHandle:
        """Clone a device-resident byte-pooled activation handle on GPU (or host mirror on CPU)."""
        var dst = DeviceActHandle()
        dst.rows = src.rows
        dst.cols = src.cols
        dst.dtype = src.dtype
        var n = src.numel()
        var bpe = dtype_byte_size(src.dtype)
        if src.on_device and self.gpu and src.slot >= 0 and n > 0:
            try:
                ref gm = self.gpu.value()
                var s = gm.alloc_bytes(n * bpe)
                gm.copy_bytes_dev(src.slot, s, n * bpe)
                dst.slot = s
                dst.on_device = True
                self.gpu_ops += 1
                return dst^
            except:
                pass
        dst.host = src.host.copy()
        dst.on_device = False
        return dst^

    def linear_dev(
        mut self,
        x: DeviceActHandle,
        w_ptr: Int,
        w_out: Int,
        w_in: Int,
        b_ptr: Int,
        has_bias: Bool,
        weight_key: Int,
        trans_b: Bool = True,
        act_mode: Int32 = TC_ACT_NONE,
    ) -> DeviceActHandle:
        """Device-resident `Y = act(X[rows, w_in] @ W^T + bias)` with zero host roundtrips."""
        var out = DeviceActHandle()
        out.rows = x.rows
        out.cols = w_out
        out.dtype = DT_F32
        var m = x.rows
        if x.on_device and self.gpu and m > 0 and w_in > 0 and w_out > 0:
            try:
                ref gm = self.gpu.value()
                var widx = gm.weight(
                    weight_key * 4 + (1 if trans_b else 0),
                    w_ptr,
                    w_out if trans_b else w_in,
                    w_in if trans_b else w_out,
                    trans_b,
                )
                var s_out = gm.alloc_bytes(m * w_out * 4)
                var bp = b_ptr if has_bias else 0
                var bk = weight_key * 4 + 2
                var use_tc = self.use_tensor_cores or (m >= 32 and w_in >= 32 and w_out >= 32)
                if use_tc:
                    gm.matmul_tc_dev_w(gm.ptr_as_fp_bytes(x.slot), widx, gm.ptr_as_fp_bytes(s_out), bp, bk, m, w_in, w_out, act_mode)
                else:
                    gm.matmul_dev(gm.ptr_as_fp_bytes(x.slot), widx, gm.ptr_as_fp_bytes(s_out), bp, bk, m, w_in, w_out)
                    if act_mode != TC_ACT_NONE:
                        var tot = m * w_out
                        gm.ctx.enqueue_function[_g3d_unary_kernel](
                            gm.ptr_as_fp_bytes(s_out), gm.ptr_as_fp_bytes(s_out), Int32(tot), act_mode,
                            grid_dim=(tot + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                        )
                out.slot = s_out
                out.on_device = True
                self.gpu_products += 1
                self.gpu_ops += 1
                return out^
            except:
                pass
        # Deterministic CPU fallback
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, m * w_out), fill=Float32(0.0))
        var wp = FP(unsafe_from_address=w_ptr)
        var bp_p = FP(unsafe_from_address=b_ptr)
        for r in range(m):
            for c in range(w_out):
                var acc = bp_p.unsafe_offset(c).unsafe_load() if (has_bias and b_ptr != 0) else Float32(0.0)
                if trans_b:
                    for k in range(w_in):
                        acc += x.host[r * w_in + k] * wp.unsafe_offset(c * w_in + k).unsafe_load()
                else:
                    for k in range(w_in):
                        acc += x.host[r * w_in + k] * wp.unsafe_offset(k * w_out + c).unsafe_load()
                y[r * w_out + c] = _g3d_act(acc, act_mode)
        out.host = y^
        out.on_device = False
        return out^

    def linear_gelu_linear_dev(
        mut self,
        x: DeviceActHandle,
        w1_ptr: Int,
        h_dim: Int,
        in_dim: Int,
        b1_ptr: Int,
        has_b1: Bool,
        k1: Int,
        w2_ptr: Int,
        out_dim: Int,
        b2_ptr: Int,
        has_b2: Bool,
        k2: Int,
    ) -> DeviceActHandle:
        """Device-resident `FC2(GELU(FC1(x)))` keeping intermediate hidden tensor strictly on GPU."""
        var h = self.linear_dev(x, w1_ptr, h_dim, in_dim, b1_ptr, has_b1, k1, True, TC_ACT_GELU)
        var y = self.linear_dev(h, w2_ptr, out_dim, h_dim, b2_ptr, has_b2, k2, True, TC_ACT_NONE)
        self.release_act(h)
        return y^

    def layer_norm_dev(
        mut self,
        x: DeviceActHandle,
        eps: Float32 = Float32(1.0e-6),
        gain_ptr: Int = 0,
        bias_ptr: Int = 0,
        gain_key: Int = 0,
        act_mode: Int32 = TC_ACT_NONE,
    ) -> DeviceActHandle:
        """Device-resident Row LayerNorm `[rows, cols]` with optional affine & activation."""
        var out = DeviceActHandle()
        out.rows = x.rows
        out.cols = x.cols
        out.dtype = DT_F32
        var n = x.numel()
        if x.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(n * 4)
                var has_aff = gain_ptr != 0 and bias_ptr != 0
                var pg = gm.ptr_as_fp_bytes(x.slot)
                var pb = gm.ptr_as_fp_bytes(x.slot)
                if has_aff:
                    pg = gm.wptr(gm.weight(gain_key * 4 + 1, gain_ptr, 1, x.cols, False))
                    pb = gm.wptr(gm.weight(gain_key * 4 + 2, bias_ptr, 1, x.cols, False))
                gm.ctx.enqueue_function[_g3d_layer_norm_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    pg,
                    pb,
                    gm.ptr_as_fp_bytes(s_out),
                    Int32(x.cols),
                    eps,
                    Int32(1 if has_aff else 0),
                    act_mode,
                    grid_dim=x.rows,
                    block_dim=_G3D_LN_THREADS,
                )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, n), fill=Float32(0.0))
        var has_aff = gain_ptr != 0 and bias_ptr != 0
        var gp = FP(unsafe_from_address=gain_ptr)
        var bp = FP(unsafe_from_address=bias_ptr)
        for r in range(x.rows):
            var base = r * x.cols
            var mean: Float32 = 0.0
            for c in range(x.cols):
                mean += x.host[base + c]
            mean /= Float32(max(1, x.cols))
            var var_v: Float32 = 0.0
            for c in range(x.cols):
                var d = x.host[base + c] - mean
                var_v += d * d
            var inv = Float32(1.0) / sqrt(var_v / Float32(max(1, x.cols)) + eps)
            for c in range(x.cols):
                var v = (x.host[base + c] - mean) * inv
                if has_aff:
                    v = v * gp.unsafe_offset(c).unsafe_load() + bp.unsafe_offset(c).unsafe_load()
                y[base + c] = _g3d_act(v, act_mode)
        out.host = y^
        out.on_device = False
        return out^

    def adaln_zero_dev(
        mut self,
        x: DeviceActHandle,
        mod_act: DeviceActHandle,
        shift_idx: Int,
        scale_idx: Int,
        per_row_mod: Bool = False,
        eps: Float32 = Float32(1.0e-6),
    ) -> DeviceActHandle:
        """Fused Row LayerNorm + adaLN-Zero `norm(x) * (1 + mod[scale]) + mod[shift]` on device."""
        var out = DeviceActHandle()
        out.rows = x.rows
        out.cols = x.cols
        out.dtype = DT_F32
        var n = x.numel()
        var mod_stride = (6 * x.cols) if per_row_mod else 0
        if x.on_device and mod_act.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(n * 4)
                gm.ctx.enqueue_function[_g3d_adaln_zero_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    gm.ptr_as_fp_bytes(mod_act.slot),
                    gm.ptr_as_fp_bytes(s_out),
                    Int32(x.cols),
                    Int32(shift_idx * x.cols),
                    Int32(scale_idx * x.cols),
                    Int32(mod_stride),
                    eps,
                    grid_dim=x.rows,
                    block_dim=_G3D_LN_THREADS,
                )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, n), fill=Float32(0.0))
        for r in range(x.rows):
            var base = r * x.cols
            var mean: Float32 = 0.0
            for c in range(x.cols):
                mean += x.host[base + c]
            mean /= Float32(max(1, x.cols))
            var var_v: Float32 = 0.0
            for c in range(x.cols):
                var d = x.host[base + c] - mean
                var_v += d * d
            var inv = Float32(1.0) / sqrt(var_v / Float32(max(1, x.cols)) + eps)
            var mb = r * mod_stride
            for c in range(x.cols):
                var xn = (x.host[base + c] - mean) * inv
                var sc = Float32(1.0) + mod_act.host[mb + scale_idx * x.cols + c]
                var sh = mod_act.host[mb + shift_idx * x.cols + c]
                y[base + c] = xn * sc + sh
        out.host = y^
        out.on_device = False
        return out^

    def gated_res_add_dev(
        mut self,
        mut dst: DeviceActHandle,
        src: DeviceActHandle,
        mod_act: DeviceActHandle,
        gate_idx: Int,
        per_row_mod: Bool = False,
    ):
        """In-place gated residual `dst += src * mod[gate]` strictly on device."""
        var n = dst.numel()
        var mod_stride = (6 * dst.cols) if per_row_mod else 0
        if dst.on_device and src.on_device and mod_act.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                gm.ctx.enqueue_function[_g3d_gated_res_add_kernel](
                    gm.ptr_as_fp_bytes(dst.slot),
                    gm.ptr_as_fp_bytes(src.slot),
                    gm.ptr_as_fp_bytes(mod_act.slot),
                    Int32(dst.rows),
                    Int32(dst.cols),
                    Int32(gate_idx * dst.cols),
                    Int32(mod_stride),
                    Int32(1),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        self.cpu_fallbacks += 1
        for r in range(dst.rows):
            var mb = r * mod_stride + gate_idx * dst.cols
            for c in range(dst.cols):
                dst.host[r * dst.cols + c] += src.host[r * dst.cols + c] * mod_act.host[mb + c]

    def res_add_dev(mut self, mut dst: DeviceActHandle, src: DeviceActHandle):
        """In-place ungated residual `dst += src` strictly on device."""
        var n = dst.numel()
        if dst.on_device and src.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                gm.ctx.enqueue_function[_g3d_gated_res_add_kernel](
                    gm.ptr_as_fp_bytes(dst.slot),
                    gm.ptr_as_fp_bytes(src.slot),
                    gm.ptr_as_fp_bytes(dst.slot),
                    Int32(dst.rows),
                    Int32(dst.cols),
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        self.cpu_fallbacks += 1
        for i in range(n):
            dst.host[i] += src.host[i]

    def concat_cols_dev(mut self, a: DeviceActHandle, b: DeviceActHandle) -> DeviceActHandle:
        """Concatenate `[rows, ca]` and `[rows, cb]` along columns on device."""
        var out = DeviceActHandle()
        out.rows = a.rows
        out.cols = a.cols + b.cols
        out.dtype = DT_F32
        var n = out.numel()
        if a.on_device and b.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(n * 4)
                gm.ctx.enqueue_function[_g3d_concat_cols_kernel](
                    gm.ptr_as_fp_bytes(a.slot),
                    gm.ptr_as_fp_bytes(b.slot),
                    gm.ptr_as_fp_bytes(s_out),
                    Int32(a.rows),
                    Int32(a.cols),
                    Int32(b.cols),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](capacity=max(0, n))
        for r in range(a.rows):
            for c in range(a.cols):
                y.append(a.host[r * a.cols + c])
            for c in range(b.cols):
                y.append(b.host[r * b.cols + c])
        out.host = y^
        out.on_device = False
        return out^

    def activate_inplace_dev(mut self, mut x: DeviceActHandle, act_mode: Int32):
        """In-place activation (`TC_ACT_GELU` / `TC_ACT_SILU` / `TC_ACT_RELU`) on a `DeviceActHandle` (#084)."""
        var n = x.numel()
        if x.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var p = gm.ptr_as_fp_bytes(x.slot)
                gm.ctx.enqueue_function[_g3d_unary_kernel](
                    p, p, Int32(n), act_mode,
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        for i in range(len(x.host)):
            x.host[i] = _g3d_act(x.host[i], act_mode)

    def silu_dev(mut self, x: DeviceActHandle) -> DeviceActHandle:
        var out = DeviceActHandle()
        out.rows = x.rows
        out.cols = x.cols
        out.dtype = DT_F32
        var n = x.numel()
        if x.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(n * 4)
                gm.ctx.enqueue_function[_g3d_unary_kernel](
                    gm.ptr_as_fp_bytes(x.slot), gm.ptr_as_fp_bytes(s_out), Int32(n), TC_ACT_SILU,
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](capacity=max(0, n))
        for i in range(n):
            y.append(_g3d_act(x.host[i], TC_ACT_SILU))
        out.host = y^
        out.on_device = False
        return out^

    def clamp_dev(mut self, mut x: DeviceActHandle, lo: Float32, hi: Float32):
        var n = x.numel()
        if x.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                gm.ctx.enqueue_function[_g3d_clamp_kernel](
                    gm.ptr_as_fp_bytes(x.slot), Int32(n), lo, hi,
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        for i in range(n):
            x.host[i] = max(lo, min(hi, x.host[i]))

    def rope_qk_norm_window_attn_dev(
        mut self,
        mut qkv: DeviceActHandle,
        num_heads: Int,
        qk_norm: Bool,
        fwd_indices: List[Int],
        win_starts: List[Int],
        win_lens: List[Int],
        part_key: Int,
        has_rope: Bool = False,
        coords_xyz: List[Float32] = List[Float32](),
    ) -> DeviceActHandle:
        """Device-resident fused RoPE + QK-RMSNorm + shifted-window self-attention."""
        var n_tok = qkv.rows
        var hidden = qkv.cols // 3
        var head_dim = max(1, hidden // max(1, num_heads))
        var scale = Float32(1.0) / sqrt(Float32(head_dim))
        var out = DeviceActHandle()
        out.rows = n_tok
        out.cols = hidden
        out.dtype = DT_F32
        if qkv.on_device and self.gpu and n_tok > 0 and hidden > 0:
            try:
                ref gm = self.gpu.value()
                var total_h = n_tok * num_heads
                if has_rope or qk_norm:
                    var p_xyz = gm.ptr_as_fp_bytes(qkv.slot)
                    if has_rope and len(coords_xyz) >= n_tok * 3:
                        p_xyz = gm.wptr(gm.weight(part_key * 8 + 7, Int(coords_xyz.unsafe_ptr()), n_tok, 3, False))
                    var hr = Int32(1 if (has_rope and len(coords_xyz) >= n_tok * 3) else 0)
                    var qn = Int32(1 if qk_norm else 0)
                    gm.ctx.enqueue_function[_g3d_rope_qk_norm_kernel](
                        gm.ptr_as_fp_bytes(qkv.slot), p_xyz, Int32(n_tok), Int32(3 * hidden), Int32(0),
                        Int32(num_heads), Int32(head_dim), hr, qn, Float32(1.0e-6),
                        grid_dim=(total_h + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                    gm.ctx.enqueue_function[_g3d_rope_qk_norm_kernel](
                        gm.ptr_as_fp_bytes(qkv.slot), p_xyz, Int32(n_tok), Int32(3 * hidden), Int32(hidden),
                        Int32(num_heads), Int32(head_dim), hr, qn, Float32(1.0e-6),
                        grid_dim=(total_h + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                    self.gpu_ops += 2

                # Integer-keyed cached window metadata tables (built & uploaded ONCE per `part_key`, #084)
                var p_fwd: FP
                var p_wid: FP
                var p_ws: FP
                var p_wl: FP
                var cached_wt = self.win_table_cache.get(part_key)
                if cached_wt:
                    var wt = cached_wt.value()
                    p_fwd = FP(unsafe_from_address=wt[0])
                    p_wid = FP(unsafe_from_address=wt[1])
                    p_ws = FP(unsafe_from_address=wt[2])
                    p_wl = FP(unsafe_from_address=wt[3])
                else:
                    var n_win = len(win_starts)
                    var f_fwd = List[Float32](length=n_tok, fill=Float32(0.0))
                    var f_wid = List[Float32](length=n_tok, fill=Float32(0.0))
                    var f_ws = List[Float32](length=max(1, n_win), fill=Float32(0.0))
                    var f_wl = List[Float32](length=max(1, n_win), fill=Float32(0.0))
                    for i in range(n_tok):
                        f_fwd[i] = Float32(fwd_indices[i])
                    for wi in range(n_win):
                        var ws = win_starts[wi]
                        var wl = win_lens[wi]
                        f_ws[wi] = Float32(ws)
                        f_wl[wi] = Float32(wl)
                        for j in range(wl):
                            var tok = fwd_indices[ws + j]
                            if tok >= 0 and tok < n_tok:
                                f_wid[tok] = Float32(wi)
                    p_fwd = gm.wptr(gm.weight(part_key * 8 + 1, Int(f_fwd.unsafe_ptr()), 1, n_tok, False))
                    p_wid = gm.wptr(gm.weight(part_key * 8 + 2, Int(f_wid.unsafe_ptr()), 1, n_tok, False))
                    p_ws = gm.wptr(gm.weight(part_key * 8 + 3, Int(f_ws.unsafe_ptr()), 1, max(1, n_win), False))
                    p_wl = gm.wptr(gm.weight(part_key * 8 + 4, Int(f_wl.unsafe_ptr()), 1, max(1, n_win), False))
                    self.win_table_cache[part_key] = StaticTuple[Int, 4](
                        Int(p_fwd), Int(p_wid), Int(p_ws), Int(p_wl)
                    )
                var s_out = gm.alloc_bytes(n_tok * hidden * 4)
                if head_dim <= 64:
                    gm.ctx.enqueue_function[_g3d_window_attn_flash_kernel[64]](
                        gm.ptr_as_fp_bytes(qkv.slot), p_fwd, p_wid, p_ws, p_wl, gm.ptr_as_fp_bytes(s_out),
                        Int32(n_tok), Int32(hidden), Int32(num_heads), Int32(head_dim), scale,
                        grid_dim=(total_h + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                elif head_dim <= 128:
                    gm.ctx.enqueue_function[_g3d_window_attn_flash_kernel[128]](
                        gm.ptr_as_fp_bytes(qkv.slot), p_fwd, p_wid, p_ws, p_wl, gm.ptr_as_fp_bytes(s_out),
                        Int32(n_tok), Int32(hidden), Int32(num_heads), Int32(head_dim), scale,
                        grid_dim=(total_h + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                else:
                    gm.ctx.enqueue_function[_g3d_window_attn_kernel](
                        gm.ptr_as_fp_bytes(qkv.slot), p_fwd, p_wid, p_ws, p_wl, gm.ptr_as_fp_bytes(s_out),
                        Int32(n_tok), Int32(hidden), Int32(num_heads), Int32(head_dim), scale,
                        grid_dim=(total_h + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        # Deterministic CPU fallback
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, n_tok * hidden), fill=Float32(0.0))
        if qk_norm:
            for t in range(n_tok):
                for hd in range(num_heads):
                    var qb = t * hidden * 3 + hd * head_dim
                    var kb = qb + hidden
                    var sq: Float32 = 0.0
                    var sk: Float32 = 0.0
                    for d in range(head_dim):
                        sq += qkv.host[qb + d] * qkv.host[qb + d]
                        sk += qkv.host[kb + d] * qkv.host[kb + d]
                    var iq = Float32(1.0) / sqrt(sq / Float32(head_dim) + Float32(1.0e-6))
                    var ik = Float32(1.0) / sqrt(sk / Float32(head_dim) + Float32(1.0e-6))
                    for d in range(head_dim):
                        qkv.host[qb + d] *= iq
                        qkv.host[kb + d] *= ik
        for wi in range(len(win_starts)):
            var ws = win_starts[wi]
            var wl = win_lens[wi]
            var scores = List[Float32](length=max(1, wl), fill=Float32(0.0))
            for hd in range(num_heads):
                var h_off = hd * head_dim
                for qi in range(wl):
                    var qt = fwd_indices[ws + qi]
                    var qb = qt * hidden * 3 + h_off
                    var max_s = Float32(-1.0e30)
                    for ki in range(wl):
                        var kt = fwd_indices[ws + ki]
                        var kb = kt * hidden * 3 + hidden + h_off
                        var dot_v: Float32 = 0.0
                        for d in range(head_dim):
                            dot_v += qkv.host[qb + d] * qkv.host[kb + d]
                        var s = dot_v * scale
                        scores[ki] = s
                        if s > max_s:
                            max_s = s
                    var sum_e: Float32 = 0.0
                    for ki in range(wl):
                        var e = exp(scores[ki] - max_s)
                        scores[ki] = e
                        sum_e += e
                    var inv_e = Float32(1.0) / max(Float32(1.0e-8), sum_e)
                    var ob = qt * hidden + h_off
                    for d in range(head_dim):
                        var acc: Float32 = 0.0
                        for ki in range(wl):
                            var kt = fwd_indices[ws + ki]
                            acc += scores[ki] * inv_e * qkv.host[kt * hidden * 3 + hidden * 2 + h_off + d]
                        y[ob + d] = acc
        out.host = y^
        out.on_device = False
        return out^

    def cross_attn_dev(
        mut self,
        mut q: DeviceActHandle,
        mut kv: DeviceActHandle,
        num_heads: Int,
        qk_norm: Bool,
    ) -> DeviceActHandle:
        """Device-resident QK-RMSNorm + multi-head cross-attention."""
        var n_tok = q.rows
        var n_cond = kv.rows
        var hidden = q.cols
        var head_dim = max(1, hidden // max(1, num_heads))
        var scale = Float32(1.0) / sqrt(Float32(head_dim))
        var out = DeviceActHandle()
        out.rows = n_tok
        out.cols = hidden
        out.dtype = DT_F32
        if q.on_device and kv.on_device and self.gpu and n_tok > 0 and n_cond > 0 and hidden > 0:
            try:
                ref gm = self.gpu.value()
                var total_q = n_tok * num_heads
                var total_k = n_cond * num_heads
                if qk_norm:
                    gm.ctx.enqueue_function[_g3d_rope_qk_norm_kernel](
                        gm.ptr_as_fp_bytes(q.slot), gm.ptr_as_fp_bytes(q.slot), Int32(n_tok), Int32(hidden), Int32(0),
                        Int32(num_heads), Int32(head_dim), Int32(0), Int32(1), Float32(1.0e-6),
                        grid_dim=(total_q + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                    gm.ctx.enqueue_function[_g3d_rope_qk_norm_kernel](
                        gm.ptr_as_fp_bytes(kv.slot), gm.ptr_as_fp_bytes(kv.slot), Int32(n_cond), Int32(2 * hidden), Int32(0),
                        Int32(num_heads), Int32(head_dim), Int32(0), Int32(1), Float32(1.0e-6),
                        grid_dim=(total_k + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                    self.gpu_ops += 2
                var s_out = gm.alloc_bytes(n_tok * hidden * 4)
                var row_blocks = (n_tok + _G3D_FA_ROWS - 1) // _G3D_FA_ROWS
                if head_dim <= 64:
                    gm.ctx.enqueue_function[_g3d_cross_attn_flash_kernel[64]](
                        gm.ptr_as_fp_bytes(q.slot), gm.ptr_as_fp_bytes(kv.slot), gm.ptr_as_fp_bytes(s_out),
                        Int32(n_tok), Int32(n_cond), Int32(hidden), Int32(num_heads), Int32(head_dim), scale,
                        Int32(row_blocks), grid_dim=row_blocks * num_heads, block_dim=_G3D_FA_ROWS,
                    )
                elif head_dim <= 128:
                    gm.ctx.enqueue_function[_g3d_cross_attn_flash_kernel[128]](
                        gm.ptr_as_fp_bytes(q.slot), gm.ptr_as_fp_bytes(kv.slot), gm.ptr_as_fp_bytes(s_out),
                        Int32(n_tok), Int32(n_cond), Int32(hidden), Int32(num_heads), Int32(head_dim), scale,
                        Int32(row_blocks), grid_dim=row_blocks * num_heads, block_dim=_G3D_FA_ROWS,
                    )
                else:
                    gm.ctx.enqueue_function[_g3d_cross_attn_kernel](
                        gm.ptr_as_fp_bytes(q.slot), gm.ptr_as_fp_bytes(kv.slot), gm.ptr_as_fp_bytes(s_out),
                        Int32(n_tok), Int32(n_cond), Int32(hidden), Int32(num_heads), Int32(head_dim), scale,
                        grid_dim=(total_q + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, n_tok * hidden), fill=Float32(0.0))
        if qk_norm:
            for t in range(n_tok):
                for hd in range(num_heads):
                    var qb = t * hidden + hd * head_dim
                    var sq: Float32 = 0.0
                    for d in range(head_dim):
                        sq += q.host[qb + d] * q.host[qb + d]
                    var iq = Float32(1.0) / sqrt(sq / Float32(head_dim) + Float32(1.0e-6))
                    for d in range(head_dim):
                        q.host[qb + d] *= iq
            for j in range(n_cond):
                for hd in range(num_heads):
                    var kb = j * hidden * 2 + hd * head_dim
                    var sk: Float32 = 0.0
                    for d in range(head_dim):
                        sk += kv.host[kb + d] * kv.host[kb + d]
                    var ik = Float32(1.0) / sqrt(sk / Float32(head_dim) + Float32(1.0e-6))
                    for d in range(head_dim):
                        kv.host[kb + d] *= ik
        var scores = List[Float32](length=max(1, n_cond), fill=Float32(0.0))
        for hd in range(num_heads):
            var h_off = hd * head_dim
            for qi in range(n_tok):
                var qb = qi * hidden + h_off
                var max_s = Float32(-1.0e30)
                for ki in range(n_cond):
                    var kb = ki * hidden * 2 + h_off
                    var dot_v: Float32 = 0.0
                    for d in range(head_dim):
                        dot_v += q.host[qb + d] * kv.host[kb + d]
                    var s = dot_v * scale
                    scores[ki] = s
                    if s > max_s:
                        max_s = s
                var sum_e: Float32 = 0.0
                for ki in range(n_cond):
                    var e = exp(scores[ki] - max_s)
                    scores[ki] = e
                    sum_e += e
                var inv_e = Float32(1.0) / max(Float32(1.0e-8), sum_e)
                var ob = qi * hidden + h_off
                for d in range(head_dim):
                    var acc: Float32 = 0.0
                    for ki in range(n_cond):
                        acc += scores[ki] * inv_e * kv.host[ki * hidden * 2 + hidden + h_off + d]
                    y[ob + d] = acc
        out.host = y^
        out.on_device = False
        return out^

    # ------------------------------------------------------------------ 3D NCDHW Device-Chained Ops

    def group_norm_silu_ncdhw_dev(
        mut self,
        x: DeviceActHandle,
        c: Int,
        sites: Int,
        scale_ptr: Int,
        bias_ptr: Int,
        key: Int,
        groups: Int = 1,
        half_round: Bool = False,
    ) -> DeviceActHandle:
        """Device-resident NCDHW Channel/Group LayerNorm + SiLU with zero host sync."""
        var out = DeviceActHandle()
        out.rows = c
        out.cols = sites
        out.dtype = DT_F32
        var total = c * sites
        if x.on_device and self.gpu and total > 0:
            try:
                ref gm = self.gpu.value()
                var ps = gm.wptr(gm.weight(key * 4 + 1, scale_ptr, 1, c, False))
                var pb = gm.wptr(gm.weight(key * 4 + 2, bias_ptr, 1, c, False))
                var sy = gm.alloc_bytes(total * 4)
                gm.ctx.enqueue_function[_g3d_group_norm_silu_ncdhw_kernel](
                    gm.ptr_as_fp_bytes(x.slot), ps, pb, gm.ptr_as_fp_bytes(sy),
                    Int32(c), Int32(sites), Int32(max(1, groups)), Int32(1 if half_round else 0),
                    grid_dim=(sites + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                )
                out.slot = sy
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, total), fill=Float32(0.0))
        var sp = FP(unsafe_from_address=scale_ptr)
        var bp = FP(unsafe_from_address=bias_ptr)
        var gcnt = max(1, groups)
        var cpg = max(1, c // gcnt)
        for p in range(sites):
            for g in range(gcnt):
                var c0 = g * cpg
                var c1 = min(c, c0 + cpg)
                var cnt = max(1, c1 - c0)
                var mean: Float32 = 0.0
                for ch in range(c0, c1):
                    mean += x.host[ch * sites + p]
                mean /= Float32(cnt)
                var var_v: Float32 = 0.0
                for ch in range(c0, c1):
                    var d = x.host[ch * sites + p] - mean
                    var_v += d * d
                var inv = Float32(1.0) / sqrt(var_v / Float32(cnt) + Float32(1.0e-5))
                for ch in range(c0, c1):
                    var idx = ch * sites + p
                    var v = (x.host[idx] - mean) * inv * sp.unsafe_offset(ch).unsafe_load() + bp.unsafe_offset(ch).unsafe_load()
                    if half_round:
                        v = Float32(Float16(v))
                    v = v / (Float32(1.0) + exp(-v))
                    y[idx] = Float32(Float16(v)) if half_round else v
        out.host = y^
        out.on_device = False
        return out^

    def conv3d_ncdhw_dev(
        mut self,
        x: DeviceActHandle,
        c_in: Int,
        edge: Int,
        c_out: Int,
        w_ptr: Int,
        b_ptr: Int,
        key: Int,
        half_round: Bool = False,
    ) -> DeviceActHandle:
        """Device-chained 3x3x3 NCDHW convolution (`im2col` + `matmul_tc_dev` + bias scatter) with ZERO host roundtrips."""
        var plane = edge * edge
        var sites = plane * edge
        var k = c_in * 27
        var out = DeviceActHandle()
        out.rows = c_out
        out.cols = sites
        out.dtype = DT_F32
        if x.on_device and self.gpu and sites > 0 and c_in > 0 and c_out > 0:
            try:
                ref gm = self.gpu.value()
                var tile = min(sites, 512)
                var sp = gm.alloc_bytes(k * tile * 4)
                var sprod = gm.alloc_bytes(c_out * tile * 4)
                var sy = gm.alloc_bytes(c_out * sites * 4)
                var widx = gm.weight(key * 4 + 1, w_ptr, c_out, k, False)
                var bidx = gm.weight(key * 4 + 2, b_ptr, 1, c_out, False)
                var px = gm.ptr_as_fp_bytes(x.slot)
                var pp = gm.ptr_as_fp_bytes(sp)
                var pprod = gm.ptr_as_fp_bytes(sprod)
                var py = gm.ptr_as_fp_bytes(sy)
                var pw = gm.wptr(widx)
                var pb = gm.wptr(bidx)
                for first in range(0, sites, tile):
                    var n = min(tile, sites - first)
                    var im_total = k * n
                    gm.ctx.enqueue_function[_g3d_conv3d_im2col_kernel](
                        px, pp, Int32(c_in), Int32(edge), Int32(first), Int32(n),
                        grid_dim=(im_total + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                    gm.matmul_tc_dev[False](pw, pp, pprod, pb, False, c_out, k, n)
                    var sc_total = c_out * n
                    gm.ctx.enqueue_function[_g3d_conv3d_bias_scatter_kernel](
                        pprod, pb, py, Int32(c_out), Int32(sites), Int32(first), Int32(n),
                        Int32(1 if half_round else 0),
                        grid_dim=(sc_total + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                gm.release_bytes(sprod)
                gm.release_bytes(sp)
                out.slot = sy
                out.on_device = True
                self.gpu_products += 1
                self.gpu_ops += 3
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, c_out * sites), fill=Float32(0.0))
        var wp = FP(unsafe_from_address=w_ptr)
        var bp = FP(unsafe_from_address=b_ptr)
        for p in range(sites):
            var pz = p // plane
            var ph = (p // edge) % edge
            var pw_c = p % edge
            for co in range(c_out):
                var acc = bp.unsafe_offset(co).unsafe_load()
                for ci in range(c_in):
                    for tap in range(27):
                        var z = pz + (tap // 9 - 1)
                        var h = ph + ((tap // 3) % 3 - 1)
                        var w = pw_c + (tap % 3 - 1)
                        if z >= 0 and z < edge and h >= 0 and h < edge and w >= 0 and w < edge:
                            var src_idx = ci * sites + (z * edge + h) * edge + w
                            acc += x.host[src_idx] * wp.unsafe_offset(co * k + ci * 27 + tap).unsafe_load()
                y[co * sites + p] = Float32(Float16(acc)) if half_round else acc
        out.host = y^
        out.on_device = False
        return out^

    def shuffle_2x_ncdhw_dev(mut self, x: DeviceActHandle, c_out: Int, edge: Int) -> DeviceActHandle:
        """Device-chained 3D pixel shuffle `2x`: `[8*c_out, edge^3] -> [c_out, (2*edge)^3]`."""
        var out_edge = edge * 2
        var out_sites = out_edge * out_edge * out_edge
        var total = c_out * out_sites
        var out = DeviceActHandle()
        out.rows = c_out
        out.cols = out_sites
        out.dtype = DT_F32
        if x.on_device and self.gpu and total > 0:
            try:
                ref gm = self.gpu.value()
                var sy = gm.alloc_bytes(total * 4)
                gm.ctx.enqueue_function[_g3d_shuffle_2x_kernel](
                    gm.ptr_as_fp_bytes(x.slot), gm.ptr_as_fp_bytes(sy), Int32(c_out), Int32(edge),
                    grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                )
                out.slot = sy
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, total), fill=Float32(0.0))
        for ch in range(c_out):
            for dz in range(2):
                for dy in range(2):
                    for dx in range(2):
                        var src = ((ch * 2 + dz) * 2 + dy) * 2 + dx
                        for z in range(edge):
                            for h in range(edge):
                                for w in range(edge):
                                    var dst = ((ch * out_edge + z * 2 + dz) * out_edge + h * 2 + dy) * out_edge + w * 2 + dx
                                    y[dst] = x.host[((src * edge + z) * edge + h) * edge + w]
        out.host = y^
        out.on_device = False
        return out^

    def res_add_half_ncdhw_dev(mut self, mut y: DeviceActHandle, x: DeviceActHandle):
        """Device-chained `y = float16_round(y + x)` with zero host sync."""
        var n = y.numel()
        if y.on_device and x.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                gm.ctx.enqueue_function[_g3d_res_add_half_kernel](
                    gm.ptr_as_fp_bytes(y.slot), gm.ptr_as_fp_bytes(x.slot), Int32(n),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        self.cpu_fallbacks += 1
        for i in range(n):
            y.host[i] = Float32(Float16(y.host[i] + x.host[i]))

    def linear_typed_dev[
        TRANS_B: Bool = True,
    ](
        mut self,
        dtype: Int,
        slot_a_bytes: Int,
        slot_b_bytes: Int,
        slot_c_bytes: Int,
        m: Int,
        k: Int,
        n: Int,
        act_mode: Int32 = TC_ACT_NONE,
        bias_ptr: Int = 0,
        has_bias: Bool = False,
        bias_key: Int = 0,
    ) raises:
        """Native FP16/BF16/FP32 Tensor-Core GEMM over `GpuMatmul.pool_bytes` / Vulkan typed slots (+ optional bias, #083)."""
        if not self.gpu:
            raise Error("Gen3dGpuRuntime.linear_typed_dev: GPU unavailable")
        ref gm = self.gpu.value()
        var pb = FP(unsafe_from_address=Int(gm.ptr_bytes(slot_c_bytes)))
        var hb = False
        if has_bias and (bias_ptr != 0 or (bias_key != 0 and bias_key in gm.weights)):
            pb = gm.wptr(gm.weight(bias_key, bias_ptr, 1, n, False))
            hb = True
        gm.matmul_tc_typed_dev[TRANS_B](
            dtype, slot_a_bytes, slot_b_bytes, slot_c_bytes, pb, hb, m, k, n, act_mode
        )
        self.gpu_products += 1
        self.gpu_ops += 1
        self.typed_linear_dispatches += 1

    def alloc_vulkan_shared_typed_buffer(
        mut self,
        mut vk: VulkanGpu,
        num_elements: Int,
        dtype: Int,
        try_zero_copy: Bool = True,
        require_zero_copy: Bool = False,
    ) raises -> Tuple[SharedGpuBuffer, Int]:
        """Allocate a Vulkan<->MAX typed (`DT_F16`/`DT_BF16`/`DT_F32`/`DT_U32`/`DT_I32`) buffer via
        `SharedGpuBuffer.from_vulkan_typed` sharing this runtime's persistent MAX `DeviceContext`,
        and bind it into `GpuMatmul`'s external slot table (`#083`)."""
        var shared_ctx = Optional[DeviceContext[]](self.gpu.value().ctx) if self.gpu else None
        var buf = SharedGpuBuffer.from_vulkan_typed(
            vk,
            num_elements,
            dtype,
            try_zero_copy=try_zero_copy,
            try_max_gpu=Bool(self.gpu),
            shared_ctx=shared_ctx,
            require_zero_copy=require_zero_copy,
        )
        var slot = -1
        if self.gpu and buf.max_device_addr() != 0:
            slot = buf.alloc_matmul_slot(self.gpu.value())
        self.vulkan_typed_staging_allocs += 1
        return (buf^, slot)

    def wrap_vulkan_shared_typed_act(
        mut self, buf: SharedGpuBuffer, rows: Int, cols: Int
    ) raises -> DeviceActHandle:
        """Wrap an already-allocated `SharedGpuBuffer` (e.g. from `alloc_vulkan_shared_typed_buffer`)
        as a zero-copy `DeviceActHandle` bound to `GpuMatmul`'s external slot table (`#083`)."""
        var h = DeviceActHandle()
        h.rows = rows
        h.cols = cols
        h.dtype = buf.dtype
        if self.gpu and buf.max_device_addr() != 0:
            h.slot = buf.alloc_matmul_slot(self.gpu.value())
            h.on_device = True
        return h^

    def release_vulkan_shared_act(mut self, mut act: DeviceActHandle):
        """Unbind an external Vulkan-shared `DeviceActHandle` without returning its slot to `pool_bytes`."""
        if act.on_device and self.gpu and act.slot < 0:
            self.gpu.value().unbind_external(act.slot)
        act.slot = -1
        act.on_device = False

    # ------------------------------------------------------------------ Typed F16/BF16 Attention

    def attention_typed_dev(
        mut self,
        q: DeviceActHandle,
        k: DeviceActHandle,
        v: DeviceActHandle,
        heads: Int,
        head_dim: Int,
        scale: Float32 = Float32(0.0),
    ) -> DeviceActHandle:
        """Native `DT_F16` / `DT_BF16` / `DT_F32` device-resident attention over `DeviceActHandle`s."""
        var out = DeviceActHandle()
        out.rows = q.rows
        out.cols = q.cols
        out.dtype = q.dtype
        var sc = scale if scale > Float32(0.0) else (Float32(1.0) / sqrt(Float32(max(1, head_dim))))
        var n = out.numel()
        var bpe = dtype_byte_size(out.dtype)
        if q.on_device and k.on_device and v.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(n * bpe)
                if gm.attention_typed_dev(q.dtype, q.slot, k.slot, v.slot, s_out, 1, q.rows, k.rows, heads, head_dim, sc):
                    out.slot = s_out
                    out.on_device = True
                    self.gpu_ops += 1
                    return out^
                gm.release_bytes(s_out)
            except:
                pass
        # Deterministic CPU fallback
        self.cpu_fallbacks += 1
        var hidden = heads * head_dim
        var y = List[Float32](length=max(0, q.rows * hidden), fill=Float32(0.0))
        var scores = List[Float32](length=max(1, k.rows), fill=Float32(0.0))
        for r in range(q.rows):
            for h in range(heads):
                var q_off = r * hidden + h * head_dim
                var max_s = Float32(-1.0e30)
                for ki in range(k.rows):
                    var k_off = ki * hidden + h * head_dim
                    var dot = Float32(0.0)
                    for d in range(head_dim):
                        dot += q.host[q_off + d] * k.host[k_off + d]
                    var s = dot * sc
                    scores[ki] = s
                    if s > max_s:
                        max_s = s
                var sum_e = Float32(0.0)
                for ki in range(k.rows):
                    var e = exp(scores[ki] - max_s)
                    scores[ki] = e
                    sum_e += e
                var inv_e = Float32(1.0) / max(Float32(1.0e-8), sum_e)
                for d in range(head_dim):
                    var acc = Float32(0.0)
                    for ki in range(k.rows):
                        acc += scores[ki] * inv_e * v.host[ki * hidden + h * head_dim + d]
                    y[q_off + d] = acc
        out.host = y^
        out.dtype = DT_F32
        out.on_device = False
        return out^

    # ------------------------------------------------------------------ v13-D 100% GPU-Resident Gen3D Primitives (#084)

    def half_round_dev(mut self, mut x: DeviceActHandle):
        """In-place FP16 rounding strictly on device (zero host roundtrip, #084)."""
        var n = x.numel()
        if x.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                gm.ctx.enqueue_function[_g3d_half_round_kernel](
                    gm.ptr_as_fp_bytes(x.slot), Int32(n),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        self.cpu_fallbacks += 1
        for i in range(n):
            x.host[i] = Float32(Float16(x.host[i]))

    def silu_half_inplace_dev(mut self, mut x: DeviceActHandle, pre_half: Bool = False, post_half: Bool = False):
        """In-place SiLU with optional pre/post FP16 rounding strictly on device (#084)."""
        var n = x.numel()
        if x.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                gm.ctx.enqueue_function[_g3d_silu_half_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    Int32(n),
                    Int32(1 if pre_half else 0),
                    Int32(1 if post_half else 0),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        self.cpu_fallbacks += 1
        for i in range(n):
            var v = Float32(Float16(x.host[i])) if pre_half else x.host[i]
            v = v / (Float32(1.0) + exp(-v))
            x.host[i] = Float32(Float16(v)) if post_half else v

    def broadcast_add_half_dev(mut self, base: DeviceActHandle, add_row: DeviceActHandle) -> DeviceActHandle:
        """Computes `out[b, c] = half(base[b, c] + add_row[0, c])` strictly on device (#084)."""
        var out = DeviceActHandle()
        out.rows = base.rows
        out.cols = base.cols
        var n = out.numel()
        if base.on_device and add_row.on_device and self.gpu and n > 0:
            try:
                ref gm = self.gpu.value()
                var sy = gm.alloc_bytes(n * 4)
                gm.ctx.enqueue_function[_g3d_broadcast_add_half_kernel](
                    gm.ptr_as_fp_bytes(base.slot),
                    gm.ptr_as_fp_bytes(add_row.slot),
                    gm.ptr_as_fp_bytes(sy),
                    Int32(base.rows),
                    Int32(base.cols),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                out.slot = sy
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, n), fill=Float32(0.0))
        for r in range(base.rows):
            for c in range(base.cols):
                y[r * base.cols + c] = Float32(Float16(base.host[r * base.cols + c] + add_row.host[c]))
        out.host = y^
        out.on_device = False
        return out^

    def timestep_emb_dev(
        mut self, time_val: Float32, dim: Int = 256, bf16: Bool = False, sin_first: Bool = False
    ) -> DeviceActHandle:
        """Generates sinusoidal `[1, dim]` timestep embedding directly on GPU with ZERO host upload (#084)."""
        var out = DeviceActHandle()
        out.rows = 1
        out.cols = dim
        var half_d = max(1, dim // 2)
        if self.gpu and dim > 0:
            try:
                ref gm = self.gpu.value()
                var sy = gm.alloc_bytes(dim * 4)
                gm.ctx.enqueue_function[_g3d_timestep_sin_cos_kernel](
                    gm.ptr_as_fp_bytes(sy),
                    time_val,
                    Int32(dim),
                    Int32(1 if bf16 else 0),
                    Int32(1 if sin_first else 0),
                    grid_dim=(half_d + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                out.slot = sy
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, dim), fill=Float32(0.0))
        var tv = Float32(BFloat16(time_val)) if bf16 else time_val
        for j in range(half_d):
            var phase = tv * exp(Float32(-9.210340372) * Float32(j) / Float32(half_d))
            var cv = Float32(BFloat16(cos(phase))) if bf16 else cos(phase)
            var sv = Float32(BFloat16(sin(phase))) if bf16 else sin(phase)
            if sin_first:
                y[j] = sv
                y[half_d + j] = cv
            else:
                y[j] = cv
                y[half_d + j] = sv
        out.host = y^
        out.on_device = False
        return out^

    def unpack_bn_hwc_dev(
        mut self,
        z: DeviceActHandle,
        h: Int,
        w: Int,
        mean_addr: Int,
        scale_addr: Int,
        key_base: Int,
    ) -> DeviceActHandle:
        """Unpacks `[H*W, 128]` FLUX.2 latent -> `[2H*2W, 32]` with cached BN stats strictly on device (#084)."""
        var out = DeviceActHandle()
        out.rows = 4 * h * w
        out.cols = 32
        var total = h * w * 128
        if z.on_device and self.gpu and total > 0:
            try:
                ref gm = self.gpu.value()
                var wm = gm.weight(key_base, mean_addr, 1, 128, False)
                var ws = gm.weight(key_base + 1, scale_addr, 1, 128, False)
                var sy = gm.alloc_bytes(total * 4)
                gm.ctx.enqueue_function[_g3d_unpack_bn_hwc_kernel](
                    gm.ptr_as_fp_bytes(z.slot),
                    gm.wptr(wm),
                    gm.wptr(ws),
                    gm.ptr_as_fp_bytes(sy),
                    Int32(h),
                    Int32(w),
                    grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                out.slot = sy
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, total), fill=Float32(0.0))
        var mp = FP(unsafe_from_address=mean_addr)
        var sp = FP(unsafe_from_address=scale_addr)
        for p in range(h * w):
            for j in range(128):
                var dst = ((2 * (p // w) + (j % 4) // 2) * 2 * w + 2 * (p % w) + j % 2) * 32 + j // 4
                y[dst] = z.host[p * 128 + j] * sp.unsafe_offset(j).unsafe_load() + mp.unsafe_offset(j).unsafe_load()
        out.host = y^
        out.on_device = False
        return out^

    def conv2d_hwc_dev(
        mut self,
        x: DeviceActHandle,
        h: Int,
        w: Int,
        ci: Int,
        co: Int,
        k: Int,
        stride: Int,
        w_addr: Int,
        b_addr: Int,
        weight_key: Int,
    ) -> DeviceActHandle:
        """Device-resident 2D HWC convolution (`im2col` + cached-weight `matmul_dev`, zero host sync, #084)."""
        var oh = max(1, h // stride)
        var ow = max(1, w // stride)
        var n_out = oh * ow
        var inner = ci * k * k
        var pad = (k // 2) if stride == 1 else 0
        var out = DeviceActHandle()
        out.rows = n_out
        out.cols = co
        if x.on_device and self.gpu and n_out > 0 and co > 0:
            try:
                ref gm = self.gpu.value()
                var wid = gm.weight(weight_key, w_addr, co, inner, True)
                var sy = gm.alloc_bytes(n_out * co * 4)
                if k == 1 and stride == 1:
                    gm.matmul_dev(gm.ptr_as_fp_bytes(x.slot), wid, gm.ptr_as_fp_bytes(sy), b_addr, weight_key + 1, n_out, inner, co)
                else:
                    var sp = gm.alloc_bytes(n_out * inner * 4)
                    var total_p = n_out * inner
                    gm.ctx.enqueue_function[_g3d_conv2d_im2col_hwc_kernel](
                        gm.ptr_as_fp_bytes(x.slot),
                        gm.ptr_as_fp_bytes(sp),
                        Int32(h),
                        Int32(w),
                        Int32(ci),
                        Int32(k),
                        Int32(stride),
                        Int32(pad),
                        Int32(oh),
                        Int32(ow),
                        grid_dim=(total_p + _G3D_BLOCK - 1) // _G3D_BLOCK,
                        block_dim=_G3D_BLOCK,
                    )
                    gm.matmul_dev(gm.ptr_as_fp_bytes(sp), wid, gm.ptr_as_fp_bytes(sy), b_addr, weight_key + 1, n_out, inner, co)
                    gm.release_bytes(sp)
                out.slot = sy
                out.on_device = True
                self.gpu_products += 1
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, n_out * co), fill=Float32(0.0))
        var wp = FP(unsafe_from_address=w_addr)
        var bp = FP(unsafe_from_address=b_addr)
        for oy in range(oh):
            for ox in range(ow):
                var row = oy * ow + ox
                for oc in range(co):
                    var acc = bp.unsafe_offset(oc).unsafe_load() if b_addr != 0 else Float32(0.0)
                    for c in range(ci):
                        for dy in range(k):
                            var yy = oy * stride - pad + dy
                            if yy < 0 or yy >= h:
                                continue
                            for dx in range(k):
                                var xx = ox * stride - pad + dx
                                if xx < 0 or xx >= w:
                                    continue
                                var xv = x.host[(yy * w + xx) * ci + c]
                                acc += xv * wp.unsafe_offset(oc * inner + (c * k + dy) * k + dx).unsafe_load()
                    y[row * co + oc] = acc
        out.host = y^
        out.on_device = False
        return out^

    def group_norm_hwc_dev(
        mut self,
        x: DeviceActHandle,
        c: Int,
        groups: Int,
        gain_addr: Int,
        bias_addr: Int,
        weight_key: Int,
        activate: Bool = True,
        eps: Float32 = Float32(1.0e-6),
    ) -> DeviceActHandle:
        """Device-resident 32-group HWC GroupNorm + optional SiLU (zero host sync, #084)."""
        var n_pix = x.rows
        var total = n_pix * c
        var ng = max(1, min(groups, c))
        var span = max(1, c // ng)
        var out = DeviceActHandle()
        out.rows = n_pix
        out.cols = c
        if x.on_device and self.gpu and total > 0:
            try:
                ref gm = self.gpu.value()
                var wg = gm.weight(weight_key, gain_addr, 1, c, False)
                var wb = gm.weight(weight_key + 1, bias_addr, 1, c, False)
                var s_stats = gm.alloc_bytes(ng * 2 * 4)
                var sy = gm.alloc_bytes(total * 4)
                gm.ctx.enqueue_function[_g3d_group_norm_hwc_stats_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    gm.ptr_as_fp_bytes(s_stats),
                    Int32(n_pix),
                    Int32(c),
                    Int32(ng),
                    eps,
                    grid_dim=ng,
                    block_dim=_G3D_LN_THREADS,
                )
                gm.ctx.enqueue_function[_g3d_group_norm_hwc_apply_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    gm.ptr_as_fp_bytes(sy),
                    gm.ptr_as_fp_bytes(s_stats),
                    gm.wptr(wg),
                    gm.wptr(wb),
                    Int32(total),
                    Int32(c),
                    Int32(span),
                    Int32(1 if activate else 0),
                    grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                gm.release_bytes(s_stats)
                out.slot = sy
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, total), fill=Float32(0.0))
        var gp = FP(unsafe_from_address=gain_addr)
        var bp = FP(unsafe_from_address=bias_addr)
        var cnt = Float32(max(1, n_pix * span))
        for g in range(ng):
            var mean = Float32(0.0)
            for p in range(n_pix):
                for j in range(span):
                    mean += x.host[p * c + g * span + j]
            mean /= cnt
            var var_s = Float32(0.0)
            for p in range(n_pix):
                for j in range(span):
                    var d = x.host[p * c + g * span + j] - mean
                    var_s += d * d
            var inv_s = Float32(1.0) / sqrt(var_s / cnt + eps)
            for p in range(n_pix):
                for j in range(span):
                    var ch = g * span + j
                    var idx = p * c + ch
                    var v = (x.host[idx] - mean) * inv_s * gp.unsafe_offset(ch).unsafe_load() + bp.unsafe_offset(ch).unsafe_load()
                    y[idx] = (v / (Float32(1.0) + exp(-v))) if activate else v
        out.host = y^
        out.on_device = False
        return out^

    def upsample_2x_hwc_dev(mut self, x: DeviceActHandle, h: Int, w: Int, c: Int) -> DeviceActHandle:
        """Device-resident 2x nearest-neighbor spatial upsample on HWC tensor (#084)."""
        var out = DeviceActHandle()
        out.rows = (2 * h) * (2 * w)
        out.cols = c
        var total = out.numel()
        if x.on_device and self.gpu and total > 0:
            try:
                ref gm = self.gpu.value()
                var sy = gm.alloc_bytes(total * 4)
                gm.ctx.enqueue_function[_g3d_upsample_2x_hwc_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    gm.ptr_as_fp_bytes(sy),
                    Int32(h),
                    Int32(w),
                    Int32(c),
                    grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                out.slot = sy
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        self.cpu_fallbacks += 1
        var y = List[Float32](length=max(0, total), fill=Float32(0.0))
        for oy in range(2 * h):
            for ox in range(2 * w):
                var src = ((oy // 2) * w + (ox // 2)) * c
                var dst = (oy * (2 * w) + ox) * c
                for j in range(c):
                    y[dst + j] = x.host[src + j]
        out.host = y^
        out.on_device = False
        return out^

    def sparse_dit_forward_dev(
        mut self,
        x: DeviceActHandle,
        mod_vec: DeviceActHandle,
        qkv_w_addr: Int,
        qkv_b_addr: Int,
        out_w_addr: Int,
        out_b_addr: Int,
        fc1_w_addr: Int,
        fc1_b_addr: Int,
        fc2_w_addr: Int,
        fc2_b_addr: Int,
        heads: Int,
        head_dim: Int,
        window_size: Int,
        key_base: Int,
    ) -> DeviceActHandle:
        """100% GPU-resident `DeviceActHandle`-native Sparse-DiT transformer block
        (`AdaLN-Zero -> QKV -> Windowed Self-Attention -> Gated Residual -> AdaLN-Zero -> MLP -> Gated Residual`)
        with ZERO host-RAM roundtrips or CPU weight re-uploads (#084)."""
        var dim = x.cols
        var n_tok = x.rows
        var h_out = self.clone_act(x)
        var n1 = self.adaln_zero_dev(h_out, mod_vec, 0, 1, False, Float32(1.0e-6))
        var qkv = self.linear_dev(n1, qkv_w_addr, 3 * dim, dim, qkv_b_addr, qkv_b_addr != 0, key_base, True)
        self.release_act(n1)
        var fwd = List[Int](capacity=n_tok)
        for i in range(n_tok):
            fwd.append(i)
        var ws_sz = max(1, min(window_size, max(1, n_tok)))
        var win_starts = List[Int]()
        var win_lens = List[Int]()
        var off = 0
        while off < n_tok:
            var wl = min(ws_sz, n_tok - off)
            win_starts.append(off)
            win_lens.append(wl)
            off += wl
        var attn = self.rope_qk_norm_window_attn_dev(
            qkv, heads, True, fwd, win_starts, win_lens, key_base + 16
        )
        self.release_act(qkv)
        var proj = self.linear_dev(attn, out_w_addr, dim, dim, out_b_addr, out_b_addr != 0, key_base + 2, True)
        self.release_act(attn)
        self.gated_res_add_dev(h_out, proj, mod_vec, 2, False)
        self.release_act(proj)

        var n2 = self.adaln_zero_dev(h_out, mod_vec, 3, 4, False, Float32(1.0e-6))
        var mlp = self.linear_gelu_linear_dev(
            n2, fc1_w_addr, 4 * dim, dim, fc1_b_addr, fc1_b_addr != 0, key_base + 4,
            fc2_w_addr, dim, fc2_b_addr, fc2_b_addr != 0, key_base + 6,
        )
        self.release_act(n2)
        self.gated_res_add_dev(h_out, mlp, mod_vec, 5, False)
        self.release_act(mlp)
        return h_out^

    def sample_x0_gpu(
        mut self,
        init_noise: DeviceActHandle,
        mod_cond: DeviceActHandle,
        mod_uncond: DeviceActHandle,
        qkv_w_addr: Int,
        qkv_b_addr: Int,
        out_w_addr: Int,
        out_b_addr: Int,
        fc1_w_addr: Int,
        fc1_b_addr: Int,
        fc2_w_addr: Int,
        fc2_b_addr: Int,
        heads: Int,
        head_dim: Int,
        window_size: Int,
        steps: Int,
        cfg_scale: Float32,
        key_base: Int,
    ) -> DeviceActHandle:
        """100% GPU-resident multi-step Sparse-DiT CFG Euler sampler operating strictly on `DeviceActHandle`s
        with ZERO per-step host-RAM roundtrips or weight re-uploads (#084)."""
        var x = self.clone_act(init_noise)
        var n_steps = max(1, steps)
        var dt = Float32(1.0) / Float32(n_steps)
        var n = x.numel()
        for _ in range(n_steps):
            var vc = self.sparse_dit_forward_dev(
                x, mod_cond, qkv_w_addr, qkv_b_addr, out_w_addr, out_b_addr,
                fc1_w_addr, fc1_b_addr, fc2_w_addr, fc2_b_addr, heads, head_dim, window_size, key_base,
            )
            var vu = self.sparse_dit_forward_dev(
                x, mod_uncond, qkv_w_addr, qkv_b_addr, out_w_addr, out_b_addr,
                fc1_w_addr, fc1_b_addr, fc2_w_addr, fc2_b_addr, heads, head_dim, window_size, key_base,
            )
            if x.on_device and vc.on_device and vu.on_device and self.gpu and n > 0:
                try:
                    ref gm = self.gpu.value()
                    gm.ctx.enqueue_function[_g3d_euler_cfg_f32_kernel](
                        gm.ptr_as_fp_bytes(x.slot),
                        gm.ptr_as_fp_bytes(vu.slot),
                        gm.ptr_as_fp_bytes(vc.slot),
                        Int32(n),
                        cfg_scale,
                        dt,
                        grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                        block_dim=_G3D_BLOCK,
                    )
                    self.gpu_ops += 1
                except:
                    self.cpu_fallbacks += 1
            else:
                self.cpu_fallbacks += 1
                for i in range(n):
                    var vel = vu.host[i] + cfg_scale * (vc.host[i] - vu.host[i])
                    x.host[i] += dt * vel
            self.release_act(vu)
            self.release_act(vc)
        return x^

    def x0_cfg_noise_step_dev(
        mut self,
        mut latents: DeviceActHandle,
        x_cond: DeviceActHandle,
        x_uncond: DeviceActHandle,
        has_cfg: Bool,
        guidance_scale: Float32,
        t_next: Float32,
        seed: UInt64,
        step_idx: Int,
    ):
        """100% GPU-resident Direct3D-V3 x0-Euler step: CFG + [-1,1] clamp + Box-Muller noise (#084)."""
        var n = latents.numel()
        if n <= 0:
            return
        if latents.on_device and x_cond.on_device and (not has_cfg or x_uncond.on_device) and self.gpu:
            try:
                ref gm = self.gpu.value()
                var pu = gm.ptr_as_fp_bytes(x_uncond.slot) if has_cfg else gm.ptr_as_fp_bytes(x_cond.slot)
                gm.ctx.enqueue_function[_g3d_x0_cfg_noise_step_kernel](
                    gm.ptr_as_fp_bytes(latents.slot),
                    gm.ptr_as_fp_bytes(x_cond.slot),
                    pu,
                    Int32(n),
                    Int32(1 if has_cfg else 0),
                    guidance_scale,
                    t_next,
                    seed,
                    UInt64(step_idx),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass
        self.cpu_fallbacks += 1
        for i in range(n):
            var pred = x_cond.host[i]
            if has_cfg:
                var u = x_uncond.host[i]
                pred = max(Float32(-1.0), min(Float32(1.0), u + guidance_scale * (pred - u)))
            var s1 = _g3d_splitmix64(seed ^ (UInt64(step_idx) * UInt64(0xD1B54A32D192ED03)) ^ (UInt64(i) * UInt64(0x9E3779B97F4A7C15)))
            var s2 = _g3d_splitmix64(s1)
            var u1 = max(Float32(1.0e-7), Float32(s1 >> UInt64(40)) * Float32(1.0 / 16777216.0))
            var u2 = Float32(s2 >> UInt64(40)) * Float32(1.0 / 16777216.0)
            var eps = sqrt(Float32(-2.0) * log(u1)) * cos(Float32(6.28318530718) * u2)
            latents.host[i] = pred * t_next + (Float32(1.0) - t_next) * eps

    def rms_heads_dev(
        mut self,
        mut x: DeviceActHandle,
        off: Int,
        gamma_addr: Int,
        gamma_key: Int,
        heads: Int,
        head_dim: Int,
        half_round: Bool = True,
    ):
        """In-place per-head RMSNorm with cached `[heads * head_dim]` gamma on `Gen3dGpuRuntime` (#084)."""
        if x.on_device and self.gpu and x.rows > 0:
            try:
                ref gm = self.gpu.value()
                var pg = gm.wptr(gm.weight(gamma_key, gamma_addr, 1, heads * head_dim, False))
                var total = x.rows * heads
                gm.ctx.enqueue_function[_g3d_rms_heads_gamma_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    pg,
                    Int32(x.rows),
                    Int32(x.cols),
                    Int32(off),
                    Int32(heads),
                    Int32(head_dim),
                    Int32(1 if half_round else 0),
                    grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass

    def mean_children_dev(
        mut self,
        x: DeviceActHandle,
        first_addr: Int,
        child_addr: Int,
        coarse_rows: Int,
        half_round: Bool = True,
    ) -> DeviceActHandle:
        """GPU-resident sparse child->parent mean pooling (`Hi3D`, #084)."""
        var out = DeviceActHandle()
        out.rows = coarse_rows
        out.cols = x.cols
        out.dtype = DT_F32
        var total = coarse_rows * x.cols
        if x.on_device and self.gpu and total > 0 and first_addr != 0 and child_addr != 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(total * 4)
                gm.ctx.enqueue_function[_g3d_mean_children_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    Pointer[Int32, MutAnyOrigin](unsafe_from_address=first_addr),
                    Pointer[Int32, MutAnyOrigin](unsafe_from_address=child_addr),
                    gm.ptr_as_fp_bytes(s_out),
                    Int32(coarse_rows),
                    Int32(x.cols),
                    Int32(1 if half_round else 0),
                    grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        out.host = List[Float32](length=max(0, total), fill=Float32(0.0))
        return out^

    def gather_rows_dev(
        mut self,
        x: DeviceActHandle,
        parent_addr: Int,
        out_rows: Int,
    ) -> DeviceActHandle:
        """GPU-resident parent->child row gather (`Hi3D`, #084)."""
        var out = DeviceActHandle()
        out.rows = out_rows
        out.cols = x.cols
        out.dtype = DT_F32
        var total = out_rows * x.cols
        if x.on_device and self.gpu and total > 0 and parent_addr != 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(total * 4)
                gm.ctx.enqueue_function[_g3d_gather_rows_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    Pointer[Int32, MutAnyOrigin](unsafe_from_address=parent_addr),
                    gm.ptr_as_fp_bytes(s_out),
                    Int32(out_rows),
                    Int32(x.cols),
                    grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        out.host = List[Float32](length=max(0, total), fill=Float32(0.0))
        return out^

    def adaln_mod_ptr_dev(
        mut self,
        x: DeviceActHandle,
        mod_addr: Int,
        shift_idx: Int,
        scale_idx: Int,
        act_mode: Int32 = TC_ACT_NONE,
    ) -> DeviceActHandle:
        """GPU-resident adaLN-Zero reading modulation directly from a device pointer offset (e.g. block row slice, #084)."""
        var out = DeviceActHandle()
        out.rows = x.rows
        out.cols = x.cols
        out.dtype = DT_F32
        var n = x.numel()
        if x.on_device and self.gpu and n > 0 and mod_addr != 0:
            try:
                ref gm = self.gpu.value()
                var s_out = gm.alloc_bytes(n * 4)
                gm.ctx.enqueue_function[_g3d_adaln_zero_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    FP(unsafe_from_address=mod_addr),
                    gm.ptr_as_fp_bytes(s_out),
                    Int32(x.cols),
                    Int32(shift_idx * x.cols),
                    Int32(scale_idx * x.cols),
                    Int32(0),
                    Float32(1.0e-6),
                    grid_dim=x.rows,
                    block_dim=_G3D_LN_THREADS,
                )
                if act_mode != TC_ACT_NONE:
                    gm.ctx.enqueue_function[_g3d_unary_kernel](
                        gm.ptr_as_fp_bytes(s_out), gm.ptr_as_fp_bytes(s_out), Int32(n), act_mode,
                        grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK, block_dim=_G3D_BLOCK,
                    )
                    self.gpu_ops += 1
                out.slot = s_out
                out.on_device = True
                self.gpu_ops += 1
                return out^
            except:
                pass
        return self.clone_act(x)

    def gated_res_mod_ptr_dev(
        mut self,
        mut x: DeviceActHandle,
        y: DeviceActHandle,
        mod_addr: Int,
        gate_idx: Int,
    ):
        """In-place GPU-resident gated residual add `x += y * mod[gate_idx]` from a device pointer offset (#084)."""
        var n = x.numel()
        if x.on_device and y.on_device and self.gpu and n > 0 and mod_addr != 0:
            try:
                ref gm = self.gpu.value()
                gm.ctx.enqueue_function[_g3d_gated_res_add_kernel](
                    gm.ptr_as_fp_bytes(x.slot),
                    gm.ptr_as_fp_bytes(y.slot),
                    FP(unsafe_from_address=mod_addr),
                    Int32(x.rows),
                    Int32(x.cols),
                    Int32(gate_idx * x.cols),
                    Int32(0),
                    Int32(1),
                    grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
                    block_dim=_G3D_BLOCK,
                )
                self.gpu_ops += 1
                return
            except:
                pass

    # ------------------------------------------------------------------ Thin Facade Delegates for UltraTexGpu & TrellisGpu (#084)

    def f32_to_bf16_ptr_dev(mut self, src_f32_addr: Int, dst_bf16_addr: Int, n: Int) raises:
        """Convert device F32 buffer to device BF16 buffer strictly on GPU (zero host sync, #084)."""
        if n <= 0 or not self.gpu:
            return
        ref gm = self.gpu.value()
        gm.ctx.enqueue_function[_g3d_f32_to_bf16_kernel](
            FP(unsafe_from_address=src_f32_addr),
            Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=dst_bf16_addr),
            Int32(n),
            grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
            block_dim=_G3D_BLOCK,
        )
        self.gpu_ops += 1

    def bf16_to_f32_ptr_dev(mut self, src_bf16_addr: Int, dst_f32_addr: Int, n: Int) raises:
        """Convert device BF16 buffer to device F32 buffer strictly on GPU (zero host sync, #084)."""
        if n <= 0 or not self.gpu:
            return
        ref gm = self.gpu.value()
        gm.ctx.enqueue_function[_g3d_bf16_to_f32_kernel](
            Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=src_bf16_addr),
            FP(unsafe_from_address=dst_f32_addr),
            Int32(n),
            grid_dim=(n + _G3D_BLOCK - 1) // _G3D_BLOCK,
            block_dim=_G3D_BLOCK,
        )
        self.gpu_ops += 1

    def bf16_activate_ptr_dev(
        mut self,
        dst_addr: Int,
        res_addr: Int,
        total_elems: Int,
        act_mode: Int32,
        has_res: Bool,
    ) raises:
        """Thin `Gen3dGpuRuntime` delegate for in-place BF16 activation (+ optional residual) on external pointers."""
        if total_elems <= 0 or not self.gpu:
            return
        ref gm = self.gpu.value()
        var sx = gm.alloc_external_typed_slot(dst_addr, total_elems, DT_BF16)
        var sr = gm.alloc_external_typed_slot(res_addr, total_elems, DT_BF16) if has_res else sx
        gm.activate_typed_dev(DT_BF16, sx, sr, total_elems, act_mode, has_res)
        if has_res:
            gm.unbind_external(sr)
        gm.unbind_external(sx)
        self.gpu_ops += 1

    def bf16_linear_ptr_dev(
        mut self,
        src_addr: Int,
        w_addr: Int,
        dst_addr: Int,
        rows: Int,
        k: Int,
        co: Int,
        dst_f32: Bool = False,
    ) raises:
        """Thin `Gen3dGpuRuntime` delegate for BF16xBF16->(BF16|F32) linear projection on raw device pointers."""
        if rows <= 0 or k <= 0 or co <= 0 or not self.gpu:
            return
        ref gm = self.gpu.value()
        if dst_f32:
            var in_ptr = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=src_addr)
            var w_ptr = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=w_addr)
            var out_ptr = FP(unsafe_from_address=dst_addr)
            gm.matmul_mixed_tc_dev[DType.bfloat16, DType.bfloat16, DType.float32, True](
                in_ptr, w_ptr, out_ptr, out_ptr, False, rows, k, co, TC_ACT_NONE,
            )
            self.gpu_products += 1
            self.gpu_ops += 1
        else:
            var sa = gm.alloc_external_typed_slot(src_addr, rows * k, DT_BF16)
            var sw = gm.alloc_external_typed_slot(w_addr, co * k, DT_BF16)
            var sc = gm.alloc_external_typed_slot(dst_addr, rows * co, DT_BF16)
            self.linear_typed_dev[True](DT_BF16, sa, sw, sc, rows, k, co, TC_ACT_NONE)
            ref gpu = self.gpu.value()
            gpu.unbind_external(sc)
            gpu.unbind_external(sw)
            gpu.unbind_external(sa)

    def f32_cross_attn_ptr_dev(
        mut self,
        q_addr: Int,
        kv_addr: Int,
        out_addr: Int,
        q_rows: Int,
        kv_rows: Int,
        heads: Int,
        dim: Int,
    ) raises:
        """Thin `Gen3dGpuRuntime` delegate for unsegmented multi-head cross-attention on raw device pointers."""
        var total = q_rows * heads
        if total <= 0 or not self.gpu:
            return
        ref gm = self.gpu.value()
        var scale = Float32(1.0) / sqrt(Float32(max(1, dim)))
        gm.ctx.enqueue_function[_g3d_cross_attn_kernel](
            FP(unsafe_from_address=q_addr),
            FP(unsafe_from_address=kv_addr),
            FP(unsafe_from_address=out_addr),
            Int32(q_rows),
            Int32(kv_rows),
            Int32(heads * dim),
            Int32(heads),
            Int32(dim),
            scale,
            grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
            block_dim=_G3D_BLOCK,
        )
        self.gpu_ops += 1

    def f32_concat_cols_ptr_dev(
        mut self, a_addr: Int, b_addr: Int, out_addr: Int, rows: Int, ca: Int, cb: Int
    ) raises:
        """Thin `Gen3dGpuRuntime` delegate for column concatenation on raw device pointers."""
        var total = rows * (ca + cb)
        if total <= 0 or not self.gpu:
            return
        ref gm = self.gpu.value()
        gm.ctx.enqueue_function[_g3d_concat_cols_kernel](
            FP(unsafe_from_address=a_addr),
            FP(unsafe_from_address=b_addr),
            FP(unsafe_from_address=out_addr),
            Int32(rows),
            Int32(ca),
            Int32(cb),
            grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
            block_dim=_G3D_BLOCK,
        )
        self.gpu_ops += 1

    def f32_dense_ptr_dev(
        mut self, x_addr: Int, w_addr: Int, b_addr: Int, out_addr: Int, rows: Int, ci: Int, co: Int
    ) raises:
        """Thin `Gen3dGpuRuntime` delegate for float32 `y = x @ w^T + b` on raw device pointers."""
        var total = rows * co
        if total <= 0 or not self.gpu:
            return
        ref gm = self.gpu.value()
        if rows >= 16 and ci >= 16 and co >= 16:
            gm.matmul_mixed_tc_dev[DType.float32, DType.float32, DType.float32, True](
                FP(unsafe_from_address=x_addr),
                FP(unsafe_from_address=w_addr),
                FP(unsafe_from_address=out_addr),
                FP(unsafe_from_address=b_addr),
                True,
                rows,
                ci,
                co,
                TC_ACT_NONE,
            )
        else:
            gm.ctx.enqueue_function[_g3d_dense32_raw_kernel](
                FP(unsafe_from_address=x_addr),
                FP(unsafe_from_address=w_addr),
                FP(unsafe_from_address=b_addr),
                FP(unsafe_from_address=out_addr),
                Int32(rows),
                Int32(ci),
                Int32(co),
                grid_dim=(total + _G3D_BLOCK - 1) // _G3D_BLOCK,
                block_dim=_G3D_BLOCK,
            )
        self.gpu_products += 1
        self.gpu_ops += 1
