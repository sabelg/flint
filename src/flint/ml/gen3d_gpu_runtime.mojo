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

from std.collections import Dict, List
from std.ffi import external_call
from std.math import cos, erf, exp, max, min, sin, sqrt, tanh
from std.memory import stack_allocation
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceContext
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
    var sh = stack_allocation[_G3D_LN_THREADS, Float32, address_space=AddressSpace.SHARED]()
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
    var sh = stack_allocation[_G3D_LN_THREADS, Float32, address_space=AddressSpace.SHARED]()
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
    """Device-resident shifted-window multi-head self-attention (zero host permute/unpermute)."""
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

    var max_s = Float32(-1.0e30)
    for ki in range(w_len):
        var src_k = Int(win_fwd.unsafe_offset(w_start + ki).unsafe_load())
        var kb = src_k * hidden * 3 + hidden + h_off
        var dot_v: Float32 = 0.0
        for d in range(dim):
            dot_v += qkv.unsafe_offset(qb + d).unsafe_load() * qkv.unsafe_offset(kb + d).unsafe_load()
        var s = dot_v * scale
        if s > max_s:
            max_s = s

    var sum_e: Float32 = 0.0
    for ki in range(w_len):
        var src_k = Int(win_fwd.unsafe_offset(w_start + ki).unsafe_load())
        var kb = src_k * hidden * 3 + hidden + h_off
        var dot_v: Float32 = 0.0
        for d in range(dim):
            dot_v += qkv.unsafe_offset(qb + d).unsafe_load() * qkv.unsafe_offset(kb + d).unsafe_load()
        sum_e += exp(dot_v * scale - max_s)
    var inv_e = Float32(1.0) / max(Float32(1.0e-8), sum_e)

    var ob = t * hidden + h_off
    for d in range(dim):
        var acc: Float32 = 0.0
        for ki in range(w_len):
            var src_k = Int(win_fwd.unsafe_offset(w_start + ki).unsafe_load())
            var kb = src_k * hidden * 3 + hidden + h_off
            var dot_v: Float32 = 0.0
            for dd in range(dim):
                dot_v += qkv.unsafe_offset(qb + dd).unsafe_load() * qkv.unsafe_offset(kb + dd).unsafe_load()
            var w = exp(dot_v * scale - max_s) * inv_e
            var vb = src_k * hidden * 3 + hidden * 2 + h_off + d
            acc += w * qkv.unsafe_offset(vb).unsafe_load()
        dst.unsafe_offset(ob + d).unsafe_store(acc)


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
    """Device-resident multi-head cross-attention `softmax(Q K^T / sqrt(d)) V`."""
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

    var max_s = Float32(-1.0e30)
    for ki in range(n_cond):
        var kb = ki * hidden * 2 + h_off
        var dot_v: Float32 = 0.0
        for d in range(dim):
            dot_v += q.unsafe_offset(qb + d).unsafe_load() * kv.unsafe_offset(kb + d).unsafe_load()
        var s = dot_v * scale
        if s > max_s:
            max_s = s

    var sum_e: Float32 = 0.0
    for ki in range(n_cond):
        var kb = ki * hidden * 2 + h_off
        var dot_v: Float32 = 0.0
        for d in range(dim):
            dot_v += q.unsafe_offset(qb + d).unsafe_load() * kv.unsafe_offset(kb + d).unsafe_load()
        sum_e += exp(dot_v * scale - max_s)
    var inv_e = Float32(1.0) / max(Float32(1.0e-8), sum_e)

    var ob = t * hidden + h_off
    for d in range(dim):
        var acc: Float32 = 0.0
        for ki in range(n_cond):
            var kb = ki * hidden * 2 + h_off
            var dot_v: Float32 = 0.0
            for dd in range(dim):
                dot_v += q.unsafe_offset(qb + dd).unsafe_load() * kv.unsafe_offset(kb + dd).unsafe_load()
            var w = exp(dot_v * scale - max_s) * inv_e
            acc += w * kv.unsafe_offset(ki * hidden * 2 + hidden + h_off + d).unsafe_load()
        dst.unsafe_offset(ob + d).unsafe_store(acc)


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
    var host_uploads: Int
    var host_downloads: Int
    var cpu_fallbacks: Int

    def __init__(out self, use_gpu: Bool = True, use_tensor_cores: Bool = False):
        self.gpu = None
        self.use_tensor_cores = use_tensor_cores
        self.weight_seq = 100000
        self.gpu_ops = 0
        self.gpu_products = 0
        self.host_uploads = 0
        self.host_downloads = 0
        self.cpu_fallbacks = 0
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
    def from_context(ctx: DeviceContext, use_tensor_cores: Bool = False) raises -> Gen3dGpuRuntime:
        """Create a `Gen3dGpuRuntime` bound to an existing MAX `DeviceContext` (zero extra context creation)."""
        var rt = Gen3dGpuRuntime(use_gpu=False, use_tensor_cores=use_tensor_cores)
        rt.gpu = GpuMatmul.from_context(ctx)
        return rt^

    def reset_counters(mut self):
        self.gpu_ops = 0
        self.gpu_products = 0
        self.host_uploads = 0
        self.host_downloads = 0
        self.cpu_fallbacks = 0

    def next_weight_key(mut self) -> Int:
        var k = self.weight_seq
        self.weight_seq += 4
        return k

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
                var p16 = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=src_addr)
                for i in range(n):
                    h.host[i] = Float32(p16.unsafe_offset(i).unsafe_load())
            elif dtype == DT_BF16:
                var pb16 = Pointer[BFloat16, ImmutAnyOrigin](unsafe_from_address=src_addr)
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
                        var p16 = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=raddr)
                        for i in range(n):
                            out[i] = Float32(p16.unsafe_offset(i).unsafe_load())
                    else:
                        var pb16 = Pointer[BFloat16, ImmutAnyOrigin](unsafe_from_address=raddr)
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

                # Build compact window metadata buffers (cached per partition key in gm.weight)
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
                var p_fwd = gm.wptr(gm.weight(part_key * 8 + 1, Int(f_fwd.unsafe_ptr()), 1, n_tok, False))
                var p_wid = gm.wptr(gm.weight(part_key * 8 + 2, Int(f_wid.unsafe_ptr()), 1, n_tok, False))
                var p_ws = gm.wptr(gm.weight(part_key * 8 + 3, Int(f_ws.unsafe_ptr()), 1, max(1, n_win), False))
                var p_wl = gm.wptr(gm.weight(part_key * 8 + 4, Int(f_wl.unsafe_ptr()), 1, max(1, n_win), False))
                var s_out = gm.alloc_bytes(n_tok * hidden * 4)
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
    ) raises:
        """Native FP16/BF16 Tensor-Core GEMM over `GpuMatmul.pool_bytes` / Vulkan typed slots."""
        if not self.gpu:
            raise Error("Gen3dGpuRuntime.linear_typed_dev: GPU unavailable")
        ref gm = self.gpu.value()
        var dummy_bias = FP(unsafe_from_address=Int(gm.ptr_bytes(slot_c_bytes)))
        gm.matmul_tc_typed_dev[TRANS_B](
            dtype, slot_a_bytes, slot_b_bytes, slot_c_bytes, dummy_bias, False, m, k, n, act_mode
        )
        self.gpu_products += 1
        self.gpu_ops += 1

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
