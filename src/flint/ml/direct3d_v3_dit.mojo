"""Direct3D-V3 Latent-Free SparseDiT, PixelAttentionDecoder & x0-Prediction Sampler
(`flint.ml.direct3d_v3_dit`).

100% Pure Mojo 1.2 (MIT-clean port of `direct3d/models/sparse_dit.py`, `decoder.py`,
`sparse_atten.py` and `x0_prediction_sampler.py`, zero C++/CUDA/Python wrappers):
  - `Direct3DV3Config`: Stage configuration matching `wushuang98/Direct3D-V3` (512 / 1024 / 1536).
  - `SparseDiTWeights`: Loads exact `wushuang98/Direct3D-V3` `.safetensors` keys via
    `flint.ml.safetensors.SafeTensorWeights`, OR initializes deterministic synthetic weights
    for fast unit testing & architectural validation.
  - `SparseDiT.forward(...)`: Sinusoidal TimestepEmbedder, `x_embedder`, U-Net skip blocks
    with adaLN-Zero, 3D shifted-window sparse self-attention (with optional RMSNorm QK-norm),
    DINOv3 image-token cross-attention, GELU MLP, and `PixelAttentionDecoder` clamped to `[-1, 1]`.
  - `sample_x0(...)`: Direct3D-V3 x0-prediction diffusion sampler with CFG interval masking.
"""
from std.collections import List
from std.math import cos, exp, log, max, min, sin, sqrt, tanh
from flint.ml.direct3d_v3_sparse import PatchCoord, WindowPartition, calc_window_partition
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime
from flint.ml.safetensors import SafeTensorWeights


struct Direct3DV3Config(Copyable, ImplicitlyCopyable, Movable):
    var resolution: Int
    var patch_size: Int
    var in_channels: Int
    var hidden_size: Int
    var context_dim: Int
    var depth: Int
    var num_heads: Int
    var decoder_hidden_size: Int
    var num_decoder_blocks: Int
    var window_size: Int
    var shift_window: Int
    var time_factor: Float32
    var qk_norm: Bool

    def __init__(
        out self,
        resolution: Int = 512,
        patch_size: Int = 4,
        in_channels: Int = 1,
        hidden_size: Int = 1024,
        context_dim: Int = 1024,
        depth: Int = 24,
        num_heads: Int = 16,
        decoder_hidden_size: Int = 128,
        num_decoder_blocks: Int = 4,
        window_size: Int = 8,
        shift_window: Int = 4,
        time_factor: Float32 = 1000.0,
        qk_norm: Bool = True,
    ):
        self.resolution = resolution
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.context_dim = context_dim
        self.depth = depth
        self.num_heads = num_heads
        self.decoder_hidden_size = decoder_hidden_size
        self.num_decoder_blocks = num_decoder_blocks
        self.window_size = window_size
        self.shift_window = shift_window
        self.time_factor = time_factor
        self.qk_norm = qk_norm

    @staticmethod
    def stage_512() -> Self:
        return Self(resolution=512, patch_size=4, hidden_size=1024, context_dim=1024, depth=24, num_heads=16)

    @staticmethod
    def stage_1024() -> Self:
        return Self(resolution=1024, patch_size=4, hidden_size=1024, context_dim=1024, depth=24, num_heads=16)

    def patch_dim(self) -> Int:
        return self.in_channels * self.patch_size * self.patch_size * self.patch_size


# ---------------------------------------------------------------------------
# Dense Linear & Norm Primitives (Pure Mojo 1.2)
# ---------------------------------------------------------------------------


struct LinearWeight(Copyable, Movable):
    var out_dim: Int
    var in_dim: Int
    var weight: List[Float32]  # [out_dim, in_dim]
    var bias: List[Float32]    # [out_dim]

    def __init__(out self, in_dim: Int = 0, out_dim: Int = 0):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = List[Float32](length=in_dim * out_dim, fill=Float32(0.0))
        self.bias = List[Float32](length=out_dim, fill=Float32(0.0))


def _lcg_next(mut state: UInt64) -> Float32:
    state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    var bits = UInt32((state >> UInt64(33)) & UInt64(0x7FFFFFFF))
    return Float32(bits) / Float32(2147483647.0)


def _gauss_next(mut state: UInt64) -> Float32:
    var u1 = max(Float32(1.0e-6), _lcg_next(state))
    var u2 = _lcg_next(state)
    return sqrt(Float32(-2.0) * log(u1)) * cos(Float32(6.2831853) * u2)


def _init_linear(in_dim: Int, out_dim: Int, mut rng: UInt64, scale: Float32 = 0.02) -> LinearWeight:
    var lw = LinearWeight(in_dim, out_dim)
    var s = scale / sqrt(Float32(max(1, in_dim)))
    for i in range(len(lw.weight)):
        lw.weight[i] = (_lcg_next(rng) * Float32(2.0) - Float32(1.0)) * s
    return lw^


def _load_linear(st: SafeTensorWeights, prefix: String, in_dim: Int, out_dim: Int) raises -> LinearWeight:
    var lw = LinearWeight(in_dim, out_dim)
    var w_shape = List[Int](capacity=2)
    w_shape.append(out_dim)
    w_shape.append(in_dim)
    var wt = st.tensor(prefix + ".weight", w_shape^)
    if len(wt.f) == in_dim * out_dim:
        lw.weight = wt.f.copy()
    try:
        var b_shape = List[Int](capacity=1)
        b_shape.append(out_dim)
        var bt = st.tensor(prefix + ".bias", b_shape^)
        if len(bt.f) == out_dim:
            lw.bias = bt.f.copy()
    except:
        pass
    return lw^


def _linear_rows(x: List[Float32], n_rows: Int, w: LinearWeight) -> List[Float32]:
    var out = List[Float32](length=n_rows * w.out_dim, fill=Float32(0.0))
    for r in range(n_rows):
        var xb = r * w.in_dim
        var ob = r * w.out_dim
        for o in range(w.out_dim):
            var acc = w.bias[o]
            var wb = o * w.in_dim
            for k in range(w.in_dim):
                acc += x[xb + k] * w.weight[wb + k]
            out[ob + o] = acc
    return out^


@always_inline
def _silu(x: Float32) -> Float32:
    return x / (Float32(1.0) + exp(-x))


@always_inline
def _gelu(x: Float32) -> Float32:
    var c = Float32(0.7978845608) * (x + Float32(0.044715) * x * x * x)
    return Float32(0.5) * x * (Float32(1.0) + tanh(c))


def _layer_norm_rows(x: List[Float32], n_rows: Int, dim: Int, eps: Float32 = 1.0e-6) -> List[Float32]:
    var out = List[Float32](length=n_rows * dim, fill=Float32(0.0))
    for r in range(n_rows):
        var b = r * dim
        var mean = Float32(0.0)
        for k in range(dim):
            mean += x[b + k]
        mean /= Float32(max(1, dim))
        var var_acc = Float32(0.0)
        for k in range(dim):
            var d = x[b + k] - mean
            var_acc += d * d
        var inv_std = Float32(1.0) / sqrt(var_acc / Float32(max(1, dim)) + eps)
        for k in range(dim):
            out[b + k] = (x[b + k] - mean) * inv_std
    return out^


def _rms_norm_vec(mut data: List[Float32], base: Int, dim: Int, eps: Float32 = 1.0e-6):
    var acc = Float32(0.0)
    for k in range(dim):
        var v = data[base + k]
        acc += v * v
    var inv = Float32(1.0) / sqrt(acc / Float32(max(1, dim)) + eps)
    for k in range(dim):
        data[base + k] *= inv


# ---------------------------------------------------------------------------
# SparseDiT Block & PixelAttentionDecoder Weights
# ---------------------------------------------------------------------------


struct SparseDiTBlockWeights(Copyable, Movable):
    var qkv: LinearWeight
    var proj: LinearWeight
    var cross_q: LinearWeight
    var cross_kv: LinearWeight
    var cross_proj: LinearWeight
    var mlp_fc1: LinearWeight
    var mlp_fc2: LinearWeight
    var adaln: LinearWeight
    var has_skip: Bool
    var skip_linear: LinearWeight

    def __init__(out self):
        self.qkv = LinearWeight()
        self.proj = LinearWeight()
        self.cross_q = LinearWeight()
        self.cross_kv = LinearWeight()
        self.cross_proj = LinearWeight()
        self.mlp_fc1 = LinearWeight()
        self.mlp_fc2 = LinearWeight()
        self.adaln = LinearWeight()
        self.has_skip = False
        self.skip_linear = LinearWeight()


struct PixelBlockWeights(Copyable, Movable):
    var compact_proj: LinearWeight
    var compact_unproj: LinearWeight
    var qkv: LinearWeight
    var proj: LinearWeight
    var mlp_fc1: LinearWeight
    var mlp_fc2: LinearWeight
    var adaln: LinearWeight

    def __init__(out self):
        self.compact_proj = LinearWeight()
        self.compact_unproj = LinearWeight()
        self.qkv = LinearWeight()
        self.proj = LinearWeight()
        self.mlp_fc1 = LinearWeight()
        self.mlp_fc2 = LinearWeight()
        self.adaln = LinearWeight()


struct SparseDiTWeights(Copyable, Movable):
    var cfg: Direct3DV3Config
    var x_embedder: LinearWeight
    var t_mlp_0: LinearWeight
    var t_mlp_2: LinearWeight
    var blocks: List[SparseDiTBlockWeights]
    var dec_in: LinearWeight
    var dec_blocks: List[PixelBlockWeights]
    var dec_out: LinearWeight

    def __init__(out self, cfg: Direct3DV3Config):
        self.cfg = cfg
        self.x_embedder = LinearWeight()
        self.t_mlp_0 = LinearWeight()
        self.t_mlp_2 = LinearWeight()
        self.blocks = List[SparseDiTBlockWeights]()
        self.dec_in = LinearWeight()
        self.dec_blocks = List[PixelBlockWeights]()
        self.dec_out = LinearWeight()

    @staticmethod
    def init_synthetic(cfg: Direct3DV3Config, seed: UInt64 = 2026) -> Self:
        """Initializes deterministic lightweight weights matching the exact SparseDiT layout."""
        var w = Self(cfg)
        var rng = seed
        var h = cfg.hidden_size
        var c = cfg.context_dim
        var pd = cfg.patch_dim()
        var dh = cfg.decoder_hidden_size
        var p3 = cfg.patch_size * cfg.patch_size * cfg.patch_size

        w.x_embedder = _init_linear(pd, h, rng)
        w.t_mlp_0 = _init_linear(h, h * 4, rng)
        w.t_mlp_2 = _init_linear(h * 4, h, rng)

        for layer in range(cfg.depth):
            var bw = SparseDiTBlockWeights()
            bw.qkv = _init_linear(h, h * 3, rng)
            bw.proj = _init_linear(h, h, rng)
            bw.cross_q = _init_linear(h, h, rng)
            bw.cross_kv = _init_linear(c, h * 2, rng)
            bw.cross_proj = _init_linear(h, h, rng)
            bw.mlp_fc1 = _init_linear(h, h * 4, rng)
            bw.mlp_fc2 = _init_linear(h * 4, h, rng)
            bw.adaln = _init_linear(h, h * 6, rng, 0.005)
            bw.has_skip = layer > cfg.depth // 2
            if bw.has_skip:
                bw.skip_linear = _init_linear(h * 2, h, rng)
            w.blocks.append(bw^)

        w.dec_in = _init_linear(cfg.in_channels, dh, rng)
        for _ in range(cfg.num_decoder_blocks):
            var pb = PixelBlockWeights()
            pb.compact_proj = _init_linear(p3 * dh, h, rng)
            pb.compact_unproj = _init_linear(h, p3 * dh, rng)
            pb.qkv = _init_linear(h, h * 3, rng)
            pb.proj = _init_linear(h, h, rng)
            pb.mlp_fc1 = _init_linear(dh, dh * 4, rng)
            pb.mlp_fc2 = _init_linear(dh * 4, dh, rng)
            pb.adaln = _init_linear(h, p3 * 6 * dh, rng, 0.005)
            w.dec_blocks.append(pb^)
        w.dec_out = _init_linear(dh, cfg.in_channels, rng)
        return w^

    @staticmethod
    def load_safetensors(path: String, cfg: Direct3DV3Config, max_bytes: Int = 8_000_000_000) raises -> Self:
        """Loads official `wushuang98/Direct3D-V3` `.safetensors` weights directly in pure Mojo."""
        var st = SafeTensorWeights(path, max_bytes, private_mapping=True)
        var w = Self(cfg)
        var h = cfg.hidden_size
        var c = cfg.context_dim
        var pd = cfg.patch_dim()
        var dh = cfg.decoder_hidden_size
        var p3 = cfg.patch_size * cfg.patch_size * cfg.patch_size

        w.x_embedder = _load_linear(st, "x_embedder", pd, h)
        w.t_mlp_0 = _load_linear(st, "t_embedder.mlp.0", h, h * 4)
        w.t_mlp_2 = _load_linear(st, "t_embedder.mlp.2", h * 4, h)

        for layer in range(cfg.depth):
            var pfx = "blocks." + String(layer)
            var bw = SparseDiTBlockWeights()
            bw.qkv = _load_linear(st, pfx + ".attn1.to_qkv", h, h * 3)
            bw.proj = _load_linear(st, pfx + ".attn1.to_out", h, h)
            bw.cross_q = _load_linear(st, pfx + ".attn2.to_q", h, h)
            bw.cross_kv = _load_linear(st, pfx + ".attn2.to_kv", c, h * 2)
            bw.cross_proj = _load_linear(st, pfx + ".attn2.to_out", h, h)
            bw.mlp_fc1 = _load_linear(st, pfx + ".mlp.c_fc", h, h * 4)
            bw.mlp_fc2 = _load_linear(st, pfx + ".mlp.c_proj", h * 4, h)
            bw.adaln = _load_linear(st, pfx + ".adaLN_modulation.1", h, h * 6)
            bw.has_skip = False
            if layer > cfg.depth // 2:
                try:
                    bw.skip_linear = _load_linear(st, pfx + ".skip_linear", h * 2, h)
                    bw.has_skip = True
                except:
                    bw.has_skip = False
            w.blocks.append(bw^)

        w.dec_in = _load_linear(st, "decoder.in_proj", cfg.in_channels, dh)
        for bi in range(cfg.num_decoder_blocks):
            var pfx = "decoder.blocks." + String(bi)
            var pb = PixelBlockWeights()
            pb.compact_proj = _load_linear(st, pfx + ".compact_proj", p3 * dh, h)
            pb.compact_unproj = _load_linear(st, pfx + ".compact_unproj", h, p3 * dh)
            pb.qkv = _load_linear(st, pfx + ".attn1.to_qkv", h, h * 3)
            pb.proj = _load_linear(st, pfx + ".attn1.to_out", h, h)
            pb.mlp_fc1 = _load_linear(st, pfx + ".mlp.c_fc", dh, dh * 4)
            pb.mlp_fc2 = _load_linear(st, pfx + ".mlp.c_proj", dh * 4, dh)
            pb.adaln = _load_linear(st, pfx + ".adaLN_modulation.1", h, p3 * 6 * dh)
            w.dec_blocks.append(pb^)
        w.dec_out = _load_linear(st, "decoder.final_layer.linear", dh, cfg.in_channels)
        return w^


# ---------------------------------------------------------------------------
# Windowed Sparse Self-Attention & Cross-Attention
# ---------------------------------------------------------------------------


def _windowed_self_attention(
    x: List[Float32],
    n_tokens: Int,
    hidden: Int,
    num_heads: Int,
    qk_norm: Bool,
    qkv_w: LinearWeight,
    proj_w: LinearWeight,
    part: WindowPartition,
) -> List[Float32]:
    var head_dim = max(1, hidden // max(1, num_heads))
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var qkv = _linear_rows(x, n_tokens, qkv_w)

    # Permute tokens into contiguous shifted 3D windows
    var out_sorted = List[Float32](length=n_tokens * hidden, fill=Float32(0.0))
    for wi in range(len(part.window_starts)):
        var w_start = part.window_starts[wi]
        var w_len = part.window_lens[wi]
        # Gather Q, K, V for this window
        var wq = List[Float32](length=w_len * hidden, fill=Float32(0.0))
        var wk = List[Float32](length=w_len * hidden, fill=Float32(0.0))
        var wv = List[Float32](length=w_len * hidden, fill=Float32(0.0))
        for i in range(w_len):
            var src_t = part.fwd_indices[w_start + i]
            var sb = src_t * hidden * 3
            var db = i * hidden
            for k in range(hidden):
                wq[db + k] = qkv[sb + k]
                wk[db + k] = qkv[sb + hidden + k]
                wv[db + k] = qkv[sb + hidden * 2 + k]
            if qk_norm:
                for hd in range(num_heads):
                    _rms_norm_vec(wq, db + hd * head_dim, head_dim)
                    _rms_norm_vec(wk, db + hd * head_dim, head_dim)

        var scores = List[Float32](length=w_len, fill=Float32(0.0))
        for hd in range(num_heads):
            var h_off = hd * head_dim
            for qi in range(w_len):
                var qb = qi * hidden + h_off
                var max_s = Float32(-1.0e30)
                for ki in range(w_len):
                    var kb = ki * hidden + h_off
                    var dot_v = Float32(0.0)
                    for d in range(head_dim):
                        dot_v += wq[qb + d] * wk[kb + d]
                    var s = dot_v * scale
                    scores[ki] = s
                    if s > max_s:
                        max_s = s
                var sum_e = Float32(0.0)
                for ki in range(w_len):
                    var e = exp(scores[ki] - max_s)
                    scores[ki] = e
                    sum_e += e
                var inv_e = Float32(1.0) / max(Float32(1.0e-8), sum_e)
                var ob = (w_start + qi) * hidden + h_off
                for d in range(head_dim):
                    var acc = Float32(0.0)
                    for ki in range(w_len):
                        acc += scores[ki] * inv_e * wv[ki * hidden + h_off + d]
                    out_sorted[ob + d] = acc

    # Unpermute back to original token order and apply output projection
    var out = List[Float32](length=n_tokens * hidden, fill=Float32(0.0))
    for t in range(n_tokens):
        var sp = part.bwd_indices[t] * hidden
        var dp = t * hidden
        for k in range(hidden):
            out[dp + k] = out_sorted[sp + k]
    return _linear_rows(out, n_tokens, proj_w)


def _cross_attention(
    x: List[Float32],
    n_tokens: Int,
    cond: List[Float32],
    n_cond: Int,
    hidden: Int,
    num_heads: Int,
    qk_norm: Bool,
    q_w: LinearWeight,
    kv_w: LinearWeight,
    proj_w: LinearWeight,
) -> List[Float32]:
    var head_dim = max(1, hidden // max(1, num_heads))
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var q = _linear_rows(x, n_tokens, q_w)
    var kv = _linear_rows(cond, n_cond, kv_w)

    if qk_norm:
        for i in range(n_tokens):
            for hd in range(num_heads):
                _rms_norm_vec(q, i * hidden + hd * head_dim, head_dim)
        for j in range(n_cond):
            for hd in range(num_heads):
                _rms_norm_vec(kv, j * hidden * 2 + hd * head_dim, head_dim)

    var out = List[Float32](length=n_tokens * hidden, fill=Float32(0.0))
    var scores = List[Float32](length=max(1, n_cond), fill=Float32(0.0))
    for hd in range(num_heads):
        var h_off = hd * head_dim
        for qi in range(n_tokens):
            var qb = qi * hidden + h_off
            var max_s = Float32(-1.0e30)
            for ki in range(n_cond):
                var kb = ki * hidden * 2 + h_off
                var dot_v = Float32(0.0)
                for d in range(head_dim):
                    dot_v += q[qb + d] * kv[kb + d]
                var s = dot_v * scale
                scores[ki] = s
                if s > max_s:
                    max_s = s
            var sum_e = Float32(0.0)
            for ki in range(n_cond):
                var e = exp(scores[ki] - max_s)
                scores[ki] = e
                sum_e += e
            var inv_e = Float32(1.0) / max(Float32(1.0e-8), sum_e)
            var ob = qi * hidden + h_off
            for d in range(head_dim):
                var acc = Float32(0.0)
                for ki in range(n_cond):
                    acc += scores[ki] * inv_e * kv[ki * hidden * 2 + hidden + h_off + d]
                out[ob + d] = acc
    return _linear_rows(out, n_tokens, proj_w)


def _sinusoidal_timestep_embed(t_scaled: Float32, dim: Int) -> List[Float32]:
    var half = dim // 2
    var emb = List[Float32](length=dim, fill=Float32(0.0))
    var log_max = log(Float32(10000.0))
    for i in range(half):
        var freq = exp(-log_max * Float32(i) / Float32(max(1, half)))
        var ang = t_scaled * freq
        emb[i] = sin(ang)
        emb[half + i] = cos(ang)
    return emb^


# ---------------------------------------------------------------------------
# SparseDiT Forward Pass & Exact x0-Prediction Sampler
# ---------------------------------------------------------------------------


def sparse_dit_forward(
    weights: SparseDiTWeights,
    x_latents: List[Float32],
    patch_coords: List[PatchCoord],
    t_scalar: Float32,
    cond_tokens: List[Float32],
    n_cond: Int,
) -> List[Float32]:
    """Runs the full Latent-Free Direct3D-V3 `SparseDiT` + `PixelAttentionDecoder` forward pass,
    returning clamped `[-1, 1]` sparse SDF patch predictions `[N_tokens, patch_size^3 * in_channels]`."""
    var cfg = weights.cfg
    var n_tok = len(patch_coords)
    var h = cfg.hidden_size
    var p3 = cfg.patch_size * cfg.patch_size * cfg.patch_size
    var dh = cfg.decoder_hidden_size
    if n_tok == 0:
        return List[Float32]()

    # 1. Timestep embedding (t * time_factor -> sin/cos -> Linear -> GELU -> Linear)
    var t_emb = _sinusoidal_timestep_embed(t_scalar * cfg.time_factor, h)
    var t_h = _linear_rows(t_emb, 1, weights.t_mlp_0)
    for i in range(len(t_h)):
        t_h[i] = _gelu(t_h[i])
    var c_vec = _linear_rows(t_h, 1, weights.t_mlp_2)
    var c_silu = List[Float32](capacity=h)
    for i in range(h):
        c_silu.append(_silu(c_vec[i]))

    # 2. Patch embedding + precomputed (window0, window1) shifted 3D window partitions
    var s = _linear_rows(x_latents, n_tok, weights.x_embedder)
    var win0 = calc_window_partition(patch_coords, cfg.window_size, 0)
    var win1 = calc_window_partition(patch_coords, cfg.window_size, cfg.shift_window)

    # 3. U-Net SparseDiT blocks with skip connections, adaLN-Zero, windowed self-attn & cross-attn
    var skips = List[List[Float32]]()
    for layer in range(cfg.depth):
        ref blk = weights.blocks[layer]
        if blk.has_skip and len(skips) > 0:
            var sv = skips.pop()
            var cat = List[Float32](capacity=n_tok * h * 2)
            for t in range(n_tok):
                for k in range(h):
                    cat.append(s[t * h + k])
                for k in range(h):
                    cat.append(sv[t * h + k])
            s = _linear_rows(_layer_norm_rows(cat, n_tok, h * 2), n_tok, blk.skip_linear)

        var mod = _linear_rows(c_silu, 1, blk.adaln)
        var s_n1 = _layer_norm_rows(s, n_tok, h)
        for t in range(n_tok):
            for k in range(h):
                s_n1[t * h + k] = s_n1[t * h + k] * (Float32(1.0) + mod[h + k]) + mod[k]

        var attn_out: List[Float32]
        if (layer % 2) == 0:
            attn_out = _windowed_self_attention(s_n1, n_tok, h, cfg.num_heads, cfg.qk_norm, blk.qkv, blk.proj, win0)
        else:
            attn_out = _windowed_self_attention(s_n1, n_tok, h, cfg.num_heads, cfg.qk_norm, blk.qkv, blk.proj, win1)
        for t in range(n_tok):
            for k in range(h):
                s[t * h + k] += attn_out[t * h + k] * mod[h * 2 + k]

        # Cross-Attention against DINOv3 image tokens
        if n_cond > 0:
            var s_n2 = _layer_norm_rows(s, n_tok, h)
            var ca = _cross_attention(
                s_n2, n_tok, cond_tokens, n_cond, h, cfg.num_heads, cfg.qk_norm, blk.cross_q, blk.cross_kv, blk.cross_proj
            )
            for i in range(len(s)):
                s[i] += ca[i]

        # adaLN-Zero GELU MLP
        var s_n3 = _layer_norm_rows(s, n_tok, h)
        for t in range(n_tok):
            for k in range(h):
                s_n3[t * h + k] = s_n3[t * h + k] * (Float32(1.0) + mod[h * 4 + k]) + mod[h * 3 + k]
        var mlp_h = _linear_rows(s_n3, n_tok, blk.mlp_fc1)
        for i in range(len(mlp_h)):
            mlp_h[i] = _gelu(mlp_h[i])
        var mlp_o = _linear_rows(mlp_h, n_tok, blk.mlp_fc2)
        for t in range(n_tok):
            for k in range(h):
                s[t * h + k] += mlp_o[t * h + k] * mod[h * 5 + k]

        if layer < cfg.depth // 2:
            skips.append(s.copy())

    # 4. PixelAttentionDecoder operating directly on per-voxel patch features
    var n_vox = n_tok * p3
    var px = _linear_rows(x_latents, n_vox, weights.dec_in)
    var s_silu = List[Float32](capacity=n_tok * h)
    for i in range(len(s)):
        s_silu.append(_silu(s[i]))

    for bi in range(len(weights.dec_blocks)):
        ref pb = weights.dec_blocks[bi]
        var pmod = _linear_rows(s_silu, n_tok, pb.adaln)  # [n_tok, p3 * 6 * dh]
        var px_n1 = _layer_norm_rows(px, n_vox, dh)
        var mod_flat = List[Float32](length=n_vox * dh, fill=Float32(0.0))
        var stride_t = p3 * 6 * dh
        for t in range(n_tok):
            for vp in range(p3):
                var m_base = t * stride_t + vp * 6 * dh
                var v_base = (t * p3 + vp) * dh
                for k in range(dh):
                    mod_flat[v_base + k] = px_n1[v_base + k] * (Float32(1.0) + pmod[m_base + dh + k]) + pmod[m_base + k]
        var compact = _linear_rows(mod_flat, n_tok, pb.compact_proj)
        var att_c: List[Float32]
        if (bi % 2) == 0:
            att_c = _windowed_self_attention(compact, n_tok, h, cfg.num_heads, cfg.qk_norm, pb.qkv, pb.proj, win0)
        else:
            att_c = _windowed_self_attention(compact, n_tok, h, cfg.num_heads, cfg.qk_norm, pb.qkv, pb.proj, win1)
        var unproj = _linear_rows(att_c, n_tok, pb.compact_unproj)

        for t in range(n_tok):
            for vp in range(p3):
                var m_base = t * stride_t + vp * 6 * dh
                var v_base = (t * p3 + vp) * dh
                for k in range(dh):
                    px[v_base + k] += unproj[v_base + k] * pmod[m_base + dh * 2 + k]

        var px_n2 = _layer_norm_rows(px, n_vox, dh)
        for t in range(n_tok):
            for vp in range(p3):
                var m_base = t * stride_t + vp * 6 * dh
                var v_base = (t * p3 + vp) * dh
                for k in range(dh):
                    px_n2[v_base + k] = px_n2[v_base + k] * (Float32(1.0) + pmod[m_base + dh * 4 + k]) + pmod[m_base + dh * 3 + k]
        var pm_h = _linear_rows(px_n2, n_vox, pb.mlp_fc1)
        for i in range(len(pm_h)):
            pm_h[i] = _gelu(pm_h[i])
        var pm_o = _linear_rows(pm_h, n_vox, pb.mlp_fc2)
        for t in range(n_tok):
            for vp in range(p3):
                var m_base = t * stride_t + vp * 6 * dh
                var v_base = (t * p3 + vp) * dh
                for k in range(dh):
                    px[v_base + k] += pm_o[v_base + k] * pmod[m_base + dh * 5 + k]

    # 5. DecoderFinalLayer + clamp to [-1, 1]
    var final_in = _layer_norm_rows(px, n_vox, dh)
    var sdf_out = _linear_rows(final_in, n_vox, weights.dec_out)
    for i in range(len(sdf_out)):
        sdf_out[i] = max(Float32(-1.0), min(Float32(1.0), sdf_out[i]))
    return sdf_out^


def sample_x0(
    weights: SparseDiTWeights,
    patch_coords: List[PatchCoord],
    cond_tokens: List[Float32],
    n_cond: Int,
    steps: Int = 15,
    guidance_scale: Float32 = 4.0,
    cfg_low: Float32 = 0.0,
    cfg_high: Float32 = 1.0,
    seed: UInt64 = 2026,
) -> List[Float32]:
    """Exact Direct3D-V3 x0-prediction diffusion sampler (`x0_prediction_sampler.py`)."""
    var n_tok = len(patch_coords)
    var pd = weights.cfg.patch_dim()
    var total = n_tok * pd
    if total == 0 or steps <= 0:
        return List[Float32]()

    var rng = seed
    var latents = List[Float32](capacity=total)
    for _ in range(total):
        latents.append(_gauss_next(rng))

    var use_cfg = guidance_scale > Float32(1.0) and n_cond > 0
    var uncond = List[Float32](length=len(cond_tokens), fill=Float32(0.0))

    for step in range(steps):
        var t = Float32(step) / Float32(steps)
        var t_next = Float32(step + 1) / Float32(steps)
        var x_cond = sparse_dit_forward(weights, latents, patch_coords, t, cond_tokens, n_cond)
        var pred: List[Float32]
        if use_cfg and t < cfg_high and (cfg_low == Float32(0.0) or t > cfg_low):
            var x_uncond = sparse_dit_forward(weights, latents, patch_coords, t, uncond, n_cond)
            pred = List[Float32](capacity=total)
            for i in range(total):
                var v = x_uncond[i] + guidance_scale * (x_cond[i] - x_uncond[i])
                pred.append(max(Float32(-1.0), min(Float32(1.0), v)))
        else:
            pred = x_cond^

        for i in range(total):
            var eps = _gauss_next(rng)
            latents[i] = pred[i] * t_next + (Float32(1.0) - t_next) * eps
    return latents^


# ---------------------------------------------------------------------------
# Persistent-Device GPU SparseDiT Runner (`GpuSparseDiTRunner`, #84)
# ---------------------------------------------------------------------------


struct GpuSparseDiTRunner(Movable):
    """Unified `Gen3dGpuRuntime`-backed executor for `SparseDiT` (zero per-layer host roundtrips,
    device-resident adaLN-Zero, QK-norm windowed/cross attention, and MLP)."""

    var rt: Gen3dGpuRuntime
    var gpu_products: Int
    var gpu_resident_ops: Int
    var cpu_fallbacks: Int

    def __init__(out self, use_gpu: Bool = True, use_tensor_cores: Bool = False):
        self.rt = Gen3dGpuRuntime(use_gpu=use_gpu, use_tensor_cores=use_tensor_cores)
        self.gpu_products = 0
        self.gpu_resident_ops = 0
        self.cpu_fallbacks = 0

    def has_gpu(self) -> Bool:
        return self.rt.has_gpu()

    def _sync_stats(mut self):
        self.gpu_products = self.rt.gpu_products
        self.gpu_resident_ops = self.rt.gpu_ops
        self.cpu_fallbacks = self.rt.cpu_fallbacks

    def linear_act(mut self, x: DeviceActHandle, lw: LinearWeight, weight_key: Int) -> DeviceActHandle:
        var b_ptr = Int(lw.bias.unsafe_ptr()) if len(lw.bias) == lw.out_dim else 0
        var out = self.rt.linear_dev(
            x, Int(lw.weight.unsafe_ptr()), lw.out_dim, lw.in_dim, b_ptr, len(lw.bias) == lw.out_dim, weight_key
        )
        self._sync_stats()
        return out^

    def linear_gelu_linear_act(
        mut self,
        x: DeviceActHandle,
        fc1: LinearWeight,
        fc2: LinearWeight,
        k1: Int,
        k2: Int,
    ) -> DeviceActHandle:
        var b1 = Int(fc1.bias.unsafe_ptr()) if len(fc1.bias) == fc1.out_dim else 0
        var b2 = Int(fc2.bias.unsafe_ptr()) if len(fc2.bias) == fc2.out_dim else 0
        var out = self.rt.linear_gelu_linear_dev(
            x,
            Int(fc1.weight.unsafe_ptr()), fc1.out_dim, fc1.in_dim, b1, len(fc1.bias) == fc1.out_dim, k1,
            Int(fc2.weight.unsafe_ptr()), fc2.out_dim, b2, len(fc2.bias) == fc2.out_dim, k2,
        )
        self._sync_stats()
        return out^

    def linear_rows(
        mut self,
        x: List[Float32],
        n_rows: Int,
        lw: LinearWeight,
        weight_key: Int,
    ) -> List[Float32]:
        var x_act = self.rt.upload_f32(x, n_rows, lw.in_dim)
        var y_act = self.linear_act(x_act, lw, weight_key)
        var out = self.rt.download_f32(y_act)
        self.rt.release_act(y_act)
        self.rt.release_act(x_act)
        return out^

    def linear_gelu_linear_rows(
        mut self,
        x: List[Float32],
        n_rows: Int,
        fc1: LinearWeight,
        fc2: LinearWeight,
        k1: Int,
        k2: Int,
    ) -> List[Float32]:
        var x_act = self.rt.upload_f32(x, n_rows, fc1.in_dim)
        var y_act = self.linear_gelu_linear_act(x_act, fc1, fc2, k1, k2)
        var out = self.rt.download_f32(y_act)
        self.rt.release_act(y_act)
        self.rt.release_act(x_act)
        return out^


def sparse_dit_forward_dev(
    mut runner: GpuSparseDiTRunner,
    weights: SparseDiTWeights,
    x_dev: DeviceActHandle,
    patch_coords: List[PatchCoord],
    timestep: Float32,
    cond_dev: DeviceActHandle,
    n_cond: Int,
    win0: WindowPartition,
    win1: WindowPartition,
    pkey0: Int,
    pkey1: Int,
) -> DeviceActHandle:
    """100% GPU-resident `SparseDiT` + `PixelAttentionDecoder` forward pass returning `DeviceActHandle` (#084).

    Operates strictly on device-resident `x_dev` (`[n_tok, patch_dim]`) and `cond_dev`
    (`n_cond > 0`) with ZERO host-RAM roundtrips, returning `sdf_dev` (`[n_tok, patch_dim]`).
    """
    var cfg = weights.cfg
    var n_tok = len(patch_coords)
    var h = cfg.hidden_size
    var dh = cfg.decoder_hidden_size
    var p3 = cfg.patch_size * cfg.patch_size * cfg.patch_size
    if n_tok == 0:
        return DeviceActHandle()

    var s = runner.linear_act(x_dev, weights.x_embedder, 1001)
    # Device-resident sinusoidal timestep embedding (sin_first=True matches Direct3D-V3, zero host upload!)
    var t_sin_dev = runner.rt.timestep_emb_dev(timestep * cfg.time_factor, h, False, True)
    var t_emb = runner.linear_gelu_linear_act(t_sin_dev, weights.t_mlp_0, weights.t_mlp_2, 1002, 1003)
    runner.rt.release_act(t_sin_dev)
    var t_silu = runner.rt.silu_dev(t_emb)
    runner.rt.release_act(t_emb)

    var skips = List[DeviceActHandle]()
    for layer in range(len(weights.blocks)):
        ref blk = weights.blocks[layer]
        var base_k = 2000 + layer * 16
        if blk.has_skip and len(skips) > 0:
            var sk = skips.pop()
            var cat = runner.rt.concat_cols_dev(s, sk)
            runner.rt.release_act(s)
            runner.rt.release_act(sk)
            var cat_n = runner.rt.layer_norm_dev(cat)
            runner.rt.release_act(cat)
            s = runner.linear_act(cat_n, blk.skip_linear, base_k + 0)
            runner.rt.release_act(cat_n)

        var mod = runner.linear_act(t_silu, blk.adaln, base_k + 1)

        # 1. Fused adaLN-Zero + FlashAttention Windowed Self-Attention (QK-norm on device) + Gated Residual
        var s_n1 = runner.rt.adaln_zero_dev(s, mod, shift_idx=0, scale_idx=1, per_row_mod=False)
        var qkv = runner.linear_act(s_n1, blk.qkv, base_k + 4)
        runner.rt.release_act(s_n1)
        var att_raw = (
            runner.rt.rope_qk_norm_window_attn_dev(qkv, cfg.num_heads, cfg.qk_norm, win0.fwd_indices, win0.window_starts, win0.window_lens, pkey0)
            if (layer % 2) == 0
            else runner.rt.rope_qk_norm_window_attn_dev(qkv, cfg.num_heads, cfg.qk_norm, win1.fwd_indices, win1.window_starts, win1.window_lens, pkey1)
        )
        runner.rt.release_act(qkv)
        var att_out = runner.linear_act(att_raw, blk.proj, base_k + 5)
        runner.rt.release_act(att_raw)
        runner.rt.gated_res_add_dev(s, att_out, mod, gate_idx=2, per_row_mod=False)
        runner.rt.release_act(att_out)

        # 2. Device-Resident Tiled Cross-Attention
        if n_cond > 0:
            var s_n2 = runner.rt.layer_norm_dev(s)
            var cq = runner.linear_act(s_n2, blk.cross_q, base_k + 6)
            runner.rt.release_act(s_n2)
            var ckv = runner.linear_act(cond_dev, blk.cross_kv, base_k + 7)
            var ca_raw = runner.rt.cross_attn_dev(cq, ckv, cfg.num_heads, cfg.qk_norm)
            runner.rt.release_act(cq)
            runner.rt.release_act(ckv)
            var ca_out = runner.linear_act(ca_raw, blk.cross_proj, base_k + 8)
            runner.rt.release_act(ca_raw)
            runner.rt.res_add_dev(s, ca_out)
            runner.rt.release_act(ca_out)

        # 3. Fused adaLN-Zero + GELU MLP + Gated Residual
        var s_n3 = runner.rt.adaln_zero_dev(s, mod, shift_idx=3, scale_idx=4, per_row_mod=False)
        var mlp_o = runner.linear_gelu_linear_act(s_n3, blk.mlp_fc1, blk.mlp_fc2, base_k + 2, base_k + 3)
        runner.rt.release_act(s_n3)
        runner.rt.gated_res_add_dev(s, mlp_o, mod, gate_idx=5, per_row_mod=False)
        runner.rt.release_act(mlp_o)
        runner.rt.release_act(mod)

        if layer < cfg.depth // 2:
            skips.append(runner.rt.clone_act(s))

    runner.rt.release_act(t_silu)
    while len(skips) > 0:
        var sk_rem = skips.pop()
        runner.rt.release_act(sk_rem)

    # PixelAttentionDecoder: view x_dev as [n_vox, in_channels] (zero copy, non-destructive clone view!)
    var n_vox = n_tok * p3
    var x_vox = DeviceActHandle()
    x_vox.slot = x_dev.slot
    x_vox.rows = n_vox
    x_vox.cols = cfg.in_channels
    x_vox.dtype = x_dev.dtype
    x_vox.on_device = x_dev.on_device
    if not x_dev.on_device:
        x_vox.host = x_dev.host.copy()
    var px = runner.linear_act(x_vox, weights.dec_in, 8001)

    var s_silu = runner.rt.silu_dev(s)
    runner.rt.release_act(s)

    for bi in range(len(weights.dec_blocks)):
        ref pb = weights.dec_blocks[bi]
        var dk = 9000 + bi * 16
        var pmod = runner.linear_act(s_silu, pb.adaln, dk + 0)
        pmod.rows = n_vox
        pmod.cols = 6 * dh

        var mod_flat = runner.rt.adaln_zero_dev(px, pmod, shift_idx=0, scale_idx=1, per_row_mod=True)
        mod_flat.rows = n_tok
        mod_flat.cols = p3 * dh
        var compact = runner.linear_act(mod_flat, pb.compact_proj, dk + 1)
        runner.rt.release_act(mod_flat)

        var pqkv = runner.linear_act(compact, pb.qkv, dk + 5)
        runner.rt.release_act(compact)
        var att_raw = (
            runner.rt.rope_qk_norm_window_attn_dev(pqkv, cfg.num_heads, cfg.qk_norm, win0.fwd_indices, win0.window_starts, win0.window_lens, pkey0)
            if (bi % 2) == 0
            else runner.rt.rope_qk_norm_window_attn_dev(pqkv, cfg.num_heads, cfg.qk_norm, win1.fwd_indices, win1.window_starts, win1.window_lens, pkey1)
        )
        runner.rt.release_act(pqkv)
        var att_c = runner.linear_act(att_raw, pb.proj, dk + 6)
        runner.rt.release_act(att_raw)
        var unproj = runner.linear_act(att_c, pb.compact_unproj, dk + 2)
        runner.rt.release_act(att_c)
        unproj.rows = n_vox
        unproj.cols = dh
        runner.rt.gated_res_add_dev(px, unproj, pmod, gate_idx=2, per_row_mod=True)
        runner.rt.release_act(unproj)

        var px_n2 = runner.rt.adaln_zero_dev(px, pmod, shift_idx=3, scale_idx=4, per_row_mod=True)
        var pm_o = runner.linear_gelu_linear_act(px_n2, pb.mlp_fc1, pb.mlp_fc2, dk + 3, dk + 4)
        runner.rt.release_act(px_n2)
        runner.rt.gated_res_add_dev(px, pm_o, pmod, gate_idx=5, per_row_mod=True)
        runner.rt.release_act(pm_o)
        runner.rt.release_act(pmod)

    runner.rt.release_act(s_silu)
    var final_in = runner.rt.layer_norm_dev(px)
    runner.rt.release_act(px)
    var sdf_dev = runner.linear_act(final_in, weights.dec_out, 8002)
    runner.rt.release_act(final_in)
    runner.rt.clamp_dev(sdf_dev, Float32(-1.0), Float32(1.0))
    sdf_dev.rows = n_tok
    sdf_dev.cols = cfg.patch_dim()
    runner._sync_stats()
    return sdf_dev^


def sparse_dit_forward_gpu(
    mut runner: GpuSparseDiTRunner,
    weights: SparseDiTWeights,
    x_latents: List[Float32],
    patch_coords: List[PatchCoord],
    timestep: Float32,
    cond_tokens: List[Float32],
    n_cond: Int,
) -> List[Float32]:
    """End-to-end device-resident `SparseDiT` + `PixelAttentionDecoder` forward pass on `Gen3dGpuRuntime`."""
    var cfg = weights.cfg
    var n_tok = len(patch_coords)
    if n_tok == 0:
        return List[Float32]()
    if not runner.has_gpu():
        return sparse_dit_forward(weights, x_latents, patch_coords, timestep, cond_tokens, n_cond)

    var win0 = calc_window_partition(patch_coords, cfg.window_size, 0)
    var win1 = calc_window_partition(patch_coords, cfg.window_size, cfg.shift_window)
    var pkey0 = 50000 + n_tok * 13 + cfg.window_size * 7
    var pkey1 = pkey0 + 1

    var x_dev = runner.rt.upload_f32(x_latents, n_tok, cfg.patch_dim())
    var cond_dev = DeviceActHandle()
    if n_cond > 0:
        cond_dev = runner.rt.upload_f32(cond_tokens, n_cond, cfg.context_dim)

    var sdf_dev = sparse_dit_forward_dev(
        runner, weights, x_dev, patch_coords, timestep, cond_dev, n_cond, win0, win1, pkey0, pkey1
    )
    runner.rt.release_act(x_dev)
    if n_cond > 0:
        runner.rt.release_act(cond_dev)

    var sdf_out = runner.rt.download_f32(sdf_dev)
    runner.rt.release_act(sdf_dev)
    runner._sync_stats()
    return sdf_out^


def sample_x0_gpu(
    mut runner: GpuSparseDiTRunner,
    weights: SparseDiTWeights,
    patch_coords: List[PatchCoord],
    cond_tokens: List[Float32],
    n_cond: Int,
    steps: Int = 15,
    guidance_scale: Float32 = 4.0,
    cfg_low: Float32 = 0.0,
    cfg_high: Float32 = 1.0,
    seed: UInt64 = 2026,
) -> List[Float32]:
    """100% GPU-resident x0-prediction diffusion sampler backed by `GpuSparseDiTRunner` (#084).

    Uploads initial latents and conditioning tokens ONCE, runs ALL denoising steps (CFG +
    x0-Euler step + Box-Muller Gaussian noise injection) strictly in VRAM with ZERO per-step
    host-RAM roundtrips, and downloads the final SDF patch latents ONCE."""
    var n_tok = len(patch_coords)
    var pd = weights.cfg.patch_dim()
    var total = n_tok * pd
    if total == 0 or steps <= 0:
        return List[Float32]()
    var rng = seed
    var latents = List[Float32](capacity=total)
    for _ in range(total):
        latents.append(_gauss_next(rng))
    var use_cfg = guidance_scale > Float32(1.0) and n_cond > 0
    var uncond = List[Float32](length=len(cond_tokens), fill=Float32(0.0))

    if not runner.has_gpu():
        for step in range(steps):
            var t = Float32(step) / Float32(steps)
            var t_next = Float32(step + 1) / Float32(steps)
            var x_cond = sparse_dit_forward(weights, latents, patch_coords, t, cond_tokens, n_cond)
            var pred: List[Float32]
            if use_cfg and t < cfg_high and (cfg_low == Float32(0.0) or t > cfg_low):
                var x_uncond = sparse_dit_forward(weights, latents, patch_coords, t, uncond, n_cond)
                pred = List[Float32](capacity=total)
                for i in range(total):
                    var v = x_uncond[i] + guidance_scale * (x_cond[i] - x_uncond[i])
                    pred.append(max(Float32(-1.0), min(Float32(1.0), v)))
            else:
                pred = x_cond^
            for i in range(total):
                var eps = _gauss_next(rng)
                latents[i] = pred[i] * t_next + (Float32(1.0) - t_next) * eps
        return latents^

    var cfg = weights.cfg
    var win0 = calc_window_partition(patch_coords, cfg.window_size, 0)
    var win1 = calc_window_partition(patch_coords, cfg.window_size, cfg.shift_window)
    var pkey0 = 50000 + n_tok * 13 + cfg.window_size * 7
    var pkey1 = pkey0 + 1

    # Upload ONCE before denoising loop!
    var latents_dev = runner.rt.upload_f32(latents, n_tok, pd)
    var cond_dev = DeviceActHandle()
    var uncond_dev = DeviceActHandle()
    if n_cond > 0:
        cond_dev = runner.rt.upload_f32(cond_tokens, n_cond, cfg.context_dim)
        if use_cfg:
            uncond_dev = runner.rt.upload_f32(uncond, n_cond, cfg.context_dim)

    # Zero per-step host-RAM roundtrips!
    for step in range(steps):
        var t = Float32(step) / Float32(steps)
        var t_next = Float32(step + 1) / Float32(steps)
        var x_cond_dev = sparse_dit_forward_dev(
            runner, weights, latents_dev, patch_coords, t, cond_dev, n_cond, win0, win1, pkey0, pkey1
        )
        var do_cfg = use_cfg and t < cfg_high and (cfg_low == Float32(0.0) or t > cfg_low)
        if do_cfg:
            var x_uncond_dev = sparse_dit_forward_dev(
                runner, weights, latents_dev, patch_coords, t, uncond_dev, n_cond, win0, win1, pkey0, pkey1
            )
            runner.rt.x0_cfg_noise_step_dev(
                latents_dev, x_cond_dev, x_uncond_dev, True, guidance_scale, t_next, seed, step
            )
            runner.rt.release_act(x_uncond_dev)
        else:
            runner.rt.x0_cfg_noise_step_dev(
                latents_dev, x_cond_dev, x_cond_dev, False, Float32(1.0), t_next, seed, step
            )
        runner.rt.release_act(x_cond_dev)

    # Download ONCE after all denoising steps complete!
    var out = runner.rt.download_f32(latents_dev)
    runner.rt.release_act(latents_dev)
    if n_cond > 0:
        runner.rt.release_act(cond_dev)
        if use_cfg:
            runner.rt.release_act(uncond_dev)
    runner._sync_stats()
    return out^
