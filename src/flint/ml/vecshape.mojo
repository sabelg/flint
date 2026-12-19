"""VecShape Pure-Mojo Single-Image Coarse 3D Mesh Generator (`flint.ml.vecshape`).

100% Pure Mojo 1.2 (MIT-clean port of DreamTechAI/VecShape — stage-1 feeder for `direct3d_v3`):
  - `VecShapeConfig` & `VecShapeWeights`: Matches `wushuang98/VecShape` architecture
    (`vecset_dit.py` + `decoder.py`), with `load_safetensors(path, cfg)` and `init_synthetic`.
  - `vecset_dit_forward`: Sinusoidal `TimestepEmbedder`, U-Net skip connections, RMSNorm
    QK-norm self-attention & image-token cross-attention, and GELU MLP.
  - `sample_velocity`: Exact Euler velocity-prediction sampler with CFG (`velocity_prediction_sampler.py`).
  - `decode_vecset_to_mesh`: `FourierEmbedder` (`2^k * pi`) + `GeoDecoder` top-K region
    cross-attention (`attend_region`) querying a 3D SDF grid + watertight `sparse_marching_cubes`.
"""
from std.collections import List
from std.math import cos, exp, log, max, min, sin, sqrt, tanh
from flint.assets.model import NativeMesh
from flint.ml.direct3d_v3_sparse import PatchCoord, sparse_marching_cubes
from flint.ml.safetensors import SafeTensorWeights


struct VecShapeConfig(Copyable, ImplicitlyCopyable, Movable):
    var num_latents: Int
    var latent_dim: Int
    var width: Int
    var heads: Int
    var context_width: Int
    var depth: Int
    var mlp_ratio: Int
    var decoder_width: Int
    var decoder_heads: Int
    var decoder_blocks: Int
    var num_frequencies: Int
    var key_divisor: Int
    var training_timesteps: Float32

    def __init__(
        out self,
        num_latents: Int = 512,
        latent_dim: Int = 64,
        width: Int = 1024,
        heads: Int = 16,
        context_width: Int = 1024,
        depth: Int = 24,
        mlp_ratio: Int = 4,
        decoder_width: Int = 768,
        decoder_heads: Int = 12,
        decoder_blocks: Int = 8,
        num_frequencies: Int = 8,
        key_divisor: Int = 3,
        training_timesteps: Float32 = 1000.0,
    ):
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.width = width
        self.heads = heads
        self.context_width = context_width
        self.depth = depth
        self.mlp_ratio = mlp_ratio
        self.decoder_width = decoder_width
        self.decoder_heads = decoder_heads
        self.decoder_blocks = decoder_blocks
        self.num_frequencies = num_frequencies
        self.key_divisor = key_divisor
        self.training_timesteps = training_timesteps

    def fourier_dim(self) -> Int:
        return 3 * (2 * self.num_frequencies + 1)


struct VsLinear(Copyable, Movable):
    var in_dim: Int
    var out_dim: Int
    var weight: List[Float32]
    var bias: List[Float32]

    def __init__(out self, in_dim: Int = 0, out_dim: Int = 0):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = List[Float32](length=in_dim * out_dim, fill=Float32(0.0))
        self.bias = List[Float32](length=out_dim, fill=Float32(0.0))


def _rng_u(mut s: UInt64) -> Float32:
    s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return Float32(UInt32((s >> UInt64(33)) & UInt64(0x7FFFFFFF))) / Float32(2147483647.0)


def _rng_n(mut s: UInt64) -> Float32:
    var u1 = max(Float32(1.0e-6), _rng_u(s))
    return sqrt(Float32(-2.0) * log(u1)) * cos(Float32(6.2831853) * _rng_u(s))


def _mk_lin(in_d: Int, out_d: Int, mut rng: UInt64, scale: Float32 = 0.03) -> VsLinear:
    var l = VsLinear(in_d, out_d)
    var s = scale / sqrt(Float32(max(1, in_d)))
    for i in range(len(l.weight)):
        l.weight[i] = (_rng_u(rng) * Float32(2.0) - Float32(1.0)) * s
    return l^


def _load_lin(st: SafeTensorWeights, pfx: String, in_d: Int, out_d: Int) raises -> VsLinear:
    var l = VsLinear(in_d, out_d)
    var ws = List[Int](capacity=2); ws.append(out_d); ws.append(in_d)
    var wt = st.tensor(pfx + ".weight", ws^)
    if len(wt.f) == in_d * out_d:
        l.weight = wt.f.copy()
    try:
        var bs = List[Int](capacity=1); bs.append(out_d)
        var bt = st.tensor(pfx + ".bias", bs^)
        if len(bt.f) == out_d:
            l.bias = bt.f.copy()
    except:
        pass
    return l^


comptime _SIMD_W: Int = 8
comptime _F8 = SIMD[DType.float32, _SIMD_W]


def _lin_rows(x: List[Float32], n_rows: Int, l: VsLinear) -> List[Float32]:
    var in_dim = l.in_dim
    var out_dim = l.out_dim
    var out = List[Float32](length=n_rows * out_dim, fill=Float32(0.0))
    if n_rows <= 0 or out_dim <= 0:
        return out^
    if in_dim <= 0:
        for r in range(n_rows):
            var ob = r * out_dim
            for o in range(out_dim):
                out[ob + o] = l.bias[o]
        return out^

    var px = x.unsafe_ptr()
    var pw = l.weight.unsafe_ptr()
    var pb = l.bias.unsafe_ptr()
    var po = out.unsafe_ptr()

    var r = 0
    while r + 4 <= n_rows:
        var xr0 = px.unsafe_offset(r * in_dim)
        var xr1 = px.unsafe_offset((r + 1) * in_dim)
        var xr2 = px.unsafe_offset((r + 2) * in_dim)
        var xr3 = px.unsafe_offset((r + 3) * in_dim)
        var or0 = po.unsafe_offset(r * out_dim)
        var or1 = po.unsafe_offset((r + 1) * out_dim)
        var or2 = po.unsafe_offset((r + 2) * out_dim)
        var or3 = po.unsafe_offset((r + 3) * out_dim)
        for o in range(out_dim):
            var wr = pw.unsafe_offset(o * in_dim)
            var a0 = _F8(0)
            var a1 = _F8(0)
            var a2 = _F8(0)
            var a3 = _F8(0)
            var k = 0
            while k + _SIMD_W <= in_dim:
                var wv = wr.unsafe_load[width=_SIMD_W, alignment=1](k)
                a0 += xr0.unsafe_load[width=_SIMD_W, alignment=1](k) * wv
                a1 += xr1.unsafe_load[width=_SIMD_W, alignment=1](k) * wv
                a2 += xr2.unsafe_load[width=_SIMD_W, alignment=1](k) * wv
                a3 += xr3.unsafe_load[width=_SIMD_W, alignment=1](k) * wv
                k += _SIMD_W
            var bv = pb.unsafe_offset(o).unsafe_load()
            var s0 = bv + a0.reduce_add()
            var s1 = bv + a1.reduce_add()
            var s2 = bv + a2.reduce_add()
            var s3 = bv + a3.reduce_add()
            while k < in_dim:
                var ws = wr.unsafe_offset(k).unsafe_load()
                s0 += xr0.unsafe_offset(k).unsafe_load() * ws
                s1 += xr1.unsafe_offset(k).unsafe_load() * ws
                s2 += xr2.unsafe_offset(k).unsafe_load() * ws
                s3 += xr3.unsafe_offset(k).unsafe_load() * ws
                k += 1
            or0.unsafe_offset(o).unsafe_store(s0)
            or1.unsafe_offset(o).unsafe_store(s1)
            or2.unsafe_offset(o).unsafe_store(s2)
            or3.unsafe_offset(o).unsafe_store(s3)
        r += 4

    while r < n_rows:
        var xr = px.unsafe_offset(r * in_dim)
        var orow = po.unsafe_offset(r * out_dim)
        var o = 0
        while o + 4 <= out_dim:
            var w0 = pw.unsafe_offset(o * in_dim)
            var w1 = pw.unsafe_offset((o + 1) * in_dim)
            var w2 = pw.unsafe_offset((o + 2) * in_dim)
            var w3 = pw.unsafe_offset((o + 3) * in_dim)
            var a0 = _F8(0)
            var a1 = _F8(0)
            var a2 = _F8(0)
            var a3 = _F8(0)
            var k = 0
            while k + _SIMD_W <= in_dim:
                var xv = xr.unsafe_load[width=_SIMD_W, alignment=1](k)
                a0 += xv * w0.unsafe_load[width=_SIMD_W, alignment=1](k)
                a1 += xv * w1.unsafe_load[width=_SIMD_W, alignment=1](k)
                a2 += xv * w2.unsafe_load[width=_SIMD_W, alignment=1](k)
                a3 += xv * w3.unsafe_load[width=_SIMD_W, alignment=1](k)
                k += _SIMD_W
            var s0 = pb.unsafe_offset(o).unsafe_load() + a0.reduce_add()
            var s1 = pb.unsafe_offset(o + 1).unsafe_load() + a1.reduce_add()
            var s2 = pb.unsafe_offset(o + 2).unsafe_load() + a2.reduce_add()
            var s3 = pb.unsafe_offset(o + 3).unsafe_load() + a3.reduce_add()
            while k < in_dim:
                var xs = xr.unsafe_offset(k).unsafe_load()
                s0 += xs * w0.unsafe_offset(k).unsafe_load()
                s1 += xs * w1.unsafe_offset(k).unsafe_load()
                s2 += xs * w2.unsafe_offset(k).unsafe_load()
                s3 += xs * w3.unsafe_offset(k).unsafe_load()
                k += 1
            orow.unsafe_offset(o).unsafe_store(s0)
            orow.unsafe_offset(o + 1).unsafe_store(s1)
            orow.unsafe_offset(o + 2).unsafe_store(s2)
            orow.unsafe_offset(o + 3).unsafe_store(s3)
            o += 4
        while o < out_dim:
            var wr = pw.unsafe_offset(o * in_dim)
            var a0 = _F8(0)
            var a1 = _F8(0)
            var k = 0
            while k + _SIMD_W * 2 <= in_dim:
                a0 += xr.unsafe_load[width=_SIMD_W, alignment=1](k) * wr.unsafe_load[width=_SIMD_W, alignment=1](k)
                a1 += xr.unsafe_load[width=_SIMD_W, alignment=1](k + _SIMD_W) * wr.unsafe_load[width=_SIMD_W, alignment=1](k + _SIMD_W)
                k += _SIMD_W * 2
            var acc = a0 + a1
            while k + _SIMD_W <= in_dim:
                acc += xr.unsafe_load[width=_SIMD_W, alignment=1](k) * wr.unsafe_load[width=_SIMD_W, alignment=1](k)
                k += _SIMD_W
            var s = pb.unsafe_offset(o).unsafe_load() + acc.reduce_add()
            while k < in_dim:
                s += xr.unsafe_offset(k).unsafe_load() * wr.unsafe_offset(k).unsafe_load()
                k += 1
            orow.unsafe_offset(o).unsafe_store(s)
            o += 1
        r += 1
    return out^


@always_inline
def _gelu_v(x: Float32) -> Float32:
    return Float32(0.5) * x * (Float32(1.0) + tanh(Float32(0.7978845608) * (x + Float32(0.044715) * x * x * x)))


def _ln_rows(x: List[Float32], n_rows: Int, dim: Int, eps: Float32 = 1.0e-6) -> List[Float32]:
    var out = List[Float32](length=n_rows * dim, fill=Float32(0.0))
    for r in range(n_rows):
        var b = r * dim
        var mean = Float32(0.0)
        for k in range(dim):
            mean += x[b + k]
        mean /= Float32(max(1, dim))
        var v = Float32(0.0)
        for k in range(dim):
            var d = x[b + k] - mean
            v += d * d
        var inv = Float32(1.0) / sqrt(v / Float32(max(1, dim)) + eps)
        for k in range(dim):
            out[b + k] = (x[b + k] - mean) * inv
    return out^


def _rms_vec(mut a: List[Float32], base: Int, dim: Int, eps: Float32 = 1.0e-6):
    var s = Float32(0.0)
    for k in range(dim):
        s += a[base + k] * a[base + k]
    var inv = Float32(1.0) / sqrt(s / Float32(max(1, dim)) + eps)
    for k in range(dim):
        a[base + k] *= inv


struct VecSetBlockWeights(Copyable, Movable):
    var sa_q: VsLinear
    var sa_k: VsLinear
    var sa_v: VsLinear
    var sa_out: VsLinear
    var ca_q: VsLinear
    var ca_k: VsLinear
    var ca_v: VsLinear
    var ca_out: VsLinear
    var ff_0: VsLinear
    var ff_2: VsLinear
    var has_skip: Bool
    var skip_linear: VsLinear

    def __init__(out self):
        self.sa_q = VsLinear(); self.sa_k = VsLinear(); self.sa_v = VsLinear(); self.sa_out = VsLinear()
        self.ca_q = VsLinear(); self.ca_k = VsLinear(); self.ca_v = VsLinear(); self.ca_out = VsLinear()
        self.ff_0 = VsLinear(); self.ff_2 = VsLinear()
        self.has_skip = False
        self.skip_linear = VsLinear()


struct GeoDecoderBlockWeights(Copyable, Movable):
    var packed: VsLinear
    var output: VsLinear
    var ff_0: VsLinear
    var ff_2: VsLinear

    def __init__(out self):
        self.packed = VsLinear(); self.output = VsLinear(); self.ff_0 = VsLinear(); self.ff_2 = VsLinear()


struct VecShapeWeights(Copyable, Movable):
    var cfg: VecShapeConfig
    var x_embed: VsLinear
    var t_mlp_0: VsLinear
    var t_mlp_2: VsLinear
    var blocks: List[VecSetBlockWeights]
    var final_proj: VsLinear
    # GeoDecoder weights (latent -> shape features -> Fourier query cross-attention -> SDF scalar)
    var dec_in: VsLinear
    var dec_blocks: List[GeoDecoderBlockWeights]
    var query_proj: VsLinear
    var dec_k: VsLinear
    var dec_v: VsLinear
    var dec_out: VsLinear

    def __init__(out self, cfg: VecShapeConfig):
        self.cfg = cfg
        self.x_embed = VsLinear()
        self.t_mlp_0 = VsLinear()
        self.t_mlp_2 = VsLinear()
        self.blocks = List[VecSetBlockWeights]()
        self.final_proj = VsLinear()
        self.dec_in = VsLinear()
        self.dec_blocks = List[GeoDecoderBlockWeights]()
        self.query_proj = VsLinear()
        self.dec_k = VsLinear()
        self.dec_v = VsLinear()
        self.dec_out = VsLinear()

    @staticmethod
    def init_synthetic(cfg: VecShapeConfig, seed: UInt64 = 2026) -> Self:
        var w = Self(cfg)
        var rng = seed
        var d = cfg.width
        var c = cfg.context_width
        var dd = cfg.decoder_width

        w.x_embed = _mk_lin(cfg.latent_dim, d, rng)
        w.t_mlp_0 = _mk_lin(d, d * cfg.mlp_ratio, rng)
        w.t_mlp_2 = _mk_lin(d * cfg.mlp_ratio, d, rng)
        for layer in range(cfg.depth):
            var b = VecSetBlockWeights()
            b.sa_q = _mk_lin(d, d, rng); b.sa_k = _mk_lin(d, d, rng); b.sa_v = _mk_lin(d, d, rng); b.sa_out = _mk_lin(d, d, rng)
            b.ca_q = _mk_lin(d, d, rng); b.ca_k = _mk_lin(c, d, rng); b.ca_v = _mk_lin(c, d, rng); b.ca_out = _mk_lin(d, d, rng)
            b.ff_0 = _mk_lin(d, d * cfg.mlp_ratio, rng); b.ff_2 = _mk_lin(d * cfg.mlp_ratio, d, rng)
            b.has_skip = layer > cfg.depth // 2
            if b.has_skip:
                b.skip_linear = _mk_lin(d * 2, d, rng)
            w.blocks.append(b^)
        w.final_proj = _mk_lin(d, cfg.latent_dim, rng)

        w.dec_in = _mk_lin(cfg.latent_dim, dd, rng)
        for _ in range(cfg.decoder_blocks):
            var db = GeoDecoderBlockWeights()
            db.packed = _mk_lin(dd, dd * 3, rng)
            db.output = _mk_lin(dd, dd, rng)
            db.ff_0 = _mk_lin(dd, dd * cfg.mlp_ratio, rng)
            db.ff_2 = _mk_lin(dd * cfg.mlp_ratio, dd, rng)
            w.dec_blocks.append(db^)
        w.query_proj = _mk_lin(cfg.fourier_dim(), dd, rng)
        w.dec_k = _mk_lin(dd, dd, rng)
        w.dec_v = _mk_lin(dd, dd, rng)
        w.dec_out = _mk_lin(dd, 1, rng)
        return w^

    @staticmethod
    def load_safetensors(path: String, cfg: VecShapeConfig, max_bytes: Int = 8_000_000_000) raises -> Self:
        """Loads official `wushuang98/VecShape` `.safetensors` weights cleanly in pure Mojo."""
        var st = SafeTensorWeights(path, max_bytes, private_mapping=True)
        var w = Self(cfg)
        var d = cfg.width
        var c = cfg.context_width
        var dd = cfg.decoder_width

        w.x_embed = _load_lin(st, "x_embedder", cfg.latent_dim, d)
        w.t_mlp_0 = _load_lin(st, "t_embedder.mlp.0", d, d * cfg.mlp_ratio)
        w.t_mlp_2 = _load_lin(st, "t_embedder.mlp.2", d * cfg.mlp_ratio, d)
        for layer in range(cfg.depth):
            var pfx = "blocks." + String(layer)
            var b = VecSetBlockWeights()
            b.sa_q = _load_lin(st, pfx + ".self_attn.query", d, d)
            b.sa_k = _load_lin(st, pfx + ".self_attn.key", d, d)
            b.sa_v = _load_lin(st, pfx + ".self_attn.value", d, d)
            b.sa_out = _load_lin(st, pfx + ".self_attn.output", d, d)
            b.ca_q = _load_lin(st, pfx + ".cross_attn.query", d, d)
            b.ca_k = _load_lin(st, pfx + ".cross_attn.key", c, d)
            b.ca_v = _load_lin(st, pfx + ".cross_attn.value", c, d)
            b.ca_out = _load_lin(st, pfx + ".cross_attn.output", d, d)
            b.ff_0 = _load_lin(st, pfx + ".ff.0", d, d * cfg.mlp_ratio)
            b.ff_2 = _load_lin(st, pfx + ".ff.2", d * cfg.mlp_ratio, d)
            if layer > cfg.depth // 2:
                try:
                    b.skip_linear = _load_lin(st, pfx + ".skip_linear", d * 2, d)
                    b.has_skip = True
                except:
                    b.has_skip = False
            w.blocks.append(b^)
        w.final_proj = _load_lin(st, "final_layer.linear", d, cfg.latent_dim)
        w.dec_in = _load_lin(st, "decoder.in_proj", cfg.latent_dim, dd)
        for bi in range(cfg.decoder_blocks):
            var pfx = "decoder.blocks." + String(bi)
            var db = GeoDecoderBlockWeights()
            db.packed = _load_lin(st, pfx + ".packed", dd, dd * 3)
            db.output = _load_lin(st, pfx + ".output", dd, dd)
            db.ff_0 = _load_lin(st, pfx + ".ff.0", dd, dd * cfg.mlp_ratio)
            db.ff_2 = _load_lin(st, pfx + ".ff.2", dd * cfg.mlp_ratio, dd)
            w.dec_blocks.append(db^)
        w.query_proj = _load_lin(st, "decoder.query_proj", cfg.fourier_dim(), dd)
        w.dec_k = _load_lin(st, "decoder.key_proj", dd, dd)
        w.dec_v = _load_lin(st, "decoder.value_proj", dd, dd)
        w.dec_out = _load_lin(st, "decoder.out_proj", dd, 1)
        return w^


def _mha_qkv(
    q_in: List[Float32],
    nq: Int,
    kv_in: List[Float32],
    nkv: Int,
    width: Int,
    heads: Int,
    wq: VsLinear,
    wk: VsLinear,
    wv: VsLinear,
    wo: VsLinear,
) -> List[Float32]:
    var hd = max(1, width // max(1, heads))
    var scale = Float32(1.0) / sqrt(Float32(hd))
    var q = _lin_rows(q_in, nq, wq)
    var k = _lin_rows(kv_in, nkv, wk)
    var v = _lin_rows(kv_in, nkv, wv)
    for i in range(nq):
        for h in range(heads):
            _rms_vec(q, i * width + h * hd, hd)
    for j in range(nkv):
        for h in range(heads):
            _rms_vec(k, j * width + h * hd, hd)

    var out = List[Float32](length=nq * width, fill=Float32(0.0))
    var scores = List[Float32](length=max(1, nkv), fill=Float32(0.0))
    for h in range(heads):
        var ho = h * hd
        for qi in range(nq):
            var qb = qi * width + ho
            var ms = Float32(-1.0e30)
            for ki in range(nkv):
                var kb = ki * width + ho
                var dv = Float32(0.0)
                for d in range(hd):
                    dv += q[qb + d] * k[kb + d]
                var s = dv * scale
                scores[ki] = s
                if s > ms:
                    ms = s
            var se = Float32(0.0)
            for ki in range(nkv):
                var e = exp(scores[ki] - ms)
                scores[ki] = e
                se += e
            var ie = Float32(1.0) / max(Float32(1.0e-8), se)
            for d in range(hd):
                var acc = Float32(0.0)
                for ki in range(nkv):
                    acc += scores[ki] * ie * v[ki * width + ho + d]
                out[qb + d] = acc
    return _lin_rows(out, nq, wo)


def vecset_dit_forward(
    weights: VecShapeWeights,
    latents: List[Float32],
    t_norm: Float32,
    cond_tokens: List[Float32],
    n_cond: Int,
) -> List[Float32]:
    """Predicts velocity field over VecSet shape tokens `[num_latents, latent_dim]`."""
    var cfg = weights.cfg
    var n = cfg.num_latents
    var d = cfg.width

    # Sinusoidal timestep token prepended/added to shape tokens
    var half = d // 2
    var t_emb = List[Float32](length=d, fill=Float32(0.0))
    var lm = log(Float32(10000.0))
    var ts = t_norm * cfg.training_timesteps
    for i in range(half):
        var a = ts * exp(-lm * Float32(i) / Float32(max(1, half)))
        t_emb[i] = sin(a)
        t_emb[half + i] = cos(a)
    var th = _lin_rows(t_emb, 1, weights.t_mlp_0)
    for i in range(len(th)):
        th[i] = _gelu_v(th[i])
    var t_tok = _lin_rows(th, 1, weights.t_mlp_2)

    var x = _lin_rows(latents, n, weights.x_embed)
    for i in range(n):
        for k in range(d):
            x[i * d + k] += t_tok[k]

    var skips = List[List[Float32]]()
    for layer in range(cfg.depth):
        ref blk = weights.blocks[layer]
        if blk.has_skip and len(skips) > 0:
            var sv = skips.pop()
            var cat = List[Float32](capacity=n * d * 2)
            for i in range(n):
                for k in range(d):
                    cat.append(sv[i * d + k])
                for k in range(d):
                    cat.append(x[i * d + k])
            x = _ln_rows(_lin_rows(cat, n, blk.skip_linear), n, d)

        var sa = _mha_qkv(_ln_rows(x, n, d), n, _ln_rows(x, n, d), n, d, cfg.heads, blk.sa_q, blk.sa_k, blk.sa_v, blk.sa_out)
        for i in range(len(x)):
            x[i] += sa[i]
        if n_cond > 0:
            var ca = _mha_qkv(_ln_rows(x, n, d), n, cond_tokens, n_cond, d, cfg.heads, blk.ca_q, blk.ca_k, blk.ca_v, blk.ca_out)
            for i in range(len(x)):
                x[i] += ca[i]
        var fh = _lin_rows(_ln_rows(x, n, d), n, blk.ff_0)
        for i in range(len(fh)):
            fh[i] = _gelu_v(fh[i])
        var fo = _lin_rows(fh, n, blk.ff_2)
        for i in range(len(x)):
            x[i] += fo[i]
        if layer < cfg.depth // 2:
            skips.append(x.copy())

    return _lin_rows(_ln_rows(x, n, d), n, weights.final_proj)


def sample_velocity(
    weights: VecShapeWeights,
    cond_tokens: List[Float32],
    n_cond: Int,
    steps: Int = 20,
    guidance_scale: Float32 = 5.0,
    seed: UInt64 = 2026,
) -> List[Float32]:
    """Exact Euler velocity-prediction CFG sampler (`velocity_prediction_sampler.py`)."""
    var cfg = weights.cfg
    var total = cfg.num_latents * cfg.latent_dim
    var rng = seed
    var latents = List[Float32](capacity=total)
    for _ in range(total):
        latents.append(_rng_n(rng))
    if steps <= 0:
        return latents^

    var use_cfg = guidance_scale > Float32(0.0) and n_cond > 0
    var uncond = List[Float32](length=len(cond_tokens), fill=Float32(0.0))

    for step in range(steps):
        var sigma = Float32(step) / Float32(max(1, steps - 1)) if steps > 1 else Float32(0.0)
        var next_sigma = Float32(step + 1) / Float32(max(1, steps - 1)) if step + 1 < steps else Float32(1.0)
        var dt = next_sigma - sigma
        var v_cond = vecset_dit_forward(weights, latents, sigma, cond_tokens, n_cond)
        if use_cfg:
            var v_uncond = vecset_dit_forward(weights, latents, sigma, uncond, n_cond)
            for i in range(total):
                var vel = v_uncond[i] + guidance_scale * (v_cond[i] - v_uncond[i])
                latents[i] += dt * vel
        else:
            for i in range(total):
                latents[i] += dt * v_cond[i]
    return latents^


def fourier_embed_xyz(x: Float32, y: Float32, z: Float32, num_freqs: Int) -> List[Float32]:
    """Log-spaced `2^k * pi` Fourier positional encoding (VecShape `FourierEmbedder`)."""
    var out = List[Float32](capacity=3 * (2 * num_freqs + 1))
    out.append(x); out.append(y); out.append(z)
    comptime PI = Float32(3.14159265)
    var freq = PI
    for _ in range(num_freqs):
        out.append(sin(x * freq)); out.append(sin(y * freq)); out.append(sin(z * freq))
        out.append(cos(x * freq)); out.append(cos(y * freq)); out.append(cos(z * freq))
        freq *= Float32(2.0)
    return out^


def decode_vecset_sdf_grid(
    weights: VecShapeWeights, latents: List[Float32], resolution: Int = 12
) -> List[Float32]:
    """Decodes VecSet shape latents via `GeoDecoder` + region-aware top-K attention into a
    `resolution^3` signed distance grid."""
    var cfg = weights.cfg
    var n = cfg.num_latents
    var dd = cfg.decoder_width
    var heads = cfg.decoder_heads
    var hd = max(1, dd // max(1, heads))
    var scale = Float32(1.0) / sqrt(Float32(hd))

    # 1. Refine shape features with DecoderBlocks
    var sf = _lin_rows(latents, n, weights.dec_in)
    for bi in range(len(weights.dec_blocks)):
        ref db = weights.dec_blocks[bi]
        var p = _lin_rows(_ln_rows(sf, n, dd), n, db.packed)
        var scores = List[Float32](length=n, fill=Float32(0.0))
        var att = List[Float32](length=n * dd, fill=Float32(0.0))
        for h in range(heads):
            var ho = h * hd
            for qi in range(n):
                var qb = qi * dd * 3 + ho
                var ms = Float32(-1.0e30)
                for ki in range(n):
                    var kb = ki * dd * 3 + dd + ho
                    var dv = Float32(0.0)
                    for d in range(hd):
                        dv += p[qb + d] * p[kb + d]
                    var s = dv * scale
                    scores[ki] = s
                    if s > ms:
                        ms = s
                var se = Float32(0.0)
                for ki in range(n):
                    var e = exp(scores[ki] - ms); scores[ki] = e; se += e
                var ie = Float32(1.0) / max(Float32(1.0e-8), se)
                for d in range(hd):
                    var acc = Float32(0.0)
                    for ki in range(n):
                        acc += scores[ki] * ie * p[ki * dd * 3 + dd * 2 + ho + d]
                    att[qi * dd + ho + d] = acc
        var ao = _lin_rows(att, n, db.output)
        for i in range(len(sf)):
            sf[i] += ao[i]
        var fh = _lin_rows(_ln_rows(sf, n, dd), n, db.ff_0)
        for i in range(len(fh)):
            fh[i] = _gelu_v(fh[i])
        var fo = _lin_rows(fh, n, db.ff_2)
        for i in range(len(sf)):
            sf[i] += fo[i]

    # 2. Precompute Keys & Values on shape features and query every voxel via top-K region attention
    var keys = _lin_rows(sf, n, weights.dec_k)
    var vals = _lin_rows(sf, n, weights.dec_v)
    var top_k = max(1, n // max(1, cfg.key_divisor))

    var res = max(4, resolution)
    var grid = List[Float32](capacity=res * res * res)
    var inv_r = Float32(2.0) / Float32(res - 1)
    var scores = List[Float32](length=n, fill=Float32(0.0))
    var used = List[Bool](length=n, fill=False)

    for ix in range(res):
        var x = Float32(ix) * inv_r - Float32(1.0)
        for iy in range(res):
            var y = Float32(iy) * inv_r - Float32(1.0)
            for iz in range(res):
                var z = Float32(iz) * inv_r - Float32(1.0)
                var fe = fourier_embed_xyz(x, y, z, cfg.num_frequencies)
                var q = _lin_rows(fe, 1, weights.query_proj)
                # Top-K key selection (FlashVDM / VecShape `attend_region`)
                for ki in range(n):
                    var dv = Float32(0.0)
                    for d in range(dd):
                        dv += q[d] * keys[ki * dd + d]
                    scores[ki] = dv * scale
                    used[ki] = False
                var sel_idx = List[Int](capacity=top_k)
                var ms = Float32(-1.0e30)
                for _ in range(top_k):
                    var bi = -1
                    var bv = Float32(-1.0e30)
                    for ki in range(n):
                        if not used[ki] and scores[ki] > bv:
                            bv = scores[ki]; bi = ki
                    if bi < 0:
                        break
                    used[bi] = True
                    sel_idx.append(bi)
                    if bv > ms:
                        ms = bv
                var se = Float32(0.0)
                var wts = List[Float32](capacity=len(sel_idx))
                for s_i in range(len(sel_idx)):
                    var e = exp(scores[sel_idx[s_i]] - ms)
                    wts.append(e)
                    se += e
                var ie = Float32(1.0) / max(Float32(1.0e-8), se)
                var feat = List[Float32](length=dd, fill=Float32(0.0))
                for s_i in range(len(sel_idx)):
                    var ki = sel_idx[s_i]
                    var wt = wts[s_i] * ie
                    for d in range(dd):
                        feat[d] += wt * vals[ki * dd + d]
                var sdf_v = _lin_rows(feat, 1, weights.dec_out)[0]
                grid.append(sdf_v)
    return grid^


def decode_vecset_to_mesh(
    weights: VecShapeWeights,
    latents: List[Float32],
    resolution: Int = 12,
    iso_level: Float32 = 0.0,
) -> NativeMesh:
    """Decodes VecSet latents into a watertight coarse `NativeMesh` ready for `direct3d_v3`."""
    var res = max(4, resolution)
    var grid = decode_vecset_sdf_grid(weights, latents, res)
    # Wrap dense coarse grid as a single sparse patch for watertight extraction
    var patches = List[PatchCoord]()
    patches.append(PatchCoord(0, 0, 0, 0))
    return sparse_marching_cubes(grid, patches, res, res, iso_level)
