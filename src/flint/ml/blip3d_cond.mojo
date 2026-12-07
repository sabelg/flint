"""Unified Text / Image / Unposed Multi-View Conditioning Connector (`flint.ml.blip3d_cond`).

Adapts BLIP-3D's unified 3-in-1 conditioning architecture (`arXiv:2612.04855`) to
Flint Engine v5 in 100% Pure Mojo 1.2:
  - Projects VLM text tokens (`[T, d_vlm]`) and 1..4 unposed DINO visual views
    (`[P_v, d_dino]`) through RMSNorm + 2-layer GELU MLP connectors into one
    shared `[N_cond, d_model]` conditioning tensor for O-Voxel flow samplers.
  - Adds modality embeddings (`MODALITY_TEXT`, `MODALITY_SINGLE_IMAGE`,
    `MODALITY_MULTI_VIEW`), camera-free per-view slot embeddings, multi-view
    token-budget pooling, and rectified-flow CFG null-token / velocity blending.

License note: External BLIP-3D pretrained checkpoints are CC-BY-NC-4.0
(non-commercial). No external weights are bundled with Flint.
"""
from std.collections import List
from std.math import exp, sqrt
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor


comptime BLIP3D_CHECKPOINT_LICENSE: String = "CC-BY-NC-4.0"
comptime BLIP3D_COMMERCIAL_SAFE: Bool = False

comptime MODALITY_TEXT: Int = 0
comptime MODALITY_SINGLE_IMAGE: Int = 1
comptime MODALITY_MULTI_VIEW: Int = 2


@always_inline
def _gelu(x: Float32) -> Float32:
    # Fast tanh-free sigmoid approximation: x * sigmoid(1.702 * x)
    var s = Float32(1.0) / (Float32(1.0) + exp(Float32(-1.702) * x))
    return x * s


@always_inline
def _det_weight(idx: Int, seed: UInt64, scale: Float32) -> Float32:
    var x = UInt64(idx + 1) * UInt64(0x9E3779B97F4A7C15) ^ (seed * UInt64(0xBF58476D1CE4E5B9))
    x = (x ^ (x >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * UInt64(0x94D049BB133111EB)
    x = x ^ (x >> 31)
    var u01 = Float32(x & UInt64(0x00FFFFFF)) / Float32(16777215.0)
    return (u01 * Float32(2.0) - Float32(1.0)) * scale


@fieldwise_init
struct Blip3DConnectorConfig(Copyable, Movable):
    var d_vlm: Int
    var d_dino: Int
    var d_model: Int
    var max_views: Int
    var max_visual_tokens_per_view: Int
    var eps: Float32

    @staticmethod
    def compact() -> Self:
        return Self(64, 64, 128, 4, 32, Float32(1e-5))

    @staticmethod
    def trellis2_scale() -> Self:
        return Self(2048, 1024, 1024, 4, 256, Float32(1e-5))


struct Blip3DCondConnector(Copyable, Movable):
    """Unified VLM + DINOv3 multi-modal connector producing `[N_cond, d_model]` flow tokens."""
    var cfg: Blip3DConnectorConfig
    var text_norm: List[Float32]
    var text_w1: List[Float32]  # [d_model, d_vlm]
    var text_b1: List[Float32]  # [d_model]
    var text_w2: List[Float32]  # [d_model, d_model]
    var text_b2: List[Float32]  # [d_model]
    var vis_norm: List[Float32]
    var vis_w1: List[Float32]   # [d_model, d_dino]
    var vis_b1: List[Float32]   # [d_model]
    var vis_w2: List[Float32]   # [d_model, d_model]
    var vis_b2: List[Float32]   # [d_model]
    var mod_emb: List[Float32]  # [3, d_model]
    var view_emb: List[Float32] # [max_views, d_model]
    var null_tok: List[Float32] # [d_model]

    def __init__(out self, cfg: Blip3DConnectorConfig):
        self.cfg = cfg.copy()
        self.text_norm = List[Float32](length=cfg.d_vlm, fill=Float32(1.0))
        self.text_w1 = List[Float32](length=cfg.d_model * cfg.d_vlm, fill=Float32(0.0))
        self.text_b1 = List[Float32](length=cfg.d_model, fill=Float32(0.0))
        self.text_w2 = List[Float32](length=cfg.d_model * cfg.d_model, fill=Float32(0.0))
        self.text_b2 = List[Float32](length=cfg.d_model, fill=Float32(0.0))
        self.vis_norm = List[Float32](length=cfg.d_dino, fill=Float32(1.0))
        self.vis_w1 = List[Float32](length=cfg.d_model * cfg.d_dino, fill=Float32(0.0))
        self.vis_b1 = List[Float32](length=cfg.d_model, fill=Float32(0.0))
        self.vis_w2 = List[Float32](length=cfg.d_model * cfg.d_model, fill=Float32(0.0))
        self.vis_b2 = List[Float32](length=cfg.d_model, fill=Float32(0.0))
        self.mod_emb = List[Float32](length=3 * cfg.d_model, fill=Float32(0.0))
        self.view_emb = List[Float32](length=max(1, cfg.max_views) * cfg.d_model, fill=Float32(0.0))
        self.null_tok = List[Float32](length=cfg.d_model, fill=Float32(0.0))

    @staticmethod
    def init_deterministic(cfg: Blip3DConnectorConfig, seed: UInt64 = 2026) -> Self:
        """Initializes deterministic Xavier-scaled connector weights for zero-checkpoint verification."""
        var c = Blip3DCondConnector(cfg)
        var s_tv = Float32(1.0) / sqrt(Float32(max(1, cfg.d_vlm)))
        var s_dv = Float32(1.0) / sqrt(Float32(max(1, cfg.d_dino)))
        var s_mm = Float32(1.0) / sqrt(Float32(max(1, cfg.d_model)))
        for i in range(len(c.text_w1)):
            c.text_w1[i] = _det_weight(i, seed + 1, s_tv)
        for i in range(len(c.text_w2)):
            c.text_w2[i] = _det_weight(i, seed + 2, s_mm)
        for i in range(len(c.vis_w1)):
            c.vis_w1[i] = _det_weight(i, seed + 3, s_dv)
        for i in range(len(c.vis_w2)):
            c.vis_w2[i] = _det_weight(i, seed + 4, s_mm)
        for i in range(len(c.mod_emb)):
            c.mod_emb[i] = _det_weight(i, seed + 5, Float32(0.08))
        for i in range(len(c.view_emb)):
            c.view_emb[i] = _det_weight(i, seed + 6, Float32(0.08))
        for i in range(len(c.null_tok)):
            c.null_tok[i] = _det_weight(i, seed + 7, Float32(0.05))
        return c^

    @staticmethod
    def load_safetensors(path: String, cfg: Blip3DConnectorConfig) raises -> Self:
        """Loads external BLIP-3D connector weights from a SafeTensors file (CC-BY-NC-4.0 checkpoints stay external)."""
        var weights = SafeTensorWeights(path, 512 << 20)
        var c = Blip3DCondConnector(cfg)
        var dm = cfg.d_model
        c.text_norm = weights.tensor("text_norm.weight", [cfg.d_vlm]).f.copy()
        c.text_w1 = weights.tensor("text_proj.0.weight", [dm, cfg.d_vlm]).f.copy()
        c.text_b1 = weights.tensor("text_proj.0.bias", [dm]).f.copy()
        c.text_w2 = weights.tensor("text_proj.2.weight", [dm, dm]).f.copy()
        c.text_b2 = weights.tensor("text_proj.2.bias", [dm]).f.copy()
        c.vis_norm = weights.tensor("vis_norm.weight", [cfg.d_dino]).f.copy()
        c.vis_w1 = weights.tensor("vis_proj.0.weight", [dm, cfg.d_dino]).f.copy()
        c.vis_b1 = weights.tensor("vis_proj.0.bias", [dm]).f.copy()
        c.vis_w2 = weights.tensor("vis_proj.2.weight", [dm, dm]).f.copy()
        c.vis_b2 = weights.tensor("vis_proj.2.bias", [dm]).f.copy()
        c.mod_emb = weights.tensor("mod_emb.weight", [3, dm]).f.copy()
        c.view_emb = weights.tensor("view_emb.weight", [cfg.max_views, dm]).f.copy()
        c.null_tok = weights.tensor("null_tok", [dm]).f.copy()
        return c^

    def _project_rows(
        self,
        tokens: Tensor,
        d_in: Int,
        norm_w: List[Float32],
        w1: List[Float32],
        b1: List[Float32],
        w2: List[Float32],
        b2: List[Float32],
        modality: Int,
        view_slot: Int,
        add_view: Bool,
    ) -> List[Float32]:
        var n_tok = tokens.shape[0] if len(tokens.shape) >= 2 else 0
        var dm = self.cfg.d_model
        var out = List[Float32](length=n_tok * dm, fill=Float32(0.0))
        if n_tok == 0:
            return out^

        var mod_off = max(0, min(2, modality)) * dm
        var v_off = max(0, min(self.cfg.max_views - 1, view_slot)) * dm
        var normed = List[Float32](length=d_in, fill=Float32(0.0))
        var hidden = List[Float32](length=dm, fill=Float32(0.0))

        for t in range(n_tok):
            var row_off = t * d_in
            var sq = Float32(0.0)
            for j in range(d_in):
                var v = tokens.f[row_off + j]
                sq += v * v
            var inv_rms = Float32(1.0) / sqrt(sq / Float32(max(1, d_in)) + self.cfg.eps)
            for j in range(d_in):
                normed[j] = tokens.f[row_off + j] * inv_rms * norm_w[j]

            for o in range(dm):
                var acc = b1[o]
                var w1_row = o * d_in
                for j in range(d_in):
                    acc += w1[w1_row + j] * normed[j]
                hidden[o] = _gelu(acc)

            var out_row = t * dm
            for o in range(dm):
                var acc = b2[o]
                var w2_row = o * dm
                for j in range(dm):
                    acc += w2[w2_row + j] * hidden[j]
                acc += self.mod_emb[mod_off + o]
                if add_view:
                    acc += self.view_emb[v_off + o]
                out[out_row + o] = acc
        return out^

    def _pool_visual_tokens(self, view: Tensor) -> Tensor:
        """Uniformly stride-pools `[P, d_dino]` down to `<= max_visual_tokens_per_view`."""
        if len(view.shape) < 2:
            return Tensor.zeros([0, self.cfg.d_dino])
        var p = view.shape[0]
        var d = view.shape[1]
        var cap = max(1, self.cfg.max_visual_tokens_per_view)
        if p <= cap:
            return view.copy()
        var out = List[Float32](length=cap * d, fill=Float32(0.0))
        for k in range(cap):
            var s0 = (k * p) // cap
            var s1 = max(s0 + 1, ((k + 1) * p) // cap)
            var inv_cnt = Float32(1.0) / Float32(s1 - s0)
            for j in range(d):
                var acc = Float32(0.0)
                for s in range(s0, s1):
                    acc += view.f[s * d + j]
                out[k * d + j] = acc * inv_cnt
        return Tensor.floats([cap, d], out^)

    def encode_text(self, text_tokens: Tensor) -> Tensor:
        """Encodes text-only prompt tokens `[T, d_vlm]` into unified `[T, d_model]` flow conditioning."""
        var n_tok = text_tokens.shape[0] if len(text_tokens.shape) >= 2 else 0
        var rows = self._project_rows(
            text_tokens,
            self.cfg.d_vlm,
            self.text_norm,
            self.text_w1,
            self.text_b1,
            self.text_w2,
            self.text_b2,
            MODALITY_TEXT,
            0,
            False,
        )
        return Tensor.floats([n_tok, self.cfg.d_model], rows^)

    def encode_single_image(self, dino_tokens: Tensor, text_tokens: Tensor = Tensor()) -> Tensor:
        """Encodes single-image DINO patches `[P, d_dino]` (+ optional text) into `[N_cond, d_model]`."""
        var pooled = self._pool_visual_tokens(dino_tokens)
        var vis_rows = self._project_rows(
            pooled,
            self.cfg.d_dino,
            self.vis_norm,
            self.vis_w1,
            self.vis_b1,
            self.vis_w2,
            self.vis_b2,
            MODALITY_SINGLE_IMAGE,
            0,
            True,
        )
        var n_vis = pooled.shape[0]
        var n_txt = text_tokens.shape[0] if len(text_tokens.shape) >= 2 else 0
        if n_txt == 0:
            return Tensor.floats([n_vis, self.cfg.d_model], vis_rows^)
        var txt_rows = self._project_rows(
            text_tokens,
            self.cfg.d_vlm,
            self.text_norm,
            self.text_w1,
            self.text_b1,
            self.text_w2,
            self.text_b2,
            MODALITY_SINGLE_IMAGE,
            0,
            False,
        )
        var combined = List[Float32](capacity=len(vis_rows) + len(txt_rows))
        for i in range(len(vis_rows)):
            combined.append(vis_rows[i])
        for i in range(len(txt_rows)):
            combined.append(txt_rows[i])
        return Tensor.floats([n_vis + n_txt, self.cfg.d_model], combined^)

    def encode_multiview(self, views: List[Tensor], text_tokens: Tensor = Tensor()) -> Tensor:
        """Encodes 2..4 unposed DINO views (+ optional text) into unified `[N_cond, d_model]`."""
        var n_views = min(len(views), self.cfg.max_views)
        var combined = List[Float32]()
        var total_tok = 0
        for vi in range(n_views):
            var pooled = self._pool_visual_tokens(views[vi])
            var vrows = self._project_rows(
                pooled,
                self.cfg.d_dino,
                self.vis_norm,
                self.vis_w1,
                self.vis_b1,
                self.vis_w2,
                self.vis_b2,
                MODALITY_MULTI_VIEW,
                vi,
                True,
            )
            total_tok += pooled.shape[0]
            for i in range(len(vrows)):
                combined.append(vrows[i])

        var n_txt = text_tokens.shape[0] if len(text_tokens.shape) >= 2 else 0
        if n_txt > 0:
            var trows = self._project_rows(
                text_tokens,
                self.cfg.d_vlm,
                self.text_norm,
                self.text_w1,
                self.text_b1,
                self.text_w2,
                self.text_b2,
                MODALITY_MULTI_VIEW,
                0,
                False,
            )
            total_tok += n_txt
            for i in range(len(trows)):
                combined.append(trows[i])
        return Tensor.floats([total_tok, self.cfg.d_model], combined^)

    def unconditional_tokens(self, num_tokens: Int) -> Tensor:
        """Builds CFG negative conditioning tensor `[num_tokens, d_model]` from learned null token."""
        var n = max(1, num_tokens)
        var dm = self.cfg.d_model
        var out = List[Float32](length=n * dm, fill=Float32(0.0))
        for t in range(n):
            var off = t * dm
            for j in range(dm):
                out[off + j] = self.null_tok[j]
        return Tensor.floats([n, dm], out^)


def blend_cfg_velocity(v_cond: Tensor, v_uncond: Tensor, guidance_scale: Float32 = Float32(5.0)) -> Tensor:
    """Rectified-flow Classifier-Free Guidance: `v_uncond + scale * (v_cond - v_uncond)`."""
    var n = min(len(v_cond.f), len(v_uncond.f))
    var out = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        var vu = v_uncond.f[i]
        out[i] = vu + guidance_scale * (v_cond.f[i] - vu)
    return Tensor.floats(v_cond.shape.copy(), out^)
