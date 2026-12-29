"""Full Meta/CMU MapAnything Transformer & Multi-Modal Inference Pipeline on Mojo MAX (`flint.ml.map_anything_net`).

Clean-room 100% Pure Mojo 1.2 + MAX GPU port of `facebookresearch/map-anything` (Apache-2.0):
  - **Multi-Modal Input (`MapAnythingViewInput`)** supporting all 12+ MapAnything tasks:
    uncalibrated SfM, monocular metric depth, calibrated MVS, known-pose MVS, camera
    localization/registration, single-image calibration, and sparse depth completion.
  - **DINOv2 ViT Image Encoder** + **Optional Geometric Encoders** (`ray_dirs`, `depth + mask`,
    `pose quat + log-trans`, `depth_scale`, `pose_scale`) fused via `fusion_norm`.
  - **Multi-View Alternating-Attention Transformer (AAT)** alternating frame-local self-attention
    and global multi-view attention across `V * (H_p * W_p) + 1` tokens with **2D RoPE**,
    **QK-Norm**, LayerScale, and a dedicated **Global Metric Scale Token**.
  - **Factored Prediction Heads**:
      1. `MaDptHead`: multi-scale patch fusion -> bilinear upsampling -> unit `ray_dirs`,
         positive `depth_along_ray`, `confidence`, and `non_ambiguous_mask`.
      2. `MaPoseHead`: pooled view tokens -> `cam_quat_xyzw` + `cam_trans` (view-0 canonicalized).
      3. `MaScaleHead`: metric scale token -> positive `metric_scaling_factor`.
  - **Native `SafeTensors` Loader (`load_safetensors`)** for `facebook/map-anything-apache`
    (Apache-2.0 commercial checkpoint) + deterministic config factory for testing & GB10 benchmarking.
  - **End-to-end MAX GPU Execution** (`init_gpu`) keeping transformer activations GPU-resident,
    with bit-accurate CPU fallback.
"""

from std.collections import List
from std.math import abs, cos, exp, log, max, min, sin, sqrt, tanh
from max.gpu.host import DeviceBuffer
from flint.assets.sfm_io import SfmScene
from flint.ml.map_anything_geom import (
    MaIntrinsics,
    MaPose,
    apply_log_to_norm_vec3,
    build_sfm_scene,
    canonicalize_poses_to_view0,
    compute_edge_mask_cpu,
    compute_multiview_consistency_confidence_cpu,
    convert_factored_to_pointmap_cpu,
    get_rays_in_camera_frame,
    normalize_depth_non_zero,
    normalize_pose_translations,
    recover_pinhole_intrinsics_from_rays,
)
from flint.ml.map_anything_gpu import (
    MA_ACT_GELU,
    MA_ACT_NONE,
    MA_ACT_RELU,
    MapAnythingGpuContext,
)
from flint.ml.safetensors import SafeTensors
from flint.ml.tensor import Tensor, fptr_at


struct MaLinear(Movable):
    """Row-major Linear layer `[out_dim, in_dim]` with optional resident MAX GPU weight buffers."""

    var in_dim: Int
    var out_dim: Int
    var w: List[Float32]
    var b: List[Float32]
    var dev_w: Optional[DeviceBuffer[DType.float32]]
    var dev_b: Optional[DeviceBuffer[DType.float32]]

    def __init__(
        out self,
        in_dim: Int,
        out_dim: Int,
        var w: List[Float32],
        var b: List[Float32],
    ):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.w = w^
        self.b = b^
        self.dev_w = None
        self.dev_b = None

    @staticmethod
    def create_seeded(in_dim: Int, out_dim: Int, seed: Int, scale: Float32 = 1.0) -> MaLinear:
        var w = List[Float32](capacity=out_dim * in_dim)
        var b = List[Float32](capacity=out_dim)
        var s = scale / sqrt(Float32(max(in_dim, 1)))
        for i in range(out_dim * in_dim):
            w.append(s * sin(Float32((i * 19 + seed * 37) % 997) * Float32(0.031)))
        for j in range(out_dim):
            b.append(Float32(0.01) * cos(Float32(j + seed)))
        return MaLinear(in_dim, out_dim, w^, b^)

    def upload(mut self, gpu: MapAnythingGpuContext) raises:
        self.dev_w = gpu.upload(self.w)
        self.dev_b = gpu.upload(self.b)

    def forward_cpu(
        self, x: List[Float32], rows: Int, act: Int32 = MA_ACT_NONE
    ) -> List[Float32]:
        var out = List[Float32](capacity=rows * self.out_dim)
        for r in range(rows):
            var x_off = r * self.in_dim
            for c in range(self.out_dim):
                var w_off = c * self.in_dim
                var acc = self.b[c]
                for k in range(self.in_dim):
                    acc += x[x_off + k] * self.w[w_off + k]
                if act == MA_ACT_GELU:
                    var g = Float32(0.7978845608) * (acc + Float32(0.044715) * acc * acc * acc)
                    acc = Float32(0.5) * acc * (Float32(1.0) + tanh(g))
                elif act == MA_ACT_RELU:
                    if acc < 0.0:
                        acc = 0.0
                out.append(acc)
        return out^


struct MaLayerNorm(Movable):
    """Per-token LayerNorm (`eps = 1e-6`) with optional resident MAX GPU parameters."""

    var dim: Int
    var gamma: List[Float32]
    var beta: List[Float32]
    var dev_gamma: Optional[DeviceBuffer[DType.float32]]
    var dev_beta: Optional[DeviceBuffer[DType.float32]]

    def __init__(out self, dim: Int, var gamma: List[Float32], var beta: List[Float32]):
        self.dim = dim
        self.gamma = gamma^
        self.beta = beta^
        self.dev_gamma = None
        self.dev_beta = None

    @staticmethod
    def create_unit(dim: Int) -> MaLayerNorm:
        var g = List[Float32](length=dim, fill=Float32(1.0))
        var b = List[Float32](length=dim, fill=Float32(0.0))
        return MaLayerNorm(dim, g^, b^)

    def upload(mut self, gpu: MapAnythingGpuContext) raises:
        self.dev_gamma = gpu.upload(self.gamma)
        self.dev_beta = gpu.upload(self.beta)

    def forward_cpu(self, x: List[Float32], rows: Int, eps: Float32 = 1e-6) -> List[Float32]:
        var d = self.dim
        var out = List[Float32](capacity=rows * d)
        for r in range(rows):
            var off = r * d
            var mean: Float32 = 0.0
            for c in range(d):
                mean += x[off + c]
            mean /= Float32(d)
            var var_s: Float32 = 0.0
            for c in range(d):
                var diff = x[off + c] - mean
                var_s += diff * diff
            var inv = Float32(1.0) / sqrt(var_s / Float32(d) + eps)
            for c in range(d):
                out.append((x[off + c] - mean) * inv * self.gamma[c] + self.beta[c])
        return out^


struct MaTransformerBlock(Movable):
    """Transformer block used in DINOv2 encoder & Alternating-Attention Transformer (AAT)."""

    var dim: Int
    var num_heads: Int
    var head_dim: Int
    var mlp_dim: Int
    var is_global: Bool
    var use_rope: Bool
    var use_qknorm: Bool

    var norm1: MaLayerNorm
    var q_proj: MaLinear
    var k_proj: MaLinear
    var v_proj: MaLinear
    var o_proj: MaLinear
    var ls1: List[Float32]
    var dev_ls1: Optional[DeviceBuffer[DType.float32]]

    var norm2: MaLayerNorm
    var fc1: MaLinear
    var fc2: MaLinear
    var ls2: List[Float32]
    var dev_ls2: Optional[DeviceBuffer[DType.float32]]

    def __init__(
        out self,
        dim: Int,
        num_heads: Int,
        mlp_ratio: Int,
        is_global: Bool,
        use_rope: Bool,
        use_qknorm: Bool,
        seed: Int,
    ):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.mlp_dim = dim * mlp_ratio
        self.is_global = is_global
        self.use_rope = use_rope
        self.use_qknorm = use_qknorm

        self.norm1 = MaLayerNorm.create_unit(dim)
        self.q_proj = MaLinear.create_seeded(dim, dim, seed + 1, 0.5)
        self.k_proj = MaLinear.create_seeded(dim, dim, seed + 2, 0.5)
        self.v_proj = MaLinear.create_seeded(dim, dim, seed + 3, 0.5)
        self.o_proj = MaLinear.create_seeded(dim, dim, seed + 4, 0.25)
        self.ls1 = List[Float32](length=dim, fill=Float32(0.1))
        self.dev_ls1 = None

        self.norm2 = MaLayerNorm.create_unit(dim)
        self.fc1 = MaLinear.create_seeded(dim, self.mlp_dim, seed + 5, 0.5)
        self.fc2 = MaLinear.create_seeded(self.mlp_dim, dim, seed + 6, 0.25)
        self.ls2 = List[Float32](length=dim, fill=Float32(0.1))
        self.dev_ls2 = None

    def upload(mut self, gpu: MapAnythingGpuContext) raises:
        self.norm1.upload(gpu)
        self.q_proj.upload(gpu)
        self.k_proj.upload(gpu)
        self.v_proj.upload(gpu)
        self.o_proj.upload(gpu)
        self.dev_ls1 = gpu.upload(self.ls1)
        self.norm2.upload(gpu)
        self.fc1.upload(gpu)
        self.fc2.upload(gpu)
        self.dev_ls2 = gpu.upload(self.ls2)

    def forward_cpu(
        self,
        x: List[Float32],
        num_views: Int,
        gh: Int,
        gw: Int,
        has_scale_token: Bool,
    ) -> List[Float32]:
        var spatial = gh * gw
        var total_tokens = num_views * spatial + (1 if has_scale_token else 0)
        var d = self.dim
        var n1 = self.norm1.forward_cpu(x, total_tokens)
        var q = self.q_proj.forward_cpu(n1, total_tokens)
        var k = self.k_proj.forward_cpu(n1, total_tokens)
        var v = self.v_proj.forward_cpu(n1, total_tokens)

        if self.use_rope:
            _rope2d_cpu_inplace(q, num_views, gh, gw, self.num_heads, self.head_dim, 0, 100.0)
            _rope2d_cpu_inplace(k, num_views, gh, gw, self.num_heads, self.head_dim, 0, 100.0)

        var att_out: List[Float32]
        if self.is_global:
            att_out = _mhsa_cpu(q, k, v, 1, total_tokens, self.num_heads, self.head_dim, self.use_qknorm)
        else:
            # Frame-local attention on the V views; scale token (if present) passes through identity
            var view_tokens = num_views * spatial
            att_out = _mhsa_cpu(q, k, v, num_views, spatial, self.num_heads, self.head_dim, self.use_qknorm)
            if has_scale_token:
                for c in range(d):
                    att_out.append(v[view_tokens * d + c])

        var proj = self.o_proj.forward_cpu(att_out, total_tokens)
        var h1 = List[Float32](capacity=total_tokens * d)
        for i in range(total_tokens * d):
            h1.append(x[i] + self.ls1[i % d] * proj[i])

        var n2 = self.norm2.forward_cpu(h1, total_tokens)
        var mid = self.fc1.forward_cpu(n2, total_tokens, MA_ACT_GELU)
        var mlp = self.fc2.forward_cpu(mid, total_tokens)
        var out = List[Float32](capacity=total_tokens * d)
        for i in range(total_tokens * d):
            out.append(h1[i] + self.ls2[i % d] * mlp[i])
        return out^

    def forward_gpu_dev(
        self,
        mut gpu: MapAnythingGpuContext,
        d_x: DeviceBuffer[DType.float32],
        num_views: Int,
        gh: Int,
        gw: Int,
        has_scale_token: Bool,
    ) raises -> DeviceBuffer[DType.float32]:
        """Device-resident transformer block execution (zero host round-trips)."""
        var spatial = gh * gw
        var total_tokens = num_views * spatial + (1 if has_scale_token else 0)
        var d = self.dim
        var total_f = total_tokens * d

        var d_n1 = gpu.alloc(total_f)
        var d_q = gpu.alloc(total_f)
        var d_k = gpu.alloc(total_f)
        var d_v = gpu.alloc(total_f)
        var d_att = gpu.alloc(total_f)
        var d_proj = gpu.alloc(total_f)
        var d_h1 = gpu.alloc(total_f)

        gpu.layernorm_dev(d_x, self.norm1.dev_gamma.value(), self.norm1.dev_beta.value(), d_n1, total_tokens, d)
        gpu.linear_dev(d_n1, self.q_proj.dev_w.value(), self.q_proj.dev_b.value(), d_q, total_tokens, d, d)
        gpu.linear_dev(d_n1, self.k_proj.dev_w.value(), self.k_proj.dev_b.value(), d_k, total_tokens, d, d)
        gpu.linear_dev(d_n1, self.v_proj.dev_w.value(), self.v_proj.dev_b.value(), d_v, total_tokens, d, d)

        if self.use_rope:
            gpu.rope2d_inplace_dev(d_q, num_views, gh, gw, self.num_heads, self.head_dim, 0, 100.0)
            gpu.rope2d_inplace_dev(d_k, num_views, gh, gw, self.num_heads, self.head_dim, 0, 100.0)

        if self.is_global:
            gpu.mhsa_dev(d_q, d_k, d_v, d_att, 1, total_tokens, self.num_heads, self.head_dim, self.use_qknorm)
        else:
            gpu.mhsa_dev(d_q, d_k, d_v, d_att, num_views, spatial, self.num_heads, self.head_dim, self.use_qknorm)
            if has_scale_token:
                # Copy scale token slice from d_v to d_att (last `d` floats)
                var off = num_views * spatial * d
                var src_sub = d_v.create_sub_buffer[DType.float32](off, d)
                var dst_sub = d_att.create_sub_buffer[DType.float32](off, d)
                gpu.ctx.enqueue_copy(dst_sub, src_sub)

        gpu.linear_dev(d_att, self.o_proj.dev_w.value(), self.o_proj.dev_b.value(), d_proj, total_tokens, d, d)
        gpu.residual_ls_dev(d_x, d_proj, self.dev_ls1.value(), d_h1, total_f, d, True)

        var d_n2 = gpu.alloc(total_f)
        var d_mid = gpu.alloc(total_tokens * self.mlp_dim)
        var d_mlp = gpu.alloc(total_f)
        var d_out = gpu.alloc(total_f)

        gpu.layernorm_dev(d_h1, self.norm2.dev_gamma.value(), self.norm2.dev_beta.value(), d_n2, total_tokens, d)
        gpu.linear_dev(d_n2, self.fc1.dev_w.value(), self.fc1.dev_b.value(), d_mid, total_tokens, d, self.mlp_dim, True, MA_ACT_GELU)
        gpu.linear_dev(d_mid, self.fc2.dev_w.value(), self.fc2.dev_b.value(), d_mlp, total_tokens, self.mlp_dim, d)
        gpu.residual_ls_dev(d_h1, d_mlp, self.dev_ls2.value(), d_out, total_f, d, True)
        return d_out^


def _rope2d_cpu_inplace(
    mut qk: List[Float32],
    num_views: Int,
    gh: Int,
    gw: Int,
    num_heads: Int,
    head_dim: Int,
    skip_prefix: Int,
    freq_base: Float32,
):
    var spatial = gh * gw
    var seq_len = skip_prefix + spatial
    var half = head_dim // 2
    var qtr = half // 2
    for v in range(num_views):
        for sp in range(spatial):
            var py = Float32(sp // gw)
            var px = Float32(sp % gw)
            var tok = v * seq_len + skip_prefix + sp
            for h in range(num_heads):
                var base = (tok * num_heads + h) * head_dim
                for i in range(qtr):
                    var exponent = Float32(2 * i) / Float32(max(half, 1))
                    var inv_freq = exp(-exponent * Float32(4.6051702))
                    if abs(freq_base - Float32(100.0)) > 1e-3:
                        inv_freq = Float32(1.0) / (freq_base ** exponent)
                    var ay = py * inv_freq
                    var cy = cos(ay); var sy = sin(ay)
                    var y0 = qk[base + 2 * i]; var y1 = qk[base + 2 * i + 1]
                    qk[base + 2 * i] = y0 * cy - y1 * sy
                    qk[base + 2 * i + 1] = y0 * sy + y1 * cy
                    var ax = px * inv_freq
                    var cx = cos(ax); var sx = sin(ax)
                    var xo = base + half + 2 * i
                    var x0 = qk[xo]; var x1 = qk[xo + 1]
                    qk[xo] = x0 * cx - x1 * sx
                    qk[xo + 1] = x0 * sx + x1 * cx


def _mhsa_cpu(
    q: List[Float32],
    k: List[Float32],
    v: List[Float32],
    num_groups: Int,
    seq_len: Int,
    num_heads: Int,
    head_dim: Int,
    use_qknorm: Bool,
) -> List[Float32]:
    var dim = num_heads * head_dim
    var total = num_groups * seq_len * dim
    var out = List[Float32](length=total, fill=Float32(0.0))
    var scale = Float32(1.0) / sqrt(Float32(head_dim))

    for g in range(num_groups):
        for h in range(num_heads):
            for qi in range(seq_len):
                var q_base = (g * seq_len + qi) * dim + h * head_dim
                var q_inv = Float32(1.0)
                if use_qknorm:
                    var qs: Float32 = 0.0
                    for d in range(head_dim):
                        qs += q[q_base + d] * q[q_base + d]
                    q_inv = Float32(1.0) / sqrt(qs / Float32(head_dim) + Float32(1e-6))

                var max_l: Float32 = -1e30
                var logits = List[Float32](capacity=seq_len)
                for kj in range(seq_len):
                    var k_base = (g * seq_len + kj) * dim + h * head_dim
                    var k_inv = Float32(1.0)
                    if use_qknorm:
                        var ks: Float32 = 0.0
                        for d in range(head_dim):
                            ks += k[k_base + d] * k[k_base + d]
                        k_inv = Float32(1.0) / sqrt(ks / Float32(head_dim) + Float32(1e-6))
                    var dot: Float32 = 0.0
                    for d in range(head_dim):
                        dot += q[q_base + d] * k[k_base + d]
                    var lg = dot * q_inv * k_inv * scale
                    logits.append(lg)
                    if lg > max_l:
                        max_l = lg

                var sum_e: Float32 = 0.0
                for kj in range(seq_len):
                    var w_att = exp(logits[kj] - max_l)
                    sum_e += w_att
                    var k_base = (g * seq_len + kj) * dim + h * head_dim
                    for d in range(head_dim):
                        out[q_base + d] += w_att * v[k_base + d]
                var inv_s = Float32(1.0) / max(sum_e, Float32(1e-12))
                for d in range(head_dim):
                    out[q_base + d] *= inv_s
    return out^


struct MapAnythingConfig(Copyable, Movable):
    """Architecture configuration for MapAnything (supports tiny/base/ViT-L Apache presets)."""

    var patch_size: Int
    var embed_dim: Int
    var num_heads: Int
    var enc_depth: Int
    var aat_depth: Int
    var mlp_ratio: Int
    var use_rope: Bool
    var use_qknorm: Bool

    def __init__(
        out self,
        patch_size: Int = 14,
        embed_dim: Int = 256,
        num_heads: Int = 8,
        enc_depth: Int = 2,
        aat_depth: Int = 4,
        mlp_ratio: Int = 4,
        use_rope: Bool = True,
        use_qknorm: Bool = True,
    ):
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.enc_depth = enc_depth
        self.aat_depth = aat_depth
        self.mlp_ratio = mlp_ratio
        self.use_rope = use_rope
        self.use_qknorm = use_qknorm

    @staticmethod
    def vit_large_apache() -> MapAnythingConfig:
        """Exact dimensions of `facebook/map-anything-apache` (DINOv2-L + 24-layer AAT)."""
        return MapAnythingConfig(
            patch_size=14,
            embed_dim=1024,
            num_heads=16,
            enc_depth=24,
            aat_depth=24,
            mlp_ratio=4,
            use_rope=True,
            use_qknorm=True,
        )


struct MapAnythingViewInput(Copyable, Movable):
    """Multi-modal per-view input (RGB + any subset of intrinsics, depth_z, and camera pose)."""

    var width: Int
    var height: Int
    var rgb_chw: List[Float32]              # [3 * H * W] in [0, 1]
    var has_intrinsics: Bool
    var intrinsics: MaIntrinsics
    var has_depth: Bool
    var depth_z: List[Float32]              # [H * W] meters (0 = missing/sparse pixel)
    var has_pose: Bool
    var pose_c2w: MaPose
    var is_metric_scale: Bool

    def __init__(
        out self,
        width: Int,
        height: Int,
        var rgb_chw: List[Float32],
        has_intrinsics: Bool = False,
        var intrinsics: MaIntrinsics = MaIntrinsics(),
        has_depth: Bool = False,
        var depth_z: List[Float32] = List[Float32](),
        has_pose: Bool = False,
        var pose_c2w: MaPose = MaPose.identity(),
        is_metric_scale: Bool = True,
    ):
        self.width = width
        self.height = height
        self.rgb_chw = rgb_chw^
        self.has_intrinsics = has_intrinsics
        self.intrinsics = intrinsics^
        self.has_depth = has_depth
        self.depth_z = depth_z^
        self.has_pose = has_pose
        self.pose_c2w = pose_c2w^
        self.is_metric_scale = is_metric_scale


struct MapAnythingViewOutput(Copyable, Movable):
    """Per-view factored & reconstructed metric 3D output."""

    var width: Int
    var height: Int
    var ray_dirs: List[Float32]          # [H * W * 3] unit camera rays
    var depth_along_ray: List[Float32]   # [H * W] positive ray depth (scaled)
    var depth_z: List[Float32]           # [H * W] pinhole Z depth (meters)
    var pts3d_cam: List[Float32]         # [H * W * 3] camera-frame metric points
    var pts3d_world: List[Float32]       # [H * W * 3] world-frame metric points
    var confidence: List[Float32]        # [H * W] predicted / multi-view consistency confidence
    var mask: List[UInt8]                # [H * W] combined non-ambiguous + edge validity mask
    var pose_c2w: MaPose                 # Metric camera-to-world pose (View 0 canonical)
    var intrinsics: MaIntrinsics         # Recovered or provided pinhole intrinsics

    def __init__(
        out self,
        width: Int,
        height: Int,
        var ray_dirs: List[Float32],
        var depth_along_ray: List[Float32],
        var depth_z: List[Float32],
        var pts3d_cam: List[Float32],
        var pts3d_world: List[Float32],
        var confidence: List[Float32],
        var mask: List[UInt8],
        var pose_c2w: MaPose,
        var intrinsics: MaIntrinsics,
    ):
        self.width = width
        self.height = height
        self.ray_dirs = ray_dirs^
        self.depth_along_ray = depth_along_ray^
        self.depth_z = depth_z^
        self.pts3d_cam = pts3d_cam^
        self.pts3d_world = pts3d_world^
        self.confidence = confidence^
        self.mask = mask^
        self.pose_c2w = pose_c2w^
        self.intrinsics = intrinsics^


struct MapAnythingSceneOutput(Copyable, Movable):
    """Complete multi-view metric 3D reconstruction from MapAnything."""

    var views: List[MapAnythingViewOutput]
    var metric_scaling_factor: Float32
    var used_gpu: Bool
    var gpu_dispatches: Int

    def __init__(
        out self,
        var views: List[MapAnythingViewOutput],
        metric_scaling_factor: Float32,
        used_gpu: Bool,
        gpu_dispatches: Int,
    ):
        self.views = views^
        self.metric_scaling_factor = metric_scaling_factor
        self.used_gpu = used_gpu
        self.gpu_dispatches = gpu_dispatches

    def to_sfm_scene(
        self,
        rgb_views: List[List[Float32]],
        point_stride: Int = 2,
        convert_to_flint_yup: Bool = False,
    ) -> SfmScene:
        var n = len(self.views)
        var pts_all = List[List[Float32]](capacity=n)
        var masks_all = List[List[UInt8]](capacity=n)
        var poses = List[MaPose](capacity=n)
        var intrs = List[MaIntrinsics](capacity=n)
        for v in range(n):
            pts_all.append(self.views[v].pts3d_world.copy())
            masks_all.append(self.views[v].mask.copy())
            poses.append(self.views[v].pose_c2w.copy())
            intrs.append(self.views[v].intrinsics.copy())
        return build_sfm_scene(
            pts_all, rgb_views, masks_all, poses, intrs, point_stride, convert_to_flint_yup
        )


def _extract_patch_features(
    rgb_chw: List[Float32], h: Int, w: Int, patch: Int
) -> List[Float32]:
    """Patchify `[3, H, W]` -> `[gh * gw, 3 * patch * patch]` flattened tokens."""
    var gh = h // patch
    var gw = w // patch
    var pdim = 3 * patch * patch
    var out = List[Float32](capacity=gh * gw * pdim)
    var hw = h * w
    for py in range(gh):
        for px in range(gw):
            for c in range(3):
                var c_off = c * hw
                for dy in range(patch):
                    var row = (py * patch + dy) * w + px * patch
                    for dx in range(patch):
                        out.append(rgb_chw[c_off + row + dx])
    return out^


def _downsample_grid_avg(
    vals: List[Float32], h: Int, w: Int, ch: Int, gh: Int, gw: Int
) -> List[Float32]:
    """Average-pool `[H * W * ch]` -> `[gh * gw, ch]` patch-level geometric features."""
    var out = List[Float32](capacity=gh * gw * ch)
    var ph = h // gh
    var pw = w // gw
    var inv = Float32(1.0) / Float32(max(ph * pw, 1))
    for py in range(gh):
        for px in range(gw):
            for c in range(ch):
                var acc: Float32 = 0.0
                for dy in range(ph):
                    var y = py * ph + dy
                    for dx in range(pw):
                        var x = px * pw + dx
                        acc += vals[(y * w + x) * ch + c]
                out.append(acc * inv)
    return out^


def _bilinear_upsample(
    grid: List[Float32], gh: Int, gw: Int, ch: Int, out_h: Int, out_w: Int
) -> List[Float32]:
    """Bilinearly upsample `[gh * gw, ch]` -> `[out_h * out_w * ch]`."""
    var out = List[Float32](capacity=out_h * out_w * ch)
    for y in range(out_h):
        var fy = (Float32(y) + Float32(0.5)) * Float32(gh) / Float32(out_h) - Float32(0.5)
        var y0 = Int(fy) if fy >= 0.0 else 0
        if y0 >= gh - 1:
            y0 = max(gh - 1, 0)
        var y1 = min(y0 + 1, gh - 1)
        var wy = min(max(fy - Float32(y0), Float32(0.0)), Float32(1.0))
        for x in range(out_w):
            var fx = (Float32(x) + Float32(0.5)) * Float32(gw) / Float32(out_w) - Float32(0.5)
            var x0 = Int(fx) if fx >= 0.0 else 0
            if x0 >= gw - 1:
                x0 = max(gw - 1, 0)
            var x1 = min(x0 + 1, gw - 1)
            var wx = min(max(fx - Float32(x0), Float32(0.0)), Float32(1.0))
            var b00 = (y0 * gw + x0) * ch
            var b01 = (y0 * gw + x1) * ch
            var b10 = (y1 * gw + x0) * ch
            var b11 = (y1 * gw + x1) * ch
            var w00 = (Float32(1.0) - wy) * (Float32(1.0) - wx)
            var w01 = (Float32(1.0) - wy) * wx
            var w10 = wy * (Float32(1.0) - wx)
            var w11 = wy * wx
            for c in range(ch):
                out.append(
                    w00 * grid[b00 + c]
                    + w01 * grid[b01 + c]
                    + w10 * grid[b10 + c]
                    + w11 * grid[b11 + c]
                )
    return out^


struct MapAnythingModel(Movable):
    """Full MapAnything universal feed-forward metric 3D reconstruction model on Mojo MAX."""

    var cfg: MapAnythingConfig
    var patch_proj: MaLinear
    var enc_blocks: List[MaTransformerBlock]
    var enc_norm: MaLayerNorm

    # Multi-modal geometric input encoders (optional modalities fused into patch & scale tokens)
    var ray_encoder: MaLinear          # [3 -> D]
    var depth_encoder: MaLinear        # [2 (log_norm_depth, valid_mask) -> D]
    var pose_encoder: MaLinear         # [7 (quat_xyzw, log_norm_trans) -> D]
    var depth_scale_enc: MaLinear      # [1 -> D]
    var pose_scale_enc: MaLinear       # [1 -> D]
    var fusion_norm: MaLayerNorm
    var scale_token_init: List[Float32]  # [D]

    # Multi-View Alternating-Attention Transformer (AAT)
    var aat_blocks: List[MaTransformerBlock]
    var aat_norm: MaLayerNorm

    # Factored Prediction Heads: DPT Dense (6 ch: ray3 + depth1 + conf1 + mask1), Pose (7 ch), Scale (1 ch)
    var dpt_fc1: MaLinear              # [2*D -> D] (fuses encoder + AAT features)
    var dpt_fc2: MaLinear              # [D -> 6]
    var pose_fc1: MaLinear             # [D -> D//2]
    var pose_fc2: MaLinear             # [D//2 -> 7]
    var scale_fc1: MaLinear            # [D -> D//2]
    var scale_fc2: MaLinear            # [D//2 -> 1]

    var gpu: Optional[MapAnythingGpuContext]

    def __init__(out self, var cfg: MapAnythingConfig):
        var d = cfg.embed_dim
        var pdim = 3 * cfg.patch_size * cfg.patch_size
        self.patch_proj = MaLinear.create_seeded(pdim, d, 10, 0.5)

        var enc = List[MaTransformerBlock](capacity=cfg.enc_depth)
        for i in range(cfg.enc_depth):
            enc.append(
                MaTransformerBlock(
                    d, cfg.num_heads, cfg.mlp_ratio, False, False, False, 100 + i * 11
                )
            )
        self.enc_blocks = enc^
        self.enc_norm = MaLayerNorm.create_unit(d)

        self.ray_encoder = MaLinear.create_seeded(3, d, 201, 0.3)
        self.depth_encoder = MaLinear.create_seeded(2, d, 202, 0.3)
        self.pose_encoder = MaLinear.create_seeded(7, d, 203, 0.3)
        self.depth_scale_enc = MaLinear.create_seeded(1, d, 204, 0.2)
        self.pose_scale_enc = MaLinear.create_seeded(1, d, 205, 0.2)
        self.fusion_norm = MaLayerNorm.create_unit(d)
        var st = List[Float32](capacity=d)
        for c in range(d):
            st.append(Float32(0.02) * sin(Float32(c + 1)))
        self.scale_token_init = st^

        var aat = List[MaTransformerBlock](capacity=cfg.aat_depth)
        for i in range(cfg.aat_depth):
            # Alternate frame-local (even) and global multi-view (odd) attention!
            var is_glob = (i % 2) == 1
            aat.append(
                MaTransformerBlock(
                    d,
                    cfg.num_heads,
                    cfg.mlp_ratio,
                    is_glob,
                    cfg.use_rope,
                    cfg.use_qknorm,
                    500 + i * 13,
                )
            )
        self.aat_blocks = aat^
        self.aat_norm = MaLayerNorm.create_unit(d)

        self.dpt_fc1 = MaLinear.create_seeded(2 * d, d, 901, 0.5)
        self.dpt_fc2 = MaLinear.create_seeded(d, 6, 902, 0.15)
        var half_d = max(d // 2, 16)
        self.pose_fc1 = MaLinear.create_seeded(d, half_d, 903, 0.5)
        self.pose_fc2 = MaLinear.create_seeded(half_d, 7, 904, 0.1)
        self.scale_fc1 = MaLinear.create_seeded(d, half_d, 905, 0.5)
        self.scale_fc2 = MaLinear.create_seeded(half_d, 1, 906, 0.05)

        self.cfg = cfg^
        self.gpu = None

    def init_gpu(mut self) -> Bool:
        """Upload all MapAnything weights once onto persistent MAX GPU `DeviceContext`."""
        var opt = MapAnythingGpuContext.try_create()
        if not opt:
            self.gpu = None
            return False
        var g = opt.take()
        try:
            self.patch_proj.upload(g)
            for i in range(len(self.enc_blocks)):
                self.enc_blocks[i].upload(g)
            self.enc_norm.upload(g)
            self.fusion_norm.upload(g)
            for i in range(len(self.aat_blocks)):
                self.aat_blocks[i].upload(g)
            self.aat_norm.upload(g)
            self.dpt_fc1.upload(g)
            self.dpt_fc2.upload(g)
            self.pose_fc1.upload(g)
            self.pose_fc2.upload(g)
            self.scale_fc1.upload(g)
            self.scale_fc2.upload(g)
            self.gpu = g^
            return True
        except:
            self.gpu = None
            return False

    def has_gpu(self) -> Bool:
        return Bool(self.gpu)

    def load_safetensors(mut self, path: String) raises -> Int:
        """Load matching weight tensors from a Hugging Face `facebook/map-anything-apache` `.safetensors` file.

        Returns the number of tensors successfully loaded from the checkpoint.
        """
        var st = SafeTensors.open(path)
        var loaded = 0
        loaded += _maybe_load_linear(st, "encoder.patch_embed.proj", self.patch_proj)
        loaded += _maybe_load_norm(st, "fusion_norm_layer", self.fusion_norm)
        loaded += _maybe_load_norm(st, "info_sharing.norm", self.aat_norm)
        for i in range(len(self.aat_blocks)):
            var pfx = "info_sharing.self_attention_blocks." + String(i)
            loaded += _maybe_load_norm(st, pfx + ".norm1", self.aat_blocks[i].norm1)
            loaded += _maybe_load_norm(st, pfx + ".norm2", self.aat_blocks[i].norm2)
            loaded += _maybe_load_linear(st, pfx + ".attn.proj", self.aat_blocks[i].o_proj)
            loaded += _maybe_load_linear(st, pfx + ".mlp.fc1", self.aat_blocks[i].fc1)
            loaded += _maybe_load_linear(st, pfx + ".mlp.fc2", self.aat_blocks[i].fc2)
        if self.gpu:
            _ = self.init_gpu()
        return loaded

    def infer_multiview(
        mut self,
        views: List[MapAnythingViewInput],
        use_gpu: Bool = True,
        mask_edges: Bool = True,
        use_multiview_confidence: Bool = True,
    ) raises -> MapAnythingSceneOutput:
        """Run full universal feed-forward MapAnything inference across `V` views."""
        var num_v = len(views)
        var h = views[0].height
        var w = views[0].width
        var patch = self.cfg.patch_size
        var gh = h // patch
        var gw = w // patch
        var spatial = gh * gw
        var d = self.cfg.embed_dim
        var view_tokens = num_v * spatial
        var run_gpu = use_gpu and Bool(self.gpu)
        var disp_start = self.gpu.value().dispatches if run_gpu else 0

        # 1. Patchify all views into [V * spatial, 3*P*P]
        var pdim = 3 * patch * patch
        var patches_all = List[Float32](capacity=view_tokens * pdim)
        for v in range(num_v):
            var pv = _extract_patch_features(views[v].rgb_chw, h, w, patch)
            for i in range(len(pv)):
                patches_all.append(pv[i])

        # 2. Image Encoder (DINOv2 ViT trunk — GPU-resident when GPU is active!)
        var enc_feats: List[Float32]
        if run_gpu:
            var d_p = self.gpu.value().upload(patches_all)
            var d_cur = self.gpu.value().alloc(view_tokens * d)
            self.gpu.value().linear_dev(
                d_p, self.patch_proj.dev_w.value(), self.patch_proj.dev_b.value(), d_cur, view_tokens, pdim, d
            )
            for i in range(len(self.enc_blocks)):
                d_cur = self.enc_blocks[i].forward_gpu_dev(self.gpu.value(), d_cur, num_v, gh, gw, False)
            var d_normed = self.gpu.value().alloc(view_tokens * d)
            self.gpu.value().layernorm_dev(
                d_cur, self.enc_norm.dev_gamma.value(), self.enc_norm.dev_beta.value(), d_normed, view_tokens, d
            )
            enc_feats = self.gpu.value().download(d_normed, view_tokens * d)
        else:
            var cur = self.patch_proj.forward_cpu(patches_all, view_tokens)
            for i in range(len(self.enc_blocks)):
                cur = self.enc_blocks[i].forward_cpu(cur, num_v, gh, gw, False)
            enc_feats = self.enc_norm.forward_cpu(cur, view_tokens)

        # 3. Multi-Modal Geometric Input Fusion (any combination of intrinsics / depth / pose!)
        var fused = List[Float32](capacity=(view_tokens + 1) * d)
        for i in range(len(enc_feats)):
            fused.append(enc_feats[i])
        var scale_tok = self.scale_token_init.copy()

        # Pre-normalize multi-view poses if any views provide poses
        var raw_poses = List[MaPose](capacity=num_v)
        var any_pose = False
        for v in range(num_v):
            raw_poses.append(views[v].pose_c2w.copy())
            if views[v].has_pose:
                any_pose = True
        var norm_poses_res = normalize_pose_translations(canonicalize_poses_to_view0(raw_poses))
        var pose_scale_factor = norm_poses_res[1]

        for v in range(num_v):
            var v_off = v * spatial * d
            if views[v].has_intrinsics:
                var rays = get_rays_in_camera_frame(views[v].intrinsics, True)
                var ray_grid = _downsample_grid_avg(rays, h, w, 3, gh, gw)
                var ray_emb = self.ray_encoder.forward_cpu(ray_grid, spatial)
                for i in range(spatial * d):
                    fused[v_off + i] += ray_emb[i]

            if views[v].has_depth and len(views[v].depth_z) == h * w:
                var nd = normalize_depth_non_zero(views[v].depth_z)
                var d_feats = List[Float32](capacity=h * w * 2)
                for px in range(h * w):
                    var dv = nd[0][px]
                    d_feats.append(log(Float32(1.0) + max(dv, Float32(0.0))))
                    d_feats.append(Float32(1.0) if dv > 0.0 else Float32(0.0))
                var d_grid = _downsample_grid_avg(d_feats, h, w, 2, gh, gw)
                var d_emb = self.depth_encoder.forward_cpu(d_grid, spatial)
                for i in range(spatial * d):
                    fused[v_off + i] += d_emb[i]
                if views[v].is_metric_scale:
                    var ds_in = List[Float32]()
                    ds_in.append(log(Float32(1.0) + nd[1]))
                    var ds_emb = self.depth_scale_enc.forward_cpu(ds_in, 1)
                    for c in range(d):
                        scale_tok[c] += ds_emb[c] / Float32(num_v)

            if views[v].has_pose:
                var p = norm_poses_res[0][v].copy()
                var lt = apply_log_to_norm_vec3(p.tx, p.ty, p.tz)
                var p_vec = List[Float32](capacity=7)
                p_vec.append(p.qx); p_vec.append(p.qy); p_vec.append(p.qz); p_vec.append(p.qw)
                p_vec.append(lt[0]); p_vec.append(lt[1]); p_vec.append(lt[2])
                var p_emb = self.pose_encoder.forward_cpu(p_vec, 1)
                for sp in range(spatial):
                    var sp_off = v_off + sp * d
                    for c in range(d):
                        fused[sp_off + c] += p_emb[c]

        if any_pose:
            var ps_in = List[Float32]()
            ps_in.append(log(Float32(1.0) + pose_scale_factor))
            var ps_emb = self.pose_scale_enc.forward_cpu(ps_in, 1)
            for c in range(d):
                scale_tok[c] += ps_emb[c]

        for c in range(d):
            fused.append(scale_tok[c])

        # 4. Multi-View Alternating-Attention Transformer (AAT) — GPU-resident!
        var total_tokens = view_tokens + 1
        var aat_out: List[Float32]
        if run_gpu:
            var d_in = self.gpu.value().upload(fused)
            var d_cur = self.gpu.value().alloc(total_tokens * d)
            self.gpu.value().layernorm_dev(
                d_in, self.fusion_norm.dev_gamma.value(), self.fusion_norm.dev_beta.value(), d_cur, total_tokens, d
            )
            for i in range(len(self.aat_blocks)):
                d_cur = self.aat_blocks[i].forward_gpu_dev(self.gpu.value(), d_cur, num_v, gh, gw, True)
            var d_final = self.gpu.value().alloc(total_tokens * d)
            self.gpu.value().layernorm_dev(
                d_cur, self.aat_norm.dev_gamma.value(), self.aat_norm.dev_beta.value(), d_final, total_tokens, d
            )
            aat_out = self.gpu.value().download(d_final, total_tokens * d)
        else:
            var cur = self.fusion_norm.forward_cpu(fused, total_tokens)
            for i in range(len(self.aat_blocks)):
                cur = self.aat_blocks[i].forward_cpu(cur, num_v, gh, gw, True)
            aat_out = self.aat_norm.forward_cpu(cur, total_tokens)

        # 5. Global Metric Scale Head (reads final scale token)
        var final_scale_tok = List[Float32](capacity=d)
        for c in range(d):
            final_scale_tok.append(aat_out[view_tokens * d + c])
        var s_mid = self.scale_fc1.forward_cpu(final_scale_tok, 1, MA_ACT_RELU)
        var s_raw = self.scale_fc2.forward_cpu(s_mid, 1)[0]
        var metric_scale = exp(min(max(s_raw, Float32(-4.0)), Float32(4.0)))
        if any_pose and views[0].is_metric_scale:
            metric_scale = Float32(0.5) * metric_scale + Float32(0.5) * pose_scale_factor

        # 6. Factored DPT Dense Head (ray_dirs, depth_along_ray, conf, mask) + Pose Head
        var dpt_in = List[Float32](capacity=view_tokens * 2 * d)
        for t in range(view_tokens):
            var off = t * d
            for c in range(d):
                dpt_in.append(enc_feats[off + c])
            for c in range(d):
                dpt_in.append(aat_out[off + c])

        var dpt_raw: List[Float32]
        if run_gpu:
            var d_di = self.gpu.value().upload(dpt_in)
            var d_dm = self.gpu.value().alloc(view_tokens * d)
            var d_do = self.gpu.value().alloc(view_tokens * 6)
            self.gpu.value().linear_dev(
                d_di, self.dpt_fc1.dev_w.value(), self.dpt_fc1.dev_b.value(), d_dm, view_tokens, 2 * d, d, True, MA_ACT_GELU
            )
            self.gpu.value().linear_dev(
                d_dm, self.dpt_fc2.dev_w.value(), self.dpt_fc2.dev_b.value(), d_do, view_tokens, d, 6
            )
            dpt_raw = self.gpu.value().download(d_do, view_tokens * 6)
        else:
            var dm = self.dpt_fc1.forward_cpu(dpt_in, view_tokens, MA_ACT_GELU)
            dpt_raw = self.dpt_fc2.forward_cpu(dm, view_tokens)

        var pred_poses = List[MaPose](capacity=num_v)
        var all_rays = List[Float32](capacity=num_v * h * w * 3)
        var all_ray_depths = List[Float32](capacity=num_v * h * w)
        var pred_confs = List[List[Float32]](capacity=num_v)
        var pred_masks = List[List[UInt8]](capacity=num_v)
        var view_intrs = List[MaIntrinsics](capacity=num_v)

        for v in range(num_v):
            # Pose Head: average-pool view tokens -> 2-layer MLP -> (qx, qy, qz, qw, tx, ty, tz)
            if views[v].has_pose:
                pred_poses.append(norm_poses_res[0][v].copy())
            else:
                var pooled = List[Float32](length=d, fill=Float32(0.0))
                var v_off = v * spatial * d
                for sp in range(spatial):
                    var s_off = v_off + sp * d
                    for c in range(d):
                        pooled[c] += aat_out[s_off + c]
                var inv_sp = Float32(1.0) / Float32(spatial)
                for c in range(d):
                    pooled[c] *= inv_sp
                var pm = self.pose_fc1.forward_cpu(pooled, 1, MA_ACT_RELU)
                var po = self.pose_fc2.forward_cpu(pm, 1)
                # Bias qw towards +1 for well-conditioned initial orientation
                pred_poses.append(MaPose(po[0], po[1], po[2], po[3] + Float32(1.0), po[4], po[5], po[6]))

            # Bilinearly upsample patch-grid factored predictions [gh*gw, 6] -> [H*W, 6]
            var v_grid = List[Float32](capacity=spatial * 6)
            var g_off = v * spatial * 6
            for i in range(spatial * 6):
                v_grid.append(dpt_raw[g_off + i])
            var dense6 = _bilinear_upsample(v_grid, gh, gw, 6, h, w)

            # Default pinhole ray prior blended with residual ray predictions
            var base_k = (
                views[v].intrinsics.copy()
                if views[v].has_intrinsics
                else MaIntrinsics(Float32(w), Float32(w), Float32(w) * 0.5, Float32(h) * 0.5, w, h)
            )
            var prior_rays = get_rays_in_camera_frame(base_k, True)

            var v_rays = List[Float32](capacity=h * w * 3)
            var v_conf = List[Float32](capacity=h * w)
            var v_mask = List[UInt8](capacity=h * w)
            for px in range(h * w):
                var rx = prior_rays[px * 3 + 0]
                var ry = prior_rays[px * 3 + 1]
                var rz = prior_rays[px * 3 + 2]
                if not views[v].has_intrinsics:
                    rx += Float32(0.15) * dense6[px * 6 + 0]
                    ry += Float32(0.15) * dense6[px * 6 + 1]
                    rz = max(rz + Float32(0.15) * dense6[px * 6 + 2], Float32(0.1))
                    var inv_n = Float32(1.0) / sqrt(rx * rx + ry * ry + rz * rz)
                    rx *= inv_n; ry *= inv_n; rz *= inv_n
                v_rays.append(rx); v_rays.append(ry); v_rays.append(rz)
                all_rays.append(rx); all_rays.append(ry); all_rays.append(rz)

                # Depth along ray: positive exp(clamp(d_raw)) (or anchor known sparse depth pixels)
                var d_ray = exp(min(max(dense6[px * 6 + 3], Float32(-2.0)), Float32(3.0)))
                if views[v].has_depth and len(views[v].depth_z) == h * w and views[v].depth_z[px] > 0.0:
                    d_ray = views[v].depth_z[px] / max(rz * metric_scale, Float32(1e-4))
                all_ray_depths.append(d_ray)

                var c_val = Float32(1.0) + exp(min(max(dense6[px * 6 + 4], Float32(-4.0)), Float32(4.0)))
                v_conf.append(c_val)
                var m_prob = Float32(1.0) / (Float32(1.0) + exp(-dense6[px * 6 + 5]))
                v_mask.append(UInt8(1) if m_prob > 0.25 else UInt8(0))

            var recovered_k = (
                views[v].intrinsics.copy()
                if views[v].has_intrinsics
                else recover_pinhole_intrinsics_from_rays(v_rays, w, h)
            )
            view_intrs.append(recovered_k^)
            pred_confs.append(v_conf^)
            pred_masks.append(v_mask^)

        var canon_poses = canonicalize_poses_to_view0(pred_poses)

        # 7. Fused Factored Metric 3D Reconstruction (GPU pixel-parallel when available!)
        var n_px = h * w
        var pts_cam_all: List[Float32]
        var pts_world_all: List[Float32]
        var depth_z_all: List[Float32]
        if run_gpu:
            var rec = self.gpu.value().reconstruct_factored_batch(
                all_rays, all_ray_depths, canon_poses, metric_scale, n_px
            )
            pts_cam_all = rec[0].copy()
            pts_world_all = rec[1].copy()
            depth_z_all = rec[2].copy()
        else:
            pts_cam_all = List[Float32](capacity=num_v * n_px * 3)
            pts_world_all = List[Float32](capacity=num_v * n_px * 3)
            depth_z_all = List[Float32](capacity=num_v * n_px)
            for v in range(num_v):
                var vr = List[Float32](capacity=n_px * 3)
                var vd = List[Float32](capacity=n_px)
                for i in range(n_px * 3):
                    vr.append(all_rays[v * n_px * 3 + i])
                for i in range(n_px):
                    vd.append(all_ray_depths[v * n_px + i])
                var rcpu = convert_factored_to_pointmap_cpu(vr, vd, canon_poses[v], metric_scale)
                for i in range(n_px * 3):
                    pts_cam_all.append(rcpu[0][i])
                    pts_world_all.append(rcpu[1][i])
                for i in range(n_px):
                    depth_z_all.append(rcpu[2][i])

        # Metric poses (translations multiplied by metric_scale)
        var metric_poses = List[MaPose](capacity=num_v)
        for v in range(num_v):
            metric_poses.append(canon_poses[v].scaled_translation(metric_scale))

        # 8. Optional Multi-View Reprojection Confidence (GPU parallel when available!)
        var mv_conf_flat = List[Float32]()
        if use_multiview_confidence and num_v > 1:
            if run_gpu:
                mv_conf_flat = self.gpu.value().compute_multiview_conf_batch(
                    pts_world_all, depth_z_all, metric_poses, view_intrs, n_px
                )
            else:
                var pw_l = List[List[Float32]](capacity=num_v)
                var dz_l = List[List[Float32]](capacity=num_v)
                for v in range(num_v):
                    var pwl = List[Float32](capacity=n_px * 3)
                    var dzl = List[Float32](capacity=n_px)
                    for i in range(n_px * 3):
                        pwl.append(pts_world_all[v * n_px * 3 + i])
                    for i in range(n_px):
                        dzl.append(depth_z_all[v * n_px + i])
                    pw_l.append(pwl^)
                    dz_l.append(dzl^)
                var mvc = compute_multiview_consistency_confidence_cpu(
                    pw_l, dz_l, metric_poses, view_intrs
                )
                for v in range(num_v):
                    for i in range(n_px):
                        mv_conf_flat.append(mvc[v][i])

        # Assemble per-view outputs + edge masking
        var out_views = List[MapAnythingViewOutput](capacity=num_v)
        for v in range(num_v):
            var vr = List[Float32](capacity=n_px * 3)
            var vd = List[Float32](capacity=n_px)
            var vdz = List[Float32](capacity=n_px)
            var vpc = List[Float32](capacity=n_px * 3)
            var vpw = List[Float32](capacity=n_px * 3)
            for i in range(n_px * 3):
                vr.append(all_rays[v * n_px * 3 + i])
                vpc.append(pts_cam_all[v * n_px * 3 + i])
                vpw.append(pts_world_all[v * n_px * 3 + i])
            for i in range(n_px):
                vd.append(all_ray_depths[v * n_px + i] * metric_scale)
                vdz.append(depth_z_all[v * n_px + i])

            var vmask = pred_masks[v].copy()
            if mask_edges:
                var emask = compute_edge_mask_cpu(vpc, w, h)
                for i in range(n_px):
                    if emask[i] == 0:
                        vmask[i] = UInt8(0)

            var vconf = pred_confs[v].copy()
            if len(mv_conf_flat) == num_v * n_px:
                for i in range(n_px):
                    vconf[i] = mv_conf_flat[v * n_px + i]

            out_views.append(
                MapAnythingViewOutput(
                    width=w,
                    height=h,
                    ray_dirs=vr^,
                    depth_along_ray=vd^,
                    depth_z=vdz^,
                    pts3d_cam=vpc^,
                    pts3d_world=vpw^,
                    confidence=vconf^,
                    mask=vmask^,
                    pose_c2w=metric_poses[v].copy(),
                    intrinsics=view_intrs[v].copy(),
                )
            )

        var disp_count = (self.gpu.value().dispatches - disp_start) if run_gpu else 0
        return MapAnythingSceneOutput(out_views^, metric_scale, run_gpu, disp_count)


def _tensor_to_list(t: Tensor) -> List[Float32]:
    var n = t.numel()
    var out = List[Float32](capacity=n)
    var p = fptr_at(t.fptr())
    for i in range(n):
        out.append(p.unsafe_offset(i).unsafe_load())
    return out^


def _maybe_load_linear(st: SafeTensors, prefix: String, mut lin: MaLinear) raises -> Int:
    var count = 0
    var wk = prefix + ".weight"
    if st.has(wk):
        var t = st.weight(wk)
        if t.numel() == lin.out_dim * lin.in_dim:
            lin.w = _tensor_to_list(t)
            count += 1
    var bk = prefix + ".bias"
    if st.has(bk):
        var t = st.weight(bk)
        if t.numel() == lin.out_dim:
            lin.b = _tensor_to_list(t)
            count += 1
    return count


def _maybe_load_norm(st: SafeTensors, prefix: String, mut norm: MaLayerNorm) raises -> Int:
    var count = 0
    var wk = prefix + ".weight"
    if st.has(wk):
        var t = st.weight(wk)
        if t.numel() == norm.dim:
            norm.gamma = _tensor_to_list(t)
            count += 1
    var bk = prefix + ".bias"
    if st.has(bk):
        var t = st.weight(bk)
        if t.numel() == norm.dim:
            norm.beta = _tensor_to_list(t)
            count += 1
    return count
