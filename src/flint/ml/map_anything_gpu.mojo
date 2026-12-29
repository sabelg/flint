"""Native MAX GPU (`max.gpu`) backend for Meta/CMU MapAnything (`flint.ml.map_anything_gpu`).

Compiled CUDA/HIP kernels running on persistent `DeviceContext` (e.g. NVIDIA GB10) with
device-resident activations across DINOv2 encoder, Multi-View Alternating-Attention
Transformer (AAT), factored DPT/Pose/Scale heads, and pixel-parallel 3D reconstruction:

  - `_ma_linear_act_kernel`: Row-major `Y = act(X @ W^T + b)` (None / GELU / SiLU / ReLU)
  - `_ma_layernorm_kernel`: Per-token LayerNorm (`eps = 1e-6`)
  - `_ma_rope2d_kernel`: 2D Rotary Positional Embeddings (`freq = 100.0`) on `(y, x)` patch grids
  - `_ma_mhsa_kernel`: Batched Multi-Head Scaled Dot-Product Attention (local & global + QK-Norm)
  - `_ma_residual_ls_kernel`: Fused LayerScale residual add (`x + ls * delta`)
  - `_ma_factored_reconstruct_kernel`: Fused `(ray_dirs, ray_depth, pose, scale) -> (pts_cam, pts_world, depth_z)`
  - `_ma_multiview_conf_kernel`: GPU parallel cross-view reprojection depth consistency confidence
"""

from std.collections import List
from std.math import abs, cos, exp, max, sin, sqrt, tanh
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.ml.gpu import try_create_max_context
from flint.ml.map_anything_geom import MaIntrinsics, MaPose

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime MA_GPU_BLK: Int = 256

comptime MA_ACT_NONE: Int32 = 0
comptime MA_ACT_GELU: Int32 = 1
comptime MA_ACT_SILU: Int32 = 2
comptime MA_ACT_RELU: Int32 = 3


@always_inline
def _dptr(buf: DeviceBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _hptr(buf: HostBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _apply_act(x: Float32, act: Int32) -> Float32:
    if act == MA_ACT_GELU:
        # Exact tanh-approximation GELU matching PyTorch/DINOv2/UniCeption
        var k = Float32(0.7978845608) * (x + Float32(0.044715) * x * x * x)
        return Float32(0.5) * x * (Float32(1.0) + tanh(k))
    if act == MA_ACT_SILU:
        return x / (Float32(1.0) + exp(-x))
    if act == MA_ACT_RELU:
        return x if x > 0.0 else Float32(0.0)
    return x


def _ma_linear_act_kernel(
    x: FP,
    w: FP,
    b: FP,
    y: FP,
    m_i: Int32,
    k_i: Int32,
    n_i: Int32,
    has_bias_i: Int32,
    act_i: Int32,
):
    """`Y[m, n] = act(sum_k X[m, k] * W[n, k] + b[n])` (`W` is `[N, K]` PyTorch layout)."""
    var tid = Int(global_idx.x)
    var n = Int(n_i)
    var total = Int(m_i) * n
    if tid >= total:
        return
    var row = tid // n
    var col = tid - row * n
    var k = Int(k_i)
    var x_off = row * k
    var w_off = col * k
    var acc = b.unsafe_offset(col).unsafe_load() if Int(has_bias_i) != 0 else Float32(0.0)
    for kk in range(k):
        acc += (
            x.unsafe_offset(x_off + kk).unsafe_load()
            * w.unsafe_offset(w_off + kk).unsafe_load()
        )
    y.unsafe_offset(tid).unsafe_store(_apply_act(acc, act_i))


def _ma_layernorm_kernel(
    x: FP,
    gamma: FP,
    beta: FP,
    y: FP,
    rows_i: Int32,
    dim_i: Int32,
    eps: Float32,
):
    """Per-token LayerNorm across `dim` channels (1 thread per token for clean determinism)."""
    var r = Int(global_idx.x)
    if r >= Int(rows_i):
        return
    var d = Int(dim_i)
    var off = r * d
    var mean: Float32 = 0.0
    for c in range(d):
        mean += x.unsafe_offset(off + c).unsafe_load()
    mean /= Float32(d)
    var var_sum: Float32 = 0.0
    for c in range(d):
        var diff = x.unsafe_offset(off + c).unsafe_load() - mean
        var_sum += diff * diff
    var inv_std = Float32(1.0) / sqrt(var_sum / Float32(d) + eps)
    for c in range(d):
        var norm_v = (x.unsafe_offset(off + c).unsafe_load() - mean) * inv_std
        var g = gamma.unsafe_offset(c).unsafe_load()
        var bt = beta.unsafe_offset(c).unsafe_load()
        y.unsafe_offset(off + c).unsafe_store(norm_v * g + bt)


def _ma_residual_ls_kernel(
    x: FP,
    delta: FP,
    gamma: FP,
    dst: FP,
    total_i: Int32,
    dim_i: Int32,
    has_gamma_i: Int32,
):
    var idx = Int(global_idx.x)
    if idx >= Int(total_i):
        return
    var g = (
        gamma.unsafe_offset(idx % Int(dim_i)).unsafe_load()
        if Int(has_gamma_i) != 0
        else Float32(1.0)
    )
    dst.unsafe_offset(idx).unsafe_store(
        x.unsafe_offset(idx).unsafe_load() + g * delta.unsafe_offset(idx).unsafe_load()
    )


def _ma_rope2d_kernel(
    qk: FP,
    num_views_i: Int32,
    gh_i: Int32,
    gw_i: Int32,
    num_heads_i: Int32,
    head_dim_i: Int32,
    skip_prefix_i: Int32,
    freq_base: Float32,
):
    """In-place 2D RoPE on spatial patch tokens `[V, skip + gh*gw, H, D]` (skip=1 skips scale/cls token)."""
    var tid = Int(global_idx.x)
    var gh = Int(gh_i)
    var gw = Int(gw_i)
    var spatial = gh * gw
    var nh = Int(num_heads_i)
    var hd = Int(head_dim_i)
    var total_heads = Int(num_views_i) * spatial * nh
    if tid >= total_heads:
        return
    var h_idx = tid % nh
    var rem = tid // nh
    var sp_idx = rem % spatial
    var v_idx = rem // spatial
    var py = Float32(sp_idx // gw)
    var px = Float32(sp_idx % gw)

    var seq_len = Int(skip_prefix_i) + spatial
    var tok_idx = v_idx * seq_len + Int(skip_prefix_i) + sp_idx
    var base = (tok_idx * nh + h_idx) * hd

    var half = hd // 2
    var qtr = half // 2
    # First half: Y rotary pairs; second half: X rotary pairs
    for i in range(qtr):
        var exponent = Float32(2 * i) / Float32(max(half, 1))
        var inv_freq = exp(-exponent * Float32(4.6051702))  # freq_base = 100.0 -> ln(100) = 4.60517
        if abs(freq_base - Float32(100.0)) > 1e-3:
            inv_freq = Float32(1.0) / (freq_base ** exponent)
        # Y pair
        var ay = py * inv_freq
        var cy = cos(ay)
        var sy = sin(ay)
        var y0 = qk.unsafe_offset(base + 2 * i).unsafe_load()
        var y1 = qk.unsafe_offset(base + 2 * i + 1).unsafe_load()
        qk.unsafe_offset(base + 2 * i).unsafe_store(y0 * cy - y1 * sy)
        qk.unsafe_offset(base + 2 * i + 1).unsafe_store(y0 * sy + y1 * cy)
        # X pair
        var ax = px * inv_freq
        var cx = cos(ax)
        var sx = sin(ax)
        var x_off = base + half + 2 * i
        var x0 = qk.unsafe_offset(x_off).unsafe_load()
        var x1 = qk.unsafe_offset(x_off + 1).unsafe_load()
        qk.unsafe_offset(x_off).unsafe_store(x0 * cx - x1 * sx)
        qk.unsafe_offset(x_off + 1).unsafe_store(x0 * sx + x1 * cx)


def _ma_mhsa_kernel(
    q: FP,
    k: FP,
    v: FP,
    dst: FP,
    num_groups_i: Int32,
    seq_len_i: Int32,
    num_heads_i: Int32,
    head_dim_i: Int32,
    use_qknorm_i: Int32,
):
    """Exact online-softmax Multi-Head Attention over `[G, S, H, D]` (1 thread per `(g, i, h)`)."""
    var tid = Int(global_idx.x)
    var nh = Int(num_heads_i)
    var sl = Int(seq_len_i)
    var total = Int(num_groups_i) * sl * nh
    if tid >= total:
        return
    var h = tid % nh
    var rem = tid // nh
    var qi = rem % sl
    var g = rem // sl
    var hd = Int(head_dim_i)
    var dim = nh * hd
    var scale = Float32(1.0) / sqrt(Float32(hd))
    var q_base = (g * sl + qi) * dim + h * hd

    # Optional RMS Q-norm factor
    var q_inv_rms = Float32(1.0)
    if Int(use_qknorm_i) != 0:
        var qs: Float32 = 0.0
        for d in range(hd):
            var qv = q.unsafe_offset(q_base + d).unsafe_load()
            qs += qv * qv
        q_inv_rms = Float32(1.0) / sqrt(qs / Float32(hd) + Float32(1e-6))

    # Pass 1: find max logit for numerical stability
    var max_logit: Float32 = -1e30
    for kj in range(sl):
        var k_base = (g * sl + kj) * dim + h * hd
        var k_inv_rms = Float32(1.0)
        if Int(use_qknorm_i) != 0:
            var ks: Float32 = 0.0
            for d in range(hd):
                var kv = k.unsafe_offset(k_base + d).unsafe_load()
                ks += kv * kv
            k_inv_rms = Float32(1.0) / sqrt(ks / Float32(hd) + Float32(1e-6))
        var dot: Float32 = 0.0
        for d in range(hd):
            dot += (
                q.unsafe_offset(q_base + d).unsafe_load()
                * k.unsafe_offset(k_base + d).unsafe_load()
            )
        var logit = dot * q_inv_rms * k_inv_rms * scale
        if logit > max_logit:
            max_logit = logit

    # Pass 2: accumulate softmax denominator & weighted V
    var sum_exp: Float32 = 0.0
    for d in range(hd):
        dst.unsafe_offset(q_base + d).unsafe_store(Float32(0.0))

    for kj in range(sl):
        var k_base = (g * sl + kj) * dim + h * hd
        var k_inv_rms = Float32(1.0)
        if Int(use_qknorm_i) != 0:
            var ks: Float32 = 0.0
            for d in range(hd):
                var kv = k.unsafe_offset(k_base + d).unsafe_load()
                ks += kv * kv
            k_inv_rms = Float32(1.0) / sqrt(ks / Float32(hd) + Float32(1e-6))
        var dot: Float32 = 0.0
        for d in range(hd):
            dot += (
                q.unsafe_offset(q_base + d).unsafe_load()
                * k.unsafe_offset(k_base + d).unsafe_load()
            )
        var w_att = exp(dot * q_inv_rms * k_inv_rms * scale - max_logit)
        sum_exp += w_att
        for d in range(hd):
            var cur = dst.unsafe_offset(q_base + d).unsafe_load()
            var vv = v.unsafe_offset(k_base + d).unsafe_load()
            dst.unsafe_offset(q_base + d).unsafe_store(cur + w_att * vv)

    var inv_sum = Float32(1.0) / max(sum_exp, Float32(1e-12))
    for d in range(hd):
        dst.unsafe_offset(q_base + d).unsafe_store(
            dst.unsafe_offset(q_base + d).unsafe_load() * inv_sum
        )


def _ma_factored_reconstruct_kernel(
    ray_dirs: FP,
    depth_ray: FP,
    poses_rt12: FP,
    metric_scale: Float32,
    out_pts_cam: FP,
    out_pts_world: FP,
    out_depth_z: FP,
    num_views_i: Int32,
    n_px_i: Int32,
):
    """Fused GPU pixel-parallel factored reconstruction across `[V, H*W]` pixels."""
    var tid = Int(global_idx.x)
    var n_px = Int(n_px_i)
    var total = Int(num_views_i) * n_px
    if tid >= total:
        return
    var v = tid // n_px
    var d = depth_ray.unsafe_offset(tid).unsafe_load() * metric_scale
    var p3 = tid * 3
    var cx = ray_dirs.unsafe_offset(p3 + 0).unsafe_load() * d
    var cy = ray_dirs.unsafe_offset(p3 + 1).unsafe_load() * d
    var cz = ray_dirs.unsafe_offset(p3 + 2).unsafe_load() * d

    out_pts_cam.unsafe_offset(p3 + 0).unsafe_store(cx)
    out_pts_cam.unsafe_offset(p3 + 1).unsafe_store(cy)
    out_pts_cam.unsafe_offset(p3 + 2).unsafe_store(cz)
    out_depth_z.unsafe_offset(tid).unsafe_store(cz)

    var pb = v * 12
    var r00 = poses_rt12.unsafe_offset(pb + 0).unsafe_load()
    var r01 = poses_rt12.unsafe_offset(pb + 1).unsafe_load()
    var r02 = poses_rt12.unsafe_offset(pb + 2).unsafe_load()
    var tx = poses_rt12.unsafe_offset(pb + 3).unsafe_load() * metric_scale
    var r10 = poses_rt12.unsafe_offset(pb + 4).unsafe_load()
    var r11 = poses_rt12.unsafe_offset(pb + 5).unsafe_load()
    var r12 = poses_rt12.unsafe_offset(pb + 6).unsafe_load()
    var ty = poses_rt12.unsafe_offset(pb + 7).unsafe_load() * metric_scale
    var r20 = poses_rt12.unsafe_offset(pb + 8).unsafe_load()
    var r21 = poses_rt12.unsafe_offset(pb + 9).unsafe_load()
    var r22 = poses_rt12.unsafe_offset(pb + 10).unsafe_load()
    var tz = poses_rt12.unsafe_offset(pb + 11).unsafe_load() * metric_scale

    out_pts_world.unsafe_offset(p3 + 0).unsafe_store(r00 * cx + r01 * cy + r02 * cz + tx)
    out_pts_world.unsafe_offset(p3 + 1).unsafe_store(r10 * cx + r11 * cy + r12 * cz + ty)
    out_pts_world.unsafe_offset(p3 + 2).unsafe_store(r20 * cx + r21 * cy + r22 * cz + tz)


def _ma_multiview_conf_kernel(
    pts_world: FP,
    depth_z: FP,
    inv_poses_rt12: FP,
    intr_6: FP,
    out_conf: FP,
    num_views_i: Int32,
    n_px_i: Int32,
    abs_thresh: Float32,
    rel_thresh: Float32,
):
    """GPU parallel cross-view reprojection depth-consistency confidence across `[V, H*W]`."""
    var tid = Int(global_idx.x)
    var num_v = Int(num_views_i)
    var n_px = Int(n_px_i)
    var total = num_v * n_px
    if tid >= total:
        return
    if num_v <= 1:
        out_conf.unsafe_offset(tid).unsafe_store(Float32(1.0))
        return
    var vi = tid // n_px
    var p3 = tid * 3
    var wx = pts_world.unsafe_offset(p3 + 0).unsafe_load()
    var wy = pts_world.unsafe_offset(p3 + 1).unsafe_load()
    var wz = pts_world.unsafe_offset(p3 + 2).unsafe_load()
    var inliers: Float32 = 0.0

    for vj in range(num_v):
        if vj == vi:
            continue
        var pb = vj * 12
        var cx = (
            inv_poses_rt12.unsafe_offset(pb + 0).unsafe_load() * wx
            + inv_poses_rt12.unsafe_offset(pb + 1).unsafe_load() * wy
            + inv_poses_rt12.unsafe_offset(pb + 2).unsafe_load() * wz
            + inv_poses_rt12.unsafe_offset(pb + 3).unsafe_load()
        )
        var cy = (
            inv_poses_rt12.unsafe_offset(pb + 4).unsafe_load() * wx
            + inv_poses_rt12.unsafe_offset(pb + 5).unsafe_load() * wy
            + inv_poses_rt12.unsafe_offset(pb + 6).unsafe_load() * wz
            + inv_poses_rt12.unsafe_offset(pb + 7).unsafe_load()
        )
        var cz = (
            inv_poses_rt12.unsafe_offset(pb + 8).unsafe_load() * wx
            + inv_poses_rt12.unsafe_offset(pb + 9).unsafe_load() * wy
            + inv_poses_rt12.unsafe_offset(pb + 10).unsafe_load() * wz
            + inv_poses_rt12.unsafe_offset(pb + 11).unsafe_load()
        )
        if cz <= 1e-4:
            continue
        var kb = vj * 6
        var fx = intr_6.unsafe_offset(kb + 0).unsafe_load()
        var fy = intr_6.unsafe_offset(kb + 1).unsafe_load()
        var pcx = intr_6.unsafe_offset(kb + 2).unsafe_load()
        var pcy = intr_6.unsafe_offset(kb + 3).unsafe_load()
        var iw = Int(intr_6.unsafe_offset(kb + 4).unsafe_load())
        var ih = Int(intr_6.unsafe_offset(kb + 5).unsafe_load())
        var u = Int(fx * (cx / cz) + pcx + Float32(0.5))
        var v = Int(fy * (cy / cz) + pcy + Float32(0.5))
        if u >= 0 and u < iw and v >= 0 and v < ih:
            var z_ref = depth_z.unsafe_offset(vj * n_px + v * iw + u).unsafe_load()
            var diff = abs(cz - z_ref)
            if diff <= abs_thresh or diff <= rel_thresh * max(z_ref, Float32(1e-4)):
                inliers += 1.0
    out_conf.unsafe_offset(tid).unsafe_store(inliers / Float32(num_v - 1))


struct MapAnythingGpuContext(Movable):
    """Persistent MAX GPU executor for MapAnything transformer & 3D reconstruction kernels."""

    var ctx: DeviceContext[]
    var dispatches: Int

    def __init__(out self, ctx: DeviceContext[]):
        self.ctx = ctx
        self.dispatches = 0

    @staticmethod
    def try_create() -> Optional[MapAnythingGpuContext]:
        var opt = try_create_max_context()
        if not opt:
            return None
        return MapAnythingGpuContext(opt.value())

    def upload(self, src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
        var n = len(src)
        var alloc_n = n if n > 0 else 1
        var h = self.ctx.enqueue_create_host_buffer[DType.float32](alloc_n)
        var hp = _hptr(h)
        if n == 0:
            hp.unsafe_offset(0).unsafe_store(Float32(0.0))
        else:
            for i in range(n):
                hp.unsafe_offset(i).unsafe_store(src[i])
        var d = self.ctx.enqueue_create_buffer[DType.float32](alloc_n)
        self.ctx.enqueue_copy(d, h)
        self.ctx.synchronize()
        return d^

    def download(self, src: DeviceBuffer[DType.float32], n: Int) raises -> List[Float32]:
        var h = self.ctx.enqueue_create_host_buffer[DType.float32](n)
        var sub = src.create_sub_buffer[DType.float32](0, n)
        self.ctx.enqueue_copy(h, sub)
        self.ctx.synchronize()
        var hp = _hptr(h)
        var out = List[Float32](capacity=n)
        for i in range(n):
            out.append(hp.unsafe_offset(i).unsafe_load())
        return out^

    def alloc(self, n: Int) raises -> DeviceBuffer[DType.float32]:
        return self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)

    def linear_dev(
        mut self,
        x: DeviceBuffer[DType.float32],
        w: DeviceBuffer[DType.float32],
        b: DeviceBuffer[DType.float32],
        y: DeviceBuffer[DType.float32],
        m: Int,
        k: Int,
        n: Int,
        has_bias: Bool = True,
        act: Int32 = MA_ACT_NONE,
    ) raises:
        var total = m * n
        self.ctx.enqueue_function[_ma_linear_act_kernel](
            _dptr(x),
            _dptr(w),
            _dptr(b),
            _dptr(y),
            Int32(m),
            Int32(k),
            Int32(n),
            Int32(1 if has_bias else 0),
            act,
            grid_dim=(total + MA_GPU_BLK - 1) // MA_GPU_BLK,
            block_dim=MA_GPU_BLK,
        )
        self.dispatches += 1

    def layernorm_dev(
        mut self,
        x: DeviceBuffer[DType.float32],
        gamma: DeviceBuffer[DType.float32],
        beta: DeviceBuffer[DType.float32],
        y: DeviceBuffer[DType.float32],
        rows: Int,
        dim: Int,
        eps: Float32 = 1e-6,
    ) raises:
        self.ctx.enqueue_function[_ma_layernorm_kernel](
            _dptr(x),
            _dptr(gamma),
            _dptr(beta),
            _dptr(y),
            Int32(rows),
            Int32(dim),
            eps,
            grid_dim=(rows + MA_GPU_BLK - 1) // MA_GPU_BLK,
            block_dim=MA_GPU_BLK,
        )
        self.dispatches += 1

    def residual_ls_dev(
        mut self,
        x: DeviceBuffer[DType.float32],
        delta: DeviceBuffer[DType.float32],
        gamma: DeviceBuffer[DType.float32],
        dst: DeviceBuffer[DType.float32],
        total: Int,
        dim: Int,
        has_gamma: Bool = True,
    ) raises:
        self.ctx.enqueue_function[_ma_residual_ls_kernel](
            _dptr(x),
            _dptr(delta),
            _dptr(gamma),
            _dptr(dst),
            Int32(total),
            Int32(dim),
            Int32(1 if has_gamma else 0),
            grid_dim=(total + MA_GPU_BLK - 1) // MA_GPU_BLK,
            block_dim=MA_GPU_BLK,
        )
        self.dispatches += 1

    def rope2d_inplace_dev(
        mut self,
        qk: DeviceBuffer[DType.float32],
        num_views: Int,
        gh: Int,
        gw: Int,
        num_heads: Int,
        head_dim: Int,
        skip_prefix: Int = 0,
        freq_base: Float32 = 100.0,
    ) raises:
        var total = num_views * gh * gw * num_heads
        self.ctx.enqueue_function[_ma_rope2d_kernel](
            _dptr(qk),
            Int32(num_views),
            Int32(gh),
            Int32(gw),
            Int32(num_heads),
            Int32(head_dim),
            Int32(skip_prefix),
            freq_base,
            grid_dim=(total + MA_GPU_BLK - 1) // MA_GPU_BLK,
            block_dim=MA_GPU_BLK,
        )
        self.dispatches += 1

    def mhsa_dev(
        mut self,
        q: DeviceBuffer[DType.float32],
        k: DeviceBuffer[DType.float32],
        v: DeviceBuffer[DType.float32],
        dst: DeviceBuffer[DType.float32],
        num_groups: Int,
        seq_len: Int,
        num_heads: Int,
        head_dim: Int,
        use_qknorm: Bool = True,
    ) raises:
        var total = num_groups * seq_len * num_heads
        self.ctx.enqueue_function[_ma_mhsa_kernel](
            _dptr(q),
            _dptr(k),
            _dptr(v),
            _dptr(dst),
            Int32(num_groups),
            Int32(seq_len),
            Int32(num_heads),
            Int32(head_dim),
            Int32(1 if use_qknorm else 0),
            grid_dim=(total + MA_GPU_BLK - 1) // MA_GPU_BLK,
            block_dim=MA_GPU_BLK,
        )
        self.dispatches += 1

    def reconstruct_factored_batch(
        mut self,
        ray_dirs_all: List[Float32],
        depth_ray_all: List[Float32],
        poses_c2w: List[MaPose],
        metric_scale: Float32,
        n_px: Int,
    ) raises -> Tuple[List[Float32], List[Float32], List[Float32]]:
        """Run fused factored 3D reconstruction across all `V` views on MAX GPU."""
        var num_v = len(poses_c2w)
        var poses_rt = List[Float32](capacity=num_v * 12)
        for v in range(num_v):
            var r = poses_c2w[v].to_rotmat9()
            poses_rt.append(r[0]); poses_rt.append(r[1]); poses_rt.append(r[2]); poses_rt.append(poses_c2w[v].tx)
            poses_rt.append(r[3]); poses_rt.append(r[4]); poses_rt.append(r[5]); poses_rt.append(poses_c2w[v].ty)
            poses_rt.append(r[6]); poses_rt.append(r[7]); poses_rt.append(r[8]); poses_rt.append(poses_c2w[v].tz)

        var d_rays = self.upload(ray_dirs_all)
        var d_dep = self.upload(depth_ray_all)
        var d_poses = self.upload(poses_rt)
        var total = num_v * n_px
        var d_cam = self.alloc(total * 3)
        var d_wld = self.alloc(total * 3)
        var d_dz = self.alloc(total)

        self.ctx.enqueue_function[_ma_factored_reconstruct_kernel](
            _dptr(d_rays),
            _dptr(d_dep),
            _dptr(d_poses),
            metric_scale,
            _dptr(d_cam),
            _dptr(d_wld),
            _dptr(d_dz),
            Int32(num_v),
            Int32(n_px),
            grid_dim=(total + MA_GPU_BLK - 1) // MA_GPU_BLK,
            block_dim=MA_GPU_BLK,
        )
        self.dispatches += 1
        return (
            self.download(d_cam, total * 3),
            self.download(d_wld, total * 3),
            self.download(d_dz, total),
        )

    def compute_multiview_conf_batch(
        mut self,
        pts_world_all: List[Float32],
        depth_z_all: List[Float32],
        poses_c2w: List[MaPose],
        intrinsics: List[MaIntrinsics],
        n_px: Int,
        abs_thresh: Float32 = 0.02,
        rel_thresh: Float32 = 0.02,
    ) raises -> List[Float32]:
        """Run GPU parallel cross-view reprojection depth-consistency confidence across `[V, H*W]`."""
        var num_v = len(poses_c2w)
        var inv_rt = List[Float32](capacity=num_v * 12)
        var k_flat = List[Float32](capacity=num_v * 6)
        for v in range(num_v):
            var ip = poses_c2w[v].inverse()
            var r = ip.to_rotmat9()
            inv_rt.append(r[0]); inv_rt.append(r[1]); inv_rt.append(r[2]); inv_rt.append(ip.tx)
            inv_rt.append(r[3]); inv_rt.append(r[4]); inv_rt.append(r[5]); inv_rt.append(ip.ty)
            inv_rt.append(r[6]); inv_rt.append(r[7]); inv_rt.append(r[8]); inv_rt.append(ip.tz)
            var k = intrinsics[v].copy()
            k_flat.append(k.fx); k_flat.append(k.fy)
            k_flat.append(k.cx); k_flat.append(k.cy)
            k_flat.append(Float32(k.width)); k_flat.append(Float32(k.height))

        var d_pts = self.upload(pts_world_all)
        var d_dz = self.upload(depth_z_all)
        var d_inv = self.upload(inv_rt)
        var d_k = self.upload(k_flat)
        var total = num_v * n_px
        var d_conf = self.alloc(total)

        self.ctx.enqueue_function[_ma_multiview_conf_kernel](
            _dptr(d_pts),
            _dptr(d_dz),
            _dptr(d_inv),
            _dptr(d_k),
            _dptr(d_conf),
            Int32(num_v),
            Int32(n_px),
            abs_thresh,
            rel_thresh,
            grid_dim=(total + MA_GPU_BLK - 1) // MA_GPU_BLK,
            block_dim=MA_GPU_BLK,
        )
        self.dispatches += 1
        return self.download(d_conf, total)
