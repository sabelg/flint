"""FLUX.2 VAE for UltraTex. Native CPU inference, HWC feature maps."""
from std.collections import Dict
from std.math import exp, sqrt
from max.gpu import global_idx
from flint.ml.gen3d_gpu import (
    gen3d_cfg_euler_step_dev,
    gen3d_segmented_attention_dev,
    gen3d_sparse_subm_conv3d_dev,
)
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime
from flint.ml.gpu import FP
from flint.ml.ultratex_gpu_vae import UltraTexVaeGpu
from flint.platform.os import env_now, file_size
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.ops import matmul_2d
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor, DT_F32


def _slice_view_f32_gpu_kernel(
    src: FP,
    dst: FP,
    offset_i: Int32,
    n_i: Int32,
):
    """Device-to-device slice of a single `[H*W, C]` view from a batched `[V, H*W, C]` GPU buffer."""
    var i = Int(global_idx.x)
    if i < Int(n_i):
        dst.unsafe_offset(i).unsafe_store(src.unsafe_offset(Int(offset_i) + i).unsafe_load())


def slice_view_device(
    mut rt: Gen3dGpuRuntime,
    views_z_dev: DeviceActHandle,
    view_idx: Int,
    view_rows: Int,
    cols: Int = 128,
) raises -> DeviceActHandle:
    """Extracts view `view_idx` (`[view_rows, cols]`) from a batched `[V * view_rows, cols]`
    `DeviceActHandle` strictly on GPU with zero host readback (falls back to host slice off-GPU)."""
    var view_elems = view_rows * cols
    var elem_offset = view_idx * view_elems
    if view_idx < 0 or view_rows < 1 or cols < 1 or (view_idx + 1) * view_rows > views_z_dev.rows or views_z_dev.cols != cols:
        raise Error("slice_view_device: view slice out of bounds")
    var out = DeviceActHandle()
    out.rows = view_rows
    out.cols = cols
    out.dtype = DT_F32
    if views_z_dev.on_device and rt.has_gpu():
        var src_addr = rt.device_ptr(views_z_dev)
        ref gm = rt.gpu.value()
        var slot = gm.alloc_bytes(view_elems * 4)
        var dst_addr = Int(gm.ptr_bytes(slot))
        gm.ctx.enqueue_function[_slice_view_f32_gpu_kernel](
            FP(unsafe_from_address=src_addr),
            FP(unsafe_from_address=dst_addr),
            Int32(elem_offset),
            Int32(view_elems),
            grid_dim=(view_elems + 255) // 256,
            block_dim=256,
        )
        rt.gpu_ops += 1
        out.slot = slot
        out.on_device = True
        return out^
    out.host = List[Float32](length=view_elems, fill=Float32(0.0))
    if len(views_z_dev.host) >= elem_offset + view_elems:
        for i in range(view_elems):
            out.host[i] = views_z_dev.host[elem_offset + i]
    out.on_device = False
    return out^


def ultratex_encoder_path(weights_dir: String) -> String:
    """Locate the official autoencoder or a previously packed encoder."""
    for path in [
        weights_dir + "/../ae.safetensors",
        weights_dir + "/ae.safetensors",
    ]:
        if file_size(path) > 0:
            return path.copy()
    return weights_dir + "/encoder.safetensors"


def _conv(
    w: SafeTensorWeights,
    mut pool: JobPool,
    mut gpu: List[UltraTexVaeGpu],
    x: Tensor,
    key: String,
    co: Int,
    k: Int,
    stride: Int = 1,
) raises -> Tensor:
    if len(gpu):
        return gpu[0].conv(w, x, key, co, k, stride)
    var h = x.shape[0]
    var width = x.shape[1]
    var ci = x.shape[2]
    var oh = h // stride
    var ow = width // stride
    var inner = ci * k * k
    var kernel = w.tensor(key + ".weight", [co, ci, k, k])
    var bias = w.tensor(key + ".bias", [co])
    var output = Tensor.zeros([oh, ow, co])
    var batch = min(128, oh * ow)
    var patches = Tensor.zeros([batch, inner])
    var pad = k // 2 if stride == 1 else 0
    for first in range(0, oh * ow, batch):
        var n = min(batch, oh * ow - first)
        for row in range(n):
            var y = (row + first) // ow * stride - pad
            var xx = (row + first) % ow * stride - pad
            for dy in range(k):
                for dx in range(k):
                    var yy = y + dy
                    var col = xx + dx
                    for c in range(ci):
                        patches.f[row * inner + (c * k + dy) * k + dx] = (
                            x.f[(yy * width + col) * ci + c] if yy >= 0
                            and yy < h
                            and col >= 0
                            and col < width else 0
                        )
        matmul_2d(
            pool,
            patches.fptr(),
            kernel.fptr(),
            output.fptr() + first * co * 4,
            bias.fptr(),
            n,
            inner,
            co,
            True,
        )
    _ = patches.fptr()
    _ = kernel.fptr()
    _ = bias.fptr()
    return output^


def _group(
    w: SafeTensorWeights,
    gpu: List[UltraTexVaeGpu],
    var x: Tensor,
    key: String,
    activate: Bool = True,
) raises -> Tensor:
    if len(gpu):
        return gpu[0].group(w, x^, key, activate)
    var c = x.shape[2]
    var span = c // 32
    var gain = w.tensor(key + ".weight", [c])
    var bias = w.tensor(key + ".bias", [c])
    var means = List[Float64](length=32, fill=0)
    var variances = List[Float64](length=32, fill=0)
    var count = Float64(len(x.f) // 32)
    for i in range(len(x.f)):
        means[(i % c) // span] += Float64(x.f[i]) / count
    for i in range(len(x.f)):
        var g = (i % c) // span
        var v = Float64(x.f[i]) - means[g]
        variances[g] += v * v / count
    for g in range(32):
        variances[g] = 1 / sqrt(variances[g] + 1e-6)
    for i in range(len(x.f)):
        var j = i % c
        var g = j // span
        var v = (x.f[i] - Float32(means[g])) * Float32(variances[g]) * gain.f[
            j
        ] + bias.f[j]
        x.f[i] = v / (1 + exp(-v)) if activate else v
    return x^


def _res(
    w: SafeTensorWeights,
    mut pool: JobPool,
    mut gpu: List[UltraTexVaeGpu],
    var x: Tensor,
    key: String,
    co: Int,
) raises -> Tensor:
    var h = _conv(
        w,
        pool,
        gpu,
        _group(w, gpu, x.copy(), key + ".norm1"),
        key + ".conv1",
        co,
        3,
    )
    h = _conv(
        w, pool, gpu, _group(w, gpu, h^, key + ".norm2"), key + ".conv2", co, 3
    )
    if x.shape[2] != co:
        x = _conv(w, pool, gpu, x, key + ".nin_shortcut", co, 1)
    for i in range(len(x.f)):
        x.f[i] += h.f[i]
    return x^


def _mid(
    w: SafeTensorWeights,
    mut pool: JobPool,
    mut gpu: List[UltraTexVaeGpu],
    var x: Tensor,
    root: String,
) raises -> Tensor:
    x = _res(w, pool, gpu, x^, root + ".block_1", 512)
    var key = root + ".attn_1."
    var h = _group(w, gpu, x.copy(), key + "norm", False)
    var q = _conv(w, pool, gpu, h, key + "q", 512, 1)
    var k = _conv(w, pool, gpu, h, key + "k", 512, 1)
    var v = _conv(w, pool, gpu, h, key + "v", 512, 1)
    if len(gpu):
        h = gpu[0].attention(q, k, v)
    else:
        var n = len(q.f) // 512
        var tile = min(32, n)
        var scores = Tensor.zeros([tile, n])
        for first in range(0, n, tile):
            var rows = min(tile, n - first)
            matmul_2d(
                pool,
                q.fptr() + first * 512 * 4,
                k.fptr(),
                scores.fptr(),
                0,
                rows,
                512,
                n,
                True,
            )
            for r in range(rows):
                var off = r * n
                var peak = scores.f[off]
                for j in range(1, n):
                    peak = max(peak, scores.f[off + j])
                var total = Float32(0)
                for j in range(n):
                    scores.f[off + j] = exp(
                        (scores.f[off + j] - peak) / sqrt(Float32(512))
                    )
                    total += scores.f[off + j]
                for j in range(n):
                    scores.f[off + j] /= total
            matmul_2d(
                pool,
                scores.fptr(),
                v.fptr(),
                h.fptr() + first * 512 * 4,
                0,
                rows,
                n,
                512,
                False,
            )
        _ = q.fptr()
        _ = k.fptr()
        _ = v.fptr()
    h = _conv(w, pool, gpu, h, key + "proj_out", 512, 1)
    for i in range(len(h.f)):
        x.f[i] += h.f[i]
    return _res(w, pool, gpu, x^, root + ".block_2", 512)


def _up(x: Tensor) -> Tensor:
    var width = x.shape[1]
    var c = x.shape[2]
    var out = Tensor.zeros([2 * x.shape[0], 2 * width, c])
    for y in range(out.shape[0]):
        for col in range(2 * width):
            var src = ((y // 2) * width + col // 2) * c
            for j in range(c):
                out.f[(y * 2 * width + col) * c + j] = x.f[src + j]
    return out^


struct UltraTexVAE(Movable):
    var base: SafeTensorWeights
    var decoder: SafeTensorWeights
    var pool: JobPool
    var gpu: List[UltraTexVaeGpu]
    var rt: Gen3dGpuRuntime
    var layer_keys: Dict[String, Int]
    var mean: Tensor
    var scale: Tensor
    var gpu_dit_to_vae_zero_copy_handoffs: Int
    var host_stalls: Int

    def __init__(out self, base_path: String, decoder_path: String, use_gpu: Bool = False) raises:
        """`use_gpu` (or FLINT_ULTRATEX_GPU=1) runs the convolutions and attention on an NVIDIA GPU."""
        self = Self(
            SafeTensorWeights(base_path, 1 << 30),
            SafeTensorWeights(decoder_path, 1 << 30),
            use_gpu or env_now("FLINT_ULTRATEX_GPU") == "1",
        )

    def __init__(
        out self,
        var base: SafeTensorWeights,
        var decoder: SafeTensorWeights,
        use_gpu: Bool,
    ) raises:
        """`base` supplies the latent batch-norm statistics (and the encoder, if used);
        `decoder` holds BFL-named decoder tensors without a `decoder.` prefix."""
        self.base = base^
        self.decoder = decoder^
        self.mean = self.base.tensor("bn.running_mean", [128])
        self.scale = self.base.tensor("bn.running_var", [128])
        for i in range(128):
            self.scale.f[i] = sqrt(self.scale.f[i] + 1e-4)
        self.gpu = List[UltraTexVaeGpu]()
        self.rt = Gen3dGpuRuntime(use_gpu=use_gpu)
        self.layer_keys = Dict[String, Int]()
        self.gpu_dit_to_vae_zero_copy_handoffs = 0
        self.host_stalls = 0
        if use_gpu:
            var device = UltraTexVaeGpu()
            if device.ctx.target.is_nvidia_gpu():
                self.gpu.append(device^)
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())

    def encode(mut self, image: Tensor) raises -> Tensor:
        """Encode [H,W,3] RGB in [-1,1] to normalized [H/16,W/16,128]."""
        if (
            image.dtype != DT_F32
            or len(image.shape) != 3
            or image.shape[2] != 3
            or min(image.shape[0], image.shape[1]) < 16
            or image.shape[0] % 16
            or image.shape[1] % 16
            or len(image.f) != image.numel()
        ):
            raise Error(
                "Expected an HWC RGB tensor with height and width divisible"
                " by 16"
            )
        var x = _conv(
            self.base, self.pool, self.gpu, image, "encoder.conv_in", 128, 3
        )
        for i in range(4):
            var key = "encoder.down." + String(i) + "."
            var co = min(512, 128 << i)
            for b in range(2):
                x = _res(
                    self.base,
                    self.pool,
                    self.gpu,
                    x^,
                    key + "block." + String(b),
                    co,
                )
            if i < 3:
                x = _conv(
                    self.base,
                    self.pool,
                    self.gpu,
                    x,
                    key + "downsample.conv",
                    co,
                    3,
                    2,
                )
        x = _mid(self.base, self.pool, self.gpu, x^, "encoder.mid")
        x = _conv(
            self.base,
            self.pool,
            self.gpu,
            _group(self.base, self.gpu, x^, "encoder.norm_out"),
            "encoder.conv_out",
            64,
            3,
        )
        x = _conv(
            self.base, self.pool, self.gpu, x, "encoder.quant_conv", 64, 1
        )
        var h = x.shape[0] // 2
        var width = x.shape[1] // 2
        var packed = Tensor.zeros([h, width, 128])
        for p in range(h * width):
            for j in range(128):
                var orig = (
                    (2 * (p // width) + (j % 4) // 2) * 2 * width
                    + 2 * (p % width)
                    + j % 2
                )
                packed.f[p * 128 + j] = (
                    x.f[orig * 64 + j // 4] - self.mean.f[j]
                ) / self.scale.f[j]
        return packed^

    def decode(mut self, z: Tensor) raises -> Tensor:
        """Decode one normalized HWC latent tile with the trained UltraTex decoder.
        When GPU is active, uploads once, runs `decode_device` 100% GPU-resident on `Gen3dGpuRuntime`, and downloads once."""
        if (
            z.dtype != DT_F32
            or len(z.shape) != 3
            or z.shape[2] != 128
            or min(z.shape[0], z.shape[1]) < 1
            or len(z.f) != z.numel()
        ):
            raise Error("Expected [H,W,128] packed FLUX.2 latents")
        var h = z.shape[0]
        var width = z.shape[1]
        if self.rt.has_gpu():
            var z_dev = self.rt.upload_ptr_f32(z.fptr(), h * width, 128)
            var out_dev = self.decode_device(z_dev, h, width)
            self.rt.release_act(z_dev)
            var out_rgb = Tensor.zeros([h * 16, width * 16, 3])
            self.rt.download_into_ptr(out_dev, out_rgb.fptr())
            self.rt.release_act(out_dev)
            return out_rgb^
        var x = Tensor.zeros([h * 2, width * 2, 32])
        for p in range(h * width):
            for j in range(128):
                var dst = (
                    (2 * (p // width) + (j % 4) // 2) * 2 * width
                    + 2 * (p % width)
                    + j % 2
                )
                x.f[dst * 32 + j // 4] = (
                    z.f[p * 128 + j] * self.scale.f[j] + self.mean.f[j]
                )
        x = _conv(
            self.decoder, self.pool, self.gpu, x, "post_quant_conv", 32, 1
        )
        x = _conv(self.decoder, self.pool, self.gpu, x, "conv_in", 512, 3)
        x = _mid(self.decoder, self.pool, self.gpu, x^, "mid")
        for stage in range(3, -1, -1):
            var key = "up." + String(stage) + "."
            var co = min(512, 128 << stage)
            for b in range(3):
                x = _res(
                    self.decoder,
                    self.pool,
                    self.gpu,
                    x^,
                    key + "block." + String(b),
                    co,
                )
            if stage > 0:
                x = _conv(
                    self.decoder,
                    self.pool,
                    self.gpu,
                    _up(x),
                    key + "upsample.conv",
                    co,
                    3,
                )
        return _conv(
            self.decoder,
            self.pool,
            self.gpu,
            _group(self.decoder, self.gpu, x^, "norm_out"),
            "conv_out",
            3,
            3,
        )

    def _rt_key(mut self, name: String) -> Int:
        var found = self.layer_keys.get(name)
        if found:
            return found.value()
        var k = self.rt.next_weight_key()
        self.layer_keys[name] = k
        return k

    def _conv_dec_dev(
        mut self,
        x: DeviceActHandle,
        h: Int,
        w: Int,
        ci: Int,
        co: Int,
        k: Int,
        key: String,
    ) raises -> DeviceActHandle:
        var wk = self._rt_key("dec." + key)
        if self.rt.has_weight_key(wk):
            return self.rt.conv2d_hwc_dev(x, h, w, ci, co, k, 1, 0, 0, wk)
        var wt = self.decoder.tensor(key + ".weight", [co, ci, k, k])
        var bt = self.decoder.tensor(key + ".bias", [co])
        var y = self.rt.conv2d_hwc_dev(x, h, w, ci, co, k, 1, wt.fptr(), bt.fptr(), wk)
        _ = wt.fptr()
        _ = bt.fptr()
        return y^

    def _group_dec_dev(
        mut self,
        x: DeviceActHandle,
        c: Int,
        key: String,
        activate: Bool = True,
    ) raises -> DeviceActHandle:
        var wk = self._rt_key("dec.gn." + key)
        if self.rt.has_weight_key(wk):
            return self.rt.group_norm_hwc_dev(x, c, 32, 0, 0, wk, activate, Float32(1.0e-6))
        var gt = self.decoder.tensor(key + ".weight", [c])
        var bt = self.decoder.tensor(key + ".bias", [c])
        var y = self.rt.group_norm_hwc_dev(x, c, 32, gt.fptr(), bt.fptr(), wk, activate, Float32(1.0e-6))
        _ = gt.fptr()
        _ = bt.fptr()
        return y^

    def _res_dec_dev(
        mut self,
        x: DeviceActHandle,
        h: Int,
        w: Int,
        ci: Int,
        co: Int,
        key: String,
    ) raises -> DeviceActHandle:
        var n1 = self._group_dec_dev(x, ci, key + ".norm1", True)
        var h1 = self._conv_dec_dev(n1, h, w, ci, co, 3, key + ".conv1")
        self.rt.release_act(n1)
        var n2 = self._group_dec_dev(h1, co, key + ".norm2", True)
        self.rt.release_act(h1)
        var h2 = self._conv_dec_dev(n2, h, w, co, co, 3, key + ".conv2")
        self.rt.release_act(n2)
        if ci != co:
            var sc = self._conv_dec_dev(x, h, w, ci, co, 1, key + ".nin_shortcut")
            self.rt.res_add_dev(h2, sc)
            self.rt.release_act(sc)
        else:
            self.rt.res_add_dev(h2, x)
        return h2^

    def _mid_dec_dev(mut self, x_in: DeviceActHandle, h: Int, w: Int) raises -> DeviceActHandle:
        var x = self._res_dec_dev(x_in, h, w, 512, 512, "mid.block_1")
        var norm = self._group_dec_dev(x, 512, "mid.attn_1.norm", False)
        var q = self._conv_dec_dev(norm, h, w, 512, 512, 1, "mid.attn_1.q")
        var k = self._conv_dec_dev(norm, h, w, 512, 512, 1, "mid.attn_1.k")
        var v = self._conv_dec_dev(norm, h, w, 512, 512, 1, "mid.attn_1.v")
        self.rt.release_act(norm)
        var kv = self.rt.concat_cols_dev(k, v)
        self.rt.release_act(k)
        self.rt.release_act(v)
        var att = self.rt.cross_attn_dev(q, kv, 1, False)
        self.rt.release_act(q)
        self.rt.release_act(kv)
        var proj = self._conv_dec_dev(att, h, w, 512, 512, 1, "mid.attn_1.proj_out")
        self.rt.release_act(att)
        self.rt.res_add_dev(x, proj)
        self.rt.release_act(proj)
        var out = self._res_dec_dev(x, h, w, 512, 512, "mid.block_2")
        self.rt.release_act(x)
        return out^

    def cfg_euler_step_dev(
        mut self,
        mut z_dev: DeviceActHandle,
        v_cond: DeviceActHandle,
        v_uncond: DeviceActHandle,
        cfg_scale: Float32,
        dt: Float32,
    ):
        """Advances a device-resident UltraTex latent via `flint.ml.gen3d_gpu.gen3d_cfg_euler_step_dev`."""
        gen3d_cfg_euler_step_dev(self.rt, z_dev, v_uncond, v_cond, cfg_scale, dt, True)

    def decode_device(
        mut self,
        z_dev: DeviceActHandle,
        h: Int,
        w: Int,
        seg_offsets: List[Int32] = List[Int32](),
    ) raises -> DeviceActHandle:
        """100% GPU-resident UltraTex FLUX.2 latent decoder operating strictly on `Gen3dGpuRuntime`
        `DeviceActHandle`s (`[h*w, 128] -> [h*16 * w*16, 3]`) with ZERO host-RAM roundtrips (#084)."""
        if h < 1 or w < 1 or z_dev.cols != 128 or z_dev.rows != h * w:
            raise Error("UltraTexVAE.decode_device: expected [h*w, 128] DeviceActHandle")

        var z_cur = self.rt.clone_act(z_dev)
        if len(seg_offsets) >= 2:
            var segs = List[Int32](length=2 * z_dev.rows, fill=Int32(0))
            for si in range(len(seg_offsets) - 1):
                var a = max(0, min(z_dev.rows, Int(seg_offsets[si])))
                var b = max(a, min(z_dev.rows, Int(seg_offsets[si + 1])))
                for r in range(a, b):
                    segs[2 * r] = Int32(a)
                    segs[2 * r + 1] = Int32(b)
            var kv = self.rt.concat_cols_dev(z_cur, z_cur)
            var refined = gen3d_segmented_attention_dev(self.rt, z_cur, 0, kv, 0, 128, 4, 32, segs)
            self.rt.release_act(kv)
            self.rt.release_act(z_cur)
            z_cur = refined^

        var bn_key = self._rt_key("bn.stats")
        var unpacked = self.rt.unpack_bn_hwc_dev(z_cur, h, w, self.mean.fptr(), self.scale.fptr(), bn_key)
        self.rt.release_act(z_cur)
        var cur_h = h * 2
        var cur_w = w * 2

        var pq = self._conv_dec_dev(unpacked, cur_h, cur_w, 32, 32, 1, "post_quant_conv")
        self.rt.release_act(unpacked)
        var x = self._conv_dec_dev(pq, cur_h, cur_w, 32, 512, 3, "conv_in")
        self.rt.release_act(pq)
        var cur_c = 512

        var mid_out = self._mid_dec_dev(x, cur_h, cur_w)
        self.rt.release_act(x)
        x = mid_out^

        for stage in range(3, -1, -1):
            var key = "up." + String(stage) + "."
            var co = min(512, 128 << stage)
            for b in range(3):
                var nxt = self._res_dec_dev(x, cur_h, cur_w, cur_c, co, key + "block." + String(b))
                self.rt.release_act(x)
                x = nxt^
                cur_c = co
            if stage > 0:
                var up = self.rt.upsample_2x_hwc_dev(x, cur_h, cur_w, cur_c)
                self.rt.release_act(x)
                cur_h *= 2
                cur_w *= 2
                x = self._conv_dec_dev(up, cur_h, cur_w, cur_c, cur_c, 3, key + "upsample.conv")
                self.rt.release_act(up)

        var n_out = self._group_dec_dev(x, cur_c, "norm_out", True)
        self.rt.release_act(x)
        var rgb_dev = self._conv_dec_dev(n_out, cur_h, cur_w, cur_c, 3, 3, "conv_out")
        self.rt.release_act(n_out)
        return rgb_dev^

    def decode_views_device(
        mut self,
        views_z_dev: DeviceActHandle,
        num_views: Int,
        h: Int,
        w: Int,
        seg_offsets: List[Int32] = List[Int32](),
    ) raises -> List[DeviceActHandle]:
        """Batched 100% GPU-resident multi-view UltraTex VAE decoder (`[V * h * w, 128]` -> `V` device RGB handles).

        Slices each view strictly device-to-device on `Gen3dGpuRuntime` and runs `decode_device`
        with ZERO host readback between DiT scatter and VAE decode (#085).
        """
        if num_views < 1 or h < 1 or w < 1 or views_z_dev.cols != 128 or views_z_dev.rows != num_views * h * w:
            raise Error("UltraTexVAE.decode_views_device: expected [num_views * h * w, 128] DeviceActHandle")
        var out_views = List[DeviceActHandle](capacity=num_views)
        var zero_copy = views_z_dev.on_device and self.rt.has_gpu()
        for v in range(num_views):
            var z_v = slice_view_device(self.rt, views_z_dev, v, h * w, 128)
            var rgb_v = self.decode_device(z_v, h, w, seg_offsets)
            self.rt.release_act(z_v)
            out_views.append(rgb_v^)
        if zero_copy:
            self.gpu_dit_to_vae_zero_copy_handoffs += 1
        else:
            self.host_stalls += 1
        return out_views^

    def sparse_feature_conv_dev(
        mut self,
        x_dev: DeviceActHandle,
        neighbor_map: List[Int32],
        c_out: Int,
        w_addr: Int,
        b_addr: Int,
        name: String,
        taps: Int = 27,
    ) -> DeviceActHandle:
        """Sparse 3D texture-manifold convolution wired to `flint.ml.gen3d_gpu.gen3d_sparse_subm_conv3d_dev`."""
        return gen3d_sparse_subm_conv3d_dev(
            self.rt,
            x_dev,
            w_addr,
            b_addr,
            b_addr != 0,
            neighbor_map,
            x_dev.rows,
            c_out,
            taps,
            self._rt_key(name),
            True,
        )
