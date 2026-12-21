"""TRELLIS Text XL's two flow transformers and their guided Euler sampler.

The sparse-structure flow denoises an 8-channel 16^3 grid (4096 tokens). The
structured-latent (SLat) flow denoises 8 features per occupied 64^3 voxel: sparse
ResBlocks halve the grid to 32^3, 28 cross-attention blocks run over the remaining
voxels, and ResBlocks with skip connections bring it back. Both transformers are
1280 wide with 16 heads of 80 and cross-attend to CLIP's 77 x 768 text states.
"""
from std.math import cos, exp, log, sin, sqrt, tanh
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime, _g3d_euler_cfg_f32_kernel
from flint.ml.hi3d_sparse import SparseGrid
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import DT_I32, Tensor
from flint.ml.trellis_gpu import ACT_GELU, ACT_SILU, Rows, TrellisGpu, half
from flint.ml.vision_ops import weighted_linear

comptime WIDTH: Int = 1280
comptime HEADS: Int = 16
comptime DIM: Int = 80
comptime BLOCKS: Int = 28
comptime _CTX: Int = 768


trait TrellisVelocity:
    def velocity(mut self, mut gpu: TrellisGpu, x: Tensor, model_time: Float32, conditional: Bool) raises -> Tensor:
        """Predicted flow velocity for `x` at time `model_time` (0..1000)."""
        ...

    def velocity_dev(mut self, mut gpu: TrellisGpu, x_dev: Rows, model_time: Float32, conditional: Bool) raises -> Rows:
        """Device-resident flow velocity for `x_dev` at `model_time` (0..1000) with zero per-step host round-trip (`#084`)."""
        ...


# ---------------------------------------------------------------- shared pieces


def _round_half(mut x: Tensor):
    for i in range(len(x.f)):
        x.f[i] = half(x.f[i])


def _silu_half(x: Tensor) -> Tensor:
    var y = Tensor.zeros(x.shape.copy())
    for i in range(len(x.f)):
        var v = x.f[i]
        y.f[i] = half(v / (1 + exp(-v)))
    return y^


def timestep_embedding(weights: SafeTensorWeights, mut pool: JobPool, model_time: Float32) raises -> Tensor:
    """TimestepEmbedder: [cos | sin] of 128 frequencies, then a float32 SiLU MLP."""
    var te = Tensor.zeros([1, 256])
    for j in range(128):
        var freq = exp(-log(Float32(10000)) * Float32(j) / 128)
        var arg = model_time * freq
        te.f[j] = cos(arg)
        te.f[j + 128] = sin(arg)
    te = weighted_linear(weights, pool, te, "t_embedder.mlp.0", WIDTH)
    for i in range(len(te.f)):
        te.f[i] = te.f[i] / (1 + exp(-te.f[i]))
    te = weighted_linear(weights, pool, te, "t_embedder.mlp.2", WIDTH)
    _round_half(te)
    return te^


def absolute_position(coords: Tensor, width: Int = WIDTH, rounded: Bool = True) raises -> Tensor:
    """AbsolutePositionEmbedder(width, 3) of [N, 4] batch/xyz coordinates: per axis, sines then
    cosines of width // 6 frequencies, zero-padded to `width`; fp16-rounded when `rounded`."""
    var n = coords.shape[0]
    var freq = width // 3 // 2
    var out = Tensor.zeros([n, width])
    var freqs = List[Float32](capacity=freq)
    for j in range(freq):
        freqs.append(1 / Float32(10000) ** (Float32(j) / Float32(freq)))
    for r in range(n):
        for axis in range(3):
            var p = Float32(coords.i[r * 4 + 1 + axis])
            var base = r * width + axis * 2 * freq
            for j in range(freq):
                var a = sin(p * freqs[j])
                var b = cos(p * freqs[j])
                out.f[base + j] = half(a) if rounded else a
                out.f[base + freq + j] = half(b) if rounded else b
    return out^


def cross_blocks(
    mut gpu: TrellisGpu,
    weights: SafeTensorWeights,
    mut x: Rows,
    temb: Tensor,
    context: Rows,
    cross_rms: Bool,
    segments: Int,
    context_segments: Int,
) raises:
    """The 28 ModulatedTransformerCrossBlocks, full self-attention over all rows of `x`.
    `segments` / `context_segments` (full key ranges) serve the float32 attention kernel when
    `gpu.tensor_core_attention` is off."""
    var act = gpu.upload(_silu_half(temb))
    for block in range(BLOCKS):
        var key = "blocks." + String(block) + "."
        # Device buffers free when their owners die, so every intermediate keeps its own
        # name and the block ends with a sync before any of them goes out of scope.
        var mod = gpu.linear(weights, act, key + "adaLN_modulation.1", 6 * WIDTH)
        var m = mod.address()
        var n1 = gpu.norm(x, 1e-6, mod=m, shift=0, scale=1)
        var qkv = gpu.linear(weights, n1, key + "self_attn.to_qkv", 3 * WIDTH)
        gpu.rms_heads(qkv, 0, gpu.vector(weights, key + "self_attn.q_rms_norm.gamma", [HEADS, DIM]), HEADS, DIM)
        gpu.rms_heads(qkv, WIDTH, gpu.vector(weights, key + "self_attn.k_rms_norm.gamma", [HEADS, DIM]), HEADS, DIM)
        var sa = gpu.full_attention(qkv, 0, qkv, WIDTH, 2 * WIDTH, HEADS, DIM) if gpu.tensor_core_attention else gpu.attention(
            qkv, 0, qkv, WIDTH, 2 * WIDTH, HEADS, DIM, segments
        )
        var so = gpu.linear(weights, sa, key + "self_attn.to_out", WIDTH)
        gpu.add(x, so, m, 2)

        var n2 = gpu.norm(
            x,
            1e-6,
            gain=gpu.vector(weights, key + "norm2.weight", [WIDTH]),
            bias=gpu.vector(weights, key + "norm2.bias", [WIDTH]),
        )
        var q = gpu.linear(weights, n2, key + "cross_attn.to_q", WIDTH)
        var kv = gpu.linear(weights, context, key + "cross_attn.to_kv", 2 * WIDTH)
        if cross_rms:
            gpu.rms_heads(q, 0, gpu.vector(weights, key + "cross_attn.q_rms_norm.gamma", [HEADS, DIM]), HEADS, DIM)
            gpu.rms_heads(kv, 0, gpu.vector(weights, key + "cross_attn.k_rms_norm.gamma", [HEADS, DIM]), HEADS, DIM)
        var ca = gpu.full_attention(q, 0, kv, 0, WIDTH, HEADS, DIM) if gpu.tensor_core_attention else gpu.attention(
            q, 0, kv, 0, WIDTH, HEADS, DIM, context_segments
        )
        var co = gpu.linear(weights, ca, key + "cross_attn.to_out", WIDTH)
        gpu.add(x, co)

        var n3 = gpu.norm(x, 1e-6, mod=m, shift=3, scale=4)
        var up = gpu.linear(weights, n3, key + "mlp.mlp.0", 4 * WIDTH)
        gpu.activate(up, ACT_GELU)
        var down = gpu.linear(weights, up, key + "mlp.mlp.2", WIDTH)
        gpu.add(x, down, m, 5)
        gpu.flush()
        _ = mod.count() + n1.count() + qkv.count() + sa.count() + so.count() + n2.count()
        _ = q.count() + kv.count() + ca.count() + co.count() + n3.count() + up.count() + down.count()
    _ = act.count()


def _half_copy(x: Tensor) -> Tensor:
    var y = Tensor.zeros(x.shape.copy())
    for i in range(len(x.f)):
        y.f[i] = half(x.fget(i))
    return y^


# ---------------------------------------------------------------- sparse structure flow


struct TrellisStructureFlow(Movable, TrellisVelocity):
    """SparseStructureFlowModel: velocity of an [8,16,16,16] structure latent."""

    var weights: SafeTensorWeights
    var pool: JobPool
    var cond: Rows
    var neg: Rows
    var pos: Tensor
    var pos_dev: Rows
    var segments: Int
    var context_segments: Int

    def __init__(out self, mut gpu: TrellisGpu, path: String, cond: Tensor, neg: Tensor) raises:
        if cond.shape != [77, _CTX] or neg.shape != [77, _CTX]:
            raise Error("Expected [77, 768] CLIP conditioning")
        self.weights = SafeTensorWeights(path, 4 << 30)
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())
        self.cond = gpu.upload(_half_copy(cond))
        self.neg = gpu.upload(_half_copy(neg))
        self.pos = self.weights.tensor("pos_emb", [4096, WIDTH])
        self.pos_dev = gpu.upload(_half_copy(self.pos))
        self.segments = gpu.full_segments(4096, 4096)
        self.context_segments = gpu.full_segments(4096, 77)

    def velocity_dev(mut self, mut gpu: TrellisGpu, x_dev: Rows, model_time: Float32, conditional: Bool) raises -> Rows:
        """Device-resident structure flow velocity `[4096, 8] -> [4096, 8]` with zero per-step host round-trip (`#084`)."""
        if x_dev.rows != 4096 or x_dev.cols != 8:
            raise Error("Expected a device-resident [4096, 8] structure latent")
        var in_w = gpu.vector(self.weights, "input_layer.weight", [WIDTH, 8])
        var in_b = gpu.vector(self.weights, "input_layer.bias", [WIDTH])
        var d = gpu.dense32(x_dev, in_w, in_b, WIDTH)
        gpu.add(d, self.pos_dev)
        var temb = timestep_embedding(self.weights, self.pool, model_time)
        if conditional:
            cross_blocks(gpu, self.weights, d, temb, self.cond, True, self.segments, self.context_segments)
        else:
            cross_blocks(gpu, self.weights, d, temb, self.neg, True, self.segments, self.context_segments)
        var d_norm = gpu.norm(d, 1e-5)
        var out_w = gpu.vector(self.weights, "out_layer.weight", [8, WIDTH])
        var out_b = gpu.vector(self.weights, "out_layer.bias", [8])
        var out_dev = gpu.dense32(d_norm, out_w, out_b, 8)
        gpu.flush()
        _ = d.count() + d_norm.count()
        return out_dev^

    def velocity(mut self, mut gpu: TrellisGpu, x: Tensor, model_time: Float32, conditional: Bool) raises -> Tensor:
        if x.shape != [8, 16, 16, 16]:
            raise Error("Expected an [8,16,16,16] structure latent")
        var rows = Tensor.zeros([4096, 8])
        for r in range(4096):
            for c in range(8):
                rows.f[r * 8 + c] = x.fget(c * 4096 + r)
        var x_dev = gpu.upload(rows)
        var v_dev = self.velocity_dev(gpu, x_dev, model_time, conditional)
        var out = gpu.download(v_dev)
        _ = x_dev.count() + v_dev.count()
        var v = Tensor.zeros([8, 16, 16, 16])
        for r in range(4096):
            for c in range(8):
                v.f[c * 4096 + r] = out.f[r * 8 + c]
        return v^


# ---------------------------------------------------------------- structured latent flow


def neighbor_table(coords: Tensor, edge: Int) raises -> List[Int32]:
    """[N, 27] rows of neighbouring sites (-1 when empty) for [N,4] batch/xyz coordinates."""
    var n = coords.shape[0]
    var xyz = List[Int](capacity=3 * n)
    for r in range(n):
        for j in range(3):
            xyz.append(coords.i[r * 4 + 1 + j])
    var grid = SparseGrid(Tensor.ints(DT_I32, [n, 3], xyz^), edge)
    var table = List[Int32](capacity=27 * n)
    for r in range(n):
        for tap in range(27):
            table.append(
                Int32(
                    grid.get(
                        grid.xyz.i[3 * r] + tap // 9 - 1,
                        grid.xyz.i[3 * r + 1] + tap // 3 % 3 - 1,
                        grid.xyz.i[3 * r + 2] + tap % 3 - 1,
                    )
                )
            )
    return table^


def downsample_coords(coords: Tensor) raises -> Tuple[Tensor, List[Int]]:
    """SparseDownsample(2): sorted unique halved coordinates and each input row's parent."""
    var n = coords.shape[0]
    var top = List[Int](length=3, fill=0)
    for r in range(n):
        for a in range(3):
            top[a] = max(top[a], coords.i[r * 4 + 1 + a] // 2 + 1)
    var codes = List[Int](capacity=n)
    var lut = List[Int](length=top[0] * top[1] * top[2], fill=-1)
    for r in range(n):
        var code = ((coords.i[r * 4 + 1] // 2) * top[1] + coords.i[r * 4 + 2] // 2) * top[2] + coords.i[r * 4 + 3] // 2
        codes.append(code)
        lut[code] = 0
    var rows = List[Int]()
    var count = 0
    for code in range(len(lut)):
        if lut[code] == 0:
            lut[code] = count
            count += 1
            rows.extend([0, code // (top[1] * top[2]), code // top[2] % top[1], code % top[2]])
    var parent = List[Int](capacity=n)
    for r in range(n):
        parent.append(lut[codes[r]])
    return (Tensor.ints(DT_I32, [count, 4], rows^), parent^)


struct TrellisLatentFlow(Movable, TrellisVelocity):
    """SLatFlowModel: velocity of [N, 8] structured-latent features on fixed voxels."""

    var weights: SafeTensorWeights
    var pool: JobPool
    var cond: Rows
    var neg: Rows
    var rows: Int
    var coarse_rows: Int
    var parent: Int
    var first: Int
    var child: Int
    var fine_map: Int
    var coarse_map: Int
    var segments: Int
    var context_segments: Int
    var ape: Rows

    def __init__(out self, mut gpu: TrellisGpu, path: String, cond: Tensor, neg: Tensor, coords: Tensor) raises:
        if cond.shape != [77, _CTX] or neg.shape != [77, _CTX]:
            raise Error("Expected [77, 768] CLIP conditioning")
        if coords.dtype != DT_I32 or coords.rank() != 2 or coords.shape[1] != 4 or coords.shape[0] < 1:
            raise Error("Expected [N,4] int32 voxel coordinates")
        self.weights = SafeTensorWeights(path, 4 << 30)
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())
        self.cond = gpu.upload(_half_copy(cond))
        self.neg = gpu.upload(_half_copy(neg))
        self.rows = coords.shape[0]
        var down = downsample_coords(coords)
        var coarse = down[0].copy()
        self.coarse_rows = coarse.shape[0]
        var parent = List[Int32](capacity=self.rows)
        var counts = List[Int](length=self.coarse_rows + 1, fill=0)
        for p in down[1]:
            parent.append(Int32(p))
            counts[p + 1] += 1
        for i in range(self.coarse_rows):
            counts[i + 1] += counts[i]
        var first = List[Int32](capacity=self.coarse_rows + 1)
        for c in counts:
            first.append(Int32(c))
        var fill = counts.copy()
        var child = List[Int32](length=self.rows, fill=0)
        for r in range(self.rows):
            var p = down[1][r]
            child[fill[p]] = Int32(r)
            fill[p] += 1
        self.parent = gpu.table(parent)
        self.first = gpu.table(first)
        self.child = gpu.table(child)
        self.fine_map = gpu.table(neighbor_table(coords, 64))
        self.coarse_map = gpu.table(neighbor_table(coarse, 32))
        self.segments = gpu.full_segments(self.coarse_rows, self.coarse_rows)
        self.context_segments = gpu.full_segments(self.coarse_rows, 77)
        self.ape = gpu.upload(absolute_position(coarse))

    def _res(mut self, mut gpu: TrellisGpu, x: Rows, key: String, co: Int, map: Int, act: Rows) raises -> Rows:
        """SparseResBlock3d on already up/downsampled input `x`."""
        var ci = x.cols
        var emb = gpu.linear(self.weights, act, key + "emb_layers.1", 2 * co)
        var n1 = gpu.norm(
            x,
            1e-6,
            gain=gpu.vector(self.weights, key + "norm1.weight", [ci]),
            bias=gpu.vector(self.weights, key + "norm1.bias", [ci]),
            act=ACT_SILU,
        )
        var c1 = gpu.conv(self.weights, n1, key + "conv1.conv", co, map)
        # emb = [scale | shift]
        var n2 = gpu.norm(c1, 1e-6, mod=emb.address(), shift=1, scale=0, act=ACT_SILU)
        var h = gpu.conv(self.weights, n2, key + "conv2.conv", co, map)
        if ci == co:
            gpu.add(h, x)
            gpu.flush()
        else:
            var skip = gpu.linear(self.weights, x, key + "skip_connection", co)
            gpu.add(h, skip)
            gpu.flush()
            _ = skip.count()
        _ = emb.count() + n1.count() + c1.count() + n2.count()
        return h^

    def velocity_dev(mut self, mut gpu: TrellisGpu, x_dev: Rows, model_time: Float32, conditional: Bool) raises -> Rows:
        """Device-resident SLat flow velocity `[N, 8] -> [N, 8]` with zero per-step host round-trip (`#084`)."""
        if x_dev.rows != self.rows or x_dev.cols != 8:
            raise Error("Expected device-resident [N, 8] structured latent features")
        var in_w = gpu.vector(self.weights, "input_layer.weight", [256, 8])
        var in_b = gpu.vector(self.weights, "input_layer.bias", [256])
        var h = gpu.dense32(x_dev, in_w, in_b, 256)
        var temb = timestep_embedding(self.weights, self.pool, model_time)
        var act = gpu.upload(_silu_half(temb))
        var skip0 = self._res(gpu, h, "input_blocks.0.", 256, self.fine_map, act)
        var skip1 = self._res(gpu, skip0, "input_blocks.1.", 256, self.fine_map, act)
        var pooled = gpu.mean_children(skip1, self.first, self.child, self.coarse_rows)
        var skip2 = self._res(gpu, pooled, "input_blocks.2.", WIDTH, self.coarse_map, act)
        var t = gpu.concat(skip2, gpu.empty(self.coarse_rows, 0))
        gpu.add(t, self.ape)
        if conditional:
            cross_blocks(gpu, self.weights, t, temb, self.cond, False, self.segments, self.context_segments)
        else:
            cross_blocks(gpu, self.weights, t, temb, self.neg, False, self.segments, self.context_segments)
        var joined = gpu.concat(t, skip2)
        var fine = gpu.gather(joined, self.parent, self.rows)
        var o0 = self._res(gpu, fine, "out_blocks.0.", 256, self.fine_map, act)
        var j1 = gpu.concat(o0, skip1)
        var o1 = self._res(gpu, j1, "out_blocks.1.", 256, self.fine_map, act)
        var j2 = gpu.concat(o1, skip0)
        var o2 = self._res(gpu, j2, "out_blocks.2.", 256, self.fine_map, act)
        var normed = gpu.norm(o2, 1e-5)
        var out_w = gpu.vector(self.weights, "out_layer.weight", [8, 256])
        var out_b = gpu.vector(self.weights, "out_layer.bias", [8])
        var out_dev = gpu.dense32(normed, out_w, out_b, 8)
        gpu.flush()
        _ = (
            h.count() + skip0.count() + skip1.count() + pooled.count() + skip2.count()
            + t.count() + joined.count() + fine.count() + o0.count() + j1.count()
            + o1.count() + j2.count() + o2.count() + normed.count() + act.count()
        )
        return out_dev^

    def velocity(mut self, mut gpu: TrellisGpu, x: Tensor, model_time: Float32, conditional: Bool) raises -> Tensor:
        if x.shape != [self.rows, 8]:
            raise Error("Expected [N, 8] structured latent features")
        var x_dev = gpu.upload(x)
        var v_dev = self.velocity_dev(gpu, x_dev, model_time, conditional)
        var out = gpu.download(v_dev)
        _ = x_dev.count() + v_dev.count()
        return out^


# ---------------------------------------------------------------- sampler


def trellis_time(step: Int, steps: Int) -> Float64:
    """`linspace`(1, 0, steps + 1) rescaled with rescale_t = 3."""
    var t = Float64(steps - step) / Float64(steps)
    return 3 * t / (1 + 2 * t)


def trellis_euler_cfg_step_rt(
    mut rt: Gen3dGpuRuntime,
    mut x_dev: DeviceActHandle,
    v_uncond: DeviceActHandle,
    v_cond: DeviceActHandle,
    cfg_scale: Float32,
    dt: Float32,
):
    """GPU-resident TRELLIS CFG Euler flow step routed directly through `Gen3dGpuRuntime` (`#084`):
    `x -= dt * (v_uncond + cfg_scale * (v_cond - v_uncond))`."""
    var n = x_dev.numel()
    if n <= 0:
        return
    if x_dev.on_device and v_uncond.on_device and v_cond.on_device and rt.gpu:
        try:
            ref gm = rt.gpu.value()
            gm.ctx.enqueue_function[_g3d_euler_cfg_f32_kernel](
                gm.ptr_as_fp_bytes(x_dev.slot),
                gm.ptr_as_fp_bytes(v_uncond.slot),
                gm.ptr_as_fp_bytes(v_cond.slot),
                Int32(n),
                cfg_scale,
                -dt,
                grid_dim=(n + 255) // 256,
                block_dim=256,
            )
            rt.gpu_ops += 1
            return
        except:
            pass
    for i in range(min(len(x_dev.host), min(len(v_uncond.host), len(v_cond.host)))):
        var v = v_uncond.host[i] + cfg_scale * (v_cond.host[i] - v_uncond.host[i])
        x_dev.host[i] -= dt * v


def sample_trellis_flow_dev[M: TrellisVelocity](
    mut model: M, mut gpu: TrellisGpu, var x: Tensor, steps: Int, verbose: Bool = False
) raises -> Tensor:
    """Device-resident FlowEulerGuidanceIntervalSampler: uploads latent ONCE into `Rows`,
    executes all `steps` via `model.velocity_dev` + `gpu.euler_cfg_step_dev` with ZERO per-step
    host round-trips, and downloads the final denoised latent ONCE (`#084`)."""
    if steps < 1:
        raise Error("Need at least one sampling step")
    if x.ext != 0:
        x = Tensor.floats(x.shape.copy(), x.owned_floats())
    var is_struct = x.shape == [8, 16, 16, 16]
    var x_dev: Rows
    if is_struct:
        var rows = Tensor.zeros([4096, 8])
        for r in range(4096):
            for c in range(8):
                rows.f[r * 8 + c] = x.fget(c * 4096 + r)
        x_dev = gpu.upload(rows)
    else:
        x_dev = gpu.upload(x)
    for i in range(steps):
        var t = trellis_time(i, steps)
        var dt = Float32(t - trellis_time(i + 1, steps))
        var mt = Float32(1000 * t)
        var v_dev = model.velocity_dev(gpu, x_dev, mt, True)
        if t >= 0.5 and t <= 0.95:
            var neg_dev = model.velocity_dev(gpu, x_dev, mt, False)
            # v_eff = neg + 8.5 * (v - neg) = 8.5 * v - 7.5 * neg
            gpu.euler_cfg_step_dev(x_dev, neg_dev, v_dev, Float32(8.5), dt)
            gpu.flush()
            _ = neg_dev.count()
        else:
            # Plain Euler on-device: v + 1.0 * (v - v) == v
            gpu.euler_cfg_step_dev(x_dev, v_dev, v_dev, Float32(1.0), dt)
            gpu.flush()
        _ = v_dev.count()
        if verbose:
            print("  step", i + 1, "of", steps)
    var done = gpu.download(x_dev)
    _ = x_dev.count()
    if is_struct:
        var out = Tensor.zeros([8, 16, 16, 16])
        for r in range(4096):
            for c in range(8):
                out.f[c * 4096 + r] = done.f[r * 8 + c]
        return out^
    return done^


def sample_trellis_flow[M: TrellisVelocity](
    mut model: M, mut gpu: TrellisGpu, var x: Tensor, steps: Int, verbose: Bool = False
) raises -> Tensor:
    """FlowEulerGuidanceIntervalSampler: CFG 7.5 for t in [0.5, 0.95], plain Euler elsewhere.
    Uses fully device-resident `sample_trellis_flow_dev` (`velocity_dev` + `euler_cfg_step_dev`,
    zero per-step host round-trips, `#084`) whenever the GPU runtime is active."""
    if steps < 1:
        raise Error("Need at least one sampling step")
    if gpu.rt.has_gpu() and (x.shape == [8, 16, 16, 16] or (x.rank() == 2 and x.shape[1] == 8)):
        return sample_trellis_flow_dev(model, gpu, x^, steps, verbose)
    if x.ext != 0:
        x = Tensor.floats(x.shape.copy(), x.owned_floats())
    for i in range(steps):
        var t = trellis_time(i, steps)
        var dt = Float32(t - trellis_time(i + 1, steps))
        var mt = Float32(1000 * t)
        var v = model.velocity(gpu, x, mt, True)
        if t >= 0.5 and t <= 0.95:
            var neg = model.velocity(gpu, x, mt, False)
            for p in range(len(x.f)):
                x.f[p] -= dt * (Float32(8.5) * v.f[p] - Float32(7.5) * neg.f[p])
        else:
            for p in range(len(x.f)):
                x.f[p] -= dt * v.f[p]
        if verbose:
            print("  step", i + 1, "of", steps)
    return x^


# ---------------------------------------------------------------- noise


struct TorchCpuRandom(Movable):
    """`torch.manual_seed` / torch.randn on the CPU generator (MT19937, float32 Box-Muller)."""

    var state: List[UInt32]
    var index: Int

    def __init__(out self, seed: UInt32):
        self.state = List[UInt32](length=624, fill=0)
        self.state[0] = seed
        for i in range(1, 624):
            self.state[i] = UInt32(1812433253) * (self.state[i - 1] ^ (self.state[i - 1] >> 30)) + UInt32(i)
        self.index = 624

    def _next(mut self) -> UInt32:
        if self.index == 624:
            for i in range(624):
                var y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7FFFFFFF)
                self.state[i] = self.state[(i + 397) % 624] ^ (y >> 1) ^ ((UInt32(0) - (y & 1)) & 0x9908B0DF)
            self.index = 0
        var y = self.state[self.index]
        self.index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y

    def _uniform(mut self) -> Float32:
        return Float32(self._next() & 0xFFFFFF) / 16777216

    def randn(mut self, count: Int) raises -> List[Float32]:
        if count < 16:
            raise Error("TorchCpuRandom.randn needs at least 16 values")
        var data = List[Float32](capacity=count)
        for _ in range(count):
            data.append(self._uniform())
        for first in range(0, count - 15, 16):
            _fill16(data, first)
        if count % 16 != 0:
            var first = count - 16
            for j in range(16):
                data[first + j] = self._uniform()
            _fill16(data, first)
        return data^


def _fill16(mut data: List[Float32], first: Int):
    for j in range(8):
        var u1 = 1 - data[first + j]
        var u2 = data[first + 8 + j]
        var radius = sqrt(-2 * log(u1))
        var theta = Float32(6.283185307179586 * Float64(u2))
        data[first + j] = radius * cos(theta)
        data[first + 8 + j] = radius * sin(theta)
