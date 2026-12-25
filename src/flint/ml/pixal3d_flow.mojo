"""Pixal3D single-view structure, shape and texture flow transformers."""
from std.ffi import external_call
from std.math import cos, exp, sin, sqrt, tanh
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.gpu import FP
from flint.ml.ops import layer_norm, MAX_RANGE_ELEMS
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import DT_I32, Tensor
from flint.ml.trellis2_flow import StructureVelocityModel
from flint.ml.ultratex_gpu import (
    ACT_GELU,
    ACT_NONE,
    ResidentBlockSpec,
    ResidentRunStats,
    UltraTexGpu,
    run_blocks_resident_cpu,
)
from flint.ml.ultratex_gpu_attention import gpu_sparse_attention
from flint.ml.vision_ops import weighted_linear

comptime WIDTH = 1536
comptime HEADS = 12
comptime DIM = 128
comptime SITES = 4096


@always_inline
def _bf(x: Float32) -> Float32:
    return Float32(BFloat16(x))


def _silu(mut x: Tensor):
    for i in range(len(x.f)):
        x.f[i] /= 1 + exp(-x.f[i])


def _rope(coords: Tensor) -> Tensor:
    var angles = Tensor.zeros([coords.shape[0], DIM])
    for r in range(coords.shape[0]):
        for pair in range(DIM // 2):
            var axis = pair // 21
            var xyz = coords.i[r * 4 + 1 + min(axis, 2)]
            var theta = Float32(xyz) * exp(Float32(-9.210340372) * Float32(pair % 21) / 21)
            if axis == 3:
                theta = 0
            angles.f[r * DIM + pair * 2] = cos(theta)
            angles.f[r * DIM + pair * 2 + 1] = sin(theta)
    return angles^


def _normalize_heads(mut x: Tensor, part: Int, gamma: Tensor, rotations: Tensor):
    var stride = x.shape[1]
    for r in range(x.shape[0]):
        for h in range(HEADS):
            var start = r * stride + part * WIDTH + h * DIM
            var ss: Float32 = 0
            for j in range(DIM):
                ss += x.f[start + j] * x.f[start + j]
            var inv = sqrt(Float32(DIM)) / max(sqrt(ss), Float32(1e-12))
            for j in range(0, DIM, 2):
                var a = _bf(x.f[start + j] * inv * gamma.f[h * DIM + j])
                var b = _bf(x.f[start + j + 1] * inv * gamma.f[h * DIM + j + 1])
                if rotations.rank() != 0:
                    var c = rotations.f[r * DIM + j]
                    var s = rotations.f[r * DIM + j + 1]
                    x.f[start + j] = _bf(a * c - b * s)
                    x.f[start + j + 1] = _bf(a * s + b * c)
                else:
                    x.f[start + j] = a
                    x.f[start + j + 1] = b


def _global_attention(q: Tensor, kv: Tensor) -> Tensor:
    var output = Tensor.zeros(q.shape.copy())
    var count = kv.shape[0]
    var scores = List[Float32](length=count, fill=0)
    for r in range(q.shape[0]):
        for h in range(HEADS):
            var base = r * WIDTH + h * DIM
            var peak = -Float32.max
            for t in range(count):
                var dot: Float32 = 0
                for j in range(DIM):
                    dot += q.f[base + j] * kv.f[2 * t * WIDTH + h * DIM + j]
                scores[t] = dot / sqrt(Float32(DIM))
                peak = max(peak, scores[t])
            var total: Float32 = 0
            for t in range(count):
                scores[t] = exp(scores[t] - peak)
                total += scores[t]
            for j in range(DIM):
                var value: Float32 = 0
                for t in range(count):
                    value += (scores[t] / total) * kv.f[(2 * t + 1) * WIDTH + h * DIM + j]
                output.f[base + j] = _bf(value)
    return output^


def _norm_rows(x: Tensor, gain: Tensor, bias: Tensor, affine: Bool, eps: Float32) raises -> Tensor:
    if x.numel() <= MAX_RANGE_ELEMS:
        return layer_norm(x, gain, bias, affine, eps)
    var output = Tensor.zeros(x.shape.copy())
    var width = x.shape[1]
    var batch = MAX_RANGE_ELEMS // width
    for first in range(0, x.shape[0], batch):
        var n = min(batch, x.shape[0] - first)
        var view = Tensor.borrowed([n, width], x.fptr() + 4 * first * width)
        var chunk = layer_norm(view, gain, bias, affine, eps)
        for i in range(n * width):
            output.f[first * width + i] = chunk.f[i]
    _ = x.fptr()
    return output^


def _modulate(mut h: Tensor, mod: Tensor, offset: Int):
    for i in range(len(h.f)):
        var j = offset * WIDTH + i % WIDTH
        h.f[i] = _bf(_bf(_bf(h.f[i]) * _bf(1 + mod.f[j + WIDTH])) + mod.f[j])


def _gate(mut x: Tensor, h: Tensor, mod: Tensor, offset: Int):
    for i in range(len(x.f)):
        x.f[i] = _bf(x.f[i] + _bf(h.f[i] * mod.f[offset * WIDTH + i % WIDTH]))


def _pixal_ln_modulate_gpu_kernel(
    x: FP,
    mod: FP,
    dst: FP,
    width_i: Int32,
    mod_off_i: Int32,
):
    """Per-row LayerNorm (eps=1e-6) + adaLN shift/scale modulation in BF16 precision on MAX GPU."""
    comptime T = 128
    var sh = stack_allocation[T, Float32, address_space=AddressSpace.shared]()
    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var w = Int(width_i)
    var base = row * w
    var s = Float32(0.0)
    var i = tid
    while i < w:
        s += x.unsafe_offset(base + i).unsafe_load()
        i += T
    sh[unsafe_offset=tid] = s
    barrier()
    var stride = T // 2
    while stride > 0:
        if tid < stride:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + stride]
        barrier()
        stride //= 2
    var mean = sh[unsafe_offset=0] / Float32(w)
    barrier()
    var vsum = Float32(0.0)
    i = tid
    while i < w:
        var d = x.unsafe_offset(base + i).unsafe_load() - mean
        vsum += d * d
        i += T
    sh[unsafe_offset=tid] = vsum
    barrier()
    stride = T // 2
    while stride > 0:
        if tid < stride:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + stride]
        barrier()
        stride //= 2
    var inv = Float32(1.0) / sqrt(sh[unsafe_offset=0] / Float32(w) + Float32(1.0e-6))
    var m_base = Int(mod_off_i) * w
    i = tid
    while i < w:
        var nrm = Float32(BFloat16((x.unsafe_offset(base + i).unsafe_load() - mean) * inv))
        var sc = Float32(BFloat16(Float32(1.0) + mod.unsafe_offset(m_base + w + i).unsafe_load()))
        var shf = mod.unsafe_offset(m_base + i).unsafe_load()
        dst.unsafe_offset(base + i).unsafe_store(Float32(BFloat16(Float32(BFloat16(nrm * sc)) + shf)))
        i += T


def _pixal_ln_affine_gpu_kernel(x: FP, gamma: FP, beta: FP, dst: FP, width_i: Int32):
    """Per-row affine LayerNorm (`norm2`, eps=1e-6) on MAX GPU."""
    comptime T = 128
    var sh = stack_allocation[T, Float32, address_space=AddressSpace.shared]()
    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var w = Int(width_i)
    var base = row * w
    var s = Float32(0.0)
    var i = tid
    while i < w:
        s += x.unsafe_offset(base + i).unsafe_load()
        i += T
    sh[unsafe_offset=tid] = s
    barrier()
    var stride = T // 2
    while stride > 0:
        if tid < stride:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + stride]
        barrier()
        stride //= 2
    var mean = sh[unsafe_offset=0] / Float32(w)
    barrier()
    var vsum = Float32(0.0)
    i = tid
    while i < w:
        var d = x.unsafe_offset(base + i).unsafe_load() - mean
        vsum += d * d
        i += T
    sh[unsafe_offset=tid] = vsum
    barrier()
    stride = T // 2
    while stride > 0:
        if tid < stride:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + stride]
        barrier()
        stride //= 2
    var inv = Float32(1.0) / sqrt(sh[unsafe_offset=0] / Float32(w) + Float32(1.0e-6))
    i = tid
    while i < w:
        var y = (x.unsafe_offset(base + i).unsafe_load() - mean) * inv * gamma.unsafe_offset(i).unsafe_load() + beta.unsafe_offset(i).unsafe_load()
        dst.unsafe_offset(base + i).unsafe_store(y)
        i += T


def _pixal_qk_rope_gpu_kernel(
    x: FP,
    gamma: FP,
    angles: FP,
    rows_i: Int32,
    stride_i: Int32,
    part_i: Int32,
    has_rope: Int32,
):
    """Per-(row, head) RMS QK-norm + optional 3D RoPE rotation in BF16 precision on MAX GPU."""
    var idx = Int(global_idx.x)
    var rows = Int(rows_i)
    if idx >= rows * HEADS:
        return
    var r = idx // HEADS
    var h = idx % HEADS
    var start = r * Int(stride_i) + Int(part_i) * WIDTH + h * DIM
    var ss = Float32(0.0)
    for j in range(DIM):
        var v = x.unsafe_offset(start + j).unsafe_load()
        ss += v * v
    var inv = sqrt(Float32(DIM)) / max(sqrt(ss), Float32(1.0e-12))
    for j in range(0, DIM, 2):
        var a = Float32(BFloat16(x.unsafe_offset(start + j).unsafe_load() * inv * gamma.unsafe_offset(h * DIM + j).unsafe_load()))
        var b = Float32(BFloat16(x.unsafe_offset(start + j + 1).unsafe_load() * inv * gamma.unsafe_offset(h * DIM + j + 1).unsafe_load()))
        if has_rope != 0:
            var c = angles.unsafe_offset(r * DIM + j).unsafe_load()
            var s = angles.unsafe_offset(r * DIM + j + 1).unsafe_load()
            x.unsafe_offset(start + j).unsafe_store(Float32(BFloat16(a * c - b * s)))
            x.unsafe_offset(start + j + 1).unsafe_store(Float32(BFloat16(a * s + b * c)))
        else:
            x.unsafe_offset(start + j).unsafe_store(a)
            x.unsafe_offset(start + j + 1).unsafe_store(b)


def _pixal_cross_attn_gpu_kernel(
    q: FP,
    kv: FP,
    dst: FP,
    q_rows_i: Int32,
    kv_rows_i: Int32,
):
    """Multi-head global cross-attention `softmax(Q K^T / sqrt(DIM)) V` on MAX GPU."""
    var idx = Int(global_idx.x)
    var q_rows = Int(q_rows_i)
    if idx >= q_rows * HEADS:
        return
    var r = idx // HEADS
    var h = idx % HEADS
    var kv_rows = Int(kv_rows_i)
    var base = r * WIDTH + h * DIM
    var inv_sqrt = Float32(1.0) / sqrt(Float32(DIM))
    var peak = Float32(-3.4e38)
    for t in range(kv_rows):
        var dot = Float32(0.0)
        var kb = 2 * t * WIDTH + h * DIM
        for j in range(DIM):
            dot += q.unsafe_offset(base + j).unsafe_load() * kv.unsafe_offset(kb + j).unsafe_load()
        var sc = dot * inv_sqrt
        if sc > peak:
            peak = sc
    var total = Float32(0.0)
    for t in range(kv_rows):
        var dot = Float32(0.0)
        var kb = 2 * t * WIDTH + h * DIM
        for j in range(DIM):
            dot += q.unsafe_offset(base + j).unsafe_load() * kv.unsafe_offset(kb + j).unsafe_load()
        total += exp(dot * inv_sqrt - peak)
    var inv_tot = Float32(1.0) / max(total, Float32(1.0e-12))
    for j in range(DIM):
        var acc = Float32(0.0)
        for t in range(kv_rows):
            var dot = Float32(0.0)
            var kb = 2 * t * WIDTH + h * DIM
            for dj in range(DIM):
                dot += q.unsafe_offset(base + dj).unsafe_load() * kv.unsafe_offset(kb + dj).unsafe_load()
            var w = exp(dot * inv_sqrt - peak) * inv_tot
            acc += w * kv.unsafe_offset((2 * t + 1) * WIDTH + h * DIM + j).unsafe_load()
        dst.unsafe_offset(base + j).unsafe_store(Float32(BFloat16(acc)))


def _gpu_ln_modulate(ctx: DeviceContext[], x: Tensor, mod: Tensor, mod_off: Int) raises -> Tensor:
    var rows = x.shape[0]
    var w = x.shape[1]
    var n = rows * w
    var out = Tensor.zeros(x.shape.copy())
    var d_x = ctx.enqueue_create_buffer[DType.float32](n)
    var d_m = ctx.enqueue_create_buffer[DType.float32](len(mod.f))
    var d_o = ctx.enqueue_create_buffer[DType.float32](n)
    with d_x.map_to_host() as hx:
        _ = external_call["memcpy", Int](Int(hx.unsafe_ptr()), x.fptr(), n * 4)
    with d_m.map_to_host() as hm:
        _ = external_call["memcpy", Int](Int(hm.unsafe_ptr()), mod.fptr(), len(mod.f) * 4)
    ctx.enqueue_function[_pixal_ln_modulate_gpu_kernel](
        FP(unsafe_from_address=Int(d_x.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_m.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_o.unsafe_ptr())),
        Int32(w),
        Int32(mod_off),
        grid_dim=rows,
        block_dim=128,
    )
    with d_o.map_to_host() as ho:
        _ = external_call["memcpy", Int](out.fptr(), Int(ho.unsafe_ptr()), n * 4)
    return out^


def _gpu_ln_affine(ctx: DeviceContext[], x: Tensor, gamma: Tensor, beta: Tensor) raises -> Tensor:
    var rows = x.shape[0]
    var w = x.shape[1]
    var n = rows * w
    var out = Tensor.zeros(x.shape.copy())
    var d_x = ctx.enqueue_create_buffer[DType.float32](n)
    var d_g = ctx.enqueue_create_buffer[DType.float32](w)
    var d_b = ctx.enqueue_create_buffer[DType.float32](w)
    var d_o = ctx.enqueue_create_buffer[DType.float32](n)
    with d_x.map_to_host() as hx:
        _ = external_call["memcpy", Int](Int(hx.unsafe_ptr()), x.fptr(), n * 4)
    with d_g.map_to_host() as hg:
        _ = external_call["memcpy", Int](Int(hg.unsafe_ptr()), gamma.fptr(), w * 4)
    with d_b.map_to_host() as hb:
        _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), beta.fptr(), w * 4)
    ctx.enqueue_function[_pixal_ln_affine_gpu_kernel](
        FP(unsafe_from_address=Int(d_x.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_g.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_b.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_o.unsafe_ptr())),
        Int32(w),
        grid_dim=rows,
        block_dim=128,
    )
    with d_o.map_to_host() as ho:
        _ = external_call["memcpy", Int](out.fptr(), Int(ho.unsafe_ptr()), n * 4)
    return out^


def _gpu_normalize_heads(ctx: DeviceContext[], mut x: Tensor, part: Int, gamma: Tensor, rotations: Tensor) raises:
    var rows = x.shape[0]
    var stride = x.shape[1]
    var n = rows * stride
    var has_rope = 1 if rotations.rank() != 0 else 0
    var d_x = ctx.enqueue_create_buffer[DType.float32](n)
    var d_g = ctx.enqueue_create_buffer[DType.float32](HEADS * DIM)
    var d_a = ctx.enqueue_create_buffer[DType.float32](max(1, rows * DIM) if has_rope != 0 else 1)
    with d_x.map_to_host() as hx:
        _ = external_call["memcpy", Int](Int(hx.unsafe_ptr()), x.fptr(), n * 4)
    with d_g.map_to_host() as hg:
        _ = external_call["memcpy", Int](Int(hg.unsafe_ptr()), gamma.fptr(), HEADS * DIM * 4)
    if has_rope != 0:
        with d_a.map_to_host() as ha:
            _ = external_call["memcpy", Int](Int(ha.unsafe_ptr()), rotations.fptr(), rows * DIM * 4)
    var work = rows * HEADS
    ctx.enqueue_function[_pixal_qk_rope_gpu_kernel](
        FP(unsafe_from_address=Int(d_x.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_g.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_a.unsafe_ptr())),
        Int32(rows),
        Int32(stride),
        Int32(part),
        Int32(has_rope),
        grid_dim=(work + 127) // 128,
        block_dim=128,
    )
    with d_x.map_to_host() as hx:
        _ = external_call["memcpy", Int](x.fptr(), Int(hx.unsafe_ptr()), n * 4)


def _gpu_global_attention(ctx: DeviceContext[], q: Tensor, kv: Tensor) raises -> Tensor:
    var q_rows = q.shape[0]
    var kv_rows = kv.shape[0]
    var out = Tensor.zeros(q.shape.copy())
    var d_q = ctx.enqueue_create_buffer[DType.float32](q_rows * WIDTH)
    var d_kv = ctx.enqueue_create_buffer[DType.float32](kv_rows * 2 * WIDTH)
    var d_o = ctx.enqueue_create_buffer[DType.float32](q_rows * WIDTH)
    with d_q.map_to_host() as hq:
        _ = external_call["memcpy", Int](Int(hq.unsafe_ptr()), q.fptr(), q_rows * WIDTH * 4)
    with d_kv.map_to_host() as hkv:
        _ = external_call["memcpy", Int](Int(hkv.unsafe_ptr()), kv.fptr(), kv_rows * 2 * WIDTH * 4)
    var work = q_rows * HEADS
    ctx.enqueue_function[_pixal_cross_attn_gpu_kernel](
        FP(unsafe_from_address=Int(d_q.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_kv.unsafe_ptr())),
        FP(unsafe_from_address=Int(d_o.unsafe_ptr())),
        Int32(q_rows),
        Int32(kv_rows),
        grid_dim=(work + 127) // 128,
        block_dim=128,
    )
    with d_o.map_to_host() as ho:
        _ = external_call["memcpy", Int](out.fptr(), Int(ho.unsafe_ptr()), q_rows * WIDTH * 4)
    return out^


def _linear(
    mut gpu: UltraTexGpu, weights: SafeTensorWeights, x: Tensor, key: String, cols: Int
) raises -> Tensor:
    var h = gpu.linear(weights, x, key, cols)
    var bias = weights.tensor(key + ".bias", [cols])
    for i in range(len(h.f)):
        h.f[i] = _bf(h.f[i] + _bf(bias.f[i % cols]))
    return h^


struct PixalFlow(Movable, StructureVelocityModel):
    var weights: SafeTensorWeights
    var pool: JobPool
    var gpu: UltraTexGpu
    var globals: Tensor
    var projected: Tensor
    var negative: Tensor
    var ones: Tensor
    var angles: Tensor
    var negative_projected: Tensor
    var shape_latent: Tensor

    def __init__(
        out self,
        path: String,
        var globals: Tensor,
        var projected: Tensor,
        coords: Tensor = Tensor(),
        var shape_latent: Tensor = Tensor(),
    ) raises:
        var structure = coords.rank() == 0
        var sites = SITES if structure else (coords.shape[0] if coords.rank() == 2 else 0)
        var channels = 1024 if structure else 2048
        if (
            globals.shape != [5, 1024]
            or projected.shape != [sites, channels]
            or sites < 1
            or not globals.is_float()
            or not projected.is_float()
            or not globals.has_valid_storage()
            or not projected.has_valid_storage()
        ):
            raise Error("Invalid Pixal3D global or projected conditioning")
        if shape_latent.rank() != 0 and (
            structure
            or shape_latent.shape != [sites, 32]
            or not shape_latent.is_float()
            or not shape_latent.has_valid_storage()
        ):
            raise Error("Expected normalized [N,32] shape latent for Pixal3D texture flow")
        self.shape_latent = shape_latent^
        self.negative_projected = Tensor.zeros([1, channels])
        if structure:
            var dense = List[Int](capacity=4 * SITES)
            for r in range(SITES):
                dense.extend([0, r // 256, r // 16 % 16, r % 16])
            self.angles = _rope(Tensor.ints(DT_I32, [SITES, 4], dense^))
        else:
            if coords.dtype != DT_I32 or coords.shape != [sites, 4] or not coords.has_valid_storage():
                raise Error("Expected integer batch/XYZ coordinates for Pixal3D")
            for i in range(sites):
                if (
                    coords.i[i * 4] != 0
                    or min(coords.i[i * 4 + 1], min(coords.i[i * 4 + 2], coords.i[i * 4 + 3])) < 0
                ):
                    raise Error("Invalid sparse coordinates for Pixal3D")
            self.angles = _rope(coords)
        if globals.ext != 0:
            globals = Tensor.floats(globals.shape.copy(), globals.owned_floats())
        if projected.ext != 0:
            projected = Tensor.floats(projected.shape.copy(), projected.owned_floats())
        self.globals = globals^
        self.projected = projected^
        self.weights = SafeTensorWeights(path, 6 << 30, private_mapping=True)
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())
        self.gpu = UltraTexGpu()
        self.negative = Tensor.zeros([1, 1024])
        self.ones = Tensor.floats([WIDTH], List[Float32](length=WIDTH, fill=1))

    def _block(mut self, mut x: Tensor, timestep: Tensor, block: Int, conditional: Bool) raises:
        var key = "blocks." + String(block) + "."
        var mod = self.weights.tensor(key + "modulation", [6 * WIDTH])
        for i in range(len(mod.f)):
            mod.f[i] = _bf(mod.f[i] + timestep.f[i])
        var h = _gpu_ln_modulate(self.gpu.ctx, x, mod, 0)
        var att = key + "self_attn."
        var qkv = _linear(self.gpu, self.weights, h, att + "to_qkv", 3 * WIDTH)
        _gpu_normalize_heads(self.gpu.ctx, qkv, 0, self.weights.tensor(att + "q_rms_norm.gamma", [HEADS, DIM]), self.angles)
        _gpu_normalize_heads(self.gpu.ctx, qkv, 1, self.weights.tensor(att + "k_rms_norm.gamma", [HEADS, DIM]), self.angles)
        # Keep all 64-key blocks for exact dense attention connectivity.
        h = gpu_sparse_attention(self.gpu.ctx, qkv, HEADS, (x.shape[0] + 63) // 64)
        h = _linear(self.gpu, self.weights, h, att + "to_out", WIDTH)
        _gate(x, h, mod, 2)
        h = _gpu_ln_affine(
            self.gpu.ctx,
            x,
            self.weights.tensor(key + "norm2.weight", [WIDTH]),
            self.weights.tensor(key + "norm2.bias", [WIDTH]),
        )
        att = key + "cross_attn.cross_attn_block."
        var q = _linear(self.gpu, self.weights, h, att + "to_q", WIDTH)
        var kv = _linear(
            self.gpu, self.weights, self.globals if conditional else self.negative, att + "to_kv", 2 * WIDTH
        )
        _gpu_normalize_heads(self.gpu.ctx, q, 0, self.weights.tensor(att + "q_rms_norm.gamma", [HEADS, DIM]), Tensor())
        _gpu_normalize_heads(self.gpu.ctx, kv, 0, self.weights.tensor(att + "k_rms_norm.gamma", [HEADS, DIM]), Tensor())
        h = _linear(self.gpu, self.weights, _gpu_global_attention(self.gpu.ctx, q, kv), att + "to_out", WIDTH)
        var proj = _linear(
            self.gpu,
            self.weights,
            self.projected if conditional else self.negative_projected,
            key + "cross_attn.proj_linear",
            WIDTH,
        )
        for i in range(len(x.f)):
            x.f[i] = _bf(x.f[i] + _bf(h.f[i] + proj.f[i if conditional else i % WIDTH]))
        h = _gpu_ln_modulate(self.gpu.ctx, x, mod, 3)
        # Execute MLP FC1 -> GELU -> FC2 strictly GPU-resident via `UltraTexGpu.run_blocks_resident`
        var mlp_specs = List[ResidentBlockSpec](capacity=2)
        mlp_specs.append(ResidentBlockSpec(key + "mlp.mlp.0", 8192, ACT_GELU, False))
        mlp_specs.append(ResidentBlockSpec(key + "mlp.mlp.2", WIDTH, ACT_NONE, False))
        var mlp_res = self.gpu.run_blocks_resident(self.weights, h, mlp_specs)
        h = mlp_res[0].copy()
        _gate(x, h, mod, 5)

    def _predict_rows(
        mut self, rows: Tensor, model_time: Float32, conditional: Bool, outputs: Int
    ) raises -> Tensor:
        var te = Tensor.zeros([1, 256])
        for j in range(128):
            var theta = model_time * exp(Float32(-9.210340372) * Float32(j) / 128)
            te.f[j] = cos(theta)
            te.f[j + 128] = sin(theta)
        te = weighted_linear(self.weights, self.pool, te, "t_embedder.mlp.0", WIDTH)
        _silu(te)
        te = weighted_linear(self.weights, self.pool, te, "t_embedder.mlp.2", WIDTH)
        _silu(te)
        te = weighted_linear(self.weights, self.pool, te, "adaLN_modulation.1", 6 * WIDTH)
        for i in range(len(te.f)):
            te.f[i] = _bf(te.f[i])
        var x = weighted_linear(self.weights, self.pool, rows, "input_layer", WIDTH)
        for i in range(len(x.f)):
            x.f[i] = _bf(x.f[i])
        for block in range(30):
            self._block(x, te, block, conditional)
        x = _norm_rows(x, self.ones, Tensor(), False, 1e-5)
        return weighted_linear(self.weights, self.pool, x, "out_layer", outputs)

    def predict(mut self, latent: Tensor, model_time: Float32, conditional: Bool) raises -> Tensor:
        if not latent.is_float() or not latent.has_valid_storage():
            raise Error("Expected float32 Pixal3D latent")
        if self.projected.shape[1] == 2048:
            var sites = self.angles.shape[0]
            if latent.shape != [sites, 32]:
                raise Error("Expected [N,32] Pixal3D sparse latent")
            if self.shape_latent.rank() == 0:
                return self._predict_rows(latent, model_time, conditional, 32)
            var combined = Tensor.zeros([sites, 64])
            for r in range(sites):
                for c in range(32):
                    combined.f[r * 64 + c] = latent.fget(r * 32 + c)
                    combined.f[r * 64 + 32 + c] = self.shape_latent.fget(r * 32 + c)
            return self._predict_rows(combined, model_time, conditional, 32)
        if latent.shape != [8, 16, 16, 16]:
            raise Error("Expected an 8-channel structure latent on a 16-cubed grid")
        var rows = Tensor.zeros([SITES, 8])
        for r in range(SITES):
            for ch in range(8):
                rows.f[r * 8 + ch] = latent.fget(ch * SITES + r)
        rows = self._predict_rows(rows, model_time, conditional, 8)
        var velocity = Tensor.zeros(latent.shape.copy())
        for ch in range(8):
            for r in range(SITES):
                velocity.f[ch * SITES + r] = rows.f[r * 8 + ch]
        return velocity^

    def run_blocks_resident(
        mut self,
        x: Tensor,
        start_block: Int,
        num_blocks: Int,
        hidden_dim: Int = 8192,
    ) raises -> Tuple[Tensor, ResidentRunStats]:
        """Run a contiguous range of PixalFlow MLP blocks strictly GPU-resident without per-block host syncs."""
        var specs = List[ResidentBlockSpec](capacity=num_blocks * 2)
        for b in range(start_block, start_block + num_blocks):
            var key = "blocks." + String(b) + "."
            specs.append(ResidentBlockSpec(key + "mlp.mlp.0", hidden_dim, ACT_GELU, False))
            specs.append(ResidentBlockSpec(key + "mlp.mlp.2", WIDTH, ACT_NONE, False))
        return self.gpu.run_blocks_resident(self.weights, x, specs)


def pixal_run_blocks_resident(
    weights: SafeTensorWeights,
    x: Tensor,
    specs: List[ResidentBlockSpec],
    use_gpu: Bool = True,
) raises -> Tuple[Tensor, ResidentRunStats]:
    """Batched resident block runner for Pixal3D/UltraTex checkpoints (GPU with automatic CPU fallback)."""
    if use_gpu:
        try:
            var gpu = UltraTexGpu()
            return gpu.run_blocks_resident(weights, x, specs)
        except:
            pass
    return run_blocks_resident_cpu(weights, x, specs)
