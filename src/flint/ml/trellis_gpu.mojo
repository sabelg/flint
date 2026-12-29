"""GPU building blocks for the TRELLIS Text XL port.

Resident weights use checkpoint layout [out, taps, in]. Dense projections stage
64 x 64 tiles in workgroup memory. Sparse convolutions use a packed neighbor
table. Both accumulate FP16 inputs in FP32. Activations stay on the device
as FP32 Rows holding FP16-rounded values.
"""
from std.ffi import external_call
from std.math import exp, sqrt, tanh
from std.memory import stack_allocation
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from flint.platform.max_context import open_max_context
from max.gpu.memory import AddressSpace
from flint.ml.attention_tile import attention_tile
from flint.ml.gen3d_gpu import (
    Gen3dGpuRuntime,
    _g3d_bias_half_kernel,
    _g3d_dense_mma_f16_kernel,
    _g3d_segment_attention_kernel,
    _g3d_to_half_kernel,
    _G3D_BM,
    _G3D_BN,
    _G3D_SEG_ROWS,
)
from flint.ml.gen3d_gpu_runtime import (
    _g3d_euler_cfg_f32_kernel,
    _g3d_gather_rows_kernel,
    _g3d_mean_children_kernel,
    _g3d_rms_heads_gamma_kernel,
)
from flint.ml.pixal3d_decoder import _sparse_product
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime HP = Pointer[Float16, MutAnyOrigin]
comptime _EW: Int = 256
comptime _LN: Int = 256

comptime ACT_NONE: Int = 0
comptime ACT_SILU: Int = 1
comptime ACT_GELU: Int = 2


@always_inline
def half(x: Float32) -> Float32:
    return Float32(Float16(x))


@always_inline
def _fp(address: Int) -> FP:
    return FP(unsafe_from_address=address)


@always_inline
def _act(v: Float32, act: Int32) -> Float32:
    if act == 1:
        return half(v / (1 + exp(-v)))
    if act == 2:
        return half(v * 0.5 * (1 + tanh(Float32(0.7978845608) * (v + Float32(0.044715) * v * v * v))))
    return v


# ---------------------------------------------------------------- kernels


def _unary(x: FP, n: Int32, act: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        x.unsafe_store(i, _act(x.unsafe_load(i), act))


def _gate(x: FP, h: FP, mod: FP, n: Int32, cols: Int32, gate: Int32):
    """x = half(x + half(h * mod[gate]))  (gate < 0: x = half(x + h))."""
    var i = Int(global_idx.x)
    if i < Int(n):
        var v = h.unsafe_load(i)
        if gate >= 0:
            v = half(v * mod.unsafe_load(Int(gate) * Int(cols) + i % Int(cols)))
        x.unsafe_store(i, half(x.unsafe_load(i) + v))


def _norm(
    x: FP, o: FP, g: FP, b: FP, cols: Int32, eps: Float32, affine: Int32,
    mod: FP, shift: Int32, scale: Int32, act: Int32,
):
    """Row LayerNorm (float32 statistics, fp16 output), optional affine, optional
    `h * (1 + mod[scale]) + mod[shift]` modulation, then an optional activation."""
    var sh = stack_allocation[_LN, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var nn = Int(cols)
    var base = Int(block_idx.x) * nn
    var s: Float32 = 0
    var i = t
    while i < nn:
        s += x.unsafe_load(base + i)
        i += _LN
    sh[unsafe_offset=t] = s
    barrier()
    var w = _LN // 2
    while w > 0:
        if t < w:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + w]
        barrier()
        w //= 2
    var mean = sh[unsafe_offset=0] / Float32(nn)
    barrier()
    var q: Float32 = 0
    i = t
    while i < nn:
        var d = x.unsafe_load(base + i) - mean
        q += d * d
        i += _LN
    sh[unsafe_offset=t] = q
    barrier()
    w = _LN // 2
    while w > 0:
        if t < w:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + w]
        barrier()
        w //= 2
    var inv = 1.0 / sqrt(sh[unsafe_offset=0] / Float32(nn) + eps)
    i = t
    while i < nn:
        var y = (x.unsafe_load(base + i) - mean) * inv
        if affine != 0:
            y = y * g.unsafe_load(i) + b.unsafe_load(i)
        y = half(y)
        if shift >= 0:
            var sc = half(1 + mod.unsafe_load(Int(scale) * nn + i))
            y = half(half(y * sc) + mod.unsafe_load(Int(shift) * nn + i))
        o.unsafe_store(base + i, _act(y, act))
        i += _LN


# `_rms_heads`, `_gather`, and `_mean_children` consolidated onto `Gen3dGpuRuntime` (`#084`).

comptime _GN_CHUNKS: Int = 256


def _group_partials(x: FP, part: FP, rows: Int32, cols: Int32, groups: Int32):
    """Block (group, chunk): float32 sum and sum of squares of one group over a row chunk."""
    var sh = stack_allocation[2 * _LN, Float32, address_space=AddressSpace.shared]()
    var t = Int(thread_idx.x)
    var g = Int(block_idx.x) // _GN_CHUNKS
    var chunk = Int(block_idx.x) % _GN_CHUNKS
    var cpg = Int(cols) // Int(groups)
    var per = (Int(rows) + _GN_CHUNKS - 1) // _GN_CHUNKS
    var r0 = chunk * per
    var r1 = min(Int(rows), r0 + per)
    var count = max(0, r1 - r0) * cpg
    var s: Float32 = 0
    var q: Float32 = 0
    var origin = x.unsafe_load(g * cpg) if count > 0 else Float32(0)
    var e = t
    while e < count:
        var v = x.unsafe_load((r0 + e // cpg) * Int(cols) + g * cpg + e % cpg) - origin
        s += v
        q += v * v
        e += _LN
    sh[unsafe_offset=t] = s
    sh[unsafe_offset=_LN + t] = q
    barrier()
    var w = _LN // 2
    while w > 0:
        if t < w:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + w]
            sh[unsafe_offset=_LN + t] = sh[unsafe_offset=_LN + t] + sh[unsafe_offset=_LN + t + w]
        barrier()
        w //= 2
    if t == 0:
        part.unsafe_store(2 * Int(block_idx.x), sh[unsafe_offset=0])
        part.unsafe_store(2 * Int(block_idx.x) + 1, sh[unsafe_offset=_LN])


def _group_stats(x: FP, part: FP, stats: FP, rows: Int32, cols: Int32, groups: Int32, eps: Float32):
    """One thread per group: mean and 1/std from the chunk partials, combined in float32."""
    var g = Int(global_idx.x)
    if g >= Int(groups):
        return
    var s: Float32 = 0
    var q: Float32 = 0
    for c in range(_GN_CHUNKS):
        s += Float32(part.unsafe_load(2 * (g * _GN_CHUNKS + c)))
        q += Float32(part.unsafe_load(2 * (g * _GN_CHUNKS + c) + 1))
    var n = Float32(Int(rows) * (Int(cols) // Int(groups)))
    var mean = s / n
    var var_ = max(q / n - mean * mean, 0)
    stats.unsafe_store(2 * g, mean + x.unsafe_load(g * (Int(cols) // Int(groups))))
    stats.unsafe_store(2 * g + 1, Float32(1 / (var_ + Float32(eps)) ** 0.5))


def _group_apply(x: FP, o: FP, stats: FP, gain: FP, bias: FP, n: Int32, cols: Int32, groups: Int32, act: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        var c = i % Int(cols)
        var g = c // (Int(cols) // Int(groups))
        var y = (x.unsafe_load(i) - stats.unsafe_load(2 * g)) * stats.unsafe_load(2 * g + 1)
        o.unsafe_store(i, _act(half(y * gain.unsafe_load(c) + bias.unsafe_load(c)), act))


# ---------------------------------------------------------------- host side


struct Rows(Movable):
    """A [rows, cols] float32 matrix in device memory."""

    var data: DeviceBuffer[DType.float32]
    var rows: Int
    var cols: Int

    def __init__(out self, var data: DeviceBuffer[DType.float32], rows: Int, cols: Int):
        self.data = data^
        self.rows = rows
        self.cols = cols

    def address(self) -> Int:
        return Int(self.data.unsafe_ptr())

    def count(self) -> Int:
        return self.rows * self.cols


struct TrellisGpu(Movable):
    """Resident fp16 weights, float32 vectors and index tables on one MAX device,
    sharing `Gen3dGpuRuntime` and consolidated `flint.ml.gen3d_gpu` kernels."""

    var ctx: DeviceContext[]
    var rt: Gen3dGpuRuntime
    var names: Dict[String, Int]
    var kernels: List[DeviceBuffer[DType.float16]]
    var kernel_bias: List[Int]
    var vectors: List[DeviceBuffer[DType.float32]]
    var vector_names: Dict[String, Int]
    var tables: List[DeviceBuffer[DType.int32]]
    var dummy: DeviceBuffer[DType.int32]
    var scratch: DeviceBuffer[DType.float16]
    var scratch_size: Int
    var keep: List[DeviceBuffer[DType.float32]]
    var tensor_core_attention: Bool  # opt into streamed attention for 80-channel heads
    var tiled_products: Bool  # use workgroup tiles for dense products

    def __init__(out self) raises:
        self.ctx = open_max_context()
        self.rt = Gen3dGpuRuntime.from_context(self.ctx, use_tensor_cores=True)
        self.names = Dict[String, Int]()
        self.kernels = List[DeviceBuffer[DType.float16]]()
        self.kernel_bias = List[Int]()
        self.vectors = List[DeviceBuffer[DType.float32]]()
        self.vector_names = Dict[String, Int]()
        self.tables = List[DeviceBuffer[DType.int32]]()
        self.dummy = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.scratch = self.ctx.enqueue_create_buffer[DType.float16](1)
        self.scratch_size = 1
        self.keep = List[DeviceBuffer[DType.float32]]()
        # Keep the default reduction order for reproducible seeded samples.
        self.tensor_core_attention = False
        self.tiled_products = True

    def clear(mut self) raises:
        """Drop every resident weight, vector and table. Weights are cached by checkpoint key,
        and the TRELLIS models share key names, so clear between models."""
        self.ctx.synchronize()
        self.names = Dict[String, Int]()
        self.kernels = List[DeviceBuffer[DType.float16]]()
        self.kernel_bias = List[Int]()
        self.vectors = List[DeviceBuffer[DType.float32]]()
        self.vector_names = Dict[String, Int]()
        self.tables = List[DeviceBuffer[DType.int32]]()
        self.keep = List[DeviceBuffer[DType.float32]]()
        self.scratch = self.ctx.enqueue_create_buffer[DType.float16](1)
        self.scratch_size = 1

    def flush(mut self) raises:
        """Wait for queued kernels, then release the buffers `empty` handed out since the last flush.
        A `Rows` dying early never frees memory a queued kernel still reads."""
        self.ctx.synchronize()
        self.keep = List[DeviceBuffer[DType.float32]]()

    # -------------------------------------------------- transfers

    def empty(mut self, rows: Int, cols: Int) raises -> Rows:
        var buffer = self.ctx.enqueue_create_buffer[DType.float32](max(1, rows * cols))
        self.keep.append(buffer)
        return Rows(buffer^, rows, cols)

    def upload(mut self, x: Tensor) raises -> Rows:
        var rows = x.shape[0]
        var cols = x.numel() // max(1, rows)
        var out = self.empty(rows, cols)
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](max(1, x.numel()))
        _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), x.fptr(), 4 * x.numel())
        self.ctx.enqueue_copy(out.data, host)
        self.ctx.synchronize()
        _ = x.fptr()
        return out^

    def download(mut self, x: Rows) raises -> Tensor:
        var out = Tensor.zeros([x.rows, x.cols])
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](max(1, x.count()))
        self.ctx.enqueue_copy(host, x.data)
        self.ctx.synchronize()
        _ = external_call["memcpy", Int](out.fptr(), Int(host.unsafe_ptr()), 4 * x.count())
        return out^

    def table(mut self, values: List[Int32]) raises -> Int:
        """Upload an int32 table (neighbours, segments, gather indices) and return its handle."""
        var n = max(1, len(values))
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.int32](n)
        if len(values):
            _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), Int(values.unsafe_ptr()), 4 * len(values))
        var buffer = self.ctx.enqueue_create_buffer[DType.int32](n)
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        self.tables.append(buffer^)
        return len(self.tables) - 1

    def release_tables(mut self, mark: Int) raises:
        """Free the tables made after the first `mark` (their handles become invalid)."""
        self.ctx.synchronize()
        while len(self.tables) > mark:
            _ = self.tables.pop()

    def _tp(self, handle: Int) -> IP:
        return IP(unsafe_from_address=Int(self.tables[handle].unsafe_ptr()))

    def vector(mut self, weights: SafeTensorWeights, key: String, shape: List[Int]) raises -> Int:
        """A float32 checkpoint tensor resident on the device."""
        var id = self.vector_names.get(key, -1)
        if id >= 0:
            return id
        var t = weights.tensor(key, shape.copy())
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](t.numel())
        _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), t.fptr(), 4 * t.numel())
        _ = t.fptr()  # ASAP destruction would free `t` before memcpy reads it
        var buffer = self.ctx.enqueue_create_buffer[DType.float32](t.numel())
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        id = len(self.vectors)
        self.vectors.append(buffer^)
        self.vector_names[key] = id
        return id

    def vector_from(mut self, t: Tensor) raises -> Int:
        """A float32 host tensor made resident as a vector."""
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](max(1, t.numel()))
        _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), t.fptr(), 4 * t.numel())
        var buffer = self.ctx.enqueue_create_buffer[DType.float32](max(1, t.numel()))
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        self.vectors.append(buffer^)
        return len(self.vectors) - 1

    def _vp(self, id: Int) -> FP:
        return _fp(Int(self.vectors[id].unsafe_ptr()))

    # -------------------------------------------------- products

    def _kernel(
        mut self, weights: SafeTensorWeights, key: String, co: Int, taps: Int, ci: Int, pointwise: Bool
    ) raises -> Int:
        var id = self.names.get(key, -1)
        if id >= 0:
            return id
        var shape: List[Int] = [co, ci]
        if taps == 27:
            shape = [co, 3, 3, 3, ci]
        elif pointwise:
            shape = [co, 1, 1, 1, ci]
        var offset, dtype = weights.storage(key + ".weight", shape)
        var n = co * taps * ci
        self.ctx.synchronize()
        var host = self.ctx.enqueue_create_host_buffer[DType.float16](n)
        if dtype == "F16":
            _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), weights.address() + offset, 2 * n)
        else:
            var w = weights.tensor(key + ".weight", shape^)
            for i in range(n):
                host[i] = Float16(w.f[i])
        var buffer = self.ctx.enqueue_create_buffer[DType.float16](n)
        self.ctx.enqueue_copy(buffer, host)
        self.ctx.synchronize()
        var bias = weights.tensor(key + ".bias", [co])
        for i in range(co):
            bias.f[i] = half(bias.f[i])
        var hb = self.ctx.enqueue_create_host_buffer[DType.float32](co)
        _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), bias.fptr(), 4 * co)
        _ = bias.fptr()  # keep `bias` alive through the memcpy
        var db = self.ctx.enqueue_create_buffer[DType.float32](co)
        self.ctx.enqueue_copy(db, hb)
        self.ctx.synchronize()
        self.vectors.append(db^)
        id = len(self.kernels)
        self.kernels.append(buffer^)
        self.kernel_bias.append(len(self.vectors) - 1)
        self.names[key] = id
        return id

    def _product(
        mut self,
        weights: SafeTensorWeights,
        x: Rows,
        key: String,
        co: Int,
        taps: Int,
        map: Int,
        pointwise: Bool,
        out_rows: Int = -1,
    ) raises -> Rows:
        var rows = x.rows
        var ci = x.cols
        if co % 8 != 0 or ci % 16 != 0:
            raise Error("TRELLIS GPU product needs outputs % 8 == 0 and inputs % 16 == 0: " + key)
        var outs = rows if out_rows < 0 else out_rows
        if outs != rows and taps != 27:
            raise Error("Only a convolution's neighbour table can change the row count")
        var id = self._kernel(weights, key, co, taps, ci, pointwise)
        if rows * ci > self.scratch_size:
            self.ctx.synchronize()
            self.scratch_size = rows * ci
            self.scratch = self.ctx.enqueue_create_buffer[DType.float16](self.scratch_size)
        var n = rows * ci
        var sp = HP(unsafe_from_address=Int(self.scratch.unsafe_ptr()))
        self.ctx.enqueue_function[_g3d_to_half_kernel](
            _fp(x.address()), sp, Int32(n), grid_dim=(n + _EW - 1) // _EW, block_dim=_EW
        )
        var y = self.empty(outs, co)
        if taps == 1 and self.tiled_products:
            var col_blocks = (co + _G3D_BN - 1) // _G3D_BN
            self.ctx.enqueue_function[_g3d_dense_mma_f16_kernel](
                sp,
                HP(unsafe_from_address=Int(self.kernels[id].unsafe_ptr())),
                _fp(y.address()),
                Int32(outs),
                Int32(ci),
                Int32(co),
                Int32(col_blocks),
                grid_dim=((outs + _G3D_BM - 1) // _G3D_BM) * col_blocks,
                block_dim=128,
            )
        else:
            var address = Int(self.dummy.unsafe_ptr())
            if taps == 27:
                address = Int(self.tables[map].unsafe_ptr())
            self.ctx.enqueue_function[_sparse_product](
                sp,
                HP(unsafe_from_address=Int(self.kernels[id].unsafe_ptr())),
                IP(unsafe_from_address=address),
                _fp(y.address()),
                Int32(outs),
                Int32(ci),
                Int32(co),
                Int32(taps),
                grid_dim=(outs * co + 127) // 128,
                block_dim=128,
            )
        var m = outs * co
        self.ctx.enqueue_function[_g3d_bias_half_kernel](
            _fp(y.address()), self._vp(self.kernel_bias[id]), Int32(m), Int32(co),
            grid_dim=(m + _EW - 1) // _EW, block_dim=_EW,
        )
        return y^

    def linear(
        mut self, weights: SafeTensorWeights, x: Rows, key: String, co: Int, pointwise: Bool = False
    ) raises -> Rows:
        """`fp16` `x @ W^T + b` for a [co, ci] weight, or a [co,1,1,1,ci] one when `pointwise`."""
        return self._product(weights, x, key, co, 1, -1, pointwise)

    def conv(
        mut self, weights: SafeTensorWeights, x: Rows, key: String, co: Int, map: Int, out_rows: Int = -1
    ) raises -> Rows:
        """`fp16` 3x3x3 submanifold convolution over the neighbour table `map` ([out_rows, 27]
        rows of `x`, -1 when empty; `out_rows` defaults to the rows of `x`)."""
        return self._product(weights, x, key, co, 27, map, False, out_rows)

    # -------------------------------------------------- element-wise

    def norm(
        mut self,
        x: Rows,
        eps: Float32,
        gain: Int = -1,
        bias: Int = -1,
        mod: Int = 0,
        shift: Int = -1,
        scale: Int = -1,
        act: Int = ACT_NONE,
    ) raises -> Rows:
        """LayerNorm rows; `gain`/`bias` are vector ids, `mod` the address of a modulation row."""
        var out = self.empty(x.rows, x.cols)
        var g = self._vp(gain) if gain >= 0 else _fp(x.address())
        var b = self._vp(bias) if bias >= 0 else _fp(x.address())
        var m = _fp(mod) if mod != 0 else _fp(x.address())
        self.ctx.enqueue_function[_norm](
            _fp(x.address()), _fp(out.address()), g, b, Int32(x.cols), eps, Int32(1 if gain >= 0 else 0),
            m, Int32(shift), Int32(scale), Int32(act),
            grid_dim=x.rows, block_dim=_LN,
        )
        return out^

    def activate(mut self, mut x: Rows, act: Int) raises:
        var n = x.count()
        self.ctx.enqueue_function[_unary](_fp(x.address()), Int32(n), Int32(act), grid_dim=(n + _EW - 1) // _EW, block_dim=_EW)

    def add(mut self, mut x: Rows, h: Rows, mod: Int = 0, gate: Int = -1) raises:
        """`x` = half(x + h), or half(x + half(h * mod[gate])) with a modulation row."""
        var n = x.count()
        var m = _fp(mod) if mod != 0 else _fp(x.address())
        self.ctx.enqueue_function[_gate](
            _fp(x.address()), _fp(h.address()), m, Int32(n), Int32(x.cols), Int32(gate),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )

    def rms_heads(mut self, mut x: Rows, offset: Int, gamma: Int, heads: Int, dim: Int) raises:
        """Delegate per-head RMSNorm onto `Gen3dGpuRuntime`'s `_g3d_rms_heads_gamma_kernel` (`#084`)."""
        var n = x.rows * heads
        self.ctx.enqueue_function[_g3d_rms_heads_gamma_kernel](
            _fp(x.address()), self._vp(gamma), Int32(x.rows), Int32(x.cols), Int32(offset), Int32(heads), Int32(dim),
            Int32(1),
            grid_dim=(n + 127) // 128, block_dim=128,
        )
        self.rt.gpu_ops += 1

    def gather(mut self, x: Rows, idx: Int, rows: Int) raises -> Rows:
        """Delegate row gather onto `Gen3dGpuRuntime`'s `_g3d_gather_rows_kernel` (`#084`)."""
        var out = self.empty(rows, x.cols)
        var n = rows * x.cols
        self.ctx.enqueue_function[_g3d_gather_rows_kernel](
            _fp(x.address()), self._tp(idx), _fp(out.address()), Int32(rows), Int32(x.cols),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        self.rt.gpu_ops += 1
        return out^

    def mean_children(mut self, x: Rows, first: Int, child: Int, rows: Int) raises -> Rows:
        """Delegate child mean pooling onto `Gen3dGpuRuntime`'s `_g3d_mean_children_kernel` (`#084`)."""
        var out = self.empty(rows, x.cols)
        var n = rows * x.cols
        self.ctx.enqueue_function[_g3d_mean_children_kernel](
            _fp(x.address()), self._tp(first), self._tp(child), _fp(out.address()), Int32(rows), Int32(x.cols),
            Int32(1),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        self.rt.gpu_ops += 1
        return out^

    def euler_cfg_step_dev(
        mut self, mut x: Rows, v_uncond: Rows, v_cond: Rows, cfg_scale: Float32, dt: Float32
    ) raises:
        """In-place GPU-resident CFG Euler flow step routed through `Gen3dGpuRuntime`'s `_g3d_euler_cfg_f32_kernel` (`#084`)."""
        var n = x.count()
        if n <= 0:
            return
        self.ctx.enqueue_function[_g3d_euler_cfg_f32_kernel](
            _fp(x.address()), _fp(v_uncond.address()), _fp(v_cond.address()), Int32(n), cfg_scale, -dt,
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        self.rt.gpu_ops += 1

    def concat(mut self, a: Rows, b: Rows) raises -> Rows:
        var out = self.empty(a.rows, a.cols + b.cols)
        self.rt.f32_concat_cols_ptr_dev(a.address(), b.address(), out.address(), a.rows, a.cols, b.cols)
        return out^

    def group_norm(
        mut self, x: Rows, groups: Int, eps: Float32, gain: Int, bias: Int, act: Int = ACT_NONE
    ) raises -> Rows:
        """GroupNorm over all rows (float32 statistics, fp16 output) and an optional activation."""
        if groups <= 0 or x.cols % groups != 0:
            raise Error("GroupNorm needs a positive group count that divides the channel count")
        if x.count() == 0:
            return self.empty(x.rows, x.cols)
        var part = self.empty(groups * _GN_CHUNKS, 2)
        var stats = self.empty(groups, 2)
        self.ctx.enqueue_function[_group_partials](
            _fp(x.address()), _fp(part.address()), Int32(x.rows), Int32(x.cols), Int32(groups),
            grid_dim=groups * _GN_CHUNKS, block_dim=_LN,
        )
        self.ctx.enqueue_function[_group_stats](
            _fp(x.address()), _fp(part.address()), _fp(stats.address()), Int32(x.rows), Int32(x.cols), Int32(groups), eps,
            grid_dim=1, block_dim=max(32, groups),
        )
        var out = self.empty(x.rows, x.cols)
        var n = x.count()
        self.ctx.enqueue_function[_group_apply](
            _fp(x.address()), _fp(out.address()), _fp(stats.address()), self._vp(gain), self._vp(bias),
            Int32(n), Int32(x.cols), Int32(groups), Int32(act),
            grid_dim=(n + _EW - 1) // _EW, block_dim=_EW,
        )
        _ = part.count() + stats.count()
        return out^

    def dense32(mut self, x: Rows, weight: Int, bias: Int, co: Int) raises -> Rows:
        """`float32` linear on resident vectors `weight` [co, x.cols] and `bias` [co],
        forwarded directly onto `Gen3dGpuRuntime` (#084)."""
        var out = self.empty(x.rows, co)
        self.rt.f32_dense_ptr_dev(
            x.address(),
            Int(self.vectors[weight].unsafe_ptr()),
            Int(self.vectors[bias].unsafe_ptr()),
            out.address(),
            x.rows,
            x.cols,
            co,
        )
        return out^

    def shared_cross_attention(
        mut self, q: Rows, kv: Rows, heads: Int, dim: Int
    ) raises -> Rows:
        """Forward unsegmented multi-head cross-attention directly onto `Gen3dGpuRuntime` (#084)."""
        var out = self.empty(q.rows, heads * dim)
        self.rt.f32_cross_attn_ptr_dev(q.address(), kv.address(), out.address(), q.rows, kv.rows, heads, dim)
        return out^

    def attention(
        mut self,
        q: Rows,
        q_off: Int,
        kv: Rows,
        k_off: Int,
        v_off: Int,
        heads: Int,
        dim: Int,
        segments: Int,
    ) raises -> Rows:
        """Multi-head attention. Each row of `q` holds a query at column `q_off`; rows of `kv` hold
        keys and values at `k_off` and `v_off`. `segments` is a table of [start, end) key ranges,
        one per query row."""
        if dim > 128:
            raise Error("Head size over 128")
        var out = self.empty(q.rows, heads * dim)
        var row_blocks = (q.rows + _G3D_SEG_ROWS - 1) // _G3D_SEG_ROWS
        var scale = Float32(1) / sqrt(Float32(dim))
        if dim <= 64:
            self.ctx.enqueue_function[_g3d_segment_attention_kernel[64]](
                _fp(q.address()), _fp(kv.address()), _fp(out.address()), self._tp(segments),
                Int32(q.rows), Int32(heads), Int32(dim), Int32(q.cols), Int32(q_off),
                Int32(kv.cols), Int32(k_off), Int32(v_off), scale, Int32(row_blocks), Int32(1),
                grid_dim=row_blocks * heads, block_dim=_G3D_SEG_ROWS,
            )
        else:
            self.ctx.enqueue_function[_g3d_segment_attention_kernel[128]](
                _fp(q.address()), _fp(kv.address()), _fp(out.address()), self._tp(segments),
                Int32(q.rows), Int32(heads), Int32(dim), Int32(q.cols), Int32(q_off),
                Int32(kv.cols), Int32(k_off), Int32(v_off), scale, Int32(row_blocks), Int32(1),
                grid_dim=row_blocks * heads, block_dim=_G3D_SEG_ROWS,
            )
        return out^

    def full_attention(
        mut self, q: Rows, q_off: Int, kv: Rows, k_off: Int, v_off: Int, heads: Int, dim: Int
    ) raises -> Rows:
        """Use a streamed full-attention tile for the optional 80-channel fast path."""
        if dim != 80 or not self.tensor_core_attention:
            var seg = self.full_segments(q.rows, kv.rows)
            var out = self.attention(q, q_off, kv, k_off, v_off, heads, dim, seg)
            self.flush()
            self.release_tables(seg)
            return out^
        var out = self.empty(q.rows, heads * dim)
        self.ctx.enqueue_function[attention_tile[80, DType.float32, False]](
            _fp(q.address()), _fp(kv.address()), _fp(out.address()), self.dummy.unsafe_ptr(),
            Int32(kv.rows), Int32(heads), Int32(q.cols), Int32(q_off), Int32(kv.cols),
            Int32(k_off), Int32(v_off), Float32(1) / sqrt(Float32(dim)), Int32(0), Int32(0),
            grid_dim=q.rows * heads, block_dim=128,
        )
        return out^


    def full_segments(mut self, rows: Int, keys: Int) raises -> Int:
        var seg = List[Int32](capacity=2 * rows)
        for _ in range(rows):
            seg.append(0)
            seg.append(Int32(keys))
        return self.table(seg)
