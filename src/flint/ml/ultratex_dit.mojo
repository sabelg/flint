"""FLUX.2 Klein two-stream and single-stream denoiser with optional UltraTex adapters.

An empty adapter path runs the plain base model. Use ratio=1 for dense attention.
"""
from std.collections import Dict, List, Set
from std.ffi import external_call
from std.math import cos, exp, pow, sin, sqrt
from std.memory import bitcast
from flint.core.detsort import mix64
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor, DT_F32
from flint.ml.ultratex_attention import _selected_attention, _precision
from flint.ml.ops import matmul_2d
from flint.ml.vision_ops import weighted_linear
from flint.ml.gen3d_gpu import (
    G3D_BP,
    _g3d_adapter_merge_bf16_kernel,
    _g3d_euler_cfg_step_bf16_kernel,
    _project_tiled,
)
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime
from flint.ml.gpu import TC_ACT_SILU
from flint.ml.ultratex_gpu_attention import (
    gpu_sparse_attention,
    gpu_sparse_buffer,
)
from flint.ml.ultratex_gpu_blocks import DeviceRows, device_floats
from max.gpu.host import DeviceBuffer, DeviceContext


def _tensor_sig(t: Tensor) -> UInt64:
    """Fast deterministic content + shape signature for on-device tensor caching."""
    var h = UInt64(0x9E3779B97F4A7C15)
    for d in t.shape:
        h = mix64(h ^ UInt64(d))
    var n = len(t.f)
    h = mix64(h ^ UInt64(n))
    # Stride over large tensors (max 512 taps + endpoints) for O(1) amortized signature
    var stride = max(1, n // 512)
    var i = 0
    while i < n:
        h = mix64(h ^ UInt64(bitcast[DType.uint32](t.f[i])))
        i += stride
    if n > 0:
        h = mix64(h ^ UInt64(bitcast[DType.uint32](t.f[n - 1])))
    return h


def _rows(a: Tensor, b: Tensor) -> Tensor:
    var out = Tensor.zeros([a.shape[0] + b.shape[0], a.shape[1]])
    for i in range(len(a.f)):
        out.f[i] = a.f[i]
    for i in range(len(b.f)):
        out.f[len(a.f) + i] = b.f[i]
    return out^


def _slice(x: Tensor, start: Int, n: Int) -> Tensor:
    var c = x.shape[1]
    var out = Tensor.zeros([n, c])
    for i in range(n * c):
        out.f[i] = x.f[start * c + i]
    return out^


def _cols(x: Tensor, start: Int, n: Int) -> Tensor:
    var out = Tensor.zeros([x.shape[0], n])
    for i in range(x.shape[0]):
        for j in range(n):
            out.f[i * n + j] = x.f[i * x.shape[1] + start + j]
    return out^


def _silu(mut x: Tensor, bf16: Bool):
    for i in range(len(x.f)):
        var a = x.f[i]
        x.f[i] = _precision(a / (1 + exp(-a)), bf16)


def _modulate(x: Tensor, m: Tensor, chunk: Int, bf16: Bool) -> Tensor:
    var c = x.shape[1]
    var out = Tensor.zeros(x.shape.copy())
    for i in range(x.shape[0]):
        var base = i * c
        var mean = Float32(0)
        for j in range(c):
            mean += x.f[base + j]
        mean /= Float32(c)
        var varsum = Float32(0)
        for j in range(c):
            var v = x.f[base + j] - mean
            varsum += v * v
        var inv = 1 / sqrt(varsum / Float32(c) + 1e-6)
        for j in range(c):
            var norm = _precision((x.f[base + j] - mean) * inv, bf16)
            var scale = _precision(1 + m.f[(chunk + 1) * c + j], bf16)
            out.f[base + j] = _precision(
                _precision(norm * scale, bf16) + m.f[chunk * c + j], bf16
            )
    return out^


def _residual(mut x: Tensor, y: Tensor, m: Tensor, gate: Int, bf16: Bool):
    var c = x.shape[1]
    for i in range(len(x.f)):
        x.f[i] = _precision(
            x.f[i] + _precision(m.f[gate * c + i % c] * y.f[i], bf16), bf16
        )


def _swiglu(x: Tensor, offset: Int, bf16: Bool) -> Tensor:
    var c = (x.shape[1] - offset) // 2
    var out = Tensor.zeros([x.shape[0], c])
    for i in range(x.shape[0]):
        for j in range(c):
            var p = i * x.shape[1] + offset + j
            var a = x.f[p]
            out.f[i * c + j] = _precision(
                _precision(a / (1 + exp(-a)), bf16) * x.f[p + c], bf16
            )
    return out^


def _angles(ids: Tensor, head_dim: Int) -> Tensor:
    var axis_dim = head_dim // 4
    var out = Tensor.zeros([ids.shape[0], head_dim])
    var frequencies = List[Float32](capacity=axis_dim // 2)
    for j in range(0, axis_dim, 2):
        frequencies.append(
            1 / Float32(pow(Float64(2000), Float64(j) / Float64(axis_dim)))
        )
    for i in range(ids.shape[0]):
        for axis in range(4):
            for j in range(0, axis_dim, 2):
                var theta = ids.f[4 * i + axis] * frequencies[j // 2]
                var off = i * head_dim + axis * axis_dim + j
                out.f[off] = cos(theta)
                out.f[off + 1] = sin(theta)
    return out^


def _prepare(
    mut packed: Tensor,
    angles: Tensor,
    w: SafeTensorWeights,
    key: String,
    heads: Int,
    bf16: Bool,
) raises:
    var d = angles.shape[1]
    var width = heads * d
    var q = w.tensor(key + ".query_norm.scale", [d])
    var k = w.tensor(key + ".key_norm.scale", [d])
    for r in range(packed.shape[0]):
        for part in range(2):
            for head in range(heads):
                var off = r * packed.shape[1] + part * width + head * d
                var ss = Float32(0)
                for j in range(d):
                    ss += packed.f[off + j] * packed.f[off + j]
                var s = 1 / sqrt(ss / Float32(d) + 1e-6)
                for j in range(0, d, 2):
                    var a = _precision(
                        _precision(packed.f[off + j] * s, bf16)
                        * (k.f[j] if part else q.f[j]),
                        bf16,
                    )
                    var b = _precision(
                        _precision(packed.f[off + j + 1] * s, bf16)
                        * (k.f[j + 1] if part else q.f[j + 1]),
                        bf16,
                    )
                    var cs = angles.f[r * d + j]
                    var sn = angles.f[r * d + j + 1]
                    packed.f[off + j] = _precision(cs * a - sn * b, bf16)
                    packed.f[off + j + 1] = _precision(sn * a + cs * b, bf16)


@fieldwise_init
struct _HeadWork(Movable):
    var packed: Int
    var output: Int
    var rows: Int
    var width: Int
    var heads: Int
    var lanes: Int
    var keep: Int
    var bf16: Bool


def _head_worker(address: Int, lane: Int):
    ref spec = Pointer[_HeadWork, ImmAnyOrigin](unsafe_from_address=address)[]
    var src = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=spec.packed)
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=spec.output)
    var d = spec.width // spec.heads
    var n = spec.rows
    var local = JobPool()
    var q = Tensor.zeros([n, d])
    var k = Tensor.zeros([n, d])
    var v = Tensor.zeros([n, d])
    for head in range(lane, spec.heads, spec.lanes):
        for r in range(n):
            var off = r * 3 * spec.width + head * d
            for j in range(d):
                q.f[r * d + j] = src.unsafe_load(off + j)
                k.f[r * d + j] = src.unsafe_load(off + spec.width + j)
                v.f[r * d + j] = src.unsafe_load(off + 2 * spec.width + j)
        var att = _selected_attention(
            local, q, k, v, min(128, n), min(64, n), spec.keep, spec.bf16
        )
        for r in range(n):
            for j in range(d):
                dst.unsafe_store(
                    r * spec.width + head * d + j, att.f[r * d + j]
                )


struct UltraTexDiT(Movable):
    var base: SafeTensorWeights
    var adapters: List[SafeTensorWeights]
    var pool: JobPool
    var width: Int
    var heads: Int
    var double_depth: Int
    var single_depth: Int
    var context_width: Int
    var rank: Int
    var rt: Gen3dGpuRuntime
    var base_weights: List[DeviceBuffer[DType.bfloat16]]
    var base_names: Dict[String, Int]
    var adapt_weights: List[DeviceBuffer[DType.bfloat16]]
    var adapt_names: Dict[String, Int]
    var qk_gains: List[DeviceRows]
    var qk_ids: Dict[String, Int]
    var cached_txt_ids: Dict[UInt64, Int]
    var cached_txt_in: List[DeviceRows]
    var cached_txrot: List[DeviceBuffer[DType.float32]]
    var cached_imrot_sig: UInt64
    var cached_imrot: List[DeviceBuffer[DType.float32]]
    var cached_allrot_sig: UInt64
    var cached_allrot: List[DeviceBuffer[DType.float32]]
    var bf16: Bool
    var merged: Set[String]
    var ratio: Float32

    def __init__(
        out self,
        base_path: String,
        adapter_path: String,
        width: Int = 4096,
        heads: Int = 32,
        double_depth: Int = 8,
        single_depth: Int = 24,
        context_width: Int = 12288,
        rank: Int = 64,
        ratio: Float32 = 0.2,
        use_gpu: Bool = False,
    ) raises:
        if (
            min(width, heads) < 1
            or width % (8 * heads) != 0
            or min(double_depth, single_depth) < 1
            or min(context_width, rank) < 1
            or not (ratio > 0 and ratio <= 1)
        ):
            raise Error("Invalid UltraTex denoiser dimensions")
        self.base = SafeTensorWeights(base_path, 32 << 30, private_mapping=True)
        self.adapters = List[SafeTensorWeights]()
        if adapter_path.byte_length() > 0:
            self.adapters.append(SafeTensorWeights(adapter_path, 2 << 30))
        self.merged = Set[String]()
        var _, dtype = self.base.storage("img_in.weight", [width, 128])
        self.bf16 = dtype == "BF16"
        self.width = width
        self.heads = heads
        self.double_depth = double_depth
        self.single_depth = single_depth
        self.context_width = context_width
        self.rt = Gen3dGpuRuntime(use_gpu=use_gpu, use_tensor_cores=True)
        self.base_weights = List[DeviceBuffer[DType.bfloat16]]()
        self.base_names = Dict[String, Int]()
        self.adapt_weights = List[DeviceBuffer[DType.bfloat16]]()
        self.adapt_names = Dict[String, Int]()
        self.qk_gains = List[DeviceRows]()
        self.qk_ids = Dict[String, Int]()
        self.cached_txt_ids = Dict[UInt64, Int]()
        self.cached_txt_in = List[DeviceRows]()
        self.cached_txrot = List[DeviceBuffer[DType.float32]]()
        self.cached_imrot_sig = UInt64(0)
        self.cached_imrot = List[DeviceBuffer[DType.float32]]()
        self.cached_allrot_sig = UInt64(0)
        self.cached_allrot = List[DeviceBuffer[DType.float32]]()
        self.rank = rank
        self.ratio = ratio
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())

    def _ctx(self) -> DeviceContext[]:
        return self.rt.gpu.value().ctx

    def load_adapter(mut self, path: String) raises:
        """Switch material tasks while retaining the resident FLUX.2 backbone on `Gen3dGpuRuntime` (#084)."""
        var next = SafeTensorWeights(path, 2 << 30)
        self.adapt_weights.clear()
        self.adapt_names.clear()
        if len(self.merged):
            self.base.discard_private_changes()
            self.merged.clear()
        self.adapters.clear()
        self.adapters.append(next^)

    def _merge(mut self, key: String, co: Int, k: Int) raises:
        # PEFT safe_merge adds the rank update to the original BF16 matrix.
        # Only the private in-memory archive changes. Tile B @ A to limit scratch.
        if key in self.merged:
            return
        var offset, dtype = self.base.storage(key + ".weight", [co, k])
        if dtype != "BF16":
            raise Error("Expected BF16 base matrix for " + key)
        var prefix = "base_model.model." + key + ".lora_"
        var a = self.adapters[0].tensor(prefix + "A.default.weight", [self.rank, k])
        var b = self.adapters[0].tensor(
            prefix + "B.default.weight", [co, self.rank]
        )
        var tile = Tensor.zeros([min(256, co), k])
        var ptr = Pointer[BFloat16, MutAnyOrigin](
            unsafe_from_address=self.base.address() + offset
        )
        for first in range(0, co, 256):
            var nr = min(256, co - first)
            matmul_2d(
                self.pool,
                b.fptr() + first * self.rank * 4,
                a.fptr(),
                tile.fptr(),
                0,
                nr,
                self.rank,
                k,
                False,
            )
            for i in range(nr * k):
                var orig = Float32(ptr.unsafe_load[alignment=1](first * k + i))
                ptr.unsafe_store[alignment=1](
                    first * k + i, BFloat16(orig + Float32(BFloat16(tile.f[i])))
                )
        _ = a.fptr()
        _ = b.fptr()
        self.merged.add(key)

    def _upload_bf16_weight(
        mut self, key: String, co: Int, k: Int, adapt: Bool
    ) raises -> Int:
        """Upload & cache a BF16 weight matrix (with optional GPU LoRA merge) directly on `Gen3dGpuRuntime` (#084)."""
        if adapt:
            var existing = self.adapt_names.get(key, -1)
            if existing >= 0:
                return existing
        else:
            var existing = self.base_names.get(key, -1)
            if existing >= 0:
                return existing
        var device = self._ctx()
        var offset, dtype = self.base.storage(key + ".weight", [co, k])
        var buf = device.enqueue_create_buffer[DType.bfloat16](co * k)
        var host = device.enqueue_create_host_buffer[DType.bfloat16](co * k)
        if dtype == "BF16":
            _ = external_call["memcpy", Int](Int(host.unsafe_ptr()), self.base.address() + offset, 2 * co * k)
        else:
            var w = self.base.tensor(key + ".weight", [co, k])
            for i in range(len(w.f)):
                host[i] = BFloat16(w.f[i])
        device.enqueue_copy(buf, host)
        device.synchronize()
        if adapt:
            var prefix = "base_model.model." + key + ".lora_"
            var down_t = self.adapters[0].tensor(prefix + "A.default.weight", [self.rank, k])
            var up_t = self.adapters[0].tensor(prefix + "B.default.weight", [co, self.rank])
            var down = device.enqueue_create_buffer[DType.float32](len(down_t.f))
            with down.map_to_host() as hd:
                for i in range(len(down_t.f)):
                    var bits = bitcast[DType.uint32](down_t.f[i])
                    hd[i] = bitcast[DType.float32]((bits + 4095 + ((bits >> 13) & 1)) & 0xFFFFE000)
            var up = device.enqueue_create_buffer[DType.float32](len(up_t.f))
            with up.map_to_host() as hu:
                for i in range(len(up_t.f)):
                    var bits = bitcast[DType.uint32](up_t.f[i])
                    hu[i] = bitcast[DType.float32]((bits + 4095 + ((bits >> 13) & 1)) & 0xFFFFE000)
            device.enqueue_function[_g3d_adapter_merge_bf16_kernel](
                down.unsafe_ptr(), up.unsafe_ptr(), buf.unsafe_ptr(),
                Int32(co), Int32(k), Int32(self.rank),
                grid_dim=(co * k + 127) // 128, block_dim=128,
            )
            var id = len(self.adapt_weights)
            self.adapt_weights.append(buf^)
            self.adapt_names[key] = id
            return id
        var id = len(self.base_weights)
        self.base_weights.append(buf^)
        self.base_names[key] = id
        return id

    def _linear(
        mut self, x: Tensor, key: String, co: Int, lora: Bool = False
    ) raises -> Tensor:
        var adapt = lora and len(self.adapters) > 0
        if self.rt.has_gpu():
            var dx = DeviceRows.upload(self._ctx(), x)
            var dy = self._device_linear(dx, key, co, lora)
            return dy.host()
        if self.bf16 and adapt:
            self._merge(key, co, x.shape[1])
        var out = weighted_linear(self.base, self.pool, x, key, co, False)
        if self.bf16:
            for i in range(len(out.f)):
                out.f[i] = Float32(BFloat16(out.f[i]))
        elif adapt:
            var prefix = "base_model.model." + key + ".lora_"
            var down = weighted_linear(
                self.adapters[0],
                self.pool,
                x,
                prefix + "A.default",
                self.rank,
                False,
            )
            var delta = weighted_linear(
                self.adapters[0], self.pool, down, prefix + "B.default", co, False
            )
            for i in range(len(out.f)):
                out.f[i] += delta.f[i]
        return out^

    def _attention(mut self, qkv: Tensor) raises -> Tensor:
        var n = qkv.shape[0]
        var d = self.width // self.heads
        var out = Tensor.zeros([n, self.width])
        var keep = Int(self.ratio * Float32((n + 63) // 64))
        if keep < 1:
            raise Error("Sparse attention selected zero key blocks")
        if (
            self.bf16
            and d == 128
            and self.rt.has_gpu()
        ):
            return gpu_sparse_attention(self._ctx(), qkv, self.heads, keep)
        # Parallelize independent heads. Bound simultaneous Q/K/V scratch at
        # high resolution and avoid nested worker dispatch within each head.
        var lanes = min(self.heads, max(1, (128 << 20) // (4 * 4 * n * d)))
        var spec = _HeadWork(
            qkv.fptr(),
            out.fptr(),
            n,
            self.width,
            self.heads,
            lanes,
            keep,
            self.bf16,
        )
        if self.pool.ready():
            run_parallel_ctx(self.pool, lanes, spec, _head_worker)
        else:
            for i in range(lanes):
                _head_worker(Int(Pointer(to=spec)), i)
        _ = qkv.fptr()
        return out^

    def _double_res(
        mut self, mut x: Tensor, y: Tensor, m: Tensor, key: String
    ) raises:
        _residual(
            x,
            self._linear(y, key + "_attn.proj", self.width, True),
            m,
            2,
            self.bf16,
        )
        var h = self._linear(
            _modulate(x, m, 3, self.bf16), key + "_mlp.0", 6 * self.width
        )
        _residual(
            x,
            self._linear(_swiglu(h, 0, self.bf16), key + "_mlp.2", self.width),
            m,
            5,
            self.bf16,
        )

    def _device_linear(
        mut self, x: DeviceRows, key: String, co: Int, lora: Bool = False
    ) raises -> DeviceRows:
        var adapt = lora and len(self.adapters) > 0
        var id = self._upload_bf16_weight(key, co, x.cols, adapt)
        var device = self._ctx()
        var w_addr = Int(self.adapt_weights[id].unsafe_ptr()) if adapt else Int(self.base_weights[id].unsafe_ptr())
        var dst = DeviceRows.empty(device, x.rows, co)
        if x.rows >= 32 and co % 32 == 0 and x.cols % 32 == 0:
            device.enqueue_function[_project_tiled[DType.bfloat16]](
                x.buf.unsafe_ptr(),
                Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=w_addr),
                dst.buf.unsafe_ptr(),
                Int32(x.rows),
                Int32(x.cols),
                Int32(co),
                grid_dim=((co + 63) // 64, (x.rows + 63) // 64),
                block_dim=128,
            )
            self.rt.gpu_products += 1
            self.rt.gpu_ops += 1
            return dst^
        self.rt.bf16_linear_ptr_dev(
            Int(x.buf.unsafe_ptr()), w_addr, Int(dst.buf.unsafe_ptr()), x.rows, x.cols, co
        )
        return dst^

    def _ensure_qk_gain(mut self, key: String) raises -> Int:
        var id = self.qk_ids.get(key, -1)
        if id < 0:
            var q = self.base.tensor(key + ".query_norm.scale", [128])
            var k = self.base.tensor(key + ".key_norm.scale", [128])
            var gains = Tensor.zeros([2, 128])
            for c in range(128):
                gains.f[c] = q.f[c]
                gains.f[c + 128] = k.f[c]
            id = len(self.qk_gains)
            self.qk_ids[key] = id
            self.qk_gains.append(DeviceRows.upload(self._ctx(), gains))
        return id

    def _device_rotate(
        mut self,
        mut x: DeviceRows,
        rot: DeviceBuffer[DType.float32],
        key: String,
    ) raises:
        var id = self._ensure_qk_gain(key)
        x.rotate(self._ctx(), rot, self.qk_gains[id], self.heads)

    def _device_attention(self, x: DeviceRows) raises -> DeviceRows:
        var keep = Int(self.ratio * Float32((x.rows + 63) // 64))
        if keep < 1:
            raise Error("Sparse attention selected zero key blocks")
        return DeviceRows(
            gpu_sparse_buffer(self._ctx(), x.buf, x.rows, self.heads, keep),
            x.rows,
            self.width,
        )

    def _device_double_res(
        mut self, mut x: DeviceRows, y: DeviceRows, m: DeviceRows, key: String
    ) raises:
        var device = self._ctx()
        x.residual(
            device,
            self._device_linear(y, key + "_attn.proj", self.width, True),
            m,
            2,
        )
        var h = self._device_linear(
            x.norm(device, m, 3), key + "_mlp.0", 6 * self.width
        )
        x.residual(
            device,
            self._device_linear(h.glu(device, 0), key + "_mlp.2", self.width),
            m,
            5,
        )

    def can_run_device(self) -> Bool:
        """True when this DiT can execute full BF16 diffusion steps strictly GPU-resident on `Gen3dGpuRuntime` (#084)."""
        var d = self.width // self.heads
        return (
            self.bf16
            and d == 128
            and self.rt.has_gpu()
            and self.context_width % 32 == 0
        )

    def _ensure_cached_txt_device(mut self, ctx: Tensor, d: Int) raises -> Int:
        """Cache `txt_in(ctx)` (`DeviceRows`) and `txrot` (`DeviceBuffer`) on-device across steps."""
        var sig = _tensor_sig(ctx)
        var slot = self.cached_txt_ids.get(sig, -1)
        if slot >= 0:
            return slot
        var device = self._ctx()
        var n_txt = ctx.shape[0]
        var txt_ids = Tensor.zeros([n_txt, 4])
        for i in range(n_txt):
            txt_ids.f[4 * i + 3] = Float32(i)
        var txrot_host = _angles(txt_ids, d)
        var txt_dev = self._device_linear(DeviceRows.upload(device, ctx), "txt_in", self.width)
        var txrot_dev = device_floats(device, txrot_host)
        slot = len(self.cached_txt_in)
        self.cached_txt_ids[sig] = slot
        self.cached_txt_in.append(txt_dev^)
        self.cached_txrot.append(txrot_dev^)
        return slot

    def _ensure_cached_rots_device(
        mut self, image_ids: Tensor, txt_slot: Int, txt_rows: Int, d: Int
    ) raises:
        """Cache `imrot` and concatenated `allrot` (`DeviceBuffer`) on-device across steps."""
        var device = self._ctx()
        var im_sig = _tensor_sig(image_ids)
        if len(self.cached_imrot) == 0 or self.cached_imrot_sig != im_sig:
            var imrot_host = _angles(image_ids, d)
            self.cached_imrot.clear()
            self.cached_imrot.append(device_floats(device, imrot_host))
            self.cached_imrot_sig = im_sig
            self.cached_allrot.clear()
            self.cached_allrot_sig = UInt64(0)
        var all_sig = mix64(im_sig ^ UInt64(txt_slot + 1) ^ (UInt64(txt_rows) << 32))
        if len(self.cached_allrot) == 0 or self.cached_allrot_sig != all_sig:
            var n_txt_f = txt_rows * d
            var n_img_f = image_ids.shape[0] * d
            var combined = device.enqueue_create_buffer[DType.float32](n_txt_f + n_img_f)
            device.enqueue_copy(
                combined.create_sub_buffer[DType.float32](0, n_txt_f),
                self.cached_txrot[txt_slot],
            )
            device.enqueue_copy(
                combined.create_sub_buffer[DType.float32](n_txt_f, n_img_f),
                self.cached_imrot[0],
            )
            self.cached_allrot.clear()
            self.cached_allrot.append(combined^)
            self.cached_allrot_sig = all_sig

    def _device_velocity_rows_resident(
        mut self,
        image_rows: DeviceRows,
        txt_slot: Int,
        im: DeviceRows,
        tm: DeviceRows,
        sm: DeviceRows,
        final: DeviceRows,
    ) raises -> DeviceRows:
        """Strictly GPU-resident velocity pass using cached `txt_in`/`txrot`/`imrot`/`allrot`
        and device-resident modulation `DeviceRows` with zero host copies or syncs."""
        var device = self._ctx()
        var n_img = image_rows.rows
        var n_txt = self.cached_txt_in[txt_slot].rows
        var img = self._device_linear(image_rows, "img_in", self.width)
        var txt = DeviceRows.empty(device, n_txt, self.width)
        device.enqueue_copy(txt.buf, self.cached_txt_in[txt_slot].buf)
        for i in range(self.double_depth):
            var key = "double_blocks." + String(i) + "."
            var qi = self._device_linear(
                img.norm(device, im, 0),
                key + "img_attn.qkv",
                3 * self.width,
                True,
            )
            var qt = self._device_linear(
                txt.norm(device, tm, 0),
                key + "txt_attn.qkv",
                3 * self.width,
                True,
            )
            var qi_gid = self._ensure_qk_gain(key + "img_attn.norm")
            qi.rotate(device, self.cached_imrot[0], self.qk_gains[qi_gid], self.heads)
            var qt_gid = self._ensure_qk_gain(key + "txt_attn.norm")
            qt.rotate(device, self.cached_txrot[txt_slot], self.qk_gains[qt_gid], self.heads)
            var att = self._device_attention(DeviceRows.join(device, qt, qi))
            self._device_double_res(
                img, att.slice(txt.rows, img.rows), im, key + "img"
            )
            self._device_double_res(
                txt, att.slice(0, txt.rows), tm, key + "txt"
            )
        var both = DeviceRows.join(device, txt, img)
        for i in range(self.single_depth):
            var key = "single_blocks." + String(i) + "."
            var h = self._device_linear(
                both.norm(device, sm, 0), key + "linear1", 9 * self.width, True
            )
            var qkv = DeviceRows.empty(device, both.rows, 3 * self.width)
            h.copy_columns(device, qkv, qkv.cols)
            var mlp = h.glu(device, 3 * self.width)
            var qkv_gid = self._ensure_qk_gain(key + "norm")
            qkv.rotate(device, self.cached_allrot[0], self.qk_gains[qkv_gid], self.heads)
            var att = self._device_attention(qkv)
            var joint = DeviceRows.empty(device, both.rows, 4 * self.width)
            att.copy_columns(device, joint, self.width)
            mlp.copy_columns(device, joint, 3 * self.width, self.width)
            both.residual(
                device,
                self._device_linear(joint, key + "linear2", self.width, True),
                sm,
                2,
            )
        var last = both.slice(n_txt, n_img).norm(device, final, 0)
        return self._device_linear(last, "final_layer.linear", 128)

    def velocity_device(
        mut self,
        image_rows: DeviceRows,
        image_ids: Tensor,
        ctx: Tensor,
        time: Float32,
    ) raises -> DeviceRows:
        """Compute velocity for GPU-resident `image_rows` returning GPU-resident `DeviceRows` directly on `Gen3dGpuRuntime` (#084)."""
        var d = self.width // self.heads
        var txt_slot = self._ensure_cached_txt_device(ctx, d)
        self._ensure_cached_rots_device(image_ids, txt_slot, ctx.shape[0], d)

        var device = self._ctx()
        var t_act = self.rt.timestep_emb_dev(time * Float32(1000.0), 256, self.bf16)
        var t_dev = DeviceRows.empty(device, 1, 256)
        self.rt.f32_to_bf16_ptr_dev(self.rt.device_ptr(t_act), Int(t_dev.buf.unsafe_ptr()), 256)
        self.rt.release_act(t_act)
        var vec_dev = self._device_linear(t_dev, "time_in.in_layer", self.width)
        self.rt.bf16_activate_ptr_dev(Int(vec_dev.buf.unsafe_ptr()), Int(vec_dev.buf.unsafe_ptr()), vec_dev.rows * vec_dev.cols, TC_ACT_SILU, False)
        vec_dev = self._device_linear(vec_dev, "time_in.out_layer", self.width)
        self.rt.bf16_activate_ptr_dev(Int(vec_dev.buf.unsafe_ptr()), Int(vec_dev.buf.unsafe_ptr()), vec_dev.rows * vec_dev.cols, TC_ACT_SILU, False)

        var im = self._device_linear(
            vec_dev, "double_stream_modulation_img.lin", 6 * self.width
        )
        var tm = self._device_linear(
            vec_dev, "double_stream_modulation_txt.lin", 6 * self.width
        )
        var sm = self._device_linear(
            vec_dev, "single_stream_modulation.lin", 3 * self.width
        )
        var final_dev = self._device_linear(
            vec_dev, "final_layer.adaLN_modulation.1", 2 * self.width
        )
        return self._device_velocity_rows_resident(
            image_rows, txt_slot, im, tm, sm, final_dev
        )

    def velocity_act_dev(
        mut self,
        x_dev: DeviceActHandle,
        image_ids: Tensor,
        ctx: Tensor,
        time: Float32,
    ) raises -> DeviceActHandle:
        """100% GPU-resident `DeviceActHandle`-native velocity prediction (zero host roundtrip, #084)."""
        var n_img = x_dev.rows
        var n_cols = x_dev.cols
        var total = n_img * n_cols
        var device = self._ctx()
        var in_rows = DeviceRows.empty(device, n_img, n_cols)
        self.rt.f32_to_bf16_ptr_dev(self.rt.device_ptr(x_dev), Int(in_rows.buf.unsafe_ptr()), total)
        var vel_rows = self.velocity_device(in_rows, image_ids, ctx, time)
        var out_act = DeviceActHandle()
        out_act.rows = vel_rows.rows
        out_act.cols = vel_rows.cols
        var out_n = out_act.numel()
        if self.rt.has_gpu() and out_n > 0:
            var slot = self.rt.gpu.value().alloc_bytes(out_n * 4)
            var dst_addr = Int(self.rt.gpu.value().ptr_bytes(slot))
            self.rt.bf16_to_f32_ptr_dev(Int(vel_rows.buf.unsafe_ptr()), dst_addr, out_n)
            out_act.slot = slot
            out_act.on_device = True
            return out_act^
        var host_v = vel_rows.host()
        out_act.host = host_v.f.copy()
        out_act.on_device = False
        return out_act^

    def euler_cfg_step_bf16_dev(
        mut self,
        mut dst: DeviceRows,
        vel_u: DeviceRows,
        vel_p: DeviceRows,
        n_elems: Int,
        guidance: Float32,
        dt: Float32,
        use_cfg: Bool,
    ) raises:
        """In-place BF16 CFG + Euler flow step on `Gen3dGpuRuntime` device buffers."""
        if n_elems <= 0:
            return
        var device = self._ctx()
        device.enqueue_function[_g3d_euler_cfg_step_bf16_kernel](
            dst.buf.unsafe_ptr(),
            vel_u.buf.unsafe_ptr(),
            vel_p.buf.unsafe_ptr(),
            Int32(n_elems),
            guidance,
            dt,
            Int32(1) if use_cfg else Int32(0),
            grid_dim=(n_elems + 255) // 256,
            block_dim=256,
        )
        self.rt.gpu_ops += 1

    def sample_flow_dev(
        mut self,
        x_init: DeviceActHandle,
        image_ids: Tensor,
        ctx: Tensor,
        steps: Int,
    ) raises -> DeviceActHandle:
        """100% GPU-resident multi-step Euler flow sampling over `DeviceActHandle` (zero per-step host sync, #084)."""
        var n_steps = max(1, steps)
        var dt = Float32(1.0) / Float32(n_steps)
        var n_img = x_init.rows
        var n_cols = x_init.cols
        var total = n_img * n_cols
        var device = self._ctx()
        var cur = DeviceRows.empty(device, n_img, n_cols)
        self.rt.f32_to_bf16_ptr_dev(self.rt.device_ptr(x_init), Int(cur.buf.unsafe_ptr()), total)
        for s in range(n_steps):
            var t = Float32(1.0) - Float32(s) * dt
            var vel = self.velocity_device(cur, image_ids, ctx, t)
            # Without guidance the kernel reads only the first velocity, so both arguments may name it.
            var velocity_addr = Int(vel.buf.unsafe_ptr())
            device.enqueue_function[_g3d_euler_cfg_step_bf16_kernel](
                cur.buf.unsafe_ptr(),
                G3D_BP(unsafe_from_address=velocity_addr), G3D_BP(unsafe_from_address=velocity_addr),
                Int32(total), Float32(1.0), -dt, Int32(0),
                grid_dim=(total + 255) // 256, block_dim=256,
            )
            _ = vel.buf.unsafe_ptr()  # keep the velocity alive until its step is queued
            self.rt.gpu_ops += 1
        var out_act = DeviceActHandle()
        out_act.rows = cur.rows
        out_act.cols = cur.cols
        if self.rt.has_gpu() and total > 0:
            var slot = self.rt.gpu.value().alloc_bytes(total * 4)
            var dst_addr = Int(self.rt.gpu.value().ptr_bytes(slot))
            self.rt.bf16_to_f32_ptr_dev(Int(cur.buf.unsafe_ptr()), dst_addr, total)
            out_act.slot = slot
            out_act.on_device = True
            return out_act^
        var host_x = cur.host()
        out_act.host = host_x.f.copy()
        out_act.on_device = False
        return out_act^

    def velocity(
        mut self, image: Tensor, image_ids: Tensor, ctx: Tensor, time: Float32
    ) raises -> Tensor:
        """Predict velocity for target and reference image tokens at one model time.
        """
        if (
            len(image.shape) != 2
            or image.shape[1] != 128
            or len(ctx.shape) != 2
            or ctx.shape[1] != self.context_width
            or image.shape[0] < 1
            or ctx.shape[0] < 1
            or image_ids.shape != [image.shape[0], 4]
        ):
            raise Error(
                "Expected [N,128] image tokens, [N,4] positions and compatible"
                " text tokens"
            )
        if (
            image.dtype != DT_F32
            or ctx.dtype != DT_F32
            or image_ids.dtype != DT_F32
            or len(image.f) != image.numel()
            or len(ctx.f) != ctx.numel()
            or len(image_ids.f) != image_ids.numel()
        ):
            raise Error("Invalid denoiser tensor storage")
        if self.can_run_device():
            var img_dev = DeviceRows.upload(self._ctx(), image)
            return self.velocity_device(img_dev, image_ids, ctx, time).host()
        var d = self.width // self.heads
        var txt_ids = Tensor.zeros([ctx.shape[0], 4])
        for i in range(ctx.shape[0]):
            txt_ids.f[4 * i + 3] = Float32(i)
        var txrot = _angles(txt_ids, d)
        var imrot = _angles(image_ids, d)
        var allrot = _rows(txrot, imrot)
        var time_emb = Tensor.zeros([1, 256])
        for j in range(128):
            var phase = _precision(time * 1000, self.bf16) * exp(
                -Float32(9.210340372) * Float32(j) / 128
            )
            time_emb.f[j] = _precision(cos(phase), self.bf16)
            time_emb.f[j + 128] = _precision(sin(phase), self.bf16)
        var vec = self._linear(time_emb, "time_in.in_layer", self.width)
        _silu(vec, self.bf16)
        vec = self._linear(vec, "time_in.out_layer", self.width)
        _silu(vec, self.bf16)
        var mi = self._linear(
            vec, "double_stream_modulation_img.lin", 6 * self.width
        )
        var mt = self._linear(
            vec, "double_stream_modulation_txt.lin", 6 * self.width
        )
        var ms = self._linear(
            vec, "single_stream_modulation.lin", 3 * self.width
        )
        var final_mod = self._linear(
            vec, "final_layer.adaLN_modulation.1", 2 * self.width
        )
        var img = self._linear(image, "img_in", self.width)
        var txt = self._linear(ctx, "txt_in", self.width)
        for i in range(self.double_depth):
            var key = "double_blocks." + String(i) + "."
            var qi = self._linear(
                _modulate(img, mi, 0, self.bf16),
                key + "img_attn.qkv",
                3 * self.width,
                True,
            )
            var qt = self._linear(
                _modulate(txt, mt, 0, self.bf16),
                key + "txt_attn.qkv",
                3 * self.width,
                True,
            )
            _prepare(
                qi,
                imrot,
                self.base,
                key + "img_attn.norm",
                self.heads,
                self.bf16,
            )
            _prepare(
                qt,
                txrot,
                self.base,
                key + "txt_attn.norm",
                self.heads,
                self.bf16,
            )
            var att = self._attention(_rows(qt, qi))
            self._double_res(
                img, _slice(att, txt.shape[0], img.shape[0]), mi, key + "img"
            )
            self._double_res(txt, _slice(att, 0, txt.shape[0]), mt, key + "txt")
        var both = _rows(txt, img)
        for i in range(self.single_depth):
            var key = "single_blocks." + String(i) + "."
            var h = self._linear(
                _modulate(both, ms, 0, self.bf16),
                key + "linear1",
                9 * self.width,
                True,
            )
            var qkv = _cols(h, 0, 3 * self.width)
            _prepare(
                qkv, allrot, self.base, key + "norm", self.heads, self.bf16
            )
            var a = self._attention(qkv)
            var mlp = _swiglu(h, 3 * self.width, self.bf16)
            var joint = Tensor.zeros([both.shape[0], 4 * self.width])
            for r in range(joint.shape[0]):
                for j in range(joint.shape[1]):
                    joint.f[r * joint.shape[1] + j] = (
                        a.f[r * self.width + j] if j
                        < self.width else mlp.f[
                            r * 3 * self.width + j - self.width
                        ]
                    )
            _residual(
                both,
                self._linear(joint, key + "linear2", self.width, True),
                ms,
                2,
                self.bf16,
            )
        return self._linear(
            _modulate(
                _slice(both, ctx.shape[0], image.shape[0]),
                final_mod,
                0,
                self.bf16,
            ),
            "final_layer.linear",
            128,
        )
