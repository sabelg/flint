"""FP32 VAE convolutions and dense bottleneck attention on a MAX accelerator."""
from std.ffi import external_call
from std.math import exp, sqrt
from max.gpu import block_idx, block_dim, global_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import unsafe_stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from flint.platform.max_context import open_max_context
from max.gpu.primitives.warp import shuffle_xor
from flint.ml.tensor import Tensor
from flint.ml.safetensors import SafeTensorWeights


def _multiply[
    convolution: Bool, transpose_b: Bool, reflect: Bool = False
](
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    c: Pointer[Float32, MutAnyOrigin],
    bias: Pointer[Float32, MutAnyOrigin],
    m: Int32,
    n: Int32,
    channels: Int32,
    height: Int32,
    width: Int32,
    kernel: Int32,
    stride: Int32,
    start: Int32,
):
    var i = Int(global_idx.x)
    if i >= Int(m) * Int(n):
        return
    var row = i // Int(n)
    var col = i % Int(n)
    var ci = Int(channels)
    var padded = (ci + 7) // 8 * 8 if convolution else ci
    var sum = Float32(0)
    for tap in range(Int(kernel) * Int(kernel)):
        var src = Int(start) + row
        comptime if convolution:
            var pad = Int(kernel) // 2 if stride == 1 else 0
            var out_w = Int(width) // Int(stride)
            var y = row // out_w * Int(stride) + tap // Int(kernel) - pad
            var x = row % out_w * Int(stride) + tap % Int(kernel) - pad
            comptime if reflect:
                y = min(abs(y), 2 * Int(height) - 2 - y)
                x = min(abs(x), 2 * Int(width) - 2 - x)
            if y < 0 or x < 0 or y >= Int(height) or x >= Int(width):
                continue
            src = y * Int(width) + x
        for k in range(ci):
            var weight = ((col * Int(kernel) * Int(kernel) + tap) * padded + k) if transpose_b else (k * Int(n) + col)
            sum += a.unsafe_load(src * ci + k) * b.unsafe_load(weight)
    comptime if convolution:
        sum += bias.unsafe_load(col)
    c.unsafe_store(i, sum)


def _softmax(
    scores: Pointer[Float32, MutAnyOrigin], rows: Int32, columns: Int32
):
    var i = Int(global_idx.x)
    var row = i // 32
    var lane = i % 32
    if row >= Int(rows):
        return
    var base = row * Int(columns)
    var peak = -Float32.max
    for j in range(lane, Int(columns), 32):
        peak = max(peak, scores.unsafe_load(base + j))
    comptime for b in range(5):
        peak = max(peak, shuffle_xor(peak, UInt32(1 << b)))
    var total = Float32(0)
    for j in range(lane, Int(columns), 32):
        var p = exp(
            (scores.unsafe_load(base + j) - peak) * Float32(0.04419417382415922)
        )
        scores.unsafe_store(base + j, p)
        total += p
    comptime for b in range(5):
        total += shuffle_xor(total, UInt32(1 << b))
    for j in range(lane, Int(columns), 32):
        scores.unsafe_store(base + j, scores.unsafe_load(base + j) / total)


def _group_partials(
    x: Pointer[Float32, MutAnyOrigin],
    partials: Pointer[Float32, MutAnyOrigin],
    pixels: Int32,
    channels: Int32,
    pieces: Int32,
):
    var tid = Int(thread_idx.x)
    var piece = Int(block_idx.x)
    var group = Int(block_idx.y)
    var span = Int(channels) // 32
    # Center before squaring to retain small variations around a large offset.
    var first = piece * 512
    var origin = x.unsafe_load((first // span) * Int(channels) + group * span + first % span)
    var count = Float32(min(512, Int(pixels) * span - first))
    var total = Float32(0)
    var square = Float32(0)
    for j in range(4):
        var i = piece * 512 + tid + 128 * j
        if i < Int(pixels) * span:
            var v = Float32(
                x.unsafe_load(
                    (i // span) * Int(channels) + group * span + i % span
                )
            )
            v -= origin
            total += v
            square += v * v
    comptime for b in range(5):
        total += shuffle_xor(total, UInt32(1 << b))
        square += shuffle_xor(square, UInt32(1 << b))
    var sums = unsafe_stack_allocation[8, Float32, address_space=.shared]()
    if tid % 32 == 0:
        sums.unsafe_store(tid // 32, total)
        sums.unsafe_store(4 + tid // 32, square)
    barrier()
    if tid == 0:
        var off = (group * Int(pieces) + piece) * 2
        var delta = sums.unsafe_load(0) + sums.unsafe_load(1) + sums.unsafe_load(2) + sums.unsafe_load(3)
        var sq = sums.unsafe_load(4) + sums.unsafe_load(5) + sums.unsafe_load(6) + sums.unsafe_load(7)
        partials.unsafe_store(off, origin + delta / count)
        partials.unsafe_store(off + 1, max(Float32(0), sq - delta * (delta / count)))


def _group_scales(
    partials: Pointer[Float32, MutAnyOrigin],
    stats: Pointer[Float32, MutAnyOrigin],
    pieces: Int32,
    elements: Int64,
):
    var tid = Int(thread_idx.x)
    var group = Int(block_idx.x)
    var total = Float32(0)
    var square = Float32(0)
    var origin = partials.unsafe_load(group * Int(pieces) * 2)
    for j in range(tid, Int(pieces), 32):
        var i = (group * Int(pieces) + j) * 2
        var count = Float32(min(512, Int(elements) - j * 512))
        var delta = partials.unsafe_load(i) - origin
        total += count * delta
        square += partials.unsafe_load(i + 1) + count * delta * delta
    comptime for b in range(5):
        total += shuffle_xor(total, UInt32(1 << b))
        square += shuffle_xor(square, UInt32(1 << b))
    if tid == 0:
        var mean = total / Float32(elements)
        var variance = max(Float32(0), square / Float32(elements) - mean * mean)
        stats.unsafe_store(group, origin + mean)
        stats.unsafe_store(group + 32, Float32(1 / sqrt(variance + 1e-6)))


def _normalize_image(
    x: Pointer[Float32, MutAnyOrigin],
    stats: Pointer[Float32, MutAnyOrigin],
    gain: Pointer[Float32, MutAnyOrigin],
    bias: Pointer[Float32, MutAnyOrigin],
    count: Int64,
    channels: Int32,
    activate: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        var c = i % Int(channels)
        var g = c // (Int(channels) // 32)
        var v = (x.unsafe_load(i) - stats.unsafe_load(g)) * stats.unsafe_load(
            g + 32
        ) * gain.unsafe_load(c) + bias.unsafe_load(c)
        x.unsafe_store(i, v / (1 + exp(-v)) if activate != 0 else v)


struct UltraTexVaeGpu(Movable):
    var ctx: DeviceContext[]
    var names: Dict[String, Int]
    var kernels: List[DeviceBuffer[DType.float32]]
    var biases: List[DeviceBuffer[DType.float32]]

    def __init__(out self) raises:
        self.ctx = open_max_context()
        self.names = Dict[String, Int]()
        self.kernels = List[DeviceBuffer[DType.float32]]()
        self.biases = List[DeviceBuffer[DType.float32]]()

    def _upload(self, x: Tensor) raises -> DeviceBuffer[DType.float32]:
        var buf = self.ctx.enqueue_create_buffer[DType.float32](len(x.f))
        with buf.map_to_host() as host:
            _ = external_call["memcpy", Int](
                Int(host.unsafe_ptr()), x.fptr(), len(x.f) * 4
            )
        return buf^

    def _download(self, buf: DeviceBuffer[DType.float32], mut x: Tensor) raises:
        with buf.map_to_host() as host:
            _ = external_call["memcpy", Int](
                x.fptr(), Int(host.unsafe_ptr()), len(x.f) * 4
            )

    def conv[reflect: Bool = False](
        mut self,
        w: SafeTensorWeights,
        x: Tensor,
        key: String,
        co: Int,
        k: Int,
        stride: Int,
    ) raises -> Tensor:
        var ci = x.shape[2]
        var id = self.names.get(key, -1)
        if id < 0:
            var orig = w.tensor(key + ".weight", [co, ci, k, k])
            var padded = (ci + 7) // 8 * 8
            var packed = Tensor.zeros([co, k * k, padded])
            for c in range(co):
                for tap in range(k * k):
                    for j in range(ci):
                        packed.f[(c * k * k + tap) * padded + j] = orig.f[
                            (c * ci + j) * k * k + tap
                        ]
            id = len(self.kernels)
            self.kernels.append(self._upload(packed))
            self.biases.append(self._upload(w.tensor(key + ".bias", [co])))
            self.names[key] = id
        var h = x.shape[0]
        var width = x.shape[1]
        var rows = (h // stride) * (width // stride)
        var src = self._upload(x)
        var dst = self.ctx.enqueue_create_buffer[DType.float32](rows * co)
        self.ctx.enqueue_function[_multiply[True, True, reflect]](
            src.unsafe_ptr(),
            self.kernels[id].unsafe_ptr(),
            dst.unsafe_ptr(),
            self.biases[id].unsafe_ptr(),
            Int32(rows),
            Int32(co),
            Int32(ci),
            Int32(h),
            Int32(width),
            Int32(k),
            Int32(stride),
            Int32(0),
            grid_dim=(rows * co + 127) // 128,
            block_dim=128,
        )
        var result = Tensor.zeros([h // stride, width // stride, co])
        self._download(dst, result)
        return result^

    def group(
        self, w: SafeTensorWeights, var x: Tensor, key: String, activate: Bool
    ) raises -> Tensor:
        var channels = x.shape[2]
        var pixels = x.shape[0] * x.shape[1]
        var elements = len(x.f) // 32
        var pieces = (elements + 511) // 512
        var src = self._upload(x)
        var gain = self._upload(w.tensor(key + ".weight", [channels]))
        var bias = self._upload(w.tensor(key + ".bias", [channels]))
        var partials = self.ctx.enqueue_create_buffer[DType.float32](
            2 * 32 * pieces
        )
        var stats = self.ctx.enqueue_create_buffer[DType.float32](64)
        self.ctx.enqueue_function[_group_partials](
            src.unsafe_ptr(),
            partials.unsafe_ptr(),
            Int32(pixels),
            Int32(channels),
            Int32(pieces),
            grid_dim=(pieces, 32),
            block_dim=128,
        )
        self.ctx.enqueue_function[_group_scales](
            partials.unsafe_ptr(),
            stats.unsafe_ptr(),
            Int32(pieces),
            Int64(elements),
            grid_dim=32,
            block_dim=32,
        )
        self.ctx.enqueue_function[_normalize_image](
            src.unsafe_ptr(),
            stats.unsafe_ptr(),
            gain.unsafe_ptr(),
            bias.unsafe_ptr(),
            Int64(len(x.f)),
            Int32(channels),
            Int32(activate),
            grid_dim=(len(x.f) + 255) // 256,
            block_dim=256,
        )
        self._download(src, x)
        return x^

    def attention(self, q: Tensor, k: Tensor, v: Tensor) raises -> Tensor:
        var n = len(q.f) // 512
        var dq = self._upload(q)
        var dk = self._upload(k)
        var dv = self._upload(v)
        var tile = min(256, n)
        var scores = self.ctx.enqueue_create_buffer[DType.float32](tile * n)
        var dst = self.ctx.enqueue_create_buffer[DType.float32](n * 512)
        var unused_bias = self.ctx.enqueue_create_buffer[DType.float32](1)
        for first in range(0, n, tile):
            var m = min(tile, n - first)
            self.ctx.enqueue_function[_multiply[False, True]](
                dq.unsafe_ptr(),
                dk.unsafe_ptr(),
                scores.unsafe_ptr(),
                unused_bias.unsafe_ptr(),
                Int32(m),
                Int32(n),
                Int32(512),
                Int32(0),
                Int32(0),
                Int32(1),
                Int32(1),
                Int32(first),
                grid_dim=(m * n + 127) // 128,
                block_dim=128,
            )
            self.ctx.enqueue_function[_softmax](
                scores.unsafe_ptr(),
                Int32(m),
                Int32(n),
                grid_dim=(m + 3) // 4,
                block_dim=128,
            )
            self.ctx.enqueue_function[_multiply[False, False]](
                scores.unsafe_ptr(),
                dv.unsafe_ptr(),
                dst.unsafe_ptr().unsafe_offset(first * 512),
                unused_bias.unsafe_ptr(),
                Int32(m),
                Int32(512),
                Int32(n),
                Int32(0),
                Int32(0),
                Int32(1),
                Int32(1),
                Int32(0),
                grid_dim=(m * 512 + 127) // 128,
                block_dim=128,
            )
        var result = Tensor.zeros(q.shape.copy())
        self._download(dst, result)
        return result^
