"""BF16 checkpoint projections and attention shared by the LTX-Video 2B models."""
from std.math import cos, exp, log, sin, sqrt, tanh
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor
from flint.ml.ultratex_gpu import UltraTexGpu
from flint.ml.gpu import GpuMatmul


@always_inline
def bf(x: Float32) -> Float32:
    return Float32(BFloat16(x))


struct LtxWeights(Movable):
    var model: SafeTensorWeights
    var gpu: UltraTexGpu
    var attention_gpu: Optional[GpuMatmul]

    def __init__(out self, path: String) raises:
        self.model = SafeTensorWeights(path, 16 << 30)
        self.gpu = UltraTexGpu()
        self.attention_gpu = None

    def video_attention(mut self, q: Tensor, k: Tensor, v: Tensor) raises -> Tensor:
        if q.shape[0] < 512:
            return attend(q, k, v, Tensor())
        if not self.attention_gpu:
            self.attention_gpu = GpuMatmul.from_context(self.gpu.ctx)
        var result = Tensor.zeros(q.shape.copy())
        _ = self.attention_gpu.value().attention(
            q.fptr(), k.fptr(), v.fptr(), result.fptr(), 1, q.shape[0], k.shape[0], q.shape[1] // 64, 64, 0.125
        )
        for i in range(len(result.f)):
            result.f[i] = bf(result.f[i])
        return result^

    def linear(
        mut self, x: Tensor, key: String, width: Int, bias: Bool = True
    ) raises -> Tensor:
        var y = self.gpu.linear(self.model, x, key, width)
        if bias:
            var b = self.model.tensor(key + ".bias", [width])
            for i in range(len(y.f)):
                y.f[i] = bf(y.f[i] + b.f[i % width])
        else:
            for i in range(len(y.f)):
                y.f[i] = bf(y.f[i])
        return y^

    def time_embedding(
        mut self, t: Float32, key: String, width: Int
    ) raises -> Tensor:
        var x = Tensor.zeros([1, 256])
        for i in range(128):
            var phase = t * exp(-log(Float32(10000)) * Float32(i) / 128)
            x.f[i] = bf(cos(phase))
            x.f[i + 128] = bf(sin(phase))
        var hidden = self.linear(x, key + ".linear_1", width)
        silu(hidden)
        return self.linear(hidden, key + ".linear_2", width)


def silu(mut x: Tensor):
    for i in range(len(x.f)):
        var v = x.f[i]
        x.f[i] = bf(v / (1 + exp(-v)))


def gelu(mut x: Tensor):
    for i in range(len(x.f)):
        var v = x.f[i]
        x.f[i] = bf(
            0.5 * v * (1 + tanh(0.7978845608 * (v + 0.044715 * v * v * v)))
        )


def normalize(
    x: Tensor, weight: Tensor, eps: Float32, center: Bool = False
) -> Tensor:
    var y = Tensor.zeros(x.shape.copy())
    var width = x.shape[1]
    for r in range(x.shape[0]):
        var base = r * width
        var mean = Float32(0)
        if center:
            for c in range(width):
                mean += x.f[base + c]
            mean /= Float32(width)
        var ss = Float32(0)
        for c in range(width):
            var v = x.f[base + c] - mean
            ss += v * v
        var inv = 1 / sqrt(ss / Float32(width) + eps)
        for c in range(width):
            var v = bf((x.f[base + c] - mean) * inv)
            y.f[base + c] = bf(v * weight.f[c]) if len(weight.f) else v
    return y^


def add(mut x: Tensor, y: Tensor):
    for i in range(len(x.f)):
        x.f[i] = bf(x.f[i] + y.f[i])


def attend(q: Tensor, k: Tensor, v: Tensor, bias: Tensor) -> Tensor:
    var width = q.shape[1]
    var count = k.shape[0]
    var heads = width // 64
    var y = Tensor.zeros(q.shape.copy())
    var scores = List[Float32](length=count, fill=0)
    for r in range(q.shape[0]):
        for h in range(heads):
            var at = r * width + h * 64
            var peak = -Float32.MAX
            for s in range(count):
                var start = s * width + h * 64
                var dot = Float32(0)
                for c in range(64):
                    dot += q.f[at + c] * k.f[start + c]
                scores[s] = (
                    bf(dot)
                    + bias.f[(r * count + s) * heads + h] if len(
                        bias.f
                    ) else dot
                    * 0.125
                )
                peak = max(peak, scores[s])
            var total = Float32(0)
            for s in range(count):
                scores[s] = exp(scores[s] - peak)
                total += scores[s]
            for s in range(count):
                var prob = scores[s] / total
                if len(bias.f):
                    prob = bf(prob)
                for c in range(64):
                    y.f[at + c] += prob * v.f[s * width + h * 64 + c]
            for c in range(64):
                y.f[at + c] = bf(y.f[at + c])
    return y^


def modulate(mut x: Tensor, table: Tensor, shift: Int, scale: Int):
    var width = x.shape[1]
    for i in range(len(x.f)):
        var c = i % width
        x.f[i] = bf(
            bf(x.f[i] * bf(1 + table.f[scale * width + c]))
            + table.f[shift * width + c]
        )


def gate_add(mut x: Tensor, delta: Tensor, table: Tensor, row: Int):
    var width = x.shape[1]
    for i in range(len(x.f)):
        x.f[i] = bf(x.f[i] + bf(delta.f[i] * table.f[row * width + i % width]))
