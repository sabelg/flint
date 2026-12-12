"""Shared float32 ViT attention and checkpoint-backed dense projection (GPU-accelerated via `GpuMatmul`)."""
from std.math import exp, sqrt
from flint.core.jobs import JobPool
from flint.ml.gpu import GpuMatmul, try_create_max_context
from flint.ml.ops import matmul_2d
from flint.ml.tensor import Tensor
from flint.ml.safetensors import SafeTensorWeights

comptime WIDTH = 1024
comptime HEAD_WIDTH = 64


def _hash_key(s: String) -> Int:
    var h: UInt64 = 14695981039346656037
    for b in s.as_bytes():
        h ^= UInt64(b)
        h *= UInt64(1099511628211)
    var v = Int(h & UInt64(0x3FFFFFFF))
    return v if v > 0 else 1


def _rotate(mut x: Tensor, rotations: Tensor):
    var prefix = x.shape[0] - rotations.shape[0]
    for row in range(prefix, x.shape[0]):
        var start = row * HEAD_WIDTH
        var phase = (row - prefix) * HEAD_WIDTH
        for j in range(HEAD_WIDTH // 2):
            var a = x.f[start + j]
            var b = x.f[start + 32 + j]
            var c = rotations.f[phase + j]
            var s = rotations.f[phase + 32 + j]
            x.f[start + j] = a * c - b * s
            x.f[start + 32 + j] = b * c + a * s


def _rotate_all_heads(mut x: Tensor, rotations: Tensor, width: Int, head_width: Int):
    """Apply 2D rotary embeddings in-place to every head of `[rows, width]`."""
    if len(rotations.f) == 0:
        return
    var rows = x.shape[0]
    var prefix = rows - rotations.shape[0]
    var heads = width // head_width
    var half = head_width // 2
    for row in range(prefix, rows):
        var phase = (row - prefix) * head_width
        for head in range(heads):
            var start = row * width + head * head_width
            for j in range(half):
                var a = x.f[start + j]
                var b = x.f[start + half + j]
                var c = rotations.f[phase + j]
                var s = rotations.f[phase + half + j]
                x.f[start + j] = a * c - b * s
                x.f[start + half + j] = b * c + a * s


def vision_attention_gpu(
    mut gm: GpuMatmul,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    rotations: Tensor,
) raises -> Tensor:
    """Fused multi-head ViT attention accelerated on `GpuMatmul.attention_dev` (zero per-head GEMM loops)."""
    var rows = q.shape[0]
    var width = q.shape[1]
    var head_w = HEAD_WIDTH if (width % HEAD_WIDTH == 0) else width
    var heads = max(1, width // head_w)
    var qr = q.copy()
    var kr = k.copy()
    if len(rotations.f) != 0 and head_w == HEAD_WIDTH:
        _rotate_all_heads(qr, rotations, width, head_w)
        _rotate_all_heads(kr, rotations, width, head_w)
    var total = rows * width
    var sq = gm.alloc(total)
    var sk = gm.alloc(total)
    var sv = gm.alloc(total)
    var so = gm.alloc(total)
    gm.upload(sq, qr.fptr(), total)
    gm.upload(sk, kr.fptr(), total)
    gm.upload(sv, v.fptr(), total)
    var scale = Float32(1.0) / sqrt(Float32(head_w))
    var ok = gm.attention_dev(gm.ptr(sq), gm.ptr(sk), gm.ptr(sv), gm.ptr(so), 1, rows, rows, heads, head_w, scale)
    var out = Tensor.zeros([rows, width])
    if ok:
        gm.download(so, out.fptr(), total)
    gm.release(so)
    gm.release(sv)
    gm.release(sk)
    gm.release(sq)
    if not ok:
        raise Error("vision_attention_gpu: head_w unsupported by attention_dev")
    return out^


def weighted_linear_gpu(
    mut gm: GpuMatmul,
    weights: SafeTensorWeights,
    x: Tensor,
    key: String,
    outputs: Int,
    bias: Bool = True,
) raises -> Tensor:
    """Checkpoint-backed dense projection `X @ W^T + bias` accelerated on `GpuMatmul`."""
    var rows = x.shape[0]
    var cols = x.shape[1]
    var w = weights.tensor(key + ".weight", [outputs, cols])
    var b = weights.tensor(key + ".bias", [outputs]) if bias else Tensor()
    var wkey = _hash_key(key + ".weight") * 4 + 1
    var bkey = _hash_key(key + ".bias") * 4 + 2
    var widx = gm.weight(wkey, w.fptr(), outputs, cols, True)
    var out = Tensor.zeros([rows, outputs])
    var sx = gm.alloc(rows * cols)
    var sy = gm.alloc(rows * outputs)
    gm.upload(sx, x.fptr(), rows * cols)
    var bptr = b.fptr() if bias else 0
    if rows >= 16 and cols >= 16 and outputs >= 16:
        gm.matmul_tc_dev_w(gm.ptr(sx), widx, gm.ptr(sy), bptr, bkey, rows, cols, outputs)
    else:
        gm.matmul_dev(gm.ptr(sx), widx, gm.ptr(sy), bptr, bkey, rows, cols, outputs)
    gm.download(sy, out.fptr(), rows * outputs)
    gm.release(sy)
    gm.release(sx)
    _ = w.fptr()
    _ = b.fptr()
    return out^


struct VisionGpuOps(Movable):
    """Persistent `GpuMatmul`-backed executor for ViT attention & linear projections with CPU fallback."""

    var gpu: Optional[GpuMatmul]
    var gpu_ops: Int
    var cpu_fallbacks: Int

    def __init__(out self, use_gpu: Bool = True):
        self.gpu = None
        self.gpu_ops = 0
        self.cpu_fallbacks = 0
        if use_gpu:
            var ctx_opt = try_create_max_context()
            if ctx_opt:
                try:
                    self.gpu = GpuMatmul.from_context(ctx_opt.value())
                except:
                    self.gpu = None

    def has_gpu(self) -> Bool:
        return Bool(self.gpu)

    def attention(mut self, mut pool: JobPool, q: Tensor, k: Tensor, v: Tensor, rotations: Tensor) -> Tensor:
        if self.gpu:
            try:
                var res = vision_attention_gpu(self.gpu.value(), q, k, v, rotations)
                self.gpu_ops += 1
                return res^
            except:
                pass
        self.cpu_fallbacks += 1
        return vision_attention(pool, q, k, v, rotations)

    def linear(
        mut self,
        weights: SafeTensorWeights,
        mut pool: JobPool,
        x: Tensor,
        key: String,
        outputs: Int,
        bias: Bool = True,
    ) raises -> Tensor:
        if self.gpu:
            try:
                var res = weighted_linear_gpu(self.gpu.value(), weights, x, key, outputs, bias)
                self.gpu_ops += 1
                return res^
            except:
                pass
        self.cpu_fallbacks += 1
        return weighted_linear(weights, pool, x, key, outputs, bias)


def vision_attention(mut pool: JobPool, q: Tensor, k: Tensor, v: Tensor, rotations: Tensor) -> Tensor:
    var rows = q.shape[0]
    var width = q.shape[1]
    var head_w = HEAD_WIDTH if (width % HEAD_WIDTH == 0) else width
    var result = Tensor.zeros([rows, width])
    var qh = Tensor.zeros([rows, head_w])
    var kh = Tensor.zeros([rows, head_w])
    var vh = Tensor.zeros([rows, head_w])
    # Bound the attention score buffer for a 1024px reference image.
    var tile = min(rows, 128)
    var scores = Tensor.zeros([tile, rows])
    var attended = Tensor.zeros([tile, head_w])
    var scale = Float32(1.0) / sqrt(Float32(head_w))
    for head in range(width // head_w):
        for row in range(rows):
            var src = row * width + head * head_w
            for j in range(head_w):
                var dst = row * head_w + j
                qh.f[dst] = q.f[src + j]
                kh.f[dst] = k.f[src + j]
                vh.f[dst] = v.f[src + j]
        if len(rotations.f) != 0 and head_w == HEAD_WIDTH:
            _rotate(qh, rotations)
            _rotate(kh, rotations)
        for first in range(0, rows, tile):
            var n = min(tile, rows - first)
            matmul_2d(
                pool,
                qh.fptr() + first * head_w * 4,
                kh.fptr(),
                scores.fptr(),
                0,
                n,
                head_w,
                rows,
                True,
            )
            for r in range(n):
                var base = r * rows
                var peak = scores.f[base]
                for j in range(1, rows):
                    peak = max(peak, scores.f[base + j])
                var total = Float32(0)
                for j in range(rows):
                    var value = exp((scores.f[base + j] - peak) * scale)
                    scores.f[base + j] = value
                    total += value
                for j in range(rows):
                    scores.f[base + j] /= total
            matmul_2d(pool, scores.fptr(), vh.fptr(), attended.fptr(), 0, n, rows, head_w, False)
            for r in range(n):
                for j in range(head_w):
                    result.f[(first + r) * width + head * head_w + j] = attended.f[r * head_w + j]
    return result^


def weighted_linear(
    weights: SafeTensorWeights, mut pool: JobPool, x: Tensor, key: String, outputs: Int, bias: Bool = True
) raises -> Tensor:
    var cols = x.shape[1]
    var w = weights.tensor(key + ".weight", [outputs, cols])
    var b = weights.tensor(key + ".bias", [outputs]) if bias else Tensor()
    var out = Tensor.zeros([x.shape[0], outputs])
    matmul_2d(pool, x.fptr(), w.fptr(), out.fptr(), b.fptr() if bias else 0, x.shape[0], cols, outputs, True)
    # Raw addresses passed to worker threads must remain live through their join.
    _ = w.fptr()
    _ = b.fptr()
    return out^
