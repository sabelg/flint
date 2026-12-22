"""Native inference for the pinned LLM2Vec Llama 3 Q4/128 text encoder used by Kimodo.

Zero-allocation steady-state execution via `KimodoTextScratch` (reusing hidden, norm, QKV,
attention, MLP, and deinterleaved row-projection buffers across all 32 Llama-3 Q4/128 layers)
with optional `use_gpu_q4` tiled INT4 GPU projection (`flint.ml.vk_interop` + `flint.ml.gpu`)
and clean fallback to zero-alloc CPU `JobPool` Q4 kernels.
"""
from std.ffi import external_call
from std.math import cos, exp, sin, sqrt
from flint.assets.json import parse_json
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.gpu import GpuMatmul, try_create_max_context
from flint.ml.tensor import fptr_at
from flint.ml.vk_interop import ExternalGpuDriver, INTEROP_MODE_NONE
from flint.platform.os import close_fd, open_read, read_bytes

# Layout of KitsuMate's model_int4_b128_fp32act_s64.onnx_data, rev 88361596.
comptime _EMBED = 1064960
comptime _LAYERS = 2102411264
comptime _STRIDE = 115867648
comptime _SIZE = _LAYERS + 32 * _STRIDE
comptime _Q4_GPU_TILE_N = 256


def _alpha(b: UInt8) -> Bool:
    return (b >= 65 and b <= 90) or (b >= 97 and b <= 122)


def _digit(b: UInt8) -> Bool:
    return b >= 48 and b <= 57


struct KimodoTokenizer(Movable):
    var vocab: Dict[String, Int]
    var merges: Dict[String, Int]

    def __init__(out self):
        """Constructs an empty unloaded `KimodoTokenizer` (`is_loaded() == False`)."""
        self.vocab = Dict[String, Int]()
        self.merges = Dict[String, Int]()

    def __init__(out self, path: String) raises:
        var doc = parse_json(read_bytes(path))
        var model = doc.object_get(doc.root, "model")
        var vocab = doc.object_get(model, "vocab")
        var merges = doc.object_get(model, "merges")
        if not doc.valid or vocab < 0 or merges < 0:
            raise Error("Invalid LLM2Vec tokenizer.json")
        self.vocab = Dict[String, Int]()
        self.merges = Dict[String, Int]()
        for i in range(len(doc.nodes[vocab].keys)):
            self.vocab[doc.nodes[vocab].keys[i]] = doc.integer(
                doc.nodes[vocab].children[i]
            )
        for i in range(doc.array_size(merges)):
            self.merges[doc.text(doc.at(merges, i))] = i

    def is_loaded(self) -> Bool:
        return len(self.vocab) > 0

    def encode(
        self, text: String, *, qwen: Bool = False, clip: Bool = False
    ) raises -> List[Int]:
        # English movement cues. Normalise spaces before Llama 3's word splitting.
        var b = List[UInt8]()
        for byte in text.as_bytes():
            if byte >= 127 or (
                byte < 32 and byte != 9 and byte != 10 and byte != 13
            ):
                raise Error("Use a printable English movement prompt")
            if byte <= 32:
                if len(b) and b[len(b) - 1] != 32:
                    b.append(32)
            else:
                b.append(byte)
        if len(b) and b[len(b) - 1] == 32:
            _ = b.pop()
        if not len(b) or len(b) > 1024:
            raise Error(
                "Expected a nonempty movement prompt of at most 1024 bytes"
            )
        var ids = List[Int]()
        if clip:
            ids.append(49406)
            for i in range(len(b)):
                if b[i] >= 65 and b[i] <= 90:
                    b[i] += 32
        elif not qwen:
            ids.append(128000)
        var i = 0
        while i < len(b):
            if clip and b[i] == 32:
                i += 1
                continue
            var start = i
            var contraction = False
            if b[i] == 39:
                for ending in ["re", "ve", "ll", "s", "t", "m", "d"]:
                    var end = i + 1 + ending.byte_length()
                    if (
                        end <= len(b)
                        and String(unsafe_from_utf8=b[i + 1 : end]).lower()
                        == ending
                    ):
                        i = end
                        contraction = True
                        break
            if not contraction:
                if (
                    not clip
                    and not _digit(b[i])
                    and not _alpha(b[i])
                    and i + 1 < len(b)
                    and _alpha(b[i + 1])
                ):
                    i += 1
                if _alpha(b[i]):
                    while i < len(b) and _alpha(b[i]):
                        i += 1
                elif _digit(b[i]):
                    while (
                        i < len(b)
                        and _digit(b[i])
                        and i - start < (1 if qwen or clip else 3)
                    ):
                        i += 1
                else:
                    i += 1
                    while (
                        i < len(b)
                        and b[i] != 32
                        and not _digit(b[i])
                        and not _alpha(b[i])
                    ):
                        i += 1
            var pieces = List[String]()
            for j in range(start, i):
                pieces.append(
                    "Ġ" if b[j] == 32 else String(unsafe_from_utf8=[b[j]])
                )
            if clip:
                pieces[len(pieces) - 1] += "</w>"
            while len(pieces) > 1:
                var best = -1
                var rank = 1 << 30
                for j in range(len(pieces) - 1):
                    var value = self.merges.get(
                        pieces[j] + " " + pieces[j + 1]
                    ).or_else(1 << 30)
                    if value < rank:
                        rank = value
                        best = j
                if best < 0:
                    break
                var merged = pieces[best] + pieces[best + 1]
                pieces[best] = merged^
                _ = pieces.pop(best + 1)
            for piece in pieces:
                var id = self.vocab.get(piece).or_else(-1)
                if id < 0 or id >= (
                    151936 if qwen else 49408 if clip else 128256
                ):
                    raise Error("Invalid text encoder vocabulary")
                ids.append(id)
        if clip:
            ids.append(49407)
        if len(ids) > (30 if qwen else 77 if clip else 64):
            raise Error("Prompt exceeds the text encoder window")
        return ids^


@fieldwise_init
struct _Projection(Copyable, Movable):
    var packed: Int
    var scales: Int
    var x: Int
    var y: Int
    var tokens: Int
    var k: Int
    var n: Int


def _project_rows(addr: Int, job: Int):
    var c = Pointer[_Projection, MutAnyOrigin](unsafe_from_address=addr)
    var weights = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=c[].packed)
    var blocks = c[].k // 128
    for row in range(job * 16, min(c[].n, (job + 1) * 16)):
        for t in range(c[].tokens):
            var total = SIMD[DType.float32, 8](0)
            for h in range(blocks):
                var w = weights.unsafe_offset((row * blocks + h) * 64)
                var x = fptr_at(c[].x).unsafe_offset(t * c[].k + h * 128)
                var dot = SIMD[DType.float32, 8](0)
                for u in range(0, 64, 8):
                    var packed = w.unsafe_load[width=8, alignment=1](u)
                    var lo = (packed & 15).cast[DType.float32]() - 8
                    var hi = (packed >> 4).cast[DType.float32]() - 8
                    dot += lo * x.unsafe_load[width=8, alignment=1](
                        u
                    ) + hi * x.unsafe_load[width=8, alignment=1](64 + u)
                total += (
                    dot * fptr_at(c[].scales)[unsafe_offset=row * blocks + h]
                )
            fptr_at(c[].y)[unsafe_offset=t * c[].n + row] = total.reduce_add()


struct KimodoTextScratch(Copyable, Movable):
    """Reusable zero-allocation scratch workspace for all 32 Llama-3 Q4/128 layers."""

    var max_tokens: Int
    var hidden: List[Float32]      # [max_tokens * 4096]
    var norm: List[Float32]        # [max_tokens * 4096]
    var q: List[Float32]           # [max_tokens * 4096]
    var k: List[Float32]           # [max_tokens * 1024]
    var v: List[Float32]           # [max_tokens * 1024]
    var attn: List[Float32]        # [max_tokens * 4096]
    var attn_scores: List[Float32] # [max_tokens]
    var proj: List[Float32]        # [max_tokens * 4096]
    var mlp_gate: List[Float32]    # [max_tokens * 14336]
    var mlp_up: List[Float32]      # [max_tokens * 14336]
    var ordered: List[Float32]     # [max_tokens * 14336] (covers k=4096 & k=14336)
    var gpu_w_tile: List[Float32]  # [14336 * _Q4_GPU_TILE_N] (lazy-allocated only when GPU Q4 active)
    var gpu_c_tile: List[Float32]  # [max_tokens * _Q4_GPU_TILE_N]
    var allocations: Int

    def __init__(out self, max_tokens: Int = 0):
        self.max_tokens = 0
        self.hidden = List[Float32]()
        self.norm = List[Float32]()
        self.q = List[Float32]()
        self.k = List[Float32]()
        self.v = List[Float32]()
        self.attn = List[Float32]()
        self.attn_scores = List[Float32]()
        self.proj = List[Float32]()
        self.mlp_gate = List[Float32]()
        self.mlp_up = List[Float32]()
        self.ordered = List[Float32]()
        self.gpu_w_tile = List[Float32]()
        self.gpu_c_tile = List[Float32]()
        self.allocations = 0
        if max_tokens > 0:
            self.ensure(max_tokens)

    def ensure(mut self, tokens: Int):
        """Pre-allocates or grows all layer scratch buffers once for up to `tokens` (<= 64)."""
        var need = max(1, min(64, tokens))
        if (
            need <= self.max_tokens
            and len(self.hidden) >= need * 4096
            and len(self.ordered) >= need * 14336
        ):
            return
        self.max_tokens = need
        self.hidden = List[Float32](length=need * 4096, fill=Float32(0.0))
        self.norm = List[Float32](length=need * 4096, fill=Float32(0.0))
        self.q = List[Float32](length=need * 4096, fill=Float32(0.0))
        self.k = List[Float32](length=need * 1024, fill=Float32(0.0))
        self.v = List[Float32](length=need * 1024, fill=Float32(0.0))
        self.attn = List[Float32](length=need * 4096, fill=Float32(0.0))
        self.attn_scores = List[Float32](length=need, fill=Float32(0.0))
        self.proj = List[Float32](length=need * 4096, fill=Float32(0.0))
        self.mlp_gate = List[Float32](length=need * 14336, fill=Float32(0.0))
        self.mlp_up = List[Float32](length=need * 14336, fill=Float32(0.0))
        self.ordered = List[Float32](length=need * 14336, fill=Float32(0.0))
        self.allocations += 1

    def ensure_gpu_tiles(mut self, tokens: Int, k: Int):
        """Lazily preallocates GPU tile staging buffers only when GPU Q4 dispatch is active."""
        var need_w = k * _Q4_GPU_TILE_N
        var need_c = max(1, tokens) * _Q4_GPU_TILE_N
        if len(self.gpu_w_tile) < need_w:
            self.gpu_w_tile = List[Float32](length=need_w, fill=Float32(0.0))
        if len(self.gpu_c_tile) < need_c:
            self.gpu_c_tile = List[Float32](length=need_c, fill=Float32(0.0))


def _deinterleave_into(x: List[Float32], mut ordered: List[Float32], count: Int):
    """Deinterleaves even/odd activations in-place into `ordered[0 .. count)` for Q4/128 nibbles."""
    var n_blocks = count // 128
    for block in range(n_blocks):
        var b = block * 128
        for j in range(64):
            ordered[b + j] = x[b + 2 * j]
            ordered[b + 64 + j] = x[b + 2 * j + 1]


def _project_rows_cpu_addr(
    mut pool: JobPool,
    packed_addr: Int,
    scales_addr: Int,
    ordered_addr: Int,
    out_addr: Int,
    tokens: Int,
    k: Int,
    n: Int,
):
    """Zero-allocation CPU Q4/128 row projection writing directly into `out_addr`."""
    var ctx = _Projection(
        packed_addr,
        scales_addr,
        ordered_addr,
        out_addr,
        tokens,
        k,
        n,
    )
    var jobs = (n + 15) // 16
    if pool.address != 0 and pool.workers > 0:
        run_parallel_ctx(pool, jobs, ctx, _project_rows)
    else:
        var ctx_addr = Int(Pointer(to=ctx))
        for j in range(jobs):
            _project_rows(ctx_addr, j)


def _project_rows_gpu_tiled_addr(
    mut gpu: GpuMatmul,
    mut a_slot: Int,
    mut w_slot: Int,
    mut c_slot: Int,
    mut scratch: KimodoTextScratch,
    packed_addr: Int,
    scales_addr: Int,
    ordered_addr: Int,
    out_addr: Int,
    tokens: Int,
    k: Int,
    n: Int,
) raises:
    """Tiled INT4/128 GPU projection via `GpuMatmul`, reusing `scratch.gpu_*_tile` buffers."""
    scratch.ensure_gpu_tiles(tokens, k)
    var a_elems = tokens * k
    var w_elems = k * _Q4_GPU_TILE_N
    var c_elems = tokens * _Q4_GPU_TILE_N
    if a_slot < 0:
        a_slot = gpu.alloc(max(64 * 14336, a_elems))
    if w_slot < 0:
        w_slot = gpu.alloc(max(14336 * _Q4_GPU_TILE_N, w_elems))
    if c_slot < 0:
        c_slot = gpu.alloc(max(64 * _Q4_GPU_TILE_N, c_elems))
    gpu.upload(a_slot, ordered_addr, a_elems)
    var pa = gpu.ptr(a_slot)
    var pw = gpu.ptr(w_slot)
    var pc = gpu.ptr(c_slot)
    var weights = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=packed_addr)
    var scales = fptr_at(scales_addr)
    var out_ptr = fptr_at(out_addr)
    var blocks = k // 128

    var row0 = 0
    while row0 < n:
        var tile_n = min(_Q4_GPU_TILE_N, n - row0)
        # Dequantize tile [tile_n, k] into transposed [k, tile_n] matching deinterleaved `ordered`
        for r in range(tile_n):
            var row = row0 + r
            for h in range(blocks):
                var w_ptr = weights.unsafe_offset((row * blocks + h) * 64)
                var sc = scales[unsafe_offset=row * blocks + h]
                var k_base = h * 128
                for u in range(64):
                    var pk = w_ptr.unsafe_load(u)
                    var lo = (Float32(Int(pk & 15)) - Float32(8.0)) * sc
                    var hi = (Float32(Int(pk >> 4)) - Float32(8.0)) * sc
                    scratch.gpu_w_tile[(k_base + u) * tile_n + r] = lo
                    scratch.gpu_w_tile[(k_base + 64 + u) * tile_n + r] = hi
        gpu.upload(w_slot, Int(scratch.gpu_w_tile.unsafe_ptr()), k * tile_n)
        gpu._launch_mm(pa, pw, pc, pc, False, tokens, k, tile_n)
        gpu.download(c_slot, Int(scratch.gpu_c_tile.unsafe_ptr()), tokens * tile_n)
        for t in range(tokens):
            var src_off = t * tile_n
            var dst_off = t * n + row0
            for r in range(tile_n):
                out_ptr[unsafe_offset=dst_off + r] = scratch.gpu_c_tile[src_off + r]
        row0 += tile_n


def _linear(
    mut pool: JobPool,
    base: Int,
    mut offset: Int,
    x: List[Float32],
    tokens: Int,
    k: Int,
    n: Int,
) -> List[Float32]:
    # Legacy allocating helper preserved for compatibility.
    var ordered = List[Float32](length=tokens * k, fill=Float32(0.0))
    _deinterleave_into(x, ordered, tokens * k)
    var out = List[Float32](length=tokens * n, fill=Float32(0.0))
    var scale = offset + n * k // 2
    _project_rows_cpu_addr(
        pool, base + offset, base + scale, Int(ordered.unsafe_ptr()), Int(out.unsafe_ptr()), tokens, k, n
    )
    _ = ordered[0]
    _ = out[0]
    offset = scale + (n * k // 128) * 4
    return out^


def _norm_into(
    x: List[Float32],
    mut out: List[Float32],
    weight: Int,
    tokens: Int,
    width: Int = 4096,
    epsilon: Float32 = 1e-5,
):
    """Zero-allocation RMSNorm writing `tokens * width` elements directly into `out`."""
    var wptr = fptr_at(weight)
    for t in range(tokens):
        var base = t * width
        var sum = Float32(0.0)
        for i in range(width):
            var v = x[base + i]
            sum += v * v
        var scale = Float32(1.0) / sqrt(sum / Float32(width) + epsilon)
        for i in range(width):
            out[base + i] = x[base + i] * scale * wptr[unsafe_offset=i]


def _norm(
    x: List[Float32], weight: Int, width: Int = 4096, epsilon: Float32 = 1e-5
) -> List[Float32]:
    var tokens = len(x) // width
    var out = List[Float32](length=len(x), fill=Float32(0.0))
    _norm_into(x, out, weight, tokens, width, epsilon)
    return out^


def _rope(
    mut x: List[Float32],
    heads: Int,
    tokens: Int,
    theta: Float32 = 500000,
    first: Int = 0,
):
    for t in range(tokens):
        for i in range(64):
            var angle = Float32(t + first) * theta ** (-Float32(i) / 64)
            var cs = cos(angle)
            var sn = sin(angle)
            for h in range(heads):
                var j = (t * heads + h) * 128 + i
                var a = x[j]
                var b = x[j + 64]
                x[j] = a * cs - b * sn
                x[j + 64] = b * cs + a * sn


def _attention_into(
    q: List[Float32],
    k: List[Float32],
    v: List[Float32],
    mut out: List[Float32],
    mut scores: List[Float32],
    tokens: Int,
):
    """Zero-allocation GQA bidirectional attention writing into preallocated `out` & `scores`."""
    var total = tokens * 4096
    for i in range(total):
        out[i] = Float32(0.0)
    var inv_sqrt_d = Float32(1.0) / sqrt(Float32(128.0))
    for t in range(tokens):
        for h in range(32):
            var dst = (t * 32 + h) * 128
            var peak = Float32(-1e30)
            for j in range(tokens):
                var src = (j * 8 + h // 4) * 128
                var dot = Float32(0.0)
                for d in range(128):
                    dot += q[dst + d] * k[src + d]
                var sc = dot * inv_sqrt_d
                scores[j] = sc
                if sc > peak:
                    peak = sc
            var denom = Float32(0.0)
            for j in range(tokens):
                var e = exp(scores[j] - peak)
                scores[j] = e
                denom += e
            var inv_denom = Float32(1.0) / denom
            for j in range(tokens):
                var src = (j * 8 + h // 4) * 128
                var w = scores[j] * inv_denom
                for d in range(128):
                    out[dst + d] += w * v[src + d]


def _attention(
    q: List[Float32], k: List[Float32], v: List[Float32], tokens: Int
) -> List[Float32]:
    var out = List[Float32](length=tokens * 4096, fill=Float32(0.0))
    var scores = List[Float32](length=tokens, fill=Float32(0.0))
    _attention_into(q, k, v, out, scores, tokens)
    return out^


struct KimodoTextEncoder(Movable):
    var address: Int
    var pool: JobPool
    var scratch: KimodoTextScratch
    var use_gpu_q4: Bool
    var gpu_q4_active: Bool
    var _gpu: Optional[GpuMatmul]
    var _gpu_a_slot: Int
    var _gpu_w_slot: Int
    var _gpu_c_slot: Int
    var gpu_q4_dispatches: Int
    var cpu_q4_dispatches: Int
    var encode_calls: Int

    def __init__(out self, use_gpu_q4: Bool = False):
        """Constructs an unloaded `KimodoTextEncoder` (`is_loaded() == False`)."""
        self.address = 0
        self.pool = JobPool()
        self.scratch = KimodoTextScratch()
        self.use_gpu_q4 = False
        self.gpu_q4_active = False
        self._gpu = None
        self._gpu_a_slot = -1
        self._gpu_w_slot = -1
        self._gpu_c_slot = -1
        self.gpu_q4_dispatches = 0
        self.cpu_q4_dispatches = 0
        self.encode_calls = 0
        if use_gpu_q4:
            _ = self.set_use_gpu_q4(True)

    def __init__(out self, path: String, use_gpu_q4: Bool = False) raises:
        self.address = 0
        self.pool = JobPool()
        self.scratch = KimodoTextScratch()
        self.use_gpu_q4 = False
        self.gpu_q4_active = False
        self._gpu = None
        self._gpu_a_slot = -1
        self._gpu_w_slot = -1
        self._gpu_c_slot = -1
        self.gpu_q4_dispatches = 0
        self.cpu_q4_dispatches = 0
        self.encode_calls = 0
        var fd = open_read(path)
        if fd < 0:
            raise Error("Missing Kimodo Q4 text weights: " + path)
        var size = Int(
            external_call["lseek", Int64](Int32(fd), Int64(0), Int32(2))
        )
        if size != _SIZE:
            close_fd(fd)
            raise Error("Unexpected size for pinned Kimodo Q4 text weights")
        var addr = external_call["mmap", Int](
            Int(0), Int64(size), Int32(1), Int32(2), Int32(fd), Int64(0)
        )
        close_fd(fd)
        if addr == -1 or addr == 0:
            raise Error("Could not map Kimodo Q4 weights")
        self.address = addr
        _ = self.pool.start(default_worker_count())
        if use_gpu_q4:
            _ = self.set_use_gpu_q4(True)

    def __deinit__(deinit self):
        if self.address:
            _ = external_call["munmap", Int32](self.address, Int64(_SIZE))

    def is_loaded(self) -> Bool:
        return self.address != 0

    def ensure_scratch(mut self, tokens: Int):
        """Pre-allocates reusable `KimodoTextScratch` workspace for up to `tokens` (<= 64)."""
        self.scratch.ensure(tokens)

    def set_use_gpu_q4(mut self, enable: Bool) -> Bool:
        """Enables optional GPU tiled INT4 projection via `vk_interop` / MAX GPU when a GPU
        device is present; returns True if GPU Q4 is active, else cleanly falls back to CPU Q4."""
        self.use_gpu_q4 = enable
        if not enable:
            self.gpu_q4_active = False
            return False
        if self.gpu_q4_active and self._gpu:
            return True
        var drv = ExternalGpuDriver.probe()
        if drv.backend_mode != INTEROP_MODE_NONE:
            var ctx_opt = try_create_max_context()
            if ctx_opt:
                try:
                    self._gpu = GpuMatmul.from_context(ctx_opt.value())
                    self._gpu_a_slot = -1
                    self._gpu_w_slot = -1
                    self._gpu_c_slot = -1
                    self.gpu_q4_active = True
                    return True
                except:
                    self._gpu = None
                    self.gpu_q4_active = False
                    return False
        self.gpu_q4_active = False
        return False

    def _project_ordered_addr(
        mut self,
        packed_addr: Int,
        scales_addr: Int,
        out_addr: Int,
        tokens: Int,
        k: Int,
        n: Int,
    ):
        """Dispatches a Q4/128 projection reading pre-deinterleaved `self.scratch.ordered`
        into `out_addr`, using GPU tiled Q4 when active and falling back cleanly
        to zero-alloc CPU `JobPool` Q4."""
        var ord_addr = Int(self.scratch.ordered.unsafe_ptr())
        if self.use_gpu_q4 and self.gpu_q4_active and self._gpu:
            try:
                _project_rows_gpu_tiled_addr(
                    self._gpu.value(),
                    self._gpu_a_slot,
                    self._gpu_w_slot,
                    self._gpu_c_slot,
                    self.scratch,
                    packed_addr,
                    scales_addr,
                    ord_addr,
                    out_addr,
                    tokens,
                    k,
                    n,
                )
                self.gpu_q4_dispatches += 1
                return
            except:
                self.gpu_q4_active = False
        _project_rows_cpu_addr(
            self.pool,
            packed_addr,
            scales_addr,
            ord_addr,
            out_addr,
            tokens,
            k,
            n,
        )
        self.cpu_q4_dispatches += 1

    def run_q4_linear_scratch(
        mut self,
        packed_addr: Int,
        scales_addr: Int,
        x: List[Float32],
        mut out: List[Float32],
        tokens: Int,
        k: Int,
        n: Int,
    ):
        """Public zero-alloc Q4/128 linear projection helper reusing `self.scratch.ordered`."""
        self.scratch.ensure(tokens)
        if len(out) < tokens * n:
            out.resize(tokens * n, Float32(0.0))
        _deinterleave_into(x, self.scratch.ordered, tokens * k)
        self._project_ordered_addr(packed_addr, scales_addr, Int(out.unsafe_ptr()), tokens, k, n)
        _ = out[0]

    def _linear_scratch_ordered(
        mut self,
        mut offset: Int,
        dst_kind: Int,  # 0=q, 1=k, 2=v, 3=proj, 4=mlp_gate, 5=mlp_up
        tokens: Int,
        k: Int,
        n: Int,
    ):
        var packed_addr = self.address + offset
        var scale_off = offset + n * k // 2
        var scales_addr = self.address + scale_off
        var out_addr: Int
        if dst_kind == 0:
            out_addr = Int(self.scratch.q.unsafe_ptr())
        elif dst_kind == 1:
            out_addr = Int(self.scratch.k.unsafe_ptr())
        elif dst_kind == 2:
            out_addr = Int(self.scratch.v.unsafe_ptr())
        elif dst_kind == 3:
            out_addr = Int(self.scratch.proj.unsafe_ptr())
        elif dst_kind == 4:
            out_addr = Int(self.scratch.mlp_gate.unsafe_ptr())
        else:
            out_addr = Int(self.scratch.mlp_up.unsafe_ptr())
        self._project_ordered_addr(packed_addr, scales_addr, out_addr, tokens, k, n)
        offset = scale_off + (n * k // 128) * 4

    def encode_sequence_into(mut self, ids: List[Int], mut seq_out: List[Float32]) raises:
        """Zero-allocation steady-state 32-layer Llama-3 Q4/128 encoder writing
        `[(len(ids) - 1) * 4096]` unpooled per-token hidden states into `seq_out`."""
        if self.address == 0:
            raise Error("KimodoTextEncoder weights not loaded")
        var n = len(ids)
        if n < 2 or n > 64 or ids[0] != 128000:
            raise Error("Invalid LLM2Vec token sequence")
        self.scratch.ensure(n)
        var n_hid = n * 4096
        var n_mlp = n * 14336
        for t in range(n):
            var id = ids[t]
            if id < 0 or id >= 128256:
                raise Error("Token outside LLM2Vec vocabulary")
            var row = fptr_at(self.address + _EMBED + id * 4096 * 4)
            var dst = t * 4096
            for i in range(4096):
                self.scratch.hidden[dst + i] = row[unsafe_offset=i]

        for layer in range(32):
            var offset = _LAYERS + layer * _STRIDE
            _norm_into(self.scratch.hidden, self.scratch.norm, self.address + layer * 32768, n)
            _deinterleave_into(self.scratch.norm, self.scratch.ordered, n_hid)
            self._linear_scratch_ordered(offset, 0, n, 4096, 4096)  # Q
            self._linear_scratch_ordered(offset, 1, n, 4096, 1024)  # K
            self._linear_scratch_ordered(offset, 2, n, 4096, 1024)  # V
            _rope(self.scratch.q, 32, n)
            _rope(self.scratch.k, 8, n)
            _attention_into(
                self.scratch.q,
                self.scratch.k,
                self.scratch.v,
                self.scratch.attn,
                self.scratch.attn_scores,
                n,
            )
            _deinterleave_into(self.scratch.attn, self.scratch.ordered, n_hid)
            self._linear_scratch_ordered(offset, 3, n, 4096, 4096)  # O proj
            for i in range(n_hid):
                self.scratch.hidden[i] += self.scratch.proj[i]

            _norm_into(self.scratch.hidden, self.scratch.norm, self.address + layer * 32768 + 16384, n)
            _deinterleave_into(self.scratch.norm, self.scratch.ordered, n_hid)
            self._linear_scratch_ordered(offset, 4, n, 4096, 14336)  # gate
            self._linear_scratch_ordered(offset, 5, n, 4096, 14336)  # up
            for i in range(n_mlp):
                var g = self.scratch.mlp_gate[i]
                self.scratch.mlp_up[i] *= g / (Float32(1.0) + exp(-g))
            _deinterleave_into(self.scratch.mlp_up, self.scratch.ordered, n_mlp)
            self._linear_scratch_ordered(offset, 3, n, 14336, 4096)  # down
            for i in range(n_hid):
                self.scratch.hidden[i] += self.scratch.proj[i]

        _norm_into(self.scratch.hidden, self.scratch.norm, self.address + 1048576, n)
        var n_out = (n - 1) * 4096
        if len(seq_out) != n_out:
            seq_out.resize(n_out, Float32(0.0))
        for t in range(1, n):
            var src_base = t * 4096
            var dst_base = (t - 1) * 4096
            for i in range(4096):
                seq_out[dst_base + i] = self.scratch.norm[src_base + i]
        self.encode_calls += 1

    def encode_sequence(mut self, ids: List[Int]) raises -> List[Float32]:
        """Encodes BOS-prefixed LLM2Vec token IDs into unpooled `[(len(ids) - 1) * 4096]`
        per-token hidden states for multi-token Kimodo conditioning using zero-alloc layer scratch."""
        var seq = List[Float32](length=max(0, len(ids) - 1) * 4096, fill=Float32(0.0))
        self.encode_sequence_into(ids, seq)
        return seq^

    def encode(mut self, ids: List[Int]) raises -> List[Float32]:
        var seq = self.encode_sequence(ids)
        var n_tok = len(seq) // 4096
        var pooled = List[Float32](length=4096, fill=0)
        if n_tok <= 0:
            return pooled^
        var inv_n = Float32(1.0) / Float32(n_tok)
        for t in range(n_tok):
            var base = t * 4096
            for i in range(4096):
                pooled[i] += seq[base + i] * inv_n
        return pooled^
