"""Single-sample sparse structure decoder for Microsoft's TRELLIS.2-4B.

The checkpoint uses NCDHW layout, channel LayerNorm and 3D pixel shuffle.
The batch dimension (always one) is omitted from Flint tensors.
"""

from std.memory import bitcast
from std.math import exp, sqrt
from max.gpu import global_idx
from flint.ml.gpu import FP, GpuMatmul, try_create_max_context
from flint.ml.safetensors import SafeTensorWeights
from flint.core.jobs import JobPool
from flint.ml.ops import matmul_2d
from flint.ml.tensor import DT_I32, Tensor
from flint.platform.os import file_size, read_bytes


def _trellis_im2col_gpu_kernel(
    x: FP,
    patches: FP,
    c_i: Int32,
    edge_i: Int32,
    first_i: Int32,
    n_i: Int32,
):
    """3x3x3 NCDHW im2col gather kernel producing `patches[c*27, n]` on MAX GPU."""
    var idx = Int(global_idx.x)
    var c = Int(c_i)
    var n = Int(n_i)
    var k = c * 27
    var total = k * n
    if idx >= total:
        return
    var row = idx // n
    var j = idx % n
    var ch = row // 27
    var tap = row % 27
    var edge = Int(edge_i)
    var plane = edge * edge
    var sites = plane * edge
    var p = Int(first_i) + j
    var z = p // plane + (tap // 9 - 1)
    var h = (p // edge) % edge + ((tap // 3) % 3 - 1)
    var w = p % edge + (tap % 3 - 1)
    var v = Float32(0.0)
    if z >= 0 and z < edge and h >= 0 and h < edge and w >= 0 and w < edge:
        var source = (z * edge + h) * edge + w
        v = x.unsafe_offset(ch * sites + source).unsafe_load()
    patches.unsafe_offset(idx).unsafe_store(v)


def _trellis_bias_scatter_gpu_kernel(
    product: FP,
    bias: FP,
    y: FP,
    channels_i: Int32,
    sites_i: Int32,
    first_i: Int32,
    n_i: Int32,
    half_flag: Int32,
):
    """Add bias and scatter `[channels, n]` tile into NCDHW `y[channels, sites]` with optional F16 round."""
    var idx = Int(global_idx.x)
    var channels = Int(channels_i)
    var n = Int(n_i)
    if idx >= channels * n:
        return
    var ch = idx // n
    var j = idx % n
    var v = product.unsafe_offset(idx).unsafe_load() + bias.unsafe_offset(ch).unsafe_load()
    if half_flag != 0:
        v = Float32(Float16(v))
    y.unsafe_offset(ch * Int(sites_i) + Int(first_i) + j).unsafe_store(v)


def _trellis_norm_silu_gpu_kernel(
    x: FP,
    scale: FP,
    bias: FP,
    y: FP,
    c_i: Int32,
    sites_i: Int32,
    half_flag: Int32,
):
    """Per-voxel channel LayerNorm + SiLU across NCDHW `x[c, sites]` on MAX GPU."""
    var p = Int(global_idx.x)
    var sites = Int(sites_i)
    if p >= sites:
        return
    var c = Int(c_i)
    var mean = Float32(0.0)
    for ch in range(c):
        mean += x.unsafe_offset(ch * sites + p).unsafe_load()
    mean /= Float32(c)
    var variance = Float32(0.0)
    for ch in range(c):
        var centered = x.unsafe_offset(ch * sites + p).unsafe_load() - mean
        variance += centered * centered
    var inv = Float32(1.0) / sqrt(variance / Float32(c) + Float32(1.0e-5))
    for ch in range(c):
        var off = ch * sites + p
        var v = (x.unsafe_offset(off).unsafe_load() - mean) * inv * scale.unsafe_offset(ch).unsafe_load() + bias.unsafe_offset(ch).unsafe_load()
        if half_flag != 0:
            v = Float32(Float16(v))
        v = v / (Float32(1.0) + exp(-v))
        if half_flag != 0:
            v = Float32(Float16(v))
        y.unsafe_offset(off).unsafe_store(v)


def _trellis_shuffle_2x_gpu_kernel(
    x: FP,
    y: FP,
    c_i: Int32,
    edge_i: Int32,
):
    """3D pixel shuffle `2x` from `[8*c, edge^3]` to `[c, (2*edge)^3]` on MAX GPU."""
    var idx = Int(global_idx.x)
    var c = Int(c_i)
    var edge = Int(edge_i)
    var out_edge = edge * 2
    var out_sites = out_edge * out_edge * out_edge
    if idx >= c * out_sites:
        return
    var ch = idx // out_sites
    var rem = idx % out_sites
    var oz = rem // (out_edge * out_edge)
    var oh = (rem // out_edge) % out_edge
    var ow = rem % out_edge
    var z = oz // 2
    var dz = oz % 2
    var h = oh // 2
    var dy = oh % 2
    var w = ow // 2
    var dx = ow % 2
    var src_ch = ((ch * 2 + dz) * 2 + dy) * 2 + dx
    var src_off = ((src_ch * edge + z) * edge + h) * edge + w
    y.unsafe_offset(idx).unsafe_store(x.unsafe_offset(src_off).unsafe_load())


def _trellis_res_add_half_gpu_kernel(y: FP, x: FP, n_i: Int32):
    var idx = Int(global_idx.x)
    if idx < Int(n_i):
        var v = y.unsafe_offset(idx).unsafe_load() + x.unsafe_offset(idx).unsafe_load()
        y.unsafe_offset(idx).unsafe_store(Float32(Float16(v)))


struct TrellisStructureDecoder(Movable):
    var weights: SafeTensorWeights
    var gpu: Optional[GpuMatmul]
    var weight_key_seq: Int

    def __init__(out self, path: String, use_gpu: Bool = True) raises:
        self.weights = SafeTensorWeights(path, 256 << 20)
        self.gpu = None
        self.weight_key_seq = 1
        if use_gpu:
            var ctx_opt = try_create_max_context()
            if ctx_opt:
                try:
                    self.gpu = GpuMatmul.from_context(ctx_opt.value())
                except:
                    self.gpu = None

    def _conv(mut self, mut pool: JobPool, x: Tensor, name: String, channels: Int, half: Bool) raises -> Tensor:
        var c = x.shape[0]
        var edge = x.shape[1]
        var plane = edge * edge
        var sites = plane * edge
        var weights = self.weights.tensor(name + ".weight", [channels, c, 3, 3, 3])
        var bias = self.weights.tensor(name + ".bias", [channels])
        var y = Tensor.zeros([channels, edge, edge, edge])
        var k = c * 27
        if self.gpu:
            try:
                ref gm = self.gpu.value()
                var tile = min(sites, 512)
                var sx = gm.alloc(c * sites)
                var sp = gm.alloc(k * tile)
                var sprod = gm.alloc(channels * tile)
                var sy = gm.alloc(channels * sites)
                var sb = gm.alloc(channels)
                gm.upload(sx, x.fptr(), c * sites)
                gm.upload(sb, bias.fptr(), channels)
                var wkey = self.weight_key_seq
                self.weight_key_seq += 1
                var widx = gm.weight(wkey, weights.fptr(), channels, k, False)
                var px = gm.ptr(sx)
                var pp = gm.ptr(sp)
                var pprod = gm.ptr(sprod)
                var py = gm.ptr(sy)
                var pb = gm.ptr(sb)
                for first in range(0, sites, tile):
                    var n = min(tile, sites - first)
                    var im_total = k * n
                    gm.ctx.enqueue_function[_trellis_im2col_gpu_kernel](
                        px, pp, Int32(c), Int32(edge), Int32(first), Int32(n),
                        grid_dim=(im_total + 127) // 128, block_dim=128,
                    )
                    # [channels, k] @ [k, n] -> [channels, n] using transposed launch via weight [k, n] or matmul_tc_dev
                    gm.matmul_tc_dev[False](gm.wptr(widx), pp, pprod, pb, False, channels, k, n)
                    var sc_total = channels * n
                    gm.ctx.enqueue_function[_trellis_bias_scatter_gpu_kernel](
                        pprod, pb, py, Int32(channels), Int32(sites), Int32(first), Int32(n),
                        Int32(1 if half else 0),
                        grid_dim=(sc_total + 127) // 128, block_dim=128,
                    )
                gm.download(sy, y.fptr(), channels * sites)
                gm.release(sb)
                gm.release(sy)
                gm.release(sprod)
                gm.release(sp)
                gm.release(sx)
                return y^
            except:
                pass
        # Bound im2col memory independently of the number of voxels.
        var tile = min(sites, 256)
        var patches = List[Float32](length=tile * k, fill=0)
        var product = List[Float32](length=tile * channels, fill=0)
        for first in range(0, sites, tile):
            var n = min(tile, sites - first)
            for tap in range(27):
                var dz = tap // 9 - 1
                var dy = (tap // 3) % 3 - 1
                var dx = tap % 3 - 1
                for j in range(n):
                    var p = first + j
                    var z = p // plane + dz
                    var h = (p // edge) % edge + dy
                    var w = p % edge + dx
                    var inside = (z >= 0 and z < edge and h >= 0 and h < edge and w >= 0 and w < edge)
                    var source = (z * edge + h) * edge + w
                    for ch in range(c):
                        patches[(ch * 27 + tap) * n + j] = x.fget(ch * sites + source) if inside else Float32(0)
            matmul_2d(pool, weights.fptr(), Int(patches.unsafe_ptr()), Int(product.unsafe_ptr()),
                      0, channels, k, n, False)
            for ch in range(channels):
                for j in range(n):
                    var v = product[ch * n + j] + bias.f[ch]
                    y.f[ch * sites + first + j] = Float32(Float16(v)) if half else v
        return y^

    def _norm_silu(mut self, x: Tensor, name: String, half: Bool) raises -> Tensor:
        var c = x.shape[0]
        var sites = x.numel() // c
        var scale = self.weights.tensor(name + ".weight", [c])
        var bias = self.weights.tensor(name + ".bias", [c])
        var y = Tensor.zeros(x.shape.copy())
        if self.gpu:
            try:
                ref gm = self.gpu.value()
                var total = c * sites
                var sx = gm.alloc(total)
                var ss = gm.alloc(c)
                var sb = gm.alloc(c)
                var sy = gm.alloc(total)
                gm.upload(sx, x.fptr(), total)
                gm.upload(ss, scale.fptr(), c)
                gm.upload(sb, bias.fptr(), c)
                gm.ctx.enqueue_function[_trellis_norm_silu_gpu_kernel](
                    gm.ptr(sx), gm.ptr(ss), gm.ptr(sb), gm.ptr(sy),
                    Int32(c), Int32(sites), Int32(1 if half else 0),
                    grid_dim=(sites + 127) // 128, block_dim=128,
                )
                gm.download(sy, y.fptr(), total)
                gm.release(sy)
                gm.release(sb)
                gm.release(ss)
                gm.release(sx)
                return y^
            except:
                pass
        for p in range(sites):
            var mean = Float32(0)
            for ch in range(c):
                mean += x.f[ch * sites + p]
            mean /= Float32(c)
            var variance = Float32(0)
            for ch in range(c):
                var centered = x.f[ch * sites + p] - mean
                variance += centered * centered
            var inv = 1 / sqrt(variance / Float32(c) + Float32(1e-5))
            for ch in range(c):
                var idx = ch * sites + p
                var v = (x.f[idx] - mean) * inv * scale.f[ch] + bias.f[ch]
                if half:
                    v = Float32(Float16(v))
                v = v / (1 + exp(-v))
                y.f[idx] = Float32(Float16(v)) if half else v
        return y^

    def _shuffle_2x_exec(mut self, x: Tensor) -> Tensor:
        if self.gpu:
            try:
                ref gm = self.gpu.value()
                var c = x.shape[0] // 8
                var edge = x.shape[1]
                var out_edge = edge * 2
                var total = c * out_edge * out_edge * out_edge
                var y = Tensor.zeros([c, out_edge, out_edge, out_edge])
                var sx = gm.alloc(total)
                var sy = gm.alloc(total)
                gm.upload(sx, x.fptr(), total)
                gm.ctx.enqueue_function[_trellis_shuffle_2x_gpu_kernel](
                    gm.ptr(sx), gm.ptr(sy), Int32(c), Int32(edge),
                    grid_dim=(total + 127) // 128, block_dim=128,
                )
                gm.download(sy, y.fptr(), total)
                gm.release(sy)
                gm.release(sx)
                return y^
            except:
                pass
        return _shuffle_2x(x)

    def _residual(mut self, mut pool: JobPool, x: Tensor, name: String) raises -> Tensor:
        var h = self._conv(pool, self._norm_silu(x, name + ".norm1", True), name + ".conv1", x.shape[0], True)
        var y = self._conv(pool, self._norm_silu(h, name + ".norm2", True), name + ".conv2", x.shape[0], True)
        if self.gpu:
            try:
                ref gm = self.gpu.value()
                var n = len(y.f)
                var sy = gm.alloc(n)
                var sx = gm.alloc(n)
                gm.upload(sy, y.fptr(), n)
                gm.upload(sx, x.fptr(), n)
                gm.ctx.enqueue_function[_trellis_res_add_half_gpu_kernel](
                    gm.ptr(sy), gm.ptr(sx), Int32(n),
                    grid_dim=(n + 127) // 128, block_dim=128,
                )
                gm.download(sy, y.fptr(), n)
                gm.release(sx)
                gm.release(sy)
                return y^
            except:
                pass
        for i in range(len(y.f)):
            y.f[i] = Float32(Float16(y.f[i] + x.f[i]))
        return y^

    def decode(mut self, mut pool: JobPool, latent: Tensor) raises -> Tensor:
        """Decode [8,D,D,D] to [1,4D,4D,4D] occupancy logits, D=16 for the released flow model."""
        if (not latent.is_float() or latent.rank() != 4 or latent.shape[0] != 8 or
                latent.shape[1] < 1 or latent.shape[1] > 16 or latent.shape[1] != latent.shape[2] or
                latent.shape[1] != latent.shape[3] or not latent.has_valid_storage()):
            raise Error("Expected [8,D,D,D] float32 structure latent with 1 <= D <= 16")
        var x = self._conv(pool, latent, "input_layer", 512, True)
        for i in range(2):
            x = self._residual(pool, x, "middle_block." + String(i))
        for i in range(8):
            var name = "blocks." + String(i)
            if i == 2 or i == 5:
                var c = 128 if i == 2 else 32
                x = self._shuffle_2x_exec(self._conv(pool, x, name + ".conv", c * 8, True))
            else:
                x = self._residual(pool, x, name)
        return self._conv(pool, self._norm_silu(x, "out_layer.0", False), "out_layer.2", 1, False)


def _shuffle_2x(x: Tensor) -> Tensor:
    var c = x.shape[0] // 8
    var edge = x.shape[1]
    var out_edge = edge * 2
    var y = Tensor.zeros([c, out_edge, out_edge, out_edge])
    for ch in range(c):
        for dz in range(2):
            for dy in range(2):
                for dx in range(2):
                    var src = ((ch * 2 + dz) * 2 + dy) * 2 + dx
                    for z in range(edge):
                        for h in range(edge):
                            for w in range(edge):
                                var dst = ((ch * out_edge + z * 2 + dz) * out_edge + h * 2 + dy) * out_edge + w * 2 + dx
                                y.f[dst] = x.f[((src * edge + z) * edge + h) * edge + w]
    return y^


def structure_coordinates(logits: Tensor, resolution: Int) raises -> Tensor:
    """Max-pool occupancy and emit [batch,z,y,x] int32 rows in upstream argwhere order."""
    if not logits.is_float() or logits.rank() != 4 or logits.shape[0] != 1 or not logits.has_valid_storage():
        raise Error("Expected a single occupancy logit grid")
    var edge = logits.shape[1]
    if (edge <= 0 or resolution <= 0 or resolution > edge or edge % resolution != 0
            or edge != logits.shape[2] or edge != logits.shape[3]):
        raise Error("Output resolution must divide the cubic occupancy grid")
    var stride = edge // resolution
    var active = List[Bool](length=resolution ** 3, fill=False)
    for z in range(edge):
        for y in range(edge):
            for x in range(edge):
                if logits.fget((z * edge + y) * edge + x) > 0:
                    active[((z // stride) * resolution + y // stride) * resolution + x // stride] = True
    var rows = List[Int]()
    for p in range(len(active)):
        if active[p]:
            rows.append(0)
            rows.append(p // (resolution * resolution))
            rows.append((p // resolution) % resolution)
            rows.append(p % resolution)
    var count = len(rows) // 4
    return Tensor.ints(DT_I32, [count, 4], rows^)


def read_structure_latent(input_path: String, edge: Int) raises -> Tensor:
    """Read one little-endian float32 [8,D,D,D] latent in channel-major order."""
    if edge < 1 or edge > 16:
        raise Error("Latent edge must be between 1 and 16")
    var count = 8 * edge ** 3
    if file_size(input_path) != count * 4:
        raise Error("Expected 8 * EDGE^3 little-endian float32 latent values")
    var raw = read_bytes(input_path)
    if len(raw) != count * 4:
        raise Error("Could not read complete latent")
    var latent = Tensor.zeros([8, edge, edge, edge])
    for i in range(count):
        var bits = UInt32(0)
        for b in range(4):
            bits |= UInt32(raw[4 * i + b]) << UInt32(8 * b)
        latent.f[i] = bitcast[DType.float32](bits)
    return latent^
