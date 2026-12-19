"""Single-sample sparse structure decoder for Microsoft's TRELLIS.2-4B.

The checkpoint uses NCDHW layout, channel LayerNorm and 3D pixel shuffle.
The batch dimension (always one) is omitted from Flint tensors.
On GPU, the entire 3D decode graph chains device-resident `DeviceActHandle`s
through `Gen3dGpuRuntime` with ZERO intermediate host-RAM roundtrips!
"""

from std.collections import Dict
from std.memory import bitcast
from std.math import exp, sqrt
from flint.ml.gen3d_gpu import (
    gen3d_cfg_euler_step_dev,
    gen3d_segmented_attention_dev,
    gen3d_sparse_subm_conv3d_dev,
)
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime
from flint.ml.safetensors import SafeTensorWeights
from flint.core.jobs import JobPool
from flint.ml.ops import matmul_2d
from flint.ml.tensor import DT_I32, Tensor
from flint.platform.os import file_size, read_bytes


struct TrellisStructureDecoder(Movable):
    var weights: SafeTensorWeights
    var rt: Gen3dGpuRuntime
    var layer_keys: Dict[String, Int]

    def __init__(out self, path: String, use_gpu: Bool = True) raises:
        self.weights = SafeTensorWeights(path, 256 << 20)
        self.rt = Gen3dGpuRuntime(use_gpu=use_gpu)
        self.layer_keys = Dict[String, Int]()

    def _key(mut self, name: String) -> Int:
        var found = self.layer_keys.get(name)
        if found:
            return found.value()
        var k = self.rt.next_weight_key()
        self.layer_keys[name] = k
        return k

    # ------------------------------------------------------------------ Device-Chained GPU Path

    def _conv_dev(
        mut self,
        x: DeviceActHandle,
        c_in: Int,
        edge: Int,
        name: String,
        channels: Int,
        half: Bool,
    ) raises -> DeviceActHandle:
        var key = self._key(name)
        if self.rt.has_weight_key(key):
            return self.rt.conv3d_ncdhw_dev(x, c_in, edge, channels, 0, 0, key, half)
        var w = self.weights.tensor(name + ".weight", [channels, c_in, 3, 3, 3])
        var b = self.weights.tensor(name + ".bias", [channels])
        var y = self.rt.conv3d_ncdhw_dev(x, c_in, edge, channels, w.fptr(), b.fptr(), key, half)
        _ = w.fptr()
        _ = b.fptr()
        return y^

    def _norm_silu_dev(
        mut self,
        x: DeviceActHandle,
        c: Int,
        sites: Int,
        name: String,
        half: Bool,
    ) raises -> DeviceActHandle:
        var key = self._key(name)
        if self.rt.has_weight_key(key):
            return self.rt.group_norm_silu_ncdhw_dev(x, c, sites, 0, 0, key, 1, half)
        var scale = self.weights.tensor(name + ".weight", [c])
        var bias = self.weights.tensor(name + ".bias", [c])
        var y = self.rt.group_norm_silu_ncdhw_dev(x, c, sites, scale.fptr(), bias.fptr(), key, 1, half)
        _ = scale.fptr()
        _ = bias.fptr()
        return y^

    def sparse_subm_conv_dev(
        mut self,
        x: DeviceActHandle,
        neighbor_map: List[Int32],
        name: String,
        channels: Int,
        half: Bool = True,
    ) raises -> DeviceActHandle:
        """Sparse 3x3x3 submanifold convolution routed through `flint.ml.gen3d_gpu.gen3d_sparse_subm_conv3d_dev`
        with cached device weights (zero per-step re-packing/re-upload, #084)."""
        var key = self._key(name)
        if self.rt.has_weight_key(key):
            return gen3d_sparse_subm_conv3d_dev(
                self.rt, x, 0, 0, True, neighbor_map, x.rows, channels, 27, key, half
            )
        var c_in = x.cols
        var w = self.weights.tensor(name + ".weight", [channels, c_in, 3, 3, 3])
        var b = self.weights.tensor(name + ".bias", [channels])
        var w_packed = List[Float32](length=channels * 27 * c_in, fill=Float32(0.0))
        for oc in range(channels):
            for ic in range(c_in):
                for tp in range(27):
                    w_packed[(oc * 27 + tp) * c_in + ic] = w.fget((oc * c_in + ic) * 27 + tp)
        var y = gen3d_sparse_subm_conv3d_dev(
            self.rt, x, Int(w_packed.unsafe_ptr()), b.fptr(), True, neighbor_map, x.rows, channels, 27, key, half
        )
        _ = len(w_packed); _ = w.fptr(); _ = b.fptr()
        return y^

    def segmented_attn_dev(
        mut self,
        q: DeviceActHandle,
        k: DeviceActHandle,
        v: DeviceActHandle,
        seg_offsets: List[Int32],
        heads: Int,
        head_dim: Int,
    ) -> DeviceActHandle:
        """Device-resident segmented attention routed through `flint.ml.gen3d_gpu.gen3d_segmented_attention_dev`."""
        var segs = List[Int32](length=2 * q.rows, fill=Int32(0))
        if len(seg_offsets) >= 2:
            for si in range(len(seg_offsets) - 1):
                var a = max(0, min(q.rows, Int(seg_offsets[si])))
                var b = max(a, min(q.rows, Int(seg_offsets[si + 1])))
                var kb = max(a, min(k.rows, Int(seg_offsets[si + 1])))
                for r in range(a, b):
                    segs[2 * r] = Int32(a)
                    segs[2 * r + 1] = Int32(kb)
        else:
            for r in range(q.rows):
                segs[2 * r] = Int32(0)
                segs[2 * r + 1] = Int32(k.rows)
        var kv = self.rt.concat_cols_dev(k, v)
        var out = gen3d_segmented_attention_dev(
            self.rt, q, 0, kv, 0, heads * head_dim, heads, head_dim, segs
        )
        self.rt.release_act(kv)
        return out^

    def cfg_euler_step_dev(
        mut self,
        mut x: DeviceActHandle,
        v_cond: DeviceActHandle,
        v_uncond: DeviceActHandle,
        cfg_scale: Float32,
        dt: Float32,
    ):
        """Device-resident CFG Euler flow step routed through `flint.ml.gen3d_gpu.gen3d_cfg_euler_step_dev`."""
        gen3d_cfg_euler_step_dev(self.rt, x, v_uncond, v_cond, cfg_scale, dt, True)

    def _residual_dev(
        mut self,
        x: DeviceActHandle,
        c: Int,
        edge: Int,
        name: String,
    ) raises -> DeviceActHandle:
        var sites = edge * edge * edge
        var n1 = self._norm_silu_dev(x, c, sites, name + ".norm1", True)
        var h = self._conv_dev(n1, c, edge, name + ".conv1", c, True)
        self.rt.release_act(n1)
        var n2 = self._norm_silu_dev(h, c, sites, name + ".norm2", True)
        self.rt.release_act(h)
        var y = self._conv_dev(n2, c, edge, name + ".conv2", c, True)
        self.rt.release_act(n2)
        self.rt.res_add_half_ncdhw_dev(y, x)
        return y^

    # ------------------------------------------------------------------ CPU Fallback Path

    def _conv(mut self, mut pool: JobPool, x: Tensor, name: String, channels: Int, half: Bool) raises -> Tensor:
        var c = x.shape[0]
        var edge = x.shape[1]
        var plane = edge * edge
        var sites = plane * edge
        var weights = self.weights.tensor(name + ".weight", [channels, c, 3, 3, 3])
        var bias = self.weights.tensor(name + ".bias", [channels])
        var y = Tensor.zeros([channels, edge, edge, edge])
        var k = c * 27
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
        return _shuffle_2x(x)

    def _residual(mut self, mut pool: JobPool, x: Tensor, name: String) raises -> Tensor:
        var h = self._conv(pool, self._norm_silu(x, name + ".norm1", True), name + ".conv1", x.shape[0], True)
        var y = self._conv(pool, self._norm_silu(h, name + ".norm2", True), name + ".conv2", x.shape[0], True)
        for i in range(len(y.f)):
            y.f[i] = Float32(Float16(y.f[i] + x.f[i]))
        return y^

    def decode_dev(mut self, latent_dev: DeviceActHandle, edge: Int) raises -> DeviceActHandle:
        """100% GPU-resident `DeviceActHandle`-native 3D structure decoder (`[8, D^3] -> [1, (4D)^3]`, ZERO host copies, #084)."""
        var cur_edge = edge
        var x = self._conv_dev(latent_dev, 8, cur_edge, "input_layer", 512, True)
        var c = 512
        for i in range(2):
            var nxt = self._residual_dev(x, c, cur_edge, "middle_block." + String(i))
            self.rt.release_act(x)
            x = nxt^
        for i in range(8):
            var name = "blocks." + String(i)
            if i == 2 or i == 5:
                var out_c = 128 if i == 2 else 32
                var up_conv = self._conv_dev(x, c, cur_edge, name + ".conv", out_c * 8, True)
                self.rt.release_act(x)
                x = self.rt.shuffle_2x_ncdhw_dev(up_conv, out_c, cur_edge)
                self.rt.release_act(up_conv)
                c = out_c
                cur_edge *= 2
            else:
                var nxt = self._residual_dev(x, c, cur_edge, name)
                self.rt.release_act(x)
                x = nxt^
        var normed = self._norm_silu_dev(x, c, cur_edge * cur_edge * cur_edge, "out_layer.0", False)
        self.rt.release_act(x)
        var out_dev = self._conv_dev(normed, c, cur_edge, "out_layer.2", 1, False)
        self.rt.release_act(normed)
        return out_dev^

    def decode(mut self, mut pool: JobPool, latent: Tensor) raises -> Tensor:
        """Decode [8,D,D,D] to [1,4D,4D,4D] occupancy logits, D=16 for the released flow model."""
        if (not latent.is_float() or latent.rank() != 4 or latent.shape[0] != 8 or
                latent.shape[1] < 1 or latent.shape[1] > 16 or latent.shape[1] != latent.shape[2] or
                latent.shape[1] != latent.shape[3] or not latent.has_valid_storage()):
            raise Error("Expected [8,D,D,D] float32 structure latent with 1 <= D <= 16")
        if self.rt.has_gpu():
            var edge = latent.shape[1]
            var cur = self.rt.upload_ptr_f32(latent.fptr(), 8, edge * edge * edge)
            var out_dev = self.decode_dev(cur, edge)
            self.rt.release_act(cur)
            var out_edge = edge * 4
            var out = Tensor.zeros([1, out_edge, out_edge, out_edge])
            self.rt.download_into_ptr(out_dev, out.fptr())
            self.rt.release_act(out_dev)
            return out^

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
