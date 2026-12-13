"""Hi3D 512 sparse flow transformer on the GPU, in Mojo 1.2. See licenses/hi3d.

The same network as `Hi3DTransformer` (hi3d_transformer.mojo), run on the TRELLIS GPU
building blocks: fp16 tensor-core linears and submanifold convolutions, fused LayerNorm
with adaLN modulation, gated residuals, per-head RMS norm and segment attention. Hi3D's
self-attention adds a 3D rotary embedding (three 32-channel groups for x, y and z of the
32^3 token) before the RMS norm; that is the one kernel added here.

Activations are float32 rows holding fp16-rounded values, matching the CPU port's
rounding points. Cross-attention keys and values depend only on the fixed image (or zero)
condition, so they are computed once per block and kept.
"""
from std.collections import Dict
from std.math import cos, exp, sin
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.gen3d_gpu import (
    gen3d_cfg_euler_step_dev,
    gen3d_segmented_attention_dev,
    gen3d_sparse_subm_conv3d_dev,
)
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime
from flint.ml.hi3d_flow import Hi3DVelocityModel
from flint.ml.hi3d_sparse import SparseGrid, SparseParents
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import DT_F32, DT_I32, Tensor
from flint.ml.trellis_gpu import ACT_GELU, ACT_SILU, FP, IP, Rows, TrellisGpu, half
from flint.ml.vision_ops import weighted_linear_gpu

comptime _W: Int = 2112
comptime _D: Int = 96
comptime _HEADS: Int = 22
comptime _BLOCKS: Int = 24
comptime _PAIRS: Int = _D // 2


def _rope(x: FP, xyz: IP, rows: Int32, stride: Int32, offset: Int32):
    """Rotate adjacent (real, imag) pairs of every head: pair p uses axis p // 16 and
    frequency 10000^(-(p % 16) / 16); results are rounded to fp16."""
    var t = Int(global_idx.x)
    if t >= Int(rows) * _HEADS * _PAIRS:
        return
    var r = t // (_HEADS * _PAIRS)
    var rem = t % (_HEADS * _PAIRS)
    var h = rem // _PAIRS
    var p = rem % _PAIRS
    var angle = Float32(Int(xyz.unsafe_load(r * 3 + p // 16))) * exp(Float32(-9.210340372) * (Float32(p % 16) / 16))
    var a = r * Int(stride) + Int(offset) + h * _D + 2 * p
    var u = x.unsafe_load(a)
    var v = x.unsafe_load(a + 1)
    var c = cos(angle)
    var s = sin(angle)
    x.unsafe_store(a, half(u * c - v * s))
    x.unsafe_store(a + 1, half(u * s + v * c))


def _silu_inplace(mut x: Tensor):
    for i in range(len(x.f)):
        var v = x.f[i]
        x.f[i] = v / (1 + exp(-v))


def _half_inplace(mut x: Tensor):
    for i in range(len(x.f)):
        x.f[i] = half(x.f[i])


def _table(grid: SparseGrid) -> List[Int32]:
    """[N, 27] neighbour rows (-1 when empty) in the checkpoint's [x, y, z] tap order."""
    var n = grid.xyz.shape[0]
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


struct Hi3DGpuTransformer(Hi3DVelocityModel, Movable):
    var w: SafeTensorWeights
    var gpu: TrellisGpu
    var rt: Gen3dGpuRuntime
    var pool: JobPool
    var rows: Int
    var coarse_rows: Int
    var context_rows: Int
    var fine_map: Int
    var coarse_map: Int
    var fine_table: List[Int32]
    var coarse_table: List[Int32]
    var layer_keys: Dict[String, Int]
    var parent: Int
    var first: Int
    var child: Int
    var xyz: Int
    var segments: Int
    var context_segments: Int
    var zero_segments: Int
    var context: DeviceBuffer[DType.float32]
    var zero: DeviceBuffer[DType.float32]
    var positive_kv: List[DeviceBuffer[DType.float32]]
    var negative_kv: List[DeviceBuffer[DType.float32]]
    var block_modulation: List[Tensor]

    def __init__(out self, path: String, var coords: Tensor, var condition: Tensor) raises:
        if (
            len(condition.shape) != 3
            or condition.shape[0] != 1
            or condition.shape[1] < 1
            or condition.shape[2] != 2048
            or condition.dtype != DT_F32
            or len(condition.f) != condition.numel()
        ):
            raise Error("Expected [1,N,2048] Hi3D condition")
        self.w = SafeTensorWeights(path, 4 << 30)
        self.gpu = TrellisGpu()
        self.rt = Gen3dGpuRuntime.from_context(self.gpu.ctx)
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())
        var fine = SparseGrid(coords^, 64)
        var coarse = SparseParents(fine)
        self.rows = fine.xyz.shape[0]
        self.coarse_rows = len(coarse.divisor)
        self.fine_table = _table(fine)
        self.coarse_table = _table(coarse.grid)
        self.layer_keys = Dict[String, Int]()
        self.fine_map = self.gpu.table(self.fine_table)
        self.coarse_map = self.gpu.table(self.coarse_table)
        var parent = List[Int32](capacity=self.rows)
        var counts = List[Int](length=self.coarse_rows + 1, fill=0)
        for p in coarse.parent:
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
            var p = coarse.parent[r]
            child[fill[p]] = Int32(r)
            fill[p] += 1
        self.parent = self.gpu.table(parent)
        self.first = self.gpu.table(first)
        self.child = self.gpu.table(child)
        var xyz = List[Int32](capacity=3 * self.coarse_rows)
        for v in coarse.grid.xyz.i:
            xyz.append(Int32(v))
        self.xyz = self.gpu.table(xyz)
        self.context_rows = condition.shape[1]
        self.segments = self.gpu.full_segments(self.coarse_rows, self.coarse_rows)
        self.context_segments = self.gpu.full_segments(self.coarse_rows, self.context_rows)
        self.zero_segments = self.gpu.full_segments(self.coarse_rows, 1)
        condition.shape = [self.context_rows, 2048]
        _half_inplace(condition)
        self.context = self.gpu.upload(condition).data.copy()
        self.zero = self.gpu.upload(Tensor.zeros([1, 2048])).data.copy()
        self.positive_kv = List[DeviceBuffer[DType.float32]]()
        self.negative_kv = List[DeviceBuffer[DType.float32]]()
        self.block_modulation = List[Tensor]()
        for i in range(_BLOCKS):
            self.block_modulation.append(self.w.tensor("blocks." + String(i) + ".modulation", [1, 6 * _W]))

    def _res(mut self, x: Rows, act: Rows, key: String, co: Int, map: Int) raises -> Rows:
        """Hi3D's SparseResBlock3d: convolutions at half width, then a linear to `co`."""
        var ci = x.cols
        var mid = co // 2
        var emb = self.gpu.linear(self.w, act, key + "emb_layers.1", 2 * mid)
        var n1 = self.gpu.norm(
            x,
            1e-6,
            gain=self.gpu.vector(self.w, key + "norm1.weight", [ci]),
            bias=self.gpu.vector(self.w, key + "norm1.bias", [ci]),
            act=ACT_SILU,
        )
        var c1 = self.gpu.conv(self.w, n1, key + "conv1.conv", mid, map)
        # emb = [scale | shift]
        var n2 = self.gpu.norm(c1, 1e-6, mod=emb.address(), shift=1, scale=0, act=ACT_SILU)
        var c2 = self.gpu.conv(self.w, n2, key + "conv2.conv", mid, map)
        self.gpu.activate(c2, ACT_SILU)
        var h = self.gpu.linear(self.w, c2, key + "linear", co)
        if ci != co:
            var skip = self.gpu.linear(self.w, x, key + "skip_connection", co)
            self.gpu.add(h, skip)
            self.gpu.flush()
            _ = skip.count()
        else:
            self.gpu.add(h, x)
            self.gpu.flush()
        _ = emb.count() + n1.count() + c1.count() + n2.count() + c2.count()
        return h^

    def _kv(mut self, block: Int, conditional: Bool) raises -> Rows:
        var key = "blocks." + String(block) + ".cross_attn.to_kv"
        if conditional:
            if len(self.positive_kv) == block:
                var ctx = Rows(self.context.copy(), self.context_rows, 2048)
                var kv = self.gpu.linear(self.w, ctx, key, 2 * _W)
                self.gpu.flush()
                self.positive_kv.append(kv.data.copy())
            return Rows(self.positive_kv[block].copy(), self.context_rows, 2 * _W)
        if len(self.negative_kv) == block:
            var zero = Rows(self.zero.copy(), 1, 2048)
            var kv = self.gpu.linear(self.w, zero, key, 2 * _W)
            self.gpu.flush()
            self.negative_kv.append(kv.data.copy())
        return Rows(self.negative_kv[block].copy(), 1, 2 * _W)

    def _block(mut self, mut x: Rows, mods: Rows, block: Int, conditional: Bool) raises:
        var key = "blocks." + String(block) + "."
        var m = mods.address() + 4 * block * 6 * _W
        var n1 = self.gpu.norm(x, 1e-6, mod=m, shift=0, scale=1)
        var qkv = self.gpu.linear(self.w, n1, key + "self_attn.to_qkv", 3 * _W)
        var n = self.coarse_rows * _HEADS * _PAIRS
        for offset in [0, _W]:
            self.gpu.ctx.enqueue_function[_rope](
                FP(unsafe_from_address=qkv.address()),
                self.gpu._tp(self.xyz),
                Int32(self.coarse_rows),
                Int32(3 * _W),
                Int32(offset),
                grid_dim=(n + 255) // 256,
                block_dim=256,
            )
        self.gpu.rms_heads(qkv, 0, self.gpu.vector(self.w, key + "self_attn.q_rms_norm.gamma", [_HEADS, _D]), _HEADS, _D)
        self.gpu.rms_heads(qkv, _W, self.gpu.vector(self.w, key + "self_attn.k_rms_norm.gamma", [_HEADS, _D]), _HEADS, _D)
        var sa = self.gpu.attention(qkv, 0, qkv, _W, 2 * _W, _HEADS, _D, self.segments)
        var so = self.gpu.linear(self.w, sa, key + "self_attn.to_out", _W)
        self.gpu.add(x, so, m, 2)

        var n2 = self.gpu.norm(
            x,
            1e-6,
            gain=self.gpu.vector(self.w, key + "norm2.weight", [_W]),
            bias=self.gpu.vector(self.w, key + "norm2.bias", [_W]),
        )
        var q = self.gpu.linear(self.w, n2, key + "cross_attn.to_q", _W)
        var kv = self._kv(block, conditional)
        var ca = self.gpu.attention(
            q, 0, kv, 0, _W, _HEADS, _D, self.context_segments if conditional else self.zero_segments
        )
        var co = self.gpu.linear(self.w, ca, key + "cross_attn.to_out", _W)
        self.gpu.add(x, co)

        var n3 = self.gpu.norm(x, 1e-6, mod=m, shift=3, scale=4)
        var up = self.gpu.linear(self.w, n3, key + "mlp.mlp.0", 4 * _W)
        self.gpu.activate(up, ACT_GELU)
        var down = self.gpu.linear(self.w, up, key + "mlp.mlp.2", _W)
        self.gpu.add(x, down, m, 5)
        self.gpu.flush()
        _ = n1.count() + qkv.count() + sa.count() + so.count() + n2.count() + q.count() + kv.count()
        _ = ca.count() + co.count() + n3.count() + up.count() + down.count()

    def _rt_key(mut self, name: String) -> Int:
        var found = self.layer_keys.get(name)
        if found:
            return found.value()
        var k = self.rt.next_weight_key()
        self.layer_keys[name] = k
        return k

    def sparse_subm_conv_dev(
        mut self, x: DeviceActHandle, key: String, c_out: Int, coarse: Bool = False
    ) raises -> DeviceActHandle:
        """Device-resident 3x3x3 sparse submanifold conv routed through `flint.ml.gen3d_gpu.gen3d_sparse_subm_conv3d_dev`."""
        var c_in = x.cols
        var w = self.w.tensor(key + ".weight", [c_out, c_in, 3, 3, 3])
        var b = self.w.tensor(key + ".bias", [c_out])
        var w_packed = List[Float32](length=c_out * 27 * c_in, fill=Float32(0.0))
        for oc in range(c_out):
            for ic in range(c_in):
                for tp in range(27):
                    w_packed[(oc * 27 + tp) * c_in + ic] = w.fget((oc * c_in + ic) * 27 + tp)
        var k = self._rt_key(key)
        var y = gen3d_sparse_subm_conv3d_dev(
            self.rt,
            x,
            Int(w_packed.unsafe_ptr()),
            b.fptr(),
            True,
            self.coarse_table if coarse else self.fine_table,
            x.rows,
            c_out,
            27,
            k,
            True,
        )
        _ = len(w_packed); _ = w.fptr(); _ = b.fptr()
        return y^

    def segmented_attn_dev(
        mut self,
        q: DeviceActHandle,
        k: DeviceActHandle,
        v: DeviceActHandle,
        seg_offsets: List[Int32] = List[Int32](),
    ) -> DeviceActHandle:
        """Device-resident segmented multi-head attention routed through `flint.ml.gen3d_gpu.gen3d_segmented_attention_dev`."""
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
            self.rt, q, 0, kv, 0, _HEADS * _D, _HEADS, _D, segs, True
        )
        self.rt.release_act(kv)
        return out^

    def cfg_euler_step_dev(
        mut self,
        mut x: DeviceActHandle,
        time: Float32,
        dt: Float32,
        cfg_scale: Float32,
    ) raises:
        """Evaluates conditional + unconditional velocities and advances `x` via `flint.ml.gen3d_gpu.gen3d_cfg_euler_step_dev`."""
        var x_host = Tensor.zeros([self.rows, 32])
        self.rt.download_into_ptr(x, x_host.fptr())
        var vc_t = self.velocity(x_host, time, True)
        var vu_t = self.velocity(x_host, time, False)
        var vc = self.rt.upload_ptr_f32(vc_t.fptr(), self.rows, 32)
        var vu = self.rt.upload_ptr_f32(vu_t.fptr(), self.rows, 32)
        gen3d_cfg_euler_step_dev(self.rt, x, vu, vc, cfg_scale, dt, True)
        self.rt.release_act(vu)
        self.rt.release_act(vc)

    def velocity(mut self, x: Tensor, time: Float32, conditional: Bool) raises -> Tensor:
        if x.shape != [self.rows, 32] or x.dtype != DT_F32 or len(x.f) != x.numel():
            raise Error("Expected [N,32] Hi3D latents")
        # Timestep embedding, shared adaLN row, and input/output projections routed through `Gen3dGpuRuntime`.
        var te = Tensor.zeros([1, 256])
        for j in range(128):
            var phase = time * exp(Float32(-9.210340372) * Float32(j) / 128)
            te.f[j] = cos(phase)
            te.f[128 + j] = sin(phase)
        te = weighted_linear_gpu(self.rt.gpu.value(), self.w, te, "t_embedder.mlp.0", _W)
        _silu_inplace(te)
        te = weighted_linear_gpu(self.rt.gpu.value(), self.w, te, "t_embedder.mlp.2", _W)
        var emb = te.copy()
        _half_inplace(emb)
        _silu_inplace(emb)
        _half_inplace(emb)
        _silu_inplace(te)
        var modulation = weighted_linear_gpu(self.rt.gpu.value(), self.w, te, "adaLN_modulation.1", 6 * _W)
        _half_inplace(modulation)
        var mods = Tensor.zeros([_BLOCKS, 6 * _W])
        for b in range(_BLOCKS):
            for j in range(6 * _W):
                mods.f[b * 6 * _W + j] = half(self.block_modulation[b].f[j] + modulation.f[j])
        var h0 = weighted_linear_gpu(self.rt.gpu.value(), self.w, x, "input_layer", 256)
        _half_inplace(h0)

        var act = self.gpu.upload(emb)
        var mrows = self.gpu.upload(mods)
        var h = self.gpu.upload(h0)
        var skip = self._res(h, act, "input_blocks.0.", 256, self.fine_map)
        var pooled = self.gpu.mean_children(skip, self.first, self.child, self.coarse_rows)
        var root = self._res(pooled, act, "input_blocks.1.", _W, self.coarse_map)
        var t = self.gpu.concat(root, self.gpu.empty(self.coarse_rows, 0))
        for b in range(_BLOCKS):
            self._block(t, mrows, b, conditional)
        var joined = self.gpu.concat(t, root)
        var fine = self.gpu.gather(joined, self.parent, self.rows)
        var o0 = self._res(fine, act, "out_blocks.0.", 256, self.fine_map)
        var j1 = self.gpu.concat(o0, skip)
        var o1 = self._res(j1, act, "out_blocks.1.", 256, self.fine_map)
        var normed = self.gpu.norm(o1, 1e-5)
        var out = self.gpu.download(normed)
        _ = act.count() + mrows.count() + h.count() + pooled.count() + t.count() + joined.count() + fine.count()
        _ = o0.count() + j1.count()
        # Final output projection chained on `Gen3dGpuRuntime` `DeviceActHandle`
        var out_w = self.w.tensor("out_layer.weight", [32, 256])
        var out_b = self.w.tensor("out_layer.bias", [32])
        var out_h = self.rt.upload_ptr_f32(out.fptr(), self.rows, 256)
        var vel_h = self.rt.linear_dev(out_h, out_w.fptr(), 32, 256, out_b.fptr(), True, self._rt_key("out_layer"), True)
        self.rt.release_act(out_h)
        var vel = Tensor.zeros([self.rows, 32])
        self.rt.download_into_ptr(vel_h, vel.fptr())
        self.rt.release_act(vel_h)
        _ = out_w.fptr(); _ = out_b.fptr()
        return vel^
