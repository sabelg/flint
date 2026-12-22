"""Hi3D 512 sparse flow transformer on `Gen3dGpuRuntime` (100% GPU-resident, zero legacy `TrellisGpu`, #084).

Runs the full `Hi3DTransformer` network directly on unified `Gen3dGpuRuntime` `DeviceActHandle`s:
  - Cached GPU weights & integer-keyed cached `Int32` tables (`fine_table`, `coarse_table`,
    `parent`, `first`, `child`, `xyz`, and attention segment tables)
  - `gen3d_sparse_subm_conv3d_dev` and `gen3d_segmented_attention_dev` from `flint.ml.gen3d_gpu`
  - Fused LayerNorm, adaLN-Zero modulation, gated residuals, 3D RoPE, and per-head RMSNorm
  - Zero per-step host-RAM roundtrips or `TrellisGpu` `Rows` bridge copies
"""
from std.collections import Dict, List
from std.math import cos, exp, sin
from max.gpu import global_idx
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.gen3d_gpu import (
    G3D_IP,
    gen3d_cfg_euler_step_dev,
    gen3d_segmented_attention_dev,
    gen3d_sparse_subm_conv3d_dev,
)
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime
from flint.ml.gpu import FP, TC_ACT_GELU, TC_ACT_NONE, TC_ACT_SILU, dtype_byte_size
from flint.ml.hi3d_flow import Hi3DVelocityModel
from flint.ml.hi3d_sparse import SparseGrid, SparseParents
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import DT_BF16, DT_F16, DT_F32, Tensor

comptime _W: Int = 2112
comptime _D: Int = 96
comptime _HEADS: Int = 22
comptime _BLOCKS: Int = 24
comptime _PAIRS: Int = _D // 2

comptime _TBL_FINE_MAP: Int = 900101
comptime _TBL_COARSE_MAP: Int = 900102
comptime _TBL_PARENT: Int = 900103
comptime _TBL_FIRST: Int = 900104
comptime _TBL_CHILD: Int = 900105
comptime _TBL_XYZ: Int = 900106
comptime _TBL_SEG_SELF: Int = 900107
comptime _TBL_SEG_CTX: Int = 900108
comptime _TBL_SEG_ZERO: Int = 900109


@always_inline
def _half(x: Float32) -> Float32:
    return Float32(Float16(x))


def _rope(x: FP, xyz: G3D_IP, rows: Int32, stride: Int32, offset: Int32):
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
    x.unsafe_store(a, _half(u * c - v * s))
    x.unsafe_store(a + 1, _half(u * s + v * c))


def _half_inplace(mut x: Tensor):
    for i in range(len(x.f)):
        x.f[i] = _half(x.f[i])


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


def _full_segments(q_rows: Int, k_rows: Int) -> List[Int32]:
    var segs = List[Int32](capacity=2 * q_rows)
    for _ in range(q_rows):
        segs.append(Int32(0))
        segs.append(Int32(k_rows))
    return segs^


struct Hi3DGpuTransformer(Hi3DVelocityModel, Movable):
    """100% `Gen3dGpuRuntime`-native Hi3D 512 sparse flow transformer (zero legacy `TrellisGpu`, #084)."""

    var w: SafeTensorWeights
    var rt: Gen3dGpuRuntime
    var pool: JobPool
    var rows: Int
    var coarse_rows: Int
    var context_rows: Int
    var fine_table: List[Int32]
    var coarse_table: List[Int32]
    var self_segs: List[Int32]
    var ctx_segs: List[Int32]
    var zero_segs: List[Int32]
    var parent_addr: Int
    var first_addr: Int
    var child_addr: Int
    var xyz_addr: Int
    var layer_keys: Dict[String, Int]
    var layer_dtypes: Dict[String, Int]
    var context_dev: DeviceActHandle
    var zero_dev: DeviceActHandle
    var positive_kv: List[DeviceActHandle]
    var negative_kv: List[DeviceActHandle]
    var block_modulation_dev: DeviceActHandle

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
        self.rt = Gen3dGpuRuntime(use_gpu=True, use_tensor_cores=True)
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())
        var fine = SparseGrid(coords^, 64)
        var coarse = SparseParents(fine)
        self.rows = fine.xyz.shape[0]
        self.coarse_rows = len(coarse.divisor)
        self.fine_table = _table(fine)
        self.coarse_table = _table(coarse.grid)
        self.layer_keys = Dict[String, Int]()
        self.layer_dtypes = Dict[String, Int]()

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
        var xyz = List[Int32](capacity=3 * self.coarse_rows)
        for v in coarse.grid.xyz.i:
            xyz.append(Int32(v))

        self.context_rows = condition.shape[1]
        self.self_segs = _full_segments(self.coarse_rows, self.coarse_rows)
        self.ctx_segs = _full_segments(self.coarse_rows, self.context_rows)
        self.zero_segs = _full_segments(self.coarse_rows, 1)

        # Cache all static sparse topology & attention segment tables ONCE in `Gen3dGpuRuntime` (#084)
        _ = self.rt.cache_int32_table(_TBL_FINE_MAP, self.fine_table)
        _ = self.rt.cache_int32_table(_TBL_COARSE_MAP, self.coarse_table)
        self.parent_addr = self.rt.cache_int32_table(_TBL_PARENT, parent)
        self.first_addr = self.rt.cache_int32_table(_TBL_FIRST, first)
        self.child_addr = self.rt.cache_int32_table(_TBL_CHILD, child)
        self.xyz_addr = self.rt.cache_int32_table(_TBL_XYZ, xyz)
        _ = self.rt.cache_int32_table(_TBL_SEG_SELF, self.self_segs)
        _ = self.rt.cache_int32_table(_TBL_SEG_CTX, self.ctx_segs)
        _ = self.rt.cache_int32_table(_TBL_SEG_ZERO, self.zero_segs)

        condition.shape = [self.context_rows, 2048]
        _half_inplace(condition)
        self.context_dev = self.rt.upload_ptr_f32(condition.fptr(), self.context_rows, 2048)
        var zt = Tensor.zeros([1, 2048])
        self.zero_dev = self.rt.upload_ptr_f32(zt.fptr(), 1, 2048)
        _ = zt.fptr()
        self.positive_kv = List[DeviceActHandle]()
        self.negative_kv = List[DeviceActHandle]()
        var bm_flat = List[Float32](capacity=_BLOCKS * 6 * _W)
        for i in range(_BLOCKS):
            var bm = self.w.tensor("blocks." + String(i) + ".modulation", [1, 6 * _W])
            for j in range(6 * _W):
                bm_flat.append(bm.f[j])
        self.block_modulation_dev = self.rt.upload_f32(bm_flat, _BLOCKS, 6 * _W)

    def _rt_key(mut self, name: String) -> Int:
        var found = self.layer_keys.get(name)
        if found:
            return found.value()
        var k = self.rt.next_weight_key()
        self.layer_keys[name] = k
        return k

    def _linear_rt_dev(
        mut self, x: DeviceActHandle, key: String, c_out: Int
    ) raises -> DeviceActHandle:
        """Cached-weight device-resident linear routed through `Gen3dGpuRuntime.linear_typed_dev`
        for native FP16/BF16/FP32 Tensor-Core execution with zero per-step CPU weight re-reads (#083, #084)."""
        var k = self._rt_key(key)
        if x.on_device and self.rt.gpu and x.rows > 0 and x.cols > 0 and c_out > 0:
            var wkey = k * 4 + 1
            var bkey = k * 4 + 2
            var w_dt: Int
            var wb_slot: Int
            var cached_dt = self.layer_dtypes.get(key)
            if cached_dt:
                w_dt = cached_dt.value()
                wb_slot = self.rt.gpu.value().weight_typed_slot(wkey, w_dt, 0, c_out, x.cols)
            else:
                var wt_c = self.w.tensor_compact(key + ".weight", [c_out, x.cols], borrowed=True)
                if wt_c.dtype == DT_F16 or wt_c.dtype == DT_BF16 or wt_c.dtype == DT_F32:
                    w_dt = wt_c.dtype
                    wb_slot = self.rt.gpu.value().weight_typed_slot(wkey, w_dt, wt_c.raw_ptr(), c_out, x.cols)
                else:
                    var wt_f32 = self.w.tensor(key + ".weight", [c_out, x.cols])
                    w_dt = DT_F32
                    wb_slot = self.rt.gpu.value().weight_typed_slot(wkey, DT_F32, wt_f32.fptr(), c_out, x.cols)
                    _ = wt_f32.fptr()
                var bt = self.w.tensor(key + ".bias", [c_out])
                _ = self.rt.gpu.value().weight(bkey, bt.fptr(), 1, c_out, False)
                _ = bt.fptr()
                self.layer_dtypes[key] = w_dt
            var act_dt = x.dtype
            var out = DeviceActHandle()
            out.rows = x.rows
            out.cols = c_out
            out.dtype = act_dt
            out.on_device = True
            if act_dt == w_dt:
                var s_out = self.rt.gpu.value().alloc_bytes(x.rows * c_out * dtype_byte_size(w_dt))
                self.rt.linear_typed_dev[True](
                    w_dt, x.slot, wb_slot, s_out, x.rows, x.cols, c_out, TC_ACT_NONE, 0, True, bkey
                )
                out.slot = s_out
                return out^
            var w_bpe = dtype_byte_size(w_dt)
            var a_bpe = dtype_byte_size(act_dt)
            var sa_cast = self.rt.gpu.value().alloc_bytes(x.rows * x.cols * w_bpe)
            self.rt.gpu.value().cast_bytes_dev(act_dt, w_dt, x.slot, sa_cast, x.rows * x.cols)
            var sc_typed = self.rt.gpu.value().alloc_bytes(x.rows * c_out * w_bpe)
            self.rt.linear_typed_dev[True](
                w_dt, sa_cast, wb_slot, sc_typed, x.rows, x.cols, c_out, TC_ACT_NONE, 0, True, bkey
            )
            var s_out = self.rt.gpu.value().alloc_bytes(x.rows * c_out * a_bpe)
            self.rt.gpu.value().cast_bytes_dev(w_dt, act_dt, sc_typed, s_out, x.rows * c_out)
            self.rt.gpu.value().release_bytes(sc_typed)
            self.rt.gpu.value().release_bytes(sa_cast)
            out.slot = s_out
            return out^
        var wt = self.w.tensor(key + ".weight", [c_out, x.cols])
        var bt = self.w.tensor(key + ".bias", [c_out])
        var y = self.rt.linear_dev(x, wt.fptr(), c_out, x.cols, bt.fptr(), True, k, True)
        _ = wt.fptr()
        _ = bt.fptr()
        return y^

    def _norm_affine_dev(
        mut self, x: DeviceActHandle, key: String, act_mode: Int32 = TC_ACT_NONE
    ) raises -> DeviceActHandle:
        """Cached-weight LayerNorm + optional SiLU strictly on `self.rt` (#084)."""
        var k = self._rt_key(key + ".ln")
        if self.rt.has_weight_key(k):
            return self.rt.layer_norm_dev(x, Float32(1.0e-6), 0, 0, k, act_mode)
        var g = self.w.tensor(key + ".weight", [x.cols])
        var b = self.w.tensor(key + ".bias", [x.cols])
        var y = self.rt.layer_norm_dev(x, Float32(1.0e-6), g.fptr(), b.fptr(), k, act_mode)
        _ = g.fptr()
        _ = b.fptr()
        return y^

    def _rms_heads_rt_dev(mut self, mut x: DeviceActHandle, off: Int, key: String) raises:
        var k = self._rt_key(key + ".gamma")
        if self.rt.has_weight_key(k):
            self.rt.rms_heads_dev(x, off, 0, k * 2, _HEADS, _D, True)
            return
        var g = self.w.tensor(key, [_HEADS, _D])
        self.rt.rms_heads_dev(x, off, g.fptr(), k * 2, _HEADS, _D, True)
        _ = g.fptr()

    def sparse_subm_conv_dev(
        mut self, x: DeviceActHandle, key: String, c_out: Int, coarse: Bool = False
    ) raises -> DeviceActHandle:
        """Device-resident 3x3x3 sparse submanifold conv routed through `flint.ml.gen3d_gpu.gen3d_sparse_subm_conv3d_dev`
        with integer-key-cached neighbor table (`_TBL_COARSE_MAP` / `_TBL_FINE_MAP`, #084)."""
        var k = self._rt_key(key)
        var mkey = _TBL_COARSE_MAP if coarse else _TBL_FINE_MAP
        if self.rt.has_weight_key(k):
            return gen3d_sparse_subm_conv3d_dev(
                self.rt, x, 0, 0, True, self.coarse_table if coarse else self.fine_table, x.rows, c_out, 27, k, True, mkey
            )
        var c_in = x.cols
        var w = self.w.tensor(key + ".weight", [c_out, c_in, 3, 3, 3])
        var b = self.w.tensor(key + ".bias", [c_out])
        var w_packed = List[Float32](length=c_out * 27 * c_in, fill=Float32(0.0))
        for oc in range(c_out):
            for ic in range(c_in):
                for tp in range(27):
                    w_packed[(oc * 27 + tp) * c_in + ic] = w.fget((oc * c_in + ic) * 27 + tp)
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
            mkey,
        )
        _ = len(w_packed); _ = w.fptr(); _ = b.fptr()
        return y^

    def _res(mut self, x: DeviceActHandle, act: DeviceActHandle, key: String, co: Int, coarse: Bool) raises -> DeviceActHandle:
        """Hi3D SparseResBlock3d 100% GPU-resident on `Gen3dGpuRuntime` (#084)."""
        var ci = x.cols
        var mid = co // 2
        var emb = self._linear_rt_dev(act, key + "emb_layers.1", 2 * mid)
        var n1 = self._norm_affine_dev(x, key + "norm1", TC_ACT_SILU)
        var c1 = self.sparse_subm_conv_dev(n1, key + "conv1.conv", mid, coarse)
        self.rt.release_act(n1)
        # emb = [scale | shift]
        var n2 = self.rt.adaln_mod_ptr_dev(c1, self.rt.device_ptr(emb), shift_idx=1, scale_idx=0, act_mode=TC_ACT_SILU)
        self.rt.release_act(c1)
        self.rt.release_act(emb)
        var c2 = self.sparse_subm_conv_dev(n2, key + "conv2.conv", mid, coarse)
        self.rt.release_act(n2)
        self.rt.silu_half_inplace_dev(c2, False, True)
        var h = self._linear_rt_dev(c2, key + "linear", co)
        self.rt.release_act(c2)
        if ci != co:
            var skip = self._linear_rt_dev(x, key + "skip_connection", co)
            self.rt.res_add_dev(h, skip)
            self.rt.release_act(skip)
        else:
            self.rt.res_add_dev(h, x)
        return h^

    def _kv(mut self, block: Int, conditional: Bool) raises -> DeviceActHandle:
        var key = "blocks." + String(block) + ".cross_attn.to_kv"
        if conditional:
            if len(self.positive_kv) == block:
                var ctx_h = self.context_dev.copy()
                var kv = self._linear_rt_dev(ctx_h, key, 2 * _W)
                self.positive_kv.append(kv^)
            return self.positive_kv[block].copy()
        if len(self.negative_kv) == block:
            var zero_h = self.zero_dev.copy()
            var kv = self._linear_rt_dev(zero_h, key, 2 * _W)
            self.negative_kv.append(kv^)
        return self.negative_kv[block].copy()

    def _block(mut self, mut x: DeviceActHandle, mods: DeviceActHandle, block: Int, conditional: Bool) raises:
        """Hi3D DiT transformer block 100% GPU-resident on `Gen3dGpuRuntime` (#084)."""
        var key = "blocks." + String(block) + "."
        var m_addr = self.rt.device_ptr(mods) + 4 * block * 6 * _W

        var n1 = self.rt.adaln_mod_ptr_dev(x, m_addr, shift_idx=0, scale_idx=1)
        var qkv = self._linear_rt_dev(n1, key + "self_attn.to_qkv", 3 * _W)
        self.rt.release_act(n1)
        if self.rt.gpu and self.xyz_addr != 0 and qkv.on_device:
            ref gm = self.rt.gpu.value()
            var n_rope = self.coarse_rows * _HEADS * _PAIRS
            for offset in [0, _W]:
                gm.ctx.enqueue_function[_rope](
                    gm.ptr_as_fp_bytes(qkv.slot),
                    G3D_IP(unsafe_from_address=self.xyz_addr),
                    Int32(self.coarse_rows),
                    Int32(3 * _W),
                    Int32(offset),
                    grid_dim=(n_rope + 255) // 256,
                    block_dim=256,
                )
            self.rt.gpu_ops += 2
        self._rms_heads_rt_dev(qkv, 0, key + "self_attn.q_rms_norm.gamma")
        self._rms_heads_rt_dev(qkv, _W, key + "self_attn.k_rms_norm.gamma")
        var sa = gen3d_segmented_attention_dev(
            self.rt, qkv, 0, qkv, _W, 2 * _W, _HEADS, _D, self.self_segs, True, _TBL_SEG_SELF
        )
        self.rt.release_act(qkv)
        var so = self._linear_rt_dev(sa, key + "self_attn.to_out", _W)
        self.rt.release_act(sa)
        self.rt.gated_res_mod_ptr_dev(x, so, m_addr, gate_idx=2)
        self.rt.release_act(so)

        var n2 = self._norm_affine_dev(x, key + "norm2")
        var q = self._linear_rt_dev(n2, key + "cross_attn.to_q", _W)
        self.rt.release_act(n2)
        var kv = self._kv(block, conditional)
        var ca = gen3d_segmented_attention_dev(
            self.rt,
            q,
            0,
            kv,
            0,
            _W,
            _HEADS,
            _D,
            self.ctx_segs if conditional else self.zero_segs,
            True,
            _TBL_SEG_CTX if conditional else _TBL_SEG_ZERO,
        )
        self.rt.release_act(q)
        var co = self._linear_rt_dev(ca, key + "cross_attn.to_out", _W)
        self.rt.release_act(ca)
        self.rt.res_add_dev(x, co)
        self.rt.release_act(co)

        var n3 = self.rt.adaln_mod_ptr_dev(x, m_addr, shift_idx=3, scale_idx=4)
        var up = self._linear_rt_dev(n3, key + "mlp.mlp.0", 4 * _W)
        self.rt.release_act(n3)
        self.rt.activate_inplace_dev(up, TC_ACT_GELU)
        var down = self._linear_rt_dev(up, key + "mlp.mlp.2", _W)
        self.rt.release_act(up)
        self.rt.gated_res_mod_ptr_dev(x, down, m_addr, gate_idx=5)
        self.rt.release_act(down)

    def segmented_attn_dev(
        mut self,
        q: DeviceActHandle,
        k: DeviceActHandle,
        v: DeviceActHandle,
        seg_offsets: List[Int32] = List[Int32](),
        seg_key: Int = 0,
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
            self.rt, q, 0, kv, 0, _HEADS * _D, _HEADS, _D, segs, True, seg_key
        )
        self.rt.release_act(kv)
        return out^

    def velocity_dev(mut self, x_dev: DeviceActHandle, time: Float32, conditional: Bool) raises -> DeviceActHandle:
        """100% GPU-resident Hi3D velocity evaluation directly on `Gen3dGpuRuntime` `DeviceActHandle`s
        with ZERO intermediate host-RAM roundtrips, ZERO `TrellisGpu`, and ZERO per-step CPU weight re-reads (#084)."""
        var te0 = self.rt.timestep_emb_dev(time, 256, False)
        var te1 = self._linear_rt_dev(te0, "t_embedder.mlp.0", _W)
        self.rt.release_act(te0)
        self.rt.silu_half_inplace_dev(te1, False, False)
        var te2 = self._linear_rt_dev(te1, "t_embedder.mlp.2", _W)
        self.rt.release_act(te1)

        var emb_dev = self.rt.clone_act(te2)
        self.rt.silu_half_inplace_dev(emb_dev, True, True)
        self.rt.silu_half_inplace_dev(te2, False, False)

        var mod_dev = self._linear_rt_dev(te2, "adaLN_modulation.1", 6 * _W)
        self.rt.release_act(te2)
        self.rt.half_round_dev(mod_dev)
        var mods_dev = self.rt.broadcast_add_half_dev(self.block_modulation_dev, mod_dev)
        self.rt.release_act(mod_dev)

        var h0_dev = self._linear_rt_dev(x_dev, "input_layer", 256)
        self.rt.half_round_dev(h0_dev)

        var skip = self._res(h0_dev, emb_dev, "input_blocks.0.", 256, False)
        self.rt.release_act(h0_dev)
        var pooled = self.rt.mean_children_dev(skip, self.first_addr, self.child_addr, self.coarse_rows, True)
        var root = self._res(pooled, emb_dev, "input_blocks.1.", _W, True)
        self.rt.release_act(pooled)
        var t = self.rt.clone_act(root)
        for b in range(_BLOCKS):
            self._block(t, mods_dev, b, conditional)
        self.rt.release_act(mods_dev)
        var joined = self.rt.concat_cols_dev(t, root)
        self.rt.release_act(t)
        self.rt.release_act(root)
        var fine = self.rt.gather_rows_dev(joined, self.parent_addr, self.rows)
        self.rt.release_act(joined)
        var o0 = self._res(fine, emb_dev, "out_blocks.0.", 256, False)
        self.rt.release_act(fine)
        var j1 = self.rt.concat_cols_dev(o0, skip)
        self.rt.release_act(o0)
        self.rt.release_act(skip)
        var o1 = self._res(j1, emb_dev, "out_blocks.1.", 256, False)
        self.rt.release_act(j1)
        self.rt.release_act(emb_dev)
        var normed = self.rt.layer_norm_dev(o1, Float32(1.0e-5))
        self.rt.release_act(o1)
        var vel_h = self._linear_rt_dev(normed, "out_layer", 32)
        self.rt.release_act(normed)
        return vel_h^

    def cfg_euler_step_dev(
        mut self,
        mut x: DeviceActHandle,
        time: Float32,
        dt: Float32,
        cfg_scale: Float32,
    ) raises:
        """100% GPU-resident CFG Euler step chaining `velocity_dev` + `gen3d_cfg_euler_step_dev` with ZERO host roundtrips (#084)."""
        var vc = self.velocity_dev(x, time, True)
        var vu = self.velocity_dev(x, time, False)
        gen3d_cfg_euler_step_dev(self.rt, x, vu, vc, cfg_scale, dt, True)
        self.rt.release_act(vu)
        self.rt.release_act(vc)

    def velocity(mut self, x: Tensor, time: Float32, conditional: Bool) raises -> Tensor:
        if x.shape != [self.rows, 32] or x.dtype != DT_F32 or len(x.f) != x.numel():
            raise Error("Expected [N,32] Hi3D latents")
        var x_dev = self.rt.upload_ptr_f32(x.fptr(), self.rows, 32)
        var vel_h = self.velocity_dev(x_dev, time, conditional)
        self.rt.release_act(x_dev)
        var vel = Tensor.zeros([self.rows, 32])
        self.rt.download_into_ptr(vel_h, vel.fptr())
        self.rt.release_act(vel_h)
        return vel^
