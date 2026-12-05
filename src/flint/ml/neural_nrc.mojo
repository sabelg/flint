"""Online Neural Radiance Cache in Pure Mojo 1.2 (`flint.ml.neural_nrc`).

Pure-Mojo Instant-NGP-style Multi-Resolution Spatial Hash Grid + 4-layer 64-wide ReLU MLP
for online self-supervised global illumination caching:
- 16-level Multi-Resolution Spatial Hash Grid (`NRC_NUM_LEVELS = 16`, 2 features/level = 32 dims)
  with trilinear interpolation and exact reverse-mode hash-table gradient scatter.
- 32-dim directional + material encoding (L0..L2 spherical harmonics for normal & view_dir,
  8-bin one-blob roughness, normalized position) -> 64-dim MLP input.
- 4-layer 64-wide ReLU MLP (`64 -> 64 -> 64 -> 64 -> 3` non-negative RGB irradiance).
- Online self-supervised forward/backward Adam step (`train_step`) with sparse active-entry
  hash Adam for sub-millisecond online adaptation.
- Temporally smoothed EMA weight copy (`use_ema=True` inference) + instant `reset_on_scene_cut`.
- MAX GPU batch inference kernel (`_nrc_infer_gpu_kernel` / `infer_batch_gpu`) + deterministic CPU path.
"""

from std.collections import List
from std.ffi import external_call
from std.math import exp, floor, isfinite, log, max, min, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.core.math import Vec3
from flint.ml.gpu import FP, _dptr, max_stream_handle

# ---------------------------------------------------------------------------
# NRC Architecture Constants
# ---------------------------------------------------------------------------

comptime NRC_NUM_LEVELS: Int = 16
comptime NRC_FEATURES_PER_LEVEL: Int = 2
comptime NRC_HASH_FEAT_DIM: Int = NRC_NUM_LEVELS * NRC_FEATURES_PER_LEVEL  # 32
comptime NRC_AUX_FEAT_DIM: Int = 32
comptime NRC_INPUT_DIM: Int = NRC_HASH_FEAT_DIM + NRC_AUX_FEAT_DIM         # 64
comptime NRC_HIDDEN_DIM: Int = 64
comptime NRC_OUTPUT_DIM: Int = 3
comptime NRC_DEFAULT_HASH_SIZE: Int = 16384  # 2^14 entries per level

comptime _L0_W: Int = NRC_HIDDEN_DIM * NRC_INPUT_DIM    # 4096
comptime _L0_B: Int = NRC_HIDDEN_DIM                    # 64
comptime _L1_W: Int = NRC_HIDDEN_DIM * NRC_HIDDEN_DIM   # 4096
comptime _L1_B: Int = NRC_HIDDEN_DIM                    # 64
comptime _L2_W: Int = NRC_HIDDEN_DIM * NRC_HIDDEN_DIM   # 4096
comptime _L2_B: Int = NRC_HIDDEN_DIM                    # 64
comptime _L3_W: Int = NRC_OUTPUT_DIM * NRC_HIDDEN_DIM   # 192
comptime _L3_B: Int = NRC_OUTPUT_DIM                    # 3

comptime _OFF_W0: Int = 0
comptime _OFF_B0: Int = _OFF_W0 + _L0_W
comptime _OFF_W1: Int = _OFF_B0 + _L0_B
comptime _OFF_B1: Int = _OFF_W1 + _L1_W
comptime _OFF_W2: Int = _OFF_B1 + _L1_B
comptime _OFF_B2: Int = _OFF_W2 + _L2_W
comptime _OFF_W3: Int = _OFF_B2 + _L2_B
comptime _OFF_B3: Int = _OFF_W3 + _L3_W
comptime NRC_MLP_PARAM_COUNT: Int = _OFF_B3 + _L3_B  # 12,675 floats


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _spatial_hash(ix: Int, iy: Int, iz: Int, table_size: Int) -> Int:
    var h = (
        UInt32(ix) * UInt32(1)
        ^ UInt32(iy) * UInt32(2654435761)
        ^ UInt32(iz) * UInt32(805459861)
    )
    return Int(h % UInt32(table_size))


@always_inline
def _level_resolution(level: Int, base_res: Float32, growth: Float32) -> Float32:
    var r = base_res
    for _ in range(level):
        r *= growth
    return floor(r)


@always_inline
def _xorshift32(mut state: UInt32) -> Float32:
    var x = state
    x ^= x << UInt32(13)
    x ^= x >> UInt32(17)
    x ^= x << UInt32(5)
    state = x
    return Float32(x & UInt32(0x00FFFFFF)) / Float32(16777216.0)


@always_inline
def _softplus(x: Float32) -> Float32:
    if x > Float32(16.0):
        return x
    if x < Float32(-16.0):
        return Float32(1.0e-7)
    return log(Float32(1.0) + exp(x))


@always_inline
def _softplus_grad(x: Float32) -> Float32:
    var cx = _clamp(x, Float32(-16.0), Float32(16.0))
    return Float32(1.0) / (Float32(1.0) + exp(-cx))


# ---------------------------------------------------------------------------
# Query & Self-Supervised Training Sample Types
# ---------------------------------------------------------------------------


@fieldwise_init
struct NrcQuery(Copyable, ImplicitlyCopyable, Movable):
    """Single radiance cache query `(pos, normal, view_dir, roughness)`."""

    var pos: Vec3
    var normal: Vec3
    var view_dir: Vec3
    var roughness: Float32


@fieldwise_init
struct NrcTrainSample(Copyable, ImplicitlyCopyable, Movable):
    """Sparse multi-bounce training suffix target `(query, target_rgb, weight)`."""

    var query: NrcQuery
    var target_rgb: Vec3
    var weight: Float32


def pack_queries_f32(queries: List[NrcQuery]) -> List[Float32]:
    """Pack queries into flat `[N * 10]` float32 buffer (`px,py,pz, nx,ny,nz, vx,vy,vz, rough`) for `SharedGpuBuffer`."""
    var n = len(queries)
    var out = List[Float32](length=n * 10, fill=Float32(0.0))
    for i in range(n):
        var b = i * 10
        out[b] = queries[i].pos.x
        out[b + 1] = queries[i].pos.y
        out[b + 2] = queries[i].pos.z
        out[b + 3] = queries[i].normal.x
        out[b + 4] = queries[i].normal.y
        out[b + 5] = queries[i].normal.z
        out[b + 6] = queries[i].view_dir.x
        out[b + 7] = queries[i].view_dir.y
        out[b + 8] = queries[i].view_dir.z
        out[b + 9] = queries[i].roughness
    return out^


def unpack_radiance_f32(buf: List[Float32]) -> List[Vec3]:
    """Unpack flat `[N * 3]` float32 RGB irradiance buffer into `List[Vec3]`."""
    var n = len(buf) // 3
    var out = List[Vec3](capacity=n)
    for i in range(n):
        out.append(Vec3(buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]))
    return out^


# ---------------------------------------------------------------------------
# Feature Encoding (16-Level Hash Grid + 32-Dim Directional/Material Encoding)
# ---------------------------------------------------------------------------


@always_inline
def _encode_sh9(dx: Float32, dy: Float32, dz: Float32, dst: FP):
    """L0..L2 real spherical harmonics basis (9 floats)."""
    dst.unsafe_offset(0).unsafe_store(Float32(0.28209479))
    dst.unsafe_offset(1).unsafe_store(Float32(0.48860251) * dy)
    dst.unsafe_offset(2).unsafe_store(Float32(0.48860251) * dz)
    dst.unsafe_offset(3).unsafe_store(Float32(0.48860251) * dx)
    dst.unsafe_offset(4).unsafe_store(Float32(1.09254843) * dx * dy)
    dst.unsafe_offset(5).unsafe_store(Float32(1.09254843) * dy * dz)
    dst.unsafe_offset(6).unsafe_store(Float32(0.31539157) * (Float32(3.0) * dz * dz - Float32(1.0)))
    dst.unsafe_offset(7).unsafe_store(Float32(1.09254843) * dx * dz)
    dst.unsafe_offset(8).unsafe_store(Float32(0.54627422) * (dx * dx - dy * dy))


@always_inline
def _encode_aux_features(
    px: Float32,
    py: Float32,
    pz: Float32,
    nx: Float32,
    ny: Float32,
    nz: Float32,
    vx: Float32,
    vy: Float32,
    vz: Float32,
    rough: Float32,
    dst: FP,
):
    """Fill 32 directional + roughness + normalized position floats into `dst[0..31]`."""
    _encode_sh9(nx, ny, nz, dst)                                 # 0..8
    _encode_sh9(vx, vy, vz, dst.unsafe_offset(9))                # 9..17
    var r = _clamp(rough, Float32(0.0), Float32(1.0))
    # 8-bin one-blob Gaussian roughness encoding (18..25)
    for b in range(8):
        var center = (Float32(b) + Float32(0.5)) / Float32(8.0)
        var d = (r - center) * Float32(8.0)
        dst.unsafe_offset(18 + b).unsafe_store(exp(Float32(-0.5) * d * d))
    # Normalized position & dot(N, V) hints (26..31)
    var ndotv = max(Float32(0.0), nx * vx + ny * vy + nz * vz)
    dst.unsafe_offset(26).unsafe_store(px)
    dst.unsafe_offset(27).unsafe_store(py)
    dst.unsafe_offset(28).unsafe_store(pz)
    dst.unsafe_offset(29).unsafe_store(ndotv)
    dst.unsafe_offset(30).unsafe_store(Float32(1.0) - ndotv)
    dst.unsafe_offset(31).unsafe_store(Float32(1.0))


@always_inline
def _encode_hash_grid_sample(
    px: Float32,
    py: Float32,
    pz: Float32,
    hash_table: FP,
    hash_size: Int,
    base_res: Float32,
    growth: Float32,
    dst: FP,
):
    """Trilinear lookup across all 16 spatial hash levels -> 32 floats in `dst[0..31]`."""
    var level_stride = hash_size * NRC_FEATURES_PER_LEVEL
    var res = base_res
    for lvl in range(NRC_NUM_LEVELS):
        var r = floor(res)
        var sx = px * r
        var sy = py * r
        var sz = pz * r
        var x0 = Int(floor(sx))
        var y0 = Int(floor(sy))
        var z0 = Int(floor(sz))
        var fx = sx - Float32(x0)
        var fy = sy - Float32(y0)
        var fz = sz - Float32(z0)
        var wx0 = Float32(1.0) - fx
        var wy0 = Float32(1.0) - fy
        var wz0 = Float32(1.0) - fz

        var f0: Float32 = 0.0
        var f1: Float32 = 0.0
        var lbase = lvl * level_stride
        for dz in range(2):
            var wz = wz0 if dz == 0 else fz
            for dy in range(2):
                var wy = wy0 if dy == 0 else fy
                for dx in range(2):
                    var wx = wx0 if dx == 0 else fx
                    var w = wx * wy * wz
                    var h = _spatial_hash(x0 + dx, y0 + dy, z0 + dz, hash_size)
                    var off = lbase + h * NRC_FEATURES_PER_LEVEL
                    f0 += w * hash_table.unsafe_offset(off).unsafe_load()
                    f1 += w * hash_table.unsafe_offset(off + 1).unsafe_load()
        dst.unsafe_offset(lvl * 2).unsafe_store(f0)
        dst.unsafe_offset(lvl * 2 + 1).unsafe_store(f1)
        res *= growth


# ---------------------------------------------------------------------------
# MAX GPU Fused Inference Kernel (16-Level Hash Grid + 4-Layer 64-Wide ReLU MLP)
# ---------------------------------------------------------------------------


def _nrc_infer_gpu_kernel(
    queries: FP,     # [N * 10]
    hash_table: FP,  # [16 * hash_size * 2]
    mlp_params: FP,  # [NRC_MLP_PARAM_COUNT]
    out_rgb: FP,     # [N * 3]
    num_queries: Int32,
    hash_size: Int32,
    bbox_min_x: Float32,
    bbox_min_y: Float32,
    bbox_min_z: Float32,
    inv_extent_x: Float32,
    inv_extent_y: Float32,
    inv_extent_z: Float32,
    base_res: Float32,
    growth: Float32,
):
    """Fused 16-level spatial hash grid + 4-layer 64-wide ReLU MLP inference on MAX GPU."""
    var tid = Int(global_idx.x)
    if tid >= Int(num_queries):
        return

    var qb = tid * 10
    var px = _clamp((queries.unsafe_offset(qb).unsafe_load() - bbox_min_x) * inv_extent_x, Float32(0.0), Float32(0.9999))
    var py = _clamp((queries.unsafe_offset(qb + 1).unsafe_load() - bbox_min_y) * inv_extent_y, Float32(0.0), Float32(0.9999))
    var pz = _clamp((queries.unsafe_offset(qb + 2).unsafe_load() - bbox_min_z) * inv_extent_z, Float32(0.0), Float32(0.9999))
    var nx = queries.unsafe_offset(qb + 3).unsafe_load()
    var ny = queries.unsafe_offset(qb + 4).unsafe_load()
    var nz = queries.unsafe_offset(qb + 5).unsafe_load()
    var vx = queries.unsafe_offset(qb + 6).unsafe_load()
    var vy = queries.unsafe_offset(qb + 7).unsafe_load()
    var vz = queries.unsafe_offset(qb + 8).unsafe_load()
    var rough = queries.unsafe_offset(qb + 9).unsafe_load()

    var a0 = stack_allocation[NRC_INPUT_DIM, Float32]()
    var a1 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
    var a2 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
    var a3 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))

    var a0p = FP(unsafe_from_address=Int(a0))
    _encode_hash_grid_sample(px, py, pz, hash_table, Int(hash_size), base_res, growth, a0p)
    _encode_aux_features(px, py, pz, nx, ny, nz, vx, vy, vz, rough, a0p.unsafe_offset(NRC_HASH_FEAT_DIM))

    # Layer 0: 64 -> 64 + ReLU
    for o in range(NRC_HIDDEN_DIM):
        var acc = mlp_params.unsafe_offset(_OFF_B0 + o).unsafe_load()
        var wb = _OFF_W0 + o * NRC_INPUT_DIM
        for i in range(NRC_INPUT_DIM):
            acc += mlp_params.unsafe_offset(wb + i).unsafe_load() * a0[unsafe_offset=i]
        a1[o] = max(Float32(0.0), acc)

    # Layer 1: 64 -> 64 + ReLU
    for o in range(NRC_HIDDEN_DIM):
        var acc = mlp_params.unsafe_offset(_OFF_B1 + o).unsafe_load()
        var wb = _OFF_W1 + o * NRC_HIDDEN_DIM
        for i in range(NRC_HIDDEN_DIM):
            acc += mlp_params.unsafe_offset(wb + i).unsafe_load() * a1[i]
        a2[o] = max(Float32(0.0), acc)

    # Layer 2: 64 -> 64 + ReLU
    for o in range(NRC_HIDDEN_DIM):
        var acc = mlp_params.unsafe_offset(_OFF_B2 + o).unsafe_load()
        var wb = _OFF_W2 + o * NRC_HIDDEN_DIM
        for i in range(NRC_HIDDEN_DIM):
            acc += mlp_params.unsafe_offset(wb + i).unsafe_load() * a2[i]
        a3[o] = max(Float32(0.0), acc)

    # Layer 3: 64 -> 3 + softplus non-negative RGB irradiance
    var ob = tid * 3
    for o in range(NRC_OUTPUT_DIM):
        var acc = mlp_params.unsafe_offset(_OFF_B3 + o).unsafe_load()
        var wb = _OFF_W3 + o * NRC_HIDDEN_DIM
        for i in range(NRC_HIDDEN_DIM):
            acc += mlp_params.unsafe_offset(wb + i).unsafe_load() * a3[i]
        out_rgb.unsafe_offset(ob + o).unsafe_store(_softplus(acc))


# ---------------------------------------------------------------------------
# NeuralRadianceCache: Online Self-Supervised Training + EMA + Scene-Cut Reset
# ---------------------------------------------------------------------------


struct NeuralRadianceCache(Movable):
    """Pure-Mojo 16-level Spatial Hash Grid + 4-layer 64-wide ReLU MLP Neural Radiance Cache."""

    var hash_size: Int
    var base_res: Float32
    var growth: Float32
    var bbox_min: Vec3
    var bbox_max: Vec3
    var ema_decay: Float32
    var step: Int
    var cut_generation: Int

    # Live weights + EMA weights (temporally smoothed inference)
    var hash_live: List[Float32]
    var hash_ema: List[Float32]
    var mlp_live: List[Float32]
    var mlp_ema: List[Float32]

    # Adam optimizer state (MLP dense + hash table sparse-step tracked)
    var mlp_m: List[Float32]
    var mlp_v: List[Float32]
    var hash_m: List[Float32]
    var hash_v: List[Float32]
    var hash_grad: List[Float32]
    var hash_stamp: List[Int]
    var hash_steps: List[Int]
    var stamp_counter: Int

    # Persistent shared MAX GPU DeviceContext & resident buffers (no per-call DeviceContext creation)
    var gpu_ctx: Optional[DeviceContext]
    var gpu_stream: Int
    var d_hash: Optional[DeviceBuffer[DType.float32]]
    var d_mlp: Optional[DeviceBuffer[DType.float32]]
    var h_hash: Optional[HostBuffer[DType.float32]]
    var h_mlp: Optional[HostBuffer[DType.float32]]
    var d_q: Optional[DeviceBuffer[DType.float32]]
    var d_out: Optional[DeviceBuffer[DType.float32]]
    var h_q: Optional[HostBuffer[DType.float32]]
    var h_out: Optional[HostBuffer[DType.float32]]
    var gpu_q_cap: Int
    var gpu_weights_dirty: Bool
    var gpu_weights_ema: Bool
    var gpu_weight_uploads: Int

    def __init__(
        out self,
        hash_size: Int = NRC_DEFAULT_HASH_SIZE,
        bbox_min: Vec3 = Vec3(-8.0, -2.0, -8.0),
        bbox_max: Vec3 = Vec3(8.0, 8.0, 8.0),
        base_res: Float32 = 8.0,
        max_res: Float32 = 512.0,
        ema_decay: Float32 = 0.95,
        seed: UInt32 = 0x5EED1234,
    ):
        var hs = max(64, hash_size)
        self.hash_size = hs
        self.base_res = max(Float32(2.0), base_res)
        var ratio = max(Float32(2.0), max_res / self.base_res)
        self.growth = exp(log(ratio) / Float32(NRC_NUM_LEVELS - 1))
        self.bbox_min = bbox_min
        self.bbox_max = bbox_max
        self.ema_decay = _clamp(ema_decay, Float32(0.0), Float32(0.999))
        self.step = 0
        self.cut_generation = 0

        var htotal = NRC_NUM_LEVELS * hs * NRC_FEATURES_PER_LEVEL
        self.hash_live = List[Float32](length=htotal, fill=Float32(0.0))
        self.hash_ema = List[Float32](length=htotal, fill=Float32(0.0))
        self.mlp_live = List[Float32](length=NRC_MLP_PARAM_COUNT, fill=Float32(0.0))
        self.mlp_ema = List[Float32](length=NRC_MLP_PARAM_COUNT, fill=Float32(0.0))
        self.mlp_m = List[Float32](length=NRC_MLP_PARAM_COUNT, fill=Float32(0.0))
        self.mlp_v = List[Float32](length=NRC_MLP_PARAM_COUNT, fill=Float32(0.0))
        self.hash_m = List[Float32](length=htotal, fill=Float32(0.0))
        self.hash_v = List[Float32](length=htotal, fill=Float32(0.0))
        self.hash_grad = List[Float32](length=htotal, fill=Float32(0.0))
        self.hash_stamp = List[Int](length=htotal, fill=0)
        self.hash_steps = List[Int](length=htotal, fill=0)
        self.stamp_counter = 0

        self.gpu_ctx = None
        self.gpu_stream = 0
        self.d_hash = None
        self.d_mlp = None
        self.h_hash = None
        self.h_mlp = None
        self.d_q = None
        self.d_out = None
        self.h_q = None
        self.h_out = None
        self.gpu_q_cap = 0
        self.gpu_weights_dirty = True
        self.gpu_weights_ema = True
        self.gpu_weight_uploads = 0

        self._init_weights(seed)

    def attach_gpu_context(mut self, ctx: DeviceContext):
        """Attach a shared persistent MAX GPU `DeviceContext` (reused across all GPU inference calls)."""
        self.gpu_ctx = ctx
        self.gpu_stream = max_stream_handle(ctx)
        self.d_hash = None
        self.d_mlp = None
        self.h_hash = None
        self.h_mlp = None
        self.d_q = None
        self.d_out = None
        self.h_q = None
        self.h_out = None
        self.gpu_q_cap = 0
        self.gpu_weights_dirty = True

    def stream_handle(self) -> Int:
        return self.gpu_stream

    def _init_weights(mut self, seed: UInt32):
        var rng = seed if seed != 0 else UInt32(0x13579BDF)
        var htotal = len(self.hash_live)
        for i in range(htotal):
            var u = (_xorshift32(rng) * Float32(2.0) - Float32(1.0)) * Float32(1.0e-3)
            self.hash_live[i] = u
            self.hash_ema[i] = u
            self.hash_m[i] = Float32(0.0)
            self.hash_v[i] = Float32(0.0)
            self.hash_grad[i] = Float32(0.0)
            self.hash_stamp[i] = 0
            self.hash_steps[i] = 0

        # He/Kaiming initialization for 64-wide ReLU layers
        var s_hid = sqrt(Float32(2.0) / Float32(NRC_HIDDEN_DIM))
        var s_out = sqrt(Float32(1.0) / Float32(NRC_HIDDEN_DIM))
        for i in range(NRC_MLP_PARAM_COUNT):
            self.mlp_m[i] = Float32(0.0)
            self.mlp_v[i] = Float32(0.0)
            var is_bias = (
                (i >= _OFF_B0 and i < _OFF_W1)
                or (i >= _OFF_B1 and i < _OFF_W2)
                or (i >= _OFF_B2 and i < _OFF_W3)
                or (i >= _OFF_B3)
            )
            var v: Float32 = 0.0
            if not is_bias:
                var scale = s_out if i >= _OFF_W3 else s_hid
                v = (_xorshift32(rng) * Float32(2.0) - Float32(1.0)) * scale
            self.mlp_live[i] = v
            self.mlp_ema[i] = v
        self.step = 0
        self.stamp_counter = 0
        self.gpu_weights_dirty = True

    def reset_on_scene_cut(mut self, seed: UInt32 = 0x5EED1234):
        """Instant cache wipe on camera/scene cut so stale GI never ghosts across cuts."""
        self.cut_generation += 1
        self._init_weights(seed ^ UInt32(self.cut_generation * 2654435761))

    def _norm_pos(self, p: Vec3) -> Tuple[Float32, Float32, Float32]:
        var ex = max(Float32(1.0e-3), self.bbox_max.x - self.bbox_min.x)
        var ey = max(Float32(1.0e-3), self.bbox_max.y - self.bbox_min.y)
        var ez = max(Float32(1.0e-3), self.bbox_max.z - self.bbox_min.z)
        return (
            _clamp((p.x - self.bbox_min.x) / ex, Float32(0.0), Float32(0.9999)),
            _clamp((p.y - self.bbox_min.y) / ey, Float32(0.0), Float32(0.9999)),
            _clamp((p.z - self.bbox_min.z) / ez, Float32(0.0), Float32(0.9999)),
        )

    def infer_single(self, q: NrcQuery, use_ema: Bool = True) -> Vec3:
        """Query RGB indirect irradiance for a single surface point (EMA or live weights)."""
        var px, py, pz = self._norm_pos(q.pos)
        var hptr = FP(unsafe_from_address=Int(self.hash_ema.unsafe_ptr() if use_ema else self.hash_live.unsafe_ptr()))
        var mptr = FP(unsafe_from_address=Int(self.mlp_ema.unsafe_ptr() if use_ema else self.mlp_live.unsafe_ptr()))

        var a0 = stack_allocation[NRC_INPUT_DIM, Float32]()
        var a1 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
        var a2 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
        var a3 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
        var a0p = FP(unsafe_from_address=Int(a0))
        _encode_hash_grid_sample(px, py, pz, hptr, self.hash_size, self.base_res, self.growth, a0p)
        _encode_aux_features(
            px, py, pz,
            q.normal.x, q.normal.y, q.normal.z,
            q.view_dir.x, q.view_dir.y, q.view_dir.z,
            q.roughness,
            a0p.unsafe_offset(NRC_HASH_FEAT_DIM),
        )

        for o in range(NRC_HIDDEN_DIM):
            var acc = mptr.unsafe_offset(_OFF_B0 + o).unsafe_load()
            var wb = _OFF_W0 + o * NRC_INPUT_DIM
            for i in range(NRC_INPUT_DIM):
                acc += mptr.unsafe_offset(wb + i).unsafe_load() * a0[unsafe_offset=i]
            a1[o] = max(Float32(0.0), acc)

        for o in range(NRC_HIDDEN_DIM):
            var acc = mptr.unsafe_offset(_OFF_B1 + o).unsafe_load()
            var wb = _OFF_W1 + o * NRC_HIDDEN_DIM
            for i in range(NRC_HIDDEN_DIM):
                acc += mptr.unsafe_offset(wb + i).unsafe_load() * a1[i]
            a2[o] = max(Float32(0.0), acc)

        for o in range(NRC_HIDDEN_DIM):
            var acc = mptr.unsafe_offset(_OFF_B2 + o).unsafe_load()
            var wb = _OFF_W2 + o * NRC_HIDDEN_DIM
            for i in range(NRC_HIDDEN_DIM):
                acc += mptr.unsafe_offset(wb + i).unsafe_load() * a2[i]
            a3[o] = max(Float32(0.0), acc)

        var out_r = Float32(0.0)
        var out_g = Float32(0.0)
        var out_b = Float32(0.0)
        for o in range(NRC_OUTPUT_DIM):
            var acc = mptr.unsafe_offset(_OFF_B3 + o).unsafe_load()
            var wb = _OFF_W3 + o * NRC_HIDDEN_DIM
            for i in range(NRC_HIDDEN_DIM):
                acc += mptr.unsafe_offset(wb + i).unsafe_load() * a3[i]
            var v = _softplus(acc)
            if o == 0:
                out_r = v
            elif o == 1:
                out_g = v
            else:
                out_b = v
        return Vec3(out_r, out_g, out_b)

    def infer_batch(self, queries: List[NrcQuery], use_ema: Bool = True) -> List[Vec3]:
        """Batch CPU radiance cache inference."""
        var out = List[Vec3](capacity=len(queries))
        for i in range(len(queries)):
            out.append(self.infer_single(queries[i], use_ema=use_ema))
        return out^

    def _ensure_gpu_weights(mut self, use_ema: Bool) raises:
        if not self.gpu_ctx:
            var ctx = DeviceContext()
            self.gpu_stream = max_stream_handle(ctx)
            self.gpu_ctx = ctx^
        ref ctx = self.gpu_ctx.value()
        var htotal = len(self.hash_live)
        if not self.d_hash or not self.d_mlp:
            self.h_hash = ctx.enqueue_create_host_buffer[DType.float32](htotal)
            self.h_mlp = ctx.enqueue_create_host_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            self.d_hash = ctx.enqueue_create_buffer[DType.float32](htotal)
            self.d_mlp = ctx.enqueue_create_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            ctx.synchronize()
            self.gpu_weights_dirty = True
        if self.gpu_weights_dirty or self.gpu_weights_ema != use_ema:
            var hash_src = Int(self.hash_ema.unsafe_ptr() if use_ema else self.hash_live.unsafe_ptr())
            var mlp_src = Int(self.mlp_ema.unsafe_ptr() if use_ema else self.mlp_live.unsafe_ptr())
            _ = external_call["memcpy", Int](Int(self.h_hash.value().unsafe_ptr()), hash_src, htotal * 4)
            _ = external_call["memcpy", Int](Int(self.h_mlp.value().unsafe_ptr()), mlp_src, NRC_MLP_PARAM_COUNT * 4)
            ctx.enqueue_copy(self.d_hash.value(), self.h_hash.value())
            ctx.enqueue_copy(self.d_mlp.value(), self.h_mlp.value())
            self.gpu_weights_dirty = False
            self.gpu_weights_ema = use_ema
            self.gpu_weight_uploads += 1

    def infer_device_buffers_gpu(
        mut self,
        d_queries: FP,
        d_out: FP,
        n: Int,
        use_ema: Bool = True,
        sync: Bool = False,
    ) raises:
        """Run `_nrc_infer_gpu_kernel` directly on GPU device pointers (zero-copy `SharedGpuBuffer` compatible)."""
        if n <= 0:
            return
        self._ensure_gpu_weights(use_ema)
        ref ctx = self.gpu_ctx.value()
        var ex = max(Float32(1.0e-3), self.bbox_max.x - self.bbox_min.x)
        var ey = max(Float32(1.0e-3), self.bbox_max.y - self.bbox_min.y)
        var ez = max(Float32(1.0e-3), self.bbox_max.z - self.bbox_min.z)
        var block = 128
        var grid = (n + block - 1) // block
        ctx.enqueue_function[_nrc_infer_gpu_kernel](
            d_queries,
            _dptr(self.d_hash.value()),
            _dptr(self.d_mlp.value()),
            d_out,
            Int32(n),
            Int32(self.hash_size),
            self.bbox_min.x,
            self.bbox_min.y,
            self.bbox_min.z,
            Float32(1.0) / ex,
            Float32(1.0) / ey,
            Float32(1.0) / ez,
            self.base_res,
            self.growth,
            grid_dim=grid,
            block_dim=block,
        )
        if sync:
            ctx.synchronize()

    def infer_batch_gpu(mut self, queries: List[NrcQuery], use_ema: Bool = True) raises -> List[Vec3]:
        """Batch MAX GPU inference reusing the persistent shared `DeviceContext` and resident weights."""
        var n = len(queries)
        if n == 0:
            return List[Vec3]()
        var packed = pack_queries_f32(queries)
        self._ensure_gpu_weights(use_ema)
        ref ctx = self.gpu_ctx.value()
        if n > self.gpu_q_cap or not self.d_q or not self.d_out:
            self.gpu_q_cap = max(n, 64)
            self.h_q = ctx.enqueue_create_host_buffer[DType.float32](self.gpu_q_cap * 10)
            self.h_out = ctx.enqueue_create_host_buffer[DType.float32](self.gpu_q_cap * 3)
            self.d_q = ctx.enqueue_create_buffer[DType.float32](self.gpu_q_cap * 10)
            self.d_out = ctx.enqueue_create_buffer[DType.float32](self.gpu_q_cap * 3)
            ctx.synchronize()

        _ = external_call["memcpy", Int](Int(self.h_q.value().unsafe_ptr()), Int(packed.unsafe_ptr()), n * 10 * 4)
        var _ka_packed = Int(Pointer(to=packed))
        _ = _ka_packed

        ctx.enqueue_copy(
            self.d_q.value().create_sub_buffer[DType.float32](0, n * 10),
            self.h_q.value().create_sub_buffer[DType.float32](0, n * 10),
        )
        self.infer_device_buffers_gpu(_dptr(self.d_q.value()), _dptr(self.d_out.value()), n, use_ema=use_ema, sync=False)
        ctx.enqueue_copy(
            self.h_out.value().create_sub_buffer[DType.float32](0, n * 3),
            self.d_out.value().create_sub_buffer[DType.float32](0, n * 3),
        )
        ctx.synchronize()

        ref h_out = self.h_out.value()
        var out = List[Vec3](capacity=n)
        for i in range(n):
            out.append(Vec3(h_out[i * 3], h_out[i * 3 + 1], h_out[i * 3 + 2]))
        return out^

    def train_step(
        mut self,
        samples: List[NrcTrainSample],
        lr: Float32 = 1.0e-2,
    ) -> Float32:
        """Run one online self-supervised forward/backward Adam step + EMA update; returns batch MSE."""
        var batch_n = len(samples)
        if batch_n == 0:
            return Float32(0.0)

        self.step += 1
        self.stamp_counter += 1
        self.gpu_weights_dirty = True
        var cur_stamp = self.stamp_counter
        var inv_batch = Float32(1.0) / Float32(batch_n)

        var mlp_grad = List[Float32](length=NRC_MLP_PARAM_COUNT, fill=Float32(0.0))
        var touched_hash = List[Int]()
        var total_mse: Float32 = 0.0

        var hptr = FP(unsafe_from_address=Int(self.hash_live.unsafe_ptr()))
        var level_stride = self.hash_size * NRC_FEATURES_PER_LEVEL

        # Accumulate exact reverse-mode gradients across the sparse training suffix batch
        for s in range(batch_n):
            var q = samples[s].query
            var tgt = samples[s].target_rgb
            var sw = max(Float32(0.0), samples[s].weight)
            if sw == Float32(0.0):
                continue

            var px, py, pz = self._norm_pos(q.pos)

            var a0 = stack_allocation[NRC_INPUT_DIM, Float32]()
            var z1 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            var a1 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            var z2 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            var a2 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            var z3 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            var a3 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            var z4 = StaticTuple[Float32, NRC_OUTPUT_DIM](fill=Float32(0.0))
            var pred = StaticTuple[Float32, NRC_OUTPUT_DIM](fill=Float32(0.0))

            var a0p = FP(unsafe_from_address=Int(a0))
            _encode_hash_grid_sample(px, py, pz, hptr, self.hash_size, self.base_res, self.growth, a0p)
            _encode_aux_features(
                px, py, pz,
                q.normal.x, q.normal.y, q.normal.z,
                q.view_dir.x, q.view_dir.y, q.view_dir.z,
                q.roughness,
                a0p.unsafe_offset(NRC_HASH_FEAT_DIM),
            )

            # Forward MLP
            for o in range(NRC_HIDDEN_DIM):
                var acc = self.mlp_live[_OFF_B0 + o]
                var wb = _OFF_W0 + o * NRC_INPUT_DIM
                for i in range(NRC_INPUT_DIM):
                    acc += self.mlp_live[wb + i] * a0[unsafe_offset=i]
                z1[o] = acc
                a1[o] = max(Float32(0.0), acc)

            for o in range(NRC_HIDDEN_DIM):
                var acc = self.mlp_live[_OFF_B1 + o]
                var wb = _OFF_W1 + o * NRC_HIDDEN_DIM
                for i in range(NRC_HIDDEN_DIM):
                    acc += self.mlp_live[wb + i] * a1[i]
                z2[o] = acc
                a2[o] = max(Float32(0.0), acc)

            for o in range(NRC_HIDDEN_DIM):
                var acc = self.mlp_live[_OFF_B2 + o]
                var wb = _OFF_W2 + o * NRC_HIDDEN_DIM
                for i in range(NRC_HIDDEN_DIM):
                    acc += self.mlp_live[wb + i] * a2[i]
                z3[o] = acc
                a3[o] = max(Float32(0.0), acc)

            for o in range(NRC_OUTPUT_DIM):
                var acc = self.mlp_live[_OFF_B3 + o]
                var wb = _OFF_W3 + o * NRC_HIDDEN_DIM
                for i in range(NRC_HIDDEN_DIM):
                    acc += self.mlp_live[wb + i] * a3[i]
                z4[o] = acc
                pred[o] = _softplus(acc)

            # MSE loss & output gradient
            var d_z4 = StaticTuple[Float32, NRC_OUTPUT_DIM](fill=Float32(0.0))
            var err_r = pred[0] - tgt.x
            var err_g = pred[1] - tgt.y
            var err_b = pred[2] - tgt.z
            total_mse += (err_r * err_r + err_g * err_g + err_b * err_b) / Float32(3.0)
            var gscale = (Float32(2.0) / Float32(3.0)) * inv_batch * sw
            d_z4[0] = err_r * gscale * _softplus_grad(z4[0])
            d_z4[1] = err_g * gscale * _softplus_grad(z4[1])
            d_z4[2] = err_b * gscale * _softplus_grad(z4[2])

            # Backprop Layer 3
            var d_a3 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            for o in range(NRC_OUTPUT_DIM):
                var go = d_z4[o]
                mlp_grad[_OFF_B3 + o] += go
                var wb = _OFF_W3 + o * NRC_HIDDEN_DIM
                for i in range(NRC_HIDDEN_DIM):
                    mlp_grad[wb + i] += go * a3[i]
                    d_a3[i] += go * self.mlp_live[wb + i]

            # Backprop Layer 2
            var d_a2 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            for o in range(NRC_HIDDEN_DIM):
                if z3[o] <= Float32(0.0):
                    continue
                var go = d_a3[o]
                mlp_grad[_OFF_B2 + o] += go
                var wb = _OFF_W2 + o * NRC_HIDDEN_DIM
                for i in range(NRC_HIDDEN_DIM):
                    mlp_grad[wb + i] += go * a2[i]
                    d_a2[i] += go * self.mlp_live[wb + i]

            # Backprop Layer 1
            var d_a1 = StaticTuple[Float32, NRC_HIDDEN_DIM](fill=Float32(0.0))
            for o in range(NRC_HIDDEN_DIM):
                if z2[o] <= Float32(0.0):
                    continue
                var go = d_a2[o]
                mlp_grad[_OFF_B1 + o] += go
                var wb = _OFF_W1 + o * NRC_HIDDEN_DIM
                for i in range(NRC_HIDDEN_DIM):
                    mlp_grad[wb + i] += go * a1[i]
                    d_a1[i] += go * self.mlp_live[wb + i]

            # Backprop Layer 0 -> spatial hash grid inputs (0..31)
            var d_hash_in = StaticTuple[Float32, NRC_HASH_FEAT_DIM](fill=Float32(0.0))
            for o in range(NRC_HIDDEN_DIM):
                if z1[o] <= Float32(0.0):
                    continue
                var go = d_a1[o]
                mlp_grad[_OFF_B0 + o] += go
                var wb = _OFF_W0 + o * NRC_INPUT_DIM
                for i in range(NRC_INPUT_DIM):
                    mlp_grad[wb + i] += go * a0[unsafe_offset=i]
                for i in range(NRC_HASH_FEAT_DIM):
                    d_hash_in[i] += go * self.mlp_live[wb + i]

            # Scatter trilinear gradients back into the 16-level spatial hash grid
            var res = self.base_res
            for lvl in range(NRC_NUM_LEVELS):
                var r = floor(res)
                var sx = px * r
                var sy = py * r
                var sz = pz * r
                var x0 = Int(floor(sx))
                var y0 = Int(floor(sy))
                var z0 = Int(floor(sz))
                var fx = sx - Float32(x0)
                var fy = sy - Float32(y0)
                var fz = sz - Float32(z0)
                var wx0 = Float32(1.0) - fx
                var wy0 = Float32(1.0) - fy
                var wz0 = Float32(1.0) - fz
                var g0 = d_hash_in[lvl * 2]
                var g1 = d_hash_in[lvl * 2 + 1]
                var lbase = lvl * level_stride

                for dz in range(2):
                    var wz = wz0 if dz == 0 else fz
                    for dy in range(2):
                        var wy = wy0 if dy == 0 else fy
                        for dx in range(2):
                            var wx = wx0 if dx == 0 else fx
                            var w = wx * wy * wz
                            var h = _spatial_hash(x0 + dx, y0 + dy, z0 + dz, self.hash_size)
                            var off0 = lbase + h * NRC_FEATURES_PER_LEVEL
                            var off1 = off0 + 1
                            if self.hash_stamp[off0] != cur_stamp:
                                self.hash_stamp[off0] = cur_stamp
                                self.hash_grad[off0] = Float32(0.0)
                                touched_hash.append(off0)
                            self.hash_grad[off0] += w * g0
                            if self.hash_stamp[off1] != cur_stamp:
                                self.hash_stamp[off1] = cur_stamp
                                self.hash_grad[off1] = Float32(0.0)
                                touched_hash.append(off1)
                            self.hash_grad[off1] += w * g1
                res *= self.growth

        # Dense Adam + EMA update for MLP weights
        var beta1: Float32 = 0.9
        var beta2: Float32 = 0.99
        var eps: Float32 = 1.0e-8
        var b1_pow = Float32(1.0)
        var b2_pow = Float32(1.0)
        var steps_clamped = min(self.step, 1000)
        for _ in range(steps_clamped):
            b1_pow *= beta1
            b2_pow *= beta2
        var inv_b1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b1_pow)
        var inv_b2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b2_pow)
        var decay = self.ema_decay
        var one_m_decay = Float32(1.0) - decay

        for i in range(NRC_MLP_PARAM_COUNT):
            var g = _clamp(mlp_grad[i], Float32(-10.0), Float32(10.0))
            var m = beta1 * self.mlp_m[i] + (Float32(1.0) - beta1) * g
            var v = beta2 * self.mlp_v[i] + (Float32(1.0) - beta2) * g * g
            self.mlp_m[i] = m
            self.mlp_v[i] = v
            var mh = m * inv_b1
            var vh = v * inv_b2
            var updated = self.mlp_live[i] - lr * mh / (sqrt(vh) + eps)
            self.mlp_live[i] = updated
            self.mlp_ema[i] = decay * self.mlp_ema[i] + one_m_decay * updated

        # Sparse Adam + EMA update for touched spatial hash table entries
        var hash_lr = lr * Float32(2.0)
        for ti in range(len(touched_hash)):
            var idx = touched_hash[ti]
            var g = _clamp(self.hash_grad[idx], Float32(-10.0), Float32(10.0))
            self.hash_steps[idx] += 1
            var m = beta1 * self.hash_m[idx] + (Float32(1.0) - beta1) * g
            var v = beta2 * self.hash_v[idx] + (Float32(1.0) - beta2) * g * g
            self.hash_m[idx] = m
            self.hash_v[idx] = v
            var ts = self.hash_steps[idx]
            var hb1 = Float32(1.0) - (beta1 if ts == 1 else (beta1 * beta1 if ts == 2 else Float32(0.0)))
            var hb2 = Float32(1.0) - (beta2 if ts == 1 else (beta2 * beta2 if ts == 2 else Float32(0.0)))
            var mh = m / max(Float32(0.1), hb1)
            var vh = v / max(Float32(0.01), hb2)
            var updated = self.hash_live[idx] - hash_lr * mh / (sqrt(vh) + eps)
            self.hash_live[idx] = updated
            self.hash_ema[idx] = decay * self.hash_ema[idx] + one_m_decay * updated

        return total_mse * inv_batch
