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

from std.atomic import Atomic
from std.collections import List
from std.ffi import external_call
from std.math import exp, floor, isfinite, log, max, min, sqrt
from std.memory import stack_allocation, unsafe_stack_allocation
from std.sys import is_nvidia_gpu
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.compute.mma import mma
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.platform.max_context import open_max_context
from max.gpu.memory import AddressSpace
from flint.core.math import Vec3
from flint.ml.gpu import (
    FP,
    TC_ACT_NONE,
    _dptr,
    launch_reduce_bias_dev,
    launch_reduce_sum_dev,
    launch_tc_grad_w_dev,
    launch_tc_matmul_dev,
    launch_zero_f32_dev,
    max_stream_handle,
)
from flint.ml.vk_interop import SharedGpuBuffer, SharedGpuTimeline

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


comptime NRC_TRAIN_SAMPLE_STRIDE: Int = 14


def pack_train_samples_f32(samples: List[NrcTrainSample]) -> List[Float32]:
    """Pack training suffixes into `[N * 14]` float32 (`pos3, norm3, view3, rough, tgt_rgb3, weight`)."""
    var n = len(samples)
    var out = List[Float32](length=n * NRC_TRAIN_SAMPLE_STRIDE, fill=Float32(0.0))
    for i in range(n):
        var b = i * NRC_TRAIN_SAMPLE_STRIDE
        var q = samples[i].query
        out[b + 0] = q.pos.x
        out[b + 1] = q.pos.y
        out[b + 2] = q.pos.z
        out[b + 3] = q.normal.x
        out[b + 4] = q.normal.y
        out[b + 5] = q.normal.z
        out[b + 6] = q.view_dir.x
        out[b + 7] = q.view_dir.y
        out[b + 8] = q.view_dir.z
        out[b + 9] = q.roughness
        out[b + 10] = samples[i].target_rgb.x
        out[b + 11] = samples[i].target_rgb.y
        out[b + 12] = samples[i].target_rgb.z
        out[b + 13] = samples[i].weight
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
# Tensor-Core `mma` Fully-Fused TC-NRC Forward & GPU-Resident Training Kernels
# ---------------------------------------------------------------------------

comptime NRC_TC_TILE_ROWS: Int = 64
comptime NRC_TC_THREADS: Int = 128


@always_inline
def _tc_fused_hidden_layer(
    tid: Int,
    sm_in: Pointer[BFloat16, MutUntrackedOrigin, address_space=AddressSpace.shared],
    sm_out: Pointer[BFloat16, MutUntrackedOrigin, address_space=AddressSpace.shared],
    sm_w: Pointer[BFloat16, MutUntrackedOrigin, address_space=AddressSpace.shared],
    mlp_params: FP,
    w_off: Int,
    b_off: Int,
):
    """Execute one 64x64 hidden layer + ReLU inside shared memory using warp `mma` Tensor Cores."""
    # Cooperatively stage W[64, 64] as BF16 into shared memory (32 elements/thread * 128 threads = 4096).
    for step in range(32):
        var idx = tid * 32 + step
        sm_w[unsafe_offset=idx] = BFloat16(mlp_params.unsafe_offset(w_off + idx).unsafe_load())
    barrier()

    var w_id = tid // 32
    var lane = tid % 32
    var row = w_id * 16

    comptime if is_nvidia_gpu():
        var group = lane // 4
        var pair = 2 * (lane % 4)
        for col_tile in range(8):
            var col = col_tile * 8
            var acc = SIMD[DType.float32, 4](0)
            for first in range(0, 64, 16):
                var af = SIMD[DType.bfloat16, 8](0)
                var bf = SIMD[DType.bfloat16, 4](0)
                comptime for j in range(8):
                    var r = row + group + 8 * ((j // 2) % 2)
                    var inner = first + pair + (j % 2) + 8 * (j // 4)
                    af[j] = sm_in[unsafe_offset=r * 64 + inner]
                comptime for j in range(4):
                    var inner = first + pair + (j % 2) + 8 * (j // 2)
                    var cc = col + group
                    bf[j] = sm_w[unsafe_offset=cc * 64 + inner]
                var prev = acc
                mma(acc, af, bf, prev)
            comptime for j in range(4):
                var r = row + group + 8 * (j // 2)
                var cc = col + pair + (j % 2)
                var v = acc[j] + mlp_params.unsafe_offset(b_off + cc).unsafe_load()
                sm_out[unsafe_offset=r * 64 + cc] = BFloat16(max(Float32(0.0), v))
    else:
        for col_tile in range(8):
            var col = col_tile * 8
            for j in range(lane, 128, 32):
                var r = row + j // 8
                var cc = col + j % 8
                var acc_s = mlp_params.unsafe_offset(b_off + cc).unsafe_load()
                for kk in range(64):
                    acc_s += Float32(sm_in[unsafe_offset=r * 64 + kk]) * Float32(sm_w[unsafe_offset=cc * 64 + kk])
                sm_out[unsafe_offset=r * 64 + cc] = BFloat16(max(Float32(0.0), acc_s))
    barrier()


@always_inline
def _encode_hash_grid_levels_bf16(
    px: Float32,
    py: Float32,
    pz: Float32,
    hash_table: FP,
    hash_size: Int,
    base_res: Float32,
    growth: Float32,
    start_lvl: Int,
    end_lvl: Int,
    sm_dst: Pointer[BFloat16, MutUntrackedOrigin, address_space=AddressSpace.shared],
    dst_row: Int,
):
    """Trilinear hash-grid lookup for levels `[start_lvl, end_lvl)` directly into BF16 shared memory."""
    var level_stride = hash_size * NRC_FEATURES_PER_LEVEL
    var res = base_res
    for _ in range(start_lvl):
        res *= growth
    for lvl in range(start_lvl, end_lvl):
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
        sm_dst[unsafe_offset=dst_row + lvl * 2] = BFloat16(f0)
        sm_dst[unsafe_offset=dst_row + lvl * 2 + 1] = BFloat16(f1)
        res *= growth


def _nrc_tc_infer_gpu_kernel(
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
    """Fully-fused 64-query warp-cooperative Tensor-Core `mma` TC-NRC inference kernel.

    All 4 warps (128 threads) stay active across Stage 0 (split hash-grid + aux encoding),
    Stages 1..3 (3x 64x64 BF16 `mma` hidden layers in shared memory), and Stage 4 (192-output
    projection + softplus). Zero intermediate activation VRAM traffic.
    """
    var tid = Int(thread_idx.x)
    var block_row = Int(block_idx.x) * NRC_TC_TILE_ROWS
    var nq = Int(num_queries)

    var sm_a = unsafe_stack_allocation[NRC_TC_TILE_ROWS * 64, BFloat16, address_space=AddressSpace.shared]()
    var sm_b = unsafe_stack_allocation[NRC_TC_TILE_ROWS * 64, BFloat16, address_space=AddressSpace.shared]()
    var sm_w = unsafe_stack_allocation[64 * 64, BFloat16, address_space=AddressSpace.shared]()

    # Stage 0: All 128 threads cooperatively encode 64 queries into `sm_a`:
    #   Warps 0..1 (half == 0): hash levels 0..6 (56 lookups) + 32-dim SH9/roughness aux encoding.
    #   Warps 2..3 (half == 1): hash levels 7..15 (72 lookups).
    var q_local = tid & 63
    var half = tid >> 6
    var q_idx = block_row + q_local
    var dst_row = q_local * 64
    if q_idx < nq:
        var qb = q_idx * 10
        var px = _clamp((queries.unsafe_offset(qb).unsafe_load() - bbox_min_x) * inv_extent_x, Float32(0.0), Float32(0.9999))
        var py = _clamp((queries.unsafe_offset(qb + 1).unsafe_load() - bbox_min_y) * inv_extent_y, Float32(0.0), Float32(0.9999))
        var pz = _clamp((queries.unsafe_offset(qb + 2).unsafe_load() - bbox_min_z) * inv_extent_z, Float32(0.0), Float32(0.9999))
        if half == 0:
            _encode_hash_grid_levels_bf16(
                px, py, pz, hash_table, Int(hash_size), base_res, growth, 0, 7, sm_a, dst_row
            )
            var nx = queries.unsafe_offset(qb + 3).unsafe_load()
            var ny = queries.unsafe_offset(qb + 4).unsafe_load()
            var nz = queries.unsafe_offset(qb + 5).unsafe_load()
            var vx = queries.unsafe_offset(qb + 6).unsafe_load()
            var vy = queries.unsafe_offset(qb + 7).unsafe_load()
            var vz = queries.unsafe_offset(qb + 8).unsafe_load()
            var rough = queries.unsafe_offset(qb + 9).unsafe_load()
            var aux = stack_allocation[NRC_AUX_FEAT_DIM, Float32]()
            var auxp = FP(unsafe_from_address=Int(aux))
            _encode_aux_features(px, py, pz, nx, ny, nz, vx, vy, vz, rough, auxp)
            for i in range(NRC_AUX_FEAT_DIM):
                sm_a[unsafe_offset=dst_row + NRC_HASH_FEAT_DIM + i] = BFloat16(aux[unsafe_offset=i])
        else:
            _encode_hash_grid_levels_bf16(
                px, py, pz, hash_table, Int(hash_size), base_res, growth, 7, NRC_NUM_LEVELS, sm_a, dst_row
            )
    else:
        var base_z = dst_row + half * 32
        for i in range(32):
            sm_a[unsafe_offset=base_z + i] = BFloat16(0.0)
    barrier()

    # Stages 1..3: Fused Tensor-Core `mma` hidden layers in shared memory (zero VRAM writes).
    _tc_fused_hidden_layer(tid, sm_a, sm_b, sm_w, mlp_params, _OFF_W0, _OFF_B0)
    _tc_fused_hidden_layer(tid, sm_b, sm_a, sm_w, mlp_params, _OFF_W1, _OFF_B1)
    _tc_fused_hidden_layer(tid, sm_a, sm_b, sm_w, mlp_params, _OFF_W2, _OFF_B2)

    # Stage 4: All 128 threads cooperatively compute 64 * 3 = 192 RGB outputs + softplus.
    var out_idx = tid
    while out_idx < NRC_TC_TILE_ROWS * NRC_OUTPUT_DIM:
        var oq_local = out_idx // NRC_OUTPUT_DIM
        var o = out_idx % NRC_OUTPUT_DIM
        var oq_idx = block_row + oq_local
        if oq_idx < nq:
            var src_row = oq_local * 64
            var acc = mlp_params.unsafe_offset(_OFF_B3 + o).unsafe_load()
            var wb = _OFF_W3 + o * NRC_HIDDEN_DIM
            for i in range(NRC_HIDDEN_DIM):
                acc += mlp_params.unsafe_offset(wb + i).unsafe_load() * Float32(sm_b[unsafe_offset=src_row + i])
            out_rgb.unsafe_offset(oq_idx * 3 + o).unsafe_store(_softplus(acc))
        out_idx += NRC_TC_THREADS


def _nrc_zero_f32_gpu_kernel(buf: FP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        buf.unsafe_offset(i).unsafe_store(Float32(0.0))


def _nrc_encode_train_gpu_kernel(
    samples: FP,     # [N * 14]
    hash_table: FP,  # [16 * hash_size * 2]
    out_a0: FP,      # [N * 64]
    num_samples: Int32,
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
    var s = Int(global_idx.x)
    if s >= Int(num_samples):
        return
    var sb = s * NRC_TRAIN_SAMPLE_STRIDE
    var px = _clamp((samples.unsafe_offset(sb).unsafe_load() - bbox_min_x) * inv_extent_x, Float32(0.0), Float32(0.9999))
    var py = _clamp((samples.unsafe_offset(sb + 1).unsafe_load() - bbox_min_y) * inv_extent_y, Float32(0.0), Float32(0.9999))
    var pz = _clamp((samples.unsafe_offset(sb + 2).unsafe_load() - bbox_min_z) * inv_extent_z, Float32(0.0), Float32(0.9999))
    var nx = samples.unsafe_offset(sb + 3).unsafe_load()
    var ny = samples.unsafe_offset(sb + 4).unsafe_load()
    var nz = samples.unsafe_offset(sb + 5).unsafe_load()
    var vx = samples.unsafe_offset(sb + 6).unsafe_load()
    var vy = samples.unsafe_offset(sb + 7).unsafe_load()
    var vz = samples.unsafe_offset(sb + 8).unsafe_load()
    var rough = samples.unsafe_offset(sb + 9).unsafe_load()
    var dst = out_a0.unsafe_offset(s * NRC_INPUT_DIM)
    _encode_hash_grid_sample(px, py, pz, hash_table, Int(hash_size), base_res, growth, dst)
    _encode_aux_features(px, py, pz, nx, ny, nz, vx, vy, vz, rough, dst.unsafe_offset(NRC_HASH_FEAT_DIM))


def _nrc_relu_fwd_gpu_kernel(z_in: FP, a_out: FP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        a_out.unsafe_offset(i).unsafe_store(max(Float32(0.0), z_in.unsafe_offset(i).unsafe_load()))


def _nrc_out_loss_bwd_gpu_kernel(
    a3: FP,          # [N * 64]
    mlp_params: FP,  # [NRC_MLP_PARAM_COUNT]
    samples: FP,     # [N * 14]
    out_da3: FP,     # [N * 64]
    out_dz4: FP,     # [N * 3]
    out_loss: FP,    # [N] per-sample MSE
    num_samples: Int32,
):
    """Layer 3 forward (64->3 + softplus), MSE loss, and exact Layer 3 activation gradient `dA3`."""
    var s = Int(global_idx.x)
    var n = Int(num_samples)
    if s >= n:
        return
    var sb = s * NRC_TRAIN_SAMPLE_STRIDE
    var tgt_r = samples.unsafe_offset(sb + 10).unsafe_load()
    var tgt_g = samples.unsafe_offset(sb + 11).unsafe_load()
    var tgt_b = samples.unsafe_offset(sb + 12).unsafe_load()
    var sw = max(Float32(0.0), samples.unsafe_offset(sb + 13).unsafe_load())
    var inv_n = Float32(1.0) / Float32(max(1, n))
    var ab = s * NRC_HIDDEN_DIM

    var z4_0 = mlp_params.unsafe_offset(_OFF_B3 + 0).unsafe_load()
    var z4_1 = mlp_params.unsafe_offset(_OFF_B3 + 1).unsafe_load()
    var z4_2 = mlp_params.unsafe_offset(_OFF_B3 + 2).unsafe_load()
    for i in range(NRC_HIDDEN_DIM):
        var av = a3.unsafe_offset(ab + i).unsafe_load()
        z4_0 += mlp_params.unsafe_offset(_OFF_W3 + 0 * NRC_HIDDEN_DIM + i).unsafe_load() * av
        z4_1 += mlp_params.unsafe_offset(_OFF_W3 + 1 * NRC_HIDDEN_DIM + i).unsafe_load() * av
        z4_2 += mlp_params.unsafe_offset(_OFF_W3 + 2 * NRC_HIDDEN_DIM + i).unsafe_load() * av

    var p0 = _softplus(z4_0)
    var p1 = _softplus(z4_1)
    var p2 = _softplus(z4_2)
    var e0 = p0 - tgt_r
    var e1 = p1 - tgt_g
    var e2 = p2 - tgt_b
    out_loss.unsafe_offset(s).unsafe_store((e0 * e0 + e1 * e1 + e2 * e2) * (Float32(1.0) / Float32(3.0)) * inv_n)

    var gscale = (Float32(2.0) / Float32(3.0)) * inv_n * sw
    var g0 = e0 * gscale * _softplus_grad(z4_0)
    var g1 = e1 * gscale * _softplus_grad(z4_1)
    var g2 = e2 * gscale * _softplus_grad(z4_2)
    out_dz4.unsafe_offset(s * 3 + 0).unsafe_store(g0)
    out_dz4.unsafe_offset(s * 3 + 1).unsafe_store(g1)
    out_dz4.unsafe_offset(s * 3 + 2).unsafe_store(g2)

    for i in range(NRC_HIDDEN_DIM):
        var da = (
            g0 * mlp_params.unsafe_offset(_OFF_W3 + 0 * NRC_HIDDEN_DIM + i).unsafe_load()
            + g1 * mlp_params.unsafe_offset(_OFF_W3 + 1 * NRC_HIDDEN_DIM + i).unsafe_load()
            + g2 * mlp_params.unsafe_offset(_OFF_W3 + 2 * NRC_HIDDEN_DIM + i).unsafe_load()
        )
        out_da3.unsafe_offset(ab + i).unsafe_store(da)


def _nrc_relu_bwd_gpu_kernel(da_in: FP, z_in: FP, dz_out: FP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        var zv = z_in.unsafe_offset(i).unsafe_load()
        dz_out.unsafe_offset(i).unsafe_store(da_in.unsafe_offset(i).unsafe_load() if zv > Float32(0.0) else Float32(0.0))


def _nrc_hash_grad_scatter_gpu_kernel(
    samples: FP,    # [N * 14]
    da0: FP,        # [N * 64]
    hash_grad: FP,  # [16 * hash_size * 2]
    num_samples: Int32,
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
    """Atomic GPU trilinear gradient scatter from `dA0[:, 0..31]` into the 16-level spatial hash grid."""
    var s = Int(global_idx.x)
    if s >= Int(num_samples):
        return
    var sb = s * NRC_TRAIN_SAMPLE_STRIDE
    var px = _clamp((samples.unsafe_offset(sb).unsafe_load() - bbox_min_x) * inv_extent_x, Float32(0.0), Float32(0.9999))
    var py = _clamp((samples.unsafe_offset(sb + 1).unsafe_load() - bbox_min_y) * inv_extent_y, Float32(0.0), Float32(0.9999))
    var pz = _clamp((samples.unsafe_offset(sb + 2).unsafe_load() - bbox_min_z) * inv_extent_z, Float32(0.0), Float32(0.9999))
    var hs = Int(hash_size)
    var level_stride = hs * NRC_FEATURES_PER_LEVEL
    var res = base_res
    var g_base = s * NRC_INPUT_DIM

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
        var g0 = da0.unsafe_offset(g_base + lvl * 2).unsafe_load()
        var g1 = da0.unsafe_offset(g_base + lvl * 2 + 1).unsafe_load()
        var lbase = lvl * level_stride
        for dz in range(2):
            var wz = wz0 if dz == 0 else fz
            for dy in range(2):
                var wy = wy0 if dy == 0 else fy
                for dx in range(2):
                    var wx = wx0 if dx == 0 else fx
                    var w = wx * wy * wz
                    var h = _spatial_hash(x0 + dx, y0 + dy, z0 + dz, hs)
                    var off0 = lbase + h * NRC_FEATURES_PER_LEVEL
                    _ = Pointer[Atomic[Float32], MutAnyOrigin](
                        unsafe_from_address=Int(hash_grad.unsafe_offset(off0))
                    )[unsafe_offset=0].fetch_add(w * g0)
                    _ = Pointer[Atomic[Float32], MutAnyOrigin](
                        unsafe_from_address=Int(hash_grad.unsafe_offset(off0 + 1))
                    )[unsafe_offset=0].fetch_add(w * g1)
        res *= growth


def _nrc_adam_ema_gpu_kernel(
    w_live: FP,
    w_ema: FP,
    m_buf: FP,
    v_buf: FP,
    grad_buf: FP,
    n_i: Int32,
    lr: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    ema_decay: Float32,
    skip_zero_grad: Int32,
):
    """GPU-resident dense Adam + EMA weight update for MLP parameters."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var g_raw = grad_buf.unsafe_offset(i).unsafe_load()
    if skip_zero_grad != 0 and g_raw == Float32(0.0):
        return
    var g = _clamp(g_raw, Float32(-10.0), Float32(10.0))
    var beta1: Float32 = 0.9
    var beta2: Float32 = 0.99
    var eps: Float32 = 1.0e-8
    var m = beta1 * m_buf.unsafe_offset(i).unsafe_load() + (Float32(1.0) - beta1) * g
    var v = beta2 * v_buf.unsafe_offset(i).unsafe_load() + (Float32(1.0) - beta2) * g * g
    m_buf.unsafe_offset(i).unsafe_store(m)
    v_buf.unsafe_offset(i).unsafe_store(v)
    var updated = w_live.unsafe_offset(i).unsafe_load() - lr * (m * inv_b1) / (sqrt(v * inv_b2) + eps)
    w_live.unsafe_offset(i).unsafe_store(updated)
    var prev_ema = w_ema.unsafe_offset(i).unsafe_load()
    w_ema.unsafe_offset(i).unsafe_store(ema_decay * prev_ema + (Float32(1.0) - ema_decay) * updated)
    if skip_zero_grad != 0:
        grad_buf.unsafe_offset(i).unsafe_store(Float32(0.0))


def _nrc_hash_adam_ema_gpu_kernel(
    h_live: FP,
    h_ema: FP,
    m_buf: FP,
    v_buf: FP,
    grad_buf: FP,
    steps_buf: FP,
    n_i: Int32,
    lr: Float32,
    ema_decay: Float32,
):
    """GPU-resident sparse Adam + EMA for spatial hash grid with per-entry step bias correction."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var g_raw = grad_buf.unsafe_offset(i).unsafe_load()
    if g_raw == Float32(0.0):
        return
    var g = _clamp(g_raw, Float32(-10.0), Float32(10.0))
    var beta1: Float32 = 0.9
    var beta2: Float32 = 0.99
    var eps: Float32 = 1.0e-8
    var ts = steps_buf.unsafe_offset(i).unsafe_load() + Float32(1.0)
    steps_buf.unsafe_offset(i).unsafe_store(ts)
    var clamped_ts = min(ts, Float32(1000.0))
    # log(0.9) = -0.10536051565, log(0.99) = -0.01005033585
    var inv_b1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - exp(clamped_ts * Float32(-0.10536051565)))
    var inv_b2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - exp(clamped_ts * Float32(-0.01005033585)))
    var m = beta1 * m_buf.unsafe_offset(i).unsafe_load() + (Float32(1.0) - beta1) * g
    var v = beta2 * v_buf.unsafe_offset(i).unsafe_load() + (Float32(1.0) - beta2) * g * g
    m_buf.unsafe_offset(i).unsafe_store(m)
    v_buf.unsafe_offset(i).unsafe_store(v)
    var updated = h_live.unsafe_offset(i).unsafe_load() - lr * (m * inv_b1) / (sqrt(v * inv_b2) + eps)
    h_live.unsafe_offset(i).unsafe_store(updated)
    var prev_ema = h_ema.unsafe_offset(i).unsafe_load()
    h_ema.unsafe_offset(i).unsafe_store(ema_decay * prev_ema + (Float32(1.0) - ema_decay) * updated)
    grad_buf.unsafe_offset(i).unsafe_store(Float32(0.0))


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
    var gpu_ctx: Optional[DeviceContext[]]
    var gpu_stream: Int
    var d_hash: Optional[DeviceBuffer[DType.float32]]
    var d_hash_ema: Optional[DeviceBuffer[DType.float32]]
    var d_mlp: Optional[DeviceBuffer[DType.float32]]
    var d_mlp_ema: Optional[DeviceBuffer[DType.float32]]
    var d_mlp_m: Optional[DeviceBuffer[DType.float32]]
    var d_mlp_v: Optional[DeviceBuffer[DType.float32]]
    var d_mlp_grad: Optional[DeviceBuffer[DType.float32]]
    var d_hash_m: Optional[DeviceBuffer[DType.float32]]
    var d_hash_v: Optional[DeviceBuffer[DType.float32]]
    var d_hash_grad: Optional[DeviceBuffer[DType.float32]]
    var d_hash_steps: Optional[DeviceBuffer[DType.float32]]
    var h_hash: Optional[HostBuffer[DType.float32]]
    var h_mlp: Optional[HostBuffer[DType.float32]]
    var d_q: Optional[DeviceBuffer[DType.float32]]
    var d_out: Optional[DeviceBuffer[DType.float32]]
    var h_q: Optional[HostBuffer[DType.float32]]
    var h_out: Optional[HostBuffer[DType.float32]]
    var d_train_samples: Optional[DeviceBuffer[DType.float32]]
    var h_train_samples: Optional[HostBuffer[DType.float32]]
    var d_a0: Optional[DeviceBuffer[DType.float32]]
    var d_z1: Optional[DeviceBuffer[DType.float32]]
    var d_a1: Optional[DeviceBuffer[DType.float32]]
    var d_z2: Optional[DeviceBuffer[DType.float32]]
    var d_a2: Optional[DeviceBuffer[DType.float32]]
    var d_z3: Optional[DeviceBuffer[DType.float32]]
    var d_a3: Optional[DeviceBuffer[DType.float32]]
    var d_da3: Optional[DeviceBuffer[DType.float32]]
    var d_dz4: Optional[DeviceBuffer[DType.float32]]
    var d_dz3: Optional[DeviceBuffer[DType.float32]]
    var d_da2: Optional[DeviceBuffer[DType.float32]]
    var d_dz2: Optional[DeviceBuffer[DType.float32]]
    var d_da1: Optional[DeviceBuffer[DType.float32]]
    var d_dz1: Optional[DeviceBuffer[DType.float32]]
    var d_da0: Optional[DeviceBuffer[DType.float32]]
    var d_loss_vec: Optional[DeviceBuffer[DType.float32]]
    var d_loss_scalar: Optional[DeviceBuffer[DType.float32]]
    var h_loss_scalar: Optional[HostBuffer[DType.float32]]
    var gpu_q_cap: Int
    var gpu_train_cap: Int
    var gpu_weights_dirty: Bool
    var gpu_weights_ema: Bool
    var gpu_weight_uploads: Int
    var tc_infer_dispatches: Int
    var gpu_train_steps: Int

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
        self.d_hash_ema = None
        self.d_mlp = None
        self.d_mlp_ema = None
        self.d_mlp_m = None
        self.d_mlp_v = None
        self.d_mlp_grad = None
        self.d_hash_m = None
        self.d_hash_v = None
        self.d_hash_grad = None
        self.d_hash_steps = None
        self.h_hash = None
        self.h_mlp = None
        self.d_q = None
        self.d_out = None
        self.h_q = None
        self.h_out = None
        self.d_train_samples = None
        self.h_train_samples = None
        self.d_a0 = None
        self.d_z1 = None
        self.d_a1 = None
        self.d_z2 = None
        self.d_a2 = None
        self.d_z3 = None
        self.d_a3 = None
        self.d_da3 = None
        self.d_dz4 = None
        self.d_dz3 = None
        self.d_da2 = None
        self.d_dz2 = None
        self.d_da1 = None
        self.d_dz1 = None
        self.d_da0 = None
        self.d_loss_vec = None
        self.d_loss_scalar = None
        self.h_loss_scalar = None
        self.gpu_q_cap = 0
        self.gpu_train_cap = 0
        self.gpu_weights_dirty = True
        self.gpu_weights_ema = True
        self.gpu_weight_uploads = 0
        self.tc_infer_dispatches = 0
        self.gpu_train_steps = 0

        self._init_weights(seed)

    def attach_gpu_context(mut self, ctx: DeviceContext[]):
        """Attach a shared persistent MAX GPU `DeviceContext` (reused across all GPU inference/train calls)."""
        self.gpu_ctx = ctx
        self.gpu_stream = max_stream_handle(ctx)
        self.d_hash = None
        self.d_hash_ema = None
        self.d_mlp = None
        self.d_mlp_ema = None
        self.d_mlp_m = None
        self.d_mlp_v = None
        self.d_mlp_grad = None
        self.d_hash_m = None
        self.d_hash_v = None
        self.d_hash_grad = None
        self.d_hash_steps = None
        self.h_hash = None
        self.h_mlp = None
        self.d_q = None
        self.d_out = None
        self.h_q = None
        self.h_out = None
        self.d_train_samples = None
        self.h_train_samples = None
        self.d_a0 = None
        self.d_z1 = None
        self.d_a1 = None
        self.d_z2 = None
        self.d_a2 = None
        self.d_z3 = None
        self.d_a3 = None
        self.d_da3 = None
        self.d_dz4 = None
        self.d_dz3 = None
        self.d_da2 = None
        self.d_dz2 = None
        self.d_da1 = None
        self.d_dz1 = None
        self.d_da0 = None
        self.d_loss_vec = None
        self.d_loss_scalar = None
        self.h_loss_scalar = None
        self.gpu_q_cap = 0
        self.gpu_train_cap = 0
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
            var ctx = open_max_context()
            self.gpu_stream = max_stream_handle(ctx)
            self.gpu_ctx = ctx^
        ref ctx = self.gpu_ctx.value()
        var htotal = len(self.hash_live)
        if not self.d_hash or not self.d_mlp or not self.d_hash_ema or not self.d_mlp_ema:
            self.h_hash = ctx.enqueue_create_host_buffer[DType.float32](htotal)
            self.h_mlp = ctx.enqueue_create_host_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            self.d_hash = ctx.enqueue_create_buffer[DType.float32](htotal)
            self.d_hash_ema = ctx.enqueue_create_buffer[DType.float32](htotal)
            self.d_mlp = ctx.enqueue_create_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            self.d_mlp_ema = ctx.enqueue_create_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            self.d_mlp_m = ctx.enqueue_create_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            self.d_mlp_v = ctx.enqueue_create_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            self.d_mlp_grad = ctx.enqueue_create_buffer[DType.float32](NRC_MLP_PARAM_COUNT)
            self.d_hash_m = ctx.enqueue_create_buffer[DType.float32](htotal)
            self.d_hash_v = ctx.enqueue_create_buffer[DType.float32](htotal)
            self.d_hash_grad = ctx.enqueue_create_buffer[DType.float32](htotal)
            self.d_hash_steps = ctx.enqueue_create_buffer[DType.float32](htotal)
            ctx.synchronize()
            self.gpu_weights_dirty = True
        if self.gpu_weights_dirty:
            _ = external_call["memcpy", Int](
                Int(self.h_hash.value().unsafe_ptr()), Int(self.hash_live.unsafe_ptr()), htotal * 4
            )
            _ = external_call["memcpy", Int](
                Int(self.h_mlp.value().unsafe_ptr()), Int(self.mlp_live.unsafe_ptr()), NRC_MLP_PARAM_COUNT * 4
            )
            ctx.enqueue_copy(self.d_hash.value(), self.h_hash.value())
            ctx.enqueue_copy(self.d_mlp.value(), self.h_mlp.value())
            ctx.synchronize()
            _ = external_call["memcpy", Int](
                Int(self.h_hash.value().unsafe_ptr()), Int(self.hash_ema.unsafe_ptr()), htotal * 4
            )
            _ = external_call["memcpy", Int](
                Int(self.h_mlp.value().unsafe_ptr()), Int(self.mlp_ema.unsafe_ptr()), NRC_MLP_PARAM_COUNT * 4
            )
            ctx.enqueue_copy(self.d_hash_ema.value(), self.h_hash.value())
            ctx.enqueue_copy(self.d_mlp_ema.value(), self.h_mlp.value())
            var b = 256
            ctx.enqueue_function[_nrc_zero_f32_gpu_kernel](
                _dptr(self.d_mlp_m.value()), Int32(NRC_MLP_PARAM_COUNT),
                grid_dim=(NRC_MLP_PARAM_COUNT + b - 1) // b, block_dim=b,
            )
            ctx.enqueue_function[_nrc_zero_f32_gpu_kernel](
                _dptr(self.d_mlp_v.value()), Int32(NRC_MLP_PARAM_COUNT),
                grid_dim=(NRC_MLP_PARAM_COUNT + b - 1) // b, block_dim=b,
            )
            ctx.enqueue_function[_nrc_zero_f32_gpu_kernel](
                _dptr(self.d_hash_m.value()), Int32(htotal),
                grid_dim=(htotal + b - 1) // b, block_dim=b,
            )
            ctx.enqueue_function[_nrc_zero_f32_gpu_kernel](
                _dptr(self.d_hash_v.value()), Int32(htotal),
                grid_dim=(htotal + b - 1) // b, block_dim=b,
            )
            ctx.enqueue_function[_nrc_zero_f32_gpu_kernel](
                _dptr(self.d_hash_grad.value()), Int32(htotal),
                grid_dim=(htotal + b - 1) // b, block_dim=b,
            )
            ctx.enqueue_function[_nrc_zero_f32_gpu_kernel](
                _dptr(self.d_hash_steps.value()), Int32(htotal),
                grid_dim=(htotal + b - 1) // b, block_dim=b,
            )
            self.gpu_weights_dirty = False
            self.gpu_weights_ema = use_ema
            self.gpu_weight_uploads += 1

    def _ensure_gpu_train_scratch(mut self, batch_n: Int) raises:
        ref ctx = self.gpu_ctx.value()
        if batch_n <= self.gpu_train_cap and self.d_a0 and self.d_loss_scalar:
            return
        var cap = max(batch_n, 256)
        self.gpu_train_cap = cap
        self.h_train_samples = ctx.enqueue_create_host_buffer[DType.float32](cap * NRC_TRAIN_SAMPLE_STRIDE)
        self.d_train_samples = ctx.enqueue_create_buffer[DType.float32](cap * NRC_TRAIN_SAMPLE_STRIDE)
        self.d_a0 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_INPUT_DIM)
        self.d_z1 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_a1 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_z2 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_a2 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_z3 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_a3 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_da3 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_dz4 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_OUTPUT_DIM)
        self.d_dz3 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_da2 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_dz2 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_da1 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_dz1 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_HIDDEN_DIM)
        self.d_da0 = ctx.enqueue_create_buffer[DType.float32](cap * NRC_INPUT_DIM)
        self.d_loss_vec = ctx.enqueue_create_buffer[DType.float32](cap)
        self.d_loss_scalar = ctx.enqueue_create_buffer[DType.float32](1)
        self.h_loss_scalar = ctx.enqueue_create_host_buffer[DType.float32](1)
        ctx.synchronize()

    def infer_device_buffers_gpu(
        mut self,
        d_queries: FP,
        d_out: FP,
        n: Int,
        use_ema: Bool = True,
        sync: Bool = False,
        use_tensor_cores: Bool = False,
    ) raises:
        """Run NRC inference directly on GPU device pointers (zero-copy `SharedGpuBuffer` compatible).
        Pass `use_tensor_cores=True` (or call `infer_device_buffers_tc_gpu`) for the fused BF16 `mma` kernel."""
        if n <= 0:
            return
        self._ensure_gpu_weights(use_ema)
        ref ctx = self.gpu_ctx.value()
        var ex = max(Float32(1.0e-3), self.bbox_max.x - self.bbox_min.x)
        var ey = max(Float32(1.0e-3), self.bbox_max.y - self.bbox_min.y)
        var ez = max(Float32(1.0e-3), self.bbox_max.z - self.bbox_min.z)
        var h_ptr = _dptr(self.d_hash_ema.value()) if use_ema else _dptr(self.d_hash.value())
        var m_ptr = _dptr(self.d_mlp_ema.value()) if use_ema else _dptr(self.d_mlp.value())
        if use_tensor_cores:
            var tiles = (n + NRC_TC_TILE_ROWS - 1) // NRC_TC_TILE_ROWS
            ctx.enqueue_function[_nrc_tc_infer_gpu_kernel](
                d_queries,
                h_ptr,
                m_ptr,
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
                grid_dim=tiles,
                block_dim=NRC_TC_THREADS,
            )
            self.tc_infer_dispatches += 1
        else:
            var block = 128
            var grid = (n + block - 1) // block
            ctx.enqueue_function[_nrc_infer_gpu_kernel](
                d_queries,
                h_ptr,
                m_ptr,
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

    def infer_device_buffers_tc_gpu(
        mut self,
        d_queries: FP,
        d_out: FP,
        n: Int,
        use_ema: Bool = True,
        sync: Bool = False,
    ) raises:
        """Run fully-fused BF16 Tensor-Core `mma` TC-NRC inference directly on GPU VRAM pointers."""
        self.infer_device_buffers_gpu(d_queries, d_out, n, use_ema=use_ema, sync=sync, use_tensor_cores=True)

    def infer_batch_gpu(
        mut self,
        queries: List[NrcQuery],
        use_ema: Bool = True,
        use_tensor_cores: Bool = False,
    ) raises -> List[Vec3]:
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
        self.infer_device_buffers_gpu(
            _dptr(self.d_q.value()),
            _dptr(self.d_out.value()),
            n,
            use_ema=use_ema,
            sync=False,
            use_tensor_cores=use_tensor_cores,
        )
        ref result_ctx = self.gpu_ctx.value()
        result_ctx.enqueue_copy(
            self.h_out.value().create_sub_buffer[DType.float32](0, n * 3),
            self.d_out.value().create_sub_buffer[DType.float32](0, n * 3),
        )
        result_ctx.synchronize()

        ref h_out = self.h_out.value()
        var out = List[Vec3](capacity=n)
        for i in range(n):
            out.append(Vec3(h_out[i * 3], h_out[i * 3 + 1], h_out[i * 3 + 2]))
        return out^

    def infer_batch_tc_gpu(mut self, queries: List[NrcQuery], use_ema: Bool = True) raises -> List[Vec3]:
        """Batch fully-fused BF16 Tensor-Core `mma` TC-NRC inference on MAX GPU."""
        return self.infer_batch_gpu(queries, use_ema=use_ema, use_tensor_cores=True)

    def train_device_buffers_tc_gpu(
        mut self,
        d_samples: FP,
        n: Int,
        lr: Float32 = 1.0e-2,
        sync: Bool = False,
    ) raises:
        """100% GPU-resident Tensor-Core `mma` forward + backward + atomic hash scatter + Adam/EMA step.

        Executes directly on GPU VRAM (`SharedGpuBuffer` compatible) with zero host copies.
        """
        if n <= 0:
            return
        self._ensure_gpu_weights(use_ema=False)
        self._ensure_gpu_train_scratch(n)
        ref ctx = self.gpu_ctx.value()

        self.step += 1
        self.gpu_train_steps += 1
        var ex = max(Float32(1.0e-3), self.bbox_max.x - self.bbox_min.x)
        var ey = max(Float32(1.0e-3), self.bbox_max.y - self.bbox_min.y)
        var ez = max(Float32(1.0e-3), self.bbox_max.z - self.bbox_min.z)
        var inv_ex = Float32(1.0) / ex
        var inv_ey = Float32(1.0) / ey
        var inv_ez = Float32(1.0) / ez

        var h_live = _dptr(self.d_hash.value())
        var h_ema = _dptr(self.d_hash_ema.value())
        var m_live = _dptr(self.d_mlp.value())
        var m_ema = _dptr(self.d_mlp_ema.value())
        var m_grad = _dptr(self.d_mlp_grad.value())
        var p_a0 = _dptr(self.d_a0.value())
        var p_z1 = _dptr(self.d_z1.value())
        var p_a1 = _dptr(self.d_a1.value())
        var p_z2 = _dptr(self.d_z2.value())
        var p_a2 = _dptr(self.d_a2.value())
        var p_z3 = _dptr(self.d_z3.value())
        var p_a3 = _dptr(self.d_a3.value())
        var p_da3 = _dptr(self.d_da3.value())
        var p_dz4 = _dptr(self.d_dz4.value())
        var p_dz3 = _dptr(self.d_dz3.value())
        var p_da2 = _dptr(self.d_da2.value())
        var p_dz2 = _dptr(self.d_dz2.value())
        var p_da1 = _dptr(self.d_da1.value())
        var p_dz1 = _dptr(self.d_dz1.value())
        var p_da0 = _dptr(self.d_da0.value())
        var p_loss_v = _dptr(self.d_loss_vec.value())
        var p_loss_s = _dptr(self.d_loss_scalar.value())

        var blk = 128
        var n_hid_elems = n * NRC_HIDDEN_DIM
        var grid_s = (n + blk - 1) // blk
        var grid_h = (n_hid_elems + blk - 1) // blk

        # 1. Encode 16-level spatial hash + 32-dim SH9/roughness aux features on GPU
        ctx.enqueue_function[_nrc_encode_train_gpu_kernel](
            d_samples, h_live, p_a0, Int32(n), Int32(self.hash_size),
            self.bbox_min.x, self.bbox_min.y, self.bbox_min.z,
            inv_ex, inv_ey, inv_ez, self.base_res, self.growth,
            grid_dim=grid_s, block_dim=blk,
        )

        # 2. Forward Layers 0..2 on Tensor Cores (`mma` BF16) + ReLU
        launch_tc_matmul_dev[True](
            ctx, p_a0, m_live.unsafe_offset(_OFF_W0), p_z1, m_live.unsafe_offset(_OFF_B0),
            True, n, NRC_INPUT_DIM, NRC_HIDDEN_DIM, TC_ACT_NONE,
        )
        ctx.enqueue_function[_nrc_relu_fwd_gpu_kernel](p_z1, p_a1, Int32(n_hid_elems), grid_dim=grid_h, block_dim=blk)

        launch_tc_matmul_dev[True](
            ctx, p_a1, m_live.unsafe_offset(_OFF_W1), p_z2, m_live.unsafe_offset(_OFF_B1),
            True, n, NRC_HIDDEN_DIM, NRC_HIDDEN_DIM, TC_ACT_NONE,
        )
        ctx.enqueue_function[_nrc_relu_fwd_gpu_kernel](p_z2, p_a2, Int32(n_hid_elems), grid_dim=grid_h, block_dim=blk)

        launch_tc_matmul_dev[True](
            ctx, p_a2, m_live.unsafe_offset(_OFF_W2), p_z3, m_live.unsafe_offset(_OFF_B2),
            True, n, NRC_HIDDEN_DIM, NRC_HIDDEN_DIM, TC_ACT_NONE,
        )
        ctx.enqueue_function[_nrc_relu_fwd_gpu_kernel](p_z3, p_a3, Int32(n_hid_elems), grid_dim=grid_h, block_dim=blk)

        # 3. Output layer 64->3 + MSE loss + dZ4 + dA3
        ctx.enqueue_function[_nrc_out_loss_bwd_gpu_kernel](
            p_a3, m_live, d_samples, p_da3, p_dz4, p_loss_v, Int32(n),
            grid_dim=grid_s, block_dim=blk,
        )
        launch_reduce_sum_dev(ctx, p_loss_v, p_loss_s, 0, n, Float32(1.0), zero_first=True)
        launch_zero_f32_dev(ctx, m_grad, NRC_MLP_PARAM_COUNT)

        # 4. Backward Layer 3 (`dW3 = dZ4^T @ A3`, `dB3 = sum(dZ4)`) via Split-K Tensor Cores & parallel warp reduction
        launch_tc_grad_w_dev(
            ctx, p_dz4, p_a3, m_grad.unsafe_offset(_OFF_W3), n, NRC_OUTPUT_DIM, NRC_HIDDEN_DIM, zero_first=False,
        )
        launch_reduce_bias_dev(ctx, p_dz4, m_grad.unsafe_offset(_OFF_B3), n, NRC_OUTPUT_DIM, zero_first=False)

        # 5. Backward Layer 2 (`dZ3 = dA3 * (Z3 > 0)`, `dW2 = dZ3^T @ A2`, `dA2 = dZ3 @ W2`)
        ctx.enqueue_function[_nrc_relu_bwd_gpu_kernel](p_da3, p_z3, p_dz3, Int32(n_hid_elems), grid_dim=grid_h, block_dim=blk)
        launch_tc_grad_w_dev(
            ctx, p_dz3, p_a2, m_grad.unsafe_offset(_OFF_W2), n, NRC_HIDDEN_DIM, NRC_HIDDEN_DIM, zero_first=False,
        )
        launch_reduce_bias_dev(ctx, p_dz3, m_grad.unsafe_offset(_OFF_B2), n, NRC_HIDDEN_DIM, zero_first=False)
        launch_tc_matmul_dev[False](
            ctx, p_dz3, m_live.unsafe_offset(_OFF_W2), p_da2, p_da2, False, n, NRC_HIDDEN_DIM, NRC_HIDDEN_DIM, TC_ACT_NONE,
        )

        # 6. Backward Layer 1 (`dZ2 = dA2 * (Z2 > 0)`, `dW1 = dZ2^T @ A1`, `dA1 = dZ2 @ W1`)
        ctx.enqueue_function[_nrc_relu_bwd_gpu_kernel](p_da2, p_z2, p_dz2, Int32(n_hid_elems), grid_dim=grid_h, block_dim=blk)
        launch_tc_grad_w_dev(
            ctx, p_dz2, p_a1, m_grad.unsafe_offset(_OFF_W1), n, NRC_HIDDEN_DIM, NRC_HIDDEN_DIM, zero_first=False,
        )
        launch_reduce_bias_dev(ctx, p_dz2, m_grad.unsafe_offset(_OFF_B1), n, NRC_HIDDEN_DIM, zero_first=False)
        launch_tc_matmul_dev[False](
            ctx, p_dz2, m_live.unsafe_offset(_OFF_W1), p_da1, p_da1, False, n, NRC_HIDDEN_DIM, NRC_HIDDEN_DIM, TC_ACT_NONE,
        )

        # 7. Backward Layer 0 (`dZ1 = dA1 * (Z1 > 0)`, `dW0 = dZ1^T @ A0`, `dA0 = dZ1 @ W0`)
        ctx.enqueue_function[_nrc_relu_bwd_gpu_kernel](p_da1, p_z1, p_dz1, Int32(n_hid_elems), grid_dim=grid_h, block_dim=blk)
        launch_tc_grad_w_dev(
            ctx, p_dz1, p_a0, m_grad.unsafe_offset(_OFF_W0), n, NRC_HIDDEN_DIM, NRC_INPUT_DIM, zero_first=False,
        )
        launch_reduce_bias_dev(ctx, p_dz1, m_grad.unsafe_offset(_OFF_B0), n, NRC_HIDDEN_DIM, zero_first=False)
        launch_tc_matmul_dev[False](
            ctx, p_dz1, m_live.unsafe_offset(_OFF_W0), p_da0, p_da0, False, n, NRC_HIDDEN_DIM, NRC_INPUT_DIM, TC_ACT_NONE,
        )

        # 8. Atomic GPU trilinear gradient scatter into 16-level spatial hash grid
        ctx.enqueue_function[_nrc_hash_grad_scatter_gpu_kernel](
            d_samples, p_da0, _dptr(self.d_hash_grad.value()), Int32(n), Int32(self.hash_size),
            self.bbox_min.x, self.bbox_min.y, self.bbox_min.z,
            inv_ex, inv_ey, inv_ez, self.base_res, self.growth,
            grid_dim=grid_s, block_dim=blk,
        )

        # 9. GPU-resident Adam + EMA update for MLP weights and per-entry-step sparse hash-grid entries
        var beta1: Float32 = 0.9
        var beta2: Float32 = 0.99
        var b1_pow = Float32(1.0)
        var b2_pow = Float32(1.0)
        for _ in range(min(self.step, 1000)):
            b1_pow *= beta1
            b2_pow *= beta2
        var inv_b1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b1_pow)
        var inv_b2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b2_pow)

        var ub = 256
        ctx.enqueue_function[_nrc_adam_ema_gpu_kernel](
            m_live, m_ema, _dptr(self.d_mlp_m.value()), _dptr(self.d_mlp_v.value()), m_grad,
            Int32(NRC_MLP_PARAM_COUNT), lr, inv_b1, inv_b2, self.ema_decay, Int32(0),
            grid_dim=(NRC_MLP_PARAM_COUNT + ub - 1) // ub, block_dim=ub,
        )
        var htotal = len(self.hash_live)
        ctx.enqueue_function[_nrc_hash_adam_ema_gpu_kernel](
            h_live, h_ema, _dptr(self.d_hash_m.value()), _dptr(self.d_hash_v.value()),
            _dptr(self.d_hash_grad.value()), _dptr(self.d_hash_steps.value()),
            Int32(htotal), lr * Float32(2.0), self.ema_decay,
            grid_dim=(htotal + ub - 1) // ub, block_dim=ub,
        )
        if sync:
            ctx.synchronize()

    def train_step_tc_gpu(
        mut self,
        samples: List[NrcTrainSample],
        lr: Float32 = 1.0e-2,
    ) raises -> Float32:
        """Upload sparse suffix batch and run one 100% GPU-resident Tensor-Core online Adam step; returns MSE."""
        var n = len(samples)
        if n == 0:
            return Float32(0.0)
        var packed = pack_train_samples_f32(samples)
        self._ensure_gpu_weights(use_ema=False)
        self._ensure_gpu_train_scratch(n)
        ref ctx = self.gpu_ctx.value()
        _ = external_call["memcpy", Int](
            Int(self.h_train_samples.value().unsafe_ptr()),
            Int(packed.unsafe_ptr()),
            n * NRC_TRAIN_SAMPLE_STRIDE * 4,
        )
        var _ka_packed = Int(Pointer(to=packed))
        _ = _ka_packed
        ctx.enqueue_copy(
            self.d_train_samples.value().create_sub_buffer[DType.float32](0, n * NRC_TRAIN_SAMPLE_STRIDE),
            self.h_train_samples.value().create_sub_buffer[DType.float32](0, n * NRC_TRAIN_SAMPLE_STRIDE),
        )
        self.train_device_buffers_tc_gpu(_dptr(self.d_train_samples.value()), n, lr=lr, sync=False)
        ref result_ctx = self.gpu_ctx.value()
        result_ctx.enqueue_copy(self.h_loss_scalar.value(), self.d_loss_scalar.value())
        result_ctx.synchronize()
        return self.h_loss_scalar.value()[0]

    def sync_gpu_weights_to_host(mut self) raises:
        """Download GPU-resident live & EMA weights back to host lists (for checkpointing/CPU parity)."""
        if not self.gpu_ctx or not self.d_hash or not self.d_mlp or not self.d_hash_ema or not self.d_mlp_ema:
            return
        ref ctx = self.gpu_ctx.value()
        var htotal = len(self.hash_live)
        ctx.enqueue_copy(self.h_hash.value(), self.d_hash.value())
        ctx.enqueue_copy(self.h_mlp.value(), self.d_mlp.value())
        ctx.synchronize()
        _ = external_call["memcpy", Int](
            Int(self.hash_live.unsafe_ptr()), Int(self.h_hash.value().unsafe_ptr()), htotal * 4
        )
        _ = external_call["memcpy", Int](
            Int(self.mlp_live.unsafe_ptr()), Int(self.h_mlp.value().unsafe_ptr()), NRC_MLP_PARAM_COUNT * 4
        )
        ctx.enqueue_copy(self.h_hash.value(), self.d_hash_ema.value())
        ctx.enqueue_copy(self.h_mlp.value(), self.d_mlp_ema.value())
        ctx.synchronize()
        _ = external_call["memcpy", Int](
            Int(self.hash_ema.unsafe_ptr()), Int(self.h_hash.value().unsafe_ptr()), htotal * 4
        )
        _ = external_call["memcpy", Int](
            Int(self.mlp_ema.unsafe_ptr()), Int(self.h_mlp.value().unsafe_ptr()), NRC_MLP_PARAM_COUNT * 4
        )

    def execute_frame_zero_copy(
        mut self,
        mut timeline: SharedGpuTimeline,
        wait_value: UInt64,
        signal_value: UInt64,
        queries_buf: SharedGpuBuffer,
        num_queries: Int,
        radiance_out_buf: SharedGpuBuffer,
        train_suffix_buf: SharedGpuBuffer,
        num_train_samples: Int,
        lr: Float32 = 1.0e-2,
        train_iters: Int = 1,
    ) raises -> Bool:
        """Full zero-copy per-frame TC-NRC pass synchronized with Vulkan via `SharedGpuTimeline`.

        Waits on `wait_value` on MAX GPU's stream, executes `train_iters` GPU-resident Tensor-Core
        Adam steps on `train_suffix_buf`, runs fully-fused Tensor-Core inference from `queries_buf`
        into `radiance_out_buf`, and signals `signal_value` for Vulkan SVGF/ReSTIR GI consumption.
        """
        self._ensure_gpu_weights(use_ema=True)
        var st = self.gpu_stream if self.gpu_stream != 0 else -1
        if wait_value > UInt64(0):
            _ = timeline.wait_on_max(wait_value, stream=st)
        if num_train_samples > 0:
            for _ in range(max(1, train_iters)):
                self.train_device_buffers_tc_gpu(
                    train_suffix_buf.max_device_ptr(),
                    num_train_samples,
                    lr=lr,
                    sync=False,
                )
        if num_queries > 0:
            self.infer_device_buffers_tc_gpu(
                queries_buf.max_device_ptr(),
                radiance_out_buf.max_device_ptr(),
                num_queries,
                use_ema=True,
                sync=False,
            )
        if signal_value > UInt64(0):
            return timeline.signal_from_max(signal_value, stream=st)
        return True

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
