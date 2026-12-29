"""Portable MAX workgroup attention for TRELLIS and UltraTex/Pixal3D."""
from max.gpu import barrier, block_idx, thread_idx
from std.math import exp, exp2
from std.memory import unsafe_stack_allocation


def attention_tile[
    dim: Int, dtype: DType, sparse: Bool
](
    q: Pointer[Scalar[dtype], MutAnyOrigin],
    kv: Pointer[Scalar[dtype], MutAnyOrigin],
    dst: Pointer[Scalar[dtype], MutAnyOrigin],
    blocks: Pointer[Int32, MutAnyOrigin],
    keys: Int32,
    heads: Int32,
    q_stride: Int32,
    q_off: Int32,
    kv_stride: Int32,
    k_off: Int32,
    v_off: Int32,
    scale: Float32,
    query_blocks: Int32,
    keep: Int32,
):
    """One 128-thread workgroup per query/head; stream 64 keys at a time."""
    comptime assert dim <= 128
    var row = Int(block_idx.x) // Int(heads)
    var head = Int(block_idx.x) % Int(heads)
    var tid = Int(thread_idx.x)
    var scores = unsafe_stack_allocation[64, Float32, address_space=.shared]()
    var peak = unsafe_stack_allocation[1, Float32, address_space=.shared]()
    var qbase = row * Int(q_stride) + Int(q_off) + head * dim
    var total = Float32(0)
    var numerator = Float32(0)
    var maximum = -Float32.max
    var tiles = Int(keep) if sparse else (Int(keys) + 63) // 64
    for tile in range(tiles):
        var first = tile * 64
        comptime if sparse:
            var group = head * Int(query_blocks) + row // 128
            first = Int(blocks.unsafe_load(group * Int(keep) + tile)) * 64
        var count = min(64, Int(keys) - first)
        if tid < count:
            var kbase = (first + tid) * Int(kv_stride) + Int(k_off) + head * dim
            var dot = Float32(0)
            for d in range(dim):
                dot += Float32(q.unsafe_load(qbase + d)) * Float32(
                    kv.unsafe_load(kbase + d)
                )
            scores.unsafe_store(tid, dot * scale)
        barrier()
        if tid == 0:
            var m = maximum
            for k in range(count):
                m = max(m, scores.unsafe_load(k))
            peak.unsafe_store(0, m)
        barrier()
        var next_max = peak.unsafe_load(0)
        var delta = maximum - next_max
        var correction = exp2(delta) if sparse else exp(delta)
        maximum = next_max
        if tid < count:
            delta = scores.unsafe_load(tid) - maximum
            scores.unsafe_store(tid, exp2(delta) if sparse else exp(delta))
        barrier()
        if tid < dim:
            numerator *= correction
            total *= correction
            for k in range(count):
                var prob = scores.unsafe_load(k)
                total += prob
                comptime if sparse:
                    prob = Float32(BFloat16(prob))
                var v = (
                    (first + k) * Int(kv_stride) + Int(v_off) + head * dim + tid
                )
                numerator += prob * Float32(kv.unsafe_load(v))
        barrier()
    if tid < dim:
        var value = numerator / total if total > 0 else Float32(0)
        comptime if not sparse:
            value = Float32(Float16(value))
        dst.unsafe_store(
            (row * Int(heads) + head) * dim + tid, value.cast[dtype]()
        )
