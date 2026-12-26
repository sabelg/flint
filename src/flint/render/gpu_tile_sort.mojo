"""Unified GPU Tile-Binned Sorting, Hierarchical Blelloch Scan & 4-Node K-Buffer OIT (`gpu_tile_sort.mojo`).

Flint v6 shared GPU backbone powering:
  1. Hierarchical multi-block Blelloch exclusive prefix scan (`blelloch_block_scan_shader`,
     `blelloch_block_add_shader`, and bit-exact CPU reference `blelloch_prefix_scan_cpu`).
  2. Tile-binned `(tile_id, depth16)` 32-bit key packing, 4-bit radix histogram/scatter,
     and per-tile `[start, end)` range extraction (`tile_radix_histogram_shader`,
     `tile_radix_scatter_shader`, `tile_range_extract_shader`, `tile_binned_radix_sort_cpu`).
  3. 4-node depth-sorted K-buffer OIT compositor primitives (`KBufferNode`, `KBuffer4Pixel`,
     `kbuffer4_tile_resolve_shader`) shared across 3DGS, translucent glass/water, and VFX particles.
"""
from std.collections import List
from std.math import max, min
from std.memory import bitcast
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE

comptime TILE_SORT_BLOCK_SIZE: Int = 256
comptime TILE_SORT_TILE_SIZE: Int = 16
comptime TILE_SORT_RADIX_BITS: Int = 4
comptime TILE_SORT_BUCKETS: Int = 16
comptime KBUFFER_MAX_NODES: Int = 4
comptime TILE_SORT_EARLY_OUT_T: Float32 = 0.004

comptime KBUF_LAYER_TRANSLUCENT: UInt32 = 0
comptime KBUF_LAYER_GLASS: UInt32 = 1
comptime KBUF_LAYER_WATER: UInt32 = 2
comptime KBUF_LAYER_VFX: UInt32 = 3


# ============================================================================
# 1. Tile-Depth Key Packing & Quantization
# ============================================================================

@always_inline
def pack_tile_depth_key(tile_id: UInt32, depth16: UInt32) -> UInt32:
    """Packs `(tile_id: 16b, depth16: 16b)` into a sortable 32-bit unsigned key."""
    return ((tile_id & UInt32(0xFFFF)) << UInt32(16)) | (depth16 & UInt32(0xFFFF))


@always_inline
def unpack_tile_depth_key(key: UInt32) -> Tuple[UInt32, UInt32]:
    """Unpacks `(tile_id, depth16)` from a 32-bit tile-depth sort key."""
    return ((key >> UInt32(16)) & UInt32(0xFFFF), key & UInt32(0xFFFF))


@always_inline
def quantize_depth_u16(
    z_view: Float32,
    z_near: Float32 = 0.05,
    z_far: Float32 = 1000.0,
    front_to_back: Bool = True,
) -> UInt32:
    """Monotonic 16-bit depth quantization (`0..65535`) for front-to-back or back-to-front sorting."""
    var span = max(Float32(1e-4), z_far - z_near)
    var norm = max(Float32(0.0), min(Float32(1.0), (z_view - z_near) / span))
    var q = UInt32(Int(norm * Float32(65535.0) + Float32(0.5)))
    if q > UInt32(65535):
        q = UInt32(65535)
    return q if front_to_back else (UInt32(65535) - q)


# ============================================================================
# 2. Hierarchical Multi-Block Blelloch Prefix Scan (CPU Reference + SPIR-V)
# ============================================================================

def blelloch_prefix_scan_cpu(values: List[UInt32]) -> Tuple[List[UInt32], UInt32]:
    """Bit-exact multi-block hierarchical Blelloch exclusive prefix scan (`block_size = 256`).
    Mirrors the exact GPU 3-stage pipeline: per-block Blelloch scan -> recursive scan of block sums
    -> block-sum add back. Returns `(exclusive_prefix, total_sum)`.
    """
    var n = len(values)
    var out = List[UInt32](length=n, fill=UInt32(0))
    if n == 0:
        return (out^, UInt32(0))

    var blk = TILE_SORT_BLOCK_SIZE
    var n_blocks = (n + blk - 1) // blk
    var block_sums = List[UInt32](length=n_blocks, fill=UInt32(0))
    var scratch = List[UInt32](length=blk, fill=UInt32(0))

    # Stage 1: Per-block Blelloch up-sweep + down-sweep
    for b in range(n_blocks):
        var base = b * blk
        for i in range(blk):
            scratch[i] = values[base + i] if (base + i) < n else UInt32(0)

        # Up-sweep (reduction)
        var offset = 1
        var d = blk >> 1
        while d > 0:
            for tid in range(d):
                var ai = offset * (2 * tid + 1) - 1
                var bi = offset * (2 * tid + 2) - 1
                scratch[bi] += scratch[ai]
            offset <<= 1
            d >>= 1

        block_sums[b] = scratch[blk - 1]
        scratch[blk - 1] = UInt32(0)

        # Down-sweep
        var step = 1
        while step < blk:
            offset >>= 1
            for tid in range(step):
                var ai = offset * (2 * tid + 1) - 1
                var bi = offset * (2 * tid + 2) - 1
                var t = scratch[ai]
                scratch[ai] = scratch[bi]
                scratch[bi] += t
            step <<= 1

        for i in range(blk):
            if base + i < n:
                out[base + i] = scratch[i]

    if n_blocks == 1:
        return (out^, block_sums[0])

    # Stage 2: Recursively scan block_sums
    var scanned_sums = blelloch_prefix_scan_cpu(block_sums)
    var total = scanned_sums[1]

    # Stage 3: Add scanned block offset back to each block
    for b in range(1, n_blocks):
        var add_v = scanned_sums[0][b]
        var base = b * blk
        var end_i = min(n, base + blk)
        for i in range(base, end_i):
            out[i] += add_v

    return (out^, total)


def blelloch_block_scan_shader(
    bind_in: Int = 0,
    bind_out: Int = 1,
    bind_sums: Int = 2,
    push_words: Int = 16,
) -> List[UInt32]:
    """SPIR-V 1.5 compute shader: 256-lane workgroup Blelloch exclusive prefix scan.
    Supports both standalone bindings `(0, 1, 2)` and 10-binding `gs3d_pipe_layout` parity (`BIND_3DGS_META = 7`)
    via word offsets `push[1]=in_off, push[2]=out_off, push[3]=sums_off`.
    Push[0] = element count `n` (or indirect from `b_in[push[4]]` when `push[0] == 0xFFFFFFFF`).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=push_words)
    var b_in = s.buffer(bind_in)
    var b_out = b_in if bind_out == bind_in else s.buffer(bind_out)
    var b_sums = b_in if bind_sums == bind_in else (b_out if bind_sums == bind_out else s.buffer(bind_sums))

    var lds = s.workgroup_array_u32(TILE_SORT_BLOCK_SIZE)
    var lds_ptr = lds[0]
    var lds_var = lds[1]

    var lid = s.local_axis(0)
    var wgid = s.workgroup_axis(0)
    var gid = s.invocation_axis(0)
    var n = s.push_word(0)
    var in_off = s.push_word(1)
    var out_off = s.push_word(2)
    var sums_off = s.push_word(3)

    var in_bounds = s.ult(gid, n)
    var val_v = s.uvar(s.uint(0))
    s.begin_if(in_bounds)
    s.store(val_v, s.load_word(b_in, s.iadd(in_off, gid)))
    s.end_if()
    s.store_workgroup_u32(lds_ptr, lds_var, lid, s.load_u(val_v))
    s.workgroup_barrier()

    # Up-sweep reduction across log2(256) = 8 levels
    var offset = 1
    for _ in range(8):
        var stride_u = s.uint(UInt32(offset * 2))
        var off_u = s.uint(UInt32(offset))
        var bi = s.isub(s.imul(s.iadd(lid, s.uint(1)), stride_u), s.uint(1))
        var cond = s.ult(bi, s.uint(UInt32(TILE_SORT_BLOCK_SIZE)))
        s.begin_if(cond)
        var ai = s.isub(bi, off_u)
        var va = s.load_workgroup_u32(lds_ptr, lds_var, ai)
        var vb = s.load_workgroup_u32(lds_ptr, lds_var, bi)
        s.store_workgroup_u32(lds_ptr, lds_var, bi, s.iadd(va, vb))
        s.end_if()
        s.workgroup_barrier()
        offset *= 2

    # Lane 0 writes block sum and clears root for exclusive scan
    var is_zero = s.ieq(lid, s.uint(0))
    s.begin_if(is_zero)
    var last_idx = s.uint(UInt32(TILE_SORT_BLOCK_SIZE - 1))
    var tot = s.load_workgroup_u32(lds_ptr, lds_var, last_idx)
    s.store_word(b_sums, s.iadd(sums_off, wgid), tot)
    s.store_workgroup_u32(lds_ptr, lds_var, last_idx, s.uint(0))
    s.end_if()
    s.workgroup_barrier()

    # Down-sweep across 8 levels
    var d_off = TILE_SORT_BLOCK_SIZE // 2
    for _ in range(8):
        var stride_u = s.uint(UInt32(d_off * 2))
        var off_u = s.uint(UInt32(d_off))
        var bi = s.isub(s.imul(s.iadd(lid, s.uint(1)), stride_u), s.uint(1))
        var cond = s.ult(bi, s.uint(UInt32(TILE_SORT_BLOCK_SIZE)))
        s.begin_if(cond)
        var ai = s.isub(bi, off_u)
        var va = s.load_workgroup_u32(lds_ptr, lds_var, ai)
        var vb = s.load_workgroup_u32(lds_ptr, lds_var, bi)
        s.store_workgroup_u32(lds_ptr, lds_var, ai, vb)
        s.store_workgroup_u32(lds_ptr, lds_var, bi, s.iadd(va, vb))
        s.end_if()
        s.workgroup_barrier()
        d_off //= 2

    s.begin_if(in_bounds)
    s.store_word(b_out, s.iadd(out_off, gid), s.load_workgroup_u32(lds_ptr, lds_var, lid))
    s.end_if()
    return s.finish()


def blelloch_block_add_shader(
    bind_data: Int = 0,
    bind_sums: Int = 1,
    push_words: Int = 16,
) -> List[UInt32]:
    """SPIR-V 1.5 compute shader: adds scanned `block_sums[wgid]` back to every element in block `wgid`.
    Push[0] = element count `n`, Push[1] = data_off, Push[2] = sums_off.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=push_words)
    var b_data = s.buffer(bind_data)
    var b_sums = b_data if bind_sums == bind_data else s.buffer(bind_sums)
    var gid = s.invocation_axis(0)
    var wgid = s.workgroup_axis(0)
    var n = s.push_word(0)
    var data_off = s.push_word(1)
    var sums_off = s.push_word(2)
    s.return_if(s.uge(gid, n))
    var add_v = s.load_word(b_sums, s.iadd(sums_off, wgid))
    var d_idx = s.iadd(data_off, gid)
    var cur_v = s.load_word(b_data, d_idx)
    s.store_word(b_data, d_idx, s.iadd(cur_v, add_v))
    return s.finish()


# ============================================================================
# 3. Tile-Binned 4-Bit Radix Sort & Per-Tile Range Extraction (SPIR-V + CPU)
# ============================================================================

def tile_radix_histogram_shader(
    bind_keys: Int = 0,
    bind_hist: Int = 1,
    push_words: Int = 16,
    bind_keys_alt: Int = -1,
) -> List[UInt32]:
    """SPIR-V 1.5 compute shader: 256-lane workgroup 4-bit radix digit histogram.
    Push[0] = n, Push[1] = bit_shift (0..28), Push[2] = num_blocks, Push[3] = hist_off, Push[4] = use_alt_keys (0|1).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=push_words)
    var b_keys = s.buffer(bind_keys)
    var b_hist = b_keys if bind_hist == bind_keys else s.buffer(bind_hist)
    var b_keys_alt = b_keys
    if bind_keys_alt >= 0 and bind_keys_alt != bind_keys and bind_keys_alt != bind_hist:
        b_keys_alt = s.buffer(bind_keys_alt)

    var lds_h = s.workgroup_array_u32(TILE_SORT_BUCKETS)
    var lds_ptr = lds_h[0]
    var lds_var = lds_h[1]

    var lid = s.local_axis(0)
    var wgid = s.workgroup_axis(0)
    var gid = s.invocation_axis(0)
    var n = s.push_word(0)
    var shift = s.push_word(1)
    var num_blocks = s.push_word(2)
    var hist_off = s.push_word(3)
    var use_alt = s.ine(s.push_word(4), s.uint(0))

    var is_bkt = s.ult(lid, s.uint(UInt32(TILE_SORT_BUCKETS)))
    s.begin_if(is_bkt)
    s.store_workgroup_u32(lds_ptr, lds_var, lid, s.uint(0))
    s.end_if()
    s.workgroup_barrier()

    var in_b = s.ult(gid, n)
    s.begin_if(in_b)
    var k_v = s.uvar(s.uint(0))
    if bind_keys_alt >= 0 and bind_keys_alt != bind_keys:
        s.begin_if(use_alt)
        s.store(k_v, s.load_word(b_keys_alt, gid))
        s.begin_else()
        s.store(k_v, s.load_word(b_keys, gid))
        s.end_if()
    else:
        s.store(k_v, s.load_word(b_keys, gid))
    var d = s.bit_and(s.shr(s.load_u(k_v), shift), s.uint(15))
    _ = s.atomic_add_workgroup_u32(lds_ptr, lds_var, d, s.uint(1))
    s.end_if()
    s.workgroup_barrier()

    s.begin_if(is_bkt)
    var cnt = s.load_workgroup_u32(lds_ptr, lds_var, lid)
    var out_idx = s.iadd(hist_off, s.iadd(s.imul(lid, num_blocks), wgid))
    s.store_word(b_hist, out_idx, cnt)
    s.end_if()
    return s.finish()


def tile_radix_scatter_shader(
    bind_kin: Int = 0,
    bind_vin: Int = 1,
    bind_off: Int = 2,
    bind_kout: Int = 3,
    bind_vout: Int = 4,
    push_words: Int = 16,
) -> List[UInt32]:
    """SPIR-V 1.5 compute shader: stable 256-lane workgroup 4-bit radix scatter.
    Supports bidirectional ping-pong (`push[4] == 1` swaps A<->B) on 10-binding `gs3d_pipe_layout`.
    Push[0] = n, Push[1] = bit_shift, Push[2] = num_blocks, Push[3] = off_base, Push[4] = swap_ab (0|1).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=push_words)
    var b_kin = s.buffer(bind_kin)
    var b_vin = s.buffer(bind_vin)
    var b_off = s.buffer(bind_off)
    var b_kout = s.buffer(bind_kout)
    var b_vout = s.buffer(bind_vout)

    var lds_d = s.workgroup_array_u32(TILE_SORT_BLOCK_SIZE)
    var lds_base = s.workgroup_array_u32(TILE_SORT_BUCKETS)

    var lid = s.local_axis(0)
    var wgid = s.workgroup_axis(0)
    var gid = s.invocation_axis(0)
    var n = s.push_word(0)
    var shift = s.push_word(1)
    var num_blocks = s.push_word(2)
    var off_base = s.push_word(3)
    var swap_ab = s.ine(s.push_word(4), s.uint(0))

    var is_bkt = s.ult(lid, s.uint(UInt32(TILE_SORT_BUCKETS)))
    s.begin_if(is_bkt)
    var off_idx = s.iadd(off_base, s.iadd(s.imul(lid, num_blocks), wgid))
    s.store_workgroup_u32(lds_base[0], lds_base[1], lid, s.load_word(b_off, off_idx))
    s.end_if()

    var in_b = s.ult(gid, n)
    var key_v = s.uvar(s.uint(0))
    var val_v = s.uvar(s.uint(0))
    var dig_v = s.uvar(s.uint(16))
    s.begin_if(in_b)
    s.begin_if(swap_ab)
    var k2 = s.load_word(b_kout, gid)
    s.store(key_v, k2)
    s.store(val_v, s.load_word(b_vout, gid))
    s.store(dig_v, s.bit_and(s.shr(k2, shift), s.uint(15)))
    s.begin_else()
    var k = s.load_word(b_kin, gid)
    s.store(key_v, k)
    s.store(val_v, s.load_word(b_vin, gid))
    s.store(dig_v, s.bit_and(s.shr(k, shift), s.uint(15)))
    s.end_if()
    s.end_if()
    s.store_workgroup_u32(lds_d[0], lds_d[1], lid, s.load_u(dig_v))
    s.workgroup_barrier()

    s.begin_if(in_b)
    var my_d = s.load_u(dig_v)
    var rank_v = s.uvar(s.uint(0))
    var j_v = s.uvar(s.uint(0))
    s.begin_loop()
    var j_cur = s.load_u(j_v)
    s.break_if(s.uge(j_cur, lid))
    var other_d = s.load_workgroup_u32(lds_d[0], lds_d[1], j_cur)
    var same = s.ieq(other_d, my_d)
    s.store(rank_v, s.iadd(s.load_u(rank_v), s.select_u(same, s.uint(1), s.uint(0))))
    s.store(j_v, s.iadd(j_cur, s.uint(1)))
    s.end_loop()

    var dst = s.iadd(s.load_workgroup_u32(lds_base[0], lds_base[1], my_d), s.load_u(rank_v))
    s.begin_if(swap_ab)
    s.store_word(b_kin, dst, s.load_u(key_v))
    s.store_word(b_vin, dst, s.load_u(val_v))
    s.begin_else()
    s.store_word(b_kout, dst, s.load_u(key_v))
    s.store_word(b_vout, dst, s.load_u(val_v))
    s.end_if()
    s.end_if()
    return s.finish()


def tile_range_extract_shader(
    bind_keys: Int = 0,
    bind_ranges: Int = 1,
    push_words: Int = 16,
    count_word: Int = -1,
) -> List[UInt32]:
    """SPIR-V 1.5 compute shader: extracts `[start, end)` index bounds per `tile_id` from sorted keys.
    Push[0] = max_n, Push[1] = num_tiles, Push[2] = ranges_off,
    Push[3] = optional `count_word_plus_1` (when `count_word >= 0` or `Push[3] > 0`, reads live `expanded_keys`
    directly from `b_ranges[count_word]` — e.g. `b_meta[GS3D_META_EXPANDED_KEYS_WORD]` — instead of scanning all
    `max_keys` sentinels!)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=push_words)
    var b_keys = s.buffer(bind_keys)
    var b_ranges = b_keys if bind_ranges == bind_keys else s.buffer(bind_ranges)
    var gid = s.invocation_axis(0)
    var n_cap = s.push_word(0)
    var num_tiles = s.push_word(1)
    var r_off = s.push_word(2)
    var n_v = s.uvar(n_cap)
    if count_word >= 0:
        var live_n = s.load_word(b_ranges, s.uint(UInt32(count_word)))
        s.store(n_v, s.umin(n_cap, live_n))
    else:
        var cw_p1 = s.push_word(3)
        s.begin_if(s.ine(cw_p1, s.uint(0)))
        var live_n = s.load_word(b_ranges, s.isub(cw_p1, s.uint(1)))
        s.store(n_v, s.umin(n_cap, live_n))
        s.end_if()
    var n = s.load_u(n_v)
    s.return_if(s.uge(gid, n))

    var cur_tile = s.shr(s.load_word(b_keys, gid), s.uint(16))
    var cur_oob = s.uge(cur_tile, num_tiles)
    s.begin_if(cur_oob)
    # Close `prev_tile` before returning when encountering a `0xFFFFFFFF` sentinel tail!
    var has_prev_s = s.ine(gid, s.uint(0))
    s.begin_if(has_prev_s)
    var prev_tile_s = s.shr(s.load_word(b_keys, s.isub(gid, s.uint(1))), s.uint(16))
    var prev_ok_s = s.ult(prev_tile_s, num_tiles)
    s.begin_if(prev_ok_s)
    s.store_word(b_ranges, s.iadd(r_off, s.iadd(s.imul(prev_tile_s, s.uint(2)), s.uint(1))), gid)
    s.end_if()
    s.end_if()
    s.end_if()
    s.return_if(cur_oob)

    var is_first = s.ieq(gid, s.uint(0))
    s.begin_if(is_first)
    s.store_word(b_ranges, s.iadd(r_off, s.imul(cur_tile, s.uint(2))), s.uint(0))
    s.begin_else()
    var prev_tile = s.shr(s.load_word(b_keys, s.isub(gid, s.uint(1))), s.uint(16))
    var changed = s.ine(prev_tile, cur_tile)
    s.begin_if(changed)
    s.store_word(b_ranges, s.iadd(r_off, s.imul(cur_tile, s.uint(2))), gid)
    var prev_ok = s.ult(prev_tile, num_tiles)
    s.begin_if(prev_ok)
    s.store_word(b_ranges, s.iadd(r_off, s.iadd(s.imul(prev_tile, s.uint(2)), s.uint(1))), gid)
    s.end_if()
    s.end_if()
    s.end_if()

    var is_last = s.ieq(s.iadd(gid, s.uint(1)), n)
    s.begin_if(is_last)
    s.store_word(b_ranges, s.iadd(r_off, s.iadd(s.imul(cur_tile, s.uint(2)), s.uint(1))), n)
    s.end_if()
    return s.finish()


def tile_binned_radix_sort_cpu(
    keys: List[UInt32], vals: List[UInt32], num_tiles: Int
) -> Tuple[List[UInt32], List[UInt32], List[UInt32], List[UInt32]]:
    """CPU reference 8-pass 4-bit stable radix sort + per-tile `[starts, ends)` extraction.
    Scales cleanly to 100K+ `(tile_id, depth16)` pairs in linear time `O(N)`.
    """
    var n = min(len(keys), len(vals))
    var cur_k = List[UInt32](length=n, fill=UInt32(0))
    var cur_v = List[UInt32](length=n, fill=UInt32(0))
    var tmp_k = List[UInt32](length=n, fill=UInt32(0))
    var tmp_v = List[UInt32](length=n, fill=UInt32(0))
    for i in range(n):
        cur_k[i] = keys[i]
        cur_v[i] = vals[i]

    var counts = List[UInt32](length=TILE_SORT_BUCKETS, fill=UInt32(0))
    for pass_idx in range(8):
        var shift = UInt32(pass_idx * 4)
        for b in range(TILE_SORT_BUCKETS):
            counts[b] = UInt32(0)
        for i in range(n):
            var d = Int((cur_k[i] >> shift) & UInt32(15))
            counts[d] += UInt32(1)
        var scanned = blelloch_prefix_scan_cpu(counts)
        var offsets = scanned[0].copy()
        for i in range(n):
            var d = Int((cur_k[i] >> shift) & UInt32(15))
            var dst = Int(offsets[d])
            offsets[d] += UInt32(1)
            tmp_k[dst] = cur_k[i]
            tmp_v[dst] = cur_v[i]
        for i in range(n):
            cur_k[i] = tmp_k[i]
            cur_v[i] = tmp_v[i]

    var safe_tiles = max(1, num_tiles)
    var starts = List[UInt32](length=safe_tiles, fill=UInt32(0))
    var ends = List[UInt32](length=safe_tiles, fill=UInt32(0))
    for i in range(n):
        var tid = Int(cur_k[i] >> UInt32(16))
        if tid < safe_tiles:
            if i == 0 or Int(cur_k[i - 1] >> UInt32(16)) != tid:
                starts[tid] = UInt32(i)
            if i + 1 == n or Int(cur_k[i + 1] >> UInt32(16)) != tid:
                ends[tid] = UInt32(i + 1)
    return (cur_k^, cur_v^, starts^, ends^)


# ============================================================================
# 4. 4-Node K-Buffer OIT Compositor Primitives (CPU Reference + SPIR-V)
# ============================================================================

@fieldwise_init
struct KBufferNode(Copyable, ImplicitlyCopyable, Movable):
    """One translucent fragment entry in a 4-node depth-sorted K-buffer."""
    var depth: Float32
    var r: Float32
    var g: Float32
    var b: Float32
    var alpha: Float32
    var ior: Float32
    var layer_kind: UInt32

    def __init__(out self):
        self.depth = Float32(1e30)
        self.r = Float32(0.0)
        self.g = Float32(0.0)
        self.b = Float32(0.0)
        self.alpha = Float32(0.0)
        self.ior = Float32(1.0)
        self.layer_kind = KBUF_LAYER_TRANSLUCENT


struct KBuffer4Pixel(Copyable, Movable):
    """Per-pixel 4-node front-to-back depth-sorted K-buffer with tail folding & early-out."""
    var n0: KBufferNode
    var n1: KBufferNode
    var n2: KBufferNode
    var n3: KBufferNode
    var count: Int
    var overflow_count: Int

    def __init__(out self):
        self.n0 = KBufferNode()
        self.n1 = KBufferNode()
        self.n2 = KBufferNode()
        self.n3 = KBufferNode()
        self.count = 0
        self.overflow_count = 0

    def insert(mut self, node: KBufferNode):
        """Inserts `node` maintaining ascending front-to-back depth order (`n0 <= n1 <= n2 <= n3`)."""
        if node.alpha <= Float32(1e-4):
            return
        var cur = node
        if cur.depth < self.n0.depth:
            var t = self.n0
            self.n0 = cur
            cur = t
        if cur.depth < self.n1.depth:
            var t = self.n1
            self.n1 = cur
            cur = t
        if cur.depth < self.n2.depth:
            var t = self.n2
            self.n2 = cur
            cur = t
        if cur.depth < self.n3.depth:
            var evicted = self.n3
            self.n3 = cur
            cur = evicted
        if self.count < KBUFFER_MAX_NODES:
            self.count += 1
        else:
            # Blend overflow tail into farthest slot `n3` so energy is preserved
            self.overflow_count += 1
            if cur.alpha > Float32(1e-4):
                var rem = Float32(1.0) - self.n3.alpha
                self.n3.r = self.n3.r + rem * cur.r * cur.alpha
                self.n3.g = self.n3.g + rem * cur.g * cur.alpha
                self.n3.b = self.n3.b + rem * cur.b * cur.alpha
                self.n3.alpha = min(Float32(0.999), self.n3.alpha + rem * cur.alpha)

    def composite_over_opaque(
        self, bg_r: Float32, bg_g: Float32, bg_b: Float32
    ) -> Tuple[Float32, Float32, Float32, Float32]:
        """Front-to-back Porter-Duff compositing with early transmittance termination (`T < 0.004`).
        Returns `(out_r, out_g, out_b, final_transmittance)`.
        """
        var acc_r = Float32(0.0)
        var acc_g = Float32(0.0)
        var acc_b = Float32(0.0)
        var T = Float32(1.0)

        for slot in range(self.count):
            if T < TILE_SORT_EARLY_OUT_T:
                break
            var nd = self.n0 if slot == 0 else (self.n1 if slot == 1 else (self.n2 if slot == 2 else self.n3))
            var a = max(Float32(0.0), min(Float32(1.0), nd.alpha))
            acc_r += T * a * nd.r
            acc_g += T * a * nd.g
            acc_b += T * a * nd.b
            T *= Float32(1.0) - a

        return (acc_r + T * bg_r, acc_g + T * bg_g, acc_b + T * bg_b, T)


def kbuffer4_tile_resolve_shader() -> List[UInt32]:
    """SPIR-V 1.5 compute shader: resolves per-pixel 4-node K-buffers front-to-back over HDR target
    with early transmittance termination (`T < 0.004`) and TSR reactive weight emission.
    Bindings:
      0 = kbuf_nodes (`16` f32 words/pixel: 4 nodes x `(r, g, b, alpha)` pre-sorted front-to-back)
      1 = hdr_out (`8` f32 words/pixel: `[0..2]=rgb`)
      2 = reactive_out (`1` f32 word/pixel)
    Push[0] = width, Push[1] = height.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=4)
    var b_kbuf = s.buffer(0)
    var b_hdr = s.buffer(1)
    var b_react = s.buffer(2)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w = s.push_word(0)
    var h = s.push_word(1)
    s.return_if(s.logical_or(s.uge(px, w), s.uge(py, h)))

    var pix = s.iadd(s.imul(py, w), px)
    var kbase = s.imul(pix, s.uint(16))
    var acc_r = s.fvar(s.float(0.0))
    var acc_g = s.fvar(s.float(0.0))
    var acc_b = s.fvar(s.float(0.0))
    var trans = s.fvar(s.float(1.0))

    for slot in range(KBUFFER_MAX_NODES):
        var t_cur = s.load_f(trans)
        var keep = s.fge(t_cur, s.float(TILE_SORT_EARLY_OUT_T))
        s.begin_if(keep)
        var off = s.iadd(kbase, s.uint(UInt32(slot * 4)))
        var nr = s.load_float(b_kbuf, off)
        var ng = s.load_float(b_kbuf, s.iadd(off, s.uint(1)))
        var nb = s.load_float(b_kbuf, s.iadd(off, s.uint(2)))
        var na = s.nclamp(s.load_float(b_kbuf, s.iadd(off, s.uint(3))), s.float(0.0), s.float(1.0))
        var wt = s.fmul(t_cur, na)
        s.store(acc_r, s.fma(wt, nr, s.load_f(acc_r)))
        s.store(acc_g, s.fma(wt, ng, s.load_f(acc_g)))
        s.store(acc_b, s.fma(wt, nb, s.load_f(acc_b)))
        s.store(trans, s.fmul(t_cur, s.fsub(s.float(1.0), na)))
        s.end_if()

    var hbase = s.imul(pix, s.uint(8))
    var bg_r = s.load_float(b_hdr, hbase)
    var bg_g = s.load_float(b_hdr, s.iadd(hbase, s.uint(1)))
    var bg_b = s.load_float(b_hdr, s.iadd(hbase, s.uint(2)))
    var t_end = s.load_f(trans)

    s.store_float(b_hdr, hbase, s.fma(t_end, bg_r, s.load_f(acc_r)))
    s.store_float(b_hdr, s.iadd(hbase, s.uint(1)), s.fma(t_end, bg_g, s.load_f(acc_g)))
    s.store_float(b_hdr, s.iadd(hbase, s.uint(2)), s.fma(t_end, bg_b, s.load_f(acc_b)))
    var cov = s.fsub(s.float(1.0), t_end)
    s.store_float(b_react, pix, s.nclamp(cov, s.float(0.0), s.float(1.0)))
    return s.finish()
