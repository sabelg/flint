"""Bounded 4 KB GPU Arena, O(1) LRU Eviction & Ghost-Bypass 1-Pixel Cut Solver (`flint.render.virtual_mesh_stream`).

100% Pure Mojo 1.2:
  - Fixed-budget 4 KB-granular `VirtualMeshArena` with O(1) intrusive doubly-linked
    LRU eviction and frame pinning (root clusters stay permanently pinned).
  - Continuous 1-pixel screen-error DAG cut solver (`evaluate_virtual_mesh_cut`)
    with 2-bit ghost-bypass residency fallback (guarantees 0 holes and 0 cracks
    even while fine clusters are still streaming in-flight).
  - Coalesced HTTP/2 `206 Partial Content` byte-range scheduler
    (`coalesce_range_requests`) exploiting 3D-Hilbert disk locality.
"""
from std.collections import List
from std.math import max, min, sqrt, tan
from std.memory import Pointer, bitcast
from flint.assets.city_gis import (
    HttpRangeRequest,
    TileBatchMetadata,
    parse_b3dm_with_metadata_origin,
    parse_cmpt_payload,
    parse_i3dm_payload,
    parse_pnts_payload,
)
from flint.assets.glb_native import parse_native_glb
from flint.assets.meshlet import pack_flvm_page_words
from flint.assets.model import NativeMesh, NativeModel
from flint.assets.virtual_mesh_pack import (
    FLVM_PAGE_BYTES,
    FlvmArchiveToc,
    FlvmClusterTocEntry,
    FlvmPackedMeshletArchive,
    decode_flvm_cluster_slice,
    decode_flvm_page_words_slice,
    pack_flvm_meshlets_compressed,
    read_flvm_range,
    unpack_flvm_meshlets_compressed,
)
from flint.core.jobs import JobPool, run_parallel_ctx
from flint.core.math import Mat4, Vec3
from flint.platform.os import read_bytes
from flint.render.aaa_visbuffer import AAA_FLVM_RESIDENCY_WORDS
from flint.render.render_world import RenderInstancePacket, RenderWorld, ScalableRenderer


@fieldwise_init
struct VirtualCamera(Copyable, ImplicitlyCopyable, Movable):
    var pos: Vec3
    var fov_y_rad: Float32
    var viewport_h: Int
    var error_threshold_px: Float32

    @staticmethod
    def perspective(pos: Vec3, fov_deg: Float32 = Float32(60.0), viewport_h: Int = 1080, error_px: Float32 = Float32(1.0)) -> Self:
        return Self(pos, fov_deg * Float32(0.0174532925), max(1, viewport_h), max(Float32(0.1), error_px))


@always_inline
def project_screen_error_px(obj_error: Float32, center: Vec3, radius: Float32, cam: VirtualCamera) -> Float32:
    if obj_error <= Float32(0.0):
        return Float32(0.0)
    if obj_error >= Float32(1.0e20):
        return Float32(1.0e20)
    var d = center - cam.pos
    var dist = max(Float32(1e-4), sqrt(d.x * d.x + d.y * d.y + d.z * d.z) - radius)
    var proj_scale = Float32(cam.viewport_h) / max(Float32(1e-4), Float32(2.0) * tan(cam.fov_y_rad * Float32(0.5)))
    return (obj_error * proj_scale) / dist


# ---------------------------------------------------------------------------
# 1. Bounded 4 KB GPU Arena with O(1) Intrusive Doubly-Linked LRU
# ---------------------------------------------------------------------------


struct VirtualMeshArena(Copyable, Movable):
    var max_pages: Int
    var used_pages: Int
    var resident: List[Bool]
    var pinned_forever: List[Bool]
    var last_used_frame: List[UInt64]
    var page_counts: List[Int]
    var lru_prev: List[Int]
    var lru_next: List[Int]
    var lru_head: Int  # Most recently used
    var lru_tail: Int  # Least recently used
    var total_hits: Int
    var total_misses: Int
    var total_evictions: Int
    var bytes_streamed: Int

    def __init__(out self, num_clusters: Int, budget_kb: Int = 64):
        var n = max(0, num_clusters)
        self.max_pages = max(1, (max(4, budget_kb) * 1024) // FLVM_PAGE_BYTES)
        self.used_pages = 0
        self.resident = List[Bool](length=n, fill=False)
        self.pinned_forever = List[Bool](length=n, fill=False)
        self.last_used_frame = List[UInt64](length=n, fill=0)
        self.page_counts = List[Int](length=n, fill=0)
        self.lru_prev = List[Int](length=n, fill=-1)
        self.lru_next = List[Int](length=n, fill=-1)
        self.lru_head = -1
        self.lru_tail = -1
        self.total_hits = 0
        self.total_misses = 0
        self.total_evictions = 0
        self.bytes_streamed = 0

    def _unlink(mut self, slot: Int):
        var p = self.lru_prev[slot]
        var nx = self.lru_next[slot]
        if p >= 0:
            self.lru_next[p] = nx
        elif self.lru_head == slot:
            self.lru_head = nx
        if nx >= 0:
            self.lru_prev[nx] = p
        elif self.lru_tail == slot:
            self.lru_tail = p
        self.lru_prev[slot] = -1
        self.lru_next[slot] = -1

    def _push_front(mut self, slot: Int):
        self.lru_prev[slot] = -1
        self.lru_next[slot] = self.lru_head
        if self.lru_head >= 0:
            self.lru_prev[self.lru_head] = slot
        self.lru_head = slot
        if self.lru_tail < 0:
            self.lru_tail = slot

    def touch(mut self, slot: Int, frame_id: UInt64):
        if slot < 0 or slot >= len(self.resident) or not self.resident[slot]:
            return
        self.last_used_frame[slot] = frame_id
        self.total_hits += 1
        if self.lru_head != slot:
            self._unlink(slot)
            self._push_front(slot)

    def evict_one_slot(mut self, current_frame: UInt64) -> Int:
        var cur = self.lru_tail
        while cur >= 0:
            var prev = self.lru_prev[cur]
            if not self.pinned_forever[cur] and self.last_used_frame[cur] < current_frame:
                self._unlink(cur)
                self.resident[cur] = False
                self.used_pages -= self.page_counts[cur]
                self.page_counts[cur] = 0
                self.total_evictions += 1
                return cur
            cur = prev
        return -1

    def _evict_one(mut self, current_frame: UInt64) -> Bool:
        return self.evict_one_slot(current_frame) >= 0

    def insert_collecting_evictions(
        mut self,
        slot: Int,
        page_count: Int,
        byte_len: Int,
        current_frame: UInt64,
        mut evicted_out: List[Int],
        pin_forever: Bool = False,
    ) -> Bool:
        """Inserts a streamed cluster into the bounded 4 KB arena, recording evicted slots in `evicted_out`."""
        if slot < 0 or slot >= len(self.resident):
            return False
        if self.resident[slot]:
            if pin_forever:
                self.pinned_forever[slot] = True
            self.touch(slot, current_frame)
            return True
        var pages = max(1, page_count)
        while self.used_pages + pages > self.max_pages:
            var ev = self.evict_one_slot(current_frame)
            if ev < 0:
                return False
            evicted_out.append(ev)
        self.resident[slot] = True
        self.pinned_forever[slot] = pin_forever
        self.page_counts[slot] = pages
        self.last_used_frame[slot] = current_frame
        self.used_pages += pages
        self.bytes_streamed += byte_len
        self._push_front(slot)
        return True

    def insert(
        mut self,
        slot: Int,
        page_count: Int,
        byte_len: Int,
        current_frame: UInt64,
        pin_forever: Bool = False,
    ) -> Bool:
        """Inserts a streamed cluster into the bounded 4 KB arena, evicting LRU slots if needed."""
        var dummy = List[Int]()
        return self.insert_collecting_evictions(slot, page_count, byte_len, current_frame, dummy, pin_forever)

    def pin_roots(mut self, toc: FlvmArchiveToc):
        """Pins all root clusters (`parent_error >= 1e20`) resident so ghost-bypass never leaves holes."""
        for i in range(len(toc.entries)):
            ref e = toc.entries[i]
            if e.parent_error >= Float32(1.0e20):
                _ = self.insert(i, e.page_count, e.byte_length, 0, pin_forever=True)


# ---------------------------------------------------------------------------
# 2. Ghost-Bypass 1-Pixel Cut Solver & Coalesced Byte-Range Scheduler
# ---------------------------------------------------------------------------


struct ByteRangeRequest(Copyable, Movable):
    var start_byte: Int
    var end_byte: Int
    var toc_indices: List[Int]

    def __init__(out self, start_byte: Int, end_byte: Int):
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.toc_indices = List[Int]()


struct VirtualCutResult(Copyable, Movable):
    var draw_toc_indices: List[Int]
    var ideal_cluster_count: Int
    var draw_triangle_count: Int
    var ghost_fallback_count: Int
    var missing_toc_indices: List[Int]
    var range_requests: List[ByteRangeRequest]

    def __init__(out self):
        self.draw_toc_indices = List[Int]()
        self.ideal_cluster_count = 0
        self.draw_triangle_count = 0
        self.ghost_fallback_count = 0
        self.missing_toc_indices = List[Int]()
        self.range_requests = List[ByteRangeRequest]()


def coalesce_range_requests(
    toc: FlvmArchiveToc,
    missing_indices: List[Int],
    gap_merge_bytes: Int = 16384,
    max_range_bytes: Int = 262144,
) -> List[ByteRangeRequest]:
    """Coalesces Hilbert-ordered missing clusters into minimal HTTP/2 `206 Partial Content` ranges."""
    var out = List[ByteRangeRequest]()
    var n = len(missing_indices)
    if n == 0:
        return out^

    # Sort missing indices by byte_offset ascending
    var sorted_idx = missing_indices.copy()
    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var vi = sorted_idx[i]
            var off_i = toc.entries[vi].byte_offset
            var j = i
            while j >= gap and toc.entries[sorted_idx[j - gap]].byte_offset > off_i:
                sorted_idx[j] = sorted_idx[j - gap]
                j -= gap
            sorted_idx[j] = vi
        gap //= 2

    var first = sorted_idx[0]
    var cur = ByteRangeRequest(
        toc.entries[first].byte_offset,
        toc.entries[first].byte_offset + toc.entries[first].byte_length,
    )
    cur.toc_indices.append(first)

    for i in range(1, n):
        var ti = sorted_idx[i]
        var s = toc.entries[ti].byte_offset
        var e = s + toc.entries[ti].byte_length
        if s <= cur.end_byte + gap_merge_bytes and (e - cur.start_byte) <= max_range_bytes:
            if e > cur.end_byte:
                cur.end_byte = e
            cur.toc_indices.append(ti)
        else:
            out.append(cur^)
            cur = ByteRangeRequest(s, e)
            cur.toc_indices.append(ti)
    out.append(cur^)
    return out^


def evaluate_virtual_mesh_cut(
    toc: FlvmArchiveToc,
    mut arena: VirtualMeshArena,
    cam: VirtualCamera,
    frame_id: UInt64,
) -> VirtualCutResult:
    """Computes continuous 1-pixel DAG cut with 2-bit ghost-bypass residency fallback."""
    var res = VirtualCutResult()
    var nc = len(toc.entries)
    if nc == 0:
        return res^

    # Pass 1: Identify ideal cut clusters & mark groups that have any non-resident ideal child
    var max_grp_limit = min(4_000_000, max(nc * 16, 65536))
    var max_grp = -1
    var max_entry_lod = 0
    for i in range(nc):
        var gid = toc.entries[i].group_id
        var pgid = toc.entries[i].parent_group_id
        if gid >= 0 and gid <= max_grp_limit and gid > max_grp:
            max_grp = gid
        if pgid >= 0 and pgid <= max_grp_limit and pgid > max_grp:
            max_grp = pgid
        var ll = toc.entries[i].lod_level
        if ll >= 0 and ll <= 64 and ll > max_entry_lod:
            max_entry_lod = ll

    var pinned_pages = 0
    for i in range(nc):
        if i < len(arena.resident) and arena.resident[i] and arena.pinned_forever[i]:
            pinned_pages += max(1, arena.page_counts[i])
    var avail_pages = max(0, arena.max_pages - pinned_pages)

    var ideal_mask = List[Bool](length=nc, fill=False)
    var group_has_missing_child = List[Bool](length=max(0, max_grp + 1), fill=False)
    var group_has_uploadable_missing = List[Bool](length=max(0, max_grp + 1), fill=False)
    var group_ideal_pages = List[Int](length=max(0, max_grp + 1), fill=0)

    for i in range(nc):
        ref e = toc.entries[i]
        var self_px = project_screen_error_px(e.self_error, e.bounds_center, e.bounds_radius, cam)
        var par_px = project_screen_error_px(e.parent_error, e.parent_center, e.parent_radius, cam)
        if self_px <= cam.error_threshold_px and par_px > cam.error_threshold_px:
            ideal_mask[i] = True
            res.ideal_cluster_count += 1
            if e.parent_group_id >= 0 and e.parent_group_id < len(group_ideal_pages):
                group_ideal_pages[e.parent_group_id] += max(1, e.page_count)
            if not arena.resident[i]:
                if e.parent_group_id >= 0 and e.parent_group_id < len(group_has_missing_child):
                    group_has_missing_child[e.parent_group_id] = True

    for i in range(nc):
        if not ideal_mask[i] or arena.resident[i]:
            continue
        ref e = toc.entries[i]
        var pg = e.parent_group_id
        var can_fit_group = (
            max(1, e.page_count) <= avail_pages
            and (pg < 0 or pg >= len(group_ideal_pages) or group_ideal_pages[pg] <= avail_pages)
        )
        if can_fit_group:
            arena.total_misses += 1
            res.missing_toc_indices.append(i)
            if pg >= 0 and pg < len(group_has_uploadable_missing):
                group_has_uploadable_missing[pg] = True

    # Propagate missing-descendant ghost flags upward to the nearest resident coarse ancestor
    # (Higher LOD clusters sit earlier in Hilbert-sorted TOC; iterate bottom-up by LOD level)
    var lod_iters = max(0, min(toc.max_lod, min(64, max_entry_lod + 1)))
    for lod in range(lod_iters):
        for i in range(nc):
            ref e = toc.entries[i]
            if e.lod_level != lod:
                continue
            if e.group_id >= 0 and e.group_id < len(group_has_missing_child):
                if group_has_missing_child[e.group_id] and not arena.resident[i]:
                    if e.parent_group_id >= 0 and e.parent_group_id < len(group_has_missing_child):
                        group_has_missing_child[e.parent_group_id] = True
                if group_has_uploadable_missing[e.group_id] and not arena.resident[i]:
                    if e.parent_group_id >= 0 and e.parent_group_id < len(group_has_uploadable_missing):
                        group_has_uploadable_missing[e.parent_group_id] = True

    # Pass 2: Emit coherent draw list (either resident ideal cluster or resident ghost-bypass ancestor!)
    for i in range(nc):
        ref e = toc.entries[i]
        var pg_blocked = e.parent_group_id >= 0 and e.parent_group_id < len(group_has_missing_child) and group_has_missing_child[e.parent_group_id]
        if ideal_mask[i] and arena.resident[i]:
            # Touch resident ideal-cut clusters even when pg_blocked so sibling assembly doesn't thrash
            arena.touch(i, frame_id)
            if not pg_blocked:
                res.draw_toc_indices.append(i)
                res.draw_triangle_count += e.tri_count
        elif (
            e.group_id >= 0
            and e.group_id < len(group_has_missing_child)
            and group_has_missing_child[e.group_id]
            and arena.resident[i]
            and not pg_blocked
        ):
            # Ghost-bypass: render this resident coarse parent cleanly instead of missing children!
            # Only touch when missing descendants cannot fit in avail_pages so a resident coarse
            # ancestor never blocks eviction for its own finer replacement children.
            if not group_has_uploadable_missing[e.group_id]:
                arena.touch(i, frame_id)
            res.draw_toc_indices.append(i)
            res.draw_triangle_count += e.tri_count
            res.ghost_fallback_count += 1

    # Emergency safety fallback: if arena budget prevented every ancestor, draw pinned roots
    if len(res.draw_toc_indices) == 0:
        for i in range(nc):
            if toc.entries[i].parent_error >= Float32(1.0e20) and arena.resident[i]:
                arena.touch(i, frame_id)
                res.draw_toc_indices.append(i)
                res.draw_triangle_count += toc.entries[i].tri_count
                res.ghost_fallback_count += 1

    res.range_requests = coalesce_range_requests(toc, res.missing_toc_indices)
    return res^


# ---------------------------------------------------------------------------
# 3. Live GPU / Tier-0 VirtualMeshStreamer (`ScalableRenderer` Bridge)
# ---------------------------------------------------------------------------


def _build_cluster_native_mesh(
    entry: FlvmClusterTocEntry,
    slice_bytes: List[UInt8],
    local_off: Int,
) -> Tuple[Bool, NativeMesh]:
    var dec = decode_flvm_cluster_slice(slice_bytes, local_off, entry)
    if not dec[0] or len(dec[1]) < 9 or len(dec[4]) < 3:
        return (False, NativeMesh())
    var nm = NativeMesh()
    nm.positions = dec[1].copy()
    nm.normals = dec[2].copy()
    nm.texcoords = dec[3].copy()
    nm.indices = dec[4].copy()
    nm.bounds_center = entry.bounds_center
    nm.bounds_radius = entry.bounds_radius
    nm.bounds_verts = len(nm.positions) // 3
    return (True, nm^)


struct VirtualMeshStreamer(Copyable, Movable):
    var toc: FlvmArchiveToc
    var budget_bytes: Int
    var arena: VirtualMeshArena
    var cluster_mesh_ids: List[Int]
    var cluster_mat_ids: List[Int]
    var last_draw_toc_indices: List[Int]
    var last_draw_mesh_ids: List[Int]
    var frame_counter: UInt64
    var resident_gpu_bytes: Int
    var total_loads: Int
    var total_evictions: Int
    var roots_uploaded: Bool
    var max_uploads_per_frame: Int
    var use_gpu_page_pool: Bool
    var gpu_page_slots: List[Int]
    var free_gpu_page_slots: List[Int]
    var gpu_page_pool_uploads: Int
    var gpu_page_pool_evictions: Int
    var flmp_compressed_bytes: Int
    var flmp_zero_repack_uploads: Int

    def __init__(out self, toc: FlvmArchiveToc, budget_bytes: Int = 64 * 1024 * 1024):
        self.toc = toc.copy()
        self.budget_bytes = max(FLVM_PAGE_BYTES, budget_bytes)
        var budget_kb = max(4, self.budget_bytes // 1024)
        self.arena = VirtualMeshArena(len(toc.entries), budget_kb)
        self.cluster_mesh_ids = List[Int](length=len(toc.entries), fill=-1)
        self.cluster_mat_ids = List[Int](length=len(toc.entries), fill=0)
        self.last_draw_toc_indices = List[Int]()
        self.last_draw_mesh_ids = List[Int]()
        self.frame_counter = UInt64(0)
        self.resident_gpu_bytes = 0
        self.total_loads = 0
        self.total_evictions = 0
        self.roots_uploaded = False
        self.max_uploads_per_frame = 256
        self.use_gpu_page_pool = False
        self.gpu_page_slots = List[Int](length=len(toc.entries), fill=-1)
        self.free_gpu_page_slots = List[Int]()
        self.gpu_page_pool_uploads = 0
        self.gpu_page_pool_evictions = 0
        self.flmp_compressed_bytes = 0
        self.flmp_zero_repack_uploads = 0

    def bind_gpu_page_pool(mut self, mut renderer: ScalableRenderer, page_words: Int = 4096) -> Bool:
        """Binds this streamer to `FlintAaaVulkanRenderer`'s persistent `DEVICE_LOCAL` `FLVM` page-pool
        SSBO + residency table (#003/#065), eliminating per-cluster CPU `register_mesh`/`remove_mesh` churn."""
        if not renderer.uses_vulkan():
            return False
        ref gpu = renderer.gpu_slot[0]
        var cap_pages = max(1, self.arena.max_pages)
        if not gpu.ensure_flvm_page_pool_buffers(cap_pages, page_words):
            return False
        self.free_gpu_page_slots.clear()
        for s in range(cap_pages - 1, -1, -1):
            self.free_gpu_page_slots.append(s)
        self.use_gpu_page_pool = True
        return True

    def last_draw_count(self) -> Int:
        return len(self.last_draw_mesh_ids)

    def resident_cluster_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.cluster_mesh_ids)):
            if self.cluster_mesh_ids[i] >= 0:
                cnt += 1
        return cnt

    def _evict_cluster(mut self, toc_idx: Int, mut renderer: ScalableRenderer):
        if toc_idx < 0 or toc_idx >= len(self.cluster_mesh_ids):
            return
        if self.use_gpu_page_pool and toc_idx < len(self.gpu_page_slots) and self.gpu_page_slots[toc_idx] >= 0:
            var slot = self.gpu_page_slots[toc_idx]
            if renderer.uses_vulkan():
                var empty_pay = List[UInt32]()
                var empty_res = List[UInt32](length=AAA_FLVM_RESIDENCY_WORDS, fill=0)
                _ = renderer.gpu_slot[0].upload_flvm_page_slot_async(slot, empty_pay, empty_res)
            self.gpu_page_slots[toc_idx] = -1
            self.cluster_mesh_ids[toc_idx] = -1
            self.free_gpu_page_slots.append(slot)
            self.resident_gpu_bytes = max(0, self.resident_gpu_bytes - self.toc.entries[toc_idx].byte_length)
            self.total_evictions += 1
            self.gpu_page_pool_evictions += 1
            return
        if self.cluster_mesh_ids[toc_idx] >= 0:
            _ = renderer.remove_mesh(self.cluster_mesh_ids[toc_idx])
            self.cluster_mesh_ids[toc_idx] = -1
            self.resident_gpu_bytes = max(0, self.resident_gpu_bytes - self.toc.entries[toc_idx].byte_length)
            self.total_evictions += 1

    def _upload_cluster(
        mut self,
        toc_idx: Int,
        slice_bytes: List[UInt8],
        local_off: Int,
        mut renderer: ScalableRenderer,
        default_mat_id: Int,
        pin_forever: Bool,
    ) -> Bool:
        if toc_idx < 0 or toc_idx >= len(self.toc.entries):
            return False
        if self.cluster_mesh_ids[toc_idx] >= 0:
            if pin_forever:
                self.arena.pinned_forever[toc_idx] = True
            self.arena.touch(toc_idx, self.frame_counter)
            return True
        var entry = self.toc.entries[toc_idx]
        var eff_mat = (
            entry.material_id
            if (entry.material_id >= 0 and entry.material_id < len(renderer.materials))
            else max(0, default_mat_id)
        )
        if self.use_gpu_page_pool and renderer.uses_vulkan():
            # Persistent GPU `FLVM` page-pool path (#003/#065):
            # Prefer offline-cooked `FLMP` GPU page words directly (zero runtime pack+unpack churn!).
            var pay_words: List[UInt32]
            var page_tris: Int
            var ml_cnt = 1
            var comp_bytes: Int
            var cone_axis = Vec3(0.0, 1.0, 0.0)
            var cone_sin = Float32(2.0)
            var used_zero_repack = False
            var dec_page = decode_flvm_page_words_slice(slice_bytes, local_off, entry)
            if dec_page[0] and len(dec_page[1]) > 0 and dec_page[2] > 0:
                pay_words = dec_page[1].copy()
                page_tris = dec_page[2]
                comp_bytes = dec_page[4]
                cone_axis = dec_page[5]
                cone_sin = dec_page[6]
                used_zero_repack = True
            else:
                var built_fb = _build_cluster_native_mesh(entry, slice_bytes, local_off)
                if not built_fb[0]:
                    return False
                var flmp = pack_flvm_meshlets_compressed(built_fb[1])
                comp_bytes = len(flmp.compressed_bytes)
                ml_cnt = max(1, flmp.meshlet_count)
                var dec_flmp = unpack_flvm_meshlets_compressed(flmp.compressed_bytes)
                var packed_page = (
                    pack_flvm_page_words(built_fb[1], dec_flmp[2], dec_flmp[3])
                    if (dec_flmp[0] and flmp.meshlet_count == 1 and len(dec_flmp[2]) > 0 and len(dec_flmp[3]) > 0)
                    else pack_flvm_page_words(built_fb[1])
                )
                pay_words = packed_page[0].copy()
                page_tris = packed_page[1]
            if len(pay_words) == 0 or page_tris <= 0:
                return False
            var evicted = List[Int]()
            var ok = self.arena.insert_collecting_evictions(
                toc_idx, entry.page_count, entry.byte_length, self.frame_counter, evicted, pin_forever=pin_forever
            )
            for ei in range(len(evicted)):
                self._evict_cluster(evicted[ei], renderer)
            if not ok or len(self.free_gpu_page_slots) == 0:
                return False
            var page_slot = self.free_gpu_page_slots.pop()
            # 12-word (`AAA_FLVM_RESIDENCY_WORDS`) residency entry with real sphere + cone bounds (#003/#065)
            var res_words = List[UInt32](capacity=AAA_FLVM_RESIDENCY_WORDS)
            res_words.append(UInt32(toc_idx))
            res_words.append(UInt32(page_tris & 0xFFFF) | (UInt32(ml_cnt & 0xFFFF) << UInt32(16)))
            res_words.append(UInt32(len(pay_words) * 4))
            res_words.append(UInt32(1) | (UInt32(eff_mat & 0xFFFF) << UInt32(16)))
            res_words.append(bitcast[DType.uint32](entry.bounds_center.x))
            res_words.append(bitcast[DType.uint32](entry.bounds_center.y))
            res_words.append(bitcast[DType.uint32](entry.bounds_center.z))
            res_words.append(bitcast[DType.uint32](max(Float32(1e-4), entry.bounds_radius)))
            res_words.append(bitcast[DType.uint32](cone_axis.x))
            res_words.append(bitcast[DType.uint32](cone_axis.y))
            res_words.append(bitcast[DType.uint32](cone_axis.z))
            res_words.append(bitcast[DType.uint32](cone_sin))
            if not renderer.gpu_slot[0].upload_flvm_page_slot_async(page_slot, pay_words, res_words):
                self.free_gpu_page_slots.append(page_slot)
                return False
            self.gpu_page_slots[toc_idx] = page_slot
            self.cluster_mesh_ids[toc_idx] = page_slot
            self.cluster_mat_ids[toc_idx] = eff_mat
            self.resident_gpu_bytes += entry.byte_length
            self.flmp_compressed_bytes += comp_bytes
            if used_zero_repack:
                self.flmp_zero_repack_uploads += 1
            self.total_loads += 1
            self.gpu_page_pool_uploads += 1
            return True
        var built = _build_cluster_native_mesh(entry, slice_bytes, local_off)
        if not built[0]:
            return False
        var mid = renderer.register_mesh(built[1], eff_mat, build_lods=False)
        if mid < 0:
            return False
        if renderer.uses_vulkan():
            ref gpu = renderer.gpu_slot[0]
            if mid >= len(gpu.geom.meshes) or gpu.geom.meshes[mid].lod_count == 0:
                _ = renderer.remove_mesh(mid)
                return False

        var evicted = List[Int]()
        var ok = self.arena.insert_collecting_evictions(
            toc_idx, entry.page_count, entry.byte_length, self.frame_counter, evicted, pin_forever=pin_forever
        )
        for ei in range(len(evicted)):
            self._evict_cluster(evicted[ei], renderer)
        if not ok:
            _ = renderer.remove_mesh(mid)
            return False

        self.cluster_mesh_ids[toc_idx] = mid
        self.cluster_mat_ids[toc_idx] = eff_mat
        self.resident_gpu_bytes += entry.byte_length
        self.total_loads += 1
        return True

    def _finalize_draw_lists(mut self, cut: VirtualCutResult):
        self.last_draw_toc_indices.clear()
        self.last_draw_mesh_ids.clear()
        for i in range(len(cut.draw_toc_indices)):
            var ti = cut.draw_toc_indices[i]
            if ti >= 0 and ti < len(self.cluster_mesh_ids):
                var mid = self.cluster_mesh_ids[ti]
                if mid >= 0:
                    self.last_draw_toc_indices.append(ti)
                    self.last_draw_mesh_ids.append(mid)

    def _plan_uploadable_slots(self, cut: VirtualCutResult) -> List[Bool]:
        var nc = len(self.toc.entries)
        var can_upload = List[Bool](length=nc, fill=False)
        if nc == 0 or len(cut.missing_toc_indices) == 0:
            return can_upload^

        var max_grp_limit = min(4_000_000, max(nc * 16, 65536))
        var max_grp = -1
        for i in range(nc):
            var pg = self.toc.entries[i].parent_group_id
            if pg >= 0 and pg <= max_grp_limit and pg > max_grp:
                max_grp = pg

        var group_missing_pages = List[Int](length=max(0, max_grp + 1), fill=0)
        for mi in range(len(cut.missing_toc_indices)):
            var ti = cut.missing_toc_indices[mi]
            if ti >= 0 and ti < nc:
                var pg = self.toc.entries[ti].parent_group_id
                if pg >= 0 and pg < len(group_missing_pages):
                    group_missing_pages[pg] += max(1, self.toc.entries[ti].page_count)

        var free_pages = max(0, self.arena.max_pages - self.arena.used_pages)
        var evictable_pages = 0
        for i in range(len(self.arena.resident)):
            if (
                self.arena.resident[i]
                and not self.arena.pinned_forever[i]
                and self.arena.last_used_frame[i] < self.frame_counter
            ):
                evictable_pages += max(1, self.arena.page_counts[i])
        var rem_capacity = free_pages + evictable_pages

        var seen_grp = List[Bool](length=max(0, max_grp + 1), fill=False)
        var approved_grp = List[Bool](length=max(0, max_grp + 1), fill=False)
        for ri in range(len(cut.range_requests)):
            ref req = cut.range_requests[ri]
            for ki in range(len(req.toc_indices)):
                var ti = req.toc_indices[ki]
                if ti < 0 or ti >= nc:
                    continue
                var pg = self.toc.entries[ti].parent_group_id
                var pc = max(1, self.toc.entries[ti].page_count)
                if pg >= 0 and pg < len(approved_grp):
                    if not seen_grp[pg]:
                        seen_grp[pg] = True
                        if group_missing_pages[pg] <= rem_capacity:
                            approved_grp[pg] = True
                            rem_capacity -= group_missing_pages[pg]
                    can_upload[ti] = approved_grp[pg]
                else:
                    if pc <= rem_capacity:
                        can_upload[ti] = True
                        rem_capacity -= pc
        return can_upload^

    def update_from_file(
        mut self,
        flvm_path: String,
        cam: VirtualCamera,
        mut renderer: ScalableRenderer,
        default_mat_id: Int = 0,
    ) -> VirtualCutResult:
        """Evaluates the 1-px cut and streams missing clusters via `os.read_at` within `budget_bytes`."""
        if renderer.uses_vulkan() and not self.use_gpu_page_pool:
            _ = self.bind_gpu_page_pool(renderer)
        self.frame_counter += 1
        if not self.roots_uploaded:
            for i in range(len(self.toc.entries)):
                ref e = self.toc.entries[i]
                if e.parent_error >= Float32(1.0e20):
                    var raw = read_flvm_range(flvm_path, e.byte_offset, e.byte_length)
                    _ = self._upload_cluster(i, raw, 0, renderer, default_mat_id, pin_forever=True)
            self.roots_uploaded = True

        var cut = evaluate_virtual_mesh_cut(self.toc, self.arena, cam, self.frame_counter)
        var can_upload = self._plan_uploadable_slots(cut)
        var uploaded = 0
        var cap = self.max_uploads_per_frame
        for ri in range(len(cut.range_requests)):
            if cap > 0 and uploaded >= cap:
                break
            ref req = cut.range_requests[ri]
            var any_approved = False
            for ki in range(len(req.toc_indices)):
                var ti = req.toc_indices[ki]
                if ti >= 0 and ti < len(can_upload) and can_upload[ti]:
                    any_approved = True
                    break
            if not any_approved:
                continue
            var span_len = req.end_byte - req.start_byte
            if span_len <= 0:
                continue
            var buf = read_flvm_range(flvm_path, req.start_byte, span_len)
            if len(buf) < span_len:
                continue
            for ki in range(len(req.toc_indices)):
                if cap > 0 and uploaded >= cap:
                    break
                var ti = req.toc_indices[ki]
                if ti < 0 or ti >= len(can_upload) or not can_upload[ti]:
                    continue
                var local_off = self.toc.entries[ti].byte_offset - req.start_byte
                if self._upload_cluster(ti, buf, local_off, renderer, default_mat_id, pin_forever=False):
                    uploaded += 1

        if uploaded > 0:
            cut = evaluate_virtual_mesh_cut(self.toc, self.arena, cam, self.frame_counter)
        self._finalize_draw_lists(cut)
        return cut^

    def update_from_bytes(
        mut self,
        archive: List[UInt8],
        cam: VirtualCamera,
        mut renderer: ScalableRenderer,
        default_mat_id: Int = 0,
    ) -> VirtualCutResult:
        """Evaluates the 1-px cut and uploads missing clusters from an in-memory `.flvm` buffer."""
        if renderer.uses_vulkan() and not self.use_gpu_page_pool:
            _ = self.bind_gpu_page_pool(renderer)
        self.frame_counter += 1
        if not self.roots_uploaded:
            for i in range(len(self.toc.entries)):
                ref e = self.toc.entries[i]
                if e.parent_error >= Float32(1.0e20):
                    _ = self._upload_cluster(i, archive, e.byte_offset, renderer, default_mat_id, pin_forever=True)
            self.roots_uploaded = True

        var cut = evaluate_virtual_mesh_cut(self.toc, self.arena, cam, self.frame_counter)
        var can_upload = self._plan_uploadable_slots(cut)
        var uploaded = 0
        var cap = self.max_uploads_per_frame
        for ri in range(len(cut.range_requests)):
            if cap > 0 and uploaded >= cap:
                break
            ref req = cut.range_requests[ri]
            for ki in range(len(req.toc_indices)):
                if cap > 0 and uploaded >= cap:
                    break
                var ti = req.toc_indices[ki]
                if ti < 0 or ti >= len(can_upload) or not can_upload[ti]:
                    continue
                var off = self.toc.entries[ti].byte_offset
                if self._upload_cluster(ti, archive, off, renderer, default_mat_id, pin_forever=False):
                    uploaded += 1

        if uploaded > 0:
            cut = evaluate_virtual_mesh_cut(self.toc, self.arena, cam, self.frame_counter)
        self._finalize_draw_lists(cut)
        return cut^

    def emit_to_render_world(
        self,
        mut rw: RenderWorld,
        entity_base: UInt64,
        world_mat: Mat4,
        prev_world_mat: Mat4,
        uniform_scale: Float32 = 1.0,
        has_prev: Bool = False,
        material_override: Int = -1,
    ):
        for i in range(len(self.last_draw_toc_indices)):
            var ti = self.last_draw_toc_indices[i]
            var mid = self.last_draw_mesh_ids[i]
            if mid < 0:
                continue
            var mat_id = material_override if material_override >= 0 else self.cluster_mat_ids[ti]
            var flvm_slot = (
                self.gpu_page_slots[ti]
                if (self.use_gpu_page_pool and ti >= 0 and ti < len(self.gpu_page_slots))
                else -1
            )
            rw.instances.append(
                RenderInstancePacket(
                    entity_base ^ UInt64(ti + 1),
                    mid,
                    world_mat,
                    prev_world_mat,
                    mat_id,
                    uniform_scale,
                    has_prev,
                    True,
                    flvm_page_slot=flvm_slot,
                )
            )

    def shutdown(mut self, mut renderer: ScalableRenderer):
        for i in range(len(self.cluster_mesh_ids)):
            if self.use_gpu_page_pool and i < len(self.gpu_page_slots) and self.gpu_page_slots[i] >= 0:
                self.gpu_page_slots[i] = -1
                self.cluster_mesh_ids[i] = -1
            elif self.cluster_mesh_ids[i] >= 0:
                _ = renderer.remove_mesh(self.cluster_mesh_ids[i])
                self.cluster_mesh_ids[i] = -1
        self.free_gpu_page_slots.clear()
        self.use_gpu_page_pool = False
        self.arena = VirtualMeshArena(len(self.toc.entries), max(4, self.budget_bytes // 1024))
        self.last_draw_toc_indices.clear()
        self.last_draw_mesh_ids.clear()
        self.frame_counter = UInt64(0)
        self.resident_gpu_bytes = 0
        self.roots_uploaded = False


# ---------------------------------------------------------------------------
# 4. Frame-Budgeted Async `JobPool` OGC 3D Tiles 1.1 Streamer (`AsyncTileStreamer`)
# ---------------------------------------------------------------------------


struct DecodedTilePayload(Copyable, Movable):
    """Background-decoded OGC 3D Tiles 1.0/1.1 payload ready for main-thread GPU upload."""

    var node_id: Int
    var uri: String
    var tile_format: String
    var ok: Bool
    var applied_rtc: Bool
    var byte_size: Int
    var model: NativeModel
    var metadata: TileBatchMetadata

    def __init__(out self, node_id: Int = -1, uri: String = ""):
        self.node_id = node_id
        self.uri = uri
        self.tile_format = ""
        self.ok = False
        self.applied_rtc = False
        self.byte_size = 0
        self.model = NativeModel()
        self.metadata = TileBatchMetadata()


struct _AsyncTileBatchCtx(Movable):
    var node_ids: List[Int]
    var uris: List[String]
    var use_geo_origin: Bool
    var origin_lat: Float64
    var origin_lon: Float64
    var origin_alt: Float64
    var outputs: List[DecodedTilePayload]

    def __init__(
        out self,
        var node_ids: List[Int],
        var uris: List[String],
        use_geo_origin: Bool,
        origin_lat: Float64,
        origin_lon: Float64,
        origin_alt: Float64,
    ):
        var n = min(len(node_ids), len(uris))
        self.node_ids = node_ids^
        self.uris = uris^
        self.use_geo_origin = use_geo_origin
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.origin_alt = origin_alt
        self.outputs = List[DecodedTilePayload](capacity=n)
        for i in range(n):
            self.outputs.append(DecodedTilePayload(self.node_ids[i], self.uris[i]))


def _decode_single_tile_file(
    node_id: Int,
    uri: String,
    use_geo_origin: Bool,
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64,
) -> DecodedTilePayload:
    """Decodes `.b3dm`, `.cmpt`, `.i3dm`, `.pnts`, or `.glb` payload + `_BATCHID`/metadata."""
    var res = DecodedTilePayload(node_id, uri)
    if uri.byte_length() == 0 or uri.startswith("http://") or uri.startswith("https://"):
        return res^
    var raw = read_bytes(uri)
    if len(raw) == 0:
        return res^
    res.byte_size = len(raw)

    var low = uri.lower()
    var is_b3dm = (len(raw) >= 4 and raw[0] == 98 and raw[1] == 51 and raw[2] == 100 and raw[3] == 109) or low.endswith(".b3dm")
    var is_cmpt = (len(raw) >= 4 and raw[0] == 99 and raw[1] == 109 and raw[2] == 112 and raw[3] == 116) or low.endswith(".cmpt")
    var is_i3dm = (len(raw) >= 4 and raw[0] == 105 and raw[1] == 51 and raw[2] == 100 and raw[3] == 109) or low.endswith(".i3dm")
    var is_pnts = (len(raw) >= 4 and raw[0] == 112 and raw[1] == 110 and raw[2] == 116 and raw[3] == 115) or low.endswith(".pnts")

    if is_b3dm:
        res.tile_format = "b3dm"
        var parsed = parse_b3dm_with_metadata_origin(
            raw, use_geo_origin, origin_lat, origin_lon, origin_alt, uri
        )
        res.ok = parsed[0]
        if res.ok:
            res.model = parsed[1].copy()
            res.metadata = parsed[2].copy()
            res.applied_rtc = parsed[3]
    elif is_cmpt:
        res.tile_format = "cmpt"
        var parsed = parse_cmpt_payload(raw, uri)
        if parsed[0] and len(parsed[1]) > 0:
            res.model = parsed[1][0].copy()
            for mi in range(1, len(parsed[1])):
                for ki in range(len(parsed[1][mi].meshes)):
                    res.model.meshes.append(parsed[1][mi].meshes[ki].copy())
            if len(parsed[2]) > 0:
                res.metadata = parsed[2][0].copy()
            res.ok = len(res.model.meshes) > 0
    elif is_i3dm:
        res.tile_format = "i3dm"
        var parsed = parse_i3dm_payload(raw, uri)
        if parsed[0]:
            res.model = parsed[1].copy()
            res.metadata = parsed[3].copy()
            res.ok = len(res.model.meshes) > 0
    elif is_pnts:
        res.tile_format = "pnts"
        var parsed = parse_pnts_payload(raw, uri)
        if parsed[0]:
            var pm = NativeModel()
            pm.meshes.append(parsed[1].to_native_mesh())
            res.model = pm^
            res.metadata = parsed[2].copy()
            res.ok = True
    else:
        res.tile_format = "glb"
        var mdl = parse_native_glb(raw, uri)
        res.ok = len(mdl.meshes) > 0
        if res.ok:
            res.model = mdl^

    if res.ok:
        res.model.ensure_topology()
    return res^


def _async_tile_decode_worker(ctx_addr: Int, chunk_idx: Int):
    ref ctx = Pointer[_AsyncTileBatchCtx, origin=MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if chunk_idx < 0 or chunk_idx >= len(ctx.outputs):
        return
    ctx.outputs[chunk_idx] = _decode_single_tile_file(
        ctx.node_ids[chunk_idx],
        ctx.uris[chunk_idx],
        ctx.use_geo_origin,
        ctx.origin_lat,
        ctx.origin_lon,
        ctx.origin_alt,
    )


struct AsyncTileStreamer(Copyable, Movable):
    """Frame-budgeted async `JobPool` OGC 3D Tiles 1.1 decode queue & commit scheduler.

    - Offloads file I/O + `.b3dm`/`.cmpt`/`.i3dm`/`.pnts`/`.glb` decoding and `_BATCHID`/
      `EXT_structural_metadata` parsing to parallel `JobPool` worker threads.
    - Plans HTTP/HTTPS byte-range requests for remote `http://`/`https://` tileset URIs.
    - Meters main-thread GPU mesh uploads via `max_commits_per_frame` (0 = commit all ready
      within the frame; `>0` = strict per-frame budget carrying excess decoded tiles across frames).
    """

    var pending_node_ids: List[Int]
    var pending_uris: List[String]
    var ready_queue: List[DecodedTilePayload]
    var planned_http_requests: List[HttpRangeRequest]
    var max_commits_per_frame: Int
    var worker_threads: Int
    var total_batches_dispatched: Int
    var total_tiles_decoded: Int
    var total_tiles_committed: Int

    def __init__(out self, max_commits_per_frame: Int = 0, worker_threads: Int = 2):
        self.pending_node_ids = List[Int]()
        self.pending_uris = List[String]()
        self.ready_queue = List[DecodedTilePayload]()
        self.planned_http_requests = List[HttpRangeRequest]()
        self.max_commits_per_frame = max(0, max_commits_per_frame)
        self.worker_threads = max(1, min(8, worker_threads))
        self.total_batches_dispatched = 0
        self.total_tiles_decoded = 0
        self.total_tiles_committed = 0

    def has_queued_or_ready(self, node_id: Int) -> Bool:
        for i in range(len(self.pending_node_ids)):
            if self.pending_node_ids[i] == node_id:
                return True
        for i in range(len(self.ready_queue)):
            if self.ready_queue[i].node_id == node_id:
                return True
        return False

    def enqueue_tile(mut self, node_id: Int, uri: String, priority_sse: Float32 = Float32(0.0)):
        if uri.byte_length() == 0 or self.has_queued_or_ready(node_id):
            return
        if uri.startswith("http://") or uri.startswith("https://"):
            self.planned_http_requests.append(HttpRangeRequest(uri, node_id, priority_sse, 0, -1))
            return
        self.pending_node_ids.append(node_id)
        self.pending_uris.append(uri)

    def dispatch_decode_jobs(
        mut self,
        use_geo_origin: Bool = False,
        origin_lat: Float64 = 0.0,
        origin_lon: Float64 = 0.0,
        origin_alt: Float64 = 0.0,
    ) -> Int:
        """Decodes all pending tiles in parallel on `JobPool` workers and moves results into `ready_queue`."""
        var n = min(len(self.pending_node_ids), len(self.pending_uris))
        if n == 0:
            return 0
        var ctx = _AsyncTileBatchCtx(
            self.pending_node_ids.copy(),
            self.pending_uris.copy(),
            use_geo_origin,
            origin_lat,
            origin_lon,
            origin_alt,
        )
        self.pending_node_ids.clear()
        self.pending_uris.clear()

        var pool = JobPool()
        var w_count = min(self.worker_threads, n)
        if w_count > 1 and pool.start(w_count):
            run_parallel_ctx(pool, n, ctx, _async_tile_decode_worker)
            pool.stop()
        else:
            # 1-tile fast path (still runs through identical JobPool worker kernel)
            _ = pool.allocate()
            run_parallel_ctx(pool, n, ctx, _async_tile_decode_worker)

        self.total_batches_dispatched += 1
        var ok_cnt = 0
        for i in range(len(ctx.outputs)):
            if ctx.outputs[i].ok:
                self.ready_queue.append(ctx.outputs[i].copy())
                self.total_tiles_decoded += 1
                ok_cnt += 1
        return ok_cnt

    def pop_frame_budgeted_commits(mut self) -> List[DecodedTilePayload]:
        """Pops up to `max_commits_per_frame` decoded tiles (or all ready if `0`) for GPU upload."""
        var out = List[DecodedTilePayload]()
        var avail = len(self.ready_queue)
        if avail == 0:
            return out^
        var take = avail if self.max_commits_per_frame <= 0 else min(avail, self.max_commits_per_frame)
        for _ in range(take):
            out.append(self.ready_queue.pop(0))
            self.total_tiles_committed += 1
        return out^

    def clear(mut self):
        self.pending_node_ids.clear()
        self.pending_uris.clear()
        self.ready_queue.clear()
        self.planned_http_requests.clear()

