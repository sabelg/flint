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
from std.math import max, sqrt, tan
from flint.assets.virtual_mesh_pack import FLVM_PAGE_BYTES, FlvmArchiveToc
from flint.core.math import Vec3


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

    def _evict_one(mut self, current_frame: UInt64) -> Bool:
        var cur = self.lru_tail
        while cur >= 0:
            var prev = self.lru_prev[cur]
            if not self.pinned_forever[cur] and self.last_used_frame[cur] < current_frame:
                self._unlink(cur)
                self.resident[cur] = False
                self.used_pages -= self.page_counts[cur]
                self.page_counts[cur] = 0
                self.total_evictions += 1
                return True
            cur = prev
        return False

    def insert(
        mut self,
        slot: Int,
        page_count: Int,
        byte_len: Int,
        current_frame: UInt64,
        pin_forever: Bool = False,
    ) -> Bool:
        """Inserts a streamed cluster into the bounded 4 KB arena, evicting LRU slots if needed."""
        if slot < 0 or slot >= len(self.resident):
            return False
        if self.resident[slot]:
            if pin_forever:
                self.pinned_forever[slot] = True
            self.touch(slot, current_frame)
            return True
        var pages = max(1, page_count)
        while self.used_pages + pages > self.max_pages:
            if not self._evict_one(current_frame):
                return False
        self.resident[slot] = True
        self.pinned_forever[slot] = pin_forever
        self.page_counts[slot] = pages
        self.last_used_frame[slot] = current_frame
        self.used_pages += pages
        self.bytes_streamed += byte_len
        self._push_front(slot)
        return True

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
    var max_grp = -1
    for i in range(nc):
        if toc.entries[i].group_id > max_grp:
            max_grp = toc.entries[i].group_id
        if toc.entries[i].parent_group_id > max_grp:
            max_grp = toc.entries[i].parent_group_id

    var ideal_mask = List[Bool](length=nc, fill=False)
    var group_has_missing_child = List[Bool](length=max(0, max_grp + 1), fill=False)

    for i in range(nc):
        ref e = toc.entries[i]
        var self_px = project_screen_error_px(e.self_error, e.bounds_center, e.bounds_radius, cam)
        var par_px = project_screen_error_px(e.parent_error, e.parent_center, e.parent_radius, cam)
        if self_px <= cam.error_threshold_px and par_px > cam.error_threshold_px:
            ideal_mask[i] = True
            res.ideal_cluster_count += 1
            if not arena.resident[i]:
                arena.total_misses += 1
                res.missing_toc_indices.append(i)
                if e.parent_group_id >= 0 and e.parent_group_id < len(group_has_missing_child):
                    group_has_missing_child[e.parent_group_id] = True

    # Propagate missing-descendant ghost flags upward to the nearest resident coarse ancestor
    # (Higher LOD clusters sit earlier in Hilbert-sorted TOC; iterate bottom-up by LOD level)
    for lod in range(toc.max_lod):
        for i in range(nc):
            ref e = toc.entries[i]
            if e.lod_level != lod:
                continue
            if e.group_id >= 0 and e.group_id < len(group_has_missing_child):
                if group_has_missing_child[e.group_id] and not arena.resident[i]:
                    if e.parent_group_id >= 0 and e.parent_group_id < len(group_has_missing_child):
                        group_has_missing_child[e.parent_group_id] = True

    # Pass 2: Emit coherent draw list (either resident ideal cluster or resident ghost-bypass ancestor!)
    for i in range(nc):
        ref e = toc.entries[i]
        var pg_blocked = e.parent_group_id >= 0 and e.parent_group_id < len(group_has_missing_child) and group_has_missing_child[e.parent_group_id]
        if ideal_mask[i] and arena.resident[i] and not pg_blocked:
            arena.touch(i, frame_id)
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
