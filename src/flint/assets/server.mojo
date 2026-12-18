"""Flint v5 Async `AssetServer`: Persistent `.flpk` v3 Mounts, Generational Arenas, Budgeted Mip Streaming & Live Hot-Reload (`server.mojo`).

Architecture:
  - **Persistent `FlpkV3MappedArchive` Mounts**: Zero per-read `mmap`/`munmap` churn across mounted `.flpk` v3 packs.
  - **`TypedAssetStorage[T: AssetPayload]`**: Generational arenas (`Handle[T]`) rejecting stale handles in O(1),
    strong reference counting (`retain` / `release`), and tick-ordered LRU eviction of unreferenced slots.
  - **Progressive Byte-Budgeted Mip/LOD Streaming**: Backed by `AaaResidencyStreamer` (`stream_budget_bytes_per_tick`),
    loading `sub_id = 0` mip tails (`mip 4..N`) immediately with zero hitch and streaming high-res mips (`4 -> 3 -> 2 -> 1 -> 0`)
    within strict per-tick byte budgets.
  - **Live Recursive `AssetWatcher` Hot-Reload**: Watches loose workspace directories (including newly created subdirectories)
    and reloads modified `.png` / `.glb` / `.hdr` / `.ttf` / `.wav` / raw assets in-place under the exact same `Handle[T]`
    while bumping `reload_epoch++`.
"""
from std.collections import Dict, Optional
from std.ffi import external_call
from std.sys import size_of
from std.sys.info import CompilationTarget
from flint.app.engine_app import Resource
from flint.core.jobs import JobPool, NO_JOB
from flint.ecs.world import comp_hash64
from flint.assets.asset_ref import AssetRef, normalize_asset_rel_path
from flint.assets.cooker_v2 import (
    AssetDepGraph,
    CookedAssetBundle,
    DEFAULT_COOK_CACHE_DIR,
    DEFAULT_DEP_GRAPH_FILE,
    SUB_ID_EMBEDDED_TEX_BASE,
    SUB_ID_FLMAT_MATERIALS,
    cook_hdr_texture_bundle,
    cook_png_texture_bundle,
    cook_single_source_bytes,
    cook_ttf_font_bundle,
    decode_flmat_materials_chunk,
    lookup_or_cook_ddc,
)
from flint.assets.flmat import FlmatAsset
from flint.assets.flpk_v3 import (
    ASSET_KIND_AUDIO,
    CHUNK_COMP_NONE,
    COOKED_AUD_SLAB_MAGIC,
    COOKED_AUD_SLAB_VERSION,
    SUB_ID_FONT_OUTLINES,
    SUB_ID_AUDIO_PAGE_HASHES,
    AUDIO_STREAM_PAGE_BYTES,
    crc64_ecma_ptr,
    _ptr_u64,
    ASSET_KIND_FONT,
    ASSET_KIND_HDR,
    ASSET_KIND_MESH,
    ASSET_KIND_RAW,
    ASSET_KIND_TEXTURE,
    SUB_ID_BVH8_COLLIDER,
    SUB_ID_PRIMARY_OR_TAIL,
    TEX_FMT_BC5_UNORM,
    TEX_FMT_BC6H_UFLOAT,
    TEX_FMT_BC7_SRGB,
    TEX_FMT_BC7_UNORM,
    AssetMeta,
    AssetPayload,
    AssetUuid,
    FlpkV3MappedArchive,
    Handle,
    UntypedHandle,
    clone_geometry_pool,
    decode_audio_pcm_slab,
    decode_bvh8_collider_slab,
    decode_cooked_mesh_slab_into,
    decode_cooked_mesh_slab_ptr_into,
    decode_texture_tail_slab,
    load_or_init_flmeta,
    mip_to_sub_id,
    parse_flmeta_bytes,
    read_flmeta,
)
from flint.assets.meshlet import AaaGeometryPool
from flint.assets.watcher import AssetWatcher
from flint.audio.qoa import decode_qoa
from flint.audio.stream import StreamSourceInfo, probe_stream_region, probe_stream_source
from flint.physics.bvh import Bvh8MeshCollider
from flint.platform.audio import decode_wav
from flint.platform.os import file_size, is_symlink, list_directory, open_read, os_opendir, read_bytes
from flint.platform.vulkan import (
    FORMAT_BC5_UNORM,
    FORMAT_BC6H_UFLOAT,
    FORMAT_BC7_SRGB,
    FORMAT_BC7_UNORM,
    VulkanGpu,
)
from flint.render.aaa_render_graph import AaaResidencyStreamer, bc_format_mip_bytes
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.font import SdfFont


comptime ASSET_STATE_UNLOADED: Int = 0
comptime ASSET_STATE_LOADING: Int = 1
comptime ASSET_STATE_READY: Int = 2
comptime ASSET_STATE_FAILED: Int = 3


struct PendingVramMipRelease(Copyable, ImplicitlyCopyable, Movable):
    """GPU mip-release descriptor queued when `AssetServer` demotes a texture mip under VRAM pressure."""
    var texture_slot: Int
    var bindless_idx: Int
    var released_mip: Int
    var new_min_mip: Int
    var released_vram_bytes: Int
    var generation: UInt32

    def __init__(
        out self,
        texture_slot: Int = 0,
        bindless_idx: Int = -1,
        released_mip: Int = 0,
        new_min_mip: Int = 0,
        released_vram_bytes: Int = 0,
        generation: UInt32 = UInt32(0),
    ):
        self.texture_slot = texture_slot
        self.bindless_idx = bindless_idx
        self.released_mip = released_mip
        self.new_min_mip = new_min_mip
        self.released_vram_bytes = released_vram_bytes
        self.generation = generation


@fieldwise_init
struct _QueuedUploadGen(Copyable, ImplicitlyCopyable, Movable):
    """Generation guard tracking the exact slot generation when a mip/LOD upload was queued."""
    var target_id: Int
    var sub_level: Int
    var is_mesh_lod: Bool
    var generation: UInt32


# ============================================================================
# 1. Concrete `AssetPayload` Types
# ============================================================================

struct RawBytesAsset(AssetPayload):
    var bytes: List[UInt8]

    def __init__(out self):
        self.bytes = List[UInt8]()

    def __init__(out self, var bytes: List[UInt8]):
        self.bytes = bytes^

    @staticmethod
    def asset_kind() -> UInt8:
        return ASSET_KIND_RAW

    def byte_footprint(self) -> Int:
        return len(self.bytes)


struct CookedMeshAsset(AssetPayload):
    var geom: AaaGeometryPool
    var has_collider: Bool
    var collider: Bvh8MeshCollider
    var resident_lod: Int
    var resident_lod_slab: List[UInt8]
    var source_mount: Int
    var materials: List[FlmatAsset]
    var embedded_textures: List[CookedTextureAsset]
    var embedded_texture_handles: List[Handle[CookedTextureAsset]]

    def __init__(out self):
        self.geom = AaaGeometryPool()
        self.has_collider = False
        self.collider = Bvh8MeshCollider()
        self.resident_lod = 0
        self.resident_lod_slab = List[UInt8]()
        self.source_mount = -1
        self.materials = List[FlmatAsset]()
        self.embedded_textures = List[CookedTextureAsset]()
        self.embedded_texture_handles = List[Handle[CookedTextureAsset]]()

    def __init__(out self, *, copy: Self):
        self.geom = clone_geometry_pool(copy.geom)
        self.has_collider = copy.has_collider
        self.collider = copy.collider.copy()
        self.resident_lod = copy.resident_lod
        self.resident_lod_slab = copy.resident_lod_slab.copy()
        self.source_mount = copy.source_mount
        self.materials = copy.materials.copy()
        self.embedded_textures = copy.embedded_textures.copy()
        self.embedded_texture_handles = copy.embedded_texture_handles.copy()

    @staticmethod
    def asset_kind() -> UInt8:
        return ASSET_KIND_MESH

    def byte_footprint(self) -> Int:
        var tex_bytes = 0
        for ti in range(len(self.embedded_textures)):
            tex_bytes += self.embedded_textures[ti].byte_footprint()
        return (
            (len(self.geom.vertex_words) + len(self.geom.index_words) + len(self.geom.meshlet_words)) * 4
            + len(self.resident_lod_slab)
            + len(self.collider.triangles) * 52
            + len(self.collider.nodes) * 256
            + tex_bytes
        )


struct CookedTextureAsset(AssetPayload, Copyable):
    var width: Int
    var height: Int
    var mip_count: Int
    var tail_first_mip: Int
    var resident_min_mip: Int
    var tex_format: UInt8
    var mip_sizes: Array[UInt32, 16]
    var mips: List[List[UInt8]]

    def __init__(out self):
        self.width = 0
        self.height = 0
        self.mip_count = 0
        self.tail_first_mip = 0
        self.resident_min_mip = 0
        self.tex_format = TEX_FMT_BC7_SRGB
        self.mip_sizes = Array[UInt32, 16](fill=0)
        self.mips = List[List[UInt8]]()

    def __init__(out self, *, copy: Self):
        self.width = copy.width
        self.height = copy.height
        self.mip_count = copy.mip_count
        self.tail_first_mip = copy.tail_first_mip
        self.resident_min_mip = copy.resident_min_mip
        self.tex_format = copy.tex_format
        self.mip_sizes = copy.mip_sizes.copy()
        self.mips = copy.mips.copy()

    @staticmethod
    def asset_kind() -> UInt8:
        return ASSET_KIND_TEXTURE

    def byte_footprint(self) -> Int:
        var sum = 0
        for i in range(len(self.mips)):
            sum += len(self.mips[i])
        return max(64, sum)


struct CookedHdrAsset(AssetPayload):
    var width: Int
    var height: Int
    var mip_count: Int
    var tail_first_mip: Int
    var resident_min_mip: Int
    var mip_sizes: Array[UInt32, 16]
    var mips: List[List[UInt8]]

    def __init__(out self):
        self.width = 0
        self.height = 0
        self.mip_count = 0
        self.tail_first_mip = 0
        self.resident_min_mip = 0
        self.mip_sizes = Array[UInt32, 16](fill=0)
        self.mips = List[List[UInt8]]()

    @staticmethod
    def asset_kind() -> UInt8:
        return ASSET_KIND_HDR

    def byte_footprint(self) -> Int:
        var sum = 0
        for i in range(len(self.mips)):
            sum += len(self.mips[i])
        return max(64, sum)


struct CookedFontAsset(AssetPayload):
    var font: SdfFont
    var dsf_data: List[UInt8]

    def __init__(out self):
        self.font = SdfFont()
        self.dsf_data = List[UInt8]()

    @staticmethod
    def asset_kind() -> UInt8:
        return ASSET_KIND_FONT

    def byte_footprint(self) -> Int:
        return len(self.dsf_data) + len(self.font.atlas)


struct CookedAudioAsset(AssetPayload):
    var channels: Int
    var sample_rate: Int
    var samples: List[Int16]

    def __init__(out self):
        self.channels = 0
        self.sample_rate = 0
        self.samples = List[Int16]()

    @staticmethod
    def asset_kind() -> UInt8:
        return ASSET_KIND_AUDIO

    def byte_footprint(self) -> Int:
        return len(self.samples) * 2


# ============================================================================
# 2. Generational Ref-Counted `TypedAssetStorage[T: AssetPayload]`
# ============================================================================

comptime AssetEvictCallback = def(Int, Int) thin -> None


struct TypedAssetStorage[T: AssetPayload](Movable):
    """Generational arena with O(1) stale-handle rejection, `Optional[T]` slot residency,
    strong ref-counts, immediate payload deinit on LRU eviction/unload, and hot-reload epochs."""
    var payloads: List[Optional[Self.T]]
    var occupied: List[Bool]
    var states: List[Int]
    var generations: List[UInt32]
    var ref_counts: List[Int]
    var reload_epochs: List[UInt64]
    var last_used_tick: List[UInt64]
    var uuids: List[AssetUuid]
    var rel_paths: List[String]
    var slot_cpu_bytes: List[Int]
    var slot_vram_bytes: List[Int]
    var free_slots: List[UInt32]
    var path_to_slot: Dict[String, Int]
    var uuid_to_slot: Dict[String, Int]
    var live_count: Int
    var cpu_live_bytes: Int
    var vram_live_bytes: Int
    var live_bytes: Int
    var evict_ctx: Int
    var evict_cb: Optional[AssetEvictCallback]

    def __init__(out self):
        self.payloads = List[Optional[Self.T]]()
        self.occupied = List[Bool]()
        self.states = List[Int]()
        self.generations = List[UInt32]()
        self.ref_counts = List[Int]()
        self.reload_epochs = List[UInt64]()
        self.last_used_tick = List[UInt64]()
        self.uuids = List[AssetUuid]()
        self.rel_paths = List[String]()
        self.slot_cpu_bytes = List[Int]()
        self.slot_vram_bytes = List[Int]()
        self.free_slots = List[UInt32]()
        self.path_to_slot = Dict[String, Int]()
        self.uuid_to_slot = Dict[String, Int]()
        self.live_count = 0
        self.cpu_live_bytes = 0
        self.vram_live_bytes = 0
        self.live_bytes = 0
        self.evict_ctx = 0
        self.evict_cb = None

    def set_evict_hook(mut self, ctx: Int, cb: AssetEvictCallback):
        self.evict_ctx = ctx
        self.evict_cb = Optional[AssetEvictCallback](cb)

    def clear_evict_hook(mut self):
        self.evict_ctx = 0
        self.evict_cb = None

    def set_slot_vram_bytes_at(mut self, s: Int, vram_bytes: Int) -> Bool:
        if s < 0 or s >= len(self.occupied) or not self.occupied[s]:
            return False
        var prev_vram = self.slot_vram_bytes[s]
        var next_vram = max(0, vram_bytes)
        self.slot_vram_bytes[s] = next_vram
        self.vram_live_bytes = max(0, self.vram_live_bytes - prev_vram + next_vram)
        self.live_bytes = self.cpu_live_bytes + self.vram_live_bytes
        return True

    def set_slot_vram_bytes(mut self, handle: Handle[Self.T], vram_bytes: Int) -> Bool:
        return self.set_slot_vram_bytes_at(self.valid_slot(handle), vram_bytes)

    @staticmethod
    @always_inline
    def _uuid_key(uuid: AssetUuid) -> String:
        return String(uuid.hi) + ":" + String(uuid.lo)

    def find_slot_by_path(self, rel_path: String) -> Int:
        var lookup = rel_path
        var norm = normalize_asset_rel_path(rel_path)
        if norm[0] and norm[1].byte_length() > 0:
            lookup = norm[1]
        var found = self.path_to_slot.get(lookup)
        if found:
            var s = found.value()
            if s >= 0 and s < len(self.occupied) and self.occupied[s] and self.rel_paths[s] == lookup:
                return s
        if lookup != rel_path:
            var raw_found = self.path_to_slot.get(rel_path)
            if raw_found:
                var s = raw_found.value()
                if s >= 0 and s < len(self.occupied) and self.occupied[s] and self.rel_paths[s] == rel_path:
                    return s
        var alt = String()
        if lookup.startswith("assets/") and lookup.byte_length() > 7:
            alt = String(lookup[byte=7:])
        elif lookup.byte_length() > 0:
            alt = String("assets/") + lookup
        if alt.byte_length() > 0:
            var alt_found = self.path_to_slot.get(alt)
            if alt_found:
                var s = alt_found.value()
                if s >= 0 and s < len(self.occupied) and self.occupied[s] and self.rel_paths[s] == alt:
                    return s
        return -1

    def find_slot_by_uuid(self, uuid: AssetUuid) -> Int:
        if uuid.hi == 0 and uuid.lo == 0:
            return -1
        var found = self.uuid_to_slot.get(Self._uuid_key(uuid))
        if found:
            var s = found.value()
            if s >= 0 and s < len(self.occupied) and self.occupied[s] and self.uuids[s] == uuid:
                return s
        return -1

    def allocate_queued(
        mut self,
        uuid: AssetUuid,
        rel_path: String,
        tick: UInt64,
    ) -> Handle[Self.T]:
        """Allocates a generational slot in queued (`None`) state prior to payload decoding."""
        if len(self.free_slots) > 0:
            var slot = Int(self.free_slots.pop())
            var gen = self.generations[slot]
            self.payloads[slot] = None
            self.occupied[slot] = True
            self.states[slot] = ASSET_STATE_LOADING
            self.ref_counts[slot] = 1
            self.reload_epochs[slot] = 0
            self.last_used_tick[slot] = tick
            self.uuids[slot] = uuid
            self.rel_paths[slot] = rel_path
            self.slot_cpu_bytes[slot] = 0
            self.slot_vram_bytes[slot] = 0
            if rel_path.byte_length() > 0:
                self.path_to_slot[rel_path] = slot
            if uuid.hi != 0 or uuid.lo != 0:
                self.uuid_to_slot[Self._uuid_key(uuid)] = slot
            self.live_count += 1
            return Handle[Self.T](UInt32(slot), gen)

        var slot = len(self.payloads)
        var gen = UInt32(1)
        self.payloads.append(Optional[Self.T](None))
        self.occupied.append(True)
        self.states.append(ASSET_STATE_LOADING)
        self.generations.append(gen)
        self.ref_counts.append(1)
        self.reload_epochs.append(0)
        self.last_used_tick.append(tick)
        self.uuids.append(uuid)
        self.rel_paths.append(rel_path)
        self.slot_cpu_bytes.append(0)
        self.slot_vram_bytes.append(0)
        if rel_path.byte_length() > 0:
            self.path_to_slot[rel_path] = slot
        if uuid.hi != 0 or uuid.lo != 0:
            self.uuid_to_slot[Self._uuid_key(uuid)] = slot
        self.live_count += 1
        return Handle[Self.T](UInt32(slot), gen)

    def set_loaded(
        mut self,
        handle: Handle[Self.T],
        var payload: Self.T,
        tick: UInt64,
        vram_bytes: Int = -1,
    ) -> Bool:
        """Populates an allocated slot with `Optional[T](payload^)` and updates CPU/VRAM live byte counters."""
        var s = self.valid_slot(handle)
        if s < 0:
            return False
        var prev_cpu = self.slot_cpu_bytes[s]
        var prev_vram = self.slot_vram_bytes[s]
        var next_cpu = max(0, payload.byte_footprint())
        var next_vram = prev_vram if vram_bytes < 0 else max(0, vram_bytes)
        self.payloads[s] = Optional[Self.T](payload^)
        self.states[s] = ASSET_STATE_READY
        self.slot_cpu_bytes[s] = next_cpu
        self.slot_vram_bytes[s] = next_vram
        self.reload_epochs[s] += 1
        self.last_used_tick[s] = tick
        self.cpu_live_bytes = max(0, self.cpu_live_bytes - prev_cpu + next_cpu)
        self.vram_live_bytes = max(0, self.vram_live_bytes - prev_vram + next_vram)
        self.live_bytes = self.cpu_live_bytes + self.vram_live_bytes
        return True

    def set_failed(mut self, handle: Handle[Self.T]) -> Bool:
        """Marks an allocated slot as `ASSET_STATE_FAILED` when async loading/decoding fails."""
        var s = self.valid_slot(handle)
        if s < 0:
            return False
        self.payloads[s] = None
        self.states[s] = ASSET_STATE_FAILED
        return True

    def asset_state(self, handle: Handle[Self.T]) -> Int:
        var s = self.valid_slot(handle)
        return self.states[s] if s >= 0 else ASSET_STATE_UNLOADED

    def insert(
        mut self,
        var payload: Self.T,
        uuid: AssetUuid,
        rel_path: String,
        tick: UInt64,
        vram_bytes: Int = -1,
    ) -> Handle[Self.T]:
        var h = self.allocate_queued(uuid, rel_path, tick)
        _ = self.set_loaded(h, payload^, tick, vram_bytes)
        return h

    @always_inline
    def valid_slot(self, handle: Handle[Self.T]) -> Int:
        if not handle.is_valid():
            return -1
        var s = Int(handle.slot())
        if s < 0 or s >= len(self.occupied) or not self.occupied[s]:
            return -1
        if self.generations[s] != handle.generation():
            return -1
        return s

    def is_alive(self, handle: Handle[Self.T]) -> Bool:
        return self.valid_slot(handle) >= 0

    def is_loaded(self, handle: Handle[Self.T]) -> Bool:
        var s = self.valid_slot(handle)
        return s >= 0 and Bool(self.payloads[s])

    def get_ptr(self, handle: Handle[Self.T]) -> Optional[Pointer[Self.T, ImmutAnyOrigin]]:
        var s = self.valid_slot(handle)
        if s < 0 or not self.payloads[s]:
            return None
        return Pointer[Self.T, ImmutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.payloads[s].unsafe_value()))
        )

    def get_ptr_mut(mut self, handle: Handle[Self.T], tick: UInt64 = 0) -> Optional[Pointer[Self.T, MutAnyOrigin]]:
        var s = self.valid_slot(handle)
        if s < 0 or not self.payloads[s]:
            return None
        if tick > 0:
            self.last_used_tick[s] = tick
        return Pointer[Self.T, MutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.payloads[s].unsafe_value()))
        )

    def borrow(self, handle: Handle[Self.T]) raises -> Pointer[Self.T, ImmutAnyOrigin]:
        var ptr = self.get_ptr(handle)
        if not ptr:
            raise Error("AssetPayload handle is invalid, stale, or unloaded")
        return ptr.value()

    def touch_and_copy(mut self, handle: Handle[Self.T], tick: UInt64) -> Optional[Self.T]:
        var s = self.valid_slot(handle)
        if s < 0 or not self.payloads[s]:
            return None
        self.last_used_tick[s] = tick
        return Optional[Self.T](self.payloads[s].unsafe_value().copy())

    def retain(mut self, handle: Handle[Self.T]) -> Bool:
        var s = self.valid_slot(handle)
        if s < 0:
            return False
        self.ref_counts[s] += 1
        return True

    def release(mut self, handle: Handle[Self.T]) -> Bool:
        var s = self.valid_slot(handle)
        if s < 0:
            return False
        if self.ref_counts[s] > 0:
            self.ref_counts[s] -= 1
        return True

    def ref_count(self, handle: Handle[Self.T]) -> Int:
        var s = self.valid_slot(handle)
        return self.ref_counts[s] if s >= 0 else -1

    def reload_epoch(self, handle: Handle[Self.T]) -> UInt64:
        var s = self.valid_slot(handle)
        return self.reload_epochs[s] if s >= 0 else 0

    def replace_in_place(
        mut self,
        handle: Handle[Self.T],
        var new_payload: Self.T,
        tick: UInt64,
        vram_bytes: Int = -1,
    ) -> Bool:
        return self.set_loaded(handle, new_payload^, tick, vram_bytes)

    def unload(mut self, handle: Handle[Self.T]) -> Bool:
        var s = self.valid_slot(handle)
        if s < 0:
            return False
        self._evict_slot_index(s)
        return True

    def remove(mut self, handle: Handle[Self.T]) -> Bool:
        return self.unload(handle)

    def _evict_slot_index(mut self, s: Int):
        if self.evict_cb and self.evict_ctx != 0:
            self.evict_cb.value()(self.evict_ctx, s)
        var cpu_b = self.slot_cpu_bytes[s]
        var vram_b = self.slot_vram_bytes[s]
        var old_path = self.rel_paths[s]
        var old_uuid = self.uuids[s]
        if old_path.byte_length() > 0:
            var p_hit = self.path_to_slot.get(old_path)
            if p_hit and p_hit.value() == s:
                try:
                    _ = self.path_to_slot.pop(old_path)
                except:
                    pass
        if old_uuid.hi != 0 or old_uuid.lo != 0:
            var uk = Self._uuid_key(old_uuid)
            var u_hit = self.uuid_to_slot.get(uk)
            if u_hit and u_hit.value() == s:
                try:
                    _ = self.uuid_to_slot.pop(uk)
                except:
                    pass
        # Assigning None runs `T.__deinit__` immediately, freeing all underlying payload buffers!
        self.payloads[s] = None
        self.slot_cpu_bytes[s] = 0
        self.slot_vram_bytes[s] = 0
        self.occupied[s] = False
        self.states[s] = ASSET_STATE_UNLOADED
        self.ref_counts[s] = 0
        var next_gen = (self.generations[s] + 1) & 0xFFFFFF
        if next_gen == 0:
            next_gen = 1
        self.generations[s] = next_gen
        self.uuids[s] = AssetUuid()
        self.rel_paths[s] = String()
        self.free_slots.append(UInt32(s))
        self.live_count = max(0, self.live_count - 1)
        self.cpu_live_bytes = max(0, self.cpu_live_bytes - cpu_b)
        self.vram_live_bytes = max(0, self.vram_live_bytes - vram_b)
        self.live_bytes = self.cpu_live_bytes + self.vram_live_bytes

    def oldest_unreferenced(self) -> Tuple[Int, UInt64]:
        """Returns `(slot_idx, last_used_tick)` of the oldest occupied unreferenced slot, or `(-1, UINT64_MAX)`."""
        var oldest_s = -1
        var oldest_tick = UInt64(0xFFFFFFFFFFFFFFFF)
        for s in range(len(self.occupied)):
            if self.occupied[s] and self.ref_counts[s] <= 0:
                if self.last_used_tick[s] < oldest_tick:
                    oldest_tick = self.last_used_tick[s]
                    oldest_s = s
        return (oldest_s, oldest_tick)

    def evict_slot(mut self, s: Int) -> Int:
        if s < 0 or s >= len(self.occupied) or not self.occupied[s]:
            return 0
        var freed = self.slot_cpu_bytes[s] + self.slot_vram_bytes[s]
        self._evict_slot_index(s)
        return freed

    def evict_lru_unreferenced(mut self, target_max_bytes: Int) -> List[AssetUuid]:
        """Evicts `ref_count == 0` slots in LRU (`oldest last_used_tick`) order until `live_bytes <= target_max_bytes`."""
        var evicted = List[AssetUuid]()
        while self.live_bytes > target_max_bytes:
            var cand = self.oldest_unreferenced()
            if cand[0] < 0:
                break
            evicted.append(self.uuids[cand[0]])
            self._evict_slot_index(cand[0])
        return evicted^


# ============================================================================
# 3. `JobPool`-Backed Async Asset Load Jobs
# ============================================================================

struct _PendingMeshLoad(Movable):
    var handle: Handle[CookedMeshAsset]
    var rel_path: String
    var full_path: String
    var cache_dir: String
    var is_cooked_slab: Bool
    var slab_bytes: List[UInt8]
    var collider_bytes: List[UInt8]
    var material_bytes: List[UInt8]
    var embedded_tex_bytes: List[List[UInt8]]
    var has_source: Bool
    var ok: Bool
    var used_ddc: Bool
    var was_ddc_hit: Bool
    var asset: CookedMeshAsset

    def __init__(out self, handle: Handle[CookedMeshAsset], rel_path: String, cache_dir: String = ""):
        self.handle = handle
        self.rel_path = rel_path
        self.full_path = String()
        self.cache_dir = cache_dir
        self.is_cooked_slab = False
        self.slab_bytes = List[UInt8]()
        self.collider_bytes = List[UInt8]()
        self.material_bytes = List[UInt8]()
        self.embedded_tex_bytes = List[List[UInt8]]()
        self.has_source = False
        self.ok = False
        self.used_ddc = False
        self.was_ddc_hit = False
        self.asset = CookedMeshAsset()


def _async_box_alloc[T: Movable & Deinitable](var val: T) -> Int:
    var bsz = max(64, (max(1, size_of[T]()) + 63) & ~63)
    var ptr = external_call["aligned_alloc", Int](64, bsz)
    if ptr == 0:
        _ = val^
        return 0
    var p = Pointer[T, MutAnyOrigin](unsafe_from_address=ptr)
    __get_address_as_uninit_lvalue(p._mlir_value) = val^
    return ptr


def _async_box_take[T: Movable & Deinitable](ptr: Int) -> T:
    var p = Pointer[T, MutAnyOrigin](unsafe_from_address=ptr)
    var val = __get_address_as_owned_value(p._mlir_value)
    external_call["free", NoneType](ptr)
    return val^


@fieldwise_init
struct _AsyncJobSlot(Copyable, ImplicitlyCopyable, Movable):
    var box_addr: Int
    var job_handle: Int
    var pool_addr: Int
    var inline_done: Bool


def _decode_embedded_texture_payload(
    payload: List[UInt8], allow_auto_pool: Bool = True
) -> Tuple[Bool, CookedTextureAsset]:
    """Decodes a cooked `SUB_ID_EMBEDDED_TEX_BASE + i` texture tail slab (with legacy raw PNG/JPEG fallback)."""
    var dec = decode_texture_tail_slab(payload)
    if dec[0]:
        var hdr = dec[1].copy()
        var tex = CookedTextureAsset()
        tex.width = Int(hdr.width)
        tex.height = Int(hdr.height)
        tex.mip_count = Int(hdr.mip_count)
        tex.tail_first_mip = Int(hdr.tail_first_mip)
        tex.resident_min_mip = Int(hdr.tail_first_mip)
        tex.tex_format = hdr.tex_format
        tex.mip_sizes = hdr.mip_sizes.copy()
        tex.mips = dec[2].copy()
        return (True, tex^)
    # Legacy raw PNG/JPEG embedded texture fallback: transcode on the fly (never spawn nested JobPool on workers, #068)
    var tmeta = AssetMeta()
    tmeta.asset_kind = ASSET_KIND_TEXTURE
    tmeta.generate_mips = True
    tmeta.tail_first_mip = 0
    var cooked = cook_png_texture_bundle(payload, tmeta, "embedded.png", allow_auto_pool=allow_auto_pool)
    if cooked.valid and len(cooked.chunks) > 0:
        var dec2 = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
        if dec2[0]:
            var hdr = dec2[1].copy()
            var tex = CookedTextureAsset()
            tex.width = Int(hdr.width)
            tex.height = Int(hdr.height)
            tex.mip_count = Int(hdr.mip_count)
            tex.tail_first_mip = Int(hdr.tail_first_mip)
            tex.resident_min_mip = Int(hdr.tail_first_mip)
            tex.tex_format = hdr.tex_format
            tex.mip_sizes = hdr.mip_sizes.copy()
            tex.mips = dec2[2].copy()
            return (True, tex^)
    return (False, CookedTextureAsset())


def _apply_mesh_bundle_subchunks(
    mut asset: CookedMeshAsset, b: CookedAssetBundle, allow_auto_pool: Bool = True
):
    """Decodes BVH8 collider, cooked `SUB_ID_FLMAT_MATERIALS` (`23`), and cooked
    `SUB_ID_EMBEDDED_TEX_BASE` (`32+`) sub-chunks from `b` onto `asset` (#071)."""
    for ci in range(1, len(b.chunks)):
        var sid = b.chunks[ci].sub_id
        if sid == SUB_ID_BVH8_COLLIDER:
            var cdec = decode_bvh8_collider_slab(b.chunks[ci].raw_payload)
            asset.has_collider = cdec[0]
            asset.collider = cdec[1].copy()
        elif sid == SUB_ID_FLMAT_MATERIALS:
            asset.materials = decode_flmat_materials_chunk(b.chunks[ci].raw_payload)
        elif sid >= SUB_ID_EMBEDDED_TEX_BASE and sid < SUB_ID_EMBEDDED_TEX_BASE + UInt16(32):
            var tdec = _decode_embedded_texture_payload(
                b.chunks[ci].raw_payload, allow_auto_pool=allow_auto_pool
            )
            if tdec[0]:
                asset.embedded_textures.append(tdec[1].copy())


def _mesh_async_job_worker(box_addr: Int, _chunk: Int):
    ref job = Pointer[_PendingMeshLoad, MutAnyOrigin](unsafe_from_address=box_addr)[unsafe_offset=0]
    if not job.has_source:
        job.ok = False
        return
    if job.is_cooked_slab:
        var dec = decode_cooked_mesh_slab_into(job.slab_bytes, job.asset.geom)
        if not dec[0]:
            job.ok = False
            return
        if len(job.collider_bytes) > 0:
            var cdec = decode_bvh8_collider_slab(job.collider_bytes)
            if cdec[0]:
                job.asset.has_collider = True
                job.asset.collider = cdec[1].copy()
        if len(job.material_bytes) > 0:
            job.asset.materials = decode_flmat_materials_chunk(job.material_bytes)
        for eti in range(len(job.embedded_tex_bytes)):
            var tdec = _decode_embedded_texture_payload(job.embedded_tex_bytes[eti], allow_auto_pool=False)
            if tdec[0]:
                job.asset.embedded_textures.append(tdec[1].copy())
        job.ok = True
        return
    var raw = read_bytes(job.full_path)
    if len(raw) == 0:
        job.ok = False
        return
    var meta = load_or_init_flmeta(job.full_path, job.rel_path, ASSET_KIND_MESH, persist_if_missing=False)
    var ddc = lookup_or_cook_ddc(raw, meta, job.rel_path, job.full_path, job.cache_dir, allow_auto_pool=False)
    job.used_ddc = True
    job.was_ddc_hit = ddc[1]
    ref b = ddc[0]
    if not b.valid or len(b.chunks) == 0:
        job.ok = False
        return
    var dec = decode_cooked_mesh_slab_into(b.chunks[0].raw_payload, job.asset.geom)
    if not dec[0]:
        job.ok = False
        return
    _apply_mesh_bundle_subchunks(job.asset, b, allow_auto_pool=False)
    job.ok = True


struct _PendingTextureLoad(Movable):
    var handle: Handle[CookedTextureAsset]
    var rel_path: String
    var full_path: String
    var cache_dir: String
    var is_cooked_tail: Bool
    var progressive: Bool
    var tail_bytes: List[UInt8]
    var has_source: Bool
    var ok: Bool
    var used_ddc: Bool
    var was_ddc_hit: Bool
    var asset: CookedTextureAsset

    def __init__(out self, handle: Handle[CookedTextureAsset], rel_path: String, progressive: Bool, cache_dir: String = ""):
        self.handle = handle
        self.rel_path = rel_path
        self.full_path = String()
        self.cache_dir = cache_dir
        self.is_cooked_tail = False
        self.progressive = progressive
        self.tail_bytes = List[UInt8]()
        self.has_source = False
        self.ok = False
        self.used_ddc = False
        self.was_ddc_hit = False
        self.asset = CookedTextureAsset()


def _tex_async_job_worker(box_addr: Int, _chunk: Int):
    ref job = Pointer[_PendingTextureLoad, MutAnyOrigin](unsafe_from_address=box_addr)[unsafe_offset=0]
    if not job.has_source:
        job.ok = False
        return
    if job.is_cooked_tail:
        var dec = decode_texture_tail_slab(job.tail_bytes)
        if not dec[0]:
            job.ok = False
            return
        var hdr = dec[1].copy()
        job.asset.width = Int(hdr.width)
        job.asset.height = Int(hdr.height)
        job.asset.mip_count = Int(hdr.mip_count)
        job.asset.tail_first_mip = Int(hdr.tail_first_mip)
        job.asset.resident_min_mip = Int(hdr.tail_first_mip)
        job.asset.tex_format = hdr.tex_format
        job.asset.mip_sizes = hdr.mip_sizes.copy()
        job.asset.mips = dec[2].copy()
        job.ok = True
        return
    var raw = read_bytes(job.full_path)
    if len(raw) == 0:
        job.ok = False
        return
    var meta = load_or_init_flmeta(job.full_path, job.rel_path, ASSET_KIND_TEXTURE, persist_if_missing=False)
    var ddc = lookup_or_cook_ddc(raw, meta, job.rel_path, job.full_path, job.cache_dir, allow_auto_pool=False)
    job.used_ddc = True
    job.was_ddc_hit = ddc[1]
    ref cooked = ddc[0]
    if not cooked.valid or len(cooked.chunks) == 0:
        job.ok = False
        return
    var dec = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
    if not dec[0]:
        job.ok = False
        return
    var hdr = dec[1].copy()
    job.asset.width = Int(hdr.width)
    job.asset.height = Int(hdr.height)
    job.asset.mip_count = Int(hdr.mip_count)
    job.asset.tail_first_mip = Int(hdr.tail_first_mip)
    job.asset.resident_min_mip = 0
    job.asset.tex_format = hdr.tex_format
    job.asset.mip_sizes = hdr.mip_sizes.copy()
    job.asset.mips = dec[2].copy()
    for ci in range(1, len(cooked.chunks)):
        var sub_m = Int(cooked.chunks[ci].sub_id) - 1
        if sub_m >= 0 and sub_m < len(job.asset.mips):
            job.asset.mips[sub_m] = cooked.chunks[ci].raw_payload.copy()
    job.ok = True


comptime _HOT_RELOAD_RAW: Int = 0
comptime _HOT_RELOAD_TEXTURE: Int = 1
comptime _HOT_RELOAD_MESH: Int = 2
comptime _HOT_RELOAD_HDR: Int = 3
comptime _HOT_RELOAD_FONT: Int = 4
comptime _HOT_RELOAD_AUDIO: Int = 5
comptime _HOT_RELOAD_FLMETA: Int = 6


struct _PendingHotReload(Movable):
    var kind: Int
    var rel_path: String
    var tex_rel: String
    var full_path: String
    var cache_dir: String
    var slot_idx: Int
    var slot_gen: UInt32
    var role: Int
    var has_flmeta: Bool
    var ok: Bool
    var used_ddc: Bool
    var was_ddc_hit: Bool
    var raw_bytes: List[UInt8]
    var tex_asset: CookedTextureAsset
    var mesh_asset: CookedMeshAsset
    var hdr_asset: CookedHdrAsset
    var font_asset: CookedFontAsset
    var audio_asset: CookedAudioAsset

    def __init__(
        out self,
        kind: Int,
        rel_path: String,
        tex_rel: String,
        full_path: String,
        cache_dir: String,
        slot_idx: Int,
        slot_gen: UInt32,
        role: Int = 0,
        has_flmeta: Bool = False,
    ):
        self.kind = kind
        self.rel_path = rel_path
        self.tex_rel = tex_rel
        self.full_path = full_path
        self.cache_dir = cache_dir
        self.slot_idx = slot_idx
        self.slot_gen = slot_gen
        self.role = role
        self.has_flmeta = has_flmeta
        self.ok = False
        self.used_ddc = False
        self.was_ddc_hit = False
        self.raw_bytes = List[UInt8]()
        self.tex_asset = CookedTextureAsset()
        self.mesh_asset = CookedMeshAsset()
        self.hdr_asset = CookedHdrAsset()
        self.font_asset = CookedFontAsset()
        self.audio_asset = CookedAudioAsset()


def _hot_reload_async_job_worker(box_addr: Int, _chunk: Int):
    """Off-thread `JobPool` worker for asset hot-reload I/O, DDC cooking, and slab decoding."""
    ref job = Pointer[_PendingHotReload, MutAnyOrigin](unsafe_from_address=box_addr)[unsafe_offset=0]
    var raw = read_bytes(job.full_path)
    if len(raw) == 0:
        if job.kind == _HOT_RELOAD_RAW:
            job.raw_bytes = raw^
            job.ok = True
        else:
            job.ok = False
        return

    if job.kind == _HOT_RELOAD_FLMETA or job.kind == _HOT_RELOAD_RAW:
        job.raw_bytes = raw^
        job.ok = True
        return

    if job.kind == _HOT_RELOAD_TEXTURE:
        var meta = load_or_init_flmeta(job.full_path, job.tex_rel, ASSET_KIND_TEXTURE, persist_if_missing=False)
        if not job.has_flmeta and (job.role == 1 or job.role == 2):
            meta.srgb = False
        var ddc_t = lookup_or_cook_ddc(
            raw,
            meta,
            job.tex_rel,
            job.full_path,
            job.cache_dir,
            force_normal=(not job.has_flmeta and job.role == 1),
            allow_auto_pool=False,
        )
        job.used_ddc = True
        job.was_ddc_hit = ddc_t[1]
        ref cooked = ddc_t[0]
        if not cooked.valid or len(cooked.chunks) == 0:
            job.ok = False
            return
        var dec = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
        if not dec[0]:
            job.ok = False
            return
        var hdr = dec[1].copy()
        job.tex_asset.width = Int(hdr.width)
        job.tex_asset.height = Int(hdr.height)
        job.tex_asset.mip_count = Int(hdr.mip_count)
        job.tex_asset.tail_first_mip = Int(hdr.tail_first_mip)
        job.tex_asset.resident_min_mip = 0
        job.tex_asset.tex_format = hdr.tex_format
        job.tex_asset.mip_sizes = hdr.mip_sizes.copy()
        job.tex_asset.mips = dec[2].copy()
        for ci in range(1, len(cooked.chunks)):
            var sm = Int(cooked.chunks[ci].sub_id) - 1
            if sm >= 0 and sm < len(job.tex_asset.mips):
                job.tex_asset.mips[sm] = cooked.chunks[ci].raw_payload.copy()
        job.ok = True
        return

    if job.kind == _HOT_RELOAD_MESH:
        var mesh_rel = job.tex_rel if job.tex_rel.byte_length() > 0 else job.rel_path
        var meta = load_or_init_flmeta(job.full_path, mesh_rel, ASSET_KIND_MESH, persist_if_missing=False)
        var ddc_m = lookup_or_cook_ddc(raw, meta, mesh_rel, job.full_path, job.cache_dir, allow_auto_pool=False)
        job.used_ddc = True
        job.was_ddc_hit = ddc_m[1]
        ref b = ddc_m[0]
        if not b.valid or len(b.chunks) == 0:
            job.ok = False
            return
        var dec = decode_cooked_mesh_slab_into(b.chunks[0].raw_payload, job.mesh_asset.geom)
        if not dec[0]:
            job.ok = False
            return
        _apply_mesh_bundle_subchunks(job.mesh_asset, b, allow_auto_pool=False)
        job.ok = True
        return

    if job.kind == _HOT_RELOAD_HDR:
        var meta = load_or_init_flmeta(job.full_path, job.rel_path, ASSET_KIND_HDR, persist_if_missing=False)
        var ddc_h = lookup_or_cook_ddc(raw, meta, job.rel_path, job.full_path, job.cache_dir, allow_auto_pool=False)
        job.used_ddc = True
        job.was_ddc_hit = ddc_h[1]
        ref cooked = ddc_h[0]
        if not cooked.valid or len(cooked.chunks) == 0:
            job.ok = False
            return
        var dec = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
        if not dec[0]:
            job.ok = False
            return
        var hdr = dec[1].copy()
        job.hdr_asset.width = Int(hdr.width)
        job.hdr_asset.height = Int(hdr.height)
        job.hdr_asset.mip_count = Int(hdr.mip_count)
        job.hdr_asset.tail_first_mip = Int(hdr.tail_first_mip)
        job.hdr_asset.resident_min_mip = 0
        job.hdr_asset.mip_sizes = hdr.mip_sizes.copy()
        job.hdr_asset.mips = dec[2].copy()
        for ci in range(1, len(cooked.chunks)):
            var sm = Int(cooked.chunks[ci].sub_id) - 1
            if sm >= 0 and sm < len(job.hdr_asset.mips):
                job.hdr_asset.mips[sm] = cooked.chunks[ci].raw_payload.copy()
        job.ok = True
        return

    if job.kind == _HOT_RELOAD_FONT:
        var loaded_ok = job.font_asset.font.load_bytes(raw)
        if loaded_ok:
            job.font_asset.dsf_data = raw.copy()
        else:
            var meta = load_or_init_flmeta(job.full_path, job.rel_path, ASSET_KIND_FONT, persist_if_missing=False)
            var ddc_f = lookup_or_cook_ddc(raw, meta, job.rel_path, job.full_path, job.cache_dir, allow_auto_pool=False)
            job.used_ddc = True
            job.was_ddc_hit = ddc_f[1]
            ref cooked = ddc_f[0]
            if cooked.valid and len(cooked.chunks) > 0:
                job.font_asset.dsf_data = cooked.chunks[0].raw_payload.copy()
                loaded_ok = (
                    job.font_asset.font.load_bytes(job.font_asset.dsf_data)
                    and job.font_asset.font.attach_source_bytes(raw.copy())
                )
        job.ok = loaded_ok
        return

    if job.kind == _HOT_RELOAD_AUDIO:
        job.ok = AssetServer._decode_audio_bytes_into(raw, job.audio_asset)
        return

    job.ok = False


# ============================================================================
# 4. Async `AssetServer`
# ============================================================================

def _asset_server_evict_texture_slot(ctx: Int, slot: Int) -> None:
    if ctx == 0:
        return
    ref srv = Pointer[AssetServer, MutAnyOrigin](unsafe_from_address=ctx)[unsafe_offset=0]
    if srv.renderer_ptr != 0 and slot >= 0 and slot < len(srv.streamer.slot_bindless_idx):
        var b_idx = srv.streamer.slot_bindless_idx[slot]
        if b_idx >= 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=srv.renderer_ptr)[unsafe_offset=0]
            if ren.vk.device != 0:
                ren.evict_bindless_texture_slot(b_idx)
            srv.streamer.slot_bindless_idx[slot] = -1
    _ = srv.streamer.evict_slot_gpu(slot)
    srv._purge_queued_uploads_for_slot(slot, is_mesh_lod=False)
    srv._purge_pending_vram_releases_for_slot(slot)


def _asset_server_evict_mesh_slot(ctx: Int, slot: Int) -> None:
    if ctx == 0:
        return
    ref srv = Pointer[AssetServer, MutAnyOrigin](unsafe_from_address=ctx)[unsafe_offset=0]
    srv._purge_queued_uploads_for_slot(slot, is_mesh_lod=True)


@always_inline
def _tex_format_to_vk(tex_format: UInt8) -> UInt32:
    if tex_format == TEX_FMT_BC7_UNORM:
        return FORMAT_BC7_UNORM
    if tex_format == TEX_FMT_BC5_UNORM:
        return FORMAT_BC5_UNORM
    if tex_format == TEX_FMT_BC6H_UFLOAT:
        return FORMAT_BC6H_UFLOAT
    return FORMAT_BC7_SRGB


def _infer_queued_bc7_dims(byte_size: Int, mip_level: Int) -> Tuple[Int, Int, Int]:
    var eff_bytes = max(16, byte_size)
    var blocks = max(1, (eff_bytes + 15) // 16)
    var bw = 1
    while (bw * 2) * (bw * 2) <= blocks:
        bw *= 2
    var bh = max(1, (blocks + bw - 1) // bw)
    var mip_w = max(4, bw * 4)
    var mip_h = max(4, bh * 4)
    var shift = max(0, min(12, mip_level))
    return (max(4, mip_w << shift), max(4, mip_h << shift), max(1, shift + 1))


def _server_is_dir(path: String) -> Bool:
    if path.byte_length() == 0 or is_symlink(path):
        return False
    var ds = os_opendir(path)
    var ok = ds.is_open()
    ds.close()
    return ok


struct AssetServer(Resource, Movable):
    """Unified Flint v5 Asset Server managing persistent `.flpk` v3 mounts, generational handles,
    progressive byte-budgeted mip streaming, LRU eviction, and live recursive `inotify` hot-reload."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.assets.AssetServer")
    var mounts: List[FlpkV3MappedArchive]
    var loose_root: String
    var loose_uuid_to_rel: Dict[String, String]
    var watcher: AssetWatcher
    var streamer: AaaResidencyStreamer
    var renderer_ptr: Int
    var renderer_generation: Int
    var stream_budget_bytes_per_tick: Int
    var lru_max_bytes: Int
    var current_tick: UInt64
    var hot_reloads_applied: Int

    var meshes: TypedAssetStorage[CookedMeshAsset]
    var textures: TypedAssetStorage[CookedTextureAsset]
    var hdrs: TypedAssetStorage[CookedHdrAsset]
    var fonts: TypedAssetStorage[CookedFontAsset]
    var audios: TypedAssetStorage[CookedAudioAsset]
    var raws: TypedAssetStorage[RawBytesAsset]

    var pending_mesh_loads: List[_AsyncJobSlot]
    var pending_texture_loads: List[_AsyncJobSlot]
    var pending_hot_reloads: List[_AsyncJobSlot]
    var pending_vram_mip_releases: List[PendingVramMipRelease]
    var queued_upload_gens: List[_QueuedUploadGen]
    var async_pool_addr: Int
    var texture_roles: Dict[String, Int]
    var cook_cache_dir: String
    var dep_graph: AssetDepGraph
    var ddc_hits: Int
    var ddc_misses: Int
    var poll_fallback_scans: Int
    var dep_graph_saves: Int

    def __init__(
        out self,
        stream_budget_bytes_per_tick: Int = 256 * 1024,
        lru_max_bytes: Int = 512 * 1024 * 1024,
        enable_watcher: Bool = True,
        cook_cache_dir: String = DEFAULT_COOK_CACHE_DIR,
    ):
        self.mounts = List[FlpkV3MappedArchive]()
        self.loose_root = String()
        self.loose_uuid_to_rel = Dict[String, String]()
        self.watcher = AssetWatcher(enabled=enable_watcher)
        self.streamer = AaaResidencyStreamer(max_textures=1024, initial_tail_mip=4)
        self.renderer_generation = -1
        self.renderer_ptr = 0
        self.stream_budget_bytes_per_tick = max(256, stream_budget_bytes_per_tick)
        self.lru_max_bytes = max(65536, lru_max_bytes)
        self.current_tick = 1
        self.hot_reloads_applied = 0

        self.meshes = TypedAssetStorage[CookedMeshAsset]()
        self.textures = TypedAssetStorage[CookedTextureAsset]()
        self.hdrs = TypedAssetStorage[CookedHdrAsset]()
        self.fonts = TypedAssetStorage[CookedFontAsset]()
        self.audios = TypedAssetStorage[CookedAudioAsset]()
        self.raws = TypedAssetStorage[RawBytesAsset]()

        self.pending_mesh_loads = List[_AsyncJobSlot]()
        self.pending_texture_loads = List[_AsyncJobSlot]()
        self.pending_hot_reloads = List[_AsyncJobSlot]()
        self.pending_vram_mip_releases = List[PendingVramMipRelease]()
        self.queued_upload_gens = List[_QueuedUploadGen]()
        self.async_pool_addr = 0
        self.texture_roles = Dict[String, Int]()
        self.cook_cache_dir = cook_cache_dir
        self.dep_graph = (
            AssetDepGraph.load_bin(cook_cache_dir + "/" + DEFAULT_DEP_GRAPH_FILE)
            if cook_cache_dir.byte_length() > 0
            else AssetDepGraph()
        )
        self.ddc_hits = 0
        self.ddc_misses = 0
        self.poll_fallback_scans = 0
        self.dep_graph_saves = 0

    def __init__(out self, *, deinit move: Self):
        self.mounts = move.mounts^
        self.loose_root = move.loose_root^
        self.loose_uuid_to_rel = move.loose_uuid_to_rel^
        self.watcher = move.watcher^
        self.streamer = move.streamer^
        self.renderer_ptr = move.renderer_ptr
        self.renderer_generation = move.renderer_generation
        self.stream_budget_bytes_per_tick = move.stream_budget_bytes_per_tick
        self.lru_max_bytes = move.lru_max_bytes
        self.current_tick = move.current_tick
        self.hot_reloads_applied = move.hot_reloads_applied
        self.meshes = move.meshes^
        self.textures = move.textures^
        self.hdrs = move.hdrs^
        self.fonts = move.fonts^
        self.audios = move.audios^
        self.raws = move.raws^
        self.pending_mesh_loads = move.pending_mesh_loads^
        self.pending_texture_loads = move.pending_texture_loads^
        self.pending_hot_reloads = move.pending_hot_reloads^
        self.pending_vram_mip_releases = move.pending_vram_mip_releases^
        self.queued_upload_gens = move.queued_upload_gens^
        self.async_pool_addr = move.async_pool_addr
        self.texture_roles = move.texture_roles^
        self.cook_cache_dir = move.cook_cache_dir^
        self.dep_graph = move.dep_graph^
        self.ddc_hits = move.ddc_hits
        self.ddc_misses = move.ddc_misses
        self.poll_fallback_scans = move.poll_fallback_scans
        self.dep_graph_saves = move.dep_graph_saves
        if self.textures.evict_cb:
            self.textures.evict_ctx = Int(Pointer(to=self))
        if self.meshes.evict_cb:
            self.meshes.evict_ctx = Int(Pointer(to=self))

    def set_cook_cache_dir(mut self, cache_dir: String):
        """Sets the shared `.flcook` DDC directory and loads any persisted `dep_graph.bin`."""
        self.cook_cache_dir = cache_dir
        if cache_dir.byte_length() > 0:
            self.dep_graph = AssetDepGraph.load_bin(cache_dir + "/" + DEFAULT_DEP_GRAPH_FILE)

    def __deinit__(deinit self):
        self.close()

    def attach_job_pool(mut self, mut pool: JobPool):
        """Binds a `JobPool` so `load_*_async(rel_path)` submits non-blocking jobs immediately."""
        self.async_pool_addr = Int(Pointer(to=pool))

    def detach_job_pool(mut self):
        self.async_pool_addr = 0

    def _drain_pending_async_boxes(mut self):
        for i in range(len(self.pending_mesh_loads)):
            var slot = self.pending_mesh_loads[i]
            if slot.job_handle != NO_JOB and slot.pool_addr != 0:
                Pointer[JobPool, MutAnyOrigin](unsafe_from_address=slot.pool_addr)[unsafe_offset=0].wait(
                    slot.job_handle
                )
            if slot.box_addr != 0:
                _ = _async_box_take[_PendingMeshLoad](slot.box_addr)
        self.pending_mesh_loads.clear()
        for i in range(len(self.pending_texture_loads)):
            var slot = self.pending_texture_loads[i]
            if slot.job_handle != NO_JOB and slot.pool_addr != 0:
                Pointer[JobPool, MutAnyOrigin](unsafe_from_address=slot.pool_addr)[unsafe_offset=0].wait(
                    slot.job_handle
                )
            if slot.box_addr != 0:
                _ = _async_box_take[_PendingTextureLoad](slot.box_addr)
        self.pending_texture_loads.clear()
        for i in range(len(self.pending_hot_reloads)):
            var slot = self.pending_hot_reloads[i]
            if slot.job_handle != NO_JOB and slot.pool_addr != 0:
                Pointer[JobPool, MutAnyOrigin](unsafe_from_address=slot.pool_addr)[unsafe_offset=0].wait(
                    slot.job_handle
                )
            if slot.box_addr != 0:
                _ = _async_box_take[_PendingHotReload](slot.box_addr)
        self.pending_hot_reloads.clear()

    def _ensure_evict_hooks(mut self):
        var me = Int(Pointer(to=self))
        self.textures.set_evict_hook(me, _asset_server_evict_texture_slot)
        self.meshes.set_evict_hook(me, _asset_server_evict_mesh_slot)

    def _record_upload_gen(mut self, target_id: Int, sub_level: Int, is_mesh_lod: Bool, gen: UInt32):
        for i in range(len(self.queued_upload_gens)):
            ref g = self.queued_upload_gens[i]
            if g.target_id == target_id and g.sub_level == sub_level and g.is_mesh_lod == is_mesh_lod:
                g.generation = gen
                return
        self.queued_upload_gens.append(_QueuedUploadGen(target_id, sub_level, is_mesh_lod, gen))

    def _take_upload_gen(mut self, target_id: Int, sub_level: Int, is_mesh_lod: Bool) -> Tuple[Bool, UInt32]:
        for i in range(len(self.queued_upload_gens)):
            var g = self.queued_upload_gens[i]
            if g.target_id == target_id and g.sub_level == sub_level and g.is_mesh_lod == is_mesh_lod:
                _ = self.queued_upload_gens.pop(i)
                return (True, g.generation)
        return (False, UInt32(0))

    def _purge_queued_uploads_for_slot(mut self, slot: Int, is_mesh_lod: Bool):
        var qi = 0
        while qi < len(self.streamer.upload_queue):
            ref u = self.streamer.upload_queue[qi]
            if u.target_id == slot and u.is_mesh_lod == is_mesh_lod:
                _ = self.streamer.upload_queue.pop(qi)
            else:
                qi += 1
        var gi = 0
        while gi < len(self.queued_upload_gens):
            ref g = self.queued_upload_gens[gi]
            if g.target_id == slot and g.is_mesh_lod == is_mesh_lod:
                _ = self.queued_upload_gens.pop(gi)
            else:
                gi += 1

    def _purge_pending_vram_releases_for_slot(mut self, slot: Int):
        var ri = 0
        while ri < len(self.pending_vram_mip_releases):
            if self.pending_vram_mip_releases[ri].texture_slot == slot:
                _ = self.pending_vram_mip_releases.pop(ri)
            else:
                ri += 1

    def close(mut self):
        self._drain_pending_async_boxes()
        self.async_pool_addr = 0
        self.textures.clear_evict_hook()
        self.meshes.clear_evict_hook()
        self.queued_upload_gens.clear()
        self.pending_vram_mip_releases.clear()
        self.streamer.detach_vulkan()
        self.renderer_ptr = 0
        for i in range(len(self.mounts)):
            self.mounts[i].close()
        self.mounts.clear()

    def attach_vulkan_residency_bridge(mut self, mut vk: VulkanGpu):
        """Attaches a standalone `VulkanGpu` to `AaaResidencyStreamer` for real GPU mip uploads & VRAM tracking."""
        self.renderer_ptr = 0
        self.streamer.attach_vulkan(vk)
        self._ensure_evict_hooks()

    def attach_renderer_residency_bridge(mut self, mut ren: FlintAaaVulkanRenderer):
        """Attaches a live `FlintAaaVulkanRenderer` so streamed mips stage into bindless slots with `minLod` clamping."""
        if self.renderer_ptr != 0 and self.renderer_generation != ren.device_generation():
            # The renderer owns the old images. All bindless indices now belong to a new device.
            self.streamer.vram_live_bytes = 0
            for i in range(len(self.streamer.slot_bindless_idx)):
                self.streamer.slot_bindless_idx[i] = -1
                self.streamer.slot_vram_bytes[i] = 0
                self.streamer.slot_mip_mask[i] = 0
                self.streamer.slot_layouts_init[i] = False
            for i in range(len(self.textures.occupied)):
                if self.textures.occupied[i]:
                    _ = self.textures.set_slot_vram_bytes_at(i, 0)
            self.pending_vram_mip_releases.clear()
        self.renderer_generation = ren.device_generation()
        self.renderer_ptr = Int(Pointer(to=ren))
        self.streamer.attach_vulkan(ren.vk)
        self._ensure_evict_hooks()

    def upload_mip_to_gpu(
        mut self,
        handle: Handle[CookedTextureAsset],
        mip_level: Int = 0,
        byte_size: Int = 0,
    ) -> Bool:
        """Uploads `mip_level` of `handle` (loaded or queued) to GPU VRAM and updates `slot_vram_bytes`."""
        var s = self.textures.valid_slot(handle)
        if s < 0:
            return False
        if self.renderer_ptr == 0 and self.streamer.vk_ptr == 0:
            return False
        self.textures.set_evict_hook(Int(Pointer(to=self)), _asset_server_evict_texture_slot)

        var width: Int
        var height: Int
        var mip_count: Int
        var vk_fmt = FORMAT_BC7_SRGB
        var data_ptr = 0
        var data_bytes = max(16, byte_size)
        var eff_mip = max(0, mip_level)

        if self.textures.payloads[s]:
            ref tex = self.textures.payloads[s].unsafe_value()
            width = max(1, tex.width)
            height = max(1, tex.height)
            mip_count = max(1, min(16, tex.mip_count))
            eff_mip = max(0, min(mip_count - 1, mip_level))
            vk_fmt = _tex_format_to_vk(tex.tex_format)
            if eff_mip < len(tex.mips) and len(tex.mips[eff_mip]) > 0:
                data_ptr = Int(tex.mips[eff_mip].unsafe_ptr())
                data_bytes = len(tex.mips[eff_mip])
            elif eff_mip < 16 and tex.mip_sizes[eff_mip] > 0:
                data_bytes = Int(tex.mip_sizes[eff_mip])
        else:
            var dims = _infer_queued_bc7_dims(byte_size, eff_mip)
            width = dims[0]
            height = dims[1]
            mip_count = dims[2]

        if self.renderer_ptr != 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=self.renderer_ptr)[unsafe_offset=0]
            if ren.vk.device == 0:
                return False
            self.streamer._ensure_slot(s)
            var b_idx = self.streamer.slot_bindless_idx[s]
            var need_alloc = b_idx < 0 or b_idx >= len(ren.bindless_images) or ren.bindless_images[b_idx].image == 0
            if not need_alloc:
                if (
                    ren.bindless_images[b_idx].width != width
                    or ren.bindless_images[b_idx].height != height
                    or ren.bindless_images[b_idx].format != vk_fmt
                    or ren.bindless_images[b_idx].mip_levels != mip_count
                ):
                    ren.evict_bindless_texture_slot(b_idx)
                    self.streamer.slot_bindless_idx[s] = -1
                    need_alloc = True
            if need_alloc:
                b_idx = ren.allocate_bindless_texture_slot(width, height, mip_count, vk_fmt)
                if b_idx < 0:
                    return False
                self.streamer.slot_bindless_idx[s] = b_idx
            var minfo = bc_format_mip_bytes(width, height, eff_mip, vk_fmt)
            var vram_b = ren.upload_bindless_mip_staged(
                b_idx,
                eff_mip,
                minfo[0],
                minfo[1],
                data_ptr,
                max(minfo[2], data_bytes),
            )
            if vram_b <= 0:
                return False
            var prev_sv = self.streamer.slot_vram_bytes[s]
            self.streamer.slot_vram_bytes[s] = vram_b
            self.streamer.vram_live_bytes = max(0, self.streamer.vram_live_bytes - prev_sv + vram_b)
            self.streamer.slot_mip_mask[s] |= UInt32(1) << UInt32(eff_mip)
            if eff_mip < self.streamer.resident_min_mip[s]:
                self.streamer.resident_min_mip[s] = eff_mip
            if self.textures.payloads[s]:
                ref tex_ok = self.textures.payloads[s].unsafe_value()
                if eff_mip < tex_ok.resident_min_mip:
                    tex_ok.resident_min_mip = eff_mip
            _ = self.textures.set_slot_vram_bytes_at(s, vram_b)
            return True

        var vram_b = self.streamer.upload_mip_to_slot(
            s,
            eff_mip,
            width,
            height,
            mip_count,
            vk_fmt,
            data_ptr,
            data_bytes,
        )
        if vram_b <= 0:
            return False
        if self.textures.payloads[s]:
            ref tex_ok = self.textures.payloads[s].unsafe_value()
            if eff_mip < tex_ok.resident_min_mip:
                tex_ok.resident_min_mip = eff_mip
        _ = self.textures.set_slot_vram_bytes_at(s, vram_b)
        return True

    def _upload_resident_mips_to_gpu(mut self, handle: Handle[CookedTextureAsset]):
        if self.renderer_ptr == 0 and self.streamer.vk_ptr == 0:
            return
        var s = self.textures.valid_slot(handle)
        if s < 0 or not self.textures.payloads[s]:
            return
        var m_cnt = self.textures.payloads[s].unsafe_value().mip_count
        var res_min = self.textures.payloads[s].unsafe_value().resident_min_mip
        var m = m_cnt - 1
        while m >= max(0, res_min):
            if m < len(self.textures.payloads[s].unsafe_value().mips):
                var blen = len(self.textures.payloads[s].unsafe_value().mips[m])
                if blen > 0:
                    _ = self.upload_mip_to_gpu(handle, m, blen)
            m -= 1

    def mount_flpk(mut self, pack_path: String) -> Bool:
        """Mounts a `.flpk` v3 archive persistently via `mmap` (zero per-read `mmap`/`munmap` churn!)."""
        for i in range(len(self.mounts)):
            if self.mounts[i].path == pack_path and self.mounts[i].valid:
                return True
        var arch = FlpkV3MappedArchive.open(pack_path)
        if not arch.valid:
            return False
        self.mounts.append(arch^)
        return True

    def _scan_loose_flmetas(mut self, cur_dir: String, rel_prefix: String, depth: Int = 0):
        if depth >= 64 or cur_dir.byte_length() == 0:
            return
        var names = list_directory(cur_dir)
        for name in names:
            var full = (cur_dir + "/" + name) if cur_dir != "/" else ("/" + name)
            if is_symlink(full):
                continue
            var rel = (rel_prefix + "/" + name) if rel_prefix.byte_length() > 0 else name
            if _server_is_dir(full):
                self._scan_loose_flmetas(full, rel, depth + 1)
            elif name.endswith(".flmeta"):
                var raw = read_bytes(full)
                var parsed = parse_flmeta_bytes(raw)
                if parsed[0]:
                    var asset_rel = String(rel[byte=0 : rel.byte_length() - 7])
                    if asset_rel.byte_length() > 0:
                        var key = TypedAssetStorage[CookedMeshAsset]._uuid_key(parsed[1].uuid)
                        self.loose_uuid_to_rel[key] = asset_rel

    def index_loose_directory(mut self):
        self.loose_uuid_to_rel.clear()
        if self.loose_root.byte_length() > 0:
            var lr = self.loose_root
            self._scan_loose_flmetas(lr, "")

    def persist_dep_graph(mut self) -> Bool:
        """Persists `self.dep_graph` to `<cook_cache_dir>/dep_graph.bin` (`#068`)."""
        if self.cook_cache_dir.byte_length() == 0:
            return False
        var ok = self.dep_graph.save_bin(self.cook_cache_dir + "/" + DEFAULT_DEP_GRAPH_FILE)
        if ok:
            self.dep_graph_saves += 1
        return ok

    def watch_loose_directory(mut self, root_dir: String) -> Int:
        """Registers `root_dir` for loose-asset fallback and recursive `inotify` (or `AssetWatcher`
        throttled `0.25s` `file_stamp` polling) live hot-reload (`#068`)."""
        var clean = root_dir
        while clean.byte_length() > 1 and clean.as_bytes()[clean.byte_length() - 1] == 47:
            var trimmed = String(clean[byte=0 : clean.byte_length() - 1])
            clean = trimmed^
        self.loose_root = clean
        self.index_loose_directory()
        self.watcher.fallback_roots.clear()
        self.watcher.snapshot_stamps.clear()
        self.watcher.snapshot_seeded = False
        self.watcher.last_snapshot_poll_at = -1.0
        return self.watcher.watch_recursive(clean)

    def _find_in_mounts_by_uuid(self, uuid: AssetUuid, sub_id: UInt16 = 0) -> Tuple[Int, Int]:
        var m_idx = len(self.mounts) - 1
        while m_idx >= 0:
            var toc = self.mounts[m_idx].find_by_uuid(uuid, sub_id)
            if toc >= 0:
                if self.mounts[m_idx].entry_is_tombstone(toc):
                    return (-1, -1)
                return (m_idx, toc)
            m_idx -= 1
        return (-1, -1)

    @staticmethod
    def _assets_prefix_alt(rel_path: String) -> String:
        var norm = normalize_asset_rel_path(rel_path)
        var clean = norm[1] if (norm[0] and norm[1].byte_length() > 0) else rel_path
        if clean.startswith("assets/") and clean.byte_length() > 7:
            return String(clean[byte=7:])
        if clean.byte_length() > 0:
            return String("assets/") + clean
        return String()

    def _sync_mesh_embedded_textures(mut self, mesh_rel: String, mut asset: CookedMeshAsset):
        """Registers or updates-in-place `asset.embedded_textures` into `self.textures`,
        preserving existing handle slots/generations across mesh hot-reloads (#068)."""
        asset.embedded_texture_handles.clear()
        var norm = normalize_asset_rel_path(mesh_rel)
        var base_rel = norm[1] if (norm[0] and norm[1].byte_length() > 0) else mesh_rel
        for ti in range(len(asset.embedded_textures)):
            var tpath = base_rel + "#embedded_tex_" + String(ti)
            var existing_slot = self.textures.find_slot_by_path(tpath)
            if existing_slot >= 0:
                var h_existing = Handle[CookedTextureAsset](
                    UInt32(existing_slot), self.textures.generations[existing_slot]
                )
                _ = self.textures.replace_in_place(
                    h_existing, asset.embedded_textures[ti].copy(), self.current_tick
                )
                self._upload_resident_mips_to_gpu(h_existing)
                asset.embedded_texture_handles.append(h_existing)
            else:
                var h_t = self.textures.insert(
                    asset.embedded_textures[ti].copy(),
                    AssetUuid.from_path(tpath),
                    tpath,
                    self.current_tick,
                )
                self._upload_resident_mips_to_gpu(h_t)
                asset.embedded_texture_handles.append(h_t)

    def _find_in_mounts_by_path(self, rel_path: String, sub_id: UInt16 = 0) -> Tuple[Int, Int]:
        var alt = Self._assets_prefix_alt(rel_path)
        var m_idx = len(self.mounts) - 1
        while m_idx >= 0:
            var toc = self.mounts[m_idx].find_by_path(rel_path, sub_id)
            if toc >= 0:
                if self.mounts[m_idx].entry_is_tombstone(toc):
                    return (-1, -1)
                return (m_idx, toc)
            if alt.byte_length() > 0:
                var atoc = self.mounts[m_idx].find_by_path(alt, sub_id)
                if atoc >= 0:
                    if self.mounts[m_idx].entry_is_tombstone(atoc):
                        return (-1, -1)
                    return (m_idx, atoc)
            m_idx -= 1
        return (-1, -1)

    def _resolve_loose_disk_path(self, clean_rel: String, allow_empty: Bool = False) -> String:
        if self.loose_root.byte_length() == 0 or clean_rel.byte_length() == 0:
            return String()
        var prefix = (self.loose_root + "/") if self.loose_root != "/" else String("/")
        var direct = prefix + clean_rel
        var d_sz = file_size(direct)
        if d_sz > 0 or (allow_empty and d_sz == 0):
            return direct
        if clean_rel.startswith("assets/") and clean_rel.byte_length() > 7:
            var stripped = prefix + String(clean_rel[byte=7:])
            var s_sz = file_size(stripped)
            if s_sz > 0 or (allow_empty and s_sz == 0):
                return stripped
        elif not clean_rel.startswith("assets/"):
            var prefixed = prefix + "assets/" + clean_rel
            var p_sz = file_size(prefixed)
            if p_sz > 0 or (allow_empty and p_sz == 0):
                return prefixed
        return String()

    # ---- Mesh Loading ----

    def load_mesh_by_uuid(mut self, uuid: AssetUuid) -> Handle[CookedMeshAsset]:
        var s = self.meshes.find_slot_by_uuid(uuid)
        if s >= 0:
            var h = Handle[CookedMeshAsset](UInt32(s), self.meshes.generations[s])
            _ = self.meshes.retain(h)
            self.meshes.last_used_tick[s] = self.current_tick
            return h
        var loc = self._find_in_mounts_by_uuid(uuid, SUB_ID_PRIMARY_OR_TAIL)
        if loc[0] < 0:
            return Handle[CookedMeshAsset]()
        return self._decode_and_store_mesh_from_mount(loc[0], loc[1])

    def load_mesh(mut self, rel_path: String) -> Handle[CookedMeshAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[CookedMeshAsset]()
        var clean_rel = norm[1]
        var s = self.meshes.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedMeshAsset](UInt32(s), self.meshes.generations[s])
            _ = self.meshes.retain(h)
            self.meshes.last_used_tick[s] = self.current_tick
            return h

        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        if loc[0] >= 0:
            var h_m = self._decode_and_store_mesh_from_mount(loc[0], loc[1])
            if self.meshes.is_loaded(h_m):
                return h_m

        var full = self._resolve_loose_disk_path(clean_rel)
        if full.byte_length() > 0:
            var raw = read_bytes(full)
            if len(raw) > 0:
                var meta = load_or_init_flmeta(full, clean_rel, ASSET_KIND_MESH)
                self.dep_graph.scan_asset_dependencies(full, clean_rel)
                var ddc = lookup_or_cook_ddc(raw, meta, clean_rel, full, self.cook_cache_dir)
                if ddc[1]:
                    self.ddc_hits += 1
                else:
                    self.ddc_misses += 1
                ref b = ddc[0]
                if b.valid and len(b.chunks) > 0:
                    var asset = CookedMeshAsset()
                    var dec = decode_cooked_mesh_slab_into(b.chunks[0].raw_payload, asset.geom)
                    if dec[0]:
                        _apply_mesh_bundle_subchunks(asset, b)
                        self._sync_mesh_embedded_textures(clean_rel, asset)
                        return self.meshes.insert(asset^, meta.uuid, clean_rel, self.current_tick)
        return Handle[CookedMeshAsset]()

    def resolve_mesh(mut self, aref: AssetRef) -> Handle[CookedMeshAsset]:
        """Resolves `AssetRef` (per-mount descending priority UUID + path/'assets/' alias, then loose `.flmeta` / `rel_path` fallback)."""
        var norm = normalize_asset_rel_path(aref.rel_path)
        if not norm[0]:
            return Handle[CookedMeshAsset]()
        var clean_rel = norm[1]
        var s = -1
        if not aref.uuid.is_nil():
            s = self.meshes.find_slot_by_uuid(aref.uuid)
        if s < 0 and clean_rel.byte_length() > 0:
            s = self.meshes.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedMeshAsset](UInt32(s), self.meshes.generations[s])
            _ = self.meshes.retain(h)
            self.meshes.last_used_tick[s] = self.current_tick
            return h

        var alt = Self._assets_prefix_alt(clean_rel)
        var m_idx = len(self.mounts) - 1
        while m_idx >= 0:
            if not aref.uuid.is_nil():
                var u_toc = self.mounts[m_idx].find_by_uuid(aref.uuid, SUB_ID_PRIMARY_OR_TAIL)
                if u_toc >= 0:
                    var h_u = self._decode_and_store_mesh_from_mount(m_idx, u_toc)
                    if self.meshes.is_loaded(h_u):
                        return h_u
            if clean_rel.byte_length() > 0:
                var p_toc = self.mounts[m_idx].find_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc < 0 and alt.byte_length() > 0:
                    p_toc = self.mounts[m_idx].find_by_path(alt, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc >= 0:
                    var h_p = self._decode_and_store_mesh_from_mount(m_idx, p_toc)
                    if self.meshes.is_loaded(h_p):
                        return h_p
            m_idx -= 1

        if not aref.uuid.is_nil():
            var ukey = TypedAssetStorage[CookedMeshAsset]._uuid_key(aref.uuid)
            var loose_hit = self.loose_uuid_to_rel.get(ukey)
            if loose_hit:
                var h_loose = self.load_mesh(loose_hit.value())
                if self.meshes.is_loaded(h_loose):
                    return h_loose
        if clean_rel.byte_length() > 0:
            return self.load_mesh(clean_rel)
        return Handle[CookedMeshAsset]()

    def resolve_raw(mut self, aref: AssetRef) -> Handle[RawBytesAsset]:
        """Resolves raw `AssetRef` (per-mount descending priority UUID + path/'assets/' alias, then loose `.flmeta` / `rel_path` fallback)."""
        var norm = normalize_asset_rel_path(aref.rel_path)
        if not norm[0]:
            return Handle[RawBytesAsset]()
        var clean_rel = norm[1]
        var s = -1
        if not aref.uuid.is_nil():
            s = self.raws.find_slot_by_uuid(aref.uuid)
        if s < 0 and clean_rel.byte_length() > 0:
            s = self.raws.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[RawBytesAsset](UInt32(s), self.raws.generations[s])
            _ = self.raws.retain(h)
            self.raws.last_used_tick[s] = self.current_tick
            return h

        var alt = Self._assets_prefix_alt(clean_rel)
        var m_idx = len(self.mounts) - 1
        while m_idx >= 0:
            if not aref.uuid.is_nil():
                var u_toc = self.mounts[m_idx].find_by_uuid(aref.uuid, SUB_ID_PRIMARY_OR_TAIL)
                if u_toc >= 0:
                    var e = self.mounts[m_idx].toc_entry(u_toc)
                    var rp = self.mounts[m_idx].entry_path(u_toc)
                    var pay = self.mounts[m_idx].read_payload_by_toc(u_toc, verify_crc=True)
                    if pay[0]:
                        return self.raws.insert(RawBytesAsset(pay[1].copy()), e.uuid, rp, self.current_tick)
            if clean_rel.byte_length() > 0:
                var p_toc = self.mounts[m_idx].find_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc < 0 and alt.byte_length() > 0:
                    p_toc = self.mounts[m_idx].find_by_path(alt, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc >= 0:
                    var e = self.mounts[m_idx].toc_entry(p_toc)
                    var rp = self.mounts[m_idx].entry_path(p_toc)
                    var pay = self.mounts[m_idx].read_payload_by_toc(p_toc, verify_crc=True)
                    if pay[0]:
                        return self.raws.insert(RawBytesAsset(pay[1].copy()), e.uuid, rp, self.current_tick)
            m_idx -= 1

        if not aref.uuid.is_nil():
            var ukey = TypedAssetStorage[CookedMeshAsset]._uuid_key(aref.uuid)
            var loose_hit = self.loose_uuid_to_rel.get(ukey)
            if loose_hit:
                var h_loose = self.load_raw(loose_hit.value())
                if self.raws.is_loaded(h_loose):
                    return h_loose
        if clean_rel.byte_length() > 0:
            return self.load_raw(clean_rel)
        return Handle[RawBytesAsset]()

    def resolve_texture(mut self, aref: AssetRef, progressive: Bool = True) -> Handle[CookedTextureAsset]:
        return self.resolve_texture_with_role(aref, role=0, progressive=progressive)

    def resolve_texture_with_role(
        mut self, aref: AssetRef, role: Int = 0, progressive: Bool = True
    ) -> Handle[CookedTextureAsset]:
        """Resolves texture `AssetRef` with optional role hint (`0=albedo/sRGB`, `1=normal/BC5`, `2=orm/linear`)."""
        var norm = normalize_asset_rel_path(aref.rel_path)
        if not norm[0]:
            return Handle[CookedTextureAsset]()
        var clean_rel = norm[1]
        var s = -1
        if not aref.uuid.is_nil():
            s = self.textures.find_slot_by_uuid(aref.uuid)
        if s < 0 and clean_rel.byte_length() > 0:
            s = self.textures.find_slot_by_path(clean_rel)
        if s >= 0:
            var prev_role_opt = self.texture_roles.get(clean_rel)
            if not prev_role_opt:
                var alt_role_rel = Self._assets_prefix_alt(clean_rel)
                if alt_role_rel.byte_length() > 0:
                    prev_role_opt = self.texture_roles.get(alt_role_rel)
            var role_changed = (role != 0) and (not prev_role_opt or prev_role_opt.value() != role)
            if clean_rel.byte_length() > 0 and role != 0:
                self.texture_roles[clean_rel] = role
            if role_changed and clean_rel.byte_length() > 0 and self.loose_root.byte_length() > 0:
                var flmeta_base = self._resolve_loose_disk_path(clean_rel)
                if flmeta_base.byte_length() > 0 and not read_flmeta(flmeta_base + ".flmeta")[0]:
                    _ = self._hot_reload_path(clean_rel)
            var h = Handle[CookedTextureAsset](UInt32(s), self.textures.generations[s])
            _ = self.textures.retain(h)
            self.textures.last_used_tick[s] = self.current_tick
            self.streamer._ensure_slot(s)
            if (self.renderer_ptr != 0 or self.streamer.vk_ptr != 0) and self.streamer.slot_bindless_idx[s] < 0:
                self._upload_resident_mips_to_gpu(h)
            return h

        var alt = Self._assets_prefix_alt(clean_rel)
        var m_idx = len(self.mounts) - 1
        while m_idx >= 0:
            if not aref.uuid.is_nil():
                var u_toc = self.mounts[m_idx].find_by_uuid(aref.uuid, SUB_ID_PRIMARY_OR_TAIL)
                if u_toc >= 0:
                    if clean_rel.byte_length() > 0 and role != 0:
                        self.texture_roles[clean_rel] = role
                    var h_u = self._decode_and_store_texture_from_mount(m_idx, u_toc, progressive)
                    if self.textures.is_loaded(h_u):
                        return h_u
            if clean_rel.byte_length() > 0:
                var p_toc = self.mounts[m_idx].find_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc < 0 and alt.byte_length() > 0:
                    p_toc = self.mounts[m_idx].find_by_path(alt, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc >= 0:
                    if role != 0:
                        self.texture_roles[clean_rel] = role
                    var h_p = self._decode_and_store_texture_from_mount(m_idx, p_toc, progressive)
                    if self.textures.is_loaded(h_p):
                        return h_p
            m_idx -= 1

        if not aref.uuid.is_nil():
            var ukey = TypedAssetStorage[CookedMeshAsset]._uuid_key(aref.uuid)
            var loose_hit = self.loose_uuid_to_rel.get(ukey)
            if loose_hit:
                var h_loose = self.load_texture_with_role(loose_hit.value(), role=role, progressive=progressive)
                if self.textures.is_loaded(h_loose):
                    return h_loose
        if clean_rel.byte_length() > 0:
            return self.load_texture_with_role(clean_rel, role=role, progressive=progressive)
        return Handle[CookedTextureAsset]()

    def resolve_audio_stream(self, aref: AssetRef) -> StreamSourceInfo:
        """Resolve an addressable PCM/QOA archive region or loose file without loading the clip."""
        var norm = normalize_asset_rel_path(aref.rel_path)
        if not norm[0]:
            return StreamSourceInfo()
        var rel = norm[1]
        var alt = Self._assets_prefix_alt(rel)
        for i in range(len(self.mounts) - 1, -1, -1):
            ref pack = self.mounts[i]
            var toc = pack.find_by_uuid(aref.uuid) if not aref.uuid.is_nil() else -1
            if toc < 0 and rel.byte_length() > 0:
                toc = pack.find_by_path(rel)
                if toc < 0:
                    toc = pack.find_by_path(alt)
            if toc >= 0:
                var entry = pack.toc_entry(toc)
                if entry.compression != CHUNK_COMP_NONE:
                    return StreamSourceInfo()
                var hash_toc = pack.find_by_uuid(entry.uuid, SUB_ID_AUDIO_PAGE_HASHES)
                if hash_toc < 0:
                    return StreamSourceInfo()
                var hash_entry = pack.toc_entry(hash_toc)
                var bytes = Int(entry.compressed_bytes)
                var pages = (bytes + AUDIO_STREAM_PAGE_BYTES - 1) // AUDIO_STREAM_PAGE_BYTES
                if pages == 0 or Int(hash_entry.compressed_bytes) != pages * 8:
                    return StreamSourceInfo()
                var hashes = pack.mmap_slice_by_toc(hash_toc)
                if not hashes.valid or _ptr_u64(hashes.addr, 0) != crc64_ecma_ptr(
                    pack.addr + Int(entry.payload_offset), min(bytes, AUDIO_STREAM_PAGE_BYTES), 0,
                ):
                    return StreamSourceInfo()
                var info = probe_stream_region(
                    pack.path, pack.fd, Int(entry.payload_offset), Int(entry.compressed_bytes), COOKED_AUD_SLAB_MAGIC,
                    checksums_offset=Int(hash_entry.payload_offset), cooked_pcm_reader_version=Int(COOKED_AUD_SLAB_VERSION),
                )
                if not info.valid:
                    return StreamSourceInfo()
                # Duplicate the archive fd with O_CLOEXEC so streaming outlives mount closure.
                var dup_fd: Int
                comptime if CompilationTarget.is_linux():
                    dup_fd = Int(external_call["fcntl", Int32](Int32(pack.fd), Int32(1030), Int32(0)))
                elif CompilationTarget.is_macos():
                    dup_fd = Int(external_call["fcntl", Int32](Int32(pack.fd), Int32(67), Int32(0)))
                else:
                    dup_fd = open_read(pack.path)
                if dup_fd < 0:
                    return StreamSourceInfo()
                info.archive_fd = dup_fd
                info.checksums_offset = Int(hash_entry.payload_offset)
                info.archive_key = pack.path + "#" + String(pack.header.toc_crc64)
                return info^
        if not aref.uuid.is_nil():
            var loose = self.loose_uuid_to_rel.get(TypedAssetStorage[CookedAudioAsset]._uuid_key(aref.uuid))
            if loose:
                rel = loose.value()
        var path = self._resolve_loose_disk_path(rel)
        return probe_stream_source(path) if path.byte_length() > 0 else StreamSourceInfo()

    def resolve_audio(mut self, aref: AssetRef) -> Handle[CookedAudioAsset]:
        var norm = normalize_asset_rel_path(aref.rel_path)
        if not norm[0]:
            return Handle[CookedAudioAsset]()
        var clean_rel = norm[1]
        var s = -1
        if not aref.uuid.is_nil():
            s = self.audios.find_slot_by_uuid(aref.uuid)
        if s < 0 and clean_rel.byte_length() > 0:
            s = self.audios.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedAudioAsset](UInt32(s), self.audios.generations[s])
            _ = self.audios.retain(h)
            self.audios.last_used_tick[s] = self.current_tick
            return h

        var alt = Self._assets_prefix_alt(clean_rel)
        var m_idx = len(self.mounts) - 1
        while m_idx >= 0:
            if not aref.uuid.is_nil():
                var u_toc = self.mounts[m_idx].find_by_uuid(aref.uuid, SUB_ID_PRIMARY_OR_TAIL)
                if u_toc >= 0:
                    var h_u = self._decode_and_store_audio_from_mount(m_idx, u_toc)
                    if self.audios.is_loaded(h_u):
                        return h_u
            if clean_rel.byte_length() > 0:
                var p_toc = self.mounts[m_idx].find_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc < 0 and alt.byte_length() > 0:
                    p_toc = self.mounts[m_idx].find_by_path(alt, SUB_ID_PRIMARY_OR_TAIL)
                if p_toc >= 0:
                    var h_p = self._decode_and_store_audio_from_mount(m_idx, p_toc)
                    if self.audios.is_loaded(h_p):
                        return h_p
            m_idx -= 1

        if not aref.uuid.is_nil():
            var ukey = TypedAssetStorage[CookedMeshAsset]._uuid_key(aref.uuid)
            var loose_hit = self.loose_uuid_to_rel.get(ukey)
            if loose_hit:
                var h_loose = self.load_audio(loose_hit.value())
                if self.audios.is_loaded(h_loose):
                    return h_loose
        if clean_rel.byte_length() > 0:
            return self.load_audio(clean_rel)
        return Handle[CookedAudioAsset]()

    def _decode_and_store_mesh_from_mount(mut self, mount_idx: Int, toc_idx: Int) -> Handle[CookedMeshAsset]:
        var entry = self.mounts[mount_idx].toc_entry(toc_idx)
        var rpath = self.mounts[mount_idx].entry_path(toc_idx)
        var asset = CookedMeshAsset()

        asset.source_mount = mount_idx

        # Zero-copy mmap decode directly into `asset.geom` (zero `clone_geometry_pool` overhead!)
        var zc = self.mounts[mount_idx].mmap_slice_by_toc(toc_idx, verify_crc=True)
        if zc.valid:
            var dec_z = decode_cooked_mesh_slab_ptr_into(zc.addr, zc.size, asset.geom)
            if not dec_z[0]:
                return Handle[CookedMeshAsset]()
        else:
            var pay = self.mounts[mount_idx].read_payload_by_toc(toc_idx, verify_crc=True)
            if not pay[0]:
                return Handle[CookedMeshAsset]()
            var dec = decode_cooked_mesh_slab_into(pay[1], asset.geom)
            if not dec[0]:
                return Handle[CookedMeshAsset]()

        var col_loc = self._find_in_mounts_by_uuid(entry.uuid, SUB_ID_BVH8_COLLIDER)
        if col_loc[0] >= 0:
            var cpay = self.mounts[col_loc[0]].read_payload_by_toc(col_loc[1], verify_crc=True)
            if cpay[0]:
                var cdec = decode_bvh8_collider_slab(cpay[1])
                if cdec[0]:
                    asset.has_collider = True
                    asset.collider = cdec[1].copy()

        # Materialize cooked USD/FBX/GLB `.flmat` materials (`SUB_ID_FLMAT_MATERIALS = 23`)
        var mat_loc = self._find_in_mounts_by_uuid(entry.uuid, SUB_ID_FLMAT_MATERIALS)
        if mat_loc[0] >= 0:
            var mpay = self.mounts[mat_loc[0]].read_payload_by_toc(mat_loc[1], verify_crc=True)
            if mpay[0]:
                asset.materials = decode_flmat_materials_chunk(mpay[1])

        # Materialize cooked embedded textures (`SUB_ID_EMBEDDED_TEX_BASE = 32..63`)
        for ti in range(32):
            var t_loc = self._find_in_mounts_by_uuid(entry.uuid, SUB_ID_EMBEDDED_TEX_BASE + UInt16(ti))
            if t_loc[0] < 0:
                break
            var tpay = self.mounts[t_loc[0]].read_payload_by_toc(t_loc[1], verify_crc=True)
            if tpay[0]:
                var tdec = _decode_embedded_texture_payload(tpay[1])
                if tdec[0]:
                    asset.embedded_textures.append(tdec[1].copy())
        self._sync_mesh_embedded_textures(rpath, asset)

        return self.meshes.insert(asset^, entry.uuid, rpath, self.current_tick)

    # ---- Texture Loading & Progressive Mip Streaming ----

    def _decode_and_store_texture_from_mount(
        mut self, mount_idx: Int, toc_idx: Int, progressive: Bool
    ) -> Handle[CookedTextureAsset]:
        var entry = self.mounts[mount_idx].toc_entry(toc_idx)
        var rpath = self.mounts[mount_idx].entry_path(toc_idx)
        var pay = self.mounts[mount_idx].read_payload_by_toc(toc_idx, verify_crc=True)
        if not pay[0]:
            return Handle[CookedTextureAsset]()
        var dec = decode_texture_tail_slab(pay[1])
        if not dec[0]:
            return Handle[CookedTextureAsset]()
        var hdr = dec[1].copy()
        var asset = CookedTextureAsset()
        asset.width = Int(hdr.width)
        asset.height = Int(hdr.height)
        asset.mip_count = Int(hdr.mip_count)
        asset.tail_first_mip = Int(hdr.tail_first_mip)
        asset.resident_min_mip = Int(hdr.tail_first_mip)
        asset.tex_format = hdr.tex_format
        asset.mip_sizes = hdr.mip_sizes.copy()
        asset.mips = dec[2].copy()

        var h = self.textures.insert(asset^, entry.uuid, rpath, self.current_tick)
        var slot_i = Int(h.slot())
        self.streamer._ensure_slot(slot_i)
        self.streamer.resident_min_mip[slot_i] = Int(hdr.tail_first_mip)
        self.streamer.requested_min_mip[slot_i] = Int(hdr.tail_first_mip)
        self._upload_resident_mips_to_gpu(h)
        if progressive and Int(hdr.tail_first_mip) > 0:
            self.request_texture_mips(h, target_min_mip=0)
        else:
            # Eagerly load all high-res mips immediately
            var has_gpu = self.renderer_ptr != 0 or self.streamer.vk_ptr != 0
            for m in range(Int(hdr.tail_first_mip) - 1, -1, -1):
                if self._stream_single_texture_mip(slot_i, m, advance_residency=not has_gpu):
                    if has_gpu:
                        if not self.upload_mip_to_gpu(h, m, 0):
                            break
                    elif slot_i < len(self.streamer.resident_min_mip) and m < self.streamer.resident_min_mip[slot_i]:
                        self.streamer.resident_min_mip[slot_i] = m
        return h

    def ensure_texture_gpu_slot(mut self, h: Handle[CookedTextureAsset]) -> Int:
        """Ensures `h` has an uploaded bindless GPU texture slot (`0..254`), returning `-1` if unavailable."""
        var s = self.textures.valid_slot(h)
        if s < 0:
            return -1
        self.streamer._ensure_slot(s)
        var b_idx = self.streamer.slot_bindless_idx[s]
        if b_idx < 0 and (self.renderer_ptr != 0 or self.streamer.vk_ptr != 0):
            self._upload_resident_mips_to_gpu(h)
            b_idx = self.streamer.slot_bindless_idx[s]
        if b_idx >= 0 and b_idx < 255:
            return b_idx
        return -1

    def load_texture(mut self, rel_path: String, progressive: Bool = True) -> Handle[CookedTextureAsset]:
        return self.load_texture_with_role(rel_path, role=0, progressive=progressive)

    def load_texture_with_role(
        mut self, rel_path: String, role: Int = 0, progressive: Bool = True
    ) -> Handle[CookedTextureAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[CookedTextureAsset]()
        var clean_rel = norm[1]
        var prev_role_opt = self.texture_roles.get(clean_rel)
        if not prev_role_opt:
            var alt_rel = Self._assets_prefix_alt(clean_rel)
            if alt_rel.byte_length() > 0:
                prev_role_opt = self.texture_roles.get(alt_rel)
        var role_changed = (role != 0) and (not prev_role_opt or prev_role_opt.value() != role)
        if role != 0:
            self.texture_roles[clean_rel] = role
        var s = self.textures.find_slot_by_path(clean_rel)
        if s >= 0:
            if role_changed and self.loose_root.byte_length() > 0:
                var full_r = self._resolve_loose_disk_path(clean_rel)
                if full_r.byte_length() > 0 and not read_flmeta(full_r + ".flmeta")[0]:
                    _ = self._hot_reload_path(clean_rel)
            var h = Handle[CookedTextureAsset](UInt32(s), self.textures.generations[s])
            _ = self.textures.retain(h)
            self.textures.last_used_tick[s] = self.current_tick
            self.streamer._ensure_slot(s)
            if (self.renderer_ptr != 0 or self.streamer.vk_ptr != 0) and self.streamer.slot_bindless_idx[s] < 0:
                self._upload_resident_mips_to_gpu(h)
            return h

        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        if loc[0] >= 0:
            var h_t = self._decode_and_store_texture_from_mount(loc[0], loc[1], progressive)
            if self.textures.is_loaded(h_t):
                return h_t

        var full = self._resolve_loose_disk_path(clean_rel)
        if full.byte_length() > 0:
            var raw = read_bytes(full)
            if len(raw) > 0:
                var has_flmeta = read_flmeta(full + ".flmeta")[0]
                var meta = load_or_init_flmeta(full, clean_rel, ASSET_KIND_TEXTURE)
                if not has_flmeta and (role == 1 or role == 2):
                    meta.srgb = False
                self.dep_graph.scan_asset_dependencies(full, clean_rel)
                var ddc = lookup_or_cook_ddc(
                    raw, meta, clean_rel, full, self.cook_cache_dir, force_normal=(not has_flmeta and role == 1)
                )
                if ddc[1]:
                    self.ddc_hits += 1
                else:
                    self.ddc_misses += 1
                ref cooked = ddc[0]
                if cooked.valid and len(cooked.chunks) > 0:
                    var dec = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
                    if dec[0]:
                        var hdr = dec[1].copy()
                        var asset = CookedTextureAsset()
                        asset.width = Int(hdr.width)
                        asset.height = Int(hdr.height)
                        asset.mip_count = Int(hdr.mip_count)
                        asset.tail_first_mip = Int(hdr.tail_first_mip)
                        asset.resident_min_mip = 0
                        asset.tex_format = hdr.tex_format
                        asset.mip_sizes = hdr.mip_sizes.copy()
                        asset.mips = dec[2].copy()
                        for ci in range(1, len(cooked.chunks)):
                            var sub_m = Int(cooked.chunks[ci].sub_id) - 1
                            if sub_m >= 0 and sub_m < len(asset.mips):
                                asset.mips[sub_m] = cooked.chunks[ci].raw_payload.copy()
                        var h = self.textures.insert(asset^, meta.uuid, clean_rel, self.current_tick)
                        var slot_i = Int(h.slot())
                        self.streamer._ensure_slot(slot_i)
                        self.streamer.resident_min_mip[slot_i] = 0
                        self.streamer.requested_min_mip[slot_i] = 0
                        self._upload_resident_mips_to_gpu(h)
                        return h
        return Handle[CookedTextureAsset]()

    def request_texture_mips(mut self, handle: Handle[CookedTextureAsset], target_min_mip: Int = 0, priority: Int = 0):
        """Queues coarse-to-fine high-res mip sub-chunks (`resident_min_mip - 1 .. target_min_mip`) into `AaaResidencyStreamer`."""
        self._ensure_evict_hooks()
        var s = self.textures.valid_slot(handle)
        if s < 0 or not self.textures.payloads[s]:
            return
        var gen = handle.generation()
        var cur_min = self.textures.payloads[s].unsafe_value().resident_min_mip
        var mip_sizes = self.textures.payloads[s].unsafe_value().mip_sizes.copy()
        var tgt = max(0, min(cur_min, target_min_mip))
        var m = cur_min - 1
        while m >= tgt:
            var bsz = max(16, Int(mip_sizes[m]))
            self.streamer.enqueue_mip_upload(s, m, bsz, priority=priority, is_mesh_lod=False)
            self._record_upload_gen(s, m, False, gen)
            m -= 1

    def _stream_single_texture_mip(
        mut self, slot_idx: Int, mip_level: Int, advance_residency: Bool = True
    ) -> Bool:
        if (
            slot_idx < 0
            or slot_idx >= len(self.textures.occupied)
            or not self.textures.occupied[slot_idx]
            or not self.textures.payloads[slot_idx]
        ):
            return False
        var uuid = self.textures.uuids[slot_idx]
        var loc = self._find_in_mounts_by_uuid(uuid, mip_to_sub_id(mip_level))
        if loc[0] < 0:
            var rpath = self.textures.rel_paths[slot_idx]
            loc = self._find_in_mounts_by_path(rpath, mip_to_sub_id(mip_level))
            if loc[0] < 0:
                return False
        var pay = self.mounts[loc[0]].read_payload_by_toc(loc[1], verify_crc=True)
        if not pay[0]:
            return False
        ref tex = self.textures.payloads[slot_idx].unsafe_value()
        if mip_level >= 0 and mip_level < len(tex.mips):
            var prev_len = len(tex.mips[mip_level])
            tex.mips[mip_level] = pay[1].copy()
            var delta = len(tex.mips[mip_level]) - prev_len
            self.textures.slot_cpu_bytes[slot_idx] = max(0, self.textures.slot_cpu_bytes[slot_idx] + delta)
            self.textures.cpu_live_bytes = max(0, self.textures.cpu_live_bytes + delta)
            self.textures.live_bytes = self.textures.cpu_live_bytes + self.textures.vram_live_bytes
            if advance_residency and mip_level < tex.resident_min_mip:
                tex.resident_min_mip = mip_level
            return True
        return False

    # ---- Font, Audio, HDR & Raw Loading ----

    def load_hdr(mut self, rel_path: String) -> Handle[CookedHdrAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[CookedHdrAsset]()
        var clean_rel = norm[1]
        var s = self.hdrs.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedHdrAsset](UInt32(s), self.hdrs.generations[s])
            _ = self.hdrs.retain(h)
            self.hdrs.last_used_tick[s] = self.current_tick
            return h

        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        if loc[0] >= 0:
            var entry = self.mounts[loc[0]].toc_entry(loc[1])
            var pay = self.mounts[loc[0]].read_payload_by_toc(loc[1], verify_crc=True)
            if pay[0]:
                var dec = decode_texture_tail_slab(pay[1])
                if dec[0]:
                    var hdr = dec[1].copy()
                    var asset = CookedHdrAsset()
                    asset.width = Int(hdr.width)
                    asset.height = Int(hdr.height)
                    asset.mip_count = Int(hdr.mip_count)
                    asset.tail_first_mip = Int(hdr.tail_first_mip)
                    asset.resident_min_mip = Int(hdr.tail_first_mip)
                    asset.mip_sizes = hdr.mip_sizes.copy()
                    asset.mips = dec[2].copy()
                    var m = Int(hdr.tail_first_mip) - 1
                    while m >= 0:
                        var mloc = self._find_in_mounts_by_uuid(entry.uuid, mip_to_sub_id(m))
                        if mloc[0] < 0:
                            mloc = self._find_in_mounts_by_path(clean_rel, mip_to_sub_id(m))
                        if mloc[0] >= 0:
                            var mpay = self.mounts[mloc[0]].read_payload_by_toc(mloc[1], verify_crc=True)
                            if mpay[0] and m < len(asset.mips):
                                asset.mips[m] = mpay[1].copy()
                                asset.resident_min_mip = m
                        m -= 1
                    return self.hdrs.insert(asset^, entry.uuid, clean_rel, self.current_tick)

        var full = self._resolve_loose_disk_path(clean_rel)
        if full.byte_length() > 0:
            var raw = read_bytes(full)
            if len(raw) > 0:
                var meta = load_or_init_flmeta(full, clean_rel, ASSET_KIND_HDR)
                self.dep_graph.scan_asset_dependencies(full, clean_rel)
                var ddc = lookup_or_cook_ddc(raw, meta, clean_rel, full, self.cook_cache_dir)
                if ddc[1]:
                    self.ddc_hits += 1
                else:
                    self.ddc_misses += 1
                ref cooked = ddc[0]
                if cooked.valid and len(cooked.chunks) > 0:
                    var dec = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
                    if dec[0]:
                        var hdr = dec[1].copy()
                        var asset = CookedHdrAsset()
                        asset.width = Int(hdr.width)
                        asset.height = Int(hdr.height)
                        asset.mip_count = Int(hdr.mip_count)
                        asset.tail_first_mip = Int(hdr.tail_first_mip)
                        asset.resident_min_mip = 0
                        asset.mip_sizes = hdr.mip_sizes.copy()
                        asset.mips = dec[2].copy()
                        for ci in range(1, len(cooked.chunks)):
                            var sub_m = Int(cooked.chunks[ci].sub_id) - 1
                            if sub_m >= 0 and sub_m < len(asset.mips):
                                asset.mips[sub_m] = cooked.chunks[ci].raw_payload.copy()
                        return self.hdrs.insert(asset^, meta.uuid, clean_rel, self.current_tick)
        return Handle[CookedHdrAsset]()

    def load_font(mut self, rel_path: String) -> Handle[CookedFontAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[CookedFontAsset]()
        var clean_rel = norm[1]
        var s = self.fonts.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedFontAsset](UInt32(s), self.fonts.generations[s])
            _ = self.fonts.retain(h)
            self.fonts.last_used_tick[s] = self.current_tick
            return h
        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        if loc[0] >= 0:
            var e = self.mounts[loc[0]].toc_entry(loc[1])
            var pay = self.mounts[loc[0]].read_payload_by_toc(loc[1], verify_crc=True)
            if pay[0]:
                var fa = CookedFontAsset()
                fa.dsf_data = pay[1].copy()
                if fa.font.load_bytes(fa.dsf_data):
                    var outlines = self.mounts[loc[0]].find_by_uuid(e.uuid, SUB_ID_FONT_OUTLINES)
                    if outlines >= 0:
                        var chunk = self.mounts[loc[0]].read_payload_by_toc(outlines, verify_crc=True)
                        if not chunk[0] or not fa.font.attach_source_bytes(chunk[1].copy()):
                            return Handle[CookedFontAsset]()
                    return self.fonts.insert(fa^, e.uuid, clean_rel, self.current_tick)
        var full = self._resolve_loose_disk_path(clean_rel)
        if full.byte_length() > 0:
            var raw = read_bytes(full)
            if len(raw) > 0:
                var meta = load_or_init_flmeta(full, clean_rel, ASSET_KIND_FONT)
                var fa = CookedFontAsset()
                if fa.font.load_bytes(raw):
                    fa.dsf_data = raw.copy()
                    return self.fonts.insert(fa^, meta.uuid, clean_rel, self.current_tick)
                self.dep_graph.scan_asset_dependencies(full, clean_rel)
                var ddc = lookup_or_cook_ddc(raw, meta, clean_rel, full, self.cook_cache_dir)
                if ddc[1]:
                    self.ddc_hits += 1
                else:
                    self.ddc_misses += 1
                ref cooked = ddc[0]
                if cooked.valid and len(cooked.chunks) > 0:
                    fa.dsf_data = cooked.chunks[0].raw_payload.copy()
                    if fa.font.load_bytes(fa.dsf_data) and fa.font.attach_source_bytes(raw.copy()):
                        return self.fonts.insert(fa^, meta.uuid, clean_rel, self.current_tick)
        return Handle[CookedFontAsset]()

    @staticmethod
    def _decode_audio_bytes_into(raw: List[UInt8], mut aa: CookedAudioAsset) -> Bool:
        var dec = decode_audio_pcm_slab(raw)
        if dec[0]:
            aa.channels = dec[1]
            aa.sample_rate = dec[2]
            aa.samples = dec[3].copy()
            return True
        var clip = decode_wav(raw)
        if clip.valid:
            aa.channels = clip.channels
            aa.sample_rate = clip.sample_rate
            aa.samples = clip.samples.copy()
            return True
        var qclip = decode_qoa(raw)
        if qclip.valid:
            aa.channels = qclip.channels
            aa.sample_rate = qclip.sample_rate
            aa.samples = qclip.samples.copy()
            return True
        return False

    def _decode_and_store_audio_from_mount(mut self, mount_idx: Int, toc_idx: Int) -> Handle[CookedAudioAsset]:
        var e = self.mounts[mount_idx].toc_entry(toc_idx)
        var rpath = self.mounts[mount_idx].entry_path(toc_idx)
        var pay = self.mounts[mount_idx].read_payload_by_toc(toc_idx, verify_crc=True)
        if pay[0]:
            var aa = CookedAudioAsset()
            if Self._decode_audio_bytes_into(pay[1], aa):
                return self.audios.insert(aa^, e.uuid, rpath, self.current_tick)
        return Handle[CookedAudioAsset]()

    def load_audio(mut self, rel_path: String) -> Handle[CookedAudioAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[CookedAudioAsset]()
        var clean_rel = norm[1]
        var s = self.audios.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedAudioAsset](UInt32(s), self.audios.generations[s])
            _ = self.audios.retain(h)
            self.audios.last_used_tick[s] = self.current_tick
            return h
        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        if loc[0] >= 0:
            var h_a = self._decode_and_store_audio_from_mount(loc[0], loc[1])
            if self.audios.is_loaded(h_a):
                return h_a
        var full = self._resolve_loose_disk_path(clean_rel)
        if full.byte_length() > 0:
            var raw = read_bytes(full)
            if len(raw) > 0:
                var meta = load_or_init_flmeta(full, clean_rel, ASSET_KIND_AUDIO)
                var aa = CookedAudioAsset()
                if Self._decode_audio_bytes_into(raw, aa):
                    return self.audios.insert(aa^, meta.uuid, clean_rel, self.current_tick)
        return Handle[CookedAudioAsset]()

    def load_raw(mut self, rel_path: String) -> Handle[RawBytesAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[RawBytesAsset]()
        var clean_rel = norm[1]
        var s = self.raws.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[RawBytesAsset](UInt32(s), self.raws.generations[s])
            _ = self.raws.retain(h)
            self.raws.last_used_tick[s] = self.current_tick
            return h
        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        if loc[0] >= 0:
            var e = self.mounts[loc[0]].toc_entry(loc[1])
            var pay = self.mounts[loc[0]].read_payload_by_toc(loc[1], verify_crc=True)
            if pay[0]:
                return self.raws.insert(RawBytesAsset(pay[1].copy()), e.uuid, clean_rel, self.current_tick)
        var full = self._resolve_loose_disk_path(clean_rel, allow_empty=True)
        if full.byte_length() > 0:
            var raw = read_bytes(full)
            self.dep_graph.scan_asset_dependencies(full, clean_rel)
            return self.raws.insert(RawBytesAsset(raw^), AssetUuid.from_path(clean_rel), clean_rel, self.current_tick)
        return Handle[RawBytesAsset]()

    def reload_raw_from_disk(mut self, rel_path: String) -> Bool:
        """Reloads `rel_path` from `loose_root` if already cached in `raws` (or loads it fresh)."""
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0 or self.loose_root.byte_length() == 0:
            return False
        var clean_rel = norm[1]
        var rs = self.raws.find_slot_by_path(clean_rel)
        if rs >= 0:
            return self._hot_reload_path(clean_rel)
        return self.raws.is_loaded(self.load_raw(clean_rel))

    # ---- Async `JobPool`-Backed Loading API ----

    def mesh_state(self, handle: Handle[CookedMeshAsset]) -> Int:
        return self.meshes.asset_state(handle)

    def texture_state(self, handle: Handle[CookedTextureAsset]) -> Int:
        return self.textures.asset_state(handle)

    def pending_async_count(self) -> Int:
        return len(self.pending_mesh_loads) + len(self.pending_texture_loads) + len(self.pending_hot_reloads)

    def pending_hot_reload_count(self) -> Int:
        return len(self.pending_hot_reloads)

    def _enqueue_mesh_async(mut self, rel_path: String, pool_addr: Int) -> Handle[CookedMeshAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[CookedMeshAsset]()
        var clean_rel = norm[1]
        var s = self.meshes.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedMeshAsset](UInt32(s), self.meshes.generations[s])
            _ = self.meshes.retain(h)
            self.meshes.last_used_tick[s] = self.current_tick
            return h

        var h = Handle[CookedMeshAsset]()
        var job = _PendingMeshLoad(h, clean_rel, self.cook_cache_dir)
        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        var from_mount = False
        if loc[0] >= 0:
            var entry = self.mounts[loc[0]].toc_entry(loc[1])
            var pay = self.mounts[loc[0]].read_payload_by_toc(loc[1], verify_crc=True)
            if pay[0]:
                h = self.meshes.allocate_queued(entry.uuid, clean_rel, self.current_tick)
                job.handle = h
                job.asset.source_mount = loc[0]
                job.is_cooked_slab = True
                job.slab_bytes = pay[1].copy()
                job.has_source = True
                var col_loc = self._find_in_mounts_by_uuid(entry.uuid, SUB_ID_BVH8_COLLIDER)
                if col_loc[0] >= 0:
                    var cpay = self.mounts[col_loc[0]].read_payload_by_toc(col_loc[1], verify_crc=True)
                    if cpay[0]:
                        job.collider_bytes = cpay[1].copy()
                var mat_loc = self._find_in_mounts_by_uuid(entry.uuid, SUB_ID_FLMAT_MATERIALS)
                if mat_loc[0] >= 0:
                    var mpay = self.mounts[mat_loc[0]].read_payload_by_toc(mat_loc[1], verify_crc=True)
                    if mpay[0]:
                        job.material_bytes = mpay[1].copy()
                for ti in range(32):
                    var t_loc = self._find_in_mounts_by_uuid(entry.uuid, SUB_ID_EMBEDDED_TEX_BASE + UInt16(ti))
                    if t_loc[0] < 0:
                        break
                    var tpay = self.mounts[t_loc[0]].read_payload_by_toc(t_loc[1], verify_crc=True)
                    if tpay[0]:
                        job.embedded_tex_bytes.append(tpay[1].copy())
                from_mount = True
        if not from_mount:
            h = self.meshes.allocate_queued(AssetUuid.from_path(clean_rel), clean_rel, self.current_tick)
            job.handle = h
            var full = self._resolve_loose_disk_path(clean_rel)
            if full.byte_length() > 0:
                job.full_path = full
                job.has_source = True

        var box_addr = _async_box_alloc(job^)
        if box_addr == 0:
            _ = self.meshes.set_failed(h)
            return h
        if pool_addr != 0:
            ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0]
            if pool.allocated() and pool.workers > 0:
                var jh = pool.create(_mesh_async_job_worker, box_addr, chunks=1)
                if jh != NO_JOB:
                    pool.submit(jh)
                    pool.rouse()
                    self.pending_mesh_loads.append(_AsyncJobSlot(box_addr, jh, pool_addr, False))
                    return h
            _mesh_async_job_worker(box_addr, 0)
            self.pending_mesh_loads.append(_AsyncJobSlot(box_addr, NO_JOB, 0, True))
            return h
        self.pending_mesh_loads.append(_AsyncJobSlot(box_addr, NO_JOB, 0, False))
        return h

    def load_mesh_async(mut self, rel_path: String) -> Handle[CookedMeshAsset]:
        """Queues a mesh for `JobPool`-backed async decoding (submits non-blocking immediately if a
        pool is attached via `attach_job_pool`), returning a handle in `ASSET_STATE_LOADING`."""
        return self._enqueue_mesh_async(rel_path, self.async_pool_addr)

    def load_mesh_async(mut self, rel_path: String, mut pool: JobPool) -> Handle[CookedMeshAsset]:
        """Submits a non-blocking `JobPool` mesh decode job and returns a handle in `ASSET_STATE_LOADING`."""
        return self._enqueue_mesh_async(rel_path, Int(Pointer(to=pool)))

    def _enqueue_texture_async(
        mut self, rel_path: String, progressive: Bool, pool_addr: Int
    ) -> Handle[CookedTextureAsset]:
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return Handle[CookedTextureAsset]()
        var clean_rel = norm[1]
        var s = self.textures.find_slot_by_path(clean_rel)
        if s >= 0:
            var h = Handle[CookedTextureAsset](UInt32(s), self.textures.generations[s])
            _ = self.textures.retain(h)
            self.textures.last_used_tick[s] = self.current_tick
            return h

        var h = Handle[CookedTextureAsset]()
        var job = _PendingTextureLoad(h, clean_rel, progressive, self.cook_cache_dir)
        var loc = self._find_in_mounts_by_path(clean_rel, SUB_ID_PRIMARY_OR_TAIL)
        var from_mount = False
        if loc[0] >= 0:
            var entry = self.mounts[loc[0]].toc_entry(loc[1])
            var pay = self.mounts[loc[0]].read_payload_by_toc(loc[1], verify_crc=True)
            if pay[0]:
                h = self.textures.allocate_queued(entry.uuid, clean_rel, self.current_tick)
                job.handle = h
                job.is_cooked_tail = True
                job.tail_bytes = pay[1].copy()
                job.has_source = True
                from_mount = True
        if not from_mount:
            h = self.textures.allocate_queued(AssetUuid.from_path(clean_rel), clean_rel, self.current_tick)
            job.handle = h
            var full = self._resolve_loose_disk_path(clean_rel)
            if full.byte_length() > 0:
                job.full_path = full
                job.has_source = True

        var box_addr = _async_box_alloc(job^)
        if box_addr == 0:
            _ = self.textures.set_failed(h)
            return h
        if pool_addr != 0:
            ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0]
            if pool.allocated() and pool.workers > 0:
                var jh = pool.create(_tex_async_job_worker, box_addr, chunks=1)
                if jh != NO_JOB:
                    pool.submit(jh)
                    pool.rouse()
                    self.pending_texture_loads.append(_AsyncJobSlot(box_addr, jh, pool_addr, False))
                    return h
            _tex_async_job_worker(box_addr, 0)
            self.pending_texture_loads.append(_AsyncJobSlot(box_addr, NO_JOB, 0, True))
            return h
        self.pending_texture_loads.append(_AsyncJobSlot(box_addr, NO_JOB, 0, False))
        return h

    def load_texture_async(mut self, rel_path: String, progressive: Bool = True) -> Handle[CookedTextureAsset]:
        """Queues a texture for `JobPool`-backed async decoding (submits non-blocking immediately if
        a pool is attached via `attach_job_pool`), returning a handle in `ASSET_STATE_LOADING`."""
        return self._enqueue_texture_async(rel_path, progressive, self.async_pool_addr)

    def load_texture_async(
        mut self, rel_path: String, mut pool: JobPool, progressive: Bool = True
    ) -> Handle[CookedTextureAsset]:
        """Submits a non-blocking `JobPool` texture decode job and returns a handle in `ASSET_STATE_LOADING`."""
        return self._enqueue_texture_async(rel_path, progressive, Int(Pointer(to=pool)))

    def _commit_mesh_job(mut self, var job: _PendingMeshLoad):
        var h = job.handle
        if job.used_ddc:
            if job.was_ddc_hit:
                self.ddc_hits += 1
            else:
                self.ddc_misses += 1
        if job.ok:
            if not job.is_cooked_slab and job.full_path.byte_length() > 0:
                self.dep_graph.scan_asset_dependencies(job.full_path, job.rel_path)
            var moved = CookedMeshAsset()
            swap(moved, job.asset)
            self._sync_mesh_embedded_textures(job.rel_path, moved)
            _ = self.meshes.set_loaded(h, moved^, self.current_tick)
        else:
            _ = self.meshes.set_failed(h)

    def _commit_texture_job(mut self, var job: _PendingTextureLoad):
        var h = job.handle
        if job.used_ddc:
            if job.was_ddc_hit:
                self.ddc_hits += 1
            else:
                self.ddc_misses += 1
        if job.ok:
            if not job.is_cooked_tail and job.full_path.byte_length() > 0:
                self.dep_graph.scan_asset_dependencies(job.full_path, job.rel_path)
            var tail_mip = job.asset.tail_first_mip
            var is_cooked = job.is_cooked_tail
            var prog = job.progressive
            var moved = CookedTextureAsset()
            swap(moved, job.asset)
            _ = self.textures.set_loaded(h, moved^, self.current_tick)
            var slot_i = Int(h.slot())
            self.streamer._ensure_slot(slot_i)
            if is_cooked:
                self.streamer.resident_min_mip[slot_i] = tail_mip
                self.streamer.requested_min_mip[slot_i] = tail_mip
                self._upload_resident_mips_to_gpu(h)
                if prog and tail_mip > 0:
                    self.request_texture_mips(h, target_min_mip=0)
                else:
                    var has_gpu = self.renderer_ptr != 0 or self.streamer.vk_ptr != 0
                    for m in range(tail_mip - 1, -1, -1):
                        if self._stream_single_texture_mip(slot_i, m, advance_residency=not has_gpu):
                            if has_gpu:
                                if not self.upload_mip_to_gpu(h, m, 0):
                                    break
                            elif slot_i < len(self.streamer.resident_min_mip) and m < self.streamer.resident_min_mip[slot_i]:
                                self.streamer.resident_min_mip[slot_i] = m
            else:
                self.streamer.resident_min_mip[slot_i] = 0
                self.streamer.requested_min_mip[slot_i] = 0
                self._upload_resident_mips_to_gpu(h)
        else:
            _ = self.textures.set_failed(h)

    def poll_async_loads(mut self, mut pool: JobPool) -> Int:
        """Harvests finished non-blocking `JobPool` async loads (`pool.finished(handle)`) using move
        semantics (`^`). Legacy unsubmitted items queued without a pool are submitted & completed."""
        var completed = 0
        var pool_addr = Int(Pointer(to=pool))
        var has_workers = pool.allocated() and pool.workers > 0

        # Submit any legacy items queued without a pool, waiting on only those legacy handles.
        var legacy_handles = List[Int]()
        for i in range(len(self.pending_mesh_loads)):
            if self.pending_mesh_loads[i].job_handle == NO_JOB and not self.pending_mesh_loads[i].inline_done:
                var baddr = self.pending_mesh_loads[i].box_addr
                if has_workers:
                    var jh = pool.create(_mesh_async_job_worker, baddr, chunks=1)
                    if jh != NO_JOB:
                        pool.submit(jh)
                        self.pending_mesh_loads[i].job_handle = jh
                        self.pending_mesh_loads[i].pool_addr = pool_addr
                        legacy_handles.append(jh)
                        continue
                _mesh_async_job_worker(baddr, 0)
                self.pending_mesh_loads[i].inline_done = True

        for i in range(len(self.pending_texture_loads)):
            if self.pending_texture_loads[i].job_handle == NO_JOB and not self.pending_texture_loads[i].inline_done:
                var baddr = self.pending_texture_loads[i].box_addr
                if has_workers:
                    var jh = pool.create(_tex_async_job_worker, baddr, chunks=1)
                    if jh != NO_JOB:
                        pool.submit(jh)
                        self.pending_texture_loads[i].job_handle = jh
                        self.pending_texture_loads[i].pool_addr = pool_addr
                        legacy_handles.append(jh)
                        continue
                _tex_async_job_worker(baddr, 0)
                self.pending_texture_loads[i].inline_done = True

        for i in range(len(legacy_handles)):
            pool.wait(legacy_handles[i])

        if len(self.pending_mesh_loads) > 0:
            var remaining_m = List[_AsyncJobSlot]()
            for i in range(len(self.pending_mesh_loads)):
                var slot = self.pending_mesh_loads[i]
                var is_ready = slot.inline_done or (slot.job_handle != NO_JOB and pool.finished(slot.job_handle))
                if is_ready:
                    var job = _async_box_take[_PendingMeshLoad](slot.box_addr)
                    self._commit_mesh_job(job^)
                    completed += 1
                else:
                    remaining_m.append(slot)
            self.pending_mesh_loads = remaining_m^

        if len(self.pending_texture_loads) > 0:
            var remaining_t = List[_AsyncJobSlot]()
            for i in range(len(self.pending_texture_loads)):
                var slot = self.pending_texture_loads[i]
                var is_ready = slot.inline_done or (slot.job_handle != NO_JOB and pool.finished(slot.job_handle))
                if is_ready:
                    var job = _async_box_take[_PendingTextureLoad](slot.box_addr)
                    self._commit_texture_job(job^)
                    completed += 1
                else:
                    remaining_t.append(slot)
            self.pending_texture_loads = remaining_t^

        for i in range(len(self.pending_hot_reloads)):
            if self.pending_hot_reloads[i].job_handle == NO_JOB and not self.pending_hot_reloads[i].inline_done:
                var baddr = self.pending_hot_reloads[i].box_addr
                if has_workers:
                    var jh = pool.create(_hot_reload_async_job_worker, baddr, chunks=1)
                    if jh != NO_JOB:
                        pool.submit(jh)
                        self.pending_hot_reloads[i].job_handle = jh
                        self.pending_hot_reloads[i].pool_addr = pool_addr
                        continue
                _hot_reload_async_job_worker(baddr, 0)
                self.pending_hot_reloads[i].inline_done = True

        if len(self.pending_hot_reloads) > 0:
            var remaining_hr = List[_AsyncJobSlot]()
            for i in range(len(self.pending_hot_reloads)):
                var slot = self.pending_hot_reloads[i]
                var is_ready = slot.inline_done or (slot.job_handle != NO_JOB and pool.finished(slot.job_handle))
                if is_ready:
                    var job = _async_box_take[_PendingHotReload](slot.box_addr)
                    if self._commit_hot_reload_job(job^):
                        completed += 1
                else:
                    remaining_hr.append(slot)
            self.pending_hot_reloads = remaining_hr^

        return completed

    def flush_async_loads(mut self, mut pool: JobPool) -> Int:
        """Waits for all in-flight async loads and hot-reloads to finish and harvests them."""
        var total = self.poll_async_loads(pool)
        for i in range(len(self.pending_mesh_loads)):
            var jh = self.pending_mesh_loads[i].job_handle
            if jh != NO_JOB:
                pool.wait(jh)
        for i in range(len(self.pending_texture_loads)):
            var jh = self.pending_texture_loads[i].job_handle
            if jh != NO_JOB:
                pool.wait(jh)
        for i in range(len(self.pending_hot_reloads)):
            var jh = self.pending_hot_reloads[i].job_handle
            if jh != NO_JOB:
                pool.wait(jh)
        total += self.poll_async_loads(pool)
        return total

    def _enqueue_hot_reload_async(mut self, rel_path: String, pool_addr: Int) -> Bool:
        """Schedules `_hot_reload_async_job_worker` onto `JobPool` so `AssetServer.tick()` never
        blocks on disk I/O or DDC re-cooking during live hot-reload."""
        if self.loose_root.byte_length() == 0 or pool_addr == 0:
            return False
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return False
        var clean_rel = norm[1]
        var rs_pre = self.raws.find_slot_by_path(clean_rel)
        var full = self._resolve_loose_disk_path(clean_rel, allow_empty=(rs_pre >= 0))
        if full.byte_length() == 0:
            return False

        var kind = -1
        var slot_idx = -1
        var slot_gen = UInt32(0)
        var tex_rel = clean_rel
        var role = 0
        var has_flmeta = False

        if clean_rel.endswith(".flmeta"):
            kind = _HOT_RELOAD_FLMETA
        else:
            var ts = self.textures.find_slot_by_path(clean_rel)
            if ts >= 0:
                kind = _HOT_RELOAD_TEXTURE
                slot_idx = ts
                slot_gen = self.textures.generations[ts]
                tex_rel = self.textures.rel_paths[ts]
                has_flmeta = read_flmeta(full + ".flmeta")[0]
                var role_opt = self.texture_roles.get(clean_rel)
                if not role_opt:
                    role_opt = self.texture_roles.get(tex_rel)
                if not role_opt:
                    var alt_rel = Self._assets_prefix_alt(clean_rel)
                    if alt_rel.byte_length() > 0:
                        role_opt = self.texture_roles.get(alt_rel)
                role = role_opt.value() if role_opt else 0
            else:
                var ms = self.meshes.find_slot_by_path(clean_rel)
                if ms >= 0:
                    kind = _HOT_RELOAD_MESH
                    slot_idx = ms
                    slot_gen = self.meshes.generations[ms]
                    tex_rel = self.meshes.rel_paths[ms]
                else:
                    var hs = self.hdrs.find_slot_by_path(clean_rel)
                    if hs >= 0:
                        kind = _HOT_RELOAD_HDR
                        slot_idx = hs
                        slot_gen = self.hdrs.generations[hs]
                    else:
                        var fs = self.fonts.find_slot_by_path(clean_rel)
                        if fs >= 0:
                            kind = _HOT_RELOAD_FONT
                            slot_idx = fs
                            slot_gen = self.fonts.generations[fs]
                        else:
                            var aus = self.audios.find_slot_by_path(clean_rel)
                            if aus >= 0:
                                kind = _HOT_RELOAD_AUDIO
                                slot_idx = aus
                                slot_gen = self.audios.generations[aus]
                            elif rs_pre >= 0:
                                kind = _HOT_RELOAD_RAW
                                slot_idx = rs_pre
                                slot_gen = self.raws.generations[rs_pre]

        if kind < 0:
            return False

        var job = _PendingHotReload(
            kind, clean_rel, tex_rel, full, self.cook_cache_dir, slot_idx, slot_gen, role, has_flmeta
        )
        var baddr = _async_box_alloc(job^)
        var jh = NO_JOB
        var inline_done = False
        ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0]
        if pool.allocated() and pool.workers > 0:
            jh = pool.create(_hot_reload_async_job_worker, baddr, chunks=1)
            if jh != NO_JOB:
                pool.submit(jh)
        if jh == NO_JOB:
            _hot_reload_async_job_worker(baddr, 0)
            inline_done = True
        self.pending_hot_reloads.append(_AsyncJobSlot(baddr, jh, pool_addr if jh != NO_JOB else 0, inline_done))
        return True

    def enqueue_hot_reload_async(mut self, rel_path: String, mut pool: JobPool) -> Bool:
        """Public entry point to enqueue an off-thread `JobPool` hot-reload for `rel_path`."""
        return self._enqueue_hot_reload_async(rel_path, Int(Pointer(to=pool)))

    def _commit_hot_reload_job(mut self, var job: _PendingHotReload) -> Bool:
        if job.used_ddc:
            if job.was_ddc_hit:
                self.ddc_hits += 1
            else:
                self.ddc_misses += 1
        if not job.ok:
            return False
        if job.kind == _HOT_RELOAD_FLMETA:
            var parsed = parse_flmeta_bytes(job.raw_bytes)
            if parsed[0]:
                var asset_rel = String(job.rel_path[byte=0 : job.rel_path.byte_length() - 7])
                if asset_rel.byte_length() > 0:
                    var key = TypedAssetStorage[CookedMeshAsset]._uuid_key(parsed[1].uuid)
                    self.loose_uuid_to_rel[key] = asset_rel
                    if self.async_pool_addr != 0:
                        _ = self._enqueue_hot_reload_async(asset_rel, self.async_pool_addr)
                    else:
                        _ = self._hot_reload_path(asset_rel)
                    return True
            return False
        if job.kind == _HOT_RELOAD_TEXTURE:
            var h = Handle[CookedTextureAsset](UInt32(job.slot_idx), job.slot_gen)
            if self.textures.replace_in_place(h, job.tex_asset.copy(), self.current_tick):
                self._upload_resident_mips_to_gpu(h)
                self.hot_reloads_applied += 1
                return True
            return False
        if job.kind == _HOT_RELOAD_MESH:
            var h = Handle[CookedMeshAsset](UInt32(job.slot_idx), job.slot_gen)
            var mesh_rel = job.tex_rel if job.tex_rel.byte_length() > 0 else job.rel_path
            var updated = job.mesh_asset.copy()
            self._sync_mesh_embedded_textures(mesh_rel, updated)
            if self.meshes.replace_in_place(h, updated^, self.current_tick):
                self.hot_reloads_applied += 1
                return True
            return False
        if job.kind == _HOT_RELOAD_HDR:
            var h = Handle[CookedHdrAsset](UInt32(job.slot_idx), job.slot_gen)
            if self.hdrs.replace_in_place(h, job.hdr_asset.copy(), self.current_tick):
                self.hot_reloads_applied += 1
                return True
            return False
        if job.kind == _HOT_RELOAD_FONT:
            var h = Handle[CookedFontAsset](UInt32(job.slot_idx), job.slot_gen)
            if self.fonts.replace_in_place(h, job.font_asset.copy(), self.current_tick):
                self.hot_reloads_applied += 1
                return True
            return False
        if job.kind == _HOT_RELOAD_AUDIO:
            var h = Handle[CookedAudioAsset](UInt32(job.slot_idx), job.slot_gen)
            if self.audios.replace_in_place(h, job.audio_asset.copy(), self.current_tick):
                self.hot_reloads_applied += 1
                return True
            return False
        if job.kind == _HOT_RELOAD_RAW:
            var h = Handle[RawBytesAsset](UInt32(job.slot_idx), job.slot_gen)
            if self.raws.replace_in_place(h, RawBytesAsset(job.raw_bytes.copy()), self.current_tick):
                self.hot_reloads_applied += 1
                return True
            return False
        return False

    # ---- Per-Frame Tick: Progressive Mip Streaming + Live `inotify` Hot-Reload ----

    def _hot_reload_path(mut self, rel_path: String) -> Bool:
        if self.loose_root.byte_length() == 0:
            return False
        var norm = normalize_asset_rel_path(rel_path)
        if not norm[0] or norm[1].byte_length() == 0:
            return False
        var clean_rel = norm[1]
        var rs_pre = self.raws.find_slot_by_path(clean_rel)
        var full = self._resolve_loose_disk_path(clean_rel, allow_empty=(rs_pre >= 0))
        if full.byte_length() == 0:
            return False
        var raw = read_bytes(full)
        if len(raw) == 0:
            if rs_pre >= 0:
                var h_raw = Handle[RawBytesAsset](UInt32(rs_pre), self.raws.generations[rs_pre])
                if self.raws.replace_in_place(h_raw, RawBytesAsset(raw^), self.current_tick):
                    self.hot_reloads_applied += 1
                    return True
            return False

        if clean_rel.endswith(".flmeta"):
            var parsed = parse_flmeta_bytes(raw)
            if parsed[0]:
                var asset_rel = String(clean_rel[byte=0 : clean_rel.byte_length() - 7])
                if asset_rel.byte_length() > 0:
                    var key = TypedAssetStorage[CookedMeshAsset]._uuid_key(parsed[1].uuid)
                    self.loose_uuid_to_rel[key] = asset_rel
                    # Immediately invalidate & reload the parent asset whose .flmeta changed.
                    _ = self._hot_reload_path(asset_rel)
                    return True
            return False

        # Check textures (O(1) lookup)
        var ts = self.textures.find_slot_by_path(clean_rel)
        if ts >= 0:
            var tex_rel = self.textures.rel_paths[ts]
            var has_flmeta = read_flmeta(full + ".flmeta")[0]
            var meta = load_or_init_flmeta(full, tex_rel, ASSET_KIND_TEXTURE)
            var role_opt = self.texture_roles.get(clean_rel)
            if not role_opt:
                role_opt = self.texture_roles.get(tex_rel)
            if not role_opt:
                var alt_rel = Self._assets_prefix_alt(clean_rel)
                if alt_rel.byte_length() > 0:
                    role_opt = self.texture_roles.get(alt_rel)
            var role = role_opt.value() if role_opt else 0
            if not has_flmeta and (role == 1 or role == 2):
                meta.srgb = False
            var ddc_t = lookup_or_cook_ddc(
                raw, meta, tex_rel, full, self.cook_cache_dir, force_normal=(not has_flmeta and role == 1)
            )
            if ddc_t[1]:
                self.ddc_hits += 1
            else:
                self.ddc_misses += 1
            ref cooked = ddc_t[0]
            if cooked.valid and len(cooked.chunks) > 0:
                var dec = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
                if dec[0]:
                    var hdr = dec[1].copy()
                    var asset = CookedTextureAsset()
                    asset.width = Int(hdr.width)
                    asset.height = Int(hdr.height)
                    asset.mip_count = Int(hdr.mip_count)
                    asset.tail_first_mip = Int(hdr.tail_first_mip)
                    asset.resident_min_mip = 0
                    asset.tex_format = hdr.tex_format
                    asset.mip_sizes = hdr.mip_sizes.copy()
                    asset.mips = dec[2].copy()
                    for ci in range(1, len(cooked.chunks)):
                        var sm = Int(cooked.chunks[ci].sub_id) - 1
                        if sm >= 0 and sm < len(asset.mips):
                            asset.mips[sm] = cooked.chunks[ci].raw_payload.copy()
                    var h = Handle[CookedTextureAsset](UInt32(ts), self.textures.generations[ts])
                    if self.textures.replace_in_place(h, asset^, self.current_tick):
                        self._upload_resident_mips_to_gpu(h)
                        self.hot_reloads_applied += 1
                        return True

        # Check meshes (O(1) lookup)
        var ms = self.meshes.find_slot_by_path(clean_rel)
        if ms >= 0:
            var mesh_rel = self.meshes.rel_paths[ms]
            var meta = load_or_init_flmeta(full, mesh_rel, ASSET_KIND_MESH)
            var ddc_m = lookup_or_cook_ddc(raw, meta, mesh_rel, full, self.cook_cache_dir)
            if ddc_m[1]:
                self.ddc_hits += 1
            else:
                self.ddc_misses += 1
            ref b = ddc_m[0]
            if b.valid and len(b.chunks) > 0:
                var asset = CookedMeshAsset()
                var dec = decode_cooked_mesh_slab_into(b.chunks[0].raw_payload, asset.geom)
                if dec[0]:
                    _apply_mesh_bundle_subchunks(asset, b)
                    self._sync_mesh_embedded_textures(mesh_rel, asset)
                    var h = Handle[CookedMeshAsset](UInt32(ms), self.meshes.generations[ms])
                    if self.meshes.replace_in_place(h, asset^, self.current_tick):
                        self.hot_reloads_applied += 1
                        return True

        # Check HDRs (O(1) lookup)
        var hs = self.hdrs.find_slot_by_path(clean_rel)
        if hs >= 0:
            var meta = load_or_init_flmeta(full, clean_rel, ASSET_KIND_HDR)
            var ddc_h = lookup_or_cook_ddc(raw, meta, clean_rel, full, self.cook_cache_dir)
            if ddc_h[1]:
                self.ddc_hits += 1
            else:
                self.ddc_misses += 1
            ref cooked = ddc_h[0]
            if cooked.valid and len(cooked.chunks) > 0:
                var dec = decode_texture_tail_slab(cooked.chunks[0].raw_payload)
                if dec[0]:
                    var hdr = dec[1].copy()
                    var asset = CookedHdrAsset()
                    asset.width = Int(hdr.width)
                    asset.height = Int(hdr.height)
                    asset.mip_count = Int(hdr.mip_count)
                    asset.tail_first_mip = Int(hdr.tail_first_mip)
                    asset.resident_min_mip = 0
                    asset.mip_sizes = hdr.mip_sizes.copy()
                    asset.mips = dec[2].copy()
                    for ci in range(1, len(cooked.chunks)):
                        var sm = Int(cooked.chunks[ci].sub_id) - 1
                        if sm >= 0 and sm < len(asset.mips):
                            asset.mips[sm] = cooked.chunks[ci].raw_payload.copy()
                    var h = Handle[CookedHdrAsset](UInt32(hs), self.hdrs.generations[hs])
                    if self.hdrs.replace_in_place(h, asset^, self.current_tick):
                        self.hot_reloads_applied += 1
                        return True

        # Check fonts (O(1) lookup)
        var fs = self.fonts.find_slot_by_path(clean_rel)
        if fs >= 0:
            var fa = CookedFontAsset()
            var loaded_ok = fa.font.load_bytes(raw)
            if loaded_ok:
                fa.dsf_data = raw.copy()
            else:
                var meta = load_or_init_flmeta(full, clean_rel, ASSET_KIND_FONT)
                var ddc_f = lookup_or_cook_ddc(raw, meta, clean_rel, full, self.cook_cache_dir)
                if ddc_f[1]:
                    self.ddc_hits += 1
                else:
                    self.ddc_misses += 1
                ref cooked = ddc_f[0]
                if cooked.valid and len(cooked.chunks) > 0:
                    fa.dsf_data = cooked.chunks[0].raw_payload.copy()
                    loaded_ok = fa.font.load_bytes(fa.dsf_data) and fa.font.attach_source_bytes(raw.copy())
            if loaded_ok:
                var h = Handle[CookedFontAsset](UInt32(fs), self.fonts.generations[fs])
                if self.fonts.replace_in_place(h, fa^, self.current_tick):
                    self.hot_reloads_applied += 1
                    return True

        # Check audios (O(1) lookup)
        var aus = self.audios.find_slot_by_path(clean_rel)
        if aus >= 0:
            var aa = CookedAudioAsset()
            if Self._decode_audio_bytes_into(raw, aa):
                var h = Handle[CookedAudioAsset](UInt32(aus), self.audios.generations[aus])
                if self.audios.replace_in_place(h, aa^, self.current_tick):
                    self.hot_reloads_applied += 1
                    return True

        # Check raw bytes (O(1) lookup)
        var rs = self.raws.find_slot_by_path(clean_rel)
        if rs >= 0:
            var h = Handle[RawBytesAsset](UInt32(rs), self.raws.generations[rs])
            if self.raws.replace_in_place(h, RawBytesAsset(raw.copy()), self.current_tick):
                self.hot_reloads_applied += 1
                return True

        return False

    def pending_vram_mip_release_count(self) -> Int:
        return len(self.pending_vram_mip_releases)

    def drain_pending_vram_mip_releases(mut self) -> List[PendingVramMipRelease]:
        """Hands queued GPU mip-release descriptors to the Vulkan renderer and clears the queue."""
        var out = self.pending_vram_mip_releases.copy()
        self.pending_vram_mip_releases.clear()
        return out^

    def flush_pending_vram_mip_releases_to_renderer(mut self) -> Int:
        """Consumes queued `pending_vram_mip_releases` into the attached live `FlintAaaVulkanRenderer`,
        recreating mip-clamped bindless `VkImageView`s / `minLod` clamps and clearing the queue.
        Returns the number of demotions applied to live GPU bindless texture slots."""
        if self.renderer_ptr == 0 or len(self.pending_vram_mip_releases) == 0:
            return 0
        ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](
            unsafe_from_address=self.renderer_ptr
        )[unsafe_offset=0]
        if self.renderer_generation != ren.device_generation():
            self.pending_vram_mip_releases.clear()
            return 0
        if not ren.active or ren.vk.device == 0:
            return 0
        var batch = List[Tuple[Int, Int, Int]](capacity=len(self.pending_vram_mip_releases))
        for i in range(len(self.pending_vram_mip_releases)):
            var rel = self.pending_vram_mip_releases[i]
            if (
                rel.texture_slot < 0
                or rel.texture_slot >= len(self.textures.occupied)
                or not self.textures.occupied[rel.texture_slot]
                or self.textures.generations[rel.texture_slot] != rel.generation
            ):
                continue
            var b_idx = rel.bindless_idx
            if b_idx < 0 and rel.texture_slot < len(self.streamer.slot_bindless_idx):
                b_idx = self.streamer.slot_bindless_idx[rel.texture_slot]
            if b_idx >= 0:
                batch.append((b_idx, rel.new_min_mip, rel.released_vram_bytes))
        self.pending_vram_mip_releases.clear()
        if len(batch) == 0:
            return 0
        return ren.drain_asset_vram_mip_releases(batch)

    def demote_referenced_mips_under_pressure(mut self, target_max_bytes: Int = -1) -> Int:
        """Under VRAM/memory pressure, demotes finest resident high-res mips (`< tail_first_mip`)
        on still-referenced textures (`ref_count > 0`) in LRU order until `total_resident_bytes() <= budget`.
        Accurately decrements `slot_vram_bytes` / `vram_live_bytes` and queues `PendingVramMipRelease`
        descriptors for the renderer to release GPU residency.
        Returns the total number of texture mips demoted."""
        var budget = target_max_bytes if target_max_bytes >= 0 else self.lru_max_bytes
        self._ensure_evict_hooks()
        var demoted = 0
        while self.total_resident_bytes() > budget:
            var best_slot = -1
            var best_tick = UInt64(0xFFFFFFFFFFFFFFFF)
            for s in range(len(self.textures.states)):
                if self.textures.states[s] != ASSET_STATE_READY or not self.textures.payloads[s]:
                    continue
                ref tex = self.textures.payloads[s].value()
                var cur_m = tex.resident_min_mip
                var max_mip_idx = max(0, max(len(tex.mips), tex.mip_count) - 1)
                var tail_lim = min(tex.tail_first_mip, max_mip_idx)
                var has_cpu_mip = cur_m >= 0 and cur_m < len(tex.mips) and len(tex.mips[cur_m]) > 0
                var has_vram_mip = cur_m >= 0 and cur_m < tail_lim and self.textures.slot_vram_bytes[s] > 0
                if cur_m < tail_lim and (has_cpu_mip or has_vram_mip):
                    if self.textures.last_used_tick[s] < best_tick:
                        best_tick = self.textures.last_used_tick[s]
                        best_slot = s
            if best_slot < 0:
                break
            var old_cpu_bytes = self.textures.slot_cpu_bytes[best_slot]
            var prev_slot_vram = self.textures.slot_vram_bytes[best_slot]
            ref tex_m = self.textures.payloads[best_slot].value()
            var m = tex_m.resident_min_mip
            var cpu_mip_bytes = len(tex_m.mips[m]) if (m >= 0 and m < len(tex_m.mips)) else 0
            var meta_mip_bytes = Int(tex_m.mip_sizes[m]) if (m >= 0 and m < 16 and tex_m.mip_sizes[m] > 0) else 0
            var fmt_mip_bytes = bc_format_mip_bytes(
                max(1, tex_m.width),
                max(1, tex_m.height),
                max(0, m),
                _tex_format_to_vk(tex_m.tex_format),
            )[2]
            var mip_vram_bytes = max(cpu_mip_bytes, max(meta_mip_bytes, fmt_mip_bytes))
            if m >= 0 and m < len(tex_m.mips):
                tex_m.mips[m].clear()
            tex_m.resident_min_mip = m + 1
            var new_cpu_bytes = tex_m.byte_footprint()
            var new_min_mip = tex_m.resident_min_mip
            self.textures.slot_cpu_bytes[best_slot] = new_cpu_bytes
            self.textures.cpu_live_bytes = max(0, self.textures.cpu_live_bytes - old_cpu_bytes + new_cpu_bytes)

            var actual_vram_freed = 0
            if prev_slot_vram > 0:
                var next_vram = max(0, prev_slot_vram - mip_vram_bytes)
                actual_vram_freed = prev_slot_vram - next_vram
                _ = self.textures.set_slot_vram_bytes_at(best_slot, next_vram)
            else:
                self.textures.live_bytes = self.textures.cpu_live_bytes + self.textures.vram_live_bytes

            if best_slot < len(self.streamer.resident_min_mip):
                self.streamer.resident_min_mip[best_slot] = new_min_mip
            if best_slot < len(self.streamer.requested_min_mip):
                self.streamer.requested_min_mip[best_slot] = max(
                    self.streamer.requested_min_mip[best_slot], new_min_mip
                )
            # Drop queued finer-mip uploads (< new_min_mip) for `best_slot` so tick() won't immediately re-promote
            var q_idx = 0
            while q_idx < len(self.streamer.upload_queue):
                ref qu = self.streamer.upload_queue[q_idx]
                if (not qu.is_mesh_lod) and qu.target_id == best_slot and qu.sub_level < new_min_mip:
                    _ = self.streamer.upload_queue.pop(q_idx)
                else:
                    q_idx += 1
            var g_idx = 0
            while g_idx < len(self.queued_upload_gens):
                ref qg = self.queued_upload_gens[g_idx]
                if (not qg.is_mesh_lod) and qg.target_id == best_slot and qg.sub_level < new_min_mip:
                    _ = self.queued_upload_gens.pop(g_idx)
                else:
                    g_idx += 1
            if best_slot < len(self.streamer.slot_mip_mask) and m >= 0 and m < 32:
                self.streamer.slot_mip_mask[best_slot] &= ~(UInt32(1) << UInt32(m))
            if best_slot < len(self.streamer.slot_vram_bytes) and self.streamer.slot_vram_bytes[best_slot] > 0:
                var prev_sv = self.streamer.slot_vram_bytes[best_slot]
                var drop_sv = actual_vram_freed if actual_vram_freed > 0 else min(prev_sv, mip_vram_bytes)
                var next_sv = max(0, prev_sv - drop_sv)
                self.streamer.slot_vram_bytes[best_slot] = next_sv
                self.streamer.vram_live_bytes = max(0, self.streamer.vram_live_bytes - prev_sv + next_sv)

            var bindless_idx = (
                self.streamer.slot_bindless_idx[best_slot]
                if best_slot < len(self.streamer.slot_bindless_idx)
                else -1
            )
            if actual_vram_freed > 0 or bindless_idx >= 0:
                comptime MAX_PENDING_VRAM_RELEASES: Int = 256
                if len(self.pending_vram_mip_releases) >= MAX_PENDING_VRAM_RELEASES:
                    _ = self.pending_vram_mip_releases.pop(0)
                var release_bytes = actual_vram_freed if actual_vram_freed > 0 else mip_vram_bytes
                var slot_gen = (
                    self.textures.generations[best_slot]
                    if best_slot < len(self.textures.generations)
                    else UInt32(0)
                )
                self.pending_vram_mip_releases.append(
                    PendingVramMipRelease(best_slot, bindless_idx, m, new_min_mip, release_bytes, slot_gen)
                )
            demoted += 1
        return demoted

    def _stream_mesh_lod_slab(mut self, slot: Int, target_lod: Int, budget_bytes: Int) -> Bool:
        """Streams actual target LOD slab bytes for mesh `slot` (from mounted `.flpk` LOD chunk
        via mount priority + tombstone check, or materialized LOD geometry slice), updating
        `resident_lod` and `slot_cpu_bytes` without double-counting CPU slabs as VRAM."""
        if slot < 0 or slot >= len(self.meshes.states):
            return False
        if self.meshes.states[slot] != ASSET_STATE_READY or not self.meshes.payloads[slot]:
            return False

        var mesh_uuid = self.meshes.uuids[slot]
        var mesh_path = self.meshes.rel_paths[slot]
        var clamped_lod = max(0, target_lod)
        if len(self.meshes.payloads[slot].value().geom.meshes) > 0:
            ref m0 = self.meshes.payloads[slot].value().geom.meshes[0]
            var arr_max = max(0, len(m0.lods) - 1)
            var max_lod = max(0, m0.lod_count - 1) if m0.lod_count > 1 else arr_max
            clamped_lod = max(0, min(clamped_lod, max_lod))

        # 1. Prefer dedicated LOD sub-chunk from mounted .flpk archives via descending mount priority + tombstone check
        var slab = List[UInt8]()
        var sub_id = mip_to_sub_id(clamped_lod)
        var lod_loc = self._find_in_mounts_by_uuid(mesh_uuid, sub_id)
        if lod_loc[0] < 0 and mesh_path.byte_length() > 0:
            lod_loc = self._find_in_mounts_by_path(mesh_path, sub_id)
        if lod_loc[0] >= 0:
            var rd = self.mounts[lod_loc[0]].read_payload_by_toc(lod_loc[1], verify_crc=True)
            if rd[0] and len(rd[1]) > 0:
                slab = rd[1].copy()

        # 2. Otherwise extract/materialize the real target LOD geometry slice from `geom`
        if len(slab) == 0:
            ref geom = self.meshes.payloads[slot].value().geom
            var n_ml_words = len(geom.meshlet_words)
            var n_idx_words = len(geom.index_words)
            var n_vtx_words = len(geom.vertex_words)
            var start_ml = 0
            var ml_cnt = 0
            var tri_ratio_num = 1
            var tri_ratio_den = max(1, 1 << min(clamped_lod, 3))

            if len(geom.meshes) > 0:
                ref m0 = geom.meshes[0]
                if clamped_lod < m0.lod_count and clamped_lod < len(m0.lods) and m0.lods[clamped_lod].meshlet_count > 0:
                    start_ml = m0.lods[clamped_lod].first_meshlet
                    ml_cnt = m0.lods[clamped_lod].meshlet_count
                    if m0.triangle_count > 0 and m0.lods[clamped_lod].triangle_count > 0:
                        tri_ratio_num = m0.lods[clamped_lod].triangle_count
                        tri_ratio_den = max(1, m0.triangle_count)
                elif m0.meshlet_count > 0:
                    start_ml = m0.first_meshlet
                    ml_cnt = max(1, m0.meshlet_count // tri_ratio_den)

            var ml_w_start = max(0, min(n_ml_words, start_ml * 16))
            var ml_w_end = max(ml_w_start, min(n_ml_words, (start_ml + ml_cnt) * 16))
            var idx_w_take = max(0, min(n_idx_words, (n_idx_words * tri_ratio_num + tri_ratio_den - 1) // tri_ratio_den))
            var vtx_w_take = max(0, min(n_vtx_words, (n_vtx_words * tri_ratio_num + tri_ratio_den - 1) // tri_ratio_den))
            var total_w = (ml_w_end - ml_w_start) + idx_w_take + vtx_w_take
            slab = List[UInt8](capacity=max(64, total_w * 4))

            for wi in range(ml_w_start, ml_w_end):
                var w = geom.meshlet_words[wi]
                slab.append(UInt8(w & UInt32(0xFF)))
                slab.append(UInt8((w >> 8) & UInt32(0xFF)))
                slab.append(UInt8((w >> 16) & UInt32(0xFF)))
                slab.append(UInt8((w >> 24) & UInt32(0xFF)))
            for wi in range(idx_w_take):
                var w = geom.index_words[wi]
                slab.append(UInt8(w & UInt32(0xFF)))
                slab.append(UInt8((w >> 8) & UInt32(0xFF)))
                slab.append(UInt8((w >> 16) & UInt32(0xFF)))
                slab.append(UInt8((w >> 24) & UInt32(0xFF)))
            for wi in range(vtx_w_take):
                var w = geom.vertex_words[wi]
                slab.append(UInt8(w & UInt32(0xFF)))
                slab.append(UInt8((w >> 8) & UInt32(0xFF)))
                slab.append(UInt8((w >> 16) & UInt32(0xFF)))
                slab.append(UInt8((w >> 24) & UInt32(0xFF)))

            if len(slab) < 64:
                var pad_n = max(64, min(256, budget_bytes)) - len(slab)
                for pi in range(pad_n):
                    slab.append(UInt8((clamped_lod * 31 + pi) & 0xFF))

        var old_cpu = self.meshes.slot_cpu_bytes[slot]
        ref mesh_asset = self.meshes.payloads[slot].value()
        mesh_asset.resident_lod_slab = slab^
        mesh_asset.resident_lod = clamped_lod
        var next_cpu = max(0, mesh_asset.byte_footprint())
        self.meshes.slot_cpu_bytes[slot] = next_cpu
        self.meshes.cpu_live_bytes = max(0, self.meshes.cpu_live_bytes - old_cpu + next_cpu)
        # CPU-only `resident_lod_slab` is already accounted in `byte_footprint()` -> `slot_cpu_bytes`.
        # Do NOT double-count it in `slot_vram_bytes` when no GPU buffer is allocated!
        self.meshes.live_bytes = self.meshes.cpu_live_bytes + self.meshes.vram_live_bytes
        self.meshes.last_used_tick[slot] = self.current_tick
        return True

    def request_mesh_lod(
        mut self,
        handle: Handle[CookedMeshAsset],
        target_lod: Int,
        priority: Int = 1,
    ) -> Bool:
        """Queues a progressive `is_mesh_lod` streaming transition for `handle` to `target_lod`."""
        self._ensure_evict_hooks()
        if not self.meshes.is_loaded(handle):
            return False
        var s = Int(handle.slot())
        if not self.meshes.payloads[s]:
            return False
        var gen = handle.generation()
        var safe_lod = max(0, target_lod)
        var base_geom_bytes = max(256, self.meshes.slot_cpu_bytes[s])
        ref mesh_asset = self.meshes.payloads[s].value()
        if len(mesh_asset.geom.meshes) > 0:
            ref m0 = mesh_asset.geom.meshes[0]
            if safe_lod < m0.lod_count and safe_lod < len(m0.lods) and m0.triangle_count > 0 and m0.lods[safe_lod].triangle_count > 0:
                base_geom_bytes = max(
                    256,
                    (base_geom_bytes * m0.lods[safe_lod].triangle_count) // max(1, m0.triangle_count),
                )
            else:
                base_geom_bytes = max(256, base_geom_bytes // max(1, (1 << min(safe_lod, 3))))
        else:
            base_geom_bytes = max(256, base_geom_bytes // max(1, (1 << min(safe_lod, 3))))
        self.streamer.enqueue_mip_upload(s, safe_lod, base_geom_bytes, priority=priority, is_mesh_lod=True)
        self._record_upload_gen(s, safe_lod, True, gen)
        return True

    def enforce_lru_budget(mut self) -> Int:
        """Evicts globally oldest unreferenced (`ref_count == 0`) assets across ALL 6 pools
        until `total_resident_bytes() <= lru_max_bytes`, then demotes referenced texture mips under pressure.
        Returns count of evicted assets + demoted mips."""
        var evicted_count = 0
        self._ensure_evict_hooks()
        while self.total_resident_bytes() > self.lru_max_bytes:
            var best_pool = -1
            var best_slot = -1
            var best_tick = UInt64(0xFFFFFFFFFFFFFFFF)

            var c0 = self.meshes.oldest_unreferenced()
            if c0[0] >= 0 and c0[1] < best_tick:
                best_pool = 0; best_slot = c0[0]; best_tick = c0[1]
            var c1 = self.textures.oldest_unreferenced()
            if c1[0] >= 0 and c1[1] < best_tick:
                best_pool = 1; best_slot = c1[0]; best_tick = c1[1]
            var c2 = self.hdrs.oldest_unreferenced()
            if c2[0] >= 0 and c2[1] < best_tick:
                best_pool = 2; best_slot = c2[0]; best_tick = c2[1]
            var c3 = self.fonts.oldest_unreferenced()
            if c3[0] >= 0 and c3[1] < best_tick:
                best_pool = 3; best_slot = c3[0]; best_tick = c3[1]
            var c4 = self.audios.oldest_unreferenced()
            if c4[0] >= 0 and c4[1] < best_tick:
                best_pool = 4; best_slot = c4[0]; best_tick = c4[1]
            var c5 = self.raws.oldest_unreferenced()
            if c5[0] >= 0 and c5[1] < best_tick:
                best_pool = 5; best_slot = c5[0]

            if best_pool < 0:
                break
            if best_pool == 0:
                _ = self.meshes.evict_slot(best_slot)
            elif best_pool == 1:
                _ = self.textures.evict_slot(best_slot)
            elif best_pool == 2:
                _ = self.hdrs.evict_slot(best_slot)
            elif best_pool == 3:
                _ = self.fonts.evict_slot(best_slot)
            elif best_pool == 4:
                _ = self.audios.evict_slot(best_slot)
            else:
                _ = self.raws.evict_slot(best_slot)
            evicted_count += 1
        if self.total_resident_bytes() > self.lru_max_bytes:
            evicted_count += self.demote_referenced_mips_under_pressure(self.lru_max_bytes)
        return evicted_count

    def tick(mut self, now: Float64 = -1.0) -> Int:
        """Advances progressive mip/LOD streaming within `stream_budget_bytes_per_tick`, polls
        `AssetWatcher` for live hot-reloads, and enforces global cross-pool LRU memory budget."""
        self.current_tick += 1
        var work_done = 0

        # 0. Harvest any completed JobPool async loads and off-thread hot-reloads if a JobPool is attached
        if self.async_pool_addr != 0 and (
            len(self.pending_mesh_loads) > 0
            or len(self.pending_texture_loads) > 0
            or len(self.pending_hot_reloads) > 0
        ):
            ref attached_pool = Pointer[JobPool, MutAnyOrigin](
                unsafe_from_address=self.async_pool_addr
            )[unsafe_offset=0]
            work_done += self.poll_async_loads(attached_pool)

        # 1. Drain byte-budgeted progressive mip uploads
        var has_gpu = self.renderer_ptr != 0 or self.streamer.vk_ptr != 0
        var prev_streamer_min = List[Int]()
        if len(self.streamer.upload_queue) > 0:
            prev_streamer_min = self.streamer.resident_min_mip.copy()
        var drained = self.streamer.drain_uploads_within_budget(self.stream_budget_bytes_per_tick)
        # Restore streamer's speculative resident_min_mip so it only advances once
        # CPU streaming (and GPU upload when attached) succeeds.
        for i in range(len(drained)):
            var u = drained[i]
            if not u.is_mesh_lod and u.target_id >= 0 and u.target_id < len(prev_streamer_min):
                self.streamer.resident_min_mip[u.target_id] = prev_streamer_min[u.target_id]
        self._ensure_evict_hooks()
        var failed_gpu_slots = List[Int]()
        for i in range(len(drained)):
            var u = drained[i]
            var gen_info = self._take_upload_gen(u.target_id, u.sub_level, u.is_mesh_lod)
            if not u.is_mesh_lod:
                if (
                    u.target_id < 0
                    or u.target_id >= len(self.textures.occupied)
                    or not self.textures.occupied[u.target_id]
                    or self.textures.states[u.target_id] != ASSET_STATE_READY
                ):
                    continue
                if gen_info[0] and self.textures.generations[u.target_id] != gen_info[1]:
                    continue
                var cur_gen = self.textures.generations[u.target_id]
                var gpu_upload_needed = has_gpu
                var slot_already_failed = False
                for fi in range(len(failed_gpu_slots)):
                    if failed_gpu_slots[fi] == u.target_id:
                        slot_already_failed = True
                        break
                if slot_already_failed:
                    self.streamer.enqueue_mip_upload(
                        u.target_id,
                        u.sub_level,
                        u.byte_size,
                        priority=u.priority,
                        is_mesh_lod=False,
                    )
                    self._record_upload_gen(u.target_id, u.sub_level, False, cur_gen)
                    continue
                if self._stream_single_texture_mip(
                    u.target_id, u.sub_level, advance_residency=not gpu_upload_needed
                ):
                    if gpu_upload_needed:
                        var th = Handle[CookedTextureAsset](UInt32(u.target_id), cur_gen)
                        if self.upload_mip_to_gpu(th, u.sub_level, u.byte_size):
                            if (
                                u.target_id < len(self.streamer.resident_min_mip)
                                and u.sub_level < self.streamer.resident_min_mip[u.target_id]
                            ):
                                self.streamer.resident_min_mip[u.target_id] = u.sub_level
                            work_done += 1
                        else:
                            failed_gpu_slots.append(u.target_id)
                            self.streamer.enqueue_mip_upload(
                                u.target_id,
                                u.sub_level,
                                u.byte_size,
                                priority=u.priority,
                                is_mesh_lod=False,
                            )
                            self._record_upload_gen(u.target_id, u.sub_level, False, cur_gen)
                    else:
                        if (
                            u.target_id >= 0
                            and u.target_id < len(self.streamer.resident_min_mip)
                            and u.sub_level < self.streamer.resident_min_mip[u.target_id]
                        ):
                            self.streamer.resident_min_mip[u.target_id] = u.sub_level
                        work_done += 1
            else:
                # Progressive Mesh LOD slab streaming (`is_mesh_lod == True`) with generation check
                if (
                    u.target_id < 0
                    or u.target_id >= len(self.meshes.occupied)
                    or not self.meshes.occupied[u.target_id]
                    or self.meshes.states[u.target_id] != ASSET_STATE_READY
                ):
                    continue
                if gen_info[0] and self.meshes.generations[u.target_id] != gen_info[1]:
                    continue
                if self._stream_mesh_lod_slab(u.target_id, u.sub_level, u.byte_size):
                    work_done += 1

        # 2. Poll recursive `inotify` AssetWatcher (or throttled `0.25s` `file_stamp` snapshot diffing inside
        #    `AssetWatcher.poll_throttled`) for live hot-reload + transitive dep invalidation + deletions (#068).
        # When a `JobPool` is attached, offload hot-reload I/O & DDC cooking onto worker threads!
        var polled = self.watcher.poll_throttled(now)
        self.poll_fallback_scans = self.watcher.snapshot_scans
        var changed = polled[0].copy()
        var deleted = polled[1].copy()
        var dep_graph_dirty = False
        var reloaded_set = Dict[String, Bool]()
        for rel_p_raw in changed:
            var norm_p = normalize_asset_rel_path(rel_p_raw)
            var rel_p = norm_p[1] if (norm_p[0] and norm_p[1].byte_length() > 0) else rel_p_raw
            var alt_p = Self._assets_prefix_alt(rel_p)
            # Rescan outgoing dependency edges for modified files; `AssetDepGraph` normalizes `assets/` aliases internally (#068).
            if self.loose_root.byte_length() > 0:
                var full_changed = self._resolve_loose_disk_path(rel_p, allow_empty=True)
                self.dep_graph.clear_asset(rel_p)
                if full_changed.byte_length() > 0:
                    self.dep_graph.scan_asset_dependencies(full_changed, rel_p)
                dep_graph_dirty = True
            if not reloaded_set.get(rel_p, False):
                reloaded_set[rel_p] = True
                if alt_p.byte_length() > 0:
                    reloaded_set[alt_p] = True
                if self.async_pool_addr != 0:
                    _ = self._enqueue_hot_reload_async(rel_p, self.async_pool_addr)
                elif self._hot_reload_path(rel_p):
                    work_done += 1
            var dependents = self.dep_graph.dependents_of(rel_p)
            for di in range(len(dependents)):
                var dep_rel = dependents[di]
                var dep_alt = Self._assets_prefix_alt(dep_rel)
                if not reloaded_set.get(dep_rel, False):
                    reloaded_set[dep_rel] = True
                    if dep_alt.byte_length() > 0:
                        reloaded_set[dep_alt] = True
                    if self.async_pool_addr != 0:
                        _ = self._enqueue_hot_reload_async(dep_rel, self.async_pool_addr)
                    elif self._hot_reload_path(dep_rel):
                        work_done += 1
        # If an attached pool executed hot-reloads inline (0 workers), harvest them on the same tick.
        if self.async_pool_addr != 0 and len(self.pending_hot_reloads) > 0:
            ref attached_pool2 = Pointer[JobPool, MutAnyOrigin](
                unsafe_from_address=self.async_pool_addr
            )[unsafe_offset=0]
            work_done += self.poll_async_loads(attached_pool2)
        for del_p_raw in deleted:
            var norm_d = normalize_asset_rel_path(del_p_raw)
            var del_p = norm_d[1] if (norm_d[0] and norm_d[1].byte_length() > 0) else del_p_raw
            var del_alt = Self._assets_prefix_alt(del_p)
            # Invalidate all transitive dependents of the deleted asset before clearing its edges (#068).
            var del_dependents = self.dep_graph.dependents_of(del_p)
            for di in range(len(del_dependents)):
                var dep_rel = del_dependents[di]
                var dep_alt = Self._assets_prefix_alt(dep_rel)
                if not reloaded_set.get(dep_rel, False):
                    reloaded_set[dep_rel] = True
                    if dep_alt.byte_length() > 0:
                        reloaded_set[dep_alt] = True
                    if self.async_pool_addr != 0:
                        _ = self._enqueue_hot_reload_async(dep_rel, self.async_pool_addr)
                    elif self._hot_reload_path(dep_rel) or (
                        dep_alt.byte_length() > 0 and self._hot_reload_path(dep_alt)
                    ):
                        work_done += 1
            self.dep_graph.clear_asset(del_p)
            if del_alt.byte_length() > 0:
                self.dep_graph.clear_asset(del_alt)
            dep_graph_dirty = True
            var del_keys = List[String]()
            for item in self.loose_uuid_to_rel.items():
                if item.value == del_p or (del_alt.byte_length() > 0 and item.value == del_alt):
                    del_keys.append(item.key)
            for dk in del_keys:
                _ = self.loose_uuid_to_rel.pop(dk, String())
        if self.async_pool_addr != 0 and len(self.pending_hot_reloads) > 0:
            ref attached_pool3 = Pointer[JobPool, MutAnyOrigin](
                unsafe_from_address=self.async_pool_addr
            )[unsafe_offset=0]
            work_done += self.poll_async_loads(attached_pool3)
        if dep_graph_dirty:
            _ = self.persist_dep_graph()
        _ = self.watcher.consume_overflow_resync()

        # 3. Enforce global cross-pool LRU memory ceiling across all 6 pools
        _ = self.enforce_lru_budget()

        # 4. Flush any queued GPU VRAM mip demotions directly into the attached live Vulkan renderer
        if self.renderer_ptr != 0 and len(self.pending_vram_mip_releases) > 0:
            work_done += self.flush_pending_vram_mip_releases_to_renderer()

        return work_done

    def total_cpu_live_bytes(self) -> Int:
        return (
            self.meshes.cpu_live_bytes
            + self.textures.cpu_live_bytes
            + self.hdrs.cpu_live_bytes
            + self.fonts.cpu_live_bytes
            + self.audios.cpu_live_bytes
            + self.raws.cpu_live_bytes
        )

    def total_vram_live_bytes(self) -> Int:
        return (
            self.meshes.vram_live_bytes
            + self.textures.vram_live_bytes
            + self.hdrs.vram_live_bytes
            + self.fonts.vram_live_bytes
            + self.audios.vram_live_bytes
            + self.raws.vram_live_bytes
        )

    def total_resident_bytes(self) -> Int:
        return (
            self.meshes.live_bytes
            + self.textures.live_bytes
            + self.hdrs.live_bytes
            + self.fonts.live_bytes
            + self.audios.live_bytes
            + self.raws.live_bytes
        )
