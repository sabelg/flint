"""Modular Staging Ring, Frame Data Structs, Camera Math & PSO Cache Path (`aaa_pass_staging.mojo`).

Extracted from `aaa_renderer.mojo` to decompose `FlintAaaVulkanRenderer` into clean,
cohesive pass modules while preserving 100% backward-compatible re-exports.
"""
from std.ffi import external_call
from flint.core.math import Vec3
from flint.core.transform import Mat4
from flint.platform.os import env_now, make_dirs
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import VulkanGpu, VulkanImage
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.aaa_visbuffer import (
    AAA_PUSH_WORDS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_POST_SCRATCH,
)
from flint.assets.meshlet import CookedMeshEntry
from flint.render.material_graph import VatCrowdClipDesc

comptime FRAMES_IN_FLIGHT: Int = 2
comptime AAA_UI_PRIM_REGION_WORDS: Int = 32768 * 16  # 32768 GpuUiPrim (64 bytes = 2 MiB) per frame in flight
# Per-slot timestamp query range: 64 per-pass queries + 1 whole-frame TOP/BOTTOM pair.
comptime AAA_QUERY_SLOT_STRIDE: Int = 66
comptime AAA_QUERY_FRAME_PAIR: Int = 64
comptime _AAA_STAGE_ALL_COMMANDS: Int = 0x10000
comptime _AAA_ACCESS_MEMORY_READ_WRITE: Int = 0x18000

# Lifted GI Surface-Cache production-scale caps (previously 1,024 instances & 4,096 tris/mesh)
comptime AAA_SURFCACHE_MAX_INSTANCES: Int = 4096
comptime AAA_SURFCACHE_MAX_MESH_TRIS: Int = 65536
comptime AAA_SURFCACHE_DEFAULT_TRIS: Int = 524288
comptime AAA_SURFCACHE_SMALL_TRI_BUCKET: Int = 2048


@always_inline
def zero_push_scratch(mut push: List[UInt32]):
    """Resets a preallocated 16-word push-constant scratch buffer with zero heap allocations."""
    if len(push) != AAA_PUSH_WORDS:
        push.resize(AAA_PUSH_WORDS, UInt32(0))
    for i in range(AAA_PUSH_WORDS):
        push[i] = UInt32(0)


def resolve_pso_cache_path(override_path: String = "") -> String:
    """Resolves the Vulkan PSO cache path in priority order:
      1. Explicit `override_path` (if non-empty)
      2. `FLINT_PSO_CACHE_PATH` environment variable
      3. `$XDG_CACHE_HOME/flint/vk_pso.cache` (if `XDG_CACHE_HOME` is set)
      4. `build/vk_pso.cache` fallback.
    """
    if override_path.byte_length() > 0:
        return override_path
    var env_p = env_now("FLINT_PSO_CACHE_PATH")
    if env_p.byte_length() > 0:
        return env_p
    var xdg = env_now("XDG_CACHE_HOME")
    if xdg.byte_length() > 0:
        if xdg.as_bytes()[xdg.byte_length() - 1] == 47:  # '/'
            return xdg + "flint/vk_pso.cache"
        return xdg + "/flint/vk_pso.cache"
    return "build/vk_pso.cache"


def ensure_parent_dir_for_file(path: String):
    """Creates parent directories for `path` (if any `/` separator exists)."""
    var n = path.byte_length()
    var last_slash = -1
    var bytes = path.as_bytes()
    for i in range(n - 1, -1, -1):
        if bytes[i] == 47:  # '/'
            last_slash = i
            break
    if last_slash > 0:
        var dir_bytes = List[UInt8](capacity=last_slash)
        for i in range(last_slash):
            dir_bytes.append(bytes[i])
        _ = make_dirs(String(unsafe_from_utf8=dir_bytes))


def aaa_pack_scrgb_rgba16f_shader() -> List[UInt32]:
    """Packs resolved linear Rec.709 HDR (`BIND_AAA_HDR_OUT`) into `8`-byte/pixel `R16G16B16A16_SFLOAT` (`RGBA16F`)
    Extended Linear scRGB (`1.0 = 80 nits`, `paper_white_nits / 80.0 = 2.5375`) inside `BIND_AAA_POST_SCRATCH`.
    Push[0]=out_w, Push[1]=out_h, Push[2]=out_scrgb_word_off, Push[3]=scrgb_scale_f32.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var dst_w = s.push_word(0)
    var dst_h = s.push_word(1)
    var out_off = s.push_word(2)
    var sc_scale = s.push_float(3)
    s.return_if(s.logical_or(s.uge(dx, dst_w), s.uge(dy, dst_h)))

    var dst_pix = s.iadd(s.imul(dy, dst_w), dx)
    var h_base = s.imul(dst_pix, s.uint(8))
    var r_lin = s.fmul(s.load_float(b_hdr, h_base), sc_scale)
    var g_lin = s.fmul(s.load_float(b_hdr, s.iadd(h_base, s.uint(1))), sc_scale)
    var b_lin = s.fmul(s.load_float(b_hdr, s.iadd(h_base, s.uint(2))), sc_scale)

    var w0 = s.pack_f16x2(r_lin, g_lin)
    var w1 = s.pack_f16x2(b_lin, s.float(1.0))
    var dst_word = s.iadd(out_off, s.imul(dst_pix, s.uint(2)))
    s.store_word(b_post, dst_word, w0)
    s.store_word(b_post, s.iadd(dst_word, s.uint(1)), w1)
    return s.finish()


struct AaaDrawInstance(Copyable, Movable):
    var mesh_id: Int
    var world_mat: Mat4
    var prev_world_mat: Mat4
    var material_override: Int
    var uniform_scale: Float32
    var batched: Bool
    var flvm_page_slot: Int
    var tint_rgb_u24: UInt32

    def __init__(
        out self,
        mesh_id: Int,
        world_mat: Mat4,
        prev_world_mat: Mat4 = Mat4(),
        material_override: Int = -1,
        uniform_scale: Float32 = 1.0,
        has_prev: Bool = False,
        batched: Bool = False,
        flvm_page_slot: Int = -1,
        tint_rgb_u24: UInt32 = UInt32(0),
    ):
        self.batched = batched
        self.flvm_page_slot = flvm_page_slot
        self.tint_rgb_u24 = tint_rgb_u24
        self.mesh_id = mesh_id
        self.world_mat = world_mat.copy()
        self.prev_world_mat = prev_world_mat.copy() if has_prev else world_mat.copy()
        self.material_override = material_override
        self.uniform_scale = max(Float32(0.001), uniform_scale)


@fieldwise_init
struct _InstancedVisDraw(Copyable, Movable):
    var first_instance: Int
    var instance_count: Int
    var first_meshlet: Int
    var meshlet_count: Int


def _mat4_mul_col_major(a: List[Float32], b: List[Float32]) -> List[Float32]:
    var out = List[Float32](length=16, fill=0.0)
    for col in range(4):
        for row in range(4):
            var s = Float32(0.0)
            for k in range(4):
                s += a[k * 4 + row] * b[col * 4 + k]
            out[col * 4 + row] = s
    return out^


def aaa_camera_basis(fwd: Vec3) -> Tuple[Vec3, Vec3]:
    """Camera `(right, up)` for a unit `fwd`, matching `flint.camera.rig._look_rotation`."""
    var r0 = Vec3(0.0, 1.0, 0.0).cross(fwd)
    if r0.length_squared() < Float32(1.0e-6):
        r0 = Vec3(1.0, 0.0, 0.0).cross(fwd)
    r0 = r0.normalized()
    var u0 = fwd.cross(r0).normalized()
    return (r0, u0)


def _build_camera_view_col_major(eye: Vec3, fwd: Vec3, right: Vec3, up: Vec3) -> List[Float32]:
    """Left-handed camera view matrix (`+X = right, +Y = up, +Z = fwd`)."""
    var m = List[Float32](length=16, fill=0.0)
    m[0] = right.x; m[4] = right.y; m[8] = right.z;  m[12] = -right.dot(eye)
    m[1] = up.x;    m[5] = up.y;    m[9] = up.z;     m[13] = -up.dot(eye)
    m[2] = fwd.x;   m[6] = fwd.y;   m[10] = fwd.z;   m[14] = -fwd.dot(eye)
    m[3] = 0.0;     m[7] = 0.0;     m[11] = 0.0;     m[15] = Float32(1.0)
    return m^


struct AaaSkinnedMeshEntry(Copyable, Movable):
    var mesh_entry: CookedMeshEntry
    var skin_bind_first_slot: Int
    var vertex_count: Int
    var bone_count: Int
    var bone_palette_offset: Int
    var morph_count: Int
    var morph_weight_first_slot: Int
    var morph_delta_first_slot: Int

    def __init__(out self):
        self.mesh_entry = CookedMeshEntry()
        self.mesh_entry.mesh_id = -1
        self.skin_bind_first_slot = 0
        self.vertex_count = 0
        self.bone_count = 0
        self.bone_palette_offset = 0
        self.morph_count = 0
        self.morph_weight_first_slot = 0
        self.morph_delta_first_slot = 0


struct AaaUploadedModel(Movable):
    """Turnkey GPU residency handle returned by `upload_native_model(model)` (`V19`)."""
    var mesh_entries: List[CookedMeshEntry]
    var skinned_entries: List[AaaSkinnedMeshEntry]
    var material_ids: List[Int]
    var albedo_bindless_slots: List[Int]
    var normal_bindless_slots: List[Int]
    var orm_bindless_slots: List[Int]
    var emissive_bindless_slots: List[Int]

    def __init__(out self):
        self.mesh_entries = List[CookedMeshEntry]()
        self.skinned_entries = List[AaaSkinnedMeshEntry]()
        self.material_ids = List[Int]()
        self.albedo_bindless_slots = List[Int]()
        self.normal_bindless_slots = List[Int]()
        self.orm_bindless_slots = List[Int]()
        self.emissive_bindless_slots = List[Int]()


comptime UploadedModelSlots = AaaUploadedModel


@fieldwise_init
struct _VatRegisteredClip(Copyable, Movable):
    var desc: VatCrowdClipDesc
    var material_id: Int
    var slot_mesh_entries: List[CookedMeshEntry]
    var slot_skin_bases: List[Int]
    var slot_last_norm_phase: List[Float32]

    def __init__(out self):
        self.desc = VatCrowdClipDesc()
        self.material_id = 0
        self.slot_mesh_entries = List[CookedMeshEntry]()
        self.slot_skin_bases = List[Int]()
        self.slot_last_norm_phase = List[Float32]()


@fieldwise_init
struct _VatDrawRequest(Copyable, Movable):
    var clip_id: Int
    var phase_sec: Float32
    var prev_phase_sec: Float32
    var world_mat: Mat4
    var prev_world_mat: Mat4
    var material_override: Int
    var uniform_scale: Float32
    var has_prev: Bool


@fieldwise_init
struct _VatEvalDispatch(Copyable, Movable):
    var clip_id: Int
    var mesh_id: Int
    var first_vertex: Int
    var vertex_count: Int
    var prev_pos_base_word: Int
    var cur_norm_time: Float32
    var prev_norm_time: Float32


@fieldwise_init
struct StagingSlice(Copyable, ImplicitlyCopyable, Movable):
    var slab_idx: Int  # -1 = primary slot buffer, >= 0 = overflow_slabs[slot][slab_idx]
    var offset: Int
    var cpu_address: Int
    var size: Int

    def __init__(out self):
        self.slab_idx = -1
        self.offset = 0
        self.cpu_address = 0
        self.size = 0


struct LinearStagingRing(Movable):
    """Per-frame fence-synced host-visible linear upload ring with overflow slabs (zero memcpy of prior slices)."""
    var slot_buffers: List[GpuBuffer]
    var slot_offsets: List[Int]
    var overflow_slabs: List[List[GpuBuffer]]
    var slot_capacity: Int

    def __init__(out self):
        self.slot_buffers = List[GpuBuffer]()
        self.slot_offsets = List[Int]()
        self.overflow_slabs = List[List[GpuBuffer]]()
        self.slot_capacity = 0

    def init(mut self, mut vk: VulkanGpu, initial_slot_bytes: Int = 8 * 1024 * 1024) -> Bool:
        self.shutdown(vk)
        self.slot_capacity = max(65536, (initial_slot_bytes + 4095) & ~4095)
        for _ in range(FRAMES_IN_FLIGHT):
            var sb = vk.create_buffer(self.slot_capacity, local=True)
            if sb.vk_buffer == 0 or sb.cpu_address == 0:
                self.shutdown(vk)
                return False
            self.slot_buffers.append(sb^)
            self.slot_offsets.append(0)
            self.overflow_slabs.append(List[GpuBuffer]())
        return True

    def reset_slot(mut self, mut vk: VulkanGpu, slot: Int):
        """Reclaims `slot` after caller waits on `frame_fences[slot]`."""
        if slot < 0 or slot >= len(self.slot_offsets):
            return
        self.slot_offsets[slot] = 0
        ref slabs = self.overflow_slabs[slot]
        for i in range(len(slabs)):
            if slabs[i].size > 0:
                vk.destroy_buffer(slabs[i])
        slabs.clear()

    def alloc(mut self, mut vk: VulkanGpu, slot: Int, byte_size: Int, align: Int = 256) -> StagingSlice:
        """Allocates `byte_size` in `slot`'s staging ring (or a fresh overflow slab; never reallocates/memcpy prior slices)."""
        if byte_size <= 0 or slot < 0 or slot >= len(self.slot_buffers):
            return StagingSlice()
        var eff_align = max(16, align)
        var cur = (self.slot_offsets[slot] + eff_align - 1) & ~(eff_align - 1)
        if cur + byte_size <= self.slot_buffers[slot].size:
            self.slot_offsets[slot] = cur + byte_size
            return StagingSlice(-1, cur, self.slot_buffers[slot].cpu_address + cur, byte_size)
        var slab_bytes = max(self.slot_capacity, (byte_size + 4095) & ~4095)
        var ov = vk.create_buffer(slab_bytes, local=True)
        if ov.vk_buffer == 0 or ov.cpu_address == 0:
            return StagingSlice()
        var s_idx = len(self.overflow_slabs[slot])
        var addr = ov.cpu_address
        self.overflow_slabs[slot].append(ov^)
        return StagingSlice(s_idx, 0, addr, byte_size)

    def stage_bytes(mut self, mut vk: VulkanGpu, slot: Int, src_ptr: Int, byte_size: Int, align: Int = 256) -> StagingSlice:
        var sl = self.alloc(vk, slot, byte_size, align)
        if sl.cpu_address != 0 and src_ptr != 0 and byte_size > 0:
            _ = external_call["memcpy", Int](sl.cpu_address, src_ptr, byte_size)
        return sl

    def record_copy(
        self,
        mut vk: VulkanGpu,
        cmd_slot: Int,
        ring_slot: Int,
        slice: StagingSlice,
        dst: GpuBuffer,
        dst_offset: Int,
        byte_size: Int = -1,
    ):
        var sz = byte_size if byte_size >= 0 else slice.size
        if sz <= 0 or slice.cpu_address == 0:
            return
        if slice.slab_idx < 0:
            vk.copy_buffer(cmd_slot, self.slot_buffers[ring_slot], slice.offset, dst, dst_offset, sz)
        else:
            vk.copy_buffer(cmd_slot, self.overflow_slabs[ring_slot][slice.slab_idx], slice.offset, dst, dst_offset, sz)

    def upload_to_image_mip(
        self,
        mut vk: VulkanGpu,
        cmd_slot: Int,
        ring_slot: Int,
        slice: StagingSlice,
        img: VulkanImage,
        mip_level: Int,
        mip_w: Int,
        mip_h: Int,
    ):
        if slice.size <= 0 or slice.cpu_address == 0:
            return
        if slice.slab_idx < 0:
            vk.upload_image_mip(cmd_slot, img, self.slot_buffers[ring_slot], slice.offset, mip_level, mip_w, mip_h)
        else:
            vk.upload_image_mip(
                cmd_slot, img, self.overflow_slabs[ring_slot][slice.slab_idx], slice.offset, mip_level, mip_w, mip_h
            )

    def upload_to_image_subregion(
        self,
        mut vk: VulkanGpu,
        cmd_slot: Int,
        ring_slot: Int,
        slice: StagingSlice,
        img: VulkanImage,
        offset_x: Int,
        offset_y: Int,
        width: Int,
        height: Int,
        mip_level: Int = 0,
    ):
        if slice.size <= 0 or slice.cpu_address == 0:
            return
        if slice.slab_idx < 0:
            vk.upload_image_subregion(
                cmd_slot, img, self.slot_buffers[ring_slot], slice.offset, offset_x, offset_y, width, height, mip_level
            )
        else:
            vk.upload_image_subregion(
                cmd_slot,
                img,
                self.overflow_slabs[ring_slot][slice.slab_idx],
                slice.offset,
                offset_x,
                offset_y,
                width,
                height,
                mip_level,
            )

    def shutdown(mut self, mut vk: VulkanGpu):
        for i in range(len(self.overflow_slabs)):
            for j in range(len(self.overflow_slabs[i])):
                if self.overflow_slabs[i][j].size > 0:
                    vk.destroy_buffer(self.overflow_slabs[i][j])
            self.overflow_slabs[i].clear()
        self.overflow_slabs.clear()
        for i in range(len(self.slot_buffers)):
            if self.slot_buffers[i].size > 0:
                vk.destroy_buffer(self.slot_buffers[i])
        self.slot_buffers.clear()
        self.slot_offsets.clear()
        self.slot_capacity = 0


@fieldwise_init
struct StagingTransferTicket(Copyable, ImplicitlyCopyable, Movable):
    """Timeline-fenced non-blocking staging transfer retirement token (zero forced `vk.wait` stalls)."""
    var slot: Int
    var timeline_value: UInt64
    var byte_size: Int


struct AsyncStagingRingTracker(Copyable, Movable):
    """Tracks in-flight timeline-fenced staging uploads and retires completed slices non-blockingly."""
    var pending: List[StagingTransferTicket]
    var completed_bytes: Int
    var active_bytes: Int

    def __init__(out self):
        self.pending = List[StagingTransferTicket]()
        self.completed_bytes = 0
        self.active_bytes = 0

    def enqueue(mut self, slot: Int, timeline_value: UInt64, byte_size: Int):
        self.pending.append(StagingTransferTicket(slot, timeline_value, max(0, byte_size)))
        self.active_bytes += max(0, byte_size)

    def retire_up_to(mut self, completed_timeline_value: UInt64) -> Int:
        """Retires all tickets with `timeline_value <= completed_timeline_value` without blocking."""
        var retired = 0
        var i = 0
        while i < len(self.pending):
            if self.pending[i].timeline_value <= completed_timeline_value:
                var sz = self.pending[i].byte_size
                self.active_bytes = max(0, self.active_bytes - sz)
                self.completed_bytes += sz
                _ = self.pending.pop(i)
                retired += 1
            else:
                i += 1
        return retired


@fieldwise_init
struct AaaSurfaceShaderEntry(Copyable, Movable):
    var name: String
    var pipe: Int
    var spv: List[UInt32]
