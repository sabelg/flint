"""Flint v5 Wave 1B Regression Suite: Vulkan & SPIR-V P0/P1 Spec Correctness (`test_flint_v5_vulkan_spec.mojo`).

Verifies all Wave 1B fixes end-to-end (both CPU/SPIR-V structural checks and real Vulkan GPU execution):
  1. Scoped scratch `VulkanGpu.mark()` / `reset_to()` & `get_format_optimal_features()` non-clobbering.
  2. `bufferImageGranularity` query, linear-buffer vs optimal-image `VulkanMemBlock` slab separation,
     alignment compliance, and empty slab eviction (retaining at most 1 warm slab per bucket).
  3. `descriptorBindingStorageImageUpdateAfterBind` feature query & gated `create_aaa_layouts` flags.
  4. SPIR-V barrier semantics `264` (`0x108 = AcquireRelease | WorkgroupMemory`), validator rejection of
     `CrossWorkgroupMemory` (`0x200`) on `OpControlBarrier` / `OpMemoryBarrier` in Vulkan Shader modules,
     and real GPU `VkSpecializationInfo` (`OpSpecConstant`) specialization changing compute output.
  5. Phase 1 Hi-Z `prev_view_proj` depth comparison under backward camera motion, `_grow_storage_buffer()`
     cleanly retiring `pending_slot` and resetting `staging_ring` slots, and `swapchain_out_of_date` state.
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.core.transform import Quat, trs
from flint.platform.os import read_bytes
from flint.platform.wayland import WaylandWindow
from flint.render.sota_geometry_cull import SOTA_HIZ_HEADER_WORDS
from flint.platform.vulkan import (
    ACCESS_HOST_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    BUFFER_USAGE,
    FORMAT_B8G8R8A8_UNORM,
    FORMAT_R8G8B8A8_UNORM,
    IMAGE_USAGE_SAMPLED,
    IMAGE_USAGE_TRANSFER_TARGET,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    PIPELINE_TRANSFER,
    VK_SUBALLOC_UNIT_BYTES,
    VK_SUBALLOC_BLOCK_BYTES,
    VK_SUBALLOC_DEDICATED_THRESHOLD,
    VkSpecConstant,
    VulkanGpu,
    _vk_block_ptr,
    _vk_ctrl_ptr,
    call3,
    get32,
    put32,
)
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_gi_svgf import aaa_tile_classify_shader
from flint.render.aaa_gpu_particles import gpu_particle_tile_composite_shader
from flint.render.aaa_post_tsr import aaa_motion_blur_shader
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_visbuffer import (
    AAA_MAX_BINDLESS,
    BIND_AAA_MATERIALS,
    BIND_AAA_POST_SCRATCH,
    meshlet_cull_shader,
)
from flint.render.material_graph import (
    MAT_DOMAIN_CLEARCOAT,
    MAT_DOMAIN_STANDARD_PBR,
    StandardPbrMaterialNode,
    compile_surface_material_shader,
    surface_material_spec_constants,
)
from flint.render.shader_dsl import ShaderDsl
from flint.render.spirv import (
    AaaSpirvModule,
    MODEL_GL_COMPUTE,
    OP_CONSTANT,
    OP_CONTROL_BARRIER,
    OP_MEMORY_BARRIER,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.ui_overlay import aaa_ui_overlay_shader


def _extract_barrier_semantics(words: List[UInt32]) -> List[UInt32]:
    """Extracts the constant `UInt32` Memory Semantics values used by all barrier ops in a SPIR-V stream."""
    var consts = List[UInt32](length=Int(words[3]), fill=0)
    var sems = List[UInt32]()
    var pos = 5
    while pos < len(words):
        var h = words[pos]
        var wc = Int(h >> 16)
        var op = h & 0xFFFF
        if op == OP_CONSTANT and wc == 4:
            var rid = Int(words[pos + 2])
            if rid > 0 and rid < len(consts):
                consts[rid] = words[pos + 3]
        elif op == OP_CONTROL_BARRIER and wc >= 4:
            var sid = Int(words[pos + 3])
            if sid > 0 and sid < len(consts):
                sems.append(consts[sid])
        elif op == OP_MEMORY_BARRIER and wc >= 3:
            var sid = Int(words[pos + 2])
            if sid > 0 and sid < len(consts):
                sems.append(consts[sid])
        pos += wc
    return sems^


def test_spirv_barrier_semantics_and_validator() raises:
    # 1. AaaSpirvModule.workgroup_barrier() must emit 264 (0x108 = AcquireRelease | WorkgroupMemory), never 776 (0x308)
    var m_ok = AaaSpirvModule(MODEL_GL_COMPUTE, 8, 8, 4)
    m_ok.workgroup_barrier()
    var spv_ok = m_ok.finish()
    var rep_ok = validate_spirv_module(spv_ok)
    assert_true(rep_ok.valid, "workgroup_barrier() module must validate cleanly")
    var sems_ok = _extract_barrier_semantics(spv_ok)
    assert_equal(len(sems_ok), 1)
    assert_equal(sems_ok[0], UInt32(264))

    # 2. ShaderDsl.memory_barrier() default must emit 264 (0x108)
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=4)
    dsl.workgroup_barrier()
    dsl.memory_barrier()
    var spv_dsl = dsl.finish()
    var rep_dsl = validate_spirv_module(spv_dsl)
    assert_true(rep_dsl.valid, "ShaderDsl barrier module must validate cleanly")
    var sems_dsl = _extract_barrier_semantics(spv_dsl)
    assert_equal(len(sems_dsl), 2)
    assert_equal(sems_dsl[0], UInt32(264))
    assert_equal(sems_dsl[1], UInt32(264))

    # 3. Validator must REJECT CrossWorkgroupMemory (0x200) on Workgroup-scoped OpControlBarrier (776 = 0x308)
    var m_bad_ctrl = AaaSpirvModule(MODEL_GL_COMPUTE, 8, 8, 4)
    m_bad_ctrl.control_barrier(2, 2, 776)
    var rep_bad_ctrl = validate_spirv_module(m_bad_ctrl.finish())
    assert_false(rep_bad_ctrl.valid, "validator must reject CrossWorkgroupMemory (776) on OpControlBarrier")
    assert_true(len(rep_bad_ctrl.errors) > 0)

    # 4. Validator must REJECT CrossWorkgroupMemory (0x200) on Workgroup-scoped OpMemoryBarrier
    var m_bad_mem = AaaSpirvModule(MODEL_GL_COMPUTE, 8, 8, 4)
    m_bad_mem.memory_barrier(2, 0x208)
    var rep_bad_mem = validate_spirv_module(m_bad_mem.finish())
    assert_false(rep_bad_mem.valid, "validator must reject CrossWorkgroupMemory (0x208) on OpMemoryBarrier")
    assert_true(len(rep_bad_mem.errors) > 0)

    # 5. Built-in shaders that emit barriers and meshlet_cull_shader must all validate cleanly
    assert_true(validate_spirv_module(aaa_ui_overlay_shader()).valid, "aaa_ui_overlay_shader valid")
    assert_true(validate_spirv_module(aaa_tile_classify_shader()).valid, "aaa_tile_classify_shader valid")
    assert_true(validate_spirv_module(aaa_motion_blur_shader()).valid, "aaa_motion_blur_shader valid")
    assert_true(validate_spirv_module(gpu_particle_tile_composite_shader()).valid, "gpu_particle_tile_composite_shader valid")
    assert_true(validate_spirv_module(meshlet_cull_shader()).valid, "meshlet_cull_shader valid")
    print("  [PASS] SPIR-V barrier semantics (264) & CrossWorkgroupMemory rejection")


def test_scoped_scratch_mark_and_reset() raises:
    var vk = VulkanGpu()
    if not vk.initialize(validate=False, need_discrete=False):
        print("  [SKIP] No Vulkan GPU for scratch/slab/spec GPU tests")
        return

    # Outer scratch allocation must survive nested mark()/reset_to() AND get_format_optimal_features()
    vk.rewind()
    var caps = vk.scratch(52)
    put32(caps + 0, UInt32(0x11223344))
    put32(caps + 40, UInt32(0x00000001))  # currentTransform sentinel
    put32(caps + 44, UInt32(0x00000003))  # supportedCompositeAlpha sentinel
    var outer_used = vk.arena_used

    var saved = vk.mark()
    var inner = vk.scratch(128)
    put32(inner, UInt32(0xDEADBEEF))
    assert_true(vk.arena_used > outer_used)
    vk.reset_to(saved)
    assert_equal(vk.arena_used, outer_used)

    # Leaf helper must NOT clobber outer scratch memory!
    _ = vk.get_format_optimal_features(FORMAT_B8G8R8A8_UNORM)
    assert_equal(vk.arena_used, outer_used)
    assert_equal(get32(caps + 0), UInt32(0x11223344))
    assert_equal(get32(caps + 40), UInt32(0x00000001))
    assert_equal(get32(caps + 44), UInt32(0x00000003))

    # Overflow slab mark/reset must free only inner overflow allocations
    var m2 = vk.mark()
    var big_ov = vk.scratch(600 * 1024)
    assert_true(big_ov != 0)
    assert_equal(len(vk.overflow_slabs), 1)
    vk.reset_to(m2)
    assert_equal(len(vk.overflow_slabs), 0)
    assert_equal(get32(caps + 40), UInt32(0x00000001))

    vk.close()
    print("  [PASS] Scoped scratch mark()/reset_to() & get_format_optimal_features()")


def test_slab_separation_granularity_and_eviction() raises:
    var vk = VulkanGpu()
    if not vk.initialize(validate=False, need_discrete=False):
        print("  [SKIP] No Vulkan GPU for slab tests")
        return

    assert_true(vk.buffer_image_granularity >= 1, "bufferImageGranularity must be queried and >= 1")
    assert_false(vk.swapchain_out_of_date, "swapchain_out_of_date starts False")

    # Allocate a device-local linear buffer and an optimal-tiled 2D image: they must NEVER share a slab!
    var lin_buf = vk.create_buffer_device_local(65536, usage=BUFFER_USAGE, bda=False)
    var opt_img = vk.create_image_2d(128, 128, FORMAT_R8G8B8A8_UNORM, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED)
    assert_true(lin_buf.vk_buffer != 0 and opt_img.image != 0)

    if lin_buf.vk_suballoc_block >= 0 and opt_img.suballoc_block >= 0:
        assert_true(
            lin_buf.vk_suballoc_block != opt_img.suballoc_block,
            "linear buffer and optimal-tiling image must NEVER share a VulkanMemBlock slab",
        )
        ref blocks = _vk_ctrl_ptr(vk.ctrl_ptr)[unsafe_offset=0].mem_blocks
        ref blk_lin = _vk_block_ptr(blocks[lin_buf.vk_suballoc_block])[unsafe_offset=0]
        ref blk_opt = _vk_block_ptr(blocks[opt_img.suballoc_block])[unsafe_offset=0]
        assert_false(blk_lin.is_optimal_image, "linear buffer slab must have is_optimal_image == False")
        assert_true(blk_opt.is_optimal_image, "optimal image slab must have is_optimal_image == True")
        var req_unit = max(VK_SUBALLOC_UNIT_BYTES, vk.buffer_image_granularity)
        if req_unit <= 1024 * 1024:
            assert_equal(opt_img.memory_offset % req_unit, 0)

    vk.destroy_buffer(lin_buf)
    vk.destroy_image(opt_img)

    # Use allocations that fit a slab and exceed its capacity in aggregate.
    # Larger requests use dedicated memory and never exercise eviction.
    comptime chunk = VK_SUBALLOC_BLOCK_BYTES * 3 // 8
    comptime assert chunk <= VK_SUBALLOC_DEDICATED_THRESHOLD
    var baseline_blocks = vk.suballoc_block_count()
    var b0 = vk.create_buffer_device_local(chunk, usage=BUFFER_USAGE, bda=False)
    var b1 = vk.create_buffer_device_local(chunk, usage=BUFFER_USAGE, bda=False)
    var b2 = vk.create_buffer_device_local(chunk, usage=BUFFER_USAGE, bda=False)
    var b3 = vk.create_buffer_device_local(chunk, usage=BUFFER_USAGE, bda=False)
    var peak_blocks = vk.suballoc_block_count()
    assert_true(b0.vk_suballoc_block >= 0 and b1.vk_suballoc_block >= 0
                and b2.vk_suballoc_block >= 0 and b3.vk_suballoc_block >= 0,
                "eviction probe must exercise suballocated buffers")
    assert_true(peak_blocks > baseline_blocks, "four buffers must grow the linear slab pool")

    vk.destroy_buffer(b0)
    vk.destroy_buffer(b1)
    vk.destroy_buffer(b2)
    vk.destroy_buffer(b3)
    assert_equal(vk.suballoc_live_count(), 0)
    var after_blocks = vk.suballoc_block_count()
    assert_true(after_blocks < peak_blocks, "empty excess slabs must be evicted back to driver")

    # Count empty slabs per bucket: must be <= 1 for every bucket!
    ref blocks = _vk_ctrl_ptr(vk.ctrl_ptr)[unsafe_offset=0].mem_blocks
    var empty_linear_non_bda = 0
    for addr in blocks:
        if addr != 0:
            ref blk = _vk_block_ptr(addr)[unsafe_offset=0]
            if blk.live_allocs == 0 and (not blk.is_optimal_image) and (not blk.bda):
                empty_linear_non_bda += 1
    assert_true(empty_linear_non_bda <= 1, "at most 1 warm empty slab per bucket")

    vk.close()
    print("  [PASS] bufferImageGranularity, linear/optimal slab separation & empty slab eviction")


def test_gpu_spec_constants_and_uab_layout() raises:
    var vk = VulkanGpu()
    if not vk.initialize(validate=False, need_discrete=False):
        print("  [SKIP] No Vulkan GPU for VkSpecializationInfo test")
        return
    if not vk.has_descriptor_indexing:
        vk.close()
        print("  [SKIP] GPU lacks descriptor indexing")
        return

    assert_true(vk.allocate_command_buffers(1))
    var layouts = vk.create_aaa_layouts(
        storage_count=16,
        single_sampler_count=3,
        max_bindless_textures=AAA_MAX_BINDLESS,
        has_tlas=False,
        push_bytes=64,
        storage_image_count=1,
    )
    var dsl = layouts[0]
    var pipe_layout = layouts[1]
    assert_true(dsl != 0 and pipe_layout != 0, "create_aaa_layouts with storage image must succeed")

    var pool_set = vk.allocate_aaa_descriptor_set(dsl, 16, 3, AAA_MAX_BINDLESS, False, storage_image_count=1)
    var pool = pool_set[0]
    var dset = pool_set[1]
    assert_true(pool != 0 and dset != 0)

    # Compile ONE SPIR-V binary with OpSpecConstant SpecId 0 (enable_clearcoat) and SpecId 1 (domain_override)
    var spv = compile_surface_material_shader(StandardPbrMaterialNode(enable_detail_layer=False))
    assert_true(validate_spirv_module(spv).valid, "surface material shader valid")

    var spec_no_cc = surface_material_spec_constants(enable_clearcoat=False, domain_override=MAT_DOMAIN_STANDARD_PBR)
    var spec_cc = surface_material_spec_constants(enable_clearcoat=True, domain_override=MAT_DOMAIN_CLEARCOAT)
    var pipe_a = vk.create_aaa_compute_pipeline(pipe_layout, spv, spec_constants=spec_no_cc)
    var pipe_b = vk.create_aaa_compute_pipeline(pipe_layout, spv, spec_constants=spec_cc)
    assert_true(pipe_a != 0 and pipe_b != 0, "both specialized compute pipelines must compile")

    # Material 0 has clearcoat = 0.25; Pipe A (enable_clearcoat=False, STANDARD) -> cc = 0.0;
    # Pipe B (enable_clearcoat=True, CLEARCOAT domain) -> cc = max(0.25, 0.5) = 0.5!
    var mat = AaaMaterial(Vec3(0.4, 0.5, 0.6), roughness=0.4, metallic=0.0)
    mat.clearcoat = Float32(0.25)
    var mat_words = List[UInt32]()
    mat.append_words(mat_words)

    var buf_mats = vk.create_buffer(4096, local=False, cpu_reads=True)
    var buf_out = vk.create_buffer(4096, local=False, cpu_reads=True)
    assert_true(buf_mats.cpu_address != 0 and buf_out.cpu_address != 0)
    _ = external_call["memset", Int](buf_mats.cpu_address, Int32(0), buf_mats.size)
    _ = external_call["memset", Int](buf_out.cpu_address, Int32(0), buf_out.size)
    for i in range(len(mat_words)):
        put32(buf_mats.cpu_address + i * 4, mat_words[i])

    vk.write_descriptor(dset, BIND_AAA_MATERIALS, buf_mats)
    vk.write_descriptor(dset, BIND_AAA_POST_SCRATCH, buf_out)

    # Dispatch Pipe A -> out_base = 0, Pipe B -> out_base = 8
    assert_true(vk.begin_commands(0))
    var push_a = List[UInt32](length=16, fill=0)
    push_a[0] = 1  # w
    push_a[1] = 1  # h
    push_a[2] = 0  # mat_id
    push_a[3] = 0  # time
    push_a[4] = 0  # out_base = word 0
    push_a[5] = bitcast[DType.uint32](Float32(1.0))
    vk.dispatch_aaa(0, pipe_a, pipe_layout, dset, push_a, 1, 1)

    var push_b = push_a.copy()
    push_b[4] = 8  # out_base = word 8
    vk.dispatch_aaa(0, pipe_b, pipe_layout, dset, push_b, 1, 1)

    vk.memory_barrier2(0, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_HOST, Int(ACCESS_HOST_READ))
    var f = vk.submit(0)
    assert_true(f != 0 and vk.wait(f))

    var cc_a = bitcast[DType.float32](get32(buf_out.cpu_address + 5 * 4))
    var cc_b = bitcast[DType.float32](get32(buf_out.cpu_address + (8 + 5) * 4))
    assert_true(abs(cc_a - Float32(0.0)) < Float32(1e-4), "SpecId 0=False must produce clearcoat == 0.0")
    assert_true(abs(cc_b - Float32(0.5)) < Float32(1e-4), "SpecId 1=MAT_DOMAIN_CLEARCOAT must produce clearcoat == 0.5")

    vk.destroy_buffer(buf_mats)
    vk.destroy_buffer(buf_out)
    vk.destroy_pipeline(pipe_a)
    vk.destroy_pipeline(pipe_b)
    _ = call3(vk.device_call("vkDestroyDescriptorPool"), vk.device, pool, 0)
    _ = call3(vk.device_call("vkDestroyPipelineLayout"), vk.device, pipe_layout, 0)
    _ = call3(vk.device_call("vkDestroyDescriptorSetLayout"), vk.device, dsl, 0)
    vk.close()
    print("  [PASS] VkSpecializationInfo GPU specialization & storage-image UAB layout")


def test_hiz_phase1_moving_camera_and_grow_storage_reset() raises:
    var ren = FlintAaaVulkanRenderer(width=128, height=128, tsr_scale=1.0, max_draws=4096, max_instances=256, env_cube_dim=16)
    if not ren.active:
        print("  [SKIP] No Vulkan GPU for renderer Hi-Z / grow tests")
        ren.shutdown()
        return

    var m_id = ren.add_material(AaaMaterial(base_color=Vec3(0.85, 0.25, 0.2), roughness=0.4, metallic=0.0))
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.2, 1.2, 1.2), bevel=0.02)
    var mesh_e = ren.add_mesh(mb^.finish(), m_id, build_lods=False)
    assert_true(mesh_e.mesh_id >= 0)

    # Frame 0: camera close at z = 3.0 looking at cube at origin (builds Hi-Z depth pyramid)
    ren.begin_frame(Vec3(0.0, 0.0, 3.0), Vec3(0.0, 0.0, 0.0), fov_y_deg=60.0)
    ren.draw_instance(mesh_e.mesh_id, trs(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)), material_override=m_id)
    assert_true(ren.render_frame(capture_readback=True))
    assert_true(ren.last_culled_meshlet_draws > 0, "Frame 0 must draw the visible cube")

    # Frame 1: pull camera backward to z = 6.0! With the old Phase 1 Hi-Z bug (comparing current vz
    # against previous-frame Hi-Z), pulling backward falsely occluded the cube in Phase 1.
    ren.begin_frame(Vec3(0.0, 0.0, 6.0), Vec3(0.0, 0.0, 0.0), fov_y_deg=60.0)
    ren.draw_instance(mesh_e.mesh_id, trs(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)), material_override=m_id)
    assert_true(ren.render_frame(capture_readback=True))
    assert_true(ren.last_culled_meshlet_draws > 0, "Frame 1 pulling camera backward must still draw the cube")

    # Deferred readback + _grow_storage_buffer() staging/pending_slot reset check:
    ren.deferred_readback = True
    ren.begin_frame(Vec3(0.0, 0.0, 6.0), Vec3(0.0, 0.0, 0.0), fov_y_deg=60.0)
    ren.draw_instance(mesh_e.mesh_id, trs(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)), material_override=m_id)
    assert_true(ren.render_frame(capture_readback=False))
    assert_true(ren.pending_slot >= 0, "deferred_readback should leave pending_slot armed")

    # Force _grow_storage_buffer on BIND_AAA_MATERIALS while pending_slot is active
    var big_need = ren.buf_materials.size + 65536
    assert_true(ren._grow_storage_buffer(big_need, BIND_AAA_MATERIALS, 0, False, True))
    assert_equal(ren.pending_slot, -1)

    # Subsequent frame must render and read back cleanly with zero dangling staging/pending state
    ren.deferred_readback = False
    ren.begin_frame(Vec3(0.0, 0.0, 6.0), Vec3(0.0, 0.0, 0.0), fov_y_deg=60.0)
    ren.draw_instance(mesh_e.mesh_id, trs(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)), material_override=m_id)
    assert_true(ren.render_frame(capture_readback=True))
    assert_true(ren.last_culled_meshlet_draws > 0)

    ren.shutdown()
    print("  [PASS] Phase 1 Hi-Z prev_view_proj depth check & _grow_storage_buffer reset")


def _read_self_rss_kb() -> Int:
    """Reads resident set size (KiB) from Linux `/proc/self/statm` (`field[1] * page_size`)."""
    var raw = read_bytes("/proc/self/statm")
    if len(raw) == 0:
        return 0
    var field = 0
    var pages = 0
    var in_num = False
    for i in range(len(raw)):
        var ch = Int(raw[i])
        if ch >= 48 and ch <= 57:
            if field == 1:
                pages = pages * 10 + (ch - 48)
            in_num = True
        else:
            if in_num:
                field += 1
                in_num = False
                if field > 1:
                    break
    var pg_sz = Int(external_call["sysconf", Int64](Int32(30)))  # _SC_PAGESIZE = 30 on Linux
    if pg_sz <= 0:
        pg_sz = 4096
    return (pages * pg_sz) // 1024


def test_multiframe_allocation_and_rss_stability() raises:
    # 1. Wayland frame-pacing & scratch-buffer preallocation hygiene check
    var wl = WaylandWindow()
    assert_true(len(wl.recv_buf) >= 4096, "WaylandWindow preallocates recv_buf")
    assert_true(len(wl.recv_iov) == 16 and len(wl.recv_msg) == 56, "WaylandWindow preallocates msghdr scratch")
    assert_false(wl.presents_on_gpu(), "Unattached WaylandWindow reports presents_on_gpu() == False")

    # 2. Multi-frame Vulkan steady-state allocation & RSS stability (zero steady-state slab/staging/heap leak)
    var ren = FlintAaaVulkanRenderer(width=128, height=128, tsr_scale=1.0, max_draws=4096, max_instances=256, env_cube_dim=16)
    if not ren.active:
        print("  [SKIP] No Vulkan GPU for multi-frame allocation / RSS stability test")
        ren.shutdown()
        return

    var m_id = ren.add_material(AaaMaterial(base_color=Vec3(0.7, 0.55, 0.35), roughness=0.45, metallic=0.1))
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.2, 1.2, 1.2), bevel=0.03)
    var mesh_e = ren.add_mesh(mb^.finish(), m_id, build_lods=False)
    assert_true(mesh_e.mesh_id >= 0)
    # V37 stores the pyramid in a single buffer. Only the legacy descriptor
    # needs a 1x1 image. Check the entire live allocation before the soak.
    assert_equal(len(ren.hiz_mip_views), 1)
    assert_true(ren.hiz_mip_views[0] != 0 and ren.hiz_img.width == 1 and ren.hiz_img.height == 1)
    assert_true(ren.sota_geom.active and ren.sota_geom.buf_hiz.vk_buffer != 0)
    assert_equal(ren.sota_geom.hiz_levels, 8)
    var offset_words = SOTA_HIZ_HEADER_WORDS
    for level in range(8):
        var side = 128 >> level
        assert_equal(ren.sota_geom.hiz_w[level], side)
        assert_equal(ren.sota_geom.hiz_h[level], side)
        assert_equal(ren.sota_geom.hiz_off[level], offset_words)
        offset_words += side * side
    assert_true(ren.sota_geom.buf_hiz.size >= offset_words * 4, "Hi-Z buffer must fit all eight levels")
    assert_true(ren.prewarm_pso_cache(include_optional=False) >= 8, "prewarm_pso_cache warms core lazy pipelines")

    # Warmup 8 frames so lazy PSOs, VSM pages, and staging ring stabilize
    for f_w in range(8):
        var cx = Float32(0.02) * Float32(f_w)
        ren.begin_frame(Vec3(cx, 0.5, 4.0), Vec3(0.0, 0.0, 0.0), fov_y_deg=60.0)
        ren.draw_instance(mesh_e.mesh_id, trs(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)), material_override=m_id)
        assert_true(ren.render_frame(capture_readback=True))

    var blocks_before = ren.vk.suballoc_block_count()
    var live_before = ren.vk.suballoc_live_count()
    var rss_before_kb = _read_self_rss_kb()

    # Steady-state 60-frame soak
    for f_i in range(60):
        var angle_x = Float32(0.01) * Float32((f_i % 10) - 5)
        ren.begin_frame(Vec3(angle_x, 0.5, 4.0), Vec3(0.0, 0.0, 0.0), fov_y_deg=60.0)
        ren.draw_instance(mesh_e.mesh_id, trs(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)), material_override=m_id)
        assert_true(ren.render_frame(capture_readback=True))
        assert_true(ren.last_culled_meshlet_draws > 0)

    var blocks_after = ren.vk.suballoc_block_count()
    var live_after = ren.vk.suballoc_live_count()
    var rss_after_kb = _read_self_rss_kb()
    var rss_delta_kb = rss_after_kb - rss_before_kb
    assert_equal(blocks_after, blocks_before, "Zero new VulkanMemBlock slabs during 60 steady-state frames")
    assert_equal(live_after, live_before, "Zero leaked GPU suballocations during 60 steady-state frames")
    for s_i in range(len(ren.staging_ring.overflow_slabs)):
        assert_equal(len(ren.staging_ring.overflow_slabs[s_i]), 0, "Zero staging ring overflow slabs in steady state")
    assert_true(
        rss_delta_kb < 4096,
        "Steady-state 60-frame RSS growth bounded < 4 MiB, got delta=" + String(rss_delta_kb) + " KiB",
    )

    ren.shutdown()
    print("  [PASS] Multi-frame (60x) steady-state Vulkan slab & RSS stability (delta=" + String(rss_delta_kb) + " KiB)")


def main() raises:
    print("=== Flint v5 Wave 1B Vulkan & SPIR-V Spec Correctness Tests ===")
    test_spirv_barrier_semantics_and_validator()
    test_scoped_scratch_mark_and_reset()
    test_slab_separation_granularity_and_eviction()
    test_gpu_spec_constants_and_uab_layout()
    test_hiz_phase1_moving_camera_and_grow_storage_reset()
    test_multiframe_allocation_and_rss_stability()
    print("=== ALL Wave 1B Vulkan & SPIR-V Spec Tests PASSED ===")
