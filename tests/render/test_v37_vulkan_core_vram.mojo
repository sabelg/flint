"""Stream 4 (v37) Verification Suite — Native Vulkan 1.3 Platform NonWritable, 16 MiB Suballocator,
TSR4 4-Channel Lock Fix, Raster/RT PSO Split, TSR/FXAA Bypass, SotaAtmosphere Cache, Single-Pass VisBuffer,
Static VSM Skip, Bulk Upload, 2-Deep Deferred Readback & <350 MB 720p VRAM Diet."""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Mat4, Vec3
from flint.platform.vulkan import (
    FORMAT_B10G11R11_UFLOAT_PACK32,
    FORMAT_R16G16B16A16_SFLOAT,
    VK_SUBALLOC_BLOCK_BYTES,
    VK_SUBALLOC_DEDICATED_THRESHOLD,
    VK_SUBALLOC_FALLBACK_BLOCK_BYTES,
    VulkanGpu,
)
from flint.render.spirv import (
    AaaSpirvModule,
    DECORATION_NON_WRITABLE,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_DECORATE,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.sota_geometry_cull import sota_cluster_cull_shader, sota_hiz_spd_shader
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_froxel_volumetrics import AAA_FROXEL_GRID_WORDS, froxel_ping_word_offset
from flint.render.aaa_raster_fallbacks import AAA_FALLBACK_OFF
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.assets.model import NativeMesh


def _has_decoration(words: List[UInt32], decoration: UInt32) -> Int:
    """Counts `OpDecorate <id> <decoration>` instructions in a SPIR-V module."""
    var hits = 0
    var idx = 5
    var n = len(words)
    while idx < n:
        var hdr = words[idx]
        var wc = Int(hdr >> UInt32(16))
        var op = hdr & UInt32(0xFFFF)
        if wc <= 0 or idx + wc > n:
            break
        if op == OP_DECORATE and wc >= 3 and words[idx + 2] == decoration:
            hits += 1
        idx += wc
    return hits


def _make_unit_cube() -> NativeMesh:
    var m = NativeMesh()
    var corners: List[Vec3] = [
        Vec3(-0.5, -0.5, -0.5),
        Vec3(0.5, -0.5, -0.5),
        Vec3(0.5, 0.5, -0.5),
        Vec3(-0.5, 0.5, -0.5),
        Vec3(-0.5, -0.5, 0.5),
        Vec3(0.5, -0.5, 0.5),
        Vec3(0.5, 0.5, 0.5),
        Vec3(-0.5, 0.5, 0.5),
    ]
    var faces: List[Tuple[Int, Int, Int, Int, Vec3]] = [
        (0, 1, 2, 3, Vec3(0.0, 0.0, -1.0)),
        (4, 7, 6, 5, Vec3(0.0, 0.0, 1.0)),
        (0, 4, 5, 1, Vec3(0.0, -1.0, 0.0)),
        (3, 2, 6, 7, Vec3(0.0, 1.0, 0.0)),
        (0, 3, 7, 4, Vec3(-1.0, 0.0, 0.0)),
        (1, 5, 6, 2, Vec3(1.0, 0.0, 0.0)),
    ]
    for fi in range(len(faces)):
        var f = faces[fi]
        var base_v = m.vertex_count()
        var ids = [f[0], f[1], f[2], f[3]]
        var uvs = [(Float32(0.0), Float32(0.0)), (Float32(1.0), Float32(0.0)), (Float32(1.0), Float32(1.0)), (Float32(0.0), Float32(1.0))]
        for k in range(4):
            var p = corners[ids[k]]
            m.positions.append(p.x)
            m.positions.append(p.y)
            m.positions.append(p.z)
            m.normals.append(f[4].x)
            m.normals.append(f[4].y)
            m.normals.append(f[4].z)
            m.texcoords.append(uvs[k][0])
            m.texcoords.append(uvs[k][1])
        m.indices.append(base_v + 0)
        m.indices.append(base_v + 1)
        m.indices.append(base_v + 2)
        m.indices.append(base_v + 0)
        m.indices.append(base_v + 2)
        m.indices.append(base_v + 3)
    return m^


def _device_local_used_bytes(mut vk: VulkanGpu) -> Int:
    var total = 0
    var heaps = vk.query_memory_budgets()
    for h in heaps:
        if h.device_local:
            total += h.usage
    return total


def test_suballoc_and_spirv_non_writable() raises:
    assert_equal(VK_SUBALLOC_BLOCK_BYTES, 16 * 1024 * 1024)
    assert_equal(VK_SUBALLOC_FALLBACK_BLOCK_BYTES, 4 * 1024 * 1024)
    assert_equal(VK_SUBALLOC_DEDICATED_THRESHOLD, 16 * 1024 * 1024)

    # Compute shader: readonly=True emits DECORATION_NON_WRITABLE (24); readonly=False does not!
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8)
    var b_ro = s.buffer(0, readonly=True)
    var b_rw = s.buffer(1, readonly=False)
    var i = s.invocation_axis(0)
    s.store_word(b_rw, i, s.load_word(b_ro, i))
    var spv = s.finish()
    var rep = validate_spirv_module(spv)
    assert_true(rep.valid, "Compute shader with NonWritable SSBO must validate cleanly")
    assert_equal(_has_decoration(spv, DECORATION_NON_WRITABLE), 1, "Exactly 1 NonWritable decoration expected")

    # Vertex shader: auto-emits NonWritable even when readonly=False!
    var sv = AaaSpirvModule(MODEL_VERTEX)
    var bv = sv.buffer(0)
    var vx = sv.load_float(bv, sv.vertex_index())
    sv.write_clip_position(vx, sv.float(0.0), sv.float(0.0), sv.float(1.0))
    var spv_v = sv.finish()
    var rep_v = validate_spirv_module(spv_v)
    assert_true(rep_v.valid, "Vertex shader with auto-NonWritable SSBO must validate cleanly")
    assert_equal(_has_decoration(spv_v, DECORATION_NON_WRITABLE), 1, "MODEL_VERTEX must auto-emit NonWritable")

    # Updated SOTA cull (with readonly SSBOs & Mip>=1 clamp) + Mip-0-skipped SPD Hi-Z validate cleanly!
    var cull_spv = sota_cluster_cull_shader(0)
    var rep_cull = validate_spirv_module(cull_spv)
    assert_true(rep_cull.valid, "v37 sota_cluster_cull_shader must pass SPIR-V validation")
    assert_true(_has_decoration(cull_spv, DECORATION_NON_WRITABLE) >= 6, "sota_cluster_cull_shader read-only SSBOs marked NonWritable")

    var spd_spv = sota_hiz_spd_shader()
    var rep_spd = validate_spirv_module(spd_spv)
    assert_true(rep_spd.valid, "v37 sota_hiz_spd_shader (Mip 1..N) must pass SPIR-V validation")
    print("[PASS] test_suballoc_and_spirv_non_writable")


def test_gb10_720p_vram_diet_and_core_fixes() raises:
    # Measure baseline device-local usage before creating the 1280x720 renderer
    var probe_vk = VulkanGpu()
    assert_true(probe_vk.initialize(validate=False, need_discrete=False), "GB10 headless Vulkan initialize() must succeed")
    var base_vram_bytes = _device_local_used_bytes(probe_vk)

    var ren = FlintAaaVulkanRenderer(width=1280, height=720, tsr_scale=1.0, env_cube_dim=64)
    assert_true(ren.active, "FlintAaaVulkanRenderer(1280, 720) must initialize cleanly on GB10")

    # 1. Verify v37 startup defaults & lazy buffer diet
    assert_false(ren.sota_ml.enabled, "sota_ml.enabled must default to False (-42.2 MiB)")
    assert_false(ren.enable_sw_micro_tri_raster, "enable_sw_micro_tri_raster must default to False")
    assert_false(ren.preserve_vis_depth_for_picking, "preserve_vis_depth_for_picking must default to False (-7 MiB)")
    assert_equal(ren.max_instances, 4096, "max_instances default must be 4096")
    assert_equal(ren.max_draws, 32768, "max_draws default must be 32768")
    assert_equal(ren.buf_skinning.size, 4096, "buf_skinning must start as 4 KiB placeholder")
    assert_equal(ren.ring_surfcache[0].size, 4096, "ring_surfcache must start as 4 KiB placeholder")
    assert_equal(ren.buf_oit_nodes.size, 64 * 1024, "buf_oit_nodes must start as 64 KiB placeholder")
    assert_equal(ren.hiz_img.width, 1, "hiz_img must be 1x1 placeholder (-4.7 MiB)")
    assert_true(ren.layout_svgf_atrous_scratch > 0, "layout_svgf_atrous_scratch > 0 preserved")
    assert_true(ren.pipe_shade_pbr_raster != 0, "pipe_shade_pbr_raster must be compiled at init")
    assert_equal(ren.pipe_shade_pbr_rt, 0, "pipe_shade_pbr_rt must stay lazy (0) until RT is used")

    var after_init_vram = _device_local_used_bytes(probe_vk)
    var vram_delta_mb = Float64(max(0, after_init_vram - base_vram_bytes)) / (1024.0 * 1024.0)
    var buf_hist_mb = Float64(ren.buf_history.size) / (1024.0 * 1024.0)
    print(
        "[INFO] 1280x720 startup VRAM delta="
        + String(vram_delta_mb)
        + " MB (buf_history="
        + String(buf_hist_mb)
        + " MB, suballoc_blocks="
        + String(ren.vk.suballoc_block_count())
        + ")"
    )
    assert_true(buf_hist_mb < 110.0, "buf_history at 720p must be <110 MB (got " + String(buf_hist_mb) + " MB)")
    assert_true(vram_delta_mb < 350.0, "720p FlintAaaVulkanRenderer VRAM delta must be <350 MB (got " + String(vram_delta_mb) + " MB)")

    # 2. Test begin_bulk_upload / end_bulk_upload (32 materials in 1 single GPU upload!)
    ren.begin_bulk_upload()
    var last_mat_id = -1
    for mi in range(32):
        var c = Float32(0.25) + Float32(mi) * Float32(0.02)
        last_mat_id = ren.add_material(AaaMaterial(base_color=Vec3(c, Float32(0.45), Float32(0.35)), roughness=Float32(0.45), metallic=Float32(0.0)))
    assert_true(ren.bulk_materials_dirty, "bulk_materials_dirty must be set before end_bulk_upload()")
    ren.end_bulk_upload()
    assert_false(ren.bulk_materials_dirty, "end_bulk_upload() must flush bulk_materials_dirty")
    assert_true(last_mat_id >= 31, "32 materials added in bulk upload")

    var cube = _make_unit_cube()
    var mesh_e = ren.add_mesh(cube, last_mat_id)
    assert_true(mesh_e.mesh_id >= 0)

    # 3. Test Matched-PBR TSR/FXAA Bypass + Raster PSO + Static VSM Skip + Dirty Reactive Clear + New Timestamps
    ren.enable_gpu_profiler = True
    ren.enable_vsm = True
    ren.tsr_history_weight = Float32(0.0)
    ren.tsr_sharpness = Float32(0.0)
    ren.enable_rt_shadows = False
    ren.enable_rt_reflections = False
    ren.enable_rt_gi = False

    for fr in range(4):
        ren.begin_frame(cam_pos=Vec3(0.0, 2.0, 5.5), cam_target=Vec3(0.0, 0.0, 0.0), fov_y_deg=Float32(55.0))
        ren.draw_instance(mesh_e.mesh_id, Mat4())
        var pt = AaaClusterLight()
        pt.position = Vec3(2.0, 3.0, 2.5)
        pt.radiance = Vec3(20.0, 18.0, 15.0)
        pt.radius = Float32(12.0)
        ren.add_cluster_light(pt)
        assert_true(ren.render_frame(capture_readback=(fr == 3)), "Matched-PBR bypass frame failed")

    assert_equal(ren.tsr4_bypass_frames, 4, "TSR/FXAA bypass must execute on all 4 matched-PBR frames")
    assert_equal(ren.tsr4_frames_executed, 0, "TSR4 must not execute during matched-PBR bypass")
    assert_true(ren.last_shade_used_raster_pso, "Non-RT frame must dispatch pipe_shade_pbr_raster")
    assert_equal(ren.pipe_shade_pbr_rt, 0, "RT PSO must remain uncompiled when RT flags are 0")
    assert_equal(ren.tsr_reactive_gpu_clears, 0, "Dirty-gated reactive clear must skip 3.69 MB fill when 0 reactive passes ran")
    assert_true(ren.sota_atmo_luts_cached, "SotaAtmosphere LUTs must cache on static sun/cam/params")
    assert_true(ren.sota_shadow_gpu.vsm_static_skip, "Static VSM pass must skip empty 4096x4096 pass on clean static frame")
    assert_true(ren.sota_shadow_gpu.vsm_static_skip_count >= 1, "vsm_static_skip_count must increment")

    # Verify new GPU profiler timestamps exist!
    var timings = ren.get_gpu_pass_timings()
    var saw_hiz = False
    var saw_vsm = False
    var saw_tc = False
    for ti in range(len(timings)):
        if timings[ti].pass_name == "HiZSpdBuild":
            saw_hiz = True
        elif timings[ti].pass_name == "VsmPageAllocAndRaster":
            saw_vsm = True
        elif timings[ti].pass_name == "TileClassify":
            saw_tc = True
    assert_true(saw_hiz, "GPU timings must expose explicit HiZSpdBuild timestamp")
    assert_true(saw_vsm, "GPU timings must expose explicit VsmPageAllocAndRaster timestamp")
    assert_true(saw_tc, "GPU timings must expose explicit TileClassify timestamp")

    var px_bypass = ren.readback_pixels()
    var nz_bypass = 0
    for pi in range(0, min(len(px_bypass), 1280 * 720), 128):
        if (px_bypass[pi] & 0x00FFFFFF) != 0:
            nz_bypass += 1
    assert_true(nz_bypass > 100, "Matched-PBR TSR bypass must render valid non-black pixels")

    # 4. Test TSR4 4-channel lock fix (`FORMAT_R16G16B16A16_SFLOAT`) while keeping color/hist at B10G11R11
    ren.tsr_history_weight = Float32(0.90)
    ren.tsr_sharpness = Float32(0.25)
    for fr in range(2):
        ren.begin_frame(cam_pos=Vec3(0.0, 2.0, 5.5), cam_target=Vec3(0.0, 0.0, 0.0), fov_y_deg=Float32(55.0))
        ren.draw_instance(mesh_e.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=(fr == 1)), "TSR4 frame failed")
    assert_equal(Int(ren.tsr4_cur_img.format), Int(FORMAT_B10G11R11_UFLOAT_PACK32))
    assert_equal(Int(ren.tsr4_hist_a.format), Int(FORMAT_B10G11R11_UFLOAT_PACK32))
    assert_equal(Int(ren.tsr4_lock_a.format), Int(FORMAT_R16G16B16A16_SFLOAT), "tsr4_lock_a MUST be 4-channel RGBA16F")
    assert_equal(Int(ren.tsr4_lock_b.format), Int(FORMAT_R16G16B16A16_SFLOAT), "tsr4_lock_b MUST be 4-channel RGBA16F")
    assert_true(ren.tsr4_frames_executed >= 2)

    var after_tsr_vram = _device_local_used_bytes(probe_vk)
    var vram_tsr_mb = Float64(max(0, after_tsr_vram - base_vram_bytes)) / (1024.0 * 1024.0)
    print("[INFO] 1280x720 post-TSR4 VRAM delta=" + String(vram_tsr_mb) + " MB")
    assert_true(vram_tsr_mb < 350.0, "720p VRAM delta even with TSR4 active must be <350 MB (got " + String(vram_tsr_mb) + " MB)")

    # 5. Test True 2-Deep deferred_readback=True (6 headless frames + flush + final capture)
    ren.deferred_readback = True
    for _ in range(6):
        ren.begin_frame(cam_pos=Vec3(0.0, 2.0, 5.5), cam_target=Vec3(0.0, 0.0, 0.0), fov_y_deg=Float32(55.0))
        ren.draw_instance(mesh_e.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=False), "2-deep deferred frame failed")
    assert_true(ren.pending_slot >= 0, "deferred_readback must leave pending_slot armed")
    ren.flush_deferred_frame()
    assert_equal(ren.pending_slot, -1, "flush_deferred_frame() must drain pending_slot")
    ren.deferred_readback = False
    ren.begin_frame(cam_pos=Vec3(0.0, 2.0, 5.5), cam_target=Vec3(0.0, 0.0, 0.0), fov_y_deg=Float32(55.0))
    ren.draw_instance(mesh_e.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "post-deferred sync capture frame failed")

    # Raster-only fog must fit a 128 MiB storage descriptor at 720p.
    # Render both ping-pong directions before switching to the full RT layout.
    var saved_gtao = ren.raster_fallbacks.gtao_mode
    var saved_ssr = ren.raster_fallbacks.ssr_mode
    ren.raster_fallbacks.gtao_mode = AAA_FALLBACK_OFF
    ren.raster_fallbacks.ssr_mode = AAA_FALLBACK_OFF
    ren.enable_froxel_fog = True
    ren.fog_density = Float32(0.02)
    for _ in range(2):
        ren.begin_frame(cam_pos=Vec3(0.0, 2.0, 5.5), cam_target=Vec3(), fov_y_deg=Float32(55.0))
        ren.draw_instance(mesh_e.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=True), "720p raster fog capture failed")
    assert_equal(ren.layout_froxel_base, 1280 * 720)
    assert_true(ren.layout_froxel_base + 3 * AAA_FROXEL_GRID_WORDS <= ren.layout_svgf_atrous_scratch)
    assert_true(ren.history_layout.total_bytes() <= 128 * 1024 * 1024)

    ren.raster_fallbacks.gtao_mode = saved_gtao
    ren.raster_fallbacks.ssr_mode = saved_ssr

    # 6. Test dynamic lazy reallocation when RT shadows and RT GI turn on later.
    if ren.vk.has_ray_query:
        var old_hist_sz = ren.buf_history.size
        ren.enable_rt_shadows = True
        ren.enable_rt_gi = True
        ren.enable_froxel_fog = True
        ren.fog_density = Float32(0.02)
        ren.begin_frame(cam_pos=Vec3(0.5, 2.0, 5.5), cam_target=Vec3(0.0, 0.0, 0.0), fov_y_deg=Float32(55.0))
        ren.draw_instance(mesh_e.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=True), "Dynamic RT+Froxel growth frame failed")
        assert_equal(ren.layout_froxel_base, froxel_ping_word_offset(1280 * 720))
        assert_true(ren.buf_history.size > old_hist_sz, "buf_history must dynamically grow when RT+Froxel enabled")
        assert_true(ren.ring_surfcache[0].size > 4096, "ring_surfcache must dynamically grow when RT GI enabled")
        assert_false(ren.last_shade_used_raster_pso, "RT-enabled frame must dispatch pipe_shade_pbr_rt")
        assert_true(ren.pipe_shade_pbr_rt != 0, "pipe_shade_pbr_rt must compile on demand when RT turns on")

    ren.shutdown()
    probe_vk.close()
    print("[PASS] test_gb10_720p_vram_diet_and_core_fixes")


def main() raises:
    test_suballoc_and_spirv_non_writable()
    test_gb10_720p_vram_diet_and_core_fixes()
    print("ALL v37 STREAM 4 TESTS PASSED!")
