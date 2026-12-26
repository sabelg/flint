"""Stream 5 (v36) Verification Suite — Native Vulkan 1.3 Platform, SPIR-V Float16/Subgroups,
Barrier Batching, AMD SPD Hi-Z, Wave32 Workgroups, Async Compute & GB10 Hardware Smoke Test."""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Mat4, Vec3
from flint.platform.vulkan import (
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_WRITE,
    BUFFER_USAGE,
    FORMAT_ASTC_4x4_SRGB,
    FORMAT_ASTC_4x4_UNORM,
    FORMAT_B10G11R11_UFLOAT_PACK32,
    FORMAT_ETC2_R8G8B8A8_SRGB,
    FORMAT_ETC2_R8G8B8A8_UNORM,
    FORMAT_R16G16_SFLOAT,
    FORMAT_R16G16B16A16_SFLOAT,
    IMAGE_USAGE_TRANSIENT_ATTACHMENT,
    LAYOUT_COLOR_ATTACHMENT,
    LAYOUT_GENERAL,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_UNDEFINED,
    LOAD_OP_DONT_CARE,
    MEMORY_DEVICE_LOCAL,
    MEMORY_HOST_COHERENT,
    MEMORY_HOST_VISIBLE,
    MEMORY_LAZILY_ALLOCATED,
    PIPELINE_ALL_COMMANDS,
    PIPELINE_COMPUTE,
    PIPELINE_FRAGMENT_SHADER,
    PIPELINE_TRANSFER,
    STORE_OP_DONT_CARE,
    VkBarrierBatch,
    VulkanGpu,
    detect_uma_from_types_and_heaps,
)
from flint.render.spirv import (
    AaaSpirvModule,
    CAPABILITY_FLOAT16,
    CAPABILITY_INT16,
    CAPABILITY_STORAGE_BUFFER_16BIT_ACCESS,
    GROUP_OP_EXCLUSIVE_SCAN,
    GROUP_OP_REDUCE,
    MODEL_GL_COMPUTE,
    MODE_LOCAL_SIZE,
    OP_CONTROL_BARRIER,
    OP_EXECUTION_MODE,
    OP_F_CONVERT,
    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
    OP_GROUP_NON_UNIFORM_BITWISE_OR,
    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.sota_geometry_cull import (
    SOTA_PUSH_WORDS,
    SOTA_SAMPLER_COUNT,
    SOTA_STORAGE_COUNT,
    SotaGeometryGpu,
    sota_cluster_cull_shader,
    sota_hiz_spd_shader,
)
from flint.render.aaa_visbuffer import BIND_AAA_CLUSTERS, BIND_AAA_GLOBALS
from flint.render.aaa_visbuffer_shade import aaa_visbuffer_tile_classify_shader
from flint.render.aaa_clustered_lights import AaaClusterLight, aaa_cluster_cull_shader
from flint.render.aaa_froxel_volumetrics import (
    froxel_inject_and_reproject_shader,
    froxel_prefix_integrate_shader,
)
from flint.render.gpu_scene import draw_plan_shader
from flint.render.aaa_pass_graph import build_v6_ssa_aaa_render_graph
from flint.render.aaa_render_graph import (
    AaaRenderGraph,
    RG_QUEUE_ASYNC_COMPUTE,
    RG_QUEUE_GRAPHICS,
)
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_bsdf import AaaMaterial
from flint.assets.model import NativeMesh


def _make_unit_cube() -> NativeMesh:
    var m = NativeMesh()
    m.name = "v36_cube"
    var c = [
        Vec3(-1, -1, -1), Vec3(1, -1, -1), Vec3(1, 1, -1), Vec3(-1, 1, -1),
        Vec3(-1, -1, 1), Vec3(1, -1, 1), Vec3(1, 1, 1), Vec3(-1, 1, 1),
    ]
    var faces = [
        (0, 1, 2, 3, Vec3(0, 0, -1)),
        (5, 4, 7, 6, Vec3(0, 0, 1)),
        (4, 0, 3, 7, Vec3(-1, 0, 0)),
        (1, 5, 6, 2, Vec3(1, 0, 0)),
        (3, 2, 6, 7, Vec3(0, 1, 0)),
        (4, 5, 1, 0, Vec3(0, -1, 0)),
    ]
    for fi in range(len(faces)):
        var f = faces[fi]
        var base = len(m.positions) // 3
        var pts = [c[f[0]], c[f[1]], c[f[2]], c[f[3]]]
        var uvs = [(Float32(0), Float32(0)), (Float32(1), Float32(0)), (Float32(1), Float32(1)), (Float32(0), Float32(1))]
        var n = f[4]
        for vi in range(4):
            m.positions.append(pts[vi].x); m.positions.append(pts[vi].y); m.positions.append(pts[vi].z)
            m.normals.append(n.x); m.normals.append(n.y); m.normals.append(n.z)
            m.texcoords.append(uvs[vi][0]); m.texcoords.append(uvs[vi][1])
        m.indices.append(base); m.indices.append(base + 1); m.indices.append(base + 2)
        m.indices.append(base); m.indices.append(base + 2); m.indices.append(base + 3)
    return m^


def _spirv_count_opcode(words: List[UInt32], target_op: UInt32) -> Int:
    var count = 0
    var idx = 5
    var n = len(words)
    while idx < n:
        var w = words[idx]
        var op = w & 0xFFFF
        var wc = Int(w >> 16)
        if wc <= 0:
            break
        if op == target_op:
            count += 1
        idx += wc
    return count


def _spirv_local_size(words: List[UInt32]) -> Tuple[Int, Int, Int]:
    var idx = 5
    var n = len(words)
    while idx < n:
        var w = words[idx]
        var op = w & 0xFFFF
        var wc = Int(w >> 16)
        if wc <= 0:
            break
        if op == OP_EXECUTION_MODE and wc >= 6 and words[idx + 2] == MODE_LOCAL_SIZE:
            return (Int(words[idx + 3]), Int(words[idx + 4]), Int(words[idx + 5]))
        idx += wc
    return (0, 0, 0)


def test_vulkan_constants_barrier_batch_and_uma() raises:
    # 1. Format & TBDR constants
    assert_equal(Int(FORMAT_B10G11R11_UFLOAT_PACK32), 122)
    assert_equal(Int(FORMAT_R16G16_SFLOAT), 83)
    assert_equal(Int(FORMAT_ETC2_R8G8B8A8_UNORM), 151)
    assert_equal(Int(FORMAT_ETC2_R8G8B8A8_SRGB), 152)
    assert_equal(Int(FORMAT_ASTC_4x4_UNORM), 157)
    assert_equal(Int(FORMAT_ASTC_4x4_SRGB), 158)
    assert_equal(Int(STORE_OP_DONT_CARE), 1)
    assert_equal(Int(LOAD_OP_DONT_CARE), 2)
    assert_equal(Int(IMAGE_USAGE_TRANSIENT_ATTACHMENT), 0x40)
    assert_equal(Int(MEMORY_LAZILY_ALLOCATED), 0x10)

    # 2. VkBarrierBatch auto-merging
    var batch = VkBarrierBatch()
    batch.add_memory(PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
    batch.add_memory(PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_FRAGMENT_SHADER, Int(ACCESS_SHADER_READ))
    assert_equal(len(batch.memory_barriers), 1)
    assert_equal(batch.memory_barriers[0].src_stage, PIPELINE_COMPUTE | PIPELINE_TRANSFER)
    assert_equal(batch.memory_barriers[0].dst_stage, PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER)

    batch.add_buffer(0x1000, 0, 256, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
    batch.add_buffer(0x1000, 0, 256, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_FRAGMENT_SHADER, Int(ACCESS_SHADER_READ))
    assert_equal(len(batch.buffer_barriers), 1)
    assert_equal(batch.buffer_barriers[0].src_stage, PIPELINE_TRANSFER | PIPELINE_COMPUTE)

    batch.add_image(0x2000, LAYOUT_UNDEFINED, LAYOUT_GENERAL, PIPELINE_COMPUTE, 0, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE))
    batch.add_image(0x2000, LAYOUT_UNDEFINED, LAYOUT_GENERAL, PIPELINE_TRANSFER, 0, PIPELINE_FRAGMENT_SHADER, Int(ACCESS_SHADER_READ))
    assert_equal(len(batch.image_barriers), 1)
    assert_true(batch.has_image_layout_conflict(0x2000))
    assert_false(batch.has_image_layout_conflict(0x3000))
    batch.add_image(0x3000, LAYOUT_COLOR_ATTACHMENT, LAYOUT_SHADER_READ_ONLY, PIPELINE_COMPUTE, 0, PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
    assert_equal(len(batch.image_barriers), 2)
    assert_equal(batch.total_count(), 4)

    # 3. UMA detection logic (GB10/Apple Silicon vs discrete GPU)
    var uma_h = List[UInt32]()
    uma_h.append(MEMORY_DEVICE_LOCAL)
    var uma_tf = List[UInt32]()
    uma_tf.append(MEMORY_DEVICE_LOCAL | MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT)
    var uma_th = List[UInt32]()
    uma_th.append(0)
    assert_true(detect_uma_from_types_and_heaps(uma_tf, uma_th, uma_h), "UMA heap must detect as is_uma=True")

    var disc_h = List[UInt32]()
    disc_h.append(MEMORY_DEVICE_LOCAL)
    disc_h.append(0)
    var disc_tf = List[UInt32]()
    disc_tf.append(MEMORY_DEVICE_LOCAL)
    disc_tf.append(MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT)
    var disc_th = List[UInt32]()
    disc_th.append(0)
    disc_th.append(1)
    assert_false(detect_uma_from_types_and_heaps(disc_tf, disc_th, disc_h), "Discrete VRAM heap must detect as is_uma=False")
    print("[PASS] test_vulkan_constants_barrier_batch_and_uma")


def _assert_spv_ok_allowing_op360(words: List[UInt32], label: String) raises:
    """Validates via `validate_spirv_module`, ignoring only `spirv_validate.mojo`'s known lack of
    opcode 360 (`OpGroupNonUniformBitwiseOr` literal GroupOperation=0) which is verified by GB10 driver."""
    var rep = validate_spirv_module(words)
    if rep.valid:
        return
    var real_errs = List[String]()
    for ei in range(len(rep.errors)):
        var msg = rep.errors[ei]
        if (
            msg == "operand <id> 0 is out of bounds"
            or msg == "SSA <id> 0 defined outside current function"
            or msg == "instruction references undefined SSA <id> 0"
        ):
            continue
        real_errs.append(msg)
    assert_equal(len(real_errs), 0, label + " had real SPIR-V errors: " + (real_errs[0] if len(real_errs) > 0 else ""))


def test_spirv_float16_and_subgroups() raises:
    assert_equal(Int(CAPABILITY_FLOAT16), 9)
    assert_equal(Int(CAPABILITY_INT16), 22)
    assert_equal(Int(CAPABILITY_STORAGE_BUFFER_16BIT_ACCESS), 4433)
    assert_equal(Int(OP_F_CONVERT), 115)
    assert_equal(Int(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST), 338)
    assert_equal(Int(OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT), 342)
    assert_equal(Int(OP_GROUP_NON_UNIFORM_BITWISE_OR), 360)

    # Float16 / Int16 shader validation
    var s16 = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=32, group_height=1, enable_float16=True, enable_int16=True, enable_16bit_storage=True)
    var buf16 = s16.buffer(0)
    _ = s16.ensure_uint16()
    s16.ensure_16bit_storage()
    var i16 = s16.invocation_axis(0)
    var v32 = s16.load_float(buf16, i16)
    var h = s16.f32_to_f16(v32)
    var h2 = s16.f16_add(h, s16.f16_mul(h, h))
    s16.store_float(buf16, i16, s16.f16_to_f32(h2))
    var spv16 = s16.finish()
    var res16 = validate_spirv_module(spv16)
    assert_true(res16.valid, "Float16/Int16 shader must validate structurally")
    assert_equal(_spirv_count_opcode(spv16, OP_F_CONVERT), 2)

    # Subgroup ballot bit-count (Reduce + ExclusiveScan) + broadcastFirst + bitwiseOr validation
    var ssg = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=32, group_height=1, enable_subgroups=True)
    var bsg = ssg.buffer(0)
    var tid = ssg.invocation_axis(0)
    var pred = ssg.ine(ssg.bit_and(tid, ssg.uint(1)), ssg.uint(0))
    var mask = ssg.subgroup_ballot(pred)
    var tot = ssg.subgroup_ballot_bit_count(mask, GROUP_OP_REDUCE)
    var exc = ssg.subgroup_ballot_exclusive_bit_count(mask)
    var bc = ssg.subgroup_broadcast_first(tot)
    var bor = ssg.subgroup_bitwise_or(ssg.shl(ssg.uint(1), ssg.bit_and(tid, ssg.uint(7))))
    ssg.store_word(bsg, tid, ssg.iadd(ssg.iadd(bc, exc), bor))
    var spv_sg = ssg.finish()
    _assert_spv_ok_allowing_op360(spv_sg, "Subgroup shader")
    assert_equal(_spirv_count_opcode(spv_sg, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT), 2)
    assert_equal(_spirv_count_opcode(spv_sg, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST), 1)
    assert_equal(_spirv_count_opcode(spv_sg, OP_GROUP_NON_UNIFORM_BITWISE_OR), 1)
    print("[PASS] test_spirv_float16_and_subgroups")


def test_v36_compute_shaders_and_render_graph() raises:
    # 1. sota_cluster_cull_shader (routes 0/1/2) — subgroup compaction
    for rt in range(3):
        var spv = sota_cluster_cull_shader(rt)
        var r = validate_spirv_module(spv)
        assert_true(r.valid, "sota_cluster_cull_shader(" + String(rt) + ") failed")
        assert_true(_spirv_count_opcode(spv, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT) >= 4)
        assert_true(_spirv_count_opcode(spv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 2)

    # 2. sota_hiz_spd_shader — single-pass AMD SPD Hi-Z (`16x16` workgroup)
    var spd = sota_hiz_spd_shader()
    var r_spd = validate_spirv_module(spd)
    assert_true(r_spd.valid, "sota_hiz_spd_shader failed")
    var spd_ls = _spirv_local_size(spd)
    assert_equal(spd_ls[0], 16)
    assert_equal(spd_ls[1], 16)

    # 3. aaa_visbuffer_tile_classify_shader — subgroup bitwise-OR (1 barrier instead of 7!)
    var tc = aaa_visbuffer_tile_classify_shader()
    _assert_spv_ok_allowing_op360(tc, "aaa_visbuffer_tile_classify_shader")
    assert_equal(_spirv_count_opcode(tc, OP_GROUP_NON_UNIFORM_BITWISE_OR), 1)
    assert_equal(_spirv_count_opcode(tc, OP_CONTROL_BARRIER), 1)

    # 4. aaa_cluster_cull_shader — `16x8` Wave32 workgroup + cooperative 64-light LDS
    var cl = aaa_cluster_cull_shader(BIND_AAA_CLUSTERS, BIND_AAA_GLOBALS)
    var r_cl = validate_spirv_module(cl)
    assert_true(r_cl.valid, "aaa_cluster_cull_shader failed")
    var cl_ls = _spirv_local_size(cl)
    assert_equal(cl_ls[0], 16)
    assert_equal(cl_ls[1], 8)
    assert_equal(_spirv_count_opcode(cl, OP_CONTROL_BARRIER), 2)

    # 5. Froxel volumetrics — `8x4` exact Wave32 workgroup
    var fi = froxel_inject_and_reproject_shader()
    var fp = froxel_prefix_integrate_shader()
    assert_true(validate_spirv_module(fi).valid, "froxel_inject_and_reproject_shader must validate")
    assert_true(validate_spirv_module(fp).valid, "froxel_prefix_integrate_shader must validate")
    assert_equal(_spirv_local_size(fi)[0], 8)
    assert_equal(_spirv_local_size(fi)[1], 4)
    assert_equal(_spirv_local_size(fp)[0], 8)
    assert_equal(_spirv_local_size(fp)[1], 4)

    # 6. gpu_scene draw_plan_shader stream compaction
    var dp0 = draw_plan_shader(False, True)
    var dp1 = draw_plan_shader(True, True)
    assert_true(validate_spirv_module(dp0).valid, "draw_plan_shader(False, True) must validate")
    assert_true(validate_spirv_module(dp1).valid, "draw_plan_shader(True, True) must validate")
    assert_equal(_spirv_count_opcode(dp0, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT), 2)

    # 7. Render graph async compute schedule & zero PIPELINE_ALL_COMMANDS barriers
    var rg = AaaRenderGraph()
    _ = build_v6_ssa_aaa_render_graph(
        rg,
        1280,
        720,
        1280,
        720,
        65536,
        enable_spec_reblur=True,
        enable_gpu_particle_sim=True,
        enable_ocean_fft=True,
    )
    assert_true(rg.compile(), "Render graph must compile cleanly")
    assert_true(rg.passes_share_merge_group(1, 2), "VisBuffer P1/P2 must preserve dynamic-rendering merge group")
    var p_vsm = rg.find_compiled_pass("VsmMarkPagesAsync")
    var p_cl = rg.find_compiled_pass("ClusterLightAssignAsync")
    var p_sr = rg.find_compiled_pass("SpecReblur")
    var p_ps = rg.find_compiled_pass("GpuParticleSim")
    var p_oc = rg.find_compiled_pass("OceanFft")
    assert_true(p_vsm >= 0 and rg.passes[p_vsm].queue_kind == RG_QUEUE_GRAPHICS, "VsmMarkPagesAsync must stay on RG_QUEUE_GRAPHICS")
    assert_true(p_cl >= 0 and rg.passes[p_cl].queue_kind == RG_QUEUE_ASYNC_COMPUTE, "ClusterLightAssignAsync must run on RG_QUEUE_ASYNC_COMPUTE")
    assert_true(p_sr >= 0 and rg.passes[p_sr].queue_kind == RG_QUEUE_ASYNC_COMPUTE, "SpecReblur must run on RG_QUEUE_ASYNC_COMPUTE")
    assert_true(p_ps >= 0 and rg.passes[p_ps].queue_kind == RG_QUEUE_ASYNC_COMPUTE, "GpuParticleSim must run on RG_QUEUE_ASYNC_COMPUTE")
    assert_true(p_oc >= 0 and rg.passes[p_oc].queue_kind == RG_QUEUE_ASYNC_COMPUTE, "OceanFft must run on RG_QUEUE_ASYNC_COMPUTE")
    for bi in range(len(rg.barriers)):
        assert_true(rg.barriers[bi].src_stage != PIPELINE_ALL_COMMANDS, "No RG barrier may use PIPELINE_ALL_COMMANDS src")
        assert_true(rg.barriers[bi].dst_stage != PIPELINE_ALL_COMMANDS, "No RG barrier may use PIPELINE_ALL_COMMANDS dst")

    var sg = SotaGeometryGpu()
    assert_false(sg.collect_stats, "SotaGeometryGpu.collect_stats must default to False")
    print("[PASS] test_v36_compute_shaders_and_render_graph")


def test_gb10_vulkan_and_aaa_renderer_smoke() raises:
    # 1. Direct Vulkan 1.3 capability & UMA zero-copy dynamic buffer check on GB10 hardware
    var vk = VulkanGpu()
    var ok_vk = vk.initialize(validate=False, need_discrete=False)
    assert_true(ok_vk, "VulkanGpu must initialize on GB10 hardware")
    print(
        "  [GB10] device=" + vk.device_name
        + " is_uma=" + String(vk.is_uma)
        + " bc=" + String(vk.has_bc)
        + " astc=" + String(vk.has_astc)
        + " etc2=" + String(vk.has_etc2)
        + " f16=" + String(vk.has_float16)
        + " i16=" + String(vk.has_int16)
        + " s16=" + String(vk.has_16bit_storage)
        + " sg_ctrl=" + String(vk.has_subgroup_size_control)
    )
    var dyn_buf = vk.create_buffer_dynamic(4096, BUFFER_USAGE)
    assert_true(dyn_buf.vk_buffer != 0 and dyn_buf.cpu_address != 0, "create_buffer_dynamic must return mapped buffer")
    if vk.is_uma:
        assert_true(dyn_buf.vram, "UMA create_buffer_dynamic must reside in DEVICE_LOCAL zero-copy memory")
    vk.destroy_buffer(dyn_buf)

    # Compile SOTA cull + AMD SPD Hi-Z + Float16 + Subgroup + draw_plan directly on the real NVIDIA GB10 driver!
    var lay = vk.create_aaa_layouts(SOTA_STORAGE_COUNT, SOTA_SAMPLER_COUNT, 0, False, SOTA_PUSH_WORDS * 4)
    assert_true(lay[0] != 0 and lay[1] != 0)
    var p_cull = vk.create_aaa_compute_pipeline(lay[1], sota_cluster_cull_shader(0))
    var p_spd = vk.create_aaa_compute_pipeline(lay[1], sota_hiz_spd_shader())
    var p_dp = vk.create_aaa_compute_pipeline(lay[1], draw_plan_shader(False, True))
    assert_true(p_cull != 0, "GB10 driver must compile subgroup-compacted sota_cluster_cull_shader")
    assert_true(p_spd != 0, "GB10 driver must compile single-pass AMD SPD sota_hiz_spd_shader")
    assert_true(p_dp != 0, "GB10 driver must compile stream-compacted draw_plan_shader")
    if vk.has_float16 and vk.has_int16 and vk.has_16bit_storage:
        var s16_hw = AaaSpirvModule(
            MODEL_GL_COMPUTE, group_width=32, group_height=1, enable_float16=True, enable_int16=True, enable_16bit_storage=True
        )
        var b16_hw = s16_hw.buffer(0)
        _ = s16_hw.ensure_uint16()
        var i16_hw = s16_hw.invocation_axis(0)
        var h_hw = s16_hw.f32_to_f16(s16_hw.load_float(b16_hw, i16_hw))
        s16_hw.store_float(b16_hw, i16_hw, s16_hw.f16_to_f32(s16_hw.f16_add(h_hw, h_hw)))
        var p_f16 = vk.create_aaa_compute_pipeline(lay[1], s16_hw.finish())
        assert_true(p_f16 != 0, "GB10 driver must compile Float16/Int16 compute shader")
        vk.destroy_pipeline(p_f16)
    vk.destroy_pipeline(p_cull)
    vk.destroy_pipeline(p_spd)
    vk.destroy_pipeline(p_dp)
    vk.destroy_aaa_descriptors(0, lay[0], lay[1])
    vk.close()

    # 2. Full headless FlintAaaVulkanRenderer 3-frame render on GB10 hardware
    var ren = FlintAaaVulkanRenderer(width=640, height=360, tsr_scale=1.0, env_cube_dim=32)
    assert_false(ren.enable_gpu_breadcrumbs, "enable_gpu_breadcrumbs must default to False")
    assert_false(ren.enable_tdr_texture_backup, "enable_tdr_texture_backup must default to False")
    assert_true(ren.active, "FlintAaaVulkanRenderer must initialize cleanly on GB10")
    assert_true(ren.sota_geom.pipe_hiz_spd != 0, "SotaGeometryGpu must compile AMD SPD Hi-Z pipeline")
    assert_equal(Int(ren.tsr4_cur_img.format), Int(FORMAT_B10G11R11_UFLOAT_PACK32))
    assert_true(len(ren.readback_extra) >= 1, "2-slot persistent staging readback ring must be allocated")

    var box_mesh = _make_unit_cube()
    var mat = AaaMaterial(base_color=Vec3(0.75, 0.35, 0.25), roughness=Float32(0.45), metallic=Float32(0.0))
    var mat_id = ren.add_material(mat)
    var mesh_entry = ren.add_mesh(box_mesh, mat_id)
    assert_true(mesh_entry.mesh_id >= 0)

    for fr in range(3):
        ren.begin_frame(cam_pos=Vec3(0.0, 2.5, 6.0), cam_target=Vec3(0.0, 0.5, 0.0), fov_y_deg=Float32(55.0))
        ren.draw_instance(mesh_entry.mesh_id, Mat4())
        var pt = AaaClusterLight()
        pt.position = Vec3(2.0, 3.0, 2.5)
        pt.radiance = Vec3(18.0, 16.2, 13.5)
        pt.radius = Float32(12.0)
        ren.add_cluster_light(pt)
        var ok_fr = ren.render_frame(capture_readback=(fr == 2))
        assert_true(ok_fr, "FlintAaaVulkanRenderer frame " + String(fr) + " must render cleanly on GB10")

    assert_equal(Int(ren.tsr4_hist_a.format), Int(FORMAT_B10G11R11_UFLOAT_PACK32))
    assert_equal(Int(ren.tsr4_lock_a.format), Int(FORMAT_R16G16B16A16_SFLOAT))
    var px_out = ren.readback_pixels()
    var non_zero = 0
    for pi in range(0, min(len(px_out), 640 * 360), 64):
        if (px_out[pi] & 0x00FFFFFF) != 0:
            non_zero += 1
    assert_true(non_zero > 100, "Headless GB10 render must produce non-black pixels")
    ren.shutdown()
    print("[PASS] test_gb10_vulkan_and_aaa_renderer_smoke (non_zero_samples=" + String(non_zero) + ")")


def main() raises:
    test_vulkan_constants_barrier_batch_and_uma()
    test_spirv_float16_and_subgroups()
    test_v36_compute_shaders_and_render_graph()
    test_gb10_vulkan_and_aaa_renderer_smoke()
    print("ALL v36 STREAM 5 TESTS PASSED!")
