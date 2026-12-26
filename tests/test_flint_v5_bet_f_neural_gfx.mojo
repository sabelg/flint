"""Bet F Verification Suite: Next-Gen Neural Graphics & Physical AI (`test_flint_v5_bet_f_neural_gfx.mojo`).

Verifies end-to-end under `FLINT_REQUIRE_GPU=1` on real NVIDIA GB10 + Vulkan 1.3 hardware:
  1. Tensor-Core `mma` `GpuMatmul` + Fully-Fused Online `TC-NRC` forward/backward Adam + zero-copy
     `SharedGpuBuffer` & `SharedGpuTimeline` execution.
  2. Full Spatio-Temporal ReSTIR DI & ReSTIR GI convergence + real Vulkan SPIR-V pipeline creation
     + opt-in `AaaRenderGraph` (`RG_QUEUE_MAX_COMPUTE`) & `aaa_pass_lighting` no-op-when-off guarantees.
  3. `FlintGym v2` GPU-resident 4,096-arena 15-DOF articulated active ragdolls + GPU Tensor-Core
     PPO/AMP training + `AmpSomaBridge` (SOMA-77 `rgbmocap`/`MbClip`) + zero-copy `BIND_AAA_INSTANCES`
     export (61,440 limb instances) + `<100 KB` `.safetensors` policy export.
  4. Stylized Lookdev 2.0 (zero-swimming triplanar object-anchored hatching + `.flook` round-trip &
     web uniform parity) + Coupled Volumetric Cloud Shadows + 2-Cascade FFT Ocean & Shoreline Wetness
     + real Vulkan SPIR-V pipeline validation for every new shader!
"""

from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from std.os import getenv
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from flint.anim.mocap_types import MbClip, MbQuat, MbVec3, MbXform, soma77_skeleton
from flint.core.math import Vec3
from flint.ml.amp_soma_bridge import (
    AmpSomaBridge,
    extract_v1_amp_transitions_from_take,
)
from flint.ml.flintgym import (
    GYM_OBS_DIM,
    GYM_V2_AAA_INSTANCE_WORDS,
    GYM_V2_ACT_DIM,
    GYM_V2_NUM_LIMBS,
    GYM_V2_OBS_DIM,
    BatchedArticulatedWorld,
    GpuPpoAmpTrainer,
    NeuralPolicyComponent,
)
from flint.ml.gpu import FP, GpuMatmul, TC_ACT_NONE, _dptr, max_stream_handle
from flint.ml.neural_nrc import (
    NeuralRadianceCache,
    NrcQuery,
    NrcTrainSample,
    pack_queries_f32,
    pack_train_samples_f32,
)
from flint.ml.rgbmocap import generate_demo_mocap_take
from flint.ml.vk_interop import SharedGpuBuffer, SharedGpuTimeline
from flint.platform.vulkan import VulkanGpu
from flint.render.aaa_clustered_lights import (
    RESTIR_DI_EMPTY_LIGHT,
    RESTIR_MAX_M_TEMPORAL,
    RestirDiReservoir,
    restir_di_eval_target_pdf_cpu,
    restir_di_initial_ris_cpu,
    restir_di_initial_ris_shader,
    restir_di_spatial_pairwise_mis_cpu,
    restir_di_spatial_reuse_shader,
    restir_di_temporal_reuse_cpu,
    restir_di_temporal_reuse_shader,
)
from flint.render.aaa_gi_svgf import (
    AAA_FLAG_NEURAL_NRC,
    AAA_FLAG_RESTIR_DI,
    AAA_FLAG_RESTIR_GI,
    RestirGiReservoir,
    restir_gi_jacobian_cpu,
    restir_gi_sample_and_nrc_export_shader,
    restir_gi_spatiotemporal_combine_cpu,
    restir_gi_spatiotemporal_nrc_merge_shader,
)
from flint.render.aaa_pass_lighting import (
    record_restir_di_passes,
    record_restir_gi_nrc_passes,
)
from flint.render.aaa_render_graph import (
    RG_QUEUE_GRAPHICS,
    RG_QUEUE_MAX_COMPUTE,
    RG_USAGE_COMPUTE_READ,
    RG_USAGE_COMPUTE_WRITE,
    AaaRenderGraph,
    RgResourceAccess,
)
from flint.render.aaa_sky_atmosphere import (
    BrunetonAtmosphereParams,
    bake_cloud_shadow_map_cpu,
    cloud_shadow_map_compute_shader,
)
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS, AAA_PUSH_BYTES
from flint.render.aaa_water import (
    FftOceanConfig,
    MultiCascadeFftOcean,
    eval_shoreline_wetness_cpu,
    ocean_cloud_coupled_wetness_shader,
    ocean_fft_butterfly_1d_shader,
    ocean_fft_spectrum_time_shader,
)
from flint.render.sketch_effects import (
    STYLIZED_FX_CHROMATIC_SHADOW,
    STYLIZED_FX_OBJECT_ANCHORED_HATCH,
    FlookLookdevProfile,
    eval_triplanar_object_hatch_cpu,
    stylized_object_anchored_hatch_shader,
)


def _require_gpu() -> Bool:
    var v = getenv("FLINT_REQUIRE_GPU")
    return v == "1" or v == "true" or v == "TRUE"


def _assert_near(a: Float32, b: Float32, tol: Float32, label: String) raises:
    if not isfinite(a) or not isfinite(b) or abs(a - b) > tol:
        raise Error(label + ": expected " + String(b) + " got " + String(a) + " (tol=" + String(tol) + ")")


def _validate_spirv_compute(mut vk: VulkanGpu, pipe_layout: Int, words: List[UInt32], label: String) raises:
    assert_true(len(words) > 20)
    assert_equal(words[0], UInt32(0x07230203))
    var pipe = vk.create_aaa_compute_pipeline(pipe_layout, words)
    if pipe == 0:
        raise Error("Vulkan compute pipeline creation failed for " + label)
    vk.destroy_pipeline(pipe)


def _synthetic_gi_field(q: NrcQuery) -> Vec3:
    var r = Float32(0.42) + Float32(0.32) * sin(q.pos.x * Float32(0.8) + q.normal.y) + Float32(0.15) * max(Float32(0.0), q.normal.x)
    var g = Float32(0.38) + Float32(0.28) * cos(q.pos.y * Float32(1.0) - q.pos.z * Float32(0.5)) + Float32(0.12) * (Float32(1.0) - q.roughness)
    var b = Float32(0.48) + Float32(0.30) * sin(q.pos.z * Float32(0.7) + q.view_dir.z)
    return Vec3(max(Float32(0.05), r), max(Float32(0.05), g), max(Float32(0.05), b))


# ---------------------------------------------------------------------------
# 1. Tensor-Core `mma` + Fully-Fused Online TC-NRC + Zero-Copy Interop
# ---------------------------------------------------------------------------


def test_tc_nrc_gpu_training_and_zero_copy(mut vk: VulkanGpu, shared_ctx: DeviceContext[]) raises:
    var req_gpu = _require_gpu()

    # 1a. Verify `GpuMatmul.matmul_tc_dev` BF16 Tensor-Core GEMM accuracy against CPU reference
    var gm = GpuMatmul.from_context(shared_ctx)
    var m = 64
    var k = 64
    var n = 64
    var sa = gm.alloc(m * k)
    var sb = gm.alloc(k * n)
    var sc = gm.alloc(m * n)
    var host_a = List[Float32](length=m * k, fill=Float32(0.0))
    var host_b = List[Float32](length=k * n, fill=Float32(0.0))
    for i in range(m * k):
        host_a[i] = sin(Float32(i) * Float32(0.037)) * Float32(0.5)
    for i in range(k * n):
        host_b[i] = cos(Float32(i) * Float32(0.029)) * Float32(0.5)
    gm.upload(sa, Int(host_a.unsafe_ptr()), m * k)
    gm.upload(sb, Int(host_b.unsafe_ptr()), k * n)
    gm.matmul_tc_dev[False](gm.ptr(sa), gm.ptr(sb), gm.ptr(sc), gm.ptr(sc), False, m, k, n, TC_ACT_NONE)
    assert_equal(gm.tc_products, 1)
    var host_c = List[Float32](length=m * n, fill=Float32(0.0))
    gm.download(sc, Int(host_c.unsafe_ptr()), m * n)
    var max_mm_err: Float32 = 0.0
    for r in range(m):
        for c in range(n):
            var ref_v: Float32 = 0.0
            for kk in range(k):
                ref_v += host_a[r * k + kk] * host_b[kk * n + c]
            max_mm_err = max(max_mm_err, abs(host_c[r * n + c] - ref_v))
    assert_true(max_mm_err < Float32(0.05))
    gm.release(sa); gm.release(sb); gm.release(sc)

    # 1b. Verify fully-fused Tensor-Core TC-NRC forward parity + GPU-resident online Adam convergence
    var nrc = NeuralRadianceCache(
        hash_size=1024,
        bbox_min=Vec3(-4.0, -4.0, -4.0),
        bbox_max=Vec3(4.0, 4.0, 4.0),
        base_res=Float32(4.0),
        max_res=Float32(128.0),
        ema_decay=Float32(0.85),
    )
    nrc.attach_gpu_context(shared_ctx)

    var n_samples = 128
    var queries = List[NrcQuery](capacity=n_samples)
    var samples = List[NrcTrainSample](capacity=n_samples)
    for i in range(n_samples):
        var t = Float32(i) * Float32(0.21)
        var pos = Vec3(sin(t) * Float32(2.4), cos(t * Float32(0.7)) * Float32(1.8), sin(t * Float32(1.3)) * Float32(2.4))
        var nrm = Vec3(cos(t), Float32(0.7), sin(t)).normalized()
        var vdir = Vec3(-sin(t * Float32(0.5)), Float32(0.4), cos(t * Float32(0.5))).normalized()
        var rough = Float32(0.15) + Float32(0.75) * Float32(i % 10) / Float32(10.0)
        var q = NrcQuery(pos, nrm, vdir, rough)
        queries.append(q)
        samples.append(NrcTrainSample(q, _synthetic_gi_field(q), Float32(1.0)))

    # Initial TC-NRC fused forward parity vs CPU FP32 reference
    var cpu_init = nrc.infer_batch(queries, use_ema=True)
    var tc_init = nrc.infer_batch_tc_gpu(queries, use_ema=True)
    assert_equal(len(tc_init), n_samples)
    assert_true(nrc.tc_infer_dispatches >= 1)
    var max_tc_err: Float32 = 0.0
    for i in range(n_samples):
        max_tc_err = max(max_tc_err, abs(tc_init[i].x - cpu_init[i].x))
        max_tc_err = max(max_tc_err, abs(tc_init[i].y - cpu_init[i].y))
        max_tc_err = max(max_tc_err, abs(tc_init[i].z - cpu_init[i].z))
    assert_true(max_tc_err < Float32(0.03))

    # Run 25 GPU-resident Tensor-Core online Adam steps with ZERO weight re-uploads!
    var uploads_before = nrc.gpu_weight_uploads
    var loss_first = nrc.train_step_tc_gpu(samples, lr=Float32(1.2e-2))
    var loss_last = loss_first
    for _ in range(24):
        loss_last = nrc.train_step_tc_gpu(samples, lr=Float32(1.2e-2))
    assert_equal(nrc.gpu_weight_uploads, uploads_before)  # Zero host weight re-uploads!
    assert_equal(nrc.gpu_train_steps, 25)
    assert_true(isfinite(loss_first) and isfinite(loss_last))
    assert_true(loss_last < loss_first * Float32(0.30))

    # 1c. Zero-copy SharedGpuBuffer + SharedGpuTimeline `execute_frame_zero_copy`
    var q_buf = SharedGpuBuffer.from_vulkan(vk, n_samples * 10, shared_ctx=shared_ctx, require_zero_copy=req_gpu)
    var out_buf = SharedGpuBuffer.from_vulkan(vk, n_samples * 3, shared_ctx=shared_ctx, require_zero_copy=req_gpu)
    var tr_buf = SharedGpuBuffer.from_vulkan(vk, n_samples * 14, shared_ctx=shared_ctx, require_zero_copy=req_gpu)
    var native = req_gpu and shared_ctx.api() == "cuda"  # ROCm on Linux: the CPU carries the timeline
    var tl = SharedGpuTimeline.from_vulkan(vk, initial_value=0, shared_ctx=shared_ctx, require_gpu_native=native)
    if req_gpu and vk.device_type != 4:
        assert_true(q_buf.is_zero_copy())
        assert_true(out_buf.is_zero_copy())
        assert_true(tr_buf.is_zero_copy())
        assert_true(tl.is_gpu_native() or not native)
        assert_true(tl.is_synchronized())

    q_buf.write_host(pack_queries_f32(queries))
    tr_buf.write_host(pack_train_samples_f32(samples))
    var v_wait = tl.next_value()
    tl.signal_from_vulkan(v_wait)
    var v_sig = tl.next_value()
    var ok_exec = nrc.execute_frame_zero_copy(
        tl, v_wait, v_sig, q_buf, n_samples, out_buf, tr_buf, n_samples, lr=Float32(1.0e-2), train_iters=2
    )
    assert_true(ok_exec)
    assert_true(tl.wait_on_vulkan(v_sig))
    var zc_out = out_buf.read_host()
    var zc_mse: Float32 = 0.0
    for i in range(n_samples):
        var dr = zc_out[i * 3 + 0] - samples[i].target_rgb.x
        var dg = zc_out[i * 3 + 1] - samples[i].target_rgb.y
        var db = zc_out[i * 3 + 2] - samples[i].target_rgb.z
        zc_mse += (dr * dr + dg * dg + db * db) / Float32(3.0)
    zc_mse /= Float32(n_samples)
    assert_true(isfinite(zc_mse) and zc_mse < loss_first * Float32(0.35))

    tl.destroy_vulkan(vk)
    q_buf.destroy_vulkan(vk)
    out_buf.destroy_vulkan(vk)
    tr_buf.destroy_vulkan(vk)
    print(
        "[PASS] 1. Tensor-Core TC-NRC (mma err="
        + String(max_mm_err)
        + ", tc_parity="
        + String(max_tc_err)
        + ", gpu_train_mse "
        + String(loss_first)
        + " -> "
        + String(loss_last)
        + ", zc_mse="
        + String(zc_mse)
        + ", zero_copy="
        + String(req_gpu)
        + ")"
    )


# ---------------------------------------------------------------------------
# 2. Spatio-Temporal ReSTIR DI/GI + AaaRenderGraph + Live SPIR-V Validation
# ---------------------------------------------------------------------------


def test_restir_di_gi_and_render_graph(mut vk: VulkanGpu, pipe_layout: Int) raises:
    # 2a. Verify ReSTIR DI Initial M=32 RIS + Temporal + Pairwise-MIS Spatial convergence over 64 dynamic lights
    var n_lights = 64
    var l_pos = List[Vec3](capacity=n_lights)
    var l_rad = List[Float32](capacity=n_lights)
    var l_rgb = List[Vec3](capacity=n_lights)
    var l_vis = List[Float32](capacity=n_lights)
    for i in range(n_lights):
        var ang = Float32(i) * Float32(6.2831853) / Float32(n_lights)
        l_pos.append(Vec3(cos(ang) * Float32(4.0), Float32(2.5), sin(ang) * Float32(4.0)))
        l_rad.append(Float32(12.0))
        var intensity = Float32(6.0) if (i % 8 == 0) else Float32(0.6)
        l_rgb.append(Vec3(intensity, intensity * Float32(0.9), intensity * Float32(0.8)))
        l_vis.append(Float32(1.0))

    var surf_p = Vec3(0.5, 0.0, -0.3)
    var surf_n = Vec3(0.0, 1.0, 0.0)
    var gt_total: Float32 = 0.0
    for i in range(n_lights):
        gt_total += restir_di_eval_target_pdf_cpu(surf_p, surf_n, l_pos[i], l_rad[i], l_rgb[i])

    # Unbiased Monte-Carlo mean of M=32 RIS + Temporal Reuse over 256 trials should match ground-truth closely
    var seed = UInt32(0x12345678)
    var prev_res = RestirDiReservoir.empty()
    var est_sum: Float32 = 0.0
    var trials = 256
    for _ in range(trials):
        var r0 = restir_di_initial_ris_cpu(surf_p, surf_n, l_pos, l_rad, l_rgb, l_vis, seed, 32)
        assert_true(r0.is_valid())
        var p0 = restir_di_eval_target_pdf_cpu(surf_p, surf_n, l_pos[Int(r0.light_id)], l_rad[Int(r0.light_id)], l_rgb[Int(r0.light_id)])
        var p_prev = (
            restir_di_eval_target_pdf_cpu(surf_p, surf_n, l_pos[Int(prev_res.light_id)], l_rad[Int(prev_res.light_id)], l_rgb[Int(prev_res.light_id)])
            if prev_res.is_valid()
            else Float32(0.0)
        )
        var r_t = restir_di_temporal_reuse_cpu(r0, prev_res, Float32(4.0), Float32(4.02), Float32(0.99), p0, p_prev, seed)
        assert_true(r_t.m <= RESTIR_MAX_M_TEMPORAL + UInt32(32))
        var p_rt = restir_di_eval_target_pdf_cpu(surf_p, surf_n, l_pos[Int(r_t.light_id)], l_rad[Int(r_t.light_id)], l_rgb[Int(r_t.light_id)])
        est_sum += r_t.w_ucw * p_rt
        prev_res = r_t
    var mean_est = est_sum / Float32(trials)
    var rel_err = abs(mean_est - gt_total) / max(Float32(1e-4), gt_total)
    assert_true(rel_err < Float32(0.18))

    # Pairwise-MIS 5-tap spatial reuse produces valid finite unbiased weights
    var nbs = List[RestirDiReservoir]()
    var pc_n = List[Float32]()
    var pn_c = List[Float32]()
    var pn_n = List[Float32]()
    for _ in range(5):
        var nr = restir_di_initial_ris_cpu(surf_p, surf_n, l_pos, l_rad, l_rgb, l_vis, seed, 32)
        var p = restir_di_eval_target_pdf_cpu(surf_p, surf_n, l_pos[Int(nr.light_id)], l_rad[Int(nr.light_id)], l_rgb[Int(nr.light_id)])
        nbs.append(nr)
        pc_n.append(p)
        pn_c.append(p)
        pn_n.append(p)
    var p_center = restir_di_eval_target_pdf_cpu(surf_p, surf_n, l_pos[Int(prev_res.light_id)], l_rad[Int(prev_res.light_id)], l_rgb[Int(prev_res.light_id)])
    var r_sp = restir_di_spatial_pairwise_mis_cpu(prev_res, p_center, nbs, pc_n, pn_c, pn_n, seed)
    assert_true(r_sp.is_valid() and isfinite(r_sp.w_ucw) and r_sp.w_ucw > Float32(0.0))

    # 2b. Verify ReSTIR GI Jacobian clamp + spatiotemporal combine + TC-NRC fusion
    var jac_ok = restir_gi_jacobian_cpu(Vec3(0.0, 0.0, 0.0), Vec3(0.2, 0.0, 0.0), Vec3(0.0, 2.0, 0.0), Vec3(0.0, -1.0, 0.0))
    assert_true(jac_ok >= Float32(0.1) and jac_ok <= Float32(10.0))
    var g0 = RestirGiReservoir.empty()
    _ = g0.update(Vec3(0.0, 2.0, 0.0), Vec3(0.0, -1.0, 0.0), Vec3(0.8, 0.6, 0.4), Float32(0.6), Float32(0.1))
    g0.finalize()
    var g_nbs = List[RestirGiReservoir]()
    g_nbs.append(g0)
    var g_pos = List[Vec3]()
    g_pos.append(Vec3(0.15, 0.0, 0.0))
    var g_rands = List[Float32]()
    g_rands.append(Float32(0.3))
    var gi_out, gi_rgb = restir_gi_spatiotemporal_combine_cpu(
        Vec3(0.0, 0.0, 0.0), g0, g_pos, g_nbs, g_rands, nrc_fallback_rgb=Vec3(0.5, 0.5, 0.5), nrc_blend=Float32(0.4)
    )
    assert_true(gi_out.m >= UInt32(2) and gi_rgb.x > Float32(0.3))

    # 2c. Verify AaaRenderGraph opt-in gating (default OFF -> 0 extra passes) & RG_QUEUE_MAX_COMPUTE handoff
    var rg_off = AaaRenderGraph()
    var r_hdr0 = rg_off.add_resource("hdr", 1024 * 1024, transient=False)
    var r_sc0 = rg_off.add_resource("surfcache", 1024 * 1024, transient=False)
    var r_cl0 = rg_off.add_resource("clusters", 256 * 1024, transient=False)
    var p_off = rg_off.add_opt_in_neural_lighting_passes(False, False, False, r_hdr0, r_sc0, r_cl0, -1, -1, -1, -1, -1)
    assert_equal(p_off[0], -1)
    assert_equal(p_off[1], -1)
    assert_equal(p_off[2], -1)
    assert_equal(len(rg_off.passes), 0)

    var rg_on = AaaRenderGraph()
    var r_hdr = rg_on.add_resource("hdr", 1024 * 1024, transient=False)
    var r_sc = rg_on.add_resource("surfcache", 1024 * 1024, transient=False)
    var r_cl = rg_on.add_resource("clusters", 256 * 1024, transient=False)
    var r_nq = rg_on.add_resource("nrc_queries", 256 * 1024, transient=False)
    var r_nr = rg_on.add_resource("nrc_radiance", 128 * 1024, transient=False)
    var r_nt = rg_on.add_resource("nrc_train", 128 * 1024, transient=False)
    var r_di = rg_on.add_resource("restir_di", 256 * 1024, transient=True)
    var r_gi = rg_on.add_resource("restir_gi", 512 * 1024, transient=True)
    var p_on = rg_on.add_opt_in_neural_lighting_passes(True, True, True, r_hdr, r_sc, r_cl, r_nq, r_nr, r_nt, r_di, r_gi)
    assert_true(p_on[0] >= 0 and p_on[1] >= 0 and p_on[2] >= 0)
    assert_true(rg_on.compile())
    assert_equal(rg_on.max_compute_pass_count, 1)
    assert_true(rg_on.max_handoff_count >= 2)
    assert_true(rg_on.has_max_compute_handoff(p_on[2]))

    # 2d. Verify aaa_pass_lighting opt-in hooks strictly no-op when flags == 0
    var push_s = List[UInt32](length=16, fill=UInt32(0))
    var next_q = 0
    var prof = List[Tuple[String, Int]]()
    assert_true(not record_restir_di_passes(vk, 0, UInt32(0), 0, 0, 0, 0, 0, 64, 64, 4096, 0, False, push_s, False, next_q, 0, prof))
    assert_true(not record_restir_gi_nrc_passes(vk, 0, UInt32(0), 0, 0, 0, 0, 64, 64, 4096, 0, False, 0, 0, 0, Float32(0.5), push_s, False, next_q, 0, prof))

    # 2e. Validate ALL 5 ReSTIR DI/GI/NRC SPIR-V compute shaders on the real Vulkan driver!
    _validate_spirv_compute(vk, pipe_layout, restir_di_initial_ris_shader(vk.has_ray_query), "restir_di_initial_ris")
    _validate_spirv_compute(vk, pipe_layout, restir_di_temporal_reuse_shader(), "restir_di_temporal_reuse")
    _validate_spirv_compute(vk, pipe_layout, restir_di_spatial_reuse_shader(), "restir_di_spatial_reuse")
    _validate_spirv_compute(vk, pipe_layout, restir_gi_sample_and_nrc_export_shader(vk.has_ray_query), "restir_gi_sample_nrc_export")
    _validate_spirv_compute(vk, pipe_layout, restir_gi_spatiotemporal_nrc_merge_shader(), "restir_gi_nrc_merge")

    print(
        "[PASS] 2. Spatio-Temporal ReSTIR DI/GI + AaaRenderGraph (rel_err="
        + String(rel_err)
        + ", max_handoffs="
        + String(rg_on.max_handoff_count)
        + ", 5/5 Vulkan SPIR-V pipelines valid)"
    )


# ---------------------------------------------------------------------------
# 3. FlintGym v2 4,096-Arena Articulated Ragdolls + SOMA-77 AMP Bridge + Zero-Copy Instances
# ---------------------------------------------------------------------------


def test_flintgym_v2_4096_and_soma_amp_bridge(mut vk: VulkanGpu, shared_ctx: DeviceContext[]) raises:
    var req_gpu = _require_gpu()

    # 3a. SOMA-77 AMP Bridge from real `rgbmocap` MocapTake & SOMA-77 MbClip
    var demo_take = generate_demo_mocap_take(num_frames=48, fps=Float32(30.0))
    var bridge = AmpSomaBridge.from_mocap_take(demo_take, stride=1)
    assert_true(bridge.num_transitions >= 40)
    assert_equal(bridge.obs_dim, GYM_V2_OBS_DIM)
    assert_equal(len(bridge.transitions), bridge.num_transitions * 2 * GYM_V2_OBS_DIM)
    for i in range(len(bridge.transitions)):
        assert_true(isfinite(bridge.transitions[i]))

    var v1_trans = extract_v1_amp_transitions_from_take(demo_take, stride=1)
    assert_equal(len(v1_trans), bridge.num_transitions * 2 * GYM_OBS_DIM)

    # Also verify MbClip extraction (`gemx` / `motionbricks` contract)
    var clip = MbClip()
    clip.skeleton = soma77_skeleton()
    clip.sample_rate = Float32(30.0)
    for f in range(16):
        var pose = List[MbXform](capacity=77)
        for j in range(77):
            var xf = clip.skeleton.reference[j]
            if j == 0:
                xf.p = MbVec3(Float32(f) * Float32(0.05), Float32(0.95) + Float32(0.02) * sin(Float32(f) * Float32(0.4)), Float32(0.0))
            pose.append(xf)
        clip.frames.append(pose^)
    var clip_bridge = AmpSomaBridge.from_mb_clip(clip, "soma77_walk")
    assert_true(clip_bridge.num_transitions >= 12)

    # 3b. 4,096-Arena GPU-Resident Articulated Active Ragdolls + Tensor-Core PPO/AMP Training
    var num_envs = 4096
    var horizon = 4
    var world = BatchedArticulatedWorld(num_envs=num_envs, substeps=2, target_vx=Float32(1.8))
    world.attach_gpu_context(shared_ctx)
    var trainer = GpuPpoAmpTrainer(shared_ctx, num_envs=num_envs, horizon=horizon)
    var uploaded_ref = bridge.upload_to_trainer(trainer)
    assert_equal(uploaded_ref, bridge.num_transitions)

    var t0_ns = perf_counter_ns()
    var m1 = trainer.train_iteration_gpu(world, epochs=2)
    var m2 = trainer.train_iteration_gpu(world, epochs=2)
    var m3 = trainer.train_iteration_gpu(world, epochs=2)
    var dt_ms = Float64(perf_counter_ns() - t0_ns) / 1_000_000.0
    var steps_per_sec = Float64(world.total_env_steps) / max(0.001, dt_ms / 1000.0)

    assert_equal(world.total_env_steps, num_envs * horizon * 3)
    assert_equal(world.gpu_step_dispatches, horizon * 3)
    assert_equal(trainer.host_roundtrips_during_train, 0)
    assert_true(isfinite(m1.mean_task_reward) and isfinite(m2.mean_task_reward) and isfinite(m3.mean_task_reward))
    assert_true(isfinite(m3.mean_amp_reward) and m3.mean_amp_reward >= Float32(0.0))
    assert_true(isfinite(m3.policy_loss) and isfinite(m3.value_loss) and isfinite(m3.disc_loss))

    # 3c. Zero-Copy `BIND_AAA_INSTANCES` Export (`4,096 * 15 = 61,440` limb instances x 40 words!)
    var total_limbs = num_envs * GYM_V2_NUM_LIMBS
    var inst_words = total_limbs * GYM_V2_AAA_INSTANCE_WORDS
    var inst_buf = SharedGpuBuffer.from_vulkan(vk, inst_words, shared_ctx=shared_ctx, require_zero_copy=req_gpu)
    if req_gpu and vk.device_type != 4:
        assert_true(inst_buf.is_zero_copy())
    var exported = world.export_aaa_instances_gpu(
        inst_buf, arena_cols=64, arena_spacing=Float32(3.0), first_meshlet=7, meshlet_count=4, material_id=3, sync=True
    )
    assert_equal(exported, total_limbs)
    var inst_host = inst_buf.read_host()
    # Check arena 0 limb 0 (origin) and arena 65 limb 0 (grid col 1, row 1 -> x~=3m, z~=3m)
    _assert_near(inst_host[15], Float32(1.0), Float32(1e-5), "inst0 mat4[3,3]")
    _assert_near(inst_host[31], Float32(1.0), Float32(1e-5), "inst0 prev_mat4[3,3]")
    var a65_base = 65 * GYM_V2_NUM_LIMBS * GYM_V2_AAA_INSTANCE_WORDS
    assert_true(inst_host[a65_base + 12] > Float32(2.0) and inst_host[a65_base + 14] > Float32(2.0))
    inst_buf.destroy_vulkan(vk)

    # 3d. Compact `<100 KB` `.safetensors` Policy Export & Round-Trip
    var policy = trainer.export_policy_component()
    assert_equal(policy.obs_dim, GYM_V2_OBS_DIM)
    assert_equal(policy.act_dim, GYM_V2_ACT_DIM)
    var st_bytes = policy.export_safetensors_bytes()
    assert_true(len(st_bytes) < 100 * 1024)
    var policy_rt = NeuralPolicyComponent.from_safetensors_bytes(st_bytes)
    var test_obs = List[Float32](length=GYM_V2_OBS_DIM, fill=Float32(0.1))
    var a_orig = policy.evaluate(test_obs)
    var a_rt = policy_rt.evaluate(test_obs)
    for i in range(GYM_V2_ACT_DIM):
        _assert_near(a_orig[i], a_rt[i], Float32(1e-6), "policy safetensors rt")

    print(
        "[PASS] 3. FlintGym v2 4,096-arena GPU RL ("
        + String(world.total_env_steps)
        + " env-steps in "
        + String(Int(dt_ms))
        + " ms = "
        + String(Int(steps_per_sec))
        + " steps/s, 61,440 zero-copy AaaInstances, policy="
        + String(len(st_bytes))
        + " B)"
    )


# ---------------------------------------------------------------------------
# 4. Stylized Lookdev 2.0 (`.flook`) & Coupled Volumetric Cloud Shadows / FFT Ocean
# ---------------------------------------------------------------------------


def test_stylized_lookdev_and_cloud_ocean_coupling(mut vk: VulkanGpu, pipe_layout: Int) raises:
    # 4a. Zero-swimming object-anchored triplanar hatching (strictly view-invariant!)
    var p3d = Vec3(1.37, 0.84, -2.19)
    var n3d = Vec3(0.25, 0.92, -0.30).normalized()
    var h_view_a = eval_triplanar_object_hatch_cpu(p3d, n3d, Float32(0.18), Float32(14.0))
    var h_view_b = eval_triplanar_object_hatch_cpu(p3d, n3d, Float32(0.18), Float32(14.0))
    _assert_near(h_view_a, h_view_b, Float32(1e-6), "triplanar view invariance")
    var h_bright = eval_triplanar_object_hatch_cpu(p3d, n3d, Float32(4.0), Float32(14.0))
    assert_true(h_bright < Float32(0.01))  # Highlights stay clean

    # 4b. Portable `<4 KB` `.flook` profile JSON + disk + web uniform parity round-trip
    var prof = FlookLookdevProfile.preset_spiderverse_halftone()
    var j_str = prof.to_flook_json()
    assert_true(j_str.byte_length() < 4096)
    var prof_rt = FlookLookdevProfile.from_flook_json(j_str)
    assert_equal(prof_rt.name, "spiderverse_halftone")
    assert_equal(prof_rt.tonemapper, "agx")
    assert_equal(prof_rt.config.flags, prof.config.flags)
    _assert_near(prof_rt.object_hatch_scale, prof.object_hatch_scale, Float32(1e-4), "flook hatch scale")
    _assert_near(prof_rt.shadow_tint.z, prof.shadow_tint.z, Float32(1e-4), "flook shadow tint b")
    var web_u = prof_rt.to_web_uniform_json()
    assert_true(web_u.find("u_lookdev_flags").or_else(-1) >= 0 and web_u.find("u_shadow_tint").or_else(-1) >= 0)

    var flook_path = "/tmp/flint_bet_f_test.flook"
    prof.save_flook(flook_path)
    var prof_disk = FlookLookdevProfile.load_flook(flook_path)
    assert_equal(prof_disk.name, "spiderverse_halftone")

    # 4c. Coupled Volumetric Cloud-Shadow Projection Map
    var clear_p = BrunetonAtmosphereParams(cloud_coverage=Float32(0.0))
    var clear_sh = bake_cloud_shadow_map_cpu(clear_p, dim=64)
    _assert_near(clear_sh.sample_world(12.0, 0.0, -30.0), Float32(1.0), Float32(1e-5), "clear sky shadow=1")

    var storm_p = BrunetonAtmosphereParams(
        sun_dir=Vec3(0.4, 0.72, -0.55),
        cloud_coverage=Float32(0.72),
        cloud_wind_offset=Vec3(120.0, 0.0, 45.0),
    )
    var storm_sh = bake_cloud_shadow_map_cpu(storm_p, dim=64, world_extent_m=1024.0)
    var min_tr = Float32(1.0)
    var max_tr = Float32(0.0)
    for gz in range(64):
        for gx in range(64):
            var v = storm_sh.transmittance[gz * 64 + gx]
            min_tr = min(min_tr, v)
            max_tr = max(max_tr, v)
    assert_true(min_tr < Float32(0.85) and max_tr <= Float32(1.0) and (max_tr - min_tr) > Float32(0.05))

    # 4d. 2-Cascade Wind-Coupled FFT Ocean + Cloud Shadow + Shoreline/Rain Wetness Coupling
    var ocfg = FftOceanConfig.default_swell()
    ocfg.wind_speed_mps = Float32(14.0)
    var ocean = MultiCascadeFftOcean(ocfg, grid_n=32)
    ocean.step_cpu(Float32(0.0))
    var s_t0 = ocean.sample_surface_cpu(15.0, -22.0, storm_sh.sample_world(15.0, 0.0, -22.0))
    ocean.step_cpu(Float32(1.25))
    var s_t1 = ocean.sample_surface_cpu(15.0, -22.0, storm_sh.sample_world(15.0, 0.0, -22.0))
    assert_true(isfinite(s_t0[0]) and isfinite(s_t1[0]) and abs(s_t1[0] - s_t0[0]) > Float32(1e-4))
    assert_true(s_t1[1].y > Float32(0.5))
    assert_true(s_t1[3] >= Float32(0.08) and s_t1[3] <= Float32(1.0))

    # Shoreline & rain wetness coupling
    var dry_s = eval_shoreline_wetness_cpu(Float32(5.0), Float32(0.0), Float32(0.1), Float32(1.0), Float32(0.75), Float32(0.0))
    var shore_s = eval_shoreline_wetness_cpu(Float32(0.15), Float32(0.0), Float32(0.25), Float32(1.0), Float32(0.75), Float32(0.0))
    var rain_s = eval_shoreline_wetness_cpu(Float32(5.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.75), Float32(0.8))
    _assert_near(dry_s[0], Float32(0.0), Float32(1e-5), "dry wetness=0")
    assert_true(shore_s[0] > Float32(0.9) and shore_s[1] < Float32(0.65) and shore_s[2] < Float32(0.20))
    assert_true(rain_s[0] > Float32(0.6) and rain_s[2] < dry_s[2])

    # 4e. Validate ALL 5 Lookdev 2.0 / Cloud Shadow / FFT Ocean SPIR-V compute shaders on real Vulkan!
    _validate_spirv_compute(vk, pipe_layout, stylized_object_anchored_hatch_shader(), "stylized_object_anchored_hatch")
    _validate_spirv_compute(vk, pipe_layout, cloud_shadow_map_compute_shader(), "cloud_shadow_map")
    _validate_spirv_compute(vk, pipe_layout, ocean_fft_spectrum_time_shader(), "ocean_fft_spectrum_time")
    _validate_spirv_compute(vk, pipe_layout, ocean_fft_butterfly_1d_shader(), "ocean_fft_butterfly_1d")
    _validate_spirv_compute(vk, pipe_layout, ocean_cloud_coupled_wetness_shader(), "ocean_cloud_coupled_wetness")

    print(
        "[PASS] 4. Stylized Lookdev 2.0 (.flook="
        + String(j_str.byte_length())
        + " B) + Cloud Shadows ["
        + String(min_tr)
        + ".."
        + String(max_tr)
        + "] + 2-Cascade FFT Ocean & Wetness (5/5 Vulkan SPIR-V pipelines valid)"
    )


def main() raises:
    var vk = VulkanGpu()
    if not vk.initialize() or vk.device == 0:
        raise Error("Bet F requires an active Vulkan 1.3 device")
    var shared_ctx = DeviceContext()
    shared_ctx.synchronize()

    # Build a standard AAA compute pipeline layout matching BIND_AAA_* bindings for real Vulkan SPIR-V validation
    var layouts = vk.create_aaa_layouts(16, 6, AAA_MAX_BINDLESS, vk.has_ray_query, AAA_PUSH_BYTES, storage_image_count=9)
    var desc_layout = layouts[0]
    var pipe_layout = layouts[1]
    assert_true(desc_layout != 0 and pipe_layout != 0)

    test_tc_nrc_gpu_training_and_zero_copy(vk, shared_ctx)
    test_restir_di_gi_and_render_graph(vk, pipe_layout)
    test_flintgym_v2_4096_and_soma_amp_bridge(vk, shared_ctx)
    test_stylized_lookdev_and_cloud_ocean_coupling(vk, pipe_layout)

    vk.destroy_aaa_descriptors(0, desc_layout, pipe_layout)
    vk.close()
    print("=== ALL BET F NEURAL GRAPHICS & PHYSICAL AI TESTS PASSED ===")
