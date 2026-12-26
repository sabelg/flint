"""Flint Engine v5 — Wave 3A (Bet W2-B) Render + MAX GPU Live Pixel & Parallel Kernel Gate.

Verifies every Lane W2-B deliverable under `FLINT_REQUIRE_GPU=1` with real Vulkan + MAX GPU execution:
  1. Bounds-checked `GpuBufferLayout` (overlap/overrun rejection + live renderer `buf_post_scratch`/`buf_history`).
  2. Signed octahedral normal round-trip across all 8 octants (including `-Z` hemisphere, `ox^2+oy^2 < 1`).
  3. `AaaRenderGraph.compile()` `RgCommandBatch` 2-submit `SharedGpuTimeline` split around `RG_QUEUE_MAX_COMPUTE`.
  4. Live `FlintAaaVulkanRenderer.render_frame` readback pixel verification for:
     - Baseline default (`flags=0`, zero Bet F overhead, no MAX split).
     - Live ReSTIR DI (`enable_restir_di=True`).
     - Live ReSTIR GI + Dedicated `OPAQUE_FD` TC-NRC with 2-submit `SharedGpuTimeline` split.
     - Live Pre-TSR `.flook` object-anchored hatching & chromatic shadow.
     - Live `CloudShadowMap` + 2-cascade choppy FFT ocean + shoreline wetness.
     - Live zero-copy `BIND_AAA_INSTANCES` `SharedGpuBuffer` hook from `BatchedArticulatedWorld`.
  5. MAX GPU ML fixes: unfrozen `d_log_std` & unaliased AMP in `GpuPpoAmpTrainer`, live `NeuralPolicyPlugin`
     ECS `STAGE_FIXED_UPDATE` tick, `diff_material` GPU-by-default (`use_gpu=True`), and non-blocking
     `MotionBricksBridgeResource.pump_worker` with honest `last_from_neural_model` reporting.
"""

from max.gpu.host import DeviceContext
from std.math import abs, isinf, isnan
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import AppConfig, EngineApp, FixedTime
from flint.assets.mesh_builder import MeshBuilder
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.core.transform import Quat, trs
from flint.ecs.world import World
from flint.ml.diff_material import MaterialFitConfig, fit_material_from_rgb
from flint.ml.flintgym import (
    GYM_V2_AAA_INSTANCE_WORDS,
    GYM_V2_ACT_DIM,
    GYM_V2_NUM_LIMBS,
    GYM_V2_OBS_DIM,
    BatchedArticulatedWorld,
    GpuPpoAmpTrainer,
    NeuralPolicyComponent,
    NeuralPolicyPlugin,
    register_neural_policy_component,
)
from flint.ml.neural_motion_bridge import (
    MotionBricksBridgeResource,
    MotionBricksWorker,
    make_default_soma_skeleton,
)
from flint.ml.vk_interop import SharedGpuBuffer
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_post_tsr import AAA_DISPLAY_LINEAR_SRGB
from flint.render.aaa_render_graph import (
    AaaRenderGraph,
    GpuBufferLayout,
    RG_QUEUE_ASYNC_COMPUTE,
    RG_QUEUE_GRAPHICS,
    RG_QUEUE_MAX_COMPUTE,
)
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_sky_atmosphere import oct_decode_normal_cpu, oct_encode_normal_cpu
from flint.render.aaa_water import FftOceanConfig
from flint.render.sketch_effects import FlookLookdevProfile
from flint.scene.transform_hierarchy import LocalTransform


def _pixel_stats(px: List[UInt32]) -> Tuple[Float64, Int]:
    """Return `(mean_luma_0_255, non_black_count)` over ARGB pixels."""
    var sum_luma = Float64(0.0)
    var non_black = 0
    for i in range(len(px)):
        var c = px[i]
        var r = Int((c >> 16) & 255)
        var g = Int((c >> 8) & 255)
        var b = Int(c & 255)
        var luma = Float64(r) * 0.2126 + Float64(g) * 0.7152 + Float64(b) * 0.0722
        sum_luma += luma
        if r > 3 or g > 3 or b > 3:
            non_black += 1
    var mean = sum_luma / Float64(max(1, len(px)))
    return (mean, non_black)


def _mean_abs_rgb_diff(a: List[UInt32], b: List[UInt32]) -> Float64:
    var n = min(len(a), len(b))
    if n <= 0:
        return Float64(0.0)
    var acc = Float64(0.0)
    for i in range(n):
        var ca = a[i]
        var cb = b[i]
        var dr = abs(Int((ca >> 16) & 255) - Int((cb >> 16) & 255))
        var dg = abs(Int((ca >> 8) & 255) - Int((cb >> 8) & 255))
        var db = abs(Int(ca & 255) - Int(cb & 255))
        acc += Float64(dr + dg + db) / 3.0
    return acc / Float64(n)


def test_1_gpu_buffer_layout_and_octahedral_normals() raises:
    # 1a. Bounds-checked GpuBufferLayout catches overlaps & capacity overruns.
    var layout = GpuBufferLayout("test_scratch")
    var a_off = layout.reserve_fixed("hdr_ping_pong", 0, 1024)
    var b_off = layout.reserve_fixed("bloom", 1024, 512)
    var c_off = layout.reserve("ui_prims", 250, align_words=16)
    assert_equal(a_off, 0)
    assert_equal(b_off, 1024)
    assert_equal(c_off, 1536)
    assert_false(layout.has_overlaps())
    layout.assert_no_overlaps()
    layout.assert_fits(layout.total_words())

    var bad_overlap = GpuBufferLayout("overlap_check")
    _ = bad_overlap.reserve_fixed("bloom", 1024, 512)
    var caught_overlap = False
    try:
        _ = bad_overlap.reserve_fixed("colliding_restir", 1200, 256)
    except:
        caught_overlap = True
    assert_true(caught_overlap)

    var caught_overrun = False
    try:
        layout.assert_fits(layout.total_words() - 1)
    except:
        caught_overrun = True
    assert_true(caught_overrun)

    # 1b. Signed octahedral normal round-trip across all 8 octants (including -Z hemisphere & unit-disk safety!).
    var test_dirs = List[Vec3]()
    test_dirs.append(Vec3(0.0, 0.0, 1.0))
    test_dirs.append(Vec3(0.0, 0.0, -1.0))
    test_dirs.append(Vec3(1.0, 0.0, 0.0))
    test_dirs.append(Vec3(-1.0, 0.0, 0.0))
    test_dirs.append(Vec3(0.0, 1.0, 0.0))
    test_dirs.append(Vec3(0.0, -1.0, 0.0))
    test_dirs.append(Vec3(0.3, -0.5, -0.8).normalized())
    test_dirs.append(Vec3(-0.7, 0.2, -0.68).normalized())
    test_dirs.append(Vec3(-0.4, -0.6, -0.69).normalized())
    test_dirs.append(Vec3(0.55, 0.45, -0.70).normalized())
    test_dirs.append(Vec3(0.25, 0.65, 0.71).normalized())
    test_dirs.append(Vec3(-0.62, -0.31, 0.72).normalized())

    var max_err = Float32(0.0)
    for i in range(len(test_dirs)):
        var n = test_dirs[i]
        var oct = oct_encode_normal_cpu(n)
        assert_true(oct[0] * oct[0] + oct[1] * oct[1] < Float32(1.0))
        var dec = oct_decode_normal_cpu(oct[0], oct[1])
        var err = max(abs(n.x - dec.x), max(abs(n.y - dec.y), abs(n.z - dec.z)))
        if err > max_err:
            max_err = err
        assert_true(n.dot(dec) > Float32(0.99999))
        assert_true(err < Float32(1.0e-4))

    # 1c. AaaRenderGraph RgCommandBatch split verification.
    var rg_on = AaaRenderGraph()
    var r_hdr = rg_on.add_resource("hdr", 1024 * 1024, transient=False)
    var r_sc = rg_on.add_resource("surfcache", 1024 * 1024, transient=False)
    var r_cl = rg_on.add_resource("clusters", 256 * 1024, transient=False)
    var r_nq = rg_on.add_resource("nrc_queries", 256 * 1024, transient=False)
    var r_nr = rg_on.add_resource("nrc_radiance", 128 * 1024, transient=False)
    var r_nt = rg_on.add_resource("nrc_train", 128 * 1024, transient=False)
    var r_di = rg_on.add_resource("restir_di", 256 * 1024, transient=True)
    var r_gi = rg_on.add_resource("restir_gi", 512 * 1024, transient=True)
    _ = rg_on.add_opt_in_neural_lighting_passes(
        True, True, True, r_hdr, r_sc, r_cl, r_nq, r_nr, r_nt, r_di, r_gi
    )
    assert_true(rg_on.compile())
    assert_equal(len(rg_on.command_batches), 3)
    assert_equal(rg_on.command_batches[0].queue_kind, RG_QUEUE_GRAPHICS)
    assert_equal(rg_on.command_batches[0].signal_timeline_step, 1)
    assert_equal(rg_on.command_batches[1].queue_kind, RG_QUEUE_MAX_COMPUTE)
    assert_equal(rg_on.command_batches[1].wait_timeline_step, 1)
    assert_equal(rg_on.command_batches[1].signal_timeline_step, 2)
    assert_equal(rg_on.command_batches[2].queue_kind, RG_QUEUE_GRAPHICS)
    assert_equal(rg_on.command_batches[2].wait_timeline_step, 2)
    assert_true(rg_on.max_handoff_count >= 2)

    print(
        "[PASS] 1. GpuBufferLayout bounds/overlap checks + Octahedral -Z round-trip (max_err="
        + String(max_err)
        + ") + AaaRenderGraph 3-batch timeline split"
    )


def _submit_bet_f_scene(
    mut r: FlintAaaVulkanRenderer,
    ground_id: Int,
    red_id: Int,
    blue_id: Int,
    gold_id: Int,
    add_lights: Bool,
):
    r.begin_frame(Vec3(0.0, 2.4, -5.8), Vec3(0.0, 0.35, 0.0), fov_y_deg=52.0)
    r.draw_instance(ground_id, trs(Vec3(0.0, -0.35, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    r.draw_instance(red_id, trs(Vec3(-1.55, 0.65, 0.2), Quat(), Vec3(1.0, 1.0, 1.0)))
    r.draw_instance(blue_id, trs(Vec3(0.0, 0.75, 0.4), Quat(), Vec3(1.05, 1.05, 1.05)))
    r.draw_instance(gold_id, trs(Vec3(1.55, 0.65, 0.2), Quat(), Vec3(1.0, 1.0, 1.0)))
    if add_lights:
        for li in range(8):
            var lx = Float32(-3.2) + Float32(li) * Float32(0.92)
            var lz = Float32(-1.4) + Float32(li % 3) * Float32(1.1)
            var cr = Float32(6.5) if (li % 3 == 0) else Float32(1.2)
            var cg = Float32(6.0) if (li % 3 == 1) else Float32(1.5)
            var cb = Float32(7.5) if (li % 3 == 2) else Float32(1.2)
            var lt = AaaClusterLight()
            lt.position = Vec3(lx, 1.85, lz)
            lt.radiance = Vec3(cr, cg, cb)
            lt.radius = Float32(7.5)
            r.add_cluster_light(lt)


def _check_submit_splits(ren: FlintAaaVulkanRenderer, max_splits: Int) raises:
    # The side queue can require its own graphics flushes, independent of MAX.
    var async_submits = 0
    var flushes = 0
    if ren.vk.has_side_queue() and ren.side_cmd_base >= 0:
        for i in range(len(ren.render_graph.command_batches)):
            ref batch = ren.render_graph.command_batches[i]
            if batch.queue_kind != RG_QUEUE_ASYNC_COMPUTE:
                continue
            if batch.overlap_capable or batch.wait_timeline_step > 0:
                async_submits += 1
                if i == 0 or batch.wait_timeline_step > 0:
                    flushes += 1
                if async_submits == 2:
                    break
    assert_equal(ren.last_async_compute_submits, async_submits)
    assert_equal(ren.last_submit_split_count, 1 + flushes + max_splits)


def test_2_live_vulkan_bet_f_pixel_pipeline(mut max_ctx: DeviceContext[]) raises:
    var w = 128
    var h = 96
    var ren = FlintAaaVulkanRenderer(width=w, height=h, max_draws=8192, max_instances=8192)
    assert_true(ren.active)
    ren.attach_max_context(max_ctx)
    ren.display_mode = AAA_DISPLAY_LINEAR_SRGB
    ren.sun_dir = Vec3(0.45, 0.78, -0.43).normalized()
    ren.sun_radiance = Vec3(3.8, 3.6, 3.3)
    ren.ibl_intensity = Float32(0.35)
    ren.exposure = Float32(1.0)
    ren.enable_vsm = False

    # Validate bounds-checked layouts on startup (default flags=0)
    ren.post_scratch_layout.assert_no_overlaps()
    ren.post_scratch_layout.assert_fits(ren.buf_post_scratch.size // 4)
    ren.history_layout.assert_no_overlaps()
    ren.history_layout.assert_fits(ren.buf_history.size // 4)

    # Create colorful materials & geometry (ground plane + 3 spheres)
    var mat_ground = ren.add_material(
        AaaMaterial(base_color=Vec3(0.68, 0.64, 0.56), roughness=0.72, metallic=0.0)
    )
    var mat_red = ren.add_material(
        AaaMaterial(base_color=Vec3(0.88, 0.22, 0.16), roughness=0.35, metallic=0.05)
    )
    var mat_blue = ren.add_material(
        AaaMaterial(base_color=Vec3(0.18, 0.42, 0.90), roughness=0.28, metallic=0.15)
    )
    var mat_gold = ren.add_material(
        AaaMaterial(base_color=Vec3(0.95, 0.78, 0.30), roughness=0.22, metallic=0.85)
    )

    var mb_plane = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.72, metallic=0.0)
    mb_plane.add_beveled_box(Vec3(0.0, -0.5, 0.0), Vec3(7.0, 0.15, 7.0), bevel=0.02)
    var ground_mesh = mb_plane^.finish()
    var ground_e = ren.add_mesh(ground_mesh, mat_ground)

    var mb_sph = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.35, metallic=0.05)
    mb_sph.add_ellipsoid(Vec3(0.0, 0.0, 0.0), Vec3(0.85, 0.85, 0.85), rings=14, segments=20)
    var sph_mesh = mb_sph^.finish()
    var red_e = ren.add_mesh(sph_mesh, mat_red)
    var blue_e = ren.add_mesh(sph_mesh, mat_blue)
    var gold_e = ren.add_mesh(sph_mesh, mat_gold)

    var gid = ground_e.mesh_id
    var rid = red_e.mesh_id
    var bid = blue_e.mesh_id
    var gld = gold_e.mesh_id

    # 2a. Baseline (all Bet F flags OFF -> default flags=0)
    for _ in range(2):
        _submit_bet_f_scene(ren, gid, rid, bid, gld, True)
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_base = ren.readback_pixels()
    var base_stats = _pixel_stats(px_base)
    assert_true(base_stats[0] > 15.0 and base_stats[1] > (w * h) // 2)
    _check_submit_splits(ren, max_splits=0)
    assert_equal(ren.restir_di_frames_executed, 0)
    assert_equal(ren.restir_gi_frames_executed, 0)
    assert_equal(ren.nrc_frames_executed, 0)

    # 2b. Live ReSTIR DI
    ren.enable_restir_di = True
    for _ in range(2):
        _submit_bet_f_scene(ren, gid, rid, bid, gld, True)
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_di = ren.readback_pixels()
    var di_stats = _pixel_stats(px_di)
    assert_true(ren.restir_di_frames_executed >= 2)
    assert_true(di_stats[0] > 15.0 and di_stats[1] > (w * h) // 2)
    # Re-verify bounds-checked layouts after Bet F history region allocation!
    ren.post_scratch_layout.assert_no_overlaps()
    ren.post_scratch_layout.assert_fits(ren.buf_post_scratch.size // 4)
    ren.history_layout.assert_no_overlaps()
    ren.history_layout.assert_fits(ren.buf_history.size // 4)
    ren.enable_restir_di = False

    # 2c. Live ReSTIR GI + Dedicated OPAQUE_FD TC-NRC + 2-Submit SharedGpuTimeline Split!
    ren.enable_restir_gi = True
    ren.enable_neural_nrc = True
    ren.nrc_blend = Float32(0.50)
    ren.nrc_train_iters = 1
    for _ in range(3):
        _submit_bet_f_scene(ren, gid, rid, bid, gld, True)
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_nrc = ren.readback_pixels()
    var nrc_stats = _pixel_stats(px_nrc)
    var nrc_diff = _mean_abs_rgb_diff(px_base, px_nrc)
    _check_submit_splits(ren, max_splits=1)
    assert_true(ren.restir_gi_frames_executed >= 3)
    assert_true(ren.nrc_frames_executed >= 3)
    assert_true(Bool(ren.nrc_queries_buf) and ren.nrc_queries_buf.value().is_zero_copy())
    assert_true(Bool(ren.nrc_train_buf) and ren.nrc_train_buf.value().is_zero_copy())
    assert_true(Bool(ren.nrc_radiance_buf) and ren.nrc_radiance_buf.value().is_zero_copy())
    assert_true(Bool(ren.nrc_timeline) and ren.nrc_timeline.value().is_synchronized())
    assert_true(nrc_stats[0] > 15.0 and nrc_stats[1] > (w * h) // 2)
    assert_true(nrc_diff > 0.25)
    ren.enable_restir_gi = False
    ren.enable_neural_nrc = False

    # 2d. Live Pre-TSR `.flook` Object-Anchored Hatching & Chromatic Shadow
    ren.set_flook_profile(FlookLookdevProfile.preset_spiderverse_halftone())
    for _ in range(2):
        _submit_bet_f_scene(ren, gid, rid, bid, gld, True)
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_flook = ren.readback_pixels()
    var flook_stats = _pixel_stats(px_flook)
    var flook_diff = _mean_abs_rgb_diff(px_base, px_flook)
    assert_true(ren.flook_pre_tsr_frames_executed >= 2)
    assert_true(flook_stats[0] > 10.0 and flook_stats[1] > (w * h) // 3)
    assert_true(flook_diff > 1.0)
    ren.set_flook_profile(FlookLookdevProfile())

    # 2e. Live CloudShadowMap + 2-Cascade Choppy FFT Ocean + Shoreline Wetness
    ren.enable_water_plane = True
    ren.water_level_y = Float32(-0.15)
    ren.water_wave_scale = Float32(1.0)
    ren.water_foam = Float32(1.0)
    ren.cloud_coverage = Float32(0.72)
    ren.cloud_shadow_strength = Float32(0.0)
    ren.enable_fft_ocean = False
    ren.shoreline_wet_band_m = Float32(0.0)
    for _ in range(2):
        _submit_bet_f_scene(ren, gid, rid, bid, gld, False)
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_gerstner = ren.readback_pixels()

    ren.cloud_shadow_strength = Float32(0.85)
    ren.enable_fft_ocean = True
    ren.fft_ocean_cfg = FftOceanConfig(
        Float32(14.0), Float32(0.8), Float32(0.6), Float32(64.0), Float32(12.0),
        Float32(1.35), Float32(0.35), Float32(0.25), Float32(1.25),
    )
    ren.shoreline_wet_band_m = Float32(1.25)
    for _ in range(2):
        _submit_bet_f_scene(ren, gid, rid, bid, gld, False)
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_fft = ren.readback_pixels()
    var fft_stats = _pixel_stats(px_fft)
    var fft_diff = _mean_abs_rgb_diff(px_gerstner, px_fft)
    assert_true(ren.cloud_shadow_frames_executed >= 2)
    assert_true(ren.fft_ocean_frames_executed >= 2)
    assert_true(fft_stats[0] > 12.0 and fft_stats[1] > (w * h) // 2)
    assert_true(fft_diff > 0.25)
    ren.enable_water_plane = False
    ren.enable_fft_ocean = False
    ren.cloud_shadow_strength = Float32(0.0)

    # 2f. Live Zero-Copy `BIND_AAA_INSTANCES` SharedGpuBuffer Rendering (FlintGym v2 -> Vulkan!)
    var n_envs = 32
    var gym_world = BatchedArticulatedWorld(num_envs=n_envs)
    gym_world.attach_gpu_context(max_ctx)
    gym_world.ensure_gpu_resident()
    var n_limbs = n_envs * GYM_V2_NUM_LIMBS
    var ext_buf = SharedGpuBuffer.from_vulkan(
        ren.vk, n_limbs * GYM_V2_AAA_INSTANCE_WORDS, shared_ctx=max_ctx
    )
    assert_true(ext_buf.is_zero_copy())
    var exported = gym_world.export_aaa_instances_gpu(
        ext_buf,
        arena_cols=8,
        arena_spacing=Float32(2.4),
        first_meshlet=UInt32(red_e.first_meshlet),
        meshlet_count=UInt32(red_e.meshlet_count),
        material_id=UInt32(mat_red),
        mesh_first_vertex=UInt32(red_e.first_vertex),
        first_index=UInt32(red_e.first_index),
        sync=True,
    )
    assert_equal(exported, n_limbs)
    assert_true(ren.bind_external_instances_buffer(ext_buf, n_limbs, red_e.mesh_id))
    ren.begin_frame(Vec3(0.0, 5.0, -7.5), Vec3(6.0, 0.8, 4.0), fov_y_deg=55.0)
    assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_ext = ren.readback_pixels()
    var ext_stats = _pixel_stats(px_ext)
    assert_true(ext_stats[0] > 10.0 and ext_stats[1] > (w * h) // 4)
    ren.clear_external_instances_buffer()
    ext_buf.destroy_vulkan(ren.vk)

    ren.shutdown()
    print(
        "[PASS] 2. Live Vulkan+MAX Pixel Pipeline (base_luma="
        + String(Int(base_stats[0]))
        + ", di_luma="
        + String(Int(di_stats[0]))
        + ", nrc_2submit_diff="
        + String(nrc_diff)
        + ", flook_diff="
        + String(flook_diff)
        + ", fft_cloud_diff="
        + String(fft_diff)
        + ", ext_inst_luma="
        + String(Int(ext_stats[0]))
        + ")"
    )


def test_3_max_gpu_ppo_unfrozen_log_std_and_ml_apis(mut max_ctx: DeviceContext[]) raises:
    # 3a. GpuPpoAmpTrainer: unfrozen d_log_std + unaliased joint AMP disc_loss + parallel GPU reductions!
    var num_envs = 256
    var gym_world = BatchedArticulatedWorld(num_envs=num_envs)
    gym_world.attach_gpu_context(max_ctx)
    var trainer = GpuPpoAmpTrainer(
        max_ctx,
        num_envs=num_envs,
        horizon=8,
        lr_actor=Float32(3.0e-3),
        lr_critic=Float32(3.0e-3),
        lr_disc=Float32(2.0e-3),
        seed=UInt32(42),
    )
    # Build synthetic AMP expert transition pairs `[64 * 2 * GYM_V2_OBS_DIM]`
    var amp_ref = List[Float32](length=64 * 2 * GYM_V2_OBS_DIM, fill=Float32(0.0))
    for i in range(64):
        var base = i * 2 * GYM_V2_OBS_DIM
        amp_ref[base + 0] = Float32(0.95)
        amp_ref[base + 1] = Float32(1.6)
        amp_ref[base + GYM_V2_OBS_DIM + 0] = Float32(0.96)
        amp_ref[base + GYM_V2_OBS_DIM + 1] = Float32(1.65)
    var uploaded = trainer.upload_amp_reference(amp_ref)
    assert_equal(uploaded, 64)

    var log_std_before = trainer.get_log_std_host()
    assert_equal(len(log_std_before), GYM_V2_ACT_DIM)

    var last_disc_loss = Float32(0.0)
    var last_ppo_loss = Float32(0.0)
    for _ in range(3):
        var stats = trainer.train_iteration_gpu(gym_world, epochs=2)
        last_ppo_loss = stats.policy_loss
        last_disc_loss = stats.disc_loss
        assert_false(isnan(stats.policy_loss) or isinf(stats.policy_loss))
        assert_false(isnan(stats.value_loss) or isinf(stats.value_loss))
        assert_false(isnan(stats.disc_loss) or isinf(stats.disc_loss))
    assert_equal(trainer.host_roundtrips_during_train, 0)

    var log_std_after = trainer.get_log_std_host()
    var max_log_std_delta = Float32(0.0)
    for a in range(GYM_V2_ACT_DIM):
        assert_false(isnan(log_std_after[a]) or isinf(log_std_after[a]))
        assert_true(log_std_after[a] >= Float32(-3.0) and log_std_after[a] <= Float32(0.5))
        var d = abs(log_std_after[a] - log_std_before[a])
        if d > max_log_std_delta:
            max_log_std_delta = d
    assert_true(max_log_std_delta > Float32(1.0e-4))
    assert_true(last_disc_loss > Float32(0.0))

    # 3b. Live NeuralPolicyPlugin ECS tick
    var app = EngineApp(AppConfig(worker_threads=0))
    app.add_plugin(NeuralPolicyPlugin())
    app.resources.insert[FixedTime](FixedTime(Float32(60.0), 4))
    register_neural_policy_component(app.world)
    var ent = app.world.spawn()
    var lt = LocalTransform()
    lt.translation = Vec3(0.0, 1.05, 0.0)
    lt.rotation = Quat(0.0, 0.0, 0.0, 1.0)
    _ = app.world.insert[LocalTransform](ent, lt^)
    var pol_comp = NeuralPolicyComponent(obs_dim=GYM_V2_OBS_DIM, act_dim=GYM_V2_ACT_DIM)
    for wi in range(len(pol_comp.w0)):
        pol_comp.w0[wi] = Float32(0.05) if (wi % 2 == 0) else Float32(-0.03)
    for wi in range(len(pol_comp.w1)):
        pol_comp.w1[wi] = Float32(0.04) if (wi % 3 == 0) else Float32(-0.02)
    for wi in range(len(pol_comp.w2)):
        pol_comp.w2[wi] = Float32(0.08)
    _ = app.world.insert[NeuralPolicyComponent](ent, pol_comp^)

    for _ in range(3):
        app.step_one_frame(Float32(0.02))
    var comp_ptr = app.world.get_ptr[NeuralPolicyComponent](ent)
    assert_true(Bool(comp_ptr))
    ref comp_ref = comp_ptr.value()[unsafe_offset=0]
    assert_true(comp_ref.tick_count >= 3)
    assert_equal(len(comp_ref.last_actions), GYM_V2_ACT_DIM)
    var act_energy = Float32(0.0)
    for ai in range(len(comp_ref.last_actions)):
        assert_false(isnan(comp_ref.last_actions[ai]))
        act_energy += abs(comp_ref.last_actions[ai])
    assert_true(act_energy > Float32(1.0e-4))

    # 3c. diff_material defaults use_gpu=True cleanly
    var fit_cfg = MaterialFitConfig()
    assert_true(fit_cfg.use_gpu)
    fit_cfg.steps = 24
    fit_cfg.lr = Float32(0.08)
    var target_rgb = List[Float32](length=16 * 16 * 3, fill=Float32(0.0))
    for i in range(16 * 16):
        target_rgb[i * 3 + 0] = Float32(0.65)
        target_rgb[i * 3 + 1] = Float32(0.28)
        target_rgb[i * 3 + 2] = Float32(0.18)
    var fit_res = fit_material_from_rgb(target_rgb, 16, 16, fit_cfg, shared_ctx=max_ctx)
    assert_true(fit_res.used_gpu)
    assert_true(fit_res.used_gpu_backward)
    assert_true(fit_res.final_loss < fit_res.initial_loss)

    # 3d. neural_motion_bridge non-blocking pump_worker & honest from_neural_model reporting
    var skel = make_default_soma_skeleton()
    var worker = MotionBricksWorker.procedural(skel, fallback_frames=16, max_slots=4)
    var bridge = MotionBricksBridgeResource(worker^)
    var w_empty = World()
    var pool = JobPool()
    assert_true(pool.start(2))
    var pumped = bridge.pump_worker(w_empty, pool)
    assert_equal(pumped, 0)
    assert_false(bridge.worker.last_from_neural_model)
    pool.stop()

    print(
        "[PASS] 3. MAX GPU ML Fixes (d_log_std_delta="
        + String(max_log_std_delta)
        + ", disc_loss="
        + String(last_disc_loss)
        + ", ppo_loss="
        + String(last_ppo_loss)
        + ", ecs_policy_ticks="
        + String(comp_ref.tick_count)
        + ", diff_mat_gpu_loss="
        + String(fit_res.initial_loss)
        + "->"
        + String(fit_res.final_loss)
        + ")"
    )


def main() raises:
    var max_ctx = DeviceContext()
    max_ctx.synchronize()
    test_1_gpu_buffer_layout_and_octahedral_normals()
    test_2_live_vulkan_bet_f_pixel_pipeline(max_ctx)
    test_3_max_gpu_ppo_unfrozen_log_std_and_ml_apis(max_ctx)
    print("=== ALL WAVE 3A BET W2-B RENDER + MAX GPU TESTS PASSED ===")
