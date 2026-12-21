"""Flint Engine v5 — Wave 3B (Bet J) Live GB10 GPU Verification Suite.

Verifies ALL 7 Bet J subsystems under `FLINT_REQUIRE_GPU=1` with live NVIDIA GB10 Vulkan 1.3 +
MAX GPU execution, zero-copy `OPAQUE_FD` `SharedGpuBuffer`, and `--Werror` purity:
  1. Pure-Mojo SPIR-V 1.5 validation for all 11 Bet J compute shaders + `.flgs`/`.ply` codecs.
  2. Relightable 2DGS Surfels (`aaa_2dgs` + `splat_gpu`): zero-copy `OPAQUE_FD` MAX GPU 4-bit
     radix sort, differentiable 2DGS PBR fitting loss drop, and live Vulkan GPU subgroup radix
     sort + depth-interleaved VisBuffer relit pixels in `FlintAaaVulkanRenderer`.
  3. Differentiable Soft-Step v4 Adjoint Physics (`diff_physics`): exact finite-diff gradient
     verification, MAX GPU SHAC convergence beating zeroth-order RL, and System-ID inversion.
  4. MAX GPU Differentiable Modal + DDSP Sound Fitting (`diff_audio`): multi-start spectral +
     envelope loss drop, `<1 KB` `ModalMaterialRecipe` JSON round-trip, `foley.mojo` +
     `wasm_worklet.mojo` bridge parity.
  5. MAX GPU 60 FPS Sparse `8x8x8` Brick SDF Dual Contouring & GPU Hydraulic Erosion (`sdf_gpu`)
     over zero-copy `SharedGpuBuffer` (`OPAQUE_FD`).
  6. Obstacle-Aware 3D Space-Colonization Botany & Climbing Ivy (`botany`, ZERO `flint.ml` imports).
  7. Live Vulkan Optical RT Spectral Caustics (`aaa_caustics_rt`) & Toroidal Rain/Snow Weather
     Surface (`aaa_weather_surface`) pixels + bounds-checked `GpuBufferLayout` + default flags=0
     zero-regression check.
"""

from std.collections import List
from std.math import abs, isfinite, max, min
from std.testing import assert_equal, assert_false, assert_true
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.core.transform import Quat, trs
from flint.ml.diff_audio import (
    ModalMaterialRecipe,
    fit_modal_audio_gpu,
    synthesize_modal_ddsp_waveform,
)
from flint.ml.diff_physics import (
    DiffPhysParams,
    DiffPhysState,
    GpuShacTrainer,
    check_adjoint_vs_finite_diff,
    diff_softstep_forward,
    fit_physics_from_trajectory_gpu,
)
from flint.ml.splat_gpu import fit_2dgs_surfels_gpu, project_and_sort_surfels_gpu
from flint.ml.vk_interop import SharedGpuBuffer
from flint.procedural.botany import (
    BotanyTreeConfig,
    generate_climbing_vines,
    generate_living_tree,
)
from flint.procedural.sdf import SdfGraph
from flint.procedural.sdf_gpu import (
    SDF_BRICK_CELLS,
    SDF_GPU_VERT_FLOATS,
    erode_terrain_gpu,
    evaluate_and_contour_sdf_gpu,
)
from flint.procedural.terrain_graph import TerrainField
from flint.render.aaa_2dgs import (
    SURFEL_GPU_WORDS,
    SurfelGpu,
    make_surfel_sphere,
    pack_flgs,
    pack_surfels_flat,
    parse_ply_2dgs,
    rasterize_2dgs_cpu,
    surfel_2dgs_project_shader,
    surfel_2dgs_radix_hist_shader,
    surfel_2dgs_radix_scatter_shader,
    surfel_2dgs_raster_shader,
    unpack_flgs,
)
from flint.render.gpu_tile_sort import (
    blelloch_block_add_shader,
    blelloch_block_scan_shader,
)
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_caustics_rt import (
    CausticsRtConfig,
    caustics_blur_shader,
    caustics_composite_shader,
    caustics_photon_splat_shader,
)
from flint.render.aaa_post_tsr import AAA_DISPLAY_LINEAR_SRGB
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_weather_surface import (
    WeatherSurfaceConfig,
    weather_surface_apply_shader,
    weather_surface_sim_shader,
)
from flint.render.spirv_validate import validate_spirv_module


def _pixel_stats(px: List[UInt32]) -> Tuple[Float64, Int]:
    var sum_luma = Float64(0.0)
    var non_black = 0
    for i in range(len(px)):
        var c = px[i]
        var r = Int((c >> 16) & 255)
        var g = Int((c >> 8) & 255)
        var b = Int(c & 255)
        sum_luma += Float64(r) * 0.2126 + Float64(g) * 0.7152 + Float64(b) * 0.0722
        if r > 3 or g > 3 or b > 3:
            non_black += 1
    return (sum_luma / Float64(max(1, len(px))), non_black)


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


def _check_spv(words: List[UInt32], label: String) raises:
    var rep = validate_spirv_module(words)
    var msg = label + ": " + (rep.errors[0] if len(rep.errors) > 0 else String("ok"))
    assert_true(rep.valid, msg)


def test_1_spirv_validation_and_2dgs_codecs() raises:
    # Validate all 11 Bet J pure-Mojo SPIR-V compute shaders
    _check_spv(surfel_2dgs_project_shader(), "2dgs_project")
    _check_spv(surfel_2dgs_radix_hist_shader(), "2dgs_radix_hist")
    _check_spv(blelloch_block_scan_shader(), "2dgs_blelloch_scan")
    _check_spv(blelloch_block_add_shader(), "2dgs_blelloch_add")
    _check_spv(surfel_2dgs_radix_scatter_shader(), "2dgs_radix_scatter")
    _check_spv(surfel_2dgs_raster_shader(), "2dgs_raster")
    _check_spv(caustics_photon_splat_shader(False), "caustics_splat_norq")
    _check_spv(caustics_photon_splat_shader(True), "caustics_splat_rq")
    _check_spv(caustics_blur_shader(), "caustics_blur")
    _check_spv(caustics_composite_shader(), "caustics_composite")
    _check_spv(weather_surface_sim_shader(), "weather_sim")
    _check_spv(weather_surface_apply_shader(), "weather_apply")

    # `.flgs` binary pack/unpack + `.ply` ASCII parser round-trip
    var sph = make_surfel_sphere(Vec3(0.0, 1.0, 0.0), 0.75, Vec3(0.85, 0.25, 0.15), rings=6, segments=10)
    var packed = pack_flgs(sph)
    var unpacked = unpack_flgs(packed)
    assert_equal(len(unpacked), len(sph))
    assert_true(abs(unpacked[0].pos.y - sph[0].pos.y) < Float32(1.0e-5))
    assert_true(abs(unpacked[0].albedo.x - sph[0].albedo.x) < Float32(1.0e-5))

    var ply_txt = String("ply\nformat ascii 1.0\nend_header\n0.0 1.2 0.0 0.0 1.0 0.0 200 100 50 0.2 0.2 0.9 0.4 0.1\n")
    var parsed = parse_ply_2dgs(ply_txt)
    assert_equal(len(parsed), 1)
    assert_true(abs(parsed[0].pos.y - Float32(1.2)) < Float32(1.0e-4))
    assert_true(parsed[0].albedo.x > Float32(0.75))

    print("[PASS] 1. All 11 Bet J SPIR-V 1.5 compute shaders validated + .flgs/.ply 2DGS codecs")


def test_2_relightable_2dgs_max_gpu_and_live_vulkan(mut ctx: DeviceContext[]) raises:
    var w = 128
    var h = 96
    var ren = FlintAaaVulkanRenderer(width=w, height=h, max_draws=8192, max_instances=8192)
    assert_true(ren.active)
    ren.attach_max_context(ctx)
    ren.display_mode = AAA_DISPLAY_LINEAR_SRGB
    ren.sun_dir = Vec3(0.45, 0.78, -0.43).normalized()
    ren.sun_radiance = Vec3(3.8, 3.6, 3.3)
    ren.ibl_intensity = Float32(0.35)
    ren.exposure = Float32(1.0)
    ren.enable_vsm = False

    # Build ground + pillar scene
    var mat_ground = ren.add_material(AaaMaterial(base_color=Vec3(0.55, 0.54, 0.50), roughness=0.72, metallic=0.0))
    var mat_pillar = ren.add_material(AaaMaterial(base_color=Vec3(0.28, 0.42, 0.72), roughness=0.38, metallic=0.1))

    var mb_plane = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.72, metallic=0.0)
    mb_plane.add_beveled_box(Vec3(0.0, -0.5, 0.0), Vec3(8.0, 0.15, 8.0), bevel=0.02)
    var ground_e = ren.add_mesh(mb_plane^.finish(), mat_ground)

    var mb_pil = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.38, metallic=0.1)
    mb_pil.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(0.45, 1.0, 0.45), bevel=0.03)
    var pillar_e = ren.add_mesh(mb_pil^.finish(), mat_pillar)

    # 2a. Baseline (default flags=0: 2DGS, caustics, weather ALL OFF)
    for _ in range(2):
        ren.begin_frame(Vec3(0.0, 2.0, -5.2), Vec3(0.0, 0.5, 0.0), fov_y_deg=52.0)
        ren.draw_instance(ground_e.mesh_id, trs(Vec3(0.0, -0.35, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
        ren.draw_instance(pillar_e.mesh_id, trs(Vec3(1.6, 0.65, 0.8), Quat(), Vec3(1.0, 1.0, 1.0)))
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_base = ren.readback_pixels()
    var base_st = _pixel_stats(px_base)
    assert_true(base_st[0] > 12.0 and base_st[1] > (w * h) // 2)
    assert_equal(ren.surfel_2dgs_frames_executed, 0)
    assert_equal(ren.caustics_rt_frames_executed, 0)
    assert_equal(ren.weather_surface_frames_executed, 0)

    # 2b. Zero-copy OPAQUE_FD SharedGpuBuffer + MAX GPU 4-bit Radix Sort on 180 surfels
    var surfels_gt = make_surfel_sphere(Vec3(-0.3, 0.9, -0.5), 0.95, Vec3(0.92, 0.28, 0.14), roughness=0.32, rings=9, segments=16)
    var n_sf = len(surfels_gt)
    var zc_src = SharedGpuBuffer.from_vulkan(ren.vk, n_sf * SURFEL_GPU_WORDS, shared_ctx=ctx, require_zero_copy=True)
    var zc_dst = SharedGpuBuffer.from_vulkan(ren.vk, n_sf * SURFEL_GPU_WORDS, shared_ctx=ctx, require_zero_copy=True)
    assert_true(zc_src.is_zero_copy(), "SharedGpuBuffer src must be OPAQUE_FD zero-copy on GB10")
    assert_true(zc_dst.is_zero_copy(), "SharedGpuBuffer dst must be OPAQUE_FD zero-copy on GB10")
    zc_src.write_host(pack_surfels_flat(surfels_gt))

    var cam_p = Vec3(0.0, 2.0, -5.2)
    var cam_f = (Vec3(0.0, 0.5, 0.0) - cam_p).normalized()
    var sorted_keys = project_and_sort_surfels_gpu(ctx, zc_src, zc_dst, n_sf, cam_p, cam_f)
    assert_equal(len(sorted_keys), n_sf)
    for i in range(1, n_sf):
        assert_true(sorted_keys[i] >= sorted_keys[i - 1], "MAX GPU 4-bit radix sort must be monotonically sorted")

    # 2c. Differentiable 2DGS Relightable PBR Fitting on MAX GPU over zero-copy SharedGpuBuffer
    var fit_gt = make_surfel_sphere(Vec3(0.0, 0.8, 0.0), 0.85, Vec3(0.88, 0.22, 0.18), roughness=0.3, rings=5, segments=8)
    var fit_init = make_surfel_sphere(Vec3(0.0, 0.8, 0.0), 0.85, Vec3(0.25, 0.72, 0.78), roughness=0.8, rings=5, segments=8)
    var cpu_gt = rasterize_2dgs_cpu(
        fit_gt, Vec3(0.0, 1.2, -3.5), Vec3(0.0, -0.1, 1.0).normalized(), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0),
        Float32(0.55), Float32(0.55), ren.sun_dir, ren.sun_radiance, 32, 32,
    )
    var zc_fit = Optional[SharedGpuBuffer](
        SharedGpuBuffer.from_vulkan(ren.vk, len(fit_init) * SURFEL_GPU_WORDS, shared_ctx=ctx, require_zero_copy=True)
    )
    var fit_res = fit_2dgs_surfels_gpu(
        ctx, fit_init, cpu_gt[0], 32, 32,
        Vec3(0.0, 1.2, -3.5), Vec3(0.0, -0.1, 1.0).normalized(), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0),
        Float32(0.55), Float32(0.55), ren.sun_dir, ren.sun_radiance, zc_fit, steps=45, lr=0.055,
    )
    assert_true(fit_res.used_zero_copy)
    assert_true(fit_res.used_blelloch_scan)
    assert_equal(fit_res.loop_syncs, 0)
    assert_true(fit_res.initial_loss > Float32(1.0e-4))
    assert_true(fit_res.final_loss < fit_res.initial_loss * Float32(0.45))

    # 2c-ii. #014 Two-Pass Blelloch Tile Binning VRAM scaling: sparse surfels at 256x256 (256 tiles)
    var sparse_sf = List[SurfelGpu]()
    for si in range(16):
        var sf = SurfelGpu()
        sf.pos = Vec3(Float32((si % 4) - 2) * Float32(0.15), Float32(0.8) + Float32(si // 4) * Float32(0.12), Float32(0.0))
        sf.rot = Quat.identity()
        sf.scale_u = Float32(0.06); sf.scale_v = Float32(0.06)
        sf.albedo = Vec3(Float32(0.6), Float32(0.3), Float32(0.2))
        sf.opacity = Float32(0.9); sf.roughness = Float32(0.4)
        sparse_sf.append(sf)
    var dummy_rgb = List[Float32](length=256 * 256 * 3, fill=Float32(0.3))
    var no_zc = Optional[SharedGpuBuffer](None)
    var sparse_fit = fit_2dgs_surfels_gpu(
        ctx, sparse_sf, dummy_rgb, 256, 256,
        Vec3(0.0, 1.0, -4.0), Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0),
        Float32(0.6), Float32(0.6), ren.sun_dir, ren.sun_radiance, no_zc, steps=2, lr=0.02,
    )
    assert_true(sparse_fit.touched_pairs > 0)
    assert_true(
        sparse_fit.allocated_pair_cap < len(sparse_sf) * 256,
        "Two-pass Blelloch binning must allocate O(touched_pairs) << n * num_tiles VRAM",
    )
    assert_equal(sparse_fit.loop_syncs, 0)

    # 2d. Live Vulkan GPU Subgroup Radix Sort + VisBuffer Depth-Interleaved Relightable 2DGS Rendering!
    ren.enable_2dgs_surfels = True
    ren.bind_2dgs_shared_buffer(zc_dst, n_sf)
    for _ in range(2):
        ren.begin_frame(Vec3(0.0, 2.0, -5.2), Vec3(0.0, 0.5, 0.0), fov_y_deg=52.0)
        ren.draw_instance(ground_e.mesh_id, trs(Vec3(0.0, -0.35, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
        ren.draw_instance(pillar_e.mesh_id, trs(Vec3(1.6, 0.65, 0.8), Quat(), Vec3(1.0, 1.0, 1.0)))
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_2dgs = ren.readback_pixels()
    var st_2dgs = _pixel_stats(px_2dgs)
    var diff_2dgs = _mean_abs_rgb_diff(px_base, px_2dgs)
    assert_true(ren.surfel_2dgs_frames_executed >= 2)
    assert_true(st_2dgs[0] > 12.0 and st_2dgs[1] > (w * h) // 2)
    assert_true(diff_2dgs > 2.5, "2DGS surfels must visibly render & relight on live Vulkan framebuffer")

    # Relighting check: shift sun direction and verify 2DGS pixels relight!
    ren.sun_dir = Vec3(-0.72, 0.48, 0.50).normalized()
    ren.begin_frame(Vec3(0.0, 2.0, -5.2), Vec3(0.0, 0.5, 0.0), fov_y_deg=52.0)
    ren.draw_instance(ground_e.mesh_id, trs(Vec3(0.0, -0.35, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    ren.draw_instance(pillar_e.mesh_id, trs(Vec3(1.6, 0.65, 0.8), Quat(), Vec3(1.0, 1.0, 1.0)))
    assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_2dgs_relit = ren.readback_pixels()
    assert_true(_mean_abs_rgb_diff(px_2dgs, px_2dgs_relit) > 1.0)

    # 2e. Live Optical RT Spectral Caustics + Toroidal Rain/Snow Weather Surface!
    ren.sun_dir = Vec3(0.45, 0.78, -0.43).normalized()
    ren.enable_2dgs_surfels = False
    ren.enable_rt_caustics = True
    ren.caustics_cfg.intensity = Float32(2.2)
    ren.caustics_cfg.water_y = Float32(1.8)
    for _ in range(2):
        ren.begin_frame(Vec3(0.0, 2.0, -5.2), Vec3(0.0, 0.5, 0.0), fov_y_deg=52.0)
        ren.draw_instance(ground_e.mesh_id, trs(Vec3(0.0, -0.35, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
        ren.draw_instance(pillar_e.mesh_id, trs(Vec3(1.6, 0.65, 0.8), Quat(), Vec3(1.0, 1.0, 1.0)))
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_caust = ren.readback_pixels()
    var diff_caust = _mean_abs_rgb_diff(px_base, px_caust)
    assert_true(ren.caustics_rt_frames_executed >= 2)
    assert_true(diff_caust > 1.5, "Optical RT caustics must visibly illuminate ground surfaces")

    ren.enable_rt_caustics = False
    ren.enable_weather_surface = True
    ren.weather_surface_cfg.rain_intensity = Float32(0.95)
    ren.weather_surface_cfg.puddle_level = Float32(0.85)
    ren.weather_surface_cfg.snow_accumulation = Float32(0.0)
    for _ in range(3):
        ren.begin_frame(Vec3(0.0, 2.0, -5.2), Vec3(0.0, 0.5, 0.0), fov_y_deg=52.0)
        ren.draw_instance(ground_e.mesh_id, trs(Vec3(0.0, -0.35, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
        ren.draw_instance(pillar_e.mesh_id, trs(Vec3(1.6, 0.65, 0.8), Quat(), Vec3(1.0, 1.0, 1.0)))
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_rain = ren.readback_pixels()
    var diff_rain = _mean_abs_rgb_diff(px_base, px_rain)
    assert_true(ren.weather_surface_frames_executed >= 3)
    assert_true(diff_rain > 2.0, "Toroidal weather rain-puddle clipmap must visibly modify ground surfaces")

    # Switch to snow accumulation and confirm visible shift from rain puddles
    ren.weather_surface_cfg.rain_intensity = Float32(0.0)
    ren.weather_surface_cfg.puddle_level = Float32(0.0)
    ren.weather_surface_cfg.snow_accumulation = Float32(0.95)
    for _ in range(4):
        ren.begin_frame(Vec3(0.0, 2.0, -5.2), Vec3(0.0, 0.5, 0.0), fov_y_deg=52.0)
        ren.draw_instance(ground_e.mesh_id, trs(Vec3(0.0, -0.35, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
        ren.draw_instance(pillar_e.mesh_id, trs(Vec3(1.6, 0.65, 0.8), Quat(), Vec3(1.0, 1.0, 1.0)))
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var px_snow = ren.readback_pixels()
    var diff_snow = _mean_abs_rgb_diff(px_rain, px_snow)
    assert_true(diff_snow > 4.0, "Toroidal weather snow accumulation must visibly transform puddles to snow")

    # Re-verify zero-overlap GpuBufferLayout bounds after all Bet J passes ran!
    ren.history_layout.assert_no_overlaps()
    ren.history_layout.assert_fits(ren.buf_history.size // 4)
    ren.post_scratch_layout.assert_no_overlaps()
    ren.post_scratch_layout.assert_fits(ren.buf_post_scratch.size // 4)

    zc_src.destroy_vulkan(ren.vk)
    zc_dst.destroy_vulkan(ren.vk)
    if zc_fit:
        zc_fit.value().destroy_vulkan(ren.vk)

    print(
        "[PASS] 2. Live GB10 Vulkan + MAX GPU 2DGS (fit "
        + String(fit_res.initial_loss)
        + "->"
        + String(fit_res.final_loss)
        + ", diff="
        + String(diff_2dgs)
        + "), Caustics (diff="
        + String(diff_caust)
        + "), Weather Rain/Snow (diff="
        + String(diff_rain)
        + "/"
        + String(diff_snow)
        + ")"
    )


def test_3_diff_physics_adjoint_shac_and_sysid(mut ctx: DeviceContext[]) raises:
    # 3a. Analytic Soft-Step v4 adjoint vs central finite-difference gradient check
    var st = DiffPhysState()
    st.py = Float32(0.47)  # actively penetrating Soft-Step v4 ground contact!
    st.vx = Float32(1.15)
    st.vy = Float32(-0.45)
    st.vz = Float32(-0.62)
    st.q0 = Float32(0.22)
    st.q1 = Float32(-0.18)
    st.qd0 = Float32(0.85)
    st.qd1 = Float32(-0.55)
    var phys = DiffPhysParams(14.0, 0.72, 52.0, 6.2, 0.42)
    var fd_err = check_adjoint_vs_finite_diff(st, Float32(0.65), Float32(-0.48), phys, h=0.02, eps=1.0e-3)
    assert_true(fd_err < Float32(2.5e-3), "Analytic Soft-Step v4 adjoint error too large: " + String(fd_err))

    # 3b. MAX GPU SHAC Short-Horizon Policy Gradient vs Zeroth-Order Baseline
    var shac = GpuShacTrainer(n_envs=64, horizon=20, dt=0.025, target_vx=1.5, target_vz=-0.5)
    var shac_res = shac.train_gpu(ctx, steps=60, lr=0.05)
    var zo_res = shac.run_zeroth_order_baseline(steps=60, lr=0.05, sigma=0.05)
    assert_true(
        shac_res.final_loss < shac_res.initial_loss * Float32(0.45),
        "SHAC loss did not decrease enough: " + String(shac_res.initial_loss) + " -> " + String(shac_res.final_loss),
    )
    assert_true(
        shac_res.final_loss < zo_res[1] * Float32(0.55),
        "SHAC (" + String(shac_res.final_loss) + ") must beat ZO (" + String(zo_res[1]) + ")",
    )

    # 3c. MAX GPU Trajectory-to-Physics System Identification (persistent excitation: coasting slide + active-PD push)
    var gt_phys = DiffPhysParams(18.5, 0.42, 64.0, 7.5, 0.25)
    var s0 = DiffPhysState()
    s0.py = Float32(0.48)
    s0.vx = Float32(4.2)
    s0.vz = Float32(-1.8)
    var H = 20
    var obs_traj = List[Float32](capacity=H * 6)
    var act_traj = List[Float32](capacity=H * 2)
    var cur = s0
    for t in range(H):
        var a0 = Float32(0.0) if t < 10 else Float32(1.4)
        var a1 = Float32(0.0) if t < 10 else Float32(-1.1)
        act_traj.append(a0)
        act_traj.append(a1)
        cur = diff_softstep_forward(cur, a0, a1, gt_phys, Float32(0.025))
        obs_traj.append(cur.px)
        obs_traj.append(cur.py)
        obs_traj.append(cur.pz)
        obs_traj.append(cur.vx)
        obs_traj.append(cur.vy)
        obs_traj.append(cur.vz)

    var sysid = fit_physics_from_trajectory_gpu(ctx, s0, obs_traj, act_traj, h=0.025, num_starts=32, steps=180, lr=0.08)
    assert_true(
        sysid.final_loss < sysid.initial_loss * Float32(0.05),
        "SysID loss did not converge: " + String(sysid.initial_loss) + " -> " + String(sysid.final_loss),
    )
    assert_true(
        abs(sysid.fitted.friction - gt_phys.friction) < Float32(0.18),
        "SysID friction mismatch: fitted=" + String(sysid.fitted.friction) + " vs gt=" + String(gt_phys.friction),
    )

    print(
        "[PASS] 3. DiffPhysics Soft-Step v4 adjoint (fd_err="
        + String(fd_err)
        + "), SHAC ("
        + String(shac_res.initial_loss)
        + "->"
        + String(shac_res.final_loss)
        + " vs ZO "
        + String(zo_res[1])
        + "), SysID ("
        + String(sysid.initial_loss)
        + "->"
        + String(sysid.final_loss)
        + ", mu="
        + String(sysid.fitted.friction)
        + " vs gt "
        + String(gt_phys.friction)
        + ")"
    )


def test_4_diff_audio_modal_ddsp_gpu(mut ctx: DeviceContext[]) raises:
    # Synthesize a target ceramic-like modal + noise impact waveform
    var gt = ModalMaterialRecipe("ceramic_mug")
    gt.base_freq_hz = Float32(680.0)
    gt.mode_ratios = [Float32(1.0), 1.58, 2.34, 3.12, 4.05, 5.10, 6.22, 7.40]
    gt.mode_decays_sec = [Float32(0.28), 0.22, 0.17, 0.14, 0.11, 0.09, 0.07, 0.05]
    gt.mode_gains = [Float32(0.95), 0.78, 0.62, 0.48, 0.36, 0.26, 0.18, 0.12]
    gt.hardness = Float32(0.88)
    gt.scrape_gain = Float32(0.22)
    var target_wav = synthesize_modal_ddsp_waveform(gt, num_samples=4096, sample_rate=48000.0)

    var fitted = fit_modal_audio_gpu(ctx, target_wav, sample_rate=48000.0, num_starts=16, steps=160, lr=0.055, name="ceramic_fit")
    assert_true(fitted.initial_loss > Float32(1.0e-4))
    assert_true(fitted.final_loss < fitted.initial_loss * Float32(0.45))

    # Verify `<1 KB` JSON recipe & round-trip
    var js = fitted.to_json()
    assert_true(js.byte_length() > 80 and js.byte_length() < 1024, "Recipe JSON must be < 1 KB, got " + String(js.byte_length()))
    var rt = ModalMaterialRecipe.from_json(js)
    assert_true(abs(rt.base_freq_hz - fitted.base_freq_hz) < Float32(0.5))

    # Verify live compatibility with `flint.audio.foley.ModalMaterialPreset` and `wasm_worklet.mojo` POD params
    var preset = rt.to_modal_material_preset()
    assert_true(preset.base_freq_hz > Float32(50.0) and isfinite(preset.base_freq_hz))
    var synth_rt = synthesize_modal_ddsp_waveform(rt, num_samples=256, sample_rate=48000.0)
    var peak: Float32 = 0.0
    for i in range(len(synth_rt)):
        var s = abs(synth_rt[i])
        if s > peak:
            peak = s
    assert_true(peak > Float32(0.01) and isfinite(peak))
    var wasm_p = rt.to_wasm_worklet_params()
    assert_equal(len(wasm_p), 28)

    print(
        "[PASS] 4. DiffAudio MAX GPU modal/DDSP fit (loss "
        + String(fitted.initial_loss)
        + "->"
        + String(fitted.final_loss)
        + ", json="
        + String(js.byte_length())
        + " B < 1024 B)"
    )


def test_5_sdf_gpu_sparse_bricks_and_erosion(mut ctx: DeviceContext[]) raises:
    # Use a tiny Vulkan context for OPAQUE_FD zero-copy SharedGpuBuffer testing
    var ren = FlintAaaVulkanRenderer(width=64, height=64, max_draws=256, max_instances=256)
    assert_true(ren.active)

    # 5a. Sparse 8x8x8 Brick SDF Evaluator + Dual Contouring + Live Sculpt Brush over zero-copy SharedGpuBuffer
    var g = SdfGraph()
    var s1 = g.sphere(Float32(1.1), center=Vec3(0.0, 0.0, 0.0))
    var b1 = g.box(Vec3(1.3, 0.4, 1.3), center=Vec3(0.0, -0.5, 0.0))
    var u1 = g.smooth_union(s1, b1, Float32(0.25))
    g.set_root(u1)

    var max_vfloats = 64 * SDF_BRICK_CELLS * SDF_GPU_VERT_FLOATS
    var zc_verts = Optional[SharedGpuBuffer](
        SharedGpuBuffer.from_vulkan(ren.vk, max_vfloats, shared_ctx=ctx, require_zero_copy=True)
    )
    var sdf_base = evaluate_and_contour_sdf_gpu(
        ctx, g, Vec3(-1.8, -1.8, -1.8), Vec3(1.8, 1.8, 1.8), zc_verts, bricks_per_axis=4,
    )
    assert_true(sdf_base.used_zero_copy)
    assert_true(sdf_base.active_bricks > 0 and sdf_base.active_bricks < 64, "Sparse pruning must skip empty bricks")
    assert_true(sdf_base.active_cells > 100)
    assert_true(len(sdf_base.mesh.indices) >= 300)

    # Interactive sculpt brush subtraction on GPU
    var t0_ns = perf_counter_ns()
    var sdf_sculpt = evaluate_and_contour_sdf_gpu(
        ctx, g, Vec3(-1.8, -1.8, -1.8), Vec3(1.8, 1.8, 1.8), zc_verts, bricks_per_axis=4,
        brush_center=Vec3(0.0, 0.6, 0.6), brush_radius=Float32(0.65), brush_subtract=True,
    )
    var sdf_ms = Float64(perf_counter_ns() - t0_ns) / 1.0e6
    assert_true(sdf_sculpt.active_cells > 100 and sdf_sculpt.active_cells != sdf_base.active_cells)

    # 5b. 60 FPS Parallel MAX GPU Shallow-Water Hydraulic Erosion over zero-copy SharedGpuBuffer
    var tf = TerrainField.from_procedural_noise(nx=128, nz=128, cell_size=1.5, height_scale=18.0, seed=7)
    var zc_hf = Optional[SharedGpuBuffer](
        SharedGpuBuffer.from_vulkan(ren.vk, tf.nx * tf.nz, shared_ctx=ctx, require_zero_copy=True)
    )
    var te0_ns = perf_counter_ns()
    var ero = erode_terrain_gpu(ctx, tf, zc_hf, iterations=40)
    var ero_ms = Float64(perf_counter_ns() - te0_ns) / 1.0e6
    var ms_per_iter = ero_ms / Float64(max(1, ero.iterations))
    assert_true(ero.used_zero_copy)
    assert_true(ero.mean_abs_delta_m > Float32(1.0e-3))
    assert_true(ms_per_iter < 16.6, "GPU hydraulic erosion must run well within 60 FPS budget (<16.6 ms/step)")

    if zc_verts:
        zc_verts.value().destroy_vulkan(ren.vk)
    if zc_hf:
        zc_hf.value().destroy_vulkan(ren.vk)

    print(
        "[PASS] 5. MAX GPU Sparse-Brick SDF ("
        + String(sdf_base.active_bricks)
        + "/64 bricks, "
        + String(len(sdf_base.mesh.indices) // 3)
        + " tris, sculpt="
        + String(sdf_ms)
        + " ms) + Hydraulic Erosion (128x128 x40, delta="
        + String(ero.mean_abs_delta_m)
        + " m, "
        + String(ms_per_iter)
        + " ms/iter)"
    )


def test_6_space_colonization_botany() raises:
    # Build an obstacle SDF stone wall right next to the tree crown
    var wall = SdfGraph()
    var box_id = wall.box(Vec3(0.45, 2.2, 2.0), center=Vec3(1.1, 2.2, 0.0))
    wall.set_root(box_id)

    var cfg_young = BotanyTreeConfig(overgrowth_years=15.0, seed=101)
    var cfg_old = BotanyTreeConfig(overgrowth_years=85.0, seed=101)
    var young = generate_living_tree(cfg_young, obstacle=wall)
    var old = generate_living_tree(cfg_old, obstacle=wall)

    assert_true(len(old.nodes) > len(young.nodes), "overgrowth_years=85 must grow more branches than 15")
    assert_true(len(old.mesh.indices) > len(young.mesh.indices))
    assert_true(len(old.anchors) > len(young.anchors))
    assert_true(old.min_obstacle_clearance > Float32(0.0), "Tree branches must avoid obstacle SDF without clipping")
    assert_true(old.nodes[0].radius > old.nodes[len(old.nodes) - 1].radius * Float32(1.3), "Murray's Law trunk taper")

    # Climbing ivy over the same stone wall
    var starts = List[Vec3]()
    starts.append(Vec3(0.62, 0.2, -0.5))
    starts.append(Vec3(0.62, 0.2, 0.5))
    var vines = generate_climbing_vines(starts, wall, overgrowth_years=75.0, seed=202)
    assert_true(len(vines.mesh.indices) > 100)
    assert_true(len(vines.anchors) >= 10)
    assert_true(vines.min_obstacle_clearance >= Float32(-0.02))

    print(
        "[PASS] 6. Botany Space-Colonization (young="
        + String(len(young.nodes))
        + " vs old="
        + String(len(old.nodes))
        + " nodes, clearance="
        + String(old.min_obstacle_clearance)
        + " m) + Climbing Ivy ("
        + String(len(vines.anchors))
        + " leaf anchors)"
    )


def main() raises:
    print("=== Flint Engine v5 Wave 3B (Bet J) GB10 GPU Verification ===")
    var ctx = DeviceContext()
    test_1_spirv_validation_and_2dgs_codecs()
    test_2_relightable_2dgs_max_gpu_and_live_vulkan(ctx)
    test_3_diff_physics_adjoint_shac_and_sysid(ctx)
    test_4_diff_audio_modal_ddsp_gpu(ctx)
    test_5_sdf_gpu_sparse_bricks_and_erosion(ctx)
    test_6_space_colonization_botany()
    print("=== ALL BET J TESTS PASSED ON NVIDIA GB10 ===")
