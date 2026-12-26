"""Flint v5 R2 (M3) Test Suite: HDRI Skydome & GGX IBL, Volumetric Clouds & Offline Path Tracer."""
from std.collections import List
from std.ffi import external_call
from std.math import abs, isfinite, max, min, sqrt
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.bc_compress import decode_bc6h_hdr, uf16_bits_to_f32
from flint.assets.hdr_image import (
    EXR_MAGIC,
    EXR_NO_COMPRESSION,
    EXR_PIXEL_HALF,
    EXR_PIXEL_UINT,
    HdrImage,
    decode_exr_fp16,
    decode_hdr_or_exr,
    decode_radiance_hdr,
    encode_exr_fp16,
    encode_radiance_hdr,
)
from flint.assets.bc_compress import f32_to_uf16_bits
from flint.assets.image import decode_png
from flint.core.detmath import infinity, quiet_nan
from flint.core.math import Vec3
from flint.platform.os import env_flag, file_size, read_bytes, remove_file, write_bytes
from flint.procedural import box, mat_clay, mat_pbr, sphere
from flint.render.aaa_gi_svgf import aaa_shade_sky_shader
from flint.render.aaa_glass import aaa_glass_refract_shader
from flint.render.aaa_ibl import (
    bake_hdr_image_ibl_cubemap_and_sh9,
    eval_sh9_cpu,
    pack_hdri_equirect_rgba16f,
    rotate_dir_y_deg,
)
from flint.render.aaa_water import aaa_water_refract_shader
from flint.render.aaa_pathtrace import aaa_pathtrace_shader
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.render.spirv import SPIRV_MAGIC
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D
from flint.sketch.stage import StageStateResource


def _make_directional_hdri(width: Int = 64, height: Int = 32, lobe_rgb: Vec3 = Vec3(90000.0, 45000.0, 9000.0)) -> HdrImage:
    """Builds a deterministic equirectangular HDRI with warm orange-red `+X` (`u ~ 0.5`)
    and vivid cyan-blue `-X` (`u ~ 0.0 / 1.0`) plus bright directional lobe."""
    var img = HdrImage()
    img.valid = True
    img.width = width
    img.height = height
    img.pixels = List[Vec3](capacity=width * height)
    for y in range(height):
        var v = (Float32(y) + Float32(0.5)) / Float32(height)
        for x in range(width):
            var u = (Float32(x) + Float32(0.5)) / Float32(width)
            var sky = Vec3(0.15, 0.45, 0.95)
            # +X hemisphere around u = 0.5: vivid warm gold/red; -X around u = 0/1: cool cyan/blue
            var d_px = abs(u - Float32(0.5))
            if d_px < Float32(0.22):
                sky = Vec3(1.8, 0.55, 0.12)
            elif u < Float32(0.22) or u > Float32(0.78):
                sky = Vec3(0.08, 0.85, 1.75)
            if v > Float32(0.55):
                sky = sky * Float32(0.25)
            # Bright directional lobe at (+X, above horizon)
            if abs(u - Float32(0.5)) < Float32(0.06) and abs(v - Float32(0.32)) < Float32(0.08):
                sky = lobe_rgb
            img.pixels.append(sky)
    return img^


def _mean_luma(pixels: List[UInt32], width: Int, y0: Int, y1: Int) -> Float64:
    var acc = Float64(0.0)
    var cnt = 0
    for y in range(y0, y1):
        for x in range(width):
            var c = pixels[y * width + x]
            var r = Float64((c >> 16) & 0xFF)
            var g = Float64((c >> 8) & 0xFF)
            var b = Float64(c & 0xFF)
            acc += 0.2126 * r + 0.7152 * g + 0.0722 * b
            cnt += 1
    return acc / Float64(max(1, cnt))


def _mean_rgb(pixels: List[UInt32], width: Int, x0: Int, x1: Int, y0: Int, y1: Int) -> Vec3:
    var ar = Float64(0.0)
    var ag = Float64(0.0)
    var ab = Float64(0.0)
    var cnt = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            var c = pixels[y * width + x]
            ar += Float64((c >> 16) & 0xFF)
            ag += Float64((c >> 8) & 0xFF)
            ab += Float64(c & 0xFF)
            cnt += 1
    var inv = Float64(1.0) / Float64(max(1, cnt))
    return Vec3(Float32(ar * inv), Float32(ag * inv), Float32(ab * inv))


def _pixel_diff_count(a: List[UInt32], b: List[UInt32], width: Int, x0: Int, x1: Int, y0: Int, y1: Int, thresh: Int = 8) -> Int:
    var diffs = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            var idx = y * width + x
            var ca = a[idx]
            var cb = b[idx]
            var dr = abs(Int((ca >> 16) & 0xFF) - Int((cb >> 16) & 0xFF))
            var dg = abs(Int((ca >> 8) & 0xFF) - Int((cb >> 8) & 0xFF))
            var db = abs(Int(ca & 0xFF) - Int(cb & 0xFF))
            if dr > thresh or dg > thresh or db > thresh:
                diffs += 1
    return diffs


def test_hdr_and_exr_decode_and_fp16_sanitization() raises:
    var pid = String(external_call["getpid", Int32]())
    var hdr_path = "/tmp/m3_r2_decode_" + pid + ".hdr"
    var exr_path = "/tmp/m3_r2_decode_" + pid + ".exr"

    var src = _make_directional_hdri(64, 32, lobe_rgb=Vec3(120000.0, 60000.0, 12000.0))
    var hdr_bytes = encode_radiance_hdr(src.pixels, src.width, src.height)
    assert_true(len(hdr_bytes) > 32)
    assert_true(write_bytes(hdr_path, hdr_bytes))

    var exr_bytes = encode_exr_fp16(src.pixels, src.width, src.height)
    assert_true(len(exr_bytes) > 64)
    assert_true(write_bytes(exr_path, exr_bytes))

    var dec_hdr = decode_radiance_hdr(read_bytes(hdr_path))
    assert_true(dec_hdr.valid)
    assert_equal(dec_hdr.width, 64)
    assert_equal(dec_hdr.height, 32)
    assert_equal(len(dec_hdr.pixels), 64 * 32)
    var max_hdr_val = Float32(0.0)
    for px in dec_hdr.pixels:
        assert_true(isfinite(px.x) and isfinite(px.y) and isfinite(px.z))
        assert_true(px.x >= Float32(0.0) and px.y >= Float32(0.0) and px.z >= Float32(0.0))
        max_hdr_val = max(max_hdr_val, px.x)
    assert_true(max_hdr_val > Float32(10000.0), "Radiance HDR must preserve bright lobe")

    var dec_exr = decode_exr_fp16(read_bytes(exr_path))
    assert_true(dec_exr.valid)
    assert_equal(dec_exr.width, 64)
    assert_equal(dec_exr.height, 32)
    assert_equal(len(dec_exr.pixels), 64 * 32)
    for px in dec_exr.pixels:
        assert_true(isfinite(px.x) and isfinite(px.y) and isfinite(px.z))
        assert_true(px.x >= Float32(0.0) and px.y >= Float32(0.0) and px.z >= Float32(0.0))

    # pack_hdri_equirect_rgba16f must sanitize NaN, +/-Inf, negative, and >65504.0 values to finite FP16!
    var dirty = HdrImage()
    dirty.valid = True
    dirty.width = 16
    dirty.height = 8
    dirty.pixels = List[Vec3](length=16 * 8, fill=Vec3(1.0, 2.0, 3.0))
    dirty.pixels[0] = Vec3(quiet_nan(), infinity(), Float32(-5.0))
    dirty.pixels[1] = Vec3(Float32(1.0e12), Float32(65504.0), Float32(-infinity()))
    var packed_dirty = pack_hdri_equirect_rgba16f(dirty, max_width=2048, max_height=1024)
    assert_true(packed_dirty.valid)
    assert_equal(packed_dirty.width, 16)
    assert_equal(packed_dirty.height, 8)
    assert_equal(len(packed_dirty.rgba16f), 16 * 8 * 4)
    for i in range(16 * 8):
        var r = uf16_bits_to_f32(Int(packed_dirty.rgba16f[i * 4 + 0]))
        var g = uf16_bits_to_f32(Int(packed_dirty.rgba16f[i * 4 + 1]))
        var b = uf16_bits_to_f32(Int(packed_dirty.rgba16f[i * 4 + 2]))
        assert_true(isfinite(r) and r >= Float32(0.0) and r <= Float32(65504.0))
        assert_true(isfinite(g) and g >= Float32(0.0) and g <= Float32(65504.0))
        assert_true(isfinite(b) and b >= Float32(0.0) and b <= Float32(65504.0))
        assert_equal(packed_dirty.rgba16f[i * 4 + 3], UInt16(0x3C00))
    assert_equal(uf16_bits_to_f32(Int(packed_dirty.rgba16f[0])), Float32(0.0))
    assert_equal(uf16_bits_to_f32(Int(packed_dirty.rgba16f[1])), Float32(0.0))
    assert_equal(uf16_bits_to_f32(Int(packed_dirty.rgba16f[2])), Float32(0.0))
    assert_equal(uf16_bits_to_f32(Int(packed_dirty.rgba16f[4])), Float32(65504.0))

    # Downsampling preserves aspect ratio and finiteness
    var big = _make_directional_hdri(256, 128, lobe_rgb=Vec3(500.0, 300.0, 100.0))
    var packed_ds = pack_hdri_equirect_rgba16f(big, max_width=64, max_height=32)
    assert_true(packed_ds.valid)
    assert_equal(packed_ds.width, 64)
    assert_equal(packed_ds.height, 32)
    assert_equal(len(packed_ds.rgba16f), 64 * 32 * 4)

    var workshop_path = "examples/sketches/learn/work_light/workshop.hdr"
    if file_size(workshop_path) > 0:
        var ws_img = decode_hdr_or_exr(read_bytes(workshop_path))
        assert_true(ws_img.valid and ws_img.width > 0 and ws_img.height > 0)
        var ws_packed = pack_hdri_equirect_rgba16f(ws_img, max_width=512, max_height=256)
        assert_true(ws_packed.valid and ws_packed.width <= 512 and ws_packed.height <= 256)

    _ = remove_file(hdr_path)
    _ = remove_file(exr_path)


def test_rotated_ibl_baking_and_sky_shader_spirv() raises:
    var img = HdrImage()
    img.valid = True
    img.width = 64
    img.height = 32
    img.pixels = List[Vec3](length=64 * 32, fill=Vec3(0.1, 0.1, 0.1))
    # Bright red lobe at +X (u = 0.5, y = 16 -> x = 32)
    for y in range(12, 20):
        for x in range(29, 35):
            img.pixels[y * 64 + x] = Vec3(40.0, 2.0, 1.0)

    var d0 = rotate_dir_y_deg(Vec3(0.0, 0.0, 1.0), Float32(90.0))
    assert_true(abs(d0.x - Float32(1.0)) < Float32(1e-4) and abs(d0.z) < Float32(1e-4))

    var ibl0 = bake_hdr_image_ibl_cubemap_and_sh9(img, base_dim=16, mip_levels=4, ggx_samples=16, rotation_deg=0.0)
    var ibl90 = bake_hdr_image_ibl_cubemap_and_sh9(img, base_dim=16, mip_levels=4, ggx_samples=16, rotation_deg=90.0)
    assert_equal(len(ibl0.mip_face_bytes), 4 * 6)
    assert_equal(len(ibl90.mip_face_bytes), 4 * 6)
    for k in range(9):
        assert_true(isfinite(ibl0.sh9[k].x) and isfinite(ibl0.sh9[k].y) and isfinite(ibl0.sh9[k].z))
        assert_true(isfinite(ibl90.sh9[k].x) and isfinite(ibl90.sh9[k].y) and isfinite(ibl90.sh9[k].z))

    for face in range(6):
        var dec = decode_bc6h_hdr(ibl90.mip_face_bytes[face], 16, 16)
        assert_equal(len(dec), 16 * 16)
        for v in dec:
            assert_true(isfinite(v.x) and isfinite(v.y) and isfinite(v.z))

    var e0_px = eval_sh9_cpu(ibl0.sh9, Vec3(1.0, 0.0, 0.0))
    var e0_pz = eval_sh9_cpu(ibl0.sh9, Vec3(0.0, 0.0, 1.0))
    var e90_px = eval_sh9_cpu(ibl90.sh9, Vec3(1.0, 0.0, 0.0))
    var e90_pz = eval_sh9_cpu(ibl90.sh9, Vec3(0.0, 0.0, 1.0))
    assert_true(e0_px.x > e0_pz.x * Float32(1.3), "0 deg SH9 peak must align with +X")
    assert_true(e90_pz.x > e90_px.x * Float32(1.3), "90 deg SH9 peak must rotate to +Z")

    var spv_tiled = aaa_shade_sky_shader(True)
    var spv_full = aaa_shade_sky_shader(False)
    assert_true(len(spv_tiled) > 64 and spv_tiled[0] == SPIRV_MAGIC)
    assert_true(len(spv_full) > 64 and spv_full[0] == SPIRV_MAGIC)


def test_stage3d_set_hdri_cpu_and_gpu() raises:
    var pid = String(external_call["getpid", Int32]())
    var hdr_path = "/tmp/m3_r2_stage_" + pid + ".hdr"
    var exr_path = "/tmp/m3_r2_stage_" + pid + ".exr"

    var src = _make_directional_hdri(128, 64, lobe_rgb=Vec3(80.0, 28.0, 6.0))
    var hdr_bytes = encode_radiance_hdr(src.pixels, src.width, src.height)
    var exr_bytes = encode_exr_fp16(src.pixels, src.width, src.height)
    assert_true(write_bytes(hdr_path, hdr_bytes))
    assert_true(write_bytes(exr_path, exr_bytes))

    # 1. Tier-0 CPU API verification (always runs, including CI with VK_ICD_FILENAMES=/nonexistent/none.json)
    var cpu = Stage3D("M3.1 Tier0 HDRI", width=128, height=72, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_false(cpu.set_hdri("/tmp/does_not_exist_m3_hdri_" + pid + ".hdr"))
    assert_true(cpu.set_hdri(hdr_path, rotation_deg=45.0, intensity=1.75, show_background=True))
    var st0 = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_true(st0[].hdri_active)
    assert_true(st0[].hdri_show_background)
    assert_true(abs(st0[].hdri_rotation_deg - Float32(45.0)) < Float32(1e-4))
    assert_true(abs(st0[].hdri_intensity - Float32(1.75)) < Float32(1e-4))
    assert_true(st0[].probe_revision >= 1)

    cpu.mood("neon_rain")
    var st1 = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_true(st1[].hdri_active, "mood() must preserve active HDRI")
    assert_true(st1[].hdri_show_background)
    assert_true(abs(st1[].hdri_intensity - Float32(1.75)) < Float32(1e-4))
    assert_true(cpu.set_hdri(exr_path, rotation_deg=0.0, intensity=1.0, show_background=False))
    var st2 = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_false(st2[].hdri_show_background)
    assert_true(cpu.step(Float32(1.0 / 60.0)))
    cpu.app.shutdown()

    # 2. Live Vulkan Stage3D verification
    var stage = Stage3D("M3.1 Vulkan HDRI", width=256, height=144, mood="golden_hour", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 requires Vulkan for M3.1 HDRI tests")
    if stage.uses_vulkan():
        _ = stage.add(sphere(0.65, segs=24, smooth=True), mat_pbr(Vec3(0.92, 0.92, 0.95), roughness=0.06, metallic=1.0), pos=Vec3(-0.9, -0.35, 0.0))
        _ = stage.add(sphere(0.65, segs=24, smooth=True), mat_clay(Vec3(0.85, 0.85, 0.85)), pos=Vec3(0.9, -0.35, 0.0))
        # Aim horizontally slightly upward so top half is pure sky and lower half includes both spheres
        stage.set_camera(Vec3(0.0, -0.1, 4.8), Vec3(0.0, 0.45, 0.0), fov_deg=50.0)
        stage.set_exposure(Float32(1.0))
        _ = stage.set_bloom(Float32(0.0))
        var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
        if ren_ptr:
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].enable_auto_exposure = False

        var p_gh = "/tmp/m3_r2_gh_" + pid + ".png"
        var p_nr = "/tmp/m3_r2_nr_" + pid + ".png"
        var p_r0 = "/tmp/m3_r2_r0_" + pid + ".png"
        var p_r180 = "/tmp/m3_r2_r180_" + pid + ".png"
        var p_low = "/tmp/m3_r2_low_" + pid + ".png"
        var p_high = "/tmp/m3_r2_high_" + pid + ".png"
        var p_nobg = "/tmp/m3_r2_nobg_" + pid + ".png"
        var p_exr = "/tmp/m3_r2_exr_" + pid + ".png"

        # A. HDRI skydome active under golden_hour & neon_rain (sky_zenith_clear bypassed)
        assert_true(stage.set_hdri(hdr_path, rotation_deg=0.0, intensity=1.2, show_background=True))
        assert_true(stage.capture_shot(p_gh))
        var img_gh = decode_png(read_bytes(p_gh))
        assert_equal(img_gh.width, 256)
        assert_equal(img_gh.height, 144)
        var gh_sky_lum = _mean_luma(img_gh.pixels, 256, 4, 48)
        assert_true(gh_sky_lum > 40.0, "HDRI skydome must render bright sky under golden_hour")

        stage.mood("neon_rain")
        if ren_ptr:
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].enable_auto_exposure = False
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].cloud_coverage = Float32(0.0)
        assert_true(stage.capture_shot(p_nr))
        var img_nr = decode_png(read_bytes(p_nr))
        var nr_sky_lum = _mean_luma(img_nr.pixels, 256, 4, 48)
        assert_true(nr_sky_lum > 40.0, "HDRI skydome must bypass neon_rain sky_zenith_clear override")

        # B. Rotation 0 vs 180 deg changes both sky background and sphere IBL reflections/shading
        stage.mood("void_gallery")
        if ren_ptr:
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].enable_auto_exposure = False
        assert_true(stage.set_hdri(hdr_path, rotation_deg=0.0, intensity=1.2, show_background=True))
        assert_true(stage.capture_shot(p_r0))
        assert_true(stage.set_hdri(hdr_path, rotation_deg=180.0, intensity=1.2, show_background=True))
        assert_true(stage.capture_shot(p_r180))
        var img_r0 = decode_png(read_bytes(p_r0))
        var img_r180 = decode_png(read_bytes(p_r180))
        var sky_rot_diff = _pixel_diff_count(img_r0.pixels, img_r180.pixels, 256, 16, 240, 4, 48, thresh=12)
        var geom_rot_diff = _pixel_diff_count(img_r0.pixels, img_r180.pixels, 256, 60, 196, 80, 136, thresh=6)
        assert_true(sky_rot_diff > 500, "180 deg rotation must shift HDRI sky background pixels")
        assert_true(geom_rot_diff > 100, "180 deg rotation must rotate IBL reflections and shading")

        # C. Intensity 0.5 vs 2.5 increases rendered luminance
        assert_true(stage.set_hdri(hdr_path, rotation_deg=0.0, intensity=0.5, show_background=True))
        assert_true(stage.capture_shot(p_low))
        assert_true(stage.set_hdri(hdr_path, rotation_deg=0.0, intensity=2.5, show_background=True))
        assert_true(stage.capture_shot(p_high))
        var img_low = decode_png(read_bytes(p_low))
        var img_high = decode_png(read_bytes(p_high))
        var lum_low = _mean_luma(img_low.pixels, 256, 0, 144)
        var lum_high = _mean_luma(img_high.pixels, 256, 0, 144)
        assert_true(lum_high > lum_low + 20.0, "Higher HDRI intensity must increase rendered luminance")

        # D. show_background=False switches background away from HDRI while keeping IBL active
        stage.mood("golden_hour")
        if ren_ptr:
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].enable_auto_exposure = False
        assert_true(stage.set_hdri(hdr_path, rotation_deg=0.0, intensity=1.5, show_background=False))
        assert_true(stage.capture_shot(p_nobg))
        var img_nobg = decode_png(read_bytes(p_nobg))
        var bg_diff = _pixel_diff_count(img_r0.pixels, img_nobg.pixels, 256, 16, 240, 4, 48, thresh=10)
        assert_true(bg_diff > 500, "show_background=False must replace HDRI skydome with mood/procedural sky")

        # E. .exr HDRI loading renders cleanly
        assert_true(stage.set_hdri(exr_path, rotation_deg=30.0, intensity=1.2, show_background=True))
        assert_true(stage.capture_shot(p_exr))
        var img_exr = decode_png(read_bytes(p_exr))
        assert_true(_mean_luma(img_exr.pixels, 256, 4, 48) > 30.0, "EXR HDRI skydome must render non-blank sky")

        _ = remove_file(p_gh)
        _ = remove_file(p_nr)
        _ = remove_file(p_r0)
        _ = remove_file(p_r180)
        _ = remove_file(p_low)
        _ = remove_file(p_high)
        _ = remove_file(p_nobg)
        _ = remove_file(p_exr)
    stage.app.shutdown()

    _ = remove_file(hdr_path)
    _ = remove_file(exr_path)


def test_stage3d_set_clouds_cpu_api_and_interactions() raises:
    var spv_w_rt = aaa_water_refract_shader(True)
    var spv_w_nr = aaa_water_refract_shader(False)
    var spv_glass = aaa_glass_refract_shader()
    assert_true(len(spv_w_rt) > 64 and spv_w_rt[0] == SPIRV_MAGIC)
    assert_true(len(spv_w_nr) > 64 and spv_w_nr[0] == SPIRV_MAGIC)
    assert_true(len(spv_glass) > 64 and spv_glass[0] == SPIRV_MAGIC)

    var pid = String(external_call["getpid", Int32]())
    var hdr_path = "/tmp/m3_r2_clouds_cpu_" + pid + ".hdr"
    var src = _make_directional_hdri(64, 32, lobe_rgb=Vec3(60.0, 30.0, 10.0))
    var hdr_bytes = encode_radiance_hdr(src.pixels, src.width, src.height)
    assert_true(write_bytes(hdr_path, hdr_bytes))

    var cpu = Stage3D("M3.2 Tier0 Clouds", width=128, height=72, mood="overcast_studio", headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var st_init = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_false(st_init[].clouds_explicitly_set)
    assert_true(abs(st_init[].cloud_coverage - Float32(0.88)) < Float32(1e-4))

    # Non-explicit mood clouds must clear on set_hdri(..., show_background=True) even on Tier 0
    assert_true(cpu.set_hdri(hdr_path, show_background=True))
    var st_hdri = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_true(abs(st_hdri[].cloud_coverage) < Float32(1e-5))

    # Non-finite input rejection must return False and preserve prior state
    assert_true(cpu.set_clouds(Float32(0.45), Vec3(10.0, 0.0, -5.0), Float32(2.1)))
    assert_false(cpu.set_clouds(quiet_nan()))
    assert_false(cpu.set_clouds(infinity()))
    assert_false(cpu.set_clouds(Float32(0.5), Vec3(quiet_nan(), 0.0, 0.0)))
    assert_false(cpu.set_clouds(Float32(0.5), Vec3(0.0, infinity(), 0.0)))
    assert_false(cpu.set_clouds(Float32(0.5), Vec3(0.0, 0.0, -infinity())))
    assert_false(cpu.set_clouds(Float32(0.5), Vec3(1.0, 0.0, 0.0), quiet_nan()))
    assert_false(cpu.set_clouds(Float32(0.5), Vec3(1.0, 0.0, 0.0), infinity()))
    var st_pres = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_true(abs(st_pres[].cloud_coverage - Float32(0.45)) < Float32(1e-4))
    assert_true(abs(st_pres[].cloud_altitude_km - Float32(2.1)) < Float32(1e-4))
    assert_true(abs(st_pres[].cloud_wind_velocity.x - Float32(10.0)) < Float32(1e-4))

    # Clamping checks
    assert_true(cpu.set_clouds(Float32(-0.5), Vec3(2.0, 0.0, 1.0), Float32(0.05)))
    var st_low = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_true(abs(st_low[].cloud_coverage) < Float32(1e-5))
    assert_true(abs(st_low[].cloud_altitude_km - Float32(0.3)) < Float32(1e-4))

    assert_true(cpu.set_clouds(Float32(2.5), Vec3(20.0, 1.0, -8.0), Float32(50.0)))
    var st_high = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_true(st_high[].clouds_explicitly_set)
    assert_true(abs(st_high[].cloud_coverage - Float32(1.0)) < Float32(1e-4))
    assert_true(abs(st_high[].cloud_altitude_km - Float32(12.0)) < Float32(1e-4))

    # Explicit clouds must survive set_hdri and mood()
    assert_true(cpu.set_clouds(Float32(0.65), Vec3(20.0, 0.0, -10.0), Float32(2.4)))
    assert_true(cpu.set_hdri(hdr_path, show_background=True))
    cpu.mood("void_gallery")
    cpu.mood("neon_rain")
    var st_mood = cpu.app.resources.get_ptr[StageStateResource]().value()
    assert_true(st_mood[].clouds_explicitly_set)
    assert_true(abs(st_mood[].cloud_coverage - Float32(0.65)) < Float32(1e-4))
    assert_true(abs(st_mood[].cloud_altitude_km - Float32(2.4)) < Float32(1e-4))

    # Wind integration across Stage3D.step(1.5)
    assert_true(cpu.step(Float32(1.5)))
    var st_step = cpu.app.resources.get_ptr[StageStateResource]().value()
    var ren_step = cpu.app.resources.get_ptr[ScalableRenderer]().value()
    assert_true(abs(st_step[].cloud_wind_offset.x - Float32(30.0)) < Float32(1e-3))
    assert_true(abs(st_step[].cloud_wind_offset.z - Float32(-15.0)) < Float32(1e-3))
    assert_true(abs(ren_step[].cloud_wind_offset.x - Float32(30.0)) < Float32(1e-3))

    cpu.app.shutdown()
    _ = remove_file(hdr_path)


def test_stage3d_clouds_water_and_glass_reflections_gpu() raises:
    var pid = String(external_call["getpid", Int32]())
    var hdr_path = "/tmp/m3_r2_clouds_gpu_" + pid + ".hdr"
    var src = _make_directional_hdri(128, 64, lobe_rgb=Vec3(45.0, 20.0, 6.0))
    var hdr_bytes = encode_radiance_hdr(src.pixels, src.width, src.height)
    assert_true(write_bytes(hdr_path, hdr_bytes))

    var stage = Stage3D("M3.2 Vulkan Clouds", width=256, height=144, mood="golden_hour", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 requires Vulkan for M3.2 volumetric cloud tests")
    if stage.uses_vulkan():
        stage.water_plane(
            y=Float32(-0.45),
            absorption=Vec3(0.45, 0.14, 0.08),
            wave_scale=Float32(0.04),
            foam=Float32(0.0),
            bounds_min_xz=(Float32(-200.0), Float32(-200.0)),
            bounds_max_xz=(Float32(200.0), Float32(200.0)),
        )
        _ = stage.add(
            sphere(Float32(0.85), segs=32, smooth=True),
            StageMaterial.glass(
                tint=Vec3(0.95, 0.98, 1.0),
                roughness=Float32(0.02),
                ior=Float32(1.5),
                opacity=Float32(0.04),
                density=Float32(0.35),
            ),
            pos=Vec3(-0.95, 0.15, 0.0),
        )
        stage.set_camera(Vec3(0.0, 0.35, 3.8), Vec3(0.0, -0.05, 0.0), fov_deg=52.0)
        stage.set_exposure(Float32(1.0))
        _ = stage.set_bloom(Float32(0.0))
        var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
        if ren_ptr:
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].enable_auto_exposure = False

        var p_c0 = "/tmp/m3_r2_c0_" + pid + ".png"
        var p_c75 = "/tmp/m3_r2_c75_" + pid + ".png"
        var p_wind = "/tmp/m3_r2_wind_" + pid + ".png"
        var p_alt_low = "/tmp/m3_r2_alt_low_" + pid + ".png"
        var p_alt_high = "/tmp/m3_r2_alt_high_" + pid + ".png"
        var p_hc0 = "/tmp/m3_r2_hc0_" + pid + ".png"
        var p_hc80 = "/tmp/m3_r2_hc80_" + pid + ".png"
        var p_nr = "/tmp/m3_r2_c_nr_" + pid + ".png"

        # 1. coverage = 0.0 vs 0.75 in sky, water reflection, and glass reflection/refraction
        assert_true(stage.set_clouds(Float32(0.0), Vec3(0.0, 0.0, 0.0), Float32(1.65)))
        assert_true(stage.capture_shot(p_c0))
        assert_true(stage.set_clouds(Float32(0.75), Vec3(0.0, 0.0, 0.0), Float32(1.65)))
        assert_true(stage.capture_shot(p_c75))
        var img_c0 = decode_png(read_bytes(p_c0))
        var img_c75 = decode_png(read_bytes(p_c75))
        var sky_diff = _pixel_diff_count(img_c0.pixels, img_c75.pixels, 256, 145, 248, 4, 44, thresh=5)
        var water_diff = _pixel_diff_count(img_c0.pixels, img_c75.pixels, 256, 145, 248, 92, 138, thresh=5)
        var glass_diff = _pixel_diff_count(img_c0.pixels, img_c75.pixels, 256, 68, 114, 46, 94, thresh=4)
        assert_true(sky_diff > 100, "Volumetric clouds must visibly alter primary sky")
        assert_true(water_diff > 60, "Volumetric clouds must reflect natively in water")
        assert_true(glass_diff > 40, "Volumetric clouds must reflect/refract natively in glass")

        # 2. Wind animation shifts cloud patterns in sky, water, and glass
        assert_true(stage.set_clouds(Float32(0.75), Vec3(240.0, 0.0, 90.0), Float32(1.65)))
        assert_true(stage.step(Float32(2.5)))
        assert_true(stage.capture_shot(p_wind))
        var img_wind = decode_png(read_bytes(p_wind))
        var sky_wind_diff = _pixel_diff_count(img_c75.pixels, img_wind.pixels, 256, 145, 248, 4, 44, thresh=4)
        var water_wind_diff = _pixel_diff_count(img_c75.pixels, img_wind.pixels, 256, 145, 248, 92, 138, thresh=4)
        var glass_wind_diff = _pixel_diff_count(img_c75.pixels, img_wind.pixels, 256, 68, 114, 46, 94, thresh=3)
        assert_true(sky_wind_diff > 80, "Cloud wind velocity must shift sky cloud pattern")
        assert_true(water_wind_diff > 40, "Cloud wind velocity must shift water cloud reflection")
        assert_true(glass_wind_diff > 20, "Cloud wind velocity must shift glass cloud reflection")

        # 3. Altitude variation (0.7 km vs 4.5 km) changes cloud projection in sky & water reflection
        assert_true(stage.set_clouds(Float32(0.75), Vec3(0.0, 0.0, 0.0), Float32(0.7)))
        assert_true(stage.capture_shot(p_alt_low))
        assert_true(stage.set_clouds(Float32(0.75), Vec3(0.0, 0.0, 0.0), Float32(4.5)))
        assert_true(stage.capture_shot(p_alt_high))
        var img_alow = decode_png(read_bytes(p_alt_low))
        var img_ahigh = decode_png(read_bytes(p_alt_high))
        assert_true(_pixel_diff_count(img_alow.pixels, img_ahigh.pixels, 256, 145, 248, 4, 44, thresh=4) > 50, "Cloud altitude must change sky projection")
        assert_true(_pixel_diff_count(img_alow.pixels, img_ahigh.pixels, 256, 145, 248, 92, 138, thresh=4) > 30, "Cloud altitude must change water reflection")

        # 4. Clouds with active HDRI skydome (coverage 0.0 vs 0.80)
        assert_true(stage.set_hdri(hdr_path, rotation_deg=0.0, intensity=1.0, show_background=True))
        assert_true(stage.set_clouds(Float32(0.0), Vec3(0.0, 0.0, 0.0), Float32(1.8)))
        assert_true(stage.capture_shot(p_hc0))
        assert_true(stage.set_clouds(Float32(0.80), Vec3(0.0, 0.0, 0.0), Float32(1.8)))
        assert_true(stage.capture_shot(p_hc80))
        var img_hc0 = decode_png(read_bytes(p_hc0))
        var img_hc80 = decode_png(read_bytes(p_hc80))
        assert_true(_pixel_diff_count(img_hc0.pixels, img_hc80.pixels, 256, 145, 248, 4, 44, thresh=5) > 80, "Clouds must render over active HDRI sky")
        assert_true(_pixel_diff_count(img_hc0.pixels, img_hc80.pixels, 256, 145, 248, 92, 138, thresh=5) > 40, "Clouds over HDRI must reflect in water")
        assert_true(_pixel_diff_count(img_hc0.pixels, img_hc80.pixels, 256, 68, 114, 46, 94, thresh=4) > 25, "Clouds over HDRI must reflect/refract in glass")

        # 5. Mood transition (`neon_rain`) preserves explicit clouds and renders non-blank
        stage.mood("neon_rain")
        if ren_ptr:
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].enable_auto_exposure = False
        assert_true(stage.capture_shot(p_nr))
        var img_nr = decode_png(read_bytes(p_nr))
        assert_true(_mean_luma(img_nr.pixels, 256, 0, 144) > 3.0, "neon_rain with clouds + water + glass must render non-blank")

        # 6. Front-face Fresnel reflection on glass with opaque wall blocking refracted sky behind glass
        stage.mood("golden_hour")
        if ren_ptr:
            ren_ptr.value()[unsafe_offset=0].gpu_slot[0].enable_auto_exposure = False
        _ = stage.add(box(Float32(3.4), Float32(3.4), Float32(0.2)), mat_clay(Vec3(0.04, 0.04, 0.05)), pos=Vec3(-0.95, 0.0, -1.6))
        var p_fg0 = "/tmp/m3_r2_fg0_" + pid + ".png"
        var p_fg85 = "/tmp/m3_r2_fg85_" + pid + ".png"
        assert_true(stage.set_clouds(Float32(0.0), Vec3(0.0, 0.0, 0.0), Float32(1.65)))
        assert_true(stage.capture_shot(p_fg0))
        assert_true(stage.set_clouds(Float32(0.85), Vec3(0.0, 0.0, 0.0), Float32(1.65)))
        assert_true(stage.capture_shot(p_fg85))
        var img_fg0 = decode_png(read_bytes(p_fg0))
        var img_fg85 = decode_png(read_bytes(p_fg85))
        var front_glass_diff = _pixel_diff_count(img_fg0.pixels, img_fg85.pixels, 256, 68, 114, 46, 78, thresh=3)
        assert_true(front_glass_diff > 15, "Front-face Fresnel reflection on glass must show clouds even when opaque geometry blocks refraction")

        _ = remove_file(p_fg0)
        _ = remove_file(p_fg85)
        _ = remove_file(p_c0)
        _ = remove_file(p_c75)
        _ = remove_file(p_wind)
        _ = remove_file(p_alt_low)
        _ = remove_file(p_alt_high)
        _ = remove_file(p_hc0)
        _ = remove_file(p_hc80)
        _ = remove_file(p_nr)
    stage.app.shutdown()
    _ = remove_file(hdr_path)


def _mean_rgb_region(
    pixels: List[UInt32], width: Int, x0: Int, x1: Int, y0: Int, y1: Int
) -> Vec3:
    return _mean_rgb(pixels, width, x0, x1, y0, y1)


def _region_horiz_contrast(
    pixels: List[UInt32], width: Int, x0: Int, x1: Int, y0: Int, y1: Int
) -> Float64:
    var sum_abs_dx = Float64(0.0)
    var cnt = 0
    for y in range(y0, y1):
        for x in range(x0, x1 - 1):
            var c0 = pixels[y * width + x]
            var c1 = pixels[y * width + x + 1]
            var l0 = (
                0.2126 * Float64((c0 >> 16) & 0xFF)
                + 0.7152 * Float64((c0 >> 8) & 0xFF)
                + 0.0722 * Float64(c0 & 0xFF)
            )
            var l1 = (
                0.2126 * Float64((c1 >> 16) & 0xFF)
                + 0.7152 * Float64((c1 >> 8) & 0xFF)
                + 0.0722 * Float64(c1 & 0xFF)
            )
            sum_abs_dx += abs(l1 - l0)
            cnt += 1
    return sum_abs_dx / Float64(max(1, cnt))


def test_path_tracer_shader_and_api_validation() raises:
    var spv_rq = aaa_pathtrace_shader(enable_ray_query=True)
    assert_true(len(spv_rq) > 64)
    assert_equal(spv_rq[0], SPIRV_MAGIC)
    var spv_no_rq = aaa_pathtrace_shader(enable_ray_query=False)
    assert_true(len(spv_no_rq) > 64)
    assert_equal(spv_no_rq[0], SPIRV_MAGIC)

    var stage = Stage3D("pt_cpu_api", width=160, height=96, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_false(stage.set_path_tracer(True, aperture_fstop=quiet_nan()))
    assert_false(stage.set_path_tracer(True, focus_distance_m=infinity()))
    assert_false(stage.set_path_tracer(True, shutter_seconds=quiet_nan()))
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=8,
            max_bounces=5,
            aperture_fstop=Float32(1.4),
            focus_distance_m=Float32(3.5),
            shutter_seconds=Float32(0.03),
        )
    )

    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(ren_ptr))
    ref ren = ren_ptr.value()[unsafe_offset=0]
    assert_true(ren.pt_enabled)
    assert_equal(ren.pt_samples_per_pixel, 8)
    assert_equal(ren.pt_max_bounces, 5)
    assert_true(abs(ren.pt_aperture_fstop - Float32(1.4)) < Float32(1e-3))
    assert_true(abs(ren.pt_focus_distance_m - Float32(3.5)) < Float32(1e-3))
    assert_true(abs(ren.pt_shutter_seconds - Float32(0.03)) < Float32(1e-4))

    _ = stage.add(box(Float32(1.2), Float32(1.2), Float32(1.2)), mat_clay(Vec3(0.8, 0.3, 0.2)), pos=Vec3(0.0, 0.6, 0.0))
    stage.set_camera(Vec3(0.0, 1.2, -3.5), Vec3(0.0, 0.6, 0.0))
    var cpu_cap = stage.capture_pixels()
    assert_true(cpu_cap[0], "CPU Tier-0 fallback capture_pixels must succeed with path tracer enabled")
    assert_equal(cpu_cap[2], 160)
    assert_equal(cpu_cap[3], 96)
    assert_true(_mean_luma(cpu_cap[1], 160, 0, 96) > 3.0)

    assert_equal(ren.pt_max_bounces, 5, "live GI defaults must preserve the offline path tracer settings")

    # Lazy Vulkan replay preserves set_path_tracer settings
    if ren.try_enable_headless_vulkan(160, 96):
        assert_true(ren.gpu_slot[0].enable_path_tracer, "Lazy Vulkan enable must replay pt_enabled")
        assert_equal(ren.gpu_slot[0].pt_samples_per_pixel, 8)
        assert_equal(ren.gpu_slot[0].pt_max_bounces, 5)

    stage.app.shutdown()


def test_path_tracer_multi_bounce_gi_and_convergence() raises:
    var stage = Stage3D("pt_gi_conv", width=160, height=120, headless=True)
    var require_gpu = env_flag("FLINT_REQUIRE_GPU")
    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    var has_rt_gpu = stage.uses_vulkan() and Bool(ren_ptr) and ren_ptr.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query
    if require_gpu:
        assert_true(has_rt_gpu, "FLINT_REQUIRE_GPU=1 requires Vulkan + ray_query for path tracer GI test")
    if not has_rt_gpu:
        stage.app.shutdown()
        return

    stage.mood("void_gallery")
    ref gpu = ren_ptr.value()[unsafe_offset=0].gpu_slot[0]
    gpu.enable_auto_exposure = False
    gpu.exposure = Float32(1.0)
    gpu.sun_dir = Vec3(0.15, 0.98, 0.08).normalized()
    gpu.sun_radiance = Vec3(14.0, 13.0, 11.0)
    gpu.ibl_intensity = Float32(0.0)
    gpu.sky_zenith_clear = Vec3(0.0, 0.0, 0.0)
    gpu.sky_horizon_clear = Vec3(0.0, 0.0, 0.0)

    # Sunlit vivid red-orange floor outside/beneath an overhang, bouncing red indirect GI onto a shadowed white vertical wall!
    _ = stage.add(box(Float32(6.0), Float32(0.2), Float32(6.0)), mat_clay(Vec3(0.95, 0.08, 0.03)), pos=Vec3(0.0, -0.1, 0.0))
    # Shadowed white back wall inside roofed alcove (`z = 1.6`, roof blocks overhead sun above `y = 2.0`)
    _ = stage.add(box(Float32(5.0), Float32(2.4), Float32(0.25)), mat_clay(Vec3(0.90, 0.90, 0.90)), pos=Vec3(0.0, 1.1, 1.5))
    # Roof overhang extending from `z = -0.3` to `z = 1.7` (`y = 2.15`) shading the back wall from direct sun while leaving front floor sunlit!
    _ = stage.add(box(Float32(5.2), Float32(0.25), Float32(2.2)), mat_clay(Vec3(0.25, 0.25, 0.25)), pos=Vec3(0.0, 2.25, 0.7))

    stage.set_camera(Vec3(0.0, 1.0, -3.2), Vec3(0.0, 1.0, 1.5))

    # 1-bounce: shadowed white wall receives zero direct sun and zero indirect GI
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=12,
            max_bounces=1,
            aperture_fstop=Float32(22.0),
            focus_distance_m=Float32(4.7),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_b1 = stage.capture_pixels()
    assert_true(cap_b1[0])
    var wall_b1 = _mean_rgb_region(cap_b1[1], 160, 48, 112, 34, 68)

    # 4-bounce (1 spp vs 16 spp): indirect bounce transfers red-orange floor radiance onto shadowed white wall
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=1,
            max_bounces=4,
            aperture_fstop=Float32(22.0),
            focus_distance_m=Float32(4.7),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_1spp = stage.capture_pixels()
    assert_true(cap_1spp[0])

    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=16,
            max_bounces=4,
            aperture_fstop=Float32(22.0),
            focus_distance_m=Float32(4.7),
            shutter_seconds=Float32(0.0),
        )
    )
    var frames_before = gpu.pt_frames_executed
    var samples_before = gpu.pt_total_samples
    var cap_b4 = stage.capture_pixels()
    assert_true(cap_b4[0])
    assert_equal(gpu.pt_frames_executed - frames_before, 16)
    assert_equal(gpu.pt_total_samples - samples_before, 16)

    var wall_b4 = _mean_rgb_region(cap_b4[1], 160, 48, 112, 34, 68)
    assert_true(
        wall_b4.x > wall_b1.x + Float32(12.0),
        "4-bounce indirect GI must illuminate shadowed white wall significantly above 1-bounce",
    )
    assert_true(
        wall_b4.x > wall_b4.z + Float32(6.0),
        "Indirect bounce from red floor must tint shadowed white wall warm red",
    )

    var noise_1spp = _region_horiz_contrast(cap_1spp[1], 160, 48, 112, 34, 68)
    var noise_16spp = _region_horiz_contrast(cap_b4[1], 160, 48, 112, 34, 68)
    assert_true(
        noise_16spp < noise_1spp * 0.85,
        "16 spp progressive accumulation must reduce GI noise vs 1 spp",
    )
    stage.app.shutdown()


def test_path_tracer_thin_lens_dof_gpu() raises:
    var stage = Stage3D("pt_dof", width=160, height=120, headless=True)
    var require_gpu = env_flag("FLINT_REQUIRE_GPU")
    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    var has_rt_gpu = stage.uses_vulkan() and Bool(ren_ptr) and ren_ptr.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query
    if require_gpu:
        assert_true(has_rt_gpu, "FLINT_REQUIRE_GPU=1 requires Vulkan + ray_query for path tracer DOF test")
    if not has_rt_gpu:
        stage.app.shutdown()
        return

    stage.mood("golden_hour")
    ref gpu = ren_ptr.value()[unsafe_offset=0].gpu_slot[0]
    gpu.enable_auto_exposure = False
    gpu.exposure = Float32(1.0)
    _ = stage.set_clouds(Float32(0.0))

    # In-focus foreground marker at distance 1.0m from camera (left of center so right half sees distant bars)
    _ = stage.add(box(Float32(0.32), Float32(0.32), Float32(0.32)), mat_clay(Vec3(0.2, 0.75, 0.3)), pos=Vec3(-0.35, 1.0, -3.0))
    # High-contrast alternating white/black vertical stripes at z = 8.0m (12m from camera -> strongly out of focus at 1.0m focus)
    for bi in range(14):
        var bx = Float32(-1.6) + Float32(bi) * Float32(0.26)
        var col = Vec3(0.95, 0.95, 0.95) if (bi & 1) == 0 else Vec3(0.02, 0.02, 0.02)
        _ = stage.add(box(Float32(0.13), Float32(6.0), Float32(0.2)), mat_clay(col), pos=Vec3(bx, 1.0, 8.0))

    stage.set_camera(Vec3(0.0, 1.0, -4.0), Vec3(0.0, 1.0, 0.0))

    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=16,
            max_bounces=2,
            aperture_fstop=Float32(22.0),
            focus_distance_m=Float32(1.0),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_sharp = stage.capture_pixels()
    assert_true(cap_sharp[0])

    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=16,
            max_bounces=2,
            aperture_fstop=Float32(1.0),
            focus_distance_m=Float32(1.0),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_blur = stage.capture_pixels()
    assert_true(cap_blur[0])

    var sharp_edge = _region_horiz_contrast(cap_sharp[1], 160, 86, 148, 25, 95)
    var blur_edge = _region_horiz_contrast(cap_blur[1], 160, 86, 148, 25, 95)
    var bg_diff = _pixel_diff_count(cap_sharp[1], cap_blur[1], 160, 86, 148, 25, 95, thresh=10)
    assert_true(sharp_edge > blur_edge * 1.35, "f/1.0 thin-lens aperture must noticeably soften out-of-focus edges vs f/22.0")
    assert_true(bg_diff > 180, "f/1.0 vs f/22.0 must differ strongly on out-of-focus background stripes")
    stage.app.shutdown()


def _shutter_motion_cb(mut stage: Stage3D, dt: Float32):
    var h = Int(stage.state_get_i64("mover", -1))
    if h >= 0:
        var t_val = stage.time_sec
        stage.set_pos(h, Vec3(-0.9 + t_val * Float32(36.0), 0.7, 0.0))


def test_path_tracer_shutter_motion_blur_gpu() raises:
    var stage = Stage3D("pt_shutter", width=160, height=120, headless=True)
    var require_gpu = env_flag("FLINT_REQUIRE_GPU")
    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    var has_rt_gpu = stage.uses_vulkan() and Bool(ren_ptr) and ren_ptr.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query
    if require_gpu:
        assert_true(has_rt_gpu, "FLINT_REQUIRE_GPU=1 requires Vulkan + ray_query for path tracer shutter test")
    if not has_rt_gpu:
        stage.app.shutdown()
        return

    stage.mood("void_gallery")
    ref gpu = ren_ptr.value()[unsafe_offset=0].gpu_slot[0]
    gpu.enable_auto_exposure = False
    gpu.exposure = Float32(1.0)
    gpu.sun_dir = Vec3(0.0, 0.7, -0.7).normalized()
    gpu.sun_radiance = Vec3(6.0, 6.0, 6.0)
    _ = stage.set_clouds(Float32(0.0))

    _ = stage.add(box(Float32(12.0), Float32(12.0), Float32(0.3)), mat_clay(Vec3(0.02, 0.02, 0.02)), pos=Vec3(0.0, 1.0, 3.0))
    var mover = stage.add(box(Float32(0.45), Float32(0.9), Float32(0.45)), mat_clay(Vec3(0.95, 0.85, 0.25)), pos=Vec3(-0.9, 0.7, 0.0))
    stage.state_set_i64("mover", Int64(mover))
    stage.on_frame(_shutter_motion_cb)
    stage.set_camera(Vec3(0.0, 0.9, -4.0), Vec3(0.0, 0.7, 0.0))

    # Crisp frozen capture at shutter_seconds = 0.0
    stage.time_sec = Float32(0.0)
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=12,
            max_bounces=2,
            aperture_fstop=Float32(22.0),
            focus_distance_m=Float32(4.0),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_frozen = stage.capture_pixels(dt=Float32(0.0))
    assert_true(cap_frozen[0])

    # Reset simulation start time & capture with 0.05s shutter (sweeps ~1.8m horizontally across 12 subframes)
    stage.time_sec = Float32(0.0)
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=12,
            max_bounces=2,
            aperture_fstop=Float32(22.0),
            focus_distance_m=Float32(4.0),
            shutter_seconds=Float32(0.05),
        )
    )
    var cap_shutter = stage.capture_pixels(dt=Float32(0.0))
    assert_true(cap_shutter[0])

    var trail_frozen = _mean_rgb_region(cap_frozen[1], 160, 72, 128, 42, 82)
    var trail_shutter = _mean_rgb_region(cap_shutter[1], 160, 72, 128, 42, 82)
    var diff_cnt = _pixel_diff_count(cap_frozen[1], cap_shutter[1], 160, 32, 132, 40, 84, thresh=8)
    assert_true(
        trail_shutter.x > trail_frozen.x + Float32(8.0),
        "Shutter accumulation must smear moving box radiance into horizontal motion trail",
    )
    assert_true(diff_cnt > 120, "Shutter motion blur must differ markedly from frozen 0s capture")
    stage.app.shutdown()


def test_path_tracer_hdri_clouds_mood_and_reset_gpu() raises:
    var pid = String(external_call["getpid", Int32]())
    var hdr_path = "/tmp/m3_r2_pt_hdri_" + pid + ".hdr"
    var hdr_img = _make_directional_hdri(64, 32, lobe_rgb=Vec3(25.0, 12.0, 2.5))
    var hdr_b = encode_radiance_hdr(hdr_img.pixels, hdr_img.width, hdr_img.height)
    assert_true(write_bytes(hdr_path, hdr_b))

    var stage = Stage3D("pt_env_reset", width=160, height=120, headless=True)
    var require_gpu = env_flag("FLINT_REQUIRE_GPU")
    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    var has_rt_gpu = stage.uses_vulkan() and Bool(ren_ptr) and ren_ptr.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query
    if require_gpu:
        assert_true(has_rt_gpu, "FLINT_REQUIRE_GPU=1 requires Vulkan + ray_query for PT HDRI/clouds/mood test")
    if not has_rt_gpu:
        stage.app.shutdown()
        _ = remove_file(hdr_path)
        return

    _ = stage.add(sphere(Float32(0.7)), mat_pbr(Vec3(0.85, 0.85, 0.88), Float32(0.25), Float32(0.85)), pos=Vec3(0.0, 0.8, 0.0))
    stage.set_camera(Vec3(0.0, 0.8, -3.5), Vec3(0.0, 1.3, 0.0))
    ref gpu = ren_ptr.value()[unsafe_offset=0].gpu_slot[0]
    gpu.enable_auto_exposure = False

    assert_true(stage.set_hdri(hdr_path, rotation_deg=0.0, intensity=1.0, show_background=True))
    assert_true(stage.set_clouds(Float32(0.0)))
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=4,
            max_bounces=3,
            aperture_fstop=Float32(8.0),
            focus_distance_m=Float32(3.5),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_no_clouds = stage.capture_pixels()
    assert_true(cap_no_clouds[0])

    assert_true(stage.set_clouds(Float32(0.80), Vec3(0.0, 0.0, 0.0), Float32(1.6)))
    var cap_with_clouds = stage.capture_pixels()
    assert_true(cap_with_clouds[0])
    var sky_diff = _pixel_diff_count(cap_no_clouds[1], cap_with_clouds[1], 160, 0, 160, 0, 56, thresh=5)
    assert_true(sky_diff > 60, "3D clouds must render over HDRI skydome in path tracer miss rays")

    stage.mood("neon_rain")
    assert_true(gpu.enable_path_tracer, "mood() transition must preserve active path tracer state")
    var cap_mood = stage.capture_pixels()
    assert_true(cap_mood[0])
    assert_true(_mean_luma(cap_mood[1], 160, 0, 120) > 2.0, "Path tracer under mood('neon_rain') must render non-blank")

    # Turning off path tracer cleanly restores normal VisBuffer/TSR path
    assert_true(stage.set_path_tracer(False))
    assert_false(gpu.enable_path_tracer)
    var cap_raster = stage.capture_pixels()
    assert_true(cap_raster[0])
    assert_true(_mean_luma(cap_raster[1], 160, 0, 120) > 2.0)

    stage.app.shutdown()
    _ = remove_file(hdr_path)


def _append_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _append_u64_le(mut out: List[UInt8], v: UInt64):
    for b in range(8):
        out.append(UInt8((v >> UInt64(b * 8)) & UInt64(0xFF)))


def _append_cstr(mut out: List[UInt8], s: String):
    for b in s.as_bytes():
        out.append(b)
    out.append(UInt8(0))


def _build_synth_exr_1x1(
    ch_names: List[String], ptype: Int, xs: Int, ys: Int, ch_vals_u16: List[UInt16]
) -> List[UInt8]:
    var out = List[UInt8]()
    _append_u32_le(out, UInt32(EXR_MAGIC))
    _append_u32_le(out, UInt32(2))

    # channels attribute
    _append_cstr(out, "channels")
    _append_cstr(out, "chlist")
    var ch_buf = List[UInt8]()
    for i in range(len(ch_names)):
        _append_cstr(ch_buf, ch_names[i])
        _append_u32_le(ch_buf, UInt32(ptype))
        ch_buf.append(0); ch_buf.append(0); ch_buf.append(0); ch_buf.append(0)
        _append_u32_le(ch_buf, UInt32(xs))
        _append_u32_le(ch_buf, UInt32(ys))
    ch_buf.append(0)
    _append_u32_le(out, UInt32(len(ch_buf)))
    for b in ch_buf:
        out.append(b)

    # compression
    _append_cstr(out, "compression"); _append_cstr(out, "compression")
    _append_u32_le(out, UInt32(1)); out.append(UInt8(EXR_NO_COMPRESSION))

    # dataWindow (0,0)-(0,0)
    _append_cstr(out, "dataWindow"); _append_cstr(out, "box2i")
    _append_u32_le(out, UInt32(16))
    _append_u32_le(out, 0); _append_u32_le(out, 0); _append_u32_le(out, 0); _append_u32_le(out, 0)

    # displayWindow
    _append_cstr(out, "displayWindow"); _append_cstr(out, "box2i")
    _append_u32_le(out, UInt32(16))
    _append_u32_le(out, 0); _append_u32_le(out, 0); _append_u32_le(out, 0); _append_u32_le(out, 0)

    # lineOrder
    _append_cstr(out, "lineOrder"); _append_cstr(out, "lineOrder")
    _append_u32_le(out, UInt32(1)); out.append(UInt8(0))
    out.append(0)  # end of header

    var off_pos = len(out)
    _append_u64_le(out, UInt64(0))
    var chunk_off = len(out)
    for b in range(8):
        out[off_pos + b] = UInt8((UInt64(chunk_off) >> UInt64(b * 8)) & UInt64(0xFF))

    var bytes_per_sample = 2 if ptype == EXR_PIXEL_HALF else 4
    var packed_sz = len(ch_names) * bytes_per_sample
    _append_u32_le(out, 0)  # y=0
    _append_u32_le(out, UInt32(packed_sz))
    for i in range(len(ch_names)):
        var v = ch_vals_u16[i] if i < len(ch_vals_u16) else UInt16(0)
        if bytes_per_sample == 2:
            out.append(UInt8(v & UInt16(0xFF)))
            out.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))
        else:
            _append_u32_le(out, UInt32(v))
    return out^


def test_hdr_exposure_orientation_and_malformed_dims() raises:
    # 1. EXPOSURE=4.0 scales radiance by 1/4 vs EXPOSURE=1.0
    var hdr_base = List[UInt8]()
    for b in String("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n").as_bytes():
        hdr_base.append(b)
    hdr_base.append(128); hdr_base.append(64); hdr_base.append(32); hdr_base.append(128)
    var d1 = decode_radiance_hdr(hdr_base)
    assert_true(d1.valid)

    var hdr_exp4 = List[UInt8]()
    for b in String("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=4.0\n\n-Y 1 +X 1\n").as_bytes():
        hdr_exp4.append(b)
    hdr_exp4.append(128); hdr_exp4.append(64); hdr_exp4.append(32); hdr_exp4.append(128)
    var d4 = decode_radiance_hdr(hdr_exp4)
    assert_true(d4.valid)
    assert_true(abs(d4.pixels[0].x * Float32(4.0) - d1.pixels[0].x) < Float32(1.0e-5))

    # 2. Malformed dimensions (-2, 2foo) must return valid=False
    var hdr_neg = List[UInt8]()
    for b in String("#?RADIANCE\n\n-Y -2 +X 2\n").as_bytes():
        hdr_neg.append(b)
    for _ in range(16):
        hdr_neg.append(128)
    assert_false(decode_radiance_hdr(hdr_neg).valid)

    var hdr_alnum = List[UInt8]()
    for b in String("#?RADIANCE\n\n-Y 2foo +X 2bar\n").as_bytes():
        hdr_alnum.append(b)
    for _ in range(16):
        hdr_alnum.append(128)
    assert_false(decode_radiance_hdr(hdr_alnum).valid)

    # 3. +Y 2 +X 1 flips bottom-up scanlines to match -Y 2 +X 1
    var hdr_plus_y = List[UInt8]()
    for b in String("#?RADIANCE\n\n+Y 2 +X 1\n").as_bytes():
        hdr_plus_y.append(b)
    # scanline 0 (bottom in +Y) = green, scanline 1 (top in +Y) = red
    hdr_plus_y.append(0); hdr_plus_y.append(200); hdr_plus_y.append(0); hdr_plus_y.append(128)
    hdr_plus_y.append(200); hdr_plus_y.append(0); hdr_plus_y.append(0); hdr_plus_y.append(128)
    var dp = decode_radiance_hdr(hdr_plus_y)
    assert_true(dp.valid)
    assert_true(dp.pixels[0].x > dp.pixels[0].y, "+Y row 0 (top) must be red")
    assert_true(dp.pixels[1].y > dp.pixels[1].x, "+Y row 1 (bottom) must be green")


def test_exr_layer_prefix_uint_and_subsampling() raises:
    var one_f16 = UInt16(f32_to_uf16_bits(Float32(1.0)))
    var half_f16 = UInt16(f32_to_uf16_bits(Float32(0.5)))

    # 1. Layer-prefixed beauty.B/G/R
    var ch_beauty = List[String]()
    ch_beauty.append("beauty.B"); ch_beauty.append("beauty.G"); ch_beauty.append("beauty.R")
    var vals_beauty = List[UInt16]()
    vals_beauty.append(half_f16); vals_beauty.append(half_f16); vals_beauty.append(one_f16)
    var exr_b = _build_synth_exr_1x1(ch_beauty, EXR_PIXEL_HALF, 1, 1, vals_beauty)
    var dec_b = decode_exr_fp16(exr_b)
    assert_true(dec_b.valid)
    assert_true(dec_b.pixels[0].x > Float32(0.9) and dec_b.pixels[0].y > Float32(0.4))

    # 2. EXR_PIXEL_UINT rejected cleanly (valid=False)
    var ch_rgb = List[String]()
    ch_rgb.append("B"); ch_rgb.append("G"); ch_rgb.append("R")
    var exr_u = _build_synth_exr_1x1(ch_rgb, EXR_PIXEL_UINT, 1, 1, vals_beauty)
    assert_false(decode_exr_fp16(exr_u).valid)

    # 3. Subsampled xs=2, ys=2 rejected cleanly (valid=False)
    var exr_sub = _build_synth_exr_1x1(ch_rgb, EXR_PIXEL_HALF, 2, 2, vals_beauty)
    assert_false(decode_exr_fp16(exr_sub).valid)


def test_pt_accum_reset_beyond_256_instances_and_128_materials() raises:
    var stage = Stage3D("pt_260_hash", width=96, height=64, headless=True)
    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(ren_ptr))
    if not (ren_ptr.value()[unsafe_offset=0].uses_vulkan() and ren_ptr.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query):
        stage.app.shutdown()
        return

    var unit_box = box(Float32(0.25), Float32(0.25), Float32(0.25))
    var mat = mat_clay(Vec3(0.7, 0.5, 0.4))
    var h258 = -1
    for i in range(260):
        var h = stage.add(unit_box, mat, pos=Vec3(Float32(i % 20) * Float32(0.5) - Float32(5.0), Float32(i // 20) * Float32(0.4), Float32(0.0)))
        if i == 258:
            h258 = h
    assert_true(h258 >= 0)
    stage.set_camera(Vec3(0.0, 2.5, -10.0), Vec3(0.0, 2.5, 0.0))
    assert_true(stage.set_path_tracer(True, samples_per_pixel=8, max_bounces=2, aperture_fstop=Float32(0.0)))

    ref gpu = ren_ptr.value()[unsafe_offset=0].gpu_slot[0]
    assert_true(gpu.pt_aperture_fstop >= Float32(64.0))

    assert_true(stage.step(Float32(0.0)))
    assert_equal(gpu.pt_sample_index, 1)
    assert_true(stage.step(Float32(0.0)))
    assert_equal(gpu.pt_sample_index, 2)
    var hash_before = gpu.pt_accum_state_hash

    stage.set_pos(h258, Vec3(Float32(1.0), Float32(8.0), Float32(2.0)))
    assert_true(stage.step(Float32(0.0)))
    assert_equal(gpu.pt_sample_index, 1)
    assert_true(gpu.pt_accum_state_hash != hash_before)
    stage.app.shutdown()


def test_pt_fstop_pinhole_and_invalid_bounds() raises:
    var stage = Stage3D("pt_bounds", width=64, height=48, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_false(stage.set_path_tracer(True, samples_per_pixel=0))
    assert_false(stage.set_path_tracer(True, max_bounces=0))
    assert_false(stage.set_path_tracer(True, aperture_fstop=Float32(-1.0)))
    assert_false(stage.set_path_tracer(True, focus_distance_m=Float32(0.0)))
    assert_false(stage.set_path_tracer(True, shutter_seconds=Float32(-0.1)))
    assert_true(stage.set_path_tracer(True, samples_per_pixel=4, max_bounces=2, aperture_fstop=Float32(0.0)))
    ref ren = stage.app.resources.get_ptr[ScalableRenderer]().value()[]
    assert_true(ren.pt_aperture_fstop >= Float32(64.0))
    stage.app.shutdown()


def main() raises:
    test_hdr_and_exr_decode_and_fp16_sanitization()
    test_rotated_ibl_baking_and_sky_shader_spirv()
    test_stage3d_set_hdri_cpu_and_gpu()
    test_stage3d_set_clouds_cpu_api_and_interactions()
    test_stage3d_clouds_water_and_glass_reflections_gpu()
    test_path_tracer_shader_and_api_validation()
    test_path_tracer_multi_bounce_gi_and_convergence()
    test_path_tracer_thin_lens_dof_gpu()
    test_path_tracer_shutter_motion_blur_gpu()
    test_path_tracer_hdri_clouds_mood_and_reset_gpu()
    test_hdr_exposure_orientation_and_malformed_dims()
    test_exr_layer_prefix_uint_and_subsampling()
    test_pt_accum_reset_beyond_256_instances_and_128_materials()
    test_pt_fstop_pinhole_and_invalid_bounds()
    print("[PASS] test_flint_v5_r2_hdri_clouds_pt")
