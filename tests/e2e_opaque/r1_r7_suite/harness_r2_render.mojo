"""Opaque-box E2E harness for R2 (HDRI .hdr/.exr + GGX IBL, 3D Volumetric Clouds, Offline Path Tracer)."""
from std.collections import List
from std.math import abs, isfinite, max, min
from std.sys import argv
from std.testing import assert_false, assert_true

from flint.assets.image import write_png
from flint.core.math import Vec3
from flint.platform.os import write_file_durable
from flint.procedural.shapes import box, sphere
from flint.render.image_diff import compare_pixels
from flint.sketch import Stage3D, StageMaterial


def _pixel_stats(pixels: List[UInt32], w: Int, h: Int) -> Tuple[Float64, Float64, Float64]:
    """Returns (nonblack_frac, mean_luma, sky_top_nonblack_frac)."""
    var n = w * h
    if n <= 0 or len(pixels) < n:
        return (0.0, 0.0, 0.0)
    var nonblack = 0
    var sky_nonblack = 0
    var sky_n = max(1, (h // 2) * w)
    var sum_luma = 0.0
    for i in range(n):
        var p = pixels[i]
        var r = Int((p >> 16) & 255)
        var g = Int((p >> 8) & 255)
        var b = Int(p & 255)
        var lum = 0.2126 * Float64(r) + 0.7152 * Float64(g) + 0.0722 * Float64(b)
        sum_luma += lum
        if r > 3 or g > 3 or b > 3:
            nonblack += 1
            if i < sky_n:
                sky_nonblack += 1
    return (
        Float64(nonblack) / Float64(n),
        sum_luma / Float64(n),
        Float64(sky_nonblack) / Float64(sky_n),
    )


def _sky_band_nonblack_frac(pixels: List[UInt32], w: Int, rows: Int) -> Float64:
    if w <= 0 or rows <= 0:
        return 0.0
    var n = w * rows
    if n <= 0 or len(pixels) < n:
        return 0.0
    var nb = 0
    for i in range(n):
        var p = pixels[i]
        var r = Int((p >> 16) & 255)
        var g = Int((p >> 8) & 255)
        var b = Int(p & 255)
        if r > 3 or g > 3 or b > 3:
            nb += 1
    return Float64(nb) / Float64(n)


def _region_mean_abs_diff(
    a: List[UInt32], b: List[UInt32], w: Int, y0: Int, y1: Int
) -> Float64:
    var start = max(0, y0) * w
    var end = min(len(a), min(len(b), y1 * w))
    if end <= start:
        return 0.0
    var total = 0
    for i in range(start, end):
        var pa = a[i]
        var pb = b[i]
        total += abs(Int((pa >> 16) & 255) - Int((pb >> 16) & 255))
        total += abs(Int((pa >> 8) & 255) - Int((pb >> 8) & 255))
        total += abs(Int(pa & 255) - Int(pb & 255))
    return Float64(total) / Float64((end - start) * 3)


def _build_r2_scene(mut stage: Stage3D):
    var chrome = StageMaterial.pbr(Vec3(0.92, 0.93, 0.95), roughness=0.08, metallic=1.0)
    var matte = StageMaterial.pbr(Vec3(0.46, 0.43, 0.40), roughness=0.72, metallic=0.0)
    var glass = StageMaterial.glass(Vec3(0.85, 0.95, 1.0), roughness=0.04, ior=1.5, opacity=0.14)
    _ = stage.add(box(4.0, 0.35, 4.0, bevel=0.04), matte, pos=Vec3(0.0, -0.35, 0.0), name="floor")
    _ = stage.add(sphere(0.68, segs=28), chrome, pos=Vec3(-0.9, 0.85, 0.0), name="chrome_orb")
    _ = stage.add(sphere(0.68, segs=28), glass, pos=Vec3(0.9, 0.85, 0.4), name="glass_orb")
    stage.set_camera(Vec3(0.0, 1.25, 4.4), Vec3(0.0, 0.75, 0.0), fov_deg=52.0)


def _move_orb_on_frame(mut stage: Stage3D, dt: Float32):
    var h = stage.find("moving_orb")
    if h >= 0:
        var p = stage.position(h)
        stage.set_pos(h, Vec3(p.x + Float32(18.0) * dt, p.y, p.z))


def test_t1_hdri_native(hdr_path: String, out_png: String) raises:
    var stage = Stage3D("r2_t1_hdri", width=160, height=120, mood="overcast_studio", headless=True)
    _build_r2_scene(stage)
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(0.0), intensity=Float32(1.25), show_background=True))
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    var stats = _pixel_stats(cap[1], cap[2], cap[3])
    assert_true(stats[0] > 0.25)
    assert_true(stats[1] > 3.0)
    assert_true(stats[2] > 0.25)
    if out_png.byte_length() > 0:
        assert_true(stage.capture_shot(out_png))
    print("[r2] t1_hdri ok nonblack=", stats[0], "luma=", stats[1], "sky=", stats[2])


def test_t1_exr_native(exr_path: String, out_png: String) raises:
    var stage = Stage3D("r2_t1_exr", width=160, height=120, mood="overcast_studio", headless=True)
    _build_r2_scene(stage)
    assert_true(stage.set_hdri(exr_path, rotation_deg=Float32(0.0), intensity=Float32(1.4), show_background=True))
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    var stats = _pixel_stats(cap[1], cap[2], cap[3])
    assert_true(stats[0] > 0.20)
    assert_true(stats[1] > 2.5)
    assert_true(stats[2] > 0.20)
    if out_png.byte_length() > 0:
        assert_true(stage.capture_shot(out_png))
    print("[r2] t1_exr ok nonblack=", stats[0], "luma=", stats[1])


def test_t1_hdri_rotation_intensity(hdr_path: String, out_a: String, out_b: String) raises:
    var stage_a = Stage3D("r2_t1_rot_a", width=160, height=120, mood="overcast_studio", headless=True)
    _build_r2_scene(stage_a)
    assert_true(stage_a.set_hdri(hdr_path, rotation_deg=Float32(0.0), intensity=Float32(1.0), show_background=True))
    var cap_a = stage_a.capture_pixels()
    assert_true(cap_a[0])

    var stage_b = Stage3D("r2_t1_rot_b", width=160, height=120, mood="overcast_studio", headless=True)
    _build_r2_scene(stage_b)
    assert_true(stage_b.set_hdri(hdr_path, rotation_deg=Float32(180.0), intensity=Float32(3.0), show_background=True))
    var cap_b = stage_b.capture_pixels()
    assert_true(cap_b[0])

    var diff = compare_pixels(cap_b[1], cap_a[1], cap_a[2], cap_a[3], tolerance=2)
    assert_true(diff.same_size)
    assert_true(diff.mean_abs > 1.5)
    assert_true(diff.flip_mean > 0.02)

    if out_a.byte_length() > 0:
        var px_a = cap_a[1].copy()
        assert_true(write_png(out_a, px_a, cap_a[2], cap_a[3]))
    if out_b.byte_length() > 0:
        var px_b = cap_b[1].copy()
        assert_true(write_png(out_b, px_b, cap_b[2], cap_b[3]))
    print("[r2] t1_hdri_rot_int ok mean_abs=", diff.mean_abs, "flip=", diff.flip_mean)


def test_t1_clouds_water_glass(hdr_path: String, out_off: String, out_on: String) raises:
    var stage = Stage3D("r2_t1_clouds", width=160, height=120, mood="golden_hour", headless=True)
    var glass = StageMaterial.glass(Vec3(0.90, 0.96, 1.0), roughness=0.02, ior=1.5, opacity=0.10)
    _ = stage.add(box(2.2, 1.4, 0.16, bevel=0.02), glass, pos=Vec3(0.0, 0.9, -0.5), name="glass_panel")
    stage.water_plane(y=Float32(0.0), wave_scale=Float32(0.25), foam=Float32(0.1))
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(25.0), intensity=Float32(1.0), show_background=True))
    stage.set_camera(Vec3(0.0, 1.1, 4.8), Vec3(0.0, 1.35, -6.0), fov_deg=56.0)

    assert_true(stage.set_clouds(Float32(0.0), Vec3(0.0, 0.0, 0.0), Float32(1.8)))
    var cap_off = stage.capture_pixels()
    assert_true(cap_off[0])

    assert_true(stage.set_clouds(Float32(0.68), Vec3(14.0, 0.0, 5.0), Float32(1.8)))
    var cap_on = stage.capture_pixels()
    assert_true(cap_on[0])

    var diff = compare_pixels(cap_on[1], cap_off[1], cap_off[2], cap_off[3], tolerance=1)
    assert_true(diff.same_size)
    var sky_delta = _region_mean_abs_diff(cap_on[1], cap_off[1], cap_off[2], 0, cap_off[3] // 2)
    var refl_delta = _region_mean_abs_diff(cap_on[1], cap_off[1], cap_off[2], cap_off[3] // 2, cap_off[3])
    assert_true(stage.uses_vulkan())
    assert_true(sky_delta > 0.35)
    assert_true(refl_delta > 0.15)
    assert_true(diff.flip_mean > 0.005)

    if out_off.byte_length() > 0:
        var px_off = cap_off[1].copy()
        assert_true(write_png(out_off, px_off, cap_off[2], cap_off[3]))
    if out_on.byte_length() > 0:
        var px_on = cap_on[1].copy()
        assert_true(write_png(out_on, px_on, cap_on[2], cap_on[3]))
    print("[r2] t1_clouds_water_glass ok sky_delta=", sky_delta, "refl_delta=", refl_delta, "flip=", diff.flip_mean)


def _setup_pt_scene(mut stage: Stage3D, hdr_path: String) raises:
    var near_mat = StageMaterial.pbr(Vec3(0.88, 0.25, 0.20), roughness=0.30, metallic=0.05)
    var mid_mat = StageMaterial.pbr(Vec3(0.85, 0.85, 0.88), roughness=0.12, metallic=0.92)
    var far_mat = StageMaterial.pbr(Vec3(0.20, 0.52, 0.90), roughness=0.35, metallic=0.10)
    var floor_mat = StageMaterial.pbr(Vec3(0.45, 0.44, 0.42), roughness=0.72, metallic=0.0)
    _ = stage.add(box(12.0, 0.3, 16.0), floor_mat, pos=Vec3(0.0, -0.3, -2.0), name="pt_floor")
    _ = stage.add(sphere(0.45, segs=24), near_mat, pos=Vec3(-0.7, 0.65, 2.2), name="near_orb")
    _ = stage.add(sphere(0.65, segs=28), mid_mat, pos=Vec3(0.0, 0.80, 0.0), name="moving_orb")
    _ = stage.add(sphere(0.90, segs=28), far_mat, pos=Vec3(1.1, 1.05, -5.5), name="far_orb")
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(0.0), intensity=Float32(1.2), show_background=True))
    stage.set_camera(Vec3(0.0, 1.15, 4.6), Vec3(0.0, 0.75, -1.0), fov_deg=50.0)


def test_t1_pathtrace_dof_shutter(
    hdr_path: String,
    out_raster: String,
    out_pt: String,
    out_dof_wide: String,
    out_dof_narrow: String,
    out_shutter: String,
    out_shutter_zero: String = "",
) raises:
    var stage = Stage3D("r2_t1_pt", width=128, height=96, mood="golden_hour", headless=True)
    _setup_pt_scene(stage, hdr_path)

    assert_true(stage.set_path_tracer(False))
    var cap_raster = stage.capture_pixels()
    assert_true(cap_raster[0])

    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=16,
            max_bounces=4,
            aperture_fstop=Float32(5.6),
            focus_distance_m=Float32(4.6),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_pt = stage.capture_pixels()
    assert_true(cap_pt[0])
    var diff_pt_raster = compare_pixels(cap_pt[1], cap_raster[1], cap_raster[2], cap_raster[3], tolerance=2)
    assert_true(stage.uses_vulkan())
    assert_true(diff_pt_raster.mean_abs > 0.5)

    # Physical DOF: wide f/1.4 vs stopped-down f/16 focused at near_orb (~2.4m)
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=12,
            max_bounces=3,
            aperture_fstop=Float32(1.4),
            focus_distance_m=Float32(2.4),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_dof_wide = stage.capture_pixels()
    assert_true(cap_dof_wide[0])

    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=12,
            max_bounces=3,
            aperture_fstop=Float32(16.0),
            focus_distance_m=Float32(2.4),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_dof_narrow = stage.capture_pixels()
    assert_true(cap_dof_narrow[0])
    var diff_dof = compare_pixels(cap_dof_wide[1], cap_dof_narrow[1], cap_dof_wide[2], cap_dof_wide[3], tolerance=2)
    assert_true(stage.uses_vulkan())
    assert_true(diff_dof.mean_abs > 0.3)

    # Shutter accumulation: isolate shutter_seconds (0.0 vs 0.05) with identical motion & aperture
    var stage_s0 = Stage3D("r2_t1_pt_shutter_0", width=128, height=96, mood="golden_hour", headless=True)
    _setup_pt_scene(stage_s0, hdr_path)
    stage_s0.on_frame(_move_orb_on_frame)
    assert_true(stage_s0.step(Float32(1.0 / 30.0)))
    assert_true(stage_s0.uses_vulkan())
    assert_true(
        stage_s0.set_path_tracer(
            True,
            samples_per_pixel=12,
            max_bounces=3,
            aperture_fstop=Float32(8.0),
            focus_distance_m=Float32(4.6),
            shutter_seconds=Float32(0.0),
        )
    )
    var cap_shutter_zero = stage_s0.capture_pixels(dt=Float32(1.0 / 30.0))
    assert_true(cap_shutter_zero[0])

    var stage_s1 = Stage3D("r2_t1_pt_shutter_on", width=128, height=96, mood="golden_hour", headless=True)
    _setup_pt_scene(stage_s1, hdr_path)
    stage_s1.on_frame(_move_orb_on_frame)
    assert_true(stage_s1.step(Float32(1.0 / 30.0)))
    assert_true(stage_s1.uses_vulkan())
    assert_true(
        stage_s1.set_path_tracer(
            True,
            samples_per_pixel=12,
            max_bounces=3,
            aperture_fstop=Float32(8.0),
            focus_distance_m=Float32(4.6),
            shutter_seconds=Float32(0.05),
        )
    )
    var cap_shutter = stage_s1.capture_pixels(dt=Float32(1.0 / 30.0))
    assert_true(cap_shutter[0])

    var diff_shutter = compare_pixels(
        cap_shutter[1], cap_shutter_zero[1], cap_shutter[2], cap_shutter[3], tolerance=2
    )
    assert_true(diff_shutter.same_size)
    assert_true(diff_shutter.mean_abs > 0.3)

    if out_raster.byte_length() > 0:
        var p0 = cap_raster[1].copy()
        assert_true(write_png(out_raster, p0, cap_raster[2], cap_raster[3]))
    if out_pt.byte_length() > 0:
        var p1 = cap_pt[1].copy()
        assert_true(write_png(out_pt, p1, cap_pt[2], cap_pt[3]))
    if out_dof_wide.byte_length() > 0:
        var p2 = cap_dof_wide[1].copy()
        assert_true(write_png(out_dof_wide, p2, cap_dof_wide[2], cap_dof_wide[3]))
    if out_dof_narrow.byte_length() > 0:
        var p3 = cap_dof_narrow[1].copy()
        assert_true(write_png(out_dof_narrow, p3, cap_dof_narrow[2], cap_dof_narrow[3]))
    if out_shutter.byte_length() > 0:
        var p4 = cap_shutter[1].copy()
        assert_true(write_png(out_shutter, p4, cap_shutter[2], cap_shutter[3]))
    if out_shutter_zero.byte_length() > 0:
        var p5 = cap_shutter_zero[1].copy()
        assert_true(write_png(out_shutter_zero, p5, cap_shutter_zero[2], cap_shutter_zero[3]))
    print(
        "[r2] t1_pt ok pt_vs_raster=", diff_pt_raster.mean_abs,
        "dof_delta=", diff_dof.mean_abs,
        "shutter_delta=", diff_shutter.mean_abs,
    )


def test_t2_cloud_bounds(hdr_path: String) raises:
    var stage = Stage3D("r2_t2_clouds", width=128, height=96, mood="golden_hour", headless=True)
    _build_r2_scene(stage)
    assert_true(stage.set_hdri(hdr_path))
    assert_true(stage.set_clouds(Float32(0.0), Vec3(0.0, 0.0, 0.0), Float32(1.0)))
    var c0 = stage.capture_pixels()
    assert_true(c0[0])
    assert_true(stage.set_clouds(Float32(1.0), Vec3(240.0, 12.0, -180.0), Float32(3.5)))
    var c1 = stage.capture_pixels(dt=Float32(0.25))
    assert_true(c1[0])
    var s1 = _pixel_stats(c1[1], c1[2], c1[3])
    assert_true(isfinite(s1[0]) and isfinite(s1[1]) and s1[0] > 0.1)
    print("[r2] t2_cloud_bounds ok nonblack=", s1[0])


def test_t2_hdri_zero_and_wrap(hdr_path: String) raises:
    var stage = Stage3D("r2_t2_hdri_wrap", width=128, height=96, mood="void_gallery", headless=True)
    _build_r2_scene(stage)
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(0.0), intensity=Float32(1.0), show_background=True))
    var c0 = stage.capture_pixels()
    assert_true(c0[0])

    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(360.0), intensity=Float32(1.0), show_background=True))
    var c360 = stage.capture_pixels()
    assert_true(c360[0])
    var wrap_diff = compare_pixels(c360[1], c0[1], c0[2], c0[3], tolerance=4)
    assert_true(wrap_diff.same_size)
    assert_true(wrap_diff.flip_mean < 0.05)

    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(0.0), intensity=Float32(0.0), show_background=True))
    var czero = stage.capture_pixels()
    assert_true(czero[0])
    var s_zero = _pixel_stats(czero[1], czero[2], czero[3])
    var s_one = _pixel_stats(c0[1], c0[2], c0[3])
    var sky_band_one = _sky_band_nonblack_frac(c0[1], c0[2], c0[3] // 4)
    var sky_band_zero = _sky_band_nonblack_frac(czero[1], czero[2], czero[3] // 4)
    var zero_diff = compare_pixels(czero[1], c0[1], c0[2], c0[3], tolerance=2)
    assert_true(zero_diff.same_size)
    assert_true(zero_diff.mean_abs > 2.0)
    assert_true(s_zero[1] < s_one[1] * 0.75)
    assert_true(s_zero[2] < s_one[2] * 0.5)
    assert_true(sky_band_one > 0.90)
    assert_true(sky_band_zero < 0.01)
    print(
        "[r2] t2_hdri_zero_wrap ok wrap_flip=", wrap_diff.flip_mean,
        "sky_one=", sky_band_one,
        "sky_zero=", sky_band_zero,
    )


def test_t2_pt_boundary(hdr_path: String) raises:
    var stage = Stage3D("r2_t2_pt_bound", width=96, height=72, mood="golden_hour", headless=True)
    _build_r2_scene(stage)
    assert_true(stage.set_hdri(hdr_path))
    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=1,
            max_bounces=1,
            aperture_fstop=Float32(1.2),
            focus_distance_m=Float32(0.5),
            shutter_seconds=Float32(0.001),
        )
    )
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    var st = _pixel_stats(cap[1], cap[2], cap[3])
    assert_true(st[0] > 0.1)
    print("[r2] t2_pt_boundary ok nonblack=", st[0])


def test_t2_invalid_hdri(tmp_dir: String) raises:
    var stage = Stage3D("r2_t2_inv_hdri", width=96, height=72, mood="golden_hour", headless=True)
    _build_r2_scene(stage)
    assert_false(stage.set_hdri(tmp_dir + "/missing_sky_file.hdr"))

    var bad_hdr = tmp_dir + "/corrupt.hdr"
    var bad_hdr_bytes = List[UInt8]()
    for b in String("NOT_A_RADIANCE_HDR\n\x00\xff\xff").as_bytes():
        bad_hdr_bytes.append(b)
    assert_true(write_file_durable(bad_hdr, bad_hdr_bytes))
    assert_false(stage.set_hdri(bad_hdr))

    var bad_exr = tmp_dir + "/corrupt.exr"
    var bad_exr_bytes = List[UInt8]()
    for b in String("BADEXR\x01\x02").as_bytes():
        bad_exr_bytes.append(b)
    assert_true(write_file_durable(bad_exr, bad_exr_bytes))
    assert_false(stage.set_hdri(bad_exr))

    var cap = stage.capture_pixels()
    assert_true(cap[0])
    print("[r2] t2_invalid_hdri ok")


def test_t2_invalid_clouds_pt(hdr_path: String) raises:
    var stage = Stage3D("r2_t2_inv_ctrl", width=96, height=72, mood="golden_hour", headless=True)
    _build_r2_scene(stage)
    assert_true(stage.set_hdri(hdr_path))

    var nan_val = Float32(0.0) / Float32(0.0)
    _ = stage.set_clouds(Float32(-0.5))
    _ = stage.set_clouds(Float32(2.5))
    _ = stage.set_clouds(nan_val)

    _ = stage.set_path_tracer(
        True,
        samples_per_pixel=0,
        max_bounces=0,
        aperture_fstop=Float32(-1.0),
        focus_distance_m=Float32(-2.0),
        shutter_seconds=Float32(-0.1),
    )
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    var st = _pixel_stats(cap[1], cap[2], cap[3])
    assert_true(isfinite(st[0]) and isfinite(st[1]))
    assert_true(_sky_band_nonblack_frac(cap[1], -2, -2) == 0.0)
    print("[r2] t2_invalid_clouds_pt ok")


def main() raises:
    var args = argv()
    assert_true(len(args) >= 2)
    var cmd = String(args[1])
    if cmd == "t1_hdri":
        test_t1_hdri_native(String(args[2]), String(args[3]) if len(args) > 3 else String(""))
    elif cmd == "t1_exr":
        test_t1_exr_native(String(args[2]), String(args[3]) if len(args) > 3 else String(""))
    elif cmd == "t1_hdri_rot_int":
        test_t1_hdri_rotation_intensity(
            String(args[2]),
            String(args[3]) if len(args) > 3 else String(""),
            String(args[4]) if len(args) > 4 else String(""),
        )
    elif cmd == "t1_clouds_water_glass":
        test_t1_clouds_water_glass(
            String(args[2]),
            String(args[3]) if len(args) > 3 else String(""),
            String(args[4]) if len(args) > 4 else String(""),
        )
    elif cmd == "t1_pathtrace_dof_shutter":
        test_t1_pathtrace_dof_shutter(
            String(args[2]),
            String(args[3]) if len(args) > 3 else String(""),
            String(args[4]) if len(args) > 4 else String(""),
            String(args[5]) if len(args) > 5 else String(""),
            String(args[6]) if len(args) > 6 else String(""),
            String(args[7]) if len(args) > 7 else String(""),
            String(args[8]) if len(args) > 8 else String(""),
        )
    elif cmd == "t2_cloud_bounds":
        test_t2_cloud_bounds(String(args[2]))
    elif cmd == "t2_hdri_zero_wrap":
        test_t2_hdri_zero_and_wrap(String(args[2]))
    elif cmd == "t2_pt_boundary":
        test_t2_pt_boundary(String(args[2]))
    elif cmd == "t2_invalid_hdri":
        test_t2_invalid_hdri(String(args[2]))
    elif cmd == "t2_invalid_clouds_pt":
        test_t2_invalid_clouds_pt(String(args[2]))
    else:
        assert_true(False)
