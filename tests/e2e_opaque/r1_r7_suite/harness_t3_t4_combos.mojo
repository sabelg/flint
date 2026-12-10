"""Opaque-box E2E harness for Tier 3 (Cross-Feature Combinations) and Tier 4 (Real-World Workflows)."""
from std.collections import List
from std.math import isfinite, max
from std.sys import argv
from std.testing import assert_equal, assert_true

from flint.assets.city_gis import parse_b3dm_glb_payload
from flint.assets.image import write_png
from flint.assets.virtual_mesh_dag import build_virtual_mesh_dag
from flint.assets.virtual_mesh_pack import pack_flvm
from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath, evaluate_drone_spline
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.platform.os import read_bytes, write_file_durable
from flint.procedural.shapes import box, sphere
from flint.render.aaa_3dgs import parse_3dgs_splat
from flint.render.image_diff import compare_pixels
from flint.sketch import Stage3D, StageMaterial
from flint.studio import FlintStudioState
from flint.studio.hero_library import list_hero_library, search_hero_library
from flint.studio.mp4_muxer import write_mp4_video
from flint.studio.video_canvas import FrameCanvas
from flint.studio.video_render import VideoRenderConfig, render_programmatic_video


def _nonblack_frac(pixels: List[UInt32], w: Int, h: Int) -> Float64:
    var n = w * h
    if n <= 0 or len(pixels) < n:
        return 0.0
    var nb = 0
    for i in range(n):
        var p = pixels[i]
        if ((p >> 16) & 255) > 3 or ((p >> 8) & 255) > 3 or (p & 255) > 3:
            nb += 1
    return Float64(nb) / Float64(n)


def _pixels_to_frame_canvas(pixels: List[UInt32], w: Int, h: Int, step: Int = 8) -> FrameCanvas:
    var cv = FrameCanvas(w, h, 0xFF0F172A, 0xFF1E293B)
    var s = max(2, step)
    var y = 0
    while y < h:
        var x = 0
        while x < w:
            var idx = y * w + x
            if idx < len(pixels):
                var col = UInt32(0xFF000000) | (pixels[idx] & UInt32(0x00FFFFFF))
                cv.add_rounded_rect(Float32(x), Float32(y), Float32(s), Float32(s), Float32(0.0), col)
            x += s
        y += s
    return cv^


def _append_splat(mut w: BlobWriter, pos: Vec3, scale: Vec3, r: UInt8, g: UInt8, b: UInt8, a: UInt8):
    w.f32(pos.x)
    w.f32(pos.y)
    w.f32(pos.z)
    w.f32(scale.x)
    w.f32(scale.y)
    w.f32(scale.z)
    w.u8(r)
    w.u8(g)
    w.u8(b)
    w.u8(a)
    w.u8(255)
    w.u8(128)
    w.u8(128)
    w.u8(128)


# ===========================================================================
# Tier 3: Cross-Feature Combinations
# ===========================================================================

def run_t3_c1_b3dm_tileset(
    tileset_json_path: String, out_near: String = "", out_far: String = ""
) raises:
    var stage = Stage3D("t3_c1_b3dm_tileset", width=160, height=120, mood="golden_hour", headless=True)
    var tid = stage.add_3dtiles_tileset(tileset_json_path, sse_threshold_px=Float32(16.0), max_resident_tiles=8)
    assert_true(tid >= 0)

    stage.set_camera(Vec3(0.0, 120.0, 220.0), Vec3(0.0, 15.0, 0.0), fov_deg=55.0)
    assert_true(stage.step(Float32(0.016)))
    var c_near = stage.capture_pixels()
    assert_true(c_near[0])
    assert_true(_nonblack_frac(c_near[1], c_near[2], c_near[3]) > 0.1)

    stage.set_camera(Vec3(0.0, 800.0, 1600.0), Vec3(0.0, 15.0, 0.0), fov_deg=55.0)
    assert_true(stage.step(Float32(0.016)))
    var c_far = stage.capture_pixels()
    assert_true(c_far[0])
    assert_true(_nonblack_frac(c_far[1], c_far[2], c_far[3]) > 0.1)

    var diff = compare_pixels(c_near[1], c_far[1], c_near[2], c_near[3], tolerance=2)
    assert_true(diff.same_size)
    assert_true(diff.mean_abs > 0.25)

    if out_near.byte_length() > 0:
        var pn = c_near[1].copy()
        assert_true(write_png(out_near, pn, c_near[2], c_near[3]))
    if out_far.byte_length() > 0:
        var pf = c_far[1].copy()
        assert_true(write_png(out_far, pf, c_far[2], c_far[3]))
    print("[t3] c1_b3dm_tileset ok near_vs_far=", diff.mean_abs)


def run_t3_c2_b3dm_r2(b3dm_path: String, hdr_path: String, out_raster: String, out_pt: String) raises:
    var raw = read_bytes(b3dm_path)
    assert_true(len(raw) > 28)
    var parsed = parse_b3dm_glb_payload(raw, b3dm_path)
    assert_true(parsed[0])
    assert_true(len(parsed[1].meshes) > 0)

    var stage = Stage3D("t3_c2_b3dm_r2", width=160, height=120, mood="golden_hour", headless=True)
    var city_mat = StageMaterial.pbr(Vec3(0.72, 0.70, 0.66), roughness=0.55, metallic=0.10)
    for mi in range(len(parsed[1].meshes)):
        _ = stage.add(parsed[1].meshes[mi], city_mat, name="b3dm_mesh_" + String(mi))
    stage.water_plane(y=Float32(-1.0), wave_scale=Float32(0.4), foam=Float32(0.2))
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(15.0), intensity=Float32(1.2), show_background=True))
    assert_true(stage.set_clouds(Float32(0.60), Vec3(10.0, 0.0, 3.0), Float32(1.8)))
    stage.frame_all(padding=Float32(1.2))

    assert_true(stage.set_path_tracer(False))
    var cap_r = stage.capture_pixels()
    assert_true(cap_r[0])

    assert_true(stage.set_path_tracer(True, samples_per_pixel=8, max_bounces=3))
    var cap_pt = stage.capture_pixels()
    assert_true(cap_pt[0])

    var diff = compare_pixels(cap_pt[1], cap_r[1], cap_r[2], cap_r[3], tolerance=2)
    assert_true(stage.uses_vulkan())
    assert_true(diff.mean_abs > 0.25)

    if out_raster.byte_length() > 0:
        var pr = cap_r[1].copy()
        assert_true(write_png(out_raster, pr, cap_r[2], cap_r[3]))
    if out_pt.byte_length() > 0:
        var pp = cap_pt[1].copy()
        assert_true(write_png(out_pt, pp, cap_pt[2], cap_pt[3]))
    print("[t3] c2_b3dm_r2 ok pt_delta=", diff.mean_abs)


def run_t3_c3_stream_r2(tileset_json_path: String, flvm_path: String, hdr_path: String, out_png: String) raises:
    var mesh = sphere(14.0, segs=32)
    var dag = build_virtual_mesh_dag(mesh, max_cluster_tris=32, target_group_size=4, max_levels=3)
    var flvm_bytes = pack_flvm(dag)
    assert_true(len(flvm_bytes) > 0)
    assert_true(write_file_durable(flvm_path, flvm_bytes))

    var stage = Stage3D("t3_c3_stream_r2", width=160, height=120, mood="overcast_studio", headless=True)
    var tid = stage.add_3dtiles_tileset(tileset_json_path, sse_threshold_px=Float32(16.0), max_resident_tiles=12)
    var vid = stage.add_virtual_mesh(flvm_path, budget_bytes=16 * 1024 * 1024, error_threshold_px=Float32(2.0))
    assert_true(tid >= 0 and vid >= 0)
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(0.0), intensity=Float32(1.2), show_background=True))
    assert_true(stage.set_clouds(Float32(0.50), Vec3(8.0, 0.0, 2.0), Float32(1.6)))
    assert_true(stage.set_path_tracer(True, samples_per_pixel=8, max_bounces=3))
    stage.set_camera(Vec3(0.0, 60.0, 140.0), Vec3(0.0, 10.0, 0.0), fov_deg=55.0)
    assert_true(stage.step(Float32(0.016)))
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    assert_true(_nonblack_frac(cap[1], cap[2], cap[3]) > 0.1)
    if out_png.byte_length() > 0:
        assert_true(stage.capture_shot(out_png))
    print("[t3] c3_stream_r2 ok")


def run_t3_c5_hdri_stage_mp4(hdr_path: String, mp4_out: String) raises:
    var stage = Stage3D("t3_c5_hdri_mp4", width=160, height=120, mood="golden_hour", headless=True)
    var chrome = StageMaterial.pbr(Vec3(0.90, 0.85, 0.78), roughness=0.12, metallic=0.92)
    _ = stage.add(sphere(0.8, segs=24), chrome, pos=Vec3(0.0, 0.8, 0.0), name="hero_orb")
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(0.0), intensity=Float32(1.3), show_background=True))
    assert_true(stage.set_clouds(Float32(0.55), Vec3(10.0, 0.0, 2.0), Float32(1.8)))

    var frames = List[FrameCanvas]()
    for fi in range(12):
        var angle = Float32(fi) * Float32(0.25)
        stage.set_camera(
            Vec3(Float32(3.8) * (Float32(1.0) - Float32(0.04) * Float32(fi)), Float32(1.3) + Float32(0.05) * Float32(fi), Float32(3.5) + angle * Float32(0.2)),
            Vec3(0.0, 0.8, 0.0),
            fov_deg=52.0,
        )
        var cap = stage.capture_pixels(dt=Float32(1.0 / 24.0))
        assert_true(cap[0])
        assert_true(_nonblack_frac(cap[1], cap[2], cap[3]) > 0.15)
        frames.append(_pixels_to_frame_canvas(cap[1], cap[2], cap[3], step=8))

    var res = write_mp4_video(mp4_out, frames, 160, 120, fps=24, quality=80)
    assert_true(res[0])
    assert_true(res[1] > 1024)
    print("[t3] c5_hdri_stage_mp4 ok bytes=", res[1])


def run_t3_c6_hero_r2(hdr_path: String, out_png: String) raises:
    var all_hero = list_hero_library()
    assert_true(len(all_hero) >= 3)
    var props = search_hero_library("prop", "")
    var foliage = search_hero_library("foliage", "")
    var mats = search_hero_library("material", "")
    assert_true(len(props) >= 1 and len(foliage) >= 1 and len(mats) >= 1)

    var studio = FlintStudioState(headless=True)
    var c0 = studio.live_entity_count()
    assert_true(studio.instantiate_hero_asset(props[0].id) >= 0)
    var c1 = studio.live_entity_count()
    assert_true(c1 > c0)
    assert_true(studio.instantiate_hero_asset(foliage[0].id) >= 0)
    assert_true(studio.live_entity_count() > c1)
    var h_before_mat = studio.state_hash()
    assert_true(studio.instantiate_hero_asset(mats[0].id) >= 0)
    assert_true(studio.state_hash() != h_before_mat)

    var stage = Stage3D("t3_c6_hero_r2", width=160, height=120, mood="stylized_meadow", headless=True)
    _ = stage.add(box(6.0, 0.2, 6.0), StageMaterial.pbr(Vec3(0.32, 0.45, 0.28), roughness=0.8), pos=Vec3(0.0, -0.1, 0.0))
    _ = stage.add(sphere(0.65, segs=24), StageMaterial.pbr(Vec3(0.75, 0.55, 0.35), roughness=0.35), pos=Vec3(0.0, 0.8, 0.0))
    stage.water_plane(y=Float32(-0.3), wave_scale=Float32(0.45), foam=Float32(0.2))
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(10.0), intensity=Float32(1.2), show_background=True))
    assert_true(stage.set_clouds(Float32(0.50), Vec3(10.0, 0.0, 4.0), Float32(1.8)))
    stage.set_camera(Vec3(0.0, 1.4, 4.2), Vec3(0.0, 0.7, 0.0), fov_deg=52.0)
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    assert_true(_nonblack_frac(cap[1], cap[2], cap[3]) > 0.2)
    if out_png.byte_length() > 0:
        assert_true(stage.capture_shot(out_png))
    print("[t3] c6_hero_r2 ok studio_entities=", studio.live_entity_count())


def run_t3_c8_city_mp4(b3dm_path: String, mp4_out: String, y4m_out: String) raises:
    var parsed = parse_b3dm_glb_payload(read_bytes(b3dm_path), b3dm_path)
    assert_true(parsed[0])
    assert_true(len(parsed[1].meshes) > 0)

    var stage = Stage3D("t3_c8_city_mp4", width=160, height=120, mood="golden_hour", headless=True)
    var city_mat = StageMaterial.pbr(Vec3(0.68, 0.68, 0.72), roughness=0.6)
    for mi in range(len(parsed[1].meshes)):
        _ = stage.add(parsed[1].meshes[mi], city_mat)
    stage.frame_all(padding=Float32(1.25))

    var frames = List[FrameCanvas]()
    for _ in range(16):
        var cap = stage.capture_pixels(dt=Float32(1.0 / 24.0))
        assert_true(cap[0])
        frames.append(_pixels_to_frame_canvas(cap[1], cap[2], cap[3], step=8))

    var mp4_res = write_mp4_video(mp4_out, frames, 160, 120, fps=24, quality=80)
    assert_true(mp4_res[0])
    assert_true(mp4_res[1] > 512)

    var cfg = VideoRenderConfig("flint_launch_reel", 160, 120, 24, 16, Float32(120.0))
    var y4m_res = render_programmatic_video(cfg, y4m_out=y4m_out)
    assert_true(y4m_res.ok and y4m_res.wrote_y4m)
    print("[t3] c8_city_mp4 ok mp4_bytes=", mp4_res[1])


# ===========================================================================
# Tier 4: Real-World Application Scenarios
# ===========================================================================

def run_t4_s1_yokohama_waterfront(
    tileset_json_path: String, hdr_path: String, out_raster: String, out_pt: String
) raises:
    var stage = Stage3D("t4_s1_yokohama", width=192, height=128, mood="golden_hour", headless=True)
    var tid = stage.add_3dtiles_tileset(tileset_json_path, sse_threshold_px=Float32(16.0), max_resident_tiles=16)
    assert_true(tid >= 0)
    assert_true(stage.set_hdri(hdr_path, rotation_deg=Float32(30.0), intensity=Float32(1.3), show_background=True))
    assert_true(stage.set_clouds(Float32(0.58), Vec3(12.0, 0.0, 4.0), Float32(1.8)))
    stage.water_plane(y=Float32(-0.5), wave_scale=Float32(0.55), foam=Float32(0.25))
    stage.set_camera(Vec3(0.0, 90.0, 210.0), Vec3(0.0, 20.0, -40.0), fov_deg=56.0)
    assert_true(stage.step(Float32(0.016)))

    assert_true(stage.set_path_tracer(False))
    var cap_r = stage.capture_pixels()
    assert_true(cap_r[0])
    assert_true(_nonblack_frac(cap_r[1], cap_r[2], cap_r[3]) > 0.2)

    assert_true(
        stage.set_path_tracer(
            True,
            samples_per_pixel=16,
            max_bounces=4,
            aperture_fstop=Float32(4.0),
            focus_distance_m=Float32(200.0),
            shutter_seconds=Float32(0.01),
        )
    )
    var cap_pt = stage.capture_pixels()
    assert_true(cap_pt[0])

    var diff = compare_pixels(cap_pt[1], cap_r[1], cap_r[2], cap_r[3], tolerance=2)
    assert_true(stage.uses_vulkan())
    assert_true(diff.mean_abs > 0.25)

    if out_raster.byte_length() > 0:
        var pr = cap_r[1].copy()
        assert_true(write_png(out_raster, pr, cap_r[2], cap_r[3]))
    if out_pt.byte_length() > 0:
        var pp = cap_pt[1].copy()
        assert_true(write_png(out_pt, pp, cap_pt[2], cap_pt[3]))
    print("[t4] s1_yokohama_waterfront ok pt_delta=", diff.mean_abs)


def run_t4_s3_1080p_mp4(mp4_out: String, y4m_out: String) raises:
    var cfg = VideoRenderConfig("flint_launch_reel", 1920, 1080, 24, 96, Float32(120.0))
    var res = render_programmatic_video(cfg, y4m_out=y4m_out, mp4_out=mp4_out)
    assert_true(res.ok)
    assert_true(res.wrote_mp4)
    assert_true(res.wrote_y4m)
    assert_equal(res.frames_rendered, 96)
    assert_true(res.mp4_bytes > 100_000)
    print("[t4] s3_1080p_mp4 ok frames=", res.frames_rendered, "mp4_bytes=", res.mp4_bytes)


def run_t4_s4_studio_hero_3dgs(ply_path: String, splat_path: String, out_png: String) raises:
    var studio = FlintStudioState(headless=True)
    var props = search_hero_library("prop", "")
    var foliage = search_hero_library("foliage", "")
    var mats = search_hero_library("material", "")
    assert_true(len(props) >= 1 and len(foliage) >= 1 and len(mats) >= 1)
    var c0 = studio.live_entity_count()
    assert_true(studio.instantiate_hero_asset(props[0].id) >= 0)
    var c1 = studio.live_entity_count()
    assert_true(c1 > c0)
    assert_true(studio.instantiate_hero_asset(foliage[0].id) >= 0)
    assert_true(studio.live_entity_count() > c1)
    var h_before_mat = studio.state_hash()
    assert_true(studio.instantiate_hero_asset(mats[0].id) >= 0)
    assert_true(studio.state_hash() != h_before_mat)

    var stage = Stage3D("t4_s4_hero_3dgs", width=160, height=120, mood="void_gallery", headless=True)
    assert_true(stage.load_splats(ply_path, max_sh_degree=3) >= 0)
    var raw_splat = read_bytes(splat_path)
    assert_true(len(raw_splat) >= 32)
    var gs = parse_3dgs_splat(raw_splat)
    assert_true(stage.add_gaussian_splats(gs) >= 0)

    var w = BlobWriter()
    _append_splat(w, Vec3(0.0, 0.8, 1.4), Vec3(0.35, 0.35, 0.35), 240, 80, 40, 245)
    _append_splat(w, Vec3(0.0, 0.8, -1.4), Vec3(0.35, 0.35, 0.35), 40, 120, 245, 245)
    assert_true(stage.add_gaussian_splats(parse_3dgs_splat(w.data)) >= 0)

    stage.water_plane(y=Float32(-0.5), wave_scale=Float32(0.4), foam=Float32(0.2))
    _ = stage.set_bloom(Float32(0.7), threshold=Float32(0.8))
    stage.set_camera(Vec3(0.0, 1.0, 4.5), Vec3(0.0, 0.5, 0.0), fov_deg=54.0)
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    assert_true(_nonblack_frac(cap[1], cap[2], cap[3]) > 0.1)
    if out_png.byte_length() > 0:
        assert_true(stage.capture_shot(out_png))

    # Isolated depth-ordering check: nearer red splat (z=1.4) must dominate farther blue splat (z=-1.4)
    stage.clear()
    stage.set_background(Vec3(0.0, 0.0, 0.0))
    assert_true(stage.add_gaussian_splats(parse_3dgs_splat(w.data)) >= 0)
    stage.set_camera(Vec3(0.0, 0.8, 4.5), Vec3(0.0, 0.8, 0.0), fov_deg=54.0)
    var cap_sort = stage.capture_pixels()
    assert_true(cap_sort[0])
    var center_px = cap_sort[1][(cap_sort[3] // 2) * cap_sort[2] + (cap_sort[2] // 2)]
    assert_true(Int((center_px >> 16) & 0xFF) > Int(center_px & 0xFF) + 30)
    print("[t4] s4_studio_hero_3dgs ok")


def run_t4_s5_tiles_vmesh_flythrough(
    tileset_json_path: String, flvm_path: String, out_near: String, out_far: String
) raises:
    var mesh = sphere(16.0, segs=36)
    var dag = build_virtual_mesh_dag(mesh, max_cluster_tris=32, target_group_size=4, max_levels=3)
    var flvm_bytes = pack_flvm(dag)
    assert_true(write_file_durable(flvm_path, flvm_bytes))

    var stage = Stage3D("t4_s5_flythrough", width=160, height=120, mood="golden_hour", headless=True)
    var tid = stage.add_3dtiles_tileset(tileset_json_path, sse_threshold_px=Float32(16.0), max_resident_tiles=8)
    var vid = stage.add_virtual_mesh(flvm_path, budget_bytes=16 * 1024 * 1024, error_threshold_px=Float32(2.0))
    assert_true(tid >= 0 and vid >= 0)

    var path = DroneSplinePath("t4_flythrough")
    path.keyframes.append(DroneKeyframe(0.0, Vec3(0.0, 35.0, 80.0), Vec3(0.0, 10.0, 0.0), 0.0, 55.0))
    path.keyframes.append(DroneKeyframe(3.0, Vec3(60.0, 180.0, 350.0), Vec3(0.0, 10.0, 0.0), 4.0, 55.0))
    path.keyframes.append(DroneKeyframe(6.0, Vec3(-80.0, 650.0, 1400.0), Vec3(0.0, 10.0, 0.0), -2.0, 58.0))

    var s_near = evaluate_drone_spline(path, Float32(0.0))
    assert_true(isfinite(s_near.pos.x))
    stage.set_camera(s_near.pos, s_near.pos + s_near.forward * Float32(100.0), fov_deg=s_near.fov_deg)
    assert_true(stage.step(Float32(0.016)))
    var c_near = stage.capture_pixels()
    assert_true(c_near[0])

    var s_mid = evaluate_drone_spline(path, Float32(3.0))
    stage.set_camera(s_mid.pos, s_mid.pos + s_mid.forward * Float32(100.0), fov_deg=s_mid.fov_deg)
    assert_true(stage.step(Float32(0.016)))
    var c_mid = stage.capture_pixels()
    assert_true(c_mid[0])

    var s_far = evaluate_drone_spline(path, Float32(6.0))
    stage.set_camera(s_far.pos, s_far.pos + s_far.forward * Float32(100.0), fov_deg=s_far.fov_deg)
    assert_true(stage.step(Float32(0.016)))
    var c_far = stage.capture_pixels()
    assert_true(c_far[0])

    var diff = compare_pixels(c_near[1], c_far[1], c_near[2], c_near[3], tolerance=2)
    assert_true(diff.mean_abs > 0.25)
    var ss = stage.streaming_stats()
    assert_true(ss.resident_tile_count >= 1)
    assert_true(ss.total_tile_loads >= 1)
    assert_true(ss.resident_cluster_count >= 1)
    assert_true(ss.total_cluster_loads >= 1)

    if out_near.byte_length() > 0:
        var pn = c_near[1].copy()
        assert_true(write_png(out_near, pn, c_near[2], c_near[3]))
    if out_far.byte_length() > 0:
        var pf = c_far[1].copy()
        assert_true(write_png(out_far, pf, c_far[2], c_far[3]))
    print("[t4] s5_tiles_vmesh_flythrough ok near_vs_far=", diff.mean_abs)


def main() raises:
    var args = argv()
    assert_true(len(args) >= 2)
    var cmd = String(args[1])
    if cmd == "t3_c1_b3dm_tileset":
        run_t3_c1_b3dm_tileset(
            String(args[2]),
            String(args[3]) if len(args) > 3 else String(""),
            String(args[4]) if len(args) > 4 else String(""),
        )
    elif cmd == "t3_c2_b3dm_r2":
        run_t3_c2_b3dm_r2(
            String(args[2]),
            String(args[3]),
            String(args[4]) if len(args) > 4 else String(""),
            String(args[5]) if len(args) > 5 else String(""),
        )
    elif cmd == "t3_c3_stream_r2":
        run_t3_c3_stream_r2(
            String(args[2]),
            String(args[3]),
            String(args[4]),
            String(args[5]) if len(args) > 5 else String(""),
        )
    elif cmd == "t3_c5_hdri_stage_mp4":
        run_t3_c5_hdri_stage_mp4(String(args[2]), String(args[3]))
    elif cmd == "t3_c6_hero_r2":
        run_t3_c6_hero_r2(
            String(args[2]),
            String(args[3]) if len(args) > 3 else String(""),
        )
    elif cmd == "t3_c8_city_mp4":
        run_t3_c8_city_mp4(String(args[2]), String(args[3]), String(args[4]))
    elif cmd == "t4_s1_yokohama_waterfront":
        run_t4_s1_yokohama_waterfront(
            String(args[2]),
            String(args[3]),
            String(args[4]) if len(args) > 4 else String(""),
            String(args[5]) if len(args) > 5 else String(""),
        )
    elif cmd == "t4_s3_1080p_mp4":
        run_t4_s3_1080p_mp4(String(args[2]), String(args[3]))
    elif cmd == "t4_s4_studio_hero_3dgs":
        run_t4_s4_studio_hero_3dgs(
            String(args[2]),
            String(args[3]),
            String(args[4]) if len(args) > 4 else String(""),
        )
    elif cmd == "t4_s5_tiles_vmesh_flythrough":
        run_t4_s5_tiles_vmesh_flythrough(
            String(args[2]),
            String(args[3]),
            String(args[4]) if len(args) > 4 else String(""),
            String(args[5]) if len(args) > 5 else String(""),
        )
    else:
        assert_true(False)
