"""Opaque-box E2E harness for R6 (3D Gaussian Splatting + Flint Studio CC0 Hero Asset Library)."""
from std.collections import List
from std.math import isfinite, max
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.image import write_png
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.platform.os import read_bytes, write_file_durable
from flint.procedural.shapes import grid
from flint.render.aaa_3dgs import parse_3dgs_ply, parse_3dgs_splat
from flint.sketch import Stage3D, StageMaterial
from flint.studio import FlintStudioState
from flint.studio.hero_library import (
    list_hero_library,
    search_hero_library,
)


def _append_splat_record(
    mut w: BlobWriter,
    pos: Vec3,
    scale: Vec3,
    r: UInt8,
    g: UInt8,
    b: UInt8,
    a: UInt8,
    qw: UInt8 = 255,
    qx: UInt8 = 128,
    qy: UInt8 = 128,
    qz: UInt8 = 128,
):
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
    w.u8(qw)
    w.u8(qx)
    w.u8(qy)
    w.u8(qz)


def _mean_center_rgb(pixels: List[UInt32], w: Int, h: Int) -> Tuple[Float64, Float64, Float64, Float64]:
    """Returns (mean_r, mean_g, mean_b, nonblack_frac) in the central 40% crop."""
    var x0 = (w * 3) // 10
    var x1 = (w * 7) // 10
    var y0 = (h * 3) // 10
    var y1 = (h * 7) // 10
    var count = 0
    var sum_r = 0.0
    var sum_g = 0.0
    var sum_b = 0.0
    var nonblack = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            var idx = y * w + x
            if idx >= len(pixels):
                continue
            var p = pixels[idx]
            var r = Int((p >> 16) & 255)
            var g = Int((p >> 8) & 255)
            var b = Int(p & 255)
            sum_r += Float64(r)
            sum_g += Float64(g)
            sum_b += Float64(b)
            if r > 5 or g > 5 or b > 5:
                nonblack += 1
            count += 1
    var denom = Float64(max(1, count))
    return (sum_r / denom, sum_g / denom, sum_b / denom, Float64(nonblack) / denom)


def test_t1_parse_ply(bin_ply: String, ascii_ply: String, expected_count: Int) raises:
    var bin_bytes = read_bytes(bin_ply)
    assert_true(len(bin_bytes) > 0)
    var splats_bin = parse_3dgs_ply(bin_bytes)
    assert_equal(len(splats_bin), expected_count)

    var asc_bytes = read_bytes(ascii_ply)
    assert_true(len(asc_bytes) > 0)
    var splats_asc = parse_3dgs_ply(asc_bytes)
    assert_equal(len(splats_asc), expected_count)
    print("[r6] t1_parse_ply ok count=", expected_count)


def test_t1_parse_splat(splat_path: String, expected_count: Int) raises:
    var raw = read_bytes(splat_path)
    assert_true(len(raw) == expected_count * 32)
    var splats = parse_3dgs_splat(raw)
    assert_equal(len(splats), expected_count)
    print("[r6] t1_parse_splat ok count=", len(splats))


def test_t1_stage_splats_depth_sort(
    ply_two_clusters: String, out_front_png: String, out_back_png: String
) raises:
    # 1. Verify load_splats from .ply works on Stage3D and renders non-blank
    var stage_ply = Stage3D("r6_t1_ply_stage", width=128, height=96, mood="void_gallery", headless=True)
    var h_ply = stage_ply.load_splats(ply_two_clusters, max_sh_degree=3)
    assert_true(h_ply >= 0)
    stage_ply.set_camera(Vec3(0.0, 0.5, 5.0), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
    var cap_ply = stage_ply.capture_pixels()
    assert_true(cap_ply[0])
    var stats_ply = _mean_center_rgb(cap_ply[1], cap_ply[2], cap_ply[3])
    assert_true(stats_ply[3] > 0.05)

    # 2. Verify add_gaussian_splats depth-sort ordering with opposing red (+Z) & blue (-Z) clusters
    var w = BlobWriter()
    for iy in range(-1, 2):
        for ix in range(-1, 2):
            var fx = Float32(ix) * Float32(0.45)
            var fy = Float32(1.0) + Float32(iy) * Float32(0.45)
            # Front (+Z = +1.5) bright red opaque splat cluster
            _append_splat_record(w, Vec3(fx, fy, Float32(1.5)), Vec3(0.42, 0.42, 0.42), 250, 20, 20, 250)
            # Back (-Z = -1.5) bright blue opaque splat cluster
            _append_splat_record(w, Vec3(fx, fy, Float32(-1.5)), Vec3(0.42, 0.42, 0.42), 20, 30, 250, 250)
    var splats = parse_3dgs_splat(w.data)
    assert_equal(len(splats), 18)

    var stage_sort = Stage3D("r6_t1_depth_sort", width=128, height=96, mood="void_gallery", headless=True)
    # Also ensure existing 4-layer vertex add_splat_mesh remains intact alongside 3DGS
    var g_mesh = grid(2.0, 2.0, 4, 4)
    var g_weights = List[UInt32](length=g_mesh.vertex_count(), fill=UInt32(0xFF000000))
    _ = stage_sort.add_splat_mesh(
        g_mesh,
        g_weights,
        StageMaterial.pbr(Vec3(0.25, 0.25, 0.28), roughness=0.8),
        pos=Vec3(0.0, -0.5, 0.0),
        name="base_terrain_splat",
    )
    var h_gs = stage_sort.add_gaussian_splats(splats)
    assert_true(h_gs >= 0)

    # Camera looking from +Z toward origin: red (+1.5) is in front of blue (-1.5)
    stage_sort.set_camera(Vec3(0.0, 1.0, 4.2), Vec3(0.0, 1.0, 0.0), fov_deg=50.0)
    var cap_front = stage_sort.capture_pixels()
    assert_true(cap_front[0])
    var rgb_front = _mean_center_rgb(cap_front[1], cap_front[2], cap_front[3])
    assert_true(rgb_front[3] > 0.1)

    # Camera looking from -Z toward origin: blue (-1.5) is in front of red (+1.5)
    stage_sort.set_camera(Vec3(0.0, 1.0, -4.2), Vec3(0.0, 1.0, 0.0), fov_deg=50.0)
    var cap_back = stage_sort.capture_pixels()
    assert_true(cap_back[0])
    var rgb_back = _mean_center_rgb(cap_back[1], cap_back[2], cap_back[3])
    assert_true(rgb_back[3] > 0.1)

    assert_true(stage_sort.uses_vulkan())
    assert_true(rgb_front[0] > rgb_front[2])
    assert_true(rgb_back[2] > rgb_back[0])

    if out_front_png.byte_length() > 0:
        var pf = cap_front[1].copy()
        assert_true(write_png(out_front_png, pf, cap_front[2], cap_front[3]))
    if out_back_png.byte_length() > 0:
        var pb = cap_back[1].copy()
        assert_true(write_png(out_back_png, pb, cap_back[2], cap_back[3]))
    print("[r6] t1_stage_splats_depth_sort ok front_rb=", rgb_front[0], rgb_front[2], "back_rb=", rgb_back[0], rgb_back[2])


def test_t1_hero_library() raises:
    var all_entries = list_hero_library()
    assert_true(len(all_entries) >= 3)

    var props = search_hero_library("prop", "")
    var foliage = search_hero_library("foliage", "")
    var materials = search_hero_library("material", "")
    assert_true(len(props) >= 1)
    assert_true(len(foliage) >= 1)
    assert_true(len(materials) >= 1)

    var studio = FlintStudioState(headless=True)
    var count_0 = studio.live_entity_count()
    var hash_0 = studio.state_hash()

    assert_true(studio.instantiate_hero_asset(props[0].id) >= 0)
    var count_1 = studio.live_entity_count()
    var hash_1 = studio.state_hash()
    assert_true(count_1 > count_0)
    assert_true(hash_1 != hash_0)

    assert_true(studio.instantiate_hero_asset(foliage[0].id) >= 0)
    assert_true(studio.live_entity_count() > count_1)
    var hash_2 = studio.state_hash()

    assert_true(studio.instantiate_hero_asset(materials[0].id) >= 0)
    assert_true(studio.state_hash() != hash_2)
    print(
        "[r6] t1_hero_library ok total=", len(all_entries),
        "props=", len(props), "foliage=", len(foliage), "materials=", len(materials),
    )


def test_t2_sh_degrees(ply_path: String) raises:
    for deg in range(4):
        var stage = Stage3D("r6_t2_sh_" + String(deg), width=96, height=72, mood="void_gallery", headless=True)
        var h = stage.load_splats(ply_path, max_sh_degree=deg)
        assert_true(h >= 0)
        stage.set_camera(Vec3(0.0, 0.5, 4.5), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
        var cap = stage.capture_pixels()
        assert_true(cap[0])
        var stats = _mean_center_rgb(cap[1], cap[2], cap[3])
        assert_true(isfinite(stats[0]) and isfinite(stats[3]))
    print("[r6] t2_sh_degrees ok")


def test_t2_invalid_splat_files(tmp_dir: String) raises:
    var empty_ply = tmp_dir + "/empty.ply"
    var empty_bytes = List[UInt8]()
    assert_true(write_file_durable(empty_ply, empty_bytes))
    assert_equal(len(parse_3dgs_ply(read_bytes(empty_ply))), 0)

    var bad_ply = tmp_dir + "/malformed.ply"
    var bad_ply_bytes = List[UInt8]()
    for b in String("ply\nformat ascii 1.0\nelement vertex 999999\nend_header\n0 0\n").as_bytes():
        bad_ply_bytes.append(b)
    assert_true(write_file_durable(bad_ply, bad_ply_bytes))
    assert_equal(len(parse_3dgs_ply(read_bytes(bad_ply))), 0)

    var bad_splat = tmp_dir + "/truncated.splat"
    var bad_splat_bytes = List[UInt8](length=17, fill=UInt8(0x42))
    assert_true(write_file_durable(bad_splat, bad_splat_bytes))
    assert_equal(len(parse_3dgs_splat(read_bytes(bad_splat))), 0)

    var stage = Stage3D("r6_t2_invalid", width=96, height=72, mood="void_gallery", headless=True)
    assert_true(stage.load_splats(tmp_dir + "/missing_file_xyz.ply") < 0)
    assert_true(stage.load_splats(empty_ply) < 0)
    assert_true(stage.load_splats(bad_ply) < 0)
    assert_true(stage.load_splats(bad_splat) < 0)
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    print("[r6] t2_invalid_splat_files ok")


def test_t2_degenerate_splats() raises:
    var w = BlobWriter()
    # Zero scale, zero opacity, zero quat
    _append_splat_record(w, Vec3(0.0, 0.5, 0.0), Vec3(0.0, 0.0, 0.0), 255, 255, 255, 0, 0, 0, 0, 0)
    # Zero scale, full opacity
    _append_splat_record(w, Vec3(0.5, 0.5, 0.0), Vec3(0.0, 0.0, 0.0), 10, 240, 120, 255)
    # Normal scale, opacity 1/255
    _append_splat_record(w, Vec3(-0.5, 0.5, 0.0), Vec3(0.25, 0.25, 0.25), 240, 120, 10, 1)
    var splats = parse_3dgs_splat(w.data)
    assert_equal(len(splats), 3)

    var stage = Stage3D("r6_t2_degen", width=96, height=72, mood="void_gallery", headless=True)
    _ = stage.add_gaussian_splats(splats)
    stage.set_camera(Vec3(0.0, 0.5, 3.5), Vec3(0.0, 0.5, 0.0), fov_deg=55.0)
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    var stats = _mean_center_rgb(cap[1], cap[2], cap[3])
    assert_true(isfinite(stats[0]) and isfinite(stats[1]) and isfinite(stats[2]))
    print("[r6] t2_degenerate_splats ok")


def test_t2_hero_search_bounds() raises:
    var all_items = list_hero_library()
    assert_true(len(all_items) > 0)

    var empty_search = search_hero_library("", "")
    assert_equal(len(empty_search), len(all_items))

    var unknown_cat = search_hero_library("nonexistent_category_xyz", "anything")
    assert_equal(len(unknown_cat), 0)

    var first = all_items[0].copy()
    var lower_res = search_hero_library(first.category, first.name.lower())
    var upper_res = search_hero_library(first.category, first.name.upper())
    assert_true(len(lower_res) >= 1)
    assert_equal(len(lower_res), len(upper_res))
    print("[r6] t2_hero_search_bounds ok matches=", len(lower_res))


def test_t2_hero_unknown_id() raises:
    var studio = FlintStudioState(headless=True)
    var count_before = studio.live_entity_count()
    var hash_before = studio.state_hash()

    assert_true(studio.instantiate_hero_asset("nonexistent_hero_asset_id_99999") < 0)
    assert_true(studio.instantiate_hero_asset("") < 0)
    assert_equal(studio.live_entity_count(), count_before)
    assert_equal(studio.state_hash(), hash_before)
    print("[r6] t2_hero_unknown_id ok")


def main() raises:
    var args = argv()
    assert_true(len(args) >= 2)
    var cmd = String(args[1])
    if cmd == "t1_parse_ply":
        test_t1_parse_ply(String(args[2]), String(args[3]), Int(String(args[4])))
    elif cmd == "t1_parse_splat":
        test_t1_parse_splat(String(args[2]), Int(String(args[3])))
    elif cmd == "t1_stage_splats_depth_sort":
        test_t1_stage_splats_depth_sort(
            String(args[2]),
            String(args[3]) if len(args) > 3 else String(""),
            String(args[4]) if len(args) > 4 else String(""),
        )
    elif cmd == "t1_hero_library":
        test_t1_hero_library()
    elif cmd == "t2_sh_degrees":
        test_t2_sh_degrees(String(args[2]))
    elif cmd == "t2_invalid_splat_files":
        test_t2_invalid_splat_files(String(args[2]))
    elif cmd == "t2_degenerate_splats":
        test_t2_degenerate_splats()
    elif cmd == "t2_hero_search_bounds":
        test_t2_hero_search_bounds()
    elif cmd == "t2_hero_unknown_id":
        test_t2_hero_unknown_id()
    else:
        assert_true(False)
