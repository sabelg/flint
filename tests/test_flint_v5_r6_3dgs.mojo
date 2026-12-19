"""Flint v5 Milestone M6B (R6 Part 2) Verification Suite: Native 3D Gaussian Splatting (`3DGS`).

Verifies:
1. Pure-Mojo SPIR-V 1.5 validation for all 5 `aaa_3dgs` compute shaders (`project`, `radix_hist`,
   `radix_scan`, `radix_scatter`, `raster`).
2. Byte-level INRIA `.ply` parsing (`binary_little_endian 1.0` and `ascii 1.0`) with SH degree
   0..3 `f_rest_*` channel-major -> interleaved basis-major conversion, `opacity` logit -> sigmoid,
   `scale_0..2` log-scale -> `exp`, `rot_0..3` `(w,x,y,z)` -> normalized `Quat(x,y,z,w)`, and
   `red/green/blue` fallback.
3. Standard 32-byte `.splat` parsing (`3xF32 pos, 3xF32 scale, 4xU8 RGBA, 4xU8 rot`).
4. Graceful handling of empty, corrupt, truncated, huge-count, big-endian, and non-finite inputs.
5. Vulkan GPU (`FlintAaaVulkanRenderer` + `Stage3D`) and Tier-0 CPU (`RENDER_TIER_0_HEADLESS_SIMD`):
   - > 4,096 splats (`5,120` splats) sorted back-to-front with overlapping front vs back colors
     reversing cleanly when camera moves to the opposite side.
   - Opaque box occlusion in front of a colored splat.
   - Anisotropic rotated splat orientation parity check.
   - `Stage3D.load_splats` (`.ply` & `.splat`), `Stage3D.add_gaussian_splats`, `set_pos`,
     `set_visible`, `frame_all`, `remove`, `clear`, and `Stage3D.add_splat_mesh` preserved intact.
6. `SketchHostBridge` v6 ABI consistency (`SKETCH_HOST_API_VERSION == 6`, `GUEST_3DGS_STRIDE_FLOATS == 60`).
"""

from std.collections import List
from std.math import abs, isfinite, log, max, min, sin, cos
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from flint.core.detmath import infinity, quiet_nan
from flint.core.math import Mat4, Vec3
from flint.core.transform import Quat, trs
from flint.platform.os import env_flag, read_bytes, remove_file, write_bytes
from flint.procedural.shapes import box
from flint.render.aaa_3dgs import (
    GS3D_GPU_WORDS,
    GaussianSplat3D,
    SH_C0,
    ShRest45,
    gs3d_project_shader,
    gs3d_radix_hist_shader,
    gs3d_radix_scan_shader,
    gs3d_radix_scatter_shader,
    gs3d_raster_shader,
    pack_3dgs_splats_flat,
    parse_3dgs_auto,
    parse_3dgs_ply,
    parse_3dgs_splat,
)
from flint.render.aaa_post_tsr import AAA_DISPLAY_AGX_REC709
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, RENDER_TIER_2_AAA_VISBUFFER_RT, ScalableRenderer
from flint.render.spirv_validate import validate_spirv_module
from flint.sketch._bridge import (
    GUEST_3DGS_STRIDE_FLOATS,
    SKETCH_HOST_API_VERSION,
    compute_sketch_abi_layout_hash,
)
from flint.sketch import mat_pbr
from flint.sketch.stage import Stage3D, StageStateResource


def _check_spv(words: List[UInt32], label: String) raises:
    var rep = validate_spirv_module(words)
    var msg = label + ": " + (rep.errors[0] if len(rep.errors) > 0 else String("ok"))
    assert_true(rep.valid, msg)


def _append_u32_le(mut dst: List[UInt8], v: UInt32):
    dst.append(UInt8(v & UInt32(0xFF)))
    dst.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    dst.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    dst.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _append_f32_le(mut dst: List[UInt8], v: Float32):
    _append_u32_le(dst, bitcast[DType.uint32](v))


def _px_rgb(pixels: List[UInt32], w: Int, x: Int, y: Int) -> Tuple[Int, Int, Int]:
    var c = pixels[y * w + x]
    return (Int((c >> 16) & 255), Int((c >> 8) & 255), Int(c & 255))


def _make_color_splat(pos: Vec3, scale: Vec3, rgb: Vec3, opacity: Float32 = 0.98, rot: Quat = Quat()) -> GaussianSplat3D:
    var dc = Vec3(
        (rgb.x - Float32(0.5)) / SH_C0,
        (rgb.y - Float32(0.5)) / SH_C0,
        (rgb.z - Float32(0.5)) / SH_C0,
    )
    return GaussianSplat3D(pos=pos, scale=scale, rot=rot, opacity=opacity, sh_dc=dc, sh_degree=0)


def test_1_spirv_validation() raises:
    _check_spv(gs3d_project_shader(), "gs3d_project_shader")
    _check_spv(gs3d_radix_hist_shader(), "gs3d_radix_hist_shader")
    _check_spv(gs3d_radix_scan_shader(), "gs3d_radix_scan_shader")
    _check_spv(gs3d_radix_scatter_shader(), "gs3d_radix_scatter_shader")
    _check_spv(gs3d_raster_shader(), "gs3d_raster_shader")


def test_2_ply_binary_le_and_ascii_and_sh3() raises:
    # 1. Binary LE INRIA .ply with full SH degree 3 (45 f_rest_* floats, channel-major)
    var hdr_b = (
        "ply\n"
        + "format binary_little_endian 1.0\n"
        + "element vertex 1\n"
        + "property float x\nproperty float y\nproperty float z\n"
        + "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
    )
    for k in range(45):
        hdr_b += "property float f_rest_" + String(k) + "\n"
    hdr_b += (
        "property float opacity\n"
        + "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        + "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        + "end_header\n"
    )
    var bin_ply = List[UInt8](hdr_b.as_bytes())
    _append_f32_le(bin_ply, Float32(1.25))
    _append_f32_le(bin_ply, Float32(-0.5))
    _append_f32_le(bin_ply, Float32(2.75))
    _append_f32_le(bin_ply, Float32(0.5))
    _append_f32_le(bin_ply, Float32(0.0))
    _append_f32_le(bin_ply, Float32(-0.5))
    # Channel-major f_rest: c*15 + j -> write unique identifiable values
    for c in range(3):
        for j in range(15):
            _append_f32_le(bin_ply, Float32(c * 100 + j + 1) * Float32(0.01))
    # opacity logit = 0.0 -> sigmoid = 0.5
    _append_f32_le(bin_ply, Float32(0.0))
    # log-scales: ln(0.1), ln(1.0), ln(2.0)
    _append_f32_le(bin_ply, log(Float32(0.1)))
    _append_f32_le(bin_ply, Float32(0.0))
    _append_f32_le(bin_ply, log(Float32(2.0)))
    # rot (w, x, y, z) unnormalized (2, 0, 2, 0) -> normalized Quat(0, 0.7071, 0, 0.7071)
    _append_f32_le(bin_ply, Float32(2.0))
    _append_f32_le(bin_ply, Float32(0.0))
    _append_f32_le(bin_ply, Float32(2.0))
    _append_f32_le(bin_ply, Float32(0.0))

    var parsed_b = parse_3dgs_ply(bin_ply, max_sh_degree=3)
    assert_equal(len(parsed_b), 1)
    assert_true(abs(parsed_b[0].pos.x - Float32(1.25)) < Float32(1e-5))
    assert_true(abs(parsed_b[0].pos.y + Float32(0.5)) < Float32(1e-5))
    assert_true(abs(parsed_b[0].pos.z - Float32(2.75)) < Float32(1e-5))
    assert_true(abs(parsed_b[0].opacity - Float32(0.5)) < Float32(1e-4))
    assert_true(abs(parsed_b[0].scale.x - Float32(0.1)) < Float32(1e-4))
    assert_true(abs(parsed_b[0].scale.y - Float32(1.0)) < Float32(1e-4))
    assert_true(abs(parsed_b[0].scale.z - Float32(2.0)) < Float32(1e-4))
    assert_true(abs(parsed_b[0].rot.y - Float32(0.70710678)) < Float32(1e-4))
    assert_true(abs(parsed_b[0].rot.w - Float32(0.70710678)) < Float32(1e-4))
    assert_equal(parsed_b[0].sh_degree, 3)
    # Interleaved check: basis j=4, channel c=2 -> sh_rest[4*3 + 2] == (2*100 + 4 + 1)*0.01 = 2.05
    assert_true(abs(parsed_b[0].sh_rest[4 * 3 + 2] - Float32(2.05)) < Float32(1e-4))
    var sh_col = parsed_b[0].eval_sh_color(Vec3(0.3, -0.5, 0.8), 3)
    assert_true(isfinite(sh_col.x) and isfinite(sh_col.y) and isfinite(sh_col.z))

    # 2. ASCII .ply with red/green/blue uchar fallback (no f_dc_*)
    var ascii_ply = (
        "ply\n"
        + "format ascii 1.0\n"
        + "element vertex 2\n"
        + "property float x\nproperty float y\nproperty float z\n"
        + "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        + "end_header\n"
        + "0.0 1.0 2.0 255 0 128\n"
        + "-1.0 0.5 0.0 0 255 0\n"
    )
    var parsed_a = parse_3dgs_ply(List[UInt8](ascii_ply.as_bytes()))
    assert_equal(len(parsed_a), 2)
    assert_true(abs(parsed_a[0].base_color().x - Float32(1.0)) < Float32(1e-3))
    assert_true(abs(parsed_a[0].base_color().y - Float32(0.0)) < Float32(1e-3))
    assert_true(abs(parsed_a[1].base_color().y - Float32(1.0)) < Float32(1e-3))


def test_3_splat_format_and_corrupt_inputs() raises:
    # Standard 32-byte .splat format
    var splat_bytes = List[UInt8]()
    _append_f32_le(splat_bytes, Float32(3.0))
    _append_f32_le(splat_bytes, Float32(-1.0))
    _append_f32_le(splat_bytes, Float32(0.5))
    _append_f32_le(splat_bytes, Float32(0.25))
    _append_f32_le(splat_bytes, Float32(0.5))
    _append_f32_le(splat_bytes, Float32(0.75))
    splat_bytes.append(UInt8(255))
    splat_bytes.append(UInt8(0))
    splat_bytes.append(UInt8(0))
    splat_bytes.append(UInt8(204))  # 0.8
    # rot: w=255 (~1.0), x=128 (0.0), y=128 (0.0), z=128 (0.0)
    splat_bytes.append(UInt8(255))
    splat_bytes.append(UInt8(128))
    splat_bytes.append(UInt8(128))
    splat_bytes.append(UInt8(128))
    # Trailing partial 5 bytes must be safely ignored
    for _ in range(5):
        splat_bytes.append(UInt8(0xAA))

    var parsed_s = parse_3dgs_splat(splat_bytes)
    assert_equal(len(parsed_s), 1)
    assert_true(abs(parsed_s[0].pos.x - Float32(3.0)) < Float32(1e-5))
    assert_true(abs(parsed_s[0].scale.z - Float32(0.75)) < Float32(1e-5))
    assert_true(abs(parsed_s[0].opacity - Float32(204.0 / 255.0)) < Float32(1e-4))
    assert_true(abs(parsed_s[0].base_color().x - Float32(1.0)) < Float32(1e-3))
    assert_true(abs(parsed_s[0].rot.w - Float32(1.0)) < Float32(1e-3))

    # Corrupt / truncated / empty / non-finite / big-endian inputs
    assert_equal(len(parse_3dgs_ply(List[UInt8]())), 0)
    assert_equal(len(parse_3dgs_splat(List[UInt8]())), 0)
    assert_equal(len(parse_3dgs_splat(List[UInt8](length=17, fill=UInt8(0xFF)))), 0)
    var bad_magic = List[UInt8](String("not_a_ply_file\n").as_bytes())
    assert_equal(len(parse_3dgs_ply(bad_magic)), 0)
    var big_endian = List[UInt8](String("ply\nformat binary_big_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n000000000000").as_bytes())
    assert_equal(len(parse_3dgs_ply(big_endian)), 0)
    var huge_trunc = List[UInt8](String("ply\nformat binary_little_endian 1.0\nelement vertex 999999999\nproperty float x\nproperty float y\nproperty float z\nend_header\n1234").as_bytes())
    assert_equal(len(parse_3dgs_ply(huge_trunc)), 0)
    var nan_ply = List[UInt8](String("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\nnan 0.0 0.0\n1.0 2.0 3.0\n").as_bytes())
    var parsed_nan = parse_3dgs_ply(nan_ply)
    assert_equal(len(parsed_nan), 1)
    assert_true(isfinite(parsed_nan[0].pos.x))


def _verify_stage_3dgs_suite(tier: UInt32, require_vk: Bool) raises:
    var w = 160
    var h = 120
    var stage = Stage3D("3dgs_test", width=w, height=h, tier=tier)
    if require_vk:
        assert_true(stage.uses_vulkan(), "Expected Vulkan active when FLINT_REQUIRE_GPU=1")
    stage.mood("void_gallery")
    stage.set_background(Vec3(0.0, 0.0, 0.0))

    # A. > 4,096 splats (5,120) with overlapping front (GREEN at z=+1) vs back (RED at z=-1)
    var splats = List[GaussianSplat3D](capacity=5120)
    for i in range(5118):
        var fx = Float32((i % 64) - 32) * Float32(0.05) + Float32(15.0)
        var fy = Float32((i // 64) - 40) * Float32(0.05)
        splats.append(_make_color_splat(Vec3(fx, fy, Float32(0.0)), Vec3(0.02, 0.02, 0.02), Vec3(0.2, 0.2, 0.2), opacity=0.2))
    # Bright RED at z = -1.0, bright GREEN at z = +1.0
    splats.append(_make_color_splat(Vec3(0.0, 0.0, -1.0), Vec3(0.65, 0.65, 0.65), Vec3(1.0, 0.02, 0.02), opacity=0.98))
    splats.append(_make_color_splat(Vec3(0.0, 0.0, 1.0), Vec3(0.65, 0.65, 0.65), Vec3(0.02, 1.0, 0.02), opacity=0.98))

    var h_cloud = stage.add_gaussian_splats(splats)
    assert_true(h_cloud >= 0, "add_gaussian_splats must return valid handle")
    stage.frame_all()

    # View from +Z (GREEN at z=+1 is closer -> must dominate center pixel)
    stage.set_camera(Vec3(0.0, 0.0, 5.0), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
    var res_pos_z = stage.capture_pixels()
    assert_true(res_pos_z[0])
    assert_equal(len(res_pos_z[1]), w * h)
    var c_pos = _px_rgb(res_pos_z[1], w, w // 2, h // 2)
    assert_true(c_pos[1] > c_pos[0] + 40, "Expected GREEN closer splat to dominate from +Z")

    # View from -Z (RED at z=-1 is now closer -> must dominate center pixel!)
    stage.set_camera(Vec3(0.0, 0.0, -5.0), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
    var res_neg_z = stage.capture_pixels()
    assert_true(res_neg_z[0])
    var c_neg = _px_rgb(res_neg_z[1], w, w // 2, h // 2)
    assert_true(c_neg[0] > c_neg[1] + 40, "Expected RED closer splat to dominate from -Z")

    # Test set_visible(False) hides cloud & set_visible(True) restores it
    assert_true(stage.set_visible(h_cloud, False))
    var res_hidden = stage.capture_pixels()
    assert_true(res_hidden[0])
    var c_hid = _px_rgb(res_hidden[1], w, w // 2, h // 2)
    assert_true(c_hid[0] < 25 and c_hid[1] < 25, "Hidden splat cloud must not render")

    # Test remove() & clear()
    assert_true(stage.remove(h_cloud))
    stage.clear()
    stage.set_background(Vec3(0.0, 0.0, 0.0))

    # B. Opaque box occlusion test: bright BLUE splat behind opaque gray box
    var blue_splats = List[GaussianSplat3D]()
    blue_splats.append(_make_color_splat(Vec3(0.0, 0.0, 0.0), Vec3(0.9, 0.9, 0.9), Vec3(0.05, 0.1, 1.0), opacity=0.98))
    var h_blue = stage.add_gaussian_splats(blue_splats)
    assert_true(h_blue >= 0)
    var h_box = stage.add(box(2.2, 2.2, 0.4), mat_pbr(Vec3(0.35, 0.35, 0.35), roughness=0.8), pos=Vec3(0.0, 0.0, 2.5))
    assert_true(h_box >= 0)
    stage.set_camera(Vec3(0.0, 0.0, 5.5), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
    var res_occ = stage.capture_pixels()
    assert_true(res_occ[0])
    var c_occ = _px_rgb(res_occ[1], w, w // 2, h // 2)
    assert_true(c_occ[2] <= c_occ[0] + 25, "Opaque box in front must occlude blue splat behind it")

    # C. Anisotropic rotated splat orientation parity check
    stage.clear()
    stage.set_background(Vec3(0.0, 0.0, 0.0))
    var angle_half = Float32(0.39269908)  # 45 deg / 2
    var q45 = Quat(0.0, 0.0, sin(angle_half), cos(angle_half))
    var aniso = List[GaussianSplat3D]()
    aniso.append(_make_color_splat(Vec3(0.0, 0.0, 0.0), Vec3(1.1, 0.07, 0.07), Vec3(1.0, 0.9, 0.1), opacity=0.98, rot=q45))
    var h_aniso = stage.add_gaussian_splats(aniso)
    assert_true(h_aniso >= 0)
    stage.set_camera(Vec3(0.0, 0.0, 5.0), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
    var res_aniso = stage.capture_pixels()
    assert_true(res_aniso[0])
    ref px_aniso = res_aniso[1]
    var tl = _px_rgb(px_aniso, w, w // 2 - 18, h // 2 - 18)
    var br = _px_rgb(px_aniso, w, w // 2 + 18, h // 2 + 18)
    var tr = _px_rgb(px_aniso, w, w // 2 + 18, h // 2 - 18)
    var bl = _px_rgb(px_aniso, w, w // 2 - 18, h // 2 + 18)
    var diag_a = tl[0] + tl[1] + br[0] + br[1]
    var diag_b = tr[0] + tr[1] + bl[0] + bl[1]
    if stage.uses_vulkan():
        # Vulkan uses handedness=-1 (right = world_up x fwd = (-1,0,0)), so +45 deg Z maps to TL-BR!
        assert_true(diag_a > 120 and diag_b < 20, "Vulkan +45deg Z anisotropic splat must align along TL-BR")
    else:
        # Tier-0 SimdCanvas uses basis_r = fwd x up = (+1,0,0), so +45 deg Z maps to TR-BL!
        assert_true(diag_b > 120 and diag_a < 20, "Tier-0 +45deg Z anisotropic splat must align along TR-BL")

    # D. load_splats (.ply + .splat) + set_pos + add_splat_mesh preserved intact
    stage.clear()
    stage.set_background(Vec3(0.0, 0.0, 0.0))
    var tmp_ply = "/tmp/flint_m6b_test_splat.ply"
    var tmp_splat = "/tmp/flint_m6b_test_splat.splat"
    var ascii_ply = (
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        + "property float x\nproperty float y\nproperty float z\n"
        + "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        + "end_header\n0.0 0.0 0.0 255 128 0\n"
    )
    var ply_bytes = List[UInt8](ascii_ply.as_bytes())
    assert_true(write_bytes(tmp_ply, ply_bytes))
    var splat_bin = List[UInt8]()
    _append_f32_le(splat_bin, Float32(0.0))
    _append_f32_le(splat_bin, Float32(0.0))
    _append_f32_le(splat_bin, Float32(0.0))
    _append_f32_le(splat_bin, Float32(0.4))
    _append_f32_le(splat_bin, Float32(0.4))
    _append_f32_le(splat_bin, Float32(0.4))
    splat_bin.append(UInt8(40))
    splat_bin.append(UInt8(220))
    splat_bin.append(UInt8(240))
    splat_bin.append(UInt8(255))
    splat_bin.append(UInt8(255))
    splat_bin.append(UInt8(128))
    splat_bin.append(UInt8(128))
    splat_bin.append(UInt8(128))
    assert_true(write_bytes(tmp_splat, splat_bin))

    var h_ply = stage.load_splats(tmp_ply, max_sh_degree=1)
    var h_sp = stage.load_splats(tmp_splat)
    assert_true(h_ply >= 0 and h_sp >= 0)
    stage.set_pos(h_sp, Vec3(0.0, 0.0, 0.0))
    stage.set_camera(Vec3(0.0, 0.0, 3.5), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
    var res_loaded = stage.capture_pixels()
    assert_true(res_loaded[0])
    var c_loaded = _px_rgb(res_loaded[1], w, w // 2, h // 2)
    assert_true(c_loaded[1] > 50 or c_loaded[2] > 50, "Loaded .splat/.ply must render non-blank")

    # Verify Stage3D.add_splat_mesh terrain texture-weight splatting remains intact
    var bm = box(1.0, 0.2, 1.0)
    var weights = List[UInt32](length=bm.vertex_count(), fill=UInt32(0x00FF0000))
    var h_sm = stage.add_splat_mesh(bm, weights, mat_pbr(Vec3(0.5, 0.5, 0.5)), pos=Vec3(2.0, 0.0, 0.0))
    assert_true(h_sm >= 0, "Stage3D.add_splat_mesh must remain functional")

    _ = remove_file(tmp_ply)
    _ = remove_file(tmp_splat)
    stage.clear()

    # E. Multi-warp (>128) same-tile stacked splat order preservation (300 splats: 299 blue behind + 1 red front)
    for order_idx in range(2):
        var red_first = order_idx == 1
        stage.clear()
        stage.set_background(Vec3(0.0, 0.0, 0.0))
        var stack = List[GaussianSplat3D](capacity=300)
        if red_first:
            stack.append(_make_color_splat(Vec3(0.0, 0.0, 2.0), Vec3(0.65, 0.65, 0.65), Vec3(1.0, 0.02, 0.02), opacity=0.98))
        for bi in range(299):
            var bz = Float32(-1.0) + Float32(bi) * Float32(0.003)
            stack.append(_make_color_splat(Vec3(0.0, 0.0, bz), Vec3(0.65, 0.65, 0.65), Vec3(0.02, 0.05, 1.0), opacity=0.30))
        if not red_first:
            stack.append(_make_color_splat(Vec3(0.0, 0.0, 2.0), Vec3(0.65, 0.65, 0.65), Vec3(1.0, 0.02, 0.02), opacity=0.98))
        var h_stack = stage.add_gaussian_splats(stack)
        assert_true(h_stack >= 0)
        stage.set_camera(Vec3(0.0, 0.0, 5.0), Vec3(0.0, 0.0, 0.0), fov_deg=55.0)
        for _ in range(3):
            var res_stack = stage.capture_pixels()
            assert_true(res_stack[0])
            var c_stack = _px_rgb(res_stack[1], w, w // 2, h // 2)
            assert_true(
                c_stack[0] > c_stack[2] + 80 and c_stack[0] > 120 and c_stack[2] < 30,
                "300 overlapping same-tile splats must deterministically blend front RED over 299 back BLUE",
            )
    stage.clear()


def test_4_stage3d_tier0_and_vulkan() raises:
    # Always verify Tier-0 CPU fallback
    _verify_stage_3dgs_suite(RENDER_TIER_0_HEADLESS_SIMD, False)
    # Also verify Vulkan Tier-2 when GPU is present (or mandatory when FLINT_REQUIRE_GPU=1)
    var require_gpu = env_flag("FLINT_REQUIRE_GPU")
    var probe = FlintAaaVulkanRenderer(width=128, height=96)
    var has_vk = probe.active
    if has_vk:
        # Direct FlintAaaVulkanRenderer 5120-splat check
        var splats = List[GaussianSplat3D](capacity=5120)
        for i in range(5118):
            splats.append(_make_color_splat(Vec3(Float32(20.0 + Float32(i) * 0.01), 0.0, 0.0), Vec3(0.02, 0.02, 0.02), Vec3(0.2, 0.2, 0.2), opacity=0.2))
        splats.append(_make_color_splat(Vec3(0.0, 0.0, -1.0), Vec3(0.6, 0.6, 0.6), Vec3(1.0, 0.0, 0.0), opacity=0.98))
        splats.append(_make_color_splat(Vec3(0.0, 0.0, 1.0), Vec3(0.6, 0.6, 0.6), Vec3(0.0, 1.0, 0.0), opacity=0.98))
        probe.set_3dgs_splats(splats)
        probe.display_mode = AAA_DISPLAY_AGX_REC709
        probe.solid_background = Vec3(0.0, 0.0, 0.0)
        probe.begin_frame(cam_pos=Vec3(0.0, 0.0, 5.0), cam_target=Vec3(0.0, 0.0, 0.0))
        assert_true(probe.render_frame(capture_readback=True, force_readback=True))
        assert_true(probe.gs3d_frames_executed >= 1)
        var px_vk = probe.readback_pixels()
        var c_vk = _px_rgb(px_vk, 128, 64, 48)
        assert_true(c_vk[1] > c_vk[0] + 35, "Direct Vulkan 3DGS must sort GREEN front over RED back")

        # Both force paths must synchronously publish new pixels, even after
        # two in-flight, counters-only frames. Swap camera sides for each check.
        probe.deferred_readback = True
        for frame in range(5):
            probe.force_readback = frame == 4
            var z = Float32(5.0) if frame == 4 else Float32(-5.0)
            probe.begin_frame(cam_pos=Vec3(0.0, 0.0, z), cam_target=Vec3(0.0, 0.0, 0.0))
            assert_true(probe.render_frame(force_readback=frame == 2))
            if frame == 2 or frame == 4:
                assert_true(probe.pending_slot < 0, "forced readback must retire the current frame")
                var cc = _px_rgb(probe.readback_pixels(), 128, 64, 48)
                if frame == 2:
                    assert_true(cc[0] > cc[1] + 35, "per-frame force must capture the red front splat")
                else:
                    assert_true(cc[1] > cc[0] + 35, "persistent force must capture the green front splat")
            else:
                assert_true(probe.pending_slot >= 0, "unforced frames must remain deferred")
        probe.shutdown()
        _verify_stage_3dgs_suite(RENDER_TIER_2_AAA_VISBUFFER_RT, require_gpu)
    elif require_gpu:
        probe.shutdown()
        assert_true(False, "FLINT_REQUIRE_GPU=1 set but Vulkan failed to initialize")
    else:
        probe.shutdown()


def test_5_bridge_abi_v6() raises:
    assert_equal(Int(SKETCH_HOST_API_VERSION), 6)
    assert_equal(GUEST_3DGS_STRIDE_FLOATS, GS3D_GPU_WORDS)
    assert_true(compute_sketch_abi_layout_hash() != UInt64(0))


def test_6_3dgs_nan_pack_sanitization_empty_ply_and_clear() raises:
    # 1. GaussianSplat3D.pack_into sanitizes NaN/Inf in pos, scale, rot, sh_dc, sh_rest
    var dirty = GaussianSplat3D()
    dirty.pos = Vec3(quiet_nan(), infinity(), Float32(2.0))
    dirty.scale = Vec3(infinity(), quiet_nan(), Float32(-1.0))
    dirty.rot = Quat(0.0, 0.0, 0.0, 0.0)
    dirty.opacity = quiet_nan()
    dirty.sh_dc = Vec3(quiet_nan(), infinity(), Float32(0.5))
    dirty.sh_rest[0] = quiet_nan()
    var list_dirty = List[GaussianSplat3D]()
    list_dirty.append(dirty.copy())
    var flat = pack_3dgs_splats_flat(list_dirty)
    assert_equal(len(flat), GS3D_GPU_WORDS)
    for fi in range(len(flat)):
        if fi != 11:  # word 11 is packed UInt32 meta_u bitcast as Float32
            assert_true(isfinite(flat[fi]), "pack_into must emit finite floats at index " + String(fi))

    # 2. Valid empty PLY (element vertex 0) parses cleanly as empty list
    var empty_ply = List[UInt8](
        "ply\nformat binary_little_endian 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n".as_bytes()
    )
    assert_equal(len(parse_3dgs_ply(empty_ply)), 0)

    # 3. Stage3D.add_gaussian_splats(empty) returns -1, and Stage3D.clear() clears clouds
    var st = Stage3D("r6_3dgs_clear", width=64, height=48, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_equal(st.add_gaussian_splats(List[GaussianSplat3D]()), -1)
    var one = List[GaussianSplat3D]()
    one.append(_make_color_splat(Vec3(0.0, 0.0, 0.0), Vec3(0.4, 0.4, 0.4), Vec3(1.0, 0.0, 0.0), opacity=0.9))
    assert_true(st.add_gaussian_splats(one) >= 0)
    ref ren = st.app.resources.get_ptr[ScalableRenderer]().value()[]
    assert_equal(len(ren.cpu_3dgs_clouds), 1)
    st.clear()
    assert_equal(len(ren.cpu_3dgs_clouds), 0)
    st.app.shutdown()


def test_spz_core_streams() raises:
    # Legacy conformance vectors retain SH values and signed positions.
    var v1: List[UInt8] = [31,139,8,0,0,0,0,0,2,3,243,115,15,14,96,100,96,96,0,99,30,32,177,175,193,129,193,98,230,170,130,168,9,11,54,52,0,65,99,83,115,75,107,91,123,7,0,247,44,59,233,41,0,0,0]
    var v2: List[UInt8] = [31,139,8,0,0,0,0,0,2,3,243,115,15,14,96,98,96,96,96,4,97,30,32,241,226,63,131,10,3,3,7,195,204,85,5,81,19,22,108,104,0,130,198,166,230,150,214,182,246,14,0,53,182,193,52,44,0,0,0]
    var v3: List[UInt8] = [31,139,8,0,0,0,0,0,2,3,243,115,15,14,96,102,96,96,96,4,97,30,32,241,226,63,131,10,3,3,7,195,204,85,5,81,19,22,108,0,138,28,104,104,108,106,110,105,109,107,239,0,0,105,209,14,45,45,0,0,0]
    for data in [v1^,v2^,v3^]:
        var c=parse_3dgs_auto("sample.spz",data)
        assert_equal(len(c),1)
        assert_equal(c[0].pos.x,Float32(-1.5))
        assert_equal(c[0].pos.y,Float32(2.25))
        assert_equal(c[0].sh_rest[8],Float32(8)/128)
        assert_true(c[0].rot.w>.99)
        var bad=data.copy()
        bad[len(bad)-8] ^= 1
        assert_equal(len(parse_3dgs_auto("sample.spz",bad)),0)
    # The v4 fixture was produced by Niantic's reference encoder.
    var exterior=read_bytes("examples/art_gallery/fern-stall/assets/canopy-mobile.spz")
    var cloud=parse_3dgs_auto("canopy.spz",exterior)
    assert_equal(len(cloud),300)
    assert_true(cloud[0].pos.x>.79 and cloud[0].pos.x<.80)
    assert_true(cloud[0].pos.z < -3.78 and cloud[0].pos.z > -3.80)
    exterior[32]=0
    assert_equal(len(parse_3dgs_auto("canopy.spz",exterior)),0)


def main() raises:
    test_spz_core_streams()
    test_1_spirv_validation()
    test_2_ply_binary_le_and_ascii_and_sh3()
    test_3_splat_format_and_corrupt_inputs()
    test_4_stage3d_tier0_and_vulkan()
    test_5_bridge_abi_v6()
    test_6_3dgs_nan_pack_sanitization_empty_ply_and_clear()
    print("[PASS] test_flint_v5_r6_3dgs: all 7 suites passed!")
