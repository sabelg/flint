"""Opaque-Box E2E Harness for R1: Pure-Mojo `.b3dm`, Draco, KHR_mesh_quantization, WebP & CESIUM_RTC."""
from std.collections import List
from std.math import abs, isfinite, sqrt
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.city_gis import (
    ecef_to_enu_dir,
    ecef_to_enu_pos,
    pack_b3dm,
    parse_b3dm_glb_payload,
)
from flint.assets.draco import decode_draco_mesh
from flint.assets.glb_native import parse_native_glb
from flint.assets.jpeg import decode_image_auto
from flint.assets.model import NativeMesh
from flint.assets.webp import decode_webp
from flint.core.math import Vec3
from flint.platform.os import read_bytes, write_bytes
from flint.sketch import Stage3D


def _parse_args() -> Tuple[String, String, String, String, String]:
    var tier = String("all")
    var flt = String("")
    var tmp_dir = String("/tmp")
    var vp8l_path = String("")
    var vp8l_alpha_path = String("")
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--tier" and i + 1 < len(args):
            tier = String(args[i + 1])
            i += 2
            continue
        elif a == "--filter" and i + 1 < len(args):
            flt = String(args[i + 1])
            i += 2
            continue
        elif a == "--tmp" and i + 1 < len(args):
            tmp_dir = String(args[i + 1])
            i += 2
            continue
        elif a == "--vp8l" and i + 1 < len(args):
            vp8l_path = String(args[i + 1])
            i += 2
            continue
        elif a == "--vp8l-alpha" and i + 1 < len(args):
            vp8l_alpha_path = String(args[i + 1])
            i += 2
            continue
        i += 1
    return (tier^, flt^, tmp_dir^, vp8l_path^, vp8l_alpha_path^)


def _should_run(cid: String, flt: String) -> Bool:
    if flt.byte_length() == 0:
        return True
    return cid.find(flt).or_else(-1) >= 0


def _append_u32_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


def _append_u16_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _append_i16_le(mut out: List[UInt8], v: Int):
    var u = v & 0xFFFF
    out.append(UInt8(u & 0xFF))
    out.append(UInt8((u >> 8) & 0xFF))


def _append_f32_le(mut out: List[UInt8], v: Float32):
    var copy = v
    var bits = Pointer(to=copy).unsafe_bitcast[UInt32]()[unsafe_offset=0]
    _append_u32_le(out, Int(bits))


def _wrap_glb(json_str: String, bin_data: List[UInt8]) -> List[UInt8]:
    var jb = List[UInt8](json_str.as_bytes())
    while len(jb) % 4 != 0:
        jb.append(UInt8(0x20))
    var bb = bin_data.copy()
    while len(bb) % 4 != 0:
        bb.append(UInt8(0x00))

    var has_bin = len(bb) > 0
    var total_len = 12 + 8 + len(jb) + (8 + len(bb) if has_bin else 0)
    var out = List[UInt8](capacity=total_len)
    _append_u32_le(out, 0x46546C67)  # "glTF"
    _append_u32_le(out, 2)
    _append_u32_le(out, total_len)
    _append_u32_le(out, len(jb))
    _append_u32_le(out, 0x4E4F534A)  # "JSON"
    for i in range(len(jb)):
        out.append(jb[i])
    if has_bin:
        _append_u32_le(out, len(bb))
        _append_u32_le(out, 0x004E4942)  # "BIN\0"
        for i in range(len(bb)):
            out.append(bb[i])
    return out^


def _assert_mesh_finite(m: NativeMesh) raises:
    for i in range(len(m.positions)):
        assert_true(isfinite(m.positions[i]), "non-finite vertex position")
    for i in range(len(m.normals)):
        assert_true(isfinite(m.normals[i]), "non-finite vertex normal")


def r1_t1_naka713_draco_webp_no_ext() raises:
    var data = read_bytes("tests/fixtures/yokohama/b3dm/naka_data713.b3dm")
    assert_true(len(data) > 1000, "missing tests/fixtures/yokohama/b3dm/naka_data713.b3dm")
    var res = parse_b3dm_glb_payload(data, "tests/fixtures/yokohama/b3dm/naka_data713.b3dm")
    assert_true(res[0], "parse_b3dm_glb_payload failed on naka_data713.b3dm")
    ref mdl = res[1]
    assert_true(len(mdl.meshes) >= 1, "expected >= 1 decoded mesh")
    var total_verts = 0
    var total_tris = 0
    for mi in range(len(mdl.meshes)):
        _assert_mesh_finite(mdl.meshes[mi])
        total_verts += mdl.meshes[mi].vertex_count()
        total_tris += mdl.meshes[mi].triangle_count()
    assert_true(total_verts > 0, "expected non-zero vertices from Draco .b3dm")
    assert_true(total_tris > 0, "expected non-zero triangles from Draco .b3dm")
    assert_true(len(mdl.textures) >= 1, "expected decoded WebP texture in naka_data713.b3dm")
    ref tex = mdl.textures[0]
    assert_true(tex.width > 0 and tex.height > 0, "decoded WebP texture has invalid dims")
    assert_equal(len(tex.pixels), tex.width * tex.height)
    var first_px = tex.pixels[0]
    var has_variance = False
    for pi in range(len(tex.pixels)):
        if tex.pixels[pi] != first_px:
            has_variance = True
            break
    assert_true(has_variance, "decoded VP8 WebP texture pixels are completely uniform")


def r1_t1_vp8l_lossless_webp(vp8l_path: String) raises:
    assert_true(vp8l_path.byte_length() > 0, "missing --vp8l path")
    var raw = read_bytes(vp8l_path)
    assert_true(len(raw) > 20, "failed to read synthetic VP8L WebP")
    var img = decode_webp(raw)
    assert_true(img.valid, "decode_webp failed on VP8L")
    assert_equal(img.width, 16)
    assert_equal(img.height, 16)
    assert_equal(len(img.pixels), 256)

    var auto_img = decode_image_auto(raw)
    assert_true(auto_img.valid, "decode_image_auto failed on VP8L")
    assert_equal(auto_img.width, 16)
    assert_equal(auto_img.height, 16)

    var first = img.pixels[0]
    var diff_count = 0
    for i in range(len(img.pixels)):
        if img.pixels[i] != first:
            diff_count += 1
    assert_true(diff_count > 16, "VP8L checkerboard should have distinct pixel colors")


def r1_t1_cesium_rtc_ecef_enu() raises:
    var o_lat = 35.4549
    var o_lon = 139.6314
    var o_alt = 0.0
    var rtc_x = -3962899.335032555
    var rtc_y = 3369308.540492372
    var rtc_z = 3678748.2850705916

    var p_enu = ecef_to_enu_pos(rtc_x, rtc_y, rtc_z, o_lat, o_lon, o_alt)
    assert_true(isfinite(p_enu.x) and isfinite(p_enu.y) and isfinite(p_enu.z))
    assert_true(abs(p_enu.x) < Float32(10000.0) and abs(p_enu.z) < Float32(10000.0))

    var d_enu = ecef_to_enu_dir(0.0, 0.0, 1.0, o_lat, o_lon)
    var d_len = sqrt(d_enu.x * d_enu.x + d_enu.y * d_enu.y + d_enu.z * d_enu.z)
    assert_true(isfinite(d_len) and abs(d_len - Float32(1.0)) < Float32(1e-3))

    # Synthetic CESIUM_RTC GLB inside .b3dm with glTF Y-up local triangle
    var bin = List[UInt8]()
    _append_f32_le(bin, 0.0); _append_f32_le(bin, 0.0); _append_f32_le(bin, 0.0)
    _append_f32_le(bin, 10.0); _append_f32_le(bin, 0.0); _append_f32_le(bin, 0.0)
    _append_f32_le(bin, 0.0); _append_f32_le(bin, 20.0); _append_f32_le(bin, 5.0)
    _append_u16_le(bin, 0); _append_u16_le(bin, 1); _append_u16_le(bin, 2)
    _append_u16_le(bin, 0)
    var json_str = (
        '{"asset":{"version":"2.0"},'
        '"extensionsUsed":["CESIUM_RTC"],"extensionsRequired":["CESIUM_RTC"],'
        '"extensions":{"CESIUM_RTC":{"center":[-3962899.335032555,3369308.540492372,3678748.2850705916]}},'
        '"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},'
        '{"buffer":0,"byteOffset":36,"byteLength":6,"target":34963}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[10,20,5]},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0}],"scene":0,"scenes":[{"nodes":[0]}]}'
    )
    var glb = _wrap_glb(json_str, bin)
    var b3dm = pack_b3dm(glb, '{"BATCH_LENGTH":0,"RTC_CENTER":[-3962899.335032555,3369308.540492372,3678748.2850705916]}')
    var parsed = parse_b3dm_glb_payload(b3dm, "synthetic_rtc.b3dm")
    assert_true(parsed[0], "parse_b3dm_glb_payload failed on CESIUM_RTC tile")
    assert_equal(len(parsed[1].meshes), 1)
    ref rtc_mesh = parsed[1].meshes[0]
    _assert_mesh_finite(rtc_mesh)
    assert_equal(rtc_mesh.vertex_count(), 3)
    # Must NOT have raw ~6.37e6 Earth-radius coordinates
    for k in range(len(rtc_mesh.positions)):
        assert_true(abs(rtc_mesh.positions[k]) < Float32(1.0e5), "ENU pos out of local range")
    # Verify glTF (x, -z, y) -> ECEF -> ENU axis mapping via translation-invariant edge deltas
    var v0 = Vec3(rtc_mesh.positions[0], rtc_mesh.positions[1], rtc_mesh.positions[2])
    var v1 = Vec3(rtc_mesh.positions[3], rtc_mesh.positions[4], rtc_mesh.positions[5])
    var v2 = Vec3(rtc_mesh.positions[6], rtc_mesh.positions[7], rtc_mesh.positions[8])
    assert_true(
        abs((v1 - v0).length() - Float32(10.0)) < Float32(0.05),
        "glTF +X edge did not preserve 10m metric scale",
    )
    var e1 = (v1 - v0).normalized()
    var e2 = (v2 - v0).normalized()
    var exp_e1 = ecef_to_enu_dir(10.0, 0.0, 0.0, o_lat, o_lon)
    var exp_e2 = ecef_to_enu_dir(0.0, -5.0, 20.0, o_lat, o_lon)
    assert_true(
        abs(e1.x - exp_e1.x) < Float32(0.05)
        and abs(e1.y - exp_e1.y) < Float32(0.05)
        and abs(e1.z - exp_e1.z) < Float32(0.05),
        "glTF +X edge did not map via (x,-z,y) to expected ENU direction",
    )
    assert_true(
        abs(e2.x - exp_e2.x) < Float32(0.05)
        and abs(e2.y - exp_e2.y) < Float32(0.05)
        and abs(e2.z - exp_e2.z) < Float32(0.05),
        "glTF (0,20,5) edge did not map via (x,-z,y) to ECEF (0,-5,20) ENU direction",
    )


def r1_t1_khr_mesh_quantization_and_stage3d_load_model(tmp_dir: String) raises:
    var bin = List[UInt8]()
    # 3 vertices x 8 bytes (Int16x3 normalized + 2B pad, byteStride=8) = 24 bytes
    _append_i16_le(bin, 0); _append_i16_le(bin, 0); _append_i16_le(bin, 0); _append_i16_le(bin, 0)
    _append_i16_le(bin, 32767); _append_i16_le(bin, 0); _append_i16_le(bin, 0); _append_i16_le(bin, 0)
    _append_i16_le(bin, 0); _append_i16_le(bin, 32767); _append_i16_le(bin, 0); _append_i16_le(bin, 0)
    # 3 UInt16 indices = 6 bytes (+ 2B pad = 8 bytes)
    _append_u16_le(bin, 0); _append_u16_le(bin, 1); _append_u16_le(bin, 2); _append_u16_le(bin, 0)

    var json_str = (
        '{"asset":{"version":"2.0"},'
        '"extensionsUsed":["KHR_mesh_quantization"],'
        '"extensionsRequired":["KHR_mesh_quantization"],'
        '"buffers":[{"byteLength":32}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":24,"byteStride":8,"target":34962},'
        '{"buffer":0,"byteOffset":24,"byteLength":6,"target":34963}],'
        '"accessors":[{"bufferView":0,"componentType":5122,"normalized":true,"count":3,"type":"VEC3","min":[0,0,0],"max":[32767,32767,0]},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0}],"scene":0,"scenes":[{"nodes":[0]}]}'
    )
    var glb = _wrap_glb(json_str, bin)
    var mdl = parse_native_glb(glb, "quant.glb")
    assert_equal(len(mdl.meshes), 1)
    assert_equal(mdl.meshes[0].vertex_count(), 3)
    assert_equal(mdl.meshes[0].triangle_count(), 1)
    _assert_mesh_finite(mdl.meshes[0])
    # Normalized SHORT 32767 -> ~1.0
    assert_true(abs(mdl.meshes[0].positions[3] - Float32(1.0)) < Float32(1e-3))

    var b3dm = pack_b3dm(glb)
    var b3dm_path = tmp_dir + "/quant_tile.b3dm"
    assert_true(write_bytes(b3dm_path, b3dm), "failed to write quant_tile.b3dm")
    var stage = Stage3D("R1 KHR Quant B3DM", width=128, height=96, headless=True)
    var root = stage.load_model(b3dm_path)
    assert_true(root >= 0, "Stage3D.load_model failed on .b3dm")
    assert_true(len(stage.children(root)) >= 1, "Stage3D.load_model created no node children")
    assert_equal(stage.load_model(tmp_dir + "/nonexistent_tile.b3dm"), -1)
    stage.frame_all()
    var cap = stage.capture_pixels()
    assert_true(cap[0], "Stage3D.capture_pixels failed after loading .b3dm")
    assert_equal(cap[2], 128)
    assert_equal(cap[3], 96)
    assert_equal(len(cap[1]), 128 * 96)


def r1_t2_large_nishi_data7_finite() raises:
    var data = read_bytes("tests/fixtures/yokohama/b3dm/nishi_data7.b3dm")
    assert_true(len(data) > 1000000, "missing tests/fixtures/yokohama/b3dm/nishi_data7.b3dm")
    var res = parse_b3dm_glb_payload(data, "tests/fixtures/yokohama/b3dm/nishi_data7.b3dm")
    assert_true(res[0], "parse_b3dm_glb_payload failed on nishi_data7.b3dm")
    ref mdl = res[1]
    assert_true(len(mdl.meshes) >= 1)
    var total_tris = 0
    for mi in range(len(mdl.meshes)):
        _assert_mesh_finite(mdl.meshes[mi])
        total_tris += mdl.meshes[mi].triangle_count()
    assert_true(total_tris > 100, "expected substantial geometry from nishi_data7.b3dm")
    assert_true(len(mdl.textures) >= 1, "expected WebP textures in nishi_data7.b3dm")


def r1_t2_vp8l_alpha_odd_dims(vp8l_alpha_path: String) raises:
    assert_true(vp8l_alpha_path.byte_length() > 0, "missing --vp8l-alpha path")
    var raw = read_bytes(vp8l_alpha_path)
    var img = decode_webp(raw)
    assert_true(img.valid, "decode_webp failed on odd-dim alpha VP8L")
    assert_equal(img.width, 7)
    assert_equal(img.height, 5)
    assert_equal(len(img.pixels), 35)
    var saw_semi = False
    var saw_opaque = False
    for i in range(len(img.pixels)):
        var a = Int((img.pixels[i] >> 24) & 0xFF)
        if a < 200:
            saw_semi = True
        if a >= 250:
            saw_opaque = True
    assert_true(saw_semi and saw_opaque, "expected both semi-transparent and opaque alpha pixels")


def r1_t2_cesium_rtc_pole_antimeridian() raises:
    # North Pole (90, 0), South Pole (-90, 0), Antimeridian (0, 180)
    var np = ecef_to_enu_pos(0.0, 0.0, 6356752.314245, 90.0, 0.0, 0.0)
    assert_true(isfinite(np.x) and isfinite(np.y) and isfinite(np.z))
    var sp = ecef_to_enu_pos(0.0, 0.0, -6356752.314245, -90.0, 0.0, 0.0)
    assert_true(isfinite(sp.x) and isfinite(sp.y) and isfinite(sp.z))
    var am = ecef_to_enu_pos(-6378137.0, 0.0, 0.0, 0.0, 180.0, 0.0)
    assert_true(isfinite(am.x) and isfinite(am.y) and isfinite(am.z))
    assert_true(abs(am.x) < Float32(1.0) and abs(am.y) < Float32(1.0) and abs(am.z) < Float32(1.0))

    var d = ecef_to_enu_dir(0.57735027, 0.57735027, 0.57735027, 0.0, 180.0)
    var dl = sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
    assert_true(isfinite(dl) and abs(dl - Float32(1.0)) < Float32(1e-3))


def r1_t2_corrupt_truncated_b3dm_graceful() raises:
    var empty_b = List[UInt8]()
    var r0 = parse_b3dm_glb_payload(empty_b, "empty.b3dm")
    assert_false(r0[0])

    var bad_magic = List[UInt8](length=40, fill=0x78)
    var r1 = parse_b3dm_glb_payload(bad_magic, "bad_magic.b3dm")
    assert_false(r1[0])

    # Truncated Draco payload
    var draco_bad = List[UInt8](length=12, fill=0x44)
    var dr = decode_draco_mesh(draco_bad)
    assert_false(dr[0], "corrupt Draco bytes must fail gracefully")


def r1_t2_corrupt_webp_and_unsupported_ext_reject() raises:
    var bad_webp = List[UInt8]("RIFFxxxxWEBP".as_bytes())
    var img = decode_webp(bad_webp)
    assert_false(img.valid, "corrupt WebP must return valid=False")

    var bin = List[UInt8]()
    _append_f32_le(bin, 0.0); _append_f32_le(bin, 0.0); _append_f32_le(bin, 0.0)
    var json_str = (
        '{"asset":{"version":"2.0"},'
        '"extensionsUsed":["EXT_unknown_future_extension"],'
        '"extensionsRequired":["EXT_unknown_future_extension"],'
        '"buffers":[{"byteLength":12}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":12}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}'
    )
    var glb = _wrap_glb(json_str, bin)
    var mdl = parse_native_glb(glb, "unsupported.glb")
    assert_equal(len(mdl.meshes), 0)


def main() raises:
    var args = _parse_args()
    var tier = args[0]
    var flt = args[1]
    var tmp_dir = args[2]
    var vp8l_path = args[3]
    var vp8l_alpha_path = args[4]

    var passed = 0
    var failed = 0

    if tier == "1" or tier == "all":
        if _should_run("r1_t1_naka713_draco_webp_no_ext", flt):
            try:
                r1_t1_naka713_draco_webp_no_ext()
                print("[PASS] r1_t1_naka713_draco_webp_no_ext")
                passed += 1
            except e:
                print("[FAIL] r1_t1_naka713_draco_webp_no_ext: " + String(e))
                failed += 1
        if _should_run("r1_t1_vp8l_lossless_webp", flt):
            try:
                r1_t1_vp8l_lossless_webp(vp8l_path)
                print("[PASS] r1_t1_vp8l_lossless_webp")
                passed += 1
            except e:
                print("[FAIL] r1_t1_vp8l_lossless_webp: " + String(e))
                failed += 1
        if _should_run("r1_t1_cesium_rtc_ecef_enu", flt):
            try:
                r1_t1_cesium_rtc_ecef_enu()
                print("[PASS] r1_t1_cesium_rtc_ecef_enu")
                passed += 1
            except e:
                print("[FAIL] r1_t1_cesium_rtc_ecef_enu: " + String(e))
                failed += 1
        if _should_run("r1_t1_khr_mesh_quantization_and_stage3d_load_model", flt):
            try:
                r1_t1_khr_mesh_quantization_and_stage3d_load_model(tmp_dir)
                print("[PASS] r1_t1_khr_mesh_quantization_and_stage3d_load_model")
                passed += 1
            except e:
                print("[FAIL] r1_t1_khr_mesh_quantization_and_stage3d_load_model: " + String(e))
                failed += 1

    if tier == "2" or tier == "all":
        if _should_run("r1_t2_large_nishi_data7_finite", flt):
            try:
                r1_t2_large_nishi_data7_finite()
                print("[PASS] r1_t2_large_nishi_data7_finite")
                passed += 1
            except e:
                print("[FAIL] r1_t2_large_nishi_data7_finite: " + String(e))
                failed += 1
        if _should_run("r1_t2_vp8l_alpha_odd_dims", flt):
            try:
                r1_t2_vp8l_alpha_odd_dims(vp8l_alpha_path)
                print("[PASS] r1_t2_vp8l_alpha_odd_dims")
                passed += 1
            except e:
                print("[FAIL] r1_t2_vp8l_alpha_odd_dims: " + String(e))
                failed += 1
        if _should_run("r1_t2_cesium_rtc_pole_antimeridian", flt):
            try:
                r1_t2_cesium_rtc_pole_antimeridian()
                print("[PASS] r1_t2_cesium_rtc_pole_antimeridian")
                passed += 1
            except e:
                print("[FAIL] r1_t2_cesium_rtc_pole_antimeridian: " + String(e))
                failed += 1
        if _should_run("r1_t2_corrupt_truncated_b3dm_graceful", flt):
            try:
                r1_t2_corrupt_truncated_b3dm_graceful()
                print("[PASS] r1_t2_corrupt_truncated_b3dm_graceful")
                passed += 1
            except e:
                print("[FAIL] r1_t2_corrupt_truncated_b3dm_graceful: " + String(e))
                failed += 1
        if _should_run("r1_t2_corrupt_webp_and_unsupported_ext_reject", flt):
            try:
                r1_t2_corrupt_webp_and_unsupported_ext_reject()
                print("[PASS] r1_t2_corrupt_webp_and_unsupported_ext_reject")
                passed += 1
            except e:
                print("[FAIL] r1_t2_corrupt_webp_and_unsupported_ext_reject: " + String(e))
                failed += 1

    print("[SUMMARY] " + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error("harness_r1_b3dm failed")
