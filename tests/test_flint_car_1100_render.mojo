"""Track 3 Verification Suite — 1,100-Part Ferrari GT B-Rep Assembly Benchmark + Zero-Blender Automotive Studio Ray-Traced PNG (`tests/test_flint_car_1100_render.mojo`)."""

from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns

from flint.platform.os import read_bytes
from flint.procedural.cad_car_studio_render import (
    CAR_TRACK_M,
    CAR_WHEELBASE_M,
    CarAssembly1100,
    build_full_car_1100_assembly,
    export_car_assembly_glb,
    export_car_assembly_step_ap242,
    render_automotive_studio_v6,
    run_car_1100_broadphase_benchmark,
)


def _count_substr(haystack: String, needle: String) -> Int:
    var h = haystack.as_bytes()
    var n = needle.as_bytes()
    var hl = len(h)
    var nl = len(n)
    if nl == 0 or nl > hl:
        return 0
    var cnt = 0
    var i = 0
    while i <= hl - nl:
        var matched = True
        for j in range(nl):
            if h[i + j] != n[j]:
                matched = False
                break
        if matched:
            cnt += 1
            i += nl
        else:
            i += 1
    return cnt


def _read_u32_le(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off + 0])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


def main() raises:
    print("=========================================================================")
    print("Track 3: 1,100-Part Ferrari GT Assembly + Zero-Blender Studio PBR Render")
    print("=========================================================================")

    # -------------------------------------------------------------------------
    # Test 1: 1,100-Part Full-Car TrimmedBRepAssembly Build & Watertight Audit
    # -------------------------------------------------------------------------
    var assy: CarAssembly1100 = build_full_car_1100_assembly()
    assert_equal(len(assy.materials), 10)
    assert_equal(len(assy.templates), 16)
    assert_equal(len(assy.instances), 1100)
    assert_equal(assy.wheel_corner_count, 128)
    assert_equal(assy.exterior_count, 240)
    assert_equal(assy.powertrain_count, 320)
    assert_equal(assy.chassis_count, 220)
    assert_equal(assy.fastener_count, 192)
    assert_equal(
        assy.wheel_corner_count
        + assy.exterior_count
        + assy.powertrain_count
        + assy.chassis_count
        + assy.fastener_count,
        1100,
    )
    assert_equal(assy.valid_solids, 1100)
    assert_equal(assy.open_edges, 0)
    assert_equal(assy.non_manifold, 0)
    assert_true(assy.total_triangles > 100000, "instanced car should exceed 100k total triangles")
    assert_true(assy.total_volume > 0.1, "assembly total solid volume must be positive")

    # Verify exact FL/FR/RL/RR wheel positions match 2.65 m wheelbase & 1.66 m track
    var fl_pos = assy.instances[0].pos
    var fr_pos = assy.instances[32].pos
    var rl_pos = assy.instances[64].pos
    var rr_pos = assy.instances[96].pos
    var wb = fl_pos.x - rl_pos.x
    var trk = fl_pos.y - fr_pos.y
    assert_true(abs(wb - CAR_WHEELBASE_M) < 1.0e-9, "exact 2.65 m wheelbase")
    assert_true(abs(trk - CAR_TRACK_M) < 1.0e-9, "exact 1.66 m track")
    assert_true(abs((fr_pos.x - rr_pos.x) - CAR_WHEELBASE_M) < 1.0e-9, "right-side wheelbase")

    print(
        "[PASS] Test 1: 1,100-Part Ferrari GT Assembly | valid=", assy.valid_solids, "/1100",
        " | open_edges=", assy.open_edges,
        " | non_manifold=", assy.non_manifold,
        " | templates=", len(assy.templates),
        " | instanced_tris=", assy.total_triangles,
        " | subassemblies=128+240+320+220+192",
        " | build_ms=", assy.build_ms,
    )

    # -------------------------------------------------------------------------
    # Test 2: MAX 26.8 GPU 30-Bit Morton LBVH Broadphase across 604,450 Pairs
    # -------------------------------------------------------------------------
    var bp = run_car_1100_broadphase_benchmark(assy)
    assert_equal(bp.n_boxes, 1100)
    assert_equal(bp.total_tested_pairs, 604450)
    assert_true(bp.used_gpu, "MAX 26.8 GPU Morton LBVH broadphase must run on GPU")
    assert_equal(bp.mismatches, 0)
    assert_equal(bp.gpu_pairs, bp.cpu_pairs)
    assert_true(bp.gpu_pairs > 500, "1,100-part assembled car must have mating/adjacent AABB overlaps")

    print(
        "[PASS] Test 2: MAX 26.8 GPU Morton LBVH Broadphase | boxes=", bp.n_boxes,
        " | tested_pairs=", bp.total_tested_pairs,
        " | used_gpu=", bp.used_gpu,
        " | gpu_pairs=", bp.gpu_pairs,
        " | cpu_pairs=", bp.cpu_pairs,
        " | mismatches=", bp.mismatches,
        " | gpu_ms=", bp.gpu_ms,
        " | cpu_ms=", bp.cpu_ms,
    )

    # -------------------------------------------------------------------------
    # Test 3: Instanced AP242 STEP (MAPPED_ITEM + NAUO) & Instanced glTF 2.0 GLB
    # -------------------------------------------------------------------------
    var t_stp0 = perf_counter_ns()
    var step_doc = export_car_assembly_step_ap242(assy)
    var step_ms = Float64(perf_counter_ns() - t_stp0) / 1_000_000.0
    var step_bytes = step_doc.byte_length()
    var n_msb = _count_substr(step_doc, "MANIFOLD_SOLID_BREP(")
    var n_rmap = _count_substr(step_doc, "REPRESENTATION_MAP(")
    var n_mapped = _count_substr(step_doc, "MAPPED_ITEM(")
    var n_nauo = _count_substr(step_doc, "NEXT_ASSEMBLY_USAGE_OCCURRENCE(")
    var n_styled = _count_substr(step_doc, "STYLED_ITEM(")
    assert_true(step_doc.startswith("ISO-10303-21;"), "STEP must start with ISO-10303-21;")
    assert_equal(n_msb, 16)
    assert_equal(n_rmap, 16)
    assert_equal(n_mapped, 1100)
    assert_equal(n_nauo, 1100)
    assert_equal(n_styled, 1100)

    var t_glb0 = perf_counter_ns()
    var glb_bytes = export_car_assembly_glb(assy)
    var glb_ms = Float64(perf_counter_ns() - t_glb0) / 1_000_000.0
    assert_true(len(glb_bytes) > 100000, "GLB must contain full geometry + 1,100 nodes")
    assert_equal(_read_u32_le(glb_bytes, 0), UInt32(0x46546C67))  # "glTF"
    assert_equal(_read_u32_le(glb_bytes, 4), UInt32(2))           # version 2
    assert_equal(Int(_read_u32_le(glb_bytes, 8)), len(glb_bytes))
    var json_len = Int(_read_u32_le(glb_bytes, 12))
    assert_equal(_read_u32_le(glb_bytes, 16), UInt32(0x4E4F534A))  # "JSON"
    var bin_hdr_off = 20 + json_len
    assert_equal(_read_u32_le(glb_bytes, bin_hdr_off + 4), UInt32(0x004E4942))  # "BIN\0"
    var json_slice = List[UInt8](capacity=json_len)
    for i in range(json_len):
        json_slice.append(glb_bytes[20 + i])
    var json_str = String(unsafe_from_utf8=json_slice)
    var n_glb_nodes = _count_substr(json_str, '"mesh":')
    assert_equal(n_glb_nodes, 1100)
    assert_true(_count_substr(json_str, "KHR_materials_clearcoat") >= 10, "clearcoat extension on materials")

    print(
        "[PASS] Test 3: Instanced STEP AP242 & GLB 2.0 Export",
        " | STEP_KB=", Float64(step_bytes) / 1024.0,
        " (MSB=", n_msb, ", MAPPED_ITEM=", n_mapped, ", NAUO=", n_nauo, ", STYLED=", n_styled, ", ms=", step_ms, ")",
        " | GLB_KB=", Float64(len(glb_bytes)) / 1024.0,
        " (nodes=", n_glb_nodes, ", ms=", glb_ms, ")",
    )

    # -------------------------------------------------------------------------
    # Test 4: Zero-Blender Automotive PBR GPU Bake + BVH Studio Ray-Traced PNG
    # -------------------------------------------------------------------------
    var out_png = "build/flint_car_corner_studio.png"
    var ren = render_automotive_studio_v6(assy, out_png, 640, 400)
    assert_true(ren.write_ok, "Studio PNG must be written cleanly")
    assert_true(ren.used_gpu_pbr, "Automotive PBR microstructure bake must run on MAX 26.8 GPU")
    assert_equal(ren.width, 640)
    assert_equal(ren.height, 400)
    assert_equal(ren.nan_count, 0)
    assert_true(ren.triangle_count > 4000, "32-part Front Corner BVH must contain detailed B-Rep tris")
    assert_true(ren.std_dev_luma > 15.0, "Studio render must have rich non-blank contrast (std_dev > 15)")
    assert_true(ren.red_caliper_pixels > 500, "Red Brembo caliper / Rosso Corsa fender must be visible")
    assert_true(ren.bright_highlight_pixels > 500, "Bright wheel & clearcoat studio highlights must be visible")
    assert_true(ren.floor_shadow_pixels > 500, "Studio cyclorama floor contact shadow must be visible")

    # Verify exact PNG file signature on disk
    var disk_png = read_bytes(out_png)
    assert_true(len(disk_png) > 50000, "Written 640x400 PNG must be non-trivial on disk")
    assert_equal(Int(disk_png[0]), 137)
    assert_equal(Int(disk_png[1]), 80)   # 'P'
    assert_equal(Int(disk_png[2]), 78)   # 'N'
    assert_equal(Int(disk_png[3]), 71)   # 'G'
    assert_equal(Int(disk_png[4]), 13)
    assert_equal(Int(disk_png[5]), 10)
    assert_equal(Int(disk_png[6]), 26)
    assert_equal(Int(disk_png[7]), 10)

    print(
        "[PASS] Test 4: Zero-Blender Studio PBR Render (", out_png, ")",
        " | 640x400 | parts=", ren.corner_parts,
        " | tris=", ren.triangle_count,
        " | bvh_nodes=", ren.bvh_nodes,
        " | gpu_pbr=", ren.used_gpu_pbr,
        " | bake_ms=", ren.bake_ms,
        " | bvh_ms=", ren.bvh_ms,
        " | render_ms=", ren.render_ms,
        " | mean_luma=", ren.mean_luma,
        " | std_dev=", ren.std_dev_luma,
        " | red_px=", ren.red_caliper_pixels,
        " | highlight_px=", ren.bright_highlight_pixels,
        " | shadow_px=", ren.floor_shadow_pixels,
        " | nan=", ren.nan_count,
        " | png_KB=", Float64(len(disk_png)) / 1024.0,
    )
    print("ALL 4 TRACK-3 TESTS PASSED!")
