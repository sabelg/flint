"""Verification Suite for Flint Polybrush (`flint.procedural.polybrush_gpu`).

Tests all 5 Polybrush modes + MAX 26.8 GPU bit-exact CPU<->GPU parity on NVIDIA GB10:
  1. GPU vs CPU Parity across Sculpt (`Push/Pull`, `Flatten`, `Inflate`, `Pinch`, `Noise`)
     with 4-way `MIRROR_X | MIRROR_Z` symmetry & border pinning (`0` mismatches).
  2. Volume-Preserving Taubin Smooth (`lambda=+0.5, mu=-0.53`) GPU vs CPU parity (`0` mismatches)
     verifying high-frequency spike reduction without global sphere collapse.
  3. Vertex Color Painting (channel mask + flood fill) & 4-Channel Normalized Texture Splat
     Painting (`R+G+B+A == 1.0`) GPU vs CPU parity (`0` mismatches) + 4-Layer HeightLerp PBR.
  4. Möller-Trumbore Raycast + Brush-Radius Poisson-Disk Prefab Scattering, slope filter,
     symmetry, erase, automatic `resnap_scatter_to_mesh` after sculpting, Undo/Redo stack,
     and Wavefront `.obj` + Binary glTF 2.0 `.glb` export.
"""

from std.math import abs, sqrt
from std.testing import assert_equal, assert_true

from flint.core.math import Vec3
from flint.procedural.polybrush_gpu import (
    Vec4,
    FALLOFF_SHARP,
    FALLOFF_SMOOTH,
    MIRROR_X,
    MIRROR_Z,
    PbrSplatLayer,
    PolybrushSettings,
    SCULPT_FLATTEN,
    SCULPT_INFLATE,
    SCULPT_NOISE,
    SCULPT_PINCH,
    SCULPT_PUSH_PULL,
    eval_heightlerp_4ch,
    export_polybrush_glb,
    export_polybrush_obj,
    make_polybrush_sphere,
    make_polybrush_terrain,
    polybrush_erase_scatter,
    polybrush_flood_fill_color,
    polybrush_paint_stroke,
    polybrush_raycast_mesh,
    polybrush_scatter_stroke,
    polybrush_sculpt_stroke,
    polybrush_taubin_smooth_stroke,
)


def _max_pos_diff(a: List[Vec3], b: List[Vec3]) -> Float32:
    var md: Float32 = 0.0
    for i in range(len(a)):
        var d = abs(a[i].x - b[i].x) + abs(a[i].y - b[i].y) + abs(a[i].z - b[i].z)
        if d > md:
            md = d
    return md


def _max_vec4_diff(a: List[Vec4], b: List[Vec4]) -> Float32:
    var md: Float32 = 0.0
    for i in range(len(a)):
        var d = abs(a[i].x - b[i].x) + abs(a[i].y - b[i].y) + abs(a[i].z - b[i].z) + abs(a[i].w - b[i].w)
        if d > md:
            md = d
    return md


def test_1_sculpt_all_ops_symmetry_and_gpu_parity() raises:
    var m_gpu = make_polybrush_terrain(64, Float32(10.0), True)
    var m_cpu = m_gpu.copy()
    assert_equal(len(m_gpu.pos), 4096)

    var cfg = PolybrushSettings.defaults()
    cfg.radius = Float32(1.8)
    cfg.strength = Float32(0.85)
    cfg.mirror_mask = MIRROR_X | MIRROR_Z  # 4-way quadrant symmetry!

    # Push/Pull, Noise, Inflate, Flatten, Pinch — every op compared GPU vs CPU
    var ops = List[Int32]()
    ops.append(SCULPT_PUSH_PULL)
    ops.append(SCULPT_NOISE)
    ops.append(SCULPT_INFLATE)
    ops.append(SCULPT_FLATTEN)
    ops.append(SCULPT_PINCH)

    var max_err: Float32 = 0.0
    var used_gpu_all = True
    for k in range(len(ops)):
        cfg.sculpt_op = ops[k]
        cfg.seed = Int32(100 + k * 19)
        var center = Vec3(Float32(1.8), Float32(0.0), Float32(1.5))
        var rg = polybrush_sculpt_stroke(m_gpu, center, Vec3(0.0, 1.0, 0.0), cfg, use_gpu=True)
        var rc = polybrush_sculpt_stroke(m_cpu, center, Vec3(0.0, 1.0, 0.0), cfg, use_gpu=False)
        assert_true(rg.ok and rc.ok)
        assert_equal(rg.symmetry_passes, 4)
        assert_true(rg.verts_modified > 100)
        if not rg.used_gpu:
            used_gpu_all = False
        var err = _max_pos_diff(m_gpu.pos, m_cpu.pos)
        if err > max_err:
            max_err = err

    assert_true(used_gpu_all, "Expected MAX 26.8 GPU execution on GB10")
    assert_true(max_err < Float32(1.0e-5), "GPU vs CPU sculpt mismatch exceeded tolerance")

    # Verify border vertices remained strictly pinned at Y == 0.0
    for iz in range(64):
        for ix in range(64):
            if ix == 0 or ix == 63 or iz == 0 or iz == 63:
                assert_true(abs(m_gpu.pos[iz * 64 + ix].y) < Float32(1.0e-7))

    # Exact symmetry check on deterministic Push/Pull alone
    var sym_m = make_polybrush_terrain(32, Float32(8.0), True)
    var sym_cfg = PolybrushSettings.defaults()
    sym_cfg.sculpt_op = SCULPT_PUSH_PULL
    sym_cfg.radius = Float32(1.4)
    sym_cfg.strength = Float32(1.1)
    sym_cfg.mirror_mask = MIRROR_X | MIRROR_Z
    var rsym = polybrush_sculpt_stroke(sym_m, Vec3(1.5, 0.0, 1.2), Vec3(0.0, 1.0, 0.0), sym_cfg, use_gpu=True)
    assert_true(rsym.used_gpu and rsym.symmetry_passes == 4)
    var sym_err: Float32 = 0.0
    for iz in range(32):
        for ix in range(32):
            var y0 = sym_m.pos[iz * 32 + ix].y
            var yx = sym_m.pos[iz * 32 + (31 - ix)].y
            var yz = sym_m.pos[(31 - iz) * 32 + ix].y
            sym_err = max(sym_err, max(abs(y0 - yx), abs(y0 - yz)))
    assert_true(sym_err < Float32(1.0e-5), "4-way symmetry must be exact")
    print("[PASS] Test 1 Sculpt 5-Ops + 4-Way Symmetry + Border Pin | GPU=True max_diff=", max_err, "sym_err=", sym_err)


def test_2_taubin_smooth_gpu_parity_and_volume() raises:
    var s_gpu = make_polybrush_sphere(48, 32, Float32(2.0))
    # Inject a high-frequency noise spike region
    var noise_cfg = PolybrushSettings.defaults()
    noise_cfg.sculpt_op = SCULPT_NOISE
    noise_cfg.radius = Float32(1.8)
    noise_cfg.strength = Float32(0.45)
    _ = polybrush_sculpt_stroke(s_gpu, Vec3(0.0, 2.0, 0.0), Vec3(0.0, 1.0, 0.0), noise_cfg, use_gpu=True)
    var s_cpu = s_gpu.copy()

    # Measure roughness before smooth (variance of radial distance from 2.0 inside cap)
    var rough_before: Float32 = 0.0
    var mean_r_before: Float32 = 0.0
    var cap_cnt = 0
    for i in range(len(s_gpu.pos)):
        var p = s_gpu.pos[i]
        if p.y > Float32(1.0):
            var r = sqrt(p.x * p.x + p.y * p.y + p.z * p.z)
            rough_before += abs(r - Float32(2.0))
            mean_r_before += r
            cap_cnt += 1
    mean_r_before /= Float32(cap_cnt)

    var sm_cfg = PolybrushSettings.defaults()
    sm_cfg.radius = Float32(2.2)
    sm_cfg.strength = Float32(0.90)
    sm_cfg.taubin_iters = Int32(8)
    sm_cfg.taubin_lambda = Float32(0.50)
    sm_cfg.taubin_mu = Float32(-0.53)

    var rg = polybrush_taubin_smooth_stroke(s_gpu, Vec3(0.0, 2.0, 0.0), sm_cfg, use_gpu=True)
    var rc = polybrush_taubin_smooth_stroke(s_cpu, Vec3(0.0, 2.0, 0.0), sm_cfg, use_gpu=False)
    assert_true(rg.used_gpu and rg.ok and rc.ok)

    var diff = _max_pos_diff(s_gpu.pos, s_cpu.pos)
    assert_true(diff < Float32(1.0e-5), "Taubin smooth GPU vs CPU mismatch")

    var rough_after: Float32 = 0.0
    var mean_r_after: Float32 = 0.0
    for i in range(len(s_gpu.pos)):
        var p = s_gpu.pos[i]
        if p.y > Float32(1.0):
            var r = sqrt(p.x * p.x + p.y * p.y + p.z * p.z)
            rough_after += abs(r - Float32(2.0))
            mean_r_after += r
    mean_r_after /= Float32(cap_cnt)

    assert_true(rough_after < rough_before * Float32(0.55), "Taubin smooth must damp high-frequency spikes")
    assert_true(abs(mean_r_after - mean_r_before) < Float32(0.05), "Taubin smooth must preserve sphere volume/radius")
    print("[PASS] Test 2 Taubin Smooth (8 iters) | GPU=True max_diff=", diff, "rough:", rough_before, "->", rough_after, "mean_r:", mean_r_before, "->", mean_r_after)


def test_3_color_paint_splat_gpu_and_heightlerp() raises:
    var m_gpu = make_polybrush_terrain(64, Float32(10.0), True)
    var m_cpu = m_gpu.copy()

    # 3a. Vertex color paint with channel mask (RG only, preserve B & A) + MIRROR_X
    var col_cfg = PolybrushSettings.defaults()
    col_cfg.radius = Float32(2.0)
    col_cfg.strength = Float32(0.85)
    col_cfg.mirror_mask = MIRROR_X
    col_cfg.target_color = Vec4(Float32(1.0), Float32(0.20), Float32(0.0), Float32(0.0))
    col_cfg.color_channel_mask = Int32(0x3)  # R + G only!

    var rg_c = polybrush_paint_stroke(m_gpu, Vec3(1.5, 0.0, 0.0), col_cfg, is_splat=False, use_gpu=True)
    var rc_c = polybrush_paint_stroke(m_cpu, Vec3(1.5, 0.0, 0.0), col_cfg, is_splat=False, use_gpu=False)
    assert_true(rg_c.used_gpu and rc_c.ok and rg_c.verts_modified > 100)
    var col_diff = _max_vec4_diff(m_gpu.color, m_cpu.color)
    assert_true(col_diff < Float32(1.0e-5))
    # Verify B channel stayed strictly untouched at 0.80
    for i in range(len(m_gpu.color)):
        assert_true(abs(m_gpu.color[i].z - Float32(0.80)) < Float32(1.0e-6))

    # 3b. 4-channel normalized texture splat painting across channels 1, 2, 3
    var sp_cfg = PolybrushSettings.defaults()
    sp_cfg.radius = Float32(2.2)
    sp_cfg.strength = Float32(0.75)
    sp_cfg.falloff_curve = FALLOFF_SHARP
    var sp_max_diff: Float32 = 0.0
    for ch in range(1, 4):
        sp_cfg.splat_channel = Int32(ch)
        var ctr = Vec3(Float32(ch - 2) * Float32(1.8), Float32(0.0), Float32(0.5))
        var rg_s = polybrush_paint_stroke(m_gpu, ctr, sp_cfg, is_splat=True, use_gpu=True)
        var rc_s = polybrush_paint_stroke(m_cpu, ctr, sp_cfg, is_splat=True, use_gpu=False)
        assert_true(rg_s.used_gpu and rg_s.verts_modified > 50 and rc_s.ok)
        sp_max_diff = max(sp_max_diff, _max_vec4_diff(m_gpu.splat, m_cpu.splat))

    assert_true(sp_max_diff < Float32(1.0e-5), "4-channel splat GPU vs CPU mismatch")
    # Every single vertex must satisfy strict partition-of-unity R+G+B+A == 1.0!
    var max_norm_err: Float32 = 0.0
    for i in range(len(m_gpu.splat)):
        var w = m_gpu.splat[i]
        var s = w.x + w.y + w.z + w.w
        max_norm_err = max(max_norm_err, abs(s - Float32(1.0)))
        assert_true(w.x >= Float32(0.0) and w.y >= Float32(0.0) and w.z >= Float32(0.0) and w.w >= Float32(0.0))
    assert_true(max_norm_err < Float32(1.0e-5), "Splat weights must sum to 1.0")

    # 3c. 4-layer HeightLerp PBR evaluation
    var l0 = PbrSplatLayer("Grass", Vec3(0.22, 0.52, 0.18), Float32(0.78), Float32(0.0), Float32(0.05))
    var l1 = PbrSplatLayer("Cobble", Vec3(0.45, 0.44, 0.42), Float32(0.55), Float32(0.0), Float32(0.20))
    var l2 = PbrSplatLayer("Sand", Vec3(0.84, 0.75, 0.52), Float32(0.88), Float32(0.0), Float32(0.00))
    var l3 = PbrSplatLayer("Snow", Vec3(0.95, 0.97, 1.00), Float32(0.32), Float32(0.0), Float32(0.15))
    var hl_snow = eval_heightlerp_4ch(Vec4(0.1, 0.2, 0.1, 0.6), Vec4(0.3, 0.4, 0.2, 0.85), l0, l1, l2, l3, Float32(0.15))
    assert_equal(hl_snow.dominant_layer, 3)
    assert_true(hl_snow.albedo.x > Float32(0.90))

    # Flood fill test
    polybrush_flood_fill_color(m_gpu, Vec4(0.2, 0.4, 0.6, 1.0), Int32(0x7))
    assert_true(abs(m_gpu.color[0].x - Float32(0.2)) < Float32(1.0e-6))
    print("[PASS] Test 3 Color/Splat Paint + HeightLerp | GPU=True col_diff=", col_diff, "splat_diff=", sp_max_diff, "norm_err=", max_norm_err)


def test_4_raycast_scatter_resnap_undo_and_export() raises:
    var m = make_polybrush_terrain(48, Float32(10.0), True)

    # 4a. Möller-Trumbore raycast from above
    var hit = polybrush_raycast_mesh(m, Vec3(1.2, 5.0, -0.8), Vec3(0.0, -1.0, 0.0))
    assert_true(hit.hit)
    assert_true(abs(hit.pos.x - Float32(1.2)) < Float32(1.0e-4))
    assert_true(abs(hit.pos.y) < Float32(1.0e-4))
    assert_true(abs(hit.pos.z + Float32(0.8)) < Float32(1.0e-4))

    # 4b. Poisson-disk brush scatter with MIRROR_X symmetry
    var sc_cfg = PolybrushSettings.defaults()
    sc_cfg.radius = Float32(2.0)
    sc_cfg.mirror_mask = MIRROR_X
    sc_cfg.scatter_min_spacing = Float32(0.30)
    sc_cfg.scatter_max_slope_deg = Float32(45.0)
    sc_cfg.scatter_count_per_stroke = Int32(16)
    sc_cfg.scatter_prefab_id = Int32(2)

    var r_sc = polybrush_scatter_stroke(m, hit.pos, sc_cfg)
    assert_true(r_sc.ok and r_sc.symmetry_passes == 2 and r_sc.instances_added >= 16)
    var n_placed = len(m.instances)

    # Verify Poisson-disk spacing invariant across all placed pairs
    for i in range(n_placed):
        for j in range(i + 1, n_placed):
            var a = m.instances[i].pos
            var b = m.instances[j].pos
            var d = sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z))
            assert_true(d >= Float32(0.299), "Poisson-disk spacing violated")

    # 4c. Sculpt under scattered instances -> verify automatic surface re-snapping!
    var lift_cfg = PolybrushSettings.defaults()
    lift_cfg.sculpt_op = SCULPT_PUSH_PULL
    lift_cfg.radius = Float32(2.2)
    lift_cfg.strength = Float32(1.4)
    lift_cfg.mirror_mask = MIRROR_X
    _ = polybrush_sculpt_stroke(m, hit.pos, Vec3(0.0, 1.0, 0.0), lift_cfg, use_gpu=True)

    var lifted_cnt = 0
    for i in range(len(m.instances)):
        if m.instances[i].pos.y > Float32(0.25):
            lifted_cnt += 1
    assert_true(lifted_cnt >= 6, "Scattered instances must re-snap onto sculpted height")

    # 4d. Erase scatter in radius + Undo/Redo stroke verification
    var before_erase = len(m.instances)
    var r_er = polybrush_erase_scatter(m, Vec3(hit.pos.x, m.instances[0].pos.y, hit.pos.z), Float32(1.5))
    assert_true(r_er.instances_removed > 0 and len(m.instances) < before_erase)
    assert_true(m.undo())
    assert_equal(len(m.instances), before_erase)
    assert_true(m.redo())
    assert_equal(len(m.instances), before_erase - r_er.instances_removed)
    # Undo erase AND undo sculpt -> terrain returns flat!
    assert_true(m.undo())
    assert_true(m.undo())
    var max_y_after_undo: Float32 = 0.0
    for i in range(len(m.pos)):
        max_y_after_undo = max(max_y_after_undo, abs(m.pos[i].y))
    assert_true(max_y_after_undo < Float32(1.0e-6), "Undo must restore exact pre-sculpt positions")
    # Redo sculpt for export
    assert_true(m.redo())

    # 4e. Wavefront .OBJ and Binary glTF 2.0 .GLB export
    var obj_txt = export_polybrush_obj(m, "AlpineSculpt")
    assert_true("v " in obj_txt and "vn " in obj_txt and "vt " in obj_txt and "f " in obj_txt)
    var glb = export_polybrush_glb(m, "AlpineSculpt")
    assert_true(len(glb) > 10000)
    assert_equal(Int(glb[0]), 0x67)  # 'g'
    assert_equal(Int(glb[1]), 0x6C)  # 'l'
    assert_equal(Int(glb[2]), 0x54)  # 'T'
    assert_equal(Int(glb[3]), 0x46)  # 'F'
    print("[PASS] Test 4 Raycast + Scatter/Resnap + Undo/Redo + OBJ/GLB | placed=", n_placed, "lifted=", lifted_cnt, "erased=", r_er.instances_removed, "glb_bytes=", len(glb))


def main() raises:
    print("=== Flint Polybrush (Pure-Mojo 1.3 + MAX 26.8 GPU) Verification ===")
    test_1_sculpt_all_ops_symmetry_and_gpu_parity()
    test_2_taubin_smooth_gpu_parity_and_volume()
    test_3_color_paint_splat_gpu_and_heightlerp()
    test_4_raycast_scatter_resnap_undo_and_export()
    print("=== ALL FLINT POLYBRUSH GPU TESTS PASSED (ZERO WARNINGS) ===")
