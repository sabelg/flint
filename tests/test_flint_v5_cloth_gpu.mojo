"""Flint v5 — MAX 26.8 GPU ThreadFit Cloth Solver Verification Suite."""

from std.collections import List
from std.math import cos, sin
from std.testing import assert_equal, assert_true
from flint.physics.cloth_gpu import (
    build_grid_csr,
    get_fabric_preset,
    solve_ordered_layers_gpu,
    verify_local_sleep_parity_gpu,
)


def test_nine_fabric_presets() raises:
    var gauze = get_fabric_preset(0)
    var denim = get_fabric_preset(4)
    var heavy_quilt = get_fabric_preset(8)
    assert_true(gauze.mass_per_m2 < denim.mass_per_m2)
    assert_true(denim.mass_per_m2 < heavy_quilt.mass_per_m2)
    assert_true(gauze.wind_drag > denim.wind_drag)
    assert_true(gauze.bend_stiffness < heavy_quilt.bend_stiffness)


def test_gpu_local_sleep_active_mask_parity() raises:
    # 64x64 = 4,096-vertex cloth sheet; perturb ONLY one corner (local flick) so >70% can sleep!
    var cols = 64
    var rows = 64
    var grid = build_grid_csr(cols, rows, 0.03)
    var pos = grid[0].copy()
    var inv_mass = grid[1].copy()
    var nbr_off = grid[2].copy()
    var nbr_idx = grid[3].copy()
    var nbr_rest = grid[4].copy()
    var nbr_alive = grid[5].copy()

    # Apply a localized flick impulse on bottom-right 8x8 patch
    for r in range(56, 64):
        for c in range(56, 64):
            var v = r * cols + c
            pos[v * 3 + 0] += Float32(0.014)
            pos[v * 3 + 2] += Float32(0.022)

    var rep = verify_local_sleep_parity_gpu(
        pos, inv_mass, nbr_off, nbr_idx, nbr_rest, nbr_alive, passes=6, stiffness=0.92, sleep_eps=1e-4
    )
    print(
        "[MAX 26.8 GPU Local Sleep] verts=",
        rep.vertex_count,
        " GPU=",
        rep.used_gpu,
        " max_diff=",
        rep.max_abs_diff_m,
        " m  skipped=",
        rep.skipped_vertex_passes,
        "/",
        rep.total_vertex_passes,
        " (",
        rep.skip_percent,
        "%)",
    )
    assert_true(rep.used_gpu, "Expected NVIDIA GB10 MAX 26.8 GPU execution")
    assert_true(rep.max_abs_diff_m < Float32(1e-5), "Active-mask local sleep must match dense solver")
    assert_true(rep.skip_percent > Float32(60.0), "Expected >60% local sleep vertex-pass savings")


def test_gpu_ordered_multilayer_contact() raises:
    # Inner Skirt (1024 verts on cylinder) vs Outer Coat pushed inward by crosswind
    var n = 1024
    var inner_pos = List[Float32](capacity=n * 3)
    var inner_nrm = List[Float32](capacity=n * 3)
    var outer_pos = List[Float32](capacity=n * 3)
    var support_idx = List[Int32](capacity=n)
    var inv_mass = List[Float32](capacity=n)

    for i in range(n):
        var ang = Float32(i % 32) * Float32(6.2831853) / Float32(32.0)
        var y = Float32(0.2) + Float32(i // 32) * Float32(0.03)
        var nx = cos(ang)
        var nz = sin(ang)
        var rad = Float32(0.26)
        inner_pos.append(nx * rad); inner_pos.append(y); inner_pos.append(nz * rad)
        inner_nrm.append(nx); inner_nrm.append(Float32(0.0)); inner_nrm.append(nz)

        # Windward side penetrates inward (-0.01 m inside inner skirt!), leeward side clears (+0.04 m)
        var offset = Float32(-0.010) if nx > Float32(0.0) else Float32(0.040)
        outer_pos.append(nx * (rad + offset)); outer_pos.append(y); outer_pos.append(nz * (rad + offset))
        support_idx.append(Int32(i))
        inv_mass.append(Float32(1.0))

    var res = solve_ordered_layers_gpu(outer_pos, inner_pos, inner_nrm, support_idx, inv_mass, 0.015)
    print(
        "[MAX 26.8 GPU Ordered Layers] GPU=",
        res[0],
        " resolved_clips=",
        res[1],
        " remaining_clips=",
        res[2],
    )
    assert_true(res[0], "Expected GPU ordered contact execution")
    assert_true(res[1] >= 480, "Expected windward penetrations to be detected and resolved")
    assert_equal(res[2], 0)


def main() raises:
    test_nine_fabric_presets()
    test_gpu_local_sleep_active_mask_parity()
    test_gpu_ordered_multilayer_contact()
    print("[PASS] Flint ThreadFit MAX 26.8 GPU Cloth Solver Verified!")
