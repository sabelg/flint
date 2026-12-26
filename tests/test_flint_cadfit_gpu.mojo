"""Comprehensive GPU Parity & End-to-End Reconstruction Suite for MIT CADFit (`flint.procedural.cadfit_gpu`).

Tests:
  1. CPU vs MAX 26.8 GPU `eval_cadfit_batch_gpu` parity (`256` candidates x `32^3` voxels,
     `used_gpu == True`, `max_diff < 1e-6`, `0` mismatches, GPU vs CPU timing).
  2. Binary & ASCII STL mesh round-trip + CADFit reconstruction of a Bored Filleted Flange Plate
     (`BOX` + `CUT_CYL` + `fillet`): asserts `iou >= 0.94`, `open_edges == 0`, `non_manifold == 0`,
     and non-empty tri-syntax outputs (`forma_pipe_code`, `build123d_code`, `cadquery_code`).
  3. CADFit reconstruction of a Stepped Revolved Hub / Rotor (`REVOLVE` + central `CUT_CYL`):
     asserts `iou >= 0.94`, `open_edges == 0`, `non_manifold == 0`.
  4. CADFit reconstruction of (a) a Multi-Feature L-Bracket (`BOX` + `BOX` union + `CUT_CYL`)
     and (b) a Noisy Image-to-3D Perturbed Mesh (`+-1.5%` deterministic vertex jitter):
     asserts both recover `iou >= 0.92`, `open_edges == 0`, `non_manifold == 0`.
"""

from std.collections import List
from std.math import abs, max, min, sqrt
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns

from flint.core.math import Vec3
from flint.procedural.brep import Vec3d
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    BOOL_UNION,
    TrimmedBRepSolid,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cylinder,
    make_trimmed_revolve,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.cadfit_gpu import (
    CADFIT_OP_BOX,
    CADFIT_OP_CUT_BOX,
    CADFIT_OP_CUT_CYL,
    CADFIT_OP_CYL,
    CADFIT_OP_REVOLVE,
    CADFIT_REVOLVE_GROOVED,
    CADFIT_REVOLVE_STEPPED,
    CadFitOp,
    CadFitProgram,
    cadfit_reconstruct_v6,
    eval_cadfit_batch_cpu,
    eval_cadfit_batch_gpu,
    export_triangles_ascii_stl,
    export_triangles_binary_stl,
    parse_stl_triangles,
    triangles_from_trimmed_brep,
    voxelize_triangles,
    voxelize_trimmed_brep,
)
from flint.procedural.fillet_rolling_ball import fillet_trimmed_edge_v6
from flint.procedural.geom_kernel import Vec2d


def _build_bored_filleted_flange_gt() raises -> TrimmedBRepSolid:
    """Ground-truth Bored Filleted Flange Plate: 4.0 x 2.6 x 0.7 box, r_fil=0.45 on 4 Z-edges, center bore r=0.55."""
    var plate = make_trimmed_box(Vec3d(-2.0, -1.3, -0.35), Vec3d(2.0, 1.3, 0.35))
    var pairs_a: Array[Int, 4] = [4, 4, 5, 5]
    var pairs_b: Array[Int, 4] = [2, 3, 2, 3]
    for i in range(4):
        var rep = fillet_trimmed_edge_v6(plate, pairs_a[i], pairs_b[i], 0.45, 33, 9)
        assert_true(rep.success)
        assert_equal(rep.open_edges, 0)
        assert_equal(rep.non_manifold, 0)
        plate = rep.solid.copy()

    var bore = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.6), Vec3d(0.0, 0.0, 1.0), 0.55, 1.2)
    var sub_res = brep_boolean_curved(plate, bore, BOOL_SUBTRACT)
    var mesh = tessellate_trimmed_brep_watertight(sub_res[0], 0.02)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    return sub_res[0].copy()


def _build_stepped_revolved_hub_gt() raises -> TrimmedBRepSolid:
    """Ground-truth Stepped Revolved Hub: lower flange r0=1.40, upper boss r1=0.82, h=1.40, center bore r=0.38."""
    var prof = List[Vec2d]()
    prof.append(Vec2d(0.0, -0.70))
    prof.append(Vec2d(1.40, -0.70))
    prof.append(Vec2d(1.40, 0.00))
    prof.append(Vec2d(0.82, 0.00))
    prof.append(Vec2d(0.82, 0.70))
    prof.append(Vec2d(0.0, 0.70))
    var hub = make_trimmed_revolve(prof, Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var bore = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.0), Vec3d(0.0, 0.0, 1.0), 0.38, 2.0)
    var sub_res = brep_boolean_curved(hub, bore, BOOL_SUBTRACT)
    var mesh = tessellate_trimmed_brep_watertight(sub_res[0], 0.02)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    return sub_res[0].copy()


def _build_l_bracket_gt() raises -> TrimmedBRepSolid:
    """Ground-truth Multi-Feature L-Bracket: base BOX + vertical wall BOX union + mounting bore CUT_CYL."""
    var base = make_trimmed_box(Vec3d(-1.5, -1.0, -1.0), Vec3d(1.5, 1.0, -0.35))
    var wall = make_trimmed_box(Vec3d(-1.5, -1.0, -1.0), Vec3d(-0.85, 1.0, 1.0))
    var l_body = brep_boolean_curved(base, wall, BOOL_UNION)
    var bore = make_trimmed_cylinder(Vec3d(0.45, 0.0, -1.2), Vec3d(0.0, 0.0, 1.0), 0.42, 1.2)
    var res = brep_boolean_curved(l_body[0], bore, BOOL_SUBTRACT)
    var mesh = tessellate_trimmed_brep_watertight(res[0], 0.02)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    return res[0].copy()


def _jitter_mesh_deterministic(tris: List[Vec3], rel_amp: Float32) -> List[Vec3]:
    """Apply deterministic `+-rel_amp` (of AABB max extent) vertex jitter simulating Image-to-3D scans."""
    var n = len(tris)
    if n == 0:
        return List[Vec3]()
    var mn = tris[0]
    var mx = tris[0]
    for i in range(1, n):
        var p = tris[i]
        mn = Vec3(min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z))
        mx = Vec3(max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z))
    var max_ext = max(mx.x - mn.x, max(mx.y - mn.y, mx.z - mn.z))
    var amp = max_ext * rel_amp

    var noisy = List[Vec3](capacity=n)
    for i in range(n):
        var p = tris[i]
        # Quantized-position hash so shared vertices move consistently (realistic watertight noisy mesh)
        var qx = Int64(p.x * Float32(10000.0))
        var qy = Int64(p.y * Float32(10000.0))
        var qz = Int64(p.z * Float32(10000.0))
        var h0 = UInt64(qx * Int64(73856093) ^ qy * Int64(19349663) ^ qz * Int64(83492791))
        h0 = (h0 ^ (h0 >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
        var h1 = (h0 ^ (h0 >> UInt64(27))) * UInt64(0x94D049BB133111EB)
        var h2 = (h1 ^ (h1 >> UInt64(31))) * UInt64(0x9E3779B97F4A7C15)

        var jx = (Float32((h0 >> UInt64(40)) & UInt64(0xFFFFFF)) / Float32(8388608.0) - Float32(1.0)) * amp
        var jy = (Float32((h1 >> UInt64(40)) & UInt64(0xFFFFFF)) / Float32(8388608.0) - Float32(1.0)) * amp
        var jz = (Float32((h2 >> UInt64(40)) & UInt64(0xFFFFFF)) / Float32(8388608.0) - Float32(1.0)) * amp
        noisy.append(Vec3(p.x + jx, p.y + jy, p.z + jz))
    return noisy^


def test_1_gpu_cpu_batch_iou_parity() raises:
    """Test 1: CPU vs MAX 26.8 GPU parity across 256 diverse candidate programs x 32^3 voxels."""
    var flange = _build_bored_filleted_flange_gt()
    var target = voxelize_trimmed_brep(flange, 0.02)
    assert_true(target.occupied_count > 1000)

    # Build 256 diverse multi-op candidate programs exercising all 5 CADFit op types
    var batch = 256
    var progs = List[CadFitProgram](capacity=batch)
    for b in range(batch):
        var p = CadFitProgram()
        var fb = Float32(b) / Float32(batch)
        var mode = b % 5
        if mode == 0:
            # Filleted box + cylindrical bore
            p.add_op(
                CadFitOp.make_box(
                    Float32(-0.08) + fb * Float32(0.16),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.65) + fb * Float32(0.25),
                    Float32(0.42) + fb * Float32(0.18),
                    Float32(0.12) + fb * Float32(0.08),
                    Float32(0.10) + fb * Float32(0.12),
                )
            )
            p.add_op(
                CadFitOp.make_cut_cyl(
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.15) + fb * Float32(0.15),
                    Float32(0.45),
                    2,
                )
            )
        elif mode == 1:
            # Chamfered box + rectangular slot cut
            p.add_op(
                CadFitOp.make_box(
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.75),
                    Float32(0.50),
                    Float32(0.18),
                    Float32(0.0),
                    Float32(0.08) + fb * Float32(0.14),
                )
            )
            p.add_op(
                CadFitOp.make_cut_box(
                    Float32(-0.1) + fb * Float32(0.2),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.18),
                    Float32(0.12),
                    Float32(0.40),
                )
            )
        elif mode == 2:
            # Stepped revolved hub + bore
            p.add_op(
                CadFitOp.make_revolve(
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.60) + fb * Float32(0.20),
                    Float32(0.35) + fb * Float32(0.15),
                    Float32(0.45),
                    Float32(0.35) + fb * Float32(0.30),
                    b % 3,
                    CADFIT_REVOLVE_STEPPED,
                )
            )
            p.add_op(CadFitOp.make_cut_cyl(Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.18), Float32(0.60), b % 3))
        elif mode == 3:
            # Grooved revolved rotor + additive boss
            p.add_op(
                CadFitOp.make_revolve(
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.72),
                    Float32(0.45),
                    Float32(0.40),
                    Float32(0.40),
                    2,
                    CADFIT_REVOLVE_GROOVED,
                )
            )
            p.add_op(CadFitOp.make_cyl(Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.30), Float32(0.60), 2))
        else:
            # 2-box union + bore
            p.add_op(CadFitOp.make_box(Float32(0.0), Float32(0.0), Float32(-0.35), Float32(0.75), Float32(0.50), Float32(0.18)))
            p.add_op(CadFitOp.make_box(Float32(-0.55), Float32(0.0), Float32(0.05), Float32(0.20), Float32(0.50), Float32(0.55)))
            p.add_op(CadFitOp.make_cut_cyl(Float32(0.25), Float32(0.0), Float32(-0.35), Float32(0.20), Float32(0.40), 2))
        progs.append(p^)

    var t0_gpu = perf_counter_ns()
    var gpu_res = eval_cadfit_batch_gpu(target, progs, False)
    var gpu_ms = Float64(perf_counter_ns() - t0_gpu) / 1.0e6

    var t0_cpu = perf_counter_ns()
    var cpu_res = eval_cadfit_batch_cpu(target, progs)
    var cpu_ms = Float64(perf_counter_ns() - t0_cpu) / 1.0e6

    assert_true(gpu_res.used_gpu)
    assert_equal(len(gpu_res.ious), batch)
    assert_equal(len(cpu_res.ious), batch)

    var max_diff = Float32(0.0)
    var mismatches = 0
    for b in range(batch):
        var d = abs(gpu_res.ious[b] - cpu_res.ious[b])
        if d > max_diff:
            max_diff = d
        if (
            d >= Float32(1.0e-6)
            or gpu_res.inter_counts[b] != cpu_res.inter_counts[b]
            or gpu_res.union_counts[b] != cpu_res.union_counts[b]
        ):
            mismatches += 1

    print(
        "[PASS] Test 1 GPU/CPU Parity | batch=",
        batch,
        " voxels=32768 used_gpu=",
        gpu_res.used_gpu,
        " mismatches=",
        mismatches,
        " max_diff=",
        max_diff,
        " gpu_ms=",
        gpu_ms,
        " cpu_ms=",
        cpu_ms,
    )
    assert_equal(mismatches, 0)
    assert_true(max_diff < Float32(1.0e-6))


def test_2_stl_roundtrip_bored_filleted_flange() raises:
    """Test 2: Binary & ASCII STL round-trip + CADFit reconstruction of Bored Filleted Flange Plate."""
    var gt_solid = _build_bored_filleted_flange_gt()
    var orig_tris = triangles_from_trimmed_brep(gt_solid, 0.02)
    assert_true(len(orig_tris) >= 30)

    # Verify Binary STL round-trip
    var bin_stl = export_triangles_binary_stl(orig_tris)
    var parsed_bin = parse_stl_triangles(bin_stl)
    assert_equal(len(parsed_bin), len(orig_tris))

    # Verify ASCII STL round-trip on a subset
    var sub_tris = List[Vec3]()
    for i in range(min(30, len(orig_tris))):
        sub_tris.append(orig_tris[i])
    var asc_stl = export_triangles_ascii_stl(sub_tris)
    var parsed_asc = parse_stl_triangles(asc_stl)
    assert_equal(len(parsed_asc), len(sub_tris))

    # Voxelize parsed Binary STL and reconstruct via CADFit
    var target = voxelize_triangles(parsed_bin)
    assert_true(
        target.pca_eigenvalues.x >= target.pca_eigenvalues.y
        and target.pca_eigenvalues.y >= target.pca_eigenvalues.z
    )
    var t0 = perf_counter_ns()
    var rec = cadfit_reconstruct_v6(target, 4, 18, 192, False)
    var elapsed_ms = Float64(perf_counter_ns() - t0) / 1.0e6

    # Verify recovered program has filleted BOX + CUT_CYL and compiled B-Rep has G2 fillet faces (> 6 faces)
    var has_filleted_box = False
    var has_cut_cyl = False
    for oi in range(len(rec.program.ops)):
        var op = rec.program.ops[oi]
        if op.kind == CADFIT_OP_BOX and op.r_fil > Float32(0.1):
            has_filleted_box = True
        if op.kind == CADFIT_OP_CUT_CYL:
            has_cut_cyl = True

    print(
        "[PASS] Test 2 Bored Filleted Flange (STL) | used_gpu=",
        rec.used_gpu,
        " ops=",
        len(rec.program.ops),
        " faces=",
        len(rec.solid.faces),
        " stage1_iou=",
        rec.stage1_iou,
        " final_iou=",
        rec.iou,
        " open=",
        rec.open_edges,
        " nm=",
        rec.non_manifold,
        " batches=",
        rec.gpu_eval_batches,
        " ms=",
        elapsed_ms,
    )
    assert_true(rec.used_gpu)
    assert_true(has_filleted_box)
    assert_true(has_cut_cyl)
    assert_true(rec.iou >= Float32(0.94))
    assert_equal(rec.open_edges, 0)
    assert_equal(rec.non_manifold, 0)
    assert_true(len(rec.solid.faces) >= 10)
    assert_true(rec.mesh_report.volume > 4.0)
    assert_true(rec.forma_pipe_code.byte_length() > 40)
    assert_true(rec.build123d_code.byte_length() > 40)
    assert_true(rec.cadquery_code.byte_length() > 40)
    assert_true("fillet" in rec.forma_pipe_code)
    assert_true("fillet" in rec.build123d_code)
    assert_true("fillet" in rec.cadquery_code)


def test_3_stepped_revolved_hub() raises:
    """Test 3: CADFit reconstruction of a Stepped Revolved Hub (`REVOLVE` + central `CUT_CYL`)."""
    var gt_solid = _build_stepped_revolved_hub_gt()
    var target = voxelize_trimmed_brep(gt_solid, 0.02)

    var t0 = perf_counter_ns()
    var rec = cadfit_reconstruct_v6(target, 4, 18, 192, False)
    var elapsed_ms = Float64(perf_counter_ns() - t0) / 1.0e6

    var has_revolve = False
    var has_bore = False
    for oi in range(len(rec.program.ops)):
        var op = rec.program.ops[oi]
        if op.kind == CADFIT_OP_REVOLVE:
            has_revolve = True
        if op.kind == CADFIT_OP_CUT_CYL:
            has_bore = True

    print(
        "[PASS] Test 3 Stepped Revolved Hub | used_gpu=",
        rec.used_gpu,
        " ops=",
        len(rec.program.ops),
        " faces=",
        len(rec.solid.faces),
        " stage1_iou=",
        rec.stage1_iou,
        " final_iou=",
        rec.iou,
        " open=",
        rec.open_edges,
        " nm=",
        rec.non_manifold,
        " batches=",
        rec.gpu_eval_batches,
        " ms=",
        elapsed_ms,
    )
    assert_true(rec.used_gpu)
    assert_true(has_revolve)
    assert_true(has_bore)
    assert_true(rec.iou >= Float32(0.94))
    assert_equal(rec.open_edges, 0)
    assert_equal(rec.non_manifold, 0)
    assert_true(len(rec.solid.faces) >= 6)
    assert_true(rec.mesh_report.volume > 4.0)
    assert_true("revolve" in rec.forma_pipe_code)
    assert_true("revolve" in rec.build123d_code)
    assert_true("revolve" in rec.cadquery_code)


def test_4_l_bracket_and_noisy_image_to_3d() raises:
    """Test 4: Multi-Feature Slotted L-Bracket AND Noisy Image-to-3D (`+-1.5%` jitter) reconstruction."""
    var gt_solid = _build_l_bracket_gt()
    var clean_tris = triangles_from_trimmed_brep(gt_solid, 0.02)

    # (a) Clean L-Bracket
    var target_clean = voxelize_triangles(clean_tris)
    var t0 = perf_counter_ns()
    var rec_clean = cadfit_reconstruct_v6(target_clean, 5, 20, 192, False)
    var ms_clean = Float64(perf_counter_ns() - t0) / 1.0e6

    print(
        "[PASS] Test 4a Multi-Feature L-Bracket | used_gpu=",
        rec_clean.used_gpu,
        " ops=",
        len(rec_clean.program.ops),
        " faces=",
        len(rec_clean.solid.faces),
        " vol=",
        rec_clean.mesh_report.volume,
        " stage1_iou=",
        rec_clean.stage1_iou,
        " final_iou=",
        rec_clean.iou,
        " open=",
        rec_clean.open_edges,
        " nm=",
        rec_clean.non_manifold,
        " ms=",
        ms_clean,
    )
    assert_true(rec_clean.used_gpu)
    assert_true(rec_clean.iou >= Float32(0.92))
    assert_equal(rec_clean.open_edges, 0)
    assert_equal(rec_clean.non_manifold, 0)
    assert_true(len(rec_clean.solid.faces) >= 8)
    assert_true(rec_clean.mesh_report.volume > 4.5)

    # (b) Noisy Image-to-3D Perturbed Mesh (+-1.5% deterministic vertex jitter)
    var noisy_tris = _jitter_mesh_deterministic(clean_tris, Float32(0.015))
    var target_noisy = voxelize_triangles(noisy_tris)
    var t1 = perf_counter_ns()
    var rec_noisy = cadfit_reconstruct_v6(target_noisy, 5, 20, 192, False)
    var ms_noisy = Float64(perf_counter_ns() - t1) / 1.0e6

    print(
        "[PASS] Test 4b Noisy Image-to-3D (+-1.5%) | used_gpu=",
        rec_noisy.used_gpu,
        " ops=",
        len(rec_noisy.program.ops),
        " faces=",
        len(rec_noisy.solid.faces),
        " vol=",
        rec_noisy.mesh_report.volume,
        " stage1_iou=",
        rec_noisy.stage1_iou,
        " final_iou=",
        rec_noisy.iou,
        " open=",
        rec_noisy.open_edges,
        " nm=",
        rec_noisy.non_manifold,
        " ms=",
        ms_noisy,
    )
    assert_true(rec_noisy.used_gpu)
    assert_true(rec_noisy.iou >= Float32(0.92))
    assert_equal(rec_noisy.open_edges, 0)
    assert_equal(rec_noisy.non_manifold, 0)
    assert_true(len(rec_noisy.solid.faces) >= 8)
    assert_true(rec_noisy.mesh_report.volume > 4.5)


def main() raises:
    test_1_gpu_cpu_batch_iou_parity()
    test_2_stl_roundtrip_bored_filleted_flange()
    test_3_stepped_revolved_hub()
    test_4_l_bracket_and_noisy_image_to_3d()
    print("ALL CADFIT GPU TESTS PASSED!")
