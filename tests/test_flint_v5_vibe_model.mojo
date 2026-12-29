"""Standalone Pure-Mojo v5 unit test suite for `flint.procedural.vibe_model_qa`."""

from std.collections import List
from std.testing import assert_equal, assert_true

from flint.core.math import Vec3
from flint.procedural.subd import SubdCage
from flint.procedural.vibe_model_qa import (
    VIBE_VERDICT_DEGRADED,
    VIBE_VERDICT_FAIL,
    VIBE_VERDICT_PASS,
    PoseFrameSample,
    VibePolyMesh,
    audit_pose_rigidity,
    audit_quad_mesh,
    audit_rear_profile,
    build_clean_quad_character_bust,
    detect_depsgraph_cycles,
    fit_view_ndc,
    poly_mesh_from_subd_cage,
    run_vibe_model_full_suite,
)


def test_clean_bust_passes_all_10_hard_defects() raises:
    var bust = build_clean_quad_character_bust()
    var ref_pos = bust.positions.copy()
    var rep = audit_quad_mesh(bust, reference_positions=ref_pos)
    assert_equal(rep.verdict, VIBE_VERDICT_PASS)
    assert_equal(rep.hard_defect_total, 0)
    assert_equal(rep.island_count, 4)
    assert_true(rep.quad_ratio > 0.999)
    assert_true(rep.symmetry_max_error_mm < 0.01)
    assert_true(rep.protected_region_drift_mm < 1e-6)
    assert_true(rep.valence_4_regular > 0)
    print("[PASS] test_clean_bust_passes_all_10_hard_defects")


def test_hollow_cavity_vs_inverted_outer_shell() raises:
    # Hollow inner cavity inside closed head: negative volume, odd parity -> allowed!
    var hollow = build_clean_quad_character_bust()
    var b = hollow.num_verts()
    var cx = Float32(0.0)
    var cy = Float32(0.0)
    var cz = Float32(1.55)
    var h = Float32(0.03)
    _ = hollow.add_vert(Vec3(cx - h, cy - h, cz - h))
    _ = hollow.add_vert(Vec3(cx + h, cy - h, cz - h))
    _ = hollow.add_vert(Vec3(cx + h, cy + h, cz - h))
    _ = hollow.add_vert(Vec3(cx - h, cy + h, cz - h))
    _ = hollow.add_vert(Vec3(cx - h, cy - h, cz + h))
    _ = hollow.add_vert(Vec3(cx + h, cy - h, cz + h))
    _ = hollow.add_vert(Vec3(cx + h, cy + h, cz + h))
    _ = hollow.add_vert(Vec3(cx - h, cy + h, cz + h))
    # Inward-wound inner cavity
    hollow.add_quad(b + 0, b + 1, b + 2, b + 3, 4)
    hollow.add_quad(b + 4, b + 7, b + 6, b + 5, 4)
    hollow.add_quad(b + 0, b + 4, b + 5, b + 1, 4)
    hollow.add_quad(b + 3, b + 2, b + 6, b + 7, 4)
    hollow.add_quad(b + 0, b + 3, b + 7, b + 4, 4)
    hollow.add_quad(b + 1, b + 5, b + 6, b + 2, 4)
    var rep_hollow = audit_quad_mesh(hollow)
    assert_equal(rep_hollow.verdict, VIBE_VERDICT_PASS)
    assert_equal(rep_hollow.internal_cavity_shells, 1)
    assert_equal(rep_hollow.inverted_shells, 0)

    # Now translate the inverted box outside the head (+X = 0.4) -> external inverted shell -> FAIL!
    for vi in range(b, b + 8):
        var p = hollow.positions[vi]
        hollow.positions[vi] = Vec3(p.x + Float32(0.4), p.y, p.z)
    var rep_inv = audit_quad_mesh(hollow)
    assert_equal(rep_inv.verdict, VIBE_VERDICT_FAIL)
    assert_equal(rep_inv.inverted_shells, 1)
    print("[PASS] test_hollow_cavity_vs_inverted_outer_shell")


def test_same_vs_cross_island_bvh_and_degraded_budget() raises:
    # Two separate quads intersecting across different islands -> cross_island (not a hard defect)
    var m = VibePolyMesh("cross_vs_same")
    var a0 = m.add_vert(Vec3(-0.2, 0.0, 0.0))
    var a1 = m.add_vert(Vec3(0.2, 0.0, 0.0))
    var a2 = m.add_vert(Vec3(0.2, 0.0, 0.4))
    var a3 = m.add_vert(Vec3(-0.2, 0.0, 0.4))
    m.add_quad(a0, a1, a2, a3, 0)

    var b0 = m.add_vert(Vec3(0.0, -0.2, 0.05))
    var b1 = m.add_vert(Vec3(0.0, 0.2, 0.05))
    var b2 = m.add_vert(Vec3(0.0, 0.2, 0.35))
    var b3 = m.add_vert(Vec3(0.0, -0.2, 0.35))
    m.add_quad(b0, b1, b2, b3, 1)

    var rep_cross = audit_quad_mesh(m, min_island_verts=4)
    assert_equal(rep_cross.same_island_self_intersections, 0)
    assert_true(rep_cross.cross_island_intersections > 0)
    assert_equal(rep_cross.verdict, VIBE_VERDICT_PASS)

    # Bridge the two patches into a single island -> now fold-through is same_island -> FAIL!
    m.add_quad(a1, b1, b2, a2, 0)
    var rep_same = audit_quad_mesh(m, min_island_verts=4)
    assert_true(rep_same.same_island_self_intersections > 0)
    assert_equal(rep_same.verdict, VIBE_VERDICT_FAIL)

    # Strict budget guard must degrade instead of silently passing
    var clean = build_clean_quad_character_bust()
    var rep_deg = audit_quad_mesh(clean, bvh_tri_budget=8)
    assert_equal(rep_deg.verdict, VIBE_VERDICT_DEGRADED)
    assert_true(rep_deg.bvh_budget_exceeded)
    print("[PASS] test_same_vs_cross_island_bvh_and_degraded_budget")


def test_hard_defect_detectors_and_protected_drift() raises:
    var m = build_clean_quad_character_bust()
    var ref_pos = m.positions.copy()
    # Inject isolated vert, wire edge, duplicate face, and protected drift
    var iso = m.add_vert(Vec3(1.0, 1.0, 1.0))
    var w0 = m.add_vert(Vec3(1.1, 1.0, 1.0))
    var w1 = m.add_vert(Vec3(1.2, 1.0, 1.0))
    m.add_wire_edge(w0, w1)
    # Duplicate face 0
    var s = m.face_offsets[0]
    m.add_quad(m.face_verts[s], m.face_verts[s + 1], m.face_verts[s + 2], m.face_verts[s + 3], 0)
    # Perturb first protected vertex by 5 mm
    var pv = m.protected_verts[0]
    m.positions[pv] = m.positions[pv] + Vec3(0.0, -0.005, 0.0)
    ref_pos.append(Vec3(1.0, 1.0, 1.0))
    ref_pos.append(Vec3(1.1, 1.0, 1.0))
    ref_pos.append(Vec3(1.2, 1.0, 1.0))

    var rep = audit_quad_mesh(m, reference_positions=ref_pos)
    assert_equal(rep.verdict, VIBE_VERDICT_FAIL)
    assert_equal(rep.isolated_vertices, 1)
    assert_equal(rep.wire_edges, 1)
    assert_equal(rep.reused_vertex_set_faces, 1)
    assert_true(rep.protected_region_drift_mm > 4.9 and rep.protected_region_drift_mm < 5.1)
    _ = iso
    print("[PASS] test_hard_defect_detectors_and_protected_drift")


def test_rear_profile_envelope_pass_and_leak() raises:
    var clean = build_clean_quad_character_bust()
    var r_ok = audit_rear_profile(clean, head_group=0, hair_group=1, num_stations=41)
    assert_equal(r_ok.verdict, VIBE_VERDICT_PASS)
    assert_equal(r_ok.exposed_head_stations, 0)
    assert_true(r_ok.hair_coverage_pct >= 99.9)

    # Pull hair forward so back of cranium pokes out -> FAIL
    for f in range(clean.num_faces()):
        if clean.face_group[f] == 1:
            var s = clean.face_offsets[f]
            var e = clean.face_offsets[f + 1]
            for k in range(s, e):
                var vi = clean.face_verts[k]
                var p = clean.positions[vi]
                if p.y > Float32(0.0):
                    clean.positions[vi] = Vec3(p.x, Float32(0.01), p.z)
    var r_bad = audit_rear_profile(clean, head_group=0, hair_group=1, num_stations=41)
    assert_equal(r_bad.verdict, VIBE_VERDICT_FAIL)
    assert_true(r_bad.exposed_head_stations > 0)
    assert_true(r_bad.max_head_protrusion_mm > 50.0)
    print("[PASS] test_rear_profile_envelope_pass_and_leak")


def test_pose_rigidity_contact_and_depsgraph_cycles() raises:
    var rest = List[Float64]()
    rest.append(0.10)
    rest.append(0.05)
    var jmin = List[Float64]()
    var jmax = List[Float64]()
    jmin.append(-30.0)
    jmax.append(120.0)
    var src = List[Int]()
    var dst = List[Int]()
    src.append(0)
    dst.append(1)
    src.append(1)
    dst.append(2)

    assert_equal(detect_depsgraph_cycles(3, src, dst), 0)
    var frames = List[PoseFrameSample]()
    for fi in range(5):
        var fr = PoseFrameSample(fi)
        fr.foot_l_pos = Vec3(-0.1, 0.0, 0.0)
        fr.foot_r_pos = Vec3(0.1, 0.0, 0.0)
        fr.foot_l_contact = True
        fr.foot_r_contact = True
        fr.joint_angles_deg.append(Float64(fi) * 20.0)
        fr.rigid_edge_lengths_m = rest.copy()
        frames.append(fr^)

    var ok_rep = audit_pose_rigidity(frames, rest, jmin, jmax, 3, src, dst)
    assert_equal(ok_rep.verdict, VIBE_VERDICT_PASS)
    assert_equal(ok_rep.dep_cycles, 0)
    assert_equal(ok_rep.rigid_violations, 0)

    # Trigger cycle + rigid stretch + joint limit overshoot
    src.append(2)
    dst.append(0)
    frames[3].rigid_edge_lengths_m[0] = 0.103
    frames[3].joint_angles_deg[0] = 145.0
    var bad_rep = audit_pose_rigidity(frames, rest, jmin, jmax, 3, src, dst)
    assert_equal(bad_rep.verdict, VIBE_VERDICT_FAIL)
    assert_equal(bad_rep.dep_cycles, 3)
    assert_equal(bad_rep.rigid_violations, 1)
    assert_equal(bad_rep.joint_limit_violations, 1)
    print("[PASS] test_pose_rigidity_contact_and_depsgraph_cycles")


def test_studio_ndc_fit_view_and_subd_bridge() raises:
    var bust = build_clean_quad_character_bust()
    var cam85 = fit_view_ndc(bust, "85mm", 32.0, 12.0, 1.0, 0.86)
    var cam300 = fit_view_ndc(bust, "300mm", -25.0, 5.0, 1.333, 0.86)
    var cam_ortho = fit_view_ndc(bust, "ortho", 90.0, 0.0, 1.0, 0.86)
    assert_equal(cam85.clipped_verts, 0)
    assert_equal(cam300.clipped_verts, 0)
    assert_equal(cam_ortho.clipped_verts, 0)
    assert_true(cam85.ndc_fill_y > 0.70 and cam85.ndc_fill_y <= 0.90)
    assert_true(cam_ortho.is_ortho)

    # Verify SubdCage -> VibePolyMesh zero-friction adapter
    var cage = SubdCage()
    var v0 = cage.add_vert(Vec3(-0.1, -0.1, 0.0))
    var v1 = cage.add_vert(Vec3(0.1, -0.1, 0.0))
    var v2 = cage.add_vert(Vec3(0.1, 0.1, 0.0))
    var v3 = cage.add_vert(Vec3(-0.1, 0.1, 0.0))
    cage.add_quad(v0, v1, v2, v3, 0)
    var pm = poly_mesh_from_subd_cage(cage, "subd_patch")
    var rep = audit_quad_mesh(pm)
    assert_equal(rep.verdict, VIBE_VERDICT_PASS)
    assert_equal(rep.quad_count, 1)
    print("[PASS] test_studio_ndc_fit_view_and_subd_bridge")


def test_full_suite_json() raises:
    var js = run_vibe_model_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true('"quad_audit":' in js)
    assert_true('"rear_profile":' in js)
    assert_true('"pose_audit":' in js)
    assert_true('"studio_lock":' in js)
    print("[PASS] test_full_suite_json")


def main() raises:
    test_clean_bust_passes_all_10_hard_defects()
    test_hollow_cavity_vs_inverted_outer_shell()
    test_same_vs_cross_island_bvh_and_degraded_budget()
    test_hard_defect_detectors_and_protected_drift()
    test_rear_profile_envelope_pass_and_leak()
    test_pose_rigidity_contact_and_depsgraph_cycles()
    test_studio_ndc_fit_view_and_subd_bridge()
    test_full_suite_json()
    print("=== ALL 8/8 VIBE MODEL QA TESTS PASSED ===")
