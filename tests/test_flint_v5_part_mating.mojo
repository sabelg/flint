"""Modular Part Mating, Clearance & Assembly Verification Suite (`test_flint_v5_part_mating.mojo`).

Verifies `flint.procedural.part_mating` across all 3 fit contracts (`FIT_FLUSH`,
`FIT_CLEARANCE`, `FIT_SOCKET`), auto-remediation via `suggested_translation`,
and multi-part assembly watertightness & scale-envelope checks.
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.part_mating import (
    MatingContract,
    check_assembly_mating,
    check_part_mating,
    translate_mesh,
)


def _box_mesh(center: Vec3, half: Vec3) -> NativeMesh:
    var m = NativeMesh()
    var cx = center.x; var cy = center.y; var cz = center.z
    var hx = half.x;   var hy = half.y;   var hz = half.z
    var pts = List[Vec3]()
    pts.append(Vec3(cx - hx, cy - hy, cz - hz)); pts.append(Vec3(cx + hx, cy - hy, cz - hz))
    pts.append(Vec3(cx + hx, cy + hy, cz - hz)); pts.append(Vec3(cx - hx, cy + hy, cz - hz))
    pts.append(Vec3(cx - hx, cy - hy, cz + hz)); pts.append(Vec3(cx + hx, cy - hy, cz + hz))
    pts.append(Vec3(cx + hx, cy + hy, cz + hz)); pts.append(Vec3(cx - hx, cy + hy, cz + hz))
    for i in range(8):
        m.positions.append(pts[i].x); m.positions.append(pts[i].y); m.positions.append(pts[i].z)
    var idx = List[Int]()
    idx.append(0); idx.append(2); idx.append(1); idx.append(0); idx.append(3); idx.append(2)
    idx.append(4); idx.append(5); idx.append(6); idx.append(4); idx.append(6); idx.append(7)
    idx.append(0); idx.append(1); idx.append(5); idx.append(0); idx.append(5); idx.append(4)
    idx.append(2); idx.append(3); idx.append(7); idx.append(2); idx.append(7); idx.append(6)
    idx.append(0); idx.append(4); idx.append(7); idx.append(0); idx.append(7); idx.append(3)
    idx.append(1); idx.append(2); idx.append(6); idx.append(1); idx.append(6); idx.append(5)
    m.indices = idx^
    return m^


def test_flush_mating_and_auto_remediation() raises:
    var base = _box_mesh(Vec3(0.0, 0.5, 0.0), Vec3(0.5, 0.5, 0.5))  # Y in [0.0, 1.0]
    var top_ok = _box_mesh(Vec3(0.0, 1.5, 0.0), Vec3(0.4, 0.5, 0.4))  # Y in [1.0, 2.0] -> flush!
    var c = MatingContract.flush("base", "top", tol=0.015)

    var r_ok = check_part_mating(base, top_ok, c)
    assert_true(r_ok.passed)
    assert_true(r_ok.min_distance < Float32(1.0e-4))
    assert_equal(r_ok.intersecting_tri_pairs, 0)

    # Floating gap of 0.15m -> fails with `floating_gap`, and applying `suggested_translation` fixes it!
    var top_float = _box_mesh(Vec3(0.0, 1.65, 0.0), Vec3(0.4, 0.5, 0.4))
    var r_flt = check_part_mating(base, top_float, c)
    assert_false(r_flt.passed)
    assert_equal(r_flt.reason, "floating_gap")
    assert_true(abs(r_flt.min_distance - Float32(0.15)) < Float32(0.01))
    assert_true(r_flt.suggested_translation.y < Float32(-0.14))

    translate_mesh(top_float, r_flt.suggested_translation)
    var r_fixed = check_part_mating(base, top_float, c)
    assert_true(r_fixed.passed)

    # Interpenetration of 0.08m -> fails with `interpenetration` & pushes part_b back +0.08 in Y!
    var top_col = _box_mesh(Vec3(0.0, 1.42, 0.0), Vec3(0.4, 0.5, 0.4))
    var r_col = check_part_mating(base, top_col, c)
    assert_false(r_col.passed)
    assert_equal(r_col.reason, "interpenetration")
    assert_true(r_col.intersecting_tri_pairs > 0)
    assert_true(abs(r_col.penetration_depth - Float32(0.08)) < Float32(0.01))
    translate_mesh(top_col, r_col.suggested_translation)
    assert_true(check_part_mating(base, top_col, c).passed)


def test_clearance_and_socket_contracts() raises:
    # Door frame jamb (X in [-0.1, 0.0]) and hinged door leaf
    var jamb = _box_mesh(Vec3(-0.05, 1.0, 0.0), Vec3(0.05, 1.0, 0.05))
    var c_clr = MatingContract.clearance("jamb", "door", min_c=0.01, max_c=0.04)

    # Good 0.02m hinged clearance
    var door_ok = _box_mesh(Vec3(0.42, 1.0, 0.0), Vec3(0.40, 0.98, 0.03))
    assert_true(check_part_mating(jamb, door_ok, c_clr).passed)

    # Excessive rattle gap (0.12m) -> fails & suggests pull closer
    var door_rattle = _box_mesh(Vec3(0.52, 1.0, 0.0), Vec3(0.40, 0.98, 0.03))
    var r_rat = check_part_mating(jamb, door_rattle, c_clr)
    assert_false(r_rat.passed)
    assert_equal(r_rat.reason, "excessive_rattle_gap")
    translate_mesh(door_rattle, r_rat.suggested_translation)
    assert_true(check_part_mating(jamb, door_rattle, c_clr).passed)

    # Socket joint: pillar embedded 0.10m into plinth (required [0.05, 0.18])
    var plinth = _box_mesh(Vec3(0.0, 0.25, 0.0), Vec3(0.6, 0.25, 0.6))  # Y in [0.0, 0.5]
    var c_sock = MatingContract.socket("plinth", "pillar", min_e=0.05, max_e=0.18)

    var pillar_ok = _box_mesh(Vec3(0.0, 1.40, 0.0), Vec3(0.2, 1.0, 0.2))  # Y in [0.40, 2.40] -> 0.10m embed!
    assert_true(check_part_mating(plinth, pillar_ok, c_sock).passed)

    var pillar_shallow = _box_mesh(Vec3(0.0, 1.52, 0.0), Vec3(0.2, 1.0, 0.2))  # 0.02m floating!
    var r_sh = check_part_mating(plinth, pillar_shallow, c_sock)
    assert_false(r_sh.passed)
    assert_equal(r_sh.reason, "insufficient_socket_embed")


def test_full_modular_sword_assembly_report() raises:
    var parts = List[NativeMesh]()
    var names = List[String]()
    # 3-part modular sword: hilt [0..0.18], guard [0.18..0.22], blade [0.22..1.05]
    parts.append(_box_mesh(Vec3(0.0, 0.09, 0.0), Vec3(0.02, 0.09, 0.02)))
    names.append("hilt")
    parts.append(_box_mesh(Vec3(0.0, 0.20, 0.0), Vec3(0.10, 0.02, 0.025)))
    names.append("guard")
    parts.append(_box_mesh(Vec3(0.0, 0.635, 0.0), Vec3(0.025, 0.415, 0.008)))
    names.append("blade")

    var contracts = List[MatingContract]()
    contracts.append(MatingContract.flush("hilt", "guard", tol=0.005))
    contracts.append(MatingContract.flush("guard", "blade", tol=0.005))

    var rep = check_assembly_mating(parts, names, contracts, require_watertight=True, max_allowed_extent_m=2.0)
    assert_true(rep.passed)
    assert_equal(rep.parts_checked, 3)
    assert_equal(rep.non_watertight_parts, 0)
    assert_true(rep.max_extent_m > Float32(1.0) and rep.max_extent_m < Float32(1.1))
    assert_true(rep.to_json(compact=True).find("\"pass\":true").or_else(-1) >= 0)


def main() raises:
    test_flush_mating_and_auto_remediation()
    test_clearance_and_socket_contracts()
    test_full_modular_sword_assembly_report()
    print("[PASS] test_flint_v5_part_mating (flush/clearance/socket mating, auto-remediation & assembly check verified!)")
