"""Standalone Pure-Mojo v5 unit test suite for `flint.anim.shared_base_body`."""

from std.testing import assert_equal, assert_true

from flint.anim.shared_base_body import (
    SOTAI_LOD_MOBILE,
    SOTAI_LOD_PC,
    SOTAI_MOBILE_TARGET_TRIS,
    SOTAI_PC_TARGET_TRIS,
    SOTAI_TOTAL_MORPH_COUNT,
    build_shared_base_body,
    encode_sotai_glb_with_93_morphs,
    get_sotai_morph_names,
    run_shared_base_body_suite,
)


def test_dual_lod_exact_tri_budgets() raises:
    var pc = build_shared_base_body(SOTAI_LOD_PC)
    var mob = build_shared_base_body(SOTAI_LOD_MOBILE)
    assert_equal(pc.tri_count(), SOTAI_PC_TARGET_TRIS)
    assert_equal(mob.tri_count(), SOTAI_MOBILE_TARGET_TRIS)
    var names = get_sotai_morph_names()
    assert_equal(len(names), SOTAI_TOTAL_MORPH_COUNT)
    print(
        "[PASS] Dual-LOD exact tri budgets | PC=",
        pc.tri_count(),
        "Mobile=",
        mob.tri_count(),
        "Morphs=",
        len(names),
    )


def test_sparse_93_morph_glb_encoding() raises:
    var mob = build_shared_base_body(SOTAI_LOD_MOBILE)
    var enc = encode_sotai_glb_with_93_morphs(mob)
    assert_true(len(enc[0]) > 100000)
    assert_equal(Int(enc[0][0]), 0x67)  # 'g'
    assert_equal(Int(enc[0][1]), 0x6C)  # 'l'
    assert_equal(Int(enc[0][2]), 0x54)  # 'T'
    assert_equal(Int(enc[0][3]), 0x46)  # 'F'
    assert_true(enc[1] >= 90)
    print("[PASS] 93-Morph sparse GLB 2.0 encoding | bytes=", len(enc[0]), "nonzero_morphs=", enc[1])


def test_full_sotai_suite_and_outfit_qa() raises:
    var rep = run_shared_base_body_suite("all", "/tmp")
    assert_true(rep.all_ok)
    assert_equal(rep.pc_tris, 16704)
    assert_equal(rep.mobile_tris, 3500)
    assert_equal(rep.outfit_pokes_after, 0)
    assert_true(rep.lod_socket_delta_mm < 0.5)
    print("[PASS] Full Shared Base Body suite ->", rep.to_json())


def main() raises:
    test_dual_lod_exact_tri_budgets()
    test_sparse_93_morph_glb_encoding()
    test_full_sotai_suite_and_outfit_qa()
    print("=== ALL 3/3 DUAL-LOD 93-MORPH SHARED BASE BODY TESTS PASSED ===")
