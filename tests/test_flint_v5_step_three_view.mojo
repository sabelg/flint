"""Standalone Pure-Mojo v5 unit test suite for `flint.procedural.step_three_view`."""

from std.testing import assert_equal, assert_true

from flint.procedural.step_three_view import (
    format_gbt_2dp_half_up,
    run_step_three_view_mode,
    run_step_three_view_suite,
    sha256_hex,
)


def test_sha256_nist_vector_and_gbt_half_up() raises:
    # NIST FIPS 180-4 test vectors
    assert_equal(sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    assert_equal(sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assert_equal(format_gbt_2dp_half_up(1.925), "1.93")
    assert_equal(format_gbt_2dp_half_up(63.0), "63.00")
    print("[PASS] FIPS 180-4 Pure-Mojo SHA-256 vectors + GB/T 2-decimal half-up rounding")


def test_professional_first_angle_section_and_supplement() raises:
    var rep = run_step_three_view_suite("professional", "/tmp")
    assert_true(rep.all_ok)
    assert_equal(rep.workflow, "professional")
    assert_equal(rep.model_sha256.byte_length(), 64)
    assert_equal(rep.bolt_hole_count, 4)
    assert_equal(rep.fillet_count, 2)
    assert_equal(rep.slot_count, 1)
    assert_true(rep.projected_edges >= 22)
    assert_true(rep.associative_span_mm > 31.99 and rep.associative_span_mm < 32.01)
    assert_true(rep.associative_invalid_rejected)
    assert_true(rep.collisions_before >= 2)
    assert_equal(rep.collisions_after, 0)
    assert_true(rep.dims_sheet2_supplement >= 2)
    assert_true(rep.dxf_readback_ok)
    assert_true(rep.manual_review_required)
    print(
        "[PASS] Professional First-Angle GB/T + Section A-A + Sheet-2 routing (collisions",
        rep.collisions_before,
        "-> 0, dxf_entities=",
        rep.dxf_readback_entities,
        ")",
    )


def test_quote_workflow_and_json_mode() raises:
    var q = run_step_three_view_suite("quote")
    assert_true(q.all_ok)
    assert_equal(q.workflow, "quote")
    assert_true(q.net_volume_mm3 > 7000.0 and q.mrr_pct > 40.0)
    var js = run_step_three_view_mode("all")
    assert_true('"all_ok":true' in js and not ('"all_ok":false' in js))
    assert_true('"dxf_readback_ok":true' in js and '"manual_review_required":true' in js)
    print("[PASS] Quote workflow + JSON review report ->", js)


def main() raises:
    test_sha256_nist_vector_and_gbt_half_up()
    test_professional_first_angle_section_and_supplement()
    test_quote_workflow_and_json_mode()
    print("=== ALL 3/3 PURE-MOJO STEP THREE-VIEW DRAFTING TESTS PASSED ===")
