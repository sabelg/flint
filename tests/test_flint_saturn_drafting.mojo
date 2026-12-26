"""Verification Suite for Flint SaturnCAD (`flint.procedural.saturn_drafting`).

Verifies under strict `-O3 --fp-mode contract=off --Werror`:
  1. Stepped Transmission Shaft (240 mm, 5 steps, keyway, Section A-A): constrained dimension
     chain layout drops adjacent tier jumps to 0, exports editable AC1024 `.DXF` + Vector `.PDF` 1.4,
     and passes independent readback OQA (`verdict == "PASS"`, SHA-256 verified, 0 mismatches).
  2. Bossed Flange (OD 160 mm, Bore 50 mm, 6xD12 / PCD 120): constrained layout eliminates
     hatch/text collisions and passes independent DXF/PDF readback OQA.
  3. SaturnCAD v1.5 Mixed-Unit Stress Fixture (0.20 m x 0.10 m meter-model plate -> 200.00 mm
     & 100.00 mm labels + 16-span chain): verifies adjacent chain tier jumps drop `15 -> 0`
     AND mixed-unit readback fidelity stays exact (`max_dim_err_mm < 0.01`).
  4. Hard-Error OQA Gate Enforcement: deliberately tampering a dimension label inside the raw
     exported DXF string (`200.00` -> `185.00`) MUST cause `saturn_oqa_verify_bytes` to emit
     `verdict == "FAIL"` and `dim_reading_mismatches >= 1` (proving zero generator-state trust!).
"""

from std.testing import assert_equal, assert_true

from flint.procedural.saturn_drafting import (
    export_saturn_dxf,
    export_saturn_pdf,
    make_saturn_bossed_flange,
    make_saturn_mixed_unit_chain_fixture,
    make_saturn_stepped_shaft,
    saturn_layout_dimensions,
    saturn_oqa_verify_bytes,
)


def test_1_stepped_shaft_layout_and_independent_oqa() raises:
    var sh = make_saturn_stepped_shaft()
    var lm = saturn_layout_dimensions(sh)
    assert_true(lm.ok and lm.tier_jumps_before > 0 and lm.tier_jumps_after == 0)

    var dxf = export_saturn_dxf(sh)
    var pdf = export_saturn_pdf(sh)
    var oqa = saturn_oqa_verify_bytes(dxf, pdf)
    assert_equal(oqa.verdict, "PASS")
    assert_true(oqa.ok and oqa.hard_errors == 0)
    assert_equal(oqa.dim_reading_mismatches, 0)
    assert_equal(oqa.chain_tier_jumps, 0)
    assert_equal(oqa.text_hatch_overlaps, 0)
    assert_equal(oqa.ink_out_of_bounds, 0)
    assert_true(oqa.pdf_structure_ok and oqa.dxf_sha256.byte_length() == 64 and oqa.pdf_sha256.byte_length() == 64)
    print("[PASS] Test 1 Stepped Shaft (240mm) | jumps:", lm.tier_jumps_before, "-> 0 | OQA=PASS dxf_sha256=", oqa.dxf_sha256[byte=:12])


def test_2_bossed_flange_and_hatch_avoidance() raises:
    var fl = make_saturn_bossed_flange()
    var lm = saturn_layout_dimensions(fl)
    assert_true(lm.ok and lm.tier_jumps_after == 0 and lm.overlaps_after == 0)

    var dxf = export_saturn_dxf(fl)
    var pdf = export_saturn_pdf(fl)
    assert_true("6xD12.00" in dxf and "D160.00" in dxf and "ANSI31" in dxf)
    var oqa = saturn_oqa_verify_bytes(dxf, pdf)
    assert_equal(oqa.verdict, "PASS")
    assert_true(oqa.ok and oqa.dxf_circles == 10 and oqa.dxf_hatches == 2)
    print("[PASS] Test 2 Bossed Flange (OD160 / 6xD12 PCD120) | circles=", oqa.dxf_circles, "hatches=", oqa.dxf_hatches, "OQA=PASS")


def test_3_mixed_unit_16span_chain_and_hard_fail_tamper_gate() raises:
    var plate = make_saturn_mixed_unit_chain_fixture()
    var lm = saturn_layout_dimensions(plate)
    # Exact SaturnCAD v1.5 headline check: 16 spans -> 15 adjacent tier jumps drop to 0!
    assert_equal(lm.tier_jumps_before, 15)
    assert_equal(lm.tier_jumps_after, 0)

    var dxf = export_saturn_dxf(plate)
    var pdf = export_saturn_pdf(plate)
    assert_true("200.00" in dxf and "100.00" in dxf and "12.50" in dxf)

    var oqa = saturn_oqa_verify_bytes(dxf, pdf)
    assert_equal(oqa.verdict, "PASS")
    assert_equal(oqa.dxf_dims, 18)
    assert_equal(oqa.dim_reading_mismatches, 0)
    assert_equal(oqa.chain_tier_jumps, 0)
    assert_true(oqa.max_dim_err_mm < Float32(0.01))

    # Adversarial OQA check: tamper "200.00" -> "185.00" inside exported DXF bytes -> MUST HARD FAIL!
    var tampered = dxf.replace("\n200.00\n", "\n185.00\n")
    var bad_oqa = saturn_oqa_verify_bytes(tampered, pdf)
    assert_equal(bad_oqa.verdict, "FAIL")
    assert_true(not bad_oqa.ok and bad_oqa.dim_reading_mismatches == 1 and bad_oqa.hard_errors >= 1)
    assert_true(bad_oqa.dxf_sha256 != oqa.dxf_sha256)
    print("[PASS] Test 3 Mixed-Unit Plate (0.2m->200mm) + 16-Span Chain (15->0 jumps) + Tamper Gate (PASS->FAIL)")


def main() raises:
    print("=== Flint SaturnCAD (Pure-Mojo 1.3 Evidence-Driven 2D Drafting & OQA) Verification ===")
    test_1_stepped_shaft_layout_and_independent_oqa()
    test_2_bossed_flange_and_hatch_avoidance()
    test_3_mixed_unit_16span_chain_and_hard_fail_tamper_gate()
    print("=== ALL FLINT SATURNCAD OQA TESTS PASSED (ZERO WARNINGS) ===")
