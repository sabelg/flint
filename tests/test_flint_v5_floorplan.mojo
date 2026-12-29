"""Flint v5 Regression Suite: Parametric Floorplan, 3-Tier Spatial Audit, DXF Readback & 3D Greybox."""
from std.testing import assert_equal, assert_false, assert_true

from flint.procedural.floorplan import (
    FloorplanDoor,
    FloorplanRoom,
    FloorplanSpec,
    export_floorplan_report_html,
    export_floorplan_svg,
    floorplan_preset_by_name,
    floorplan_preset_names,
    floorplan_to_3d_mesh,
    validate_floorplan,
    verify_floorplan_dxf_readback,
)


def test_presets_validate_and_dxf_readback() raises:
    var names = floorplan_preset_names()
    assert_equal(len(names), 3)
    for i in range(len(names)):
        var spec = floorplan_preset_by_name(names[i])
        var rep = validate_floorplan(spec)
        assert_true(rep.ok, "Built-in preset failed validation: " + names[i])
        assert_equal(rep.tier1_errors, 0)
        assert_equal(rep.tier2_revisions, 0)
        assert_equal(rep.reachable_rooms, rep.total_rooms)
        assert_true(rep.circulation_ratio > Float32(0.10) and rep.circulation_ratio < Float32(0.35))

        var rb = verify_floorplan_dxf_readback(spec)
        assert_true(rb[1].ok, "DXF readback failed for preset: " + names[i])
        assert_equal(rb[1].emitted_entities, rb[1].readback_entities)
        assert_true(rb[1].wall_count >= len(spec.rooms) + 1)
        assert_true(rb[1].door_count >= len(spec.doors) * 2)

        var svg = export_floorplan_svg(spec, rep)
        assert_true(svg.find("<svg").or_else(-1) >= 0 and svg.find("</svg>").or_else(-1) >= 0)
        var html = export_floorplan_report_html(spec, rep, rb[1])
        assert_true(html.find("Area Balance Table").or_else(-1) >= 0)


def test_3_tier_audit_catches_overlap_disconnect_and_area_shortfall() raises:
    var bad = FloorplanSpec("broken_plan", Float32(12.0), Float32(8.0), Float32(3.0), Float32(0.2), Float32(1.8), Float32(10.0))
    # Room 0 (entry) & Room 1 overlap + Room 1 misses its target area (target 40m2, actual 16m2!)
    bad.rooms.append(FloorplanRoom("A", "Entry", "public", 0.0, 0.0, 5.0, 4.0, 20.0, False, True))
    bad.rooms.append(FloorplanRoom("B", "OverlapRoom", "work", 4.0, 0.0, 4.0, 4.0, 40.0, False, False))
    # Room 2 is disconnected (no door!) + narrow corridor (width 1.0 < 1.8m!)
    bad.rooms.append(FloorplanRoom("C", "IsolatedHall", "circulation", 8.0, 0.0, 4.0, 1.0, 4.0, True, False))
    bad.doors.append(FloorplanDoor(0, 1, 4.5, 2.0, 1.0, False))

    var rep = validate_floorplan(bad)
    assert_false(rep.ok, "Broken floorplan must fail validation")
    assert_true(rep.tier1_errors >= 2, "Expected Tier 1 overlap + narrow corridor errors")
    assert_true(rep.tier2_revisions >= 2, "Expected Tier 2 area shortfall + unreachable room revisions")
    assert_equal(rep.reachable_rooms, 2)
    assert_equal(rep.total_rooms, 3)


def test_floorplan_3d_greybox_extrusion() raises:
    var spec = floorplan_preset_by_name("level_hub")
    var mesh = floorplan_to_3d_mesh(spec)
    assert_true(len(mesh.positions) // 3 >= 200)
    assert_true(len(mesh.indices) // 3 >= 300)


def main() raises:
    test_presets_validate_and_dxf_readback()
    test_3_tier_audit_catches_overlap_disconnect_and_area_shortfall()
    test_floorplan_3d_greybox_extrusion()
    print("[PASS] test_flint_v5_floorplan (3/3 tests)")
