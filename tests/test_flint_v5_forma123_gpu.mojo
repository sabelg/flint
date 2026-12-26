"""Native MAX 26.8 GPU & B-Rep verification suite for Flint Forma123 (`tests/test_flint_v5_forma123_gpu.mojo`)."""

from std.collections import List
from std.math import abs, max, sqrt
from std.testing import assert_equal, assert_true
from flint.procedural.brep import brep_to_mesh
from flint.procedural.step_export import STEP_UNIT_MM, STEP_UP_Z, StepExportConfig, export_brep_step
from flint.procedural.cad_dsl_gpu import (
    CONTACT_DISJOINT,
    CONTACT_INTERSECTING,
    CONTACT_NEAR_GAP,
    CONTACT_TOUCHING,
    Curve1D,
    PartBounds,
    compute_contact_graph_gpu,
    lint_part,
    pipe_on,
    pipe_translate,
    preset_build123d_bracket,
    preset_hex_nut,
    preset_revolved_pulley,
    preset_steel_flange,
    select_faces,
    slice_mesh_triangles_gpu,
)


def test_build123d_algebra_and_forma_presets() raises:
    # 1. Verify build123d 1D Curve `@` position and `%` tangent operators
    var c = Curve1D()
    c.add_line(0.0, -3.0, 6.0, -3.0)
    var p_end = c.at(1.0)
    var t_end = c.tangent(1.0)
    assert_true(abs(p_end.x - Float32(6.0)) < 1e-4 and abs(p_end.y + Float32(3.0)) < 1e-4)
    assert_true(abs(t_end.x - Float32(1.0)) < 1e-4 and abs(t_end.y) < 1e-4)

    # 2. Verify all 4 mechanical presets are watertight B-Rep solids & export valid ISO 10303-21 STEP!
    var flange = preset_steel_flange()
    var bracket = preset_build123d_bracket()
    var pulley = preset_revolved_pulley()
    var nut = preset_hex_nut()

    var l_flange = lint_part(flange)
    var l_bracket = lint_part(bracket)
    var l_pulley = lint_part(pulley)
    var l_nut = lint_part(nut)
    print(
        "  [Forma123 Lint] Flange: wt=", l_flange.watertight, "tris=", l_flange.tri_count,
        "vol=", l_flange.volume_m3, "m3 | Bracket: wt=", l_bracket.watertight, "tris=", l_bracket.tri_count,
        "| Pulley: wt=", l_pulley.watertight, "| Nut: wt=", l_nut.watertight,
    )
    assert_true(l_flange.clean and l_flange.watertight)
    assert_true(l_bracket.clean and l_bracket.watertight)
    assert_true(l_pulley.clean and l_pulley.watertight)
    assert_true(l_nut.clean and l_nut.watertight)

    # 3. Verify semantic face selectors (`top`, `bottom`, `hole`) & STEP AP214 export
    var top_f = select_faces(flange.solid, "top")
    var hole_f = select_faces(flange.solid, "hole")
    assert_true(len(top_f) >= 1 and len(hole_f) >= 16)
    var step_res = export_brep_step(flange.solid, StepExportConfig(STEP_UNIT_MM, STEP_UP_Z, "SteelFlange"))
    print("  [STEP AP214 Export] entities=", step_res[1].entity_count, "watertight=", step_res[1].watertight, "bytes=", step_res[0].byte_length())
    assert_true(step_res[1].ok and step_res[1].watertight and step_res[0].byte_length() > 500)


def test_max268_gpu_contact_graph_and_section_slicer() raises:
    # 1. Build 4-part mechanical assembly testing ALL 4 Forma contact states:
    #    Part 0: Steel Flange at y=[0.0, 0.4]
    #    Part 1: Hex Nut placed flush via `| on(flange)` -> CONTACT (0.0 m)
    #    Part 2: Pulley hovering 0.02 m above nut -> NEAR_GAP (0.02 m)
    #    Part 3: Overlapping clamp intersecting flange by 0.10 m -> INTERSECTING (-0.10 m)
    #    Part 4: Disjoint bracket at x=+12.0 -> DISJOINT (> 0.05 m)
    var p0 = preset_steel_flange()
    var p1 = pipe_on(preset_hex_nut(), p0, 0.0)
    var p2 = pipe_on(preset_revolved_pulley(), p1, 0.02)
    var p3 = pipe_translate(preset_hex_nut(), 0.0, 0.30, 0.0)
    var p4 = pipe_translate(preset_build123d_bracket(), 12.0, 0.0, 0.0)

    var parts = List[PartBounds]()
    parts.append(p0.bounds())
    parts.append(p1.bounds())
    parts.append(p2.bounds())
    parts.append(p3.bounds())
    parts.append(p4.bounds())
    var n = len(parts)
    var aabbs = List[Float32](capacity=n * 6)
    for i in range(n):
        aabbs.append(parts[i].min_x); aabbs.append(parts[i].min_y); aabbs.append(parts[i].min_z)
        aabbs.append(parts[i].max_x); aabbs.append(parts[i].max_y); aabbs.append(parts[i].max_z)

    var cg = compute_contact_graph_gpu(aabbs, n)
    print(
        "  [MAX 26.8 GPU Contact Graph] GPU=", cg[0],
        "p0-p1=", cg[2][0 * n + 1], "(d=", cg[1][0 * n + 1], ")",
        "p1-p2=", cg[2][1 * n + 2], "(d=", cg[1][1 * n + 2], ")",
        "p0-p3=", cg[2][0 * n + 3], "(d=", cg[1][0 * n + 3], ")",
        "p0-p4=", cg[2][0 * n + 4], "(d=", cg[1][0 * n + 4], ")",
    )
    assert_equal(cg[2][0 * n + 1], CONTACT_TOUCHING)
    assert_equal(cg[2][1 * n + 2], CONTACT_NEAR_GAP)
    assert_equal(cg[2][0 * n + 3], CONTACT_INTERSECTING)
    assert_equal(cg[2][0 * n + 4], CONTACT_DISJOINT)
    assert_true(abs(cg[1][0 * n + 1]) < 1e-4)
    assert_true(abs(cg[1][1 * n + 2] - Float32(0.02)) < 1e-4)
    assert_true(cg[1][0 * n + 3] < Float32(-0.05))

    # 2. MAX 26.8 GPU Parallel Cross-Section Slicer on tessellated Steel Flange at mid-height Y=0.20
    var mesh = brep_to_mesh(p0.solid)
    var nt = len(mesh.indices) // 3
    var tris = List[Float32](capacity=nt * 9)
    for t in range(nt):
        var i0 = mesh.indices[t * 3 + 0] * 3
        var i1 = mesh.indices[t * 3 + 1] * 3
        var i2 = mesh.indices[t * 3 + 2] * 3
        tris.append(mesh.positions[i0 + 0]); tris.append(mesh.positions[i0 + 1]); tris.append(mesh.positions[i0 + 2])
        tris.append(mesh.positions[i1 + 0]); tris.append(mesh.positions[i1 + 1]); tris.append(mesh.positions[i1 + 2])
        tris.append(mesh.positions[i2 + 0]); tris.append(mesh.positions[i2 + 1]); tris.append(mesh.positions[i2 + 2])
    var sl = slice_mesh_triangles_gpu(tris, nt, Float32(0.20))
    var hit_cnt = 0
    for t in range(nt):
        if sl[2][t] == Int32(1):
            hit_cnt += 1
    print("  [MAX 26.8 GPU Section Slicer] GPU=", sl[0], "tris=", nt, "cut_segments=", hit_cnt)
    assert_true(hit_cnt >= 80)


def main() raises:
    print("Running tests/test_flint_v5_forma123_gpu.mojo ...")
    test_build123d_algebra_and_forma_presets()
    print("  [PASS] test_build123d_algebra_and_forma_presets")
    test_max268_gpu_contact_graph_and_section_slicer()
    print("  [PASS] test_max268_gpu_contact_graph_and_section_slicer")
    print("ALL FLINT FORMA123 MAX 26.8 GPU & B-REP CAD TESTS PASSED!")
