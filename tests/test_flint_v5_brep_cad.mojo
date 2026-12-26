"""Flint Engine v5 Clean-Room B-Rep CAD Kernel & STEP Export Suite (`test_flint_v5_brep_cad.mojo`).

Verifies all 5 clean-room CAD kernel capabilities:
  1. 2D wires + B-Rep constructors (`box`, `cylinder`, `extrude` with holes, `revolve`, `sweep`,
     `shell`, `polysolid_wall`) with exact volume, surface area, Euler characteristic & manifoldness
  2. Exact 64-bit planar BSP booleans (`union`, `subtract`, `intersect`) with T-junction stitching,
     inclusion-exclusion volume identity, `brep_contains_point`, and `brep_pick_face`
  3. All 5 built-in presets + ISO 10303-21 STEP AP214 export (`mm`/`m`, `Y`/`Z`-up, `FACE_BOUND` holes)
  4. Parametric `BRepAssembly` shared instances, `replace_solid` rebuild, mirror, world picking,
     and transactional `mark()` / `rollback()` / `commit()` / `dry_run_validate()`
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Vec2, Vec3
from flint.procedural.brep import (
    BREP_BOOL_INTERSECT,
    BREP_BOOL_SUBTRACT,
    BREP_BOOL_UNION,
    Wire2D,
    brep_boolean,
    brep_box,
    brep_cylinder,
    brep_extrude,
    brep_polysolid_wall,
    brep_shell,
    brep_sweep,
    brep_to_mesh,
    cad_preset_by_name,
    cad_preset_names,
    wire_circle,
    wire_rect,
    wire_slot,
)
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.brep_query import (
    brep_contains_point,
    brep_measure,
    brep_pick_face,
    brep_validate,
)
from flint.procedural.step_export import (
    STEP_UNIT_M,
    STEP_UNIT_MM,
    STEP_UP_Y,
    STEP_UP_Z,
    StepExportConfig,
    export_brep_step,
)


def test_brep_primitives_extrude_revolve_sweep_shell_polysolid() raises:
    # 1. Exact box volume, area, Euler=2, watertight
    var box = brep_box(Float32(2.0), Float32(3.0), Float32(4.0), Vec3(1.0, 2.0, 3.0))
    var mb = brep_measure(box)
    var vb = brep_validate(box)
    assert_true(vb.valid and vb.is_closed and vb.is_manifold)
    assert_true(abs(mb.volume - 24.0) < 1e-3)
    assert_true(abs(mb.surface_area - 52.0) < 1e-3)
    assert_equal(mb.euler_characteristic, 2)
    assert_true((mb.centroid - Vec3(1.0, 2.0, 3.0)).length() < Float32(1e-3))

    # 2. Cylinder
    var cyl = brep_cylinder(Float32(1.0), Float32(2.0), 32)
    var mc = brep_measure(cyl)
    var vc = brep_validate(cyl)
    assert_true(vc.valid and vc.is_closed)
    assert_equal(mc.euler_characteristic, 2)
    assert_true(abs(mc.volume - 6.283185) < 0.1)

    # 3. Extrude with slot wire & inner through-hole
    var slot = wire_slot(Float32(0.12), Float32(0.05), 8)
    var holes = List[Wire2D]()
    holes.append(wire_circle(Float32(0.010), 12, Vec2(Float32(-0.02), Float32(0.0))))
    holes.append(wire_circle(Float32(0.010), 12, Vec2(Float32(0.02), Float32(0.0))))
    var ext = brep_extrude(slot, holes, Float32(0.015))
    var ve = brep_validate(ext)
    var me = brep_measure(ext)
    assert_true(ve.valid and ve.is_closed and ve.is_manifold)
    assert_true(me.volume > 0.0)
    assert_false(brep_contains_point(ext, Vec3(-0.02, 0.007, 0.0)))  # Inside through-hole -> outside solid!
    assert_true(brep_contains_point(ext, Vec3(0.0, 0.007, 0.0)))     # Bridge web between holes -> inside!

    # 4. Revolve (flanged pipe)
    var rev = cad_preset_by_name("flanged_pipe")
    assert_true(brep_validate(rev).valid)

    # 5. Sweep along 3D path (open capped)
    var prof = wire_rect(Float32(0.2), Float32(0.2))
    var path = List[Vec3]()
    path.append(Vec3(0.0, 0.0, 0.0))
    path.append(Vec3(1.0, 0.0, 0.0))
    path.append(Vec3(1.5, 0.6, 0.0))
    path.append(Vec3(1.5, 1.4, 0.0))
    var sw = brep_sweep(prof, path, False)
    var vsw = brep_validate(sw)
    assert_true(vsw.valid and vsw.is_closed)
    assert_true(brep_measure(sw).volume > 0.05)

    # 6. Shell (hollow box volume = outer - inner = 1.0 - 0.8^3 = 0.488)
    var unit_box = brep_box(Float32(1.0), Float32(1.0), Float32(1.0))
    var sh = brep_shell(unit_box, Float32(0.1))
    var vsh = brep_validate(sh)
    var msh = brep_measure(sh)
    assert_true(vsh.valid and vsh.is_closed)
    assert_true(abs(msh.volume - (1.0 - 0.512)) < 0.01)

    # 7. Polysolid architectural wall
    var wpath = List[Vec2]()
    wpath.append(Vec2(Float32(0.0), Float32(0.0)))
    wpath.append(Vec2(Float32(3.0), Float32(0.0)))
    wpath.append(Vec2(Float32(3.0), Float32(2.0)))
    var wall = brep_polysolid_wall(wpath, Float32(0.20), Float32(2.5))
    assert_true(brep_validate(wall).valid)


def test_brep_booleans_and_tjunction_stitching() raises:
    # Exact inclusion-exclusion volume identity on two overlapping boxes:
    # A = [0,2]x[0,2]x[0,2] (V=8), B = [1,3]x[0,2]x[0,2] (V=8), A∩B = [1,2]x[0,2]x[0,2] (V=4)
    # => V(A∪B) = 12, V(A-B) = 4, V(A∩B) = 4
    var a = brep_box(Float32(2.0), Float32(2.0), Float32(2.0), Vec3(1.0, 1.0, 1.0))
    var b = brep_box(Float32(2.0), Float32(2.0), Float32(2.0), Vec3(2.0, 1.0, 1.0))

    var u_res = brep_boolean(a, b, BREP_BOOL_UNION, "A_or_B")
    var s_res = brep_boolean(a, b, BREP_BOOL_SUBTRACT, "A_minus_B")
    var i_res = brep_boolean(a, b, BREP_BOOL_INTERSECT, "A_and_B")

    var vu = brep_validate(u_res[0])
    var vs = brep_validate(s_res[0])
    var vi = brep_validate(i_res[0])
    assert_true(vu.valid and vu.is_closed)
    assert_true(vs.valid and vs.is_closed)
    assert_true(vi.valid and vi.is_closed)

    var mv_u = brep_measure(u_res[0]).volume
    var mv_s = brep_measure(s_res[0]).volume
    var mv_i = brep_measure(i_res[0]).volume
    assert_true(abs(mv_u - 12.0) < 0.05)
    assert_true(abs(mv_s - 4.0) < 0.05)
    assert_true(abs(mv_i - 4.0) < 0.05)
    assert_true(abs((mv_u + mv_i) - 16.0) < 0.05)

    # Box minus through-cylinder bore + point-inside & ray face picking
    var plate = brep_box(Float32(0.10), Float32(0.02), Float32(0.08))
    var bore = brep_cylinder(Float32(0.015), Float32(0.06), 14)
    var sub = brep_boolean(plate, bore, BREP_BOOL_SUBTRACT, "bored_plate")
    assert_true(brep_validate(sub[0]).valid)
    assert_false(brep_contains_point(sub[0], Vec3(0.0, 0.0, 0.0)))
    assert_true(brep_contains_point(sub[0], Vec3(0.035, 0.0, 0.0)))

    var hit = brep_pick_face(sub[0], Vec3(0.035, 1.0, 0.0), Vec3(0.0, -1.0, 0.0))
    assert_true(hit.hit)
    assert_true(hit.normal.y > Float32(0.95))


def test_step_ap214_export_and_presets() raises:
    var names = cad_preset_names()
    assert_equal(len(names), 5)
    for i in range(len(names)):
        var s = cad_preset_by_name(names[i])
        var v = brep_validate(s)
        assert_true(v.valid and v.is_closed)

        var mesh = brep_to_mesh(s)
        assert_true(len(mesh.positions) >= 24)
        assert_true(len(mesh.indices) >= 12)

        var cfg = StepExportConfig(STEP_UNIT_MM, STEP_UP_Z, s.name)
        var exp = export_brep_step(s, cfg)
        assert_true(exp[1].ok and exp[1].watertight)
        assert_true(exp[0].startswith("ISO-10303-21;"))
        assert_true(exp[0].find("MANIFOLD_SOLID_BREP").or_else(-1) >= 0)
        assert_true(exp[0].find("CLOSED_SHELL").or_else(-1) >= 0)
        assert_true(exp[0].find("SI_UNIT(.MILLI.,.METRE.)").or_else(-1) >= 0)
        assert_true(exp[0].find("END-ISO-10303-21;").or_else(-1) >= 0)

    # Verify mounting_plate preserves all 4 holes on top + bottom caps -> 8 FACE_BOUND entities
    var mp = cad_preset_by_name("mounting_plate")
    var exp_m = export_brep_step(mp, StepExportConfig(STEP_UNIT_M, STEP_UP_Y, "mounting_plate"))
    assert_equal(exp_m[1].hole_bound_count, 8)
    assert_true(exp_m[0].find("FACE_BOUND").or_else(-1) >= 0)
    assert_true(exp_m[0].find("SI_UNIT($,.METRE.)").or_else(-1) >= 0)


def test_assembly_instances_mirror_and_transactions() raises:
    var asm = BRepAssembly("BracketAssembly")
    var s_idx = asm.add_solid(brep_box(Float32(1.0), Float32(1.0), Float32(1.0)))
    _ = asm.place_instance("left_block", s_idx, Vec3(-2.0, 0.0, 0.0))
    _ = asm.place_instance("right_block", s_idx, Vec3(2.0, 0.0, 0.0))
    assert_true(asm.mirror_instance("right_block", Vec3(2.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0)))

    var m0 = asm.measure_all()
    assert_true(abs(m0.volume - 2.0) < 1e-3)

    # World-space ray picking identifies the exact instance ID
    var pick = asm.pick_world_face(Vec3(-2.0, 5.0, 0.0), Vec3(0.0, -1.0, 0.0))
    assert_equal(pick[0], "left_block")
    assert_true(pick[1].hit)

    # Transactional mark -> parametric in-place rebuild -> rollback restores exact volume
    var mk = asm.mark()
    assert_true(asm.replace_solid(s_idx, brep_box(Float32(2.0), Float32(2.0), Float32(2.0))))
    assert_true(asm.translate_instance("left_block", Vec3(0.0, 1.0, 0.0)))
    assert_true(abs(asm.measure_all().volume - 16.0) < 1e-2)

    assert_true(asm.rollback(mk))
    assert_true(abs(asm.measure_all().volume - 2.0) < 1e-3)

    # Dry-run validate & commit
    var dry = asm.dry_run_validate(brep_cylinder(Float32(0.5), Float32(1.0), 16))
    assert_true(dry.valid)
    var mk2 = asm.mark()
    assert_true(asm.translate_instance("right_block", Vec3(0.5, 0.0, 0.0)))
    assert_true(asm.commit(mk2))


def main() raises:
    test_brep_primitives_extrude_revolve_sweep_shell_polysolid()
    print("  [PASS] test_brep_primitives_extrude_revolve_sweep_shell_polysolid")
    test_brep_booleans_and_tjunction_stitching()
    print("  [PASS] test_brep_booleans_and_tjunction_stitching")
    test_step_ap214_export_and_presets()
    print("  [PASS] test_step_ap214_export_and_presets")
    test_assembly_instances_mirror_and_transactions()
    print("  [PASS] test_assembly_instances_mirror_and_transactions")
    print("ALL 4 BREP CAD & STEP TESTS PASSED")
