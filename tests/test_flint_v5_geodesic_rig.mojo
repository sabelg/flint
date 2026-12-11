"""Tests for Geodesic Voxel Auto-Binding, Closed-Loop Constraints & Contact Sheet (`flint.anim.geodesic_rig`)."""
from std.math import abs, cos, sin
from std.testing import assert_equal, assert_true
from flint.anim.geodesic_rig import (
    CONSTRAINT_DISTANCE,
    CONSTRAINT_GEAR_RATIO,
    CONSTRAINT_HINGE_LIMIT,
    RigBoneSegment,
    RigConstraint,
    bind_mesh_geodesic_voxel,
    render_animation_contact_sheet,
    solve_rig_constraints,
)
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.brush_level import BrushLevel


def test_geodesic_voxel_prevents_leg_bleed() raises:
    # Build an inverted-U biped pelvis + two closely spaced legs (gap = 0.25m between inner thighs)
    # Left leg at X in [-0.45, -0.15], right leg at X in [+0.15, +0.45], joined ONLY by pelvis at Y in [0.9, 1.25]
    var lvl = BrushLevel()
    _ = lvl.add_box(Vec3(-0.45, 0.0, -0.15), Vec3(-0.15, 0.95, 0.15))  # Left leg
    _ = lvl.add_box(Vec3(0.15, 0.0, -0.15), Vec3(0.45, 0.95, 0.15))    # Right leg
    _ = lvl.add_box(Vec3(-0.45, 0.90, -0.15), Vec3(0.45, 1.25, 0.15))  # Pelvis bridge
    var biped = lvl.build_mesh()

    var bones = List[RigBoneSegment]()
    bones.append(RigBoneSegment("pelvis", -1, Vec3(0.0, 0.95, 0.0), Vec3(0.0, 1.20, 0.0), Float32(0.10)))
    bones.append(RigBoneSegment("left_leg", 0, Vec3(-0.30, 0.90, 0.0), Vec3(-0.30, 0.05, 0.0), Float32(0.09)))
    bones.append(RigBoneSegment("right_leg", 0, Vec3(0.30, 0.90, 0.0), Vec3(0.30, 0.05, 0.0), Float32(0.09)))

    var bound = bind_mesh_geodesic_voxel(biped, bones, 26, Float32(3.5))
    assert_true(bound.occupied_voxels > 100, "Voxelized biped has solid interior")
    assert_equal(bound.bound_vertices, biped.vertex_count())
    assert_equal(len(bound.mesh.joints), biped.vertex_count() * 4)
    assert_equal(len(bound.mesh.weights), biped.vertex_count() * 4)

    # Check inner-bottom vertices of left leg (X < -0.1, Y < 0.2): dominant bone MUST be left_leg (1)
    # with minimal geodesic bleed from right_leg (2) even though Euclidean distance across the air gap is tiny!
    var left_checked = 0
    var right_checked = 0
    for i in range(bound.mesh.vertex_count()):
        var x = bound.mesh.positions[i * 3]
        var y = bound.mesh.positions[i * 3 + 1]
        var wsum = (
            bound.mesh.weights[i * 4]
            + bound.mesh.weights[i * 4 + 1]
            + bound.mesh.weights[i * 4 + 2]
            + bound.mesh.weights[i * 4 + 3]
        )
        assert_true(abs(wsum - Float32(1.0)) < Float32(1.0e-3), "Weights normalized to 1.0")
        if y < Float32(0.15) and x < Float32(-0.1):
            left_checked += 1
            assert_equal(Int(bound.mesh.joints[i * 4]), 1)
            assert_true(bound.mesh.weights[i * 4] > Float32(0.85), "Left ankle strongly bound to left_leg without air-gap bleed")
        elif y < Float32(0.15) and x > Float32(0.1):
            right_checked += 1
            assert_equal(Int(bound.mesh.joints[i * 4]), 2)
            assert_true(bound.mesh.weights[i * 4] > Float32(0.85), "Right ankle strongly bound to right_leg")
    assert_true(left_checked > 0 and right_checked > 0)


def test_closed_loop_constraints_and_contact_sheet() raises:
    # Closed-loop 3-node linkage + 2:1 gear ratio + hinge limit
    var pos: List[Vec3] = [Vec3(0, 0, 0), Vec3(1.4, 0.2, 0), Vec3(1.0, 1.5, 0)]
    var angles: List[Float32] = [Float32(1.0), Float32(0.0), Float32(2.5)]
    var pinned: List[Bool] = [True, False, False]
    var cons = List[RigConstraint]()
    cons.append(RigConstraint(CONSTRAINT_DISTANCE, 0, 1, Float32(1.0)))
    cons.append(RigConstraint(CONSTRAINT_DISTANCE, 1, 2, Float32(1.0)))
    cons.append(RigConstraint(CONSTRAINT_DISTANCE, 2, 0, Float32(1.0)))
    cons.append(RigConstraint(CONSTRAINT_GEAR_RATIO, 0, 1, Float32(2.0)))
    cons.append(RigConstraint(CONSTRAINT_HINGE_LIMIT, 2, 2, Float32(0.0), Float32(-1.0), Float32(1.2)))

    var resid = solve_rig_constraints(pos, angles, pinned, cons, 24)
    assert_true(resid < Float32(1.0e-3), "Closed-loop equilateral triangle & gear ratio converged")
    assert_true(abs((pos[1] - pos[0]).length() - Float32(1.0)) < Float32(2.0e-3))
    assert_true(abs((pos[2] - pos[0]).length() - Float32(1.0)) < Float32(2.0e-3))
    assert_true(abs(angles[1] - Float32(2.0)) < Float32(1.0e-4), "2:1 gear ratio exact")
    assert_true(abs(angles[2] - Float32(1.2)) < Float32(1.0e-4), "Hinge clamped at max limit")

    # Render an 8-frame zero-GPU contact-sheet PNG
    var frames = List[NativeMesh]()
    var frame_bones = List[List[RigBoneSegment]]()
    for fi in range(8):
        var t = Float32(fi) / Float32(7.0)
        var lvl = BrushLevel()
        var swing = sin(t * Float32(6.28318)) * Float32(0.3)
        _ = lvl.add_box(Vec3(-0.3 + swing, 0.0, -0.2), Vec3(0.3 + swing, 1.2, 0.2))
        frames.append(lvl.build_mesh())
        var fb = List[RigBoneSegment]()
        fb.append(RigBoneSegment("spine", -1, Vec3(swing, 0.1, 0.0), Vec3(swing, 1.1, 0.0)))
        frame_bones.append(fb^)

    var sheet = render_animation_contact_sheet(frames, frame_bones, 96, 96, 4)
    assert_equal(sheet.width, 384)
    assert_equal(sheet.height, 192)
    assert_equal(sheet.frame_count, 8)
    assert_true(sheet.total_covered_pixels > 4000, "All 8 contact-sheet frames rasterized")
    # Valid PNG header signature: 0x89 'P' 'N' 'G'
    assert_true(len(sheet.png_bytes) > 512)
    assert_equal(Int(sheet.png_bytes[0]), 0x89)
    assert_equal(Int(sheet.png_bytes[1]), 0x50)
    assert_equal(Int(sheet.png_bytes[2]), 0x4E)
    assert_equal(Int(sheet.png_bytes[3]), 0x47)


def test_bone_outside_component_keeps_distance() raises:
    var level = BrushLevel()
    _ = level.add_box(Vec3(-0.1, 0, -0.1), Vec3(0.1, 1, 0.1))
    var mesh = level.build_mesh()
    var bones = List[RigBoneSegment]()
    bones.append(RigBoneSegment("local", -1, Vec3(0, 0, 0), Vec3(0, 1, 0)))
    bones.append(RigBoneSegment("far", -1, Vec3(2, 0, 0), Vec3(2, 1, 0)))
    var bound = bind_mesh_geodesic_voxel(mesh, bones)
    for i in range(len(bound.mesh.weights)):
        if bound.mesh.joints[i] == 1:
            assert_true(bound.mesh.weights[i] < 0.02, "remote limb influences a separate fitted part")


def main() raises:
    test_bone_outside_component_keeps_distance()
    test_geodesic_voxel_prevents_leg_bleed()
    test_closed_loop_constraints_and_contact_sheet()
    print("[PASS] test_flint_v5_geodesic_rig")
