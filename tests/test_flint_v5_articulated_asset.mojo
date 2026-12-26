"""Articulated Interactive Asset, Resting Stability & Reference-View Pixel Locking Suite
(`test_flint_v5_articulated_asset.mojo`).

Verifies:
  1. Revolute hinged door sweeping 0° -> 90° cleanly without collision
  2. Obstacle-blocked door detecting exact collision, clamping `suggested_max_limit`, and re-passing
  3. Prismatic sliding drawer sweeping 0.0m -> 0.30m cleanly out of cabinet cavity
  4. Resting CoM + 2D convex support hull stability (stable chest vs tipping top-heavy lamp)
  5. Full PhysAg3D-style `AssetDeliveryReport.to_delivery_json()` contract
  6. SUPRA-Tex-style `lock_reference_view_pixels` in `flint.ml.miku`
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.ml.miku import (
    MikuPbrAtlas,
    ViewCamera,
    ViewSamplingPlan,
    autopack_mesh_uvs,
    build_view_sampling_plan,
    composite_pbr_views,
    lock_reference_view_pixels,
)
from flint.physics.articulated_asset import (
    ArticulatedJoint,
    verify_interactive_asset,
    verify_joint_sweep,
    verify_resting_stability,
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


def test_revolute_door_clear_and_blocked_clamp() raises:
    # Hinge jamb at X in [-0.15, -0.02], door leaf at X in [0.02, 0.82], Y in [0.0, 2.0], Z in [-0.02, 0.02]
    var jamb = _box_mesh(Vec3(-0.085, 1.0, 0.0), Vec3(0.065, 1.0, 0.06))
    var door = _box_mesh(Vec3(0.42, 1.0, 0.0), Vec3(0.40, 0.98, 0.02))
    var hinge = ArticulatedJoint.revolute(
        "door_hinge", "jamb", "door", anchor=Vec3(0.0, 1.0, 0.0), axis=Vec3(0.0, 1.0, 0.0), min_deg=0.0, max_deg=90.0
    )

    var obs_clear = List[NativeMesh]()
    obs_clear.append(jamb.copy())
    var sw_ok = verify_joint_sweep(door, hinge, obs_clear, samples=10)
    assert_true(sw_ok.passed)
    assert_equal(sw_ok.collision_samples, 0)
    assert_true(sw_ok.usable_range_pct > Float32(99.9))

    # Add a side pillar obstacle in the swing path around ~45 deg (X=0.45, Z=-0.45)
    var obs_blocked = List[NativeMesh]()
    obs_blocked.append(jamb.copy())
    obs_blocked.append(_box_mesh(Vec3(0.45, 1.0, -0.45), Vec3(0.12, 1.0, 0.12)))
    var sw_blk = verify_joint_sweep(door, hinge, obs_blocked, samples=13)
    assert_false(sw_blk.passed)
    assert_true(sw_blk.collision_samples > 0)
    assert_true(sw_blk.suggested_max_limit < Float32(60.0))
    assert_true(sw_blk.suggested_max_limit > Float32(15.0))

    # Clamping hinge to suggested_max_limit produces a 100% collision-free sweep!
    var clamped = ArticulatedJoint.revolute(
        "door_hinge", "jamb", "door", anchor=Vec3(0.0, 1.0, 0.0), axis=Vec3(0.0, 1.0, 0.0), min_deg=0.0, max_deg=sw_blk.suggested_max_limit
    )
    assert_true(verify_joint_sweep(door, clamped, obs_blocked, samples=9).passed)


def test_prismatic_drawer_and_resting_stability_and_delivery() raises:
    # Cabinet left/right side walls + sliding drawer pulling out along +Z
    var left_wall = _box_mesh(Vec3(-0.35, 0.4, 0.0), Vec3(0.04, 0.4, 0.30))
    var right_wall = _box_mesh(Vec3(0.35, 0.4, 0.0), Vec3(0.04, 0.4, 0.30))
    var base = _box_mesh(Vec3(0.0, 0.04, 0.0), Vec3(0.39, 0.04, 0.30))
    var drawer = _box_mesh(Vec3(0.0, 0.25, 0.02), Vec3(0.28, 0.12, 0.26))

    var parts = List[NativeMesh]()
    parts.append(base^); parts.append(left_wall^); parts.append(right_wall^); parts.append(drawer^)
    var names = List[String]()
    names.append("base"); names.append("left_wall"); names.append("right_wall"); names.append("drawer")
    var masses = List[Float32]()
    masses.append(Float32(12.0)); masses.append(Float32(5.0)); masses.append(Float32(5.0)); masses.append(Float32(3.0))
    var joints = List[ArticulatedJoint]()
    joints.append(ArticulatedJoint.prismatic("drawer_slide", "base", "drawer", axis=Vec3(0.0, 0.0, 1.0), min_m=0.0, max_m=0.35))

    var deliv = verify_interactive_asset("oak_cabinet", parts, names, masses, joints, floor_y=0.0, sweep_samples=8)
    assert_true(deliv.passed())
    assert_equal(deliv.interaction_status, "verified_interactive")
    assert_equal(deliv.physics_status, "stable_and_clear")
    assert_equal(deliv.motion_kind, "simulated_articulated")
    assert_true(deliv.stability.stable)
    assert_true(deliv.stability.stability_margin_m > Float32(0.20))
    assert_true(deliv.to_delivery_json(compact=True).find("\"verified_interactive\"").or_else(-1) >= 0)

    # Tipping test: narrow foot (X in [-0.1, 0.1]) + heavy overhanging head at X = +0.55!
    var tip_parts = List[NativeMesh]()
    tip_parts.append(_box_mesh(Vec3(0.0, 0.05, 0.0), Vec3(0.10, 0.05, 0.10)))
    tip_parts.append(_box_mesh(Vec3(0.55, 1.20, 0.0), Vec3(0.20, 0.20, 0.20)))
    var tip_masses = List[Float32]()
    tip_masses.append(Float32(1.0)); tip_masses.append(Float32(10.0))
    var stab = verify_resting_stability(tip_parts, tip_masses, floor_y=0.0)
    assert_true(stab.grounded)
    assert_false(stab.stable)
    assert_true(stab.stability_margin_m < Float32(-0.20))


def test_supra_tex_reference_view_pixel_locking() raises:
    var cube = _box_mesh(Vec3(0.0, 0.0, 0.0), Vec3(0.5, 0.5, 0.5))
    _ = autopack_mesh_uvs(cube, padding=0.02)

    var vw = 32
    var vh = 32
    var atlas_sz = 32
    var cam_front = ViewCamera(azimuth_deg=0.0, elevation_deg=0.0, scale=0.85, width=vw, height=vh)
    var cam_side = ViewCamera(azimuth_deg=90.0, elevation_deg=0.0, scale=0.85, width=vw, height=vh)

    # Secondary blended views paint gray (120, 120, 120)
    var gray = List[UInt8](length=vw * vh * 4, fill=UInt8(120))
    for i in range(vw * vh):
        gray[i * 4 + 3] = UInt8(255)
    var plans = List[ViewSamplingPlan]()
    plans.append(build_view_sampling_plan(cube, cam_front, atlas_size=atlas_sz))
    plans.append(build_view_sampling_plan(cube, cam_side, atlas_size=atlas_sz))
    var albs = List[List[UInt8]](); albs.append(gray.copy()); albs.append(gray.copy())
    var orms = List[List[UInt8]](); orms.append(gray.copy()); orms.append(gray.copy())
    var atlas = composite_pbr_views(plans, albs, orms, vw, vh, atlas_sz)

    # Reference view has crisp golden-crimson emblem color (235, 45, 25) + metallic ORM (255, 40, 240)
    var ref_alb = List[UInt8](length=vw * vh * 4, fill=UInt8(255))
    var ref_orm = List[UInt8](length=vw * vh * 4, fill=UInt8(255))
    for i in range(vw * vh):
        ref_alb[i * 4] = UInt8(235); ref_alb[i * 4 + 1] = UInt8(45); ref_alb[i * 4 + 2] = UInt8(25)
        ref_orm[i * 4] = UInt8(255); ref_orm[i * 4 + 1] = UInt8(40); ref_orm[i * 4 + 2] = UInt8(240)

    var locked = lock_reference_view_pixels(cube, cam_front, ref_alb, ref_orm, vw, vh, atlas, min_cos_angle=0.5)
    assert_true(locked > 40)
    var found_locked = False
    for i in range(atlas_sz * atlas_sz):
        if Int(atlas.albedo_rgba[i * 4]) >= 230 and Int(atlas.albedo_rgba[i * 4 + 1]) <= 50:
            assert_true(Int(atlas.orm_rgba[i * 4 + 2]) >= 235)
            found_locked = True
            break
    assert_true(found_locked)


def main() raises:
    test_revolute_door_clear_and_blocked_clamp()
    test_prismatic_drawer_and_resting_stability_and_delivery()
    test_supra_tex_reference_view_pixel_locking()
    print("[PASS] test_flint_v5_articulated_asset (PhysAg3D articulated sweep/stability/delivery + SUPRA-Tex ref-view locking verified!)")