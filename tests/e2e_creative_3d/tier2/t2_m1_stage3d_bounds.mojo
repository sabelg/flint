"""Tier 2 Boundary & Negative E2E Suite: Phase 1 `Stage3D` & `StageMaterial` (Area A1)."""
# PHASES: m1

from std.collections import List
from std.math import abs, isfinite
from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_equal,
    assert_false,
    assert_png_valid_and_non_blank,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.ecs.world import NULL_ENTITY
from flint.render.render_world import RenderWorld, ScalableRenderer
from flint.sketch import Stage3D, StageMaterial


def _make_box(hx: Float32 = 0.5, hy: Float32 = 0.5, hz: Float32 = 0.5) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(hx, hy, hz), bevel=0.04)
    return mb^.finish()


def _make_sphere(r: Float32 = 0.5) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=12, segments=20)
    return mb^.finish()


def _vec3_finite(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


def case_mood_invalid_empty_and_mixed_case() raises:
    var stage = Stage3D(
        "Mood Bounds",
        width=160,
        height=120,
        mood="UNKNOWN_INITIAL_MOOD",
        headless=True,
    )
    assert_equal(stage.active_mood(), "golden_hour", "unknown init mood must fall back to golden_hour")
    _ = stage.add(_make_box(), StageMaterial.pbr(Vec3(0.7, 0.7, 0.7)))

    stage.mood("unknown_mood_123")
    assert_equal(stage.active_mood(), "golden_hour", "unknown mood must fall back to golden_hour")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after unknown mood")

    stage.mood("")
    assert_equal(stage.active_mood(), "golden_hour", "empty mood must fall back to golden_hour")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after empty mood")

    stage.mood("NEON_RAIN")
    assert_equal(stage.active_mood(), "neon_rain", "uppercase NEON_RAIN should normalize")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after NEON_RAIN")

    stage.mood("Golden_Hour")
    assert_equal(stage.active_mood(), "golden_hour", "mixed-case Golden_Hour should normalize")
    stage.mood("OVERCAST_STUDIO")
    assert_equal(stage.active_mood(), "overcast_studio", "uppercase OVERCAST_STUDIO should normalize")
    stage.mood("Moonlit_Fog")
    assert_equal(stage.active_mood(), "moonlit_fog", "mixed-case Moonlit_Fog should normalize")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after mixed-case moods")
    stage.app.shutdown()


def case_empty_scene_frame_all_and_extreme_camera() raises:
    var nan32 = Float32(0.0) / Float32(0.0)
    var stage = Stage3D("Camera Bounds", width=160, height=120, headless=True)

    # Empty scene frame_all with 0, negative, huge, and NaN padding
    var paddings: List[Float32] = [Float32(0.0), Float32(-5.0), Float32(1e6), nan32]
    for i in range(len(paddings)):
        stage.frame_all(padding=paddings[i])
        var eye = stage.camera_eye()
        var tgt = stage.camera_target()
        assert_true(_vec3_finite(eye) and _vec3_finite(tgt), "empty frame_all camera must stay finite")
        assert_true((eye - tgt).length() >= Float32(0.5), "empty frame_all arm must remain non-degenerate")

    # Degenerate eye == target and extreme/NaN FOV
    stage.set_camera(Vec3(1.0, 2.0, 3.0), Vec3(1.0, 2.0, 3.0), fov_deg=1.0)
    var eye_eq = stage.camera_eye()
    var tgt_eq = stage.camera_target()
    assert_true(_vec3_finite(eye_eq) and _vec3_finite(tgt_eq), "eye==target fov=1.0 must stay finite")
    assert_true((eye_eq - tgt_eq).length() >= Float32(0.30), "eye==target must separate camera from target")

    stage.set_camera(Vec3(0.0, 4.0, 6.0), Vec3(0.0, 0.0, 0.0), fov_deg=200.0)
    assert_true(_vec3_finite(stage.camera_eye()), "fov=200.0 must stay finite")

    stage.set_camera(Vec3(-3.0, 2.0, 4.0), Vec3(0.0, 0.0, 0.0), fov_deg=nan32)
    assert_true(_vec3_finite(stage.camera_eye()), "NaN fov must stay finite")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after extreme camera settings")
    stage.app.shutdown()


def case_degenerate_viewport_invalid_handles_and_empty_mesh() raises:
    var tiny = Stage3D("Tiny Viewport", width=0, height=0, headless=True)
    assert_true(tiny.width() >= 64, "width=0 must clamp >= 64")
    assert_true(tiny.height() >= 64, "height=0 must clamp >= 64")
    tiny.app.shutdown()

    var neg = Stage3D("Negative Viewport", width=-120, height=-80, headless=True)
    assert_true(neg.width() >= 64, "negative width must clamp >= 64")
    assert_true(neg.height() >= 64, "negative height must clamp >= 64")

    # Invalid parents, empty NativeMesh, and invalid handle setters/getters
    var h0 = neg.add(NativeMesh(), StageMaterial.pbr(), parent=-99)
    var h1 = neg.add(_make_box(), StageMaterial.pbr(Vec3(0.4, 0.6, 0.8)), parent=99999)
    assert_true(h0 >= 0 and h1 >= 0, "invalid parent should safely attach at root and return valid handle")
    assert_true(neg.entity_of(-1) == NULL_ENTITY, "entity_of(-1) must return NULL_ENTITY")
    assert_true(neg.entity_of(99999) == NULL_ENTITY, "entity_of(99999) must return NULL_ENTITY")
    assert_true(neg.entity_of(h1) != NULL_ENTITY, "valid handle must resolve to entity")

    neg.set_pos(-1, Vec3(1.0, 2.0, 3.0))
    neg.set_rot(99999, Vec3(10.0, 20.0, 30.0))
    neg.set_scale(-5, Vec3(2.0, 2.0, 2.0))
    neg.frame_all(padding=-1.0)
    assert_true(neg.step(Float32(1.0 / 60.0)), "step after invalid handle ops and empty mesh")
    neg.app.shutdown()


def case_lights_particles_water_inverted_bounds(tmp_dir: String) raises:
    var stage = Stage3D("Env Bounds", width=192, height=144, mood="overcast_studio", headless=True)
    _ = stage.add(_make_box(2.0, 0.2, 2.0), StageMaterial.pbr(Vec3(0.55, 0.50, 0.45)), pos=Vec3(0.0, -0.4, 0.0))
    _ = stage.add(_make_sphere(0.6), StageMaterial.pbr(Vec3(0.85, 0.40, 0.20)), pos=Vec3(0.0, 0.6, 0.0))
    stage.sun(40.0, 28.0, Vec3(1.0, 0.95, 0.9), intensity=-2.0)

    # Zero/negative intensity & radius, degenerate spot pos==target, inner > outer
    var pl = stage.point_light(Vec3(1.0, 2.0, 1.0), Vec3(1.0, 0.6, 0.2), intensity=-10.0, radius=0.0)
    var sl = stage.spot_light(
        Vec3(0.0, 3.0, 0.0),
        Vec3(0.0, 3.0, 0.0),
        Vec3(0.3, 0.7, 1.0),
        intensity=-5.0,
        radius=-1.0,
        inner_deg=80.0,
        outer_deg=10.0,
    )
    assert_true(pl >= 0 and sl >= 0, "clamped lights should still return valid handle")

    # Unknown particle preset + negative rate (clamped to 0) + zero scale
    var pe_neg = stage.particles("unknown_emitter_xyz", pos=Vec3(0.0, 1.0, 0.0), rate=-5.0, scale=0.0)
    var pe_zero_scale = stage.particles("unknown_emitter_xyz", pos=Vec3(0.0, 1.0, 0.0), rate=10.0, scale=0.0)
    assert_true(pe_neg >= 0 and pe_zero_scale >= 0, "particles with unknown preset / neg rate / zero scale should return valid emitter indices")

    # Water plane with inverted bounds and negative wave_scale / foam
    stage.water_plane(
        y=-0.1,
        wave_scale=-1.0,
        foam=-0.5,
        bounds_min_xz=(Float32(10.0), Float32(10.0)),
        bounds_max_xz=(Float32(-10.0), Float32(-10.0)),
    )
    stage.frame_all()
    assert_true(stage.step(Float32(1.0 / 60.0)), "step with clamped lights/particles/water")

    var rw_opt = stage.app.resources.get_ptr[RenderWorld]()
    assert_true(Bool(rw_opt), "RenderWorld resource must exist")
    assert_equal(len(rw_opt.value()[unsafe_offset=0].cluster_lights), 2, "both clamped lights spawned")
    assert_equal(len(rw_opt.value()[unsafe_offset=0].particle_emitters), 1, "negative rate emits 0 and unknown+zero-scale emits 1")

    var shot_path = tmp_dir + "/lights_water_bounds.png"
    assert_true(stage.capture_shot(shot_path), "capture_shot after extreme env bounds must succeed")
    _ = assert_png_valid_and_non_blank(shot_path, 64, 64, 4, "env bounds PNG must be valid and non-blank")
    stage.app.shutdown()


def case_tweaks_inverted_minmax_and_missing_keys() raises:
    var stage = Stage3D("Tweak Bounds", width=160, height=120, headless=True)
    _ = stage.add(_make_box(), StageMaterial.pbr())

    # Inverted min > max, out-of-range default, negative step
    var idx_num = stage.tweak_number("inv_num", 50.0, 10.0, 2.0, -1.0)
    assert_true(idx_num >= 0, "inverted tweak_number must register")
    var v_num = stage.tweak_get("inv_num")
    assert_true(isfinite(v_num) and v_num >= Float32(2.0) and v_num <= Float32(10.0), "inv_num must clamp into [2, 10]")

    var idx_int = stage.tweak_int("inv_int", -5, 10, 2)
    assert_true(idx_int >= 0, "inverted tweak_int must register")
    var v_int = stage.tweak_get_int("inv_int")
    assert_true(v_int >= 2 and v_int <= 10, "inv_int must clamp into [2, 10]")

    var idx_ch = stage.tweak_choice("single_choice", ["only"], 99)
    assert_true(idx_ch >= 0, "out-of-bounds choice default must register")
    assert_equal(stage.tweak_option("single_choice"), "only", "choice default=99 must clamp to 'only'")

    # Missing tweak queries must not crash and must return safe defaults
    assert_equal(stage.tweak_get("missing_tweak"), Float32(0.0))
    assert_equal(stage.tweak_get_int("missing_tweak"), 0)
    assert_false(stage.tweak_on("missing_tweak"))
    assert_equal(stage.tweak_option("missing_tweak"), "")
    assert_false(stage.tweak_fired("missing_tweak"))
    assert_false(stage.tweak_set("missing_tweak", 3.14))
    stage.tweak_press("missing_tweak")

    assert_true(stage.step(Float32(1.0 / 60.0)), "step after tweak boundary checks")
    stage.app.shutdown()


def case_material_capacity_and_extreme_pbr_clamping() raises:
    # Extreme PBR / glass / cel / emissive parameter clamping
    var pbr_ext = StageMaterial.pbr(
        color=Vec3(-1.0, 4.0, 0.5),
        roughness=-1.0,
        metallic=2.5,
        clearcoat=5.0,
        opacity=-0.5,
    )
    assert_true(pbr_ext.asset.roughness >= Float32(0.04) and pbr_ext.asset.roughness <= Float32(1.0), "roughness clamped [0.04, 1.0]")
    assert_true(pbr_ext.asset.metallic >= Float32(0.0) and pbr_ext.asset.metallic <= Float32(1.0), "metallic clamped [0.0, 1.0]")
    assert_true(pbr_ext.asset.clearcoat >= Float32(0.0) and pbr_ext.asset.clearcoat <= Float32(1.0), "clearcoat clamped [0.0, 1.0]")
    assert_true(pbr_ext.asset.opacity >= Float32(0.0) and pbr_ext.asset.opacity <= Float32(1.0), "opacity clamped [0.0, 1.0]")

    var emi_neg = StageMaterial.emissive(Vec3(1.0, 0.5, 0.2), intensity=-5.0)
    assert_true(emi_neg.asset.emissive.x >= Float32(0.0), "negative emissive intensity clamped >= 0")

    var gl_ext = StageMaterial.glass(tint=Vec3(2.0, -0.5, 0.5), roughness=-1.0, ior=0.2, opacity=-1.0, density=-2.0)
    assert_true(gl_ext.glass_params.ior >= Float32(1.0) and gl_ext.glass_params.ior <= Float32(3.0), "glass IOR clamped [1.0, 3.0]")
    assert_true(gl_ext.glass_params.roughness >= Float32(0.02), "glass roughness clamped >= 0.02")

    var cel_ext = StageMaterial.cel(outline_px=-4.0, roughness=9.0)
    assert_true(cel_ext.cel_params.outline_width_px >= Float32(0.0), "cel outline_px clamped >= 0")
    assert_true(
        cel_ext.asset.roughness >= Float32(0.04) and cel_ext.asset.roughness <= Float32(1.0),
        "cel roughness clamped [0.04, 1.0]",
    )

    # Table capacity stress: >32 distinct glass materials & >64 distinct cel materials
    var stage = Stage3D("Material Capacity", width=160, height=120, headless=True)
    _ = stage.add(_make_box(), StageMaterial.pbr())
    assert_true(stage.step(Float32(1.0 / 60.0)), "initial step before material table fill")

    var ren_ptr = stage.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(ren_ptr), "ScalableRenderer must exist")
    var on_vulkan = ren_ptr.value()[unsafe_offset=0].uses_vulkan()

    var glass_ok = 0
    var glass_rejected = 0
    for i in range(36):
        var t = Float32(i) / Float32(36.0)
        var gm = StageMaterial.glass(
            tint=Vec3(0.2 + 0.7 * t, 0.9 - 0.5 * t, 0.5 + 0.4 * t),
            roughness=0.03 + 0.01 * Float32(i % 10),
            ior=1.1 + 0.04 * Float32(i),
            opacity=0.10,
        )
        var gid = stage.register_material(gm)
        if gid >= 0:
            glass_ok += 1
        else:
            glass_rejected += 1
    assert_true(glass_ok >= 32, "at least 32 glass materials should register cleanly")
    if on_vulkan:
        assert_true(glass_rejected >= 1, "Vulkan glass table >32 must reject gracefully with -1")

    var cel_ok = 0
    var cel_rejected = 0
    for i in range(70):
        var t = Float32(i) / Float32(70.0)
        var cm = StageMaterial.cel(
            color=Vec3(0.1 + 0.8 * t, 0.8 - 0.6 * t, 0.3 + 0.5 * t),
            outline_px=1.0 + 0.1 * Float32(i),
        )
        var cid = stage.register_material(cm)
        if cid >= 0:
            cel_ok += 1
        else:
            cel_rejected += 1
    assert_true(cel_ok >= 64, "at least 64 cel materials should register cleanly")
    if on_vulkan:
        assert_true(cel_rejected >= 1, "Vulkan cel table >64 must reject gracefully with -1")

    assert_true(stage.step(Float32(1.0 / 60.0)), "stage remains healthy after material table saturation")
    stage.app.shutdown()


def main() raises:
    var runner = CreativeSuiteRunner("t2_m1_stage3d_bounds")
    var tmp_dir = make_tmp_dir("t2_m1_stage3d")

    try:
        case_mood_invalid_empty_and_mixed_case()
        runner.pass_case("m1_mood_invalid_empty_and_mixed_case")
    except e:
        runner.fail_case("m1_mood_invalid_empty_and_mixed_case", String(e))

    try:
        case_empty_scene_frame_all_and_extreme_camera()
        runner.pass_case("m1_empty_scene_frame_all_and_extreme_camera")
    except e:
        runner.fail_case("m1_empty_scene_frame_all_and_extreme_camera", String(e))

    try:
        case_degenerate_viewport_invalid_handles_and_empty_mesh()
        runner.pass_case("m1_degenerate_viewport_invalid_handles_and_empty_mesh")
    except e:
        runner.fail_case("m1_degenerate_viewport_invalid_handles_and_empty_mesh", String(e))

    try:
        case_lights_particles_water_inverted_bounds(tmp_dir)
        runner.pass_case("m1_lights_particles_water_inverted_bounds")
    except e:
        runner.fail_case("m1_lights_particles_water_inverted_bounds", String(e))

    try:
        case_tweaks_inverted_minmax_and_missing_keys()
        runner.pass_case("m1_tweaks_inverted_minmax_and_missing_keys")
    except e:
        runner.fail_case("m1_tweaks_inverted_minmax_and_missing_keys", String(e))

    try:
        case_material_capacity_and_extreme_pbr_clamping()
        runner.pass_case("m1_material_capacity_and_extreme_pbr_clamping")
    except e:
        runner.fail_case("m1_material_capacity_and_extreme_pbr_clamping", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
