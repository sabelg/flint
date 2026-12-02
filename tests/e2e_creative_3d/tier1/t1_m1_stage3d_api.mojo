# PHASES: m1
"""Tier 1 Feature Coverage: Area A1 — Stage3D Public API, Camera, Tweaks, Moods, Lights/Water/Particles & Renderer Wrappers (F1, F2, F3, F5, F6, F7)."""

from std.math import abs, isfinite
from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_approx,
    assert_equal,
    assert_false,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import env_flag, file_size
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_npr_cel import AaaCelParams
from flint.render.material_graph import MaterialAsset
from flint.render.render_world import (
    BrunetonAtmosphereParams,
    RENDER_TIER_0_HEADLESS_SIMD,
    ScalableRenderer,
)
from flint.sketch import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    STAGE_MAT_SURFACE_SHADER,
    Stage3D,
    StageMaterial,
    hex_to_linear,
)


def _make_box(hx: Float32 = 0.5, hy: Float32 = 0.5, hz: Float32 = 0.5) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(hx, hy, hz), bevel=0.04)
    return mb^.finish()


def _make_sphere(r: Float32 = 0.5) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=12, segments=20)
    return mb^.finish()


def _make_moved_stage() -> Stage3D:
    var s = Stage3D(
        "Moved Stage",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )
    var root = s.group("root", pos=Vec3(10.0, 0.0, 0.0))
    var mat = StageMaterial.pbr(Vec3(0.7, 0.4, 0.2), roughness=0.5, metallic=0.1)
    _ = s.add(
        _make_box(0.5, 0.5, 0.5),
        mat,
        pos=Vec3(2.0, 1.0, 0.0),
        rot_deg=Vec3(0.0, 45.0, 0.0),
        scale=Vec3(1.5, 1.0, 1.0),
        parent=root,
    )
    return s^


def _on_test_frame(mut stage: Stage3D, dt: Float32):
    var calls = stage.tweak_get_int("cb.calls")
    _ = stage.tweak_set("cb.calls", Float32(calls + 1))
    _ = stage.tweak_set("cb.time", stage.time_sec)
    _ = stage.tweak_set("cb.dt", dt)


def _case_init_and_move_safety() raises:
    var stage = _make_moved_stage()
    assert_equal(stage.width(), 320)
    assert_equal(stage.height(), 180)
    assert_equal(stage.active_mood(), "golden_hour")
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan renderer")
    assert_true(stage.step(Float32(1.0 / 60.0)), "stage.step failed after move")
    stage.app.shutdown()


def _case_materials_and_color(tmp_dir: String) raises:
    assert_equal(STAGE_MAT_PBR, 0)
    assert_equal(STAGE_MAT_GLASS, 1)
    assert_equal(STAGE_MAT_CEL, 2)
    assert_equal(STAGE_MAT_SURFACE_SHADER, 3)

    var lin = hex_to_linear(0xFFFF8040)
    assert_true(lin.x > Float32(0.95), "red channel linear expected > 0.95")
    assert_true(lin.y > Float32(0.18) and lin.y < Float32(0.26), "green linear mismatch")
    assert_true(lin.z > Float32(0.03) and lin.z < Float32(0.08), "blue linear mismatch")

    var m_pbr = StageMaterial.pbr(Vec3(0.85, 0.22, 0.14), roughness=0.35, metallic=0.1, clearcoat=0.2)
    assert_equal(m_pbr.kind, STAGE_MAT_PBR)
    assert_equal(m_pbr.mat_id, -1)

    var m_hex = StageMaterial.pbr_hex(0xFF3366CC, roughness=0.4, metallic=0.1)
    assert_equal(m_hex.kind, STAGE_MAT_PBR)
    assert_true(m_hex.asset.base_color.z > m_hex.asset.base_color.x)

    var m_emi = StageMaterial.emissive(Vec3(0.2, 0.85, 1.0), intensity=5.0)
    assert_equal(m_emi.kind, STAGE_MAT_PBR)
    assert_true(m_emi.asset.emissive.z > Float32(4.0))

    var m_glass = StageMaterial.glass(Vec3(0.7, 0.95, 1.0), roughness=0.05, ior=1.52, opacity=0.0)
    assert_equal(m_glass.kind, STAGE_MAT_GLASS)
    assert_true(m_glass.asset.opacity >= Float32(0.25))

    var m_from_glass = StageMaterial.from_glass(AaaGlassParams(material_id=0, ior=1.33))
    assert_equal(m_from_glass.kind, STAGE_MAT_GLASS)

    var m_cel = StageMaterial.cel(Vec3(0.15, 0.45, 0.92), outline_px=2.5)
    assert_equal(m_cel.kind, STAGE_MAT_CEL)
    var m_toon = StageMaterial.toon(Vec3(0.3, 0.7, 0.4))
    assert_equal(m_toon.kind, STAGE_MAT_CEL)
    var m_from_cel = StageMaterial.from_cel(AaaCelParams(), MaterialAsset(base_color=Vec3(0.2, 0.3, 0.4)))
    assert_equal(m_from_cel.kind, STAGE_MAT_CEL)

    var m_asset = StageMaterial.from_asset(MaterialAsset(base_color=Vec3(0.9, 0.1, 0.2)))
    assert_equal(m_asset.kind, STAGE_MAT_PBR)

    var list_mats = List[StageMaterial]()
    list_mats.append(m_cel.copy())
    list_mats.append(m_glass.copy())
    assert_equal(len(list_mats), 2)
    assert_equal(list_mats[0].kind, STAGE_MAT_CEL)
    assert_equal(list_mats[1].kind, STAGE_MAT_GLASS)

    var stage = Stage3D("Materials Reg A", width=160, height=120, mood="overcast_studio", headless=True)
    _ = stage.add(_make_sphere(0.8), m_pbr)
    stage.set_camera(Vec3(0.0, 0.3, 2.4), Vec3(0.0, 0.0, 0.0))

    var g_copy = m_glass.copy()
    var gid0 = stage.register_material(g_copy)
    var gid1 = stage.register_material(g_copy)
    assert_true(gid0 >= 0)
    assert_equal(gid0, gid1)

    var c_copy = m_cel.copy()
    var cid0 = stage.register_material(c_copy)
    assert_true(cid0 >= 0)
    assert_true(cid0 != gid0)

    var mat_a_png = tmp_dir + "/m1_mat_a.png"
    assert_true(stage.capture_shot(mat_a_png), "mat_a capture failed")
    stage.app.shutdown()

    var stage_b = Stage3D("Materials Reg B", width=160, height=120, mood="overcast_studio", headless=True)
    _ = stage_b.add(_make_sphere(0.8), m_cel)
    stage_b.set_camera(Vec3(0.0, 0.3, 2.4), Vec3(0.0, 0.0, 0.0))
    var mat_b_png = tmp_dir + "/m1_mat_b.png"
    assert_true(stage_b.capture_shot(mat_b_png), "mat_b capture failed")
    stage_b.app.shutdown()

    _ = assert_png_valid_and_non_blank(mat_a_png, 160, 120, 8)
    _ = assert_png_valid_and_non_blank(mat_b_png, 160, 120, 8)
    assert_pngs_differ(mat_a_png, mat_b_png, min_diff_frac=0.01, msg="distinct StageMaterial descriptors must render differently")


def _case_hierarchy_and_transforms(tmp_dir: String) raises:
    var stage = Stage3D("Hierarchy", width=200, height=150, mood="overcast_studio", headless=True)
    var parent_grp = stage.group("parent_grp", pos=Vec3(4.0, 1.0, -2.0))
    var child_grp = stage.group("child_grp", pos=Vec3(1.0, 2.0, 0.0), parent=parent_grp)
    var h_box = stage.add(
        _make_box(0.55, 0.55, 0.55),
        StageMaterial.pbr(Vec3(0.88, 0.40, 0.18), roughness=0.4),
        pos=Vec3(0.5, 0.0, 1.0),
        parent=child_grp,
    )
    assert_true(parent_grp >= 0 and child_grp > parent_grp and h_box > child_grp)

    stage.frame_all(padding=1.2)
    var tgt_before = stage.camera_target()
    assert_approx(tgt_before.x, Float32(5.5), Float32(0.5), "initial composed x via frame_all")
    assert_approx(tgt_before.y, Float32(3.0), Float32(0.5), "initial composed y via frame_all")
    assert_approx(tgt_before.z, Float32(-1.0), Float32(0.5), "initial composed z via frame_all")

    stage.set_camera(Vec3(5.5, 3.3, 2.5), Vec3(5.5, 3.0, -1.0))
    var before_png = tmp_dir + "/m1_hier_before.png"
    assert_true(stage.capture_shot(before_png), "hierarchy before capture failed")

    stage.set_pos(parent_grp, Vec3(10.0, 0.0, 0.0))
    stage.set_rot(h_box, Vec3(0.0, 30.0, 0.0))
    stage.set_scale(h_box, Vec3(1.2, 1.2, 1.2))
    var after_png = tmp_dir + "/m1_hier_after.png"
    assert_true(stage.capture_shot(after_png), "hierarchy after capture failed")

    stage.frame_all(padding=1.2)
    var tgt_after = stage.camera_target()
    assert_approx(tgt_after.x, Float32(11.5), Float32(0.5), "updated composed x via frame_all")
    assert_approx(tgt_after.y, Float32(2.0), Float32(0.5), "updated composed y via frame_all")
    assert_approx(tgt_after.z, Float32(1.0), Float32(0.5), "updated composed z via frame_all")

    var reframed_png = tmp_dir + "/m1_hier_reframed.png"
    assert_true(stage.capture_shot(reframed_png), "hierarchy reframed capture failed")
    stage.run(max_frames=2)

    _ = assert_png_valid_and_non_blank(before_png, 200, 150, 8)
    _ = assert_png_valid_and_non_blank(after_png, 200, 150, 8)
    _ = assert_png_valid_and_non_blank(reframed_png, 200, 150, 8)
    assert_pngs_differ(before_png, after_png, min_diff_frac=0.01, msg="moving parent group must visibly displace child mesh")


def _case_camera_frame_all_and_set_camera() raises:
    var empty = Stage3D("Empty Cam", width=320, height=180, headless=True)
    empty.frame_all()
    var e_eye = empty.camera_eye()
    var e_tgt = empty.camera_target()
    assert_true(
        isfinite(e_eye.x) and isfinite(e_eye.y) and isfinite(e_eye.z),
        "empty frame_all eye must be finite",
    )
    assert_true((e_eye - e_tgt).length() > Float32(0.5), "empty frame_all distance too small")
    empty.app.shutdown()

    var stage = Stage3D("Populated Cam", width=320, height=180, headless=True)
    var mat = StageMaterial.pbr(Vec3(0.8, 0.5, 0.3))
    _ = stage.add(_make_box(0.5, 0.5, 0.5), mat, pos=Vec3(8.0, 2.0, -4.0))
    _ = stage.add(_make_sphere(0.5), mat, pos=Vec3(12.0, 4.0, -4.0))
    stage.frame_all(padding=1.2)
    var tgt = stage.camera_target()
    var eye = stage.camera_eye()
    assert_true(abs(tgt.x - Float32(10.0)) < Float32(0.75), "frame_all x centroid mismatch")
    assert_true(abs(tgt.y - Float32(3.0)) < Float32(0.75), "frame_all y centroid mismatch")
    assert_true((eye - tgt).length() > Float32(1.0))

    var new_eye = Vec3(0.0, 5.0, 12.0)
    var new_tgt = Vec3(1.0, 1.0, 0.0)
    stage.set_camera(new_eye, new_tgt, fov_deg=45.0)
    var got_eye = stage.camera_eye()
    var got_tgt = stage.camera_target()
    assert_approx(got_eye.x, new_eye.x, Float32(0.05))
    assert_approx(got_eye.y, new_eye.y, Float32(0.05))
    assert_approx(got_eye.z, new_eye.z, Float32(0.05))
    assert_approx(got_tgt.x, new_tgt.x, Float32(0.05))
    assert_approx(got_tgt.y, new_tgt.y, Float32(0.05))
    assert_approx(got_tgt.z, new_tgt.z, Float32(0.05))
    stage.app.shutdown()


def _case_all_six_mood_presets(tmp_dir: String) raises:
    var stage = Stage3D("Moods", width=160, height=120, headless=True)
    _ = stage.add(_make_box(3.0, 0.15, 3.0), StageMaterial.pbr(Vec3(0.55, 0.52, 0.48), roughness=0.7), pos=Vec3(0.0, -0.5, 0.0))
    _ = stage.add(_make_sphere(0.75), StageMaterial.pbr(Vec3(0.8, 0.6, 0.35), roughness=0.25, metallic=0.6), pos=Vec3(0.0, 0.6, 0.0))
    stage.set_camera(Vec3(0.0, 1.4, 4.0), Vec3(0.0, 0.3, 0.0))

    var presets: List[String] = [
        "golden_hour",
        "overcast_studio",
        "neon_rain",
        "moonlit_fog",
        "stylized_meadow",
        "void_gallery",
    ]
    for i in range(len(presets)):
        var name = presets[i]
        stage.mood(name)
        assert_equal(stage.active_mood(), name)
        assert_true(stage.step(Float32(1.0 / 60.0)))
        assert_true(stage.capture_shot(tmp_dir + "/m1_mood_" + name + ".png"), "mood capture failed: " + name)

    stage.mood("not_a_real_mood_preset")
    assert_equal(stage.active_mood(), "golden_hour")
    assert_true(stage.step(Float32(1.0 / 60.0)))
    stage.app.shutdown()

    for i in range(len(presets)):
        _ = assert_png_valid_and_non_blank(tmp_dir + "/m1_mood_" + presets[i] + ".png", 160, 120, 8)

    assert_pngs_differ(
        tmp_dir + "/m1_mood_golden_hour.png",
        tmp_dir + "/m1_mood_neon_rain.png",
        min_diff_frac=0.05,
        msg="golden_hour vs neon_rain must differ visually",
    )
    assert_pngs_differ(
        tmp_dir + "/m1_mood_neon_rain.png",
        tmp_dir + "/m1_mood_void_gallery.png",
        min_diff_frac=0.05,
        msg="neon_rain vs void_gallery must differ visually",
    )
    assert_pngs_differ(
        tmp_dir + "/m1_mood_moonlit_fog.png",
        tmp_dir + "/m1_mood_stylized_meadow.png",
        min_diff_frac=0.05,
        msg="moonlit_fog vs stylized_meadow must differ visually",
    )
    assert_pngs_differ(
        tmp_dir + "/m1_mood_overcast_studio.png",
        tmp_dir + "/m1_mood_neon_rain.png",
        min_diff_frac=0.05,
        msg="overcast_studio vs neon_rain must differ visually",
    )


def _case_lights_water_and_particles(tmp_dir: String) raises:
    var bare = Stage3D("Bare Baseline", width=240, height=135, mood="golden_hour", headless=True)
    _ = bare.add(_make_box(2.5, 0.2, 2.5), StageMaterial.pbr(Vec3(0.5, 0.45, 0.40)), pos=Vec3(0.0, -0.5, 0.0))
    _ = bare.add(_make_sphere(0.6), StageMaterial.pbr(Vec3(0.85, 0.62, 0.28), roughness=0.25, metallic=0.85), pos=Vec3(0.0, 0.8, 0.0))
    bare.set_camera(Vec3(0.0, 2.2, 5.2), Vec3(0.0, 0.3, 0.0))
    var bare_png = tmp_dir + "/m1_bare_baseline.png"
    assert_true(bare.capture_shot(bare_png), "bare capture_shot failed")
    bare.app.shutdown()

    var stage = Stage3D("Lights Water Particles", width=240, height=135, mood="golden_hour", headless=True)
    _ = stage.add(_make_box(2.5, 0.2, 2.5), StageMaterial.pbr(Vec3(0.5, 0.45, 0.40)), pos=Vec3(0.0, -0.5, 0.0))
    _ = stage.add(_make_sphere(0.6), StageMaterial.pbr(Vec3(0.85, 0.62, 0.28), roughness=0.25, metallic=0.85), pos=Vec3(0.0, 0.8, 0.0))

    stage.sun(25.0, 14.0, Vec3(1.0, 0.72, 0.40), 4.5)
    var p_id = stage.point_light(Vec3(1.5, 2.0, 1.5), Vec3(1.0, 0.55, 0.2), intensity=24.0, radius=12.0)
    var s_id = stage.spot_light(Vec3(-2.5, 4.0, 2.5), Vec3(0.0, 0.5, 0.0), Vec3(0.4, 0.7, 1.0), intensity=28.0, radius=14.0, inner_deg=18.0, outer_deg=34.0)
    assert_true(p_id >= 0 and s_id >= 0 and s_id != p_id)

    stage.water_plane(
        y=0.05,
        absorption=Vec3(0.35, 0.08, 0.04),
        wave_scale=0.6,
        foam=0.25,
        bounds_min_xz=(Float32(-12.0), Float32(-12.0)),
        bounds_max_xz=(Float32(12.0), Float32(12.0)),
    )
    var h0 = stage.particles("sparks", pos=Vec3(0.0, 1.2, 0.0), rate=36.0, scale=1.4)
    var h1 = stage.particles("smoke", pos=Vec3(1.0, 1.2, 0.0), rate=12.0, scale=1.0)
    var h2 = stage.particles("spray", pos=Vec3(-1.0, 1.2, 0.0), rate=12.0, scale=1.0)
    var h3 = stage.particles("plasma", pos=Vec3(0.0, 1.6, 1.0), rate=10.0, scale=1.0)
    var h4 = stage.particles("fire", pos=Vec3(0.5, 1.0, -0.5), rate=15.0, scale=1.0)
    var h5 = stage.particles("fireflies", pos=Vec3(-0.5, 1.4, -0.5), rate=12.0, scale=1.0)
    assert_true(h0 >= 0 and h1 >= 0 and h2 >= 0 and h3 >= 0 and h4 >= 0 and h5 >= 0)

    stage.set_camera(Vec3(0.0, 2.2, 5.2), Vec3(0.0, 0.3, 0.0))
    assert_true(stage.step(Float32(1.0 / 60.0)), "stage.step failed")

    var shot_path = tmp_dir + "/m1_lights_water_particles.png"
    assert_true(stage.capture_shot(shot_path), "capture_shot failed")

    stage.app.shutdown()
    _ = assert_png_valid_and_non_blank(bare_png, 240, 135, 16)
    _ = assert_png_valid_and_non_blank(shot_path, 240, 135, 16)
    assert_pngs_differ(
        bare_png,
        shot_path,
        min_diff_frac=0.01,
        msg="lights, water_plane, and particles must visibly change stage render",
    )


def _case_tweaks_and_frame_callback(tmp_dir: String) raises:
    var stage = Stage3D("Tweaks & Callback", width=640, height=360, headless=True)
    stage.tweaks().path = tmp_dir + "/tweaks.cfg"
    _ = stage.add(_make_sphere(0.8), StageMaterial.pbr(Vec3(0.8, 0.4, 0.2)))

    _ = stage.tweak_number("look.exposure", 1.25, 0.2, 3.0, 0.05)
    _ = stage.tweak_int("scene.count", 5, 1, 20)
    _ = stage.tweak_toggle("anim.spin", True)
    _ = stage.tweak_choice("look.mode", ["a", "b", "c"], 1)
    _ = stage.tweak_action("scene.reset")
    _ = stage.tweak_int("cb.calls", 0, 0, 1000)
    _ = stage.tweak_number("cb.time", 0.0, 0.0, 1000.0)
    _ = stage.tweak_number("cb.dt", 0.0, 0.0, 10.0)

    assert_approx(stage.tweak_get("look.exposure"), Float32(1.25), Float32(1e-4))
    assert_equal(stage.tweak_get_int("scene.count"), 5)
    assert_true(stage.tweak_on("anim.spin"))
    assert_equal(stage.tweak_option("look.mode"), "b")
    assert_false(stage.tweak_fired("scene.reset"))
    stage.tweak_press("scene.reset")
    assert_true(stage.tweak_fired("scene.reset"))
    assert_false(stage.tweak_fired("scene.reset"))

    assert_true(stage.tweak_set("look.exposure", Float32(2.0)))
    assert_approx(stage.tweak_get("look.exposure"), Float32(2.0), Float32(1e-4))
    assert_true(stage.tweak_save())
    assert_true(file_size(tmp_dir + "/tweaks.cfg") > 0)
    assert_true(stage.tweak_set("look.exposure", Float32(0.5)))
    _ = stage.tweak_load()
    assert_approx(stage.tweak_get("look.exposure"), Float32(2.0), Float32(1e-4))

    stage.on_frame(_on_test_frame)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(stage.tweak_get_int("cb.calls"), 3)
    assert_true(stage.tweak_get("cb.time") > Float32(0.04))
    assert_true(stage.tweak_get("cb.dt") > Float32(0.0))

    stage.step_callback(_on_test_frame)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(stage.tweak_get_int("cb.calls"), 5)

    stage.app.shutdown()


def _case_scalable_renderer_tier0_wrappers() raises:
    var t0 = ScalableRenderer(tier=RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var px = List[UInt32](length=16, fill=0xFFFFFFFF)
    var nrms = List[Vec3](length=16, fill=Vec3(0.0, 0.0, 1.0))
    var rgba = List[UInt8](length=64, fill=255)
    assert_equal(t0.upload_bc7_texture(px, 4, 4), -1)
    assert_equal(t0.upload_bc5_normal_texture(nrms, 4, 4), -1)
    assert_equal(t0.upload_rgba8_texture(rgba, 4, 4), -1)
    var tok = t0.upload_toksvig_normal_orm(nrms, px, 4, 4)
    assert_equal(tok[0], -1)
    assert_equal(tok[1], -1)

    var g_id = t0.register_glass_material(
        MaterialAsset(base_color=Vec3(0.8, 0.9, 1.0)),
        AaaGlassParams(material_id=0, ior=1.5),
    )
    var c_id = t0.register_cel_material(
        MaterialAsset(base_color=Vec3(0.9, 0.4, 0.2)),
        AaaCelParams(),
    )
    assert_true(g_id >= 0 and c_id >= 0 and g_id != c_id)
    t0.set_water_plane(
        True,
        Float32(0.0),
        Vec3(0.3, 0.1, 0.05),
        (Float32(-10.0), Float32(-10.0)),
        (Float32(10.0), Float32(10.0)),
        Float32(1.0),
        Float32(0.2),
    )
    t0.set_bruneton_atmosphere(BrunetonAtmosphereParams(), enable_aerial=True)
    assert_true(t0.water_enabled)


def main() raises:
    var runner = CreativeSuiteRunner("t1_m1_stage3d_api")
    var tmp_dir = make_tmp_dir("t1_m1_api")

    try:
        _case_init_and_move_safety()
        runner.pass_case("m1_stage_init_and_move_safety")
    except e:
        runner.fail_case("m1_stage_init_and_move_safety", String(e))

    try:
        _case_materials_and_color(tmp_dir)
        runner.pass_case("m1_stage_materials_and_color")
    except e:
        runner.fail_case("m1_stage_materials_and_color", String(e))

    try:
        _case_hierarchy_and_transforms(tmp_dir)
        runner.pass_case("m1_hierarchy_groups_and_transforms")
    except e:
        runner.fail_case("m1_hierarchy_groups_and_transforms", String(e))

    try:
        _case_camera_frame_all_and_set_camera()
        runner.pass_case("m1_camera_frame_all_and_set_camera")
    except e:
        runner.fail_case("m1_camera_frame_all_and_set_camera", String(e))

    try:
        _case_all_six_mood_presets(tmp_dir)
        runner.pass_case("m1_all_six_mood_presets")
    except e:
        runner.fail_case("m1_all_six_mood_presets", String(e))

    try:
        _case_lights_water_and_particles(tmp_dir)
        runner.pass_case("m1_lights_water_and_particles")
    except e:
        runner.fail_case("m1_lights_water_and_particles", String(e))

    try:
        _case_tweaks_and_frame_callback(tmp_dir)
        runner.pass_case("m1_tweaks_and_frame_callback")
    except e:
        runner.fail_case("m1_tweaks_and_frame_callback", String(e))

    try:
        _case_scalable_renderer_tier0_wrappers()
        runner.pass_case("m1_scalable_renderer_tier0_wrappers")
    except e:
        runner.fail_case("m1_scalable_renderer_tier0_wrappers", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
