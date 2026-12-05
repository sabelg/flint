# PHASES: m1
"""Tier 4 Scenario 1: Phase 1 Exit Scene — compact atmospheric Stage3D composition & PNG checks."""

from std.ffi import external_call
from std.math import sin
from std.sys import argv
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.sketch import Stage3D, StageMaterial
from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_equal,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)


def _box(hx: Float32, hy: Float32, hz: Float32, bevel: Float32 = 0.04) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(hx, hy, hz), bevel=bevel)
    return mb^.finish()


def _sphere(r: Float32) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=20, segments=32)
    return mb^.finish()


def _pillar(rb: Float32, rt: Float32, h: Float32) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_cylinder(Vec3(), Vec3(0.0, h, 0.0), rb, rt, segments=24)
    return mb^.finish()


def _on_frame(mut stage: Stage3D, _dt: Float32):
    var chosen = stage.tweak_option("look.mood")
    if chosen.byte_length() > 0 and chosen != stage.active_mood():
        stage.mood(chosen)
    stage.sun(stage.tweak_get("sun.azimuth"), stage.tweak_get("sun.elevation"))
    if stage.tweak_on("orb.bob"):
        var y_off = Float32(0.12) * sin(stage.time_sec * Float32(2.2))
        stage.set_pos(4, Vec3(0.0, Float32(2.15) + y_off, 0.0))
        stage.set_pos(5, Vec3(0.0, Float32(2.15) + y_off, 0.0))


def _build_exit_stage(width: Int, height: Int, headless: Bool) -> Stage3D:
    var stage = Stage3D(
        "Phase 1 Exit - Golden Courtyard",
        width=width,
        height=height,
        mood="golden_hour",
        headless=headless,
    )
    var stone = StageMaterial.pbr(Vec3(0.55, 0.50, 0.44), roughness=0.78, metallic=0.0)
    var bronze = StageMaterial.pbr_hex(0xFFD69E4D, roughness=0.26, metallic=0.88)
    var glass = StageMaterial.glass(Vec3(0.75, 0.94, 1.0), roughness=0.04, ior=1.5, opacity=0.10, density=0.6)
    var glow = StageMaterial.emissive(Vec3(1.0, 0.55, 0.18), intensity=6.0)

    var root = stage.group("courtyard")
    _ = stage.add(_box(4.5, 0.18, 4.5, 0.05), stone, pos=Vec3(0.0, -0.35, 0.0), parent=root)
    _ = stage.add(_box(1.4, 0.35, 1.4, 0.06), stone, pos=Vec3(0.0, 0.18, 0.0), parent=root)
    _ = stage.add(_pillar(0.65, 0.52, 0.9), bronze, pos=Vec3(0.0, 0.53, 0.0), parent=root)
    _ = stage.add(_sphere(0.72), glass, pos=Vec3(0.0, 2.15, 0.0), parent=root)
    _ = stage.add(_sphere(0.24), glow, pos=Vec3(0.0, 2.15, 0.0), parent=root)

    var coords: List[Float32] = [-3.0, 3.0]
    for sx in coords:
        for sz in coords:
            _ = stage.add(
                _pillar(0.26, 0.20, 2.6),
                stone,
                pos=Vec3(sx, -0.17, sz),
                rot_deg=Vec3(0.0, 15.0, 0.0),
                parent=root,
            )

    stage.water_plane(y=-0.12, wave_scale=0.35)
    stage.sun(azimuth_deg=38.0, elevation_deg=22.0)
    _ = stage.point_light(Vec3(0.0, 2.4, 0.0), Vec3(1.0, 0.55, 0.20), intensity=14.0, radius=10.0)
    _ = stage.spot_light(Vec3(-4.2, 4.8, 4.0), Vec3(0.0, 1.5, 0.0), Vec3(0.45, 0.68, 1.0), intensity=18.0, radius=16.0)
    _ = stage.particles("sparks", pos=Vec3(0.0, 2.15, 0.0), rate=24.0)

    _ = stage.tweak_choice(
        "look.mood",
        ["golden_hour", "overcast_studio", "neon_rain", "moonlit_fog", "stylized_meadow", "void_gallery"],
        0,
    )
    _ = stage.tweak_number("sun.azimuth", 38.0, 0.0, 360.0, 1.0)
    _ = stage.tweak_number("sun.elevation", 22.0, 2.0, 85.0, 0.5)
    _ = stage.tweak_toggle("orb.bob", True)
    stage.on_frame(_on_frame)
    stage.frame_all()
    return stage^


def _has_shots_flag() -> Bool:
    var args = argv()
    for i in range(1, len(args)):
        if String(args[i]) == "--shots":
            return True
    return False


def main() raises:
    if _has_shots_flag():
        var cli_stage = _build_exit_stage(640, 360, False)
        cli_stage.run()
        return

    var runner = CreativeSuiteRunner("t4_m1_p1_exit_scene")
    var tmp_dir = make_tmp_dir("t4_m1_exit")
    var shot_golden = tmp_dir + "/p1_golden_hour.png"
    var shot_moonlit = tmp_dir + "/p1_moonlit_fog.png"
    var shot_cli = tmp_dir + "/p1_cli_shots.png"

    try:
        var stage = _build_exit_stage(640, 360, True)
        try:
            if env_flag("FLINT_REQUIRE_GPU"):
                assert_true(stage.uses_vulkan(), "expected Vulkan Tier 2 renderer when FLINT_REQUIRE_GPU=1")
            assert_equal(stage.active_mood(), "golden_hour")
            assert_true(stage.tweak_on("orb.bob"), "orb.bob tweak should default True")
            assert_true(stage.tweak_get("sun.azimuth") > Float32(37.0))

            assert_true(stage.capture_shot(shot_golden), "capture_shot(golden_hour) failed")
            var img_golden = assert_png_valid_and_non_blank(
                shot_golden,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="golden_hour exit scene PNG",
            )
            assert_equal(img_golden.width, 640)
            assert_equal(img_golden.height, 360)
            runner.pass_case("p1_exit_scene_golden_hour_and_tweaks")
        except e:
            runner.fail_case("p1_exit_scene_golden_hour_and_tweaks", String(e))

        try:
            _ = stage.tweak_set("look.mood", Float32(3))
            _ = stage.tweak_set("sun.azimuth", Float32(215.0))
            _ = stage.tweak_set("sun.elevation", Float32(10.0))
            _ = stage.step(Float32(1.0 / 30.0))
            assert_equal(stage.active_mood(), "moonlit_fog")
            assert_true(stage.capture_shot(shot_moonlit), "capture_shot(moonlit_fog) failed")
            _ = assert_png_valid_and_non_blank(
                shot_moonlit,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="moonlit_fog exit scene PNG",
            )
            assert_pngs_differ(
                shot_golden,
                shot_moonlit,
                min_diff_frac=0.05,
                tolerance=2,
                msg="golden_hour vs moonlit_fog PNG diff",
            )
            runner.pass_case("p1_exit_scene_moonlit_fog_mood_diff")
        except e:
            runner.fail_case("p1_exit_scene_moonlit_fog_mood_diff", String(e))

        stage.app.shutdown()

        try:
            var self_bin = String(argv()[0])
            assert_true(self_bin.byte_length() > 0, "argv[0] empty")
            var cmd = "'" + self_bin + "' --shots --out '" + shot_cli + "'"
            var rc = Int(external_call["system", Int32](cmd.as_c_string_span()))
            assert_equal(rc, 0, "self --shots --out exited non-zero")
            var img_cli = assert_png_valid_and_non_blank(
                shot_cli,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="CLI --shots --out PNG",
            )
            assert_equal(img_cli.width, 640)
            assert_equal(img_cli.height, 360)
            runner.pass_case("p1_exit_scene_cli_shots_flag")
        except e:
            runner.fail_case("p1_exit_scene_cli_shots_flag", String(e))
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
