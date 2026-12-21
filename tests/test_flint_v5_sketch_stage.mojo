"""Flint v5 Milestone 1 Test Suite: `flint.sketch` (`Stage3D`, `StageMaterial`, `ScalableRenderer` wrappers)."""
from std.ffi import external_call
from std.math import abs, isfinite, max, min, pow
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.bc_compress import bake_toksvig_normal_orm_pyramid, decode_bc6h_hdr, encode_bc6h_hdr
from flint.assets.hdr_image import HdrImage
from flint.assets.image import decode_png
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeModel, NativeTexture
from flint.core.detmath import infinity, quiet_nan
from flint.core.math import Vec3
from flint.devtools.tweaks import TWEAK_KEY_TOGGLE, TweakPanel
from flint.input.plugin import InputStateResource
from flint.platform.os import env_flag, file_size, read_bytes, remove_file
from flint.platform.vulkan import VulkanImage
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_ibl import BakedIblEnvironment, bake_hdr_image_ibl_cubemap_and_sh9
from flint.render.aaa_npr_cel import AaaCelParams
from flint.render.aaa_post_tsr import AAA_DISPLAY_LINEAR_SRGB
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS
from flint.render.material_graph import BINDLESS_SLOT_NONE, MaterialAsset
from flint.render.plugin import EnvironmentComponent
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderWorld,
    ScalableRenderer,
)
from flint.scene.transform_hierarchy import GlobalTransform
from flint.sketch import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    Stage3D,
    StageMaterial,
    hex_to_linear,
)
from flint.sketch.stage import StageStateResource


def _make_box(hx: Float32 = 0.5, hy: Float32 = 0.5, hz: Float32 = 0.5) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(hx, hy, hz), bevel=0.04)
    return mb^.finish()


def _make_sphere(r: Float32 = 0.5) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=12, segments=20)
    return mb^.finish()


def _make_moved_stage() -> Stage3D:
    var s = Stage3D("Moved Stage", width=320, height=180, mood="golden_hour", headless=True)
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


def _test_frame_cb(mut stage: Stage3D, dt: Float32):
    var prev = stage.tweak_get_int("cb_calls")
    _ = stage.tweak_set("cb_calls", Float32(prev + 1))
    _ = stage.tweak_set("cb_time", stage.time_sec)
    _ = stage.tweak_set("cb_dt", dt)


def test_stage_material_and_color_space() raises:
    var m_pbr = StageMaterial.pbr(Vec3(0.5, 0.6, 0.7), roughness=0.35, metallic=0.8)
    assert_equal(m_pbr.kind, STAGE_MAT_PBR)
    assert_equal(m_pbr.mat_id, -1)

    var lin = hex_to_linear(0xFFFF8040)
    assert_true(lin.x > Float32(0.95))
    assert_true(lin.y > Float32(0.18) and lin.y < Float32(0.26))
    assert_true(lin.z > Float32(0.03) and lin.z < Float32(0.08))

    var m_hex = StageMaterial.pbr_hex(0xFF4080FF, roughness=0.4, metallic=0.1)
    assert_equal(m_hex.kind, STAGE_MAT_PBR)
    assert_true(m_hex.asset.base_color.z > m_hex.asset.base_color.x)

    var m_emi = StageMaterial.emissive(Vec3(1.0, 0.4, 0.1), intensity=5.0)
    assert_equal(m_emi.kind, STAGE_MAT_PBR)
    assert_true(m_emi.asset.emissive.x > Float32(4.0))

    var m_glass = StageMaterial.glass(Vec3(0.7, 0.95, 1.0), roughness=0.05, ior=1.52, opacity=0.0)
    assert_equal(m_glass.kind, STAGE_MAT_GLASS)
    assert_true(m_glass.asset.base_color.z > Float32(0.9))
    assert_true(m_glass.asset.opacity >= Float32(0.25))

    var m_from_glass = StageMaterial.from_glass(AaaGlassParams(material_id=0, ior=1.33))
    assert_equal(m_from_glass.kind, STAGE_MAT_GLASS)

    var m_cel = StageMaterial.cel(Vec3(0.85, 0.35, 0.25), outline_px=2.5)
    assert_equal(m_cel.kind, STAGE_MAT_CEL)
    var m_toon = StageMaterial.toon(Vec3(0.3, 0.7, 0.4))
    assert_equal(m_toon.kind, STAGE_MAT_CEL)
    var m_from_cel = StageMaterial.from_cel(AaaCelParams(), MaterialAsset(base_color=Vec3(0.2, 0.3, 0.4)))
    assert_equal(m_from_cel.kind, STAGE_MAT_CEL)

    var m_asset = StageMaterial.from_asset(MaterialAsset(base_color=Vec3(0.9, 0.1, 0.2)))
    assert_equal(m_asset.kind, STAGE_MAT_PBR)

    # Copyable & Movable round-trip
    var mats = List[StageMaterial]()
    var copied = m_cel.copy()
    mats.append(copied^)
    mats.append(m_glass.copy())
    assert_equal(len(mats), 2)
    assert_equal(mats[0].kind, STAGE_MAT_CEL)
    assert_equal(mats[1].kind, STAGE_MAT_GLASS)

    # Deferred (before startup) and immediate (after startup) registration + caching
    var stage = Stage3D("Mat Reg Test", width=160, height=120, headless=True)
    var box = _make_box()
    _ = stage.add(box, m_pbr)  # deferred before startup
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var g_mat = m_glass.copy()
    var gid0 = stage.register_material(g_mat)
    var gid1 = stage.register_material(g_mat)
    assert_true(gid0 >= 0)
    assert_equal(gid0, gid1)

    var c_mat = m_cel.copy()
    var cid0 = stage.register_material(c_mat)
    assert_true(cid0 >= 0)
    assert_true(cid0 != gid0)

    # Verify ScalableRenderer.materials index alignment (including cel outline slot!)
    var rend_opt = stage.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(rend_opt))
    if rend_opt.value()[unsafe_offset=0].uses_vulkan():
        assert_equal(
            len(rend_opt.value()[unsafe_offset=0].materials),
            len(rend_opt.value()[unsafe_offset=0].gpu_slot[0].materials),
        )
    stage.app.shutdown()

    # Verify Tier 0 ScalableRenderer texture wrappers return -1 / (-1, -1) cleanly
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


def test_stage_move_safety_and_hierarchy_frame_all() raises:
    # Empty scene frame_all must produce finite non-equal eye/target
    var empty_stage = Stage3D("Empty Frame", width=320, height=180, headless=True)
    empty_stage.frame_all()
    var e_eye = empty_stage.camera_eye()
    var e_tgt = empty_stage.camera_target()
    assert_true(isfinite(e_eye.x) and isfinite(e_eye.y) and isfinite(e_eye.z))
    assert_true((e_eye - e_tgt).length() > Float32(0.5))
    empty_stage.app.shutdown()

    # Moved Stage3D from factory function
    var stage = _make_moved_stage()
    stage.frame_all(padding=1.15)
    var tgt = stage.camera_target()
    var eye = stage.camera_eye()
    assert_true(abs(tgt.x - Float32(12.0)) < Float32(0.5))
    assert_true(abs(tgt.y - Float32(1.0)) < Float32(0.5))
    assert_true((eye - tgt).length() > Float32(0.5))

    stage.run(max_frames=2)
    var child_ent = stage.entity_of(1)
    var gt_opt = stage.app.world.get_ptr[GlobalTransform](child_ent)
    assert_true(Bool(gt_opt))
    var wp = gt_opt.value()[unsafe_offset=0].translation
    assert_true(abs(wp.x - Float32(12.0)) < Float32(1e-3))
    assert_true(abs(wp.y - Float32(1.0)) < Float32(1e-3))


def test_all_six_mood_presets() raises:
    var stage = Stage3D("Moods", width=160, height=120, headless=True)
    _ = stage.add(_make_box(), StageMaterial.pbr(Vec3(0.6, 0.6, 0.6)))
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
        var rend_opt = stage.app.resources.get_ptr[ScalableRenderer]()
        assert_true(Bool(rend_opt))
        ref ren = rend_opt.value()[unsafe_offset=0]
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            if name == "neon_rain":
                assert_true(gpu.enable_gpu_rain)
                assert_true(gpu.enable_froxel_fog)
            elif name == "void_gallery":
                assert_false(gpu.enable_gpu_rain)
                assert_false(gpu.enable_froxel_fog)
            elif name == "moonlit_fog":
                assert_true(gpu.enable_froxel_fog)
                assert_true(gpu.star_intensity > Float32(0.5))

    # Unknown preset falls back cleanly without crashing
    stage.mood("unknown_custom_mood_xyz")
    assert_equal(stage.active_mood(), "golden_hour")
    assert_true(stage.step(Float32(1.0 / 60.0)))
    stage.app.shutdown()


def test_lights_water_and_particles() raises:
    var stage = Stage3D("Lights Water Particles", width=160, height=120, headless=True)
    _ = stage.add(_make_box(2.0, 0.2, 2.0), StageMaterial.pbr(Vec3(0.5, 0.5, 0.5)), pos=Vec3(0.0, -0.5, 0.0))
    stage.sun(45.0, 30.0, Vec3(1.0, 0.9, 0.8), 3.0)
    _ = stage.point_light(Vec3(1.0, 2.0, 1.0), Vec3(1.0, 0.5, 0.2), intensity=12.0, radius=10.0)
    _ = stage.spot_light(Vec3(-2.0, 4.0, 2.0), Vec3(0.0, 0.0, 0.0), Vec3(0.4, 0.7, 1.0), intensity=18.0, radius=14.0)
    stage.water_plane(
        y=0.0,
        absorption=Vec3(0.35, 0.08, 0.04),
        wave_scale=0.5,
        foam=0.25,
        bounds_min_xz=(Float32(-10.0), Float32(-10.0)),
        bounds_max_xz=(Float32(10.0), Float32(10.0)),
    )
    _ = stage.particles("sparks", pos=Vec3(0.0, 1.0, 0.0), rate=20.0)
    _ = stage.particles("smoke", pos=Vec3(1.0, 1.0, 0.0), rate=12.0)
    _ = stage.particles("spray", pos=Vec3(-1.0, 1.0, 0.0), rate=12.0)
    _ = stage.particles("plasma", pos=Vec3(0.0, 1.5, 1.0), rate=10.0)

    assert_true(stage.step(Float32(1.0 / 60.0)))
    var rw_opt = stage.app.resources.get_ptr[RenderWorld]()
    var rend_opt = stage.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(rw_opt) and Bool(rend_opt))
    ref rw = rw_opt.value()[unsafe_offset=0]
    ref ren = rend_opt.value()[unsafe_offset=0]
    assert_equal(len(rw.cluster_lights), 2)
    assert_equal(len(rw.particle_emitters), 4)
    assert_true(ren.water_enabled)
    if ren.uses_vulkan():
        assert_true(ren.gpu_slot[0].enable_water_plane)
        assert_true(ren.gpu_slot[0].particles_ever_active)
    stage.app.shutdown()


def test_tweaks_registration_input_blocking_and_callback() raises:
    var stage = Stage3D("Tweaks & Callback", width=640, height=360, headless=True)
    _ = stage.add(_make_sphere(0.8), StageMaterial.pbr(Vec3(0.8, 0.4, 0.2)))
    _ = stage.tweak_number("exposure", 1.25, 0.2, 3.0, 0.05)
    _ = stage.tweak_int("count", 5, 1, 20)
    _ = stage.tweak_toggle("spin", True)
    _ = stage.tweak_choice("mode", ["a", "b", "c"], 1)
    _ = stage.tweak_action("reset")
    _ = stage.tweak_int("cb_calls", 0, 0, 1000)
    _ = stage.tweak_number("cb_time", 0.0, 0.0, 1000.0)
    _ = stage.tweak_number("cb_dt", 0.0, 0.0, 10.0)

    assert_true(abs(stage.tweak_get("exposure") - Float32(1.25)) < Float32(1e-4))
    assert_equal(stage.tweak_get_int("count"), 5)
    assert_true(stage.tweak_on("spin"))
    assert_equal(stage.tweak_option("mode"), "b")
    assert_false(stage.tweak_fired("reset"))
    stage.tweak_press("reset")
    assert_true(stage.tweak_fired("reset"))
    assert_false(stage.tweak_fired("reset"))

    stage.on_frame(_test_frame_cb)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(stage.tweak_get_int("cb_calls"), 3)
    assert_true(stage.tweak_get("cb_time") > Float32(0.04))
    assert_true(stage.tweak_get("cb_dt") > Float32(0.0))

    # Toggle TweakPanel visible via F6
    var inp_opt = stage.app.resources.get_ptr_mut[InputStateResource]()
    var tw_opt = stage.app.resources.get_ptr_mut[TweakPanel]()
    assert_true(Bool(inp_opt) and Bool(tw_opt))
    inp_opt.value()[unsafe_offset=0].input.set_logical_key(TWEAK_KEY_TOGGLE, True)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    inp_opt.value()[unsafe_offset=0].input.set_logical_key(TWEAK_KEY_TOGGLE, False)
    assert_true(tw_opt.value()[unsafe_offset=0].visible)

    # Drag inside visible panel bounds must NOT orbit the camera
    var px_in = Float32(tw_opt.value()[unsafe_offset=0].panel_x() + 40)
    var py_in = Float32(tw_opt.value()[unsafe_offset=0].panel_y() + 20)
    var eye_before = stage.camera_eye()
    ref inp = inp_opt.value()[unsafe_offset=0].input
    inp.move_mouse(px_in, py_in)
    inp.set_mouse(0, True)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    inp.move_mouse(px_in + Float32(45.0), py_in + Float32(20.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    inp.set_mouse(0, False)
    var eye_after_panel = stage.camera_eye()
    assert_true((eye_after_panel - eye_before).length() < Float32(1e-4))

    # Drag outside panel bounds MUST orbit the camera
    var px_out = Float32(20.0)
    var py_out = Float32(20.0)
    inp.move_mouse(px_out, py_out)
    inp.set_mouse(0, True)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    inp.move_mouse(px_out + Float32(60.0), py_out + Float32(30.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    inp.set_mouse(0, False)
    var eye_after_orbit = stage.camera_eye()
    assert_true((eye_after_orbit - eye_before).length() > Float32(0.1))

    stage.app.shutdown()


def test_headless_shot_png_capture() raises:
    var stage = Stage3D("Shot Test", width=320, height=180, mood="golden_hour", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan())

    var stone = StageMaterial.pbr(Vec3(0.55, 0.50, 0.44), roughness=0.78, metallic=0.0)
    var bronze = StageMaterial.pbr(Vec3(0.84, 0.62, 0.30), roughness=0.25, metallic=0.88)
    var glass = StageMaterial.glass(Vec3(0.75, 0.94, 1.0), roughness=0.04, ior=1.5, opacity=0.10)
    var glow = StageMaterial.emissive(Vec3(1.0, 0.55, 0.18), intensity=6.0)

    _ = stage.add(_make_box(2.5, 0.2, 2.5), stone, pos=Vec3(0.0, -0.4, 0.0))
    _ = stage.add(_make_box(0.5, 0.8, 0.5), bronze, pos=Vec3(0.0, 0.6, 0.0))
    _ = stage.add(_make_sphere(0.55), glass, pos=Vec3(-1.2, 0.8, 0.4))
    _ = stage.add(_make_sphere(0.28), glow, pos=Vec3(1.2, 0.9, 0.2))
    stage.water_plane(y=-0.15, bounds_min_xz=(Float32(-4.0), Float32(-4.0)), bounds_max_xz=(Float32(4.0), Float32(4.0)))
    _ = stage.point_light(Vec3(0.5, 2.0, 1.0), Vec3(1.0, 0.65, 0.35), intensity=12.0, radius=10.0)
    _ = stage.particles("sparks", pos=Vec3(0.0, 1.5, 0.0), rate=20.0)
    stage.frame_all()

    var pid = Int(external_call["getpid", Int32]())
    var tmp_dir = "build/test_sketch_stage_" + String(pid)
    var out_png = tmp_dir + "/p1_shot.png"
    var ok = stage.capture_shot(out_png)
    assert_true(ok)
    assert_true(file_size(out_png) > 512)

    var raw = read_bytes(out_png)
    var img = decode_png(raw, 4096)
    assert_true(img.valid)
    assert_equal(img.width, 320)
    assert_equal(img.height, 180)
    assert_equal(len(img.pixels), 320 * 180)

    # Confirm non-uniform, non-blank 3D output
    var first = img.pixels[0]
    var diff_count = 0
    for i in range(len(img.pixels)):
        if img.pixels[i] != first:
            diff_count += 1
    assert_true(diff_count > 1000)

    stage.app.shutdown()
    _ = remove_file(out_png)
    var dir_c = tmp_dir
    _ = external_call["rmdir", Int32](dir_c.as_c_string_span())


def _pixel_lum(argb: UInt32) -> Float32:
    var r = Float32((argb >> 16) & 0xFF)
    var g = Float32((argb >> 8) & 0xFF)
    var b = Float32(argb & 0xFF)
    return Float32(0.2126) * r + Float32(0.7152) * g + Float32(0.0722) * b


def _sky_grad_at_y(top_rgb: UInt32, bot_rgb: UInt32, y: Int, h: Int) -> UInt32:
    var t = Float32(y) / Float32(max(1, h - 1))
    var r0 = Float32((top_rgb >> 16) & 0xFF)
    var g0 = Float32((top_rgb >> 8) & 0xFF)
    var b0 = Float32(top_rgb & 0xFF)
    var dr = Float32((bot_rgb >> 16) & 0xFF) - r0
    var dg = Float32((bot_rgb >> 8) & 0xFF) - g0
    var db = Float32(bot_rgb & 0xFF) - b0
    var r = UInt32(max(0, min(255, Int(r0 + dr * t))))
    var g = UInt32(max(0, min(255, Int(g0 + dg * t))))
    var b = UInt32(max(0, min(255, Int(b0 + db * t))))
    return UInt32(0xFF000000) | (r << 16) | (g << 8) | b


def test_tier0_water_near_plane_and_void_gallery_parity() raises:
    var pid = Int(external_call["getpid", Int32]())
    var tmp_dir = "build/test_sketch_t0_" + String(pid)
    var gold_png = tmp_dir + "/t0_golden.png"
    var void_png = tmp_dir + "/t0_void.png"

    # 1. Golden hour Tier 0 with water crossing camera near plane
    var sg = Stage3D(
        "Tier0 Water Near",
        width=256,
        height=144,
        mood="golden_hour",
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
    )
    var stone = StageMaterial.pbr(Vec3(0.55, 0.50, 0.44), roughness=0.78, metallic=0.0)
    var bronze = StageMaterial.pbr(Vec3(0.84, 0.62, 0.30), roughness=0.25, metallic=0.88)
    _ = sg.add(_make_box(2.5, 0.2, 2.5), stone, pos=Vec3(0.0, -0.45, 0.0))
    _ = sg.add(_make_box(0.5, 0.8, 0.5), bronze, pos=Vec3(0.0, 0.45, 0.0))
    sg.water_plane(y=-0.12)
    _ = sg.point_light(Vec3(0.5, 2.0, 1.0), Vec3(1.0, 0.65, 0.35), intensity=12.0, radius=10.0)
    _ = sg.particles("sparks", pos=Vec3(0.0, 1.2, 0.0), rate=12.0)
    sg.set_camera(Vec3(4.2, 1.4, 5.2), Vec3(0.0, 0.1, 0.0))
    assert_true(sg.capture_shot(gold_png))

    var sky_top_g: UInt32 = 0
    var sky_bot_g: UInt32 = 0
    var rg_opt = sg.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(rg_opt))
    sky_top_g = rg_opt.value()[unsafe_offset=0].sky_top_rgb
    sky_bot_g = rg_opt.value()[unsafe_offset=0].sky_bottom_rgb
    sg.app.shutdown()

    var img_g = decode_png(read_bytes(gold_png), 4096)
    assert_true(img_g.valid)
    assert_equal(img_g.width, 256)
    assert_equal(img_g.height, 144)

    # Every pixel along the bottom water scanline (y = h - 3) must be water-shaded, NOT sky-cutout!
    var y_bot = img_g.height - 3
    var sky_ref_bot = _sky_grad_at_y(sky_top_g, sky_bot_g, y_bot, img_g.height)
    var sky_r = Int((sky_ref_bot >> 16) & 0xFF)
    var sky_g = Int((sky_ref_bot >> 8) & 0xFF)
    var sky_b = Int(sky_ref_bot & 0xFF)
    var sky_cutout_px = 0
    for x in range(img_g.width):
        var px = img_g.pixels[y_bot * img_g.width + x]
        var dr = abs(Int((px >> 16) & 0xFF) - sky_r)
        var dg = abs(Int((px >> 8) & 0xFF) - sky_g)
        var db = abs(Int(px & 0xFF) - sky_b)
        if dr <= 3 and dg <= 3 and db <= 3:
            sky_cutout_px += 1
    assert_equal(sky_cutout_px, 0)

    # 2. Void gallery Tier 0 parity: dark & neutral water (no bright cyan washout)
    var sv = Stage3D(
        "Tier0 Void Parity",
        width=256,
        height=144,
        mood="void_gallery",
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
    )
    _ = sv.add(_make_box(2.5, 0.2, 2.5), stone, pos=Vec3(0.0, -0.45, 0.0))
    _ = sv.add(_make_box(0.5, 0.8, 0.5), bronze, pos=Vec3(0.0, 0.45, 0.0))
    sv.water_plane(y=-0.12)
    sv.set_camera(Vec3(4.2, 1.4, 5.2), Vec3(0.0, 0.1, 0.0))
    assert_true(sv.capture_shot(void_png))
    sv.app.shutdown()

    var img_v = decode_png(read_bytes(void_png), 4096)
    assert_true(img_v.valid)
    var sum_lum = Float32(0.0)
    for i in range(len(img_v.pixels)):
        sum_lum += _pixel_lum(img_v.pixels[i])
    var mean_lum = sum_lum / Float32(len(img_v.pixels))
    assert_true(mean_lum < Float32(45.0))

    var bot_lum_sum = Float32(0.0)
    var bot_rb_sum = Float32(0.0)
    for x in range(img_v.width):
        var px = img_v.pixels[y_bot * img_v.width + x]
        bot_lum_sum += _pixel_lum(px)
        var rr = Float32((px >> 16) & 0xFF)
        var bb = Float32(px & 0xFF)
        bot_rb_sum += abs(rr - bb)
    var bot_mean_lum = bot_lum_sum / Float32(img_v.width)
    var bot_mean_rb = bot_rb_sum / Float32(img_v.width)
    assert_true(bot_mean_lum < Float32(45.0))
    assert_true(bot_mean_rb < Float32(25.0))

    _ = remove_file(gold_png)
    _ = remove_file(void_png)
    var dir_c = tmp_dir
    _ = external_call["rmdir", Int32](dir_c.as_c_string_span())


def test_tier2_texture_upload_guards_and_glass_slots() raises:
    var ren = ScalableRenderer(tier=RENDER_TIER_2_AAA_VISBUFFER_RT, width=128, height=128)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(ren.uses_vulkan())

    var px_ok = List[UInt32](length=16, fill=0xFF80A0C0)
    var px_short = List[UInt32](length=15, fill=0xFF80A0C0)
    var nrm_ok = List[Vec3](length=16, fill=Vec3(0.0, 0.0, 1.0))
    var nrm_short = List[Vec3](length=15, fill=Vec3(0.0, 0.0, 1.0))
    var rgba_ok = List[UInt8](length=64, fill=200)
    var rgba_short = List[UInt8](length=63, fill=200)
    var hdr_ok = List[Vec3](length=16, fill=Vec3(1.5, 0.8, 0.4))
    var hdr_short = List[Vec3](length=15, fill=Vec3(1.5, 0.8, 0.4))

    # Dimension & short-buffer guards (both Tier 0 and Tier 2)
    assert_equal(ren.upload_bc7_texture(px_ok, 0, 4), -1)
    assert_equal(ren.upload_bc7_texture(px_ok, 4, 0), -1)
    assert_equal(ren.upload_bc7_texture(px_short, 4, 4), -1)
    assert_equal(ren.upload_bc5_normal_texture(nrm_ok, 0, 4), -1)
    assert_equal(ren.upload_bc5_normal_texture(nrm_short, 4, 4), -1)
    assert_equal(ren.upload_rgba8_texture(rgba_ok, 4, 0), -1)
    assert_equal(ren.upload_rgba8_texture(rgba_short, 4, 4), -1)
    assert_equal(ren.upload_bc6h_texture(hdr_ok, 0, 4), -1)
    assert_equal(ren.upload_bc6h_texture(hdr_ok, 4, 0), -1)
    assert_equal(ren.upload_bc6h_texture(hdr_short, 4, 4), -1)
    var tok_bad0 = ren.upload_toksvig_normal_orm(nrm_ok, px_ok, 0, 4)
    assert_equal(tok_bad0[0], -1)
    assert_equal(tok_bad0[1], -1)
    var tok_bad1 = ren.upload_toksvig_normal_orm(nrm_short, px_ok, 4, 4)
    assert_equal(tok_bad1[0], -1)
    assert_equal(tok_bad1[1], -1)
    var tok_bad2 = ren.upload_toksvig_normal_orm(nrm_ok, px_short, 4, 4)
    assert_equal(tok_bad2[0], -1)
    assert_equal(tok_bad2[1], -1)

    var pyr_short = bake_toksvig_normal_orm_pyramid(nrm_short, px_ok, 4, 4)
    assert_equal(len(pyr_short[0]), 0)
    var pyr_short2 = bake_toksvig_normal_orm_pyramid(nrm_ok, px_short, 4, 4)
    assert_equal(len(pyr_short2[0]), 0)

    if ren.uses_vulkan():
        var slots_before_bad = len(ren.gpu_slot[0].bindless_images)
        assert_equal(ren.gpu_slot[0].upload_bc6h_texture(hdr_ok, 0, 8), -1)
        assert_equal(ren.gpu_slot[0].upload_bc6h_texture(hdr_ok, 8, 0), -1)
        assert_equal(ren.gpu_slot[0].upload_bc6h_texture(hdr_ok, -4, 4), -1)
        assert_equal(ren.gpu_slot[0].upload_bc6h_texture(hdr_ok, 16385, 4), -1)
        assert_equal(ren.gpu_slot[0].upload_bc6h_texture(List[Vec3](), 4, 4), -1)
        assert_equal(ren.gpu_slot[0].upload_bc6h_texture(hdr_short, 4, 4), -1)
        assert_equal(ren.gpu_slot[0].upload_bc5_normal_texture(nrm_ok, 0, 4), -1)
        assert_equal(ren.gpu_slot[0].upload_bc5_normal_texture(nrm_short, 4, 4), -1)
        var g_tok_bad = ren.gpu_slot[0].upload_toksvig_normal_orm(nrm_short, px_ok, 4, 4)
        assert_equal(g_tok_bad[0], -1)
        assert_equal(g_tok_bad[1], -1)
        assert_equal(len(ren.gpu_slot[0].bindless_images), slots_before_bad)

        var s_bc7 = ren.upload_bc7_texture(px_ok, 4, 4, srgb=True, generate_mips=True)
        var s_bc5 = ren.upload_bc5_normal_texture(nrm_ok, 4, 4, generate_mips=True)
        var s_rgba = ren.upload_rgba8_texture(rgba_ok, 4, 4)
        var s_tok = ren.upload_toksvig_normal_orm(nrm_ok, px_ok, 4, 4)
        var s_bc6 = ren.upload_bc6h_texture(hdr_ok, 4, 4)
        assert_true(s_bc7 >= 0 and s_bc7 < 255)
        assert_true(s_bc5 >= 0 and s_bc5 < 255)
        assert_true(s_rgba >= 0 and s_rgba < 255)
        assert_true(s_tok[0] >= 0 and s_tok[0] < 255)
        assert_true(s_tok[1] >= 0 and s_tok[1] < 255)
        assert_true(s_bc6 >= 0 and s_bc6 < 255)

        # Glass material bindless texture-slot & PBR field propagation
        var gm = MaterialAsset(base_color=Vec3(0.8, 0.95, 1.0), roughness=0.08)
        gm.albedo_slot = UInt16(s_bc7)
        gm.normal_slot = UInt16(s_bc5)
        gm.orm_slot = UInt16(s_tok[1])
        gm.detail_normal_slot = UInt16(s_rgba)
        gm.detail_normal_strength = Float32(0.75)
        gm.detail_uv_scale = Float32(16.0)
        gm.clearcoat = Float32(0.85)
        var gid = ren.register_glass_material(gm, AaaGlassParams(material_id=0, ior=1.48))
        assert_true(gid >= 0)
        assert_equal(ren.gpu_slot[0].materials[gid].albedo_tex, s_bc7)
        assert_equal(ren.gpu_slot[0].materials[gid].normal_tex, s_bc5)
        assert_equal(ren.gpu_slot[0].materials[gid].orm_tex, s_tok[1])
        assert_equal(ren.gpu_slot[0].materials[gid].detail_normal_tex, s_rgba)
        assert_true(abs(ren.gpu_slot[0].materials[gid].detail_normal_strength - Float32(0.75)) < Float32(1e-5))
        assert_true(abs(ren.gpu_slot[0].materials[gid].detail_uv_scale - Float32(16.0)) < Float32(1e-5))
        assert_true(abs(ren.gpu_slot[0].materials[gid].clearcoat - Float32(0.85)) < Float32(1e-5))

        # 16-bit bindless budget guard (`0..AAA_MAX_BINDLESS-1`, 4096 total slots)
        var px1 = List[UInt8](length=4, fill=255)
        while len(ren.gpu_slot[0].bindless_images) < 255:
            ren.gpu_slot[0].bindless_images.append(VulkanImage())
            ren.gpu_slot[0]._ensure_bindless_meta(len(ren.gpu_slot[0].bindless_images) - 1)
        var s_255 = ren.upload_rgba8_texture(px1, 1, 1)
        assert_equal(s_255, 255)
        while len(ren.gpu_slot[0].bindless_images) < AAA_MAX_BINDLESS - 1:
            ren.gpu_slot[0].bindless_images.append(VulkanImage())
            ren.gpu_slot[0]._ensure_bindless_meta(len(ren.gpu_slot[0].bindless_images) - 1)
        assert_equal(len(ren.gpu_slot[0].bindless_images), AAA_MAX_BINDLESS - 1)

        var tok_full = ren.upload_toksvig_normal_orm(nrm_ok, px_ok, 4, 4)
        assert_equal(tok_full[0], -1)
        assert_equal(tok_full[1], -1)

        # build_native_mesh_material respects < AAA_MAX_BINDLESS budget (last slot allocated, emissive capped out)
        var nmod = NativeModel()
        var nt0 = NativeTexture()
        nt0.width = 4
        nt0.height = 4
        nt0.pixels = px_ok.copy()
        var nt1 = NativeTexture()
        nt1.width = 4
        nt1.height = 4
        nt1.pixels = px_ok.copy()
        nmod.textures.append(nt0^)
        nmod.textures.append(nt1^)
        var nm = _make_box(0.5, 0.5, 0.5)
        nm.texture = 0
        nm.emissive_texture = 1
        var built_mat = ren.build_native_mesh_material(nm, nmod)
        assert_equal(Int(built_mat.albedo_slot), AAA_MAX_BINDLESS - 1)
        assert_equal(built_mat.emissive_slot, BINDLESS_SLOT_NONE)
        assert_equal(len(ren.gpu_slot[0].bindless_images), AAA_MAX_BINDLESS)

        assert_equal(ren.upload_bc7_texture(px_ok, 4, 4), -1)
        assert_equal(ren.upload_bc5_normal_texture(nrm_ok, 4, 4), -1)
        assert_equal(ren.upload_rgba8_texture(rgba_ok, 4, 4), -1)
        assert_equal(ren.upload_bc6h_texture(hdr_ok, 4, 4), -1)
        var tok_max = ren.upload_toksvig_normal_orm(nrm_ok, px_ok, 4, 4)
        assert_equal(tok_max[0], -1)
        assert_equal(tok_max[1], -1)
        assert_equal(ren.gpu_slot[0].upload_bc6h_texture(hdr_ok, 4, 4), -1)
    ren.shutdown()


def test_sun_after_mood_persistence_and_zero_rate_particles() raises:
    var stage = Stage3D("Sun & Particles Edge", width=160, height=120, headless=True)
    _ = stage.add(_make_box(), StageMaterial.pbr(Vec3(0.6, 0.6, 0.6)))

    # 1. set_camera with < 0.35m distance must normalize forward direction properly
    stage.set_camera(Vec3(0.0, 0.0, 0.0), Vec3(0.1, 0.0, 0.0))
    var st_opt = stage.app.resources.get_ptr[StageStateResource]()
    assert_true(Bool(st_opt))
    assert_true(abs(st_opt.value()[unsafe_offset=0].cam_rig.yaw_deg - Float32(90.0)) < Float32(1.0))

    # 2. AaaCelParams cache signature distinguishes advanced fields
    var cel_a = AaaCelParams()
    var cel_b = AaaCelParams()
    cel_b.hair_halo_strength = Float32(0.8)
    cel_b.receive_scene_shadows = False
    var mat_a = StageMaterial.from_cel(cel_a)
    var mat_b = StageMaterial.from_cel(cel_b)
    var id_a = stage.register_material(mat_a)
    var id_b = stage.register_material(mat_b)
    assert_true(id_a >= 0 and id_b >= 0 and id_a != id_b)

    # 3. neon_rain wind reset when switching moods
    stage.mood("neon_rain")
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var rend_opt = stage.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(rend_opt))
    if rend_opt.value()[unsafe_offset=0].uses_vulkan():
        assert_true(rend_opt.value()[unsafe_offset=0].gpu_slot[0].wind_velocity.x > Float32(1.0))
    stage.mood("void_gallery")
    assert_true(stage.step(Float32(1.0 / 60.0)))
    if rend_opt.value()[unsafe_offset=0].uses_vulkan():
        var wv = rend_opt.value()[unsafe_offset=0].gpu_slot[0].wind_velocity
        assert_true(abs(wv.x) < Float32(1e-5) and abs(wv.y) < Float32(1e-5) and abs(wv.z) < Float32(1e-5))
        assert_false(rend_opt.value()[unsafe_offset=0].gpu_slot[0].enable_gpu_rain)

    # 4. sun() after mood() persists across multiple stepped frames
    stage.mood("neon_rain")
    stage.sun(120.0, 40.0, Vec3(1.0, 0.6, 0.3), 2.5)
    for _ in range(3):
        assert_true(stage.step(Float32(1.0 / 60.0)))

    var env_e = st_opt.value()[unsafe_offset=0].env_entity
    var ec_opt = stage.app.world.get_ptr[EnvironmentComponent](env_e)
    var rw_opt = stage.app.resources.get_ptr[RenderWorld]()
    assert_true(Bool(ec_opt) and Bool(rw_opt))
    ref ec = ec_opt.value()[unsafe_offset=0]
    ref rw = rw_opt.value()[unsafe_offset=0]
    assert_true(abs(ec.sun_radiance.x - Float32(2.5)) < Float32(1e-3))
    assert_true(abs(ec.sun_radiance.y - Float32(1.5)) < Float32(1e-3))
    assert_true(abs(rw.sun_radiance.x - Float32(2.5)) < Float32(1e-3))
    assert_true(abs(rw.sun_radiance.y - Float32(1.5)) < Float32(1e-3))
    if rend_opt.value()[unsafe_offset=0].uses_vulkan():
        ref gpu = rend_opt.value()[unsafe_offset=0].gpu_slot[0]
        assert_true(abs(gpu.sun_radiance.x - Float32(2.5)) < Float32(1e-3))
        assert_true(abs(gpu.sun_radiance.y - Float32(1.5)) < Float32(1e-3))

    # sun_direction preserves sun_radiance
    stage.sun_direction(210.0, 50.0)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_true(abs(rw.sun_radiance.x - Float32(2.5)) < Float32(1e-3))

    # 5. particles(..., rate=0.0) emits 0 particles across frames
    _ = stage.particles("sparks", pos=Vec3(0.0, 1.0, 0.0), rate=0.0)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(len(rw.particle_emitters), 0)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(len(rw.particle_emitters), 0)

    stage.app.shutdown()


def _make_temp_dir(prefix: String) -> String:
    var tmpl = "/tmp/" + prefix + "_XXXXXX"
    var bytes = tmpl.as_bytes()
    var buf = List[UInt8](length=len(bytes) + 1, fill=0)
    for i in range(len(bytes)):
        buf[i] = bytes[i]
    var res = external_call["mkdtemp", Int](buf.unsafe_ptr())
    if res == 0:
        return ""
    var out = List[UInt8](length=len(bytes), fill=0)
    for i in range(len(bytes)):
        out[i] = buf[i]
    _ = len(buf)
    return String(unsafe_from_utf8=out)


def _linear_to_srgb_u8(v: Float32) -> Int:
    var c = max(Float32(0.0), min(Float32(1.0), v))
    var s = c * Float32(12.92) if c <= Float32(0.0031308) else Float32(1.055) * pow(c, Float32(1.0 / 2.4)) - Float32(0.055)
    return max(0, min(255, Int(s * Float32(255.0) + Float32(0.5))))


def test_tier2_moonlit_fog_horizon_glare_regression() raises:
    var tmp_dir = _make_temp_dir("flint_moonlit_reg")
    assert_true(tmp_dir.byte_length() > 0)
    var out_png = tmp_dir + "/moonlit_fog_t2.png"

    var stage = Stage3D(
        "Moonlit Fog Glare Regression",
        width=320,
        height=180,
        mood="moonlit_fog",
        headless=True,
        tier=RENDER_TIER_2_AAA_VISBUFFER_RT,
    )
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan())

    var stone = StageMaterial.pbr(Vec3(0.45, 0.45, 0.50), roughness=0.78, metallic=0.0)
    var bronze = StageMaterial.pbr(Vec3(0.80, 0.60, 0.30), roughness=0.25, metallic=0.85)
    var glass = StageMaterial.glass(Vec3(0.75, 0.92, 1.0), roughness=0.04, ior=1.5, opacity=0.10)
    var glow = StageMaterial.emissive(Vec3(0.55, 0.75, 1.0), intensity=4.0)

    _ = stage.add(_make_box(2.5, 0.2, 2.5), stone, pos=Vec3(0.0, -0.4, 0.0))
    _ = stage.add(_make_box(0.5, 0.8, 0.5), bronze, pos=Vec3(0.0, 0.5, 0.0))
    _ = stage.add(_make_sphere(0.55), glass, pos=Vec3(-1.2, 0.8, 0.4))
    _ = stage.add(_make_sphere(0.25), glow, pos=Vec3(1.2, 0.9, 0.2))
    stage.water_plane(y=-0.12)
    stage.frame_all()

    assert_true(stage.capture_shot(out_png))
    var was_vulkan = stage.uses_vulkan()
    stage.app.shutdown()

    var raw = read_bytes(out_png)
    var img = decode_png(raw, 4096)
    _ = remove_file(out_png)
    var dir_c = tmp_dir
    _ = external_call["rmdir", Int32](dir_c.as_c_string_span())

    assert_true(img.valid)
    assert_equal(img.width, 320)
    assert_equal(img.height, 180)
    assert_equal(len(img.pixels), 320 * 180)

    if was_vulkan:
        var green_cnt = 0
        var pink_cnt = 0
        var first = img.pixels[0]
        var diff_cnt = 0
        for i in range(len(img.pixels)):
            var px = img.pixels[i]
            if px != first:
                diff_cnt += 1
            var r = Int((px >> 16) & 0xFF)
            var g = Int((px >> 8) & 0xFF)
            var b = Int(px & 0xFF)
            if g > 80 and (g - r) > 40 and (g - b) > 40:
                green_cnt += 1
            if r > 80 and (r - g) > 40 and (r - b) > 30:
                pink_cnt += 1
        assert_true(diff_cnt > 1000)
        assert_equal(green_cnt, 0)
        assert_equal(pink_cnt, 0)


def test_bc6h_mode10_sharp_discontinuity_cpu_and_gpu() raises:
    # 1. Sharp-discontinuity 4x4 HDR tile that forces Mode 10 (`0x1E`) 2-subset encoding
    var col_top = Vec3(0.02, 0.04, 0.40)
    var col_bot = Vec3(0.80, 0.15, 0.02)
    var tile = List[Vec3](length=16, fill=col_top)
    for y in range(2, 4):
        for x in range(4):
            tile[y * 4 + x] = col_bot

    var bc6_tile = encode_bc6h_hdr(tile, 4, 4, partitioned=True)
    assert_equal(len(bc6_tile), 16)
    assert_equal(Int(bc6_tile[0] & 0x1F), 0x1E)

    var dec_tile = decode_bc6h_hdr(bc6_tile, 4, 4)
    assert_equal(len(dec_tile), 16)
    for y in range(4):
        var expected = col_top if y < 2 else col_bot
        for x in range(4):
            var got = dec_tile[y * 4 + x]
            assert_true(abs(got.x - expected.x) < max(Float32(0.03), expected.x * Float32(0.25)))
            assert_true(abs(got.y - expected.y) < max(Float32(0.03), expected.y * Float32(0.25)))
            assert_true(abs(got.z - expected.z) < max(Float32(0.03), expected.z * Float32(0.25)))

    # 2. Real Vulkan GPU upload + render + readback via `VK_FORMAT_BC6H_UFLOAT` env cubemap
    var ren = ScalableRenderer(tier=RENDER_TIER_2_AAA_VISBUFFER_RT, width=64, height=64)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(ren.uses_vulkan())

    if ren.uses_vulkan():
        var base_dim = ren.gpu_slot[0].env_cube_dim
        var mip_levels = ren.gpu_slot[0].env_mip_levels
        var ibl = BakedIblEnvironment()
        ibl.base_dim = base_dim
        ibl.mip_levels = mip_levels

        var mode10_blocks = 0
        var dec_top = Vec3(0.0, 0.0, 0.0)
        var dec_bot = Vec3(0.0, 0.0, 0.0)
        for mip in range(mip_levels):
            var m_dim = max(4, base_dim >> mip)
            for face in range(6):
                var face_hdr = List[Vec3](length=m_dim * m_dim, fill=col_top)
                for py in range(m_dim):
                    # Split inside block row by=3 (`y=12..15` at base_dim=32): `y < 14` vs `y >= 14`
                    var split_y = (m_dim // 2) - 2 if m_dim >= 16 else (m_dim // 2)
                    var c = col_top if py < split_y else col_bot
                    for px in range(m_dim):
                        face_hdr[py * m_dim + px] = c
                var encoded = encode_bc6h_hdr(face_hdr, m_dim, m_dim, partitioned=True)
                if mip == 0 and face == 4:
                    var by_split = (m_dim // 8) - 1
                    var bw_c = max(1, m_dim // 4)
                    for bx in range(bw_c):
                        var bi = by_split * bw_c + bx
                        if Int(encoded[bi * 16] & 0x1F) == 0x1E:
                            mode10_blocks += 1
                    var dec_face = decode_bc6h_hdr(encoded, m_dim, m_dim)
                    assert_equal(len(dec_face), m_dim * m_dim)
                    dec_top = dec_face[(by_split * 4 + 0) * m_dim + (m_dim // 2)]
                    dec_bot = dec_face[(by_split * 4 + 3) * m_dim + (m_dim // 2)]
                ibl.mip_face_bytes.append(encoded^)
        assert_true(mode10_blocks > 0)

        ref gpu = ren.gpu_slot[0]
        gpu.upload_ibl_environment(ibl)
        # Compare BC6H hardware sampling directly with the CPU decoder.
        gpu.sota_atmo.enabled = False
        gpu.display_mode = AAA_DISPLAY_LINEAR_SRGB
        gpu.tsr_history_weight = Float32(0.0)
        gpu.svgf_passes = 0
        gpu.enable_spec_reblur = False
        gpu.enable_auto_exposure = False
        gpu.camera_lens.vignette_strength = Float32(0.0)
        gpu.cloud_coverage = Float32(0.0)
        gpu.enable_froxel_fog = False
        gpu.enable_aerial_perspective = False
        gpu.bloom_intensity = Float32(0.0)
        gpu.glare_streak_strength = Float32(0.0)
        gpu.star_intensity = Float32(0.0)
        gpu.exposure = Float32(1.0)
        gpu.begin_frame(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0))
        assert_true(gpu.render_frame(capture_readback=True, force_readback=True))

        var px = ren.readback_pixels()
        assert_equal(len(px), 64 * 64)

        var corrupt_green = 0
        for i in range(len(px)):
            var argb = px[i]
            var r = Int((argb >> 16) & 0xFF)
            var g = Int((argb >> 8) & 0xFF)
            var b = Int(argb & 0xFF)
            if g > 80 and (g - r) > 40 and (g - b) > 40:
                corrupt_green += 1
        assert_equal(corrupt_green, 0)

        # `py=19` hits Mode `0x1E` block `by=3` subset 0 (`y=12..13`); `py=30` hits subset 1 (`y=14..15`)
        var px_top = px[19 * 64 + 32]
        var top_r = Int((px_top >> 16) & 0xFF)
        var top_g = Int((px_top >> 8) & 0xFF)
        var top_b = Int(px_top & 0xFF)
        assert_true(abs(top_r - _linear_to_srgb_u8(dec_top.x)) <= 12)
        assert_true(abs(top_g - _linear_to_srgb_u8(dec_top.y)) <= 12)
        assert_true(abs(top_b - _linear_to_srgb_u8(dec_top.z)) <= 12)

        var px_bot = px[30 * 64 + 32]
        var bot_r = Int((px_bot >> 16) & 0xFF)
        var bot_g = Int((px_bot >> 8) & 0xFF)
        var bot_b = Int(px_bot & 0xFF)
        assert_true(abs(bot_r - _linear_to_srgb_u8(dec_bot.x)) <= 12)
        assert_true(abs(bot_g - _linear_to_srgb_u8(dec_bot.y)) <= 12)
        assert_true(abs(bot_b - _linear_to_srgb_u8(dec_bot.z)) <= 12)
    ren.shutdown()


def test_stage_material_signature_and_hdr_ibl_mode10_and_guards() raises:
    # 1. Stage3D material signature distinguishes detail_normal_strength, detail_uv_scale, subsurface_slot
    var stage = Stage3D("Sig & IBL", width=64, height=64, headless=True)
    var sm0 = StageMaterial.pbr(Vec3(0.5, 0.5, 0.5))
    var sm1 = StageMaterial.pbr(Vec3(0.5, 0.5, 0.5))
    sm1.asset.detail_normal_strength = Float32(0.85)
    var sm2 = StageMaterial.pbr(Vec3(0.5, 0.5, 0.5))
    sm2.asset.detail_normal_strength = Float32(0.85)
    sm2.asset.detail_uv_scale = Float32(24.0)
    var sm3 = StageMaterial.pbr(Vec3(0.5, 0.5, 0.5))
    sm3.asset.subsurface_slot = UInt16(3)
    var id0 = stage.register_material(sm0)
    var id1 = stage.register_material(sm1)
    var id2 = stage.register_material(sm2)
    var id3 = stage.register_material(sm3)
    assert_true(id0 >= 0 and id1 != id0 and id2 != id1 and id2 != id0 and id3 != id0)

    # 2. bake_hdr_image_ibl_cubemap_and_sh9 Mode 0x1E + GPU render + upload_ibl_environment mismatch guard
    var hdr = HdrImage()
    hdr.valid = True
    hdr.width = 32
    hdr.height = 16
    hdr.pixels = List[Vec3](length=32 * 16, fill=Vec3(Float32(0.001), Float32(0.002), Float32(0.005)))
    for y in range(16):
        for x in range(32):
            if (y == 4 or y == 5) and (x >= 12 and x <= 14):
                hdr.pixels[y * 32 + x] = Vec3(Float32(65000.0), Float32(32000.0), Float32(8000.0))
    var hdr_ibl = bake_hdr_image_ibl_cubemap_and_sh9(hdr, base_dim=32, mip_levels=4, ggx_samples=8)
    var mode10_cnt = 0
    for face in range(6):
        ref blk = hdr_ibl.mip_face_bytes[face]
        var n_blk = len(blk) // 16
        for bi in range(n_blk):
            if Int(blk[bi * 16] & 0x1F) == 0x1E:
                mode10_cnt += 1
        var dec = decode_bc6h_hdr(blk, 32, 32)
        assert_equal(len(dec), 32 * 32)
        for dv in dec:
            assert_true(isfinite(dv.x) and isfinite(dv.y) and isfinite(dv.z))
            assert_true(dv.x >= Float32(0.0) and dv.y >= Float32(0.0) and dv.z >= Float32(0.0))
    assert_true(mode10_cnt > 0)

    var ren = ScalableRenderer(tier=RENDER_TIER_2_AAA_VISBUFFER_RT, width=64, height=64)
    if ren.uses_vulkan():
        ref gpu = ren.gpu_slot[0]
        gpu.upload_ibl_environment(hdr_ibl)
        var prev_sh0 = gpu.sh9_irradiance[0]

        # Mismatched base_dim / mip_levels must be ignored cleanly without mutating sh9_irradiance
        var hdr_small = HdrImage()
        hdr_small.valid = True
        hdr_small.width = 8
        hdr_small.height = 4
        hdr_small.pixels = List[Vec3](length=32, fill=Vec3(Float32(1.0), Float32(1.0), Float32(1.0)))
        var bad_dim = bake_hdr_image_ibl_cubemap_and_sh9(hdr_small, base_dim=16, mip_levels=4, ggx_samples=2)
        gpu.upload_ibl_environment(bad_dim)
        assert_true(abs(gpu.sh9_irradiance[0].x - prev_sh0.x) < Float32(1e-6))

        var bad_mips = bake_hdr_image_ibl_cubemap_and_sh9(hdr_small, base_dim=32, mip_levels=5, ggx_samples=2)
        gpu.upload_ibl_environment(bad_mips)
        assert_true(abs(gpu.sh9_irradiance[0].x - prev_sh0.x) < Float32(1e-6))
        assert_equal(gpu.vk.error, "")

        gpu.display_mode = AAA_DISPLAY_LINEAR_SRGB
        gpu.tsr_history_weight = Float32(0.0)
        gpu.svgf_passes = 0
        gpu.enable_auto_exposure = False
        gpu.exposure = Float32(1.0)
        gpu.begin_frame(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0))
        assert_true(gpu.render_frame(capture_readback=True, force_readback=True))
        var px = ren.readback_pixels()
        assert_equal(len(px), 64 * 64)
        var corrupt_green = 0
        for argb in px:
            var r = Int((argb >> 16) & 0xFF)
            var g = Int((argb >> 8) & 0xFF)
            var b = Int(argb & 0xFF)
            if g > 80 and (g - r) > 40 and (g - b) > 40:
                corrupt_green += 1
        assert_equal(corrupt_green, 0)
    ren.shutdown()


def test_stage_mesh_signature_nan_guards_and_bindless_eviction_retry() raises:
    # 1. C1-G1: _mesh_signature distinguishes vertex colors, normals, ao, double_sided, alpha_mode, alpha_cutoff
    var stage_sig = Stage3D("MeshSig", width=128, height=128, headless=True)
    var m_red = _make_box(0.5, 0.5, 0.5)
    for i in range(m_red.vertex_count()):
        m_red.colors[i * 4 + 0] = UInt8(255)
        m_red.colors[i * 4 + 1] = UInt8(0)
        m_red.colors[i * 4 + 2] = UInt8(0)
    var m_blue = _make_box(0.5, 0.5, 0.5)
    for i in range(m_blue.vertex_count()):
        m_blue.colors[i * 4 + 0] = UInt8(0)
        m_blue.colors[i * 4 + 1] = UInt8(0)
        m_blue.colors[i * 4 + 2] = UInt8(255)
    var id_red = stage_sig._resolve_mesh(m_red, 0)
    var id_red_dup = stage_sig._resolve_mesh(m_red, 0)
    var id_blue = stage_sig._resolve_mesh(m_blue, 0)
    assert_equal(id_red, id_red_dup)
    assert_true(id_red != id_blue, "meshes with different vertex colors must not collide")

    var m_inv = _make_box(0.5, 0.5, 0.5)
    for i in range(len(m_inv.normals)):
        m_inv.normals[i] = -m_inv.normals[i]
    var id_inv = stage_sig._resolve_mesh(m_inv, 0)
    assert_true(id_red != id_inv, "meshes with different normals must not collide")

    var m_ao = m_red.copy()
    for i in range(len(m_ao.ao)):
        m_ao.ao[i] = UInt8(16)
    var id_ao = stage_sig._resolve_mesh(m_ao, 0)
    assert_true(id_red != id_ao, "meshes with different AO must not collide")

    var m_ds = m_red.copy()
    m_ds.double_sided = not m_red.double_sided
    var id_ds = stage_sig._resolve_mesh(m_ds, 0)
    assert_true(id_red != id_ds, "meshes with different double_sided must not collide")

    var m_am = m_red.copy()
    m_am.alpha_mode = m_red.alpha_mode + 1
    var id_am = stage_sig._resolve_mesh(m_am, 0)
    assert_true(id_red != id_am, "meshes with different alpha_mode must not collide")

    var m_ac = m_red.copy()
    m_ac.alpha_cutoff = m_red.alpha_cutoff + Float32(0.25)
    var id_ac = stage_sig._resolve_mesh(m_ac, 0)
    assert_true(id_red != id_ac, "meshes with different alpha_cutoff must not collide")
    stage_sig.app.shutdown()

    # 2. C1-G2: NaN/Inf guards on set_camera, sun, sun_direction, point_light, spot_light, water_plane
    var nan32 = quiet_nan()
    var inf32 = infinity()
    var ninf32 = -infinity()
    var stage_nan = Stage3D("Stage NaN", width=128, height=128, headless=True)
    _ = stage_nan.add(_make_box(), StageMaterial.pbr())
    stage_nan.set_camera(Vec3(nan32, 1.0, 5.0), Vec3(0.0, nan32, 0.0), fov_deg=nan32)
    var eye = stage_nan.camera_eye()
    var tgt = stage_nan.camera_target()
    assert_true(isfinite(eye.x) and isfinite(eye.y) and isfinite(eye.z))
    assert_true(isfinite(tgt.x) and isfinite(tgt.y) and isfinite(tgt.z))
    stage_nan.set_camera(Vec3(inf32, 2.0, ninf32), Vec3(0.0, inf32, 0.0), fov_deg=inf32)
    eye = stage_nan.camera_eye()
    tgt = stage_nan.camera_target()
    assert_true(isfinite(eye.x) and isfinite(eye.y) and isfinite(eye.z))
    assert_true(isfinite(tgt.x) and isfinite(tgt.y) and isfinite(tgt.z))

    stage_nan.sun(nan32, inf32, Vec3(nan32, 1.0, inf32), nan32)
    stage_nan.sun_direction(ninf32, nan32)
    assert_true(isfinite(stage_nan.sun_azimuth()) and isfinite(stage_nan.sun_elevation()))
    _ = stage_nan.point_light(Vec3(nan32, 1.0, inf32), Vec3(nan32, 1.0, 1.0), intensity=nan32, radius=ninf32)
    _ = stage_nan.spot_light(
        Vec3(nan32, 2.0, 0.0),
        Vec3(0.0, inf32, 0.0),
        Vec3(nan32, 1.0, 1.0),
        intensity=inf32,
        radius=nan32,
        inner_deg=nan32,
        outer_deg=inf32,
    )
    stage_nan.water_plane(
        y=nan32,
        absorption=Vec3(nan32, inf32, 0.1),
        wave_scale=nan32,
        foam=inf32,
        bounds_min_xz=(nan32, Float32(-10.0)),
        bounds_max_xz=(Float32(10.0), inf32),
    )
    assert_true(stage_nan.step(Float32(1.0 / 60.0)))
    ref rw = stage_nan.app.resources.get_ptr[RenderWorld]().value()[unsafe_offset=0]
    assert_true(isfinite(rw.sun_dir.x) and isfinite(rw.sun_dir.y) and isfinite(rw.sun_dir.z))
    assert_true(isfinite(rw.sun_radiance.x) and isfinite(rw.sun_radiance.y) and isfinite(rw.sun_radiance.z))
    assert_true(isfinite(rw.cluster_lights[0].position.x) and isfinite(rw.cluster_lights[0].radiance.x) and isfinite(rw.cluster_lights[0].radius))
    assert_true(isfinite(rw.cluster_lights[1].position.x) and isfinite(rw.cluster_lights[1].radiance.x) and isfinite(rw.cluster_lights[1].radius))
    ref rn = stage_nan.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0]
    assert_true(isfinite(rn.water_level_y) and isfinite(rn.water_absorption_rgb.x) and isfinite(rn.water_absorption_rgb.y))
    assert_true(isfinite(rn.water_wave_scale) and isfinite(rn.water_foam))
    stage_nan.app.shutdown()

    # 3. C1-G3: _resolve_material & register_material must not cache degraded texture-less fallback on bindless saturation
    var stage_ev = Stage3D("MatCache Evict", width=128, height=128, headless=True)
    if stage_ev.uses_vulkan():
        ref ren_ev = stage_ev.app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]
        var idx = 0
        while len(ren_ev.gpu_slot[0].bindless_images) < 16 and idx < 32:
            var px_fill = List[UInt32](
                length=16,
                fill=UInt32(0xFF000000) | (UInt32((idx * 37) & 0xFF) << 16) | (UInt32((idx * 73) & 0xFF) << 8) | UInt32((idx * 19) & 0xFF),
            )
            _ = ren_ev.upload_procedural_texture(px_fill, 4, 4, 0, srgb=True, generate_mips=True)
            idx += 1
        while len(ren_ev.gpu_slot[0].bindless_images) < AAA_MAX_BINDLESS:
            ren_ev.gpu_slot[0].bindless_images.append(VulkanImage())
            ren_ev.gpu_slot[0]._ensure_bindless_meta(len(ren_ev.gpu_slot[0].bindless_images) - 1)

        var mat_val = StageMaterial.pbr(Vec3(1.0, 1.0, 1.0))
        mat_val.pending_albedo_px = List[UInt32](length=64, fill=UInt32(0xFFFF0000))
        mat_val.pending_albedo_w = 8
        mat_val.pending_albedo_h = 8
        var mid1 = stage_ev._resolve_material(mat_val)
        assert_equal(Int(ren_ev.materials[mid1].albedo_slot), Int(BINDLESS_SLOT_NONE))

        var mat_mut = StageMaterial.pbr(Vec3(0.9, 0.9, 0.9))
        mat_mut.pending_albedo_px = List[UInt32](length=64, fill=UInt32(0xFF00FF00))
        mat_mut.pending_albedo_w = 8
        mat_mut.pending_albedo_h = 8
        var mreg1 = stage_ev.register_material(mat_mut)
        assert_equal(Int(ren_ev.materials[mreg1].albedo_slot), Int(BINDLESS_SLOT_NONE))
        assert_equal(mat_mut.mat_stage_uid, UInt64(0))

        ren_ev.gpu_slot[0].evict_bindless_texture_slot(5)
        var mid2 = stage_ev._resolve_material(mat_val)
        assert_true(Int(ren_ev.materials[mid2].albedo_slot) != Int(BINDLESS_SLOT_NONE))

        ren_ev.gpu_slot[0].evict_bindless_texture_slot(6)
        var mreg2 = stage_ev.register_material(mat_mut)
        assert_true(Int(ren_ev.materials[mreg2].albedo_slot) != Int(BINDLESS_SLOT_NONE))
        assert_true(mat_mut.mat_stage_uid != UInt64(0))
    stage_ev.app.shutdown()


def test_stage_transforms_particles_and_extreme_frame_all_guards() raises:
    var nan32 = quiet_nan()
    var inf32 = infinity()
    var ninf32 = -infinity()

    # 1. Stage3D.add/group/set_pos/set_rot/set_scale/particles NaN/Inf/overflow guards
    var st = Stage3D("Stage Extra Guards", width=128, height=128, headless=True)
    var g = st.group(
        "g",
        pos=Vec3(nan32, 0.0, 0.0),
        rot_deg=Vec3(inf32, 0.0, 0.0),
        scale=Vec3(nan32, 1.0, 1.0),
    )
    var h = st.add(
        _make_box(),
        StageMaterial.pbr(),
        pos=Vec3(nan32, 2.0, inf32),
        rot_deg=Vec3(0.0, nan32, 0.0),
        scale=Vec3(inf32, Float32(1e38), 1.0),
        parent=g,
    )
    st.set_pos(h, Vec3(nan32, 3.0, ninf32))
    st.set_rot(h, Vec3(inf32, 10.0, 0.0))
    st.set_scale(h, Vec3(nan32, 2.0, inf32))
    _ = st.particles("sparks", pos=Vec3(nan32, 1.0, inf32), rate=Float32(1e38), scale=Float32(1e38))
    _ = st.particles("smoke", pos=Vec3(0.0, 0.0, 0.0), rate=inf32, scale=nan32)
    assert_true(st.step(Float32(1.0 / 60.0)))
    ref rw = st.app.resources.get_ptr[RenderWorld]().value()[unsafe_offset=0]
    assert_true(len(rw.instances) >= 1)
    for v in rw.instances[0].world_mat.values:
        assert_true(isfinite(v), "instance world_mat must stay finite")
    assert_true(len(rw.particle_emitters) >= 2)
    for ei in range(len(rw.particle_emitters)):
        ref em = rw.particle_emitters[ei]
        assert_true(isfinite(em.origin.x) and isfinite(em.origin.y) and isfinite(em.origin.z))
        assert_true(isfinite(em.velocity.x) and isfinite(em.velocity.y) and isfinite(em.velocity.z))
        assert_true(isfinite(em.velocity_spread) and isfinite(em.size) and isfinite(em.spawn_radius))
        assert_true(em.spawn_count >= 0 and em.spawn_count <= 8191)
    st.app.shutdown()

    # 2. _frame_all_state on 2e38 extreme scene must keep camera target/eye finite
    var st_huge = Stage3D("Huge Frame", width=128, height=128, headless=True)
    _ = st_huge.add(_make_box(Float32(0.5e38), Float32(0.5), Float32(0.5)), StageMaterial.pbr(), pos=Vec3(Float32(2e38), 0.0, 0.0))
    st_huge.frame_all()
    var h_tgt = st_huge.camera_target()
    var h_eye = st_huge.camera_eye()
    assert_true(isfinite(h_tgt.x) and isfinite(h_tgt.y) and isfinite(h_tgt.z))
    assert_true(isfinite(h_eye.x) and isfinite(h_eye.y) and isfinite(h_eye.z))
    assert_true(h_tgt.x > Float32(1e38), "huge scene target.x must frame around 2e38, got " + String(h_tgt.x))
    st_huge.app.shutdown()

    # 3. _mesh_local_aabb skips NaN vertex 0 instead of poisoning the whole AABB
    var st_nan_v0 = Stage3D("NaN V0 Frame", width=128, height=128, headless=True)
    var m_nan_v0 = _make_box(0.5, 0.5, 0.5)
    for i in range(m_nan_v0.vertex_count()):
        m_nan_v0.positions[i * 3 + 0] += Float32(100.0)
    m_nan_v0.positions[0] = nan32
    _ = st_nan_v0.add(m_nan_v0, StageMaterial.pbr())
    st_nan_v0.frame_all()
    var v0_tgt = st_nan_v0.camera_target()
    assert_true(isfinite(v0_tgt.x) and abs(v0_tgt.x - Float32(100.0)) < Float32(1.0), "target must ignore NaN v0 and frame x=100")
    st_nan_v0.app.shutdown()


def _make_grid(w: Float32 = 10.0, d: Float32 = 10.0) -> NativeMesh:
    var mb = MeshBuilder()
    var hw = w * Float32(0.5)
    var hd = d * Float32(0.5)
    var i0 = mb.add_vertex(Vec3(-hw, 0.0, -hd), Vec3(0.0, 1.0, 0.0), 0.0, 0.0)
    var i1 = mb.add_vertex(Vec3(hw, 0.0, -hd), Vec3(0.0, 1.0, 0.0), 1.0, 0.0)
    var i2 = mb.add_vertex(Vec3(hw, 0.0, hd), Vec3(0.0, 1.0, 0.0), 1.0, 1.0)
    var i3 = mb.add_vertex(Vec3(-hw, 0.0, hd), Vec3(0.0, 1.0, 0.0), 0.0, 1.0)
    mb.add_quad(i0, i3, i2, i1)
    return mb^.finish()


def test_tier5_stage_scatter_hierarchy_and_step_dt_regressions() raises:
    # 1. T5-G4a: Stage3D.scatter with scale_min/max = 2e38 clamps uniform_scale & world_mat
    var st_sc = Stage3D("T5G4 Scatter", width=64, height=64, headless=True)
    var hs = st_sc.scatter(
        _make_box(0.5, 0.5, 0.5),
        StageMaterial.pbr(),
        _make_grid(10.0, 10.0),
        count=4,
        min_dist=0.5,
        seed=1,
        scale_min=Float32(2e38),
        scale_max=Float32(2e38),
    )
    assert_true(len(hs) > 0)
    assert_true(st_sc.step(Float32(1.0 / 60.0)))
    ref rw_sc = st_sc.app.resources.get_ptr[RenderWorld]().value()[unsafe_offset=0]
    assert_equal(len(rw_sc.instances), len(hs))
    for inst in rw_sc.instances:
        assert_true(isfinite(inst.uniform_scale) and inst.uniform_scale <= Float32(1.0e7))
        for mv in inst.world_mat.values:
            assert_true(isfinite(mv))
    st_sc.app.shutdown()

    # 2. T5-G4b: Parent-child hierarchy overflow (group(scale=1e6) + add(pos=1e35) & deep nested 1e6 scales)
    var st_hi = Stage3D("T5G4 Hierarchy", width=64, height=64, headless=True)
    var g1 = st_hi.group("big", scale=Vec3(Float32(1e6), Float32(1e6), Float32(1e6)))
    var c1 = st_hi.add(_make_box(), StageMaterial.pbr(), pos=Vec3(Float32(1e35), 0.0, 0.0), parent=g1)
    var g2 = st_hi.group("nested", scale=Vec3(Float32(1e6), Float32(1e6), Float32(1e6)), parent=g1)
    var g3 = st_hi.group("nested2", scale=Vec3(Float32(1e6), Float32(1e6), Float32(1e6)), parent=g2)
    var g4 = st_hi.group("nested3", scale=Vec3(Float32(1e6), Float32(1e6), Float32(1e6)), parent=g3)
    var c2 = st_hi.add(_make_box(), StageMaterial.pbr(), pos=Vec3(1.0, 2.0, 3.0), scale=Vec3(Float32(1e6), Float32(1e6), Float32(1e6)), parent=g4)
    st_hi.frame_all()
    assert_true(isfinite(st_hi.camera_target().x) and isfinite(st_hi.camera_eye().x))
    assert_true(st_hi.step(Float32(1.0 / 60.0)))
    ref rw_hi = st_hi.app.resources.get_ptr[RenderWorld]().value()[unsafe_offset=0]
    assert_equal(len(rw_hi.instances), 2)
    for inst in rw_hi.instances:
        assert_true(isfinite(inst.uniform_scale) and inst.uniform_scale <= Float32(2.0e6))
        for mv in inst.world_mat.values:
            assert_true(isfinite(mv))
    ref gt1 = st_hi.app.world.get_ptr[GlobalTransform](st_hi.entity_of(c1)).value()[unsafe_offset=0]
    ref gt2 = st_hi.app.world.get_ptr[GlobalTransform](st_hi.entity_of(c2)).value()[unsafe_offset=0]
    assert_true(isfinite(gt1.translation.x) and gt1.translation.x > Float32(1e38))
    for mv in gt2.matrix.values:
        assert_true(isfinite(mv))
    st_hi.app.shutdown()

    # 3. T5-G4c: Stage3D.step(2e38) repeated calls keep time_sec & RenderWorld.scene_time_sec finite,
    #    while preserving normal animation steps (e.g. dt=1.0, 5.0).
    var st_dt = Stage3D("T5G4 StepDt", width=64, height=64, headless=True)
    _ = st_dt.add(_make_box(), StageMaterial.pbr())
    assert_true(st_dt.step(Float32(1.0)))
    assert_true(abs(st_dt.time_sec - Float32(1.0)) < Float32(1e-4))
    assert_true(st_dt.step(Float32(5.0)))
    assert_true(abs(st_dt.time_sec - Float32(6.0)) < Float32(1e-4))
    assert_true(st_dt.step(Float32(2e38)))
    assert_true(st_dt.step(Float32(2e38)))
    assert_true(isfinite(st_dt.time_sec) and st_dt.time_sec < Float32(100.0))
    ref rw_dt = st_dt.app.resources.get_ptr[RenderWorld]().value()[unsafe_offset=0]
    assert_true(isfinite(rw_dt.scene_time_sec) and rw_dt.scene_time_sec < Float32(100.0))
    assert_true(isfinite(st_dt.camera_eye().x))
    st_dt.app.shutdown()


def _ergonomics_frame_cb(mut stage: Stage3D, _dt: Float32):
    var n = stage.state_get_i64("frame.counter", Int64(0)) + Int64(1)
    stage.state_set_i64("frame.counter", n)
    var p = stage.state_get_vec3("mover.pos", Vec3(0.0, 0.0, 0.0))
    stage.state_set_vec3("mover.pos", Vec3(p.x + Float32(1.0), p.y + Float32(2.0), p.z + Float32(3.0)))


def test_wave2c_tweak_ergonomics_and_typed_user_state() raises:
    var stage = Stage3D("Wave 2C Ergonomics", width=64, height=64, headless=True)

    # 1. tweak_changed, tweak_color, tweak_vec3
    _ = stage.tweak_number("sun.azimuth", Float32(38.0), Float32(0.0), Float32(360.0), Float32(1.0))
    _ = stage.tweak_color("mat.tint", Vec3(0.25, 0.50, 0.75))
    _ = stage.tweak_vec3("rig.offset", Vec3(1.0, -2.0, 3.0), Float32(-10.0), Float32(10.0), Float32(0.1))

    assert_false(stage.tweak_changed("sun.azimuth"), "newly registered tweak must not be dirty")
    assert_false(stage.tweak_changed("mat.tint"), "newly registered color tweak must not be dirty")
    assert_false(stage.tweak_changed("rig.offset"), "newly registered vec3 tweak must not be dirty")

    var c0 = stage.tweak_get_color("mat.tint")
    assert_true(abs(c0.x - Float32(0.25)) < Float32(0.02))
    assert_true(abs(c0.y - Float32(0.50)) < Float32(0.02))
    assert_true(abs(c0.z - Float32(0.75)) < Float32(0.02))

    var v0 = stage.tweak_get_vec3("rig.offset")
    assert_true(abs(v0.x - Float32(1.0)) < Float32(0.05))
    assert_true(abs(v0.y - Float32(-2.0)) < Float32(0.05))
    assert_true(abs(v0.z - Float32(3.0)) < Float32(0.05))

    assert_true(stage.tweak_set("sun.azimuth", Float32(120.0)))
    assert_true(stage.tweak_changed("sun.azimuth"), "changed() must fire once after value change")
    assert_false(stage.tweak_changed("sun.azimuth"), "changed() must reset after being read")

    assert_true(stage.tweak_set_color("mat.tint", Vec3(0.90, 0.20, 0.10)))
    assert_true(stage.tweak_changed("mat.tint"), "changed() must detect color channel updates")
    assert_false(stage.tweak_changed("mat.tint"))
    var c1 = stage.tweak_get_color("mat.tint")
    assert_true(abs(c1.x - Float32(0.90)) < Float32(0.02))
    assert_true(abs(c1.y - Float32(0.20)) < Float32(0.02))
    assert_true(abs(c1.z - Float32(0.10)) < Float32(0.02))

    assert_true(stage.tweak_set_vec3("rig.offset", Vec3(-4.0, 5.0, -6.0)))
    assert_true(stage.tweak_changed("rig.offset"), "changed() must detect vec3 axis updates")
    assert_false(stage.tweak_changed("rig.offset"))
    var v1 = stage.tweak_get_vec3("rig.offset")
    assert_true(abs(v1.x - Float32(-4.0)) < Float32(0.05))
    assert_true(abs(v1.y - Float32(5.0)) < Float32(0.05))
    assert_true(abs(v1.z - Float32(-6.0)) < Float32(0.05))

    # 2. Typed user state: i64 (exact >2^53), vec3, and raw POD bytes across on_frame steps
    var big_id = Int64(0x123456789ABCDEF0)
    stage.state_set_i64("seed.big", big_id)
    assert_equal(stage.state_get_i64("seed.big", Int64(0)), big_id)
    assert_equal(stage.state_get_i64("missing.key", Int64(-42)), Int64(-42))

    var blob = List[UInt8]()
    blob.append(UInt8(0xDE))
    blob.append(UInt8(0xAD))
    blob.append(UInt8(0xBE))
    blob.append(UInt8(0xEF))
    stage.set_state_bytes(blob)
    var got_blob = stage.get_state_bytes()
    assert_equal(len(got_blob), 4)
    assert_equal(Int(got_blob[0]), 0xDE)
    assert_equal(Int(got_blob[3]), 0xEF)

    stage.on_frame(_ergonomics_frame_cb)
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(stage.state_get_i64("frame.counter", Int64(0)), Int64(2))
    var pos = stage.state_get_vec3("mover.pos")
    assert_true(abs(pos.x - Float32(2.0)) < Float32(1e-4))
    assert_true(abs(pos.y - Float32(4.0)) < Float32(1e-4))
    assert_true(abs(pos.z - Float32(6.0)) < Float32(1e-4))

    # 3. Export web tweaks JSON and Studio .flscn snapshot directly from Stage3D
    var tw_json = stage.export_web_tweaks_json()
    assert_true(tw_json.find('"sun.azimuth"').or_else(-1) >= 0)
    assert_true(tw_json.find('"kind": "color"').or_else(-1) >= 0)
    assert_true(tw_json.find('"kind": "vec3"').or_else(-1) >= 0)
    var pid = Int(external_call["getpid", Int32]())
    var flscn_out = "build/test_sketch_stage_export_" + String(pid) + ".flscn"
    assert_true(stage.export_flscn(flscn_out))
    assert_true(file_size(flscn_out) > 128)
    _ = remove_file(flscn_out)
    stage.app.shutdown()


def main() raises:
    test_stage_material_and_color_space()
    test_stage_move_safety_and_hierarchy_frame_all()
    test_all_six_mood_presets()
    test_lights_water_and_particles()
    test_tweaks_registration_input_blocking_and_callback()
    test_headless_shot_png_capture()
    test_tier0_water_near_plane_and_void_gallery_parity()
    test_tier2_texture_upload_guards_and_glass_slots()
    test_sun_after_mood_persistence_and_zero_rate_particles()
    test_tier2_moonlit_fog_horizon_glare_regression()
    test_bc6h_mode10_sharp_discontinuity_cpu_and_gpu()
    test_stage_material_signature_and_hdr_ibl_mode10_and_guards()
    test_stage_mesh_signature_nan_guards_and_bindless_eviction_retry()
    test_stage_transforms_particles_and_extreme_frame_all_guards()
    test_tier5_stage_scatter_hierarchy_and_step_dt_regressions()
    test_wave2c_tweak_ergonomics_and_typed_user_state()
    print("[PASS] test_flint_v5_sketch_stage")
