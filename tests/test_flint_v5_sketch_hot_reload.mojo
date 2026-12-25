"""Flint v5 Milestone 4A Test Suite: `HotReloadHost` Sketch Hot-Reload (`flint.sketch.guest` & `flint.sketch.host`).

Verifies:
1. Thin C-ABI guest `.so` builds (`flint.sketch.guest` + `flint.procedural.{shapes,textures}`) at `-O0 --Werror` in `< 5.0 s`.
2. `SketchHostContext` + `HotReloadHost` `reload_generation` `1 -> 2 -> ...` across both `main()` and `sketch_build(mut stage: Stage3D)`.
3. Preservation of host PID, `CameraRig` pose (`camera_eye()` / `camera_target()`), and `TweakPanel` overrides
   (`tweaks.cfg` `tweak_load()` AND runtime `tweak_set()` even when v2 changes the code default, while non-overridden tweaks pick up v2 defaults).
4. Clean teardown/reset of scene entities, lights, water plane, particles, GPU meshes, materials, and bindless `< 255` texture slots across repeated reloads.
5. Error rollback on failing `on_load` `.so` keeps previous valid `.so` ticking (`rollback_count` increments) and distinct non-blank PNGs are rendered across reloads.
"""
from std.ffi import external_call
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.image import decode_png
from flint.core.math import Vec3
from flint.devtools.tweaks import TweakPanel
from flint.platform.os import (
    env_flag,
    env_value,
    file_size,
    get_time,
    make_dirs,
    read_bytes,
    remove_file,
    write_bytes,
)
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderWorld,
    ScalableRenderer,
)
from flint.sketch._bridge import compute_sketch_abi_layout_hash
from flint.sketch.host import SketchHostBridgeResource, SketchHostContext
from flint.sketch.stage import StageStateResource


def _write_text(path: String, text: String) -> Bool:
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_bytes(path, buf)


def _resolve_mojo_and_env() -> Tuple[String, String]:
    var candidates = List[String]()
    var fmb = env_value("FLINT_MOJO_BIN")
    if fmb.byte_length() > 0:
        candidates.append(fmb)
    var mb = env_value("MOJO")
    if mb.byte_length() > 0:
        candidates.append(mb)
    var mp = env_value("MOJO_PREFIX")
    if mp.byte_length() > 0:
        candidates.append(mp + "/bin/mojo")
    var cp = env_value("CONDA_PREFIX")
    if cp.byte_length() > 0:
        candidates.append(cp + "/bin/mojo")
    candidates.append(".pixi/envs/default/bin/mojo")
    candidates.append("../.pixi/envs/default/bin/mojo")

    for i in range(len(candidates)):
        var c = candidates[i]
        if file_size(c) > 0:
            var idx = c.rfind("/bin/mojo").or_else(-1)
            var prefix = String(c[byte=0:idx]) if idx > 0 else String("")
            return (c, prefix)
    return (String(""), String(""))


def _compile_guest_so(
    mojo_bin: String,
    mojo_prefix: String,
    src_path: String,
    so_path: String,
    opt_level: String = "-O0",
) -> Float64:
    var env_cmd = String("")
    if mojo_prefix.byte_length() > 0:
        env_cmd = (
            "MODULAR_HOME='" + mojo_prefix + "/share/max' "
            + "LD_LIBRARY_PATH='" + mojo_prefix + "/lib:'\"${LD_LIBRARY_PATH:-}\" "
        )
    var cmd = (
        env_cmd
        + "'" + mojo_bin + "' build '" + src_path + "' --emit shared-lib -o '" + so_path
        + "' -I src " + opt_level + " --fp-mode contract=off --Werror"
    )
    var t0 = get_time()
    var rc = external_call["system", Int32](cmd.as_c_string_span())
    var dt = get_time() - t0
    if rc != 0:
        return -1.0
    return dt


def _guest_footer_main(raises_main: Bool = False) -> String:
    var s = String("\nfrom flint.sketch.guest import (\n")
    s += "    _GUEST_PLUGIN_API_VERSION,\n"
    s += "    _guest_bind_host,\n"
    s += "    _guest_step_host,\n"
    s += "    _guest_unload_host,\n"
    s += ")\n\n"
    s += '@export("flint_plugin_api_version")\n'
    s += 'def flint_plugin_api_version() abi("C") -> UInt32:\n'
    s += "    return _GUEST_PLUGIN_API_VERSION\n\n"
    s += '@export("flint_plugin_on_load")\n'
    s += 'def flint_plugin_on_load(api_ptr: Int, _world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:\n'
    s += "    if not _guest_bind_host(api_ptr, res_ptr, is_reload):\n"
    s += "        return Int32(-2)\n"
    if raises_main:
        s += "    try:\n"
        s += "        _flint_user_sketch_main()\n"
        s += "    except _err:\n"
        s += "        return Int32(-1)\n"
    else:
        s += "    _flint_user_sketch_main()\n"
    s += "    return Int32(0)\n\n"
    s += '@export("flint_plugin_on_step")\n'
    s += 'def flint_plugin_on_step(api_ptr: Int, _world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:\n'
    s += "    return _guest_step_host(api_ptr, res_ptr, dt)\n\n"
    s += '@export("flint_plugin_on_unload")\n'
    s += 'def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:\n'
    s += "    _guest_unload_host()\n"
    return s^


def _guest_footer_sketch_build() -> String:
    var s = String("\nfrom flint.sketch.guest import (\n")
    s += "    Stage3D as _FlintGuestStage3D,\n"
    s += "    _GUEST_PLUGIN_API_VERSION,\n"
    s += "    _guest_bind_host,\n"
    s += "    _guest_step_host,\n"
    s += "    _guest_unload_host,\n"
    s += ")\n\n"
    s += '@export("flint_plugin_api_version")\n'
    s += 'def flint_plugin_api_version() abi("C") -> UInt32:\n'
    s += "    return _GUEST_PLUGIN_API_VERSION\n\n"
    s += '@export("flint_plugin_on_load")\n'
    s += 'def flint_plugin_on_load(api_ptr: Int, _world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:\n'
    s += "    if not _guest_bind_host(api_ptr, res_ptr, is_reload):\n"
    s += "        return Int32(-2)\n"
    s += "    var s = _FlintGuestStage3D()\n"
    # Both clear callbacks carry absent values across the dynamic library ABI.
    s += "    s.clear_camera_spline()\n"
    s += "    s.clear_image_effects()\n"
    s += "    var empty = List[UInt32]()\n"
    s += "    s._v6_update_foliage_tramples_words(empty, empty)\n"
    s += "    sketch_build(s)\n"
    s += "    s.run()\n"
    s += "    return Int32(0)\n\n"
    s += '@export("flint_plugin_on_step")\n'
    s += 'def flint_plugin_on_step(api_ptr: Int, _world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:\n'
    s += "    return _guest_step_host(api_ptr, res_ptr, dt)\n\n"
    s += '@export("flint_plugin_on_unload")\n'
    s += 'def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:\n'
    s += "    _guest_unload_host()\n"
    return s^


def _v1_source(cfg_path: String) -> String:
    var s = String("from flint.core.math import Vec3\n")
    s += "from flint.procedural.shapes import box, grid\n"
    s += "from flint.procedural.textures import TexCanvas, mat_clay, mat_pbr\n"
    s += "from flint.sketch.guest import Stage3D\n\n"
    s += "def _on_frame(mut stage: Stage3D, _dt: Float32):\n"
    s += '    var angle = stage.state_get("wheel.angle") + 1\n'
    s += '    stage.state_set("wheel.angle", angle)\n'
    s += '    stage.set_rot(stage.find("wheel"), Vec3(0, angle, 0))\n'
    s += '    var n = stage.tweak_get_int("step_ticks") + 1\n'
    s += '    _ = stage.tweak_set("step_ticks", Float32(n))\n'
    s += "    stage.set_camera(Vec3(4.1, 2.7, 5.1), Vec3(0.0, 0.3, 0.0), Float32(55.0))\n"
    s += '    _ = stage.tweak_set("mat.roughness", Float32(0.75))\n\n'
    s += "def _flint_user_sketch_main():\n"
    s += '    var stage = Stage3D("HotV1", width=240, height=135, mood="golden_hour", headless=True)\n'
    s += "    var c = TexCanvas(32, 32)\n"
    s += "    c.checker(8)\n"
    s += "    var slot = c.upload(stage)\n"
    s += '    _ = stage.tweak_number("exposure", Float32(1.0), Float32(0.2), Float32(4.0), Float32(0.05))\n'
    s += '    _ = stage.tweak_number("mat.roughness", Float32(0.25), Float32(0.05), Float32(0.95), Float32(0.05))\n'
    s += '    _ = stage.tweak_number("plain.val", Float32(1.0), Float32(0.0), Float32(10.0), Float32(0.1))\n'
    s += '    _ = stage.tweak_int("step_ticks", 0, 0, 100000)\n'
    s += '    _ = stage.tweak_load()\n'
    s += "    _ = stage.add(grid(8.0, 8.0, 6, 6, True), mat_clay(Vec3(0.35, 0.35, 0.38)), pos=Vec3(0.0, -0.6, 0.0))\n"
    s += '    _ = stage.add(box(1.0, 1.0, 1.0, 0.04, False), mat_pbr(Vec3(0.90, 0.22, 0.18), stage.tweak_get("mat.roughness"), Float32(0.2), albedo_tex=slot), pos=Vec3(0.0, 0.4, 0.0), name="wheel")\n'
    s += "    _ = stage.point_light(Vec3(2.0, 3.0, 2.0), Vec3(1.0, 0.7, 0.4), intensity=Float32(16.0), radius=Float32(12.0))\n"
    s += "    stage.water_plane(y=-0.3)\n"
    s += '    _ = stage.particles("sparks", pos=Vec3(0.0, 1.0, 0.0), rate=Float32(12.0))\n'
    s += "    stage.set_camera(Vec3(3.2, 2.2, 4.2), Vec3(0.0, 0.3, 0.0), Float32(55.0))\n"
    s += "    stage.on_frame(_on_frame)\n"
    s += "    stage.run()\n"
    _ = cfg_path
    return s + _guest_footer_main(False)


def _v2_source(seed_offset: Int, with_water: Bool = False) -> String:
    var s = String("from flint.core.math import Vec3\n")
    s += "from flint.procedural.shapes import grid, torus\n"
    s += "from flint.procedural.textures import TexCanvas, mat_clay, mat_pbr\n"
    s += "from flint.sketch.guest import Stage3D\n\n"
    s += "def _on_frame_v2(mut stage: Stage3D, _dt: Float32):\n"
    s += '    var angle = stage.state_get("wheel.angle") + 10\n'
    s += '    stage.state_set("wheel.angle", angle)\n'
    s += '    stage.set_rot(stage.find("wheel"), Vec3(0, angle, 0))\n'
    s += '    var n = stage.tweak_get_int("step_ticks_v2") + 1\n'
    s += '    _ = stage.tweak_set("step_ticks_v2", Float32(n))\n\n'
    s += "def sketch_build(mut stage: Stage3D):\n"
    s += '    stage.mood("neon_rain")\n'
    # Same initial view as v1. Retain the live camera position after orbiting.
    s += "    stage.set_camera(Vec3(3.2, 2.2, 4.2), Vec3(0.0, 0.3, 0.0), Float32(55.0))\n"
    s += "    for ti in range(4):\n"
    s += "        var c = TexCanvas(32, 32)\n"
    s += "        c.wood_grain(Float32(6.0), Float32(0.35), " + String(seed_offset) + " + ti)\n"
    s += "        var slot = c.upload(stage)\n"
    s += "        _ = slot\n"
    s += "    var c_main = TexCanvas(32, 32)\n"
    s += "    c_main.marble(Float32(4.0), 3, " + String(seed_offset + 99) + ")\n"
    s += "    var main_slot = c_main.upload(stage)\n"
    s += '    _ = stage.tweak_number("exposure", Float32(1.0), Float32(0.2), Float32(4.0), Float32(0.05))\n'
    s += '    _ = stage.tweak_number("mat.roughness", Float32(0.15), Float32(0.05), Float32(0.95), Float32(0.05))\n'
    s += '    _ = stage.tweak_number("plain.val", Float32(3.5), Float32(0.0), Float32(10.0), Float32(0.1))\n'
    s += '    _ = stage.tweak_int("step_ticks_v2", 0, 0, 100000)\n'
    s += "    _ = stage.add(grid(8.0, 8.0, 6, 6, True), mat_clay(Vec3(0.30, 0.32, 0.38)), pos=Vec3(0.0, -0.6, 0.0))\n"
    s += '    _ = stage.add(torus(0.85, 0.28, 20, 12, True), mat_pbr(Vec3(0.16, 0.65, 0.92), stage.tweak_get("mat.roughness"), Float32(0.55), albedo_tex=main_slot), pos=Vec3(0.0, 0.5, 0.0), name="wheel")\n'
    if with_water:
        s += "    stage.water_plane(y=-0.2)\n"
    s += "    stage.on_frame(_on_frame_v2)\n"
    return s + _guest_footer_sketch_build()


def _fail_source() -> String:
    var s = String("from flint.sketch.guest import (\n")
    s += "    Stage3D,\n"
    s += "    _GUEST_PLUGIN_API_VERSION,\n"
    s += "    _guest_bind_host,\n"
    s += "    _guest_step_host,\n"
    s += "    _guest_unload_host,\n"
    s += ")\n\n"
    s += '@export("flint_plugin_api_version")\n'
    s += 'def flint_plugin_api_version() abi("C") -> UInt32:\n'
    s += "    return _GUEST_PLUGIN_API_VERSION\n\n"
    s += '@export("flint_plugin_on_load")\n'
    s += 'def flint_plugin_on_load(api_ptr: Int, _world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:\n'
    s += "    if not _guest_bind_host(api_ptr, res_ptr, is_reload):\n"
    s += "        return Int32(-2)\n"
    s += '    var _s = Stage3D("Failing", width=240, height=135, headless=True)\n'
    s += '    _s.state_set("wheel.angle", 999)\n'
    s += '    _ = _s.set_orthographic(4)\n'
    s += "    return Int32(-7)\n\n"
    s += '@export("flint_plugin_on_step")\n'
    s += 'def flint_plugin_on_step(api_ptr: Int, _world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:\n'
    s += "    return _guest_step_host(api_ptr, res_ptr, dt)\n\n"
    s += '@export("flint_plugin_on_unload")\n'
    s += 'def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:\n'
    s += "    _guest_unload_host()\n"
    return s^


def _png_diff_fraction(path_a: String, path_b: String) raises -> Float64:
    var a = decode_png(read_bytes(path_a))
    var b = decode_png(read_bytes(path_b))
    assert_equal(a.width, b.width)
    assert_equal(a.height, b.height)
    var diff = 0
    var n = len(a.pixels)
    for i in range(n):
        var pa = a.pixels[i]
        var pb = b.pixels[i]
        var dr = abs(Int((pa >> 16) & 0xFF) - Int((pb >> 16) & 0xFF))
        var dg = abs(Int((pa >> 8) & 0xFF) - Int((pb >> 8) & 0xFF))
        var db = abs(Int(pa & 0xFF) - Int(pb & 0xFF))
        if dr + dg + db > 12:
            diff += 1
    return Float64(diff) / Float64(max(1, n))


def test_hot_reload_host_lifecycle_and_state_preservation() raises:
    var info = _resolve_mojo_and_env()
    var mojo_bin = info[0]
    var mojo_prefix = info[1]
    assert_true(mojo_bin.byte_length() > 0, "mojo compiler binary not found")

    var pid = String(Int(external_call["getpid", Int32]()))
    var tmp_dir = "/tmp/flint-v5-sketch-hr-" + pid
    assert_true(make_dirs(tmp_dir))

    var v1_mojo = tmp_dir + "/v1.mojo"
    var v2_mojo = tmp_dir + "/v2.mojo"
    var fail_mojo = tmp_dir + "/fail.mojo"
    var v1_so = tmp_dir + "/v1.so"
    var v2_so = tmp_dir + "/v2.so"
    var fail_so = tmp_dir + "/fail.so"
    var shot1 = tmp_dir + "/v1.png"
    var shot2 = tmp_dir + "/v2.png"
    var cfg_path = tmp_dir + "/tweaks.cfg"

    assert_true(_write_text(cfg_path, "exposure = 1.85\n"))
    assert_true(_write_text(v1_mojo, _v1_source(cfg_path)))
    assert_true(_write_text(v2_mojo, _v2_source(100, with_water=False)))
    assert_true(_write_text(fail_mojo, _fail_source()))

    var t1 = _compile_guest_so(mojo_bin, mojo_prefix, v1_mojo, v1_so)
    var t2 = _compile_guest_so(mojo_bin, mojo_prefix, v2_mojo, v2_so)
    var tf = _compile_guest_so(mojo_bin, mojo_prefix, fail_mojo, fail_so)
    assert_true(t1 > 0.0 and t1 < 10.0, "v1 guest compile failed or too slow: " + String(t1))
    assert_true(t2 > 0.0 and t2 < 10.0, "v2 guest compile failed or too slow: " + String(t2))
    assert_true(tf > 0.0 and tf < 10.0, "fail guest compile failed: " + String(tf))
    print("  [INFO] Guest .so -O0 compile times: v1=" + String(t1) + "s, v2=" + String(t2) + "s")

    var tier = RENDER_TIER_2_AAA_VISBUFFER_RT
    if env_flag("FLINT_FORCE_TIER0"):
        tier = RENDER_TIER_0_HEADLESS_SIMD

    var host = SketchHostContext(
        title="V5 Sketch HR Test",
        width=240,
        height=135,
        mood="golden_hour",
        headless=True,
        tier=tier,
        stage_prefix=tmp_dir + "/hr-stage",
    )
    var tw_opt = host.stage.app.resources.get_ptr_mut[TweakPanel]()
    assert_true(Bool(tw_opt))
    tw_opt.value()[unsafe_offset=0].path = cfg_path

    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(host.stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 requires Vulkan")

    var pid0 = Int(external_call["getpid", Int32]())

    # 1. Load v1 (`def main()`)
    assert_true(host.load_or_reload(v1_so), host.hot_reload.last_error)
    assert_equal(host.hot_reload.reload_generation, 1)
    assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
    assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
    assert_equal(host.stage.tweak_get_int("step_ticks"), 2)
    var wheel_v1 = host.stage.find("wheel")
    assert_true(wheel_v1 >= 0)
    assert_equal(host.stage.state_get("wheel.angle"), Float32(2))
    assert_true(abs(host.stage.rotation(wheel_v1).y - 2) < 0.02)
    assert_true(abs(host.stage.tweak_get("exposure") - Float32(1.85)) <= Float32(0.02))
    assert_true(abs(host.stage.tweak_get("mat.roughness") - Float32(0.75)) <= Float32(0.02))
    assert_true(abs(host.stage.camera_eye().x - Float32(4.1)) <= Float32(0.05))
    assert_true(host.capture_shot(shot1, step_guest=False))

    var ren_opt = host.stage.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(ren_opt))
    assert_true(ren_opt.value()[unsafe_offset=0].water_enabled)

    # 2. Failing reload rolls back cleanly and keeps v1 ticking
    assert_false(host.load_or_reload(fail_so))
    assert_equal(host.hot_reload.rollback_count, 1)
    assert_equal(host.stage.camera_view().ortho_height, Float32(0))
    assert_true(host.hot_reload.is_loaded())
    assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
    assert_true(host.stage.tweak_get_int("step_ticks") >= 3)
    assert_equal(host.stage.state_get("wheel.angle"), Float32(3))
    var restored_wheel = host.stage.find("wheel")
    assert_true(abs(host.stage.rotation(restored_wheel).y - 3) < 0.02)

    # 3. Reload v2 (`def sketch_build(mut stage: Stage3D)`)
    assert_true(host.load_or_reload(v2_so), host.hot_reload.last_error)
    assert_equal(host.hot_reload.reload_generation, 2)
    assert_equal(Int(external_call["getpid", Int32]()), pid0)
    assert_equal(host.stage.active_mood(), "neon_rain")

    # Camera pose & TweakPanel overrides preserved; non-overridden tweak updates to v2 default
    var eye2 = host.stage.camera_eye()
    assert_true(abs(eye2.x - Float32(4.1)) <= Float32(0.05))
    assert_true(abs(eye2.y - Float32(2.7)) <= Float32(0.05))
    assert_true(abs(eye2.z - Float32(5.1)) <= Float32(0.05))
    assert_true(abs(host.stage.tweak_get("exposure") - Float32(1.85)) <= Float32(0.02))
    assert_true(abs(host.stage.tweak_get("mat.roughness") - Float32(0.75)) <= Float32(0.02))
    assert_true(abs(host.stage.tweak_get("plain.val") - Float32(3.5)) <= Float32(0.02))

    # Scene resources (water, particles, handles) were reset cleanly before v2 built
    assert_false(ren_opt.value()[unsafe_offset=0].water_enabled)
    var st_opt = host.stage.app.resources.get_ptr[StageStateResource]()
    assert_true(Bool(st_opt))
    assert_equal(len(st_opt.value()[unsafe_offset=0].handles), 2)
    assert_equal(len(st_opt.value()[unsafe_offset=0].particles), 0)
    var rw_opt = host.stage.app.resources.get_ptr[RenderWorld]()
    assert_true(Bool(rw_opt))
    assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
    assert_equal(len(rw_opt.value()[unsafe_offset=0].cluster_lights), 0)
    var wheel_v2 = host.stage.find("wheel")
    assert_true(wheel_v2 >= 0 and wheel_v2 != restored_wheel)
    assert_true(host.stage.entity_of(restored_wheel).is_null())
    assert_equal(host.stage.state_get("wheel.angle"), Float32(13))
    assert_true(abs(host.stage.rotation(wheel_v2).y - 13) < 0.02)

    assert_true(host.capture_shot(shot2, step_guest=False))
    var diff = _png_diff_fraction(shot1, shot2)
    assert_true(diff > 0.02, "v1 vs v2 PNGs should differ visibly, got diff=" + String(diff))

    # 4. Stress repeated reloads with procedural textures to verify bindless < 255 slot reuse
    for r in range(6):
        var vr_mojo = tmp_dir + "/vr_" + String(r) + ".mojo"
        var vr_so = tmp_dir + "/vr_" + String(r) + ".so"
        assert_true(_write_text(vr_mojo, _v2_source(500 + r * 20, with_water=False)))
        assert_true(_compile_guest_so(mojo_bin, mojo_prefix, vr_mojo, vr_so) > 0.0)
        assert_true(host.load_or_reload(vr_so), host.hot_reload.last_error)
        assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
        if ren_opt.value()[unsafe_offset=0].uses_vulkan():
            assert_true(len(ren_opt.value()[unsafe_offset=0].gpu_slot[0].bindless_images) <= 255)

    host.shutdown()

    var rm_cmd = "rm -rf '" + tmp_dir + "'"
    _ = external_call["system", Int32](rm_cmd.as_c_string_span())


def _release_v1_source() -> String:
    var s = String("from flint.core.math import Vec3\n")
    s += "from flint.procedural.shapes import box, grid, sphere\n"
    s += "from flint.procedural.textures import TexCanvas, mat_clay, mat_pbr\n"
    s += "from flint.sketch.guest import Stage3D, scatter\n\n"
    s += "def _flint_user_sketch_main():\n"
    s += '    var stage = Stage3D("RelO3V1", width=240, height=135, mood="golden_hour", headless=True)\n'
    s += "    var c = TexCanvas(32, 32)\n"
    s += "    c.brick(4, 4)\n"
    s += "    var tex_slot = c.upload(stage)\n"
    s += "    var custom_mat = mat_pbr(Vec3(0.85, 0.35, 0.20), Float32(0.45), Float32(0.1), albedo_tex=tex_slot)\n"
    s += "    var mat_id = stage.register_material(custom_mat)\n"
    s += "    _ = mat_id\n"
    s += "    var ground = grid(Float32(10.0), Float32(10.0), 8, 8, True)\n"
    s += "    _ = stage.add(ground, mat_clay(Vec3(0.32, 0.36, 0.30)), pos=Vec3(0.0, -0.5, 0.0))\n"
    s += "    _ = stage.add(sphere(Float32(0.9), 20, True), custom_mat, pos=Vec3(0.0, 0.6, 0.0))\n"
    s += "    var hs = scatter(stage, box(Float32(0.35), Float32(0.35), Float32(0.35), Float32(0.02), False), mat_pbr(Vec3(0.25, 0.72, 0.45), Float32(0.5)), ground, count=6, min_dist=Float32(0.9), seed=11)\n"
    s += "    _ = len(hs)\n"
    s += "    stage.set_camera(Vec3(3.8, 2.5, 4.6), Vec3(0.0, 0.3, 0.0), Float32(55.0))\n"
    s += "    stage.run()\n"
    return s + _guest_footer_main(False)


def _release_v2_source() -> String:
    var s = String("from flint.core.math import Vec3\n")
    s += "from flint.procedural.shapes import grid, torus_knot\n"
    s += "from flint.procedural.textures import TexCanvas, mat_clay, mat_pbr, mat_toon\n"
    s += "from flint.sketch.guest import Stage3D, scatter\n\n"
    s += "def sketch_build(mut stage: Stage3D):\n"
    s += '    stage.mood("neon_rain")\n'
    s += "    var c = TexCanvas(32, 32)\n"
    s += "    c.checker(8)\n"
    s += "    var m = mat_pbr(Vec3(0.18, 0.75, 0.92), Float32(0.25), Float32(0.4), albedo_tex=c.upload(stage))\n"
    s += "    _ = stage.register_material(m)\n"
    s += "    var ground = grid(Float32(10.0), Float32(10.0), 8, 8, True)\n"
    s += "    _ = stage.add(ground, mat_clay(Vec3(0.20, 0.22, 0.28)), pos=Vec3(0.0, -0.5, 0.0))\n"
    s += "    _ = stage.add(torus_knot(2, 3, Float32(0.8), Float32(0.22), 48, 8, True), mat_toon(Vec3(0.95, 0.35, 0.65)), pos=Vec3(0.0, 0.7, 0.0))\n"
    s += "    var hs = scatter(stage, torus_knot(2, 3, Float32(0.2), Float32(0.06), 24, 6, True), m, ground, count=5, min_dist=Float32(1.0), seed=23)\n"
    s += "    _ = len(hs)\n"
    return s + _guest_footer_sketch_build()


def test_hot_reload_release_o3_guest_and_scatter() raises:
    var info = _resolve_mojo_and_env()
    var mojo_bin = info[0]
    var mojo_prefix = info[1]
    assert_true(mojo_bin.byte_length() > 0, "mojo compiler binary not found")

    var pid = String(Int(external_call["getpid", Int32]()))
    var tmp_dir = "/tmp/flint-v5-sketch-hr-rel-" + pid
    assert_true(make_dirs(tmp_dir))

    var r1_mojo = tmp_dir + "/rel1.mojo"
    var r2_mojo = tmp_dir + "/rel2.mojo"
    var r1_so = tmp_dir + "/rel1.so"
    var r2_so = tmp_dir + "/rel2.so"
    var shot1 = tmp_dir + "/rel1.png"
    var shot2 = tmp_dir + "/rel2.png"

    assert_true(_write_text(r1_mojo, _release_v1_source()))
    assert_true(_write_text(r2_mojo, _release_v2_source()))

    var t1 = _compile_guest_so(mojo_bin, mojo_prefix, r1_mojo, r1_so, "-O3")
    var t2 = _compile_guest_so(mojo_bin, mojo_prefix, r2_mojo, r2_so, "-O3")
    assert_true(t1 > 0.0, "release -O3 v1 guest compile failed")
    assert_true(t2 > 0.0, "release -O3 v2 guest compile failed")
    print("  [INFO] Guest .so -O3 compile times: v1=" + String(t1) + "s, v2=" + String(t2) + "s")

    var tier = RENDER_TIER_2_AAA_VISBUFFER_RT
    if env_flag("FLINT_FORCE_TIER0"):
        tier = RENDER_TIER_0_HEADLESS_SIMD

    var host = SketchHostContext(
        title="V5 Sketch O3 Test",
        width=240,
        height=135,
        mood="golden_hour",
        headless=True,
        tier=tier,
        stage_prefix=tmp_dir + "/hr-rel-stage",
    )

    assert_true(host.load_or_reload(r1_so), host.hot_reload.last_error)
    var st_opt = host.stage.app.resources.get_ptr[StageStateResource]()
    assert_true(Bool(st_opt))
    assert_true(len(st_opt.value()[unsafe_offset=0].handles) >= 3, "add + scatter handles expected at -O3 v1")
    assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
    assert_true(host.capture_shot(shot1, step_guest=False))

    assert_true(host.load_or_reload(r2_so), host.hot_reload.last_error)
    assert_equal(host.stage.active_mood(), "neon_rain")
    assert_true(len(st_opt.value()[unsafe_offset=0].handles) >= 3, "add + scatter handles expected at -O3 v2")
    assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
    assert_true(host.capture_shot(shot2, step_guest=False))

    var diff = _png_diff_fraction(shot1, shot2)
    assert_true(diff > 0.02, "release -O3 v1 vs v2 PNGs should differ visibly, got diff=" + String(diff))

    host.shutdown()

    var rm_cmd = "rm -rf '" + tmp_dir + "'"
    _ = external_call["system", Int32](rm_cmd.as_c_string_span())


def _parity_guest_source() -> String:
    var s = String("from flint.core.math import Vec3\n")
    s += "from flint.procedural.shapes import box, grid\n"
    s += "from flint.procedural.textures import mat_clay, mat_pbr\n"
    s += "from flint.sketch.guest import Stage3D, scatter\n\n"
    s += "def _on_frame(mut stage: Stage3D, _dt: Float32):\n"
    s += '    var c = stage.state_get_i64("parity.ticks", Int64(0)) + Int64(1)\n'
    s += '    stage.state_set_i64("parity.ticks", c)\n'
    s += '    var p = stage.state_get_vec3("parity.pos", Vec3(0.0, 0.0, 0.0))\n'
    s += '    stage.state_set_vec3("parity.pos", Vec3(p.x + Float32(1.0), p.y, p.z))\n\n'
    s += "def _flint_user_sketch_main():\n"
    s += '    var stage = Stage3D("ParityGuest", width=160, height=90, mood="golden_hour", headless=True)\n'
    s += '    _ = stage.tweak_number("alpha", Float32(1.0), Float32(0.0), Float32(10.0), Float32(0.5))\n'
    s += '    _ = stage.tweak_color("tint", Vec3(0.2, 0.4, 0.6))\n'
    s += '    _ = stage.tweak_vec3("offset", Vec3(1.0, 2.0, 3.0), Float32(-10.0), Float32(10.0), Float32(0.5))\n'
    s += '    var ch0 = 1 if stage.tweak_changed("alpha") else 0\n'
    s += '    _ = stage.tweak_set("alpha", Float32(3.5))\n'
    s += '    var ch1 = 1 if stage.tweak_changed("alpha") else 0\n'
    s += '    var ch2 = 1 if stage.tweak_changed("alpha") else 0\n'
    s += '    stage.state_set_i64("parity.ch_flags", Int64(ch0 * 100 + ch1 * 10 + ch2))\n'
    s += '    _ = stage.tweak_set_color("tint", Vec3(0.8, 0.3, 0.1))\n'
    s += '    var cch = 1 if stage.tweak_changed("tint") else 0\n'
    s += '    stage.state_set_i64("parity.color_changed", Int64(cch))\n'
    s += '    _ = stage.tweak_set_vec3("offset", Vec3(-2.0, 4.0, -6.0))\n'
    s += '    var vch = 1 if stage.tweak_changed("offset") else 0\n'
    s += '    stage.state_set_i64("parity.vec3_changed", Int64(vch))\n'
    s += "    var blob = List[UInt8]()\n"
    s += "    blob.append(UInt8(0xCA))\n"
    s += "    blob.append(UInt8(0xFE))\n"
    s += "    blob.append(UInt8(0xBA))\n"
    s += "    blob.append(UInt8(0xBE))\n"
    s += "    stage.set_state_bytes(blob)\n"
    s += "    var rb = stage.get_state_bytes()\n"
    s += '    stage.state_set_i64("parity.blob_check", Int64(len(rb) * 256 + Int(rb[0])) if len(rb) > 0 else Int64(0))\n'
    s += '    stage.state_set_i64("parity.big_i64", Int64(0x1122334455667788))\n'
    s += "    var ground = grid(Float32(40.0), Float32(40.0), 4, 4, True)\n"
    s += "    var hs = scatter(stage, box(Float32(0.1), Float32(0.1), Float32(0.1)), mat_pbr(Vec3(0.6, 0.7, 0.8), Float32(0.5)), ground, count=16500, min_dist=Float32(0.0), seed=7)\n"
    s += '    stage.state_set_i64("parity.scatter_len", Int64(len(hs)))\n'
    s += '    stage.state_set_i64("parity.scatter_last_valid", Int64(1) if (len(hs) == 16500 and hs[16499] >= 0) else Int64(0))\n'
    s += "    stage.on_frame(_on_frame)\n"
    s += "    _ = stage.step(Float32(1.0 / 60.0))\n"
    s += "    stage.run(max_frames=3)\n"
    return s + _guest_footer_main(False)


def test_abi_layout_hash_and_guest_native_parity() raises:
    var info = _resolve_mojo_and_env()
    var mojo_bin = info[0]
    var mojo_prefix = info[1]
    assert_true(mojo_bin.byte_length() > 0, "mojo compiler binary not found")

    var pid = String(Int(external_call["getpid", Int32]()))
    var tmp_dir = "/tmp/flint-v5-sketch-hr-parity-" + pid
    assert_true(make_dirs(tmp_dir))

    var parity_mojo = tmp_dir + "/parity.mojo"
    var parity_so = tmp_dir + "/parity.so"
    assert_true(_write_text(parity_mojo, _parity_guest_source()))
    var tp = _compile_guest_so(mojo_bin, mojo_prefix, parity_mojo, parity_so, "-O0")
    assert_true(tp > 0.0 and tp < 10.0, "parity guest compile failed or too slow: " + String(tp))
    print("  [INFO] Parity guest .so -O0 compile time: " + String(tp) + "s")

    var host = SketchHostContext(
        title="V5 Parity & ABI Test",
        width=160,
        height=90,
        mood="golden_hour",
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
        stage_prefix=tmp_dir + "/hr-parity-stage",
    )

    # 1. Tampered abi_layout_hash must be rejected cleanly by guest handshake
    var expected_hash = compute_sketch_abi_layout_hash()
    assert_true(expected_hash != UInt64(0))
    var br_opt = host.stage.app.resources.get_ptr_mut[SketchHostBridgeResource]()
    assert_true(Bool(br_opt))
    assert_equal(br_opt.value()[unsafe_offset=0].bridge.abi_layout_hash, expected_hash)
    br_opt.value()[unsafe_offset=0].bridge.abi_layout_hash = expected_hash ^ UInt64(0xFF)
    assert_false(br_opt.value()[unsafe_offset=0].bridge.is_valid())
    assert_false(host.load_or_reload(parity_so), "guest must reject tampered abi_layout_hash")
    br_opt.value()[unsafe_offset=0].bridge.abi_layout_hash = expected_hash

    # 2. Valid ABI hash loads cleanly and exercises full guest/native parity
    assert_true(host.load_or_reload(parity_so), host.hot_reload.last_error)

    # 1 explicit step() + 3 frames from run(max_frames=3) = 4 ticks
    assert_equal(host.stage.state_get_i64("parity.ticks"), Int64(4))
    assert_true(abs(host.stage.state_get_vec3("parity.pos").x - Float32(4.0)) < Float32(1e-4))
    assert_equal(host.stage.state_get_i64("parity.big_i64"), Int64(0x1122334455667788))
    assert_equal(host.stage.state_get_i64("parity.blob_check"), Int64(4 * 256 + 0xCA))
    var got_blob = host.stage.get_state_bytes()
    assert_equal(len(got_blob), 4)
    assert_equal(Int(got_blob[3]), 0xBE)

    # Tweak changed/color/vec3 parity
    assert_equal(host.stage.state_get_i64("parity.ch_flags"), Int64(10))  # ch0=0, ch1=1, ch2=0
    assert_equal(host.stage.state_get_i64("parity.color_changed"), Int64(1))
    assert_equal(host.stage.state_get_i64("parity.vec3_changed"), Int64(1))
    var c = host.stage.tweak_get_color("tint")
    assert_true(abs(c.x - Float32(0.8)) < Float32(0.02))
    assert_true(abs(c.y - Float32(0.3)) < Float32(0.02))
    assert_true(abs(c.z - Float32(0.1)) < Float32(0.02))
    var v = host.stage.tweak_get_vec3("offset")
    assert_true(abs(v.x - Float32(-2.0)) < Float32(0.05))
    assert_true(abs(v.y - Float32(4.0)) < Float32(0.05))
    assert_true(abs(v.z - Float32(-6.0)) < Float32(0.05))

    # Chunked scatter > 16,384 instances without truncation
    assert_equal(host.stage.state_get_i64("parity.scatter_len"), Int64(16500))
    assert_equal(host.stage.state_get_i64("parity.scatter_last_valid"), Int64(1))

    host.shutdown()
    var rm_cmd = "rm -rf '" + tmp_dir + "'"
    _ = external_call["system", Int32](rm_cmd.as_c_string_span())


def main() raises:
    print("[Flint v5] Sketch Hot-Reload Suite")
    test_hot_reload_host_lifecycle_and_state_preservation()
    print("  [PASS] (1) Guest .so build, HotReloadHost generation bump, camera/TweakPanel preservation, resource reset, rollback & PNG diff")
    test_hot_reload_release_o3_guest_and_scatter()
    print("  [PASS] (2) Release -O3 guest .so add/scatter/register_material load, reload & PNG diff")
    test_abi_layout_hash_and_guest_native_parity()
    print("  [PASS] (3) Hashed C-ABI layout rejection & guest/native parity (step, run(max_frames), >16384 scatter, tweaks & typed state)")
