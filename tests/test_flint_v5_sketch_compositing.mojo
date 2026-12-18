"""GPU readback checks for live shader parameters, camera textures and ordered HDR effects."""
from std.ffi import external_call
from std.testing import assert_equal, assert_true
from flint.core.math import Vec3
from flint.platform.os import env_flag, remove_file
from flint.procedural.shapes import box
from flint.render.render_world import ScalableRenderer
from flint.render.shader_dsl import GpuVec3, ShaderDsl
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import ImageEffectInputs, Stage3D, StageCamera, StageMaterial, mat_emissive, mat_pbr


def colored(mut d: ShaderDsl, p: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(base_color=d.vec3_const(0, 0, 0), emissive=p.color * p.values.x())


def screen(mut d: ShaderDsl, p: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(base_color=d.vec3_const(0, 0, 0), emissive=p.sample_texture(p.uv, d.f32(0)))


def pure_red(mut d: ShaderDsl, _p: ImageEffectInputs) -> GpuVec3:
    return d.vec3_const(0.9, 0.01, 0.01)


def rotate_channels(mut d: ShaderDsl, p: ImageEffectInputs) -> GpuVec3:
    return d.vec3(p.color.y(), p.color.z(), p.color.x())


def memory(mut d: ShaderDsl, p: ImageEffectInputs) -> GpuVec3:
    return d.vec3(p.previous.x() + p.dt, d.f32(0), d.f32(0))


def sample(mut stage: Stage3D, path: String, x: Int, dt: Float32 = 0.016) raises -> Vec3:
    assert_true(stage._capture_at(path, dt, -1))
    var pixels = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[].readback_pixels()
    var sum = Vec3()
    for y in range(stage.height()//2-3, stage.height()//2+4):
        for col in range(x-3, x+4):
            var p = pixels[y*stage.width()+col]
            sum = sum + Vec3(Float32((p >> 16) & 255), Float32((p >> 8) & 255), Float32(p & 255))
    return sum * Float32(1.0/49)


def check_secondary_view(mut stage: Stage3D, path: String) raises:
    var feed_cam = StageCamera(Vec3(8,0,-4), Vec3(8,0,0), 35)
    assert_equal(stage.camera_texture(feed_cam, 0, 56), -1)
    var feed = stage.camera_texture(feed_cam, 80, 56)
    assert_true(feed >= 0)
    if stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0].force_raster_camera_feeds:
        assert_true(stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0].pipe_camera_raster != 0)
    _ = stage.add(box(2.5, 2, 0.1), StageMaterial.surface_shader(SurfaceShader("feed", screen), texture=feed))
    _ = stage.add(box(1.8,1.8,0.2), mat_emissive(Vec3(1,0.005,0.005), intensity=2), pos=Vec3(8,0,0))
    var green_source = mat_emissive(Vec3(0.005,1,0.005), intensity=2)
    ref renderer = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
    if renderer.gpu_slot[0].pipe_camera_raster != 0:
        var green_texel: List[UInt8] = [0, 255, 0, 255]
        var slot = renderer.upload_rgba8_texture(green_texel, 1, 1)
        assert_true(slot >= 0)
        green_source = mat_pbr(Vec3(1,1,1), albedo_tex=slot)
    _ = stage.add(box(1.8,1.8,0.2), green_source, pos=Vec3(12,0,0))
    # Drawn last, the distant blue box must lose the depth test to the foreground red box.
    _ = stage.add(box(1.8,1.8,0.2), mat_emissive(Vec3(0,0,1), intensity=2), pos=Vec3(8,0,1))
    var red = sample(stage, path, 80)
    assert_true(stage.update_camera_texture(feed, StageCamera(Vec3(12,0,-4), Vec3(12,0,0), 35, ortho_height=3), 111, 73))
    var green = sample(stage, path, 80)
    print("secondary camera before/after", renderer.gpu_slot[0].vk.device_name, "ray queries", renderer.gpu_slot[0].vk.has_ray_query, red.x, red.y, red.z, green.x, green.y, green.z)
    assert_true(red.x > red.y + 35 and red.x > red.z + 35 and green.y > green.x + 35)
    assert_equal(stage.camera_eye().x, Float32(0))
    assert_true(not stage.update_camera_texture(feed, feed_cam, -1, 32))


def main() raises:
    var stage = Stage3D("Image controls", width=160, height=120, headless=True)
    if not stage.uses_vulkan():
        print("Tier 0: no Vulkan stage with dynamic rendering and descriptor indexing")
        assert_true(not env_flag("FLINT_REQUIRE_GPU"), "GPU capture requires Vulkan")
        assert_equal(stage.camera_texture(StageCamera(Vec3(0,0,-3), Vec3()), 64,64), -1)
        assert_true(stage.add_image_effect(pure_red))
        var r_ptr = stage.app.resources.get_ptr[ScalableRenderer]()
        assert_true(Bool(r_ptr))
        assert_equal(len(r_ptr.value()[unsafe_offset=0].cpu_image_effects), 1)
        assert_equal(r_ptr.value()[unsafe_offset=0].cpu_image_effects[0].name, "effect")
        stage.app.shutdown()
        return
    var path = "/tmp/flint-sketch-effects-" + String(external_call["getpid", Int32]()) + ".png"
    stage.set_background(Vec3())
    _ = stage.set_bloom(0)
    stage.set_camera(Vec3(0, 0, -4), Vec3(), 45)
    var a = StageMaterial.surface_shader(SurfaceShader("paired", colored), color=Vec3(1,0,0), values=Vec3(1,0,0))
    var b = StageMaterial.surface_shader(SurfaceShader("paired", colored), color=Vec3(0,1,0), values=Vec3(1,0,0))
    var a_id = stage.register_material(a)
    var b_id = stage.register_material(b)
    assert_true(a_id >= 0 and b_id >= 0 and a_id != b_id)
    assert_equal(a.shader_id, b.shader_id)
    var left = stage.add(box(0.9, 0.9, 0.2), a, pos=Vec3(-1,0,0))
    var right = stage.add(box(0.9, 0.9, 0.2), b, pos=Vec3(1,0,0))
    var red = sample(stage, path, 44)
    var green = sample(stage, path, 116)
    print("shared shader before", red.x, red.y, red.z, green.x, green.y, green.z)
    assert_true(red.x > red.z + 40 and green.y > green.z + 40)
    assert_true(stage.set_shader_parameters(a_id, Vec3(0,0,1), Vec3(2,0,0)))
    var blue = sample(stage, path, 44)
    var still_green = sample(stage, path, 116)
    assert_true(blue.z > blue.x + 40 and still_green.y > still_green.z + 40)
    assert_true(stage.set_shader_parameters(a_id, Vec3(0,0,1), Vec3(0,0,0)))
    var dim = sample(stage, path, 44)
    assert_true(blue.z > dim.z + 40)
    assert_true(not stage.set_shader_parameters(-1, Vec3(), Vec3()))
    assert_true(stage.remove(left) and stage.remove(right))
    check_secondary_view(stage, path)
    assert_true(stage.add_image_effect(pure_red) and stage.add_image_effect(rotate_channels))
    blue = sample(stage, path, 80)
    stage.clear_image_effects()
    assert_true(stage.add_image_effect(rotate_channels) and stage.add_image_effect(pure_red))
    red = sample(stage, path, 80)
    print("reversed effects", blue.z, blue.x, red.z, red.x)
    assert_true(blue.z > blue.x + 50 and red.x > red.z + 50)
    stage.clear_image_effects()
    assert_true(stage.add_image_effect(memory))
    _ = sample(stage, path, 80, 0.10)
    var two = sample(stage, path, 80, 0.10)
    ref gpu = stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0]
    var feedback = gpu.history_layout.find_offset("image_effects_history")
    assert_true(feedback >= 0 and not gpu.history_layout.has_overlaps())
    assert_equal(gpu.layout_image_effects_history, feedback)
    assert_true((feedback + 3 * stage.width() * stage.height()) * 4 <= gpu.buf_history.size)
    stage.clear_image_effects()
    assert_true(stage.add_image_effect(memory))
    var one = sample(stage, path, 80, 0.20)
    print("two displayed 0.1s steps vs one 0.2s step", two.x, one.x)
    assert_true(abs(two.x-one.x) < 8 and one.x > 25)
    var repeat_raster = stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0].pipe_camera_feed != 0
    stage.app.shutdown()
    if repeat_raster:
        var raster_stage = Stage3D("Raster camera", width=160, height=120, headless=True)
        assert_true(raster_stage.uses_vulkan())
        raster_stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[].gpu_slot[0].force_raster_camera_feeds = True
        raster_stage.set_background(Vec3())
        raster_stage.set_camera(Vec3(0, 0, -4), Vec3(), 45)
        _ = raster_stage.set_bloom(0)
        check_secondary_view(raster_stage, path)
        raster_stage.app.shutdown()
    _ = remove_file(path)
    print("[PASS] material parameters, secondary camera, ordered image effects and frame feedback")
