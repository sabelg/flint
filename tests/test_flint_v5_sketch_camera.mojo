"""Render the same object at two depths to exercise both projection paths."""
from std.ffi import external_call
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.image import decode_png
from flint.core.math import Vec3
from flint.platform.os import env_flag, read_bytes, remove_file
from flint.procedural.shapes import box
from flint.render.plugin import EnvironmentComponent, PointLightComponent, SpotLightComponent
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, RENDER_TIER_2_AAA_VISBUFFER_RT, ScalableRenderer
from flint.sketch import Stage3D, StageCamera, StageMaterial
from flint.sketch.stage import StageStateResource
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostContext, SketchHostBridgeResource


def _object_width(mut stage: Stage3D, path: String) raises -> Int:
    assert_true(stage.capture_shot(path))
    var image = decode_png(read_bytes(path), 1024)
    var left = image.width
    var right = -1
    var y = image.height // 2
    for x in range(image.width):
        var pixel = image.pixels[y * image.width + x]
        var red = Int((pixel >> 16) & 255)
        var blue = Int(pixel & 255)
        if red > 45 and red > blue + 30:
            left = min(left, x)
            right = max(right, x)
    _ = remove_file(path)
    assert_true(right > left, "expected a red mesh over the dark background")
    return right - left + 1


def _corner_pixel(mut stage: Stage3D, path: String) raises -> UInt32:
    assert_true(stage.capture_shot(path))
    var image = decode_png(read_bytes(path), 1024)
    _ = remove_file(path)
    return image.pixels[image.width * 12 + 12]


def check_camera(tier: UInt32) raises:
    var stage = Stage3D("Projection", width=192, height=128, mood="void_gallery", headless=True, tier=tier)
    if tier == RENDER_TIER_2_AAA_VISBUFFER_RT and env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan())
    stage.set_camera(Vec3(0, 0, -4), Vec3())
    assert_false(stage.set_orthographic(-1))
    assert_true(stage.set_orthographic(4))
    stage.set_camera_controls(False)
    stage.set_background(Vec3(0.001, 0.001, 0.004))
    stage.set_environment_intensity(0.2)
    stage.set_exposure(1)
    assert_true(stage.set_bloom(0))
    var lamp = stage.point_light(Vec3(0, 2, -3), Vec3(1, 1, 1))
    assert_true(stage.set_light(lamp, Vec3(0.5, 0.25, 0.1), 4))
    assert_equal(stage.app.world.get_ptr[PointLightComponent](stage.entity_of(lamp)).value()[].radiance.x, Float32(2))
    var spot = stage.spot_light(Vec3(2, 1, -1), Vec3(), Vec3(1, 1, 1))
    assert_true(stage.set_light(spot, Vec3(0, 1, 0), 1))
    assert_equal(stage.app.world.get_ptr[SpotLightComponent](stage.entity_of(spot)).value()[].radiance.y, Float32(1))
    var env = stage.app.resources.get_ptr[StageStateResource]().value()[].env_entity
    assert_equal(stage.app.world.get_ptr[EnvironmentComponent](env).value()[].ibl_intensity, Float32(0.2))
    var node = stage.add(box(1, 1, 1), StageMaterial.emissive(Vec3(1, 0.005, 0.005), intensity=1))
    assert_false(stage.set_light(node, Vec3(1, 1, 1), 1))
    var path = "/tmp/flint_sketch_camera_" + String(external_call["getpid", Int32]()) + ".png"
    var near = _object_width(stage, path)
    stage.set_pos(node, Vec3(0, 0, 4))
    var far = _object_width(stage, path)
    assert_true(abs(far - near) <= 3, "parallel projection must preserve object width")
    var saved = stage.camera_view()
    stage.use_camera(StageCamera(saved.eye, saved.target))
    assert_equal(stage.camera_view().ortho_height, Float32(0))
    var far_perspective = _object_width(stage, path)
    stage.set_pos(node, Vec3())
    var near_perspective = _object_width(stage, path)
    assert_true(near_perspective * 2 > far_perspective * 3, "perspective must shrink distant objects")
    stage.use_camera(saved)
    assert_equal(stage.camera_view().ortho_height, Float32(4))
    stage.set_background(Vec3(0.9, 0.005, 0.005))
    var red_bg = _corner_pixel(stage, path)
    assert_true(Int((red_bg >> 16) & 255) > Int(red_bg & 255) + 30)
    stage.set_background(Vec3(0.005, 0.005, 0.9))
    var blue_bg = _corner_pixel(stage, path)
    assert_true(Int(blue_bg & 255) > Int((blue_bg >> 16) & 255) + 30)
    stage.use_sky_background()
    assert_true(_corner_pixel(stage, path) != blue_bg)
    stage.app.shutdown()


def check_guest_camera() raises:
    var host = SketchHostContext(width=128, height=96, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var original = guest.camera_view()
    guest.use_camera(StageCamera(Vec3(0, 8, 0), Vec3(), ortho_height=6))
    var overhead = guest.camera_view()
    assert_true((overhead.eye - Vec3(0, 8, 0)).length() < 0.01)
    assert_equal(overhead.ortho_height, Float32(6))
    guest.set_camera_controls(False)
    guest.set_environment_intensity(0.25)
    guest.set_exposure(1.25)
    guest.set_background(Vec3(0.1, 0.2, 0.3))
    assert_true(guest.set_bloom(0.4))
    assert_equal(host.stage.app.resources.get_ptr[ScalableRenderer]().value()[].bloom_intensity, Float32(0.4))
    var lamp = guest.point_light(Vec3(0, 1, 0), Vec3(1, 1, 1))
    assert_true(guest.set_light(lamp, Vec3(0, 1, 0), 3))
    ref settings = host.stage.app.resources.get_ptr[StageStateResource]().value()[]
    assert_false(settings.camera_controls)
    assert_equal(settings.cam_exposure, Float32(1.25))
    assert_equal(host.stage.app.world.get[EnvironmentComponent](settings.env_entity).ibl_intensity, Float32(0.25))
    guest.use_sky_background()
    guest.use_camera(original)
    assert_equal(guest.camera_view().ortho_height, original.ortho_height)
    host.shutdown()


def main() raises:
    check_guest_camera()
    check_camera(RENDER_TIER_0_HEADLESS_SIMD)
    check_camera(RENDER_TIER_2_AAA_VISBUFFER_RT)
    print("[PASS] Stage camera projection, independent lighting and look controls")
