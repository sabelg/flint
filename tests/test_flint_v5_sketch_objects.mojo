"""Creative object identity, frame state and mesh picking through both sketch front ends."""
from std.ffi import external_call
from std.math import abs
from flint.assets.image import decode_png
from flint.platform.os import env_flag, read_bytes, remove_file
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, RENDER_TIER_2_AAA_VISBUFFER_RT
from std.testing import assert_equal, assert_false, assert_true
from flint.app import FrameTime, Resources, STAGE_FIRST
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.ecs.world import World, ParallelCommands
from flint.input.plugin import InputStateResource
from flint.procedural.shapes import box
from flint.procedural.textures import mat_clay
from flint.sketch import Stage3D, StageMaterial
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostContext, SketchHostBridgeResource


def pump_test_input(
    _world: Pointer[World, MutAnyOrigin],
    resources: Pointer[Resources, MutAnyOrigin],
    _pool: Pointer[JobPool, MutAnyOrigin],
    _commands: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Emulate the window plugin's event pump, inside the engine frame."""
    if resources[].get_ptr[FrameTime]().value()[].frame_index == 1:
        ref input = resources[].get_ptr_mut[InputStateResource]().value()[].input
        input.move_mouse(80, 50)
        input.set_mouse(0, True)
        input.set_mouse(0, False)
        input.set_key(65, True)


def animate(mut stage: Stage3D, dt: Float32):
    if stage.key_pressed(65) and stage.pointer_clicked():
        stage.state_set("clicks", stage.state_get("clicks") + 1)
    stage.set_rot(stage.find("wheel"), Vec3(0, stage.time_sec, 0))
    stage.state_set("elapsed", stage.state_get("elapsed") + dt)


def check_rendered_pixel_pick(tier: UInt32) raises:
    var stage = Stage3D("Pixel picking", width=192, height=128, mood="void_gallery", headless=True, tier=tier)
    if tier == RENDER_TIER_2_AAA_VISBUFFER_RT and env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan())
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 50)
    stage.set_background(Vec3(0.001, 0.001, 0.004))
    _ = stage.set_bloom(0)
    var marker = stage.add(
        box(0.48, 0.48, 0.48),
        StageMaterial.emissive(Vec3(1, 0.005, 0.005), intensity=1),
        pos=Vec3(1.3, 0.65, 0),
    )
    var path = "/tmp/flint_pick_pixel_" + String(external_call["getpid", Int32]()) + ".png"
    for projection in range(2):
        if projection:
            assert_true(stage.set_orthographic(4))
        assert_true(stage.capture_shot(path))
        var img = decode_png(read_bytes(path), 1024)
        _ = remove_file(path)
        var sum_x = 0
        var sum_y = 0
        var count = 0
        for y in range(img.height):
            for x in range(img.width):
                var pixel = img.pixels[y * img.width + x]
                var r = Int((pixel >> 16) & 255)
                var g = Int((pixel >> 8) & 255)
                var b = Int(pixel & 255)
                if r > 45 and r > g + 30 and r > b + 30:
                    sum_x += x
                    sum_y += y
                    count += 1
        assert_true(count > 10, "off-center marker must be visible")
        var x = Float32(sum_x) / Float32(count) + Float32(0.5)
        var y = Float32(sum_y) / Float32(count) + Float32(0.5)
        assert_true(abs(x - 96) > 12 and abs(y - 64) > 6, "marker must be off both viewport axes")
        assert_equal(stage.pick(x, y).handle, marker, "hit the marker at its actual rendered pixels")
        assert_false(stage.pick(192 - x, y).hit())
    stage.app.shutdown()


def main() raises:
    var stage = Stage3D("Object interaction", width=160, height=100, headless=True, tier=0)
    var oldest = stage.group("first")
    var second = stage.group("shared")
    var third = stage.group("shared")
    assert_true(stage.set_name(oldest, "shared"))
    assert_equal(stage.find("shared"), oldest)
    assert_true(stage.set_name(oldest, ""))
    assert_equal(stage.find("first"), -1)
    assert_equal(stage.find(""), -1)
    assert_equal(stage.find("shared"), second)
    assert_true(stage.app.world.despawn(stage.entity_of(second)))
    assert_equal(stage.find("shared"), third)
    assert_true(stage.remove(third))
    assert_equal(stage.find("shared"), -1)
    var car = stage.group("car", pos=Vec3(1, 0, 0))
    var wheel = stage.add(box(1, 1, 1), mat_clay(Vec3(1, 0, 0)), parent=car, pos=Vec3(-1, 0, 0), name="wheel")
    var far = stage.add(box(1, 1, 1), mat_clay(Vec3(0, 1, 0)), pos=Vec3(0, 0, -2), name="wall")
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 50)
    assert_equal(stage.name_of(car), "car")
    assert_equal(stage.find("wheel"), wheel)
    assert_equal(stage.parent_of(wheel), car)
    assert_equal(stage.children(car)[0], wheel)
    assert_equal(stage.position(wheel).x, Float32(-1))
    assert_true(abs(stage.world_position(wheel).x) < 0.001)
    var hit = stage.pick(80, 50)
    assert_equal(hit.handle, wheel)
    assert_true(hit.hit() and hit.distance > 4 and hit.distance < 5)
    assert_true(abs(hit.point.z - Float32(0.5)) < 0.002)
    assert_false(stage.pick(-1, 50).hit())
    assert_true(stage.set_orthographic(4))
    var marker = stage.add(box(0.4, 0.4, 0.4), mat_clay(Vec3(0, 0, 1)), pos=Vec3(2, 0, -2))
    assert_equal(stage.pick(130, 50).handle, marker)
    assert_false(stage.pick(130, 10).hit())
    stage.set_perspective(50)
    assert_false(stage.reparent(car, wheel))
    assert_true(stage.set_visible(car, False))
    assert_false(stage.visible(wheel))
    assert_equal(stage.pick(80, 50).handle, far)
    assert_true(stage.reparent(wheel))
    assert_true(stage.visible(wheel))
    assert_true(stage.reparent(wheel, car))
    assert_true(stage.set_visible(car, True))
    stage.set_rot(wheel, Vec3(15, -35, 42))
    var rot = stage.rotation(wheel)
    assert_true(abs(rot.x - 15) < 0.05 and abs(rot.y + 35) < 0.05 and abs(rot.z - 42) < 0.05)
    stage.on_frame(animate)
    _ = stage.app.add_system(STAGE_FIRST, "sketch.input.test", pump_test_input, exclusive=True)
    assert_true(stage.step(0.02))
    assert_equal(stage.state_get("clicks"), Float32(1))
    ref input = stage.app.resources.get_ptr_mut[InputStateResource]().value()[].input
    input.set_mouse(0, True)
    input.move_mouse(100, 50)
    input.move_mouse(80, 50)
    input.set_mouse(0, False)
    assert_false(input.mouse_clicked(0))
    assert_true(stage.step(0.03))
    assert_true(abs(stage.state_get("elapsed") - 0.05) < 0.0001)
    assert_true(stage.remove(car))
    assert_equal(stage.find("wheel"), -1)
    assert_false(stage.visible(wheel))
    assert_equal(stage.pick(80, 50).handle, far)
    stage.app.shutdown()
    var host = SketchHostContext(width=160, height=100, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var root = guest.group("truck")
    var tire = guest.add(box(1, 1, 1), mat_clay(Vec3(1, 0, 0)), parent=root, name="tire")
    assert_true(guest.find("tire") == tire and guest.name_of(tire) == "tire")
    assert_true(guest.parent_of(tire) == root and guest.children(root)[0] == tire)
    guest.set_camera(Vec3(0, 0, 5), Vec3(), 50)
    assert_equal(guest.pick(80, 50).handle, tire)
    guest.state_set("speed", 3)
    host._reset_scene_and_renderer()
    var new_tire = guest.group("tire")
    assert_true(tire != new_tire and guest.find("tire") == new_tire)
    assert_false(guest.remove(tire))
    assert_equal(guest.state_get("speed"), Float32(3))
    host.shutdown()
    check_rendered_pixel_pick(RENDER_TIER_0_HEADLESS_SIMD)
    check_rendered_pixel_pick(RENDER_TIER_2_AAA_VISBUFFER_RT)
    print("[PASS] sketch objects, input edges, frame state and nearest mesh picking")
