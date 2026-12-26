"""Measure framebuffer coverage and occlusion of camera-facing sketch strokes."""
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Vec3
from flint.platform.os import env_flag, remove_file
from flint.procedural.shapes import box
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D, mat_emissive
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostBridgeResource, SketchHostContext


def _capture(mut stage: Stage3D, filename: String) raises -> List[UInt32]:
    assert_true(stage.capture_shot(filename))
    return stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[].readback_pixels()


def _coverage(mut stage: Stage3D, handle: Int, filename: String) raises -> List[Int]:
    assert_true(stage.set_visible(handle, False))
    var background = _capture(stage, filename)
    assert_true(stage.set_visible(handle, True))
    var stroke = _capture(stage, filename)
    var columns = List[Int]()
    for x in range(stage.width()):
        var count = 0
        for y in range(stage.height()):
            var i = y * stage.width() + x
            if stroke[i] != background[i]:
                count += 1
        columns.append(count)
    return columns^


def _raster(width: Int, height: Int) raises:
    var stage = Stage3D("pixel strokes", width=width, height=height, headless=True, tier=0)
    var filename = "/tmp/flint-stroke-" + String(external_call["getpid", Int32]()) + ".png"
    stage.set_camera(Vec3(0, 0, 4), Vec3())
    var group = stage.group(scale=Vec3(1, 2, 1))
    var path: List[Vec3] = [Vec3(-1.5, 0, 0), Vec3(-1.25, 0, 0), Vec3(1.5, 0, 0)]
    var paint = mat_emissive(Vec3(1, 0.1, 0.01))
    var stroke = stage.stroke(path, paint, 6, 6, parent=group)
    assert_true(stroke >= 0)
    var near = _coverage(stage, stroke, filename)
    assert_true(abs(near[width//2] - 6) <= 1)
    stage.set_camera(Vec3(0, 0, 18), Vec3())
    stage.set_scale(group, Vec3(1, 0.35, 1))
    var far = _coverage(stage, stroke, filename)
    assert_true(abs(far[width//2] - 6) <= 1)
    assert_true(stage.set_orthographic(4))
    assert_true(stage.update_stroke(stroke, path, 12, 2))
    var tapered = _coverage(stage, stroke, filename)
    var left = tapered[width//2 - height//4]
    var right = tapered[width//2 + height//4]
    assert_true(abs(max(left, right) - 10) <= 1)
    assert_true(abs(min(left, right) - 4) <= 1)
    assert_true(abs(tapered[width//2] - 7) <= 1)
    var blocker = stage.add(box(0.5, 1, 0.5), paint, pos=Vec3(0, 0, 0.8))
    var blocked = _coverage(stage, stroke, filename)
    assert_equal(blocked[width//2], 0)
    assert_equal(stage.pick(Float32(width//2), Float32(height//2)).handle, blocker)
    assert_true(stage.remove(blocker))
    stage.set_scale(group, Vec3(1, 1, 1))
    path[0].y = -0.7
    path[1].y = -0.5
    path[2].y = 0.7
    assert_true(stage.update_stroke(stroke, path, 2, 1))
    var filament = _coverage(stage, stroke, filename)
    for x in range(width//2 - height//3, width//2 + height//3):
        assert_true(filament[x] >= 1 and filament[x] <= 3, "diagonal 2-to-1px stroke must retain coverage")
    path.append(Vec3(2, 0, 0))
    assert_false(stage.update_stroke(stroke, path, 4, 1))
    assert_true(stage.remove(group))
    assert_false(stage.update_stroke(stroke, path))
    _ = remove_file(filename)
    stage.app.shutdown()


def _red_column(pixels: List[UInt32], width: Int, x: Int) -> Int:
    var count = 0
    for i in range(x, len(pixels), width):
        var red = Int((pixels[i] >> 16) & 255)
        var blue = Int(pixels[i] & 255)
        if red > 80 and red > blue + 40:
            count += 1
    return count


def _vulkan() raises:
    var stage = Stage3D("Vulkan strokes", width=256, height=192, headless=True, tier=2, mood="void_gallery")
    if not stage.uses_vulkan():
        stage.app.shutdown()
        assert_false(env_flag("FLINT_REQUIRE_GPU"), "Vulkan stroke regression requires a Vulkan device")
        print("[SKIP] Vulkan stroke coverage (Vulkan unavailable)")
        return
    stage.set_background(Vec3())
    stage.set_camera(Vec3(0, 0, 6), Vec3())
    assert_true(stage.set_orthographic(4))
    var path: List[Vec3] = [Vec3(-2, 0, 0), Vec3(2, 0, 0)]
    var stroke = stage.stroke(path, mat_emissive(Vec3(1, 0.1, 0.005), intensity=3), 12, 2)
    assert_true(stroke >= 0)
    var filename = "/tmp/flint-stroke-vulkan-" + String(external_call["getpid", Int32]()) + ".png"
    var before = _capture(stage, filename)
    # Sample near each end and at the midpoint, allowing for TSR reconstruction.
    var left = _red_column(before, stage.width(), 38)
    var right = _red_column(before, stage.width(), 217)
    assert_true(abs(min(left, right) - 3) <= 2)
    assert_true(abs(max(left, right) - 12) <= 2)
    assert_true(abs(_red_column(before, stage.width(), 128) - 7) <= 2)
    var blue = mat_emissive(Vec3(0.01, 0.1, 0.5))
    assert_true(stage.add(box(0.5, 1, 0.5), blue, pos=Vec3(0, 0, 1)) >= 0)
    var after = _capture(stage, filename)
    assert_equal(_red_column(after, stage.width(), 128), 0)
    assert_true(_red_column(after, stage.width(), 38) > 0)
    assert_true(_red_column(after, stage.width(), 217) > 0)
    _ = remove_file(filename)
    stage.app.shutdown()


def main() raises:
    _raster(128, 96)
    _raster(192, 128)
    _vulkan()
    var host = SketchHostContext(width=96, height=64, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var path: List[Vec3] = [Vec3(-1, 0, 0), Vec3(1, 0, 0)]
    var paint = mat_emissive(Vec3(1, 0.5, 0.1))
    var handle = guest.stroke(path, paint, 8, 2)
    assert_true(handle >= 0)
    assert_true(guest.update_stroke(handle, path, 6, 1))
    assert_false(guest.update_stroke(handle, path, -1, 1))
    host.shutdown()
    print("[PASS] sketch stroke pixel coverage, taper, depth and guest edits")
