"""Paint at a real picked UV using one GPU slot through 1,000 guest updates."""
from std.ffi import external_call
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.image import decode_png
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import env_flag, read_bytes, remove_file
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.render.render_world import ScalableRenderer
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostBridgeResource, SketchHostContext


def main() raises:
    var host = SketchHostContext(width=160, height=128, headless=True)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var base = TexCanvas(64, 64, 0xFF161616)
    var slot = guest.create_paint_texture("glaze", base)
    if not host.stage.uses_vulkan():
        assert_false(env_flag("FLINT_REQUIRE_GPU"))
        assert_equal(slot, -1)
        host.shutdown()
        return
    assert_true(slot >= 0)
    assert_equal(guest.create_paint_texture("glaze", base), -1)
    var mesh = NativeMesh()
    mesh.double_sided = True
    mesh.positions.extend([-1.0,-1,0, 1,-1,0, 1,1,0, -1,1,0])
    mesh.texcoords.extend([0.0,1, 1,1, 1,0, 0,0])
    mesh.normals.extend([0.0,0,1, 0,0,1, 0,0,1, 0,0,1])
    mesh.indices.extend([0,1,2, 0,2,3])
    var glaze = mat_pbr(Vec3(1,1,1), albedo_tex=slot)
    glaze.asset.emissive = Vec3(1,1,1)
    var canvas = guest.add(mesh, glaze)
    guest.set_camera(Vec3(0,0,4), Vec3(), 45)
    _ = guest.set_bloom(0)
    var hit = guest.pick(98, 50)
    assert_equal(hit.handle, canvas)
    assert_true(hit.face_index >= 0 and hit.has_uv)
    assert_true(abs(hit.uv.x - (hit.point.x + 1)*0.5) < 1e-4)
    assert_true(abs(hit.uv.y - (1 - hit.point.y)*0.5) < 1e-4)
    var misses = guest.pick(0,0)
    assert_false(misses.has_uv)
    assert_equal(misses.face_index, -1)
    var brush = TexCanvas(8, 8, 0xFF156720)
    var x = Int(hit.uv.x * 64) - 4
    var y = Int(hit.uv.y * 64) - 4
    var baseline = len(host.stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0].bindless_images)
    assert_false(guest.paint_region("glaze", 58, 63, brush))
    for i in range(1000):
        brush.fill_rect(0, 0, 8, 8, UInt32(0xFFFF0000) + UInt32(i))
        assert_true(guest.paint_region("glaze", x, y, brush))
    assert_equal(len(host.stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0].bindless_images), baseline)
    var path = "/tmp/flint_paint_" + String(external_call["getpid",Int32]()) + ".png"
    assert_true(host.stage.capture_shot(path))
    var picture = decode_png(read_bytes(path))
    var painted = picture.pixels[50*160 + 98]
    var untouched = picture.pixels[70*160 + 75]
    assert_true(Int((painted >> 16) & 255) > Int((painted >> 8) & 255) + 45)
    assert_true(abs(Int((untouched >> 16) & 255) - Int((untouched >> 8) & 255)) < 35)
    _ = remove_file(path)
    host._reset_scene_and_renderer()
    assert_false(guest.paint_region("glaze", x, y, brush))
    host.shutdown()
    print("[PASS] picked UV, guest subregion upload, 1,000 revisions in a single texture slot")
