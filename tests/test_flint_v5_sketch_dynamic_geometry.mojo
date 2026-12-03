"""Fixed-topology sketch edits must preserve object identity and sibling geometry."""
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Vec3
from flint.platform.os import env_flag, remove_file
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostBridgeResource, SketchHostContext
from flint.procedural.textures import mat_emissive


def _run(tier: UInt32) raises:
    var stage = Stage3D("dynamic geometry", width=128, height=96, tier=tier, headless=True)
    if tier == 2 and env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan())
    var png = "/tmp/flint-sketch-dynamic-" + String(external_call["getpid", Int32]()) + ".png"
    var path: List[Vec3] = [Vec3(-1, 0, 0), Vec3(1, 0, 0)]
    var paint = mat_emissive(Vec3(0.8, 0.1, 0.03))
    var a = stage.line(path, paint, width=0.15)
    var b = stage.line(path, paint, width=0.15)
    var cloud = stage.points(path, paint, size=0.25)
    assert_true(a >= 0 and b >= 0 and cloud >= 0)
    var a_ent = stage.entity_of(a)
    var b_ent = stage.entity_of(b)
    var shared = stage.app.world.get[MeshRendererComponent](b_ent).mesh_id
    assert_equal(stage.app.world.get[MeshRendererComponent](a_ent).mesh_id, shared)
    stage.set_camera(Vec3(0, 1, 5), Vec3(0, 1, 0))
    assert_true(stage.capture_shot(png))
    var ren = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    var before = ren.value()[].readback_pixels()
    path[1].y = 1.0
    assert_true(stage.update_line(a, path, 0.15))
    assert_true(stage.update_points(cloud, path, 0.25))
    var private_slot = stage.app.world.get[MeshRendererComponent](a_ent).mesh_id
    assert_true(private_slot != shared)
    var count = len(ren.value()[].cpu_meshes)
    for i in range(8):
        path[1].y = 2.0 + Float32(i) * 0.1
        assert_true(stage.update_line(a, path, 0.15))
        assert_true(stage.update_points(cloud, path, 0.25))
        assert_equal(stage.app.world.get[MeshRendererComponent](a_ent).mesh_id, private_slot)
    assert_equal(len(ren.value()[].cpu_meshes), count)
    assert_true(ren.value()[].cpu_meshes[private_slot].bounds_center.y > 1)
    assert_true(ren.value()[].cpu_meshes[shared].bounds_center.y < 0.1)
    path.append(Vec3(2, 1, 0))
    assert_false(stage.update_line(a, path, 0.15))
    assert_false(stage.update_points(-1, path))
    assert_true(stage.capture_shot(png))
    var after = ren.value()[].readback_pixels()
    assert_equal(len(before), len(after))
    var changed = 0
    for i in range(len(before)):
        if abs(Int((before[i] >> 16) & 255) - Int((after[i] >> 16) & 255)) > 20:
            changed += 1
    assert_true(changed > 12, "moving line and cloud should change the render")
    _ = remove_file(png)
    stage.app.shutdown()


def main() raises:
    _run(0)
    _run(2)
    var host = SketchHostContext(width=96, height=64, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var path: List[Vec3] = [Vec3(-1, 0, 0), Vec3(1, 0, 0)]
    var paint = mat_emissive(Vec3(0.8, 0.2, 0.1))
    var curve = guest.line(path, paint)
    var cloud = guest.points(path, paint)
    path[1].y = 4
    assert_true(guest.update_line(curve, path))
    assert_true(guest.update_points(cloud, path))
    var renderer = host.stage.app.resources.get_ptr[ScalableRenderer]().value()
    for handle in [curve, cloud]:
        var id = host.stage.app.world.get[MeshRendererComponent](host.stage.entity_of(handle)).mesh_id
        assert_true(renderer[].cpu_meshes[id].bounds_center.y > 1)
    host.shutdown()
    print("[PASS] dynamic line and point-cloud geometry")
