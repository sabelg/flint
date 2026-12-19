"""Artist-facing model timelines, unrigged shape keys, and bulk instance editing."""
from std.ffi import external_call
from std.math import abs
from std.testing import assert_true, assert_false, assert_equal
from flint.core.math import Mat4, Vec3
from flint.platform.os import env_flag, remove_file
from flint.procedural.shapes import box, sphere
from flint.procedural.textures import mat_emissive
from flint.render.plugin import MeshRendererComponent, RenderPluginStateResource
from flint.render.render_world import ScalableRenderer, RenderWorld
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostBridgeResource, SketchHostContext
from flint.sketch.stage import Stage3D, StageStateResource
from flint.studio.picking import VisBufferGpuPicker, pick_renderer_viewport_once
from test_flint_v5_npr_vfx import _readback_vertices_floats


def _translation(x: Float32, z: Float32 = 0) -> Mat4:
    var m = Mat4()
    m.set(0,3,x)
    m.set(2,3,z)
    return m^


def _vertex_y(mut stage: Stage3D, root: Int) -> Float32:
    var node = stage.model_node(root, "Face")
    var id = stage.app.world.get_ptr[MeshRendererComponent](stage.entity_of(node)).value()[].mesh_id
    ref ren = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
    if ren.uses_vulkan():
        ref gpu = ren.gpu_slot[0]
        gpu._wait_all_in_flight()
        return _readback_vertices_floats(gpu, gpu.geom.meshes[id].first_vertex, 1)[1]
    return ren.cpu_meshes[id].positions[1]


def _weight(stage: Stage3D, root: Int) -> Float32:
    ref models = stage.app.resources.get_ptr[StageStateResource]().value()[].models
    return models.instances[models.find(root)].pose.nodes[0].morph_weights[0]


def _timelines(mut host: SketchHostContext, mut guest: GuestStage) raises:
    var plain = guest.load_model("tests/fixtures/animation/morph_unrigged.glb")
    var copy = guest.load_model("tests/fixtures/animation/morph_unrigged.glb")
    var rigged = guest.load_model("tests/fixtures/animation/morph_weights.glb")
    for root in [plain, copy, rigged]:
        assert_true(root >= 0 and guest.play_clip(root, "Walk") and guest.pause_clip(root))
    assert_true(guest.seek_clip(plain, 0.5) and guest.seek_clip(rigged, 0.5))
    assert_true(host.step_one_frame(0.1))
    assert_true(abs(_vertex_y(host.stage, plain) - 0.2) < 0.001)
    assert_true(abs(_vertex_y(host.stage, rigged) - 0.2) < 0.001)
    assert_true(abs(_vertex_y(host.stage, copy)) < 0.001)
    assert_true(guest.seek_clip(plain, 1.0) and guest.seek_clip(plain, 0.5))
    assert_true(abs(_weight(host.stage, plain) - 0.5) < 0.001)
    assert_true(guest.set_clip_rate(plain, -1) and guest.resume_clip(plain))
    assert_true(host.step_one_frame(0.1))
    assert_true(abs(guest.clip_time(plain) - 0.4) < 0.001)
    assert_true(guest.set_clip_rate(plain, 1))
    assert_true(guest.crossfade_clip(plain, "Idle", 0.2))
    assert_true(abs(_weight(host.stage, plain) - 0.4) < 0.001)
    assert_true(host.step_one_frame(0.1))
    # Walk reaches weight 0.5 while Idle holds 0.2; a half fade gives 0.35.
    assert_true(abs(_weight(host.stage, plain) - 0.35) < 0.001)
    assert_true(guest.pause_clip(plain) and host.step_one_frame(0.1))
    assert_true(abs(_weight(host.stage, plain) - 0.35) < 0.001)
    assert_true(guest.crossfade_clip(plain, "Smile", 0.1))
    assert_true(abs(_weight(host.stage, plain) - 0.35) < 0.001)
    assert_true(host.step_one_frame(0.1))
    assert_true(abs(guest.clip_time(copy)) < 0.001)
    assert_false(guest.crossfade_clip(copy, "absent", 1))
    assert_true(guest.seek_clip(plain, 0) and guest.set_clip_rate(plain, -1))
    assert_true(host.step_one_frame(0.1))
    assert_true(abs(guest.clip_time(plain) - 0.9) < 0.001)
    for root in [plain, copy, rigged]:
        assert_true(guest.remove(root))


def _batch(mut host: SketchHostContext, mut guest: GuestStage) raises:
    var red = mat_emissive(Vec3(1, 0.01, 0.01), intensity=0.7)
    var blue = mat_emissive(Vec3(0.01, 0.01, 1), intensity=0.7)
    var blue_id = guest.register_material(blue)
    var matrices = List[Mat4]()
    for i in range(1024):
        matrices.append(_translation(Float32(i) * 2))
    var root = guest.instances(box(0.4, 0.4, 0.4), red, matrices)
    assert_true(root >= 0)
    assert_equal(len(guest.children(root)), 0)
    var edits = List[Mat4]()
    edits.append(_translation(0, 1))
    var palette: List[Int] = [blue_id]
    assert_true(guest.update_instances(root, 9, edits, palette))
    assert_false(guest.update_instances(root, 1024, edits, palette))
    assert_false(guest.update_instances(root, 9, edits, [9999999]))
    assert_false(guest.set_instance_materials(root, 8, [blue_id, 9999999]))
    assert_true(guest.set_instance_materials(root, 15, [blue_id, blue_id]))
    guest.set_background(Vec3())
    _ = guest.set_bloom(0)
    guest.set_camera(Vec3(0, 0, 4), Vec3(), 60)
    assert_true(host.step_one_frame(0.016))
    var hit = guest.pick(64, 48)
    assert_equal(hit.handle, root)
    assert_equal(hit.instance_index, 9)
    var path = "/tmp/flint-instance-color-" + String(external_call["getpid", Int32]()) + ".png"
    assert_true(host.stage.capture_shot(path))
    _ = remove_file(path)
    var ren = host.stage.app.resources.get_ptr_mut[ScalableRenderer]().value()
    var pixels = ren[].readback_pixels()
    var c = pixels[48*128+64]
    assert_true(Int(c & 255) > Int((c >> 16) & 255), "expected blue foreground on tier " + String(host.stage.renderer_tier()) + ", pixel " + String(c))
    ref rw = host.stage.app.resources.get_ptr[RenderWorld]().value()[]
    assert_equal(rw.instance_count(), 1024)
    assert_equal(len(rw.instances), 1)
    assert_equal(rw.instances[0].batch_count, 1024)
    assert_equal(len(rw.batch_members), 1024)
    assert_equal(rw.batch_members[9].material_override, blue_id)
    assert_true(rw.batch_members[8].material_override != blue_id)
    assert_equal(rw.batch_members[15].material_override, blue_id)
    if host.stage.uses_vulkan():
        ref gpu = ren[].gpu_slot[0]
        assert_equal(gpu.last_instanced_vis_draws, 1)
        assert_equal(gpu.last_instanced_vis_instances, 1024)
        assert_equal(gpu.last_worklist_meshlets, 0)
        var owners = List[Int](length=1024, fill=root)
        var picked = pick_renderer_viewport_once(gpu, 64, 48, owners)
        assert_true(picked.hit and picked.entity_id == root)
        assert_equal(picked.instance_id, 9)
        assert_equal(picked.material_id, blue_id)
        # A cutout in the middle keeps its dedicated pipeline. The two opaque
        # spans still use hardware instancing and share IDs with the cutout.
        var masked = mat_emissive(Vec3(0.01, 0.01, 1), intensity=0.7)
        masked.asset.alpha_cutoff = 0.5
        var masked_id = guest.register_material(masked)
        assert_true(guest.set_instance_materials(root, 9, [masked_id]))
        var ordinary = guest.add(box(0.3, 0.3, 0.3), red, pos=Vec3(-1, 0, 0))
        assert_true(ordinary >= 0 and host.stage.capture_shot(path))
        _ = remove_file(path)
        assert_equal(gpu.last_instanced_vis_draws, 2)
        assert_equal(gpu.last_instanced_vis_instances, 1023)
        assert_equal(gpu.last_worklist_meshlets, 1)
        picked = pick_renderer_viewport_once(gpu, 64, 48)
        assert_true(picked.hit and picked.material_id == masked_id)
        assert_true(guest.remove(ordinary))
    assert_true(guest.remove(root))
    assert_false(guest.update_instances(root, 0, edits))
    assert_equal(len(host.stage.app.resources.get_ptr[RenderPluginStateResource]().value()[].instance_batches), 0)


def _multi_meshlet(mut host: SketchHostContext, mut guest: GuestStage) raises:
    var matrices = List[Mat4]()
    for i in range(64):
        matrices.append(_translation(0 if i == 27 else Float32(i + 1) * 4))
    var mat = mat_emissive(Vec3(0.1, 0.65, 0.9))
    var root = guest.instances(sphere(1.1, 24), mat, matrices)
    var path = "/tmp/flint-meshlet-school-" + String(external_call["getpid", Int32]()) + ".png"
    assert_true(root >= 0 and host.stage.capture_shot(path))
    _ = remove_file(path)
    ref world = host.stage.app.resources.get_ptr[RenderWorld]().value()[]
    ref gpu = host.stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[].gpu_slot[0]
    ref mesh = gpu.geom.meshes[world.instances[0].mesh_id]
    assert_true(mesh.meshlet_count > 1)
    assert_equal(gpu.last_instanced_vis_draws, mesh.meshlet_count)
    assert_equal(gpu.last_instanced_vis_instances, 64)
    assert_equal(gpu.last_worklist_meshlets, 0)
    var picker = VisBufferGpuPicker()
    var covered = 0
    var observed = List[Bool](length=mesh.meshlet_count, fill=False)
    var different = 0
    for y in range(30, 67, 6):
        for x in range(46, 83, 6):
            var hit = picker.pick_viewport(gpu, x, y)
            if not hit.hit:
                continue
            assert_equal(hit.instance_id, 27, "wrong sphere member at " + String(x) + ", " + String(y))
            var local = hit.meshlet_id - mesh.first_meshlet
            assert_true(local >= 0 and local < mesh.meshlet_count)
            covered += 1
            if not observed[local]:
                observed[local] = True
                different += 1
    picker.shutdown(gpu)
    assert_true(covered >= 20 and different > 1, "sphere coverage=" + String(covered) + ", distinct visible meshlets=" + String(different))
    assert_true(guest.remove(root))


def main() raises:
    for tier in [0, 2]:
        var host = SketchHostContext(width=128, height=96, headless=True, tier=UInt32(tier))
        if tier == 2 and env_flag("FLINT_REQUIRE_GPU"):
            assert_true(host.stage.uses_vulkan())
        if host.stage.uses_vulkan():
            ref renderer = host.stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
            renderer.gpu_slot[0].preserve_vis_depth_for_picking = True
        host._sync_bridge_addr()
        var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
        var guest = GuestStage._borrowed(Int(bridge), 0, 0)
        _timelines(host, guest)
        _batch(host, guest)
        if host.stage.uses_vulkan():
            _multi_meshlet(host, guest)
        host.shutdown()
    print("[PASS] model morphs, reverse/seek/crossfade and bulk-picked palette instances")
