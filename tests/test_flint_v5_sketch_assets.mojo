"""Scene-level GLB instances, animation isolation, file textures, and live material edits."""
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Vec3
from flint.assets.image import decode_png
from flint.platform.os import env_flag, read_bytes, remove_file
from flint.procedural.shapes import box
from test_flint_v5_sketch_hot_reload import _compile_guest_so, _fail_source, _guest_footer_sketch_build, _resolve_mojo_and_env, _write_text
from flint.procedural.textures import mat_pbr
from flint.render.plugin import MeshRendererComponent, RenderPluginStateResource
from flint.render.render_world import ScalableRenderer
from flint.scene.transform_hierarchy import LocalTransform
from flint.sketch.stage import Stage3D
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostContext, SketchHostBridgeResource


def test_assets(mut stage: Stage3D) raises:
    var path = String("examples/test_harness_game/assets/chars/hero.glb")
    var left = stage.load_model(path)
    var right = stage.load_model(path)
    assert_true(left >= 0 and right != left)
    var a = stage.model_node(left, "Root")
    var b = stage.model_node(right, "Root")
    var hand_a = stage.model_node(left, "Hand.R")
    var hand_b = stage.model_node(right, "Hand.R")
    assert_true(a >= 0 and b >= 0 and a != b)
    assert_true(hand_a >= 0 and hand_b >= 0 and hand_a != hand_b)
    assert_equal(stage.model_node(left, "absent"), -1)
    assert_equal(stage.load_model("does-not-exist.glb"), -1)
    var mesh_a = stage.app.world.get[MeshRendererComponent](stage.entity_of(a))
    var mesh_b = stage.app.world.get[MeshRendererComponent](stage.entity_of(b))
    assert_true(mesh_a.mesh_id != mesh_b.mesh_id, "each skinned instance owns a vertex stream")
    assert_equal(mesh_a.material_id, mesh_b.material_id, "instances share imported materials")
    assert_true(stage.play_clip(left, "Idle"))
    assert_true(stage.play_clip(right, "Idle"))
    assert_false(stage.play_clip(left, "NoSuchClip"))
    assert_true(stage.pause_clip(right))
    var right_rest = stage.app.world.get[LocalTransform](stage.entity_of(hand_b))
    for _ in range(5):
        assert_true(stage.step(0.05))
    assert_true(stage.clip_time(left) > 0.20)
    assert_equal(stage.clip_time(right), Float32(0))
    var left_pose = stage.app.world.get[LocalTransform](stage.entity_of(hand_a))
    var right_pose = stage.app.world.get[LocalTransform](stage.entity_of(hand_b))
    assert_true((left_pose.translation - right_pose.translation).length() > 0.0001)
    assert_equal((right_pose.translation - right_rest.translation).length(), Float32(0))
    assert_true(stage.resume_clip(right))
    assert_true(stage.step(0.05))
    assert_true(stage.clip_time(right) > 0)
    assert_false(stage.pause_clip(-1))

    var mat = mat_pbr(Vec3(0.8, 0.15, 0.1), 0.6)
    var id = stage.register_material(mat)
    assert_true(id >= 0)
    assert_true(stage.set_material(a, mat))
    assert_true(stage.set_material(b, mat))
    var before = mat.asset.base_color
    mat.asset.base_color = Vec3(0.1, 0.1, 0.9)
    mat.asset.roughness = 0.13
    assert_true(stage.update_material(mat))
    var renderer = stage.app.resources.get_ptr[ScalableRenderer]()
    assert_equal(renderer.value()[unsafe_offset=0].materials[id].roughness, Float32(0.13))
    assert_equal(stage.app.world.get[MeshRendererComponent](stage.entity_of(a)).material_id, id)
    assert_equal(stage.app.world.get[MeshRendererComponent](stage.entity_of(b)).material_id, id)
    var original = mat_pbr(before, 0.6)
    var replacement_id = stage.register_material(original)
    assert_true(replacement_id != id, "content cache must drop stale key after material edit")
    assert_true(stage.set_material(b, original))
    assert_equal(stage.app.world.get[MeshRendererComponent](stage.entity_of(a)).material_id, id)
    assert_equal(stage.app.world.get[MeshRendererComponent](stage.entity_of(b)).material_id, replacement_id)
    assert_false(stage.set_material(-1, mat))
    assert_false(stage.update_material(mat_pbr()))
    assert_equal(stage.load_texture("nonexistent.png"), -1)
    if stage.uses_vulkan():
        var color = stage.load_texture("examples/fern/frond.png", "albedo")
        var normal = stage.load_texture("examples/fern/frond.png", "normal")
        assert_true(color >= 0 and normal >= 0 and color != normal)
        assert_equal(color, stage.load_texture("examples/fern/frond.png"))
        var mapped = mat_pbr(albedo_tex=color, normal_tex=normal)
        assert_true(stage.set_material(a, mapped))
    # Detached nodes remain valid objects and keep their own skinned renderer allocation.
    assert_true(stage.reparent(a))
    assert_true(stage.remove(left))
    assert_true(stage.app.world.is_alive(stage.entity_of(a)))
    assert_true(stage.app.world.get[MeshRendererComponent](stage.entity_of(a)).mesh_id in renderer.value()[].cpu_skin_bind_positions)
    assert_true(stage.remove(a))
    assert_false(mesh_a.mesh_id in renderer.value()[].cpu_skin_bind_positions)
    assert_equal(stage.model_node(left, "Root"), -1)
    assert_false(stage.resume_clip(left))
    assert_true(stage.step(0.016))
    assert_true(stage.clip_time(right) > 0)
    assert_true(stage.model_node(right, "Root") == b)


def test_asset_reload() raises:
    var prefix = "/tmp/flint_asset_reload_" + String(external_call["getpid", Int32]())
    var source = prefix + ".mojo"
    var info = _resolve_mojo_and_env()
    var host = SketchHostContext(width=144, height=96, headless=True, stage_prefix=prefix + "_stage")
    var previous_root = -1
    var previous_count = 0
    for version in range(2):
        var clip = String("Idle") if version == 0 else String("Run")
        var code = String("from flint.sketch.guest import Stage3D\n")
        code += "from flint.core.math import Vec3\nfrom flint.procedural.textures import mat_pbr\n"
        code += "def sketch_build(mut stage: Stage3D):\n"
        code += '    var root = stage.load_model("examples/test_harness_game/assets/chars/hero.glb")\n'
        code += '    var mat = mat_pbr(Vec3(0.2, 0.4, 0.7))\n'
        code += '    _ = stage.register_material(mat)\n'
        code += '    if stage.set_material(stage.model_node(root, "Root"), mat) and stage.play_clip(root, "' + clip + '"):\n'
        code += '        stage.state_set("loaded_version", ' + String(version + 1) + ')\n'
        assert_true(_write_text(source, code + _guest_footer_sketch_build()))
        var so_path = prefix + String(version) + ".so"
        assert_true(_compile_guest_so(info[0], info[1], source, so_path) >= 0)
        assert_true(host.load_or_reload(so_path), host.hot_reload.last_error)
        assert_equal(host.stage.state_get("loaded_version"), Float32(version + 1))
        assert_true(host.step_one_frame(0.04))
        var root = host.stage.find("examples/test_harness_game/assets/chars/hero.glb")
        assert_true(root >= 0 and host.stage.clip_time(root) > 0)
        ref ren = host.stage.app.resources.get_ptr[ScalableRenderer]().value()[]
        if previous_root >= 0:
            assert_equal(host.stage.model_node(previous_root, "Root"), -1)
            assert_equal(len(ren.cpu_meshes), previous_count)
        if version == 0:
            assert_true(host.stage.crossfade_clip(root, "Run", 0.7))
            assert_true(host.step_one_frame(0.1))
            # Interrupt a fade, so restoring playback requires both its clock and captured node pose.
            assert_true(host.stage.crossfade_clip(root, "Idle", 0.7))
            assert_true(host.step_one_frame(0.05))
            assert_true(host.stage.pause_clip(root))
            var before = host.stage.position(host.stage.model_node(root, "Hand.R"))
            var before_t = host.stage.clip_time(root)
            var meshes = len(ren.cpu_meshes)
            var rejected_so = prefix + "_rejected.so"
            var rejected = _fail_source().replace(
                '    _s.state_set("wheel.angle", 999)',
                '    _ = _s.load_model("tests/fixtures/animation/morph_unrigged.glb")\n'
                + '    var transforms = List[Mat4]()\n    transforms.append(Mat4())\n'
                + '    _ = _s.instances(box(1,1,1), mat_pbr(), transforms)',
            )
            rejected = "from flint.core.math import Mat4\nfrom flint.procedural.shapes import box\nfrom flint.procedural.textures import mat_pbr\n" + rejected
            assert_true(_write_text(source, rejected))
            assert_true(_compile_guest_so(info[0], info[1], source, rejected_so) >= 0)
            for attempt in range(2):
                if attempt == 0:
                    assert_false(host.load_or_reload(rejected_so))
                else:
                    assert_true(host.reload_assets(so_path))
                root = host.stage.find("examples/test_harness_game/assets/chars/hero.glb")
                assert_true(host.step_one_frame(0.02))
                assert_equal(host.stage.clip_time(root), before_t)
                assert_true((host.stage.position(host.stage.model_node(root, "Hand.R")) - before).length() < 0.00001)
                ref instance = host.stage._state().models.instances[0]
                assert_equal(instance.fade_duration, Float32(0.7))
                assert_true(instance.fade_elapsed > 0 and len(instance.source_pose) > 0)
                assert_equal(len(ren.cpu_meshes), meshes)
                assert_equal(len(host.stage._state().models.instances), 1)
                assert_equal(len(host.stage.app.resources.get_ptr[RenderPluginStateResource]().value()[].instance_batches), 0)
            assert_true(host.stage.resume_clip(root) and host.step_one_frame(0.02))
            assert_true(host.stage.clip_time(root) > before_t)
            _ = remove_file(rejected_so)
        previous_count = len(ren.cpu_meshes)
        previous_root = root
        _ = remove_file(so_path)
    host.shutdown()
    _ = remove_file(source)


def test_material_pixels(mut stage: Stage3D) raises:
    var label = "/tmp/flint_asset_pixels_" + String(external_call["getpid", Int32]())
    var mat = mat_pbr(Vec3(0.9, 0.01, 0.01), 0.7)
    _ = stage.register_material(mat)
    var left = stage.add(box(1, 1, 1), mat, pos=Vec3(-0.85, 0, 0))
    var right = stage.add(box(1, 1, 1), mat, pos=Vec3(0.85, 0, 0))
    stage.set_camera(Vec3(0, 0, 4), Vec3(), 50)
    var shot1 = label + "_red.png"
    var shot2 = label + "_blue.png"
    assert_true(stage.capture_shot(shot1))
    mat.asset.base_color = Vec3(0.01, 0.01, 0.9)
    assert_true(stage.update_material(mat))
    assert_true(stage.capture_shot(shot2))
    var before = decode_png(read_bytes(shot1))
    var after = decode_png(read_bytes(shot2))
    for half in range(2):
        var changed = 0
        for y in range(before.height // 3, before.height * 2 // 3):
            for x in range(half * before.width // 2, (half + 1) * before.width // 2):
                var i = y * before.width + x
                var r0 = Int((before.pixels[i] >> 16) & 255)
                var r1 = Int((after.pixels[i] >> 16) & 255)
                var b0 = Int(before.pixels[i] & 255)
                var b1 = Int(after.pixels[i] & 255)
                if r0 - r1 + b1 - b0 > 24:
                    changed += 1
        assert_true(changed > 40, "shared material edit must reach both rendered meshes")
    _ = remove_file(shot1)
    _ = remove_file(shot2)
    _ = stage.remove(left)
    _ = stage.remove(right)


def main() raises:
    var stage = Stage3D(width=192, height=128, headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan())
    test_material_pixels(stage)
    test_assets(stage)
    stage.app.shutdown()
    var host = SketchHostContext(width=144, height=96, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var root = guest.load_model("examples/test_harness_game/assets/chars/hero.glb")
    var part = guest.model_node(root, "Root")
    assert_true(part >= 0 and guest.play_clip(root, "Run"))
    assert_true(guest.pause_clip(root) and guest.resume_clip(root))
    var shared = mat_pbr(Vec3(1, 0, 0))
    var id = guest.register_material(shared)
    assert_true(id >= 0 and guest.set_material(part, shared))
    shared.asset.roughness = 0.21
    assert_true(guest.update_material(shared))
    assert_equal(guest.clip_time(root), Float32(0))
    assert_equal(guest.load_texture("missing.png"), -1)
    host._reset_scene_and_renderer()
    var rebuilt = GuestStage._borrowed(Int(bridge), 0, 0)
    assert_equal(rebuilt.model_node(root, "Root"), -1)
    var next = rebuilt.load_model("examples/test_harness_game/assets/chars/hero.glb")
    assert_true(next >= 0 and rebuilt.play_clip(next, "Run"))
    assert_false(rebuilt.update_material(shared), "a descriptor from a prior scene cannot mutate a recycled slot")
    host.shutdown()
    test_asset_reload()
    print("[PASS] Stage GLB instances, skinning, playback, file maps and shared material edits")
