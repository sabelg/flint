"""Scene-level GLB instances, animation isolation, file textures, and live material edits."""
from std.ffi import external_call
from std.math import abs, sqrt
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from flint.core.jobs import JobPool
from flint.core.math import Mat4, Quat, Vec3
from flint.assets.cooker_v2 import (
    AssetDepGraph,
    CookedAssetBundle,
    _load_bundle_from_cache,
    _save_bundle_to_cache,
    cook_png_texture_bundle,
    cook_png_texture_bundle_with_pool,
    cook_workspace,
    lookup_or_cook_ddc,
    pack_workspace_incremental,
)
from flint.assets.draco import (
    DRACO_MESH_EDGEBREAKER,
    DRACO_UID_JOINTS_1,
    DRACO_UID_WEIGHTS_1,
    decode_draco_mesh,
    decode_draco_raw,
    encode_draco_mesh,
    encode_draco_mesh_with_remap,
)
from flint.assets.json import parse_json
from flint.assets.flpk_v3 import (
    ASSET_KIND_RAW,
    ASSET_KIND_TEXTURE,
    CHUNK_COMP_LZ4,
    AssetMeta,
    AssetUuid,
    FlpkBuildChunk,
    FlpkV3MappedArchive,
    write_flmeta,
)
from flint.assets.glb_native import parse_native_glb, parse_native_glb_with_pool
from flint.assets.glb_writer import encode_native_glb, encode_native_glb_draco
from flint.assets.image import decode_png, encode_png
from flint.assets.ktx2 import (
    DFD_MODEL_UASTC,
    DFD_TRANSFER_SRGB,
    KTX2_TARGET_ASTC_4X4,
    KTX2_TARGET_BC7,
    KTX2_TARGET_ETC2,
    KTX2_TARGET_RGBA8,
    VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
    VK_FORMAT_BC7_SRGB,
    default_ktx2_gpu_target,
    encode_ktx2_gpu,
    select_ktx2_gpu_target,
)
from flint.assets.model import NativeCamera, NativeLight, NativeMesh, NativeModel, NativeNode, NativeTexture
from flint.assets.retopo_bake import RetopoConfig, retopo_mesh
from flint.assets.server import AssetServer, CookedTextureAsset
from flint.assets.watcher import AssetWatcher
from flint.assets.uv_unwrap import uv_report
from flint.app.hot_reload import HotReloadTrustPolicy
from flint.physics.plugin import (
    TearableClothComponent,
    TearableRopeComponent,
)
from flint.physics.xpbd_tear import TearableCloth, TearableGrappleRope
from flint.platform.os import close_fd, env_flag, make_dirs, read_bytes, remove_file, write_bytes
from flint.procedural.biome_scatter import BiomeInstance, BiomeLayerRule, BiomeScatterGraph, BiomeScatterResult
from flint.procedural.foliage import EcologyBatchRenderer, SpeciesAssetCache
from flint.procedural.sdf import SdfDcConfig, SdfGraph
from flint.render.sketch_effects import StylizedLookdevConfig
from flint.procedural.pbr_catalog import (
    bake_periodic_pbr_maps,
    bake_periodic_pbr_maps_parallel,
)
from flint.procedural.shapes import box, grid, sphere
from flint.procedural.textures import TexCanvas, mat_pbr
from test_flint_v5_sketch_hot_reload import _compile_guest_so, _fail_source, _guest_footer_sketch_build, _resolve_mojo_and_env, _write_text
from flint.render.aaa_foliage_field import (
    FoliageFieldDispatch,
    FoliageFieldSystem,
    FoliageInstanceGpu,
    TrampleStamp,
)
from flint.render.aaa_visbuffer import AAA_IMPOSTOR_MESHLET_SENTINEL
from flint.render.plugin import MeshRendererComponent, RenderPluginStateResource
from flint.render.render_world import ScalableRenderer
from flint.render.stage_material import StageMaterial
from flint.scene.transform_hierarchy import LocalTransform
from flint.sketch.behavior import BehaviorScene
from flint.sketch.stage import Stage3D, StageStateResource
from flint.sketch.stage_ecology import _EcologyStreamEntry, _update_ecology_stream
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.kits.ecology import (
    scatter_biome as kit_scatter_biome,
    set_foliage_field as kit_set_foliage_field,
    update_foliage_tramples as kit_update_foliage_tramples,
)
from flint.sketch.kits.physics import (
    add_cloth as kit_add_cloth,
    add_rope as kit_add_rope,
    add_xpbd_cloth as kit_add_xpbd_cloth,
    add_xpbd_rope as kit_add_xpbd_rope,
    update_cloth as kit_update_cloth,
    update_rope as kit_update_rope,
    update_xpbd_cloth as kit_update_xpbd_cloth,
    update_xpbd_rope as kit_update_xpbd_rope,
)
from flint.sketch.kits.procedural import add_sdf as kit_add_sdf
from flint.sketch.kits.render import set_stylized_lookdev as kit_set_stylized_lookdev
from flint.sketch.host import SketchHostContext, SketchHostBridgeResource
from flint.platform.input import InputState
from flint.studio.creative_panel import CREATIVE_OPT_RAW, CreativePanel
from flint.ui.context import UiContext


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
        code += "from flint.core.math import Mat4, Vec3\nfrom flint.procedural.textures import mat_pbr\n"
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
            var rejected_body = _fail_source().replace(
                '    _s.state_set("wheel.angle", 999)',
                '    _ = _s.load_model("tests/fixtures/animation/morph_unrigged.glb")\n'
                + '    var transforms = List[Mat4]()\n    transforms.append(Mat4())\n'
                + '    _ = _s.instances(box(1,1,1), mat_pbr(), transforms)',
            )
            var rejected = "from flint.core.math import Mat4\nfrom flint.procedural.shapes import box\nfrom flint.procedural.textures import mat_pbr\n" + rejected_body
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


def test_v13f_tearable_cloth_rope_cutover_and_trust_policy() raises:
    # 1. #043 Canonical TearableClothComponent / TearableRopeComponent on Stage3D + GuestStage bridge
    var host = SketchHostContext(width=96, height=64, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var fabric_mat = mat_pbr(Vec3(0.75, 0.20, 0.18), Float32(0.8))
    var rope_mat = mat_pbr(Vec3(0.55, 0.45, 0.30), Float32(0.85))

    # Direct Stage3D canonical tearable cloth + post-tear topology update
    var banner = TearableCloth.create_banner(Vec3(0.0, 3.0, 0.0), Float32(1.2), Float32(2.0), 5, 6)
    var cloth_comp = TearableClothComponent(banner^)
    var ch = host.stage.add_cloth(cloth_comp, fabric_mat, name="stage_banner")
    assert_true(ch >= 0)
    var ce = host.stage.entity_of(ch)
    assert_true(Bool(host.stage.app.world.get_ptr[TearableClothComponent](ce)), "add_cloth must attach TearableClothComponent")
    var torn_c = cloth_comp.cloth.slice_segment(Vec3(-0.2, 2.0, -0.5), Vec3(1.4, 2.0, 0.5), Float32(0.35))
    assert_true(torn_c > 0, "expected banner slice to tear edges")
    _ = cloth_comp.cloth.step(Float32(0.016))
    assert_true(host.stage.update_cloth(ch, cloth_comp), "update_cloth must succeed after tear topology change")

    # Guest bridge canonical TearableClothComponent round-trip via `flint.sketch.kits.physics`
    var g_banner = TearableCloth.create_banner(Vec3(2.0, 3.0, 0.0), Float32(1.0), Float32(1.6), 4, 5)
    var g_cloth_comp = TearableClothComponent(g_banner^)
    var gch = kit_add_cloth(guest, g_cloth_comp, fabric_mat, name="guest_banner")
    assert_true(gch >= 0)
    var gce = host.stage.entity_of(gch)
    assert_true(Bool(host.stage.app.world.get_ptr[TearableClothComponent](gce)))
    _ = g_cloth_comp.cloth.slice_segment(Vec3(1.8, 2.2, -0.5), Vec3(3.2, 2.2, 0.5), Float32(0.35))
    _ = g_cloth_comp.cloth.step(Float32(0.016))
    assert_true(kit_update_cloth(guest, gch, g_cloth_comp))

    # Direct Stage3D + Guest bridge canonical TearableRopeComponent round-trip + snap update
    var grapple = TearableGrappleRope.create_between(Vec3(0.0, 4.0, 0.0), Vec3(0.0, 1.0, 0.0), 8, Float32(0.05))
    var rope_comp = TearableRopeComponent(grapple^)
    var rh = host.stage.add_rope(rope_comp, rope_mat, sides=6, name="stage_rope")
    assert_true(rh >= 0)
    var re = host.stage.entity_of(rh)
    assert_true(Bool(host.stage.app.world.get_ptr[TearableRopeComponent](re)), "add_rope must attach TearableRopeComponent")
    var torn_r = rope_comp.rope.slice_segment(Vec3(-0.5, 2.5, 0.0), Vec3(0.5, 2.5, 0.0), Float32(0.35))
    assert_true(torn_r > 0, "expected rope slice to snap segments")
    _ = rope_comp.rope.step(Float32(0.016))
    assert_true(host.stage.update_rope(rh, rope_comp, sides=6), "update_rope must succeed after snapping")

    var g_rope = TearableGrappleRope.create_between(Vec3(1.0, 4.0, 0.0), Vec3(1.0, 1.0, 0.0), 6, Float32(0.05))
    var g_rope_comp = TearableRopeComponent(g_rope^)
    var grh = kit_add_rope(guest, g_rope_comp, rope_mat, sides=6, name="guest_rope")
    assert_true(grh >= 0)
    _ = g_rope_comp.rope.slice_segment(Vec3(0.5, 2.5, 0.0), Vec3(1.5, 2.5, 0.0), Float32(0.35))
    _ = g_rope_comp.rope.step(Float32(0.016))
    assert_true(kit_update_rope(guest, grh, g_rope_comp, sides=6))

    # Canonical add_xpbd_cloth / add_xpbd_rope forwarding (100% TearableClothComponent / TearableRopeComponent, #043)
    var x_banner = TearableCloth.create_banner(Vec3(-2.0, 3.0, 0.0), Float32(1.0), Float32(1.5), 4, 4)
    var x_cloth = TearableClothComponent(x_banner^)
    var lch = kit_add_xpbd_cloth(guest, x_cloth, fabric_mat, name="canonical_xpbd_cloth")
    assert_true(lch >= 0)
    assert_true(Bool(host.stage.app.world.get_ptr[TearableClothComponent](host.stage.entity_of(lch))))
    assert_true(kit_update_xpbd_cloth(guest, lch, x_cloth))

    var x_rope_raw = TearableGrappleRope.create_between(Vec3(-1.0, 3.0, 0.0), Vec3(-1.0, 1.0, 0.0), 5, Float32(0.04))
    var x_rope = TearableRopeComponent(x_rope_raw^)
    var lrh = kit_add_xpbd_rope(guest, x_rope, rope_mat, sides=6, name="canonical_xpbd_rope")
    assert_true(lrh >= 0)
    assert_true(Bool(host.stage.app.world.get_ptr[TearableRopeComponent](host.stage.entity_of(lrh))))
    assert_true(kit_update_xpbd_rope(guest, lrh, x_rope, sides=6))

    # 1b. #015 Impostor submission always uses AAA_IMPOSTOR_MESHLET_SENTINEL even when secondary asset_idx > 0
    var imp_xforms = List[Mat4]()
    imp_xforms.append(Mat4())
    var alb_px = List[UInt32](length=16, fill=UInt32(0xFF337733))
    var nrm_px = List[UInt32](length=16, fill=UInt32(0xFF8080FF))
    var dep_px = List[UInt32](length=16, fill=UInt32(0xFF808080))
    var imp_h = guest.submit_impostor_visbuffer(imp_xforms, Float32(3.0), 4, alb_px, nrm_px, dep_px, 4, Vec3(), 2)
    assert_true(imp_h >= 0)
    ref st_imp = host.stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0]
    assert_true(len(st_imp.direct_impostor_draws) >= 1)
    assert_equal(
        st_imp.direct_impostor_draws[len(st_imp.direct_impostor_draws) - 1].meshlet_id_base,
        Int(AAA_IMPOSTOR_MESHLET_SENTINEL),
    )

    # 1c. #104 Guest `_borrowed` foliage trample forwarding across host bridge even when `_foliage_blades` is empty
    var fsys = FoliageFieldSystem()
    var disp = FoliageFieldDispatch()
    disp.lod0_instances.append(
        FoliageInstanceGpu(
            pos=Vec3(0.0, 0.0, 0.0),
            yaw_rad=Float32(0.0),
            height=Float32(0.45),
            width=Float32(0.04),
            bend_stiffness=Float32(0.5),
            packed_tint_flags=FoliageInstanceGpu.pack_tint_flags(Vec3(0.3, 0.6, 0.2)),
        )
    )
    disp.total_visible_blades = 1
    # Verify #104: when host GPU `v6_ext.set_foliage_field` returns > 0, guest skips CPU `_GUEST_SCATTER_CHUNK`!
    var bridge_mut = host.stage.app.resources.get_ptr_mut[SketchHostBridgeResource]().value()
    var saved_set_foliage = bridge_mut[unsafe_offset=0].bridge.v6_ext.set_foliage_field
    bridge_mut[unsafe_offset=0].bridge.v6_ext.set_foliage_field = _mock_v6_set_foliage_field_gpu_ok
    var gpu_mock_guest = GuestStage._borrowed(Int(bridge_mut), Float32(0.016), Float32(0.016))
    assert_equal(kit_set_foliage_field(gpu_mock_guest, disp, fsys), 7)
    assert_equal(
        len(gpu_mock_guest._foliage_handles),
        0,
        "kits.ecology.set_foliage_field must skip duplicate CPU _GUEST_SCATTER_CHUNK instances when host upload succeeds (#104)",
    )
    assert_equal(Int(gpu_mock_guest.state_get_i64("__flint_guest_foliage_n", Int64(0))), 0)
    bridge_mut[unsafe_offset=0].bridge.v6_ext.set_foliage_field = saved_set_foliage
    # Real bridge call (CPU fallback on headless Tier-0, GPU-only on Vulkan):
    assert_true(kit_set_foliage_field(guest, disp, fsys) >= 1)
    if host.stage.uses_vulkan():
        assert_equal(len(guest._foliage_handles), 0)
    # Construct a fresh `_borrowed` guest wrapper (simulating next frame tick with empty local handles)
    var next_frame_guest = GuestStage._borrowed(Int(bridge), Float32(0.016), Float32(0.016))
    fsys.trample_stamps.append(TrampleStamp.make(Vec3(0.1, 0.0, 0.1), Float32(1.5), Float32(0.9)))
    var before_trample_updates = host.stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0].foliage_trample_updates
    kit_update_foliage_tramples(next_frame_guest, fsys)
    ref st_after_tr = host.stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0]
    assert_equal(st_after_tr.foliage_trample_updates, before_trample_updates + 1)
    assert_equal(st_after_tr.foliage_trample_count, 1)

    # 1d. #104 CreativePanel.draw renders CREATIVE_OPT_RAW fields without silently dropping them
    var cpanel = CreativePanel()
    cpanel.options = '{"seed":42,"layers":[1,2,3]}'
    cpanel.sync_typed_options()
    var has_raw_field = False
    for fi in range(len(cpanel.typed_options)):
        if cpanel.typed_options[fi].kind == CREATIVE_OPT_RAW and cpanel.typed_options[fi].key == "layers":
            has_raw_field = True
    assert_true(has_raw_field, "expected CreativePanel to parse array option as CREATIVE_OPT_RAW")
    var ui = UiContext()
    ui.begin_frame(InputState(), Float32(640.0), Float32(480.0))
    cpanel.draw(ui, Float32(280.0))
    var raw_widget_count = len(ui.draw_list.prims)
    assert_true(raw_widget_count > 0)
    # Compare draw primitives against identical options without the CREATIVE_OPT_RAW field -> RAW must draw a widget!
    var cpanel_no_raw = CreativePanel()
    cpanel_no_raw.options = '{"seed":42}'
    cpanel_no_raw.sync_typed_options()
    var ui2 = UiContext()
    ui2.begin_frame(InputState(), Float32(640.0), Float32(480.0))
    cpanel_no_raw.draw(ui2, Float32(280.0))
    assert_true(
        raw_widget_count > len(ui2.draw_list.prims),
        "CreativePanel.draw must render CREATIVE_OPT_RAW fields instead of dropping them",
    )

    # 2. #025 Workspace-scoped HotReloadTrustPolicy installed by default on SketchHostContext
    assert_true(host.hot_reload.trust_policy.enabled, "SketchHostContext must enable HotReloadTrustPolicy by default")
    assert_true(len(host.hot_reload.trust_policy.trusted_roots) >= 1)
    var untrusted_so = "/tmp/flint_v13f_untrusted_outside_ws_" + String(external_call["getpid", Int32]()) + ".so"
    assert_true(_write_text(untrusted_so, "not_a_real_elf_outside_workspace"))
    assert_false(
        host.load_or_reload(untrusted_so),
        "default workspace-scoped HotReloadTrustPolicy must reject plugins outside trusted_roots",
    )
    assert_true(host.hot_reload.last_error.find("outside trusted_roots").or_else(-1) >= 0, host.hot_reload.last_error)
    var tight_pol = HotReloadTrustPolicy(enabled=True, require_signature=False)
    host.set_trust_policy(tight_pol)
    assert_false(host.load_or_reload(untrusted_so), "fail-closed empty trusted_roots policy must reject")
    _ = remove_file(untrusted_so)
    host.shutdown()


def _mock_v6_set_foliage_field_gpu_ok(
    _ctx: Int,
    _lod0_ptr: Pointer[UInt32, ImmAnyOrigin],
    _lod0_n: Int,
    _lod1_ptr: Pointer[UInt32, ImmAnyOrigin],
    _lod1_n: Int,
    _tr_pos: Optional[Pointer[UInt32, ImmAnyOrigin]],
    _tr_vel: Pointer[UInt32, ImmAnyOrigin],
    _tr_n: Int,
) abi("C") -> Int:
    return 7


def test_v15f_assets_retopo_uv_glb_server_pbr() raises:
    # 1. #069 Retopo automatic MikkT-style vertex tangents
    var hi = sphere(Float32(1.0), 20)
    var rcfg = RetopoConfig(target_faces=120, crease_angle_deg=Float32(45.0))
    var rres = retopo_mesh(hi, rcfg)
    var vc = rres.mesh.vertex_count()
    assert_true(vc > 0)
    assert_equal(len(rres.mesh.tangents), vc * 4, "retopo_mesh must populate MikkT tangents (vc * 4)")
    for vi in range(vc):
        var tx = rres.mesh.tangents[vi * 4 + 0]
        var ty = rres.mesh.tangents[vi * 4 + 1]
        var tz = rres.mesh.tangents[vi * 4 + 2]
        var tw = rres.mesh.tangents[vi * 4 + 3]
        var tlen = sqrt(tx * tx + ty * ty + tz * tz)
        assert_true(abs(tlen - Float32(1.0)) < Float32(1.0e-3))
        assert_true(abs(abs(tw) - Float32(1.0)) < Float32(1.0e-4))
        var nx = rres.mesh.normals[vi * 3 + 0]
        var ny = rres.mesh.normals[vi * 3 + 1]
        var nz = rres.mesh.normals[vi * 3 + 2]
        assert_true(abs(tx * nx + ty * ny + tz * nz) < Float32(1.0e-2))

    # 2. #069 uv_report bounds guards on empty / truncated / out-of-range UV sets
    var empty_m = NativeMesh()
    var rep_empty = uv_report(empty_m, List[Int](), 64)
    assert_equal(rep_empty.overlapping_pairs, 0)
    var bad_m = box(Float32(1.0), Float32(1.0), Float32(1.0))
    bad_m.texcoords = List[Float32]()
    bad_m.texcoords.append(Float32(0.1))
    bad_m.texcoords.append(Float32(0.2))
    bad_m.indices.append(9999)
    bad_m.indices.append(9998)
    bad_m.indices.append(9997)
    var rep_bad = uv_report(bad_m, List[Int](), 0)
    assert_true(rep_bad.out_of_range >= 0)

    # 3. #064 glb_writer promoted glTF 2.0 extension fields directly from NativeMesh
    var mdl = NativeModel()
    var gm = box(Float32(1.0), Float32(1.0), Float32(1.0))
    gm.name = "glass_cube"
    gm.texture = 0
    gm.clearcoat = Float32(0.8)
    gm.clearcoat_roughness = Float32(0.12)
    gm.sheen_color = Vec3(0.9, 0.8, 0.7)
    gm.sheen_roughness = Float32(0.35)
    gm.emissive_strength = Float32(3.5)
    gm.transmission_factor = Float32(0.85)
    gm.ior = Float32(1.52)
    gm.volume_thickness = Float32(0.35)
    gm.volume_attenuation_distance = Float32(2.5)
    gm.volume_attenuation_color = Vec3(0.7, 0.9, 1.0)
    gm.unlit = True
    mdl.meshes.append(gm^)
    var tex0 = NativeTexture()
    tex0.width = 4
    tex0.height = 4
    tex0.pixels = List[UInt32](length=16, fill=UInt32(0xFF44AAEE))
    mdl.textures.append(tex0^)
    var root_n = NativeNode()
    root_n.name = "root"
    root_n.mesh = 0
    mdl.nodes.append(root_n^)
    var glb_bytes = encode_native_glb(mdl)
    assert_true(len(glb_bytes) > 64)
    # Extract GLB JSON chunk (starts at offset 20, length in LE u32 at offset 12)
    var json_len = (
        Int(glb_bytes[12])
        | (Int(glb_bytes[13]) << 8)
        | (Int(glb_bytes[14]) << 16)
        | (Int(glb_bytes[15]) << 24)
    )
    var jbytes = List[UInt8](capacity=json_len)
    for bi in range(20, 20 + json_len):
        jbytes.append(glb_bytes[bi])
    var glb_json = String(unsafe_from_utf8=jbytes)
    assert_true(glb_json.find("KHR_materials_clearcoat").or_else(-1) >= 0)
    assert_true(glb_json.find("KHR_materials_sheen").or_else(-1) >= 0)
    assert_true(glb_json.find("KHR_materials_transmission").or_else(-1) >= 0)
    assert_true(glb_json.find("KHR_materials_ior").or_else(-1) >= 0)
    assert_true(glb_json.find("KHR_materials_volume").or_else(-1) >= 0)
    assert_true(glb_json.find("KHR_materials_emissive_strength").or_else(-1) >= 0)
    assert_true(glb_json.find("KHR_materials_unlit").or_else(-1) >= 0)

    # 4. #068 AssetServer hot-reload preserves mesh subchunks/embedded textures + assets/ alias normalization
    var tmp_root = "/tmp/flint_v15f_srv_" + String(external_call["getpid", Int32]())
    _ = make_dirs(tmp_root + "/assets")
    var glb_path = tmp_root + "/assets/glass_prop.glb"
    assert_true(write_bytes(glb_path, glb_bytes))
    var srv = AssetServer(enable_watcher=False)
    srv.loose_root = tmp_root
    var h_mesh = srv.load_mesh("assets/glass_prop.glb")
    assert_true(srv.meshes.is_loaded(h_mesh))
    # Alias lookup without `assets/` must hit the exact same slot!
    var h_alias = srv.load_mesh("glass_prop.glb")
    assert_equal(h_alias.slot(), h_mesh.slot())
    assert_equal(h_alias.generation(), h_mesh.generation())
    assert_equal(srv.meshes.find_slot_by_path("./glass_prop.glb"), Int(h_mesh.slot()))
    var m0_ptr = srv.meshes.get_ptr(h_mesh)
    assert_true(Bool(m0_ptr))
    assert_true(m0_ptr.value()[unsafe_offset=0].has_collider)
    assert_true(len(m0_ptr.value()[unsafe_offset=0].materials) >= 1)
    # Verify `_sync_mesh_embedded_textures` registers & updates embedded texture handles in-place across hot-reload
    var emb_mesh = m0_ptr.value()[unsafe_offset=0].copy()
    var emb_tex = CookedTextureAsset()
    emb_tex.width = 4
    emb_tex.height = 4
    emb_tex.mip_count = 1
    emb_tex.mips.append(List[UInt8](length=64, fill=UInt8(0xAA)))
    emb_mesh.embedded_textures.append(emb_tex^)
    srv._sync_mesh_embedded_textures("assets/glass_prop.glb", emb_mesh)
    assert_equal(len(emb_mesh.embedded_texture_handles), 1)
    var tex_h_before = emb_mesh.embedded_texture_handles[0]
    # Update via stripped alias (`glass_prop.glb`) -> must preserve handle slot & generation in-place!
    emb_mesh.embedded_textures[0].mips[0] = List[UInt8](length=64, fill=UInt8(0x55))
    srv._sync_mesh_embedded_textures("glass_prop.glb", emb_mesh)
    assert_equal(len(emb_mesh.embedded_texture_handles), 1)
    assert_equal(emb_mesh.embedded_texture_handles[0].slot(), tex_h_before.slot())
    assert_equal(emb_mesh.embedded_texture_handles[0].generation(), tex_h_before.generation())
    # Modify GLB and hot-reload via the stripped alias (`glass_prop.glb`) -> must preserve FLMAT materials + BVH8 collider!
    mdl.textures[0].pixels = List[UInt32](length=16, fill=UInt32(0xFFDD5522))
    var glb_bytes_v2 = encode_native_glb(mdl)
    assert_true(write_bytes(glb_path, glb_bytes_v2))
    assert_true(srv._hot_reload_path("glass_prop.glb"))
    var m1_ptr = srv.meshes.get_ptr(h_mesh)
    assert_true(Bool(m1_ptr))
    assert_true(m1_ptr.value()[unsafe_offset=0].has_collider, "hot-reload must preserve BVH8 collider subchunk")
    assert_true(len(m1_ptr.value()[unsafe_offset=0].materials) >= 1, "hot-reload must preserve FLMAT materials subchunk")
    _ = remove_file(glb_path)
    _ = remove_file(glb_path + ".flmeta")

    # 5. #080 Deduplicated pbr_catalog serial vs parallel bit-exact parity
    var w = 32
    var h = 32
    var alb = TexCanvas(w, h)
    var heights = List[Float32](length=w * h, fill=Float32(0.0))
    var roughs = List[Float32](length=w * h, fill=Float32(0.45))
    var metals = List[Float32](length=w * h, fill=Float32(0.1))
    for py in range(h):
        for px in range(w):
            var idx = py * w + px
            alb.pixels[idx] = UInt32(0xFF708090)
            heights[idx] = Float32(((px * 7 + py * 13) % 31)) / Float32(31.0)
            roughs[idx] = Float32(0.25) + Float32(0.5) * heights[idx]
    var p_ser = bake_periodic_pbr_maps(alb, heights, roughs, metals, material_id="parity_test")
    var p_par = bake_periodic_pbr_maps_parallel(alb, heights, roughs, metals, material_id="parity_test")
    assert_equal(len(p_ser.normal.pixels), len(p_par.normal.pixels))
    for i in range(w * h):
        assert_equal(p_ser.normal.pixels[i], p_par.normal.pixels[i])
        assert_equal(p_ser.bent_normal.pixels[i], p_par.bent_normal.pixels[i])
        assert_equal(p_ser.aux.pixels[i], p_par.aux.pixels[i])
        assert_equal(p_ser.orm.pixels[i], p_par.orm.pixels[i])
    assert_true(abs(p_ser.mean_ao - p_par.mean_ao) < Float32(1.0e-5))
    assert_true(abs(p_ser.mean_roughness_after_aa - p_par.mean_roughness_after_aa) < Float32(1.0e-5))


def test_v16f_draco_encode_glb_extras_and_watcher_poll() raises:
    # 1. #065 Pure-Mojo `encode_draco_mesh` -> `decode_draco_mesh` round-trip + KHR_draco_mesh_compression GLB
    var sph = sphere(Float32(1.25), 12, True)
    var vc = sph.vertex_count()
    assert_true(vc >= 30 and len(sph.indices) >= 60)
    sph.colors = List[UInt8](capacity=vc * 4)
    for vi in range(vc):
        sph.colors.append(UInt8((vi * 17) & 255))
        sph.colors.append(UInt8((vi * 31 + 40) & 255))
        sph.colors.append(UInt8((vi * 53 + 80) & 255))
        sph.colors.append(UInt8(255))

    # Default `encode_draco_mesh` now uses Edgebreaker (`use_edgebreaker=True`, #065);
    # test both default Edgebreaker AND explicit Sequential exact-order round-trips.
    var drc_eb = encode_draco_mesh(sph, pos_bits=14, norm_bits=10, uv_bits=12)
    assert_true(len(drc_eb) > 20, "Default Edgebreaker Draco bitstream must be non-empty")
    var drc_eb_raw = decode_draco_raw(drc_eb)
    assert_true(drc_eb_raw[0] and drc_eb_raw[1].encoder_method == DRACO_MESH_EDGEBREAKER)
    var drc_eb_dec = decode_draco_mesh(drc_eb)
    assert_true(drc_eb_dec[0] and len(drc_eb_dec[1].indices) == len(sph.indices))

    var drc = encode_draco_mesh(sph, pos_bits=14, norm_bits=10, uv_bits=12, use_edgebreaker=False)
    assert_true(len(drc) > 20, "Draco bitstream must be non-empty")
    assert_equal(Int(drc[0]), 0x44)  # 'D'
    assert_equal(Int(drc[1]), 0x52)  # 'R'
    assert_equal(Int(drc[2]), 0x41)  # 'A'
    assert_equal(Int(drc[3]), 0x43)  # 'C'
    assert_equal(Int(drc[4]), 0x4F)  # 'O'
    var raw_sz = vc * (12 + 12 + 8 + 4) + len(sph.indices) * 4
    assert_true(len(drc) < raw_sz, "Draco bitstream must compress smaller than raw vertex+index buffer")

    var dec_res = decode_draco_mesh(drc)
    assert_true(dec_res[0], "decode_draco_mesh must decode Pure-Mojo Draco bitstream")
    ref dm = dec_res[1]
    assert_equal(dm.vertex_count(), vc)
    assert_equal(len(dm.indices), len(sph.indices))
    for ii in range(len(sph.indices)):
        assert_equal(dm.indices[ii], sph.indices[ii])
    var max_pos_err = Float32(0.0)
    for vi in range(vc * 3):
        var err = abs(dm.positions[vi] - sph.positions[vi])
        if err > max_pos_err:
            max_pos_err = err
    assert_true(max_pos_err < Float32(0.002), "Draco 14-bit position quantization error must stay < 2 mm")
    assert_equal(len(dm.normals), vc * 3)
    assert_equal(len(dm.texcoords), vc * 2)
    assert_equal(len(dm.colors), vc * 4)
    for ci in range(vc * 4):
        assert_equal(dm.colors[ci], sph.colors[ci])

    # GLB KHR_draco_mesh_compression round-trip via `encode_native_glb_draco` -> `parse_native_glb`
    var draco_mdl = NativeModel()
    draco_mdl.meshes.append(sph.copy())
    var drc_glb = encode_native_glb_draco(draco_mdl)
    assert_true(len(drc_glb) > 64)
    var djlen = (
        Int(drc_glb[12])
        | (Int(drc_glb[13]) << 8)
        | (Int(drc_glb[14]) << 16)
        | (Int(drc_glb[15]) << 24)
    )
    var djbytes = List[UInt8](capacity=djlen)
    for bi in range(djlen):
        djbytes.append(drc_glb[20 + bi])
    var djson = String(unsafe_from_utf8=djbytes)
    assert_true(djson.find("KHR_draco_mesh_compression").or_else(-1) >= 0)
    var rt_draco = parse_native_glb(drc_glb)
    assert_equal(len(rt_draco.meshes), 1)
    # #065 v20-F: Edgebreaker is now default (seam-aware corner splitting yields >= vc vertices)
    assert_true(rt_draco.meshes[0].vertex_count() >= vc)
    assert_equal(len(rt_draco.meshes[0].indices), len(sph.indices))
    var drc_seq_glb = encode_native_glb_draco(draco_mdl, edgebreaker=False)
    var rt_draco_seq = parse_native_glb(drc_seq_glb)
    assert_equal(len(rt_draco_seq.meshes), 1)
    assert_equal(rt_draco_seq.meshes[0].vertex_count(), vc)
    assert_equal(len(rt_draco_seq.meshes[0].indices), len(sph.indices))

    # 2. #064 NativeModel.{cameras,lights,material_variants} + NativeMesh.morph_tangents GLB round-trip
    var full_mdl = NativeModel()
    var bm = box(Float32(1.0), Float32(1.0), Float32(1.0))
    var bvc = bm.vertex_count()
    bm.morph_count = 1
    bm.morph_names.append("Twist")
    bm.morph_positions = List[Float32](length=bvc * 3, fill=Float32(0.05))
    bm.morph_normals = List[Float32](length=bvc * 3, fill=Float32(0.0))
    bm.morph_tangents = List[Float32](capacity=bvc * 3)
    for _ in range(bvc):
        bm.morph_tangents.append(Float32(0.125))
        bm.morph_tangents.append(Float32(-0.25))
        bm.morph_tangents.append(Float32(0.0625))
    full_mdl.meshes.append(bm^)
    var n_root = NativeNode()
    n_root.name = "HeroMesh"
    n_root.mesh = 0
    var n_cam = NativeNode()
    n_cam.name = "MainCam"
    var n_light = NativeNode()
    n_light.name = "KeyLight"
    full_mdl.nodes.append(n_root^)
    full_mdl.nodes.append(n_cam^)
    full_mdl.nodes.append(n_light^)
    full_mdl.cameras.append(
        NativeCamera(
            name="MainCam",
            node_index=1,
            is_perspective=True,
            yfov=Float32(0.85),
            aspect_ratio=Float32(1.777),
            znear=Float32(0.05),
            zfar=Float32(500.0),
        )
    )
    full_mdl.lights.append(
        NativeLight(
            name="KeyLight",
            node_index=2,
            kind="spot",
            color=Vec3(1.0, 0.9, 0.7),
            intensity=Float32(12.5),
            range=Float32(30.0),
            inner_cone_angle=Float32(0.2),
            outer_cone_angle=Float32(0.6),
        )
    )
    full_mdl.material_variants.append("Daylight")
    full_mdl.material_variants.append("Twilight")

    var full_glb = encode_native_glb(full_mdl)
    assert_true(len(full_glb) > 128)
    var rt_full = parse_native_glb(full_glb)
    assert_equal(len(rt_full.cameras), 1)
    assert_equal(rt_full.cameras[0].name, "MainCam")
    assert_equal(rt_full.cameras[0].node_index, 1)
    assert_true(abs(rt_full.cameras[0].yfov - Float32(0.85)) < Float32(0.001))
    assert_equal(len(rt_full.lights), 1)
    assert_equal(rt_full.lights[0].name, "KeyLight")
    assert_equal(rt_full.lights[0].kind, "spot")
    assert_equal(rt_full.lights[0].node_index, 2)
    assert_true(abs(rt_full.lights[0].intensity - Float32(12.5)) < Float32(0.01))
    assert_equal(len(rt_full.material_variants), 2)
    assert_equal(rt_full.material_variants[0], "Daylight")
    assert_equal(rt_full.material_variants[1], "Twilight")
    assert_equal(len(rt_full.meshes), 1)
    assert_equal(rt_full.meshes[0].morph_count, 1)
    assert_equal(len(rt_full.meshes[0].morph_tangents), bvc * 3)
    assert_true(abs(rt_full.meshes[0].morph_tangents[0] - Float32(0.125)) < Float32(1.0e-4))
    assert_true(abs(rt_full.meshes[0].morph_tangents[1] - Float32(-0.25)) < Float32(1.0e-4))

    # 3. #068 AssetServer Pure-Mojo recursive `file_stamp` polling fallback when `watcher.fd < 0`
    var poll_root = "/tmp/flint_v16f_poll_" + String(external_call["getpid", Int32]())
    _ = make_dirs(poll_root + "/props")
    var prop_path = poll_root + "/props/crate.glb"
    assert_true(write_bytes(prop_path, full_glb))

    var psrv = AssetServer(enable_watcher=True)
    if psrv.watcher.fd >= 0:
        close_fd(Int(psrv.watcher.fd))
        psrv.watcher.fd = -1
    psrv.watcher.enabled = True
    _ = psrv.watch_loose_directory(poll_root)
    var h_prop = psrv.load_mesh("props/crate.glb")
    assert_true(psrv.meshes.is_loaded(h_prop))

    # Mutate file size + content on disk so mtime/size stamp changes unambiguously
    var full_mdl2 = NativeModel()
    var b2 = sphere(Float32(0.9), 8, True)
    b2.material_name = "UpdatedCrateMat"
    full_mdl2.meshes.append(b2^)
    var full_glb2 = encode_native_glb(full_mdl2)
    assert_true(len(full_glb2) != len(full_glb))
    assert_true(write_bytes(prop_path, full_glb2))

    _ = psrv.tick()  # enqueues debounced snapshot diff (#068)
    psrv.watcher.last_event_at -= 1.0  # fast-forward past QUIET_SECONDS debounce window
    var reloaded_n = psrv.tick()
    assert_true(psrv.poll_fallback_scans >= 1, "AssetServer polling fallback must run when watcher.fd < 0")
    assert_true(reloaded_n >= 1 and psrv.hot_reloads_applied >= 1, "Polling fallback must hot-reload modified loose .glb")
    var reloaded_ptr = psrv.meshes.get_ptr(h_prop)
    assert_true(Bool(reloaded_ptr))
    assert_true(len(reloaded_ptr.value()[unsafe_offset=0].materials) >= 1, "reloaded mesh must retain FLMAT materials")
    _ = remove_file(prop_path)
    _ = remove_file(prop_path + ".flmeta")


def test_v17f_edgebreaker_skin_morph_draco_and_dep_graph_aliases() raises:
    # 1. #065 Edgebreaker connectivity + JOINTS_0/WEIGHTS_0 skinning + morph target Draco round-trip
    # Build a clean closed manifold tetrahedron + multi-component box with skinning & morph targets
    var tet = NativeMesh()
    tet.positions = [
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    tet.normals = [
        Float32(-0.577), Float32(-0.577), Float32(-0.577),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    tet.texcoords = [
        Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(1.0),
        Float32(1.0), Float32(1.0),
    ]
    tet.indices = [
        0, 2, 1,
        0, 1, 3,
        1, 2, 3,
        2, 0, 3,
    ]
    tet.joints = [
        UInt16(0), UInt16(1), UInt16(0), UInt16(0),
        UInt16(1), UInt16(2), UInt16(0), UInt16(0),
        UInt16(2), UInt16(3), UInt16(0), UInt16(0),
        UInt16(3), UInt16(0), UInt16(0), UInt16(0),
    ]
    tet.weights = [
        Float32(0.75), Float32(0.25), Float32(0.0), Float32(0.0),
        Float32(0.60), Float32(0.40), Float32(0.0), Float32(0.0),
        Float32(0.80), Float32(0.20), Float32(0.0), Float32(0.0),
        Float32(0.50), Float32(0.50), Float32(0.0), Float32(0.0),
    ]
    tet.morph_count = 1
    tet.morph_positions = [
        Float32(0.0), Float32(0.1), Float32(0.0),
        Float32(0.2), Float32(0.0), Float32(-0.1),
        Float32(-0.1), Float32(0.3), Float32(0.0),
        Float32(0.0), Float32(-0.2), Float32(0.25),
    ]
    tet.morph_normals = [
        Float32(0.0), Float32(0.05), Float32(0.0),
        Float32(0.05), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.05), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.05),
    ]

    var eb_bytes = encode_draco_mesh(tet, pos_bits=14, norm_bits=10, uv_bits=12, use_edgebreaker=True)
    assert_true(len(eb_bytes) > 20)
    var eb_raw = decode_draco_raw(eb_bytes)
    assert_true(eb_raw[0], "Edgebreaker Draco bitstream must decode cleanly")
    assert_equal(eb_raw[1].encoder_method, DRACO_MESH_EDGEBREAKER, "must encode with DRACO_MESH_EDGEBREAKER")
    var eb_dec = decode_draco_mesh(eb_bytes)
    assert_true(eb_dec[0], "decode_draco_mesh must decode Edgebreaker skinned+morph mesh")
    ref dm = eb_dec[1]
    assert_equal(dm.vertex_count(), 4)
    assert_equal(len(dm.indices), 12)
    assert_equal(len(dm.joints), 16)
    assert_equal(len(dm.weights), 16)
    assert_equal(dm.morph_count, 1)
    assert_equal(len(dm.morph_positions), 12)
    assert_equal(len(dm.morph_normals), 12)
    # Match each decoded vertex back to original vertex by position and verify exact joints/weights/morphs!
    for dv in range(4):
        var dp = Vec3(dm.positions[dv * 3], dm.positions[dv * 3 + 1], dm.positions[dv * 3 + 2])
        var matched = -1
        for ov in range(4):
            var op = Vec3(tet.positions[ov * 3], tet.positions[ov * 3 + 1], tet.positions[ov * 3 + 2])
            if (dp - op).length() < Float32(0.002):
                matched = ov
                break
        assert_true(matched >= 0, "every Edgebreaker vertex must match an original position")
        for c4 in range(4):
            assert_equal(dm.joints[dv * 4 + c4], tet.joints[matched * 4 + c4])
            assert_true(abs(dm.weights[dv * 4 + c4] - tet.weights[matched * 4 + c4]) < Float32(0.002))
        for c3 in range(3):
            assert_true(abs(dm.morph_positions[dv * 3 + c3] - tet.morph_positions[matched * 3 + c3]) < Float32(0.002))
            assert_true(abs(dm.morph_normals[dv * 3 + c3] - tet.morph_normals[matched * 3 + c3]) < Float32(0.002))

    # Multi-component manifold box with Edgebreaker + GLB skinned Draco round-trip
    var b = box(Float32(1.0), Float32(1.0), Float32(1.0))
    var bvc = b.vertex_count()
    b.joints = List[UInt16](capacity=bvc * 4)
    b.weights = List[Float32](capacity=bvc * 4)
    for vi in range(bvc):
        b.joints.append(UInt16(vi & 3)); b.joints.append(UInt16(0)); b.joints.append(UInt16(0)); b.joints.append(UInt16(0))
        b.weights.append(Float32(1.0)); b.weights.append(Float32(0.0)); b.weights.append(Float32(0.0)); b.weights.append(Float32(0.0))
    var box_eb = encode_draco_mesh(b, use_edgebreaker=True)
    var box_raw = decode_draco_raw(box_eb)
    assert_true(box_raw[0] and box_raw[1].encoder_method == DRACO_MESH_EDGEBREAKER)
    var skin_mdl = NativeModel()
    skin_mdl.meshes.append(b.copy())
    var skin_glb = encode_native_glb_draco(skin_mdl, edgebreaker=True)
    assert_true(len(skin_glb) > 64)
    var rt_skin = parse_native_glb(skin_glb)
    assert_equal(len(rt_skin.meshes), 1)
    var rt_vc = rt_skin.meshes[0].vertex_count()
    assert_true(rt_vc >= bvc and rt_vc == len(rt_skin.meshes[0].indices))
    assert_equal(len(rt_skin.meshes[0].joints), rt_vc * 4)
    assert_equal(len(rt_skin.meshes[0].weights), rt_vc * 4)

    # 2. #068 AssetDepGraph internal `assets/` prefix alias normalization across multi-hop transitive chains
    var dg = AssetDepGraph()
    # Mix `assets/` and bare paths across a 3-hop chain: tex.png <- assets/mat.flmat <- prefab.flprefab <- assets/scene.flscn
    dg.add_edge("assets/materials/hero.flmat", "textures/albedo.png")
    dg.add_edge("prefabs/hero.flprefab", "materials/hero.flmat")
    dg.add_edge("assets/scenes/level1.flscn", "assets/prefabs/hero.flprefab")

    var deps_pref = dg.dependencies_of("materials/hero.flmat")
    var deps_with = dg.dependencies_of("assets/materials/hero.flmat")
    assert_equal(len(deps_pref), 1)
    assert_equal(len(deps_with), 1)
    assert_equal(deps_pref[0], "textures/albedo.png")
    assert_equal(deps_with[0], "textures/albedo.png")

    var rev_bare = dg.dependents_of("textures/albedo.png")
    var rev_pref = dg.dependents_of("assets/textures/albedo.png")
    assert_equal(len(rev_bare), 3, "multi-hop transitive dependents must bridge mixed assets/ prefixes")
    assert_equal(len(rev_pref), 3, "dependents_of with assets/ prefix must match bare query identically")
    dg.clear_asset("materials/hero.flmat")
    assert_equal(len(dg.dependents_of("assets/textures/albedo.png")), 0, "clear_asset must normalize assets/ prefix")


def _v18f_make_uastc_solid_block(r: Int, g: Int, b: Int, a: Int) -> List[UInt8]:
    var lo: UInt64 = (
        UInt64(0x17)
        | (UInt64(r & 0xFF) << 5)
        | (UInt64(g & 0xFF) << 13)
        | (UInt64(b & 0xFF) << 21)
        | (UInt64(a & 0xFF) << 29)
    )
    var blk = List[UInt8](length=16, fill=UInt8(0))
    for i in range(8):
        blk[i] = UInt8((lo >> UInt64(i * 8)) & UInt64(0xFF))
    return blk^


def test_v18f_live_ktx2_bc7_parallel_cooker_and_glb() raises:
    # 1. #066 Platform- and capability-aware KTX2_TARGET_* selector
    assert_equal(default_ktx2_gpu_target(), KTX2_TARGET_BC7)
    assert_equal(select_ktx2_gpu_target(supports_bc=True, supports_astc=True), KTX2_TARGET_BC7)
    assert_equal(select_ktx2_gpu_target(supports_bc=False, supports_astc=True), KTX2_TARGET_ASTC_4X4)
    assert_equal(select_ktx2_gpu_target(supports_bc=False, supports_astc=False, supports_etc2=True), KTX2_TARGET_ETC2)
    assert_equal(select_ktx2_gpu_target(supports_bc=False, supports_astc=False, supports_etc2=False), KTX2_TARGET_RGBA8)
    assert_equal(select_ktx2_gpu_target(supports_bc=True, supports_astc=True, target_hint="mobile"), KTX2_TARGET_ASTC_4X4)
    assert_equal(select_ktx2_gpu_target(supports_bc=True, target_hint="etc2"), KTX2_TARGET_ETC2)

    # 2. #066 Live parallel KTX2 UASTC -> BC7 cooking via cooker_v2 (auto-pool + explicit JobPool)
    var uastc_mip = List[UInt8]()
    var blk = _v18f_make_uastc_solid_block(200, 120, 40, 255)
    for _ in range(16):  # 16x16 = 4x4 blocks
        for b in blk:
            uastc_mip.append(b)
    var mips = List[List[UInt8]]()
    mips.append(uastc_mip^)
    var ktx2_bytes = encode_ktx2_gpu(
        0, 16, 16, mips, dfd_color_model=DFD_MODEL_UASTC, dfd_transfer=DFD_TRANSFER_SRGB
    )
    var meta = AssetMeta()
    meta.uuid = AssetUuid(UInt64(0x18F06601), UInt64(1))
    var b_auto = cook_png_texture_bundle(ktx2_bytes, meta, "textures/uastc_albedo.ktx2", allow_auto_pool=True)
    assert_true(b_auto.valid and len(b_auto.chunks) >= 1, "auto-pool KTX2 cook must succeed")

    var pool = JobPool()
    assert_true(pool.allocate() and pool.start(2))
    var b_pool = cook_png_texture_bundle_with_pool(ktx2_bytes, meta, "textures/uastc_albedo.ktx2", pool)
    assert_true(b_pool.valid and len(b_pool.chunks) >= 1, "explicit JobPool KTX2 cook must succeed")
    assert_equal(len(b_auto.chunks[0].raw_payload), len(b_pool.chunks[0].raw_payload))

    # Also exercise PNG -> encode_bc7_rgba_simd + JobPool live path in cooker_v2
    var px16 = List[UInt32](length=16 * 16, fill=UInt32(0xFFC88C50))
    var png_bytes = encode_png(px16, 16, 16)
    var png_meta = AssetMeta()
    png_meta.uuid = AssetUuid(UInt64(0x18F06602), UInt64(2))
    var b_png = cook_png_texture_bundle_with_pool(png_bytes, png_meta, "textures/brick.png", pool)
    assert_true(b_png.valid and len(b_png.chunks) >= 1, "PNG -> encode_bc7_rgba_simd + JobPool cook must succeed")

    # 3. #066 Live GLB KTX2 parallel decode via parse_native_glb & parse_native_glb_with_pool (BC7 + ASTC)
    var mdl = NativeModel()
    mdl.meshes.append(box(Float32(1.0), Float32(1.0), Float32(1.0)))
    var ktex = NativeTexture()
    ktex.encoded = ktx2_bytes.copy()
    ktex.mime = "image/ktx2"
    mdl.textures.append(ktex^)
    var glb_bytes = encode_native_glb(mdl)
    assert_true(len(glb_bytes) > 64)

    var rt_auto = parse_native_glb(glb_bytes)
    assert_equal(len(rt_auto.textures), 1)
    assert_equal(rt_auto.textures[0].width, 16)
    assert_equal(rt_auto.textures[0].height, 16)
    assert_equal(rt_auto.textures[0].gpu_vk_format, VK_FORMAT_BC7_SRGB)
    assert_equal(len(rt_auto.textures[0].gpu_mips), 1)
    assert_equal(len(rt_auto.textures[0].gpu_mips[0]), 16 * 16)

    var rt_astc = parse_native_glb_with_pool(glb_bytes, pool, ktx2_target=KTX2_TARGET_ASTC_4X4)
    assert_equal(len(rt_astc.textures), 1)
    assert_equal(rt_astc.textures[0].gpu_vk_format, VK_FORMAT_ASTC_4x4_SRGB_BLOCK)
    assert_equal(len(rt_astc.textures[0].gpu_mips), 1)
    pool.stop()


def test_v19f_draco_parallelogram_octa_seams_morph_glb_and_watcher_dep_graph() raises:
    # 1. #065 Seam-aware Edgebreaker (`n_ad = 1`) + Parallelogram prediction + Canonicalized Octahedron normals
    var cube = box(Float32(1.0), Float32(1.0), Float32(1.0))
    var cube_seq = encode_draco_mesh(cube, pos_bits=14, norm_bits=10, uv_bits=12, use_edgebreaker=False)
    var cube_eb = encode_draco_mesh(cube, pos_bits=14, norm_bits=10, uv_bits=12, use_edgebreaker=True)
    assert_true(len(cube_eb) > 20 and len(cube_eb) < len(cube_seq), "seam-aware Edgebreaker + parallelogram + octa normals must beat sequential size")

    var raw_cube = decode_draco_raw(cube_eb)
    assert_true(raw_cube[0], "seam-aware Edgebreaker cube bitstream must decode")
    assert_equal(raw_cube[1].encoder_method, DRACO_MESH_EDGEBREAKER)
    assert_equal(raw_cube[1].attributes[0].num_entries, 8, "hard-edge cube must weld 24 split corners into 8 unique positions")
    assert_equal(len(raw_cube[1].attributes[1].corner_to_value), 36, "normal attribute must use n_ad=1 seam corner table")
    assert_equal(raw_cube[1].attributes[1].num_entries, 24, "normal seam table must preserve 24 split face corners")

    var dec_cube = decode_draco_mesh(cube_eb)
    assert_true(dec_cube[0])
    ref dc = dec_cube[1]
    assert_equal(len(dc.indices), 36)
    # Every decoded corner must match an original cube corner in position, canonicalized octahedron normal, and UV
    for ci in range(36):
        var dv = dc.indices[ci]
        var dp = Vec3(dc.positions[dv * 3], dc.positions[dv * 3 + 1], dc.positions[dv * 3 + 2])
        var dn = Vec3(dc.normals[dv * 3], dc.normals[dv * 3 + 1], dc.normals[dv * 3 + 2])
        var du = dc.texcoords[dv * 2]
        var dv_uv = dc.texcoords[dv * 2 + 1]
        var found = False
        for ov in range(cube.vertex_count()):
            var op = Vec3(cube.positions[ov * 3], cube.positions[ov * 3 + 1], cube.positions[ov * 3 + 2])
            var on = Vec3(cube.normals[ov * 3], cube.normals[ov * 3 + 1], cube.normals[ov * 3 + 2])
            var ou = cube.texcoords[ov * 2]
            var ov_uv = cube.texcoords[ov * 2 + 1]
            if (
                (dp - op).length() < Float32(0.002)
                and dp.length() > Float32(0.1)
                and (dn.x * on.x + dn.y * on.y + dn.z * on.z) > Float32(0.995)
                and abs(du - ou) < Float32(0.002)
                and abs(dv_uv - ov_uv) < Float32(0.002)
            ):
                found = True
                break
        assert_true(found, "every seam-aware Edgebreaker + octa-normal corner must match original cube vertex")

    # UV-seamed smooth sphere with Edgebreaker + parallelogram + octahedron normals
    var sp = sphere(Float32(1.0), 8, True)
    var sp_eb = encode_draco_mesh(sp, pos_bits=14, norm_bits=10, uv_bits=12, use_edgebreaker=True)
    var sp_raw = decode_draco_raw(sp_eb)
    assert_true(sp_raw[0] and sp_raw[1].encoder_method == DRACO_MESH_EDGEBREAKER)
    assert_true(sp_raw[1].attributes[0].num_entries < sp.vertex_count(), "UV-seamed sphere must weld duplicate seam positions")
    var sp_dec = decode_draco_mesh(sp_eb)
    assert_true(sp_dec[0] and len(sp_dec[1].indices) == len(sp.indices))

    # Seam-aware Edgebreaker WITH Draco-embedded morph targets on hard-edge cube
    var cube_m = box(Float32(1.0), Float32(1.0), Float32(1.0))
    var cm_vc = cube_m.vertex_count()
    cube_m.morph_count = 1
    cube_m.morph_positions = List[Float32](capacity=cm_vc * 3)
    for vi in range(cm_vc):
        cube_m.morph_positions.append(cube_m.positions[vi * 3] * Float32(0.2))
        cube_m.morph_positions.append(cube_m.positions[vi * 3 + 1] * Float32(0.3))
        cube_m.morph_positions.append(cube_m.positions[vi * 3 + 2] * Float32(-0.1))
    var cm_eb = encode_draco_mesh(cube_m, use_edgebreaker=True)
    var cm_dec = decode_draco_mesh(cm_eb)
    assert_true(cm_dec[0] and cm_dec[1].morph_count == 1)
    assert_equal(len(cm_dec[1].morph_positions), cm_dec[1].vertex_count() * 3)
    for vi in range(cm_dec[1].vertex_count()):
        var px = cm_dec[1].positions[vi * 3]
        var py = cm_dec[1].positions[vi * 3 + 1]
        var pz = cm_dec[1].positions[vi * 3 + 2]
        assert_true(abs(cm_dec[1].morph_positions[vi * 3] - px * Float32(0.2)) < Float32(0.004))
        assert_true(abs(cm_dec[1].morph_positions[vi * 3 + 1] - py * Float32(0.3)) < Float32(0.004))
        assert_true(abs(cm_dec[1].morph_positions[vi * 3 + 2] - pz * Float32(-0.1)) < Float32(0.004))

    # 2. #065 glb_writer Edgebreaker WITH glTF morph targets (morph_count > 0 no longer forces sequential!)
    var tet = NativeMesh()
    tet.positions = [
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    tet.normals = [
        Float32(-0.57735), Float32(-0.57735), Float32(-0.57735),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    tet.texcoords = [
        Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(1.0),
        Float32(1.0), Float32(1.0),
    ]
    tet.indices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]
    tet.morph_count = 1
    tet.morph_positions = [
        Float32(0.1), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.2), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.3),
        Float32(-0.2), Float32(0.1), Float32(-0.1),
    ]
    tet.morph_normals = [
        Float32(0.01), Float32(0.02), Float32(0.03),
        Float32(0.04), Float32(0.05), Float32(0.06),
        Float32(0.07), Float32(0.08), Float32(0.09),
        Float32(0.10), Float32(0.11), Float32(0.12),
    ]
    var tet_enc_res = encode_draco_mesh_with_remap(tet, use_edgebreaker=True, allow_seams=False)
    assert_equal(len(tet_enc_res[1]), 4)
    var tet_raw = decode_draco_raw(tet_enc_res[0])
    assert_true(tet_raw[0] and tet_raw[1].encoder_method == DRACO_MESH_EDGEBREAKER)

    var morph_mdl = NativeModel()
    morph_mdl.meshes.append(tet.copy())
    var morph_glb = encode_native_glb_draco(morph_mdl, edgebreaker=True)
    assert_true(len(morph_glb) > 64)
    var rt_morph = parse_native_glb(morph_glb)
    assert_equal(len(rt_morph.meshes), 1)
    ref rm = rt_morph.meshes[0]
    assert_equal(rm.vertex_count(), 4)
    assert_equal(rm.morph_count, 1)
    assert_equal(len(rm.morph_positions), 12)
    assert_equal(len(rm.morph_normals), 12)
    for dv in range(4):
        var dp = Vec3(rm.positions[dv * 3], rm.positions[dv * 3 + 1], rm.positions[dv * 3 + 2])
        var matched = -1
        for ov in range(4):
            var op = Vec3(tet.positions[ov * 3], tet.positions[ov * 3 + 1], tet.positions[ov * 3 + 2])
            if (dp - op).length() < Float32(0.002):
                matched = ov
                break
        assert_true(matched >= 0)
        for c3 in range(3):
            assert_true(
                abs(rm.morph_positions[dv * 3 + c3] - tet.morph_positions[matched * 3 + c3]) < Float32(0.002),
                "glb_writer must remap glTF morph_positions through Draco Edgebreaker vertex order",
            )
            assert_true(
                abs(rm.morph_normals[dv * 3 + c3] - tet.morph_normals[matched * 3 + c3]) < Float32(0.002),
                "glb_writer must remap glTF morph_normals through Draco Edgebreaker vertex order",
            )

    # 3. #068 Throttled `AssetWatcher.poll_throttled(now_sec)` (0.25s) & auto-persistent `dep_graph.save_bin`
    var wroot = "/tmp/flint_v19f_watch_" + String(external_call["getpid", Int32]())
    _ = make_dirs(wroot + "/sub")
    var wpath = wroot + "/sub/rock.glb"
    var m_a = NativeModel()
    m_a.meshes.append(box(Float32(1.0), Float32(1.0), Float32(1.0)))
    var glb_a = encode_native_glb(m_a)
    assert_true(write_bytes(wpath, glb_a))

    var w = AssetWatcher()
    if w.fd >= 0:
        close_fd(Int(w.fd))
        w.fd = -1
    w.enabled = True
    w.extensions.append(".glb")
    _ = w.watch_recursive(wroot)
    var p0 = w.poll_throttled(10.0)
    assert_equal(len(p0[0]), 0)
    assert_equal(len(p0[1]), 0)
    assert_equal(w.snapshot_scans, 1)

    var m_b = NativeModel()
    m_b.meshes.append(sphere(Float32(1.0), 8, True))
    var glb_b = encode_native_glb(m_b)
    assert_true(len(glb_b) != len(glb_a))
    assert_true(write_bytes(wpath, glb_b))

    # Within 0.25s window -> throttled (no scan, no events yet)
    var p1 = w.poll_throttled(10.10)
    assert_equal(len(p1[0]), 0)
    assert_equal(len(p1[1]), 0)
    assert_equal(w.snapshot_scans, 1, "poll_throttled must skip disk scan inside 0.25s window")
    # Past 0.25s window -> scans and enqueues modified file for debounce; drains after QUIET_SECONDS (0.15s)
    var ev_mod0 = w.poll_throttled(10.30)
    assert_equal(w.snapshot_scans, 2)
    assert_equal(len(ev_mod0[0]), 0, "poll_throttled must debounce non-inotify edits over QUIET_SECONDS")
    var ev_mod = w.poll_throttled(10.50)
    assert_equal(len(ev_mod[0]), 1)
    assert_equal(ev_mod[0][0], "sub/rock.glb")
    # Delete file -> detected after next 0.25s interval and drained after QUIET_SECONDS!
    _ = remove_file(wpath)
    var ev_del0 = w.poll_throttled(10.80)
    assert_equal(w.snapshot_scans, 3)
    assert_equal(len(ev_del0[1]), 0, "poll_throttled must debounce non-inotify deletes over QUIET_SECONDS")
    var ev_del = w.poll_throttled(11.00)
    assert_equal(len(ev_del[1]), 1)
    assert_equal(ev_del[1][0], "sub/rock.glb")

    # AssetServer live reload auto-persists `dep_graph.save_bin`
    var cook_dir = wroot + "/cook_cache"
    var dg_path = cook_dir + "/dep_graph.bin"
    _ = make_dirs(cook_dir)
    _ = remove_file(dg_path)
    assert_true(write_bytes(wpath, glb_a))
    var srv = AssetServer(enable_watcher=True)
    if srv.watcher.fd >= 0:
        close_fd(Int(srv.watcher.fd))
        srv.watcher.fd = -1
    srv.watcher.enabled = True
    srv.set_cook_cache_dir(cook_dir)
    _ = srv.watch_loose_directory(wroot)
    var h_rock = srv.load_mesh("sub/rock.glb")
    assert_true(srv.meshes.is_loaded(h_rock))
    srv.dep_graph.add_edge("scenes/cave.flscn", "sub/rock.glb")
    assert_true(write_bytes(wpath, glb_b))
    _ = srv.tick()  # enqueues debounced snapshot diff
    srv.watcher.last_event_at -= 1.0  # fast-forward past QUIET_SECONDS debounce window
    var n_rel = srv.tick()
    assert_true(n_rel >= 1, "AssetServer live reload must trigger through AssetWatcher.poll_throttled")
    assert_true(srv.dep_graph_saves >= 1, "AssetServer must auto-persist dep_graph.save_bin on live reload")
    var reloaded_dg = AssetDepGraph.load_bin(dg_path)
    assert_equal(len(reloaded_dg.dependencies_of("scenes/cave.flscn")), 1)
    assert_equal(reloaded_dg.dependencies_of("scenes/cave.flscn")[0], "sub/rock.glb")
    _ = remove_file(wpath)
    _ = remove_file(wpath + ".flmeta")
    _ = remove_file(dg_path)


def test_v20f_bulk_cook_cache_incremental_flpk_and_edgebreaker_default() raises:
    # 1. #065 Default `draco_edgebreaker=True` in `encode_native_glb` & `encode_native_glb_draco`
    var bm = box(Float32(1.0), Float32(1.0), Float32(1.0))
    var bvc = bm.vertex_count()
    var eb_mdl = NativeModel()
    eb_mdl.meshes.append(bm.copy())
    var default_drc_glb = encode_native_glb_draco(eb_mdl)
    var default_gen_glb = encode_native_glb(eb_mdl, compress_draco=True)
    assert_true(len(default_drc_glb) > 64 and len(default_gen_glb) > 64)
    # Locate the raw "DRACO" magic inside the GLB binary chunk and verify Edgebreaker is active by default!
    var found_eb_drc = False
    for i in range(20, len(default_drc_glb) - 10):
        if (
            default_drc_glb[i] == UInt8(68)
            and default_drc_glb[i + 1] == UInt8(82)
            and default_drc_glb[i + 2] == UInt8(65)
            and default_drc_glb[i + 3] == UInt8(67)
            and default_drc_glb[i + 4] == UInt8(79)
        ):
            # Draco header byte [8] is encoder_method (1 = DRACO_MESH_EDGEBREAKER)
            if Int(default_drc_glb[i + 8]) == DRACO_MESH_EDGEBREAKER:
                found_eb_drc = True
                break
    assert_true(found_eb_drc, "encode_native_glb_draco must default to DRACO_MESH_EDGEBREAKER (#065)")
    var found_eb_gen = False
    for i in range(20, len(default_gen_glb) - 10):
        if (
            default_gen_glb[i] == UInt8(68)
            and default_gen_glb[i + 1] == UInt8(82)
            and default_gen_glb[i + 2] == UInt8(65)
            and default_gen_glb[i + 3] == UInt8(67)
            and default_gen_glb[i + 4] == UInt8(79)
        ):
            if Int(default_gen_glb[i + 8]) == DRACO_MESH_EDGEBREAKER:
                found_eb_gen = True
                break
    assert_true(found_eb_gen, "encode_native_glb(compress_draco=True) must default to DRACO_MESH_EDGEBREAKER (#065)")
    var rt_eb = parse_native_glb(default_drc_glb)
    assert_equal(len(rt_eb.meshes), 1)
    assert_true(rt_eb.meshes[0].vertex_count() >= bvc)
    assert_equal(len(rt_eb.meshes[0].indices), len(bm.indices))

    # 2. #068 Bulk-span `_save_bundle_to_cache` / `_load_bundle_from_cache` (72 KiB payload memcpy round-trip)
    var pid_s = String(external_call["getpid", Int32]())
    var root = "/tmp/flint_v20f_cook_" + pid_s
    var src_dir = root + "/assets"
    var cache_dir = root + "/cache"
    var flpk_path = root + "/game.flpk"
    _ = make_dirs(src_dir)
    _ = make_dirs(cache_dir)

    var big_bundle = CookedAssetBundle()
    big_bundle.valid = True
    big_bundle.uuid = AssetUuid.from_path("bulk/payload.bin")
    big_bundle.rel_path = "bulk/payload.bin"
    big_bundle.asset_kind = ASSET_KIND_RAW
    var big_pay = List[UInt8](capacity=73728)
    for i in range(73728):
        big_pay.append(UInt8(((i * 37) ^ (i >> 5) ^ 0xA5) & 0xFF))
    big_bundle.chunks.append(
        FlpkBuildChunk(big_bundle.uuid, big_bundle.rel_path, 0, ASSET_KIND_RAW, big_pay.copy(), CHUNK_COMP_LZ4)
    )
    var bulk_cache_path = cache_dir + "/bulk_test.flcook"
    assert_true(_save_bundle_to_cache(bulk_cache_path, big_bundle))
    var loaded_bundle = _load_bundle_from_cache(bulk_cache_path, "bulk/payload.bin")
    assert_true(loaded_bundle.valid)
    assert_equal(len(loaded_bundle.chunks), 1)
    assert_equal(len(loaded_bundle.chunks[0].raw_payload), 73728)
    for i in range(0, 73728, 257):
        assert_equal(loaded_bundle.chunks[0].raw_payload[i], big_pay[i])
    _ = remove_file(bulk_cache_path)

    # 3. #068 Incremental `.flpk` chunk-copy fast path (`pack_workspace_incremental`) + persisted dep stamps
    var px_a = List[UInt32](length=16 * 16, fill=UInt32(0xFFCC4422))
    var px_b = List[UInt32](length=16 * 16, fill=UInt32(0xFF22CC66))
    var px_b2 = List[UInt32](length=16 * 16, fill=UInt32(0xFF3366FF))
    var png_a = encode_png(px_a, 16, 16)
    var png_b = encode_png(px_b, 16, 16)
    var png_b2 = encode_png(px_b2, 16, 16)
    assert_true(write_bytes(src_dir + "/tex_a.png", png_a))
    assert_true(write_bytes(src_dir + "/tex_b.png", png_b))
    # Enable LZ4 on tex_a so we explicitly prove raw pre-compressed LZ4 slabs are copied without decompress/recompress!
    var meta_a = AssetMeta()
    meta_a.uuid = AssetUuid.from_path("tex_a.png")
    meta_a.asset_kind = ASSET_KIND_TEXTURE
    meta_a.compress_lz4 = True
    meta_a.source_path = "tex_a.png"
    assert_true(write_flmeta(src_dir + "/tex_a.png.flmeta", meta_a))

    # Add a loose `.gltf` referencing external `tri.bin` to verify persisted dependency stamps!
    var tri_bin1 = List[UInt8](length=36, fill=UInt8(0))
    # 3 vertices: (0,0,0), (1,0,0), (0,1,0) as IEEE-754 f32 LE (1.0 = 0x3F800000)
    tri_bin1[15] = UInt8(0x3F); tri_bin1[14] = UInt8(0x80)  # v1.x = 1.0
    tri_bin1[31] = UInt8(0x3F); tri_bin1[30] = UInt8(0x80)  # v2.y = 1.0
    assert_true(write_bytes(src_dir + "/tri.bin", tri_bin1))
    var gltf_txt = String(
        '{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],'
        + '"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],'
        + '"buffers":[{"uri":"tri.bin","byteLength":36}],'
        + '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],'
        + '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",'
        + '"min":[0,0,0],"max":[1,1,0]}]}'
    )
    var gltf_bytes = List[UInt8](capacity=gltf_txt.byte_length())
    for b in gltf_txt.as_bytes():
        gltf_bytes.append(b)
    assert_true(write_bytes(src_dir + "/loose_tri.gltf", gltf_bytes))

    var pool = JobPool()
    assert_true(pool.allocate() and pool.start(2))
    # Cold cook
    var rep1 = cook_workspace(src_dir, flpk_path, pool, cache_dir=cache_dir)
    assert_true(rep1.ok)
    assert_equal(rep1.total_assets, 3)
    assert_equal(rep1.cooked_count, 3)

    # Read baseline payload for tex_a from the initial pack
    var arch1 = FlpkV3MappedArchive.open(flpk_path)
    assert_true(arch1.valid)
    var ta_toc1 = arch1.find_by_path("tex_a.png", 0)
    assert_true(ta_toc1 >= 0)
    var ta_entry1 = arch1.toc_entry(ta_toc1)
    var ta_pay1 = arch1.read_payload_by_toc(ta_toc1, verify_crc=True)
    assert_true(ta_pay1[0] and len(ta_pay1[1]) > 0)
    arch1.close()

    # Unchanged second cook -> 100% cache hit
    var rep2 = cook_workspace(src_dir, flpk_path, pool, cache_dir=cache_dir)
    assert_true(rep2.ok)
    assert_equal(rep2.cooked_count, 0)
    assert_equal(rep2.cache_hits, 3)

    # Edit ONLY `tex_b.png` -> incremental chunk-copy fast path MUST reuse `tex_a.png` & `loose_tri.gltf` slabs!
    assert_true(write_bytes(src_dir + "/tex_b.png", png_b2))
    var rep3 = cook_workspace(src_dir, flpk_path, pool, cache_dir=cache_dir)
    assert_true(rep3.ok)
    assert_true(rep3.used_incremental_pack, "editing 1 of 3 assets must use incremental .flpk chunk-copy fast path (#068)")
    assert_true(rep3.chunks_reused_from_pack >= 2, "unchanged asset chunks must be raw-copied from prior .flpk")
    assert_equal(rep3.cooked_count, 1)

    var arch3 = FlpkV3MappedArchive.open(flpk_path)
    assert_true(arch3.valid, "incrementally packed .flpk must pass full header/TOC/Robin-Hood/CRC64 validation")
    var ta_toc3 = arch3.find_by_path("tex_a.png", 0)
    var tb_toc3 = arch3.find_by_path("tex_b.png", 0)
    var gl_toc3 = arch3.find_by_path("loose_tri.gltf", 0)
    assert_true(ta_toc3 >= 0 and tb_toc3 >= 0 and gl_toc3 >= 0)
    assert_true(arch3.verify_entry_crc64(ta_toc3))
    assert_true(arch3.verify_entry_crc64(tb_toc3))
    assert_true(arch3.verify_entry_crc64(gl_toc3))
    var ta_entry3 = arch3.toc_entry(ta_toc3)
    assert_equal(ta_entry3.payload_crc64, ta_entry1.payload_crc64, "reused compressed slab CRC must match prior archive")
    assert_equal(ta_entry3.compressed_bytes, ta_entry1.compressed_bytes)
    var ta_pay3 = arch3.read_payload_by_toc(ta_toc3, verify_crc=True)
    assert_true(ta_pay3[0] and len(ta_pay3[1]) == len(ta_pay1[1]))
    arch3.close()

    # Edit ONLY external dependency `tri.bin` (without touching `loose_tri.gltf`) -> persisted dep stamp catches it!
    var tri_bin2 = tri_bin1.copy()
    tri_bin2[15] = UInt8(0x40); tri_bin2[14] = UInt8(0x00)  # v1.x = 2.0
    assert_true(write_bytes(src_dir + "/tri.bin", tri_bin2))
    var rep4 = cook_workspace(src_dir, flpk_path, pool, cache_dir=cache_dir)
    assert_true(rep4.ok)
    assert_true(rep4.used_incremental_pack, "external dep edit must re-cook only dependent asset & reuse others")
    assert_equal(rep4.cooked_count, 1)
    assert_true(rep4.chunks_reused_from_pack >= 2)
    var arch4 = FlpkV3MappedArchive.open(flpk_path)
    assert_true(arch4.valid)
    arch4.close()

    # Direct `pack_workspace_incremental` smoke check
    var keep = List[AssetUuid]()
    keep.append(meta_a.uuid)
    var inc_direct = pack_workspace_incremental(flpk_path, keep, List[FlpkBuildChunk]())
    assert_true(inc_direct.ok and inc_direct.reused_chunks >= 1 and inc_direct.fresh_chunks == 0)

    _ = remove_file(src_dir + "/tex_a.png")
    _ = remove_file(src_dir + "/tex_a.png.flmeta")
    _ = remove_file(src_dir + "/tex_b.png")
    _ = remove_file(src_dir + "/tri.bin")
    _ = remove_file(src_dir + "/loose_tri.gltf")
    _ = remove_file(flpk_path)


def test_v21f_draco_morphed_seams_8bone_edgebreaker_default_and_zero_nested_pool() raises:
    # 1. #065 Canonical `use_edgebreaker=True` default on `encode_draco_mesh` & `encode_draco_mesh_with_remap`
    var cube = box(Float32(1.0), Float32(1.0), Float32(1.0))
    var def_eb = encode_draco_mesh(cube)
    var def_raw = decode_draco_raw(def_eb)
    assert_true(def_raw[0], "default encode_draco_mesh must decode cleanly")
    assert_equal(
        def_raw[1].encoder_method,
        DRACO_MESH_EDGEBREAKER,
        "encode_draco_mesh must default to use_edgebreaker=True (#065)",
    )
    var def_rm = encode_draco_mesh_with_remap(cube)
    var def_rm_raw = decode_draco_raw(def_rm[0])
    assert_true(def_rm_raw[0] and def_rm_raw[1].encoder_method == DRACO_MESH_EDGEBREAKER)

    # 2. #065 8-bone `JOINTS_1`/`WEIGHTS_1` Draco encode & decode + GLB `KHR_draco_mesh_compression`
    var m8 = box(Float32(1.2), Float32(0.8), Float32(0.9))
    var vc8 = m8.vertex_count()
    m8.joints = List[UInt16](capacity=vc8 * 4)
    m8.weights = List[Float32](capacity=vc8 * 4)
    m8.joints_extra = List[UInt16](capacity=vc8 * 4)
    m8.weights_extra = List[Float32](capacity=vc8 * 4)
    for vi in range(vc8):
        var b0 = UInt16(vi & 3)
        m8.joints.append(b0)
        m8.joints.append(UInt16(1))
        m8.joints.append(UInt16(2))
        m8.joints.append(UInt16(3))
        m8.weights.append(Float32(0.30))
        m8.weights.append(Float32(0.20))
        m8.weights.append(Float32(0.15))
        m8.weights.append(Float32(0.10))
        m8.joints_extra.append(UInt16(4 + (vi & 1)))
        m8.joints_extra.append(UInt16(6))
        m8.joints_extra.append(UInt16(7))
        m8.joints_extra.append(UInt16(8))
        m8.weights_extra.append(Float32(0.10))
        m8.weights_extra.append(Float32(0.08))
        m8.weights_extra.append(Float32(0.05))
        m8.weights_extra.append(Float32(0.02))

    var drc8 = encode_draco_mesh(m8)
    var raw8 = decode_draco_raw(drc8)
    assert_true(raw8[0] and raw8[1].encoder_method == DRACO_MESH_EDGEBREAKER)
    assert_true(raw8[1].find_by_unique_id(DRACO_UID_JOINTS_1) >= 0, "Draco bitstream must contain JOINTS_1 attribute")
    assert_true(raw8[1].find_by_unique_id(DRACO_UID_WEIGHTS_1) >= 0, "Draco bitstream must contain WEIGHTS_1 attribute")
    var dec8 = decode_draco_mesh(drc8)
    assert_true(dec8[0], "decode_draco_mesh must decode 8-bone seam-aware Edgebreaker mesh")
    ref dm8 = dec8[1]
    assert_equal(len(dm8.joints), dm8.vertex_count() * 4)
    assert_equal(len(dm8.weights), dm8.vertex_count() * 4)
    assert_equal(len(dm8.joints_extra), dm8.vertex_count() * 4)
    assert_equal(len(dm8.weights_extra), dm8.vertex_count() * 4)
    for vi in range(dm8.vertex_count()):
        assert_equal(dm8.joints[vi * 4 + 1], UInt16(1))
        assert_equal(dm8.joints_extra[vi * 4 + 1], UInt16(6))
        assert_equal(dm8.joints_extra[vi * 4 + 2], UInt16(7))
        assert_equal(dm8.joints_extra[vi * 4 + 3], UInt16(8))
        assert_true(abs(dm8.weights_extra[vi * 4 + 0] - Float32(0.10)) < Float32(0.002))
        assert_true(abs(dm8.weights_extra[vi * 4 + 1] - Float32(0.08)) < Float32(0.002))
        assert_true(abs(dm8.weights_extra[vi * 4 + 2] - Float32(0.05)) < Float32(0.002))
        assert_true(abs(dm8.weights_extra[vi * 4 + 3] - Float32(0.02)) < Float32(0.002))

    # GLB export of >4-bone mesh must KEEP `KHR_draco_mesh_compression` and emit JOINTS_1/WEIGHTS_1!
    var mdl8 = NativeModel()
    mdl8.meshes.append(m8.copy())
    var glb8 = encode_native_glb_draco(mdl8)
    assert_true(len(glb8) > 64)
    var jlen8 = (
        Int(glb8[12]) | (Int(glb8[13]) << 8) | (Int(glb8[14]) << 16) | (Int(glb8[15]) << 24)
    )
    var jbytes8 = List[UInt8](capacity=jlen8)
    for bi in range(jlen8):
        jbytes8.append(glb8[20 + bi])
    var json8 = String(unsafe_from_utf8=jbytes8)
    assert_true(json8.find("KHR_draco_mesh_compression").or_else(-1) >= 0, ">4-bone GLB must still use Draco compression (#065)")
    assert_true(json8.find('"JOINTS_1": 6').or_else(-1) >= 0, "Draco extension must map JOINTS_1 -> uid 6")
    assert_true(json8.find('"WEIGHTS_1": 7').or_else(-1) >= 0, "Draco extension must map WEIGHTS_1 -> uid 7")
    var doc8 = parse_json(jbytes8)
    var bv_arr8 = doc8.object_get(doc8.root, "bufferViews")
    var meshes8 = doc8.object_get(doc8.root, "meshes")
    var prim8 = doc8.at(doc8.object_get(doc8.at(meshes8, 0), "primitives"), 0)
    var ext8 = doc8.object_get(doc8.object_get(prim8, "extensions"), "KHR_draco_mesh_compression")
    var drc_bv8 = doc8.integer(doc8.object_get(ext8, "bufferView"), -1)
    assert_true(drc_bv8 >= 0)
    var bin_hdr8 = 20 + jlen8
    var bin_off8 = bin_hdr8 + 8
    var bv8_node = doc8.at(bv_arr8, drc_bv8)
    var bv8_off = doc8.integer(doc8.object_get(bv8_node, "byteOffset"), 0)
    var bv8_len = doc8.integer(doc8.object_get(bv8_node, "byteLength"), 0)
    var emb_drc8 = List[UInt8](capacity=bv8_len)
    for bi in range(bv8_len):
        emb_drc8.append(glb8[bin_off8 + bv8_off + bi])
    var emb_dec8 = decode_draco_mesh(emb_drc8)
    assert_true(emb_dec8[0] and len(emb_dec8[1].joints_extra) == emb_dec8[1].vertex_count() * 4)
    assert_equal(emb_dec8[1].joints_extra[3], UInt16(8))

    # 3. #065 Morphed primitives with seams (`allow_seams=True`) in `glb_writer.mojo`
    var cm = box(Float32(1.0), Float32(1.0), Float32(1.0))
    var cm_vc = cm.vertex_count()
    cm.morph_count = 1
    cm.morph_names.append("Stretch")
    cm.morph_positions = List[Float32](capacity=cm_vc * 3)
    cm.morph_normals = List[Float32](capacity=cm_vc * 3)
    for vi in range(cm_vc):
        cm.morph_positions.append(cm.positions[vi * 3] * Float32(0.25))
        cm.morph_positions.append(cm.positions[vi * 3 + 1] * Float32(-0.15))
        cm.morph_positions.append(cm.positions[vi * 3 + 2] * Float32(0.35))
        cm.morph_normals.append(Float32(0.05))
        cm.morph_normals.append(Float32(0.0))
        cm.morph_normals.append(Float32(-0.05))
    var cm_mdl = NativeModel()
    cm_mdl.meshes.append(cm.copy())
    var cm_glb = encode_native_glb_draco(cm_mdl)
    assert_true(len(cm_glb) > 64)
    var cjlen = (
        Int(cm_glb[12]) | (Int(cm_glb[13]) << 8) | (Int(cm_glb[14]) << 16) | (Int(cm_glb[15]) << 24)
    )
    var cjbytes = List[UInt8](capacity=cjlen)
    for bi in range(cjlen):
        cjbytes.append(cm_glb[20 + bi])
    var cjson = String(unsafe_from_utf8=cjbytes)
    assert_true(cjson.find("KHR_draco_mesh_compression").or_else(-1) >= 0)
    assert_true(cjson.find('"targets"').or_else(-1) >= 0)
    var cdoc = parse_json(cjbytes)
    var cbvs = cdoc.object_get(cdoc.root, "bufferViews")
    var caccs = cdoc.object_get(cdoc.root, "accessors")
    var cprim = cdoc.at(cdoc.object_get(cdoc.at(cdoc.object_get(cdoc.root, "meshes"), 0), "primitives"), 0)
    var cext = cdoc.object_get(cdoc.object_get(cprim, "extensions"), "KHR_draco_mesh_compression")
    var cdrc_bv = cdoc.integer(cdoc.object_get(cext, "bufferView"), -1)
    var cbin_off = 20 + cjlen + 8
    var cdrc_node = cdoc.at(cbvs, cdrc_bv)
    var cdrc_off = cdoc.integer(cdoc.object_get(cdrc_node, "byteOffset"), 0)
    var cdrc_len = cdoc.integer(cdoc.object_get(cdrc_node, "byteLength"), 0)
    var cm_drc = List[UInt8](capacity=cdrc_len)
    for bi in range(cdrc_len):
        cm_drc.append(cm_glb[cbin_off + cdrc_off + bi])
    var cm_raw = decode_draco_raw(cm_drc)
    assert_true(cm_raw[0] and cm_raw[1].encoder_method == DRACO_MESH_EDGEBREAKER)
    assert_true(
        cm_raw[1].attributes[0].num_entries < cm_vc,
        "morphed hard-edge cube GLB must weld seam positions (`allow_seams=True`, #065)",
    )
    var cm_dec = decode_draco_mesh(cm_drc)
    assert_true(cm_dec[0])
    var expected_unrolled = cm_dec[1].vertex_count()
    var tgt0 = cdoc.at(cdoc.object_get(cprim, "targets"), 0)
    var tgt_pos_acc_idx = cdoc.integer(cdoc.object_get(tgt0, "POSITION"), -1)
    assert_true(tgt_pos_acc_idx >= 0)
    var tgt_pos_acc = cdoc.at(caccs, tgt_pos_acc_idx)
    assert_equal(
        cdoc.integer(cdoc.object_get(tgt_pos_acc, "count"), -1),
        expected_unrolled,
        "glTF morph target accessor count must match split-seam unrolled Draco vertex count (#065)",
    )
    var tgt_bv_idx = cdoc.integer(cdoc.object_get(tgt_pos_acc, "bufferView"), -1)
    var tgt_bv = cdoc.at(cbvs, tgt_bv_idx)
    var tgt_off = cdoc.integer(cdoc.object_get(tgt_bv, "byteOffset"), 0)
    for dv in range(expected_unrolled):
        var px = cm_dec[1].positions[dv * 3]
        var py = cm_dec[1].positions[dv * 3 + 1]
        var pz = cm_dec[1].positions[dv * 3 + 2]
        var f_off = cbin_off + tgt_off + dv * 12
        var dx = bitcast[DType.float32](
            UInt32(cm_glb[f_off])
            | (UInt32(cm_glb[f_off + 1]) << 8)
            | (UInt32(cm_glb[f_off + 2]) << 16)
            | (UInt32(cm_glb[f_off + 3]) << 24)
        )
        var dy = bitcast[DType.float32](
            UInt32(cm_glb[f_off + 4])
            | (UInt32(cm_glb[f_off + 5]) << 8)
            | (UInt32(cm_glb[f_off + 6]) << 16)
            | (UInt32(cm_glb[f_off + 7]) << 24)
        )
        var dz = bitcast[DType.float32](
            UInt32(cm_glb[f_off + 8])
            | (UInt32(cm_glb[f_off + 9]) << 8)
            | (UInt32(cm_glb[f_off + 10]) << 16)
            | (UInt32(cm_glb[f_off + 11]) << 24)
        )
        assert_true(abs(dx - px * Float32(0.25)) < Float32(0.004))
        assert_true(abs(dy - py * Float32(-0.15)) < Float32(0.004))
        assert_true(abs(dz - pz * Float32(0.35)) < Float32(0.004))

    # 4. #068 `allow_auto_pool=False` in `lookup_or_cook_ddc` & zero nested `JobPool` in `AssetServer` workers
    var pid = String(external_call["getpid", Int32]())
    var ddc_root = "/tmp/flint_v21f_nopool_" + pid
    var ddc_cache = ddc_root + "/cache"
    _ = make_dirs(ddc_root)
    _ = make_dirs(ddc_cache)
    var px64 = List[UInt32](capacity=64 * 64)
    for y in range(64):
        for x in range(64):
            var r = UInt32((x * 4) & 255)
            var g = UInt32((y * 4) & 255)
            var b = UInt32(((x + y) * 2) & 255)
            px64.append(UInt32(0xFF000000) | (b << 16) | (g << 8) | r)
    var png64 = encode_png(px64, 64, 64)
    var meta64 = AssetMeta()
    meta64.asset_kind = ASSET_KIND_TEXTURE
    meta64.generate_mips = True
    var ddc_serial = lookup_or_cook_ddc(
        png64, meta64, "t64.png", "", "", force_normal=False, allow_auto_pool=False
    )
    var ddc_auto = lookup_or_cook_ddc(
        png64, meta64, "t64.png", "", "", force_normal=False, allow_auto_pool=True
    )
    assert_true(ddc_serial[0].valid and ddc_auto[0].valid)
    assert_equal(len(ddc_serial[0].chunks), len(ddc_auto[0].chunks))
    assert_equal(len(ddc_serial[0].chunks[0].raw_payload), len(ddc_auto[0].chunks[0].raw_payload))
    var ddc_nrm = lookup_or_cook_ddc(
        png64, meta64, "t64_n.png", "", "", force_normal=True, allow_auto_pool=False
    )
    assert_true(ddc_nrm[0].valid and len(ddc_nrm[0].chunks) >= 1)

    # Concurrent AssetServer async texture/mesh loads + hot-reload on a shared JobPool (no nested pools!)
    assert_true(write_bytes(ddc_root + "/a.png", png64))
    assert_true(write_bytes(ddc_root + "/b.png", png64))
    var m_glb_bytes = encode_native_glb(mdl8)
    assert_true(write_bytes(ddc_root + "/m.glb", m_glb_bytes))
    var srv = AssetServer(enable_watcher=False)
    srv.loose_root = ddc_root
    srv.cook_cache_dir = ddc_cache
    var pool = JobPool()
    _ = pool.allocate()
    _ = pool.start(2)
    srv.attach_job_pool(pool)
    var ha = srv.load_texture_async("a.png", pool, progressive=False)
    var hb = srv.load_texture_async("b.png", pool, progressive=False)
    var hm = srv.load_mesh_async("m.glb", pool)
    var flushed = srv.flush_async_loads(pool)
    assert_true(flushed >= 3)
    assert_true(Bool(srv.textures.get_ptr(ha)))
    assert_true(Bool(srv.textures.get_ptr(hb)))
    assert_true(Bool(srv.meshes.get_ptr(hm)))
    assert_true(srv.enqueue_hot_reload_async("a.png", pool))
    _ = srv.flush_async_loads(pool)
    assert_true(Bool(srv.textures.get_ptr(ha)))
    srv.detach_job_pool()
    pool.stop()
    _ = remove_file(ddc_root + "/a.png")
    _ = remove_file(ddc_root + "/b.png")
    _ = remove_file(ddc_root + "/m.glb")


def test_v23g_ecology_persistent_lod_guest_scatter_biome_and_behavior_parity() raises:
    # 1. #079 Persistent plant-indexed `_update_ecology_stream`: zero entity despawn/respawn & cached `imp_mid`
    var stage = Stage3D(width=96, height=64, headless=True, tier=0)
    var sc = BiomeScatterResult()
    # Plant 0 at z=20m (starts MESH), Plant 1 at z=60m (starts DISSOLVE), Plant 2 at z=140m (starts IMPOSTOR)
    sc.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 20.0), Quat.identity(), Vec3(1.0, 1.0, 1.0),
            0, 0, -1, Vec3(1.1, 0.9, 0.7), Vec3(0.0, 1.0, 0.0), Float32(50.0), Float32(2.5), Float32(1.0), 0,
        )
    )
    sc.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 60.0), Quat.identity(), Vec3(1.0, 1.0, 1.0),
            0, 0, -1, Vec3(0.8, 1.0, 0.8), Vec3(0.0, 1.0, 0.0), Float32(50.0), Float32(2.5), Float32(1.0), 0,
        )
    )
    sc.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 140.0), Quat.identity(), Vec3(1.0, 1.0, 1.0),
            0, 0, -1, Vec3(0.6, 0.8, 1.2), Vec3(0.0, 1.0, 0.0), Float32(50.0), Float32(2.5), Float32(1.0), 0,
        )
    )
    var eco = _EcologyStreamEntry(701, "temperate", sc^, EcologyBatchRenderer(), Float32(40.0), Float32(80.0), 42)
    ref ren = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]
    _update_ecology_stream(eco, Vec3(0.0, 2.0, 0.0), stage.app.world, ren)

    assert_equal(len(eco.plant_entities), 3, "must track 3 persistent plant slots")
    var ent_count_after_init = stage.app.world.entity_count()
    var mesh_count_after_init = len(ren.cpu_meshes)
    var mat_count_after_init = len(ren.materials)
    assert_true(len(eco.cached_impostor_mids) >= 1 and eco.cached_impostor_mids[0] >= 0, "imp_mid must be cached per species asset")
    var imp_mid_0 = eco.cached_impostor_mids[0]
    var leaf_bits_0 = eco.plant_leaf_entities[0].to_bits()
    var imp_bits_0 = eco.plant_impostor_entities[0].to_bits()
    var leaf_bits_2 = eco.plant_leaf_entities[2].to_bits()
    var imp_bits_2 = eco.plant_impostor_entities[2].to_bits()

    # Check initial LOD states: plant 0 MESH (leaf visible, imp hidden), plant 2 IMPOSTOR (leaf hidden, imp visible)
    assert_true(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_leaf_entities[0]).value()[].visible)
    assert_false(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_impostor_entities[0]).value()[].visible)
    assert_false(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_leaf_entities[2]).value()[].visible)
    assert_true(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_impostor_entities[2]).value()[].visible)

    # Move camera > 2.5m repeatedly (all the way to z=135m so plant 0 becomes IMPOSTOR and plant 2 becomes MESH)
    var cam_zs: List[Float32] = [Float32(30.0), Float32(75.0), Float32(135.0), Float32(0.0)]
    for ci in range(len(cam_zs)):
        _update_ecology_stream(eco, Vec3(0.0, 2.0, cam_zs[ci]), stage.app.world, ren)
        assert_equal(
            stage.app.world.entity_count(),
            ent_count_after_init,
            "camera move must NOT despawn or respawn ecology entities (#079)",
        )
        assert_equal(
            len(ren.cpu_meshes),
            mesh_count_after_init,
            "camera move must NOT re-register imp_mid or leaf/trunk meshes (#079)",
        )
        assert_equal(len(ren.materials), mat_count_after_init, "camera move must NOT register new ecology materials")
        assert_equal(eco.cached_impostor_mids[0], imp_mid_0, "cached imp_mid must remain identical across camera moves")
        assert_equal(eco.plant_leaf_entities[0].to_bits(), leaf_bits_0, "plant 0 leaf entity must stay persistent")
        assert_equal(eco.plant_impostor_entities[0].to_bits(), imp_bits_0, "plant 0 impostor entity must stay persistent")
        assert_equal(eco.plant_leaf_entities[2].to_bits(), leaf_bits_2, "plant 2 leaf entity must stay persistent")
        assert_equal(eco.plant_impostor_entities[2].to_bits(), imp_bits_2, "plant 2 impostor entity must stay persistent")
        if cam_zs[ci] > Float32(130.0):
            # At z=135m: plant 0 (z=20m, dist=115m > 80m) is now IMPOSTOR; plant 2 (z=140m, dist=5m < 40m) is now MESH!
            assert_false(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_leaf_entities[0]).value()[].visible)
            assert_true(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_impostor_entities[0]).value()[].visible)
            assert_true(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_leaf_entities[2]).value()[].visible)
            assert_false(stage.app.world.get_ptr[MeshRendererComponent](eco.plant_impostor_entities[2]).value()[].visible)

    # Verify canonical `SpeciesAssetCache.get_or_build` builds species impostor atlas without deleted test-only baker
    var scache = SpeciesAssetCache()
    var aidx = scache.get_or_build("temperate", 0, 1, 42)
    assert_true(aidx >= 0 and scache.assets[aidx].impostor_dim > 0 and len(scache.assets[aidx].impostor_rgba) > 0)
    stage.app.shutdown()

    # 2. #104 Guest serialized `scatter_biome` feeding host `_EcologyStreamEntry` with preserved params
    var host = SketchHostContext(width=96, height=64, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var surf = grid(Float32(40.0), Float32(40.0), 4, 4)
    var graph = BiomeScatterGraph(seed=91)
    var rule = BiomeLayerRule.make("boreal_spruce", 0, target_count=6, exclusion_radius=Float32(2.0))
    _ = graph.add_layer(rule^)
    var lmeshes = List[NativeMesh]()
    lmeshes.append(box(Float32(1.0), Float32(3.0), Float32(1.0)))
    var lmats = List[StageMaterial]()
    lmats.append(StageMaterial.pbr(Vec3(0.22, 0.42, 0.25), roughness=Float32(0.75)))
    var sb = kit_scatter_biome(
        guest,
        graph,
        surf,
        lmeshes,
        lmats,
        biome_name="boreal",
        mesh_dist_m=Float32(55.0),
        dissolve_dist_m=Float32(95.0),
        seed=1337,
    )
    assert_equal(len(sb[0]), 1, "guest scatter_biome must return 1 stream root handle")
    assert_true(sb[0][0] >= 0, "guest scatter_biome must return valid _EcologyStreamEntry handle")
    ref st_sb = host.stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0]
    assert_equal(len(st_sb.ecology_streams), 1, "guest scatter_biome must populate host _EcologyStreamEntry")
    assert_equal(st_sb.ecology_streams[0].biome_name, "boreal", "guest scatter_biome must preserve biome_name")
    assert_equal(st_sb.ecology_streams[0].mesh_dist_m, Float32(55.0), "guest scatter_biome must preserve mesh_dist_m")
    assert_equal(st_sb.ecology_streams[0].dissolve_dist_m, Float32(95.0), "guest scatter_biome must preserve dissolve_dist_m")
    assert_equal(st_sb.ecology_streams[0].seed, 1337, "guest scatter_biome must preserve seed")
    assert_true(len(st_sb.ecology_streams[0].plant_entities) > 0)

    # 3. #104 `StageObjects.find(name, index)`, `Stage3D.find(name, index)`, `GuestStage.find(name, index)`
    #    & full `BehaviorScene[False]` parity (`find`, `set_surface`, `crossfade_clip`, `seek_clip`, `set_clip_rate`, `orbit_controls`)
    var bm = mat_pbr(Vec3(0.25, 0.55, 0.85), roughness=Float32(0.65), metallic=Float32(0.10))
    var b0 = host.stage.add(box(1.0, 1.0, 1.0), bm, pos=Vec3(-2.0, 0.0, 0.0), name="beacon")
    var b1 = host.stage.add(box(1.0, 1.0, 1.0), bm, pos=Vec3(0.0, 0.0, 0.0), name="beacon")
    var b2 = host.stage.add(box(1.0, 1.0, 1.0), bm, pos=Vec3(2.0, 0.0, 0.0), name="beacon")
    assert_equal(host.stage.find("beacon", 0), b0)
    assert_equal(host.stage.find("beacon", 1), b1)
    assert_equal(host.stage.find("beacon", 2), b2)
    assert_equal(host.stage.find("beacon", 3), -1)
    assert_equal(host.stage.find("beacon", -1), -1)
    assert_equal(guest.find("beacon", 0), b0)
    assert_equal(guest.find("beacon", 1), b1)
    assert_equal(guest.find("beacon", 2), b2)
    assert_equal(guest.find("beacon", 3), -1)

    var scene = BehaviorScene[False].native(host.stage)
    assert_equal(scene.find("beacon", 0), b0)
    assert_equal(scene.find("beacon", 1), b1)
    assert_equal(scene.find("beacon", 2), b2)
    assert_equal(scene.find("beacon", 3), -1)

    # `set_surface` updates roughness & metallic while preserving base_color
    scene.set_surface(b1, Float32(0.22), Float32(0.88))
    ref mr_b1 = host.stage.app.world.get_ptr[MeshRendererComponent](host.stage.entity_of(b1)).value()[unsafe_offset=0]
    ref ren_h = host.stage.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0]
    ref mat_b1 = ren_h.materials[mr_b1.material_id]
    assert_true(abs(mat_b1.roughness - Float32(0.22)) < Float32(1e-4), "BehaviorScene.set_surface must update roughness")
    assert_true(abs(mat_b1.metallic - Float32(0.88)) < Float32(1e-4), "BehaviorScene.set_surface must update metallic")
    assert_true(abs(mat_b1.base_color.z - Float32(0.85)) < Float32(1e-4), "BehaviorScene.set_surface must preserve base_color")

    # `orbit_controls` forwards to `Stage3D.set_camera_controls`
    scene.orbit_controls(False)
    assert_false(host.stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0].camera_controls)
    scene.orbit_controls(True)
    assert_true(host.stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0].camera_controls)

    # `crossfade_clip`, `seek_clip`, `set_clip_rate` drive loaded GLB clip via BehaviorScene[False]
    var hero = host.stage.load_model("examples/test_harness_game/assets/chars/hero.glb")
    assert_true(hero >= 0)
    assert_true(scene.crossfade_clip(hero, "Run", Float32(0.15), True))
    assert_true(scene.seek_clip(hero, Float32(0.25)))
    assert_true(abs(host.stage.clip_time(hero) - Float32(0.25)) < Float32(0.02))
    assert_true(scene.set_clip_rate(hero, Float32(1.5)))
    assert_false(scene.crossfade_clip(hero, "nonexistent_clip", Float32(0.1)))
    # Verify `kits.procedural` & `kits.render` smoke over guest bridge
    var sdf_g = SdfGraph()
    _ = sdf_g.sphere(Float32(1.0), Vec3(0.0, 0.0, 0.0))
    var sdf_h = kit_add_sdf(guest, sdf_g, SdfDcConfig.default(Vec3(-1.5, -1.5, -1.5), Vec3(1.5, 1.5, 1.5), 6), bm, name="kit_sdf")
    assert_true(sdf_h >= 0, "kits.procedural.add_sdf must return valid handle")
    var lcfg = StylizedLookdevConfig()
    kit_set_stylized_lookdev(guest, lcfg)
    host.shutdown()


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
    test_v13f_tearable_cloth_rope_cutover_and_trust_policy()
    test_v15f_assets_retopo_uv_glb_server_pbr()
    test_v16f_draco_encode_glb_extras_and_watcher_poll()
    test_v17f_edgebreaker_skin_morph_draco_and_dep_graph_aliases()
    test_v18f_live_ktx2_bc7_parallel_cooker_and_glb()
    test_v19f_draco_parallelogram_octa_seams_morph_glb_and_watcher_dep_graph()
    test_v20f_bulk_cook_cache_incremental_flpk_and_edgebreaker_default()
    test_v21f_draco_morphed_seams_8bone_edgebreaker_default_and_zero_nested_pool()
    test_v23g_ecology_persistent_lod_guest_scatter_biome_and_behavior_parity()
    print("[PASS] Stage GLB instances, skinning, playback, file maps, tearable cloth/rope, trust policy, MikkT/UV/GLB/AssetServer/PBR, Draco/GLB-extras/watcher-poll, Edgebreaker/Skin/Morph/Parallelogram/Octa/Seams Draco, AssetWatcher.poll_throttled + dep_graph.save_bin, live KTX2/BC7 parallel cooker+GLB, bulk .flcook/incremental .flpk, Edgebreaker default, Draco morphed seams/8-bone, zero nested JobPool, v23-G persistent ecology LOD/dissolve, serialized guest scatter_biome & BehaviorScene parity")
