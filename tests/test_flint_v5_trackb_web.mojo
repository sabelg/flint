"""Flint v5 Wave 3 Track B Regression Suite: `SketchBehavior`, `export_flscn`, `export_web_tweaks_json`, and WebGL2 export checks."""
from std.ffi import external_call
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.json import parse_json
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.ecs.world import World
from flint.platform.os import file_size, read_bytes, remove_file
from flint.render.plugin import (
    EnvironmentComponent,
    MeshRendererComponent,
    PointLightComponent,
    SpotLightComponent,
    register_render_codecs,
    register_render_components,
)
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.scene.scene import ComponentRegistry, Scene
from flint.scene.transform_hierarchy import LocalTransform, register_transform_components
from flint.sketch import (
    BehaviorScene,
    SketchBehavior,
    Stage3D,
    StageMaterial,
    TypedStateSchema,
    TypedStateSlot,
    native_behavior_scene,
)
from flint.studio.studio_scene_io import parse_art_meta_from_json_nodes


def _make_box(hx: Float32 = 0.5, hy: Float32 = 0.5, hz: Float32 = 0.5) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(hx, hy, hz), bevel=0.04)
    return mb^.finish()


struct _DemoStateLayout(Copyable, Movable):
    var schema: TypedStateSchema
    var phase: TypedStateSlot[Float32]
    var ticks: TypedStateSlot[Int32]
    var enabled: TypedStateSlot[Bool]
    var anchor: TypedStateSlot[Vec3]
    var counter64: TypedStateSlot[Int64]

    def __init__(out self):
        self.schema = TypedStateSchema()
        self.phase = self.schema.f32()
        self.ticks = self.schema.i32()
        self.enabled = self.schema.flag()
        self.anchor = self.schema.vec3()
        self.counter64 = self.schema.i64()


def _run_portable_step[is_browser: Bool](
    mut scene: BehaviorScene[is_browser],
    mut beh: SketchBehavior,
    layout: _DemoStateLayout,
    target_handle: Int,
    dt: Float32,
):
    var speed = scene.tweak_float("motion.speed", 0, Float32(2.0), Float32(0.0), Float32(8.0), Float32(0.1))
    var visible = scene.tweak_bool("motion.visible", 1, True)
    var mode = scene.tweak_choice("motion.mode", 2, 1, 3)

    var p = beh.get(layout.phase, Float32(0.0)) + dt * speed
    var t = beh.get(layout.ticks, Int32(0)) + Int32(1)
    var a = beh.get(layout.anchor, Vec3(0.0, 1.0, 0.0))
    var c = beh.get(layout.counter64, Int64(0)) + Int64(mode + 1)

    beh.set(layout.phase, p)
    beh.set(layout.ticks, t)
    beh.set(layout.enabled, visible)
    beh.set(layout.anchor, Vec3(a.x + dt * speed, a.y, a.z))
    beh.set(layout.counter64, c)

    scene.set_pos(target_handle, Vec3(a.x + dt * speed, a.y, a.z))
    scene.set_rot(target_handle, Vec3(Float32(0.0), p * Float32(45.0), Float32(0.0)))
    scene.set_scale(target_handle, Vec3(Float32(1.25), Float32(1.0), Float32(0.75)))
    scene.set_visible(target_handle, visible)


def test_typed_state_schema_and_native_behavior_scene() raises:
    var layout = _DemoStateLayout()
    assert_equal(layout.schema.field_count, 5)
    assert_true(layout.phase.offset >= 16)
    assert_true(layout.ticks.offset > layout.phase.offset)
    assert_true(layout.anchor.offset % 4 == 0)
    assert_true(layout.counter64.offset % 8 == 0)
    assert_true(layout.schema.aligned_total_bytes() >= layout.counter64.offset + 8)

    # Raw byte buffer round-trip & schema-change automatic re-init
    var buf = List[UInt8]()
    var beh = SketchBehavior(layout.schema)
    assert_true(beh.begin_bytes(buf), "first bind must report initial setup")
    beh.set(layout.phase, Float32(1.5))
    beh.set(layout.ticks, Int32(7))
    beh.set(layout.enabled, True)
    beh.set(layout.anchor, Vec3(3.0, -2.0, 5.5))
    beh.set(layout.counter64, Int64(0x112233445566))

    assert_false(beh.begin_bytes(buf), "second bind on matching schema must preserve state")
    assert_true(abs(beh.get(layout.phase, Float32(0.0)) - Float32(1.5)) < Float32(1e-5))
    assert_equal(beh.get(layout.ticks, Int32(0)), Int32(7))
    assert_true(beh.get(layout.enabled, False))
    var anc = beh.get(layout.anchor, Vec3())
    assert_true(abs(anc.x - Float32(3.0)) < Float32(1e-5))
    assert_true(abs(anc.y - Float32(-2.0)) < Float32(1e-5))
    assert_true(abs(anc.z - Float32(5.5)) < Float32(1e-5))
    assert_equal(beh.get(layout.counter64, Int64(0)), Int64(0x112233445566))

    # Schema mismatch triggers clean zero-reinit
    var changed_schema = layout.schema
    _ = changed_schema.f32()
    var beh2 = SketchBehavior(changed_schema)
    assert_true(beh2.begin_bytes(buf), "schema hash change must trigger clean re-initialization")
    assert_equal(beh2.get(layout.ticks, Int32(99)), Int32(0))

    # Native BehaviorScene driving Stage3D with persistent state bytes across frames
    var stage = Stage3D(
        "TrackB Behavior",
        width=160,
        height=120,
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
    )
    var h = stage.add(
        _make_box(),
        StageMaterial.pbr(Vec3(0.7, 0.3, 0.2)),
        pos=Vec3(0.0, 1.0, 0.0),
        name="hero_cube",
    )
    var scene = native_behavior_scene(stage)
    assert_equal(scene.find("hero_cube"), h)

    var scratch = List[UInt8]()
    var nbeh = SketchBehavior(layout.schema)
    for frame in range(3):
        if nbeh.begin_native(stage, scratch):
            nbeh.set(layout.anchor, Vec3(0.0, 1.0, 0.0))
        _run_portable_step(scene, nbeh, layout, h, Float32(0.5))
        nbeh.commit_native(stage, scratch)
        if frame == 1:
            _ = stage.tweak_set("motion.visible", Float32(0.0))

    assert_true(nbeh.begin_native(stage, scratch) == False)
    assert_equal(nbeh.get(layout.ticks, Int32(0)), Int32(3))
    assert_true(abs(nbeh.get(layout.phase, Float32(0.0)) - Float32(3.0)) < Float32(1e-4))
    assert_equal(nbeh.get(layout.counter64, Int64(0)), Int64(6))
    assert_false(stage.visible(h))
    var p_end = stage.position(h)
    assert_true(abs(p_end.x - Float32(3.0)) < Float32(1e-3))
    var s_end = stage.scale(h)
    assert_true(abs(s_end.x - Float32(1.25)) < Float32(1e-3))
    assert_true(abs(s_end.z - Float32(0.75)) < Float32(1e-3))
    stage.app.shutdown()


def test_stage_export_flscn_studio_roundtrip() raises:
    var stage = Stage3D(
        "TrackB Studio Bridge",
        width=160,
        height=120,
        mood="moonlit_fog",
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
    )
    var root = stage.group("courtyard", pos=Vec3(1.0, 0.0, -2.0))
    var cube = stage.add(
        _make_box(0.6, 0.6, 0.6),
        StageMaterial.pbr(Vec3(0.8, 0.5, 0.25), roughness=0.4, metallic=0.2),
        pos=Vec3(2.0, 1.5, 0.5),
        parent=root,
        name="pedestal",
    )
    _ = stage.set_visible(cube, True)
    _ = stage.point_light(Vec3(0.0, 4.0, 1.0), Vec3(1.0, 0.8, 0.5), intensity=10.0, radius=12.0)
    _ = stage.spot_light(Vec3(-3.0, 5.0, 3.0), Vec3(0.0, 0.0, 0.0), Vec3(0.4, 0.7, 1.0), intensity=15.0, radius=16.0)
    stage.set_camera(Vec3(4.0, 3.0, 8.0), Vec3(1.0, 1.0, 0.0), fov_deg=48.0)
    assert_true(stage.step(Float32(1.0 / 60.0)))

    var pid = Int(external_call["getpid", Int32]())
    var flscn_path = "build/test_trackb_bridge_" + String(pid) + ".flscn"
    var ok = stage.export_flscn(flscn_path)
    assert_true(ok, "Stage3D.export_flscn must succeed")
    assert_true(file_size(flscn_path) > 256)

    var raw = read_bytes(flscn_path)
    var doc = parse_json(raw)
    assert_true(doc.valid and doc.root >= 0, "exported .flscn must be valid JSON")
    assert_equal(doc.text(doc.object_get(doc.root, "format"), ""), "flscn")
    assert_equal(doc.text(doc.object_get(doc.root, "name"), ""), "TrackB Studio Bridge")

    # Verify Studio `parse_art_meta_from_json_nodes` parses `art_env` and `art_camera` cleanly
    var env_node = doc.object_get(doc.root, "art_env")
    var cam_node = doc.object_get(doc.root, "art_camera")
    assert_true(env_node >= 0 and cam_node >= 0)
    var parsed_meta = parse_art_meta_from_json_nodes(
        doc, env_node, cam_node, Vec3(), Vec3(0.0, 0.0, -1.0), Float32(60.0)
    )
    assert_true(parsed_meta[0].has_override)
    assert_equal(parsed_meta[0].mood_name, "moonlit_fog")
    assert_true(parsed_meta[0].enable_froxel_fog)
    assert_true(parsed_meta[1].valid)
    assert_true(abs(parsed_meta[1].eye.x - Float32(4.0)) < Float32(1e-2))
    assert_true(abs(parsed_meta[1].eye.z - Float32(8.0)) < Float32(1e-2))
    assert_true(abs(parsed_meta[1].fov_deg - Float32(48.0)) < Float32(1e-2))

    # Verify Scene.load_flscn_file round-trips transforms, meshes, and lights into a fresh ECS World
    var dst_world = World()
    register_transform_components(dst_world)
    register_render_components(dst_world)
    var reg = ComponentRegistry.with_builtins()
    register_render_codecs(reg)
    var loader = Scene("Loaded")
    var loaded = loader.load_flscn_file(flscn_path, dst_world, reg, clear_existing=True)
    assert_true(len(loaded) >= 4, "expected camera, env, group, mesh, and lights in loaded world")

    var mesh_count = 0
    var point_count = 0
    var spot_count = 0
    var env_count = 0
    for i in range(len(loaded)):
        var e = loaded[i]
        if dst_world.has[MeshRendererComponent](e):
            mesh_count += 1
        if dst_world.has[PointLightComponent](e):
            point_count += 1
        if dst_world.has[SpotLightComponent](e):
            spot_count += 1
        if dst_world.has[EnvironmentComponent](e):
            env_count += 1
    assert_equal(mesh_count, 1)
    assert_equal(point_count, 1)
    assert_equal(spot_count, 1)
    assert_equal(env_count, 1)

    # Confirm StudioEntityMetaComponent names were emitted into JSON
    var raw_text = String(unsafe_from_utf8=raw)
    assert_true(raw_text.find('"StudioEntityMetaComponent"').or_else(-1) >= 0)
    assert_true(raw_text.find('"pedestal"').or_else(-1) >= 0)
    assert_true(raw_text.find('"courtyard"').or_else(-1) >= 0)

    stage.app.shutdown()
    _ = remove_file(flscn_path)


def test_export_web_tweaks_json_all_control_types() raises:
    var stage = Stage3D(
        "TrackB Tweaks Export",
        width=160,
        height=120,
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
    )
    _ = stage.tweak_number("lighting.exposure", Float32(1.25), Float32(0.2), Float32(4.0), Float32(0.05))
    _ = stage.tweak_int("scene.subdivs", 4, 1, 16)
    _ = stage.tweak_toggle("lookdev.toon", True)
    _ = stage.tweak_choice("lookdev.palette", ["warm", "cool", "noir"], 2)
    _ = stage.tweak_action("scene.reset")
    _ = stage.tweak_color("material.tint", Vec3(0.25, 0.5, 0.75))
    _ = stage.tweak_vec3("rig.offset", Vec3(1.0, -2.0, 3.0), Float32(-10.0), Float32(10.0), Float32(0.25))

    var json_str = stage.export_web_tweaks_json()
    var bytes = List[UInt8](json_str.as_bytes())
    var doc = parse_json(bytes)
    assert_true(doc.valid and doc.root >= 0, "export_web_tweaks_json must emit valid JSON")
    assert_equal(doc.integer(doc.object_get(doc.root, "version"), 0), 1)
    var ctrls = doc.object_get(doc.root, "controls")
    assert_equal(doc.array_size(ctrls), 7, "color and vec3 triplets should coalesce into 1 control each")

    # 0: number
    var c0 = doc.at(ctrls, 0)
    assert_equal(doc.text(doc.object_get(c0, "kind"), ""), "number")
    assert_equal(doc.text(doc.object_get(c0, "group"), ""), "lighting")
    assert_equal(doc.text(doc.object_get(c0, "label"), ""), "exposure")

    # 1: integer
    var c1 = doc.at(ctrls, 1)
    assert_equal(doc.text(doc.object_get(c1, "kind"), ""), "integer")

    # 2: toggle
    var c2 = doc.at(ctrls, 2)
    assert_equal(doc.text(doc.object_get(c2, "kind"), ""), "toggle")
    assert_true(doc.boolean(doc.object_get(c2, "value"), False))

    # 3: choice
    var c3 = doc.at(ctrls, 3)
    assert_equal(doc.text(doc.object_get(c3, "kind"), ""), "choice")
    assert_equal(doc.integer(doc.object_get(c3, "value"), -1), 2)
    assert_equal(doc.array_size(doc.object_get(c3, "options")), 3)

    # 4: action
    var c4 = doc.at(ctrls, 4)
    assert_equal(doc.text(doc.object_get(c4, "kind"), ""), "action")

    # 5: coalesced color
    var c5 = doc.at(ctrls, 5)
    assert_equal(doc.text(doc.object_get(c5, "kind"), ""), "color")
    assert_equal(doc.text(doc.object_get(c5, "name"), ""), "material.tint")
    assert_equal(doc.array_size(doc.object_get(c5, "value")), 3)

    # 6: coalesced vec3
    var c6 = doc.at(ctrls, 6)
    assert_equal(doc.text(doc.object_get(c6, "kind"), ""), "vec3")
    assert_equal(doc.text(doc.object_get(c6, "name"), ""), "rig.offset")
    assert_equal(doc.array_size(doc.object_get(c6, "value")), 3)
    stage.app.shutdown()


def test_web_template_shadows_lookdev_and_auto_tweaks_markers() raises:
    var html_bytes = read_bytes("tools/sketch_web.html")
    assert_true(len(html_bytes) > 10000, "tools/sketch_web.html must exist")
    var html = String(unsafe_from_utf8=html_bytes)

    # Default shadows are no longer gated on `moduleSource` (guarded only on WebGL2 `gl` vs WebGPU Tier-1)
    assert_true(
        html.find("shadows = gl ? createFlintShadows(gl, shader) : noopShadows;").or_else(-1) >= 0
    )
    assert_true(html.find("fitDefaultSunShadow(frames[0].draws);").or_else(-1) >= 0)
    assert_true(html.find("moduleSource ? createFlintShadows").or_else(-1) < 0)

    # WebGL2 lookdev parity uniforms & declarative TweakPanel + scoped runtime namespace
    assert_true(html.find("uniform vec4 lookdevToon, lookdevGlass, lookdevWater, lookdevWaterTint, lookdevBloom;").or_else(-1) >= 0)
    assert_true(html.find("mountDeclarativeTweaks(").or_else(-1) >= 0)
    assert_true(html.find("window.FlintWebRuntime").or_else(-1) >= 0)
    assert_true(html.find("window.flintTweaks").or_else(-1) >= 0)
    assert_true(html.find('id="flint-meta"').or_else(-1) >= 0)
    assert_true(html.find('id="flint-tweaks"').or_else(-1) >= 0)


def main() raises:
    test_typed_state_schema_and_native_behavior_scene()
    test_stage_export_flscn_studio_roundtrip()
    test_export_web_tweaks_json_all_control_types()
    test_web_template_shadows_lookdev_and_auto_tweaks_markers()
    print("[PASS] test_flint_v5_trackb_web")
