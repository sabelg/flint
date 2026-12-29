from std.sys import argv
from flint.app.engine_app import AppConfig, EngineApp
from flint.core.math import Vec3
from flint.nav.navmesh import NavMesh
from flint.nav.plugin import NavPlugin
from flint.physics.plugin import ColliderComponent, PhysicsPlugin, RigidBodyComponent
from flint.physics.world import PhysicsWorld
from flint.platform.input import InputState
from flint.render.aaa_clustered_lights import AAA_LIGHT_SPOT
from flint.render.plugin import EnvironmentComponent, SpotLightComponent
from flint.render.render_world import RenderWorld
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, PrevGlobalTransform, TransformPlugin
from flint.studio.studio_app import COLLIDER_BOX, FlintStudioState, PIE_PLAYING
from flint.ui.context import UI_KEY_ESCAPE, UI_KEY_LEFT_CTRL, UiContext

def main() raises:
    var args = argv()
    if len(args) < 2:
        raise Error("usage: s1_probe <scene_out.flscn>")
    var scene_path = String(args[1])

    # 1. Verify NavPlugin startup lifecycle on EngineApp (before startup()) + NavMesh bake/query
    var nav_app = EngineApp(AppConfig(title="s1_nav_check", headless=True, worker_threads=0))
    nav_app.add_plugin(TransformPlugin())
    nav_app.add_plugin(PhysicsPlugin(gravity=0.0))
    nav_app.add_plugin(NavPlugin())
    nav_app.startup()
    var nav_floor = nav_app.world.spawn()
    _ = nav_app.world.insert[LocalTransform](nav_floor, LocalTransform(Vec3(0.0, -0.5, 0.0)))
    _ = nav_app.world.insert[GlobalTransform](nav_floor, GlobalTransform())
    _ = nav_app.world.insert[PrevGlobalTransform](nav_floor, PrevGlobalTransform())
    _ = nav_app.world.insert[ColliderComponent](nav_floor, ColliderComponent.box(Vec3(10.0, 0.5, 10.0)))
    _ = nav_app.world.insert[RigidBodyComponent](nav_floor, RigidBodyComponent.static_body())
    nav_app.step_one_frame(Float32(1.0 / 60.0))
    var npw = nav_app.resources.get_ptr[PhysicsWorld]()
    if not npw:
        raise Error("nav_app missing PhysicsWorld")
    var nm_app = NavMesh.build_from_physics(npw.value()[unsafe_offset=0])
    var p_app = nm_app.find_path(Vec3(-4.0, 0.0, 0.0), Vec3(4.0, 0.0, 0.0))
    if nm_app.poly_count() <= 0 or not p_app.found or len(p_app.waypoints) < 2:
        raise Error("NavPlugin/NavMesh bake & path query failed")
    nav_app.shutdown()

    # 2. Author 3D lit level + TriggerVolume + NavMesh in FlintStudioState
    var studio = FlintStudioState(headless=True, width=320, height=180, worker_threads=0)

    _ = studio.spawn_entity(
        "GroundFloor",
        position=Vec3(0.0, -0.5, 0.0),
        scale=Vec3(20.0, 1.0, 20.0),
        collider_kind=COLLIDER_BOX,
        collider_half_extents=Vec3(10.0, 0.5, 10.0),
        mass=0.0,
        record_undo=False,
    )

    var env_e = studio.app.world.spawn()
    _ = studio.app.world.insert[LocalTransform](env_e, LocalTransform(Vec3()))
    _ = studio.app.world.insert[GlobalTransform](env_e, GlobalTransform())
    _ = studio.app.world.insert[PrevGlobalTransform](env_e, PrevGlobalTransform())
    _ = studio.app.world.insert[EnvironmentComponent](env_e, EnvironmentComponent())

    var spot_e = studio.app.world.spawn()
    _ = studio.app.world.insert[LocalTransform](spot_e, LocalTransform(Vec3(0.0, 5.0, 0.0)))
    _ = studio.app.world.insert[GlobalTransform](spot_e, GlobalTransform())
    _ = studio.app.world.insert[PrevGlobalTransform](spot_e, PrevGlobalTransform())
    _ = studio.app.world.insert[SpotLightComponent](spot_e, SpotLightComponent())

    var trig_e = studio.app.world.spawn()
    _ = studio.app.world.insert[LocalTransform](trig_e, LocalTransform(Vec3(2.0, 1.0, 0.0)))
    _ = studio.app.world.insert[GlobalTransform](trig_e, GlobalTransform())
    _ = studio.app.world.insert[PrevGlobalTransform](trig_e, PrevGlobalTransform())
    _ = studio.app.world.insert[ColliderComponent](trig_e, ColliderComponent.box(Vec3(1.0, 1.0, 1.0), is_trigger=True))

    # Propagate GlobalTransform & verify EnvironmentComponent + SpotLightComponent extraction BEFORE before_hash
    studio.render_editor_frame(320, 180)
    var rw_ptr = studio.app.resources.get_ptr[RenderWorld]()
    if not rw_ptr:
        raise Error("render_editor_frame missing RenderWorld")
    ref lights = rw_ptr.value()[unsafe_offset=0].cluster_lights
    var has_spot = False
    for li in range(len(lights)):
        if (
            lights[li].kind == AAA_LIGHT_SPOT
            and abs(lights[li].position.x) < Float32(0.01)
            and abs(lights[li].position.y - Float32(5.0)) < Float32(0.01)
            and abs(lights[li].position.z) < Float32(0.01)
        ):
            has_spot = True
            break
    if not has_spot:
        raise Error("render_editor_frame failed to extract SpotLightComponent light at (0,5,0)")
    if studio.registry.find_by_name("EnvironmentComponent") < 0 or studio.registry.find_by_name("SpotLightComponent") < 0:
        raise Error("EnvironmentComponent or SpotLightComponent missing from registry")

    var pw_ptr = studio.app.resources.get_ptr[PhysicsWorld]()
    if not pw_ptr:
        raise Error("studio missing PhysicsWorld")
    var nm = NavMesh.build_from_physics(pw_ptr.value()[unsafe_offset=0])
    var nav_path = nm.find_path(Vec3(-4.0, 0.0, 0.0), Vec3(4.0, 0.0, 0.0))
    if nm.poly_count() <= 0 or not nav_path.found or len(nav_path.waypoints) < 2:
        raise Error("Studio NavMesh bake/query failed")

    var before_count = studio.app.world.entity_count()
    var before_hash = studio.state_hash()

    # 3. Verify UiContext.wants_keyboard() capture barrier blocks Del/E/Ctrl+Q in studio.process_editor_input
    studio.select_entity(Int(trig_e.index))
    var name_buf = String("Level01")
    var ui_drv = InputState()
    ui_drv.begin_frame()
    ui_drv.move_mouse(800.0, 500.0)
    studio.ui_ctx.begin_frame(ui_drv, 1000.0, 700.0)
    _ = studio.ui_ctx.text_input("s1_lvl_name", name_buf, 200.0)
    var ti_rect = studio.ui_ctx.last_item_rect
    studio.ui_ctx.end_frame()

    ui_drv.begin_frame()
    ui_drv.move_mouse(ti_rect.center_x(), ti_rect.center_y())
    ui_drv.set_mouse(0, True)
    studio.ui_ctx.begin_frame(ui_drv, 1000.0, 700.0)
    _ = studio.ui_ctx.text_input("s1_lvl_name", name_buf, 200.0)
    studio.ui_ctx.end_frame()
    ui_drv.set_mouse(0, False)
    if not studio.ui_ctx.wants_keyboard() or not studio.ui_ctx.wants_mouse():
        raise Error("studio.ui_ctx text_input did not activate wants_keyboard()/wants_mouse()")

    var cap_inp = InputState()
    cap_inp.begin_frame()
    cap_inp.set_logical_key(261, True)  # Delete
    cap_inp.set_logical_key(69, True)   # 'E'
    cap_inp.set_logical_key(UI_KEY_LEFT_CTRL, True)
    cap_inp.set_logical_key(81, True)   # Ctrl+Q
    if not studio.process_editor_input(cap_inp, Float32(1.0 / 60.0)):
        raise Error("Ctrl+Q quit while studio.ui_ctx.wants_keyboard() was True")
    if studio.app.world.entity_count() != before_count or studio.state_hash() != before_hash:
        raise Error("Delete/hotkey mutated world while studio.ui_ctx.wants_keyboard() was True")

    # Unfocus UI text input with Esc so normal editor input resumes
    ui_drv.begin_frame()
    ui_drv.set_logical_key(UI_KEY_ESCAPE, True)
    studio.ui_ctx.begin_frame(ui_drv, 1000.0, 700.0)
    _ = studio.ui_ctx.text_input("s1_lvl_name", name_buf, 200.0)
    studio.ui_ctx.end_frame()
    ui_drv.set_logical_key(UI_KEY_ESCAPE, False)
    if studio.ui_ctx.wants_keyboard():
        raise Error("Esc did not blur studio.ui_ctx text_input")

    # 4. Esc in Edit mode MUST NOT quit; Esc + Del during PIE with entity selected MUST NOT delete/quit
    var ed_inp = InputState()
    ed_inp.begin_frame()
    ed_inp.keys[UI_KEY_ESCAPE] = True
    ed_inp.pressed[UI_KEY_ESCAPE] = True
    if not studio.process_editor_input(ed_inp, Float32(1.0 / 60.0)):
        raise Error("bare Esc unexpectedly signaled quit")
    ed_inp.keys[UI_KEY_ESCAPE] = False

    studio.select_entity(Int(trig_e.index))
    if studio.selected_count() < 1:
        raise Error("failed to select trig_e before PIE")
    if not studio.pie_play() or studio.pie.mode != PIE_PLAYING:
        raise Error("pie_play failed")

    var pie_inp = InputState()
    pie_inp.begin_frame()
    pie_inp.set_logical_key(UI_KEY_ESCAPE, True)
    pie_inp.set_logical_key(261, True)  # Delete
    if not studio.process_editor_input(pie_inp, Float32(1.0 / 60.0)):
        raise Error("Esc during PIE signaled quit")
    if studio.app.world.entity_count() != before_count or studio.state_hash() != before_hash:
        raise Error("PIE Esc/Del mutated world during PIE before pie_stop()")

    if not studio.pie_stop():
        raise Error("pie_stop failed")
    if studio.state_hash() != before_hash:
        raise Error("PIE Esc/Del leaked mutation into editor world after pie_stop()")

    if not studio.scene.save_flscn_file(scene_path, studio.app.world, studio.registry):
        raise Error("save_flscn_file failed")
    studio.shutdown()

    # Restart fresh FlintStudioState and reload unchanged
    var studio2 = FlintStudioState(headless=True, width=320, height=180, worker_threads=0)
    _ = studio2.scene.load_flscn_file(scene_path, studio2.app.world, studio2.registry)
    if studio2.app.world.entity_count() != before_count or studio2.state_hash() != before_hash:
        raise Error("reloaded lit level count/hash mismatch")
    studio2.shutdown()
