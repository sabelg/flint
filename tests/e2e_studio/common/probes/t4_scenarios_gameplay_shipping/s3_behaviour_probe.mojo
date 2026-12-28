from std.ffi import external_call
from std.sys import argv
from flint.ai import (
    BT_ABORT_LOWER_PRIORITY,
    BT_CMP_GT,
    BT_RUNNING,
    BT_SUCCESS,
    BehaviorTree,
    Blackboard,
    BtExecutionState,
)
from flint.ai.behavior_tree import BehaviorTreeComponent
from flint.app.engine_app import AppConfig, EngineApp
from flint.app.hot_reload import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2, HotReloadHost, PodComponentSchema
from flint.audio.plugin import AudioPlugin
from flint.audio.server import AudioServer, BUS_SFX
from flint.core.math import Vec3
from flint.nav.navmesh import NavMesh
from flint.nav.plugin import NavPlugin
from flint.physics.character import CharacterControllerConfig
from flint.physics.plugin import (
    CharacterControllerComponent,
    ColliderComponent,
    OnEnter,
    OnExit,
    PhysicsPlugin,
    RigidBodyComponent,
    TriggerEventsResource,
    entity_from_body,
)
from flint.physics.world import PhysicsWorld
from flint.platform.audio import decode_wav
from flint.platform.input import InputState
from flint.render.plugin import CameraComponent, RenderPluginStateResource
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, PrevGlobalTransform, TransformPlugin
from flint.studio.studio_app import COLLIDER_BOX, FlintStudioState, PIE_PLAYING
from flint.ui.hud import game_hud
from e2e_studio.common.studio_test_utils import read_bytes, write_minimal_wav, write_text

def main() raises:
    var args = argv()
    if len(args) < 5:
        raise Error("usage: s3_behaviour_probe <proj_dir> <flint_sh> <gameplay.so> <tmp_wav>")
    var proj_dir = String(args[1])
    var flint_sh = String(args[2])
    var so_path = String(args[3])
    var wav_path = String(args[4])
    if Int(FLINT_PLUGIN_API_VERSION) != 2:
        raise Error("expected FLINT_PLUGIN_API_VERSION == 2")
    if not write_minimal_wav(wav_path, 0.15, 48000, 2):
        raise Error("failed writing s3 wav")
    var wav = decode_wav(read_bytes(wav_path))
    if not wav.valid:
        raise Error("invalid s3 wav")

    # Verify NavPlugin & AudioPlugin startup lifecycle on EngineApp (before startup())
    var aux_app = EngineApp(AppConfig(title="s3_nav_aud_aux", headless=True, worker_threads=0))
    aux_app.add_plugin(TransformPlugin())
    aux_app.add_plugin(PhysicsPlugin(gravity=0.0))
    aux_app.add_plugin(NavPlugin())
    aux_app.add_plugin(AudioPlugin(headless=True))
    aux_app.startup()
    var aux_floor = aux_app.world.spawn()
    _ = aux_app.world.insert[LocalTransform](aux_floor, LocalTransform(Vec3(0.0, -0.5, 0.0)))
    _ = aux_app.world.insert[GlobalTransform](aux_floor, GlobalTransform())
    _ = aux_app.world.insert[PrevGlobalTransform](aux_floor, PrevGlobalTransform())
    _ = aux_app.world.insert[ColliderComponent](aux_floor, ColliderComponent.box(Vec3(10.0, 0.5, 10.0)))
    _ = aux_app.world.insert[RigidBodyComponent](aux_floor, RigidBodyComponent.static_body())
    aux_app.step_one_frame(Float32(1.0 / 60.0))
    var aux_pw = aux_app.resources.get_ptr[PhysicsWorld]()
    if not aux_pw:
        raise Error("aux_app missing PhysicsWorld")
    var aux_nm = NavMesh.build_from_physics(aux_pw.value()[unsafe_offset=0])
    var aux_path = aux_nm.find_path(Vec3(-4.0, 0.0, 0.0), Vec3(4.0, 0.0, 0.0))
    if aux_nm.poly_count() <= 0 or not aux_path.found or len(aux_path.waypoints) < 2:
        raise Error("NavPlugin/NavMesh bake & query failed in aux_app")
    aux_app.shutdown()

    var studio = FlintStudioState(
        headless=True, width=320, height=180, worker_threads=0, project_root=proj_dir
    )
    studio.look_at(Vec3(-6.5, 4.2, -9.5), Vec3(0.0, 1.0, 0.0))

    _ = studio.spawn_entity(
        "S3Floor",
        position=Vec3(0.0, -0.5, 0.0),
        scale=Vec3(20.0, 1.0, 20.0),
        collider_kind=COLLIDER_BOX,
        collider_half_extents=Vec3(10.0, 0.5, 10.0),
        mass=0.0,
        record_undo=False,
    )

    var schema = PodComponentSchema("EnemyStats", 8)
    var host = HotReloadHost()
    if not host.load_or_reload(so_path, studio.app.world, studio.app.resources):
        raise Error("HotReloadHost.load_or_reload (v1) failed: " + host.last_error)
    var api_v2 = FlintPluginApiV2()
    if host.reload_generation != 1 or host.step(studio.app.world, studio.app.resources, Float32(1.0 / 60.0)) != 1:
        raise Error("gameplay.so v1 generation or step mismatch")

    var cam_e = studio.app.world.spawn()
    _ = studio.app.world.insert[LocalTransform](cam_e, LocalTransform(Vec3(0.0, 4.0, -8.0)))
    _ = studio.app.world.insert[GlobalTransform](cam_e, GlobalTransform())
    _ = studio.app.world.insert[PrevGlobalTransform](cam_e, PrevGlobalTransform())
    _ = studio.app.world.insert[CameraComponent](cam_e, CameraComponent(fov_y_deg=60.0, active=True))

    var goal_e = studio.app.world.spawn()
    _ = studio.app.world.insert[LocalTransform](goal_e, LocalTransform(Vec3(2.0, 1.0, 0.0)))
    _ = studio.app.world.insert[GlobalTransform](goal_e, GlobalTransform())
    _ = studio.app.world.insert[PrevGlobalTransform](goal_e, PrevGlobalTransform())
    _ = studio.app.world.insert[ColliderComponent](goal_e, ColliderComponent.box(Vec3(0.8, 1.5, 0.8), is_trigger=True))

    var kcc_cfg = CharacterControllerConfig()
    kcc_cfg.gravity = 0.0
    var player_e = studio.app.world.spawn()
    _ = studio.app.world.insert[LocalTransform](player_e, LocalTransform(Vec3(0.0, 1.0, 0.0)))
    _ = studio.app.world.insert[GlobalTransform](player_e, GlobalTransform())
    _ = studio.app.world.insert[PrevGlobalTransform](player_e, PrevGlobalTransform())
    _ = studio.app.world.insert[CharacterControllerComponent](
        player_e, CharacterControllerComponent(Vec3(0.0, 1.0, 0.0), kcc_cfg, Vec3(6.0, 0.0, 0.0))
    )

    var enemy_e = studio.app.world.spawn()
    _ = studio.app.world.insert[LocalTransform](enemy_e, LocalTransform(Vec3(5.0, 0.0, 0.0)))
    _ = studio.app.world.insert[GlobalTransform](enemy_e, GlobalTransform())
    _ = studio.app.world.insert[PrevGlobalTransform](enemy_e, PrevGlobalTransform())
    _ = studio.app.world.insert[BehaviorTreeComponent](enemy_e, BehaviorTreeComponent())

    var bb = Blackboard()
    var k_alert = bb.def_key("alert", Float32(0.0))
    var bt = BehaviorTree()
    _ = bt.begin_selector()
    _ = bt.begin_sequence()
    _ = bt.add_blackboard_cmp(k_alert, BT_CMP_GT, Float32(0.5), BT_ABORT_LOWER_PRIORITY)
    _ = bt.add_action(10)
    bt.end_composite()
    _ = bt.add_action(2)
    bt.end_composite()
    var bt_st = BtExecutionState()
    bt_st.set_action_status(2, BT_RUNNING)
    bt_st.set_action_status(10, BT_SUCCESS)
    var bt_r1 = bt.tick(bb, bt_st, Float32(1.0 / 60.0))
    bb.set_float(k_alert, Float32(1.0))
    var bt_r2 = bt.tick(bb, bt_st, Float32(1.0 / 60.0))
    if not studio.app.world.has[BehaviorTreeComponent](enemy_e) or bt_r1 != BT_RUNNING or bt_r2 != BT_SUCCESS:
        raise Error("BehaviorTreeComponent/BT tick failed")

    # Bake & query NavMesh on Studio world before PIE
    studio.render_editor_frame(320, 180)
    var st_pw = studio.app.resources.get_ptr[PhysicsWorld]()
    if not st_pw:
        raise Error("studio missing PhysicsWorld")
    var st_nm = NavMesh.build_from_physics(st_pw.value()[unsafe_offset=0])
    var st_path = st_nm.find_path(Vec3(-4.0, 0.0, 0.0), Vec3(4.0, 0.0, 0.0))
    if st_nm.poly_count() <= 0 or not st_path.found or len(st_path.waypoints) < 2:
        raise Error("Studio NavMesh bake/query failed")

    if not studio.pie_play() or studio.pie.mode != PIE_PLAYING:
        raise Error("pie_play failed")

    # Exercise PIE loop: KCC triggers (OnEnter + OnExit + entity_from_body)
    var cursor = 0
    var saw_enter = False
    var saw_exit = False
    for _ in range(60):
        _ = studio.step_pie_frame(Float32(1.0 / 60.0))
        studio.render_editor_frame(320, 180, dt=Float32(1.0 / 60.0))
        var tevs = studio.app.resources.get_ptr[TriggerEventsResource]().value()[unsafe_offset=0].events.read_since(cursor)
        for i in range(len(tevs)):
            if OnEnter(tevs[i], goal_e, studio.app.world, studio.app.resources):
                if entity_from_body(tevs[i].body_id, studio.app.resources) == player_e:
                    saw_enter = True
            if OnExit(tevs[i], goal_e, studio.app.world, studio.app.resources):
                if entity_from_body(tevs[i].body_id, studio.app.resources) == player_e:
                    saw_exit = True
        if saw_enter and saw_exit:
            break
    if not saw_enter or not saw_exit:
        raise Error("KCC trigger OnEnter/OnExit failed: enter=" + String(saw_enter) + " exit=" + String(saw_exit))

    # Perform real edit -> flint.sh gameplay-so rebuild -> HotReloadHost.load_or_reload (v1 -> v2) during PIE without restarting Studio
    var ents_before_reload = studio.app.world.entity_count()
    var v2_src = String("from flint.app.hot_reload import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2, PodComponentSchema\n\n")
    v2_src += "@export(\"flint_plugin_api_version\")\n"
    v2_src += "def flint_plugin_api_version() abi(\"C\") -> UInt32:\n"
    v2_src += "    return FLINT_PLUGIN_API_VERSION\n\n"
    v2_src += "@export(\"flint_plugin_on_load\")\n"
    v2_src += "def flint_plugin_on_load(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi(\"C\") -> Int32:\n"
    v2_src += "    return 0\n\n"
    v2_src += "@export(\"flint_plugin_on_step\")\n"
    v2_src += "def flint_plugin_on_step(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _dt: Float32) abi(" + '"C"' + ") -> Int32:\n"
    v2_src += "    return 2\n\n"
    v2_src += "@export(\"flint_plugin_on_unload\")\n"
    v2_src += "def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi(\"C\") -> None:\n"
    v2_src += "    pass\n"
    if not write_text(proj_dir + "/src/gameplay.mojo", v2_src):
        raise Error("failed writing v2 gameplay.mojo")
    var rebuild_cmd = "cd '" + proj_dir + "' && bash '" + flint_sh + "' gameplay-so >/dev/null 2>&1"
    if external_call["system", Int32](rebuild_cmd.as_c_string_span()) != 0:
        raise Error("flint.sh gameplay-so rebuild (v2) failed")
    if not host.load_or_reload(so_path, studio.app.world, studio.app.resources):
        raise Error("HotReloadHost.load_or_reload (v2) failed: " + host.last_error)
    if (
        host.reload_generation != 2
        or host.step(studio.app.world, studio.app.resources, Float32(1.0 / 60.0)) != 2
        or studio.app.world.entity_count() != ents_before_reload
        or not studio.app.world.is_alive(player_e)
    ):
        raise Error("v2 hot-reload during PIE failed to update step or preserve world state")

    # Verify Shift+F1 releases game camera possession back to editor camera override in PIE
    var rps = studio.app.resources.get_ptr[RenderPluginStateResource]()
    if not rps or rps.value()[unsafe_offset=0].editor_camera_override:
        raise Error("PIE did not possess game camera (expected editor_camera_override == False)")
    var inp = InputState()
    inp.begin_frame()
    inp.set_logical_key(340, True)  # Left Shift
    inp.set_logical_key(290, True)  # F1
    _ = studio.process_editor_input(inp, Float32(1.0 / 60.0))
    studio.render_editor_frame(320, 180, dt=Float32(1.0 / 60.0))
    var rps_after = studio.app.resources.get_ptr[RenderPluginStateResource]()
    if not rps_after or not rps_after.value()[unsafe_offset=0].editor_camera_override:
        raise Error("Shift+F1 did not restore editor_camera_override == True during PIE")

    # Verify AudioServer playback before stop_all()
    var audio_srv = studio.app.resources.get_ptr_mut[AudioServer]()
    if not audio_srv:
        raise Error("studio missing AudioServer")
    var aid = audio_srv.value()[unsafe_offset=0].register_wav_asset(wav)
    var sh = audio_srv.value()[unsafe_offset=0].play_2d(aid, volume=0.5, bus_id=BUS_SFX, looping=True)
    if not studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].rt_running:
        var out_lr = List[Float32]()
        studio.app.resources.get_ptr_mut[AudioServer]().value()[unsafe_offset=0].render_offline_quantum(out_lr, 256)
    for _ in range(10):
        _ = studio.step_pie_frame(Float32(1.0 / 60.0))
        if studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].active_logical_count() >= 1:
            break
        if studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].rt_running:
            _ = external_call["usleep", Int32](UInt32(2000))
    if not sh.is_valid() or studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].active_logical_count() < 1:
        raise Error("AudioServer.play_2d did not start sound before stop_all()")
    studio.app.resources.get_ptr_mut[AudioServer]().value()[unsafe_offset=0].stop_all()
    if not studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].rt_running:
        var out_lr = List[Float32]()
        studio.app.resources.get_ptr_mut[AudioServer]().value()[unsafe_offset=0].render_offline_quantum(out_lr, 256)
    for _ in range(10):
        _ = studio.step_pie_frame(Float32(1.0 / 60.0))
        if studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].active_logical_count() == 0:
            break
        if studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].rt_running:
            _ = external_call["usleep", Int32](UInt32(2000))
    if studio.app.resources.get_ptr[AudioServer]().value()[unsafe_offset=0].active_logical_count() != 0:
        raise Error("AudioServer.stop_all() did not clear active logical emitters")

    _ = game_hud(studio.ui_ctx, 100, 100, 0)

    if not studio.pie_stop():
        raise Error("pie_stop failed")
    if not host.unload(studio.app.world, studio.app.resources):
        raise Error("HotReloadHost.unload failed: " + host.last_error)
    studio.shutdown()
    if schema.byte_size != 8 or api_v2.version != 2:
        raise Error("Scenario 3 schema/api_v2 assertions failed")
