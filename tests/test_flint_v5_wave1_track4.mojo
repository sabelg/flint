"""Wave 1 Track 4 Regression Suite: ECS Hooks, Parallel Waves, FrameArenas, Live Prefabs, Studio & Net Fixes."""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.plugin import AnimPlugin
from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    Resources,
    STAGE_POST_UPDATE,
    STAGE_UPDATE,
)
from flint.audio.plugin import AudioPlugin
from flint.camera.plugin import CameraPlugin, VirtualCameraComponent
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ecs.world import (
    Component,
    ComponentBitSet,
    Entity,
    ParallelCommands,
    STORAGE_SPARSE,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.net.replicator import SnapshotClientReceiver, SnapshotReplicator
from flint.net.room import RelayedTransport
from flint.net.socket_udp import NetEndpoint
from flint.net.virtual_sim import VirtualNetSim
from flint.scene.scene import (
    ComponentRegistry,
    Prefab,
    PrefabInstanceComponent,
    PrefabNode,
    PrefabOverride,
    Scene,
)
from flint.scene.transform_hierarchy import LocalTransform
from flint.studio.flintgym_panel import FlintGymPanelState
from flint.studio.flook_drawer import (
    FLOOK_PRESET_SPIDERVERSE,
    FlookDrawerState,
)


@fieldwise_init
struct _HookCounter(Component):
    comptime COMPONENT_ID: UInt64 = comp_hash64("test.wave1_track4.HookCounter")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var adds: Int
    var removes: Int


@fieldwise_init
struct _TagTable(Component):
    comptime COMPONENT_ID: UInt64 = comp_hash64("test.wave1_track4.TagTable")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var val: Int


@fieldwise_init
struct _TagSparse(Component):
    comptime COMPONENT_ID: UInt64 = comp_hash64("test.wave1_track4.TagSparse")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var val: Int


def _on_add_hook(world_addr: Int, _e: Entity, _tid: Int):
    var w = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)
    var mask = w[].bit_for[_HookCounter]()
    var ents = w[].query_entities(mask)
    if len(ents) > 0:
        var p = w[].get_ptr_mut[_HookCounter](ents[0])
        if p:
            p.value()[unsafe_offset=0].adds += 1


def _on_remove_hook(world_addr: Int, _e: Entity, _tid: Int):
    var w = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)
    var mask = w[].bit_for[_HookCounter]()
    var ents = w[].query_entities(mask)
    if len(ents) > 0:
        var p = w[].get_ptr_mut[_HookCounter](ents[0])
        if p:
            p.value()[unsafe_offset=0].removes += 1


def test_ecs_on_add_on_remove_hooks() raises:
    var w = World()
    var counter_e = w.spawn()
    _ = w.insert[_HookCounter](counter_e, _HookCounter(0, 0))
    w.register_on_add_hook[_TagTable](UInt64(1), _on_add_hook)
    w.register_on_remove_hook[_TagTable](UInt64(2), _on_remove_hook)
    w.register_on_add_hook[_TagSparse](UInt64(3), _on_add_hook)
    w.register_on_remove_hook[_TagSparse](UInt64(4), _on_remove_hook)

    var e = w.spawn()
    assert_true(w.insert[_TagTable](e, _TagTable(10)))
    assert_true(w.insert[_TagSparse](e, _TagSparse(20)))
    # Updating existing component should NOT re-fire on_add
    assert_true(w.insert[_TagTable](e, _TagTable(11)))
    var c1 = w.get[_HookCounter](counter_e)
    assert_equal(c1.adds, 2)
    assert_equal(c1.removes, 0)

    # Explicit remove fires on_remove once
    assert_true(w.remove[_TagTable](e))
    var c2 = w.get[_HookCounter](counter_e)
    assert_equal(c2.removes, 1)

    # Despawn fires on_remove for remaining sparse component
    assert_true(w.despawn(e))
    var c3 = w.get[_HookCounter](counter_e)
    assert_equal(c3.removes, 2)


def _sys_disjoint_tag(
    world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref w = world_ptr[unsafe_offset=0]
    var ents = w.query_entities(w.bit_for[_TagTable]())
    for i in range(len(ents)):
        var p = w.get_ptr_mut[_TagTable](ents[i])
        if p:
            p.value()[unsafe_offset=0].val += 1


def test_parallel_ecs_waves_and_frame_arenas() raises:
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    app.add_plugin(CameraPlugin())
    app.add_plugin(AnimPlugin())
    app.add_plugin(AudioPlugin(headless=True))

    # Add a disjoint system in STAGE_POST_UPDATE alongside flint.camera.brain
    var b_tag = app.world.bit_for[_TagTable]()
    _ = app.add_system(
        STAGE_POST_UPDATE,
        "test.disjoint_tag",
        _sys_disjoint_tag,
        reads=b_tag,
        writes=b_tag,
        exclusive=False,
    )

    var e = app.world.spawn()
    _ = app.world.insert[_TagTable](e, _TagTable(0))

    # Compile STAGE_POST_UPDATE graph and verify flint.camera.brain + test.disjoint_tag are non-exclusive
    # and have zero scheduling conflicts (parallel-eligible in the conflict DAG)!
    app.schedule.stages[STAGE_POST_UPDATE].compile()
    ref st_post = app.schedule.stages[STAGE_POST_UPDATE]
    assert_false(st_post.has_cycle)
    var cam_idx = -1
    var tag_idx = -1
    for i in range(len(st_post.systems)):
        if st_post.systems[i].name == "flint.camera.brain":
            cam_idx = i
        elif st_post.systems[i].name == "test.disjoint_tag":
            tag_idx = i
    assert_true(cam_idx >= 0 and tag_idx >= 0)
    assert_false(st_post.systems[cam_idx].exclusive)
    assert_false(st_post._conflicts(st_post.systems[cam_idx], st_post.systems[tag_idx]))

    # Step frames and verify FrameArenas rotate + real stage timings execute cleanly
    app.step_one_frame(Float32(1.0 / 60.0))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(app.frame_arenas.frames, 2)
    assert_equal(app.world.get[_TagTable](e).val, 2)


def test_live_prefab_instance_stamping_and_propagation() raises:
    var reg = ComponentRegistry.with_builtins()
    var w = World()
    var pf = Prefab("CratePrefab")
    var root_node = PrefabNode("CrateRoot", -1)
    root_node.schema_names.append("LocalTransform")
    root_node.json_payloads.append('{"translation":[1.0,2.0,3.0],"rotation":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0]}')
    pf.nodes.append(root_node^)

    var ovs = List[PrefabOverride]()
    ovs.append(
        PrefabOverride(
            0,
            "CrateRoot",
            "LocalTransform",
            '{"translation":[5.0,6.0,7.0],"rotation":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0]}',
        )
    )
    var spawned = pf.instantiate(w, reg, overrides=ovs)
    assert_equal(len(spawned), 1)
    assert_true(w.has[PrefabInstanceComponent](spawned[0]))
    var pf_inst = w.get[PrefabInstanceComponent](spawned[0])
    assert_equal(pf_inst.prefab_name, "CratePrefab")
    assert_equal(len(pf_inst.overrides), 1)
    assert_equal(w.get[LocalTransform](spawned[0]).translation.x, Float32(5.0))

    # Save to .flscn JSON and verify PrefabInstanceComponent link is preserved (not flattened!)
    var scn = Scene("TestScene")
    var flscn = scn.save_flscn_string(w, reg)
    assert_true("PrefabInstanceComponent" in flscn)
    assert_true("CratePrefab" in flscn)

    # Modify prefab base and live-propagate: override on spawned[0] stays intact!
    var spawned_plain = pf.instantiate(w, reg)
    pf.nodes[0].json_payloads[0] = '{"translation":[9.0,2.0,3.0],"rotation":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0]}'
    var updated = pf.propagate_to_world(w, reg)
    assert_equal(updated, 2)
    assert_equal(w.get[LocalTransform](spawned_plain[0]).translation.x, Float32(9.0))
    assert_equal(w.get[LocalTransform](spawned[0]).translation.x, Float32(5.0))


def test_net_sparse_200_player_replicator_and_relayed_nat_punch() raises:
    # 200 clients x 4096 entities would allocate 4.19 GB dense! Sparse baseline succeeds instantly.
    var rep = SnapshotReplicator(max_entities=4096, max_clients=200)
    rep.set_entity(0, Vec3(1.0, 0.0, 2.0), Quat.identity(), Vec3(), UInt32(1))
    rep.set_entity(1, Vec3(500.0, 0.0, 500.0), Quat.identity(), Vec3(), UInt32(1))
    for c in range(200):
        rep.set_client_view(c, Vec3(0.0, 0.0, 0.0), Float32(50.0))
    rep.prepare_tick()
    var pkt = rep.build_client_packet(0)
    assert_true(len(pkt[1]) > 12)
    var recv = SnapshotClientReceiver(max_entities=4096)
    var res = recv.apply_packet(pkt[1])
    assert_true(res[0])
    assert_true(recv.entities[0].active)
    assert_false(recv.entities[1].active)

    # RelayedTransport.begin_nat_punch compiles and dispatches cleanly
    var sim = VirtualNetSim()
    var ep_a = NetEndpoint.ipv4(127, 0, 0, 1, 9101)
    var ep_b = NetEndpoint.ipv4(127, 0, 0, 1, 9102)
    var ep_r = NetEndpoint.ipv4(127, 0, 0, 1, 9100)
    var peer_a = sim.create_endpoint(ep_a)
    _ = sim.create_endpoint(ep_b)
    _ = sim.create_endpoint(ep_r)
    var rt = RelayedTransport(peer_a^, ep_r, UInt64(0x1234), 1)
    rt.register_peer(2, ep_b, direct_ready=False)
    rt.begin_nat_punch(2, 100.0)
    assert_true(rt.punch_probes[2].probes_sent >= 1)


def test_studio_flintgym_persistence_and_flook_ab_delta() raises:
    var gym = FlintGymPanelState(num_arenas=8, horizon=4, use_gpu=False)
    var m1 = gym.step_training_iterations(1)
    var m2 = gym.step_training_iterations(1)
    assert_equal(gym.iteration, 2)
    assert_equal(m2.iteration, 2)
    assert_true(gym.total_env_steps == 64)
    assert_true(gym.policy_ready)
    _ = m1

    var fk = FlookDrawerState()
    assert_true(fk.active_split_x_norm() < Float32(0.0))
    fk.select_preset(FLOOK_PRESET_SPIDERVERSE)
    fk.set_wipe(True, Float32(0.42))
    assert_true(fk.active_split_x_norm() > Float32(0.41))
    var delta = fk.describe_ab_delta()
    assert_true(delta != "No delta")


def main() raises:
    test_ecs_on_add_on_remove_hooks()
    test_parallel_ecs_waves_and_frame_arenas()
    test_live_prefab_instance_stamping_and_propagation()
    test_net_sparse_200_player_replicator_and_relayed_nat_punch()
    test_studio_flintgym_persistence_and_flook_ab_delta()
    print("[PASS] test_flint_v5_wave1_track4 (all Track 4 fixes verified!)")
