"""Wave 2 (Tracks W2-1 & W2-2) verification suite.

Covers:
  - Track W2-1:
    * Hot-reload live POD schema migration (add/reorder/remove fields in both
      `STORAGE_TABLE` and `STORAGE_SPARSE`, preserving matching fields and zeroing new ones)
    * `PerceptionPlugin` non-exclusive parallel scheduling (`exclusive=False`)
    * `GameRuntimeConfig` wiring `PerceptionPlugin` & opt-in `NetPlugin`
    * `RoomDirectoryRelay` idle room eviction (`evict_idle_rooms`, `rooms_evicted`)
    * `SnapshotReplicator` per-client & global token-bucket bandwidth caps
  - Track W2-2:
    * `.flclip` (`FLCL`) quantized animation compression (48-bit Smallest-Three quat,
      48-bit range-quantized Vec3, constant-track collapse, binary round-trip, `>3x` ratio)
    * ARKit-52 `FacialRigComponent` + `FacialPlugin` (viseme & 3-band audio lip-sync,
      autonomous blinking, morph weight extraction)
    * `SecondaryMotionComponent` wired into `AnimPlugin` (`STAGE_UPDATE`, `exclusive=False`)
"""
from std.collections import List
from std.math import abs, cos, sin
from std.testing import assert_equal, assert_true

from flint.ai.perception_plugin import PerceptionResource
from flint.anim.clip_compress import (
    CompressedAnimClip,
    compress_native_animation,
    pack_quat48,
    quat_angular_error_deg,
    unpack_quat48,
)
from flint.anim.facial import (
    ARKIT_BLENDSHAPE_COUNT,
    ARKIT_EYE_BLINK_LEFT,
    ARKIT_JAW_OPEN,
    ARKIT_MOUTH_FUNNEL,
    ARKIT_MOUTH_SMILE_LEFT,
    FacialRigComponent,
    VISEME_OH,
    VISEME_OU,
    VISEME_PP,
    ARKIT_MOUTH_PUCKER,
    arkit_blendshape_index,
    arkit_blendshape_names,
)
from flint.anim.plugin import AnimPlugin, SecondaryMotionComponent, SkeletonComponent
from flint.anim.pose import SkeletonInstance
from flint.anim.spring_bones import DirectSpringChain
from flint.app.engine_app import AppConfig, EngineApp, STAGE_UPDATE
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins, register_game_codecs
from flint.app.hot_reload import (
    POD_FIELD_F32,
    POD_FIELD_INT,
    PodComponentSchema,
    PodFieldDesc,
    PodSchemaRegistryResource,
)
from flint.assets.cooker_v2 import _classify_asset_ext
from flint.assets.model import INTERP_LINEAR, NativeAnimation, NativeChannel
from flint.core.math import Quat, Vec3
from flint.ecs.world import STORAGE_SPARSE, STORAGE_TABLE, World
from flint.net.plugin import NetConfigResource, NetReplicationResource
from flint.net.replicator import SnapshotReplicator
from flint.net.room import RoomCode, RoomDirectoryRelay, RoomSession
from flint.net.socket_udp import NetEndpoint
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import LocalTransform, TransformPlugin


def test_hot_reload_live_pod_migration_table_and_sparse() raises:
    # 1. TABLE storage: migrate {hp: f32 @ 0, score: i32 @ 4} -> {score: i32 @ 0, shield: f32 @ 4, hp: f32 @ 8}
    var world = World()
    var reg = PodSchemaRegistryResource()

    var v1 = PodComponentSchema("PlayerStats", 8, 4, STORAGE_TABLE)
    assert_true(v1.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(v1.add_field(PodFieldDesc("score", POD_FIELD_INT, 4, 4)))
    assert_true(reg.register_schema(v1.copy()))
    var tid = world.register_pod_component(v1.component_hash, v1.byte_size, v1.alignment, v1.storage_mode)
    assert_true(tid >= 0)

    var e1 = world.spawn_empty()
    var e2 = world.spawn_empty()
    var buf1 = List[UInt8](length=8, fill=0)
    var p1 = Int(buf1.unsafe_ptr())
    Pointer[Float32, MutAnyOrigin](unsafe_from_address=p1)[unsafe_offset=0] = Float32(87.5)
    Pointer[Int32, MutAnyOrigin](unsafe_from_address=p1 + 4)[unsafe_offset=0] = Int32(420)
    assert_true(world.insert_raw_pod(e1, tid, p1))

    var buf2 = List[UInt8](length=8, fill=0)
    var p2 = Int(buf2.unsafe_ptr())
    Pointer[Float32, MutAnyOrigin](unsafe_from_address=p2)[unsafe_offset=0] = Float32(12.25)
    Pointer[Int32, MutAnyOrigin](unsafe_from_address=p2 + 4)[unsafe_offset=0] = Int32(99)
    assert_true(world.insert_raw_pod(e2, tid, p2))

    # Hot-reloaded v2 schema: reorders fields & adds `shield: f32` at offset 4
    var v2 = PodComponentSchema("PlayerStats", 12, 4, STORAGE_TABLE)
    assert_true(v2.add_field(PodFieldDesc("score", POD_FIELD_INT, 0, 4)))
    assert_true(v2.add_field(PodFieldDesc("shield", POD_FIELD_F32, 4, 4)))
    assert_true(v2.add_field(PodFieldDesc("hp", POD_FIELD_F32, 8, 4)))

    var moved_tid = reg.migrate_schema_in_world(world, v2.copy())
    assert_equal(moved_tid, tid)
    assert_equal(reg.last_migrated_entities, 2)
    assert_equal(reg.migration_count, 1)
    assert_equal(world.components[tid].byte_size, 12)

    var out1 = world.get_raw_ptr(e1, tid)
    assert_true(out1 != 0)
    assert_equal(Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=out1)[unsafe_offset=0], Int32(420))
    assert_true(abs(Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=out1 + 4)[unsafe_offset=0]) < Float32(1e-6))
    assert_true(abs(Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=out1 + 8)[unsafe_offset=0] - Float32(87.5)) < Float32(1e-5))

    var out2 = world.get_raw_ptr(e2, tid)
    assert_true(out2 != 0)
    assert_equal(Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=out2)[unsafe_offset=0], Int32(99))
    assert_true(abs(Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=out2 + 8)[unsafe_offset=0] - Float32(12.25)) < Float32(1e-5))

    # 2. SPARSE storage migration
    var sv1 = PodComponentSchema("StatusTag", 8, 4, STORAGE_SPARSE)
    assert_true(sv1.add_field(PodFieldDesc("timer", POD_FIELD_F32, 0, 4)))
    assert_true(sv1.add_field(PodFieldDesc("stacks", POD_FIELD_INT, 4, 4)))
    assert_true(reg.register_schema(sv1.copy()))
    var stid = world.register_pod_component(sv1.component_hash, sv1.byte_size, sv1.alignment, sv1.storage_mode)
    var sbuf = List[UInt8](length=8, fill=0)
    var sp = Int(sbuf.unsafe_ptr())
    Pointer[Float32, MutAnyOrigin](unsafe_from_address=sp)[unsafe_offset=0] = Float32(3.5)
    Pointer[Int32, MutAnyOrigin](unsafe_from_address=sp + 4)[unsafe_offset=0] = Int32(7)
    assert_true(world.insert_raw_pod(e1, stid, sp))

    var sv2 = PodComponentSchema("StatusTag", 12, 4, STORAGE_SPARSE)
    assert_true(sv2.add_field(PodFieldDesc("stacks", POD_FIELD_INT, 0, 4)))
    assert_true(sv2.add_field(PodFieldDesc("timer", POD_FIELD_F32, 4, 4)))
    assert_true(sv2.add_field(PodFieldDesc("power", POD_FIELD_F32, 8, 4)))
    var smoved_tid = reg.migrate_schema_in_world(world, sv2.copy())
    assert_equal(smoved_tid, stid)
    assert_equal(reg.last_migrated_entities, 1)
    assert_equal(reg.migration_count, 2)
    var sout = world.get_raw_ptr(e1, stid)
    assert_true(sout != 0)
    assert_equal(Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=sout)[unsafe_offset=0], Int32(7))
    assert_true(abs(Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sout + 4)[unsafe_offset=0] - Float32(3.5)) < Float32(1e-5))
    assert_true(abs(Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sout + 8)[unsafe_offset=0]) < Float32(1e-6))
    print("[PASS] test_hot_reload_live_pod_migration_table_and_sparse")


def test_game_runtime_perception_and_net_wiring() raises:
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    var cfg = GameRuntimeConfig(
        headless=True,
        enable_perception=True,
        enable_net=True,
        net_max_clients=8,
    )
    add_game_plugins(app, cfg)
    assert_true(app.resources.has[PerceptionResource]())
    assert_true(app.resources.has[NetConfigResource]())
    assert_true(app.resources.has[NetReplicationResource]())

    # Verify PerceptionPlugin is non-exclusive (`exclusive=False`)
    var found_perc = False
    ref sys_list = app.schedule.stages[STAGE_UPDATE].systems
    for i in range(len(sys_list)):
        if sys_list[i].name == "flint.ai.perception":
            found_perc = True
            assert_true(not sys_list[i].exclusive)
    assert_true(found_perc)

    var reg = ComponentRegistry.with_builtins()
    register_game_codecs(reg)
    app.step_one_frame(Float32(1.0 / 60.0))
    app.step_one_frame(Float32(1.0 / 60.0))
    print("[PASS] test_game_runtime_perception_and_net_wiring")


def test_room_eviction_and_replicator_bandwidth_cap() raises:
    # 1. RoomDirectoryRelay idle eviction via VirtualNetSim
    var sim = VirtualNetSim(seed=UInt64(0xCAFE2026), one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var dir_tr = sim.create_ipv4_peer(1, 7700)
    var dir_ep = dir_tr.local_endpoint()
    var host_tr = sim.create_ipv4_peer(2, 7701)
    var dir = RoomDirectoryRelay[VirtualEndpoint](dir_tr^, idle_timeout_ms=5000.0)
    # Matchmaking must authorize the room before the relay accepts a signed CREATE.
    var seed = UInt64(0x11223344)
    var room_idx = dir.provision_room(RoomCode.from_seed(seed))
    assert_true(room_idx >= 0)
    assert_true(not dir.rooms[room_idx].peers[0].active)
    var host_ep = host_tr.local_endpoint()
    var host = RoomSession[VirtualEndpoint].host(host_tr^, dir_ep, seed)
    sim.advance_ms(10.0)
    assert_equal(dir.poll(1000.0), 1)
    assert_true(dir.rooms[room_idx].peers[0].active)
    assert_true(dir.rooms[room_idx].peers[0].endpoint == host_ep)
    assert_equal(dir.auth_rejected_packets, 0)
    assert_equal(dir.active_room_count(), 1)
    assert_equal(dir.evict_idle_rooms(4000.0), 0)
    assert_equal(dir.active_room_count(), 1)
    assert_equal(dir.evict_idle_rooms(7000.0), 1)
    assert_equal(dir.active_room_count(), 0)
    assert_equal(dir.rooms_evicted, 1)
    _ = host.local_peer_id
    _ = sim.packets_delivered()

    # 2. SnapshotReplicator token-bucket bandwidth cap
    var rep = SnapshotReplicator(max_entities=64, max_clients=4, max_packet_bytes=256)
    for i in range(8):
        rep.set_entity(i, Vec3(Float32(i) * Float32(2.0), 1.0, 0.0))
    rep.set_client_view(0, Vec3(0.0, 0.0, 0.0), Float32(100.0))
    rep.set_bandwidth_cap(per_client_bytes_per_sec=100.0, global_bytes_per_sec=200.0)
    # Drain initial burst by generating packets until token bucket throttles
    var got_packet = False
    var rate_limited = False
    for step in range(30):
        rep.set_entity(0, Vec3(Float32(step) * Float32(0.5), 1.0, 0.0))
        var res = rep.build_client_packet(0)
        if len(res[1]) > 0:
            got_packet = True
        else:
            rate_limited = True
            break
    assert_true(got_packet)
    assert_true(rate_limited)
    assert_true(rep.packets_rate_limited > 0)

    # Refill tokens and confirm packets resume
    rep.advance_bandwidth_budget(2.0)
    rep.set_entity(0, Vec3(Float32(99.0), 1.0, 0.0))
    var resumed = rep.build_client_packet(0)
    assert_true(len(resumed[1]) > 0)
    print("[PASS] test_room_eviction_and_replicator_bandwidth_cap")


def test_flclip_compression_and_accuracy() raises:
    # Sanity check 48-bit Smallest-Three quaternion accuracy across orientations
    for i in range(20):
        var angle = Float32(i) * Float32(0.31)
        var q = Quat(
            sin(angle * Float32(0.5)) * Float32(0.57735),
            sin(angle * Float32(0.5)) * Float32(0.57735),
            sin(angle * Float32(0.5)) * Float32(0.57735),
            cos(angle * Float32(0.5)),
        ).normalized()
        var err = quat_angular_error_deg(q, unpack_quat48(pack_quat48(q)))
        assert_true(err < Float32(0.02))

    # Build a 60-keyframe multi-channel NativeAnimation with:
    # - curved translation channel
    # - curved rotation channel
    # - constant scale channel (should collapse to 1 key!)
    var anim = NativeAnimation()
    anim.name = "RunCycle"
    anim.duration = Float32(2.0)
    anim.loop = True

    var ch_t = NativeChannel()
    ch_t.node = 0
    ch_t.path = 0  # translation
    ch_t.interp_mode = INTERP_LINEAR

    var ch_r = NativeChannel()
    ch_r.node = 0
    ch_r.path = 1  # rotation
    ch_r.interp_mode = INTERP_LINEAR

    var ch_s = NativeChannel()
    ch_s.node = 0
    ch_s.path = 2  # scale
    ch_s.interp_mode = INTERP_LINEAR

    for k in range(60):
        var t = Float32(k) / Float32(59) * Float32(2.0)
        ch_t.times.append(t)
        ch_t.values.append(sin(t * Float32(3.14159)) * Float32(1.5))
        ch_t.values.append(Float32(0.2) * cos(t * Float32(6.28318)))
        ch_t.values.append(t * Float32(0.5))

        ch_r.times.append(t)
        var half = t * Float32(0.75)
        ch_r.values.append(Float32(0.0))
        ch_r.values.append(sin(half))
        ch_r.values.append(Float32(0.0))
        ch_r.values.append(cos(half))

        ch_s.times.append(t)
        ch_s.values.append(Float32(1.0))
        ch_s.values.append(Float32(1.0))
        ch_s.values.append(Float32(1.0))
    anim.channels.append(ch_t^)
    anim.channels.append(ch_r^)
    anim.channels.append(ch_s^)

    var clip = compress_native_animation(anim, pos_tol=Float32(0.001), rot_tol_deg=Float32(0.05))
    assert_equal(len(clip.tracks), 3)
    assert_true(clip.tracks[2].is_constant)
    assert_true(clip.compression_ratio() > Float32(3.0))

    # Binary `.flclip` encode/decode round-trip
    var blob = clip.encode_bytes()
    var decoded = CompressedAnimClip.decode_bytes(blob^)
    assert_equal(decoded.name, "RunCycle")
    assert_equal(len(decoded.tracks), 3)
    assert_true(decoded.tracks[2].is_constant)

    # Sample accuracy mid-clip
    var sample_t = Float32(1.0)
    var expected_pos = Vec3(
        sin(sample_t * Float32(3.14159)) * Float32(1.5),
        Float32(0.2) * cos(sample_t * Float32(6.28318)),
        sample_t * Float32(0.5),
    )
    var got_pos = decoded.tracks[0].sample_vec3(sample_t, decoded.duration)
    assert_true((got_pos - expected_pos).length() < Float32(0.005))

    var expected_rot = Quat(0.0, sin(sample_t * Float32(0.75)), 0.0, cos(sample_t * Float32(0.75))).normalized()
    var got_rot = decoded.tracks[1].sample_quat(sample_t, decoded.duration)
    assert_true(quat_angular_error_deg(expected_rot, got_rot) < Float32(0.15))

    # Cooker classification check
    var cls = _classify_asset_ext("hero_run.flclip")
    assert_true(cls[0])
    print("[PASS] test_flclip_compression_and_accuracy (ratio=", clip.compression_ratio(), "x)")


def test_facial_arkit52_and_secondary_motion_plugin() raises:
    assert_equal(len(arkit_blendshape_names()), ARKIT_BLENDSHAPE_COUNT)
    assert_equal(arkit_blendshape_index("jawOpen"), ARKIT_JAW_OPEN)
    assert_equal(arkit_blendshape_index("mouthFunnel"), ARKIT_MOUTH_FUNNEL)
    assert_equal(arkit_blendshape_index("mouthSmileLeft"), ARKIT_MOUTH_SMILE_LEFT)

    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    TransformPlugin().build(app)
    AnimPlugin().build(app)

    var hero = app.world.spawn_empty()
    _ = app.world.insert[LocalTransform](hero, LocalTransform(Vec3(0.0, 1.0, 0.0)))
    _ = app.world.insert[SkeletonComponent](hero, SkeletonComponent(1, SkeletonInstance(4)))

    # 1. Facial rig with audio lip-sync & auto-blink
    var rig = FacialRigComponent()
    rig.blink_interval_sec = Float32(0.25)
    rig.drive_lip_sync_from_audio(rms=Float32(0.8), low_band=Float32(0.7), mid_band=Float32(0.3), high_band=Float32(0.2))
    assert_equal(rig.active_viseme, VISEME_PP)  # Loud onset closes the lips.
    rig.drive_lip_sync_from_audio(rms=Float32(0.8), low_band=Float32(0.7), mid_band=Float32(0.3), high_band=Float32(0.2))
    _ = app.world.insert[FacialRigComponent](hero, rig^)

    # 2. Secondary motion spring chain wired to bone nodes [2, 3]
    var offsets = List[Vec3]()
    offsets.append(Vec3(0.0, -0.25, 0.0))
    offsets.append(Vec3(0.0, -0.25, 0.0))
    var chain = DirectSpringChain(offsets, stiffness=Float32(4.0), drag=Float32(0.08), gravity=Float32(-9.81))
    var nodes = List[Int]()
    nodes.append(2)
    nodes.append(3)
    var sec = SecondaryMotionComponent(chain^, nodes^, Vec3(0.0, 0.5, 0.0), Vec3(25.0, 0.0, 0.0))
    _ = app.world.insert[SecondaryMotionComponent](hero, sec^)

    # Run 45 frames (~0.75s at 1/60s -> crosses 0.5s blink interval peak & settles spring under wind)
    var saw_blink = False
    for _ in range(45):
        app.step_one_frame(Float32(1.0 / 60.0))
        var fp = app.world.get_ptr[FacialRigComponent](hero)
        if fp and fp.value()[unsafe_offset=0].weights[ARKIT_EYE_BLINK_LEFT] > Float32(0.2):
            saw_blink = True

    var fp_final = app.world.get_ptr[FacialRigComponent](hero)
    assert_true(Bool(fp_final))
    # This low-frequency spectrum selects OU, with a 0.20 jaw and a 0.92 pucker.
    ref face = fp_final.value()[unsafe_offset=0]
    assert_equal(face.active_viseme, VISEME_OU)
    assert_true(abs(face.weights[ARKIT_JAW_OPEN] - Float32(0.20)) < Float32(0.005))
    assert_true(abs(face.weights[ARKIT_MOUTH_PUCKER] - Float32(0.92)) < Float32(0.005))
    assert_true(saw_blink)

    # Viseme explicit override check
    var fp_mut = app.world.get_ptr_mut[FacialRigComponent](hero)
    fp_mut.value()[unsafe_offset=0].set_viseme(VISEME_OH, Float32(1.0))
    for _ in range(10):
        app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(app.world.get_ptr[FacialRigComponent](hero).value()[unsafe_offset=0].weights[ARKIT_MOUTH_FUNNEL] > Float32(0.3))

    # Secondary motion stepped & pushed cape/hair chain along +X wind
    var sm_final = app.world.get_ptr[SecondaryMotionComponent](hero)
    assert_true(Bool(sm_final))
    assert_true(sm_final.value()[unsafe_offset=0].steps_executed >= 35)
    assert_true(sm_final.value()[unsafe_offset=0].chain.world_tail_pos(1).x > Float32(0.01))
    print("[PASS] test_facial_arkit52_and_secondary_motion_plugin")


def main() raises:
    test_hot_reload_live_pod_migration_table_and_sparse()
    test_game_runtime_perception_and_net_wiring()
    test_room_eviction_and_replicator_bandwidth_cap()
    test_flclip_compression_and_accuracy()
    test_facial_arkit52_and_secondary_motion_plugin()
    print("=== ALL WAVE 2 TRACKS 1 & 2 TESTS PASSED ===")
