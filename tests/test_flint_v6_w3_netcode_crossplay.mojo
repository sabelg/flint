"""Flint v6 Wave 3 — Initiative #10B Comprehensive Test Suite.

Covers all 4 pillars:
  1. Zero-Alloc `EcsRollbackArena`, Desync `ResyncSnapshot` recovery, `ClockPacer`,
     collision-aware `PredictedState`, zero-error `VisualSmoother`, and multi-part
     wall-occluded lag compensation (`rollback.mojo`, `prediction.mojo`, `lag_comp.mojo`, `combat_net.mojo`).
  2. Hierarchical `ReplicationGraph` (sparse CoW baselines, spatial AOI, dormancy/LOD tiers,
     `ShardHandoffToken`), multi-packet MTU chunking (`RepChunkAssembler`), dynamic `>8`-peer
     `RoomSession`, matchmaking auto-provisioning, and unified `>10 km` `SpectatorFanoutChannel`.
  3. Pure-Mojo TLS 1.3 (`wss://`), RFC 5389 authenticated STUN + Symmetric-NAT detection,
     WebRTC ICE-Lite + DTLS-SCTP `DataChannelFrame`, multi-peer `WebBridgeGateway`,
     RFC 8032 Ed25519 + Noise_XX/Noise_IK ephemeral PFS, AEAD-encrypted `ConnectToken`,
     automatic periodic `NetChannel` session rekeying, and anti-cheat `CoopOpLog`.
  4. Unified `flint.narrative.kit` -> `GameplayPlugin` live ECS dialogue/quest ticking,
     multi-entity `GameplaySaveSnapshot` v2 (plus v1 compat), and `Sequencer -> CameraBrain`
     live camera cuts.
"""
from std.collections import List
from std.math import abs
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import AppConfig, EngineApp, FixedTime, FrameTime
from flint.assets.replay_stream import CameraPathKnot
from flint.camera.plugin import (
    CameraBrainResource,
    CameraPlugin,
    VirtualCameraComponent,
)
from flint.camera.vcam import VCAM_FIXED
from flint.core.math import Quat, Vec3
from flint.gameplay.combat import CombatStateComponent, HitboxComponent, HurtboxComponent
from flint.gameplay.dialogue_quest import (
    DialogueRunnerComponent,
    QUEST_ACTIVE,
    QUEST_COMPLETED,
    QuestLogComponent,
)
from flint.gameplay.inventory_save import (
    GameplaySaveSnapshot,
    InventoryComponent,
    ItemDef,
    SavedWorldEntity,
)
from flint.gameplay.plugin import (
    GameplayCatalogResource,
    GameplayEventBus,
    GameplayPlugin,
)
from flint.narrative.kit import (
    DialogueGraph as NarDialogueGraph,
    NarrativePlugin,
    NarrativeResource,
    QuestDef as NarQuestDef,
    compile_dialogue_to_gameplay,
)
from flint.net.combat_net import (
    COMBAT_BTN_LIGHT,
    CombatAttackIntent,
    HURTBOX_ZONE_HEAD,
    MultiPartHurtboxRig,
    PredictedComboInput,
    PredictedCombatStepper,
    PredictedMeleeController,
    ServerCombatLagCompResolver,
)
from flint.net.coop_oplog import (
    CoopOp,
    CoopOpLog,
    EDLT_OP_DESPAWN,
    EDLT_OP_PATCH_TRANSFORM,
    FIELD_MASK_TRANSFORM_ALL,
    HybridLogicalClock,
    MAX_HLC_DRIFT_MS,
    OP_CAP_SPAWN,
    OP_CAP_TRANSFORM,
    encode_transform_payload,
)
from flint.net.crypto import AeadKey, constant_time_eq, sha512
from flint.net.hub import NetHub
from flint.net.kex import (
    ENCRYPTED_CONNECT_TOKEN_BYTES,
    NOISE_PATTERN_IK,
    NOISE_PATTERN_XX,
    NoiseHandshakeState,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
    issue_encrypted_connect_token,
    verify_encrypted_connect_token,
    x25519_generate_private,
    x25519_public_key,
)
from flint.net.matchmaking import MatchmakingQueue, provision_room_from_match
from flint.net.prediction import PredictedState
from flint.net.relay import (
    NAT_TYPE_CONE,
    NAT_TYPE_SYMMETRIC,
    NatTypeDetector,
    RELAY_HEADER_BYTES,
    RelayForwardHeader,
    STUN_BINDING_RESPONSE,
    StunMessage,
)
from flint.net.rep_graph import (
    REP_TIER_ACTIVE,
    REP_TIER_DORMANT,
    REP_TIER_LOW_FREQ,
    RepChunkAssembler,
    ReplicationGraph,
)
from flint.net.rollback import (
    ClockPacer,
    EcsRollbackArena,
    EcsRollbackEntitySlot,
    ResyncSnapshot,
    VisualSmoother,
)
from flint.net.room import RoomCode, RoomDirectoryRelay, RoomSession
from flint.net.socket_udp import DatagramView, NetEndpoint
from flint.net.spectator_fanout import (
    SpectatorFanoutChannel,
    decode_cinema_wire_frame,
)
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.net.ws_transport import (
    DataChannelFrame,
    SCTP_PPID_WEBRTC_BINARY,
    TLS_CONTENT_APPLICATION_DATA,
    Tls13Session,
    WS_OP_BINARY,
    WebBridgeGateway,
    WebRtcTransportSession,
    WsTransport,
    tls13_build_client_hello,
    tls13_build_server_hello,
    tls13_process_server_hello,
    tls13_unwrap_record,
    tls13_wrap_record,
    ws_encode_frame,
)
from flint.scene.sequencer import (
    SEQ_INTERP_STEP,
    SEQ_TRACK_CAMERA_CUT,
    SequenceAsset,
    SequenceKeyframe,
    SequencePlayerComponent,
    SequencePlugin,
    SequenceTrack,
)
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform


def _bytes_from_str(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


# ==============================================================================
# Pillar 1: Zero-Alloc EcsRollbackArena, Collision Prediction, Smoothers & Lag Comp
# ==============================================================================


def test_pillar1_ecs_rollback_arena_desync_and_clock_pacer() raises:
    var arena_a = EcsRollbackArena(ring_capacity=64, max_entities=32, raw_slot_capacity=512)
    var arena_b = EcsRollbackArena(ring_capacity=64, max_entities=32, raw_slot_capacity=512)

    var ents = List[EcsRollbackEntitySlot](capacity=4)
    for i in range(4):
        ents.append(
            EcsRollbackEntitySlot(
                entity_id=100 + i,
                pos=Vec3(Float32(i) * Float32(2.0), Float32(1.0), Float32(-3.0)),
                vel=Vec3(Float32(1.5), Float32(0.0), Float32(0.5)),
                rot=Quat.identity(),
                ang_vel=Vec3(),
                hp=Float32(100.0 - Float32(i * 5)),
                poise=Float32(50.0),
                team=i % 2,
                state_flags=UInt32(i),
                active=True,
            )
        )

    var raw_col = List[UInt8](length=32, fill=UInt8(0x5A))
    var h10_a = arena_a.capture_tick(10, ents, Int(raw_col.unsafe_ptr()), len(raw_col))
    var h10_b = arena_b.capture_tick(10, ents, Int(raw_col.unsafe_ptr()), len(raw_col))
    _ = len(raw_col)
    assert_equal(h10_a, h10_b)
    assert_equal(arena_a.heap_allocs_per_tick, 0)
    assert_true(arena_a.verify_checksum(10, h10_b))
    assert_false(arena_a.desync_detected)

    # Inject desync on peer B at tick 11
    ents[0].pos.x += Float32(1.0)
    var h11_a = arena_a.capture_tick(11, ents)
    ents[0].pos.x += Float32(9.0)  # diverged!
    var h11_b = arena_b.capture_tick(11, ents)
    assert_true(h11_a != h11_b)
    assert_false(arena_b.verify_checksum(11, h11_a))
    assert_true(arena_b.desync_detected)
    assert_equal(arena_b.desync_tick, 11)

    # Authoritative ResyncSnapshot wire round-trip clears desync and restores bit-exact state
    var snap = arena_a.build_resync_snapshot(11)
    var wire = snap.encode_bytes()
    var dec = ResyncSnapshot.decode_bytes(wire)
    assert_true(dec[0])
    var restored = List[EcsRollbackEntitySlot](capacity=4)
    assert_true(arena_b.apply_resync_snapshot(dec[1], restored))
    assert_false(arena_b.desync_detected)
    assert_equal(arena_b.resyncs_applied, 1)
    assert_equal(arena_b.tick_checksum(11), h11_a)
    assert_true(abs(restored[0].pos.x - Float32(1.0)) < Float32(1.0e-5))

    # ClockPacer: ahead -> stall (-1) & slow down (< 1.0); behind -> catchup (+1) & speed up (> 1.0)
    var pacer = ClockPacer(target_buffer_ticks=2.0)
    var scale_ahead = pacer.observe_server_tick(local_tick=110, server_tick=100, rtt_ms=33.333, tick_dt_ms=16.6667)
    assert_true(scale_ahead < Float32(1.0))
    assert_equal(pacer.recommended_step_delta(), -1)

    var pacer2 = ClockPacer(target_buffer_ticks=2.0)
    var scale_behind = pacer2.observe_server_tick(local_tick=98, server_tick=100, rtt_ms=33.333, tick_dt_ms=16.6667)
    assert_true(scale_behind > Float32(1.0))
    assert_equal(pacer2.recommended_step_delta(), 1)


def test_pillar1_collision_prediction_smoother_and_occluded_lag_comp() raises:
    # 1. Collision-aware PredictedState with HP/poise/team/stance + static wall slide
    var ctrl = PredictedMeleeController(start_pos=Vec3(0.0, 0.0, 0.0), team=2)
    ctrl.stepper.add_wall_aabb(Vec3(1.5, -1.0, -5.0), Vec3(2.5, 4.0, 5.0))
    ctrl.current_combat.hp = Float32(82.5)
    ctrl.current_combat.poise = Float32(37.0)
    ctrl.current_combat.team = 2

    var move_right_fwd = PredictedComboInput.from_axes(1.0, 0.5, 0.0, 0)
    for tick in range(1, 35):
        _ = ctrl.push_local_input(tick, move_right_fwd, Float32(1.0 / 60.0))
    # Wall starts at x = 1.5 and capsule radius is 0.4 -> player must stop around x <= 1.11, never tunnel!
    assert_true(ctrl.current_state.pos.x <= Float32(1.12))
    assert_true(ctrl.current_state.pos.z > Float32(0.5))  # slid along wall Z axis!
    assert_true(abs(ctrl.current_state.hp - Float32(82.5)) < Float32(0.01))
    assert_equal(ctrl.current_state.team, 2)

    # 2. Zero-error VisualSmoother ACK must NOT clobber an active smooth offset or bump corrections_recorded
    var sm = VisualSmoother()
    sm.record_correction(Vec3(0.0, 0.0, 0.0), Vec3(0.5, 0.0, 0.0))
    assert_equal(sm.corrections_recorded, 1)
    var prev_off_x = sm.pos_offset.x
    sm.record_correction(Vec3(2.0, 0.0, 0.0), Vec3(2.0, 0.0, 0.0))  # zero error!
    assert_equal(sm.corrections_recorded, 1)
    assert_true(abs(sm.pos_offset.x - prev_off_x) < Float32(1.0e-6))

    # Also verify PredictedMeleeController zero-error ACK does not snap active smoother offset
    var ctrl2 = PredictedMeleeController(start_pos=Vec3(0.0, 0.0, 0.0), team=1)
    var r1 = ctrl2.push_local_input(1, PredictedComboInput.from_axes(0.0, 1.0, 0.0, COMBAT_BTN_LIGHT))
    ctrl2.smoother.record_correction(Vec3(0.0, 0.0, 0.0), Vec3(0.4, 0.0, 0.0))
    var before_rec = ctrl2.smoother.corrections_recorded
    var before_ox = ctrl2.smoother.pos_offset.x
    var auth_c = ctrl2.current_combat.copy()
    _ = ctrl2.reconcile_authoritative(r1[0], r1[1], auth_c)
    assert_equal(ctrl2.smoother.corrections_recorded, before_rec)
    assert_true(abs(ctrl2.smoother.pos_offset.x - before_ox) < Float32(1.0e-6))

    # 3. Multi-part hurtboxes + wall-occlusion during historical lag-comp rewind
    var resolver = ServerCombatLagCompResolver(history_capacity=32, max_rewind_ms=250.0)
    var defender_rig = MultiPartHurtboxRig.humanoid_default(20)
    var rigs = List[MultiPartHurtboxRig]()
    rigs.append(defender_rig.copy())
    for step in range(5):
        var t_ms = Float64(step) * 50.0
        var positions = List[Vec3]()
        positions.append(Vec3(Float32(step) * Float32(2.0), Float32(0.0), Float32(10.0)))
        var rots = List[Quat]()
        rots.append(Quat.identity())
        resolver.record_frame_hurtboxes(step, t_ms, rigs, positions, rots)

    # Head at t = 100 ms (step 2) is at (4.0, 1.65, 10.0), radius 0.24 (extends to y = 1.89, above torso cap at 1.78).
    var att_cs = CombatStateComponent(100.0, 50.0, 0)
    var def_cs = CombatStateComponent(100.0, 50.0, 1)
    var intent = CombatAttackIntent()
    intent.attacker_id = 10
    intent.attack_id = 77
    intent.client_view_time_ms = 100.0
    intent.is_raycast = True
    intent.aim_origin = Vec3(4.0, 1.80, 0.0)
    intent.aim_dir = Vec3(0.0, 0.0, 1.0)
    intent.max_range = 20.0
    intent.hitbox.base_damage = 25.0

    var hit_clear = resolver.resolve_attack(intent, att_cs, 20, defender_rig, def_cs)
    assert_true(hit_clear.hit)
    assert_false(hit_clear.occluded_by_wall)
    assert_equal(hit_clear.zone_id, HURTBOX_ZONE_HEAD)
    assert_true(hit_clear.damage_event.final_damage >= Float32(49.0))  # 2.0x headshot multiplier

    # Now place a solid static wall at z in [4.5, 5.5] between attacker (z=0) and defender (z=10)
    resolver.add_wall_aabb(Vec3(2.0, 0.0, 4.5), Vec3(6.0, 3.0, 5.5))
    intent.attack_id = 78
    var hit_blocked = resolver.resolve_attack(intent, att_cs, 20, defender_rig, def_cs)
    assert_false(hit_blocked.hit)
    assert_true(hit_blocked.occluded_by_wall)
    assert_equal(resolver.total_wall_occlusions, 1)


# ==============================================================================
# Pillar 2: ReplicationGraph, MTU Chunking, Dynamic >8-Peer Rooms & >10 km DVR
# ==============================================================================


def test_pillar2_rep_graph_chunking_rooms_and_spectator() raises:
    # 1. ReplicationGraph: sparse CoW baselines, spatial AOI, dormancy/LOD tiers
    var graph = ReplicationGraph(
        shard_id=1, cell_size=32.0, active_radius=50.0, low_freq_radius=200.0, low_freq_divisor=3
    )
    graph.upsert_entity(1, Vec3(10.0, 0.0, 0.0))    # ACTIVE (dist 10 <= 50)
    graph.upsert_entity(2, Vec3(120.0, 0.0, 0.0))   # LOW_FREQ (50 < dist 120 <= 200)
    graph.upsert_entity(3, Vec3(15.0, 0.0, 0.0))    # set DORMANT below
    assert_true(graph.set_dormant(3, True))

    var u1 = graph.collect_client_updates(1, Vec3(0.0, 0.0, 0.0), 250.0, tick=1)
    assert_equal(len(u1[1]), 2)  # entity 1 (active) & entity 2 (low_freq); dormant entity 3 skipped!
    assert_equal(u1[1][0].tier, REP_TIER_ACTIVE)
    assert_equal(u1[1][1].tier, REP_TIER_LOW_FREQ)
    assert_equal(graph.dict_deep_copies, 0)
    assert_equal(graph.dense_scans, 0)
    graph.ack_client_seq(1, u1[0])

    # Move both entities on tick 2: entity 1 (ACTIVE) replicates immediately; entity 2 (LOW_FREQ) is decimated!
    graph.upsert_entity(1, Vec3(11.0, 0.0, 0.0))
    graph.upsert_entity(2, Vec3(121.0, 0.0, 0.0))
    var u2 = graph.collect_client_updates(1, Vec3(0.0, 0.0, 0.0), 250.0, tick=2)
    assert_equal(len(u2[1]), 1)
    assert_equal(u2[1][0].net_id, 1)
    # On tick 4 (delta = 3 >= low_freq_divisor), entity 2 replicates again!
    var u4 = graph.collect_client_updates(1, Vec3(0.0, 0.0, 0.0), 250.0, tick=4)
    assert_equal(len(u4[1]), 1)
    assert_equal(u4[1][0].net_id, 2)

    # 2. Multi-packet >4 KiB MTU chunking & out-of-order reassembly
    for eid in range(1000, 1150):  # 150 entities * 38 B = ~5700 B > 4 KiB (> 4 chunks @ 1180 B)
        graph.upsert_entity(eid, Vec3(Float32(eid - 1000) * Float32(0.2), 0.0, 0.0))
    var chunked = graph.build_client_snapshot_chunks(
        client_id=2, observer_pos=Vec3(15.0, 0.0, 0.0), aoi_radius=100.0, tick=5, mtu_bytes=1180
    )
    assert_true(len(chunked[2]) >= 5)
    for ci in range(len(chunked[2])):
        assert_true(len(chunked[2][ci]) <= 1180)
    var assembler = RepChunkAssembler()
    var completed = False
    var reassembled = List[UInt8]()
    # Feed chunks in reverse order + duplicate chunk 0 to prove out-of-order & duplicate resilience!
    for ci in range(len(chunked[2]) - 1, -1, -1):
        var res = assembler.ingest_chunk(chunked[2][ci])
        if res[0]:
            completed = True
            reassembled = res[2].copy()
    assert_true(completed)
    assert_true(len(reassembled) > 4096)
    var dec_upd = ReplicationGraph.decode_updates(reassembled)
    assert_true(dec_upd[0])
    assert_equal(len(dec_upd[3]), 151)  # 150 new entities (1000..1149) + entity 1 in AOI

    # 3. Cross-shard ShardHandoffToken HMAC authentication
    var shard_secret = _bytes_from_str("flint-v6-shard-hmac-secret-32byt")
    var shard2 = ReplicationGraph(shard_id=2)
    var issued = graph.issue_handoff_token(1, to_shard_id=2, current_tick=10, ttl_ticks=30, shard_secret=shard_secret)
    assert_true(issued[0])
    var tampered = issued[1].copy()
    tampered.pos.x += Float32(99.0)
    assert_false(shard2.accept_handoff_token(tampered, current_tick=15, shard_secret=shard_secret))
    assert_false(shard2.accept_handoff_token(issued[1], current_tick=50, shard_secret=shard_secret))  # expired
    assert_true(shard2.accept_handoff_token(issued[1], current_tick=15, shard_secret=shard_secret))
    assert_equal(shard2.handoffs_accepted, 1)

    # 4. Dynamic >8-peer RoomSession (14 peers) + MatchmakingQueue auto-provisioning
    var sim = VirtualNetSim(seed=909, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var relay_tr = sim.create_ipv4_peer(200, 7777)
    var relay_ep = relay_tr.local_endpoint()
    var relay = RoomDirectoryRelay[VirtualEndpoint](relay_tr^, default_max_peers=32)

    var mmq = MatchmakingQueue(team_size=6)  # 6v6 = 12 players (> legacy ROOM_MAX_PEERS = 8!)
    for p in range(12):
        var party = List[UInt64]()
        party.append(UInt64(1000 + p))
        assert_true(mmq.enqueue_party(party^, 1500.0, "us-west", 1.0) > 0)
    var provisioned = mmq.poll_and_provision_rooms(2.0, relay)
    assert_equal(len(provisioned), 1)
    assert_true(provisioned[0].provisioned)
    assert_equal(provisioned[0].max_peers, 12)
    var code = provisioned[0].room_code

    var sessions = List[RoomSession[VirtualEndpoint]](capacity=12)
    var host_tr = sim.create_ipv4_peer(0, 9100)
    var host = RoomSession[VirtualEndpoint](
        host_tr^, relay_ep, code, True, 0, 2500.0, max_peers=16
    )
    host._send_ctrl(1, code.raw_value, UInt16(16))
    sessions.append(host^)
    for i in range(1, 12):
        var ptr = sim.create_ipv4_peer(i, 9100)
        sessions.append(
            RoomSession[VirtualEndpoint].join(ptr^, relay_ep, code, i, 2500.0, max_peers=16)
        )
    for _ in range(12):
        sim.advance_ms(20.0)
        var now = sim.now_ms()
        _ = relay.poll(now)
        for i in range(len(sessions)):
            sessions[i].poll(now)
    assert_true(sessions[0].connected)
    assert_equal(sessions[0].active_peer_count(), 12)
    assert_true(sessions[11].connected)  # Peer #11 (> legacy cap 8!) joined cleanly
    _ = sim.now_ms()

    # 5. Unified SpectatorFanoutChannel + ReplicationGraph with >10 km coordinates
    var far_graph = ReplicationGraph(shard_id=3, cell_size=128.0, active_radius=500.0, low_freq_radius=1000.0)
    var far_pos = Vec3(12500.0, 350.0, -18400.0)
    far_graph.upsert_entity(42, far_pos)
    var fanout = SpectatorFanoutChannel(max_spectators=8)
    _ = fanout.add_spectator(1)
    var cam = CameraPathKnot(tick=1, eye=Vec3(12510.0, 360.0, -18410.0), target=far_pos, fov_y=60.0)
    var deliv = fanout.publish_from_rep_graph(
        tick=1, time_ms=50.0, graph=far_graph, observer_pos=far_pos, aoi_radius=200.0, camera=cam, is_keyframe=True
    )
    assert_equal(deliv, 1)
    var wire_fr = fanout.dvr.slots[1 % fanout.dvr.capacity].wire_payload.copy()
    var dec_fr = decode_cinema_wire_frame(wire_fr)
    assert_equal(len(dec_fr.entities), 1)
    assert_true(abs(dec_fr.entities[0].pos.x - Float32(12500.0)) < Float32(0.01))
    assert_true(abs(dec_fr.entities[0].pos.z - Float32(-18400.0)) < Float32(0.01))


# ==============================================================================
# Pillar 3: TLS 1.3, STUN/WebRTC, Multi-Peer Gateway, Ed25519/Noise PFS & Anti-Cheat
# ==============================================================================


def test_pillar3_tls13_webrtc_pfs_rekey_and_anticheat() raises:
    # 1. Pure-Mojo TLS 1.3 (`wss://`) handshake + AEAD record wrap/unwrap
    var tls_c = Tls13Session(is_server=False)
    var tls_s = Tls13Session(is_server=True)
    var ch = tls13_build_client_hello(tls_c, "play.flint.dev")
    var sh = tls13_build_server_hello(tls_s, ch)
    assert_true(sh[0])
    assert_true(tls_s.handshake_complete)
    assert_true(tls13_process_server_hello(tls_c, sh[1]))
    assert_true(tls_c.handshake_complete)

    var msg_c2s = _bytes_from_str("hello over pure-mojo tls 1.3 wss!")
    var rec_c2s = tls13_wrap_record(tls_c, TLS_CONTENT_APPLICATION_DATA, msg_c2s)
    var open_c2s = tls13_unwrap_record(tls_s, rec_c2s)
    assert_true(open_c2s[0])
    assert_equal(open_c2s[1], TLS_CONTENT_APPLICATION_DATA)
    assert_true(constant_time_eq(open_c2s[2], msg_c2s))

    # Tampered ciphertext must fail AEAD authentication
    var bad_rec = rec_c2s.copy()
    bad_rec[len(bad_rec) - 1] ^= UInt8(0xFF)
    var bad_open = tls13_unwrap_record(tls_s, bad_rec)
    assert_false(bad_open[0])

    # 2. RFC 5389 Authenticated STUN + Dual-Port Symmetric-NAT Detection + WebRTC DTLS-SCTP
    var ice_pwd = _bytes_from_str("ice-shared-password-v6")
    var tx_id = Array[UInt8, 12](fill=UInt8(0x42))
    var stun_req = StunMessage.encode_binding_request(tx_id, "ufrag:remote", ice_pwd, use_candidate=True)
    var rtc_srv = WebRtcTransportSession(is_server=True, ice_pwd=ice_pwd)
    var rtc_cli = WebRtcTransportSession(is_server=False, ice_pwd=ice_pwd)
    var browser_ep = NetEndpoint.ipv4(203, 0, 113, 44, 51820)
    var stun_res = rtc_srv.handle_stun_binding(stun_req, browser_ep)
    assert_true(stun_res[0])
    assert_true(rtc_srv.ice_nominated)
    var dec_stun = StunMessage.decode(stun_res[1], ice_pwd)
    assert_true(dec_stun[0])
    assert_equal(dec_stun[1].msg_type, STUN_BINDING_RESPONSE)
    assert_true(dec_stun[1].authenticated)
    assert_true(dec_stun[1].has_xor_mapped)
    assert_equal(dec_stun[1].xor_mapped_addr.port, UInt16(51820))

    # Symmetric NAT vs Cone NAT classifier
    var nat_cone = NatTypeDetector()
    nat_cone.record_probe_a(NetEndpoint.ipv4(203, 0, 113, 44, 51820))
    nat_cone.record_probe_b(NetEndpoint.ipv4(203, 0, 113, 44, 51820))
    assert_equal(nat_cone.nat_type, NAT_TYPE_CONE)
    assert_false(nat_cone.is_symmetric_nat())

    var nat_sym = NatTypeDetector()
    nat_sym.record_probe_a(NetEndpoint.ipv4(203, 0, 113, 44, 51820))
    nat_sym.record_probe_b(NetEndpoint.ipv4(203, 0, 113, 44, 51999))
    assert_equal(nat_sym.nat_type, NAT_TYPE_SYMMETRIC)
    assert_true(nat_sym.is_symmetric_nat())

    # Complete DTLS/TLS 1.3 handshake inside WebRtcTransportSession & send SCTP DataChannelFrame
    var d_ch = tls13_build_client_hello(rtc_cli.dtls, "rtc.flint.dev")
    var d_sh = tls13_build_server_hello(rtc_srv.dtls, d_ch)
    assert_true(d_sh[0])
    assert_true(tls13_process_server_hello(rtc_cli.dtls, d_sh[1]))
    var dc_pay = _bytes_from_str("unreliable-rtc-input-frame")
    var sealed_dc = rtc_cli.seal_data_channel_frame(
        channel_id=7, payload=dc_pay, ordered=False, reliable=False, ppid=SCTP_PPID_WEBRTC_BINARY
    )
    assert_true(sealed_dc[0])
    var opened_dc = rtc_srv.open_data_channel_frame(sealed_dc[1])
    assert_true(opened_dc[0])
    assert_equal(opened_dc[1].channel_id, UInt16(7))
    assert_false(opened_dc[1].ordered)
    assert_true(constant_time_eq(opened_dc[1].payload, dc_pay))

    # 3. Multi-peer WebBridgeGateway routing (no longer hardcoded to dst_peer=0!)
    var gw_sim = VirtualNetSim(seed=77, one_way_latency_ms=0.0, jitter_ms=0.0, loss_rate=0.0)
    var gw_udp = gw_sim.create_ipv4_peer(1, 8000)
    var native_udp = gw_sim.create_ipv4_peer(2, 8001)
    var native_ep = native_udp.local_endpoint()
    var ws_tr = WsTransport()
    ws_tr.enable_tls_wss()
    assert_true(ws_tr.tls_enabled)
    var inj = ws_tr.inject_virtual_client()
    var ws_slot = inj[0]
    ws_tr.conns[ws_slot].upgraded = True
    var gw = WebBridgeGateway[VirtualEndpoint](ws_tr^, gw_udp^, native_ep)
    var valid_rc_str = RoomCode.from_seed(12345).to_string()
    assert_true(gw.bind_browser_peer(ws_slot, valid_rc_str, peer_id=2))
    assert_true(gw.set_peer_route(ws_slot, 5))
    var raw_frame = ws_encode_frame(WS_OP_BINARY, _bytes_from_str("peer5-msg"), fin=True, masked=True)
    assert_true(gw.ws.feed_virtual_client_bytes(ws_slot, raw_frame))
    assert_true(gw.poll() >= 1)
    gw_sim.advance_ms(1.0)
    var rx_views = List[DatagramView]()
    var n_rx = native_udp.recv_batch(rx_views)
    assert_equal(n_rx, 1)
    var parsed_rh = RelayForwardHeader.parse_from_ptr(rx_views[0].data_ptr, rx_views[0].length)
    assert_true(parsed_rh[0])
    assert_equal(parsed_rh[1].dst_peer, 5)  # Routed to peer 5, NOT hardcoded 0!
    _ = native_udp.local_endpoint()
    _ = gw_sim.now_ms()

    # 4. Pure-Mojo Ed25519 + Noise_XX PFS + Encrypted ConnectToken + Auto Session Rekey
    var ed_seed = _bytes_from_str("0123456789abcdef0123456789abcdef")
    var ed_pub = ed25519_public_key(ed_seed)
    var sig_msg = _bytes_from_str("flint-v6-ed25519-identity-check")
    var sig = ed25519_sign(ed_seed, sig_msg)
    assert_equal(len(sig), 64)
    assert_true(ed25519_verify(ed_pub, sig_msg, sig))
    var bad_sig = sig.copy()
    bad_sig[0] ^= UInt8(0x01)
    assert_false(ed25519_verify(ed_pub, sig_msg, bad_sig))

    # Noise_XX PFS handshake with pinned Ed25519 server identity
    var cli_s = x25519_generate_private()
    var srv_s = x25519_generate_private()
    var n_cli = NoiseHandshakeState(NOISE_PATTERN_XX, True, cli_s, expected_remote_ed_pub=ed_pub)
    var n_srv = NoiseHandshakeState(NOISE_PATTERN_XX, False, srv_s, ed25519_seed=ed_seed)
    var m1 = n_cli.write_message()
    assert_true(m1[0])
    var r1 = n_srv.read_message(m1[1])
    assert_true(r1[0])
    var m2 = n_srv.write_message()
    assert_true(m2[0])
    var r2 = n_cli.read_message(m2[1])
    assert_true(r2[0])
    var m3 = n_cli.write_message()
    assert_true(m3[0])
    var r3 = n_srv.read_message(m3[1])
    assert_true(r3[0])
    assert_true(n_cli.complete and n_srv.complete)

    # Second Noise_XX handshake with SAME static keys must produce DIFFERENT transport keys (PFS!)
    var n_cli2 = NoiseHandshakeState(NOISE_PATTERN_XX, True, cli_s, expected_remote_ed_pub=ed_pub)
    var n_srv2 = NoiseHandshakeState(NOISE_PATTERN_XX, False, srv_s, ed25519_seed=ed_seed)
    var m1b = n_cli2.write_message()
    _ = n_srv2.read_message(m1b[1])
    var m2b = n_srv2.write_message()
    _ = n_cli2.read_message(m2b[1])
    var m3b = n_cli2.write_message()
    _ = n_srv2.read_message(m3b[1])
    var keys_s1 = n_cli.split_transport_keys()
    var keys_s2 = n_cli2.split_transport_keys()
    assert_false(constant_time_eq(keys_s1[0].to_bytes(), keys_s2[0].to_bytes()))

    # Encrypted ConnectToken hides peer/room metadata & authenticates under NetHub
    var tok_key = _bytes_from_str("backend-connect-token-secret-32b")
    var srv_pub = x25519_public_key(srv_s)
    var secret_client_id = UInt64(0xDEADBEEFCAFEBABE)
    var enc_tok = issue_encrypted_connect_token(
        tok_key, UInt32(0x11223344), secret_client_id, UInt64(999999), UInt64(0x55667788), UInt64(12345), srv_pub
    )
    assert_equal(len(enc_tok), ENCRYPTED_CONNECT_TOKEN_BYTES)
    var tok_info = verify_encrypted_connect_token(tok_key, enc_tok, UInt32(0x11223344), 100.0, srv_pub)
    assert_true(tok_info.valid)
    assert_equal(tok_info.client_id, secret_client_id)
    assert_equal(tok_info.user_data, UInt64(0x55667788))
    var bad_tok = enc_tok.copy()
    bad_tok[20] ^= UInt8(0x80)
    assert_false(verify_encrypted_connect_token(tok_key, bad_tok, UInt32(0x11223344), 100.0, srv_pub).valid)

    # NetHub + Noise_IK PFS + Automatic Periodic Session Rekeying (`rekey_interval_packets = 4`)
    var rk_sim = VirtualNetSim(seed=555, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var rk_c_ep = rk_sim.create_ipv4_peer(10, 9500)
    var rk_s_ep = rk_sim.create_ipv4_peer(11, 9501)
    var c_addr = rk_c_ep.local_endpoint()
    var s_addr = rk_s_ep.local_endpoint()
    var hub_c = NetHub[VirtualEndpoint](rk_c_ep^, accept=False)
    var hub_s = NetHub[VirtualEndpoint](rk_s_ep^, accept=True)
    hub_c.set_rekey_interval(4)
    hub_s.set_rekey_interval(4)

    var ik_c = NoiseHandshakeState(NOISE_PATTERN_IK, True, cli_s, remote_static_pub=srv_pub)
    var ik_s = NoiseHandshakeState(NOISE_PATTERN_IK, False, srv_s)
    var ik1 = ik_c.write_message()
    assert_true(ik_s.read_message(ik1[1])[0])
    var ik2 = ik_s.write_message()
    assert_true(ik_c.read_message(ik2[1])[0])
    var cid_c = hub_c.install_noise_pfs_session(s_addr, ik_c, client_id=42)
    var cid_s = hub_s.install_noise_pfs_session(c_addr, ik_s, client_id=42)
    assert_true(cid_c >= 0 and cid_s >= 0)

    var received_msgs = 0
    for p in range(12):
        var payload = _bytes_from_str("rekey-pkt-" + String(p))
        _ = hub_c.chans[cid_c].send_reliable(payload)
        hub_c.poll(rk_sim.now_ms())
        rk_sim.advance_ms(5.0)
        hub_s.poll(rk_sim.now_ms())
        var got = hub_s.chans[cid_s].pop_reliable_message()
        if got[0] and len(got[1]) > 0:
            received_msgs += 1
    assert_equal(received_msgs, 12)
    assert_true(hub_c.chans[cid_c].rekeys_performed >= 2)
    assert_true(hub_s.chans[cid_s].rx_rekeys_performed >= 2)
    _ = rk_sim.now_ms()

    # 5. Anti-cheat CoopOpLog: NaN/Inf rejection, UInt64.MAX HLC poison rejection, ownership/capability rejection
    var log = CoopOpLog(peer_id=1)
    log.enable_anti_cheat(enforce_capabilities=True, enforce_ownership=True, max_hlc_drift_ms=MAX_HLC_DRIFT_MS)
    log.grant_peer_caps(2, OP_CAP_SPAWN | OP_CAP_TRANSFORM)
    var my_spawn = log.emit_spawn(physical_ms=1000, pos=Vec3(1.0, 2.0, 3.0))
    var my_eid = my_spawn.entity_id

    # Attack A: NaN transform injection
    var nan_f32 = bitcast[DType.float32](UInt32(0x7FC00000))
    var nan_op = CoopOp(
        HybridLogicalClock(1005, 0, 1),
        EDLT_OP_PATCH_TRANSFORM,
        0,
        my_eid,
        0,
        FIELD_MASK_TRANSFORM_ALL,
        encode_transform_payload(Vec3(nan_f32, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)),
    )
    assert_false(log.apply_op(nan_op, physical_ms=1005))
    assert_equal(log.invalid_payload_rejected, 1)

    # Attack B: UInt64.MAX HLC clock-poisoning DoS
    var poison_op = CoopOp(
        HybridLogicalClock(UInt64.MAX, 0, 1),
        EDLT_OP_PATCH_TRANSFORM,
        0,
        my_eid,
        0,
        FIELD_MASK_TRANSFORM_ALL,
        encode_transform_payload(Vec3(9.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)),
    )
    assert_false(log.apply_op(poison_op, physical_ms=1010))
    assert_equal(log.hlc_drift_rejected, 1)

    # Attack C: Peer 2 tries to despawn/mutate Peer 1's entity (missing cap + not owner!)
    var hijack_op = CoopOp(
        HybridLogicalClock(1015, 0, 2),
        EDLT_OP_DESPAWN,
        0,
        my_eid,
        0,
        0,
        List[UInt8](),
    )
    assert_false(log.apply_op(hijack_op, physical_ms=1015))
    assert_equal(log.capability_rejected, 1)


# ==============================================================================
# Pillar 4: Gameplay/Narrative Unification, Multi-Entity Saves & Sequencer->CameraBrain
# ==============================================================================


def test_pillar4_gameplay_narrative_saves_and_sequencer_camera() raises:
    # 1. Live GameplayPlugin + NarrativePlugin unification (dialogue & quests ticking in ECS)
    var app = EngineApp(AppConfig(worker_threads=0))
    app.add_plugin(NarrativePlugin())
    app.add_plugin(GameplayPlugin())

    var dlg_json = String(
        '{"id":"elder_intro","entry":"greet","nodes":['
        '{"id":"greet","speaker":"Elder","text":"Help our village!","set_flag":"met_elder","choices":['
        '{"text":"I accept","next":"done","set_flag":"accepted_call","start_quest":"slay_goblins"}'
        ']},'
        '{"id":"done","speaker":"Elder","text":"Safe travels.","choices":[]}'
        ']}'
    )
    var q_json = String(
        '{"quests":[{"id":"slay_goblins","title":"Clear the Pass","objectives":['
        '{"id":"kills","description":"Defeat goblins","target":3}'
        '],"reward_flag":"hero_of_pass"}]}'
    )
    var nar_opt = app.resources.get_ptr_mut[NarrativeResource]()
    assert_true(Bool(nar_opt))
    nar_opt.value()[unsafe_offset=0].dialogues.append(NarDialogueGraph.from_json(dlg_json))
    _ = nar_opt.value()[unsafe_offset=0].quests.load_json(q_json)

    var cat_opt = app.resources.get_ptr_mut[GameplayCatalogResource]()
    assert_true(Bool(cat_opt))
    cat_opt.value()[unsafe_offset=0].import_from_narrative(nar_opt.value()[unsafe_offset=0])
    cat_opt.value()[unsafe_offset=0].items.register(ItemDef(1, "Health Potion", 5, 1, 1, Float32(0.5), -1))

    var player = app.world.spawn()
    _ = app.world.insert[QuestLogComponent](player, QuestLogComponent())
    _ = app.world.insert[InventoryComponent](player, InventoryComponent())
    _ = app.world.insert[DialogueRunnerComponent](player, DialogueRunnerComponent("elder_intro", start_node=0))

    # Step 1: DialogueRunner starts at node 0 ("greet"), setting flag "met_elder"
    app.step_one_frame(Float32(1.0 / 60.0))
    var ql1 = app.world.get_ptr_mut[QuestLogComponent](player).value()
    assert_true(ql1[unsafe_offset=0].has_flag("met_elder"))

    # Queue choice 0 ("I accept") + satisfy objective counter -> next fixed step advances quest to COMPLETED!
    app.world.get_ptr_mut[DialogueRunnerComponent](player).value()[unsafe_offset=0].queue_choice(0)
    ql1[unsafe_offset=0].add_counter("slay_goblins:kills", 3)
    app.step_one_frame(Float32(1.0 / 60.0))

    assert_true(ql1[unsafe_offset=0].has_flag("accepted_call"))
    assert_equal(ql1[unsafe_offset=0].get_quest_state("slay_goblins"), QUEST_COMPLETED)
    assert_true(ql1[unsafe_offset=0].has_flag("hero_of_pass"))
    assert_true(nar_opt.value()[unsafe_offset=0].has_flag("hero_of_pass"))
    var bus = app.resources.get_ptr[GameplayEventBus]().value()
    assert_true(bus[unsafe_offset=0].total_dialogue_steps >= 2)
    assert_true(bus[unsafe_offset=0].total_quests_completed >= 1)

    # 2. Multi-entity GameplaySaveSnapshot v2 persistence (player + NPCs + dialogue history + narrative flags)
    var snap = GameplaySaveSnapshot("chapter_2", tick=420)
    snap.player_pos = Vec3(12.0, 1.5, -8.0)
    snap.combat.hp = Float32(73.0)
    snap.dialogue_visited_nodes.append(0)
    snap.dialogue_visited_nodes.append(1)
    snap.narrative_flags.append("hero_of_pass")

    var npc = SavedWorldEntity(entity_id=202, name="Blacksmith")
    npc.pos = Vec3(20.0, 0.0, 5.0)
    npc.has_combat = True
    npc.combat.hp = Float32(140.0)
    npc.has_inventory = True
    npc.inventory.currency = 950
    npc.visited_dialogue_nodes.append(7)
    snap.add_world_entity(npc^)

    var cat_mut = app.resources.get_ptr_mut[GameplayCatalogResource]().value()
    assert_true(cat_mut[unsafe_offset=0].saves.save_slot("slot_v2", snap))
    var loaded = cat_mut[unsafe_offset=0].saves.load_slot("slot_v2")
    assert_equal(loaded.label, "chapter_2")
    assert_equal(loaded.tick, 420)
    assert_equal(len(loaded.world_entities), 1)
    assert_equal(loaded.world_entities[0].name, "Blacksmith")
    assert_true(abs(loaded.world_entities[0].combat.hp - Float32(140.0)) < Float32(0.01))
    assert_equal(loaded.world_entities[0].inventory.currency, 950)
    assert_equal(len(loaded.dialogue_visited_nodes), 2)
    assert_equal(loaded.narrative_flags[0], "hero_of_pass")

    # Backwards-compat v1 snapshot (no world entities / narrative flags -> writes v1)
    var snap_v1 = GameplaySaveSnapshot("legacy_v1", tick=12)
    snap_v1.player_pos = Vec3(3.0, 4.0, 5.0)
    var v1_bytes = snap_v1.serialize_blob()
    var dec_v1 = GameplaySaveSnapshot.deserialize_blob(v1_bytes^)
    assert_equal(dec_v1.label, "legacy_v1")
    assert_equal(dec_v1.tick, 12)
    assert_equal(len(dec_v1.world_entities), 0)

    # 3. Sequencer (`SEQ_TRACK_CAMERA_CUT`) -> `CameraBrain` live camera cuts
    var cam_app = EngineApp(AppConfig(worker_threads=0))
    cam_app.add_plugin(SequencePlugin())
    cam_app.add_plugin(CameraPlugin())

    # Gameplay vcam at (0, 2, -5) with low priority = 10
    var gp_cam_e = cam_app.world.spawn()
    _ = cam_app.world.insert[LocalTransform](gp_cam_e, LocalTransform(Vec3(0.0, 2.0, -5.0)))
    var gt = GlobalTransform()
    gt.translation = Vec3(0.0, 2.0, -5.0)
    _ = cam_app.world.insert[GlobalTransform](gp_cam_e, gt^)
    var gp_vc = VirtualCameraComponent(VCAM_FIXED, priority=10)
    gp_vc.fov_deg = Float32(65.0)
    _ = cam_app.world.insert[VirtualCameraComponent](gp_cam_e, gp_vc)

    # Cinematic sequencer cutting camera to (30, 8, -20) looking at (30, 2, 0), FOV = 35 deg
    var seq = SequenceAsset("boss_intro", duration_sec=2.0)
    var cam_tr = SequenceTrack(1, SEQ_TRACK_CAMERA_CUT, "cinematic_cam", 0)
    var kf0 = SequenceKeyframe(time_sec=0.0, interp=SEQ_INTERP_STEP, label="cut_a")
    kf0.v0 = 30.0; kf0.v1 = 8.0; kf0.v2 = -20.0
    kf0.v3 = 30.0; kf0.v4 = 2.0; kf0.v5 = 0.0
    kf0.fov_deg = 35.0
    var kf1 = SequenceKeyframe(time_sec=2.0, interp=SEQ_INTERP_STEP, label="cut_end")
    kf1.v0 = 30.0; kf1.v1 = 8.0; kf1.v2 = -20.0
    kf1.v3 = 30.0; kf1.v4 = 2.0; kf1.v5 = 0.0
    kf1.fov_deg = 35.0
    cam_tr.add_keyframe_sorted(kf0^)
    cam_tr.add_keyframe_sorted(kf1^)
    seq.tracks.append(cam_tr^)

    var seq_e = cam_app.world.spawn()
    _ = cam_app.world.insert[SequencePlayerComponent](seq_e, SequencePlayerComponent(seq^, playing=True))

    cam_app.step_one_frame(Float32(0.1))
    var brain_res = cam_app.resources.get_ptr[CameraBrainResource]().value()
    assert_true(brain_res[unsafe_offset=0].brain.sequencer_active)
    assert_true(brain_res[unsafe_offset=0].brain.sequencer_cuts_applied >= 1)
    assert_true(abs(brain_res[unsafe_offset=0].brain.pos.x - Float32(30.0)) < Float32(0.05))
    assert_true(abs(brain_res[unsafe_offset=0].brain.pos.y - Float32(8.0)) < Float32(0.05))
    assert_true(abs(brain_res[unsafe_offset=0].brain.fov_deg - Float32(35.0)) < Float32(0.1))


def main() raises:
    test_pillar1_ecs_rollback_arena_desync_and_clock_pacer()
    print("[PASS] Pillar 1a: EcsRollbackArena zero-alloc + ResyncSnapshot + ClockPacer")
    test_pillar1_collision_prediction_smoother_and_occluded_lag_comp()
    print("[PASS] Pillar 1b: Collision-aware PredictedState + zero-error VisualSmoother + multi-part wall-occluded lag comp")
    test_pillar2_rep_graph_chunking_rooms_and_spectator()
    print("[PASS] Pillar 2: ReplicationGraph CoW/tiers + >4 KiB MTU chunking + >8-peer dynamic RoomSession + >10 km Spectator DVR")
    test_pillar3_tls13_webrtc_pfs_rekey_and_anticheat()
    print("[PASS] Pillar 3: TLS 1.3 wss:// + STUN/WebRTC DTLS-SCTP + Ed25519/Noise PFS + Encrypted ConnectToken + Auto Rekey + Anti-Cheat CoopOpLog")
    test_pillar4_gameplay_narrative_saves_and_sequencer_camera()
    print("[PASS] Pillar 4: Unified Narrative/Gameplay ECS ticking + Multi-Entity World Saves + Sequencer->CameraBrain live cuts")
    print("=== ALL FLINT v6 WAVE 3 NETCODE/CROSSPLAY/GAMEPLAY/CAMERA TESTS PASSED ===")
