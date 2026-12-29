"""Flint v5 Sprint v22 Stream F Regression Suite (`tests/test_flint_v6_w5_net_gameplay_ui.mojo`).

Verifies all 4 R18 Netcode, Gameplay & UI 8 -> 9 promotions:
  1. #094: Default forward-secure rekeying (`NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS == 4096`),
     auto-generated Ed25519 server identity in `NetTransportResource.bind_udp` (`udp_ed25519_public`),
     and HMAC key/tag zeroization in `WebBridgeGateway._send_udp_register`.
  2. #092: `PredictionPlugin[InputT]` auto-reconcile & `VisualSmoother.step(dt)`,
     `CombatNetPlugin` auto-dispatch (`CombatAttackIntentQueueResource` / `CombatAttackIntentComponent`
     -> `ServerCombatLagCompResolver.resolve_attack` -> `KillcamRecorder.on_damage_event`),
     and `RollbackDriverResource.stall_this_frame` forcing `due_steps = 0` on multi-step hitches.
  3. #095: Live ECS `defender_forward` directional guard-arc hit vs backstab in `_sys_gameplay_fixed`,
     and first-class `DialogueGraph.entry_node_id` (retiring `DialogueEntryRegistryResource`).
  4. #099: Single-pass `parse_rich_from_input_map`, shared `mouse_button_label` in `input_map.mojo`,
     and `UiContext.action_glyphs` cross-frame caching with `InputMap.revision` + device invalidation.
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    FixedTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
)
from flint.camera.physical import CameraOpticsPacket, PhysicalCameraModel
from flint.camera.plugin import CameraBrainResource, CameraPlugin, VirtualCameraComponent
from flint.core.cvars import CVarRegistry
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.ecs.world import Entity, ParallelCommands, World, comp_hash64
from flint.gameplay.combat import (
    CombatStateComponent,
    HitboxComponent,
    HurtboxComponent,
)
from flint.gameplay.dialogue_quest import (
    DialogueChoice,
    DialogueGraph,
    DialogueNode,
    DialogueRunnerComponent,
    GameplayCondition,
    GameplayEffect,
    QUEST_ACTIVE,
    QUEST_COMPLETED,
    QuestDef,
    QuestLogComponent,
)
from flint.gameplay.inventory_save import (
    GameplayCatalogResource,
    InventoryComponent,
    ItemDef,
)
from flint.gameplay.plugin import (
    DIALOGUE_START_AT_ENTRY,
    GameplayEventBus,
    GameplayPlugin,
    dialogue_entry_node_id,
)
from flint.input.input_map import (
    INPUT_DEV_KBM,
    INPUT_DEV_SONY,
    INPUT_DEV_SWITCH,
    INPUT_DEV_XBOX,
    InputContext,
    InputMap,
    mouse_button_label as im_mouse_button_label,
)
from flint.narrative.kit import (
    NarrativePlugin,
    compile_dialogue_json_to_catalog,
)
from flint.net.bitpack import BitReader, BitWriter
from flint.net.combat_net import (
    CombatAttackIntent,
    CombatAttackIntentComponent,
    CombatAttackIntentQueueResource,
    CombatNetPlugin,
    CombatNetResource,
    MultiPartHurtboxRig,
)
from flint.net.hub import (
    NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS,
    NetHub,
)
from flint.net.kex import (
    ED25519_PUBLIC_BYTES,
    NOISE_PATTERN_XX,
    X25519_KEY_BYTES,
    fill_secure_random,
    is_all_zero,
)
from flint.net.plugin import (
    NetReplicationResource,
    NetTransportResource,
    NetworkIdentityComponent,
    PredictionPlugin,
    PredictionResource,
    RollbackDriverResource,
)
from flint.net.prediction import PredictedState
from flint.net.replicator import ReplicatedEntity
from flint.net.rollback import RollbackInput
from flint.net.room import RoomCode, RoomDirectoryRelay
from flint.net.socket_udp import NetEndpoint
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.net.ws_transport import WebBridgeGateway, WsTransport
from flint.assets.json import parse_json
from flint.platform.input import InputState, PAD_A, PAD_B, PAD_X, PAD_Y
from flint.audio.speech import SpeechQueue
from flint.render.render_world import RenderWorld
from flint.scene.sequencer import (
    SEQ_TRACK_CAMERA_CUT,
    SequenceAsset,
    SequenceCurveKeyframe,
    SequenceCurveTrack,
    SequenceKeyframe,
    SequencePlayerComponent,
    SequencePlugin,
    SequenceTrack,
)
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform
from flint.text.rich_text import SPAN_BUTTON, parse_rich_from_input_map
from flint.ui.button_glyphs import (
    PAD_LAYOUT_SONY,
    PAD_LAYOUT_SWITCH,
    PAD_LAYOUT_XBOX,
    mouse_button_label as bg_mouse_button_label,
)
from flint.ui.context import UI_KEY_TAB, UiContext
from flint.ui.hud import (
    HudAccessibilityConfig,
    HudSubtitleQueue,
    ScreenReaderBridge,
)


@fieldwise_init
struct _V22PredInput(RollbackInput):
    var dx: Int8

    def __init__(out self):
        self.dx = 0

    def encode_bits(self, mut writer: BitWriter):
        writer.write_u8(UInt8(Int(self.dx) & 0xFF))

    def decode_bits(mut self, mut reader: BitReader):
        var v = Int(reader.read_u8())
        self.dx = Int8(v - 256 if v >= 128 else v)

    def same_input(self, other: Self) -> Bool:
        return self.dx == other.dx


struct _FixedStepCounterRes(Resource, Copyable, ImplicitlyCopyable, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.test.v22f.FixedStepCounterRes")
    var steps: Int

    def __init__(out self):
        self.steps = 0


def _sys_count_fixed_steps(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    var c_opt = res_ptr[unsafe_offset=0].get_ptr_mut[_FixedStepCounterRes]()
    if c_opt:
        c_opt.value()[unsafe_offset=0].steps += 1


def test_094_default_rekey_ed25519_and_zeroize() raises:
    assert_equal(NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS, UInt64(4096))

    # 1. Default NetHub sets rekey_interval_packets == 4096 and auto-enables rekey on Noise_XX sessions
    var sim = VirtualNetSim(seed=9401, one_way_latency_ms=1.0, jitter_ms=0.0)
    var srv_ep = NetEndpoint.ipv4(10, 0, 0, 1, 9401)
    var cli_ep = NetEndpoint.ipv4(10, 0, 0, 2, 9402)
    var srv_h = NetHub[VirtualEndpoint](sim.create_endpoint(srv_ep), accept=True)
    var cli_h = NetHub[VirtualEndpoint](sim.create_endpoint(cli_ep), accept=False)
    assert_equal(srv_h.rekey_interval_packets, UInt64(4096))
    assert_equal(cli_h.rekey_interval_packets, UInt64(4096))

    var srv_priv = List[UInt8]()
    var cli_priv = List[UInt8]()
    var srv_ed = List[UInt8]()
    assert_true(fill_secure_random(srv_priv, X25519_KEY_BYTES))
    assert_true(fill_secure_random(cli_priv, X25519_KEY_BYTES))
    assert_true(fill_secure_random(srv_ed, 32))
    assert_true(
        srv_h.enable_noise_pfs_handshake(
            srv_priv, ed25519_seed=srv_ed, pattern=NOISE_PATTERN_XX, require_cookie=True
        )
    )
    assert_equal(len(srv_h.noise_ed_pub), ED25519_PUBLIC_BYTES)
    assert_true(
        cli_h.begin_noise_pfs_connect(
            srv_ep,
            cli_priv,
            client_id=UInt64(42),
            expected_server_ed_pub=srv_h.noise_ed_pub,
            pattern=NOISE_PATTERN_XX,
            require_server_ed25519=True,
            now_ms=10.0,
        )
    )
    for step in range(12):
        var t = 10.0 + Float64(step) * 5.0
        sim.set_time_ms(t)
        srv_h.poll(t)
        sim.set_time_ms(t + 1.0)
        cli_h.poll(t + 1.0)
    _ = sim.now_ms()
    assert_equal(srv_h.noise_pfs_sessions, 1)
    assert_equal(cli_h.noise_pfs_sessions, 1)
    assert_true(cli_h.kx_cid >= 0)
    assert_equal(
        cli_h.chans[cli_h.kx_cid].rekey_interval_packets,
        NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS,
        "client Noise session must auto-enable 4096-packet forward-secure rekeying",
    )
    var srv_cid = srv_h.find(cli_ep)
    assert_true(srv_cid >= 0)
    assert_equal(
        srv_h.chans[srv_cid].rekey_interval_packets,
        NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS,
        "server Noise session must auto-enable 4096-packet forward-secure rekeying",
    )

    # 2. NetTransportResource.bind_udp auto-generates Ed25519 server identity and exposes udp_ed25519_public
    var tr = NetTransportResource()
    assert_true(tr.bind_udp(NetEndpoint.ipv4(127, 0, 0, 1, 0)))
    assert_equal(len(tr.udp_hubs), 1)
    assert_equal(len(tr.udp_ed25519_public), ED25519_PUBLIC_BYTES)
    assert_false(is_all_zero(tr.udp_ed25519_public))
    assert_equal(len(tr.udp_hubs[0].noise_ed_pub), ED25519_PUBLIC_BYTES)
    for i in range(ED25519_PUBLIC_BYTES):
        assert_equal(tr.udp_ed25519_public[i], tr.udp_hubs[0].noise_ed_pub[i])
    assert_equal(
        tr.udp_hubs[0].rekey_interval_packets, NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS
    )

    # Client pins server's auto-generated udp_ed25519_public over real localhost UDP Noise_XX
    var srv_udp_ep = NetEndpoint.ipv4(
        127, 0, 0, 1, Int(tr.udp_hubs[0].local_endpoint().port)
    )
    var tok = tr.issue_udp_connect_token(UInt64(777), UInt64(1000000))
    var tr_cli = NetTransportResource()
    assert_true(
        tr_cli.bind_udp(
            NetEndpoint.ipv4(127, 0, 0, 1, 0),
            accept=False,
            require_secure_transport=False,
        )
    )
    var c_priv = List[UInt8]()
    assert_true(fill_secure_random(c_priv, X25519_KEY_BYTES))
    assert_true(
        tr_cli.udp_hubs[0].begin_noise_pfs_connect(
            srv_udp_ep,
            c_priv,
            client_id=UInt64(777),
            expected_server_ed_pub=tr.udp_ed25519_public,
            connect_token=tok,
            pattern=NOISE_PATTERN_XX,
            require_server_ed25519=True,
            now_ms=100.0,
        )
    )
    for step in range(16):
        var t = 100.0 + Float64(step) * 5.0
        tr.udp_hubs[0].poll(t)
        tr_cli.udp_hubs[0].poll(t + 1.0)
    assert_equal(tr.udp_hubs[0].noise_pfs_sessions, 1)
    assert_equal(tr_cli.udp_hubs[0].noise_pfs_sessions, 1)
    assert_equal(
        tr_cli.udp_hubs[0].chans[tr_cli.udp_hubs[0].kx_cid].rekey_interval_packets,
        NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS,
    )
    tr.close()
    tr_cli.close()

    # 3. WebBridgeGateway._send_udp_register still authenticates ROOM_MSG_JOIN cleanly after k/mac zeroization
    var wsim = VirtualNetSim(seed=9402, one_way_latency_ms=1.0, jitter_ms=0.0)
    var relay_ep = NetEndpoint.ipv4(10, 0, 1, 1, 9500)
    var bridge_ep = NetEndpoint.ipv4(10, 0, 1, 2, 9501)
    var relay = RoomDirectoryRelay[VirtualEndpoint](wsim.create_endpoint(relay_ep))
    var ws_t = WsTransport(0)
    var bridge = WebBridgeGateway[VirtualEndpoint](
        ws_t^, wsim.create_endpoint(bridge_ep), relay_ep, auto_register_relay=True
    )
    var code = RoomCode.from_seed(UInt64(0xCAFE94))
    var code_str = code.to_string()
    _ = relay.provision_room(code, max_peers=8)
    var cid_ws = bridge.ws.inject_virtual_client()[0]
    assert_true(cid_ws >= 0)
    var hs_str = (
        "GET /ws?room="
        + code_str
        + " HTTP/1.1\r\n"
        + "Host: localhost\r\n"
        + "Upgrade: websocket\r\n"
        + "Connection: Upgrade\r\n"
        + "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        + "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    var hs_bytes = List[UInt8]()
    for b in hs_str.as_bytes():
        hs_bytes.append(b)
    assert_true(bridge.ws.feed_virtual_client_bytes(cid_ws, hs_bytes))
    _ = bridge.poll()
    wsim.advance_ms(5.0)
    var relay_handled = relay.poll(wsim.now_ms())
    assert_true(relay_handled >= 1, "HMAC-signed ROOM_MSG_JOIN from _send_udp_register must be accepted by relay")
    assert_true(relay.rooms_created >= 1)
    _ = wsim.now_ms()

    print("[PASS] test_094_default_rekey_ed25519_and_zeroize")


def test_092_prediction_combat_net_and_stall_clamp() raises:
    # 1. PredictionPlugin[InputT] drives reconcile_from_server + VisualSmoother.step(dt) automatically
    var p_app = EngineApp(AppConfig(headless=True))
    p_app.add_plugin(PredictionPlugin[_V22PredInput](capacity=64, tracked_net_id=10))
    var local_e = p_app.world.spawn()
    _ = p_app.world.insert[LocalTransform](local_e, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = p_app.world.insert[NetworkIdentityComponent](
        local_e, NetworkIdentityComponent(net_id=10, owner_peer_id=1, is_local=True, authority=0)
    )
    var cs_local = CombatStateComponent(max_hp=100.0, max_poise=50.0, team=1)
    cs_local.hp = Float32(72.0)
    _ = p_app.world.insert[CombatStateComponent](local_e, cs_local^)

    var pred_ptr = p_app.resources.get_ptr_mut[PredictionResource[_V22PredInput]]().value()
    var rep_ptr = p_app.resources.get_ptr_mut[NetReplicationResource]().value()
    rep_ptr[unsafe_offset=0].net_id_to_entity[10] = local_e.to_bits()

    # Push 3 local predictions (ticks 1..3), then feed an authoritative server snapshot at tick 2 with a 2.0m correction
    assert_true(
        pred_ptr[unsafe_offset=0].predict_local(
            rep_ptr[unsafe_offset=0], 1, _V22PredInput(1), PredictedState(pos=Vec3(1.0, 0.0, 0.0))
        )
    )
    assert_true(
        pred_ptr[unsafe_offset=0].predict_local(
            rep_ptr[unsafe_offset=0], 2, _V22PredInput(1), PredictedState(pos=Vec3(2.0, 0.0, 0.0))
        )
    )
    assert_true(
        pred_ptr[unsafe_offset=0].predict_local(
            rep_ptr[unsafe_offset=0], 3, _V22PredInput(1), PredictedState(pos=Vec3(3.0, 0.0, 0.0))
        )
    )
    var auth_ent = ReplicatedEntity(10)
    auth_ent.active = True
    auth_ent.pos = Vec3(4.0, 0.0, 0.0)
    _ = rep_ptr[unsafe_offset=0].upsert_client_entity(auth_ent)
    rep_ptr[unsafe_offset=0].receiver.has_acked_input_seq = True
    rep_ptr[unsafe_offset=0].receiver.last_acked_input_seq = 2

    p_app.step_one_frame(Float32(1.0 / 60.0))
    ref pred_after1 = p_app.resources.get_ptr[PredictionResource[_V22PredInput]]().value()[unsafe_offset=0]
    assert_equal(pred_after1.reconciliations, 1, "PredictionPlugin must auto-reconcile on server ack")
    assert_equal(pred_after1.smoother_steps, 1, "PredictionPlugin must auto-step VisualSmoother")
    assert_true(
        abs(pred_after1.last_reconciled_state.hp - Float32(72.0)) < Float32(1e-3),
        "PredictionPlugin must carry authoritative combat HP into reconciled state",
    )
    var err_after_1 = pred_after1.smoother.pos_offset.length()
    assert_true(err_after_1 > Float32(0.01), "misprediction must record non-zero visual correction offset")

    # Step several more frames and verify VisualSmoother decays smoothly & moves LocalTransform toward reconciled pos (5.0)
    for _ in range(10):
        p_app.step_one_frame(Float32(1.0 / 60.0))
    ref pred_after11 = p_app.resources.get_ptr[PredictionResource[_V22PredInput]]().value()[unsafe_offset=0]
    assert_equal(pred_after11.smoother_steps, 11)
    assert_true(
        pred_after11.smoother.pos_offset.length() < err_after_1,
        "VisualSmoother error must decay across frames",
    )
    var lt_after = p_app.world.get_ptr[LocalTransform](local_e).value()[unsafe_offset=0]
    assert_true(
        abs(lt_after.translation.x - pred_after11.visual_pos().x) < Float32(1e-3),
        "PredictionPlugin must apply smoothed visual pose to LocalTransform",
    )
    p_app.shutdown()

    # 2. CombatNetPlugin auto-dispatch: CombatAttackIntentQueueResource + CombatAttackIntentComponent -> resolve_attack -> KillcamRecorder
    var c_app = EngineApp(AppConfig(headless=True))
    c_app.add_plugin(CombatNetPlugin(max_rewind_ms=250.0, killcam_fps=20))
    var att_e = c_app.world.spawn()
    var def_e = c_app.world.spawn()
    var att_id = Int(att_e.index)
    var def_id = Int(def_e.index)

    _ = c_app.world.insert[GlobalTransform](att_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 0.0))))
    _ = c_app.world.insert[CombatStateComponent](att_e, CombatStateComponent(100.0, 50.0, team=1))

    _ = c_app.world.insert[GlobalTransform](def_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 2.0))))
    var def_cs = CombatStateComponent(max_hp=30.0, max_poise=50.0, team=2)
    _ = c_app.world.insert[CombatStateComponent](def_e, def_cs^)
    _ = c_app.world.insert[MultiPartHurtboxRig](def_e, MultiPartHurtboxRig.humanoid_default(def_id))

    # Record initial frames so hurtbox & killcam history exist
    for _ in range(4):
        c_app.step_one_frame(Float32(1.0 / 60.0))

    var cnr_now_ms = c_app.resources.get_ptr[CombatNetResource]().value()[unsafe_offset=0].resolver.latest_server_time_ms
    var intent = CombatAttackIntent()
    intent.attacker_id = att_id
    intent.attack_id = UInt64(9201)
    intent.client_view_time_ms = cnr_now_ms
    intent.is_raycast = True
    intent.aim_origin = Vec3(0.0, 1.82, 0.0)
    intent.aim_dir = Vec3(0.0, 0.0, 1.0)
    intent.max_range = Float32(10.0)
    intent.hitbox = HitboxComponent()
    intent.hitbox.active = True
    intent.hitbox.team = 1
    intent.hitbox.attack_id = UInt64(9201)
    intent.hitbox.base_damage = Float32(25.0)  # x2.0 headshot = 50 >= 30 HP -> lethal kill!

    c_app.resources.get_ptr_mut[CombatAttackIntentQueueResource]().value()[unsafe_offset=0].enqueue(
        intent, target_defender_id=def_id
    )
    c_app.step_one_frame(Float32(1.0 / 60.0))

    ref q_after = c_app.resources.get_ptr[CombatAttackIntentQueueResource]().value()[unsafe_offset=0]
    ref cnr_after = c_app.resources.get_ptr[CombatNetResource]().value()[unsafe_offset=0]
    ref def_cs_after = c_app.world.get_ptr[CombatStateComponent](def_e).value()[unsafe_offset=0]
    assert_equal(q_after.total_intents_processed, 1)
    assert_equal(q_after.total_hits_resolved, 1)
    assert_true(def_cs_after.is_dead, "auto-dispatched lethal headshot must kill defender")
    assert_equal(q_after.total_killcams_triggered, 1, "lethal hit must trigger KillcamRecorder.on_damage_event")
    assert_equal(len(cnr_after.killcam.exported_clips), 1)
    assert_true(len(cnr_after.killcam.exported_clips[0].flrp_v4_bytes) > 0)
    assert_true(cnr_after.killcam.exported_clips[0].ghost_hash.startswith("r."))

    # Also test entity-attached CombatAttackIntentComponent dispatch on a second defender
    var def2_e = c_app.world.spawn()
    var def2_id = Int(def2_e.index)
    _ = c_app.world.insert[GlobalTransform](def2_e, GlobalTransform.from_local(LocalTransform(Vec3(2.0, 0.0, 2.0))))
    _ = c_app.world.insert[CombatStateComponent](def2_e, CombatStateComponent(100.0, 50.0, team=2))
    _ = c_app.world.insert[MultiPartHurtboxRig](def2_e, MultiPartHurtboxRig.humanoid_default(def2_id))
    c_app.step_one_frame(Float32(1.0 / 60.0))
    var t2_ms = c_app.resources.get_ptr[CombatNetResource]().value()[unsafe_offset=0].resolver.latest_server_time_ms
    var intent2 = intent.copy()
    intent2.aim_origin = Vec3(2.0, 1.82, 0.0)
    intent2.attack_id = UInt64(9202)
    intent2.hitbox.attack_id = UInt64(9202)
    intent2.client_view_time_ms = t2_ms
    _ = c_app.world.insert[CombatAttackIntentComponent](
        att_e, CombatAttackIntentComponent(intent2, target_defender_id=def2_id)
    )
    c_app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(
        c_app.resources.get_ptr[CombatAttackIntentQueueResource]().value()[unsafe_offset=0].total_hits_resolved,
        2,
    )
    assert_true(
        c_app.world.get_ptr[CombatStateComponent](def2_e).value()[unsafe_offset=0].hp < Float32(100.0)
    )
    c_app.shutdown()

    # 3. RollbackDriverResource.stall_this_frame forces due_steps = 0 even on a 50ms (3-step) hitch!
    var s_app = EngineApp(AppConfig(headless=True))
    s_app.insert_resource[RollbackDriverResource](RollbackDriverResource())
    s_app.insert_resource[_FixedStepCounterRes](_FixedStepCounterRes())
    _ = s_app.add_system(
        STAGE_FIXED_UPDATE,
        "test.v22f.count_fixed",
        _sys_count_fixed_steps,
        exclusive=True,
    )
    s_app.startup()

    # Stall active + 50ms multi-step hitch (would normally execute 3 fixed ticks at 60 Hz)
    s_app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].stall_this_frame = True
    s_app.step_one_frame(Float32(0.05))
    assert_equal(
        s_app.resources.get_ptr[_FixedStepCounterRes]().value()[unsafe_offset=0].steps,
        0,
        "stall_this_frame=True must force due_steps=0 on multi-step hitch",
    )
    assert_equal(
        Int(s_app.resources.get_ptr[FixedTime]().value()[unsafe_offset=0].tick_count),
        0,
    )

    # Clear stall + 50ms frame -> advances 3 fixed ticks cleanly
    s_app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].stall_this_frame = False
    s_app.step_one_frame(Float32(0.05))
    assert_equal(
        s_app.resources.get_ptr[_FixedStepCounterRes]().value()[unsafe_offset=0].steps,
        3,
        "clearing stall_this_frame must allow normal multi-step fixed ticks",
    )
    s_app.shutdown()

    print("[PASS] test_092_prediction_combat_net_and_stall_clamp")


def test_095_ecs_guard_arc_and_first_class_entry_node_id() raises:
    # 1. Live ECS directional guard-arc hit vs backstab via GameplayPlugin._sys_gameplay_fixed
    var app = EngineApp(AppConfig(headless=True))
    app.add_plugin(GameplayPlugin())

    var def_e = app.world.spawn()
    var def_cs = CombatStateComponent(max_hp=200.0, max_poise=200.0, team=2)
    def_cs.stamina = Float32(100.0)
    def_cs.max_stamina = Float32(100.0)
    def_cs.start_guard(parry_window_sec=Float32(0.0))
    _ = app.world.insert[CombatStateComponent](def_e, def_cs^)
    _ = app.world.insert[HurtboxComponent](
        def_e, HurtboxComponent(enabled=True, local_offset=Vec3(0.0, 0.0, 0.0), radius=Float32(0.5))
    )
    # Defender at origin facing +Z (identity rotation)
    _ = app.world.insert[GlobalTransform](
        def_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity()))
    )

    var att_e = app.world.spawn()
    var att_cs = CombatStateComponent(max_hp=100.0, max_poise=50.0, team=1)
    att_cs.is_attacking = True
    att_cs.attack_tick = 2
    _ = app.world.insert[CombatStateComponent](att_e, att_cs^)
    var hb = HitboxComponent()
    hb.active = True
    hb.active_start_tick = 1
    hb.active_end_tick = 20
    hb.team = 1
    hb.local_offset = Vec3(0.0, 0.0, 0.0)
    hb.radius = Float32(0.5)
    hb.base_damage = Float32(20.0)
    hb.poise_damage = Float32(10.0)
    hb.iframe_grant_ticks = 0
    hb.attack_id = UInt64(9501)
    _ = app.world.insert[HitboxComponent](att_e, hb^)
    # Attack 1: from FRONT (+Z) -> must be BLOCKED by defender's guard arc!
    _ = app.world.insert[GlobalTransform](
        att_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 0.35), Quat.identity()))
    )

    app.step_one_frame(Float32(1.0 / 60.0))
    var evs1 = app.resources.get_ptr_mut[GameplayEventBus]().value()[unsafe_offset=0].drain_damage_events()
    assert_equal(len(evs1), 1)
    assert_true(evs1[0].was_blocked, "frontal hit in ECS must be blocked by defender_forward guard arc (#095)")
    assert_true(evs1[0].final_damage < Float32(20.0))

    # Attack 2: from BEHIND (-Z) -> backstab must BYPASS guard arc for full damage!
    app.world.get_ptr_mut[GlobalTransform](att_e).value()[unsafe_offset=0].translation = Vec3(0.0, 0.0, -0.35)
    app.world.get_ptr_mut[HitboxComponent](att_e).value()[unsafe_offset=0].attack_id = UInt64(9502)
    app.world.get_ptr_mut[HitboxComponent](att_e).value()[unsafe_offset=0].has_prev_world_pos = False
    app.world.get_ptr_mut[CombatStateComponent](def_e).value()[unsafe_offset=0].guarding = True
    app.world.get_ptr_mut[CombatStateComponent](def_e).value()[unsafe_offset=0].hitstop_ticks = 0
    app.world.get_ptr_mut[CombatStateComponent](att_e).value()[unsafe_offset=0].hitstop_ticks = 0
    app.world.get_ptr_mut[CombatStateComponent](att_e).value()[unsafe_offset=0].attack_tick = 2
    app.step_one_frame(Float32(1.0 / 60.0))
    var evs2 = app.resources.get_ptr_mut[GameplayEventBus]().value()[unsafe_offset=0].drain_damage_events()
    assert_equal(len(evs2), 1)
    assert_false(evs2[0].was_blocked, "backstab behind defender_forward must bypass guard in live ECS (#095)")
    assert_true(abs(evs2[0].final_damage - Float32(20.0)) < Float32(1e-3))

    # Attack 3: rotate defender 180 deg around Y (now facing -Z) -> attacker at (0, 0, -0.35) is now in FRONT and blocked!
    app.world.get_ptr_mut[GlobalTransform](def_e).value()[unsafe_offset=0].rotation = Quat(0.0, 1.0, 0.0, 0.0)
    app.world.get_ptr_mut[HitboxComponent](att_e).value()[unsafe_offset=0].attack_id = UInt64(9503)
    app.world.get_ptr_mut[HitboxComponent](att_e).value()[unsafe_offset=0].has_prev_world_pos = False
    app.world.get_ptr_mut[CombatStateComponent](def_e).value()[unsafe_offset=0].guarding = True
    app.world.get_ptr_mut[CombatStateComponent](def_e).value()[unsafe_offset=0].hitstop_ticks = 0
    app.world.get_ptr_mut[CombatStateComponent](att_e).value()[unsafe_offset=0].hitstop_ticks = 0
    app.world.get_ptr_mut[CombatStateComponent](att_e).value()[unsafe_offset=0].attack_tick = 2
    app.step_one_frame(Float32(1.0 / 60.0))
    var evs3 = app.resources.get_ptr_mut[GameplayEventBus]().value()[unsafe_offset=0].drain_damage_events()
    assert_equal(len(evs3), 1)
    assert_true(evs3[0].was_blocked, "rotated defender facing -Z must block attacker at -Z (#095)")

    # 2. First-class DialogueGraph.entry_node_id without any DialogueEntryRegistryResource sidecar
    var dlg_json = (
        '{"id":"oracle_v22","entry":"welcome","nodes":['
        + '{"id":"farewell","speaker":"Oracle","text":"Farewell."},'
        + '{"id":"lore","speaker":"Oracle","text":"Ancient lore."},'
        + '{"id":"welcome","speaker":"Oracle","text":"Greetings!","set_flag":"met_oracle",'
        + '"choices":[{"text":"Tell me lore","next":"lore"}]}'
        + "]}"
    )
    var np = NarrativePlugin()
    np.add_dialogue_json(dlg_json)
    np.build(app)

    ref cat = app.resources.get_ptr[GameplayCatalogResource]().value()[unsafe_offset=0]
    var gidx = cat.find_dialogue("oracle_v22")
    assert_true(gidx >= 0)
    assert_equal(cat.dialogues[gidx].entry_node_id, 2)
    assert_equal(dialogue_entry_node_id(app.resources, "oracle_v22"), 2)

    # Also verify compile_dialogue_json_to_catalog populates entry_node_id directly
    var direct_cat = GameplayCatalogResource()
    var direct_entry = compile_dialogue_json_to_catalog(dlg_json, direct_cat)
    assert_equal(direct_entry, 2)
    assert_equal(direct_cat.dialogues[0].entry_node_id, 2)

    # Verify manual graph without explicit entry_node_id falls back cleanly to nodes[0].node_id
    var manual_g = DialogueGraph("manual_npc")
    assert_equal(manual_g.entry_node_id, -1)
    _ = manual_g.add_node(DialogueNode(7, "Guard", "Halt!"))
    assert_equal(manual_g.resolved_entry_node_id(), 7)

    # Live ECS DialogueRunner starts at first-class entry_node_id=2 and fires on_enter_effects
    var hero = app.world.spawn()
    _ = app.world.insert[QuestLogComponent](hero, QuestLogComponent())
    _ = app.world.insert[DialogueRunnerComponent](
        hero, DialogueRunnerComponent("oracle_v22", DIALOGUE_START_AT_ENTRY)
    )
    app.step_one_frame(Float32(1.0 / 60.0))
    ref dr = app.world.get_ptr[DialogueRunnerComponent](hero).value()[unsafe_offset=0]
    assert_true(dr.runner.active)
    assert_equal(dr.runner.current_node_id, 2)
    assert_true(app.world.get_ptr[QuestLogComponent](hero).value()[unsafe_offset=0].has_flag("met_oracle"))
    app.shutdown()

    print("[PASS] test_095_ecs_guard_arc_and_first_class_entry_node_id")


def test_099_rich_text_shared_mouse_labels_and_ui_glyph_cache() raises:
    # 1. Shared mouse_button_label from input_map.mojo & re-exported in button_glyphs.mojo
    assert_equal(im_mouse_button_label(0), "LMB")
    assert_equal(im_mouse_button_label(1), "RMB")
    assert_equal(im_mouse_button_label(2), "MMB")
    assert_equal(im_mouse_button_label(3), "MB4")
    assert_equal(im_mouse_button_label(4), "MB5")
    assert_equal(bg_mouse_button_label(0), im_mouse_button_label(0))
    assert_equal(bg_mouse_button_label(2), im_mouse_button_label(2))

    # 2. Single-pass parse_rich_from_input_map across KBM (mouse + key), Xbox, Sony, Switch + unknown literal
    var imap = InputMap()
    var rev0 = imap.revision
    _ = imap.register_action("fire")
    _ = imap.register_action("jump")
    assert_true(imap.revision > rev0, "register_action must bump InputMap.revision")
    var ctx = InputContext("Play", 10)
    ctx.bind_mouse_button("fire", 0)
    ctx.bind_key("jump", 32)  # Space
    ctx.bind_pad_button("fire", PAD_X)
    ctx.bind_pad_button("jump", PAD_A)
    imap.add_context(ctx^)
    imap.push_context("Play")

    imap.active_device = INPUT_DEV_KBM
    var sp_kbm = parse_rich_from_input_map("Attack [btn=fire] Jump [btn=jump] [btn=unknown_xyz]", imap)
    assert_equal(sp_kbm[1].kind, SPAN_BUTTON)
    assert_equal(sp_kbm[1].text, "LMB")
    assert_equal(sp_kbm[3].kind, SPAN_BUTTON)
    assert_equal(sp_kbm[3].text, "Space")
    assert_true(sp_kbm[len(sp_kbm) - 1].text.find("[btn=unknown_xyz]").or_else(-1) >= 0)

    imap.active_device = INPUT_DEV_XBOX
    var sp_xbox = parse_rich_from_input_map("[btn=fire] [btn=jump]", imap, PAD_LAYOUT_XBOX)
    assert_equal(sp_xbox[0].text, "X")
    assert_equal(sp_xbox[2].text, "A")

    imap.active_device = INPUT_DEV_SWITCH
    var sp_sw = parse_rich_from_input_map("[btn=jump]", imap, PAD_LAYOUT_SWITCH)
    assert_equal(sp_sw[0].text, "B")  # Switch South = B

    imap.active_device = INPUT_DEV_SONY
    var sp_sony = parse_rich_from_input_map("[btn=jump]", imap, PAD_LAYOUT_SONY)
    assert_equal(sp_sony[0].text, "")  # Sony face buttons draw geometric Cross symbol

    # 3. UiContext.action_glyphs cross-frame cache hit & invalidation on InputMap device change / rebind / stack change
    var ui = UiContext()
    var inp = InputState()
    imap.active_device = INPUT_DEV_KBM

    # Frame 1: cold cache miss
    ui.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), imap)
    ui.end_frame()
    assert_equal(ui.action_glyph_cache_misses, 1)
    assert_equal(ui.action_glyph_cache_hits, 0)
    assert_equal(ui.action_glyphs.get("fire").value().label, "LMB")
    assert_equal(ui.action_glyphs.get("jump").value().label, "Space")

    # Frames 2 & 3: unchanged InputMap -> cache hits (zero dict rebuilds!)
    ui.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), imap)
    ui.end_frame()
    ui.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), imap)
    ui.end_frame()
    assert_equal(ui.action_glyph_cache_misses, 1)
    assert_equal(ui.action_glyph_cache_hits, 2)

    # Frame 4: rebind key via InputMap.rebind_key -> bumps revision -> invalidates cache immediately
    var rev_before_rebind = imap.revision
    assert_true(imap.rebind_key("Play", "jump", 69))  # 'E'
    assert_true(imap.revision > rev_before_rebind)
    ui.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), imap)
    ui.end_frame()
    assert_equal(ui.action_glyph_cache_misses, 2)
    assert_equal(ui.action_glyphs.get("jump").value().label, "E")

    # Frame 5: device switch to Xbox -> invalidates cache immediately
    imap.active_device = INPUT_DEV_XBOX
    ui.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), imap)
    ui.end_frame()
    assert_equal(ui.action_glyph_cache_misses, 3)
    assert_equal(ui.action_glyphs.get("jump").value().label, "A")
    assert_equal(ui.action_glyphs.get("fire").value().label, "X")

    # Frame 6: steady Xbox frame -> cache hit again!
    ui.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), imap)
    ui.end_frame()
    assert_equal(ui.action_glyph_cache_misses, 3)
    assert_equal(ui.action_glyph_cache_hits, 3)

    # Frame 7: context stack push -> bumps revision -> invalidates cache
    var modal_ctx = InputContext("Modal", 20)
    modal_ctx.bind_pad_button("jump", PAD_B)
    imap.add_context(modal_ctx^)
    imap.push_context("Modal")
    ui.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), imap)
    ui.end_frame()
    assert_equal(ui.action_glyph_cache_misses, 4)
    assert_equal(ui.action_glyphs.get("jump").value().label, "B")

    print("[PASS] test_099_rich_text_shared_mouse_labels_and_ui_glyph_cache")


def test_v23e_095_cross_entity_npc_dialogue() raises:
    var app = EngineApp(AppConfig(headless=True))
    app.add_plugin(GameplayPlugin())

    ref cat = app.resources.get_ptr_mut[GameplayCatalogResource]().value()[unsafe_offset=0]
    cat.items.register(ItemDef(101, "Ancient Key", max_stack=5, weight=Float32(0.2)))
    cat.items.register(ItemDef(202, "Guild Seal", max_stack=5, weight=Float32(0.1)))

    var q = QuestDef("q_key", "Key Delivery")
    q.add_objective("turn_in", "Deliver the Ancient Key", "keys_turned_in", 1)
    q.add_reward_effect(GameplayEffect.set_flag("q_key_reward"))
    cat.quests.append(q^)

    var g = DialogueGraph("elder_npc", entry_node_id=10)
    var n10 = DialogueNode(10, "Elder", "Do you bring the Ancient Key?")
    n10.add_enter_effect(GameplayEffect.set_flag("talked_to_elder"))
    var ch_give = DialogueChoice("Hand over Ancient Key", next_node_id=20)
    ch_give.add_condition(GameplayCondition.has_item(101, 1))
    ch_give.add_effect(GameplayEffect.take_item(101, 1))
    ch_give.add_effect(GameplayEffect.give_item(202, 1))
    ch_give.add_effect(GameplayEffect.set_flag("delivered_key"))
    ch_give.add_effect(GameplayEffect.add_counter("keys_turned_in", 1))
    n10.add_choice(ch_give^)
    _ = g.add_node(n10^)

    var n20 = DialogueNode(20, "Elder", "Take this Guild Seal with my gratitude.")
    n20.add_enter_effect(GameplayEffect.set_flag("elder_blessing"))
    _ = g.add_node(n20^)
    cat.dialogues.append(g^)

    # Separate Player entity holds QuestLogComponent + InventoryComponent (NO DialogueRunnerComponent).
    var player_e = app.world.spawn()
    var p_ql = QuestLogComponent()
    p_ql.set_quest_state("q_key", QUEST_ACTIVE)
    _ = app.world.insert[QuestLogComponent](player_e, p_ql^)
    var p_inv = InventoryComponent(8, 6, Float32(50.0))
    assert_true(p_inv.add_item(cat.items, 101, 1))
    _ = app.world.insert[InventoryComponent](player_e, p_inv^)

    # Separate NPC entity holds ONLY DialogueRunnerComponent targeting `player_e` via `interlocutor_entity`.
    var npc_e = app.world.spawn()
    var npc_dr = DialogueRunnerComponent("elder_npc", DIALOGUE_START_AT_ENTRY)
    npc_dr.set_interlocutor(player_e)
    assert_equal(npc_dr.interlocutor_entity, player_e.to_bits())
    _ = app.world.insert[DialogueRunnerComponent](npc_e, npc_dr^)

    # Frame 1: NPC runner starts at entry node 10 and applies on_enter_effect to Player's QuestLog!
    app.step_one_frame(Float32(1.0 / 60.0))
    ref npc_dr1 = app.world.get_ptr[DialogueRunnerComponent](npc_e).value()[unsafe_offset=0]
    assert_true(npc_dr1.runner.active)
    assert_equal(npc_dr1.runner.current_node_id, 10)
    ref p_ql1 = app.world.get_ptr[QuestLogComponent](player_e).value()[unsafe_offset=0]
    assert_true(p_ql1.has_flag("talked_to_elder"), "NPC dialogue start must mutate interlocutor QuestLog")

    # Frame 2: Queue choice 0 on NPC -> validates item 101 on Player's Inventory, swaps items & completes quest!
    app.world.get_ptr_mut[DialogueRunnerComponent](npc_e).value()[unsafe_offset=0].queue_choice(0)
    app.step_one_frame(Float32(1.0 / 60.0))

    ref npc_dr2 = app.world.get_ptr[DialogueRunnerComponent](npc_e).value()[unsafe_offset=0]
    assert_equal(npc_dr2.choices_executed, 1)
    assert_equal(npc_dr2.runner.current_node_id, 20)
    ref p_ql2 = app.world.get_ptr[QuestLogComponent](player_e).value()[unsafe_offset=0]
    assert_true(p_ql2.has_flag("delivered_key"))
    assert_true(p_ql2.has_flag("elder_blessing"))
    assert_true(p_ql2.has_flag("q_key_reward"))
    assert_equal(p_ql2.get_quest_state("q_key"), QUEST_COMPLETED)
    ref p_inv2 = app.world.get_ptr[InventoryComponent](player_e).value()[unsafe_offset=0]
    assert_equal(p_inv2.count_item(101), 0, "interlocutor Ancient Key must be consumed")
    assert_equal(p_inv2.count_item(202), 1, "interlocutor Guild Seal reward must be granted")

    # Verify DialogueRunnerComponent binary & JSON round-trip preserves interlocutor_entity & interlocutor_slot
    var ser_dr = DialogueRunnerComponent("elder_npc", 10, interlocutor_entity=player_e.to_bits(), interlocutor_slot=3)
    var bw = BlobWriter()
    ser_dr.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var dec_bin = DialogueRunnerComponent.read_bin(br, DialogueRunnerComponent.SCHEMA_VERSION)
    assert_equal(dec_bin.interlocutor_entity, player_e.to_bits())
    assert_equal(dec_bin.interlocutor_slot, 3)

    var js = ser_dr.write_json()
    var jbytes = List[UInt8](capacity=js.byte_length())
    for b in js.as_bytes():
        jbytes.append(b)
    var jdoc = parse_json(jbytes)
    var dec_json = DialogueRunnerComponent.read_json(jdoc, jdoc.root)
    assert_equal(dec_json.interlocutor_entity, player_e.to_bits())
    assert_equal(dec_json.interlocutor_slot, 3)

    app.shutdown()
    print("[PASS] test_v23e_095_cross_entity_npc_dialogue")


def test_v23e_096_sequencer_optics_curves_and_packet() raises:
    # 1. CameraOpticsPacket carries aperture_blades & blade_curvature directly from PhysicalCameraModel
    var test_lens = PhysicalCameraModel(
        focal_length_mm=Float32(50.0),
        fstop=Float32(2.0),
        shutter_s=Float32(1.0 / 120.0),
        iso=Float32(200.0),
        focus_distance_m=Float32(6.0),
        aperture_blades=9,
    )
    test_lens.blade_curvature = Float32(0.45)
    var pkt = CameraOpticsPacket.from_lens(test_lens, enabled=True, frame_dt_s=Float32(1.0 / 60.0))
    assert_true(pkt.use_physical_lens)
    assert_equal(pkt.aperture_blades, 9)
    assert_true(abs(pkt.blade_curvature - Float32(0.45)) < Float32(1e-4))

    # 2. Live `.flseq` v3 curve_tracks drive CameraBrain / PhysicalCameraModel / CameraOpticsPacket / RenderWorld
    var app = EngineApp(AppConfig(headless=True))
    app.insert_resource[RenderWorld](RenderWorld())
    app.add_plugin(SequencePlugin())
    app.add_plugin(CameraPlugin())

    var seq = SequenceAsset("optics_rack", fps=60, duration_sec=1.0)
    var cam_tr = SequenceTrack(1, SEQ_TRACK_CAMERA_CUT, "MainCut")
    cam_tr.add_keyframe_sorted(SequenceKeyframe(0.0, 0.0, 2.0, -6.0, 0.0, 1.0, 0.0, 50.0))
    cam_tr.add_keyframe_sorted(SequenceKeyframe(1.0, 0.0, 2.0, -6.0, 0.0, 1.0, 0.0, 50.0))
    seq.tracks.append(cam_tr^)

    def _make_linear_curve(tid: Int, name: String, ch: String, v0: Float32, v1: Float32) -> SequenceCurveTrack:
        var ct = SequenceCurveTrack(tid, name, ch, min(v0, v1), max(v0, v1))
        var dv = (v1 - v0) / Float32(3.0)
        ct.add_keyframe_sorted(SequenceCurveKeyframe(0.0, v0, -0.1, 0.0, 0.1, dv, 0))
        ct.add_keyframe_sorted(SequenceCurveKeyframe(1.0, v1, -0.1, -dv, 0.1, 0.0, 0))
        return ct^

    seq.curve_tracks.append(_make_linear_curve(10, "RackFocus", "focus_distance_m", Float32(2.0), Float32(10.0)))
    seq.curve_tracks.append(_make_linear_curve(11, "ZoomLens", "focal_length_mm", Float32(35.0), Float32(85.0)))
    seq.curve_tracks.append(_make_linear_curve(12, "IrisStop", "fstop", Float32(1.4), Float32(4.0)))
    seq.curve_tracks.append(_make_linear_curve(13, "Shutter", "shutter_s", Float32(0.004), Float32(0.020)))
    seq.curve_tracks.append(_make_linear_curve(14, "SensorISO", "iso", Float32(100.0), Float32(800.0)))
    seq.curve_tracks.append(_make_linear_curve(15, "ExpComp", "exposure_compensation", Float32(-1.0), Float32(1.5)))
    seq.curve_tracks.append(_make_linear_curve(16, "Blades", "aperture_blades", Float32(9.0), Float32(9.0)))
    seq.curve_tracks.append(_make_linear_curve(17, "Curv", "blade_curvature", Float32(0.45), Float32(0.45)))

    var seq_e = app.world.spawn()
    _ = app.world.insert[SequencePlayerComponent](seq_e, SequencePlayerComponent(seq^, playing=True, looping=False))

    # Step 10 frames x 0.05s = 0.5s (midpoint of 1.0s ramp)
    for _ in range(10):
        app.step_one_frame(Float32(0.05))
    ref sp_mid = app.world.get_ptr[SequencePlayerComponent](seq_e).value()[unsafe_offset=0]
    assert_equal(len(sp_mid.curve_channels), 8)
    assert_true(abs(sp_mid.get_curve_channel("focus_distance_m") - Float32(6.0)) < Float32(0.05))
    assert_true(abs(sp_mid.get_curve_channel("focal_length_mm") - Float32(60.0)) < Float32(0.05))

    ref br_mid = app.resources.get_ptr[CameraBrainResource]().value()[unsafe_offset=0]
    assert_true(br_mid.brain.has_physical_lens)
    assert_true(br_mid.optics.use_physical_lens)
    assert_true(abs(br_mid.optics.focus_distance_m - Float32(6.0)) < Float32(0.05))
    assert_true(abs(br_mid.optics.focal_length_mm - Float32(60.0)) < Float32(0.05))
    assert_true(abs(br_mid.optics.aperture_fstop - Float32(2.7)) < Float32(0.05))
    assert_true(abs(br_mid.optics.shutter_speed_s - Float32(0.012)) < Float32(1e-3))
    assert_true(abs(br_mid.optics.iso - Float32(450.0)) < Float32(1.0))
    assert_true(abs(br_mid.brain.lens.exposure_compensation_ev - Float32(0.25)) < Float32(0.05))
    assert_equal(br_mid.optics.aperture_blades, 9)
    assert_true(abs(br_mid.optics.blade_curvature - Float32(0.45)) < Float32(1e-3))

    ref rw_mid = app.resources.get_ptr[RenderWorld]().value()[unsafe_offset=0]
    assert_true(rw_mid.camera.optics.use_physical_lens)
    assert_equal(rw_mid.camera.optics.aperture_blades, 9)
    assert_true(abs(rw_mid.camera.optics.focus_distance_m - Float32(6.0)) < Float32(0.05))

    # Step another 10 frames x 0.05s = 1.0s (endpoint)
    for _ in range(10):
        app.step_one_frame(Float32(0.05))
    ref br_end = app.resources.get_ptr[CameraBrainResource]().value()[unsafe_offset=0]
    assert_true(abs(br_end.optics.focus_distance_m - Float32(10.0)) < Float32(0.05))
    assert_true(abs(br_end.optics.focal_length_mm - Float32(85.0)) < Float32(0.05))
    assert_true(abs(br_end.optics.aperture_fstop - Float32(4.0)) < Float32(0.05))
    assert_true(abs(br_end.optics.shutter_speed_s - Float32(0.020)) < Float32(1e-3))
    assert_true(abs(br_end.optics.iso - Float32(800.0)) < Float32(1.0))
    assert_true(abs(br_end.brain.lens.exposure_compensation_ev - Float32(1.5)) < Float32(0.05))

    app.shutdown()
    print("[PASS] test_v23e_096_sequencer_optics_curves_and_packet")


def test_v23e_035_099_screen_reader_bridge_and_focused_labels() raises:
    var ui = UiContext()
    var speech = SpeechQueue(prefer_atspi2=False)
    var bridge = ScreenReaderBridge()
    var subs = HudSubtitleQueue(max_visible=4)
    var cvars = CVarRegistry()
    var h_sr = cvars.register_bool("ui.screen_reader", False, 0, "screen reader toggle")

    var checked = False
    var volume = Float32(0.5)
    var qual_idx = 1
    var qual_items = List[String]()
    qual_items.append("Low")
    qual_items.append("High")
    var player_name = String("Ada")

    var imap = InputMap()
    _ = imap.register_action("jump")
    var ictx = InputContext("Play", 10)
    ictx.bind_key("jump", 32)  # Space
    imap.add_context(ictx^)
    imap.push_context("Play")

    def _run_widget_frame(
        mut ctx: UiContext,
        inp: InputState,
        map: InputMap,
        mut chk: Bool,
        mut vol: Float32,
        mut qidx: Int,
        qitems: List[String],
        mut pname: String,
    ):
        ctx.begin_frame(inp, 1280.0, 720.0, Float32(1.0 / 60.0), map)
        _ = ctx.button("btn_play", "[d]Play Mission[/d]")
        _ = ctx.checkbox("chk_vsync", "Enable VSync", chk)
        _ = ctx.slider_float("sld_vol", "Master Volume", vol, Float32(0.0), Float32(1.0))
        _ = ctx.combo_box("cmb_qual", "Graphics Quality", qidx, qitems)
        _ = ctx.text_input("Player Name", pname)
        ctx.end_frame()

    # 1. With ui.screen_reader == False, ScreenReaderBridge MUST stay completely silent!
    var inp0 = InputState()
    _run_widget_frame(ui, inp0, imap, checked, volume, qual_idx, qual_items, player_name)
    assert_equal(ui.focused_label, "[d]Play Mission[/d]")
    subs.push("Commander", "[c=FFDD55]Press[/c] [btn=jump] [s=120]now![/s]")
    assert_equal(bridge.sync_from_cvars(ui, subs, cvars, speech), 0)
    assert_equal(speech.pending_count(), 0)
    assert_equal(bridge.focus_utterances_emitted, 0)
    assert_equal(bridge.subtitle_utterances_emitted, 0)

    # 2. Enable ui.screen_reader == True -> announces focused widget (markup stripped!) AND new subtitle!
    _ = cvars.set_bool(h_sr, True)
    var emitted1 = bridge.sync_from_cvars(ui, subs, cvars, speech)
    assert_equal(emitted1, 2)
    assert_equal(speech.pending_count(), 2)
    assert_equal(speech.queue[0].text, "Play Mission")
    assert_equal(speech.queue[1].text, "Commander: Press Space now!")

    # Steady frame with unchanged focus & subtitles -> zero duplicate utterances
    assert_equal(bridge.sync_from_cvars(ui, subs, cvars, speech), 0)
    assert_equal(speech.pending_count(), 2)

    # 3. Tab across checkbox -> slider -> combo_box (dropdown) -> text_input:
    #    every widget populates focused_label and triggers a stripped narration utterance!
    var expected_labels = List[String]()
    expected_labels.append("Enable VSync")
    expected_labels.append("Master Volume")
    expected_labels.append("Graphics Quality")
    expected_labels.append("Player Name")

    for step in range(len(expected_labels)):
        var inp_tab = InputState()
        inp_tab.set_key(UI_KEY_TAB, True)
        _run_widget_frame(ui, inp_tab, imap, checked, volume, qual_idx, qual_items, player_name)
        assert_equal(ui.focused_label, expected_labels[step])
        var a11y_on = HudAccessibilityConfig.from_cvars(cvars)
        assert_true(a11y_on.screen_reader)
        var uid = bridge.sync_focus(ui, a11y_on, speech, interrupt=False)
        assert_true(uid > 0, "focus transition must emit speech utterance")
        assert_equal(speech.queue[len(speech.queue) - 1].text, expected_labels[step])

    # 4. Pushing a new subtitle narrates ONLY the new entry; disabling screen_reader silences further captions
    subs.push("Oracle", "[d]Portal open.[/d]")
    var a11y_on2 = HudAccessibilityConfig.from_cvars(cvars)
    assert_equal(bridge.sync_subtitles(ui, subs, a11y_on2, speech), 1)
    assert_equal(speech.queue[len(speech.queue) - 1].text, "Oracle: Portal open.")

    _ = cvars.set_bool(h_sr, False)
    subs.push("Oracle", "Silent line")
    assert_equal(bridge.sync_from_cvars(ui, subs, cvars, speech), 0)

    print("[PASS] test_v23e_035_099_screen_reader_bridge_and_focused_labels")


def main() raises:
    test_094_default_rekey_ed25519_and_zeroize()
    test_092_prediction_combat_net_and_stall_clamp()
    test_095_ecs_guard_arc_and_first_class_entry_node_id()
    test_099_rich_text_shared_mouse_labels_and_ui_glyph_cache()
    test_v23e_095_cross_entity_npc_dialogue()
    test_v23e_096_sequencer_optics_curves_and_packet()
    test_v23e_035_099_screen_reader_bridge_and_focused_labels()
    print("=== ALL V22-F + V23-E NET / GAMEPLAY / CAMERA / UI TESTS PASSED ===")
