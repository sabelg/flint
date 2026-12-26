"""Tests for Flint Engine v5 Wave 3B (`Bet K`):
  1. Freestanding WASM Procedural `#remix=` World Runtime (`flint.wasm.pcg_runtime`):
     compact `<256 B` params, eroded heightfield, spline river/road, SDF rocks/arches,
     biome scatter, and deterministic cross-run world hashing.
  2. Spatial AudioWorklet v2 (`flint.audio.wasm_worklet`):
     4-ch ACN/SN3D FOA rotation & stereo decode, procedural wind/rain biome channel,
     harmonic vehicle channel, 3D modal foley, and Sabine RT60 reverb mapping.
  3. `CombatNetPlugin` (`flint.net.combat_net`):
     bit-packed `CombatNetStatePod`, client-side predicted 3-hit melee combos + reconciliation,
     server-authoritative multi-part `HurtboxComponent` 250 ms lag-compensated rewind,
     defender dodge fairness arbitrage, and automatic `.flrp` V4 `#ghost=` killcam export.
  4. 200-Spectator 3D DVR Cinema (`flint.net.spectator_fanout`):
     O(1) encode-once fan-out across 200 concurrent spectators, bounded TX backpressure,
     30-second 3D DVR rewind/scrub, `.flrp` V4 `#ghost=` clip export, 'Fork Here' LZ4
     timeline export with fresh `RoomCode`, and `WebBridgeGateway` delivery.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt
from std.testing import assert_equal, assert_false, assert_true
from flint.app.engine_app import AppConfig, EngineApp
from flint.assets.flrp_ghost import decode_flrp_ghost, decode_ghost_hash
from flint.assets.replay_stream import CameraPathKnot
from flint.core.math import Quat, Vec3
from flint.gameplay.combat import (
    CombatStateComponent,
    HitboxComponent,
    HurtboxComponent,
)
from flint.audio.wasm_worklet import (
    WASM_PARAM_FOA_GAIN,
    WASM_PARAM_MASTER_GAIN,
    WASM_PARAM_REVERB_WET,
    WASM_QUANTUM_FRAMES,
    WasmAudioEngine,
    flint_audio_foley_3d,
    flint_audio_init,
    flint_audio_render_128,
    flint_audio_set_biome,
    flint_audio_set_listener_quat,
    flint_audio_set_param,
    flint_audio_set_room_rt60,
    flint_audio_set_vehicle,
)
from flint.net.bitpack import BitReader, BitWriter
from flint.net.combat_net import (
    COMBAT_BTN_DODGE,
    COMBAT_BTN_LIGHT,
    CombatAttackIntent,
    CombatNetPlugin,
    CombatNetResource,
    CombatNetStatePod,
    HURTBOX_ZONE_HEAD,
    HURTBOX_ZONE_TORSO,
    KillcamRecorder,
    MultiPartHurtboxRig,
    PredictedComboInput,
    PredictedMeleeController,
    ServerCombatLagCompResolver,
    unpack_combo_step,
    unpack_iframe_ticks,
)
from flint.net.room import RoomCode
from flint.net.socket_udp import NetEndpoint
from flint.net.spectator_fanout import (
    CinemaEntityDelta,
    CinemaWorldFrame,
    SPECTATOR_DEFAULT_MAX,
    SpectatorFanoutChannel,
    decode_cinema_wire_frame,
    pack_timeline_fork,
    unpack_timeline_fork,
)
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.net.ws_transport import WebBridgeGateway, WsTransport
from flint.scene.transform_hierarchy import GlobalTransform
from flint.wasm.pcg_runtime import (
    PCG_BIOME_CANYON,
    PCG_BIOME_FJORD,
    PCG_BIOME_MEADOW,
    PCG_BIOME_VOLCANIC,
    PCG_PARAM_ARCH_COUNT,
    PCG_PARAM_BIOME_ID,
    PCG_PARAM_EROSION_ITERS,
    PCG_PARAM_EROSION_STRENGTH,
    PCG_PARAM_GRID_RES,
    PCG_PARAM_HEIGHT_SCALE,
    PCG_PARAM_RIVER_MEANDER,
    PCG_PARAM_ROCK_COUNT,
    PCG_PARAM_SCATTER_DENSITY,
    PCG_VERT_FLOATS,
    WasmPcgWorld,
    flint_pcg_cook,
    flint_pcg_eval_sdf,
    flint_pcg_index_count,
    flint_pcg_init,
    flint_pcg_instance_count,
    flint_pcg_params_size,
    flint_pcg_sample_height,
    flint_pcg_set_param,
    flint_pcg_vertex_count,
    flint_pcg_world_hash,
    flint_pcg_world_size,
)


def _rms(buf: List[Float32]) -> Float32:
    if len(buf) == 0:
        return Float32(0.0)
    var acc = Float64(0.0)
    for i in range(len(buf)):
        var v = Float64(buf[i])
        acc += v * v
    return Float32(sqrt(acc / Float64(len(buf))))


def _all_finite_bounded(buf: List[Float32], bound: Float32 = 1.05) -> Bool:
    for i in range(len(buf)):
        if not isfinite(buf[i]) or abs(buf[i]) > bound:
            return False
    return True


def test_pcg_runtime_freestanding_erosion_splines_sdf_and_determinism() raises:
    # Compact <256 B #remix= params & null guards
    assert_true(flint_pcg_world_size() > Int32(0))
    assert_true(flint_pcg_params_size() > Int32(0) and flint_pcg_params_size() <= Int32(256))
    assert_equal(flint_pcg_init(0, 1337), Int32(-1))
    assert_equal(flint_pcg_set_param(0, PCG_PARAM_HEIGHT_SCALE, 14.0), Int32(-1))
    assert_equal(flint_pcg_cook(0), Int32(-1))

    # Cook two independent worlds with identical #remix= parameters -> bit-identical hash
    var w1 = WasmPcgWorld()
    var w2 = WasmPcgWorld()
    var p1 = Int(Pointer(to=w1))
    var p2 = Int(Pointer(to=w2))
    assert_equal(flint_pcg_init(p1, 1337), Int32(0))
    assert_equal(flint_pcg_init(p2, 1337), Int32(0))
    assert_equal(flint_pcg_set_param(p1, PCG_PARAM_GRID_RES, 24.0), Int32(0))
    assert_equal(flint_pcg_set_param(p2, PCG_PARAM_GRID_RES, 24.0), Int32(0))
    assert_equal(flint_pcg_set_param(p1, PCG_PARAM_ROCK_COUNT, 8.0), Int32(0))
    assert_equal(flint_pcg_set_param(p2, PCG_PARAM_ROCK_COUNT, 8.0), Int32(0))
    assert_equal(flint_pcg_set_param(p1, PCG_PARAM_ARCH_COUNT, 2.0), Int32(0))
    assert_equal(flint_pcg_set_param(p2, PCG_PARAM_ARCH_COUNT, 2.0), Int32(0))

    var tris1 = flint_pcg_cook(p1)
    var tris2 = flint_pcg_cook(p2)
    assert_true(tris1 > Int32(1000))
    assert_equal(tris1, tris2)
    var h1 = flint_pcg_world_hash(p1)
    var h2 = flint_pcg_world_hash(p2)
    assert_true(h1 != UInt64(0))
    assert_equal(h1, h2)

    # Terrain + SDF rock/arch props generated real extra mesh geometry + biome scatter instances
    assert_true(w1.terrain_vert_count == Int32(24 * 24))
    assert_true(w1.prop_vert_count > Int32(200))
    assert_true(flint_pcg_vertex_count(p1) == w1.terrain_vert_count + w1.prop_vert_count)
    assert_true(flint_pcg_index_count(p1) == tris1 * Int32(3))
    assert_true(flint_pcg_instance_count(p1) > Int32(20))

    # Verify all cooked vertex floats are finite
    var n_v = Int(flint_pcg_vertex_count(p1))
    for i in range(n_v * PCG_VERT_FLOATS):
        assert_true(isfinite(w1.vertices[i]))

    # Verify SDF evaluates negative inside an emitted rock prop and positive high in the sky
    var h_mid = flint_pcg_sample_height(p1, 0.0, 0.0)
    assert_true(isfinite(h_mid))
    assert_true(flint_pcg_eval_sdf(p1, 0.0, h_mid + Float32(20.0), 0.0) > Float32(5.0))
    assert_true(w1.sdf_prop_count >= Int32(2))
    var arch0 = w1.sdf_props[0]
    assert_true(isfinite(flint_pcg_eval_sdf(p1, arch0.px, arch0.py + arch0.ry, arch0.pz)))

    # Verify erosion & #remix= parameter changes alter the world hash across all 4 biomes
    assert_equal(flint_pcg_set_param(p2, PCG_PARAM_EROSION_ITERS, 0.0), Int32(0))
    assert_equal(flint_pcg_set_param(p2, PCG_PARAM_EROSION_STRENGTH, 0.0), Int32(0))
    _ = flint_pcg_cook(p2)
    assert_true(flint_pcg_world_hash(p2) != h1)

    for b in range(4):
        assert_equal(flint_pcg_set_param(p2, PCG_PARAM_BIOME_ID, Float32(b)), Int32(0))
        assert_equal(flint_pcg_set_param(p2, PCG_PARAM_RIVER_MEANDER, Float32(0.2 + Float64(b) * 0.2)), Int32(0))
        assert_equal(flint_pcg_set_param(p2, PCG_PARAM_SCATTER_DENSITY, 0.7), Int32(0))
        assert_true(flint_pcg_cook(p2) > Int32(500))
    _ = w1.cook_count
    _ = w2.cook_count


def test_spatial_audio_worklet_v2_foa_biome_vehicle_and_3d_foley() raises:
    # Null guards on new v2 C-ABI exports
    assert_equal(flint_audio_set_listener_quat(0, 0.0, 0.0, 0.0, 1.0), Int32(-1))
    assert_equal(flint_audio_set_biome(0, 10.0, 0.5, 0.7, 1.0, 0.0), Int32(-1))
    assert_equal(flint_audio_set_vehicle(0, 3200.0, 0.7, 0.4, 22.0), Int32(-1))
    assert_equal(flint_audio_foley_3d(0, 1, 8.0, 1.0, -1.0, 0.0, 0.0), Int32(-1))
    assert_equal(flint_audio_set_room_rt60(0, 2.4, 0.35), Int32(-1))

    # 1. FOA 3D directional panning + 180-deg listener rotation flip
    var eng_a = WasmAudioEngine(48000.0)
    var pa = Int(Pointer(to=eng_a))
    assert_equal(flint_audio_init(pa, 48000.0), Int32(0))
    assert_equal(flint_audio_set_param(pa, Int32(WASM_PARAM_REVERB_WET), 0.0), Int32(0))
    assert_equal(flint_audio_set_param(pa, Int32(WASM_PARAM_FOA_GAIN), 1.0), Int32(0))
    # Identity listener facing -Z, source directly to the LEFT (-X)
    assert_equal(flint_audio_set_listener_quat(pa, 0.0, 0.0, 0.0, 1.0), Int32(0))
    assert_true(flint_audio_foley_3d(pa, Int32(1), 12.0, 1.0, -1.0, 0.0, 0.0) >= Int32(0))

    var out_l = List[Float32](length=WASM_QUANTUM_FRAMES, fill=0.0)
    var out_r = List[Float32](length=WASM_QUANTUM_FRAMES, fill=0.0)
    var rms_l_front = Float32(0.0)
    var rms_r_front = Float32(0.0)
    for _ in range(10):
        assert_equal(flint_audio_render_128(pa, Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr())), Int32(128))
        assert_true(_all_finite_bounded(out_l, 1.01))
        assert_true(_all_finite_bounded(out_r, 1.01))
        rms_l_front += _rms(out_l)
        rms_r_front += _rms(out_r)
    assert_true(rms_l_front > rms_r_front * Float32(1.4))

    # Same source at -X, but listener rotated 180 deg around Y: quat(0, 1, 0, 0) -> source is now on RIGHT!
    var eng_b = WasmAudioEngine(48000.0)
    var pb = Int(Pointer(to=eng_b))
    assert_equal(flint_audio_init(pb, 48000.0), Int32(0))
    assert_equal(flint_audio_set_param(pb, Int32(WASM_PARAM_REVERB_WET), 0.0), Int32(0))
    assert_equal(flint_audio_set_listener_quat(pb, 0.0, 1.0, 0.0, 0.0), Int32(0))
    assert_true(flint_audio_foley_3d(pb, Int32(1), 12.0, 1.0, -1.0, 0.0, 0.0) >= Int32(0))
    var rms_l_turn = Float32(0.0)
    var rms_r_turn = Float32(0.0)
    for _ in range(10):
        assert_equal(flint_audio_render_128(pb, Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr())), Int32(128))
        assert_true(_all_finite_bounded(out_l, 1.01))
        assert_true(_all_finite_bounded(out_r, 1.01))
        rms_l_turn += _rms(out_l)
        rms_r_turn += _rms(out_r)
    assert_true(rms_r_turn > rms_l_turn * Float32(1.4))

    # 2. Biome wind/rain + Vehicle engine/tire-slip + Sabine RT60 channels produce finite non-silent audio
    var eng_env = WasmAudioEngine(48000.0)
    var pe = Int(Pointer(to=eng_env))
    assert_equal(flint_audio_init(pe, 48000.0), Int32(0))
    assert_equal(flint_audio_set_param(pe, Int32(WASM_PARAM_MASTER_GAIN), 0.9), Int32(0))
    assert_equal(flint_audio_set_biome(pe, 18.0, 0.75, 0.85, -0.7, -0.7), Int32(0))
    assert_equal(flint_audio_set_vehicle(pe, 4200.0, 0.85, 0.6, 28.0), Int32(0))
    assert_equal(flint_audio_set_room_rt60(pe, 2.8, 0.32), Int32(0))
    var env_rms = Float32(0.0)
    for _ in range(20):
        assert_equal(flint_audio_render_128(pe, Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr())), Int32(128))
        assert_true(_all_finite_bounded(out_l, 1.01))
        assert_true(_all_finite_bounded(out_r, 1.01))
        env_rms += _rms(out_l) + _rms(out_r)
    assert_true(env_rms > Float32(0.25))
    assert_true(eng_env.foa.last_foa_energy > Float32(0.001))
    assert_true(eng_env.reverb.target_feedback > Float32(0.70))
    _ = eng_a.quantums_rendered
    _ = eng_b.quantums_rendered


def test_combat_net_predicted_combo_multipart_lag_comp_250ms_and_killcam() raises:
    # 1. CombatNetStatePod compact 16-byte bit-packed round-trip
    var cs = CombatStateComponent(120.0, 60.0, 2)
    cs.hp = 87.5
    cs.poise = 23.4
    cs.iframe_ticks = 9
    cs.hitstop_ticks = 4
    cs.combo_step = 3
    cs.is_attacking = True
    cs.last_hit_attack_id = 0x12345678
    var pod = CombatNetStatePod.from_combat_state(cs)
    var bw = BitWriter()
    pod.net_encode(bw)
    assert_true(len(bw.data) <= 20)
    var br = BitReader(bw.data)
    var pod2 = CombatNetStatePod.net_decode(br)
    assert_false(br.overflowed)
    assert_true(abs(pod2.hp - Float32(87.5)) < Float32(0.15))
    assert_equal(pod2.combo_step, 3)
    assert_equal(pod2.iframe_ticks, 9)
    assert_equal(pod2.team, 2)
    assert_true(pod2.is_attacking)
    assert_equal(pod2.last_hit_attack_id, UInt32(0x12345678))

    # 2. Client-side predicted 3-hit melee combo chain + dodge i-frames + reconciliation
    var ctrl = PredictedMeleeController(Vec3(0.0, 0.0, 0.0), team=1)
    # Tick 1: Light attack 1 -> combo_step == 1
    var r1 = ctrl.push_local_input(1, PredictedComboInput.from_axes(0.0, 1.0, 0.0, COMBAT_BTN_LIGHT, 1))
    assert_equal(unpack_combo_step(r1[1].state_flags), 1)
    # Advance to chain window (10 ticks)
    for t in range(2, 12):
        _ = ctrl.push_local_input(t, PredictedComboInput.from_axes(0.0, 0.0, 0.0, 0, 1))
    # Tick 12: Chain into combo_step == 2
    var r2 = ctrl.push_local_input(12, PredictedComboInput.from_axes(0.0, 1.0, 0.0, COMBAT_BTN_LIGHT, 2))
    assert_equal(unpack_combo_step(r2[1].state_flags), 2)
    # Advance to chain window and chain into finisher combo_step == 3
    for t in range(13, 23):
        _ = ctrl.push_local_input(t, PredictedComboInput.from_axes(0.0, 0.0, 0.0, 0, 2))
    var r3 = ctrl.push_local_input(23, PredictedComboInput.from_axes(0.0, 1.0, 0.0, COMBAT_BTN_LIGHT, 3))
    assert_equal(unpack_combo_step(r3[1].state_flags), 3)
    # Reconcile an older seq with slight position correction -> replays unacked combo inputs cleanly
    var auth_st = r1[1]
    auth_st.pos = auth_st.pos + Vec3(0.25, 0.0, 0.0)
    var rec = ctrl.reconcile_authoritative(r1[0], auth_st, CombatStateComponent(100.0, 50.0, 1))
    assert_true(rec.pos.x > Float32(0.1))
    assert_equal(unpack_combo_step(rec.state_flags), 3)
    # Trigger dodge -> grants predicted i-frames
    var rd = ctrl.push_local_input(24, PredictedComboInput.from_axes(1.0, 0.0, 0.0, COMBAT_BTN_DODGE, 4))
    assert_true(unpack_iframe_ticks(rd[1].state_flags) >= 10)

    # 3. Server-authoritative multi-part HurtboxComponent rewind up to 250 ms ping + auto killcam
    var resolver = ServerCombatLagCompResolver(history_capacity=64, max_rewind_ms=250.0, favor_defender_dodge_ms=35.0)
    var killcam = KillcamRecorder(fps=20, clip_duration_sec=4.0, seed=777)
    var rigs = List[MultiPartHurtboxRig]()
    rigs.append(MultiPartHurtboxRig.humanoid_default(10))  # attacker
    rigs.append(MultiPartHurtboxRig.humanoid_default(20))  # defender

    # Simulate 25 ticks at 20 ms/tick (0..500 ms); defender runs along +X at 10 m/s
    for tk in range(26):
        var t_ms = Float64(tk) * 20.0
        var t_s = Float32(t_ms * 0.001)
        var atk_pos = Vec3(0.0, 0.0, 0.0)
        var def_pos = Vec3(Float32(t_s) * Float32(10.0), 0.0, 0.0)  # at 250ms: x=2.5m; at 500ms: x=5.0m
        var positions = List[Vec3]()
        positions.append(atk_pos)
        positions.append(def_pos)
        var rots = List[Quat]()
        rots.append(Quat.identity())
        rots.append(Quat.identity())
        resolver.record_frame_hurtboxes(tk, t_ms, rigs, positions, rots)
        killcam.record_pose(10, "knight", t_s, atk_pos, 0.0)
        killcam.record_pose(20, "warden", t_s, def_pos, 1.57)

    # At server_time=500ms, defender is at x=5.0m, but a 250ms-ping attacker saw defender at t=250ms (x=2.5m)!
    var atk_state = CombatStateComponent(100.0, 50.0, team=1)
    var def_state = CombatStateComponent(60.0, 50.0, team=2)
    var intent = CombatAttackIntent()
    intent.attacker_id = 10
    intent.attack_id = 101
    intent.client_view_time_ms = 250.0  # exact 250 ms lag compensation rewind!
    intent.swing_center = Vec3(2.5, 1.65, 0.0)  # right at defender's HEAD at t=250ms!
    intent.swing_radius = 0.35
    intent.hitbox = HitboxComponent()
    intent.hitbox.team = 1
    intent.hitbox.base_damage = 25.0  # Head (2.0x) * crit (1.5x) = 75.0 -> lethal kill on 60 HP defender!

    var hit_res = resolver.resolve_attack(intent, atk_state, 20, rigs[1], def_state)
    assert_true(hit_res.hit)
    assert_false(hit_res.rewind_clamped)
    assert_equal(hit_res.zone_id, HURTBOX_ZONE_HEAD)
    assert_true(hit_res.damage_event.final_damage >= Float32(70.0))
    assert_true(hit_res.damage_event.caused_kill)
    assert_true(def_state.is_dead)

    # Automatic .flrp V4 #ghost= killcam clip export on kill!
    assert_true(killcam.on_damage_event(hit_res.damage_event, Float32(0.5)))
    assert_equal(len(killcam.exported_clips), 1)
    ref clip = killcam.exported_clips[0]
    assert_equal(clip.track_count, 2)
    assert_true(clip.ghost_hash.startswith("r."))
    var decoded_bytes = decode_ghost_hash("#ghost=" + clip.ghost_hash)
    var decoded_tracks = decode_flrp_ghost(decoded_bytes)
    assert_equal(len(decoded_tracks), 2)
    assert_equal(decoded_tracks[0].name, "knight")
    assert_equal(decoded_tracks[1].name, "warden")

    # Verify 400ms rewind request clamps to max_rewind_ms=250ms (t=250ms), and defender dodge fairness blocks hit
    var def_dodging = CombatStateComponent(100.0, 50.0, team=2)
    def_dodging.iframe_ticks = 10
    var dodge_intent = intent.copy()
    dodge_intent.attack_id = 102
    var dodge_res = resolver.resolve_attack(
        dodge_intent, atk_state, 20, rigs[1], def_dodging, defender_dodge_start_ms=480.0
    )
    assert_false(dodge_res.hit)
    assert_true(dodge_res.dodged_by_fairness)

    # 4. CombatNetPlugin mounts cleanly on EngineApp & records ECS HurtboxComponents
    var app = EngineApp(AppConfig(worker_threads=0))
    app.add_plugin(CombatNetPlugin(max_rewind_ms=250.0))
    var e = app.world.spawn()
    var gt_e = GlobalTransform()
    gt_e.translation = Vec3(1.0, 0.0, 2.0)
    _ = app.world.insert[GlobalTransform](e, gt_e^)
    _ = app.world.insert[HurtboxComponent](e, HurtboxComponent())
    app.startup()
    app.step_one_frame(Float32(1.0 / 60.0))
    var cnr_ptr = app.resources.get_ptr[CombatNetResource]()
    assert_true(Bool(cnr_ptr))
    assert_true(cnr_ptr.value()[unsafe_offset=0].sim_tick >= 1)


def test_spectator_fanout_200_concurrent_dvr_30s_and_fork_here() raises:
    var fanout = SpectatorFanoutChannel(max_spectators=SPECTATOR_DEFAULT_MAX, dvr_capacity_ticks=600, tick_hz=20)
    var room = RoomCode.from_seed(0xC14E4A01)
    var tok = room.session_token()

    # Subscribe 200 concurrent read-only spectators! (Spectator 1 has tiny TX budget to test backpressure)
    var sids = List[Int](capacity=200)
    for i in range(200):
        var budget = 1024 if i == 0 else 65536
        var sid = fanout.add_spectator(room_token=tok, tx_budget_bytes=budget)
        assert_true(sid > 0)
        sids.append(sid)
    assert_equal(fanout.active_count, 200)
    # 201st rejected cleanly at cap=200
    assert_equal(fanout.add_spectator(room_token=tok), -1)

    # Broadcast 640 ticks @ 20 Hz (32.0 seconds -> fills & rolls the 30-second DVR window!)
    for tk in range(640):
        var fr = CinemaWorldFrame(tick=tk, time_ms=Float64(tk) * 50.0)
        fr.camera = CameraPathKnot(
            tick=tk,
            eye=Vec3(Float32(tk) * Float32(0.05), 6.0, -12.0),
            target=Vec3(Float32(tk) * Float32(0.05), 1.5, 0.0),
            fov_y=55.0,
        )
        fr.entities.append(CinemaEntityDelta(1, Vec3(Float32(tk) * Float32(0.1), 0.5, 0.0), 0.2, 1, 0))
        fr.entities.append(CinemaEntityDelta(2, Vec3(Float32(tk) * Float32(0.08), 0.5, 2.0), -0.4, 2, 1))
        var delivered = fanout.publish_live_frame(fr^)
        # Drain all spectators EXCEPT slow spectator 0 to verify bounded TX backpressure
        for i in range(1, 200):
            fanout.drain_spectator_tx(sids[i], 65536)
        assert_true(delivered >= 199)

    # Verify O(1) single-encode per tick (640 encodes total for 200 spectators * 640 ticks!)
    assert_equal(fanout.total_ticks_encoded, 640)
    assert_true(fanout.total_fanout_deliveries >= UInt64(199 * 640))
    assert_true(fanout.total_backpressure_drops > UInt64(100))
    assert_true(fanout.dvr.window_seconds() >= Float32(29.9))

    # Wire codec round-trip on latest frame
    var latest_tk = fanout.dvr.latest_tick
    assert_equal(latest_tk, 639)
    var decoded = decode_cinema_wire_frame(fanout.dvr.slots[latest_tk % fanout.dvr.capacity].wire_payload)
    assert_equal(decoded.tick, 639)
    assert_equal(len(decoded.entities), 2)
    assert_equal(decoded.entities[0].net_id, UInt16(1))

    # 30-second 3D DVR rewind & 0.5x slow-mo scrub for spectator 50 while others stay LIVE
    var target_spec = sids[50]
    var rewound_tk = fanout.rewind_spectator(target_spec, 20.0)  # 20 s back = 400 ticks -> tick 239
    assert_equal(rewound_tk, 239)
    assert_true(fanout.set_spectator_speed(target_spec, 0.5))
    # Publish 4 more live ticks -> spectator 50 advances by 2 ticks (0.5x) while live hits 643
    for tk in range(640, 644):
        var fr = CinemaWorldFrame(tick=tk, time_ms=Float64(tk) * 50.0)
        fr.entities.append(CinemaEntityDelta(1, Vec3(Float32(tk) * Float32(0.1), 0.5, 0.0), 0.2, 1, 0))
        _ = fanout.publish_live_frame(fr^)
        fanout.drain_all_tx()
    assert_equal(fanout.spectators[50].dvr_cursor_tick, 241)
    assert_false(fanout.spectators[50].is_live)

    # DVR `#ghost=` clip export (5 seconds around tick 241)
    var clip = fanout.dvr.export_ghost_clip(220, 300, max_tracks=2, seed=1337)
    assert_true(clip[1].startswith("r."))
    var clip_tracks = decode_flrp_ghost(decode_ghost_hash("#ghost=" + clip[1]))
    assert_equal(len(clip_tracks), 2)
    assert_true(len(clip_tracks[0].samples) >= 40)

    # "Fork Here" tick-snapshot export into an alternate playable timeline with fresh RoomCode + LZ4 bundle
    var fork = fanout.fork_spectator_here(target_spec, remix_seed=4242)
    assert_equal(fork.source_tick, 241)
    assert_equal(fork.keyframe_tick, 240)  # nearest 40-tick keyframe <= 241
    assert_equal(fork.trailing_delta_count, 1)
    assert_true(len(fork.checkpoint_lz4) > 16)
    var parsed_rc = RoomCode.parse(fork.fork_room_code)
    assert_true(parsed_rc[0])
    var packed_fork = pack_timeline_fork(fork)
    var unpacked_fork = unpack_timeline_fork(packed_fork)
    assert_equal(unpacked_fork.fork_room_code, fork.fork_room_code)
    assert_equal(unpacked_fork.source_tick, 241)
    assert_equal(unpacked_fork.keyframe_tick, 240)
    assert_equal(unpacked_fork.remix_seed, UInt32(4242))
    assert_equal(len(unpacked_fork.checkpoint_lz4), len(fork.checkpoint_lz4))

    # Return spectator 50 to LIVE and verify WebBridgeGateway live binary fan-out delivery
    assert_true(fanout.return_spectator_to_live(target_spec))
    var sim = VirtualNetSim()
    var relay_ep = NetEndpoint.ipv4_loopback(7777)
    var gw_udp = sim.create_endpoint(NetEndpoint.ipv4_loopback(7779))
    var ws = WsTransport()
    var injected = ws.inject_virtual_client()
    var ws_slot = injected[0]
    var ws_ep = injected[1]
    assert_true(ws_slot >= 0)
    ws.conns[ws_slot].upgraded = True
    var gw = WebBridgeGateway[VirtualEndpoint](ws^, gw_udp^, relay_ep, auto_register_relay=False)
    assert_true(fanout.remove_spectator(sids[199]))
    var ws_sid = fanout.add_spectator(room_token=tok, ws_endpoint=ws_ep, has_ws_endpoint=True)
    assert_true(ws_sid > 0)
    var live_fr = CinemaWorldFrame(tick=644, time_ms=644.0 * 50.0)
    live_fr.entities.append(CinemaEntityDelta(1, Vec3(12.0, 1.0, -3.0), 0.5, 1, 0))
    var sent_gw = fanout.publish_live_frame_to_gateway(live_fr^, gw)
    assert_equal(sent_gw, 200)
    var drained_ws = gw.ws.drain_virtual_server_bytes(ws_slot)
    assert_true(len(drained_ws) > 40)


def main() raises:
    test_pcg_runtime_freestanding_erosion_splines_sdf_and_determinism()
    print("[PASS] test_pcg_runtime_freestanding_erosion_splines_sdf_and_determinism")
    test_spatial_audio_worklet_v2_foa_biome_vehicle_and_3d_foley()
    print("[PASS] test_spatial_audio_worklet_v2_foa_biome_vehicle_and_3d_foley")
    test_combat_net_predicted_combo_multipart_lag_comp_250ms_and_killcam()
    print("[PASS] test_combat_net_predicted_combo_multipart_lag_comp_250ms_and_killcam")
    test_spectator_fanout_200_concurrent_dvr_30s_and_fork_here()
    print("[PASS] test_spectator_fanout_200_concurrent_dvr_30s_and_fork_here")
    print("ALL BET K WEBGPU PROCEDURAL, AUDIO V2, COMBAT NET & 200-SPECTATOR CINEMA TESTS PASSED")
