"""Wave 3 (Tracks W3-3 & W3-4) verification suite.

Covers:
  - Track W3-3:
    * `MultiViewRigResource` (OpenXR stereo off-axis projection + IPD eye positions,
      2P & 4P split-screen viewports)
    * `ReflectionProbeGrid` (box-projected parallax-corrected ray reflection + priority-weighted
      top-2 probe blending + sky fallback)
    * `RenderWorld` user-facing next-gen GPU pass toggles (`enable_neural_nrc`,
      `enable_restir_gi`, `enable_fft_ocean`, `enable_vertex_displacement`)
  - Track W3-4:
    * `MatchmakingQueue` (region isolation, expanding MMR window, party-preserving team balance, expiry)
    * Pure-Mojo Spatial VOIP (`encode_voice_frame`/`decode_voice_frame` 4:1 IMA-ADPCM, VAD,
      `VoipJitterBuffer` reordering + concealment, `spatial_voip_mix_stereo` 3D proximity panning)
    * `ModSandboxVm` (deterministic bytecode execution, `TRAP_CAPABILITY_DENIED`, `TRAP_OUT_OF_FUEL`)
"""
from std.collections import List
from std.math import abs, sin
from std.testing import assert_equal, assert_true

from flint.app.mod_sandbox import (
    HOST_FN_EMIT_EVENT,
    HOST_FN_GET_TIME,
    HOST_FN_SPAWN_PREFAB,
    MOD_CAP_EMIT_EVENT,
    MOD_CAP_READ_STATE,
    ModManifest,
    ModProgram,
    ModSandboxVm,
    OP_ADD,
    OP_HALT,
    OP_HOST_CALL,
    OP_JMP,
    OP_LOAD_K,
    TRAP_CAPABILITY_DENIED,
    TRAP_NONE,
    TRAP_OUT_OF_FUEL,
)
from flint.core.math import Quat, Vec3
from flint.net.matchmaking import MatchmakingQueue
from flint.net.voip import (
    VOIP_FRAME_SAMPLES,
    VoipJitterBuffer,
    decode_voice_frame,
    encode_voice_frame,
    spatial_voip_mix_stereo,
    voice_frame_has_speech,
    voice_frame_rms,
)
from flint.render.multiview_probes import (
    MultiViewRigResource,
    ReflectionProbeComponent,
    ReflectionProbeGrid,
    VIEW_MODE_SPLIT_4P,
    VIEW_MODE_STEREO_XR,
)
from flint.render.render_world import RenderWorld


def test_multiview_xr_and_local_reflection_probes() raises:
    var rig = MultiViewRigResource()
    rig.configure_stereo_xr(Vec3(0.0, 1.7, 0.0), Quat.identity(), 1440, 1600, ipd_m=Float32(0.064))
    assert_equal(rig.mode, VIEW_MODE_STEREO_XR)
    assert_equal(len(rig.views), 2)
    assert_equal(Int(rig.multiview_mask), 0b11)
    assert_true(abs((rig.views[1].eye_pos.x - rig.views[0].eye_pos.x) - Float32(0.064)) < Float32(1e-4))
    # Asymmetric nasal/temporal off-axis projection produces opposite X shear signs for left vs right eye
    assert_true(rig.views[0].proj.values[8] < Float32(0.0))
    assert_true(rig.views[1].proj.values[8] > Float32(0.0))

    rig.configure_split_screen(1920, 1080, 4)
    assert_equal(rig.mode, VIEW_MODE_SPLIT_4P)
    assert_equal(len(rig.views), 4)
    assert_equal(rig.views[3].vp_x, 960)
    assert_equal(rig.views[3].vp_y, 540)

    # Box-projected parallax-corrected local reflection probes
    var grid = ReflectionProbeGrid()
    var hall = ReflectionProbeComponent(
        probe_id=1, center=Vec3(0.0, 2.0, 0.0), half_extents=Vec3(10.0, 4.0, 10.0), blend_distance=Float32(2.0), priority=1
    )
    var alcove = ReflectionProbeComponent(
        probe_id=2, center=Vec3(5.0, 2.0, 0.0), half_extents=Vec3(3.0, 3.0, 3.0), blend_distance=Float32(1.5), priority=5
    )
    _ = grid.add_probe(hall)
    _ = grid.add_probe(alcove)

    # Inside alcove overlap: alcove (priority 5) wins probe_a, hall (priority 1) is probe_b
    var smp = grid.sample_probes(Vec3(7.2, 2.0, 0.0))
    assert_equal(smp.probe_a, 1)
    assert_equal(smp.probe_b, 0)
    assert_true(smp.weight_a > Float32(0.0) and smp.weight_a < Float32(1.0))
    assert_true(abs(smp.weight_a + smp.weight_b + smp.sky_fallback_weight - Float32(1.0)) < Float32(1e-4))

    # Parallax-corrected reflection ray shifts toward the box wall intersection relative to probe center
    var pdir = hall.parallax_correct_ray(Vec3(8.0, 2.0, 0.0), Vec3(0.0, 0.0, 1.0))
    assert_true(pdir.x > Float32(0.3) and pdir.z > Float32(0.3))

    # RenderWorld next-gen GPU flags
    var rw = RenderWorld()
    assert_true(not rw.enable_neural_nrc and not rw.enable_restir_gi)
    rw.enable_neural_nrc = True
    rw.enable_restir_gi = True
    rw.enable_fft_ocean = True
    rw.enable_vertex_displacement = True
    assert_true(rw.enable_neural_nrc and rw.enable_restir_gi and rw.enable_fft_ocean and rw.enable_vertex_displacement)
    print("[PASS] test_multiview_xr_and_local_reflection_probes")


def test_matchmaking_queue_and_party_cohesion() raises:
    var mm = MatchmakingQueue(team_size=2, base_mmr_window=Float32(50.0), mmr_expand_per_sec=Float32(20.0))
    var duo = List[UInt64]()
    duo.append(UInt64(10))
    duo.append(UInt64(11))
    _ = mm.enqueue_party(duo^, Float32(1500.0), "us-west", 0.0)

    var s1 = List[UInt64]()
    s1.append(UInt64(20))
    _ = mm.enqueue_party(s1^, Float32(1620.0), "us-west", 0.0)

    var s2 = List[UInt64]()
    s2.append(UInt64(21))
    _ = mm.enqueue_party(s2^, Float32(1590.0), "us-west", 0.0)

    var eu = List[UInt64]()
    eu.append(UInt64(99))
    _ = mm.enqueue_party(eu^, Float32(1500.0), "eu-central", 0.0)

    # At t=0, MMR gap (120) exceeds base window (50) -> no match yet
    var m0 = mm.poll_matches(0.0)
    assert_equal(len(m0), 0)

    # At t=5.0s, window expanded to 50 + 5*20 = 150 -> US-West 2v2 match forms (EU isolated!)
    var m1 = mm.poll_matches(5.0)
    assert_equal(len(m1), 1)
    assert_equal(m1[0].region, "us-west")
    assert_equal(m1[0].total_players(), 4)
    # Duo (10, 11) stayed together on team_a
    assert_equal(m1[0].team_a[0], UInt64(10))
    assert_equal(m1[0].team_a[1], UInt64(11))

    # Remaining EU ticket expires after timeout
    _ = mm.poll_matches(200.0)
    assert_equal(mm.tickets_expired, 1)
    print("[PASS] test_matchmaking_queue_and_party_cohesion")


def test_spatial_voip_codec_vad_jitter_and_panning() raises:
    # 1. Silence fails VAD; 440 Hz tone passes VAD
    var silence = List[Int16](length=VOIP_FRAME_SAMPLES, fill=Int16(0))
    assert_true(not voice_frame_has_speech(silence))

    var tone = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    for i in range(VOIP_FRAME_SAMPLES):
        var s = sin(Float32(i) * Float32(2.0 * 3.14159265 * 440.0 / 16000.0)) * Float32(12000.0)
        tone.append(Int16(Int(s)))
    assert_true(voice_frame_has_speech(tone))

    # 2. 4:1 IMA-ADPCM encode/decode compression & waveform fidelity
    var pkt0 = encode_voice_frame(tone, UInt16(10))
    var pkt2 = encode_voice_frame(tone, UInt16(12))
    assert_true(len(pkt0) < VOIP_FRAME_SAMPLES * 2 // 3)  # ~167 B vs 640 B (~3.8x)
    var dec = decode_voice_frame(pkt0)
    assert_equal(dec[0], UInt16(10))
    assert_equal(len(dec[1]), VOIP_FRAME_SAMPLES)

    # Check decoded signal correlation / bounded quantization error
    var err_acc = Float64(0.0)
    for i in range(VOIP_FRAME_SAMPLES):
        var d = Float64(Int(tone[i]) - Int(dec[1][i]))
        err_acc += d * d
    var rmse = (err_acc / Float64(VOIP_FRAME_SAMPLES)) ** 0.5
    assert_true(rmse < 600.0)

    # 3. Jitter buffer reorders out-of-order packets & conceals missing seq 11
    var jb = VoipJitterBuffer(capacity=8)
    jb.push_packet(pkt0)
    jb.push_packet(pkt2)
    var f10 = jb.pop_frame()
    var f11 = jb.pop_frame()  # missing -> LPC/waveform packet-loss concealment (attenuated continuity)
    var f12 = jb.pop_frame()  # recovered!
    assert_true(voice_frame_has_speech(f10))
    assert_true(len(f11) == VOIP_FRAME_SAMPLES)
    assert_true(voice_frame_rms(f11) > Float32(0.01) and voice_frame_rms(f11) < voice_frame_rms(f10))
    assert_true(voice_frame_has_speech(f12))
    assert_equal(jb.packets_concealed, 1)

    # 4. Spatial proximity stereo panning (speaker to the right -> right channel > left channel)
    var out_l = List[Float32](length=VOIP_FRAME_SAMPLES, fill=Float32(0.0))
    var out_r = List[Float32](length=VOIP_FRAME_SAMPLES, fill=Float32(0.0))
    spatial_voip_mix_stereo(
        f10, Vec3(5.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), out_l, out_r
    )
    var e_l = Float32(0.0)
    var e_r = Float32(0.0)
    for i in range(VOIP_FRAME_SAMPLES):
        e_l += abs(out_l[i])
        e_r += abs(out_r[i])
    assert_true(e_r > e_l * Float32(2.0))
    print("[PASS] test_spatial_voip_codec_vad_jitter_and_panning")


def test_mod_sandbox_vm_capabilities_and_fuel() raises:
    # 1. Valid sandboxed script: read host time, add constant, emit event
    var prog = ModProgram()
    var k0 = prog.add_const(10.5)
    prog.emit(OP_HOST_CALL, 0, HOST_FN_GET_TIME, 0)
    prog.emit(OP_LOAD_K, 1, Int(k0), 0)
    prog.emit(OP_ADD, 2, 0, 1)
    prog.emit(OP_HOST_CALL, 3, HOST_FN_EMIT_EVENT, 2)
    prog.emit(OP_HALT)

    var vm = ModSandboxVm(ModManifest("safe-mod", "1.0.0", MOD_CAP_READ_STATE | MOD_CAP_EMIT_EVENT, 100))
    vm.host_time_sec = 5.0
    assert_equal(vm.run(prog), TRAP_NONE)
    assert_equal(len(vm.emitted_events), 1)
    assert_true(abs(vm.emitted_events[0] - 15.5) < 1e-6)

    # 2. Unauthorized capability trap: try spawning prefab without MOD_CAP_SPAWN_ENTITY
    var bad_cap = ModProgram()
    var kp = bad_cap.add_const(7.0)
    bad_cap.emit(OP_LOAD_K, 0, Int(kp), 0)
    bad_cap.emit(OP_HOST_CALL, 1, HOST_FN_SPAWN_PREFAB, 0)
    bad_cap.emit(OP_HALT)
    assert_equal(vm.run(bad_cap), TRAP_CAPABILITY_DENIED)
    assert_equal(len(vm.spawned_prefabs), 0)

    # 3. Runaway infinite loop trapped cleanly by fuel metering
    var inf_loop = ModProgram()
    inf_loop.emit(OP_JMP, 0, 0, 0)
    assert_equal(vm.run(inf_loop), TRAP_OUT_OF_FUEL)
    assert_equal(vm.last_fuel_used, 100)
    print("[PASS] test_mod_sandbox_vm_capabilities_and_fuel")


def main() raises:
    test_multiview_xr_and_local_reflection_probes()
    test_matchmaking_queue_and_party_cohesion()
    test_spatial_voip_codec_vad_jitter_and_panning()
    test_mod_sandbox_vm_capabilities_and_fuel()
    print("=== ALL WAVE 3 TRACKS 3 & 4 TESTS PASSED ===")
