"""Flint Engine v5 Bet W1 Wiring Verification Suite (`tests/test_flint_v5_bet_w1_wiring.mojo`).

Verifies:
  1. Unified `.flrp` V1/V4 binary & JSON-envelope ghost codec (`flint.assets.flrp_ghost`):
     - V1 quantized & float roundtrip matching browser/Python 16-byte header + 10 B/20 B samples
     - V4 multi-track named ghost binary roundtrip
     - V4 JSON-envelope roundtrip (`{"format":"flrp","version":4,...}`)
     - `#ghost=` URL hash roundtrip (`r.` and `z.` inflate) + 16 KB cap enforcement
     - Shortest-arc yaw wraparound across `±pi` (`wrap_angle_pi` / `sample_at`)
     - Player-vs-ghost split timing (`delta_sec = ghost_elapsed - player_elapsed`, ahead >= 0, behind < 0)
  2. `FlintReplayStream` V4 (`flint.assets.replay_stream`):
     - Full ticks + keyframes + Catmull-Rom camera knots + multi-track `GhostTrack` LZ4 roundtrip
     - `export_ghost_hash` (V1 single-track & V4 multi-track) and `import_ghost_hash`
  3. `RollbackSession[PhysicsRollbackInput]` -> `.flrp` V4 replay & ghost bridge (`flint.net.rollback`):
     - 2-peer `VirtualNetSim` deterministic match recording ticks, keyframes, and per-peer ghost tracks
     - `export_replay_bytes()` -> `FlintReplayStream.unpack_bytes()` bit-exact hash preservation
     - `export_ghost_hash()` -> `decode_ghost_hash()` -> `decode_flrp_ghost()`
  4. `SurfaceShader` -> GLSL ES 3.00 v2 ABI contract (`flint.render.surface_shader`):
     - `compile_glsl_es300(include_version_header=False)` emits `FlintSurfaceIn`, `FlintSurfaceOut`,
       `u_flint_params[4]`, `emissive`, `opacity`, and `flint_eval_surface` matching `tools/sketch_web.html`.
"""
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.flrp_ghost import (
    FLRP_GHOST_VERSION_V1,
    FLRP_GHOST_VERSION_V4,
    GhostPoseSample,
    GhostTrack,
    MAX_GHOST_URL_BYTES,
    b64url_decode,
    b64url_encode,
    decode_flrp_ghost,
    decode_flrp_json_envelope,
    decode_ghost_hash,
    encode_flrp_ghost_v1,
    encode_flrp_ghost_v4,
    encode_flrp_json_envelope,
    encode_ghost_hash,
    wrap_angle_pi,
)
from flint.assets.replay_stream import FlintReplayStream, REPLAY_STREAM_VERSION
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.net.rollback import (
    PhysicsRollbackAdapter,
    PhysicsRollbackInput,
    RollbackSession,
)
from flint.net.socket_udp import NetEndpoint
from flint.net.virtual_sim import VirtualNetSim
from flint.render.shader_dsl import ShaderDsl, ShaderParamBlock, clamp_f
from flint.render.surface_shader import (
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)


def _approx(a: Float32, b: Float32, tol: Float32) -> Bool:
    return abs(a - b) <= tol


def _test_flrp_v1_v4_and_json_roundtrip() raises:
    var t0 = GhostTrack("player_0", fps=10, seed=UInt32(42))
    t0.record(0.0, Vec3(0.0, 1.0, 0.0), 0.0)
    t0.record(0.5, Vec3(2.5, 1.25, -1.0), 0.75)
    t0.record(1.0, Vec3(5.0, 1.5, -2.0), 1.5)

    var t1 = GhostTrack("rival_1", fps=10, seed=UInt32(42))
    t1.record(0.0, Vec3(0.0, 1.0, 1.0), 0.1)
    t1.record(1.0, Vec3(4.0, 1.0, 1.0), -0.2)

    # 1. V1 quantized & float binary roundtrip
    var v1_q = encode_flrp_ghost_v1(t0, quantized=True)
    assert_equal(len(v1_q), 16 + 3 * 10)
    assert_equal(Int(v1_q[0]), 0x46)  # 'F'
    assert_equal(Int(v1_q[4]), Int(FLRP_GHOST_VERSION_V1))
    var dec_v1 = decode_flrp_ghost(v1_q)
    assert_equal(len(dec_v1), 1)
    assert_equal(dec_v1[0].fps, 10)
    assert_equal(Int(dec_v1[0].seed), 42)
    assert_equal(len(dec_v1[0].samples), 3)
    assert_true(_approx(dec_v1[0].samples[1].x, 2.5, 0.01))
    assert_true(_approx(dec_v1[0].samples[2].yaw, 1.5, 0.01))

    var v1_f = encode_flrp_ghost_v1(t0, quantized=False)
    assert_equal(len(v1_f), 16 + 3 * 20)
    var dec_v1_f = decode_flrp_ghost(v1_f)
    assert_true(_approx(dec_v1_f[0].samples[1].z, -1.0, 0.0001))

    # 2. V4 multi-track binary roundtrip
    var tracks = List[GhostTrack]()
    tracks.append(t0.copy())
    tracks.append(t1.copy())
    var v4_bin = encode_flrp_ghost_v4(tracks, quantized=True)
    assert_equal(Int(v4_bin[4]), Int(FLRP_GHOST_VERSION_V4))
    var dec_v4 = decode_flrp_ghost(v4_bin)
    assert_equal(len(dec_v4), 2)
    assert_equal(dec_v4[0].name, "player_0")
    assert_equal(dec_v4[1].name, "rival_1")
    assert_equal(len(dec_v4[0].samples), 3)
    assert_equal(len(dec_v4[1].samples), 2)
    assert_true(_approx(dec_v4[1].samples[1].x, 4.0, 0.01))

    # 3. V4 JSON-envelope roundtrip via both direct and auto-detecting `decode_flrp_ghost`
    var env_json = encode_flrp_json_envelope(tracks)
    assert_true('"version":4' in env_json)
    var env_bytes = List[UInt8](env_json.as_bytes())
    var dec_env = decode_flrp_json_envelope(env_bytes)
    assert_equal(len(dec_env), 2)
    assert_equal(dec_env[0].name, "player_0")
    assert_equal(dec_env[1].name, "rival_1")
    var dec_auto = decode_flrp_ghost(env_bytes)
    assert_equal(len(dec_auto), 2)
    assert_true(_approx(dec_auto[0].samples[2].x, 5.0, 0.001))

    # 4. `#ghost=` hash roundtrip + 16 KB cap enforcement
    var hash_tok = encode_ghost_hash(v4_bin)
    var hash_decoded = decode_ghost_hash("#remix=abc&ghost=" + hash_tok)
    assert_equal(len(hash_decoded), len(v4_bin))
    for i in range(len(v4_bin)):
        assert_equal(Int(hash_decoded[i]), Int(v4_bin[i]))

    var huge = List[UInt8](length=MAX_GHOST_URL_BYTES + 1, fill=UInt8(65))
    var cap_raised = False
    try:
        _ = encode_ghost_hash(huge)
    except:
        cap_raised = True
    assert_true(cap_raised)


def _test_shortest_arc_yaw_and_split_delta() raises:
    # Shortest-arc yaw wrap across +pi / -pi boundary
    var yaw_track = GhostTrack("wrap", fps=10, seed=0)
    yaw_track.record(0.0, Vec3(0.0, 0.0, 0.0), Float32(3.04))
    yaw_track.record(1.0, Vec3(10.0, 0.0, 0.0), Float32(-3.04))
    var mid = yaw_track.sample_at(0.5)
    # Midpoint across +/-pi should stay near pi (|yaw| > 2.8), never flip through 0!
    assert_true(abs(mid.yaw) > Float32(2.8))
    assert_true(abs(wrap_angle_pi(Float32(-3.04) - Float32(3.04))) < Float32(0.3))

    # Split delta sign: delta_sec = ghost_elapsed - player_elapsed
    # Ghost reaches x=5.0 at t=0.5s.
    # Player at x=5.0 at player_elapsed=0.35s is AHEAD by +0.15s (> 0).
    var split_ahead = yaw_track.sample_split(0.35, Vec3(5.0, 0.0, 0.0), 0.35)
    assert_true(_approx(split_ahead.ghost_elapsed, 0.5, 0.01))
    assert_true(_approx(split_ahead.delta_sec, 0.15, 0.01))
    assert_true(split_ahead.delta_sec > Float32(0.0))

    # Player at x=5.0 at player_elapsed=0.70s is BEHIND by -0.20s (< 0).
    var split_behind = yaw_track.sample_split(0.70, Vec3(5.0, 0.0, 0.0), 0.70)
    assert_true(_approx(split_behind.delta_sec, -0.20, 0.01))
    assert_true(split_behind.delta_sec < Float32(0.0))


def _test_replay_stream_v4_and_rollback_bridge() raises:
    assert_equal(REPLAY_STREAM_VERSION, 4)

    var sim = VirtualNetSim(seed=1337)
    var ep0 = sim.create_ipv4_peer(0, 9100)
    var ep1 = sim.create_ipv4_peer(1, 9101)
    var peers = List[NetEndpoint]()
    peers.append(ep0.local_endpoint())
    peers.append(ep1.local_endpoint())

    var pw0 = PhysicsRollbackAdapter.create_arena(num_peers=2)
    var pw1 = PhysicsRollbackAdapter.create_arena(num_peers=2)
    var s0 = RollbackSession[PhysicsRollbackInput](
        0, peers, input_delay_ticks=2, max_rollback_ticks=8, checksum_interval=4
    )
    var s1 = RollbackSession[PhysicsRollbackInput](
        1, peers, input_delay_ticks=2, max_rollback_ticks=8, checksum_interval=4
    )
    s0.enable_rift_pacing = False
    s1.enable_rift_pacing = False
    s0.bind_world(pw0)
    s1.bind_world(pw1)
    s0.begin_replay_recording("bet_w1_arena", pw0, keyframe_interval=8, ghost_fps=10, seed=UInt32(99))

    var in0 = PhysicsRollbackInput(2.0, 0.0, 0.5, 0.0, 0)
    var in1 = PhysicsRollbackInput(-1.5, 0.0, 1.0, 0.0, 0)
    for f in range(24):
        var now = sim.now_ms()
        _ = s0.step_frame(in0, pw0, ep0, now)
        _ = s1.step_frame(in1, pw1, ep1, now)
        if f % 4 == 0:
            var slot0 = pw0.world.find_slot_by_id(pw0.player_body_ids[0])
            var slot1 = pw0.world.find_slot_by_id(pw0.player_body_ids[1])
            s0.record_replay_ghost_pose(0, pw0.world.bodies[slot0].pos, Float32(f) * Float32(0.05))
            s0.record_replay_ghost_pose(1, pw0.world.bodies[slot1].pos, Float32(-f) * Float32(0.04))
        sim.advance_ms(1000.0 / 60.0)

    assert_false(s0.desync_detected)
    assert_false(s1.desync_detected)
    var final_h = s0.finish_replay_recording(pw0)
    assert_true(final_h != 0)
    assert_true(s0.replay_stream.tick_count() >= 10)
    assert_true(s0.replay_stream.keyframe_count() >= 1)
    assert_equal(s0.replay_stream.ghost_track_count(), 2)

    # Pack LZ4 .flrp V4 and unpack cleanly
    var packed = s0.export_replay_bytes()
    var unpacked = FlintReplayStream.unpack_bytes(packed)
    assert_equal(unpacked.app_name, "bet_w1_arena")
    assert_equal(unpacked.final_hash, final_h)
    assert_equal(unpacked.tick_count(), s0.replay_stream.tick_count())
    assert_equal(unpacked.keyframe_count(), s0.replay_stream.keyframe_count())
    assert_equal(unpacked.ghost_track_count(), 2)
    assert_equal(unpacked.ghost_tracks[0].name, "peer_0")
    assert_equal(unpacked.ghost_tracks[1].name, "peer_1")

    # Project shareable browser #ghost= hash (both V1 single-peer & V4 multi-peer)
    var h_v1 = s0.export_ghost_hash(peer_id=0)
    var dec_h_v1 = decode_flrp_ghost(decode_ghost_hash(h_v1))
    assert_equal(len(dec_h_v1), 1)
    assert_equal(len(dec_h_v1[0].samples), 6)

    var h_v4 = s0.export_ghost_hash(peer_id=-1)
    var dec_h_v4 = decode_flrp_ghost(decode_ghost_hash(h_v4))
    assert_equal(len(dec_h_v4), 2)
    assert_equal(dec_h_v4[0].name, "peer_0")
    assert_equal(dec_h_v4[1].name, "peer_1")

    # Import browser hash back into a fresh FlintReplayStream
    var imported_stream = FlintReplayStream()
    var added = imported_stream.import_ghost_hash("#ghost=" + h_v4)
    assert_equal(added, 2)
    assert_equal(imported_stream.ghost_track_count(), 2)


def _iridescent_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var glow = inp.param_f32(0)
    var ndv = clamp_f(inp.normal.dot(inp.view_dir), Float32(0.0), Float32(1.0))
    var fres = dsl.f32(1.0) - ndv
    var em = dsl.vec3_const(0.2, 0.8, 1.0) * (fres * glow)
    return SurfaceShaderOutputs(
        base_color=inp.color,
        roughness=dsl.f32(0.25),
        metallic=dsl.f32(0.4),
        emissive=em,
        opacity=dsl.f32(1.0),
    )


def _test_surface_shader_glsl_es300_abi() raises:
    var params = ShaderParamBlock()
    _ = params.param_float("glow", 0.35, 0.0, 2.0)
    var sh = SurfaceShader("bet_w1_iridescent", _iridescent_eval).with_params(params)
    var glsl = sh.compile_glsl_es300(include_version_header=False)
    assert_true("uniform vec4 u_flint_params[4];" in glsl)
    assert_true("struct FlintSurfaceIn {" in glsl)
    assert_true("struct FlintSurfaceOut {" in glsl)
    assert_true("vec3 emissive;" in glsl)
    assert_true("float opacity;" in glsl)
    assert_true("FlintSurfaceOut flint_eval_surface(FlintSurfaceIn inp)" in glsl)


def main() raises:
    _test_flrp_v1_v4_and_json_roundtrip()
    _test_shortest_arc_yaw_and_split_delta()
    _test_replay_stream_v4_and_rollback_bridge()
    _test_surface_shader_glsl_es300_abi()
    print("[PASS] test_flint_v5_bet_w1_wiring (4/4 groups passed)")
