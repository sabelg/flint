"""Tests for Pure-Mojo WASM AudioWorklet Kernel, Zero-WAV SIMD8 Physics Modal Foley,
Reactive Cycles <-> SoundBank Bridge, Beat-Sync Telemetry, and Live Sabine Room Probes."""
from std.collections import List
from std.math import abs, isfinite, sin, sqrt
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Vec3
from flint.audio.acoustics import RoomProbeResult
from flint.audio.design import (
    CONTAINER_SINGLE,
    CyclesSoundBankBridge,
    GameParameter,
    ParamCurve,
    RTPC_CYCLES_CPS,
    RTPC_CYCLES_CTRL,
    RTPC_STEM_GAIN,
    SoundBank,
    SoundEntry,
    SoundEvent,
    rtpc_target_from_name,
)
from flint.audio.foley import (
    AcousticMaterialId,
    FOLEY_MAT_CERAMIC,
    FOLEY_MAT_CLOTH,
    FOLEY_MAT_COUNT,
    FOLEY_MAT_FOLIAGE,
    FOLEY_MAT_GLASS,
    FOLEY_MAT_STEEL,
    FOLEY_MAT_STONE,
    FOLEY_MAT_WATER,
    FOLEY_MAT_WOOD,
    FoleySynthesizer,
    ModalFoleyBank,
    modal_material_preset,
)
from flint.audio.qoa import encode_qoa
from flint.audio.server import AudioServer, BUS_MUSIC, BUS_SFX
from flint.audio.wasm_worklet import (
    WASM_MAX_CUSTOM_FOLEY,
    WASM_PARAM_CPS,
    WASM_PARAM_CTRL_BASE,
    WASM_PARAM_CUTOFF_HZ,
    WASM_PARAM_MASTER_GAIN,
    WASM_PARAM_REVERB_FEEDBACK,
    WASM_PARAM_REVERB_WET,
    WASM_QUANTUM_FRAMES,
    WASM_TELEM_ACTIVE_VOICES,
    WASM_TELEM_BAR_INDEX,
    WASM_TELEM_BEAT_PULSE,
    WASM_TELEM_BPM_PHASE,
    WASM_TELEM_CYCLE_PHASE,
    WASM_TELEM_FLOATS,
    WASM_TELEM_HAT_ENV,
    WASM_TELEM_HIGH_BAND,
    WASM_TELEM_KICK_ENV,
    WASM_TELEM_LUFS_APPROX,
    WASM_TELEM_MID_BAND,
    WASM_TELEM_PEAK,
    WASM_TELEM_QOA_PLAYING,
    WASM_TELEM_QUANTUMS,
    WASM_TELEM_RMS,
    WASM_TELEM_SNARE_ENV,
    WASM_TELEM_SUB_BAND,
    WASM_VOICE_BD,
    WASM_VOICE_BELL,
    WASM_VOICE_HH,
    WASM_VOICE_MODAL,
    WASM_VOICE_SAW,
    WASM_VOICE_SN,
    WasmAudioEngine,
    WasmFoleyParams,
    flint_audio_engine_size,
    flint_audio_feed_qoa,
    flint_audio_get_telemetry,
    flint_audio_init,
    flint_audio_note_on,
    flint_audio_render_128,
    flint_audio_set_param,
)
from flint.cycles.pattern import Frac, extract_cycle_triggers, param_id
from flint.cycles.script import run_program
from flint.physics.events import (
    CachedContact,
    EVENT_HIT,
    EVENT_JOINT_BREAK,
    EVENT_WATER_ENTER,
    PhysicsEvent,
)


def _signal_rms(buf: List[Float32], start: Int = 0, end: Int = -1) -> Float32:
    var n = len(buf) if end < 0 else min(len(buf), end)
    var s = max(0, start)
    if n <= s:
        return Float32(0.0)
    var acc = Float64(0.0)
    for i in range(s, n):
        var v = Float64(buf[i])
        acc += v * v
    return Float32(sqrt(acc / Float64(n - s)))


def _signal_peak(buf: List[Float32]) -> Float32:
    var pk = Float32(0.0)
    for i in range(len(buf)):
        var a = abs(buf[i])
        if a > pk:
            pk = a
    return pk


def _zero_crossing_rate(buf: List[Float32], start: Int = 0, end: Int = -1) -> Float32:
    var n = len(buf) if end < 0 else min(len(buf), end)
    var s = max(0, start)
    if n - s <= 2:
        return Float32(0.0)
    var crossings = 0
    for i in range(s + 1, n):
        if (buf[i - 1] < Float32(0.0) and buf[i] >= Float32(0.0)) or (
            buf[i - 1] >= Float32(0.0) and buf[i] < Float32(0.0)
        ):
            crossings += 1
    return Float32(crossings) / Float32(n - s - 1)


def _all_finite_bounded(buf: List[Float32], bound: Float32 = 1.05) -> Bool:
    for i in range(len(buf)):
        if not isfinite(buf[i]) or abs(buf[i]) > bound:
            return False
    return True


def _make_sine_pcm16(frames: Int, freq_hz: Float32, sample_rate: Int = 48000, amp: Float32 = 0.65) -> List[Int16]:
    var pcm = List[Int16](capacity=frames * 2)
    var tau = Float32(6.283185307179586)
    for i in range(frames):
        var s = sin(tau * freq_hz * Float32(i) / Float32(sample_rate)) * amp
        var v = Int16(Int(s * Float32(32767.0)))
        pcm.append(v)
        pcm.append(v)
    return pcm^


def test_modal_foley_materials_and_mass_velocity_scaling() raises:
    # Verify all 8 AcousticMaterialId presets roundtrip & render finite non-silent audio
    var names: List[String] = ["wood", "steel", "stone", "glass", "ceramic", "foliage", "water", "cloth"]
    for i in range(FOLEY_MAT_COUNT):
        var mid = AcousticMaterialId.from_name(names[i])
        assert_equal(mid.id, i)
        assert_equal(mid.name(), names[i])
        var preset = modal_material_preset(i)
        assert_equal(preset.material_id, i)
        assert_true(preset.base_freq_hz > Float32(50.0))

        var bank = ModalFoleyBank(48000.0, seed=100 + UInt64(i))
        var slot = bank.trigger_impact(i, 6.0, 4.0, 1.0, 0.0)
        assert_true(slot >= 0)
        var out_l = List[Float32]()
        var out_r = List[Float32]()
        bank.render_block(out_l, out_r, 4096)
        assert_true(_all_finite_bounded(out_l, 1.01))
        assert_true(_all_finite_bounded(out_r, 1.01))
        assert_true(_signal_rms(out_l, 0, 1024) > Float32(0.005))

    # Steel rings much longer in tail (samples 8000..16000) than damped cloth
    var steel_bank = ModalFoleyBank(48000.0, seed=77)
    _ = steel_bank.trigger_impact(FOLEY_MAT_STEEL, 8.0, 5.0, 1.5, 0.0)
    var steel_l = List[Float32]()
    var steel_r = List[Float32]()
    steel_bank.render_block(steel_l, steel_r, 16000)

    var cloth_bank = ModalFoleyBank(48000.0, seed=77)
    _ = cloth_bank.trigger_impact(FOLEY_MAT_CLOTH, 8.0, 5.0, 1.5, 0.0)
    var cloth_l = List[Float32]()
    var cloth_r = List[Float32]()
    cloth_bank.render_block(cloth_l, cloth_r, 16000)

    var steel_tail = _signal_rms(steel_l, 8000, 16000)
    var cloth_tail = _signal_rms(cloth_l, 8000, 16000)
    assert_true(steel_tail > cloth_tail * Float32(5.0))

    # Mass scaling: lighter glass has higher zero-crossing rate (higher pitch) than heavy glass
    var light_bank = ModalFoleyBank(48000.0, seed=99)
    _ = light_bank.trigger_impact(FOLEY_MAT_GLASS, 5.0, 3.0, 0.2, 0.0)
    var light_l = List[Float32]()
    var light_r = List[Float32]()
    light_bank.render_block(light_l, light_r, 4096)

    var heavy_bank = ModalFoleyBank(48000.0, seed=99)
    _ = heavy_bank.trigger_impact(FOLEY_MAT_GLASS, 5.0, 3.0, 25.0, 0.0)
    var heavy_l = List[Float32]()
    var heavy_r = List[Float32]()
    heavy_bank.render_block(heavy_l, heavy_r, 4096)

    assert_true(_zero_crossing_rate(light_l, 128, 3072) > _zero_crossing_rate(heavy_l, 128, 3072))

    # Velocity/impulse scaling: strong impact louder than soft tap
    var soft_bank = ModalFoleyBank(48000.0, seed=123)
    _ = soft_bank.trigger_impact(FOLEY_MAT_WOOD, 0.4, 0.5, 1.0, 0.0)
    var soft_l = List[Float32]()
    var soft_r = List[Float32]()
    soft_bank.render_block(soft_l, soft_r, 2048)

    var hard_bank = ModalFoleyBank(48000.0, seed=123)
    _ = hard_bank.trigger_impact(FOLEY_MAT_WOOD, 14.0, 9.0, 1.0, 0.0)
    var hard_l = List[Float32]()
    var hard_r = List[Float32]()
    hard_bank.render_block(hard_l, hard_r, 2048)

    assert_true(_signal_peak(hard_l) > _signal_peak(soft_l) * Float32(2.0))


def test_modal_foley_scrape_roll_splash_and_stealing() raises:
    # 1. Scrape vs Roll vs Water Splash differentiation
    var scrape_bank = ModalFoleyBank(48000.0, seed=201)
    var c_scrape = CachedContact(1, 2, 0, 42, Vec3(0, 1, 0), Vec3(0, 0, 0), Float32(4.0))
    c_scrape.ticks = 3
    c_scrape.tangent = Vec3(2.5, 0.0, 0.0)
    assert_true(scrape_bank.process_cached_contact(c_scrape, FOLEY_MAT_STEEL, 4.5, 0.0, 2.0, 0.0) >= 1)
    var scrape_l = List[Float32]()
    var scrape_r = List[Float32]()
    scrape_bank.render_block(scrape_l, scrape_r, 4096)
    assert_true(_all_finite_bounded(scrape_l, 1.01))
    assert_true(_signal_rms(scrape_l, 512, 3584) > Float32(0.01))

    var roll_bank = ModalFoleyBank(48000.0, seed=201)
    var c_roll = CachedContact(1, 2, 0, 43, Vec3(0, 1, 0), Vec3(0, 0, 0), Float32(5.0))
    c_roll.ticks = 5
    assert_true(roll_bank.process_cached_contact(c_roll, FOLEY_MAT_STONE, 0.0, 10.0, 4.0, 0.0) >= 1)
    var roll_l = List[Float32]()
    var roll_r = List[Float32]()
    roll_bank.render_block(roll_l, roll_r, 4096)
    assert_true(_all_finite_bounded(roll_l, 1.01))
    assert_true(_signal_rms(roll_l, 512, 3584) > Float32(0.01))

    # Steel scrape has distinctly higher ZCR (bright high-frequency friction) than stone rolling rumble
    assert_true(_zero_crossing_rate(scrape_l, 512, 3584) > _zero_crossing_rate(roll_l, 512, 3584))

    # Water splash event
    var splash_bank = ModalFoleyBank(48000.0, seed=303)
    var ev_water = PhysicsEvent(EVENT_WATER_ENTER, 7, 1, Vec3(0, 0, 0), Vec3(0, 1, 0), 6.0, 12.0)
    assert_true(splash_bank.process_physics_event(ev_water, FOLEY_MAT_WATER, 2.0, 0.25) >= 0)
    var splash_l = List[Float32]()
    var splash_r = List[Float32]()
    splash_bank.render_block(splash_l, splash_r, 8192)
    assert_true(_all_finite_bounded(splash_l, 1.01))
    assert_true(_all_finite_bounded(splash_r, 1.01))
    assert_true(_signal_rms(splash_l, 0, 4096) > Float32(0.015))
    # Panning right (+0.25) gives right channel >= left channel RMS
    assert_true(_signal_rms(splash_r, 0, 4096) > _signal_rms(splash_l, 0, 4096))

    # 2. Energy-conserving voice stealing & determinism across 40 simultaneous hits
    var bank_a = ModalFoleyBank(48000.0, seed=999)
    var bank_b = ModalFoleyBank(48000.0, seed=999)
    for k in range(40):
        var mat = k % FOLEY_MAT_COUNT
        var imp = Float32(1.0) + Float32(k) * Float32(0.35)
        _ = bank_a.trigger_impact(mat, imp, Float32(3.0), Float32(1.2), Float32(-0.5 + Float32(k % 5) * 0.25))
        _ = bank_b.trigger_impact(mat, imp, Float32(3.0), Float32(1.2), Float32(-0.5 + Float32(k % 5) * 0.25))
    assert_true(bank_a.stolen_count > 0)
    var lr_a = List[Float32]()
    var lr_b = List[Float32]()
    bank_a.render_interleaved(lr_a, 1024)
    bank_b.render_interleaved(lr_b, 1024)
    assert_true(_all_finite_bounded(lr_a, 1.01))
    for i in range(len(lr_a)):
        assert_equal(lr_a[i], lr_b[i])

    # 3. FoleySynthesizer per-pair cooldown gating & joint break
    var synth = FoleySynthesizer(48000.0, seed=555)
    synth.set_body_profile(10, FOLEY_MAT_CERAMIC, 0.8)
    synth.set_body_profile(20, FOLEY_MAT_STONE, 5.0)
    var hit = PhysicsEvent(EVENT_HIT, 10, 20, Vec3(), Vec3(0, 1, 0), 4.0, 5.0)
    assert_true(synth.ingest_event(hit) >= 0)
    # Immediate duplicate within cooldown window is gated out
    assert_equal(synth.ingest_event(hit), -1)
    synth.tick_cooldowns(0.06)
    assert_true(synth.ingest_event(hit) >= 0)
    var jbreak = PhysicsEvent(EVENT_JOINT_BREAK, 10, 20, Vec3(), Vec3(0, 1, 0), 3.0, 4.0)
    assert_true(synth.ingest_event(jbreak) >= 0)
    var syn_lr = List[Float32]()
    synth.render_stereo(syn_lr, 512)
    assert_true(_all_finite_bounded(syn_lr, 1.01))
    assert_true(_signal_rms(syn_lr) > Float32(0.01))


def test_wasm_worklet_c_abi_qoa_and_cycles() raises:
    # Null pointer guards on C-ABI exports
    assert_true(flint_audio_engine_size() > Int32(0))
    assert_equal(flint_audio_init(0, 48000.0), Int32(-1))
    assert_equal(flint_audio_render_128(0, 0, 0), Int32(-1))
    assert_equal(flint_audio_note_on(0, Int32(WASM_VOICE_BD), 60.0, 1.0, 0.0, 0.2), Int32(-1))
    assert_equal(flint_audio_set_param(0, Int32(WASM_PARAM_MASTER_GAIN), 0.8), Int32(-1))
    assert_equal(flint_audio_feed_qoa(0, 0, Int32(0), 1.0, Int32(0)), Int32(-1))
    assert_equal(flint_audio_get_telemetry(0, 0, Int32(16)), Int32(-1))

    # Initialize WasmAudioEngine in-place via C-ABI
    var eng = WasmAudioEngine(48000.0)
    var eng_ptr = Int(Pointer(to=eng))
    # A reused engine must restore every recipe, with independent slot data.
    for slot in range(WASM_MAX_CUSTOM_FOLEY):
        eng.custom_foley[slot].active = True
        eng.custom_foley[slot].mode_ratios[7] = -1.0
        eng.custom_foley[slot].noise_bands[0] = 1.0
    assert_equal(flint_audio_init(eng_ptr, 48000.0), Int32(0))
    var defaults = WasmFoleyParams()
    for slot in range(WASM_MAX_CUSTOM_FOLEY):
        assert_true(not eng.custom_foley[slot].active)
        assert_equal(eng.custom_foley[slot].mode_ratios[7], defaults.mode_ratios[7])
        assert_equal(eng.custom_foley[slot].noise_bands[0], defaults.noise_bands[0])
    eng.custom_foley[0].mode_ratios[7] = -1.0
    assert_equal(eng.custom_foley[1].mode_ratios[7], defaults.mode_ratios[7])
    assert_equal(flint_audio_set_param(eng_ptr, Int32(WASM_PARAM_MASTER_GAIN), 0.9), Int32(0))
    assert_equal(flint_audio_set_param(eng_ptr, Int32(WASM_PARAM_REVERB_WET), 0.35), Int32(0))
    assert_equal(flint_audio_set_param(eng_ptr, Int32(WASM_PARAM_REVERB_FEEDBACK), 0.80), Int32(0))
    assert_equal(flint_audio_set_param(eng_ptr, Int32(WASM_PARAM_CUTOFF_HZ), 4500.0), Int32(0))
    assert_equal(flint_audio_set_param(eng_ptr, Int32(WASM_PARAM_CTRL_BASE), 0.25), Int32(0))

    # Trigger Cycles synth + modal notes via C-ABI and render 128-sample Web Audio quanta
    assert_true(flint_audio_note_on(eng_ptr, Int32(WASM_VOICE_BD), 48.0, 0.95, 0.0, 0.3) >= Int32(0))
    assert_true(flint_audio_note_on(eng_ptr, Int32(WASM_VOICE_MODAL), 520.0, 0.85, -0.3, 0.4) >= Int32(0))
    assert_true(flint_audio_note_on(eng_ptr, Int32(WASM_VOICE_SAW), 60.0, 0.75, 0.3, 0.35) >= Int32(0))

    var out_l = List[Float32](length=WASM_QUANTUM_FRAMES, fill=0.0)
    var out_r = List[Float32](length=WASM_QUANTUM_FRAMES, fill=0.0)
    var peak_synth = Float32(0.0)
    for _ in range(16):
        var rc = flint_audio_render_128(eng_ptr, Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr()))
        assert_equal(rc, Int32(WASM_QUANTUM_FRAMES))
        assert_true(_all_finite_bounded(out_l, 1.01))
        assert_true(_all_finite_bounded(out_r, 1.01))
        peak_synth = max(peak_synth, max(_signal_peak(out_l), _signal_peak(out_r)))
    assert_true(peak_synth > Float32(0.1))

    # Read 16-float telemetry via C-ABI
    var telem = List[Float32](length=WASM_TELEM_FLOATS, fill=0.0)
    var n_t = flint_audio_get_telemetry(eng_ptr, Int(telem.unsafe_ptr()), Int32(WASM_TELEM_FLOATS))
    _ = eng.quantums_rendered
    assert_equal(n_t, Int32(WASM_TELEM_FLOATS))
    assert_equal(Int(telem[WASM_TELEM_QUANTUMS]), 16)
    assert_true(telem[WASM_TELEM_RMS] > Float32(0.01))
    assert_true(telem[WASM_TELEM_KICK_ENV] > Float32(0.01))
    assert_true(telem[WASM_TELEM_SUB_BAND] > Float32(0.005))
    assert_true(telem[WASM_TELEM_LUFS_APPROX] > Float32(-60.0))

    # 5:1 QOA streaming decode inside WasmAudioEngine via C-ABI `flint_audio_feed_qoa`
    var qoa_eng = WasmAudioEngine(48000.0)
    var qoa_ptr = Int(Pointer(to=qoa_eng))
    assert_equal(flint_audio_init(qoa_ptr, 48000.0), Int32(0))
    assert_equal(flint_audio_set_param(qoa_ptr, Int32(WASM_PARAM_REVERB_WET), 0.0), Int32(0))
    var pcm = _make_sine_pcm16(2048, 440.0, 48000, 0.7)
    var qoa_bytes = encode_qoa(pcm, 2, 48000)
    assert_true(len(qoa_bytes) > 16 and len(qoa_bytes) < len(pcm) * 2)  # ~5:1 smaller than PCM16
    var qoa_rc = flint_audio_feed_qoa(
        qoa_ptr, Int(qoa_bytes.unsafe_ptr()), Int32(len(qoa_bytes)), 1.0, Int32(0)
    )
    _ = len(qoa_bytes)
    assert_equal(qoa_rc, Int32(0))
    var qoa_rms_max = Float32(0.0)
    var saw_qoa_playing = False
    for _ in range(16):
        assert_equal(flint_audio_render_128(qoa_ptr, Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr())), Int32(128))
        assert_true(_all_finite_bounded(out_l, 1.01))
        assert_true(_all_finite_bounded(out_r, 1.01))
        qoa_rms_max = max(qoa_rms_max, _signal_rms(out_l))
        _ = flint_audio_get_telemetry(qoa_ptr, Int(telem.unsafe_ptr()), Int32(WASM_TELEM_FLOATS))
        if telem[WASM_TELEM_QOA_PLAYING] > Float32(0.5):
            saw_qoa_playing = True
    _ = qoa_eng.quantums_rendered
    assert_true(saw_qoa_playing)
    assert_true(qoa_rms_max > Float32(0.2))

    # Real Cycles pattern -> WasmAudioEngine 128-sample pattern playback + beat/bar telemetry
    var pat_eng = WasmAudioEngine(48000.0)
    var pat_ptr = Int(Pointer(to=pat_eng))
    assert_equal(flint_audio_init(pat_ptr, 48000.0), Int32(0))
    assert_equal(flint_audio_set_param(pat_ptr, Int32(WASM_PARAM_CPS), 2.0), Int32(0))
    var prog = run_program('d1 $ s "bd sn hh*2 bell"')
    assert_equal(len(prog.errors), 0)
    var trigs = extract_cycle_triggers(prog.pat, prog.tracks[0].root, Frac.of(0), Frac.of(1))
    assert_true(len(trigs) >= 5)
    assert_equal(pat_eng.load_cycles_triggers(trigs, 1.0), len(trigs))

    var max_kick = Float32(0.0)
    var max_snare = Float32(0.0)
    var max_hat = Float32(0.0)
    var max_pulse = Float32(0.0)
    var max_sub = Float32(0.0)
    var max_mid = Float32(0.0)
    var max_high = Float32(0.0)
    # 2.0 CPS -> 0.5s/cycle -> 24000 samples = 188 quanta of 128 samples; render 220 quanta (> 1 bar)
    for _ in range(220):
        assert_equal(flint_audio_render_128(pat_ptr, Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr())), Int32(128))
        assert_true(_all_finite_bounded(out_l, 1.01))
        _ = flint_audio_get_telemetry(pat_ptr, Int(telem.unsafe_ptr()), Int32(WASM_TELEM_FLOATS))
        max_kick = max(max_kick, telem[WASM_TELEM_KICK_ENV])
        max_snare = max(max_snare, telem[WASM_TELEM_SNARE_ENV])
        max_hat = max(max_hat, telem[WASM_TELEM_HAT_ENV])
        max_pulse = max(max_pulse, telem[WASM_TELEM_BEAT_PULSE])
        max_sub = max(max_sub, telem[WASM_TELEM_SUB_BAND])
        max_mid = max(max_mid, telem[WASM_TELEM_MID_BAND])
        max_high = max(max_high, telem[WASM_TELEM_HIGH_BAND])
    _ = pat_eng.quantums_rendered
    _ = len(out_r)
    assert_true(max_kick > Float32(0.5))
    assert_true(max_snare > Float32(0.5))
    assert_true(max_hat > Float32(0.5))
    assert_true(max_pulse > Float32(0.9))
    assert_true(Int(telem[WASM_TELEM_BAR_INDEX]) >= 1)
    assert_true(telem[WASM_TELEM_BPM_PHASE] >= Float32(0.0) and telem[WASM_TELEM_BPM_PHASE] <= Float32(1.0))
    assert_true(telem[WASM_TELEM_CYCLE_PHASE] >= Float32(0.0) and telem[WASM_TELEM_CYCLE_PHASE] <= Float32(1.0))
    assert_true(max_sub > Float32(0.005))
    assert_true(max_mid > Float32(0.005))
    assert_true(max_high > Float32(0.005))


def test_reactive_cycles_telemetry_soundbank_bridge_and_sabine_room_probe() raises:
    # Verify new pattern control ids & RTPC names
    assert_true(param_id("ctrl") >= 0)
    assert_true(param_id("ctrlamt") >= 0)
    assert_equal(rtpc_target_from_name("cycles_ctrl"), RTPC_CYCLES_CTRL)
    assert_equal(rtpc_target_from_name("stem_gain"), RTPC_STEM_GAIN)
    assert_equal(rtpc_target_from_name("cycles_cps"), RTPC_CYCLES_CPS)

    var srv = AudioServer(48000, 256)
    var stem_id = srv.add_cycles_stem(
        'setcps 2.0\nd1 $ s "bd sn hh*2" # ctrl 0 # ctrlamt 0.6', BUS_MUSIC
    )
    assert_equal(stem_id, 0)

    # Render quanta and verify lock-free AudioReactiveTelemetry populates cleanly
    var out_lr = List[Float32](length=256 * 2, fill=0.0)
    var saw_kick = Float32(0.0)
    var saw_snare = Float32(0.0)
    var saw_hat = Float32(0.0)
    var saw_sub = Float32(0.0)
    var saw_mid = Float32(0.0)
    var saw_high = Float32(0.0)
    var saw_pulse = Float32(0.0)
    var last_bar = 0
    for q in range(110):
        if q == 20:
            # Live zero-reparse reactive modulation of Cycles control & stem params
            assert_true(srv.set_cycles_ctrl(stem_id, 0, 0.75))
            assert_true(srv.set_cycles_stem_params(stem_id, 0.95, 2.0, 1.25))
        srv.render_offline_quantum(out_lr, 256)
        assert_true(_all_finite_bounded(out_lr, 1.01))
        var t = srv.reactive_telemetry()
        assert_true(isfinite(t.bpm_phase) and t.bpm_phase >= Float32(0.0) and t.bpm_phase <= Float32(1.0))
        assert_true(isfinite(t.cycle_phase) and t.cycle_phase >= Float32(0.0) and t.cycle_phase <= Float32(1.0))
        assert_true(isfinite(t.rms_level) and isfinite(t.peak_level) and isfinite(t.momentary_lufs))
        saw_kick = max(saw_kick, t.kick_env)
        saw_snare = max(saw_snare, t.snare_env)
        saw_hat = max(saw_hat, t.hat_env)
        saw_sub = max(saw_sub, t.sub_band)
        saw_mid = max(saw_mid, t.mid_band)
        saw_high = max(saw_high, t.high_band)
        saw_pulse = max(saw_pulse, t.beat_pulse)
        last_bar = t.bar_index
    assert_true(saw_kick > Float32(0.5))
    assert_true(saw_snare > Float32(0.5))
    assert_true(saw_hat > Float32(0.5))
    assert_true(saw_sub > Float32(0.005))
    assert_true(saw_mid > Float32(0.005))
    assert_true(saw_high > Float32(0.005))
    assert_true(saw_pulse > Float32(0.8))
    assert_true(last_bar >= 1)

    # CyclesSoundBankBridge: maps Cycles pattern events -> SoundBank events + ModalFoleyBank + RTPCs
    var bank = SoundBank()
    var pcm = _make_sine_pcm16(2048, 330.0, 48000, 0.5)
    var aid = srv.register_pcm16_asset(pcm, 2, 48000)
    var ev = SoundEvent("drum_hit", CONTAINER_SINGLE)
    ev.bus_id = BUS_SFX
    ev.children.append(SoundEntry("click", aid))
    _ = bank.add_event(ev^)
    _ = bank.add_parameter(GameParameter("tension", 0.8, 0.0, 1.0, 0.0))

    var bridge = CyclesSoundBankBridge()
    bridge.bind_sound_event("bd", "drum_hit")
    bridge.bind_foley_trigger("wood_hit", FOLEY_MAT_WOOD, 6.0, 1.5)
    bridge.bind_foley_trigger("splash", FOLEY_MAT_WATER, 5.0, 1.0)
    var ctrl_curve = ParamCurve()
    ctrl_curve.add(0.0, 0.0)
    ctrl_curve.add(1.0, 1.0)
    bridge.bind_param_to_cycles("tension", RTPC_CYCLES_CTRL, stem_id, 1, ctrl_curve^)

    var foley = ModalFoleyBank(48000.0, seed=42)
    var bprog = run_program('d1 $ s "bd wood_hit splash bd"')
    assert_equal(len(bprog.errors), 0)
    var count = bridge.step_pattern(bank, srv, foley, bprog.pat, bprog.tracks[0].root, Frac.of(0), Frac.of(1))
    assert_equal(count, 4)
    assert_equal(bridge.total_sound_triggers, 2)
    assert_equal(bridge.total_foley_triggers, 2)
    assert_equal(bridge.total_rtpc_updates, 1)

    var foley_lr = List[Float32]()
    foley.render_interleaved(foley_lr, 1024)
    assert_true(_all_finite_bounded(foley_lr, 1.01))
    assert_true(_signal_rms(foley_lr) > Float32(0.01))

    # Live Sabine Room-Probe RT60 -> StereoReverbFDN smooth (zero-zipper) modulation
    var rev_srv = AudioServer(48000, 256)
    var probe_init = rev_srv.reverb_zone_params(3)
    var init_fb = probe_init[0]
    var init_wet = probe_init[2]

    # Cathedral-like Sabine probe: long RT60 = 3.2 s -> high feedback ~0.91, high wet ~0.33
    var cathedral = RoomProbeResult(6, 1.0, 14.0, 4200.0, 3.2, 0.91, 0.33)
    assert_true(rev_srv.apply_room_probe_result(cathedral, zone=3))

    # After 1 quantum (256 frames = ~5.3 ms << 35 ms slew), feedback moves smoothly toward 0.91 without slamming!
    var rev_out = List[Float32](length=256 * 2, fill=0.0)
    rev_srv.render_offline_quantum(rev_out, 256)
    var after_1 = rev_srv.reverb_zone_params(3)
    assert_true(after_1[0] > init_fb)
    assert_true(after_1[0] < Float32(0.90))  # smooth ramp, NOT instantaneous jump!

    # After 30 quanta (~160 ms > 4.5 time constants), smoothly converges close to target
    for _ in range(30):
        rev_srv.render_offline_quantum(rev_out, 256)
        assert_true(_all_finite_bounded(rev_out, 1.01))
    var after_31 = rev_srv.reverb_zone_params(3)
    assert_true(abs(after_31[0] - Float32(0.91)) < Float32(0.015))
    assert_true(abs(after_31[2] - Float32(0.33)) < Float32(0.015))
    assert_true(abs(rev_srv.reactive_telemetry().active_rt60_sec - Float32(3.2)) < Float32(0.05))
    assert_true(init_wet >= Float32(0.0))

    # Verify audible reverb tail difference: high-RT60 cathedral tail > dry small-room tail
    var dry_srv = AudioServer(48000, 256)
    assert_true(dry_srv.set_bus_aux_send(BUS_SFX, 3, 0.85))
    assert_true(dry_srv.set_room_probe(3, 0.25, 0.75, 0.35, 0.22))
    var wet_srv = AudioServer(48000, 256)
    assert_true(wet_srv.set_bus_aux_send(BUS_SFX, 3, 0.85))
    assert_true(wet_srv.set_room_probe(3, 0.91, 0.22, 0.45, 3.2))

    # Settle smooth slews before impulse
    for _ in range(35):
        dry_srv.render_offline_quantum(rev_out, 256)
        wet_srv.render_offline_quantum(rev_out, 256)

    var burst = _make_sine_pcm16(512, 660.0, 48000, 0.7)
    var dry_aid = dry_srv.register_pcm16_asset(burst, 2, 48000)
    var wet_aid = wet_srv.register_pcm16_asset(burst, 2, 48000)
    _ = dry_srv.play_2d(dry_aid, 0.9, 1.0, 0.0, BUS_SFX, False)
    _ = wet_srv.play_2d(wet_aid, 0.9, 1.0, 0.0, BUS_SFX, False)

    var dry_tail_rms = Float32(0.0)
    var wet_tail_rms = Float32(0.0)
    for q in range(45):
        var dry_buf = List[Float32](length=256 * 2, fill=0.0)
        var wet_buf = List[Float32](length=256 * 2, fill=0.0)
        dry_srv.render_offline_quantum(dry_buf, 256)
        wet_srv.render_offline_quantum(wet_buf, 256)
        assert_true(_all_finite_bounded(dry_buf, 1.01))
        assert_true(_all_finite_bounded(wet_buf, 1.01))
        if q >= 25:
            dry_tail_rms += _signal_rms(dry_buf)
            wet_tail_rms += _signal_rms(wet_buf)
    assert_true(wet_tail_rms > dry_tail_rms * Float32(3.0))


def main() raises:
    test_modal_foley_materials_and_mass_velocity_scaling()
    print("[PASS] test_modal_foley_materials_and_mass_velocity_scaling")
    test_modal_foley_scrape_roll_splash_and_stealing()
    print("[PASS] test_modal_foley_scrape_roll_splash_and_stealing")
    test_wasm_worklet_c_abi_qoa_and_cycles()
    print("[PASS] test_wasm_worklet_c_abi_qoa_and_cycles")
    test_reactive_cycles_telemetry_soundbank_bridge_and_sabine_room_probe()
    print("[PASS] test_reactive_cycles_telemetry_soundbank_bridge_and_sabine_room_probe")
    print("ALL BET C AUDIO FOLEY & WASM WORKLET TESTS PASSED")
